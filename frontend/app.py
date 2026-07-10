"""
Streamlit 前端 — AI 图像搜索系统

功能板块:
  1. 侧边栏上传图片
  2. 主面板 — YOLO 目标检测结果 (原图 + 动态边界框)
  3. 主面板 — 双栏对比: 传统 ML (HSV+HOG) vs 深度学习 (ResNet) 检索画廊
  4. 底部 — 算法对比分析总结

启动方式:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import io
import logging
import sys
import tempfile
from pathlib import Path

# ---- 将项目根目录加入 sys.path，确保可以导入 core / backend / config ----
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from backend.database.models import Image as ImageModel
from config.settings import BASE_DIR, settings
from core.dl_engine import DLEngine
from core.ml_engine import MLEngine

# ---------------------------------------------------------------------------
# Page config（必须是第一个 Streamlit 调用）
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI 图像搜索系统",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("streamlit_app")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Bounding-box 调色板 (tab10-like)
BBOX_COLORS: list[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

# ---------------------------------------------------------------------------
# Cached resource loading (只加载一次，跨 session 复用)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="正在加载 AI 模型 (YOLO + ResNet)...")
def load_engines() -> tuple[DLEngine, MLEngine]:
    """加载 DLEngine 和 MLEngine，结果被 Streamlit cache 跨 session 复用。"""
    logger.info("🔧 加载 DLEngine (YOLO + ResNet-50) 和 MLEngine (HSV + HOG) …")
    dl = DLEngine()
    ml = MLEngine()
    logger.info("✅ 模型加载完成")
    return dl, ml


@st.cache_resource(show_spinner="正在连接数据库...")
def init_database() -> tuple[bool, object | None]:
    """初始化数据库连接与 Schema。返回 (是否成功, SessionLocal | None)。"""
    try:
        from backend.database.connection import SessionLocal, init_db

        init_db()
        logger.info("✅ 数据库就绪")
        return True, SessionLocal
    except Exception as exc:
        logger.warning("⚠️ 数据库初始化失败: %s", exc)
        return False, None


# ---------------------------------------------------------------------------
# Helper: 在 PIL 图像上绘制 YOLO 边界框
# ---------------------------------------------------------------------------

def _load_font(size: int = 14) -> ImageFont.ImageFont:
    """尝试加载系统字体，失败则回退到 PIL 默认字体。"""
    font_paths = [
        # macOS
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        # Windows
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    for fp in font_paths:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def draw_bounding_boxes(pil_image: Image.Image, detections: list[dict]) -> Image.Image:
    """在 PIL 图像上绘制 YOLO 检测边界框、标签和置信度。"""
    img = pil_image.copy()
    draw = ImageDraw.Draw(img)
    font = _load_font(14)

    for i, det in enumerate(detections):
        color = BBOX_COLORS[i % len(BBOX_COLORS)]
        bbox = det["bbox"]  # [xmin, ymin, xmax, ymax]
        label = det["label"]
        conf = det["confidence"]

        # 绘制矩形框
        draw.rectangle(bbox, outline=color, width=3)

        # 绘制标签背景 + 文字
        text = f"{label} {conf:.2f}"
        text_bbox = draw.textbbox((bbox[0], bbox[1]), text, font=font)
        draw.rectangle(
            [
                text_bbox[0] - 2,
                text_bbox[1] - 2,
                text_bbox[2] + 2,
                text_bbox[3] + 2,
            ],
            fill=color,
        )
        draw.text((bbox[0], bbox[1]), text, fill="white", font=font)

    return img


# ---------------------------------------------------------------------------
# Helper: 相似度颜色编码
# ---------------------------------------------------------------------------

def similarity_color(score: float) -> str:
    """根据相似度得分返回 CSS 颜色。"""
    if score >= 0.85:
        return "#16a34a"   # green
    elif score >= 0.60:
        return "#ca8a04"   # amber
    else:
        return "#6b7280"   # gray


def similarity_label(score: float) -> str:
    """根据相似度得分返回文字标签。"""
    if score >= 0.85:
        return "🔥 高度相似"
    elif score >= 0.60:
        return "👍 中等相似"
    else:
        return "🔹 低相似度"


# ---------------------------------------------------------------------------
# Helper: 数据库检索
# ---------------------------------------------------------------------------

def search_similar(
    query_vector: np.ndarray,
    vector_type: str,
    top_k: int,
    _SessionLocal: object,
) -> list[dict]:
    """调用 pgvector 进行 Top-K 相似度检索。"""
    from backend.database.crud import query_similar_images

    db = _SessionLocal()
    try:
        results = query_similar_images(
            db,
            query_vector,
            vector_type=vector_type,
            metric="cosine",
            top_k=top_k,
        )
        return results
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Helper: 显示结果卡片（垂直列表）
# ---------------------------------------------------------------------------

def display_result_cards(results: list[dict], storage_dir: Path) -> None:
    """以垂直列表形式展示检索结果卡片。"""
    if not results:
        st.info("未找到相似结果，数据库可能为空。")
        return

    for i, r in enumerate(results[:5]):
        score = r.get("similarity", 0.0)
        color = similarity_color(score)

        # 每张卡片一行: [排名徽章] [缩略图] [信息]
        row_cols = st.columns([0.08, 0.25, 0.67])

        with row_cols[0]:
            # 排名徽章
            st.markdown(
                f"<div style='background:{color};color:white;border-radius:50%;"
                f"width:32px;height:32px;display:flex;align-items:center;"
                f"justify-content:center;font-weight:700;font-size:0.9rem;"
                f"margin-top:20px;'>#{i + 1}</div>",
                unsafe_allow_html=True,
            )

        with row_cols[1]:
            # 缩略图
            img_path = storage_dir / r["filename"]
            if img_path.exists():
                img = Image.open(img_path)
                st.image(img, use_container_width=True)
            else:
                st.warning("🖼 图片缺失")

        with row_cols[2]:
            # 信息区
            st.markdown(
                f"<span style='color:{color};font-weight:700;font-size:1.15rem;'>"
                f"{similarity_label(score)} — {score:.4f}</span>",
                unsafe_allow_html=True,
            )

            # 检测对象
            objects = r.get("detected_objects") or []
            if objects:
                obj_labels = ", ".join(
                    f"`{obj['label']}`" for obj in objects[:5]
                )
                st.caption(f"🏷 {obj_labels}")
            else:
                st.caption("🏷 未记录检测对象")

            st.caption(f"🆔 图片 #{r['id']}  ·  📁 `{r['filename']}`")

        # 卡片之间的分隔线 (非最后一项)
        if i < min(len(results), 5) - 1:
            st.markdown(
                "<hr style='margin:0.5rem 0;border-color:#e5e7eb;'>",
                unsafe_allow_html=True,
            )


# ===================================================================
# Main App
# ===================================================================

def main() -> None:
    """Streamlit 主入口。"""

    # ------------------------------------------------------------------
    # 侧边栏
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("🔍 AI 图像搜索")
        st.markdown("---")

        uploaded_file = st.file_uploader(
            "📤 上传图片",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            help="上传图片以检测物体并搜索相似图片。",
        )

        st.markdown("---")
        top_k = st.slider(
            "🔢 每种方法返回结果数",
            min_value=5,
            max_value=20,
            value=5,
            step=5,
            help="每种检索方法返回的相似图片数量。",
        )

        st.markdown("---")
        st.markdown(
            "<small>技术栈<br>"
            "• <b>ResNet-50</b> — 深度特征 (2048维)<br>"
            "• <b>YOLOv8</b> — 目标检测<br>"
            "• <b>HSV+HOG</b> — 传统机器学习 (1858维)<br>"
            "• <b>pgvector</b> — 向量相似度搜索</small>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Load engines & DB (cached)
    # ------------------------------------------------------------------
    dl_engine, ml_engine = load_engines()
    db_ok, SessionLocal = init_database()

    # ------------------------------------------------------------------
    # 主面板 - 标题
    # ------------------------------------------------------------------
    st.title("🔍 AI 图像搜索系统")
    st.markdown(
        "**图像识别与向量检索** — "
        "YOLO 目标检测 · ResNet-50 深度特征 · HSV+HOG 传统特征 · pgvector 向量数据库"
    )

    # ------------------------------------------------------------------
    # 欢迎状态 (尚未上传图片)
    # ------------------------------------------------------------------
    if uploaded_file is None:
        st.info("👈 **在侧边栏上传图片即可开始！**")

        # 显示数据库概况
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            if db_ok and SessionLocal:
                try:
                    db = SessionLocal()
                    count = db.query(ImageModel).count()
                    db.close()
                    col_a.metric("📊 数据库图片数", count)
                except Exception:
                    col_a.metric("📊 数据库图片数", "N/A")
            else:
                col_a.metric("📊 数据库图片数", "🔴 数据库离线")

        with col_b:
            col_b.metric("🧠 深度特征维度", f"{settings.DEEP_VECTOR_DIM} 维")

        with col_c:
            col_c.metric("🎨 传统特征维度", f"{settings.ML_VECTOR_DIM} 维")

        st.markdown("---")

        # 功能概览
        st.subheader("🎯 演示功能一览")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                "### 📷 目标检测\n"
                "YOLOv8 对上传图片进行目标检测，"
                "绘制边界框、类别标签和置信度分数。"
            )
        with c2:
            st.markdown(
                "### 🔍 双路检索\n"
                "并排对比**传统机器学习** (颜色直方图 + HOG) "
                "与**深度学习** (ResNet-50) 的相似图检索效果。"
            )
        with c3:
            st.markdown(
                "### 🧠 智能分析\n"
                "自动生成分析洞察，解释每种方法在何种场景下更优 — "
                "基于颜色 vs 基于语义的匹配。"
            )

        st.stop()

    # ==================================================================
    # Image Processing Pipeline
    # ==================================================================

    # ---- 读取上传图片 ----
    image_bytes = uploaded_file.read()
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # ---- 保存到临时文件（供 OpenCV / YOLO 使用） ----
    tmp_dir = Path(tempfile.gettempdir()) / "ai_image_search_streamlit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"streamlit_{uploaded_file.name}"
    tmp_path.write_bytes(image_bytes)

    try:
        # ---- Step 1: YOLO 目标检测 ----
        with st.spinner("🔍 正在进行 YOLO 目标检测..."):
            detections = dl_engine.detect_objects(str(tmp_path))
        logger.info("Detected %d objects", len(detections))

        # ---- Step 2: 特征提取 ----
        with st.spinner("🧬 正在提取特征向量 (ML + DL)..."):
            ml_vector = ml_engine.extract_traditional_vector(str(tmp_path))
            dl_vector = dl_engine.extract_deep_features(str(tmp_path))
        logger.info(
            "Features extracted — ML: %d-d, DL: %d-d",
            ml_vector.shape[0],
            dl_vector.shape[0],
        )

        # ---- Step 3: 双重检索 ----
        ml_results: list[dict] = []
        dl_results: list[dict] = []

        if db_ok and SessionLocal:
            with st.spinner("🔎 正在检索相似图片 (ML + DL)..."):
                ml_results = search_similar(
                    ml_vector, "color_hog", top_k, SessionLocal
                )
                dl_results = search_similar(
                    dl_vector, "deep", top_k, SessionLocal
                )
            logger.info(
                "Search done — ML: %d results, DL: %d results",
                len(ml_results),
                len(dl_results),
            )
        else:
            st.warning("⚠️ 数据库离线 — 已跳过相似度检索。")

        # ==============================================================
        # 板块 1: 目标检测结果
        # ==============================================================
        st.markdown("---")
        st.header("📷 目标检测结果")

        col_img, col_info = st.columns([3, 2])

        with col_img:
            # 绘制边界框并展示
            annotated = draw_bounding_boxes(pil_image, detections)
            st.image(
                annotated,
                caption=f"检测结果 — 发现 {len(detections)} 个目标",
                use_container_width=True,
            )

        with col_info:
            st.subheader(
                f"检测到 **{len(detections)}** 个目标"
            )

            if detections:
                for i, det in enumerate(detections):
                    color = BBOX_COLORS[i % len(BBOX_COLORS)]
                    st.markdown(
                        f"<span style='display:inline-block;width:12px;height:12px;"
                        f"background:{color};border-radius:2px;margin-right:8px;'>"
                        f"</span> **{det['label'].capitalize()}** "
                        f"— 置信度: `{det['confidence']:.3f}`",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"  边界框: [{det['bbox'][0]:.0f}, {det['bbox'][1]:.0f}, "
                        f"{det['bbox'][2]:.0f}, {det['bbox'][3]:.0f}]"
                    )
            else:
                st.info("ℹ️ 未在此图片中检测到任何目标。")

            st.markdown("---")

            # 特征向量信息
            st.caption(f"🎨 ML 特征向量: **{ml_vector.shape[0]} 维** (HSV 直方图 + HOG)")
            st.caption(f"🧠 DL 特征向量: **{dl_vector.shape[0]} 维** (ResNet-50)")
            st.caption(f"📐 图片尺寸: **{pil_image.width} × {pil_image.height}** px")

            # 检测对象汇总
            if detections:
                unique_labels = sorted({d["label"] for d in detections})
                st.caption(f"🏷 检测到的类别: {', '.join(f'`{l}`' for l in unique_labels)}")

        # ==============================================================
        # 板块 2: 相似度检索 — 并排对比
        # ==============================================================
        st.markdown("---")
        st.header("🔍 相似度检索对比")
        st.markdown(
            "对**同一张查询图片**，对比两种截然不同的特征提取方法得到的检索结果。"
        )

        # 三种查看模式
        tab_side, tab_ml, tab_dl = st.tabs([
            "⚖️ 并排对比",
            "🎨 ML 结果 (HSV + HOG)",
            "🧠 DL 结果 (ResNet-50)",
        ])

        # ---- Tab 1: 并排对比 ----
        with tab_side:
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("🎨 传统机器学习")
                st.caption(
                    "**HSV 颜色直方图 (94维) + HOG 纹理 (1764维) = 1858维**  \n"
                    "捕捉颜色分布和梯度方向信息。"
                    "擅长匹配**视觉外观**相似的图片。"
                )
                if db_ok:
                    display_result_cards(ml_results, STORAGE_DIR)
                else:
                    st.warning("数据库离线")

            with col_right:
                st.subheader("🧠 深度学习")
                st.caption(
                    "**ResNet-50 CNN 特征 (2048维, L2归一化)**  \n"
                    "捕捉从 ImageNet 学到的高层语义概念。"
                    "擅长匹配**内容与物体**相似的图片。"
                )
                if db_ok:
                    display_result_cards(dl_results, STORAGE_DIR)
                else:
                    st.warning("数据库离线")

        # ---- Tab 2: ML 结果 ----
        with tab_ml:
            st.subheader("🎨 传统 ML 检索结果 (HSV + HOG)")
            st.caption("颜色直方图 + 梯度方向直方图 — 1858 维组合向量")
            if db_ok:
                display_result_cards(ml_results, STORAGE_DIR)
            else:
                st.warning("数据库离线")

        # ---- Tab 3: DL 结果 ----
        with tab_dl:
            st.subheader("🧠 深度学习检索结果 (ResNet-50)")
            st.caption("ResNet-50 主干网络 (去除全连接层) — 2048 维 L2 归一化向量")
            if db_ok:
                display_result_cards(dl_results, STORAGE_DIR)
            else:
                st.warning("数据库离线")

        # ==============================================================
        # 板块 3: 演示亮点 & 智能分析
        # ==============================================================
        if db_ok and ml_results and dl_results:
            st.markdown("---")
            st.header("💡 分析：各种方法在什么场景下更胜一筹？")

            # ---- 统计指标 ----
            ml_top_score = ml_results[0]["similarity"]
            dl_top_score = dl_results[0]["similarity"]

            ml_ids = {r["id"] for r in ml_results[:5]}
            dl_ids = {r["id"] for r in dl_results[:5]}
            overlap = ml_ids & dl_ids
            overlap_count = len(overlap)

            col_a, col_b, col_c, col_d = st.columns(4)

            with col_a:
                st.metric("🎨 ML 最高相似度", f"{ml_top_score:.4f}")
            with col_b:
                st.metric("🧠 DL 最高相似度", f"{dl_top_score:.4f}")
            with col_c:
                st.metric(
                    "🔄 Top-5 重叠数",
                    f"{overlap_count}/5",
                    delta=f"共识 {overlap_count / 5:.0%}",
                )
            with col_d:
                if ml_top_score > dl_top_score:
                    winner = "🎨 传统 ML"
                elif dl_top_score > ml_top_score:
                    winner = "🧠 深度学习"
                else:
                    winner = "🤝 平分秋色"
                st.metric("🏆 最高匹配优胜方", winner)

            st.markdown("---")

            # ---- 智能分析 ----
            st.subheader("📊 结果解读")

            ml_stronger = ml_top_score > dl_top_score + 0.05
            dl_stronger = dl_top_score > ml_top_score + 0.05
            both_similar = abs(ml_top_score - dl_top_score) <= 0.05

            if ml_stronger:
                st.info(
                    "### 🎨 传统 ML 在此图片上表现更好\n\n"
                    "这表明查询图片具有**鲜明的颜色分布**和/或**强烈的纹理特征**"
                    "（边缘、梯度、重复结构）。\n\n"
                    "**HSV+HOG 在以下场景表现优异：**\n"
                    "- 场景中有主导性的鲜明色彩（日落、纯色物体、品牌 Logo）\n"
                    "- 强烈的几何或纹理图案（建筑、织物、风景）\n"
                    "- 具有相似色调的图片（背景一致的产品照）\n"
                    "- 数据库中多为视觉风格统一的图片，而非多样化的自然场景"
                )
            elif dl_stronger:
                st.info(
                    "### 🧠 深度学习在此图片上表现更好\n\n"
                    "这表明查询图片包含**可识别的物体或场景**，"
                    "ResNet-50 在语义层面捕获了这些信息。\n\n"
                    "**ResNet-50 在以下场景表现优异：**\n"
                    "- 图片包含常见物体（人物、动物、车辆、家具）\n"
                    "- 场景类别比具体颜色更重要（室内 vs 室外、城市 vs 自然）\n"
                    "- 需要基于**内容与场景**而非视觉风格进行匹配\n"
                    "- 查询图片的光照或色调变化较大，会干扰基于颜色的方法\n"
                    "- 查找语义相关的图片（如不同品种的狗、不同型号的车）"
                )
            else:
                st.info(
                    "### 🤝 两种方法在此图片上表现相当\n\n"
                    "查询图片同时具备**鲜明的视觉特征**（颜色/纹理）"
                    "和**清晰的语义内容**，两种方法都能有效捕捉。\n\n"
                    "常见于以下情况：\n"
                    "- 光线良好、正面拍摄的物体照片（背景干净）\n"
                    "- 颜色与内容天然相关的场景（如森林 = 绿色、海洋 = 蓝色）\n"
                    "- 对比度高、主体清晰的高质量图片"
                )

            # ---- 重叠分析 ----
            st.markdown("---")
            st.subheader("🔀 结果集重叠分析")

            if overlap_count >= 3:
                st.markdown(
                    f"**🤝 高度共识：** 两种方法在 Top-5 结果中有 **{overlap_count}** 个一致。"
                    f"这些图片是经得起考验的匹配 — 它们与查询图片在视觉外观"
                    f"**和**语义内容上都高度相似。"
                )
            elif overlap_count >= 1:
                st.markdown(
                    f"**🤔 部分共识：** Top-5 中仅有 **{overlap_count}** 个重叠。"
                    f"两种方法在某些匹配上达成一致，但整体差异显著 — "
                    f"各自捕捉到了图片相似性的不同维度。"
                )

                # 展示重叠项
                overlap_results = [r for r in ml_results[:5] if r["id"] in overlap]
                if overlap_results:
                    st.caption(
                        "两种方法共同找到的结果: "
                        + ", ".join(f"#{r['id']}" for r in overlap_results)
                    )
            else:
                st.markdown(
                    "**🔀 零重叠：** 两种方法返回了**完全不同**的结果。"
                    "这是个有趣的现象！查询图片的颜色/纹理特征指向一组邻近图片，"
                    "而语义内容指向了另一组。"
                    "这种差异是**意料之中且有价值的** — 意味着你获得了两种"
                    "互补的相似性视角。"
                )

            # ---- 通用指南 ----
            st.markdown("---")
            st.subheader("💡 场景选择指南")
            st.markdown(
                "| 应用场景 | 推荐方法 | 原因 |\n"
                "|---|---|---|\n"
                "| 查找产品变体（同一商品不同角度） | 🧠 DL | ResNet 能跨越视角变化识别物体身份 |\n"
                "| 基于颜色的搜索（找到所有红色连衣裙） | 🎨 ML | HSV 直方图直接编码颜色分布 |\n"
                "| 纹理匹配（织物、壁纸） | 🎨 ML | HOG 显式捕捉局部梯度模式 |\n"
                "| 场景识别（海滩、办公室、森林） | 🧠 DL | ResNet 在 1000 类 ImageNet 场景/物体上训练 |\n"
                "| Logo / 图标检索 | 🎨 ML | Logo 通常具有鲜明的色彩和简洁的边缘 |\n"
                "| 人脸 / 动物 / 车辆搜索 | 🧠 DL | 语义特征能泛化到不同姿态和光照条件 |\n"
                "| 艺术品 / 绘画相似度 | 🎨 ML | 艺术风格由色彩和纹理驱动 |"
            )

        elif db_ok and (not ml_results and not dl_results):
            st.markdown("---")
            st.header("💡 分析")
            st.warning(
                "数据库似乎为**空**。请先通过 FastAPI 接口 (`POST /api/upload`) "
                "或 Web 前端 http://localhost:8000 上传一些图片，然后再回来搜索！"
            )

    finally:
        # ---- 清理临时文件 ----
        if tmp_path.exists():
            tmp_path.unlink()
            logger.debug("🗑 Cleaned up temp file: %s", tmp_path)


if __name__ == "__main__":
    main()
