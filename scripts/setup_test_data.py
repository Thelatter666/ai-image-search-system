"""
测试数据准备脚本 — 下载真实图片 + 生成合成图片 → 批量导入数据库

用法:
    python scripts/setup_test_data.py

效果:
    1. 清空旧数据 (storage/ + 数据库)
    2. 下载 ~15 张真实图片 (picsum.photos, 可商用)
    3. 生成 ~10 张合成测试图片
    4. 全部导入 PostgreSQL + pgvector 索引
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# 确保项目根目录在 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import requests
import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("setup_test_data")

STORAGE_DIR = _PROJECT_ROOT / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)


# ===================================================================
# 1. 清空旧数据
# ===================================================================

def clean_old_data() -> None:
    """清空 storage 目录和数据库中的旧记录。"""
    logger.info("🧹 清理旧数据 …")

    # 清理 storage 目录
    for f in STORAGE_DIR.iterdir():
        if f.is_file():
            f.unlink()
    logger.info("   storage/ 已清空 (%d 个文件)", len(list(STORAGE_DIR.iterdir())))

    # 清理数据库
    from backend.database.connection import SessionLocal, init_db
    from backend.database.models import Image

    init_db()
    db = SessionLocal()
    try:
        count = db.query(Image).count()
        db.query(Image).delete()
        db.commit()
        logger.info("   数据库已清空 (删除了 %d 条旧记录)", count)
    finally:
        db.close()


# ===================================================================
# 2. 下载真实图片 (picsum.photos — 免费可商用)
# ===================================================================

# 用 picsum ID 保证图片稳定可重复
# 这些 ID 对应的图片内容多样（风景、城市、物体、动物等）
PICSUM_IDS = [
    # 风景 / 自然
    (10, "forest_trail.jpg"),       # 森林小径
    (15, "mountain_stream.jpg"),    # 山间溪流
    (16, "ocean_waves.jpg"),        # 海浪
    (21, "flower_field.jpg"),       # 花田
    (25, "sunset_sky.jpg"),         # 日落天空
    # 城市 / 建筑
    (28, "city_street.jpg"),        # 城市街道
    (30, "modern_building.jpg"),    # 现代建筑
    (36, "night_city.jpg"),         # 城市夜景
    (39, "vintage_window.jpg"),     # 复古窗户
    # 物体 / 静物
    (40, "coffee_cup.jpg"),         # 咖啡杯
    (44, "black_typewriter.jpg"),   # 黑色打字机
    (48, "camera_gear.jpg"),        # 相机设备
    # 食物
    (292, "bread_baked.jpg"),       # 面包烘烤
    (312, "fruit_market.jpg"),      # 水果市场
    # 抽象 / 图案
    (180, "abstract_pattern.jpg"),  # 抽象图案
    (190, "textured_wall.jpg"),     # 纹理墙面
]

# 额外的精选图片 — 直接用关键词搜索后确定的高质量图片 URL
# 这些是 picsum 上好看的图片
EXTRA_PICSUM = [
    (237, "dalmatian_dog.jpg"),     # 斑点狗
    (200, "mountain_lake.jpg"),     # 山间湖泊
    (300, "portrait_woman.jpg"),    # 人像
    (350, "sunset_sea.jpg"),        # 海上日落
]

ALL_PICSUM = PICSUM_IDS + EXTRA_PICSUM


def download_real_images() -> list[Path]:
    """从 picsum.photos 下载真实图片，返回文件路径列表。"""
    logger.info("🌍 下载真实图片 (picsum.photos) …")
    saved: list[Path] = []
    errors = 0

    seed = int(time.time()) % 1000

    for i, (picsum_id, name) in enumerate(ALL_PICSUM):
        url = f"https://picsum.photos/id/{picsum_id}/800/600"
        save_path = STORAGE_DIR / name

        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()

            # 验证是否为有效图片
            img = Image.open(Path(save_path) if save_path.exists() else None)
            # 先保存再验证
            save_path.write_bytes(resp.content)
            Image.open(save_path).verify()

            logger.info("  ✅ [%d/%d] %s (%d KB)", i + 1, len(ALL_PICSUM),
                        name, len(resp.content) // 1024)
            saved.append(save_path)

        except Exception as exc:
            logger.warning("  ❌ [%d/%d] %s 下载失败: %s", i + 1, len(ALL_PICSUM),
                          name, exc)
            errors += 1

    logger.info("✅ 下载完成: %d 成功, %d 失败", len(saved), errors)
    return saved


# ===================================================================
# 3. 生成合成测试图片
# ===================================================================

SYNTHETIC_IMAGES = {
    "solid_red.png":        (255, 0, 0),
    "solid_green.png":      (0, 255, 0),
    "solid_blue.png":       (0, 0, 255),
    "solid_yellow.png":     (255, 255, 0),
    "solid_white.png":      (255, 255, 255),
}


def generate_synthetic_images() -> list[Path]:
    """生成纯色合成图片 + 渐变色图 + 几何图形。"""
    logger.info("🎨 生成合成测试图片 …")
    saved: list[Path] = []

    # 纯色图 (200×200)
    for name, rgb in SYNTHETIC_IMAGES.items():
        arr = np.full((200, 200, 3), rgb, dtype=np.uint8)
        path = STORAGE_DIR / name
        Image.fromarray(arr).save(str(path))
        saved.append(path)
        logger.info("  ✅ %s — RGB%s", name, rgb)

    # 渐变色 (水平渐变 + 垂直渐变)
    grad_h = np.zeros((200, 200, 3), dtype=np.uint8)
    for x in range(200):
        grad_h[:, x] = [int(255 * x / 200), int(128 * (1 - x / 200)), int(255 * (1 - x / 200))]
    path = STORAGE_DIR / "gradient_horizontal.png"
    Image.fromarray(grad_h).save(str(path))
    saved.append(path)
    logger.info("  ✅ gradient_horizontal.png")

    grad_v = np.zeros((200, 200, 3), dtype=np.uint8)
    for y in range(200):
        grad_v[y, :] = [int(255 * y / 200), int(255 * y / 200), int(128 * (1 - y / 200))]
    path = STORAGE_DIR / "gradient_vertical.png"
    Image.fromarray(grad_v).save(str(path))
    saved.append(path)
    logger.info("  ✅ gradient_vertical.png")

    # 几何图形 — 彩色圆圈 + 条纹 + 棋盘格
    # 彩色条纹
    stripes = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(8):
        start = i * 25
        color = [(i * 30) % 256, (i * 50) % 256, (i * 70 + 50) % 256]
        stripes[start:start + 25, :] = color
    path = STORAGE_DIR / "color_stripes.png"
    Image.fromarray(stripes).save(str(path))
    saved.append(path)
    logger.info("  ✅ color_stripes.png")

    # 棋盘格
    checker = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(200):
        for j in range(200):
            if (i // 25 + j // 25) % 2 == 0:
                checker[i, j] = [0, 0, 0]      # 黑
            else:
                checker[i, j] = [255, 255, 255]  # 白
    path = STORAGE_DIR / "checkerboard.png"
    Image.fromarray(checker).save(str(path))
    saved.append(path)
    logger.info("  ✅ checkerboard.png")

    logger.info("✅ 合成图片生成完成: %d 张", len(saved))
    return saved


# ===================================================================
# 4. 批量导入
# ===================================================================

def batch_import(file_paths: list[Path]) -> int:
    """批量导入图片到数据库。"""
    logger.info("📦 批量导入数据库 …")
    from backend.database.connection import SessionLocal
    from core.dl_engine import DLEngine
    from core.ml_engine import MLEngine

    dl = DLEngine()
    ml = MLEngine()
    success = 0
    errors = 0

    db = SessionLocal()
    try:
        for i, path in enumerate(file_paths):
            try:
                logger.info("  [%d/%d] %s — 正在处理 …", i + 1, len(file_paths), path.name)

                # YOLO 检测
                detections = dl.detect_objects(str(path))

                # 特征提取
                color_hog = ml.extract_traditional_vector(str(path))
                deep_vec = dl.extract_deep_features(str(path))

                # 入库
                from backend.database.crud import insert_image_metadata

                insert_image_metadata(
                    db,
                    filename=path.name,
                    file_path=str(path),
                    detected_objects=[
                        {"label": d["label"], "confidence": d["confidence"], "bbox": d["bbox"]}
                        for d in detections
                    ],
                    color_hog_vector=color_hog,
                    deep_vector=deep_vec,
                )

                logger.info("         ✅ 导入成功 (检测到 %d 个目标)", len(detections))
                success += 1

            except Exception as exc:
                logger.warning("         ❌ 导入失败: %s", exc)
                errors += 1

    finally:
        db.close()

    logger.info("✅ 批量导入完成: %d 成功, %d 失败", success, errors)
    return success


# ===================================================================
# 5. 生成测试查询样本
# ===================================================================

def generate_query_samples() -> None:
    """在项目根目录生成几张查询样本图片，方便用户拖拽搜索测试。"""
    logger.info("🎯 生成查询样本 …")

    samples_dir = _PROJECT_ROOT / "test_queries"
    samples_dir.mkdir(exist_ok=True)

    # 从 storage 里挑几张拷贝过来，再加几张合成的
    for f in STORAGE_DIR.iterdir():
        if f.is_file() and f.suffix in (".jpg", ".png"):
            dst = samples_dir / f.name
            dst.write_bytes(f.read_bytes())

    # 生成一张特制的查询样本：纯红 (搜索所有红色图)
    red_arr = np.full((200, 200, 3), [255, 0, 0], dtype=np.uint8)
    Image.fromarray(red_arr).save(str(samples_dir / "query_solid_red.png"))

    # 生成一张一半红一半绿的图 (混合)
    half = np.zeros((200, 200, 3), dtype=np.uint8)
    half[:, :100] = [255, 0, 0]     # 左半红
    half[:, 100:] = [0, 255, 0]     # 右半绿
    Image.fromarray(half).save(str(samples_dir / "query_split_red_green.png"))

    logger.info("✅ 查询样本已生成: %s", samples_dir)
    logger.info("   → 共 %d 个文件, 可以直接拖到前端搜索", len(list(samples_dir.iterdir())))


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    logger.info("🚀 开始准备测试数据\n")

    step_clean = False
    step_download = True
    step_synthetic = True
    step_import = True
    step_samples = True

    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description="测试数据准备工具")
    parser.add_argument("--skip-clean", action="store_true", help="跳过清理旧数据")
    parser.add_argument("--skip-download", action="store_true", help="跳过下载真实图片")
    parser.add_argument("--skip-synthetic", action="store_true", help="跳过生成合成图片")
    parser.add_argument("--skip-import", action="store_true", help="跳过导入数据库")
    parser.add_argument("--skip-samples", action="store_true", help="跳过生成查询样本")
    args = parser.parse_args()

    if not args.skip_clean:
        clean_old_data()
    else:
        logger.info("⏭️ 跳过清理")

    # 收集所有待导入路径
    all_paths: list[Path] = []

    if not args.skip_download:
        all_paths.extend(download_real_images())
    else:
        logger.info("⏭️ 跳过下载真实图片")

    if not args.skip_synthetic:
        all_paths.extend(generate_synthetic_images())
    else:
        logger.info("⏭️ 跳过生成合成图片")

    if not args.skip_import:
        batch_import(all_paths)
    else:
        logger.info("⏭️ 跳过导入数据库")

    if not args.skip_samples:
        generate_query_samples()

    logger.info("\n✅ 全部完成！")

    print("""
╔══════════════════════════════════════════════════════════════╗
║                     🎯 测试方案                              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🔹 测试1: 颜色搜索 (ML 方法)                                ║
║     拖拽 query_solid_red.png 到搜索区                        ║
║     选择 "Traditional Features (HSV+HOG)"                    ║
║     预期 → 红色系图片排最前面，solid_red 相似度最高          ║
║                                                              ║
║  🔹 测试2: 语义搜索 (DL 方法)                                ║
║     拖拽一张风景照或建筑照                                   ║
║     选择 "Deep Features (ResNet-50)"                         ║
║     预期 → 同类场景的图片排在前面                            ║
║                                                              ║
║  🔹 测试3: 融合搜索 (both 方法)                              ║
║     用 API: method=both                                      ║
║     综合 ML(0.4) + DL(0.6) 的加权结果                        ║
║                                                              ║
║  🔹 测试4: 图片上传 → ID搜索                                 ║
║     先上传一张 → 拿到 image_id →                             ║
║     GET /api/search?image_id=X&method=dl                     ║
║                                                              ║
║  🔹 查看所有已导入图片                                       ║
║     GET /api/images                                          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
