# 🔍 AI Image Search System

> **AI 图像识别 + 向量检索系统** — 基于 ResNet / YOLO / pgvector 的端到端图像理解与相似检索平台。

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139-green)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-108%20passed-brightgreen)](tests/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

---

## 📖 目录

- [系统架构](#-系统架构)
- [项目结构](#-项目结构)
- [技术栈](#-技术栈)
- [快速开始](#-快速开始)
- [API 文档](#-api-文档)
- [前端](#-前端)
- [批量导入](#-批量导入)
- [配置参考](#-配置参考)
- [Docker 部署](#-docker-部署)
- [开发指南](#-开发指南)
- [常见问题](#-常见问题)
- [开发计划](#-开发计划)

---

## 🏗 系统架构

```
                     ┌──────────────────────────┐
                     │    Frontend (双入口)       │
                     │  Web HTML/CSS/JS          │
                     │  Streamlit 演示            │
                     └─────┬──────────┬──────────┘
                           │ HTTP     │ Direct Import
                           ▼          ▼
               ┌──────────────────────────────┐
               │       FastAPI (Port 8000)      │
               │  POST /api/upload              │
               │  POST /api/search/by-image     │
               │  GET  /api/search?image_id=X   │
               └────┬──────────┬───────────────┘
                    │          │
          ┌─────────▼──┐  ┌───▼──────────┐
          │  DLEngine   │  │  MLEngine    │
          │  YOLOv8     │  │  HSV (94-d)  │
          │  ResNet-50  │  │  HOG (1764-d)│
          │  2048-d     │  │  1858-d      │
          └──────┬──────┘  └───┬──────────┘
                 │              │
                 ▼              ▼
          ┌──────────────────────────┐
          │   PostgreSQL + pgvector   │
          │  HNSW Index (cosine)      │
          │  color_hog_vector(1858)   │
          │  deep_vector(2048)        │
          └──────────────────────────┘
```

### 两条检索管线

| | 🎨 传统 ML | 🧠 深度学习 |
|---|---|---|
| **方法** | HSV 颜色直方图 + HOG 纹理 | ResNet-50 CNN 特征 |
| **维度** | 94 + 1764 = **1858-d** | **2048-d** |
| **擅长** | 颜色鲜明、纹理突出、几何图案 | 物体识别、场景语义、内容匹配 |
| **原理** | 手工设计的视觉特征 | ImageNet 预训练的语义特征 |
| **典型场景** | Logo 检索、产品图、纹理匹配 | 人物/动物/车辆搜索、场景分类 |

---

## 📁 项目结构

```
ai-image-search-system/
│
├── backend/                          # FastAPI 后端
│   ├── main.py                       # ★ API 主入口 (428 行)
│   ├── __init__.py
│   └── database/                     # 数据库层 (pgvector + SQLAlchemy)
│       ├── models.py                 # ORM 模型 (Vector 1858-d / 2048-d)
│       ├── crud.py                   # CRUD + 向量 Top-K 检索
│       ├── connection.py             # 连接池 + pgvector + HNSW 索引
│       └── schema.sql                # 参考 DDL
│
├── core/                             # 核心算法模块 (零 FastAPI 依赖)
│   ├── dl_engine.py                  # DLEngine — YOLO 检测 + ResNet 特征
│   ├── ml_engine.py                  # MLEngine — HSV 直方图 + HOG + 相似度
│   ├── detector/
│   │   └── yolo_detector.py          # YOLOv8 目标检测器 (Ultralytics)
│   ├── feature_extractor/
│   │   └── resnet_extractor.py       # ResNet 特征提取 (18/34/50/101)
│   ├── image_processing/
│   │   └── opencv_utils.py           # OpenCV + scikit-image 工具集
│   └── search/
│       └── vector_search.py          # pgvector 检索引擎 (独立模块)
│
├── frontend/                         # 双前端
│   ├── app.py                        # Streamlit 演示 (686 行)
│   ├── templates/
│   │   └── index.html                # Web 前端主页
│   └── static/
│       ├── css/style.css             # 样式表
│       └── js/app.js                 # 上传 + 以图搜图 (210 行)
│
├── config/
│   └── settings.py                   # 全局配置 (Pydantic Settings)
│
├── scripts/
│   └── batch_import.py               # 批量导入工具 (318 行)
│
├── tests/                            # pytest (108 tests, 100% pass)
│   ├── test_api.py                   # 10 API 端点测试
│   ├── test_database.py              # 11 CRUD + 向量检索测试
│   ├── test_dl_engine.py             # 22 DL 引擎测试
│   ├── test_ml_engine.py             # 38 ML 引擎测试
│   ├── test_feature_extractor.py     # 10 特征提取器测试
│   ├── test_vector_search.py         # 6 检索引擎测试
│   └── test_env_check.py             # 16 环境验证测试
│
├── storage/                          # 已上传图片存储
├── data/                             # 原始数据目录
│
├── run.py                            # 开发服务器启动脚本
├── pyproject.toml                    # 项目元数据 + 依赖
├── Dockerfile
├── docker-compose.yml                # PostgreSQL (pgvector) + API
├── .env.example                      # 环境变量模板
└── README.md
```

---

## 🛠 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| **Web 框架** | FastAPI + Uvicorn | 0.139 / 0.51 |
| **深度学习** | PyTorch + torchvision | 2.13 / 0.28 |
| **目标检测** | Ultralytics YOLOv8 | 8.4 |
| **计算机视觉** | OpenCV (cv2) + scikit-image | 4.13 / 0.26 |
| **数据库** | PostgreSQL 17 + pgvector | — |
| **ORM** | SQLAlchemy 2.0 | 2.0.51 |
| **Web 前端** | 原生 HTML + CSS + JavaScript | 零依赖 |
| **演示前端** | Streamlit | 1.59 |
| **容器化** | Docker + Docker Compose | — |

---

## 🚀 快速开始

### 前置条件

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | ≥ 3.10 | 推荐 3.12 |
| PostgreSQL | 17 (或 16) | **必须**安装 pgvector 扩展 |

### 第一步：克隆 & 安装依赖

```bash
git clone <repo-url> && cd ai-image-search-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 第二步：配置数据库

根据你的环境选择一种方式。

#### 方式 A：Homebrew（macOS 推荐，无需 Docker）

如果已有 PostgreSQL + pgvector：

```bash
# 1. 确认 PostgreSQL 运行中
brew services list | grep postgresql

# 2. 确认 pgvector 已安装
brew list pgvector

# 3. 创建数据库（如果还没有）
createdb ai_image_search

# 4. 启用 pgvector 扩展
psql -d ai_image_search -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -d ai_image_search -c "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
```

**从零安装 PostgreSQL + pgvector (macOS)：**

```bash
# 1. 安装 PostgreSQL 17
brew install postgresql@17
brew services start postgresql@17

# 2. 安装 pgvector 扩展
brew install pgvector

# 3. 创建符号链接（重要！brew 可能漏掉这一步）
ln -sf /opt/homebrew/Cellar/pgvector/*/lib/postgresql@17/vector.dylib \
       /opt/homebrew/lib/postgresql@17/vector.dylib

# 4. 重启 PostgreSQL 加载扩展
brew services restart postgresql@17

# 5. 创建数据库和用户
createuser user -s 2>/dev/null || true
createdb ai_image_search -O user

# 6. 启用 pgvector
psql -U user -d ai_image_search -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

#### 方式 B：Docker Compose

```bash
docker compose up -d db
docker compose ps   # 确认 running
```

### 第三步：配置环境变量

```bash
cp .env.example .env
```

默认 `.env` 已匹配上述两种方式的数据库连接：

```ini
# 方式 A (Homebrew) — 需要根据你实际的用户名修改 user 字段
DATABASE_URL=postgresql://user:password@localhost:5432/ai_image_search

# 方式 B (Docker) — 开箱即用
DATABASE_URL=postgresql://user:password@localhost:5432/ai_image_search

DEBUG=true   # 开发时打开，可看到 SQL 日志
```

> **注意**：生产环境请修改 `user` / `password` 为强密码。

### 第四步：验证环境

```bash
# 运行环境检查（16 项依赖验证，无需数据库）
pytest tests/test_env_check.py -v

# 运行数据库测试（确认 pgvector 连接正常）
pytest tests/test_database.py -v
```

看到 **11 passed** 表示数据库配置成功 ✅

### 第五步：启动服务

```bash
python run.py --reload
```

启动日志应包含：

```
INFO | 🚀 AI Image Search System 启动中 …
INFO | pgvector extension enabled
INFO | Database tables created
INFO | Vector index created (color_hog_vector HNSW)
INFO | ✅ 数据库就绪 (pgvector + HNSW 索引)
INFO | Uvicorn running on http://0.0.0.0:8000
```

### 第六步：打开浏览器

| 地址 | 内容 |
|------|------|
| **http://localhost:8000** | Web 前端 — 上传 + 以图搜图 |
| **http://localhost:8000/docs** | Swagger API 文档（可在线调试） |
| **http://localhost:8000/health** | 健康检查 → `{"status":"ok"}` |
| **http://localhost:8501** | Streamlit 演示（需单独启动） |

### 第七步：导入测试数据

```bash
# 复制一些图片到 data/raw/
cp ~/Pictures/some-photos/*.jpg data/raw/

# 批量导入（预览模式）
python scripts/batch_import.py --dry-run

# 正式导入
python scripts/batch_import.py
```

### 第八步：运行全部测试

```bash
pytest -v                        # 108 tests
pytest -v -m "not yolo"         # 跳过 YOLO（首次需下载模型）
```

---

## 📡 API 文档

### 端点总览

| 方法 | 路径 | Content-Type | 说明 |
|------|------|-------------|------|
| `GET` | `/health` | — | 健康检查 |
| `GET` | `/` | `text/html` | Web 前端页面 |
| `POST` | `/api/upload` | `multipart/form-data` | 上传图片并入库 |
| `POST` | `/api/search/by-image` | `multipart/form-data` | 以图搜图（不入库） |
| `GET` | `/api/search` | `query params` | 按已入库图片 ID 搜索 |
| — | `/storage/{filename}` | — | 已上传图片静态文件 |

### POST /api/upload

上传一张图片，自动完成 YOLO 检测 → ML/DL 双特征提取 → 入库。

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@photo.jpg"
```

**成功响应 (200):**

```json
{
    "image_id": 42,
    "filename": "a1b2c3d4.jpg",
    "file_path": "/path/to/storage/a1b2c3d4.jpg",
    "size_bytes": 153600,
    "detections": [
        {
            "label": "person",
            "confidence": 0.9512,
            "bbox": [10.5, 20.3, 150.0, 300.8]
        }
    ],
    "detection_count": 1,
    "classification": {
        "primary_objects": ["person"],
        "feature_dimensions": {
            "color_hog": 1858,
            "deep": 2048
        }
    },
    "status": "indexed"
}
```

**错误响应:**

| 状态码 | 说明 |
|--------|------|
| `400` | 非图片文件 |
| `500` | 处理失败（特征提取异常等） |

### POST /api/search/by-image

上传查询图片，提取特征后搜索 Top-K 相似图片。**查询图片不入库。**

```bash
curl -X POST http://localhost:8000/api/search/by-image \
  -F "file=@query.jpg" \
  -F "method=dl" \
  -F "top_k=5"
```

**参数:**

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `file` | file | *(必填)* | 查询图片 |
| `method` | string | `dl` | `"ml"` (传统 HSV+HOG) 或 `"dl"` (ResNet-50) |
| `top_k` | int | `5` | 返回数量 (1–50) |

**成功响应 (200):**

```json
{
    "query": {
        "filename": "query.jpg",
        "method": "dl",
        "vector_type": "deep",
        "vector_dim": 2048
    },
    "results": [
        {
            "image_id": 42,
            "filename": "a1b2c3d4.jpg",
            "similarity": 0.9364,
            "distance": 0.0636,
            "detected_objects": [
                {"label": "dog", "confidence": 0.98, "bbox": [10, 20, 100, 200]}
            ]
        }
    ],
    "total": 5
}
```

### GET /api/search

通过已入库图片的 ID 搜索相似图片。

```bash
curl "http://localhost:8000/api/search?image_id=42&method=dl&top_k=10"
```

**参数:**

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `image_id` | int | *(必填)* | 已入库图片 ID |
| `method` | string | `dl` | `"ml"` 或 `"dl"` |
| `top_k` | int | `5` | 返回数量 (1–50) |

**错误响应:**

| 状态码 | 说明 |
|--------|------|
| `400` | method 参数无效 / 图片缺少对应特征向量 |
| `404` | 图片不存在 |

---

## 🖥 前端

项目提供 **两个前端**，各有侧重：

| | Web 前端 (HTML/JS) | Streamlit 演示 |
|---|---|---|
| **入口** | `http://localhost:8000` | `http://localhost:8501` |
| **启动** | FastAPI 内置服务 | `.venv/bin/streamlit run frontend/app.py` |
| **上传入库** | ✅ | ❌（仅检索） |
| **以图搜图** | ✅ 单一方法 | ✅ ML+DL 双方法同时 |
| **YOLO 边界框** | ❌ | ✅ 动态绘制 |
| **ML vs DL 对比** | ❌ | ✅ 并排对比 + 智能分析 |
| **适用场景** | 生产部署 | 演示 / 调试 / 算法评估 |

### 启动 Streamlit

```bash
.venv/bin/streamlit run frontend/app.py
```

Streamlit 界面包含四大板块：
1. **侧边栏** — 图片上传 + Top-K 设置
2. **检测结果** — 原图叠加 YOLO 边界框（标签 + 置信度）
3. **双栏检索对比** — 左栏 ML (HSV+HOG) vs 右栏 DL (ResNet-50)，含相似度颜色编码
4. **智能分析** — 自动判断哪种方法更强，给出场景解读 + 方法对比表

---

## 📥 批量导入

`scripts/batch_import.py` 递归扫描目录，自动完成检测 → 特征提取 → 入库。

```bash
# 基础用法 — 扫描 data/raw/ 下所有图片
python scripts/batch_import.py

# 指定目录
python scripts/batch_import.py --dir ~/Pictures/dataset

# 预览模式 — 仅列出文件，不处理
python scripts/batch_import.py --dir ~/Pictures --dry-run

# 跳过 YOLO 检测 — 快速模式，仅提取特征向量
python scripts/batch_import.py --no-detection

# 仅提取深度特征（不提取 ML 特征）
python scripts/batch_import.py --method dl

# 详细日志
python scripts/batch_import.py -v
```

**完整参数:**

| 参数 | 说明 |
|------|------|
| `--dir PATH` | 扫描目录 (默认 `data/raw/`) |
| `--dry-run` | 预览模式，不入库 |
| `--overwrite` | 覆盖已存在的重复图片 |
| `--no-detection` | 跳过 YOLO 对象检测 |
| `--method {ml,dl,both}` | 特征提取方式 (默认 `both`) |
| `--verbose, -v` | 详细日志 |

**特性：**
- 支持 8 种格式：`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif`, `.tiff`, `.tif`
- SHA256 前 1KB 去重，避免重复导入
- 错误隔离：单张图片失败不影响其余处理
- 完成后输出统计摘要（成功 / 跳过 / 失败 / 耗时）

---

## ⚙️ 配置参考

所有配置通过 `.env` 文件或环境变量管理。

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DATABASE_URL` | `postgresql://user:password@localhost:5432/ai_image_search` | PostgreSQL 连接串 |
| `PGVECTOR_EXTENSION` | `true` | 是否自动创建 pgvector 扩展 |
| `RESNET_MODEL` | `resnet50` | ResNet 变体 (resnet18/34/50/101) |
| `YOLO_MODEL` | `yolov8n.pt` | YOLO 模型 (yolov8n/s/m/l) |
| `DEEP_VECTOR_DIM` | `2048` | ResNet-50 输出维度 |
| `ML_VECTOR_DIM` | `1858` | HSV(94) + HOG(1764) 合计维度 |
| `ML_HOG_SQUARE_SIZE` | `64` | HOG 计算时的方形缩放尺寸 |
| `IMAGE_MAX_SIZE` | `1024` | 图片处理最大边长 |
| `THUMBNAIL_SIZE` | `256` | 缩略图尺寸 |
| `API_HOST` | `0.0.0.0` | 绑定地址 |
| `API_PORT` | `8000` | 绑定端口 |
| `DEBUG` | `false` | 调试模式（SQL 回显 + 详细日志） |

---

## 🐳 Docker 部署（可选）

如果你的环境没有 PostgreSQL，可用 Docker 一键启动。

```bash
# 仅启动数据库（推荐 — API 用 python run.py 本地跑，方便调试）
docker compose up -d db

# 或启动全部服务（API + DB 都在容器内）
docker compose up -d

# 查看日志
docker compose logs -f

# 停止
docker compose down
```

| 服务 | 镜像 | 端口 |
|------|------|------|
| `db` | `pgvector/pgvector:pg16` | `5432` |
| `api` | 本地构建 (Dockerfile) | `8000` |

---

## 👩‍💻 开发指南

### 添加新的特征提取器

1. 在 `core/` 下创建新模块（参考 `ml_engine.py` 的接口风格）
2. 实现 `extract_xxx(image_path) -> np.ndarray` 方法
3. 在 `backend/database/models.py` 中添加新的 `Vector(N)` 列
4. 在 `backend/database/crud.py` 的 `query_similar_images` 中添加 `vector_type` 分支
5. 在 `backend/main.py` 的 upload/search 端点中添加对应逻辑
6. 更新 `config/settings.py` 中的维度常量

### 修改特征维度

1. 修改 `config/settings.py` 中的 `ML_VECTOR_DIM` 或 `DEEP_VECTOR_DIM`
2. 删除并重建数据库表（当前无 Alembic 迁移）
3. 重新导入所有图片

### 切换 ResNet 变体

```bash
# .env 中设置
RESNET_MODEL=resnet101   # 更大、更准、更慢
RESNET_MODEL=resnet18    # 更小、更快、精度略低
```

注意：修改后需重建数据库并重新导入。

---

## ❓ 常见问题

<details>
<summary><b>macOS: PostgreSQL 启动后 pgvector 扩展找不到</b></summary>

症状：`CREATE EXTENSION vector` 报错或 `vector.control` 找不到。

原因：Homebrew 安装 pgvector 后，`.dylib` 可能没有链接到 PostgreSQL 的 lib 目录。

```bash
# 查看 pgvector 安装位置
brew list pgvector | grep dylib
# → /opt/homebrew/Cellar/pgvector/0.8.5/lib/postgresql@17/vector.dylib

# 检查 PostgreSQL 是否能找到
ls /opt/homebrew/lib/postgresql@17/vector.dylib

# 如果没有，手动创建符号链接
ln -sf /opt/homebrew/Cellar/pgvector/*/lib/postgresql@17/vector.dylib \
       /opt/homebrew/lib/postgresql@17/vector.dylib

# 重启 PostgreSQL
brew services restart postgresql@17
```
</details>

<details>
<summary><b>启动时 SSL 证书错误 (macOS)</b></summary>

```bash
pip install certifi
```
</details>

<details>
<summary><b>pgvector 索引创建失败：维度超过 2000</b></summary>

pgvector 0.8.5 中 HNSW 索引最大支持 2000 维。`color_hog_vector` (1858-d) 可建索引；
`deep_vector` (2048-d) 使用顺序扫描。数据量 < 10 万时性能足够。

升级 pgvector ≥ 0.9 可支持 >2000 维索引。
</details>

<details>
<summary><b>首次运行 YOLO 测试很慢</b></summary>

YOLOv8n.pt 模型文件（~6 MB）首次调用时自动下载，测试运行一次后缓存到本地。

```bash
pytest -m "not yolo"   # 跳过 YOLO 测试
```
</details>

<details>
<summary><b>端口 8000 已被占用</b></summary>

```bash
lsof -ti:8000 | xargs kill -9          # 释放端口
python run.py --port 9000              # 或换端口
```
</details>

<details>
<summary><b>Streamlit 启动后无法连接数据库</b></summary>

Streamlit 读取项目根目录的 `.env` 文件。确保 `.env` 中的 `DATABASE_URL` 正确：

```bash
cat .env | grep DATABASE_URL
# → DATABASE_URL=postgresql://user:password@localhost:5432/ai_image_search
```
</details>

<details>
<summary><b>Docker: 数据持久化</b></summary>

`docker-compose.yml` 中已配置 `pgdata` 命名卷，容器重启后数据保留。

```bash
docker compose down -v   # ⚠️ 清除所有数据
```
</details>

---

## 📋 开发计划

- [x] 项目结构搭建
- [x] 核心算法模块 (MLEngine / DLEngine / ResNet / YOLO)
- [x] 数据库层 (pgvector + SQLAlchemy + CRUD + HNSW)
- [x] API 端点 (upload / search / search-by-image)
- [x] Web 前端 (HTML/CSS/JS 上传 + 以图搜图)
- [x] Streamlit 演示前端 (检测可视化 + ML vs DL 对比)
- [x] 前后端对接 + 静态文件服务
- [x] 测试套件 (108 tests, 100% pass)
- [x] Docker 容器化
- [x] 批量导入脚本
- [ ] 图片列表 + 删除 API (`GET/DELETE /api/images/{id}`)
- [ ] 标签管理 CRUD
- [ ] 用户认证 (JWT)
- [ ] Alembic 数据库迁移
- [ ] 异步图像处理 (BackgroundTasks / Celery)
- [ ] deep_vector HNSW 索引（需 pgvector ≥ 0.9）

---

## 📄 License

MIT
