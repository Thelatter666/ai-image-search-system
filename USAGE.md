# 📖 AI 图像搜索系统 — 使用手册

> 版本 0.1.0 | 最后更新 2026-07-09

---

## 目录

- [1. 系统概览](#1-系统概览)
- [2. 环境准备](#2-环境准备)
- [3. 启动系统](#3-启动系统)
- [4. Web 前端 (FastAPI)](#4-web-前端-fastapi)
- [5. Streamlit 演示前端](#5-streamlit-演示前端)
- [6. 批量导入图片](#6-批量导入图片)
- [7. API 接口详解](#7-api-接口详解)
- [8. 两种检索方法对比](#8-两种检索方法对比)
- [9. 常见问题](#9-常见问题)

---

## 1. 系统概览

本系统提供两个前端界面，共享同一套后端引擎和数据库：

```
┌──────────────────────────────────────────────────┐
│                  浏览器访问                        │
│         http://localhost:8000  (Web 前端)           │
│         http://localhost:8501  (Streamlit 演示)      │
└────────────┬─────────────────────────────────────┘
             │
    ┌────────┴────────┐
    │   FastAPI 后端    │  ← 端口 8000
    │   backend.main   │
    └────┬───────┬─────┘
         │       │
    ┌────┴──┐ ┌──┴──────────┐
    │ 核心引擎│ │  PostgreSQL  │
    │ YOLO  │ │  + pgvector  │
    │ ResNet│ │  向量检索     │
    │ HSV   │ │              │
    │ HOG   │ └──────────────┘
    └───────┘
```

| 前端 | 地址 | 用途 |
|---|---|---|
| **Web 前端 (FastAPI)** | `http://localhost:8000` | 生产级界面：上传图片、以图搜图、浏览图库 |
| **Streamlit 演示** | `http://localhost:8501` | 演示 & 分析：YOLO 检测可视化、ML vs DL 对比、智能分析 |
| **API 文档 (Swagger)** | `http://localhost:8000/docs` | 交互式 API 文档，可直接在浏览器中调试接口 |

---

## 2. 环境准备

### 2.1 前置条件

- Python 3.10+
- PostgreSQL 17 + pgvector 扩展
- 至少 2GB 可用内存（加载 YOLO + ResNet 模型）

### 2.2 本机环境确认

```bash
# 确认 Python 版本
.venv/bin/python --version          # 应为 Python 3.12.x

# 确认 PostgreSQL 运行中
brew services list | grep postgresql  # 应显示 started

# 确认 pgvector 扩展已启用
psql -U user -d ai_image_search -c "SELECT * FROM pg_extension WHERE extname='vector';"
# 应返回一行记录
```

如果 PostgreSQL 未启动：

```bash
brew services start postgresql@17
```

---

## 3. 启动系统

### 3.1 启动后端服务（必须）

```bash
cd /Users/happy/Desktop/ai-image-search-system

# 终端 1：启动 FastAPI 后端
.venv/bin/python run.py --reload
```

启动成功标志：

```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Started reloader process
```

验证后端正常：

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}
```

### 3.2 启动 Streamlit 演示（可选）

```bash
# 终端 2：启动 Streamlit 前端
.venv/bin/streamlit run frontend/app.py
```

首次启动需要等待模型加载（约 10-30 秒），终端会显示：

```
🔧 加载 DLEngine (YOLO + ResNet-50) 和 MLEngine (HSV + HOG) …
✅ 模型加载完成
```

### 3.3 导入测试图片

在使用搜索功能之前，需要先导入一些图片到数据库：

```bash
# 导入 data/raw/ 目录下的所有图片（默认目录）
.venv/bin/python scripts/batch_import.py

# 或导入指定目录
.venv/bin/python scripts/batch_import.py --dir ~/Pictures

# 仅扫描不导入（预览模式）
.venv/bin/python scripts/batch_import.py --dir ~/Pictures --dry-run
```

---

## 4. Web 前端 (FastAPI)

访问 `http://localhost:8000`，你将看到：

### 4.1 页面布局

```
┌─────────────────────────────────────────────┐
│  🔍 AI Image Search                         │
│  ┌─────────────┐  ┌─────────────────────┐   │
│  │  上传区域     │  │   检索结果网格        │   │
│  │             │  │                     │   │
│  │  [拖拽或点击] │  │  🖼  🖼  🖼  🖼      │   │
│  │  上传图片    │  │                     │   │
│  │             │  │  🖼  🖼  🖼  🖼      │   │
│  └─────────────┘  └─────────────────────┘   │
└─────────────────────────────────────────────┘
```

### 4.2 上传图片

1. 点击或拖拽图片到左侧上传区域
2. 支持的格式：JPG、JPEG、PNG、WebP、BMP
3. 上传后系统自动完成：
   - YOLO 目标检测
   - ML 特征提取（HSV 颜色直方图 + HOG 纹理）
   - DL 特征提取（ResNet-50 深度特征）
   - 入库存储

### 4.3 以图搜图

上传图片后，系统自动展示相似图片结果：

- **左侧**：上传的原图 + 检测到的目标信息
- **右侧**：相似图片网格，每张卡片显示相似度分数

### 4.4 方法切换

在搜索栏上方可以切换检索方法：

| 方法 | 说明 | 适用场景 |
|---|---|---|
| **深度特征 (DL)** | ResNet-50 语义特征 | 内容相似（物体、场景） |
| **传统特征 (ML)** | HSV+HOG 视觉特征 | 外观相似（颜色、纹理） |
| **融合 (Fusion)** | 两种特征加权组合 | 综合匹配 |

---

## 5. Streamlit 演示前端

访问 `http://localhost:8501`，这是更丰富的演示界面。

### 5.1 首次打开（未上传图片）

首页显示三个功能卡片和数据库概况：

- 📊 **数据库图片数**：当前已入库的图片总量
- 🧠 **深度特征维度**：2048 维
- 🎨 **传统特征维度**：1858 维

如果数据库为空，显示「🔴 数据库离线」或计数为 0。

### 5.2 上传图片 & 目标检测

**操作步骤：**

1. 在左侧边栏点击「📤 上传图片」，选择一张图片
2. 系统自动进行 YOLO 目标检测
3. 主面板显示：
   - **左侧**：标注了边界框的原图（每个检测到的目标用不同颜色标识）
   - **右侧**：检测结果列表（类别、置信度、边界框坐标）

**边界框颜色说明：**

- 每种物体类别分配一种颜色
- 边界框粗细 3px，带标签文字和置信度分数
- 标签背景与边框同色，文字为白色

**检测信息区展示：**

- 特征向量维度（ML 1858-d / DL 2048-d）
- 图片原始尺寸
- 检测到的所有物体类别汇总

### 5.3 相似度检索对比

这是 Streamlit 前端的核心亮点。提供三种查看模式：

#### 模式 1：⚖️ 并排对比（默认）

左右两栏分别展示同一查询图片下两种方法的 Top-5 结果：

| 左栏 | 右栏 |
|---|---|
| 🎨 传统机器学习 (HSV+HOG) | 🧠 深度学习 (ResNet-50) |
| 1858 维组合向量 | 2048 维 L2 归一化向量 |
| 基于颜色 + 纹理匹配 | 基于语义 + 内容匹配 |

每张结果卡片包含：
- 排名徽章（颜色编码：#1 到 #5）
- 缩略图
- 相似度分数和标签（高度相似 / 中等相似 / 低相似度）
- 检测到的物体标签
- 图片 ID 和文件名

**相似度标签颜色：**
- 🟢 绿色 (≥ 0.85)：高度相似
- 🟡 黄色 (0.60 ~ 0.85)：中等相似
- ⚫ 灰色 (< 0.60)：低相似度

#### 模式 2：🎨 ML 结果

仅展示传统机器学习方法的 Top-5 检索结果，适合专注于颜色/纹理匹配。

#### 模式 3：🧠 DL 结果

仅展示深度学习方法的 Top-5 检索结果，适合专注于语义/内容匹配。

### 5.4 智能分析

当数据库有数据且检索结果非空时，页面底部自动生成分析报告：

#### 统计指标（4 列）

| 指标 | 说明 |
|---|---|
| 🎨 ML 最高相似度 | 传统方法返回的最高匹配分数 |
| 🧠 DL 最高相似度 | 深度方法返回的最高匹配分数 |
| 🔄 Top-5 重叠数 | 两种方法结果中相同的图片数 |
| 🏆 最高匹配优胜方 | 哪种方法给出了更高的 Top-1 分数 |

#### 结果解读

根据 ML 和 DL 的得分差距（阈值 0.05），自动判断并展示：

**情况 1：ML 更强 (ML 得分 > DL 得分 + 0.05)**
- 说明查询图片具有鲜明的颜色和纹理特征
- 列举 HSV+HOG 擅长的场景

**情况 2：DL 更强 (DL 得分 > ML 得分 + 0.05)**
- 说明查询图片包含可识别的语义内容
- 列举 ResNet-50 擅长的场景

**情况 3：二者相当 (差值 ≤ 0.05)**
- 说明图片同时具备视觉特征和语义内容
- 列举常见的折中场景

#### 重叠分析

- **高度共识 (≥ 3/5)**：两种方法高度一致，匹配结果可靠
- **部分共识 (1-2/5)**：有一定交叉但差异明显，各自捕捉不同维度
- **零重叠 (0/5)**：返回完全不同结果，获得互补视角

#### 场景选择指南

一张总结表，列出 7 种常见应用场景分别推荐哪种方法。

---

## 6. 批量导入图片

### 6.1 基本用法

```bash
cd /Users/happy/Desktop/ai-image-search-system

# 导入 data/raw/ 目录下的所有图片
.venv/bin/python scripts/batch_import.py
```

### 6.2 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--dir` | 路径 | `data/raw/` | 要扫描的图片目录 |
| `--dry-run` | 开关 | 关闭 | 仅扫描预览，不入库 |
| `--overwrite` | 开关 | 关闭 | 覆盖已存在的同名图片 |
| `--no-detection` | 开关 | 关闭 | 跳过 YOLO 目标检测（更快） |
| `--method` | 选项 | `both` | 特征提取方法：`ml` / `dl` / `both` |
| `--verbose` / `-v` | 开关 | 关闭 | 详细日志输出 |

### 6.3 使用示例

```bash
# 预览：看看某目录有多少图片、大小如何
.venv/bin/python scripts/batch_import.py --dir ~/Downloads/photos --dry-run

# 仅提取深度特征（跳过 HSV+HOG），加速导入
.venv/bin/python scripts/batch_import.py --dir ~/Pictures --method dl

# 跳过目标检测，仅提取特征（最快速度）
.venv/bin/python scripts/batch_import.py --dir ~/Pictures --no-detection

# 强制重新导入（即使指纹已存在）
.venv/bin/python scripts/batch_import.py --dir ~/Pictures --overwrite

# 启用详细日志查看每一步
.venv/bin/python scripts/batch_import.py --dir ~/Pictures -v
```

### 6.4 导入流程

每张图片的处理流程：

```
扫描目录 → 收集图片 → SHA256指纹去重 → 复制到storage/ (UUID命名)
    → YOLO目标检测 → ML特征提取 → DL特征提取 → 写入PostgreSQL
```

### 6.5 支持的图片格式

| 格式 | 扩展名 |
|---|---|
| JPEG | `.jpg` `.jpeg` |
| PNG | `.png` |
| WebP | `.webp` |
| BMP | `.bmp` |
| GIF | `.gif` |
| TIFF | `.tiff` `.tif` |

### 6.6 去重机制

系统使用 **文件大小 + 前 1KB 的 SHA256 哈希** 作为指纹进行去重：

- 相同指纹的图片只导入一次
- 使用 `--overwrite` 可跳过此检查
- 导入完成后新指纹自动加入索引

### 6.7 输出示例

```
12:00:01 | INFO    | Scanning: /Users/happy/Pictures
12:00:01 | INFO    | Found 42 image(s) with supported extensions
12:00:02 | INFO    | 🔧 Loading MLEngine (HSV + HOG) …
12:00:05 | INFO    | 🔧 Loading DLEngine (YOLO + ResNet-50) …
12:00:15 | INFO    | 🔧 Initializing database …
12:00:15 | INFO    | 🔍 Indexing existing images for dedup …
12:00:15 | INFO    |    15 existing fingerprint(s) indexed
12:00:16 | INFO    | [  1/ 42] photo1.jpg  (245.3 KB)
12:00:16 | INFO    |          📦 Detected: person(0.92), car(0.87)
12:00:17 | INFO    |          ✅ Inserted — id=16, objects=2
...
12:02:30 | INFO    | ============================================================
12:02:30 | INFO    | Import complete in 149.3 seconds
12:02:30 | INFO    |   ✅ Success: 25
12:02:30 | INFO    |   ⏭  Skipped: 15
12:02:30 | INFO    |   ❌ Failed:  2
12:02:30 | INFO    |   📁 Total:   42
12:02:30 | INFO    | ============================================================
```

---

## 7. API 接口详解

### 7.1 健康检查

```bash
GET http://localhost:8000/health
```

**响应示例：**

```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

### 7.2 上传图片

```bash
POST http://localhost:8000/api/upload
Content-Type: multipart/form-data
```

**参数：**

| 参数 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | file | 是 | 图片文件 |

**curl 示例：**

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@/path/to/your/image.jpg"
```

**成功响应 (200)：**

```json
{
  "status": "indexed",
  "image_id": 42,
  "filename": "a1b2c3d4e5f6.jpg",
  "detections": [
    {
      "label": "person",
      "confidence": 0.95,
      "bbox": [120, 80, 400, 600]
    },
    {
      "label": "dog",
      "confidence": 0.88,
      "bbox": [50, 300, 200, 500]
    }
  ],
  "classification": {
    "top_category": "animal",
    "confidence": 0.72
  }
}
```

**错误响应 (400)：**

```json
{
  "detail": "Invalid file type. Only image files are accepted."
}
```

### 7.3 按图片 ID 搜索相似图片

```bash
GET http://localhost:8000/api/search?image_id={id}&method={method}&top_k={k}&metric={metric}
```

**参数：**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `image_id` | int | 是 | — | 查询图片的数据库 ID |
| `method` | string | 否 | `dl` | 检索方法：`ml` / `dl` / `both` |
| `top_k` | int | 否 | `5` | 返回结果数量 |
| `metric` | string | 否 | `cosine` | 距离度量：`cosine` / `euclidean` |

**curl 示例：**

```bash
# 用深度特征搜索与图片 #1 最相似的 5 张图片
curl "http://localhost:8000/api/search?image_id=1&method=dl&top_k=5"

# 用传统特征搜索，欧氏距离
curl "http://localhost:8000/api/search?image_id=1&method=ml&metric=euclidean"

# 同时返回两种方法的结果
curl "http://localhost:8000/api/search?image_id=1&method=both&top_k=10"
```

**成功响应 (200)：**

```json
{
  "query_id": 1,
  "method": "dl",
  "metric": "cosine",
  "results": [
    {
      "id": 5,
      "filename": "b2c3d4e5f6a1.jpg",
      "similarity": 0.9321,
      "detected_objects": [
        {"label": "person", "confidence": 0.91}
      ]
    },
    {
      "id": 12,
      "filename": "c3d4e5f6a1b2.jpg",
      "similarity": 0.8756,
      "detected_objects": []
    }
  ]
}
```

**错误响应 (404)：**

```json
{
  "detail": "Image with id 999999 not found"
}
```

### 7.4 按上传图片搜索（以图搜图）

```bash
POST http://localhost:8000/api/search/by-image
Content-Type: multipart/form-data
```

**参数：**

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `file` | file | 是 | — | 查询图片文件 |
| `method` | string | 否 | `dl` | 检索方法：`ml` / `dl` / `both` |
| `top_k` | int | 否 | `5` | 返回结果数量 |
| `metric` | string | 否 | `cosine` | 距离度量：`cosine` / `euclidean` |

**curl 示例：**

```bash
# 用深度特征以图搜图
curl -X POST http://localhost:8000/api/search/by-image \
  -F "file=@/path/to/query.jpg" \
  -F "method=dl" \
  -F "top_k=5"

# 用传统特征，返回 10 个结果
curl -X POST http://localhost:8000/api/search/by-image \
  -F "file=@/path/to/query.jpg" \
  -F "method=ml" \
  -F "top_k=10"
```

**成功响应 (200)：**

```json
{
  "query_filename": "query.jpg",
  "method": "dl",
  "metric": "cosine",
  "results": [
    {
      "id": 8,
      "filename": "d4e5f6a1b2c3.jpg",
      "similarity": 0.9102,
      "detected_objects": [
        {"label": "car", "confidence": 0.94}
      ]
    }
  ]
}
```

### 7.5 API 错误码速查

| 状态码 | 含义 | 常见原因 |
|---|---|---|
| 200 | 成功 | — |
| 400 | 请求参数错误 | 非图片文件、无效的 method 值 |
| 404 | 资源不存在 | image_id 不存在于数据库 |
| 422 | 请求格式错误 | 缺少必填参数 |
| 500 | 服务器内部错误 | 数据库连接失败、模型推理异常 |

---

## 8. 两种检索方法对比

### 8.1 技术对比

| 维度 | 传统 ML (HSV+HOG) | 深度学习 (ResNet-50) |
|---|---|---|
| **向量维度** | 1858-d (94 + 1764) | 2048-d |
| **特征类型** | 颜色分布 + 梯度方向 | CNN 高层语义 |
| **归一化** | 标准化 | L2 归一化 |
| **提取速度** | 快 (~50ms) | 较慢 (~200ms) |
| **内存占用** | 低 | 较高（GPU 推荐） |
| **匹配粒度** | 像素级视觉特征 | 物体级语义概念 |

### 8.2 场景推荐

| 你想要... | 推荐方法 | 原因 |
|---|---|---|
| 找颜色相近的图片 | 🎨 ML | HSV 直接编码颜色 |
| 找内容相似的图片 | 🧠 DL | ResNet 理解物体语义 |
| 匹配纹理/图案 | 🎨 ML | HOG 捕获梯度模式 |
| 匹配物体类别 | 🧠 DL | ImageNet 预训练知识 |
| 同一商品不同角度 | 🧠 DL | 物体身份跨视角不变 |
| Logo 或图标 | 🎨 ML | 鲜明的颜色和简单边缘 |
| 风景/建筑 | 两者均可 | 颜色与场景天然关联 |

### 8.3 结果解读技巧

- **高重叠 + 高相似度**：图片在视觉和语义上都非常匹配，结果可信
- **低重叠 + ML 分高**：图片的颜色/纹理与查询相似，但内容不同——谨慎用于语义搜索
- **低重叠 + DL 分高**：图片的内容与查询相似，但视觉风格不同——适合跨风格检索
- **两者均分低**：数据库中可能没有与查询图片相似的图片，建议扩充图库

---

## 9. 常见问题

### 9.1 数据库连接失败

**症状**：启动后端时显示 `database connection failed`

**解决步骤**：

```bash
# 1. 确认 PostgreSQL 正在运行
brew services list | grep postgresql

# 2. 如果未运行，启动它
brew services start postgresql@17

# 3. 确认数据库存在
psql -U user -l | grep ai_image_search

# 4. 如果数据库不存在，创建它
psql -U user -c "CREATE DATABASE ai_image_search;"

# 5. 确认 pgvector 扩展已启用
psql -U user -d ai_image_search -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 9.2 Streamlit 卡在「正在加载 AI 模型」

首次启动需要下载模型文件（如果尚未下载）：

- `yolov8n.pt`：约 6 MB，YOLO 目标检测
- ResNet-50 权重：约 98 MB，通过 torchvision 自动下载

加载时间取决于网络和硬件（通常 10-30 秒）。如果长时间无响应：

```bash
# 检查模型文件是否存在
ls -lh yolov8n.pt

# 如果在国内，可能需要设置 PyTorch 镜像
export HF_ENDPOINT=https://hf-mirror.com
```

### 9.3 搜索返回空结果

**可能原因和解决方法：**

1. **数据库为空** — 先运行批量导入脚本导入图片
   ```bash
   .venv/bin/python scripts/batch_import.py --dir ~/Pictures
   ```

2. **图片仅提取了部分特征** — 确保导入时使用了 `--method both`（默认值）

3. **相似度阈值过高** — 目前系统返回 Top-K 结果，不设最低阈值，空结果说明数据库确实没有图片

### 9.4 端口被占用

**症状**：`Address already in use` 或 `Port 8000 is already in use`

```bash
# 查找占用 8000 端口的进程
lsof -i :8000

# 终止该进程
kill -9 <PID>

# 或使用其他端口启动
.venv/bin/python run.py --port 8001
```

### 9.5 图片上传失败

**常见原因：**

- 文件格式不支持（仅支持 JPG/PNG/WebP/BMP/GIF/TIFF）
- 文件损坏或不是有效图片
- 文件过大导致超时（默认无大小限制）

**验证图片文件：**

```bash
# macOS 查看图片信息
sips -g all /path/to/image.jpg
```

### 9.6 特征提取失败

如果某张图片在批量导入时显示 `No features extracted — skipping`：

- 图片可能损坏或格式异常
- 尝试用其他软件重新保存该图片
- 查看详细日志：加 `-v` 参数运行导入脚本

### 9.7 如何重置数据库

```bash
# 1. 清空图片表（保留结构）
psql -U user -d ai_image_search -c "DELETE FROM images;"

# 2. 清空存储目录
rm -f /Users/happy/Desktop/ai-image-search-system/storage/*

# 3. 重新导入
.venv/bin/python scripts/batch_import.py --dir ~/Pictures
```

---

## 附录：快速命令参考

```bash
# === 启动 ===
.venv/bin/python run.py --reload              # 后端 (端口 8000)
.venv/bin/streamlit run frontend/app.py       # Streamlit (端口 8501)

# === 导入图片 ===
.venv/bin/python scripts/batch_import.py                        # 默认目录
.venv/bin/python scripts/batch_import.py --dir ~/Pictures       # 指定目录
.venv/bin/python scripts/batch_import.py --dry-run              # 预览模式
.venv/bin/python scripts/batch_import.py --no-detection         # 跳过检测

# === 测试 ===
.venv/bin/python -m pytest -v                  # 全部测试
.venv/bin/python -m pytest tests/test_api.py -v  # 仅 API 测试

# === API 调试 ===
curl http://localhost:8000/health              # 健康检查
curl -X POST http://localhost:8000/api/upload -F "file=@image.jpg"  # 上传
curl "http://localhost:8000/api/search?image_id=1&method=dl"         # 搜索

# === 数据库 ===
brew services start postgresql@17             # 启动 PostgreSQL
brew services stop postgresql@17              # 停止 PostgreSQL
psql -U user -d ai_image_search               # 连接数据库
psql -U user -d ai_image_search -c "SELECT count(*) FROM images;"  # 查看图片数
```

---

> 更多技术细节请参阅 [README.md](README.md)
