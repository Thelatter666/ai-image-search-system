# 🚀 启动指南 (本机)

> 已就绪：Python 3.12 · PostgreSQL 17 + pgvector 0.8.5 · 端口 8000/8501 空闲

---

## 一次启动

```bash
cd /Users/happy/Desktop/ai-image-search-system

# 终端 1：后端服务 (占用 8000)
.venv/bin/python run.py --reload

# 终端 2：Streamlit 演示 (占用 8501)
.venv/bin/streamlit run frontend/app.py
```

## 浏览器访问

| 地址 | 用途 |
|------|------|
| http://localhost:8000 | Web 前端 — 上传 + 以图搜图 |
| http://localhost:8000/docs | API 文档 (Swagger) |
| http://localhost:8501 | Streamlit — YOLO 检测可视化 + ML vs DL 对比 |

## 导入图片

```bash
# 放图片到 data/raw/，然后：
.venv/bin/python scripts/batch_import.py

# 或指定其他目录
.venv/bin/python scripts/batch_import.py --dir ~/Pictures
```

## 运行测试

```bash
.venv/bin/python -m pytest -v
```

---

> 完整文档：[README.md](README.md)
