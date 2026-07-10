-- ============================================================================
-- AI Image Search System — Database Schema (PostgreSQL 16 + pgvector)
-- ============================================================================

-- 启用 pgvector 扩展
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- images 表
-- ============================================================================
CREATE TABLE IF NOT EXISTS images (
    id              SERIAL PRIMARY KEY,
    filename        VARCHAR(255) NOT NULL,
    file_path       TEXT NOT NULL,
    detected_objects JSONB DEFAULT '[]'::jsonb,   -- YOLO 检测结果
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- 向量字段
    -- 传统 ML 特征：颜色直方图 (94) + HOG 64×64 (1764) = 1858 维
    color_hog_vector vector(1858),
    -- 深度学习特征：ResNet-50 = 2048 维
    deep_vector      vector(2048)
);

-- ============================================================================
-- 索引
-- ============================================================================

-- 文件名索引
CREATE INDEX IF NOT EXISTS idx_images_filename ON images (filename);

-- HNSW 索引用于向量相似度检索
-- 余弦距离索引（<=> 操作符）
-- 注意：pgvector 0.8.5 中 HNSW/IVFFlat 索引最多支持 2000 维。
-- color_hog_vector (1858-d) 可建 HNSW；deep_vector (2048-d) 暂不支持索引，
-- 查询时使用顺序扫描（数据量小时性能足够；生产环境可降至 ≤2000 维或做 PCA）。
-- 升级 pgvector ≥ 0.9 可支持 >2000 维索引。

CREATE INDEX IF NOT EXISTS idx_images_color_hog_vector
    ON images USING hnsw (color_hog_vector vector_cosine_ops);

-- deep_vector (2048-d) 超过 pgvector 0.8.5 HNSW 最大 2000 维限制，不建索引
-- 如需索引，请升级 pgvector 或改用 IVFFlat / PCA 降维

-- 如果需要欧氏距离检索，可以额外创建 L2 索引：
-- CREATE INDEX idx_images_color_hog_vector_l2
--     ON images USING hnsw (color_hog_vector vector_l2_ops);

-- ============================================================================
-- 常用查询示例
-- ============================================================================

-- 余弦相似度检索（deep_vector）
-- SELECT id, filename, deep_vector <=> '[...]'::vector AS distance
-- FROM images
-- ORDER BY distance ASC
-- LIMIT 5;

-- 欧氏距离检索
-- SELECT id, filename, deep_vector <-> '[...]'::vector AS distance
-- FROM images
-- ORDER BY distance ASC
-- LIMIT 5;

-- 内积相似度检索（<#> 操作符，越小越相似）
-- SELECT id, filename, deep_vector <#> '[...]'::vector AS negative_ip
-- FROM images
-- ORDER BY negative_ip ASC
-- LIMIT 5;
