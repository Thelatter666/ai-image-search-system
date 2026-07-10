/**
 * AI Image Search System — Frontend logic.
 *
 * Premium Dark Edition · Liquid Glass + AI Vision Lens
 *
 * API Endpoints:
 *   POST /api/upload          — Upload & index a single image
 *   POST /api/upload/batch    — Batch upload & index multiple images
 *   POST /api/search/by-image — Search by uploading a query image
 *   GET  /api/images          — List all indexed images (paginated)
 *   DELETE /api/images/{id}   — Delete an image
 */

const API_BASE = "";

// ═══════════════════════════════════════════════════════════════════
// Hero Canvas — Floating Particle Field
// ═══════════════════════════════════════════════════════════════════

(function() {
    const c = document.getElementById('hero-canvas');
    if (!c) return;
    const ctx = c.getContext('2d');
    let W, H, particles;
    const PARTICLE_COUNT = 100;

    function resize() {
        const r = c.parentElement.getBoundingClientRect();
        W = c.width = r.width;
        H = c.height = r.height;
    }

    class Particle {
        constructor() { this.reset(); this.y = Math.random() * H; }
        reset() {
            this.x = Math.random() * W;
            this.y = -20;
            this.size = Math.random() * 2.2 + 0.6;
            this.speedY = Math.random() * 0.6 + 0.2;
            this.speedX = (Math.random() - 0.5) * 0.4;
            this.opacity = Math.random() * 0.5 + 0.12;
            this.hue = ['#8B5CF6','#EC4899','#06B6D4','#10B981'][Math.floor(Math.random()*4)];
        }
        update() {
            this.y += this.speedY;
            this.x += this.speedX + Math.sin(this.y * 0.008) * 0.35;
            if (this.y > H + 20) this.reset();
            if (this.x < -20) this.x = W + 20;
            if (this.x > W + 20) this.x = -20;
        }
        draw() {
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.size, 0, Math.PI*2);
            ctx.fillStyle = this.hue;
            ctx.globalAlpha = this.opacity;
            ctx.fill();
        }
    }

    function init() { resize(); particles = Array.from({length: PARTICLE_COUNT}, () => new Particle()); }
    function loop() {
        ctx.clearRect(0, 0, W, H);
        particles.forEach(p => { p.update(); p.draw(); });
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 90) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.strokeStyle = '#8B5CF6';
                    ctx.globalAlpha = 0.05 * (1 - dist / 90);
                    ctx.lineWidth = 0.5;
                    ctx.stroke();
                }
            }
        }
        ctx.globalAlpha = 1;
        requestAnimationFrame(loop);
    }
    window.addEventListener('resize', resize);
    init(); loop();
})();

// ═══════════════════════════════════════════════════════════════════
// DOM refs — Query / Search (main flow)
// ═══════════════════════════════════════════════════════════════════

const searchForm = document.getElementById("search-form");
const searchInput = document.getElementById("search-input");
const searchBtn = document.getElementById("search-btn");
const searchStatus = document.getElementById("search-status");
const queryDropZone = document.getElementById("query-drop-zone");

// Hero & Results container
const heroSection = document.getElementById("hero-section");
const resultsContainer = document.getElementById("results-container");

// Query detection preview
const queryDetectionPreview = document.getElementById("query-detection-preview");
const queryImage = document.getElementById("query-image");
const queryCanvas = document.getElementById("query-canvas");
const queryDetectionInfo = document.getElementById("query-detection-info");

// Results
const resultsSection = document.getElementById("results-section");
const resultsGrid = document.getElementById("results-grid");
const fusionResultsRow = document.getElementById("fusion-results-row");
const fusionResultsScroll = document.getElementById("fusion-results-scroll");
const comparePanels = document.getElementById("compare-panels");
const mlResultsGrid = document.getElementById("ml-results-grid");
const dlResultsGrid = document.getElementById("dl-results-grid");

// Analysis
const analysisSection = document.getElementById("analysis-section");
const analysisStats = document.getElementById("analysis-stats");
const analysisInsight = document.getElementById("analysis-insight");
const analysisOverlap = document.getElementById("analysis-overlap");

// Drawer
const storageDrawer = document.getElementById("storage-drawer");
const drawerBackdrop = document.getElementById("drawer-backdrop");
const drawerClose = document.getElementById("drawer-close");

// Single upload (in drawer)
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const uploadForm = document.getElementById("upload-form");
const uploadStatus = document.getElementById("upload-status");

// Batch upload (in drawer)
const batchDropZone = document.getElementById("batch-drop-zone");
const batchFileInput = document.getElementById("batch-file-input");
const batchUploadBtn = document.getElementById("batch-upload-btn");
const batchUploadForm = document.getElementById("batch-upload-form");
const batchFileList = document.getElementById("batch-file-list");
const batchUploadStatus = document.getElementById("batch-upload-status");

// Gallery (in drawer)
const galleryGrid = document.getElementById("gallery-grid");
const galleryCount = document.getElementById("gallery-count");
const galleryPagination = document.getElementById("gallery-pagination");
const galleryRefreshBtn = document.getElementById("gallery-refresh-btn");

// ===================================================================
// State
// ===================================================================

let galleryPage = 0;
const GALLERY_PAGE_SIZE = 24;
let galleryTotalCount = 0;
let batchFiles = [];
let isDrawerOpen = false;
let galleryLoaded = false;
let storageImageCount = 0;
let hasSearched = false;

// ===================================================================
// Helpers
// ===================================================================

function escapeHTML(str) {
    const div = document.createElement("div");
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
}

function escapeXML(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

// ===================================================================
// Hero / Results Navigation
// ===================================================================

function scrollToResults() {
    hasSearched = true;
    if (resultsContainer) {
        resultsContainer.classList.add("visible");
    }
    // Small delay so the container renders before scrolling
    setTimeout(() => {
        if (resultsContainer) {
            resultsContainer.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    }, 100);
}

function resetToHero() {
    hasSearched = false;
    if (resultsContainer) {
        resultsContainer.classList.remove("visible");
    }
    if (heroSection) {
        heroSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    // Hide results sections
    if (resultsSection) resultsSection.hidden = true;
    if (analysisSection) analysisSection.hidden = true;
    if (queryDetectionPreview) queryDetectionPreview.hidden = true;
    if (searchStatus) searchStatus.textContent = "";
}

// ===================================================================
// Drawer Logic
// ===================================================================

function openDrawer() {
    if (isDrawerOpen) return;
    isDrawerOpen = true;
    storageDrawer.classList.add("open");
    document.body.style.overflow = "hidden";

    if (!galleryLoaded) {
        loadGallery(0);
        galleryLoaded = true;
    }
    fetchStorageCount();
}

function closeDrawer() {
    if (!isDrawerOpen) return;
    isDrawerOpen = false;
    storageDrawer.classList.remove("open");
    document.body.style.overflow = "";
}

function toggleDrawer() {
    if (isDrawerOpen) {
        closeDrawer();
    } else {
        openDrawer();
    }
}

if (drawerBackdrop) {
    drawerBackdrop.addEventListener("click", closeDrawer);
}
if (drawerClose) {
    drawerClose.addEventListener("click", closeDrawer);
}
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isDrawerOpen) {
        closeDrawer();
    }
});

async function fetchStorageCount() {
    try {
        const res = await fetch(`${API_BASE}/api/images?limit=1&offset=0`);
        if (res.ok) {
            const data = await res.json();
            storageImageCount = data.count > 0 ? data.count : 0;
        }
    } catch (e) {
        // Silently fail
    }
}

// ===================================================================
// Drop Zone Helpers
// ===================================================================

function setupDropZone(dropEl, fileInputEl, btnEl, statusEl) {
    if (!dropEl || !fileInputEl) return;

    const originalHTML = dropEl.innerHTML;

    function showFileSelected(file) {
        const name = escapeHTML(file.name);
        const size = formatFileSize(file.size);
        dropEl.classList.add("has-file");

        // Create preview URL for image files
        let previewHTML = '';
        if (file.type.startsWith('image/')) {
            const url = URL.createObjectURL(file);
            // Store for cleanup
            if (dropEl.dataset.previewUrl) URL.revokeObjectURL(dropEl.dataset.previewUrl);
            dropEl.dataset.previewUrl = url;
            previewHTML = `<img src="${url}" class="drop-zone-preview" alt="preview">`;
        }

        dropEl.innerHTML = `
            ${previewHTML}
            <div class="drop-zone-file-info">
                <span class="drop-zone-file-name">📄 ${name}</span>
                <span class="drop-zone-file-size">${size}</span>
            </div>
            <button type="button" class="drop-zone-cancel" title="取消选择">✕ 取消</button>
        `;

        // Bind cancel button
        const cancelBtn = dropEl.querySelector('.drop-zone-cancel');
        if (cancelBtn) {
            cancelBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                resetDropZone();
            });
        }
    }

    function resetDropZone() {
        fileInputEl.value = '';
        dropEl.classList.remove("has-file");
        dropEl.innerHTML = originalHTML;
        if (btnEl) btnEl.disabled = true;
        // Clean up preview URL
        if (dropEl.dataset.previewUrl) {
            URL.revokeObjectURL(dropEl.dataset.previewUrl);
            delete dropEl.dataset.previewUrl;
        }
    }

    dropEl.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropEl.classList.add("drag-over");
    });
    dropEl.addEventListener("dragleave", () => dropEl.classList.remove("drag-over"));
    dropEl.addEventListener("drop", (e) => {
        e.preventDefault();
        dropEl.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            fileInputEl.files = e.dataTransfer.files;
            if (btnEl) btnEl.disabled = false;
            showFileSelected(e.dataTransfer.files[0]);
        }
    });
    dropEl.addEventListener("click", (e) => {
        // Don't trigger file dialog if clicking cancel button
        if (e.target.closest('.drop-zone-cancel')) return;
        fileInputEl.click();
    });

    fileInputEl.addEventListener("change", () => {
        if (fileInputEl.files.length) {
            if (btnEl) btnEl.disabled = false;
            showFileSelected(fileInputEl.files[0]);
        } else {
            resetDropZone();
        }
    });
}

// Hero drop zone
setupDropZone(queryDropZone, searchInput, searchBtn, searchStatus);

// ===================================================================
// BBox color palette
// ===================================================================

const BBOX_COLORS = [
    "#8B5CF6", "#06B6D4", "#10B981", "#F59E0B", "#EC4899",
    "#6366F1", "#14B8A6", "#F97316", "#8B5CF6", "#22D3EE",
];

// ===================================================================
// Query Detection Preview — draw YOLO boxes on query image
// ===================================================================

function renderQueryDetectionPreview(fileOrUrl, detections) {
    if (!queryDetectionPreview || !queryImage || !queryCanvas) return;

    let url;
    if (typeof fileOrUrl === 'string') {
        url = fileOrUrl;
    } else {
        url = URL.createObjectURL(fileOrUrl);
        if (queryImage.dataset.blobUrl) {
            URL.revokeObjectURL(queryImage.dataset.blobUrl);
        }
        queryImage.dataset.blobUrl = url;
    }

    queryImage.src = url;
    queryDetectionPreview.hidden = false;

    queryImage.onload = () => {
        const natW = queryImage.naturalWidth;
        const natH = queryImage.naturalHeight;

        queryCanvas.width = natW;
        queryCanvas.height = natH;

        const ctx = queryCanvas.getContext("2d");
        ctx.clearRect(0, 0, natW, natH);

        if (!detections || detections.length === 0) {
            ctx.fillStyle = "rgba(10,10,20,0.55)";
            ctx.fillRect(0, natH - 44, natW, 44);
            ctx.fillStyle = "#e2e8f0";
            ctx.font = "14px Inter, 'Noto Sans SC', sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("查询图片中未检测到目标", natW / 2, natH - 16);
        } else {
            detections.forEach((det, i) => {
                const color = BBOX_COLORS[i % BBOX_COLORS.length];
                const [xmin, ymin, xmax, ymax] = det.bbox;
                const w = xmax - xmin;
                const h = ymax - ymin;

                ctx.fillStyle = color + "1a";
                ctx.fillRect(xmin, ymin, w, h);
                ctx.strokeStyle = color;
                ctx.lineWidth = Math.max(2.5, natW * 0.004);
                ctx.shadowColor = color;
                ctx.shadowBlur = 8;
                ctx.strokeRect(xmin, ymin, w, h);
                ctx.shadowBlur = 0;

                const label = `${det.label} ${(det.confidence * 100).toFixed(0)}%`;
                const fontSize = Math.max(13, natW * 0.022);
                ctx.font = `bold ${fontSize}px Inter, 'Noto Sans SC', sans-serif`;
                const textMetrics = ctx.measureText(label);
                const textW = textMetrics.width;
                const textH = fontSize * 1.4;
                const labelY = ymin - textH - 6 > 0 ? ymin - textH - 6 : ymin + 3;

                ctx.fillStyle = color;
                ctx.fillRect(xmin - 2, labelY - 2, textW + 10, textH + 6);
                ctx.fillStyle = "#ffffff";
                ctx.fillText(label, xmin + 3, labelY + textH - 3);
            });
        }

        renderQueryDetectionInfoText(detections);
    };

    queryImage.onerror = () => {
        queryDetectionPreview.hidden = true;
    };
}

function renderQueryDetectionInfoText(detections) {
    if (!queryDetectionInfo) return;

    if (!detections || detections.length === 0) {
        queryDetectionInfo.innerHTML = `
            <p class="detection-summary">未检测到任何目标</p>
            <p class="detection-hint">YOLOv8 未在此图片中识别出已知物体。尝试上传包含清晰物体的图片。</p>
        `;
        return;
    }

    const countByLabel = {};
    detections.forEach(d => {
        countByLabel[d.label] = (countByLabel[d.label] || 0) + 1;
    });

    const summary = Object.entries(countByLabel)
        .sort((a, b) => b[1] - a[1])
        .map(([label, count]) => `<span class="det-tag">${label}${count > 1 ? ` ×${count}` : ""}</span>`)
        .join("");

    const topDetections = detections
        .sort((a, b) => b.confidence - a.confidence)
        .slice(0, 5)
        .map((d, i) => {
            const color = BBOX_COLORS[i % BBOX_COLORS.length];
            return `
                <div class="det-row">
                    <span class="det-swatch" style="background:${color};color:${color}"></span>
                    <span class="det-label">${d.label}</span>
                    <span class="det-conf">${(d.confidence * 100).toFixed(1)}%</span>
                    <span class="det-bbox">[${d.bbox.map(v => Math.round(v)).join(", ")}]</span>
                </div>
            `;
        }).join("");

    queryDetectionInfo.innerHTML = `
        <p class="detection-summary">
            检测到 <strong>${detections.length}</strong> 个目标: ${summary}
        </p>
        <div class="det-detail-list">${topDetections}</div>
    `;
}

// ===================================================================
// Build a single result card (reusable across all renderers)
// ===================================================================

function buildResultCard(r, idx) {
    const imgUrl = `/storage/${encodeURIComponent(r.filename)}`;
    const pct = (r.similarity * 100).toFixed(1);

    let scoreClass = "score-high";
    if (r.similarity < 0.6) scoreClass = "score-mid";
    if (r.similarity < 0.3) scoreClass = "score-low";

    const detectedObjects = r.detected_objects || [];
    let objectsHTML = "";
    if (detectedObjects.length > 0) {
        objectsHTML = detectedObjects
            .map((d) => `<span class="obj-tag">${escapeHTML(d.label || d)}</span>`)
            .join("");
    } else {
        objectsHTML = `<span class="obj-tag empty">无检测对象</span>`;
    }

    const fallbackSVG = encodeURIComponent(
        `<svg xmlns="http://www.w3.org/2000/svg" width="230" height="190">` +
        `<rect fill="#131326" width="230" height="190"/>` +
        `<text x="50%" y="45%" text-anchor="middle" fill="#64748b" font-size="14" font-family="sans-serif">图片缺失</text>` +
        `<text x="50%" y="62%" text-anchor="middle" fill="#475569" font-size="10" font-family="sans-serif">${escapeXML(r.filename)}</text>` +
        `</svg>`
    );

    return `
        <div class="rank-badge">#${idx + 1}</div>
        <div class="card-img-wrap">
            <img src="${imgUrl}" alt="${escapeHTML(r.filename)}" loading="lazy"
                 onerror="this.src='data:image/svg+xml,${fallbackSVG}'">
            <div class="card-img-overlay"></div>
        </div>
        <div class="info">
            <div class="score ${scoreClass}">
                ${pct}%
                <span class="score-bar"><span class="score-bar-fill" style="width:${(r.similarity * 100).toFixed(0)}%"></span></span>
            </div>
            <div class="result-filename" title="${escapeHTML(r.filename)}">${escapeHTML(r.filename)}</div>
            <div class="image-id"><code>#${r.image_id}</code></div>
            <div class="objects">${objectsHTML}</div>
        </div>
    `;
}

// ===================================================================
// Single-method results (ml or dl only)
// ===================================================================

function renderResults(results) {
    if (comparePanels) comparePanels.hidden = true;
    if (fusionResultsRow) fusionResultsRow.hidden = true;
    if (analysisSection) analysisSection.hidden = true;

    resultsGrid.innerHTML = "";
    resultsGrid.style.display = "";

    if (!results.length) {
        resultsSection.hidden = false;
        resultsGrid.innerHTML = `
            <div class="empty-results">
                <span class="empty-icon">🔍</span>
                <p>未找到相似图片</p>
                <p>请先上传更多图片到数据库，或尝试切换检索方法。</p>
            </div>
        `;
        return;
    }

    results.forEach((r, idx) => {
        const card = document.createElement("div");
        card.className = "result-card";
        card.innerHTML = buildResultCard(r, idx);
        resultsGrid.appendChild(card);
    });

    resultsSection.hidden = false;
}

// ===================================================================
// Render a single result column (for comparison panels)
// ===================================================================

function renderResultColumn(results, container) {
    container.innerHTML = "";

    if (!results || results.length === 0) {
        container.innerHTML = `
            <div class="empty-results" style="padding:2rem 1rem;">
                <span class="empty-icon" style="font-size:2rem;">📭</span>
                <p style="font-size:0.85rem;">无结果</p>
            </div>
        `;
        return;
    }

    results.forEach((r, idx) => {
        const card = document.createElement("div");
        card.className = "result-card";
        card.innerHTML = buildResultCard(r, idx);
        container.appendChild(card);
    });
}

// ===================================================================
// Fusion results — horizontal scroll row
// ===================================================================

function renderFusionResults(fusionResults) {
    if (!fusionResultsRow || !fusionResultsScroll) return;

    if (!fusionResults || fusionResults.length === 0) {
        fusionResultsRow.hidden = true;
        return;
    }

    fusionResultsRow.hidden = false;
    fusionResultsScroll.innerHTML = "";

    fusionResults.forEach((r, idx) => {
        const card = document.createElement("div");
        card.className = "result-card";
        card.innerHTML = buildResultCard(r, idx);
        fusionResultsScroll.appendChild(card);
    });
}

// ===================================================================
// Compare results — side-by-side ML vs DL
// ===================================================================

function renderCompareResults(mlResults, dlResults) {
    if (!comparePanels) return;

    comparePanels.hidden = false;
    renderResultColumn(mlResults, mlResultsGrid);
    renderResultColumn(dlResults, dlResultsGrid);
}

// ===================================================================
// Analysis — ML vs DL comparison metrics + insights
// ===================================================================

function renderAnalysis(mlResults, dlResults) {
    if (!analysisSection || !analysisStats || !analysisInsight || !analysisOverlap) return;

    analysisSection.hidden = false;

    const mlTopScore = mlResults.length > 0 ? mlResults[0].similarity : 0;
    const dlTopScore = dlResults.length > 0 ? dlResults[0].similarity : 0;

    const mlIds = new Set(mlResults.slice(0, 5).map(r => r.image_id));
    const dlIds = new Set(dlResults.slice(0, 5).map(r => r.image_id));
    const overlapIds = [...mlIds].filter(id => dlIds.has(id));
    const overlapCount = overlapIds.length;

    let winnerText, winnerClass;
    if (mlTopScore > dlTopScore + 0.05) {
        winnerText = "🎨 传统 ML";
        winnerClass = "winner-ml";
    } else if (dlTopScore > mlTopScore + 0.05) {
        winnerText = "🧠 深度学习";
        winnerClass = "winner-dl";
    } else {
        winnerText = "🤝 平分秋色";
        winnerClass = "winner-tie";
    }

    analysisStats.innerHTML = `
        <div class="analysis-stat-card">
            <div class="stat-value winner-ml">${mlTopScore.toFixed(4)}</div>
            <div class="stat-label">🎨 ML 最高相似度</div>
        </div>
        <div class="analysis-stat-card">
            <div class="stat-value winner-dl">${dlTopScore.toFixed(4)}</div>
            <div class="stat-label">🧠 DL 最高相似度</div>
        </div>
        <div class="analysis-stat-card">
            <div class="stat-value">${overlapCount}/5</div>
            <div class="stat-label">🔄 Top-5 重叠数</div>
            <div class="stat-delta">共识 ${(overlapCount / 5 * 100).toFixed(0)}%</div>
        </div>
        <div class="analysis-stat-card">
            <div class="stat-value ${winnerClass}">${winnerText}</div>
            <div class="stat-label">🏆 最高匹配优胜方</div>
        </div>
    `;

    const mlStronger = mlTopScore > dlTopScore + 0.05;
    const dlStronger = dlTopScore > mlTopScore + 0.05;

    let insightHTML = "";
    if (mlStronger) {
        insightHTML = `
            <h3>🎨 传统 ML 在此图片上表现更好</h3>
            <p>这表明查询图片具有<strong>鲜明的颜色分布</strong>和/或<strong>强烈的纹理特征</strong>（边缘、梯度、重复结构）。</p>
            <p><strong>HSV+HOG 在以下场景表现优异：</strong></p>
            <ul>
                <li>场景中有主导性的鲜明色彩（日落、纯色物体、品牌 Logo）</li>
                <li>强烈的几何或纹理图案（建筑、织物、风景）</li>
                <li>具有相似色调的图片（背景一致的产品照）</li>
                <li>数据库中多为视觉风格统一的图片，而非多样化的自然场景</li>
            </ul>
        `;
    } else if (dlStronger) {
        insightHTML = `
            <h3>🧠 深度学习在此图片上表现更好</h3>
            <p>这表明查询图片包含<strong>可识别的物体或场景</strong>，ResNet-50 在语义层面捕获了这些信息。</p>
            <p><strong>ResNet-50 在以下场景表现优异：</strong></p>
            <ul>
                <li>图片包含常见物体（人物、动物、车辆、家具）</li>
                <li>场景类别比具体颜色更重要（室内 vs 室外、城市 vs 自然）</li>
                <li>需要基于<strong>内容与场景</strong>而非视觉风格进行匹配</li>
                <li>查询图片的光照或色调变化较大，会干扰基于颜色的方法</li>
                <li>查找语义相关的图片（如不同品种的狗、不同型号的车）</li>
            </ul>
        `;
    } else {
        insightHTML = `
            <h3>🤝 两种方法在此图片上表现相当</h3>
            <p>查询图片同时具备<strong>鲜明的视觉特征</strong>（颜色/纹理）和<strong>清晰的语义内容</strong>，两种方法都能有效捕捉。</p>
            <p><strong>常见于以下情况：</strong></p>
            <ul>
                <li>光线良好、正面拍摄的物体照片（背景干净）</li>
                <li>颜色与内容天然相关的场景（如森林 = 绿色、海洋 = 蓝色）</li>
                <li>对比度高、主体清晰的高质量图片</li>
            </ul>
        `;
    }
    analysisInsight.innerHTML = insightHTML;

    let overlapHTML = "";
    if (overlapCount >= 3) {
        overlapHTML = `
            <p><span class="overlap-high">🤝 高度共识：</span>两种方法在 Top-5 结果中有 <strong>${overlapCount}</strong> 个一致。
            这些图片是经得起考验的匹配 — 它们与查询图片在视觉外观<strong>和</strong>语义内容上都高度相似。</p>
        `;
    } else if (overlapCount >= 1) {
        const overlapResults = mlResults.slice(0, 5).filter(r => overlapIds.has(r.image_id));
        const overlapIdsStr = overlapResults.map(r => `#${r.image_id}`).join(", ");
        overlapHTML = `
            <p><span class="overlap-partial">🤔 部分共识：</span>Top-5 中仅有 <strong>${overlapCount}</strong> 个重叠。
            两种方法在某些匹配上达成一致，但整体差异显著 — 各自捕捉到了图片相似性的不同维度。</p>
            ${overlapResults.length > 0 ? `<p style="font-size:0.82rem;color:var(--text-muted);">共同找到: ${overlapIdsStr}</p>` : ""}
        `;
    } else {
        overlapHTML = `
            <p><span class="overlap-none">🔀 零重叠：</span>两种方法返回了<strong>完全不同</strong>的结果。
            这是个有趣的现象！查询图片的颜色/纹理特征指向一组邻近图片，而语义内容指向了另一组。
            这种差异是<strong>意料之中且有价值的</strong> — 意味着你获得了两种互补的相似性视角。</p>
        `;
    }
    analysisOverlap.innerHTML = overlapHTML;
}

// ===================================================================
// === API SEARCH HANDLERS ===
// ===================================================================

async function performSingleSearch(file, method, topK) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("method", method);
    formData.append("top_k", topK);

    const res = await fetch(`${API_BASE}/api/search/by-image`, {
        method: "POST",
        body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
    }

    return data;
}

async function performDualSearch(file, topK) {
    const [mlRes, dlRes, bothRes] = await Promise.allSettled([
        (async () => {
            const fd = new FormData();
            fd.append("file", file);
            fd.append("method", "ml");
            fd.append("top_k", topK);
            const r = await fetch(`${API_BASE}/api/search/by-image`, { method: "POST", body: fd });
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            return r.json();
        })(),
        (async () => {
            const fd = new FormData();
            fd.append("file", file);
            fd.append("method", "dl");
            fd.append("top_k", topK);
            const r = await fetch(`${API_BASE}/api/search/by-image`, { method: "POST", body: fd });
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            return r.json();
        })(),
        (async () => {
            const fd = new FormData();
            fd.append("file", file);
            fd.append("method", "both");
            fd.append("top_k", topK);
            const r = await fetch(`${API_BASE}/api/search/by-image`, { method: "POST", body: fd });
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            return r.json();
        })(),
    ]);

    return {
        ml: mlRes.status === "fulfilled" ? mlRes.value : null,
        dl: dlRes.status === "fulfilled" ? dlRes.value : null,
        both: bothRes.status === "fulfilled" ? bothRes.value : null,
    };
}

// ===================================================================
// Search — Unified entry point
// ===================================================================

async function executeSearch(file, method, topK, statusEl) {
    // Require a file — no demo fallback
    if (!file) {
        if (statusEl) {
            statusEl.innerHTML = "⚠️ 请先选择一张查询图片（拖拽或点击上传区域）";
        }
        return;
    }

    // Reset results display
    if (resultsSection) resultsSection.hidden = true;
    if (analysisSection) analysisSection.hidden = true;
    if (queryDetectionPreview) queryDetectionPreview.hidden = true;

    // Show results container and scroll
    scrollToResults();

    try {
        if (method === "both") {
            const data = await performDualSearch(file, topK);

            const detections =
                data.both?.query?.detections ||
                data.dl?.query?.detections ||
                data.ml?.query?.detections ||
                [];

            renderQueryDetectionPreview(file, detections);

            if (data.both) {
                renderFusionResults(data.both.results || []);
            } else {
                if (fusionResultsRow) fusionResultsRow.hidden = true;
            }

            renderCompareResults(
                data.ml?.results || [],
                data.dl?.results || []
            );

            renderAnalysis(
                data.ml?.results || [],
                data.dl?.results || []
            );

            if (resultsGrid) resultsGrid.style.display = "none";
            if (resultsSection) resultsSection.hidden = false;

            const detCount = detections.length;
            const detStr = detCount > 0 ? ` | 查询图片检测到 <strong>${detCount}</strong> 个目标` : "";
            if (statusEl) {
                statusEl.innerHTML = `
                    ✅ 融合检索完成
                    (ML: ${data.ml?.total || 0} 结果, DL: ${data.dl?.total || 0} 结果, Fusion: ${data.both?.total || 0} 结果)${detStr}
                `;
            }

        } else {
            const data = await performSingleSearch(file, method, topK);

            const detections = data.query?.detections || [];
            renderQueryDetectionPreview(file, detections);

            renderResults(data.results || []);

            const detCount = data.query?.detection_count || 0;
            const detStr = detCount > 0 ? ` | 查询图片检测到 <strong>${detCount}</strong> 个目标` : "";
            const methodLabel = method === "ml" ? "传统特征 (HSV+HOG)" : "深度特征 (ResNet-50)";
            if (statusEl) {
                statusEl.innerHTML = `
                    ✅ 找到 <strong>${data.total}</strong> 张相似图片
                    (方法: ${methodLabel}, 向量维度: ${data.query?.vector_dim}-d)${detStr}
                `;
            }
        }

    } catch (err) {
        if (statusEl) {
            statusEl.innerHTML = `❌ 搜索失败: ${err.message}`;
        }
    }
}

// ===================================================================
// Search Form Submit (Hero)
// ===================================================================

if (searchForm) {
    searchForm.addEventListener("submit", async (e) => {
        e.preventDefault();

        const file = searchInput?.files?.length ? searchInput.files[0] : null;
        const method = document.getElementById("search-method")?.value || "both";
        const topK = parseInt(document.getElementById("search-topk")?.value || "5");

        // UI: loading state
        if (searchBtn) {
            searchBtn.disabled = true;
            searchBtn.textContent = "⏳ 搜索中...";
        }
        if (searchStatus) searchStatus.textContent = "";

        await executeSearch(file, method, topK, searchStatus);

        // Reset button
        if (searchBtn) {
            searchBtn.disabled = !(searchInput && searchInput.files.length);
            searchBtn.textContent = "🔍 开始检索";
        }
    });
}

// ===================================================================
// Single Upload (in drawer)
// ===================================================================

if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            uploadBtn.disabled = false;
            dropZone.querySelector("p").innerHTML = `已选择: <strong>${escapeHTML(e.dataTransfer.files[0].name)}</strong>`;
        }
    });
    dropZone.addEventListener("click", () => fileInput.click());
}

if (uploadForm) {
    fileInput.addEventListener("change", () => {
        uploadBtn.disabled = !fileInput.files.length;
        if (fileInput.files.length) {
            dropZone.querySelector("p").innerHTML = `已选择: <strong>${escapeHTML(fileInput.files[0].name)}</strong>`;
        }
    });

    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!fileInput.files.length) return;

        const formData = new FormData();
        formData.append("file", fileInput.files[0]);

        uploadBtn.disabled = true;
        uploadBtn.textContent = "⏳ 上传中...";
        if (uploadStatus) uploadStatus.textContent = "";

        try {
            const res = await fetch(`${API_BASE}/api/upload`, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();

            if (!res.ok) {
                throw new Error(data.detail || `HTTP ${res.status}`);
            }

            const objects = data.classification?.primary_objects?.join(", ") || "none";
            if (uploadStatus) {
                uploadStatus.innerHTML = `
                    ✅ <strong>索引成功！</strong> 图片 ID: <code>${data.image_id}</code>
                    &nbsp;|&nbsp; 检测对象: ${objects}
                `;
            }

            fileInput.value = "";
            dropZone.querySelector("p").innerHTML = `拖拽图片到此处，或点击 <span class="link">浏览文件</span>`;

            loadGallery(0);
            fetchStorageCount();

        } catch (err) {
            if (uploadStatus) {
                uploadStatus.innerHTML = `❌ 上传失败: ${err.message}`;
            }
        } finally {
            uploadBtn.disabled = true;
            uploadBtn.textContent = "⚡ 上传并索引";
        }
    });
}

// ===================================================================
// Batch Upload (in drawer)
// ===================================================================

if (batchDropZone) {
    batchDropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        batchDropZone.classList.add("drag-over");
    });
    batchDropZone.addEventListener("dragleave", () => batchDropZone.classList.remove("drag-over"));
    batchDropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        batchDropZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            addBatchFiles(Array.from(e.dataTransfer.files));
        }
    });
    batchDropZone.addEventListener("click", () => batchFileInput.click());
}

if (batchFileInput) {
    batchFileInput.addEventListener("change", () => {
        if (batchFileInput.files.length) {
            addBatchFiles(Array.from(batchFileInput.files));
            batchFileInput.value = "";
        }
    });
}

function addBatchFiles(newFiles) {
    const MAX_FILES = 50;
    const imageFiles = newFiles.filter(f => f.type.startsWith("image/"));

    if (imageFiles.length === 0) {
        if (batchUploadStatus) batchUploadStatus.innerHTML = "⚠️ 未检测到图片文件";
        return;
    }

    const available = MAX_FILES - batchFiles.length;
    if (available <= 0) {
        if (batchUploadStatus) batchUploadStatus.innerHTML = `⚠️ 已达到上限 ${MAX_FILES} 张`;
        return;
    }

    const toAdd = imageFiles.slice(0, available);
    batchFiles.push(...toAdd.map(f => ({ file: f })));

    if (imageFiles.length > available) {
        if (batchUploadStatus) batchUploadStatus.innerHTML = `⚠️ 最多 ${MAX_FILES} 张，已跳过 ${imageFiles.length - available} 张`;
    }

    renderBatchFileList();
    batchUploadBtn.disabled = batchFiles.length === 0;
}

function removeBatchFile(index) {
    batchFiles.splice(index, 1);
    renderBatchFileList();
    batchUploadBtn.disabled = batchFiles.length === 0;
}

function renderBatchFileList() {
    if (!batchFileList) return;

    if (batchFiles.length === 0) {
        batchFileList.hidden = true;
        batchFileList.innerHTML = "";
        return;
    }

    batchFileList.hidden = false;
    batchFileList.innerHTML = batchFiles.map((bf, i) => `
        <div class="batch-file-item">
            <span class="file-icon">🖼️</span>
            <span class="file-name" title="${escapeHTML(bf.file.name)}">${escapeHTML(bf.file.name)}</span>
            <span class="file-size">${formatFileSize(bf.file.size)}</span>
            <button type="button" class="file-remove" title="移除" data-index="${i}">✕</button>
        </div>
    `).join("");

    batchFileList.querySelectorAll(".file-remove").forEach(btn => {
        btn.addEventListener("click", () => removeBatchFile(parseInt(btn.dataset.index)));
    });
}

if (batchUploadForm) {
    batchUploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (batchFiles.length === 0) return;

        batchUploadBtn.disabled = true;
        batchUploadBtn.textContent = "⏳ 批量上传中...";
        if (batchUploadStatus) batchUploadStatus.textContent = "";

        const formData = new FormData();
        batchFiles.forEach(bf => formData.append("files", bf.file));

        let successCount = 0;
        let errorCount = 0;

        try {
            const res = await fetch(`${API_BASE}/api/upload/batch`, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();

            if (!res.ok) {
                throw new Error(data.detail || `HTTP ${res.status}`);
            }

            successCount = data.success_count;
            errorCount = data.error_count;

            let msg = `✅ 批量上传完成: <strong>${successCount}</strong> 成功`;
            if (errorCount > 0) {
                msg += `, <span style="color:var(--error)">${errorCount} 失败</span>`;
            }
            if (data.errors && data.errors.length > 0) {
                msg += `<br><small>失败详情: ${data.errors.map(e => escapeHTML(e.filename) + ": " + escapeHTML(e.error)).join("; ")}</small>`;
            }

            if (batchUploadStatus) batchUploadStatus.innerHTML = msg;

            if (successCount > 0) {
                batchFiles = [];
                renderBatchFileList();
                loadGallery(0);
                fetchStorageCount();
            }

        } catch (err) {
            if (batchUploadStatus) {
                batchUploadStatus.innerHTML = `❌ 批量上传失败: ${err.message}`;
            }
        } finally {
            batchUploadBtn.disabled = batchFiles.length === 0;
            batchUploadBtn.textContent = "📦 批量上传";
        }
    });
}

// ===================================================================
// Gallery (in drawer)
// ===================================================================

async function loadGallery(page = 0) {
    galleryPage = page;
    const offset = page * GALLERY_PAGE_SIZE;

    galleryGrid.innerHTML = `
        <div class="gallery-loading">
            <span class="loading-spinner"></span>
            <p>加载中...</p>
        </div>
    `;

    try {
        const res = await fetch(`${API_BASE}/api/images?limit=${GALLERY_PAGE_SIZE}&offset=${offset}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const data = await res.json();

        // Track total: try to get actual total from first page load
        if (page === 0 && data.count > 0) {
            // Fetch total count
            try {
                const countRes = await fetch(`${API_BASE}/api/images?limit=1&offset=0`);
                if (countRes.ok) {
                    const countData = await countRes.json();
                    galleryTotalCount = countData.count;
                }
            } catch (e) {
                galleryTotalCount = offset + data.items.length;
            }
        }
        galleryCount.textContent = `${galleryTotalCount} 张图片`;

        if (data.items.length === 0) {
            galleryGrid.innerHTML = `
                <div class="gallery-empty">
                    <span class="empty-icon">🖼️</span>
                    <p>图片库为空</p>
                    <p>上传一些图片开始使用吧！</p>
                </div>
            `;
            galleryPagination.hidden = true;
            return;
        }

        galleryGrid.innerHTML = data.items.map(img => `
            <div class="gallery-card" data-id="${img.id}" data-filename="${escapeHTML(img.filename)}">
                <button class="gallery-delete" title="删除" data-id="${img.id}">&times;</button>
                <a href="/storage/${encodeURIComponent(img.filename)}" target="_blank" title="在新标签页打开原图">
                    <img src="/storage/${encodeURIComponent(img.filename)}" alt="${escapeHTML(img.filename)}" loading="lazy"
                         onerror="this.src='data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="190" height="145"><rect fill="#131326" width="190" height="145"/><text x="50%" y="50%" text-anchor="middle" fill="#64748b" font-size="12" font-family="sans-serif">图片缺失</text></svg>`)}'">
                </a>
                <div class="gallery-info">
                    <div class="gallery-filename" title="${escapeHTML(img.filename)}">${escapeHTML(img.filename)}</div>
                    <div class="gallery-meta">
                        <span class="meta-badge has-ml">${img.has_color_hog ? 'ML' : '—'}</span>
                        <span class="meta-badge has-dl">${img.has_deep ? 'DL' : '—'}</span>
                        <span class="meta-badge detection">${img.detection_count} obj</span>
                        <span style="margin-left:auto;font-size:0.62rem;">#${img.id}</span>
                    </div>
                </div>
            </div>
        `).join("");

        // Bind delete buttons
        galleryGrid.querySelectorAll(".gallery-delete").forEach(btn => {
            btn.addEventListener("click", async (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                const id = parseInt(btn.dataset.id);
                if (confirm(`确定要删除图片 #${id} 吗？此操作不可撤销。`)) {
                    await deleteImage(id);
                }
            });
        });

        renderGalleryPagination(data);

    } catch (err) {
        galleryGrid.innerHTML = `
            <div class="gallery-empty">
                <span class="empty-icon">⚠️</span>
                <p>加载失败: ${escapeHTML(err.message)}</p>
                <p>请检查后端服务是否正常运行。</p>
            </div>
        `;
        galleryPagination.hidden = true;
    }
}

async function deleteImage(imageId) {
    try {
        const res = await fetch(`${API_BASE}/api/images/${imageId}`, { method: "DELETE" });
        if (!res.ok) {
            const data = await res.json();
            throw new Error(data.detail || `HTTP ${res.status}`);
        }
        const newOffset = galleryPage * GALLERY_PAGE_SIZE;
        const checkRes = await fetch(`${API_BASE}/api/images?limit=1&offset=${newOffset}`);
        const checkData = await checkRes.json();
        if (checkData.items.length === 0 && galleryPage > 0) {
            loadGallery(galleryPage - 1);
        } else {
            loadGallery(galleryPage);
        }
        fetchStorageCount();
    } catch (err) {
        alert(`删除失败: ${err.message}`);
    }
}

function renderGalleryPagination(data) {
    const hasMore = data.items.length >= GALLERY_PAGE_SIZE;
    const totalPages = galleryTotalCount > 0
        ? Math.ceil(galleryTotalCount / GALLERY_PAGE_SIZE)
        : (galleryPage + (hasMore ? 2 : 1));

    galleryPagination.hidden = false;
    galleryPagination.innerHTML = `
        <button ${galleryPage === 0 ? 'disabled' : ''} id="gallery-prev">◀ 上一页</button>
        <span class="page-info">
            第 <input type="number" id="gallery-page-input" value="${galleryPage + 1}"
                   min="1" max="${totalPages}" class="page-jump-input"
                   title="输入页码后按回车跳转"> / ${totalPages} 页
        </span>
        <button ${!hasMore ? 'disabled' : ''} id="gallery-next">下一页 ▶</button>
    `;

    const prevBtn = document.getElementById("gallery-prev");
    const nextBtn = document.getElementById("gallery-next");
    const pageInput = document.getElementById("gallery-page-input");

    if (prevBtn) prevBtn.addEventListener("click", () => loadGallery(galleryPage - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => loadGallery(galleryPage + 1));

    if (pageInput) {
        pageInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                const targetPage = parseInt(pageInput.value);
                if (targetPage >= 1 && targetPage <= totalPages) {
                    loadGallery(targetPage - 1);
                } else {
                    pageInput.value = galleryPage + 1;
                }
            }
        });
        pageInput.addEventListener("blur", () => {
            // Reset to current page if invalid
            const val = parseInt(pageInput.value);
            if (isNaN(val) || val < 1 || val > totalPages) {
                pageInput.value = galleryPage + 1;
            }
        });
    }
}

if (galleryRefreshBtn) {
    galleryRefreshBtn.addEventListener("click", () => loadGallery(0));
}

// ===================================================================
// Init — fetch storage count for badge on page load
// ===================================================================

fetchStorageCount();
