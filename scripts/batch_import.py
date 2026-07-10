#!/usr/bin/env python3
"""
Batch image import — 批量导入图片并提取特征入库。

Usage:
    python scripts/batch_import.py                          # 扫描 data/raw/ 目录
    python scripts/batch_import.py --dir ~/Pictures         # 指定目录
    python scripts/batch_import.py --dry-run                # 仅扫描，不入库
    python scripts/batch_import.py --overwrite              # 覆盖已存在的文件
    python scripts/batch_import.py --no-detection           # 跳过 YOLO 检测
    python scripts/batch_import.py --method dl              # 仅提取 DL 特征
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from pathlib import Path

# ---- Ensure project root on sys.path ----
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---- SSL cert fix (macOS Python 可能缺少根证书) ----
from config.ssl_fix import fix_ssl_certificates
fix_ssl_certificates()

from config.settings import BASE_DIR
from core.dl_engine import DLEngine
from core.ml_engine import MLEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("batch_import")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS: set[str] = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def collect_images(root: Path) -> list[Path]:
    """Recursively collect all supported image files under *root*."""
    images: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            images.append(path)
    images.sort()
    return images


def file_fingerprint(path: Path) -> tuple[int, str]:
    """Return (file_size, first_1KB_hash) as a lightweight dedup key."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(1024)
    # Simple hex digest of first 1KB — fast and good enough for dedup
    import hashlib
    digest = hashlib.sha256(head).hexdigest()
    return size, digest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch import images into the AI Image Search System",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=BASE_DIR / "data" / "raw",
        help="Directory to scan for images (default: data/raw/)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and print what would be imported, without touching the database",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-import images even if a file with the same fingerprint already exists",
    )
    parser.add_argument(
        "--no-detection",
        action="store_true",
        help="Skip YOLO object detection (faster, but no object labels)",
    )
    parser.add_argument(
        "--method",
        choices=("ml", "dl", "both"),
        default="both",
        help="Feature extraction method: ml (HSV+HOG), dl (ResNet), or both (default)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging (DEBUG level)",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    src_dir: Path = args.dir
    if not src_dir.exists():
        logger.error("Directory not found: %s", src_dir)
        sys.exit(1)
    if not src_dir.is_dir():
        logger.error("Not a directory: %s", src_dir)
        sys.exit(1)

    # ---- Collect images ----
    image_paths = collect_images(src_dir)
    logger.info("Scanning: %s", src_dir)
    logger.info("Found %d image(s) with supported extensions", len(image_paths))

    if not image_paths:
        logger.warning("No images to import. Place images in %s and retry.", src_dir)
        sys.exit(0)

    if args.dry_run:
        logger.info("===== DRY RUN — no changes will be made =====")
        for i, p in enumerate(image_paths, 1):
            size_kb = p.stat().st_size / 1024
            logger.info("  %4d. %s  (%.1f KB)", i, p.name, size_kb)
        logger.info("===== Dry run complete (%d files) =====", len(image_paths))
        sys.exit(0)

    # ---- Initialize engine(s) ----
    dl_engine: DLEngine | None = None
    ml_engine: MLEngine | None = None

    if args.method in ("ml", "both"):
        logger.info("🔧 Loading MLEngine (HSV + HOG) …")
        ml_engine = MLEngine()
    if args.method in ("dl", "both"):
        logger.info("🔧 Loading DLEngine (YOLO + ResNet-50) …")
        dl_engine = DLEngine()

    # ---- Initialize database ----
    from backend.database.connection import SessionLocal, init_db
    from backend.database.crud import get_all_images, insert_image_metadata

    logger.info("🔧 Initializing database …")
    init_db()

    # ---- Build fingerprint index of existing images (for dedup) ----
    # Paginate through all DB records to handle databases with >500 images
    existing_fingerprints: set[tuple[int, str]] = set()
    if not args.overwrite:
        logger.info("🔍 Indexing existing images for dedup …")
        db = SessionLocal()
        try:
            offset = 0
            chunk_size = 500
            while True:
                chunk = get_all_images(db, limit=chunk_size, offset=offset)
                if not chunk:
                    break
                for img_record in chunk:
                    existing_path = STORAGE_DIR / img_record.filename
                    if existing_path.exists():
                        existing_fingerprints.add(file_fingerprint(existing_path))
                offset += chunk_size
        finally:
            db.close()
        logger.info("   %d existing fingerprint(s) indexed", len(existing_fingerprints))

    # ---- Process each image ----
    total = len(image_paths)
    success = 0
    skipped = 0
    failed = 0
    start_time = time.monotonic()

    for idx, img_path in enumerate(image_paths, 1):
        file_name = img_path.name
        file_size_kb = img_path.stat().st_size / 1024

        logger.info("[%3d/%3d] %s  (%.1f KB)", idx, total, file_name, file_size_kb)

        # ---- Dedup check ----
        if not args.overwrite:
            fp = file_fingerprint(img_path)
            if fp in existing_fingerprints:
                logger.info("         ⏭  Skipped (duplicate fingerprint)")
                skipped += 1
                continue

        # ---- Copy to storage/ with UUID name ----
        ext = img_path.suffix.lower()
        save_name = f"{uuid.uuid4().hex}{ext}"
        save_path = STORAGE_DIR / save_name

        try:
            save_path.write_bytes(img_path.read_bytes())
        except OSError as exc:
            logger.error("         ❌ Failed to copy file: %s", exc)
            failed += 1
            continue

        # ---- YOLO detection ----
        detections: list[dict] = []
        if not args.no_detection and dl_engine is not None:
            try:
                raw_dets = dl_engine.detect_objects(str(save_path))
                detections = [
                    {
                        "label": d["label"],
                        "confidence": d["confidence"],
                        "bbox": d["bbox"],
                    }
                    for d in raw_dets
                ]
                if detections:
                    labels = ", ".join(
                        f"{d['label']}({d['confidence']:.2f})" for d in detections
                    )
                    logger.info("         📦 Detected: %s", labels)
            except Exception as exc:
                logger.warning("         ⚠️  Detection failed: %s", exc)
                # Continue without detection info — non-fatal

        # ---- Feature extraction ----
        color_hog_vector = None
        deep_vector = None

        if args.method in ("ml", "both") and ml_engine is not None:
            try:
                color_hog_vector = ml_engine.extract_traditional_vector(str(save_path))
                logger.debug("         🎨 ML vector: %d-d", color_hog_vector.shape[0])
            except Exception as exc:
                logger.warning("         ⚠️  ML extraction failed: %s", exc)

        if args.method in ("dl", "both") and dl_engine is not None:
            try:
                deep_vector = dl_engine.extract_deep_features(str(save_path))
                logger.debug("         🧠 DL vector: %d-d", deep_vector.shape[0])
            except Exception as exc:
                logger.warning("         ⚠️  DL extraction failed: %s", exc)

        # Require at least one vector to succeed
        if color_hog_vector is None and deep_vector is None:
            logger.error("         ❌ No features extracted — skipping")
            save_path.unlink(missing_ok=True)
            failed += 1
            continue

        # ---- Insert into database ----
        if args.dry_run:
            logger.info("         ✅ [DRY RUN] Would insert: %s", save_name)
            success += 1
            continue

        db = SessionLocal()
        try:
            image_record = insert_image_metadata(
                db,
                filename=save_name,
                file_path=str(save_path),
                detected_objects=detections,
                color_hog_vector=color_hog_vector,
                deep_vector=deep_vector,
            )
            image_id = image_record.id
            logger.info("         ✅ Inserted — id=%d, objects=%d", image_id, len(detections))
            success += 1

            # Update dedup index
            if not args.overwrite:
                existing_fingerprints.add(file_fingerprint(save_path))

        except Exception as exc:
            logger.error("         ❌ Database insert failed: %s", exc)
            save_path.unlink(missing_ok=True)
            failed += 1
        finally:
            db.close()

    # ---- Summary ----
    elapsed = time.monotonic() - start_time
    logger.info("=" * 60)
    logger.info("Import complete in %.1f seconds", elapsed)
    logger.info("  ✅ Success: %d", success)
    logger.info("  ⏭  Skipped: %d", skipped)
    logger.info("  ❌ Failed:  %d", failed)
    logger.info("  📁 Total:   %d", total)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
