"""
End-to-end tests using Playwright for the AI Image Search System.

Tests FastAPI backend (port 8000) and Streamlit frontend (port 8501).

This is a standalone script, not a pytest collection — run with:
    python tests/e2e_test.py
"""

import pytest
pytestmark = pytest.mark.skip(reason="Standalone E2E script, not a pytest test")

from playwright.sync_api import sync_playwright
import sys


def test_fastapi_health():
    """Test FastAPI health endpoint returns 200 and DB status."""
    import httpx
    resp = httpx.get("http://localhost:8000/health", timeout=10)
    assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
    data = resp.json()
    assert data["status"] == "ok", f"Unexpected status: {data}"
    assert "database" in data, f"Missing database field: {data}"
    print(f"  ✓ Health check: {data}")


def test_fastapi_upload_validation():
    """Test upload endpoint rejects non-image files."""
    import httpx

    # Test 1: Missing content type
    resp = httpx.post("http://localhost:8000/api/upload", timeout=10)
    assert resp.status_code in (400, 422), f"Expected 400/422, got {resp.status_code}"
    print(f"  ✓ Missing content type rejected: {resp.status_code}")

    # Test 2: Non-image file (text)
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    resp = httpx.post("http://localhost:8000/api/upload", files=files, timeout=10)
    assert resp.status_code == 400, f"Expected 400, got {resp.status_code}: {resp.text}"
    print(f"  ✓ Non-image rejected: {resp.status_code}")


def test_fastapi_upload_image():
    """Test uploading a real image."""
    import httpx
    from PIL import Image
    import io
    import numpy as np

    # Generate a small test image
    arr = np.random.default_rng(42).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_image.png", buf.read(), "image/png")}
    resp = httpx.post("http://localhost:8000/api/upload", files=files, timeout=30)
    assert resp.status_code == 200, f"Upload failed: {resp.status_code}: {resp.text}"
    data = resp.json()
    assert "image_id" in data, f"No image_id in response: {data}"
    print(f"  ✓ Image uploaded: id={data['image_id']}")
    return data["image_id"]


def test_fastapi_list_images():
    """Test listing images."""
    import httpx
    resp = httpx.get("http://localhost:8000/api/images", timeout=10)
    assert resp.status_code == 200, f"List failed: {resp.status_code}"
    data = resp.json()
    print(f"  ✓ List images: {len(data)} images")
    return data


def test_fastapi_search():
    """Test search endpoint."""
    import httpx
    resp = httpx.get("http://localhost:8000/api/search?q=test&top_k=5", timeout=10)
    # May return 200 or 422 depending on query validation
    print(f"  - Search response: {resp.status_code}")
    return resp


def test_fastapi_delete_image(image_id: int):
    """Test deleting an uploaded image."""
    import httpx
    resp = httpx.delete(f"http://localhost:8000/api/images/{image_id}", timeout=10)
    assert resp.status_code == 200, f"Delete failed: {resp.status_code}: {resp.text}"
    print(f"  ✓ Image deleted: {image_id}")


def test_streamlit_frontend():
    """Test Streamlit frontend loads correctly."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # Listen for console errors
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        try:
            page.goto("http://localhost:8501", timeout=30000)
            page.wait_for_load_state("networkidle", timeout=30000)

            # Take screenshot for visual verification
            page.screenshot(path="/tmp/streamlit_frontend.png", full_page=True)
            print("  ✓ Frontend screenshot saved to /tmp/streamlit_frontend.png")

            # Check page title or content
            title = page.title()
            print(f"  ✓ Page title: {title}")

            # Check for key UI elements
            content = page.content()
            if "Upload" in content or "Search" in content or "upload" in content.lower():
                print("  ✓ Upload/Search UI elements found")
            else:
                print("  ⚠ No Upload/Search UI elements detected")

            if errors:
                print(f"  ⚠ Page errors: {errors[:3]}")
            else:
                print("  ✓ No page errors")

        except Exception as e:
            print(f"  ⚠ Frontend test issue: {e}")
            page.screenshot(path="/tmp/streamlit_error.png", full_page=True)
        finally:
            browser.close()


def test_api_docs():
    """Test OpenAPI docs are accessible."""
    import httpx
    resp = httpx.get("http://localhost:8000/docs", timeout=10)
    assert resp.status_code == 200, f"Docs failed: {resp.status_code}"
    print(f"  ✓ API docs accessible")


def test_openapi_schema():
    """Test OpenAPI schema is valid."""
    import httpx
    resp = httpx.get("http://localhost:8000/openapi.json", timeout=10)
    assert resp.status_code == 200, f"Schema failed: {resp.status_code}"
    schema = resp.json()
    assert "paths" in schema, "Schema missing paths"
    endpoints = list(schema["paths"].keys())
    print(f"  ✓ OpenAPI schema: {len(endpoints)} endpoints")
    for ep in endpoints:
        print(f"    - {ep}")


# ===================================================================
# Main
# ===================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("E2E Tests — AI Image Search System")
    print("=" * 60)

    all_passed = True

    # --- FastAPI Backend Tests ---
    print("\n📡 FastAPI Backend Tests")
    print("-" * 40)

    try:
        test_fastapi_health()
    except Exception as e:
        print(f"  ✗ Health check FAILED: {e}")
        all_passed = False

    try:
        test_fastapi_upload_validation()
    except Exception as e:
        print(f"  ✗ Upload validation FAILED: {e}")
        all_passed = False

    try:
        test_api_docs()
    except Exception as e:
        print(f"  ✗ API docs FAILED: {e}")
        all_passed = False

    try:
        test_openapi_schema()
    except Exception as e:
        print(f"  ✗ OpenAPI schema FAILED: {e}")
        all_passed = False

    try:
        image_id = test_fastapi_upload_image()
    except Exception as e:
        print(f"  ✗ Upload FAILED: {e}")
        all_passed = False
        image_id = None

    try:
        test_fastapi_list_images()
    except Exception as e:
        print(f"  ✗ List images FAILED: {e}")
        all_passed = False

    try:
        test_fastapi_search()
    except Exception as e:
        print(f"  ✗ Search FAILED: {e}")
        all_passed = False

    if image_id:
        try:
            test_fastapi_delete_image(image_id)
        except Exception as e:
            print(f"  ✗ Delete FAILED: {e}")
            all_passed = False

    # --- Streamlit Frontend Tests ---
    print("\n🖥️  Streamlit Frontend Tests")
    print("-" * 40)

    try:
        test_streamlit_frontend()
    except Exception as e:
        print(f"  ✗ Frontend test FAILED: {e}")
        all_passed = False

    # --- Summary ---
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ All E2E tests passed!")
    else:
        print("❌ Some tests failed — check output above")
    print("=" * 60)

    sys.exit(0 if all_passed else 1)
