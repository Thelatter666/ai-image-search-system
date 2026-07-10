"""
Test FastAPI endpoints using the async test client.

Tests against the real backend (``backend.main:app``).
"""

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_health_check():
    """GET /health should return 200."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"


@pytest.mark.anyio
async def test_health_check_includes_db():
    """GET /health should include database status."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "database" in data
    assert data["database"] in ("ok", "error")


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_upload_rejects_non_image():
    """POST /api/upload with a text file should return 400."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/upload",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_upload_accepts_valid_image():
    """POST /api/upload with a valid image should return 200 and index it."""
    import io

    from backend.main import app

    # Create a minimal valid JPEG (1x1 red pixel)
    from PIL import Image as PILImage

    buf = io.BytesIO()
    img = PILImage.new("RGB", (10, 10), color="red")
    img.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/upload",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "indexed"
    assert "image_id" in data
    assert "filename" in data
    assert "detections" in data
    assert "classification" in data


@pytest.mark.anyio
async def test_upload_rejects_invalid_image_content():
    """POST /api/upload with invalid image bytes should return 400."""
    from backend.main import app

    # Valid content-type but invalid image bytes
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/upload",
            files={"file": ("fake.jpg", b"not a real image", "image/jpeg")},
        )
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_upload_rejects_missing_content_type():
    """POST /api/upload with no content-type should return 400."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/upload",
            files={"file": ("test.jpg", b"data", None)},
        )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_search_by_id_invalid_method():
    """GET /api/search with an invalid method should return 400."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/search?image_id=1&method=invalid")
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_search_by_id_not_found():
    """GET /api/search for a non-existent image should return 404."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/search?image_id=999999&method=dl")
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_search_by_image_rejects_non_image():
    """POST /api/search/by-image with a text file should return 400."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/search/by-image",
            data={"method": "dl", "top_k": 5},
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_search_by_image_invalid_method():
    """POST /api/search/by-image with an invalid method should return 400."""
    import io

    from backend.main import app
    from PIL import Image as PILImage

    buf = io.BytesIO()
    img = PILImage.new("RGB", (10, 10), color="blue")
    img.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/search/by-image",
            data={"method": "invalid", "top_k": 5},
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# OpenAPI docs
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_openapi_docs():
    """GET /openapi.json should serve the OpenAPI schema."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert "paths" in schema
    assert "/health" in schema["paths"]
    assert "/api/upload" in schema["paths"]
    assert "/api/search/by-image" in schema["paths"]
    assert "/api/search" in schema["paths"]


# ---------------------------------------------------------------------------
# Image management
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_list_images():
    """GET /api/images should return paginated image list."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/images?limit=10&offset=0")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "count" in data
    assert "limit" in data
    assert isinstance(data["items"], list)


@pytest.mark.anyio
async def test_get_image_not_found():
    """GET /api/images/{id} for non-existent image should return 404."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/images/999999")
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_delete_image_not_found():
    """DELETE /api/images/{id} for non-existent image should return 404."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.delete("/api/images/999999")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_index_page():
    """GET / should return the frontend HTML page."""
    from backend.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "AI Image Search" in resp.text
