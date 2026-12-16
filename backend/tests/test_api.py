import pytest
from fastapi.testclient import TestClient

from app.main import app

from .conftest import jpeg_bytes


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "detector": "mock", "llm_provider": "none"}


def test_health_provider_without_key_is_none(client, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert client.get("/api/health").json()["llm_provider"] == "none"


def test_prices(client):
    r = client.get("/api/prices")
    assert r.status_code == 200
    body = r.json()
    assert body["currency"] == "KZT"
    assert set(body["prices"]) == {"euro", "standard"}


def test_analyze_with_listing(client):
    r = client.post(
        "/api/analyze",
        files={"photo": ("lot.jpg", jpeg_bytes((1280, 960)), "image/jpeg")},
        data={"listing_text": "Продам евро поддоны 50 шт, 2500 тг/шт, Алматы"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["image"] == {"width": 1280, "height": 960}
    assert body["meta"] == {"model_version": "mock", "detector": "mock", "llm_provider": "none"}
    dets = body["detections"]
    assert len(dets) == body["summary"]["total"] > 0
    assert [d["id"] for d in dets] == list(range(1, len(dets) + 1))
    for d in dets:
        assert d["type"] in ("euro", "standard")
        assert d["grade"] in ("grade_1", "grade_2", "needs_repair")
        assert set(d["box"]) == {"x1", "y1", "x2", "y2"}
    assert sum(c["subtotal"] for c in body["summary"]["by_class"]) == body["pricing"]["suggested_price"]
    assert body["listing"] == {
        "claimed_quantity": 50,
        "city": "Almaty",
        "seller_price": 125000,
        "currency": "KZT",
    }
    p = body["pricing"]
    assert p["seller_price"] == 125000
    expected = round((125000 - p["suggested_price"]) / p["suggested_price"] * 100, 1)
    assert p["difference_pct"] == expected
    assert p["verdict"] in ("good_deal", "fair", "overpriced")
    assert isinstance(body["explanation"], str) and body["explanation"]


def test_analyze_without_listing(client):
    r = client.post("/api/analyze", files={"photo": ("a.png", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["listing"] is None
    assert body["pricing"]["verdict"] == "unknown"
    assert body["pricing"]["difference_pct"] is None


def test_analyze_applies_exif_orientation(client):
    # Orientation 6 = rotate 90 degrees: 640x480 stored -> 480x640 displayed.
    r = client.post(
        "/api/analyze", files={"photo": ("r.jpg", jpeg_bytes((640, 480), exif_orientation=6), "image/jpeg")}
    )
    assert r.status_code == 200
    assert r.json()["image"] == {"width": 480, "height": 640}


def test_rejects_non_image_content_type(client):
    r = client.post("/api/analyze", files={"photo": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_undecodable_image(client):
    r = client.post("/api/analyze", files={"photo": ("a.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422


def test_rejects_too_large(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")  # ~1 KB
    r = client.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes((800, 600)), "image/jpeg")})
    assert r.status_code == 413


def test_missing_photo(client):
    assert client.post("/api/analyze", data={"listing_text": "x"}).status_code == 422


def test_cors_allows_frontend(client):
    r = client.options(
        "/api/analyze",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
