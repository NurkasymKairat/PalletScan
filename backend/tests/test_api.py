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
    assert r.json() == {"status": "ok", "detector": "mock", "llm_provider": "none",
                        "model_mode": "classified"}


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
    assert body["meta"] == {"model_version": "mock", "detector": "mock", "llm_provider": "none",
                            "model_mode": "classified"}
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
    if p["quantity_mismatch"]:
        # Lot price covers 50 pallets, the photo shows fewer: no direct comparison.
        assert p["difference_pct"] is None and p["verdict"] == "unknown"
        assert any("Per pallet the seller asks" in n for n in p["notes"])
    else:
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


# ---------------------------------------------------------------- robustness

import io  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from PIL import Image  # noqa: E402

from app import detector, main  # noqa: E402

HEIC_HEAD = b"\x00\x00\x00\x1cftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64


def _detail(r):
    body = r.json()
    assert isinstance(body["detail"], str) and body["detail"], body
    return body["detail"]


def test_heic_without_plugin_is_415_with_help(client, monkeypatch):
    monkeypatch.setattr(main, "HEIC_SUPPORTED", False)
    r = client.post("/api/analyze", files={"photo": ("IMG_0001.HEIC", HEIC_HEAD, "image/heic")})
    assert r.status_code == 415
    assert "HEIC" in _detail(r) and "JPEG" in _detail(r)


def test_heic_with_plugin_is_accepted(client):
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (120, 90, 60)).save(buf, format="HEIF")
    r = client.post("/api/analyze", files={"photo": ("a.heic", buf.getvalue(), "image/heic")})
    assert main.HEIC_SUPPORTED
    assert r.status_code == 200, r.text
    assert r.json()["image"] == {"width": 320, "height": 240}


@pytest.mark.parametrize(
    "fmt, ctype", [("GIF", "image/gif"), ("BMP", "image/bmp"), ("TIFF", "image/tiff")]
)
def test_other_image_formats_are_415(client, fmt, ctype):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format=fmt)
    r = client.post("/api/analyze", files={"photo": ("x", buf.getvalue(), ctype)})
    assert r.status_code == 415
    assert fmt in _detail(r)


def test_jpeg_sent_as_octet_stream_is_accepted(client):
    r = client.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes(), "application/octet-stream")})
    assert r.status_code == 200


def test_png_and_webp_accepted(client):
    for fmt in ("PNG", "WEBP"):
        buf = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buf, format=fmt)
        r = client.post("/api/analyze", files={"photo": ("x", buf.getvalue(), f"image/{fmt.lower()}")})
        assert r.status_code == 200, (fmt, r.text)


def test_error_bodies_are_strings(client):
    r = client.post("/api/analyze", data={"listing_text": "x"})
    assert r.status_code == 422 and "photo" in _detail(r)
    assert client.get("/api/nope").json() == {"detail": "Not Found"}
    r = client.post("/api/analyze", files={"photo": ("a.jpg", b"", "image/jpeg")})
    assert r.status_code == 422 and "empty" in _detail(r)
    r = client.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes(), "image/jpeg")},
                    data={"listing_text": "x" * 10_001})
    assert r.status_code == 422 and "too long" in _detail(r)


def test_declared_content_length_too_large_rejected_before_reading(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    received = []

    async def receive():
        received.append(1)
        return {"type": "http.request", "body": b"x" * 10, "more_body": False}

    sent = []

    async def send(message):
        sent.append(message)

    import anyio

    scope = {"type": "http", "method": "POST", "path": "/api/analyze", "headers": [
        (b"content-length", str(50 * 1024 * 1024).encode()), (b"content-type", b"multipart/form-data; boundary=x")]}
    anyio.run(main.BodySizeLimitMiddleware(main.app), scope, receive, send)
    assert received == []  # body never read
    assert sent[0]["status"] == 413


def test_streamed_body_too_large_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.5")

    def chunks():
        yield b"--b\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"a.jpg\"\r\n"
        yield b"Content-Type: image/jpeg\r\n\r\n"
        for _ in range(40):  # 40 x 64 KB = 2.5 MB, no Content-Length
            yield b"\xff" * 65536
        yield b"\r\n--b--\r\n"

    r = client.post("/api/analyze", content=chunks(),
                    headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert "too large" in _detail(r)


def test_huge_resolution_rejected(client, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    r = client.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes((100, 100)), "image/jpeg")})
    assert r.status_code == 413


def test_detector_does_not_block_event_loop(monkeypatch):
    real = detector.detect

    def slow(image):
        time.sleep(1.0)
        return real(image)

    monkeypatch.setattr(detector, "detect", slow)
    with TestClient(app) as c:
        out = {}

        def post():
            out["r"] = c.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes(), "image/jpeg")})

        t = threading.Thread(target=post)
        t.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        assert c.get("/api/health").status_code == 200
        assert time.monotonic() - t0 < 0.5  # answered while detection runs
        t.join()
        assert out["r"].status_code == 200


def test_startup_fails_on_malformed_price_table(tmp_path, monkeypatch):
    bad = tmp_path / "prices.yaml"
    bad.write_text("prices: {euro: {grade_1: 1}}\n")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(bad))
    with pytest.raises(RuntimeError, match="Invalid price table"):
        with TestClient(app):
            pass


def test_broken_price_table_at_request_time_is_503(client, tmp_path, monkeypatch):
    bad = tmp_path / "prices.yaml"
    bad.write_text("not: [valid")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(bad))
    r = client.get("/api/prices")
    assert r.status_code == 503 and "price table" in _detail(r)


def test_meta_reports_actual_provider_when_llm_fails(client, monkeypatch):
    from app import llm

    class Failing:
        name = "openai"
        model = "m"

        def run_tools(self, *a, **k):
            raise ConnectionError("down")

    monkeypatch.setattr(llm, "get_provider", lambda: Failing())
    r = client.post("/api/analyze", files={"photo": ("a.jpg", jpeg_bytes(), "image/jpeg")},
                    data={"listing_text": "Поддоны 50 шт по 2500 тг, Алматы"})
    assert r.status_code == 200
    body = r.json()
    assert body["meta"]["llm_provider"] == "none"
    assert body["listing"]["seller_price"] == 125000
    assert any("LLM (openai) unavailable" in n for n in body["pricing"]["notes"])
