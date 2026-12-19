"""Multi-photo lots: POST /api/analyze with several photos, duplicates, POST /api/reprice."""

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import agent, detector, llm, main
from app.main import app
from app.schemas import Box, Detection

from .conftest import encode, stack_photo


@pytest.fixture
def client():
    return TestClient(app)


def jpg(seed: int, size=(1024, 768), quality=88) -> bytes:
    return encode(stack_photo(seed, size), quality=quality)


def files(*items):
    return [("photos", (name, data, "image/jpeg")) for name, data in items]


def _detail(r):
    body = r.json()
    assert isinstance(body["detail"], str) and body["detail"], body
    return body["detail"]


@pytest.fixture
def fixed_counts(monkeypatch):
    """Detector stub: the number of euro grade_1 pallets is encoded in the image width.

    Width 1000 + n -> n pallets. Lets tests control per-photo counts exactly.
    """
    calls = []

    def fake_detect(image):
        calls.append(image.size)
        n = image.width - 1000
        return [
            Detection(id=i + 1, box=Box(x1=10, y1=10 + 20 * i, x2=300, y2=28 + 20 * i),
                      type="euro", grade="grade_1", confidence=0.9)
            for i in range(n)
        ]

    monkeypatch.setattr(detector, "detect", fake_detect)
    return calls


def counted_jpg(n: int, seed: int) -> bytes:
    return jpg(seed, (1000 + n, 750))


# ----------------------------------------------------------------- analyze


def test_three_photos_are_summed(client):
    r = client.post("/api/analyze", files=files(("a.jpg", jpg(1)), ("b.jpg", jpg(2)), ("c.jpg", jpg(3))))
    assert r.status_code == 200, r.text
    body = r.json()
    photos = body["photos"]
    assert [p["index"] for p in photos] == [0, 1, 2]
    assert [p["filename"] for p in photos] == ["a.jpg", "b.jpg", "c.jpg"]
    assert all(p["included"] and p["duplicate_of"] is None for p in photos)
    assert set(photos[0]) == {"index", "filename", "image", "detections", "count", "included", "duplicate_of"}
    for p in photos:
        assert p["count"] == len(p["detections"]) > 0
        assert p["image"] == {"width": 1024, "height": 768}
    total = sum(p["count"] for p in photos)
    assert body["summary"]["total"] == total
    assert sum(c["subtotal"] for c in body["summary"]["by_class"]) == body["pricing"]["suggested_price"]
    ids = [d["id"] for p in photos for d in p["detections"]]
    assert ids == list(range(1, total + 1))  # unique across the lot
    # deprecated top-level fields = first photo
    assert body["image"] == photos[0]["image"]
    assert body["detections"] == photos[0]["detections"]
    assert any("summed over 3 photos" in n for n in body["pricing"]["notes"])
    assert "in 3 photos" in body["explanation"]


def test_duplicate_photos_are_excluded(client):
    a, b = stack_photo(11, (1600, 1200)), stack_photo(12, (1600, 1200))
    exact = encode(a, quality=90)
    reencoded = encode(Image.open(io.BytesIO(exact)), quality=45)
    resized = encode(a.resize((800, 600)), quality=70)
    r = client.post("/api/analyze", files=files(
        ("a.jpg", exact), ("b.jpg", encode(b, quality=90)), ("a_copy.jpg", exact),
        ("a_whatsapp.jpg", reencoded), ("a_small.jpg", resized),
    ))
    assert r.status_code == 200, r.text
    body = r.json()
    photos = body["photos"]
    assert [p["duplicate_of"] for p in photos] == [None, None, 0, 0, 0]
    assert [p["included"] for p in photos] == [True, True, False, False, False]
    # duplicates are still detected (the UI can turn them back on) but not counted
    assert all(p["count"] > 0 for p in photos)
    assert body["summary"]["total"] == photos[0]["count"] + photos[1]["count"]
    notes = body["pricing"]["notes"]
    assert any("Photo 3 (a_copy.jpg) looks like a copy of photo 1 (a.jpg)" in n for n in notes)
    assert sum("looks like a copy" in n for n in notes) == 3
    assert any("summed over 2 photos" in n for n in notes)
    assert photos[4]["image"] == {"width": 800, "height": 600}


def test_different_photos_are_not_flagged(client):
    r = client.post("/api/analyze", files=files(*[(f"{s}.jpg", jpg(s)) for s in range(20, 26)]))
    assert r.status_code == 200
    assert all(p["duplicate_of"] is None and p["included"] for p in r.json()["photos"])


def test_single_photo_has_no_lot_notes(client):
    r = client.post("/api/analyze", files=files(("a.jpg", jpg(1))))
    body = r.json()
    assert len(body["photos"]) == 1
    assert not any("summed" in n or "copy" in n for n in body["pricing"]["notes"])


def test_legacy_photo_field(client):
    r = client.post("/api/analyze", files={"photo": ("old.jpg", jpg(5), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["photos"]) == 1 and body["photos"][0]["filename"] == "old.jpg"
    assert body["photos"][0]["detections"] == body["detections"]
    assert body["summary"]["total"] == len(body["detections"])


def test_legacy_photo_comes_first(client):
    r = client.post("/api/analyze", files=[("photos", ("new1.jpg", jpg(1), "image/jpeg")),
                                           ("photo", ("legacy.jpg", jpg(2), "image/jpeg")),
                                           ("photos", ("new2.jpg", jpg(3), "image/jpeg"))])
    assert r.status_code == 200, r.text
    assert [p["filename"] for p in r.json()["photos"]] == ["legacy.jpg", "new1.jpg", "new2.jpg"]


def test_filename_is_sanitized(client):
    r = client.post("/api/analyze", files=files(("../../etc/x.jpg", jpg(1)), ("C:\\Users\\me\\p.jpg", jpg(2))))
    assert [p["filename"] for p in r.json()["photos"]] == ["x.jpg", "p.jpg"]


def test_clean_filename():
    assert main._clean_filename("a/b\x00c\x07.jpg", 0) == "bc.jpg"
    assert main._clean_filename(None, 2) == "photo3"
    assert len(main._clean_filename("x" * 1000, 0)) == 200


def test_quantity_mismatch_resolved_by_second_photo(client, fixed_counts):
    text = "Продам европоддоны 1 сорт, 25 шт, 3000 тг/шт, Алматы"
    one = client.post("/api/analyze", files=files(("a.jpg", counted_jpg(12, 1))), data={"listing_text": text})
    p1 = one.json()["pricing"]
    assert one.json()["listing"]["claimed_quantity"] == 25
    assert p1["quantity_mismatch"] is True and p1["verdict"] == "unknown"
    assert any("detected in the photo" in n for n in p1["notes"])

    two = client.post("/api/analyze", files=files(("a.jpg", counted_jpg(12, 1)), ("b.jpg", counted_jpg(13, 2))),
                      data={"listing_text": text})
    body = two.json()
    p2 = body["pricing"]
    assert body["summary"]["total"] == 25
    assert p2["quantity_mismatch"] is False
    assert p2["suggested_price"] == 25 * 3500
    assert p2["seller_price"] == 75000 and p2["verdict"] == "good_deal"
    assert p2["difference_pct"] == round((75000 - 87500) / 87500 * 100, 1)


def test_mismatch_note_mentions_included_photos(client, fixed_counts):
    r = client.post("/api/analyze", files=files(("a.jpg", counted_jpg(5, 1)), ("b.jpg", counted_jpg(6, 2))),
                    data={"listing_text": "Поддоны 50 шт, 100000 тг за все"})
    notes = r.json()["pricing"]["notes"]
    assert any("11 were detected in the 2 included photos" in n for n in notes)
    assert any("than the photos" in n for n in notes)


# ----------------------------------------------------------------- limits / errors


def test_more_than_ten_photos_is_422(client, fixed_counts):
    r = client.post("/api/analyze", files=files(*[(f"{i}.jpg", jpg(i, (320, 240))) for i in range(11)]))
    assert r.status_code == 422 and "at most 10" in _detail(r)
    assert fixed_counts == []
    ok = client.post("/api/analyze", files=files(*[(f"{i}.jpg", jpg(i, (320, 240))) for i in range(10)]))
    assert ok.status_code == 200 and len(ok.json()["photos"]) == 10


def test_total_size_limit_is_413(client, monkeypatch):
    data = jpg(1, (1600, 1200), quality=95)
    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", str(2.5 * len(data) / (1024 * 1024)))
    assert client.post("/api/analyze", files=files(("a", data), ("b", data))).status_code == 200
    r = client.post("/api/analyze", files=files(("a", data), ("b", data), ("c", data)))
    assert r.status_code == 413 and "all photos together" in _detail(r)


def test_total_limit_checked_in_endpoint_too(client, monkeypatch):
    # Below the middleware limit (which allows multipart overhead) but above the photo sum.
    data = jpg(1, (1600, 1200), quality=95)
    monkeypatch.setenv("MAX_TOTAL_UPLOAD_MB", str(1.9 * len(data) / (1024 * 1024)))
    monkeypatch.setattr(main, "_BODY_OVERHEAD", 10 * 1024 * 1024)
    r = client.post("/api/analyze", files=files(("a", data), ("b", data)))
    assert r.status_code == 413 and "all photos together" in _detail(r)


def test_per_photo_limit_names_the_file(client, monkeypatch):
    small, big = jpg(1, (320, 240)), jpg(2, (1600, 1200), quality=95)
    assert len(small) < len(big) / 2
    monkeypatch.setenv("MAX_UPLOAD_MB", str(len(big) / 2 / (1024 * 1024)))
    r = client.post("/api/analyze", files=files(("small.jpg", small), ("big.jpg", big)))
    assert r.status_code == 413
    assert "Photo 2 (big.jpg) is too large" in _detail(r)


def test_corrupt_photo_rejects_whole_lot(client, fixed_counts):
    truncated = jpg(2)[:4000]  # valid JPEG header, missing data
    r = client.post("/api/analyze", files=files(("good.jpg", counted_jpg(3, 1)), ("broken.jpg", truncated),
                                                ("good2.jpg", counted_jpg(4, 3))))
    assert r.status_code == 422
    assert "Photo 2 (broken.jpg)" in _detail(r) and "not a readable image" in _detail(r)
    assert fixed_counts == []  # nothing was detected


def test_wrong_format_names_the_file(client):
    gif = io.BytesIO()
    Image.new("RGB", (32, 32)).save(gif, format="GIF")
    r = client.post("/api/analyze", files=[("photos", ("a.jpg", jpg(1), "image/jpeg")),
                                           ("photos", ("anim.gif", gif.getvalue(), "image/gif"))])
    assert r.status_code == 415 and _detail(r).startswith("Photo 2 (anim.gif): GIF")


def test_empty_second_photo(client):
    r = client.post("/api/analyze", files=files(("a.jpg", jpg(1)), ("b.jpg", b"")))
    assert r.status_code == 422 and "Photo 2 (b.jpg)" in _detail(r) and "empty" in _detail(r)


def test_no_photos(client):
    r = client.post("/api/analyze", data={"listing_text": "x"})
    assert r.status_code == 422 and "photos" in _detail(r)


def test_detection_runs_sequentially_under_lock(client, monkeypatch):
    import threading

    active, peak = [0], [0]
    guard = threading.Lock()
    real = detector.detect

    def tracked(image):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            return real(image)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(detector, "detect", tracked)
    r = client.post("/api/analyze", files=files(*[(f"{i}.jpg", jpg(i)) for i in range(4)]))
    assert r.status_code == 200 and peak[0] == 1


def test_llm_sees_lot_and_notes(client, monkeypatch, fixed_counts):
    seen = {}

    class Fake:
        name = "openai"

        def run_tools(self, system, user, tools, handler, max_steps):
            seen["user"] = user
            seen["price"] = handler("calculate_price", {})
            return "Explained."

    monkeypatch.setattr(llm, "get_provider", lambda: Fake())
    a = counted_jpg(4, 1)
    r = client.post("/api/analyze", files=files(("a.jpg", a), ("b.jpg", counted_jpg(5, 2)), ("c.jpg", a)))
    body = r.json()
    assert body["meta"]["llm_provider"] == "openai" and body["explanation"] == "Explained."
    assert "summed over 2 photos" in seen["user"]
    assert seen["price"]["summary"]["total"] == 9
    assert any("looks like a copy" in n for n in seen["price"]["pricing"]["notes"])
    assert body["pricing"]["notes"] == seen["price"]["pricing"]["notes"]


# ----------------------------------------------------------------- reprice


def _reprice_body(analyze_body, included=None):
    photos = []
    for p in analyze_body["photos"]:
        inc = p["included"] if included is None else included[p["index"]]
        photos.append({"index": p["index"], "included": inc, "detections": p["detections"]})
    return {"photos": photos, "listing": analyze_body["listing"]}


def test_reprice_toggle_changes_totals(client, fixed_counts, monkeypatch):
    text = "Продам европоддоны 1 сорт, 25 шт, 3000 тг/шт, Алматы"
    body = client.post("/api/analyze", files=files(("a.jpg", counted_jpg(12, 1)), ("b.jpg", counted_jpg(13, 2))),
                       data={"listing_text": text}).json()

    def no_llm():
        raise AssertionError("reprice must not call the LLM")

    monkeypatch.setattr(llm, "get_provider", no_llm)
    same = client.post("/api/reprice", json=_reprice_body(body))
    assert same.status_code == 200, same.text
    out = same.json()
    assert set(out) == {"summary", "pricing", "explanation", "photos"}
    assert out["summary"] == body["summary"] and out["pricing"] == body["pricing"]

    off = client.post("/api/reprice", json=_reprice_body(body, {0: True, 1: False})).json()
    assert off["summary"]["total"] == 12
    assert off["pricing"]["suggested_price"] == 12 * 3500
    assert off["pricing"]["quantity_mismatch"] is True and off["pricing"]["verdict"] == "unknown"
    assert any("Excluded from the totals: photo 2." == n for n in off["pricing"]["notes"])
    assert not any("summed" in n for n in off["pricing"]["notes"])
    assert "Detected 12 pallets" in off["explanation"]

    none = client.post("/api/reprice", json=_reprice_body(body, {0: False, 1: False})).json()
    assert none["summary"] == {"total": 0, "by_class": []}
    assert none["pricing"]["suggested_price"] == 0
    assert none["pricing"]["notes"][:2] == ["Excluded from the totals: photo 1, photo 2.",
                                            "No photos are included; cannot suggest a price."]
    assert none["explanation"] == "No photos are included, so no purchase price can be suggested."


def test_reprice_turns_duplicate_back_on(client):
    a = jpg(31)
    body = client.post("/api/analyze", files=files(("a.jpg", a), ("b.jpg", a))).json()
    assert body["photos"][1]["duplicate_of"] == 0
    both = client.post("/api/reprice", json=_reprice_body(body, {0: True, 1: True})).json()
    assert both["summary"]["total"] == 2 * body["summary"]["total"]


def test_reprice_ignores_client_prices(client):
    det = {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "type": "euro", "grade": "grade_1",
           "confidence": 0.9, "unit_price": 1, "subtotal": 1}
    req = {"photos": [{"index": 0, "included": True, "detections": [det], "count": 99,
                       "filename": "a.jpg", "image": {"width": 1, "height": 1}, "duplicate_of": None}],
           "listing": None}
    r = client.post("/api/reprice", json=req)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["summary"]["total"] == 1
    assert out["summary"]["by_class"][0]["unit_price"] == 3500
    assert out["pricing"]["suggested_price"] == 3500


def _det(**over):
    d = {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "type": "euro", "grade": "grade_1",
         "confidence": 0.9}
    d.update(over)
    return d


@pytest.mark.parametrize("req", [
    {"photos": [{"index": 0, "included": True, "detections": [_det(type="pallet")]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(grade="perfect")]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(confidence=1.5)]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(box={"x1": 5, "y1": 0, "x2": 1, "y2": 10})]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(box={"x1": -1, "y1": 0, "x2": 1, "y2": 10})]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(box={"x1": 0, "y1": 0, "x2": 1e9, "y2": 10})]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(box={"x1": 0, "y1": 0, "x2": "a", "y2": 10})]}]},
    {"photos": [{"index": 0, "included": True, "detections": [_det(id="1")]}]},
    {"photos": [{"index": 0, "included": "yes", "detections": []}]},
    {"photos": [{"index": 10, "included": True, "detections": []}]},
    {"photos": [{"index": 0, "included": True, "detections": []}, {"index": 0, "included": True, "detections": []}]},
    {"photos": [{"index": i, "included": True, "detections": []} for i in range(11)]},
    {"photos": []},
    {"photos": [{"index": 0, "included": True, "detections": []}], "listing": {"seller_price": -5}},
    {"photos": [{"index": 0, "included": True, "detections": []}], "listing": {"seller_price": "100"}},
    {"photos": [{"index": 0, "included": True, "detections": []}],
     "listing": {"claimed_quantity": 5, "suggested_price": 1}},
    {"photos": [{"index": 0, "included": True, "detections": []}], "pricing": {"suggested_price": 1}},
    {"listing": None},
])
def test_reprice_rejects_tampered_input(client, req):
    r = client.post("/api/reprice", json=req)
    assert r.status_code == 422, r.text
    _detail(r)


def test_reprice_rejects_nan(client):
    raw = '{"photos": [{"index": 0, "included": true, "detections": [{"id": 1, "box": {"x1": 0, "y1": 0, ' \
          '"x2": NaN, "y2": 10}, "type": "euro", "grade": "grade_1", "confidence": 0.5}]}]}'
    r = client.post("/api/reprice", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_reprice_detection_limit(client):
    many = [_det(id=i) for i in range(1001)]
    req = {"photos": [{"index": 0, "included": True, "detections": many},
                      {"index": 1, "included": False, "detections": many}]}
    r = client.post("/api/reprice", json=req)
    assert r.status_code == 422 and "too many detections" in _detail(r)
    req["photos"][1]["detections"] = many[:999]
    assert client.post("/api/reprice", json=req).status_code == 200


def test_reprice_body_limit(client):
    pad = "x" * (3 * 1024 * 1024)
    r = client.post("/api/reprice", content=json.dumps({"photos": [], "pad": pad}),
                    headers={"content-type": "application/json"})
    assert r.status_code == 413 and "too large" in _detail(r)


def test_reprice_listing_currency_conversion_is_server_side(client, tmp_path, monkeypatch):
    req = {"photos": [{"index": 0, "included": True, "detections": [_det()]}],
           "listing": {"claimed_quantity": 1, "city": None, "seller_price": 10, "currency": "USD"}}
    out = client.post("/api/reprice", json=req).json()
    assert out["pricing"]["seller_price"] is None  # no USD rate in prices.yaml: not compared
    assert out["pricing"]["verdict"] == "unknown"


def test_agent_public_signatures_unchanged():
    dets = [Detection(id=1, box=Box(x1=0, y1=0, x2=1, y2=1), type="euro", grade="grade_1", confidence=1)]
    listing, result, text = agent.analyze_lot(dets, "5 шт 1000 тг")
    assert result.suggested_price == 3500 and isinstance(text, str)
    from app import pricing

    assert pricing.price_lot(dets).suggested_price == 3500
