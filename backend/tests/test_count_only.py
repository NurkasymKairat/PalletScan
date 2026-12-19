"""Count-only (single-class) model: detector loading, unknown/unknown detections, flat pricing."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config, detector, pricing
from app.main import app
from app.schemas import Detection, Listing

from .conftest import dets, jpeg_bytes
from .test_detector import FakeYOLO, NamedFakeYOLO, _use_fake_weights, fake_result

TABLE = {
    "currency": "KZT",
    "prices": {
        "euro": {"grade_1": 3000, "grade_2": 2000, "needs_repair": 1000},
        "standard": {"grade_1": 2500, "grade_2": 1500, "needs_repair": 500},
    },
    "unsorted_price": 2000,
    "settings": {
        "verdict": {"good_deal_max_pct": 0, "fair_max_pct": 15},
        "quantity_tolerance_abs": 2,
        "quantity_tolerance_pct": 10,
    },
}
U = ("unknown", "unknown")


@pytest.fixture
def client():
    return TestClient(app)


# --------------------------------------------------------------------------- #
# Weights: which class names are accepted
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["pallet", "pallets", "Pallet", "Pallets", "паллета", "Поддоны", "item",
                                  "wooden-pallet"])
def test_single_class_pallet_model_is_count_only(monkeypatch, tmp_path, caplog, name):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), {0: name}))
    info = detector.detector_info()
    assert info["detector"] == "yolo" and info["model_mode"] == "count_only"
    assert info["class_names"] == [name]
    assert "Single-class weights" not in caplog.text  # expected name: no warning


def test_single_class_unexpected_name_is_accepted_with_warning(monkeypatch, tmp_path, caplog):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), {0: "box"}))
    info = detector.detector_info()
    assert info["detector"] == "yolo" and info["model_mode"] == "count_only"
    assert info["class_names"] == ["box"]
    assert "Single-class weights with class name 'box'" in caplog.text


def test_six_class_model_is_classified(monkeypatch, tmp_path):
    names = dict(enumerate(config.CLASS_NAMES))
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), names))
    info = detector.detector_info()
    assert info["model_mode"] == "classified" and info["class_names"] == config.CLASS_NAMES


@pytest.mark.parametrize("names", [
    {i: f"coco{i}" for i in range(80)} | {0: "person", 1: "bicycle"},  # stock COCO-like weights
    {0: "pallet", 1: "forklift"},  # foreign 2-class model
])
def test_foreign_multi_class_models_are_rejected(monkeypatch, tmp_path, caplog, names):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), names))
    assert detector.detector_info()["detector"] == "mock"
    assert "not a single-class pallet model" in caplog.text


def test_count_only_detections_are_unknown_and_use_agnostic_nms(monkeypatch):
    calls = []

    class Model(FakeYOLO):
        names = {0: "pallet"}

        def predict(self, image, conf, verbose, **kwargs):
            calls.append(kwargs)
            return [self.result]

    r = fake_result([[0, 0, 50, 20], [0, 20, 50, 40], [0, 0, 5, 5]], [0.9, 0.8, 0.1], [0, 0, 0], names={0: "pallet"})
    detector.set_model(Model(r), version="pallet.pt:x")
    out = detector.detect(Image.new("RGB", (64, 48)))
    assert len(out) == 2 and all((d.type, d.grade) == U for d in out)
    assert calls[0].get("agnostic_nms") is True
    assert detector.detector_info()["model_mode"] == "count_only"


def test_parse_single_class_result_with_any_name():
    r = fake_result([[0, 0, 10, 10]], [0.9], [0], names={0: "Pallets"})
    out = detector.parse_yolo_result(r, 100, 100)
    assert [(d.type, d.grade) for d in out] == [U]


# --------------------------------------------------------------------------- #
# Mock detector modes
# --------------------------------------------------------------------------- #
def test_mock_default_is_classified():
    out = detector.detect(Image.new("RGB", (640, 480), (100, 80, 60)))
    assert all(d.type != "unknown" for d in out)
    assert detector.detector_info()["model_mode"] == "classified"


def test_mock_count_only_mode(monkeypatch):
    img = Image.new("RGB", (640, 480), (100, 80, 60))
    classified = detector.detect(img)
    monkeypatch.setenv("PALLET_MOCK_MODE", "count_only")
    out = detector.detect(img)
    assert [d.box for d in out] == [d.box for d in classified]  # same boxes, no classes
    assert all((d.type, d.grade) == U for d in out)
    assert detector.detector_info() == {"detector": "mock", "model_version": "mock",
                                        "model_mode": "count_only", "class_names": None}


# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #
def test_flat_price_for_unknown_detections():
    r = pricing.price_lot(dets({U: 10}), None, TABLE)
    assert r.suggested_price == 20000 and r.price_per_pallet_avg == 2000
    assert r.verdict == "unknown"
    assert any("only counts pallets" in n and "2 000 KZT per pallet" in n for n in r.notes)
    s = pricing.summarize(dets({U: 10}), TABLE)
    assert [c.model_dump() for c in s.by_class] == [
        {"type": "unknown", "grade": "unknown", "count": 10, "unit_price": 2000, "subtotal": 20000}]


@pytest.mark.parametrize("seller, verdict", [(19000, "good_deal"), (22000, "fair"), (30000, "overpriced")])
def test_count_only_verdicts_unchanged(seller, verdict):
    r = pricing.price_lot(dets({U: 10}), Listing(claimed_quantity=10, seller_price=seller, currency="KZT"), TABLE)
    assert r.verdict == verdict and r.quantity_mismatch is False


def test_count_only_mismatch_notes_say_flat_price():
    r = pricing.price_lot(dets({U: 10}), Listing(claimed_quantity=20, seller_price=50000, currency="KZT"), TABLE)
    joined = " ".join(r.notes)
    assert r.quantity_mismatch and r.verdict == "unknown"
    assert "flat unsorted price: 40 000 KZT" in joined and "for the unsorted pallets" in joined


def test_classified_notes_do_not_mention_count_only():
    r = pricing.price_lot(dets({("euro", "grade_1"): 3}), None, TABLE)
    assert not any("only counts" in n for n in r.notes)


def test_missing_unsorted_price_errors_only_when_needed():
    table = {k: v for k, v in TABLE.items() if k != "unsorted_price"}
    assert pricing.price_lot(dets({("euro", "grade_1"): 2}), None, table).suggested_price == 6000
    with pytest.raises(pricing.PriceTableError, match="unsorted_price"):
        pricing.price_lot(dets({U: 2}), None, table)


def test_price_table_unsorted_price_validation(tmp_path):
    base = "prices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n" \
           "settings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n"
    ok = tmp_path / "ok.yaml"
    ok.write_text(base)
    assert pricing.load_price_table(str(ok))["unsorted_price"] is None  # optional
    bad = tmp_path / "bad.yaml"
    bad.write_text(base + "unsorted_price: cheap\n")
    with pytest.raises(pricing.PriceTableError, match="unsorted_price"):
        pricing.load_price_table(str(bad))
    assert pricing.load_price_table()["unsorted_price"] > 0  # the shipped table has one


def test_partial_unknown_is_rejected():
    with pytest.raises(ValueError, match="both be 'unknown'"):
        Detection(id=1, box={"x1": 0, "y1": 0, "x2": 1, "y2": 1}, type="euro", grade="unknown", confidence=1)


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def test_analyze_count_only_mock(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "count_only")
    assert client.get("/api/health").json()["model_mode"] == "count_only"
    r = client.post("/api/analyze", files={"photos": ("a.jpg", jpeg_bytes((1280, 960)), "image/jpeg")},
                    data={"listing_text": "Продам поддоны 30 шт, 60000 тг, Алматы"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["meta"]["model_mode"] == "count_only"
    n = body["summary"]["total"]
    assert n > 0 and all((d["type"], d["grade"]) == U for d in body["photos"][0]["detections"])
    unit = pricing.load_price_table()["unsorted_price"]
    assert body["summary"]["by_class"] == [
        {"type": "unknown", "grade": "unknown", "count": n, "unit_price": unit, "subtotal": n * unit}]
    assert body["pricing"]["suggested_price"] == n * unit
    assert any("only counts pallets" in note for note in body["pricing"]["notes"])
    assert f"Detected {n} pallets (count only: type and grade not recognised)." in body["explanation"]

    rep = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True,
                                                        "detections": body["photos"][0]["detections"]}],
                                            "listing": body["listing"]})
    assert rep.status_code == 200, rep.text
    assert rep.json()["summary"] == body["summary"]
    assert rep.json()["pricing"] == body["pricing"]


def test_reprice_rejects_partial_unknown(client):
    d = {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}, "type": "unknown", "grade": "grade_1",
         "confidence": 0.5}
    r = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True, "detections": [d]}]})
    assert r.status_code == 422 and "unknown" in r.json()["detail"]


def test_reprice_unknown_without_unsorted_price_is_503(client, tmp_path, monkeypatch):
    p = tmp_path / "prices.yaml"
    p.write_text("prices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "settings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(p))
    d = {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}, "type": "unknown", "grade": "unknown",
         "confidence": 0.5}
    r = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True, "detections": [d]}]})
    assert r.status_code == 503 and "unsorted_price" in r.json()["detail"]


def test_startup_refuses_count_only_model_without_unsorted_price(tmp_path, monkeypatch):
    p = tmp_path / "prices.yaml"
    p.write_text("prices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "settings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(p))
    with TestClient(app):  # classified mock: the flat price is not needed
        pass
    monkeypatch.setenv("PALLET_MOCK_MODE", "count_only")
    with pytest.raises(RuntimeError, match="unsorted_price"):
        with TestClient(app):
            pass


def test_llm_brief_carries_unknown_rows(monkeypatch):
    from app import agent

    seen = {}

    class Provider(SimpleNamespace):
        name = "openai"

        def run_tools(self, system, user, tools, handler, max_steps):
            seen["system"], seen["user"] = system, user
            handler("calculate_price", {})
            return "Explained."

    monkeypatch.setattr(agent.llm, "get_provider", lambda: Provider())
    a = agent.run_analysis(dets({U: 4}), None)
    assert '"type": "unknown"' in seen["user"] and "unsorted" in seen["system"]
    assert a.pricing.suggested_price == 4 * pricing.load_price_table()["unsorted_price"]
