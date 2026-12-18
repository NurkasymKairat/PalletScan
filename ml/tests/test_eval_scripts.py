"""Offline tests of the eval scripts with small fakes for the backend functions."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from eval import eval_detection, eval_listings, eval_pricing
from eval.common import detection_to_item, item_to_detection_dict, read_yolo_labels


# --------------------------------------------------------------------------- #
# Fakes mimicking the backend signatures
# --------------------------------------------------------------------------- #
def det(x1, y1, x2, y2, t="euro", g="grade_1", conf=0.9, i=0):
    return {"id": i, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "type": t, "grade": g, "confidence": conf}


def fake_price_lot(detections, listing=None, price_table=None):
    prices = {"grade_1": 3000, "grade_2": 2000, "needs_repair": 1000}
    total = sum(prices[(d["grade"] if isinstance(d, dict) else d.grade)] for d in detections)
    return SimpleNamespace(suggested_price=float(total), currency="KZT", verdict="fair")


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def _test_split(tmp_path: Path) -> Path:
    test = tmp_path / "test"
    (test / "images").mkdir(parents=True)
    (test / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(test / "images" / "a_1.jpg")
    Image.new("RGB", (200, 100)).save(test / "images" / "b_1.png")
    # a_1: two euro_grade_1 boxes; b_1: one standard_needs_repair
    (test / "labels" / "a_1.txt").write_text("0 0.25 0.5 0.5 1.0\n0 0.75 0.5 0.5 1.0\n")
    (test / "labels" / "b_1.txt").write_text("5 0.5 0.5 0.5 0.5\n")
    return test


def test_label_and_detection_conversion():
    items = read_yolo_labels(Path("/nonexistent.txt"), 10, 10)
    assert items == []
    it = detection_to_item(det(1, 2, 3, 4, "standard", "needs_repair", 0.5))
    assert it == {"box": (1.0, 2.0, 3.0, 4.0), "cls": 5, "confidence": 0.5}
    back = item_to_detection_dict(it, 7)
    assert back["type"] == "standard" and back["grade"] == "needs_repair" and back["id"] == 7
    ns = SimpleNamespace(box=SimpleNamespace(x1=0, y1=0, x2=1, y2=1), type="euro", grade="grade_2", confidence=1.0)
    assert detection_to_item(ns)["cls"] == 1


def test_eval_detection_with_predictions_file(tmp_path):
    test = _test_split(tmp_path)
    preds = {"images": {
        "a_1.jpg": [det(0, 0, 100, 100), det(100, 0, 200, 100, "euro", "grade_2"), det(0, 0, 5, 5, conf=0.1)],
        "b_1": [],  # matched by stem
        "zzz.jpg": [],
    }}
    pf = tmp_path / "preds.json"
    pf.write_text(json.dumps(preds))
    names = ["a_1.jpg", "b_1.png"]
    predict, cov = eval_detection.predictor_from_file(eval_detection.load_predictions_file(pf), names)
    m = eval_detection.run(test, predict, iou_thr=0.5, min_conf=0.3)
    assert cov["unknown_keys"] == ["zzz.jpg"] and cov["missing"] == []
    assert m["counting"]["mae"] == pytest.approx(0.5)  # a: 2 vs 2, b: 0 vs 1
    assert m["boxes"]["matched"] == 2 and m["boxes"]["missed"] == 1 and m["boxes"]["extra"] == 0
    assert m["classification"]["type_accuracy"] == 1.0
    assert m["classification"]["grade_accuracy"] == 0.5
    md = eval_detection.to_markdown(m)
    assert "Count MAE" in md and "true \\ pred" in md


def test_eval_detection_with_injected_detector(tmp_path):
    test = _test_split(tmp_path)

    def fake_detect(image):
        assert isinstance(image, Image.Image)
        if image.size == (200, 100):
            return [SimpleNamespace(id=0, box=SimpleNamespace(x1=50, y1=25, x2=150, y2=75), type="standard",
                                    grade="needs_repair", confidence=0.8)]
        return []

    m = eval_detection.run(test, eval_detection.yolo_predictor(fake_detect))
    assert m["counting"]["n_images"] == 2
    assert m["boxes"]["matched"] == 1  # the b_1 box


def test_predictions_file_bad_format(tmp_path):
    pf = tmp_path / "p.json"
    pf.write_text("[1, 2]")
    with pytest.raises(SystemExit):
        eval_detection.load_predictions_file(pf)


# --------------------------------------------------------------------------- #
# Listings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("a, b", [
    ("Алматы", "Almaty"), ("  ALMATY ", "almaty"), ("г. Алматы", "Almaty"), ("Алма-Ата", "Almaty"),
    ("Астана", "Nur-Sultan"), ("Шымкент", "Shymkent"), ("Қарағанды", "Караганда"),
    ("Усть-Каменогорск", "Ust-Kamenogorsk"), (None, None), ("", None),
])
def test_city_equal(a, b):
    assert eval_listings.city_equal(a, b)


def test_city_not_equal():
    assert not eval_listings.city_equal("Алматы", "Астана")
    assert not eval_listings.city_equal("Almaty", None)


def test_quantity_and_price_checks():
    assert eval_listings.quantity_equal(120, 120) and eval_listings.quantity_equal("120", 120)
    assert not eval_listings.quantity_equal(None, 120)
    assert eval_listings.quantity_equal(None, None)
    assert eval_listings.price_equal(360000 * 1.009, 360000)
    assert not eval_listings.price_equal(360000 * 1.02, 360000)
    assert not eval_listings.price_equal("abc", 1)


def test_eval_listings_run_on_example_file():
    rows = eval_listings.read_jsonl(eval_listings.DATA_DIR / "listings.example.jsonl")
    assert len(rows) == 5
    by_text = {r["text"]: r["expected"] for r in rows}

    def perfect(text):
        e = by_text[text]
        city = {"Алматы": "Almaty"}.get(e["city"], e["city"])  # transliterated output still counts
        return SimpleNamespace(claimed_quantity=e["claimed_quantity"], city=city, seller_price=e["seller_price"],
                               currency="KZT")

    m = eval_listings.run(rows, perfect)
    assert m["all_fields_correct_rate"] == 1.0

    def broken(text):
        if "Шымкент" in text or "Shymkent" in text:
            raise RuntimeError("LLM timeout")
        return {"claimed_quantity": None, "city": None, "seller_price": None}

    m = eval_listings.run(rows, broken, log=lambda *_: None)
    assert m["errors"] == 1
    assert m["field_accuracy"]["claimed_quantity"] == pytest.approx(1 / 5)  # only example04 has None quantity
    assert m["all_fields_correct_rate"] == 0.0
    assert "Errors" in eval_listings.to_markdown(m)


# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #
def test_eval_pricing_vision_vs_ground_truth(tmp_path):
    Image.new("RGB", (100, 100)).save(tmp_path / "lot1.jpg")
    (tmp_path / "lot1.txt").write_text("0 0.5 0.2 0.8 0.2\n0 0.5 0.5 0.8 0.2\n2 0.5 0.8 0.8 0.2\n")
    rows = [
        # GT price = 3000+3000+1000 = 7000; vision sees only two grade_1 -> 6000
        {"id": "lot1", "photo": "lot1.jpg", "labels": "lot1.txt", "text": "t", "expert_price": 7000},
        # labels only, no photo: GT 3000 vs expert 4000 -> 25% off
        {"id": "lot2", "photo": None, "labels": "lot1_missing_ok.txt", "text": "t", "expert_price": 4000},
    ]
    (tmp_path / "lot1_missing_ok.txt").write_text("0 0.5 0.5 0.5 0.5\n")

    def fake_detect(image):
        return [det(0, 0, 10, 10), det(0, 10, 10, 20)]

    m = eval_pricing.run(rows, tmp_path, detect=fake_detect, extract_listing=lambda t: {"claimed_quantity": 3},
                         price_lot=fake_price_lot)
    v, g = m["vision"], m["ground_truth_labels"]
    assert v["n_lots"] == 1 and v["within_10pct_rate"] == 0.0  # 6000 vs 7000 = -14%
    assert v["median_abs_pct_error"] == pytest.approx(100 / 7)
    assert g["n_lots"] == 2 and g["within_10pct_rate"] == 0.5
    assert m["per_lot"][0]["gt_count"] == 3 and m["per_lot"][0]["vision_count"] == 2
    assert "Ground-truth labels" in eval_pricing.to_markdown(m)


def test_eval_pricing_example_file_parses_and_runs():
    data = eval_pricing.DATA_DIR / "lots.example.jsonl"
    rows = eval_pricing.read_jsonl(data)
    m = eval_pricing.run(rows, data.parent, detect=None, extract_listing=lambda t: None, price_lot=fake_price_lot)
    assert m["ground_truth_labels"]["n_lots"] == 4
    assert all(r["gt_count"] for r in m["per_lot"])
    multi = next(r for r in m["per_lot"] if r["id"] == "lot_example04")
    assert multi["gt_count"] == 9  # 5 + 4 pallets in two label files, summed
    assert multi["gt_price"] == 7 * 3000 + 2 * 2000


def _photo(path, seed):
    import random

    rnd = random.Random(seed)
    img = Image.frombytes("L", (200, 150), rnd.randbytes(200 * 150)).convert("RGB")
    img.save(path, quality=90)
    return img


def test_eval_pricing_multi_photo_lot_sums_and_skips_duplicates(tmp_path):
    _photo(tmp_path / "a.jpg", 1)
    _photo(tmp_path / "b.jpg", 2)
    Image.open(tmp_path / "a.jpg").save(tmp_path / "a_copy.jpg", quality=50)
    (tmp_path / "a.txt").write_text("0 0.5 0.2 0.8 0.2\n0 0.5 0.5 0.8 0.2\n")
    (tmp_path / "b.txt").write_text("1 0.5 0.5 0.8 0.2\n")
    (tmp_path / "a_copy.txt").write_text("0 0.5 0.2 0.8 0.2\n0 0.5 0.5 0.8 0.2\n")
    seen = []

    def fake_detect(image):
        seen.append(image.size)
        return [det(0, 0, 10, 10), det(0, 10, 10, 20)]

    def fake_dedup(images):
        # stands in for app.dedup: the third photo is a copy of the first
        assert len(images) == 3
        return [None, None, 0]

    rows = [{"id": "multi", "photo": "a.jpg", "photos": ["b.jpg", "a_copy.jpg"],
             "labels": ["a.txt", "b.txt", "a_copy.txt"], "text": "t", "expert_price": 8000}]
    m = eval_pricing.run(rows, tmp_path, detect=fake_detect, extract_listing=lambda t: None,
                         price_lot=fake_price_lot, dedup=fake_dedup)
    r = m["per_lot"][0]
    assert r["n_photos"] == 3 and r["duplicates"] == [2]
    assert len(seen) == 2  # the duplicate is not detected
    assert r["vision_count"] == 4 and r["vision_price"] == 12000
    assert r["gt_count"] == 3 and r["gt_price"] == 3000 + 3000 + 2000
    assert r["gt_within"] is True
    assert "1 dup." in eval_pricing.to_markdown(m)

    # without a duplicate checker everything is summed
    m = eval_pricing.run(rows, tmp_path, detect=fake_detect, extract_listing=lambda t: None,
                         price_lot=fake_price_lot)
    assert m["per_lot"][0]["vision_count"] == 6 and m["per_lot"][0]["gt_count"] == 5


def test_eval_pricing_backend_dedup_on_real_copies(tmp_path):
    # app.dedup needs only Pillow, so this runs in the light ml environment too
    check = eval_pricing.backend_dedup()
    a = _photo(tmp_path / "a.jpg", 1)
    b = _photo(tmp_path / "b.jpg", 2)
    a2 = Image.open(tmp_path / "a.jpg").convert("RGB").resize((400, 300))
    assert check([a, b, a2, a.copy()]) == [None, None, 0, 0]


def test_eval_pricing_missing_photo_in_multi_photo_lot(tmp_path):
    _photo(tmp_path / "a.jpg", 1)
    rows = [{"id": "x", "photos": ["a.jpg", "missing.jpg"], "text": "", "expert_price": 1}]
    m = eval_pricing.run(rows, tmp_path, detect=lambda im: [], extract_listing=lambda t: None,
                         price_lot=fake_price_lot, dedup=lambda ims: [None] * len(ims), log=lambda *_: None)
    assert m["per_lot"][0]["vision_price"] is None and "vision_error" in m["per_lot"][0]


def test_eval_pricing_handles_failures():
    def boom(*a, **k):
        raise ValueError("no price table")

    m = eval_pricing.run([{"id": "x", "labels": None, "photo": "missing.jpg", "text": "", "expert_price": 1}],
                         Path("."), detect=lambda im: [], extract_listing=boom, price_lot=boom,
                         log=lambda *_: None)
    assert m["vision"]["within_10pct_rate"] == 0.0 and m["vision"]["n_priced"] == 0
