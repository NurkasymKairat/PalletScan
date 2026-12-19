"""stack_block model: weights detection, stack counting (app/stacks.py), mock, API, reprice."""
from __future__ import annotations

import json
import math
import random
import statistics

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import detector, main, pricing
from app.main import app
from app.stacks import CountSettings, StackNoteItem, assign_blocks, count_photo, height_ratio, stack_notes

from .conftest import encode, stack_photo
from .test_detector import FakeYOLO, NamedFakeYOLO, _use_fake_weights, fake_result

U = ("unknown", "unknown")
SB = {0: "stack", 1: "block"}
IMG = (1600, 1200)


@pytest.fixture
def client():
    return TestClient(app)


def edge_blocks(x1, y2, n, pallet_h, block_w=20.0, zigzag=6.0, gap=1.0):
    """n edge blocks going up from y2 (one per pallet); odd pallets inset (zigzag of a nested pair).
    zigzag=0 and gap=0: side view, blocks of a pair stacked exactly on top of each other, touching."""
    out = []
    for k in range(n):
        x = x1 + (zigzag if k % 2 else 0)
        out.append((x, y2 - (k + 1) * pallet_h, x + block_w, y2 - k * pallet_h - gap))
    return out


# --------------------------------------------------------------------------- #
# Assignment and counting rules
# --------------------------------------------------------------------------- #
def test_assign_blocks_by_centre_smallest_box_wins_and_unassigned():
    big = (0, 0, 500, 500)
    small = (100, 100, 200, 300)  # e.g. a nearer stack overlapping a farther one
    blocks = [(110, 110, 120, 120), (300, 300, 310, 310), (600, 10, 610, 20), (195, 290, 210, 310)]
    per, loose = assign_blocks([big, small], blocks)
    assert per == [[1, 3], [0]] and loose == [2]


def test_blocks_method_counts_blocks():
    st = (100, 100, 400, 1100)
    out = count_photo([st], edge_blocks(100, 1100, 20, 50), IMG)
    assert [(s.count, s.method, s.estimated) for s in out] == [(20, "blocks", False)]
    assert out[0].block_indices == list(range(20))


def test_side_view_touching_blocks_count_one_each():
    st = (100, 100, 400, 1100)
    blocks = edge_blocks(100, 1100, 25, 40, zigzag=0, gap=0)  # truck stack, short face: 25 high
    assert count_photo([st], blocks, IMG)[0].count == 25


def test_height_method_same_depth_uses_height_ratio():
    ref = (100, 100, 400, 1100)       # 20 pallets, counted by blocks
    half = (500, 600, 760, 1100)      # same floor line, half the height, other face (narrower)
    out = count_photo([ref, half], edge_blocks(100, 1100, 20, 50), IMG)
    assert [(s.count, s.method, s.estimated) for s in out] == [(20, "blocks", False), (10, "height", True)]


def test_height_method_farther_stack_uses_height_over_width():
    ref = (100, 100, 400, 1100)       # 20 pallets
    far = (900, 350, 1050, 850)       # half the size, bottom clearly higher: same shape -> 20
    out = count_photo([ref, far], edge_blocks(100, 1100, 20, 50), IMG)
    assert out[1].method == "height" and out[1].count == 20
    assert height_ratio(far, ref) == pytest.approx(1.0)


def test_height_median_of_several_references():
    a = (100, 100, 400, 1100)
    b = (420, 100, 720, 1100)
    c = (740, 600, 1040, 1100)
    blocks = edge_blocks(100, 1100, 20, 50) + edge_blocks(420, 1100, 18, 55)
    out = count_photo([a, b, c], blocks, IMG)
    assert [s.method for s in out] == ["blocks", "blocks", "height"]
    assert out[2].count == round(statistics.median([20 * 0.5, 18 * 0.5]))


def test_default_when_no_stack_has_reliable_blocks():
    st = [(100, 100, 400, 1100), (500, 100, 800, 1100)]
    out = count_photo(st, [], IMG, CountSettings(full_stack_size=25))
    assert [(s.count, s.method, s.estimated) for s in out] == [(25, "default", True)] * 2


def test_too_few_or_too_small_blocks_are_not_reliable_but_are_a_lower_bound():
    st = [(100, 100, 400, 1100)]
    one = count_photo(st, edge_blocks(100, 1100, 1, 50), IMG)
    assert one[0].method == "default" and one[0].count == 20
    tiny = edge_blocks(100, 1100, 22, 45, block_w=3, zigzag=1)  # 3 px wide on a 1600 px photo: < 0.006 * 1600
    out = count_photo(st, tiny, IMG)
    assert out[0].method == "default" and out[0].count == 22  # never fewer than the blocks seen
    assert count_photo(st, tiny, IMG, CountSettings(min_block_size=0.001))[0].method == "blocks"
    assert count_photo(st, edge_blocks(100, 1100, 3, 50), IMG, CountSettings(min_blocks=4))[0].method == "default"


def test_blocks_must_cover_the_stack_height():
    st = [(100, 100, 400, 1100)]
    half = edge_blocks(100, 1100, 10, 50)  # only the lower half of a tall stack was found
    out = count_photo(st, half, IMG)
    assert out[0].method == "default" and out[0].count == 20
    assert count_photo(st, half, IMG, CountSettings(min_block_coverage=0.4))[0].method == "blocks"


def test_only_one_edge_is_counted_when_both_edges_and_middle_are_detected():
    st = (100, 100, 400, 1100)
    left = edge_blocks(100, 1100, 20, 50)
    middle = edge_blocks(240, 1100, 20, 50, zigzag=0)
    right = edge_blocks(374, 1100, 19, 50, zigzag=-6)  # one block of the right edge missed
    out = count_photo([st], right + left + middle, IMG)
    assert out[0].count == 20 and out[0].method == "blocks"
    assert out[0].block_indices == list(range(19, 39))  # the left edge (input indices)


def test_unassigned_blocks_form_a_separate_group():
    st = (100, 100, 400, 1100)
    blocks = edge_blocks(100, 1100, 10, 50) + [(1300, 500, 1320, 540), (1300, 550, 1320, 590)]
    out = count_photo([st], blocks, IMG)
    assert len(out) == 2
    loose = out[1]
    assert loose.unassigned and loose.box is None and loose.count == 2 and loose.method == "blocks"
    assert loose.block_indices == [10, 11] and not loose.estimated


def test_notes_name_estimates_and_assumptions():
    items = [StackNoteItem(0, 1, 20, "blocks"), StackNoteItem(0, 2, 12, "height"), StackNoteItem(1, 3, 20, "default"),
             StackNoteItem(1, 4, 7, "manual"), StackNoteItem(1, 5, 3, "blocks", unassigned=True)]
    notes = stack_notes(items, multi_photo=True)
    text = " ".join(notes)
    assert "stack 2 in photo 1 (12)" in text and "ASSUMPTION, check it" in text and "stack 3 in photo 2 (20)" in text
    assert "Set by the user: stack 4 in photo 2 (7)" in text and "3 block(s) in photo 2 were found outside" in text
    assert "stack 1" not in text
    assert stack_notes([StackNoteItem(0, 1, 20, "blocks")], False) == []


# --------------------------------------------------------------------------- #
# Height estimation on synthetic perspective (pinhole camera, flat floor)
# --------------------------------------------------------------------------- #
def _scene(rnd, yaw_deg, pitch_deg=10.0, t=0.085):
    """A row of 2-4 stacks (face 1.2 x 1.0 m or turned 90 degrees) receding at `yaw_deg`.
    Returns (true counts, projected 2D boxes)."""
    yaw = math.radians(yaw_deg)
    dist, ch = rnd.uniform(3.5, 8), rnd.uniform(1.0, 1.7)
    pitch = math.radians(rnd.uniform(-pitch_deg, pitch_deg))
    f, n = 1000.0, rnd.randint(2, 4)
    counts = [rnd.choice([20, 20, 20, rnd.randint(8, 19)]) for _ in range(n)]
    gap, x = rnd.uniform(0.1, 0.5), rnd.uniform(-1.5, 0.5)
    boxes = []
    for c in counts:
        wd, dp = rnd.choice([(1.2, 1.0), (1.0, 1.2)])
        pts = []
        for dx in (0, wd):
            for dz in (0, dp):
                for y in (0, c * t):
                    X = math.cos(yaw) * (x + dx) - math.sin(yaw) * dz
                    Z = math.sin(yaw) * (x + dx) + math.cos(yaw) * dz + dist
                    Y = y - ch
                    Y2, Z2 = math.cos(pitch) * Y - math.sin(pitch) * Z, math.sin(pitch) * Y + math.cos(pitch) * Z
                    pts.append((f * X / Z2, -f * Y2 / Z2))
        x += wd + gap
        boxes.append((min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)))
    return counts, boxes


def perspective_errors(yaw_lo, yaw_hi, n=1500, seed=3):
    """Absolute count errors of the height method: the nearest (largest) stack is the reference."""
    rnd = random.Random(seed)
    errs = []
    for _ in range(n):
        counts, boxes = _scene(rnd, rnd.uniform(yaw_lo, yaw_hi) * rnd.choice([-1, 1]))
        ref = max(range(len(boxes)), key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
        for i, b in enumerate(boxes):
            if i != ref:
                errs.append(abs(max(1, round(counts[ref] * height_ratio(b, boxes[ref]))) - counts[i]))
    return errs


@pytest.mark.parametrize("yaw, max_mae, max_p90", [((0, 10), 1.0, 2), ((10, 30), 3.5, 6), ((30, 50), 4.0, 9),
                                                   ((50, 70), 4.5, 7)])
def test_height_estimate_on_synthetic_perspective(yaw, max_mae, max_p90):
    """Measured (seed 3, n=1500): MAE 0.76 / 2.94 / 3.99 / 3.94 pallets (p90 2 / 5 / 6 / 6) for a row
    turned 0-10 / 10-30 / 30-50 / 50-70 degrees away from the camera, mixed stack orientations, camera
    pitch +-10 degrees. Guards against regressions; the numbers are in docs/API.md."""
    errs = perspective_errors(*yaw)
    assert statistics.mean(errs) <= max_mae
    assert sorted(errs)[int(0.9 * len(errs))] <= max_p90


# --------------------------------------------------------------------------- #
# Weights: stack + block names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("names", [
    {0: "stack", 1: "block"}, {0: "block", 1: "stack"}, {0: "Stacks", 1: "Blocks"}, {0: "кубики", 1: "стопка"},
    {0: "штабель", 1: "Кубик"}, {0: "pallet-stack", 1: "edge_block"},
])
def test_stack_block_weights_any_order_and_aliases(monkeypatch, tmp_path, names):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), names))
    info = detector.detector_info()
    assert info["detector"] == "yolo" and info["model_mode"] == "stack_block"


@pytest.mark.parametrize("name", ["block", "Кубики", "blocks"])
def test_one_class_block_model_is_count_only_without_warning(monkeypatch, tmp_path, caplog, name):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), {0: name}))
    assert detector.detector_info()["model_mode"] == "count_only"
    assert "Single-class weights" not in caplog.text


@pytest.mark.parametrize("names", [{0: "stack", 1: "pallet"}, {0: "stack", 1: "stack"},
                                   {0: "stack", 1: "block", 2: "forklift"}])
def test_other_two_or_three_class_models_are_rejected(monkeypatch, tmp_path, names):
    _use_fake_weights(monkeypatch, tmp_path, lambda p: NamedFakeYOLO(fake_result([], [], []), names))
    assert detector.detector_info()["detector"] == "mock"


def test_parse_maps_by_name_orders_blocks_and_stacks():
    names = {0: "block", 1: "stack"}
    xyxy = [[700, 100, 900, 600], [100, 100, 400, 600],          # stacks (right one first)
            [100, 500, 120, 600], [100, 400, 120, 500], [700, 500, 720, 600], [1000, 10, 1010, 20],
            [100, 300, 120, 400]]
    r = fake_result(xyxy, [0.9, 0.8, 0.7, 0.7, 0.7, 0.7, 0.1], [1, 1, 0, 0, 0, 0, 0], names=names)
    raw = detector.parse_yolo_raw(r, 1200, 800, conf=0.35)
    assert [s[0].x1 for s in raw.stacks] == [100, 700]  # left to right
    assert [(d.box.x1, d.box.y1) for d in raw.detections] == [(100, 400), (100, 500), (700, 500), (1000, 10)]
    assert [d.id for d in raw.detections] == [1, 2, 3, 4] and all((d.type, d.grade) == U for d in raw.detections)
    assert detector.parse_yolo_result(r, 1200, 800, conf=0.35) == raw.detections


def test_predict_uses_sidecar_imgsz_env_override_and_max_det(monkeypatch, tmp_path):
    calls = []

    class Model(NamedFakeYOLO):
        def predict(self, image, conf, verbose, **kwargs):
            calls.append(kwargs)
            return [self.result]

    weights = tmp_path / "pallet.pt"
    (tmp_path / "pallet.json").write_text(json.dumps({"imgsz": 1280, "args": {"imgsz": 640}}))
    _use_fake_weights(monkeypatch, tmp_path, lambda p: Model(fake_result([], [], [], names=SB), SB))
    assert weights.exists()
    detector.detect_raw(Image.new("RGB", (64, 48)))
    assert calls[-1] == {"agnostic_nms": True, "imgsz": 1280, "max_det": 1000}
    monkeypatch.setenv("PALLET_IMGSZ", "960")
    detector.detect(Image.new("RGB", (64, 48)))
    assert calls[-1]["imgsz"] == 960


def test_old_sidecar_args_imgsz_and_no_sidecar(monkeypatch, tmp_path):
    calls = []

    class Model(NamedFakeYOLO):
        def predict(self, image, conf, verbose, **kwargs):
            calls.append(kwargs)
            return [self.result]

    (tmp_path / "pallet.json").write_text(json.dumps({"args": {"imgsz": 800}}))
    _use_fake_weights(monkeypatch, tmp_path, lambda p: Model(fake_result([], [], [], names={0: "pallet"}), {0: "pallet"}))
    detector.detect(Image.new("RGB", (64, 48)))
    assert calls[-1] == {"agnostic_nms": True, "imgsz": 800}
    (tmp_path / "pallet.json").unlink()
    detector.reset_detector()
    detector.detect(Image.new("RGB", (64, 48)))
    assert calls[-1] == {"agnostic_nms": True}


# --------------------------------------------------------------------------- #
# Mock
# --------------------------------------------------------------------------- #
def test_mock_stack_block_is_deterministic_and_exercises_all_methods(monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    assert detector.detector_info()["model_mode"] == "stack_block"
    methods = set()
    for seed in range(30):
        img = stack_photo(seed, (800, 600))
        a, b = detector.detect_raw(img), detector.detect_raw(img.copy())
        assert a == b and 2 <= len(a.stacks) <= 4
        for d in a.detections:
            assert (d.type, d.grade) == U and 0 <= d.box.x1 < d.box.x2 <= 800 and 0 <= d.box.y1 < d.box.y2 <= 600
        for s, _ in a.stacks:
            assert 0 <= s.x1 < s.x2 <= 800 and 0 <= s.y1 < s.y2 <= 600
        counted = count_photo([(s.x1, s.y1, s.x2, s.y2) for s, _ in a.stacks],
                              [(d.box.x1, d.box.y1, d.box.x2, d.box.y2) for d in a.detections], img.size)
        methods |= {c.method for c in counted}
        assert not any(c.unassigned for c in counted)
    assert methods == {"blocks", "height", "default"}


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def _analyze(client, n=3, listing=None):
    files = [("photos", (f"p{i}.jpg", encode(stack_photo(i)), "image/jpeg")) for i in range(n)]
    r = client.post("/api/analyze", files=files, data={"listing_text": listing} if listing else None)
    assert r.status_code == 200, r.text
    return r.json()


def test_analyze_stack_block_mock(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    assert client.get("/api/health").json()["model_mode"] == "stack_block"
    body = _analyze(client, 4)
    assert body["meta"]["model_mode"] == "stack_block"
    det_ids = [d["id"] for p in body["photos"] for d in p["detections"]]
    stack_ids = [s["id"] for p in body["photos"] for s in p["stacks"]]
    assert det_ids == list(range(1, len(det_ids) + 1)) and stack_ids == list(range(1, len(stack_ids) + 1))
    for p in body["photos"]:
        assert p["count"] == sum(s["count"] for s in p["stacks"])
        own = {d["id"] for d in p["detections"]}
        assert {b for s in p["stacks"] for b in s["block_ids"]} == own
        for s in p["stacks"]:
            assert set(s) == {"id", "box", "confidence", "count", "method", "estimated", "block_ids"}
            assert s["estimated"] == (s["method"] in ("height", "default"))
            assert s["method"] != "blocks" or s["count"] == len(s["block_ids"])
        assert all((d["type"], d["grade"]) == U for d in p["detections"])
    total = sum(p["count"] for p in body["photos"] if p["included"])
    unit = pricing.load_price_table()["unsorted_price"]
    assert body["summary"] == {"total": total, "by_class": [
        {"type": "unknown", "grade": "unknown", "count": total, "unit_price": unit, "subtotal": total * unit}]}
    assert body["pricing"]["suggested_price"] == total * unit
    assert any("only counts pallets" in n for n in body["pricing"]["notes"])
    if any(s["method"] == "height" for p in body["photos"] for s in p["stacks"]):
        assert any(n.startswith("Estimated from the stack's height") for n in body["pricing"]["notes"])


def test_other_modes_have_no_stacks_key(client):
    body = _analyze(client, 1)
    assert "stacks" not in body["photos"][0]


def _reprice_body(body, stacks_override=None, included=None):
    photos = []
    for p in body["photos"]:
        q = {"index": p["index"], "included": p["included"] if included is None else included[p["index"]],
             "detections": p["detections"], "stacks": p["stacks"]}
        if stacks_override and p["index"] in stacks_override:
            q["stacks"] = stacks_override[p["index"]]
        photos.append(q)
    return {"photos": photos, "listing": body["listing"]}


def test_reprice_unchanged_reproduces_analyze(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    body = _analyze(client, 3, listing="Продам поддоны б/у 150 шт, 300000 тг, Алматы")
    r = client.post("/api/reprice", json=_reprice_body(body))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["summary"] == body["summary"] and out["pricing"] == body["pricing"]
    assert out["photos"] == [{"index": p["index"], "count": p["count"]} for p in body["photos"]]


def test_reprice_manual_correction(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    body = _analyze(client, 2)
    p0 = body["photos"][0]
    stacks = [dict(s) for s in p0["stacks"]]
    stacks[0].update(count=stacks[0]["count"] + 5, method="manual", price=1, estimated=False)
    out = client.post("/api/reprice", json=_reprice_body(body, {0: stacks})).json()
    assert out["photos"][0]["count"] == p0["count"] + 5
    assert out["summary"]["total"] == body["summary"]["total"] + 5
    unit = pricing.load_price_table()["unsorted_price"]
    assert out["pricing"]["suggested_price"] == out["summary"]["total"] * unit
    assert any(f"Set by the user: stack {stacks[0]['id']} in photo 1 ({stacks[0]['count']})" in n
               for n in out["pricing"]["notes"])
    # turning photo 2 off leaves only photo 1
    off = client.post("/api/reprice", json=_reprice_body(body, {0: stacks}, {0: True, 1: False})).json()
    assert off["summary"]["total"] == p0["count"] + 5
    assert off["photos"][1]["count"] == body["photos"][1]["count"]


def test_reprice_photos_without_stacks_count_detections(client):
    d = {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}, "type": "unknown", "grade": "unknown",
         "confidence": 0.5}
    req = {"photos": [{"index": 0, "included": True, "detections": [d, {**d, "id": 2}]},
                      {"index": 1, "included": True, "detections": [{**d, "id": 3}], "stacks": []},
                      {"index": 2, "included": True, "detections": [],
                       "stacks": [{"id": 9, "count": 20, "method": "default"},
                                  {"id": 10, "count": 4, "method": "blocks", "unassigned": True, "box": None}]}]}
    out = client.post("/api/reprice", json=req).json()
    assert out["photos"] == [{"index": 0, "count": 2}, {"index": 1, "count": 1}, {"index": 2, "count": 24}]
    assert out["summary"]["total"] == 27
    notes = " ".join(out["pricing"]["notes"])
    assert "ASSUMPTION" in notes and "stack 9 in photo 3 (20)" in notes and "4 block(s) in photo 3" in notes


@pytest.mark.parametrize("stack, fragment", [
    ({"id": 1, "count": 501, "method": "manual"}, "count"),
    ({"id": 1, "count": -1, "method": "manual"}, "count"),
    ({"id": 1, "count": 5, "method": "guess"}, "method"),
    ({"id": 1, "count": "5", "method": "manual"}, "count"),
    ({"id": 1, "count": 5.5, "method": "manual"}, "count"),
    ({"count": 5, "method": "manual"}, "id"),
])
def test_reprice_rejects_bad_stacks(client, stack, fragment):
    r = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True, "detections": [],
                                                      "stacks": [stack]}]})
    assert r.status_code == 422 and fragment in r.json()["detail"]


def test_reprice_stack_limits(client):
    many = [{"id": i, "count": 1, "method": "blocks"} for i in range(61)]
    r = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True, "detections": [], "stacks": many}]})
    assert r.status_code == 422
    ok = client.post("/api/reprice", json={"photos": [{"index": 0, "included": True, "detections": [],
                                                       "stacks": many[:60]}]})
    assert ok.status_code == 200 and ok.json()["summary"]["total"] == 60
    dup = {"photos": [{"index": 0, "included": True, "detections": [], "stacks": [{"id": 1, "count": 1, "method": "blocks"}]},
                      {"index": 1, "included": True, "detections": [], "stacks": [{"id": 1, "count": 1, "method": "blocks"}]}]}
    r = client.post("/api/reprice", json=dup)
    assert r.status_code == 422 and "unique" in r.json()["detail"]


def test_full_stack_size_setting(tmp_path, monkeypatch, client):
    src = pricing.load_price_table()
    assert src["settings"]["full_stack_size"] == 20
    p = tmp_path / "prices.yaml"
    raw = (main.config.prices_path()).read_text().replace("full_stack_size: 20", "full_stack_size: 25")
    p.write_text(raw)
    monkeypatch.setenv("PALLET_PRICES_PATH", str(p))
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    body = None
    for seed in range(40):  # find a mock photo without any blocks -> default method
        r = client.post("/api/analyze", files={"photos": ("a.jpg", encode(stack_photo(seed)), "image/jpeg")})
        st = r.json()["photos"][0]["stacks"]
        if all(s["method"] == "default" for s in st):
            body = r.json()
            break
    assert body is not None
    assert {s["count"] for s in body["photos"][0]["stacks"]} == {25}
    assert any("ASSUMPTION, check it" in n for n in body["pricing"]["notes"])
    bad = tmp_path / "bad.yaml"
    bad.write_text(raw.replace("full_stack_size: 25", "full_stack_size: 0"))
    with pytest.raises(pricing.PriceTableError, match="full_stack_size"):
        pricing.load_price_table(str(bad))


def test_startup_refuses_stack_block_without_unsorted_price(tmp_path, monkeypatch):
    p = tmp_path / "prices.yaml"
    p.write_text("prices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
                 "settings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(p))
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    with pytest.raises(RuntimeError, match="unsorted_price"):
        with TestClient(app):
            pass


def test_yolo_stack_block_with_unassigned_blocks(client, monkeypatch):
    names = {0: "кубик", 1: "стопка"}
    xyxy = [[100, 100, 400, 700]] + [[100, 700 - 30 * (k + 1), 125, 700 - 30 * k - 1] for k in range(20)] \
        + [[900, 300, 925, 330], [900, 340, 925, 370]]
    r = fake_result(xyxy, [0.9] * len(xyxy), [1] + [0] * 22, names=names)
    detector.set_model(NamedFakeYOLO(r, names), version="pallet.pt:sb")
    body = client.post("/api/analyze", files={"photos": ("a.jpg", encode(Image.new("RGB", (1000, 800))), "image/jpeg")}).json()
    st = body["photos"][0]["stacks"]
    assert [(s["count"], s["method"]) for s in st] == [(20, "blocks"), (2, "blocks")]
    assert st[1] == {"id": 2, "box": None, "confidence": None, "count": 2, "method": "blocks", "estimated": False,
                     "block_ids": [21, 22], "unassigned": True}
    assert body["photos"][0]["count"] == 22 and body["summary"]["total"] == 22
    assert any("outside every detected stack" in n for n in body["pricing"]["notes"])
    assert isinstance(FakeYOLO, type)


# --------------------------------------------------------------------------- #
# Real Ultralytics NMS (skipped without the `ml` extra): class-agnostic NMS must keep every small
# block inside a big stack box, and blocks of a side-view pair that touch or overlap a little.
# --------------------------------------------------------------------------- #
def _nms(boxes, classes, scores):
    torch = pytest.importorskip("torch")
    nms = pytest.importorskip("ultralytics.utils.nms")
    n = len(boxes)
    pred = torch.zeros((1, 4 + 2, n))
    for i, ((x1, y1, x2, y2), c, s) in enumerate(zip(boxes, classes, scores)):
        pred[0, :4, i] = torch.tensor([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        pred[0, 4 + c, i] = s
    out = nms.non_max_suppression(pred, conf_thres=0.25, agnostic=True, max_det=1000)[0]
    return out.shape[0]


@pytest.mark.parametrize("blocks, kept", [
    (edge_blocks(100, 1100, 20, 50), 21),                       # long face, zigzag, 1 px apart
    (edge_blocks(100, 1100, 25, 40, zigzag=0, gap=0), 26),      # short face: blocks touching
    (edge_blocks(100, 1100, 25, 40, zigzag=0, gap=-6), 26),     # short face: 6 px overlap (IoU ~0.08)
])
def test_real_ultralytics_agnostic_nms_keeps_blocks_in_stack(blocks, kept):
    stack = (90, 80, 420, 1110)
    assert _nms([stack] + blocks, [0] + [1] * len(blocks), [0.9] + [0.8] * len(blocks)) == kept


def test_real_ultralytics_nms_still_removes_duplicate_block():
    b = (100, 100, 120, 140)
    dup = (101, 101, 121, 141)
    assert _nms([b, dup], [1, 1], [0.9, 0.8]) == 1
