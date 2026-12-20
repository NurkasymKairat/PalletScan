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


def layout(bottom=1, pairs=9, top=1):
    """Pallets per layer of a nested-pair stack, bottom up: 20 = 1 + 9 pairs + 1 (11 layers),
    25 = 12 pairs + 1 (13 layers)."""
    return [1] * bottom + [2] * pairs + [1] * top


def face_edge(x1, y2, layers, step, block_w=30.0, block_h=None, dx=None):
    """Blocks of one vertical edge seen from the short face / a corner, layer by layer going up
    from y2: a pair layer shows its two blocks side by side at the same height (centres `dx`
    apart, default 1.2 block widths), a single pallet one block. Blocks are centred in their
    layer and `block_h` defaults to 0.45 x the layer step (real step: ~1.7-2.4 block heights)."""
    block_h = step * 0.45 if block_h is None else block_h
    dx = 1.2 * block_w if dx is None else dx
    out = []
    for k, seen in enumerate(layers):
        cy = y2 - (k + 0.5) * step
        for m in range(seen):
            x = x1 + m * dx
            out.append((x, cy - block_h / 2, x + block_w, cy + block_h / 2))
    return out


def long_edge(x1, y2, n_layers, step, **kw):
    """The same edge seen from the long face: one block per layer (the partner is hidden)."""
    return face_edge(x1, y2, [1] * n_layers, step, **kw)


STACK = (100, 100, 400, 1100)           # 1000 px high
S20 = 1000 / 11                          # layer step of a stack of 20 (11 layers) in STACK
S25 = 1000 / 13                          # layer step of a stack of 25 (13 layers) in STACK


def face20(x1=100, y2=1100, step=S20, **kw):
    return face_edge(x1, y2, layout(1, 9, 1), step, **kw)


# --------------------------------------------------------------------------- #
# Assignment and counting rules
# --------------------------------------------------------------------------- #
def test_assign_blocks_by_centre_smallest_box_wins_and_unassigned():
    big = (0, 0, 500, 500)
    small = (100, 100, 200, 300)  # e.g. a nearer stack overlapping a farther one
    blocks = [(110, 110, 120, 120), (300, 300, 310, 310), (600, 10, 610, 20), (195, 290, 210, 310)]
    per, loose = assign_blocks([big, small], blocks)
    assert per == [[1, 3], [0]] and loose == [2]


def test_face_edge_20_is_single_nine_pairs_single():
    blocks = face20()
    assert len(blocks) == 20
    out = count_photo([STACK], blocks, IMG)
    assert [(s.count, s.method, s.estimated, s.layers) for s in out] == [(20, "blocks", False, 11)]
    assert out[0].block_indices == list(range(20))


def test_face_edge_25_is_twelve_pairs_and_one_on_top():
    blocks = face_edge(100, 1100, layout(0, 12, 1), S25)
    out = count_photo([STACK], blocks, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(25, "blocks", 13)]
    # single at the bottom instead, and pair blocks touching (centres 1 width apart)
    blocks = face_edge(100, 1100, layout(1, 12, 0), S25, dx=30)
    assert [(s.count, s.method) for s in count_photo([STACK], blocks, IMG)] == [(25, "blocks")]


def test_long_side_one_block_per_layer_is_counted_as_pairs():
    blocks = long_edge(100, 1100, 13, S25)
    out = count_photo([STACK], blocks, IMG)
    assert [(s.count, s.method, s.estimated, s.layers) for s in out] == [(25, "pairs", False, 13)]
    assert out[0].block_indices == list(range(13))
    # a stack of 20 (11 layers) from the long side reads 21: one off, as the note says
    assert count_photo([STACK], long_edge(100, 1100, 11, S20), IMG)[0].count == 21


def test_one_missed_block_inside_the_edge_does_not_lose_a_layer():
    long = long_edge(100, 1100, 13, S25)
    del long[6]                                   # the block of a middle layer was not detected
    out = count_photo([STACK], long, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(25, "pairs", 13)]
    face = face20()
    del face[9:11]                                # both blocks of a middle pair layer missed
    out = count_photo([STACK], face, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(20, "blocks", 11)]


def test_partner_missing_on_some_inner_layers_still_counts_two():
    blocks = face20()
    # the pair layers at blocks 1-2, 7-8 and 13-14 lose their right-hand partner
    for j in (14, 8, 2):
        del blocks[j]
    out = count_photo([STACK], blocks, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(20, "blocks", 11)]
    assert len(out[0].block_indices) == 17


def test_false_positive_blocks_in_an_edge_do_not_inflate_the_count():
    blocks = face20()
    # a third box next to two pair layers (e.g. a board end taken for a block): 22 boxes, still 20
    extra = [(172, b[1], 202, b[3]) for b in (blocks[1], blocks[11])]
    out = count_photo([STACK], blocks + extra, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(20, "blocks", 11)]
    assert len(out[0].block_indices) == 22


def test_height_method_same_depth_uses_height_ratio():
    half = (500, 600, 760, 1100)      # same floor line, half the height, other face (narrower)
    out = count_photo([STACK, half], face20(), IMG)
    assert [(s.count, s.method, s.estimated) for s in out] == [(20, "blocks", False), (10, "height", True)]
    assert out[1].layers is None


def test_height_method_farther_stack_uses_height_over_width():
    far = (900, 350, 1050, 850)       # half the size, bottom clearly higher: same shape -> 20
    out = count_photo([STACK, far], face20(), IMG)
    assert out[1].method == "height" and out[1].count == 20
    assert height_ratio(far, STACK) == pytest.approx(1.0)


def test_height_median_of_several_references():
    a = STACK
    b = (420, 100, 720, 1100)
    c = (740, 600, 1040, 1100)
    blocks = face20() + face_edge(420, 1100, layout(0, 9, 0), 1000 / 9)   # 20 and 18 (9 pairs)
    out = count_photo([a, b, c], blocks, IMG)
    assert [(s.count, s.method) for s in out] == [(20, "blocks"), (18, "blocks"), (10, "height")]
    assert out[2].count == round(statistics.median([20 * 0.5, 18 * 0.5]))


def test_height_from_a_long_side_reference():
    half = (500, 600, 760, 1100)
    out = count_photo([STACK, half], long_edge(100, 1100, 13, S25), IMG)
    assert [(s.count, s.method) for s in out] == [(25, "pairs"), (12, "height")]  # round(12.5) -> 12


def test_default_when_no_stack_has_reliable_blocks():
    st = [(100, 100, 400, 1100), (500, 100, 800, 1100)]
    # no block at all: nothing shows pallets are there, so the boxes are not counted
    out = count_photo(st, [], IMG, CountSettings(full_stack_size=25))
    assert [(s.count, s.method, s.estimated) for s in out] == [(0, "default", True)] * 2
    # a block or two, too few to count by: assumed to be full stacks
    out = count_photo(st, face20()[:1] + [(510, 1000, 570, 1060)], IMG, CountSettings(full_stack_size=25))
    assert [(s.count, s.method, s.estimated) for s in out] == [(0, "default", True)] * 2   # one block each


def test_too_few_or_too_small_blocks_are_not_reliable_but_are_a_lower_bound():
    st = [STACK]
    one = count_photo(st, face20()[:1], IMG)
    assert one[0].method == "default" and one[0].count == 0      # one block is no evidence of a stack
    # 3 px wide blocks on a 1600 px photo (< 0.006 * 1600): a 25 stack seen face on, 25 blocks
    tiny = face_edge(100, 1100, layout(0, 12, 1), S25, block_w=3)
    out = count_photo(st, tiny, IMG)
    assert out[0].method == "default" and out[0].count == 25  # an estimate is never below the blocks seen
    loose = count_photo(st, tiny, IMG, CountSettings(min_block_size=0.001))
    assert [(s.count, s.method) for s in loose] == [(25, "blocks")]
    three = long_edge(100, 1100, 3, 1000 / 3)
    assert [(s.count, s.method) for s in count_photo(st, three, IMG)] == [(5, "pairs")]
    assert count_photo(st, three, IMG, CountSettings(min_blocks=4))[0].method == "default"


def test_blocks_must_cover_the_stack_height():
    st = [STACK]
    lower = face_edge(100, 1100, layout(1, 4, 0), S20)  # only the lower 5 of 11 layers were found
    out = count_photo(st, lower, IMG)
    assert out[0].method == "default" and out[0].count == 20
    out = count_photo(st, lower, IMG, CountSettings(min_block_coverage=0.4))
    # 9 blocks seen + one single pallet for the layer missed right above them
    assert [(s.count, s.method) for s in out] == [(10, "blocks")]


def test_only_one_edge_is_counted_when_both_edges_and_middle_are_detected():
    left = face20(100)                       # x 100-166
    middle = face20(220)                     # middle blocks of the face, x 220-286
    right = face20(334)                      # x 334-400
    del right[7]                             # one block of the right edge missed
    out = count_photo([STACK], right + left + middle, IMG)
    assert [(s.count, s.method, s.layers) for s in out] == [(20, "blocks", 11)]
    assert out[0].block_indices == list(range(19, 39))  # the left edge (input indices)


def test_stray_unassigned_blocks_are_ignored():
    blocks = face20() + [(1300, 500, 1330, 540), (1300, 600, 1330, 640), (1450, 200, 1480, 240)]
    out = count_photo([STACK], blocks, IMG)
    assert [(s.count, s.method, s.unassigned) for s in out] == [(20, "blocks", False)]


def test_unassigned_column_of_four_or_more_is_reported():
    column = long_edge(1300, 1100, 5, 100)      # a stack the detector missed: 5 blocks in a column
    blocks = face20() + column + [(1500, 100, 1530, 140)]  # + one stray block
    out = count_photo([STACK], blocks, IMG)
    assert len(out) == 2
    loose = out[1]
    assert loose.unassigned and loose.box is None and loose.count == 5 and loose.method == "blocks"
    assert loose.block_indices == list(range(20, 25)) and not loose.estimated
    three = count_photo([STACK], face20() + column[:3], IMG)
    assert len(three) == 1                      # 3 in a column: not reported


def test_blocks_just_outside_the_box_are_adopted():
    blocks = face20()
    short_bottom = (100, 100, 400, 1100 - S20)  # box drawn one layer too short at the bottom
    out = count_photo([short_bottom], blocks, IMG)
    assert [(s.count, s.method, s.unassigned) for s in out] == [(20, "blocks", False)]
    assert out[0].block_indices == list(range(20))
    # the returned frame is grown over the adopted bottom layer, so it covers the base pallet
    assert out[0].box[:3] == short_bottom[:3] and out[0].box[3] > short_bottom[3]
    assert out[0].box[3] == max(b[3] for b in blocks)
    short_top = (100, 100 + S20, 400, 1100)     # ... or at the top
    assert [(s.count, s.method) for s in count_photo([short_top], blocks, IMG)] == [(20, "blocks")]
    two_short = (100, 100, 400, 1100 - 2 * S20)  # two layers short: the nearer layer is adopted,
    out = count_photo([two_short], blocks, IMG)   # the bottom single is too far below and ignored
    assert out[0].block_indices == list(range(1, 20)) and len(out) == 1


def test_notes_name_estimates_and_assumptions():
    items = [StackNoteItem(0, 1, 20, "blocks"), StackNoteItem(0, 2, 12, "height"), StackNoteItem(1, 3, 20, "default"),
             StackNoteItem(1, 4, 7, "manual"), StackNoteItem(1, 5, 4, "blocks", unassigned=True),
             StackNoteItem(1, 6, 25, "pairs")]
    notes = stack_notes(items, multi_photo=True)
    text = " ".join(notes)
    assert "stack 2 in photo 1 (12)" in text and "ASSUMPTION, check it" in text and "stack 3 in photo 2 (20)" in text
    assert "Counted from the long side" in text and "stack 6 in photo 2 (25)" in text
    assert "Set by the user: stack 4 in photo 2 (7)" in text and "4 block(s) in photo 2 were found outside" in text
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
            confs.append(conf)
            return [self.result]

    confs = []
    weights = tmp_path / "pallet.pt"
    (tmp_path / "pallet.json").write_text(json.dumps({"imgsz": 1280, "args": {"imgsz": 640}}))
    _use_fake_weights(monkeypatch, tmp_path, lambda p: Model(fake_result([], [], [], names=SB), SB))
    assert weights.exists()
    detector.detect_raw(Image.new("RGB", (64, 48)))
    assert calls[-1] == {"agnostic_nms": True, "imgsz": 1280, "max_det": 1000}
    monkeypatch.setenv("PALLET_IMGSZ", "960")
    detector.detect(Image.new("RGB", (64, 48)))
    assert calls[-1]["imgsz"] == 960
    monkeypatch.setenv("PALLET_BLOCK_CONF", "0.4")   # stack + block models have their own threshold
    detector.detect(Image.new("RGB", (64, 48)))
    assert confs == [0.25, 0.25, 0.4]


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
    assert methods == {"blocks", "pairs", "height", "default"}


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
            counted = s["method"] in ("blocks", "pairs")
            assert set(s) == {"id", "box", "confidence", "count", "method", "estimated", "block_ids"} | (
                {"layers"} if counted else set())
            assert s["estimated"] == (s["method"] in ("height", "default"))
            if s["method"] == "pairs":
                assert s["count"] == 2 * s["layers"] - 1 == 2 * len(s["block_ids"]) - 1
            if s["method"] == "blocks":
                assert 2 * s["layers"] - 2 <= s["count"] <= 2 * s["layers"]
                assert s["layers"] < len(s["block_ids"]) <= s["count"]
        assert all((d["type"], d["grade"]) == U for d in p["detections"])
    total = sum(p["count"] for p in body["photos"] if p["included"])
    unit = pricing.load_price_table()["unsorted_price"]
    assert body["summary"] == {"total": total, "by_class": [
        {"type": "unknown", "grade": "unknown", "count": total, "unit_price": unit, "subtotal": total * unit}]}
    assert body["pricing"]["suggested_price"] == total * unit
    assert any("only counts pallets" in n for n in body["pricing"]["notes"])
    if any(s["method"] == "height" for p in body["photos"] for s in p["stacks"]):
        assert any(n.startswith("Estimated from the stack's height") for n in body["pricing"]["notes"])
    if any(s["method"] == "pairs" for p in body["photos"] for s in p["stacks"]):
        assert any(n.startswith("Counted from the long side") for n in body["pricing"]["notes"])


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
                                  {"id": 10, "count": 4, "method": "blocks", "unassigned": True, "box": None},
                                  {"id": 11, "count": 25, "method": "pairs", "layers": 13}]}]}
    out = client.post("/api/reprice", json=req).json()
    assert out["photos"] == [{"index": 0, "count": 2}, {"index": 1, "count": 0}, {"index": 2, "count": 49}]   # empty stacks: 0
    assert out["summary"]["total"] == 51
    notes = " ".join(out["pricing"]["notes"])
    assert "ASSUMPTION" in notes and "stack 9 in photo 3 (20)" in notes and "4 block(s) in photo 3" in notes
    assert "Counted from the long side" in notes and "stack 11 in photo 3 (25)" in notes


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
    assert main.count_settings(pricing.load_price_table()).full_stack_size == 25
    assert {s["count"] for s in body["photos"][0]["stacks"]} == {0}      # boxes without blocks
    assert body["summary"]["total"] == 0
    assert any("Not counted, check it" in n for n in body["pricing"]["notes"])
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
    edge = face_edge(100, 700, layout(1, 9, 1), 600 / 11, block_w=25)    # 20 = 1 + 9 pairs + 1
    column = long_edge(900, 700, 5, 80, block_w=25)                       # a stack without a box
    stray = [(600, 100, 625, 125)]                                        # ignored
    xyxy = [[100, 100, 400, 700]] + [list(b) for b in edge + column + stray]
    r = fake_result(xyxy, [0.9] * len(xyxy), [1] + [0] * (len(xyxy) - 1), names=names)
    detector.set_model(NamedFakeYOLO(r, names), version="pallet.pt:sb")
    body = client.post("/api/analyze", files={"photos": ("a.jpg", encode(Image.new("RGB", (1000, 800))), "image/jpeg")}).json()
    st = body["photos"][0]["stacks"]
    assert [(s["count"], s["method"]) for s in st] == [(20, "blocks"), (5, "blocks")]
    assert st[0]["layers"] == 11 and st[0]["block_ids"] == list(range(1, 21))
    stray_id = next(d["id"] for d in body["photos"][0]["detections"] if d["box"]["x1"] == 600)
    assert stray_id not in st[1]["block_ids"]
    assert st[1] == {"id": 2, "box": None, "confidence": None, "count": 5, "method": "blocks", "estimated": False,
                     "block_ids": st[1]["block_ids"], "unassigned": True}
    assert len(st[1]["block_ids"]) == 5
    assert body["photos"][0]["count"] == 25 and body["summary"]["total"] == 25
    assert any("5 block(s) were found outside every detected stack" in n for n in body["pricing"]["notes"])
    assert isinstance(FakeYOLO, type)


# --------------------------------------------------------------------------- #
# Real Ultralytics NMS (skipped without the `ml` extra): class-agnostic NMS must keep every small
# block inside a big stack box, and the two blocks of a pair that touch or overlap a little.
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
    (long_edge(100, 1100, 13, S25), 14),                                  # long face: one per layer
    (face_edge(100, 1100, layout(1, 9, 1), S20), 21),                     # short face: pairs side by side
    (face_edge(100, 1100, layout(0, 12, 1), S25, dx=30), 26),             # pair blocks touching
    (face_edge(100, 1100, layout(0, 12, 1), S25, dx=26), 26),             # 4 px overlap (IoU ~0.07)
])
def test_real_ultralytics_agnostic_nms_keeps_blocks_in_stack(blocks, kept):
    stack = (90, 80, 420, 1110)
    assert _nms([stack] + blocks, [0] + [1] * len(blocks), [0.9] + [0.8] * len(blocks)) == kept


def test_real_ultralytics_nms_still_removes_duplicate_block():
    b = (100, 100, 120, 140)
    dup = (101, 101, 121, 141)
    assert _nms([b, dup], [1, 1], [0.9, 0.8]) == 1


def test_height_estimate_is_capped_for_a_narrow_far_box():
    # A thin false "stack" box far from the counted one must not explode through height/width.
    thin = (900, 100, 940, 700)
    out = count_photo([STACK, thin], face20(), IMG)
    assert height_ratio(thin, STACK) > 4
    assert (out[1].method, out[1].count) == ("height", 30)


def test_huge_photo_is_shrunk_for_the_model_and_boxes_scaled_back(monkeypatch, tmp_path):
    seen = []

    class Model(NamedFakeYOLO):
        def predict(self, image, conf, verbose, **kwargs):
            seen.append(image.size)
            return [self.result]

    # the model answers in the coordinates of the shrunk picture (4096 x 2048)
    result = fake_result([[0, 0, 4096, 2048], [1000, 500, 1100, 560]], [0.9, 0.8], [0, 1], names=SB)
    _use_fake_weights(monkeypatch, tmp_path, lambda p: Model(result, SB))
    raw = detector.detect_raw(Image.new("RGB", (8192, 4096)))
    assert seen == [(4096, 2048)]
    box = raw.stacks[0][0]
    assert (box.x1, box.y1, box.x2, box.y2) == (0, 0, 8192, 4096)
    block = raw.detections[0].box
    assert (block.x1, block.y1, block.x2, block.y2) == (2000, 1000, 2200, 1120)
    detector.detect_raw(Image.new("RGB", (4096, 3000)))   # at the limit: passed as is
    assert seen[-1] == (4096, 3000)


def test_top_of_a_hidden_stack_is_counted_like_the_level_stack_next_to_it():
    from app import stacks
    # left: a back stack counted by blocks; right: a lower front stack with the top four
    # layers of a hidden stack visible above it, level with the left stack's top
    left = (100, 100, 400, 1000)
    front = (450, 500, 900, 1000)
    blocks = []
    for k in range(11):                                   # left: 11 layers of pairs
        y = 120 + k * 80
        blocks += [(300, y, 340, y + 40), (350, y, 390, y + 40)]
    for k in range(6):                                    # front: 6 layers of pairs
        y = 520 + k * 80
        blocks += [(460, y, 500, y + 40), (510, y, 550, y + 40)]
    hidden = [(600, 120 + k * 80, 640, 160 + k * 80) for k in range(4)]
    res = stacks.count_photo([left, front], blocks + hidden, (1200, 1100))
    assert [(r.count, r.method) for r in res[:2]] == [(22, "blocks"), (12, "blocks")]
    assert (res[2].count, res[2].method, res[2].unassigned, res[2].estimated) == (22, "height", True, True)
    assert len(res) == 3
    # the same column with no level stack next to it stays "blocks seen"
    res = stacks.count_photo([front], blocks[22:] + hidden, (1200, 1100))
    assert (res[-1].count, res[-1].method, res[-1].unassigned) == (4, "blocks", True)
    note = stacks.stack_notes([stacks.StackNoteItem(0, 3, 22, "height", True)], False)
    assert "hidden behind another one" in note[0] and "22" in note[0]


def test_missed_bottom_and_top_layers_are_added_as_single_pallets():
    from app import stacks

    def column(n, y0=200, step=80):          # n layers of pairs
        out = []
        for k in range(n):
            y = y0 + k * step
            out += [(300, y, 340, y + 40), (350, y, 390, y + 40)]
        return out

    blocks = column(9)                        # lowest centre at 860
    tight = (100, 180, 600, 900)
    assert stacks.count_photo([tight], blocks, (1200, 1600))[0].count == 18
    low = (100, 180, 600, 1000)               # box goes on 1.75 steps below: +1 single base
    res = stacks.count_photo([low], blocks, (1200, 1600))[0]
    assert (res.count, res.layers) == (19, 10)
    high = (100, 60, 600, 1000)               # and 1.75 steps above: +1 single on top
    res = stacks.count_photo([high], blocks, (1200, 1600))[0]
    assert (res.count, res.layers) == (20, 11)
    cut = (100, 180, 600, 1000)               # the photo ends at the box: bottom unknown, not added
    assert stacks.count_photo([cut], blocks, (1200, 1000))[0].count == 18


def test_lone_blocks_without_a_stack_are_not_pallets():
    """A photo with no pallets where the model reports a stray block must count 0, not 1."""
    from app import lot
    from app.schemas import Box, Detection

    stray = Detection(id=1, box=Box(x1=10, y1=10, x2=40, y2=30), type="unknown", grade="unknown",
                      confidence=0.4)
    photo = lot.LotPhoto(index=0, detections=[stray], stacks=[])
    assert photo.count == 0
    assert lot.included_count([photo]) == 0
    assert sum(lot.included_items([photo]).values()) == 0
    # The classic per-pallet detector (no stacks at all) still counts its detections.
    assert lot.LotPhoto(index=0, detections=[stray]).count == 1


def _pair_column(n_pairs, x=100.0, top=200.0, step=100.0, size=60.0):
    """Blocks of n nested pairs, two per layer side by side, top layer first."""
    out = []
    for k in range(n_pairs):
        y = top + k * step
        out += [(x, y, x + size, y + size), (x + size + 10, y, x + 2 * size + 10, y + size)]
    return out


def test_top_pallet_lying_askew_above_the_box_is_counted():
    """The stack box stops below a crooked top pallet: its block, one layer step up and more
    than ADOPT_HEIGHTS block heights from the box, still joins the stack (19 -> 20)."""
    from app import stacks

    blocks = _pair_column(9) + [(110.0, 1100.0, 170.0, 1160.0)]          # 9 pairs + bottom single
    box = (90.0, 190.0, 900.0, 1170.0)
    assert stacks.count_photo([box], blocks, (1000, 1300))[0].count == 19
    top = (105.0, 80.0, 165.0, 140.0)                                     # 1.2 steps above the pair
    counted = stacks.count_photo([box], blocks + [top], (1000, 1300))
    assert [c.count for c in counted] == [20]
    assert len(counted[0].block_indices) == 20


def test_next_layer_rule_takes_one_layer_and_leaves_hidden_stacks_alone():
    from app import stacks

    blocks = _pair_column(9) + [(110.0, 1100.0, 170.0, 1160.0)]
    box = (90.0, 190.0, 900.0, 1170.0)
    # A block two steps up is not the next layer.
    far = (105.0, 0.0, 165.0, 60.0)
    assert stacks.count_photo([box], blocks + [far], (1000, 1300))[0].count == 19
    # Four blocks in a column above belong to a stack standing behind, not to this one.
    column = [(105.0, 80.0 - k * 100.0, 165.0, 140.0 - k * 100.0) for k in range(4)]
    shifted = [(b[0], b[1] + 400, b[2], b[3] + 400) for b in blocks + column]
    counted = stacks.count_photo([(90.0, 590.0, 900.0, 1570.0)], shifted, (1000, 1700))
    assert counted[0].count == 19 and len(counted[0].block_indices) == 19


def test_stack_box_without_blocks_is_not_a_full_stack():
    """A lone stack box with no block inside (a false box on an unrelated photo) counts 0 and
    gets a note; with a few unreliable blocks it is still assumed full; next to a counted stack
    it is still estimated by height."""
    from app import stacks

    lone = stacks.count_photo([(100.0, 100.0, 500.0, 900.0)], [], (1000, 1000))
    assert [(c.count, c.method) for c in lone] == [(0, "default")]
    notes = stacks.stack_notes([stacks.StackNoteItem(photo_index=0, stack_id=1, count=0, method="default")],
                               multi_photo=False)
    assert any("Not counted" in n for n in notes) and not any("ASSUMPTION" in n for n in notes)
    ru = stacks.stack_notes([stacks.StackNoteItem(photo_index=0, stack_id=1, count=0, method="default")],
                            multi_photo=False, lang="ru")
    assert any("Не посчитано" in n for n in ru)

    few = stacks.count_photo([(100.0, 100.0, 500.0, 900.0)], [(110.0, 800.0, 170.0, 860.0)], (1000, 1000))
    assert (few[0].count, few[0].method) == (0, "default")
    # many blocks too small to count by: still assumed to be a full stack
    tiny = [(110.0, 150.0 + 30 * k, 113.0, 153.0 + 30 * k) for k in range(8)]
    full = stacks.count_photo([(100.0, 100.0, 500.0, 900.0)], tiny, (1000, 1000))
    assert (full[0].count, full[0].method) == (20, "default")

    blocks = _pair_column(9) + [(110.0, 1100.0, 170.0, 1160.0)]
    both = stacks.count_photo([(90.0, 190.0, 500.0, 1170.0), (600.0, 190.0, 950.0, 1170.0)], blocks, (1000, 1300))
    assert both[0].count == 19 and both[1].method == "height" and both[1].count > 0
