"""stack_block (stack + edge block) path: class names, dataset prep, training config, evaluation."""
import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

import prepare_dataset as pdset
import train
from eval import eval_detection, eval_pricing
from eval import stack_block as sb
from pallet_classes import CLASS_NAMES, class_names, mode_of_names, stack_block_remap

W, H = 400, 300


# Pallets per layer, bottom up (nested pairs): what one labelled edge of a stack shows.
L20 = [1] + [2] * 9 + [1]       # yard stack of 20, short face / corner: 20 blocks, 11 layers
L18 = [2] * 9                   # 18, nine pairs
L10 = [1] + [2] * 4 + [1]       # 10
LONG25 = [1] * 13               # truck stack of 25 seen from the long face: 13 blocks -> 2 x 13 - 1


def edge_px(x1, y1, y2, layers, w=12):
    """Pixel boxes of one labelled edge (left edge of a stack from y1 to y2): each layer's blocks
    centred in the layer, 0.45 x the layer step high; a pair's two blocks side by side."""
    step = (y2 - y1) / max(len(layers), 1)
    out = []
    for k, seen in enumerate(layers):
        cy = y2 - (k + 0.5) * step
        for m in range(seen):
            bx = x1 + 2 + m * 1.2 * w
            out.append((bx, cy - 0.225 * step, bx + w, cy + 0.225 * step))
    return out


def _stack_labels(stacks):
    """stacks: list of (x1, y1, x2, y2, layers) in pixels -> (stack cls, block cls) label lines with
    stack=STACK, block=BLOCK placeholders; one labelled edge (left), see edge_px."""
    lines = []
    for x1, y1, x2, y2, layers in stacks:
        lines.append(("S", ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)))
        for bx1, by1, bx2, by2 in edge_px(x1, y1, y2, layers):
            lines.append(("B", ((bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H, (bx2 - bx1) / W, (by2 - by1) / H)))
    return lines


def _export(root: Path, names=("block", "stack"), photos=None, counts=None) -> Path:
    """Roboflow-like export: train/ folder, data.yaml with `names` (order matters for ids)."""
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(json.dumps({"nc": len(names), "names": list(names)}))
    ids = {"S": list(names).index(next(n for n in names if "st" in n.lower() or "ст" in n.lower() or "шт" in n.lower())),
           "B": list(names).index(next(n for n in names if n.lower() in ("block", "blocks", "кубик", "кубики")))}
    photos = photos or {f"stack{s:02d}_{p}": [(20, 40, 180, 280, L20), (220, 140, 300, 260, [])]
                        for s in range(6) for p in (1, 2)}
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    for stem, stacks in photos.items():
        Image.new("RGB", (W, H), (120, 100, 80)).save(root / "train" / "images" / f"{stem}.jpg")
        lines = [f"{ids[k]} " + " ".join(f"{v:.5f}" for v in box) for k, box in _stack_labels(stacks)]
        (root / "train" / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    if counts:
        with open(root / "counts.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["photo", "count"])
            w.writerows(counts.items())
    return root


# --------------------------------------------------------------------------- #
# Class names
# --------------------------------------------------------------------------- #
def test_stack_block_names():
    assert stack_block_remap(["stack", "block"]) == {0: 0, 1: 1}
    assert stack_block_remap(["Кубики", "Стопка"]) == {0: 1, 1: 0}
    assert stack_block_remap(["blocks", "штабель"]) == {0: 1, 1: 0}
    for bad in (["stack"], ["stack", "pallet"], ["block", "block"], ["stack", "block", "x"], None):
        assert stack_block_remap(bad) is None
    assert mode_of_names(["stack", "block"]) == "stack_block" and class_names("stack_block") == ["stack", "block"]
    assert mode_of_names(["block"]) == "single"


# --------------------------------------------------------------------------- #
# prepare_dataset
# --------------------------------------------------------------------------- #
def test_auto_picks_stack_block_and_remaps_by_name(tmp_path):
    src = _export(tmp_path / "rf", names=("block", "stack"))
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", val=0.2, test=0.2, log=logs.append)
    text = "\n".join(logs)
    assert summary["classes"] == "stack_block" and summary["names"] == ["stack", "block"]
    assert "Class mode: stack_block - auto: the export has exactly the classes stack + block" in text
    assert "0 'block' -> 1 block" in text and "1 'stack' -> 0 stack" in text
    data = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert data["names"] == {0: "stack", 1: "block"}
    label = next((tmp_path / "out").rglob("labels/stack00_1.txt")).read_text().splitlines()
    cls = [ln.split()[0] for ln in label]
    assert cls[0] == "0" and cls.count("0") == 2 and cls.count("1") == 20
    allb = summary["stack_block"]["all"]
    assert allb["photos"] == 12 and allb["stacks_per_photo"]["median"] == 2
    assert allb["blocks_per_stack"]["max"] == 20 and allb["stacks_without_blocks"] == 12
    assert allb["stacks_without_blocks_share"] == 0.5 and allb["block_size_px"]["median"] == pytest.approx(9.8, abs=0.1)
    assert "blocks per stack (min/med/max)" in text and "stacks without blocks" in text
    assert "have no blocks (far/small stacks)" in text


def test_unassigned_blocks_and_trader_counts(tmp_path):
    photos = {
        "a_1": [(20, 40, 180, 280, L20)],                         # countable: 20 (20 blocks)
        "b_1": [(20, 40, 180, 280, L18)],                         # countable: 18 vs trader 20 -> mismatch
        "c_1": [(20, 40, 180, 280, L20), (220, 140, 300, 260, [])],  # not verifiable
        "d_1": [(20, 40, 180, 280, L10)],
        "e_1": [(20, 40, 180, 280, LONG25)],                      # long face: 13 blocks = 25, matches
    }
    src = _export(tmp_path / "rf", names=("stack", "block"), photos=photos,
                  counts={"a_1.jpg": 20, "b_1.jpg": 20, "c_1.jpg": 30, "e_1.jpg": 25})
    # a block outside every stack in d_1
    lab = src / "train" / "labels" / "d_1.txt"
    lab.write_text(lab.read_text() + "1 0.9 0.1 0.02 0.02\n")
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", val=0, test=0, log=logs.append)
    text = "\n".join(logs)
    tc = summary["trader_counts"]
    assert tc["label_mismatches"] == ["b_1.jpg: labelled edges read [18] = 18, trader count 20"]
    assert len(tc["not_verifiable"]) == 1 and tc["not_verifiable"][0] == (
        "c_1.jpg: 1 of 2 stack(s) without blocks (labelled edges read 20, trader count 30)")
    assert "the count read from the labelled edges" in text
    assert "d_1.jpg: 1 block(s) whose centre is in no stack box" in text
    assert "cannot be checked against the labels" in text


def test_auto_collapses_six_and_explicit_modes(tmp_path):
    src = tmp_path / "six"
    src.mkdir()
    (src / "data.yaml").write_text(json.dumps({"names": CLASS_NAMES}))
    (src / "images").mkdir()
    (src / "labels").mkdir()
    for i in range(3):
        Image.new("RGB", (64, 48)).save(src / "images" / f"s{i}_1.jpg")
        (src / "labels" / f"s{i}_1.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    logs = []
    s = pdset.prepare(src, tmp_path / "o1", val=0, test=0, log=logs.append)
    assert s["classes"] == "single" and "pass --classes six to keep them" in "\n".join(logs)
    assert pdset.prepare(src, tmp_path / "o2", val=0, test=0, classes="six", log=lambda *_: None)["classes"] == "six"
    with pytest.raises(SystemExit, match="stack_block needs an export"):
        pdset.prepare(src, tmp_path / "o3", classes="stack_block", log=lambda *_: None)
    other = _export(tmp_path / "rf", names=("stack", "block"))
    assert pdset.prepare(other, tmp_path / "o4", classes="single", log=lambda *_: None)["classes"] == "single"
    assert {ln.split()[0] for f in (tmp_path / "o4").rglob("labels/*.txt") for ln in f.read_text().splitlines()} == {"0"}


# --------------------------------------------------------------------------- #
# train.py
# --------------------------------------------------------------------------- #
def test_train_defaults_and_sidecar(tmp_path, capsys):
    src = _export(tmp_path / "rf")
    pdset.prepare(src, tmp_path / "ds", val=0.2, test=0.2, log=lambda *_: None)
    assert train.main(["--data", str(tmp_path / "ds" / "data.yaml"), "--dry-run",
                       "--project", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "stack + edge-block model" in out and "Image size: 1280" in out and '"imgsz": 1280' in out
    p = tmp_path / "pallet.json"
    train.write_sidecar(p, args={"imgsz": 1280}, counts={}, metrics={}, best=None, run_dir=None,
                        names=["stack", "block"], imgsz=1280)
    side = json.loads(p.read_text())
    assert side["class_mode"] == "stack_block" and side["model_mode"] == "stack_block"
    assert side["classes"] == ["stack", "block"] and side["imgsz"] == 1280
    train.write_sidecar(p, args={"imgsz": 960}, counts={}, metrics={}, best=None, run_dir=None, names=["pallet"])
    assert json.loads(p.read_text())["imgsz"] == 960
    assert train.default_imgsz("single") == 640 and train.default_imgsz("stack_block") == 1280


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _box(x1, y1, x2, y2):
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _blocks(x1, y1, y2, layers):
    """Predicted block detections of one edge (same geometry as the labels, edge_px)."""
    return [{"id": k, "box": _box(*b), "type": "unknown", "grade": "unknown", "confidence": 0.9}
            for k, b in enumerate(edge_px(x1, y1, y2, layers))]


def _test_split(tmp_path):
    src = _export(tmp_path / "rf", photos={
        "p1_1": [(20, 40, 180, 280, L20)],                           # 20, countable
        "p2_1": [(20, 40, 180, 280, L20), (220, 140, 300, 260, [])],  # not countable from labels
        "p3_1": [(20, 160, 180, 280, L10)],                           # 10
    })
    pdset.prepare(src, tmp_path / "ds", val=0, test=0, log=lambda *_: None)
    test = tmp_path / "ds" / "test"
    for f in (tmp_path / "ds" / "train" / "images").iterdir():  # use everything as the test split
        f.rename(test / "images" / f.name)
    for f in (tmp_path / "ds" / "train" / "labels").iterdir():
        f.rename(test / "labels" / f.name)
    return test


def test_eval_detection_stack_block_predictions_file(tmp_path):
    test = _test_split(tmp_path)
    preds = {"images": {
        "p1_1.jpg": {"stacks": [{"box": _box(20, 40, 180, 280), "confidence": 0.9}],
                     "detections": _blocks(20, 40, 280, L20)[:-1]},                 # top single missed: added back
        "p2_1.jpg": {"stacks": [{"box": _box(20, 40, 180, 280), "confidence": 0.9},
                                {"box": _box(220, 140, 300, 260), "confidence": 0.8},
                                {"id": 9, "box": None, "count": 3, "method": "blocks", "unassigned": True}],
                     "detections": _blocks(20, 40, 280, L20)},                      # 20 + height estimate
        "p3_1.jpg": {"stacks": [{"box": _box(20, 160, 180, 280), "confidence": 0.9}], "detections": []},  # default
    }}
    pf = tmp_path / "preds.json"
    pf.write_text(json.dumps(preds))
    counts = tmp_path / "counts.csv"
    counts.write_text("photo,count\np1_1.jpg,20\np2_1.jpg,30\n")
    out = tmp_path / "res"
    rc = eval_detection.main(["--source", "predictions", str(pf), "--test-dir", str(test), "--counts", str(counts),
                              "--out-dir", str(out), "--name", "sb"])
    assert rc == 0
    m = json.loads((out / "sb.json").read_text())
    assert m["mode"] == "stack_block" and "stack + block labels" in m["mode_reason"]
    per = {r["image"]: r for r in m["per_image"]}
    assert per["p1_1.jpg"]["pred"] == 20 and per["p1_1.jpg"]["label"] == 20  # box continues above the blocks
    assert per["p2_1.jpg"]["label"] is None and per["p2_1.jpg"]["method"] == "some by height"
    assert per["p2_1.jpg"]["pred"] == 20 + 10  # 20 blocks + estimated half-height stack
    # a stack box without any block is not counted (it used to be assumed full)
    assert per["p3_1.jpg"]["pred"] == 0 and per["p3_1.jpg"]["method"] == "some assumed full"
    assert m["not_countable_from_labels"] == ["p2_1.jpg"]
    c = m["counting"]
    assert c["n_images"] == 2 and c["mae"] == pytest.approx((0 + 10) / 2) and c["within_1_rate"] == 0.5
    assert m["counting_by_method"]["all blocks"]["n_images"] == 1
    assert m["counting_by_method"]["some assumed full"]["mae"] == 10
    t = m["vs_trader_counts"]
    assert t["counting"]["n_images"] == 2 and t["counting"]["mae"] == pytest.approx(0.0)
    assert t["counting"]["within_10pct_rate"] == 1.0 and t["missing"] == ["p3_1.jpg"]
    assert m["boxes"]["stack"]["gt"] == 4 and m["boxes"]["stack"]["pred"] == 4 and m["boxes"]["stack"]["recall"] == 1
    assert m["boxes"]["block"]["gt"] == 50 and m["boxes"]["block"]["pred"] == 39
    assert m["per_stack_by_method"]["blocks"]["n_images"] == 2
    md = (out / "sb.md").read_text()
    assert "Mode: **stack_block**" in md and "Not countable from labels" in md and "| block |" in md


def test_normalize_prediction_shapes():
    assert sb.normalize_prediction([{"box": [0, 0, 1, 1], "confidence": 0.5}]) == {
        "stacks": None, "blocks": [((0.0, 0.0, 1.0, 1.0), 0.5)]}
    n = sb.normalize_prediction({"stacks": [{"box": _box(0, 0, 10, 10)}], "detections": []})
    assert n["stacks"] == [((0.0, 0.0, 10.0, 10.0), 1.0)]


def test_eval_pricing_stack_block(tmp_path):
    test = _test_split(tmp_path)
    img = test / "images" / "p1_1.jpg"
    rows = [{"id": "lot1", "photos": [str(img)], "labels": [str(test / "labels" / "p1_1.txt")], "text": "",
             "expert_price": 40000}]
    seen = []

    def price_lot(items, listing=None):
        seen.append(items)
        n = sum(items.values())
        return {"suggested_price": 2000 * n, "verdict": "unknown"}

    raw = {"stacks": [{"box": _box(20, 40, 180, 280), "confidence": 0.9}], "detections": _blocks(20, 40, 280, L20)}
    m = eval_pricing.run(rows, tmp_path, detect=lambda im: raw, extract_listing=lambda t: None, price_lot=price_lot,
                         stack_block=True, count_settings=sb.stacks_module().CountSettings())
    lot = m["per_lot"][0]
    assert m["mode"] == "stack_block" and lot["vision_count"] == 20 and lot["gt_count"] == 20
    assert lot["vision_price"] == 40000 and m["vision"]["within_10pct_rate"] == 1.0
    assert seen[0] == {("unknown", "unknown"): 20}
    assert "Mode: **stack_block**" in eval_pricing.to_markdown(m)


def test_pricing_label_count_falls_back_for_other_label_formats(tmp_path):
    lab = tmp_path / "l.txt"
    lab.write_text("0 0.5 0.5 0.2 0.1\n0 0.5 0.3 0.2 0.1\n0 0.5 0.1 0.2 0.1\n")  # one box per pallet
    settings = sb.stacks_module().CountSettings()
    assert eval_pricing.stack_block_label_count(lab, None, settings) == 3
    lab.write_text("5 0.5 0.5 0.2 0.1\n1 0.5 0.3 0.2 0.1\n")  # 6-class labels
    assert eval_pricing.stack_block_label_count(lab, None, settings) == 2
    lab.write_text("0 0.5 0.1 0.8 0.1\n1 0.5 0.3 0.8 0.1\n1 0.5 0.5 0.8 0.1\n")  # 6-class: classes 0 and 1 only
    assert eval_pricing.stack_block_label_count(lab, None, settings) == 3
    # a stack (y 0.1-0.9) with its edge labelled from a corner: single, pair side by side, single -> 4
    lab.write_text("0 0.5 0.5 0.4 0.8\n1 0.33 0.77 0.02 0.1\n1 0.33 0.5 0.02 0.1\n1 0.355 0.5 0.02 0.1\n"
                   "1 0.33 0.23 0.02 0.1\n")
    assert eval_pricing.stack_block_label_count(lab, None, settings) == 4
    # the same stack from the long face: one block per layer, 3 layers -> 2 x 3 - 1
    lab.write_text("0 0.5 0.5 0.4 0.8\n1 0.33 0.77 0.02 0.1\n1 0.33 0.5 0.02 0.1\n1 0.33 0.23 0.02 0.1\n")
    assert eval_pricing.stack_block_label_count(lab, None, settings) == 5


def test_label_counts_read_the_labelled_edge_not_the_number_of_blocks():
    def items(stacks):
        out = []
        for x1, y1, x2, y2, layers in stacks:
            out.append({"cls": 0, "box": (x1, y1, x2, y2)})
            out += [{"cls": 1, "box": b} for b in edge_px(x1, y1, y2, layers)]
        return out

    lab = sb.label_counts(items([(20, 40, 180, 280, L20), (200, 40, 360, 280, LONG25)]), (W, H))
    assert lab["blocks_per_stack"] == [20, 13] and lab["counts_per_stack"] == [20, 25]
    assert lab["methods_per_stack"] == ["blocks", "pairs"] and lab["count"] == lab["label_count"] == 45
    far = sb.label_counts(items([(20, 40, 180, 280, L20), (220, 160, 300, 280, [])]), (W, H))
    assert far["count"] is None and far["counts_per_stack"] == [20, None] and far["label_count"] == 30
    st = sb.stacks_module()
    pred = sb.predicted_counts({"stacks": [((20, 40, 180, 280), 0.9)],
                                "blocks": [(b, 0.9) for b in edge_px(20, 40, 280, LONG25)]}, (W, H), st.CountSettings())
    assert pred["count"] == 25 and pred["photo_method"] == "some from the long side"
