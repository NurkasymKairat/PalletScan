"""Count-only (one-class `pallet`) path: dataset prep, trader counts, training config, evaluation."""
import csv
import json
from pathlib import Path

import pytest
from PIL import Image

import prepare_dataset as pdset
import train
from eval import common, eval_detection, eval_pricing, run_all
from eval.metrics import NOT_APPLICABLE, counting_by_bucket, evaluate_detections
from pallet_classes import CLASS_NAMES, class_names, count_bucket, mode_of_names


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _export(root: Path, names=None, n_stacks=6, photos=3, boxes=lambda s, p: 4, cls=lambda s, k: (s + k) % 6,
            data_yaml=True) -> Path:
    """Roboflow-style export (train/valid/test, renamed files); returns root."""
    root.mkdir(parents=True)
    if names is not None and data_yaml:
        (root / "data.yaml").write_text(json.dumps({"nc": len(names), "names": names}))
    for s in range(n_stacks):
        sub = ["train", "valid", "test"][s % 3]
        (root / sub / "images").mkdir(parents=True, exist_ok=True)
        (root / sub / "labels").mkdir(parents=True, exist_ok=True)
        for p in range(photos):
            stem = f"stack{s:03d}_{p + 1:02d}_jpg.rf.{s:02x}{p:02x}aa"
            Image.new("RGB", (64, 48), (s * 10, p * 40, 90)).save(root / sub / "images" / f"{stem}.jpg")
            n = boxes(s, p)
            lines = [f"{cls(s, k)} 0.5 {(k + 0.5) / max(n, 1):.4f} 0.8 {0.9 / max(n, 1):.4f}" for k in range(n)]
            (root / sub / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return root


def _labels(out: Path) -> list[list[str]]:
    return [ln.split() for f in sorted(out.rglob("labels/*.txt")) for ln in f.read_text().splitlines() if ln]


def _write_counts(path: Path, rows, header=("photo", "count")):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- #
# pallet_classes
# --------------------------------------------------------------------------- #
def test_class_mode_helpers():
    assert class_names("single") == ["pallet"] and class_names("six") == CLASS_NAMES
    assert mode_of_names(["pallet"]) == "single" and mode_of_names(["Pallets"]) == "single"
    assert mode_of_names(CLASS_NAMES) == "six" and mode_of_names(["a", "b"]) is None and mode_of_names(None) is None
    assert [count_bucket(n) for n in (0, 10, 11, 20, 21)] == ["<=10", "<=10", "11-20", "11-20", ">20"]
    with pytest.raises(ValueError):
        class_names("three")


# --------------------------------------------------------------------------- #
# prepare_dataset: single (default) mode
# --------------------------------------------------------------------------- #
def test_single_is_default_and_collapses_six_classes(tmp_path):
    src = _export(tmp_path / "rf", names=CLASS_NAMES)
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", log=logs.append)
    labels = _labels(tmp_path / "out")
    assert len(labels) == 6 * 3 * 4 and {ln[0] for ln in labels} == {"0"}
    assert summary["classes"] == "single" and summary["names"] == ["pallet"]
    import yaml

    data = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert data["nc"] == 1 and data["names"] == {0: "pallet"}
    mapping = {m["source_name"]: m["boxes"] for m in summary["class_mapping"]}
    assert set(mapping) == set(CLASS_NAMES) and sum(mapping.values()) == 72
    text = "\n".join(logs)
    assert "Class mapping (everything -> 0 pallet)" in text and "'euro_grade_1'" in text
    assert "pallets per photo" in text and "photos with <=10" in text  # count statistics instead of balance
    assert "class 'euro" not in text and "%) " not in text  # no balance table / <10% warnings
    assert summary["boxes_per_photo"]["all"]["median"] == 4
    assert "per_class" not in summary


def test_single_from_one_class_export_with_any_name(tmp_path):
    src = _export(tmp_path / "rf", names=["Pallets"], cls=lambda s, k: 0)
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", log=logs.append)
    assert summary["class_mapping"] == [{"source_id": 0, "source_name": "Pallets", "target": "0 pallet",
                                         "boxes": 72}]
    assert {ln[0] for ln in _labels(tmp_path / "out")} == {"0"}


def test_single_without_data_yaml_accepts_any_class_id(tmp_path):
    src = _export(tmp_path / "rf", names=None, cls=lambda s, k: 7)
    summary = pdset.prepare(src, tmp_path / "out", log=lambda *_: None)
    assert summary["class_mapping"][0]["source_name"] == "class 7"
    assert {ln[0] for ln in _labels(tmp_path / "out")} == {"0"}
    # coordinates are copied unchanged
    first = next((src / "train" / "labels").iterdir()).read_text().split()
    out_first = (tmp_path / "out").rglob(f"labels/{next((src / 'train' / 'labels').iterdir()).name}")
    assert next(out_first).read_text().split()[1:5] == first[1:5]


def test_single_rejects_ids_outside_export_names_and_bad_boxes(tmp_path):
    src = _export(tmp_path / "rf", names=["pallet"], cls=lambda s, k: 0, n_stacks=3)
    bad = next((src / "train" / "labels").iterdir())
    bad.write_text("1 0.5 0.5 0.1 0.1\n")
    with pytest.raises(SystemExit):
        pdset.prepare(src, tmp_path / "out", log=lambda *_: None)
    bad.write_text("0 0.5 0.5 0 0.1\n")
    with pytest.raises(SystemExit):
        pdset.prepare(src, tmp_path / "out", overwrite=True, log=lambda *_: None)


def test_six_mode_still_rejects_foreign_classes(tmp_path):
    src = _export(tmp_path / "rf", names=["Pallets"], cls=lambda s, k: 0, n_stacks=3)
    with pytest.raises(SystemExit, match="do not match the PalletScan classes"):
        pdset.prepare(src, tmp_path / "out", classes="six", log=lambda *_: None)
    with pytest.raises(SystemExit, match="--classes"):
        pdset.prepare(src, tmp_path / "out", classes="three", log=lambda *_: None)


def test_boxes_per_photo_stats():
    st = pdset.boxes_per_photo_stats([3, 10, 11, 20, 21, 40])
    assert st["min"] == 3 and st["max"] == 40 and st["median"] == 15.5
    assert st["buckets"] == {"<=10": 2, "11-20": 2, ">20": 2}
    assert pdset.boxes_per_photo_stats([])["median"] is None


def test_cli_classes_flag(tmp_path):
    src = _export(tmp_path / "rf", names=CLASS_NAMES, n_stacks=3)
    assert pdset.main(["--src", str(src), "--out", str(tmp_path / "six"), "--classes", "six"]) == 0
    assert {ln[0] for ln in _labels(tmp_path / "six")} != {"0"}
    assert pdset.main(["--src", str(src), "--out", str(tmp_path / "one")]) == 0
    assert {ln[0] for ln in _labels(tmp_path / "one")} == {"0"}


# --------------------------------------------------------------------------- #
# counts.csv through prepare_dataset
# --------------------------------------------------------------------------- #
def test_counts_csv_is_carried_through_and_checked(tmp_path):
    src = _export(tmp_path / "rf", names=["pallet"], cls=lambda s, k: 0, n_stacks=3, boxes=lambda s, p: 4)
    rows = [(f"stack{s:03d}_{p + 1:02d}.jpg", 4) for s in range(3) for p in range(3)]
    rows[0] = ("stack000_01.jpg", 6)  # labelling error (or trader typo): 4 boxes vs 6
    rows.append(("stack999_01.jpg", 12))  # no such photo
    _write_counts(src / "counts.csv", rows)
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", log=logs.append)
    text = "\n".join(logs)
    assert "1 photo(s) where the number of labelled boxes differs from the trader count" in text
    assert "stack000_01_jpg.rf" in text and "trader count 6" in text
    assert "match no kept photo" in text and "stack999_01.jpg" in text
    out_rows = list(csv.DictReader(open(tmp_path / "out" / "counts.csv")))
    assert len(out_rows) == 9 and {r["split"] for r in out_rows} <= set(pdset.SPLITS)
    for r in out_rows:  # photo = output file name, so eval can use it as is
        assert (tmp_path / "out" / r["split"] / "images" / r["photo"]).is_file()
    assert summary["trader_counts"]["photos"] == 9 and len(summary["trader_counts"]["label_mismatches"]) == 1


def test_counts_csv_errors(tmp_path):
    p = _write_counts(tmp_path / "c.csv", [("a.jpg", "x")])
    with pytest.raises(SystemExit, match="whole number"):
        pdset.load_counts_csv(p)
    p = _write_counts(tmp_path / "c.csv", [("a.jpg", 3)], header=("file", "n"))
    with pytest.raises(SystemExit, match="photo,count"):
        pdset.load_counts_csv(p)
    p = _write_counts(tmp_path / "c.csv", [("a.jpg", 3), ("a.jpg", 4)])
    with pytest.raises(SystemExit, match="twice"):
        pdset.load_counts_csv(p)
    p = _write_counts(tmp_path / "c.csv", [("a.jpg", 3), ("", "")], header=("Photo", " Count "))
    assert pdset.load_counts_csv(p) == {"a.jpg": 3}


def test_unlabelled_photo_with_count_is_not_used_as_background(tmp_path):
    src = _export(tmp_path / "rf", names=["pallet"], cls=lambda s, k: 0, n_stacks=3)
    lab = next((src / "train" / "labels").iterdir())
    lab.unlink()
    _write_counts(src / "counts.csv", [(lab.stem + ".jpg", 9)])
    logs = []
    summary = pdset.prepare(src, tmp_path / "out", allow_unlabeled=True, log=logs.append)
    assert sum(summary["images"].values()) == 8
    assert any("trader count 9" in ln and "skipped" in ln for ln in logs)


# --------------------------------------------------------------------------- #
# train.py: classes from the prepared dataset, sidecar
# --------------------------------------------------------------------------- #
def test_train_takes_classes_from_prepared_dataset(tmp_path, capsys):
    src = _export(tmp_path / "rf", names=CLASS_NAMES, n_stacks=3)
    ds = tmp_path / "ds"
    pdset.prepare(src, ds, log=lambda *_: None)
    generic = tmp_path / "data.yaml"  # like ml/data.yaml: relative path, any names
    generic.write_text(f"path: {ds}\ntrain: train/images\nval: val/images\nnames: {{0: pallet}}\n")
    _, root, names = train.resolve_data_yaml(generic, tmp_path / "cfg")
    assert names == ["pallet"] and root == ds.resolve()
    ds6 = tmp_path / "ds6"
    pdset.prepare(src, ds6, classes="six", log=lambda *_: None)
    generic.write_text(f"path: {ds6}\nnames: {{0: pallet}}\n")
    _, _, names = train.resolve_data_yaml(generic, tmp_path / "cfg")
    assert names == CLASS_NAMES
    assert "overrides" in capsys.readouterr().out
    assert train.main(["--data", str(ds / "data.yaml"), "--dry-run", "--project", str(tmp_path / "runs")]) == 0
    assert "count-only model" in capsys.readouterr().out


def test_train_rejects_foreign_names_and_mismatched_labels(tmp_path):
    bad = tmp_path / "d.yaml"
    bad.write_text(f"path: {tmp_path}\nnames: {{0: a, 1: b}}\n")
    with pytest.raises(SystemExit, match="neither one class"):
        train.resolve_data_yaml(bad, tmp_path / "cfg")
    src = _export(tmp_path / "rf", names=CLASS_NAMES, n_stacks=3)
    ds = tmp_path / "ds"
    pdset.prepare(src, ds, classes="six", log=lambda *_: None)
    (ds / "data.yaml").write_text((ds / "data.yaml").read_text().split("nc:")[0] + "nc: 1\nnames:\n  0: pallet\n")
    with pytest.raises(SystemExit, match="class ids"):
        train.main(["--data", str(ds / "data.yaml"), "--dry-run", "--project", str(tmp_path / "runs")])


def test_sidecar_records_mode(tmp_path):
    p = tmp_path / "s.json"
    train.write_sidecar(p, args={}, counts={}, metrics={}, best=None, run_dir=None, names=["pallet"])
    info = json.loads(p.read_text())
    assert info["class_mode"] == "single" and info["model_mode"] == "count_only" and info["classes"] == ["pallet"]
    train.write_sidecar(p, args={}, counts={}, metrics={}, best=None, run_dir=None, names=CLASS_NAMES)
    info = json.loads(p.read_text())
    assert info["model_mode"] == "classified" and info["classes"] == CLASS_NAMES


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_count_only_metrics_ignore_classes():
    gt = [{"box": (0, 0, 10, 10), "cls": 0}, {"box": (0, 10, 10, 20), "cls": 0}]
    pred = [{"box": (0, 0, 10, 10), "cls": None}, {"box": (50, 50, 60, 60), "cls": None}]
    m = evaluate_detections([(gt, pred)], count_only=True)
    assert m["mode"] == "count_only"
    assert m["classification"] == NOT_APPLICABLE and m["confusion_matrix"] == NOT_APPLICABLE
    assert m["boxes"]["matched"] == 1 and m["boxes"]["precision"] == 0.5 and m["boxes"]["recall"] == 0.5
    assert "missed_per_class" not in m["boxes"]
    assert m["counting"]["mae"] == 0 and m["counting_by_stack_size"]["<=10"]["n_images"] == 1


def test_counting_by_bucket():
    b = counting_by_bucket([5, 15, 25, 30], [5, 13, 26, 30])
    assert b["<=10"]["mae"] == 0 and b["11-20"]["mae"] == 2 and b["11-20"]["bias"] == -2
    assert b[">20"]["n_images"] == 2 and b[">20"]["mae"] == 0.5 and b[">20"]["within_1_rate"] == 1.0
    assert counting_by_bucket([], [])["<=10"]["mae"] is None


def test_classified_report_has_buckets_too():
    gt = [{"box": (0, 0, 10, 10), "cls": 3}]
    m = evaluate_detections([(gt, [{"box": (0, 0, 10, 10), "cls": 3}])])
    assert m["mode"] == "classified" and m["classification"]["joint_accuracy"] == 1.0
    assert m["counting_by_stack_size"]["<=10"]["exact_rate"] == 1.0


# --------------------------------------------------------------------------- #
# eval_detection
# --------------------------------------------------------------------------- #
def _split(tmp_path: Path, labels: dict[str, str | None], names=None) -> Path:
    """test/images + test/labels; labels value None = no label file. names -> ../data.yaml."""
    test = tmp_path / "ds" / "test"
    (test / "images").mkdir(parents=True)
    (test / "labels").mkdir()
    for name, text in labels.items():
        Image.new("RGB", (200, 100)).save(test / "images" / name)
        if text is not None:
            (test / "labels" / (Path(name).stem + ".txt")).write_text(text)
    if names is not None:
        (test.parent / "data.yaml").write_text(json.dumps({"names": dict(enumerate(names))}))
    return test


def det(x1, y1, x2, y2, t="unknown", g="unknown", conf=0.9):
    return {"id": 0, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "type": t, "grade": g, "confidence": conf}


TWO_BOXES = "0 0.25 0.5 0.5 1.0\n0 0.75 0.5 0.5 1.0\n"


def test_eval_one_class_labels_and_unknown_predictions(tmp_path):
    test = _split(tmp_path, {"a_1.jpg": TWO_BOXES, "b_1.jpg": "0 0.5 0.5 0.5 0.5\n"}, names=["pallet"])
    preds = {"a_1.jpg": [det(0, 0, 100, 100), det(100, 0, 200, 100)], "b_1.jpg": []}
    m = eval_detection.run(test, lambda img: preds[img.name])
    assert m["mode"] == "count_only" and "one-class" in m["mode_reason"]
    assert m["counting"]["mae"] == 0.5 and m["counting"]["exact_rate"] == 0.5 and m["counting"]["bias"] == -0.5
    assert m["boxes"]["precision"] == 1.0 and m["boxes"]["recall"] == pytest.approx(2 / 3)
    assert m["classification"] == NOT_APPLICABLE and m["confusion_matrix"] == NOT_APPLICABLE
    md = eval_detection.to_markdown(m)
    assert "Type accuracy (matched) | n/a (count-only)" in md and "Confusion matrix: n/a (count-only)" in md
    assert "Counting by stack size" in md and "true \\ pred" not in md


def test_eval_unknown_predictions_against_six_class_labels(tmp_path):
    test = _split(tmp_path, {"a_1.jpg": "0 0.25 0.5 0.5 1.0\n5 0.75 0.5 0.5 1.0\n"})  # no data.yaml
    m = eval_detection.run(test, lambda img: [det(0, 0, 100, 100), det(100, 0, 200, 100)])
    assert m["mode"] == "count_only" and "unknown" in m["mode_reason"]
    assert m["counting"]["exact_rate"] == 1.0 and m["boxes"]["matched"] == 2


def test_eval_model_mode_count_only_even_with_no_predictions(tmp_path):
    test = _split(tmp_path, {"a_1.jpg": "3 0.5 0.5 0.5 0.5\n"})
    m = eval_detection.run(test, lambda img: [], model_mode="count_only")
    assert m["mode"] == "count_only"


def test_eval_classified_unchanged(tmp_path):
    test = _split(tmp_path, {"a_1.jpg": "0 0.25 0.5 0.5 1.0\n"}, names=CLASS_NAMES)
    m = eval_detection.run(test, lambda img: [det(0, 0, 100, 100, "euro", "grade_2")])
    assert m["mode"] == "classified" and m["classification"]["grade_accuracy"] == 0.0
    assert "true \\ pred" in eval_detection.to_markdown(m)


def test_cli_count_only_six_class_predictions_vs_one_class_labels(tmp_path):
    """A 6-class (or VLM) predictions file scored on counting only."""
    test = _split(tmp_path, {"a_1.jpg": TWO_BOXES, "b_1.jpg": ""})  # labels without data.yaml
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({"images": {"a_1.jpg": [det(0, 0, 100, 100, "standard", "grade_2"),
                                                     det(100, 0, 200, 100, "euro", "needs_repair")],
                                         "b_1.jpg": [det(0, 0, 9, 9, "euro", "grade_1")]}}))
    rc = eval_detection.main(["--source", "predictions", str(pf), "--test-dir", str(test), "--count-only",
                              "--out-dir", str(tmp_path / "res"), "--name", "x"])
    assert rc == 0
    m = json.loads((tmp_path / "res" / "x.json").read_text())
    assert m["mode"] == "count_only" and m["mode_reason"] == "forced with --count-only"
    assert m["classification"] == NOT_APPLICABLE and m["counting"]["mae"] == 0.5
    md = (tmp_path / "res" / "x.md").read_text()
    assert "n/a (count-only)" in md
    # without --count-only the same file is scored as 6 classes (labels are class 0 = euro_grade_1)
    eval_detection.main(["--source", "predictions", str(pf), "--test-dir", str(test),
                         "--out-dir", str(tmp_path / "res"), "--name", "y"])
    assert json.loads((tmp_path / "res" / "y.json").read_text())["mode"] == "classified"


def test_trader_counts_section_and_count_only_ground_truth(tmp_path):
    test = _split(tmp_path, {"a_1.jpg": TWO_BOXES, "b_1.jpg": None, "c_1.jpg": None, "d_1.jpg": "0 0.5 0.5 .2 .2\n"},
                  names=["pallet"])
    # b_1 has no labels but a trader count; c_1 has neither; d_1 has labels but no count
    counts = {"a_1.jpg": 3, "b_1.jpg": 25}
    preds = {"a_1.jpg": [det(0, 0, 100, 100), det(100, 0, 200, 100)], "b_1.jpg": [det(0, 0, 5, 5)] * 24,
             "c_1.jpg": [], "d_1.jpg": [det(80, 40, 120, 60)]}
    logs = []
    m = eval_detection.run(test, lambda img: preds[img.name], counts=counts, log=logs.append)
    # label-based: a_1 and d_1 only (b_1/c_1 have no label file)
    assert m["counting"]["n_images"] == 2 and m["unlabelled_photos"] == ["b_1.jpg", "c_1.jpg"]
    t = m["vs_trader_counts"]
    assert t["counting"]["n_images"] == 2 and t["counting"]["mae"] == 1.0 and t["counting"]["bias"] == -1.0
    assert t["counting_by_stack_size"][">20"]["n_images"] == 1 and t["counting_by_stack_size"]["<=10"]["mae"] == 1
    assert t["missing"] == ["c_1.jpg", "d_1.jpg"]
    assert any("neither labels nor a trader count" in ln for ln in logs)
    md = eval_detection.to_markdown(m)
    assert "Counting vs trader counts (counts.csv)" in md and "No trader count: c_1.jpg, d_1.jpg" in md


def test_trader_counts_with_yolo_source_and_roboflow_names(tmp_path, monkeypatch):
    test = _split(tmp_path, {"stack001_01_jpg.rf.abc.jpg": None})
    cf = _write_counts(tmp_path / "counts.csv", [("stack001_01.jpg", 2)])

    monkeypatch.setattr(eval_detection, "yolo_predictor",
                        lambda allow_mock=False: (lambda img: [det(0, 0, 9, 9), det(0, 10, 9, 19)]))
    monkeypatch.setattr(common, "backend_model_mode", lambda: "count_only")
    rc = eval_detection.main(["--source", "yolo", "--test-dir", str(test), "--counts", str(cf),
                              "--out-dir", str(tmp_path / "res")])
    assert rc == 0
    m = json.loads((tmp_path / "res" / "detection_yolo.json").read_text())
    assert m["mode"] == "count_only" and m["vs_trader_counts"]["counting"]["exact_rate"] == 1.0
    assert m["counting"]["n_images"] == 0  # no labels at all: only the trader section has numbers


# --------------------------------------------------------------------------- #
# eval_pricing / run_all in count-only mode
# --------------------------------------------------------------------------- #
def test_eval_pricing_count_only_flat_price(tmp_path):
    price_lot = common.backend_price_lot()
    factory = common.backend_detection_factory()
    unit = common._backend_import("app.pricing").load_price_table()["unsorted_price"]
    (tmp_path / "l.txt").write_text("0 0.5 0.2 0.8 0.2\n0 0.5 0.5 0.8 0.2\n3 0.5 0.8 0.8 0.2\n")
    rows = [{"id": "x", "labels": "l.txt", "text": "", "expert_price": 3 * unit}]
    m = eval_pricing.run(rows, tmp_path, detect=None, extract_listing=lambda t: None, price_lot=price_lot,
                         detection_factory=factory, count_only=True)
    r = m["per_lot"][0]
    assert r["gt_count"] == 3 and r["gt_price"] == 3 * unit and r["gt_within"] is True
    assert m["mode"] == "count_only" and "flat unsorted price" in eval_pricing.to_markdown(m)
    m6 = eval_pricing.run(rows, tmp_path, detect=None, extract_listing=lambda t: None, price_lot=price_lot,
                          detection_factory=factory)
    assert m6["mode"] == "classified" and m6["per_lot"][0]["gt_price"] != 3 * unit


def test_run_all_count_only_with_auto_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("PALLET_MODEL_PATH", str(tmp_path / "missing.pt"))
    common._backend_import("app.detector").reset_detector()
    test = _split(tmp_path, {"a_1.jpg": TWO_BOXES, "b_1.jpg": None}, names=["pallet"])
    _write_counts(test.parent / "counts.csv", [("a_1.jpg", 2), ("b_1.jpg", 7)])
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps({"a_1.jpg": [det(0, 0, 100, 100), det(100, 0, 200, 100)],
                              "b_1.jpg": [det(0, 0, 5, 5)] * 7}))
    lab = tmp_path / "lot.txt"
    lab.write_text(TWO_BOXES)
    lots = tmp_path / "lots.jsonl"
    lots.write_text(json.dumps({"id": "l1", "labels": str(lab), "text": "", "expert_price": 1000}) + "\n")
    out = tmp_path / "res"
    rc = run_all.main(["--det-source", "predictions", str(pf), "--test-dir", str(test), "--lots", str(lots),
                       "--no-vision", "--out-dir", str(out)])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    det_m = summary["Detection (predictions)"]
    assert det_m["mode"] == "count_only" and det_m["vs_trader_counts"]["counting"]["exact_rate"] == 1.0
    assert det_m["counting"]["n_images"] == 1  # b_1 has only a trader count
    assert summary["Pricing"]["mode"] == "count_only"
    unit = common._backend_import("app.pricing").load_price_table()["unsorted_price"]
    assert summary["Pricing"]["per_lot"][0]["gt_price"] == 2 * unit
    report = (out / "report.md").read_text()
    assert "Counting vs trader counts" in report and "n/a (count-only)" in report
