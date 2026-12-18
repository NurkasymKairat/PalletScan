#!/usr/bin/env python3
"""Evaluate pallet detection/counting/grading on the held-out test split.

Prediction sources:
  --source yolo                       run backend/app/detector.detect() on every test photo
  --source predictions FILE.json      score pre-computed detections (e.g. a vision-LLM baseline);
                                      format documented in ml/README.md

Examples
--------
    python ml/eval/eval_detection.py --source yolo
    python ml/eval/eval_detection.py --source predictions baseline_llm.json --name llm_baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.common import (DEFAULT_TEST_DIR, RESULTS_DIR, detection_to_item, fmt, image_size,  # noqa: E402
                         list_images, load_image, md_table, read_yolo_labels, write_outputs)
from eval.metrics import evaluate_detections  # noqa: E402
from pallet_classes import CLASS_NAMES  # noqa: E402

Predictor = Callable[[Path], list[Any]]


# --------------------------------------------------------------------------- #
# Prediction sources
# --------------------------------------------------------------------------- #
def load_predictions_file(path: Path) -> dict[str, list[dict]]:
    """Read a predictions JSON. Accepts {"images": {name: [Detection, ...]}} (documented format)
    or, for convenience, a bare {name: [Detection, ...]} mapping."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"ERROR: predictions file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"ERROR: {path} is not valid JSON ({e})") from e
    if isinstance(data, dict) and isinstance(data.get("images"), dict):
        data = data["images"]
    if not isinstance(data, dict) or not all(isinstance(v, list) for v in data.values()):
        raise SystemExit(f"ERROR: {path}: expected {{\"images\": {{\"<file name>\": [detections...]}}}}")
    return data


def predictor_from_file(preds: dict[str, list[dict]], image_names: list[str]) -> tuple[Predictor, dict]:
    """Look up detections by file name, falling back to file stem. Returns (predictor, coverage info)."""
    by_name = dict(preds)
    by_stem = {Path(k).stem: v for k, v in preds.items()}
    names = set(image_names)
    stems = {Path(n).stem for n in image_names}
    unknown = sorted(k for k in preds if k not in names and Path(k).stem not in stems)
    missing: list[str] = []

    def predict(img: Path) -> list[dict]:
        if img.name in by_name:
            return by_name[img.name]
        if img.stem in by_stem:
            return by_stem[img.stem]
        missing.append(img.name)
        return []

    return predict, {"missing": missing, "unknown_keys": unknown}


def yolo_predictor(detect: Callable | None = None, allow_mock: bool = False) -> Predictor:
    if detect is None:
        from eval.common import backend_detect

        detect = backend_detect(allow_mock)
    return lambda img: detect(load_image(img))


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def run(test_dir: Path, predict: Predictor, iou_thr: float = 0.5, min_conf: float = 0.0,
        log=print) -> dict:
    img_dir, lab_dir = test_dir / "images", test_dir / "labels"
    if not img_dir.is_dir():
        raise SystemExit(f"ERROR: {img_dir} not found. Run prepare_dataset.py first or pass --test-dir.")
    images = list_images(img_dir)
    if not images:
        raise SystemExit(f"ERROR: no images in {img_dir}")
    per_image, rows = [], []
    for img in images:
        w, h = image_size(img)
        gt = read_yolo_labels(lab_dir / (img.stem + ".txt"), w, h)
        pred = [detection_to_item(d) for d in predict(img)]
        pred = [p for p in pred if p["confidence"] >= min_conf]
        per_image.append((gt, pred))
        rows.append({"image": img.name, "gt": len(gt), "pred": len(pred)})
    metrics = evaluate_detections(per_image, iou_thr)
    metrics["min_confidence"] = min_conf
    metrics["test_dir"] = str(test_dir)
    metrics["per_image"] = rows
    return metrics


def to_markdown(m: dict, title: str = "Detection") -> str:
    c, b, k = m["counting"], m["boxes"], m["classification"]
    out = [f"### {title}", ""]
    if m.get("source"):
        out += [f"Source: `{m['source']}`, test photos: {c['n_images']}, IoU >= {m['iou_threshold']}", ""]
    out.append(md_table(["Metric", "Value"], [
        ["Count MAE (pallets / photo)", fmt(c["mae"])],
        ["Exact count rate", fmt(c["exact_rate"], pct=True)],
        ["Count within +-1", fmt(c.get("within_1_rate"), pct=True)],
        ["Count bias (pred - true)", fmt(c["bias"])],
        ["Ground-truth / predicted boxes", f"{b['gt']} / {b['pred']}"],
        ["Matched / missed / extra boxes", f"{b['matched']} / {b['missed']} / {b['extra']}"],
        ["Box recall / precision", f"{fmt(b['recall'], pct=True)} / {fmt(b['precision'], pct=True)}"],
        ["Type accuracy (matched)", fmt(k["type_accuracy"], pct=True)],
        ["Grade accuracy (matched)", fmt(k["grade_accuracy"], pct=True)],
        ["Type+grade accuracy (6 classes, matched)", fmt(k["joint_accuracy"], pct=True)],
    ]))
    cm = m["confusion_matrix"]["matrix"]
    short = [n.replace("standard", "std").replace("needs_repair", "repair").replace("grade_", "g") for n in CLASS_NAMES]
    out += ["", "Confusion matrix over matched boxes (rows = ground truth, columns = prediction):", "",
            md_table(["true \\ pred"] + short + ["missed"],
                     [[short[i]] + [str(v) for v in cm[i]] + [str(b["missed_per_class"][CLASS_NAMES[i]])]
                      for i in range(len(CLASS_NAMES))]
                     + [["extra"] + [str(b["extra_per_class"][n]) for n in CLASS_NAMES] + [""]])]
    if m.get("coverage", {}).get("missing"):
        out += ["", f"Note: {len(m['coverage']['missing'])} test photo(s) had no entry in the predictions file "
                    "and were scored as zero detections."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", default=["yolo"], metavar="SRC",
                    help="'yolo' or 'predictions FILE.json'")
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR, help="folder with images/ and labels/")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-conf", type=float, default=0.0, help="drop predictions below this confidence")
    ap.add_argument("--name", default=None, help="result file name (default: detection_<source>)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--strict", action="store_true", help="fail if a test photo is missing from the predictions file")
    ap.add_argument("--allow-mock", action="store_true", help="with --source yolo: score the MOCK detector anyway")
    a = ap.parse_args(argv)

    kind = a.source[0]
    coverage = None
    if kind == "yolo" and len(a.source) == 1:
        predict, label = yolo_predictor(allow_mock=a.allow_mock), "yolo"
    elif kind == "predictions" and len(a.source) == 2:
        pred_path = Path(a.source[1])
        names = [p.name for p in list_images(a.test_dir / "images")] if (a.test_dir / "images").is_dir() else []
        predict, coverage = predictor_from_file(load_predictions_file(pred_path), names)
        label = f"predictions:{pred_path.name}"
    else:
        ap.error("--source must be 'yolo' or 'predictions FILE.json'")

    metrics = run(a.test_dir, predict, a.iou, a.min_conf)
    metrics["source"] = label
    if coverage is not None:
        metrics["coverage"] = coverage
        if coverage["missing"]:
            print(f"WARNING: {len(coverage['missing'])} test photo(s) missing from predictions file, "
                  f"e.g. {coverage['missing'][:3]}", file=sys.stderr)
            if a.strict:
                return 2
        if coverage["unknown_keys"]:
            print(f"WARNING: {len(coverage['unknown_keys'])} prediction key(s) are not test photos, "
                  f"e.g. {coverage['unknown_keys'][:3]}", file=sys.stderr)
    name = a.name or ("detection_yolo" if kind == "yolo" else f"detection_{Path(a.source[1]).stem}")
    md = to_markdown(metrics, f"Detection ({label})")
    write_outputs(metrics, md, a.out_dir / f"{name}.json", a.out_dir / f"{name}.md")
    print(md)
    print(f"\nSaved {a.out_dir / (name + '.json')} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
