#!/usr/bin/env python3
"""Evaluate pallet detection/counting/grading on the held-out test split.

Modes (chosen automatically, or --count-only to force count-only):
  stack_block  stack + edge-block labels or model: pallets per photo are counted with the server's
               own function (backend/app/stacks.py) from the predicted stacks and blocks, and
               compared with the labels counted the same way (each labelled edge read as layers)
               and with trader counts (the ground truth for counts); broken down by how the
               photo was counted (blocks / long side / height / assumed full) and by stack size
               and photo resolution; box precision/recall separately for stack and block
               (see eval/stack_block.py).
  count-only   the model or the labels have no classes (one-class `pallet` dataset, a
               count-only model whose detections are type/grade "unknown"): counting
               and box metrics only, type/grade accuracy and the confusion matrix are
               reported as "n/a (count-only)".
  classified   6-class labels and 6-class predictions: everything.
Counting metrics are also broken down by stack size (<=10, 11-20, >20 true pallets per
photo). With --counts counts.csv (photo,count) they are also computed against the
trader's own counts; such photos need no label file.

Prediction sources:
  --source yolo                       run backend/app/detector.detect() on every test photo
  --source predictions FILE.json      score pre-computed detections (e.g. a vision-LLM baseline);
                                      format documented in ml/README.md

Examples
--------
    python ml/eval/eval_detection.py --source yolo
    python ml/eval/eval_detection.py --source predictions baseline_llm.json --name llm_baseline
    python ml/eval/eval_detection.py --source predictions baseline_llm.json --count-only
    python ml/eval/eval_detection.py --source yolo --counts ml/datasets/pallets/counts.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.common import (DEFAULT_TEST_DIR, RESULTS_DIR, dataset_label_mode, detection_to_item,  # noqa: E402
                         fmt, image_size, list_images, load_image, load_trader_counts, md_table,
                         read_yolo_labels, to_dict, trader_count_of, write_outputs)
from eval.metrics import NOT_APPLICABLE, counting_by_bucket, counting_metrics, evaluate_detections  # noqa: E402
from eval import stack_block as sb  # noqa: E402
from pallet_classes import CLASS_NAMES, COUNT_BUCKETS, NUM_CLASSES  # noqa: E402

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
    if not isinstance(data, dict) or not all(isinstance(v, list) or (isinstance(v, dict) and (
            "stacks" in v or "detections" in v)) for v in data.values()):
        raise SystemExit(f"ERROR: {path}: expected {{\"images\": {{\"<file name>\": [detections...]}}}} or, for a "
                         "stack + block model, {\"<file name>\": {\"stacks\": [...], \"detections\": [...]}}")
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


def yolo_predictor(detect: Callable | None = None, allow_mock: bool = False, raw: bool = False) -> Predictor:
    """raw: call the backend's detect_raw (detections + stacks; stack_block models)."""
    if detect is None:
        from eval.common import backend_detect, backend_detect_raw

        detect = backend_detect_raw(allow_mock) if raw else backend_detect(allow_mock)
    return lambda img: detect(load_image(img))


def is_stack_block(label_mode: str | None, model_mode: str | None, raw_preds: list[Any]) -> tuple[bool, str]:
    if label_mode == "stack_block":
        return True, "stack + block labels (dataset data.yaml)"
    if model_mode == "stack_block":
        return True, "stack + block model"
    if any(not isinstance(p, list) and sb.normalize_prediction(p)["stacks"] is not None for p in raw_preds):
        return True, "predictions have stacks"
    return False, ""


def run_stack_block(entries: list[dict], iou_thr: float, min_conf: float, counts, reason: str, test_dir: Path) -> dict:
    settings = sb.count_settings()
    for e in entries:
        e["pred"] = sb.normalize_prediction(e["raw"])
        e["pred_counts"] = sb.predicted_counts(e["pred"], e["size"], settings, min_conf)
    m = sb.score(entries, iou_thr, counts_given=counts is not None)
    m.update(mode_reason=reason, min_confidence=min_conf, test_dir=str(test_dir),
             count_settings={"full_stack_size": settings.full_stack_size, "min_blocks": settings.min_blocks,
                             "min_block_size": settings.min_block_size,
                             "min_block_coverage": settings.min_block_coverage, "pair_share": settings.pair_share})
    return m


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def decide_count_only(forced: bool | None, label_mode: str | None, model_mode: str | None,
                      preds: list[list[dict]], gts: list[list[dict]]) -> tuple[bool, str]:
    """(count_only, reason). Count-only when forced, when the labels are one-class, when the
    model is count-only, or when any prediction has no class (type/grade "unknown")."""
    if forced:
        return True, "forced with --count-only"
    if label_mode == "single":
        return True, "one-class labels (dataset data.yaml)"
    if model_mode == "count_only":
        return True, "count-only model"
    if any(p.get("cls") is None for ps in preds for p in ps):
        return True, "predictions have type/grade 'unknown'"
    if any(not 0 <= g["cls"] < NUM_CLASSES for gs in gts for g in gs):
        return True, "label class ids outside the 6 classes"
    return False, "6-class labels and predictions"


def sb_detections(raw: Any) -> list:
    """Detections of a dict/RawDetections prediction (scored as plain boxes)."""
    d = raw if isinstance(raw, dict) else to_dict(raw)
    return list(d.get("detections") or [])


def run(test_dir: Path, predict: Predictor, iou_thr: float = 0.5, min_conf: float = 0.0,
        log=print, *, count_only: bool | None = None, model_mode: str | None = None,
        counts: dict[str, int] | None = None) -> dict:
    """Score `predict` on <test_dir>/images against <test_dir>/labels (and trader counts).

    count_only: True forces count-only scoring; None decides automatically.
    counts: trader counts {photo: count}; a photo with a count but no label file is
    scored only against its count. Without counts a missing label file means "no pallets".
    """
    img_dir, lab_dir = test_dir / "images", test_dir / "labels"
    if not img_dir.is_dir():
        raise SystemExit(f"ERROR: {img_dir} not found. Run prepare_dataset.py first or pass --test-dir.")
    images = list_images(img_dir)
    if not images:
        raise SystemExit(f"ERROR: no images in {img_dir}")
    entries = []
    for img in images:
        w, h = image_size(img)
        label = lab_dir / (img.stem + ".txt")
        trader = trader_count_of(counts, img) if counts is not None else None
        labelled = label.exists() or counts is None
        gt = read_yolo_labels(label, w, h) if labelled else None
        entries.append({"image": img, "size": (w, h), "gt": gt, "raw": predict(img), "trader": trader})

    label_mode = dataset_label_mode(test_dir)
    stack_mode, reason = is_stack_block(label_mode, model_mode, [e["raw"] for e in entries])
    if stack_mode and not count_only:
        return run_stack_block(entries, iou_thr, min_conf, counts, reason, test_dir)
    for e in entries:
        raw = e["raw"] if isinstance(e["raw"], list) else sb_detections(e["raw"])
        pred = [detection_to_item(d) for d in raw]
        e["pred"] = [p for p in pred if p["confidence"] >= min_conf]

    labelled = [e for e in entries if e["gt"] is not None]
    co, reason = decide_count_only(count_only, label_mode, model_mode,
                                   [e["pred"] for e in entries], [e["gt"] for e in labelled])
    metrics = evaluate_detections([(e["gt"], e["pred"]) for e in labelled], iou_thr, count_only=co)
    metrics["mode_reason"] = reason
    metrics["min_confidence"] = min_conf
    metrics["test_dir"] = str(test_dir)
    metrics["per_image"] = [{"image": e["image"].name, "gt": None if e["gt"] is None else len(e["gt"]),
                             "pred": len(e["pred"]), **({"trader": e["trader"]} if counts is not None else {})}
                            for e in entries]
    unlabelled = [e["image"].name for e in entries if e["gt"] is None]
    if unlabelled:
        metrics["unlabelled_photos"] = unlabelled
    if counts is not None:
        scored = [e for e in entries if e["trader"] is not None]
        tc, pc = [e["trader"] for e in scored], [len(e["pred"]) for e in scored]
        metrics["vs_trader_counts"] = {
            "counting": counting_metrics(tc, pc),
            "counting_by_stack_size": counting_by_bucket(tc, pc),
            "missing": [e["image"].name for e in entries if e["trader"] is None],
        }
        skipped = [n for n in unlabelled if n in metrics["vs_trader_counts"]["missing"]]
        if skipped:  # neither labels nor a trader count: not scored at all
            log(f"WARNING: {len(skipped)} test photo(s) have neither labels nor a trader count, e.g. {skipped[:3]}")
    return metrics


def _counting_rows(c: dict) -> list[list[str]]:
    return [
        ["Count MAE (pallets / photo)", fmt(c["mae"])],
        ["Exact count rate", fmt(c["exact_rate"], pct=True)],
        ["Count within +-1", fmt(c.get("within_1_rate"), pct=True)],
        ["Count bias (pred - true)", fmt(c["bias"])],
    ]


def _bucket_table(by_bucket: dict, what: str) -> str:
    rows = [[b, by_bucket[b]["n_images"], fmt(by_bucket[b]["mae"]), fmt(by_bucket[b]["exact_rate"], pct=True),
             fmt(by_bucket[b].get("within_1_rate"), pct=True), fmt(by_bucket[b]["bias"])]
            for b in COUNT_BUCKETS if b in by_bucket]
    return md_table([f"{what} per photo", "Photos", "MAE", "Exact", "Within +-1", "Bias"], rows)


def to_markdown(m: dict, title: str = "Detection") -> str:
    if m.get("mode") == "stack_block":
        return sb.to_markdown(m, title)
    c, b, k = m["counting"], m["boxes"], m["classification"]
    count_only = m.get("mode") == "count_only"
    out = [f"### {title}", ""]
    if m.get("source"):
        out += [f"Source: `{m['source']}`, labelled test photos: {c['n_images']}, IoU >= {m['iou_threshold']}", ""]
    out += [f"Mode: **{'count-only' if count_only else 'classified'}**"
            + (f" ({m['mode_reason']})" if m.get("mode_reason") else ""), ""]
    if count_only:
        cls_rows = [["Type accuracy (matched)", NOT_APPLICABLE], ["Grade accuracy (matched)", NOT_APPLICABLE],
                    ["Type+grade accuracy (6 classes, matched)", NOT_APPLICABLE]]
    else:
        cls_rows = [["Type accuracy (matched)", fmt(k["type_accuracy"], pct=True)],
                    ["Grade accuracy (matched)", fmt(k["grade_accuracy"], pct=True)],
                    ["Type+grade accuracy (6 classes, matched)", fmt(k["joint_accuracy"], pct=True)]]
    out.append(md_table(["Metric", "Value"], _counting_rows(c) + [
        ["Ground-truth / predicted boxes", f"{b['gt']} / {b['pred']}"],
        ["Matched / missed / extra boxes", f"{b['matched']} / {b['missed']} / {b['extra']}"],
        ["Box recall / precision", f"{fmt(b['recall'], pct=True)} / {fmt(b['precision'], pct=True)}"],
    ] + cls_rows))
    if m.get("counting_by_stack_size"):
        out += ["", "Counting by stack size (labelled pallets per photo):", "",
                _bucket_table(m["counting_by_stack_size"], "True pallets")]
    if count_only:
        out += ["", f"Confusion matrix: {NOT_APPLICABLE}"]
    else:
        cm = m["confusion_matrix"]["matrix"]
        short = [n.replace("standard", "std").replace("needs_repair", "repair").replace("grade_", "g")
                 for n in CLASS_NAMES]
        out += ["", "Confusion matrix over matched boxes (rows = ground truth, columns = prediction):", "",
                md_table(["true \\ pred"] + short + ["missed"],
                         [[short[i]] + [str(v) for v in cm[i]] + [str(b["missed_per_class"][CLASS_NAMES[i]])]
                          for i in range(len(CLASS_NAMES))]
                         + [["extra"] + [str(b["extra_per_class"][n]) for n in CLASS_NAMES] + [""]])]
    t = m.get("vs_trader_counts")
    if t:
        tc = t["counting"]
        out += ["", "#### Counting vs trader counts (counts.csv)", "",
                f"Photos with a trader count: {tc['n_images']}"
                + (f"; without one (skipped here): {len(t['missing'])}" if t["missing"] else ""), "",
                md_table(["Metric", "Value"], _counting_rows(tc)), "",
                _bucket_table(t["counting_by_stack_size"], "Trader pallets")]
        if t["missing"]:
            shown = ", ".join(t["missing"][:10]) + (" ..." if len(t["missing"]) > 10 else "")
            out += ["", f"No trader count: {shown}"]
    if m.get("unlabelled_photos"):
        out += ["", f"Note: {len(m['unlabelled_photos'])} test photo(s) have no label file and are scored only "
                    "against trader counts."]
    if m.get("coverage", {}).get("missing"):
        out += ["", f"Note: {len(m['coverage']['missing'])} test photo(s) had no entry in the predictions file "
                    "and were scored as zero detections."]
    return "\n".join(out)


def default_counts_path(test_dir: Path) -> Path:
    """counts.csv written by prepare_dataset.py next to the splits."""
    return Path(test_dir).parent / "counts.csv"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", default=["yolo"], metavar="SRC",
                    help="'yolo' or 'predictions FILE.json'")
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR, help="folder with images/ and labels/")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min-conf", type=float, default=0.0, help="drop predictions below this confidence")
    ap.add_argument("--count-only", action="store_true",
                    help="score counting and boxes only, ignoring classes (auto when the labels or the model "
                         "have one class)")
    ap.add_argument("--counts", type=Path, default=None,
                    help="trader counts CSV 'photo,count' (e.g. ml/datasets/pallets/counts.csv)")
    ap.add_argument("--name", default=None, help="result file name (default: detection_<source>)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--strict", action="store_true", help="fail if a test photo is missing from the predictions file")
    ap.add_argument("--allow-mock", action="store_true", help="with --source yolo: score the MOCK detector anyway")
    a = ap.parse_args(argv)

    kind = a.source[0]
    coverage = None
    model_mode = None
    if kind == "yolo" and len(a.source) == 1:
        from eval.common import backend_model_mode

        model_mode = backend_model_mode()
        predict, label = yolo_predictor(allow_mock=a.allow_mock,
                                                **({"raw": True} if model_mode == "stack_block" else {})), "yolo"
    elif kind == "predictions" and len(a.source) == 2:
        pred_path = Path(a.source[1])
        names = [p.name for p in list_images(a.test_dir / "images")] if (a.test_dir / "images").is_dir() else []
        predict, coverage = predictor_from_file(load_predictions_file(pred_path), names)
        label = f"predictions:{pred_path.name}"
    else:
        ap.error("--source must be 'yolo' or 'predictions FILE.json'")

    counts = load_trader_counts(a.counts) if a.counts else None
    metrics = run(a.test_dir, predict, a.iou, a.min_conf, count_only=True if a.count_only else None,
                  model_mode=model_mode, counts=counts)
    metrics["source"] = label
    if a.counts:
        metrics["counts_file"] = str(a.counts)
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
