#!/usr/bin/env python3
"""Run detection, listing and pricing evaluations and write ml/eval/results/report.md.

A stage that cannot run (no test split, backend not importable, no data file)
is reported as skipped instead of aborting the whole report.

Examples
--------
    python ml/eval/run_all.py
    python ml/eval/run_all.py --det-source predictions llm_baseline.json --also-yolo
    python ml/eval/run_all.py --count-only        # force count-only scoring

Count-only scoring is chosen automatically when the backend model is count-only or the
test split's dataset has one class; stack_block scoring (server stack counting) when the model
or the dataset is stack + block; <test-dir>/../counts.csv (trader counts) is used
automatically when present.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import eval_detection, eval_listings, eval_pricing  # noqa: E402
from eval.common import (BACKEND_DIR, DEFAULT_TEST_DIR, RESULTS_DIR, dataset_label_mode,  # noqa: E402
                         load_trader_counts, read_jsonl, write_outputs)


def _stage(name: str, fn, sections: list[str], summary: dict):
    try:
        metrics, md = fn()
        sections.append(md)
        summary[name] = metrics
    except (SystemExit, Exception) as e:  # keep going, report the reason
        reason = str(e) if str(e) else type(e).__name__
        if not isinstance(e, SystemExit):
            traceback.print_exc()
        sections.append(f"### {name}\n\n_Skipped: {reason}_")
        summary[name] = {"skipped": reason}
        print(f"[{name}] skipped: {reason}", file=sys.stderr)


def model_info() -> str:
    weights = BACKEND_DIR / "models" / "pallet.pt"
    try:  # honour PALLET_MODEL_PATH like the backend does
        from eval.common import _backend_import

        weights = _backend_import("app.config").model_path()
    except SystemExit:
        pass
    side = weights.with_suffix(".json")
    if not side.exists():
        return f"Model: `{weights.name}` (no training sidecar {side.name} found)"
    info = json.loads(side.read_text(encoding="utf-8"))
    vm = {k: v for k, v in (info.get("val_metrics") or {}).items() if k != "raw"}
    args = info.get("args", {})
    mode = info.get("model_mode") or "classified"
    return (f"Model: `{args.get('model', '?')}` fine-tuned {info.get('created', '?')}, "
            f"{args.get('epochs', '?')} epochs, imgsz {info.get('imgsz') or args.get('imgsz', '?')}, "
            f"{mode} ({', '.join(info.get('classes') or [])}); val metrics {vm}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det-source", nargs="+", default=["yolo"], metavar="SRC",
                    help="'yolo' or 'predictions FILE.json' (default yolo)")
    ap.add_argument("--also-yolo", action="store_true", help="with --det-source predictions, also score YOLO")
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--listings", type=Path, default=None)
    ap.add_argument("--lots", type=Path, default=None)
    ap.add_argument("--no-vision", action="store_true", help="pricing eval from ground-truth labels only")
    ap.add_argument("--allow-mock", action="store_true", help="score the backend even with the MOCK detector")
    ap.add_argument("--count-only", action="store_true",
                    help="count-only scoring (auto when the model is count-only or the dataset has one class)")
    ap.add_argument("--counts", type=Path, default=None,
                    help="trader counts CSV 'photo,count' (default: <test-dir>/../counts.csv if present)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    a = ap.parse_args(argv)
    out_dir: Path = a.out_dir
    sections: list[str] = []
    summary: dict = {}

    from eval.common import backend_model_mode

    model_mode = backend_model_mode()
    label_mode = dataset_label_mode(a.test_dir)
    stack_block = not a.count_only and (model_mode == "stack_block" or label_mode == "stack_block")
    count_only = a.count_only or model_mode == "count_only" or label_mode == "single"
    counts_path = a.counts or eval_detection.default_counts_path(a.test_dir)
    counts = None
    if a.counts or counts_path.is_file():
        try:
            counts = load_trader_counts(counts_path)
            print(f"Trader counts: {counts_path} ({len(counts)} photos)", file=sys.stderr)
        except SystemExit as e:
            print(f"[Detection] trader counts not used: {e}", file=sys.stderr)

    # ---- detection
    sources = [a.det_source]
    if a.also_yolo and a.det_source[0] != "yolo":
        sources.insert(0, ["yolo"])
    for src in sources:
        def det(src=src):
            if src[0] == "yolo":
                predict, label, cov = eval_detection.yolo_predictor(
                    allow_mock=a.allow_mock, **({"raw": True} if model_mode == "stack_block" else {})), "yolo", None
            elif src[0] == "predictions" and len(src) == 2:
                names = [p.name for p in sorted((a.test_dir / "images").glob("*"))]
                predict, cov = eval_detection.predictor_from_file(
                    eval_detection.load_predictions_file(Path(src[1])), names)
                label = f"predictions:{Path(src[1]).name}"
            else:
                raise SystemExit(f"bad --det-source {src}")
            m = eval_detection.run(a.test_dir, predict, count_only=True if a.count_only else None,
                                   model_mode=model_mode if src[0] == "yolo" else None, counts=counts)
            m["source"] = label
            if counts is not None:
                m["counts_file"] = str(counts_path)
            if cov is not None:
                m["coverage"] = cov
            md = eval_detection.to_markdown(m, f"Detection ({label})")
            write_outputs(m, md, out_dir / f"detection_{label.replace(':', '_')}.json", None)
            return m, md
        _stage(f"Detection ({src[0]})", det, sections, summary)

    # ---- listings
    def lst():
        data = a.listings or eval_listings.default_data_path()
        from eval.common import backend_extract_listing

        m = eval_listings.run(read_jsonl(data), backend_extract_listing())
        m["data"] = str(data)
        title = "Listing extraction" + (" (SYNTHETIC example data)" if "example" in data.name else "")
        md = eval_listings.to_markdown(m, title)
        write_outputs(m, md, out_dir / "listings.json", None)
        return m, md
    _stage("Listing extraction", lst, sections, summary)

    # ---- pricing
    def prc():
        data = (a.lots or eval_pricing.default_data_path()).resolve()
        from eval.common import (backend_detect, backend_detect_raw, backend_detection_factory,
                                 backend_extract_listing, backend_price_lot)

        detect = None
        if not a.no_vision:
            try:
                detect = (backend_detect_raw if model_mode == "stack_block" else backend_detect)(a.allow_mock)
            except SystemExit as e:  # mock detector: still report the ground-truth-labels row
                print(f"[Pricing] vision row skipped: {e}", file=sys.stderr)
        m = eval_pricing.run(read_jsonl(data), data.parent, detect=detect,
                             extract_listing=backend_extract_listing(), price_lot=backend_price_lot(),
                             detection_factory=backend_detection_factory(),
                             dedup=eval_pricing.backend_dedup(), count_only=count_only,
                             stack_block=stack_block)
        m["data"] = str(data)
        title = "Pricing" + (" (SYNTHETIC example data)" if "example" in data.name else "")
        md = eval_pricing.to_markdown(m, title)
        write_outputs(m, md, out_dir / "pricing.json", None)
        return m, md
    _stage("Pricing", prc, sections, summary)

    header = ["## Evaluation results", "",
              f"Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by `ml/eval/run_all.py`.", "",
              model_info(), ""]
    report = "\n".join(header) + "\n" + "\n\n".join(sections) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report)
    print(f"Wrote {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
