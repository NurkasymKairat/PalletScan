#!/usr/bin/env python3
"""End-to-end price evaluation: photo -> detect -> extract listing -> price_lot vs expert price.

Input: JSONL, one lot per line:
    {"id": "lot01",
     "photo": "photos/lot01.jpg",          # optional, needed for the vision pipeline
     "labels": "labels/lot01.txt",         # optional YOLO ground-truth labels of that photo
     "text": "<OLX listing text>",
     "expert_price": 450000}               # expert's fair purchase price for the whole lot, KZT

A lot photographed in several pictures uses lists instead (labels aligned with photos):
    {"id": "lot02", "photos": ["lot02_1.jpg", "lot02_2.jpg"],
     "labels": ["lot02_1.txt", "lot02_2.txt"], "text": "...", "expert_price": 900000}
Detections are summed over the photos, as in the app. With a duplicate checker (the
backend's app.dedup, used by main()), photos that are copies of an earlier photo are
skipped in both rows, again as in the app. If both `photo` and `photos` are given,
`photo` comes first.

Relative paths are resolved against the JSONL file's folder, then the repository root.

Two scores are reported:
  vision pipeline       detections from app.detector.detect(photo)
  ground-truth labels   detections built from the labels file (perfect vision)
The gap between them is the error caused by the detector; what remains in the
ground-truth row is caused by listing extraction and the price table.

Count-only mode (--count-only, or automatically when the backend model is count-only):
ground-truth boxes are pallets without type/grade (a one-class label `0` = pallet; the
classes of 6-class labels are ignored) and are priced at the flat unsorted price, as the
app prices a count-only model's detections.

Stack + block mode (--stack-block, or automatically when the backend model is stack_block):
the detector's stacks and blocks are counted with the server's function (backend/app/stacks.py),
and the label row counts the labelled stacks with the same function (blocks per stack; a
labelled stack without blocks is estimated exactly as the server would); the lot is priced at
the flat unsorted price per pallet. A label file that is not stack + block (a class id above 1,
no block line, or most blocks outside every stack box) is counted as one box per pallet.

Example:
    python ml/eval/eval_pricing.py --data ml/eval/data/lots.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.common import (DATA_DIR, RESULTS_DIR, fmt, image_size, item_to_detection_dict,  # noqa: E402
                         load_image, md_table, read_jsonl, read_yolo_labels, resolve_path, to_dict,
                         write_outputs)
from eval.metrics import price_metrics, relative_error, within_pct  # noqa: E402

TOL = 0.10
NOMINAL_SIZE = (1000, 1000)  # used for label->box conversion when the photo is not available


UNKNOWN_PAIR = ("unknown", "unknown")


def stack_block_vision_count(raw: Any, size: tuple[int, int], settings) -> int:
    from eval import stack_block as sb

    return sb.predicted_counts(sb.normalize_prediction(raw), size, settings)["count"]


def stack_block_label_count(label_path: Path, photo: Path | None, settings) -> int:
    """Labelled stacks + blocks counted with the server's function.

    A label file that is not in the stack + block format (a class id above 1, no block line at
    all, or most "blocks" outside every "stack" box - e.g. one box per pallet or the 6 classes) is
    counted as one box per pallet."""
    from eval import stack_block as sb
    from pallet_classes import BLOCK_ID, STACK_ID

    w, h = image_size(photo) if photo is not None and photo.exists() else NOMINAL_SIZE
    items = read_yolo_labels(label_path, w, h)
    classes = {it["cls"] for it in items}
    if items and (not classes <= {STACK_ID, BLOCK_ID} or BLOCK_ID not in classes):
        return len(items)
    if items:
        lab = sb.label_counts(items)
        if lab["unassigned"] > len(lab["blocks"]) / 2:
            return len(items)
    pred = {"stacks": [(it["box"], 1.0) for it in items if it["cls"] == STACK_ID],
            "blocks": [(it["box"], 1.0) for it in items if it["cls"] == BLOCK_ID]}
    return sb.predicted_counts(pred, (w, h), settings)["count"]


def gt_detections(label_path: Path, photo: Path | None, factory: Callable[[dict], Any],
                  count_only: bool = False) -> list[Any]:
    w, h = image_size(photo) if photo is not None and photo.exists() else NOMINAL_SIZE
    return [factory(item_to_detection_dict(it, i, count_only))
            for i, it in enumerate(read_yolo_labels(label_path, w, h))]


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def lot_files(row: dict, base_dir: Path) -> tuple[list[Path], list[Path]]:
    """(photo paths, label paths) of a lot; legacy single `photo`/`labels` or lists."""
    photos = [resolve_path(p, base_dir) for p in _as_list(row.get("photo")) + _as_list(row.get("photos"))]
    labels = [resolve_path(p, base_dir) for p in _as_list(row.get("labels"))]
    return [p for p in photos if p is not None], [p for p in labels if p is not None]


def backend_dedup() -> Callable[[list[Any]], list[int | None]]:
    """The app's duplicate checker: images -> index of the earlier photo each one copies."""
    from eval.common import _backend_import

    d = _backend_import("app.dedup")
    return lambda images: d.find_duplicates([d.dhash(im) for im in images])


def _suggested(result: Any) -> float | None:
    v = to_dict(result).get("suggested_price")
    return None if v is None else float(v)


def run(rows: list[dict], base_dir: Path, *, detect: Callable | None, extract_listing: Callable,
        price_lot: Callable, detection_factory: Callable[[dict], Any] = lambda d: d, tol: float = TOL,
        dedup: Callable[[list[Any]], list[int | None]] | None = None, log=print,
        count_only: bool = False, stack_block: bool = False, count_settings=None) -> dict:
    """stack_block: `detect` returns detections + stacks (backend detect_raw) and `price_lot`
    receives {("unknown", "unknown"): pallets}."""
    if stack_block and count_settings is None:
        from eval import stack_block as sb

        count_settings = sb.count_settings()
    per_lot, vision_pairs, gt_pairs = [], [], []
    for row in rows:
        lot_id = row.get("id")
        expert = float(row["expert_price"])
        photos, labels = lot_files(row, base_dir)
        rec: dict[str, Any] = {"id": lot_id, "expert_price": expert, "n_photos": len(photos)}
        if photos and labels and len(labels) != len(photos):
            log(f"WARNING: {lot_id}: {len(photos)} photos but {len(labels)} label files; "
                "labels are matched by position")
        duplicates: list[int | None] = [None] * len(photos)
        images: list[Any] | None = None
        if photos and (dedup is not None or detect is not None) and all(p.exists() for p in photos):
            try:
                images = [load_image(p) for p in photos]
                if dedup is not None and len(images) > 1:
                    duplicates = list(dedup(images))
            except Exception as e:
                log(f"WARNING: {lot_id}: cannot read photos ({type(e).__name__}: {e})")
                images = None
        rec["duplicates"] = [i for i, d in enumerate(duplicates) if d is not None]
        try:
            listing = extract_listing(row.get("text", ""))
            rec["listing"] = to_dict(listing)
        except Exception as e:
            log(f"WARNING: {lot_id}: listing extraction failed ({e}); pricing without listing")
            listing, rec["listing_error"] = None, str(e)

        if photos and detect is not None:
            try:
                if images is None:  # a photo is missing or unreadable: report it as a failure
                    images = [load_image(p) for p in photos]
                if stack_block:
                    n = sum(stack_block_vision_count(detect(im), im.size, count_settings)
                            for im, dup in zip(images, duplicates) if dup is None)
                    res = price_lot({UNKNOWN_PAIR: n}, listing)
                    dets = [None] * n
                else:
                    dets = [d for im, dup in zip(images, duplicates) if dup is None for d in detect(im)]
                    res = price_lot(dets, listing)
                rec.update(vision_count=len(dets), vision_price=_suggested(res),
                           vision_verdict=to_dict(res).get("verdict"))
            except Exception as e:
                log(f"WARNING: {lot_id}: vision pipeline failed ({type(e).__name__}: {e})")
                rec.update(vision_count=None, vision_price=None, vision_error=str(e))
            vision_pairs.append((rec["vision_price"], expert))
            rec["vision_rel_error"] = relative_error(rec["vision_price"], expert)
            rec["vision_within"] = rec["vision_price"] is not None and within_pct(rec["vision_price"], expert, tol)

        if labels:
            try:
                dets = []
                n_sb = 0
                for i, lab in enumerate(labels):
                    if i < len(duplicates) and duplicates[i] is not None:
                        continue
                    photo = photos[i] if i < len(photos) else None
                    if stack_block:
                        n_sb += stack_block_label_count(lab, photo, count_settings)
                    else:
                        dets += gt_detections(lab, photo, detection_factory, count_only)
                if stack_block:
                    dets = [None] * n_sb
                    res = price_lot({UNKNOWN_PAIR: n_sb}, listing)
                else:
                    res = price_lot(dets, listing)
                rec.update(gt_count=len(dets), gt_price=_suggested(res))
            except Exception as e:
                log(f"WARNING: {lot_id}: ground-truth pricing failed ({type(e).__name__}: {e})")
                rec.update(gt_count=None, gt_price=None, gt_error=str(e))
            gt_pairs.append((rec["gt_price"], expert))
            rec["gt_rel_error"] = relative_error(rec["gt_price"], expert)
            rec["gt_within"] = rec["gt_price"] is not None and within_pct(rec["gt_price"], expert, tol)
        per_lot.append(rec)
    mode = "stack_block" if stack_block else ("count_only" if count_only else "classified")
    return {"n_lots": len(rows), "tolerance": tol, "mode": mode,
            "vision": price_metrics(vision_pairs, tol), "ground_truth_labels": price_metrics(gt_pairs, tol),
            "per_lot": per_lot}


def to_markdown(m: dict, title: str = "Pricing") -> str:
    key = f"within_{int(round(m['tolerance'] * 100))}pct_rate"
    out = [f"### {title}", ""]
    if m.get("data"):
        out += [f"Data: `{m['data']}`, lots: {m['n_lots']}", ""]
    if m.get("mode") == "count_only":
        out += ["Mode: **count-only** - every pallet (detected or labelled) is priced at the flat unsorted price.", ""]
    elif m.get("mode") == "stack_block":
        out += ["Mode: **stack_block** - pallets = edge blocks per stack (server counting, estimates for stacks "
                "without blocks), priced at the flat unsorted price.", ""]
    rows = []
    for label, k in (("Photo -> detector -> price", "vision"), ("Ground-truth labels -> price", "ground_truth_labels")):
        s = m[k]
        rows.append([label, s["n_lots"], fmt(s[key], pct=True),
                     fmt(s["median_abs_pct_error"], digits=1) + ("%" if s["median_abs_pct_error"] is not None else ""),
                     fmt(s["mean_signed_pct_error"], digits=1) + ("%" if s["mean_signed_pct_error"] is not None else "")])
    out.append(md_table(["Pipeline", "Lots", f"Within +-{int(round(m['tolerance'] * 100))}% of expert",
                         "Median abs % error", "Mean signed % error"], rows))
    lot_rows = [[r["id"], fmt(r.get("n_photos")) + (f" ({len(r['duplicates'])} dup.)" if r.get("duplicates") else ""),
                 fmt(r["expert_price"], digits=0), fmt(r.get("vision_price"), digits=0),
                 fmt(r.get("gt_price"), digits=0), fmt(r.get("vision_count")), fmt(r.get("gt_count"))]
                for r in m["per_lot"]]
    out += ["", md_table(["Lot", "Photos", "Expert", "Suggested (vision)", "Suggested (GT labels)",
                          "Count (vision)", "Count (GT)"], lot_rows)]
    return "\n".join(out)


def default_data_path() -> Path:
    real = DATA_DIR / "lots.jsonl"
    return real if real.exists() else DATA_DIR / "lots.example.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None,
                    help="JSONL file (default: eval/data/lots.jsonl, else lots.example.jsonl)")
    ap.add_argument("--no-vision", action="store_true", help="only price from ground-truth labels (no detector)")
    ap.add_argument("--allow-mock", action="store_true", help="score the backend even if it runs the MOCK detector")
    ap.add_argument("--tolerance", type=float, default=TOL)
    ap.add_argument("--count-only", action="store_true",
                    help="price label boxes as unsorted pallets (auto when the backend model is count-only)")
    ap.add_argument("--stack-block", action="store_true",
                    help="count stacks + edge blocks (auto when the backend model is stack_block)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    a = ap.parse_args(argv)
    data = (a.data or default_data_path()).resolve()
    from eval.common import (backend_detect, backend_detect_raw, backend_detection_factory,
                             backend_extract_listing, backend_model_mode, backend_price_lot)

    model_mode = backend_model_mode()
    stack_block = a.stack_block or model_mode == "stack_block"
    detect = None if a.no_vision else (backend_detect_raw if stack_block else backend_detect)(a.allow_mock)
    count_only = a.count_only or model_mode == "count_only"
    metrics = run(read_jsonl(data), data.parent, detect=detect,
                  extract_listing=backend_extract_listing(), price_lot=backend_price_lot(),
                  detection_factory=backend_detection_factory(), tol=a.tolerance, dedup=backend_dedup(),
                  count_only=count_only, stack_block=stack_block)
    metrics["data"] = str(data)
    md = to_markdown(metrics)
    write_outputs(metrics, md, a.out_dir / "pricing.json", a.out_dir / "pricing.md")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
