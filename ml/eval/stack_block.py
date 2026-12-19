"""Scoring of a stack + edge-block model (backend model_mode "stack_block").

Pallets per photo are counted with the SERVER's own function (backend/app/stacks.py:
count_photo), from the predicted stack and block boxes; the labels are turned into counts
the same way (the labelled edge of each stack grouped into layers: two blocks side by side per
layer = short face / corner, one block per layer = long face, 2 x layers - 1). The number of
labelled blocks is therefore NOT the pallet count (a stack of 25 seen from the long side has 13).
Labelled blocks are taken as exact: no size / number / coverage thresholds (`label_settings`).
A labelled stack without blocks (far/small stack) cannot be counted from the labels: such photos
are "not countable from labels" and are only scored against trader counts (counts.csv), which
are the ground truth for counts.

Prediction shape per photo (from the backend, or a predictions file, see ml/README.md):
    {"stacks": [{"box": {x1,y1,x2,y2}, "confidence": 0.9}, ...],
     "detections": [<block detections, Detection schema>, ...]}
A plain list of detections (another kind of model) is scored as "count = number of boxes".
"""
from __future__ import annotations

import dataclasses
from typing import Any

from eval.common import _backend_import, to_dict
from eval.metrics import counting_by_bucket, counting_metrics, match_boxes
from pallet_classes import BLOCK_ID, STACK_ID

METHODS = ("blocks", "pairs", "height", "default")
# How a photo was counted: the least reliable method among its stacks.
PHOTO_METHODS = ("all blocks", "some from the long side", "some by height", "some assumed full")
# Longer side of the photo in pixels.
RESOLUTION_BUCKETS = ("<1600 px", "1600-3000 px", ">3000 px")


def resolution_bucket(width: int, height: int) -> str:
    m = max(width, height)
    return RESOLUTION_BUCKETS[0] if m < 1600 else (RESOLUTION_BUCKETS[1] if m <= 3000 else RESOLUTION_BUCKETS[2])


def stacks_module():
    """backend/app/stacks.py (pure Python; importable without the backend's dependencies)."""
    return _backend_import("app.stacks")


def count_settings():
    """The server's settings: full_stack_size from prices.yaml, min blocks / size from env."""
    st = stacks_module()
    cfg = _backend_import("app.config")
    try:
        pricing = _backend_import("app.pricing")
        full = pricing.full_stack_size(pricing.load_price_table())
    except (SystemExit, Exception):  # pricing deps missing or table invalid: the code default
        full = st.DEFAULT_FULL_STACK_SIZE
    return st.CountSettings(full_stack_size=full, min_blocks=cfg.min_stack_blocks(),
                            min_block_size=cfg.min_block_size(), min_block_coverage=cfg.min_block_coverage())


def label_settings(base=None):
    """Settings for counting LABELS: every labelled block is exact, so the reliability thresholds
    (min blocks, block size, height coverage) are off; full_stack_size is kept from `base`."""
    st = stacks_module()
    return dataclasses.replace(base or st.CountSettings(), min_blocks=1, min_block_size=0.0, min_block_coverage=0.0)


def _box(b: Any) -> tuple[float, float, float, float]:
    if isinstance(b, (list, tuple)):
        return tuple(float(v) for v in b[:4])
    d = to_dict(b)
    return (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))


def normalize_prediction(pred: Any) -> dict:
    """{"stacks": [(box, conf)] | None, "blocks": [(box, conf)]} from a backend RawDetections
    object, an API/predictions dict with stacks, or a plain list of detections (stacks None)."""
    if isinstance(pred, list):
        return {"stacks": None, "blocks": [(_box(to_dict(d)["box"]), float(to_dict(d).get("confidence") or 1.0))
                                           for d in pred]}
    d = pred if isinstance(pred, dict) else to_dict(pred)
    stacks = d.get("stacks")
    blocks = [(_box(to_dict(x)["box"]), float(to_dict(x).get("confidence") or 1.0)) for x in d.get("detections") or []]
    if stacks is None:
        return {"stacks": None, "blocks": blocks}
    out = []
    for s in stacks:
        if isinstance(s, (list, tuple)) and len(s) == 2 and not isinstance(s[0], (int, float)):
            out.append((_box(s[0]), float(s[1])))  # backend RawDetections: (Box, confidence)
            continue
        s = to_dict(s)
        if s.get("box") is None:  # the API's unassigned pseudo-entry
            continue
        out.append((_box(s["box"]), float(s.get("confidence") if s.get("confidence") is not None else 1.0)))
    return {"stacks": out, "blocks": blocks}


def predicted_counts(pred: dict, size: tuple[int, int], settings, min_conf: float = 0.0) -> dict:
    """Server counting of one prediction: {"count", "stacks": [StackCount], "photo_method"}."""
    blocks = [b for b, c in pred["blocks"] if c >= min_conf]
    if pred["stacks"] is None:
        return {"count": len(blocks), "stacks": [], "photo_method": None}
    stacks = [(b, c) for b, c in pred["stacks"] if c >= min_conf]
    counted = stacks_module().count_photo([b for b, _ in stacks], blocks, size, settings,
                                          stack_confidences=[c for _, c in stacks])
    return {"count": sum(s.count for s in counted), "stacks": counted, "photo_method": photo_method(counted)}


def photo_method(counted) -> str:
    methods = {s.method for s in counted if not s.unassigned}
    if "default" in methods:
        return PHOTO_METHODS[3]
    if "height" in methods:
        return PHOTO_METHODS[2]
    if "pairs" in methods:
        return PHOTO_METHODS[1]
    return PHOTO_METHODS[0]


def label_counts(items: list[dict], size: tuple[int, int] = (1, 1), settings=None) -> dict:
    """Counts from stack_block labels with the server's count_photo (``label_settings``).

    blocks_per_stack: labelled blocks whose centre is in each stack box (assigned like the server);
    counts_per_stack: pallets of each stack read from its labelled edge (None for a stack without
    blocks); unassigned: blocks in no stack box; count: the photo's pallets (stacks + a column of
    blocks outside every stack), None when a labelled stack has no blocks; label_count: the same
    sum with such stacks estimated as the server would (height / default)."""
    st = stacks_module()
    stacks = [it["box"] for it in items if it["cls"] == STACK_ID]
    blocks = [it["box"] for it in items if it["cls"] == BLOCK_ID]
    per, loose = st.assign_blocks(stacks, blocks)
    counted = st.count_photo(stacks, blocks, size, label_settings(settings))
    own = [c for c in counted if not c.unassigned]
    per_stack = [c.count if c.method in st.BLOCK_METHODS else None for c in own]
    countable = all(n is not None for n in per_stack)
    total = sum(c.count for c in counted)
    return {"stacks": stacks, "blocks": blocks, "blocks_per_stack": [len(p) for p in per],
            "counts_per_stack": per_stack, "methods_per_stack": [c.method for c in own],
            "unassigned": len(loose), "label_count": total, "count": total if countable else None}


def _per_stack_errors(entries: list[dict], iou_thr: float) -> dict:
    """Predicted stacks matched to labelled stacks (IoU); error per counting method, only for
    labelled stacks that have blocks."""
    errs: dict[str, list[tuple[int, int]]] = {m: [] for m in METHODS}
    for e in entries:
        if e["gt"] is None or e["pred_counts"]["photo_method"] is None:
            continue
        lab = e["label"]
        counted = [s for s in e["pred_counts"]["stacks"] if not s.unassigned]
        matches, _, _ = match_boxes(lab["stacks"], [s.box for s in counted], iou_thr)
        for i, j, _ in matches:
            if lab["counts_per_stack"][i] is not None:
                errs[counted[j].method].append((lab["counts_per_stack"][i], counted[j].count))
    return {m: counting_metrics([g for g, _ in v], [p for _, p in v]) for m, v in errs.items()}


def _breakdown(rows: list[tuple[str, int, int]], keys) -> dict:
    return {k: counting_metrics([g for kk, g, _ in rows if kk == k], [p for kk, _, p in rows if kk == k]) for k in keys}


def _box_metrics(entries: list[dict], cls: int, iou_thr: float) -> dict:
    n_gt = n_pred = n_match = 0
    for e in entries:
        if e["gt"] is None:
            continue
        gt = [it["box"] for it in e["gt"] if it["cls"] == cls]
        if cls == STACK_ID:
            pr = [b for b, _ in (e["pred"]["stacks"] or [])]
        else:
            pr = [b for b, _ in e["pred"]["blocks"]]
        m, _, _ = match_boxes(gt, pr, iou_thr)
        n_gt, n_pred, n_match = n_gt + len(gt), n_pred + len(pr), n_match + len(m)
    return {"gt": n_gt, "pred": n_pred, "matched": n_match, "missed": n_gt - n_match, "extra": n_pred - n_match,
            "recall": n_match / n_gt if n_gt else None, "precision": n_match / n_pred if n_pred else None}


def score(entries: list[dict], iou_thr: float = 0.5, counts_given: bool = False) -> dict:
    """entries: {"image", "size", "gt" (items or None), "pred" (normalized), "pred_counts", "trader"}."""
    for e in entries:
        e["label"] = label_counts(e["gt"], e["size"]) if e["gt"] is not None else None
    labelled = [e for e in entries if e["label"] is not None and e["label"]["count"] is not None]
    not_countable = [e["image"].name for e in entries if e["label"] is not None and e["label"]["count"] is None]
    g = [e["label"]["count"] for e in labelled]
    p = [e["pred_counts"]["count"] for e in labelled]
    m: dict = {
        "mode": "stack_block",
        "iou_threshold": iou_thr,
        "counting": counting_metrics(g, p),
        "counting_by_stack_size": counting_by_bucket(g, p),
        "counting_by_method": _breakdown([(e["pred_counts"]["photo_method"] or "boxes", e["label"]["count"],
                                           e["pred_counts"]["count"]) for e in labelled], PHOTO_METHODS + ("boxes",)),
        "counting_by_resolution": _breakdown([(resolution_bucket(*e["size"]), e["label"]["count"],
                                               e["pred_counts"]["count"]) for e in labelled], RESOLUTION_BUCKETS),
        "per_stack_by_method": _per_stack_errors(entries, iou_thr),
        "boxes": {"stack": _box_metrics(entries, STACK_ID, iou_thr), "block": _box_metrics(entries, BLOCK_ID, iou_thr)},
        "not_countable_from_labels": not_countable,
        "per_image": [{"image": e["image"].name, "label": None if e["label"] is None else e["label"]["count"],
                       "pred": e["pred_counts"]["count"], "method": e["pred_counts"]["photo_method"],
                       "stacks": [{"count": s.count, "method": s.method, **({"unassigned": True} if s.unassigned else {})}
                                  for s in e["pred_counts"]["stacks"]],
                       **({"trader": e["trader"]} if counts_given else {})} for e in entries],
    }
    if counts_given:
        scored = [e for e in entries if e["trader"] is not None]
        tc, pc = [e["trader"] for e in scored], [e["pred_counts"]["count"] for e in scored]
        m["vs_trader_counts"] = {
            "counting": counting_metrics(tc, pc),
            "counting_by_stack_size": counting_by_bucket(tc, pc),
            "counting_by_method": _breakdown([(e["pred_counts"]["photo_method"] or "boxes", e["trader"],
                                               e["pred_counts"]["count"]) for e in scored], PHOTO_METHODS + ("boxes",)),
            "counting_by_resolution": _breakdown([(resolution_bucket(*e["size"]), e["trader"], e["pred_counts"]["count"])
                                                  for e in scored], RESOLUTION_BUCKETS),
            "missing": [e["image"].name for e in entries if e["trader"] is None],
        }
    return m


def _fmt(v, pct=False, digits=2):
    from eval.common import fmt

    return fmt(v, pct=pct, digits=digits)


def _rows(by: dict, keys) -> list[list]:
    return [[k, by[k]["n_images"], _fmt(by[k]["mae"]), _fmt(by[k]["exact_rate"], pct=True),
             _fmt(by[k]["within_1_rate"], pct=True), _fmt(by[k]["within_10pct_rate"], pct=True), _fmt(by[k]["bias"])]
            for k in keys if by.get(k) and by[k]["n_images"]]


HEAD = ["Photos", "MAE", "Exact", "Within +-1", "Within +-10%", "Bias"]


def to_markdown(m: dict, title: str) -> str:
    from eval.common import md_table
    from pallet_classes import COUNT_BUCKETS

    out = [f"### {title}", ""]
    if m.get("source"):
        out += [f"Source: `{m['source']}`, IoU >= {m['iou_threshold']}", ""]
    out += ["Mode: **stack_block** (pallets from the edge blocks of each stack, counted with the server's function"
            + (f"; {m['mode_reason']}" if m.get("mode_reason") else "") + ")", ""]

    def counting_section(sec: dict, what: str) -> list[str]:
        c = sec["counting"]
        lines = [md_table(["Metric", "Value"], [
            ["Photos scored", c["n_images"]], ["Count MAE (pallets / photo)", _fmt(c["mae"])],
            ["Exact count rate", _fmt(c["exact_rate"], pct=True)], ["Within +-1", _fmt(c["within_1_rate"], pct=True)],
            ["Within +-10%", _fmt(c["within_10pct_rate"], pct=True)], ["Bias (pred - true)", _fmt(c["bias"])]]), ""]
        lines += [f"By how the photo was counted ({what}):", "",
                  md_table(["Photo counted"] + HEAD, _rows(sec["counting_by_method"], PHOTO_METHODS + ("boxes",))), ""]
        lines += [f"By {what} per photo:", "",
                  md_table(["True pallets"] + HEAD, _rows(sec["counting_by_stack_size"], COUNT_BUCKETS)), ""]
        lines += ["By photo resolution (longer side):", "",
                  md_table(["Resolution"] + HEAD, _rows(sec["counting_by_resolution"], RESOLUTION_BUCKETS))]
        return lines

    out += ["#### Counting vs labels (labelled edges counted like the server)", ""] + counting_section(m, "labelled pallets")
    if m["not_countable_from_labels"]:
        shown = ", ".join(m["not_countable_from_labels"][:10])
        out += ["", f"Not countable from labels (a labelled stack has no blocks; needs counts.csv): "
                    f"{len(m['not_countable_from_labels'])} photo(s): {shown}"]
    ps = m["per_stack_by_method"]
    out += ["", "Per stack, predicted stacks matched to labelled stacks with blocks (label count from the "
                "labelled edge):", "",
            md_table(["Method"] + ["Stacks", "MAE", "Exact", "Within +-1", "Within +-10%", "Bias"], _rows(ps, METHODS))]
    b = m["boxes"]
    out += ["", md_table(["Boxes", "GT", "Pred", "Matched", "Recall", "Precision"],
                         [[k, b[k]["gt"], b[k]["pred"], b[k]["matched"], _fmt(b[k]["recall"], pct=True),
                           _fmt(b[k]["precision"], pct=True)] for k in ("stack", "block")])]
    t = m.get("vs_trader_counts")
    if t:
        out += ["", "#### Counting vs trader counts (counts.csv)", ""] + counting_section(t, "trader pallets")
        if t["missing"]:
            out += ["", f"No trader count: {', '.join(t['missing'][:10])}" + (" ..." if len(t["missing"]) > 10 else "")]
    if m.get("coverage", {}).get("missing"):
        out += ["", f"Note: {len(m['coverage']['missing'])} test photo(s) had no entry in the predictions file "
                    "and were scored as zero."]
    return "\n".join(out)
