"""Pure metric functions for PalletScan evaluation (no I/O, no ML deps).

Boxes are (x1, y1, x2, y2) tuples in absolute pixels. Labelled items are dicts
with at least {"box": (x1, y1, x2, y2), "cls": int}; "cls" is the 6-class index
from pallet_classes.CLASS_NAMES (ignored, and may be None, in count-only mode).
"""
from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence

import numpy as np

from pallet_classes import CLASS_NAMES, COUNT_BUCKETS, NUM_CLASSES, class_to_type_grade, count_bucket

Box = Sequence[float]
NOT_APPLICABLE = "n/a (count-only)"


# --------------------------------------------------------------------------- #
# Geometry and matching
# --------------------------------------------------------------------------- #
def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(gt: Sequence[Box], pred: Sequence[Box]) -> np.ndarray:
    m = np.zeros((len(gt), len(pred)), dtype=float)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            m[i, j] = iou(g, p)
    return m


def match_boxes(gt: Sequence[Box], pred: Sequence[Box], iou_thr: float = 0.5
                ) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Class-agnostic greedy one-to-one matching.

    All (gt, pred) pairs with IoU >= iou_thr are sorted by IoU (descending) and
    accepted greedily. Returns (matches [(gt_idx, pred_idx, iou)], unmatched gt
    indices = missed, unmatched pred indices = extra).
    """
    m = iou_matrix(gt, pred)
    pairs = [(m[i, j], i, j) for i in range(len(gt)) for j in range(len(pred)) if m[i, j] >= iou_thr]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g, used_p, matches = set(), set(), []
    for v, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matches.append((i, j, float(v)))
    matches.sort()
    missed = [i for i in range(len(gt)) if i not in used_g]
    extra = [j for j in range(len(pred)) if j not in used_p]
    return matches, missed, extra


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def counting_metrics(gt_counts: Sequence[int], pred_counts: Sequence[int]) -> dict:
    """Per-photo pallet counting: MAE, exact-count rate, bias (mean pred - gt)."""
    if len(gt_counts) != len(pred_counts):
        raise ValueError("gt_counts and pred_counts must have the same length")
    n = len(gt_counts)
    if n == 0:
        return {"n_images": 0, "mae": None, "exact_rate": None, "within_1_rate": None, "within_10pct_rate": None,
                "bias": None, "mape": None}
    diffs = [p - g for g, p in zip(gt_counts, pred_counts)]
    pct = [abs(d) / g for d, g in zip(diffs, gt_counts) if g > 0]
    return {
        "n_images": n,
        "mae": sum(abs(d) for d in diffs) / n,
        "exact_rate": sum(d == 0 for d in diffs) / n,
        "within_1_rate": sum(abs(d) <= 1 for d in diffs) / n,
        "within_10pct_rate": sum(abs(d) <= 0.1 * g + 1e-9 for d, g in zip(diffs, gt_counts)) / n,
        "bias": sum(diffs) / n,
        "mape": (sum(pct) / len(pct)) if pct else None,
    }


def counting_by_bucket(gt_counts: Sequence[int], pred_counts: Sequence[int]) -> dict:
    """counting_metrics per ground-truth stack size bucket (<=10, 11-20, >20 pallets per photo)."""
    out = {}
    for b in COUNT_BUCKETS:
        idx = [i for i, g in enumerate(gt_counts) if count_bucket(g) == b]
        out[b] = counting_metrics([gt_counts[i] for i in idx], [pred_counts[i] for i in idx])
    return out


# --------------------------------------------------------------------------- #
# Classification over matched pairs
# --------------------------------------------------------------------------- #
def confusion_matrix(pairs: Iterable[tuple[int, int]], n: int = NUM_CLASSES) -> list[list[int]]:
    """pairs of (gt_cls, pred_cls) -> n x n matrix, rows = ground truth, cols = prediction."""
    cm = [[0] * n for _ in range(n)]
    for g, p in pairs:
        cm[g][p] += 1
    return cm


def classification_metrics(pairs: Sequence[tuple[int, int]]) -> dict:
    """Type, grade and joint (6-class) accuracy over matched (gt_cls, pred_cls) pairs."""
    n = len(pairs)
    if n == 0:
        return {"n_matched": 0, "type_accuracy": None, "grade_accuracy": None, "joint_accuracy": None,
                "per_class_recall": {c: None for c in CLASS_NAMES}}
    type_ok = grade_ok = joint_ok = 0
    per_cls_tot = [0] * NUM_CLASSES
    per_cls_ok = [0] * NUM_CLASSES
    for g, p in pairs:
        gt_t, gt_g = class_to_type_grade(g)
        pr_t, pr_g = class_to_type_grade(p)
        type_ok += gt_t == pr_t
        grade_ok += gt_g == pr_g
        joint_ok += g == p
        per_cls_tot[g] += 1
        per_cls_ok[g] += g == p
    return {
        "n_matched": n,
        "type_accuracy": type_ok / n,
        "grade_accuracy": grade_ok / n,
        "joint_accuracy": joint_ok / n,
        "per_class_recall": {CLASS_NAMES[c]: (per_cls_ok[c] / per_cls_tot[c] if per_cls_tot[c] else None)
                             for c in range(NUM_CLASSES)},
    }


def evaluate_detections(images: Sequence[tuple[list[dict], list[dict]]], iou_thr: float = 0.5,
                        count_only: bool = False) -> dict:
    """Full detection report.

    `images` is a list of (ground_truth_items, predicted_items) per photo; each
    item is {"box": (x1, y1, x2, y2), "cls": int}. With count_only, classes are
    ignored: counting and class-agnostic box metrics only; type/grade accuracy and
    the confusion matrix are reported as "n/a (count-only)".
    """
    gt_counts, pred_counts, pairs = [], [], []
    missed = extra = 0
    missed_per_cls = [0] * NUM_CLASSES
    extra_per_cls = [0] * NUM_CLASSES
    ious = []
    for gt, pred in images:
        gt_counts.append(len(gt))
        pred_counts.append(len(pred))
        matches, miss, ext = match_boxes([g["box"] for g in gt], [p["box"] for p in pred], iou_thr)
        for i, j, v in matches:
            pairs.append((gt[i].get("cls"), pred[j].get("cls")))
            ious.append(v)
        missed += len(miss)
        extra += len(ext)
        if count_only:
            continue
        for i in miss:
            missed_per_cls[gt[i]["cls"]] += 1
        for j in ext:
            extra_per_cls[pred[j]["cls"]] += 1
    n_gt, n_pred = sum(gt_counts), sum(pred_counts)
    boxes = {
        "gt": n_gt, "pred": n_pred, "matched": len(pairs), "missed": missed, "extra": extra,
        "recall": len(pairs) / n_gt if n_gt else None,
        "precision": len(pairs) / n_pred if n_pred else None,
        "mean_iou_matched": sum(ious) / len(ious) if ious else None,
    }
    if count_only:
        return {
            "mode": "count_only",
            "iou_threshold": iou_thr,
            "counting": counting_metrics(gt_counts, pred_counts),
            "counting_by_stack_size": counting_by_bucket(gt_counts, pred_counts),
            "boxes": boxes,
            "classification": NOT_APPLICABLE,
            "confusion_matrix": NOT_APPLICABLE,
        }
    return {
        "mode": "classified",
        "iou_threshold": iou_thr,
        "counting": counting_metrics(gt_counts, pred_counts),
        "counting_by_stack_size": counting_by_bucket(gt_counts, pred_counts),
        "boxes": {**boxes,
                  "missed_per_class": dict(zip(CLASS_NAMES, missed_per_cls)),
                  "extra_per_class": dict(zip(CLASS_NAMES, extra_per_cls))},
        "classification": classification_metrics(pairs),
        "confusion_matrix": {"labels": CLASS_NAMES, "rows": "ground truth", "cols": "prediction",
                             "matrix": confusion_matrix(pairs)},
    }


# --------------------------------------------------------------------------- #
# Prices and listing fields
# --------------------------------------------------------------------------- #
def relative_error(pred: float | None, ref: float | None) -> float | None:
    if pred is None or ref is None or ref == 0:
        return None
    return (pred - ref) / ref


def within_pct(pred: float | None, ref: float | None, pct: float) -> bool:
    """True when |pred - ref| <= pct * |ref| (pct=0.10 for +-10%). None-safe."""
    if pred is None or ref is None:
        return pred is None and ref is None
    if ref == 0:
        return pred == 0
    return abs(pred - ref) <= pct * abs(ref) + 1e-9


def price_metrics(pairs: Sequence[tuple[float | None, float]], tol: float = 0.10) -> dict:
    """pairs of (suggested_price, expert_price). Missing suggestions count as failures."""
    n = len(pairs)
    errs = [relative_error(p, e) for p, e in pairs]
    valid = [abs(x) for x in errs if x is not None and not math.isnan(x)]
    signed = [x for x in errs if x is not None and not math.isnan(x)]
    return {
        "n_lots": n,
        "n_priced": len(valid),
        f"within_{int(round(tol * 100))}pct_rate": (sum(p is not None and within_pct(p, e, tol) for p, e in pairs) / n)
        if n else None,
        "median_abs_pct_error": 100 * statistics.median(valid) if valid else None,
        "mean_abs_pct_error": 100 * sum(valid) / len(valid) if valid else None,
        "mean_signed_pct_error": 100 * sum(signed) / len(signed) if signed else None,
    }
