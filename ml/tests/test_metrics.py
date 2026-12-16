import math

import pytest

from eval.metrics import (classification_metrics, confusion_matrix, counting_metrics, evaluate_detections, iou,
                          match_boxes, price_metrics, relative_error, within_pct)
from pallet_classes import CLASS_NAMES, class_to_type_grade, type_grade_to_class


def test_class_helpers_roundtrip():
    for i, name in enumerate(CLASS_NAMES):
        t, g = class_to_type_grade(i)
        assert f"{t}_{g}" == name
        assert type_grade_to_class(t, g) == i
    with pytest.raises(ValueError):
        type_grade_to_class("euro", "grade_3")


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (10, 10, 20, 20)) == 0.0
    # half overlap: inter 50, union 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_match_greedy_prefers_highest_iou():
    gt = [(0, 0, 10, 10), (0, 10, 10, 20)]
    pred = [(0, 9, 10, 19), (0, 0, 10, 10), (50, 50, 60, 60)]
    matches, missed, extra = match_boxes(gt, pred, 0.5)
    assert [(i, j) for i, j, _ in matches] == [(0, 1), (1, 0)]
    assert missed == []
    assert extra == [2]


def test_match_threshold_and_one_to_one():
    gt = [(0, 0, 10, 10)]
    pred = [(0, 0, 10, 10), (0, 0, 10, 10)]
    matches, missed, extra = match_boxes(gt, pred, 0.5)
    assert len(matches) == 1 and extra == [1] and missed == []
    matches, missed, extra = match_boxes(gt, [(6, 0, 16, 10)], 0.5)  # IoU 0.25
    assert matches == [] and missed == [0] and extra == [0]


def test_match_empty():
    assert match_boxes([], [], 0.5) == ([], [], [])
    assert match_boxes([(0, 0, 1, 1)], [], 0.5) == ([], [0], [])


def test_counting_metrics():
    m = counting_metrics([10, 5, 8, 0], [9, 5, 10, 1])
    assert m["mae"] == pytest.approx((1 + 0 + 2 + 1) / 4)
    assert m["exact_rate"] == pytest.approx(0.25)
    assert m["bias"] == pytest.approx((-1 + 0 + 2 + 1) / 4)
    assert m["within_1_rate"] == pytest.approx(0.75)
    assert m["mape"] == pytest.approx((0.1 + 0 + 0.25) / 3)
    assert counting_metrics([], [])["mae"] is None
    with pytest.raises(ValueError):
        counting_metrics([1], [1, 2])


def test_classification_metrics():
    # (gt, pred): euro_g1->euro_g1 ok; euro_g1->euro_g2 type ok grade wrong;
    # euro_g1->std_g1 type wrong grade ok; std_repair->euro_g2 both wrong
    pairs = [(0, 0), (0, 1), (0, 3), (5, 1)]
    m = classification_metrics(pairs)
    assert m["n_matched"] == 4
    assert m["type_accuracy"] == pytest.approx(2 / 4)
    assert m["grade_accuracy"] == pytest.approx(2 / 4)
    assert m["joint_accuracy"] == pytest.approx(1 / 4)
    assert m["per_class_recall"]["euro_grade_1"] == pytest.approx(1 / 3)
    assert m["per_class_recall"]["standard_grade_2"] is None
    assert classification_metrics([])["joint_accuracy"] is None


def test_confusion_matrix():
    cm = confusion_matrix([(0, 0), (0, 1), (5, 5), (5, 5), (2, 4)])
    assert len(cm) == 6 and all(len(r) == 6 for r in cm)
    assert cm[0][0] == 1 and cm[0][1] == 1 and cm[5][5] == 2 and cm[2][4] == 1
    assert sum(map(sum, cm)) == 5


def test_evaluate_detections_end_to_end():
    img1_gt = [{"box": (0, 0, 10, 10), "cls": 0}, {"box": (0, 10, 10, 20), "cls": 3}]
    img1_pred = [{"box": (0, 0, 10, 10), "cls": 0}, {"box": (0, 10, 10, 20), "cls": 4},
                 {"box": (100, 100, 110, 110), "cls": 2}]
    img2_gt = [{"box": (0, 0, 10, 10), "cls": 5}]
    img2_pred = []
    m = evaluate_detections([(img1_gt, img1_pred), (img2_gt, img2_pred)], 0.5)
    assert m["counting"]["mae"] == pytest.approx(1.0)
    assert m["counting"]["bias"] == pytest.approx(0.0)
    b = m["boxes"]
    assert (b["gt"], b["pred"], b["matched"], b["missed"], b["extra"]) == (3, 3, 2, 1, 1)
    assert b["missed_per_class"]["standard_needs_repair"] == 1
    assert b["extra_per_class"]["euro_needs_repair"] == 1
    k = m["classification"]
    assert k["type_accuracy"] == 1.0 and k["grade_accuracy"] == 0.5 and k["joint_accuracy"] == 0.5
    assert m["confusion_matrix"]["matrix"][3][4] == 1


def test_price_within_and_errors():
    assert within_pct(110, 100, 0.10)
    assert within_pct(90, 100, 0.10)
    assert not within_pct(111, 100, 0.10)
    assert not within_pct(None, 100, 0.10)
    assert within_pct(None, None, 0.01)
    assert within_pct(100.9, 100, 0.01) and not within_pct(101.1, 100, 0.01)
    assert relative_error(120, 100) == pytest.approx(0.2)
    assert relative_error(None, 100) is None


def test_price_metrics():
    m = price_metrics([(105, 100), (130, 100), (None, 100), (95, 100)], 0.10)
    assert m["n_lots"] == 4 and m["n_priced"] == 3
    assert m["within_10pct_rate"] == pytest.approx(2 / 4)
    assert m["median_abs_pct_error"] == pytest.approx(5.0)
    assert m["mean_signed_pct_error"] == pytest.approx((5 + 30 - 5) / 3)
    empty = price_metrics([], 0.10)
    assert empty["within_10pct_rate"] is None and empty["median_abs_pct_error"] is None
    assert not math.isnan(m["mean_abs_pct_error"])
