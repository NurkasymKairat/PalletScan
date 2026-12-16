import pytest

from app.pricing import load_price_table, price_lot, summarize
from app.schemas import Listing

from .conftest import dets

TABLE = {
    "currency": "KZT",
    "prices": {
        "euro": {"grade_1": 3000, "grade_2": 2000, "needs_repair": 1000},
        "standard": {"grade_1": 2500, "grade_2": 1500, "needs_repair": 500},
    },
    "settings": {
        "verdict": {"good_deal_max_pct": 0, "fair_max_pct": 15},
        "quantity_tolerance_abs": 2,
        "quantity_tolerance_pct": 10,
    },
}


def test_default_table_loads_and_is_complete():
    table = load_price_table()
    assert table["currency"] == "KZT"
    for t in ("euro", "standard"):
        for g in ("grade_1", "grade_2", "needs_repair"):
            assert table["prices"][t][g] > 0
    assert "verdict" in table["settings"]


def test_load_price_table_rejects_incomplete(tmp_path):
    bad = tmp_path / "p.yaml"
    bad.write_text("prices:\n  euro:\n    grade_1: 100\n")
    with pytest.raises(ValueError):
        load_price_table(str(bad))


def test_no_listing():
    d = dets({("euro", "grade_1"): 8, ("standard", "grade_2"): 4})
    r = price_lot(d, None, TABLE)
    assert r.suggested_price == 8 * 3000 + 4 * 1500
    assert r.price_per_pallet_avg == pytest.approx(30000 / 12, abs=0.01)
    assert r.seller_price is None
    assert r.difference_pct is None
    assert r.verdict == "unknown"
    assert r.quantity_mismatch is False
    assert r.notes == []


def test_summary_order_and_subtotals():
    d = dets({("standard", "needs_repair"): 1, ("euro", "grade_1"): 2})
    s = summarize(d, TABLE)
    assert s.total == 3
    assert [(c.type, c.grade) for c in s.by_class] == [("euro", "grade_1"), ("standard", "needs_repair")]
    assert s.by_class[0].subtotal == 6000


@pytest.mark.parametrize(
    "seller, verdict, pct",
    [(9000, "good_deal", -10.0), (10000, "good_deal", 0.0), (11000, "fair", 10.0), (12000, "overpriced", 20.0)],
)
def test_verdicts(seller, verdict, pct):
    d = dets({("euro", "grade_2"): 5})  # 10000
    r = price_lot(d, Listing(claimed_quantity=5, seller_price=seller, currency="KZT"), TABLE)
    assert r.suggested_price == 10000
    assert r.difference_pct == pct
    assert r.verdict == verdict
    assert r.quantity_mismatch is False


def test_quantity_mismatch_claimed_more_adds_extrapolation_note():
    d = dets({("euro", "grade_1"): 10})  # 30000, avg 3000
    r = price_lot(d, Listing(claimed_quantity=20, seller_price=50000, currency="KZT"), TABLE)
    assert r.quantity_mismatch is True
    # Not silently scaled: suggested price is for detected pallets.
    assert r.suggested_price == 30000
    joined = " ".join(r.notes)
    assert "claims 20" in joined
    assert "60 000 KZT" in joined  # extrapolated 20 x 3000
    assert r.difference_pct == pytest.approx(66.7)


def test_quantity_within_tolerance_is_not_mismatch():
    d = dets({("euro", "grade_1"): 10})
    r = price_lot(d, Listing(claimed_quantity=12), TABLE)
    assert r.quantity_mismatch is False
    assert "No seller price found in the listing." in r.notes


def test_quantity_mismatch_claimed_fewer_has_no_extrapolation():
    d = dets({("euro", "grade_1"): 30})
    r = price_lot(d, Listing(claimed_quantity=10), TABLE)
    assert r.quantity_mismatch is True
    assert not any("Extrapolated" in n for n in r.notes)


def test_no_detections():
    r = price_lot([], Listing(claimed_quantity=10, seller_price=20000, currency="KZT"), TABLE)
    assert r.suggested_price == 0
    assert r.price_per_pallet_avg is None
    assert r.verdict == "unknown"
    assert r.difference_pct is None
    assert r.quantity_mismatch is True


def test_foreign_currency_not_compared():
    d = dets({("euro", "grade_1"): 2})
    r = price_lot(d, Listing(seller_price=100, currency="USD"), TABLE)
    assert r.verdict == "unknown"
    assert r.difference_pct is None


def test_deterministic():
    d = dets({("euro", "grade_1"): 3, ("standard", "grade_1"): 2})
    lst = Listing(claimed_quantity=5, seller_price=14000, currency="KZT")
    assert price_lot(d, lst, TABLE) == price_lot(d, lst, TABLE)
