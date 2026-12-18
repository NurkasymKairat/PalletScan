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
    # The lot price covers 20 pallets, the photo shows 10: no direct verdict ...
    assert r.difference_pct is None
    assert r.verdict == "unknown"
    # ... but a per-pallet comparison: 50000 / 20 = 2500 vs 3000 avg -> -16.7%.
    assert "-16.7%" in joined and "good deal" in joined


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


# ---------------------------------------------------------------- edge cases

import copy  # noqa: E402

from app.llm import listing_from_fields  # noqa: E402
from app.pricing import PriceTableError, _validate_table  # noqa: E402


def table_with(**settings):
    t = copy.deepcopy(TABLE)
    t["settings"].update(settings)
    return _validate_table(t)


def test_zero_detections_without_listing():
    r = price_lot([], None, TABLE)
    assert (r.suggested_price, r.price_per_pallet_avg, r.verdict) == (0, None, "unknown")
    assert r.quantity_mismatch is False
    assert any("No pallets were detected" in n for n in r.notes)


def test_zero_detections_with_price_gives_no_verdict():
    r = price_lot([], Listing(seller_price=50000, currency="KZT"), TABLE)
    assert r.verdict == "unknown" and r.difference_pct is None


def test_quantity_without_price():
    d = dets({("euro", "grade_1"): 10})
    r = price_lot(d, Listing(claimed_quantity=10), TABLE)
    assert r.verdict == "unknown" and r.seller_price is None and not r.quantity_mismatch
    assert "No seller price found in the listing." in r.notes


def test_per_pallet_only_listing_from_llm_fields():
    # LLM reported only a unit price and a quantity: lot price = unit x qty.
    lst = listing_from_fields({"claimed_quantity": 10, "city": None, "seller_price": None,
                               "unit_price": 3300, "currency": "KZT"})
    assert lst.seller_price == 33000
    r = price_lot(dets({("euro", "grade_1"): 10}), lst, TABLE)
    assert r.difference_pct == 10.0 and r.verdict == "fair"
    # Unit price without quantity cannot become a lot price.
    assert listing_from_fields({"unit_price": 3300, "claimed_quantity": None}).seller_price is None


def test_big_lot_single_photo_compares_per_pallet():
    d = dets({("euro", "grade_1"): 12})  # avg 3000
    r = price_lot(d, Listing(claimed_quantity=500, seller_price=1_400_000, currency="KZT"), TABLE)
    assert r.quantity_mismatch is True
    assert r.verdict == "unknown" and r.difference_pct is None  # not 1.4M vs 36k (+3789%)
    joined = " ".join(r.notes)
    assert "1 500 000 KZT" in joined  # extrapolated 500 x 3000
    assert "2 800 KZT" in joined and "-6.7%" in joined and "good deal" in joined


def test_foreign_currency_with_rate_is_converted():
    t = table_with(exchange_rates={"USD": 500})
    d = dets({("euro", "grade_1"): 2})  # 6000
    r = price_lot(d, Listing(seller_price=12, currency="USD"), t)
    assert r.seller_price == 6000 and r.difference_pct == 0.0 and r.verdict == "good_deal"
    assert any("converted" in n for n in r.notes)


def test_foreign_currency_without_rate_has_no_seller_price_in_table_currency():
    d = dets({("euro", "grade_1"): 2})
    r = price_lot(d, Listing(seller_price=100, currency="USD"), TABLE)
    assert r.seller_price is None  # never "100 KZT"
    assert any("USD" in n for n in r.notes)


@pytest.mark.parametrize("seller", [0, -5000, 10**12])
def test_absurd_seller_prices_are_not_compared(seller):
    d = dets({("euro", "grade_1"): 5})
    r = price_lot(d, Listing(claimed_quantity=5, seller_price=seller, currency="KZT"), TABLE)
    assert r.verdict == "unknown" and r.difference_pct is None and r.seller_price is None
    assert r.notes


@pytest.mark.parametrize("seller", [100, 1_000_000])
def test_implausible_ratio_gives_no_verdict(seller):
    d = dets({("euro", "grade_1"): 5})  # 15000
    r = price_lot(d, Listing(claimed_quantity=5, seller_price=seller, currency="KZT"), TABLE)
    assert r.verdict == "unknown"
    assert r.difference_pct is not None  # still reported honestly
    assert any("typo or a placeholder" in n for n in r.notes)


@pytest.mark.parametrize("claimed", [0, -3, 10**9])
def test_implausible_claimed_quantity_ignored(claimed):
    d = dets({("euro", "grade_1"): 5})
    r = price_lot(d, Listing(claimed_quantity=claimed), TABLE)
    assert r.quantity_mismatch is False
    assert any("implausible claimed quantity" in n for n in r.notes)


def test_verdict_thresholds_come_from_table():
    d = dets({("euro", "grade_2"): 5})  # 10000
    lst = Listing(claimed_quantity=5, seller_price=10500, currency="KZT")
    assert price_lot(d, lst, TABLE).verdict == "fair"
    strict = copy.deepcopy(TABLE)
    strict["settings"]["verdict"] = {"good_deal_max_pct": -5, "fair_max_pct": 3}
    assert price_lot(d, lst, _validate_table(strict)).verdict == "overpriced"
    lenient = copy.deepcopy(TABLE)
    lenient["settings"]["verdict"] = {"good_deal_max_pct": 10, "fair_max_pct": 20}
    assert price_lot(d, lst, _validate_table(lenient)).verdict == "good_deal"


def test_missing_class_in_table_is_a_clear_error():
    t = copy.deepcopy(TABLE)
    del t["prices"]["standard"]["needs_repair"]
    with pytest.raises(PriceTableError, match="standard/needs_repair"):
        price_lot(dets({("standard", "needs_repair"): 1}), None, t)
    with pytest.raises(PriceTableError, match="standard/needs_repair"):
        _validate_table(t)


@pytest.mark.parametrize(
    "content, match",
    [
        ("prices: [unclosed", "invalid YAML"),
        ("- just\n- a list\n", "mapping"),
        ("currency: KZT\nprices:\n  euro: {grade_1: '3500', grade_2: 1, needs_repair: 1}\n"
         "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\nsettings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n",
         "prices.euro.grade_1 must be a number"),
        ("currency: KZT\nprices:\n  euro: {grade_1: -1, grade_2: 1, needs_repair: 1}\n"
         "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\nsettings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n",
         ">= 0"),
        ("currency: KZT\nprices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
         "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n",
         "settings.verdict"),
        ("currency: KZT\nprices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
         "  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\nsettings: {verdict: {good_deal_max_pct: 20, fair_max_pct: 15}}\n",
         "fair_max_pct must be >="),
    ],
)
def test_malformed_price_table(tmp_path, content, match):
    p = tmp_path / "prices.yaml"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(PriceTableError, match=match):
        load_price_table(str(p))


def test_missing_price_table_file(tmp_path):
    with pytest.raises(PriceTableError, match="not found"):
        load_price_table(str(tmp_path / "nope.yaml"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc", True, -100, 10**15])
def test_listing_from_fields_rejects_garbage_numbers(bad):
    lst = listing_from_fields({"claimed_quantity": bad, "seller_price": bad, "unit_price": None,
                               "city": None, "currency": "KZT"})
    assert lst.claimed_quantity is None and lst.seller_price is None


def test_listing_from_fields_parses_strings_and_aliases():
    lst = listing_from_fields({"claimed_quantity": "50", "seller_price": "150к", "unit_price": None,
                               "city": "Алматинская обл., Каскелен", "currency": "₸"})
    assert (lst.claimed_quantity, lst.seller_price, lst.city, lst.currency) == (50, 150000, "Kaskelen", "KZT")
