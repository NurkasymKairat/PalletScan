"""Pallet size choice for unsorted pallets and Russian texts (lang=ru)."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app import agent, lot, pricing, stacks, texts
from app.main import app
from app.schemas import Listing, StackResult

from .conftest import dets, jpeg_bytes
from .test_count_only import TABLE

U = ("unknown", "unknown")
SIZED = {**TABLE, "size_prices": {"1200x800": 2000, "1200x1000": 2300}, "default_size": "1200x800"}
LATIN = re.compile(r"[A-Za-z]{4,}")


@pytest.fixture
def client():
    return TestClient(app)


def _validated(**extra) -> dict:
    raw = {k: v for k, v in TABLE.items() if k != "unsorted_price"}
    raw.update(extra)
    return pricing._validate_table(raw)


# --------------------------------------------------------------------------- #
# Price table
# --------------------------------------------------------------------------- #
def test_shipped_table_has_both_sizes():
    table = pricing.load_price_table()
    assert table["size_prices"] == {"1200x800": 2000, "1200x1000": 2300}
    assert table["default_size"] == "1200x800" and table["unsorted_price"] == 2000


def test_size_prices_validation():
    t = _validated(size_prices={"1200x1000": 2300, "1200x800": 2000})
    assert t["default_size"] == "1200x1000" and t["unsorted_price"] == 2300  # first key is the default
    t = _validated(size_prices={"1200X800": 2000.4}, default_size="1200x800")
    assert t["size_prices"] == {"1200x800": 2000}
    with pytest.raises(pricing.PriceTableError, match="1200x800"):
        _validated(size_prices={"big": 1})
    with pytest.raises(pricing.PriceTableError, match="size_prices"):
        _validated(size_prices={"1200x800": "cheap"})
    with pytest.raises(pricing.PriceTableError, match="size_prices"):
        _validated(size_prices={})
    with pytest.raises(pricing.PriceTableError, match="default_size"):
        _validated(size_prices={"1200x800": 2000}, default_size="1200x1200")
    with pytest.raises(pricing.PriceTableError, match="default_size"):
        _validated(default_size="1200x800")
    with pytest.raises(pricing.PriceTableError, match="must equal"):
        _validated(size_prices={"1200x800": 2000}, unsorted_price=2200)
    # An old table (no sizes) still works with the flat price only.
    old = pricing._validate_table(TABLE)
    assert old["size_prices"] == {} and old["default_size"] is None
    assert pricing.resolve_size(old, None) is None
    with pytest.raises(pricing.UnknownSizeError, match="no pallet sizes"):
        pricing.resolve_size(old, "1200x800")


# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #
def test_size_changes_unsorted_price_only():
    table = pricing._validate_table(SIZED)
    default = pricing.price_lot(dets({U: 10}), None, table)
    big = pricing.price_lot(dets({U: 10}), None, table, pallet_size="1200x1000")
    assert (default.pallet_size, default.suggested_price) == ("1200x800", 20000)
    assert (big.pallet_size, big.suggested_price, big.price_per_pallet_avg) == ("1200x1000", 23000, 2300)
    assert pricing.summarize(dets({U: 10}), table, pallet_size="1200x1000").by_class[0].unit_price == 2300
    assert any("120×100 pallets at 2 300 KZT per pallet" in n for n in big.notes)
    # Classified pallets keep their per-grade price whatever the size.
    mixed = pricing.price_lot(dets({("euro", "grade_1"): 2, U: 1}), None, table, pallet_size="1200x1000")
    assert mixed.suggested_price == 2 * 3000 + 2300
    classified = pricing.price_lot(dets({("euro", "grade_1"): 2}), None, table, pallet_size="1200x1000")
    assert classified.suggested_price == 6000 and not any("only counts" in n for n in classified.notes)
    with pytest.raises(pricing.UnknownSizeError, match="available: 1200x800, 1200x1000"):
        pricing.price_lot(dets({U: 1}), None, table, pallet_size="1000x1000")


def test_size_changes_verdict():
    table = pricing._validate_table(SIZED)
    listing = Listing(claimed_quantity=10, seller_price=22000, currency="KZT")
    small = pricing.price_lot(dets({U: 10}), listing, table)
    big = pricing.price_lot(dets({U: 10}), listing, table, pallet_size="1200x1000")
    assert small.verdict == "fair" and small.difference_pct == 10.0
    assert big.verdict == "good_deal" and big.difference_pct == pytest.approx(-4.3)


# --------------------------------------------------------------------------- #
# Russian texts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n,word", [(1, "паллета"), (2, "паллеты"), (4, "паллеты"), (5, "паллет"),
                                    (11, "паллет"), (12, "паллет"), (14, "паллет"), (21, "паллета"),
                                    (22, "паллеты"), (25, "паллет"), (101, "паллета"), (111, "паллет")])
def test_russian_plural(n, word):
    assert texts.ru_pallets(n) == f"{n} {word}"


def test_size_label():
    assert texts.size_label("1200x800") == "120×80" and texts.size_label("1200x1000") == "120×100"
    assert texts.size_label("1205x800") == "1205x800"


def _all_note_cases(lang: str) -> list[str]:
    """Notes of many pricing situations (every branch of price_lot)."""
    table = pricing._validate_table({**SIZED, "settings": {**SIZED["settings"], "exchange_rates": {"USD": 500}}})
    cases = [
        (dets({U: 10}), None, 1),
        (dets({U: 0}), None, 1),
        ({}, None, 0),
        (dets({U: 10}), Listing(claimed_quantity=10, seller_price=22000, currency="KZT"), 1),
        (dets({U: 10}), Listing(claimed_quantity=40, seller_price=50000, currency="KZT"), 2),
        (dets({U: 10}), Listing(claimed_quantity=10, seller_price=0, currency="KZT"), 1),
        (dets({U: 10}), Listing(claimed_quantity=10, seller_price=40, currency="USD"), 1),
        (dets({U: 10}), Listing(claimed_quantity=10, seller_price=40, currency="EUR"), 1),
        (dets({U: 10}), Listing(claimed_quantity=10, seller_price=1, currency="KZT"), 1),
        (dets({U: 10}), Listing(claimed_quantity=10 ** 9, seller_price=10 ** 13), 1),
        (dets({("euro", "grade_1"): 3, U: 2}), Listing(city="Almaty"), 1),
    ]
    notes = []
    for items, listing, n_photos in cases:
        notes += pricing.price_lot(items, listing, table, n_photos=n_photos, lang=lang).notes
    return notes


def test_russian_pricing_notes_have_no_english_words():
    ru = _all_note_cases("ru")
    en = _all_note_cases("en")
    assert len(ru) == len(en) > 12
    for note in ru:
        # Only codes may stay Latin (KZT, USD, EUR).
        assert not LATIN.findall(note.replace("prices.yaml", "")), note
    assert any("Цена рассчитана для паллет 120×80: 2 000 KZT за паллету." in n for n in ru)
    assert any("В объявлении — 40 паллет, на выбранных фото (2) — 10 паллет" in n for n in ru)
    assert any("1 250 KZT (50 000 / 40)" in n and "-37,5%" in n and "«выгодно»" in n for n in ru)


def test_default_language_is_english():
    table = pricing._validate_table(SIZED)
    assert pricing.price_lot(dets({U: 3}), None, table).notes == \
        pricing.price_lot(dets({U: 3}), None, table, lang="en").notes
    with pytest.raises(KeyError):
        texts.get("de")


def test_russian_lot_and_stack_notes():
    photos = [
        lot.LotPhoto(index=0, filename="a.jpg", stacks=[
            StackResult(id=1, box=None, confidence=None, count=25, method="pairs", estimated=False, block_ids=[]),
            StackResult(id=2, box=None, confidence=None, count=21, method="height", estimated=True, block_ids=[]),
            StackResult(id=3, box=None, confidence=None, count=20, method="default", estimated=True, block_ids=[]),
            StackResult(id=4, box=None, confidence=None, count=12, method="manual", estimated=False, block_ids=[]),
            StackResult(id=5, box=None, confidence=None, count=23, method="height", estimated=True, block_ids=[],
                        unassigned=True),
            StackResult(id=6, box=None, confidence=None, count=5, method="blocks", estimated=False, block_ids=[],
                        unassigned=True),
        ]),
        lot.LotPhoto(index=1, filename="b.jpg", stacks=[]),
        lot.LotPhoto(index=2, filename="a_copy.jpg", included=False, duplicate_of=0),
        lot.LotPhoto(index=3, filename="c.jpg", included=False),
    ]
    ru = lot.lot_notes(photos, "ru")
    en = lot.lot_notes(photos, "en")
    assert len(ru) == len(en) == 9
    assert ru[0].startswith("Фото 3 (a_copy.jpg) похоже на копию фото 1 (a.jpg)")
    assert ru[1] == "Не учитываются в итоге: фото 4 (c.jpg)."
    assert ru[2].startswith("Количество сложено по 2 фото")
    assert "стопка 1 на фото 1 (25)" in ru[3]
    assert "такой же высоты, как соседняя: 23 паллеты." in " ".join(ru)
    assert "Вне найденных стопок на фото 1: 5 блоков" in " ".join(ru) and "как 5 паллет." in " ".join(ru)
    assert ru[-3].startswith("ДОПУЩЕНИЕ") and ru[-2] == "Задано вручную: стопка 4 на фото 1 (12)."
    for note in ru:
        plain = re.sub(r"\(\w+\.jpg\)", "", note).replace("prices.yaml", "").replace("full_stack_size", "")
        assert not LATIN.findall(plain), note
    # English stays as before.
    assert stacks.stack_notes([stacks.StackNoteItem(0, 2, 25, "pairs")], False) == [
        "Counted from the long side, where one block per pair of pallets is visible (2 x layers - 1; "
        "can be off by one): stack 2 (25)."]


def test_russian_template_explanation():
    table = pricing._validate_table(SIZED)
    listing = Listing(claimed_quantity=21, seller_price=48300, currency="KZT")
    items = dets({U: 21})
    result = pricing.price_lot(items, listing, table, pallet_size="1200x1000", lang="ru")
    text = agent.template_explanation(items, listing, result, table, lang="ru")
    assert text == ("На фото 21 паллета (модель только считает паллеты, тип и сорт не определяет). "
                    "Рекомендуемая цена покупки: 48 300 KZT (около 2 300 KZT за паллету 120×100). "
                    "Продавец просит 48 300 KZT (+0,0% к рекомендуемой цене): выгодно.")
    en = agent.template_explanation(items, listing, pricing.price_lot(items, listing, table, pallet_size="1200x1000"),
                                    table)
    assert "about 2 300 KZT per pallet, 120×100 pallets" in en
    mixed = dets({("euro", "grade_1"): 3, ("standard", "needs_repair"): 2})
    r = pricing.price_lot(mixed, None, table, n_photos=2, lang="ru")
    assert agent.template_explanation(mixed, None, r, table, n_photos=2, lang="ru").startswith(
        "На 2 фото 5 паллет (евро, 1-й сорт — 3, стандарт, требуют ремонта — 2).")
    assert agent.template_explanation([], None, r, table, n_photos=0, lang="ru").startswith("Не выбрано ни одного фото")


def test_llm_prompt_names_the_language():
    assert "plain text, English" in agent.agent_system_prompt("en") == agent.AGENT_SYSTEM_PROMPT
    assert "plain text, Russian" in agent.agent_system_prompt("ru")


def test_llm_gets_russian_prompt_and_size(monkeypatch):
    seen = {}

    class Fake:
        name = "openai"

        def run_tools(self, system, user, tools, handler, max_steps):
            seen["system"] = system
            seen["tool"] = handler("calculate_price", {})
            return "Партия по рыночной цене."

    monkeypatch.setattr("app.llm.get_provider", lambda: Fake())
    a = agent.run_analysis(dets({U: 4}), None, pallet_size="1200x1000", lang="ru")
    assert "plain text, Russian" in seen["system"]
    assert seen["tool"]["pricing"]["pallet_size"] == "1200x1000"
    assert seen["tool"]["summary"]["by_class"][0]["unit_price"] == 2300
    assert a.explanation == "Партия по рыночной цене." and a.pricing.suggested_price == 4 * 2300


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def test_prices_endpoint_lists_sizes(client):
    body = client.get("/api/prices").json()
    assert body["size_prices"] == {"1200x800": 2000, "1200x1000": 2300}
    assert body["default_size"] == "1200x800" and body["unsorted_price"] == 2000


def _analyze(client, **data):
    return client.post("/api/analyze", files={"photos": ("a.jpg", jpeg_bytes((1280, 960)), "image/jpeg")},
                       data=data)


def test_analyze_and_reprice_with_size_and_language(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    r = _analyze(client, listing_text="Продам поддоны 30 шт, 60000 тг, Алматы")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["pallet_sizes"] == [{"size": "1200x800", "price": 2000}, {"size": "1200x1000", "price": 2300}]
    assert body["pricing"]["pallet_size"] == "1200x800"
    n = body["summary"]["total"]
    assert body["pricing"]["suggested_price"] == n * 2000
    assert any("120×80 pallets at 2 000 KZT" in x for x in body["pricing"]["notes"])

    ru = _analyze(client, listing_text="Продам поддоны 30 шт, 60000 тг, Алматы", pallet_size="1200x1000",
                  lang="ru").json()
    assert ru["pricing"]["pallet_size"] == "1200x1000" and ru["pricing"]["suggested_price"] == n * 2300
    assert ru["summary"]["by_class"][0]["unit_price"] == 2300
    assert ru["explanation"].startswith("На фото ")
    assert "Рекомендуемая цена покупки" in ru["explanation"]
    assert any("Цена рассчитана для паллет 120×100: 2 300 KZT за паллету." in x for x in ru["pricing"]["notes"])

    photos = [{"index": p["index"], "included": p["included"], "detections": p["detections"],
               "stacks": p["stacks"]} for p in body["photos"]]
    same = client.post("/api/reprice", json={"photos": photos, "listing": ru["listing"],
                                             "pallet_size": "1200x1000", "lang": "ru"}).json()
    assert same["pricing"] == ru["pricing"] and same["summary"] == ru["summary"]
    assert same["explanation"] == ru["explanation"]
    back = client.post("/api/reprice", json={"photos": photos, "listing": body["listing"]}).json()
    assert back["pricing"] == body["pricing"] and back["explanation"] == body["explanation"]


def test_unknown_size_or_language_is_422(client, monkeypatch):
    monkeypatch.setenv("PALLET_MOCK_MODE", "stack_block")
    r = _analyze(client, pallet_size="1200x1200")
    assert r.status_code == 422 and "unknown pallet_size '1200x1200'" in r.json()["detail"]
    assert "1200x800, 1200x1000" in r.json()["detail"]
    r = _analyze(client, lang="de")
    assert r.status_code == 422 and "lang" in r.json()["detail"]
    photos = [{"index": 0, "included": True, "detections": []}]
    r = client.post("/api/reprice", json={"photos": photos, "pallet_size": "800x600"})
    assert r.status_code == 422 and "unknown pallet_size" in r.json()["detail"]
    r = client.post("/api/reprice", json={"photos": photos, "lang": "kk"})
    assert r.status_code == 422 and "lang" in r.json()["detail"]
    # Empty form values mean "default".
    assert _analyze(client, pallet_size="", lang="").status_code == 200


def test_old_table_without_sizes(client, monkeypatch, tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text(
        "prices:\n  euro: {grade_1: 1, grade_2: 1, needs_repair: 1}\n  standard: {grade_1: 1, grade_2: 1, needs_repair: 1}\n"
        "unsorted_price: 2200\nsettings: {verdict: {good_deal_max_pct: 0, fair_max_pct: 15}}\n")
    monkeypatch.setenv("PALLET_PRICES_PATH", str(path))
    monkeypatch.setenv("PALLET_MOCK_MODE", "count_only")
    body = _analyze(client).json()
    assert body["pallet_sizes"] == [] and body["pricing"]["pallet_size"] is None
    assert body["pricing"]["price_per_pallet_avg"] == 2200
    r = _analyze(client, pallet_size="1200x800")
    assert r.status_code == 422 and "no pallet sizes" in r.json()["detail"]


def test_every_canonical_city_has_a_russian_name_in_the_interface():
    from pathlib import Path

    from app.listing_regex import _PLACES

    cities_ts = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n" / "cities.ts"
    if not cities_ts.exists():
        pytest.skip("frontend sources not present")
    source = cities_ts.read_text(encoding="utf-8")
    keys = set(re.findall(r"^\s+'?([A-Za-z][A-Za-z -]*?)'?:\s*'", source, re.MULTILINE))
    assert {name for _, name, _ in _PLACES} <= keys
