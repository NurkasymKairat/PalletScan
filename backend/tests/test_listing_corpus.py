"""Regex extractor on invented OLX-style listings (tests/data/*.jsonl).

olx_listings_corpus.jsonl  - 70 listings written first and used while developing the rules.
olx_listings_holdout.jsonl - 25 listings written before tuning; first-run accuracy is
                             recorded in the report, the rules were then fixed generally.
Expected values are what a careful human would extract; truly ambiguous fields are null.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.llm import normalize_city, regex_extract_listing

DATA = Path(__file__).parent / "data"
FIELDS = ("claimed_quantity", "city", "seller_price", "currency")


def load(name: str) -> list[dict]:
    with open(DATA / name, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def score(rows: list[dict]) -> tuple[dict[str, float], float, list[str]]:
    hits = {f: 0 for f in FIELDS}
    all_ok = 0
    failures = []
    for row in rows:
        got = regex_extract_listing(row["text"]).model_dump()
        bad = [f for f in FIELDS if got[f] != row["expected"][f]]
        for f in FIELDS:
            hits[f] += f not in bad
        all_ok += not bad
        if bad:
            failures.append(f"{row['id']}: " + ", ".join(f"{f} got {got[f]!r} want {row['expected'][f]!r}" for f in bad))
    n = len(rows)
    return {f: hits[f] / n for f in FIELDS}, all_ok / n, failures


@pytest.mark.parametrize("name, n_min", [("olx_listings_corpus.jsonl", 40), ("olx_listings_holdout.jsonl", 20)])
def test_corpus_accuracy(name, n_min):
    rows = load(name)
    assert len(rows) >= n_min
    per_field, all_fields, failures = score(rows)
    print(f"\n{name}: n={len(rows)} " + " ".join(f"{f}={v:.1%}" for f, v in per_field.items())
          + f" all_fields={all_fields:.1%}")
    for line in failures:
        print("  " + line)
    for f, v in per_field.items():
        assert v >= 0.95, (f, v, failures)
    assert all_fields >= 0.9, failures


def test_corpus_ids_unique_and_complete():
    for name in ("olx_listings_corpus.jsonl", "olx_listings_holdout.jsonl"):
        rows = load(name)
        assert len({r["id"] for r in rows}) == len(rows)
        for r in rows:
            assert set(r["expected"]) == set(FIELDS)
            assert (r["expected"]["seller_price"] is None) == (r["expected"]["currency"] is None)


@pytest.mark.parametrize(
    "text, city",
    [
        ("Алматинская обл., Каскелен", "Kaskelen"),  # regression: used to return Almaty
        ("Алматинская область", None),
        ("Алматы облысы, Талғар", "Talgar"),
        ("Каскеленская трасса, Алматы", "Almaty"),
        ("ул. Жетысуская 15, Алматы", "Almaty"),
        ("Доставка в Астану", None),
        ("Склад в Темиртау, доставка в Караганду", "Temirtau"),
        ("Алматы, Бостандыкский р-н", "Almaty"),
        ("Есть в Алматы и Астане", None),
        ("Nur-Sultan", "Astana"),
        ("Almaty region", None),
        ("Moscow", None),
    ],
)
def test_city_rules(text, city):
    assert normalize_city(text) == city


@pytest.mark.parametrize(
    "text",
    [
        "Поддоны. Звоните +7 700 000 00 00",
        "Поддоны. WhatsApp 87000000000",
        "Поддоны 1200х800 мм, 800*1200",
        "Поддоны 1200 на 800, нагрузка 1500 кг",
        "Поддоны 2023 года, работаем с 9:00 до 18:00",
    ],
)
def test_numbers_that_are_not_prices_or_quantities(text):
    lst = regex_extract_listing(text)
    assert lst.claimed_quantity is None and lst.seller_price is None


@pytest.mark.parametrize(
    "text, price, currency",
    [
        ("Поддоны 50 шт, 150к за все", 150000, "KZT"),
        ("Поддоны 50 шт, 150 000 тг за все", 150000, "KZT"),
        ("Поддоны 50 шт, 150.000 тг за все", 150000, "KZT"),
        ("Поддоны 50 шт, 150 тыс. за все", 150000, "KZT"),
        ("Поддоны 50 шт, 1,5 млн за все", 1500000, "KZT"),
        ("Поддоны 50 шт, 150 мың теңге бәріне", 150000, "KZT"),
        ("Поддоны 50 шт, $300 за все", 300, "USD"),
        ("Поддоны 50 шт, 300 usd за все", 300, "USD"),
        ("Поддоны 50 шт по 3000т.", 150000, "KZT"),
        ("Поддоны 50 шт, 100 000 тг (~$200)", 100000, "KZT"),
        ("Поддоны 50 шт, 1500-2500 тг", None, None),
        ("Поддоны 50 шт, цена 0 тг", None, None),
    ],
)
def test_price_formats(text, price, currency):
    lst = regex_extract_listing(text)
    assert (lst.seller_price, lst.currency) == (price, currency)
