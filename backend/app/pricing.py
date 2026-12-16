"""Deterministic lot pricing. Pure functions, no LLM involved."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from . import config
from .schemas import ClassSummary, Detection, Listing, PricingResult, Summary

_DEFAULT_SETTINGS: dict[str, Any] = {
    "verdict": {"good_deal_max_pct": 0.0, "fair_max_pct": 15.0},
    "quantity_tolerance_abs": 2,
    "quantity_tolerance_pct": 10.0,
}


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _validate_table(raw)


def _validate_table(raw: dict) -> dict:
    prices = raw.get("prices")
    if not isinstance(prices, dict):
        raise ValueError("price table: 'prices' mapping is required")
    clean: dict[str, dict[str, int]] = {}
    for ptype in config.PALLET_TYPES:
        grades = prices.get(ptype)
        if not isinstance(grades, dict):
            raise ValueError(f"price table: missing prices for type '{ptype}'")
        clean[ptype] = {}
        for grade in config.PALLET_GRADES:
            if grade not in grades:
                raise ValueError(f"price table: missing price for {ptype}/{grade}")
            value = grades[grade]
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"price table: invalid price for {ptype}/{grade}")
            clean[ptype][grade] = int(round(value))

    settings = dict(_DEFAULT_SETTINGS)
    user_settings = raw.get("settings") or {}
    for key, value in user_settings.items():
        if key == "verdict" and isinstance(value, dict):
            settings["verdict"] = {**_DEFAULT_SETTINGS["verdict"], **value}
        else:
            settings[key] = value
    return {"currency": str(raw.get("currency", "KZT")), "prices": clean, "settings": settings}


def load_price_table(path: str | None = None) -> dict:
    """Load and validate the price table (YAML). Defaults to PALLET_PRICES_PATH."""
    p = Path(path) if path else config.prices_path()
    p = p.resolve()
    return _load_cached(str(p), p.stat().st_mtime)


def summarize(detections: list[Detection], price_table: dict | None = None) -> Summary:
    """Count detections per type x grade and attach unit prices."""
    table = price_table or load_price_table()
    counts = Counter((d.type, d.grade) for d in detections)
    by_class: list[ClassSummary] = []
    # Stable order: the YOLO class order.
    for ptype in config.PALLET_TYPES:
        for grade in config.PALLET_GRADES:
            n = counts.get((ptype, grade), 0)
            if n == 0:
                continue
            unit = table["prices"][ptype][grade]
            by_class.append(
                ClassSummary(type=ptype, grade=grade, count=n, unit_price=unit, subtotal=n * unit)
            )
    return Summary(total=sum(c.count for c in by_class), by_class=by_class)


def _fmt(amount: float) -> str:
    return f"{int(round(amount)):,}".replace(",", " ")


def _verdict(diff_pct: float, settings: dict) -> str:
    v = settings["verdict"]
    if diff_pct <= float(v["good_deal_max_pct"]):
        return "good_deal"
    if diff_pct <= float(v["fair_max_pct"]):
        return "fair"
    return "overpriced"


def quantity_tolerance(detected: int, settings: dict) -> float:
    return max(
        float(settings.get("quantity_tolerance_abs", 2)),
        detected * float(settings.get("quantity_tolerance_pct", 10)) / 100.0,
    )


def price_lot(
    detections: list[Detection],
    listing: Listing | None = None,
    price_table: dict | None = None,
) -> PricingResult:
    """Suggested purchase price = sum(count x unit buy price) over detected pallets.

    Compares with the seller's whole-lot price (if any) to produce a verdict, and
    flags a claimed-vs-detected quantity mismatch without silently rescaling.
    """
    table = price_table or load_price_table()
    settings = table["settings"]
    currency = table["currency"]
    summary = summarize(detections, table)
    detected = summary.total
    suggested = sum(c.subtotal for c in summary.by_class)
    avg = round(suggested / detected, 2) if detected else None
    notes: list[str] = []

    seller_price = listing.seller_price if listing else None
    claimed = listing.claimed_quantity if listing else None

    if detected == 0:
        notes.append("No pallets were detected in the photo; cannot suggest a price.")

    # Quantity check.
    quantity_mismatch = False
    if claimed is not None and claimed >= 0:
        diff = claimed - detected
        if abs(diff) > quantity_tolerance(detected, settings):
            quantity_mismatch = True
            notes.append(
                f"Listing claims {claimed} pallets but {detected} were detected in the photo "
                "(the photo may not show the whole lot)."
            )
            if diff > 0 and avg is not None:
                extrapolated = avg * claimed
                msg = (
                    f"Extrapolated price for the claimed {claimed} pallets using the detected "
                    f"class mix: {_fmt(extrapolated)} {currency} (avg {_fmt(avg)} {currency}/pallet)."
                )
                if seller_price is not None and extrapolated > 0:
                    ext_diff = (seller_price - extrapolated) / extrapolated * 100
                    msg += f" Seller price vs extrapolated: {ext_diff:+.1f}%."
                notes.append(msg)

    # Seller price comparison.
    difference_pct: float | None = None
    verdict = "unknown"
    listing_currency = (listing.currency or currency) if listing else currency
    if seller_price is not None and listing_currency.upper() != currency.upper():
        notes.append(
            f"Seller price is in {listing_currency}, price table is in {currency}; not compared."
        )
    elif seller_price is not None and suggested > 0:
        difference_pct = round((seller_price - suggested) / suggested * 100, 1)
        verdict = _verdict(difference_pct, settings)
        if quantity_mismatch:
            notes.append(
                "Verdict compares the seller price with the detected pallets only; "
                "treat it with caution because of the quantity mismatch."
            )
    elif seller_price is None and listing is not None:
        notes.append("No seller price found in the listing.")

    return PricingResult(
        suggested_price=int(round(suggested)),
        currency=currency,
        price_per_pallet_avg=avg,
        seller_price=seller_price,
        difference_pct=difference_pct,
        verdict=verdict,
        quantity_mismatch=quantity_mismatch,
        notes=notes,
    )
