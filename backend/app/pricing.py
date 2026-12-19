"""Deterministic lot pricing. Pure functions, no LLM involved."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from . import config
from .schemas import ClassSummary, Detection, Listing, PricingResult, Summary

_DEFAULT_TOLERANCE_ABS = 2.0
_DEFAULT_TOLERANCE_PCT = 10.0
# Seller price more than this many times above/below the suggested price is treated
# as a typo or placeholder ("1 тг", an extra zero) and not given a verdict.
_DEFAULT_IMPLAUSIBLE_RATIO = 10.0
# Hard limits for values coming from listings (LLM or regex).
MAX_CLAIMED_QUANTITY = 1_000_000
MAX_SELLER_PRICE = 1e11


DEFAULT_FULL_STACK_SIZE = 20


class PriceTableError(ValueError):
    """The price table (prices.yaml) is missing or malformed."""


def _number(value: Any, where: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PriceTableError(f"price table: {where} must be a number, got {value!r}")
    if minimum is not None and value < minimum:
        raise PriceTableError(f"price table: {where} must be >= {minimum}, got {value!r}")
    return float(value)


def _validate_table(raw: Any, source: str = "price table") -> dict:
    if not isinstance(raw, dict):
        raise PriceTableError(f"{source}: top level must be a mapping")
    currency = raw.get("currency", "KZT")
    if not isinstance(currency, str) or not currency.strip():
        raise PriceTableError(f"{source}: 'currency' must be a currency code such as KZT")
    currency = currency.strip().upper()

    prices = raw.get("prices")
    if not isinstance(prices, dict):
        raise PriceTableError(f"{source}: 'prices' mapping is required")
    clean: dict[str, dict[str, int]] = {}
    for ptype in config.PALLET_TYPES:
        grades = prices.get(ptype)
        if not isinstance(grades, dict):
            raise PriceTableError(f"{source}: missing prices for type '{ptype}'")
        clean[ptype] = {}
        for grade in config.PALLET_GRADES:
            if grade not in grades:
                raise PriceTableError(f"{source}: missing price for {ptype}/{grade}")
            value = _number(grades[grade], f"prices.{ptype}.{grade}", minimum=0)
            if value > 1e9:
                raise PriceTableError(f"{source}: price for {ptype}/{grade} is implausibly large")
            clean[ptype][grade] = int(round(value))

    # Flat price per unsorted pallet, used for detections of a count-only model
    # (type/grade "unknown"). Optional here: a missing value is an error only when such a
    # detection has to be priced (and at startup when the loaded model is count-only).
    unsorted = raw.get("unsorted_price")
    if unsorted is not None:
        value = _number(unsorted, "unsorted_price", minimum=0)
        if value > 1e9:
            raise PriceTableError(f"{source}: unsorted_price is implausibly large")
        unsorted = int(round(value))

    user = raw.get("settings")
    if user is None:
        user = {}
    if not isinstance(user, dict):
        raise PriceTableError(f"{source}: 'settings' must be a mapping")
    verdict = user.get("verdict")
    if not isinstance(verdict, dict):
        raise PriceTableError(
            f"{source}: settings.verdict with good_deal_max_pct and fair_max_pct is required"
        )
    good = _number(verdict.get("good_deal_max_pct"), "settings.verdict.good_deal_max_pct")
    fair = _number(verdict.get("fair_max_pct"), "settings.verdict.fair_max_pct")
    if fair < good:
        raise PriceTableError(f"{source}: fair_max_pct must be >= good_deal_max_pct")

    settings: dict[str, Any] = {
        "verdict": {"good_deal_max_pct": good, "fair_max_pct": fair},
        "quantity_tolerance_abs": _number(
            user.get("quantity_tolerance_abs", _DEFAULT_TOLERANCE_ABS),
            "settings.quantity_tolerance_abs", minimum=0,
        ),
        "quantity_tolerance_pct": _number(
            user.get("quantity_tolerance_pct", _DEFAULT_TOLERANCE_PCT),
            "settings.quantity_tolerance_pct", minimum=0,
        ),
        "implausible_ratio": _number(
            user.get("implausible_ratio", _DEFAULT_IMPLAUSIBLE_RATIO),
            "settings.implausible_ratio", minimum=1,
        ),
        "exchange_rates": {},
        # stack_block model: pallets assumed in a stack that could not be counted by blocks or
        # estimated from another stack of the same photo (weak last resort).
        "full_stack_size": int(_number(user.get("full_stack_size", DEFAULT_FULL_STACK_SIZE),
                                       "settings.full_stack_size", minimum=1)),
    }
    if settings["full_stack_size"] > 500:
        raise PriceTableError(f"{source}: settings.full_stack_size must be at most 500")
    rates = user.get("exchange_rates") or {}
    if not isinstance(rates, dict):
        raise PriceTableError(f"{source}: settings.exchange_rates must be a mapping CODE: rate")
    for code, rate in rates.items():
        settings["exchange_rates"][str(code).upper()] = _number(
            rate, f"settings.exchange_rates.{code}", minimum=1e-9
        )
    return {"currency": currency, "prices": clean, "unsorted_price": unsorted, "settings": settings}


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime: float) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise PriceTableError(f"{path}: invalid YAML: {exc}") from None
    return _validate_table(raw, path)


def load_price_table(path: str | None = None) -> dict:
    """Load and validate the price table (YAML). Defaults to PALLET_PRICES_PATH.

    Raises PriceTableError (a ValueError) with a readable message when the file is
    missing or malformed.
    """
    p = Path(path) if path else config.prices_path()
    p = p.resolve()
    try:
        mtime = p.stat().st_mtime
    except OSError:
        raise PriceTableError(f"price table not found: {p} (set PALLET_PRICES_PATH)") from None
    return _load_cached(str(p), mtime)


MISSING_UNSORTED_PRICE = (
    "price table has no 'unsorted_price' (flat price per unsorted pallet), which is needed because "
    "the detector only counts pallets (type and grade unknown); add 'unsorted_price: <KZT>' to prices.yaml"
)


def unsorted_price(table: dict) -> int:
    """Flat price per pallet of unknown type/grade; PriceTableError when it is not set."""
    value = table.get("unsorted_price")
    if value is None:
        raise PriceTableError(MISSING_UNSORTED_PRICE)
    return int(value)


def _unit_price(table: dict, ptype: str, grade: str) -> int:
    if ptype == config.UNKNOWN and grade == config.UNKNOWN:
        return unsorted_price(table)
    try:
        return int(table["prices"][ptype][grade])
    except (KeyError, TypeError):
        raise PriceTableError(f"price table has no price for {ptype}/{grade}") from None


def class_counts(items) -> Counter:
    """Pallets per (type, grade): from detections (one per pallet) or an already counted mapping
    such as {("unknown", "unknown"): 80} (stack_block model: counts come from stacks)."""
    if isinstance(items, Mapping):
        return Counter({k: int(v) for k, v in items.items() if int(v) > 0})
    return Counter((d.type, d.grade) for d in items)


def full_stack_size(table: dict) -> int:
    return int((table.get("settings") or {}).get("full_stack_size", DEFAULT_FULL_STACK_SIZE))


def summarize(detections, price_table: dict | None = None) -> Summary:
    """Count pallets per type x grade and attach unit prices.

    `detections`: a list of detections (one per pallet) or a mapping (type, grade) -> count."""
    table = price_table if price_table is not None else load_price_table()
    counts = class_counts(detections)
    by_class: list[ClassSummary] = []
    # Stable order: the YOLO class order, then unsorted pallets (count-only model).
    keys = [(t, g) for t in config.PALLET_TYPES for g in config.PALLET_GRADES]
    keys.append((config.UNKNOWN, config.UNKNOWN))
    for ptype, grade in keys:
        n = counts.get((ptype, grade), 0)
        if n == 0:
            continue
        unit = _unit_price(table, ptype, grade)
        by_class.append(
            ClassSummary(type=ptype, grade=grade, count=n, unit_price=unit, subtotal=n * unit)
        )
    return Summary(total=sum(c.count for c in by_class), by_class=by_class)


def _fmt(amount: float) -> str:
    return f"{int(round(amount)):,}".replace(",", " ")


def _settings(table: dict) -> dict:
    s = table.get("settings")
    if not isinstance(s, dict) or not isinstance(s.get("verdict"), dict):
        raise PriceTableError("price table has no settings.verdict thresholds")
    return s


def _verdict(diff_pct: float, settings: dict) -> str:
    v = settings["verdict"]
    if diff_pct <= float(v["good_deal_max_pct"]):
        return "good_deal"
    if diff_pct <= float(v["fair_max_pct"]):
        return "fair"
    return "overpriced"


def quantity_tolerance(detected: int, settings: dict) -> float:
    return max(
        float(settings.get("quantity_tolerance_abs", _DEFAULT_TOLERANCE_ABS)),
        detected * float(settings.get("quantity_tolerance_pct", _DEFAULT_TOLERANCE_PCT)) / 100.0,
    )


VERDICT_LABEL = {"good_deal": "good deal", "fair": "fair", "overpriced": "overpriced"}


def where_detected(n_photos: int) -> str:
    """'in the photo' / 'in the 3 included photos' for notes and explanations."""
    return "in the photo" if n_photos == 1 else f"in the {n_photos} included photos"


def price_lot(
    detections,
    listing: Listing | None = None,
    price_table: dict | None = None,
    *,
    n_photos: int = 1,
) -> PricingResult:
    """Suggested purchase price = sum(count x unit buy price) over detected pallets.

    Compares the seller's whole-lot price (if any) with it to produce a verdict.
    When the claimed quantity does not match the photo, the lot price is not
    compared with the price of the photographed pallets (that comparison would be
    meaningless); a per-pallet comparison is given in the notes instead and the
    verdict is "unknown". Nothing is silently rescaled.

    `detections` are all detections of the lot (several photos are summed by the
    caller); `n_photos` is how many included photos they come from (wording only).
    """
    table = price_table if price_table is not None else load_price_table()
    settings = _settings(table)
    currency = str(table.get("currency", "KZT")).upper()
    summary = summarize(detections, table)
    detected = summary.total
    suggested = sum(c.subtotal for c in summary.by_class)
    avg = round(suggested / detected, 2) if detected else None
    notes: list[str] = []
    where = where_detected(n_photos)
    photos_word = "photo" if n_photos == 1 else "photos"

    unsorted = sum(c.count for c in summary.by_class if c.type == config.UNKNOWN)
    if unsorted:
        notes.append(
            "The model only counts pallets; it does not recognise type or grade. The price assumes "
            f"the flat price for unsorted pallets, {_fmt(unsorted_price(table))} {currency} per pallet"
            + (f" (applied to {unsorted} of {detected} pallets)." if unsorted != detected else ".")
        )

    if n_photos == 0:
        notes.append("No photos are included; cannot suggest a price.")
    elif detected == 0:
        notes.append(f"No pallets were detected {where}; cannot suggest a price.")

    # ---- claimed quantity
    claimed = listing.claimed_quantity if listing else None
    if claimed is not None and not 0 < claimed <= MAX_CLAIMED_QUANTITY:
        notes.append(f"Ignored implausible claimed quantity ({claimed}).")
        claimed = None

    quantity_mismatch = False
    if claimed is not None:
        diff = claimed - detected
        if abs(diff) > quantity_tolerance(detected, settings):
            quantity_mismatch = True
            notes.append(
                f"Listing claims {claimed} pallets but {detected} were detected {where} "
                f"(the {photos_word} may not show the whole lot)."
            )
            if diff > 0 and avg is not None:
                notes.append(
                    f"Extrapolated price for the claimed {claimed} pallets using the "
                    f"{'flat unsorted price' if unsorted == detected else 'detected class mix'}: {_fmt(avg * claimed)} {currency} (avg {_fmt(avg)} {currency}/pallet)."
                )

    # ---- seller price: validate and bring to the table currency
    seller: float | None = None
    raw_seller = listing.seller_price if listing else None
    if raw_seller is not None:
        listing_cur = ((listing.currency if listing else None) or currency).upper()
        if raw_seller <= 0:
            notes.append(
                f"Seller price {raw_seller} looks like a placeholder; it was not compared."
            )
        elif raw_seller > MAX_SELLER_PRICE:
            notes.append("Seller price is implausibly large; it was not compared.")
        elif listing_cur != currency:
            rate = settings.get("exchange_rates", {}).get(listing_cur)
            if rate:
                seller = raw_seller * rate
                notes.append(
                    f"Seller price {_fmt(raw_seller)} {listing_cur} converted at "
                    f"{rate:g} {currency}/{listing_cur} = {_fmt(seller)} {currency}."
                )
            else:
                notes.append(
                    f"Seller price is in {listing_cur}, price table is in {currency}; not compared."
                )
        else:
            seller = float(raw_seller)
    elif listing is not None:
        notes.append("No seller price found in the listing.")

    # ---- comparison
    difference_pct: float | None = None
    verdict = "unknown"
    if seller is not None and suggested <= 0:
        if detected:
            notes.append("Suggested price is 0 (all detected classes are priced at 0); not compared.")
    elif seller is not None and quantity_mismatch:
        if claimed and avg:
            per = seller / claimed
            pct = (per - avg) / avg * 100
            would = _verdict(round(pct, 1), settings)
            notes.append(
                f"Per pallet the seller asks {_fmt(per)} {currency} ({_fmt(seller)} / {claimed}) vs "
                f"{_fmt(avg)} {currency} for the "
                f"{'unsorted pallets' if unsorted == detected else 'detected mix'}: {pct:+.1f}% "
                f"(would be '{VERDICT_LABEL[would]}' if the {photos_word} "
                f"{'is' if n_photos == 1 else 'are'} representative)."
            )
        notes.append(
            "No verdict: the seller's lot price covers a different number of pallets "
            f"than the {photos_word}."
        )
    elif seller is not None:
        ratio = float(settings.get("implausible_ratio", _DEFAULT_IMPLAUSIBLE_RATIO))
        difference_pct = round((seller - suggested) / suggested * 100, 1)
        if seller > suggested * ratio or seller * ratio < suggested:
            notes.append(
                f"Seller price differs from the suggested price by more than {ratio:g}x; "
                "it is probably a typo or a placeholder, so no verdict is given."
            )
        else:
            verdict = _verdict(difference_pct, settings)

    return PricingResult(
        suggested_price=int(round(suggested)),
        currency=currency,
        price_per_pallet_avg=avg,
        seller_price=int(round(seller)) if seller is not None else None,
        difference_pct=difference_pct,
        verdict=verdict,
        quantity_mismatch=quantity_mismatch,
        notes=notes,
    )
