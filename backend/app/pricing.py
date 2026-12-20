"""Deterministic lot pricing. Pure functions, no LLM involved."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from . import config, texts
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
_SIZE_RE = re.compile(r"[1-9][0-9]{2,3}x[1-9][0-9]{2,3}")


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

    # Price per unsorted pallet by pallet size (the model does not see the size; the user picks
    # it for the whole lot). Optional: without it the flat unsorted_price is used and no size can
    # be chosen. The default size's price is the unsorted price.
    size_prices: dict[str, int] = {}
    default_size: str | None = None
    raw_sizes = raw.get("size_prices")
    if raw_sizes is not None:
        if not isinstance(raw_sizes, dict) or not raw_sizes:
            raise PriceTableError(f"{source}: 'size_prices' must be a non-empty mapping SIZE: price")
        for key, price in raw_sizes.items():
            size = str(key).strip().lower()
            if not _SIZE_RE.fullmatch(size):
                raise PriceTableError(
                    f"{source}: size_prices key {key!r} must look like 1200x800 (millimetres)"
                )
            value = _number(price, f"size_prices.{size}", minimum=0)
            if value > 1e9:
                raise PriceTableError(f"{source}: price for size {size} is implausibly large")
            size_prices[size] = int(round(value))
        wanted = raw.get("default_size")
        if wanted is None:
            default_size = next(iter(size_prices))
        else:
            default_size = str(wanted).strip().lower()
            if default_size not in size_prices:
                raise PriceTableError(
                    f"{source}: default_size {wanted!r} is not one of size_prices ({', '.join(size_prices)})"
                )
        if unsorted is None:
            unsorted = size_prices[default_size]
        elif unsorted != size_prices[default_size]:
            raise PriceTableError(
                f"{source}: unsorted_price ({unsorted}) must equal the price of default_size "
                f"{default_size} ({size_prices[default_size]}), or be removed"
            )
    elif raw.get("default_size") is not None:
        raise PriceTableError(f"{source}: default_size is set but size_prices is missing")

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
    return {"currency": currency, "prices": clean, "unsorted_price": unsorted, "size_prices": size_prices,
            "default_size": default_size, "settings": settings}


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


class UnknownSizeError(ValueError):
    """A pallet size that the price table does not have (a client error: 422)."""


def resolve_size(table: dict, size: str | None) -> str | None:
    """The pallet size used for unsorted pallets: `size` if the table has it, the table's default
    size when `size` is None, None when the table has no sizes. UnknownSizeError otherwise."""
    sizes = table.get("size_prices") or {}
    if size is None:
        return table.get("default_size") if sizes else None
    key = size.strip().lower()
    if not sizes:
        raise UnknownSizeError(
            f"pallet_size {size!r} cannot be used: the price table has no pallet sizes (size_prices)"
        )
    if key not in sizes:
        raise UnknownSizeError(f"unknown pallet_size {size!r}; available: {', '.join(sizes)}")
    return key


def size_options(table: dict) -> list[dict]:
    """[{"size": "1200x800", "price": 2000}, ...] in table order; empty without size_prices."""
    return [{"size": k, "price": v} for k, v in (table.get("size_prices") or {}).items()]


def unsorted_unit_price(table: dict, size: str | None = None) -> int:
    """Price per unsorted pallet for a resolved size (None: the flat unsorted_price)."""
    if size is not None:
        return int(table["size_prices"][size])
    return unsorted_price(table)


def _unit_price(table: dict, ptype: str, grade: str, size: str | None = None) -> int:
    if ptype == config.UNKNOWN and grade == config.UNKNOWN:
        return unsorted_unit_price(table, size)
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


def summarize(detections, price_table: dict | None = None, *, pallet_size: str | None = None) -> Summary:
    """Count pallets per type x grade and attach unit prices.

    `detections`: a list of detections (one per pallet) or a mapping (type, grade) -> count.
    `pallet_size`: size of the unsorted pallets (None: the table's default size)."""
    table = price_table if price_table is not None else load_price_table()
    size = resolve_size(table, pallet_size)
    counts = class_counts(detections)
    by_class: list[ClassSummary] = []
    # Stable order: the YOLO class order, then unsorted pallets (count-only model).
    keys = [(t, g) for t in config.PALLET_TYPES for g in config.PALLET_GRADES]
    keys.append((config.UNKNOWN, config.UNKNOWN))
    for ptype, grade in keys:
        n = counts.get((ptype, grade), 0)
        if n == 0:
            continue
        unit = _unit_price(table, ptype, grade, size)
        by_class.append(
            ClassSummary(type=ptype, grade=grade, count=n, unit_price=unit, subtotal=n * unit)
        )
    return Summary(total=sum(c.count for c in by_class), by_class=by_class)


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


VERDICT_LABEL = texts.En.VERDICT


def where_detected(n_photos: int, lang: str | None = None) -> str:
    """'in the photo' / 'in the 3 included photos' for notes and explanations."""
    return texts.get(lang).where_detected(n_photos)


def price_lot(
    detections,
    listing: Listing | None = None,
    price_table: dict | None = None,
    *,
    n_photos: int = 1,
    pallet_size: str | None = None,
    lang: str | None = None,
) -> PricingResult:
    """Suggested purchase price = sum(count x unit buy price) over detected pallets.

    Compares the seller's whole-lot price (if any) with it to produce a verdict.
    When the claimed quantity does not match the photo, the lot price is not
    compared with the price of the photographed pallets (that comparison would be
    meaningless); a per-pallet comparison is given in the notes instead and the
    verdict is "unknown". Nothing is silently rescaled.

    `detections` are all detections of the lot (several photos are summed by the
    caller); `n_photos` is how many included photos they come from (wording only).
    `pallet_size` is the size of the unsorted pallets (None: the table's default size; only
    unsorted pallets depend on it). `lang` ("en" or "ru") is the language of the notes.
    """
    table = price_table if price_table is not None else load_price_table()
    tx = texts.get(lang)
    settings = _settings(table)
    currency = str(table.get("currency", "KZT")).upper()
    size = resolve_size(table, pallet_size)
    summary = summarize(detections, table, pallet_size=size)
    detected = summary.total
    suggested = sum(c.subtotal for c in summary.by_class)
    avg = round(suggested / detected, 2) if detected else None
    notes: list[str] = []

    unsorted = sum(c.count for c in summary.by_class if c.type == config.UNKNOWN)
    if unsorted:
        notes.append(tx.unsorted_note(unsorted_unit_price(table, size), currency, size, unsorted, detected))

    if n_photos == 0:
        notes.append(tx.no_photos())
    elif detected == 0:
        notes.append(tx.no_pallets(n_photos))

    # ---- claimed quantity
    claimed = listing.claimed_quantity if listing else None
    if claimed is not None and not 0 < claimed <= MAX_CLAIMED_QUANTITY:
        notes.append(tx.implausible_quantity(claimed))
        claimed = None

    quantity_mismatch = False
    if claimed is not None:
        diff = claimed - detected
        if abs(diff) > quantity_tolerance(detected, settings):
            quantity_mismatch = True
            notes.append(tx.quantity_mismatch(claimed, detected, n_photos))
            if diff > 0 and avg is not None:
                notes.append(tx.extrapolated(claimed, unsorted == detected, avg * claimed, avg, currency))

    # ---- seller price: validate and bring to the table currency
    seller: float | None = None
    raw_seller = listing.seller_price if listing else None
    if raw_seller is not None:
        listing_cur = ((listing.currency if listing else None) or currency).upper()
        if raw_seller <= 0:
            notes.append(tx.seller_placeholder(raw_seller))
        elif raw_seller > MAX_SELLER_PRICE:
            notes.append(tx.seller_too_large())
        elif listing_cur != currency:
            rate = settings.get("exchange_rates", {}).get(listing_cur)
            if rate:
                seller = raw_seller * rate
                notes.append(tx.seller_converted(raw_seller, listing_cur, rate, currency, seller))
            else:
                notes.append(tx.seller_other_currency(listing_cur, currency))
        else:
            seller = float(raw_seller)
    elif listing is not None:
        notes.append(tx.no_seller_price())

    # ---- comparison
    difference_pct: float | None = None
    verdict = "unknown"
    if seller is not None and suggested <= 0:
        if detected:
            notes.append(tx.suggested_zero())
    elif seller is not None and quantity_mismatch:
        if claimed and avg:
            per = seller / claimed
            pct = (per - avg) / avg * 100
            would = _verdict(round(pct, 1), settings)
            notes.append(tx.per_pallet(per, seller, claimed, avg, currency, unsorted == detected, pct, would,
                                       n_photos))
        notes.append(tx.no_verdict_mismatch(n_photos))
    elif seller is not None:
        ratio = float(settings.get("implausible_ratio", _DEFAULT_IMPLAUSIBLE_RATIO))
        difference_pct = round((seller - suggested) / suggested * 100, 1)
        if seller > suggested * ratio or seller * ratio < suggested:
            notes.append(tx.implausible_ratio(ratio))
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
        pallet_size=size,
        notes=notes,
    )
