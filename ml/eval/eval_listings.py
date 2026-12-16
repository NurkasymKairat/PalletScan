#!/usr/bin/env python3
"""Evaluate listing-text extraction (app.llm.extract_listing) against hand-labelled OLX lots.

Input: JSONL, one lot per line:
    {"id": "lot01", "text": "<listing text>",
     "expected": {"claimed_quantity": 120, "city": "Алматы", "seller_price": 360000}}

Scoring:
  claimed_quantity  exact match (None == None counts as correct)
  city              case/whitespace/punctuation-insensitive, Cyrillic transliterated
                    (Алматы == Almaty == " ALMATY "), plus a few known aliases
  seller_price      within 1% of the expected whole-lot price

Example:
    python ml/eval/eval_listings.py --data ml/eval/data/listings.jsonl
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.common import DATA_DIR, RESULTS_DIR, fmt, md_table, read_jsonl, to_dict, write_outputs  # noqa: E402
from eval.metrics import within_pct  # noqa: E402

FIELDS = ("claimed_quantity", "city", "seller_price")
PRICE_TOL = 0.01

_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    # Kazakh letters
    "ә": "a", "ғ": "g", "қ": "k", "ң": "n", "ө": "o", "ұ": "u", "ү": "u", "һ": "h", "і": "i",
}
# canonical forms after normalization -> canonical city
_ALIASES = {
    "almaaty": "almaty", "almaata": "almaty", "alma ata": "almaty",
    "nursultan": "astana", "akmola": "astana", "tselinograd": "astana",
    "shimkent": "shymkent", "chimkent": "shymkent",
    "karaganda": "karaganda", "qaragandy": "karaganda", "karagandy": "karaganda",
    "oskemen": "ustkamenogorsk", "uskemen": "ustkamenogorsk",
    "semey": "semei", "semipalatinsk": "semei",
    "aktobe": "aktobe", "aqtobe": "aktobe", "aktyubinsk": "aktobe",
    "kostanay": "kostanai", "qostanay": "kostanai",
    "atyrau": "atyrau", "pavlodar": "pavlodar", "taraz": "taraz", "zhambyl": "taraz",
}
_CITY_PREFIX = re.compile(r"^(g|gor|gorod|city)\s+")


def normalize_city(value: Any) -> str | None:
    """Canonical comparable form of a city name; None/empty -> None."""
    if value is None:
        return None
    s = unicodedata.normalize("NFKC", str(value)).lower().strip()
    s = "".join(_TRANSLIT.get(ch, ch) for ch in s)
    s = s.replace("kh", "h").replace("q", "k")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = _CITY_PREFIX.sub("", s)
    if not s:
        return None
    joined = s.replace(" ", "")
    return _ALIASES.get(s) or _ALIASES.get(joined) or joined


def city_equal(pred: Any, expected: Any) -> bool:
    return normalize_city(pred) == normalize_city(expected)


def quantity_equal(pred: Any, expected: Any) -> bool:
    if pred is None or expected is None:
        return pred is None and expected is None
    try:
        return int(pred) == int(expected)
    except (TypeError, ValueError):
        return False


def price_equal(pred: Any, expected: Any, tol: float = PRICE_TOL) -> bool:
    try:
        p = None if pred is None else float(pred)
        e = None if expected is None else float(expected)
    except (TypeError, ValueError):
        return False
    return within_pct(p, e, tol)


CHECKS = {"claimed_quantity": quantity_equal, "city": city_equal, "seller_price": price_equal}


def run(rows: list[dict], extract: Callable[[str], Any], log=print) -> dict:
    per_lot, ok_counts, all_ok = [], {f: 0 for f in FIELDS}, 0
    for row in rows:
        expected = row.get("expected") or {}
        error = None
        try:
            got = to_dict(extract(row["text"]))
        except Exception as e:  # an extraction crash counts as all fields wrong
            got, error = {}, f"{type(e).__name__}: {e}"
            log(f"WARNING: extraction failed for {row.get('id')}: {error}")
        res = {f: bool(CHECKS[f](got.get(f), expected.get(f))) if error is None else False for f in FIELDS}
        for f in FIELDS:
            ok_counts[f] += res[f]
        all_ok += all(res.values())
        per_lot.append({"id": row.get("id"), "correct": res, "expected": {f: expected.get(f) for f in FIELDS},
                        "predicted": {f: got.get(f) for f in FIELDS}, "error": error})
    n = len(rows)
    return {
        "n_lots": n,
        "field_accuracy": {f: (ok_counts[f] / n if n else None) for f in FIELDS},
        "all_fields_correct_rate": all_ok / n if n else None,
        "price_tolerance": PRICE_TOL,
        "errors": sum(1 for r in per_lot if r["error"]),
        "per_lot": per_lot,
    }


def to_markdown(m: dict, title: str = "Listing extraction") -> str:
    fa = m["field_accuracy"]
    out = [f"### {title}", ""]
    if m.get("data"):
        out += [f"Data: `{m['data']}`, lots: {m['n_lots']}", ""]
    out.append(md_table(["Field", "Accuracy"], [
        ["Quantity (exact)", fmt(fa["claimed_quantity"], pct=True)],
        ["City (normalized)", fmt(fa["city"], pct=True)],
        ["Seller price (within 1%)", fmt(fa["seller_price"], pct=True)],
        ["**All fields correct**", fmt(m["all_fields_correct_rate"], pct=True)],
    ]))
    wrong = [r for r in m["per_lot"] if not all(r["correct"].values())]
    if wrong:
        out += ["", "Errors:", ""]
        rows = []
        for r in wrong[:30]:
            bad = [f for f in FIELDS if not r["correct"][f]]
            rows.append([r["id"], ", ".join(bad),
                         "; ".join(f"{f}: {r['predicted'][f]!r} vs {r['expected'][f]!r}" for f in bad)
                         if not r["error"] else r["error"]])
        out.append(md_table(["Lot", "Wrong fields", "Predicted vs expected"], rows))
    return "\n".join(out)


def default_data_path() -> Path:
    real = DATA_DIR / "listings.jsonl"
    return real if real.exists() else DATA_DIR / "listings.example.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None,
                    help="JSONL file (default: eval/data/listings.jsonl, else listings.example.jsonl)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    a = ap.parse_args(argv)
    data = a.data or default_data_path()
    from eval.common import backend_extract_listing

    metrics = run(read_jsonl(data), backend_extract_listing())
    metrics["data"] = str(data)
    md = to_markdown(metrics)
    write_outputs(metrics, md, a.out_dir / "listings.json", a.out_dir / "listings.md")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
