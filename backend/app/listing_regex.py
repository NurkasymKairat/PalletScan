"""Offline (regex) extractor for OLX pallet listings: quantity, city, whole-lot price.

Used when no LLM provider is configured or when the LLM call fails. Rules are
general (no per-listing hacks):

* Phone numbers, pallet sizes (1200x800, 1200 на 800), weights, years, grades
  ("1 сорт"), addresses ("7 мкр") are masked before any number is read.
* Every remaining number becomes a token with its multiplier (к, тыс, мың, млн),
  currency (тг, тенге, ₸, т., $, USD ...) and unit word (шт, поддонов, дана, pcs ...).
* Quantity = largest pallet count that is not a minimum order ("от 10 шт") or a
  per-unit reference ("за 1 шт").
* Prices are classified as per-pallet ("/шт", "по", "за штуку", "each") or whole
  lot ("за все", "итого", "за 40 шт", "бәріне"). A whole-lot price wins; a single
  per-pallet price is multiplied by the quantity; an unmarked price is resolved
  only when exactly one reading (per pallet or whole lot) gives a plausible
  per-pallet price. Ranges, several different per-pallet prices (per grade) and
  placeholders (0 or 1 тг) give null.
* City: the town/city where the pallets are. Region names ("Алматинская обл.",
  "Алматы облысы"), adjectives ("Каскеленская трасса") and delivery destinations
  ("доставка в Астану") are not locations. A town beats the regional city
  ("Алматы, Каскелен" -> Kaskelen); two different cities -> null.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import Listing

# ---------------------------------------------------------------------------
# Text normalisation and masking
# ---------------------------------------------------------------------------

_SPACES = "\u00a0\u202f\u2009\u2007\u2002\u2003\t"
_DASHES = "\u2013\u2014\u2212"


def _prepare(text: str) -> str:
    """Lower-case, unify spaces/dashes, keep the length (positions stay valid)."""
    out = []
    for ch in text:
        if ch in _SPACES:
            ch = " "
        elif ch in _DASHES:
            ch = "-"
        elif ch in "ёЁ":
            ch = "е"
        else:
            low = ch.lower()
            ch = low if len(low) == 1 else ch
        out.append(ch)
    return "".join(out)


_L = r"[^\W\d_]"  # any letter
_NOT_L = r"(?![^\W\d_])"  # letter boundary on the right

_MASKS = [
    # Kazakhstan phone numbers: +7 7XX XXX XX XX, 8 (7XX) XXX-XX-XX, 87XXXXXXXXX, 8 7XX XXX XXXX
    r"(?:\+\s*7|(?<!\d)[78])[\s\-()]*7\d{2}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)",
    r"(?:\+\s*7|(?<!\d)[78])[\s\-()]*7\d{2}[\s\-()]*\d{3}[\s\-]*\d{4}(?!\d)",
    # Sizes: 1200х800, 800*1200, 1200 x 800 x 145, 1,2х0,8 м (not followed by a currency)
    r"(?<![\d.,])\d+(?:[.,]\d+)?\s*(?:мм|см|mm|cm)?\s*[xх×*]\s*\d+(?:[.,]\d+)?"
    r"(?:\s*[xх×*]\s*\d+(?:[.,]\d+)?)?\s*(?:мм|см|mm|cm|м\b)?"
    r"(?!\s*(?:тг|тенге|теңге|₸|\$|kzt|tg|т\b|т\.))",
    r"(?<!\d)\d{3,4}\s+на\s+\d{3,4}(?!\d)",
    # Weights / loads, distances, durations, percentages
    r"(?<![\d.,])\d+(?:[.,]\d+)?\s*(?:кг|kg|тонн\w*|тн\b|km|км|мин\w*|час\w*|%|лет\b|года?\b|г\.\s*в)",
    # Years: 2023 года, 2023 г., 2023ж
    r"(?<!\d)(?:19|20)\d{2}\s*(?:г\.|гг?\b|год\w*|ж\.?\b|year)",
    # Times: 9:00-18:00, 10:30
    r"(?<!\d)\d{1,2}[:.]\d{2}\s*(?:-|до)\s*\d{1,2}[:.]\d{2}(?!\d)",
    r"(?<!\d)\d{1,2}:\d{2}(?!\d)",
    # Grades: 1 сорт, 2-й сорт, сорт 1, 1-сорт, 2 grade, grade 2
    r"(?<!\d)\d\s*-?\s*(?:й|ой|ый)?\s*(?:сорт\w*|grade)",
    r"(?:сорт\w*|grade)\s*№?\s*\d(?!\d)",
    # Addresses: 7 мкр, мкр. 5, дом 15, д. 3, кв 12, № 4, ул. X 15
    r"(?<!\d)\d+\s*-?\s*(?:мкр\w*|микрорайон\w*|ый\s+мкр)",
    r"(?:мкр\w*\.?|микрорайон\w*|дом|д\.|кв\.?|№|корпус|блок)\s*" + _L + r"*[\s\-]*\d+",
    # Ages / counts of things that are not pallets
    r"(?<!\d)\d+\s*(?:фур\w*|машин\w*|камаз\w*|рейс\w*|слой\w*|ряд\w*|доск\w*|гвозд\w*)",
]
_MASK_RES = [re.compile(p, re.IGNORECASE) for p in _MASKS]


def _mask(text: str) -> str:
    for rx in _MASK_RES:
        text = rx.sub(lambda m: "#" * len(m.group(0)), text)
    return text


# ---------------------------------------------------------------------------
# Number tokens
# ---------------------------------------------------------------------------

_NUM = r"(?<![\d.,#])(\d{1,3}(?:[ .,]\d{3})+(?![\d])|\d+(?:[.,]\d+)?)(?![.,]?\d)"
_MULT = r"(?:\s*(к|k|тыс\.?(?:яч\w*)?|мың|млн\.?|mln|million)" + _NOT_L + r")?"
_CUR_AFTER = (
    r"(?:\s*(тг\.?|тнг\.?|тенге|теңге|₸|kzt|tg|tenge|т\.|т" + _NOT_L
    + r"|\$|usd|долл\w*|у\.\s?е\.?|руб\w*|₽|rub)" + _NOT_L + r")?"
)
_UNIT_WORDS = (
    r"(?:шт\w*|штук\w*|ед\.|единиц\w*|поддон\w*|европоддон\w*|паллет\w*|паллёт\w*|палет\w*"
    r"|дана\w*|pcs|pc|pieces?|pallets?|units?)"
)
_TOKEN_RE = re.compile(_NUM + _MULT + _CUR_AFTER, re.IGNORECASE)
_UNIT_AFTER_NUM = re.compile(
    # Up to two adjectives between the number and the pallet noun ("120 used pallets",
    # "50 б/у евро поддонов"), but not a preposition ("3000 за поддон" is a price).
    r"^\s*(?:(?!(?:за|по|на|для|от|до|for|per|at|each|по)\s)"
    r"(?:б/у|б\.у\.?|" + _L + r"{2,}(?:-" + _L + r"+)?)\s+){0,2}?"
    r"(?:(?<=\s)(?:поддон\w*|европоддон\w*|паллет\w*|палет\w*|pallets?)" + _NOT_L + r")"
    r"|^\s*" + _UNIT_WORDS + _NOT_L,
    re.IGNORECASE,
)
_CUR_BEFORE = re.compile(r"(\$|usd|₸|kzt)\s*$", re.IGNORECASE)

_CURRENCY = {
    "тг": "KZT", "тнг": "KZT", "тенге": "KZT", "теңге": "KZT", "₸": "KZT", "kzt": "KZT",
    "tg": "KZT", "tenge": "KZT", "т": "KZT",
    "$": "USD", "usd": "USD", "у.е": "USD", "уе": "USD",
    "₽": "RUB", "rub": "RUB",
}


def _currency_code(raw: str | None) -> str | None:
    if not raw:
        return None
    r = raw.lower().strip().rstrip(".").replace(" ", "")
    if r.startswith("долл"):
        return "USD"
    if r.startswith("руб"):
        return "RUB"
    return _CURRENCY.get(r)


def _parse_number(num: str, mult: str | None = None) -> float:
    s = num.replace("\u00a0", " ").replace("\u202f", " ").strip()
    if re.fullmatch(r"\d{1,3}(?:[ .,]\d{3})+", s):
        value = float(re.sub(r"[ .,]", "", s))
    else:
        value = float(s.replace(",", "."))
    m = (mult or "").lower().rstrip(".")
    if m in ("к", "k", "мың") or m.startswith("тыс"):
        value *= 1_000
    elif m in ("млн", "mln", "million"):
        value *= 1_000_000
    return value


@dataclass
class _Tok:
    start: int
    end: int  # end of number+multiplier+currency
    num_end: int
    value: float
    has_mult: bool
    currency: str | None
    unit: bool  # followed by a pallet/piece unit word
    range_part: bool = False


def _tokens(t: str) -> list[_Tok]:
    toks: list[_Tok] = []
    for m in _TOKEN_RE.finditer(t):
        try:
            value = _parse_number(m.group(1), m.group(2))
        except ValueError:
            continue
        cur = _currency_code(m.group(3))
        if cur is None:
            mb = _CUR_BEFORE.search(t[max(0, m.start() - 6): m.start()])
            if mb:
                cur = _currency_code(mb.group(1))
        unit = False
        if not m.group(2) and not m.group(3):
            unit = bool(_UNIT_AFTER_NUM.match(t[m.end(1): m.end(1) + 20]))
        toks.append(
            _Tok(m.start(), m.end(), m.end(1), value, bool(m.group(2)), cur, unit)
        )
    # Ranges: "1500-2500 тг", "от 1500 до 2500", "150 000 - 180 000 тенге".
    for a, b in zip(toks, toks[1:]):
        gap = t[a.end: b.start]
        if re.fullmatch(r"\s*(?:-|до|to)\s*", gap) and not a.unit:
            a.range_part = b.range_part = True
            if a.currency is None:
                a.currency = b.currency
            if b.has_mult and not a.has_mult and a.value < 1000:
                a.value *= b.value / max(_parse_number(t[b.start: b.num_end]), 1)
    return toks


# ---------------------------------------------------------------------------
# Quantity
# ---------------------------------------------------------------------------

_QTY_LABEL_BEFORE = re.compile(
    r"(?:количеств\w*|кол-?во|в\s+наличии|наличи\w*|саны|quantity|qty|всего|итого|барлығы"
    r"|около|примерно|приблизительно|шамамен|~|≈|есть|around|about|approx\w*)\s*[:\-=]?\s*$",
    re.IGNORECASE,
)
_QTY_NOUN_BEFORE = re.compile(
    r"(?:поддон\w*|паллет\w*|палет\w*|pallets?)\s*[:\-=]?\s*$", re.IGNORECASE
)
_QTY_EXCLUDE_BEFORE = re.compile(
    r"(?:(?<!" + _L + r")от|(?<!" + _L + r")до|(?<!" + _L + r")по|from|min\w*|миним\w*|кратно)\s*$",
    re.IGNORECASE,
)
_PER_ONE_BEFORE = re.compile(r"(?:за|per|for|цена|a)\s*$", re.IGNORECASE)
_MAX_QTY = 100_000


def _find_quantity(t: str, toks: list[_Tok]) -> int | None:
    values: list[int] = []
    for i, tok in enumerate(toks):
        if tok.currency or tok.has_mult or tok.value != int(tok.value):
            continue
        v = int(tok.value)
        if not 0 < v <= _MAX_QTY:
            continue
        before = t[max(0, tok.start - 25): tok.start]
        after = t[tok.num_end: tok.num_end + 30]
        if tok.unit:
            if _QTY_EXCLUDE_BEFORE.search(before) or tok.range_part:
                continue
            if re.match(r"^\s*" + _UNIT_WORDS + r"\s*[/]", after):  # "5 шт/упак"
                continue
            if v == 1 and (
                _PER_ONE_BEFORE.search(before)
                or re.match(r"^\s*" + _UNIT_WORDS + r"\.?\s*[-=:]?\s*\d", after)
            ):
                continue
            values.append(v)
            continue
        if tok.range_part:
            continue
        # Unit-less numbers: only directly after a quantity label ("кол-во: 75", "паллет 30").
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        followed_by_price = bool(re.match(r"^\s*[\d$₸]", after))
        if _QTY_LABEL_BEFORE.search(before) and not followed_by_price:
            if re.search(r"(?:всего|итого|есть)\s*[:\-=]?\s*$", before) and v >= 1000:
                continue  # "итого 90000" is a price
            values.append(v)
        elif _QTY_NOUN_BEFORE.search(before) and v < 1000 and not followed_by_price:
            if nxt is not None and nxt.start - tok.num_end < 3:
                continue
            values.append(v)
    return max(values) if values else None


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

_ONE = r"(?:1\s*|одн\w*\s*|один\s*|бір\s*)?"
_UNIT_AFTER = re.compile(
    r"^\s*(?:"
    r"(?:/|за|per|for|в|a|an)\s*" + _ONE + _UNIT_WORDS
    + r"|" + _UNIT_WORDS + _NOT_L
    + r"|each|каждый|каждая|бірі|данасы"
    r")",
    re.IGNORECASE,
)
_LOT_AFTER = re.compile(
    r"^\s*[,)]?\s*(?:"
    r"за\s+(?:вс[еію]\w*|весь|всех|партию|лот|всю\s+партию|оптом\s+вс\w*|общ\w*)"
    r"|за\s+(?:все\s+)?(?![01]\s)\d+\s*(?:шт\w*|штук\w*|поддон\w*|паллет\w*|дана\w*|pcs|pallets?)"
    r"|(?:всего|итого|total|in\s+total)(?!\s*[:\-]?\s*(?:около\s+|примерно\s+)?\d+\s*" + _UNIT_WORDS + r")"
    r"|for\s+(?:all|the\s+lot|everything|the\s+whole\w*|\d+)"
    r"|барлығы|бәрі\w*|оптом\s+за\s+вс\w*"
    r")",
    re.IGNORECASE,
)
_UNIT_BEFORE = re.compile(
    r"(?:"
    r"(?<!" + _L + r")по"
    r"|за\s*" + _ONE + r"(?:шт\w*|штук\w*|ед\.?|единиц\w*|поддон\w*|паллет\w*|дана\w*)"
    r"|цена\s+(?:за\s+)?" + _ONE + r"(?:шт\w*|штук\w*|поддон\w*|паллет\w*)"
    r"|(?<!\d)1\s*(?:шт\w*|штук\w*|поддон\w*|паллет\w*|дана\w*)\.?"
    r"|(?<!" + _L + r")от\s+\d+\s*(?:шт\w*|штук\w*|поддон\w*|паллет\w*)"
    r"|данасы|бір\s+данасы|әрқайсысы|каждый|each|(?<!" + _L + r")at|price\s+per\s+" + _L + r"+"
    r")\s*[:\-=]?\s*(?:цена\s*)?[:\-]?\s*$",
    re.IGNORECASE,
)
_LOT_BEFORE = re.compile(
    r"(?:"
    r"итого|всего|общ\w+\s+(?:цена|стоимость|сумма)|сумма|вс[её]\s+за|за\s+вс[еию]\w*"
    r"|за\s+весь\s+лот|за\s+(?:всю\s+)?партию|партия\s+за|лот\s+за|бәріне|барлығы|бәрі\s+үшін"
    r"|total|for\s+(?:all|everything|the\s+lot)|=|(?<!" + _L + r")за"
    r"|(?<!\d)(?:[2-9]|\d{2,})\s*(?:шт\w*|штук\w*|поддон\w*|паллет\w*|дана\w*|pcs)\s*[-=:]"
    r")\s*[:\-=]?\s*$",
    re.IGNORECASE,
)
_PRICE_LABEL_BEFORE = re.compile(
    r"(?:цен\w*|стоимост\w*|баға\w*|price\w*|cost|сумма|итого|всего|отдам\s+за|продам\s+за"
    r"|бәріне|барлығы|(?<!" + _L + r")по|(?<!" + _L + r")за|=|(?<!" + _L + r")at)"
    r"\s*[:\-=]?\s*(?:за\s+(?:шт\w*|вс[её]))?\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_PLACEHOLDER_BEFORE = re.compile(r"(?:договорн|келісім)", re.IGNORECASE)

# Plausible price of ONE used pallet, per currency (inclusive bounds).
_UNIT_RANGE = {"KZT": (300.0, 12_000.0), "USD": (0.6, 25.0), "RUB": (50.0, 2_500.0)}
# A whole-lot price below this is a placeholder ("1 тг", "0 тг").
_MIN_LOT = {"KZT": 100.0, "USD": 1.0, "RUB": 20.0}


@dataclass
class _Price:
    value: float
    kind: str  # unit | lot | unknown
    currency: str
    weak: bool = False


def _cut_clause(before: str) -> str:
    """Keep only the current clause of a look-behind window."""
    idx = max(before.rfind("\n"), before.rfind(";"), before.rfind("!"), before.rfind("?"))
    return before[idx + 1:]


def _classify(t: str, tok: _Tok) -> str:
    after = t[tok.end: tok.end + 30]
    before = _cut_clause(t[max(0, tok.start - 35): tok.start])
    if _UNIT_AFTER.match(after):
        return "unit"
    if _LOT_AFTER.match(after):
        return "lot"
    if _UNIT_BEFORE.search(before):
        return "unit"
    if _LOT_BEFORE.search(before):
        return "lot"
    return "unknown"


def _price_candidates(t: str, toks: list[_Tok]) -> tuple[list[_Price], bool]:
    """Return (candidates, saw_ambiguous_price)."""
    out: list[_Price] = []
    ambiguous = False
    for tok in toks:
        if tok.unit:
            continue
        before = _cut_clause(t[max(0, tok.start - 30): tok.start])
        labelled = bool(_PRICE_LABEL_BEFORE.search(before))
        is_price = tok.currency is not None or tok.has_mult or labelled
        weak = False
        if not is_price:
            # Bare number (e.g. "Поддоны 50 шт. 125000."): weak candidate.
            if tok.value < 300 or tok.range_part:
                continue
            if _QTY_LABEL_BEFORE.search(before) or (
                _QTY_NOUN_BEFORE.search(before) and tok.value < 1000
            ):
                continue
            weak = True
        if tok.range_part:
            ambiguous = True
            continue
        kind = _classify(t, tok)
        # A bare number with an explicit "/шт" or "за все" marker is a real price.
        out.append(_Price(tok.value, kind, tok.currency or "KZT", weak=weak and kind == "unknown"))
    return out, ambiguous


def _plausible_unit(v: float, cur: str) -> bool:
    lo, hi = _UNIT_RANGE.get(cur, _UNIT_RANGE["KZT"])
    return lo <= v <= hi


def _choose_price(cands: list[_Price], qty: int | None) -> tuple[float | None, str | None]:
    if not cands:
        return None, None
    # One currency only: tenge wins over a converted "(~$300)".
    currencies = [c.currency for c in cands if not c.weak]
    cur = "KZT" if "KZT" in currencies or not currencies else currencies[0]
    cands = [c for c in cands if c.currency == cur]
    min_lot = _MIN_LOT.get(cur, 1.0)

    strong = [c for c in cands if not c.weak]
    lots = [c.value for c in strong if c.kind == "lot" and c.value >= min_lot]
    if lots:
        return lots[0], cur
    units = list(dict.fromkeys(c.value for c in strong if c.kind == "unit"))
    if units:
        if len(units) == 1 and qty and units[0] * qty >= min_lot and units[0] > 0:
            return units[0] * qty, cur
        return None, None
    values = list(dict.fromkeys(c.value for c in cands if c.kind != "unit" and c.value > 0))
    if not values:
        return None, None
    if qty:
        if qty == 1 and len(values) == 1:
            return (values[0], cur) if values[0] >= min_lot else (None, None)
        # "2500 ... 125 000" consistent pair -> the lot price.
        for lot in values:
            if any(u != lot and abs(u * qty - lot) <= 0.02 * lot for u in values):
                return lot, cur
        readings: set[tuple[float, str]] = set()
        for v in values:
            if _plausible_unit(v, cur):
                readings.add((v * qty, "unit"))
            if _plausible_unit(v / qty, cur):
                readings.add((v, "lot"))
        if len(readings) == 1:
            total = next(iter(readings))[0]
            return (total, cur) if total >= min_lot else (None, None)
        return None, None
    # No quantity: only an amount too large for one pallet is a lot price.
    hi = _UNIT_RANGE.get(cur, _UNIT_RANGE["KZT"])[1]
    big = [v for v in values if v > hi]
    if len(values) == 1 and big:
        return big[0], cur
    return None, None


# ---------------------------------------------------------------------------
# City
# ---------------------------------------------------------------------------

# (stem regex, canonical name, kind). kind: city | town | district (-> its city).
_PLACES: list[tuple[str, str, str]] = [
    (r"алматы|алма[\s-]?ат|almaty|alma[\s-]?ata", "Almaty", "city"),
    (r"астан|astana|нур[\s-]?султан|нурсултан|nur[\s-]?sultan", "Astana", "city"),
    (r"шымкент|чимкент|shymkent|chimkent", "Shymkent", "city"),
    (r"караганд|қарағанд|karagand|qaragand", "Karaganda", "city"),
    (r"актоб|ақтөбе|актюбинск|aktobe|aqtobe", "Aktobe", "city"),
    (r"актау|ақтау|aktau|aqtau", "Aktau", "city"),
    (r"тараз|taraz", "Taraz", "city"),
    (r"павлодар|pavlodar", "Pavlodar", "city"),
    (r"усть[\s-]?каменогорск|өскемен|оскемен|ust[\s-]?kamenogorsk|oskemen", "Ust-Kamenogorsk", "city"),
    (r"семе[йяе]|семипалатинск|semey|semei", "Semey", "city"),
    (r"атырау|atyrau", "Atyrau", "city"),
    (r"костана|қостана|kostana|qostana", "Kostanay", "city"),
    (r"кызылорд|қызылорд|kyzylord|qyzylord", "Kyzylorda", "city"),
    (r"уральск|uralsk", "Uralsk", "city"),
    (r"петропавл|petropavl", "Petropavlovsk", "city"),
    (r"темиртау|теміртау|temirtau", "Temirtau", "city"),
    (r"туркестан|түркістан|turkestan", "Turkestan", "city"),
    (r"талдыкорган|талдықорған|taldykorgan|taldyqorgan", "Taldykorgan", "city"),
    (r"экибастуз|екібастұз|ekibastuz", "Ekibastuz", "city"),
    (r"кокшетау|көкшетау|kokshetau", "Kokshetau", "city"),
    (r"жезказган|жезқазған|zhezkazgan", "Zhezkazgan", "city"),
    (r"балхаш|балқаш|balkhash", "Balkhash", "city"),
    (r"жанаозен|жаңаөзен|zhanaozen", "Zhanaozen", "city"),
    (r"рудн(?=ом|ый|ого|ом)|rudny", "Rudny", "city"),
    (r"риддер|ridder", "Ridder", "city"),
    (r"степногорск|stepnogorsk", "Stepnogorsk", "city"),
    (r"щучинск|shchuchinsk", "Shchuchinsk", "city"),
    (r"конаев|қонаев|konaev|qonaev|капчага|капшага|қапшағай|kapchagai|kapchagay|kapshagay", "Konaev", "town"),
    # Towns around Almaty / Astana / Shymkent / Karaganda.
    (r"каскелен|қаскелең|kaskelen|qaskelen", "Kaskelen", "town"),
    (r"талгар|талғар|talgar", "Talgar", "town"),
    (r"есик|есік|иссык|esik|issyk", "Esik", "town"),
    (r"узынагаш|ұзынағаш|uzynagash", "Uzynagash", "town"),
    (r"боралдай|boralday|boraldai", "Boralday", "town"),
    (r"отеген[\s-]?батыр|өтеген[\s-]?батыр|otegen[\s-]?batyr", "Otegen Batyr", "town"),
    (r"жаркент|zharkent", "Zharkent", "town"),
    (r"текели|tekeli", "Tekeli", "town"),
    (r"шелек|shelek", "Shelek", "town"),
    (r"косшы|қосшы|kosshy|qosshy", "Kosshy", "town"),
    (r"шортанды|shortandy", "Shortandy", "town"),
    (r"сарыагаш|сарыағаш|saryagash", "Saryagash", "town"),
    (r"ленгер|lenger", "Lenger", "town"),
    (r"кентау|kentau", "Kentau", "town"),
    (r"шахтинск|shakhtinsk", "Shakhtinsk", "town"),
    (r"саран(?=ь|и|ью|\b)|saran(?=\b)", "Saran", "town"),
    (r"аксай|aksai", "Aksai", "town"),
    # Districts (only with a district word after them).
    (r"алмалинск|алмалы|ауэзовск|әуезов|бостандыкск|бостандық|жетысуск|медеуск|медеу"
     r"|наурызбайск|наурызбай|турксибск|түрксіб|алатауск|almaly|auezov|bostandyk|zhetysu"
     r"|medeu|nauryzbay|turksib|alatau", "Almaty", "district"),
    (r"сарыаркинск|сарыарқа|байконурск|байқоңыр|saryarka|baikonur", "Astana", "district"),
]
_PLACE_RES = [
    (re.compile(r"(?<![^\W\d_])(?:" + p + r")(" + _L + r"*)", re.IGNORECASE), name, kind)
    for p, name, kind in _PLACES
]
_ADJ_END = re.compile(r"(?:ск|цк)(?:ий|ая|ой|ое|ого|ую|ие|их|им|ому|ими|ом)$")
_ADJ_ONLY = re.compile(r"^(?:ий|ая|ой|ое|ого|ую|ие|их|им|ому|ими|ая)$")
_DISTRICT_AFTER = re.compile(r"^[\s,.)(-]*(?:р-н|р\.|р-он|район\w*|ауданы|district)", re.IGNORECASE)
_REGION_AFTER = re.compile(r"^[\s,.-]*(?:обл\w*|облыс\w*|region|oblast)", re.IGNORECASE)
_STREET_BEFORE = re.compile(
    r"(?:ул\.?|улиц\w*|пр\.?|просп\w*|пр-т|трасс\w*|тракт\w*|шоссе|көшесі|даңғылы|st\.?|street|мкр\.?)\s*$",
    re.IGNORECASE,
)
_REMOTE_BEFORE = re.compile(
    r"(?:достав\w*|привез\w*|привоз\w*|отправ\w*|возим|везем|жеткіз\w*|deliver\w*|shipping)"
    r"(?:(?:\s+|,\s*|\s*-\s*)\S+){0,4}\s*$"
    r"|(?:(?<!" + _L + r")от|(?<!" + _L + r")до|рядом\s+с|недалеко\s+от|from|near)\s+$",
    re.IGNORECASE,
)
_LOCAL_DELIVERY_BEFORE = re.compile(r"(?<!" + _L + r")по\s+$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?;\n](?=\s)")
_ABBREV = re.compile(r"(?:^|[\s(,])(?:г|гор|обл|ул|мкр|пр|р-н|д|кв|с|п|пос|т|тг|шт)$")


def _clause_before(t: str, start: int, width: int = 45) -> str:
    lo = max(0, start - width)
    window = t[lo:start]
    cut = 0
    for m in _SENTENCE_END.finditer(window):
        if window[m.start()] == "." and _ABBREV.search(window[: m.start()]):
            continue
        cut = m.end()
    return window[cut:]


def _place_mentions(t: str) -> list[tuple[int, str, str, str]]:
    """(position, canonical, kind, context) where context is primary|local|remote."""
    found: list[tuple[int, str, str, str]] = []
    for rx, name, kind in _PLACE_RES:
        for m in rx.finditer(t):
            word = m.group(0)
            suffix = m.group(1)
            after = t[m.end(): m.end() + 20]
            if kind == "district":
                if not _DISTRICT_AFTER.match(after):
                    continue
            else:
                if _ADJ_END.search(word) and (
                    not re.search(r"(?:ск|цк)$", word[: len(word) - len(suffix)]) or _ADJ_ONLY.match(suffix)
                ):
                    continue  # adjective: "Алматинская обл.", "Каскеленская трасса"
                if len(suffix) > 5:
                    continue
                if _REGION_AFTER.match(after):
                    continue  # "Алматы облысы", "Almaty region"
            before = _clause_before(t, m.start())
            if _STREET_BEFORE.search(before):
                continue
            if _LOCAL_DELIVERY_BEFORE.search(before) and re.search(r"достав|возим|delivery", before):
                ctx = "local"
            elif _REMOTE_BEFORE.search(before):
                ctx = "remote"
            else:
                ctx = "primary"
            found.append((m.start(), name, "city" if kind == "district" else kind, ctx))
    found.sort()
    return found


def _find_city(t: str) -> str | None:
    mentions = _place_mentions(t)
    primary = [(n, k) for _, n, k, c in mentions if c == "primary"]
    if primary:
        towns = list(dict.fromkeys(n for n, k in primary if k == "town"))
        cities = list(dict.fromkeys(n for n, k in primary if k == "city"))
        if len(towns) == 1:
            return towns[0]
        if towns:
            return None
        return cities[0] if len(cities) == 1 else None
    local = list(dict.fromkeys(n for _, n, _, c in mentions if c == "local"))
    return local[0] if len(local) == 1 else None


def normalize_city(text: str | None) -> str | None:
    """Canonical English city name found in free text (or a single city name), else None."""
    if not text or not str(text).strip():
        return None
    return _find_city(_prepare(str(text)))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def regex_extract_listing(text: str) -> Listing:
    """Offline extractor for OLX listing text (Russian / Kazakh / English)."""
    if not text or not text.strip():
        return Listing()
    prepared = _prepare(text)
    city = _find_city(prepared)
    t = _mask(prepared)
    toks = _tokens(t)
    qty = _find_quantity(t, toks)
    cands, _ = _price_candidates(t, toks)
    price, currency = _choose_price(cands, qty)
    if price is not None and not (0 < price < 1e11):
        price, currency = None, None
    return Listing(
        claimed_quantity=qty,
        city=city,
        seller_price=int(round(price)) if price is not None else None,
        currency=currency if price is not None else None,
    )
