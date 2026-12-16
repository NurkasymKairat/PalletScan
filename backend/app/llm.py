"""LLM providers and listing extraction.

Provider is chosen by LLM_PROVIDER = openai (default) | anthropic | none. When the
key for the chosen provider is missing, the "none" behaviour is used: a regex-based
extractor that works fully offline. SDKs are imported lazily (extra `[llm]`).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Protocol

from . import config
from .schemas import Listing

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Shared schema for listing fields (used for structured output and as a tool).
# ---------------------------------------------------------------------------

LISTING_FIELDS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "claimed_quantity": {
            "type": ["integer", "null"],
            "description": "Total number of pallets offered in the listing, or null if not stated.",
        },
        "city": {
            "type": ["string", "null"],
            "description": "City where the pallets are located (English name, e.g. Almaty), or null.",
        },
        "seller_price": {
            "type": ["number", "null"],
            "description": "Price for the WHOLE lot, or null if only a per-pallet price is given.",
        },
        "unit_price": {
            "type": ["number", "null"],
            "description": "Price per single pallet if stated, else null.",
        },
        "currency": {
            "type": ["string", "null"],
            "description": "ISO currency code of the prices, KZT for tenge (тг, тенге, ₸). Null if no price.",
        },
    },
    "required": ["claimed_quantity", "city", "seller_price", "unit_price", "currency"],
    "additionalProperties": False,
}

EXTRACTION_SYSTEM_PROMPT = (
    "You extract structured fields from second-hand pallet listings posted on OLX Kazakhstan. "
    "Listings may be in Russian, Kazakh or English. Prices are usually in tenge (тг, тенге, теңге, ₸ = KZT); "
    "'150к' or '150 тыс' means 150000. "
    "claimed_quantity is the total number of pallets offered (e.g. '50 шт', '200 поддонов', '30 дана'). "
    "seller_price is the price for the whole lot ('за всё', 'за партию'). If the listing gives only a "
    "per-pallet price (e.g. '2500 тг/шт', 'по 2500'), put it in unit_price and leave seller_price null. "
    "Use null for anything not stated; never guess."
)


# ---------------------------------------------------------------------------
# Regex fallback extractor
# ---------------------------------------------------------------------------

_CITIES: list[tuple[str, str]] = [
    # (regex stem, canonical English name). Order matters only for overlapping stems.
    (r"алма[\s-]?ат|алмат|almaty|alma[\s-]?ata", "Almaty"),
    (r"астан|astana|нур[\s-]?султан|nur[\s-]?sultan", "Astana"),
    (r"шымкент|чимкент|shymkent", "Shymkent"),
    (r"караганд|қарағанд|karagand", "Karaganda"),
    (r"актоб|ақтөбе|aktobe", "Aktobe"),
    (r"актау|ақтау|aktau", "Aktau"),
    (r"тараз|taraz", "Taraz"),
    (r"павлодар|pavlodar", "Pavlodar"),
    (r"усть[\s-]?каменогорск|өскемен|оскемен|ust[\s-]?kamenogorsk|oskemen", "Ust-Kamenogorsk"),
    (r"семе[йя]|семипалатинск|semey", "Semey"),
    (r"атырау|atyrau", "Atyrau"),
    (r"костана|қостана|kostanay", "Kostanay"),
    (r"кызылорд|қызылорд|kyzylorda", "Kyzylorda"),
    (r"уральск|\bорал\b|uralsk|\boral\b", "Uralsk"),
    (r"петропавл|petropavl", "Petropavlovsk"),
    (r"темиртау|теміртау|temirtau", "Temirtau"),
    (r"туркестан|түркістан|turkestan", "Turkestan"),
    (r"талдыкорган|талдықорған|taldykorgan", "Taldykorgan"),
    (r"экибастуз|екібастұз|ekibastuz", "Ekibastuz"),
    (r"кокшетау|көкшетау|kokshetau", "Kokshetau"),
    (r"жезказган|жезқазған|zhezkazgan", "Zhezkazgan"),
]
_CITY_RES = [(re.compile(p, re.IGNORECASE), name) for p, name in _CITIES]

_NUM = r"(\d{1,3}(?:[   .]\d{3})+|\d+(?:[.,]\d+)?)"
_MULT = r"(?:\s*(к|k|тыс|тысяч\w*|мың|млн)\b\.?)?"
_CUR = r"(тг|тенге|теңге|₸|kzt|tg|tenge)"
_UNIT_WORDS = r"(?:шт|штук\w*|ед|поддон\w*|паллет\w*|паллёт\w*|pcs|pc|pieces?|pallets?|дана)"

_PRICE_RE = re.compile(_NUM + _MULT + r"\s*" + _CUR + r"(?![a-zа-яё])", re.IGNORECASE)
_LABELED_PRICE_RE = re.compile(
    r"(?:цена|стоимость|баға|бағасы|price)\s*[:\-–—]?\s*(?:по\s+)?" + _NUM + _MULT, re.IGNORECASE
)
_QTY_RE = re.compile(r"(?<![/\d])" + _NUM + r"\s*" + _UNIT_WORDS + r"(?![a-zа-яё])", re.IGNORECASE)
_QTY_LABEL_RE = re.compile(
    r"(?:количество|кол-?во|в наличии|саны|quantity|qty)\s*[:\-–—]?\s*(\d[\d  ]*)", re.IGNORECASE
)
_PER_UNIT_AFTER = re.compile(
    r"^\s*(?:(?:/|за\s*(?:1\s*|одн\w*\s*)?|per\s*|for\s+(?:1|one|each)\s*)" + _UNIT_WORDS + r"|each)",
    re.IGNORECASE,
)
_PER_UNIT_BEFORE = re.compile(
    r"(?:\bпо|за\s*(?:1\s*)?(?:шт\w*|поддон\w*|паллет\w*)\s*[:\-]?)\s*$", re.IGNORECASE
)
_LOT_AFTER = re.compile(
    r"^\s*(?:за\s+(?:вс[её]|все|всю|весь|всех|партию|лот|оптом|общую)|всего|total|for\s+all|for\s+the\s+lot|барлығы)",
    re.IGNORECASE,
)
_LOT_BEFORE = re.compile(
    r"(?:итого|всего|общая\s+(?:цена|стоимость)|вс[её]\s+за|за\s+вс[её]|за\s+партию|оптом|total|барлығы)\s*[:\-–—]?\s*$",
    re.IGNORECASE,
)
_USD_RE = re.compile(r"(\$\s*" + _NUM + r"|" + _NUM + r"\s*(?:\$|usd|долл\w*))", re.IGNORECASE)

# An unmarked price at or below this (KZT) with a known quantity > 1 is treated as per-pallet.
_UNIT_PRICE_HEURISTIC_MAX = 15000


def _parse_number(num: str, mult: str | None = None) -> float:
    s = num.replace(" ", " ").replace(" ", " ")
    if re.fullmatch(r"\d{1,3}(?:[ .]\d{3})+", s):
        value = float(re.sub(r"[ .]", "", s))
    else:
        value = float(s.replace(",", "."))
    m = (mult or "").lower().rstrip(".")
    if m in ("к", "k", "мың") or m.startswith("тыс"):
        value *= 1_000
    elif m in ("млн", "mln", "m"):
        value *= 1_000_000
    return value


def normalize_city(text: str | None) -> str | None:
    if not text:
        return None
    best: tuple[int, str] | None = None
    for rx, name in _CITY_RES:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


def _find_quantity(text: str) -> int | None:
    values: list[int] = []
    for m in _QTY_RE.finditer(text):
        # Skip "5 шт/упак"-style ratios.
        if text[m.end(): m.end() + 1] == "/":
            continue
        # Skip "за 1 шт"-style unit references.
        if m.group(1) == "1" and re.search(
            r"(?:за|per|for)\s*$", text[max(0, m.start() - 6): m.start()], re.IGNORECASE
        ):
            continue
        try:
            values.append(int(_parse_number(m.group(1))))
        except ValueError:
            continue
    for m in _QTY_LABEL_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if digits:
            values.append(int(digits))
    values = [v for v in values if 0 < v < 100_000]
    return max(values) if values else None


def _classify(text: str, start: int, end: int) -> str:
    after = text[end: end + 25]
    before = text[max(0, start - 25): start]
    if _PER_UNIT_AFTER.search(after) or _PER_UNIT_BEFORE.search(before):
        return "unit"
    if _LOT_AFTER.search(after) or _LOT_BEFORE.search(before):
        return "lot"
    return "unknown"


def regex_extract_listing(text: str) -> Listing:
    """Offline extractor for OLX listing text (Russian / Kazakh / English)."""
    if not text or not text.strip():
        return Listing()
    qty = _find_quantity(text)
    city = normalize_city(text)

    candidates: list[tuple[float, str]] = []
    spans: list[tuple[int, int]] = []
    for m in _PRICE_RE.finditer(text):
        value = _parse_number(m.group(1), m.group(2))
        candidates.append((value, _classify(text, m.start(), m.end())))
        spans.append(m.span())
    for m in _LABELED_PRICE_RE.finditer(text):
        if any(s <= m.start(1) < e for s, e in spans):
            continue
        value = _parse_number(m.group(1), m.group(2))
        candidates.append((value, _classify(text, m.start(1), m.end())))

    currency: str | None = "KZT" if candidates else None
    if not candidates:
        for m in _USD_RE.finditer(text):
            num = m.group(2) or m.group(3)
            candidates.append((_parse_number(num), _classify(text, m.start(), m.end())))
        if candidates:
            currency = "USD"

    seller_price: float | None = None
    lots = [v for v, k in candidates if k == "lot"]
    units = [v for v, k in candidates if k == "unit"]
    unknown = [v for v, k in candidates if k == "unknown"]
    if lots:
        seller_price = max(lots)
    elif units and qty:
        seller_price = min(units) * qty
    elif unknown:
        value = max(unknown)
        if qty and qty > 1 and currency == "KZT" and value <= _UNIT_PRICE_HEURISTIC_MAX:
            seller_price = value * qty
        else:
            seller_price = value
    if seller_price is None:
        currency = None

    return Listing(
        claimed_quantity=qty,
        city=city,
        seller_price=int(round(seller_price)) if seller_price is not None else None,
        currency=currency,
    )


def listing_from_fields(fields: dict[str, Any]) -> Listing:
    """Normalize LLM-provided fields into a Listing (deterministic arithmetic here)."""

    def _num(v: Any) -> float | None:
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            try:
                return _parse_number(str(v).strip())
            except ValueError:
                return None

    qty = _num(fields.get("claimed_quantity"))
    qty_i = int(round(qty)) if qty is not None and qty > 0 else None
    seller = _num(fields.get("seller_price"))
    unit = _num(fields.get("unit_price"))
    if seller is None and unit is not None and qty_i:
        seller = unit * qty_i
    if seller is not None and seller <= 0:
        seller = None
    raw_city = fields.get("city")
    city = normalize_city(raw_city) or (str(raw_city).strip() or None if raw_city else None)
    currency = fields.get("currency")
    currency = str(currency).strip().upper() if currency else None
    if currency in ("ТГ", "ТЕНГЕ", "₸", "TG", "TENGE"):
        currency = "KZT"
    if seller is not None and not currency:
        currency = "KZT"
    return Listing(
        claimed_quantity=qty_i,
        city=city,
        seller_price=int(round(seller)) if seller is not None else None,
        currency=currency if seller is not None else None,
    )


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------

ToolHandler = Callable[[str, dict], dict]


class LLMProvider(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict, schema_name: str) -> dict: ...

    def run_tools(
        self, system: str, user: str, tools: list[dict], handler: ToolHandler, max_steps: int
    ) -> str: ...


def _tool_output(handler: ToolHandler, name: str, args: dict) -> tuple[str, bool]:
    try:
        return json.dumps(handler(name, args), ensure_ascii=False), False
    except Exception as exc:  # report tool errors back to the model
        log.warning("tool %s failed: %s", name, type(exc).__name__)
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


class OpenAIProvider:
    name = "openai"

    def __init__(self, client: Any = None, model: str | None = None):
        self._client = client
        self.model = model or config.openai_model()

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # optional dependency

            self._client = OpenAI(timeout=config.llm_timeout())
        return self._client

    def complete_json(self, system: str, user: str, schema: dict, schema_name: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        )
        msg = resp.choices[0].message
        if getattr(msg, "refusal", None):
            raise LLMError("model refused")
        return json.loads(msg.content or "{}")

    def run_tools(
        self, system: str, user: str, tools: list[dict], handler: ToolHandler, max_steps: int
    ) -> str:
        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                    "strict": True,
                },
            }
            for t in tools
        ]
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        for _ in range(max_steps):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=oa_tools, tool_choice="auto"
            )
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                return (msg.content or "").strip()
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments},
                        }
                        for c in calls
                    ],
                }
            )
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                if not isinstance(args, dict):
                    out = json.dumps({"error": "invalid JSON arguments"})
                else:
                    out, _ = _tool_output(handler, c.function.name, args)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        raise LLMError("tool loop did not finish within max_steps")


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client: Any = None, model: str | None = None):
        self._client = client
        self.model = model or config.anthropic_model()
        self.effort = config.anthropic_effort()
        self.fallbacks = config.anthropic_fallbacks()

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic  # optional dependency

            self._client = anthropic.Anthropic(timeout=config.llm_timeout())
        return self._client

    def _create(self, **kwargs: Any) -> Any:
        kwargs.setdefault("model", self.model)
        kwargs.setdefault("max_tokens", 16000)
        output_config = dict(kwargs.pop("output_config", {}) or {})
        if self.effort:
            output_config.setdefault("effort", self.effort)
        if output_config:
            kwargs["output_config"] = output_config
        if self.fallbacks:
            # Server-side refusal fallback (beta): rerun on a fallback model if declined.
            return self.client.beta.messages.create(
                betas=[config.ANTHROPIC_FALLBACK_BETA], fallbacks=self.fallbacks, **kwargs
            )
        return self.client.messages.create(**kwargs)

    @staticmethod
    def _text(resp: Any) -> str:
        return "\n".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text" and b.text
        ).strip()

    def complete_json(self, system: str, user: str, schema: dict, schema_name: str) -> dict:
        resp = self._create(
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        if resp.stop_reason == "refusal":
            raise LLMError("model refused")
        if resp.stop_reason == "max_tokens":
            raise LLMError("response truncated")
        return json.loads(self._text(resp) or "{}")

    def run_tools(
        self, system: str, user: str, tools: list[dict], handler: ToolHandler, max_steps: int
    ) -> str:
        an_tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
                "strict": True,
            }
            for t in tools
        ]
        messages: list[dict] = [{"role": "user", "content": user}]
        for _ in range(max_steps):
            resp = self._create(system=system, tools=an_tools, messages=messages)
            if resp.stop_reason == "refusal":
                raise LLMError("model refused")
            if resp.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": resp.content})
                continue
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if resp.stop_reason != "tool_use" or not tool_uses:
                return self._text(resp)
            # Keep the full content (incl. thinking blocks) unchanged.
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in tool_uses:
                args = b.input if isinstance(b.input, dict) else None
                if args is None:
                    out, is_err = json.dumps({"error": "invalid arguments"}), True
                else:
                    out, is_err = _tool_output(handler, b.name, args)
                result = {"type": "tool_result", "tool_use_id": b.id, "content": out}
                if is_err:
                    result["is_error"] = True
                results.append(result)
            messages.append({"role": "user", "content": results})
        raise LLMError("tool loop did not finish within max_steps")


def get_provider() -> LLMProvider | None:
    """Return the configured provider, or None for the offline "none" mode."""
    name = config.llm_provider_name()
    if name == "openai":
        return OpenAIProvider()
    if name == "anthropic":
        return AnthropicProvider()
    return None


def extract_listing(text: str) -> Listing:
    """Extract claimed quantity, city and whole-lot seller price from listing text."""
    if not text or not text.strip():
        return Listing()
    provider = get_provider()
    if provider is None:
        return regex_extract_listing(text)
    try:
        fields = provider.complete_json(
            EXTRACTION_SYSTEM_PROMPT, text, LISTING_FIELDS_SCHEMA, "listing_fields"
        )
        return listing_from_fields(fields)
    except Exception as exc:
        log.warning("LLM extraction failed (%s); using regex fallback", type(exc).__name__)
        return regex_extract_listing(text)
