"""Central configuration. All environment variables and their defaults live here.

Values are read at call time (not import time) so tests can monkeypatch env vars.
"""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent

# YOLO class order (index -> name). Shared contract with the ml/ training code.
CLASS_NAMES: list[str] = [
    "euro_grade_1",
    "euro_grade_2",
    "euro_needs_repair",
    "standard_grade_1",
    "standard_grade_2",
    "standard_needs_repair",
]

PALLET_TYPES = ("euro", "standard")
PALLET_GRADES = ("grade_1", "grade_2", "needs_repair")

# A count-only (single-class) model does not see type or grade: every detection is
# reported as type "unknown", grade "unknown" and priced at the flat unsorted price.
UNKNOWN = "unknown"
MODEL_MODES = ("count_only", "classified", "stack_block")
# Names a single-class pallet model is expected to have (compared after lower-casing and
# turning "-"/"_" into spaces). "item" is what Ultralytics names the class when training
# with single_cls=True. A single class with any other name is still accepted, with a
# logged warning (it is still a one-class model trained by the team).
COUNT_ONLY_CLASS_NAMES = frozenset({
    "pallet", "pallets", "wooden pallet", "wooden pallets", "wood pallet", "item",
    "паллет", "паллета", "паллеты", "палет", "палета", "палеты", "поддон", "поддоны",
    # a one-class model of edge blocks also counts one box per pallet
    "block", "blocks", "кубик", "кубики", "блок", "блоки", "шашка", "шашки",
})

# stack_block model: exactly two classes, mapped by name (any order in the weights), compared
# after the same normalisation as above. 0 stack = one box per front-row stack, 1 block = one box
# per edge block on one vertical edge of a stack (= one per pallet).
STACK_BLOCK_CLASS_NAMES = ("stack", "block")
STACK_CLASS_ALIASES = frozenset({
    "stack", "stacks", "pallet stack", "pallet stacks", "стопка", "стопки", "штабель", "штабели", "штабеля",
})
BLOCK_CLASS_ALIASES = frozenset({
    "block", "blocks", "edge block", "edge blocks", "pallet block", "pallet blocks",
    "кубик", "кубики", "блок", "блоки", "шашка", "шашки",
})

# LLM defaults (overridable via env).
DEFAULT_LLM_PROVIDER = "openai"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_ANTHROPIC_EFFORT = "medium"
DEFAULT_ANTHROPIC_FALLBACKS = "default"
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
LLM_PROVIDERS = ("openai", "anthropic", "none")

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (BACKEND_DIR / p)


def model_path() -> Path:
    return _resolve(_env("PALLET_MODEL_PATH", "models/pallet.pt"))


def mock_mode() -> str:
    """Mode of the MOCK detector: "classified" (random classes, default), "count_only"
    (PALLET_MOCK_MODE=count_only: every detection unknown/unknown) or "stack_block"
    (PALLET_MOCK_MODE=stack_block: stacks with edge blocks), for frontend testing."""
    value = _env("PALLET_MOCK_MODE", "classified").strip().lower().replace("-", "_")
    return value if value in ("count_only", "stack_block") else "classified"


def imgsz_override() -> int | None:
    """PALLET_IMGSZ: inference image size; overrides the size recorded by train.py."""
    try:
        value = int(_env("PALLET_IMGSZ", "0"))
    except ValueError:
        return None
    return value if 32 <= value <= 4096 else None


def min_stack_blocks() -> int:
    """PALLET_MIN_STACK_BLOCKS: blocks a stack needs to be counted block by block (default 2)."""
    try:
        return max(1, int(_env("PALLET_MIN_STACK_BLOCKS", "2")))
    except ValueError:
        return 2


def min_block_size() -> float:
    """PALLET_MIN_BLOCK_SIZE: median block size (shorter side) as a share of the photo's longer
    side below which blocks are not trusted one by one (default 0.006, ~8 px at 1280 px)."""
    try:
        value = float(_env("PALLET_MIN_BLOCK_SIZE", "0.006"))
    except ValueError:
        return 0.006
    return value if 0 <= value < 1 else 0.006


def min_block_coverage() -> float:
    """PALLET_MIN_BLOCK_COVERAGE: share of a stack box's height its counted blocks must span to be
    counted block by block (default 0.6)."""
    try:
        value = float(_env("PALLET_MIN_BLOCK_COVERAGE", "0.6"))
    except ValueError:
        return 0.6
    return value if 0 <= value <= 1 else 0.6


def conf_threshold() -> float:
    try:
        return float(_env("PALLET_CONF", "0.35"))
    except ValueError:
        return 0.35


def prices_path() -> Path:
    return _resolve(_env("PALLET_PRICES_PATH", "data/prices.yaml"))


def max_upload_bytes() -> int:
    try:
        mb = float(_env("MAX_UPLOAD_MB", "15"))
    except ValueError:
        mb = 15.0
    if not mb > 0:
        mb = 15.0
    return int(mb * 1024 * 1024)


MAX_PHOTOS = 10  # photos per lot in one /api/analyze request
MAX_LOT_DETECTIONS = 2000  # detections accepted by /api/reprice
MAX_REPRICE_BODY_BYTES = 2 * 1024 * 1024


def max_total_upload_bytes() -> int:
    """Limit for all photos of one request together (MAX_TOTAL_UPLOAD_MB, default 80).

    Never more than MAX_PHOTOS x the per-photo limit.
    """
    try:
        mb = float(_env("MAX_TOTAL_UPLOAD_MB", "80"))
    except ValueError:
        mb = 80.0
    if not mb > 0:
        mb = 80.0
    return min(int(mb * 1024 * 1024), MAX_PHOTOS * max_upload_bytes())


def cors_origins() -> list[str]:
    raw = _env("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


def requested_llm_provider() -> str:
    name = _env("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    return name if name in LLM_PROVIDERS else "none"


def openai_api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "").strip()


def anthropic_api_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "").strip()


def llm_provider_name() -> str:
    """Configured provider: falls back to "none" when the required key is missing.

    This is what will be TRIED; the provider actually used for a request is
    reported in the response meta (a failing call degrades to "none").
    """
    name = requested_llm_provider()
    if name == "openai" and not openai_api_key():
        return "none"
    if name == "anthropic" and not anthropic_api_key():
        return "none"
    return name


def openai_model() -> str:
    return _env("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


def anthropic_model() -> str:
    return _env("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)


def anthropic_effort() -> str:
    return _env("ANTHROPIC_EFFORT", DEFAULT_ANTHROPIC_EFFORT)


def anthropic_fallbacks() -> str:
    # Empty string explicitly disables; unset uses the default.
    value = os.environ.get("ANTHROPIC_FALLBACKS")
    return DEFAULT_ANTHROPIC_FALLBACKS if value is None else value.strip()


def llm_max_steps() -> int:
    try:
        return min(max(1, int(_env("LLM_MAX_STEPS", "6"))), 12)
    except ValueError:
        return 6


def llm_timeout() -> float:
    """Per-request timeout for LLM calls, seconds (bounded to 1..300)."""
    try:
        value = float(_env("LLM_TIMEOUT", "30"))
    except ValueError:
        value = 30.0
    return min(max(value, 1.0), 300.0)


def llm_max_retries() -> int:
    """SDK-level retries for transient errors (429, 5xx, connection). Bounded to 0..5."""
    try:
        value = int(_env("LLM_MAX_RETRIES", "1"))
    except ValueError:
        value = 1
    return min(max(value, 0), 5)


def llm_cooldown() -> float:
    """Seconds to skip the LLM after an outage-type failure (0 disables)."""
    try:
        return max(0.0, float(_env("LLM_COOLDOWN", "60")))
    except ValueError:
        return 60.0


def stack_block_conf_threshold() -> float:
    """PALLET_BLOCK_CONF: confidence for a stack + block model (stacks and blocks alike).
    Lower than PALLET_CONF: a missed block removes a pallet from the count, while a stray
    false block is ignored by the layer rule. 0.25 was the best of 0.2-0.35 on the synthetic
    validation set and the trader's photos (DECISIONS.md, entry 17)."""
    try:
        return float(_env("PALLET_BLOCK_CONF", "0.25"))
    except ValueError:
        return 0.25
