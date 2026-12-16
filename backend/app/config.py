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
    return int(mb * 1024 * 1024)


def cors_origins() -> list[str]:
    raw = _env("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


def requested_llm_provider() -> str:
    name = _env("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    return name if name in LLM_PROVIDERS else "none"


def llm_provider_name() -> str:
    """Effective provider: falls back to "none" when the required key is missing."""
    name = requested_llm_provider()
    if name == "openai" and not os.environ.get("OPENAI_API_KEY"):
        return "none"
    if name == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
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
        return max(1, int(_env("LLM_MAX_STEPS", "6")))
    except ValueError:
        return 6


def llm_timeout() -> float:
    try:
        return float(_env("LLM_TIMEOUT", "60"))
    except ValueError:
        return 60.0
