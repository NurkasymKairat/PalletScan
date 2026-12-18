"""Check the configured LLM provider and key with one real extraction call.

    cd backend
    python -m app.llm_check                      # uses backend/.env if present
    python -m app.llm_check --provider anthropic
    python -m app.llm_check --text "Поддоны 50 шт по 2500 тг, Алматы"
    python -m app.llm_check --agent              # also runs the tool-use loop once

Exit codes: 0 = OK, 1 = the call failed, 2 = no provider configured (missing key).
The API key is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import config

SAMPLE_TEXT = (
    "Продам европоддоны б/у 1200х800, 50 шт, по 2 500 тг/шт. "
    "Алматинская обл., Каскелен. Тел +7 700 000 00 00"
)


def load_env_file(path: Path) -> bool:
    """Minimal .env loader (KEY=VALUE lines); existing environment variables win."""
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def _key_status(name: str) -> str:
    value = os.environ.get(name, "").strip()
    return f"set ({len(value)} chars)" if value else "NOT SET"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.llm_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--provider", choices=["openai", "anthropic"], help="override LLM_PROVIDER")
    ap.add_argument("--text", default=SAMPLE_TEXT, help="listing text to extract from")
    ap.add_argument("--agent", action="store_true", help="also run the tool-use agent once")
    ap.add_argument("--env-file", default=str(config.BACKEND_DIR / ".env"))
    args = ap.parse_args(argv)

    loaded = load_env_file(Path(args.env_file))
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    # A quick check: no SDK retries unless explicitly configured.
    os.environ.setdefault("LLM_MAX_RETRIES", "0")

    from . import agent, llm  # imported after the env is set up
    from .schemas import Box, Detection

    requested = config.requested_llm_provider()
    effective = config.llm_provider_name()
    model = {"openai": config.openai_model(), "anthropic": config.anthropic_model()}.get(requested, "-")
    print(f"env file      : {args.env_file} ({'loaded' if loaded else 'not found'})")
    print(f"LLM_PROVIDER  : {requested}")
    print(f"model         : {model}")
    print(f"OPENAI_API_KEY: {_key_status('OPENAI_API_KEY')}")
    print(f"ANTHROPIC_API_KEY: {_key_status('ANTHROPIC_API_KEY')}")
    print(f"timeout       : {config.llm_timeout():g} s, retries {config.llm_max_retries()}")
    if effective == "none":
        why = "LLM_PROVIDER=none" if requested == "none" else f"no API key for {requested}"
        print(f"\nNo LLM provider is active ({why}); the API will use the offline regex extractor.")
        print("Offline result:", llm.regex_extract_listing(args.text).model_dump())
        return 2

    provider = llm.get_provider()
    print(f"\nCalling {provider.name} ({provider.model}) ...")
    t0 = time.monotonic()
    try:
        fields = provider.complete_json(
            llm.EXTRACTION_SYSTEM_PROMPT, args.text, llm.LISTING_FIELDS_SCHEMA, "listing_fields"
        )
        listing = llm.listing_from_fields(fields)
    except Exception as exc:
        print(f"FAILED after {time.monotonic() - t0:.1f} s: {llm.describe_error(exc)}")
        print(f"  ({type(exc).__name__}: {str(exc)[:300]})")
        print("The API keeps working: requests fall back to the offline extractor "
              "and report meta.llm_provider = \"none\".")
        return 1
    print(f"OK in {time.monotonic() - t0:.1f} s")
    print("raw fields    :", json.dumps(fields, ensure_ascii=False))
    print("listing       :", listing.model_dump())
    print("regex fallback:", llm.regex_extract_listing(args.text).model_dump())

    if args.agent:
        dets = [
            Detection(id=i + 1, box=Box(x1=0, y1=i * 10, x2=100, y2=i * 10 + 9),
                      type="euro", grade="grade_1", confidence=0.9)
            for i in range(10)
        ]
        print("\nRunning the agent (10 euro grade_1 pallets + the listing) ...")
        t0 = time.monotonic()
        result = agent.run_analysis(dets, args.text)
        print(f"done in {time.monotonic() - t0:.1f} s, llm_provider = {result.llm_provider}")
        if result.llm_error:
            print("agent FAILED:", result.llm_error)
            return 1
        print("explanation   :", result.explanation)
        print("pricing       :", result.pricing.model_dump())
    return 0


if __name__ == "__main__":
    sys.exit(main())
