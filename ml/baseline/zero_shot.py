#!/usr/bin/env python3
"""Zero-shot vision-LLM baseline for pallet detection.

Sends test pallet stack photos to an OpenAI vision model using structured JSON
outputs, caches per-image responses on disk so repeated runs incur no extra
API cost, and writes predictions in the format expected by:

    python ml/eval/eval_detection.py --source predictions <output.json>

Environment variables:
    OPENAI_API_KEY      Required when making live API calls (never stored on disk).
    OPENAI_VISION_MODEL Model name for vision baseline (falls back to OPENAI_MODEL,
                        then "gpt-4.1-mini").
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from eval.common import DEFAULT_TEST_DIR, RESULTS_DIR, list_images  # noqa: E402
from pallet_classes import GRADES, TYPES  # noqa: E402

DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
DEFAULT_OUT_PATH = RESULTS_DIR / "zero_shot_predictions.json"
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are an expert inspector of used wooden pallets in side-view stack photos. "
    "Detect every visible pallet individually (one bounding box per pallet, NOT one box for the whole stack). "
    "Skip pallets in the distant background that are clearly not part of the main lot, and skip tiny slivers "
    "at the edge where less than ~1/3 of the pallet side is visible.\n\n"
    "For each pallet, classify:\n"
    "- type:\n"
    "  * 'euro': EUR/EPAL 1200x800 mm pallet (3 runners/stringers, often EPAL/EUR stamped blocks)\n"
    "  * 'standard': any other wooden pallet (e.g. 1200x1000 mm)\n"
    "- grade:\n"
    "  * 'grade_1': light/clean wood, all deck boards and blocks intact, no visible repairs\n"
    "  * 'grade_2': darker or weathered wood, minor chips/wear, earlier repairs acceptable\n"
    "  * 'needs_repair': broken or missing board, cracked/split block, protruding nails or structural damage\n"
    "- confidence: your confidence in [0.0, 1.0]\n"
    "- box coordinates (x1, y1, x2, y2): normalized to [0.0, 1.0] relative to the image width and height, "
    "where (0, 0) is top-left and (1, 1) is bottom-right, tightly enclosing that single pallet's visible side."
)

DETECTIONS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pallets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x1": {"type": "number", "description": "Normalized left x in [0, 1]."},
                    "y1": {"type": "number", "description": "Normalized top y in [0, 1]."},
                    "x2": {"type": "number", "description": "Normalized right x in [0, 1]."},
                    "y2": {"type": "number", "description": "Normalized bottom y in [0, 1]."},
                    "type": {"type": "string", "enum": list(TYPES)},
                    "grade": {"type": "string", "enum": list(GRADES)},
                    "confidence": {"type": "number", "description": "Confidence score in [0, 1]."},
                },
                "required": ["x1", "y1", "x2", "y2", "type", "grade", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pallets"],
    "additionalProperties": False,
}


def resolve_model_name(cli_model: str | None = None) -> str:
    """Resolve OpenAI model name from CLI flag, env vars, or default."""
    if cli_model and cli_model.strip():
        return cli_model.strip()
    for env_name in ("OPENAI_VISION_MODEL", "OPENAI_MODEL"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    return DEFAULT_MODEL


def load_oriented_rgb(image_path: Path) -> Image.Image:
    """Load an image with EXIF orientation applied and convert to RGB."""
    with Image.open(image_path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def encode_image_data_url(image: Image.Image) -> tuple[str, str]:
    """Encode an EXIF-oriented RGB PIL image as a JPEG data URL and return (data_url, sha256)."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", sha


def make_cache_key(image_sha256: str, model: str) -> str:
    """Compute deterministic cache key combining image content, model, prompt, and schema."""
    payload = json.dumps(
        {
            "image_sha256": image_sha256,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "schema": DETECTIONS_JSON_SCHEMA,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_cache(cache_dir: Path, cache_key: str) -> dict[str, Any] | None:
    path = cache_dir / f"{cache_key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "pallets" not in data:
        return None
    return data


def write_cache(cache_dir: Path, cache_key: str, payload: dict[str, Any]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key}.json"
    tmp_path = cache_dir / f"{cache_key}.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def parse_detections(
    raw_pallets: list[dict[str, Any]], width: int, height: int
) -> list[dict[str, Any]]:
    """Convert normalized [0, 1] LLM predictions into ml/README.md absolute-pixel Detections."""
    detections: list[dict[str, Any]] = []
    for item in raw_pallets:
        if not isinstance(item, dict):
            continue
        ptype = str(item.get("type", "")).strip()
        grade = str(item.get("grade", "")).strip()
        if ptype not in TYPES or grade not in GRADES:
            continue

        try:
            nx1 = float(item["x1"])
            ny1 = float(item["y1"])
            nx2 = float(item["x2"])
            ny2 = float(item["y2"])
        except (KeyError, TypeError, ValueError):
            continue

        if nx1 > nx2:
            nx1, nx2 = nx2, nx1
        if ny1 > ny2:
            ny1, ny2 = ny2, ny1

        nx1 = max(0.0, min(1.0, nx1))
        ny1 = max(0.0, min(1.0, ny1))
        nx2 = max(0.0, min(1.0, nx2))
        ny2 = max(0.0, min(1.0, ny2))

        x1 = round(nx1 * width, 1)
        y1 = round(ny1 * height, 1)
        x2 = round(nx2 * width, 1)
        y2 = round(ny2 * height, 1)
        if x2 <= x1 or y2 <= y1:
            continue

        try:
            conf = float(item.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        conf = round(max(0.0, min(1.0, conf)), 4)

        detections.append(
            {
                "id": len(detections) + 1,
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "type": ptype,
                "grade": grade,
                "confidence": conf,
            }
        )
    return detections


def _create_openai_client() -> Any:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise SystemExit(
            "ERROR: OPENAI_API_KEY environment variable is required for uncached API calls."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "ERROR: the 'openai' package is not installed. Install it (e.g. `pip install openai`)."
        ) from exc
    return OpenAI(api_key=api_key)


def call_vision_model(
    client: Any,
    model: str,
    data_url: str,
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], str]:
    """Call OpenAI Chat Completions with vision + strict JSON schema output."""
    user_text = (
        f"Image dimensions: {width}x{height} pixels. "
        "Detect every visible pallet in the stack and return normalized [0, 1] bounding boxes, "
        "type, grade, and confidence."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                ],
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "pallet_detections",
                "schema": DETECTIONS_JSON_SCHEMA,
                "strict": True,
            },
        },
        temperature=0,
    )
    msg = resp.choices[0].message
    if getattr(msg, "refusal", None):
        raise RuntimeError(f"Model refused request: {msg.refusal}")
    parsed = json.loads(msg.content or "{}")
    pallets = parsed.get("pallets")
    if not isinstance(pallets, list):
        raise ValueError("Model JSON response missing 'pallets' list.")
    model_version = str(getattr(resp, "model", None) or model)
    return pallets, model_version


def resolve_images(test_dir: Path, limit: int | None = None) -> list[Path]:
    """Find test images under `<test_dir>/images` or `<test_dir>`."""
    img_dir = test_dir / "images" if (test_dir / "images").is_dir() else test_dir
    if not img_dir.is_dir():
        raise SystemExit(f"ERROR: image directory not found: {img_dir}")
    images = list_images(img_dir)
    if not images:
        raise SystemExit(f"ERROR: no images found in {img_dir}")
    if limit is not None:
        if limit <= 0:
            raise SystemExit("ERROR: --limit must be a positive integer.")
        images = images[:limit]
    return images


def run_baseline(
    test_dir: Path,
    out_path: Path,
    *,
    model: str | None = None,
    limit: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    client: Any = None,
    log: Any = print,
) -> dict[str, Any]:
    """Run zero-shot vision-LLM inference over test photos and save predictions JSON."""
    resolved_model = resolve_model_name(model)
    images = resolve_images(test_dir, limit=limit)

    results_by_image: dict[str, list[dict[str, Any]]] = {}
    observed_versions: set[str] = set()
    cache_hits = 0
    api_calls = 0

    for img_path in images:
        rgb = load_oriented_rgb(img_path)
        width, height = rgb.size
        data_url, img_sha = encode_image_data_url(rgb)
        cache_key = make_cache_key(img_sha, resolved_model)

        cached = read_cache(cache_dir, cache_key) if use_cache else None
        if cached is not None:
            raw_pallets = cached["pallets"]
            model_version = str(cached.get("model_version") or resolved_model)
            cache_hits += 1
        else:
            if client is None:
                client = _create_openai_client()
            raw_pallets, model_version = call_vision_model(
                client=client,
                model=resolved_model,
                data_url=data_url,
                width=width,
                height=height,
            )
            api_calls += 1
            if use_cache:
                write_cache(
                    cache_dir,
                    cache_key,
                    {
                        "model": resolved_model,
                        "model_version": model_version,
                        "prompt_version": PROMPT_VERSION,
                        "image_sha256": img_sha,
                        "pallets": raw_pallets,
                    },
                )

        observed_versions.add(model_version)
        results_by_image[img_path.name] = parse_detections(raw_pallets, width, height)

    if len(observed_versions) == 1:
        recorded_version = next(iter(observed_versions))
    elif observed_versions:
        recorded_version = ", ".join(sorted(observed_versions))
    else:
        recorded_version = resolved_model

    output_payload: dict[str, Any] = {
        "model": resolved_model,
        "model_version": recorded_version,
        "prompt_version": PROMPT_VERSION,
        "images": results_by_image,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if log:
        log(
            f"Processed {len(images)} image(s) with {recorded_version} "
            f"(api_calls={api_calls}, cache_hits={cache_hits}) -> {out_path}"
        )
    return output_payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run zero-shot OpenAI vision baseline and save predictions JSON."
    )
    ap.add_argument(
        "--test-dir",
        type=Path,
        default=DEFAULT_TEST_DIR,
        help="Test split folder containing images/ (or direct folder of images).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output predictions JSON file path.",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Override model name (defaults to OPENAI_VISION_MODEL / OPENAI_MODEL env var).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of test photos to process.",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Disk cache directory for API responses.",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass disk cache and re-query the API.",
    )
    args = ap.parse_args(argv)

    run_baseline(
        test_dir=args.test_dir,
        out_path=args.out,
        model=args.model,
        limit=args.limit,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
