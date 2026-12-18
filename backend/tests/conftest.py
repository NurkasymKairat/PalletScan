from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import detector, llm  # noqa: E402
from app.schemas import Box, Detection  # noqa: E402


@pytest.fixture(autouse=True)
def offline_env(monkeypatch, tmp_path):
    """Every test runs offline: no LLM keys, no YOLO weights."""
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "PALLET_CONF", "PALLET_PRICES_PATH",
                "MAX_UPLOAD_MB", "LLM_COOLDOWN", "LLM_MAX_STEPS", "LLM_TIMEOUT", "LLM_MAX_RETRIES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PALLET_MODEL_PATH", str(tmp_path / "missing.pt"))
    detector.reset_detector()
    llm.reset_cooldown()
    yield
    detector.reset_detector()
    llm.reset_cooldown()


def make_det(ptype: str, grade: str, i: int = 0, conf: float = 0.9) -> Detection:
    return Detection(
        id=i + 1,
        box=Box(x1=10, y1=10 + i * 20, x2=200, y2=28 + i * 20),
        type=ptype,
        grade=grade,
        confidence=conf,
    )


def dets(spec: dict[tuple[str, str], int]) -> list[Detection]:
    out: list[Detection] = []
    for (ptype, grade), n in spec.items():
        for _ in range(n):
            out.append(make_det(ptype, grade, len(out)))
    return out


def jpeg_bytes(size=(640, 480), color=(150, 110, 60), exif_orientation: int | None = None) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()
