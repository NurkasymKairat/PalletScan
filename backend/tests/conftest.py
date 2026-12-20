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
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "PALLET_CONF", "PALLET_BLOCK_CONF", "PALLET_PRICES_PATH",
                "MAX_UPLOAD_MB", "PALLET_MOCK_MODE", "MAX_TOTAL_UPLOAD_MB", "LLM_COOLDOWN", "LLM_MAX_STEPS", "LLM_TIMEOUT", "LLM_MAX_RETRIES"):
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


def stack_photo(seed: int, size=(1024, 768)) -> Image.Image:
    """Synthetic side view of pallet stacks: noisy wall, floor, random boards per seed."""
    import random

    from PIL import ImageDraw

    rnd = random.Random(seed)
    w, h = size
    noise = Image.frombytes("L", (w, h), rnd.randbytes(w * h)).convert("RGB")
    img = Image.blend(noise, Image.new("RGB", (w, h), (150, 150, 150)), 0.85)
    d = ImageDraw.Draw(img)
    floor = int(h * rnd.uniform(0.8, 0.92))
    d.rectangle([0, floor, w, h], fill=(80, 80, 75))
    n_stacks = rnd.randint(1, 3)
    for s in range(n_stacks):
        sw = w / n_stacks
        x1 = int(s * sw + rnd.uniform(0.03, 0.15) * sw)
        x2 = int((s + 1) * sw - rnd.uniform(0.03, 0.15) * sw)
        ph = int(h * rnd.uniform(0.05, 0.09))
        y = floor
        for _ in range(rnd.randint(3, 10)):
            col = tuple(rnd.randint(60, 220) for _ in range(3))
            d.rectangle([x1, y - ph, x2, y - ph + ph // 4], fill=col)
            d.rectangle([x1, y - ph // 4, x2, y], fill=col)
            for b in range(3):
                bx = x1 + (x2 - x1) * (0.05 + 0.4 * b)
                d.rectangle([int(bx), y - ph + ph // 4, int(bx + (x2 - x1) * 0.12), y - ph // 4],
                            fill=tuple(max(0, c - 40) for c in col))
            y -= ph
    return img


def encode(img: Image.Image, fmt: str = "JPEG", **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()
