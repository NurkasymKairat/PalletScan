"""Near-duplicate photo detection with a masked difference hash (dHash).

Catches the same photo uploaded twice, re-encoded (another JPEG quality, PNG/WEBP
export, messenger recompression), resized or slightly brightened. It deliberately
does NOT try to recognise the same stack photographed from another angle: whether
two photos show the same pallets is the user's call (the photo toggle in the UI).

Only Pillow is used. The photo is converted to grayscale and box-averaged to a
17x16 grid (horizontal gradients) and a 16x17 grid (vertical gradients): 512
gradient signs. A plain dHash is unstable on flat areas (sky, walls, a uniform
background), where neighbouring cells differ by less than the re-encoding noise and
the sign flips at random. So each bit also carries a "confident" flag
(|gradient| > GRADIENT_DEADZONE grey levels), and two photos are compared only on
bits that are confident in both. They are duplicates when at most
DUPLICATE_MAX_MISMATCH of those bits disagree and the aspect ratios match.

Thresholds were measured on 94 photos (synthetic pallet stacks from the training
smoke-test generator with several photos per stack, plus a few natural photos) and on
60 stacks from the test generator (tests/conftest.py::stack_photo): 944 re-encoded
copies (JPEG q95..q30, PNG, WEBP q60, resized 1/2..1/8 down to 320 px, x1.5 up, +6
brightness) stay at <= 1% mismatching bits; the closest genuinely different pair is at
7.1% (test generator) and 10.5% (smoke-test photos; two photos of the same stack). Plain
dHash (64+64 bits, no mask) could not separate the groups on these photos (re-encodes up
to 13% of bits, different photos from 8.6%). The 3% threshold sits between the groups.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

GRID = 16
GRADIENT_DEADZONE = 2.0  # grey levels (0..255) on the averaged grid
DUPLICATE_MAX_MISMATCH = 0.03  # share of commonly-confident bits that may differ
MIN_COMMON_BITS = 32  # fewer confident bits in common: compare thumbnails instead
FLAT_MAX_MEAN_DIFF = 8.0  # grey levels, for (almost) featureless photos
ASPECT_TOLERANCE = 0.03  # aspect ratios differing more are never duplicates


@dataclass(frozen=True)
class PhotoHash:
    bits: int  # gradient signs (1 = brighter to the right / below)
    mask: int  # 1 = |gradient| above the dead zone
    thumb: bytes  # GRID x GRID grayscale thumbnail, for featureless photos
    width: int
    height: int

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


def dhash(image: Image.Image) -> PhotoHash:
    """Masked difference hash of an (already EXIF-oriented) image."""
    gray = image.convert("L")
    factor = max(1, min(gray.size) // 256)
    if factor > 1:  # cheap pre-shrink; the BOX resize below does the real averaging
        gray = gray.reduce(factor)
    n = GRID
    rows = gray.resize((n + 1, n), Image.Resampling.BOX).tobytes()
    cols = gray.resize((n, n + 1), Image.Resampling.BOX).tobytes()
    grads = [rows[y * (n + 1) + x + 1] - rows[y * (n + 1) + x] for y in range(n) for x in range(n)]
    grads += [cols[(y + 1) * n + x] - cols[y * n + x] for y in range(n) for x in range(n)]
    bits = mask = 0
    for g in grads:
        bits = (bits << 1) | (g > 0)
        mask = (mask << 1) | (abs(g) > GRADIENT_DEADZONE)
    thumb = gray.resize((n, n), Image.Resampling.BOX).tobytes()
    return PhotoHash(bits=bits, mask=mask, thumb=thumb, width=image.width, height=image.height)


def mismatch(a: PhotoHash, b: PhotoHash) -> float | None:
    """Share of commonly-confident gradient bits that differ; None if too few in common."""
    common = a.mask & b.mask
    n = common.bit_count()
    if n < MIN_COMMON_BITS:
        return None
    return ((a.bits ^ b.bits) & common).bit_count() / n


def _thumb_diff(a: PhotoHash, b: PhotoHash) -> float:
    return sum(abs(x - y) for x, y in zip(a.thumb, b.thumb)) / max(len(a.thumb), 1)


def is_duplicate(a: PhotoHash, b: PhotoHash) -> bool:
    if not a.aspect or not b.aspect:
        return False
    if abs(a.aspect - b.aspect) / max(a.aspect, b.aspect) > ASPECT_TOLERANCE:
        return False
    m = mismatch(a, b)
    if m is None:  # (almost) no texture: same only if the thumbnails look the same
        return _thumb_diff(a, b) <= FLAT_MAX_MEAN_DIFF
    return m <= DUPLICATE_MAX_MISMATCH


def _score(a: PhotoHash, b: PhotoHash) -> float:
    m = mismatch(a, b)
    return m if m is not None else _thumb_diff(a, b) / 255.0


def find_duplicates(hashes: Sequence[PhotoHash]) -> list[int | None]:
    """For each photo, the index of the earlier photo it duplicates, else None.

    A photo is compared only with earlier photos that are not duplicates themselves,
    so a chain of copies points at the first original. Among several matches the
    closest one wins (ties: the earliest).
    """
    out: list[int | None] = []
    for i, h in enumerate(hashes):
        best: tuple[float, int] | None = None
        for j in range(i):
            if out[j] is None and is_duplicate(h, hashes[j]):
                s = _score(h, hashes[j])
                if best is None or s < best[0]:
                    best = (s, j)
        out.append(best[1] if best else None)
    return out
