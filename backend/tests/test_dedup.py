import io
import itertools

import pytest
from PIL import Image

from app import dedup

from .conftest import encode, stack_photo


def _load(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def _h(img: Image.Image) -> dedup.PhotoHash:
    return dedup.dhash(img)


@pytest.fixture(scope="module")
def original():
    return _load(encode(stack_photo(7, (1600, 1200)), quality=90))


def test_exact_copy_is_duplicate(original):
    assert dedup.mismatch(_h(original), _h(original.copy())) == 0
    assert dedup.is_duplicate(_h(original), _h(original.copy()))


@pytest.mark.parametrize("quality", [95, 75, 50, 30])
def test_jpeg_reencode_is_duplicate(original, quality):
    copy = _load(encode(original, quality=quality))
    assert dedup.is_duplicate(_h(original), _h(copy))


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_other_format_export_is_duplicate(original, fmt):
    assert dedup.is_duplicate(_h(original), _h(_load(encode(original, fmt))))


@pytest.mark.parametrize("scale", [0.5, 0.25, 0.8, 1.5])
def test_resized_copy_is_duplicate(original, scale):
    w, h = original.size
    small = original.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    copy = _load(encode(small, quality=80))  # resize + messenger recompression
    assert dedup.is_duplicate(_h(original), _h(copy))


def test_brightened_copy_is_duplicate(original):
    copy = _load(encode(original.point(lambda v: min(255, v + 6)), quality=85))
    assert dedup.is_duplicate(_h(original), _h(copy))


def test_different_stacks_are_not_duplicates():
    hashes = [_h(_load(encode(stack_photo(seed, (1024, 768)), quality=85))) for seed in range(12)]
    for a, b in itertools.combinations(range(len(hashes)), 2):
        assert not dedup.is_duplicate(hashes[a], hashes[b]), (a, b, dedup.mismatch(hashes[a], hashes[b]))
        assert dedup.mismatch(hashes[a], hashes[b]) > 1.5 * dedup.DUPLICATE_MAX_MISMATCH


def test_cropped_or_rotated_copy_is_not_flagged(original):
    w, h = original.size
    assert not dedup.is_duplicate(_h(original), _h(original.crop((0, 0, w // 2, h))))
    assert not dedup.is_duplicate(_h(original), _h(original.rotate(90, expand=True)))


def test_featureless_photos_compare_by_brightness():
    grey = Image.new("RGB", (800, 600), (120, 120, 120))
    same = Image.new("RGB", (400, 300), (122, 122, 122))
    dark = Image.new("RGB", (800, 600), (40, 40, 40))
    assert dedup.mismatch(_h(grey), _h(same)) is None
    assert dedup.is_duplicate(_h(grey), _h(same))
    assert not dedup.is_duplicate(_h(grey), _h(dark))


def test_find_duplicates_points_at_first_original(original):
    other = _load(encode(stack_photo(3, (1600, 1200)), quality=90))
    copy1 = _load(encode(original, quality=40))
    copy2 = _load(encode(copy1.resize((800, 600)), quality=60))  # copy of a copy
    hashes = [_h(original), _h(other), _h(copy1), _h(copy2), _h(other.copy())]
    assert dedup.find_duplicates(hashes) == [None, None, 0, 0, 1]
    assert dedup.find_duplicates([]) == []
