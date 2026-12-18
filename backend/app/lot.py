"""Multi-photo lots: per-photo detections, duplicates, totals over included photos."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .schemas import Detection


@dataclass
class LotPhoto:
    index: int
    detections: list[Detection] = field(default_factory=list)
    included: bool = True
    duplicate_of: int | None = None
    filename: str | None = None

    def label(self) -> str:
        """Human-readable, 1-based: 'photo 2 (b.jpg)'."""
        return f"photo {self.index + 1}" + (f" ({self.filename})" if self.filename else "")


def renumber(photos: Sequence[LotPhoto]) -> None:
    """Make detection ids unique across the lot: 1..n0 for photo 0, then n0+1.., in order.

    The first photo keeps ids 1..n, so the deprecated top-level `detections` field is
    unchanged for single-photo clients.
    """
    next_id = 1
    for p in photos:
        renumbered = []
        for d in p.detections:
            renumbered.append(d.model_copy(update={"id": next_id}))
            next_id += 1
        p.detections = renumbered


def included_photos(photos: Sequence[LotPhoto]) -> list[LotPhoto]:
    return [p for p in photos if p.included]


def included_detections(photos: Sequence[LotPhoto]) -> list[Detection]:
    return [d for p in photos if p.included for d in p.detections]


def lot_notes(photos: Sequence[LotPhoto]) -> list[str]:
    """Notes about which photos are counted. Empty for a plain single-photo lot."""
    notes: list[str] = []
    by_index = {p.index: p for p in photos}
    excluded_other: list[LotPhoto] = []
    for p in photos:
        if p.included:
            continue
        if p.duplicate_of is not None and p.duplicate_of in by_index:
            orig = by_index[p.duplicate_of]
            notes.append(
                f"{p.label().capitalize()} looks like a copy of {orig.label()} (same picture, "
                "possibly re-encoded or resized); it is excluded from the totals."
            )
        else:
            excluded_other.append(p)
    if excluded_other:
        names = ", ".join(p.label() for p in excluded_other)
        notes.append(f"Excluded from the totals: {names}.")
    n = len(included_photos(photos))
    if n > 1:
        notes.append(
            f"Counts are summed over {n} photos, assuming each photo shows different pallets. "
            "If two photos show the same pallets (for example the same stack from another angle), "
            "turn one of them off."
        )
    return notes
