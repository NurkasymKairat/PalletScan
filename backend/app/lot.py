"""Multi-photo lots: per-photo detections, duplicates, totals over included photos."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import stacks as stack_count
from .config import UNKNOWN
from .schemas import Detection, StackResult


@dataclass
class LotPhoto:
    index: int
    detections: list[Detection] = field(default_factory=list)
    included: bool = True
    duplicate_of: int | None = None
    filename: str | None = None
    # stack_block model: counted stacks (block_ids refer to this photo's detection ids).
    stacks: list[StackResult] | None = None

    @property
    def count(self) -> int:
        """Pallets in this photo: sum of stack counts when the photo has stacks, else detections."""
        if self.stacks:
            return sum(s.count for s in self.stacks)
        return len(self.detections)

    def label(self) -> str:
        """Human-readable, 1-based: 'photo 2 (b.jpg)'."""
        return f"photo {self.index + 1}" + (f" ({self.filename})" if self.filename else "")


def renumber(photos: Sequence[LotPhoto]) -> None:
    """Make detection ids unique across the lot: 1..n0 for photo 0, then n0+1.., in order.

    The first photo keeps ids 1..n, so the deprecated top-level `detections` field is
    unchanged for single-photo clients.
    """
    next_id = 1
    next_stack = 1
    for p in photos:
        renumbered = []
        new_ids: dict[int, int] = {}
        for d in p.detections:
            new_ids[d.id] = next_id
            renumbered.append(d.model_copy(update={"id": next_id}))
            next_id += 1
        p.detections = renumbered
        if p.stacks:
            out = []
            for s in p.stacks:
                out.append(s.model_copy(update={"id": next_stack,
                                                "block_ids": [new_ids.get(b, b) for b in s.block_ids]}))
                next_stack += 1
            p.stacks = out


def included_photos(photos: Sequence[LotPhoto]) -> list[LotPhoto]:
    return [p for p in photos if p.included]


def included_detections(photos: Sequence[LotPhoto]) -> list[Detection]:
    return [d for p in photos if p.included for d in p.detections]


def included_items(photos: Sequence[LotPhoto]):
    """What pricing counts: the included detections, or - when any included photo has stacks
    (stack_block model) - a mapping (type, grade) -> count where stack counts are pallets of
    unknown type/grade."""
    inc = included_photos(photos)
    if not any(p.stacks for p in inc):
        return included_detections(photos)
    counts: Counter = Counter()
    for p in inc:
        if p.stacks:
            counts[(UNKNOWN, UNKNOWN)] += p.count
        else:
            counts.update((d.type, d.grade) for d in p.detections)
    return counts


def included_count(photos: Sequence[LotPhoto]) -> int:
    return sum(p.count for p in photos if p.included)


def stack_notes(photos: Sequence[LotPhoto]) -> list[str]:
    """Estimated / user-set / unassigned stack counts of the included photos."""
    items = [stack_count.StackNoteItem(photo_index=p.index, stack_id=s.id, count=s.count, method=s.method,
                                       unassigned=s.unassigned)
             for p in photos if p.included and p.stacks for s in p.stacks]
    return stack_count.stack_notes(items, multi_photo=len(photos) > 1)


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
    notes.extend(stack_notes(photos))
    return notes
