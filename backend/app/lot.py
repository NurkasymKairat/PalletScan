"""Multi-photo lots: per-photo detections, duplicates, totals over included photos."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import stacks as stack_count
from . import texts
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
        """Pallets in this photo: sum of stack counts for the stack_block model (0 when it found
        no stack: lone blocks are not pallets), else the detections."""
        if self.stacks is not None:
            return sum(s.count for s in self.stacks)
        return len(self.detections)

    def label(self, lang: str | None = None) -> str:
        """Human-readable, 1-based: 'photo 2 (b.jpg)' ('фото 2 (b.jpg)' for "ru")."""
        return texts.get(lang).photo_label(self.index, self.filename)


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
    if not any(p.stacks is not None for p in inc):
        return included_detections(photos)
    counts: Counter = Counter()
    for p in inc:
        if p.stacks is not None:
            counts[(UNKNOWN, UNKNOWN)] += p.count
        else:
            counts.update((d.type, d.grade) for d in p.detections)
    return counts


def included_count(photos: Sequence[LotPhoto]) -> int:
    return sum(p.count for p in photos if p.included)


def stack_notes(photos: Sequence[LotPhoto], lang: str | None = None) -> list[str]:
    """Estimated / user-set / unassigned stack counts of the included photos."""
    items = [stack_count.StackNoteItem(photo_index=p.index, stack_id=s.id, count=s.count, method=s.method,
                                       unassigned=s.unassigned)
             for p in photos if p.included and p.stacks for s in p.stacks]
    return stack_count.stack_notes(items, multi_photo=len(photos) > 1, lang=texts.get(lang).lang)


def lot_notes(photos: Sequence[LotPhoto], lang: str | None = None) -> list[str]:
    """Notes about which photos are counted. Empty for a plain single-photo lot."""
    tx = texts.get(lang)
    notes: list[str] = []
    by_index = {p.index: p for p in photos}
    excluded_other: list[LotPhoto] = []
    for p in photos:
        if p.included:
            continue
        if p.duplicate_of is not None and p.duplicate_of in by_index:
            orig = by_index[p.duplicate_of]
            notes.append(tx.duplicate(p.label(lang), orig.label(lang)))
        else:
            excluded_other.append(p)
    if excluded_other:
        notes.append(tx.excluded(", ".join(p.label(lang) for p in excluded_other)))
    n = len(included_photos(photos))
    if n > 1:
        notes.append(tx.summed(n))
    notes.extend(stack_notes(photos, lang))
    return notes
