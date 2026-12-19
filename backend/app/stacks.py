"""Stack + edge-block counting (model mode ``stack_block``). Pure functions, no I/O.

Domain (from the trader who owns the pallets):
* Used pallets are stacked in NESTED PAIRS, so one visual "layer" of a stack is 2 pallets and
  one box per pallet does not work (the boxes of a pair coincide).
* Every pallet has exactly ONE corner/end block on a given vertical edge of the stack. Seen
  from the long face the blocks of a pair zigzag (outer, slightly inner, ...); seen from the
  short face they sit almost exactly on top of each other. Either way: blocks on one edge =
  pallets in the stack.

The detector finds ``stack`` boxes (one per front-row stack) and ``block`` boxes (one per edge
block on one chosen edge). ``count_photo`` turns them into a count per stack:

1. every block goes to the stack whose box contains the block centre (ties: the smallest such
   box); blocks in no stack form one "unassigned" group, counted separately with a note.
   Within a stack only ONE edge is counted: the blocks are grouped into vertical columns and the
   column with the most blocks is the counted edge (a detector easily finds the blocks of the other
   edge or the middle blocks too, since they look alike; the trader counts one edge);
2. ``blocks``: the stack has at least ``min_blocks`` blocks, their median size (shorter side) is
   at least ``min_block_size`` x the image's longer side, and they cover at least
   ``min_block_coverage`` of the stack box's height (bottom block to top block; a far stack whose
   upper blocks were missed is not trusted) -> count = number of blocks;
3. ``height``: otherwise, estimated from the stacks of the SAME photo counted by blocks
   (see ``height_ratio``); never less than the blocks actually seen on that stack;
4. ``default``: no stack of the photo was counted by blocks -> ``full_stack_size`` (a weak
   assumption: yard stacks are 20 high, truck stacks 25), never less than the blocks seen.

The same function is used by the API and by ml/eval/eval_detection.py.
"""
from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

BoxT = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

METHODS = ("blocks", "height", "default", "manual")
ESTIMATED_METHODS = ("height", "default")

DEFAULT_FULL_STACK_SIZE = 20
DEFAULT_MIN_BLOCKS = 2
# Median block size (shorter side) as a share of the image's longer side. 0.006 is ~8 px at
# the 1280 px inference size: below that a detector misses or merges blocks too often.
DEFAULT_MIN_BLOCK_SIZE = 0.006
# The counted blocks must span this share of the stack box's height (a full edge spans ~0.9).
DEFAULT_MIN_BLOCK_COVERAGE = 0.6
# Bottom edges within this share of the reference stack's height = same distance from the camera.
SAME_DEPTH_TOL = 0.2


@dataclass(frozen=True)
class CountSettings:
    full_stack_size: int = DEFAULT_FULL_STACK_SIZE
    min_blocks: int = DEFAULT_MIN_BLOCKS
    min_block_size: float = DEFAULT_MIN_BLOCK_SIZE
    min_block_coverage: float = DEFAULT_MIN_BLOCK_COVERAGE


@dataclass
class StackCount:
    """Count of one stack. ``stack_index`` points into the input stacks (None = unassigned
    group); ``block_indices`` into the input blocks: the blocks of the counted edge (blocks of the
    other edge of the stack are in no stack's list)."""

    stack_index: int | None
    box: BoxT | None
    confidence: float | None
    count: int
    method: str
    block_indices: list[int] = field(default_factory=list)
    unassigned: bool = False

    @property
    def estimated(self) -> bool:
        return self.method in ESTIMATED_METHODS


def _area(b: BoxT) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _contains(b: BoxT, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def assign_blocks(stacks: Sequence[BoxT], blocks: Sequence[BoxT]) -> tuple[list[list[int]], list[int]]:
    """(block indices per stack, unassigned block indices). A block belongs to the stack whose
    box contains its centre; with several, the smallest box (a nearer stack drawn in front)."""
    per_stack: list[list[int]] = [[] for _ in stacks]
    unassigned: list[int] = []
    for j, b in enumerate(blocks):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hits = [i for i, s in enumerate(stacks) if _contains(s, cx, cy)]
        if not hits:
            unassigned.append(j)
            continue
        best = min(hits, key=lambda i: (_area(stacks[i]), i))
        per_stack[best].append(j)
    return per_stack, unassigned


def edge_blocks(stack: BoxT, blocks: Sequence[BoxT], indices: Sequence[int]) -> list[int]:
    """The blocks of the counted edge.

    The stack's blocks are grouped into vertical columns: sorted by centre x, a new column starts
    where the gap to the previous centre is more than the median block width (the zigzag of a
    nested pair shifts a block by less than its width, so one edge stays one column). The column
    with the most blocks is counted (the leftmost on a tie). With one labelled edge this is simply
    all blocks of the stack; a detector that also finds the other edge or the middle blocks still
    gives one count per pallet."""
    if len(indices) <= 1:
        return list(indices)
    order = sorted(indices, key=lambda j: (blocks[j][0] + blocks[j][2]) / 2)
    width = statistics.median(blocks[j][2] - blocks[j][0] for j in order)
    columns: list[list[int]] = [[order[0]]]
    for prev, j in zip(order, order[1:]):
        gap = (blocks[j][0] + blocks[j][2]) / 2 - (blocks[prev][0] + blocks[prev][2]) / 2
        if gap > width:
            columns.append([j])
        else:
            columns[-1].append(j)
    best = max(columns, key=len)  # max() keeps the first (leftmost) on a tie
    return sorted(best)


def blocks_reliable(blocks: Sequence[BoxT], image_size: tuple[int, int], settings: CountSettings,
                    stack: BoxT | None = None) -> bool:
    """Enough blocks, big enough to have been detected one by one, and (given the stack box)
    spanning most of the stack's height."""
    if len(blocks) < max(1, settings.min_blocks):
        return False
    longer = max(image_size) or 1
    size = statistics.median(min(b[2] - b[0], b[3] - b[1]) for b in blocks)
    if size < settings.min_block_size * longer:
        return False
    if stack is not None and stack[3] > stack[1]:
        span = max(b[3] for b in blocks) - min(b[1] for b in blocks)
        if span < settings.min_block_coverage * (stack[3] - stack[1]):
            return False
    return True


def height_ratio(box: BoxT, ref: BoxT, same_depth_tol: float = SAME_DEPTH_TOL) -> float:
    """How many times more pallets `box` holds than `ref`, from the two stack boxes alone.

    * Bottom edges level (within `same_depth_tol` x the reference's height): the stacks stand at
      about the same distance from the camera (side by side in a yard or a truck), so the
      ratio of box heights is used. Exact for equal distance, whatever face is visible.
    * Otherwise the farther stack looks smaller; the box height is divided by the box width
      (height/width does not change with distance). The width also depends on which face
      is visible (long face, short face, a corner), so this is rougher.
    Nothing measured on a single 2D box is truly invariant; see docs/API.md for errors measured
    on synthetic perspective.
    """
    rh = ref[3] - ref[1]
    h = box[3] - box[1]
    if rh <= 0 or h <= 0:
        return 0.0
    if abs(box[3] - ref[3]) <= same_depth_tol * rh:
        return h / rh
    w, rw = box[2] - box[0], ref[2] - ref[0]
    if w <= 0 or rw <= 0:
        return h / rh
    return (h / w) / (rh / rw)


def count_photo(stacks: Sequence[BoxT], blocks: Sequence[BoxT], image_size: tuple[int, int],
                settings: CountSettings | None = None, *,
                stack_confidences: Sequence[float] | None = None) -> list[StackCount]:
    """Counts for the stacks of one photo, in input order, plus an unassigned group (last) when
    some blocks fall in no stack box."""
    settings = settings or CountSettings()
    per_stack, unassigned = assign_blocks(stacks, blocks)
    per_stack = [edge_blocks(stacks[i], blocks, idx) for i, idx in enumerate(per_stack)]
    confs = list(stack_confidences) if stack_confidences is not None else [None] * len(stacks)
    reliable = [blocks_reliable([blocks[j] for j in idx], image_size, settings, stacks[i])
                for i, idx in enumerate(per_stack)]
    refs = [i for i, ok in enumerate(reliable) if ok]
    out: list[StackCount] = []
    for i, box in enumerate(stacks):
        idx = per_stack[i]
        if reliable[i]:
            count, method = len(idx), "blocks"
        elif refs:
            estimates = [len(per_stack[r]) * height_ratio(box, stacks[r]) for r in refs]
            count, method = max(1, int(round(statistics.median(estimates)))), "height"
        else:
            count, method = int(settings.full_stack_size), "default"
        count = max(count, len(idx))  # never fewer than the blocks actually seen
        out.append(StackCount(stack_index=i, box=tuple(box), confidence=confs[i], count=count,
                              method=method, block_indices=list(idx)))
    if unassigned:
        out.append(StackCount(stack_index=None, box=None, confidence=None, count=len(unassigned),
                              method="blocks", block_indices=list(unassigned), unassigned=True))
    return out


# --------------------------------------------------------------------------- #
# Notes for pricing.notes: built only from what /api/reprice also receives (id, count, method,
# unassigned), so analyze and reprice produce the same text.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StackNoteItem:
    photo_index: int
    stack_id: int
    count: int
    method: str
    unassigned: bool = False


def _where(item: StackNoteItem, multi_photo: bool) -> str:
    return f"stack {item.stack_id}" + (f" in photo {item.photo_index + 1}" if multi_photo else "")


def stack_notes(items: Sequence[StackNoteItem], multi_photo: bool) -> list[str]:
    """Notes listing estimated, user-corrected and unassigned counts (included photos only)."""
    notes: list[str] = []
    height = [i for i in items if not i.unassigned and i.method == "height"]
    default = [i for i in items if not i.unassigned and i.method == "default"]
    manual = [i for i in items if i.method == "manual"]
    loose = [i for i in items if i.unassigned and i.method != "manual"]
    if height:
        notes.append(
            "Estimated from the stack's height, compared with stacks counted block by block in the same "
            "photo (can be off by several pallets): "
            + ", ".join(f"{_where(i, multi_photo)} ({i.count})" for i in height) + "."
        )
    if default:
        notes.append(
            "ASSUMPTION, check it: no stack in the same photo could be counted by its blocks, so these stacks "
            "are assumed to be full stacks (full_stack_size in prices.yaml; yard stacks are usually 20 high, "
            "truck stacks 25): " + ", ".join(f"{_where(i, multi_photo)} ({i.count})" for i in default)
            + ". Correct the number if you know it."
        )
    if manual:
        notes.append("Set by the user: " + ", ".join(f"{_where(i, multi_photo)} ({i.count})" for i in manual) + ".")
    for i in loose:
        where = f" in photo {i.photo_index + 1}" if multi_photo else ""
        notes.append(
            f"{i.count} block(s){where} were found outside every detected stack (the model probably missed a "
            f"stack box); they are counted as {i.count} pallet(s)."
        )
    return notes
