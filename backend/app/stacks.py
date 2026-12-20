"""Stack + edge-block counting (model mode ``stack_block``). Pure functions, no I/O.

Domain (from the trader who owns the pallets, checked on his photos with known counts):
* Used pallets are stacked in NESTED PAIRS (lower pallet upside down, upper one face up, shifted),
  so one visual "layer" of a stack is 2 pallets and one box per pallet does not work. A stack
  often starts and/or ends with a single pallet: a yard stack of 20 is 1 + 9 pairs + 1 (11
  layers), a truck stack of 25 is 12 pairs + 1 (13 layers).
* Every pallet has exactly ONE corner block on a given vertical edge of the stack. Seen from the
  short (800 mm) face or from a corner, the two blocks of a pair stand SIDE BY SIDE at the same
  height. Seen from the long face only ONE block per pair is visible on the edge (the partner's
  block is recessed behind it).

The detector finds ``stack`` boxes (one per front-row stack) and ``block`` boxes (edge blocks).
``count_photo`` turns them into a count per stack:

1. every block goes to the stack whose box contains the block centre (ties: the smallest such
   box). A block just above/below a stack box (the box was drawn too short) is adopted by that
   stack. Blocks in no stack are counted only when they form a column of their own (a stack the
   detector missed); stray ones are ignored.
   Within a stack only ONE edge is counted: the blocks are grouped by x into edges and the edge
   with the most blocks is used (a detector also finds the other edge or the middle blocks);
2. the blocks of that edge are grouped into LAYERS by height (``edge_count``). The number of
   layers is the edge's height divided by the typical layer step, so one missed block inside the
   edge does not lose a layer.
   * ``blocks``: at least ``pair_share`` of the layers show two blocks side by side (short face /
     corner view) -> count = 2 per inner layer + the blocks seen on the top and bottom layers
     (1 or 2 each; this is how the trader counts);
   * ``pairs``: mostly one block per layer (long face) -> count = 2 x layers - 1 (one single
     pallet assumed; can be off by one);
   When the stack box clearly continues past the outer blocks (more than 1.4 layer steps below
   the lowest block, 1.3 above the top one), one single pallet is added for the missed layer;
   both only when the edge is reliable: at least ``min_blocks`` blocks, median size (shorter
   side) at least ``min_block_size`` x the image's longer side, spanning at least
   ``min_block_coverage`` of the stack box's height;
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

METHODS = ("blocks", "pairs", "height", "default", "manual")
BLOCK_METHODS = ("blocks", "pairs")  # counted from the stack's own edge blocks
ESTIMATED_METHODS = ("height", "default")

DEFAULT_FULL_STACK_SIZE = 20
DEFAULT_MIN_BLOCKS = 2
# Median block size (shorter side) as a share of the image's longer side. 0.006 is ~8 px at
# the 1280 px inference size: below that a detector misses or merges blocks too often.
DEFAULT_MIN_BLOCK_SIZE = 0.006
# The counted blocks must span this share of the stack box's height (a full edge spans ~0.9).
DEFAULT_MIN_BLOCK_COVERAGE = 0.6
# Blocks whose centres are further apart (in x) than this many median block widths belong to
# different edges of the stack (the two blocks of a pair stand ~1 width apart).
EDGE_GAP_WIDTHS = 1.8
# Block centres further apart (in y) than this many median block heights are different layers.
LAYER_GAP_HEIGHTS = 1.0
# Share of layers with two blocks side by side from which the edge is read as "pairs visible".
DEFAULT_PAIR_SHARE = 0.3
# A block outside every stack box joins the stack above/below it when its centre is within this
# many block heights of the box (the detector drew the box a layer too short).
ADOPT_HEIGHTS = 1.2
# A block up to this many layer steps beyond the end block of a stack still belongs to it.
NEXT_LAYER_STEPS = 1.5
# A stack that cannot be counted or compared is assumed full only with at least this many blocks.
MIN_DEFAULT_BLOCKS = 3
# Blocks outside every stack are counted only as a column of at least this many.
MIN_LOOSE_COLUMN = 4
# Bottom edges within this share of the reference stack's height = same distance from the camera.
SAME_DEPTH_TOL = 0.2


@dataclass(frozen=True)
class CountSettings:
    full_stack_size: int = DEFAULT_FULL_STACK_SIZE
    min_blocks: int = DEFAULT_MIN_BLOCKS
    min_block_size: float = DEFAULT_MIN_BLOCK_SIZE
    min_block_coverage: float = DEFAULT_MIN_BLOCK_COVERAGE
    pair_share: float = DEFAULT_PAIR_SHARE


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
    layers: int | None = None  # layers of the counted edge (methods blocks / pairs)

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


def _cx(b: BoxT) -> float:
    return (b[0] + b[2]) / 2


def _cy(b: BoxT) -> float:
    return (b[1] + b[3]) / 2


def _x_groups(blocks: Sequence[BoxT], indices: Sequence[int]) -> list[list[int]]:
    """Blocks grouped into edges: sorted by centre x, a new group starts where the gap to the
    previous centre is more than EDGE_GAP_WIDTHS x the median block width."""
    if not indices:
        return []
    order = sorted(indices, key=lambda j: (_cx(blocks[j]), j))
    width = statistics.median(blocks[j][2] - blocks[j][0] for j in order)
    groups: list[list[int]] = [[order[0]]]
    for prev, j in zip(order, order[1:]):
        if _cx(blocks[j]) - _cx(blocks[prev]) > EDGE_GAP_WIDTHS * width:
            groups.append([j])
        else:
            groups[-1].append(j)
    return groups


def edge_blocks(stack: BoxT, blocks: Sequence[BoxT], indices: Sequence[int]) -> list[int]:
    """The blocks of the counted edge: the x-group with the most blocks (the leftmost on a tie).
    The two blocks of a nested pair stand about one block width apart, so they stay in one
    group; the other edge of the stack and the middle blocks are further away."""
    groups = _x_groups(blocks, indices)
    if not groups:
        return []
    return sorted(max(groups, key=len))  # max() keeps the first (leftmost) on a tie


@dataclass(frozen=True)
class EdgeCount:
    count: int
    layers: int
    pairs_visible: bool  # True: two blocks per layer seen (method blocks); False: method pairs
    top_seen: int = 1       # blocks seen on the top layer (1 or 2)
    bottom_seen: int = 1    # blocks seen on the bottom layer (1 or 2)
    step: float = 0.0       # typical distance between layer centres, pixels (0 = unknown)
    top_y: float = 0.0      # centre of the top layer, pixels
    bottom_y: float = 0.0   # centre of the lowest layer, pixels


# The outer block centres normally sit well within one layer step of the stack box's top and
# bottom (measured on the trader's photos: up to 0.9 at the top, 0.7 at the bottom). When the
# box goes on for more than these many steps, the detector missed that layer (the bottom one
# on the ground, in shadow or snow; the top one against the sky).
MISSED_BOTTOM_STEPS = 1.4
MISSED_TOP_STEPS = 1.3


def with_missed_ends(edge: EdgeCount, box: BoxT, image_height: float) -> EdgeCount:
    """Add a bottom and/or top layer when the stack box clearly continues past the outer blocks.
    An added layer is taken as ONE pallet (stacks start and end with a single pallet). The
    bottom is not added when the box is cut by the bottom of the photo."""
    if edge.step <= 0 or edge.layers < 3:
        return edge
    top_seen, bottom_seen, layers = edge.top_seen, edge.bottom_seen, edge.layers
    top_y, bottom_y = edge.top_y, edge.bottom_y
    if box[3] < image_height - 2 and box[3] - bottom_y > MISSED_BOTTOM_STEPS * edge.step:
        layers, bottom_seen, bottom_y = layers + 1, 1, bottom_y + edge.step
    if top_y - box[1] > MISSED_TOP_STEPS * edge.step:
        layers, top_seen, top_y = layers + 1, 1, top_y - edge.step
    if layers == edge.layers:
        return edge
    count = top_seen + bottom_seen + 2 * (layers - 2) if edge.pairs_visible else 2 * layers - 1
    return EdgeCount(count, layers, edge.pairs_visible, top_seen, bottom_seen, edge.step, top_y, bottom_y)


def edge_count(blocks: Sequence[BoxT], indices: Sequence[int],
               pair_share: float = DEFAULT_PAIR_SHARE) -> EdgeCount:
    """Pallets on one edge of a stack from its blocks (see the module docstring, step 2)."""
    if not indices:
        return EdgeCount(0, 0, False)
    order = sorted(indices, key=lambda j: (_cy(blocks[j]), j))
    bh = statistics.median(blocks[j][3] - blocks[j][1] for j in order)
    bw = statistics.median(blocks[j][2] - blocks[j][0] for j in order)
    layers: list[list[int]] = [[order[0]]]
    for prev, j in zip(order, order[1:]):
        if _cy(blocks[j]) - _cy(blocks[prev]) > LAYER_GAP_HEIGHTS * bh:
            layers.append([j])
        else:
            layers[-1].append(j)

    def seen(layer: list[int]) -> int:  # 1 or 2 blocks side by side
        xs = sorted(_cx(blocks[j]) for j in layer)
        return 2 if any(b - a > 0.5 * bw for a, b in zip(xs, xs[1:])) else 1

    per_layer = [seen(layer) for layer in layers]
    centres = [sum(_cy(blocks[j]) for j in layer) / len(layer) for layer in layers]
    n_layers = len(layers)
    step = 0.0
    if n_layers >= 3:  # layers from the edge's height / typical step: a missed block keeps its layer
        step = statistics.median(b - a for a, b in zip(centres, centres[1:]))
        if step > 0:
            n_layers = max(2, int(round((centres[-1] - centres[0]) / step)) + 1)
    pairs_visible = len(layers) >= 2 and sum(k == 2 for k in per_layer) / len(layers) >= pair_share
    if pairs_visible:
        count = per_layer[0] + per_layer[-1] + 2 * (n_layers - 2)
    else:
        count = max(1, 2 * n_layers - 1)
    return EdgeCount(max(count, 1), n_layers, pairs_visible, per_layer[0], per_layer[-1], max(step, 0.0),
                     centres[0], centres[-1])


def _next_layer(blocks: Sequence[BoxT], idx: Sequence[int], b: BoxT) -> int:
    """-1 / 1 when block `b` sits one layer above / below the blocks `idx` of a stack, in line
    with them; 0 otherwise. Catches the top pallet lying askew, which the stack box often
    leaves out by more than ADOPT_HEIGHTS block heights."""
    if len(idx) < 3:
        return 0
    order = sorted(idx, key=lambda j: _cy(blocks[j]))
    height = statistics.median(blocks[j][3] - blocks[j][1] for j in idx)
    gaps = [g for g in (_cy(blocks[q]) - _cy(blocks[p]) for p, q in zip(order, order[1:]))
            if g > 0.5 * height]
    if not gaps:
        return 0
    step = statistics.median(gaps)
    size = b[3] - b[1]
    if not (0.5 * height <= size <= 2.0 * height):
        return 0
    for end, sign in ((order[0], -1), (order[-1], 1)):
        e = blocks[end]
        dist = (_cy(b) - _cy(e)) * sign
        if 0.6 * step <= dist <= NEXT_LAYER_STEPS * step and abs(_cx(b) - _cx(e)) <= e[2] - e[0]:
            return sign
    return 0


def adopt_blocks(stacks: Sequence[BoxT], blocks: Sequence[BoxT], per_stack: list[list[int]],
                 unassigned: list[int]) -> tuple[list[BoxT], list[int]]:
    """Blocks just above/below a stack box that already has blocks join that stack (in place in
    `per_stack`). Returns the stack boxes grown to include them and the still unassigned blocks."""
    grown = [list(s) for s in stacks]
    left = list(unassigned)
    # The next-layer rule adds one layer to the blocks the box already held, and never takes
    # blocks from a loose column: that is another stack standing behind (hidden_stack_reference).
    base = [list(idx) for idx in per_stack]
    columns = {j for g in _x_groups(blocks, unassigned) if len(g) >= MIN_LOOSE_COLUMN for j in g}
    changed = True
    while changed:
        changed = False
        for j in list(left):
            b = blocks[j]
            cx, cy, bh = _cx(b), _cy(b), b[3] - b[1]
            for i, s in enumerate(grown):
                if not per_stack[i] or not (s[0] <= cx <= s[2]):
                    continue
                if cy > s[1] and cy - s[3] <= ADOPT_HEIGHTS * bh:
                    s[3] = max(s[3], b[3])
                elif cy < s[3] and s[1] - cy <= ADOPT_HEIGHTS * bh:
                    s[1] = min(s[1], b[1])
                elif j not in columns and _next_layer(blocks, base[i], b) == -1:
                    s[1] = min(s[1], b[1])
                elif j not in columns and _next_layer(blocks, base[i], b) == 1:
                    s[3] = max(s[3], b[3])
                else:
                    continue
                per_stack[i].append(j)
                left.remove(j)
                changed = True
                break
    return [tuple(s) for s in grown], left


def loose_columns(blocks: Sequence[BoxT], unassigned: Sequence[int]) -> list[int]:
    """Unassigned blocks that form a column (probably a stack the detector missed)."""
    return sorted(j for g in _x_groups(blocks, unassigned) if len(g) >= MIN_LOOSE_COLUMN for j in g)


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


# A stack estimated from its box is never taken as more than this many times a stack counted
# by blocks: a narrow false box far from the reference otherwise gives absurd numbers.
MAX_HEIGHT_RATIO = 1.5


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


# Tops within this share of the reference stack's height are "level" (same load height).
LEVEL_TOP_TOL = 0.12


def hidden_stack_reference(blocks: Sequence[BoxT], group: Sequence[int], stacks: Sequence[BoxT],
                           refs: Sequence[int]) -> int | None:
    """A column of blocks outside every stack box that stands right ABOVE a counted stack is
    the visible top of a stack hidden behind it (a truck loaded in two rows). Returns the
    counted stack whose top is level with that column (the nearest in x), or None."""
    bh = statistics.median(blocks[j][3] - blocks[j][1] for j in group)
    group = [j for j in group if blocks[j][3] - blocks[j][1] <= 2 * bh]  # not a block: too big
    top = min(blocks[j][1] for j in group)
    bottom = max(blocks[j][3] for j in group)
    cx = statistics.median(_cx(blocks[j]) for j in group)
    front = [i for i in refs if stacks[i][0] <= cx <= stacks[i][2] and bottom <= stacks[i][1] + 2 * bh]
    if not front:
        return None
    level = [i for i in refs if i not in front
             and abs(stacks[i][1] - top) <= LEVEL_TOP_TOL * (stacks[i][3] - stacks[i][1])]
    if not level:
        return None
    return min(level, key=lambda i: abs((stacks[i][0] + stacks[i][2]) / 2 - cx))


def count_photo(stacks: Sequence[BoxT], blocks: Sequence[BoxT], image_size: tuple[int, int],
                settings: CountSettings | None = None, *,
                stack_confidences: Sequence[float] | None = None) -> list[StackCount]:
    """Counts for the stacks of one photo, in input order, plus an unassigned group (last) when
    some blocks fall in no stack box."""
    settings = settings or CountSettings()
    per_stack, unassigned = assign_blocks(stacks, blocks)
    grown, unassigned = adopt_blocks(stacks, blocks, per_stack, unassigned)
    per_stack = [edge_blocks(grown[i], blocks, idx) for i, idx in enumerate(per_stack)]
    confs = list(stack_confidences) if stack_confidences is not None else [None] * len(stacks)
    edges: list[EdgeCount | None] = [
        with_missed_ends(edge_count(blocks, idx, settings.pair_share), grown[i], image_size[1])
        if blocks_reliable([blocks[j] for j in idx], image_size, settings, grown[i]) else None
        for i, idx in enumerate(per_stack)]
    refs = [i for i, e in enumerate(edges) if e is not None]
    out: list[StackCount] = []
    for i, box in enumerate(stacks):
        idx = per_stack[i]
        edge = edges[i]
        layers = None
        if edge is not None:
            count, method, layers = edge.count, ("blocks" if edge.pairs_visible else "pairs"), edge.layers
        elif refs:
            estimates = [edges[r].count * min(height_ratio(box, stacks[r]), MAX_HEIGHT_RATIO)
                         for r in refs]
            count, method = max(1, int(round(statistics.median(estimates)))), "height"
        elif len(idx) < MIN_DEFAULT_BLOCKS:
            # A stack box with next to no blocks in it and no counted stack to compare with:
            # too little shows that pallets are there (false boxes on unrelated photos look
            # like this), so it is not counted.
            count, method = 0, "default"
        else:
            count, method = int(settings.full_stack_size), "default"
        if edge is None and count:
            count = max(count, len(idx))  # an estimate is never below the blocks actually seen
        # The box is returned grown over the blocks adopted above and below it, so the frame
        # drawn for the user covers every pallet that was counted (the base pallet included).
        out.append(StackCount(stack_index=i, box=tuple(grown[i]), confidence=confs[i], count=count,
                              method=method, block_indices=list(idx), layers=layers))
    loose: list[int] = []
    for group in _x_groups(blocks, unassigned):
        if len(group) < MIN_LOOSE_COLUMN:
            continue
        ref = hidden_stack_reference(blocks, group, grown, refs)
        if ref is None:
            loose.extend(group)
            continue
        # The top of a stack standing behind a counted one: the rest of it is hidden, so it
        # is taken to be as high as the counted stack whose top is level with it.
        out.append(StackCount(stack_index=None, box=None, confidence=None,
                              count=max(edges[ref].count, len(group)), method="height",
                              block_indices=sorted(group), unassigned=True))
    if loose:
        out.append(StackCount(stack_index=None, box=None, confidence=None, count=len(loose),
                              method="blocks", block_indices=sorted(loose), unassigned=True))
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


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if 11 <= n % 100 <= 14:
        return many
    if n % 10 == 1:
        return one
    return few if 2 <= n % 10 <= 4 else many


def _where(item: StackNoteItem, multi_photo: bool, lang: str = "en") -> str:
    if lang == "ru":
        return f"стопка {item.stack_id}" + (f" на фото {item.photo_index + 1}" if multi_photo else "")
    return f"stack {item.stack_id}" + (f" in photo {item.photo_index + 1}" if multi_photo else "")


def stack_notes(items: Sequence[StackNoteItem], multi_photo: bool, lang: str = "en") -> list[str]:
    """Notes listing estimated, user-corrected and unassigned counts (included photos only).
    `lang`: "en" (default) or "ru"."""
    notes: list[str] = []
    height = [i for i in items if not i.unassigned and i.method == "height"]
    hidden = [i for i in items if i.unassigned and i.method == "height"]
    default = [i for i in items if not i.unassigned and i.method == "default" and i.count > 0]
    empty = [i for i in items if not i.unassigned and i.method == "default" and i.count == 0]
    pairs = [i for i in items if not i.unassigned and i.method == "pairs"]
    manual = [i for i in items if i.method == "manual"]
    loose = [i for i in items if i.unassigned and i.method == "blocks"]
    ru = lang == "ru"

    def listed(group: Sequence[StackNoteItem]) -> str:
        return ", ".join(f"{_where(i, multi_photo, lang)} ({i.count})" for i in group)

    def in_photo(i: StackNoteItem) -> str:
        if not multi_photo:
            return ""
        return f" на фото {i.photo_index + 1}" if ru else f" in photo {i.photo_index + 1}"

    if pairs:
        notes.append(
            ("Посчитано с длинной стороны, где виден один блок на пару паллет (2 × слои − 1; "
             "возможна ошибка на одну паллету): " if ru else
             "Counted from the long side, where one block per pair of pallets is visible (2 x layers - 1; "
             "can be off by one): ") + listed(pairs) + "."
        )
    if height:
        notes.append(
            ("Оценено по высоте стопки в сравнении со стопками, посчитанными по блокам на том же фото "
             "(возможна ошибка на несколько паллет): " if ru else
             "Estimated from the stack's height, compared with stacks counted block by block in the same "
             "photo (can be off by several pallets): ") + listed(height) + "."
        )
    for i in hidden:
        if ru:
            pallets = _ru_plural(i.count, "паллета", "паллеты", "паллет")
            notes.append(
                f"Стопка{in_photo(i)} почти полностью закрыта другой (видна только верхушка); считаем, что она "
                f"такой же высоты, как соседняя: {i.count} {pallets}. Исправьте число, если знаете точное."
            )
        else:
            notes.append(
                f"A stack{in_photo(i)} is mostly hidden behind another one (only its top is visible); it is assumed "
                f"to be as high as the stack next to it: {i.count} pallets. Correct the number if you know it."
            )
    if default:
        notes.append(
            ("ДОПУЩЕНИЕ, проверьте: ни одну стопку на этом фото не удалось посчитать по блокам, поэтому эти стопки "
             "приняты полными (full_stack_size в prices.yaml; во дворе стопки обычно по 20 паллет, в фуре по 25): "
             + listed(default) + ". Исправьте число, если знаете точное.") if ru else
            ("ASSUMPTION, check it: no stack in the same photo could be counted by its blocks, so these stacks "
             "are assumed to be full stacks (full_stack_size in prices.yaml; yard stacks are usually 20 high, "
             "truck stacks 25): " + listed(default) + ". Correct the number if you know it.")
        )
    if empty:
        where = ", ".join(_where(i, multi_photo, lang) for i in empty)
        notes.append(
            (f"Не посчитано, проверьте: модель отметила стопку, но нашла в ней меньше трёх блоков ({where}). "
             "Если паллеты там есть, введите число вручную.") if ru else
            (f"Not counted, check it: the model marked a stack but found fewer than three blocks in it ({where}). "
             "If pallets are there, enter the number by hand.")
        )
    if manual:
        notes.append(("Задано вручную: " if ru else "Set by the user: ") + listed(manual) + ".")
    for i in loose:
        if ru:
            blocks = _ru_plural(i.count, "блок", "блока", "блоков")
            pallets = _ru_plural(i.count, "паллета", "паллеты", "паллет")
            notes.append(
                f"Вне найденных стопок{in_photo(i)}: {i.count} {blocks} (модель, вероятно, пропустила стопку); "
                f"они посчитаны как {i.count} {pallets}."
            )
        else:
            notes.append(
                f"{i.count} block(s){in_photo(i)} were found outside every detected stack (the model probably missed "
                f"a stack box); they are counted as {i.count} pallet(s)."
            )
    return notes
