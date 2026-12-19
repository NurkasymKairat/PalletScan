"""Counting rules compared in the synthetic experiment (pure functions, no model).

Every rule takes the detections of one photo and returns one count per stack box:

    stacks: [(x1, y1, x2, y2)], stack_side: [bool] (True = detector class `stack_side`),
    blocks: [(x1, y1, x2, y2)], image_size: (W, H)

* ``prod``       the production function ``backend/app/stacks.py::count_photo`` unchanged (biggest
                 vertical column of blocks; height / default fallbacks).
* ``prod_side``  production, but a stack the detector calls `stack_side` counts 2 x its column
                 (from the long side only one block per nested pair is visible).
* ``env_sp``     envelope (see ``envelope``: the outermost block of every height level on the left or
                 the right side, see ``pick_envelope``), doubled when the step ratio says one block per pair.
* ``env_lv``     envelope blocks grouped into height levels (centres closer than ``level_gap`` x the median
                 block height = one level, i.e. one nested pair), count = 2 x levels (odd stacks +1).
* ``spacing``    production's column, then decide "one block per pallet" vs "one block per pair" from
                 the geometry of that column alone: mean vertical step between its blocks divided by
                 the median block height. A nested pair is ~188 mm high and a block ~78 mm, so the
                 step is ~1.2 block heights when both blocks of a pair are in the column and ~2.4
                 when only one per pair is; above ``ratio`` the column is doubled. This works whichever
                 face (and whichever zigzag sub-column) the column comes from, without a side class.

Fallbacks (``height``/``default``) are the production ones for all rules: rules only change stacks that
production counts by blocks.
"""
from __future__ import annotations

import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, "..", "..", "backend"))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from app import stacks as S  # noqa: E402

RULES = ("prod", "prod_side", "spacing", "env_sp", "env_lv")


def envelope(blocks, idx, side, overlap=0.3):
    """Outermost block of every height level on one side (`left`/`right`) of a stack: a block is kept when
    no other block of the stack overlaps it vertically (>= `overlap` of the smaller height) and lies
    further out by more than half a block width. With nested pairs the two blocks of a pair are at almost
    the same height, so this keeps ONE block per pair from any face (short face with the zigzag, long face,
    corner view) and is insensitive to how many inner/middle blocks the detector also found."""
    out = []
    for j in idx:
        b = blocks[j]
        cx, w, h = (b[0] + b[2]) / 2, b[2] - b[0], b[3] - b[1]
        outer = False
        for k in idx:
            if k == j:
                continue
            c = blocks[k]
            ov = min(b[3], c[3]) - max(b[1], c[1])
            if ov < overlap * min(h, c[3] - c[1]):
                continue
            ck = (c[0] + c[2]) / 2
            if (side == "left" and ck < cx - 0.5 * w) or (side == "right" and ck > cx + 0.5 * w):
                outer = True
                break
        if not outer:
            out.append(j)
    return out


def pick_envelope(blocks, idx):
    """Left or right envelope: the one whose blocks are wider (the face seen more frontally; on a
    receding face perspective shifts the blocks of one pair to different heights and the envelope
    there keeps more than one block per pair)."""
    l, r = envelope(blocks, idx, "left"), envelope(blocks, idx, "right")
    if not l or not r:
        return l or r

    def wid(e):
        return statistics.median(blocks[j][2] - blocks[j][0] for j in e)
    wl, wr = wid(l), wid(r)
    if abs(wl - wr) < 0.1 * max(wl, wr):
        return min(l, r, key=len)
    return l if wl > wr else r


def levels(blocks, idx, level_gap=1.2):
    """Number of height levels among the blocks idx (sorted centres; a new level starts where the step to
    the previous centre exceeds level_gap x the median block height)."""
    if not idx:
        return 0
    ys = sorted((blocks[j][1] + blocks[j][3]) / 2 for j in idx)
    bh = statistics.median(blocks[j][3] - blocks[j][1] for j in idx)
    return 1 + sum(1 for a, b in zip(ys, ys[1:]) if b - a > level_gap * bh)


def column_step_ratio(blocks, idx):
    """Mean vertical step between the centres of the column's blocks / median block height."""
    if len(idx) < 3:
        return None
    ys = sorted((blocks[j][1] + blocks[j][3]) / 2 for j in idx)
    step = (ys[-1] - ys[0]) / (len(ys) - 1)
    bh = statistics.median(blocks[j][3] - blocks[j][1] for j in idx)
    return step / max(bh, 1e-6)


def count(rule, stacks, stack_side, blocks, image_size, ratio=1.8, settings=None):
    """[(count, method, block_indices, extra)] per stack (unassigned group dropped: reported separately)."""
    res = S.count_photo(stacks, blocks, image_size, settings)
    out = []
    per = [r for r in res if not r.unassigned]
    if rule in ("env_sp", "env_lv"):
        assigned, _ = S.assign_blocks(stacks, blocks)
        for i, r in enumerate(per):
            if r.method == "blocks":
                r.block_indices = pick_envelope(blocks, assigned[i])
    # production's per-stack results, then the rule's correction for block-counted stacks
    doubled = []
    for i, r in enumerate(per):
        n_col = len(r.block_indices)
        if rule == "env_lv" and r.method == "blocks":
            n_col = levels(blocks, r.block_indices)
        f = 1
        rr = column_step_ratio(blocks, r.block_indices)
        if r.method == "blocks":
            if rule == "prod_side" and stack_side[i]:
                f = 2
            elif rule in ("spacing", "env_sp") and rr is not None and rr > ratio:
                f = 2
            elif rule == "env_lv":
                f = 2
        doubled.append(f)
        out.append([n_col * f if r.method == "blocks" else r.count, r.method, r.block_indices,
                    {"col": n_col, "step_ratio": None if rr is None else round(rr, 2), "x2": f == 2}])
    # height-estimated stacks scale with the corrected reference counts
    if rule != "prod":
        refs = [i for i, r in enumerate(per) if r.method == "blocks"]
        for i, r in enumerate(per):
            if r.method == "height" and refs:
                est = [out[k][0] * S.height_ratio(stacks[i], stacks[k]) for k in refs]
                out[i][0] = max(len(r.block_indices), int(round(statistics.median(est))))
    unassigned = sum(len(r.block_indices) for r in res if r.unassigned)
    return out, unassigned
