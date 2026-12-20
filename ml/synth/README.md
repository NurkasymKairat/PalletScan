# Synthetic pallet stacks (experiment)

Procedural 3D renders of nested pallet stacks with labels computed from the scene, to test how much
manual labelling synthetic data can replace. Nothing here is used by the backend.

| File | What |
|---|---|
| `render_scenes.py` | Runs inside Blender (tested: Ubuntu `apt install blender`, 4.0.2, Cycles CPU). Scenes: single stack, corner view, row of 2-4 stacks, yard (front row + back row + clutter), two stacks in a box truck. Writes raw renders and per-stack metadata with EVERY visible block (ray-cast). |
| `assets/pallet_v2.py` | Externally generated parametric pallet asset v2 (team-supplied, unchanged apart from a header line): EPAL and generic (non-EPAL) pallets, 1200x800/1000, weathered wood material driven by per-object colour/alpha and mesh attributes. Default pallet source (`--pallet-source v2`). Runs unpatched on Blender 4.0.2; ~0.05 s per pallet at `detail='low'`. |
| `assets/eur_pallet.py` | Asset v1 (EPAL only). Kept because the first render set of the second run (`r1`, `--pallet-source mix`) used it. |
| `postprocess.py` | Phone-like degradation (auto exposure, noise, blur, colour, vignetting, JPEG) and a Roboflow-YOLO-like dataset: `train|valid/{images,labels}`, `data.yaml`, `meta/*.json`, `counts.csv`, contact sheet, optional zip for `ml/prepare_dataset.py`. Label design chosen here (see below). Split grouped by scene. |
| `count_rules.py` | Counting rules compared here; `prod` imports the production `backend/app/stacks.py::count_photo` unchanged. |
| `eval_synth.py` | Per-stack count error of every rule on a synthetic split (exact counts), with a detector or `--oracle` (labels as detections). |
| `eval_real.py` | Detector + every rule on real photos with known counts, several inference sizes and tiling; annotated images. |

## Scene generator (state after the second run)

* **Pallets**: v2 asset library of 14 pallets per scene (~70% generic, ~30% EPAL; all wood variants, dirt on,
  snow patches in winter scenes, defects chip/crack/missing board/missing block/skewed block at moderate rates),
  baked to meshes and instanced with per-instance wood colour and wear (object colour/alpha drive the asset's
  material, so 14 meshes still give varied pallets). Mixed EPAL/generic and 800/1000 mm pallets in one stack.
* **Nesting from the actual parts**: for each pair the offset along the short side is searched so that the upper
  pallet's block rows (blocks + bottom board, measured from the baked parts) fall into the gaps of the lower
  pallet's rows with 8 mm clearance; the upper pallet rests on the lower one's cross boards or, if higher, with its
  cross boards on the lower one's bottom boards. Pairs that cannot nest (e.g. 800 on 1000 with wide blocks) are
  stacked flat, as in real messy stacks. Messy stacks: shift/rotation jitter, lean, an occasional pallet lying flat.
* **Scenes**: back-row stacks are placed BEHIND the front row (fix of the first run's bug; checked on contact
  sheets), often 0.1-1.5 m behind it; clutter (loose/leaning pallets, boards, debris, plastic sheets, tarps on back
  stacks); snow caps on stacks in winter scenes; harsh low sun with deep shadows or overcast; truck interiors.
* **Camera**: phone main camera (lens 24-29 mm on a 36 mm vertical sensor, sometimes 2x), height 0.9-1.85 m,
  distance solved for the framing (fill 0.55-1.15 of the frame, i.e. stacks are often cut by the frame); low stacks
  are framed smaller. Backdrops are tree-only crops of non-evaluation photos (the first run used crops of the
  evaluation photos as backdrops and wood patches - leakage, removed).
* **Labels** (`meta/*.json` per front-row stack): exact `n_pallets`, `orientation` (`side` when the short 800 mm
  face takes < 30% of the projected width, i.e. only the long face is seen), the stack box (bbox of the
  ray-cast visible part), every visible block (>= 30% of the camera-facing side-face samples visible, >= 8x6 px)
  with its pallet index and position, and the best visible corner column (`edge_blocks`). A stack is labelled only
  when >= 12% of its box is visible, >= 30% of it is in frame and it shows >= 2 blocks (or is small/far: then a
  box without blocks, as in the manual rules). Fully hidden stacks no longer get a `stack` label.

## Label design

Both designs were rendered from the same scenes and trained (see Results); **(b) one-edge labels won on the real
photos and is the recommended design**, against the prior expectation for (a):

* (a) `--blocks all`: every visible block of the front-row stacks (~130 blocks per image). The detector then
  fires on every block, also on the truck bumper and clutter. The production column rule cannot pick one edge
  out of that (consecutive-centre grouping chains all columns of a face into one "column": 3-5x over-count on
  synthetic and real data). Only the new `env_lv` rule (below) recovers sensible counts, and stack boxes in rows
  were worse than with (b).
* (b) `--blocks edge`: the blocks of the best visible corner column, as in the manual labelling rule. The detector
  learns to fire on the nearest corner column only, which is what the production function expects; it also
  learned to ignore the back row in the snowy yard photo. Synthetic labels contain only the VISIBLE blocks of
  that column: from the long side that is often one block per nested pair (the recessed partner is hidden), from
  the short face both blocks of the pair (zigzag).
* Side view: `--side-class` labels stacks seen only from the long side as `stack_side`. Trained with design (a)
  it told face from side correctly on the real truck photo (left `stack`, right `stack_side`) and on 70/75
  synthetic validation stacks, but doubling the side stacks' column (`prod_side`) did not help with (a)'s
  detections. Not needed with the `env_lv` rule, which works for both views. Note: `ml/prepare_dataset.py`
  accepts only the two classes, so `stack_side` data cannot go through it yet.
* Counting rule `env_lv` (`count_rules.py`): per stack, the outermost block of every height level on the
  left or right side (the side whose blocks are wider = seen more frontally), grouped into height levels
  (one level = one nested pair; the two blocks of a pair are at almost the same height in every view), count =
  2 x levels. It is independent of face/side, of the zigzag splitting a column, and of extra inner blocks.
  On oracle labels of the r1 set (150 stacks) its MAE is 1.05 with edge labels and 1.61 with all-block labels
  (production column rule: 2.71 and 41). Odd stacks come out +1 (it counts pairs).

## Run (exact recipe of the second run)

```bash
S=/tmp/synth2                        # outputs outside the repository
# backdrops: tree-only crops of photos that are NOT in the evaluation set; wood/: optional texture patches
# 1) renders: 4 processes x 1 thread (4 cores), ~65 s per 768x1024 image per process (~3.7 images/min)
for k in 0 1 2 3; do
  blender -b -P ml/synth/render_scenes.py -- --out $S/r2 --start $((10000+k*1000)) --n 400 --seed 21 \
      --assets $S/assets --threads 1 --res 768x1024 --samples 8 &
done
# (r1: same command with --pallet-source mix --res 960x1280 --samples 10 --seed 11 --start k*1000)
# 2) datasets
python ml/synth/postprocess.py $S/r1 $S/r2 --out $S/ds_all --blocks all --side-class --sheet $S/sheet.jpg
python ml/synth/postprocess.py $S/r1 $S/r2 --out $S/ds_edge --blocks edge
python ml/synth/postprocess.py $S/r1 $S/r2 --out $S/ds_edge_zip --blocks edge --zip $S/synth_stack_block_edge.zip
python ml/prepare_dataset.py --src $S/synth_stack_block_edge.zip --out $S/prep --overwrite
# accepted as stack_block; it warns for most photos that blocks != trader count: synthetic edge labels hold
# only the VISIBLE blocks of the column (one per pair from the long side, none on hidden pallets)
# 3) training
# both on 4 cores in parallel, 2 threads each (16 GB RAM: no cache=ram for two runs; a third run OOMs)
OMP_NUM_THREADS=2 yolo detect train data=$S/ds_edge/data.yaml model=yolo11n.pt imgsz=1024 epochs=100 time=1.25 \
    batch=8 workers=1 device=cpu close_mosaic=2 patience=100 name=B          # 13 epochs in 1.25 h
OMP_NUM_THREADS=2 yolo detect train data=$S/ds_all/data.yaml model=yolo11n.pt imgsz=1024 epochs=100 time=1.05 \
    batch=4 workers=0 device=cpu close_mosaic=2 patience=100 name=A          # 9 epochs in 1.05 h
# 4) evaluation
python ml/synth/eval_synth.py --det best.pt --data $S/ds_all --imgsz 1024      # --oracle: labels as detections
python ml/synth/eval_real.py --det best.pt --truth truth.csv --images REAL_DIR --out $S/eval \
    --imgsz 1024 1600 2048 --tile 0 2
```

## Results

Second run (all numbers from one session on 4 CPU cores, no GPU; about 3.5 h wall time in total).

**Data**: 361 renders, 319 train / 42 validation (grouped by scene), 716 front-row stack boxes.
* `r1`: 88 renders at 960x1280, 10 samples, `--pallet-source mix` (own box pallets EPAL + crude, v1 asset),
  ~55 s per image per process, 22 min on 4 processes (stopped when the v2 asset arrived).
* `r2`: 273 renders at 768x1024, 8 samples, `--pallet-source v2`, 65.8 s per image per process (3.7 images/min on
  4 processes), 75 min. 768x1024 was chosen over 960x1280 to get more images in the budget: a 20-high stack that
  fills 80% of the frame has ~30 px tall edge blocks at 1024 px; median labelled block 16-19 px.

**Training**: yolo11n from COCO weights, imgsz 1024, CPU. B (one-edge labels, 2 classes): 13 epochs, 1.25 h,
val mAP50 0.80 (stack 0.99, block 0.61). A (all blocks + `stack_side`, 3 classes): 9 epochs, 1.05 h, mAP50 0.85
(stack 0.95, block 0.71, stack_side 0.90). yolo11s was not trained (no time left).

**Synthetic validation** (42 images, 75 matched stacks, exact counts; `eval_synth.py`, imgsz 1024):

| model | rule | MAE | exact | within 1 | within 2 |
|---|---|---|---|---|---|
| B edge | prod (production) | 5.44 | 13% | 24% | 29% |
| B edge | env_lv | 2.39 | 19% | 41% | 60% |
| A all | prod (production) | 32.8 | 0% | 1% | 5% |
| A all | env_lv | 2.89 | 16% | 39% | 60% |

**Real photos** (4 photos with trader counts, never used for training or tuning; per stack left to right):

| photo | true | B prod (+unassigned) | B env_lv | A env_lv (1024) |
|---|---|---|---|---|
| single stack | 20 | 17 (+5) | 18 | 18 |
| row of 4 | 20, 20, 20, 20 | 20, 19, 16, 17 | 22, 22, 18, 22 | 20, 12, 16 (3 stacks found) |
| truck | 25 face, 25 side | 25, 17 | 26, 20 | 26, 28 |
| snowy yard | 20, 20, ~10 | 9, 20, 9 (+1) | 16, 22, 12 | 20, 22, 24 |
| total | 200 | 176 | 198 | 186 |

(B at imgsz 1024, no tiling.) Inference at 1600/2048 px or 2x2 tiles made things worse: the stack detector
splits stacks into several boxes at a scale it never saw in training (e.g. 6 boxes on the single stack at 2048).
B's annotated images: the 4 stacks of the row, both truck stacks and the 3 front stacks of the yard are found,
the back row of the yard gets no box; the single close-up stack's box misses its bottom two pallets; on the
long side of the truck stack only 17 blocks are found (13 are clearly visible), so production counts 17 for 25.

**What did not work / open**
* All-block labels (design a) with the production rule; the regressor (first run); upscaled/tiled inference.
* Side-view stacks: production counts the visible blocks (one per pair) -> about half; `env_lv` fixes the
  principle (20 for 25 on the truck), the detector still misses blocks there.
* Messy and very close stacks: box truncation and spurious levels (yard left stack 16 for 20).
* Four photos are a sanity check, not a measurement.

## Notes

* The Ubuntu Blender build has no OpenImageDenoise, so renders use few samples without a denoiser; the
  residual noise is median-filtered in `postprocess.py`.
* The external assets were written for newer Blender 4.x; both build on 4.0.2 (v1's Weighted Normal modifier only
  warns that Auto Smooth is off; v2 needed no patch).
* The approach-B count regressor of the first run was dropped (off by 1-12 pallets per stack).

## After the second run: production counting rule changed

The production function `backend/app/stacks.py::count_photo` (rule `prod` in `count_rules.py`) was rewritten
after this experiment (layers of pairs, see DECISIONS.md entry 17). The `prod` columns in the tables above were
measured with the OLD rule (biggest column of blocks). With the new rule and the same model B at 1024 px, block
confidence 0.25: real photos 19 | 20, 20, 18, 18 | 25, 27 | 19, 20, 10 (total 196 of 200); synthetic
validation 75 stacks, mean error 2.15, 68% within 2. The rule was designed on the same four real photos, so
this is not an independent test. A second pass on a crop of each stack (blocks upscaled) made synthetic
validation worse (mean error 3.2) and is not used.

Known mismatch: the generator stacks pure pairs from the ground; real yard stacks start and end with a single
pallet (20 = 1 + 9 pairs + 1).

## Third run: renders closer to the real photos

Changes in `render_scenes.py` (default `--mix v3`; `--mix v2` keeps the second run's scene mix and pure-pair
stacking, though not its exact random streams). Label rules are unchanged (one-edge design: the best visible corner
column; both blocks of a pair from the short face/corner, single pallets' edge block too).

* **Stacking as in the real yard/truck** (DECISIONS.md entry 17): per stack a random layout among
  single + pairs + single (`SPS`, a yard 20 = 1 + 9 pairs + 1), pairs + single on top (`PS`, a truck 25 = 12 pairs
  + 1), single at the bottom + pairs (`SP`) and pure pairs (`P`), restricted by parity. Pallets per stack 4..25
  with peaks at 20 (33%) and 25 (17%). `n_pallets` is exact; `layout` and `layers` (bottom to top, `S` single,
  `P` pair, `U`+`C` a pair whose upper pallet lies crooked on top) are in the meta.
* **Untidy tops**: 25% of stacks (50% of partial ones, i.e. not 20/25) have the top 1-2 pallets shifted
  2-11 cm and turned 1.5-7 degrees; 30% of those have the last pallet lying crooked on top (turned 10-40 degrees,
  tilted 2-7 degrees, not nested). `untidy`/`crooked` in the meta.
* **New scene kinds** (v3 weights): `truck_back` 30, `close` 25, `long` 13, plus the old `corner` 8, `row` 9,
  `yard` 10, `single` 5 (the old `truck` kind is only in v2).
  * `truck_back`: a big truck (2.35-2.48 m wide, floor 1.0-1.3 m) or a small van (Gazelle-like: 2.05-2.25 m wide,
    floor 0.75-1.05 m, roof 3-20 cm above the tallest stack, a stack to the roof holds 21-24; tent bodies with
    coloured walls) seen from the open back at 0.5-3 m (ultra-wide 13-16 mm when closer than 1.4 m). Front row:
    two stacks side by side, one showing its short face and one its long face (80%), or one stack; 55% of front
    stacks are full, others partial. 0-2 further full stacks stand behind the front row (role `behind`): they are
    labelled only when their edge column covers more than half of their projected height (`edge_vis` > 0.5, >= 3
    edge blocks), so a stack showing only its top layers over another one gets no label. Daylight through the
    open back is an area light with sky-like radiance; 35% phone flash.
  * `close`: portrait phone shot of 1-3 stacks from a corner (45-57 degrees off the face) at 1.5-4 m from the nearest
    stack's corner, camera 1.2-1.7 m high, slight tilt and roll; dirt/grass/snow ground; always clutter, 60% a
    back row.
  * `long`: 1-3 stacks with the 1200 mm face towards the camera (within 17 degrees), one block per layer visible.
* **Background without photos**: run 3 uses no `--assets` (no photo backdrops or wood photo textures). Procedural
  background instead: tree clumps, sheds/warehouses/containers, fences, parked vehicles 6-35 m away; new `grass`
  ground; the ground plane is larger so its edge is not in view.
* **Stacks cut by the frame** (close shots, ultra-wide in trucks) were left unlabelled when < 30% of their projected
  box was in frame, even with 20+ clearly visible blocks (2 of the first 28 truck renders). Such a front-row stack is
  now labelled when its visible edge column has >= 4 blocks (`KEEP_CUT_EDGE_BLOCKS` in `render_scenes.py`;
  `postprocess.py --keep-cut 4` re-applies it to metas rendered before the rule; `keep_cut` in the meta).
* `--res-mix 768x1024:0.75,960x1280:0.25` picks the resolution per image.

```bash
S=/tmp/synth3
# sample check first (per new kind, labels drawn and inspected):
#   blender -b -P ml/synth/render_scenes.py -- --out $S/s1 --start 0 --n 3 --seed 31 --kind truck_back --threads 1 \
#       --res 768x1024 --samples 8          (same with --kind close / long)
# full run: 4 processes x 1 thread on 4 cores
for k in 0 1 2 3; do
  blender -b -P ml/synth/render_scenes.py -- --out $S/r3 --start $((k*1000)) --n 130 --seed 33 --threads 1 \
      --res 768x1024 --res-mix 768x1024:0.75,960x1280:0.25 --samples 8 &
done
python ml/synth/postprocess.py $S/r3 --out $S/ds_edge --blocks edge --val 0.15 --keep-cut 4 --sheet $S/sheet.jpg
```

**Third-run set** (stopped at 300 images on request instead of 500: 108.7 s per image per process on 4 processes
x 1 thread, i.e. ~2.2 images/min; truck interiors 158 s): 300 images (215 at 768x1024, 85 at 960x1280),
260 train / 40 valid, 576 labelled stacks, 8624 edge-block boxes. Scene kinds: truck_back 93 (46 van, 47 truck;
82 stacks behind the front row, 22 of them labelled by the >50% edge rule; 29 with flash), close 70, long 47,
yard 27, row 27, corner 22, single 14. Views of labelled stacks: face 319, long side 257. Layouts: SPS 209, PS 195,
P 120, SP 52; untidy tops 244, crooked top pallet 69. n_pallets: 20 x150, 25 x88, 23 x50, 22 x32, 24 x26, the rest
spread over 4-21. 9 cut stacks labelled by `--keep-cut 4`; 5 front-row stacks remain unlabelled (too little visible).

### Pallet asset v3 (`--pallet-source v3`, first used in the fourth run)

`assets/pallet_v3.py` (team-supplied) adds 1200x1000 generic pallets (`generic_1000`), wet / two_tone wood,
broken boards, rotated blocks and a mud layer. With `--pallet-source v3` the per-scene library (16 pallets) is half
1200x1000 and half 1200x800 (generic pallets re-seeded until they are 800 wide, plus EPAL); each stack is made of ONE
pallet size (`--p-wide 0.55` = share of 1200x1000 stacks; in a truck the whole load is one size and the layout
widens accordingly). Rates per library pallet: wet 1.2/16.2 and two_tone 1.5/16.2 of the variant weights, mud 25%,
broken_board 15%, rotated_block 15%, pressed blocks re-drawn for 30%. Because a stack draws many library
pallets, a rotated block ended up in almost every stack; now only `--rot-block-stacks 0.17` of the stacks may use the
rotated-block pallets (the stack then starts with one), the others skip them: 12% of the v3 stacks of the fourth run
contain one. `pallet_size`, `variants`, `defects` per stack in the meta. `--pallet-source v2` is unchanged.

## Fourth run: bases in snow and shadow, angled rows, vans with hidden bottoms, v3 pallets, negatives

Aimed at the failures seen on the trader's photos: the bottom layer missed when the stack stands in snow or in
shadow, the stack box ending above a bottom layer half hidden by the neighbour stack in a small van, far stacks of a
row seen at an angle (small blocks), 1200x1000 pallets (never in training before), and a false block on a photo
without pallets. Everything new is behind `--mix v4` (or `--kind`/`--base`/`--fine`); `--mix v3` and `--mix v2`
behave as before (v3 pallets: see the rotated-block change above).

**`--mix v4`** draws one of four groups per scene (`group` in the meta):

* `plain` (45): a third-run scene (kind drawn from the v3 mix) with v3 pallets.
* `base` (30): an outdoor scene (close 35, row 20, yard 20, corner 15, single 10) with `base` `snow` or `shadow`:
  * `snow`: the snow surface lies 30-80 mm above the stack floor (`snowground` plane at that height), and a snow
    heap mesh around each front stack (and half of the others) rises 0-50 mm more against the bottom pallet and
    falls off over 0.1-0.35 m. Snow never covers more than 70% of the bottom pallet's block height. 30% of these
    scenes also get the low sun of `shadow`.
  * `shadow`: dark ground (wet mud, asphalt, dirt, sometimes snow) and either a low sun (5-14 degrees, 65%) from
    behind the photographer whose light is blocked by a row of uneven boxes far behind the camera (invisible to the
    camera), so the bottom 0.15-0.6 m of the stacks lie in shadow (`base_shadow` in the meta), or overcast light (35%).
    Exposure is set for the bright top (`expose_top`); `postprocess.py` then caps its auto gain at 1.05 for these
    images so the shaded base stays dark.
* `angled` (13): a yard row of 3-5 stacks seen 54-75 degrees off its front, aimed between the near end and the
  middle, framed for the whole row (fill 0.8-1.1), back row in 50%, clutter in 70%; half of these at the larger
  resolution of `--res-mix`.
* `van_hidden` (12): a van (truck_back) with a low stack (5-16) near the door in one lane and a full stack set back
  0.35-1.3 m in the other lane; the camera (1.5-3.2 m from the door, no ultra-wide) stands on the low stack's side,
  so the low stack hides part of the bottom layers of the set-back one. The van body is made deep enough for every
  stack (with `--mix v4` for all truck_back scenes: before, a stack behind the front row of a short van could stick
  out through its front wall).

With `--pallet-source auto` the `plain` scenes use v3 pallets and the other groups v3 with `--p-v3 0.5`, else v2.

**Label changes with `--mix v4`** (`label_scene(fine=True)`, `fine_labels` in the meta):

* Exact stack boxes: the coarse grid box (hits grown by one grid cell) is refined by scanning each edge with rays
  every 1.5 px, and it always contains its labelled edge blocks. Boxes of earlier runs are up to one grid cell
  (~1/26 of the stack height) looser.
* Bottom under snow: blocks of the two lowest pallets are labelled when >= 10% of their sides is visible and
  visible + snow-covered >= 30% (`snow` = covered share, per block). The box covers the visible part. The stack box
  ends at the snow line.
* Hidden bottom: when the rays to the bottom pallet's floor corners hit another object first (a neighbour stack,
  clutter; not snow, not the ground), the box is extended down to the lowest such corner (`amodal_bottom_px`). This
  applies to every stack, not only in vans, so that one rule holds everywhere.
* Edge column: among corner columns with the same number of visible blocks the one nearest to the camera is taken
  (before: the larger summed visibility, which sometimes picked the far corner).

**Negatives** (`--kind negative`, `negative` in the meta): no pallets at all and empty labels. Variants: an empty yard
(5) with 0-4 groups of block-like distractors (plank stacks with spacer sticks, loose boards, cardboard boxes, bricks,
slatted crates, concrete blocks) and tarps, an empty truck or van body (2) with or without boards/boxes/crates, and a
wooden desk or workbench in front of a wall (3) with a soldering iron, mugs, small wooden blocks, boxes, papers and
tools under a ceiling lamp. `main()` writes these although no stack is labelled.

```bash
S=/tmp/synth4
# samples first (labels drawn and inspected), e.g.
#   blender -b -P ml/synth/render_scenes.py -- --out $S/s3 --start 50 --n 1 --seed 43 --mix v4 --pallet-source auto \
#       --kind close --base snow --threads 1 --res 768x1024 --samples 8      (also --kind angled / van_hidden / negative)
for k in 0 1 2 3; do   # stopped after 74 min
  blender -b -P ml/synth/render_scenes.py -- --out $S/r4 --start $((k*1000)) --n 80 --seed 44 --mix v4 \
      --pallet-source auto --threads 1 --res 768x1024 --res-mix 768x1024:0.75,960x1280:0.25 --samples 8 &
done
for k in 0 1 2 3; do   # negatives
  blender -b -P ml/synth/render_scenes.py -- --out $S/neg --start $((5000+k*100)) --n 11 --seed 46 --mix v4 \
      --kind negative --threads 1 --res 768x1024 --res-mix 768x1024:0.75,960x1280:0.25 --samples 8 &
done
python ml/synth/postprocess.py $S/r4 --out $S/ds_edge --blocks edge --val 0.15 --keep-cut 4 --sheet $S/sheet.jpg
python ml/synth/postprocess.py $S/neg --out $S/ds_neg --blocks edge --val 0
```

**Fourth-run set**: 181 images in 74 min on 4 processes x 1 thread (97.7 s per image per process, labelling 1-36 s of
it), 158 train / 23 valid, 374 labelled stacks, 5625 edge-block boxes.

| group | images | kinds | v3 / v2 pallets |
|---|---|---|---|
| plain | 81 | truck_back 27 (14 van, 13 truck), close 19, long 12, row 8, yard 6, corner 5, single 4 | 81 / 0 |
| base | 61 | close 20, row 14, corner 13, yard 8, single 6; snow 32 (7 with low sun), shadow 29 (20 low sun, 9 overcast) | 26 / 35 |
| angled | 19 | angled | 10 / 9 |
| van_hidden | 20 | van_hidden | 6 / 14 |

All: 123 images with v3 pallets (68%), 58 with v2; labelled stacks by size 1200x1000: 138, 1200x800: 116, v2: 120.
65 images at 960x1280 (36%, more than the 25% asked of `--res-mix`: angled scenes take the larger size half of the
time, the rest is chance). 35 of 290 v3 stacks contain a rotated block. Snow: the bottom pallet's edge block is
labelled in 46 of 57 labelled snow stacks (49 edge blocks partly under snow). 57 stack boxes were extended over a
hidden bottom (median 5 px, 4 over 50 px; 7 in van_hidden scenes). 8 stacks behind the front row are labelled.
25 front-row stacks stay unlabelled (too little visible).

**Negatives**: 44 images in 7 min (scenes without stacks render fast): 24 yard, 13 desk, 7 truck/van. In the Colab
archive (`palletscan_train2.zip`, built outside the repository) 39 go to train and 5 to valid, each with an empty
label file. Seen on the sheet: one desk render is nearly white (overexposed), two frames show mostly a wall, and a few
yard frames show only ground and background with no distractor; they still serve as negatives. An earlier desk lamp
setting (80-400 W) overexposed most desk scenes and was lowered to 8-50 W before this set was rendered.

**Known mismatches / problems seen on the samples**

* Snow is a flat, uniform, slightly blue-grey material; the heaps are low (the 70% burial cap leaves 0-25 mm for the
  heap when the snow is already 60-80 mm deep), so "snow heaped against the base" is weak in most images. Snow in the
  caster's shadow looks grey, not like snow.
* A half-buried block often shows only a thin strip (8-10 px high) above the snow; it is labelled when its strip
  is >= 6 px high, otherwise not (11 of 57 snow stacks have no bottom edge block label, for this or other reasons).
* Shadow scenes: with overcast light the base is only slightly darker than the top; the strong cases are the
  low-sun ones. The shadow line is straight-ish (boxes of different heights), real shadows of neighbour stacks are
  not modelled.
* van_hidden: the set-back stack's outer side usually stays visible down to the floor, so in most of these scenes
  the box reaches the floor without the amodal extension; the extension itself happened in 7 of them.
* The amodal bottom rule also extends boxes in rows and close shots behind clutter in front of a stack. With the
  production rule (DECISIONS.md entry 26: a box continuing > 1.4 layer steps below the lowest block adds a single)
  a model trained on these boxes may add a pallet for a stack whose hidden bottom it cannot see; worth checking.
* Angled rows: sometimes the camera ends up close to the nearest stack, so it fills most of the frame and only 1-2
  far stacks are small.
* The rest as in the third run (procedural background, no photo textures, renders noisier than phone photos).
