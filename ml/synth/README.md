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
