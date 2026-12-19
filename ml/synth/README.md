# Synthetic pallet stacks (experiment)

Procedural 3D renders of nested pallet stacks with labels computed from the scene, to test how much
manual labelling synthetic data can replace. Nothing here is used by the backend.

| File | What |
|---|---|
| `render_scenes.py` | Runs inside Blender (tested: Ubuntu `apt install blender`, 4.0.2, Cycles CPU). Parametric EUR pallet (1200x800x144, 9 blocks, deck/stringer/bottom boards; non-standard variants, missing boards/blocks), nested-pair stacking with jitter, scenes: single stack, corner view, row of 2-4 stacks, two stacks in an open truck box, optional back-row distractors; random sun/overcast sky, dirt/snow/asphalt/sand ground, photo billboards, wood tones. Labels by projection + ray casting (hidden blocks are not labelled). |
| `assets/eur_pallet.py` | Externally generated parametric EUR pallet (team-supplied, unchanged apart from a header line). Used with `--pallet-source asset` or `mix`: a small library of pallets is built per scene, baked to meshes and instanced. |
| `postprocess.py` | Phone-like degradation (noise, blur, colour, JPEG) and a Roboflow-YOLO-like dataset: `train|valid/{images,labels}`, `data.yaml` (`names: [stack, block]`), `meta/*.json`, `counts.csv`; contact sheet with labels drawn. Split is grouped by scene (`stackNNNNN_MM`). |
| `count_regressor.py` | Approach B: count from a stack crop (yolo11n-cls backbone + 1 regression output), trained on synthetic crops with exact counts. |
| `eval_real.py` | Runs A (stack + edge-block detector, blocks per stack, face/side guess from block spacing) and B on real photos with known counts; writes annotated images. |

Labels per image: `stack` = one box per front-row stack; `block` = edge blocks on the best visible vertical
edge of each front-row stack (one block per pallet; only blocks with >=35% of their camera-facing sample
points visible and >=10 px wide). `meta/*.json` holds per stack: exact `n_pallets`, `n_pairs`, `single_top`,
`orientation` (`face` = looking at the 800 mm end where both pallets' blocks show, `side` = 1200 mm face where
the partner block is recessed), `n_visible_edge_blocks`, the camera, light and ground.

## Run

```bash
# renderer (no GPU needed); assets dir optional: wood/*.jpg patches, bg/*.jpg backdrops
blender -b -P ml/synth/render_scenes.py -- --out /tmp/synth/own --start 0 --n 100 --seed 1 \
    --assets /tmp/synth/assets --threads 2 [--pallet-source own|asset|mix] [--res 480x640 --samples 12]
python ml/synth/postprocess.py /tmp/synth/own /tmp/synth/ds_own --sheet /tmp/synth/sheet.jpg
yolo detect train data=/tmp/synth/ds_own/data.yaml model=yolo11n.pt imgsz=480 epochs=20 device=cpu
python ml/synth/count_regressor.py train /tmp/synth/ds_own --out reg_own.pt --weights yolo11n-cls.pt
python ml/synth/eval_real.py --det runs/detect/train/weights/best.pt --reg reg_own.pt \
    --truth truth.csv --images REAL_DIR --out /tmp/synth/eval
```

Run several renderer processes in parallel with different `--start` (each image name is unique by index).
Keep renders, datasets and weights outside the repository.

## Notes

* The Ubuntu Blender build has no OpenImageDenoise, so renders use few samples without a denoiser; the
  residual noise is median-filtered in `postprocess.py`.
* Nesting geometry: lower pallet upside down, upper face up and shifted 145-227 mm across the 800 mm side,
  its bottom boards resting on the lower pallet's stringer boards (pair = 188 mm instead of 288 mm).
* Known gap: a front-row stack is labelled from its projected extent even when something (truck door,
  wall) hides it completely; such images show up with `n_visible_edge_blocks == 0` and should be dropped
  (the regressor already skips stacks with fewer than 3 visible edge blocks).
* `eval_real.py --edge-frac 0.2` keeps only blocks in the outer 20% band of each stack box; without it a
  detector that fires on all blocks counts 3-5x too many.
* The external asset was written for Blender 4.3; on 4.0 it builds fine (the Weighted Normal modifier only
  warns that Auto Smooth is off).
