# PalletScan - ML training and evaluation

This folder holds everything needed to turn the team's labelled pallet photos into
the detector used by the backend (`backend/models/pallet.pt`) and to measure how
well the whole system works.

```
ml/
├── data.yaml                 Ultralytics dataset config (classes `stack`, `block` by default, paths)
├── pallet_classes.py         fixed class lists shared by all scripts
├── prepare_dataset.py        Roboflow export -> grouped train/val/test split
├── train.py                  YOLO fine-tuning, copies best.pt to backend/models/
├── colab_train.ipynb         same training on a free Colab GPU
├── requirements.txt          full toolchain (ultralytics -> torch)
├── requirements-eval.txt     light deps: prep, metrics, tests, eval from JSON
├── eval/
│   ├── eval_detection.py     counting (+ type / grade) metrics on the test split
│   ├── eval_listings.py      listing-text extraction accuracy
│   ├── eval_pricing.py       end-to-end price vs expert price
│   ├── run_all.py            runs all three -> eval/results/report.md
│   ├── stack_block.py        scoring of the stack + block model (server counting function)
│   ├── metrics.py            pure metric functions
│   ├── common.py             shared I/O helpers
│   └── data/                 listings.example.jsonl, lots.example.jsonl (+ real files)
└── tests/                    pytest, fully offline
```

## Classes

**Default: two classes `stack` and `block` - the model finds the blocks on one edge of each
stack.** Used pallets are stacked in nested pairs, so one box per pallet does not work (the boxes
of a pair coincide). The trader counts the blocks on one vertical edge of a stack: every pallet has
exactly one block there, and from the short face or a corner the two blocks of a pair stand side by
side. The backend reports `meta.model_mode == "stack_block"`, counts every stack layer by layer
(from its blocks, or an estimate for far stacks, see `docs/API.md`) and prices the lot at the flat
`unsorted_price`.

| id | name | what |
|---|---|---|
| 0 | `stack` | one box per front-row stack, from the ground to the top pallet |
| 1 | `block` | one small box per VISIBLE block on ONE chosen vertical edge of the stack |

In Roboflow the classes may also be called `stacks`/`blocks`, `стопка`/`кубик` (`кубики`, `штабель`,
`шашка`, `блок` ...), in any order: `prepare_dataset.py` maps them by name, and the backend maps
the trained model's classes by name too.

Other modes (still supported end to end):

* **one class `pallet`** (`--classes single`): one box per pallet, count = boxes. Any export that is not
  stack + block becomes this with the default `--classes auto`. A one-class model of edge blocks
  (`block`, `кубик`) also works this way.
* **6 classes type x grade** (`--classes six`), fixed order shared with `backend/app/detector.py`, never
  reorder: `0 euro_grade_1, 1 euro_grade_2, 2 euro_needs_repair, 3 standard_grade_1, 4 standard_grade_2,
  5 standard_needs_repair`. Create them in Roboflow with exactly these names; a different order in the
  export is remapped by name.

The backend accepts weights with the 6 class names (classified), exactly the two stack + block classes
(stack_block), or exactly one class (count-only; `pallet`, `паллета`, `item`, `block`, `кубик` ... load
silently, any other single name with a warning in the log). Other multi-class weights (stock COCO
`yolo11n.pt`, `stack` + `pallet`, ...) are rejected and the backend falls back to the mock detector.

## Setup

```bash
# full (training + YOLO eval): pulls torch
python -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements.txt -e 'backend[ml]'
# light (dataset prep, tests, eval from a predictions file)
python -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements-eval.txt
```

On Linux, torch from PyPI is the CUDA build: the full venv is about **6 GB** (3 GB of it NVIDIA
libraries) even on a machine without a GPU. For a CPU-only laptop install the small CPU wheel first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then the line above.
Installing the backend (`-e 'backend[ml]'`) into the same venv is what lets `eval_detection.py --source yolo`
and `run_all.py` call the real detector.

All commands below are run from the repository root.

## Dataset

### Layout after preparation

```
ml/datasets/pallets/          (git-ignored)
├── data.yaml                 copy with an absolute path (handy in Colab)
├── splits.json               which stack/photo went to which split, counts per class
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/     held-out test set - never used for training or tuning
```

Labels are standard YOLO detection files: one `.txt` per photo with the same stem,
one line per pallet: `class x_center y_center width height`, all normalized to `[0, 1]`.
A photo with no pallets has an empty `.txt`.

### Photo naming = stack grouping

Several photos are usually taken of the same pallet stack. They must all land in the
same split, otherwise the test score is inflated. Name photos
`<stack id>_<photo number>.<ext>`, e.g. `stack012_01.jpg`, `stack012_02.jpg`,
`2025-03-14-yardA_1.jpg`. The default grouping regex `^(?P<group>.+?)[_\-]\d+$` takes
everything before the last `_N`/`-N`. Roboflow's renaming (`stack012_01_jpg.rf.ab12cd.jpg`)
is undone automatically. Alternatives:

* `--group-regex '<regex>'` - named group `group` (or the first group) is the stack id;
* `--group-csv groups.csv` - CSV with header `filename,group`.

Photos that match no rule become their own group and are listed in a warning.

### Labelling guideline - stacks and edge blocks (default)

**What we count:** the pallets of the FRONT ROW of stacks - the stacks nearest to the camera whose
faces you can see. Stacks standing behind them are not labelled at all (no `stack`, no `block`).

**How pallets stand.** Used pallets are stacked in **nested pairs**: the lower pallet of a pair lies
upside down, the upper one face up and shifted, so one "layer" you see on a stack is **2 pallets**. A
stack often starts and/or ends with a single pallet: a yard stack of 20 is **1 + 9 pairs + 1** (11
layers), a truck stack of 25 is **12 pairs + 1** (13 layers). Every pallet has exactly **one block on
each corner edge** of the stack. What you see of that edge depends on the side you look at:

* **short (800 mm) face, or a corner:** the two blocks of a pair stand **side by side** at the same
  height, about one block width apart. Every block is visible: blocks on the edge = pallets;
* **long face:** only **one block per pair** is visible on the edge (its partner is hidden behind it).
  The app then counts 2 x layers - 1, which can be one off; `counts.csv` holds the true number.

Two boxes:

1. **`stack`** - one box around each front-row stack, from the ground to the top of the top pallet,
   covering every face of that stack you can see. Every front-row stack gets one, also far, small and
   half stacks.
2. **`block`** - one small, **tight box around the block only** (not the board above or below it), for
   every **visible** block on **ONE vertical edge** of the stack:
   * pick one edge, preferably the corner nearest to the camera, and label it **fully, top to bottom**,
     including the single pallets at the top and the bottom;
   * **short face / corner:** label **both** blocks of every pair, side by side - two boxes per layer,
     one per pallet. If they touch, they are still two boxes;
   * **long face:** label what is visible - one box per layer. Do not guess the hidden partner;
   * do NOT label the middle blocks or the blocks on the other edge;
   * a block that is broken, missing or covered (snow, a strap, a forklift): **no box** - the true
     number of pallets of that photo goes into `counts.csv` (see below);
   * **far stacks:** if you cannot click every block of a stack confidently (they are only a few pixels),
     give the stack its `stack` box and **no blocks at all** - never half of them. The app then estimates
     that stack from the stacks next to it that do have blocks.
3. A stack that is cut by the photo edge: label it only if its blocks edge is fully in the photo,
   otherwise skip the photo or crop.
4. Every photo is checked by a second person before export: per stack, the labelled edge read layer by
   layer (2 per pair layer + the singles; from the long face 2 x layers - 1) must give the number of
   pallets. `prepare_dataset.py` does this check against `counts.csv`.

**Shooting protocol**

* Stand so that the front row fills the frame, with the ground and the top of every stack visible; one
  edge of every stack should show its blocks. A corner or the short face counts exactly; the long face
  only to +-1. Prefer a free background (wall, open space) over another
  row of stacks behind.
* Take **3 photos per stack / row** from slightly different positions, named `stack012_01.jpg`,
  `stack012_02.jpg`, `stack012_03.jpg` (all photos of one stack go to the same split, see above).
* The dataset must contain **both orientations** (short face / corner with the blocks of a pair side by
  side, long face with one block per pair), **rows** of 2-4 stacks with far stacks, and **some photos
  inside a truck** (truck stacks are 25 high, yard stacks 20).
* Write the true number of pallets of each photo into `counts.csv` (next section).

#### Trader counts - `counts.csv`

A CSV file with a header and two columns, put into the export folder (or the zip) next to
`data.yaml`:

```csv
photo,count
stack012_01.jpg,80
stack012_02.jpg,80
stack013_01.jpg,45
```

`count` is the number of FRONT-ROW pallets in the photo (all stacks together: four full yard stacks =
80). `photo` is the file name as photographed (Roboflow's renaming `stack012_01_jpg.rf.<hash>.jpg`
is matched automatically). `prepare_dataset.py` copies it to `ml/datasets/pallets/counts.csv` (one
file for all splits, columns `photo,count,split`) and compares it with the labels: the labelled edges,
read with the app's own counting (`count_photo` in `backend/app/stacks.py`, every labelled block taken
as exact), must add up to the count. The number of `block` boxes is not the count (a stack of 25 seen
from the long face has 13). A photo with a stack without blocks cannot be checked that way (it is listed
as "cannot be checked"); the evaluation still scores the model against the count. **`counts.csv` is the
ground truth for counts.** `eval_detection.py --counts` and `run_all.py` use it as a second ground truth, also for photos
that are not labelled yet.

#### ML details (for the person who trains)

* Label format: standard YOLO detection files, `0` = stack, `1` = block after `prepare_dataset.py`
  (whatever the ids in the export were).
* Counting rule in the app (`backend/app/stacks.py`): a block belongs to the stack box that contains its
  centre (smallest box if several; a block just above/below a box joins it); of a stack's blocks only the
  biggest vertical column (one edge; the two blocks of a pair stay in one column) is counted - a trained
  model also finds blocks of the other edge and middle blocks, which look the same. The edge's blocks
  are grouped into layers by height; the number of layers comes from the edge's height / the typical
  layer step, so a missed block does not lose a layer. If >= 30 % of the layers show two blocks side by
  side, count = 2 per inner layer + the blocks on the top and bottom layers (`blocks`); otherwise
  count = 2 x layers - 1 (`pairs`, long face, +-1). This needs >= 2 blocks with median size >= 0.6 % of
  the photo's longer side spanning >= 60 % of the stack's height; other stacks are estimated from a
  block-counted stack of the same photo (`height`), or assumed full (`settings.full_stack_size`,
  default 20, `default`). Blocks in no stack are counted only when they form a column of >= 4 (a
  missed stack), with a note; stray ones are ignored.
* Blocks are small: the model trains and predicts at 1280 px by default (see Training).
* One box per pallet (the earlier one-class guideline) is still possible with `--classes single`; pallets
  of a nested pair then get nearly the same box and are partly removed by NMS, which is why the default
  changed.

### Labelling guideline - later phase: type and grade (6 classes, `--classes six`)

Kept for the classification phase. One box per pallet (as in the one-class mode); each box also gets its class:

3a. **Partially hidden pallets:** label a pallet if you can see at least about a third of
   its side and could tell its type. If the grade cannot be judged because of the
   occlusion, label the grade the expert considers most likely and add the photo to the
   "uncertain" list in the team sheet.

Type:

* **euro** - EUR/EPAL 1200x800 mm, 3 runners, branded blocks (EPAL/EUR stamp). _Expert: add visual cues from the side view._
* **standard** - any other wooden pallet (1200x1000 etc.). _Expert: add cues._

Grade (_to be filled in by the expert, with 2-3 reference photos each_):

* **grade_1** - _e.g. light wood, all boards intact, no repairs visible ... (TODO)_
* **grade_2** - _e.g. darker/used wood, small chips, earlier repairs acceptable ... (TODO)_
* **needs_repair** - _e.g. broken or missing board, cracked block, protruding nails ... (TODO)_

Borderline rule: _TODO (e.g. "when in doubt between grade_1 and grade_2 choose grade_2")._

### Prepare the splits

```bash
python ml/prepare_dataset.py --src ~/Downloads/pallets.v1i.yolov11.zip --out ml/datasets/pallets
python ml/prepare_dataset.py --src ~/Downloads/pallets-roboflow --out ml/datasets/pallets   # unzipped
python ml/prepare_dataset.py --src export.zip --classes six --overwrite                      # 6-class dataset
# options: --classes auto|stack_block|single|six (default auto) --val 0.15 --test 0.15 --seed 42 --group-csv groups.csv
#          --overwrite --skip-invalid (drop photos with broken labels) --allow-unlabeled --link
```

The script accepts the Roboflow export **zip itself**, the unzipped export (`train/valid/test`
folders - they are merged and re-split; a single top-level folder inside the zip is fine), or a
flat folder (`images/` + `labels/`, or images and `.txt` side by side).

**Roboflow export settings** (Versions -> Create new version):

* Preprocessing: keep **Auto-Orient**, **delete the default "Resize: Stretch to 640x640"**. Stretched
  training photos do not look like the real photos the app receives. (Ultralytics resizes by itself.)
* Augmentations: **none**. `train.py` augments on the fly; Roboflow's augmented copies would be
  re-split by stack together with the original and end up in val/test too.
* Export: format **YOLOv11** (YOLOv8 is identical), "Download zip". Roboflow renames files to
  `stack012_03_jpg.rf.<hash>.jpg`; the stack grouping undoes that, the output keeps those names.
It validates every label (5 values per line, normalized coordinates, non-empty boxes;
polygons are rejected) and stops on errors. The split is deterministic for a given `--seed`.

* **Default (`--classes auto`):** prints the chosen mode and why. An export with exactly the two classes
  stack + block (names as in "Classes", any order) becomes a **stack_block** dataset (`names: [stack,
  block]`, ids remapped by name); the 6 type x grade classes are collapsed to `single` unless
  `--classes six` is given; anything else becomes `single`.
* **`--classes stack_block`:** prints a table per split: stacks per photo, blocks per stack
  (min/median/max), stacks without blocks (count and share), blocks whose centre is in no stack box,
  block box size in pixels (shorter side, min/median/max). Warns for every photo with a block outside all
  stack boxes, and - with `counts.csv` - for every photo whose blocks (summed over its stacks) differ from
  the trader count; photos with a stack without blocks are listed as "cannot be checked".
* **`--classes single`:** every box becomes class 0 `pallet`, whatever the export's
  classes are (one class of any name such as `Pallets`, the 6 classes, or anything else; class
  ids are checked against the export's `data.yaml` when it has one). It prints the mapping
  (`source class -> 0 pallet`, boxes per source class) and a **pallets-per-photo** table per
  split: min / median / max / mean boxes per photo and how many photos have <=10, 11-20 and
  >20 pallets - what matters for counting. `data.yaml` gets `names: {0: pallet}`.
* **`--classes six`:** class ids must be 0-5 (remapped by name from the export's `data.yaml`),
  prints a per-split class balance table and warns about classes below 10 % of the boxes.

A photo without a label file but with a trader count is never used as a background photo
(even with `--allow-unlabeled`); it is skipped with a note on how to evaluate it.

## Training

### Locally

```bash
python ml/train.py --dry-run                      # check paths and dataset counts only
python ml/train.py                                # yolo11n.pt, 100 epochs, batch 16; imgsz 1280 (stack_block) / 640
python ml/train.py --device cpu --batch 8 --epochs 60
python ml/train.py --model yolo11s.pt --imgsz 960 --device 0
```

Options: `--model --epochs --imgsz --batch --device --seed --patience --workers
--project --name --out --no-copy --data`.

**Image size.** Edge blocks are small, so a stack_block dataset trains at **`--imgsz 1280`** by default
(other datasets at 640). On a Colab T4 (16 GB): yolo11n at 1280 with `--batch 8` (16 may run out of GPU
memory; `--batch -1` lets Ultralytics choose), yolo11s at 1280 with `--batch 4`. On `CUDA out of memory`
halve `--batch`; if 4 still fails, use `--imgsz 960` and expect more missed blocks on far stacks. The
size is written into the sidecar (`imgsz`) and the backend predicts at that size (`PALLET_IMGSZ`
overrides it).

The class names come from the prepared dataset's own `data.yaml` (so a `--classes six`
dataset trains the 6-class model without editing `ml/data.yaml`); labels with class ids the
dataset does not have stop the run. The run is saved under `ml/runs/<name>/` (git-ignored).
At the end the best checkpoint is copied to `backend/models/pallet.pt` and a sidecar
`backend/models/pallet.json` records date, `class_mode` (`stack_block`/`single`/`six`), `model_mode`
(`stack_block`/`count_only`/`classified`), class names, `imgsz`, dataset counts per split/class, all
arguments and the final validation metrics (precision, recall, mAP50, mAP50-95). Ultralytics is imported
lazily, so `--dry-run` works without it. Restart the backend after replacing `pallet.pt`
(weights are loaded once); `GET /api/health` must then say `"detector": "yolo"` and
`"model_mode": "stack_block"` for the default model.

Pretrained weights (`--model yolo11n.pt`, `yolo11s.pt`, ...) are downloaded once from the
Ultralytics GitHub releases into `~/.config/Ultralytics/pretrained/` - not into the current
folder - and reused. Without internet, download the file by hand and pass its path
(`--model ~/Downloads/yolo11n.pt`); `--model yolo11n.yaml` trains from scratch (works, but
much worse on a few hundred photos).

**How long it takes.** Measured on a smoke-test dataset (56 train / 14 val photos, ~10 pallets
each, yolo11n, imgsz 640, batch 8): about **15 s per epoch on a 4-core CPU** (60 epochs = 14.5 min).
Time grows linearly with the number of photos, so a few hundred real photos on a laptop CPU
take hours for 100 epochs - use Colab. Inference on CPU is ~60-100 ms per photo.
Early stopping (`--patience 30`) ends the run when val mAP stops improving.

### Google Colab

Open `ml/colab_train.ipynb` in Colab (File -> Open notebook -> GitHub, or upload it; default flow:
stack + block at 1280 px, `--batch 8`),
select `Runtime -> Change runtime type -> T4 GPU`, fill in **one** dataset option in cell 2 and
`Runtime -> Run all`. The notebook clones the `main` branch, installs `ml/requirements.txt`,
gets the Roboflow zip (Roboflow download link, Google Drive path, or browser upload), runs
`prepare_dataset.py --src <zip>`, `train.py --device 0`, `eval_detection.py --source yolo`, and
downloads **one** `pallet_model.zip` with `pallet.pt`, `pallet.json` and the test metrics.
Unzip `pallet.pt` and `pallet.json` into `backend/models/` (never commit them: `*.pt` is git-ignored).

## Evaluation

All results go to `ml/eval/results/` (git-ignored): one `.json` with every number and a
`.md` table per evaluation. The scripts import the backend directly from `backend/app`
(`app.detector.detect`, `app.llm.extract_listing`, `app.pricing.price_lot`), so the
backend's dependencies (pydantic, pillow, pyyaml; ultralytics for real YOLO inference)
must be installed in the same environment. Without usable weights the backend falls back
to its mock detector; `--source yolo` (and the vision row of the pricing eval) therefore
**refuses to run when the detector is mock** and says why. `--allow-mock` overrides this for
debugging only - mock numbers are meaningless. The detector uses the same confidence threshold
as the app (`PALLET_CONF`, default 0.35; `PALLET_BLOCK_CONF`, default 0.25, for a stack + block model) and the same weights path (`PALLET_MODEL_PATH`).

### 1. Detection, counting and grading - `eval/eval_detection.py`

```bash
python ml/eval/eval_detection.py --source yolo
python ml/eval/eval_detection.py --source yolo --counts ml/datasets/pallets/counts.csv
python ml/eval/eval_detection.py --source predictions llm_baseline.json --name llm_baseline
python ml/eval/eval_detection.py --source predictions llm_baseline.json --count-only
# options: --test-dir ml/datasets/pallets/test --iou 0.5 --min-conf 0.0 --strict --out-dir
#          --count-only --counts FILE.csv
```

Runs on the held-out **test** split only.

**Stack + block (default).** Chosen when the test split's dataset is stack_block, the backend model is
stack_block, or the predictions have stacks. Pallets per photo are counted with the server's own function
(`backend/app/stacks.py`) from the predicted stacks and blocks - exactly what the app would show - and
compared with:

* the labels, counted with the same function (each labelled edge read as layers; labelled blocks are
  exact, so the size / number / coverage thresholds are off). A photo with a labelled stack **without**
  blocks cannot be counted from its labels; it is listed as "not countable from labels" and scored only
  against `counts.csv`;
* the trader counts (`--counts`), the ground truth for counts (a long-face stack's labels can be one off).

Reported for both: MAE, exact rate, within +-1, within +-10 %, bias; broken down by how the app counted
the photo (`all blocks` / `some from the long side` / `some by height` / `some assumed full`), by pallets per photo (<=10, 11-20, >20)
and by photo resolution (longer side <1600, 1600-3000, >3000 px). Also per stack: predicted stacks are
matched to labelled stacks with blocks (IoU >= 0.5) and the count error is given per method (`blocks`,
`pairs`, `height`, `default`). Box precision/recall are computed separately for `stack` and for `block`.

**Count-only vs classified.** The script scores **count-only** when the test split's dataset
has one class (`ml/datasets/pallets/data.yaml`), when the backend model is count-only
(`--source yolo`), or when any prediction has type/grade `unknown`; `--count-only` forces it
(with either source), e.g. to score a 6-class model or a vision-LLM predictions file on
counting only against one-class labels, or a count-only model against 6-class labels. In
count-only mode classes are ignored: counting and class-agnostic box metrics are reported,
type/grade accuracy and the confusion matrix are shown as `n/a (count-only)` in the JSON and
the Markdown. Otherwise (6-class labels and 6-class predictions) everything below is reported.
The mode and the reason are printed at the top of the report.

Reported metrics:

* **Counting (per photo):** MAE of the pallet count, exact-count rate, share within +-1,
  bias = mean(predicted - true) (negative = undercounting), MAPE. Also **by stack size**:
  the same numbers for photos with <=10, 11-20 and >20 labelled pallets (both modes).
* **Boxes:** predictions are matched one-to-one to ground truth, class-agnostic, greedily
  by IoU (highest first) with IoU >= 0.5. Unmatched ground truth = **missed**, unmatched
  predictions = **extra**; recall, precision, per-class missed/extra.
* **Classification over matched pairs:** type accuracy (euro/standard), grade accuracy
  (grade_1/grade_2/needs_repair), joint 6-class accuracy, per-class recall, and a 6x6
  confusion matrix (rows = ground truth, columns = prediction).

Ground-truth boxes are converted to pixels using the EXIF-corrected photo size, the same
coordinate system the backend returns.

**vs trader counts (`--counts counts.csv`).** With the trader's `counts.csv` (columns
`photo,count`, see the labelling section) the counting metrics - MAE, exact rate, within +-1,
bias and the stack-size breakdown - are also computed against those numbers, in a separate
section "Counting vs trader counts". Photos missing from the file are listed and skipped for
that section. A test photo that has a count but **no label file** is scored only there (count-only
ground truth: photos can be evaluated before they are labelled - copy them into
`test/images/` without a `.txt`); box metrics still need labels. With `--counts`, a test photo
with neither labels nor a count is not scored at all (warning); without `--counts` a missing
label file still means "no pallets". `run_all.py` uses `ml/datasets/pallets/counts.csv`
automatically when it exists.

#### Predictions JSON format (`--source predictions`)

For a stack + block model each photo is an object with the stack boxes and the block detections (the
`photos[i]` object of `/api/analyze` can be pasted as is; stack `count`/`method` are ignored and recounted
with the server function; an entry with `"box": null` is ignored):

```json
{"images": {
  "stack012_01.jpg": {
    "stacks": [{"box": {"x1": 40, "y1": 60, "x2": 420, "y2": 900}, "confidence": 0.93}],
    "detections": [{"box": {"x1": 44, "y1": 860, "x2": 80, "y2": 898}, "type": "unknown", "grade": "unknown",
                    "confidence": 0.8}]
  }
}}
```

For the other modes (a list of detections per photo):

Use this to score any other detector - in particular the zero-shot vision-LLM baseline -
with exactly the same code:

```json
{
  "model": "free-text description, optional",
  "images": {
    "stack012_01.jpg": [
      {"id": 0, "box": {"x1": 102.0, "y1": 388.5, "x2": 911.0, "y2": 470.0},
       "type": "euro", "grade": "grade_1", "confidence": 0.91},
      {"id": 1, "box": {"x1": 98.0, "y1": 470.0, "x2": 905.5, "y2": 552.0},
       "type": "standard", "grade": "needs_repair", "confidence": 0.62}
    ],
    "stack031_02.jpg": []
  }
}
```

* Keys of `images` are test photo file names as they appear in
  `ml/datasets/pallets/test/images/` (a key without extension is matched by stem).
* Each value is the list of detections for that photo, in the backend `Detection`
  schema: `box` in **absolute pixels of the EXIF-oriented original image**
  (`x1,y1` top-left, `x2,y2` bottom-right), `type` in `euro|standard`, `grade` in
  `grade_1|grade_2|needs_repair`, or both `unknown` for a count-only detector (the file is
  then scored count-only). `id` is optional/ignored; `confidence` is optional
  (default 1.0) and only used by `--min-conf`.
* An empty list means "no pallets". A test photo missing from the file is scored as zero
  detections and reported as a warning (`--strict` makes it an error).
* A bare mapping `{"<file name>": [ ... ]}` without the `images` wrapper is also accepted.
* A model that only counts and cannot localise pallets cannot be scored on box/grade
  metrics; give it approximate boxes (e.g. split the stack height evenly) and read only
  the counting metrics.

### 2. Listing extraction - `eval/eval_listings.py`

```bash
python ml/eval/eval_listings.py --data ml/eval/data/listings.jsonl
```

`listings.jsonl`, one lot per line (UTF-8):

```json
{"id": "lot01", "text": "<full OLX listing text>", "expected": {"claimed_quantity": 120, "city": "Алматы", "seller_price": 360000}}
```

`seller_price` is the whole-lot price in KZT; use `null` for fields the text does not
state. Per-field accuracy: quantity exact; city compared case-, whitespace- and
punctuation-insensitively after Cyrillic->Latin transliteration with a few aliases
(`Алматы == Almaty == Alma-Ata`, `Астана == Nur-Sultan`, ...); price within 1 %. Also
the all-fields-correct rate and a table of wrong lots. `null == null` is correct; an
extraction exception makes all fields of that lot wrong.

`listings.example.jsonl` holds 5 **synthetic** lots (invented texts) to show the format.
The 30 real lots go into `listings.jsonl` (remove names/phone numbers first); the
scripts use it automatically when it exists.

### 3. Pricing - `eval/eval_pricing.py`

```bash
python ml/eval/eval_pricing.py --data ml/eval/data/lots.jsonl
python ml/eval/eval_pricing.py --data ml/eval/data/lots.jsonl --no-vision   # labels only
```

`lots.jsonl`, one lot per line; relative paths are resolved against the JSONL file's
folder, then the repository root:

```json
{"id": "lot01", "photo": "lots/lot01.jpg", "labels": "lots/lot01.txt", "text": "<listing text>", "expert_price": 450000}
```

* `photo` - side-view photo of the lot (needed for the vision pipeline), may be `null`;
* `labels` - YOLO ground-truth labels of that photo (optional);
* `expert_price` - the expert's fair purchase price for the whole lot, KZT.

A lot photographed in several pictures (sellers often post 3-5 photos of one lot) uses
lists; label files are matched to photos by position:

```json
{"id": "lot02", "photos": ["lots/lot02_1.jpg", "lots/lot02_2.jpg"], "labels": ["lots/lot02_1.txt", "lots/lot02_2.txt"], "text": "...", "expert_price": 900000}
```

Detections are summed over the photos, as in the app (`photo`, if also given, counts as
the first photo). Photos that are copies of an earlier photo of the lot (same picture,
re-encoded or resized; checked with the backend's `app/dedup.py`) are skipped in both
rows by `eval_pricing.py`, again as in the app (`run_all.py` does not pass the checker yet,
so it sums every listed photo). Photos of the same pallets from another angle are NOT detected
as duplicates: list only photos that show different pallets, otherwise they are counted
twice. The per-lot table shows the number of photos and skipped duplicates.

For each lot: `extract_listing(text)` -> `detect(photo)` for every photo ->
`price_lot(<all detections>, listing)`, and separately
`price_lot(<detections built from labels>, listing)`. With a stack + block model (`--stack-block`, or
automatically) both rows count with the server's stack function (labelled edges read as layers;
labelled stacks without blocks are estimated exactly as the app would) and price at the flat unsorted price. In count-only mode (`--count-only`, or
automatically when the backend model is count-only; `run_all.py` also when the dataset has one
class) every label box is a pallet of unknown type/grade, priced at the flat `unsorted_price`
like the app prices a count-only model. Reported for both:
share of lots within +-10 % of the expert price, median and mean absolute % error, mean
signed % error. The gap between the two rows is caused by the detector; the error left
in the ground-truth row comes from listing extraction and the price table.

`lots.example.jsonl` holds 4 synthetic rows with labels in `eval/data/examples/` (`lot_example04`
is a two-stack lot with one label file per photo).

### 4. Everything - `eval/run_all.py`

```bash
python ml/eval/run_all.py
python ml/eval/run_all.py --det-source predictions llm_baseline.json --also-yolo
# options: --test-dir --listings --lots --no-vision --out-dir --count-only --counts
```

Writes `ml/eval/results/report.md` (paste into the project README) and `summary.json`.
A stage that cannot run (no test split, backend not importable) is marked as skipped
instead of failing the report. Sections computed on the example files are labelled
"SYNTHETIC example data".

## Tests

```bash
ml/.venv/bin/python -m pytest ml/tests
```

Offline, no ultralytics/torch and no backend needed: metric functions (IoU, matching,
MAE, accuracies, confusion matrix, price tolerance), label validation, grouped split
without leakage, zip input, pretrained-weights handling, and the three eval scripts with
fake backend functions, the stack + block path (`test_stack_block.py`: class names, auto mode,
per-stack statistics, counts.csv checks, sidecar `imgsz`, stack_block scoring and pricing), and the
count-only path (`test_count_only.py`: one-class prep,
`counts.csv`, count-only metrics, eval/pricing/run_all in count-only mode). When ultralytics is
installed, `test_pipeline.py` additionally trains 1 epoch on a tiny synthetic dataset in each class
mode (including stack + block) (from `yolo11n.yaml`, no download, ~10 s each on CPU) and runs the result through
`backend/app/detector.py`; without ultralytics those tests are skipped.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: ... is not empty (use --overwrite ...)` | `ml/datasets/pallets` already exists; add `--overwrite`. |
| `export classes [...] do not match the PalletScan classes` | Only with `--classes six`: a class is misspelled in Roboflow. Rename it there and export a new version (the default one-class mode accepts any names). |
| `N photo(s) where the number of labelled boxes differs from the trader count` | A missed/doubled box, a back-row pallet labelled, or a typo in `counts.csv`. Check those photos in Roboflow. |
| `N photo(s) where the count read from the labelled edges ... differs from the trader count` (stack + block) | An edge not labelled top to bottom (single pallets at the top/bottom missed), one block of a pair missing on the short face, the other edge labelled too, or a long-face stack (read as 2 x layers - 1, can be one off). |
| Backend log `Single-class weights with class name 'X'` | One-class weights whose class is not called `pallet` (or similar). They are used as a count-only model; just check they are the team's weights. |
| `N photo(s) did not match the grouping rule` | Photos not named `<stack>_<n>.jpg`. Rename before uploading to Roboflow or pass `--group-csv`. |
| Pallets look squashed or stretched in `ml/runs/<name>/train_batch*.jpg` | Roboflow "Resize: Stretch" was left on. Create a version without it and export again. |
| `could not download pretrained weights` | No access to github.com. Download `yolo11n.pt` manually and pass `--model <path>`. |
| `eval_detection.py --source yolo`: `the backend detector is MOCK` | `backend/models/pallet.pt` missing, ultralytics not installed in this venv, or the file is broken; the log line before it says which. |
| Backend `/api/health` says `"detector": "mock"` although `pallet.pt` exists | See the backend log (`Cannot use YOLO weights ...`): truncated download, stock COCO weights (`yolo11n.pt`) instead of the trained `best.pt`, or ultralytics not installed (`pip install -e 'backend[ml]'`). Fix and restart. |
| Count too low on photos with many thin pallets / small blocks | Train and predict at a larger size: `--imgsz 1280` (the backend predicts at the size in `pallet.json`; `PALLET_IMGSZ` overrides). |
| `block(s) whose centre is in no stack box` | A stack box is missing or too small, or a block of a back-row stack was labelled. |
| Stack counted as `default` (20) although it has visible blocks | Its blocks were not found or are smaller than 0.6 % of the photo's longer side: train at 1280, step closer, or correct the count in the app. |
| Colab: `clone failed` | Repository is private: use `https://<token>@github.com/...` in `REPO_URL`, or make it public. |


### Offline zero-shot errors by photo group

Run from the repository root with the evaluation dependencies installed. Use the saved
JSON from `zero_shot.py`. The report never calls a provider or reads photos.

```bash
python ml/baseline/group_report.py --predictions ml/eval/results/llm_baseline.json --labels ml/datasets/pallets/groups.csv
```

For real photos, extend a **copy** of the trader counts with three annotations.
The header is `photo,count,stacks,orientation,scene`. Match exact image filenames.
Use front-row pallet totals and front-row stack counts. Mark the short face or corner
as `face`, long side as `side`, both views in one photo as `mixed`. Use `yard` or `truck`.
For renders, replace `--labels ...` with `--meta path/to/dataset/meta`. Only kept stacks
contribute. Single, corner, row and yard renders are outdoor scenes grouped under yard.

`ml/eval/results/baseline_groups.md` and `baseline_groups.csv` contain the overall
and grouped photo counts, MAE, signed bias (prediction minus truth), exact and
within-one percentages. Each photo contributes once per dimension. The baseline
predicts individual pallet boxes, so a mixed photo has only one total error.
Missing or failed responses are excluded and reported in the Markdown coverage
summary. A successful empty detection list counts as zero. Empty groups have blank
CSV metrics. No matches means no new report.
