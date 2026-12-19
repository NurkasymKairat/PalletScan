# PalletScan - ML training and evaluation

This folder holds everything needed to turn the team's labelled pallet photos into
the detector used by the backend (`backend/models/pallet.pt`) and to measure how
well the whole system works.

```
ml/
├── data.yaml                 Ultralytics dataset config (1 class `pallet` by default, paths)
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
│   ├── metrics.py            pure metric functions
│   ├── common.py             shared I/O helpers
│   └── data/                 listings.example.jsonl, lots.example.jsonl (+ real files)
└── tests/                    pytest, fully offline
```

## Classes

**Default: one class `pallet` - the first model only counts pallets.** Real photos showed
that type and grade are hard to see from typical angles; classification comes later
(possibly as a separate crop classifier). A count-only model makes the backend report
every detection as `type: "unknown", grade: "unknown"` (`meta.model_mode == "count_only"`)
and price the lot at the flat `unsorted_price` from `backend/data/prices.yaml`.

| id | name |
|---|---|
| 0 | `pallet` |

The 6-class path (type x grade) still works end to end: `prepare_dataset.py --classes six`.
Its class order is fixed and shared with `backend/app/detector.py`. Never reorder it.

| id | name | type | grade |
|---|---|---|---|
| 0 | `euro_grade_1` | euro | grade_1 |
| 1 | `euro_grade_2` | euro | grade_2 |
| 2 | `euro_needs_repair` | euro | needs_repair |
| 3 | `standard_grade_1` | standard | grade_1 |
| 4 | `standard_grade_2` | standard | grade_2 |
| 5 | `standard_needs_repair` | standard | needs_repair |

For the 6-class mode create the classes in Roboflow with exactly these names. Roboflow sorts
class names alphabetically, which happens to give the same order; if an export ever has a
different order, `prepare_dataset.py --classes six` detects it from the export's `data.yaml`
and remaps the ids. In the default mode the class names do not matter: every box becomes
class 0 `pallet`.

The backend accepts weights with the 6 class names (classified) or with exactly one class
(count-only). One class named e.g. `pallet`, `pallets`, `Pallet`, `паллета`, `поддоны` or
`item` (Ultralytics' name with `single_cls=True`) loads silently; any other single name loads
with a warning in the log that names the class. Multi-class foreign weights (stock COCO
`yolo11n.pt`, ...) are rejected and the backend falls back to the mock detector.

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

### Labelling guideline - phase 1: count pallets (one class `pallet`)

What the model counts: **the pallets of the FRONT ROW of stacks** - the stacks nearest to
the camera whose faces are visible. Stacks standing behind them (depth) are **not labelled
and not counted** for now. A front-row stack that is only half-height counts with its real
number of pallets. Example: a photo with two full front stacks (20 pallets each) and one half
stack (about 10) is labelled with about 50 boxes; the stacks visible behind them get 0 boxes.

1. **One box per pallet**, class `pallet`. The box covers the whole visible pallet, from its
   top deck to its bottom boards; in a corner view include both visible faces in one box.
   Never one box for a whole stack.
2. Boxes are tight; do not include the neighbouring pallet above or below.
3. **Label EVERY front-row pallet.** An unlabelled front-row pallet teaches the model that
   pallets are background, and the count of every photo goes down. If you cannot tell
   where one pallet ends and the next begins in part of the photo, crop that part out or
   skip the photo rather than label it half.
4. **Back rows.** Unlabelled back-row pallets are treated as background by YOLO too: they look
   exactly like the pallets we label, so they confuse the model somewhat. Therefore:
   * prefer framing where no back row is visible - shoot against a wall or open space, or
     step closer so that only the front row fills the frame;
   * when a back row is unavoidable, leave it unlabelled **consistently in every photo**
     (never sometimes label it);
   * if front-row and back-row pallets cannot be told apart in part of the photo, crop that
     part out or skip the photo;
   * photos of long rows of stacks receding into the distance stay out of the first dataset.
5. Pallets in the background that are not part of the lot are not labelled.
6. **Shooting:** one stack (or one front row) per photo is preferred, with the whole stack in
   the frame (top pallet and floor visible). Take **3 shots per stack** from slightly different
   positions and name them `stack012_01.jpg`, `stack012_02.jpg`, `stack012_03.jpg` (see the
   naming section above: all photos of a stack go to the same split).
7. Optional: write down the **true number of front-row pallets** you counted on site in
   `counts.csv` (see below). It catches labelling mistakes and lets photos be evaluated before
   they are labelled.
8. Every photo must be checked by a second person before export.

#### Trader counts - `counts.csv`

A CSV file with a header and two columns, put into the export folder (or the zip) next to
`data.yaml`:

```csv
photo,count
stack012_01.jpg,50
stack012_02.jpg,50
stack013_01.jpg,18
```

`photo` is the file name as photographed (Roboflow's renaming `stack012_01_jpg.rf.<hash>.jpg`
is matched automatically); `count` is the number of front-row pallets the trader knows is in the
photo. `prepare_dataset.py` copies it to `ml/datasets/pallets/counts.csv` (one file for all splits,
columns `photo,count,split`, `photo` = output file name) and warns for every photo whose number
of labelled boxes differs from the trader count - usually a missed or doubled box.
`eval_detection.py --counts` and `run_all.py` score the model against these counts too.

### Labelling guideline - later phase: type and grade (6 classes, `--classes six`)

Kept for the classification phase. Same box rules as above; each box also gets its class:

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
# options: --classes single|six (default single) --val 0.15 --test 0.15 --seed 42 --group-csv groups.csv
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

* **Default (`--classes single`):** every box becomes class 0 `pallet`, whatever the export's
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
python ml/train.py                                # yolo11n.pt, 100 epochs, imgsz 640, batch 16
python ml/train.py --device cpu --batch 8 --epochs 60
python ml/train.py --model yolo11s.pt --imgsz 960 --device 0
```

Options: `--model --epochs --imgsz --batch --device --seed --patience --workers
--project --name --out --no-copy --data`.

The class names come from the prepared dataset's own `data.yaml` (so a `--classes six`
dataset trains the 6-class model without editing `ml/data.yaml`); labels with class ids the
dataset does not have stop the run. The run is saved under `ml/runs/<name>/` (git-ignored).
At the end the best checkpoint is copied to `backend/models/pallet.pt` and a sidecar
`backend/models/pallet.json` records date, `class_mode` (`single`/`six`), `model_mode`
(`count_only`/`classified`), class names, dataset counts per split/class, all arguments and
the final validation metrics (precision, recall, mAP50, mAP50-95). Ultralytics is imported lazily, so
`--dry-run` works without it. Restart the backend after replacing `pallet.pt`
(weights are loaded once); `GET /api/health` must then say `"detector": "yolo"` and
`"model_mode": "count_only"` for the default one-class model.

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

Open `ml/colab_train.ipynb` in Colab (File -> Open notebook -> GitHub, or upload it),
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
as the app (`PALLET_CONF`, default 0.35) and the same weights path (`PALLET_MODEL_PATH`).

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
`price_lot(<detections built from labels>, listing)`. In count-only mode (`--count-only`, or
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
fake backend functions, and the count-only path (`test_count_only.py`: one-class prep,
`counts.csv`, count-only metrics, eval/pricing/run_all in count-only mode). When ultralytics is
installed, `test_pipeline.py` additionally trains 1 epoch on a tiny synthetic dataset in each class
mode (from `yolo11n.yaml`, no download, ~10 s each on CPU) and runs the result through
`backend/app/detector.py`; without ultralytics those tests are skipped.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: ... is not empty (use --overwrite ...)` | `ml/datasets/pallets` already exists; add `--overwrite`. |
| `export classes [...] do not match the PalletScan classes` | Only with `--classes six`: a class is misspelled in Roboflow. Rename it there and export a new version (the default one-class mode accepts any names). |
| `N photo(s) where the number of labelled boxes differs from the trader count` | A missed/doubled box, a back-row pallet labelled, or a typo in `counts.csv`. Check those photos in Roboflow. |
| Backend log `Single-class weights with class name 'X'` | One-class weights whose class is not called `pallet` (or similar). They are used as a count-only model; just check they are the team's weights. |
| `N photo(s) did not match the grouping rule` | Photos not named `<stack>_<n>.jpg`. Rename before uploading to Roboflow or pass `--group-csv`. |
| Pallets look squashed or stretched in `ml/runs/<name>/train_batch*.jpg` | Roboflow "Resize: Stretch" was left on. Create a version without it and export again. |
| `could not download pretrained weights` | No access to github.com. Download `yolo11n.pt` manually and pass `--model <path>`. |
| `eval_detection.py --source yolo`: `the backend detector is MOCK` | `backend/models/pallet.pt` missing, ultralytics not installed in this venv, or the file is broken; the log line before it says which. |
| Backend `/api/health` says `"detector": "mock"` although `pallet.pt` exists | See the backend log (`Cannot use YOLO weights ...`): truncated download, stock COCO weights (`yolo11n.pt`) instead of the trained `best.pt`, or ultralytics not installed (`pip install -e 'backend[ml]'`). Fix and restart. |
| Count too low on photos with many thin pallets | Train and predict at a larger size: `--imgsz 960` (inference automatically uses the training size). |
| Colab: `clone failed` | Repository is private: use `https://<token>@github.com/...` in `REPO_URL`, or make it public. |

