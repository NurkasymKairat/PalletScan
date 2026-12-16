# PalletScan - ML training and evaluation

This folder holds everything needed to turn the team's labelled pallet photos into
the detector used by the backend (`backend/models/pallet.pt`) and to measure how
well the whole system works.

```
ml/
├── data.yaml                 Ultralytics dataset config (6 classes, paths)
├── pallet_classes.py         fixed class list shared by all scripts
├── prepare_dataset.py        Roboflow export -> grouped train/val/test split
├── train.py                  YOLO fine-tuning, copies best.pt to backend/models/
├── colab_train.ipynb         same training on a free Colab GPU
├── requirements.txt          full toolchain (ultralytics -> torch)
├── requirements-eval.txt     light deps: prep, metrics, tests, eval from JSON
├── eval/
│   ├── eval_detection.py     counting / type / grade metrics on the test split
│   ├── eval_listings.py      listing-text extraction accuracy
│   ├── eval_pricing.py       end-to-end price vs expert price
│   ├── run_all.py            runs all three -> eval/results/report.md
│   ├── metrics.py            pure metric functions
│   ├── common.py             shared I/O helpers
│   └── data/                 listings.example.jsonl, lots.example.jsonl (+ real files)
└── tests/                    pytest, fully offline
```

## Classes

The YOLO class order is fixed and shared with `backend/app/detector.py`. Never reorder it.

| id | name | type | grade |
|---|---|---|---|
| 0 | `euro_grade_1` | euro | grade_1 |
| 1 | `euro_grade_2` | euro | grade_2 |
| 2 | `euro_needs_repair` | euro | needs_repair |
| 3 | `standard_grade_1` | standard | grade_1 |
| 4 | `standard_grade_2` | standard | grade_2 |
| 5 | `standard_needs_repair` | standard | needs_repair |

Create the classes in Roboflow with exactly these names. Roboflow sorts class names
alphabetically, which happens to give the same order; if an export ever has a different
order, `prepare_dataset.py` detects it from the export's `data.yaml` and remaps the ids.

## Setup

```bash
# full (training): pulls torch, ~2-3 GB
python -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements.txt
# light (dataset prep, tests, eval from a predictions file)
python -m venv ml/.venv && ml/.venv/bin/pip install -r ml/requirements-eval.txt
```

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

### Labelling guideline (stub - to be completed by the team's pallet expert)

General rules:

1. **One box per pallet.** In a side-view stack each pallet is a separate box covering
   its full visible side (top deck, blocks, bottom deck). Do not draw one box for the
   whole stack.
2. Boxes are tight around the visible pallet; do not include the neighbouring pallet.
3. **Partially hidden pallets:** label a pallet if you can see at least about a third of
   its side and could tell its type. If the grade cannot be judged because of the
   occlusion, label the grade the expert considers most likely and add the photo to the
   "uncertain" list in the team sheet. Pallets that are only a sliver at the edge or
   completely hidden are not labelled (the counting metric then expects them to be
   missed too - note such photos).
4. Pallets in the background that are not part of the lot are not labelled.
5. Every photo must be checked by a second person before export.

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
python ml/prepare_dataset.py --src ~/Downloads/pallets-roboflow --out ml/datasets/pallets
# options: --val 0.15 --test 0.15 --seed 42 --group-csv groups.csv --overwrite
#          --skip-invalid (drop photos with broken labels) --allow-unlabeled --link
```

The script accepts a Roboflow YOLO export (`train/valid/test` folders - they are merged
and re-split) or a flat folder (`images/` + `labels/`, or images and `.txt` side by side).
It validates every label (class id 0-5, 5 values per line, normalized coordinates,
non-empty boxes; polygons are rejected) and stops on errors, prints a per-split class
balance table and warns about classes below 10 % of the boxes. The split is deterministic
for a given `--seed`.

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

The run is saved under `ml/runs/<name>/` (git-ignored). At the end the best checkpoint
is copied to `backend/models/pallet.pt` and a sidecar `backend/models/pallet.json`
records date, dataset counts per split/class, all arguments and the final validation
metrics (precision, recall, mAP50, mAP50-95). Ultralytics is imported lazily, so
`--dry-run` works without it.

### Google Colab

Open `ml/colab_train.ipynb` in Colab (File -> Upload notebook, or open from GitHub),
select a GPU runtime and run all cells: it clones the repo, installs
`ml/requirements.txt`, takes the Roboflow zip (upload or Google Drive), runs
`prepare_dataset.py` and `train.py --device 0`, and downloads `pallet.pt` +
`pallet.json`. Put both files into `backend/models/`.

## Evaluation

All results go to `ml/eval/results/` (git-ignored): one `.json` with every number and a
`.md` table per evaluation. The scripts import the backend directly from `backend/app`
(`app.detector.detect`, `app.llm.extract_listing`, `app.pricing.price_lot`), so the
backend's dependencies (pydantic, pillow, pyyaml; ultralytics for real YOLO inference)
must be installed in the same environment. Without `backend/models/pallet.pt` the backend
falls back to its mock detector - such numbers are meaningless.

### 1. Detection, counting and grading - `eval/eval_detection.py`

```bash
python ml/eval/eval_detection.py --source yolo
python ml/eval/eval_detection.py --source predictions llm_baseline.json --name llm_baseline
# options: --test-dir ml/datasets/pallets/test --iou 0.5 --min-conf 0.0 --strict --out-dir
```

Runs on the held-out **test** split only. Reported metrics:

* **Counting (per photo):** MAE of the pallet count, exact-count rate, share within +-1,
  bias = mean(predicted - true) (negative = undercounting), MAPE.
* **Boxes:** predictions are matched one-to-one to ground truth, class-agnostic, greedily
  by IoU (highest first) with IoU >= 0.5. Unmatched ground truth = **missed**, unmatched
  predictions = **extra**; recall, precision, per-class missed/extra.
* **Classification over matched pairs:** type accuracy (euro/standard), grade accuracy
  (grade_1/grade_2/needs_repair), joint 6-class accuracy, per-class recall, and a 6x6
  confusion matrix (rows = ground truth, columns = prediction).

Ground-truth boxes are converted to pixels using the EXIF-corrected photo size, the same
coordinate system the backend returns.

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
  `grade_1|grade_2|needs_repair`. `id` is optional/ignored; `confidence` is optional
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

For each lot: `extract_listing(text)` -> `detect(photo)` -> `price_lot(detections, listing)`,
and separately `price_lot(<detections built from labels>, listing)`. Reported for both:
share of lots within +-10 % of the expert price, median and mean absolute % error, mean
signed % error. The gap between the two rows is caused by the detector; the error left
in the ground-truth row comes from listing extraction and the price table.

`lots.example.jsonl` holds 3 synthetic rows with labels in `eval/data/examples/`.

### 4. Everything - `eval/run_all.py`

```bash
python ml/eval/run_all.py
python ml/eval/run_all.py --det-source predictions llm_baseline.json --also-yolo
# options: --test-dir --listings --lots --no-vision --out-dir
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
without leakage, and the three eval scripts with fake backend functions.
