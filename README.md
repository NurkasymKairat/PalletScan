# PalletScan

AI valuation of used-pallet lots from photos. A trader uploads a side-view photo of a pallet stack and pastes the listing text; PalletScan counts the pallets, classifies each one by type (euro / standard) and grade (grade 1 / grade 2 / needs repair), and suggests a purchase price.

Group: Nurkassym Kairat, Tulen Nursayat — CSS4007-ENG-7.

## How it works

1. **Vision model** — an Ultralytics YOLO detector fine-tuned on our own photos (6 classes: type x grade).
2. **LLM agent with tool use** — extracts claimed quantity, city and seller price from the listing text and calls a pricing tool.
3. **Pricing tool** — a deterministic Python function over `backend/data/prices.yaml`. The LLM never produces numbers itself.

## Repository layout

| Path | What |
|---|---|
| `backend/` | FastAPI app: detector, pricing, LLM agent, tests |
| `ml/` | Dataset preparation, training, evaluation scripts, tests |
| `frontend/` | React app (in progress) |
| `docs/API.md` | HTTP contract between frontend and backend |
| `DECISIONS.md` | Decision log, including tools used |

## Run the backend

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -e '.[dev,llm]'
cp .env.example .env
.venv/bin/uvicorn app.main:app --reload --port 8000 --env-file .env
```

Open http://localhost:8000/docs to try `POST /api/analyze`.

- Without `backend/models/pallet.pt` the backend uses a **mock detector** (`meta.detector == "mock"`); its detections are not real.
- Without an API key (`OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` with `LLM_PROVIDER=anthropic`) listing fields are extracted with a regex fallback.
- For real detection install the `ml` extra: `.venv/bin/pip install -e '.[ml]'`.

## Train the model

See `ml/README.md` for the dataset layout and labelling rules.

```bash
pip install -r ml/requirements.txt
python ml/prepare_dataset.py --src <roboflow-yolo-export> --out ml/datasets/pallets
python ml/train.py --epochs 100
```

`train.py` copies the best weights to `backend/models/pallet.pt`. `ml/colab_train.ipynb` does the same on a free Colab GPU.

## Evaluate

```bash
python ml/eval/run_all.py
```

Writes `ml/eval/results/report.md` with counting MAE, type and grade accuracy, listing field accuracy and the share of lots priced within ±10% of the expert price. A baseline (zero-shot vision LLM) is scored with the same code via `--det-source predictions <file.json>`.

## Tests

```bash
cd backend && .venv/bin/python -m pytest
python -m pytest ml/tests
```

## Results

Not reported yet: the model has not been trained and the test set is not labelled. Numbers will be added here after the first training run.

## Data

Photos are taken by us at a pallet warehouse. The price table is written by a group member from real market prices; the values currently in `backend/data/prices.yaml` are placeholders. Nothing is scraped from OLX: listing texts are pasted by hand with names and phone numbers removed.
