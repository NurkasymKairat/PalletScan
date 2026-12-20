# PalletScan

AI valuation of used-pallet lots from photos. A trader uploads photos of pallet stacks and pastes the listing text; PalletScan counts the pallets in the front row of stacks and suggests a purchase price. Classification by type (euro / standard) and grade (grade 1 / grade 2 / needs repair) is a later phase; the code path for it exists.

Group: Nurkassym Kairat, Tulen Nursayat — CSS4007-ENG-7.

## How it works

1. **Vision model** — an Ultralytics YOLO detector fine-tuned on our own photos. The default model has two classes: `stack` (one box per front-row stack) and `block` (one box per visible block on one vertical edge of a stack). Used pallets are stacked in nested pairs, so they cannot be boxed one by one; the trader counts the corner blocks on a stack's edge (one block per pallet; from the short face or a corner the two blocks of a pair stand side by side), and the app does the same, layer by layer: a yard stack of 20 is 1 + 9 pairs + 1. Seen from the long side only one block per pair shows; such stacks are counted as 2 × layers − 1 and can be one off. Stacks whose blocks are too small to count are estimated from a block-counted stack in the same photo or assumed full; estimates are flagged with "≈" and any stack's count can be corrected by hand. Lots are priced at a flat price per unsorted pallet. One-class (`count_only`) and 6-class type x grade (`classified`) models are still supported.
2. **LLM agent with tool use** — extracts claimed quantity, city and seller price from the listing text and calls a pricing tool.
3. **Pricing tool** — a deterministic Python function over `backend/data/prices.yaml`. The LLM never produces numbers itself.
4. **Web app** — the photo with detection boxes, a per-class breakdown, the suggested price and a verdict on the seller's price.

## Repository layout

| Path | What |
|---|---|
| `backend/` | FastAPI app: detector, pricing, LLM agent, tests |
| `ml/` | Dataset preparation, training, evaluation, zero-shot baseline, tests (see `ml/README.md`) |
| `frontend/` | React + Vite + TypeScript + Tailwind web app |
| `docs/API.md` | HTTP contract between frontend and backend |
| `DECISIONS.md` | Decision log, including tools used |

## Quick start

Needs Python 3.11+ and Node.js 20+.

**macOS / Linux**

```bash
make setup   # backend/.venv, ml/.venv, frontend packages, backend/.env from the example
make dev     # backend http://localhost:8000 + frontend http://localhost:5173 (Ctrl-C stops both)
make test    # backend, ml and frontend tests
make eval    # evaluation report -> ml/eval/results/report.md
```

**Windows (PowerShell)** — the same steps without `make`, in two terminals (use `python` instead of `py` if the launcher is not installed):

```powershell
# terminal 1: backend
cd backend
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,llm]"
copy .env.example .env
.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000 --env-file .env

# terminal 2: frontend
cd frontend
npm ci
npm run dev
```

Tests on Windows: `cd backend; .venv\Scripts\python -m pytest`, then from the repository root
`py -m venv ml\.venv; ml\.venv\Scripts\python -m pip install -r ml\requirements-eval.txt; ml\.venv\Scripts\python -m pytest ml\tests`,
then `cd frontend; npm test`. Evaluation: `ml\.venv\Scripts\python ml\eval\run_all.py`.

Open http://localhost:5173, upload one or more side-view photos of the lot (JPEG/PNG, up to 10 photos, 15 MB each, 80 MB in total), optionally paste the OLX listing text, and click **Analyze**. With several photos each one gets its own overlay, count and an **Include in lot** switch; switching re-prices the lot without re-uploading. Counts are summed assuming each photo shows different pallets, so exclude photos of the same stack from another angle. Copies of the same photo are excluded automatically and can be re-included. The API docs are at http://localhost:8000/docs.

- Without `backend/models/pallet.pt` the backend uses a **mock detector** (`meta.detector == "mock"`, shown as a banner in the app); its detections are not real.
- Without an API key (`OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` with `LLM_PROVIDER=anthropic`) in `backend/.env`, listing fields are extracted with a regex fallback.
- Check your key in a few seconds: `cd backend && python -m app.llm_check` (prints the extraction result or a clear error, never the key).
- Real detection needs the `ml` extra (pulls torch): `pip install -e "backend[ml]"` in the backend venv.

### Frontend and backend URL

In development the app calls same-origin `/api/...` and the Vite dev server proxies it to `http://localhost:8000` (change with `VITE_PROXY_TARGET`), so CORS is not involved. If `VITE_API_URL` is set (see `frontend/.env.example`), and in production builds (default `http://localhost:8000`), the browser calls the backend directly and the backend's `CORS_ORIGINS` must include the frontend's origin.

## Deployment

Docker files for the backend and the frontend, a compose file with resource limits and the steps for a server are in [`deploy/`](deploy/README.md).

## Zero-shot baseline

A vision LLM with no training, scored by the same evaluation code as the YOLO model. `ml/baseline/zero_shot.py` downscales each test photo (longest side 2048 px), asks OpenAI for normalized boxes with a strict JSON schema, maps them back to pixels of the EXIF-oriented original, and writes the predictions format of `ml/eval/eval_detection.py`. Answers are cached per photo in `ml/baseline/.cache/` (key: photo hash + model + prompt + schema), so re-running after a crash or with a larger `--limit` only pays for new photos. A failed photo is skipped and listed under `failed`. Token usage is printed; pass `--price-in/--price-out` (USD per 1M tokens) for a cost estimate.

```bash
export OPENAI_API_KEY=...                    # PowerShell: $env:OPENAI_API_KEY="..."
export OPENAI_VISION_MODEL=gpt-4.1-mini      # or OPENAI_MODEL; recorded in the output
make baseline LIMIT=10                       # or:
ml/.venv/bin/python ml/baseline/zero_shot.py --limit 10 --out ml/eval/results/llm_baseline.json
ml/.venv/bin/python ml/eval/eval_detection.py --source predictions ml/eval/results/llm_baseline.json --name llm_baseline
```

Never commit API keys.

## Train and evaluate

See `ml/README.md` for the dataset layout, labelling rules and all options.

```bash
pip install -r ml/requirements.txt           # full toolchain incl. torch
python ml/prepare_dataset.py --src <roboflow-yolo-export> --out ml/datasets/pallets
python ml/train.py --epochs 100              # copies the best weights to backend/models/pallet.pt
python ml/eval/run_all.py                    # = make eval
```

`ml/colab_train.ipynb` trains on a free Colab GPU. `run_all.py` writes `ml/eval/results/report.md` with counting MAE, type and grade accuracy, listing field accuracy and the share of lots priced within ±10% of the expert price; add `--det-source predictions <file.json>` to score the baseline in the same report.

## Results

Not measured yet: the model has not been trained and the test set is not labelled. The table is filled from `ml/eval/results/report.md` after the first training run; mock-detector output is never reported.

| Detector | Test photos | Count MAE | Exact count | Within ±1 | Box recall | Count MAE vs trader counts | Lots within ±10% |
|---|---|---|---|---|---|---|---|
| YOLO (fine-tuned) | – | – | – | – | – | – | – |
| Zero-shot vision LLM | – | – | – | – | – | – | – |

## Known limitations

- Far stacks are estimated, not counted: about 1 pallet off for stacks side by side and 3–4 pallets off for rows receding at 30–70° (measured on synthetic perspective, not on real photos). If no stack in a photo can be counted by blocks, every stack is assumed to be 20 high (truck loads are 25): check those numbers.
- From the long face of a stack only one edge block per nested pair is visible; the count assumes one single pallet (2 × layers − 1), so it can be one off. Photos from a corner or the short face count exactly.
- The first model only counts: type and grade are `unknown`, and the price uses one flat price per pallet, so the type/grade mix of the lot is not taken into account.
- Only the front row of stacks is counted. Stacks behind it are not labelled, so YOLO treats them as background and photos with a visible back row are less reliable; shoot with no back row in frame where possible.
- Counts from several photos are summed. Copies of the same photo are detected, but the same stack photographed from another angle is not; the user must switch such photos off or the pallets are counted twice.
- Grade is a visible-condition grade: a side view of a stack does not show inner deck boards, middle and back blocks, nails or mould.
- No trained weights yet: the app runs on the mock detector until `backend/models/pallet.pt` exists.
- Prices in `backend/data/prices.yaml` are placeholders until the market table is written.
- The detector sees only the visible side of the stack; hidden or background pallets are not counted, so the listing's claimed quantity may differ (shown as a warning).
- Grades are judged from one side view; damage on the other side or on top decks is invisible.
- The zero-shot baseline's boxes are approximate; read its counting metrics with more confidence than its box/grade metrics.
- HEIC photos are rejected by the web page; export them as JPEG first (the API itself accepts HEIC with the optional `heic` extra).

## Data

Photos are taken by us at a pallet warehouse. The price table is written by a group member from real market prices; the values currently in `backend/data/prices.yaml` are placeholders. Nothing is scraped from OLX: listing texts are pasted by hand with names and phone numbers removed.

### Browser smoke test

With the backend Python environment activated and frontend dependencies installed, run
`npx playwright install chromium --only-shell` and `npm run e2e -- --trace off` in
`frontend/`. To use an installed Edge browser instead, set `$env:PW_CHANNEL="msedge"`
in PowerShell. Playwright starts its own mock API and Vite on ports 18000 and 15173.
