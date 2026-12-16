# DECISIONS

Log of technical and tooling decisions. Newest at the bottom.

## Tools
- Kairat: Claude Code — model training scripts, evaluation, LLM agent, backend.
- Nursayat: Claude Code — frontend, zero-shot baseline script, tests.
- Any switch of tools is recorded here.

## 1. Stack
- Backend: Python, FastAPI. The detector and the LLM agent live in one process.
- Vision: Ultralytics YOLO, one detector with 6 classes (type x grade):
  `euro_grade_1, euro_grade_2, euro_needs_repair, standard_grade_1, standard_grade_2, standard_needs_repair`.
  If grades are confused on the pilot set, switch to a one-class detector plus a crop classifier.
- Frontend: React + Vite + Tailwind, talks to the backend only through `docs/API.md`.
- Labelling: Roboflow free tier, YOLO export.

## 2. LLM provider
- Default provider is OpenAI; Anthropic is supported behind the same interface (`LLM_PROVIDER`).
- With no API key the app falls back to a regex extractor, so it always runs locally.
- The exact model name used for reported numbers must be written here before the final evaluation.

## 3. Pricing is deterministic
- The suggested price is computed by a plain Python function from `backend/data/prices.yaml`.
- The LLM only extracts listing fields, calls the pricing tool and writes the explanation; it never produces numbers itself.

## 4. Test set
- About 60 photos and 30 lots are held out before any training.
- Splits are grouped by stack, so photos of one stack never appear in both train and test.

## 5. Mock detector
- Until weights exist at `backend/models/pallet.pt`, the backend uses a mock detector and says so in `meta.detector`.
  Mock output must never be reported as a result.

## 6. Frontend
- Single-page React + Vite + TypeScript + Tailwind CSS app in `frontend/`, typed strictly against `docs/API.md` (`frontend/src/types/api.ts`).
- Backend base URL is read from `VITE_API_URL` (default `http://localhost:8000`) so dev and deployed environments need no code edits.
- Detection bounding boxes arrive in original EXIF-oriented pixel coordinates and are scaled client-side to the rendered `<img>` size (`ResizeObserver` + `onLoad`) with grade-based colors and type/confidence labels.
- Prominent alert banners are shown whenever `meta.detector == "mock"` or `pricing.quantity_mismatch` is true.

## 7. Zero-shot vision baseline
- `ml/baseline/zero_shot.py` sends test split photos to OpenAI's vision API using strict `json_schema` structured outputs (`OPENAI_API_KEY` from env; model from `OPENAI_VISION_MODEL`, `OPENAI_MODEL`, or default `gpt-4.1-mini`).
- The model predicts normalized `[0, 1]` boxes plus `type`, `grade`, and `confidence`; the script converts boxes to absolute pixels of the EXIF-oriented image and saves the exact `ml/README.md` predictions JSON format so `ml/eval/eval_detection.py --source predictions <file>` scores it identically to YOLO.
- Responses are cached on disk (`ml/baseline/.cache/`, git-ignored) by SHA-256 of image bytes + model + prompt/schema version to avoid duplicate API spend across runs and `--limit` increments, and the output JSON records the exact `model_version` returned by the API.
