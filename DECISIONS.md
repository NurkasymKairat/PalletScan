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
