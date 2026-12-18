# PalletScan API

Base URL in development: `http://localhost:8000`. CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` (`CORS_ORIGINS`).
The frontend dev server (`npm run dev`) proxies same-origin `/api/*` to the backend, so in development the browser does not need CORS.

Errors are JSON `{"detail": "..."}` (FastAPI): `413` file too large, `415` not an image content type, `422` unreadable/empty image or invalid form (for validation errors `detail` is a list of `{loc, msg, type}`).

## GET /api/health
```json
{"status": "ok", "detector": "yolo", "llm_provider": "openai"}
```
`detector` is `yolo` or `mock`; `llm_provider` is `openai`, `anthropic` or `none`.

## GET /api/prices
Returns the price table from `backend/data/prices.yaml` as JSON.

## POST /api/analyze
`multipart/form-data`:

| field | type | required |
|---|---|---|
| `photo` | image file (JPEG/PNG, up to 15 MB) | yes |
| `listing_text` | string | no |

Response:
```json
{
  "image": {"width": 1280, "height": 960},
  "detections": [
    {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
     "type": "euro", "grade": "grade_1", "confidence": 0.91}
  ],
  "summary": {
    "total": 12,
    "by_class": [
      {"type": "euro", "grade": "grade_1", "count": 8, "unit_price": 2500, "subtotal": 20000}
    ]
  },
  "listing": {"claimed_quantity": 15, "city": "Almaty", "seller_price": 30000, "currency": "KZT"},
  "pricing": {
    "suggested_price": 27000, "currency": "KZT", "price_per_pallet_avg": 2250,
    "seller_price": 30000, "difference_pct": 11.1, "verdict": "fair",
    "quantity_mismatch": true, "notes": ["..."]
  },
  "explanation": "short human-readable text",
  "meta": {"model_version": "mock", "detector": "mock", "llm_provider": "none"}
}
```

- Boxes are absolute pixels in the original image (after EXIF rotation).
- `type`: `euro` | `standard`. `grade`: `grade_1` | `grade_2` | `needs_repair`.
- `verdict`: `good_deal` | `fair` | `overpriced` | `unknown`.
- `listing` is `null` when no text was sent; its fields are `null` when not found.
- `seller_price` is the price of the whole lot.
- `difference_pct` = (seller_price - suggested_price) / suggested_price * 100, `null` without a seller price.
- Verdict: seller price at or below the suggested price is `good_deal`, up to +15% is `fair`, above that is `overpriced` (thresholds in `prices.yaml`).
- When `quantity_mismatch` is true the whole-lot seller price is not compared with a single photo: `verdict` is `unknown`, `difference_pct` is `null`, and `notes` carry a per-pallet comparison instead.
- `pricing.seller_price` is `null` when the price cannot be compared (placeholder such as 1 tg, absurd value, foreign currency without a rate in `prices.yaml`); `listing.seller_price` still shows what was extracted.
- `meta.llm_provider` is the provider actually used for this request. If the LLM call fails, the regex fallback is used, the value is `none` and `notes` explain why. `/api/health` reports the configured provider.
- Accepted photo formats: JPEG, PNG, WEBP (HEIC only with the optional backend extra `pip install -e '.[heic]'`). Other formats get 415.
- `listing.currency` is `null` when no price was found.
- `meta.detector == "mock"` means no trained weights are loaded and the detections are not real.

## Class order of the YOLO model
`0 euro_grade_1, 1 euro_grade_2, 2 euro_needs_repair, 3 standard_grade_1, 4 standard_grade_2, 5 standard_needs_repair`
