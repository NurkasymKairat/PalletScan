# PalletScan API

Base URL in development: `http://localhost:8000`. CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` (`CORS_ORIGINS`).
The frontend dev server (`npm run dev`) proxies same-origin `/api/*` to the backend, so in development the browser does not need CORS.

Errors are JSON `{"detail": "..."}` with a readable string: `413` too large, `415` not a supported image format, `422` unreadable/empty image or invalid request. Errors about one photo of a lot name it: `"Photo 2 (b.jpg): uploaded file is not a readable image."` (photos are numbered from 1 in messages).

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
| `photos` | 1..10 image files (JPEG/PNG/WEBP), repeat the field once per photo | yes (or `photo`) |
| `photo` | one image file - **deprecated** single-photo field, still accepted | no |
| `listing_text` | string, at most 10 000 characters | no |

- All photos are one lot (one OLX listing). If both `photo` and `photos` are sent, `photo` is the first photo, followed by `photos` in the order sent.
- Limits: 15 MB per photo (`MAX_UPLOAD_MB`), 80 MB for all photos together (`MAX_TOTAL_UPLOAD_MB`, never more than 10 x the per-photo limit), 10 photos. Too large -> `413`; more than 10 photos or no photo -> `422`.
- Every photo is decoded before any detection runs: one corrupt, empty or unsupported photo fails the whole request (`422`/`415`/`413` naming the photo); there are no partial results.

Response:
```json
{
  "photos": [
    {"index": 0, "filename": "a.jpg", "image": {"width": 1280, "height": 960},
     "detections": [
       {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
        "type": "euro", "grade": "grade_1", "confidence": 0.91}
     ],
     "count": 12, "included": true, "duplicate_of": null},
    {"index": 1, "filename": "b.jpg", "image": {"width": 1280, "height": 960},
     "detections": [{"id": 13, "...": "..."}], "count": 10, "included": true, "duplicate_of": null},
    {"index": 2, "filename": "a_copy.jpg", "image": {"width": 640, "height": 480},
     "detections": [{"id": 23, "...": "..."}], "count": 12, "included": false, "duplicate_of": 0}
  ],
  "image": {"width": 1280, "height": 960},
  "detections": [ "...the first photo's detections..." ],
  "summary": {
    "total": 22,
    "by_class": [
      {"type": "euro", "grade": "grade_1", "count": 18, "unit_price": 2500, "subtotal": 45000}
    ]
  },
  "listing": {"claimed_quantity": 23, "city": "Almaty", "seller_price": 60000, "currency": "KZT"},
  "pricing": {
    "suggested_price": 52000, "currency": "KZT", "price_per_pallet_avg": 2363.64,
    "seller_price": 60000, "difference_pct": 15.4, "verdict": "overpriced",
    "quantity_mismatch": false, "notes": ["..."]
  },
  "explanation": "short human-readable text",
  "meta": {"model_version": "mock", "detector": "mock", "llm_provider": "none"}
}
```

### Photos
- `photos[i].index` is the 0-based position in the upload order; `filename` is the uploaded file name without any directory part (`photoN` if the client sent none).
- `photos[i].image` is the size after EXIF rotation; boxes are absolute pixels in that photo.
- Detection `id`s are unique across the whole lot: the first photo has `1..n0`, the second continues at `n0+1`, and so on.
- `count` = number of detections of that photo (included or not).
- `included`: whether the photo is counted in `summary` and `pricing`. `false` only for duplicates in this response; the UI lets the user toggle any photo and re-prices with `POST /api/reprice`.
- `duplicate_of`: index of the earlier photo this one is a copy of (the same file uploaded twice, or a re-encoded/resized copy), else `null`. Duplicates are detected (so they can be turned back on) but `included` is `false`, and `pricing.notes` says which photo was excluded and why. Detection is a perceptual hash (`backend/app/dedup.py`), so it does NOT recognise the same stack photographed from another angle - that is left to the user.
- When more than one photo is included, `pricing.notes` says that counts are summed assuming each photo shows different pallets.

### Totals and pricing
- `summary` and `pricing` are computed over all detections of photos with `included == true`.
- **Deprecated:** top-level `image` and `detections` are the FIRST photo's (`photos[0]`), whether or not it is included; kept for single-photo clients. New clients should use `photos`.
- `type`: `euro` | `standard`. `grade`: `grade_1` | `grade_2` | `needs_repair`.
- `verdict`: `good_deal` | `fair` | `overpriced` | `unknown`.
- `listing` is `null` when no text was sent; its fields are `null` when not found.
- `seller_price` is the price of the whole lot.
- `difference_pct` = (seller_price - suggested_price) / suggested_price * 100, `null` without a seller price.
- Verdict: seller price at or below the suggested price is `good_deal`, up to +15% is `fair`, above that is `overpriced` (thresholds in `prices.yaml`).
- `quantity_mismatch` compares the listing's claimed quantity with the SUM of detections over the included photos (tolerance in `prices.yaml`). When it is true the whole-lot seller price is not compared with the photographed pallets: `verdict` is `unknown`, `difference_pct` is `null`, and `notes` carry a per-pallet comparison instead.
- `pricing.seller_price` is `null` when the price cannot be compared (placeholder such as 1 tg, absurd value, foreign currency without a rate in `prices.yaml`); `listing.seller_price` still shows what was extracted.
- `pricing.notes` order: photo notes (duplicates, excluded photos, summing assumption) first, then pricing notes, then a note if the LLM was unavailable.
- `meta.llm_provider` is the provider actually used for this request. If the LLM call fails, the regex fallback is used, the value is `none` and `notes` explain why. `/api/health` reports the configured provider.
- Accepted photo formats: JPEG, PNG, WEBP (HEIC only with the optional backend extra `pip install -e '.[heic]'`). Other formats get 415.
- `listing.currency` is `null` when no price was found.
- `meta.detector == "mock"` means no trained weights are loaded and the detections are not real.

## POST /api/reprice
Re-computes `summary`, `pricing` and `explanation` after the user turns photos on or off, without re-uploading photos, re-running detection or calling the LLM. Deterministic: the explanation is the template text, and every price comes from `prices.yaml` on the server.

`application/json`:
```json
{
  "photos": [
    {"index": 0, "included": true, "detections": [
      {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "type": "euro", "grade": "grade_1", "confidence": 0.91}
    ]},
    {"index": 1, "included": false, "detections": []}
  ],
  "listing": {"claimed_quantity": 25, "city": "Almaty", "seller_price": 60000, "currency": "KZT"}
}
```
- `photos`: 1..10 items, `index` an integer 0..9, unique; `included` a JSON boolean; `detections` as returned by `/api/analyze` for that photo. At most 2000 detections in total.
- `listing`: the `listing` object from the `/api/analyze` response, or `null`/omitted. Its fields are optional; `claimed_quantity` and `seller_price` are non-negative integers or `null`, `city` at most 200 characters, `currency` at most 10 characters.
- Each detection: `type`/`grade` from the enums above, `confidence` in 0..1, `box` with finite coordinates in 0..100000 and `x1 < x2`, `y1 < y2`; `id` a non-negative integer.
- Extra keys inside photo and detection objects are ignored, so the photo objects from `/api/analyze` may be sent back as they are with `included` changed (their `count`, `image`, `filename`, `duplicate_of` are not used). Any client-sent price, count or summary is never used: everything is recomputed. Unknown top-level keys and unknown `listing` keys are rejected.
- Invalid input -> `422` with a string `detail`; a body over 2 MB -> `413`.

Response (same shapes as in `/api/analyze`):
```json
{"summary": {"total": 12, "by_class": ["..."]}, "pricing": {"...": "..."}, "explanation": "..."}
```
`pricing.notes` lists excluded photos (`"Excluded from the totals: photo 2."`, 1-based) and, with several included photos, the summing note. With no photo included, `summary.total` is 0, `suggested_price` is 0 and the notes say so.

## Class order of the YOLO model
`0 euro_grade_1, 1 euro_grade_2, 2 euro_needs_repair, 3 standard_grade_1, 4 standard_grade_2, 5 standard_needs_repair`
