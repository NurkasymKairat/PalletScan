# PalletScan API

Base URL in development: `http://localhost:8000`. CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` (`CORS_ORIGINS`).
The frontend dev server (`npm run dev`) proxies same-origin `/api/*` to the backend, so in development the browser does not need CORS.

Errors are JSON `{"detail": "..."}` with a readable string: `413` too large, `415` not a supported image format, `422` unreadable/empty image or invalid request. Errors about one photo of a lot name it: `"Photo 2 (b.jpg): uploaded file is not a readable image."` (photos are numbered from 1 in messages).

## GET /api/health
```json
{"status": "ok", "detector": "yolo", "llm_provider": "openai", "model_mode": "count_only"}
```
`detector` is `yolo` or `mock`; `llm_provider` is `openai`, `anthropic` or `none`; `model_mode` (`classified`, `count_only` or `stack_block`) is the same value as `meta.model_mode` in `/api/analyze` (see below).

## GET /api/prices
Returns the price table from `backend/data/prices.yaml` as JSON: `currency`, `prices` (type -> grade -> unit price), `unsorted_price` (flat price per unsorted pallet, used by count-only and stack + block models; `null` when not set), `size_prices` (pallet size -> price per unsorted pallet, e.g. `{"1200x800": 2000, "1200x1000": 2300}`; `{}` when the table has no sizes), `default_size` (the size used when none is chosen, `null` without sizes) and `settings` (including `full_stack_size`, default 20, see the stack + block model).

### Pallet size (unsorted pallets)
The models in use cannot tell a 1200x800 pallet from a 1200x1000 one, so the user picks the size for the whole lot. `size_prices` in `prices.yaml` gives the price per unsorted pallet of each size (keys like `1200x800`, millimetres); `default_size` (optional, else the first key) is used when the request names no size. With `size_prices`, `unsorted_price` may be left out (it is then the default size's price) or must equal the default size's price (the server refuses to start otherwise). A table without `size_prices` works as before: one flat `unsorted_price` and no size choice.
- `/api/analyze` (form field) and `/api/reprice` (body) accept `pallet_size`; absent, `null` or empty = `default_size`. A size not in `size_prices` (or any size when the table has none) -> `422`, e.g. `"unknown pallet_size '1200x1200'; available: 1200x800, 1200x1000"`.
- The size changes only the price of `unknown`/`unknown` pallets (count-only and stack + block models): `summary.by_class[].unit_price` of that row, `suggested_price`, `price_per_pallet_avg`, `difference_pct`, `verdict`, the notes and the explanation. Classified pallets (type and grade known) keep their per-grade price.
- `pricing.pallet_size` echoes the size used (`null` when the table has no sizes). `/api/analyze` also returns `pallet_sizes`: `[{"size": "1200x800", "price": 2000}, {"size": "1200x1000", "price": 2300}]` (table order; `[]` without sizes), so a client can show the choice without a second request.

### Language of explanation and notes
`/api/analyze` (form field) and `/api/reprice` (body) accept `lang`: `en` (default, so existing clients are unchanged) or `ru`. It sets the language of `explanation` and `pricing.notes` (pricing, photo and stack notes). The texts are fixed templates on the server (`backend/app/texts.py`, stack notes in `backend/app/stacks.py`); all numbers are computed by code. With an LLM provider the model is asked to write the explanation in that language; `/api/reprice` always uses the template. Any other value -> `422`. Codes and identifiers stay as they are in both languages (`KZT`, `prices.yaml`, `listing.city`, which is a canonical English place name such as `Almaty`; the interface translates it for display). The web interface sends its current language and re-fetches the texts with `/api/reprice` when the user switches it.

## POST /api/analyze
`multipart/form-data`:

| field | type | required |
|---|---|---|
| `photos` | 1..10 image files (JPEG/PNG/WEBP), repeat the field once per photo | yes (or `photo`) |
| `photo` | one image file - **deprecated** single-photo field, still accepted | no |
| `listing_text` | string, at most 10 000 characters | no |
| `pallet_size` | size of the unsorted pallets, a key of `size_prices` (e.g. `1200x1000`); default `default_size` | no |
| `lang` | `en` (default) or `ru`: language of `explanation` and `pricing.notes` | no |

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
    "quantity_mismatch": false, "pallet_size": "1200x800", "notes": ["..."]
  },
  "explanation": "short human-readable text",
  "meta": {"model_version": "mock", "detector": "mock", "llm_provider": "none", "model_mode": "classified"},
  "pallet_sizes": [{"size": "1200x800", "price": 2000}, {"size": "1200x1000", "price": 2300}]
}
```

### Count-only model (`meta.model_mode == "count_only"`)
The first trained model only counts pallets (one class `pallet`); type and grade are not recognised. Then:
- every detection has `"type": "unknown", "grade": "unknown"`;
- `summary.by_class` has a single row `{"type": "unknown", "grade": "unknown", "count": N, "unit_price": P, "subtotal": N*P}`, where `P` is the price of the chosen pallet size (`size_prices`, see "Pallet size"), or the flat `unsorted_price` of a table without sizes;
- `pricing.suggested_price` = `N * P`; `pricing.notes` starts (after the photo notes) with a note that the model only counts pallets and which price is assumed, e.g. `"The model only counts pallets; it does not recognise type, grade or size. The price assumes 120×80 pallets at 2 000 KZT per pallet."` (without sizes: `"... The price assumes the flat price for unsorted pallets, 2 200 KZT per pallet."`);
- verdict, quantity mismatch and all other rules are unchanged.

`model_mode` is `"classified"` for the 6-class model (type x grade as before). The mock detector reports `"classified"` (random classes) unless the server runs with `PALLET_MOCK_MODE=count_only`, in which case it returns the same boxes as `unknown`/`unknown` and reports `"count_only"`, or `PALLET_MOCK_MODE=stack_block` (see below) (for frontend testing).

If `prices.yaml` has neither `unsorted_price` nor `size_prices`, the 6-class path works as before; a server whose loaded model is count-only (or `PALLET_MOCK_MODE=count_only`) refuses to start with a clear error, and pricing `unknown` detections (e.g. via `/api/reprice`) returns `503` naming `unsorted_price`.

### Stack + block model (`meta.model_mode == "stack_block"`)
The team's default model. Used pallets are stacked in nested pairs (lower pallet upside down, upper one face up), so one box per pallet does not work; the model finds one box per front-row **stack** and one small box per **edge block** on one vertical edge of the stack. Every pallet has exactly one block on that edge. A stack usually starts and/or ends with a single pallet: a yard stack of 20 is 1 + 9 pairs + 1 (11 layers), a truck stack of 25 is 12 pairs + 1 (13 layers). Seen from the short (800 mm) face or from a corner, the two blocks of a pair stand side by side at the same height, so every pallet's block is visible; seen from the long face only one block per pair is visible. Then:
- `photos[i].detections` are the BLOCK detections (`type`/`grade` both `unknown`, ids unique across the lot, ordered stack by stack, top to bottom, blocks outside every stack last);
- each photo has `stacks` (in the other modes the key is absent):
```json
"stacks": [
  {"id": 1, "box": {"x1": 40, "y1": 60, "x2": 420, "y2": 900}, "confidence": 0.93, "count": 20,
   "method": "blocks", "estimated": false, "block_ids": [1, 2, 3, "...", 20], "layers": 11},
  {"id": 2, "box": {"x1": 460, "y1": 120, "x2": 700, "y2": 900}, "confidence": 0.9, "count": 25,
   "method": "pairs", "estimated": false, "block_ids": [21, 22, "...", 33], "layers": 13},
  {"id": 3, "box": {"x1": 740, "y1": 300, "x2": 900, "y2": 700}, "confidence": 0.81, "count": 19,
   "method": "height", "estimated": true, "block_ids": []},
  {"id": 4, "box": null, "confidence": null, "count": 5, "method": "blocks", "estimated": false,
   "block_ids": [34, 35, 36, 37, 38], "unassigned": true}
]
```
  - `id` is unique across the lot (1.. over the photos in order); stacks of a photo are ordered left to right; `block_ids` are the ids (from `detections`) of the blocks that were COUNTED for that stack: the blocks of one edge. A detection that is in no stack's `block_ids` is a block of another edge, a middle block of a stack or a stray block; it is shown but not counted.
  - `layers` (only for `blocks` and `pairs`): the layers of the counted edge.
  - The last entry with `"unassigned": true` (only when present; `box` and `confidence` are `null`) holds blocks outside every stack box that form a column of at least 4 (a stack the model probably missed); each block is counted as one pallet and a note says so. Fewer, scattered blocks outside the stacks are ignored. Normal stacks have no `unassigned` key.
  - `photos[i].count` = sum of the photo's stack counts (unassigned entry included); `summary.total` = sum over included photos; `summary.by_class` is the single `unknown`/`unknown` row priced at `unsorted_price`, exactly as for the count-only model (same "only counts pallets" note).
- **How a stack is counted** (`backend/app/stacks.py`, the same function the ML evaluation uses):
  1. a block belongs to the stack whose box contains the block centre (if several, the smallest box). A block just above or below a stack box (centre within 1.2 block heights; the box was drawn about a layer too short) joins that stack. Only ONE edge per stack is counted: the stack's blocks are grouped into vertical columns (a new column where block centres are more than 1.8 median block widths apart; the two blocks of a pair, about one width apart, stay in one column) and the column with the most blocks is counted (the leftmost on a tie). The model easily finds the blocks of the other edge and the middle blocks too, since they look alike;
  2. the blocks of that edge are grouped into **layers** by height (a new layer where block centres are more than one block height apart). The number of layers is the edge's height divided by the typical layer step, so one missed block (even a whole missed layer) inside the edge does not lose a layer. The edge is used only when it is reliable: at least `PALLET_MIN_STACK_BLOCKS` (default 2) blocks, median size (shorter side) at least `PALLET_MIN_BLOCK_SIZE` (default 0.006) x the photo's longer side (about 8 px at the 1280 px inference size), spanning at least `PALLET_MIN_BLOCK_COVERAGE` (default 0.6) of the stack box's height (a far stack whose upper blocks were missed is not trusted). Then:
     - `method: "blocks"` - at least 30 % of the layers show two blocks side by side (short face or corner): count = 2 per inner layer + the blocks seen on the top and bottom layers (1 or 2 each). This is how the trader counts; a partner block missed on an inner layer does not change the count;
     - `method: "pairs"` - mostly one block per layer (long face): count = 2 x layers - 1 (one single pallet assumed). It can be one off (a stack of 20 with a single at each end reads 21); `pricing.notes` lists these stacks;
     - when the stack box clearly continues past the outer blocks (more than 1.4 layer steps below the lowest block or 1.3 above the top one), the detector missed that layer and one single pallet is added for it; the bottom is not added when the box is cut by the bottom of the photo;
  3. `method: "height"` - otherwise, when at least one stack of the SAME photo was counted from its blocks (`blocks` or `pairs`): count = that stack's count x (this stack's size / its size), median over all such stacks. If the bottoms of the two stack boxes are level (within 20 % of the reference's height) they stand at about the same distance and the ratio of box heights is used; otherwise the farther stack looks smaller and height/width of the boxes is compared (height/width does not change with distance, but it does change with which face of the stack is visible). Never fewer than the blocks seen on that stack;
  4. `method: "default"` - no stack of the photo could be counted from its blocks: count = `settings.full_stack_size` from `prices.yaml` (default 20, the trader's yard convention; truck loads are 25), never fewer than the blocks seen. This is an assumption, the weakest case: `pricing.notes` says "ASSUMPTION, check it" and asks the user to correct it.
  - `estimated` is `true` for `height` and `default` only (`pairs` is counted, not estimated). `pricing.notes` lists the stacks counted from the long side, the estimated stacks with their counts (and the user-set ones, `method: "manual"`), after the photo notes. Example: "Counted from the long side, where one block per pair of pallets is visible (2 x layers - 1; can be off by one): stack 2 (25)."
  - Measured error of `height` on synthetic perspective (pinhole camera, flat floor, rows of 2-4 stacks, 20 pallets per full stack, stacks with the long or the short face towards the camera, camera pitch +-10 degrees; the nearest stack counted by blocks; `backend/tests/test_stack_block.py`): mean absolute error 0.8 pallets (90 % within 2) when the row is roughly parallel to the photo (turned 0-10 degrees), 2.9 (90 % within 5) at 10-30 degrees, 4.0 (90 % within 6) at 30-70 degrees. Nothing measured on a single 2D box is truly distance- and orientation-invariant; a stack cut off by the photo edge is underestimated or overestimated. Prefer photos where every stack's edge blocks are visible, from a corner or the short face, or correct the count.
- A column of at least 4 blocks outside every stack box that stands right above a counted stack is read as the top of a stack hidden behind it. When another counted stack's top is level with that column (within 12 % of its height), the hidden stack gets that stack's count: `box: null`, `unassigned: true`, `method: "height"`, `estimated: true`, and `pricing.notes` asks the user to check it. Without a level stack the column stays "blocks seen".
- The user can correct any stack's count in the UI; the corrected stack is sent to `POST /api/reprice` with `method: "manual"`. The UI can also add a stack the model cannot see (hidden behind another stack, cut off by the frame): it is sent as one more stack of the photo with a new unique `id`, `box: null`, no blocks and `method: "manual"`; no server change is needed, because `/api/reprice` sums the stack counts it receives.
- A server with a stack_block model (or `PALLET_MOCK_MODE=stack_block`) needs `unsorted_price` or `size_prices`, like a count-only model. The pallet size choice (see "Pallet size") applies to these pallets.
- Mock: `PALLET_MOCK_MODE=stack_block` returns 2-4 stacks per photo receding in perspective (stacks of 20 = 1 + 9 pairs + 1, 25 = 12 pairs + 1, and some smaller). The one or two nearest stacks get the blocks of one edge: usually pairs side by side (`blocks`; now and then one partner block is missing), about one in three seen from the long side with one block per layer (`pairs`); the far ones get no blocks (estimated by `height`); about one photo in five has no blocks at all (`default`). Deterministic per image.

### Photos
- `photos[i].index` is the 0-based position in the upload order; `filename` is the uploaded file name without any directory part (`photoN` if the client sent none).
- `photos[i].image` is the size after EXIF rotation; boxes are absolute pixels in that photo.
- Detection `id`s are unique across the whole lot: the first photo has `1..n0`, the second continues at `n0+1`, and so on.
- `count` = number of detections of that photo (included or not); in stack_block mode the sum of the photo's stack counts.
- `included`: whether the photo is counted in `summary` and `pricing`. `false` only for duplicates in this response; the UI lets the user toggle any photo and re-prices with `POST /api/reprice`.
- `duplicate_of`: index of the earlier photo this one is a copy of (the same file uploaded twice, or a re-encoded/resized copy), else `null`. Duplicates are detected (so they can be turned back on) but `included` is `false`, and `pricing.notes` says which photo was excluded and why. Detection is a perceptual hash (`backend/app/dedup.py`), so it does NOT recognise the same stack photographed from another angle - that is left to the user.
- When more than one photo is included, `pricing.notes` says that counts are summed assuming each photo shows different pallets.

### Totals and pricing
- `summary` and `pricing` are computed over all detections of photos with `included == true`.
- **Deprecated:** top-level `image` and `detections` are the FIRST photo's (`photos[0]`), whether or not it is included; kept for single-photo clients. New clients should use `photos`.
- `type`: `euro` | `standard` | `unknown`. `grade`: `grade_1` | `grade_2` | `needs_repair` | `unknown`. `unknown` comes only from a count-only model, and then type and grade are both `unknown`.
- `summary.by_class` order: the 6 classes in class order, then the `unknown`/`unknown` row.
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
Re-computes `summary`, `pricing` and `explanation` after the user turns photos on or off, corrects a stack count, picks another pallet size or switches the language, without re-uploading photos, re-running detection or calling the LLM. Deterministic: the explanation is the template text, and every price comes from `prices.yaml` on the server.

`application/json`:
```json
{
  "photos": [
    {"index": 0, "included": true, "detections": [
      {"id": 1, "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "type": "euro", "grade": "grade_1", "confidence": 0.91}
    ]},
    {"index": 1, "included": false, "detections": []}
  ],
  "listing": {"claimed_quantity": 25, "city": "Almaty", "seller_price": 60000, "currency": "KZT"},
  "pallet_size": "1200x1000",
  "lang": "ru"
}
```
- `photos`: 1..10 items, `index` an integer 0..9, unique; `included` a JSON boolean; `detections` as returned by `/api/analyze` for that photo. At most 2000 detections in total.
- `stacks` (optional, stack_block mode): the photo's `stacks` as returned by `/api/analyze`, with any count the user changed and its `method` set to `"manual"`. When a photo has a non-empty `stacks` list, its count is the sum of these stack counts (the server trusts the counts, never prices); otherwise (absent, `null` or `[]`) the count is the number of `detections`, as before. Each stack: `id` integer 0..1000000, unique across the request; `count` integer 0..500; `method` `blocks`|`pairs`|`height`|`default`|`manual`; optional `unassigned` boolean. Other keys (`box`, `confidence`, `estimated`, `block_ids`, `layers`) are ignored; `estimated` is derived from `method`. At most 60 stacks per photo. The notes about estimated / user-set / unassigned stacks are rebuilt from these fields, so re-pricing an unchanged `/api/analyze` result with the same `pallet_size` and `lang` gives the same `summary`, `pricing` and `explanation` (the template explanation; an LLM-written one is replaced by it).
- `pallet_size` (optional): size of the unsorted pallets, a key of `size_prices`; `null`/omitted = `default_size`; unknown -> `422` (see "Pallet size"). Changing only the size re-prices the same counts.
- `lang` (optional): `en` (default) or `ru`, the language of `explanation` and `pricing.notes`; other values -> `422`.
- `listing`: the `listing` object from the `/api/analyze` response, or `null`/omitted. Its fields are optional; `claimed_quantity` and `seller_price` are non-negative integers or `null`, `city` at most 200 characters, `currency` at most 10 characters.
- Each detection: `type`/`grade` from the enums above (including `unknown`; type and grade must be both `unknown` or both known, otherwise `422`), `confidence` in 0..1, `box` with finite coordinates in 0..100000 and `x1 < x2`, `y1 < y2`; `id` a non-negative integer.
- Extra keys inside photo and detection objects are ignored, so the photo objects from `/api/analyze` may be sent back as they are with `included` changed (their `count`, `image`, `filename`, `duplicate_of` are not used). Any client-sent price, count or summary is never used: everything is recomputed. Unknown top-level keys and unknown `listing` keys are rejected.
- Invalid input -> `422` with a string `detail`; a body over 2 MB -> `413`.

Response (same shapes as in `/api/analyze`):
```json
{"summary": {"total": 12, "by_class": ["..."]}, "pricing": {"...": "..."}, "explanation": "...",
 "photos": [{"index": 0, "count": 12}, {"index": 1, "count": 0}]}
```
`photos` has every photo of the request (included or not) with the pallet count the server computed for it, sorted by `index`.
`pricing.notes` lists excluded photos (`"Excluded from the totals: photo 2."`, 1-based) and, with several included photos, the summing note. With no photo included, `summary.total` is 0, `suggested_price` is 0 and the notes say so.

## Class order of the YOLO model
- Stack + block model (default): two classes, `0 stack`, `1 block`, mapped by NAME (any order in the weights). Accepted names (case-insensitive, `_`/`-` = space): stack - `stack`, `stacks`, `pallet stack`, `стопка`, `стопки`, `штабель`, `штабели`, `штабеля`; block - `block`, `blocks`, `edge block`, `pallet block`, `кубик`, `кубики`, `блок`, `блоки`, `шашка`, `шашки`. Detections of this model are kept from confidence `PALLET_BLOCK_CONF` (default 0.25; `PALLET_CONF` is for the other model kinds). Inference uses the image size recorded by `ml/train.py` in `models/pallet.json` (`imgsz`, 1280 by default for this model; env `PALLET_IMGSZ` overrides) and class-agnostic NMS with up to 1000 boxes per photo; NMS compares IoU, so a small block inside a big stack box is never suppressed by it (checked with real Ultralytics, also for the touching or slightly overlapping blocks of a pair).
- Count-only model: one class, `0 pallet`. A one-class model named like a block (`block`, `кубик`, ...) is also count-only (count = boxes). Any single class name is accepted (`pallet`, `Pallets`, `паллета`, ... silently; an unexpected name with a warning in the server log).
- Classified model: `0 euro_grade_1, 1 euro_grade_2, 2 euro_needs_repair, 3 standard_grade_1, 4 standard_grade_2, 5 standard_needs_repair`.
- Weights with several classes that are not these (e.g. stock COCO `yolo11n.pt`) are rejected; the server then uses the mock detector.
