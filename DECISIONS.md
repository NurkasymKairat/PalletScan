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

## 8. Real training path verified on synthetic data
- `prepare_dataset.py` -> `train.py` -> backend detector -> `eval_detection.py --source yolo` was run end to end with real Ultralytics on a generated dataset (CPU, 60 epochs, about 15 minutes). This checks the code path only; synthetic weights are not kept and no number from that run is a project result.
- Weights whose class names do not match our 6 classes (for example stock COCO weights) are rejected at load time and the backend falls back to the mock detector.
- Evaluation refuses to score the mock detector unless `--allow-mock` is passed.

## 9. Listing extraction and pricing rules
- The regex fallback is tested on an invented corpus (70 listings used while writing the rules, 25 held out; 88% all-fields-correct on the first blind run of the held-out set). Real OLX texts are expected to score lower.
- Ambiguous listings (price ranges, several prices per grade, two cities) return `null` instead of a guess.
- If the claimed quantity differs from the detected count beyond the tolerance, the whole-lot seller price is not compared with a single photo: verdict is `unknown` and the notes carry a per-pallet comparison.
- If the LLM call fails, the request still succeeds through the regex path, `meta.llm_provider` reports `none` and a note explains why. For evaluation of LLM extraction set `LLM_COOLDOWN=0` so silent fallbacks do not contaminate the numbers.

## 10. Frontend dev proxy, overlay and baseline details
- `npm run dev` calls same-origin `/api`, proxied by Vite to the backend; `VITE_API_URL` overrides it.
- The photo is capped at 70vh and the overlay is positioned from the measured image rectangle. Labels are hidden on tiny boxes and off by default above 40 detections.
- Baseline: photos are downscaled to 2048 px before upload and boxes mapped back; the cache key covers file hash, model, prompt, schema and resize settings; failed photos are skipped, listed and retried on the next run; token usage is recorded.

## 11. CI
- GitHub Actions runs backend, ml (light dependencies, no torch) and frontend tests on every push and pull request.

## 12. Multi-photo lots
- One request is one lot with 1..10 photos (`photos`; the old `photo` field still works). Totals, quantity mismatch and price are computed over the photos marked `included`, summed.
- Exact and near-duplicate photos (re-encoded or resized copies) are excluded automatically with a masked difference hash (`backend/app/dedup.py`, 3% threshold measured on synthetic stacks only). Plain dHash was rejected: flat backgrounds made re-encoded copies look more different than different stacks did.
- The same stack photographed from another angle is not detected automatically. Pallets look alike, so image matching is unreliable; the user decides with a per-photo switch and a note states the assumption.
- Switching calls `POST /api/reprice`: deterministic, no detection or LLM, strictly validated input, all prices recomputed from `prices.yaml`.
- Frontend: a thumbnail strip with one large overlay for the selected photo, so 1, 3 and 10 photos stay usable; the single-photo view is unchanged.

## 13. Findings from a literature and documentation check
- No published work or public dataset covers counting stacks of empty used pallets from the side; public pallet datasets show single or loaded pallets, so we do not pretrain on them.
- Inference uses class-agnostic NMS, so a pallet predicted as two classes is not counted twice.
- The Ultralytics version is pinned (8.4.247), because NMS defaults changed between versions.
- Planned comparison after the first real training run, one change at a time: baseline `imgsz=640`, `imgsz=960`, `single_cls=True`, `yolo11s`. If the one-class run counts clearly better, switch to detector + crop classifier (see entry 1).
- Grades are reported as visible-condition grades, not EPAL quality classes.

## 14. First model counts only
- The first real photos (oblique views of several mixed stacks) showed that type and grade are hard to see from typical angles; EPAL stamps are legible only at close range. The first model therefore has ONE class `pallet` and only counts. Classification comes later, possibly as a separate crop classifier on the detected boxes. The 6-class path keeps working (`prepare_dataset.py --classes six`). This narrows the proposal's "type and grade" for the first model; it is a deliberate change, not an omission.
- The backend detects the mode from the weights: the 6 class names -> `classified`; exactly one class -> `count_only`; other multi-class weights (for example COCO) are rejected. `meta.model_mode` and `/api/health` report it.
- Count-only lots are priced at a flat `unsorted_price` per pallet (placeholder until the expert sets it; mixed lots are traded this way). Without it a count-only server refuses to start.
- Counting rule, from the group member who trades pallets: count the FRONT ROW of stacks only; stacks behind are not labelled and not counted. A half-height front stack counts with its real number. Prefer framing without a back row; if unavoidable, leave it unlabelled consistently. Long receding rows of stacks stay out of the first dataset.
- Optional `counts.csv` (photo,count) holds the trader's on-site counts. It is a labelling check in `prepare_dataset.py` and a second ground truth in the evaluation, also for photos not labelled yet.
- Counting metrics are reported per stack size (<=10, 11-20, >20 pallets per photo).
- Frontend: in count-only mode the count is the main result, boxes are one neutral colour and numbered 1..N per photo (stack by stack, top to bottom) so the count can be checked by eye; number labels stay on by default up to 120 pallets.

## 15. Stacks and edge blocks (default model)
- From the group member who trades pallets: used pallets are stacked in nested pairs (one face-up, the next flipped and shifted). One box per pallet fails: the two boxes of a pair coincide and NMS halves the count. A general vision LLM asked to count such a photo answered 33 for a load of 50. The trader counts the blocks on one edge of a stack, one block per pallet; the default model follows this with two classes, `stack` and `block`.
- Counting is a pure server function (`backend/app/stacks.py`) shared with the evaluation: blocks are assigned to the stack box that contains their centre, and only the biggest vertical column (one edge) is counted, because a trained detector also finds the other edge and the middle blocks. A stack is counted by blocks when it has enough of them, large enough and spanning at least 60% of its height; otherwise it is estimated from a block-counted stack of the same photo; otherwise it is assumed full (`full_stack_size`, 20). A full stack is 20 in the yard and 25 in a truck, so the last case is flagged as an assumption.
- The user can correct any stack's count; `/api/reprice` re-prices from the corrected counts.
- Training and inference at 1280 px for this mode; the image size is stored with the weights.
- Open problem: from the short face of a stack only one edge block per nested pair is clearly visible (13 visible blocks on a stack of 25). Options under consideration: a separate label for "block standing for a pair", counting on another edge, or predicting the count from the stack crop.
- Synthetic CPU run (code-path check only): count MAE 0.23 against labels. No real photos have been used for training yet.

## 16. Synthetic training data (experiment)
- Manual labelling of blocks is slow, so we test whether renders can replace most of it. `ml/synth/` builds pallet stacks in Blender (nested pairs, yard and truck scenes, both stack orientations) and writes `stack` and `block` labels, exact per-stack counts and `counts.csv` automatically from the 3D scene, with occlusion handled.
- Tools: the scene generator was written with Claude Code. The parametric EUR pallet model (`ml/synth/assets/eur_pallet.py`) was generated with GPT-6 Astra through Codex and is used unchanged.
- First run, deliberately tiny (56 renders at 480x640 per model, 12 epochs on CPU), checked on four real photos with known counts. Without ever seeing a real photo the detector found both stacks in a truck photo and counted 54 pallets for a true 50 when only one edge band of blocks is counted; photos of stack rows and of a snowy yard with a back row failed (spurious stack boxes, blocks detected on every edge). Four photos are a sanity check, not a result.
- Predicting the count directly from a stack crop with a small regressor was off by 1-12 pallets per stack at this data size and is not pursued for now.
- Conclusion so far: renders can plausibly replace most block labelling but not real data. Plan: a larger render set at higher resolution, mixed with 30-50 real labelled photos, and a real held-out test set with trader counts.
- Known generator issues at the time of the first run: back-row distractor stacks were placed in front of the front row (fixed in code, not yet re-rendered), and fully hidden stacks still received a `stack` label.
- Second run: 361 renders (768x1024 and 960x1280), yard, snow and truck scenes, clutter, phone-like camera. Most stacks use a second pallet model, `ml/synth/assets/pallet_v2.py` (weathered wood, EPAL and ordinary block pallets), also generated with GPT-6 Astra through Codex and used unchanged. Evaluation photos are no longer used as backdrops or textures.
- Label design: labelling only the blocks of the nearest corner worked better than labelling every visible block (the detector then fires on every block, also on a truck bumper). A third class for stacks seen from the long side was recognised correctly but did not improve counts.
- Result of the second run (yolo11n, 13 epochs on CPU, renders only) is in entry 17. Inference above the training resolution, tiling, and a second pass on a crop of each stack all made counts worse.

## 17. Counting rule: layers of pairs
- Checked block by block on the trader's photos: a yard stack of 20 is one single pallet, 9 nested pairs and one single pallet (11 layers); a truck stack of 25 is 12 pairs and a single. From the short face or a corner the two blocks of a pair stand side by side at the same height; from the long face one block per pair is visible. The earlier description (entry 15: zigzag, "one column of blocks") was wrong, and so was its open problem: the half-visible view is the long face, not the short one.
- New rule in `backend/app/stacks.py`: the blocks of one edge are grouped into layers by height; the number of layers comes from the edge height divided by the typical layer step, so a missed block does not lose a layer. If pairs are visible, an inner layer counts 2 and the top and bottom layers count the blocks seen there (method `blocks`). If one block per layer is visible, the count is 2 x layers - 1 (method `pairs`, can be off by one, shown to the user). Blocks just below or above a stack box are adopted; stray blocks outside stacks are ignored.
- With the renders-only model and this rule, the four real photos give per stack (true in brackets): 19 (20); 20, 20, 18, 18 (20 each); 25, 27 (25, 25); 19, 20, 10 (20, 20, about 10). Total 196 for 200. The previous rule gave 169. On 75 synthetic validation stacks the mean error is 2.15 pallets, 68% within 2.
- Honest limits: the rule was designed while looking at these same four photos, so they are not an independent test. Remaining errors come from missed blocks, not from the rule. The renders stack pure pairs without the single pallet at the bottom, unlike the real stacks. A held-out set of real photos with trader counts is still required before any accuracy claim.
- Detector confidence: for a stack + block model the threshold is separate (`PALLET_BLOCK_CONF`, default 0.25). With the renders-only model, 0.25 / 0.30 / 0.35 give 196 / 189 / 175 on the four photos (true 200) and a mean error of 2.2 / 3.0 / 3.4 pallets on synthetic validation: a missed block costs a pallet, a stray false block is ignored by the layer rule.
- Longer training on the same renders (38 more epochs at 1024 px; mAP50 0.80 -> 0.83) did not help: synthetic count error stayed at 2.1-2.3 pallets, and on the real photos the model lost the fourth stack of a row and merged a half stack with the row behind it, with results that changed between the last and the best epoch. The 13-epoch model is kept. Conclusion: more epochs on the same renders are not the bottleneck; real labelled photos are.
- That experiment exposed a bug: a narrow false stack box estimated from another stack's height/width ratio got 106 pallets. The height estimate is now capped at 1.5 x the counted stack.
- The app was run end to end with the renders-only weights on the four photos (API and browser): same counts as the offline evaluation.

## 18. Nursayat — bilingual interface and testing tools
- I used OpenAI Codex to implement the Russian and English dictionaries, language switch, stack hints and Vitest coverage, and to run the project checks.
- Russian is the default. The browser remembers the selection. The client preserves server notes and explanations as received.
- I also used OpenAI Codex to add a Playwright scenario and a CI job that exercise FastAPI mock stacks and deterministic re-pricing with a generated PNG.
- I used OpenAI Codex to implement and test offline baseline grouping. We compare saved photo totals with annotated front-row counts. Mixed orientations are a separate group because the baseline has no per-stack assignment. Test fixtures are synthetic and provide no model accuracy evidence.

## 19. Stacks the camera cannot see
- A new photo from the trader (a small truck loaded to the roof, known counts 23, 23 and 15-16) was counted as 35 for a true 61-62: one stack of 23 stands behind another and only its top four layers are visible, so it was not found at all; the front stack seen from the long side lost one layer (13 for 15-16); the visible back stack was off by one (22).
- A hidden stack cannot be counted from the picture, so the UI got an "add a stack manually" button: the new stack starts at the biggest count of the photo and is priced through the existing `/api/reprice`. The trader knows such stacks from loading; the model does not guess them.
- Two more photos with trader counts arrived (one new: 20 + 20, counted exactly; one already used, with the half stack corrected from "about 10" to 12, counted 10). These go to the held-out list, not to training.


## 20. Third synthetic run, real labels and a third pallet asset
- The trader said the model still errs, so the generator was extended with Claude Code agents (Opus): stack layouts copied from the real stacks (single + pairs + single, pairs + single, base single + pairs), untidy tops, a view into the open back of a truck or a small van, close corner shots and long-side stacks. 300 images were rendered (576 labelled stacks, 8624 edge blocks). Rendering takes about 109 s per image per process on the 4-core cloud machine, so the run was stopped at 300 instead of 500.
- Nine of the trader's photos were labelled by an agent with the same edge design (stack boxes and the blocks of one edge) and checked against the trader's counts. Far stacks whose blocks could not be labelled are painted grey in the training copies so that they do not teach "no blocks here". The photos stay out of the repository; two photos with known counts (20 + 20 and the small truck) are held out and never used for training or labelling.
- Training moves to Google Colab (T4 GPU): the cloud machine has no GPU and a longer CPU run was killed by the time limit. Model `yolo11s`, 1280 px, 40 epochs on old and new renders plus the real photos repeated 12 times. Results will be added here after evaluation on the held-out photos.
- GPT-6 Astra (through Codex) produced a third pallet script, `ml/synth/assets/pallet_v3.py`: a 1200x1000 block pallet, wet and two-tone wood, mud, a broken board and a rotated block. The generator accepts it with `--pallet-source v3` (one pallet size per stack); no v3 images are rendered yet.
- Zero-shot baseline `gpt-4.1-mini` on five photos with known counts returned 7, 3, 3, 12 and 3 pallets for true 20, 80, 52, 40 and 26; the current stack and block model returned 19, 76, 49, 40 and 28. Five photos are too few for a conclusion; the larger held-out set is still being collected.

## 21. Docker files for a shared server
- The app will run next to another project on one small server (2 cores, 3.8 GB), so the containers get hard limits (1 CPU, 1.5 GB, low CPU weight, first to be stopped when memory runs out) and publish no ports; the server's reverse proxy reaches the nginx container, which serves the React build and forwards `/api/`. Images are built in GitHub Actions, not on the server. Weights and the LLM key are not in the images. Written with Claude Code; the limits came from a resource check of the server by a second Claude Code session.
- The memory peak was measured before choosing the limit: 0.95 GB on ordinary photos but 1.75 GB on four 48 MP photos. Photos longer than 4096 px are now shrunk before the model sees them (the model works at 1024-1280 px anyway; boxes are scaled back) and the allocator returns memory sooner; the same request now peaks at 1.3 GB. The images themselves have not been built yet: no Docker daemon was available in the development environment.

## 22. Result of the Colab training
- `yolo11s` at 1280 px, 40 epochs on a T4 (30 minutes): mAP50 0.85 on the validation renders. On the two held-out photos, counted through the real API: the 20 + 20 photo is exact with both models; in the small truck the long-side stack went from 13 to 15 (true 15-16) but the back stack from 22 to 21 (true 23), and the stack hidden behind it is still not counted, although seven of its blocks are now detected. Two photos are too few to call it better; more held-out photos are needed.
- On the photos used for training the new model gives 20, 20, 20, 19 for four stacks of 20 and 25, 25 in the truck, but these numbers are not evidence. It also got worse on one training photo (20, 18, 11 for a true 20, 20, 12; before 19, 20, 10).
- Memory with the new weights: 1.03 GB peak on ordinary photos (0.88 GB with the smaller model), inside the 1.5 GB limit.

## 23. A stack hidden behind another one
- With the new weights the model sees the top blocks of the stack hidden behind the front stack in the small truck. The rule now reads such a column as a hidden stack and gives it the count of the counted stack whose top is level with it (a truck is loaded to the same height). The photo goes from 36 to 57 for a true 61-62 (21, 15 and the hidden stack 21; the trader says 23, 15-16, 23). The other ten photos give the same numbers as before.
- This rule was written while looking at that photo, so the photo is no longer a fair test of the rule. The assumption (same height as the neighbour) is shown to the user as an estimate to check.

## 24. Real prices
- The trader gave the purchase prices: 2000 KZT for a 1200x800 pallet and 2300 KZT for a 1200x1000 pallet. The flat price was a placeholder (2200) until now.
- The model does not recognise the pallet size, so the app uses 2000 KZT for every pallet and the price of a 1200x1000 lot is understated by 300 KZT per pallet. A size choice in the interface is the next step; the per-grade table is still a placeholder and is not used by the current model.

## 25. Estimate for a whole truck or van
- The trader asked for the depth of a truck to be counted. Depth cannot be measured from a photo of the open back, so the interface got a choice with icons (no vehicle, truck, van): for a vehicle the pallets of the visible row are multiplied by the rows in depth and shown as an estimate with its price. Written with Claude Code.
- The default rows come from typical inner body lengths (trailer 13.6 m, van 3 m) and the pallet side lying along the body: 11 or 17 rows for a truck, 2 or 3 for a van. These are my arithmetic, not the trader's loading practice; the numbers are editable and still to be confirmed with him. Stacks added by hand or read as hidden are not multiplied.

## 26. Missed bottom and top layers
- On the deployed site the trader's snowy yard photo gave 47 for a true 52. The middle stack lost its bottom layer (on the ground, in snow), and in another photo a stack lost its top layer. In both cases the stack box was right and only the outer blocks were missing, so the rule now adds one single pallet when the box continues more than 1.4 layer steps below the lowest block or 1.3 above the top one.
- Result with the same weights: snowy yard 20, 20, 11 (true 20, 20, 12; the right stack is cut by the frame), four stacks 20, 20, 20, 20 (was 19 for the last). The two held-out photos are unchanged (40 of 40; 57 for 61-62: there the stack box itself ends above the missed layer, so the rule cannot help).
- The thresholds were chosen from the eleven photos we have (normal stacks measured up to 0.9 at the top and 0.7 at the bottom), which include the photos they fix. They need checking on new photos.

## 27. Pallet size and Russian explanations
- The trader buys 1200x800 pallets at 2000 KZT and 1200x1000 at 2300 KZT, and the model cannot tell them apart, so the user picks the size for the whole lot (120×80 by default). Both prices are in `prices.yaml` (`size_prices`, `default_size`); a table without them still works with the flat `unsorted_price`. The size changes only the price of pallets of unknown type and grade; a model that recognises the grade keeps its per-grade prices. Changing the size re-prices through `/api/reprice`, without new detection.
- The explanation and the notes came back in English even in the Russian interface. They are now fixed templates in both languages on the server (`lang` = `ru` or `en`, English by default so older clients see no change); the interface sends its language and fetches the texts again when it is switched. All numbers are still computed by code. With an LLM the model is asked to write the explanation in that language; this was not tried with a real provider. City names stay as the canonical English name in the API and are translated in the interface.
- One size for the whole lot is a simplification: a mixed lot of both sizes cannot be priced exactly; the trader can price it twice and compare. The Russian wording was written by us and still needs the trader's reading.
- Implemented with Claude Code.

## 28. Stacks cut off by the photo
- On the site the trader's snowy yard photo now gives 20, 20, 11 for a true 20, 20, 12. The trader pointed out the missing pallet: the base pallet of the right stack lies below the frame. It cannot be counted, and adding one automatically would be wrong for truck loads, which start with a pair.
- The interface now marks a stack whose box reaches the bottom edge of the photo and asks the user to check the number. Written with Claude Code; checked in the running app on that photo.

## 29. More vehicle sizes
- The trader also loads 5-tonne and 7-tonne trucks (older Mercedes medium trucks), so the vehicle choice now has five options: no vehicle, van, 5 tonnes, 7 tonnes, 20-tonne trailer. Default rows in depth for the two new ones (5 and 7; 6 and 9) are computed from assumed body lengths of 6.2 m and 7.5 m. These lengths are my assumption, not measured on his trucks; the numbers stay editable and need his confirmation.
- The trader then gave his usual loads: about 300 pallets on the 7-tonne truck and 200-250 on the 5-tonne one, with stacks not up to the roof. With stacks of 20 the default rows give 300 and 240, so the assumed lengths fit. The usual load is shown as a reference line.
- Later he added: a trailer holds at most 700 pallets of 1200x800, a van usually 100-150 and a long one (5-6 m) up to 200. The default rows give 700 for the trailer (28 stacks of 25) and 100 for the van (5 stacks of 20). Every vehicle now shows its usual load, and the estimate is highlighted when it is more than 10 % above the largest figure he named (200, 250, 320, 700).

## 30. A photo without pallets counted one pallet
- The trader uploaded a photo of a soldering iron on a desk and the site answered "1 pallet, 0 stacks". Cause: the model reported one false block and no stack, and for a photo with an empty stack list the code fell back to counting detections, which is right only for the older per-pallet model.
- For the stack model a photo now counts the sum of its stacks, so no stack means 0 pallets and the "no pallets detected" explanation; `/api/reprice` treats an empty stack list the same way. A lone block is not a pallet: fewer than four blocks outside any stack were already ignored by the counting rule, this fallback bypassed it.
- Not solved: the training data has few pictures without pallets, so false blocks and false stacks on unrelated photos are still possible; background pictures should be added to the next training run. Found by the trader on the live site; fixed with Claude Code, with a regression test.

## 31. About window with a demo video
- Nurkassym supplied a 40-second demo video of the app. It is shown in an "About" window opened from the header, not on the main screen, with a short description. The file was compressed from 31 MB to 3.4 MB (1280x720, H.264) and is not downloaded until the user presses play.
- The video replays the interface with manually selected stacks and example prices (it says so on screen), so the window states that its numbers are examples. The window and the compression were done with Claude Code; how the video itself was produced is not recorded here.

## 32. Fourth synthetic run and pallet-free images
- A fourth render was made for the cases the current model gets wrong on the trader's photos: stack bases buried in snow or in deep shadow, rows seen at an angle with small far stacks, and vans where a lower stack hides the bottom of the one behind. 181 images (158 train / 23 valid, 374 stacks, 5625 edge blocks), 68 % of them with the third pallet asset, in about 74 minutes on four CPU cores.
- After the "1 pallet on a photo without pallets" case (entry 30), 44 images with no pallets and empty label files were added: yards, empty truck bodies, and a desk with small wooden blocks and tools.
- Generator changes for this run only (`--mix v4`): a stack box hidden at the bottom by another object is extended to the floor; boxes are tighter (about 1.5 px); on a tie the corner nearest the camera is labelled. Risk noted: with the missed-bottom-layer rule (entry 26) a longer box may add one pallet where the bottom is hidden; this has to be checked on the real photos after training.
- New training archive: 884 train / 110 valid images (runs 2, 3, 4, the negatives, and the same 9 real photos repeated 12 times; the two held-out photos are not in it). It is NOT trained yet; nothing here is a result. Known weak points seen in the samples: the rendered snow is a flat surface, and some negatives are nearly empty frames. Renders and archive made with Claude Code.

## 33. Top pallet lying askew
- On the live site a yard photo of one stack of 20 was counted as 19. The model had found all 20 edge blocks, but the stack box ended below the top pallet, which lies askew, and its block was 1.6 block heights above the box, over the 1.2 limit for joining a stack. It was shown as "outside the chosen edge" and not counted.
- New rule: a block one layer step (0.6 to 1.5 steps) beyond the end block of a stack, in line with it and of similar size, joins that stack. It adds one layer only, and never takes blocks from a column of four or more loose blocks, because that is a stack standing behind (entry 23). Without these two limits the first version merged the hidden stack of the van photo into the front stack (57 fell to 42).
- Checked on a copy of the photo cut from the trader's screenshot (the original was not available here): 18 before, 20 after; the live site gave 19 on the full photo. On the eleven earlier photos one more changed, 19 to 20 for a true 20; the rest, including both held-out photos, are the same. The rule was written while looking at this photo, so it is not an independent test. Written with Claude Code, with two regression tests.

## 34. Second Colab training: not used
- The model was trained again on the larger archive of entry 32 (884 train / 110 valid images, yolo11s, 1280 px, 50 epochs, 2804 s on a Colab T4). On the rendered validation images it is slightly better than the production model: best mAP50 0.855 (epoch 35), last epoch 0.845, against 0.850 / 0.843.
- On real photos it is worse, so the production weights were NOT replaced. Both models were run through the same API and counting rule (true count: production model / new model): held-out yard 20+20: 40 / 39; held-out van, 61-62: 57 / 38 (the hidden stack is no longer found); held-out truck bed 13+12 (new, see below): 25 / 25; four stacks of 20: 80 / 78; two stacks of 25 in a trailer: 50 / 50; snowy yard 52: 51 / 51; single stack of 20: 20 / 20; stack of 26: 27 / 27. On a low-quality copy of a stack of 20 the new model added a false second stack (47), and on a picture without pallets it drew a stack box with no blocks, which the rule counts as a full stack of 20; the production model answers 20 and 0 there.
- Lesson: a higher score on synthetic validation images did not mean better counting on real photos. The validation set contains only renders, so it cannot be used to choose between models; the comparison on real photos is what decided. Likely causes, not verified: the fourth run changed how stack boxes are drawn (tighter, extended to the floor), which disagrees with the earlier runs and the real labels, and the pallet-free images did not prevent a false stack.
- A third held-out photo was added: a truck bed with two stacks, 13 and 12 pallets. The trader first said 26, then recounted: 25. The production model gives 13 and 12 on the original file and 26 on a screenshot of the same photo, so low-quality copies can change the count by one. A stack box without any block is still counted as a full stack; this is a known weakness of the rule. Comparison run with Claude Code.

## 35. Photos without pallets: measured and fixed in the rule
- Measured on 115 real photos without pallets (sample images from public computer-vision repositories: streets, rooms, animals, buildings, textures; few wooden objects, so yards without pallets may behave worse). Before this change the production model with the counting rule reported pallets on 6 of 115 (5.2 %), always exactly 20: the model drew a stack box on facade windows, arches, grass or gravel, with no block or one stray block inside, and the rule assumed a full stack. The rejected second model (entry 34): 13 of 115.
- Rule change: a stack that cannot be counted by its blocks and has no counted stack next to it is assumed to be a full stack only if it holds at least three blocks. With fewer it is not counted, and a note asks the user to check and enter the number by hand. Result on the same 115 photos: 0 of 115 for the production model. The counts on the fourteen real pallet photos, including the three held-out ones, did not change.
- Cost: a real stack photographed from so far that fewer than three blocks are found is now shown as 0 with a note instead of a guess of 20. Stray blocks are still drawn on 27 of the 115 photos, they are just not counted. Measurement and change made with Claude Code.

## 36. Frames that cover the base pallet, and small photos
- The trader noticed that the frame of a stack often ends above the pallet the stack stands on, and read it as "the base pallet is not counted". In most cases the block of that pallet was counted (blocks just outside the model's box join the stack), only the frame drawn was the model's original box. The frame returned by the API is now grown over every block that was counted, so what is drawn matches what is counted. Counts did not change.
- Checked whether accepting low-confidence blocks would recover missed base pallets (the two-threshold idea of ByteTrack, arXiv 2110.06864). With the block threshold lowered from 0.25 to 0.08 on the fourteen photos, nothing known to be wrong became right, and two results became wrong (a stack of 20 counted 21; the van photo fell from 57 to 47). Not adopted.
- The van photo was recounted on an enlarged view: the left stack shows eleven rows of blocks, ten pairs and a single at the bottom, which is 21, the model's answer. The trader's 23 was given from memory, so this photo may be 59-60 in truth, not 61-62; to be confirmed by him.
- Photo size was measured on seven photos with known counts, each shrunk to 1600, 1000 and 700 px on the long side: at 1600 px every count equals the full-size result; at 1000 px three of the seven photos are off by one or two pallets. The same effect showed on the live site, where a screenshot of a photo gave 26 and the original 25 (true 25). The interface now warns when the long side is below 1500 px and asks for the original. Research and measurements done with Claude Code.
