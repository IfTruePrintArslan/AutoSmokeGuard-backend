# Number-plate reading for smoking vehicles — design

Date: 2026-12-01. Status: for owner approval (builder check done; owner answered demo media and admin search).
Repos: backend (most of the work), frontend (results UI), umbrella (API_CONTRACT.md, user docs). Phase 3 document updated afterwards.

## 1. Intent

The Phase 1 SRS and Phase 2 SDS (title "Intelligent Vehicle Smoke Monitoring & Challan System") committed the project to number-plate recognition, and in real enforcement a smoking vehicle is always identified by its plate. Today AutoSmokeGuard finds smoking vehicles but never looks at their plates, and the Phase 3 document says plate recognition was "deferred". The owner wants it built.

Success: for every vehicle the analysis confirms as smoking, the app finds the plate, reads it when it is legible, and shows the reading with the plate image and a confidence in the results screen and the PDF report. When the plate can't be read, the app says so plainly instead of guessing. An officer can correct a reading before acting on it.

This is part 1 (approach A: off-the-shelf models). Part 2 — fine-tuning the reader on Pakistani plates — follows once a dataset is chosen (search running in parallel); part 1 must leave a drop-in slot for the fine-tuned model.

## 2. Goals

1. Plate detection + reading for every **confirmed smoking** vehicle (images and videos).
2. Multi-frame reading in video: read the plate on several appearances of the same tracked vehicle and combine them into one result.
3. Pakistani-format awareness: normalise and sanity-check readings against common Pakistani formats and fix positional OCR confusions.
4. Per-vehicle result: plate text, confidence, status, plate image — in the API, the results screen and the PDF.
5. Officer correction: the analysis owner (or an admin) can correct the plate text; the machine reading is kept for audit; the PDF shows which it is.
6. History search by plate text (find repeat offenders).
7. Admin setting to switch plate reading on/off and set its confidence threshold.
8. Works offline: model files ship in the repo, nothing downloads at runtime.
9. Never breaks the app: if the plate runtime or model files are missing, plate reading reports "unavailable" and the smoke analysis completes normally.
10. Honest evaluation numbers on Pakistani plates, written into the docs.

## 3. Non-goals

- Issuing challans, looking up owners in an excise/registration database, e-mail/SMS alerts.
- Plate blurring/redaction (the removed Upload switch stays removed).
- Reading plates of clean (non-smoking) vehicles.
- Reading Urdu or decorative text on plates; province names are stripped.
- Live camera streams.
- Fine-tuning (part 2).

## 4. Anti-goals (would be a failure even if it "works")

- A guessed plate shown as fact: every reading must carry its confidence/status, and low-confidence readings must look different.
- Breaking or noticeably slowing the core analysis: the self-test NFRs (image < 10 s, video ≥ 5 fps on CPU) must still pass.
- Runtime model downloads, or install failure on any currently supported platform (the backend must still install on an Intel Mac / Python 3.14, where onnxruntime has no wheel — plate reading is just unavailable there).
- Plate text in logs (plates are personal data; existing log redaction rules apply).

## 5. Constraints

- Backend: Django 6, Python 3.12/3.13 in CI (Ubuntu + Windows), 3.12 in Docker (python:3.12-slim, Debian bookworm), 3.14 locally. CPU only.
- Existing ML deps: torch 2.14, ultralytics 8.4.157, opencv-python 5.0.0.93 (do **not** add opencv-python-headless — both ship `cv2`).
- Existing patterns to follow: ml_assets/ for committed weights (`.gitignore` whitelist), `ASG_ML_ASSETS` override, SystemSetting singleton + `as_snapshot()`, signed media URLs for any served file, `fake_mlcore` / `StubAnalyzer` test stubs, launcher `phase_ml_assets`, contract guard on umbrella `API_CONTRACT.md`.
- Pipeline facts: frames are processed at source resolution; YOLO11n vehicle boxes per sampled frame; tracking assigns track ids; smoke confirmation (persistence) is decided after the frame loop; vehicle crops are cut from the *enhanced* (bilateral + CLAHE) frame. Sample and real fixture footage is 640×480 or smaller — most plates there are too small to read.
- Licences: models MIT; record them in THIRD_PARTY_NOTICES.

## 6. Approaches considered

- **A. Off-the-shelf ONNX plate detector + plate OCR (chosen by owner).** open-image-models YOLOv9 plate detector and fast-plate-ocr `cct-s-v2-global`, both MIT, ~13 MB, CPU. Not trained on Pakistani plates → some character errors until part 2. Needs onnxruntime (no cp314 wheel on Intel Mac → feature unavailable there).
- **B. A + fine-tune on Pakistani plates.** Better accuracy; needs text-labelled Pakistani plates. Owner chose to do this as part 2.
- **C. PyTorch-only (HF YOLO plate weights + EasyOCR).** No new runtime, but general-purpose OCR, heavier (~90 MB), slower, EasyOCR unreleased since 2024, unclear weight licences. Rejected.

## 7. Design decisions (owner-confirmed or my calls, marked)

### 7.1 Models and runtime
- Detector: open-image-models `yolo-v9-t-512-license-plate-end2end` ONNX. OCR: fast-plate-ocr `cct-s-v2-global-model` ONNX + its `plate_config.yaml`. Both committed under `backend/ml_assets/anpr/`, each pinned by sha256 in mlcore config; loaded by explicit path (`ASG_ML_ASSETS` still overrides the root).
- *My call:* the runtime adds **only `onnxruntime`** to requirements, with an environment marker so the install is skipped (not failed) on platforms without a wheel. mlcore gets thin wrappers that run the two ONNX models directly (pre/post-processing driven by the model's own config). The libraries themselves are not runtime dependencies (they pull opencv-python-headless and download to a fixed cache). Correctness of the wrappers is pinned by golden tests: outputs recorded once with the reference libraries on fixture crops, committed, and compared in CI.
- Part 2 slot: the OCR model path/config/sha come from config so a fine-tuned ONNX + config can replace the stock one without code changes.

### 7.2 Where it runs in the pipeline (my call)
- During the frame loop, for each tracked vehicle keep a small bounded set (e.g. up to 4) of **raw, un-enhanced** vehicle crops, preferring the largest/sharpest appearances. Memory stays bounded per track.
- After the persistence decision, for each vehicle (track) that **ends up with a smoke region in the stored result** — i.e. every vehicle the UI and PDF show with a severity, which today includes tracks that failed the persistence rule when another track passed it (`pipeline.py:634`) — run the plate detector on its stored crops, OCR each plate crop, and combine the readings (agreement across frames, character confidences, and Pakistani-format plausibility) into one result. *My call:* follow the existing flagging rather than change the core smoke behaviour, so a severity badge never sits next to "not read". Vehicles with no smoke region are never read.
- Single images: the same path with one appearance.
- Plate crop of the best reading saved as an artifact (upscaled for legibility), served through the existing signed media URLs.
- Progress reporting gets a plate stage without breaking the existing progress checkpoints the self-test asserts.

### 7.3 Pakistani formats (my call)
- Normalise: uppercase, strip non-alphanumerics, drop province/decorative words (PUNJAB, SINDH, ICT, ISLAMABAD, KP, GOVT, …).
- Plausibility pattern roughly `^[A-Z]{2,4}\d{1,4}(\d{2})?$` (letters then digits, optional 2-digit year), used as a score, not a hard filter (personalised plates exist since 2024–25).
- Position-aware fixes for O/0, I/1, B/8, S/5, Z/2 (letters in the letter part, digits in the digit part).
- Display with the conventional hyphen (e.g. `LEA-1234`).
- *My call:* the small 2-digit registration year printed on Punjab/Sindh plates is **not** part of the plate identity. `plate_text` holds the letters + main digits (what is combined across frames and searched); a year, when read consistently, goes in a separate optional `plate_year` field. Part 2's training labels follow the same rule.

### 7.4 Per-vehicle result
*My call (builder check found `DetectedVehicle` is one row per detection per sampled frame — a truck seen in 30 frames is 30 rows — and track ids are discarded at `pipeline.py:561`):* add a per-vehicle model, **`IdentifiedVehicle`** (one row per tracked vehicle per analysis; new migration), and give `DetectedVehicle` a nullable FK to it (null for analyses made before this change). The plate result lives on `IdentifiedVehicle`, so it is read, stored, corrected and counted once per physical vehicle:
- `track_index`, `vehicle_type`, `representative_detection` (FK to the detection whose crop is shown).
- `plate_status`: `read` (confidence ≥ threshold), `uncertain` (text found, below threshold), `unreadable` (plate found, no usable text), `not_found` (no plate on the vehicle), `skipped` (no smoke on this vehicle, or plate reading off/unavailable — with the reason in the analysis result).
- `plate_text_auto`, `plate_year`, `plate_confidence`, `plate_box` (coordinate frame is the builder's choice, documented), `plate_image_path`, `frames_read` (how many appearances contributed).
- `plate_text` (current value = auto unless corrected), `plate_source` (`auto` | `officer`), `plate_corrected_by`, `plate_corrected_at`.
- The analysis result records whether plate reading ran, and if not, why (setting off / runtime unavailable / model file missing or failed checksum), plus counts per status (per vehicle, not per detection).

### 7.5 Officer correction
- API: `PATCH /api/analysis/{analysis_id}/identified-vehicles/{id}/plate` with `{plate_text}` (normalised and length-checked server-side; empty string clears back to the machine reading). Allowed for the analysis owner and admins.
- Sets `plate_source = officer`, keeps `plate_text_auto`. The existing PDF becomes stale: the report status / UI must offer regeneration, and the next PDF shows the corrected value marked "corrected by officer".

### 7.6 Settings
- SystemSetting: `plate_reading_enabled` (default on), `plate_confidence_threshold` (default set from the evaluation in §8, bounds in rules.py), both in `as_snapshot()` so each run records what it used. Shown on the admin Settings page; Django admin follows the shared validation.

### 7.7 API and contract
- AnalysisDetail gains `identified_vehicles[]`: `{id, track_index, vehicle_type, detections (count), crop (signed URL), plate: {text, text_auto, year, status, confidence, source, image (signed URL or null), corrected_at}}`, plus the plate-run status/reason and per-status counts. DetectedVehicleSerializer gains `identified_vehicle_id` (nullable).
- History filter: `plate` (case-insensitive contains, on the normalised text). *Owner decision:* for admins the plate search covers **every user's** analyses (to spot repeat offenders, as an enforcement authority would); normal users still search only their own. This widens the history endpoint for admins only when the `plate` filter is used — the default history listing stays own-analyses for everyone. Results from other users show the owner's username.
- Umbrella `API_CONTRACT.md` updated (vehicle example + PATCH endpoint + history filter) so the contract guard passes; `manage.py spectacular --fail-on-warn` stays clean.

### 7.8 PDF report
- Detections table gains a "Plate" column showing the plate of the vehicle each detection belongs to (text + status marker: auto-read, uncertain, corrected by officer, unreadable/not found).
- New "Identified vehicles" section, one entry per `IdentifiedVehicle` with smoke: plate image, plate text, status and confidence, and the vehicle crop (capped, e.g. 50 vehicles).
- A one-line note that automatic readings must be verified before enforcement.

### 7.9 Frontend
- AnalysisPage: a new "Identified vehicles" list above the detections table, one entry per smoking vehicle: vehicle crop, plate image, plate text and status chip (uncertain readings visibly different), and an inline edit field (no modal) to correct it; saving shows a "regenerate report" prompt. The detections table gains a read-only "Plate" column.
- HistoryPage: plate search field wired to the new filter.
- Admin Settings page: the two new settings.
- Plate unavailable/off: a short note on the results page explaining why plates are empty.

### 7.10 Launcher, Docker, CI
- Launcher `phase_ml_assets` verifies the anpr files (present + sha256) and reports plate reading available/unavailable; `--skip-ml` keeps skipping only the asset phase.
- Docker image includes the files (existing `COPY . .`) and onnxruntime.
- CI installs onnxruntime and runs real ONNX inference tests on committed CC0 plate fixtures.
- Self-test: adds a plate check that runs if the runtime is available (must not fail just because synthetic samples have no legible plates).

### 7.11 Demo media (owner decision: find real media online)
- Search freely licensed sources (Roboflow Universe, Kaggle, Wikimedia Commons, Pexels/Pixabay, Zenodo) for a photo or video of a vehicle **visibly emitting smoke with a legible plate**, preferably Pakistani. Licence must allow use in the repo and the defence; record source + licence next to the file.
- Add it as an in-app demo sample (and, if it runs fast enough, a self-test fixture expecting smoke + a read plate).
- If no real smoking vehicle with a legible plate can be found: fall back to a real, freely licensed photo of a Pakistani vehicle with a clear plate plus synthetic exhaust smoke, made the same way the existing samples were, and label it honestly (real plate, synthetic smoke). Tell the owner which one was used.

## 8. Evaluation (part 1)
- Script under `mlcore/training/` that scores (a) plate detection recall/precision on box-labelled Pakistani sets (CC0 Kaggle sets), (b) OCR exact-match and character accuracy on a text-labelled Pakistani set, (c) end-to-end time per vehicle on CPU.
- Text-labelled set found: **P-LPCD** (Zenodo doi:10.5281/zenodo.17182320; 650 real Punjab plate crops, mostly 2-row motorcycle plates, character-level boxes from which the text is rebuilt; ~470 unique plates; shipped split leaks — re-split by plate string). Licence is CC BY 4.0 on Zenodo but CC BY-NC 4.0 in its README: use for evaluation/training only, **never commit its images**; a script downloads it. Part 1 freezes a plate-disjoint held-out slice of it (file list + hash committed) as the OCR test set; it is Punjab-only, so the docs must say so.
- Pick the default confidence threshold from (b); write the numbers (and their limits) into the backend README / docs/REAL_DATA_EVALUATION.md. Test images never used for any tuning in part 2.
- *My call:* the held-out test split is frozen before any part-2 training, and part 2 may never train on it. If the stock reader's results on it are too weak to set a meaningful threshold, the threshold ships as a documented provisional default — numbers are reported as measured, never estimated.

## 9. Docs
- Backend README (ML section, THIRD_PARTY_NOTICES), umbrella USER_MANUAL (plate column, correction, limits), README features, TRACEABILITY (SRS/SDS plate recognition → built), API_CONTRACT.md.
- Phase 3 document: Section 2.4 row 5 rewritten (plate recognition built), new Sprint 10 story (US-22) and Gantt bar, revision history.

## 10. Left to the builder
- Exact crop-selection heuristic, how many crops per track, the reading-combination rule, upscale factor, plate box coordinate frame.
- Wrapper internals, golden-test fixture count, PDF layout details, chip styling (follow existing frontend tokens).
- Splitting the work into PRs (one branch per PR, merge commit) across backend → umbrella contract → frontend → docs.
