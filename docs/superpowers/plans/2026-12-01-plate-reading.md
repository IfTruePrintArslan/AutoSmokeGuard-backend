# Number-Plate Reading (Part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For every vehicle AutoSmokeGuard flags with smoke, find and read its number plate, store it once per physical vehicle, show it (with plate image, confidence and status) in the API, results screen and PDF, let an officer correct it, and let admins search plates across all users.

**Architecture:** A new `mlcore/plates/` package runs two committed MIT ONNX models (open-image-models YOLOv9 plate detector, fast-plate-ocr `cct-s-v2-global`) through thin onnxruntime wrappers. The pipeline keeps a few raw crops per tracked vehicle, reads plates after the persistence decision only for vehicles that end up with smoke, and emits `identified_vehicles` + `plate_run` in its result. The worker persists a new `IdentifiedVehicle` model; API, PDF and SPA read from it.

**Tech Stack:** Python 3.12–3.14, Django 6 / DRF, onnxruntime 1.32, numpy, opencv-python 5.0 (existing), ReportLab, React 19 / RTK / Vitest, PostgreSQL 16.

**Spec:** `/private/tmp/claude-501/-Users-arslan-Desktop-FYP/d25eee65-12ea-45b1-8201-0c7740d61a02/scratchpad/specs/2026-12-01-plate-reading-design.md` (committed with PR 1 as `backend/docs/superpowers/specs/2026-12-01-plate-reading-design.md`; this plan as `backend/docs/superpowers/plans/2026-12-01-plate-reading.md`).

## Global Constraints

- Runtime dependency added: **only** `onnxruntime==1.32.0`, with marker `; not (sys_platform == "darwin" and platform_machine == "x86_64")`. Never add `opencv-python-headless`, `fast-plate-ocr` or `open-image-models` to runtime requirements.
- Model files committed under `backend/ml_assets/anpr/` (whitelisted in `backend/.gitignore`), loaded by explicit path, each pinned by sha256 in `mlcore/config.py`. No runtime downloads.
- Plate reading must never fail an analysis: any plate-stage problem → `plate_run.status` `unavailable` or `failed` with a reason; smoke results unchanged.
- Self-test NFRs still pass: image < 10 s, video ≥ 5 fps on CPU; existing progress checkpoints 5/15/40/75/90/100 still reported.
- Plate status strings exactly: `read`, `uncertain`, `unreadable`, `not_found`, `skipped`. Plate-run status strings exactly: `ran`, `off`, `unavailable`, `failed`.
- `plate_text` = normalised core (A–Z, 0–9, no separators, no 2-digit registration year), 2–10 chars. Year in `plate_year`. Display form hyphenated (`LEA-1234`).
- Plate text is never written to logs.
- Default `plate_confidence_threshold` 0.70 (provisional until Task 7 measures it), bounds 0.30–0.99; `plate_reading_enabled` default `True`.
- Git: one branch per PR, merge commit, CI green before merge, no AI attribution in commits/PRs. Coding agents never commit; Nova does git. Never `git stash`.
- Tests run on PostgreSQL: `DATABASE_URL=postgresql://asg:asg-local-dev@127.0.0.1:5432/autosmokeguard ASG_TEST_DB_NAME=test_asg_<task>`.
- P-LPCD images are never committed (licence conflict CC BY vs CC BY-NC); only file lists/hashes.

## Review Focus

1. Analyses created before this change (no `IdentifiedVehicle` rows, `identified_vehicle` null): API, results page and PDF must render with plates shown as "—", no errors. → tests in Tasks 5, 6, 9.
2. Plate runtime missing / model checksum mismatch / plate stage exception: analysis completes `done`, smoke results identical, `plate_run` explains why, UI shows the note. → tests in Tasks 3, 9.
3. Officer correction input: lowercase, spaces, hyphens, Urdu/non-Latin chars, > 10 chars, punctuation only, empty string (→ revert to auto). → tests in Task 5.
4. Plate search input: hyphenated `LEA-1234` matches stored `LEA1234`; lowercase; partial `LE`; admin sees other users' analyses only when `plate` is given; normal user never does. → tests in Task 5.
5. Busy video (many tracks, long clip): crop bank memory bounded (≤ 4 crops per track, crops only for tracks seen with smoke response), cancel honoured during the plate stage, vehicle with smoke but plate never visible → `not_found`. → tests in Task 3.

---

## PR 1 — backend `feat/plate-reader-core` (Tasks 1–3)

Branch from backend `origin/main` **after** the `--skip-ml` fix PR (branch `fix/setup-steps-no-worker-bootstrap`) has merged.

### Task 1: Pakistani plate text rules and multi-frame combination

**Files:**
- Create: `backend/mlcore/plates/__init__.py`, `backend/mlcore/plates/formats.py`, `backend/mlcore/plates/combine.py`
- Test: `backend/tests/test_plate_formats.py`

**Interfaces:**
- Produces (`formats.py`):
  - `normalise(raw: str) -> str` — uppercase, keep A–Z0–9 only, drop words `PUNJAB, SINDH, ICT, ISLAMABAD, KP, KPK, BALOCHISTAN, GOVT, PAKISTAN` (whole-token match before stripping separators).
  - `split_year(text: str) -> tuple[str, str | None]` — returns `(core, year)`; handles `LLL YY [L] DDDD` (2-row bikes: `LEM16A6660` → `("LEMA6660", "16")`), trailing year when digit run > 4 (`LEA123407` → `("LEA1234", "07")`), leading year (`07LEA1234` → `("LEA1234", "07")`); otherwise `(text, None)`.
  - `fix_confusions(core: str) -> str` — in the leading letter block map `0→O 1→I 8→B 5→S 2→Z`; in the trailing digit block map `O→0 I→1 B→8 S→5 Z→2`.
  - `plausibility(core: str) -> float` — 1.0 if matches `^[A-Z]{2,4}\d{1,4}$`, 0.5 if `^[A-Z0-9]{2,10}$` with ≥1 letter and ≥1 digit, else 0.0.
  - `display(core: str) -> str` — hyphen between letter block and digit block when the pattern matches, else the core unchanged.
- Produces (`combine.py`):
  - `@dataclass(frozen=True) FrameReading: raw_text: str; char_confidences: tuple[float, ...]; plate_area: int`
  - `@dataclass(frozen=True) CombinedPlate: text: str; year: str | None; confidence: float; frames_read: int; best_index: int | None`
  - `combine(readings: Sequence[FrameReading]) -> CombinedPlate` — normalise → split_year → fix_confusions each reading; group by core text; score each group = Σ(mean char confidence × (0.5 + 0.5 × plausibility)); winner = highest score (ties → larger total plate_area); `confidence` = mean of the winner group's mean char confidences × (0.5 + 0.5 × plausibility); `year` = most common non-None year in the winner group; `best_index` = index of the winner reading with the highest mean char confidence; empty or all-empty cores → `CombinedPlate("", None, 0.0, 0, None)`.

- [ ] **Step 1: Write failing tests** in `tests/test_plate_formats.py`:
  - `test_normalise_strips_separators_and_province_words`: `normalise("lea-1234 PUNJAB") == "LEA1234"`; `normalise("ICT  AB 123") == "AB123"`; `normalise("ابc-12") == "C12"` (non-Latin dropped).
  - `test_split_year_variants`: the three examples above plus `split_year("ABC123") == ("ABC123", None)`.
  - `test_fix_confusions_is_positional`: `fix_confusions("1EA12O4") == "IEA1204"`; `fix_confusions("LEB8888") == "LEB8888"`.
  - `test_plausibility_scores`: `"LEA1234"→1.0`, `"A1B2C3"→0.5`, `"ABCDEFG"→0.0`.
  - `test_display_hyphenates_standard_plates`: `display("LEA1234") == "LEA-1234"`, `display("A1B2") == "A1B2"`.
  - `test_combine_majority_beats_single_confident_misread`: 3 readings `LEA1234` (conf 0.7) vs 1 reading `LEA1284` (conf 0.9) → text `LEA1234`, frames_read 3.
  - `test_combine_empty_returns_unread`: `combine([]).text == ""` and `.best_index is None`.
  - `test_combine_year_kept_separately`: readings `LEM16A6660`, `LEMA6660` → text `LEMA6660`, year `"16"`, frames_read 2.
- [ ] **Step 2:** Run `.venv/bin/python -m pytest tests/test_plate_formats.py -v` → FAIL (module not found).
- [ ] **Step 3:** Implement `formats.py` and `combine.py` with the signatures above (pure Python, no numpy/cv2 imports so they load without the ML stack).
- [ ] **Step 4:** Re-run → PASS.

### Task 2: ONNX plate detector + OCR wrappers, committed models, runtime status, launcher check

**Files:**
- Create: `backend/mlcore/plates/runtime.py`, `backend/mlcore/plates/detector.py`, `backend/mlcore/plates/ocr.py`
- Create: `backend/ml_assets/anpr/yolo-v9-t-512-license-plate-end2end.onnx`, `backend/ml_assets/anpr/cct_s_v2_global.onnx`, `backend/ml_assets/anpr/cct_s_v2_global_plate_config.yaml`, `backend/ml_assets/anpr/SOURCE.md` (URLs, versions, sha256, MIT licence text)
- Create: `backend/tests/fixtures/plates/` (synthetic plate images rendered by `tests/fixtures/plates/make_fixtures.py` with `cv2.putText`, plus `golden.json`)
- Modify: `backend/mlcore/config.py` (paths + sha256 constants + MLConfig fields), `backend/requirements.txt`, `backend/.gitignore` (whitelist `ml_assets/anpr/*`), `backend/THIRD_PARTY_NOTICES.md` (create if absent), `backend/tools/dev_runner.py` (`phase_ml_assets` reports plate availability), `backend/README.md` (ML section)
- Test: `backend/tests/test_plate_runtime.py`

**Interfaces:**
- Produces (`config.py`): constants `PLATE_DETECTOR_WEIGHTS`, `PLATE_OCR_WEIGHTS`, `PLATE_OCR_CONFIG` (Paths under `ML_ASSETS_DIR / "anpr"`), `PLATE_ASSET_SHA256: dict[str, str]`; `MLConfig` fields `plate_enabled: bool = True`, `plate_confidence_threshold: float = 0.70`, `plate_det_conf: float = 0.40`, `plate_crops_per_track: int = 4`.
- Produces (`runtime.py`): `@dataclass(frozen=True) PlateRuntimeStatus: available: bool; reason: str` and `plate_runtime_status(cfg: MLConfig) -> PlateRuntimeStatus` — reasons exactly `"onnxruntime is not installed"`, `"model file missing: <name>"`, `"model checksum mismatch: <name>"`, `""` when available. Checksums computed once per process (cache).
- Produces (`detector.py`): `class PlateDetector(model_path: Path, conf_threshold: float = 0.40)`; `detect(image_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]` (x1, y1, x2, y2, score in input-image pixels, sorted by score desc).
- Produces (`ocr.py`): `class PlateOCR(model_path: Path, config_path: Path)`; `read_many(plates_bgr: Sequence[np.ndarray]) -> list[tuple[str, tuple[float, ...]]]` (raw text without pad `_`, per-character confidences).
- Both wrappers create one `onnxruntime.InferenceSession` (CPUExecutionProvider, `intra_op_num_threads` from existing torch thread setting if any) lazily and are safe to call from the worker threads (guarded by the existing `_INFERENCE_LOCK` at call sites in Task 3).

- [ ] **Step 1:** Download the three model files from the fast-plate-ocr `arg-plates` release and open-image-models `assets` release with `curl -L` (python urllib fails SSL here), record sha256 in `SOURCE.md` and `config.py`.
- [ ] **Step 2:** In a throwaway venv in the scratchpad (not the project venv), `pip install "fast-plate-ocr[onnx]==1.1.0" "open-image-models==0.6.0"`; run `make_fixtures.py` to render 8 synthetic plates (`LEA-1234`, `ABC-123`, `AB-1234`, `LEM 16 A / 6660` 2-row, etc.) plus 2 fixture scenes (plate pasted on a vehicle-sized grey canvas); record the reference libraries' detector boxes and OCR outputs into `golden.json`.
- [ ] **Step 3: Write failing tests** in `tests/test_plate_runtime.py`:
  - `test_status_reports_missing_runtime` (monkeypatch import of `onnxruntime` to fail) → `available is False`, reason `"onnxruntime is not installed"`.
  - `test_status_reports_missing_and_corrupt_model` (point `ASG_ML_ASSETS` at a tmp dir; then a copy with one byte changed) → exact reasons above.
  - `test_detector_matches_reference_boxes` → every golden box matched with IoU ≥ 0.9 and |score Δ| ≤ 0.02. (`pytest.importorskip("onnxruntime")`)
  - `test_ocr_matches_reference_text` → identical text and per-char confidence Δ ≤ 0.01 for every golden plate.
  - `test_wrappers_do_not_import_torch` → subprocess `python -c "import mlcore.plates.ocr, mlcore.plates.detector, sys; print('torch' in sys.modules)"` prints `False`.
- [ ] **Step 4:** Run → FAIL. Implement `runtime.py`, `detector.py`, `ocr.py` (pre/post-processing from the model's plate config and the reference libraries' source: input size, colour mode, normalisation, letterbox for the detector; the end2end detector already applies NMS).
- [ ] **Step 5:** Run → PASS. Add `onnxruntime==1.32.0; not (sys_platform == "darwin" and platform_machine == "x86_64")` to `requirements.txt`; install into `.venv`; run full suite.
- [ ] **Step 6:** `dev_runner.phase_ml_assets`: after the existing assets, call `tools/…` stdlib-only check (sha256 of the three files + `importlib.util.find_spec("onnxruntime")` in the venv via `python_cmd`) and print `plate reading: available` or `plate reading: unavailable (<reason>)`; never fail the phase. `--skip-ml` still skips the whole phase. Add a test alongside the existing launcher tests asserting both messages.

### Task 3: Plate reader + pipeline integration + self-test

**Files:**
- Create: `backend/mlcore/plates/reader.py`, `backend/mlcore/plates/crops.py`
- Modify: `backend/mlcore/pipeline.py` (track index kept at ~l.561; crop bank fed in the frame loop; plate stage after the persistence gate ~l.690; result keys), `backend/mlcore/selftest.py`
- Test: `backend/tests/test_plate_pipeline.py`

**Interfaces:**
- Consumes: Task 1 `combine`, `FrameReading`, `display`; Task 2 `PlateDetector`, `PlateOCR`, `plate_runtime_status`, MLConfig plate fields.
- Produces (`crops.py`): `class CropBank(per_track: int)`; `offer(track_index: int, crop_bgr: np.ndarray, quality: float) -> None` (keeps the top-`per_track` by quality; quality = box area × Laplacian variance, computed by caller or helper `crop_quality(crop) -> float`); `crops(track_index) -> list[np.ndarray]`; `drop(track_index)`.
- Produces (`reader.py`): `@dataclass PlateResult: status: str; text: str; year: str | None; confidence: float; frames_read: int; plate_image: np.ndarray | None; box: tuple[int,int,int,int] | None; crop_index: int | None` and `class PlateReader(cfg: MLConfig)`; `read_vehicle(crops: Sequence[np.ndarray]) -> PlateResult` (status rules: no plate box on any crop → `not_found`; boxes but combined text empty → `unreadable`; confidence ≥ `cfg.plate_confidence_threshold` → `read`; else `uncertain`).
- Produces (pipeline result dict):
  - each `vehicles[i]["track_index"]: int`
  - `"identified_vehicles": [{"track_index": int, "vehicle_type": str, "representative": int (index into vehicles), "crop_path": str | None, "plate": {"status", "text", "year", "confidence", "frames_read", "box", "image_path"}}]` — one entry per track that has any vehicle row; tracks without a smoke region get `plate.status == "skipped"`.
  - `"plate_run": {"status": "ran"|"off"|"unavailable"|"failed", "reason": str, "elapsed_s": float}`.
  - Plate image written as `plates/p{track_index}.jpg`, upscaled so its height ≥ 96 px.

- [ ] **Step 1: Write failing tests** (`tests/test_plate_pipeline.py`, using the `StubAnalyzer` approach from `tests/test_smoke_persistence.py` and a `FakePlateReader` returning scripted `PlateResult`s):
  - `test_only_tracks_with_smoke_are_read` — 2 tracks, one with smoke regions in the final result → reader called once; other track `skipped`.
  - `test_failed_persistence_track_with_kept_smoke_is_read` — track kept with smoke because another track passed persistence (`pipeline.py:634` behaviour) → read, not `skipped`.
  - `test_plate_disabled_marks_off` — `cfg.plate_enabled=False` → `plate_run.status == "off"`, all plates `skipped`, reader never constructed.
  - `test_runtime_unavailable_keeps_smoke_results` — status unavailable → identical `vehicles`/`total_smoke`/`severity_counts` to a run with plates off; `plate_run.reason` set.
  - `test_reader_exception_marks_failed_not_analysis` — reader raises → `plate_run.status == "failed"`, analysis result otherwise complete.
  - `test_crop_bank_bounded` — 50 offers for one track → `len(crops) == 4`, kept the 4 highest quality.
  - `test_cancel_honoured_in_plate_stage` — cancel flag set before plate stage → existing cancellation outcome, no plate images written.
  - `test_progress_checkpoints_unchanged` — progress values reported include exactly the existing checkpoints 5/15/40/75/90/100 in order.
  - `test_reader_status_rules` (unit, `PlateReader` with fake detector/OCR) → the four status rules above.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `crops.py`, `reader.py`; wire the pipeline: keep `track_index` on each vehicle record; offer **raw (un-enhanced)** vehicle crops to the bank only for detections whose frame showed a smoke response; after the persistence gate run the plate stage (under `_INFERENCE_LOCK` semantics already used for warm-up/inference), honour the existing cancel checks, write plate images, build `identified_vehicles` and `plate_run`. Plate text never logged.
- [ ] **Step 4:** Run → PASS; run `tests/test_smoke_persistence.py tests/test_analysis.py tests/test_robustness.py` → PASS unchanged.
- [ ] **Step 5:** `selftest.py`: report a `plates` line — `skipped (runtime unavailable: <reason>)` or `ran` with per-status counts; never fail the self-test because synthetic samples have no legible plate. Run `python -m mlcore.selftest` → `SELFTEST PASSED`, NFR timings still within limits (record before/after timings in the PR body).
- [ ] **Step 6:** Full suite → PASS. Nova: commit spec + plan under `docs/superpowers/`, push `feat/plate-reader-core`, open PR, wait for CI, merge.

## PR 2 — backend `feat/plate-results-api` (Tasks 4–6)

### Task 4: Data model, settings, worker persistence

**Files:**
- Modify: `backend/analysis/models.py` (new `IdentifiedVehicle`; `DetectedVehicle.identified_vehicle`; `AnalysisResult.plate_run_status`, `plate_run_reason`, `plate_counts`, `report_stale_at`), `backend/analysis/worker.py` (~l.1056 result persistence), `backend/system_config/models.py`, `backend/system_config/rules.py`, `backend/system_config/serializers.py`, `backend/analysis/services.py` (`build_settings_snapshot` ~l.354 and settings → MLConfig), `backend/analysis/admin.py` (read-only inline)
- Create: `backend/analysis/migrations/0007_identified_vehicle_plates.py`, `backend/system_config/migrations/0004_plate_settings.py`
- Test: `backend/tests/test_plate_persistence.py`

**Interfaces:**
- Produces (`IdentifiedVehicle`, table `analysis_identified_vehicle`): `id` UUID PK; `analysis` FK (`related_name="identified_vehicles"`, CASCADE); `track_index` int (unique together with analysis); `vehicle_type` (same choices as DetectedVehicle); `representative_detection` FK DetectedVehicle null SET_NULL; `crop_path`, `plate_image_path` Char(500) null; `plate_status` Char choices (5 statuses); `plate_text_auto`, `plate_text` Char(10) blank; `plate_year` Char(2) blank; `plate_confidence` float null; `plate_box` JSON null; `frames_read` int default 0; `plate_source` Char choices `auto|officer` default `auto`; `plate_corrected_by` FK user null SET_NULL; `plate_corrected_at` datetime null. Index on `plate_text`.
- `DetectedVehicle.identified_vehicle` FK null, SET_NULL, `related_name="detections"`.
- `AnalysisResult.plate_run_status` Char choices `ran|off|unavailable|failed` blank (blank = analysed before this feature), `plate_run_reason` Char(200) blank, `plate_counts` JSON default dict, `report_stale_at` datetime null.
- SystemSetting: `plate_reading_enabled` Bool default True; `plate_confidence_threshold` Float default 0.70 validated by `rules.PLATE_CONFIDENCE_MIN = 0.30`, `rules.PLATE_CONFIDENCE_MAX = 0.99`; both in `as_snapshot()` and mapped to `MLConfig.plate_enabled` / `plate_confidence_threshold`.

- [ ] **Step 1: Write failing tests:**
  - `test_worker_persists_identified_vehicles_and_links_detections` (fake pipeline result with 2 tracks, 5 vehicle rows) → 2 `IdentifiedVehicle`, every DetectedVehicle linked to its track's row, `plate_text == plate_text_auto`, `plate_counts == {"read": 1, "skipped": 1, ...}`.
  - `test_worker_tolerates_result_without_plate_keys` (old-shape fake result) → analysis `done`, 0 IdentifiedVehicle, `plate_run_status == ""`.
  - `test_settings_snapshot_includes_plate_settings` and `test_plate_threshold_bounds_rejected` (0.2 and 1.0 → validation error via API and Django admin form).
  - `test_snapshot_reaches_mlconfig` → run with setting off yields `MLConfig.plate_enabled is False`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement + `makemigrations`; check the data-migration convention (`.using(schema_editor.connection.alias)`) if any data step is needed. **Step 4:** Run → PASS; `manage.py makemigrations --check` clean.

### Task 5: API — vehicles, correction endpoint, plate search

**Files:**
- Modify: `backend/analysis/serializers.py` (~l.164, ~l.257, history serializer), `backend/analysis/views.py`, `backend/analysis/urls.py`, `backend/analysis/filters.py` (~l.114), media signing helper usage
- Test: `backend/tests/test_plate_api.py`

**Interfaces:**
- AnalysisDetail adds `identified_vehicles: [{id, track_index, vehicle_type, detections: int, crop: signed URL|null, plate: {text, display, text_auto, year, status, confidence, source, image: signed URL|null, corrected_at, corrected_by: username|null}}]`, `plate_run: {status, reason, counts}`, `report_stale: bool`. `DetectedVehicleSerializer` adds `identified_vehicle_id` (nullable). `identified_vehicles` lists **all** rows of the analysis, each with `has_smoke: bool`; the SPA shows only `has_smoke` rows in its list.
- `PATCH /api/analysis/{analysis_id}/identified-vehicles/{id}/plate` body `{"plate_text": str}` → 200 with the identified-vehicle object. Rules: `normalise` + `split_year` (year kept if given); result must match `^[A-Z0-9]{2,10}$` with ≥1 letter and ≥1 digit else 400 `{"plate_text": ["Enter 2–10 letters and digits, e.g. LEA-1234."]}`; empty string → revert (`plate_text = plate_text_auto`, `plate_source = "auto"`, corrected fields null). Owner or admin only (reuse `owned_analyses`); others 404. On change, if a report exists set `report_stale_at = now()`. `POST /api/analysis/{id}/report` clears `report_stale_at`.
- History: `plate` query param → normalise, `identified_vehicles__plate_text__icontains`, distinct. If `plate` given and user is admin → queryset spans all users; otherwise own only. History rows add `owner: username` and `plates: [display strings, max 5, statuses read/uncertain or source officer]`.
- `manage.py spectacular --fail-on-warn` clean.

- [ ] **Step 1: Write failing tests:**
  - `test_detail_lists_identified_vehicles_with_signed_urls`.
  - `test_detail_for_pre_feature_analysis_has_empty_plates` (Review Focus 1).
  - `test_patch_plate_normalises_and_marks_officer` — `"lea 1234"` → text `LEA1234`, display `LEA-1234`, source `officer`, `text_auto` unchanged.
  - `test_patch_plate_rejects_bad_input` — parametrize `"!!!"`, `"ABCDEFGHIJK1"`, `"ابت"`, `"ABCD"` (no digit) → 400 with the exact message.
  - `test_patch_plate_empty_reverts_to_auto`.
  - `test_patch_plate_forbidden_for_other_user` → 404; admin → 200.
  - `test_patch_marks_report_stale_and_regenerate_clears`.
  - `test_history_plate_search_variants` — `LEA-1234`, `lea1234`, `LE` all match stored `LEA1234`.
  - `test_history_plate_search_admin_spans_users_user_does_not` + `test_history_without_plate_param_stays_own_for_admin`.
  - `test_plate_text_not_logged` (caplog over the PATCH and history calls contains no plate string).
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS; spectacular clean.

### Task 6: PDF report

**Files:**
- Modify: `backend/reports/pdf.py` (`_detections_section` ~l.1047 header ~l.1068; new `_identified_vehicles_section`; `build_report` ~l.1297)
- Test: `backend/tests/test_reports.py` (new tests)

**Interfaces:**
- Consumes: Task 4 models. Detections header becomes `['#','Vehicle','Plate','Frame','Time','Conf.','Severity','Score','Area']`; plate cell = display text + marker: `auto`, `uncertain`, `officer`, or `—` for unreadable/not_found/skipped/none.
- "Identified vehicles" section after detections: one block per IdentifiedVehicle with smoke (cap `MAX_IDENTIFIED_VEHICLES = 50`): plate image (or "No plate image"), display text, status label, confidence %, "corrected by officer <username> on <date>" when `source == officer`, vehicle crop. Section intro sentence exactly: "Plate readings are automatic and must be checked against the plate image before any enforcement action."
- `plate_run.status != "ran"`: section shows one line with the reason (e.g. "Plate reading was switched off for this analysis.").

- [ ] **Step 1: Write failing tests:** `test_pdf_has_plate_column_and_identified_section` (extract text with the existing helper used in `test_reports.py`), `test_pdf_marks_officer_correction`, `test_pdf_pre_feature_analysis_renders` (Review Focus 1), `test_pdf_plate_off_explains`, `test_pdf_caps_identified_vehicles_at_50`.
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS. Full suite PASS.
- [ ] **Step 5:** Nova: push `feat/plate-results-api`, PR, CI green, merge.

## PR 3 — backend `feat/plate-eval-and-demo` (Tasks 7–8)

### Task 7: Evaluation on Pakistani plates + threshold

**Files:**
- Create: `backend/tools/fetch_plpcd.py` (stdlib; HTTP range requests against the Zenodo zip to fetch only `PR-LPCD` real images + labels into `ml_assets/datasets/plpcd/`, which is already docker/git-ignored), `backend/mlcore/training/plates_eval.py`, `backend/mlcore/training/plpcd_split.json` (plate-disjoint split: `{"test": [{"file", "sha256", "text", "year"}], "trainable": [...]}`, ~30% of unique plates in test)
- Modify: `backend/mlcore/config.py` / `system_config` default threshold (only if the measurement supports a different value), `backend/README.md` (results table)
- Test: `backend/tests/test_plates_eval.py` (split is plate-disjoint; text rebuild from character boxes on 3 hand-checked label files copied as tiny `.txt` fixtures — labels only, no images)

**Interfaces:**
- `python -m mlcore.training.plates_eval --split test` prints and writes `ml_assets/datasets/plpcd/eval_<date>.json`: exact-match rate, character accuracy, status distribution at thresholds 0.5/0.6/0.7/0.8/0.9, precision of `read` (fraction of `read` that are exactly right), mean ms per plate on CPU.
- Threshold rule: lowest threshold whose `read` precision ≥ 0.90 on the test split; if none reaches 0.90 keep 0.70 and document "provisional".
- Detection: if a box-labelled Pakistani set can be downloaded without login, report plate-detection recall/precision; otherwise document detection as measured only on the demo media.

- [ ] Steps: failing tests → fetch + split (rebuild text from character boxes by row; year = 2-digit group after the letter group on row 1; resolve the leaked shipped split by grouping on plate string) → eval → record numbers → PASS.

### Task 8: Demo media

**Files:**
- Create: `backend/sample_media/sample_car_smoking_plate.<jpg|mp4>` (or under `sample_media_real/` if it is not suitable for the self-test), `backend/sample_media/SOURCES.md` entry (URL, author, licence, date fetched, what is real vs synthetic)
- Modify: `backend/mlcore/selftest.py` (`check_sample` expects a `read` or `uncertain` plate for files named `*_plate*` when the plate runtime is available), `backend/tools/make_samples.py` only if the synthetic-smoke fallback is used

- [ ] Steps: search Roboflow Universe, Kaggle, Wikimedia Commons, Pexels, Pixabay, Zenodo for a freely licensed photo/video of a vehicle emitting visible smoke with a legible plate (Pakistani preferred). Licence must allow repo redistribution. If none: real freely licensed Pakistani vehicle photo with a clear plate + synthetic exhaust smoke via `make_samples.py`'s method, labelled "real plate, synthetic smoke". Run the self-test → `SELFTEST PASSED` with the plate read. Nova: PR, CI, merge.

## PR 4 — frontend `feat/plate-results-ui` (Task 9)

### Task 9: Results, correction, history search, settings

**Files:**
- Create: `frontend/src/components/analysis/IdentifiedVehicles.jsx` (+ test `IdentifiedVehicles.test.jsx`), `frontend/src/components/analysis/PlateChip.jsx`
- Modify: `frontend/src/pages/AnalysisPage.jsx` (~l.891–936 detections table: read-only Plate column; list above it; `plate_run` note; stale-report banner with the existing regenerate action), API service/slice that fetches analysis detail (add `patchPlate(analysisId, id, plateText)`), `frontend/src/pages/HistoryPage.jsx` (~l.271: plate search input → `plate` param; Owner column when any row's owner ≠ current user; plates shown in the row), admin Settings page (two fields with the backend bounds), `analysisSlice.js` (remove dead `plateRedaction` / `nightMode` state at l.29–30, 139–142)
- Test: Vitest for each changed component; one Playwright spec with mocked API (follow the repo's existing e2e mocking pattern)

**Interfaces:**
- Consumes Task 5 JSON exactly. Chip labels: `read` → "Read", `uncertain` → "Check", `unreadable` → "Unreadable", `not_found` → "No plate found", officer source → "Corrected". `uncertain` visually distinct (existing warning token), never the same style as `read`.
- Inline edit (no modal): Edit → text input prefilled with display text → Save/Cancel; server 400 message shown under the input; empty Save reverts to auto (button label "Use automatic reading").

- [ ] Failing tests first: renders list only for vehicles with smoke; old analysis (empty `identified_vehicles`, `plate_run.status == ""`) renders "—" and no list (Review Focus 1); `plate_run.status == "unavailable"` shows the reason note (Review Focus 2); edit → PATCH called with typed text → chip becomes "Corrected" → stale banner appears; 400 shows message; history search sends `plate` param; settings fields validate 0.30–0.99. → implement → `npm run lint && npm test && npm run build` PASS. Nova: PR, CI, merge.

## PR 5 — umbrella `docs/plate-reading` (Task 10) and Phase 3 document (Task 11)

### Task 10: Umbrella docs

**Files (branch from umbrella `origin/main`, in a worktree; never touch the owner's checked-out branch):** `API_CONTRACT.md` (vehicle example, `identified_vehicles`, `plate_run`, `report_stale`, PATCH endpoint, history `plate` param + admin scope, `owner`/`plates` fields), `USER_MANUAL.md` (plate list, statuses, correcting a plate, regenerating the report, admin plate search, limits: Punjab-only evaluation, Intel-Mac unavailability; remove the "License plate redaction — Not implemented" lines at ~l.103–104 and ~l.355), `README.md` (feature list), `docs/TRACEABILITY.md` (SRS/SDS plate recognition → built, with test names), `docs/REAL_DATA_EVALUATION.md` (Task 7 numbers verbatim).
- [ ] Backend contract guard passes against the updated contract (run backend `tests/test_review_fixes.py` with `ASG_CONTRACT_PATH` pointing at the worktree's file). Nova: PR, merge.

### Task 11: Phase 3 document

**Files:** scratchpad `phase3/build_odt.py`, then re-export to `/Users/arslan/Desktop/FYP/docs/FYP Phase 3 - AutoSmokeGuard.{odt,docx,pdf}`.
- [ ] Section 2.4 row 5 rewritten: current decision = plate detection + reading for smoking vehicles with officer correction, evidence reports, no challan issuance; reason = committed in Phase 1/2 and required for enforcement; sprint 10. New backlog story US-22 "As an officer, I want the plate number of each smoking vehicle read automatically so that I can identify it for a challan." (Done, PR links), Kanban, Gantt bar, Sprint 10 plan row, revision history v3.0 text, test counts from the final CI runs, Task 7 accuracy numbers. Rebuild, verify TOC/page render as before.
