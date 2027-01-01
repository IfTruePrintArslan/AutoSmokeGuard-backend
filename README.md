# AutoSmokeGuard — Backend

Django REST API for AutoSmokeGuard: upload traffic images/video, find vehicles
with YOLO and exhaust smoke with a DINOv3-based smoke map, review per-vehicle
emission severity, and download a PDF report. SmokeUNet and DB-Net are only the
backup when the smoke map cannot run. This document covers the
backend in isolation; see the [root README](../README.md) for the one-command
launcher and a whole-system view, and [`API_CONTRACT.md`](../API_CONTRACT.md)
for the frozen wire format.

For the one-command launcher (`start.py` / `START.command` / `START.bat`),
see [`backend/scripts/README.md`](scripts/README.md) — it is not repeated
here.

## Requirements

- **Python 3.12 or newer**
- **PostgreSQL 14 or newer** (developed and tested on 16). It is required and
  is the only supported database: the server, the tests and `manage.py` all
  stop without it. Install PostgreSQL locally, or have Docker running and the
  launcher starts a PostgreSQL container for you.

To set up the backend without the launcher:

```bash
# once, as a PostgreSQL superuser (CREATEDB is for the test database)
psql -d postgres -c "CREATE ROLE asg LOGIN CREATEDB PASSWORD 'asg-local-dev'"
psql -d postgres -c "CREATE DATABASE autosmokeguard OWNER asg"

cd backend
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python manage.py migrate
python tools/seed.py             # demo accounts and default settings
python manage.py runserver
```

**One database everywhere** — development, tests, CI and
Docker. `DATABASE_URL` selects the server; with `DEBUG=True` and no
`DATABASE_URL` the settings fall back to the local development database
`postgresql://asg:asg-local-dev@127.0.0.1:5432/autosmokeguard`. The launcher
finds a local PostgreSQL server (creating that role and database), or starts
a `postgres:16-alpine` container on `127.0.0.1:55432`, and writes the URL it
chose into `backend/.env` so `manage.py` and `pytest` use it too.

## Architecture

```
config/          settings (single settings.py, env-driven), root urls, asgi/wsgi
common/          abstract models, pagination, permissions, validators, storage, the exception handler
accounts/        custom UUID user, JWT auth, register/login/logout/refresh/password-reset
uploads/         UploadedMedia, format/size/signature validation, upload/list/delete
analysis/        AnalysisResult/DetectedVehicle/SmokeRegion, the threaded job worker, status/history/dashboard
reports/         GeneratedReport, the ReportLab PDF builder, download
system_config/   SystemSetting singleton (app label "sysconfig" — see below)
health/          liveness probe
mlcore/          the ML layer — see mlcore/README.md
tools/           dev_runner.py (the launcher), dev_db.py (its PostgreSQL finder/provisioner), seed.py, make_samples.py
tests/           TC-01..TC-15 plus supporting unit/integration tests
```

Each feature app owns its own `models.py`, `serializers.py`, `services.py`
(business logic) and `views.py` (thin HTTP layer), mounted flat under `/api/`
by `config/urls.py`. `common/` is imported by every other app and therefore
loads first in `INSTALLED_APPS`.

## Data model

All six SDS tables, plus the `SystemSetting` configuration singleton. Every
primary key is a UUID (see "why" in `accounts/models.py`'s docstring: no
sequential ID leaking user counts, no username in the product, and it lets
the API hand out the same identifier it stores).

| Table (`db_table`) | Model | Key fields | Relations |
|---|---|---|---|
| `accounts_user` | `User` | `user_id` (UUID PK), `email` (unique), `full_name`, `role` (`user`\|`admin`), `is_active`, `is_staff`, `created_at` | — |
| `accounts_password_reset_token` | `PasswordResetToken` | `token_id` (UUID PK), `token` (64-hex, unique), `expires_at`, `used` | FK → `User` |
| `uploads_media` | `UploadedMedia` | `media_id` (UUID PK), `filename`, `format`, `media_type`, `size_bytes`, `upload_timestamp`, `file`/`file_path`, `width`, `height`, `duration_seconds`, `checksum` | FK → `User` |
| `analysis_result` | `AnalysisResult` | `analysis_id` (UUID PK), `status` (`pending`\|`queued`\|`running`\|`done`\|`failed`\|`cancelled`), `progress`, `stage`, `start_time`, `end_time`, `cancel_requested_at`, `total_vehicles`, `total_smoke`, `frames_processed`, `avg_confidence`, `overall_severity`, `severity_counts` (JSON), `settings_snapshot` (JSON), `preview_path` | FK → `UploadedMedia`, FK → `User` (denormalised — see below) |
| `analysis_detected_vehicle` | `DetectedVehicle` | `vehicle_id` (UUID PK), `vehicle_type` (`car`\|`truck`\|`bus`\|`motorcycle`; `vehicle`: type not certain; `unidentified`: smoke without a detected vehicle, see "Smoke map"), `bounding_box` (JSON), `confidence`, `frame_number`, `timestamp_seconds`, `crop_path` | FK → `AnalysisResult` |
| `analysis_smoke_region` | `SmokeRegion` | `smoke_id` (UUID PK), `mask_path`, `mask_box`, `intensity` (the severity score, 0-1, that `severity` is banded from), `severity`, `confidence`, `area_ratio`, `opacity` | FK → `DetectedVehicle` |
| `reports_generated_report` | `GeneratedReport` | `report_id` (UUID PK), `report_path`, `generated_at`, `page_count`, `file_size_bytes` | O2O → `AnalysisResult` |
| `sysconfig_system_setting` | `SystemSetting` | singleton (`pk=1`): upload policy (`allowed_image_formats`, `allowed_video_formats`, `max_upload_mb`, `max_video_seconds`), model thresholds (`confidence_threshold`, `smoke_mask_threshold`), severity banding (`severity_low_max`, `severity_moderate_max`), `frame_sample_rate`, `auto_generate_pdf`, `updated_at`, `updated_by` | FK → `User` (`updated_by`, nullable) |

Two design decisions worth knowing about:

- **`AnalysisResult.user` is denormalised** from `media.user`. The history
  screen is the most-hit authenticated endpoint and filters by owner on every
  request; carrying the FK directly turns that into a single indexed scan
  instead of a join, and keeps `common.permissions.IsOwner` uniform across
  models.
- **There is no separate `Job` table.** `status`/`progress`/`stage` live
  directly on `AnalysisResult`; the `job_id` the API hands back for polling
  *is* the `analysis_id`. One row, one identifier.
- **`settings_snapshot` is frozen per run.** An admin can retune thresholds
  at any time (UC-09); a report generated last month must still be
  explainable in terms of the numbers it was actually produced with, so the
  effective configuration is copied onto the row before work starts.
  `settings_snapshot` also carries a reserved `_runtime` key
  (`analysis.services.RUNTIME_KEY`) holding output the frozen schema has no
  column for — device, segmenter mode, the annotated-frame list. The API
  strips it out of what it serves; only server-side code that reads the model
  directly sees it. Treat `settings_snapshot` as *not* pure configuration for
  that reason.

## API endpoints

The full request/response shapes are frozen in
[`API_CONTRACT.md`](../API_CONTRACT.md) and are machine-readable at
`GET /api/schema/` with a browsable UI at `GET /api/docs/`. Summary:

| Method & path | View | Auth |
|---|---|---|
| `POST /api/register` | `accounts.RegisterView` | public |
| `POST /api/login` | `accounts.LoginView` | public |
| `POST /api/refresh-token` | `accounts.RefreshTokenView` | public |
| `POST /api/logout` | `accounts.LogoutView` | required |
| `GET /api/me` | `accounts.MeView` | required |
| `POST /api/password-reset` | `accounts.PasswordResetRequestView` | public |
| `POST /api/password-reset/confirm` | `accounts.PasswordResetConfirmView` | public |
| `POST /api/upload` | `uploads.UploadView` | required |
| `GET /api/media` | `uploads.MediaListView` | required |
| `GET /api/media/{id}`, `DELETE /api/media/{id}` | `uploads.MediaDetailView` | required (owner) |
| `POST /api/analyze` | `analysis.AnalyzeView` | required |
| `GET /api/status/{job_id}` | `analysis.StatusView` | required (owner) |
| `GET /api/analysis`, `GET /api/history` | `analysis.AnalysisListView` / `HistoryView` | required |
| `GET /api/analysis/{id}`, `DELETE /api/analysis/{id}` | `analysis.AnalysisDetailView` | required (owner or admin for GET) |
| `POST /api/analysis/{id}/report` | `analysis.AnalysisReportView` | required (owner) |
| `POST /api/analysis/{id}/cancel` | `analysis.AnalysisCancelView` | required (owner or admin) |
| `GET /api/dashboard/stats` | `analysis.DashboardStatsView` | required |
| `GET /api/reports`, `GET /api/report/{id}`, `GET /api/download-report/{id}` | `reports.ReportListView` / `ReportDetailView` / `ReportDownloadView` | required (owner) |
| `GET/PATCH /api/settings` | `system_config.SystemSettingsView` | required (`PATCH` = admin only) |
| `GET /api/health/`, `GET /health/` (legacy alias) | `health.health_check` | public |
| `GET /media/{path}?exp=…&sig=…` | `common.views.serve_media` | signed URL (no login; see below) |

Permission classes (`common/permissions.py`): `IsAdminRole`, `IsOwner`,
`IsOwnerOrAdmin`, `IsAdminOrReadOnly`.

**Media URLs are signed and expire** (security review ASG-04). Every media
URL the API emits — upload `url`, `preview_url`, `annotated_frames`,
`crop_path`, `mask_path` — is built by `common.storage.media_url` as
`/media/<path>?exp=<unix>&sig=<hmac>`: HMAC-SHA256 over the path and expiry,
keyed from `SECRET_KEY` (`common/media_signing.py`). The SPA shows these in
`<img src>`, which cannot send a Bearer header, so the link itself is the
credential — but now only for 6–7 hours (`exp` is rounded up to the hour so
repeated responses return identical, cacheable URLs), and rotating
`SECRET_KEY` revokes every outstanding link. `serve_media` answers an unsigned,
tampered, wrong-path or expired link with `403`
(`code` `media_link_invalid` / `media_link_expired`), `reports/` and traversal
attempts with `404` (`MediaGuardMiddleware`, also re-checked in the view), and
otherwise either streams the file itself (with single-range `Range` support,
for `<video>` seeking under `runserver`) or, when
`ASG_MEDIA_ACCEL_REDIRECT_PREFIX` is set, returns an empty body with
`X-Accel-Redirect` so nginx serves it from an `internal` location. The route
is registered in every mode — there is no unsigned DEBUG-only media route any
more. A client must use the URL exactly as received (query string included);
when one expires, refetching the resource that carried it returns a fresh one.

Every failure uses one envelope (`common/exceptions.py`,
`api_exception_handler`, wired via `REST_FRAMEWORK['EXCEPTION_HANDLER']`):

```json
{ "detail": "human readable", "code": "machine_code", "errors": { "field": ["msg"] } | null }
```

Django's own `ValidationError` is converted to DRF's so model-level and
serializer-level validation read identically to the client; anything DRF
does not recognise is logged with a full traceback under the `asg.api`
logger and returned as an opaque `500 server_error` so internals never leak.
Every list endpoint returns the same pagination envelope
(`common/pagination.py`, `StandardPagination`, page size 10):
`{count, page, pages, page_size, next, previous, results}`.

## The threaded job worker

`analysis/worker.py` is the most interesting part of the backend. The SDS
calls for a background job queue and names Celery; Celery needs a broker
(Redis/RabbitMQ) and a second long-running process, and this project has a
hard requirement that a grader can `git clone` and be running with one
command on a bare macOS or Windows laptop. So **the queue is the database and
the workers are a `concurrent.futures.ThreadPoolExecutor` inside the Django
process** (`analysis.worker.JobQueue`, module-level singleton `job_queue`,
default 2 threads, `ASG_WORKER_THREADS`). There is no `Job` table — `status`
lives directly on `AnalysisResult` and the `job_id` the API returns from
`POST /api/analyze` is the `analysis_id`.

**Claiming a job.** `run_analysis` claims its row with a conditional
`UPDATE analysis_result SET status='running' ... WHERE status='queued'`. That
`UPDATE` is the entire concurrency story: exactly one caller's statement
matches the predicate and gets rows-affected `1`; every other caller
(a retried submission, a queue replay, a double `enqueue`) sees `0` and
declines. It needs no separate `SELECT ... FOR UPDATE` round trip, and it is
why `run_analysis` is safe to call twice with the same id.

**Progress throttling.** A 300-frame video would otherwise emit hundreds of
progress writes. `_ProgressReporter` throttles writes to one per 0.4 s
(`PROGRESS_WRITE_INTERVAL`) while always letting the terminal 100% through,
and skips a write entirely if the `(percent, stage)` pair is an exact repeat.
Writes exclude rows already in a terminal state, so a late callback cannot
resurrect a run already marked `failed`.

**Database-connection lifecycle.** Every thread Django touches gets its own
DB connection, and nothing closes it automatically for a thread that is not
a request. `_worker_entrypoint` — what a pool thread actually runs — always
closes the thread's connections in a `finally` (`_close_connections`), guarded
against closing inside an open transaction (which would poison it instead).
The *synchronous* path (worker disabled, or a test forcing inline execution)
deliberately does **not** close the connection, because there it belongs to
the caller (a request, or a pytest-django test transaction).

**Write contention.** The worker threads and web requests write to the same
tables at the same moment. On PostgreSQL that is routine: readers never wait
for writers, and writers only queue behind a lock on the *same row*. The one
lock failure PostgreSQL can still raise is a deadlock, which aborts the
losing transaction. `analysis/services.py`'s `retry_on_lock` therefore wraps
every statement that can race (creating the analysis row, claiming it,
saving its result, reading `SystemSetting`, deleting it) in up to 6 attempts
with jittered exponential back-off (`DB_RETRY_ATTEMPTS = 6`, starting at
`DB_RETRY_BACKOFF = 0.05`s, doubling each retry). Only lock errors are retried
(`is_lock_error`); every other `OperationalError` propagates untouched, so
this can never mask a real bug by silently repeating it.
`tests/test_dev_database.py` holds the 10-concurrent-users requirement
(NFR) to this on the real server: ten threads writing at once, zero lock
errors.

**The process-wide inference lock, and why MPS made it necessary.** `mlcore`
caches one Ultralytics YOLO model, one `SmokeUNet` and one smoke map with its motion reader (or
DB-Net) per (weights, device) pair and shares them process-wide. Those caches are locked for *loading* but
not for *inference*, and neither torch nor Apple's Metal backend is safe to
drive from two threads at once. Two concurrent `analyze_media` calls on
Apple silicon do not just produce wrong numbers — they trip a hard Metal
assertion ("A command encoder is already encoding to this command buffer")
that `abort()`s the entire interpreter, killing every in-flight request and
every other queued job. This was reproduced and verified on this project's
own sample media. `analysis/worker.py` therefore serialises the forward pass
process-wide with `_INFERENCE_LOCK = threading.Lock()`, held around the
single call to `mlcore.analyze_media` inside `_execute`. The trade-off is
head-of-line blocking — a 90-second video delays a photo queued behind it —
which is the correct behaviour for a single-accelerator box and is exactly
the seam where a real broker plus one worker *process* per GPU would take
over. The thread pool still buys what it was added for even with the lock:
the HTTP request never blocks on inference, the queue is bounded and
ordered, and file I/O / database writes / PDF rendering for one job overlap
with another job's inference.

**Restart recovery.** An in-process queue cannot survive a process restart —
anything left `running` has no thread behind it, anything left `queued` has
no submission behind it. `recover_interrupted_jobs()` runs on a daemon thread
at boot (`start_bootstrap` → `_bootstrap`) and resolves the two differently.
A `running` job was cut off part-way, so it is failed with
`error_message = "interrupted by server restart"` and the UI offers "Run
again". A `queued` job never started (progress 0, nothing written), so it is
*resumed*: the booting process adopts it, re-stamps it as its own, and puts it
back on its queue after the ML warm-up, oldest first. Every non-terminal row
carries a `(host, pid, boot)` ownership stamp written in the same statement
as its status, and the sweep only touches rows whose owner is provably gone,
so under `gunicorn --workers 2` one worker's restart never disturbs the
other's jobs. "Gone" means the process, not the pid: restarting the
container (`docker compose kill backend`, then `docker compose up -d
backend`) keeps its hostname but starts a fresh PID namespace, and the new
workers reuse the dead ones' small pids. So the stamp also records the
owner's start time (Linux `/proc`, macOS `sysctl`) and, on Linux, its PID
namespace (`analysis/process_identity.py`), and a row is abandoned when its
owner's namespace no longer exists, when its pid is now the sweeping process
itself, or when its pid is held by a process that started at a different
time. Stamps without those fields (Windows, or rows written by an older
build) fall back to the host, pid and boot checks. Adoption is a
compare-and-swap (`UPDATE ... WHERE status = 'queued' AND <owner is still
the dead one I saw>`), so two workers booting together can never both take
the same job. Bootstrap is skipped under pytest, for non-serving management
commands (migrate, spectacular, etc. — see `NON_SERVING_COMMANDS`), and in
the `runserver` autoreloader's parent process, so torch is never loaded twice
or raced against a cold migration.

**Cancellation.** `POST /api/analysis/{id}/cancel` stops a run that has not
finished. A `pending`/`queued` row is flipped straight to `cancelled` by a
conditional `UPDATE ... WHERE status IN ('pending','queued')` — the same
predicate the claim needs, so the database lets exactly one of "cancel" and
"start" win, and the stale entry still sitting in the in-process queue is
declined by `_claim` when its turn comes. A `running` row cannot be stopped
from a request thread, so the request records `cancel_requested_at` (and the
stage `cancelling`) and the run stops itself, cooperatively, at its next
progress tick: the throttled progress `UPDATE` carries `cancel_requested_at IS
NULL` in its `WHERE`, so a write the worker was making anyway comes back "0
rows" exactly when it has been asked to stop (a run with nothing new to
report polls at most once a second). When the request lands in the process
running the job — always, under `runserver` — an in-process
`threading.Event` makes it immediate. The signal is `AnalysisCancelled`, a
`BaseException`, because `mlcore` deliberately swallows any `Exception` a
progress callback raises; the inference lock is released in a `finally`, a
job parked on the lock behind another job checks for a cancel every 0.25 s,
and a cancel that arrives after the last tick is still caught by `_persist`'s
ownership gate before anything is written. The run then deletes its partial
artefact tree (the same `delete_paths` reclaim a delete uses) and ends
`cancelled` with `report_status = skipped`. If its process dies first, the
restart sweep finishes a cancel-requested `running` row as `cancelled` rather
than "interrupted". `cancelled` rows are terminal: the sweep never selects
them, "Run again" (`POST /api/analyze` for the same media) works exactly as
after a failure, and the dashboard leaves them out of its statistics (they
still appear in `recent_analyses` and in `GET /api/history?status=cancelled`).

**User-facing failure messages.** `_mark_failed` logs the full exception with
a traceback but stores only a whitelisted, human sentence
(`_SAFE_MESSAGES`/`user_safe_error`) on the row — the mapping is keyed by
*exception class name only*, never `str(exc)`, because exception text
routinely carries absolute paths and library internals that must not reach a
report or a UI.

## The ML pipeline

`mlcore.analyze_media` (called from `worker._execute`) runs, per frame:
detect vehicles with YOLO (`yolo11s` with the smoke map, `yolo11n` without) →
find smoke regions and give each to one vehicle →
score severity (with the smoke map mostly how large the smoke is, without it
detector confidence × plume size and darkness; bands from
`SystemSetting.severity_low_max` / `severity_moderate_max`, edges inclusive) →
write annotated artifacts (crops, masks, up to 12 annotated frames, the first of them
as the preview image too). In a video, smoke counts only on a vehicle that shows it long enough
(the persistence rule: 4 hits, a run of 3, 30 % of the track's frames).
Progress is reported at 5 (loading), 15 (detecting), 40→72 (segmenting,
scaled across the frame loop), 75 (aggregating), 76→88 (reading plates, one
tick per vehicle with smoke), 90 (writing artifacts), 100 (done).

**Three smoke detectors, best first.** The first one that can run does, and the
result says which and why the better ones did not (`smoke_source`):

1. the **smoke map**, for photos and videos — "Smoke map" below;
2. for videos, **DB-Net regions confirmed by the SmokeUNet** — "Fallback for
   videos" below;
3. the **exhaust-ROI path**: the `SmokeUNet` (or the classical fallback) on a
   fixed box under each vehicle, its answer gated against the detection floors
   (area, blob ratio, a resolution-scaled blob-size floor, density). See
   [`mlcore/README.md`](mlcore/README.md) for the full technical detail —
   architecture, dataset generation, training recipe, the four fixes that
   reached the 0.80 NFR, the classical fallback's measured 13% recall, and the
   `largest_blob_ratio` calibration gate.

**Number-plate reading (`mlcore/plates/`).** Two committed MIT models in
`ml_assets/anpr/` — the open-image-models YOLOv9-t plate detector and the
fast-plate-ocr `cct_s_v2_global` recogniser plus its plate config (URLs,
sizes, sha256 and licence in `ml_assets/anpr/SOURCE.md`) — run through
`onnxruntime` on the CPU. `PlateDetector` and `PlateOCR` are thin wrappers
that reproduce the two upstream libraries' pre/post-processing (neither
library is installed; `tests/test_plate_runtime.py` checks the wrappers
against their recorded outputs in `tests/fixtures/plates/golden.json`).
Each session uses at most 4 intra-op threads and no inter-op pool so it does
not fight torch for cores. Nothing is downloaded at runtime: every file is
pinned by sha256 in `mlcore/config.py` (`PLATE_ASSET_SHA256`, the only copy),
and `plate_runtime_status()` reports plate reading *unavailable* — with the
reason `onnxruntime is not installed`, `model file missing: <name>` or
`model checksum mismatch: <name>` — instead of failing an analysis.
`onnxruntime` has no wheel for Intel macOS, so `requirements.txt` skips it
there and plate reading is simply unavailable on that platform.
`python -m mlcore.plates.runtime` prints that status as one line
(`plate reading: available` / `plate reading: unavailable (<reason>)`); the
launcher's ML phase relays it and never fails because of it. Knobs live on
`MLConfig` (`plate_enabled`, `plate_confidence_threshold` 0.99 — measured,
see below — clamped to 0.30–0.99, `plate_det_conf` 0.40,
`plate_crops_per_track` 4 at most, and the three file paths, whose defaults
follow `ASG_ML_ASSETS`). The admin setting of the same name defaults to the
same 0.99 (`system_config.rules.PLATE_CONFIDENCE_DEFAULT`). Migration
`0005_plate_confidence_default_099` also moves a stored value still at the
old default 0.70 to 0.99; any other stored value is an admin's choice and is
kept (its reverse step changes nothing). Whatever its confidence, a plate
whose box reaches the edge of the picture is `uncertain`, never `read`: the
rest of it may be outside the picture. Plate text is personal data and is
never logged.

### Plate reading measured on Pakistani plates

`python -m mlcore.training.plates_eval --split test` scores the stock models
on real Pakistani plates (2026-12-01). **Caveat: Punjab-only, mostly
motorcycle (two-row) plates** — 166 of the 176 test crops are two-row.

*Data.* P-LPCD's real half, PR-LPCD (Zenodo doi:10.5281/zenodo.17182320):
650 photos, each cropped to the plate, labelled per character.
`python tools/fetch_plpcd.py` range-reads just those ~13 MB out of the
1.24 GB archive into `ml_assets/datasets/plpcd/` (git- and docker-ignored —
the images are CC BY-NC per the dataset README and must never be committed).
Plate text is rebuilt from the character boxes row by row along the plate's
tilt, the 2-digit registration year split off and a series letter placed
after the letter group (`LEM 16-over-A / 6660` → `LEMA6660`, year `16`); 11
labels that fit no Pakistani plate are excluded, leaving 639 photos of 378
distinct plates. The dataset's own train/val split shares plates, so
`mlcore/training/plpcd_split.json` (file, sha256, text, year — no images)
re-splits by plate: texts one edit apart stay together and 30% of the plate
groups form the **frozen test split: 176 photos, 113 distinct plates**. The
other 463 photos are the only ones any later fine-tuning may use.
`--build-split` refuses to change which files are in the test split
(`--force-new-split` writes `plpcd_split.new.json` instead), and a test pins
a digest of its file names.

**PS-LPCD, the dataset's synthetic half, also ships `images/test_150`,
`test_500` and `test_650`: byte-identical copies of all 650 real PR-LPCD
photos**, test split included (its `train`/`val` folders are synthetic and
contain none). Anything trained or pretrained on P-LPCD must first pass
`mlcore.training.plates_eval.assert_disjoint_from_test(paths)`, which raises
if any file's sha256 is in the test split (`test_split_sha256s()` returns
the set).

*Method.* P-LPCD images are plate crops, so each goes straight to the OCR
model and then through the product's own text rules and confidence
(`combine`, layout from the crop's height/width) — the detector is not
involved. Exact match compares the plate core (year excluded).

| P-LPCD test split (n = 176 photos, 113 plates) | Measured |
|---|---|
| Exact match of the plate core | 96/176 = 54.5% |
| Character accuracy (1 − edit distance ÷ truth characters) | 85.0% |
| Registration year correct | 9 of 152 labelled (the OCR model reads a year on 11) |
| OCR time per plate, CPU (Apple M4, 4 onnxruntime threads) | 23.7 ms mean, 19.8 ms median (load average 7.2 → 7.6 during the run) |

OCR time depends on what else the machine is doing. Two other runs the same
day, with identical accuracy, measured 22.3 ms mean / 25.1 ms median (load
average 2.0 → 2.6) and 52.7 / 44.0 ms while a training job loaded the
machine (load average 10.8 → 16.0).

| Threshold | `read` | `uncertain` | `unreadable` | `read` precision (exactly right) |
|---|---|---|---|---|
| 0.30 | 176 | 0 | 0 | 96/176 = 54.5% |
| 0.40 | 176 | 0 | 0 | 96/176 = 54.5% |
| 0.50 | 174 | 2 | 0 | 96/174 = 55.2% |
| 0.60 | 170 | 6 | 0 | 96/170 = 56.5% |
| 0.70 | 154 | 22 | 0 | 96/154 = 62.3% |
| 0.80 | 130 | 46 | 0 | 96/130 = 73.8% |
| 0.90 | 119 | 57 | 0 | 94/119 = 79.0% |
| 0.95 | 107 | 69 | 0 | 90/107 = 84.1% |
| 0.97 | 103 | 73 | 0 | 89/103 = 86.4% |
| 0.99 | 96 | 80 | 0 | 87/96 = 90.6% |

**Default 0.99: the lowest threshold whose read-precision reached 90%
(90.6%, 87 of 96 readings; 96 of 176 plate photos were marked read, the rest
shown as uncertain for an officer to check). Chosen on the same evaluation
split it is reported on, so the figure is optimistic; the eval scores single
crops, while the app averages up to 4 crops per vehicle.** The rule (lowest
threshold with `read` precision ≥ 0.90) was applied over the whole range an
admin can set, 0.30–0.99. The threshold is also the setting's maximum, so an
admin can lower it but not raise it.

Of the 80 misses: 33 have substituted characters, 22 an extra character
(often a fourth digit on a three-digit plate), 11 a missing one, 6 drop the
series letter, and 8 print a series letter set level with row 2 after the
digits (`LEA8674A` rather than `LEAA8674`; counting those as right gives
104/176).

*Limitations.* The series letter can be read in different positions
(`LEA8674A` / `LEAA8674`), so the same plate may occasionally be stored or
searched under two texts; this will be addressed with the Pakistani
fine-tuning. The registration year is rarely read (9 of 152 labelled years
correct), so the year field is optional and usually empty.

*Plate detection* was measured on a box-labelled Pakistani set that
downloads without a login, Kaggle
`muhammadaizaz1/pakistani-number-plates-yolov11` (CC0;
`python tools/fetch_plpcd.py --detection-set`): 100 files, of which 82
distinct street photos of Pakistani vehicles (Roboflow copies of one photo
dropped), 83 plates, grayscale 640×640. At IoU ≥ 0.5 and `plate_det_conf`
0.40 the detector found **81 of 83 plates (recall 97.6%) with 5 false boxes
(precision 81/86 = 94.2%)**, 50.8 ms per image in the run above (64.0 and
137.2 ms in the other two). A small n, cars and vans only (no motorcycles),
and the detector ran on whole scenes where the pipeline gives it vehicle
crops; whether the detector's own training data overlaps this set is
unknown.

Each run writes its own report, `ml_assets/datasets/plpcd/eval_<date>T<time>.json`
(per-plate rows included — it stays in the ignored dataset folder).

### Smoke map: smoke regions on the whole frame

A published vision transformer, DINOv3 ViT-S/16 (Meta, 2025), sees the whole raw
frame, resized to 896 px on its long side. Ten small heads trained for this project
turn its features into P(smoke from a vehicle) for every 16×16 patch, and the map is
their mean (`mlcore/smoke_map.py`; the transformer itself is unchanged and frozen). No
second network has to confirm its regions.

A video of several sampled frames that is squarer than 16:9 is read a little smaller, because the
time of a map grows with its patches: it has at most 1,800 of them (`VIDEO_PATCHES`), about as many
as a 16:9 one. In 4:3 that is 784 × 576 px instead of 896 × 672. A photo, and a video of one
sampled frame, always has the full size, because the thresholds for photos were tested with it.

**In a video the map is corrected by what moves** before anything else happens to it: the
*motion reader*, `mlcore/smoke_motion.py`. Faint exhaust smoke hardly shows in a single
frame, but it moves, and the road behind it does not. For a sampled frame

- up to five sampled frames before it and five after it are laid onto it. Homographies from
  tracked corners take out what the camera did, and nothing from behind a cut takes part. The
  difference of the frame to their median becomes its *motion picture*: grey where nothing
  changed, with small changes made strong;
- five small heads trained for this project look at the frame and at its motion picture,
  both about 512 px on the long side, through the same frozen transformer. A video that is
  nearer to 4:3 than to 16:9 gets smaller ones, for the same reason as its map: 448 px in 4:3.
  Each head turns that and the map into a correction for every patch, in logits, and their mean
  corrects the map.

It does so where there is a trace to go by: a map without a patch of P ≥ 0.03
(`smoke_motion_min_map`; 0: every map is read) stays as it is, far from having a region. Its
frame costs hardly any time then, and still is a neighbour of the frames around it. The price:
smoke that shows in the motion alone is missed there. How often that happens depends on the
weights of the reader, so the limit has to be checked again when they are exchanged. With the
present ones it was, on all 826 practice videos, when the reader did not rest yet (next paragraph):
the same videos alarm on the same vehicles with and without it, and in eight with smoke a vehicle
has one to five smoking frames fewer with it. Now the limit also moves the frames on which the
reader rests: of 823 of these videos one has its alarm only with the limit, and in 32 the frames
with smoke or the vehicles differ a little.

Nor does it look at every map with a trace. After a look that hardly changed a map it rests on the
next one: that map gets the same change, in logits, and neither of the two pictures is needed. So
it never rests twice in a row, nor behind a map that it did not look at. Hardly changed is by at
most 1.5 on average, over the six patches on which the map is highest (`_SMALL_CHANGE` and
`_HIGHEST_PATCHES` in `mlcore/smoke_motion.py`, chosen on the practice videos at the strengths
given below).

Without neighbours there is no motion. A frame with fewer than three of them (in a video of up
to three sampled frames, or between two cuts that lie close together) has a plain grey motion
picture, so the heads go by the frame and the map alone. A photo and a video with a single
sampled frame keep their map as it is. `smoke_motion` in `mlcore/config.py` switches the
reader off. On a machine without a GPU it is left out unless `smoke_extras_on_cpu` is set, like
the second vehicle detector (below).

The reader learnt from every fifth frame of videos with 25 to 30 frames a second, as the default
`frame_sample_rate` of 5 samples them; other sample rates are not tested with it. A video of two
to five sampled frames is outside what it has seen as well. With it up to seven whole frames wait
in memory instead of two, 174 MB for a 4K video.

A corrected map is surer of what it shows than a plain one. So in a run with the reader, and
only there, smoke must reach other strengths than those given below for the plain map: 0.84 for
a vehicle (`smoke_motion_min_strength`, in place of `smoke_map_min_strength`) and 0.87 without
one (`smoke_motion_unowned_min_strength`, in place of `smoke_map_unowned_min_strength`). They
were chosen together with the reader's weights, as was the 0.95 of smoke whose owner changes
(`smoke_motion_any_owner_min_strength`, under "Smoke without a vehicle"). `smoke_persistence` in the result has the values
that were used.

Per frame (`mlcore/smoke_map_source.py`):

1. **Regions** are 8-connected groups of at least 2 patches with P ≥ 0.2
   (`smoke_map_region_threshold`, `smoke_map_min_blocks`).
2. Each region goes to **at most one vehicle**: the box that overlaps it most
   (any box); otherwise the nearest box whose centre is above the region,
   measured from the box's bottom edge to the region's top, if under 150 px
   at 960×540 (scaled with the frame area); otherwise a box the region sits
   above — its lowest point up to one box height above the box top, over the
   box widened by a quarter of its width each side (a stack plume that has
   risen clear of the cab).
3. A region's *strength* is its highest patch (`smoke_map_score`), a vehicle's strength
   on a frame that of its strongest region. Every region counts, however faint
   (`smoke_map_confirm_threshold` is 0): the frames together decide, below.
4. All regions of a vehicle are its smoke on that frame, drawn and measured together.
   The **mask is the map itself**, interpolated between the patches as far out as it
   falls through the region threshold, so the overlay and the mask PNG show what fired,
   with a smooth outline. The severity is measured on the patches of the regions alone.

In a video **a vehicle smokes** when both hold:

- *persistence*: it has a region on at least 4 frames, 3 of them in a row, and on at
  least 30 % of the frames it is seen in (`smoke_map_min_hits`, `_min_run`,
  `_min_fraction`; the values of the other detectors). A vehicle seen on more than 30
  sampled frames (6 seconds at 25 frames a second) needs that on some 30 of them in a
  row (`smoke_map_window_rows`), so that a long drive without smoke does not hide a
  short stretch with it. A shorter window is also stricter in one case: a vehicle seen on
  32 frames with 5 hits at each end passes with a window of 60 and fails with this one,
  because no 30 of those frames hold more than 8 of the hits. A short strong puff counts
  without the share and the window: 6 frames with a region, 4 of them in a row
  (`smoke_map_puff_hits`, `_puff_run`; 0 hits switches it off). A few seconds of smoke from
  a vehicle that stays long in view are less than 30 % of any stretch;
- *strength*, asked in both cases: the mean over its strongest frames, averaged as logits,
  is at least 0.70 (`smoke_map_min_strength`; with the motion reader, see above). Smoke that is
  plain to a viewer often has a strength between 0.7 and 0.85 on the plain map. The strongest
  frames are 6 at every frame rate
  (`smoke_map_strength_frames`). If the vehicle has fewer frames with a region, it is the
  mean over all of them. Where only every other sampled frame gets a map (on CPU), the
  skipped one takes over its neighbour's strength, so there it is the mean over 12: 6 maps as
  well. With 6 frames, which are 3 maps, 21 of 473 clean practice videos raised an alarm there,
  with 12 it is 13, and either way 222 of 250 with smoke do.

The 30, the 6 strongest and the 6 and 4 of a puff were measured with every 5th frame sampled
(`frame_sample_rate` 5, the default) and stay as they are above that rate. Below it they grow
by 5 / rate, rounded, so that they cover the same time: at rate 1 the window is 150 frames,
the strength is over 30 and a puff is 30 frames with a region, 20 of them in a row. The 4,
the 3 and the 30 % do not change.

Only these vehicles keep their smoke in the result, get a plate reading and count for
the severity. A region of another vehicle can be as faint as 0.2 and says nothing by
itself. (With the other detectors, whose regions are checked one by one, a video with one
such vehicle also keeps the single responses of the others.)
`analyze_media(...)["smoke_persistence"]` lists the vehicles that passed, with their
strength.

**One owner for one plume.** A region goes to one vehicle a frame, so a truck that drives
through the smoke of another, or a car parked beside it, can pass as well. If a video has
more than one vehicle with smoke, `mlcore/plumes.py` therefore follows every plume through
it, whoever its regions were given to:

- regions are joined over time as those without a vehicle are (below), and regions that
  faint smoke connects on a frame are pieces of one plume (patches with P ≥ 0.1 that
  touch; `smoke_map_part_threshold`, 0 switches the rule off);
- a plume belongs to the vehicle whose boxes its regions overlap on the most frames. A
  vehicle needs 4 frames (`smoke_map_min_hits`) in plumes of its own to keep its smoke.

The others are clean vehicles from then on: their rows stay, but without smoke, and their
plates are not read. Their helper boxes (below) are not reported, so a vehicle known only from
those is not in the result. What they had of a plume **goes to its owner**, on every sampled
frame on which that has a box, as if the map had given it these regions in the first place:
strength, area, severity and `total_smoke` follow, and the pictures draw them as the owner's.
Two things are missing. Smoke on a frame without the owner is not reported: that is about half
of what the others had, so the severity of the video can fall (from high to moderate in 3 of
the 32 development videos in which a vehicle loses its smoke). And where no mask file written
during the scan shows just the smoke the row has now, it has none (`mask_path` is `null`).

Whether there is an alarm does not change, nor does `smoke_persistence`. On the development
videos with a vehicle on the list, every entry judged from its frames:

| | A map on every sampled frame (212 videos) | On every other one (209 videos) |
|---|---|---|
| An innocent vehicle is listed beside the right one | 18 without this rule, 2 with it | 19 without, 6 with it |
| The right one is listed | 203 without this rule, 201 with it | 201 without, 200 with it |

All these clips are 15 frames a second. The table was counted with a window of 60 sampled
frames, which lists the same vehicles on them.

The price is that now and then the plume goes to the wrong one. If two vehicles smoke into one
cloud, only one of them is listed, and it gets the smoke of both.

**Photos**, and videos with a single sampled frame, have settings of their own
(`smoke_map_photo_*`), because one look has to decide: a region, P ≥ 0.2 here as well, is
smoke when the mean of its five highest patches is at least 0.50.

**Smoke without a vehicle.** The detector can miss the vehicle that smokes, also while it
sees others. So if no vehicle and no helper box in the photo or video has smoke, smoke that
belongs to no box can count as well. It is then **one finding of the type `unidentified`,
"Vehicle not identified"**:

- *in a photo*, all regions that belong to no box and have a strength of at least 0.60,
  together (`smoke_map_photo_unowned_threshold`, 0 switches it off);
- *in a video*, regions on the sampled frames that belong to no box, followed over time
  (`mlcore/smoke_unowned.py`). A region continues one from up to three sampled frames
  before if the two overlap or lie close together. What has 4 regions this way, 3 of them
  on frames in a row, and a strength of at least 0.70 over its strongest ones is smoke
  (`smoke_map_unowned_min_strength`, 0 switches it off, and the same for the one that stands in
  for it with the motion reader). Unlike a vehicle's, this strength is
  taken over 6 regions only where three frames a second are sampled and over as many times
  more where they lie closer: 12 at 25 or 30 frames a second, of which every fifth is
  sampled, and 24 at 60; twice as many where only every other of these has a map. There is no
  window and no puff rule. Every frame counts, with a
  vehicle in view or not (`smoke_map_unowned_every_frame`): the smoking vehicle is often
  one the detector has no box for, beside others that it has. Switched off, only frames
  without a vehicle box count, and a box from 0.35 on is one also when a stricter vehicle
  threshold keeps it out of the list.

A shaking camera, or several cars that drive through smoke that hangs at one place, can give
every region an owner although no vehicle has it often enough for an alarm. So where the
motion reader corrects the map, and nothing else in the video has raised an alarm, the regions
are followed over time once more whoever owns them, and what is far stronger than the other
lines ask is the same finding (`smoke_motion_any_owner_min_strength`, 0.95; 0 switches it
off). The older switches (`smoke_motion_unowned_min_strength` or `smoke_map_unowned_min_strength`
at 0, `smoke_map_unowned_every_frame` off) do not switch this rule off; only its own setting does.

The finding is a row in `vehicles` with the box around the smoke, without a detector
confidence, a crop or a plate reading; in a video it is one such row for every sampled
frame with a region of it. All its regions on a frame are drawn and measured together, like
those of a vehicle. It is smoke and not a detected vehicle: `total_smoke` and the severity
count its rows as they count the rows of a smoking vehicle, `total_vehicles`, the average
confidence and the dashboard's vehicle numbers do not, so "0 vehicles, 1 smoke region" is a
valid result. The other two smoke detectors have no such finding.

The map runs on every sampled frame on a GPU (mps/cuda) and on every other one on
CPU, where a vehicle on the skipped frame keeps the previous frame's region if its box
overlaps a vehicle that had one with IoU ≥ 0.3 (`MLConfig.smoke_map_stride`,
`ASG_SMOKE_MAP_STRIDE=1|2|auto`), and the regions of the previous frame that belonged to
no box are taken over as they are. The motion reader corrects the maps there are, and with
either stride measures the motion on all sampled frames.

**The vehicles** are found by `ml_assets/yolo11s.pt` instead of the default `yolo11n.pt`
(`smoke_map_yolo_weights`): smoke needs a vehicle box to belong to, and the larger model
finds more of them — 23.2 against 18.9 tracked vehicles a clip on 141 clean clips. Its
confidences are higher as well (0.75 against 0.67 on boxes both found). Both files are
committed. The other two smoke detectors keep `yolo11n`, which they were measured with,
and so does the map if `yolo11s.pt` is missing or does not load. A detector named in the
request (`settings.model`) is used as it is.

**A second vehicle detector in videos.** `yolo11s` knows only car, motorcycle, bus and truck:
it has no class for a tractor or a machine and misses some motorcycles seen from close by, and
their smoke then goes to a neighbour. So a video on the smoke map is also read by Ultralytics'
`yolo26l-objv1-150.pt`, trained on Objects365 (`smoke_map_second_weights`, kept as
`ml_assets/yolo26l_objects365.pt`; `""` switches it off). Its boxes are vehicles of the list and
decide alarms like the first detector's. It is asked on the sampled frames whose map has a region
once the motion reader has corrected it (where the map runs on every other frame, the frame after
such a one takes its regions over and is asked as well) and, once it has added a vehicle of its
own, on the two sampled frames after that one as well: it follows the vehicle until a look is
without it. So a tractor or a machine is counted over the frames it is seen on, not only over those
with smoke.

It never looks at two sampled frames in a row: on the second one its boxes of the first serve once
more, compared again with what the first detector sees there. A vehicle that drives has left its
box by then, so a box that overlaps a vehicle of that frame enough for the tracking to link the two
(IoU 0.3 or more) is left out, unless the look had listed it beside one that it overlaps as much.
The price: a vehicle that only this detector sees, or that the first one loses on every second
frame, can fall into several short tracks if it moves by
more than about a quarter of its width per sampled frame, and one look that misses it counts as two
missed frames. Where two vehicles overlap a lot and the first detector loses the smoking one on
the frames after a look, that vehicle can stay without an alarm. And once four looks in a row have added no vehicle, it looks at every fourth sampled
frame at most, until a look adds one. Only while it follows a vehicle of its own, which a box that
serves again can add too, does it look at every other one.

It sees the same picture as the first detector, at 640 pixels, and is asked for boxes from
confidence 0.25 (`smoke_map_second_conf`). At a vehicle threshold above the default of 0.35 its
boxes are listed from that threshold on, and those under it are helper boxes like the first
detector's: never listed unless they smoke. Of these classes only:

| Its class | Listed as |
|---|---|
| car, suv, van, sports car, race car, ambulance | `car` |
| truck, pickup truck, fire truck | `truck` |
| bus | `bus` |
| motorcycle | `motorcycle` |
| machinery vehicle, crane, train, tricycle, rickshaw | `vehicle` |

A box of it that is the same vehicle as one of the first detector (IoU 0.5 or more, or 90 % of
the smaller box inside the other) or as a surer one of its own is left out. The others are
vehicles like any: tracked, given smoke, listed, their plates read, counted. A helper box that
is the same vehicle as one of them is dropped. Photos and the other smoke sources do not use it.

**Without a GPU it is left out, and so is the motion reader**, because they slow a video down
there, and the requirement is 5 sampled frames a second. The self-test on the processor of the M4
MacBook Air (31 December, cooled down, nothing else running) gave 6.4 to 6.8 sampled frames a second
without the two, 4.9 to 6.7 with both, and 4.8 to 6.4 for the version of 29 December; a slower
processor falls below 5 sooner. `smoke_source` then
has the reason in `second_vehicle_detector_reason` and in `motion_reader`, and smoke has to reach
the strengths for the plain map. `smoke_extras_on_cpu` (`ASG_SMOKE_EXTRAS_ON_CPU=1`) runs both there
too.

If its file is missing or does not verify, does not load, or it fails on a frame, the run goes
on with the first detector alone and never fails because of it. For a video on the smoke map
`smoke_source` has `second_vehicle_detector` (the file name, or `null`) and
`second_vehicle_detector_reason`; a video of one sampled frame is treated like a photo and
has neither.

| File | In git | Size (bytes) | How it gets there | Licence |
|---|---|---|---|---|
| `ml_assets/yolo11s.pt` | yes | 19 MB | part of the source tree | AGPL-3.0 |
| `ml_assets/yolo26l_objects365.pt` | no | 54,105,317 | the launcher (phase "ML assets — second vehicle detector") or `python tools/fetch_vehicle_detector.py`; the Docker build only with `--build-arg FETCH_SECOND_DETECTOR=1`, for an image that is to run with `ASG_SMOKE_EXTRAS_ON_CPU=1` (its torch has no GPU support); sha256 `9979d8da…7800` | AGPL-3.0 |

The second file is the unchanged asset of
<https://github.com/ultralytics/assets/releases/tag/v8.4.0>, used only when its sha256 matches
the pin in `mlcore/config.py`; see `THIRD_PARTY_NOTICES.md`.

**The list and the pictures** (they never change whether there is an alarm):

- *One vehicle, one entry.* A vehicle that the detector boxed twice, or that the tracker
  lost and found again, is several tracks. `joined_tracks` in `mlcore/listing.py` lists
  them as one, a clean track of a smoking vehicle too, with the best plate reading of
  all and the picture of the strongest frame.
- *The first picture*, which is the preview as well, is the frame with the highest severity
  score; between equal ones the frame with more smoke. After it comes the best frame of
  every other smoking vehicle (`mlcore/pictures.py`). Smoke without a vehicle also has a
  picture of the frame with its strongest region. If any picture shows smoke, those without
  are left out, so a video with an alarm can have fewer than the usual twelve. Which
  vehicles smoke is known only after the scan, so it keeps more frames than twelve to choose
  from: as many as fit in the memory of 24 frames of 1920x1080, at least twelve and at most 120.
- *On the pictures* (`draw_findings` in `mlcore/annotate.py`) a vehicle has the name it has
  on the result page and its severity on that frame, "Truck 1: HIGH 0.82". Specks of a few
  patches beside a plume are left out of the drawing; they are in the mask and in the score.
- *One number everywhere.* The stored score has the two decimals that are shown, cut and not
  rounded (`cut_score`), so the number and the band agree in the picture, on the page and
  in the PDF.

The two tests of 29 December, the photo numbers and the numbers on the severity formula below were
measured with earlier rules for videos than the one above, and without the motion reader and the
second vehicle detector: those rules asked for a strength of 0.85 with a vehicle and 0.77 without
one, and the tests name what else was different. The fourth test and the development numbers for
videos below are those of the version described here. The third test ran the version before the
savings in computing and without the rule for smoke whose owner changes.

**How often it is right: a first test on new footage.** On 29 December 2026 the smoke map and the
version before it (DB-Net with helper boxes) ran once over 127 clips and 610 photos that no
model had learned from and no setting had been chosen on. Every alarm on a clip was judged
from pictures by two graders who did not know which version had raised it (AI graders; a third
one where they differed).

| | Smoke map | Before |
|---|---|---|
| Clips with a smoking vehicle: alarm, and in the right place | 28 of 40 (70 %) | 20 of 40 (50 %) |
| Clean clips with a false alarm | 0 of 87 | 25 of 87 (29 %) |
| Alarms on the smoky clips that are right | 29 of 30 | 39 of 86 |
| Photos with exhaust smoke: smoke reported | 338 of 359 (94 %) | 99 of 359 (28 %) |
| Ordinary clean photos with a false alarm | 1 of 110 | 21 of 110 |
| Photos with dust, spray, snow, fog or glare with a false alarm | 2 of 105 | 17 of 105 |
| Photos with steam or smoke that no vehicle made with an alarm | 23 of 36 | 4 of 36 |

So an alarm can be trusted far more than before, but **about three in ten smoking vehicles in
new videos were still missed** by that version: of the 12 missed ones 7 show only faint smoke, and
in 5 the vehicle is only partly in view. The 95 % interval of the 28 of 40 is 55 to 82 %, that of the
0 of 87 is 0 to 4 %. The clips are 5 to 10 seconds long and ran on mps, with a map on every
sampled frame. The test ran with a window of 60 sampled frames and, for a vehicle, the 12
strongest frames at 25 or 30 frames a second. That is neither the rule of the second test below
nor the rule for videos described above, which is newer than both.

**A second test, on harder clips.** On the evening of the same day the rule for videos merged
on 29 December (a minimum strength of 0.85 for a vehicle and 0.77 for smoke without one; the
rule before the one described above) and the one before it (a window of 60 sampled frames, 12
strongest frames) ran
once over 200 other clips from public video collections, graded in the same way. They hold far
more than ordinary traffic: tractor pulls, mower races, engines filmed from close up. In 29 of
the 80 smoky ones the smoke shows for less than half of the clip.

| | Rule of 29 December | Before it |
|---|---|---|
| Clips with a smoking vehicle: alarm, and in the right place | 45 of 80 (56 %) | 40 of 80 (50 %) |
| Smoky clips with any alarm | 63 of 80 | 56 of 80 |
| Clean clips with a false alarm | 2 of 120 | 0 of 120 |
| Alarms on the smoky clips that are right | 49 of 71 | 42 of 62 |

The rule of 29 December gains five clips and loses none. The 95 % interval of the 45 of 80 is 45 to 67 %.
**Smoke that shows for at least half of the clip raises an alarm in 47 of 51 clips, but only in
35 of them on the right thing.** Where the smoke is short, 16 of 29 clips have an alarm, 10 of
them the right one. In the 18 clips whose alarm does not count, the smoke of a mower, tractor,
truck or motorcycle is put down to a vehicle near it (7), what is marked is not exhaust smoke
(tyre smoke, dust, an open engine bay, a gas flame, a bush; 7), or the graders could not decide (4).

**A third test, with the motion reader and the second detector.** In the night to 31 December the
version of that time (before the savings in computing named below, and without the rule for smoke
whose owner changes) and the version of 29 December ran
once over 223 new clips of ten seconds from a public video collection, chosen by their sound label
(engines, cars, trucks, motorcycles, races). Two AI graders labelled the clips before any run and
two others graded the alarms without knowing the version, a third where they disagreed. The clips
fall into two groups ("ordinary footage: vehicles as people meet them", 48 smoky and 120 clean;
"races, tractor pulls and shows", 14 smoky and 41 clean).

| | Version tested | Version of 29 December |
|---|---|---|
| Clips with a smoking vehicle: alarm, and in the right place | 51 of 62 (82 %) | 45 of 62 (73 %) |
| of these, ordinary footage | 38 of 48 (79 %) | 32 of 48 (67 %) |
| of these, races, tractor pulls and shows | 13 of 14 | 13 of 14 |
| of these, clearly visible smoke | 38 of 41 (93 %) | 32 of 41 (78 %) |
| of these, short or faint smoke | 13 of 21 (62 %) | 13 of 21 (62 %) |
| Clean clips with a false alarm | 2 of 161 | 2 of 161 |
| Alarms on the smoky clips that are right | 55 of 59 | 48 of 54 |

It gains six clips and loses none (one-sided p 0.016). The 95 % interval of 51 of 62 is 71 to
90 %, that of 38 of 48 is 66 to 88 %, that of 2 of 161 clean clips 0.3 to 4.4 %. **The aim was
85 % on ordinary footage; it was missed.** In 46 of the 51 the alarm names the smoking vehicle,
in the other 5 it says "smoke, vehicle not identified" at the right place. What it still misses is
mostly smoke that is hard to see: in 8 of the 11 missed clips it is short or faint. Smoke from the
engine counted as smoke of the vehicle for the graders of the alarms this time, and not only
exhaust smoke. So the numbers cannot be compared directly with those of the second test; the two
versions in this table can be compared with each other.

After the test the version was made faster (next passage). The third test was not run again: its
clips had been seen by then. The faster version gives an alarm on exactly the same 57 of the 223
clips, with the same severity on each. On 758 practice clips, these 223 among them, the faster
version, still without the rule for smoke whose owner changes, gives 225 of 277 smoky clips an
alarm in the right place (before: 228) and has a false alarm on 7 of 481 clean ones (before: 7); on
199 clean clips with dust, fog, steam and the like it has 7 (before: 9). The fourth test ran the
faster version on new clips.

**A fourth test, for the version in the app.** On the evening of 31 December the version described
here, with the savings in computing and with the rule for smoke whose owner changes, and the version
of 29 December ran once over 184 more new clips of up to ten seconds: another part of the same public
collection, clips that carry only a general sound label (vehicle, engine, car passing by) or music.
They were chosen, labelled and graded in the same way, by other AI graders, and the rules for reading
the result were written down before the run. 51 clips show a smoking vehicle (26 ordinary footage, 25
races, tractor pulls and shows), 133 are clean (115 and 18).

| | This version | Version of 29 December |
|---|---|---|
| Clips with a smoking vehicle: alarm, and in the right place | 42 of 51 (82 %) | 38 of 51 (75 %) |
| of these, ordinary footage | 20 of 26 | 20 of 26 |
| of these, races, tractor pulls and shows | 22 of 25 | 18 of 25 |
| of these, clearly visible smoke | 31 of 33 | 29 of 33 |
| of these, short or faint smoke | 11 of 18 | 9 of 18 |
| Clean clips with a false alarm | 2 of 133 | 2 of 133 |
| Alarms on the smoky clips that are right | 46 of 55 | 40 of 48 |

It gains six clips and loses two (one-sided p 0.14, so this test alone does not show that it is
better). On ordinary footage it gains nothing: one clip more, one clip less. All 14 clips of ordinary
footage with clearly visible smoke are caught, by both versions; the six that are missed show short
or faint smoke. The 95 % interval of 42 of 51 is 70 to 90 %, that of 20 of 26 is 58 to 89 %, that of
2 of 133 is 0.4 to 5.3 %. 26 smoky clips of ordinary footage are too few to decide about the aim of
85 %; that had been written down before. In 39 of the 42 the alarm names the smoking vehicle. The rule
for smoke whose owner changes raised no alarm on any of the 184 clips: the test shows that it does no
harm here, not what it adds, and its numbers hold for the version without it as well.

**The third and the fourth test together:** alarm in the right place on 93 of 113 smoky clips (82 %,
95 % interval 74 to 88 %) against 83 (73 %) for the version of 29 December; on ordinary footage 58 of
74 (78 %, 68 to 86 %) against 52 (70 %), so the aim of 85 % is not reached. Clearly visible smoke on
ordinary footage: 43 of 45 against 37. Short or faint smoke there: 15 of 29 with both versions. False
alarms on 4 of 294 clean clips (1.4 %) with both.

**Speed.**

Sampled frames a second in the backend's own self-test (`python -m mlcore.selftest`: four short
videos, plates read), on a MacBook Air with an M4 and no fan that had cooled down before each run,
with nothing else running, on 31 December:

| Video | This version | Version of 29 December | The version of the third test |
|---|---|---|---|
| Car without smoke | 8.4 | 5.5 | 5.2 |
| Motorbike with smoke | 6.1 | 5.6 | 3.3 |
| Sedan with smoke, 4:3 | 5.4 | 5.5 | 3.3 |
| Truck stack with smoke, 9 sampled frames | 5.4 | 7.3 | 4.1 |

The project asks for at least 5 a second. A second run of this version gave the same within 3 %.
On a hot or busy machine everything takes 25 to 35 % longer, and then a smoky video can fall below
5. Not every video is faster than on 29 December: the truck stack is slower, and the sedan is about
the same.

What was changed for it: the transformer turns its queries and keys together; the second detector
looks at every other sampled frame at most, and at every fourth after four looks that added no
vehicle; the motion reader rests on a frame when it hardly changed the one before; a video that is
squarer than 16:9 gets no more patches than a 16:9 one. Besides, the ten heads run as one network,
the processor prepares pictures while the GPU works, the pictures of a result are drawn on three
threads, and the networks are warmed up for the usual shapes when the app starts. The speed check of `mlcore.selftest` can fail when the machine is busy.

**Development numbers.** The thresholds were chosen on these clips and photos, so the numbers
are better than what new footage gives.

| | Smoke found | Clean ones with a false alarm |
|---|---|---|
| The 286 clips of the final test of the DB-Net path | 145 of 145 | 0 of 141 |
| 161 older clips | 75 of 78 | 5 of 83 |
| 138 further clean clips, many of them with dust, fog, clouds or steam | - | 4 of 138 |
| 73 videos of 20 to 90 seconds | 14 of 14 | 2 of 59 |
| The 535 clips of the first two tests and of two practice sets, all of them with hard ones among them | 196 of 215, on the right vehicle 169, right smoke without a vehicle 8 | 7 of 320 |
| Photos | 1053 of 1082 (faint smoke: 233 of 248) | 8 of 2310 ordinary ones, 9 of 557 clean ones from collections of smoking vehicles, 24 of 1806 with dust, spray, snow, fog, rain or glare |

(The set of 535 has 215 clips with smoke and 320 clean ones.) The motion reader learnt from most of
these clips; each clip was judged by the one of its five heads that had not seen its source. The
286 clips and their sources were not used for it. Some of the clean clips with an alarm do show
smoke (tyre smoke, haze); they are counted as false alarms all the same. The video clips were run
with a map on every sampled frame, as on a GPU. Without a GPU (plain map on every other frame, no
second detector) the numbers are 142 of 145 and 1 of 141 on the 286 clips, 73 of 78 and 5 of 83 on
the older ones, 4 of 138 on the further clean ones, 14 of 14 and 5 of 59 on the long videos, and
185 of 215 (on the right vehicle 156) and 8 of 320 on the set of 535. In the long videos smoke
counts as found only at a time when there is some. The rule for smoke whose owner changes was added
after the third test; on the 758 practice clips it gives three more smoky clips an alarm in the
right place (228 of 277 instead of 225) and two more clean ones a false alarm (9 of 481 instead of
7); both show drifting cars with tyre smoke. Without a GPU nothing changes (the rule needs the
motion reader).

What it mistakes for exhaust most often in photos is steam and smoke that no vehicle made: 79 of
137 such photos raise an alarm. A photo that some heads learned from was judged by the others.

*What to know about it.*
- **Severity** has a formula of its own (`map_severity_score` in `mlcore/intensity.py`):
  how large the smoke is in the picture and beside its vehicle's box, and to a small part how
  sure the map is of it, which it is less of thin smoke. The bands stay the admin's. On 1297
  photo and video regions graded by eye as faint, clear or thick it picks the right band for
  53 % (mean over the grades; the formula of the other detectors for about 30 %), on 136 whole
  videos for 71 % (measured before the motion reader). Grades are not exact either: a second grading of 60 of the photos, made
  without seeing the first, agrees with it on 72 %. The formula was chosen on the same material.
  Faint smoke in a photo comes out as "moderate" more often than as "low", and a cloud over
  more than a fifth of the picture often as "high" although it is faint or only clear. With the
  motion reader the strongest severity of a video is a little too high more often: on 73 graded
  scenes it is the same as the grade by eye in 68 %, higher in 23 % (19 % without the reader),
  lower in 10 % (13 %).
- **Painted smoke is no smoke to it.** The smoking files in `sample_media/` are clean
  photographs with computer-made plumes; the map gives those less than 0.03 and reports no
  smoke. **Try the app with `sample_media_real/`**, real footage, where it is right on all
  six files (no measure of accuracy: none was trained on, but the thresholds were chosen on
  clips that include most of them). `python -m mlcore.selftest` uses that folder with the
  map and `sample_media/` with the other detectors.
- **Sensitivity.** The admin's `smoke_mask_threshold` (0.5 by default) and the slider of
  the upload page, which sets it for one run (0.25 to 0.75), move the strength that smoke
  must have: with and without a vehicle, in videos and in photos. The logits are added
  (`MLConfig.moved_by_sensitivity`), so 0.5 changes nothing, and a threshold of 0.70 (the plain
  map) becomes 0.44 at 0.25 and 0.88 at 0.75, one of 0.84 (with the motion reader) 0.64 and
  0.94. The region thresholds and the counts of frames stay, and so does the vehicle threshold.
  On the development videos above, with a map on every sampled frame:

  | Slider | 286 clips | 161 older clips | 138 clean clips | 73 long videos | 535 clips |
  |---|---|---|---|---|---|
  | 0.25 | 145 of 145, false 1 of 141 | 76 of 78, false 7 of 83 | false 7 | 14 of 14, false 7 of 59 | 200 of 215 (right vehicle 174), false 21 of 320 |
  | 0.5 | 145, 0 | 75, 5 | 4 | 14, 2 | 196 (169), 7 |
  | 0.75 | 138, 0 | 74, 3 | 2 | 13, 1 | 184 (160), 5 |

  The line of the rule for smoke whose owner changes, 0.95, moves with the slider like the others:
  0.86 at 0.25 and 0.98 at 0.75.

- **If it fails during a run** (for example a GPU out-of-memory error), the frame gets a second
  try. If that fails too, the whole file is analysed again with the next detector, exactly as if
  there were no map: with that detector's own rule and vehicle detector, and without anything the
  first pass had found or written. The reason in `smoke_source` names the error and the frame. The
  progress stands still until the second pass has caught up. If the error came from the motion
  reader, at least once, the map is kept: the file is analysed again with the map alone, and
  `motion_reader` says why.

**Weights.** The backbone (86 MB) is not in the repository: the launcher (phase "ML
assets — smoke map backbone"), the Docker build (`--build-arg FETCH_SMOKE_MAP=0` to
skip) or `python tools/fetch_smoke_map.py` download it from a fixed revision on
Hugging Face into `$ASG_ML_ASSETS/smoke_map/` (default `backend/ml_assets/smoke_map/`).
The file with the heads (23.5 MB) is committed in `backend/ml_assets/smoke_map/` and is read
from there when `ASG_ML_ASSETS` points to a folder that has none. So is the file of the motion
reader, `motion_reader.pt` (8.3 MB). All three are used only if their sha256 matches the pins in
`mlcore/config.py`. Without the first two there is no map; without the third (in `GET
/api/health/`: `ml_assets.motion_reader`) the map of a video stays uncorrected, with a warning in
the log. The third file also names the other two that the reader was trained on, and is refused
with others. The backbone is under the **DINOv3 License**, not an open-source licence: its text
is in `ml_assets/smoke_map/LICENSE-DINOv3.md`, the main points in `THIRD_PARTY_NOTICES.md`.

**Which detector ran.** `analyze_media(...)["smoke_source"]` is `{"status":
"smoke_map" | "dbnet_confirmed" | "still_image" | "fallback" | "off", "detector",
"reason", "dbnet_stride"}`, for the smoke map also `"smoke_map_stride"` and
`"motion_reader": {"used", "reason"}`, where the reason says why it did not correct the map
(`a single frame has no motion` in a photo). If it was used, `"frames"` there counts the frames
with a map and `"frames_read"` those of them it looked at: the others had no trace of smoke, or it
rested on them. The worker stores `smoke_source` in the run's `_runtime` stash and the PDF report
prints it. When a file is missing or refused, the reason ends in `smoke map not used: <why>`. In
the same way `["vehicle_detector"]` is `{"model", "reason"}`; the worker also puts that model id
into `settings_snapshot.model`, which the report prints. `python -m mlcore.smoke_cver` prints the
decision; the launcher relays it (`smoke detector: smoke map (photos and videos)`, then the
device, the stride, the vehicle detector and whether helper boxes are on), its closing summary
says when a weaker detector is in use and how to fix that, and the self-test prints it above its
table. `ASG_SMOKE_SOURCE=cver` starts at the second detector, `unet` at the third.

`["smoke_detector"]` says the same to the reader of a result, in `GET /api/analysis/{id}`
as well (`null` for analyses from before): `{"source": "smoke_map" | "dbnet" |
"exhaust_roi" | "classical", "backup", "note"}` (`mlcore/run_notes.py`). When `backup` is
true, something stood in for a better part or did not work, and `note` says what in a plain
sentence, without file names and errors: a smoke detector that was not available or
failed, a missing `yolo11s.pt`, a vehicle detector that failed on every frame ("0 vehicles"
says nothing then) or on a tenth of them or more (some vehicles may be missing), a file of
which no frame could be processed. If only the motion reader is missing, refused or failed,
`note` says so and `backup` stays false, because the smoke map itself ran; there is no note
where it is switched off or left out by design. A detector chosen by a setting is no backup.
Before a run, `GET /api/health/` says whether both files of the map are there and match
(`ml_assets.smoke_map`; without them the app still works, so `status` stays `ok`), the same for
the second vehicle detector (`ml_assets.second_vehicle_detector`), and `GET /api/settings`
whether the next analysis will use it (`runtime.smoke_map`).

### Helper boxes: smoke of vehicles the detector is unsure about

A close or cropped vehicle, or one the detector has no class for (a tractor), often
gets a box, but below the vehicle threshold (0.35). Its smoke would belong to no
vehicle and the clip would stay silent. So boxes from 0.15 up to that threshold take
part in the smoke step, and nowhere else (`mlcore/smoke_helpers.py`):

- a helper box can only get a smoke region that no normal vehicle got;
- it is reported only when its vehicle is confirmed — in a video by the persistence
  rule, counted over all of that vehicle's boxes: either under a normal vehicle that it
  turns out to be, or as a vehicle of its own with the type `vehicle`, because the
  detector's label is a guess at that confidence (below 0.35, whatever the vehicle
  threshold is; a vehicle with boxes above it on half of its frames keeps their type);
- a vehicle confirmed this way is listed once, also when its normal boxes had formed
  several tracks; boxes in view at the same time stay different vehicles;
- all other helper boxes are dropped, with their files, and in a video on the smoke map also
  those of a confirmed vehicle whose smoke turns out to be another one's ("One owner for one
  plume", above).

With the smoke map they are on for photos and videos on every device. On the DB-Net
path they are on for videos on Apple GPUs (mps) only, and there the SmokeUNet must
then reach 0.7, not 0.5, for every region (`smoke_helper_confirm_min_prob`).

**A vehicle threshold above 0.35** is set by the admin or an API client
(`confidence_threshold`); the slider of the upload page leaves it alone.

- *With the smoke map* it leaves clean vehicles out of the list, but none that smokes:
  the boxes below it become helper boxes. On 182 development videos (102 clean, 80 with
  smoke) one clean one had an alarm at 0.50 that it did not have at 0.35, none did at 0.75,
  and none with smoke lost its alarm. For fewer alarms, use the sensitivity.
- *On the DB-Net path* helper boxes are off above 0.35, even when switched `on`, because
  there they would bring back the alarms of the boxes a stricter threshold leaves out: at
  0.75, false alarms on 14 clean tuning clips, picked because they are prone to them, fell
  from 11 to 4 without helper boxes and stayed at 11 with them. So a strict run also misses
  the smoke that only helper boxes would catch, as it did before they existed. The
  SmokeUNet threshold is 0.5 again there, so a slightly stricter vehicle threshold can show
  more smoke, not less: `sample_truck_smoking.mp4` has 1 confirmed vehicle at 0.35 and 2 at
  0.36.

`MLConfig.smoke_helper_boxes` is `auto` (the rule above), `on` or `off`;
`ASG_SMOKE_HELPER_BOXES` overrides it (a value it does not know is ignored, with a
warning). They are never used on the exhaust-ROI path, or at a vehicle threshold of 0.15
or less (no box left to help with). Every result says whether they were used:
`analyze_media(...)["smoke_helper_boxes"]` is `{"used", "failure"}`. The worker stores it
next to `smoke_source`, and the PDF report has a line about it when they were used.

An error in the helper step never fails the analysis. `failure` names it, whichever
part broke, and the rest of the run goes on without helper boxes (on the DB-Net path at
0.5; the frames before it keep their verdict at 0.7). What helper boxes had found by then
is still reported if it is confirmed, except when the error was in keeping track of them:
then none is.

**Final test on the DB-Net path**, scored once (28 December 2026): 295 real clips of 30
sampled frames each, on mps, at the default vehicle threshold, plate reading off.

| | Without helper boxes (0.5) | With helper boxes (0.7) |
|---|---|---|
| Smoky clips caught | 105 of 145 (72 %) | 113 of 145 (78 %) |
| … with the alarm on the right place | 105 of 145 | 113 of 145 |
| Clean clips with a false alarm | 30 of 141 (21 %) | 30 of 141 (21 %) |

(The other 9 clips show smoke outside the intended viewing conditions and are not
counted.) Eight more clips were caught and none was lost: 5.5 points, 95 %
interval 1.9 to 10.0. False alarms did not change: one went away, another
appeared, and **about one clean clip in five still raises one**. The place of an
alarm was judged on a coarse 8×6 grid. The boxes and the threshold were tested
together, so the gain cannot be split between them. The test covers neither CUDA
nor CPU, where that path has helper boxes off, nor any other vehicle threshold, nor
longer videos: the app samples up to 300 frames, and more frames give more chances for a
false alarm.

The rules for which boxes are one vehicle were corrected after that test. Run again
on the same 295 clips, the corrected code raises the same alarm on every clip; in five
of them it lists one smoking vehicle where two were listed.

The same run took 884 s with helper boxes and 813 s without, for 8,850 frames:
100 against 92 ms per frame, on a GPU that other jobs were using too.

### Fallback for videos: DB-Net regions confirmed by SmokeUNet

Used for videos when the smoke map cannot run. It replaced the SmokeUNet on a
fixed exhaust ROI under each vehicle: on real footage most of that path's smoky
catches rested on ground shadow, dirt or bodywork rather than the plume, and plumes
from vertical stacks above the cab were never inside the ROI. Per sampled frame
(`mlcore/smoke_cver.py`):

1. **DB-Net** (Chen & Peng 2023; the authors' "Coarse-to-fine" checkpoint,
   `mlcore/dbnet.py`) scores every 16×16 block of the whole raw frame.
   Regions are 8-connected groups of at least 2 blocks with P(smoke) ≥ 0.4.
2. Each region goes to **at most one vehicle**, by the rule of the smoke map
   (step 2 there).
3. The **SmokeUNet must agree**: it runs on the region's bounding box (+10 %)
   from the enhanced frame, and the region counts when at least one of its own
   pixels has probability ≥ 0.5 (≥ 0.7 in a run with helper boxes).
4. From there everything is as before: the persistence rule (4 hits, a run of
   3, 30 % of the track's frames), severity from the same features (measured
   on the confirmed region only — the overlay and the mask PNG show exactly
   that region), and plate reading for the vehicles flagged with smoke.

DB-Net runs on every sampled frame on a GPU (mps/cuda) and on every other one
on CPU, where a vehicle on the skipped frame keeps the previous frame's
confirmed region if its box overlaps a confirmed box with IoU ≥ 0.3
(`MLConfig.dbnet_stride`, `ASG_DBNET_STRIDE=1|2|auto`). All values are on
`MLConfig` (`cver_*`) and were chosen leave-one-scene-out on the tuning pool
with a rule fixed in advance (one clean false alarm counts as much as one
missed plume).

**Without the smoke map, still images use the exhaust-ROI SmokeUNet path** — and so
does a video that yields a single sampled frame. This path's evidence is multi-frame
confirmation and it has no validation on stills.

**Measured** on the real-footage protocol (`mlcore.training` evaluation: 112
tuning items from 52 scenes, scored leave-one-scene-out, and a 17-item final
test frozen beforehand and scored once). "Caught" means the alarm's evidence
lies on the plume, checked on raw and outlined crops and re-checked by a blind
reviewer. The two right-hand columns are what this fallback does: DB-Net +
SmokeUNet for the videos, the exhaust-ROI path for the protocol's still photos (3 in
the tuning pool, 2 in the final test). Scored as DB-Net + SmokeUNet everywhere, the
tuning pool would show one more catch (a still photo, 29/64 and 28/64). The table is
older than helper boxes: its stride 1 column is a run without them, and its final
test is a different, smaller one than above.

| | Exhaust-ROI SmokeUNet | DB-Net + SmokeUNet, stride 1 (GPU) | DB-Net + SmokeUNet, stride 2 (CPU) |
|---|---|---|---|
| Tuning pool: smoky items caught on the plume (64, 11 scenes) | 19/64 | **28/64** | 27/64 |
| Tuning pool: clean items with a false alarm (44) | 8/44 | **3/44** | 5/44 |
| Tuning pool: out-of-envelope tailpipe close-ups (4) | 0/4 | 0/4 | 0/4 |
| Final test: smoky items caught on the plume (3) | 1/3 | 1/3 | 1/3 |
| Final test: clean items with a false alarm (14) | 4/14 | 3/14 | 1/14 |
| Self-test sample videos, idle machine (Apple M4), processed frames/s | 21–26 (mps), 7.1–12.2 (CPU) | 8.7–11.6 (mps) | 7.7–11.2 (CPU) |

*Limits.* The tuning-pool gain rests on 64 smoky clips from 11 scenes; for
earlier versions of this rule the paired scene-clustered bootstrap interval of
the catch difference included zero, and the final test (3 smoky clips) ties on
catches, so the gain in catches is likely but not proven. False alarms fell
in both the tuning pool and the final test. Both systems miss a black tractor-pull stack
plume whose track is confirmed on too few frames (15 % < 30 %) and a single
still photo. On mps DB-Net cuts the sample clips from 21–26 to 9–12
processed frames/s; on CPU the every-other-frame stride keeps the previous
speed. DB-Net was trained on PoVSSeg (3,962 road-traffic images of buses,
trucks and cars); footage unlike that and unlike the protocol is untested, and
so are very small frames: a region's crop has no minimum size (the exhaust-ROI
path declines ROIs under its minimum side), which matters for low-resolution
video, outside the evaluated footage (mostly 854×480).

*Behaviour that differs from the exhaust-ROI path.*
- Severity is computed by the same functions on the confirmed region's crop
  and mask, but its bands were calibrated on exhaust-ROI masks and have **not
  been re-validated** on these masks (a region crop is often a whole plume).
- The admin **`smoke_mask_threshold` no longer affects video detection**:
  regions are confirmed at a fixed SmokeUNet probability of 0.5
  (`cver_confirm_min_prob`), or 0.7 with helper boxes; for videos the admin
  value only feeds the severity measurement. Still images use it as before.
- DB-Net is loaded only when this path runs. It then adds memory per worker
  process: about +0.45 GB resident on CPU and +0.2 GB on mps (measured on an Apple M4
  after loading and three frames).
- If DB-Net or its confirmation fails during a run (for example a GPU
  out-of-memory error), that frame keeps its vehicles, it and the rest of the
  run use the exhaust-ROI path, and `smoke_source` becomes a `fallback` naming
  the error and the frame.

**Weights and fallback.** The checkpoint (34 MB) is **not in the repository**:
the upstream code has no licence file, so it is downloaded from the authors'
Google Drive link by the launcher (phase "ML assets — DB-Net video smoke
detector"), by the Docker build (`--build-arg FETCH_DBNET=0` to skip; the
build never copies a local copy in, see `.dockerignore`) or by
`python tools/fetch_dbnet.py`, into `$ASG_ML_ASSETS/dbnet/` (default
`backend/ml_assets/dbnet/`; the launcher also honours `ASG_ML_ASSETS` from
`backend/.env`, and its status line the other model settings there, but not
`${VAR}` interpolation — write the value out), and kept only if its size and
sha256 match the pins (`mlcore/config.py`, provenance in `ml_assets/dbnet/SOURCE.md`). It is
read once and loaded from the verified bytes with `weights_only=True` and
`strict=True`. The download always checks the server's certificate; when Python
has no trusted certificates of its own (python.org's Python for macOS), it uses
certifi's from the virtualenv or the operating system's. When the checkpoint is
missing, fails its pin or cannot be loaded, or the SmokeUNet checkpoint is
unavailable (the classical fallback segmenter is not a validated confirmer),
**every media uses the exhaust-ROI path** and the result says why (`smoke_source`,
above).

## Configuration reference

### Environment variables (`backend/.env`, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | dev-only fallback string | Django secret key |
| `DEBUG` | `True` | only the exact string `"True"` enables debug mode |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost` | comma-separated |
| `CORS_ORIGINS` | Vite dev (5173) + preview (4173), both `localhost`/`127.0.0.1` | comma-separated allowed browser origins |
| `ASG_TRUSTED_PROXIES` | `0` | reverse proxies in front of Django that append to `X-Forwarded-For` (`REST_FRAMEWORK['NUM_PROXIES']`); decides the client address every per-IP throttle and the auth audit log use. `0` ignores the header (runserver / direct exposure); **the docker-compose stack must set `1`** (its nginx appends the real peer). Never set it above the real proxy count — the extra hop is client-written and escapes every rate limit. Non-integer values refuse to boot |
| `ASG_THROTTLE_ANON` | `60/min` | per client address, unauthenticated requests (DRF `anon` scope). All `ASG_THROTTLE_*` rates are `<count>/<period>` (`s`/`sec`/`second(s)`, `m`/`min`/`minute(s)`, `h`/`hour(s)`, `d`/`day(s)`); blank keeps the default, anything else refuses to boot (DRF alone would read `10/month` as ten per *minute*). Over the limit → `429`, `code="throttled"` |
| `ASG_THROTTLE_USER` | `600/min` | per signed-in user (DRF `user` scope) |
| `ASG_THROTTLE_LOGIN` | `10/min` | per client address, `POST /api/login` |
| `ASG_THROTTLE_REGISTER` | `20/hour` | per client address, `POST /api/register` |
| `ASG_THROTTLE_PASSWORD_RESET` | `5/hour` | per client address, `POST /api/password-reset` |
| `DATABASE_URL` | unset → `postgresql://asg:asg-local-dev@127.0.0.1:5432/autosmokeguard` with `DEBUG=True`; **required** with `DEBUG=False` | must be `postgres://`/`postgresql://` (anything else, `sqlite://` included, refuses to boot). Query parameters (`?sslmode=require`) go to psycopg; `connect_timeout` defaults to 10 s. With `DEBUG=False` the `.env.example` placeholder and the development password both refuse to boot. The launcher writes the URL it provisions into `backend/.env` |
| `DB_CONN_MAX_AGE` | `0` (`60` under gunicorn, set by `docker/entrypoint.sh`) | seconds a PostgreSQL connection stays open for reuse (health-checked first). Keep `0` with `runserver`/the launcher: it starts a new thread per connection, so kept connections pile up until PostgreSQL refuses new ones |
| `ASG_TEST_DB_NAME` | `test_<database name>` | name of the database the test runner creates on the same server |
| `ASG_DEV_PG_PORT`, `ASG_DEV_DOCKER_PORT`, `ASG_DEV_DB_NAME`, … | see `tools/dev_db.py` | launcher-only overrides for where it looks for / provisions the development database |
| `ASG_WORKER_THREADS` | `2` | analysis worker pool size |
| `ASG_WORKER_ENABLED` | `True` | `False` accepts uploads but never processes them (used by CI/tests) |
| `ASG_ML_ASSETS` | `backend/ml_assets` | override where `mlcore` looks for weights/datasets, including the plate-reading models in `anpr/` (copy them with their names unchanged: they are checked against sha256 pins). The smoke map's head is read from `backend/ml_assets` when that folder has none |
| `ASG_FORCE_CPU` | unset | `1`/`true`/`yes`/`on` forces `cpu`, skipping `cuda`/`mps` auto-detection |
| `ASG_SMOKE_SOURCE` | `smoke_map` | the smoke detector to start with; one that cannot run hands over to the next. `smoke_map`: photos and videos; `cver`: videos use DB-Net regions confirmed by the SmokeUNet, stills the exhaust-ROI path; `unet`: the exhaust-ROI path for everything |
| `ASG_SMOKE_MAP_STRIDE` | `auto` | run the smoke map on every (`1`) or every other (`2`) sampled frame of a video; `auto` = 1 on mps/cuda, 2 on CPU |
| `ASG_SMOKE_EXTRAS_ON_CPU` | unset → off | on a machine without a GPU the motion reader and the second vehicle detector of videos are left out; `1`/`true` runs them there too, which takes longer (self-test on the processor of the M4 MacBook Air, 31 December: 4.9 to 6.7 sampled frames a second with both, 6.4 to 6.8 without; a slower processor falls below 5 sooner). A Docker image has the second one only if it was built with `--build-arg FETCH_SECOND_DETECTOR=1` |
| `ASG_DBNET_WEIGHTS` | `<ASG_ML_ASSETS>/dbnet/Coarse2fine.pth` | DB-Net checkpoint (sha256-pinned; missing or wrong → exhaust-ROI path with the reason in `smoke_source`) |
| `ASG_DBNET_STRIDE` | `auto` | run DB-Net on every (`1`) or every other (`2`) sampled frame; `auto` = 1 on mps/cuda, 2 on CPU |
| `ASG_SMOKE_HELPER_BOXES` | unset → `auto` | Helper boxes in the smoke step: `auto` = on with the smoke map, on the DB-Net path on mps only; `on`/`off` (or `true`/`false`) replaces that rule |
| `ASG_WORKER_BOOTSTRAP` | unset | `False` disables the boot-time model warm-up and recovery sweep entirely. The launcher's setup steps (`migrate`, `import_sqlite`, `tools/seed.py`, sample media) always set it, so only the servers start the worker |
| `ASG_REPORT_TIME_ZONE` | blank → the server machine's zone | time zone printed in PDF reports, e.g. `Asia/Karachi`. The web page uses the viewer's own zone, so set this when the server runs elsewhere (a container is normally on UTC). An unknown name refuses to boot |
| `ASG_FRONTEND_URL` | `http://127.0.0.1:5173` | front-end base URL used in e-mailed password-reset links |
| `ASG_MEDIA_URL_TTL_SECONDS` | `21600` (6 h) | minimum lifetime of a signed `/media/` link. Positive integer; anything else refuses to boot |
| `ASG_MEDIA_URL_BUCKET_SECONDS` | `3600` | a link's `exp` is rounded *up* to a multiple of this so responses within one bucket return identical (cacheable) URLs; a link lives between TTL and TTL + bucket. Positive integer; anything else refuses to boot |
| `ASG_MEDIA_ACCEL_REDIRECT_PREFIX` | blank | blank: Django streams verified media itself (runserver, no proxy). Set to the nginx `internal` location (the docker-compose stack uses `/protected-media/`) to hand verified requests to nginx via `X-Accel-Redirect`. **Leave blank whenever clients reach Django directly** — with it set, Django returns an empty body and expects nginx to fill it. Must be an absolute path; anything else refuses to boot |
| `EMAIL_HOST` | unset (→ console if `DEBUG`, else dummy + check warning `asg.W001`) | SMTP server; setting it selects the SMTP backend |
| `EMAIL_PORT`, `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD` | `587`, empty, empty | SMTP port and credentials |
| `EMAIL_USE_TLS`, `EMAIL_USE_SSL` | `True`, `False` | only the exact string `"True"` enables; SSL wins over TLS |
| `EMAIL_TIMEOUT` | `10` | SMTP socket timeout, seconds |
| `DEFAULT_FROM_EMAIL` | `AutoSmokeGuard <no-reply@autosmokeguard.local>` | sender of outgoing mail |
| `EMAIL_BACKEND` | smtp if `EMAIL_HOST`, else console if `DEBUG`, else dummy | override the Django mail backend |
| `SECURE_SSL_REDIRECT`, `SECURE_HSTS_SECONDS`, `SESSION_COOKIE_SECURE`, `CSRF_COOKIE_SECURE` | production defaults | only read when `DEBUG=False` |

The maximum upload size is not an environment variable: administrators set it in System Settings (`SystemSetting.max_upload_mb`, default 512 MB).

### `SystemSetting` fields (UC-09, `GET`/`PATCH /api/settings`)

See the data-model table above for the full field list; `PATCH` requires
`role=admin` (else `403 admin_required`) and stamps `updated_at`/`updated_by`.
The response also includes a read-only `runtime` block: `device`
(`mps`/`cpu`/`cuda`), `detector_model` (the vehicle detector a new analysis uses),
`smoke_map` (whether it uses the smoke map or one of its stand-ins),
`segmenter_mode` (`unet`/`classical`),
`yolo_weights_present`, `segmenter_weights_present`, `worker_threads`, and
`smoke_detector` (the name of the active smoke detector), and `model_metrics`
(the `dice`/`iou`/`pixel_accuracy` of the backup segmenter SmokeUNet from
`ml_assets/metrics.json`, not of the smoke map; `null` if it has not been generated).

## The `sysconfig` → `system_config` naming decision

Django apps live at the project root, which Python puts first on `sys.path`.
A package literally named `sysconfig` there shadows the **standard-library**
`sysconfig` module, and `zoneinfo` imports it during Django start-up — so
naming the app directory `sysconfig` makes Django refuse to boot at all, with
`AttributeError: module 'sysconfig' has no attribute 'get_config_var'`
(the ML stack hits the same collision independently: `torch._dynamo.config`
calls `sysconfig.get_config_var()` on import, which is why `mlcore/_compat.py`
carries its own defensive guard — see `mlcore/README.md`).

The fix: the directory is `system_config`, while
`system_config.apps.SystemConfigConfig` pins `label = 'sysconfig'`. Everything
SDS-facing keeps the documented name — the app label, the
`sysconfig_system_setting` table, model references written as
`'sysconfig.SystemSetting'`, and management commands such as `manage.py
makemigrations sysconfig`. Only the Python **import path** differs
(`from system_config.models import SystemSetting`).

## Running tests

The suite runs on PostgreSQL — the same server `DATABASE_URL` (or
`backend/.env`, or the development default) points at. Django's test runner
creates and drops `test_<database name>` on it, so the role needs `CREATEDB`
(the launcher's `asg` role has it). If the server cannot be reached the run
stops at once with the URL it tried (password redacted) instead of erroring
in every test.

```bash
cd backend
source .venv/bin/activate        # or backend\.venv\Scripts\activate on Windows
pytest                           # full suite
pytest -m slow                   # includes test_real_pipeline_end_to_end (the real networks on a file of sample_media)
pytest tests/test_analysis.py -k tc14   # one file / one test
pytest --cov=. --cov-report=term-missing   # coverage (pytest-cov is installed)
```

`tests/conftest.py` provides `api` (unauthenticated `APIClient`), `auth_client`
/ `admin_client` (JWT-authenticated, minted directly against SimpleJWT — see
`BUILD_PLAN.md` gauntlet item G6 for the open question of switching this to a
real `POST /api/login`), `sample_files` (real byte-accurate JPEG/PNG/MP4/AVI
payloads), and an autouse `tmp_media` fixture that points `MEDIA_ROOT` at a
throwaway per-test directory. `tests/test_*.py` map onto the project's TC-01
through TC-15 test-design IDs; see `docs/TRACEABILITY.md` for the exact
function names and pass/fail status.

### Importing data from an old version

Only needed for a copy of the project from before it used PostgreSQL, which
kept its data in a `db.sqlite3` file. SQLite is not supported as a database.

```bash
python manage.py migrate
python manage.py import_sqlite db.sqlite3     # any path to a pre-PostgreSQL db.sqlite3
```

The file is only read (opened read-only and copied through SQLite's backup
API), the target must be migrated and hold no users yet, and everything is
loaded in one transaction with a per-model row check inside it — on any
failure PostgreSQL is left exactly as it was. Success writes
`db.sqlite3.imported` next to the file; the launcher runs the same command
with `--auto` and skips files that already have that marker. `contenttypes`,
`auth.permission` (both recreated by `migrate`), `admin.logentry` and
`sessions` are not copied. Media files need no migration: stored paths are
relative to `MEDIA_ROOT`.

`python -m mlcore.selftest` is a separate, non-pytest end-to-end check that
exercises the real pipeline against the bundled sample files and asserts the
NFR budgets directly (see `mlcore/README.md`).
