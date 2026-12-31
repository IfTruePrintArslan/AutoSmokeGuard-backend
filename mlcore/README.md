# `mlcore` — the AutoSmokeGuard ML layer

Technical reference for the package that implements UC-05 (vehicle detection)
and UC-06 (smoke segmentation, intensity, severity). This document is for a
reader who wants to understand or retrain the models, not just call them; for
the HTTP-facing behaviour see `backend/README.md`.

`mlcore` has no Django import at module scope — it is a standalone Python
package that a plain script can `import mlcore` and run. The web layer calls
exactly one function, `mlcore.analyze_media`, from `analysis/worker.py`.

## Module map

| Module | Responsibility |
|---|---|
| `config.py` | `MLConfig` dataclass (every tunable knob), asset paths (`ML_ASSETS_DIR`, weight file locations), torch device selection (`cuda` > `mps` > `cpu`, `ASG_FORCE_CPU=1` override) |
| `_compat.py` | Import-time guard that re-binds the real stdlib `sysconfig` module if a same-named package shadows it before `torch`/`torchvision`/`ultralytics` import (see "The `sysconfig` collision" below) |
| `preprocess.py` | Image/video loading, frame iteration with sampling and time caps, CLAHE + bilateral-denoise frame enhancement |
| `detector.py` | `VehicleDetector` — thin wrapper over an Ultralytics YOLO model restricted to COCO classes `{2: car, 3: motorcycle, 5: bus, 7: truck}`; computes the exhaust ROI under each detection; `detect_with_helpers` also returns the boxes below the vehicle threshold, for `smoke_helpers`. Weights: `yolo11s.pt` with the smoke map, `yolo11n.pt` otherwise. `SecondVehicleDetector` adds, in videos on the smoke map, the vehicles a model trained on Objects365 sees and the first one does not; it never looks at two sampled frames in a row, its boxes of the first serve on the second as well, and after four looks for nothing it looks at every fourth at most, unless it follows a vehicle of its own (`yolo26l_objects365.pt`, downloaded at setup; description: `backend/README.md`, "Smoke map") |
| `model.py` | `SmokeUNet` — the segmentation network architecture |
| `segmenter.py` | `SmokeSegmenter` — loads `SmokeUNet` checkpoints, runs batched inference, and falls back to a classical CV heuristic when no checkpoint is present |
| `intensity.py` | Turns a probability mask into `area_ratio` / `mean_opacity` / `edge_density` / `darkness` / `compactness` / `largest_blob_ratio` / `largest_blob_pixels` features; `smoke_density` (the detection-floor score); `map_severity_score` (the severity of a smoke map region) and `severity_score` (of any other), see "Severity" below; `classify_severity` (inclusive band edges); `cut_score` (the two decimals people see, never in another band; smoke map only); `aggregate` (worst-case-present media verdict) |
| `tracking.py` | `VehicleTracker` — greedy IoU association of detections into per-vehicle tracks across sampled frames, plus `track_is_persistent`, the rule that decides whether a vehicle's smoke responses persisted long enough to count (see "Why one firing ROI is not an emission" below) and, on the smoke map, were strong enough together |
| `listing.py` | `duplicate_tracks` — after the smoke decision, finds tracks that are one vehicle boxed twice (IoU >= 90% in every shared frame, at least two of them; a photo has one) so it is listed once. `joined_tracks` does the same with the smoke map, where also a vehicle the tracker lost and found again, and a clean track of a smoking vehicle, are one entry. Neither affects the alarm or any severity |
| `smoke_map.py` | The smoke map: DINOv3 ViT-S/16 (Siméoni et al. 2025, frozen, published weights) re-declared in plain torch, plus the ten small heads trained for this project, averaged: P(smoke) per 16×16 patch of the whole raw frame, which in a video of several sampled frames has at most 1,800 of them. Two sha256-pinned files; the backbone is downloaded, the one with the heads committed (`ml_assets/smoke_map/SOURCE.md`) |
| `smoke_motion.py` | The motion reader: corrects the smoke map of a video by what moves. `VideoMotion` lays up to five sampled frames before and after each one onto it (homographies, not across a cut), turns the difference to their median into a picture on a thread of its own, and keeps no more frames than that needs; `MotionReader` runs five small heads trained for this project on the map's own backbone, on the frame and on that picture, and corrects the map's logits. A map without a trace of smoke stays as it is and costs none of that; nor does the map after one that it hardly changed, which gets the same change. One sha256-pinned file, committed (`ml_assets/smoke_map/SOURCE.md`); without it, and on a machine without a GPU (`smoke_extras_on_cpu`), the map works alone. The numbers must be those of the training code, a copy of which is in `tests/smoke_motion_reference.py`; only the pictures of videos nearer to 4:3 than to 16:9 (so of 3:2 ones too) and of squarer ones are smaller than there, at most 600 patches |
| `smoke_map_source.py` | The smoke source for photos and videos: regions of the smoke map (in a video patches ≥ 0.2, ≥ 2 of them) → one vehicle each → a record with the region's mask and its strength (in a video also with its regions one by one, for `plumes.py`). A video's vehicle smokes when its regions persist (on some 30 sampled frames in a row, if it is seen on more, or as a puff of 6 frames with 4 in a row) and the mean strength over its 6 strongest frames (12 with a map on every other one) is ≥ 0.70 (behind the motion reader ≥ `smoke_motion_min_strength`; below a `frame_sample_rate` of 5 the 30, the 6 and both counts of a puff grow by 5 / rate); a photo's when one region reaches 0.50. Smoke in a photo that belongs to no box is reported from 0.60 on, as type `unidentified`. Description: `backend/README.md`, "Smoke map" |
| `smoke_unowned.py` | Smoke without a vehicle in a video, with the smoke map only: regions that no box owns, on every sampled frame, joined over time; what has ≥ 4 of them, 3 in a row, and a mean strength ≥ 0.70 (behind the motion reader ≥ `smoke_motion_unowned_min_strength`; over 6 regions at three sampled frames a second, 12 at 25 or 30 fps, 24 at 60; twice as many with a map on every other frame) is one finding of type `unidentified`, with one record a frame from all its regions there, reported only when no vehicle and no helper box of the video smokes. Behind the motion reader, when nothing else raised an alarm, chains of all regions, whoever owns them, are judged the same way by `smoke_motion_any_owner_min_strength` (0.95). It also keeps the finding's pictures during the scan. Rule and reasons in the module |
| `weights.py` | Weight files used only when their bytes match a pinned sha256, and a reader for the `safetensors` format |
| `threads.py` | `submit`: gives work to a thread pool, or does it at once where no pool takes any more because the server is ending while a video is still under analysis. For the thread of `smoke_motion.py` and for the three that draw the pictures of a result in `pipeline.py` |
| `dbnet.py` | DB-Net (Chen & Peng 2023) block smoke detector re-declared on torchvision's ResNet-50: sha256 check of the downloaded checkpoint, `weights_only=True` strict loading, cached per device, P(smoke) per 16×16 block of a raw frame. The checkpoint is not committed (`ml_assets/dbnet/SOURCE.md`) |
| `smoke_cver.py` | `RegionSource`: what region-based smoke sources share — regions of a block grid, their owners, stride with carry-over, helper boxes. `CVerSource`: the **fallback for videos** when the smoke map cannot run: DB-Net regions (blocks ≥ 0.4, ≥ 2 blocks) → one vehicle each (overlap wins; else nearest bottom edge of a box above the region, < 150 px at 960×540; else a plume up to one box height above the box) → kept when ≥ 1 region pixel has SmokeUNet ≥ 0.5 (≥ 0.7 in a run with helper boxes). Still images (and videos with a single sampled frame) then use the exhaust-ROI path. `python -m mlcore.smoke_cver` prints the launcher's status line. Numbers: `backend/README.md`, "Fallback for videos: DB-Net regions confirmed by SmokeUNet" |
| `smoke_helpers.py` | Helper boxes, with the smoke map on every device, on the DB-Net path on Apple GPUs (mps) only: vehicle boxes from confidence 0.15 up to the vehicle threshold that take part in the smoke step alone and are reported only when their smoke is confirmed, under a normal vehicle or as type `vehicle`. An error in this step switches it off for the rest of the run and is named in the result. On the DB-Net path they are off above a vehicle threshold of 0.35: a stricter one would turn the boxes it leaves out into helper boxes and bring their alarms back. `result["smoke_helper_boxes"]` says whether a run used them. Rule in the module; numbers: `backend/README.md`, "Helper boxes" |
| `annotate.py` | Draws vehicle boxes, smoke overlays and severity chips onto frames for the PDF/UI artifacts: `draw_findings` with the smoke map, `draw` with the other sources |
| `plumes.py` | One owner for one plume, in videos with the smoke map only: follows every plume through the video; of the vehicles with smoke only those that overlap a plume of their own on ≥ 4 sampled frames keep it, so one that drives through the smoke of another is listed as clean, and what it had of that smoke goes to its owner on every frame with a box of the owner. Never changes whether there is an alarm. Rule and reasons in the module |
| `pictures.py` | With the smoke map: which frames become pictures (the first one is the frame with the highest severity score; none without smoke if there is one with it), and what `draw_findings` shows on them, with the names of the result page ("Truck 1") |
| `pipeline.py` | `analyze_media` — the single entry point; orchestrates detection → smoke regions per vehicle (`_smoke_gate` picks the source: `smoke_map_source`, else `smoke_cver` for videos, else the exhaust-ROI path with its density gate; `result["smoke_source"]` records which and why, `result["vehicle_detector"]` which YOLO weights found the vehicles; if the map fails twice on a frame, the whole file is analysed again without it, or with the map alone if the motion reader failed; an error of DB-Net switches the rest of that run to the exhaust-ROI path) → **persistence confirmation** → number-plate reading for vehicles with smoke (stage `reading plates`, progress 76–88) → artifact writing → progress reporting for one image or video |
| `run_notes.py` | `result["smoke_detector"]`: which smoke detector made the result, whether something stood in for a better part or did not work, and what, in a plain sentence for the reader of the result |
| `plates/` | Number-plate reading: Pakistani plate text rules (`formats.py`), multi-frame combination (`combine.py`), the ONNX plate detector/OCR wrappers and runtime check (`detector.py`, `ocr.py`, `runtime.py`), the per-vehicle crop bank (`crops.py`) and `PlateReader` (`reader.py`) |
| `selftest.py` | `python -m mlcore.selftest` — runs the real pipeline against the bundled sample files (`backend/sample_media_real/` with the smoke map, `backend/sample_media/` with the other sources, or `--media DIR`), asserts the NFR budgets, the clean/smoking expectations per file, and (for files named `*_plate*`, e.g. `sample_car_smoking_plate.jpg`) a `read`/`uncertain` plate when the plate runtime is available |
| `training/synth_dataset.py` | Procedural dataset generator |
| `training/train_unet.py` | Training loop, loss, dataset class, augmentation |
| `training/evaluate.py` | Threshold sweep, `metrics.json` writer, per-group breakdown |
| `training/finetune_unet.py` | Fine-tune (or retrain from scratch) `SmokeUNet` on a fixed synthetic/real mix; guards against curriculum loss; writes only `smoke_unet.candidate_ft_<tag>.pt` with an embedded provenance manifest; `build-splits` and NCC `audit` subcommands. Plan and results: `training/FINETUNE_PLAN.md` |
| `training/finetune_data.py` | The committed split manifest (`finetune_splits.json`): PoVSSeg folds, real-video source allow-list, Roboflow scene groups, evaluation corpus and never-train list; record selection with a hard contamination guard; product-shaped real crops; the mixed batch sampler |
| `training/eval_clips.py` | Clip-level acceptance through the product's own `analyze_media` (four-condition rule, scaled blob floor, persistence): held-out smoky / clean / busy-traffic counts with source-clustered CIs and paired deltas |
| `training/eval_placebo.py` | Placebo control: exhaust ROI vs the same window moved down/up/sideways, clip-clustered AUC and permutation p |
| `training/eval_povsseg.py` | PoVSSeg block-16 IoU with a cross-fitted threshold and paired CIs; refuses images a checkpoint trained or selected on |
| `training/eval_stats.py` | The published estimators (seeds and draw order) shared by the three harnesses |

## The dataset: procedurally synthesised smoke on real street photography

There is no public, pixel-labelled dataset of vehicle exhaust smoke, and
hand-labelling one was out of scope. `mlcore/training/synth_dataset.py`
(generator version `1.4.0`) instead *synthesises* supervision:

- **Backgrounds are real photographs.** Crops are drawn from the COCO128
  image set (`ml_assets/datasets/coco128`). 52% of crops are the *exhaust
  ROI* under a COCO-labelled vehicle — the exact same lower-band,
  side-expanded, aspect-squashed geometry `VehicleDetector.exhaust_roi`
  computes at inference time — so there is no synthetic-to-real geometry gap.
  38% are arbitrary aspect-squashed crops of any photo; 10% are a fully
  procedural asphalt/sky gradient (used when COCO128 is unavailable).
- **Plumes are fractal.** A 5-octave fractal-Brownian-motion field is shaped
  by an anisotropic cone (`plume_shape`) that widens with distance from the
  tailpipe, then bent (`curl`), skewed (`shear`) and pushed through a
  turbulence displacement field (`turbulence_warp`) so no two plumes are the
  same triangle.
- **Opacity is solved, not guessed.** For each sample, `make_plume_alpha`
  solves the global opacity so the thresholded mask hits a sampled target
  coverage (4–26% of the tile for positives), which keeps label-area
  statistics controlled while appearance still varies across the whole
  opacity range.
- **Colour is contrast-checked against the local background.** Four emission
  palettes (`black`, `grey`, `white`, `blue_grey`) are sampled and, if none
  clears a minimum luminance separation of 58 grey levels against the
  background *under the plume*, the colour is pushed until it does — an
  invisible label is never written.
- **Hard negatives are 25% of the set.** Within that quarter: 32% road dust
  (a translucent brown cloud using the same plume-alpha machinery but wider
  and fainter), 26% under-vehicle shadow (a soft dark ellipse), 20%
  directional motion blur, 22% a plain, untouched background. 20% of
  *positive* samples additionally carry a distractor (dust or shadow) placed
  so it cannot overlap the labelled plume. Without these, the network learns
  "any soft grey blob is smoke."
- **Backgrounds are photo-disjoint between train and val.** A background
  photo used in `train` is never used in `val` (`VAL_BACKGROUND_FRACTION =
  0.20`, partitioned once with its own seeded RNG), so the validation score
  cannot be inflated by memorised backgrounds.
- **Photometric and sensor realism** are applied last: brightness/contrast/
  white-balance jitter, Gaussian sensor noise, optional defocus blur, and a
  55% chance of a JPEG re-encode round-trip at a random quality (58–94).

Regenerate it with:

```bash
python -m mlcore.training.synth_dataset --train 1600 --val 400 --seed 1337
```

The bundled checkpoint was trained on the default sizes: 1600 train / 400 val
(2000 total, 1516 positive / 484 negative per `metrics.json`). The dataset
lives at `ml_assets/datasets/smoke_synth/`, is **~263 MB**, is **gitignored**,
and is bit-for-bit reproducible from `--seed 1337` (every sample is drawn from
`np.random.default_rng([seed, split_id, i])`, so a partial regeneration is
also reproducible).

## `SmokeUNet`

A compact encoder-decoder U-Net, defined in `mlcore/model.py`:

- 4 encoder stages (`DoubleConv` = `conv3x3 → BN → ReLU` twice) at widths
  `base, 2·base, 4·base, 8·base` with 2×2 max-pool downsampling, a
  `16·base` bottleneck, and 4 decoder stages using bilinear upsample +
  skip-concatenation back down to `base`, then a 1×1 conv head producing a
  single logit channel.
- `base=16` → **1,964,097 parameters** (confirmed in `ml_assets/metrics.json`,
  field `params`).
- Input: `(N, 3, 256, 256)`, ImageNet-normalised RGB. Output: `(N, 1, 256,
  256)` raw logits — callers apply `sigmoid` themselves.
- The output head is initialised with a RetinaNet-style prior
  (`_init_head_prior`, default `positive_rate=0.09`) so the untrained network
  starts near the dataset's true positive-pixel rate instead of ~50%
  everywhere, saving several epochs that would otherwise be spent undoing a
  bad initialisation.

## Training recipe

`python -m mlcore.training.train_unet` (defaults shown):

| Setting | Value |
|---|---|
| Epochs | up to 60, early-stopped after 10 epochs without a new best val Dice |
| Batch size | 16 |
| Optimizer | AdamW, `lr=1e-3`, `weight_decay=1e-4` |
| LR schedule | 3-epoch linear warmup, then cosine annealing to 2% of peak |
| Loss | `BCEDiceLoss` — `0.5 · BCEWithLogitsLoss + 0.5 · (1 − batch Dice)` |
| Gradient clipping | max norm 5.0 |
| Device | auto (`cuda` > `mps` > `cpu`) |
| Seed | 1337 |

The checkpoint on disk (`ml_assets/smoke_unet.pt`) was trained at
`2026-09-22T00:25:39+0500` on `mps`. Its best epoch is recorded inside the
checkpoint payload (`epoch`) alongside the full per-epoch history and the
dataset manifest it was trained against.

### The four fixes needed to reach the 0.80 NFR

The NFR (SRS non-functional requirement) is ML accuracy ≥ 80%. Four specific
bugs/design choices stood between an early version of this pipeline and that
number; all four are documented in code comments at the point they were
fixed, and are summarised here because they are the most instructive part of
the ML work.

1. **Batch-aggregated Dice instead of per-image Dice.**
   `train_unet.py`'s `BCEDiceLoss` computes the Dice term over the *whole
   batch's* pooled true/false positives, not as a mean of per-image Dice
   scores. A quarter of the dataset is deliberately empty (hard negatives).
   Per-image Dice on an empty mask is `smooth / (Σprobs + smooth)`: even a
   near-perfect prediction of `sigmoid(logit) ≈ 0.0025` summed over 65,536
   pixels evaluates to a Dice of ~0.006 — the *worst* possible score for what
   is functionally a correct prediction. Averaging that over many empty
   images before optimising drags every logit toward saturation and wrecks
   recall on the positives. Batch aggregation makes an empty mask contribute
   only its false positives to the denominator, which is both correct and
   proportionate, and is exactly the micro-Dice reported as the accuracy
   metric (`ConfusionAccumulator.metrics`, `train_unet.py`).

2. **Raising the mask-alpha cutoff above the augmentation noise floor.**
   `synth_dataset.py`'s `MASK_ALPHA_CUTOFF = 0.35` (previously 0.15). A pixel
   blended at alpha `a` over a background differs from that background by
   roughly `a · |smoke_colour − background|` grey levels. With the enforced
   58-grey-level colour/background contrast floor, a cutoff of 0.35 puts the
   label boundary at ~20 grey levels of change — comfortably above sensor
   noise and JPEG artefacts. The earlier 0.15 cutoff produced boundaries
   around 7 grey levels, below the noise floor the augmentation itself adds,
   which capped achievable Dice no matter how long the model trained.

3. **The smoothstep alpha remap.** A raw fractal-Brownian-motion cone decays
   so gradually that the region where alpha crosses the label cutoff is tens
   of pixels wide — a 10% error in the network's estimate then moves the
   predicted outline a long way, and the model tends to find the plume but
   paint an under-confident halo the label excludes. `make_plume_alpha`
   remaps the density through a smoothstep (`base = base² · (3 − 2·base)`,
   after clipping between two sampled percentile bounds) so the plume gets a
   defined body with a soft but *bounded* fringe — closer to how dense
   exhaust actually looks near the pipe than an infinitely diffuse veil.

4. **The augmentation bug that reflected the image but zero-filled the
   mask.** `train_unet.py`'s `SmokeSegDataset._augment` applies a random
   rotation/scale via `cv2.warpAffine`. Image and mask must use the *same*
   border-fill mode for the newly exposed corners; an earlier version
   reflected the image (`BORDER_REFLECT_101`) but left the mask's border mode
   at the OpenCV default (zero-fill). Any reflected smoke pixel in a rotated
   corner was then silently labelled background — a training signal telling
   the network "this looks like smoke, but it isn't." Both `cv2.warpAffine`
   calls now use `borderMode=cv2.BORDER_REFLECT_101`.

### Measured metrics (`ml_assets/metrics.json`, quoted exactly)

```
model: SmokeUNet, params: 1,964,097
trained_at: 2026-09-22T00:25:39+0500
device: mps
best operating threshold: 0.60 (selected by best F1 over a sweep of 0.30–0.70 in steps of 0.05)

val @ threshold 0.60:
  iou        0.673865
  dice       0.805161
  pixel_acc  0.970401
  precision  0.846444
  recall     0.767717
  f1         0.805161

val @ threshold 0.50 (the segmenter's runtime default):
  iou        0.673265
  dice       0.804732
  pixel_acc  0.970014
  precision  0.836091
  recall     0.775640
  f1         0.804732

val_dice_per_image: 0.750576   (reported for transparency; NOT the accuracy metric — see fix #1 above)

nfr_target: 0.80
nfr_met:    true
evaluation_seconds: 3.89
```

Per-group breakdown (400 validation samples: 302 positive, 98 negative split
across four hard-negative kinds):

| Group | Samples | Pixel accuracy | False-positive rate | Dice | IoU |
|---|---|---|---|---|---|
| positive | 302 | 0.964933 | 0.011804 | 0.822062 | 0.697882 |
| negative:dust | 35 | 0.995152 | 0.004848 | — | — |
| negative:motion_blur | 21 | 0.963327 | 0.036673 | — | — |
| negative:plain | 20 | 0.995856 | 0.004144 | — | — |
| negative:shadow | 22 | 0.989700 | 0.010300 | — | — |

Motion-blur negatives have the highest false-positive rate of the four
(3.7%) — directional blur is the hard-negative type closest in appearance to
a wispy real plume — but it is still an order of magnitude below the
positive-class miss rate. The full 9-point threshold sweep (0.30–0.70) is
stored in `metrics.json`'s `threshold_sweep` array; Dice is essentially flat
across it (0.8021–0.8052), while precision rises and recall falls
monotonically as the threshold increases — the operating point is a
precision/recall trade-off, not a sharp peak.

To reproduce these numbers: `python -m mlcore.training.evaluate` (recomputes
every metric from the checkpoint rather than trusting the training loop's
cached numbers, and overwrites `ml_assets/metrics.json`).

## The `largest_blob_ratio` gate

At inference, `pipeline.py` only reports a smoke region when **all** of
these floors clear, on the segmenter's raw probability mask for that
vehicle's exhaust ROI:

| Floor | Constant | Value | Purpose |
|---|---|---|---|
| Total thresholded area | `MIN_SMOKE_AREA_RATIO` | 0.02 | Filters stray pixels every model produces on a hard crop |
| Largest connected-component area | `MIN_SMOKE_BLOB_RATIO` | 0.018 | Ratio gate — see below |
| Largest connected-component size, pixels | `smoke_blob_floor(frame_shape)` | `clamp(1024 × H·W / (854·480), 64, 1024)` | Rejects the tiny-ROI "plumes" behind busy-traffic false alarms; see "The resolution-scaled blob floor" below |
| Combined density score | `MIN_SMOKE_DENSITY` | 0.15 | Rejects a plume that is large but transparent/textureless/pale |
| ROI side | `MIN_MEASURABLE_ROI_SIDE` | 12 px | Declines to measure (vehicle kept, `smoke_not_measured`) |

`largest_blob_ratio` (computed in `intensity.extract_features`, "share of the
ROI taken up by the single biggest 8-connected component") is the gate that
does the real work. Measured over the bundled sample media, false
activations on clean vehicles are scattered speckle along the bumper line —
individually tiny, but summing to more total area than a genuine plume
occupies in the very large ROI of a bus. Real smoke is one coherent mass;
segmentation speckle is many small ones, and total area alone cannot tell
them apart.

The measured split that set the 0.018 floor (`pipeline.py`, comment on
`MIN_SMOKE_BLOB_RATIO`):

- Clean vehicles: largest blob ≤ **0.0169** of the ROI (49 ROIs measured).
- Smoking vehicles: largest blob from **0.0207** (the bus sample) up to
  **0.153** (the truck sample).

The floor sits at 0.018, between the two. **The margin on the bus sample is
modest: 0.0207 clears the 0.018 floor by only ~15%, and the floor itself
clears the clean-vehicle maximum by only ~6.5%.** This is a calibration
point measured against the current checkpoint and the current sample media —
not a law of nature — and it **must be re-measured if the segmenter is
retrained**, since a retrained network's probability calibration on the bus
crop specifically is not guaranteed to reproduce 0.0207.

As of this writing, running `ASG_SMOKE_SOURCE=unet python -m mlcore.selftest`
against the five bundled sample files (on `mps`) passes all checks with these gates
in place (including the resolution-scaled blob floor and the severity score):
`sample_bus_smoking.jpg` reports 1 smoke region (high), `sample_car_clean.mp4`
(0 of 49 vehicle judgements) and `sample_street_clean.jpg` report 0, and
`sample_truck_smoking.mp4` reports 17 smoke judgements across its sampled
frames (moderate), and `sample_car_smoking_plate.jpg` reports 1 smoke region (low) with plate `AFB769` read — all within the NFR budgets (see "Performance" below).

With the default source, the smoke map, the self-test uses `sample_media_real/`, real
footage: it finds the smoke in all four smoking files and none in the two clean ones. The
smoke in the three smoking files of `sample_media/` is painted (`sample_media/SOURCES.md`);
the map, trained on real smoke, gives it a probability below 0.03 and reports none.
No file with a legible plate shows real smoke, so with the map the self-test expects no
plate reading.

## The resolution-scaled blob floor

The largest blob must reach 1024 px on an 854×480 frame; smaller frames get a
proportionally smaller floor (by frame area, never below
`MIN_SMOKE_BLOB_PIXELS` = 64), larger frames keep 1024. Busy-traffic false
alarms came from small, distant vehicles (confirmed tracks: median 70 px wide)
whose "plume" is a few hundred pixels painted on an upsampled tiny ROI; real
alarms come from large, close vehicles (median 469 px). On a source-held-out
split (18 smoky / 20 clean real clips, never used for tuning), clean-clip
false alarms fell from 9/20 to 4/20 (busy traffic 7/8 → 3/8) with the same
5/18 smoky clips alarmed. The floor is not scaled *up* for large frames: the
failure depends on the ROI's own pixel count, and scaling up cut correct
PoVSSeg (1080p+) detections from 15 to 5 of 90. Cost: distant smokers are no
longer judged at all. Evaluation harnesses must call `smoke_blob_floor()`;
`MIN_SMOKE_BLOB_PIXELS` alone no longer describes the product.

## Severity

Every smoke region gets a severity score (stored as `intensity`).
`classify_severity` bands it with the admin's `severity_low_max` /
`severity_moderate_max` (defaults 0.50 / 0.65, both edges inclusive — the same
rule as `SystemSetting.severity_for`); the media verdict is the worst band present.

**The smoke of a vehicle on the smoke map** (`map_severity_score`), all its regions
together:

    size + 0.3 × ln(ratio) + 0.5 × ln(P / (1 − P)), then moved onto the scale of the bands

`size` is the logarithm of the smoke's share of the picture, growing slower beyond a fifth
of it: such a cloud is mostly near the camera. `ratio` is its size beside the vehicle's
box, up to four boxes; smoke without a vehicle is measured as if a box took 30 % of the
picture. `P` is the mean of the map inside the smoke: it is a little less sure of thin smoke
than of thick smoke, and counts for little. The two raw scores that part faint from clear and
clear from thick smoke become the default band edges (`MAP_SCALE`). Smoke never scores 0, and
only thick smoke that fills the picture comes near 1. On 1067 photo and 230 video regions
graded by eye it picks the right band for 53 % and 55 %, as the mean over the three grades;
the formula below for about 30 %, and a second grading of 60 of the photos, made without
seeing the first, agrees with it on 72 %. Of 136 whole videos graded by eye, whose severity
is that of their strongest frame, 71 % get the right band. The formula was chosen on the
same material. Known limits: faint smoke in a photo comes out as "moderate" more
often than as "low", and a cloud that covers more than a fifth of the picture often as "high"
although it is faint (9 of 20) or only clear (112 of 184). The measurements are taken from the
region threshold on, P ≥ 0.2.

The stored `intensity` has two decimals, cut and not rounded (`cut_score`), so that the
number people see and its band agree: 0.649 is 0.64 and "moderate", 0.6531 is "high" and
therefore 0.66.

**Regions of the other two detectors** (`severity_score`):

    detector confidence × (0.6 × size + 0.4 × darkness)

where `size` is the plume area, log-scaled from 64 px (0) to 16384 px (1) at
the 854×480 reference (smaller frames scaled up), and `darkness` is
1 − mean luminance inside the plume. It replaced `smoke_density`, which
is still the `MIN_SMOKE_DENSITY` detection floor but could not grade
severity: the U-Net is saturated inside its mask, so 146 of 149 regions came
out "moderate", its correlation with ground-truth plume coverage was 0.06,
and false alarms scored higher than real smoke. Held-out validation of the
new score: rank correlation with ground-truth smoke coverage 0.33
[0.14, 0.50] over PoVSSeg ROIs (old 0.06); ROIs on real smoke score above
ROIs off it, AUC 0.80 [0.69, 0.90] (old 0.62); real-clip regions spread
50/56/13 low/moderate/high (old 1/117/1) while clean-clip false-alarm
regions are 62/18/1. Known limits: wide-angle stills skew low (plumes there
are small and the vehicle detections less confident), and the real-vs-false
clip AUC (0.70) has a CI spanning 0.5 with only 5 held-out sources.

## Why one firing ROI is not an emission

The floors above decide whether **one** exhaust ROI in **one** frame looks
like smoke. Combining those decisions into a verdict is a separate problem, and
for most of this project's life it was solved with `any(...)`: a single firing
ROI anywhere in a clip made the whole clip "smoking".

That cannot work at this scale. A single clean-traffic clip in the evaluation
corpus yields **359 vehicle ROIs**, and the shipped checkpoint's per-ROI false
alarm rate on clean vehicles is 12.8% at matched scale (35.3% on distant
traffic). Even a hypothetical 1% per-ROI error gives `1 - 0.99**359 = 97%`
clip-level false alarms. Measured: **12 of 12** clean-traffic clips were
reported smoking, one at `high` severity on clear daylight highway footage.
Six retraining attempts had already failed to beat the shipped checkpoint on
the product path; the aggregation, not the model, was the binding constraint.

`tracking.py` replaces it. Detections are associated into per-vehicle tracks
(greedy IoU, one missed frame of tolerance), and a vehicle counts as emitting
only when its smoke **persisted**: `MIN_SMOKE_TRACK_HITS` firing observations,
`MIN_SMOKE_TRACK_RUN` of them consecutive, over at least
`MIN_SMOKE_TRACK_FRACTION` of the frames that vehicle was visible for. The
media is reported as smoking when at least one vehicle clears that bar; when
none does, the run's responses are discarded and it reports no smoke, with its
masks and preview overlays removed so the artifacts agree with the verdict.
A still image has one frame and therefore no persistence evidence, so an image
keeps the per-ROI decision unchanged. (On the smoke map the rule has one condition
more, the vehicle's mean strength, and it judges every vehicle by itself: the
responses of those that fail are discarded also when another vehicle passes.)

Measured on 65 real clips, shipped checkpoint unchanged, clip level:

| | rear_tailpipe | vertical_stack | motorbike | negative | negative_closeup | negative_hard | per-vehicle FP |
|---|---|---|---|---|---|---|---|
| `any(...)` (was) | 14/15 | 6/6 | 0/1 | 12/12 | 14/28 | 2/3 | 51.9% |
| persistence (now) | 11/15 | 4/6 | 0/1 | 11/12 | 6/28 | 0/3 | 9.0% |

Read that honestly. Recall fell (20/22 to 15/22) and clean **close-up**
vehicles improved a lot (14/28 to 6/28), as did the tyre-smoke clips (2/3 to
0/3). Dense distant traffic barely moved, and that is arithmetic rather than
tuning: those clips carry a median of 54 tracked vehicles each, so even at a
5.6% per-vehicle false-positive rate the question "is *any* vehicle smoking"
comes back yes with probability `1 - 0.944**54 = 96%`. No "exists a vehicle
with property X" rule is clean on a 54-vehicle scene until the per-vehicle
error is below roughly 0.1%. What did improve for those clips is the number
that governs what an operator is shown: the per-vehicle false-positive rate,
down 5.8x. The full derivation, the parameter sweep and one rejected
alternative that looked much better and turned out to be a vehicle counter in
disguise are in the `MIN_SMOKE_TRACK_*` comment block in `pipeline.py`.

## The classical fallback

When `ml_assets/smoke_unet.pt` is missing, unreadable, or fails to load,
`SmokeSegmenter` falls back to a hand-written computer-vision heuristic
(`segmenter.py`, `_segment_classical`) so the product degrades rather than
dies. It combines three cues **multiplicatively** (so a candidate must
satisfy all three, not just one):

- **Achromaticity** — exhaust smoke is low-saturation grey/black/white;
  painted bodywork and vegetation are not.
- **Dark-channel haze prior** — the classic single-image dehazing cue; a veil
  of smoke raises the per-pixel channel minimum.
- **Texture loss** — smoke hides high-frequency structure behind it, so local
  gradient energy falls below the region's own median. This is the cue that
  makes the heuristic usable at all: without it, sharp white lettering on a
  bus (achromatic and bright) outscores the actual plume.

The candidate is then also required to be a compact, localised blob rather
than filling the whole ROI (`CLASSICAL_MAX_AREA_RATIO = 0.32`) and to stand
out from its own surrounding ring by a fixed margin (`CLASSICAL_RING_MARGIN
= 0.28`) — a road surface looks identical just outside the candidate region,
a real plume does not.

**Measured performance: 13% recall at a 7% false-alarm rate**, found by
sweeping the three gate thresholds over the bundled sample media (23 smoking
exhaust ROIs, 14 clean ones) and picking the point that maximises recall
while heavily penalising false alarms. This is documented in code as a
"safety net, not a detector": hand-crafted colour/haze/texture cues genuinely
cannot separate exhaust smoke from sunlit asphalt (both are achromatic,
bright and smooth), which is the whole reason this project trains SmokeUNet.
The gates are deliberately tuned to *under*-report — a missed plume in a
degraded deployment is considered far less damaging than falsely flagging a
clean vehicle. Every result carries `SmokeSegmenter.mode` (`"unet"` or
`"classical"`) so the API, the UI and the PDF report can say which one
produced it (`AnalysisDetail.segmenter_mode` in the API contract); `mlcore.selftest`
also treats the smoke expectations as warnings rather than hard failures when
the classical fallback is in use.

## Performance (NFRs)

`mlcore/selftest.py` gates two NFRs directly against the real pipeline run
over the bundled sample files (`MAX_IMAGE_SECONDS = 10.0`, `MIN_VIDEO_FPS =
5.0`). A run of the exhaust-ROI source (`ASG_SMOKE_SOURCE=unet`, `sample_media/`) on this
machine (`mps`) measured:

| Sample | Kind | Frames | Seconds | FPS | Verdict |
|---|---|---|---|---|---|
| `sample_bus_smoking.jpg` | image | 1 | 0.37 s | — | PASS (< 10 s) |
| `sample_street_clean.jpg` | image | 1 | 0.42 s | — | PASS (< 10 s) |
| `sample_car_smoking_plate.jpg` | image | 1 | 0.07 s | — | PASS (< 10 s); asserts a `read`/`uncertain` plate |
| `sample_car_clean.mp4` | video | 24 | 1.46 s | 16.5 | PASS (≥ 5 fps) |
| `sample_truck_smoking.mp4` | video | 24 | 1.21 s | 19.9 | PASS (≥ 5 fps) |

These numbers are for one machine and one run — reproduce with `python -m
mlcore.selftest`, or `python -m mlcore.selftest --json` for the full raw
result dicts.

The two sources with a network for the whole frame are slower: DB-Net + SmokeUNet
reaches 8.7–11.6 processed frames/s on the same machine. The smoke map's frames a
second are in the passage "Speed" of the backend's `README.md`.

## The `sysconfig` collision

`mlcore` is imported from inside a Django project whose app package is named
`system_config` specifically *because* a package literally named `sysconfig`
at the project root shadows the standard-library `sysconfig` module (see
`backend/README.md` for the full story). `torch._dynamo.config` calls
`sysconfig.get_config_var()` during import and raises `AttributeError` if
`sysconfig` resolves to anything but the real module — a failure that
cascades through `torchvision` and `ultralytics`. `mlcore/_compat.py`'s
`ensure_stdlib()` is a belt-and-braces runtime guard against the same class
of problem: if some other shadowing package ever reappears on `sys.path`
before `mlcore` is imported, it re-binds the real stdlib module directly from
the interpreter's stdlib directory rather than failing. It is a stopgap, not
a substitute for not naming a package `sysconfig`.

## Regenerating the dataset and retraining

```bash
# 1. Regenerate the synthetic dataset (deterministic from --seed; ~263 MB, gitignored)
python -m mlcore.training.synth_dataset --train 1600 --val 400 --seed 1337

# 2. Train (writes ml_assets/smoke_unet.pt and ml_assets/training_curve.png)
python -m mlcore.training.train_unet

# 3. Evaluate on the val split and refresh ml_assets/metrics.json
python -m mlcore.training.evaluate

# 4. Sanity-check the real pipeline end to end, including the two NFRs
python -m mlcore.selftest
```

A fast smoke run for iterating on the generator or the training loop itself:

```bash
python -m mlcore.training.train_unet --limit 200 --epochs 2
```

After retraining, re-run `mlcore.selftest` and re-check the
`largest_blob_ratio` floor in `pipeline.py` against the new checkpoint's
behaviour on `sample_bus_smoking.jpg` specifically — see "The
`largest_blob_ratio` gate" above.

## Model rollback

The current checkpoint on disk (`ml_assets/smoke_unet.pt`) has SHA256:

```
1d2b1de19102d8d66584bf7440839cfb04d7a8ffb449d5f1fdfce9c0692a354f
```

It can be replaced with the previous checkpoint (SHA256 `3cda307e550d3b9ea591f75194f31ca5eb7401d11b1df28540dcc9484266194a`, saved at git commit f7ed668) without any code changes, using:

```bash
git show f7ed668:ml_assets/smoke_unet.pt > ml_assets/smoke_unet.prev.pt
```

**Alternative: evaluate with a custom checkpoint without moving files.** `mlcore.config.MLConfig.segmenter_weights` accepts an absolute path override; pass it when instantiating the config to test a checkpoint from anywhere on disk, then save it to `ml_assets/smoke_unet.pt` only when validated.
