# Fine-tuning the shipped SmokeUNet on real smoke — experiment plan (phase 2)

Status (2026-12-01): **Stages 0–2 were run. No candidate beat the shipped model, so Stage 3
(PoVSSeg cross-validation) was not run.** The shipped `smoke_unet.pt` is unchanged. The sections
below are the plan exactly as it was executed; times in "Cost" are estimates, except where
marked measured. The full write-up lives under the data root at
`uni-out/finetune/REPORT_phase1_phase2.md`, with per-run outputs in `uni-out/finetune/runs/`.

## Results (round 1, `--fold all`, held-out clips through the product)

Clip columns are held-out smoky clips caught (gate a) and false alarms on clean / busy-traffic /
close-up clips. Placebo is vertical-down `pd|squash|area` on the 74 source-clean pairs (5 clips;
pass = p_clip < 0.05). Selftest is the behavioural checks plus `sample_car_clean.mp4` = 0.

| model | smoky | clean | busy traffic | close-up | placebo AUC | selftest | verdict |
|---|---|---|---|---|---|---|---|
| **shipped** | **5/18** | **4/20** | **3/8** | 1/12 | **0.817** (p 0.033) | pass | reference |
| C0 ×3, synthetic only | — | — | — | — | — | — | no candidate: no epoch beat shipped |
| R1 ×3, LR 1e-4 | 3, 3, 3 /18 | 3, 4, 3 | 0, 0, 0 | 3, 4, 3 | 0.766, 0.752, 0.803 | 2 of 3 | fails (a) |
| R2 ×3, LR 3e-5 | 3, 3, 3 /18 | 5, 4, 2 | 1, 1, 0 | 4, 3, 2 | 0.732, 0.753, 0.734 | 2 of 3 | fails (a) |
| RF ×3, + Roboflow | 3, 3, 3 /18 | 5, 6, 4 | 2, 2, 1 | 3, 4, 3 | 0.773, 0.782, 0.813 | 0 of 3 | fails (a), (c) |
| SCR ×1, from scratch, **95.3 min measured** | 3/18 | 4 | 2 | 2 | 0.767 (p 0.068) | fail | fails (a), (b), (c) |

Every candidate loses the same two vertical-stack clips, both from one source video
(`src_ia_dieselpull`). Busy-traffic false alarms fall while close-up false alarms rise. The paired
smoky delta vs shipped is [−0.21, 0.00] for all of them. SCR seeds 2 and 7 were not run (it was
not close). The Kamonyi (Rwanda) sanity photo: no model, shipped included, flags the emitting car.

## What is being tested

Starting from the shipped `ml_assets/smoke_unet.pt` (sha256 `1d2b1de1…`, SmokeUNet, 1,964,097
params), does a short, low-LR fine-tune where every batch is ~75% the original smoke_synth 2.0.0
tiles and ~25% real smoky frames catch more held-out smoky clips **without** more false alarms
and **without** losing the placebo result — at three seeds?

## Data (fixed by `finetune_splits.json`)

| pool | train-eligible | held out | split unit |
|---|---|---|---|
| smoke_synth 2.0.0, seed 1337 | 2,800 train tiles (every tile once per epoch) | 700 val (guards) | as generated; verified byte-identical to regeneration |
| PoVSSeg | 99–100 per fold (`--fold k`), 130 for `--fold all` | 30 test per fold + ~20 inner-val (early stopping) | the published scene-grouped 5 folds, 123 near-dup groups, none split |
| realvid_masks | 112 frames, 17 clips, **1 source** (`src_ia_smoketypes`) | 38 frames of `src_px_exhaust_pipe_closeup` — never trained (it is in the eval holdout) | source video |
| roboflow_smoke_masks (`--pools …,roboflow`) | 927 frames, 419 scene groups | 93 frames, 47 groups (inner-val) | `gid` (a photo and its exporter replicas) |

**roboflow_smoke_masks** (box-prompted SAM masks over Roboflow `smoke-detection-jseop-sggue`,
466 source photos, 73% greyscale) sits at the **large-plume** end — median 8.7% of frame, none
below 0.3% — so it cannot teach the tiny distant plumes PoVSSeg has. Its share of the real draws
is its own flag (`--pool-weights povsseg=0.4,realvid=0.3,roboflow=0.3` in arm RF), and selection
averages the per-pool inner-val losses so its 93 val frames cannot swamp PoVSSeg's 20. NCC audit
with it included: 1,282 trainable frames × 86 eval media, 0 at identity (≥ 0.90); the highest
Roboflow matches (0.85 `A301_trabant_twostroke_berlin`, 0.78 `NC_pexels_x5_rear_gravel`,
0.77 `N043_…`) were inspected and are unrelated scenes (low-frequency luminance coincidence).

**"Car Smoke Detection" (Roboflow, 857 images) is not used.** Its class 2 ("No Emission") is a
vehicle box, and its emission classes are often vehicle boxes too: against the product
detector at IoU ≥ 0.5, 43% of class-1 and 28% of class-3 boxes on the 107 un-augmented images
coincide with a vehicle (75% for class 2). Its 750 train images are 4-way mosaics (Roboflow
augmentation), so a filename `gid` cannot keep a source photo on one side of a split. Box-prompted
SAM on these boxes would label bodywork as smoke — the failure the first export's README
documents. Usable core if wanted: the ~65 emission boxes on the 107 originals that do not
coincide with a vehicle (≈ 30 masks after the gate's 45% survival rate).

**Real-video positives come from one source, and that is accepted.** realvid_masks has masks
from two source videos and one of them supplies four held-out smoky clips, so every real-video
positive comes from `src_ia_smoketypes` (one recording). It is used in full for training; there
is nothing to hold out by source, so real-video generalisation is measured only by the held-out
clips (gate a). The allow-list guard stays: `finetune_data.TRAIN_ALLOWED_SOURCES` is the only
way a source can reach a batch, and any other source raises `ContaminationError`.

**Real negatives (contingent, pre-approved).** If the Stage-1 pilot shows clean or busy-traffic
false alarms rising, a real-negative pool may be added — built only from sources disjoint from
every held-out evaluation clip (the same allow-list and NCC contamination check as positives)
and recorded in the candidate's `dataset_manifest`. Today only 28 clean crops qualify (from the
allow-listed source); the other 769 realvid negative crops come from forbidden sources.

The evaluation corpus is never trained on: allow-list policy in `finetune_splits.json`
(`eval_exclusion`), enforced in code (`ContaminationError`), and audited by NCC (phase 1: max NCC
0.751 over 86 eval clips/fixtures × 262 trainable frames; identity threshold 0.90).

## Arms (all: `--batch 16 --epochs 8 --patience 3 --warmup 1`, guards at defaults)

| arm | flags | why |
|---|---|---|
| **C0** control | `--real-fraction 0` | same schedule and selection, synthetic only: separates "real data helped" from "more low-LR training helped" |
| **R1** primary | `--real-fraction 0.25 --lr 1e-4 --freeze-encoder-epochs 1` | the approved design |
| **R2** low LR | `--real-fraction 0.25 --lr 3e-5 --freeze-encoder-epochs 1` | the approved alternative LR |
| **RF** Roboflow | R1 + `--pools povsseg,realvid,roboflow --pool-weights povsseg=0.4,realvid=0.3,roboflow=0.3` | the R1 recipe with the large-plume real pool added |
| **SCR** from scratch | `--init scratch --epochs 49 --lr 1e-3 --warmup 3 --lr-floor 0.02 --patience 10` + the data of the best fine-tune config (RF's pools and weights unless RF is worse) | same SmokeUNet, random init, the shipped model's full budget and `train_unet.py` schedule; the shipped model is only the guard reference. Seed 1337 first; seeds 2024 and 7 only if it passes or comes close |
| R3 (contingent) | R1 + `--l2sp 1e-3` | only if R1/R2 trip the synthetic guards on most epochs |

Seeds **1337, 2024, 7** (HANDOFF §1.4's replication seeds); the synthetic set is always the
seed-1337 generation, so `Rx(s) − C0(s)` is a matched-seed difference.

## Stages

**Stage 0 — evaluation harness parity (done in phase 1, CPU).** The scripts behind the
reference numbers lived in deleted or ephemeral scratchpads (`evalvid.py` no longer imports;
the MLOP lane's backend path is gone). They are now committed code in `mlcore/training/`:

* `eval_clips.py` — every holdout clip goes through the product's own `analyze_media` with the
  product's default `MLConfig` (only the segmenter weights and device swapped), so the
  four-condition rule, the resolution-scaled blob floor and the persistence gate are the
  product's code. Source-clustered bootstrap as `holdout_ship.py` (same seed and draw order).
* `eval_placebo.py` — port of `placebo2.py` + `plc_stats.py` (vertical-down/up and disjoint
  lateral controls; the published `squash` readout plus the product's `segment_many` readout).
* `eval_povsseg.py` — port of `pov_cache.py` + `pov_analyse.py` (ms-mean, block-16 IoU,
  cross-fitted threshold, paired CI and sign test); refuses a fold model that saw its test images.

Clip lists, splits and sources come from `finetune_splits.json` (`eval_clips`,
`placebo_clips`); media from `--data-root` / `ASG_ML_DATA_ROOT`. The MLOP lane itself is kept
verbatim, as a record, in `$ASSETS/uni-out/finetune/mlop/`.

**Parity on the shipped model (CPU)**: see the phase-1 report's harness section for the numbers.
Clip gates reproduce 5/18, 4/20, 3/8 exactly (identical CIs; per clip, all 39 match the
lane's live run).

**Stage 1 — pilot (1 run).** R1, `--fold all`, seed 1337. Check timing, guard behaviour,
selected epoch, then run every gate on it. Go/no-go before spending the rest.

**Stage 2 — ship candidates (9 runs).** {C0, R1, R2} × `--fold all` × 3 seeds. Score gates
(a)–(c) on all nine. An arm proceeds only if **all three seeds** pass (a), (b) and (c). If none
does, stop and record the negative result — Stage 3 is not run.

**Stage 3 — PoVSSeg 5-fold CV for each surviving arm (15 runs per arm).** 5 folds × 3 seeds.
Every PoVSSeg image is scored by a model that never trained on it nor selected on it. C0 needs
no CV (it never trains on PoVSSeg): its `--fold all` models are scored on their 130
non-inner-val images.

## Commands

```bash
BE=<backend checkout>                                # base weights, smoke_synth, candidates (gitignored)
ASSETS=${ASG_ML_DATA_ROOT}                           # the out-of-repo corpus (HANDOFF section 4)
CODE=$BE
RUNS=$ASSETS/uni-out/finetune/runs                   # durable, outside git
PY=$BE/.venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.75
df -h /                                              # >= 3 GiB free before each run

ft () {  # ft <tag> <fold> <seed> <arm flags...>
  local tag=$1 fold=$2 seed=$3; shift 3
  ( cd $CODE && $PY -m mlcore.training.finetune_unet train --tag $tag --fold $fold --seed $seed \
      --base $BE/ml_assets/smoke_unet.pt --synth-root $BE/ml_assets/datasets/smoke_synth \
      --out-dir $BE/ml_assets --report-dir $RUNS --batch 16 --epochs 8 --patience 3 --warmup 1 "$@" \
      > $RUNS/$tag.log 2>&1 )
}
C0=(--real-fraction 0)
R1=(--real-fraction 0.25 --lr 1e-4 --freeze-encoder-epochs 1)
R2=(--real-fraction 0.25 --lr 3e-5 --freeze-encoder-epochs 1)

# Stage 1
ft r1_all_s1337 all 1337 "${R1[@]}"
# Stage 2
for s in 1337 2024 7; do
  ft c0_all_s$s all $s "${C0[@]}"; ft r1_all_s$s all $s "${R1[@]}"; ft r2_all_s$s all $s "${R2[@]}"
done
# Stage 3 (surviving arm X in {r1,r2})
for s in 1337 2024 7; do for k in 0 1 2 3 4; do ft X_f${k}_s$s $k $s "${X[@]}"; done; done
```

Candidates land as `$BE/ml_assets/smoke_unet.candidate_ft_<tag>.pt` (gitignored). Exit code 2
means no epoch beat the base model under the guards — a result, not a crash; it is recorded in
`$RUNS/<tag>.json`.

Evaluation per candidate (after Stage 0; one heavy job at a time, never during training):

```bash
cd $CODE
# (a) clip gates: holdout smoky / clean / busy traffic through the product, CIs + paired delta vs shipped
$PY -m mlcore.training.eval_clips run --name <tag> --weights <cand.pt> --out $RUNS/clips_<tag>.json
$PY -m mlcore.training.eval_clips score --results shipped=$RUNS/clips_shipped.json <tag>=$RUNS/clips_<tag>.json \
    --reference shipped --expect-shipped shipped --out $RUNS/clips_table_<tag>.json
# (b) placebo on source-clean positives, shipped and candidate on the identical pairs
$PY -m mlcore.training.eval_placebo run --models shipped=$BE/ml_assets/smoke_unet.pt <tag>=<cand.pt> \
    --out $RUNS/placebo_<tag>.json
$PY -m mlcore.training.eval_placebo score --rows $RUNS/placebo_<tag>.json --subset source_clean
# (c) selftest + sample_car_clean.mp4 with the candidate, live file untouched:
T=$(mktemp -d); ln -s <cand.pt> $T/smoke_unet.pt; ln -s $BE/ml_assets/yolo11n.pt $T/yolo11n.pt
( cd $CODE && ASG_ML_ASSETS=$T $PY -m mlcore.selftest )      # SELFTEST PASSED, sample_car_clean smoke 0
# (d) PoVSSeg 5-fold CV (CV arms only): each fold model scores only its own test fold
$PY -m mlcore.training.eval_povsseg run --cv $BE/ml_assets/smoke_unet.candidate_ft_X_f{fold}_s<seed>.pt \
    --out $RUNS/pov_X_s<seed>.npz
$PY -m mlcore.training.eval_povsseg score --rows shipped=$RUNS/pov_shipped.npz X=$RUNS/pov_X_s<seed>.npz \
    --reference shipped
```

## Acceptance (all must hold at every one of the 3 seeds)

| gate | measure | pass |
|---|---|---|
| (a) | holdout clips, product four-condition rule (scaled blob floor) + persistence | smoky > 5/18, clean ≤ 4/20, busy traffic ≤ 3/8 |
| (b) | placebo vertical-down AUC (`pd|squash|area`, plus the continuous mean-prob readout), clip-clustered p, source-clean positives | p_clip < 0.05, and not below shipped's on the same subset beyond its CI |
| (c) | `mlcore.selftest` with the candidate | passes; `sample_car_clean.mp4` 0 smoke |
| (d) | PoVSSeg 5-fold CV, block-16 IoU 960×540, cross-fitted threshold | **reported only**: paired per-image delta vs shipped with bootstrap CI and sign test; never the selection criterion |

Why "source-clean positives" for (b): a candidate trains on `src_ia_smoketypes`, so placebo
pairs from that source's clips would measure memorisation. Of HANDOFF's 81 vertical-down pairs
(6 clips), 74 (5 clips, 4 sources) are already source-clean; only `A_ia_bmw_blacksmoke`'s 7 drop
out. Shipped is re-scored on the same 74 so the comparison is matched.

Every number is reported with its n and a 95% CI: clip gates as counts with a source-clustered
bootstrap CI and the paired delta vs shipped; across seeds as min/median/max. A candidate that
passes the count rule but whose paired delta CI includes zero is reported as exactly that.

## Cost

Basis: the shipped model's own log, 68 s/epoch on MPS for 2,800 + 700 tiles at batch 16.
A fine-tune epoch at 25% real is 233 batches instead of 175 (+33%), plus ~2 s of real
validation; startup (real crops + enhance) ~15 s; one base evaluation ~15 s.

| item | per unit | units | total |
|---|---|---|---|
| R1/R2 run, ≤8 epochs at ~92 s | ≤ 13 min | 1 pilot + 6 + up to 30 | — |
| C0 run, ≤8 epochs at ~70 s | ≤ 10 min | 3 | 0.5 h |
| RF run (measured on R1: 11–16 min) | ≤ 17 min | 3 | ≈ 0.8 h |
| **SCR run**, 49 epochs (233 batches) — **measured 95.3 min** for seed 1337 (97–181 s/epoch, slower while CPU eval shared the machine) | **≈ 1.6 h** | 1 (+2 only if it comes close) | **≈ 1.6 h; ≈ 4.8 h for 3 seeds** |
| Stage 1 + 2 training | | 9 | **≈ 1.9 h** |
| Stage 3 training, per surviving arm | 13 min | 15 | **≈ 3.3 h** |
| eval per ship candidate (clips ≈ 5 min, placebo ≈ 3 min, selftest ≈ 1 min) | ≈ 9 min | 9 (+ shipped parity) | ≈ 1.5 h |
| PoVSSeg CV scoring | ≈ 1 min / fold model | 15 per arm | ≈ 0.25 h |

Worst case (both arms survive): ≈ 8.5 h GPU training + ≈ 2 h evaluation, sequential. If no arm
survives Stage 2: ≈ 1.9 h + 1.5 h. Disk: 7.9 MB per candidate (≤ 330 MB total). RAM: ≈ 2 GB
per training process (synthetic cache ≈ 0.9 GB, real crop contexts 0.85–1.0 GB).
