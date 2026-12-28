# Parity fixture for the video smoke source (`mlcore/smoke_cver.py`)

Recorded once, on CPU, with the offline replay the evaluation scored — its own
region, assignment, confirmation, stride carry-over and persistence code, not
`mlcore.smoke_cver` — on the two bundled sample videos
(`sample_media/sample_truck_smoking.mp4`, `sample_media/sample_car_clean.mp4`):

- `parity.json` — per sampled frame: the frame index, the product detector's
  vehicle boxes (`[x, y, w, h, confidence, type]`), and for DB-Net stride 1
  and 2 the indices of the detections whose region the SmokeUNet confirmed;
  per video the media verdict after the persistence rule. `recipe` lists the
  operating point (it equals the `MLConfig` defaults).
- `parity.json` also records, per sampled frame, the sha256 of the decoded
  frame (`frame_sha256`) and every owned region's reference SmokeUNet result
  (`regions`: `[region index, vehicle, max probability, pixels >= 0.5]`).
- `grids.npz` — DB-Net "Coarse-to-fine" P(smoke) per 16×16 input block for
  every sampled frame, float16 (as the evaluation cached them), one array per
  video stem. Model outputs on this repository's own clips, not weights.

`tests/test_cver_parity.py` feeds the same frames, boxes and grids to the
product code with the real SmokeUNet and requires the same confirmed set on
every frame and the same verdict. The truck clip exercises the
above-the-cab clause (every confirmation there is a plume above the box);
the overlap and distance clauses are covered by `tests/test_cver_rules.py`.

Re-record only together with a new evaluation of the operating point.

**Recorded on arm64 macOS.** x86-64 Linux decodes these clips with up to 4 grey
levels of difference on ~95 % of the pixels (the bundled FFmpeg), which moves a
region's SmokeUNet maximum by up to 0.153; with identical frames the platforms
agree to 0.0025. The parity tests therefore let a region whose reference
maximum is within 0.2 of the 0.5 threshold (2 of 77) confirm differently, and
require every other region and the resulting per-frame sets to match exactly
(`tests/test_cver_parity.py`, `BORDERLINE`). The grid comparison runs only on
frames that decode byte-identically to the recording.

## `before_helper_boxes.json`

Whole `analyze_media` results, and the names of the files they wrote, recorded
with the code just before helper boxes existed (commit bd31425) on two scripted
clips, with DB-Net on every frame (GPU) and on every other one (CPU). No model
output: the three networks are scripted. `tests/test_smoke_before_helper_boxes.py`
requires the same results from a run without helper boxes and says how to record
them again.
