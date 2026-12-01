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
- `grids.npz` — DB-Net "Coarse-to-fine" P(smoke) per 16×16 input block for
  every sampled frame, float16 (as the evaluation cached them), one array per
  video stem. Model outputs on this repository's own clips, not weights.

`tests/test_cver_parity.py` feeds the same frames, boxes and grids to the
product code with the real SmokeUNet and requires the same confirmed set on
every frame and the same verdict. The truck clip exercises the
above-the-cab clause (every confirmation there is a plume above the box);
the overlap and distance clauses are covered by `tests/test_cver_rules.py`.

Re-record only together with a new evaluation of the operating point.
