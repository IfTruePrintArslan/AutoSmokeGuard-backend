# Sample media sources

Provenance for sample files that come from outside this project. The older
files (`sample_truck_smoking.mp4`, `sample_car_clean.mp4`,
`sample_bus_smoking.jpg`, `sample_street_clean.jpg`) are derived from COCO128
and are described in `README.md`.

## `sample_car_smoking_plate.jpg` -- real Pakistani car and plate (CC0), synthetic smoke

| | |
|---|---|
| What it shows | A white Honda hatchback, front view, Pakistani plate `AFB 769` (ICT-Islamabad), legible (about 80 px wide in this 640x640 file). The car emits no smoke in the original. |
| Real vs synthetic | **The car, the road and the plate are real. The smoke is synthetic**: a sooty plume composited at the front-right, low on the road (front-view photo, so this is not a real tailpipe position; the plume is deliberately modest, severity LOW) by `tools/make_samples.py` (`build_plate_sample`), the same fractal plume model as the other samples. The dataset's copy is greyscale. |
| Source | Kaggle dataset `muhammadaizaz1/pakistani-number-plates-yolov11`, https://www.kaggle.com/datasets/muhammadaizaz1/pakistani-number-plates-yolov11 |
| File used | `images/5f7b2ded-DSC_0870_JPG.rf.f2e1b0fe0e481ece2b62c7ed5d620c02.jpg` (the set is a Roboflow export, so photos are 640x640 and may be augmented) |
| Author | Dataset publisher "muhammadaizaz1" on Kaggle |
| Licence | CC0 1.0 Universal (public domain dedication), as listed on the Kaggle dataset page; no attribution required |
| Date fetched | 2026-12-01 (via `python tools/fetch_plpcd.py --detection-set`) |
| Changes made | Plume composited, re-saved as JPEG quality 90. Nothing else. |
| Reproduce | `python tools/make_samples.py --only-plate --plate-source ml_assets/datasets/pk_plate_det/images/5f7b2ded-DSC_0870_JPG.rf.f2e1b0fe0e481ece2b62c7ed5d620c02.jpg` |
| Self-test | `python -m mlcore.selftest` asserts a `read` or `uncertain` plate on any file named `*_plate*` when the plate runtime is available. |
