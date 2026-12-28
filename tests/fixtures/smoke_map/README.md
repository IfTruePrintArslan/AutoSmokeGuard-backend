# Fixtures of the smoke map

`video_rule_cases.json`: worked cases of the rule that decides on a video (`mlcore/tracking.py`,
`mlcore/smoke_unowned.py`), each with its reason. `tests/test_smoke_unowned.py` runs them.

## Reference answers (`mlcore/smoke_map.py`)

`reference.npz` holds what the original implementations answer, recorded once on a
CPU: `timm` 1.0.32 for the vision transformer and the training code for the head.
`mlcore` re-declares both, and `tests/test_smoke_map.py` requires the same answers from
it.

- `plain/<picture>/<head>`, `plus/<picture>/<head>` — P(smoke) per 16×16 patch,
  float32, for two small random networks, three pictures of different shapes and two
  heads each. Networks and pictures are not stored: `tests/tiny_smoke_map.py` makes
  them from fixed seeds. `plus` has the gated MLP of the published "plus" versions.
- `published/features`, `published/class token` — every 16th (4th) number the
  published backbone gives for one picture of `tiny_smoke_map.py`. The test that uses
  them is skipped where the downloaded file is missing.

Random numbers and samples of model outputs, no weights. To record them again, load
the tensors of `tiny_smoke_map.py` into `timm`'s `vit_small_patch16_dinov3.lvd1689m`
(`vit_small_plus_patch16_dinov3.lvd1689m` for `plus`), created with the sizes in
`BACKBONES` and without pretrained weights.
