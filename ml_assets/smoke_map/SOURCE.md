# Smoke map — provenance

The smoke detector for photos and videos (`mlcore/smoke_map.py`): a published
vision transformer, unchanged, and a small head trained for this project. In
videos a second kind of head corrects it by what moves (`mlcore/smoke_motion.py`).

| File | In git | Size (bytes) | sha256 |
|---|---|---|---|
| `dinov3_vits16.safetensors` | no, downloaded at setup | 86,362,376 | `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040` |
| `smoke_map_head.pt` | yes | 23,481,569 | `ba6e0d672e49cbdc0c581ae7af06e29600d485e2c7fadf47b58be8666572b721` |
| `motion_reader.pt` | yes | 8,334,481 | `76b8729d51170a875735680a504775621c5be80f5802563b00ef3cbca312e7a0` |
| `LICENSE-DINOv3.md` | yes | 7,503 | `25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e` |

The three sha256 values of the weights are pinned in `mlcore/config.py`; a file
that does not match is not loaded.

## Backbone

- **Model:** DINOv3 ViT-S/16, pretrained by Meta on LVD-1689M. Siméoni et al.,
  "DINOv3", 2025, <https://arxiv.org/abs/2508.10104>.
- **File:** `model.safetensors` of
  <https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m>, revision
  `3bf4720a82ec2066db88137180ff1f83a675cef0` (Meta's weights in the tensor
  layout of the `timm` library), byte for byte.
- **Download:** the launcher (`python start.py`, phase "ML assets — smoke map
  backbone") and the Docker build (`--build-arg FETCH_SMOKE_MAP=0` to skip) call
  `tools/fetch_smoke_map.py`, which keeps the file only if size and sha256
  match. By hand: `python tools/fetch_smoke_map.py`.
- **Licence:** DINOv3 License, text in `LICENSE-DINOv3.md`, copied unchanged
  from the same revision. It allows use and redistribution; whoever passes the
  weights on, for example inside a Docker image, passes this text on with them.
- **Code:** `mlcore/smoke_map.py` declares the network in plain PyTorch after
  `timm`'s implementation (Apache-2.0); neither `timm` nor `safetensors` is
  installed or imported.

## Head

- **What it is:** 1x1 projections of the features of three backbone layers and a
  few 3x3 convolution blocks that give one smoke probability per 16x16 patch.
  There are ten of these in the file, five from each of two trainings; the map is
  the mean of their probabilities. Within a training each went without another
  fifth of the project's pictures. The second one also practised on a collection
  of spots that an earlier version got wrong or nearly wrong. The backbone was not
  changed in training. The file holds tensors and plain settings only and is read
  with `torch.load(..., weights_only=True)`.
- **Licence:** ours, like `ml_assets/smoke_unet.pt` (AGPL-3.0, see `LICENSE`).
  It was trained on the backbone's outputs, so the DINOv3 License travels with
  it in this directory.

## Motion reader

- **What it is:** five small heads, one per training fold, that correct the smoke
  map of a video frame. Each has 1x1 projections of the backbone's features of
  the frame and of its *motion picture* (the difference to the median of the
  neighbouring frames laid onto it), a projection of the map's own logits, and a
  few 3x3 convolution blocks. Its output is a correction per patch in logits; the
  mean of the five corrects the map. The constants with which the pictures were
  made stand in the file next to the weights.
- **Training:** by this project, on frozen DINOv3 features: the backbone above was
  not changed. Each head went without another fifth of the video clips. The
  correction is taken at 45 % of what the heads learnt, a share that was chosen on
  practice videos and is worked into the weights in the file.
- **Format:** tensors and plain settings only, read with
  `torch.load(..., weights_only=True)`. The file names the backbone and the head of
  the smoke map that it was trained on by their sha256 (`backbone_sha256` and
  `map_head_sha256` in `meta`) and is refused with others: it corrects the mistakes
  of that one map. So it has to be made anew when one of the two is exchanged.
- **Licence:** ours, like the head above (AGPL-3.0, see `LICENSE`). It was trained
  on the backbone's outputs too, so the DINOv3 License travels with it as well.

## Without the files

Without `motion_reader.pt` the smoke map of a video stays uncorrected. If either
of the other two weight files is missing or does not verify, the analysis uses the
next smoke detector (`mlcore/smoke_cver.py`, then the exhaust-ROI path). Each
result says why (`smoke_source`).
