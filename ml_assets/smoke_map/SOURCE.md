# Smoke map — provenance

The smoke detector for photos and videos (`mlcore/smoke_map.py`): a published
vision transformer, unchanged, and a small head trained for this project.

| File | In git | Size (bytes) | sha256 |
|---|---|---|---|
| `dinov3_vits16.safetensors` | no, downloaded at setup | 86,362,376 | `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040` |
| `smoke_map_head.pt` | yes | 11,741,221 | `52ee6409e45949cbe7c85e40a3acbef15547740a092be91973c4794f9e11523f` |
| `LICENSE-DINOv3.md` | yes | 7,503 | `25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e` |

Both sha256 values of the weights are pinned in `mlcore/config.py`; a file that
does not match is not loaded.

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
  The backbone was not changed in training. The file holds tensors and plain
  settings only and is read with `torch.load(..., weights_only=True)`.
- **Licence:** ours, like `ml_assets/smoke_unet.pt` (AGPL-3.0, see `LICENSE`).
  It was trained on the backbone's outputs, so the DINOv3 License travels with
  it in this directory.

## Without the files

If either file is missing or does not verify, the analysis uses the next smoke
detector (`mlcore/smoke_cver.py`, then the exhaust-ROI path) and each result
says why (`smoke_source`).
