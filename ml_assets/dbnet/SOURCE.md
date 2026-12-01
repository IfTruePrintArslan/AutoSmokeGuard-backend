# DB-Net smoke detector checkpoint — provenance

This directory holds the DB-Net "Coarse-to-fine" checkpoint used by the video
smoke path (`mlcore/smoke_cver.py`). **The checkpoint is not in this
repository and must never be committed** (`.gitignore` keeps everything here
except this file out of git).

- **Paper:** Junyao Chen and Xiaojiang Peng, "DB-Net: Detecting Vehicle Smoke
  with Deep Block Networks", *Applied Sciences* 13(8):4941, 2023.
- **Code:** <https://github.com/Chen-Junyao/DB-Net-Vehiclesmoke>, commit
  `19a18d7a5589af2a9fa2285283c67a7420b22642`. Nothing from it is imported or
  run here: `mlcore/dbnet.py` re-declares the network on torchvision's
  ResNet-50 and loads the authors' `state_dict` into it.
- **Weights:** the repository README's "Coarse-to-fine" link,
  <https://drive.google.com/file/d/1M7PR7yU48SeyJWkhLPFKyk23ilbAtENb/view>.

| File | Size (bytes) | sha256 |
|---|---|---|
| `Coarse2fine.pth` | 34,397,165 | `5b889a47246b2e29b2a22b8bf2a034e185dbc78a414cd8a01f3ead47c9c24e4c` |

**Licence.** The upstream repository has no licence file, so the weights are
not redistributed: the launcher (`python start.py`, phase "ML assets — DB-Net
video smoke detector") and the Docker build download them from the authors'
link with `tools/fetch_dbnet.py`, which keeps the file only if its size and
sha256 match the pins above (also in `mlcore/config.py`, `DBNET_SHA256`). Ask
the authors before shipping an image or archive that contains the file (the
default Docker build does; `--build-arg FETCH_DBNET=0` does not, because
`.dockerignore` keeps local copies out of the build context).

**Loading.** `mlcore.dbnet.load_dbnet` reads the file once, checks the sha256
of those bytes, then loads them with `torch.load(..., weights_only=True)`
(tensors only) and `strict=True`.

**Without it.** If the file is missing or does not verify, every media is
analysed with the shipped SmokeUNet exhaust-ROI path and each analysis result
says why (`smoke_source`). To fetch it by hand: `python tools/fetch_dbnet.py`.
