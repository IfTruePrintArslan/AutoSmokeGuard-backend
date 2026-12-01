"""DB-Net block smoke detector (Chen & Peng 2023), used as the region proposer for videos.

DB-Net ("DB-Net: Detecting Vehicle Smoke with Deep Block Networks", Applied
Sciences 13(8):4941, 2023) classifies every 16x16 block of a full frame as smoke
/ not smoke.  The network is a ResNet-50 trunk cut after ``layer3`` with a 1x1
score head on each stage, summed coarse-to-fine.  It is re-declared here from
torchvision's ResNet-50; nothing from the authors' code is imported or run.

Weights
-------
The authors publish the "Coarse2fine" checkpoint as a plain ``state_dict``
(Google Drive; see ``mlcore.config.DBNET_DRIVE_ID``).  It is not committed:
the launcher and the Docker build download it from the authors' link at setup
(``tools/fetch_dbnet.py``).  It is read once, accepted only if those bytes hash
to ``mlcore.config.DBNET_SHA256``, and loaded from them with
``weights_only=True`` (tensors only, no pickled code) and ``strict=True``.

When the file is missing or does not verify, :func:`dbnet_status` says why and
the pipeline keeps the shipped SmokeUNet path for everything
(``analyze_media(...)["smoke_source"]``).

Input convention (fixed before evaluation, not tuned): the raw decoded frame (not
the CLAHE-enhanced working frame), converted to RGB, ImageNet mean/std, resized
with its aspect ratio kept to the pixel area of 960x540 with both sides rounded to
a multiple of 16 (an 854x480 frame becomes exactly 960x540, the authors'
resolution).  Output: P(smoke) per 16x16 input block.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

logger = logging.getLogger("asg.ml")

REF_W, REF_H, BLOCK = 960, 540, 16
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_LOCK = threading.Lock()
_NETS: dict[tuple[str, str], "DBNet"] = {}
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


class DBNet(nn.Module):
    """ResNet-50 children [0:3], [3:5], [5], [6] + one 1x1 two-class head per stage."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        ch = list(torchvision.models.resnet50(weights=None).children())
        self.stage1 = nn.Sequential(*ch[:3])   # conv1, bn1, relu      1/2
        self.stage2 = nn.Sequential(*ch[3:5])  # maxpool, layer1       1/4
        self.stage3 = ch[5]                    # layer2                1/8
        self.stage4 = ch[6]                    # layer3                1/16
        self.scores1 = nn.Conv2d(64, num_classes, 1)
        self.scores2 = nn.Conv2d(256, num_classes, 1)
        self.scores3 = nn.Conv2d(512, num_classes, 1)
        self.scores4 = nn.Conv2d(1024, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = x = self.stage1(x)
        s2 = x = self.stage2(x)
        s3 = x = self.stage3(x)
        s4 = self.stage4(x)
        a = F.interpolate(self.scores1(s1), size=s2.shape[2:4])
        a = F.interpolate(self.scores2(s2) + a, size=s3.shape[2:4])
        a = F.interpolate(self.scores3(s3) + a, size=s4.shape[2:4])
        return self.scores4(s4) + a


def input_size(h: int, w: int) -> tuple[int, int]:
    """``(width, height)`` of the network input for an ``h x w`` frame."""
    s = math.sqrt(REF_W * REF_H / float(h * w))
    return max(BLOCK, int(round(w * s / BLOCK)) * BLOCK), max(BLOCK, int(round(h * s / BLOCK)) * BLOCK)


def file_sha256(path: Path) -> str:
    """sha256 of *path*, cached by (path, size, mtime) so a worker hashes it once."""
    st = path.stat()
    key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    if key not in _SHA_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


def _not_found(p: Path) -> str:
    # Valid on a developer machine and inside the container alike.
    return f"DB-Net weights not found ({p.name}); fetch them with: python tools/fetch_dbnet.py"


def dbnet_status(path: str | Path | None, expected_sha256: str) -> tuple[bool, str]:
    """``(usable, reason)`` for a DB-Net checkpoint; never raises."""
    if not path:
        return False, "no DB-Net weights path configured"
    p = Path(path)
    try:
        if not p.is_file():
            return False, _not_found(p)
        sha = file_sha256(p)
    except OSError as exc:
        return False, f"DB-Net weights unreadable ({type(exc).__name__})"
    if sha != expected_sha256:
        return False, f"DB-Net weights failed the sha256 check (got {sha[:12]}...)"
    return True, ""


def _read_verified(p: Path, expected_sha256: str) -> tuple[bytes | None, str]:
    """The checkpoint's bytes if they hash to the pin -- read once, so what is
    checked is exactly what gets loaded."""
    try:
        if not p.is_file():
            return None, _not_found(p)
        data = p.read_bytes()
    except OSError as exc:
        return None, f"DB-Net weights unreadable ({type(exc).__name__})"
    sha = hashlib.sha256(data).hexdigest()
    if sha != expected_sha256:
        return None, f"DB-Net weights failed the sha256 check (got {sha[:12]}...)"
    return data, ""


def load_dbnet(path: str | Path | None, expected_sha256: str, device: torch.device) -> tuple[DBNet | None, str]:
    """Verified, cached, warmed-up DB-Net on *device*, or ``(None, reason)``.  Never raises."""
    if not path:
        return None, "no DB-Net weights path configured"
    p = Path(path)
    key = (str(p), str(device))
    with _LOCK:
        net = _NETS.get(key)
        if net is not None and dbnet_status(p, expected_sha256)[0]:
            return net, ""
        data, reason = _read_verified(p, expected_sha256)
        if data is None:
            _NETS.pop(key, None)
            return None, reason
        try:
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            model = DBNet(2)
            model.load_state_dict(state, strict=True)
            model = model.eval().to(device)
            with torch.inference_mode():
                model(torch.zeros(1, 3, REF_H + 4, REF_W, device=device))  # warm-up (544 = 540 rounded to /16)
        except Exception as exc:  # noqa: BLE001 - a bad checkpoint must not take the worker down
            logger.warning("DB-Net could not be loaded; using the shipped smoke path.", exc_info=True)
            return None, f"DB-Net weights could not be loaded ({type(exc).__name__})"
        _NETS[key] = model
        return model, ""


@torch.inference_mode()
def predict_grid(net: DBNet, raw_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    """P(smoke) per 16x16 block for a raw BGR frame, ``float32`` of shape ``(H/16, W/16)``."""
    h, w = raw_bgr.shape[:2]
    iw, ih = input_size(h, w)
    rgb = cv2.cvtColor(cv2.resize(raw_bgr, (iw, ih), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)).unsqueeze(0)
    out = net(x.to(device))
    return F.softmax(out, dim=1)[0, 1].float().cpu().numpy()


def clear_cache() -> None:
    """Forget loaded networks and file hashes (tests)."""
    with _LOCK:
        _NETS.clear()
        _SHA_CACHE.clear()


def describe() -> dict[str, Any]:
    """Loaded networks, for diagnostics."""
    return {"loaded": [f"{p} on {d}" for p, d in _NETS]}
