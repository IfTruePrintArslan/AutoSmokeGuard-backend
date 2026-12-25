"""Train :class:`~mlcore.model.SmokeUNet` on the synthetic smoke dataset.

Run with::

    python -m mlcore.training.train_unet                # full 30-epoch run
    python -m mlcore.training.train_unet --limit 200 --epochs 2   # smoke test

Writes ``ml_assets/smoke_unet.pt`` (best-val-Dice checkpoint) and
``ml_assets/training_curve.png``.

``--dataset composite`` trains on smoke_synth v3 instead
(:mod:`mlcore.training.composite_dataset`: real smoke composited onto real
vehicles, generated on the fly from a built cache).  That mode never writes the
shipped files: the checkpoint defaults to the gitignored
``ml_assets/smoke_unet.candidate_composite.pt``, the shipped path is refused,
and the curve is written next to the checkpoint.  Composite-only options:
``--init PATH`` starts from an existing checkpoint (read only), ``--synth-mix
0.3`` draws that share of every epoch from the v2 smoke_synth train split at
``--data``, and ``--select val_loss`` keeps the epoch with the lowest loss on
the fixed (in-RAM) composite validation tiles.

``--dataset composite_shards --shards DIR`` (composite round 4g) trains on
tiles pre-rendered by :mod:`mlcore.training.composite_render` into
``DIR/train`` and ``DIR/val`` (:class:`ShardTiles`: horizontal flip is the only
augmentation); the same checkpoint protections as ``composite`` apply.  A
dual-arm render (round 4g P3n, ruling 67: ``composite_render --arms S,R``, one
render with ``masks_S/`` and ``masks_R/``) is trained on one arm,
``--mask-arm S`` or ``R``, for train and val alike; ``--shard-train-per-epoch N``
trains each epoch on N tiles drawn without replacement from the train render
(a fresh draw per epoch, seeded by ``--seed`` and the epoch).

``--dataset real_frames`` (p7, ruling 80 / 81) trains on REAL vehicle-exhaust
frames: :class:`mlcore.training.real_frames.RealFrameTiles` cuts each tile as
c_ver cuts its confirmer crops (a DB-Net region's bbox + 10 % from the
``enhance()``d frame, resized to 256) from a ``real_frames index`` (``--real-index``),
the positives restricted to the QA-kept frames (``--real-kept``, from
``real_frames kept``).  ``--real-mix p7A|p7B|p8A|p8B`` is the pre-registered mix (p8 adds the
index's N8 same-domain clean-vehicle negatives; the v2
share is drawn from smoke_synth at ``--data``, as ``--synth-mix``); the
validation tiles (same mix, the val sources) are generated once and frozen.  The
same checkpoint protections as ``composite`` apply, and each epoch's geometry
draws and positive tiles per source (positives are drawn by source first, then
by frame: ruling 82) are recorded in the history.

``--real-mix bpD|bpKD`` (p20 b', BPRIME_DESIGN §3) trains on a ``real_frames bprime index`` with the
anti-churn objective :class:`DistillLoss` against a frozen teacher (shipped, ``--distill-teacher`` with its
``--distill-sha``): bpKD with soft clean targets, a two-sided KL on unlabelled anchors (``--lam-anchor``) and an
up-only KL on the plume pixels shipped confirms (``--lam-pos``); bpD (the ablation) with ``--hard-targets
--lam-anchor 0 --lam-pos 0``, the same code path.  Both select by ``--select val_objective`` and log the anchor drift
on frozen anchor-val tiles every epoch; the gates (``real_frames.bprime_gates``) are never waived, and
``--bprime-test-mode`` (tests, toy runs) refuses an ``--out`` under ``p20/models``.

``--real-mix p21KD`` (P21_PLAN §4) is bpKD on a ``real_frames p21 index`` (the b' index plus the real YouTube
train-side frames, ``ytr`` / ``ytc``): ytc 0.25, ytr 0.20, the other 0.55 bpKD's kinds in bpKD's proportions
(``real_frames.P21_MIXES``), the same objective, flags and selection; its gates (``real_frames.p21_gates``: the b'
base index's gates, the labels' QA passed and never failed, the E2_EXCLUDE leak check, the p21KD darkness audit) are
never waived, and ``--bprime-test-mode`` also refuses an ``--out`` under ``p21/models``.  On ytr tiles
(``GROUP_POS_STRICT``) the up-only KL covers label-255 pixels only, never ignore (P21_PLAN A1.6).

``--real-mix p21KDa`` (P21_PLAN A4) is the same objective, flags, schedule and selection on a ``real_frames p21a
index``: the p18 index (no b' fakes) plus the anchors and ytr / ytc -- GT ytc 0.25, ytr 0.20, the other 0.55 in
the base mix's proportions (``real_frames.P21A_BASE_MIX``), x 0.8, plus anchors 0.20 (``P21_MIXES["p21KDa"]``).
Its gates are ``real_frames.p21a_gates`` (the p18 base's own gates, the base choice, label QA, the leak check of
every base / anchor / yt frame, the p21KDa darkness audit), never ``bprime_gates``: no b' fake is used.

bpKD and p21KD run the design's schedule (BPRIME_DESIGN §3.3, P21_PLAN A1.7): ``RUN_DESIGN`` -- lr 1e-4, 8 epochs,
warmup 1, patience 1000, 5,000 tiles an epoch -- by default; another value needs ``--override-design``, and the
design, the effective values and the overrides go into the checkpoint's ``bprime.run_design``.

Ignore band (composite round 4): a composite mask may mark pixels the smoke
touched too faintly to call either way with :data:`MASK_IGNORE`.  A dataset
that declares ``ignore_value`` turns them into :data:`IGNORE_INDEX` in the
target tensor, and :class:`BCEDiceLoss` and :class:`ConfusionAccumulator`
leave those pixels out.  Datasets that declare nothing (the v2 smoke_synth set,
the real fine-tune pools) are decoded, scored and hashed exactly as before.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..config import (
    DEFAULT_SEGMENTER_WEIGHTS,
    ML_ASSETS_DIR,
    SYNTH_DATASET_DIR,
    TRAINING_CURVE_PATH,
    device_string,
    get_device,
)
from ..model import SmokeUNet
from ..segmenter import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger("asg.ml")

#: Cap on how much decoded imagery we will hold in RAM per split.
_CACHE_BUDGET_BYTES = 1_600_000_000
#: Default checkpoint of a ``--dataset composite`` run (gitignored: ``ml_assets/smoke_unet.*.pt``).
COMPOSITE_CANDIDATE = ML_ASSETS_DIR / "smoke_unet.candidate_composite.pt"
#: Start method of composite DataLoader workers.  macOS defaults to "spawn",
#: whose per-worker start-up (re-importing torch/cv2 in every worker) roughly
#: halved the throughput of the on-the-fly generator in measurement; the
#: forkserver forks workers from a clean pre-started process instead (safe with
#: MPS, which is only initialised in the trainer process).
COMPOSITE_MP_CONTEXT = "forkserver"
#: uint8 mask value of an ignored pixel (composite round 4).  Below the ``> 127``
#: smoke threshold every mask reader uses, so a reader that does not know the
#: band sees background there -- the round-3 label, never a smoke pixel.
MASK_IGNORE = 100
#: Target-tensor value of an ignored pixel: no loss, not counted in any metric.
IGNORE_INDEX = 255.0
#: p20 b' tile groups (= ``real_frames.GROUP_*``): GT positives, GT clean, unlabelled anchors; p21 (A1.6): a GT
#: positive whose ignore pixels never enter the up-only KL (ytr).
GROUP_POS, GROUP_CLEAN, GROUP_ANC, GROUP_POS_STRICT = 0, 1, 2, 3
#: BPRIME_DESIGN §3.3 / P21_PLAN A1.7: the schedule bpKD and p21KD run unless ``--override-design``.
RUN_DESIGN: dict[str, float | int] = {"lr": 1e-4, "epochs": 8, "warmup_epochs": 1, "patience": 1000,
                                      "train_tiles": 5000}
DESIGN_MIXES = ("bpKD", "p21KD", "p21KDa", "p22aKD", "p22bKD", "p22cKD", "p22eKD", "p22fKD", "p22fLKD",
                "p23KD")
#: The CLI's defaults for every other run (unchanged).
RUN_LEGACY: dict[str, float | int] = {"lr": 1e-3, "epochs": 60, "warmup_epochs": 3, "patience": 10, "train_tiles": 4000}
#: p20 b' (BPRIME_DESIGN §3.3): the clean-target cap, the anchor and up-only KL weights, the teacher-logit clamp, and
#: shipped's p* (a POS tile shipped confirms; the drift's thresholds).
TAU_CLEAN, LAM_ANCHOR, LAM_POS, TEACHER_CLAMP = 0.1, 1.0, 0.5, 9.0
#: P21_PLAN A10 (p22cKD only): weight of L_max = softplus(max logit over a clean tile's non-ignore pixels).
LAM_MAX = 1.0
#: P21_PLAN A13 (p22fKD / p22fLKD; p23KD keeps it): lambda_max is fixed at 0.3.
P22F_LAM_MAX = 0.3
CONFIRM_P, QUIET_P = 0.5, 0.1
#: The shipped segmenter (``ml_assets/smoke_unet.pt``): every b' arm's teacher and init outside --bprime-test-mode.
SHIPPED_SHA256 = "1d2b1de19102d8d66584bf7440839cfb04d7a8ffb449d5f1fdfce9c0692a354f"


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class SmokeSegDataset(Dataset):
    """Image/mask pairs from ``ml_assets/datasets/smoke_synth/<split>``.

    Preprocessing mirrors :meth:`mlcore.segmenter.SmokeSegmenter._segment_unet`
    exactly (BGR -> RGB, scale to ``[0, 1]``, ImageNet standardisation) so there
    is no train/serve skew.

    Args:
        root: Dataset root containing ``<split>/images`` and ``<split>/masks``.
        split: ``"train"`` or ``"val"``.
        augment: Apply training-time augmentation.
        limit: Keep only the first N pairs (fast smoke runs).
        cache: Hold decoded arrays in RAM when they fit in the budget.
        seed: Seed for the augmentation RNG.
    """

    #: Mask value decoded as :data:`IGNORE_INDEX` (``None``: no ignore band, every
    #: pixel is smoke ``> 127`` or background).
    ignore_value: int | None = None

    def __init__(
        self,
        root: Path = SYNTH_DATASET_DIR,
        split: str = "train",
        augment: bool = False,
        limit: int | None = None,
        cache: bool = True,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.augment = bool(augment)
        self.images_dir = self.root / split / "images"
        self.masks_dir = self.root / split / "masks"

        if not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split not found: {self.images_dir}. "
                "Run `python -m mlcore.training.synth_dataset` first."
            )

        names = sorted(p.name for p in self.images_dir.glob("*.png") if (self.masks_dir / p.name).is_file())
        if limit is not None:
            names = names[: max(1, int(limit))]
        if not names:
            raise FileNotFoundError(f"No image/mask pairs under {self.root / split}.")
        self.names: list[str] = names

        self._rng = np.random.default_rng(seed)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        if cache:
            probe = cv2.imread(str(self.images_dir / names[0]), cv2.IMREAD_COLOR)
            per_item = (probe.nbytes + probe.nbytes // 3) if probe is not None else 0
            if per_item and per_item * len(names) <= _CACHE_BUDGET_BYTES:
                self._cache = {}

    def __len__(self) -> int:
        return len(self.names)

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        name = self.names[index]
        image = cv2.imread(str(self.images_dir / name), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.masks_dir / name), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise OSError(f"Could not read pair {name}")
        if self._cache is not None:
            self._cache[index] = (image, mask)
        return image, mask

    # -- augmentation ------------------------------------------------------ #

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flip / rotate / jitter / add noise, keeping image and mask aligned."""
        rng = self._rng

        if rng.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        if rng.random() < 0.55:
            angle = float(rng.uniform(-12.0, 12.0))
            scale = float(rng.uniform(0.94, 1.08))
            h, w = image.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            # Both must use the *same* border mode: reflecting the image while
            # zero-filling the mask silently labels reflected smoke as
            # background in the rotated corners.
            image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)

        if rng.random() < 0.8:
            contrast = float(rng.uniform(0.82, 1.20))
            brightness = float(rng.uniform(-22.0, 22.0))
            image = np.clip(image.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)

        if rng.random() < 0.4:
            noise = rng.normal(0.0, float(rng.uniform(2.0, 9.0)), size=image.shape).astype(np.float32)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return image, mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._read(index)
        if self.augment:
            image, mask = self._augment(image, mask)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        target = (mask > 127).astype(np.float32)
        if self.ignore_value is not None:
            target[mask == self.ignore_value] = IGNORE_INDEX
        y = torch.from_numpy(np.ascontiguousarray(target))[None]
        return x, y


class ShardTiles(SmokeSegDataset):
    """Pre-rendered composite tiles (round 4g, ruling 1): one ``composite_render`` output directory.

    Pairs ``shard_*/tiles/<index>.jpg`` with ``shard_*/masks/<index>.png`` (0 background, :data:`MASK_IGNORE`
    ignore, 255 smoke).  The only augmentation is a horizontal flip: the tiles already carry the generator's
    camera stage and the product's enhance, and their label is the visible smoke as rendered, which a
    rotation, a colour jitter or added noise would no longer match.

    *arm* (round 4g P3n, ruling 67): a dual-arm render (``composite_render --arms S,R``) has no ``masks/`` but
    ``masks_S/`` and ``masks_R/`` -- the arm's masks are read (the render's manifest must list the arm); ``None``
    reads ``masks/`` (a single-variant render).
    """

    ignore_value = MASK_IGNORE

    def __init__(self, root: Path, augment: bool = False, limit: int | None = None, cache: bool = True,
                 seed: int = 0, arm: str | None = None) -> None:
        # Deliberately not calling SmokeSegDataset.__init__: a render has no images/ + masks/ split dirs.
        self.root = Path(root)
        self.split = self.root.name
        self.augment = bool(augment)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Rendered composite tiles not found: {self.root}")
        self.arm = None if arm is None else str(arm)
        self.mask_dir = "masks" if self.arm is None else f"masks_{self.arm}"
        if self.arm is not None:
            path = self.root / "render_manifest.json"
            arms = ((json.loads(path.read_text()).get("spec") or {}).get("arms") or []) if path.is_file() else []
            if self.arm not in arms:
                raise ValueError(f"{self.root} is not a dual-arm render holding arm {self.arm!r} (arms {arms})")
        names = []
        for tile in sorted(self.root.glob("shard_*/tiles/*.jpg")):
            mask = tile.parent.parent / self.mask_dir / (tile.stem + ".png")
            if mask.is_file():
                names.append(f"{tile.parent.parent.name}/{tile.stem}")
        if limit is not None:
            names = names[: max(1, int(limit))]
        if not names:
            raise FileNotFoundError(f"No rendered tile/mask pairs under {self.root}.")
        self.names = names
        self._rng = np.random.default_rng(seed)
        self._cache = None
        if cache:
            probe = cv2.imread(str(self.root / names[0].split("/")[0] / "tiles" / (names[0].split("/")[1] + ".jpg")))
            per_item = (probe.nbytes + probe.nbytes // 3) if probe is not None else 0
            if per_item and per_item * len(names) <= _CACHE_BUDGET_BYTES:
                self._cache = {}

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        shard, stem = self.names[index].split("/")
        image = cv2.imread(str(self.root / shard / "tiles" / (stem + ".jpg")), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.root / shard / self.mask_dir / (stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise OSError(f"Could not read rendered pair {self.names[index]}")
        if self._cache is not None:
            self._cache[index] = (image, mask)
        return image, mask

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Horizontal flip only (see the class docstring)."""
        if self._rng.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        return image, mask

    def manifest(self) -> dict[str, Any]:
        path = self.root / "render_manifest.json"
        m = json.loads(path.read_text()) if path.is_file() else {}
        return {"root": str(self.root), "tiles": len(self.names), "spec": m.get("spec"),
                "runs": m.get("runs"), "generator_version": (m.get("spec") or {}).get("generator_version"),
                "arm": self.arm, "mask_dir": self.mask_dir}


class EpochSample(Dataset):
    """Each epoch, *n* tiles of *dataset* drawn without replacement (round 4g P3n: the p6 recipe's "12 epochs x 20,000
    tiles sampled from the 30k").  The draw is a function of ``(seed, epoch)`` alone (:meth:`set_epoch`), so a rerun
    sees the same tiles in every epoch; the DataLoader shuffles within the draw."""

    def __init__(self, dataset: Dataset, n: int, seed: int) -> None:
        if not 1 <= int(n) <= len(dataset):
            raise ValueError(f"cannot draw {n} tiles per epoch from {len(dataset)}")
        self.dataset = dataset
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 0
        self._order = self.order(0)

    def order(self, epoch: int) -> np.ndarray:
        """The dataset indices drawn for *epoch*."""
        rng = np.random.default_rng([self.seed, 0xE50C, int(epoch)])
        return np.sort(rng.permutation(len(self.dataset))[: self.n])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._order = self.order(self.epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dataset[int(self._order[int(index)])]


class FrozenTiles(SmokeSegDataset):
    """A fixed tile set held in RAM: uint8 BGR images and bit-packed binary masks.

    Used for the composite validation split, so every epoch (and every run with
    the same seed) is scored on byte-identical tiles without paying the
    generator again.  Normalisation is the inherited ``__getitem__``.
    """

    def __init__(self, images: np.ndarray, masks_packed: np.ndarray, size: int,
                 ignore_packed: np.ndarray | None = None, groups: np.ndarray | None = None) -> None:
        # Deliberately not calling SmokeSegDataset.__init__: no directory.
        # ``ignore_packed`` (optional, same layout as the masks) is the ignore
        # band of a dataset that has one; it is decoded as ``__getitem__`` does.
        # ``groups`` (optional, p20 b'): each tile's group; ``__getitem__`` then
        # returns ``(x, y, group)`` and the digest covers them.
        self.images = images
        self.masks_packed = masks_packed
        self.ignore_packed = ignore_packed
        self.groups = None if groups is None else np.asarray(groups, np.uint8)
        if self.groups is not None and len(self.groups) != len(images):
            raise ValueError(f"{len(self.groups)} groups for {len(images)} tiles")
        self.ignore_value = MASK_IGNORE if ignore_packed is not None else None
        self.size = int(size)
        self.augment = False
        self._cache = None
        self.names = [f"frozen:{i:06d}" for i in range(len(images))]

    def __len__(self) -> int:
        return len(self.images)

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        n = self.size * self.size
        mask = np.unpackbits(self.masks_packed[index])[:n].reshape(self.size, self.size) * np.uint8(255)
        if self.ignore_packed is not None:
            ignore = np.unpackbits(self.ignore_packed[index])[:n].reshape(self.size, self.size).astype(bool)
            mask[ignore & (mask == 0)] = MASK_IGNORE
        return self.images[index], mask

    def __getitem__(self, index: int):
        x, y = SmokeSegDataset.__getitem__(self, index)
        if self.groups is not None:
            return x, y, int(self.groups[int(index)])
        return x, y

    def digest(self) -> str:
        """sha256 over the images and masks: equal digests mean identical validation tiles.

        The ignore band is hashed too when any pixel has it, so a tile set without
        one (every round-3 set) keeps the digest it always had.
        """
        import hashlib  # noqa: PLC0415

        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.images).tobytes())
        h.update(np.ascontiguousarray(self.masks_packed).tobytes())
        if self.ignore_packed is not None and self.ignore_packed.any():
            h.update(b"ignore-band")
            h.update(np.ascontiguousarray(self.ignore_packed).tobytes())
        if self.groups is not None:
            h.update(b"groups")
            h.update(np.ascontiguousarray(self.groups).tobytes())
        return h.hexdigest()


class _RawTiles(Dataset):
    """``(uint8 image, packed mask, packed ignore band)`` of another dataset's ``_read``, for :func:`freeze_tiles`."""

    def __init__(self, dataset: SmokeSegDataset) -> None:
        self.dataset = dataset
        self.ignore_value = getattr(dataset, "ignore_value", None)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image, mask = self.dataset._read(index)
        ignore = (mask == self.ignore_value) if self.ignore_value is not None else np.zeros(mask.shape, bool)
        return (torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(np.packbits(mask > 127)),
                torch.from_numpy(np.packbits(ignore)))


def _loader_worker_init(_worker_id: int) -> None:
    """One thread per DataLoader worker: the workers already fill the cores."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def freeze_tiles(dataset: SmokeSegDataset, size: int, num_workers: int = 0, batch_size: int = 64,
                 multiprocessing_context: str | None = None) -> FrozenTiles:
    """Generate every tile of *dataset* once (in index order) and hold it in RAM."""
    n = len(dataset)
    images = np.empty((n, size, size, 3), np.uint8)
    masks = np.empty((n, (size * size + 7) // 8), np.uint8)
    ignore = np.empty((n, (size * size + 7) // 8), np.uint8)
    loader = DataLoader(_RawTiles(dataset), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        worker_init_fn=_loader_worker_init if num_workers else None,
                        multiprocessing_context=multiprocessing_context if num_workers else None)
    at = 0
    for image, mask, band in loader:
        k = image.shape[0]
        images[at:at + k] = image.numpy()
        masks[at:at + k] = mask.numpy()
        ignore[at:at + k] = band.numpy()
        at += k
    if at != n:
        raise RuntimeError(f"froze {at} of {n} tiles")
    has_band = getattr(dataset, "ignore_value", None) is not None
    groups = None
    if getattr(dataset, "return_group", False):   # p20 b': each tile's group (POS / CLEAN / ANC)
        groups = np.array([int(dataset.group_of(i)) for i in range(n)], np.uint8)
    return FrozenTiles(images, masks, size, ignore_packed=ignore if has_band else None, groups=groups)


class MixedStream(Dataset):
    """One training epoch = the composite stream plus a fixed number of v2 synth tiles.

    ``primary`` (a resampling :class:`CompositeDataset`) supplies indices
    ``[0, len(primary))``; the remaining ``n_secondary`` indices are v2
    smoke_synth training tiles, drawn without replacement within each pass over
    the set (a fresh permutation per epoch) and augmented with an RNG keyed on
    ``(seed, epoch, index)``, so a tile's augmentation does not depend on which
    DataLoader worker builds it.  The DataLoader shuffles the two together.
    """

    def __init__(self, primary: Dataset, secondary: SmokeSegDataset, n_secondary: int, seed: int) -> None:
        if n_secondary < 1 or len(secondary) < 1:
            raise ValueError("MixedStream needs at least one secondary tile")
        self.primary = primary
        self.secondary = secondary
        self.n_primary = len(primary)
        self.n_secondary = int(n_secondary)
        self.seed = int(seed)
        self.epoch = 0
        self._order: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return self.n_primary + self.n_secondary

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._order = None
        if hasattr(self.primary, "set_epoch"):
            self.primary.set_epoch(epoch)

    def secondary_order(self) -> np.ndarray:
        """Secondary-set index of each secondary slot this epoch."""
        if self._order is None or self._order[0] != self.epoch:
            rng = np.random.default_rng([self.seed, 0x5EC0, self.epoch])
            m = len(self.secondary)
            passes = -(-self.n_secondary // m)
            order = np.concatenate([rng.permutation(m) for _ in range(passes)])[: self.n_secondary]
            self._order = (self.epoch, order)
        return self._order[1]

    def source_of(self, index: int) -> str:
        return "composite" if index < self.n_primary else "synth"

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < self.n_primary:
            return self.primary[index]
        slot = index - self.n_primary
        self.secondary._rng = np.random.default_rng([self.seed, 0xA06, self.epoch, slot])
        return self.secondary[int(self.secondary_order()[slot])]


class _Picked(SmokeSegDataset):
    """The pairs *indices* of *dataset* (read only, no augmentation): a fixed subset to freeze."""

    def __init__(self, dataset: SmokeSegDataset, indices: Sequence[int]) -> None:
        # Deliberately not calling SmokeSegDataset.__init__: a view of another dataset.
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.ignore_value = getattr(dataset, "ignore_value", None)
        self.augment = False

    def __len__(self) -> int:
        return len(self.indices)

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.dataset._read(self.indices[int(index)])


def _concat_frozen(a: FrozenTiles, b: FrozenTiles) -> FrozenTiles:
    """One frozen set of *a*'s tiles then *b*'s (the ignore band kept; a set without one contributes none)."""
    if a.size != b.size:
        raise ValueError(f"tile sizes differ: {a.size} vs {b.size}")

    def band(t: FrozenTiles) -> np.ndarray:
        return t.ignore_packed if t.ignore_packed is not None else np.zeros_like(t.masks_packed)
    return FrozenTiles(np.concatenate([a.images, b.images]), np.concatenate([a.masks_packed, b.masks_packed]),
                       a.size, ignore_packed=np.concatenate([band(a), band(b)]))


def _sha256(path: Path) -> str:
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_init_weights(model: nn.Module, path: Path, base: int) -> dict[str, Any]:
    """Load a SmokeUNet checkpoint as the starting point (read-only); returns its provenance."""
    path = Path(path)
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    if isinstance(blob, dict) and blob.get("base") is not None and int(blob["base"]) != int(base):
        raise ValueError(f"--init {path.name} has base={blob['base']}, the model was built with base={base}")
    model.load_state_dict(state, strict=True)
    return {"path": str(path), "sha256": _sha256(path),
            "epoch": blob.get("epoch") if isinstance(blob, dict) else None,
            "trained_at": blob.get("trained_at") if isinstance(blob, dict) else None}


# --------------------------------------------------------------------------- #
# Loss and metrics
# --------------------------------------------------------------------------- #

class BCEDiceLoss(nn.Module):
    """Equal-weight sum of ``BCEWithLogitsLoss`` and a soft Dice loss.

    BCE alone is dominated by the (majority) background pixels; soft Dice
    directly optimises overlap.

    The Dice term is aggregated over the **whole batch**, not averaged over
    per-image Dice scores.  That distinction matters enormously here because a
    quarter of the dataset is deliberately empty (hard negatives).  A per-image
    Dice on an empty mask is ``smooth / (sum(probs) + smooth)``: an essentially
    perfect prediction of ``sigmoid(logit) = 0.0025`` over 65k pixels still
    sums to ~160 and therefore scores a Dice of 0.006, i.e. the *maximum*
    possible loss.  Those images are then permanently pinned at loss 1.0 and
    drag the optimiser toward saturating every logit, which wrecks recall on
    the positives.  Batch aggregation makes an empty mask contribute only its
    false positives to the denominator, which is both correct and
    proportionate -- and it is exactly the micro-Dice we report as the metric.

    Pixels whose target is :data:`IGNORE_INDEX` take no part in either term:
    BCE is the mean over the other pixels and Dice is summed over them only.  A
    batch without such pixels takes exactly the original computation.

    Args:
        smooth: Numerical stabiliser for the Dice ratio.
        bce_weight: Weight on the BCE term; the Dice term gets ``1 - this``.
    """

    def __init__(self, smooth: float = 1.0, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = float(smooth)
        self.bce_weight = float(bce_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # noqa: D102
        ignore = target == IGNORE_INDEX
        if bool(ignore.any()):
            return self._forward_with_ignore(logits, target, ~ignore)
        bce = self.bce(logits, target)
        probs = torch.sigmoid(logits)
        dice = self.dice(probs, target)
        dice_loss = 1.0 - dice
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss

    def dice(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The batch-aggregated soft Dice of *probs* (already zero where a pixel is out) against a binary *target*."""
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        return (2.0 * intersection + self.smooth) / (denominator + self.smooth)

    def _forward_with_ignore(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weight = valid.to(logits.dtype)
        clean = torch.where(valid, target, torch.zeros_like(target))
        per_px = nn.functional.binary_cross_entropy_with_logits(logits, clean, reduction="none")
        bce = (per_px * weight).sum() / weight.sum().clamp(min=1.0)
        probs = torch.sigmoid(logits) * weight
        dice = self.dice(probs, clean)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * (1.0 - dice)


class DistillLoss(nn.Module):
    """p20 b''s anti-churn objective (BPRIME_DESIGN §3.1-§3.2) against a frozen teacher (shipped).

    With z the student's logits, u the teacher's (clamped to ``[-teacher_clamp, teacher_clamp]``), p_t = sigmoid(u),
    y the stored label (0 / 1 / ``IGNORE_INDEX``) and each tile's group (``GROUP_POS`` / ``GROUP_CLEAN`` /
    ``GROUP_ANC`` / ``GROUP_POS_STRICT``; a strict POS is a POS everywhere but in S)::

        KL(u, z) = BCEWithLogits(z, p_t) - BCEWithLogits(u, p_t)          # Bernoulli KL(p_t || p_s) >= 0, per pixel
        V        = (y != IGN) & (group != ANC)
        y_hat    = 1 where y = 1;  min(p_t, tau_clean) where y = 0        # soft_clean=False: y_hat = y
        L_gt     = bce_w * mean_V BCEWithLogits(z, y_hat) + (1 - bce_w) * (1 - Dice_V(sigmoid(z), y))
        L_anc    = mean over the ANC tiles' pixels of KL(u, z)
        C        = y in {1, IGN} on POS tiles; y = 1 only on POS_STRICT tiles (P21_PLAN A1.6: ytr's ignore band
                   holds teacher false alarms)
        S        = POS / POS_STRICT tiles with max p_t >= 0.5 over C; there the pixels of C with p_t >= 0.5 and
                   z < u
        L_pos    = mean over S of KL(u, z)                                 # 0 when S is empty
        L        = L_gt + lam_anchor * L_anc + lam_pos * L_pos

    Dice is :class:`BCEDiceLoss`'s (batch-aggregated, on the hard label).  With ``soft_clean=False`` L_gt *is*
    :class:`BCEDiceLoss` (anchors' pixels ignored), so bpD (hard targets, both weights 0) trains exactly p18's loss;
    a weight of 0 adds nothing (its term is still computed for the logs when a teacher is given).
    """

    def __init__(self, tau_clean: float = TAU_CLEAN, lam_anchor: float = LAM_ANCHOR, lam_pos: float = LAM_POS,
                 soft_clean: bool = True, teacher_clamp: float = TEACHER_CLAMP, smooth: float = 1.0,
                 bce_weight: float = 0.5, lam_max: float = 0.0) -> None:
        super().__init__()
        if float(lam_max) < 0:
            raise ValueError(f"lam_max must be >= 0, got {lam_max}")
        self.lam_max = float(lam_max)
        if not 0.0 < float(tau_clean) < 1.0:
            raise ValueError(f"tau_clean must be in (0, 1), got {tau_clean}")
        if float(lam_anchor) < 0 or float(lam_pos) < 0:
            raise ValueError(f"the KL weights must be >= 0, got {lam_anchor}, {lam_pos}")
        self.base = BCEDiceLoss(smooth, bce_weight)
        self.tau_clean, self.lam_anchor, self.lam_pos = float(tau_clean), float(lam_anchor), float(lam_pos)
        self.soft_clean, self.teacher_clamp = bool(soft_clean), float(teacher_clamp)

    @property
    def needs_teacher(self) -> bool:
        """Whether the training loss depends on the teacher (bpD's does not; its drift is still scored)."""
        return self.soft_clean or self.lam_anchor > 0 or self.lam_pos > 0

    def config(self) -> dict[str, Any]:
        cfg = {"tau_clean": self.tau_clean, "lam_anchor": self.lam_anchor, "lam_pos": self.lam_pos,
               "soft_clean": self.soft_clean, "hard_targets": not self.soft_clean,
               "teacher_clamp": self.teacher_clamp, "temperature": 1.0, "confirm_p": CONFIRM_P,
               "bce_weight": self.base.bce_weight, "smooth": self.base.smooth}
        if self.lam_max:   # p22cKD only: every other config is unchanged
            cfg["lam_max"] = self.lam_max
        return cfg

    @staticmethod
    def kl(u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Per-pixel Bernoulli KL(sigmoid(u) || sigmoid(z)) from logits (the teacher's *u*, the student's *z*)."""
        p = torch.sigmoid(u)
        bce = nn.functional.binary_cross_entropy_with_logits
        return bce(z, p, reduction="none") - bce(u, p, reduction="none")

    def terms(self, logits: torch.Tensor, target: torch.Tensor, group: torch.Tensor,
              teacher_logits: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``{"loss", "gt", "anchor_kl", "pos_kl"}`` of one batch (*group*: one group per tile)."""
        if teacher_logits is None and self.needs_teacher:
            raise ValueError("this objective needs the teacher's logits")
        g = torch.as_tensor(group, device=logits.device).view(-1, *([1] * (logits.dim() - 1)))
        anc = (g == GROUP_ANC).expand_as(target)
        ign = target == IGNORE_INDEX
        u = None if teacher_logits is None else teacher_logits.detach().clamp(-self.teacher_clamp, self.teacher_clamp)
        if not self.soft_clean:
            l_gt = self.base(logits, torch.where(anc, torch.full_like(target, IGNORE_INDEX), target)
                             if bool(anc.any()) else target)
        else:
            valid = ~ign & ~anc
            w = valid.to(logits.dtype)
            y = torch.where(valid, target, torch.zeros_like(target))
            y_hat = torch.where(y >= 0.5, torch.ones_like(y), torch.clamp(torch.sigmoid(u), max=self.tau_clean))
            per_px = nn.functional.binary_cross_entropy_with_logits(logits, y_hat, reduction="none")
            bce = (per_px * w).sum() / w.sum().clamp(min=1.0)
            dice = self.base.dice(torch.sigmoid(logits) * w, y)
            l_gt = self.base.bce_weight * bce + (1.0 - self.base.bce_weight) * (1.0 - dice)
        zero = logits.new_zeros(())
        l_anc = l_pos = zero
        if u is not None:
            kl = self.kl(u, logits)
            if bool(anc.any()):
                l_anc = kl[anc].mean()
            pt = torch.sigmoid(u)
            loose = (g == GROUP_POS).expand_as(target)
            strict = (g == GROUP_POS_STRICT).expand_as(target)
            cand = (loose & ((target == 1.0) | ign)) | (strict & (target == 1.0))
            conf = cand & (pt >= CONFIRM_P)
            tile_ok = conf.flatten(1).any(dim=1).view(-1, *([1] * (logits.dim() - 1)))
            sel = conf & tile_ok & (logits.detach() < u)
            if bool(sel.any()):
                l_pos = kl[sel].mean()
        loss = l_gt
        if self.lam_anchor:
            loss = loss + self.lam_anchor * l_anc
        if self.lam_pos:
            loss = loss + self.lam_pos * l_pos
        out = {"loss": loss, "gt": l_gt, "anchor_kl": l_anc, "pos_kl": l_pos}
        if self.lam_max:   # P21_PLAN A10 (p22cKD only)
            out["max"] = self.max_term(logits, target, group)
            out["loss"] = loss + self.lam_max * out["max"]
        return out

    @staticmethod
    def max_term(logits: torch.Tensor, target: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        """L_max (P21_PLAN A10): the mean over the batch's clean tiles -- no label-1 pixel, not an anchor -- of
        softplus(max over the tile's non-ignore pixels of the logit z); 0 when there is none.  Smoky and anchor tiles
        (and ignore pixels) get no gradient."""
        n = logits.shape[0]
        g = torch.as_tensor(group, device=logits.device).view(n)
        tgt, z = target.reshape(n, -1), logits.reshape(n, -1)
        ign = tgt == IGNORE_INDEX
        tile = ~(tgt == 1.0).any(dim=1) & (g != GROUP_ANC) & ~ign.all(dim=1)
        if not bool(tile.any()):
            return logits.new_zeros(())
        zmax = z.masked_fill(ign, float("-inf")).amax(dim=1)[tile]
        return nn.functional.softplus(zmax).mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor, group: torch.Tensor,  # noqa: D102
                teacher_logits: torch.Tensor | None = None) -> torch.Tensor:
        return self.terms(logits, target, group, teacher_logits)["loss"]


def load_teacher(path: Path, base: int, expected_sha: str) -> tuple[nn.Module, dict[str, Any]]:
    """p20 b': the frozen teacher (a SmokeUNet checkpoint, read only) -- refused unless its file's sha256 is exactly
    *expected_sha* (the full 64 hex digits); ``eval()`` with every parameter frozen.  Returns it and its provenance."""
    path = Path(path)
    sha = _sha256(path)
    if not expected_sha or sha != str(expected_sha).strip().lower():
        raise ValueError(f"the teacher {path.name} has sha256 {sha}, not the expected {expected_sha!r}")
    model = SmokeUNet(in_ch=3, base=base)
    rec = load_init_weights(model, path, base)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, rec


def _ranks(x: np.ndarray) -> np.ndarray:
    _u, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    return (start + (counts - 1) / 2.0)[inv]


def anchor_drift(p_student: Sequence[float], p_teacher: Sequence[float], p_star: float = CONFIRM_P,
                 quiet: float = QUIET_P, confirm: float = CONFIRM_P) -> dict[str, Any]:
    """BPRIME_DESIGN §3.4: drift of the student from the teacher on anchor regions (per region: the max p over the
    tile).  ``new_fire``: share of regions with p_s >= *p_star* and p_t < *quiet* (confident new fires on
    teacher-quiet regions; ``new_fire_of_quiet`` the same among the quiet ones); ``lost_conf``: share with p_t >=
    *confirm* and p_s < *p_star*; ``spearman``: rank correlation of the maxima (``None`` when one side is constant)."""
    s, t = np.asarray(p_student, np.float64), np.asarray(p_teacher, np.float64)
    n = int(len(s))
    if n == 0:
        return {"n": 0, "new_fire": None, "quiet": 0, "new_fire_of_quiet": None, "lost_conf": None,
                "spearman": None, "mean_abs_diff": None}
    is_quiet = t < quiet
    new = (s >= p_star) & is_quiet
    rs, rt = _ranks(s), _ranks(t)
    sd = float(rs.std() * rt.std())
    rho = float(((rs - rs.mean()) * (rt - rt.mean())).mean() / sd) if sd > 0 else None
    return {"n": n, "new_fire": round(float(new.mean()), 6), "quiet": int(is_quiet.sum()),
            "new_fire_of_quiet": round(float(new.sum() / is_quiet.sum()), 6) if is_quiet.any() else None,
            "lost_conf": round(float(((t >= confirm) & (s < p_star)).mean()), 6),
            "spearman": None if rho is None else round(rho, 6),
            "mean_abs_diff": round(float(np.abs(s - t).mean()), 6),
            "thresholds": {"p_star": p_star, "quiet": quiet, "confirm": confirm}}


@dataclass
class ConfusionAccumulator:
    """Streaming pixel confusion matrix plus a per-image Dice tally."""

    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    per_image_dice: list[float] = field(default_factory=list)

    def update(self, probs: torch.Tensor, target: torch.Tensor, threshold: float) -> None:
        """Fold one batch of probabilities into the accumulator (ignored pixels count nowhere)."""
        pred = (probs >= threshold).float()
        tgt = (target >= 0.5).float()
        ignore = target == IGNORE_INDEX
        if bool(ignore.any()):
            keep = (~ignore).float()
            pred, tgt = pred * keep, tgt * keep
            tn_weight = keep
        else:
            tn_weight = None
        dims = (1, 2, 3)

        tp = (pred * tgt).sum(dims)
        fp = (pred * (1.0 - tgt)).sum(dims)
        fn = ((1.0 - pred) * tgt).sum(dims)
        tn = ((1.0 - pred) * (1.0 - tgt)).sum(dims) if tn_weight is None else \
            ((1.0 - pred) * (1.0 - tgt) * tn_weight).sum(dims)

        self.tp += float(tp.sum())
        self.fp += float(fp.sum())
        self.fn += float(fn.sum())
        self.tn += float(tn.sum())

        denominator = 2.0 * tp + fp + fn
        # An empty prediction on an empty mask is a perfect result, not 0/0.
        dice = torch.where(denominator > 0, 2.0 * tp / denominator.clamp(min=1e-8), torch.ones_like(denominator))
        self.per_image_dice.extend(dice.detach().cpu().tolist())

    def metrics(self) -> dict[str, float]:
        """Micro-averaged (dataset-level) metrics.

        ``dice`` aggregates TP/FP/FN over every pixel of the split rather than
        averaging per-image scores; for binary segmentation this is identical
        to the micro F1, and it is the number quoted as the model's accuracy.
        ``dice_per_image`` is reported alongside for transparency.
        """
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        total = max(tp + fp + fn + tn, 1.0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return {
            "iou": round(tp / (tp + fp + fn), 6) if (tp + fp + fn) > 0 else 0.0,
            "dice": round(2 * tp / (2 * tp + fp + fn), 6) if (2 * tp + fp + fn) > 0 else 0.0,
            "pixel_accuracy": round((tp + tn) / total, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "dice_per_image": round(float(np.mean(self.per_image_dice)), 6) if self.per_image_dice else 0.0,
            "positive_pixel_rate": round((tp + fn) / total, 6),
        }


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #

def _warmup_cosine(epochs: int, warmup_epochs: int = 3, floor: float = 0.02):
    """LR multiplier: linear warmup, then cosine annealing down to ``floor``.

    The warmup matters because the network starts from a prior-initialised
    head; hitting it with the full learning rate immediately destabilises the
    batch-norm statistics.
    """
    epochs = max(1, int(epochs))
    warmup_epochs = max(0, min(int(warmup_epochs), epochs - 1))

    def multiplier(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return multiplier


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    *,
    teacher: nn.Module | None = None,
    anchor_loader: DataLoader | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one validation pass. Returns ``(mean_loss, metrics)``.

    p20 b' (*criterion* a :class:`DistillLoss`; *loader* and *anchor_loader* yield ``(x, y, group)``): returns
    ``(val objective, metrics)`` -- the objective (BPRIME_DESIGN §3.4) is the mean over *loader*'s batches of L_gt +
    lam_pos * L_pos plus lam_anchor x the mean over *anchor_loader*'s batches of L_anc (a weight of 0 adds nothing,
    so bpD's objective is p18's val loss); *metrics* adds ``loss_gt``, ``kl_pos``, ``kl_anchor``, ``objective`` and
    ``anchor_drift`` (:func:`anchor_drift` of the anchor tiles' maxima, student against *teacher*)."""
    if isinstance(criterion, DistillLoss):
        return _evaluate_distill(model, loader, criterion, device, threshold, teacher, anchor_loader)
    model.eval()
    accumulator = ConfusionAccumulator()
    total_loss, batches = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total_loss += float(criterion(logits, targets))
        batches += 1
        accumulator.update(torch.sigmoid(logits).float().cpu(), targets.float().cpu(), threshold)
    return (total_loss / max(batches, 1)), accumulator.metrics()


@torch.no_grad()
def _evaluate_distill(model: nn.Module, loader: DataLoader, criterion: DistillLoss, device: torch.device,
                      threshold: float, teacher: nn.Module | None,
                      anchor_loader: DataLoader | None) -> tuple[float, dict[str, Any]]:
    model.eval()
    accumulator = ConfusionAccumulator()
    gt, pos_kl, max_l, batches = 0.0, 0.0, 0.0, 0
    for images, targets, groups in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        groups = groups.to(device)
        u = teacher(images) if teacher is not None else None
        logits = model(images)
        t = criterion.terms(logits, targets, groups, u)
        gt += float(t["gt"])
        pos_kl += float(t["pos_kl"])
        if "max" in t:
            max_l += float(t["max"])
        batches += 1
        accumulator.update(torch.sigmoid(logits).float().cpu(), targets.float().cpu(), threshold)
    anc_kl, anc_batches = 0.0, 0
    p_s: list[np.ndarray] = []
    p_t: list[np.ndarray] = []
    if anchor_loader is not None and teacher is not None:
        for images, targets, groups in anchor_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            groups = groups.to(device)
            u = teacher(images)
            logits = model(images)
            anc_kl += float(criterion.terms(logits, targets, groups, u)["anchor_kl"])
            anc_batches += 1
            p_s.append(torch.sigmoid(logits).flatten(1).amax(dim=1).float().cpu().numpy())
            p_t.append(torch.sigmoid(u).flatten(1).amax(dim=1).float().cpu().numpy())
    val_gt, val_pos = gt / max(batches, 1), pos_kl / max(batches, 1)
    val_anc = anc_kl / max(anc_batches, 1)
    objective = val_gt
    if criterion.lam_pos:
        objective = objective + criterion.lam_pos * val_pos
    if criterion.lam_anchor:
        objective = objective + criterion.lam_anchor * val_anc
    if criterion.lam_max:   # p22cKD only
        objective = objective + criterion.lam_max * (max_l / max(batches, 1))
    metrics: dict[str, Any] = dict(accumulator.metrics())
    metrics.update(loss_gt=val_gt, kl_pos=val_pos, kl_anchor=val_anc, objective=objective,
                   anchor_drift=anchor_drift(np.concatenate(p_s) if p_s else [], np.concatenate(p_t) if p_t else []))
    return objective, metrics


def plot_curves(history: list[dict[str, Any]], path: Path) -> None:
    """Write the training-curve figure (Agg backend, no display needed)."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    epochs = [h["epoch"] for h in history]
    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)

    ax_loss.plot(epochs, [h["train_loss"] for h in history], label="train loss", lw=1.8)
    ax_loss.plot(epochs, [h["val_loss"] for h in history], label="val loss", lw=1.8)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("BCE + Dice loss")
    ax_loss.set_title("SmokeUNet loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    # NB: for a binary mask the micro-averaged F1 *is* the micro Dice, so
    # plotting both just hides one line under the other.  Precision and recall
    # are shown instead -- they are what actually move.
    curves = (
        ("val_dice", "val Dice (= micro F1)", 2.2, "-"),
        ("val_iou", "val IoU", 1.6, "-"),
        ("val_pixel_accuracy", "val pixel accuracy", 1.6, "-"),
        ("val_precision", "val precision", 1.2, "--"),
        ("val_recall", "val recall", 1.2, ":"),
    )
    for key, label, width, style in curves:
        if key in history[0]:
            ax_metric.plot(epochs, [h[key] for h in history], label=label, lw=width, ls=style)
    ax_metric.axhline(0.80, color="crimson", ls="--", lw=1.2, label="0.80 NFR target")
    ax_metric.set_xlabel("epoch")
    ax_metric.set_ylabel("score")
    ax_metric.set_ylim(0.0, 1.02)
    ax_metric.set_title("SmokeUNet validation metrics")
    ax_metric.grid(alpha=0.3)
    ax_metric.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path))
    plt.close(fig)
    logger.info("Wrote training curve -> %s", path)


def train(
    dataset_root: Path = SYNTH_DATASET_DIR,
    out_path: Path = DEFAULT_SEGMENTER_WEIGHTS,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    base: int = 16,
    limit: int | None = None,
    patience: int = 10,
    warmup_epochs: int = 3,
    seed: int = 1337,
    num_workers: int = 0,
    threshold: float = 0.5,
    data_source: str = "synth",
    composite: dict[str, Any] | None = None,
    init_weights: Path | None = None,
    select: str = "dice",
    synth_mix: float = 0.0,
    p18_test_mode: bool = False,
    distill: dict[str, Any] | None = None,
    bprime_test_mode: bool = False,
    override_design: bool = False,
) -> dict[str, Any]:
    """Train the segmenter and save the best checkpoint.

    Args:
        dataset_root: Where ``synth_dataset`` wrote ``train``/``val``.
        out_path: Checkpoint destination.
        epochs: Maximum number of epochs.
        batch_size: Mini-batch size.
        lr: AdamW peak learning rate.  Reached after ``warmup_epochs`` and then
            cosine-annealed to 2% of it.  The spec's 3e-4 converged too slowly
            to clear the accuracy target inside a sane epoch budget on this
            dataset; 1e-3 with warmup reaches the same place several times
            faster and is stable.
        weight_decay: AdamW weight decay.
        base: :class:`SmokeUNet` width.
        limit: Cap samples per split (fast smoke runs).
        patience: Stop after this many epochs without a new best val Dice.
        warmup_epochs: Linear learning-rate warmup length.
        seed: Torch/NumPy seed.
        num_workers: DataLoader workers (0 keeps MPS deterministic and avoids
            macOS spawn overhead for a dataset this small).
        threshold: Probability threshold used for the reported metrics.
        data_source: ``"synth"`` (the on-disk smoke_synth set, the default),
            ``"composite"`` (smoke_synth v3, generated on the fly; train tiles
            are re-drawn every epoch, validation tiles are fixed) or
            ``"composite_shards"`` (pre-rendered tiles: ``composite={"shards": DIR}``
            with ``DIR/train`` and ``DIR/val``).
        composite: ``CompositeDataset`` options for ``data_source="composite"``:
            ``cache`` (required), ``train`` / ``val`` sample counts, and any
            :class:`~mlcore.training.composite_dataset.CompositeGenerator`
            keyword (e.g. ``cver_share``).  The validation tiles are generated
            once and held in RAM, so every epoch is scored on identical tiles.
        init_weights: Composite runs only: start from this SmokeUNet checkpoint
            (read, never written) instead of a random initialisation.
        select: ``"dice"`` keeps the epoch with the best val Dice (default);
            ``"val_loss"`` the epoch with the lowest val loss.  ``patience``
            counts epochs without a new best of the same quantity.
        synth_mix: Composite runs only: share of each training epoch drawn
            from the on-disk v2 smoke_synth train split at ``dataset_root``
            (the rest is composite).  0 = composite only.
        p18_test_mode: real_frames with a p18 mix only: waive the prereg's
            minimum of consensus fakes (tests, toy runs); refuses an
            ``out_path`` under a ``p18/models`` folder or named as a p18
            candidate, and is recorded in the checkpoint (p18.py's chain of
            custody refuses such a checkpoint).  The pre-training gates
            (``real_frames.p18_gates``) are never waived.
        distill: real_frames with a b' mix (bpD / bpKD) only, and required
            there: ``teacher`` (checkpoint path), ``teacher_sha`` (its full
            sha256), ``lam_anchor``, ``lam_pos``, ``tau_clean``,
            ``hard_targets`` -- :class:`DistillLoss`'s settings.  bpD requires
            hard targets and both weights 0; bpKD soft clean targets and
            ``lam_anchor > 0``.  The b' gates (``real_frames.bprime_gates``) are
            never waived; ``select`` must be ``"val_objective"``.
        bprime_test_mode: b' mixes only (tests, toy runs): waives that the
            teacher and the init are shipped (``SHIPPED_SHA256``); refuses an
            ``out_path`` under a ``p20/models`` folder or named as a b'
            candidate; recorded in the checkpoint.
        override_design: bpKD / p21KD only: allows a schedule other than
            ``RUN_DESIGN`` (lr, epochs, warmup, patience, train tiles); without
            it such a run is refused (outside ``bprime_test_mode``).  The
            design, the effective values and the overrides are recorded.

    Returns:
        A summary dict with the best metrics, the history and timings.
    """
    if data_source not in {"synth", "composite", "composite_shards", "real_frames"}:
        raise ValueError(f"data_source must be 'synth', 'composite', 'composite_shards' or 'real_frames', "
                         f"got {data_source!r}")
    composite_like = data_source in {"composite", "composite_shards", "real_frames"}
    if select not in {"dice", "val_loss", "val_objective"}:
        raise ValueError(f"select must be 'dice', 'val_loss' or 'val_objective', got {select!r}")
    if not 0.0 <= float(synth_mix) < 1.0:
        raise ValueError(f"synth_mix must be in [0, 1), got {synth_mix}")
    if not composite_like and (init_weights is not None or synth_mix):
        raise ValueError("init_weights and synth_mix are composite-run options")
    if p18_test_mode and data_source != "real_frames":
        raise ValueError("p18_test_mode is a real_frames (p18 mix) option")
    if (bprime_test_mode or override_design or distill is not None or select == "val_objective") \
            and data_source != "real_frames":
        raise ValueError("distill, bprime_test_mode, override_design and select='val_objective' are real_frames (b' "
                         "mix) options")
    bprime = False
    teacher = teacher_record = None
    real_anc_val = anc_val_ds = anc_val_loader = None
    curve_path = Path(TRAINING_CURVE_PATH)
    if composite_like:
        out_path = Path(out_path)
        if out_path.resolve() == Path(DEFAULT_SEGMENTER_WEIGHTS).resolve() or out_path.name == "smoke_unet.pt":
            raise ValueError(f"refusing to write the shipped segmenter weights from a composite run: {out_path}")
        if init_weights is not None and out_path.resolve() == Path(init_weights).resolve():
            raise ValueError(f"refusing to overwrite the init checkpoint: {out_path}")
        curve_path = out_path.with_suffix(".curve.png")
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))

    device = get_device()
    logger.info("Training on device: %s", device_string(device))

    worker_init = None
    val_digest = None
    val_seconds = 0.0
    if data_source == "composite":
        from .composite_dataset import CompositeDataset  # noqa: PLC0415

        worker_init = _loader_worker_init if num_workers else None
        mp_context = COMPOSITE_MP_CONTEXT if num_workers else None
        opts = dict(composite or {})
        cache = opts.pop("cache")
        n_train, n_val = int(opts.pop("train", 2800)), int(opts.pop("val", 700))
        if limit:
            n_train, n_val = min(n_train, int(limit)), min(n_val, max(1, int(limit) // 4))
        n_synth = int(round(n_train * float(synth_mix))) if synth_mix else 0
        if synth_mix and not 0 < n_synth < n_train:
            raise ValueError(f"synth_mix {synth_mix} of {n_train} tiles leaves no tiles for one of the sources")
        train_ds = CompositeDataset(cache, "train", length=n_train - n_synth, seed=seed, resample_each_epoch=True,
                                    **opts)
        val_gen = CompositeDataset(cache, "val", length=n_val, seed=seed + 1, **opts)
        composite_train_manifest = train_ds.manifest()
        if n_synth:
            synth_ds = SmokeSegDataset(dataset_root, "train", augment=True, cache=False, seed=seed)
            train_ds = MixedStream(train_ds, synth_ds, n_synth, seed)
        t_val = time.time()
        val_ds = freeze_tiles(val_gen, val_gen.size, num_workers, multiprocessing_context=mp_context)
        val_seconds = time.time() - t_val
        val_digest = val_ds.digest()
        logger.info("Froze %d composite val tiles in %.1fs (sha256 %s).", len(val_ds), val_seconds, val_digest[:16])
    elif data_source == "composite_shards":
        # Round 4g (ruling 1): pre-rendered tiles (composite_render) under <shards>/train and <shards>/val.
        # P3n (ruling 67): a dual-arm render is trained on one arm (train and val alike); per_epoch tiles a epoch
        opts = dict(composite or {})
        shards, arm, per_epoch = Path(opts["shards"]), opts.get("arm"), opts.get("train_per_epoch")
        train_ds = ShardTiles(shards / "train", augment=True, limit=limit, cache=False, seed=seed, arm=arm)
        val_ds = ShardTiles(shards / "val", augment=False, limit=(max(1, limit // 4) if limit else None),
                            seed=seed + 1, arm=arm)
        composite_train_manifest = train_ds.manifest()
        val_shard_manifest = val_ds.manifest()
        if per_epoch:
            train_ds = EpochSample(train_ds, min(int(per_epoch), len(train_ds)), seed)
            composite_train_manifest["per_epoch"] = {"tiles": train_ds.n, "of": len(train_ds.dataset),
                                                     "draw": "without replacement, seeded by (seed, epoch)"}
        if synth_mix:
            n_synth = int(round(len(train_ds) * float(synth_mix) / (1.0 - float(synth_mix))))
            synth_ds = SmokeSegDataset(dataset_root, "train", augment=True, cache=False, seed=seed)
            train_ds = MixedStream(train_ds, synth_ds, max(1, n_synth), seed)
    elif data_source == "real_frames":
        # p7 (rulings 80 / 81): real exhaust frames, tiles cut as c_ver cuts them; the prereg's mix.  p18: plus the
        # r6c fakes and their r6cc backgrounds (v2 share 0, so only --synth-mix 0 agrees with it).
        from .real_frames import (  # noqa: PLC0415
            ANCHOR_VAL_TILES,
            BPRIME_MIXES,
            P21_MIXES,
            P21A_MIX,
            P22_MIXES,
            P22A_MIX,
            P22B_MIX,
            P22C_MIX,
            P22E_MIX,
            P22F_MIXES,
            P23_ARM,
            P7_MIXES,
            P7_TILE,
            P18_MIN_FAKES,
            RealFrameTiles,
            bprime_gates,
            p21_gates,
            p21a_gates,
            p22a_gates,
            p22b_gates,
            p22e_gates,
            p22f_gates,
            p23_gates,
            p18_gates,
        )

        opts = dict(composite or {})
        mix_name = str(opts["mix"])
        lam03_mixes = (*P22F_MIXES, P23_ARM["mix"])   # lambda_max fixed at P22F_LAM_MAX
        mixes = {**P7_MIXES, **P21_MIXES, **P22_MIXES}
        if mix_name not in mixes:
            raise ValueError(f"unknown p7 mix {mix_name!r} (one of {sorted(mixes)})")
        mix = mixes[mix_name]
        v2 = float(mix.get("v2", 0.0))
        if synth_mix and abs(float(synth_mix) - v2) > 1e-9:
            raise ValueError(f"--synth-mix {synth_mix} contradicts mix {mix_name}'s v2 share {v2}")
        synth_mix = v2
        kept_doc = json.loads(Path(opts["kept"]).read_text())
        if kept_doc.get("toy") and not limit:
            raise ValueError(f"{opts['kept']} is a toy kept list (every labelled frame): toy runs need --limit")
        n_train, n_val = int(opts.get("train") or 4000), int(opts.get("val") or 1000)
        if limit:
            n_train, n_val = min(n_train, int(limit)), min(n_val, max(4, int(limit) // 4))
        n_synth, n_val_synth = int(round(n_train * v2)), int(round(n_val * v2))
        shares = {k: v for k, v in mix.items() if k != "v2"}
        bprime = mix_name in BPRIME_MIXES or mix_name in P21_MIXES or mix_name in P22_MIXES   # p21KD: bpKD's objective on a p21 index
        bprime_record = None
        if not bprime:
            if distill is not None:
                raise ValueError("distill is for the b' mixes only (bpD, bpKD, p21KD, p21KDa)")
            if bprime_test_mode:
                raise ValueError("--bprime-test-mode is for the b' mixes only (bpD, bpKD, p21KD, p21KDa)")
            if override_design:
                raise ValueError(f"--override-design is for {DESIGN_MIXES} only")
            if select == "val_objective":
                raise ValueError("select='val_objective' is the b' mixes' selection (bpD, bpKD, p21KD, p21KDa)")
        else:   # p20 b' (BPRIME_DESIGN §3, §8 T5)
            if distill is None:
                raise ValueError(f"the b' mixes need distill={{teacher, teacher_sha, lam_anchor, lam_pos, tau_clean, "
                                 f"hard_targets}} (--distill-teacher, --distill-sha, ...) for {mix_name}")
            hard = bool(distill.get("hard_targets"))
            lam_a = float(distill.get("lam_anchor", LAM_ANCHOR))
            lam_p = float(distill.get("lam_pos", LAM_POS))
            tau = float(distill.get("tau_clean", TAU_CLEAN))
            if mix_name == "bpD" and not (hard and lam_a == 0.0 and lam_p == 0.0):
                raise ValueError(f"bpD requires --hard-targets --lam-anchor 0 --lam-pos 0 (got hard_targets={hard}, "
                                 f"lam_anchor={lam_a}, lam_pos={lam_p})")
            if mix_name in ("bpKD", "p21KD", P21A_MIX, P22A_MIX, P22B_MIX, P22C_MIX, P22E_MIX, *lam03_mixes) and (hard or lam_a <= 0.0):
                raise ValueError(f"{mix_name} trains with soft clean targets and lam_anchor > 0 (got "
                                 f"hard_targets={hard}, "
                                 f"lam_anchor={lam_a})")
            if select != "val_objective":
                raise ValueError(f"the b' mixes select by val_objective (--select val_objective), not {select!r}")
            out_parts = Path(out_path).resolve().parts
            in_models = any(a in ("p20", "p21") and b == "models" for a, b in zip(out_parts, out_parts[1:]))
            if bprime_test_mode and (in_models
                                     or Path(out_path).name.startswith(("smoke_unet.candidate_bp",
                                                                        "smoke_unet.candidate_p21"))):
                raise ValueError(f"--bprime-test-mode refuses to write a b' candidate: {out_path}")
            if mix_name == P23_ARM["mix"]:   # p23 (P23_PLAN A6): p22f's gates on its parent + the new frames' gates
                gates = p23_gates(opts["index"])
            elif mix_name in P22F_MIXES:   # p22f (A13): p22b's gates on its parent + the fake pools' gates
                gates = p22f_gates(opts["index"])
                if gates["mix"] != mix_name:
                    raise ValueError(f"the p22f index was built for {gates['mix']}, not {mix_name}")
            elif mix_name == P22E_MIX:   # p22e (A12): p22b's gates on its parent + the r6l gates
                gates = p22e_gates(opts["index"])
            elif mix_name in (P22B_MIX, P22C_MIX):   # p22b (A9): p22a's gates on its parent + the ccr gates
                gates = p22b_gates(opts["index"])
            elif mix_name == P22A_MIX:   # p22a: p21KDa's gates on its parent + the ccn gates
                gates = p22a_gates(opts["index"])
            elif mix_name == P21A_MIX:   # P21_PLAN A4: the p18 base, no b' fakes -- its own gate path
                gates = p21a_gates(opts["index"])
            elif mix_name in P21_MIXES:   # P21_PLAN §3-§4: the b' base index's gates + the labels' passing QA
                gates = p21_gates(opts["index"])
            else:   # §7.3: G7, G7b, G7d, G7e, QA sheets, realism gates, darkness audit
                gates = bprime_gates(opts["index"])
            teacher, teacher_record = load_teacher(Path(distill["teacher"]), base, str(distill.get("teacher_sha")))
            init_sha = _sha256(Path(init_weights)) if init_weights is not None else None
            if not bprime_test_mode and (teacher_record["sha256"] != SHIPPED_SHA256 or init_sha != SHIPPED_SHA256):
                raise ValueError(f"b' arms distil from and start at shipped (sha256 {SHIPPED_SHA256[:12]}...): teacher "
                                 f"{teacher_record['sha256'][:12]}, init {str(init_sha)[:12]} (only "
                                 f"--bprime-test-mode waives it)")
            effective = {"lr": float(lr), "epochs": int(epochs), "warmup_epochs": int(warmup_epochs),
                         "patience": int(patience), "train_tiles": int(opts.get("train") or 4000)}
            overridden = {k: v for k, v in effective.items() if v != RUN_DESIGN[k]} if mix_name in DESIGN_MIXES else {}
            if mix_name not in DESIGN_MIXES and override_design:
                raise ValueError(f"override_design is for {DESIGN_MIXES} (the design's schedule), not {mix_name}")
            if overridden and not override_design and not bprime_test_mode:
                raise ValueError(f"{mix_name} runs the design's schedule {RUN_DESIGN}; {overridden} needs "
                                 "--override-design (recorded in the checkpoint; test mode waives it)")
            run_design = {"design": dict(RUN_DESIGN) if mix_name in DESIGN_MIXES else None, "effective": effective,
                          "overridden": overridden, "override_design": bool(override_design)}
            criterion_kwargs = {"tau_clean": tau, "lam_anchor": lam_a, "lam_pos": lam_p, "soft_clean": not hard}
            lam_dflt = P22F_LAM_MAX if mix_name in lam03_mixes else LAM_MAX if mix_name in (P22C_MIX, P22E_MIX) else 0.0
            lam_mx = float(distill.get("lam_max", lam_dflt))
            if lam_mx and mix_name not in (P22C_MIX, P22E_MIX, *lam03_mixes):
                raise ValueError(f"lam_max is for p22cKD / p22eKD only, and the p22f / p23 mixes (got {lam_mx} on {mix_name})")
            if lam_mx:
                criterion_kwargs["lam_max"] = lam_mx
            n_anc_val = min(ANCHOR_VAL_TILES, max(4, int(limit) // 4)) if limit else ANCHOR_VAL_TILES
            bprime_record = {"gates": gates, "test_mode": bool(bprime_test_mode), "mix": mix_name,
                             "teacher_sha256": teacher_record["sha256"], "init_sha256": init_sha,
                             "anchor_val_tiles": n_anc_val, "run_design": run_design,
                             "design": "p23/P23_PLAN.md" if mix_name == P23_ARM["mix"] else
                             "p21/P21_PLAN.md" if mix_name in P21_MIXES or mix_name in P22_MIXES else "p20/BPRIME_DESIGN.md"}
        is_p18 = not bprime and bool(shares.get("r6c") or shares.get("r6cc"))
        p18_record = None
        if p18_test_mode and not is_p18:
            raise ValueError("--p18-test-mode is for the p18 mixes only")
        if is_p18:
            out_parts = Path(out_path).resolve().parts
            if p18_test_mode and (any(a == "p18" and b == "models" for a, b in zip(out_parts, out_parts[1:]))
                                  or Path(out_path).name.startswith("smoke_unet.candidate_p18")):
                raise ValueError(f"--p18-test-mode refuses to write a p18 candidate: {out_path}")
            gates = p18_gates(opts["index"])   # prereg A1.2 / A1.3: G7, G7b, QA sheet, for this very index
            n_fakes = int((json.loads(Path(opts["index"]).read_text()).get("r6c") or {}).get("n_fakes", 0))
            if n_fakes < P18_MIN_FAKES and not p18_test_mode:
                raise ValueError(f"{opts['index']} holds {n_fakes} consensus fakes: the p18 prereg trains only with "
                                 f"at least {P18_MIN_FAKES}")
            p18_record = {"gates": gates, "n_fakes": n_fakes, "min_fakes": P18_MIN_FAKES,
                          "test_mode": bool(p18_test_mode)}
        if bprime:
            real_train = RealFrameTiles(opts["index"], "train", shares, n_train, seed, kept=kept_doc["kept"],
                                        return_group=True)
            gt_shares = {k: v for k, v in shares.items() if k != "anc"}   # §3.4: the arm's GT shares, val sources
            real_val = RealFrameTiles(opts["index"], "val", gt_shares, n_val, seed + 1, kept=kept_doc["kept"],
                                      resample=False, return_group=True)
            real_anc_val = RealFrameTiles(opts["index"], "val", {"anc": 1.0}, n_anc_val, seed + 2,
                                          kept=kept_doc["kept"], resample=False, return_group=True)
        else:
            real_train = RealFrameTiles(opts["index"], "train", shares, n_train - n_synth, seed, kept=kept_doc["kept"])
            real_val = RealFrameTiles(opts["index"], "val", shares, n_val - n_val_synth, seed + 1,
                                      kept=kept_doc["kept"], resample=False)
        worker_init = _loader_worker_init if num_workers else None
        composite_train_manifest = {**real_train.manifest(), "mix": mix_name, "mix_shares": dict(mix),
                                    "kept_file": {"path": str(opts["kept"]), "sha256": _sha256(Path(opts["kept"])),
                                                  "n_kept": kept_doc.get("n_kept"), "toy": bool(kept_doc.get("toy"))},
                                    "p18": p18_record}
        if bprime:
            composite_train_manifest["bprime"] = bprime_record
        train_ds = real_train
        if n_synth:
            train_ds = MixedStream(real_train, SmokeSegDataset(dataset_root, "train", augment=True, cache=False,
                                                               seed=seed), n_synth, seed)
        t_val = time.time()
        val_ds = freeze_tiles(real_val, P7_TILE, num_workers,
                              multiprocessing_context=COMPOSITE_MP_CONTEXT if num_workers else None)
        if n_val_synth:
            v2_val = SmokeSegDataset(dataset_root, "val", augment=False, cache=False, seed=seed + 1)
            pick = np.sort(np.random.default_rng([seed, 0x7A1]).permutation(len(v2_val))[:n_val_synth])
            val_ds = _concat_frozen(val_ds, freeze_tiles(_Picked(v2_val, pick), P7_TILE, 0))
        val_seconds = time.time() - t_val
        val_digest = val_ds.digest()
        real_val_manifest = {**real_val.manifest(), "frozen_sha256": val_digest, "v2_tiles": n_val_synth,
                             "real_tiles": len(real_val)}
        if bprime:   # §3.4: the frozen anchor-val tiles (bpKD's objective; both arms' drift)
            anc_val_ds = freeze_tiles(real_anc_val, P7_TILE, num_workers,
                                      multiprocessing_context=COMPOSITE_MP_CONTEXT if num_workers else None)
            real_val_manifest["anchor_val"] = {**real_anc_val.manifest(), "frozen_sha256": anc_val_ds.digest()}
        logger.info("Froze %d p7 val tiles (%d v2) in %.1fs (sha256 %s).", len(val_ds), n_val_synth, val_seconds,
                    val_digest[:16])
    else:
        train_ds = SmokeSegDataset(dataset_root, "train", augment=True, limit=limit, seed=seed)
        val_ds = SmokeSegDataset(dataset_root, "val", augment=False, limit=(limit // 4 if limit else None),
                                 seed=seed + 1)
    logger.info("Dataset: %d train / %d val samples.", len(train_ds), len(val_ds))

    if data_source == "composite":
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                  drop_last=len(train_ds) > batch_size, worker_init_fn=worker_init,
                                  multiprocessing_context=mp_context)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)   # in RAM
    elif data_source == "real_frames":
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                  drop_last=len(train_ds) > batch_size, worker_init_fn=worker_init,
                                  multiprocessing_context=COMPOSITE_MP_CONTEXT if num_workers else None)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)   # in RAM
        anc_val_loader = (DataLoader(anc_val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
                          if anc_val_ds is not None else None)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            drop_last=len(train_ds) > batch_size
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = SmokeUNet(in_ch=3, base=base)
    init_record = None
    if init_weights is not None:
        init_record = load_init_weights(model, Path(init_weights), base)
        logger.info("Initialised from %s (sha256 %s).", init_weights, init_record["sha256"][:16])
    model = model.to(device)
    logger.info("SmokeUNet parameters: %s", f"{model.count_parameters():,}")

    if bprime:   # p20 b': the anti-churn objective against the frozen teacher
        criterion = DistillLoss(**criterion_kwargs)
        teacher = teacher.to(device)
        logger.info("b' %s: teacher %s (sha256 %s), %s.", mix_name, distill["teacher"],
                    teacher_record["sha256"][:16], criterion.config())
    else:
        criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _warmup_cosine(epochs, warmup_epochs))

    manifest: dict[str, Any] = {}
    manifest_path = Path(dataset_root) / "manifest.json"
    if composite_like:
        manifest = {"train": composite_train_manifest,
                    "val": ({**val_gen.manifest(), "frozen_sha256": val_digest} if data_source == "composite"
                            else real_val_manifest if data_source == "real_frames" else val_shard_manifest),
                    "data_source": data_source,
                    "init": init_record or {"path": None, "note": "random initialisation"},
                    "select": select,
                    "run": {"epochs": int(epochs), "lr": float(lr), "warmup_epochs": int(warmup_epochs),
                            "batch_size": int(batch_size), "weight_decay": float(weight_decay), "seed": int(seed),
                            "patience": int(patience), "train_tiles_per_epoch": len(train_ds)}}
        if bprime:   # the distill config and the teacher's sha (BPRIME_DESIGN §8 T5)
            manifest["distill"] = {**criterion.config(), "teacher": teacher_record,
                                   "objective": "L = L_gt + lam_anchor * L_anc + lam_pos * L_pos (BPRIME_DESIGN §3.2)",
                                   "test_mode": bool(bprime_test_mode), "mix": mix_name}
        if isinstance(train_ds, MixedStream):
            synth_manifest = {}
            if manifest_path.is_file():
                try:
                    synth_manifest = json.loads(manifest_path.read_text())
                except json.JSONDecodeError:
                    synth_manifest = {}
            manifest["mix"] = {"synth_share": float(synth_mix), "composite_tiles": train_ds.n_primary,
                               "synth_tiles": train_ds.n_secondary, "synth_root": str(dataset_root),
                               "synth_train_pairs": len(train_ds.secondary),
                               "synth_generator_version": synth_manifest.get("generator_version"),
                               "synth_background_source": synth_manifest.get("background_source")}
    elif manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}

    history: list[dict[str, Any]] = []
    best_dice = -1.0
    best_loss = math.inf
    best_objective = math.inf
    best_metrics: dict[str, float] = {}
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.time()

    for epoch in range(1, int(epochs) + 1):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        geometry = real_train.geometry_counts() if data_source == "real_frames" else None
        model.train()
        epoch_started = time.time()
        running, batches = 0.0, 0
        term_sums = {"gt": 0.0, "anchor_kl": 0.0, "pos_kl": 0.0}
        for batch in train_loader:
            if bprime:   # (x, y, group); the teacher sees the identical tensor, without grad
                images, targets, groups = batch
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                groups = groups.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    u = teacher(images) if criterion.needs_teacher else None
                terms = criterion.terms(model(images), targets, groups, u)
                loss = terms["loss"]
                for k in term_sums:
                    term_sums[k] += float(terms[k].detach())
            else:
                images, targets = batch
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        scheduler.step()

        train_loss = running / max(batches, 1)
        train_seconds = time.time() - epoch_started
        extras: dict[str, Any] = {}
        if bprime:
            val_objective, metrics = evaluate_split(model, val_loader, criterion, device, threshold, teacher=teacher,
                                                    anchor_loader=anc_val_loader)
            extras = {k: metrics.pop(k) for k in ("loss_gt", "kl_pos", "kl_anchor", "objective", "anchor_drift")}
            val_loss = extras["loss_gt"]
        else:
            val_loss, metrics = evaluate_split(model, val_loader, criterion, device, threshold)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "seconds": round(time.time() - epoch_started, 2),
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        if composite_like:
            record["train_seconds"] = round(train_seconds, 2)
        if geometry is not None:
            record["geometry"] = geometry           # ruling 81: the epoch's crop geometries, per tile kind
            record["pos_source_tiles"] = real_train.source_counts()   # ruling 82: source-first sampling
            if real_train.alloc.get("n8r"):
                record["n8r_origin_tiles"] = real_train.origin_counts()   # p8 amendment 2: 50 / 50 by origin
        if bprime:   # §3.4: the objective's terms and the anchor drift, every epoch
            record.update(val_objective=round(extras["objective"], 6), val_kl_pos=round(extras["kl_pos"], 6),
                          val_kl_anchor=round(extras["kl_anchor"], 6), anchor_drift=extras["anchor_drift"],
                          train_terms={k: round(v / max(batches, 1), 6) for k, v in term_sums.items()},
                          groups=real_train.group_counts(), twin_draws=real_train.twin_draw_counts(),
                          anc_origin_tiles=real_train.anchor_origin_counts(),
                          polarity_tiles=real_train.polarity_counts()["tiles"])
        history.append(record)
        logger.info(
            "epoch %02d/%d  train %.4f  val %.4f  dice %.4f  iou %.4f  acc %.4f  P %.4f  R %.4f  (%.1fs)",
            epoch, epochs, train_loss, val_loss, metrics["dice"], metrics["iou"],
            metrics["pixel_accuracy"], metrics["precision"], metrics["recall"], record["seconds"],
        )

        if select == "val_objective":
            improved = extras["objective"] < best_objective - 1e-6
        elif select == "val_loss":
            improved = val_loss < best_loss - 1e-6
        else:
            improved = metrics["dice"] > best_dice + 1e-4
        if improved:
            best_dice = metrics["dice"]
            best_loss = val_loss
            best_metrics = dict(metrics) if select == "dice" else {**metrics, "val_loss": round(val_loss, 6)}
            if select == "val_objective":
                best_objective = extras["objective"]
                best_metrics.update(val_objective=round(best_objective, 6), anchor_drift=extras["anchor_drift"])
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(model, out_path, base, best_metrics, manifest, epoch, history)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info("Early stop: val %s has not improved for %d epochs.",
                            {"val_loss": "loss", "val_objective": "objective"}.get(select, "Dice"), patience)
                break

    elapsed = time.time() - started
    if history:
        plot_curves(history, curve_path)

    summary = {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "epochs_run": len(history),
        "elapsed_seconds": round(elapsed, 2),
        "device": device_string(device),
        "checkpoint": str(out_path),
        "history": history,
    }
    if composite_like:
        summary.update({"select": select, "val_freeze_seconds": round(val_seconds, 2), "val_sha256": val_digest,
                        "init": init_record, "train_tiles_per_epoch": len(train_ds), "val_tiles": len(val_ds)})
        if best_epoch:
            summary["best_val_loss"] = round(best_loss, 6)
            if select == "val_objective":
                summary["best_val_objective"] = round(best_objective, 6)
        if bprime:
            summary.update(distill=manifest.get("distill"),
                           anchor_val_sha256=real_val_manifest["anchor_val"]["frozen_sha256"])
        Path(out_path).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1, default=str))
    logger.info(
        "Training finished in %.1fs. Best epoch %d -- dice %.4f, pixel acc %.4f, IoU %.4f.",
        elapsed, best_epoch, best_metrics.get("dice", 0.0),
        best_metrics.get("pixel_accuracy", 0.0), best_metrics.get("iou", 0.0),
    )
    return summary


def _save_checkpoint(
    model: SmokeUNet,
    out_path: Path,
    base: int,
    metrics: dict[str, float],
    manifest: dict[str, Any],
    epoch: int,
    history: list[dict[str, Any]],
) -> None:
    """Persist the best model so far, atomically."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": "SmokeUNet",
        "base": int(base),
        "input_size": 256,
        "params": int(model.count_parameters()),
        "metrics": metrics,
        "epoch": int(epoch),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset_manifest": manifest,
        # History up to and including this epoch. The full run history goes
        # into ml_assets/training_curve.png, which is written at the end.
        "history": history,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(out_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mlcore.training.train_unet",
        description="Train the SmokeUNet segmentation model.",
    )
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"default {RUN_LEGACY['epochs']} (bpKD / p21KD: the design's {RUN_DESIGN['epochs']})")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None,
                        help=f"default {RUN_LEGACY['lr']:g} (bpKD / p21KD: the design's {RUN_DESIGN['lr']:g})")
    parser.add_argument("--base", type=int, default=16, help="SmokeUNet width")
    parser.add_argument("--limit", type=int, default=None, help="cap samples per split for a fast smoke run")
    parser.add_argument("--patience", type=int, default=None,
                        help=f"default {RUN_LEGACY['patience']} (bpKD / p21KD: the design's {RUN_DESIGN['patience']})")
    parser.add_argument("--warmup", type=int, default=None,
                        help=f"linear LR warmup epochs, default {RUN_LEGACY['warmup_epochs']} (bpKD / p21KD: the "
                             f"design's {RUN_DESIGN['warmup_epochs']})")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--data", type=str, default=str(SYNTH_DATASET_DIR))
    parser.add_argument("--out", type=str, default=None,
                        help=f"checkpoint path (default {DEFAULT_SEGMENTER_WEIGHTS.name}; "
                             f"{COMPOSITE_CANDIDATE.name} with --dataset composite)")
    parser.add_argument("--dataset", choices=("synth", "composite", "composite_shards", "real_frames"),
                        default="synth",
                        help="synth: the on-disk smoke_synth set at --data (default); "
                             "composite: smoke_synth v3 generated on the fly from --composite-cache; "
                             "composite_shards: pre-rendered composite tiles under --shards (train/ and val/); "
                             "real_frames: p7 real exhaust frames (--real-index, --real-kept, --real-mix)")
    parser.add_argument("--shards", type=str, default=None,
                        help="composite_shards: directory holding the composite_render outputs train/ and val/")
    parser.add_argument("--mask-arm", choices=("S", "R"), default=None,
                        help="composite_shards: the label arm of a dual-arm render (masks_S/ or masks_R/)")
    parser.add_argument("--shard-train-per-epoch", type=int, default=None,
                        help="composite_shards: tiles per epoch, drawn without replacement from the train render")
    parser.add_argument("--composite-cache", type=str, default=None, help="composite_dataset build cache")
    parser.add_argument("--composite-train", type=int, default=2800, help="composite tiles per training epoch")
    parser.add_argument("--composite-val", type=int, default=700, help="composite validation tiles (fixed)")
    parser.add_argument("--cver-share", type=float, default=None, help="share of c_ver region crops (default 0.5)")
    parser.add_argument("--init", type=str, default=None,
                        help="composite runs: start from this SmokeUNet checkpoint (read only) instead of random init")
    parser.add_argument("--select", choices=("dice", "val_loss", "val_objective"), default="dice",
                        help="keep the epoch with the best val Dice (default), the lowest val loss, or (b' mixes) the "
                             "lowest val objective")
    parser.add_argument("--real-index", type=str, default=None, help="real_frames: the p7 tile index")
    parser.add_argument("--real-kept", type=str, default=None, help="real_frames: the QA-kept list (real_frames kept)")
    parser.add_argument("--real-mix", choices=("p7A", "p7B", "p8A", "p8B", "p18A", "p18B", "bpD", "bpKD", "p21KD",
                                               "p21KDa", "p22aKD", "p22bKD", "p22cKD", "p22eKD",
                                               "p22fKD", "p22fLKD", "p23KD"),
                        default=None,
                        help="real_frames: the prereg's mix (p8: with the index's N8 negatives; p18: with the "
                             "index's r6c fakes and r6cc backgrounds, v2 share 0; b' bpD / bpKD: a b' index, "
                             "p21KD: a p21 index (bpKD plus ytr / ytc), p21KDa: a p21a index (P21_PLAN A4: the "
                             "p18 base, anchors, ytr / ytc), "
                             "with the distillation flags)")
    parser.add_argument("--real-train", type=int, default=None,
                        help=f"real_frames: tiles per epoch (v2 included), default {RUN_LEGACY['train_tiles']} "
                             f"(bpKD / p21KD: the design's {RUN_DESIGN['train_tiles']})")
    parser.add_argument("--real-val", type=int, default=1000, help="real_frames: frozen val tiles (v2 included)")
    parser.add_argument("--p18-test-mode", action="store_true",
                        help="real_frames, p18 mixes: tests / toy runs only -- waives the 100-fake minimum, refuses "
                             "an --out under p18/models; the G7 / G7b / QA gates still apply")
    parser.add_argument("--distill-teacher", type=str, default=None,
                        help="b' (bpD / bpKD): the frozen teacher checkpoint (shipped; read only)")
    parser.add_argument("--distill-sha", type=str, default=None,
                        help="b': the teacher's expected sha256, all 64 hex digits (refused on a mismatch)")
    parser.add_argument("--lam-anchor", type=float, default=None,
                        help=f"b': weight of the two-sided KL on the anchors (default {LAM_ANCHOR}; bpD: 0)")
    parser.add_argument("--lam-pos", type=float, default=None,
                        help=f"b': weight of the up-only KL on confirmed plume pixels (default {LAM_POS}; bpD: 0)")
    parser.add_argument("--lam-max", type=float, default=None,
                        help=f"p22cKD / p22eKD / p22f / p23: weight of softplus(max logit) on clean tiles (default {LAM_MAX}; "
                             f"p22f and p23 {P22F_LAM_MAX})")
    parser.add_argument("--tau-clean", type=float, default=None,
                        help=f"b': cap of the soft clean target min(p_teacher, tau) (default {TAU_CLEAN})")
    parser.add_argument("--hard-targets", action="store_true",
                        help="b': hard GT targets on clean pixels, no soft clean target (bpD requires it)")
    parser.add_argument("--bprime-test-mode", action="store_true",
                        help="b' mixes: tests / toy runs only -- waives that the teacher and the init are shipped, "
                             "refuses an --out under p20/models; the b' gates still apply")
    parser.add_argument("--override-design", action="store_true",
                        help="bpKD / p21KD: allow --lr / --epochs / --warmup / --patience / --real-train other than "
                             "the design's (recorded in the checkpoint)")
    parser.add_argument("--synth-mix", type=float, default=0.0,
                        help="composite runs: share of each epoch drawn from the v2 smoke_synth train split at --data")
    return parser


_RUN_FLAGS = {"lr": "lr", "epochs": "epochs", "warmup_epochs": "warmup", "patience": "patience",
              "train_tiles": "real_train"}


def resolve_run_args(args: argparse.Namespace) -> dict[str, float | int]:
    """The effective schedule of a CLI run: for ``--real-mix bpKD|p21KD`` the design's (``RUN_DESIGN``), a value
    given that differs needing ``--override-design`` (else ``SystemExit``); for every other run the old defaults
    (``RUN_LEGACY``).  Fills *args* in place and returns the values."""
    design = args.real_mix in DESIGN_MIXES
    given = {k: getattr(args, a) for k, a in _RUN_FLAGS.items() if getattr(args, a) is not None}
    if design:
        off = {k: v for k, v in given.items() if v != RUN_DESIGN[k]}
        if off and not args.override_design:
            raise SystemExit(f"--real-mix {args.real_mix} runs the design's schedule {RUN_DESIGN}; {off} needs "
                             "--override-design")
    elif args.override_design:
        raise SystemExit(f"--override-design is for --real-mix {' / '.join(DESIGN_MIXES)}")
    eff = {k: given.get(k, (RUN_DESIGN if design else RUN_LEGACY)[k]) for k in _RUN_FLAGS}
    for k, a in _RUN_FLAGS.items():
        setattr(args, a, eff[k])
    return eff


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _build_arg_parser().parse_args(argv)
    resolve_run_args(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    composite = None
    if args.dataset == "composite_shards":
        if not args.shards:
            raise SystemExit("--dataset composite_shards needs --shards DIR")
        composite = {"shards": args.shards, "arm": args.mask_arm, "train_per_epoch": args.shard_train_per_epoch}
    elif args.mask_arm or args.shard_train_per_epoch:
        raise SystemExit("--mask-arm / --shard-train-per-epoch are composite_shards options")
    if args.dataset == "real_frames":
        if not (args.real_index and args.real_kept and args.real_mix):
            raise SystemExit("--dataset real_frames needs --real-index, --real-kept and --real-mix")
        composite = {"index": args.real_index, "kept": args.real_kept, "mix": args.real_mix,
                     "train": args.real_train, "val": args.real_val}
    elif args.real_index or args.real_kept or args.real_mix:
        raise SystemExit("--real-index / --real-kept / --real-mix are real_frames options")
    distill = None
    if args.real_mix in ("bpD", "bpKD", "p21KD", "p21KDa", "p22aKD", "p22bKD", "p22cKD", "p22eKD", "p22fKD",
                         "p22fLKD", "p23KD"):
        if not (args.distill_teacher and args.distill_sha):
            raise SystemExit("--real-mix bpD / bpKD / p21KD / p21KDa needs --distill-teacher and --distill-sha")
        distill = {"teacher": args.distill_teacher, "teacher_sha": args.distill_sha,
                   "lam_anchor": LAM_ANCHOR if args.lam_anchor is None else args.lam_anchor,
                   "lam_pos": LAM_POS if args.lam_pos is None else args.lam_pos,
                   "tau_clean": TAU_CLEAN if args.tau_clean is None else args.tau_clean,
                   "hard_targets": bool(args.hard_targets)}
        if args.real_mix in ("p22cKD", "p22eKD"):
            distill["lam_max"] = LAM_MAX if args.lam_max is None else args.lam_max
        elif args.real_mix in ("p22fKD", "p22fLKD", "p23KD"):
            distill["lam_max"] = P22F_LAM_MAX if args.lam_max is None else args.lam_max
        elif args.lam_max is not None:
            raise SystemExit("--lam-max is for --real-mix p22cKD / p22eKD only")
    elif (args.distill_teacher or args.distill_sha or args.hard_targets or args.bprime_test_mode
          or any(v is not None for v in (args.lam_anchor, args.lam_pos, args.tau_clean, args.lam_max))):
        raise SystemExit("--distill-teacher / --distill-sha / --lam-anchor / --lam-pos / --tau-clean / --hard-targets "
                         "/ --bprime-test-mode are b' options (--real-mix bpD / bpKD / p21KD / p21KDa)")
    if args.dataset == "composite":
        from .composite_dataset import DEFAULT_CACHE_DIR  # noqa: PLC0415

        composite = {"cache": args.composite_cache or str(DEFAULT_CACHE_DIR), "train": args.composite_train,
                     "val": args.composite_val}
        if args.cver_share is not None:
            composite["cver_share"] = args.cver_share
    out = args.out or str(COMPOSITE_CANDIDATE if args.dataset in {"composite", "composite_shards", "real_frames"}
                          else DEFAULT_SEGMENTER_WEIGHTS)
    summary = train(
        dataset_root=Path(args.data),
        out_path=Path(out),
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        base=args.base,
        limit=args.limit,
        patience=args.patience,
        warmup_epochs=args.warmup,
        seed=args.seed,
        num_workers=args.workers,
        data_source=args.dataset,
        composite=composite,
        init_weights=Path(args.init) if args.init else None,
        select=args.select,
        synth_mix=args.synth_mix,
        p18_test_mode=args.p18_test_mode,
        distill=distill,
        bprime_test_mode=args.bprime_test_mode,
        override_design=args.override_design,
    )
    best = summary["best_metrics"]
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2, default=str))
    target_met = best.get("dice", 0.0) >= 0.80 and best.get("pixel_accuracy", 0.0) >= 0.80
    print(f"\nNFR >= 0.80  -> dice={best.get('dice', 0.0):.4f} "
          f"pixel_accuracy={best.get('pixel_accuracy', 0.0):.4f}  "
          f"{'PASS' if target_met else 'BELOW TARGET'}")
    if args.dataset in {"composite", "composite_shards", "real_frames"}:
        # The NFR gate belongs to the shipped synth model; a composite candidate
        # is judged by the pre-registered evaluation, so a finished run is success.
        return 0 if summary["best_epoch"] else 1
    return 0 if target_met else 2


if __name__ == "__main__":
    sys.exit(main())
