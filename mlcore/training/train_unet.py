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
                 ignore_packed: np.ndarray | None = None) -> None:
        # Deliberately not calling SmokeSegDataset.__init__: no directory.
        # ``ignore_packed`` (optional, same layout as the masks) is the ignore
        # band of a dataset that has one; it is decoded as ``__getitem__`` does.
        self.images = images
        self.masks_packed = masks_packed
        self.ignore_packed = ignore_packed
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
    return FrozenTiles(images, masks, size, ignore_packed=ignore if has_band else None)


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
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss

    def _forward_with_ignore(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weight = valid.to(logits.dtype)
        clean = torch.where(valid, target, torch.zeros_like(target))
        per_px = nn.functional.binary_cross_entropy_with_logits(logits, clean, reduction="none")
        bce = (per_px * weight).sum() / weight.sum().clamp(min=1.0)
        probs = torch.sigmoid(logits) * weight
        intersection = (probs * clean).sum()
        denominator = probs.sum() + clean.sum()
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * (1.0 - dice)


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
) -> tuple[float, dict[str, float]]:
    """Run one validation pass. Returns ``(mean_loss, metrics)``."""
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

    Returns:
        A summary dict with the best metrics, the history and timings.
    """
    if data_source not in {"synth", "composite", "composite_shards", "real_frames"}:
        raise ValueError(f"data_source must be 'synth', 'composite', 'composite_shards' or 'real_frames', "
                         f"got {data_source!r}")
    composite_like = data_source in {"composite", "composite_shards", "real_frames"}
    if select not in {"dice", "val_loss"}:
        raise ValueError(f"select must be 'dice' or 'val_loss', got {select!r}")
    if not 0.0 <= float(synth_mix) < 1.0:
        raise ValueError(f"synth_mix must be in [0, 1), got {synth_mix}")
    if not composite_like and (init_weights is not None or synth_mix):
        raise ValueError("init_weights and synth_mix are composite-run options")
    if p18_test_mode and data_source != "real_frames":
        raise ValueError("p18_test_mode is a real_frames (p18 mix) option")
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
        from .real_frames import P7_MIXES, P7_TILE, P18_MIN_FAKES, RealFrameTiles, p18_gates  # noqa: PLC0415

        opts = dict(composite or {})
        mix_name = str(opts["mix"])
        if mix_name not in P7_MIXES:
            raise ValueError(f"unknown p7 mix {mix_name!r} (one of {sorted(P7_MIXES)})")
        mix = P7_MIXES[mix_name]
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
        is_p18 = bool(shares.get("r6c") or shares.get("r6cc"))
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
        real_train = RealFrameTiles(opts["index"], "train", shares, n_train - n_synth, seed, kept=kept_doc["kept"])
        real_val = RealFrameTiles(opts["index"], "val", shares, n_val - n_val_synth, seed + 1, kept=kept_doc["kept"],
                                  resample=False)
        worker_init = _loader_worker_init if num_workers else None
        composite_train_manifest = {**real_train.manifest(), "mix": mix_name, "mix_shares": dict(mix),
                                    "kept_file": {"path": str(opts["kept"]), "sha256": _sha256(Path(opts["kept"])),
                                                  "n_kept": kept_doc.get("n_kept"), "toy": bool(kept_doc.get("toy"))},
                                    "p18": p18_record}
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
        for images, targets in train_loader:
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
        history.append(record)
        logger.info(
            "epoch %02d/%d  train %.4f  val %.4f  dice %.4f  iou %.4f  acc %.4f  P %.4f  R %.4f  (%.1fs)",
            epoch, epochs, train_loss, val_loss, metrics["dice"], metrics["iou"],
            metrics["pixel_accuracy"], metrics["precision"], metrics["recall"], record["seconds"],
        )

        if select == "val_loss":
            improved = val_loss < best_loss - 1e-6
        else:
            improved = metrics["dice"] > best_dice + 1e-4
        if improved:
            best_dice = metrics["dice"]
            best_loss = val_loss
            best_metrics = dict(metrics) if select == "dice" else {**metrics, "val_loss": round(val_loss, 6)}
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(model, out_path, base, best_metrics, manifest, epoch, history)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info("Early stop: val %s has not improved for %d epochs.",
                            "loss" if select == "val_loss" else "Dice", patience)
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
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16, help="SmokeUNet width")
    parser.add_argument("--limit", type=int, default=None, help="cap samples per split for a fast smoke run")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3, help="linear LR warmup epochs")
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
    parser.add_argument("--select", choices=("dice", "val_loss"), default="dice",
                        help="keep the epoch with the best val Dice (default) or the lowest val loss")
    parser.add_argument("--real-index", type=str, default=None, help="real_frames: the p7 tile index")
    parser.add_argument("--real-kept", type=str, default=None, help="real_frames: the QA-kept list (real_frames kept)")
    parser.add_argument("--real-mix", choices=("p7A", "p7B", "p8A", "p8B", "p18A", "p18B"), default=None,
                        help="real_frames: the prereg's mix (p8: with the index's N8 negatives; p18: with the "
                             "index's r6c fakes and r6cc backgrounds, v2 share 0)")
    parser.add_argument("--real-train", type=int, default=4000, help="real_frames: tiles per epoch (v2 included)")
    parser.add_argument("--real-val", type=int, default=1000, help="real_frames: frozen val tiles (v2 included)")
    parser.add_argument("--p18-test-mode", action="store_true",
                        help="real_frames, p18 mixes: tests / toy runs only -- waives the 100-fake minimum, refuses "
                             "an --out under p18/models; the G7 / G7b / QA gates still apply")
    parser.add_argument("--synth-mix", type=float, default=0.0,
                        help="composite runs: share of each epoch drawn from the v2 smoke_synth train split at --data")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _build_arg_parser().parse_args(argv)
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
