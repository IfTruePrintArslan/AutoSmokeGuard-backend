"""Fine-tune the shipped :class:`~mlcore.model.SmokeUNet` on real smoke.

Why fine-tune, and why like this
--------------------------------
The shipped ``smoke_unet.pt`` (sha256 ``1d2b1de1...``) is the only model in
this project that passes the placebo control: it ranks a real exhaust plume
above the road beside it because ``smoke_synth`` 2.0.0 explicitly taught it that
shadow, dust and blur are not smoke (HANDOFF section 6).  The round-2 retrains
lost that ability by training a different 24M-parameter network from scratch
and diluting the synthetic curriculum ~9x.  This script does the opposite:

* it starts **from the shipped weights**, same architecture, at a low learning
  rate for a short schedule with early stopping, optionally with the encoder
  frozen for the first epochs;
* every batch is mostly the **original smoke_synth 2.0.0 tiles** (every tile
  exactly once per epoch, so the positive/negative and negative-kind mix is
  intact) plus a fixed share (``--real-fraction``, default 0.25) of real
  smoky frames with masks, cropped the way the product crops;
* PoVSSeg is used **5-fold**: ``--fold k`` never trains on, and never selects
  with, fold *k*; real video frames are split by **source video** and only an
  allow-listed source may train at all (``finetune_data.TRAIN_ALLOWED_SOURCES``);
* the epoch kept is chosen on held-out *inner-validation* loss with two guards
  measured on the synthetic validation split -- val Dice may not fall more than
  ``--max-synth-dice-drop`` below the base model's, and the share of synthetic
  *negative* tiles that would pass the product's area gate may not rise more
  than ``--max-neg-fire-increase`` above the base model's.  Those guards exist
  so that "better on real" cannot be bought by painting shadows.

It never writes ``ml_assets/smoke_unet.pt``.  Output goes to
``<out-dir>/smoke_unet.candidate_ft_<tag>.pt`` (gitignored by
``ml_assets/smoke_unet.*.pt``) with an embedded ``dataset_manifest`` recording
the base checkpoint's sha256, the real sources and folds used, the mix ratio
and the seed.

Usage::

    # (re)build the committed split manifest -- one-off
    python -m mlcore.training.finetune_unet build-splits \\
        --pov-rows <FYP-ml-assets>/uni-out/round3/pov_rows/shipped.npz \\
        --mlop-split <MLOP lane>/split.json

    # one cross-validation run (fold 0, seed 1337)
    python -m mlcore.training.finetune_unet train --tag rf25_f0_s1337 --fold 0 --seed 1337 \\
        --synth-root <backend>/ml_assets/datasets/smoke_synth

    # contamination audit of the real training frames against the eval corpus
    python -m mlcore.training.finetune_unet audit --out ml_assets/runs/finetune/ncc_audit.json

On MPS, export both watermark ratios first (HANDOFF section 1.1); this script
refuses to start on MPS without them.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from ..config import (
    BACKEND_ROOT,
    DEFAULT_SEGMENTER_WEIGHTS,
    ML_ASSETS_DIR,
    SYNTH_DATASET_DIR,
    device_string,
    get_device,
)
from ..model import SmokeUNet
from ..pipeline import MIN_SMOKE_AREA_RATIO
from . import finetune_data as FD
from .train_unet import BCEDiceLoss, ConfusionAccumulator, SmokeSegDataset, _save_checkpoint, _warmup_cosine

logger = logging.getLogger("asg.ml")

FINETUNE_SCHEMA = "asg.finetune/1"
#: First eight hex digits of the shipped checkpoint's sha256 (HANDOFF section 9).
SHIPPED_SHA_PREFIX = "1d2b1de1"
CANDIDATE_PREFIX = "smoke_unet.candidate_ft_"
#: Modules that make up the encoder for ``--freeze-encoder-epochs``.
ENCODER_MODULES = ("enc1", "enc2", "enc3", "enc4", "bottleneck")
#: Fields of a smoke_synth manifest that legitimately differ between two
#: byte-identical generations (timestamps and wall-clock).
_VOLATILE_MANIFEST_KEYS = {"created_at", "seconds"}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class FinetuneConfig:
    """Every knob of one fine-tuning run (recorded verbatim in the checkpoint)."""

    tag: str
    fold: str = "0"
    #: ``base``: start from the base checkpoint's weights (fine-tune).
    #: ``scratch``: random initialisation; the base checkpoint is then only the
    #: reference the guards and the epoch-0 record are measured against.
    init: str = "base"
    seed: int = 1337
    base: str = str(DEFAULT_SEGMENTER_WEIGHTS)
    base_sha_prefix: str = SHIPPED_SHA_PREFIX
    out_dir: str = str(ML_ASSETS_DIR)
    report_dir: str = str(ML_ASSETS_DIR / "runs" / "finetune")
    synth_root: str = str(SYNTH_DATASET_DIR)
    splits: str = str(FD.DEFAULT_SPLITS_PATH)
    data_root: str = str(FD.DEFAULT_DATA_ROOT)
    pools: tuple[str, ...] = ("povsseg", "realvid")
    pool_weights: dict[str, float] = field(default_factory=lambda: {"povsseg": 0.5, "realvid": 0.5})
    realvid_holdout_sources: tuple[str, ...] = ()
    real_fraction: float = 0.25
    crop_mode: str = "mixed"
    enhance_real: bool = True
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 8
    warmup_epochs: int = 1
    lr_floor: float = 0.05
    patience: int = 3
    freeze_encoder_epochs: int = 0
    l2sp: float = 0.0
    grad_clip: float = 5.0
    threshold: float = 0.5
    select_real_weight: float = 0.5
    max_synth_dice_drop: float = 0.02
    max_neg_fire_increase: float = 0.02
    device: str = "auto"
    limit_synth: int | None = None
    limit_val: int | None = None
    limit_real: int | None = None
    max_batches: int | None = None
    verify_sha: bool = True
    overwrite: bool = False
    #: Also keep the best-score epoch *ignoring* the guards, as
    #: ``<tag>_unguarded``, so an arm whose every epoch fails a guard (e.g. a
    #: from-scratch run that never reaches the base model's synthetic Dice) can
    #: still be scored -- clearly labelled as not guard-eligible.
    keep_unguarded: bool = False
    #: NCC audit JSON (``audit`` subcommand output) to record in the manifest;
    #: training refuses to start if it flagged anything.
    ncc_audit: str | None = None
    #: Phase 4 (pools ``corpus`` / ``corpus_neg``): the evaluation protocol, the
    #: QA'd corpus-mask manifest, and the protocol fold this model will be scored
    #: on (-1 = train on every tuning fold; only for a ship candidate after CV).
    protocol: str = ""
    corpus_manifest: str = ""
    heldout_fold: int | None = None
    #: ``score``: keep the guard-passing epoch with the best selection score (needs
    #: real inner-validation).  ``last_eligible``: a fixed schedule; keep the last
    #: epoch that passes the synthetic guards -- nothing from the corpus selects.
    select: str = "score"
    #: Share of vehicle-box windows cut from the stack region instead of the exhaust ROI.
    stack_share: float = 0.0
    #: Keep only hard-negative windows at least this close to firing under the shipped model.
    neg_min_closeness: float = 0.0
    #: The synthetic curriculum: ``smoke_synth`` (the on-disk 2.0.0 set at
    #: ``synth_root``, verified against the base checkpoint) or ``composite``
    #: (smoke_synth v3 from :mod:`.composite_dataset`, generated on the fly from
    #: ``composite_cache``; the guards are then measured on its validation split).
    synth_source: str = "smoke_synth"
    composite_cache: str = ""
    composite_train: int = 2800
    composite_val: int = 700
    composite_cver_share: float | None = None

    def __post_init__(self) -> None:
        FD.validate_tag(self.tag)
        self.fold = FD.fold_key(self.fold)
        unknown = set(self.pools) - set(FD.POOLS)
        if unknown:
            raise ValueError(f"unknown real pools {sorted(unknown)}; known: {FD.POOLS}")
        if not 0.0 <= self.real_fraction <= 0.9:
            raise ValueError("real_fraction must be in [0, 0.9]")
        if not 0.0 <= self.select_real_weight <= 1.0:
            raise ValueError("select_real_weight must be in [0, 1]")
        default_w = {"povsseg": 0.5, "realvid": 0.5}
        missing_w = [p for p in self.pools if p not in self.pool_weights]
        if missing_w and dict(self.pool_weights) == default_w:
            # The default is "equal shares": a pool added with --pools gets the same 0.5.
            self.pool_weights = {**self.pool_weights, **{p: 0.5 for p in missing_w}}
        elif missing_w:
            raise ValueError(f"--pool-weights gives no weight for pools {missing_w}")
        if self.init not in {"base", "scratch"}:
            raise ValueError(f"init must be 'base' or 'scratch', got {self.init!r}")
        if self.init == "scratch" and (self.l2sp > 0 or self.freeze_encoder_epochs > 0):
            raise ValueError("--l2sp / --freeze-encoder-epochs anchor to the base weights; meaningless from scratch")
        if self.synth_source not in {"smoke_synth", "composite"}:
            raise ValueError(f"synth_source must be 'smoke_synth' or 'composite', got {self.synth_source!r}")
        if self.synth_source == "composite" and not self.composite_cache:
            raise ValueError("--synth-source composite needs --composite-cache")
        if self.select not in {"score", "last_eligible"}:
            raise ValueError(f"select must be 'score' or 'last_eligible', got {self.select!r}")
        if set(self.pools) & set(FD.CORPUS_POOLS):
            if self.heldout_fold is None or not -1 <= int(self.heldout_fold) < FD.K_FOLDS:
                raise ValueError("corpus pools need --heldout-fold 0..K-1 (or -1 for every tuning fold)")
            if not self.protocol or not self.corpus_manifest:
                raise ValueError("corpus pools need --protocol and --corpus-manifest")
        elif self.heldout_fold is not None:
            raise ValueError("--heldout-fold only applies to the corpus pools")


# --------------------------------------------------------------------------- #
# Safety rails
# --------------------------------------------------------------------------- #

def resolve_candidate_path(out_dir: Path | str, tag: str) -> Path:
    """``<out_dir>/smoke_unet.candidate_ft_<tag>.pt`` -- and never the live model.

    Raises:
        ValueError: The tag is malformed or the path would be the shipped file.
    """
    FD.validate_tag(tag)
    path = Path(out_dir) / f"{CANDIDATE_PREFIX}{tag}.pt"
    resolved = path.resolve()
    if resolved.name == DEFAULT_SEGMENTER_WEIGHTS.name or resolved == DEFAULT_SEGMENTER_WEIGHTS.resolve():
        raise ValueError(f"refusing to write the live segmenter weights: {resolved}")
    if not resolved.name.startswith(CANDIDATE_PREFIX) or resolved.suffix != ".pt":
        raise ValueError(f"candidate path {resolved} does not match {CANDIDATE_PREFIX}<tag>.pt")
    return path


def check_mps_env(device: torch.device) -> None:
    """Refuse MPS without both watermark ratios set sanely (HANDOFF section 1.1)."""
    if device.type != "mps":
        return
    hi = os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO")
    lo = os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO")
    try:
        ok = hi is not None and lo is not None and 0.0 < float(lo) <= float(hi) <= 0.9
    except ValueError:
        ok = False
    if not ok:
        raise SystemExit(
            "MPS selected but the watermark ratios are not set safely (HANDOFF 1.1). Export\n"
            "  PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.75\n"
            "or pass --device cpu."
        )


def load_base_checkpoint(path: Path | str, sha_prefix: str = SHIPPED_SHA_PREFIX) -> tuple[dict, dict, str]:
    """Load a SmokeUNet checkpoint the way the product does (``weights_only=True``).

    Returns:
        ``(state_dict, metadata, sha256)``.

    Raises:
        ValueError: Wrong architecture or a sha256 that does not start with
            ``sha_prefix`` (pass ``""`` to accept any base deliberately).
    """
    path = Path(path)
    sha = FD.sha256_file(path)
    if sha_prefix and not sha.startswith(sha_prefix):
        raise ValueError(f"base checkpoint {path} sha256 {sha[:12]}... does not start with {sha_prefix!r}")
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or "state_dict" not in blob:
        raise ValueError(f"{path} is not a SmokeUNet training checkpoint")
    arch = str(blob.get("arch") or "SmokeUNet")
    if arch != "SmokeUNet":
        raise ValueError(f"base must be a SmokeUNet checkpoint, got arch={arch!r}")
    meta = {k: v for k, v in blob.items() if k != "state_dict"}
    return blob["state_dict"], meta, sha


def build_model_from_base(state: dict, meta: dict) -> SmokeUNet:
    """A SmokeUNet carrying exactly the base weights (strict load)."""
    model = SmokeUNet(in_ch=3, base=int(meta.get("base", 16)))
    model.load_state_dict(state, strict=True)
    return model


def set_encoder_frozen(model: SmokeUNet, frozen: bool) -> None:
    """Freeze/unfreeze the encoder; frozen BatchNorm also stops updating its statistics."""
    for name in ENCODER_MODULES:
        module = getattr(model, name)
        for p in module.parameters():
            p.requires_grad_(not frozen)
        if frozen:
            module.eval()


def verify_synth(root: Path, base_manifest: dict, spot: Sequence[int] = (0, 1, 1999)) -> dict[str, Any]:
    """Check the on-disk smoke_synth is the base model's training set.

    Two checks: the on-disk ``manifest.json`` equals the checkpoint's embedded
    ``dataset_manifest`` except for timestamps, and a few tiles regenerated in
    memory from the deterministic generator are byte-identical to the files.
    """
    from . import synth_dataset as S  # noqa: PLC0415
    import zlib  # noqa: PLC0415

    import cv2  # noqa: PLC0415

    root = Path(root)
    disk = json.loads((root / "manifest.json").read_text())

    def strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: strip(v) for k, v in obj.items() if k not in _VOLATILE_MANIFEST_KEYS}
        return obj

    if strip(disk) != strip(base_manifest):
        raise ValueError(
            f"{root}/manifest.json differs from the base checkpoint's dataset_manifest; regenerate with "
            "`python -m mlcore.training.synth_dataset --train 2800 --val 700 --seed 1337 --out <dir>`"
        )
    seed = int(disk["seed"])
    # Regenerate from the same COCO128 copy the set was built from; anything
    # else falls back to procedural backgrounds and cannot match.
    images_dir = Path(str(disk.get("background_source") or ""))
    if disk.get("generator_version") != S.GENERATOR_VERSION or not images_dir.is_dir():
        reason = (f"generator {disk.get('generator_version')!r} != {S.GENERATOR_VERSION!r}"
                  if disk.get("generator_version") != S.GENERATOR_VERSION
                  else f"background source {images_dir} not present")
        logger.warning("smoke_synth spot regeneration skipped: %s (manifest check passed)", reason)
        return {"manifest_match": True, "spot_regenerated_identical": [], "spot_skipped": reason}
    bank = S.BackgroundBank(images_dir=images_dir, labels_dir=images_dir.parent.parent / "labels" / images_dir.name,
                            split="train", seed=seed)
    split_id = int(zlib.crc32(b"train"))
    for i in spot:
        rng = np.random.default_rng([seed, split_id, int(i)])
        image, mask, _ = S.generate_sample(rng, bank, size=int(disk.get("tile_size", S.TILE)))
        on_disk = cv2.imread(str(root / "train" / "images" / f"{int(i):06d}.png"), cv2.IMREAD_COLOR)
        m_disk = cv2.imread(str(root / "train" / "masks" / f"{int(i):06d}.png"), cv2.IMREAD_GRAYSCALE)
        if not (np.array_equal(image, on_disk) and np.array_equal(mask, m_disk)):
            raise ValueError(f"smoke_synth train tile {i:06d} is not byte-identical to its regeneration")
    return {"manifest_match": True, "spot_regenerated_identical": [int(i) for i in spot]}


def _git_state() -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "-C", str(BACKEND_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(BACKEND_ROOT), "status", "--porcelain", "--", "mlcore"],
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return {"commit": head or None, "mlcore_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "mlcore_dirty": None}


def _plain(obj: Any) -> Any:
    """Round-trip through JSON so the checkpoint loads under ``weights_only=True``."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def val_pass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Loss, micro metrics and -- for empty-mask tiles -- the product-area fire rate."""
    model.eval()
    acc = ConfusionAccumulator()
    total, batches, idx = 0.0, 0, 0
    neg_fired: dict[str, list[int]] = {}
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        total += float(criterion(logits, targets))
        batches += 1
        probs = torch.sigmoid(logits).float().cpu()
        tcpu = targets.float().cpu()
        acc.update(probs, tcpu, threshold)
        area = (probs >= threshold).float().mean(dim=(1, 2, 3))
        empty = tcpu.sum(dim=(1, 2, 3)) == 0
        for j in range(images.shape[0]):
            if bool(empty[j]):
                kind = kinds[idx + j] if kinds is not None and idx + j < len(kinds) else "negative"
                neg_fired.setdefault(kind, []).append(int(float(area[j]) >= MIN_SMOKE_AREA_RATIO))
        idx += images.shape[0]
    out: dict[str, Any] = {"loss": round(total / max(batches, 1), 6), **acc.metrics()}
    flat = [v for vs in neg_fired.values() for v in vs]
    out["neg_tiles"] = len(flat)
    out["neg_fire_rate"] = round(float(np.mean(flat)), 6) if flat else 0.0
    out["neg_fire_by_kind"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(neg_fired.items())}
    return out


def _val_kinds(ds: SmokeSegDataset) -> list[str] | None:
    index = Path(ds.root) / ds.split / "index.json"
    if not index.is_file():
        return None
    by_name = {r["file"]: (r.get("negative_kind") or r.get("label", "?")) for r in json.loads(index.read_text())}
    return [by_name.get(n, "?") for n in ds.names]


def selection_score(record: dict[str, Any], real_weight: float) -> float:
    """Lower is better: the mix-weighted held-out loss the run selects on.

    The real term is the **unweighted mean of the per-pool inner-validation
    losses**, so a pool with many large plumes (roboflow) cannot swamp one with
    few small ones (PoVSSeg).  With a single validation pool this is exactly
    that pool's loss.
    """
    by_pool = record.get("real_val_by_pool") or {}
    if by_pool:
        real_loss = float(np.mean([v["loss"] for v in by_pool.values()]))
    elif record.get("real_val") is not None:
        real_loss = float(record["real_val"]["loss"])
    else:
        real_loss = None
    if real_loss is None or real_weight <= 0:
        return float(record["synth_val"]["loss"])
    return float(real_weight * real_loss + (1.0 - real_weight) * record["synth_val"]["loss"])


def passes_guards(record: dict[str, Any], base: dict[str, Any], cfg: FinetuneConfig) -> tuple[bool, list[str]]:
    """The two synthetic-curriculum guards; returns ``(ok, reasons)``."""
    why = []
    if record["synth_val"]["dice"] < base["synth_val"]["dice"] - cfg.max_synth_dice_drop:
        why.append(f"synth dice {record['synth_val']['dice']:.4f} < base {base['synth_val']['dice']:.4f} "
                   f"- {cfg.max_synth_dice_drop}")
    if record["synth_val"]["neg_fire_rate"] > base["synth_val"]["neg_fire_rate"] + cfg.max_neg_fire_increase:
        why.append(f"neg fire {record['synth_val']['neg_fire_rate']:.4f} > base "
                   f"{base['synth_val']['neg_fire_rate']:.4f} + {cfg.max_neg_fire_increase}")
    return (not why), why


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def finetune(cfg: FinetuneConfig) -> dict[str, Any]:
    """Run one fine-tuning job.  Returns the run summary (also written to ``report_dir``).

    ``summary["candidate"]`` is the written checkpoint path, or ``None`` when no
    epoch both beat the base model's selection score and passed the guards.
    """
    started = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))

    out_path = resolve_candidate_path(cfg.out_dir, cfg.tag)
    if out_path.exists() and not cfg.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")
    unguarded_path = resolve_candidate_path(cfg.out_dir, f"{cfg.tag}_unguarded") if cfg.keep_unguarded else None
    if cfg.overwrite:
        # A run that ends with no eligible epoch must not leave the previous
        # run's checkpoint looking like this run's result.
        for stale in (out_path, resolve_candidate_path(cfg.out_dir, f"{cfg.tag}_unguarded")):
            if stale.exists():
                logger.warning("--overwrite: removing stale %s", stale.name)
                stale.unlink()

    device = get_device(None if cfg.device == "auto" else cfg.device)
    check_mps_env(device)
    logger.info("Fine-tuning on %s", device_string(device))

    audit_record = _audit_record(cfg.ncc_audit)
    state, base_meta, base_sha = load_base_checkpoint(cfg.base, cfg.base_sha_prefix)
    base_manifest = dict(base_meta.get("dataset_manifest") or {})

    # ---- synthetic -------------------------------------------------------- #
    synth_root = Path(cfg.synth_root)
    synth_check: dict[str, Any] = {"skipped": "base checkpoint has no dataset_manifest"}
    if cfg.synth_source == "composite":
        from .composite_dataset import CompositeDataset  # noqa: PLC0415

        opts = {} if cfg.composite_cver_share is None else {"cver_share": cfg.composite_cver_share}
        synth_train = CompositeDataset(cfg.composite_cache, "train", length=cfg.limit_synth or cfg.composite_train,
                                       seed=cfg.seed, resample_each_epoch=True, **opts)
        synth_val = CompositeDataset(cfg.composite_cache, "val", length=cfg.limit_val or cfg.composite_val,
                                     seed=cfg.seed + 1, **opts)
        synth_check = {"skipped": "synth_source=composite: generated on the fly, not the base model's set",
                       "composite": {"train": synth_train.manifest(), "val": synth_val.manifest()}}
        val_kinds = synth_val.kinds()
    else:
        if base_manifest:
            synth_check = verify_synth(synth_root, base_manifest)
        synth_train = SmokeSegDataset(synth_root, "train", augment=True, limit=cfg.limit_synth, seed=cfg.seed)
        synth_val = SmokeSegDataset(synth_root, "val", augment=False, limit=cfg.limit_val, seed=cfg.seed + 1)
        val_kinds = _val_kinds(synth_val)

    # ---- real ------------------------------------------------------------- #
    splits = FD.load_splits(Path(cfg.splits))
    data_root = Path(cfg.data_root)
    pools = tuple(p for p in FD.POOLS if p in cfg.pools)
    train_by_pool: dict[str, list[Any]] = {}
    corpus: dict[str, list[Any]] = {}
    corpus_meta: dict[str, Any] = {}
    if set(pools) & set(FD.CORPUS_POOLS):
        from . import corpus_masks as CM  # noqa: PLC0415
        from . import protocol as PR  # noqa: PLC0415

        proto = PR.load_protocol(Path(cfg.protocol))
        man = CM.load_manifest(Path(cfg.corpus_manifest))
        held = None if int(cfg.heldout_fold) < 0 else int(cfg.heldout_fold)
        corpus = FD.select_corpus_records(proto, man, splits, data_root, held, cfg.neg_min_closeness)
        corpus_meta = {
            "protocol": {"path": Path(cfg.protocol).name, "sha256": FD.sha256_file(Path(cfg.protocol))},
            "corpus_manifest": {"path": Path(cfg.corpus_manifest).name,
                                "sha256": FD.sha256_file(Path(cfg.corpus_manifest))},
            "heldout_fold": held, "neg_min_closeness": cfg.neg_min_closeness,
            "scenes": {p: sorted({(r.source) for r in corpus[p]}) for p in FD.CORPUS_POOLS},
        }
    for pool in pools:
        if pool in FD.CORPUS_POOLS:
            recs = list(corpus[pool])
            if cfg.limit_real is not None:
                recs = recs[: max(1, int(cfg.limit_real))]
            train_by_pool[pool] = recs if cfg.real_fraction > 0 else []
            continue
        recs = FD.select_records(splits, data_root, (pool,), cfg.fold, "train", cfg.realvid_holdout_sources)
        if cfg.limit_real is not None:
            recs = recs[: max(1, int(cfg.limit_real))]
        # The real_fraction=0 control trains on nothing real; record exactly that.
        train_by_pool[pool] = recs if cfg.real_fraction > 0 else []
    inner = FD.select_records(splits, data_root, tuple(p for p in pools if p not in FD.CORPUS_POOLS), cfg.fold,
                              "innerval")
    if cfg.limit_real is not None:
        inner = inner[: max(1, int(cfg.limit_real))]
    test_ids = set(FD.povsseg_ids(splits, cfg.fold, "test"))
    trained_keys = {r.key for rs in train_by_pool.values() for r in rs}
    leaked = {k for k in trained_keys | {r.key for r in inner} if k.split(":", 1)[1] in test_ids and
              k.startswith("povsseg:")}
    if leaked:
        raise FD.ContaminationError(f"test-fold images reached training/selection: {sorted(leaked)[:5]}")
    all_real = [r for p, rs in train_by_pool.items() if p != "corpus_neg" for r in rs]
    all_neg = list(train_by_pool.get("corpus_neg", []))
    if cfg.real_fraction > 0 and not (all_real or all_neg):
        raise ValueError(f"--real-fraction {cfg.real_fraction} but no real training records in pools {pools}")
    if cfg.verify_sha:
        FD.verify_records(all_real + inner)
        FD.verify_neg_records(all_neg)

    # Real tiles are cut at the checkpoint's own input size -- what the product
    # resizes every ROI to before segmenting it.
    tile = int(base_meta.get("input_size") or 256)
    real_train = FD.RealCropDataset(
        all_real, augment=True, seed=cfg.seed + 2, crop_mode=cfg.crop_mode, enhance_frames=cfg.enhance_real,
        size=tile, stack_share=cfg.stack_share,
    ) if all_real else None
    neg_train = FD.NegWindowDataset(all_neg, augment=True, seed=cfg.seed + 4, enhance_frames=cfg.enhance_real,
                                    size=tile) if all_neg else None
    val_by_pool = {
        p: FD.RealCropDataset([r for r in inner if r.pool == p], augment=False, seed=cfg.seed + 3,
                              crop_mode=cfg.crop_mode, enhance_frames=cfg.enhance_real, deterministic=True,
                              size=tile)
        for p in pools if any(r.pool == p for r in inner)
    }
    pool_sizes = [len(train_by_pool.get(p, [])) for p in pools]
    logger.info(
        "Data: synth %d train / %d val; real train %s; inner-val %s; real RAM %.0f MB",
        len(synth_train), len(synth_val), dict(zip(pools, pool_sizes)), {p: len(v) for p, v in val_by_pool.items()},
        ((real_train.bytes_held if real_train else 0) + (neg_train.bytes_held if neg_train else 0)
         + sum(v.bytes_held for v in val_by_pool.values())) / 1e6,
    )

    # ConcatDataset order must follow the pool order of ``pool_sizes``: every
    # RealRecord pool (in FD.POOLS order) inside real_train, then corpus_neg.
    has_real = real_train is not None or neg_train is not None
    datasets: list[Any] = [synth_train] + [d for d in (real_train, neg_train) if d is not None]
    sampler = FD.MixedBatchSampler(
        n_synth=len(synth_train),
        pool_sizes=pool_sizes if has_real else [],
        batch_size=cfg.batch_size,
        real_fraction=cfg.real_fraction if has_real else 0.0,
        seed=cfg.seed,
        pool_weights=[cfg.pool_weights[p] for p in pools] if has_real else None,
    )
    train_loader = DataLoader(ConcatDataset(datasets), batch_sampler=sampler, num_workers=0)
    synth_val_loader = DataLoader(synth_val, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    val_loaders = {p: DataLoader(v, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
                   for p, v in val_by_pool.items()}

    # ---- model ------------------------------------------------------------ #
    model = build_model_from_base(state, base_meta).to(device)
    criterion = BCEDiceLoss()

    def evaluate(epoch: int) -> dict[str, Any]:
        rec: dict[str, Any] = {"epoch": epoch}
        rec["synth_val"] = val_pass(model, synth_val_loader, criterion, device, cfg.threshold, val_kinds)
        rec["real_val_by_pool"] = {p: val_pass(model, dl, criterion, device, cfg.threshold)
                                   for p, dl in val_loaders.items()}
        # PoVSSeg first: the field older reports read is the small-plume pool.
        first = next((p for p in ("povsseg", "roboflow", "realvid") if p in rec["real_val_by_pool"]), None)
        rec["real_val"] = rec["real_val_by_pool"][first] if first else None
        rec["score"] = round(selection_score(rec, cfg.select_real_weight), 6)
        return rec

    # Epoch 0 is always the base checkpoint: the reference every guard is
    # measured against, whether or not training starts from its weights.
    base_eval = evaluate(0)
    base_eval["eligible"] = False
    base_eval["reference"] = True
    if cfg.init == "scratch":
        torch.manual_seed(cfg.seed)
        model = SmokeUNet(in_ch=3, base=int(base_meta.get("base", 16))).to(device)
        logger.info("Initialised a fresh SmokeUNet (seed %d); the base checkpoint is the guard reference only.",
                    cfg.seed)
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()} if cfg.l2sp > 0 else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _warmup_cosine(cfg.epochs, cfg.warmup_epochs, cfg.lr_floor))
    logger.info("base   synth dice %.4f negfire %.4f | real %s | score %.4f",
                base_eval["synth_val"]["dice"], base_eval["synth_val"]["neg_fire_rate"],
                f"{base_eval['real_val']['dice']:.4f}" if base_eval["real_val"] else "-", base_eval["score"])
    history: list[dict[str, Any]] = [base_eval]
    # A fine-tune must beat the model it started from; a from-scratch run only
    # has to be the best of its own guard-passing epochs (its epoch-0 record is
    # someone else's model).
    best_score = base_eval["score"] if cfg.init == "base" else float("inf")
    best_epoch, since_best = 0, 0
    best_any_score, best_any_epoch = float("inf"), 0
    real_per_batch = sampler.real_counts()

    for epoch in range(1, cfg.epochs + 1):
        sampler.set_epoch(epoch)
        if hasattr(synth_train, "set_epoch"):
            synth_train.set_epoch(epoch)
        model.train()
        frozen = epoch <= cfg.freeze_encoder_epochs
        set_encoder_frozen(model, frozen)
        t0 = time.time()
        running, batches, real_seen = 0.0, 0, 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            if anchor:
                loss = loss + 0.5 * cfg.l2sp * sum(
                    ((p - anchor[n]) ** 2).sum() for n, p in model.named_parameters() if p.requires_grad)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if cfg.max_batches is not None and batches >= cfg.max_batches:
                break
        set_encoder_frozen(model, False)
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        rec = evaluate(epoch)
        rec.update({"train_loss": round(running / max(batches, 1), 6), "batches": batches,
                    "lr": round(lr_now, 9), "encoder_frozen": frozen, "seconds": round(time.time() - t0, 2)})
        ok, why = passes_guards(rec, base_eval, cfg)
        rec["eligible"], rec["guard_failures"] = ok, why
        if cfg.select == "last_eligible":
            improved = ok
        else:
            improved = ok and rec["score"] < best_score - 1e-5
        if improved:
            best_score, best_epoch, since_best = rec["score"], epoch, 0
        elif cfg.init == "base" or best_epoch > 0:
            # From scratch, patience starts at the first guard-passing epoch:
            # a randomly initialised net cannot meet the base model's synthetic
            # Dice for many epochs, and that is not a reason to stop.
            since_best += 1
        history.append(rec)
        logger.info(
            "epoch %d/%d  train %.4f | synth dice %.4f negfire %.4f | real %s | score %.4f %s%s (%.0fs)",
            epoch, cfg.epochs, rec["train_loss"], rec["synth_val"]["dice"], rec["synth_val"]["neg_fire_rate"],
            f"{rec['real_val']['dice']:.4f}" if rec["real_val"] else "-", rec["score"],
            "*" if improved else "", "" if ok else f" GUARD {why}", rec["seconds"],
        )
        if unguarded_path is not None and rec["score"] < best_any_score - 1e-5:
            best_any_score, best_any_epoch = rec["score"], epoch
            um = _plain({**base_manifest, "finetune": {
                **_finetune_manifest(cfg, base_meta, base_sha, synth_check, synth_train, synth_val, train_by_pool,
                                     inner, splits, real_per_batch, base_eval, epoch, history,
                                     corpus_meta),
                "guard_eligible": bool(ok), "guard_failures": why,
                "note": "best selection score IGNORING the guards; not a guard-eligible candidate"}})
            _save_checkpoint(model, unguarded_path, int(base_meta.get("base", 16)),
                             _plain({**rec["synth_val"], "real_val": rec["real_val"],
                                     "real_val_by_pool": rec["real_val_by_pool"]}), um, epoch, _plain(history))
        if improved:
            manifest = _plain({
                **base_manifest,
                "finetune": _finetune_manifest(cfg, base_meta, base_sha, synth_check, synth_train, synth_val,
                                               train_by_pool, inner, splits, real_per_batch, base_eval,
                                               epoch, history, corpus_meta),
            })
            _save_checkpoint(model, out_path, int(base_meta.get("base", 16)),
                             _plain({**rec["synth_val"], "real_val": rec["real_val"],
                                     "real_val_by_pool": rec["real_val_by_pool"]}),
                             manifest, epoch, _plain(history))
        if cfg.select == "score" and since_best >= cfg.patience:
            logger.info("Early stop: no eligible improvement for %d epochs.", cfg.patience)
            break

    summary = {
        "tag": cfg.tag,
        "candidate": str(out_path) if best_epoch > 0 else None,
        "best_epoch": best_epoch,
        "best_score": best_score if math.isfinite(best_score) else None,
        "unguarded_candidate": str(unguarded_path) if unguarded_path is not None and best_any_epoch else None,
        "unguarded_best_epoch": best_any_epoch,
        "base_sha256": base_sha,
        "synth_check": synth_check,
        "real_train_counts": {p: len(rs) for p, rs in train_by_pool.items()},
        "innerval_count": len(inner),
        "device": device_string(device),
        "elapsed_seconds": round(time.time() - started, 1),
        "config": _plain(asdict(cfg)),
        "history": _plain(history),
    }
    report_dir = Path(cfg.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{cfg.tag}.json").write_text(json.dumps(summary, indent=1))
    if best_epoch == 0:
        logger.warning("No epoch beat the base model under the guards; no candidate written.")
    return summary


def _audit_record(path: str | None) -> dict[str, Any]:
    """sha256 and verdict of the NCC audit this run relies on; refuses a flagged audit."""
    if not path:
        return {"provided": False}
    p = Path(path)
    data = json.loads(p.read_text())
    if data.get("flagged"):
        raise FD.ContaminationError(f"NCC audit {p} flagged {data['flagged'][:5]}; refusing to train")
    return {"provided": True, "path": p.name, "sha256": FD.sha256_file(p), "flagged": len(data.get("flagged", [])),
            "n_train_images": data.get("n_train_images"), "n_eval_media": data.get("n_eval_media")}


def _pool_shares(cfg: FinetuneConfig, train_by_pool: dict[str, list]) -> dict[str, float]:
    """Realised share of real draws per pool (weights renormalised over non-empty pools)."""
    w = {p: float(cfg.pool_weights[p]) for p, rs in train_by_pool.items() if rs}
    tot = sum(w.values())
    return {p: round(v / tot, 4) for p, v in w.items()} if tot > 0 else {}


def _finetune_manifest(cfg, base_meta, base_sha, synth_check, synth_train, synth_val, train_by_pool, inner,
                       splits, real_per_batch, base_eval, epoch, history, corpus_meta=None) -> dict[str, Any]:
    splits_path = Path(cfg.splits)
    realvid_train = train_by_pool.get("realvid", [])
    return {
        "schema": FINETUNE_SCHEMA,
        "seed": cfg.seed,
        "init": cfg.init,
        "base_checkpoint": {
            "path": str(cfg.base), "sha256": base_sha, "arch": base_meta.get("arch", "SmokeUNet"),
            "params": base_meta.get("params"), "trained_at": base_meta.get("trained_at"),
            "epoch": base_meta.get("epoch"),
        },
        "synthetic": {
            "source": cfg.synth_source,
            "root": str(cfg.composite_cache if cfg.synth_source == "composite" else cfg.synth_root),
            "train_samples": len(synth_train), "val_samples": len(synth_val),
            "check": synth_check,
        },
        "real": {
            "pools": list(train_by_pool), "pool_weights": dict(cfg.pool_weights),
            "fold": cfg.fold,
            "train_counts": {p: len(rs) for p, rs in train_by_pool.items()},
            "train_groups": {p: len({r.source for r in rs}) for p, rs in train_by_pool.items()},
            "innerval_counts": {p: sum(1 for r in inner if r.pool == p) for p in FD.POOLS
                                if any(r.pool == p for r in inner)},
            "roboflow_val_groups": sorted({r.source for r in inner if r.pool == "roboflow"}),
            "povsseg_test_ids": FD.povsseg_ids(splits, cfg.fold, "test") if "povsseg" in cfg.pools else [],
            "povsseg_innerval_ids": sorted((r.key.split(":", 1)[1] for r in inner if r.pool == "povsseg"), key=int),
            "povsseg_train_ids": sorted((r.key.split(":", 1)[1] for r in train_by_pool.get("povsseg", [])), key=int),
            "realvid_train_sources": sorted({r.source for r in realvid_train}),
            "realvid_train_clips": sorted({r.clip for r in realvid_train}),
            "realvid_holdout_sources": list(cfg.realvid_holdout_sources),
            "forbidden_sources": sorted(FD.forbidden_sources(splits)),
            "crop_mode": cfg.crop_mode, "enhance_real": cfg.enhance_real, "stack_share": cfg.stack_share,
            "corpus": corpus_meta or None,
        },
        "mix": {
            "real_fraction": cfg.real_fraction, "batch_size": cfg.batch_size,
            "pool_shares_of_real": _pool_shares(cfg, train_by_pool),
            "real_per_batch_min": min(real_per_batch) if real_per_batch else 0,
            "real_per_batch_max": max(real_per_batch) if real_per_batch else 0,
            "batches_per_epoch": len(real_per_batch),
            "achieved_real_fraction": round(sum(real_per_batch) / max(1, sum(real_per_batch) + len(synth_train)), 4),
        },
        "splits_manifest": {"path": splits_path.name, "sha256": FD.sha256_file(splits_path)},
        "ncc_audit": _audit_record(cfg.ncc_audit),
        "optim": {
            "lr": cfg.lr, "weight_decay": cfg.weight_decay, "epochs_max": cfg.epochs,
            "warmup_epochs": cfg.warmup_epochs, "lr_floor": cfg.lr_floor, "patience": cfg.patience,
            "freeze_encoder_epochs": cfg.freeze_encoder_epochs, "l2sp": cfg.l2sp, "grad_clip": cfg.grad_clip,
        },
        "selection": {
            "rule": ("last guard-passing epoch of a fixed schedule" if cfg.select == "last_eligible" else
                     "min(select_real_weight*innerval_loss + (1-w)*synth_val_loss) over guard-passing epochs"),
            "select_real_weight": cfg.select_real_weight,
            "max_synth_dice_drop": cfg.max_synth_dice_drop,
            "max_neg_fire_increase": cfg.max_neg_fire_increase,
            "neg_fire_area_gate": MIN_SMOKE_AREA_RATIO,
            "base_eval": base_eval, "selected_epoch": epoch,
        },
        "code": _git_state(),
        "limits": {"synth": cfg.limit_synth, "val": cfg.limit_val, "real": cfg.limit_real,
                   "max_batches": cfg.max_batches},
    }


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #

class AuditMediaMissing(FileNotFoundError):
    """Some media the audit must cover are not on disk; an audit over a subset proves nothing."""


def run_audit(splits_path: Path, data_root: Path, out: Path, frames_per_clip: int = 16,
              backend_root: Path = BACKEND_ROOT) -> dict[str, Any]:
    """NCC of every real frame that can ever be trained on against every eval clip and fixture.

    The evaluation media come from the committed manifest (relative paths under
    ``data_root``), not from any absolute path recorded elsewhere, and a single
    missing file -- training or evaluation side -- raises
    :class:`AuditMediaMissing` instead of being skipped.
    """
    splits = FD.load_splits(splits_path)
    data_root = Path(data_root)
    train_images: dict[str, Path] = {}
    pov = data_root / splits["data_roots"]["povsseg"]
    for r in splits["povsseg"]["images"]:
        train_images[f"povsseg:{r['id']}"] = pov / r["image"]
    rv = data_root / splits["data_roots"]["realvid"]
    for r in splits["realvid"]["frames"]:
        if r["trainable"]:
            train_images[f"realvid:{r['name']}"] = rv / r["image"]
    if "roboflow" in splits:
        rb = data_root / splits["data_roots"]["roboflow"]
        for r in splits["roboflow"]["frames"]:
            train_images[f"roboflow:{r['name']}"] = rb / "images" / r["name"]
    eval_media, missing = FD.audit_media(splits, data_root, backend_root)
    missing += sorted(k for k, v in train_images.items() if not v.is_file())
    if missing:
        raise AuditMediaMissing(f"{len(missing)} audit media missing under {data_root}, e.g. {missing[:3]}")
    result = FD.ncc_audit(train_images, eval_media, frames_per_clip=frames_per_clip)
    result["mlop_holdout_flagged"] = sorted(
        c["clip"] for c in splits["eval_exclusion"]["mlop_holdout_clips"] if c["clip"] in set(result["flagged"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1))
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _pool_weights(text: str) -> dict[str, float]:
    out = {}
    for part in filter(None, (s.strip() for s in text.split(","))):
        name, _, value = part.partition("=")
        out[name.strip()] = float(value)
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m mlcore.training.finetune_unet",
                                     description="Fine-tune the shipped SmokeUNet on real smoke.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="run one fine-tuning job")
    d = FinetuneConfig(tag="x")
    t.add_argument("--tag", required=True, help="run tag -> smoke_unet.candidate_ft_<tag>.pt")
    t.add_argument("--fold", default=d.fold, help="PoVSSeg test fold 0-4, or 'all' (ship candidate)")
    t.add_argument("--init", choices=("base", "scratch"), default=d.init,
                   help="start from the base weights (fine-tune) or from random init (base = guard reference)")
    t.add_argument("--seed", type=int, default=d.seed)
    t.add_argument("--base", default=d.base)
    t.add_argument("--base-sha-prefix", default=d.base_sha_prefix, help="'' accepts any base")
    t.add_argument("--out-dir", default=d.out_dir)
    t.add_argument("--report-dir", default=d.report_dir)
    t.add_argument("--synth-root", default=d.synth_root)
    t.add_argument("--splits", default=d.splits)
    t.add_argument("--data-root", default=d.data_root)
    t.add_argument("--pools", default=",".join(d.pools), help="comma list of povsseg,realvid,roboflow")
    t.add_argument("--pool-weights", default=None,
                   help="per-pool share of the real draws, e.g. povsseg=0.4,realvid=0.3,roboflow=0.3 "
                        "(renormalised over the pools in use; recorded in the candidate manifest)")
    t.add_argument("--realvid-holdout-sources", default="", help="comma list of sources held out whole")
    t.add_argument("--real-fraction", type=float, default=d.real_fraction)
    t.add_argument("--crop-mode", choices=("roi", "mask", "mixed"), default=d.crop_mode)
    t.add_argument("--no-enhance-real", action="store_true")
    t.add_argument("--batch", type=int, default=d.batch_size)
    t.add_argument("--lr", type=float, default=d.lr)
    t.add_argument("--weight-decay", type=float, default=d.weight_decay)
    t.add_argument("--epochs", type=int, default=d.epochs)
    t.add_argument("--warmup", type=int, default=d.warmup_epochs)
    t.add_argument("--lr-floor", type=float, default=d.lr_floor)
    t.add_argument("--patience", type=int, default=d.patience)
    t.add_argument("--freeze-encoder-epochs", type=int, default=d.freeze_encoder_epochs)
    t.add_argument("--l2sp", type=float, default=d.l2sp, help="L2-SP pull towards the base weights")
    t.add_argument("--select-real-weight", type=float, default=d.select_real_weight)
    t.add_argument("--max-synth-dice-drop", type=float, default=d.max_synth_dice_drop)
    t.add_argument("--max-neg-fire-increase", type=float, default=d.max_neg_fire_increase)
    t.add_argument("--device", default=d.device)
    t.add_argument("--limit-synth", type=int, default=None)
    t.add_argument("--limit-val", type=int, default=None)
    t.add_argument("--limit-real", type=int, default=None)
    t.add_argument("--max-batches", type=int, default=None)
    t.add_argument("--no-verify-sha", action="store_true")
    t.add_argument("--overwrite", action="store_true")
    t.add_argument("--ncc-audit", default=None, help="audit JSON to record (sha256) in the manifest; must be clean")
    t.add_argument("--protocol", default="", help="protocol_splits.json (corpus pools)")
    t.add_argument("--corpus-manifest", default="", help="corpus_masks.json (corpus pools)")
    t.add_argument("--heldout-fold", type=int, default=None, help="protocol fold scored by this model; -1 = none")
    t.add_argument("--select", choices=("score", "last_eligible"), default="score")
    t.add_argument("--stack-share", type=float, default=0.0)
    t.add_argument("--neg-min-closeness", type=float, default=0.0)
    t.add_argument("--keep-unguarded", action="store_true",
                   help="also save the best-score epoch ignoring the guards as <tag>_unguarded")
    t.add_argument("--synth-source", choices=("smoke_synth", "composite"), default=d.synth_source,
                   help="synthetic curriculum: the on-disk smoke_synth 2.0.0 set (default) or smoke_synth v3 "
                        "composites generated on the fly from --composite-cache")
    t.add_argument("--composite-cache", default=d.composite_cache)
    t.add_argument("--composite-train", type=int, default=d.composite_train)
    t.add_argument("--composite-val", type=int, default=d.composite_val)
    t.add_argument("--composite-cver-share", type=float, default=None)

    b = sub.add_parser("build-splits", help="(re)build the committed split manifest")
    b.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    b.add_argument("--pov-rows", required=True, help="uni-out/round3/pov_rows/shipped.npz")
    b.add_argument("--mlop-split", required=True, help="the MLOP lane's split.json")
    b.add_argument("--out", default=str(FD.DEFAULT_SPLITS_PATH))
    b.add_argument("--with-boxes", action="store_true", help="add product-detector vehicle boxes to PoVSSeg")
    b.add_argument("--device", default="cpu")

    a = sub.add_parser("audit", help="NCC contamination audit against the eval corpus")
    a.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    a.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    a.add_argument("--frames", type=int, default=16)
    a.add_argument("--out", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    if args.cmd == "build-splits":
        splits = FD.build_splits(Path(args.data_root), Path(args.pov_rows), Path(args.mlop_split))
        if args.with_boxes:
            print("vehicle boxes:", FD.add_povsseg_vehicle_boxes(splits, Path(args.data_root), args.device))
        FD.write_splits(splits, Path(args.out))
        p = splits["povsseg"]
        print(json.dumps({"out": args.out, "povsseg_groups": p["n_scene_groups"], "integrity": p["integrity"],
                          "inner_val_sizes": {k: len(v) for k, v in p["inner_val"].items()},
                          "realvid_trainable": splits["realvid"]["n_trainable"],
                          "forbidden_sources": len(splits["eval_exclusion"]["forbidden_sources"])}, indent=1))
        return 0

    if args.cmd == "audit":
        try:
            res = run_audit(Path(args.splits), Path(args.data_root), Path(args.out), args.frames)
        except AuditMediaMissing as exc:
            print(f"AUDIT INCOMPLETE: {exc}", file=sys.stderr)
            return 4
        print(json.dumps({k: res[k] for k in ("n_train_images", "n_eval_media", "flagged",
                                              "mlop_holdout_flagged")}, indent=1))
        return 1 if res["flagged"] else 0

    cfg = FinetuneConfig(
        tag=args.tag, fold=args.fold, seed=args.seed, init=args.init, base=args.base, base_sha_prefix=args.base_sha_prefix,
        out_dir=args.out_dir, report_dir=args.report_dir, synth_root=args.synth_root, splits=args.splits,
        data_root=args.data_root, pools=tuple(p for p in args.pools.split(",") if p),
        pool_weights=(_pool_weights(args.pool_weights) if args.pool_weights
                      else {p: 0.5 for p in args.pools.split(",") if p}),
        realvid_holdout_sources=tuple(s for s in args.realvid_holdout_sources.split(",") if s),
        real_fraction=args.real_fraction, crop_mode=args.crop_mode, enhance_real=not args.no_enhance_real,
        batch_size=args.batch, lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
        warmup_epochs=args.warmup, lr_floor=args.lr_floor, patience=args.patience,
        freeze_encoder_epochs=args.freeze_encoder_epochs, l2sp=args.l2sp,
        select_real_weight=args.select_real_weight, max_synth_dice_drop=args.max_synth_dice_drop,
        max_neg_fire_increase=args.max_neg_fire_increase, device=args.device,
        limit_synth=args.limit_synth, limit_val=args.limit_val, limit_real=args.limit_real,
        max_batches=args.max_batches, verify_sha=not args.no_verify_sha, overwrite=args.overwrite,
        keep_unguarded=args.keep_unguarded, ncc_audit=args.ncc_audit,
        protocol=args.protocol, corpus_manifest=args.corpus_manifest, heldout_fold=args.heldout_fold,
        select=args.select, stack_share=args.stack_share, neg_min_closeness=args.neg_min_closeness,
        synth_source=args.synth_source, composite_cache=args.composite_cache,
        composite_train=args.composite_train, composite_val=args.composite_val,
        composite_cver_share=args.composite_cver_share,
    )
    summary = finetune(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"history", "config"}}, indent=1))
    return 0 if summary["candidate"] else 2


if __name__ == "__main__":
    sys.exit(main())
