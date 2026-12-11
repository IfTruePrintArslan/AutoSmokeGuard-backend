"""Real-data plumbing for fine-tuning the shipped SmokeUNet.

This module owns everything :mod:`mlcore.training.finetune_unet` needs that is
*not* the training loop itself:

* the **split manifest** (``finetune_splits.json``, committed next to this
  file): which PoVSSeg image sits in which cross-validation fold, which real
  video frames may be trained on, and which source videos are reserved for
  evaluation.  Every image is named by file name *and* sha256, so a corpus
  copy that drifted is caught before it trains anything.  The manifest holds no
  pixels -- corpus media is never committed (HANDOFF section 9).
* **record selection** for a fold / role, with a hard contamination guard: a
  record whose source video belongs to the evaluation corpus raises
  :class:`ContaminationError` instead of reaching a batch.
* :class:`RealCropDataset`, which turns a full real frame into the same kind of
  256x256 tile the product feeds the segmenter (enhanced frame -> exhaust-ROI
  geometry or a plume-anchored window -> aspect-squashed resize).  It
  subclasses :class:`~mlcore.training.train_unet.SmokeSegDataset` so the
  augmentation and the train/serve-identical normalisation are reused, not
  copied.
* :class:`MixedBatchSampler`: every batch is a fixed mix of synthetic and real
  samples, and every synthetic tile is visited exactly once per epoch so the
  smoke_synth positive/negative and negative-kind proportions are preserved.
* a 64x64 greyscale NCC audit (the method of
  ``uni-out/round3/CONTAMINATION_AUDIT.md``) of training frames against
  evaluation clips.

Why an allow-list for real video sources
----------------------------------------
``datasets/realvid_masks`` has masks from exactly two source videos.  One of
them, ``src_px_exhaust_pipe_closeup``, supplies four of the eighteen held-out
smoky clips behind the shipped model's "5/18" figure, so it can never be
trained on.  Rather than enumerate every evaluation clip's source (and miss
one), a real-video source may contribute training frames only if it is
explicitly listed in :data:`TRAIN_ALLOWED_SOURCES`; every other source in the
124-clip corpus is forbidden by construction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import cv2
import numpy as np
from torch.utils.data import Sampler

from ..detector import VehicleDetector
from ..preprocess import enhance
from .train_unet import SmokeSegDataset

logger = logging.getLogger("asg.ml")

SPLITS_SCHEMA = "asg.finetune_splits/1"
#: The committed split manifest.
DEFAULT_SPLITS_PATH: Path = Path(__file__).resolve().with_name("finetune_splits.json")
#: Root of the out-of-repo ML corpus (HANDOFF section 4).  Set
#: ``ASG_ML_DATA_ROOT`` to point elsewhere; the fallback is this project's
#: documented layout (``~/Desktop/FYP-ml-assets``).  Nothing reads it at import
#: time, and no test depends on it: the tests use temporary corpora or only the
#: committed manifest, so CI never needs the corpus.
DEFAULT_DATA_ROOT: Path = Path(os.environ.get("ASG_ML_DATA_ROOT") or (Path.home() / "Desktop" / "FYP-ml-assets"))

POVSSEG_SUBDIR = "datasets/PoVSSeg/extracted/test_set"
REALVID_SUBDIR = "datasets/realvid_masks"
ROBOFLOW_SUBDIR = "datasets/roboflow_smoke_masks"
POOLS = ("povsseg", "realvid", "roboflow", "corpus", "corpus_neg")
#: Phase 4 pools, governed by the evaluation protocol's folds instead of the
#: allow-list: in-domain plume masks and hard-negative windows from the corpus.
CORPUS_POOLS = ("corpus", "corpus_neg")
#: Share of roboflow_smoke scene groups (``gid``) held out for early stopping.
ROBOFLOW_VAL_FRACTION = 0.10

K_FOLDS = 5
#: HANDOFF section 4 integrity check: mean positive fraction over all 150 masks.
POVSSEG_MEAN_FRAC = 0.012165211649044
#: ``code/kfold/folds.py``'s near-duplicate threshold (16x16 thumbnail L2 on
#: unit vectors).  Re-used, not re-tuned, so the folds stay the published ones.
DUP_THRESHOLD = 0.70
#: Images held back from each fold's training images for early stopping.
INNER_VAL_SIZE = 20

#: The only real-video source that may contribute training frames.  It is the
#: source the MLOP operating-point lane forced into its *tune* split (so it is
#: absent from the 5/18, 4/20, 3/8 holdout), and it is not the source of any
#: rear SOURCE-CLEAN, vertical-stack, motorbike, distant, close-up eval or
#: hard-negative gate clip, nor of any selftest fixture.
TRAIN_ALLOWED_SOURCES: frozenset[str] = frozenset({"src_ia_smoketypes"})

#: Media that must never enter training, by sha256 of every known rendering.
#: The Kamonyi District (Rwanda) photograph (Emmanuel Kwizera, Wikimedia
#: Commons, CC BY-SA 4.0) is an evaluation sanity check: a car emitting a large
#: real plume that the shipped model attributes to a bus instead.  An
#: evaluation-only copy lives in ``<data root>/datasets/eval_extra/``.
NEVER_TRAIN_SHA256: dict[str, str] = {
    "e6e4770bbe16a7473bbc9789160da4ec8ca7ceeb419e9b064af91c8b2d4198b4": "kamonyi_rwanda 3840x2743",
    "c5d50ec7f4eee7470e307c89a14c02a55c825a7977118fbb779d715da5524a3f": "kamonyi_rwanda 1920x1371",
    "62d24f875e1579574792bde6ea021e401fcec805fdaa02acbe01391420a50acd": "kamonyi_rwanda 1280x914",
    # smoke-improve Phase 1 evaluation photos (eval_extra/README.md)
    "a868570f29151861fba4fe9b5c404a95321ea6571c1a104d39c408eb8a8f3bda": "commons air_pollution_echappement_truck",
    "c1dfc17a0a649db2eaa272c3300ed40d83ccf1e0dd868a7fbd76bb39261f2508": "commons diesel_smoke",
    "5ca7597137715ecd9518bc9db0a9a6ebdfcecde0f5b4e1d6acce116a488bb403": "commons clean toyota_corolla",
    "1801dc24f5718668f2323f986134d828b3ae502986cdcd38ba8a75c06789a3de": "commons clean khyber_paksuzuki",
}
EVAL_EXTRA_SUBDIR = "datasets/eval_extra"

#: NCC at or above this between two 64x64 greyscale frames means content
#: identity, not scene similarity (CONTAMINATION_AUDIT.md section 1).
NCC_IDENTITY = 0.90

_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ContaminationError(RuntimeError):
    """A record that belongs to the evaluation corpus was selected for training."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_mask(path: Path, decode: str) -> np.ndarray:
    """Read a mask as ``uint8`` 0/255.

    ``decode`` is ``"palette01"`` for PoVSSeg (PIL mode "P", indices {0, 1};
    reading it with cv2 grayscale silently yields the wrong values -- HANDOFF
    trap 1) or ``"u8_255"`` for realvid_masks (strict 0/255 single channel).
    """
    if decode == "palette01":
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as im:
            arr = np.array(im)
        if arr.ndim != 2:
            raise ValueError(f"{path}: expected a single-channel palette mask, got shape {arr.shape}")
        values = np.unique(arr)
        if not set(values.tolist()) <= {0, 1}:
            raise ValueError(f"{path}: palette mask has indices {values.tolist()[:8]}, expected {{0, 1}}")
        return (arr > 0).astype(np.uint8) * 255
    if decode == "u8_255":
        arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise OSError(f"could not read mask {path}")
        return (arr > 127).astype(np.uint8) * 255
    raise ValueError(f"unknown mask decode {decode!r}")


def ncc_thumb(gray_or_bgr: np.ndarray, side: int = 64) -> np.ndarray:
    """64x64 greyscale, mean-subtracted, L2-normalised: inner product == Pearson NCC."""
    img = gray_or_bgr
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-6 else t


def _thumb16(gray: np.ndarray) -> np.ndarray:
    """``code/kfold/folds.py``'s 16x16 duplicate-detection thumbnail."""
    t = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t.ravel() / (n if n > 1e-6 else 1.0)


def _union_find_groups(dist: np.ndarray, threshold: float) -> list[int]:
    n = dist.shape[0]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.where(dist < threshold)):
        if i < j:
            ra, rb = find(int(i)), find(int(j))
            if ra != rb:
                parent[ra] = rb
    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


def validate_tag(tag: str) -> str:
    """Reject run tags that could escape the candidate naming scheme."""
    if not isinstance(tag, str) or not _TAG_RE.match(tag):
        raise ValueError(f"invalid run tag {tag!r}: use 1-64 of [A-Za-z0-9_.-], starting alphanumeric")
    return tag


# --------------------------------------------------------------------------- #
# Records and the split manifest
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RealRecord:
    """One real image with a smoke mask."""

    key: str
    pool: str
    image: Path
    mask: Path
    decode: str
    source: str
    image_sha256: str = ""
    mask_sha256: str = ""
    vehicle_box: Mapping[str, int] | None = None
    clip: str = ""


def load_splits(path: Path = DEFAULT_SPLITS_PATH) -> dict[str, Any]:
    """Read and schema-check the split manifest."""
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SPLITS_SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SPLITS_SCHEMA!r}")
    return data


def forbidden_sources(splits: Mapping[str, Any]) -> set[str]:
    """Every source video that may not contribute a training frame."""
    return set(splits["eval_exclusion"]["forbidden_sources"])


def allowed_sources(splits: Mapping[str, Any]) -> set[str]:
    """Sources a real-video frame may come from: the code constant AND the manifest.

    The intersection means neither an edited manifest nor an edited constant on
    its own can widen what reaches training.
    """
    return set(TRAIN_ALLOWED_SOURCES) & set(splits["eval_exclusion"]["allowed_sources"])


def possibly_trained_sources(splits: Mapping[str, Any]) -> set[str]:
    """Sources a candidate *might* have trained on: the union, for evaluation exclusions."""
    return set(TRAIN_ALLOWED_SOURCES) | set(splits["eval_exclusion"]["allowed_sources"])


def fold_key(fold: int | str) -> str:
    """Normalise a ``--fold`` value: ``0..K-1`` or ``"all"``."""
    if isinstance(fold, str) and fold.strip().lower() == "all":
        return "all"
    k = int(fold)
    if not 0 <= k < K_FOLDS:
        raise ValueError(f"fold must be 0..{K_FOLDS - 1} or 'all', got {fold!r}")
    return str(k)


def povsseg_ids(splits: Mapping[str, Any], fold: int | str, role: str) -> list[str]:
    """PoVSSeg image ids for ``role`` in ``fold``.

    Roles:
        ``train``    every image not in the test fold and not in inner-val
        ``innerval`` the fold's early-stopping images (never trained on)
        ``test``     the held-out fold (never trained on, never used to select)

    ``fold="all"`` has no test fold: it trains on everything except the
    ``all`` inner-val set and exists only to build a ship candidate *after*
    cross-validation has been reported.
    """
    key = fold_key(fold)
    images = splits["povsseg"]["images"]
    inner = set(splits["povsseg"]["inner_val"][key])
    if role == "innerval":
        return sorted(inner, key=int)
    if role == "test":
        if key == "all":
            return []
        return sorted((r["id"] for r in images if str(r["fold"]) == key), key=int)
    if role == "train":
        return sorted(
            (r["id"] for r in images if (key == "all" or str(r["fold"]) != key) and r["id"] not in inner),
            key=int,
        )
    raise ValueError(f"unknown role {role!r}")


def realvid_names(
    splits: Mapping[str, Any],
    role: str,
    holdout_sources: Iterable[str] = (),
) -> list[str]:
    """realvid frame names for ``role`` (``train`` or ``heldout``).

    Frames the manifest marks ``trainable`` are selected; nothing is filtered
    by source here.  A trainable-marked frame from a forbidden or
    non-allow-listed source is a manifest error, and :func:`assert_trainable`
    raises on it rather than dropping it silently.  Sources in
    ``holdout_sources`` are moved, whole, to ``heldout`` -- a split by source
    video, never by clip or frame.
    """
    held = set(holdout_sources)
    out = []
    for r in splits["realvid"]["frames"]:
        if not r["trainable"]:
            continue
        side = "heldout" if r["source"] in held else "train"
        if side == role:
            out.append(r["name"])
    return sorted(out)


def select_records(
    splits: Mapping[str, Any],
    data_root: Path,
    pools: Sequence[str],
    fold: int | str,
    role: str,
    holdout_sources: Iterable[str] = (),
) -> list[RealRecord]:
    """Materialise :class:`RealRecord` objects for one role, with the contamination guard."""
    data_root = Path(data_root)
    records: list[RealRecord] = []
    if "povsseg" in pools:
        by_id = {r["id"]: r for r in splits["povsseg"]["images"]}
        base = data_root / splits["data_roots"]["povsseg"]
        for sid in povsseg_ids(splits, fold, role):
            r = by_id[sid]
            records.append(RealRecord(
                key=f"povsseg:{sid}", pool="povsseg", image=base / r["image"], mask=base / r["mask"],
                decode="palette01", source=f"povsseg_group:{r['group']}",
                image_sha256=r["image_sha256"], mask_sha256=r["mask_sha256"],
                vehicle_box=r.get("vehicle_box"),
            ))
    if "realvid" in pools and role in {"train", "heldout"}:
        by_name = {r["name"]: r for r in splits["realvid"]["frames"]}
        base = data_root / splits["data_roots"]["realvid"]
        for name in realvid_names(splits, role, holdout_sources):
            r = by_name[name]
            records.append(RealRecord(
                key=f"realvid:{name}", pool="realvid", image=base / r["image"], mask=base / r["mask"],
                decode="u8_255", source=r["source"], image_sha256=r["image_sha256"],
                mask_sha256=r["mask_sha256"], vehicle_box=r.get("vehicle_box"), clip=r.get("clip", ""),
            ))
    if "roboflow" in pools and "roboflow" in splits and role in {"train", "innerval"}:
        base = data_root / splits["data_roots"]["roboflow"]
        want = "train" if role == "train" else "val"
        for r in splits["roboflow"]["frames"]:
            if r["split"] != want:
                continue
            records.append(RealRecord(
                key=f"roboflow:{r['name']}", pool="roboflow", image=base / "images" / r["name"],
                mask=base / "masks" / Path(r["name"]).with_suffix(".png").name,
                decode="u8_255", source=f"roboflow:{r['gid']}", image_sha256=r["image_sha256"],
                mask_sha256=r["mask_sha256"], vehicle_box=None,
            ))
    if role == "train":
        assert_trainable(records, splits)
    return records


def assert_trainable(records: Sequence[RealRecord], splits: Mapping[str, Any]) -> None:
    """Raise :class:`ContaminationError` if any record is evaluation material."""
    banned = forbidden_sources(splits)
    bad = sorted({r.key for r in records if r.source in banned})
    if bad:
        raise ContaminationError(f"{len(bad)} training record(s) come from evaluation sources: {bad[:5]}")
    allowed = allowed_sources(splits)
    bad = sorted({r.key for r in records if r.pool == "realvid" and r.source not in allowed})
    if bad:
        raise ContaminationError(f"{len(bad)} realvid record(s) come from non-allow-listed sources: {bad[:5]}")
    never = set(NEVER_TRAIN_SHA256) | set(splits["eval_exclusion"].get("never_train_sha256", {}))
    bad = sorted({r.key for r in records if r.image_sha256 in never})
    if bad:
        raise ContaminationError(f"{len(bad)} training record(s) are on the never-train list: {bad[:5]}")


def verify_records(records: Sequence[RealRecord]) -> None:
    """Check every file exists and matches the manifest's sha256."""
    for r in records:
        for path, want in ((r.image, r.image_sha256), (r.mask, r.mask_sha256)):
            if not path.is_file():
                raise FileNotFoundError(f"{r.key}: missing {path}")
            if want and sha256_file(path) != want:
                raise ValueError(f"{r.key}: sha256 mismatch for {path} -- the corpus copy has drifted")


# --------------------------------------------------------------------------- #
# Building the manifest (one-off; the result is committed)
# --------------------------------------------------------------------------- #

def _canonical_povsseg_folds(pov_rows: Path) -> dict[str, int]:
    """Recover the scene-grouped fold of every PoVSSeg image.

    ``code/kfold/folds.py`` wrote them to ``kfold/out/folds.json`` inside a
    session scratchpad that no longer exists.  Every round-3 PoVSSeg cache row
    carries its image's fold, so the assignment survives there.
    """
    blob = np.load(pov_rows, allow_pickle=True)
    rows = blob["rows"]
    return {str(r["sid"]): int(r["fold"]) for r in rows}


def build_splits(
    data_root: Path,
    pov_rows: Path,
    mlop_split: Path,
    groups_path: Path | None = None,
    inner_val_size: int = INNER_VAL_SIZE,
) -> dict[str, Any]:
    """Build the split manifest from the corpus on disk.

    Args:
        data_root: ``FYP-ml-assets``.
        pov_rows: A round-3 ``pov_rows/*.npz`` (fold of every PoVSSeg image).
        mlop_split: The MLOP lane's ``split.json`` (the 5/18, 4/20, 3/8 holdout).
        groups_path: ``realvid_masks/groups.json`` (clip -> source video).
        inner_val_size: Early-stopping images per fold.
    """
    data_root = Path(data_root)
    pov_base = data_root / POVSSEG_SUBDIR
    rv_base = data_root / REALVID_SUBDIR
    groups_path = Path(groups_path or rv_base / "groups.json")
    groups = json.loads(groups_path.read_text())
    clip2src = {c: s for s, cs in groups["groups"].items() for c in cs}
    mlop = json.loads(Path(mlop_split).read_text())

    # ---- PoVSSeg -------------------------------------------------------- #
    fold_of = _canonical_povsseg_folds(Path(pov_rows))
    image_files = sorted((pov_base / "image").glob("img*.png"), key=lambda p: int(p.stem[3:]))
    if len(image_files) != 150 or set(fold_of) != {p.stem[3:] for p in image_files}:
        raise ValueError("PoVSSeg image set does not match the canonical fold assignment")
    thumbs, recs, fracs = [], [], []
    for p in image_files:
        sid = p.stem[3:]
        mask_path = pov_base / "lable" / f"label{sid}.png"  # sic: "lable", paired by numeric id
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mask = read_mask(mask_path, "palette01")
        frac = float((mask > 0).mean())
        fracs.append(frac)
        thumbs.append(_thumb16(gray))
        recs.append({
            "id": sid, "image": f"image/{p.name}", "mask": f"lable/{mask_path.name}",
            "image_sha256": sha256_file(p), "mask_sha256": sha256_file(mask_path),
            "fold": fold_of[sid], "gt_frac": round(frac, 6), "hw": [int(gray.shape[0]), int(gray.shape[1])],
        })
    n_empty = sum(1 for f in fracs if f == 0.0)
    mean_frac = float(np.mean(fracs))
    if n_empty or abs(mean_frac - POVSSEG_MEAN_FRAC) > 5e-4:
        raise ValueError(f"PoVSSeg integrity gate failed: empty={n_empty} mean_frac={mean_frac:.6f}")
    T = np.stack(thumbs)
    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (T @ T.T)))
    np.fill_diagonal(dist, np.inf)
    group = _union_find_groups(dist, DUP_THRESHOLD)
    for r, g in zip(recs, group):
        r["group"] = int(g)
    split_groups = sorted({g for g in set(group) if len({r["fold"] for r in recs if r["group"] == g}) > 1})
    if split_groups:
        raise ValueError(f"near-duplicate groups split across folds: {split_groups}")

    def carve(candidates: list[dict[str, Any]], seed: int) -> list[str]:
        gids = sorted({r["group"] for r in candidates})
        rng = np.random.default_rng(seed)
        rng.shuffle(gids)
        chosen: list[str] = []
        for g in gids:
            if len(chosen) >= inner_val_size:
                break
            chosen.extend(r["id"] for r in candidates if r["group"] == g)
        return sorted(chosen, key=int)

    inner_val = {str(k): carve([r for r in recs if r["fold"] != k], 4200 + k) for k in range(K_FOLDS)}
    inner_val["all"] = carve(recs, 4299)

    # ---- realvid -------------------------------------------------------- #
    all_sources = set(groups["groups"])
    mlop_hold = {c["source"] for c in mlop["clips"] if c["split"] == "holdout"}
    forbidden = {s: ["eval_corpus_not_allow_listed"] for s in sorted(all_sources - TRAIN_ALLOWED_SOURCES)}
    for s in mlop_hold:
        forbidden.setdefault(s, []).append("mlop_holdout_5of18_4of20_3of8")
    if mlop_hold & TRAIN_ALLOWED_SOURCES:
        raise ContaminationError(f"allow-listed source in the MLOP holdout: {mlop_hold & TRAIN_ALLOWED_SOURCES}")

    index = json.loads((rv_base / "index.json").read_text())
    frames = []
    for r in index:
        img = Path(r["img"])
        msk = Path(r["msk"])
        source = r.get("leak_group") or clip2src.get(r.get("clip_id", ""), "")
        trainable = source in TRAIN_ALLOWED_SOURCES and source not in forbidden
        frames.append({
            "name": img.name, "image": f"images/{img.name}", "mask": f"masks/{msk.name}",
            "image_sha256": sha256_file(rv_base / "images" / img.name),
            "mask_sha256": sha256_file(rv_base / "masks" / msk.name),
            "clip": r.get("clip_id", ""), "source": source,
            "vehicle_box": r.get("vehicle_box"), "frac": r.get("frac"),
            "trainable": bool(trainable),
            "reason": "allow-listed source" if trainable else "; ".join(forbidden.get(source, ["not allow-listed"])),
        })

    holdout_clips = [
        {"clip": c["clip"], "label": c["label"], "kind": c["kind"], "source": c["source"]}
        for c in mlop["clips"] if c["split"] == "holdout"
    ]
    eval_clips, placebo_clips = _eval_sections(data_root, mlop, clip2src)
    roboflow = _roboflow_section(data_root) if (data_root / ROBOFLOW_SUBDIR / "index.json").is_file() else None
    return {
        "schema": SPLITS_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_roots": {"povsseg": POVSSEG_SUBDIR, "realvid": REALVID_SUBDIR, "roboflow": ROBOFLOW_SUBDIR},
        "povsseg": {
            "k": K_FOLDS,
            "fold_source": (
                "recovered from uni-out/round3/pov_rows (each cached row carries its image's fold): the "
                "scene-grouped folds of code/kfold/folds.py used for every PoVSSeg number in HANDOFF; "
                "the original kfold/out/folds.json was lost with its scratchpad"
            ),
            "dup_threshold": DUP_THRESHOLD,
            "n_scene_groups": int(len(set(group))),
            "groups_split_across_folds": 0,
            "integrity": {"n": len(recs), "empty": n_empty, "mean_frac": round(mean_frac, 9)},
            "inner_val": inner_val,
            "images": recs,
        },
        "realvid": {
            "allowed_sources": sorted(TRAIN_ALLOWED_SOURCES),
            "n_frames": len(frames),
            "n_trainable": sum(1 for f in frames if f["trainable"]),
            "frames": frames,
        },
        "eval_exclusion": {
            "policy": (
                "allow-list: a real-video source may contribute training frames only if listed in "
                "allowed_sources; every other source in the 124-clip corpus (groups.json) is forbidden, "
                "which covers the MLOP holdout (5/18 smoky, 4/20 clean, 3/8 busy traffic), HANDOFF's rear "
                "SOURCE-CLEAN, vertical_stack, motorbike, distant, close-up and hard-negative gates, and "
                "every sample_media_real fixture's source clip"
            ),
            "allowed_sources": sorted(TRAIN_ALLOWED_SOURCES),
            "forbidden_sources": forbidden,
            "trained_gates_for_candidates": [
                "HANDOFF rear_tailpipe CLEAN / TOUCHED / ALL-15 contain src_ia_smoketypes clips: TRAINED for "
                "fine-tuned candidates, report but never gate on them",
                "placebo: score only positives whose source is not allow-listed, for shipped and candidate alike",
            ],
            "mlop_split_seed": mlop.get("seed"),
            "mlop_holdout_clips": holdout_clips,
            "never_train_sha256": dict(NEVER_TRAIN_SHA256),
        },
        "eval_clips": eval_clips,
        "placebo_clips": placebo_clips,
        **({"roboflow": roboflow} if roboflow else {}),
        "provenance": {
            "pov_rows_sha256": sha256_file(Path(pov_rows)),
            "mlop_split_sha256": sha256_file(Path(mlop_split)),
            "groups_json_sha256": sha256_file(groups_path),
            "realvid_index_sha256": sha256_file(rv_base / "index.json"),
        },
    }


#: ``uni-code/msdata.py:95``: rear clips the round-1 self-labelled set touched
#: in name only, which every HANDOFF gate treats as untouched.
SELFLAB_INNER_FREED_CLIPS = frozenset({"A_pexels_tailpipe_whitesmoke", "A_ia_tailpipe_blacksmoke"})
PLACEBO_POS_BUCKETS = ("rear_tailpipe", "vertical_stack", "motorbike")


def _relative(path: str | Path, data_root: Path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(data_root).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _eval_sections(data_root: Path, mlop: Mapping[str, Any],
                   clip2src: Mapping[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The evaluation corpus, made durable: every MLOP clip and every placebo positive.

    ``eval_clips`` is the MLOP lane's 124-clip split (the one behind 5/18, 4/20,
    3/8) with paths relative to the data root, sorted by its item id -- the order
    its source-clustered bootstrap consumed random numbers in.  ``placebo_clips``
    are the positive clips of ``realvid_clips/realvid/MANIFEST.json`` that
    ``round3/code/placebo2.py`` scored, with HANDOFF's self-label "touched" flag
    (``uni-out/inventory.json`` minus :data:`SELFLAB_INNER_FREED_CLIPS`) and the
    source video, so both the published subset and the source-clean subset can
    be selected.
    """
    data_root = Path(data_root)
    eval_clips = sorted(
        ({"id": c["id"], "clip": c["clip"], "label": c["label"], "kind": c["kind"], "source": c["source"],
          "split": c["split"], "path": _relative(c["path"], data_root)} for c in mlop["clips"]),
        key=lambda c: c["id"],
    )
    realvid = data_root / "datasets/realvid_clips/realvid"
    manifest = json.loads((realvid / "MANIFEST.json").read_text())
    inv_path = data_root / "uni-out/inventory.json"
    touched: set[str] = set()
    if inv_path.is_file():
        inv = json.loads(inv_path.read_text())["contamination"]
        touched = set(inv["rear_tailpipe_TOUCHED_by_selflab"]) - SELFLAB_INNER_FREED_CLIPS
    placebo = []
    for c in manifest["clips"]:
        if c["bucket"] not in PLACEBO_POS_BUCKETS:
            continue
        clip = Path(c["filename"]).stem
        placebo.append({"clip": clip, "bucket": c["bucket"], "path": _relative(realvid / c["filename"], data_root),
                        "source": clip2src.get(clip, ""), "selflab_touched": clip in touched,
                        "sha256": c.get("sha256", "")})
    return eval_clips, placebo


def _roboflow_section(data_root: Path, val_fraction: float = ROBOFLOW_VAL_FRACTION,
                      seed: int = 4310) -> dict[str, Any]:
    """roboflow_smoke box-prompted SAM masks, split train/val by scene group.

    ``gid`` groups the exporter's augmented replicas of one photograph, so the
    split is drawn over groups: no photograph has a replica on both sides.  The
    pool sits at the large-plume end (median ~8.7% of frame, none under 0.3%),
    which is why its sampling weight is a separate flag.
    """
    base = Path(data_root) / ROBOFLOW_SUBDIR
    index = json.loads((base / "index.json").read_text())
    gids = sorted({r["gid"] for r in index})
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(gids)))
    n_val = max(1, int(round(val_fraction * len(gids))))
    val = {gids[i] for i in order[:n_val]}
    frames = []
    for r in index:
        name = Path(r["img"]).name
        mask = Path(r["msk"]).name
        if mask != Path(name).with_suffix(".png").name:
            raise ValueError(f"roboflow mask {mask} does not follow images/<stem>.jpg -> masks/<stem>.png")
        frames.append({
            "name": name, "gid": r["gid"].split(":", 1)[-1], "split": "val" if r["gid"] in val else "train",
            "image_sha256": sha256_file(base / "images" / name), "mask_sha256": sha256_file(base / "masks" / mask),
            "frac": r.get("frac"), "rep": bool(r.get("rep")),
        })
    return {
        "source": "Roboflow smoke-detection-jseop-sggue -> box-prompted SAM vit_b, quality-gated "
                  "(datasets/roboflow_smoke_masks/README.md); image = images/<name>, mask = masks/<stem>.png, "
                  "gid shown without its 'roboflow:' prefix",
        "split_unit": "gid (scene group: a photograph and its augmented replicas)",
        "val_fraction": val_fraction, "seed": seed,
        "n_frames": len(frames), "n_groups": len(gids),
        "n_train": sum(f["split"] == "train" for f in frames), "n_val": sum(f["split"] == "val" for f in frames),
        "n_val_groups": n_val,
        "index_sha256": sha256_file(base / "index.json"),
        "frames": frames,
    }


FIXTURE_DIRS = ("sample_media", "sample_media_real")
MEDIA_SUFFIXES = {".mp4", ".jpg", ".jpeg", ".png", ".avi", ".mov", ".webm"}


def audit_media(splits: Mapping[str, Any], data_root: Path, backend_root: Path) -> tuple[dict[str, Path], list[str]]:
    """Every evaluation medium the NCC audit must cover, and the ones missing on disk.

    Built from the committed manifest (``eval_clips`` and ``placebo_clips``,
    data-root-relative paths) plus ``eval_extra`` and the selftest fixtures, so
    the audit cannot pass vacuously because a path moved.  Clips from a source
    a candidate may train on are skipped: their frames *are* the training data.
    """
    data_root = Path(data_root)
    skip = possibly_trained_sources(splits)
    media: dict[str, Path] = {}
    missing: list[str] = []
    for c in list(splits.get("eval_clips", [])) + list(splits.get("placebo_clips", [])):
        if c["source"] in skip or c["clip"] in media:
            continue
        path = data_root / c["path"]
        if path.is_file():
            media[c["clip"]] = path
        else:
            missing.append(c["path"])
    extra = data_root / EVAL_EXTRA_SUBDIR
    if extra.is_dir():
        for p in sorted(extra.iterdir()):
            if p.suffix.lower() in MEDIA_SUFFIXES:
                media[f"eval_extra/{p.name}"] = p
    for folder in FIXTURE_DIRS:
        for p in sorted((Path(backend_root) / folder).glob("*")):
            if p.suffix.lower() in MEDIA_SUFFIXES:
                media[f"{folder}/{p.name}"] = p
    return media, sorted(set(missing))


def write_splits(splits: Mapping[str, Any], path: Path) -> None:
    """Write the manifest with one record per line (diff-friendly, small)."""
    def enc(obj: Any, depth: int) -> str:
        pad = "  " * depth
        if isinstance(obj, dict):
            if not obj:
                return "{}"
            inner = ",\n".join(f"{pad}  {json.dumps(k)}: {enc(v, depth + 1)}" for k, v in obj.items())
            return "{\n" + inner + "\n" + pad + "}"
        if isinstance(obj, list):
            if all(not isinstance(v, (dict, list)) for v in obj):
                return json.dumps(obj)
            inner = ",\n".join(
                pad + "  " + (json.dumps(v, separators=(",", ":")) if isinstance(v, dict) else enc(v, depth + 1))
                for v in obj
            )
            return "[\n" + inner + "\n" + pad + "]"
        return json.dumps(obj)

    Path(path).write_text(enc(dict(splits), 0) + "\n")


def add_povsseg_vehicle_boxes(splits: dict[str, Any], data_root: Path, device: str = "cpu") -> dict[str, int]:
    """Attach the product detector's best vehicle box to each PoVSSeg image.

    The box kept is the one whose *exhaust ROI* (the product's own geometry)
    covers the most mask pixels, so ROI-mode crops reproduce what the product
    would hand the segmenter for that vehicle.  Images with no detection, or
    whose best ROI covers no smoke, keep ``vehicle_box = None`` and are cropped
    plume-anchored only.
    """
    from ..config import MLConfig  # noqa: PLC0415

    det = VehicleDetector(MLConfig(device=device))
    base = Path(data_root) / splits["data_roots"]["povsseg"]
    stats = {"with_box": 0, "no_detection": 0, "no_overlap": 0}
    for r in splits["povsseg"]["images"]:
        frame = cv2.imread(str(base / r["image"]), cv2.IMREAD_COLOR)
        work = enhance(frame)
        mask = read_mask(base / r["mask"], "palette01") > 0
        best, best_cov = None, 0
        dets = det.detect(work)
        for d in dets:
            roi = VehicleDetector.exhaust_roi(d["bbox"], work.shape)
            cov = int(mask[roi["y"]:roi["y"] + roi["h"], roi["x"]:roi["x"] + roi["w"]].sum())
            if cov > best_cov:
                best, best_cov = d, cov
        if best is None:
            stats["no_detection" if not dets else "no_overlap"] += 1
            r["vehicle_box"] = None
        else:
            stats["with_box"] += 1
            r["vehicle_box"] = {k: int(best["bbox"][k]) for k in ("x", "y", "w", "h")}
            r["roi_mask_coverage"] = round(best_cov / max(1, int(mask.sum())), 4)
    splits["povsseg"]["vehicle_boxes"] = {"detector": "mlcore.detector.VehicleDetector (product conf)", **stats}
    return stats


# --------------------------------------------------------------------------- #
# Real crops
# --------------------------------------------------------------------------- #

@dataclass
class _Context:
    """A real frame, enhanced once, kept only around its plume and vehicle."""

    image: np.ndarray
    mask: np.ndarray
    origin: tuple[int, int]
    frame_shape: tuple[int, int]
    components: list[tuple[int, int, int, int, int]]
    vehicle_box: Mapping[str, int] | None


def _components(mask: np.ndarray, min_share: float = 0.05) -> list[tuple[int, int, int, int, int]]:
    """Connected plume components as ``(x0, y0, x1, y1, area)``, largest first."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    comps = [(int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3]), int(s[4])) for s in stats[1:n]]
    total = sum(c[4] for c in comps)
    keep = [c for c in comps if c[4] >= max(16, min_share * total)]
    return sorted(keep or comps, key=lambda c: -c[4])


def _load_context(record: RealRecord, enhance_frames: bool, margin: float = 2.0,
                  include_stack: bool = False) -> _Context:
    frame = cv2.imread(str(record.image), cv2.IMREAD_COLOR)
    if frame is None:
        raise OSError(f"could not read {record.image}")
    mask = read_mask(record.mask, record.decode)
    if mask.shape != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    if not mask.any():
        raise ValueError(f"{record.key}: empty mask -- check the decode (HANDOFF trap 1)")
    if enhance_frames:
        frame = enhance(frame)  # the product enhances the whole frame before cropping
    h, w = frame.shape[:2]
    comps = _components(mask)
    ux0, uy0 = min(c[0] for c in comps), min(c[1] for c in comps)
    ux1, uy1 = max(c[2] for c in comps), max(c[3] for c in comps)
    span = max(ux1 - ux0, uy1 - uy0, 32)
    x0, y0 = ux0 - margin * span * 1.75, uy0 - margin * span
    x1, y1 = ux1 + margin * span * 1.75, uy1 + margin * span
    if record.vehicle_box:
        vb = record.vehicle_box
        grown = {"x": int(vb["x"] - 0.1 * vb["w"]), "y": int(vb["y"] - 0.1 * vb["h"]),
                 "w": int(vb["w"] * 1.2), "h": int(vb["h"] * 1.2)}
        roi = VehicleDetector.exhaust_roi(grown, frame.shape)
        x0, y0 = min(x0, roi["x"]), min(y0, roi["y"])
        x1, y1 = max(x1, roi["x"] + roi["w"]), max(y1, roi["y"] + roi["h"])
        if include_stack:
            st = stack_window(grown, frame.shape)
            x0, y0 = min(x0, st["x"]), min(y0, st["y"])
            x1, y1 = max(x1, st["x"] + st["w"]), max(y1, st["y"] + st["h"])
    x0, y0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    x1, y1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
    image = np.ascontiguousarray(frame[y0:y1, x0:x1])
    sub = np.ascontiguousarray(mask[y0:y1, x0:x1])
    local = [(a - x0, b - y0, c - x0, d - y0, e) for a, b, c, d, e in comps]
    return _Context(image, sub, (x0, y0), (h, w), local, record.vehicle_box)


class RealCropDataset(SmokeSegDataset):
    """Real frames turned into product-shaped segmenter tiles.

    Each draw picks a window in one of two ways and squashes it to
    ``size x size`` exactly as :meth:`SmokeSegmenter._to_tensor` does:

    ``roi``   the product's :meth:`VehicleDetector.exhaust_roi` of the frame's
              vehicle box, with the box jittered +-6% / scaled 0.9-1.1x -- the
              literal tile the product would segment (needs a vehicle box).
    ``mask``  a plume-anchored window, 1.3-3x the plume's extent with an
              exhaust-ROI-like aspect of 1.4-3.5, so whole plumes with context
              are seen as well as the ROI-clipped parts.
    ``mixed`` ``roi`` half the time when a box exists, else ``mask``.

    ``stack_share`` > 0: of the ``roi`` draws, this share uses the above-the-cab
    stack region (:func:`stack_window`) instead of the exhaust ROI, so vertical
    stack plumes are seen in the window the stack test arm segments.

    ``deterministic=True`` fixes every random choice (validation crops).
    """

    def __init__(
        self,
        records: Sequence[RealRecord],
        *,
        augment: bool,
        seed: int,
        crop_mode: str = "mixed",
        enhance_frames: bool = True,
        size: int = 256,
        deterministic: bool = False,
        stack_share: float = 0.0,
    ) -> None:
        if crop_mode not in {"roi", "mask", "mixed"}:
            raise ValueError(f"crop_mode must be roi|mask|mixed, got {crop_mode!r}")
        # Deliberately not calling SmokeSegDataset.__init__: there is no
        # images/masks directory; _read below supplies the pairs.
        self.root = Path(".")
        self.split = "real"
        self.augment = bool(augment)
        self.size = int(size)
        self.crop_mode = crop_mode
        self.deterministic = bool(deterministic)
        self._rng = np.random.default_rng(seed)
        self._cache = None
        self.records = list(records)
        self.names = [r.key for r in self.records]
        self.stack_share = float(stack_share)
        self.items = [_load_context(r, enhance_frames, include_stack=self.stack_share > 0) for r in self.records]
        self.pools = [r.pool for r in self.records]

    def __len__(self) -> int:
        return len(self.items)

    @property
    def bytes_held(self) -> int:
        """RAM held by the cached context windows."""
        return int(sum(c.image.nbytes + c.mask.nbytes for c in self.items))

    def _window(self, ctx: _Context) -> tuple[int, int, int, int]:
        rng = self._rng
        det = self.deterministic
        use_roi = ctx.vehicle_box is not None and (
            self.crop_mode == "roi" or (self.crop_mode == "mixed" and (det or rng.random() < 0.5))
        )
        ch, cw = ctx.image.shape[:2]
        ox, oy = ctx.origin
        if use_roi:
            vb = ctx.vehicle_box
            jx, jy, js = (0.0, 0.0, 1.0) if det else (rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06),
                                                      rng.uniform(0.9, 1.1))
            box = {"x": int(round(vb["x"] + jx * vb["w"])), "y": int(round(vb["y"] + jy * vb["h"])),
                   "w": max(4, int(round(vb["w"] * js))), "h": max(4, int(round(vb["h"] * js)))}
            if self.stack_share > 0 and not det and rng.random() < self.stack_share:
                roi = stack_window(box, ctx.frame_shape)
            else:
                roi = VehicleDetector.exhaust_roi(box, ctx.frame_shape)
            x0, y0 = roi["x"] - ox, roi["y"] - oy
            x1, y1 = x0 + roi["w"], y0 + roi["h"]
        else:
            comps = ctx.components
            if det or len(comps) == 1:
                c = comps[0]
            else:
                areas = np.array([cc[4] for cc in comps], dtype=np.float64)
                c = comps[int(rng.choice(len(comps), p=areas / areas.sum()))]
            mw, mh = max(8, c[2] - c[0]), max(8, c[3] - c[1])
            s = 2.0 if det else rng.uniform(1.3, 3.0)
            a = 2.4 if det else rng.uniform(1.4, 3.5)
            ww, hh = mw * s, mh * s
            if ww / hh < a:
                ww = hh * a
            else:
                hh = ww / a
            ww, hh = max(32.0, ww), max(32.0, hh)
            cx = (c[0] + c[2]) / 2.0 + (0.0 if det else rng.uniform(-0.2, 0.2) * ww)
            cy = (c[1] + c[3]) / 2.0 + (0.0 if det else rng.uniform(-0.2, 0.2) * hh)
            x0, y0 = int(round(cx - ww / 2)), int(round(cy - hh / 2))
            x1, y1 = int(round(cx + ww / 2)), int(round(cy + hh / 2))
        # Keep the window inside the cached context: shift first, then shrink.
        if x1 - x0 > cw:
            x0, x1 = 0, cw
        if y1 - y0 > ch:
            y0, y1 = 0, ch
        if x0 < 0:
            x0, x1 = 0, x1 - x0
        if y0 < 0:
            y0, y1 = 0, y1 - y0
        if x1 > cw:
            x0, x1 = x0 - (x1 - cw), cw
        if y1 > ch:
            y0, y1 = y0 - (y1 - ch), ch
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = max(x0 + 2, min(cw, x1)), max(y0 + 2, min(ch, y1))
        return x0, y0, x1, y1

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        ctx = self.items[index]
        x0, y0, x1, y1 = self._window(ctx)
        crop = ctx.image[y0:y1, x0:x1]
        mcrop = ctx.mask[y0:y1, x0:x1]
        size = self.size
        h, w = crop.shape[:2]
        down = h > size or w > size
        # Same interpolation rule as SmokeSegmenter._to_tensor.
        image = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if down else cv2.INTER_LINEAR)
        mask = cv2.resize(mcrop, (size, size), interpolation=cv2.INTER_AREA if down else cv2.INTER_NEAREST)
        mask = ((mask > 127).astype(np.uint8)) * 255
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


# --------------------------------------------------------------------------- #
# Phase 4: the corpus pools, selected by protocol fold
# --------------------------------------------------------------------------- #

#: The stack test arm's region (``roi_cache`` geometry ``stack_u10_s3``).
STACK_UP, STACK_SIDE, STACK_OVERLAP = 1.0, 0.3, 0.35


def stack_window(box: Mapping[str, int], shape: Sequence[int]) -> dict[str, int]:
    """The above-the-cab region of ``box`` (same formula as ``roi_cache.stack_roi``), clamped."""
    fh, fw = int(shape[0]), int(shape[1])
    x, y, w, h = int(box["x"]), int(box["y"]), max(1, int(box["w"])), max(1, int(box["h"]))
    x0 = max(0, int(round(x - STACK_SIDE * w)))
    x1 = min(fw, int(round(x + w + STACK_SIDE * w)))
    y0 = max(0, int(round(y - STACK_UP * h)))
    y1 = min(fh, int(round(y + STACK_OVERLAP * h)))
    return {"x": x0, "y": y0, "w": max(2, x1 - x0), "h": max(2, y1 - y0)}


@dataclass(frozen=True)
class NegRecord:
    """A hard-negative window of a real frame: trained with an all-zero mask."""

    key: str
    pool: str
    image: Path
    image_sha256: str
    window: Mapping[str, int]
    source: str
    scene: str
    fold: int


def _scene_table(protocol: Mapping[str, Any]) -> dict[str, tuple[str, str, int | None]]:
    """source -> (scene, role, fold); a source with two placements is a protocol error."""
    out: dict[str, tuple[str, str, int | None]] = {}
    for it in protocol["items"]:
        v = (it["scene"], it["role"], it["fold"])
        if out.setdefault(it["source"], v) != v:
            raise ValueError(f"protocol places source {it['source']} twice: {out[it['source']]} vs {v}")
    return out


def select_corpus_records(protocol: Mapping[str, Any], manifest: Mapping[str, Any], splits: Mapping[str, Any],
                          data_root: Path, heldout_fold: int | None, neg_min_closeness: float = 0.0) -> dict[str, list]:
    """Phase 4 training material for the model that will be scored on ``heldout_fold``.

    ``corpus``     QA-accepted SAM plume masks (``corpus_masks.json``) plus every
                   ``realvid_masks`` frame (reviewed masks of two corpus sources);
    ``corpus_neg`` QA-accepted hard-negative windows (only those whose shipped-model
                   closeness to firing is at least ``neg_min_closeness``).

    A record may train only if its source's scene is a *tuning* scene outside the
    held-out fold.  ``heldout_fold=None`` (every tuning fold) exists only for a
    ship candidate built after the cross-validation is reported.  Anything from
    the final test, the held-out fold, a source the protocol does not know, or
    the never-train list raises :class:`ContaminationError` -- it is never
    silently dropped -- *after* the fold filter has removed what may not train.
    """
    if heldout_fold is not None and not 0 <= int(heldout_fold) < K_FOLDS:
        raise ValueError(f"heldout_fold must be 0..{K_FOLDS - 1} or None, got {heldout_fold!r}")
    table = _scene_table(protocol)
    data_root = Path(data_root)

    def place(source: str) -> tuple[str, str, int | None]:
        if source not in table:
            raise ContaminationError(f"source {source!r} is not in the protocol")
        return table[source]

    def trainable(source: str) -> bool:
        scene, role, fold = place(source)
        return role == "tune" and (heldout_fold is None or fold != int(heldout_fold))

    plume: list[RealRecord] = []
    neg: list[NegRecord] = []
    for r in manifest["records"]:
        if r["qa"] != "accept" or not trainable(r["source"]):
            continue
        scene, _role, fold = place(r["source"])
        if r.get("scene") != scene or r.get("fold") != fold:
            raise ContaminationError(f"{r['key']}: manifest scene/fold {r.get('scene')}/{r.get('fold')} "
                                     f"disagree with the protocol {scene}/{fold}")
        if r["kind"] == "plume":
            plume.append(RealRecord(key=f"corpus:{r['key']}", pool="corpus", image=data_root / r["image"],
                                    mask=data_root / r["mask"], decode="u8_255", source=r["source"],
                                    image_sha256=r["image_sha256"], mask_sha256=r["mask_sha256"],
                                    vehicle_box=r.get("vehicle_box"), clip=r["item"]))
        elif r["kind"] == "negative":
            if float(r.get("closeness", 0.0)) < neg_min_closeness:
                continue
            neg.append(NegRecord(key=f"corpus_neg:{r['key']}", pool="corpus_neg", image=data_root / r["image"],
                                 image_sha256=r["image_sha256"], window=r["window"], source=r["source"],
                                 scene=scene, fold=int(fold)))
    base = data_root / splits["data_roots"]["realvid"]
    for r in splits["realvid"]["frames"]:
        if not trainable(r["source"]):
            continue
        plume.append(RealRecord(key=f"corpus:realvid:{r['name']}", pool="corpus", image=base / r["image"],
                                mask=base / r["mask"], decode="u8_255", source=r["source"],
                                image_sha256=r["image_sha256"], mask_sha256=r["mask_sha256"],
                                vehicle_box=r.get("vehicle_box"), clip=r.get("clip", "")))
    assert_corpus_trainable(plume + neg, protocol, splits, heldout_fold)
    return {"corpus": plume, "corpus_neg": neg}


def assert_corpus_trainable(records: Sequence[Any], protocol: Mapping[str, Any], splits: Mapping[str, Any],
                            heldout_fold: int | None) -> None:
    """Raise if any record is final-test, held-out-fold, unknown or never-train material."""
    table = _scene_table(protocol)
    final = {s for s, (_sc, role, _f) in table.items() if role != "tune"}
    held = {s for s, (_sc, role, f) in table.items() if heldout_fold is not None and f == int(heldout_fold)}
    bad = sorted({r.key for r in records if r.source not in table or r.source in final or r.source in held})
    if bad:
        raise ContaminationError(f"{len(bad)} corpus record(s) are final-test / held-out / unknown: {bad[:5]}")
    never = set(NEVER_TRAIN_SHA256) | set(splits["eval_exclusion"].get("never_train_sha256", {}))
    never |= {i["sha256"] for i in protocol["items"] if i["role"] != "tune" or i["media"] != "clip"}
    bad = sorted({r.key for r in records if r.image_sha256 in never})
    if bad:
        raise ContaminationError(f"{len(bad)} corpus record(s) are never-train media: {bad[:5]}")


def verify_neg_records(records: Sequence[NegRecord]) -> None:
    for r in records:
        if not r.image.is_file():
            raise FileNotFoundError(f"{r.key}: missing {r.image}")
        if r.image_sha256 and sha256_file(r.image) != r.image_sha256:
            raise ValueError(f"{r.key}: sha256 mismatch for {r.image}")


class NegWindowDataset(SmokeSegDataset):
    """Hard-negative windows, cut like the product cuts an ROI, with an all-zero mask.

    The whole frame is enhanced (as the product does), a context 1.3x the window
    is kept, and each draw jitters the window +-6% and scales it 0.9-1.1x before
    the product's resize.
    """

    def __init__(self, records: Sequence[NegRecord], *, augment: bool, seed: int, enhance_frames: bool = True,
                 size: int = 256, deterministic: bool = False) -> None:
        self.root = Path(".")
        self.split = "real_neg"
        self.augment = bool(augment)
        self.size = int(size)
        self.deterministic = bool(deterministic)
        self._rng = np.random.default_rng(seed)
        self._cache = None
        self.records = list(records)
        self.names = [r.key for r in self.records]
        self.pools = [r.pool for r in self.records]
        self.items = []
        for r in self.records:
            frame = cv2.imread(str(r.image), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"could not read {r.image}")
            if enhance_frames:
                frame = enhance(frame)
            h, w = frame.shape[:2]
            wx, wy, ww, wh = (int(r.window[k]) for k in ("x", "y", "w", "h"))
            gx, gy = 0.3 * ww, 0.3 * wh
            x0, y0 = max(0, int(wx - gx)), max(0, int(wy - gy))
            x1, y1 = min(w, int(math.ceil(wx + ww + gx))), min(h, int(math.ceil(wy + wh + gy)))
            self.items.append((np.ascontiguousarray(frame[y0:y1, x0:x1]), (wx - x0, wy - y0, ww, wh)))

    def __len__(self) -> int:
        return len(self.items)

    @property
    def bytes_held(self) -> int:
        return int(sum(c.nbytes for c, _ in self.items))

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        ctx, (x, y, w, h) = self.items[index]
        if not self.deterministic:
            rng = self._rng
            s = rng.uniform(0.9, 1.1)
            cx = x + w / 2.0 + rng.uniform(-0.06, 0.06) * w
            cy = y + h / 2.0 + rng.uniform(-0.06, 0.06) * h
            w, h = w * s, h * s
            x, y = cx - w / 2.0, cy - h / 2.0
        ch, cw = ctx.shape[:2]
        x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
        x1, y1 = min(cw, max(x0 + 2, int(round(x + w)))), min(ch, max(y0 + 2, int(round(y + h))))
        crop = ctx[y0:y1, x0:x1]
        size = self.size
        down = crop.shape[0] > size or crop.shape[1] > size
        image = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if down else cv2.INTER_LINEAR)
        return np.ascontiguousarray(image), np.zeros((size, size), np.uint8)


# --------------------------------------------------------------------------- #
# Mixed sampler
# --------------------------------------------------------------------------- #

class MixedBatchSampler(Sampler[list[int]]):
    """Batches with a fixed synthetic/real mix over a ``ConcatDataset([synth, real])``.

    * Every synthetic index appears **exactly once per epoch** (a fresh
      permutation each epoch), so smoke_synth's positive/negative and
      negative-kind proportions reach the optimiser unchanged.  Only a final
      batch smaller than half a batch is dropped (BatchNorm stability).
    * Real draws per batch follow error diffusion, so every batch holds
      ``floor`` or ``ceil`` of ``batch_size * real_fraction`` real samples and
      the epoch total is exact.
    * Real draws pick a pool by ``pool_weights``, then cycle through that
      pool's own permutation so every real image is seen before any repeats.

    Deterministic in ``(seed, epoch)``.
    """

    def __init__(
        self,
        n_synth: int,
        pool_sizes: Sequence[int],
        batch_size: int,
        real_fraction: float,
        seed: int,
        pool_weights: Sequence[float] | None = None,
    ) -> None:
        if not 0.0 <= real_fraction <= 0.9:
            raise ValueError("real_fraction must be in [0, 0.9]")
        if n_synth <= 0 or batch_size <= 1:
            raise ValueError("need at least one synthetic sample and batch_size >= 2")
        self.n_synth = int(n_synth)
        self.pool_sizes = [int(s) for s in pool_sizes]
        self.batch_size = int(batch_size)
        self.real_fraction = float(real_fraction)
        self.seed = int(seed)
        self.epoch = 0
        live = [i for i, s in enumerate(self.pool_sizes) if s > 0]
        if self.real_fraction > 0 and not live:
            raise ValueError("real_fraction > 0 but every real pool is empty")
        weights = list(pool_weights) if pool_weights is not None else [1.0] * len(self.pool_sizes)
        w = np.array([weights[i] if self.pool_sizes[i] > 0 else 0.0 for i in range(len(self.pool_sizes))], float)
        self.pool_probs = (w / w.sum()) if w.sum() > 0 else w
        self.pool_offsets = [self.n_synth + sum(self.pool_sizes[:i]) for i in range(len(self.pool_sizes))]

    def set_epoch(self, epoch: int) -> None:
        """Re-seed for a new epoch."""
        self.epoch = int(epoch)

    def real_counts(self) -> list[int]:
        """Real samples in each batch of an epoch (synthetic fills the rest)."""
        b, rf = self.batch_size, self.real_fraction
        counts, synth_left, i = [], self.n_synth, 0
        while synth_left > 0:
            real = int(math.floor((i + 1) * b * rf + 0.5) - math.floor(i * b * rf + 0.5)) if rf > 0 else 0
            synth = min(b - real, synth_left)
            if synth < b - real:  # final, partial batch: keep the ratio
                real = int(round(synth * rf / (1.0 - rf))) if rf > 0 else 0
            if synth + real < max(2, b // 2):
                break
            counts.append(real)
            synth_left -= synth
            i += 1
        return counts

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng([self.seed, self.epoch])
        synth = rng.permutation(self.n_synth).tolist()
        perms = [rng.permutation(s).tolist() if s else [] for s in self.pool_sizes]
        cursors = [0] * len(self.pool_sizes)
        pos = 0
        for real in self.real_counts():
            n_syn = min(self.batch_size - real, self.n_synth - pos)
            batch = synth[pos:pos + n_syn]
            pos += n_syn
            for _ in range(real):
                p = int(rng.choice(len(self.pool_sizes), p=self.pool_probs))
                if cursors[p] >= len(perms[p]):
                    perms[p] = rng.permutation(self.pool_sizes[p]).tolist()
                    cursors[p] = 0
                batch.append(self.pool_offsets[p] + perms[p][cursors[p]])
                cursors[p] += 1
            order = rng.permutation(len(batch))
            yield [int(batch[j]) for j in order]

    def __len__(self) -> int:
        return len(self.real_counts())


# --------------------------------------------------------------------------- #
# NCC contamination audit
# --------------------------------------------------------------------------- #

def sample_video_frames(path: Path, n: int = 16) -> list[np.ndarray]:
    """``n`` evenly spaced frames of a video (or the image itself)."""
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return [img] if img is not None else []
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: list[np.ndarray] = []
        if total <= 0:
            while len(frames) < n:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            return frames
        wanted = sorted({int(round(i * (total - 1) / max(1, n - 1))) for i in range(n)})
        idx, want_iter = 0, iter(wanted)
        target = next(want_iter, None)
        while target is not None:
            ok, fr = cap.read()
            if not ok:
                break
            if idx == target:
                frames.append(fr)
                target = next(want_iter, None)
            idx += 1
        return frames
    finally:
        cap.release()


def ncc_audit(
    train_images: Mapping[str, Path],
    eval_media: Mapping[str, Path],
    frames_per_clip: int = 16,
    threshold: float = NCC_IDENTITY,
) -> dict[str, Any]:
    """Max NCC of every evaluation clip's sampled frames against every training image."""
    keys = list(train_images)
    T = np.stack([ncc_thumb(cv2.imread(str(train_images[k]), cv2.IMREAD_GRAYSCALE)) for k in keys])
    per_clip: dict[str, Any] = {}
    flagged = []
    for clip, path in eval_media.items():
        frames = sample_video_frames(path, frames_per_clip)
        if not frames:
            per_clip[clip] = {"frames": 0, "max_ncc": None}
            continue
        E = np.stack([ncc_thumb(f) for f in frames])
        S = E @ T.T
        j = np.unravel_index(int(np.argmax(S)), S.shape)
        best = float(S[j])
        n_hit = int((S.max(axis=1) >= threshold).sum())
        per_clip[clip] = {"frames": len(frames), "max_ncc": round(best, 4),
                          "best_train": keys[j[1]], "frames_at_identity": n_hit}
        if best >= threshold:
            flagged.append(clip)
    return {"threshold": threshold, "n_train_images": len(keys), "n_eval_media": len(eval_media),
            "flagged": sorted(flagged), "per_clip": per_clip}
