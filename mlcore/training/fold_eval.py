"""Score per-fold segmenters on their own held-out protocol fold.

Phase 4 trains one model per protocol fold *k* on the other folds' tuning scenes.
This module scores each tuning item **only** with the model that never saw its
scene, through the product's own decision (detector, ROI, segmenter, rule,
persistence) via :mod:`mlcore.training.roi_cache`, so the pooled result over the
five folds is a cross-validated estimate for the whole tuning pool.  The final
test is never touched here.

``cache``  builds the ROI cache of every tuning item with its fold's weights
           (GPU; one heavy job), refusing a checkpoint whose recorded held-out
           fold is not the fold it is asked to score.
``score``  replays fixed, pre-declared configurations: the product decision
           (exhaust ROI) and the stack-region test arm (``stack_u10_s3``,
           trucks/buses, chosen in the ROI track before any Phase 4 model existed).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..config import MLConfig
from ..detector import VehicleDetector
from ..segmenter import SmokeSegmenter
from . import finetune_data as FD
from . import protocol as PR
from . import roi_cache as RC
from . import roi_track as RT

logger = logging.getLogger("asg.ml")

#: Pre-declared configurations scored for every arm.
STACK_ARM = "stack_u10_s3_tb_m1.0"


def arm_configs() -> dict[str, dict[str, Any]]:
    return {"product": RC.product_config(), "stack_arm": RT.grid_v1()[STACK_ARM]}


def checkpoint_heldout_fold(path: Path) -> int | None:
    """The protocol fold a Phase 4 checkpoint was trained to be scored on (from its manifest)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    man = (ck.get("dataset_manifest") or {}).get("finetune") or {}
    corpus = (man.get("real") or {}).get("corpus") or {}
    return corpus.get("heldout_fold")


def build_caches(weights: Mapping[int, Path], out_dir: Path, data_root: Path, device: str = "mps",
                 protocol_path: Path = PR.DEFAULT_PROTOCOL_PATH) -> None:
    items = PR.load_protocol(protocol_path)["items"]
    out_dir = Path(out_dir)
    t0 = time.time()
    for fold in sorted(weights):
        w = Path(weights[fold])
        got = checkpoint_heldout_fold(w)
        if got != fold:
            raise FD.ContaminationError(f"{w.name} was trained for held-out fold {got}, asked to score fold {fold}")
        cfg = MLConfig(device=device, segmenter_weights=str(w)).validate()
        det, seg = VehicleDetector(cfg), SmokeSegmenter(cfg)
        if seg.resolved_mode() != "unet":
            raise SystemExit(f"segmenter did not load {w}")
        todo = [i for i in items if i["role"] == "tune" and i["fold"] == fold]
        for n, it in enumerate(todo, 1):
            p = out_dir / f"{it['id'].replace(':', '_')}.npz"
            if p.is_file():
                continue
            t = time.time()
            RC.save_item(RC.build_item(Path(data_root) / it["path"], cfg, det, seg), p)
            logger.info("fold %d [%d/%d] %-44s %.1fs (total %.0fs)", fold, n, len(todo), it["id"],
                        time.time() - t, time.time() - t0)
    (out_dir / "meta.json").write_text(json.dumps({"schema": RC.SCHEMA, "weights": {str(k): str(v) for k, v in
                                                                                    weights.items()}}))


def check_single_model(path: Path) -> Path:
    """Refuse a per-fold checkpoint in single-model mode.

    A Phase 4 fold model was trained on the other folds' tuning scenes, so
    scoring it on every tuning item would score it on its own training data.
    Single-model mode is for checkpoints that never saw a tuning item (the
    shipped model, composite-trained candidates whose build enforces
    EXCLUDE.json).
    """
    got = checkpoint_heldout_fold(Path(path))
    if got is not None:
        raise FD.ContaminationError(
            f"{Path(path).name} is the held-out-fold-{got} model of a K-fold run; score it with a {{fold}} pattern")
    return Path(path)


def build_single_cache(weights: Path, out_dir: Path, data_root: Path, device: str = "mps",
                       protocol_path: Path = PR.DEFAULT_PROTOCOL_PATH, limit: int | None = None) -> None:
    """ROI cache of every tuning item with ONE checkpoint (no fold check; see :func:`check_single_model`)."""
    w = check_single_model(Path(weights))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = {"schema": RC.SCHEMA, "weights": {"all": str(w)}, "single_model": True}
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if old.get("weights") != meta["weights"]:
            raise SystemExit(f"{out_dir} holds a cache of other weights ({old.get('weights')}); use a fresh --out-dir")
    meta_path.write_text(json.dumps(meta))
    items = [i for i in PR.load_protocol(protocol_path)["items"] if i["role"] == "tune"]
    if limit is not None:
        items = items[: int(limit)]
    cfg = MLConfig(device=device, segmenter_weights=str(w)).validate()
    det, seg = VehicleDetector(cfg), SmokeSegmenter(cfg)
    if seg.resolved_mode() != "unet":
        raise SystemExit(f"segmenter did not load {w}")
    t0 = time.time()
    for n, it in enumerate(items, 1):
        p = out_dir / f"{it['id'].replace(':', '_')}.npz"
        if p.is_file():
            continue
        t = time.time()
        RC.save_item(RC.build_item(Path(data_root) / it["path"], cfg, det, seg), p)
        logger.info("single [%d/%d] %-44s %.1fs (total %.0fs)", n, len(items), it["id"],
                    time.time() - t, time.time() - t0)


def score(cache_dir: Path, protocol_path: Path = PR.DEFAULT_PROTOCOL_PATH) -> dict[str, dict[str, bool]]:
    items = [i for i in PR.load_protocol(protocol_path)["items"] if i["role"] == "tune"]
    return RT.score_grid(Path(cache_dir), [i["id"] for i in items], arm_configs())


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.fold_eval", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--weights", required=True,
                   help="pattern with {fold}, e.g. dir/smoke_unet.candidate_ft_p4_f{fold}.pt, or ONE checkpoint "
                        "(no {fold}) that scores every tuning item; a K-fold checkpoint is refused there")
    c.add_argument("--folds", default="0,1,2,3,4")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--device", default="mps")
    c.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    c.add_argument("--limit", type=int, default=None, help="single-model mode: first N tuning items (smoke runs)")
    s = sub.add_parser("score")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if args.cmd == "cache":
        if "{fold}" not in args.weights:
            build_single_cache(Path(args.weights), Path(args.out_dir), Path(args.data_root), args.device,
                               limit=args.limit)
            return 0
        if args.limit is not None:
            ap.error("--limit is for single-model mode")
        folds = [int(f) for f in args.folds.split(",")]
        build_caches({f: Path(args.weights.format(fold=f)) for f in folds}, Path(args.out_dir),
                     Path(args.data_root), args.device)
        return 0
    res = score(Path(args.cache))
    Path(args.out).write_text(json.dumps({"configs": arm_configs(), "results": res}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
