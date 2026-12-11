"""The p6 pre-render (round 4g P3n): one render of the training tiles with both label arms, plus a fixed val split.

Pre-registration (``r4gates/plans/2026-12-11-p6-prereg.md``): 30,000 train tiles and a fixed val split rendered from
frames disjoint from train, two mask arms with identical images (ruling 67: S = the a-priori contrast floor plus
IGNORE at U_IGNORE and above; R = the core 255 at every upscale), the generator's identity recorded.  ::

    python -m mlcore.training.composite_prerender --cache $ASG_COMPOSITE_CACHE --out OUT --train 30000 --val 5000
    python -m mlcore.training.composite_prerender --cache ... --out TRIAL --train 300 --val 0     # throughput trial
    python -m mlcore.training.composite_prerender check OUT      # a complete pre-render? (exit 0; run_p6.sh's guard)

``OUT/train`` and ``OUT/val`` are :mod:`.composite_render` outputs made with ``--arms S,R`` (``tiles/``,
``masks_S/``, ``masks_R/``) -- ``train_unet --dataset composite_shards --shards OUT --mask-arm S|R`` trains on
them.  Train comes from the cache's train split, val from its val split: the cache splits backgrounds and smoke
elements by source group, and the run checks that no background frame, background group or element of val is in
train (``disjoint``; the run fails otherwise).  Both renders fill exact class quotas (the generator's
NEGATIVE_FRACTION of each total is negatives; a skipped positive is replaced by the next drawn positive index).
The train render holds ruling 21's frame cap (no background frame over 2% of its positives).  The val render does
not (``VAL_FRAME_CAP``): the cache's val split has about 38 source frames, so 2% each can hold at most ~75% of any
positive quota and the cap's passes would leave the quota unfilled; val only selects the checkpoint, and its
per-frame concentration is recorded (``counts.max_frame_share``).

``OUT/prerender_manifest.json`` records the code (sha256 of every generator source file, the git commit and whether
the tree was clean), the cache (sha256 of its index and annotation files), each render's spec, run timings and
counts, the disjointness check and the throughput (tiles per hour, hours per 30k).  A re-run into the same OUT
resumes only with identical code and cache; anything else is refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from . import composite_render as R
from .finetune_data import sha256_file

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.composite_prerender/1"
MANIFEST = "prerender_manifest.json"
#: The generator's source files (their sha256 is the generator's identity).
CODE_FILES = ("composite_dataset.py", "composite_render.py", "composite_bgx.py", "composite_prerender.py",
              "plume_sim.py", "synth_dataset.py", "finetune_data.py")
#: The cache files a render reads (those present are hashed).
CACHE_FILES = ("cache_manifest.json", "backgrounds.jsonl", "elements.jsonl", "element_review.json",
               "curation.json", "curation_review.json", "hood_review_r4g.json", "mined_negatives.jsonl",
               "background_exclusion_v1.json", "bgx_screen.json", "bgx_integration.json")
ARMS = "S,R"
#: Ruling 21's frame cap per split (see the module docstring).
TRAIN_FRAME_CAP, VAL_FRAME_CAP = True, False
MIN_FREE_GB = 5.0
TRAIN_SEED, VAL_SEED = 1337, 1338


def code_identity() -> dict[str, Any]:
    """sha256 of every generator source file, and the git commit / cleanliness of the tree they are in."""
    here = Path(__file__).resolve().parent
    files = {f: sha256_file(here / f) for f in CODE_FILES if (here / f).is_file()}
    git: dict[str, Any] = {}
    try:
        head = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True, timeout=30, check=True).stdout.strip()
        git = {"head": head, "training_dir_clean": not dirty,
               "dirty_files": sorted(line[3:] for line in dirty.splitlines())[:50]}
    except (OSError, subprocess.SubprocessError):
        git = {"head": None, "note": "git unavailable"}
    from .composite_dataset import GENERATOR_NAME, GENERATOR_VERSION  # noqa: PLC0415
    return {"generator": GENERATOR_NAME, "generator_version": GENERATOR_VERSION, "files_sha256": files, "git": git}


def cache_identity(cache: Path) -> dict[str, Any]:
    from .composite_dataset import FEASIBILITY_FILE  # noqa: PLC0415
    names = list(CACHE_FILES) + [FEASIBILITY_FILE]
    return {"path_name": Path(cache).name,
            "files_sha256": {n: sha256_file(Path(cache) / n) for n in names if (Path(cache) / n).is_file()}}


def quotas(n: int) -> tuple[int, int]:
    """``(positives, negatives)`` of an *n*-tile render at the generator's NEGATIVE_FRACTION."""
    from .composite_dataset import NEGATIVE_FRACTION  # noqa: PLC0415
    neg = int(round(int(n) * float(NEGATIVE_FRACTION)))
    return int(n) - neg, neg


def _sources(out: Path) -> dict[str, set[str]]:
    rows = [r for r in R.read_rows(out).values() if not r.get("skipped")]
    meta = [r.get("meta") or {} for r in rows]
    return {"backgrounds": {str(m["background"]) for m in meta if m.get("background")},
            "background_groups": {str(m["background_group"]) for m in meta if m.get("background_group")},
            "elements": {str(m["element"]) for m in meta if m.get("element")}}


def disjointness(train: Path, val: Path) -> dict[str, Any]:
    """Overlap of the val render's background frames, background groups and smoke elements with the train render's."""
    a, b = _sources(train), _sources(val)
    out: dict[str, Any] = {}
    for k in a:
        both = sorted(a[k] & b[k])
        out[k] = {"train": len(a[k]), "val": len(b[k]), "shared": len(both), "examples": both[:10]}
    out["disjoint"] = all(v["shared"] == 0 for v in out.values() if isinstance(v, dict))
    return out


def _counts(out: Path) -> dict[str, Any]:
    rows = R.read_rows(out)
    c = Counter("skipped" if r.get("skipped") else ("positive" if r["kind"] == "positive" else "negative")
                for r in rows.values())
    modes: Counter = Counter()
    for r in rows.values():
        for arm, mode in ((r.get("meta") or {}).get("label_modes") or {}).items():
            modes[f"{arm}:{mode}"] += 1
    datasets = Counter(str((r.get("meta") or {}).get("background_dataset")) for r in rows.values()
                       if not r.get("skipped"))
    frames = Counter(str((r.get("meta") or {}).get("background")) for r in rows.values()
                     if not r.get("skipped") and r["kind"] == "positive")
    # ruling 77: the largest bgx source's share of the positives (the render's hard cap holds it at 3%)
    bgx_src = Counter(str((r.get("meta") or {}).get("background_group")) for r in rows.values()
                      if not r.get("skipped") and r["kind"] == "positive"
                      and (r.get("meta") or {}).get("background_dataset") == "bgx")
    return {"tiles": c["positive"] + c["negative"], **dict(c), "label_modes": dict(sorted(modes.items())),
            "background_datasets": dict(sorted(datasets.items())), "positive_frames": len(frames),
            "max_frame_share": round(max(frames.values()) / max(sum(frames.values()), 1), 4) if frames else None,
            "max_bgx_source_share": (round(max(bgx_src.values()) / max(sum(frames.values()), 1), 4)
                                     if bgx_src else None)}


def prerender(cache: str | Path, out: str | Path, *, n_train: int = 30000, n_val: int = 5000,
              seed: int = TRAIN_SEED, val_seed: int = VAL_SEED, workers: int = 8, data_root: str | Path | None = None,
              min_free_gb: float = MIN_FREE_GB, shard_size: int = R.SHARD_SIZE) -> dict[str, Any]:
    """Render ``OUT/train`` (and ``OUT/val`` unless *n_val* is 0) with both arms; returns the manifest."""
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ident = {"code": code_identity(), "cache": cache_identity(cache)}
    path = out / MANIFEST
    if path.is_file():
        old = json.loads(path.read_text())
        same = (old.get("identity", {}).get("code", {}).get("files_sha256") == ident["code"]["files_sha256"]
                and old.get("identity", {}).get("cache") == ident["cache"]
                and old.get("request") == {"train": n_train, "val": n_val, "seed": seed, "val_seed": val_seed})
        if not same:
            raise SystemExit(f"{out} holds a pre-render of other code, cache or request: use a new --out")
        man = old
    else:
        man = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "identity": ident,
               "request": {"train": n_train, "val": n_val, "seed": seed, "val_seed": val_seed},
               "arms": ARMS.split(","), "runs": {}}
    t0 = time.time()
    for split, n, sd, cap in (("train", n_train, seed, TRAIN_FRAME_CAP), ("val", n_val, val_seed, VAL_FRAME_CAP)):
        if not n:
            continue
        pos, neg = quotas(n)
        logger.info("pre-render %s: %d positives + %d negatives (seed %d, frame cap %s)", split, pos, neg, sd, cap)
        run = R.render(cache, split, sd, out / split, positives=pos, negatives=neg, workers=workers, arms=ARMS,
                       data_root=data_root, min_free_gb=min_free_gb, shard_size=shard_size, frame_cap=cap)
        man["runs"].setdefault(split, []).append(run)
        man[split] = {"spec": json.loads((out / split / R.MANIFEST).read_text())["spec"], "counts": _counts(out / split)}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(man, indent=1))
        os.replace(tmp, path)
        if run.get("stopped"):
            man["stopped"] = f"{split}: {run['stopped']}"
            break
    if "train" in man and "val" in man and not man.get("stopped"):
        man["disjoint"] = disjointness(out / "train", out / "val")
    tr = (man["runs"].get("train") or [{}])[-1]
    if tr.get("tiles_per_hour"):
        man["throughput"] = {"train_tiles_per_hour": tr["tiles_per_hour"], "workers": workers,
                             "hours_per_30k": round(30000.0 / float(tr["tiles_per_hour"]), 2),
                             "ms_median": tr.get("ms_median"), "ms_p90": tr.get("ms_p90")}
    man["wall_s"] = round(time.time() - t0, 1)
    man["complete"] = bool(not man.get("stopped") and man.get("train", {}).get("counts", {}).get("tiles") == n_train
                           and (not n_val or man.get("val", {}).get("counts", {}).get("tiles") == n_val)
                           and (not n_val or man.get("disjoint", {}).get("disjoint")))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, path)
    return man


def check(out: str | Path) -> dict[str, Any]:
    """A pre-render a training run may use: its manifest complete with both arms and val disjoint from train, and
    every rendered tile of both splits with its image and both arms' masks on disk.  Raises ``ValueError``."""
    out = Path(out)
    man = json.loads((out / MANIFEST).read_text())
    if not man.get("complete") or man.get("stopped"):
        raise ValueError(f"{out}: pre-render not complete")
    if not man.get("disjoint", {}).get("disjoint"):
        raise ValueError(f"{out}: val not disjoint from train")
    arms = ARMS.split(",")
    tiles = {}
    for split in ("train", "val"):
        if man.get(split, {}).get("spec", {}).get("arms") != arms:
            raise ValueError(f"{out}/{split}: not a render of both arms {arms}")
        rows = [r for r in R.read_rows(out / split).values() if not r.get("skipped")]
        missing = [r["tile"] for r in rows if not (out / split / r["tile"]).is_file()
                   or any(not (out / split / r["masks"][a]).is_file() for a in arms)]
        if missing or len(rows) != man[split]["counts"]["tiles"]:
            raise ValueError(f"{out}/{split}: {len(missing)} tile(s) or mask(s) missing, {len(rows)} rows")
        tiles[split] = len(rows)
    return {"prerender": str(out), "manifest_sha256": sha256_file(out / MANIFEST), "tiles": tiles,
            "generator_version": man["identity"]["code"]["generator_version"],
            "git": man["identity"]["code"]["git"].get("head"),
            "training_dir_clean": man["identity"]["code"]["git"].get("training_dir_clean")}


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check"]:
        if len(argv) != 2:
            raise SystemExit("usage: composite_prerender check OUT")
        try:
            print(json.dumps(check(argv[1])))
        except (OSError, ValueError, KeyError) as e:
            print(f"pre-render check failed: {e}", file=sys.stderr)
            return 1
        return 0
    p = argparse.ArgumentParser(prog="python -m mlcore.training.composite_prerender", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default=os.environ.get("ASG_COMPOSITE_CACHE"), required=not os.environ.get(
        "ASG_COMPOSITE_CACHE"), help="composite cache (default $ASG_COMPOSITE_CACHE)")
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=30000)
    p.add_argument("--val", type=int, default=5000)
    p.add_argument("--seed", type=int, default=TRAIN_SEED)
    p.add_argument("--val-seed", type=int, default=VAL_SEED)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--data-root", default=None)
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    p.add_argument("--shard-size", type=int, default=R.SHARD_SIZE)
    a = p.parse_args(argv)
    man = prerender(a.cache, a.out, n_train=a.train, n_val=a.val, seed=a.seed, val_seed=a.val_seed,
                    workers=a.workers, data_root=a.data_root, min_free_gb=a.min_free_gb, shard_size=a.shard_size)
    print(json.dumps({k: man.get(k) for k in ("complete", "stopped", "throughput", "disjoint", "wall_s")}, indent=1))
    print(json.dumps({s: man.get(s, {}).get("counts") for s in ("train", "val")}, indent=1))
    return 0 if man["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
