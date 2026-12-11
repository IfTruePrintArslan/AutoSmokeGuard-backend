"""Offline pre-render of composite tiles (round 4g, ruling 1).

The training set is rendered once, offline, instead of on the fly: the
generator's cost no longer starves training, and every tile the network sees
can be inspected and graded.  One render covers one ``(cache, split, seed)``::

    python -m mlcore.training.composite_render --cache DIR --split train --seed 1337 --n 30000 --out OUT/train
    python -m mlcore.training.composite_render --cache DIR --split train --seed 779 \\
        --positives 300 --negatives 100 --out OUT/cal779
    python -m mlcore.training.composite_render ... --label-variant S --out OUT/train_S
    python -m mlcore.training.composite_render ... --arms S,R --out OUT/train      # both label arms, one render

Layout of ``OUT``::

    render_manifest.json            arguments, generator manifest, label variant, run timings
    shard_00000/tiles/0000000.jpg   256 px BGR tile, JPEG quality 95
    shard_00000/masks/0000000.png   0 background / 100 ignore / 255 smoke
    shard_00000/features.jsonl      one row per index of the shard that was rendered or skipped

With ``--arms S,R`` (round 4g P3n, ruling 67: one render, two masks) there is no ``masks/``: every tile has
``masks_S/<index>.png`` and ``masks_R/<index>.png`` (the label arms of :func:`~.composite_dataset.variant_label`,
identical images); a row's ``masks`` maps each arm to its file and ``mask`` is the generator's own variant's.

* Deterministic: tile *i* depends only on ``(cache, split, seed, i)`` (:meth:`CompositeGenerator.sample` at
  epoch 0) -- and, for a tile the frame cap re-rendered, the frames it excluded (recorded in its row; the passes are
  a function of the rows before them).  Its mask depends on the label variant too (round 4g P3m, ruling 58:
  ``--label-variant`` S or R, default the generator's LABEL_VARIANT; the acceptance rule is retired): renders of
  one ``(cache, split, seed)`` in S and in R hold the same tiles, their masks differing only in which smoke pixels
  are 255 and which IGNORE.
* Resumable: an index with a features row (written only after its files) is never rendered again; files
  are written to a temporary name and renamed.
* ``--n N`` renders indices ``0 .. N-1`` (each the class the generator draws for it); ``--positives P
  --negatives Q`` renders, shard by shard, the first indices of each class still needed (the plan of a
  shard depends only on the shards before it, so a resumed run renders the same indices).
* A positive whose candidates all fail is skipped and logged (``"skipped": true`` with its reject reasons);
  ``--fallback reserve`` (default) first tries the reserve candidates on fresh scenes of the same geometry.
* Free disk is checked before every shard: below ``--min-free-gb`` (default 2.0) the render stops.
* Frame cap (round 4g P3h, ruling 21): no background frame holds more than ``FRAME_CAP_SHARE`` (2%) of the
  render's positives.  After the shards, each frame keeps its first positives (by index) up to the cap; the rest
  are rendered again with the frames at the cap closed (:func:`~mlcore.training.composite_dataset.frame_cap_pass`,
  ``sample(..., exclude_frames=...)``), and the pass repeats until no frame is over (at most ``CAP_PASSES``);
  in ``--positives`` mode a positive lost to a skip is replaced by the next drawn positive index.  A re-rendered
  row carries ``cap_pass`` and the ``exclude_frames`` it was rendered with (the tile is ``sample(index,
  exclude_frames=...)``; a resumed render re-renders a lost tile with them) and replaces the earlier row of its
  index (the last row wins).  ``--no-frame-cap`` turns it off.  A run's ``rendered`` / ``skipped`` count the
  indices it rendered by their final row (a re-rendered index once); the passes' own counts are under
  ``frame_cap``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

logger = logging.getLogger("asg.ml")

RENDER_SCHEMA = "asg.composite_render/1"
SHARD_SIZE = 1000
JPEG_QUALITY = 95
MIN_FREE_GB = 2.0
MANIFEST = "render_manifest.json"
#: Round 4g P3h (ruling 21): the most frame-cap passes a render makes.
CAP_PASSES = 8
#: Meta fields copied into a features row (the rest of the generator's meta stays out of the render).
ROW_META = ("label", "negative_kind", "background", "background_dataset", "background_group", "vehicle_type",
            "source_view", "box", "frame_shape", "box_share", "box_share_target", "zoom", "window", "tile_mode",
            "crop", "crop_kind", "crop_upscale", "origin", "element", "element_dataset", "element_kind",
            "colour_kind", "candidates", "rejects", "reserve_draws", "anchor", "attempts", "mask_coverage",
            "ignore_coverage", "camera", "scene", "distractor", "on_cast_shadow", "geometry_tries",
            "label_mode", "label_variant", "s_core_area", "reserve_tried", "plume_density", "sim",
            "label_modes", "arm_coverage")

_GEN: Any = None
_OUT: Path | None = None
_FALLBACK = "reserve"
_ARMS: tuple[str, ...] = ()


def shard_dir(out: Path, shard: int) -> Path:
    return out / f"shard_{int(shard):05d}"


def tile_paths(out: Path, index: int, shard_size: int) -> tuple[Path, Path]:
    d = shard_dir(out, index // shard_size)
    return d / "tiles" / f"{int(index):07d}.jpg", d / "masks" / f"{int(index):07d}.png"


def arm_mask_path(out: Path, index: int, shard_size: int, arm: str) -> Path:
    """The mask of tile *index* in label arm *arm* of a dual-arm render (round 4g P3n, ruling 67)."""
    return shard_dir(out, index // shard_size) / f"masks_{arm}" / f"{int(index):07d}.png"


def parse_arms(arms: "str | Sequence[str] | None") -> tuple[str, ...]:
    """``"S,R"`` / ``("S", "R")`` -> ``("S", "R")`` (every label variant, in :data:`LABEL_VARIANTS` order); ``None``
    or empty -> ``()`` (a single-variant render).  A dual-arm render holds every arm: a subset is refused."""
    from .composite_dataset import LABEL_VARIANTS  # noqa: PLC0415

    if not arms:
        return ()
    got = [a.strip() for a in (arms.split(",") if isinstance(arms, str) else arms) if a.strip()]
    if sorted(got) != sorted(LABEL_VARIANTS) or len(set(got)) != len(got):
        raise ValueError(f"--arms must name every label variant {LABEL_VARIANTS} once, got {arms!r}")
    return tuple(LABEL_VARIANTS)


def _write_atomic(path: Path, ext: str, img: np.ndarray, params: Sequence[int] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, img, list(params))
    if not ok:
        raise OSError(f"could not encode {path}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, path)


def _json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return round(f, 5) if np.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _init(cache: str, split: str, seed: int, label_variant: str, negative_fraction: float | None,
          data_root: str | None, out: str, fallback: str, shard_size: int, size: int | None = None,
          arms: Sequence[str] = ()) -> None:
    global _GEN, _OUT, _FALLBACK, SHARD_SIZE, _ARMS
    cv2.setNumThreads(1)
    from .composite_dataset import CompositeGenerator  # noqa: PLC0415

    _ARMS = tuple(arms)
    kw: dict[str, Any] = {"seed": int(seed), "label_variant": label_variant, "data_root": data_root,
                          "dual_labels": bool(_ARMS)}
    if negative_fraction is not None:
        kw["negative_fraction"] = float(negative_fraction)
    if size is not None:
        kw["size"] = int(size)
    _GEN = CompositeGenerator(cache, split, **kw)
    _OUT = Path(out)
    _FALLBACK = fallback
    SHARD_SIZE = int(shard_size)


def render_one(index: int, exclude: Sequence[str] | None = None, cap_pass: int = 0) -> dict[str, Any]:
    """Render tile *index* into the output (worker side); its features row (``skipped`` when it failed).
    *exclude*: background keys the frame cap has closed (pass *cap_pass*, round 4g P3h)."""
    gen, out = _GEN, _OUT
    assert gen is not None and out is not None
    t0 = time.perf_counter()
    res = gen.sample(int(index), 0, fallback=_FALLBACK, exclude_frames=exclude or None)
    ms = round(1000.0 * (time.perf_counter() - t0), 1)
    shard = int(index) // SHARD_SIZE
    tile, mpath = tile_paths(out, int(index), SHARD_SIZE)
    arm_paths = {a: arm_mask_path(out, int(index), SHARD_SIZE, a) for a in _ARMS}
    if _ARMS:  # P3n (ruling 67): the generator's own variant is one of the arms; no masks/ dir
        mpath = arm_paths[gen.label_variant]
    if res is None:
        if cap_pass:  # a capped re-render that failed: the earlier tile goes with its row
            for f in (tile, mpath, *arm_paths.values()):
                f.unlink(missing_ok=True)
        row0: dict[str, Any] = {"index": int(index), "shard": shard, "kind": "positive", "skipped": True, "ms": ms,
                                "rejects": dict(sorted(gen.last_rejects.items()))}
        if cap_pass:
            row0["cap_pass"] = int(cap_pass)
            row0["exclude_frames"] = sorted(exclude or ())
        return row0
    image, mask, meta = res
    _write_atomic(tile, ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if _ARMS:
        arm_masks = meta.get("arm_masks") or {}
        if set(arm_masks) != set(_ARMS):
            raise RuntimeError(f"tile {index}: the generator gave arm masks {sorted(arm_masks)}, not {list(_ARMS)}")
        if not np.array_equal(arm_masks[gen.label_variant], mask):
            raise RuntimeError(f"tile {index}: the {gen.label_variant} arm mask differs from the sample's mask")
        for a in _ARMS:
            _write_atomic(arm_paths[a], ".png", arm_masks[a])
    else:
        _write_atomic(mpath, ".png", mask)
    row: dict[str, Any] = {"index": int(index), "shard": shard,
                           "kind": "positive" if meta["label"] == "positive" else str(meta.get("negative_kind")),
                           "tile": str(tile.relative_to(out)), "mask": str(mpath.relative_to(out)), "ms": ms,
                           "meta": {k: meta[k] for k in ROW_META if k in meta}}
    if _ARMS:
        row["masks"] = {a: str(arm_paths[a].relative_to(out)) for a in _ARMS}
    if meta["label"] == "positive":
        row["features"] = meta.get("features", {})
    if cap_pass:  # the tile is sample(index, exclude_frames=...): recorded to reproduce it
        row["cap_pass"] = int(cap_pass)
        row["exclude_frames"] = sorted(exclude or ())
    return _json_safe(row)


def _render_task(task: tuple[int, Sequence[str] | None, int]) -> dict[str, Any]:
    return render_one(*task)


def _resume_task(rows: dict[int, dict[str, Any]], index: int) -> tuple[int, Sequence[str] | None, int]:
    """The task re-rendering *index* as its row was made: a frame-cap row's tile is ``sample(index,
    exclude_frames=...)`` (round 4g P3h), so a resumed render reproduces it with the frames it excluded."""
    r = rows.get(int(index)) or {}
    return int(index), r.get("exclude_frames"), int(r.get("cap_pass", 0) or 0)


def read_rows(out: Path) -> dict[int, dict[str, Any]]:
    """Every features row of a render, by index (the last row of an index wins)."""
    rows: dict[int, dict[str, Any]] = {}
    for f in sorted(Path(out).glob("shard_*/features.jsonl")):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a torn last line of an interrupted run: that index renders again
                    rows[int(r["index"])] = r
    return rows


def _done(out: Path, rows: dict[int, dict[str, Any]], index: int) -> bool:
    r = rows.get(index)
    if r is None:
        return False
    if r.get("skipped"):
        return True
    masks = [r["mask"], *(r.get("masks") or {}).values()]
    return (out / r["tile"]).is_file() and all((out / m).is_file() for m in masks)


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def _check_manifest(out: Path, spec: dict[str, Any]) -> dict[str, Any]:
    path = out / MANIFEST
    if path.is_file():
        old = json.loads(path.read_text())
        for k in ("cache", "split", "seed", "label_variant", "mode", "negative_fraction", "fallback", "shard_size",
                  "generator_version", "size", "arms"):
            if old.get("spec", {}).get(k) != spec.get(k):
                raise SystemExit(f"{out} holds a render with another {k} ({old.get('spec', {}).get(k)!r} != "
                                 f"{spec.get(k)!r}): use a new --out")
        return old
    return {"schema": RENDER_SCHEMA, "spec": spec, "runs": []}


def render(cache: str | Path, split: str, seed: int, out: str | Path, *, n: int | None = None,
           positives: int | None = None, negatives: int | None = None, workers: int = 6,
           label_variant: str | None = None, negative_fraction: float | None = None,
           data_root: str | Path | None = None, fallback: str = "reserve", shard_size: int = SHARD_SIZE,
           min_free_gb: float = MIN_FREE_GB, max_index: int | None = None, size: int | None = None,
           frame_cap: bool = True, arms: "str | Sequence[str] | None" = None) -> dict[str, Any]:
    """Render a tile set (see the module docstring).  Returns the run summary (also in the manifest).
    *arms* (``"S,R"``; round 4g P3n, ruling 67): write both label arms' masks of every tile."""
    from .composite_dataset import GENERATOR_VERSION, LABEL_VARIANT, LABEL_VARIANTS, CompositeGenerator  # noqa: PLC0415

    if (n is None) == (positives is None and negatives is None):
        raise ValueError("give either n or positives / negatives")
    variant = str(LABEL_VARIANT if label_variant is None else label_variant)
    if variant not in LABEL_VARIANTS:
        raise ValueError(f"label variant must be one of {LABEL_VARIANTS}, got {label_variant!r}")
    arm_list = parse_arms(arms)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mode = "n" if n is not None else "counts"
    spec = {"cache": str(Path(cache).resolve()), "split": split, "seed": int(seed), "mode": mode,
            "n": n, "positives": positives, "negatives": negatives, "negative_fraction": negative_fraction,
            "label_variant": variant, "fallback": fallback,
            "shard_size": int(shard_size), "generator_version": GENERATOR_VERSION, "tile_jpeg_quality": JPEG_QUALITY,
            "size": size, "frame_cap": bool(frame_cap), "arms": list(arm_list) or None}
    manifest = _check_manifest(out, spec)
    # the parent's generator: class draws (cheap) and the generator manifest
    kw: dict[str, Any] = {"seed": int(seed), "label_variant": variant, "data_root": data_root,
                          "dual_labels": bool(arm_list)}
    if negative_fraction is not None:
        kw["negative_fraction"] = float(negative_fraction)
    if size is not None:
        kw["size"] = int(size)
    gen = CompositeGenerator(cache, split, **kw)
    manifest["generator"] = _json_safe(gen.manifest())
    rows = read_rows(out)
    need = {"positive": int(positives or 0), "negative": int(negatives or 0)}
    limit = max_index if max_index is not None else (
        int(n) if n is not None else 50 * (need["positive"] + need["negative"]) + shard_size)
    args = (str(cache), split, int(seed), variant, negative_fraction,
            str(data_root) if data_root else None, str(out), fallback, int(shard_size), size, arm_list)
    pool = None
    if workers > 1:
        import multiprocessing as mp  # noqa: PLC0415
        pool = mp.get_context("spawn").Pool(int(workers), initializer=_init, initargs=args)
    else:
        _init(*args)
    t_start = time.time()
    touched: set[int] = set()
    stop = None
    cap_run: dict[str, Any] | None = None
    ms: list[float] = []
    try:
        shard = 0
        while shard * shard_size < limit:
            lo, hi = shard * shard_size, min((shard + 1) * shard_size, limit)
            if mode == "counts":
                emitted = Counter()
                for i, r in rows.items():
                    if i < lo and not r.get("skipped"):
                        emitted["positive" if r["kind"] == "positive" else "negative"] += 1
                left = {k: need[k] - emitted[k] for k in need}
                if all(v <= 0 for v in left.values()):
                    break
                plan: list[int] = []
                for i in range(lo, hi):
                    cls = "positive" if gen.kind_of(i, 0) == "positive" else "negative"
                    if left[cls] > 0:
                        plan.append(i)
                        left[cls] -= 1
            else:
                plan = list(range(lo, hi))
            todo = [i for i in plan if not _done(out, rows, i)]
            if todo:
                free = free_gb(out)
                if free < min_free_gb:
                    stop = f"free disk {free:.2f} GB < {min_free_gb} GB before shard {shard}"
                    logger.error("render stopped: %s", stop)
                    break
                d = shard_dir(out, shard)
                d.mkdir(parents=True, exist_ok=True)
                tasks = [_resume_task(rows, i) for i in todo]
                results: Iterable[dict[str, Any]] = (pool.imap(_render_task, tasks, chunksize=2) if pool is not None
                                                     else map(_render_task, tasks))
                with open(d / "features.jsonl", "a") as fh:
                    for r in results:
                        fh.write(json.dumps(r, separators=(",", ":")) + "\n")
                        fh.flush()
                        rows[int(r["index"])] = r
                        touched.add(int(r["index"]))
                        ms.append(float(r.get("ms", 0.0)))
                logger.info("shard %d: %d indices, %.0f s so far", shard, len(todo), time.time() - t_start)
            shard += 1
        if frame_cap and stop is None:
            cap_run = _frame_cap_stage(gen, pool, out, rows, mode, need, limit, n, ms, min_free_gb, touched)
            stop = cap_run.pop("stopped")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    wall = time.time() - t_start
    # the indices this run rendered, by their final row: a frame-cap re-render counts once (its passes' own
    # render calls are under "frame_cap"), so tiles_per_hour is the run's output rate
    rendered = sum(1 for i in touched if not rows[i].get("skipped"))
    skipped = len(touched) - rendered
    final = Counter()
    for r in rows.values():
        final["skipped" if r.get("skipped") else ("positive" if r["kind"] == "positive" else "negative")] += 1
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start)), "workers": int(workers),
           "rendered": rendered, "skipped": skipped, "wall_s": round(wall, 1),
           "tiles_per_hour": round(3600.0 * rendered / wall, 1) if wall > 0 and rendered else None,
           "ms_median": round(float(np.median(ms)), 1) if ms else None,
           "ms_p90": round(float(np.percentile(ms, 90)), 1) if ms else None,
           "stopped": stop, "totals": dict(final), "frame_cap": cap_run}
    manifest["runs"].append(run)
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(_json_safe(manifest), indent=1))
    os.replace(tmp, out / MANIFEST)
    return run


def _frame_cap_stage(gen: Any, pool: Any, out: Path, rows: dict[int, dict[str, Any]], mode: str,
                     need: dict[str, int], limit: int, n: int | None, ms: list[float], min_free_gb: float,
                     touched: set[int]) -> dict[str, Any]:
    """Round 4g P3h (ruling 21): the frame-cap passes after the shards (see the module docstring)."""
    from .composite_dataset import BGX_SOURCE_CAP_SHARE, FRAME_CAP_SHARE, frame_cap_pass  # noqa: PLC0415

    groups = gen.capped_groups() if hasattr(gen, "capped_groups") else {}

    def positives() -> list[tuple[int, str]]:
        return [(i, str(r["meta"]["background"])) for i, r in rows.items()
                if not r.get("skipped") and r.get("kind") == "positive" and (n is None or i < int(n))]

    n_target = int(need["positive"]) if mode == "counts" else len(positives())
    info: dict[str, Any] = {"share": FRAME_CAP_SHARE, "bgx_source_share": BGX_SOURCE_CAP_SHARE, "cap": None,
                            "passes": 0, "rerendered": 0, "filled": 0,
                            "over_left": 0, "closed": 0, "rendered": 0, "skipped": 0, "stopped": None}
    nxt = max(rows) + 1 if rows else 0
    for p in range(1, CAP_PASSES + 1):
        pos = positives()
        over, closed, cap = frame_cap_pass(pos, n_target, groups=groups)
        info.update(cap=cap, closed=len(closed), over_left=len(over))
        tasks = [(i, sorted(closed), p) for i in over]
        if mode == "counts":
            fill = []
            want = max(0, n_target - len(pos))  # positives lost to skips so far
            while len(fill) < want and nxt < 10 * (limit + n_target):
                if gen.kind_of(nxt, 0) == "positive":
                    fill.append(nxt)
                nxt += 1
            tasks += [(i, sorted(closed), p) for i in fill]
            info["filled"] += len(fill)
        if not tasks:
            break
        free = free_gb(out)
        if free < min_free_gb:
            info["stopped"] = f"free disk {free:.2f} GB < {min_free_gb} GB before frame-cap pass {p}"
            logger.error("render stopped: %s", info["stopped"])
            break
        info["passes"] = p
        info["rerendered"] += len(over)
        results: Iterable[dict[str, Any]] = (pool.imap(_render_task, tasks, chunksize=1) if pool is not None
                                             else map(_render_task, tasks))
        handles: dict[int, Any] = {}
        try:
            for r in results:
                sh = int(r["shard"])
                if sh not in handles:
                    d = shard_dir(out, sh)
                    d.mkdir(parents=True, exist_ok=True)
                    handles[sh] = open(d / "features.jsonl", "a")
                handles[sh].write(json.dumps(r, separators=(",", ":")) + "\n")
                handles[sh].flush()
                rows[int(r["index"])] = r
                touched.add(int(r["index"]))
                ms.append(float(r.get("ms", 0.0)))
                info["skipped" if r.get("skipped") else "rendered"] += 1
        finally:
            for fh in handles.values():
                fh.close()
        logger.info("frame cap pass %d: cap %d, %d over, %d closed frames", p, cap, len(over), len(closed))
    else:
        over, closed, cap = frame_cap_pass(positives(), n_target, groups=groups)
        info.update(over_left=len(over), closed=len(closed))
    return info


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="composite cache directory (composite_dataset build / derive)")
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="render directory (one cache / split / seed / label variant)")
    p.add_argument("--n", type=int, default=None, help="render indices 0 .. N-1")
    p.add_argument("--positives", type=int, default=None, help="class quota mode: positives")
    p.add_argument("--negatives", type=int, default=None, help="class quota mode: negatives")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--label-variant", choices=("S", "R"), default=None,
                   help="label variant (round 4g P3m, ruling 58; default: the generator's LABEL_VARIANT)")
    p.add_argument("--arms", default=None,
                   help="S,R: write both label arms' masks of every tile (masks_S/, masks_R/; round 4g P3n, ruling 67)")
    p.add_argument("--negative-fraction", type=float, default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--fallback", choices=("reserve", "none"), default="reserve")
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    p.add_argument("--no-frame-cap", action="store_true", help="skip the frame-cap passes (ruling 21)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = _parser().parse_args(argv)
    if a.n is None and a.positives is None and a.negatives is None:
        raise SystemExit("give --n or --positives / --negatives")
    run = render(a.cache, a.split, a.seed, a.out, n=a.n, positives=a.positives, negatives=a.negatives,
                 workers=a.workers, label_variant=a.label_variant, negative_fraction=a.negative_fraction,
                 data_root=a.data_root,
                 fallback=a.fallback, shard_size=a.shard_size, min_free_gb=a.min_free_gb,
                 frame_cap=not a.no_frame_cap, arms=a.arms)
    print(json.dumps(run, indent=1))
    return 3 if run["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
