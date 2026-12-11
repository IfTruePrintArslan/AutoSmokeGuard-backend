"""Round 4g phase bgx (P3n): screened expansion backgrounds into a composite cache.

The staging folder (``datasets/bg_expand_v1``: ``frames/<source_id>/<frame_id>.jpg`` and ``manifest_bgx.jsonl``)
holds real road frames that no generator reads.  Independent screeners graded every frame under an id-only screen
(``g_0000`` ...; the builder's key maps each id to its frame).  This module makes the frames a screener marked
``clean`` usable as composite backgrounds, and nothing else:

1. **screen** (:func:`load_screen`) -- every verdict file is read; a frame is kept only when every verdict it has
   is ``clean``.  ``doubtful``, ``smoke``, any other word and an id no verdict names are dropped (with the reason);
2. **manifest guard** (:func:`guard_frames`) -- a kept frame must be a ``frame`` row of the staging manifest under
   the key's id and path, its file on disk must hash to the sha256 the key and the manifest record, and its sha256,
   path and identity fields (ids, URLs, channel, source) must not hit the evaluation exclusion list
   (:class:`~.composite_dataset.ExclusionList`: sha256, source / item ids, URL ids, paths).  Any hit raises
   :class:`~.finetune_data.ContaminationError` and nothing is written;
3. **deployment scale** -- the staged frames are 1-15 MP photographs; the product sees 854x480 video and the
   generator's crop geometry (crop upscale, box share) is matched to it, so each kept frame is written once as a
   copy BGX_FRAME_H rows high (``frames_480/``, INTER_AREA, JPEG q95).  The row's ``sha256`` / ``rel`` are the copy's,
   ``src_sha256`` / ``src_rel`` the original's (both are exclusion-checked, here and by the generator);
4. **annotations** as the cache's other frames have them -- the product detector's vehicles on the enhanced frame,
   people (never a plume over a person), the view probe's ``p_view`` (a source only at VIEW_MIN_P), per-frame
   curation (grayscale / sepia / dark / overlay frames out), per-source static statistics (on-board: an ego line
   under which no plume reaches, a static-overlay or dashboard source out) and the camera's own vehicle flagged
   (:func:`~.composite_dataset.flag_ego_detections`);
5. **split by source** -- a row's group is ``bg:bgx:<source_id>`` (one KartaView sequence / one recording), and its
   split the cache's seeded group hash (:func:`~.composite_dataset._split_of`): train and val never share a source.
   The staging manifest's finer ``group`` (source + 300 s window, for the merged dashcam recording) is kept as
   ``bgx_group`` but never splits a source;
6. **write** -- the bgx rows replace any earlier bgx rows of ``backgrounds.jsonl`` (the file before the first
   integration is kept as ``backgrounds.pre_bgx.jsonl``; the non-bgx rows must still equal it), ``bgx_backgrounds.jsonl``
   holds the bgx rows alone, ``bgx_screen.json`` the kept keys (the generator refuses a bgx row it does not list:
   :func:`~.composite_dataset.load_bgx_screen`), ``bgx_integration.json`` the counts and input hashes, and the cache
   manifest a ``bgx`` block.

``feasibility`` then runs the cache's plume feasibility screen for the bgx keys only (the rows of every other frame
are kept).  CLI (run with ``python -I``: the staged files are downloaded data)::

    python -m mlcore.training.composite_bgx integrate --cache DIR --map KEY.json --verdicts V1.json [V2.json ...]
    python -m mlcore.training.composite_bgx feasibility --cache DIR [--workers 8]
    python -m mlcore.training.composite_bgx status --cache DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import composite_dataset as C
from .finetune_data import ContaminationError, sha256_file

logger = logging.getLogger("asg.ml")

INTEGRATION_SCHEMA = "asg.bgx_integration/1"
INTEGRATION_FILE = "bgx_integration.json"
BGX_ROWS_FILE = "bgx_backgrounds.jsonl"
BACKUP_FILE = "backgrounds.pre_bgx.jsonl"
MANIFEST_BACKUP_FILE = "cache_manifest.pre_bgx.json"
#: Rows of a kept frame's deployment-scale copy (the real footage is 854x480).
BGX_FRAME_H = 480
BGX_JPEG_QUALITY = 95
CLEAN = "clean"
VERDICTS = ("clean", "doubtful", "smoke")

DetectFn = Callable[[np.ndarray], list]
ViewFn = Callable[[np.ndarray, Sequence[Mapping[str, Any]]], list]


# --------------------------------------------------------------------------- #
# 1. screen
# --------------------------------------------------------------------------- #

def _verdict_items(data: Any) -> Iterable[tuple[str, str]]:
    """``(id, verdict)`` of a verdict file: ``{"items": {id: {"verdict": v} | v}}``, ``{id: ...}`` or a list of
    ``{"id": id, "verdict": v}``."""
    items = data.get("items", data) if isinstance(data, dict) else data
    if isinstance(items, dict):
        for k, v in items.items():
            if k in ("grader", "schema", "what", "rubric"):
                continue
            yield str(k), str(v.get("verdict") if isinstance(v, dict) else v)
    elif isinstance(items, list):
        for v in items:
            if isinstance(v, dict) and "id" in v:
                yield str(v["id"]), str(v.get("verdict"))
    else:
        raise ValueError("unrecognised verdict file layout")


def load_screen(verdict_paths: Sequence[str | Path], screen_ids: Iterable[str]) -> dict[str, Any]:
    """The screen's decision for every id of the key (*screen_ids*): ``{"kept": [ids], "dropped": {id: reason},
    "verdicts": Counter, "coverage": n, "unknown_ids": [...], "files": {name: sha256}}``.  An id is kept only when it
    has at least one verdict and every verdict it has is ``clean`` (case and surrounding space ignored)."""
    ids = sorted(set(str(i) for i in screen_ids))
    known = set(ids)
    seen: dict[str, list[str]] = {}
    files: dict[str, str] = {}
    unknown: set[str] = set()
    for p in verdict_paths:
        p = Path(p)
        files[p.name] = sha256_file(p)
        for sid, verdict in _verdict_items(json.loads(p.read_text())):
            if sid not in known:
                unknown.add(sid)
                continue
            seen.setdefault(sid, []).append(verdict.strip().lower())
    kept, dropped = [], {}
    counts: Counter = Counter()
    for sid in ids:
        vs = seen.get(sid)
        if not vs:
            dropped[sid] = "missing"
            counts["missing"] += 1
            continue
        for v in vs:
            counts[v if v in VERDICTS else "other"] += 1
        if all(v == CLEAN for v in vs):
            kept.append(sid)
        else:
            bad = sorted({v for v in vs if v != CLEAN})
            dropped[sid] = "+".join(v if v in VERDICTS else f"other:{v}" for v in bad)
    return {"kept": kept, "dropped": dropped, "verdicts": dict(sorted(counts.items())),
            "coverage": len([i for i in ids if i in seen]), "ids": len(ids), "unknown_ids": sorted(unknown),
            "files": files}


# --------------------------------------------------------------------------- #
# 2. manifest guard
# --------------------------------------------------------------------------- #

def staging_rows(data_root: Path) -> dict[str, dict[str, Any]]:
    """The staging manifest's frame rows by id."""
    path = Path(data_root) / C.BGX_STAGING / C.BGX_MANIFEST
    out: dict[str, dict[str, Any]] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") == "frame":
                if str(r["id"]) in out:
                    raise ValueError(f"{path}: frame id {r['id']} twice")
                out[str(r["id"])] = r
    return out


def guard_frames(kept: Sequence[str], key: Mapping[str, Mapping[str, Any]], rows: Mapping[str, Mapping[str, Any]],
                 data_root: Path, exclusion: C.ExclusionList) -> list[dict[str, Any]]:
    """The kept frames, checked (see the module docstring, step 2): ``[{screen_id, id, source_id, rel, sha256,
    manifest row}]``.  A frame that breaks the manifest guard or hits the exclusion list raises; nothing is written."""
    out, problems, hits = [], [], []
    for sid in kept:
        k = key.get(sid)
        if k is None:
            problems.append(f"{sid}: not in the key")
            continue
        r = rows.get(str(k["id"]))
        if r is None:
            problems.append(f"{sid}: {k['id']} is not a frame of the staging manifest")
            continue
        rel = f"{C.BGX_STAGING}/{r['file']}"
        if rel != str(k["rel"]) or str(r.get("source_id")) != str(k.get("source_id")):
            problems.append(f"{sid}: the key's path / source ({k['rel']}, {k.get('source_id')}) is not the "
                            f"manifest's ({rel}, {r.get('source_id')})")
            continue
        if str(r.get("sha256")) != str(k.get("sha256")):
            problems.append(f"{sid}: the key's sha256 is not the manifest's")
            continue
        path = Path(data_root) / rel
        if not path.is_file():
            problems.append(f"{sid}: {rel} missing")
            continue
        sha = sha256_file(path)
        if sha != str(r["sha256"]):
            problems.append(f"{sid}: {rel} changed since it was screened (sha256)")
            continue
        fields = C.bgx_identity_fields(r) + (path.name,)
        why = exclusion.hits(sha256=[sha], fields=fields, rel=rel)
        if why:
            hits.append(f"{sid} {k['id']} ({', '.join(sorted(set(why)))})")
            continue
        out.append({"screen_id": sid, "id": str(r["id"]), "source_id": str(r["source_id"]), "rel": rel,
                    "sha256": sha, "row": dict(r), "fields": list(fields)})
    if hits:
        raise ContaminationError(f"{len(hits)} screened bgx frame(s) are on the evaluation exclusion list: {hits[:20]}")
    if problems:
        raise ValueError(f"{len(problems)} screened bgx frame(s) fail the manifest guard: {problems[:20]}")
    return out


# --------------------------------------------------------------------------- #
# 3-4. deployment-scale copies and annotations
# --------------------------------------------------------------------------- #

def deployment_copy(src: Path, dst: Path, height: int = BGX_FRAME_H) -> tuple[np.ndarray, str]:
    """Write *src* as a *height*-row JPEG (never upscaled) at *dst* unless an identical copy is there; returns the
    copy as read back and its sha256."""
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"{src} unreadable")
    h, w = img.shape[:2]
    if h > height:
        img = cv2.resize(img, (max(1, int(round(w * height / float(h)))), int(height)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), BGX_JPEG_QUALITY])
    if not ok:
        raise OSError(f"could not encode {dst}")
    data = buf.tobytes()
    sha = hashlib.sha256(data).hexdigest()
    if not (dst.is_file() and sha256_file(dst) == sha):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    back = cv2.imread(str(dst), cv2.IMREAD_COLOR)
    if back is None:
        raise OSError(f"{dst} unreadable after writing")
    return back, sha


def _frame_key(r: Mapping[str, Any]) -> str:
    return f"{C.BGX_DATASET}:{r['source_id']}/{Path(str(r['file'])).name}"


def annotate_frames(frames: Sequence[Mapping[str, Any]], data_root: Path, *, detect_fn: DetectFn,
                    person_fn: DetectFn, view_fn: ViewFn | None, height: int = BGX_FRAME_H,
                    progress_every: int = 250) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Background rows of the guarded *frames* (deployment copies written), and ``{key: reason}`` of the frames
    curation drops.  The source-level steps (static statistics, ego flags, split) are :func:`finish_rows`'."""
    rows, dropped = [], {}
    t0 = time.time()
    for n, f in enumerate(frames, 1):
        r = f["row"]
        key = _frame_key(r)
        rel = f"{C.BGX_STAGING}/{C.BGX_FRAMES}/{r['source_id']}/{Path(str(r['file'])).name}"
        img, sha = deployment_copy(Path(data_root) / f["rel"], Path(data_root) / rel, height)
        why = C.frame_curation_reason(C.frame_curation_stats(img))
        if why:
            dropped[key] = f"curation:{why}"
            continue
        dets = [dict(d) for d in detect_fn(img)]
        if view_fn is not None and dets:
            for d, p in zip(dets, view_fn(img, [d["bbox"] for d in dets])):
                d["p_view"] = [float(v) for v in p]
        people = [[int(p["bbox"][k]) for k in ("x", "y", "w", "h")] for p in person_fn(img)]
        rows.append({"key": key, "dataset": C.BGX_DATASET, "rel": rel,
                     "group": f"bg:{C.BGX_DATASET}:{r['source_id']}", "sha256": sha,
                     "shape": [int(img.shape[0]), int(img.shape[1])], "detections": dets, "n_eligible": 0,
                     "fields": list(f["fields"]), "people": people,
                     "src_rel": f["rel"], "src_sha256": f["sha256"], "src_shape": [int(r["height"]), int(r["width"])],
                     "screen_id": f["screen_id"], "bgx_group": str(r.get("group") or ""),
                     "region": r.get("region"), "time_of_day": r.get("time_of_day")})
        if progress_every and n % progress_every == 0:
            logger.info("bgx: %d / %d frames annotated, %.0f s", n, len(frames), time.time() - t0)
    return rows, dropped


def finish_rows(rows: list[dict[str, Any]], data_root: Path, curation_drops: Mapping[str, str] | None = None,
                ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Per source, as :func:`~.composite_dataset.curate_backgrounds` does: a source with OVERLAY_GROUP_SHARE of its
    frames flagged ``overlay`` is a broadcast (dropped), static statistics (an ego line, or the source dropped as a
    static overlay / dashboard); then the camera's own vehicle flagged, eligible vehicles counted, the split.
    *curation_drops*: :func:`annotate_frames`' per-frame drops (``{key: "curation:<why>"}``).  Returns ``(rows kept,
    {key: reason} dropped, {group: stats})``."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    flagged: Counter = Counter()
    total: Counter = Counter(r["group"] for r in rows)
    for k, why in (curation_drops or {}).items():
        g = f"bg:{C.BGX_DATASET}:{k.split(':', 1)[1].split('/', 1)[0]}"
        total[g] += 1
        flagged[g] += int(why == "curation:overlay")
    kept, dropped, stats = [], {}, {}
    for g, grows in sorted(by_group.items()):
        smalls = []
        for r in grows:
            im = cv2.imread(str(Path(data_root) / r["rel"]), cv2.IMREAD_COLOR)
            if im is not None:
                smalls.append(C._static_small(im))
        st = C.static_stats(smalls)
        why = ("broadcast_overlay" if flagged[g] >= max(2, C.OVERLAY_GROUP_SHARE * total[g]) else None) \
            or C.static_reason(st)
        stats[g] = {"frames": len(grows), "stats": st, "excluded": why}
        if why:
            for r in grows:
                dropped[r["key"]] = f"source:{why}"
            continue
        for r in grows:
            if st is not None and st["ego_share"] >= C.EGO_MIN_SHARE:
                r["ego_line"] = round(float(st["ego_line"]), 4)
            r["split"] = C._split_of("bg", g)
            kept.append(r)
    C.flag_ego_detections(kept)
    for r in kept:
        r["n_eligible"] = len(C.eligible_vehicles(r["detections"], r["shape"], roi=False))
    return sorted(kept, key=lambda r: r["key"]), dropped, stats


# --------------------------------------------------------------------------- #
# 6. write
# --------------------------------------------------------------------------- #

def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def merge_rows(cache_dir: Path, bgx_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Replace the bgx rows of ``backgrounds.jsonl`` with *bgx_rows* (see the module docstring, step 6)."""
    cache_dir = Path(cache_dir)
    bg_path, backup = cache_dir / "backgrounds.jsonl", cache_dir / BACKUP_FILE
    current = C._read_jsonl(bg_path)
    base = [r for r in current if r.get("dataset") != C.BGX_DATASET]
    if backup.is_file():
        before = C._read_jsonl(backup)
        if [json.dumps(r, sort_keys=True) for r in before] != [json.dumps(r, sort_keys=True) for r in base]:
            raise ValueError(f"{bg_path}: its non-bgx rows are no longer {BACKUP_FILE}'s -- the cache changed since "
                             "the first bgx integration; re-derive it or move the backup aside deliberately")
    else:
        if len(base) != len(current):
            raise ValueError(f"{bg_path} holds bgx rows but no {BACKUP_FILE}")
        shutil.copyfile(bg_path, backup)
        if not (cache_dir / MANIFEST_BACKUP_FILE).is_file():
            shutil.copyfile(cache_dir / "cache_manifest.json", cache_dir / MANIFEST_BACKUP_FILE)
    keys = [r["key"] for r in bgx_rows]
    if len(set(keys)) != len(keys) or set(keys) & {r["key"] for r in base}:
        raise ValueError("bgx row keys repeat or collide with the cache's keys")
    _write_jsonl(cache_dir / BGX_ROWS_FILE, bgx_rows)
    _write_jsonl(bg_path, list(base) + list(bgx_rows))
    return {"base_rows": len(base), "bgx_rows": len(bgx_rows), "backup": BACKUP_FILE,
            "backup_sha256": sha256_file(backup), "backgrounds_sha256": sha256_file(bg_path)}


def integrate(cache_dir: str | Path, verdict_paths: Sequence[str | Path], map_path: str | Path, *,
              data_root: str | Path | None = None, exclude: str | Path | None = None,
              detect_fn: DetectFn | None = None, person_fn: DetectFn | None = None, view_fn: ViewFn | None = None,
              device: str | None = None, allow_missing: bool = False) -> dict[str, Any]:
    """Steps 1-6 of the module docstring.  Returns the integration record (also ``bgx_integration.json``)."""
    cache_dir = Path(cache_dir)
    manifest = C.load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or C.DEFAULT_DATA_ROOT))
    exclusion = C.ExclusionList.from_dict(manifest["exclusion"])
    extra = exclude or os.environ.get(C.EXCLUDE_ENV)
    if not extra:
        raise ContaminationError(f"no evaluation exclusion list: pass --exclude or set {C.EXCLUDE_ENV}")
    exclusion = exclusion.union(C.ExclusionList.load(extra, root))
    key_doc = json.loads(Path(map_path).read_text())
    key = {str(k): v for k, v in key_doc["items"].items()}
    if int(key_doc.get("n", len(key))) != len(key):
        raise ValueError(f"{map_path}: n {key_doc.get('n')} but {len(key)} items")
    screen = load_screen(verdict_paths, key)
    if screen["unknown_ids"]:
        raise ValueError(f"verdicts name ids the key does not hold: {screen['unknown_ids'][:20]}")
    if screen["coverage"] < screen["ids"] and not allow_missing:
        raise ValueError(f"the verdicts cover {screen['coverage']} of {screen['ids']} ids (pass allow_missing to drop "
                         "the rest)")
    frames = guard_frames(screen["kept"], key, staging_rows(root), root, exclusion)
    logger.info("bgx: %d of %d screened frames kept by the screen and the manifest guard", len(frames), len(key))
    if detect_fn is None:
        detect_fn = C._product_detect_fn(device)
    if person_fn is None:
        person_fn = C._product_person_fn(device)
    if view_fn is None:
        # on the CPU, as the cache's own frames were probed (the probe is a linear head on backbone statistics)
        view_fn = C.VehicleViewProbe(cache_dir / C.VEHICLE_PROBE_FILE, "cpu")
    rows, cur_drops = annotate_frames(frames, root, detect_fn=detect_fn, person_fn=person_fn, view_fn=view_fn)
    rows, src_drops, group_stats = finish_rows(rows, root, cur_drops)
    # the rows as the generator will check them (sha256 of copy and original, both paths, manifest fields now)
    fresh = C.current_identity_fields(root)
    late = [h for h in (C._row_hit(exclusion, r, fresh) for r in rows) if h]
    if late:
        raise ContaminationError(f"{len(late)} bgx row(s) hit the exclusion list: {late[:20]}")
    merged = merge_rows(cache_dir, rows)
    kept_keys = {r["key"]: {"src_sha256": r["src_sha256"], "screen_id": r["screen_id"], "src_rel": r["src_rel"]}
                 for r in rows}
    screen_doc = {"schema": C.BGX_SCREEN_SCHEMA,
                  "what": "bgx frames a screener marked clean (every verdict 'clean'), that passed the manifest guard "
                          "and the cache's curation; the generator refuses any other bgx row.",
                  "kept": kept_keys}
    _write_json(cache_dir / C.BGX_SCREEN_FILE, screen_doc)
    split_counts = Counter(r["split"] for r in rows)
    usable = Counter(r["split"] for r in rows if r["n_eligible"])
    sources = {s: len({r["group"] for r in rows if r["split"] == s}) for s in ("train", "val")}
    record = {
        "schema": INTEGRATION_SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generator_version": C.GENERATOR_VERSION, "staging": C.BGX_STAGING,
        "inputs": {"verdicts": screen["files"], "map": {"file": Path(map_path).name, "sha256": sha256_file(map_path)},
                   "manifest_sha256": sha256_file(root / C.BGX_STAGING / C.BGX_MANIFEST),
                   "exclusion": exclusion.provenance},
        "screen": {k: screen[k] for k in ("ids", "coverage", "verdicts")},
        "counts": {"screened": len(key), "screen_kept": len(screen["kept"]),
                   "screen_dropped": dict(Counter(v.split(":")[0] for v in screen["dropped"].values())),
                   "guard_kept": len(frames), "curation_dropped": dict(Counter(cur_drops.values())),
                   "source_dropped": dict(Counter(src_drops.values())), "rows": len(rows),
                   "splits": dict(split_counts), "usable_by_split": dict(usable), "sources_by_split": sources,
                   "people_frames": sum(1 for r in rows if r["people"]),
                   "ego_lines": sum(1 for r in rows if "ego_line" in r),
                   "source_views": dict(Counter(C.source_view(d, r["shape"]) or "none"
                                                for r in rows for d in r["detections"] if not d.get("ego")))},
        "dropped": {"screen": screen["dropped"], "curation": cur_drops, "source": src_drops},
        "sources": {g: {k: v for k, v in st.items()} for g, st in group_stats.items()},
        "frame_height": BGX_FRAME_H, "split_rule": "seeded hash of bg:bgx:<source_id> (cache SPLIT_SEED)",
        "write": merged,
        "screen_file_sha256": sha256_file(cache_dir / C.BGX_SCREEN_FILE),
    }
    _write_json(cache_dir / INTEGRATION_FILE, record)
    manifest["bgx"] = {"integration": INTEGRATION_FILE, "integration_sha256": sha256_file(cache_dir / INTEGRATION_FILE),
                       "rows": len(rows), "splits": dict(split_counts), "generator_version": C.GENERATOR_VERSION}
    _write_json(cache_dir / "cache_manifest.json", manifest)
    return record


def bgx_keys(cache_dir: str | Path) -> list[str]:
    """The bgx row keys of a cache (``bgx_backgrounds.jsonl``)."""
    return [r["key"] for r in C._iter_jsonl(Path(cache_dir) / BGX_ROWS_FILE)]


def status(cache_dir: str | Path) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    rec = json.loads((cache_dir / INTEGRATION_FILE).read_text()) if (cache_dir / INTEGRATION_FILE).is_file() else None
    feas = Counter()
    keys = set(bgx_keys(cache_dir)) if (cache_dir / BGX_ROWS_FILE).is_file() else set()
    for r in C._iter_jsonl(cache_dir / C.FEASIBILITY_FILE):
        if r.get("key") in keys and r.get("rule") == C.FEASIBILITY_RULE:
            for ok, _t in r["bins"].values():
                feas["feasible" if ok else "infeasible"] += 1
    return {"integrated": rec is not None, "counts": (rec or {}).get("counts"),
            "bgx_feasibility_cells": dict(feas), "bgx_rows": len(keys)}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m mlcore.training.composite_bgx", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("integrate", help="screen, guard, annotate and merge the bgx frames into the cache")
    i.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    i.add_argument("--map", required=True, help="the screen's builder key (screen id -> frame)")
    i.add_argument("--verdicts", nargs="+", required=True, help="the screeners' verdict files")
    i.add_argument("--data-root", default=None)
    i.add_argument("--exclude", default=None, help=f"evaluation exclusion list (default ${C.EXCLUDE_ENV})")
    i.add_argument("--device", default=None)
    i.add_argument("--allow-missing", action="store_true", help="drop ids no verdict names instead of refusing")
    f = sub.add_parser("feasibility", help="the plume feasibility screen of the bgx source vehicles only")
    f.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    f.add_argument("--data-root", default=None)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--tries", type=int, default=C.FEASIBILITY_TRIES)
    s = sub.add_parser("status")
    s.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = _parser().parse_args(argv)
    if a.cmd == "integrate":
        rec = integrate(a.cache, a.verdicts, a.map, data_root=a.data_root, exclude=a.exclude, device=a.device,
                        allow_missing=a.allow_missing)
        print(json.dumps(rec["counts"], indent=1))
        return 0
    if a.cmd == "feasibility":
        res = C.annotate_feasibility(a.cache, ("train", "val"), workers=a.workers, tries=a.tries,
                                     data_root=a.data_root, keys=bgx_keys(a.cache))
        print(json.dumps(res, indent=1))
        return 0
    print(json.dumps(status(a.cache), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
