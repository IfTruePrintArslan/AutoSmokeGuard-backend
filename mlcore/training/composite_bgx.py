"""Round 4g phase bgx (P3n): screened expansion backgrounds into a composite cache.

The staging folder (``datasets/bg_expand_v1``: ``frames/<source_id>/<frame_id>.jpg`` and ``manifest_bgx.jsonl``)
holds real road frames that no generator reads.  Independent screeners graded every frame under an id-only screen
(``g_0000`` ...; the builder's key maps each id to its frame).  This module makes the frames a screener marked
``clean`` usable as composite backgrounds, and nothing else:

1. **screen** (:func:`load_screen`) -- every verdict file is read; a frame is kept only when every verdict it has
   is ``clean``.  ``doubtful``, ``smoke``, any other word and an id no verdict names are dropped (with the reason).
   Ruling 70 (as ruling 59 for the cache's own frames): a source with any ``smoke`` frame is dropped whole, its clean
   frames too (:func:`smoke_drops`); a source whose only flags were ``doubtful`` keeps its clean frames.  Ruling 74:
   a merged recording staged in 300 s windows (WINDOWED_FLAG) counts each window as a source, and a smoke window
   drops its neighbours too (a window edge can cut through a drive);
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
are kept; rows of bgx keys no longer in the cache are removed).

**Vehicle views** (ruling 72).  The cache's sources carry by-eye view labels; bgx has only the view probe, which passes
few of its vehicles.  ``viewsheets`` puts every bgx vehicle that could be a rear source on id-only sheets for graders
(:func:`view_candidates`: not the camera's own, eligible, the source geometry of :func:`~.composite_dataset.source_room`,
the probe's most likely class ``r`` -- its threshold not applied -- and at least one feasible box-share cell when
taken as a rear source, :func:`rear_feasible`); ``views`` reads the graders' answers and writes them as by-eye labels
(``vehicle_view_labels.jsonl`` rows, with the box so a re-integration re-applies them: :func:`apply_view_labels`;
``view_label_review_bgx.json`` in the format of the cache's earlier view reviews): ``rear`` at conf >= 2 from every
answer is ``r``, ``front`` is ``f``, anything else ``u`` (never a source).  It then re-runs the bgx feasibility screen
and reports the source frames per split.

CLI (run with ``python -I``: the staged files are downloaded data)::

    python -m mlcore.training.composite_bgx integrate --cache DIR --map KEY.json --verdicts V1.json [V2.json ...]
    python -m mlcore.training.composite_bgx feasibility --cache DIR [--workers 8]
    python -m mlcore.training.composite_bgx viewsheets --cache DIR --sheets OUT --key KEY.json [--workers 8]
    python -m mlcore.training.composite_bgx views --cache DIR --key KEY.json --verdicts A1.json [...] [--workers 8]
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
#: Ruling 77: frames dropped by hand after a later look (``{"frames": {key: {"reason", "by"}}}``), kept in the cache
#: so that every later integration drops them too (:func:`add_frame_drops`, :func:`integrate`).
FRAME_DROPS_FILE = "bgx_frame_drops.json"
FRAME_DROPS_SCHEMA = "asg.bgx_frame_drops/1"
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


def smoke_sources(screen: Mapping[str, Any], key: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Ruling 70: the sources (``source_id``) with at least one ``smoke`` verdict."""
    return sorted({str(key[sid]["source_id"]) for sid, why in screen["dropped"].items()
                   if "smoke" in str(why).split("+")})


#: Ruling 74: staging frames with this flag come from one merged recording of many drives, staged in 300 s windows
#: (``segment``); the window is the source, and a smoke window drops the windows within WINDOW_NEIGHBOURS of it.
WINDOWED_FLAG = "groups_are_300s_windows"
WINDOW_NEIGHBOURS = 1


def smoke_drops(screen: Mapping[str, Any], key: Mapping[str, Mapping[str, Any]],
                staging: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
    """Rulings 70 / 74: ``({screen id: reason}, summary)`` of the screen-kept frames dropped for a smoke frame of their
    source (``smoke_source``) or of their window or a neighbouring one (``smoke_window``)."""
    whole: set[str] = set()
    windows: dict[str, set[int]] = {}
    for sid, why in screen["dropped"].items():
        if "smoke" not in str(why).split("+"):
            continue
        src, r = str(key[sid]["source_id"]), staging.get(str(key[sid]["id"])) or {}
        if WINDOWED_FLAG in (r.get("flags") or []) and r.get("segment") is not None:
            windows.setdefault(src, set()).add(int(r["segment"]))
        else:
            whole.add(src)
    out: dict[str, str] = {}
    dropped_windows: dict[str, set[int]] = {}
    for sid in screen["kept"]:
        src = str(key[sid]["source_id"])
        if src in whole:
            out[sid] = "smoke_source"
        elif src in windows:
            seg = (staging.get(str(key[sid]["id"])) or {}).get("segment")
            if seg is None or any(abs(int(seg) - w) <= WINDOW_NEIGHBOURS for w in windows[src]):
                out[sid] = "smoke_window"
                dropped_windows.setdefault(src, set()).add(-1 if seg is None else int(seg))
    summary = {"smoke_sources": sorted(whole),
               "smoke_windows": {s_: sorted(v) for s_, v in sorted(windows.items())},
               "windows_dropped": {s_: sorted(v) for s_, v in sorted(dropped_windows.items())}}
    return out, summary


# --------------------------------------------------------------------------- #
# 2. manifest guard
# --------------------------------------------------------------------------- #

def load_frame_drops(cache_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Ruling 77: ``{bgx key: {"reason", "by"}}`` of FRAME_DROPS_FILE (empty when there is none)."""
    path = Path(cache_dir) / FRAME_DROPS_FILE
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    if doc.get("schema") != FRAME_DROPS_SCHEMA:
        raise ValueError(f"{path}: not a bgx frame-drop file")
    return {str(k): dict(v) for k, v in doc.get("frames", {}).items()}


def add_frame_drops(cache_dir: str | Path, keys: Sequence[str], reason: str, by: str) -> dict[str, dict[str, Any]]:
    """Add *keys* (bgx row keys, ``bgx:<source_id>/<file>``) to FRAME_DROPS_FILE.  Takes effect at the next
    :func:`integrate`."""
    bad = [k for k in keys if not str(k).startswith(C.BGX_DATASET + ":")]
    if bad:
        raise ValueError(f"not bgx keys: {bad}")
    drops = load_frame_drops(cache_dir)
    for k in keys:
        drops[str(k)] = {"reason": str(reason), "by": str(by)}
    _write_json(Path(cache_dir) / FRAME_DROPS_FILE,
                {"schema": FRAME_DROPS_SCHEMA, "what": "bgx frames dropped by hand (ruling 77); every integration "
                                                      "drops them", "frames": dict(sorted(drops.items()))})
    return drops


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
    staging = staging_rows(root)
    smoke_src_drops, smoke_summary = smoke_drops(screen, key, staging)
    smoky = set(smoke_summary["smoke_sources"])
    kept_ids = [sid for sid in screen["kept"] if sid not in smoke_src_drops]
    frames = guard_frames(kept_ids, key, staging, root, exclusion)
    hand = load_frame_drops(cache_dir)
    hand_drops = {_frame_key(f["row"]): str(hand[_frame_key(f["row"])]["reason"]) for f in frames
                  if _frame_key(f["row"]) in hand}
    frames = [f for f in frames if _frame_key(f["row"]) not in hand]
    logger.info("bgx: %d of %d screened frames kept by the screen (%d sources with a smoke frame dropped whole, smoke "
                "windows %s) and the manifest guard", len(frames), len(key), len(smoky),
                smoke_summary["windows_dropped"])
    if detect_fn is None:
        detect_fn = C._product_detect_fn(device)
    if person_fn is None:
        person_fn = C._product_person_fn(device)
    if view_fn is None:
        # on the CPU, as the cache's own frames were probed (the probe is a linear head on backbone statistics)
        view_fn = C.VehicleViewProbe(cache_dir / C.VEHICLE_PROBE_FILE, "cpu")
    rows, cur_drops = annotate_frames(frames, root, detect_fn=detect_fn, person_fn=person_fn, view_fn=view_fn)
    rows, src_drops, group_stats = finish_rows(rows, root, cur_drops)
    view_apply = apply_view_labels(rows, bgx_view_labels(cache_dir))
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
                   "smoke_sources": len(smoky), "smoke_source_dropped": len(smoke_src_drops),
                   "smoke_dropped_by_rule": dict(Counter(smoke_src_drops.values())),
                   "hand_dropped": len(hand_drops), "guard_kept": len(frames), "curation_dropped": dict(Counter(cur_drops.values())),
                   "source_dropped": dict(Counter(src_drops.values())), "rows": len(rows),
                   "splits": dict(split_counts), "usable_by_split": dict(usable), "sources_by_split": sources,
                   "people_frames": sum(1 for r in rows if r["people"]),
                   "ego_lines": sum(1 for r in rows if "ego_line" in r),
                   "source_views": dict(Counter(C.source_view(d, r["shape"]) or "none"
                                                for r in rows for d in r["detections"] if not d.get("ego"))),
                   "view_labels": view_apply},
        "rules": {"screen": "keep a frame only when every verdict is clean",
                  "smoke_source": "ruling 70: a source with any smoke verdict is dropped whole",
                  "smoke_window": f"ruling 74: a {WINDOWED_FLAG} source counts each window as a source; a smoke "
                                  f"window drops the windows within {WINDOW_NEIGHBOURS} of it",
                  "hand": f"ruling 77: the frames of {FRAME_DROPS_FILE}"},
        "smoke_sources": sorted(smoky), "smoke_windows": smoke_summary,
        "dropped": {"screen": screen["dropped"], "smoke_source": smoke_src_drops, "hand": hand_drops,
                    "curation": cur_drops,
                    "source": src_drops},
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


def bgx_feasibility(cache_dir: str | Path, *, workers: int = 1, tries: int = C.FEASIBILITY_TRIES,
                    data_root: str | Path | None = None) -> dict[str, Any]:
    """The feasibility screen of the bgx keys; rows of bgx keys no longer in the cache are removed."""
    cache_dir = Path(cache_dir)
    keys = set(bgx_keys(cache_dir))
    stale = {str(r.get("key")) for r in C._iter_jsonl(cache_dir / C.FEASIBILITY_FILE)
             if str(r.get("key", "")).startswith(C.BGX_DATASET + ":") and r.get("key") not in keys}
    res = C.annotate_feasibility(cache_dir, ("train", "val"), workers=workers, tries=tries, data_root=data_root,
                                 keys=sorted(keys | stale))
    res["stale_keys_removed"] = len(stale)
    return res


def source_frames(cache_dir: str | Path, data_root: str | Path | None = None) -> dict[str, dict[str, int]]:
    """Per split, the distinct frames per dataset in the generator's positive pools (the frames tiles are drawn
    from: a feasible source vehicle)."""
    out: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        gen = C.CompositeGenerator(cache_dir, split, seed=0, data_root=data_root)
        frames: dict[str, set[int]] = {}
        for m in ("pos:cver", "pos:roi"):
            for cell in gen._pools[m]:
                if cell:
                    for n, fr in zip(cell["names"], cell["frames"]):
                        frames.setdefault(n, set()).update(int(v) for v in fr.tolist())
        out[split] = {n: len(v) for n, v in sorted(frames.items())}
    return out


# --------------------------------------------------------------------------- #
# vehicle views (ruling 72)
# --------------------------------------------------------------------------- #

VIEW_KEY_SCHEMA = "asg.bgxview_key/1"
VIEW_REVIEW_FILE = "view_label_review_bgx.json"
VIEW_LABELS_BACKUP = "vehicle_view_labels.pre_bgxview.jsonl"
VIEW_PER_SHEET, VIEW_COLS = 24, 4
VIEW_ID_SEED = 72
VIEW_ANSWERS = ("rear", "front", "side", "unclear")
VIEW_EXHAUST = ("left", "right", "centre", "unknown")
#: An answer is a by-eye label: rear (at VIEW_MIN_CONF from every answer) a rear source, front never, the rest unsure.
VIEW_MIN_CONF = 2
_CROP, _THUMB_W, _BAR = 300, 200, 18


def _box_tuple(b: Mapping[str, Any]) -> tuple[int, int, int, int]:
    return tuple(int(round(float(b[k]))) for k in ("x", "y", "w", "h"))  # type: ignore[return-value]


def bgx_view_labels(cache_dir: str | Path) -> list[dict[str, Any]]:
    """The bgx rows of the cache's by-eye view labels (``vehicle_view_labels.jsonl``)."""
    return [r for r in C._iter_jsonl(Path(cache_dir) / C.VIEW_LABELS_FILE)
            if str(r.get("key", "")).startswith(C.BGX_DATASET + ":")]


def apply_view_labels(rows: Sequence[dict[str, Any]], labels: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Set ``view_label`` on the bgx detections the *labels* name.  A label names its detection by key and box
    (a re-annotation may renumber the detections); one whose box is no longer there is not applied (counted)."""
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    for lab in labels:
        by_key.setdefault(str(lab["key"]), []).append(lab)
    applied = unmatched = 0
    for r in rows:
        for lab in by_key.pop(r["key"], []):
            want = _box_tuple(lab["bbox"]) if lab.get("bbox") else None
            hit = [di for di, d in enumerate(r["detections"]) if want is not None and _box_tuple(d["bbox"]) == want]
            if hit:
                r["detections"][hit[0]]["view_label"] = str(lab["label"])
                applied += 1
            else:
                unmatched += 1
    unmatched += sum(len(v) for v in by_key.values())
    return {"applied": applied, "unmatched": unmatched}


def view_candidates(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every bgx vehicle that could be a rear source but for the view (see the module docstring), before the
    feasibility step: ``[{key, detection, split, bbox, ...}]``."""
    out = []
    for r in rows:
        for di, d in enumerate(r["detections"]):
            if d.get("ego") or d.get("view_label") is not None or not C.source_room(d, r["shape"]) \
                    or not C.eligible_vehicles([d], r["shape"], roi=False):
                continue
            p = d.get("p_view")
            if not p or len(p) != len(C.VIEW_CLASSES) or int(np.argmax(p)) != C.VIEW_CLASSES.index("r"):
                continue
            out.append({"key": r["key"], "detection": di, "split": r["split"], "bbox": dict(d["bbox"]),
                        "vehicle_type": d.get("vehicle_type"), "p_view": list(p), "label": d.get("view_label"),
                        "rel": r["rel"], "src_rel": r["src_rel"], "shape": list(r["shape"]),
                        "src_shape": list(r["src_shape"])})
    return out


def rear_feasible(cache_dir: str | Path, candidates: Sequence[Mapping[str, Any]], scratch: str | Path, *,
                  workers: int = 1, tries: int = C.FEASIBILITY_TRIES,
                  data_root: str | Path | None = None) -> dict[tuple[str, tuple[int, int, int, int]], bool]:
    """``{(key, box): any cell feasible}`` of the *candidates* taken as rear sources: the cache's feasibility screen
    run in *scratch* (a view of the cache whose candidates carry ``view_label`` ``r``; removed afterwards).  The
    screen is seeded by frame, detection and cell, so these are the rows a later ``r`` label will get."""
    cache_dir, scratch = Path(cache_dir), Path(scratch)
    if scratch.exists():
        raise SystemExit(f"{scratch} exists: pick an empty scratch directory")
    scratch.mkdir(parents=True)
    try:
        for f in cache_dir.iterdir():
            if f.name not in ("backgrounds.jsonl", C.FEASIBILITY_FILE) and not f.name.endswith(".tmp"):
                (scratch / f.name).symlink_to(f.resolve())
        want: dict[str, set[tuple[int, int, int, int]]] = {}
        for c in candidates:
            want.setdefault(str(c["key"]), set()).add(_box_tuple(c["bbox"]))
        with open(scratch / "backgrounds.jsonl", "w") as fh:
            for r in C._iter_jsonl(cache_dir / "backgrounds.jsonl"):
                if r["key"] in want:
                    r = {**r, "detections": [dict(d, view_label="r") if _box_tuple(d["bbox"]) in want[r["key"]]
                                             else dict(d) for d in r["detections"]]}
                fh.write(json.dumps(r) + "\n")
        C.annotate_feasibility(scratch, ("train", "val"), workers=workers, tries=tries, data_root=data_root,
                               keys=sorted(want))
        out: dict[tuple[str, tuple[int, int, int, int]], bool] = {}
        for r in C._iter_jsonl(scratch / C.FEASIBILITY_FILE):
            box = tuple(int(v) for v in r["bbox"])
            if r["key"] in want and box in want[r["key"]]:
                out[(r["key"], box)] = any(bool(ok) for ok, _t in r["bins"].values())  # type: ignore[index]
        return out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _view_panel(src: np.ndarray, c: Mapping[str, Any], vid: str) -> np.ndarray:
    """One sheet panel: the vehicle with context (from the screened original) | a thumbnail of its frame."""
    sh, sw = src.shape[:2]
    sy, sx = sh / float(c["shape"][0]), sw / float(c["shape"][1])
    x, y, w, h = _box_tuple(c["bbox"])
    x0, y0, x1, y1 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
    pad = 0.5 * max(x1 - x0, y1 - y0)
    cx0, cy0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    cx1, cy1 = int(min(sw, x1 + pad)), int(min(sh, y1 + pad))
    crop = src[cy0:cy1, cx0:cx1]
    k = _CROP / float(max(crop.shape[:2]))
    crop = cv2.resize(crop, (max(1, int(round(crop.shape[1] * k))), max(1, int(round(crop.shape[0] * k)))),
                      interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    cell = np.full((_CROP, _CROP, 3), 30, np.uint8)
    oy, ox = (_CROP - crop.shape[0]) // 2, (_CROP - crop.shape[1]) // 2
    cell[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    bx0, by0 = int((x0 - cx0) * k) + ox - 2, int((y0 - cy0) * k) + oy - 2
    bx1, by1 = int((x1 - cx0) * k) + ox + 2, int((y1 - cy0) * k) + oy + 2
    cv2.rectangle(cell, (bx0, by0), (bx1, by1), (0, 220, 255), 1, cv2.LINE_AA)
    tk = _THUMB_W / float(sw)
    thumb = cv2.resize(src, (_THUMB_W, max(1, int(round(sh * tk)))), interpolation=cv2.INTER_AREA)
    cv2.rectangle(thumb, (int(x0 * tk), int(y0 * tk)), (int(x1 * tk), int(y1 * tk)), (0, 0, 255), 2)
    side = np.full((_CROP, _THUMB_W, 3), 30, np.uint8)
    th = min(_CROP, thumb.shape[0])
    side[:th] = thumb[:th]
    body = np.hstack([cell, np.full((_CROP, 4, 3), 30, np.uint8), side])
    bar = np.zeros((_BAR, body.shape[1], 3), np.uint8)
    cv2.putText(bar, vid, (3, _BAR - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, body])


VIEW_README = """bgxview: {n} vehicles v_0000-v_{last:04d}, {per} per sheet (bgxview_NN.jpg), ids only.

Each panel: left, the vehicle with some of its surroundings (a thin yellow box around it); right, a small thumbnail
of the whole frame with the vehicle's box in red.  The frames are real road photos and dashcam frames.

For every id answer:
  view         which end of the vehicle faces the camera: "rear", "front", "side" or "unclear"
               (rear: you see the back of the vehicle -- tail lights, rear window, number plate at the back, tailgate
               or rear doors -- straight on or turned a little; side: mostly the side, either end hard to call a face;
               unclear: cannot be told, or the box is not one vehicle);
  exhaust_end  where the exhaust end of the vehicle is in the image, if it can be told: "left", "right", "centre"
               or "unknown" (for a rear view, the side its tailpipe is on, or centre / unknown);
  conf         1 (guess), 2 (fairly sure) or 3 (certain);
  note         optional, short.

Answer file(s): _grader/r4g/bgxview_<grader>_pN.json, e.g.
  {{"grader": "A", "items": {{"v_0000": {{"view": "rear", "exhaust_end": "right", "conf": 3, "note": ""}}, ...}}}}
Every id once.  Judge each panel on its own; nothing about the vehicle is written on the sheet.
"""


def view_sheets(cache_dir: str | Path, sheets_dir: str | Path, key_path: str | Path, *, scratch: str | Path,
                workers: int = 1, tries: int = C.FEASIBILITY_TRIES, data_root: str | Path | None = None,
                feasible_only: bool = True) -> dict[str, Any]:
    """Ruling 72: the bgx view-label sheets and their key (see the module docstring)."""
    cache_dir, sheets_dir, key_path = Path(cache_dir), Path(sheets_dir), Path(key_path)
    manifest = C.load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or C.DEFAULT_DATA_ROOT))
    rows = C._read_jsonl(cache_dir / BGX_ROWS_FILE)
    cands = view_candidates(rows)
    feas = rear_feasible(cache_dir, cands, scratch, workers=workers, tries=tries, data_root=data_root) \
        if feasible_only else {}
    chosen = [c for c in cands if not feasible_only or feas.get((c["key"], _box_tuple(c["bbox"])))]
    order = np.random.default_rng(VIEW_ID_SEED).permutation(len(chosen))
    items: dict[str, dict[str, Any]] = {}
    panels: list[np.ndarray] = []
    src_cache: dict[str, np.ndarray] = {}
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for f in sheets_dir.glob("bgxview_*.jpg"):
        f.unlink()
    for n, k in enumerate(order.tolist()):
        c = chosen[k]
        vid = f"v_{n:04d}"
        if c["src_rel"] not in src_cache:
            src_cache.clear()
            img = cv2.imread(str(root / c["src_rel"]), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"{c['src_rel']} unreadable")
            src_cache[c["src_rel"]] = img
        panels.append(_view_panel(src_cache[c["src_rel"]], c, vid))
        items[vid] = {**{k_: c[k_] for k_ in ("key", "detection", "split", "bbox", "vehicle_type", "p_view", "label",
                                             "rel", "src_rel")},
                      "sheet": f"bgxview_{n // VIEW_PER_SHEET + 1:02d}.jpg"}
        if len(panels) == VIEW_PER_SHEET or n == len(order) - 1:
            rows_ = [panels[i:i + VIEW_COLS] for i in range(0, len(panels), VIEW_COLS)]
            ph, pw = panels[0].shape[:2]
            grid = np.full((len(rows_) * (ph + 6), VIEW_COLS * (pw + 6), 3), 255, np.uint8)
            for ri, rr in enumerate(rows_):
                for ci, pn in enumerate(rr):
                    grid[ri * (ph + 6):ri * (ph + 6) + ph, ci * (pw + 6):ci * (pw + 6) + pw] = pn
            cv2.imwrite(str(sheets_dir / f"bgxview_{n // VIEW_PER_SHEET + 1:02d}.jpg"), grid,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            panels = []
    n_items = len(items)
    (sheets_dir / "README.txt").write_text(VIEW_README.format(n=n_items, last=max(n_items - 1, 0),
                                                              per=VIEW_PER_SHEET))
    key = {"schema": VIEW_KEY_SCHEMA, "what": "bgxview (ruling 72): id -> bgx vehicle.  Builder key; never shown to "
                                              "the grader.",
           "candidate_rule": "bgx rows; not ego; eligible (roi=False); source_room; argmax p_view == r (VIEW_MIN_P not "
                             "applied); no by-eye label yet" + ("; >= 1 feasible box-share cell as a rear source "
                                                                 f"(rule {C.FEASIBILITY_RULE})" if feasible_only else ""),
           "counts": {"candidates": len(cands), "infeasible_as_rear": len(cands) - len(chosen), "panels": n_items,
                      "sheets": -(-n_items // VIEW_PER_SHEET) if n_items else 0,
                      "by_split": dict(Counter(c["split"] for c in chosen)),
                      "frames": len({c["key"] for c in chosen})},
           "id_seed": VIEW_ID_SEED, "per_sheet": VIEW_PER_SHEET,
           "inputs": {"bgx_backgrounds_sha256": sha256_file(cache_dir / BGX_ROWS_FILE)},
           "n": n_items, "items": items}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(key_path, key)
    return key["counts"]


def load_view_answers(verdict_paths: Sequence[str | Path], ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """``{id: [answer, ...]}`` of the graders' files (``{"items": {id: {"view", "exhaust_end", "conf"}}}``)."""
    known = set(ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for p in verdict_paths:
        d = json.loads(Path(p).read_text())
        items = d.get("items", d)
        for vid, a in items.items():
            if vid in ("grader", "sheets"):
                continue
            if vid not in known:
                raise ValueError(f"{Path(p).name}: id {vid} is not in the key")
            if not isinstance(a, dict):
                a = {"view": a}
            out.setdefault(vid, []).append({"view": str(a.get("view", "")).strip().lower(),
                                            "exhaust_end": str(a.get("exhaust_end", "unknown")).strip().lower(),
                                            "conf": int(a.get("conf") or 0), "grader": d.get("grader")})
    return out


def view_label_of(answers: Sequence[Mapping[str, Any]]) -> str:
    """The by-eye label of one vehicle's answers: ``r`` when every answer is rear at VIEW_MIN_CONF, ``f`` when every
    answer is front, else ``u``."""
    if answers and all(a["view"] == "rear" and int(a["conf"]) >= VIEW_MIN_CONF for a in answers):
        return "r"
    if answers and all(a["view"] == "front" for a in answers):
        return "f"
    return "u"


def integrate_views(cache_dir: str | Path, key_path: str | Path, verdict_paths: Sequence[str | Path], *,
                    workers: int = 1, tries: int = C.FEASIBILITY_TRIES, data_root: str | Path | None = None,
                    allow_missing: bool = False, force_u: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Ruling 72: the graders' view answers as by-eye labels of the bgx vehicles, the bgx feasibility re-run, the
    source frames per split.  Ruling 77: *force_u* (``{view id: reason}``) labels those vehicles ``u`` whatever the
    answers.  Returns the record (also ``view_label_review_bgx.json``)."""
    force_u = dict(force_u or {})
    cache_dir = Path(cache_dir)
    key = json.loads(Path(key_path).read_text())
    if key.get("schema") != VIEW_KEY_SCHEMA:
        raise ValueError(f"{key_path}: not a bgxview key")
    if key.get("inputs", {}).get("bgx_backgrounds_sha256") != sha256_file(cache_dir / BGX_ROWS_FILE):
        logger.warning("bgx rows changed since the view sheets were made; labels are matched by key and box")
    answers = load_view_answers(verdict_paths, key["items"])
    unknown = sorted(set(force_u) - set(key["items"]))
    if unknown:
        raise ValueError(f"overrides name ids the key does not hold: {unknown}")
    missing = sorted(set(key["items"]) - set(answers))
    if missing and not allow_missing:
        raise ValueError(f"the answers cover {len(answers)} of {len(key['items'])} ids (missing {missing[:10]} ...)")
    labels, changes = [], []
    rows = C._read_jsonl(cache_dir / BGX_ROWS_FILE)
    by_key = {r["key"]: r for r in rows}
    for vid, it in sorted(key["items"].items()):
        if vid not in answers:
            continue
        lab = "u" if vid in force_u else view_label_of(answers[vid])
        r = by_key.get(it["key"])
        old = None
        if r is not None:
            hit = [d for d in r["detections"] if _box_tuple(d["bbox"]) == _box_tuple(it["bbox"])]
            old = (hit[0].get("view_label") or C.source_view(hit[0], r["shape"])) if hit else None
        labels.append({"key": it["key"], "detection": int(it["detection"]), "label": lab, "bbox": it["bbox"],
                       "by": f"bgxview:{vid}"})
        a = answers[vid]
        changes.append({"key": it["key"], "detection": int(it["detection"]), "split": it["split"], "old": old,
                        "new": lab, "reason": f"bgxview {vid}: " + ", ".join(
                            f"{x.get('grader') or '?'} {x['view']} conf {x['conf']} exhaust {x['exhaust_end']}"
                            for x in a) + (f"; forced u (ruling 77: {force_u[vid]})" if vid in force_u else "")})
    path = cache_dir / C.VIEW_LABELS_FILE
    if not (cache_dir / VIEW_LABELS_BACKUP).is_file() and path.is_file():
        shutil.copyfile(path, cache_dir / VIEW_LABELS_BACKUP)
    others = [r for r in C._iter_jsonl(path) if not str(r.get("key", "")).startswith(C.BGX_DATASET + ":")]
    _write_jsonl(path, others + labels)
    applied = apply_view_labels(rows, [lab for lab in labels if lab["key"] in by_key])
    merged = merge_rows(cache_dir, rows)
    feas = bgx_feasibility(cache_dir, workers=workers, tries=tries, data_root=data_root)
    frames = source_frames(cache_dir, data_root)
    record = {"what": "Round 4g P3n (ruling 72): by-eye view labels of the bgx vehicles from the bgxview sheets "
                      f"(rear at conf >= {VIEW_MIN_CONF} from every answer -> 'r', front -> 'f', else 'u'); written to "
                      "vehicle_view_labels.jsonl (with the box) and the bgx rows, feasibility re-screened for the "
                      "bgx keys.",
              "n_checked": len(labels), "n_changed": sum(1 for c in changes if c["old"] != c["new"]),
              "forced_u": force_u, "not_in_rows": sorted({lab["key"] for lab in labels if lab["key"] not in by_key}),
              "labels": dict(Counter(lab["label"] for lab in labels)), "missing": missing,
              "inputs": {Path(p).name: sha256_file(p) for p in verdict_paths},
              "applied": applied, "write": merged, "feasibility": feas, "source_frames": frames,
              "changes": changes}
    _write_json(cache_dir / VIEW_REVIEW_FILE, record)
    return record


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
    v = sub.add_parser("viewsheets", help="ruling 72: id-only view-label sheets of the bgx vehicles, and their key")
    v.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    v.add_argument("--sheets", required=True)
    v.add_argument("--key", required=True)
    v.add_argument("--scratch", required=True, help="an empty directory for the rear-feasibility screen (removed)")
    v.add_argument("--data-root", default=None)
    v.add_argument("--workers", type=int, default=1)
    v.add_argument("--tries", type=int, default=C.FEASIBILITY_TRIES)
    w = sub.add_parser("views", help="ruling 72: the graders' view answers into the cache, feasibility re-run")
    w.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    w.add_argument("--key", required=True)
    w.add_argument("--verdicts", nargs="+", required=True)
    w.add_argument("--data-root", default=None)
    w.add_argument("--workers", type=int, default=1)
    w.add_argument("--tries", type=int, default=C.FEASIBILITY_TRIES)
    w.add_argument("--allow-missing", action="store_true")
    w.add_argument("--force-u", default=None, help='ruling 77: JSON {"view id": "reason"} labelled u whatever the '
                                                    'answers')
    d = sub.add_parser("drop", help="ruling 77: drop bgx frames by hand at every later integration")
    d.add_argument("--cache", default=str(C.DEFAULT_CACHE_DIR))
    d.add_argument("--key", nargs="+", required=True, help="bgx row keys (bgx:<source_id>/<file>)")
    d.add_argument("--reason", required=True)
    d.add_argument("--by", required=True, help="the ruling / review that dropped them")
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
        res = bgx_feasibility(a.cache, workers=a.workers, tries=a.tries, data_root=a.data_root)
        print(json.dumps(res, indent=1))
        return 0
    if a.cmd == "viewsheets":
        print(json.dumps(view_sheets(a.cache, a.sheets, a.key, scratch=a.scratch, workers=a.workers, tries=a.tries,
                                     data_root=a.data_root), indent=1))
        return 0
    if a.cmd == "views":
        force = json.loads(Path(a.force_u).read_text()) if a.force_u else None
        if isinstance(force, dict) and isinstance(force.get("items"), dict):
            force = force["items"]
        rec = integrate_views(a.cache, a.key, a.verdicts, workers=a.workers, tries=a.tries, data_root=a.data_root,
                              allow_missing=a.allow_missing, force_u=force)
        print(json.dumps({k: rec[k] for k in ("n_checked", "n_changed", "labels", "forced_u", "not_in_rows",
                                              "applied", "feasibility", "source_frames")}, indent=1))
        return 0
    if a.cmd == "drop":
        print(json.dumps(add_frame_drops(a.cache, a.key, a.reason, a.by), indent=1))
        print("re-run integrate for the drop to take effect", file=sys.stderr)
        return 0
    print(json.dumps(status(a.cache), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
