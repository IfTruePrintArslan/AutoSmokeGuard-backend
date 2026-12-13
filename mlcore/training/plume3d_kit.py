"""Round 6 pilot realism kit: 3D-sim fakes composited on rear-visible vehicles, mixed blind with real exhaust crops.

NOT training data -- a grading kit.  Steps (each writes under ``--out``, the r6 output root)::

    python -m mlcore.training.plume3d_kit specs    --out R6 --n 16 --seed 2026121
    python -m mlcore.training.plume3d_kit sims     --out R6 [--blender PATH] [--only s000,s001]
    python -m mlcore.training.plume3d_kit vehicles --out R6 --cache CACHE --n 60 --seed 2026121
    python -m mlcore.training.plume3d_kit masks    --out R6 --sam CHECKPOINT
    python -m mlcore.training.plume3d_kit fakes    --out R6 --n 40 --seed 2026121 --real-stats STATS
    python -m mlcore.training.plume3d_kit fakes    --out R6 ... --id-offset 83 --fakes-json fakes_b2.json
                                                   --exclude-from R6/fakes/fakes.json   (a later batch; no overwrite)
    python -m mlcore.training.plume3d_kit reals    --out R6 --rows R6/reals/candidates_final.json --seed 2026121
    python -m mlcore.training.plume3d_kit kit      --out R6 --seed 2026121

p20 b' (close-range and light-polarity plumes; every default above is unchanged)::

    python -m mlcore.training.plume3d_kit specs --out R6X --n 16 --start 100 --seed 2026124 --range close
                                                --soot-mix close            (s100-s115; light: --start 60 --n 12
                                                                             --soot-mix light, mid range)
    python -m mlcore.training.plume3d_kit vehicles_stock --out R6X --backgrounds BACKGROUNDS.json --sam CHECKPOINT
    python -m mlcore.training.plume3d_kit fakes --out R6X --n 200 --seed 2026124 --range close --per-vehicle 2
                                                --polarity-pair --id-offset 300 --fakes-json fakes_close.json
    python -m mlcore.training.plume3d_kit fakes --out R6 ... --id-offset 200 --fakes-json fakes_light.json
                                                --exclude-from ... --min-dl-light 6 [--light-opacity]
    python -m mlcore.training.plume3d_kit reals_close --out R6X --rows ROWS.json --dev-rows DEV_ROWS.json
    python -m mlcore.training.plume3d_kit kit --out R6X --fakes-json fakes_close.json --rubric close
                                              --decoys reals_close

Layout of ``R6``: ``specs/<sim>.json``, ``sims/<sim>/`` (renders + ``<sim>_renders.json``), ``vehicles.json``,
``masks/<vid>.png``, ``fakes/`` (full frames, tiles, ``fakes.json``), ``reals/`` (``reals.json``), ``pilot_kit/``
(the blind kit), ``_key/pilot_key.json`` (outside the kit), ``owner_preview.jpg``.

Paths in the code are relative or come from the command line; every draw is seeded.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import plume3d as P3
from . import plume_library as PL

logger = logging.getLogger("asg.ml")

BLENDER_SCRIPT = Path(__file__).resolve().with_name("plume3d_blender.py")
MIN_FREE_GB = 5.0
VEHICLE_TYPES = ("car", "suv", "van", "truck", "bus", "rickshaw")
REAR_LABELS = ("r", "qL", "qR")


def free_gb(path: str | Path) -> float:
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9


def _check_disk(path: Path, floor: float | None = None) -> None:
    lim = MIN_FREE_GB if floor is None else float(floor)
    g = free_gb(path)
    if g < lim:
        raise SystemExit(f"free disk {g:.1f} GB < {lim} GB: stopping")


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# specs and sims
# --------------------------------------------------------------------------- #

#: The pilot's sims: a fixed mix (soot kind, vehicle class) cycled over the indices so every kind and class is
#: covered; everything else is drawn by :func:`plume3d.draw_sim_spec`.  (``plume3d.SOOT_MIXES["r6c"]``; the other
#: named mixes are p20's ``light`` and ``close``.)
PILOT_MIX = P3.SOOT_MIXES["r6c"]


def cmd_specs(out: Path, n: int, seed: int, start: int = 0, profile: str = "r6c", *, range_: str = "mid",
              soot_mix: str = "r6c") -> list[Path]:
    """Specs ``s<start>`` .. ``s<start + n - 1>``: sim *i* takes entry ``i % 8`` of the named *soot_mix*
    (:data:`plume3d.SOOT_MIXES`) and the *range_*.  A spec file already there with other content is never
    overwritten (:class:`FileExistsError`, nothing written); the same content is written again."""
    if soot_mix not in P3.SOOT_MIXES:
        raise ValueError(f"soot mix {soot_mix!r}: not one of {sorted(P3.SOOT_MIXES)}")
    mix = P3.SOOT_MIXES[soot_mix]
    specs = []
    for i in range(start, start + n):
        soot, vc = mix[i % len(mix)]
        spec = P3.draw_sim_spec(i, seed, soot=soot, vehicle_class=vc, profile=profile, range_=range_)
        specs.append((out / "specs" / f"{spec['sim_id']}.json", spec))
    clash = [p for p, s in specs if p.is_file() and json.loads(p.read_text()) != s]
    if clash:
        raise FileExistsError(f"{len(clash)} spec file(s) of other content already exist, nothing written: "
                              + ", ".join(str(p) for p in clash[:6]))
    paths = []
    for p, spec in specs:
        _write_json(p, spec)
        paths.append(p)
    return paths


#: Blender's thread count (Cycles and the TBB pool Mantaflow runs on); 0 = every core.
BLENDER_THREADS = 6
#: A sim whose Blender process grows past this resident size is stopped (a 16 GB machine must not grow its swap).
MEM_CAP_GB = 6.0
#: How often (s) a running sim's memory and the free disk are checked.
WATCH_S = 2.0


def rss_mb(pid: int) -> float | None:
    """The resident size (MB) of process *pid* (``ps``); ``None`` once it is gone."""
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))], capture_output=True, text=True, check=False)
    txt = r.stdout.strip()
    return float(txt) / 1024.0 if txt else None


def run_sim(spec_path: Path, out: Path, blender: str, cache_root: Path, *, threads: int = BLENDER_THREADS,
            mem_cap_gb: float = MEM_CAP_GB, min_free_gb: float = MIN_FREE_GB) -> dict[str, Any]:
    """One sim through Blender headless (``plume3d_blender.py``), watched: stopped when its resident memory passes
    *mem_cap_gb* (``RuntimeError``) or the free disk falls below *min_free_gb* (``SystemExit``).  Its cache goes as
    soon as Blender exits (Blender itself prunes it frame by frame and deletes it once the renders are written).
    The renders doc (timings and peak memory included)."""
    spec = json.loads(spec_path.read_text())
    sim_dir = out / "sims" / spec["sim_id"]
    done = sim_dir / f"{spec['sim_id']}_renders.json"
    if done.is_file() and json.loads(done.read_text()).get("spec") == spec:
        return json.loads(done.read_text())
    g = free_gb(out)
    if g < min_free_gb:
        raise SystemExit(f"free disk {g:.1f} GB < {min_free_gb} GB: stopping")
    sim_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_root / f"_cache_{spec['sim_id']}"
    cmd = [blender, "-b", "--factory-startup", "-t", str(int(threads)), "--python", str(BLENDER_SCRIPT), "--",
           "--spec", str(spec_path), "--out", str(sim_dir), "--cache", str(cache)]
    t0 = time.time()
    log = sim_dir / "blender.log"
    cache_root.mkdir(parents=True, exist_ok=True)
    peak, why, disk_stop = 0.0, None, False
    with open(log, "w") as fh:  # cwd: Mantaflow writes its noise tile (waveletNoiseTile.bin, 24 MB) there
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cache_root))
        while proc.poll() is None:
            m = rss_mb(proc.pid)
            if m is not None:
                peak = max(peak, m)
                if m > mem_cap_gb * 1024.0:
                    why = f"Blender's memory {m / 1024.0:.1f} GB > cap {mem_cap_gb} GB"
            g = free_gb(out)
            if g < min_free_gb:
                why, disk_stop = f"free disk {g:.1f} GB < {min_free_gb} GB", True
            if why:
                proc.kill()
                break
            time.sleep(WATCH_S)
        rc = proc.wait()
    shutil.rmtree(cache, ignore_errors=True)
    if why:
        msg = f"sim {spec['sim_id']} stopped: {why}"
        if disk_stop:
            raise SystemExit(msg)
        raise RuntimeError(msg + " (lower --threads or the spec's domain resolution)")
    if rc != 0 or not done.is_file():
        raise RuntimeError(f"sim {spec['sim_id']} failed (rc {rc}); see {log}")
    doc = json.loads(done.read_text())
    doc["timing"].update({"wall_s": round(time.time() - t0, 1), "peak_rss_mb": round(peak, 1),
                          "threads": int(threads), "mem_cap_gb": float(mem_cap_gb)})
    _write_json(done, doc)
    return doc


def cmd_sims(out: Path, blender: str, only: Sequence[str] | None = None, *, threads: int = BLENDER_THREADS,
             mem_cap_gb: float = MEM_CAP_GB) -> list[dict[str, Any]]:
    """The sims, strictly one at a time (each one's cache deleted before the next starts)."""
    docs = []
    cache_root = out / "_simcache"
    for p in sorted((out / "specs").glob("*.json")):
        sid = p.stem
        if only and sid not in only:
            continue
        doc = run_sim(p, out, blender, cache_root, threads=threads, mem_cap_gb=mem_cap_gb)
        logger.info("sim %s: %s", sid, doc["timing"])
        print(f"sim {sid}: {doc['timing']}", flush=True)
        docs.append(doc)
    shutil.rmtree(cache_root, ignore_errors=True)
    return docs


def load_renders(out: Path, only: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Every render record of every finished sim (or of the sims in *only*), with its sim's spec and the paths of
    its two layers (``path``: full, ``near_path``: near).  A sim rendered before the layers existed (one layer, the
    body held out) is skipped: its occlusion cannot be made depth-aware."""
    keep = None if only is None else set(only)
    recs = []
    for f in sorted((out / "sims").glob("*/*_renders.json")):
        if keep is not None and f.parent.name not in keep:
            continue
        doc = json.loads(f.read_text())
        for r in doc["renders"]:
            if not r.get("near_file"):
                logger.warning("%s: no near layer (an old single-layer render); skipped", r["file"])
                continue
            rec = {**r, "path": str(f.parent / r["file"]), "near_path": str(f.parent / r["near_file"]),
                   "spec": doc["spec"]}
            recs.append(rec)
            recs.extend(variant_records(rec, f.parent))
    return recs


def variant_records(rec: Mapping[str, Any], folder: Path) -> list[dict[str, Any]]:
    """A render record's variants (the same smoke rendered with another material) as render records of their own:
    the variant's two files, ``variant`` its name, and its spec's soot with the variant's albedo, tint and polarity
    (an old variant without them keeps the soot's) -- so the rules and ``spec_soot`` use the variant's polarity and
    the relight its tint."""
    out = []
    for name, var in (rec.get("variants") or {}).items():
        spec = json.loads(json.dumps(rec["spec"]))
        soot = spec["soot"]
        soot.update({"albedo": var["albedo"], "tint": list(var.get("tint", soot["tint"])),
                     "polarity": var.get("polarity", soot.get("polarity", "dark")), "variant": name})
        out.append({**rec, "file": var["file"], "near_file": var["near_file"], "path": str(folder / var["file"]),
                    "near_path": str(folder / var["near_file"]), "variant": name, "variants": {}, "spec": spec})
    return out


# --------------------------------------------------------------------------- #
# vehicles: rear-visible sources only
# --------------------------------------------------------------------------- #

#: A source vehicle: at least this wide (px) -- smaller plumes are the val786 "barely visible" doubtfuls -- and at
#: most this share of the frame's width; this much frame (box heights) below it for the plume; a day frame (mean
#: luma) only (night plumes read as pasted glows: val786).
MIN_BOX_W = 64
MAX_BOX_W_SHARE = 0.45
ROOM_BELOW = 0.55
MIN_FRAME_LUMA = 70.0
EDGE_PX = 3


def _load_exclusions(cache: Path) -> tuple[set[str], set[str], Any]:
    from .composite_dataset import ExclusionList  # noqa: PLC0415

    ex = json.loads((cache / "background_exclusion_v1.json").read_text())
    man = json.loads((cache / "cache_manifest.json").read_text())
    return set(ex["frames"]), set(ex["groups"]), ExclusionList.from_dict(man["exclusion"])


def _overlaps(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection area of two ``x, y, w, h`` boxes over *a*'s area."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    return iw * ih / max(aw * ah, 1e-6)


def plume_zone(box: Sequence[float]) -> tuple[float, float, float, float]:
    """Where a plume from this vehicle lies (``x, y, w, h``): a box width either side, from its bumper band to a box
    height below it."""
    bx, by, bw, bh = (float(v) for v in box)
    return bx - 0.8 * bw, by + 0.7 * bh, 2.6 * bw, 1.3 * bh


def vehicle_candidates(cache: Path, data_root: Path) -> list[dict[str, Any]]:
    """Every rear / rear-three-quarter vehicle (by-eye ``view_label`` r / qL / qR) usable as a source: not on the
    background exclusion list (frames and groups, ruling 59) nor the evaluation exclusion list (G7, re-checked per
    row), not the ego vehicle, a road vehicle type, :data:`MIN_BOX_W` px wide or more, clear of the frame's edges
    with :data:`ROOM_BELOW` box heights of frame (above the ego line) below it, and no nearer vehicle or person in
    its plume zone (:func:`plume_zone`).  Frame brightness is checked later (it needs the pixels)."""
    from .composite_dataset import _row_hit  # noqa: PLC0415

    ex_frames, ex_groups, excl = _load_exclusions(cache)
    out = []
    for line in (cache / "backgrounds.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["key"] in ex_frames or r["group"] in ex_groups or r.get("time_of_day") in ("night", "dusk_or_dim"):
            continue
        if _row_hit(excl, r, {}):
            continue
        fh, fw = (int(v) for v in r["shape"])
        ego = r.get("ego_line")
        floor = float(ego) if isinstance(ego, (int, float)) else float(fh)
        dets = r.get("detections") or []
        others = [[d["bbox"][k] for k in ("x", "y", "w", "h")] for d in dets] + list(r.get("people") or [])
        for i, d in enumerate(dets):
            lab = d.get("view_label")
            if lab not in REAR_LABELS or d.get("ego") or str(d.get("vehicle_type")) not in VEHICLE_TYPES:
                continue
            b = d["bbox"]
            bx, by, bw, bh = float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])
            if bw < MIN_BOX_W or bw > MAX_BOX_W_SHARE * fw:
                continue
            if bx <= EDGE_PX or by <= EDGE_PX or bx + bw >= fw - EDGE_PX:
                continue
            if floor - (by + bh) < ROOM_BELOW * bh:
                continue
            zone = plume_zone((bx, by, bw, bh))
            clash = False
            for j, o in enumerate(others):
                if j == i:
                    continue
                if float(o[1]) + float(o[3]) > by + bh and _overlaps(o, zone) > 0.0 and _overlaps(zone, o) > 0.04:
                    clash = True  # something nearer the camera stands in the plume's way
                    break
            if clash:
                continue
            out.append({"vid": f"{r['key']}#{i}", "key": r["key"], "detection": i, "rel": r["rel"],
                        "path": str(data_root / r["rel"]), "group": r["group"], "dataset": r["dataset"],
                        "sha256": r.get("sha256"), "shape": [fh, fw], "box": [bx, by, bw, bh], "view": lab,
                        "vehicle_type": str(d["vehicle_type"]), "ego_line": ego})
    return out


def cmd_vehicles(out: Path, cache: Path, data_root: Path, n: int, seed: int,
                 avoid_groups: Iterable[str] = (), per_group: int = 1) -> list[dict[str, Any]]:
    """*n* candidate source vehicles: one per frame, at most *per_group* per source video (group; a second and
    third come from other frames of it, in later rounds), a three-quarter-view share of about a third, day frames
    (mean luma >= :data:`MIN_FRAME_LUMA`), drawn in a seeded order."""
    cands = vehicle_candidates(cache, data_root)
    avoid = set(avoid_groups)
    rng = np.random.default_rng([int(seed), 0x7E4])
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        if c["group"] not in avoid:
            by_group[c["group"]].append(c)
    groups = sorted(by_group)
    order = [groups[i] for i in rng.permutation(len(groups))]
    want_q = int(round(n * 0.35))
    picked: list[dict[str, Any]] = []
    nq = 0
    for rnd in range(max(1, int(per_group))):
        for pass_q in (True, False):  # three-quarter views first (they are rarer), then the rest
            for g in order:
                if len(picked) >= n:
                    break
                if sum(p["group"] == g for p in picked) > rnd:
                    continue
                used = {p["path"] for p in picked if p["group"] == g}  # another frame of the group, not the same
                opts = [c for c in by_group[g] if (c["view"] != "r") == pass_q and c["path"] not in used]
                if pass_q and nq >= want_q * (rnd + 1):
                    break
                if not opts:
                    continue
                opts = [opts[i] for i in rng.permutation(len(opts))]
                for c in opts:
                    img = cv2.imread(c["path"], cv2.IMREAD_COLOR)
                    if img is None or list(img.shape[:2]) != list(c["shape"]):
                        continue
                    if float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) < MIN_FRAME_LUMA:
                        continue
                    picked.append(c)
                    nq += int(pass_q)
                    break
    _write_json(out / "vehicles.json", {"n_candidates": len(cands), "n_groups": len(by_group), "seed": seed,
                                        "per_group": int(per_group), "vehicles": picked})
    return picked


#: A SAM mask that covers only part of the vehicle draws the far smoke over the rest of its body, with a hard edge
#: where the mask stops.  The mask fills at least MIN_MASK_FILL of the box, and no straight vertical mask edge
#: inside the box (away from its sides) runs more than MAX_MASK_STRAIGHT_EDGE of the box height.
MIN_MASK_FILL = 0.5
MAX_MASK_STRAIGHT_EDGE = 0.45
MASK_EDGE_MARGIN = 0.12


def mask_quality(mask: np.ndarray, box: Sequence[float]) -> dict[str, float]:
    """A vehicle mask against its box: ``fill`` (its share of the box) and ``straight_edge`` (the longest vertical
    run of mask boundary within any 3 adjacent columns inside the box, away from its sides by MASK_EDGE_MARGIN box
    widths, over the box height)."""
    bx, by, bw, bh = (float(v) for v in box)
    h, w = mask.shape[:2]
    x0, y0 = int(max(0, round(bx))), int(max(0, round(by)))
    x1, y1 = int(min(w, round(bx + bw))), int(min(h, round(by + bh)))
    m = np.asarray(mask)[y0:y1, x0:x1] > 127
    if m.size == 0:
        return {"fill": 0.0, "straight_edge": 0.0}
    fill = float(m.mean())
    trans = m[:, 1:] != m[:, :-1]                       # (rows, cols - 1): a boundary between columns c and c + 1
    lo = int(round(MASK_EDGE_MARGIN * m.shape[1]))
    hi = m.shape[1] - 1 - lo
    best = 0.0
    for c in range(max(lo, 1), max(hi - 1, lo + 1)):
        col = trans[:, c - 1:c + 2].any(axis=1)
        run, longest = 0, 0
        for v_ in col:                                  # the longest vertical run of boundary rows
            run = run + 1 if v_ else 0
            longest = max(longest, run)
        best = max(best, longest / max(float(m.shape[0]), 1.0))
    return {"fill": round(fill, 4), "straight_edge": round(best, 4)}


def mask_ok(q: Mapping[str, float]) -> bool:
    return q["fill"] >= MIN_MASK_FILL and q["straight_edge"] <= MAX_MASK_STRAIGHT_EDGE


def cmd_masks(out: Path, sam_checkpoint: Path) -> dict[str, str]:
    """Each vehicle's instance mask: SAM ViT-B prompted by its detection box (``corpus_masks.SamBox``, checkpoint
    sha256-checked), the best-scored of SAM's three masks, kept inside the box grown by 4 px, its largest component
    with holes filled.  ``masks/<n>.png`` (255 = vehicle)."""
    from .corpus_masks import SamBox  # noqa: PLC0415

    doc = json.loads((out / "vehicles.json").read_text())
    sam = SamBox(sam_checkpoint)
    mdir = out / "masks"
    mdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for i, v in enumerate(doc["vehicles"]):
        p = mdir / f"m{i:03d}.png"
        paths[v["vid"]] = str(p)
        if p.is_file():
            continue
        img = cv2.imread(v["path"], cv2.IMREAD_COLOR)
        sam.set_image(img)
        bx, by, bw, bh = v["box"]
        masks, iou = sam.predict_box([bx, by, bx + bw, by + bh])
        m = masks[int(np.argmax(iou))].astype(np.uint8)
        lim = np.zeros_like(m)
        lim[int(max(0, by - 4)):int(by + bh + 4), int(max(0, bx - 4)):int(bx + bw + 4)] = 1
        m = m & lim
        n_lab, lab, st, _c = cv2.connectedComponentsWithStats(m, 8)
        if n_lab > 1:
            m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        flood = np.pad(1 - m, 1, constant_values=1)
        cv2.floodFill(flood, None, (0, 0), 0)
        m = m | flood[1:-1, 1:-1]
        cv2.imwrite(str(p), m * 255)
        v["mask_fill"] = round(float(m.sum()) / max(bw * bh, 1.0), 3)
    doc["masks"] = paths
    _write_json(out / "vehicles.json", doc)
    return paths


# --------------------------------------------------------------------------- #
# p20 b': close-up vehicles from QA'd stock frames
# --------------------------------------------------------------------------- #

#: A close-up source vehicle (p20 b', the r6x batch): its box covers at least CLOSE_MIN_BOX_SHARE of the frame, its
#: bottom edge is at least CLOSE_BOTTOM_MARGIN of the frame's height above the frame's bottom (the exhaust area is
#: in view); its left, right and top edges may touch the frame.  For close range MAX_BOX_W_SHARE is
#: CLOSE_MAX_BOX_W_SHARE and ROOM_BELOW is CLOSE_ROOM_BELOW (a near plume may leave through the frame's bottom, as
#: real ones do).  The frame's mean luma is at least CLOSE_MIN_LUMA, not MIN_FRAME_LUMA: dusk, garage and indoor
#: close-ups are where several NC_ false alarms live.  The mask-quality gate is unchanged (at the fakes step).
CLOSE_MIN_BOX_SHARE = 0.30
CLOSE_MIN_LUMA = 40
CLOSE_BOTTOM_MARGIN = 0.01
CLOSE_MAX_BOX_W_SHARE = 1.0
CLOSE_ROOM_BELOW = 0.0


def box_share(box: Sequence[float], shape: Sequence[int]) -> float:
    """A vehicle box's (``x, y, w, h``) area over the frame's (*shape* ``h, w``)."""
    return float(box[2]) * float(box[3]) / max(float(shape[0]) * float(shape[1]), 1.0)


def is_close(v: Mapping[str, Any]) -> bool:
    """Whether a source vehicle is a close-up (its box covers at least CLOSE_MIN_BOX_SHARE of its frame)."""
    return box_share(v["box"], v["shape"]) >= CLOSE_MIN_BOX_SHARE - 1e-12


def stock_reject(box: Sequence[float], shape: Sequence[int], luma: float) -> str | None:
    """Why a stock frame's vehicle *box* (``x, y, w, h``) is no close-up source (``None``: it is one); *shape* is
    the frame's ``(h, w)``, *luma* its mean grey level."""
    bx, by, bw, bh = (float(v) for v in box)
    fh, fw = float(shape[0]), float(shape[1])
    if bw > CLOSE_MAX_BOX_W_SHARE * fw + 1e-6:
        return f"box_wider_than_frame(w={bw:.0f})"
    share = box_share(box, shape)
    if share < CLOSE_MIN_BOX_SHARE - 1e-12:
        return f"small_box(share={share:.3f})"
    below = fh - (by + bh)
    if below < CLOSE_BOTTOM_MARGIN * fh - 1e-9 or below < CLOSE_ROOM_BELOW * bh - 1e-9:
        return f"bottom_margin(below={below:.1f})"
    if float(luma) < CLOSE_MIN_LUMA:
        return f"dark_frame(luma={float(luma):.1f})"
    return None


def cmd_vehicles_stock(out: Path, backgrounds_json: Path, sam: Path | None = None, *, detect_fn: Any = None,
                       device: str | None = None) -> list[dict[str, Any]]:
    """``vehicles.json`` from QA'd stock close-up frames (p20 b', BPRIME_DESIGN 4.4): one row a frame, its host the
    largest road-vehicle box of the product's VehicleDetector (on the ``enhance()``d frame, as the composite cache's
    rows), accepted by :func:`stock_reject`; the view is the graders' (the composite cache and its view probe are
    gone), the ego line none.  Every vehicle detection is kept on the row (``detections``: the twin proposals'
    assignment).  Then the masks (:func:`cmd_masks`, SAM ViT-B) when a *sam* checkpoint is given.

    *backgrounds_json*: ``{"frames": [...]}`` (or a list), a frame ``{"key", "path" (absolute or relative to the
    file), "clip", "uploader", "sha256", "view" (the graders' agreed view), "kept" (the QA consensus: both graders
    clean and exhaust area visible, one view)}``; ``view`` and ``kept`` may sit in a ``qa`` dict instead.  The clip
    is the row's group (the spread over source videos)."""
    if detect_fn is None:
        from .composite_dataset import _product_detect_fn  # noqa: PLC0415

        detect_fn = _product_detect_fn(device)
    backgrounds_json = Path(backgrounds_json)
    doc = json.loads(backgrounds_json.read_text())
    frames = doc["frames"] if isinstance(doc, dict) else doc
    rows, rejects = [], []
    for fr in frames:
        qa = fr.get("qa") or {}
        key = str(fr["key"])
        kept = fr.get("kept", qa.get("kept"))
        view = fr.get("view", qa.get("view"))
        if kept is not True:
            rejects.append({"key": key, "reject": "not_kept"})
            continue
        if view not in REAR_LABELS:
            rejects.append({"key": key, "reject": f"view:{view}"})
            continue
        path = Path(str(fr["path"]))
        if not path.is_absolute():
            path = backgrounds_json.parent / path
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            rejects.append({"key": key, "reject": "unreadable"})
            continue
        fh, fw = img.shape[:2]
        luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        dets = [d for d in detect_fn(img) if str(d.get("vehicle_type")) in VEHICLE_TYPES]
        boxes = [[float(d["bbox"][k]) for k in ("x", "y", "w", "h")] for d in dets]
        if not dets:
            rejects.append({"key": key, "reject": "no_vehicle"})
            continue
        host = max(range(len(dets)), key=lambda i: (boxes[i][2] * boxes[i][3], -i))
        why = stock_reject(boxes[host], (fh, fw), luma)
        if why:
            rejects.append({"key": key, "reject": why, "box": boxes[host]})
            continue
        rows.append({"vid": f"{key}#{host}", "key": key, "detection": host, "path": str(path),
                     "group": str(fr.get("clip") or key), "dataset": "stock", "sha256": fr.get("sha256"),
                     "shape": [int(fh), int(fw)], "box": boxes[host], "view": view,
                     "vehicle_type": str(dets[host]["vehicle_type"]), "ego_line": None, "range": "close",
                     "clip": fr.get("clip"), "uploader": fr.get("uploader"), "luma": round(luma, 1),
                     "box_share": round(box_share(boxes[host], (fh, fw)), 4),
                     "detections": [{"box": b, "vehicle_type": str(d["vehicle_type"]),
                                     "confidence": round(float(d.get("confidence", 0.0)), 4)}
                                    for b, d in zip(boxes, dets)]})
    _write_json(out / "vehicles.json", {"source": "stock", "backgrounds": backgrounds_json.name,
                                        "n_frames": len(frames), "n_candidates": len(rows),
                                        "detector": "product VehicleDetector on enhance(frame)",
                                        "acceptance": {"min_box_share": CLOSE_MIN_BOX_SHARE,
                                                       "bottom_margin": CLOSE_BOTTOM_MARGIN,
                                                       "min_luma": CLOSE_MIN_LUMA,
                                                       "max_box_w_share": CLOSE_MAX_BOX_W_SHARE,
                                                       "room_below": CLOSE_ROOM_BELOW},
                                        "vehicles": rows, "rejects": rejects})
    if sam is not None:
        cmd_masks(out, Path(sam))
    return rows


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #

#: The dashcam's assumed horizontal field of view (deg) for the distance estimate that picks a near or far render.
DASHCAM_HFOV = 75.0
#: A render whose vehicle box is no more than this far (log aspect ratio) from the detection's is preferred.
#: Exposure time range (s, log-uniform) for the motion blur of the plume's travel relative to the vehicle.
EXPOSURE_S = (1.0 / 1000.0, 1.0 / 120.0)
#: Most fakes from one sim (r6c: 6, so 120 fakes need about 20-24 sims); within a sim the fakes are spread over its
#: renders, views and render frames (:func:`_spread_key`).
SIM_CAP = 6
#: p20 b': with polarity pairs the cap's default is SIM_CAP_PAIR, counted per (sim, variant) -- a diesel sim's
#: lightgrey renders are capped apart from its own (:func:`_sim_key`).
SIM_CAP_PAIR = 8
#: A fake's plume must be at least this visible: this many visible px (frame) and a mean |dL*| of at least MIN_DL.
MIN_VISIBLE_PX = 120
MIN_DL = 3.0
#: The real stats' ranges are widened by this share of their width.
STATS_SLACK = 0.10
#: The visible plume's mean opacity, drawn per fake: the real plumes' alpha_mean (p6diag, item-weighted p25-p75).
OPACITY_TARGET = (0.35, 0.49)
#: p20 b' (the r6l batch, ``--light-opacity``): a light plume's target is drawn from here instead -- faint light
#: plumes, the ones the fine-tunes lost.  Set by eye from p18's DEV crops of the lost light items (development use of
#: DEV, disclosed in BPRIME_DESIGN 4.2).
OPACITY_TARGET_LIGHT = (0.20, 0.40)
#: A placement is rejected when this share of its in-frame alpha (above the ego line) lies in the render's fading
#: border: the plume would visibly end at the render's edge.
MAX_BORDER_MASS = 0.04
#: The body-overlap rule, on the FAR smoke only (behind the rear plane, visible outside the body's mask): at most
#: this share of its visible pixels inside the vehicle's box (far smoke there shows through the gaps of a body
#: that should hide it).  The near smoke -- in front of the rear plane -- is drawn over the body and not capped:
#: the physics decides how much of it overlaps the box.  (``p6diag/real_stats.json``'s inside_box_share, item-weighted
#: p90 0.06, is no reference for it: its realvid masks were cut to exclude the vehicle box, so every realvid
#: plume measures 0 there.)
INSIDE_MAX = 0.12
#: The real stats' keys the fakes must fall in, measured outside the box as the real masks were (the inside-box
#: share is not one: see INSIDE_MAX).
KIT_STAT_KEYS = ("width_over_box", "area_over_box", "bottom_rel")


#: p20 b': the close range's acceptance ranges are physical, not fitted (the r6c ranges came from DEV's smoky items
#: and describe mid-distance plumes; fitting close ones to DEV close-ups would bake one more DEV look into the
#: generator): the plume's width and area outside the box against the box's; its bottom is free (a near plume may
#: leave through the frame's bottom).
CLOSE_RANGES: dict[str, tuple[float, float]] = {"width_over_box": (0.05, 1.5), "area_over_box": (0.01, 1.2)}


def kit_ranges(real_stats: Path | None, range_: str = "mid") -> dict[str, tuple[float, float]]:
    """The real stats' p10-p90 ranges the fakes must fall in (:func:`plume3d.real_ranges` over
    :data:`KIT_STAT_KEYS`); for the close range :data:`CLOSE_RANGES` (no real stats read)."""
    if range_ == "close":
        return dict(CLOSE_RANGES)
    if range_ != "mid":
        raise ValueError(f"range {range_!r}: not one of {P3.RANGES}")
    return P3.real_ranges(json.loads(Path(real_stats).read_text()), KIT_STAT_KEYS)


def distance_class(box_w: float, frame_w: float, vehicle_w: float, box_h: float | None = None,
                   frame_h: float | None = None) -> str:
    """The render distance a vehicle takes: ``close`` when its box (given *box_h* and *frame_h*) covers at least
    CLOSE_MIN_BOX_SHARE of the frame (p20 b'), else ``near`` / ``far`` by its distance under DASHCAM_HFOV."""
    if box_h is not None and frame_h is not None and \
            float(box_w) * float(box_h) >= CLOSE_MIN_BOX_SHARE * float(frame_w) * float(frame_h) - 1e-9:
        return "close"
    f_px = 0.5 * float(frame_w) / math.tan(math.radians(DASHCAM_HFOV / 2.0))
    return "near" if vehicle_w * f_px / max(float(box_w), 1.0) < 9.0 else "far"


def _render_ok_for(rec: Mapping[str, Any], v: Mapping[str, Any]) -> bool:
    """A render fits a vehicle: the same sim class and view label, and the vehicle's distance class (a close-up
    vehicle takes only ``*_close`` renders; a mid vehicle never does)."""
    spec = rec["spec"]
    vc = P3.CLASS_OF_TYPE.get(v["vehicle_type"], "car")
    if spec["vehicle_class"] != vc or rec["view"] != v["view"]:
        return False
    want = distance_class(v["box"][2], v["shape"][1], spec["vehicle"]["width"], v["box"][3], v["shape"][0])
    return rec["view_name"].endswith(want)


#: Far smoke (behind the rear plane) showing beside BOTH flanks of the body, above the bumper, rings it once the body
#: hides its middle (a halo or an ink-blot outline): rejected when both side bands are covered over this share.  Near
#: smoke beside the flanks is not a halo: it is drawn over the body too.
HALO_SIDE_SHARE = 0.20


#: Round 6b's quality rules, each one or two parameters, calibrated on round 6's 40 fakes against the diagnostic
#: grader's fails united with the coordinator's and Luna's look (24 bad / 16 good; ``r6b/_analysis``):
#: the render's opacity gain stays within GAIN_RANGE (the density is set at render time) and is capped so at most
#: SAT_SHARE_MAX of the visible plume is saturated (alpha > 0.95: a flat core with no texture);
SAT_SHARE_MAX = 0.15
GAIN_RANGE = (0.6, 1.8)
#: the tile is cut from at most MAX_UPSCALE times fewer pixels (upscaling loses the texture: f002, f006, f034);
MAX_UPSCALE = 2.5
#: the alpha >= 0.5 silhouette is not shaped like the render's rear face (wake-trapped smoke: 8 bad, 0 good above);
WAKE_IOU_MAX = 0.21
#: the smoke does not cover both flanks' bands at once (a symmetric aura; the far-only halo rule above, on all of it);
AURA_FLANK_MIN = 0.45
#: the smoke is visible: mean |dL*| over the visible plume (light smoke shows against the road, dark smoke less);
MIN_DL_BY_POLARITY = {"light": 10.0, "dark": 7.0}
#: the dense core has structure (tile-scale band-pass of the alpha over alpha >= 0.5: a smooth smear has none);
MIN_CORE_BANDPASS = 0.011
#: (round 6b, 2D; replaced in r6c by the 3D rule below and kept as a diagnostic) a plume mostly below the bumper line
#: reaches at least LIFT_MIN_RISE box heights above it.
LIFT_MIN_RISE = 0.30
#: r6c, 3D: a diesel plume lifts -- the 90th-percentile height of the smoke in the trail behind the rear face (the
#: sim's density grid at the render frame, ``height_profile``) is at least LIFT3D_MIN_P90_RISE m above the tailpipe;
#: a low layer of dark smoke on the road reads as a shadow.  The r6c spike (``r6c/_spike``): the r6b physics reached
#: 0.38-0.49 m (three diesel specs, three frames each), the rejected r6c_h2 physics 0.58-1.03 m.  OFF (0.0) in r6c:
#: r6c keeps the r6b physics (coordinator ruling), under which the rule would reject every diesel plume; the lift
#: is still measured and recorded (``quality.lift3d_*``).
LIFT3D_MIN_P90_RISE = 0.0
QUALITY_RULES = ("upscale", "faint", "saturated", "wake_rectangle", "aura", "no_structure", "no_lift3d")


def quality_fails(q: Mapping[str, Any], polarity: str, min_dl_light: float | None = None) -> list[str]:
    """The round-6b quality rules *q* (the measures :func:`make_fake` records) fails, in :data:`QUALITY_RULES`
    order.  *min_dl_light*: the ``faint`` floor for light plumes in place of MIN_DL_BY_POLARITY's (p20 b''s light
    batch: 6)."""
    out = []
    if q["crop_upscale"] > MAX_UPSCALE:
        out.append("upscale")
    min_dl = MIN_DL_BY_POLARITY.get(polarity, MIN_DL_BY_POLARITY["dark"])
    if polarity == "light" and min_dl_light is not None:
        min_dl = float(min_dl_light)
    if q["mean_abs_dL"] < min_dl:
        out.append("faint")
    if q["saturated_share"] > SAT_SHARE_MAX:
        out.append("saturated")
    if q["rear_face_iou"] > WAKE_IOU_MAX:
        out.append("wake_rectangle")
    if q["flank_min"] > AURA_FLANK_MIN:
        out.append("aura")
    if q["core_bandpass"] < MIN_CORE_BANDPASS:
        out.append("no_structure")
    if polarity == "dark" and q.get("lift3d_p90") is not None and q["lift3d_p90"] < LIFT3D_MIN_P90_RISE:
        out.append("no_lift3d")
    return out


def lift3d(rec: Mapping[str, Any]) -> dict[str, float | None]:
    """The render frame's smoke height above the tailpipe (m): the trail's density centroid and its 90th percentile
    (``height_profile`` of the renders, r6c on); ``None`` without a profile."""
    t = (rec.get("height_profile") or {}).get("trail") or {}
    if t.get("p90_z") is None:
        return {"lift3d_centroid": None, "lift3d_p90": None}
    zp = min(float(p["z"]) for p in rec["spec"]["pipes"])
    return {"lift3d_centroid": float(t["centroid_z"]) - zp, "lift3d_p90": float(t["p90_z"]) - zp}


def side_shares(vis: np.ndarray, box: Sequence[float], f_line: float) -> tuple[float, float]:
    """The visible plume's cover of the bands beside the box's left and right flanks (0.3 box widths wide), from a
    quarter of the box height down to its bumper line."""
    bx, by, bw, bh = (float(v) for v in box)
    h, w = vis.shape[:2]
    y0, y1 = int(max(0, by + 0.25 * bh)), int(min(h, by + f_line * bh))
    out = []
    for x0, x1 in ((bx - 0.3 * bw, bx), (bx + bw, bx + 1.3 * bw)):
        a, b = int(max(0, x0)), int(min(w, x1))
        band = vis[y0:y1, a:b]
        out.append(float(band.mean()) if band.size else 0.0)
    return out[0], out[1]


def anchor_line(rec: Mapping[str, Any], fit: Sequence[float], box: Sequence[float], vehicle_type: str | None,
                x: float) -> float:
    """The bumper's bottom at frame column *x*: the box-relative line (:func:`.plume_library.bumper_line`) or, when
    higher, the render's own bumper line mapped by *fit* -- in a three-quarter view the far end of the rear bumper
    (and the far pipe under it) projects above the box-relative line."""
    bx, by, bw, bh = (float(v) for v in box)
    y = by + PL.bumper_line(vehicle_type) * bh
    bl = rec.get("bumper_line")
    if bl and len(bl) == 2:
        (x0, y0), (x1, y1) = (P3.map_point(p, fit) for p in bl)
        if abs(x1 - x0) > 1e-6:
            y = min(y, y0 + (y1 - y0) * (float(x) - x0) / (x1 - x0))
    return y


def fit_close(render_box: Sequence[float], box: Sequence[float], shape: Sequence[int],
              max_stretch: float = P3.MAX_ASPECT_STRETCH) -> tuple[tuple[float, float, float, float] | None, str | None]:
    """The fit (:func:`.plume3d.fit_render`'s ``(sx, sy, tx, ty)``) of a render's vehicle box onto a close-up
    vehicle's *box*, whose left, right and top edges may be cut by the frame (*shape* ``h, w``; an edge within
    EDGE_PX of the frame's counts as cut).  ``(fit, None)`` or ``(None, why)``.

    No edge cut: :func:`.plume3d.fit_render`.  The top cut: one scale from the width, the bottom (ground contact) and
    the left edge kept.  A side cut: one scale from the height, the other side kept (both sides cut: the centres
    aligned).  The top and a side cut: ``truncated_box`` (no extent left to scale by).  The visible part of the box
    larger than the scaled render box allows (by more than *max_stretch*): ``aspect_mismatch``."""
    rx, ry, rw, rh = (float(x) for x in render_box)
    bx, by, bw, bh = (float(x) for x in box)
    fh, fw = float(shape[0]), float(shape[1])
    left, right, top = bx <= EDGE_PX, bx + bw >= fw - EDGE_PX, by <= EDGE_PX
    if not (left or right or top):
        fit = P3.fit_render(render_box, box, max_stretch)
        return fit, (None if fit is not None else "aspect_mismatch")
    if top and (left or right):
        return None, "truncated_box"
    if top:  # width known: the visible height is at most the vehicle's (the frame cut the rest)
        s = bw / max(rw, 1e-6)
        if bh > s * rh * max_stretch:
            return None, "aspect_mismatch"
        return (s, s, bx - s * rx, (by + bh) - s * (ry + rh)), None
    s = bh / max(rh, 1e-6)  # height known: the visible width is at most the vehicle's
    if bw > s * rw * max_stretch:
        return None, "aspect_mismatch"
    if left and right:
        tx = (bx + 0.5 * bw) - s * (rx + 0.5 * rw)
    elif left:
        tx = (bx + bw) - s * (rx + rw)
    else:
        tx = bx - s * rx
    return (s, s, tx, (by + bh) - s * (ry + rh)), None


def make_fake(v: Mapping[str, Any], mask: np.ndarray, rec: Mapping[str, Any], rng: np.random.Generator,
              ranges: Mapping[str, tuple[float, float]], frame: np.ndarray | None = None, *,
              min_dl_light: float | None = None, light_opacity: bool = False,
              ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """One fake: render *rec* placed on vehicle *v* (its instance *mask*), relit, occluded by depth (the near smoke
    over the body, the far smoke behind it: :func:`.plume3d.depth_composite`), camera-matched and JPEG'd.
    ``(result, info)`` -- result ``None`` with ``info["reject"]`` when a rule fails.  p20 b': a close-up vehicle
    (:func:`is_close`) is fitted by :func:`fit_close` (its box may be cut by the frame); *light_opacity* draws a
    light plume's opacity target from OPACITY_TARGET_LIGHT; *min_dl_light* is the light ``faint`` floor."""
    info: dict[str, Any] = {"render": rec["file"], "render_near": rec.get("near_file"), "sim_id": rec["sim_id"]}
    polarity = str(rec["spec"]["soot"].get("polarity", "dark"))
    img = frame if frame is not None else cv2.imread(v["path"], cv2.IMREAD_COLOR)
    fh, fw = img.shape[:2]
    light, alpha = P3.load_render(rec["path"])            # all the smoke
    light_n, alpha_n = P3.load_render(rec["near_path"])   # only the smoke in front of the rear plane
    # density: the plume's visible opacity drawn from the real plumes' (alpha_mean, item-weighted p25-p75); the same
    # gain on both layers (the same smoke made k times as dense)
    # gain; the render's density is set at render time (its probes), so the gain only spreads the opacity -- within
    # GAIN_RANGE, and capped where more of the plume would saturate than SAT_SHARE_MAX
    target = float(rng.uniform(*(OPACITY_TARGET_LIGHT if light_opacity and polarity == "light" else OPACITY_TARGET)))
    k_cap = P3.saturation_cap(alpha, SAT_SHARE_MAX)
    k = min(P3.opacity_gain(alpha, target, lo=GAIN_RANGE[0], hi=GAIN_RANGE[1]), k_cap)
    info.update({"opacity_target": round(target, 3), "opacity_gain": round(k, 3), "saturation_cap": round(k_cap, 3),
                 "density_factor": rec.get("density_factor")})
    if k < GAIN_RANGE[0]:
        return None, {**info, "reject": f"saturated_render(cap={k_cap:.2f})"}
    light, alpha = P3.apply_gain(light, alpha, k)
    light_n, alpha_n = P3.apply_gain(light_n, alpha_n, k)
    bm = P3.border_mass(alpha)
    fade = P3.border_fade(alpha.shape)
    edge = alpha * (1.0 - fade)  # the alpha the render's border fade removes (where the plume is cut by the render)
    alpha, light = alpha * fade, light * fade[..., None]
    alpha_n, light_n = alpha_n * fade, light_n * fade[..., None]
    box = [float(x) for x in v["box"]]
    if is_close(v):
        fit, why = fit_close(rec["vehicle_box"], box, (fh, fw))
        if fit is None:
            return None, {**info, "reject": str(why)}
    else:
        fit = P3.fit_render(rec["vehicle_box"], box)
        if fit is None:
            return None, {**info, "reject": "aspect_mismatch"}
    pipe = rec["pipes"][0] if len(rec["pipes"]) == 1 else min(rec["pipes"], key=lambda p: p["depth"])
    q = P3.map_point(pipe["px"], fit)
    bx, by, bw, bh = box
    if not (bx - 0.02 * bw <= q[0] <= bx + 1.02 * bw) or not (anchor_line(rec, fit, box, v["vehicle_type"], q[0])
                                                              - 0.02 * bh <= q[1] <= by + 1.08 * bh):
        return None, {**info, "reject": f"anchor_off_bumper({q[0]:.0f},{q[1]:.0f})"}
    win = P3.warp_window([alpha, light, alpha_n, light_n, edge], fit, (fh, fw))
    if win is None:
        return None, {**info, "reject": "outside_frame"}
    (a_w0, l_w0, an_w, ln_w, e_w), xy = win
    ego = v.get("ego_line")
    if not isinstance(ego, (int, float)):  # the cache has none for these frames: the by-eye line (dashboard, hood)
        ego = v.get("ego_line_by_eye")
    cut = int(ego) - xy[1] if isinstance(ego, (int, float)) else a_w0.shape[0]
    cut = int(np.clip(cut, 0, a_w0.shape[0]))
    # a plume cut by the render's border shows only where that border lands inside the frame (above the ego line):
    # a near plume running off the frame's bottom is fine, one ending in a fade in mid-road is not
    vbm = float(e_w[:cut].sum()) / max(float((a_w0 + e_w)[:cut].sum()), 1e-6)
    if vbm > MAX_BORDER_MASS:
        return None, {**info, "reject": f"border_mass={vbm:.3f}", "border_mass_render": round(bm, 4)}
    # depth-aware occlusion: inside the real body's mask only the smoke in front of the rear plane shows
    m_w = P3.mask_window(mask, xy, a_w0.shape)
    l_w, a_w, far_w = P3.depth_composite(ln_w, an_w, l_w0, a_w0, m_w)
    a_w[cut:], l_w[cut:], far_w[cut:] = 0.0, 0.0, 0.0  # the ego vehicle (dashboard, hood) is in front of everything
    tot = max(float(a_w.sum()), 1e-6)
    info.update({"far_alpha_share": round(float(far_w.sum()) / tot, 4),
                 "on_body_alpha_share": round(float((a_w * m_w).sum()) / tot, 4),
                 "hidden_far_alpha_share": round(float((m_w * np.clip(a_w0 - an_w, 0.0, 1.0))[:cut].sum())
                                                 / max(float(a_w0[:cut].sum()), 1e-6), 4)})
    sl = P3.scene_light(img, box, ego if isinstance(ego, (int, float)) else None)
    smoke = P3.relight(l_w, sl["sky"], sl["ground"], sl["sun"], rec["spec"]["soot"]["tint"])
    # camera: optics, motion along the plume's travel, noise; the source JPEG quality
    x0c, y0c = int(max(0, bx - 0.2 * bw)), int(max(0, by - 0.2 * bh))
    x1c, y1c = int(min(fw, bx + 1.2 * bw)), int(min(fh, by + 1.4 * bh))
    gray = cv2.cvtColor(img[y0c:y1c, x0c:x1c], cv2.COLOR_BGR2GRAY)
    sig = P3.blur_sigma(gray)
    blur = math.sqrt(max(sig * sig - 0.5 * 0.5, 0.0))
    nz = P3.noise_sigma(gray)
    grain = P3.grain_sigma(gray)
    t_exp = math.exp(rng.uniform(math.log(EXPOSURE_S[0]), math.log(EXPOSURE_S[1])))
    px_per_m = bw / float(rec["spec"]["vehicle"]["width"])
    mlen = float(rec["spec"]["wind"]) * t_exp * px_per_m
    qual = P3.jpeg_quality(v["path"]) or 92
    out, a_full = P3.composite(img, a_w, smoke, xy, blur=blur, motion=(pipe["trail_dir"], mlen), noise=nz, rng=rng,
                               grain=grain)
    jpg = P3.encode_jpeg(out, qual)
    dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    vis = P3.visible_mask(a_full, img, dec)
    st = P3.plume_stats(vis, box)
    info.update({"fit": [round(x, 4) for x in fit], "anchor": [round(q[0], 1), round(q[1], 1)],
                 "travel_dir": pipe["travel_dir"], "trail_dir": pipe["trail_dir"], "pipe_side": pipe.get("side"),
                 "pipe_side_frame": P3.frame_side(q[0], box), "noise_grain": round(grain, 2),
                 "light": {k: (np.round(v_, 4).tolist() if isinstance(v_, np.ndarray) else v_) for k, v_ in sl.items()},
                 "blur_sigma_frame": round(sig, 2), "blur_added": round(blur, 2), "noise_sigma": round(nz, 2),
                 "motion_px": round(mlen, 2), "exposure_s": round(t_exp, 5), "jpeg_quality": qual,
                 "stats": {k: round(float(x), 4) for k, x in (st or {}).items()}, "border_mass_render": round(bm, 4),
                 "border_mass_visible": round(vbm, 4)})
    if st is None or st["area_px"] < MIN_VISIBLE_PX:
        return None, {**info, "reject": "barely_visible"}
    lb = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    la = cv2.cvtColor(dec.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    mdl = float(np.abs(la - lb)[vis].mean())
    info["mean_abs_dL"] = round(mdl, 2)
    if mdl < MIN_DL:
        return None, {**info, "reject": f"faint(dL={mdl:.1f})"}
    # the real ranges' masks never enter the vehicle box (realvid_masks: cut to exclude it), so the fake is measured
    # the same way -- on its visible plume outside the box; the smoke over the body is not counted against it
    st_out = P3.plume_stats(P3.outside_box(vis, box), box)
    info["stats_outside_box"] = {k: round(float(x), 4) for k, x in (st_out or {}).items()}
    ok, miss = P3.stats_in_range(st_out, ranges, STATS_SLACK)
    if not ok:
        return None, {**info, "reject": "stats:" + ",".join(miss)}
    # the halo and body-overlap rules: on the far smoke only (what shows of the smoke behind the rear plane)
    far_full = np.zeros((fh, fw), np.float32)
    x0w, y0w = xy
    far_full[y0w:y0w + far_w.shape[0], x0w:x0w + far_w.shape[1]] = far_w
    vis_far = vis & (far_full >= P3.VISIBLE_ALPHA)
    hl, hr = side_shares(vis_far, box, PL.bumper_line(v["vehicle_type"]))
    info["side_shares_far"] = [round(hl, 3), round(hr, 3)]
    if min(hl, hr) > HALO_SIDE_SHARE:
        return None, {**info, "reject": f"halo_far({hl:.2f},{hr:.2f})"}
    fst = P3.plume_stats(vis_far, box)
    info["far_visible_px"] = int(vis_far.sum())
    info["far_inside_box_share"] = round(float(fst["inside_box_share"]), 4) if fst else 0.0
    if fst is not None and fst["area_px"] >= MIN_VISIBLE_PX // 4 and fst["inside_box_share"] > INSIDE_MAX:
        return None, {**info, "reject": f"far_inside_box={fst['inside_box_share']:.3f}"}
    crop = P3.cver_region(np.where(vis, a_full, 0.0).astype(np.float32), rng)
    if crop is None:
        return None, {**info, "reject": "no_cver_region"}
    info["crop"] = [int(c) for c in crop]
    info["crop_upscale"] = round(P3.crop_upscale(crop), 3)
    if info["crop_upscale"] > 12.0:
        return None, {**info, "reject": "upscale>12"}
    # round 6b's quality rules (all measured, the first failed one named)
    a8 = np.round(a_full * 255.0) / 255.0  # as the fakes' alpha is stored (and the rules were calibrated)
    struct = P3.structure_stats(P3.tile_alpha(a8, crop))
    line = by + PL.bumper_line(v["vehicle_type"]) * bh
    lift = P3.lift_stats(vis, box, line)
    fl, fr = side_shares(vis, box, PL.bumper_line(v["vehicle_type"]))
    rear_face = [P3.map_point(p, fit) for p in rec["rear_face"]] if rec.get("rear_face") else None
    qm = {"crop_upscale": info["crop_upscale"], "mean_abs_dL": mdl, "saturated_share": P3.saturated_share(a8),
          "rear_face_iou": P3.polygon_iou(a8, rear_face) if rear_face else 0.0, "flank_min": min(fl, fr),
          "core_bandpass": struct["core_bandpass"], "below_share": lift["below_share"], "rise": lift["rise"],
          **lift3d(rec),
          # diagnostics (no rule: they did not separate round 6's labels)
          "bandpass": struct["bandpass"], "solidity": struct["solidity"],
          "edge_irregularity": struct["edge_irregularity"], "extent": lift["extent"],
          "dispersion": P3.dispersion(vis, q, pipe["trail_dir"])}
    fails = quality_fails(qm, polarity) if min_dl_light is None else quality_fails(qm, polarity, min_dl_light)
    info["quality"] = {k_: (round(float(x), 4) if x is not None else None) for k_, x in qm.items()}
    info["quality_fails"] = fails
    if fails:
        return None, {**info, "reject": "q:" + fails[0]}
    return {"frame_jpg": jpg, "frame": dec, "alpha": a_full, "tile": P3.tile_of(dec, crop)}, info


def _sim_key(rec: Mapping[str, Any]) -> str:
    """The cap's counter of a render: its sim, or ``<sim>:<variant>`` for a variant's render (p20 b')."""
    var = rec.get("variant")
    return f"{rec['sim_id']}:{var}" if var else rec["sim_id"]


def _use_keys(rec: Mapping[str, Any], v: Mapping[str, Any]) -> list[Any]:
    """The use counters one fake from render *rec* on vehicle *v* bumps: its sim (the cap; per variant), and within
    the sim the source video, the render, the view and the render frame."""
    sid = rec["sim_id"]
    return [_sim_key(rec), (sid, "group", v.get("group")), (sid, "render", rec["view_name"], rec["frame"]),
            (sid, "view", rec["view_name"]), (sid, "frame", rec["frame"])]


def _spread_key(rec: Mapping[str, Any], v: Mapping[str, Any], uses: Mapping[Any, int]) -> tuple[int, ...]:
    """The candidate order for vehicle *v*: least-used sim first, then (within it) a source video not yet used with
    it, an unused render, the least-used view, the least-used render frame."""
    return tuple(uses[k] for k in _use_keys(rec, v))


def _combo(rec: Mapping[str, Any], v: Mapping[str, Any]) -> tuple[Any, ...]:
    """One fake's exact combination: its sim, view, render frame and vehicle (and variant, for a variant's
    render)."""
    base = (rec["sim_id"], rec["view_name"], rec["frame"], v["vid"])
    return base + (rec["variant"],) if rec.get("variant") else base


def _prior_fakes(manifests: Iterable[Path]) -> tuple[set[tuple[Any, ...]], Counter]:
    """Earlier batches' fakes manifests: their fakes' combos (:func:`_combo`) and use counters (:func:`_use_keys`)."""
    combos: set[tuple[Any, ...]] = set()
    uses: Counter = Counter()
    for p in manifests:
        for f in json.loads(Path(p).read_text())["fakes"]:
            rec = {"sim_id": f["sim_id"], "view_name": f["view_name"], "frame": f["frame_no"],
                   "variant": f.get("variant")}
            combos.add(_combo(rec, f["vehicle"]))
            for k in _use_keys(rec, f["vehicle"]):
                uses[k] += 1
    return combos, uses


def cmd_fakes(out: Path, n: int, seed: int, real_stats: Path | None, tries: int = 12,
              min_free_gb: float | None = None, only: Sequence[str] | None = None, *, sim_cap: int | None = None,
              id_offset: int = 0, fakes_json: str = "fakes.json",
              exclude_from: Sequence[Path] = (), per_vehicle: int = 1, polarity_pair: bool = False,
              range_: str = "mid", min_dl_light: float | None = None,
              light_opacity: bool = False) -> list[dict[str, Any]]:
    """*n* fakes, one per vehicle (in ``vehicles.json`` order), at most *sim_cap* (default :data:`SIM_CAP`) per sim
    in this run, each sim's soot colour and views mixed; every fake's render, placement and camera match recorded.
    *only*: the sims to draw from (a batch; default every finished sim).

    A later batch in the same ``fakes/``: ids from ``f<id_offset>``, its own manifest *fakes_json*, and
    *exclude_from* (earlier batches' manifests): a combo (:func:`_combo`) already made there is skipped, and their
    uses count in the spread order (:func:`_spread_key`) but not toward *sim_cap*.  Nothing is written if a file of
    an id this run could write, or the manifest, already exists (:class:`FileExistsError`).

    p20 b' (every default above keeps r6c's fakes byte for byte): *per_vehicle* fakes a vehicle (each a combo of
    its own); *polarity_pair* (needs ``per_vehicle=2``): the two are of opposite polarities -- first the polarity
    with fewer fakes so far (a tie: dark on even vehicle indices), then the other -- and the cap defaults to
    :data:`SIM_CAP_PAIR`; the cap counts per (sim, variant) (:func:`_sim_key`).  *range_* ``close``: the ranges are
    :data:`CLOSE_RANGES` (*real_stats* unused).  *min_dl_light* and *light_opacity*: :func:`make_fake`'s."""
    pair = bool(polarity_pair)
    if pair and int(per_vehicle) != 2:
        raise ValueError(f"polarity_pair needs per_vehicle=2, not {per_vehicle}")
    if int(per_vehicle) < 1 or range_ not in P3.RANGES:
        raise ValueError(f"per_vehicle must be >= 1 and range one of {P3.RANGES}: {per_vehicle}, {range_!r}")
    cap = (SIM_CAP_PAIR if pair else SIM_CAP) if sim_cap is None else int(sim_cap)
    if id_offset < 0 or not fakes_json or Path(fakes_json).name != fakes_json:
        raise ValueError(f"id_offset must be >= 0 and fakes_json a bare file name: {id_offset}, {fakes_json!r}")
    fdir = out / "fakes"
    ids = [f"f{id_offset + i:03d}" for i in range(n)]
    clash = [p for p in [fdir / fakes_json] + [fdir / sub / f"{fid}.{ext}" for fid in ids
                                                for sub, ext in (("frames", "jpg"), ("tiles", "png"), ("alpha", "png"))]
             if p.exists()]
    if clash:
        raise FileExistsError(f"{len(clash)} output file(s) already exist, nothing written (a later batch needs "
                              f"--id-offset and --fakes-json): " + ", ".join(str(p) for p in clash[:6]))
    prior_combos, spread = _prior_fakes(exclude_from)
    vdoc = json.loads((out / "vehicles.json").read_text())
    ranges = kit_ranges(real_stats) if range_ == "mid" else kit_ranges(real_stats, range_)
    recs = load_renders(out, only)
    for sub in ("frames", "tiles", "alpha"):
        (fdir / sub).mkdir(parents=True, exist_ok=True)
    mf_kw: dict[str, Any] = {}  # make_fake's p20 options, passed only when set
    if min_dl_light is not None:
        mf_kw["min_dl_light"] = float(min_dl_light)
    if light_opacity:
        mf_kw["light_opacity"] = True
    uses: Counter = Counter()
    n_pol: Counter = Counter()
    made: set = set()
    rows, rejects = [], []
    vetted_out = vdoc.get("vetted_out", {})  # by-eye vetting: night frames, an ego vehicle's parts in the plume zone
    for vi, v in enumerate(vdoc["vehicles"]):
        if len(rows) >= n:
            break
        if v["vid"] in vetted_out:
            rejects.append({"vid": v["vid"], "reject": "vetted_out:" + vetted_out[v["vid"]]})
            continue
        _check_disk(out, min_free_gb)
        rng = np.random.default_rng([int(seed), 0xFA4E, vi])
        mask = cv2.imread(vdoc["masks"][v["vid"]], cv2.IMREAD_GRAYSCALE)
        mq = mask_quality(mask, v["box"])
        if not mask_ok(mq):  # a partial mask: the far smoke would show over the rest of the body, edged
            rejects.append({"vid": v["vid"], "reject": f"mask_partial(fill={mq['fill']:.2f},"
                                                       f"edge={mq['straight_edge']:.2f})"})
            continue
        img = cv2.imread(v["path"], cv2.IMREAD_COLOR)
        if pair:
            first = ("light" if n_pol["light"] < n_pol["dark"] else "dark" if n_pol["dark"] < n_pol["light"]
                     else ("dark" if vi % 2 == 0 else "light"))
            slots: list[str | None] = [first, "light" if first == "dark" else "dark"]
        else:
            slots = [None] * int(per_vehicle)
        for pol in slots:
            if len(rows) >= n:
                break
            cands = [r for r in recs if _render_ok_for(r, v) and uses[_sim_key(r)] < cap
                     and _combo(r, v) not in prior_combos and _combo(r, v) not in made
                     and (pol is None or _polarity(r) == pol)]
            if not cands:
                rejects.append({"vid": v["vid"], "reject": "no_render_for_view" + (f":{pol}" if pol else "")})
                continue
            # least-used sims first, and within a sim its least-used render, view and frame, and a source video it
            # has not been placed on (spread, counting the earlier batches' uses); then a seeded order
            order = rng.permutation(len(cands))
            cands = sorted((cands[i] for i in order), key=lambda r: _spread_key(r, v, spread))
            done = False
            for rec in cands[:tries]:
                res, info = make_fake(v, mask, rec, rng, ranges, frame=img, **mf_kw)
                if res is None:
                    rejects.append({"vid": v["vid"], **{k: info.get(k) for k in ("render", "reject", "stats",
                                                                                 "quality", "quality_fails")}})
                    continue
                fid = ids[len(rows)]
                (fdir / "frames" / f"{fid}.jpg").write_bytes(res["frame_jpg"])
                cv2.imwrite(str(fdir / "tiles" / f"{fid}.png"), res["tile"])
                cv2.imwrite(str(fdir / "alpha" / f"{fid}.png"), np.round(res["alpha"] * 255).astype(np.uint8))
                for k_ in _use_keys(rec, v):
                    uses[k_] += 1
                    spread[k_] += 1
                made.add(_combo(rec, v))
                n_pol[_polarity(rec)] += 1
                rows.append({"id": fid, "vehicle": v, "mask": vdoc["masks"][v["vid"]], "mask_quality": mq,
                             "spec_soot": rec["spec"]["soot"],
                             "wind": rec["spec"]["wind"], "puff": bool(rec["spec"]["puff"]),
                             "view_name": rec["view_name"], "frame_no": rec["frame"], "t_s": rec["t_s"],
                             **({"variant": rec["variant"]} if rec.get("variant") else {}), **info})
                done = True
                break
            if not done:
                logger.info("vehicle %s: no render passed%s", v["vid"], f" ({pol})" if pol else "")
    doc = {"n": len(rows), "seed": seed, "sim_cap": cap, "id_offset": id_offset,
           "exclude_from": [Path(p).name for p in exclude_from], "sims": sorted({r["sim_id"] for r in recs}),
           "sim_uses": {k: c for k, c in uses.items() if isinstance(k, str)}, "fakes": rows, "rejects": rejects,
           "ranges": ranges, "filter_stats": filter_stats(rejects, rows)}
    if int(per_vehicle) != 1 or pair or range_ != "mid" or min_dl_light is not None or light_opacity:
        doc.update({"per_vehicle": int(per_vehicle), "polarity_pair": pair, "range": range_,
                    "min_dl_light": None if min_dl_light is None else float(min_dl_light),
                    "light_opacity": bool(light_opacity), "polarity_counts": dict(sorted(n_pol.items()))})
    _write_json(fdir / fakes_json, doc)
    return rows


def _polarity(rec: Mapping[str, Any]) -> str:
    """A render record's smoke polarity (a variant's own, :func:`variant_records`)."""
    return str(rec["spec"]["soot"].get("polarity", "dark"))


def filter_stats(rejects: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Placement attempts by outcome: the first rule each rejected one failed (``by_first_rule``; the quality rules
    as ``q:<rule>``), and among the attempts that reached the quality rules, how many failed each one at all
    (``quality_any``: a rejected attempt may fail several)."""
    first = Counter(re.sub(r"[(=].*$", "", str(r.get("reject"))) for r in rejects)
    reached = [r for r in rejects if r.get("quality_fails") is not None] + list(rows)
    anyf = Counter(f for r in reached for f in (r.get("quality_fails") or []))
    return {"attempts": len(rejects) + len(rows), "accepted": len(rows), "by_first_rule": dict(first.most_common()),
            "quality_reached": len(reached), "quality_any": {k: anyf.get(k, 0) for k in QUALITY_RULES}}


# --------------------------------------------------------------------------- #
# reals: grader-screened exhaust frames, cut as c_ver cuts them
# --------------------------------------------------------------------------- #

_YT = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")


def youtube_id(source: Any) -> str | None:
    s = str(source or "")
    if s.startswith("yt:"):
        return s[3:]
    m = _YT.search(s)
    return m.group(1) if m else None


def xscreen_ids(xmap: Path) -> set[str]:
    """The video ids of the x-screen (now in the evaluation pool): never a source of a real crop."""
    doc = json.loads(xmap.read_text())
    return {i for i in (youtube_id(v.get("video")) for v in doc.values() if isinstance(v, dict)) if i}


def best_region(boxes: Mapping[str, Sequence[Sequence[int]]], core: np.ndarray) -> tuple[list[int], str] | None:
    """The c_ver crop (of the index's DB-Net regions, any threshold) holding the most smoke-core pixels."""
    best, key, n_best = None, None, 0
    for thr in sorted(boxes):
        for b in boxes[thr]:
            x0, y0, x1, y1 = (int(v) for v in b)
            n = int((core[y0:y1, x0:x1] > 0).sum())
            if n > n_best:
                best, key, n_best = [x0, y0, x1, y1], thr, n
    return (best, str(key)) if best is not None else None


def real_rows_from_index(index: Path, kept: Path, xids: set[str], excl: Any) -> list[dict[str, Any]]:
    """The p8 index's positive frames outside the x-screen videos and the evaluation exclusion list, each with its
    c_ver crop (:func:`best_region` over the pseudo-label's 255 core)."""
    idx = json.loads(index.read_text())
    kept_ids = set(json.loads(kept.read_text())["kept"])
    rows = []
    for f in idx["frames"]:
        if f["kind"] != "pos" or youtube_id(f["source"]) in xids:
            continue
        why = excl.hits(sha256=[], fields=[str(f.get("source") or ""), str(f.get("path") or "")], rel="")
        if why:
            continue
        m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
        core = (m == 255) if m is not None else np.zeros(tuple(f["shape"]), bool)
        br = best_region(f["boxes"], core)
        n_core = int(core.sum())
        covered = 0 if br is None else int(core[br[0][1]:br[0][3], br[0][0]:br[0][2]].sum())
        if br is not None and covered >= MIN_REGION_CORE * n_core:
            crop, how = br[0], f"dbnet_region@{br[1]}"
        elif f.get("core_box"):  # DB-Net's regions miss the plume: its core's bbox, cut as c_ver cuts a region
            crop, how = list(plus10(f["core_box"], f["shape"])), "core_box+10%"
        else:
            continue
        rows.append({"rid": f["id"], "ref": f["ref"], "path": f["path"], "source": f["source"],
                     "shape": f["shape"], "crop": crop, "crop_from": how, "label_qa_kept": f["id"] in kept_ids})
    return rows


#: A DB-Net region stands for the plume when it holds at least this share of the pseudo-label's core.
MIN_REGION_CORE = 0.25


def plus10(box: Sequence[float], shape: Sequence[int]) -> tuple[int, int, int, int]:
    """A plume box ``(x0, y0, x1, y1)`` grown by 10 % of its size each side and clamped (c_ver's ``_region_crop``)."""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    h, w = int(shape[0]), int(shape[1])
    px, py = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def cmd_dbnet_regions(frames: Sequence[Mapping[str, Any]], grids_dir: Path, threshold: float = 0.4,
                      ) -> dict[str, list[list[int]]]:
    """DB-Net grids (the product's model, :func:`real_frames.dbnet_grids`) and c_ver crops at *threshold* for
    frames (``{"ref", "path"}``) outside the index."""
    from . import real_frames as RF  # noqa: PLC0415

    RF.dbnet_grids(frames, grids_dir)
    out = {}
    for f in frames:
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        g = RF.load_grid(grids_dir, f["ref"], img.shape[:2])
        out[f["ref"]] = [list(b) for b, _m, _r in RF.frame_regions(g, img.shape[:2], threshold)]
    return out


def _spread_sources(rows: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[Mapping[str, Any]]:
    """Up to *n* rows, one a source then a second, ... (round-robin over the sources in a seeded order)."""
    rng = np.random.default_rng([int(seed), 0x4EA1])
    by_src: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r["source"])].append(r)
    srcs = sorted(by_src)
    srcs = [srcs[i] for i in rng.permutation(len(srcs))]
    picked: list[Mapping[str, Any]] = []
    depth = 0
    while len(picked) < n and any(len(by_src[s]) > depth for s in srcs):
        for s in srcs:  # round-robin over sources: one frame each, then a second, ...
            if len(by_src[s]) > depth and len(picked) < n:
                lst = sorted(by_src[s], key=lambda r: (not r.get("label_qa_kept", True), str(r["rid"])))
                picked.append(lst[depth])
        depth += 1
    return picked


def _write_reals(rdir: Path, picked: Sequence[Mapping[str, Any]], seed: int,
                 extra: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    for sub in ("frames", "tiles"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)
    res = []
    for i, r in enumerate(picked):
        img = cv2.imread(str(r["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{r['rid']}: unreadable")
        rid = f"r{i:03d}"
        q = P3.jpeg_quality(r["path"]) or 92
        (rdir / "frames" / f"{rid}.jpg").write_bytes(P3.encode_jpeg(img, q))
        cv2.imwrite(str(rdir / "tiles" / f"{rid}.png"), P3.tile_of(img, r["crop"]))
        res.append({"id": rid, **dict(r), "jpeg_quality": q, "crop_upscale": round(P3.crop_upscale(r["crop"]), 3)})
    _write_json(rdir / "reals.json", {"n": len(res), "seed": seed, "reals": res, **(extra or {})})
    return res


def cmd_reals(out: Path, rows: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """*n* real tiles (one per frame, sources spread): each frame's c_ver crop resized to 256 as the segmenter does,
    the frame itself re-encoded (no metadata) for its context view."""
    rdir = out / "reals"
    for sub in ("frames", "tiles"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)
    return _write_reals(rdir, _spread_sources(rows, n, seed), seed)


#: p20 b': the DEV close-up smoky items that top up the close decoys (BPRIME_DESIGN 4.6; showing DEV frames to
#: graders is development use of DEV).  The caller supplies their rows (``--dev-rows``), in this order.
CLOSE_DECOY_DEV_ITEMS = ("A_pexels_tailpipe_whitesmoke", "C100", "C101", "C102", "A_pexels_dodge_coldstart",
                         "ia smoketypes close-ups")


def cmd_reals_close(out: Path, rows: Sequence[Mapping[str, Any]], dev_rows: Sequence[Mapping[str, Any]],
                    n: int = 40, seed: int = 2026125, *, detect_fn: Any = None, device: str | None = None,
                    sub: str = "reals_close") -> list[dict[str, Any]]:
    """The close kit's decoys (``<sub>/``, laid out as ``reals/``): first the p7 kept positives (*rows* as
    :func:`cmd_reals` takes them, ``label_qa_kept`` true) whose largest road-vehicle box (the product's
    VehicleDetector) covers at least CLOSE_MIN_BOX_SHARE of the frame -- training material, no DEV exposure --
    sources spread; then *dev_rows* (the DEV close-up smoky items, CLOSE_DECOY_DEV_ITEMS) in their order, up to *n*.
    Each decoy records its ``origin`` (``p7_kept`` / ``dev``)."""
    if detect_fn is None:
        from .composite_dataset import _product_detect_fn  # noqa: PLC0415

        detect_fn = _product_detect_fn(device)
    close_rows = []
    for r in rows:
        if r.get("label_qa_kept") is not True:
            continue
        img = cv2.imread(str(r["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{r['rid']}: unreadable")
        boxes = [[float(d["bbox"][k]) for k in ("x", "y", "w", "h")] for d in detect_fn(img)
                 if str(d.get("vehicle_type")) in VEHICLE_TYPES]
        if not boxes:
            continue
        host = max(boxes, key=lambda b: b[2] * b[3])
        share = box_share(host, img.shape[:2])
        if share >= CLOSE_MIN_BOX_SHARE - 1e-12:
            close_rows.append({**dict(r), "origin": "p7_kept", "vehicle_box": host, "box_share": round(share, 4)})
    picked = list(_spread_sources(close_rows, n, seed))
    picked += [{**dict(r), "origin": "dev"} for r in list(dev_rows)[:max(0, n - len(picked))]]
    origins = Counter(str(r["origin"]) for r in picked)
    return _write_reals(out / sub, picked, seed, {"origins": {k: origins[k] for k in ("p7_kept", "dev")},
                                                  "p7_close_candidates": len(close_rows),
                                                  "dev_items": list(CLOSE_DECOY_DEV_ITEMS)})


# --------------------------------------------------------------------------- #
# the blind kit
# --------------------------------------------------------------------------- #

KIT_README = """# Round 6 pilot realism kit

{n} tiles, ids t001-t{n:03d}, in random order.  Some show REAL vehicle exhaust, some show SYNTHETIC smoke added to a
real road frame.  Grade every tile on its own.

Each tile has three files:

* `tiles/tNNN.png` -- the 256 x 256 tile exactly as the smoke model sees it (a crop of the frame, resized);
* `frames/tNNN.jpg` -- the full frame the tile was cut from, no overlays;
* `panels/tNNN.jpg` -- the two side by side (tile left, frame right), for convenience.

## Rubric (per tile)

| field | values | meaning |
|---|---|---|
| `real_or_fake` | `real` / `fake` | your call: is the smoke in this tile real or synthetic? |
| `realism` | `pass` / `fail` | `fail` = it would look wrong to a person who knows what tailpipe smoke looks like |
| `placement` | `ok` / `wrong` | `ok` = it comes from the tailpipe (or the vehicle's exhaust outlet) and lies where real exhaust \
would: smoke trailing towards the camera may cover the bumper and the lower rear, in front of the body, as real \
exhaust does; `wrong` = wrong source, detached, or where it could not be (seen through the body, or on the body \
with nothing leading to it from the pipe) |
| `shape` | `ok` / `tube` / `worm` / `blob` / `inkblot` / `other` | the plume's shape as it reads in the tile and the frame |
| `note` | short text | what made you decide (required for any `fail`, `wrong` or non-`ok` shape) |

Judge the smoke, not the photo: frames come from different cameras and sources (dashcams, phone and web photos), so
the scene alone does not tell real from fake -- grade `realism`, `placement` and `shape` on the smoke itself, whatever
you answered for `real_or_fake`.  Use the full frame for placement (where the smoke comes from, whether it lies in
front of the body or behind it) and the tile for texture and shape.

Write your answers into a copy of `answers_template.json` (one object per tile id; every field filled) and name it
`answers_<grader>.json`.
"""


#: p20 b': the close batch's README -- the r6c rubric above, unchanged, plus the close-up rubric (BPRIME_DESIGN 4.6).
CLOSE_RUBRIC = (
    "texture at full resolution: filaments and turbulent wisps, not a soft smear",
    "the smoke starts at a visible tailpipe outlet",
    "focus consistent with the bumper (smoke at the pipe as sharp as the bumper, smoke near the camera softer, "
    "never sharper than the frame)",
    "lighting consistent with the paint (sun side, shade side)",
    "in front of the body where it trails toward the camera, never seen through it",
    "no edge where the render ends",
)
KIT_README_CLOSE = KIT_README + """
## Close-up additions (this kit: vehicles filmed from close by)

On top of the rubric above, a close-up plume passes `realism` and `placement` only with all of these (name the one
that fails in your `note`):

""" + "".join(f"* {line};\n" for line in CLOSE_RUBRIC) + """
The real tiles in this kit are close-up exhaust crops too.
"""
#: The kits' READMEs by rubric.
KIT_READMES = {"mid": KIT_README, "close": KIT_README_CLOSE}


#: The pilot's pass rule (coordinator ruling): on the fakes, from each grader.  ``real_or_fake`` accuracy is a
#: diagnostic only -- the reals are mostly web photos, the fakes dashcam frames, so the scene can give a fake away.
PILOT_GATE = {"fakes_realism_pass_min": 0.95, "fakes_placement_ok_min": 0.95, "graders": "each of both",
              "real_or_fake": "diagnostic only"}


def _panel(tile: np.ndarray, frame: np.ndarray, h: int = 512) -> np.ndarray:
    t = cv2.resize(tile, (h, h), interpolation=cv2.INTER_LINEAR)
    s = h / float(frame.shape[0])
    f = cv2.resize(frame, (max(1, int(round(frame.shape[1] * s))), h),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    gap = np.full((h, 12, 3), 255, np.uint8)
    return np.hstack([t, gap, f])


def load_allow(spec: str | Path | None) -> list[str] | None:
    """An allow-list of fake ids: a JSON file (a list, or a dict with ``ids`` or ``pass``), a text file (one id a
    line), or a comma-separated string; ``None`` for none."""
    if spec is None:
        return None
    p = Path(str(spec))
    if p.is_file():
        txt = p.read_text()
        try:
            doc = json.loads(txt)
        except json.JSONDecodeError:
            return [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
        if isinstance(doc, dict):
            doc = doc.get("ids", doc.get("pass"))
        return [str(x) for x in doc]
    return [x.strip() for x in str(spec).split(",") if x.strip()]


def sample_fakes(ids: Sequence[str], n: int | None, sample_seed: int) -> list[str]:
    """*n* of *ids* (sorted first, so the draw depends on the set and the seed only), in id order; all when *n* is
    ``None`` or at least their number."""
    pool = sorted(set(ids))
    if n is None or n >= len(pool):
        return pool
    rng = np.random.default_rng([int(sample_seed), 0x5A3])
    return sorted(pool[i] for i in rng.permutation(len(pool))[:int(n)])


def cmd_kit(out: Path, seed: int, *, allow: Sequence[str] | None = None, n_fakes: int | None = None,
            sample_seed: int | None = None, name: str = "pilot_kit", key_name: str = "pilot_key.json",
            fakes_json: str = "fakes.json", rubric: str = "mid", decoys: str = "reals") -> dict[str, Any]:
    """The blind kit (``<name>/``: tiles, frames, panels, README, answers template) and its key outside it
    (``_key/<key_name>``).  The fakes: all of ``fakes/<fakes_json>`` (a batch's manifest), or those on the *allow*
    list (a filter grader's passes), and of them a seeded random *n_fakes* (*sample_seed*; the gate kit: 40 of the
    filter-passed fakes); the reals: all.  *seed* orders the items.  p20 b': *rubric* ``close`` writes
    :data:`KIT_README_CLOSE`; *decoys* is the folder under *out* the reals come from (``reals_close``:
    :func:`cmd_reals_close`)."""
    if rubric not in KIT_READMES:
        raise ValueError(f"rubric {rubric!r}: not one of {sorted(KIT_READMES)}")
    if not decoys or Path(decoys).name != decoys:
        raise ValueError(f"decoys must be a folder name under --out: {decoys!r}")
    fakes_all = json.loads((out / "fakes" / fakes_json).read_text())["fakes"]
    known = {f["id"] for f in fakes_all}
    pool = sorted(known) if allow is None else [i for i in allow if i in known]
    missing = sorted(set(allow or ()) - known)
    if missing:
        raise ValueError(f"allow-list ids not among the fakes: {missing[:10]}")
    chosen = set(sample_fakes(pool, n_fakes, seed if sample_seed is None else sample_seed))
    fakes = [f for f in fakes_all if f["id"] in chosen]
    reals = json.loads((out / decoys / "reals.json").read_text())["reals"]
    items = [("fake", f["id"]) for f in fakes] + [("real", r["id"]) for r in reals]
    rng = np.random.default_rng([int(seed), 0xB11D])
    order = [items[i] for i in rng.permutation(len(items))]
    kit = out / name
    if kit.exists():
        shutil.rmtree(kit)
    for sub in ("tiles", "frames", "panels"):
        (kit / sub).mkdir(parents=True, exist_ok=True)
    by_id = {("fake", f["id"]): f for f in fakes}
    by_id.update({("real", r["id"]): r for r in reals})
    key, template = {}, {}
    for k, (kind, iid) in enumerate(order, start=1):
        tid = f"t{k:03d}"
        src = out / ("fakes" if kind == "fake" else decoys)
        tile = cv2.imread(str(src / "tiles" / f"{iid}.png"), cv2.IMREAD_COLOR)
        fjpg = (src / "frames" / f"{iid}.jpg").read_bytes()
        frame = cv2.imdecode(np.frombuffer(fjpg, np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(kit / "tiles" / f"{tid}.png"), tile)
        (kit / "frames" / f"{tid}.jpg").write_bytes(fjpg)
        cv2.imwrite(str(kit / "panels" / f"{tid}.jpg"), _panel(tile, frame), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        rec = by_id[(kind, iid)]
        if kind == "fake":
            v = rec["vehicle"]
            key[tid] = {"kind": "fake", "id": iid, "sim_id": rec["sim_id"], "render": rec["render"],
                        "soot": rec["spec_soot"]["kind"], "view": v["view"], "vehicle_type": v["vehicle_type"],
                        "background": v["key"], "group": v["group"], "crop": rec["crop"],
                        "crop_upscale": rec["crop_upscale"]}
        else:
            key[tid] = {"kind": "real", "id": iid, "ref": rec["ref"], "source": rec["source"],
                        "family": rec.get("family"), "crop": rec["crop"], "crop_from": rec["crop_from"],
                        "crop_upscale": rec["crop_upscale"]}
        template[tid] = {"real_or_fake": "", "realism": "", "placement": "", "shape": "", "note": ""}
    (kit / "README.md").write_text(KIT_READMES[rubric].format(n=len(order)))
    _write_json(kit / "answers_template.json", template)
    kdoc = {"schema": "asg.r6_pilot_key/1", "seed": seed, "n": len(order), "kit": name,
            "counts": dict(Counter(v["kind"] for v in key.values())),
            "fakes_from": {"allow_list": allow is not None, "pool": len(pool), "n_fakes": n_fakes,
                           "sample_seed": sample_seed, "chosen": sorted(chosen)},
            "gate": PILOT_GATE, "items": key}
    if rubric != "mid" or decoys != "reals":
        kdoc.update({"rubric": rubric, "decoys": decoys})
    _write_json(out / "_key" / key_name, kdoc)
    return key


def cmd_owner_preview(out: Path, n: int = 12, seed: int = 0, width: int = 640) -> Path:
    """One sheet of *n* fakes in full frame, no overlays (a 4-wide grid), spread over sims, soot kinds and views."""
    fakes = json.loads((out / "fakes" / "fakes.json").read_text())["fakes"]
    rng = np.random.default_rng([int(seed), 0x0E1])
    order = [fakes[i] for i in rng.permutation(len(fakes))]
    picked: list[dict[str, Any]] = []
    for key in ("sim_id", None):  # distinct sims first, then fill
        for f in order:
            if len(picked) >= n:
                break
            if f in picked or (key and any(p[key] == f[key] for p in picked)):
                continue
            picked.append(f)
    cells = []
    for f in picked:
        img = cv2.imread(str(out / "fakes" / "frames" / f"{f['id']}.jpg"), cv2.IMREAD_COLOR)
        s = width / float(img.shape[1])
        cells.append(cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA))
    hmax = max(c.shape[0] for c in cells)
    cells = [np.vstack([c, np.full((hmax - c.shape[0], width, 3), 255, np.uint8)]) for c in cells]
    while len(cells) % 4:
        cells.append(np.full((hmax, width, 3), 255, np.uint8))
    gap = 8
    rows = []
    for i in range(0, len(cells), 4):
        parts = []
        for c in cells[i:i + 4]:
            parts += [c, np.full((hmax, gap, 3), 255, np.uint8)]
        rows += [np.hstack(parts[:-1]), np.full((gap, 4 * width + 3 * gap, 3), 255, np.uint8)]
    sheet = np.vstack(rows[:-1])
    path = out / "owner_preview.jpg"
    cv2.imwrite(str(path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    _write_json(out / "_key" / "owner_preview_key.json", {"ids": [f["id"] for f in picked],
                                                         "sims": [f["sim_id"] for f in picked]})
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("step", choices=("specs", "sims", "vehicles", "masks", "fakes", "reals", "kit", "preview",
                                    "vehicles_stock", "reals_close"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026121)
    p.add_argument("--blender", default=shutil.which("blender") or "blender")
    p.add_argument("--only", default=None, help="sims / fakes: only these sims (s000,s001,...)")
    p.add_argument("--threads", type=int, default=BLENDER_THREADS, help="sims: Blender threads (0 = every core)")
    p.add_argument("--mem-cap-gb", type=float, default=MEM_CAP_GB, help="sims: stop a sim past this resident size")
    p.add_argument("--tries", type=int, default=12, help="fakes: renders tried per vehicle (default 12)")
    p.add_argument("--sim-cap", type=int, default=None,
                   help=f"fakes: most fakes per sim in this run (default {SIM_CAP})")
    p.add_argument("--id-offset", type=int, default=0, help="fakes: number the fakes from f<N> (default 0)")
    p.add_argument("--fakes-json", default="fakes.json",
                   help="fakes: the manifest written under fakes/; kit: the manifest read from there")
    p.add_argument("--exclude-from", type=Path, action="append", default=None,
                   help="fakes: an earlier batch's manifest (repeatable): its combos are skipped, its uses spread")
    p.add_argument("--allow", default=None,
                   help="kit: the fake ids allowed (a JSON list / {ids|pass: [...]}, a text file, or a,b,c)")
    p.add_argument("--n-fakes", type=int, default=None, help="kit: a seeded random this many of the allowed fakes")
    p.add_argument("--sample-seed", type=int, default=None, help="kit: the seed of that sample (default --seed)")
    p.add_argument("--kit-name", default="pilot_kit", help="kit: its directory under --out")
    p.add_argument("--key-name", default="pilot_key.json", help="kit: its key's file name under _key/")
    p.add_argument("--profile", default="r6c", help="specs: the physics profile (r6b, r6c, r6c_h2)")
    p.add_argument("--per-group", type=int, default=1, help="vehicles: at most this many per source video")
    p.add_argument("--min-free-gb", type=float, default=None,
                   help=f"fakes: stop below this much free disk (default {MIN_FREE_GB})")
    p.add_argument("--cache", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--avoid-groups", default="")
    p.add_argument("--sam", type=Path)
    p.add_argument("--real-stats", type=Path)
    p.add_argument("--rows", type=Path, help="reals: the chosen real crops ({'rows': [...]}, each crop and its origin)")
    # p20 b'
    p.add_argument("--range", default="mid", choices=P3.RANGES, help="specs / fakes: mid (r6c) or close (p20 b')")
    p.add_argument("--soot-mix", default="r6c", choices=sorted(P3.SOOT_MIXES),
                   help="specs: the (soot, class) cycle (plume3d.SOOT_MIXES)")
    p.add_argument("--backgrounds", type=Path, help="vehicles_stock: the QA'd stock frames (backgrounds.json)")
    p.add_argument("--device", default=None, help="vehicles_stock / reals_close: the vehicle detector's device")
    p.add_argument("--per-vehicle", type=int, default=1, help="fakes: fakes a vehicle (default 1)")
    p.add_argument("--polarity-pair", action="store_true",
                   help="fakes: two a vehicle of opposite polarities (needs --per-vehicle 2)")
    p.add_argument("--min-dl-light", type=float, default=None,
                   help=f"fakes: the faint floor for light plumes (default {MIN_DL_BY_POLARITY['light']})")
    p.add_argument("--light-opacity", action="store_true",
                   help=f"fakes: light plumes' opacity target from {OPACITY_TARGET_LIGHT}")
    p.add_argument("--rubric", default="mid", choices=sorted(KIT_READMES), help="kit: the README's rubric")
    p.add_argument("--decoys", default="reals", help="kit: the reals' folder under --out (reals_close for close)")
    p.add_argument("--dev-rows", type=Path, help="reals_close: the DEV close-up items' rows ({'rows': [...]})")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "specs":
        try:
            cmd_specs(out, a.n or 16, a.seed, a.start, profile=a.profile, range_=a.range, soot_mix=a.soot_mix)
        except FileExistsError as e:
            print(f"specs: {e}", file=sys.stderr)
            return 2
    elif a.step == "sims":
        cmd_sims(out, a.blender, a.only.split(",") if a.only else None, threads=a.threads,
                 mem_cap_gb=a.mem_cap_gb)
    elif a.step == "vehicles":
        cmd_vehicles(out, a.cache, a.data_root, a.n or 72, a.seed,
                     [g for g in a.avoid_groups.split(",") if g], per_group=a.per_group)
    elif a.step == "masks":
        cmd_masks(out, a.sam)
    elif a.step == "fakes":
        try:
            cmd_fakes(out, a.n or 40, a.seed, a.real_stats, tries=a.tries, min_free_gb=a.min_free_gb,
                      only=a.only.split(",") if a.only else None, sim_cap=a.sim_cap, id_offset=a.id_offset,
                      fakes_json=a.fakes_json, exclude_from=a.exclude_from or (), per_vehicle=a.per_vehicle,
                      polarity_pair=a.polarity_pair, range_=a.range, min_dl_light=a.min_dl_light,
                      light_opacity=a.light_opacity)
        except FileExistsError as e:
            print(f"fakes: {e}", file=sys.stderr)
            return 2
    elif a.step == "reals":
        doc = json.loads(a.rows.read_text())
        cmd_reals(out, doc["rows"] if isinstance(doc, dict) else doc, a.n or 40, a.seed)
    elif a.step == "kit":
        cmd_kit(out, a.seed, allow=load_allow(a.allow), n_fakes=a.n_fakes, sample_seed=a.sample_seed,
                name=a.kit_name, key_name=a.key_name if a.key_name.endswith(".json") else a.key_name + ".json",
                fakes_json=a.fakes_json, rubric=a.rubric, decoys=a.decoys)
    elif a.step == "preview":
        print(cmd_owner_preview(out, a.n or 12, a.seed))
    elif a.step == "vehicles_stock":
        cmd_vehicles_stock(out, a.backgrounds, a.sam, device=a.device)
    elif a.step == "reals_close":
        rows = json.loads(a.rows.read_text())
        dev = json.loads(a.dev_rows.read_text()) if a.dev_rows else []
        cmd_reals_close(out, rows["rows"] if isinstance(rows, dict) else rows,
                        dev["rows"] if isinstance(dev, dict) else dev, a.n or 40, a.seed, device=a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
