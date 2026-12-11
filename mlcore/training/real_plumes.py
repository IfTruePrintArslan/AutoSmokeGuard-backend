"""Round 5 (ruling 73): a library of REAL vehicle-exhaust plumes, cut from real photos and frames.

Every round since r4 failed the in-frame realism gate (G5) on the simulated / procedural plume density (tubes, worms,
blobs, ink-blot stains).  Round 5 keeps r4's placement, lighting, label arms, negatives and backgrounds and replaces
the density by real plumes.  Three builder steps, each feeding a graded sheet (the builder never grades), after the
pool:

0. **pool** (:func:`select_pool`, ruling 76), generic over screen sources (``s2`` scraped photos, ``x`` extra video
   frames, ``bgx`` road frames; one spec entry each): a frame is eligible when its screen grade is ``exhaust``,
   ``real_photo`` is not false, ``cutout`` is ``good`` and ``conf`` >= 2 (ruling 78, x: also ``emitter`` tailpipe and
   ``vapour`` false; or when the spec lists its id), and no grader note mentions condensation / vapour (NOTE_DROP:
   cold-weather vapour is not smoke).  Its source is the first set field of the spec's ``source_fields`` (s2: the
   manifest's ``from_video``, else ``page_url``; x: ``video``), one source across screens (:func:`source_key`).  The
   plume-box stage keeps at most the source's box cap of frames (s2 5, x 10), the most different (farthest-point over
   pHash and time); the library keeps at most its element cap (s2 3, x 10 -- a video in both: 10 in all), again the
   most different (:func:`cap_elements`: over the alpha's shape, scale, polarity and colour).

1. **plume-box sheets** (:func:`make_plumebox_sheets`; ids ``p_NNNN``): one sheet per source frame -- the frame
   clean, and again under a lettered grid (GRID_COLS x GRID_ROWS, columns A-L, rows 1-8).  Graders answer
   ``plume_cells`` (the cells covering the whole plume), ``exhaust_cell`` (where it leaves the vehicle),
   ``vehicle_cells``, ``emitter`` (``tailpipe`` / ``stack``) and ``status`` ``ok`` / ``skip`` (README_PLUMEBOX).  No
   detector proposes anything: DB-Net's flags on the expansion frames were ~69% false.  Every element is tagged with
   its emitter (the graders'; when they disagree or are silent, :func:`emitter_of` from the geometry); generator 5.0.0
   v1 places ``tailpipe`` elements only, ``stack`` ones stay in the library.
2. **matte extraction** (:func:`extract_plume`) inside the graded cells (dilated by DILATE_CELLS of a cell):
   * the **background** behind the plume is filled from the region's boundary by push-pull interpolation
     (:func:`fill_from_boundary`: a pyramid of masked averages, coarse-to-fine) -- smooth, so it never drags a
     boundary edge or texture across the region (diffusion / exemplar inpainting smear or copy structure into
     large holes); the fill is **verified** on the frame itself: a band of FILL_CHECK_CELLS around the region is
     hidden, filled the same way and compared with what is there (``fill_err``, relative);
   * **alpha and smoke colour** from the compositing model ``I = a S + (1 - a) B`` in linear light: the plume's
     polarity is the sign of its luminance change; the smoke colour ``S`` starts at the scene's light times the
     generator's own albedo (soot SOOT_ALBEDO_MID of the frame's ambient for a darkening plume, mist
     MIST_ALBEDO_MID of the local light for a lightening one), ``a`` is the projection of ``I - B`` on ``S - B``,
     then ``S`` is re-estimated as a low-frequency field from the dense pixels (blended with the prior) and ``a``
     solved again; ``a`` is clipped to [0, 1] and smoothed by a confidence-weighted Gaussian (pixels where
     ``|S - B|`` is small -- dark soot over dark asphalt -- carry little weight), feathered at the region's edge;
   * no alpha on the source vehicle above the exhaust (the vehicle cells above the anchor are held as background);
   * stored at native resolution: alpha (16-bit PNG), the smoke colour (mean and an 8 x 8 field, linear), the exhaust
     **anchor** (the plume pixel nearest the vehicle inside the exhaust cell) and the **direction** (anchor to the
     plume's alpha-weighted centroid);
   * automatic **rejects** (REJECT): alpha copying background structure (the correlation of the raw alpha's
     gradient with the frame's fine edges inside the region), text / overlay-like structure, too little alpha, a
     plume cut by the region's border on the side away from the exhaust, a large model residual, an unverified fill.
3. **element QA sheets** (:func:`make_element_sheets`; ids ``e_NNNN``): each element over mid-grey and over two
   clean road backgrounds (anchored under a by-eye rear source vehicle, re-lit to that scene), next to its source
   crop; graders answer ``pass`` / ``doubtful`` / ``fail`` and a reason.

CLI (``python -I``: the frames are downloaded data)::

    python -m mlcore.training.real_plumes plumebox --sources SRC.json --data-root ROOT --sheets DIR --key KEY.json
    python -m mlcore.training.real_plumes extract --key KEY.json --answers A.json [B.json] --data-root ROOT --out LIB
    python -m mlcore.training.real_plumes elements --lib LIB --cache CACHE --sheets DIR --key KEY.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import composite_dataset as C
from . import plume_library as PL

logger = logging.getLogger("asg.ml")

GRID_COLS, GRID_ROWS = 12, 8
COL_NAMES = "ABCDEFGHIJKL"
PLUMEBOX_SCHEMA = "asg.r5_plumebox_key/1"
ELEMENT_SCHEMA = PL.ELEMENT_SCHEMA
ELEMENT_KEY_SCHEMA = "asg.r5_element_key/1"
SHEET_W, MARGIN, BAR = 1600, 30, 30

#: Extraction (see the module docstring); lengths in grid cells (the mean of a cell's width and height).
DILATE_CELLS = 0.15
RING_CELLS = 0.6
FILL_CHECK_CELLS = 0.25
FEATHER_CELLS = 0.12
SOOT_ALBEDO_MID = float(np.mean(C.SOOT_ALBEDO))
MIST_ALBEDO_MID = float(np.mean(C.MIST_ALBEDO))
S_PRIOR_WEIGHT = 0.5
ALPHA_SMOOTH_CELLS = 0.02
#: Rejects: name -> threshold (see :func:`extract_plume`).
REJECT = {"thin_snr": 3.0, "copies_background": 0.45, "text_overlay": 0.10, "thin_mass": 0.04, "thin_peak": 0.10,
          "cut_at_border": 0.30, "residual": 0.55, "fill_unverified": 0.35}


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #

_CELL_RE = re.compile(r"^([A-La-l])\s*([1-8])$")


def parse_cell(tok: str) -> tuple[int, int]:
    """``"F5"`` -> ``(5, 4)`` (column, row; 0-based)."""
    m = _CELL_RE.match(str(tok).strip())
    if not m:
        raise ValueError(f"not a grid cell: {tok!r} (columns A-L, rows 1-8)")
    return COL_NAMES.index(m.group(1).upper()), int(m.group(2)) - 1


def parse_cells(spec: str | Sequence[str] | None) -> set[tuple[int, int]]:
    """Cells of ``"F5:H7, I6"`` (a range is the rectangle between its two corners; ``-`` works as ``:``) or a list of
    such strings."""
    if not spec:
        return set()
    toks = [spec] if isinstance(spec, str) else list(spec)
    out: set[tuple[int, int]] = set()
    for t in toks:
        for part in re.split(r"[,;]+|\s+(?![:\-])(?<![:\-]\s)", str(t).strip()):
            part = part.strip()
            if not part:
                continue
            if re.search(r"[:\-]", part):
                a, b = (parse_cell(x) for x in re.split(r"\s*[:\-]\s*", part, maxsplit=1))
                for c in range(min(a[0], b[0]), max(a[0], b[0]) + 1):
                    for r in range(min(a[1], b[1]), max(a[1], b[1]) + 1):
                        out.add((c, r))
            else:
                out.add(parse_cell(part))
    return out


def cell_rect(cell: tuple[int, int], shape: Sequence[int]) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of a cell in frame px."""
    h, w = int(shape[0]), int(shape[1])
    c, r = cell
    return (int(round(c * w / GRID_COLS)), int(round(r * h / GRID_ROWS)),
            int(round((c + 1) * w / GRID_COLS)), int(round((r + 1) * h / GRID_ROWS)))


def cells_mask(cells: Iterable[tuple[int, int]], shape: Sequence[int]) -> np.ndarray:
    m = np.zeros((int(shape[0]), int(shape[1])), bool)
    for cell in cells:
        x0, y0, x1, y1 = cell_rect(cell, shape)
        m[y0:y1, x0:x1] = True
    return m


def cell_px(shape: Sequence[int]) -> float:
    return 0.5 * (float(shape[1]) / GRID_COLS + float(shape[0]) / GRID_ROWS)


# --------------------------------------------------------------------------- #
# 0. pool (ruling 76)
# --------------------------------------------------------------------------- #

POOL_SCHEMA = "asg.r5_pool/1"
#: A grader note matching this is white condensation / vapour, not smoke (ruling 76).
NOTE_DROP = re.compile(r"condens|vapo", re.I)
BOX_CAP_PER_SOURCE = 5
ELEMENT_CAP_PER_SOURCE = 3
#: Words of a screen grade's ``where`` / ``note`` that hint at a high stack (a hint only: the plume-box graders tag).
STACK_HINT = re.compile(r"\bstacks?\b|rolling coal|above the cab|roof[- ]level|smoke ?stack", re.I)


def grade_eligible(g: Mapping[str, Any], min_conf: int = 2, cutout: Sequence[str] | None = ("good",)) -> bool:
    """Ruling 76: an ``exhaust`` grade, ``real_photo`` not false, ``cutout`` in *cutout* (``good``; None: any grade,
    ruling 80 -- real frames need no cut-out), ``conf`` >= *min_conf*."""
    return (str(g.get("verdict", "")).lower() == "exhaust" and g.get("real_photo") is not False
            and (cutout is None or str(g.get("cutout", "")).lower() in cutout)
            and int(g.get("conf") or 0) >= min_conf)


def _load_items(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text())
    return d["items"] if isinstance(d, dict) and isinstance(d.get("items"), dict) else d


def _resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else base / q


_YT = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/)|youtu\.be/)([A-Za-z0-9_-]{6,})")


def source_key(value: str) -> str:
    """A source's identity across screens (ruling 78: one video may feed s2 and x): ``yt:<id>`` for a YouTube URL,
    else the value itself."""
    m = _YT.search(str(value))
    return f"yt:{m.group(1)}" if m else str(value)


def pool_candidates(spec: Mapping[str, Any], base: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The eligible frames of one screen source.  *spec*: ``name``; ``map`` (screen id -> ``{id, <rel_field>,
    sha256, ...}``); ``grades`` (answer files, ``{"items": {screen id: grade}}``; every grader's grade must pass) and /
    or ``ids`` (screen ids taken as eligible -- the note rule still applies when graded); ``require`` (more grade
    fields and their allowed values, e.g. ruling 78's ``{"emitter": ["tailpipe"], "vapour": [false]}``); ``root``
    (where ``rel_field`` is relative to); ``rel_field`` (default ``file``, else ``rel``) or ``frame_template`` (e.g.
    ``"{sid}.jpg"``); ``cutout`` (the allowed cut-out grades, default ``["good"]``; ``"any"``: every grade, ruling
    80); optional ``manifest`` (jsonl, joined on the map's ``id`` by ``manifest_key``); ``source_fields``
    (the first set one is the source, :func:`source_key`); optional ``source_window`` (a field that refines the
    source, e.g. a recording's 300 s window, ruling 74); ``time_field`` (the frame's time in its video, s);
    ``element_cap`` / ``box_cap`` (per source; a source in several screens takes the largest).  Paths are relative to
    *base* unless absolute."""
    base = Path(base)
    name = str(spec["name"])
    key = _load_items(_resolve(base, spec["map"]))
    grades: dict[str, list[Mapping[str, Any]]] = {}
    for gp in spec.get("grades", []):
        for sid, g in _load_items(_resolve(base, gp)).items():
            grades.setdefault(sid, []).append(g)
    manifest: dict[str, Mapping[str, Any]] = {}
    if spec.get("manifest"):
        mk = spec.get("manifest_key", "id")
        for line in _resolve(base, spec["manifest"]).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                manifest[str(r[mk])] = r
    listed = set(spec.get("ids") or [])
    require = {k: list(v) for k, v in (spec.get("require") or {}).items()}
    cut = spec.get("cutout", ["good"])
    cut = None if cut == "any" else tuple(str(c).lower() for c in cut)
    root = _resolve(base, spec.get("root", "."))
    first = next(iter(key.values()), {})
    rel_field = spec.get("rel_field") or ("file" if "file" in first else ("rel" if "rel" in first else None))
    template = spec.get("frame_template")
    fields = list(spec.get("source_fields") or ["source_id"])
    tfield = spec.get("time_field", "frame_time")
    caps = {"element_cap": int(spec.get("element_cap", ELEMENT_CAP_PER_SOURCE)),
            "box_cap": int(spec.get("box_cap", BOX_CAP_PER_SOURCE))}
    out, why = [], Counter()
    for sid in sorted(key):
        gs = grades.get(sid, [])
        if sid in listed:
            ok = True
        elif spec.get("ids") is not None and not spec.get("grades"):
            continue
        else:
            ok = bool(gs) and all(grade_eligible(g, int(spec.get("min_conf", 2)), cut)
                                  and all(g.get(f) in allowed for f, allowed in require.items()) for g in gs)
        if not ok:
            why["not_eligible"] += 1
            continue
        notes = " ".join(f"{g.get('note', '')} {g.get('where', '')}" for g in gs)
        if NOTE_DROP.search(" ".join(str(g.get("note", "")) for g in gs)):
            why["vapour_note"] += 1
            continue
        it = key[sid]
        rec = {**manifest.get(str(it.get("id")), {}), **it}
        src = next((source_key(rec[f]) for f in fields if rec.get(f)), None)
        if src is None:
            raise ValueError(f"{name}:{sid} has none of the source fields {fields}")
        if spec.get("source_window") and rec.get(spec["source_window"]):
            src = f"{src}#{rec[spec['source_window']]}"
        path = root / (template.format(sid=sid, **{k: v for k, v in it.items() if isinstance(v, str)})
                       if template else it[rel_field])
        out.append({"ref": f"{name}:{sid}", "screen": name, "screen_id": sid, "id": it.get("id"),
                    "path": str(path), "sha256": it.get("sha256"), "source": src,
                    "frame_time": rec.get(tfield), "grades": gs, **caps,
                    "emitter_graded": next((g.get("emitter") for g in gs if g.get("emitter") in ("tailpipe", "stack")),
                                           None),
                    "stack_hint": bool(STACK_HINT.search(notes))})
        why["eligible"] += 1
    return out, {"screen": name, **dict(why), "sources": len({c["source"] for c in out})}


def _phash_bits(path: str) -> np.ndarray:
    """64-bit DCT pHash (32 x 32 grey, the 8 x 8 low frequencies but the DC, against their median) as 0 / 1."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"{path} unreadable")
    d = cv2.dct(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    return (d > np.median(d[1:])).astype(np.float32)


def farthest_first(desc: np.ndarray, k: int, first: int = 0) -> list[int]:
    """*k* rows of *desc* (n x d) by farthest-point sampling from row *first* (Euclidean): the most different
    subset, greedily."""
    n = len(desc)
    if n <= k:
        return list(range(n))
    picked = [first]
    dmin = np.linalg.norm(desc - desc[first], axis=1)
    while len(picked) < k:
        j = int(np.argmax(dmin))
        picked.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(desc - desc[j], axis=1))
    return picked


def frame_descriptor(cands: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Ruling 78: spread over time plus pHash distance -- squared distance = pHash Hamming / 64 + (time gap / the
    source's time span)^2."""
    ph = np.stack([_phash_bits(c["path"]) for c in cands]) / 8.0
    t = np.array([float(c.get("frame_time") or 0.0) for c in cands], np.float32)
    span = float(t.max() - t.min())
    tt = (t - t.min()) / span if span > 0 else np.zeros_like(t)
    return np.hstack([ph, tt[:, None]])


def select_pool(specs: Sequence[Mapping[str, Any]], base: str | Path, *,
                box_cap: int | None = None) -> dict[str, Any]:
    """Rulings 76 / 78 over every screen source of *specs*: the eligible frames, then per source (a video in several
    screens is one source) at most its box cap (the largest of its screens'; *box_cap* overrides; 0: no cap), the
    most different (:func:`frame_descriptor`, farthest-first from the best-graded frame).  Each frame carries its
    source's ``element_cap`` (the largest of its screens').  ``{"schema", "frames": [...], "counts": {...}}``."""
    cands, counts = [], []
    for sp in specs:
        c, n = pool_candidates(sp, base)
        cands += c
        counts.append(n)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_src.setdefault(c["source"], []).append(c)
    frames, cross, caps_vs_boxed = [], 0, []
    for src, cs in sorted(by_src.items()):
        cs = sorted(cs, key=lambda c: (-min([int(g.get("conf") or 0) for g in c["grades"]] or [3]), c["ref"]))
        cap = max(c["box_cap"] for c in cs) if box_cap is None else int(box_cap)
        ecap = max(c["element_cap"] for c in cs)
        cross += len({c["screen"] for c in cs}) > 1
        keep = range(len(cs)) if not cap or len(cs) <= cap else farthest_first(frame_descriptor(cs), cap)
        for i in sorted(keep):
            frames.append({**cs[i], "source_frames": len(cs), "element_cap": ecap})
        caps_vs_boxed.append((ecap, len(keep)))
    by_screen = Counter(f["screen"] for f in frames)
    return {"schema": POOL_SCHEMA, "rule": "rulings 76 / 78", "box_cap_override": box_cap, "per_screen": counts,
            "counts": {"eligible": len(cands), "sources": len(by_src), "sources_in_several_screens": cross,
                       "boxed": len(frames), "boxed_by_screen": dict(sorted(by_screen.items())),
                       "max_elements": sum(min(n_el, n_box) for n_el, n_box in caps_vs_boxed)},
            "frames": frames}


# --------------------------------------------------------------------------- #
# 1. plume-box sheets
# --------------------------------------------------------------------------- #

README_PLUMEBOX = """{name}: {n} frames p_{first}-p_{last}, one sheet each (p_NNNN.jpg), ids only.

Each sheet shows one real photo or video frame twice: on top as it is, below with a {cols} x {rows} grid
(columns A-{lastcol} left to right, rows 1-{rows} top to bottom, labels in the margins).  The frame is believed to
show exhaust smoke from a road vehicle.

For every id answer:
  status         "ok" when a vehicle-exhaust plume is visible and you can box it, else "skip" (no plume, not from
                 a road vehicle, or too unclear to box);
  plume_cells    the cells that together cover the WHOLE visible plume, including its faint parts (a list of cells
                 or rectangles: "F5", "F5:H7" = every cell from F5 to H7; e.g. ["F5:H7", "I6"]).  Cover the plume
                 generously rather than cutting it, but leave out cells with no smoke;
  exhaust_cell   the one cell where the plume leaves the vehicle (its tailpipe end), e.g. "F7";
  vehicle_cells  the cells covering the vehicle the plume comes from, e.g. ["D4:F7"];
  emitter        "tailpipe" when the plume leaves the vehicle low, near its bumper or underneath (most cars, buses,
                 rickshaws), "stack" when it leaves a high vertical exhaust stack (above the cab or the roof, e.g.
                 truck stacks, rolling-coal pickups);
  behind         what is seen through and right around the plume: "plain" (sky, open road, a wall: smooth, little
                 detail), "mixed" (mostly plain with a few objects or markings) or "cluttered" (vehicles, people,
                 trees, signs, many edges);
  conf           1 (guess), 2 (fairly sure) or 3 (certain);
  note           optional, short (e.g. "two plumes, boxed the left one", "plume continues off the frame").

Answer file(s): _grader/{answer_dir}/{stem}_<grader>.json, e.g.
  {{"grader": "A", "items": {{"p_{first}": {{"status": "ok", "plume_cells": ["F5:H7"], "exhaust_cell": "F7",
                              "vehicle_cells": ["C4:F7"], "emitter": "tailpipe", "behind": "plain", "conf": 3,
                              "note": ""}}, ...}}}}
Every id once.  If a frame shows several plumes, box the clearest one from a single vehicle and say so in the note.
"""


def _label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.6, colour=(255, 255, 255)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def plumebox_sheet(img: np.ndarray, pid: str) -> tuple[np.ndarray, dict[str, Any]]:
    """The sheet of one frame (see README_PLUMEBOX) and its placement (scale, offsets of the clean and grid views)."""
    h, w = img.shape[:2]
    s = min(1.0, SHEET_W / float(w)) if w > SHEET_W else min(SHEET_W / float(w), 1.25)
    dw, dh = int(round(w * s)), int(round(h * s))
    view = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    grid = view.copy()
    over = grid.copy()
    for c in range(1, GRID_COLS):
        x = int(round(c * dw / GRID_COLS))
        cv2.line(over, (x + 1, 0), (x + 1, dh - 1), (0, 0, 0), 1)
        cv2.line(over, (x, 0), (x, dh - 1), (0, 255, 255), 1)
    for r in range(1, GRID_ROWS):
        y = int(round(r * dh / GRID_ROWS))
        cv2.line(over, (0, y + 1), (dw - 1, y + 1), (0, 0, 0), 1)
        cv2.line(over, (0, y), (dw - 1, y), (0, 255, 255), 1)
    grid = cv2.addWeighted(over, 0.65, grid, 0.35, 0)
    W = dw + 2 * MARGIN
    H = BAR + dh + 12 + MARGIN + dh + MARGIN
    sheet = np.full((H, W, 3), 24, np.uint8)
    _label(sheet, f"{pid}   top: frame   below: the same frame with the grid", (8, BAR - 9), 0.65)
    y_clean = BAR
    sheet[y_clean:y_clean + dh, MARGIN:MARGIN + dw] = view
    y_grid = BAR + dh + 12 + MARGIN
    sheet[y_grid:y_grid + dh, MARGIN:MARGIN + dw] = grid
    for c in range(GRID_COLS):
        xc = MARGIN + int(round((c + 0.5) * dw / GRID_COLS)) - 6
        _label(sheet, COL_NAMES[c], (xc, y_grid - 9))
        _label(sheet, COL_NAMES[c], (xc, y_grid + dh + 21))
    for r in range(GRID_ROWS):
        yc = y_grid + int(round((r + 0.5) * dh / GRID_ROWS)) + 6
        _label(sheet, str(r + 1), (9, yc))
        _label(sheet, str(r + 1), (MARGIN + dw + 9, yc))
    return sheet, {"scale": s, "clean_xy": [MARGIN, y_clean], "grid_xy": [MARGIN, y_grid], "view_wh": [dw, dh]}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_plumebox_sheets(sources: Sequence[Mapping[str, Any]], data_root: str | Path | None, sheets_dir: str | Path,
                         key_path: str | Path, *, name: str = "plumebox", seed: int = 5,
                         stem: str = "plumebox", by_source: bool = False, first: int = 0,
                         answer_dir: str = "r5", what: str = "round 5, ruling 73") -> dict[str, Any]:
    """Sheets + key for *sources* (pool frames, :func:`select_pool`: ``{"ref", "path" or "rel", "sha256", ...}``,
    ``rel`` under *data_root*; checked against their sha256).  Ids ``p_NNNN`` in a seeded order; with *by_source*
    (ruling 79) the sources in a seeded order and each source's frames together (by time), and the ids split in two
    halves at the source boundary nearest the middle (one grader each).  Ids start at ``p_<first>`` (ruling 80: a
    second batch continues the first's numbering); the README names ``_grader/<answer_dir>/``."""
    root, sheets_dir, key_path = Path(data_root or "."), Path(sheets_dir), Path(key_path)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for f in sheets_dir.glob("p_*.jpg"):
        f.unlink()
    rng = np.random.default_rng(seed)
    if by_source:
        srcs = sorted({str(s_.get("source", s_["ref"])) for s_ in sources})
        rank = {s_: i for i, s_ in enumerate(np.asarray(srcs, object)[rng.permutation(len(srcs))].tolist())}
        order = np.array(sorted(range(len(sources)), key=lambda i: (
            rank[str(sources[i].get("source", sources[i]["ref"]))], str(sources[i].get("screen", "")),
            float(sources[i].get("frame_time") or 0.0), str(sources[i]["ref"]))), np.int64)
    else:
        order = rng.permutation(len(sources))
    items: dict[str, Any] = {}
    for n, k in enumerate(order.tolist()):
        src = dict(sources[k])
        path = Path(src["path"]) if src.get("path") else root / src["rel"]
        if src.get("sha256") and _sha256(path) != src["sha256"]:
            raise ValueError(f"{src['ref']} differs from its recorded sha256")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{src['ref']} unreadable")
        pid = f"p_{first + n:04d}"
        sheet, place = plumebox_sheet(img, pid)
        cv2.imwrite(str(sheets_dir / f"{pid}.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        items[pid] = {**src, "shape": [int(img.shape[0]), int(img.shape[1])], "grid": [GRID_COLS, GRID_ROWS],
                      "sheet": f"{pid}.jpg", "placement": place}
    halves = split_halves(items) if by_source else None
    readme = README_PLUMEBOX.format(
        name=name, n=len(items), first=f"{first:04d}", last=f"{first + len(items) - 1:04d}", cols=GRID_COLS,
        rows=GRID_ROWS, lastcol=COL_NAMES[GRID_COLS - 1], stem=stem, answer_dir=answer_dir)
    if halves:
        readme += "\nTwo graders, one half each:\n" + "".join(
            f"  half {h['half']}: {h['first']} to {h['last']} ({h['n']} sheets)\n" for h in halves)
    (sheets_dir / "README.txt").write_text(readme)
    key = {"schema": PLUMEBOX_SCHEMA, "what": f"{name} ({what}): id -> source frame.  Builder key; never "
                                              "shown to the grader.", "seed": seed, "n": len(items), "first": first,
           "by_source": bool(by_source), "halves": halves, "items": items}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1))
    return {"sheets": len(items), "dir": str(sheets_dir), "halves": halves}


def split_halves(items: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ruling 79: the ids (in order) cut in two at the source boundary nearest the middle."""
    ids = sorted(items)
    src = [str(items[i].get("source", items[i]["ref"])) for i in ids]
    cuts = [k for k in range(1, len(ids)) if src[k] != src[k - 1]] or [len(ids) // 2]
    cut = min(cuts, key=lambda k: (abs(k - len(ids) / 2.0), k))
    out = []
    for h, part in (("A", ids[:cut]), ("B", ids[cut:])):
        if part:
            out.append({"half": h, "first": part[0], "last": part[-1], "n": len(part),
                        "sources": len({src[ids.index(i)] for i in part}),
                        "by_screen": dict(Counter(str(items[i].get("screen", "?")) for i in part))})
    return out


def load_plumebox_answers(paths: Sequence[str | Path], ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """``{id: [answer]}``: ``status`` (ok / skip), ``plume`` / ``vehicle`` (cell sets), ``exhaust`` (cell or None),
    ``conf``, ``grader``, ``note``.  An unknown id or an unparsable cell raises."""
    known = set(ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        for pid, a in d.get("items", {}).items():
            if pid not in known:
                raise ValueError(f"{Path(p).name}: id {pid} is not in the key")
            ex = a.get("exhaust_cell")
            em = str(a.get("emitter") or "").strip().lower()
            bh = str(a.get("behind") or "").strip().lower()
            out.setdefault(pid, []).append({"emitter": em if em in ("tailpipe", "stack") else None,
                                            "behind": bh if bh in BEHIND else None,
                "status": str(a.get("status", "skip")).strip().lower(), "plume": parse_cells(a.get("plume_cells")),
                "vehicle": parse_cells(a.get("vehicle_cells")), "exhaust": parse_cell(ex) if ex else None,
                "conf": int(a.get("conf") or 0), "grader": d.get("grader"), "note": str(a.get("note") or "")})
    return out


#: The background behind a plume, from plain to cluttered (the worst answer counts): extraction fills the background
#: from the region's boundary, which a cluttered background defeats (the r5 spike self-test).
BEHIND = ("plain", "mixed", "cluttered")


def region_of(answers: Sequence[Mapping[str, Any]], min_conf: int = 2) -> dict[str, Any] | None:
    """The graded region of one frame, or None: every answer ``ok`` at *min_conf*, with an exhaust cell; the plume
    and vehicle cells are the union over the answers (a plume is covered rather than cut), the exhaust cell the
    first answer's when the answers' cells are within one cell of each other (else None: they disagree)."""
    if not answers or any(a["status"] != "ok" or a["conf"] < min_conf or a["exhaust"] is None or not a["plume"]
                          for a in answers):
        return None
    ex = [a["exhaust"] for a in answers]
    if any(max(abs(e[0] - ex[0][0]), abs(e[1] - ex[0][1])) > 1 for e in ex):
        return None
    plume = set().union(*(a["plume"] for a in answers))
    vehicle = set().union(*(a["vehicle"] for a in answers))
    ems = {a.get("emitter") for a in answers}
    behind = [a.get("behind") for a in answers if a.get("behind")]
    return {"plume": plume, "vehicle": vehicle, "exhaust": ex[0],
            "emitter": ems.pop() if len(ems) == 1 and None not in ems else None,
            "behind": max(behind, key=BEHIND.index) if behind else None}


def emitter_of(graded: str | None, anchor_y: float, direction: Sequence[float],
               vehicle_rect: Sequence[float] | None) -> tuple[str, str]:
    """``(tag, by)``: the graders' agreed tag, else geometry: ``stack`` when the plume leaves the upper half of its
    vehicle's box heading up (direction's y < -0.5), else ``tailpipe``."""
    if graded in ("tailpipe", "stack"):
        return graded, "graders"
    if vehicle_rect is not None:
        top, bot = float(vehicle_rect[1]), float(vehicle_rect[3])
        if anchor_y < top + 0.5 * (bot - top) and float(direction[1]) < -0.5:
            return "stack", "geometry"
    return "tailpipe", "geometry"


# --------------------------------------------------------------------------- #
# 2. extraction
# --------------------------------------------------------------------------- #

def fill_from_boundary(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Push-pull interpolation of *img* (H x W x C float) where *known* is False: a pyramid of known-weighted
    averages (pull), then coarse-to-fine (push), each level keeping what it knows and taking the rest from the level
    below.  Smooth (no texture or edge is carried into the hole) and exact on the known pixels."""
    img = img.astype(np.float32)
    w = known.astype(np.float32)
    if not known.any():
        raise ValueError("nothing known to fill from")
    pyr = [(img * w[..., None], w)]
    while min(pyr[-1][1].shape[:2]) > 2:
        c, ww = pyr[-1]
        h2, w2 = max(1, (c.shape[0] + 1) // 2), max(1, (c.shape[1] + 1) // 2)
        pyr.append((cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA).reshape(h2, w2, -1),
                    cv2.resize(ww, (w2, h2), interpolation=cv2.INTER_AREA)))
    c, ww = pyr[-1]
    est = c / np.maximum(ww, 1e-6)[..., None]
    est[ww < 1e-6] = (img[known].mean(0))
    for c, ww in reversed(pyr[:-1]):
        up = cv2.resize(est, (ww.shape[1], ww.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(c.shape)
        val = c / np.maximum(ww, 1e-6)[..., None]
        t = np.clip(ww, 0.0, 1.0)[..., None]
        est = val * t + up * (1.0 - t)
    est[known] = img[known]
    return est


def _y(lin: np.ndarray) -> np.ndarray:
    return 0.114 * lin[..., 0] + 0.587 * lin[..., 1] + 0.299 * lin[..., 2]


def _normconv(x: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Confidence-weighted Gaussian smoothing (normalised convolution)."""
    if sigma <= 0:
        return x
    k = int(2 * math.ceil(3 * sigma) + 1)
    if x.ndim == 3:
        num = cv2.GaussianBlur(x * w[..., None], (k, k), sigma)
    else:
        num = cv2.GaussianBlur(x * w, (k, k), sigma)
    den = cv2.GaussianBlur(w, (k, k), sigma)
    return num / np.maximum(den, 1e-6)[..., None] if x.ndim == 3 else num / np.maximum(den, 1e-6)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if a.size < 16 or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_plume(img: np.ndarray, plume_cells: Iterable[tuple[int, int]], exhaust_cell: tuple[int, int],
                  vehicle_cells: Iterable[tuple[int, int]] = ()) -> dict[str, Any]:
    """One element from a frame (BGR uint8) and its graded grid cells (:func:`extract_region` on their masks, the
    cell as the length unit)."""
    return extract_region(img, cells_mask(plume_cells, img.shape), cell_rect(exhaust_cell, img.shape),
                          cells_mask(vehicle_cells, img.shape), unit=cell_px(img.shape))


#: Solver (see :func:`extract_region`).
SOLVE_ITERS = 3
S_BOUND_Q = 0.995
S_BOUND_MARGIN_LIGHT = 1.05
S_BOUND_MARGIN_DARK = 0.9
PERP_TAU = 0.35
BG_ALPHA = 0.03
NEIGHBOUR_SIGMA_UNITS = 0.08


def extract_region(img: np.ndarray, plume: np.ndarray, exhaust_rect: Sequence[int], vehicle: np.ndarray | None = None,
                   *, unit: float) -> dict[str, Any]:
    """One element from a frame (BGR uint8), the plume's region (bool, frame size; dilated by DILATE_CELLS units),
    the exhaust's rect (frame px) and the source vehicle's mask; lengths scale with *unit* (px).

    In linear light, ``I = a S + (1 - a) B``.  ``B``: push-pull fill (:func:`fill_from_boundary`) from every pixel
    known to be background -- outside the region, the vehicle body above the exhaust, and, from the second pass on,
    the region's pixels the previous pass found clear of smoke (alpha < BG_ALPHA, eroded): the fill follows the
    background into the region instead of bridging it from far away.  ``S``: the scene-light prior (soot / mist
    albedo), then a low-frequency fit to the dense pixels.  ``a``: the projection of ``I - B`` on ``S - B``,
    clipped; a pixel the model does not explain -- its colour off the line from ``B`` to ``S`` by more than
    PERP_TAU of ``|S - B|`` (a lane marking, a coloured object inside the region) or ``|S - B|`` small (dark soot
    over dark asphalt) -- takes its neighbourhood's alpha (normalised convolution) instead of its own."""
    H, W = img.shape[:2]
    cp = float(unit)
    vehicle = np.zeros((H, W), bool) if vehicle is None else vehicle.astype(bool)
    ex0, ey0, ex1, ey1 = (int(v) for v in exhaust_rect)
    if not plume.any():
        return {"ok": False, "rejects": ["empty_region"], "metrics": {}}
    k_dil = max(1, int(round(DILATE_CELLS * cp)))
    region = cv2.dilate(plume.astype(np.uint8), np.ones((2 * k_dil + 1, 2 * k_dil + 1), np.uint8)) > 0
    ring = max(8, int(round(RING_CELLS * cp)))
    ys, xs = np.nonzero(region)
    x0, y0 = max(0, xs.min() - ring), max(0, ys.min() - ring)
    x1, y1 = min(W, xs.max() + 1 + ring), min(H, ys.max() + 1 + ring)
    crop = img[y0:y1, x0:x1]
    R = region[y0:y1, x0:x1]
    V = vehicle[y0:y1, x0:x1]
    lin = C.to_linear(crop)
    # the vehicle above the exhaust's bottom is never smoke: held as background, alpha 0 there
    body = V.copy()
    body[max(0, ey1 - y0):, :] = False
    R_free = R & ~body
    if not (~R_free).any() or R_free.sum() < 16:
        return {"ok": False, "rejects": ["empty_region"], "metrics": {}}
    # fill check: hide a band around the region, fill it the same way, compare with what is there
    band_w = max(3, int(round(FILL_CHECK_CELLS * cp)))
    R2 = cv2.dilate(R_free.astype(np.uint8), np.ones((2 * band_w + 1, 2 * band_w + 1), np.uint8)) > 0
    band = R2 & ~R_free & ~body
    fill_err, band_err = 1.0, None
    if (~R2).any() and band.sum() >= 16:
        B2 = fill_from_boundary(lin, ~R2)
        yb, yo = _y(B2)[band], _y(lin)[band]
        band_err = np.abs(yb - yo)
        fill_err = float(np.median(band_err) / (np.median(yo) + 0.02))
    known = ~R_free
    B = fill_from_boundary(lin, known)
    D = lin - B
    amb = C.ambient_light(img)
    grey = np.full(3, float(amb["y"]), np.float32)
    amb_rgb = (0.75 * grey + 0.25 * np.asarray(amb["rgb"], np.float32)).astype(np.float32)
    around = _y(lin)[band] if band.any() else _y(lin)[~R_free]
    yreg = _y(lin)[R_free]
    # the exhaust's neighbourhood (its rect grown by a unit): where a tailpipe plume is densest
    g = int(round(cp))
    near = np.zeros_like(R_free)
    near[max(0, ey0 - g - y0):max(0, ey1 + g - y0), max(0, ex0 - g - x0):max(0, ex1 + g - x0)] = True
    near &= R_free
    if near.sum() < 16:
        near = R_free

    def prior(pol: str) -> np.ndarray:
        """The smoke colour prior: the scene's light x the generator's albedo, bounded by the data -- I = a S +
        (1 - a) B lies between B and S, so a dark plume's S is at most its darkest pixel, a light one's at least its
        brightest (S_BOUND_Q, with a margin)."""
        if pol == "dark":
            s_ = SOOT_ALBEDO_MID * amb_rgb
            bound = S_BOUND_MARGIN_DARK * float(np.quantile(yreg, 1.0 - S_BOUND_Q))
            s_ = s_ * min(1.0, bound / max(float(_y(s_[None, None])[0, 0]), 1e-6))
        else:
            # mist: the brightest surfaces around the plume set the light it scatters (white-patch, as the generator)
            light = float(np.quantile(around, 0.98))
            s_ = MIST_ALBEDO_MID * max(light, float(amb["y"])) * (amb_rgb / max(float(amb_rgb.mean()), 1e-6))
            bound = S_BOUND_MARGIN_LIGHT * float(np.quantile(yreg, S_BOUND_Q))
            s_ = s_ * max(1.0, bound / max(float(_y(s_[None, None])[0, 0]), 1e-6))
        return np.clip(s_, 0.0, 1.0).astype(np.float32)

    # polarity: the one whose model explains more well-fitting alpha next to the exhaust (a grey plume can darken the
    # sky and lighten the road; the low-frequency colour fit below follows it -- the polarity only picks the prior)
    score = {}
    for pol in ("dark", "light"):
        d_ = prior(pol)[None, None] - B
        den_ = np.sum(d_ * d_, -1)
        a_ = np.clip(np.sum(D * d_, -1) / (den_ + 1e-6), 0.0, 1.0)
        perp_ = np.linalg.norm(D - a_[..., None] * d_, axis=-1) / (np.sqrt(den_) + 1e-3)
        score[pol] = float((a_ * np.exp(-(perp_ / PERP_TAU) ** 2))[near].mean())
    polarity = max(score, key=lambda k: score[k])
    s0 = prior(polarity)
    S = np.broadcast_to(s0, lin.shape).astype(np.float32).copy()
    size = float(math.sqrt(R_free.sum()))
    sig_nb = max(1.5, NEIGHBOUR_SIGMA_UNITS * cp)
    sig = max(0.8, ALPHA_SMOOTH_CELLS * cp)
    erode_k = np.ones((2 * max(1, int(round(0.03 * cp))) + 1,) * 2, np.uint8)
    a_raw = np.zeros(lin.shape[:2], np.float32)
    a_s = a_raw
    cond = a_raw
    wfit = a_raw
    for it in range(SOLVE_ITERS):
        if it:
            B = fill_from_boundary(lin, known)
            D = lin - B
        d = S - B
        den = np.sum(d * d, -1)
        a_raw = (np.sum(D * d, -1) / (den + 1e-6)).astype(np.float32)
        a = np.clip(a_raw, 0.0, 1.0)
        perp = np.linalg.norm(D - a[..., None] * d, axis=-1) / (np.sqrt(den) + 1e-3)
        cond = np.clip(den / (float(np.quantile(den[R_free], 0.95)) + 1e-9), 0.0, 1.0).astype(np.float32)
        wfit = (cond * np.exp(-(perp / PERP_TAU) ** 2)).astype(np.float32) * R_free
        a_nb = _normconv(a, wfit, sig_nb)
        wn = np.clip(wfit / 0.5, 0.0, 1.0)
        a_s = np.where(R_free, wn * a + (1 - wn) * a_nb, 0.0).astype(np.float32)
        a_s = np.where(R_free, np.clip(cv2.GaussianBlur(a_s, (0, 0), sig), 0.0, 1.0), 0.0).astype(np.float32)
        if it == 0:
            dense = R_free & (a_s > 0.3) & (cond > 0.2)
            if dense.sum() >= 16:
                s_obs = B + D / np.maximum(a_s, 0.3)[..., None]
                wgt = (a_s * a_s * cond * dense).astype(np.float32)
                s_fit = _normconv(np.clip(s_obs, 0.0, 1.5), wgt, 0.3 * size)
                cover = cv2.GaussianBlur(wgt, (0, 0), 0.3 * size)
                cover = (cover / (cover.max() + 1e-9))[..., None]
                S = (S_PRIOR_WEIGHT * S + (1 - S_PRIOR_WEIGHT) * (cover * s_fit + (1 - cover) * S)).astype(np.float32)
        clear = cv2.erode((R_free & (a_s < BG_ALPHA)).astype(np.uint8), erode_k) > 0
        known = ~R_free | clear
    a_raw = np.where(R_free, a_raw, 0.0).astype(np.float32)
    m: dict[str, Any] = {"fill_err": round(fill_err, 4), "polarity": polarity}
    # signal over fill noise: the region's departure from its fill against the fill's own error where it can be
    # checked (the band around the region, filled from beyond it).  No plume, or a background the boundary cannot
    # predict: ~1.
    dy0 = np.abs(_y(lin - fill_from_boundary(lin, ~R_free)))[R_free]
    m["snr"] = (round(float(np.quantile(dy0, 0.9)) / (float(np.quantile(band_err, 0.9)) + 1e-4), 3)
                if band_err is not None else 0.0)
    yo = _y(lin)
    g1 = cv2.GaussianBlur(yo, (0, 0), 1.0)
    fine = np.abs(cv2.Laplacian(g1, cv2.CV_32F, ksize=3))
    ga = np.hypot(cv2.Sobel(a_s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a_s, cv2.CV_32F, 0, 1, ksize=3))
    sel = R_free & (a_s > 0.05)
    m["copies_background"] = round(_corr(fine[sel], ga[sel]), 4) if sel.sum() > 64 else 0.0
    u8 = np.clip(255.0 * np.power(np.clip(yo, 0, 1), 1 / 2.2), 0, 255).astype(np.uint8)
    edges = cv2.Canny(u8, 120, 240) > 0
    m["text_overlay"] = round(float(edges[R_free].mean()), 4)
    peak = float(np.quantile(a_s[R_free], 0.99))
    m["thin_peak"] = round(peak, 4)
    m["thin_mass"] = round(float(a_s[R_free].mean()), 4)
    m["misfit"] = round(float(1.0 - (wfit[R_free & (a_s > 0.05)] > 0.25).mean()) if sel.any() else 1.0, 4)
    Ihat = a_s[..., None] * S + (1 - a_s[..., None]) * B
    num = float(np.sum((lin - Ihat)[R_free] ** 2))
    tot = float(np.sum((lin - B)[R_free] ** 2)) + 1e-9
    m["residual"] = round(num / tot, 4)
    # anchor: the plume pixel nearest the vehicle inside the exhaust rect (or the alpha centroid of the rect)
    ecell = np.zeros_like(R_free)
    ecell[max(0, ey0 - y0):max(0, ey1 - y0), max(0, ex0 - x0):max(0, ex1 - x0)] = True
    cand = ecell & (a_s >= 0.25 * max(peak, 1e-6))
    m["anchor_weak"] = not cand.any()
    if cand.any():
        cy, cx = np.nonzero(cand)
        if V.any():
            dist = cv2.distanceTransform((~V).astype(np.uint8), cv2.DIST_L2, 3)
            j = int(np.argmin(dist[cy, cx]))
            ax, ay = float(cx[j]), float(cy[j])
        else:
            wgt = a_s[cy, cx]
            ax, ay = float((cx * wgt).sum() / wgt.sum()), float((cy * wgt).sum() / wgt.sum())
    else:
        ax, ay = 0.5 * (ex0 + ex1) - x0, 0.5 * (ey0 + ey1) - y0
    big = a_s >= 0.1 * max(peak, 1e-6)
    gy, gx = np.nonzero(big)
    wg = a_s[gy, gx]
    cxm, cym = float((gx * wg).sum() / max(wg.sum(), 1e-9)), float((gy * wg).sum() / max(wg.sum(), 1e-9))
    dvec = np.array([cxm - ax, cym - ay])
    dlen = float(np.hypot(*dvec))
    direction = (dvec / dlen).tolist() if dlen > 1e-6 else [0.0, -1.0]
    # cut at the region's border on the far side from the exhaust (the image border counts too)
    inner = cv2.erode(R_free.astype(np.uint8), np.ones((2 * band_w + 1, 2 * band_w + 1), np.uint8)) > 0
    edge = R_free & ~inner
    yy, xx = np.nonzero(edge)
    far = ((xx - ax) * direction[0] + (yy - ay) * direction[1]) > 0.3 * max(dlen, 1.0)
    edge_far = np.zeros_like(R_free)
    edge_far[yy[far], xx[far]] = True
    if edge_far.any() and (inner & big).any():
        m["cut_at_border"] = round(float(a_s[edge_far].mean()) / (float(a_s[inner & big].mean()) + 1e-6), 4)
    else:
        m["cut_at_border"] = 0.0
    rejects = []
    for name, thr in REJECT.items():
        v = m.get("snr" if name == "thin_snr" else name)
        if v is None:
            continue
        bad = (v < thr) if name.startswith("thin_") else (v > thr)
        if bad:
            rejects.append(name)
    # feather to zero at the region's edge, crop the element to its alpha
    feather = max(2.0, FEATHER_CELLS * cp)
    dist_in = cv2.distanceTransform(R_free.astype(np.uint8), cv2.DIST_L2, 3)
    a_f = a_s * np.clip(dist_in / feather, 0.0, 1.0)
    ys2, xs2 = np.nonzero(a_f > 0.01)
    if ys2.size == 0:
        return {"ok": False, "rejects": rejects + ["empty_alpha"], "metrics": m}
    pad = int(round(0.05 * cp))
    bx0, by0 = max(0, xs2.min() - pad), max(0, ys2.min() - pad)
    bx1, by1 = min(a_f.shape[1], xs2.max() + 1 + pad), min(a_f.shape[0], ys2.max() + 1 + pad)
    s_small = cv2.resize(S[by0:by1, bx0:bx1], (8, 8), interpolation=cv2.INTER_AREA)
    wsum = float(a_f[by0:by1, bx0:bx1].sum()) + 1e-9
    s_rgb = (S[by0:by1, bx0:bx1] * a_f[by0:by1, bx0:bx1, None]).reshape(-1, 3).sum(0) / wsum
    veh_rect = None
    if V.any():
        vy, vx = np.nonzero(V)
        veh_rect = [int(vx.min() + x0), int(vy.min() + y0), int(vx.max() + 1 + x0), int(vy.max() + 1 + y0)]
    return {"ok": not rejects, "rejects": rejects, "metrics": m, "alpha": a_f[by0:by1, bx0:bx1].astype(np.float32),
            "rect": [int(x0 + bx0), int(y0 + by0), int(x0 + bx1), int(y0 + by1)],
            "anchor": [round(ax - bx0, 2), round(ay - by0, 2)], "direction": [round(v, 4) for v in direction],
            "polarity": polarity, "s_rgb": [round(float(v), 5) for v in s_rgb],
            "s_field": np.round(s_small, 5).tolist(), "s_prior": [round(float(v), 5) for v in s0],
            "ambient_y": round(float(amb["y"]), 5), "vehicle_rect": veh_rect, "frame_shape": [H, W]}


def save_element(el: Mapping[str, Any], out_dir: Path, eid: str, source: Mapping[str, Any],
                 src_img: np.ndarray) -> dict[str, Any]:
    """``<eid>_alpha.png`` (16-bit), ``<eid>_src.jpg`` (the source crop) and ``<eid>.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    a16 = np.clip(np.round(el["alpha"] * 65535.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(out_dir / f"{eid}_alpha.png"), a16)
    x0, y0, x1, y1 = el["rect"]
    cv2.imwrite(str(out_dir / f"{eid}_src.jpg"), src_img[y0:y1, x0:x1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    meta = {"schema": ELEMENT_SCHEMA, "id": eid, "source": dict(source),
            **{k: el[k] for k in ("rect", "anchor", "direction", "polarity", "s_rgb", "s_field", "s_prior",
                                  "ambient_y", "vehicle_rect", "frame_shape", "metrics", "rejects", "ok")},
            "emitter": el.get("emitter"), "emitter_by": el.get("emitter_by"), "behind": el.get("behind"),
            "alpha_file": f"{eid}_alpha.png", "alpha_sha256": _sha256(out_dir / f"{eid}_alpha.png")}
    (out_dir / f"{eid}.json").write_text(json.dumps(meta, indent=1))
    return meta


def element_descriptor(meta: Mapping[str, Any], alpha: np.ndarray) -> np.ndarray:
    """What makes two elements different to the eye: the alpha's shape (16 x 16 of its box, unit mass), its aspect
    and its direction, its polarity and its colour's lightness."""
    a = cv2.resize(alpha.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel()
    a = a / (np.linalg.norm(a) + 1e-9)
    asp = math.log(max(alpha.shape[1], 1) / max(alpha.shape[0], 1))
    pol = 1.0 if meta["polarity"] == "light" else -1.0
    lum = float(np.mean(meta["s_rgb"])) / max(float(meta["ambient_y"]), 1e-4)
    return np.concatenate([a, 0.3 * np.array([asp, *meta["direction"], pol, min(lum, 2.0)], np.float32)])


def cap_elements(metas: Sequence[Mapping[str, Any]], alphas: Mapping[str, np.ndarray],
                 cap: int = ELEMENT_CAP_PER_SOURCE) -> list[str]:
    """Rulings 76 / 78: the ids kept -- per source at most its ``element_cap`` (else *cap*) automatically accepted
    elements, the most different (farthest-first from the lowest-residual one)."""
    by_src: dict[str, list[Mapping[str, Any]]] = {}
    for m in metas:
        if m["ok"]:
            by_src.setdefault(str(m["source"].get("source") or m["id"]), []).append(m)
    keep = []
    for src, ms in sorted(by_src.items()):
        ms = sorted(ms, key=lambda m: (m["metrics"].get("residual", 1.0), m["id"]))
        k = max(int(m["source"].get("element_cap") or cap) for m in ms)
        desc = np.stack([element_descriptor(m, alphas[m["id"]]) for m in ms])
        keep += [ms[i]["id"] for i in farthest_first(desc, k, 0)]
    return sorted(keep)


def extract_library(key_path: str | Path, answer_paths: Sequence[str | Path], data_root: str | Path | None,
                    out_dir: str | Path, *, min_conf: int = 2, cap: int = ELEMENT_CAP_PER_SOURCE,
                    emitters: Sequence[str] | None = ("tailpipe",)) -> dict[str, Any]:
    """Step 2 over a graded plume-box set: an element per accepted region (all of them saved, the rejected ones
    flagged, each tagged with its emitter), ``library.json`` with the counts and the per-source cap's selection.
    Ruling 79: with *emitters* only frames whose graders did not tag another emitter are cut (v1 places tailpipe
    plumes only; ``stack_skipped``); ``counts["by_behind"]`` -- per graded background, the frames cut and the elements
    that passed the automatic rejects."""
    key = json.loads(Path(key_path).read_text())
    answers = load_plumebox_answers(answer_paths, key["items"])
    out_dir = Path(out_dir)
    els, counts, alphas = [], Counter(), {}
    for n, (pid, it) in enumerate(sorted(key["items"].items())):
        reg = region_of(answers.get(pid, []), min_conf)
        if reg is None:
            counts["not_boxed"] += 1
            continue
        if emitters is not None and reg["emitter"] is not None and reg["emitter"] not in emitters:
            counts[f"{reg['emitter']}_skipped"] += 1
            continue
        if reg["behind"] == "cluttered":
            counts["cluttered_background"] += 1       # the boundary fill cannot predict it (spike self-test)
            continue
        counts[f"behind:{reg['behind']}:cut"] += 1
        path = Path(it["path"]) if it.get("path") else Path(data_root or ".") / it["rel"]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        el = extract_plume(img, reg["plume"], reg["exhaust"], reg["vehicle"])
        if "alpha" not in el:
            counts["empty"] += 1
            continue
        el["emitter"], el["emitter_by"] = emitter_of(reg["emitter"], el["rect"][1] + el["anchor"][1],
                                                     el["direction"], el["vehicle_rect"])
        el["behind"] = reg["behind"]
        meta = save_element(el, out_dir / "elements", f"x_{pid[2:]}", {"plumebox": pid, **{
            k: it[k] for k in it if k not in ("placement", "sheet", "grades")}}, img)
        alphas[meta["id"]] = el["alpha"]
        els.append(meta)
        counts[f"emitter:{meta['emitter']}"] += 1
        counts["ok" if meta["ok"] else "rejected"] += 1
        if meta["ok"]:
            counts[f"behind:{reg['behind']}:ok"] += 1
        for r in meta["rejects"]:
            counts[f"reject:{r}"] += 1
    selected = cap_elements(els, alphas, cap)
    counts["selected"] = len(selected)
    lib = {"schema": PL.LIBRARY_SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "counts": dict(counts),
           "thresholds": REJECT, "element_cap_per_source": cap, "elements": [m["id"] for m in els],
           "selected": selected, "tailpipe": [m["id"] for m in els if m["emitter"] == "tailpipe"]}
    (out_dir / "library.json").write_text(json.dumps(lib, indent=1))
    return lib


# --------------------------------------------------------------------------- #
# 3. element QA sheets
# --------------------------------------------------------------------------- #

def composite(bg: np.ndarray, alpha: np.ndarray, s_lin: np.ndarray, xy: tuple[int, int]) -> np.ndarray:
    """*alpha* (h x w) with smoke colour *s_lin* (linear BGR: one colour, or an h x w x 3 field) over *bg* (BGR
    uint8) with its top-left at *xy* (clipped), in linear light."""
    out = C.to_linear(bg).copy()
    h, w = alpha.shape
    x, y = xy
    bx0, by0, bx1, by1 = max(0, x), max(0, y), min(bg.shape[1], x + w), min(bg.shape[0], y + h)
    if bx1 <= bx0 or by1 <= by0:
        return bg.copy()
    a = alpha[by0 - y:by1 - y, bx0 - x:bx1 - x, None]
    s_ = np.asarray(s_lin, np.float32)
    if s_.ndim == 3:
        s_ = s_[by0 - y:by1 - y, bx0 - x:bx1 - x]
    out[by0:by1, bx0:bx1] = a * s_ + (1 - a) * out[by0:by1, bx0:bx1]
    return np.clip(C.to_srgb(out), 0, 255).astype(np.uint8)


def relit_colour(meta: Mapping[str, Any], frame: np.ndarray, rect: Sequence[int],
                 s_field: np.ndarray | None = None) -> np.ndarray:
    """The element's smoke colour in another scene, as generator 5.0.0 relights it
    (:func:`.plume_library.relit_field`): its albedo against its source scene's light, times the target scene's
    light (soot: the ambient; mist: the local light around *rect*).  *s_field*: the colour field as placed (linear;
    default: the element's mean colour)."""
    amb = C.ambient_light(frame)
    pol = str(meta["polarity"])
    shade = C.local_shade(frame, rect, amb) if pol == "light" else 1.0
    s_ = np.asarray(meta["s_rgb"] if s_field is None else s_field, np.float32)
    return PL.relit_field(s_, float(meta["ambient_y"]), pol, amb["rgb"], float(amb["y"]), float(amb["sky_y"]),
                          shade, C.MIST_ALBEDO[1])


README_ELEMENTS = """{name}: {n} smoke elements e_{first}-e_{last}, one row per element, {per} rows per sheet, ids only.

Each row: (1) the source crop the element was cut from; (2) the element alone over mid-grey, in its own colour as
cut; (3) and (4) the element placed at the tailpipe of a rear-view vehicle in two other road frames, as the training
generator places it (scaled to the vehicle, no smoke above the bumper line over the vehicle).  The element is the
smoke only: its shape and density come from the photo in (1); in (3) and (4) its colour and brightness are re-lit to
each scene.  Judge the smoke and the cut-out, not the placement.

For every id answer:
  verdict  "pass"     looks like a real vehicle-exhaust plume and a clean cut-out (no background objects, edges,
                      text or a hard outline carried along);
           "doubtful" not sure;
           "fail"     does not look like real exhaust smoke, or the cut-out carries background structure;
  reason   short, e.g. "carries a lane marking", "hard edge on the left", "looks like a blob";
  conf     1 (guess), 2 (fairly sure) or 3 (certain).

Answer file(s): _grader/r5/elements_<grader>.json, e.g.
  {{"grader": "A", "items": {{"e_0000": {{"verdict": "pass", "reason": "", "conf": 3}}, ...}}}}
"""


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / float(img.shape[1]), h / float(img.shape[0]))
    t = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((h, w, 3), 30, np.uint8)
    oy, ox = (h - t.shape[0]) // 2, (w - t.shape[1]) // 2
    out[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
    return out


def place_behind(meta: Mapping[str, Any], alpha: np.ndarray, frame: np.ndarray,
                 box: Mapping[str, Any], rng: np.random.Generator | None = None) -> np.ndarray:
    """The element behind the rear source vehicle *box* (``x`` / ``y`` / ``w`` / ``h``, ``vehicle_type``) of
    *frame*, placed as generator 5.0.0 places it (:mod:`.plume_library`): its source vehicle's width onto the box's,
    in its own direction (no flip, no turn), its anchor on the tailpipe point on the side it trails to, nothing above
    the bumper line inside the box's x-range, its colour field relit to the scene."""
    rng = rng if rng is not None else np.random.default_rng(0)
    b = (float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"]))
    vt = box.get("vehicle_type") or "car"
    scale, _by = PL.element_scale(meta, alpha.shape, b[2])
    side = 1.0 if float(meta["direction"][0]) >= 0.0 else -1.0
    target = PL.tailpipe_target(b, "r", side, vt, rng)
    placed = PL.place_element(alpha, meta, frame.shape[:2], target, scale, False, 0.0)
    if placed is None:
        return frame.copy()
    a, s_w, xy, _d = placed
    a = a * PL.bumper_weight(a.shape, xy, b, PL.bumper_line(vt))
    ys, xs = np.nonzero(a >= C.LABEL_MIN_ALPHA)
    rect = ((xy[0] + int(xs.min()), xy[1] + int(ys.min()), xy[0] + int(xs.max()) + 1, xy[1] + int(ys.max()) + 1)
            if len(xs) else (int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3])))
    return composite(frame, a, relit_colour(meta, frame, rect, s_w), xy)


def make_element_sheets(lib_dir: str | Path, cache_dir: str | Path, sheets_dir: str | Path, key_path: str | Path, *,
                        data_root: str | Path | None = None, only_ok: bool = True, seed: int = 7,
                        per_sheet: int = 6, name: str = "elements",
                        emitters: Sequence[str] | None = ("tailpipe",)) -> dict[str, Any]:
    """Step 3: element QA sheets (README_ELEMENTS) and their key.  Backgrounds: train frames of the cache with a
    by-eye ``r`` source vehicle."""
    lib_dir, sheets_dir, key_path = Path(lib_dir), Path(sheets_dir), Path(key_path)
    manifest = C.load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or C.DEFAULT_DATA_ROOT))
    metas = [json.loads(p.read_text()) for p in sorted((lib_dir / "elements").glob("*.json"))]
    if only_ok:  # ruling 79: everything that survives the automatic rejects (the per-source cap comes after QA)
        metas = [m for m in metas if m["ok"]]
    if emitters is not None:
        metas = [m for m in metas if m.get("emitter") in emitters]
    bgs = []
    for r in C._iter_jsonl(Path(cache_dir) / "backgrounds.jsonl"):
        if r["split"] != "train":
            continue
        for d in r["detections"]:
            if d.get("view_label") == "r" and not d.get("ego") and d["bbox"]["w"] >= 60:
                bgs.append((r["rel"], dict(d["bbox"], vehicle_type=d.get("vehicle_type"))))
                break
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(metas))
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for f in sheets_dir.glob("elements_*.jpg"):
        f.unlink()
    items, rows = {}, []
    PW, PH = 360, 270
    grey = np.full((PH * 2, PW * 2, 3), 128, np.uint8)
    for n, k in enumerate(order.tolist()):
        m = metas[k]
        eid = f"e_{n:04d}"
        a = cv2.imread(str(lib_dir / "elements" / m["alpha_file"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
        src = cv2.imread(str(lib_dir / "elements" / f"{m['id']}_src.jpg"), cv2.IMREAD_COLOR)
        g_s = min(1.0, 0.8 * min(grey.shape[1] / a.shape[1], grey.shape[0] / a.shape[0]))
        ag = cv2.resize(a, (max(2, int(a.shape[1] * g_s)), max(2, int(a.shape[0] * g_s))), interpolation=cv2.INTER_AREA)
        own = cv2.resize(np.asarray(m["s_field"], np.float32), (ag.shape[1], ag.shape[0]),
                         interpolation=cv2.INTER_LINEAR)  # over grey: its own colour, as cut (not relit)
        on_grey = composite(grey, ag, own,
                            ((grey.shape[1] - ag.shape[1]) // 2, (grey.shape[0] - ag.shape[0]) // 2))
        panels = [_fit(src, PW, PH), _fit(on_grey, PW, PH)]
        used = []
        for j in rng.choice(len(bgs), size=2, replace=False).tolist():
            rel, box = bgs[j]
            fr = cv2.imread(str(root / rel), cv2.IMREAD_COLOR)
            comp = place_behind(m, a, fr, box, rng)
            cx, cy = box["x"] + box["w"] / 2.0, box["y"] + box["h"]
            span = 2.2 * max(box["w"], box["h"])
            wx0, wy0 = int(max(0, cx - span)), int(max(0, cy - 1.4 * span))
            wx1, wy1 = int(min(fr.shape[1], cx + span)), int(min(fr.shape[0], cy + 0.8 * span))
            panels.append(_fit(comp[wy0:wy1, wx0:wx1], PW, PH))
            used.append(rel)
        bar = np.zeros((22, 4 * PW + 9, 3), np.uint8)
        _label(bar, eid, (4, 16), 0.5)
        row = np.hstack([np.hstack([p, np.full((PH, 3, 3), 255, np.uint8)]) for p in panels])[:, :4 * PW + 9]
        rows.append(np.vstack([bar, row]))
        items[eid] = {"element": m["id"], "source": m["source"], "backgrounds": used, "ok": m["ok"],
                      "emitter": m.get("emitter"),
                      "rejects": m["rejects"], "sheet": f"elements_{n // per_sheet + 1:02d}.jpg"}
        if len(rows) == per_sheet or n == len(order) - 1:
            cv2.imwrite(str(sheets_dir / f"elements_{n // per_sheet + 1:02d}.jpg"),
                        np.vstack([np.vstack([r_, np.full((6, r_.shape[1], 3), 255, np.uint8)]) for r_ in rows]),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            rows = []
    (sheets_dir / "README.txt").write_text(README_ELEMENTS.format(name=name, n=len(items), first="0000",
                                                                  last=f"{max(len(items) - 1, 0):04d}",
                                                                  per=per_sheet))
    key = {"schema": ELEMENT_KEY_SCHEMA, "what": f"{name} (round 5): id -> element.  Builder key.", "seed": seed,
           "n": len(items), "items": items}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1))
    return {"elements": len(items), "sheets": -(-len(items) // per_sheet) if items else 0}


# --------------------------------------------------------------------------- #
# 4. stand-in library (generator 5.0.0 before the real library: tests and smoke renders only)
# --------------------------------------------------------------------------- #

def standin_alpha(rng: np.random.Generator, h: int = 120, w: int = 220) -> np.ndarray:
    """A procedural plume-shaped alpha (for stand-ins and tests only, never for training): leaving its left end,
    widening, rising a little and thinning to the right, with smooth turbulence."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = xx / float(w)
    cy = h * (0.70 - 0.30 * t * float(rng.uniform(0.4, 1.4)))
    sig = h * (0.05 + 0.20 * t)
    a = np.exp(-0.5 * ((yy - cy) / sig) ** 2) * (1.0 - t) ** 0.8 * np.clip(t * 14.0, 0.0, 1.0)
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(2.0, 0.04 * w))
    noise /= max(float(noise.std()), 1e-6)
    a = a * np.clip(1.0 + 0.35 * noise, 0.2, 1.8)
    return np.clip(a / max(float(a.max()), 1e-6) * float(rng.uniform(0.55, 0.85)), 0.0, 1.0).astype(np.float32)


def standin_frame(rng: np.random.Generator, alpha: np.ndarray, polarity: str, side: float = 1.0,
                  shape: Sequence[int] = (360, 480), plume_scale: float = 1.6) -> dict[str, Any]:
    """A synthetic frame with a known plume, for a stand-in element: a smooth sky and road, a rear-view vehicle,
    *alpha* (its left end the exhaust; mirrored for *side* -1) composited in linear light from its tailpipe with a
    soot (``"dark"``) or mist (``"light"``) colour lit by the scene, *plume_scale* x the vehicle's width long (the real
    round-5 cuts: 1.57 at the median); the grid cells a grader would give."""
    H, W = int(shape[0]), int(shape[1])
    hz = float(rng.uniform(0.36, 0.46))
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    sky = np.array([205, 190, 175], np.float32) * (0.92 + 0.08 * yy / hz)
    road = np.array([112, 110, 108], np.float32) * float(rng.uniform(0.8, 1.15)) * (1.05 - 0.15 * (yy - hz) / (1 - hz))
    img = np.where(yy < hz, sky, road) * np.ones((1, W, 1), np.float32)
    low = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 25.0)
    img += 1.0 * (low / max(float(low.std()), 1e-6))[..., None]
    bw = int(W * float(rng.uniform(0.20, 0.28)))
    bh = int(0.8 * bw)
    bx = int(W * float(rng.uniform(0.15, 0.6) if side > 0 else rng.uniform(0.35, 0.75)) - bw / 2)
    by = int(H * float(rng.uniform(0.74, 0.82))) - bh
    body = float(rng.uniform(40, 80))
    img[by:by + int(0.82 * bh), bx:bx + bw] = body
    img[by + int(0.08 * bh):by + int(0.35 * bh), bx + int(0.12 * bw):bx + int(0.88 * bw)] = body + 40
    for wx in (bx + int(0.05 * bw), bx + int(0.78 * bw)):
        img[by + int(0.70 * bh):by + bh, wx:wx + int(0.17 * bw)] = 25.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    lin = C.to_linear(img)
    a = alpha if side > 0 else alpha[:, ::-1]
    s = float(plume_scale) * bw / float(a.shape[1])
    a = cv2.resize(a, (max(4, int(a.shape[1] * s)), max(4, int(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
    col = np.argmax(a.max(0) > 0.05) if side > 0 else a.shape[1] - 1 - np.argmax(a.max(0)[::-1] > 0.05)
    row = int(np.argmax(a[:, col]))
    tx = bx + (0.8 if side > 0 else 0.2) * bw
    ty = by + 0.88 * bh
    x0, y0 = int(round(tx - col)), int(round(ty - row))
    A = np.zeros((H, W), np.float32)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + a.shape[1]), min(H, y0 + a.shape[0])
    A[sy0:sy1, sx0:sx1] = a[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    A[:by + int(0.85 * bh), bx:bx + bw] = 0.0                     # nothing over the body above the bumper
    amb = C.ambient_light(img)
    if polarity == "dark":
        S = SOOT_ALBEDO_MID * float(amb["y"]) * np.ones(3, np.float32)
    else:
        S = MIST_ALBEDO_MID * float(np.quantile(C.luma(lin * 255.0) / 255.0, 0.98)) * np.ones(3, np.float32)
    out = A[..., None] * S + (1.0 - A[..., None]) * lin
    out = C.to_srgb(out) + rng.normal(0.0, 1.2, out.shape).astype(np.float32)
    img = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    cells = {(c, r) for c in range(GRID_COLS) for r in range(GRID_ROWS)
             if (A[slice(*cell_rect((c, r), (H, W))[1::2]), slice(*cell_rect((c, r), (H, W))[0::2])] > 0.03).any()}
    veh = set()
    for c in range(GRID_COLS):
        for r in range(GRID_ROWS):
            cx0, cy0, cx1, cy1 = cell_rect((c, r), (H, W))
            ov = max(0, min(cx1, bx + bw) - max(cx0, bx)) * max(0, min(cy1, by + bh) - max(cy0, by))
            if ov > 0.25 * (cx1 - cx0) * (cy1 - cy0):
                veh.add((c, r))
    ex = (min(GRID_COLS - 1, int(tx * GRID_COLS / W)), min(GRID_ROWS - 1, int(ty * GRID_ROWS / H)))
    return {"img": img, "alpha": A, "plume": cells | {ex}, "exhaust": ex, "vehicle": veh,
            "box": [bx, by, bw, bh], "polarity": polarity, "s_lin": S, "tailpipe": (tx, ty),
            "ambient_y": float(amb["y"])}


def truth_element(fr: Mapping[str, Any]) -> dict[str, Any]:
    """The element a perfect cut of a :func:`standin_frame` would give (its true alpha and colour), in
    :func:`extract_region`'s output form."""
    A = fr["alpha"]
    ys, xs = np.nonzero(A > 0.01)
    H, W = A.shape
    x0, y0 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
    x1, y1 = min(W, int(xs.max()) + 3), min(H, int(ys.max()) + 3)
    a = A[y0:y1, x0:x1].astype(np.float32)
    tx, ty = fr["tailpipe"]
    ax, ay = float(np.clip(tx - x0, 0, x1 - x0 - 1)), float(np.clip(ty - y0, 0, y1 - y0 - 1))
    gy, gx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    wsum = float(a.sum()) + 1e-9
    d = np.array([float((gx * a).sum()) / wsum - ax, float((gy * a).sum()) / wsum - ay])
    d = d / (float(np.linalg.norm(d)) + 1e-9)
    S = np.asarray(fr["s_lin"], np.float32)
    bx, by, bw, bh = fr["box"]
    return {"ok": True, "rejects": [], "metrics": {"truth": True}, "alpha": a, "rect": [x0, y0, x1, y1],
            "anchor": [round(ax, 2), round(ay, 2)], "direction": [round(float(v), 4) for v in d],
            "polarity": fr["polarity"], "s_rgb": [round(float(v), 5) for v in S],
            "s_field": np.round(np.broadcast_to(S, (8, 8, 3)), 5).tolist(), "s_prior": [round(float(v), 5) for v in S],
            "ambient_y": round(float(fr["ambient_y"]), 5), "vehicle_rect": [int(bx), int(by), int(bx + bw), int(by + bh)],
            "frame_shape": [H, W]}


def make_standin_library(out_dir: str | Path, alphas: Sequence[np.ndarray] | None = None, *, n: int = 12,
                         seed: int = 11, per_source: int = 2, light_share: float = 0.3,
                         min_val_sources: int = 1, extract: bool = True, plume_scale: float = 1.6) -> dict[str, Any]:
    """A STAND-IN real-plume library (schema-identical to :func:`extract_library`'s; screen ``standin``): *n*
    elements cut by :func:`extract_plume` from :func:`standin_frame` composites of *alphas* (cycled; default
    :func:`standin_alpha` shapes), *per_source* per source, sources named so both splits
    (:func:`.plume_library.element_split`) get at least *min_val_sources* / one.  Without *extract* each element is
    the composite's truth (:func:`truth_element`) instead of its cut.  For tests and smoke renders of generator 5.0.0
    before the real library exists -- never for training."""
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    n_src = max(2, -(-int(n) // max(1, per_source)))
    names, i = {"train": [], "val": []}, 0
    while len(names["val"]) < min_val_sources or len(names["train"]) + len(names["val"]) < n_src \
            or not names["train"]:
        nm = f"standin:{seed}:{i:04d}"
        names[PL.element_split(nm)].append(nm)
        i += 1
    sources = (names["val"][:min_val_sources]
               + names["train"][:max(1, n_src - min_val_sources)])[:max(n_src, min_val_sources + 1)]
    els, alphas_by, counts = [], {}, Counter()
    k = tries = 0
    while len(els) < n and tries < 6 * n:
        tries += 1
        src = sources[(len(els) // max(1, per_source)) % len(sources)]
        alpha = alphas[k % len(alphas)] if alphas else standin_alpha(rng)
        k += 1
        pol = "light" if rng.random() < light_share else "dark"
        side = 1.0 if rng.random() < 0.5 else -1.0
        fr = standin_frame(rng, alpha, pol, side, plume_scale=plume_scale)
        el = (extract_plume(fr["img"], fr["plume"], fr["exhaust"], fr["vehicle"]) if extract
              else truth_element(fr))
        if "alpha" not in el or not el["ok"]:
            counts["rejected"] += 1
            continue
        el["emitter"], el["emitter_by"], el["behind"] = "tailpipe", "standin", "plain"
        eid = f"z_{len(els):04d}"
        ok_png, buf = cv2.imencode(".png", fr["img"])
        meta = save_element(el, out_dir / "elements", eid, {
            "source": src, "screen": "standin", "ref": f"standin:{eid}", "element_cap": per_source,
            "sha256": hashlib.sha256(buf.tobytes()).hexdigest() if ok_png else "", "polarity_drawn": pol,
            "truth_box": fr["box"]}, fr["img"])
        alphas_by[eid] = el["alpha"]
        els.append(meta)
        counts["ok"] += 1
        counts[f"polarity:{meta['polarity']}"] += 1
    lib = {"schema": PL.LIBRARY_SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "standin": True,
           "cut": "extract_plume" if extract else "truth",
           "what": "STAND-IN library (synthetic composites, real_plumes.make_standin_library): tests and smoke "
                   "renders only, never training", "seed": int(seed), "counts": dict(counts),
           "thresholds": REJECT, "elements": [m["id"] for m in els], "selected": [m["id"] for m in els],
           "tailpipe": [m["id"] for m in els]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "library.json").write_text(json.dumps(lib, indent=1))
    return lib


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="python -m mlcore.training.real_plumes", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("pool", help="ruling 76: select the plume-box frames from the screen sources of a spec")
    o.add_argument("--spec", required=True, help='JSON {"screens": [spec, ...]} (see pool_candidates); relative '
                                                 'paths are relative to the spec file')
    o.add_argument("--out", required=True)
    o.add_argument("--box-cap", type=int, default=None, help="override every source's box cap (0: no cap)")
    b = sub.add_parser("plumebox")
    b.add_argument("--sources", required=True, help="a pool file (pool) or a JSON list of frames")
    b.add_argument("--data-root", default=None)
    b.add_argument("--sheets", required=True)
    b.add_argument("--key", required=True)
    b.add_argument("--name", default="plumebox")
    b.add_argument("--stem", default="plumebox", help="answer file stem (_grader/r5/<stem>_<grader>.json)")
    b.add_argument("--by-source", action="store_true", help="ruling 79: sources together, two halves")
    e = sub.add_parser("extract")
    e.add_argument("--key", required=True)
    e.add_argument("--answers", nargs="+", required=True)
    e.add_argument("--data-root", default=None)
    e.add_argument("--out", required=True)
    e.add_argument("--min-conf", type=int, default=2)
    q = sub.add_parser("elements")
    q.add_argument("--lib", required=True)
    q.add_argument("--cache", required=True)
    q.add_argument("--sheets", required=True)
    q.add_argument("--key", required=True)
    q.add_argument("--data-root", default=None)
    q.add_argument("--all", action="store_true", help="include the automatically rejected elements")
    z = sub.add_parser("standin", help="a STAND-IN library (synthetic composites) for tests and smoke renders")
    z.add_argument("--out", required=True)
    z.add_argument("--cache", default=None, help="take the alpha shapes from this cache's smoke elements")
    z.add_argument("--n", type=int, default=24)
    z.add_argument("--seed", type=int, default=11)
    z.add_argument("--per-source", type=int, default=2)
    z.add_argument("--truth", action="store_true", help="the composites' true alpha, not their cut")
    a = p.parse_args(argv)
    if a.cmd == "standin":
        shapes = None
        if a.cache:
            man = C.load_cache_manifest(a.cache)
            el_root = Path(str(man.get("elements_dir") or a.cache))
            rows = [r for r in C._iter_jsonl(Path(a.cache) / "elements.jsonl") if r.get("kind") != "black"]
            rng = np.random.default_rng(a.seed)
            shapes = []
            for j in rng.permutation(len(rows))[:4 * a.n].tolist():
                rgba = cv2.imread(str(el_root / rows[j]["file"]), cv2.IMREAD_UNCHANGED)
                if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4 or min(rgba.shape[:2]) < 24:
                    continue
                al = rgba[..., 3].astype(np.float32) / 255.0
                al = np.clip(al / max(float(np.quantile(al[al > 0.02], 0.98)) if (al > 0.02).any() else 1.0, 1e-3)
                             * float(rng.uniform(0.5, 0.85)), 0, 1)
                shapes.append(al)
                if len(shapes) >= 2 * a.n:
                    break
        print(json.dumps(make_standin_library(a.out, shapes, n=a.n, seed=a.seed, per_source=a.per_source,
                                              extract=not a.truth)["counts"]))
        return 0
    if a.cmd == "pool":
        spec_path = Path(a.spec)
        pool = select_pool(json.loads(spec_path.read_text())["screens"], spec_path.parent, box_cap=a.box_cap)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(pool, indent=1))
        print(json.dumps({"counts": pool["counts"], "per_screen": pool["per_screen"]}))
    elif a.cmd == "plumebox":
        src = json.loads(Path(a.sources).read_text())
        frames = src["frames"] if isinstance(src, dict) else src
        print(json.dumps(make_plumebox_sheets(frames, a.data_root, a.sheets, a.key, name=a.name, stem=a.stem,
                                              by_source=a.by_source)))
    elif a.cmd == "extract":
        print(json.dumps(extract_library(a.key, a.answers, a.data_root, a.out, min_conf=a.min_conf)["counts"]))
    else:
        print(json.dumps(make_element_sheets(a.lib, a.cache, a.sheets, a.key, data_root=a.data_root,
                                             only_ok=not a.all)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
