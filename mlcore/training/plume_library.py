"""Generator 5.0.0 (rulings 73, 78, 79): the real-plume element library as the generator reads and places it.

The library is :mod:`.real_plumes`' step-2 output: ``library.json`` (schema :data:`LIBRARY_SCHEMA`) and one
``elements/<id>.json`` (schema :data:`ELEMENT_SCHEMA`) per element with its 16-bit alpha at native resolution.  The
generator's plume density comes from it only (``PLUME_DENSITY = "library"``):

* **which elements** -- ``library.json``'s ``selected`` (the per-source cap's choice among the automatically accepted
  ones) that are also in its ``tailpipe`` list and say ``emitter = tailpipe`` (v1 places tailpipe plumes only);
* **split** -- by the element's source (its video / page, :func:`element_split`: the generator's seeded group hash in
  the ``plume`` namespace), so no source gives elements to both splits;
* **sampling** -- uniform over sources first, then over that source's elements (ruling 78: a video with ten elements
  is no more likely than one with one), within the tile's drawn polarity when the library has it;
* **placement** (:func:`place_element`) -- scaled so the element's source vehicle width becomes the target box's
  width, flipped to trail to the drawn side, turned by at most :data:`ROTATION_DEG`, its exhaust anchor on the
  target's tailpipe point (:func:`tailpipe_target`: :data:`TAILPIPE_X` of the box width on the side it trails to,
  just below the bumper line);
* **bumper line** (:func:`bumper_weight`, ruling 79) -- inside the box's x-range no smoke above ``y0 + f h`` (f by
  vehicle type, :data:`BUMPER_LINE`), ramped in over :data:`BUMPER_RAMP` of the box height below it; outside the
  x-range the plume is free (it may rise beside the vehicle);
* **colour** (:func:`relit_field`) -- the element's smoke colour field relit to the target scene: its albedo (the
  field's luminance over its source scene's ambient) times the target's ambient (soot) or the local light (mist).
  The alpha keeps its own density.

Pure numpy / OpenCV; nothing here imports the generator (it imports this module).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

ELEMENT_SCHEMA = "asg.r5_element/1"
LIBRARY_SCHEMA = "asg.r5_library/1"
#: Where a cache keeps its library (``<cache>/real_plumes/library.json``) when no path is given.
LIBRARY_DIR = "real_plumes"
#: An explicit library directory for the generator (overrides the cache's own).
LIBRARY_ENV = "ASG_PLUME_LIBRARY"
#: The generator's split hash (``composite_dataset._split_of``), in its own ``plume`` namespace.
SPLIT_NAMESPACE = "plume"
VAL_FRACTION = 0.20
SPLIT_SEED = 20261202

#: Placement: at most this rotation either way (degrees), about the exhaust anchor.
ROTATION_DEG = 8.0
#: The tailpipe's x as a share of the box width, for a plume trailing left / right (motorcycles: nearer the wheel).
TAILPIPE_X = (0.20, 0.80)
TAILPIPE_X_MOTORCYCLE = (0.35, 0.65)
#: ... jittered by up to this share of the box width.
TAILPIPE_X_JITTER = 0.05
#: A side source's tailpipe: its rear end, this share range of the box width in from the rear side.
REAR_END_X = (0.02, 0.22)
#: The anchor's height: below the bumper line's ramp by up to this share of the box height.
TAILPIPE_BAND = 0.06
#: Ruling 79: the bumper line -- the share of the box height (from its top) above which no smoke lies inside the
#: box's x-range.  Tail-lights sit above it for every type.  A motorcycle's plume leaves from the rear-wheel band.
BUMPER_LINE = {"car": 0.80, "van": 0.80, "suv": 0.80, "rickshaw": 0.80, "truck": 0.85, "bus": 0.88,
               "motorcycle": 0.70}
BUMPER_LINE_DEFAULT = 0.80
#: ... the smoke ramps in over this share of the box height below the line,
BUMPER_RAMP = 0.04
#: ... and over this share of the box width in from each side of the box (no hard cut along the box's edge).
BUMPER_SIDE_RAMP = 0.03
#: Shrink-to-fit (OFF: the approved 5.0.0 placement scales the element to its vehicle only): the scales the generator
#: tries, in order, for one drawn placement before it draws another element -- e.g. ``(1.0, 0.8, 0.64, 0.5)`` shrinks a
#: plume that breaks a placement rule (never grows it), as the sim plume is fitted to the rules.
FIT_SCALES = (1.0,)
#: Relighting: soot's albedo against the ambient is at most this; the tint of the light is this share of the
#: ambient's own colour (the rest grey), as at extraction.
SOOT_ALBEDO_MAX = 0.5
LIGHT_TINT = 0.25


def element_split(source: str, val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> str:
    """The split of every element of *source* (``composite_dataset._split_of(SPLIT_NAMESPACE, source)``)."""
    digest = hashlib.sha256(f"{seed}|{SPLIT_NAMESPACE}|{source}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 2.0 ** 32 < val_fraction else "train"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _y(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float32)
    return 0.114 * c[..., 0] + 0.587 * c[..., 1] + 0.299 * c[..., 2]


# --------------------------------------------------------------------------- #
# the library
# --------------------------------------------------------------------------- #

class PlumeLibrary:
    """The placeable elements of a real-plume library for one split (``None``: both).

    ``records``: one dict per element -- ``key`` (its id), ``dataset`` (``r5:<screen>``), ``kind``
    (``"real_plume"``), ``group`` (its source), ``split`` and ``meta`` (its ``<id>.json``).  :meth:`pick` samples a
    source first, then one of its elements.
    """

    def __init__(self, root: str | Path, split: str | None = None, *, emitter: str = "tailpipe",
                 cache_size: int = 64) -> None:
        self.root = Path(root)
        path = self.root / "library.json"
        if not path.is_file():
            raise FileNotFoundError(f"no real-plume library at {self.root} (library.json)")
        lib = json.loads(path.read_text())
        if lib.get("schema") != LIBRARY_SCHEMA:
            raise ValueError(f"{path}: schema {lib.get('schema')!r}, expected {LIBRARY_SCHEMA}")
        self.library_sha256 = _sha256(path)
        selected = list(lib.get("selected") or [])
        tail = set(lib.get("tailpipe") or [])
        self.emitter = emitter
        self.all: list[dict[str, Any]] = []
        dropped: dict[str, int] = {}
        for eid in sorted(selected):
            if emitter == "tailpipe" and eid not in tail:
                dropped["not_tailpipe"] = dropped.get("not_tailpipe", 0) + 1
                continue
            meta = json.loads((self.root / "elements" / f"{eid}.json").read_text())
            if meta.get("schema") != ELEMENT_SCHEMA:
                raise ValueError(f"element {eid}: schema {meta.get('schema')!r}, expected {ELEMENT_SCHEMA}")
            if not meta.get("ok"):
                dropped["rejected"] = dropped.get("rejected", 0) + 1
                continue
            if emitter and meta.get("emitter") != emitter:
                dropped["emitter"] = dropped.get("emitter", 0) + 1
                continue
            src = meta.get("source") or {}
            group = str(src.get("source") or eid)
            self.all.append({"key": eid, "dataset": f"r5:{src.get('screen') or 'unknown'}", "kind": "real_plume",
                             "group": group, "split": element_split(group), "meta": meta})
        self.dropped = dropped
        self.split = split
        self.records = [r for r in self.all if split is None or r["split"] == split]
        self._by_source: OrderedDict[str, list[int]] = OrderedDict()
        self._by_pol: dict[str, OrderedDict[str, list[int]]] = {}
        for i, r in enumerate(self.records):
            self._by_source.setdefault(r["group"], []).append(i)
            pol = str(r["meta"].get("polarity"))
            self._by_pol.setdefault(pol, OrderedDict()).setdefault(r["group"], []).append(i)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = int(cache_size)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def sources(self) -> list[str]:
        return list(self._by_source)

    def polarities(self) -> dict[str, dict[str, int]]:
        """Per polarity: its sources and elements."""
        return {p: {"sources": len(d), "elements": sum(len(v) for v in d.values())} for p, d in sorted(self._by_pol.items())}

    def pick(self, rng: np.random.Generator, polarity: str | None = None) -> tuple[dict[str, Any], bool]:
        """A source uniformly, then one of its elements uniformly -- among the elements of *polarity* when the
        library (this split) has any; else among all of them, and the second value is ``True`` (a fallback)."""
        pool = self._by_pol.get(polarity) if polarity else None
        fallback = bool(polarity) and not pool
        if not pool:
            pool = self._by_source
        if not pool:
            raise ValueError(f"real-plume library {self.root} has no element for split {self.split!r}")
        srcs = list(pool)
        idx = pool[srcs[int(rng.integers(len(srcs)))]]
        return self.records[idx[int(rng.integers(len(idx)))]], fallback

    def alpha(self, rec: Mapping[str, Any], verify: bool = True) -> np.ndarray:
        """The element's alpha (float32 0-1, native resolution; its file's sha256 checked against the element's
        record on first load)."""
        key = str(rec["key"])
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        meta = rec["meta"]
        path = self.root / "elements" / str(meta.get("alpha_file") or f"{key}_alpha.png")
        if verify and meta.get("alpha_sha256") and _sha256(path) != meta["alpha_sha256"]:
            raise ValueError(f"element {key}: {path.name} does not match its recorded sha256")
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(path)
        if raw.ndim == 3:
            raw = raw[..., 0]
        scale = 65535.0 if raw.dtype == np.uint16 else 255.0
        a = np.clip(raw.astype(np.float32) / scale, 0.0, 1.0)
        a.setflags(write=False)
        self._cache[key] = a
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return a

    def describe(self) -> dict[str, Any]:
        splits: dict[str, int] = {}
        for r in self.all:
            splits[r["split"]] = splits.get(r["split"], 0) + 1
        return {"library_sha256": self.library_sha256, "emitter": self.emitter, "split": self.split,
                "elements": len(self.records), "sources": len(self._by_source), "polarities": self.polarities(),
                "all_by_split": dict(sorted(splits.items())), "dropped": dict(sorted(self.dropped.items()))}

    def exclusion_hits(self, hits: Callable[..., list[str]]) -> list[str]:
        """Every element (both splits) whose source frame or source id the evaluation exclusion list names:
        ``hits(sha256=..., fields=..., rel=...)`` is ``ExclusionList.hits``."""
        bad = []
        for r in self.all:
            src = r["meta"].get("source") or {}
            why = hits(sha256=[str(src.get("sha256") or "")],
                       fields=[str(src.get(k) or "") for k in ("source", "ref", "id", "screen_id")], rel="")
            if why:
                bad.append(f"{r['key']} ({', '.join(sorted(set(why)))})")
        return bad


def resolve_library(explicit: str | Path | None, env: Mapping[str, str], dirs: Iterable[Path]) -> Path:
    """Where the generator's library is: *explicit*, else ``$ASG_PLUME_LIBRARY``, else the first of *dirs* (the
    cache, then the cache it was derived from) with a ``real_plumes/library.json``."""
    if explicit:
        return Path(explicit)
    if env.get(LIBRARY_ENV):
        return Path(env[LIBRARY_ENV])
    tried = []
    for d in dirs:
        p = Path(d) / LIBRARY_DIR
        tried.append(str(p))
        if (p / "library.json").is_file():
            return p
    raise FileNotFoundError(f"no real-plume library (set {LIBRARY_ENV}, or build one into <cache>/{LIBRARY_DIR}; "
                            f"tried {tried})")


# --------------------------------------------------------------------------- #
# placement
# --------------------------------------------------------------------------- #

def bumper_line(vehicle_type: str | None) -> float:
    return float(BUMPER_LINE.get(str(vehicle_type or "").lower(), BUMPER_LINE_DEFAULT))


def bumper_weight(shape_hw: Sequence[int], xy: Sequence[int], box: Sequence[float], f: float,
                  ramp: float = BUMPER_RAMP, side_ramp: float = BUMPER_SIDE_RAMP) -> np.ndarray:
    """Ruling 79: the factor (window-sized, top-left at *xy* in frame px) the alpha is multiplied by -- 0 inside the
    ``(x, y, w, h)`` *box*'s x-range above ``y + f h``, ramping to 1 over *ramp* x h below the line and over
    *side_ramp* x w in from the box's sides; 1 elsewhere."""
    hh, ww = int(shape_hw[0]), int(shape_hw[1])
    bx, by, bw, bh = (float(v) for v in box)
    xs = float(xy[0]) + np.arange(ww, dtype=np.float32) + 0.5
    ys = float(xy[1]) + np.arange(hh, dtype=np.float32) + 0.5
    inx = np.clip(np.minimum(xs - bx, bx + bw - xs) / max(side_ramp * bw, 1e-6), 0.0, 1.0)
    above = 1.0 - np.clip((ys - (by + f * bh)) / max(ramp * bh, 1e-6), 0.0, 1.0)
    return (1.0 - above[:, None] * inx[None, :]).astype(np.float32)


def tailpipe_target(box: Sequence[float], view: str, side: float, vehicle_type: str | None,
                    rng: np.random.Generator) -> tuple[float, float]:
    """Where the element's exhaust anchor goes (frame px): a rear (``"r"``) source's tailpipe at :data:`TAILPIPE_X`
    of its width on the side the plume trails to (*side*: -1 left, +1 right); a side source's (``"L"`` / ``"R"``)
    at its rear end (:data:`REAR_END_X`); just below the bumper line (:data:`TAILPIPE_BAND`)."""
    bx, by, bw, bh = (float(v) for v in box)
    if view in ("L", "R"):
        u = float(rng.uniform(*REAR_END_X))
        u = 1.0 - u if view == "R" else u
    else:
        xs = TAILPIPE_X_MOTORCYCLE if str(vehicle_type) == "motorcycle" else TAILPIPE_X
        u = (xs[1] if side > 0 else xs[0]) + float(rng.uniform(-TAILPIPE_X_JITTER, TAILPIPE_X_JITTER))
    f = bumper_line(vehicle_type)
    v = min(f + BUMPER_RAMP + float(rng.uniform(0.0, TAILPIPE_BAND)), 0.995)
    return bx + u * bw, by + v * bh


def element_scale(meta: Mapping[str, Any], alpha_shape: Sequence[int], box_w: float) -> tuple[float, str]:
    """The element's scale: its source vehicle's width (the graded vehicle cells) onto *box_w*; without one, its own
    width onto the box's."""
    vr = meta.get("vehicle_rect")
    if vr and float(vr[2]) - float(vr[0]) >= 2.0:
        return float(box_w) / (float(vr[2]) - float(vr[0])), "vehicle"
    return float(box_w) / max(float(alpha_shape[1]), 1.0), "plume_width"


def place_element(alpha: np.ndarray, meta: Mapping[str, Any], frame_hw: Sequence[int], target: Sequence[float],
                  scale: float, flip: bool, rot_deg: float,
                  ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[float, float]] | None:
    """The element's alpha and its (unrelit, linear) smoke-colour field warped into the frame: scaled by *scale*
    (area filter when shrinking), mirrored when *flip*, turned by *rot_deg* about its anchor, the anchor on *target*;
    clipped to the frame.  Returns ``(alpha, s_field, (x0, y0), direction)`` -- window-sized, top-left at ``(x0,
    y0)``, the plume's direction in the frame -- or ``None`` when nothing of it is in the frame."""
    fh, fw = int(frame_hw[0]), int(frame_hw[1])
    h, w = alpha.shape[:2]
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    a = cv2.resize(np.asarray(alpha, np.float32), (nw, nh),
                   interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    sf = np.asarray(meta.get("s_field") or [[meta.get("s_rgb") or [0.5, 0.5, 0.5]]], np.float32)
    if sf.ndim == 2:
        sf = sf[None]
    S = cv2.resize(sf, (nw, nh), interpolation=cv2.INTER_LINEAR)
    sx, sy = nw / float(w), nh / float(h)
    ax = (float(meta["anchor"][0]) + 0.5) * sx - 0.5
    ay = (float(meta["anchor"][1]) + 0.5) * sy - 0.5
    dx, dy = (float(v) for v in meta.get("direction") or (1.0, 0.0))
    if flip:
        a, S = a[:, ::-1], S[:, ::-1]
        ax, dx = nw - 1.0 - ax, -dx
    th = math.radians(float(rot_deg))
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, s], [-s, c]], np.float64)
    corners = np.array([[-0.5, -0.5], [nw - 0.5, -0.5], [-0.5, nh - 0.5], [nw - 0.5, nh - 0.5]]) - (ax, ay)
    pts = corners @ rot.T + (float(target[0]), float(target[1]))
    x0 = int(max(0, math.floor(pts[:, 0].min()) - 1))
    y0 = int(max(0, math.floor(pts[:, 1].min()) - 1))
    x1 = int(min(fw, math.ceil(pts[:, 0].max()) + 2))
    y1 = int(min(fh, math.ceil(pts[:, 1].max()) + 2))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    t = np.array([float(target[0]) - x0, float(target[1]) - y0]) - rot @ np.array([ax, ay])
    m = np.hstack([rot, t[:, None]]).astype(np.float32)
    out = cv2.warpAffine(np.ascontiguousarray(a), m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    s_out = cv2.warpAffine(np.ascontiguousarray(S), m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    if float(out.max()) <= 1e-4:
        return None
    d = rot @ np.array([dx, dy])
    return np.clip(out, 0.0, 1.0).astype(np.float32), s_out.astype(np.float32), (x0, y0), (float(d[0]), float(d[1]))


# --------------------------------------------------------------------------- #
# colour
# --------------------------------------------------------------------------- #

def relit_field(s_field: np.ndarray, y_src: float, polarity: str, amb_rgb: Sequence[float], amb_y: float,
                sky_y: float, shade: float = 1.0, mist_max: float = 0.99) -> np.ndarray:
    """The element's smoke colour (linear BGR, any shape ``(..., 3)``) in the target scene: its albedo -- the field's
    luminance over its source scene's ambient *y_src* -- times the target's light, tinted by the target's ambient
    (:data:`LIGHT_TINT` of its colour).  Soot (``"dark"``): the ambient *amb_y*, the albedo at most
    :data:`SOOT_ALBEDO_MAX`.  Mist (``"light"``): the light where it is (*amb_y* x *shade*, ``local_shade``), at most
    *mist_max* x the brightest light (the sky's or the ambient)."""
    alb = _y(s_field) / max(float(y_src), 1e-4)
    rgb = np.asarray(amb_rgb, np.float32)
    yy = max(float(_y(rgb)), 1e-6)
    tint = (1.0 - LIGHT_TINT) + LIGHT_TINT * rgb / yy
    if polarity == "dark":
        lum = np.clip(alb, 0.0, SOOT_ALBEDO_MAX) * float(amb_y)
    else:
        lum = np.clip(alb * float(amb_y) * float(shade), 0.0, float(mist_max) * max(float(sky_y), float(amb_y)))
    return np.clip(lum[..., None] * tint, 0.0, 1.0).astype(np.float32)
