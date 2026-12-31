"""Video smoke source: DB-Net smoke regions, assigned to vehicles, confirmed by SmokeUNet.

Why
---
The shipped path segments a fixed exhaust ROI under every vehicle with the
SmokeUNet.  On real footage most of its smoky catches rested on ground shadow,
dirt or bodywork rather than the plume, and plumes rising from vertical stacks
above the cab were never inside the ROI.  DB-Net (:mod:`mlcore.dbnet`) finds
smoke anywhere in the frame; the SmokeUNet then has to agree on the same region.
The two models' errors rarely coincide, which is where most of the false-alarm
reduction comes from.  Numbers and limits: backend README, "Fallback for videos:
DB-Net regions confirmed by SmokeUNet"; the configuration and its provenance are in
:class:`mlcore.config.MLConfig` (``cver_*``, ``dbnet_*``).

Scope: the fallback of the smoke map (:mod:`mlcore.smoke_map_source`), and
**videos only.**  A single still image then gets the shipped exhaust-ROI SmokeUNet
path, because this path's evidence is multi-frame confirmation and it has no
validation on stills (``analyze_media`` decides; see ``mlcore.pipeline._smoke_gate``).
What the two sources share -- regions, their owners, stride and helper boxes -- is
:class:`RegionSource`.

Per frame
---------
1. DB-Net gives P(smoke) per 16x16 block of the raw frame.  Regions are the
   8-connected components of blocks with P >= ``cver_block_threshold`` and at
   least ``cver_min_blocks`` blocks, mapped to frame pixels.
2. Each region goes to at most one vehicle (:func:`assign_regions`):
   a. **overlap wins** -- the vehicle (any vehicle) whose box overlaps the region
      most;
   b. otherwise the nearest *candidate* -- a vehicle whose box centre lies above
      the region's centroid -- measured from the box's bottom edge to the
      region's top edge, if nearer than ``cver_match_distance_px`` (at 960x540,
      scaled by sqrt(frame area));
   c. otherwise a region whose lowest point lies at most ``cver_above_rise`` box
      heights above a box (and no more than half a box height below its top),
      horizontally overlapping the box widened by ``cver_above_side`` of its
      width each side, goes to the vertically nearest such box (a stack plume
      that has risen clear of the cab).
3. The SmokeUNet runs on the region's bounding box (+10 % each side) cut from the
   enhanced working frame; the region is **confirmed** when at least
   ``cver_confirm_min_pixels`` of its own pixels have probability >=
   ``cver_confirm_min_prob`` (``smoke_helper_confirm_min_prob`` in a run with
   helper boxes, :mod:`mlcore.smoke_helpers`; the pipeline sets it).
4. A vehicle with a confirmed region gets a smoke record in the product's usual
   shape (below) and then goes through the unchanged persistence rule.

Stride (``dbnet_stride``): on a GPU DB-Net runs on every sampled frame; on CPU on
every other one, and a vehicle on a skipped frame inherits the previous frame's
confirmed region when its box overlaps a confirmed vehicle's box with IoU >=
``cver_carry_iou`` (same measurements; the region's box moves with the vehicle's
box so the overlay is drawn where the vehicle now is; ``"carried": True``).  No
second mask PNG is written: the carried record points at the PNG written for the
DB-Net frame's record it came from, placed (``mask_box``) at its own moved box,
and has no mask when that PNG was never written (artifact budget spent, write
error).

Smoke record: ``roi`` is the region's crop box, ``mask`` the SmokeUNet
probability inside the region (zero outside it), so the annotation overlay and
the saved mask PNG show exactly the confirmed evidence; ``features``, ``density``,
``intensity`` and ``severity`` come from the same functions as the shipped path
(:mod:`mlcore.intensity`), measured on that mask and crop.  With several
confirmed regions on one vehicle, the one with the most confirming pixels is
reported.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
import torch

from .dbnet import REF_H, REF_W
from .intensity import classify_severity, extract_features, severity_score, smoke_density

Box = tuple[float, float, float, float]
GridFn = Callable[[np.ndarray], np.ndarray]


def resolve_stride(setting: str, device: torch.device | str) -> int:
    """DB-Net stride for a device: ``"auto"`` -> 1 on cuda/mps, 2 on cpu; ``"1"``/``"2"`` force."""
    if str(setting) in {"1", "2"}:
        return int(setting)
    kind = (device.type if isinstance(device, torch.device) else str(device)).split(":")[0]
    return 1 if kind in {"cuda", "mps"} else 2


def block_regions(grid: np.ndarray, threshold: float, min_blocks: int, h: int, w: int) -> list[dict[str, Any]]:
    """8-connected smoke regions of a block grid, in pixels of an ``h x w`` frame."""
    mask = (np.asarray(grid, np.float32) >= threshold).astype(np.uint8)
    if not mask.any():
        return []
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    sx, sy = w / float(grid.shape[1]), h / float(grid.shape[0])  # frame px per input block
    out = []
    for c in range(1, count):
        ys, xs = np.nonzero(labels == c)
        if len(xs) < min_blocks:
            continue
        x0, x1 = xs * sx, np.minimum((xs + 1) * sx, w)
        y0, y1 = ys * sy, np.minimum((ys + 1) * sy, h)
        tops: dict[int, int] = {}
        for x, y in zip(xs, ys):
            tops[int(x)] = min(tops.get(int(x), 1 << 30), int(y))
        out.append({
            "block": (int(ys[0]), int(xs[0])),      # one of its blocks, by its place in the grid
            "x0": x0, "x1": x1, "y0": y0, "y1": y1, "cy": float(((y0 + y1) / 2.0).mean()),
            "values": np.asarray(grid)[ys, xs],
            "tops": np.array([(cx * sx, min((cx + 1) * sx, w), cy * sy) for cx, cy in tops.items()], np.float32),
        })
    return out


def _overlap(region: Mapping[str, Any], box: Box) -> float:
    bx0, by0, bx1, by1 = box
    ix = np.clip(np.minimum(region["x1"], bx1) - np.maximum(region["x0"], bx0), 0, None)
    iy = np.clip(np.minimum(region["y1"], by1) - np.maximum(region["y0"], by0), 0, None)
    return float((ix * iy).sum())


def _edge_distance(region: Mapping[str, Any], box: Box) -> float:
    """Distance from the box's bottom edge segment to the region's top edge."""
    x0, _y0, x1, y1 = box
    t = region["tops"]
    dx = np.maximum(0.0, np.maximum(t[:, 0] - x1, x0 - t[:, 1]))
    return float(np.sqrt(dx ** 2 + (t[:, 2] - y1) ** 2).min())


def assign_regions(regions: Sequence[Mapping[str, Any]], boxes: Sequence[Box], dist_px: float,
                   above_rise: float, above_side: float) -> list[int]:
    """Owner vehicle index per region (``-1``: none); rule in the module docstring."""
    owners = []
    for c in regions:
        overlaps = [(k, _overlap(c, b)) for k, b in enumerate(boxes)]
        overlaps = [(k, a) for k, a in overlaps if a > 0]
        if overlaps:
            owners.append(max(overlaps, key=lambda t: t[1])[0])
            continue
        candidates = [k for k, b in enumerate(boxes) if (b[1] + b[3]) / 2.0 < c["cy"]]
        if dist_px > 0 and candidates:
            k, d = min(((k, _edge_distance(c, boxes[k])) for k in candidates), key=lambda t: t[1])
            if d < dist_px:
                owners.append(k)
                continue
        cx0, cx1, bottom = float(c["x0"].min()), float(c["x1"].max()), float(c["y1"].max())
        above = []
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            bw, bh = x1 - x0, y1 - y0
            if (cx1 > x0 - above_side * bw and cx0 < x1 + above_side * bw
                    and y0 - above_rise * bh <= bottom <= y0 + 0.5 * bh):
                above.append((k, abs(y0 - bottom)))
        owners.append(min(above, key=lambda t: t[1])[0] if above else -1)
    return owners


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _follow(roi: Mapping[str, int], before: Box, after: Box, shape: Sequence[int]) -> dict[str, int]:
    """*roi* moved by the vehicle box's top-left displacement, kept inside the frame."""
    h, w = int(shape[0]), int(shape[1])
    x = int(round(roi["x"] + after[0] - before[0]))
    y = int(round(roi["y"] + after[1] - before[1]))
    return {"x": min(max(0, x), max(0, w - roi["w"])), "y": min(max(0, y), max(0, h - roi["h"])),
            "w": roi["w"], "h": roi["h"]}


def _crop_box(outline: Sequence[float], h: int, w: int) -> tuple[int, int, int, int]:
    """The *outline* ``(x0, y0, x1, y1)`` in whole pixels and 10 % larger on each side, inside the frame."""
    x0, y0, x1, y1 = int(outline[0]), int(outline[1]), math.ceil(outline[2]), math.ceil(outline[3])
    px, py = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def _region_crop(region: Mapping[str, Any], h: int, w: int) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """The region's crop box (bbox + 10 % each side, inside the frame) and its pixel mask in that box.

    Each block covers ``[int(y0), ceil(y1)) x [int(x0), ceil(x1))`` frame pixels, as
    in the evaluation; the blocks are drawn into a bbox-sized array rather than a
    full-frame one (same result, no per-region full-frame allocation).
    """
    x0 = region["x0"].astype(np.int64)
    y0 = region["y0"].astype(np.int64)
    x1 = np.ceil(region["x1"]).astype(np.int64)
    y1 = np.ceil(region["y1"]).astype(np.int64)
    box = _crop_box((x0.min(), y0.min(), x1.max(), y1.max()), h, w)
    inside = np.zeros((box[3] - box[1], box[2] - box[0]), bool)
    for a, b, c, d in zip(y0 - box[1], y1 - box[1], x0 - box[0], x1 - box[0]):
        inside[a:b, c:d] = True
    return box, inside


def _box(detection: Mapping[str, Any]) -> Box:
    b = detection["bbox"]
    return (float(b["x"]), float(b["y"]), float(b["x"] + b["w"]), float(b["y"] + b["h"]))


class RegionSource:
    """Per-media smoke analyser: regions of a P(smoke) grid, each given to one vehicle.

    Holds the stride / carry-over state.  A subclass sets the region settings and
    decides in :meth:`_confirm_owned` which owned regions are smoke.
    """

    #: What messages call the source.
    label = ""
    #: What happens when it fails on a frame: the file is done again without it (``True``), or the
    #: shipped path takes over from that frame on.
    ends_the_pass = False

    @staticmethod
    def score(features: Mapping[str, float], detection: Mapping[str, Any], frame_shape) -> float:
        """How bad a region with these *features* is on *detection*, 0-1."""
        return severity_score(features, detection.get("confidence", 0.0), frame_shape)

    def __init__(self, config: Any, grid_fn: GridFn, stride: int, block_threshold: float, min_blocks: int) -> None:
        self.config = config
        self.grid_fn = grid_fn
        self.stride = max(1, int(stride))
        self.block_threshold = block_threshold
        self.min_blocks = min_blocks
        #: P(smoke) grid of the frame in hand, and all its regions (``None``: it has no grid, see ``unowned``).
        #: The ``"owner"`` of a region is the box it was given to: the vehicles are counted first, then
        #: the helper boxes; a region without an owner has no such key.
        self._grid: np.ndarray | None = None
        self.regions: list[dict[str, Any]] | None = None
        self._seen = 0
        self._previous: list[tuple[Box, dict[str, Any]]] = []
        #: Regions of the frame in hand that no box owns: after :meth:`analyze` no
        #: vehicle, after :meth:`analyze_helpers` no helper box either.  ``None``: this
        #: frame has no grid (a skipped frame, or one without any box).
        self.unowned: list[dict[str, Any]] | None = None
        # helper boxes: the vehicle regions carried onto the frame, and the helpers'
        # own carry-over state.
        self._carried_from: list[int] = []
        self._previous_helpers: list[tuple[Box, dict[str, Any]]] = []

    def analyze(self, raw: np.ndarray, working: np.ndarray, detections: Sequence[Mapping[str, Any]],
                blob_floor: float, index: int | None = None) -> dict[int, dict[str, Any]]:
        """``{detection index: smoke record}`` for this frame's confirmed vehicles.

        *index* is the sampled frame's position in the run (0, 1, 2, ...); it sets
        the stride phase, so a frame that failed before reaching this method does
        not shift which frames run DB-Net.  ``None`` counts the calls instead.
        """
        if index is None:
            index = self._seen
        self._seen = index + 1
        self.regions = self.unowned = None
        self._carried_from = []
        boxes = [_box(d) for d in detections]
        if self.stride > 1 and index % self.stride:
            carried: dict[int, dict[str, Any]] = {}
            for k, b in enumerate(boxes):
                for j, (prev_box, record) in enumerate(self._previous):
                    if iou(b, prev_box) >= self.config.cver_carry_iou:
                        # Same evidence and measurements; only the region's position
                        # follows the vehicle so the overlay lands on this frame.
                        carried[k] = {**record, "roi": _follow(record["roi"], prev_box, b, working.shape),
                                      "carried": True}
                        self._carried_from.append(j)
                        break
            return carried
        # Forget the last DB-Net frame first: if this one fails, nothing stale is carried.
        self._previous = []
        out = self._confirm(raw, working, detections, boxes, blob_floor)
        self._previous = [(boxes[k], rec) for k, rec in out.items()]
        return out

    def analyze_helpers(self, raw: np.ndarray, working: np.ndarray, detections: Sequence[Mapping[str, Any]],
                        helpers: Sequence[Mapping[str, Any]], index: int) -> dict[int, dict[str, Any]]:
        """``{helper index: smoke record}``: helper boxes on the regions no vehicle got.

        Call after :meth:`analyze` on the same frame and *detections*; it never
        changes what that returns, on this frame or a later one.  On a skipped frame
        (stride 2) a helper carries the previous frame's region over from a helper or
        from a vehicle, unless a vehicle already carried it.  Each region goes to one
        helper, the one overlapping its box most, and is scored with that helper's
        own confidence.
        """
        boxes = [_box(d) for d in helpers]
        if self.stride > 1 and index % self.stride:
            # A vehicle's region keeps its measurements but not its mask file, which
            # is removed with that vehicle's record if its smoke is discarded.
            sources = self._previous_helpers + [
                (box, {**record, "_mask_artifact": None}) for j, (box, record) in enumerate(self._previous)
                if j not in self._carried_from]
            pairs = [(iou(b, source[0]), k, j) for k, b in enumerate(boxes) for j, source in enumerate(sources)]
            out: dict[int, dict[str, Any]] = {}
            used: set[int] = set()
            for overlap, k, j in sorted(pairs, key=lambda t: (-t[0], t[1], t[2])):
                if overlap < self.config.cver_carry_iou or k in out or j in used:
                    continue
                used.add(j)
                prev_box, record = sources[j]
                out[k] = {**record, "roi": _follow(record["roi"], prev_box, boxes[k], working.shape),
                          **self._severity(record["features"], helpers[k], working.shape),
                          "carried": True}
            return out
        self._previous_helpers = []
        if not helpers:
            return {}
        if self.unowned is None and not detections:   # analyze() skips the network on a frame without vehicles
            self.unowned = self._regions(raw, working)
        if not self.unowned:
            return {}
        regions = self.unowned
        owners = self._share_out(regions, boxes, working, first=len(detections))
        out = self._confirm_owned(regions, owners, working, helpers)
        self._previous_helpers = [(boxes[k], rec) for k, rec in out.items()]
        return out

    def unidentified(self, raw: np.ndarray, working: np.ndarray) -> dict[str, Any] | None:
        """Smoke of the frame in hand that belongs to no box, as one vehicle record; ``None``: not reported."""
        return None

    def free_regions(self, raw: np.ndarray, working: np.ndarray, index: int) -> Any:
        """Regions of a video frame without a vehicle (:mod:`mlcore.smoke_unowned`); ``None``: not collected."""
        return None

    def all_regions(self, raw: np.ndarray, working: np.ndarray, index: int) -> Any:
        """All regions of a video frame whoever owns them (:mod:`mlcore.smoke_unowned`); ``None``: not collected."""
        return None

    def plume_regions(self, boxes: Sequence[Mapping[str, Any]]) -> Any:
        """All regions of a video frame with the *boxes* they touch (:mod:`mlcore.plumes`); ``None``: not collected."""
        return None

    def _regions(self, raw: np.ndarray, working: np.ndarray) -> list[dict[str, Any]]:
        h, w = working.shape[:2]
        self._grid = self.grid_fn(raw)
        self.regions = block_regions(self._grid, self.block_threshold, self.min_blocks, h, w)
        return self.regions

    def _share_out(self, regions, boxes: Sequence[Box], working: np.ndarray, first: int = 0) -> list[int]:
        """The owner of each region, noted on it as well; what gets none stays in :attr:`unowned`."""
        owners = self._owners(regions, boxes, working)
        for region, owner in zip(regions, owners):
            if owner >= 0:
                region["owner"] = first + owner
        self.unowned = [region for region, owner in zip(regions, owners) if owner < 0]
        return owners

    def _owners(self, regions, boxes: Sequence[Box], working: np.ndarray) -> list[int]:
        cfg = self.config
        h, w = working.shape[:2]
        scale = math.sqrt(h * w / float(REF_W * REF_H))
        return assign_regions(regions, boxes, cfg.cver_match_distance_px * scale, cfg.cver_above_rise,
                              cfg.cver_above_side)

    def _confirm(self, raw, working, detections, boxes, blob_floor) -> dict[int, dict[str, Any]]:
        del blob_floor  # the confirmation counts pixels; the persistence rule does the rest
        if not detections:
            return {}
        regions = self.unowned = self._regions(raw, working)
        if not regions:
            return {}
        return self._confirm_owned(regions, self._share_out(regions, boxes, working), working, detections)

    def _confirm_owned(self, regions, owners, working, detections) -> dict[int, dict[str, Any]]:
        """A smoke record per detection that owns a region which is smoke."""
        raise NotImplementedError

    def _severity(self, features: Mapping[str, float], detection: Mapping[str, Any] | None, shape) -> dict[str, Any]:
        """A region's ``intensity`` and ``severity`` on *detection*."""
        intensity = self.score(features, detection, shape)
        return {"intensity": intensity,
                "severity": classify_severity(intensity, self.config.severity_low_max,
                                              self.config.severity_moderate_max)}

    def _record(self, box: tuple[int, int, int, int], mask: np.ndarray, binarise_at: float, confidence: float,
                source: str, detection: Mapping[str, Any] | None, working: np.ndarray) -> dict[str, Any]:
        """The smoke record of one region: *mask* is P(smoke) in its crop *box*, zero outside the region."""
        features = extract_features(mask, working[box[1]:box[3], box[0]:box[2]], binarise_at=binarise_at)
        return {
            "mask": mask,
            "roi": {"x": box[0], "y": box[1], "w": box[2] - box[0], "h": box[3] - box[1]},
            **self._severity(features, detection, working.shape),
            "density": smoke_density(features),
            "confidence": round(confidence, 6),
            "area_ratio": features["area_ratio"],
            "opacity": features["mean_opacity"],
            "features": features,
            "source": source,
        }


class CVerSource(RegionSource):
    """DB-Net regions confirmed by the SmokeUNet (videos)."""

    label = "DB-Net"

    def __init__(self, config: Any, segmenter: Any, grid_fn: GridFn, stride: int) -> None:
        super().__init__(config, grid_fn, stride, config.cver_block_threshold, config.cver_min_blocks)
        self.segmenter = segmenter

    def _confirm_owned(self, regions, owners, working, detections) -> dict[int, dict[str, Any]]:
        """Run the SmokeUNet on every owned region; a smoke record per detection it confirms."""
        cfg = self.config
        h, w = working.shape[:2]
        todo = []
        for region, owner in zip(regions, owners):
            if owner < 0:
                continue
            box, inside = _region_crop(region, h, w)
            todo.append((owner, box, inside))
        if not todo:
            return {}
        crops = [working[b[1]:b[3], b[0]:b[2]] for _o, b, _m in todo]
        # No classical fallback here: a SmokeUNet failure raises into the pipeline,
        # which switches the run to the shipped path and records why.
        segmented = self.segmenter.segment_many(crops, fallback=False)
        best: dict[int, tuple] = {}
        for (owner, box, inside), (prob, _conf) in zip(todo, segmented):
            p = np.asarray(prob, np.float32)
            if p.shape != inside.shape:
                p = cv2.resize(p, (inside.shape[1], inside.shape[0]), interpolation=cv2.INTER_LINEAR)
            values = p[inside]
            confirming = int((values >= cfg.cver_confirm_min_prob).sum())
            if confirming < cfg.cver_confirm_min_pixels:
                continue
            if owner not in best or confirming > best[owner][0]:
                best[owner] = (confirming, box, np.where(inside, p, 0.0).astype(np.float32), float(values.max()))
        return {owner: self._record(box, mask, cfg.mask_threshold, peak, "dbnet_confirmed", detections[owner], working)
                for owner, (_n, box, mask, peak) in best.items()}


#: First line printed by ``python -m mlcore.smoke_cver`` when the smoke map / this path is
#: what the configuration asks for and is usable.
STATUS_MAP = "smoke detector: smoke map (photos and videos)"
STATUS_READY = "smoke detector: DB-Net confirmed (video)"
STATUS_PREFIX = "smoke detector:"
STILLS_NOTE = ("stills: SmokeUNet exhaust-ROI path (DB-Net confirmation is multi-frame evidence "
               "and has no validation on still images)")


def status_lines(config: Any | None = None) -> list[str]:
    """What the launcher prints: which smoke detector videos and stills will use.

    The first line is :data:`STATUS_MAP` or :data:`STATUS_READY` when that detector
    loaded and verified, otherwise ``"smoke detector: SmokeUNet exhaust ROI"``.  A
    detector that only stands in for a better one adds ``" (fallback: <reason>)"``.
    """
    from .config import MLConfig  # noqa: PLC0415
    from .pipeline import SMOKE_STATUS_MAP, _smoke_gate, _vehicle_detector_result  # noqa: PLC0415

    config = (config or MLConfig()).validate()
    gate = _smoke_gate(config, "video")
    instead = f" (fallback: {gate.reason})" if gate.reason else ""
    if not gate.ready:
        return [f"{STATUS_PREFIX} SmokeUNet exhaust ROI{instead}"]
    every = ("every sampled frame" if gate.stride == 1 else
             "every other sampled frame, regions carried over in between")
    helpers = "helper boxes: " + ("on (low-confidence vehicle boxes, smoke step only)" if gate.helper_boxes else "off")
    if gate.status == SMOKE_STATUS_MAP:
        every += (f"; motion reader not used ({gate.motion_reason})" if gate.motion is None
                  else ", corrected by the motion reader")
        detector = _vehicle_detector_result(config, gate)
        vehicles = "vehicle detector: " + detector["model"] + (f" ({detector['reason']})" if detector["reason"] else "")
        second = []
        if gate.second_wanted:
            named = gate.as_result()["second_vehicle_detector"]
            second = [f"second vehicle detector (videos): {named or f'not used ({gate.second_reason})'}"]
        return [STATUS_MAP, f"smoke map on {gate.device}: photos; in videos {every}", vehicles, *second, helpers]
    return [STATUS_READY + instead, f"DB-Net on {gate.device}: {every}", helpers, STILLS_NOTE]


if __name__ == "__main__":  # python -m mlcore.smoke_cver  -> the launcher's status lines
    print("\n".join(status_lines()))
    sys.exit(0)
