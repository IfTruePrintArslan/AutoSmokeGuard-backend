"""Drawing vehicle boxes, smoke masks and severity chips onto frames.

Colours follow the AutoSmokeGuard product palette.  Remember OpenCV works in
**BGR**, so every constant here is stored pre-swapped.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import cv2
import numpy as np

logger = logging.getLogger("asg.ml")

# --------------------------------------------------------------------------- #
# Palette (product hex -> OpenCV BGR)
# --------------------------------------------------------------------------- #
SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "low": (128, 222, 74),       # #4ade80
    "moderate": (36, 191, 251),  # #fbbf24
    "high": (113, 113, 248),     # #f87171
}
VEHICLE_COLOR_BGR: tuple[int, int, int] = (240, 232, 226)  # #e2e8f0 slate-200
PANEL_COLOR_BGR: tuple[int, int, int] = (26, 22, 15)       # #0f172a slate-900
TEXT_LIGHT_BGR: tuple[int, int, int] = (248, 250, 252)     # #f8fafc
TEXT_DARK_BGR: tuple[int, int, int] = (23, 23, 23)

#: Translucency of the smoke overlay, as required by the product spec.
MASK_ALPHA = 0.45

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _scale_for(frame: np.ndarray) -> float:
    """Font/line scale so annotations stay legible on 360p and on 4K alike."""
    shortest = min(frame.shape[:2])
    return float(np.clip(shortest / 640.0, 0.55, 2.0))


def _bbox_of(vehicle: Mapping[str, Any]) -> dict[str, int] | None:
    """Accept either ``bbox`` or ``bounding_box`` and normalise to ints."""
    box = vehicle.get("bbox") or vehicle.get("bounding_box")
    if not isinstance(box, Mapping):
        return None
    try:
        return {
            "x": int(box["x"]),
            "y": int(box["y"]),
            "w": max(1, int(box["w"])),
            "h": max(1, int(box["h"])),
        }
    except (KeyError, TypeError, ValueError):
        return None


def draw_text_with_backing(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.5,
    thickness: int = 1,
    fg: tuple[int, int, int] = TEXT_LIGHT_BGR,
    bg: tuple[int, int, int] = PANEL_COLOR_BGR,
    pad: int = 4,
    anchor: str = "bottom-left",
    bg_alpha: float = 1.0,
) -> tuple[int, int, int, int]:
    """Draw *text* on a filled backing rectangle so it is always readable.

    Args:
        frame: Target BGR image, modified in place.
        text: The string to render.
        origin: Anchor point in pixels.
        scale: ``cv2.putText`` font scale.
        thickness: Stroke thickness.
        fg: Text colour (BGR).
        bg: Backing rectangle colour (BGR).
        pad: Padding around the glyphs.
        anchor: ``"bottom-left"`` (default, *origin* is the text baseline's
            left end) or ``"top-left"`` (*origin* is the box's top-left).
        bg_alpha: Opacity of the backing rectangle.

    Returns:
        The drawn backing rectangle as ``(x0, y0, x1, y1)``.
    """
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    box_w = tw + 2 * pad
    box_h = th + baseline + 2 * pad

    if anchor == "top-left":
        x0, y0 = int(origin[0]), int(origin[1])
    else:
        x0, y0 = int(origin[0]), int(origin[1]) - box_h

    h, w = frame.shape[:2]
    x0 = max(0, min(x0, w - box_w)) if box_w <= w else 0
    y0 = max(0, min(y0, h - box_h)) if box_h <= h else 0
    x1, y1 = min(w, x0 + box_w), min(h, y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)

    if bg_alpha >= 1.0:
        cv2.rectangle(frame, (x0, y0), (x1, y1), bg, thickness=-1)
    else:
        region = frame[y0:y1, x0:x1]
        tile = np.full_like(region, bg, dtype=np.uint8)
        cv2.addWeighted(tile, bg_alpha, region, 1.0 - bg_alpha, 0.0, dst=region)

    baseline_y = y0 + pad + th  # glyph baseline sits `th` below the top padding
    cv2.putText(frame, text, (x0 + pad, baseline_y), _FONT, scale, fg, thickness, cv2.LINE_AA)
    return (x0, y0, x1, y1)


def overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    roi: Mapping[str, int],
    color_bgr: tuple[int, int, int],
    alpha: float = MASK_ALPHA,
    threshold: float = 0.5,
    outline: bool = True,
) -> np.ndarray:
    """Blend a translucent, severity-tinted smoke mask onto *frame* in place.

    Args:
        frame: Target BGR image.
        mask: ``float`` probabilities in ``[0, 1]`` (or ``uint8`` 0-255) sized
            like the ROI; resized if it is not.
        roi: ``{'x','y','w','h'}`` placement of the mask in *frame*.
        color_bgr: Tint colour.
        alpha: Peak opacity of the overlay.
        threshold: Probabilities below this are not drawn.
        outline: Also stroke the plume contour for a crisp edge.

    Returns:
        *frame* (mutated).
    """
    if mask is None or mask.size == 0:
        return frame

    fh, fw = frame.shape[:2]
    x0 = max(0, int(roi.get("x", 0)))
    y0 = max(0, int(roi.get("y", 0)))
    x1 = min(fw, x0 + max(1, int(roi.get("w", 1))))
    y1 = min(fh, y0 + max(1, int(roi.get("h", 1))))
    if x1 <= x0 or y1 <= y0:
        return frame

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.max() > 1.0 + 1e-6:
        m = m / 255.0
    target = (x1 - x0, y1 - y0)
    if (m.shape[1], m.shape[0]) != target:
        m = cv2.resize(m, target, interpolation=cv2.INTER_LINEAR)

    m = np.where(m >= float(threshold), m, 0.0).astype(np.float32)
    if not bool(np.any(m)):
        return frame

    region = frame[y0:y1, x0:x1].astype(np.float32)
    tint = np.empty_like(region)
    tint[:] = color_bgr
    weight = (m * float(alpha))[..., None]
    frame[y0:y1, x0:x1] = np.clip(region * (1.0 - weight) + tint * weight, 0, 255).astype(np.uint8)

    if outline:
        binary = (m >= float(threshold)).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            shifted = [c + np.array([[x0, y0]], dtype=c.dtype) for c in contours]
            cv2.drawContours(frame, shifted, -1, color_bgr, thickness=1, lineType=cv2.LINE_AA)
    return frame


def _legend_geometry(frame: np.ndarray, s: float) -> tuple[int, int, int, int] | None:
    """Pixel rectangle ``(x0, y0, x1, y1)`` the legend occupies, or ``None``."""
    font_scale = 0.42 * s
    thickness = max(1, int(round(s)))
    pad = int(8 * s)
    swatch = int(12 * s)
    line_h = int(18 * s)

    entries = ["LOW", "MODERATE", "HIGH"]
    widths = [cv2.getTextSize(label, _FONT, font_scale, thickness)[0][0] for label in entries]
    title_w = cv2.getTextSize("SMOKE SEVERITY", _FONT, font_scale, thickness)[0][0]

    box_w = max(max(widths) + swatch + 3 * pad, title_w + 2 * pad)
    box_h = line_h * (len(entries) + 1) + pad

    h, w = frame.shape[:2]
    x1, y1 = w - pad, h - pad
    x0, y0 = max(0, x1 - box_w), max(0, y1 - box_h)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return x0, y0, x1, y1


def draw_legend(frame: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Draw the severity colour key in the bottom-right corner."""
    s = scale if scale is not None else _scale_for(frame)
    font_scale = 0.42 * s
    thickness = max(1, int(round(s)))
    pad = int(8 * s)
    swatch = int(12 * s)
    line_h = int(18 * s)

    entries = [("LOW", "low"), ("MODERATE", "moderate"), ("HIGH", "high")]
    title = "SMOKE SEVERITY"
    geometry = _legend_geometry(frame, s)
    if geometry is None:
        return frame
    x0, y0, x1, y1 = geometry

    region = frame[y0:y1, x0:x1]
    panel = np.full_like(region, PANEL_COLOR_BGR, dtype=np.uint8)
    cv2.addWeighted(panel, 0.72, region, 0.28, 0.0, dst=region)
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (90, 82, 70), 1, cv2.LINE_AA)

    cv2.putText(frame, title, (x0 + pad, y0 + line_h - int(4 * s)), _FONT, font_scale, TEXT_LIGHT_BGR, thickness, cv2.LINE_AA)
    for i, (label, key) in enumerate(entries, start=1):
        cy = y0 + line_h * i + line_h - int(6 * s)
        cv2.rectangle(
            frame,
            (x0 + pad, cy - swatch + int(2 * s)),
            (x0 + pad + swatch, cy + int(2 * s)),
            SEVERITY_COLORS_BGR[key],
            -1,
        )
        cv2.putText(frame, label, (x0 + pad + swatch + int(6 * s), cy + int(1 * s)), _FONT, font_scale, TEXT_LIGHT_BGR, thickness, cv2.LINE_AA)
    return frame


def _label_rect(
    frame: np.ndarray, text: str, x: int, y: int, scale: float, thickness: int, pad: int,
) -> tuple[int, int, int, int]:
    """Where :func:`draw_text_with_backing` (top-left anchor) would put a label."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    box_w, box_h = tw + 2 * pad, th + baseline + 2 * pad
    h, w = frame.shape[:2]
    x0 = max(0, min(x, w - box_w)) if box_w <= w else 0
    y0 = max(0, min(y, h - box_h)) if box_h <= h else 0
    return x0, y0, min(w, x0 + box_w), min(h, y0 + box_h)


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], gap: int = 2) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def _place_label(
    frame: np.ndarray,
    text: str,
    box: Mapping[str, int],
    roi: Mapping[str, int] | None,
    taken: Sequence[tuple[int, int, int, int]],
    scale: float,
    thickness: int,
    pad: int,
) -> tuple[int, int, int, int] | None:
    """Greedy label placement: first free candidate spot, else ``None`` (skip).

    Candidates, in order: just above the vehicle box, just below the smoke ROI,
    just below the vehicle box, inside the box top, then the same spots nudged
    sideways.  A spot is free when it overlaps no label already placed and no
    reserved rectangle (stamp, legend).
    """
    x, y, w, h = box["x"], box["y"], box["w"], box["h"]
    (_tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    label_h = th + baseline + 2 * pad
    gap = max(2, int(2 * scale))

    anchors: list[tuple[int, int]] = [(x, y - label_h - gap)]
    if roi:
        anchors.append((int(roi.get("x", x)), int(roi.get("y", y)) + int(roi.get("h", h)) + gap))
    anchors += [(x, y + h + gap), (x, y + gap)]
    # Sideways nudges: slide along the box, then step a further label height up/down.
    extra: list[tuple[int, int]] = []
    for ax, ay in list(anchors):
        extra += [(ax + w // 2, ay), (ax - w // 2, ay)]
    for ax, ay in list(anchors[:3]):
        extra += [(ax, ay - label_h - gap), (ax, ay + label_h + gap)]
    for ax, ay in anchors + extra:
        rect = _label_rect(frame, text, ax, ay, scale, thickness, pad)
        if not any(_overlaps(rect, t) for t in taken):
            return rect
    return None


def draw(
    frame: np.ndarray,
    vehicles: Sequence[Mapping[str, Any]],
    *,
    frame_number: int | None = None,
    timestamp: float | None = None,
    stamp: str | None = None,
    legend: bool = True,
    mask_threshold: float = 0.5,
    copy: bool = True,
) -> np.ndarray:
    """Annotate a frame with vehicle boxes, smoke overlays and severity chips.

    Each entry of *vehicles* may carry a ``smoke`` mapping with ``mask``
    (``np.ndarray`` probabilities), ``roi`` (``{'x','y','w','h'}``),
    ``severity`` and ``intensity``.  Vehicles without ``smoke`` are drawn with
    the neutral box only.

    Args:
        frame: Source BGR image.
        vehicles: Detection dicts (``bbox``/``bounding_box``, ``vehicle_type``,
            ``confidence``, optional ``smoke``).
        frame_number: Shown in the top-left stamp.
        timestamp: Seconds into the media, shown in the top-left stamp.
        stamp: Explicit stamp text, overriding *frame_number*/*timestamp*.
        legend: Draw the severity colour key.
        mask_threshold: Probability cut-off for the overlay.
        copy: Annotate a copy (default) instead of mutating *frame*.

    Returns:
        The annotated BGR image.
    """
    if frame is None or frame.size == 0:
        return frame
    canvas = frame.copy() if copy else frame
    s = _scale_for(canvas)
    box_thickness = max(1, int(round(2 * s)))
    font_scale = 0.5 * s
    text_thickness = max(1, int(round(s)))

    # 1) Smoke overlays first, so boxes and text sit on top of them.
    for vehicle in vehicles or []:
        smoke = vehicle.get("smoke")
        if not isinstance(smoke, Mapping):
            continue
        mask = smoke.get("mask")
        roi = smoke.get("roi") or _bbox_of(vehicle)
        if mask is None or roi is None:
            continue
        color = SEVERITY_COLORS_BGR.get(str(smoke.get("severity", "low")), SEVERITY_COLORS_BGR["low"])
        overlay_mask(canvas, mask, roi, color, alpha=MASK_ALPHA, threshold=mask_threshold)

    # 2) Boxes for every vehicle; labels only for vehicles with smoke.
    #    Clean vehicles get a thin neutral box and no text -- in a dense scene
    #    a "car 53%" chip on every box buries the picture.  Smoking vehicles
    #    get a severity-coloured box and one chip (severity + intensity).
    clean_thickness = max(1, int(round(s)))
    smoking: list[tuple[dict[str, int], Mapping[str, Any], str, tuple[int, int, int]]] = []
    for vehicle in vehicles or []:
        box = _bbox_of(vehicle)
        if box is None:
            continue
        smoke = vehicle.get("smoke")
        if isinstance(smoke, Mapping):
            severity = str(smoke.get("severity", "low"))
            smoking.append((box, smoke, severity, SEVERITY_COLORS_BGR.get(severity, SEVERITY_COLORS_BGR["low"])))
        else:
            cv2.rectangle(
                canvas, (box["x"], box["y"]), (box["x"] + box["w"], box["y"] + box["h"]),
                VEHICLE_COLOR_BGR, clean_thickness, cv2.LINE_AA,
            )
    for box, _smoke, _severity, color in smoking:
        cv2.rectangle(
            canvas, (box["x"], box["y"]), (box["x"] + box["w"], box["y"] + box["h"]),
            color, box_thickness, cv2.LINE_AA,
        )

    # Reserve the stamp and legend so no label lands on them.
    if stamp is None and (frame_number is not None or timestamp is not None):
        parts: list[str] = []
        if frame_number is not None:
            parts.append(f"frame {int(frame_number)}")
        if timestamp is not None:
            parts.append(f"t={float(timestamp):.2f}s")
        stamp = "  |  ".join(parts)
    taken: list[tuple[int, int, int, int]] = []
    stamp_pad = int(5 * s)
    if stamp:
        taken.append(_label_rect(canvas, stamp, int(8 * s), int(8 * s), font_scale, text_thickness, stamp_pad))
    if legend:
        legend_rect = _legend_geometry(canvas, s)
        if legend_rect is not None:
            taken.append(legend_rect)

    # Worst / most intense first, so the labels that matter win contested space.
    severity_rank = {"high": 2, "moderate": 1, "low": 0}
    smoking.sort(
        key=lambda t: (severity_rank.get(t[2], 0), float(t[1].get("intensity") or 0.0)),
        reverse=True,
    )
    label_pad = max(2, int(3 * s))
    for box, smoke, severity, color in smoking:
        chip = severity.upper()
        intensity = smoke.get("intensity")
        if intensity is not None:
            chip += f" {float(intensity):.2f}"
        roi = smoke.get("roi") if isinstance(smoke.get("roi"), Mapping) else None
        rect = _place_label(canvas, chip, box, roi, taken, font_scale, text_thickness, label_pad)
        if rect is None:
            continue  # no free spot: the coloured box still carries the severity
        taken.append(rect)
        draw_text_with_backing(
            canvas, chip, (rect[0], rect[1]),
            scale=font_scale, thickness=text_thickness,
            fg=TEXT_DARK_BGR, bg=color, pad=label_pad, anchor="top-left",
        )

    # 3) Frame / timestamp stamp, top-left.
    if stamp:
        draw_text_with_backing(
            canvas,
            stamp,
            (int(8 * s), int(8 * s)),
            scale=font_scale,
            thickness=text_thickness,
            fg=TEXT_LIGHT_BGR,
            bg=PANEL_COLOR_BGR,
            pad=int(5 * s),
            anchor="top-left",
            bg_alpha=0.78,
        )

    if legend:
        draw_legend(canvas, scale=s)
    return canvas


# --------------------------------------------------------------------------- #
# Pictures of a run on the smoke map
#
# The smoke has to stay visible, so its fill is thin and its outline does the marking.
# Every line has a narrow dark edge; without it a bright one is lost on a bright sky.
# Sizes grow with the longer side of the picture: a page shows a photo of 4000 pixels no larger
# than a small video, and the label has to be readable on both.
# --------------------------------------------------------------------------- #
#: Translucency of the smoke's fill.
FILL_ALPHA = 0.15
#: Colour and translucency of the dark edge.
EDGE_COLOR_BGR: tuple[int, int, int] = (20, 16, 12)
EDGE_ALPHA = 0.55
#: Translucency of the box of a vehicle without smoke.
CLEAN_ALPHA = 0.8
#: What the result page calls smoke that belongs to no vehicle.
UNIDENTIFIED_NAME = "Vehicle not identified"
#: Pieces of a vehicle's smoke below this part of the largest one are not drawn, and holes in it below this
#: part of it are not left open: specks of a few patches, which say nothing and look like dirt.
SPECK = 0.02
#: Text is drawn this many times larger and shrunk: at its own size OpenCV runs small letters together.
_TEXT_OVERSIZE = 4
#: Height of the capital letters below which a label is not made to fit a narrow picture.
SMALLEST_LETTER = 6

Rect = tuple[int, int, int, int]


class _Look(NamedTuple):
    """The sizes for one picture, in pixels."""

    #: Width of the outline of the smoke and of the box of its vehicle.
    line: float
    #: Width of the dark edge on either side.
    edge: float
    #: Height of a capital letter.
    letter: int
    #: How far the outline may leave the mask to be smooth.
    round_off: float

    @classmethod
    def of(cls, frame: np.ndarray) -> _Look:
        size = max(frame.shape[:2]) / 640.0
        line = max(2.0, 2.0 * size)
        return cls(line, max(1.0, 0.3 * line), round(max(9.0, 9.5 * size)), 3.0 * size)


def draw_findings(
    frame: np.ndarray,
    vehicles: Sequence[Mapping[str, Any]],
    *,
    stamp: str | None = None,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """A copy of *frame* on which the smoke of every vehicle is outlined and named.

    Args:
        frame: BGR image.
        vehicles: One entry a vehicle (:func:`mlcore.pictures.findings`):

            * ``bbox``: its box, ``None`` for smoke without a vehicle;
            * ``name``: what the result page calls it, "Truck 1"; ``None``: no vehicle;
            * ``smoke``: its smoke mappings, each with ``mask``, ``roi``, ``severity``,
              ``intensity`` and perhaps a ``mask_threshold`` of its own.  The worst gives
              the colour and the number.  Empty: a clean vehicle, which gets a thin neutral
              box and no label.
        stamp: Text for the top left corner.
        mask_threshold: Where smoke starts in a mask without a threshold of its own.
    """
    canvas = frame.copy()
    look = _Look.of(canvas)
    smoke_at = np.zeros(canvas.shape[:2], np.uint8)
    labels: list[tuple[float, str, tuple[int, int, int], Mapping[str, int] | None, np.ndarray]] = []
    boxes: list[tuple[Mapping[str, int], tuple[int, int, int]]] = []
    for vehicle in vehicles:
        box = _bbox_of(vehicle)
        found = vehicle.get("smoke") or ()
        if not found:
            if box is not None:
                _draw_box(canvas, box, VEHICLE_COLOR_BGR, 0.5 * look.line, look.edge, CLEAN_ALPHA)
            continue
        worst = max(found, key=lambda smoke: float(smoke.get("intensity") or 0.0))
        severity = str(worst.get("severity") or "low")
        color = SEVERITY_COLORS_BGR.get(severity, SEVERITY_COLORS_BGR["low"])
        own = np.zeros_like(smoke_at)
        for smoke in found:
            _add_smoke(own, smoke, float(smoke.get("mask_threshold") or mask_threshold))
        _draw_smoke(canvas, own, color, look)
        smoke_at |= own
        if box is not None:
            boxes.append((box, color))
        value = float(worst.get("intensity") or 0.0)
        labels.append((value, f"{vehicle.get('name') or UNIDENTIFIED_NAME}: {severity.upper()} {value:.2f}",
                       color, box, own))
    for box, color in boxes:
        _draw_box(canvas, box, color, look.line, look.edge)

    taken: list[Rect] = []
    margin = int(round(1.2 * look.letter))
    if stamp:
        taken.append(_draw_label(canvas, stamp, (margin, margin), look, TEXT_LIGHT_BGR, PANEL_COLOR_BGR, 0.72))
    while look.letter > SMALLEST_LETTER and any(_label_size(label[1], look)[0] > canvas.shape[1] for label in labels):
        look = look._replace(letter=look.letter - 1)
    smoke_before = cv2.integral(smoke_at)
    # The worst first, so that it has the first choice of a place.
    for _value, text, color, box, own in sorted(labels, key=lambda label: -label[0]):
        spot = _label_spot(_label_size(text, look), box, own, smoke_before, taken, look)
        if spot is not None:
            taken.append(_draw_label(canvas, text, spot, look, TEXT_DARK_BGR, color))
    return canvas


def _add_smoke(at: np.ndarray, smoke: Mapping[str, Any], threshold: float) -> None:
    """Set the pixels of *at* where *smoke* reaches *threshold*."""
    mask, roi = smoke.get("mask"), smoke.get("roi")
    if mask is None or not roi or not np.size(mask):
        return
    mask = np.asarray(mask)
    if mask.dtype == np.uint8:                  # stored as int(255 * P)
        threshold = int(threshold * 255)
    x, y, w, h = (int(roi[side]) for side in ("x", "y", "w", "h"))
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (max(1, w), max(1, h)), interpolation=cv2.INTER_LINEAR)
    height, width = at.shape
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if right > left and bottom > top:
        at[top:bottom, left:right] |= mask[top - y:bottom - y, left - x:right - x] >= threshold


def _blend(part: np.ndarray, alpha: np.ndarray, color: tuple[int, int, int]) -> None:
    """Lay *color* over *part* in place, with an own translucency for every pixel."""
    on = alpha > 0
    weight = alpha[on][:, None].astype(np.float32)
    part[on] = (part[on] * (1.0 - weight) + np.float32(color) * weight + 0.5).astype(np.uint8)


def _draw_smoke(canvas: np.ndarray, own: np.ndarray, color: tuple[int, int, int], look: _Look) -> None:
    """Tint the pixels set in *own* and draw their outline.

    By the distance of each pixel to the outline: so the line has soft edges at any width,
    and there is none along the border of the picture, where the smoke goes on.
    """
    if not own.any():
        return
    distance = _to_outline(own, look.round_off)
    tinted = cv2.addWeighted(canvas, 1.0 - FILL_ALPHA, np.full_like(canvas, color), FILL_ALPHA, 0.0)
    cv2.copyTo(tinted, (distance <= 0).astype(np.uint8), canvas)

    half = 0.5 * look.line
    away = np.abs(distance)
    near = np.nonzero(away < half + look.edge + 0.5)
    away, pixels = away[near][:, None], canvas[near].astype(np.float32)
    for reach, tone, alpha in ((half + look.edge, EDGE_COLOR_BGR, EDGE_ALPHA), (half, color, 1.0)):
        pixels += (np.float32(tone) - pixels) * alpha * np.clip(reach + 0.5 - away, 0.0, 1.0)
    canvas[near] = (pixels + 0.5).astype(np.uint8)


def _to_outline(inside: np.ndarray, round_off: float) -> np.ndarray:
    """Distance of each pixel to the outline of the pixels set in *inside*, negative within it.

    Small pieces and small holes are left out (:data:`SPECK`), and the outline is smooth: it
    may leave the mask by up to *round_off* pixels.  A large picture is measured on a coarser
    grid, which such an outline does not show.
    """
    h, w = inside.shape
    grid = max(1, round(max(h, w) / 1000))
    small = cv2.resize(inside, (max(1, w // grid), max(1, h // grid)), interpolation=cv2.INTER_AREA)
    if not small.any():
        grid, small = 1, inside
    limit = round_off / grid
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(limit) + 1,) * 2)
    # Inlets narrower than the disc are closed first: what lies behind one would look like a hole.
    small = _without_specks(cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc))
    if small.all():
        return np.full((h, w), -np.inf, np.float32)
    exact = np.where(small, 0.5 - cv2.distanceTransform(small, cv2.DIST_L2, cv2.DIST_MASK_PRECISE),
                     cv2.distanceTransform(1 - small, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 0.5).astype(np.float32)
    smooth = np.clip(cv2.GaussianBlur(exact, (0, 0), limit), exact - limit, exact + limit)
    if smooth.min() > 0:                        # so small that rounding it off would take it away
        smooth = exact
    return cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR) * grid


def _without_specks(inside: np.ndarray) -> np.ndarray:
    """*inside* without its small pieces, and with its small holes closed."""
    limit = 0.0
    for value in (1, 0):
        _count, pieces, stats, _centres = cv2.connectedComponentsWithStats(
            (inside == value).astype(np.uint8), connectivity=4)
        area = stats[:, cv2.CC_STAT_AREA]
        limit = limit or SPECK * max(area[1:], default=0)
        small = area < limit
        small[0] = False                        # all pixels of the other value
        if small.any():
            inside = np.where(small[pieces], 1 - value, inside).astype(np.uint8)
    return inside


def _draw_box(canvas: np.ndarray, box: Mapping[str, int], color: tuple[int, int, int], line: float, edge: float,
              alpha: float = 1.0) -> None:
    """The lines of *box*, inside it, with a dark *edge* on either side of them."""
    line, edge = int(round(line)), int(round(edge))
    height, width = canvas.shape[:2]
    x0, y0 = max(0, box["x"]), max(0, box["y"])
    x1, y1 = min(width, box["x"] + box["w"]), min(height, box["y"] + box["h"])
    _draw_lines(canvas, (x0 - edge, y0 - edge, x1 + edge, y1 + edge), line + 2 * edge,
                EDGE_COLOR_BGR, EDGE_ALPHA * alpha)
    _draw_lines(canvas, (x0, y0, x1, y1), line, color, alpha)


def _draw_lines(canvas: np.ndarray, rect: Rect, line: int, color: tuple[int, int, int], alpha: float) -> None:
    """The four sides of *rect*, *line* pixels wide and inside it, as far as they are in the picture."""
    x0, y0, x1, y1 = rect
    for left, top, right, bottom in ((x0, y0, x1, y0 + line), (x0, y1 - line, x1, y1),
                                     (x0, y0 + line, x0 + line, y1 - line), (x1 - line, y0 + line, x1, y1 - line)):
        part = canvas[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        _blend(part, np.full(part.shape[:2], alpha, np.float32), color)


@lru_cache(maxsize=256)
def _letters(text: str, letter: int) -> np.ndarray:
    """*text* as translucencies in ``[0, 1]``, a capital *letter* pixels high and one letter of space above and below.

    One letter at a time, half a pixel further apart than OpenCV sets them: otherwise small ones touch.
    """
    (_w, capital), _ = cv2.getTextSize("H", _FONT, 8.0, 1)
    scale = 8.0 * letter * _TEXT_OVERSIZE / capital
    starts = [cv2.getTextSize(text[:n], _FONT, scale, _TEXT_OVERSIZE)[0][0] + n * _TEXT_OVERSIZE // 2 if n else 0
              for n in range(len(text) + 1)]
    large = np.zeros((3 * letter * _TEXT_OVERSIZE, starts[-1] + 2 * _TEXT_OVERSIZE), np.uint8)
    for character, start in zip(text, starts):
        cv2.putText(large, character, (_TEXT_OVERSIZE + start, 2 * letter * _TEXT_OVERSIZE), _FONT, scale, 255,
                    _TEXT_OVERSIZE, cv2.LINE_AA)
    small = cv2.resize(large, (max(1, round(large.shape[1] / _TEXT_OVERSIZE)), 3 * letter),
                       interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def _label_size(text: str, look: _Look) -> tuple[int, int]:
    """Width and height of a label."""
    return _letters(text, look.letter).shape[1] + int(round(1.2 * look.letter)), int(round(2.1 * look.letter))


def _label_spot(size: tuple[int, int], box: Mapping[str, int] | None, own: np.ndarray, smoke_before: np.ndarray,
                taken: Sequence[Rect], look: _Look) -> tuple[int, int] | None:
    """Top left corner of a label: at the vehicle's *box*, or at its smoke (*own*) when it has none.

    *smoke_before*: :func:`cv2.integral` of all smoke in the picture.

    Of the places there the first good one: on no other label, in the picture, on as little
    smoke as possible.  If all of them are taken it is the nearest free place, and ``None``
    only when the picture has none.
    """
    (w, h), (height, width) = size, own.shape
    if box is not None:
        x0, y0 = max(0, box["x"]), max(0, box["y"])
        x1, y1 = min(width, box["x"] + box["w"]), min(height, box["y"] + box["h"])
        spots = _spots_at_box((x0, y0, x1, y1), w, h, int(round(look.line + look.edge)))
    else:
        x, y, bw, bh = cv2.boundingRect(own)
        x0, y0, x1, y1 = x, y, x + bw, y + bh
        spots = _spots_at_smoke(own, w, h, int(round(look.line + look.edge)))

    def cost(x: int, y: int) -> float:
        """The part of a label there that lies on smoke."""
        there = smoke_before[y:y + h + 1:h, x:x + w + 1:w].astype(float)
        return (there[1, 1] - there[0, 1] - there[1, 0] + there[0, 0]) / (w * h)

    def free(x: int, y: int) -> bool:
        return (0 <= x <= width - w and 0 <= y <= height - h
                and not any(_overlaps((x, y, x + w, y + h), rect) for rect in taken))

    if w > width or h > height:
        return None
    best = min(((cost(x, y) + dislike, order, x, y) for order, (dislike, x, y) in enumerate(spots) if free(x, y)),
               default=None)
    if best is None:
        step = max(1, h // 2)
        best = min(((max(x0 - x - w, x - x1, 0) + max(y0 - y - h, y - y1, 0) + h * cost(x, y), y, x, y)
                    for y in range(0, height - h + 1, step) for x in range(0, width - w + 1, step) if free(x, y)),
                   default=None)
    return None if best is None else (best[2], best[3])


def _spots_at_box(rect: Rect, w: int, h: int, gap: int) -> list[tuple[float, int, int]]:
    """``(dislike, x, y)`` of the places for a ``w x h`` label at a vehicle's box.

    Above it, then below it, then inside.  When the picture has no room above a box, its label
    stands inside its top edge, even on smoke: below a close-up it would be at the bottom of the
    picture.  Only a box so low that the label would hide the vehicle has it below.
    """
    x0, y0, x1, y1 = rect
    inside_top = -1.0 if y0 < h and y1 - y0 >= 3 * h else 0.3       # -1: smoke costs up to 1
    out = []
    for dislike, y, left, right in ((0.0, y0 - h, x0, x1 - w), (0.15, y1, x0, x1 - w),
                                    (inside_top, y0 + gap, x0 + gap, x1 - gap - w),
                                    (0.4, y1 - gap - h, x0 + gap, x1 - gap - w)):
        out += [(dislike, left, y), (dislike + 0.05, right, y), (dislike + 0.07, (left + right) // 2, y)]
    return out


def _spots_at_smoke(own: np.ndarray, w: int, h: int, gap: int) -> list[tuple[float, int, int]]:
    """``(dislike, x, y)`` of the places for a ``w x h`` label next to the largest patch of smoke in *own*."""
    contours, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    height, width = own.shape
    points = max(contours, key=cv2.contourArea)[:, 0]
    top = int(points[:, 1].min())
    out = []
    for px, py in points[::max(1, len(points) // 200)]:
        low = 0.3 * (py - top) / height             # rather at the top of the smoke
        for dislike, x, y in ((0.0, px - w // 2, py - h - gap), (0.1, px + gap, py - h // 2),
                              (0.1, px - gap - w, py - h // 2), (0.15, px - w // 2, py + gap)):
            # Pushed back into the picture by up to half a label, no more: then it is another place.
            inside = min(max(0, int(x)), width - w), min(max(0, int(y)), height - h)
            if abs(inside[0] - x) <= w // 2 and abs(inside[1] - y) <= h:
                out.append((dislike + low, *inside))
    return out


def _draw_label(canvas: np.ndarray, text: str, at: tuple[int, int], look: _Look, ink: tuple[int, int, int],
                color: tuple[int, int, int], alpha: float = 1.0) -> Rect:
    """*text* on a plate of *color* with its top left corner *at*; returns the plate."""
    w, h = _label_size(text, look)
    x, y = at
    height, width = canvas.shape[:2]
    rect = (max(0, x), max(0, y), min(width, x + w), min(height, y + h))
    plate = canvas[rect[1]:rect[3], rect[0]:rect[2]]
    _blend(plate, np.full(plate.shape[:2], alpha, np.float32), color)
    letters = _letters(text, look.letter)
    top = look.letter - (h - look.letter) // 2
    ink_at = np.zeros((h, w), np.float32)
    left = (w - letters.shape[1]) // 2
    ink_at[:, left:left + letters.shape[1]] = letters[top:top + h]
    _blend(plate, ink_at[rect[1] - y:rect[3] - y, rect[0] - x:rect[2] - x], ink)
    return rect


def save_frame(frame: np.ndarray, path: str | os.PathLike[str], quality: int = 90) -> str:
    """Write *frame* to *path*, creating parent directories.

    Args:
        frame: BGR image.
        path: Destination (``.jpg``/``.jpeg``/``.png``).
        quality: JPEG quality (ignored for PNG).

    Returns:
        The absolute path written.

    Raises:
        OSError: The encoder refused to write the file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    params: list[int] = []
    if target.suffix.lower() in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif target.suffix.lower() == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    if not cv2.imwrite(str(target), frame, params):
        raise OSError(f"Failed to write image to {target}")
    return str(target.resolve())
