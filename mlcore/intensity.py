"""Smoke feature extraction, detection density, severity scoring and banding.

The segmenter says *where* smoke is; this module measures it.  Two different
scalars come out of those measurements and they answer different questions:

* :func:`smoke_density` -- "is this response plume-like enough to count at
  all?"  It feeds the detection floor ``MIN_SMOKE_DENSITY`` in
  :mod:`mlcore.pipeline` and nothing else.
* :func:`severity_score`, for a region of the smoke map
  :func:`map_severity_score` -- "how bad is this emission?"  It is the value
  stored as a region's ``intensity`` and the one the admin's severity bands
  (``severity_low_max`` / ``severity_moderate_max``) are applied to.

Both are transparent, hand-set formulas rather than a second learned model,
so an assessor can read the numbers off a report and see why a plume was
graded as it was.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Mapping, Sequence

import cv2
import numpy as np

logger = logging.getLogger("asg.ml")

Severity = Literal["low", "moderate", "high"]

#: Ordering used whenever severities are compared or aggregated.
SEVERITY_ORDER: tuple[str, ...] = ("low", "moderate", "high")
_SEVERITY_RANK = {name: i for i, name in enumerate(SEVERITY_ORDER)}

# --------------------------------------------------------------------------- #
# Density weights (detection floor only -- NOT severity)
#
# smoke_density() used to be the severity score as well.  Measured on real
# footage it could not do that job: inside its own mask the U-Net is saturated
# (median mean opacity 0.89), so the opacity term is almost a constant and the
# score sits at 0.38-0.57 for nearly every region -- 146 of 149 PoVSSeg regions
# were "moderate"; its rank correlation with the ground-truth smoke coverage of
# the ROI was 0.06; and false-alarm regions on clean clips scored *higher* than
# real smoke (AUC 0.30).  It is kept, unchanged, because MIN_SMOKE_DENSITY is
# one of the four detection floors; severity is scored by severity_score().
#
# These sum to 1.0.  Each cue answers a different question about the plume and
# they were ordered by how strongly a roadworthiness inspector weighs them:
#
#   AREA      How much of the exhaust region is covered.  A plume that fills
#             the ROI is the single most damning signal, so it carries the most
#             weight -- but it saturates (see AREA_SATURATION) because beyond
#             roughly a third of the ROI the emission is already "gross".
#   OPACITY   Mean confidence of the segmenter inside the plume.  Thin, wispy
#             vapour scores low; a solid opaque column scores high.  This is
#             the classic opacity criterion used by Ringelmann / SAE J1667.
#   DARKNESS  How dark the plume is relative to white.  Black soot (unburnt
#             diesel) is a far worse emission than white steam, so darkness is
#             a real severity multiplier, not just an appearance cue.
#   EDGE      Edge density inside the mask.  Dense, churning smoke is
#             turbulent and textured; a flat grey blob is more likely to be a
#             shadow or a wall, so this term also suppresses false positives.
#   COMPACT   Compactness (how blob-like versus stringy the region is).  Real
#             plumes near the pipe are coherent masses; scattered speckle from
#             a noisy mask is not.  Smallest weight -- it is a sanity term.
# --------------------------------------------------------------------------- #
W_AREA = 0.34
W_OPACITY = 0.28
W_DARKNESS = 0.18
W_EDGE = 0.12
W_COMPACT = 0.08

#: ``area_ratio`` at/above which the area term is already maxed out.
AREA_SATURATION = 0.35
#: ``edge_density`` at/above which the texture term is maxed out.
EDGE_SATURATION = 0.18
#: Opacity below this contributes nothing (the segmenter is merely unsure).
OPACITY_FLOOR = 0.30
#: Luminance considered "fully bright" when computing darkness.
LUMA_MAX = 255.0

_EMPTY_FEATURES: dict[str, float] = {
    "area_ratio": 0.0,
    "mean_opacity": 0.0,
    "edge_density": 0.0,
    "darkness": 0.0,
    "compactness": 0.0,
    "largest_blob_ratio": 0.0,
    "largest_blob_pixels": 0.0,
    "mask_pixels": 0.0,
    "roi_pixels": 0.0,
}


def _as_prob_mask(mask: np.ndarray) -> np.ndarray:
    """Coerce any mask representation to ``float32`` probabilities in ``[0, 1]``."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32, copy=False)
    if arr.size and arr.max() > 1.0 + 1e-6:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def extract_features(
    mask: np.ndarray,
    roi: np.ndarray,
    binarise_at: float = 0.5,
) -> dict[str, float]:
    """Measure the plume described by *mask* inside the image region *roi*.

    Args:
        mask: Smoke probability map, ``(H, W)`` in ``[0, 1]`` (``uint8`` 0-255
            is accepted and rescaled).  Must match *roi*'s spatial size; it is
            resized if it does not.
        roi: The BGR ``uint8`` exhaust region the mask was computed on.
        binarise_at: Probability threshold separating plume from background.

    Returns:
        ``{'area_ratio', 'mean_opacity', 'edge_density', 'darkness',
        'compactness', 'largest_blob_ratio', 'largest_blob_pixels',
        'mask_pixels', 'roi_pixels'}``.  All values are in ``[0, 1]`` except
        the three pixel counts.  Returns zeros for empty or mismatched input
        rather than raising.
    """
    if mask is None or roi is None or roi.size == 0:
        return dict(_EMPTY_FEATURES)

    prob = _as_prob_mask(mask)
    if prob.size == 0:
        return dict(_EMPTY_FEATURES)

    roi_h, roi_w = roi.shape[:2]
    if prob.shape[:2] != (roi_h, roi_w):
        prob = cv2.resize(prob, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

    roi_pixels = float(roi_h * roi_w)
    binary = (prob >= float(binarise_at)).astype(np.uint8)
    mask_pixels = float(int(binary.sum()))
    if mask_pixels < 1.0:
        empty = dict(_EMPTY_FEATURES)
        empty["roi_pixels"] = roi_pixels
        return empty

    area_ratio = mask_pixels / max(roi_pixels, 1.0)
    mean_opacity = float(prob[binary.astype(bool)].mean())

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    gray = gray.astype(np.uint8, copy=False)

    # Edge density: Canny response confined to the plume, normalised by plume area.
    edges = cv2.Canny(gray, 50, 140)
    edge_pixels = float(int(np.count_nonzero(edges & (binary * 255))))
    edge_density = edge_pixels / mask_pixels

    # Darkness: 1 - normalised mean luminance inside the plume.
    mean_luma = float(gray[binary.astype(bool)].mean())
    darkness = 1.0 - (mean_luma / LUMA_MAX)

    # Compactness and coherence of the largest connected component.
    compactness, largest_blob_px = _largest_component_stats(binary)

    return {
        "area_ratio": round(float(np.clip(area_ratio, 0.0, 1.0)), 6),
        "mean_opacity": round(float(np.clip(mean_opacity, 0.0, 1.0)), 6),
        "edge_density": round(float(np.clip(edge_density, 0.0, 1.0)), 6),
        "darkness": round(float(np.clip(darkness, 0.0, 1.0)), 6),
        "compactness": round(float(np.clip(compactness, 0.0, 1.0)), 6),
        # Share of the ROI taken up by the single biggest blob.  A real plume
        # is one coherent mass; segmentation speckle is many tiny ones, and
        # the two are indistinguishable by total area alone.
        "largest_blob_ratio": round(float(np.clip(largest_blob_px / max(roi_pixels, 1.0), 0.0, 1.0)), 6),
        # Absolute size of that blob.  ``largest_blob_ratio`` is scale-free,
        # which is exactly its weakness: 15 pixels in a 112-pixel ROI is 13% of
        # the area and sails through every ratio gate.  The pipeline pairs the
        # ratio with a floor on this number -- see MIN_SMOKE_BLOB_PIXELS.
        "largest_blob_pixels": float(largest_blob_px),
        "mask_pixels": mask_pixels,
        "roi_pixels": roi_pixels,
    }


def _largest_component_stats(binary: np.ndarray) -> tuple[float, float]:
    """Compactness and pixel area of the biggest connected component.

    Isoperimetric compactness ``4*pi*A / P^2`` is 1.0 for a perfect disc and
    tends to 0 for stringy or speckled regions.

    Returns:
        ``(compactness, largest_component_pixels)``.
    """
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 1:
        return 0.0, 0.0
    largest_px = float(stats[1:, cv2.CC_STAT_AREA].max())

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, largest_px
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, closed=True))
    if perimeter <= 1e-6 or area <= 0.0:
        return 0.0, largest_px
    compactness = float(np.clip(4.0 * np.pi * area / (perimeter * perimeter), 0.0, 1.0))
    return compactness, largest_px


def smoke_density(features: Mapping[str, float]) -> float:
    """Combine plume features into the detection density score in ``[0, 1]``.

    Used only by the ``MIN_SMOKE_DENSITY`` detection floor; severity is scored
    by :func:`severity_score`.  The score is ``W_AREA*area' +
    W_OPACITY*opacity' + W_DARKNESS*darkness + W_EDGE*edge' +
    W_COMPACT*compactness`` where the primed terms are the raw
    features passed through saturating / floored ramps (see the module-level
    weight documentation).  Saturation keeps a single extreme cue from pinning
    the score at 1.0 on its own.

    Args:
        features: The mapping returned by :func:`extract_features`.

    Returns:
        Density in ``[0, 1]``; ``0.0`` when there is no plume at all.
    """
    if not features or features.get("mask_pixels", 0.0) < 1.0:
        return 0.0

    area = float(features.get("area_ratio", 0.0))
    opacity = float(features.get("mean_opacity", 0.0))
    darkness = float(features.get("darkness", 0.0))
    edge = float(features.get("edge_density", 0.0))
    compact = float(features.get("compactness", 0.0))

    area_term = min(area / AREA_SATURATION, 1.0)
    # Rescale opacity so "barely above the decision threshold" scores ~0.
    opacity_term = np.clip((opacity - OPACITY_FLOOR) / (1.0 - OPACITY_FLOOR), 0.0, 1.0)
    edge_term = min(edge / EDGE_SATURATION, 1.0)

    score = (
        W_AREA * area_term
        + W_OPACITY * float(opacity_term)
        + W_DARKNESS * darkness
        + W_EDGE * edge_term
        + W_COMPACT * compact
    )
    return round(float(np.clip(score, 0.0, 1.0)), 6)


# --------------------------------------------------------------------------- #
# Resolution reference
#
# Pixel-count measurements (the blob floor in mlcore.pipeline, the plume size
# term below) were calibrated on 854x480 footage.  Frames *smaller* than that
# are scaled up to it, so a low-resolution clip is not penalised for having
# fewer pixels across the same scene.  Frames larger than the reference are
# NOT scaled down: the failure the blob floor exists for -- a tiny ROI
# upsampled several times into the U-Net's 256x256 input and painted with
# smoke -- depends on the ROI's own pixel count, not on the frame's, and scaling
# the floor up with frame area cut correct PoVSSeg detections (1920x1080 and
# larger) from 15 to 5 of 90 on the tuning split.
# --------------------------------------------------------------------------- #
#: Frame area (pixels) the pixel-count thresholds were calibrated at: 854x480.
REFERENCE_FRAME_AREA = 854 * 480


def reference_pixels(pixels: float, frame_shape: Sequence[int] | None) -> float:
    """Express a native pixel count at the reference resolution.

    ``pixels * max(1, REFERENCE_FRAME_AREA / (H * W))``: unchanged for frames at
    or above 854x480, scaled up for smaller ones.  An unknown or degenerate
    frame shape leaves the count unchanged.
    """
    value = float(pixels)
    try:
        area = float(int(frame_shape[0]) * int(frame_shape[1]))  # type: ignore[index]
    except (TypeError, ValueError, IndexError):
        return value
    if area <= 0.0:
        return value
    return value * max(1.0, REFERENCE_FRAME_AREA / area)


# --------------------------------------------------------------------------- #
# Severity score
#
#     severity = detection_confidence * (W_SEV_SIZE * size + W_SEV_DARKNESS * darkness)
#
#   size        Plume area, log-scaled: 0 at SEVERITY_SIZE_MIN_PIXELS (64 px,
#               the measurement floor), 1 at SEVERITY_SIZE_FULL_PIXELS (16384
#               px, a 128x128 plume), in pixels at the reference resolution.
#               Log because plume area spans three orders of magnitude.
#   darkness    1 - mean luminance inside the plume (the Ringelmann idea:
#               black soot is a worse emission than white vapour).
#   confidence  The vehicle detector's confidence.  An evidence weight: a
#               plume hanging off a box YOLO is unsure is a vehicle cannot be
#               graded "high".  This is what keeps false alarms low -- they
#               sit on small, distant, low-confidence detections.
#
# How it was chosen (tuning split only; S/lanes/MLOP, ML_OPERATING_POINT.md
# "Shipped changes"): candidates were absolute and relative plume area, plume
# extent relative to the vehicle, darkness, opacity, compactness, edge
# density, temporal persistence (track hit fraction) and the old density.
# Relative-to-vehicle extent did not track ground truth (the segmenter
# over-paints small ROIs); persistence added nothing once the blob floor was
# in; area alone did not separate false alarms; darkness alone ranked
# shadows above smoke.  The product above did all three jobs: on held-out
# PoVSSeg ROIs its rank correlation with ground-truth smoke coverage is
# 0.33 [0.14, 0.50] (old density 0.06), and it scores ROIs on real smoke
# above ROIs off it (AUC 0.80 [0.69, 0.90]; old 0.62).
# --------------------------------------------------------------------------- #
#: Weight of the plume-size term.
W_SEV_SIZE = 0.6
#: Weight of the darkness term.
W_SEV_DARKNESS = 0.4
#: Plume area (reference pixels) at which the size term starts above 0.
SEVERITY_SIZE_MIN_PIXELS = 64.0
#: Plume area (reference pixels) at which the size term saturates at 1.
SEVERITY_SIZE_FULL_PIXELS = 16384.0

#: Default band edges for :func:`severity_score`, inclusive ("at or below").
#: Tuning-split terciles of the score over real-smoke regions (0.502 / 0.653,
#: rounded).  SystemSetting carries the live values.
DEFAULT_SEVERITY_LOW_MAX = 0.50
DEFAULT_SEVERITY_MODERATE_MAX = 0.65


def severity_score(
    features: Mapping[str, float],
    detection_confidence: float,
    frame_shape: Sequence[int] | None,
) -> float:
    """How bad one smoke region is, in ``[0, 1]`` (see the block comment above).

    Args:
        features: The mapping returned by :func:`extract_features`.
        detection_confidence: The vehicle detector's confidence for the box the
            region hangs off, ``0..1``.
        frame_shape: ``.shape`` of the frame the ROI was cut from; used to put
            the plume area on the reference resolution.

    Returns:
        The score, rounded to 6 decimals; ``0.0`` when there is no plume.
    """
    if not features or float(features.get("mask_pixels", 0.0)) < 1.0:
        return 0.0
    plume = reference_pixels(float(features["mask_pixels"]), frame_shape)
    size = np.log(max(plume, 1.0) / SEVERITY_SIZE_MIN_PIXELS) / np.log(
        SEVERITY_SIZE_FULL_PIXELS / SEVERITY_SIZE_MIN_PIXELS
    )
    size = float(np.clip(size, 0.0, 1.0))
    darkness = float(np.clip(float(features.get("darkness", 0.0)), 0.0, 1.0))
    confidence = float(np.clip(float(detection_confidence or 0.0), 0.0, 1.0))
    score = confidence * (W_SEV_SIZE * size + W_SEV_DARKNESS * darkness)
    return round(float(np.clip(score, 0.0, 1.0)), 6)


# --------------------------------------------------------------------------- #
# Severity score of the smoke of one vehicle on the smoke map
#
#     raw = size + MAP_RATIO_POWER * ln(ratio) + MAP_ODDS_POWER * ln(P / (1 - P))
#
#   size        ln(share), share being the smoke's part of the picture.  Above
#               MAP_SHARE_KNEE it grows with MAP_SHARE_POWER only: such a cloud is big
#               already, and how much more it covers says more about how near the
#               camera is.
#   ratio       Its size beside the vehicle's box, counted up to MAP_RATIO_MAX boxes:
#               where it is larger still, the box is mostly that of another vehicle.
#   P           The map's mean P inside the smoke: it is less sure of thin smoke than
#               of thick smoke, but only a little, because it learned from the mistakes
#               of an earlier map.  So P counts for little.
#
# The raw score is then moved to the admin's scale (MAP_SCALE): straight lines between
# points, with the raw scores that part the grades on the default band edges, so the
# admin's bands keep their meaning.  The score grows with every bit of size and strength,
# smoke that is there never scores 0, and only thick smoke that fills the picture comes
# near 1.
#
# How it was chosen: on 1067 photo regions and 230 video regions whose smoke was graded
# faint, clear or thick by eye, all from training material.  The powers are round numbers
# from a flat optimum, only the points of MAP_SCALE are read from the grades.  Share of
# regions in the right band (mean over the grades): photos 0.53, videos 0.55;
# severity_score() above reaches 0.29 and 0.30, and a second grading of 60 of the photos,
# made without seeing the first, agrees with it on 0.72.  The two raw scores at the band
# edges also suit whole videos, whose severity is that of their strongest frame: 0.72 of 136
# graded by eye get the right band.  Cuts from single pictures alone would call too many of
# them low.  Known limit: faint smoke that covers more than a fifth of the picture often
# comes out high (9 of 20).  Darkness, edges and the vehicle's confidence do not order the
# grades and are left out.
# --------------------------------------------------------------------------- #
MAP_SHARE_KNEE = 0.2
MAP_SHARE_POWER = 0.3
MAP_RATIO_POWER = 0.3
#: Times the vehicle's box beyond which more smoke beside it counts no more.
MAP_RATIO_MAX = 4.0
MAP_ODDS_POWER = 0.5
#: Smoke without a vehicle, or without a picture size, is measured as if the vehicle's box
#: took this part of the picture.
MAP_USUAL_VEHICLE_SHARE = 0.3
#: (raw score, score).  The raw scores at DEFAULT_SEVERITY_LOW_MAX and
#: DEFAULT_SEVERITY_MODERATE_MAX part faint from clear and clear from thick smoke.
MAP_SCALE = ((-11.0, 0.02), (-6.0, 0.10), (-2.8, 0.50), (-0.9, 0.65), (0.3, 0.95), (1.2, 1.00))


def map_severity_score(
    features: Mapping[str, float],
    vehicle: Mapping[str, Any] | None,
    frame_shape: Sequence[int] | None,
) -> float:
    """How bad the smoke of one vehicle on the smoke map is, in ``[0, 1]`` (see the block comment above).

    Args:
        features: :func:`extract_features` of the smoke, all regions of the vehicle
            together, binarised at the region threshold of the run.
        vehicle: The detection that owns the smoke (``bbox`` in pixels of the same
            frame); ``None`` for smoke without a vehicle.
        frame_shape: ``.shape`` of that frame.

    Returns:
        The score, rounded to 6 decimals; ``0.0`` only when there is no smoke.
    """
    pixels = float(features.get("mask_pixels", 0.0)) if features else 0.0
    box = (vehicle or {}).get("bbox") or {}
    picture_pixels = float(frame_shape[0]) * float(frame_shape[1]) if frame_shape else 0.0
    vehicle_pixels = float(box.get("w", 0.0)) * float(box.get("h", 0.0))
    if pixels < 1.0 or max(picture_pixels, vehicle_pixels) <= 0.0:
        return 0.0
    share = pixels / (picture_pixels or vehicle_pixels / MAP_USUAL_VEHICLE_SHARE)
    ratio = pixels / (vehicle_pixels or picture_pixels * MAP_USUAL_VEHICLE_SHARE)
    strength = float(np.clip(float(features.get("mean_opacity", 0.0)), 0.01, 0.99))
    size = np.log(min(share, MAP_SHARE_KNEE)) + MAP_SHARE_POWER * np.log(max(share / MAP_SHARE_KNEE, 1.0))
    raw = (size + MAP_RATIO_POWER * np.log(min(ratio, MAP_RATIO_MAX))
           + MAP_ODDS_POWER * np.log(strength / (1.0 - strength)))
    return round(float(np.interp(raw, *zip(*MAP_SCALE))), 6)


def classify_severity(
    score: float,
    low_max: float = DEFAULT_SEVERITY_LOW_MAX,
    moderate_max: float = DEFAULT_SEVERITY_MODERATE_MAX,
) -> Severity:
    """Bucket a severity score into the product's three severity levels.

    The edges are **inclusive**, exactly as the settings screen and
    :meth:`system_config.models.SystemSetting.severity_for` define them: a
    score at or below ``low_max`` is ``"low"``, at or below ``moderate_max``
    is ``"moderate"``, above it ``"high"``.  (This used to be exclusive here
    and inclusive in the web layer, so a score exactly on an edge could be
    labelled differently per region and overall.)

    Args:
        score: Score from :func:`severity_score` or :func:`map_severity_score`.
        low_max: Inclusive upper bound of ``"low"``.
        moderate_max: Inclusive upper bound of ``"moderate"``.

    Returns:
        ``"low"``, ``"moderate"`` or ``"high"``.
    """
    value = float(np.clip(score, 0.0, 1.0))
    if value <= float(low_max):
        return "low"
    if value <= float(moderate_max):
        return "moderate"
    return "high"


def cut_score(
    score: float,
    low_max: float = DEFAULT_SEVERITY_LOW_MAX,
    moderate_max: float = DEFAULT_SEVERITY_MODERATE_MAX,
) -> float:
    """*score* with the two decimals people see, in the band *score* has.

    Cut, not rounded: 0.649 is 0.64, not a 0.65 that looks like the edge of the next
    band.  A cut number that falls out of its band goes up by one instead: 0.6531 is
    "high", 0.65 still "moderate", so it becomes 0.66.  Bands less than 0.01 wide can
    leave no such number; then *score* stays as it is.
    """
    band = classify_severity(score, low_max, moderate_max)
    value = float(np.clip(score, 0.0, 1.0))
    hundredths = int(round(value * 100.0, 6))           # rounded first: 0.29 * 100 is 28.999999999999996
    for candidate in (hundredths / 100.0, (hundredths + 1) / 100.0):
        if classify_severity(candidate, low_max, moderate_max) == band:
            return candidate
    return value


# --------------------------------------------------------------------------- #
# Media-level severity: worst-case-present, not modal or mean
#
# This is an emission-enforcement evidence system, not a general-purpose
# summary statistic: the question a media-level verdict has to answer is "did
# this vehicle emit a high-severity plume at any point?", because that single
# event is the finding an inspector needs to act on.
#
# An earlier version of this function required a severity to occur in at
# least 10% of regions before it could win, falling back to the modal
# severity otherwise.  That rule averages the finding away: a truck that is
# genuinely high-severity for one frame out of twenty-six (3.8%) read as
# "moderate", which is a false reassurance -- exactly the failure mode this
# product exists to catch.  A mean/average density score has the identical
# problem for the same reason: it lets many clean frames dilute the one frame
# that matters.
#
# So ``overall_severity`` is simply the strongest severity present in *any*
# region, full stop.  There is deliberately no other rule left in this
# module -- see :func:`aggregate`, and :func:`analysis.worker._persist` on
# the database side, which must not recompute this differently.
# ``severity_counts`` still carries the full per-region distribution for the
# UI/report to show the spread; only the single-value verdict is worst-case.
# --------------------------------------------------------------------------- #


def aggregate(regions: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Roll per-region smoke findings up into a media-level verdict.

    Args:
        regions: Iterable of mappings, each with at least ``severity`` and
            optionally ``intensity`` / ``confidence``.

    Returns:
        ``{'severity_counts', 'overall_severity', 'mean_intensity',
        'mean_confidence', 'region_count'}``.  ``overall_severity`` is the
        single strongest severity present in *any* region (worst-case-present
        -- see the module-level comment above this function for why).  With
        no regions it is ``"low"`` and the counts are all zero.
    """
    items = [r for r in (regions or []) if r]
    counts = {name: 0 for name in SEVERITY_ORDER}
    if not items:
        return {
            "severity_counts": counts,
            "overall_severity": "low",
            "mean_intensity": 0.0,
            "mean_confidence": 0.0,
            "region_count": 0,
        }

    intensities: list[float] = []
    confidences: list[float] = []
    for region in items:
        severity = str(region.get("severity") or "low")
        if severity not in counts:
            severity = "low"
        counts[severity] += 1
        if region.get("intensity") is not None:
            intensities.append(float(region["intensity"]))
        if region.get("confidence") is not None:
            confidences.append(float(region["confidence"]))

    total = len(items)
    overall = "low"
    for name in reversed(SEVERITY_ORDER):  # high -> moderate -> low
        if counts[name] > 0:
            overall = name
            break

    return {
        "severity_counts": counts,
        "overall_severity": overall,
        "mean_intensity": round(float(np.mean(intensities)), 6) if intensities else 0.0,
        "mean_confidence": round(float(np.mean(confidences)), 6) if confidences else 0.0,
        "region_count": total,
    }


def severity_rank(severity: str) -> int:
    """Numeric rank of a severity label (``low``=0 ... ``high``=2)."""
    return _SEVERITY_RANK.get(str(severity), -1)
