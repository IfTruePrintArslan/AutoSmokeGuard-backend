"""End-to-end smoke-emission analysis orchestration.

:func:`analyze_media` is the single entry point the web layer needs: hand it a
file path, an output directory and an :class:`~mlcore.config.MLConfig`, and it
returns a JSON-serialisable result dict plus annotated artifacts on disk.

Every path in the returned dict is **relative to** ``output_dir`` so the caller
can join it onto ``MEDIA_ROOT`` (or an S3 prefix) without knowing anything
about this package's layout.
"""

from __future__ import annotations

import logging
import math
import os
import time
import traceback
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import run_notes
from .annotate import draw, draw_findings, save_frame
from .config import (
    DBNET_SHA256,
    SMOKE_SOURCE_CVER,
    SMOKE_SOURCE_MAP,
    UNIDENTIFIED_VEHICLE_TYPE,
    MLConfig,
    device_string,
    empty_device_cache,
)
from .detector import (
    SECOND_EMPTY_LOOKS,
    SECOND_FOLLOW_FRAMES,
    SECOND_PAUSE_FRAMES,
    SecondVehicleDetector,
    VehicleDetector,
    _same_vehicle,
)
from .intensity import (
    REFERENCE_FRAME_AREA,
    aggregate,
    classify_severity,
    extract_features,
    severity_rank,
    severity_score,
    smoke_density,
)
from .listing import best_plate, duplicate_tracks, joined_tracks
from .pictures import chosen, findings, show_strongest, shortlist, smoke_interest, vehicle_names
# Only the crop bank here: the plate runtime and the ONNX wrappers are
# imported inside the functions that use them (_plate_gate, _run_plate_reader),
# so importing this module -- and with it ``mlcore`` -- never loads
# ``mlcore.plates.runtime``.
from .plates.crops import CropBank, crop_quality, touches_image_edge, whole_plate_area
from .plumes import BoxTrack, HandOver, PlumeRegion, Plumes, handed_over
from .preprocess import MediaError, crop as crop_region, enhance, iter_frames, load_image, media_kind, probe_video
from .segmenter import SmokeSegmenter
from .smoke_helpers import MAX_VEHICLE_THRESHOLD, HelperTrack, HelperVehicles, resolve_helper_boxes
from .smoke_unowned import AnyOwnerSmoke, FreeFrame, UnownedSmoke
from .threads import submit
from .tracking import (
    TRACK_IOU_THRESHOLD,
    PersistenceRule,
    Track,
    VehicleTracker,
    frames_per_third,
    iou,
    mean_strength,
    persistent_tracks,
)

logger = logging.getLogger("asg.ml")

ProgressCallback = Callable[[int, str], None]

__all__ = ["analyze_media", "warmup", "MLPipelineError"]


class MLPipelineError(RuntimeError):
    """Unrecoverable problem with the *input* to the pipeline.

    Raised for a missing/undecodable file or an unusable output directory.
    Per-frame failures never raise -- they are logged and skipped.
    """


# --------------------------------------------------------------------------- #
# Detection floors
#
# A segmenter always returns *some* probability mass, so these floors decide
# whether a response is reported as an emission.  All of them must be cleared.
#
#   MIN_SMOKE_AREA_RATIO   Total thresholded plume area, as a fraction of the
#       exhaust ROI.  Filters out the handful of stray pixels every model
#       produces on a hard crop.
#
#   MIN_SMOKE_BLOB_RATIO   Area of the *largest connected component*, same
#       units.  Real smoke is one coherent mass; segmentation speckle is many
#       tiny ones, and total area alone cannot tell them apart.
#
#       This gate does much less than it was once credited with.  The comment
#       here used to claim it "is the one that actually does the work".  That
#       was measured and it is false.
#
#       Against the model it was calibrated for, removing the blob gate
#       entirely cost **3 additional false positives in 126 real clean
#       vehicle ROIs** (docs/REAL_DATA_EVALUATION.md §5.2).  Against the
#       retrained segmenter it costs **0 in 229** -- 0 of 70 human-annotated
#       boxes and 0 of 159 densely-sampled real surveillance ROIs.  The gate
#       is now completely inert on real data.
#
#       The reason is that MIN_SMOKE_AREA_RATIO is co-binding almost
#       everywhere: a shadow large enough to form a coherent blob is also
#       large enough to clear the area gate.  It is kept because it costs
#       nothing and still guards the scattered-speckle case on synthetic
#       media, but nothing should be built on the assumption that it filters
#       real false positives, because it does not.
#
#       What took over from it is *not* MIN_SMOKE_BLOB_PIXELS.  An earlier
#       revision of this comment said "the work is done by
#       MIN_SMOKE_BLOB_PIXELS below, which removes 9 false positives in the
#       same 229 ROIs".  The arithmetic holds; the reading does not.  All
#       nine of those are on the 70 human-annotated COCO boxes and **zero**
#       are on the 159 in-domain surveillance ROIs.  In domain, no gate in
#       this block carries the false-positive improvement -- the retrained
#       checkpoint does, 95.9% of it by Shapley attribution over both
#       orderings (docs/REAL_DATA_EVALUATION.md R4.2).  These constants are
#       worth keeping, but not for that.
#
#   MIN_SMOKE_BLOB_PIXELS  Absolute size of that component, in pixels.
#       The two gates above are *ratios*, and ratios have no floor: the
#       evaluation found a 16x7 = 112-pixel ROI in which 15 mask pixels came
#       to 13.4% area and an 11.6% largest blob, cleared every gate, and was
#       reported as a moderate-severity emission (§2.4).  Six of the fourteen
#       measured false positives came from ROIs of 12x4 to 38x8 pixels.
#
#       64 px is an 8x8 patch.  Below that the measurement is not merely
#       noisy, it is undefined: extract_features() runs a 3x3 Canny and fits a
#       contour perimeter for compactness, and neither means anything on a
#       region a handful of pixels across.  It is also the point below which a
#       blob cannot survive the round trip through the network's 256x256
#       output grid as more than interpolation ringing.  The classical
#       fallback has refused to run below 12 px on either side since it was
#       written; this gives the U-Net path the equivalent floor it never had.
#
#       Note this is *latent* on the product path: YOLO does not detect
#       vehicles small enough to produce such ROIs at conf=0.35, so the floor
#       removes 0 of the 2 product-path false positives.  It bites the moment
#       the confidence threshold drops, the detector is upgraded, or
#       higher-resolution input arrives.  Where it can act it acts hard, and
#       that place is *out of domain*: over the 70 human-annotated COCO
#       vehicle boxes it takes the retrained model from 11 false positives to
#       2, and the previous model from 6 to 0.  In domain it does nothing at
#       all -- over 160 densely-sampled real surveillance ROIs it removes
#       **zero** false positives, and that holds for *both* checkpoints.  So:
#       the most effective gate in this block out of domain, inert in domain,
#       and kept on measurement-validity grounds rather than because it was
#       fitted to a result.
#
#   MIN_MEASURABLE_ROI_SIDE  An ROI thinner than this in either direction
#       cannot support a measurement at all, so the pipeline declines to make
#       one rather than upsampling a 256x256 probability map onto a 12x4 crop
#       and reporting whatever comes back.  Same 12 px the classical path
#       already uses, for the same reason.
#
#       Measured in-domain contribution: **exactly one** false positive of
#       28, for either checkpoint.  That is the whole of it.
#
#       Declining is not the same as dropping.  The vehicle stays on the
#       record with smoke_not_measured set (see _FrameAnalyzer.process), so it
#       remains in the denominator of any rate that claims to describe the
#       product.  A harness that drops it instead reports 3.77% on the dense
#       surveillance probe where the product's own denominator gives 3.75%;
#       both numbers appear in docs/REAL_DATA_EVALUATION.md and the
#       difference is that convention, not a disagreement about the pixels.
#
#   MIN_SMOKE_DENSITY      Combined density score, i.e. roughly "half of the
#       low severity band".  Rejects a plume that is large but utterly
#       transparent, textureless and pale.  Nearly inert on real footage --
#       it passed 22 of 33 surveillance vehicles (§5.2).
#
# MIN_SMOKE_BLOB_RATIO was deliberately left at 0.018 when the segmenter was
# retrained, rather than recalibrated.  See the Remediation section of
# docs/REAL_DATA_EVALUATION.md: no value of it separates real clean vehicles
# from real smoking ones under the new model either.  A clean surveillance
# ROI scores 0.0227 while the genuine plume in sample_bus_smoking.jpg scores
# 0.0220 -- the orderings interleave, so any threshold that clears the
# shadow also discards the plume.  Moving the number would have dressed that
# up rather than fixed it.  What did change is the shape of the clean
# distribution: on 159 real surveillance ROIs the share scoring exactly zero
# went from 33.8% to 83.0% and p90 fell from 0.0382 to 0.0017.
# --------------------------------------------------------------------------- #
MIN_SMOKE_AREA_RATIO = 0.02
MIN_SMOKE_BLOB_RATIO = 0.018
MIN_SMOKE_BLOB_PIXELS = 64
MIN_MEASURABLE_ROI_SIDE = 12
MIN_SMOKE_DENSITY = 0.15

# --------------------------------------------------------------------------- #
# Blob size floor (resolution-scaled)
#
# MIN_SMOKE_BLOB_PIXELS above is a measurement-validity floor and stays the
# absolute minimum.  On top of it the largest blob must reach
# SMOKE_BLOB_FLOOR_PIXELS at the 854x480 reference resolution; smaller frames
# get a proportionally smaller floor (by frame area), larger frames keep 1024:
#
#     floor = clamp(1024 * H*W / (854*480), 64, 1024)
#
# Why: busy-traffic false alarms come from small, distant vehicles (confirmed
# tracks median 70 px wide) whose "plume" is a few hundred pixels of road the
# segmenter paints after upsampling a tiny ROI; real alarms come from large,
# close vehicles (median 469 px).  Evaluation (S/lanes/MLOP,
# ML_OPERATING_POINT.md "Shipped changes"; tuning split 50 smoky / 33 clean
# clips, held-out split 18 smoky / 20 clean clips from separate sources):
#
#     held-out              64 (was)     this floor
#     smoky clips alarmed   5/18         5/18
#     clean clips alarmed   9/20         4/20   (delta -25 pts, CI [-45, -5])
#     busy traffic          7/8          3/8
#     PoVSSeg flag on smoke 10/60        9/60
#
# Why the floor is not scaled *up* for large frames: the failure depends on the
# ROI's own pixel count, not the frame's; scaling up with frame area cut
# correct PoVSSeg detections (1920x1080+) from 15 to 5 of 90 on the tuning
# split.  Why it is scaled *down* for small ones: a fixed 1024 dropped the
# 270x480 portrait stack-smoke fixture whose plume blobs are ~1100 px.
#
# Known cost: distant smoking vehicles are no longer judged at all, and the
# 640x480 sedan fixture is no longer alarmed (its alarm rested on one 129 px
# response at a hit fraction of exactly 5/16).  Harnesses that import the
# floors must call smoke_blob_floor() -- MIN_SMOKE_BLOB_PIXELS alone no longer
# describes the product.
# --------------------------------------------------------------------------- #
#: Largest-blob floor at the 854x480 reference resolution, in pixels.
SMOKE_BLOB_FLOOR_PIXELS = 1024


def smoke_blob_floor(frame_shape: Sequence[int] | None) -> float:
    """Minimum largest-blob size (pixels) for a frame of ``frame_shape``.

    ``clamp(SMOKE_BLOB_FLOOR_PIXELS * H*W / REFERENCE_FRAME_AREA,
    MIN_SMOKE_BLOB_PIXELS, SMOKE_BLOB_FLOOR_PIXELS)``; an unknown shape gets
    the full floor.
    """
    try:
        area = float(int(frame_shape[0]) * int(frame_shape[1]))  # type: ignore[index]
    except (TypeError, ValueError, IndexError):
        return float(SMOKE_BLOB_FLOOR_PIXELS)
    scaled = float(SMOKE_BLOB_FLOOR_PIXELS) * area / float(REFERENCE_FRAME_AREA)
    return float(min(float(SMOKE_BLOB_FLOOR_PIXELS), max(float(MIN_SMOKE_BLOB_PIXELS), scaled)))

# --------------------------------------------------------------------------- #
# Persistence confirmation
#
# Everything above decides whether ONE exhaust ROI in ONE frame looks like
# smoke.  This block decides whether a clip's collection of such responses is
# an *emission*.  The two questions are separate and were, until this block
# existed, conflated: the media verdict was `any(smoke_regions)`, so a single
# ROI anywhere in the clip condemned it.
#
# Why that had to change, in numbers
# ----------------------------------
# A clean-traffic clip in the evaluation corpus yields 359 vehicle ROIs.  The
# shipped checkpoint's per-ROI false-alarm rate on clean vehicles is 12.8% at
# matched scale and 35.3% on distant traffic.  Under `any(...)`, *every one*
# of the 12 clean-traffic clips was reported smoking, one of them at HIGH
# severity on clear daylight highway footage.  Even a hypothetical 1% per-ROI
# error gives 1 - 0.99**359 = 97% clip-level false alarms.  No achievable
# per-ROI accuracy rescues a 1-of-N rule at that N.
#
# The rule
# --------
# Detections are associated into per-vehicle tracks (mlcore.tracking), and a
# track counts as emitting only when all three of the following hold.  The
# media is reported as smoking when at least one track does.
#
# A run on the smoke map has values of its own and one condition more, the mean
# strength over the vehicle's strongest frames (MLConfig.smoke_map_min_*): its hits
# are regions of any strength, not checked one by one.  For the same reason only the
# vehicles that pass keep their smoke there; with the other sources a clip with one
# such vehicle also keeps the single responses of the others.  When no vehicle passes,
# smoke that no box owns can still be reported (mlcore.smoke_unowned).
#
#   MIN_SMOKE_TRACK_HITS      Firing observations on one vehicle.  Rejects
#       the vehicle that fired once or twice while crossing a shadow.  At the
#       default frame_sample_rate=5 on 15 fps footage, 4 hits is ~1.3 s.
#
#   MIN_SMOKE_TRACK_RUN       Of those, how many must be consecutive.  A
#       plume is continuous; a reflection that fires on alternate frames is
#       flicker.  Costs nothing at clip level and takes the per-vehicle false
#       positive rate from 10.6% to 9.0%.
#
#   MIN_SMOKE_TRACK_FRACTION  Share of the vehicle's own observations that
#       fired.  The only scale-free term, so it does not quietly weaken when
#       an admin changes frame_sample_rate.  It is also what separates tyre
#       smoke from exhaust: the burnout clip fires on 7 of the 35 frames its
#       car is visible for (20%), below the bar, while a smoking exhaust
#       fires on most of them.  Dropping this term alone puts that clip back
#       into the false positives (negative_hard 0/3 -> 1/3).
#
# Measured, shipped checkpoint unchanged, 65-clip real corpus
# (clip-level; positives / negatives by bucket):
#
#     rule                     rear    stack   moto | neg    negCU   negH   per-vehicle FP
#     1-of-N (was)             14/15   6/6     0/1  | 12/12  14/28   2/3    51.9%
#     hits>=2                  12/15   6/6     0/1  | 12/12  11/28   1/3    27.9%
#     hits>=3 run>=2 frac>=.3  11/15   4/6     0/1  | 11/12   8/28   0/3    13.6%
#     hits>=4 run>=3 frac>=.3  11/15   4/6     0/1  | 11/12   6/28   0/3     9.0%   <- shipped
#     hits>=6 run>=4 frac>=.5   7/15   2/6     0/1  | 10/12   4/28   0/3     4.6%
#
# So: clip-level recall 20/22 -> 15/22, clip-level false positives 28/43 ->
# 17/43, and the per-vehicle false-positive rate -- the number that governs
# what an operator is actually shown -- falls by 5.8x, from 51.9% to 9.0%.
# The operating point is flat: moving any one of the three parameters by one
# step leaves the clip-level numbers unchanged (see the sweep above), which is
# the evidence that it is not fitted to a knife edge.
#
# What this does NOT fix, stated plainly
# --------------------------------------
# Distant multi-vehicle traffic: 11 of 12 such clips are still reported
# smoking.  That is not a tuning failure, it is arithmetic.  Those clips carry
# a median of 54 tracked vehicles each, so even at a 5.6% per-vehicle false
# positive rate an "is any vehicle smoking?" question comes back yes with
# probability 1 - 0.944**54 = 96%.  No rule of the form "exists a vehicle
# with property X" can be clean on a 54-vehicle scene until the per-vehicle
# error is driven below ~0.1%, and that is a model problem, not an
# aggregation one.  The honest fix for busy scenes is to stop asking a
# clip-level question and report per vehicle; see the note in
# API_CONTRACT.md.
#
# A rejected alternative, recorded so it is not re-proposed
# --------------------------------------------------------
# Requiring the candidate vehicle to be an *outlier among its neighbours* in
# the same frame (mean density >= 2x the median of the other tracks) drops
# clean-traffic false positives from 12/12 to 0/12 and looks like the answer.
# It is not.  Ablated against the naive rule "reject any clip with 4 or more
# tracked vehicles", the two score identically -- 14/22 recall, 4/43 false
# positives, to the clip.  The contrast term contributes nothing; every
# negative clip in the corpus has >= 9 vehicles and 18 of 22 positives have
# <= 3, so the "outlier test" is a vehicle counter wearing a disguise.
# Shipping it would have meant systematically under-reporting exactly the busy
# roadside scenes this product exists for.
#
# Single-frame media
# ------------------
# A still image has one frame, therefore no persistence evidence, therefore
# nothing for this block to test.  The verdict for an image falls back to the
# per-ROI decision unchanged -- as strong as the detector and no stronger.
# See the `single_frame` branch in analyze_media.
# --------------------------------------------------------------------------- #
#: Firing observations required on one tracked vehicle.
MIN_SMOKE_TRACK_HITS = 4
#: How many of those must be on consecutively observed frames.
MIN_SMOKE_TRACK_RUN = 3
#: Share of that vehicle's observations that must have fired.
MIN_SMOKE_TRACK_FRACTION = 0.30

#: The ``frame_sample_rate`` at which the smoke map's counts of frames (window, strongest frames, puff) were measured.
SMOKE_MAP_SAMPLE_RATE = 5
#: Pictures kept for the finding of smoke whose owner changes: few, because it is collected in every video.
ANY_OWNER_PICTURES = 4
#: Why a part of the smoke map's work that is extra does not run on the processor alone (``smoke_extras_on_cpu``).
SMOKE_EXTRAS_LEFT_OUT = "left out on a machine without a GPU (smoke_extras_on_cpu)"

#: Annotated frames written to ``frames/``.
MAX_ANNOTATED_FRAMES = 12
#: Threads that draw and write them.  Each has one drawn frame in memory at a time, and needs several times as much
#: while it draws: with twelve pictures the peak of a run is 1,312 MB in 4K and 632 MB in 1080p, instead of 936 and
#: 587 MB with one after the other.
ANNOTATING_THREADS = 3
# Artifacts are written *during* the scan (so no video frame is retained after
# it has been processed), which means the caps must be simple running budgets
# rather than a global ranking.  Smoking vehicles get their own, larger budget
# so a long clean stretch cannot starve the interesting detections.
#: Mask PNGs written to ``masks/``.
MAX_MASK_ARTIFACTS = 150
#: Crop JPEGs written to ``crops/`` for *smoking* vehicles.
MAX_SMOKE_CROP_ARTIFACTS = 150
#: Crop JPEGs written to ``crops/`` for clean vehicles.
MAX_CLEAN_CROP_ARTIFACTS = 80

# --------------------------------------------------------------------------- #
# Number-plate reading
#
# Before the scan, the setting and the plate runtime are checked once; if
# either says no, no crop is ever kept.  During the scan every detection with
# a smoke response offers a crop of its vehicle, cut from the *raw* frame, to
# a per-track CropBank (at most MLConfig.plate_crops_per_track crops per
# vehicle, each at most crops.MAX_CROP_SIDE px on its long side).  After the
# persistence decision, every tracked vehicle that ends up with a smoke region in the
# result -- without the smoke map including one that failed the rule itself but kept
# its regions because another vehicle passed it -- has its plate read from those crops.
# Every other vehicle is "skipped".  Plate reading never changes or fails the
# smoke analysis: any problem becomes plate_run {"status": "unavailable" |
# "failed", "reason": ...} with every plate "skipped".
#
# It runs inside analyze_media, so the worker's _INFERENCE_LOCK (held for the
# whole call) serialises it with every other forward pass, as it does the
# detector and segmenter.  Progress: one PLATE_STAGE tick per vehicle read,
# between 75 "aggregating" and 90 "writing artifacts" (76-88); each tick is a
# cancellation point like any other.  Plate text is never logged.
# --------------------------------------------------------------------------- #
#: Progress stage reported while plates are read.
PLATE_STAGE = "reading plates"
#: Saved plate images are upscaled to at least this height, for legibility.
PLATE_IMAGE_MIN_HEIGHT = 96
#: ``plate_run["reason"]`` when the setting is off.
PLATE_REASON_OFF = "plate reading is switched off"
#: The ``plate`` mapping of every vehicle that is not read.
_SKIPPED_PLATE: dict[str, Any] = {
    "status": "skipped", "text": "", "year": None, "confidence": None,
    "frames_read": 0, "box": None, "image_path": None,
}


def _emit(progress_cb: ProgressCallback | None, percent: int, stage: str) -> None:
    """Invoke *progress_cb* defensively -- a broken callback must not abort a run.

    Only ``Exception`` is swallowed.  A ``BaseException`` raised by the
    callback propagates on purpose: that is how a host stops a run early (the
    web worker's cancellation signal, ``KeyboardInterrupt``), the same split
    ``asyncio.CancelledError`` relies on.
    """
    if progress_cb is None:
        return
    try:
        progress_cb(int(percent), str(stage))
    except Exception as exc:  # noqa: BLE001
        logger.warning("progress_cb(%s, %r) raised %s; continuing.", percent, stage, exc)


def _relative(path: Path, root: Path) -> str:
    """POSIX-style path of *path* relative to *root* (falls back to the name)."""
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:  # pragma: no cover - different drives on Windows
        return path.name


def _frame_interest(vehicles: Sequence[Mapping[str, Any]]) -> tuple[int, int, int, float]:
    """Sort key for "how worth saving is this frame".

    Ordered by worst severity present, then number of smoking vehicles, then
    number of vehicles, then total confidence.
    """
    worst = -1
    smoking = 0
    confidence = 0.0
    for vehicle in vehicles:
        confidence += float(vehicle.get("confidence") or 0.0)
        smoke = vehicle.get("smoke")
        if isinstance(smoke, Mapping):
            smoking += 1
            worst = max(worst, severity_rank(str(smoke.get("severity", "low"))))
    return (worst, smoking, len(vehicles), round(confidence, 4))


def _links_to_one(detection: Mapping[str, Any], vehicles: Iterable[Mapping[str, Any]]) -> bool:
    """Whether the tracker could take *detection* for one of *vehicles* on the sampled frame before or after it."""
    return any(iou(detection["bbox"], vehicle["bbox"]) >= TRACK_IOU_THRESHOLD for vehicle in vehicles)


class _FrameAnalyzer:
    """Holds the per-run models and turns one frame into vehicle records.

    Smoke evidence comes from the shipped exhaust-ROI SmokeUNet path below,
    unless the analyzer has been switched to a region source (see
    :func:`_smoke_gate`): :class:`mlcore.smoke_map_source.MapSource` by
    :func:`_use_smoke_map`, or :class:`mlcore.smoke_cver.CVerSource` by
    :func:`_use_dbnet` (videos only).
    """

    def __init__(self, config: MLConfig) -> None:
        self.config = config
        self.detector = VehicleDetector(config)
        #: The second vehicle detector (videos on the smoke map); ``None``: the first one alone.
        self.second: SecondVehicleDetector | None = None
        #: Why the second detector was given up during this run; ``""``: it was not.
        self.second_failure = ""
        #: The last sampled frame on which it added a vehicle; ``None``: none yet.
        self._second_own: int | None = None
        #: The last sampled frame it looked at, what it saw there (its ``look``), and the boxes among that which
        #: it added close beside another vehicle (:meth:`_second_vehicles`); ``None``: none yet.
        self._second_look: tuple[int, Any, list[dict[str, int]]] | None = None
        #: How many of its looks in a row added no vehicle.
        self._second_empty = 0
        self.segmenter = SmokeSegmenter(config)
        #: The region source (smoke map or DB-Net); ``None`` keeps the shipped path.
        self.cver: Any = None
        #: Exception class name if DB-Net failed during this run (the smoke map: _SmokeMapFailed).
        self.cver_failure: str | None = None
        #: Sampled frames seen so far (sets the region source's stride phase).
        self._sampled = 0
        #: Whether this run uses helper boxes (mlcore.smoke_helpers); set with the source.
        self.helper_boxes = False
        #: The last frame's helper boxes with their smoke; empty when they are not used.
        self.helper_vehicles: list[dict[str, Any]] = []
        #: Exception class name if the helper step failed; it is off from then on.
        self.helper_failure: str | None = None
        #: Smoke of the last frame that belongs to no box, as a vehicle record: photos on the
        #: smoke map only, and only when no box has smoke.
        self.unidentified: dict[str, Any] | None = None
        #: The last frame's smoke for mlcore.smoke_unowned: videos on the smoke map only; with
        #: ``smoke_map_unowned_every_frame`` off only on a frame without a vehicle in view.
        self.free_regions: FreeFrame | None = None
        #: All regions of the last frame whoever owns them, for the same module: videos behind the motion reader only.
        self.all_regions: FreeFrame | None = None
        #: Whether collecting those failed; they are not asked for again in this video.
        self.all_regions_failed = False
        #: All regions of the last frame for mlcore.plumes: videos on the smoke map only.  ``None``: no region,
        #: or the map did not run on it.
        self.plume_regions: list[PlumeRegion] | None = None

    def process(self, frame_bgr: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Detect vehicles in *frame_bgr* and segment smoke under each one.

        Returns:
            ``(vehicles, working_frame)``.  ``working_frame`` is the enhanced
            frame actually used for inference (annotation draws on it so the
            artifact matches what the model saw).

        Raises:
            _SmokeMapFailed: The smoke map failed twice on this frame, by itself or with its motion reader.
        """
        # Counted before anything can fail, so a frame lost to an error does not
        # shift which later frames the region source runs on (stride 2).
        seq = getattr(self, "_sampled", 0)
        self._sampled = seq + 1
        working = enhance(frame_bgr) if self.config.enhance else frame_bgr
        cver = getattr(self, "cver", None)
        use_helpers = (cver is not None and getattr(self, "helper_boxes", False)
                       and getattr(self, "helper_failure", None) is None)
        self._forget_frame()
        # Boxes below the vehicle threshold: for the helper step, or only to know that a vehicle is in view.
        weaker: list[dict[str, Any]] = []
        lowest = self.config.smoke_helper_min_conf if use_helpers else getattr(cver, "in_view_conf", None)
        if lowest is not None:
            try:
                detections, weaker = self.detector.detect_with_helpers(working, lowest)
            except Exception as exc:  # noqa: BLE001 - the plain detector takes over
                self.stop_helpers(exc)
                use_helpers, lowest = False, None
        if lowest is None:
            detections = self.detector.detect(working)
        if cver is not None:
            # Region source: the smoke map (mlcore.smoke_map_source) or, for videos,
            # DB-Net regions confirmed by SmokeUNet (mlcore.smoke_cver).
            smoke = self._source_smoke(cver, frame_bgr, working, detections, weaker, seq)
            if smoke is not None:
                records: list[dict[str, Any]] = []
                for i, detection in enumerate(detections):
                    record = dict(detection)
                    record["smoke"] = smoke.get(i)
                    records.append(record)
                return records, working

        # Crop every exhaust ROI first, then segment them in one batched
        # forward pass -- see SmokeSegmenter.segment_many.
        roi_boxes = [self.detector.exhaust_roi(d["bbox"], working.shape) for d in detections]
        rois = [crop_region(working, box) for box in roi_boxes]
        segmented = self.segmenter.segment_many(rois)

        blob_floor = smoke_blob_floor(working.shape)
        vehicles: list[dict[str, Any]] = []
        for detection, roi_box, roi, (mask, seg_confidence) in zip(detections, roi_boxes, rois, segmented):
            record: dict[str, Any] = dict(detection)
            record["smoke"] = None
            try:
                if roi.size == 0:
                    vehicles.append(record)
                    continue

                # Too thin to measure: decline rather than upsample a 256x256
                # probability map onto a 12x4 crop and believe the result.
                if min(roi.shape[:2]) < MIN_MEASURABLE_ROI_SIDE:
                    record["smoke_not_measured"] = "roi_below_minimum_size"
                    vehicles.append(record)
                    continue

                features = extract_features(mask, roi, binarise_at=self.config.mask_threshold)
                density = smoke_density(features)

                if (
                    features["area_ratio"] >= MIN_SMOKE_AREA_RATIO
                    and features["largest_blob_ratio"] >= MIN_SMOKE_BLOB_RATIO
                    and features["largest_blob_pixels"] >= blob_floor
                    and density >= MIN_SMOKE_DENSITY
                ):
                    # Severity is scored separately from the detection
                    # density: see intensity.severity_score for why.
                    intensity = severity_score(features, detection.get("confidence", 0.0), working.shape)
                    severity = classify_severity(
                        intensity, self.config.severity_low_max, self.config.severity_moderate_max
                    )
                    record["smoke"] = {
                        "mask": mask,
                        "roi": roi_box,
                        "intensity": intensity,
                        "severity": severity,
                        "density": density,
                        "confidence": round(float(seg_confidence), 6),
                        "area_ratio": features["area_ratio"],
                        "opacity": features["mean_opacity"],
                        "features": features,
                    }
            except Exception as exc:  # noqa: BLE001 - one bad ROI must not kill the frame
                logger.warning("Smoke analysis failed for one vehicle: %s", exc)
            vehicles.append(record)

        return vehicles, working

    def _forget_frame(self) -> None:
        """What a frame leaves besides its vehicles."""
        self.helper_vehicles = []
        self.unidentified = None
        self.free_regions = None
        self.all_regions = None
        self.plume_regions = None

    def _source_smoke(self, cver: Any, raw: np.ndarray, working: np.ndarray, detections: list[dict[str, Any]],
                      weaker: list[dict[str, Any]], seq: int) -> dict[int, dict[str, Any]] | None:
        """``{detection index: smoke record}`` of the region source; ``None``: it failed, the shipped path goes on.

        It can fail e.g. when the GPU runs out of memory or its driver is reset.  The smoke map gets a second
        try on the frame.  After that the whole file is done again without it, because its vehicles, rule and
        severity do not go together with those of another source; or with the map alone, if one of the two
        errors was the motion reader's.  DB-Net shares all three with the shipped path, which takes over from
        this frame on.
        """
        on_map, reader_failure = getattr(cver, "ends_the_pass", False), ""
        for last in (False, True) if on_map else (True,):
            try:
                return self._ask_source(cver, raw, working, detections, weaker, seq)
            except Exception as exc:  # noqa: BLE001 - see above
                failure = exc.error if isinstance(exc, _SmokeMapFailed) else type(exc).__name__
                by_reader = isinstance(exc, _MotionReaderFailed)
                reader_failure = failure if by_reader else reader_failure
                step = ("the shipped exhaust-ROI path analyses this frame and the rest of the run" if not on_map
                        else "it gets a second try" if not last
                        else "the whole file is analysed again with " + (
                            "the smoke map alone" if reader_failure else "the next smoke source"))
                logger.warning("Smoke source (%s) failed on sampled frame %d (%s); %s.",
                               "the motion reader" if by_reader else getattr(cver, "label", "DB-Net"), seq, failure,
                               step, exc_info=True)
            self._forget_frame()
            # Only here: inside the handler the error still holds on to the tensors of the failed run.
            if on_map:
                empty_device_cache(self.config.torch_device())
        if reader_failure:
            raise _MotionReaderFailed(reader_failure)
        if on_map:
            raise _SmokeMapFailed(failure)
        self.cver, self.cver_failure = None, failure
        return None

    def _ask_source(self, cver: Any, raw: np.ndarray, working: np.ndarray, detections: list[dict[str, Any]],
                    weaker: list[dict[str, Any]], seq: int) -> dict[int, dict[str, Any]]:
        """Everything the region source does on one frame; can be repeated.

        The second vehicle detector is asked first, on a frame whose map has a region and on the
        SECOND_FOLLOW_FRAMES sampled frames after one on which it added a vehicle.  Without the latter a
        vehicle that only it sees would be there on frames with smoke alone: all its rows would have smoke
        and follow one another.  Of two such frames in a row it looks at the first alone, and what it saw
        there serves on both (:meth:`_second_vehicles`).  Once SECOND_EMPTY_LOOKS looks in a row have added
        nothing it pauses: a region is no reason to ask it then on the SECOND_PAUSE_FRAMES sampled frames
        after a look, whose boxes do not serve again either.

        Its boxes join *detections*, and the helper boxes of *weaker* that double one of them leave it; at a
        vehicle threshold above the default, its boxes under it join *weaker* (both lists are changed in
        place).  On a second try it finds those it added already, so it adds nothing twice.
        """
        if getattr(self, "second", None) is not None:
            region = cver.has_regions(raw, working, seq)        # the map of the frame is made first
            follows = self._second_own is not None and seq - self._second_own <= SECOND_FOLLOW_FRAMES
            pauses = self._second_empty >= SECOND_EMPTY_LOOKS and seq - self._second_look[0] <= SECOND_PAUSE_FRAMES
            if follows or region and not pauses:
                found, below = self._second_vehicles(working, detections, weaker, seq)
                if found or below:
                    self._second_own = seq
                detections.extend(found)
                weaker[:] = [w for w in weaker if not any(_same_vehicle(w["bbox"], d["bbox"]) for d in found)]
                weaker.extend(below)
        smoke = cver.analyze(raw, working, detections, smoke_blob_floor(working.shape), index=seq)
        helpers: list[dict[str, Any]] = []
        if getattr(self, "helper_boxes", False) and getattr(self, "helper_failure", None) is None:
            helpers = weaker
            self._analyze_helpers(cver, raw, working, detections, helpers, seq)
        if not smoke and not any(map(_has_smoke, self.helper_vehicles)):
            self.unidentified = cver.unidentified(raw, working)
        in_view = getattr(cver, "in_view_conf", None)
        vehicle_in_view = bool(detections) or in_view is not None and any(b["confidence"] >= in_view for b in weaker)
        if vehicle_in_view and not getattr(cver, "free_on_every_frame", False):
            self.free_regions = None
        else:
            self.free_regions = cver.free_regions(raw, working, seq)
        self.plume_regions = cver.plume_regions([*detections, *helpers])
        if not getattr(self, "all_regions_failed", False):
            try:
                self.all_regions = cver.all_regions(raw, working, seq)  # last: the others decide if the map runs
            except Exception:  # noqa: BLE001 - costs the finding that asks for them, not the smoke map
                logger.warning("Smoke whose owner changes is not looked for any more in this video.", exc_info=True)
                self.all_regions_failed = True
        return smoke

    def _second_vehicles(self, working: np.ndarray, detections: list[dict[str, Any]], weaker: list[dict[str, Any]],
                         seq: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """What the second detector adds; after a failure it is not asked again in this run.

        It never looks at two sampled frames in a row: on the one after a look, what it saw there is
        compared with that frame's own vehicles.  So it looks at half as many, and the alarms of the
        practice clips were as good.  A second try on a frame does not look again either.

        A vehicle that drives has left its box by then.  Were both listed, the old box would take its
        track and the vehicle begin another one, every other frame: no track would be long enough for an
        alarm.  So a box that the tracker could link to a vehicle of this frame is left out, unless it
        overlapped another vehicle as much where the detector looked, one of the first detector or of its own:
        then these are two vehicles close together.  The same goes for its helper boxes and those of this frame,
        except that for them only the first detector's boxes count as neighbours.

        The price: a vehicle that only this detector knows is seen on every other frame.  One that moves
        by more than about a quarter of its width per sampled frame can fall into several short tracks,
        and as an empty answer serves twice too, one missed look counts as two missed frames.
        """
        looked_at, seen, beside = self._second_look or (None, None, [])
        looks = looked_at is None or seq - looked_at > 1
        try:
            if looks:
                seen = self.second.look(working)
            else:
                seen = [(score, d) for score, d in seen if d["bbox"] in beside or not _links_to_one(d, detections)]
            if seen is not None:
                found, below = self.second.compare(seen, detections, weaker)
                if looks:
                    self._second_empty = 0 if found or below else self._second_empty + 1
                    beside = [dict(d["bbox"]) for d in found
                              if _links_to_one(d, [*detections, *(o for o in found if o is not d)])]
                    beside += [dict(d["bbox"]) for d in below if _links_to_one(d, [*detections, *weaker])]
                    self._second_look = seq, seen, beside
                else:
                    below = [d for d in below if d["bbox"] in beside or not _links_to_one(d, weaker)]
                return found, below
        except Exception:  # noqa: BLE001 - it must never fail a run
            logger.debug("Second vehicle detector", exc_info=True)
        self.second = None
        self.second_failure = (f"it failed on sampled frame {seq + 1}; that frame and the rest used the first "
                               "detector alone")
        logger.warning("Second vehicle detector given up: %s.", self.second_failure)
        return [], []

    def stop_helpers(self, exc: Exception) -> None:
        """An error in the helper step: the run goes on without helper boxes and their confirmation threshold."""
        logger.warning("Helper boxes failed (%s, %d frame(s) sampled so far); off for the rest of the run.",
                       type(exc).__name__, self._sampled, exc_info=True)
        self.helper_failure = type(exc).__name__
        if self.cver is not None:
            self.cver.config = self.config      # undoes _use_dbnet

    def _analyze_helpers(self, cver: Any, raw: np.ndarray, working: np.ndarray, detections: list[dict[str, Any]],
                         helpers: list[dict[str, Any]], seq: int) -> None:
        """Fill :attr:`helper_vehicles` for this frame; a failure only switches the helpers off."""
        try:
            smoke = cver.analyze_helpers(raw, working, detections, helpers, index=seq)
        except _SmokeMapFailed:     # on a frame without a vehicle the map runs for the helpers alone
            raise
        except Exception as exc:  # noqa: BLE001 - the vehicles of this frame are already analysed
            self.stop_helpers(exc)
            return
        self.helper_vehicles = [{**d, "smoke": smoke.get(i)} for i, d in enumerate(helpers)]


def analyze_media(
    media_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config: MLConfig | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Analyse an image or a video for vehicle smoke emissions.

    Args:
        media_path: Image or video to analyse.
        output_dir: Directory for artifacts.  ``frames/``, ``masks/`` and
            ``crops/`` subdirectories are created inside it, and ``plates/``
            when a plate image is written.
        config: Pipeline configuration; defaults are used when omitted.
        progress_cb: Optional ``(percent, stage)`` callback.  It is invoked at
            least at 5 ``loading``, 15 ``detecting``, 40 ``segmenting``,
            75 ``aggregating``, 90 ``writing artifacts`` and 100 ``done``;
            in between 75 and 90, once per vehicle whose plate is read, with
            the stage ``reading plates`` (76-88).  Percentages never go
            backwards.  An ``Exception`` raised by the callback is logged and
            swallowed; a ``BaseException`` propagates and ends the run,
            which is how a host cancels one.

    Returns:
        A JSON-serialisable result dict (see the module docstring of the
        project spec).  All paths are relative to *output_dir*.  Plate
        reading adds ``vehicles[i]["track_index"]``, ``identified_vehicles``
        (one entry per tracked vehicle, duplicates merged) and ``plate_run``;
        see :func:`_read_plates` and :func:`_list_duplicates_once`.  Smoke that
        could not be assigned to a vehicle is a row of ``vehicles`` too (in a video one a
        frame), of type ``UNIDENTIFIED_VEHICLE_TYPE`` with ``confidence`` and
        ``track_index`` ``None``; ``total_vehicles`` does not count it,
        ``total_smoke`` does.

    Raises:
        MLPipelineError: The media could not be opened/decoded, or the output
            directory could not be created.
    """
    started = time.time()
    progress = _MonotonicProgress(progress_cb) if progress_cb is not None else None
    # A video that yields a single frame is analysed like a photo, and the probe can
    # get the number of frames wrong.  "probe": trust it; "no_probe": the probe said
    # one frame but more came (redo as a video); "still": a video run yielded one
    # frame (redo as a photo).  At most two redos, and one more each when the motion
    # reader and when the smoke map failed: from then on the file is analysed as if
    # there were none.
    mode, failures = _GATE_BY_PROBE, {}
    while True:
        try:
            return _analyze_media(media_path, output_dir, config, progress, started, mode, failures)
        except _SingleFrameRerun:
            mode = _GATE_STILL
        except _MultiFrameRerun:
            mode = _GATE_IGNORE_PROBE
        except _SmokeMapFailed as failed:
            failures[failed.part] = (failed.error, failed.frame_index)


_GATE_BY_PROBE, _GATE_IGNORE_PROBE, _GATE_STILL = "probe", "no_probe", "still"


class _SingleFrameRerun(Exception):
    """Internal: redo a video that yielded one processed frame the way a photo is analysed."""


class _MultiFrameRerun(Exception):
    """Internal: redo a video the probe called single-frame but which yielded more, without the probe."""


class _SmokeMapFailed(Exception):
    """Internal: the smoke map failed on a frame; redo the file with the next smoke source."""

    #: What the passes that follow have to do without.
    part = "smoke_map"

    def __init__(self, error: str) -> None:
        super().__init__(error)
        #: Exception class name of what went wrong.
        self.error = error
        #: The frame of the file it happened on.
        self.frame_index = 0


class _MotionReaderFailed(_SmokeMapFailed):
    """Internal: not the smoke map failed but what corrects it; redo the file with the map alone."""

    part = "motion_reader"


#: What failed in an earlier pass over the file and is not to be used again:
#: ``{part of _SmokeMapFailed: (error, frame of the file)}``.
_Failures = Mapping[str, tuple[str, int]]


class _MonotonicProgress:
    """Forwards progress that never goes back: a redo (see above) repeats the last report until it is past it.

    Repeats instead of silence, because a host cancels a run from inside the callback.
    """

    def __init__(self, callback: ProgressCallback) -> None:
        self.callback = callback
        self.last = (-1, "")

    def __call__(self, percent: int, stage: str) -> None:
        if percent >= self.last[0]:
            self.last = (percent, stage)
        self.callback(*self.last)


def _analyze_media(
    media_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config: MLConfig | None,
    progress_cb: ProgressCallback | None,
    started: float,
    gate_mode: str,
    failures: _Failures,
) -> dict[str, Any]:
    """One pass over the media for :func:`analyze_media`.

    *gate_mode* is one of the ``_GATE_*`` modes above; *failures* is what failed in the passes before.
    """
    cfg = (config or MLConfig()).validate()

    source = Path(media_path)
    out_root = Path(output_dir)
    try:
        (out_root / "frames").mkdir(parents=True, exist_ok=True)
        (out_root / "masks").mkdir(parents=True, exist_ok=True)
        (out_root / "crops").mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MLPipelineError(f"Cannot create output directory {out_root}: {exc}") from exc

    if not source.is_file():
        raise MLPipelineError(f"Media file not found: {source}")

    kind = media_kind(source)
    if kind == "unknown":
        # Fall back to sniffing: try image decode, then video open.
        kind = "image"
        try:
            load_image(source)
        except MediaError:
            kind = "video"

    _emit(progress_cb, 5, "loading")
    analyzer = _FrameAnalyzer(cfg)

    media_meta: dict[str, Any] = {"kind": kind, "filename": source.name, "size_bytes": source.stat().st_size}
    frames: Iterable[tuple[int, float, np.ndarray]]

    if kind == "image":
        try:
            frame = load_image(source)
        except MediaError as exc:
            raise MLPipelineError(str(exc)) from exc
        media_meta.update(width=int(frame.shape[1]), height=int(frame.shape[0]), fps=None, frame_count=1, duration=0.0)
        frames = [(0, 0.0, frame)]
        expected_frames = 1
    else:
        try:
            probe = probe_video(source)
        except MediaError as exc:
            raise MLPipelineError(str(exc)) from exc
        media_meta.update(probe)
        frames = iter_frames(
            source,
            sample_rate=cfg.frame_sample_rate,
            max_frames=cfg.max_frames,
            max_seconds=float(cfg.max_video_seconds),
        )
        sampled = int(probe["frame_count"] or 0) // max(1, cfg.frame_sample_rate)
        expected_frames = max(1, min(cfg.max_frames, sampled or cfg.max_frames))

    # Which smoke source runs: decided once, before the scan.  A video that will
    # yield a single sampled frame is treated like a photo (no multi-frame
    # evidence); one that turns out to yield a single frame is redone below.
    if kind == "image" or gate_mode == _GATE_STILL:
        planned: int | None = 1
    elif gate_mode == _GATE_IGNORE_PROBE:
        planned = None
    else:
        planned = _planned_frames(probe, cfg)
    smoke_gate = _smoke_gate(cfg, kind, planned, failures)
    if smoke_gate.status == SMOKE_STATUS_MAP:
        _use_smoke_map(analyzer, smoke_gate)
        if smoke_gate.motion is not None:
            frames = smoke_gate.motion.follow(frames)      # hands each on once it knows what comes after it
    elif smoke_gate.ready:
        _use_dbnet(analyzer, cfg, smoke_gate)
    cver_failure: tuple[str, int, int] | None = None
    # The list and the pictures have rules of their own with the smoke map (mlcore.listing,
    # mlcore.pictures, annotate.draw_findings); with the other sources they are as before.
    on_map = smoke_gate.status == SMOKE_STATUS_MAP
    rank_frame = smoke_interest if on_map else _frame_interest

    _emit(progress_cb, 15, "detecting")

    # -- main loop --------------------------------------------------------- #
    all_vehicles: list[dict[str, Any]] = []
    smoke_regions: list[dict[str, Any]] = []
    # Smoke of a photo that belongs to no box; kept apart from the vehicles until the end.
    unidentified: list[dict[str, Any]] = []
    # (interest_key, frame_index, timestamp, working_bgr, drawable_vehicles)
    #
    # The *un-annotated* frame is kept, not the annotated one.  Annotation now
    # happens after the persistence verdict is known (below), because a clip
    # whose responses turn out to be transient must not ship a preview with
    # smoke overlays burnt into it contradicting its own "no smoke" summary.
    # This costs no more memory than before -- draw() used to return a full
    # copy of the same frame -- and the retained masks are downcast to uint8.
    best_frames: list[tuple[tuple[int, int, int, float], int, float, np.ndarray, list[dict[str, Any]]]] = []
    frames_processed = 0
    detection_confidences: list[float] = []
    segmenting_announced = False
    budget = _ArtifactBudget()
    tracker = VehicleTracker()
    # Plate reading is decided once, before the scan: when it is switched off
    # or its runtime is unavailable, no crop is ever cut or kept.  Otherwise
    # the bank collects raw crops of vehicles seen with a smoke response.
    plate_gate = _plate_gate(cfg)
    plate_bank = CropBank(cfg.plate_crops_per_track) if plate_gate.ready else None
    # Low-confidence boxes of the smoke step, when this run uses them.  They are kept
    # apart from everything above until the verdict; see mlcore.smoke_helpers.
    helper_vehicles = (HelperVehicles(_ArtifactBudget(), cfg.plate_crops_per_track if plate_gate.ready else 0,
                                      MAX_VEHICLE_THRESHOLD if cfg.conf_threshold > MAX_VEHICLE_THRESHOLD else None)
                       if smoke_gate.helper_boxes else None)
    # Smoke that no box owns, kept apart in the same way.
    unowned = _unowned_smoke(cfg, smoke_gate, media_meta["fps"])
    # And the smoke whoever owns it, asked for only when nothing else raised an alarm.
    any_owner = _any_owner_smoke(cfg, smoke_gate, media_meta["fps"])
    vehicle_rule = _persistence_rule(cfg, smoke_gate)
    # Whose the smoke is that several vehicles got a part of; see mlcore.plumes.
    plumes = (Plumes(cfg.smoke_map_min_hits, smoke_gate.stride or 1)
              if on_map and cfg.smoke_map_part_threshold > 0 else None)

    def discard_pass() -> None:
        """Delete the files written so far, before the media is done again from the start."""
        if smoke_gate.motion is not None:
            frames.close()      # with the frames it has read ahead
        _remove_written_artifacts(all_vehicles + unidentified, out_root)
        if helper_vehicles is not None:
            _remove_written_artifacts(helper_vehicles.records(), out_root)

    for step, (frame_index, timestamp, raw_frame) in enumerate(frames):
        try:
            vehicles, working = analyzer.process(raw_frame)
        except _SmokeMapFailed as failed:
            failed.frame_index = int(frame_index)
            discard_pass()
            raise
        except Exception as exc:  # noqa: BLE001 - never let one frame kill the run
            logger.warning("Frame %s failed and was skipped: %s", frame_index, exc)
            continue
        finally:
            if cver_failure is None and getattr(analyzer, "cver_failure", None):
                # (exception class, source frame index, frames the source processed before it)
                cver_failure = (str(analyzer.cver_failure), int(frame_index), frames_processed)

        frames_processed += 1
        # Persistence evidence.  Fed before the per-vehicle bookkeeping below
        # so the tracker sees exactly the detections the frame produced, in
        # detector order, and never sees a frame twice.  The returned ids
        # (one per detection, same order) become each record's track_index,
        # which is what lets the plate result be stored once per vehicle.
        track_ids = tracker.update(frame_index, vehicles)

        for vehicle, track_index in zip(vehicles, track_ids, strict=True):
            record: dict[str, Any] = {
                "vehicle_type": vehicle["vehicle_type"],
                "bounding_box": vehicle["bbox"],
                "confidence": vehicle["confidence"],
                "frame_number": int(frame_index),
                "timestamp_seconds": float(timestamp),
                "track_index": int(track_index),
                "crop_path": None,
                "smoke": None,
            }
            detection_confidences.append(float(vehicle["confidence"]))
            smoke = vehicle.get("smoke")
            if isinstance(smoke, Mapping):
                record["smoke"] = _reported_smoke(smoke)
                smoke_regions.append(record["smoke"])
                if plate_bank is not None:
                    # The raw frame, not `working`: enhancement smears plate characters.
                    _offer_plate_crop(plate_bank, int(track_index), raw_frame, vehicle["bbox"])
            _write_vehicle_artifacts(record, vehicle, working, out_root, len(all_vehicles), budget)
            all_vehicles.append(record)

        shown = vehicles
        lone = getattr(analyzer, "unidentified", None)
        if lone is not None:
            record = {"vehicle_type": lone["vehicle_type"], "bounding_box": lone["bbox"], "confidence": None,
                      "frame_number": int(frame_index), "timestamp_seconds": float(timestamp),
                      "track_index": None, "crop_path": None, "smoke": _reported_smoke(lone["smoke"])}
            _write_vehicle_artifacts(record, lone, working, out_root, len(all_vehicles), budget)
            unidentified.append(record)
            shown = [*vehicles, lone]

        if not segmenting_announced:
            _emit(progress_cb, 40, "segmenting")
            segmenting_announced = True
        elif expected_frames > 1:
            # 40 -> 72 across the body of the run.
            pct = 40 + int(32 * min(1.0, frames_processed / float(expected_frames)))
            _emit(progress_cb, pct, "segmenting")

        # Shortlist the frame for annotation.  Only what draw() reads is kept,
        # so the bulky per-ROI feature dicts and float masks are still dropped
        # at the end of the iteration.  The frame is copied rather than
        # referenced: the shortlist now outlives the iteration, and a decoder
        # that reuses its read buffer would otherwise rewrite frames that have
        # already been chosen.  This is the same allocation draw() used to make
        # here every time, minus the drawing, so it is strictly cheaper than
        # what it replaces.
        interest = rank_frame(shown)
        if shown and (len(best_frames) < MAX_ANNOTATED_FRAMES or interest > best_frames[-1][0]
                      or on_map and any(map(_has_smoke, shown))):
            slim = _drawable(shown)
            for entry, track_index in zip(slim, track_ids):  # which vehicle each is, for _discard_transient_smoke
                entry["track_index"] = int(track_index)
            if on_map:
                best_frames = shortlist(best_frames, (interest, int(frame_index), float(timestamp), working, slim),
                                        MAX_ANNOTATED_FRAMES, partial(_evidence, tracker.tracks))
            else:
                best_frames.append((interest, int(frame_index), float(timestamp), working.copy(), slim))
                # Sort worst-severity-first; ties break toward the earlier frame.
                best_frames.sort(key=lambda item: (item[0], -item[1]), reverse=True)
                del best_frames[MAX_ANNOTATED_FRAMES:]

        boxes: list[BoxTrack] = [(False, int(track)) for track in track_ids]
        if helper_vehicles is not None:
            try:
                boxes += [(True, joint) for joint in _collect_helpers(
                    helper_vehicles, analyzer, vehicles, track_ids, int(frame_index), float(timestamp),
                    raw_frame, working, out_root, {entry[1] for entry in best_frames}, rank_frame)]
            except Exception as exc:  # noqa: BLE001 - the vehicles of the run are not affected
                analyzer.stop_helpers(exc)
                _remove_written_artifacts(helper_vehicles.records(), out_root)
                helper_vehicles = None

        if unowned is not None and getattr(analyzer, "free_regions", None):
            try:
                unowned.add(step, int(frame_index), float(timestamp), analyzer.free_regions, working)
            except Exception:  # noqa: BLE001 - the vehicles of the run are not affected
                logger.warning("Smoke without a vehicle is not looked for any more in this video.", exc_info=True)
                unowned = None

        if getattr(analyzer, "all_regions_failed", False):
            any_owner = None
        if any_owner is not None and not any_owner.stopped:
            try:
                seen = tracker.tracks       # by id; only those of this frame can have become sure
                if any(_alarm_for_good(seen[track], vehicle_rule) for track in track_ids):
                    any_owner.stop()
                elif getattr(analyzer, "all_regions", None):
                    any_owner.add(step, int(frame_index), float(timestamp), analyzer.all_regions, working)
            except Exception:  # noqa: BLE001 - costs this finding only
                logger.warning("Smoke whose owner changes is not looked for any more in this video.", exc_info=True)
                any_owner = None

        if plumes is not None and getattr(analyzer, "plume_regions", None):
            try:
                plumes.add(step // plumes.frames_per_map, analyzer.plume_regions, boxes)
            except Exception:  # noqa: BLE001 - see _smoke_of_others
                logger.warning("Plumes are not followed any more in this video.", exc_info=True)
                plumes = None

        # The frame (and every mask taken from it) is no longer needed.
        del raw_frame, working, vehicles, shown, lone

    # One frame is judged differently from several: DB-Net confirmation is multi-frame
    # evidence, and the smoke map has other thresholds and another size for a single look.
    # So the source must fit the number of frames the video actually yielded, whatever the
    # probe said:
    # - set up for several frames but only one came: redo as a photo;
    # - the probe said one frame but more came: redo without trusting the probe;
    # - no frame at all: nothing ran, and the result says so.
    probe_single = smoke_gate.status == SMOKE_STATUS_STILL and kind != "image"
    unfit = (not smoke_gate.one_frame and frames_processed == 1
             or smoke_gate.one_frame and frames_processed > 1 and gate_mode == _GATE_BY_PROBE)
    if smoke_gate.ready and unfit:
        discard_pass()
        raise _SingleFrameRerun if frames_processed == 1 else _MultiFrameRerun
    if probe_single and gate_mode == _GATE_BY_PROBE and frames_processed > 1:
        unprobed = _smoke_gate(cfg, kind, None, failures)
        if unprobed.ready:
            discard_pass()
            raise _MultiFrameRerun
        # DB-Net could not have run either (no weights, ...):
        # the shipped result stands; only the label changes to the real reason.
        smoke_gate = unprobed
        probe_single = False
    smoke_detector = _smoke_detector_result(analyzer, smoke_gate, cver_failure, failures, frames_processed)
    if (smoke_gate.ready or probe_single) and frames_processed == 0:
        smoke_gate = _SmokeGate(SMOKE_STATUS_FALLBACK,
                                SMOKE_REASON_NO_PICTURE if kind == "image" else SMOKE_REASON_NO_FRAMES,
                                detector="none")
        cver_failure = None

    if not segmenting_announced:
        _emit(progress_cb, 40, "segmenting")

    # -- aggregation ------------------------------------------------------- #
    _emit(progress_cb, 75, "aggregating")

    # Persistence confirmation.  See the "Persistence confirmation" block above: the
    # per-ROI responses collected in the loop are measurements, and this is
    # the step that decides whether they add up to an emission.
    #
    # A single frame carries no persistence evidence at all, so there is
    # nothing here to test and the per-ROI decision stands unchanged.  That is
    # the documented behaviour for still images, and it also covers a video
    # that yielded exactly one decodable frame.
    single_frame = frames_processed <= 1
    tracks = tracker.tracks
    persistence = _persistence_rule(cfg, smoke_gate)
    confirmed = persistent_tracks(tracks, *persistence)
    transient = bool(smoke_regions) and not single_frame and not confirmed
    # The smoke map's rule judges every vehicle by itself, the others' the clip.
    vehicle_by_vehicle = smoke_gate.status == SMOKE_STATUS_MAP and not single_frame
    helper_tracks: list[Any] = []
    same_vehicle: frozenset[int] = frozenset()
    one_id: dict[int, int] = {}
    # In a single frame one response is all there can be, as for the normal boxes.
    helper_rule = PersistenceRule(1, 1, 0.0) if single_frame else persistence
    if helper_vehicles is not None:
        try:
            helper_tracks = helper_vehicles.confirm(tracks, confirmed, helper_rule)
            if helper_tracks:
                best_frames = helper_vehicles.annotate(best_frames, helper_tracks)
        except Exception as exc:  # noqa: BLE001 - nothing of the normal vehicles has changed yet
            analyzer.stop_helpers(exc)
            helper_tracks = []
        same_vehicle = frozenset().union(*(t.vehicle_tracks for t in helper_tracks))
        # Helper boxes can show that several normal tracks are one vehicle: list it once.
        one_id = {own: t.index for t in helper_tracks for own in t.vehicle_tracks if own != t.index}
        for record in all_vehicles:
            record["track_index"] = one_id.get(record["track_index"], record["track_index"])
        _remove_unconfirmed_helpers(helper_vehicles, helper_tracks, out_root)
    discarded_regions = 0
    if transient or vehicle_by_vehicle:
        keep = same_vehicle
        if vehicle_by_vehicle:
            keep = _with_duplicates(all_vehicles, keep.union(track.track_id for track in confirmed))
        discarded_regions = _discard_transient_smoke(all_vehicles, best_frames, out_root, keep)
        smoke_regions = [r["smoke"] for r in all_vehicles if _has_smoke(r)]
    if helper_tracks:
        added = [record for track in helper_tracks for record in track.records]
        smoke_regions += [r["smoke"] for r in added if _has_smoke(r)]
        detection_confidences += [float(r["confidence"]) for r in added]
        # Stable: a frame's normal vehicles stay in detector order, ahead of its helpers.
        all_vehicles = sorted(all_vehicles + added, key=lambda r: r["frame_number"])
        if not on_map:              # there the choice waits for the list
            best_frames = [(_frame_interest(entry[4]), *entry[1:]) for entry in best_frames]
            best_frames.sort(key=lambda item: (item[0], -item[1]), reverse=True)
            del best_frames[MAX_ANNOTATED_FRAMES:]
        if plate_bank is not None:
            try:
                helper_vehicles.hand_over_plate_crops(plate_bank, helper_tracks)
            except Exception as exc:  # noqa: BLE001 - costs the reader some crops, never the smoke result
                analyzer.stop_helpers(exc)

    smoking: frozenset[int] | None = None
    if on_map:
        shape = best_frames[0][3].shape if best_frames else (0, 0)
        row_track = partial(_row_track, {joint: t.index for t in helper_tracks for joint in t.joints}, one_id)
        # The list and the plates go by the rows and the smoke of this moment, whoever gets the smoke below.
        smoking = frozenset(r["track_index"] for r in all_vehicles if _has_smoke(r))
        same = partial(joined_tracks, all_vehicles, single_frame=single_frame, frame_step=cfg.frame_sample_rate,
                       frame_width=shape[1], smoking=smoking)
        if plumes is not None and not single_frame:
            # From here on every plume is smoke of one vehicle.  The verdict stays.
            evidence = ([((False, t.track_id), t) for t in confirmed]
                        + [((False, t.index), t.track) for t in helper_tracks])
            leaving, moves = _smoke_of_others(plumes, all_vehicles, evidence, persistence, same, row_track)
            if leaving:
                smoking -= leaving
                all_vehicles = _one_owner(leaving, moves, all_vehicles, helper_tracks, best_frames, row_track,
                                          partial(smoke_gate.source.together, shape=shape), out_root)
                # Nobody is listed under a vehicle that is not in the result any more.
                same = partial(same, present=frozenset(r["track_index"] for r in all_vehicles))
                smoke_regions = [r["smoke"] for r in all_vehicles if _has_smoke(r)]
                detection_confidences = [float(r["confidence"]) for r in all_vehicles]
        for smoke in smoke_regions:
            smoke.pop("_regions", None)

    # Smoke without a vehicle joins after everything that judges and counts vehicles: it is
    # a finding, not a detected vehicle, so "0 vehicles, 1 smoke region" is a result.
    total_vehicles = len(all_vehicles)
    unowned_frames: list[tuple[Any, ...]] = []
    if not single_frame:
        _remove_written_artifacts(unidentified, out_root)
        unidentified = []
        # Next to a vehicle that smokes it is nearly always the smoke of that vehicle.
        if unowned is not None and not confirmed and not helper_tracks:
            unidentified, unowned_frames = _report_unowned(unowned, out_root)
    unowned_rows = len(unidentified)
    # Only when nothing else raised an alarm: the smoke whoever owns it on each frame.
    other_alarm = bool(confirmed or helper_tracks or unidentified)
    any_owner_rows = 0
    if any_owner is not None and not single_frame and not other_alarm:
        unidentified, unowned_frames = _report_unowned(any_owner, out_root)
        any_owner_rows = len(unidentified)
    if unidentified:
        all_vehicles = sorted(all_vehicles + unidentified, key=lambda r: r["frame_number"])
        smoke_regions = smoke_regions + [r["smoke"] for r in unidentified]

    summary = aggregate(smoke_regions)

    # -- number plates ------------------------------------------------------ #
    # After the verdict, so only vehicles that keep a smoke region are read.
    identified_vehicles, plate_run = _read_plates(all_vehicles, plate_bank, plate_gate, cfg, out_root, progress_cb,
                                                  smoking)
    del plate_bank  # release the crops before the artifact pass
    if on_map:
        tracked_as = [record.get("track_index") for record in all_vehicles]
        identified_vehicles = _list_duplicates_once(all_vehicles, identified_vehicles, single_frame, out_root, same)
        show_strongest(identified_vehicles, all_vehicles)
        listed_as = dict(zip(tracked_as, (record.get("track_index") for record in all_vehicles)))
        for entry in best_frames:
            for vehicle in entry[4]:
                track = row_track(_box_track(vehicle))
                vehicle["track_index"] = listed_as.get(track, track)
    else:
        identified_vehicles = _list_duplicates_once(all_vehicles, identified_vehicles, single_frame, out_root)

    # -- artifacts --------------------------------------------------------- #
    _emit(progress_cb, 90, "writing artifacts")

    # Re-rank now that the verdict is in: on a clip whose responses were
    # discarded every frame's severity key has collapsed, so the sort degrades
    # to "most vehicles" and the preview shows the busiest frame rather than
    # the one that happened to hold the loudest rejected response.
    if on_map:
        best_frames = chosen(unowned_frames + best_frames, MAX_ANNOTATED_FRAMES)
        names = vehicle_names(identified_vehicles, all_vehicles)
    elif transient or discarded_regions:
        best_frames.sort(key=lambda item: (_frame_interest(item[4]), -item[1]), reverse=True)

    def annotated(frame_index: int, seconds: float, frame: np.ndarray, drawable: list[dict[str, Any]]) -> np.ndarray:
        if on_map:
            return draw_findings(
                frame,
                findings(drawable, names),
                stamp=f"frame {frame_index}  |  t={seconds:.2f}s" if kind == "video" else None,
                mask_threshold=cfg.mask_threshold,
            )
        return draw(
            frame,
            drawable,
            frame_number=frame_index,
            timestamp=seconds if kind == "video" else None,
            mask_threshold=cfg.mask_threshold,
        )

    annotated_paths, preview_path = _write_annotated(best_frames, annotated, out_root)

    elapsed = time.time() - started
    helper_failure = getattr(analyzer, "helper_failure", None)
    tracked_vehicles = len(tracks) - len(one_id) + sum(not t.vehicle_tracks for t in helper_tracks)
    confirmed_vehicles = len(confirmed) + len(helper_tracks)
    result: dict[str, Any] = {
        "total_vehicles": total_vehicles,
        "total_smoke": len(smoke_regions),
        "frames_processed": frames_processed,
        "avg_confidence": round(float(np.mean(detection_confidences)), 6) if detection_confidences else 0.0,
        "overall_severity": summary["overall_severity"] if smoke_regions else "none",
        "severity_counts": summary["severity_counts"],
        "mean_intensity": summary["mean_intensity"],
        "preview_path": preview_path,
        "annotated_frames": annotated_paths,
        "vehicles": all_vehicles,
        "segmenter_mode": analyzer.segmenter.resolved_mode(),
        "device": device_string(cfg.torch_device()),
        "elapsed_seconds": round(elapsed, 3),
        "media_meta": media_meta,
        # Diagnostic only.  The web layer does not persist this key (see
        # analysis.worker._persist, which names the fields it stores), so it
        # adds nothing to the API contract; it exists so an operator reading a
        # result dict, the selftest or an evaluation harness can see *why* a
        # clip was or was not confirmed without re-running the pipeline.
        "smoke_persistence": {
            "rule": persistence.as_dict(),
            "applied": not single_frame,
            "tracked_vehicles": tracked_vehicles,
            "confirmed_vehicles": confirmed_vehicles,
            "discarded_regions": discarded_regions,
            "confirmed": ([{**track.as_dict(), **_strength(track, persistence)} for track in confirmed]
                          + [{**t.as_dict(), **_strength(t.track, helper_rule)} for t in helper_tracks]),
            # Only in a run that uses helper boxes (mlcore.smoke_helpers).
            **({"helper_boxes": helper_vehicles.report(cfg.smoke_helper_min_conf, helper_tracks, helper_failure)}
               if helper_vehicles is not None else {}),
            # Only in a run that looks for smoke without a vehicle (mlcore.smoke_unowned).
            **({"unidentified": unowned.report(unowned_rows)}
               if unowned is not None and not single_frame else {}),
            # Only in a run behind the motion reader that has this rule.
            **(_any_owner_entry(any_owner, any_owner_rows, other_alarm)
               if any_owner is not None and not single_frame else {}),
        },
        # One entry per listed vehicle, and whether/why plates were read.
        # See _read_plates for the shapes and _list_duplicates_once for the merge.
        "identified_vehicles": identified_vehicles,
        "plate_run": plate_run,
        # Which smoke detector produced the evidence, and why (see _smoke_gate).
        "smoke_source": _smoke_source_result(smoke_gate, cver_failure, getattr(analyzer, "second_failure", "")),
        # The same for the reader of the result, in plain words (mlcore.run_notes).
        "smoke_detector": smoke_detector,
        # Which vehicle detector ran, and why not the one that goes with the smoke map.
        "vehicle_detector": _vehicle_detector_result(cfg, smoke_gate),
        # Whether low-confidence helper boxes took part in it (mlcore.smoke_helpers).
        "smoke_helper_boxes": _helper_boxes_result(smoke_gate, cver_failure, helper_failure),
    }
    _emit(progress_cb, 100, "done")
    logger.info(
        "Analysed %s: %d frame(s), %d vehicle(s), %d smoke region(s), severity=%s in %.2fs (%s); "
        "persistence: %d/%d tracked vehicle(s) confirmed%s.",
        source.name, frames_processed, result["total_vehicles"], result["total_smoke"],
        result["overall_severity"], elapsed, result["segmenter_mode"],
        confirmed_vehicles, tracked_vehicles,
        f", {discarded_regions} transient region(s) discarded" if discarded_regions else
        (" (single frame: rule not applicable)" if single_frame else ""),
    )
    return result


def _reported_smoke(smoke: Mapping[str, Any]) -> dict[str, Any]:
    """What the result says about a detection's *smoke*; the mask file is filled in when it is written.

    The regions of the smoke map's (``"_regions"``) are only there until the plumes have their owners.
    """
    return {
        "mask_path": None,
        "intensity": smoke["intensity"],
        "severity": smoke["severity"],
        "confidence": smoke["confidence"],
        "area_ratio": smoke["area_ratio"],
        "opacity": smoke["opacity"],
        "mask_box": None,
        **({"_regions": smoke["regions"]} if "regions" in smoke else {}),
    }


def _as_bytes(mask: Any) -> np.ndarray:
    """A mask of P(smoke) in 0-1 as ``uint8``, as it is drawn and saved."""
    return np.clip(np.asarray(mask, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)


def _drawable(vehicles: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The subset of a frame's detections that :func:`mlcore.annotate.draw` reads.

    Annotation is deferred until the persistence verdict is known, so a frame
    on the shortlist has to be carried past the end of its iteration.  Carrying
    the analyzer's own records would pin the full feature dicts and the
    float32 probability maps; this keeps the fields ``draw`` touches and
    downcasts the mask to ``uint8`` (which ``overlay_mask`` accepts natively),
    for a quarter of the bytes.
    """
    slim: list[dict[str, Any]] = []
    for vehicle in vehicles:
        entry: dict[str, Any] = {
            "bbox": vehicle.get("bbox"),
            "vehicle_type": vehicle.get("vehicle_type"),
            "confidence": vehicle.get("confidence"),
            "smoke": None,
        }
        smoke = vehicle.get("smoke")
        if isinstance(smoke, Mapping):
            mask = smoke.get("mask")
            entry["smoke"] = {
                "mask": _as_bytes(mask) if mask is not None else None,
                "roi": smoke.get("roi"),
                "severity": smoke.get("severity"),
                "intensity": smoke.get("intensity"),
            }
            if smoke.get("mask_threshold"):   # a smoke map region has its own cut-off
                entry["smoke"]["mask_threshold"] = smoke["mask_threshold"]
                entry["smoke"]["pixels"] = int((smoke.get("features") or {}).get("mask_pixels") or 0)
                entry["smoke"]["mask_of"] = smoke.get("mask_of")    # for _hand_over
        slim.append(entry)
    return slim


def _evidence(tracks: Sequence[Track], track: int) -> tuple[int, float]:
    """How much has spoken for a vehicle so far in the scan: its frames with smoke, up to the number the persistence
    rule asks for, then how strong the best ones are.  *tracks* in the order of their ids."""
    seen = tracks[track]
    return min(seen.hits, MIN_SMOKE_TRACK_HITS), mean_strength(seen.strengths, MIN_SMOKE_TRACK_HITS)


def _box_track(vehicle: Mapping[str, Any]) -> BoxTrack:
    """The track of a box of the shortlist, a normal or a helper one."""
    return (True, vehicle["joint"]) if vehicle.get("helper") else (False, vehicle.get("track_index"))


def _row_track(helper_index: Mapping[int, int], one_id: Mapping[int, int], box: BoxTrack) -> int | None:
    """The ``track_index`` that the rows of a *box*'s vehicle have before the list is made; ``None``: it has no rows.

    *helper_index*: that of each reported joint track.  *one_id*: that of the normal tracks which helper boxes
    showed to be one vehicle.
    """
    helper, track = box
    track = helper_index.get(track) if helper else track
    return one_id.get(track, track)


def _smoke_of_others(plumes: Plumes, records: Sequence[dict[str, Any]], evidence: Sequence[tuple[BoxTrack, Track]],
                     rule: PersistenceRule,
                     same_vehicle: Callable[[Mapping[int, Mapping[str, Any]]], dict[int, int]],
                     row_track: Callable[[BoxTrack], int | None]) -> tuple[frozenset[int], list[HandOver]]:
    """The tracks (``track_index``) with smoke whose vehicle has that of another one, and what that one gets of it.

    By the rule of :mod:`mlcore.plumes`.  *evidence*: every track that was confirmed.  Never raises: after an
    error all vehicles stay as they are.
    """
    nobody: tuple[frozenset[int], list[HandOver]] = (frozenset(), [])
    try:
        smoking = {record["track_index"] for record in records if _has_smoke(record)}
        if len(smoking) < 2:
            return nobody
        listed_as = same_vehicle({})
        listed = {track: listed_as.get(track, track) for track in _rows_by_track(records)}
        strengths = {listed[track]: 0.0 for track in smoking}
        if len(strengths) < 2:
            return nobody
        for box, track in evidence:         # of several tracks of a vehicle the strongest counts
            vehicle = listed[row_track(box)]
            strengths[vehicle] = max(strengths[vehicle], mean_strength(track.strengths, rule.strength_frames))
        owners = plumes.smoking(strengths, lambda box: listed.get(row_track(box)))
        others = strengths.keys() - owners.keys()
        if others:
            logger.info("%d vehicle(s) with smoke of another one: listed as clean.", len(others))
        return (frozenset(track for track in smoking if listed[track] in others),
                handed_over(records, listed, owners))
    except Exception:  # noqa: BLE001 - the list must never fail the analysis
        logger.warning("Could not find out whose the smoke is; every vehicle keeps its own.", exc_info=True)
        return nobody


def _one_owner(leaving: frozenset[int], moves: Sequence[HandOver], records: Sequence[dict[str, Any]],
               helper_tracks: Sequence[HelperTrack], entries: Sequence[tuple[Any, ...]],
               row_track: Callable[[BoxTrack], int | None], together: Callable[..., dict[str, Any]],
               out_root: Path) -> list[dict[str, Any]]:
    """Give the smoke of the tracks *leaving* to its owner; returns the rows that are left.

    A helper box is only reported for a vehicle that smokes, so theirs go, with their files: a vehicle that is
    known only from them is not in the result any more.  The frames shortlisted for the pictures, *entries*, are
    kept in step with the rows.
    """
    def mask_files() -> set[str]:
        return {str(record["smoke"]["mask_path"]) for record in records
                if _has_smoke(record) and record["smoke"]["mask_path"]}

    before = mask_files()
    try:
        _hand_over(moves, entries, row_track, together)
    except Exception:  # noqa: BLE001 - what is not handed over is not reported
        logger.warning("Smoke could not be given to the vehicle it belongs to.", exc_info=True)
    for record in records:
        if record["track_index"] in leaving:
            record["smoke"] = None
    for entry in entries:
        entry[4][:] = [v for v in entry[4] if not (v.get("helper") and row_track(_box_track(v)) in leaving)]
        for vehicle in entry[4]:
            if row_track(_box_track(vehicle)) in leaving:
                vehicle["smoke"] = None
    _remove_written_artifacts([{"smoke": {"mask_path": path}} for path in before - mask_files()], out_root)
    dropped = [record for track in helper_tracks if track.index in leaving for record in track.records]
    _remove_written_artifacts(dropped, out_root)
    gone = set(map(id, dropped))
    return [record for record in records if id(record) not in gone]


def _hand_over(moves: Sequence[HandOver], entries: Sequence[tuple[Any, ...]],
               row_track: Callable[[BoxTrack], int | None], together: Callable[..., dict[str, Any]]) -> None:
    """Count and draw the regions of *moves* as smoke of the rows that get them.

    *together* works out the numbers (:meth:`mlcore.smoke_map_source.MapSource.together`).  A mask file goes along
    if it shows just the smoke of its new row; otherwise that row has none, because the masks are gone by now.
    Only the shortlisted frames can still draw them.
    """
    shown = {(entry[1], row_track(_box_track(vehicle))): (vehicle, entry[4])
             for entry in entries for vehicle in entry[4]}
    for loses, gets, moved in moves:
        lost, own = loses["smoke"], gets["smoke"]
        regions = [*(own["_regions"] if own else ()), *moved]
        smoke = _reported_smoke({**together(regions, {"bbox": gets["bounding_box"]}), "regions": regions})
        if own is None and len(moved) == len(lost["_regions"]):
            smoke.update(mask_path=lost["mask_path"], mask_box=lost["mask_box"])
        gets["smoke"] = smoke

        loser, vehicles = shown.get((loses["frame_number"], loses["track_index"]), (None, []))
        getter, _vehicles = shown.get((gets["frame_number"], gets["track_index"]), (None, []))
        if loser is None or getter is None:
            continue
        right, down, mask = loser["smoke"]["mask_of"]({region.number for region in moved})
        place = loser["smoke"]["roi"]
        vehicles.append({**getter, "smoke": {
            "mask": _as_bytes(mask), "mask_threshold": loser["smoke"]["mask_threshold"],
            "roi": {"x": place["x"] + right, "y": place["y"] + down, "w": mask.shape[1], "h": mask.shape[0]},
            "pixels": sum(region.pixels for region in moved)}})
        for vehicle in vehicles:                # a vehicle has one number on a frame
            if vehicle["smoke"] and _box_track(vehicle) == _box_track(getter):
                vehicle["smoke"].update(intensity=smoke["intensity"], severity=smoke["severity"])


def _with_duplicates(records: Sequence[Mapping[str, Any]], tracks: frozenset[int]) -> frozenset[int]:
    """*tracks*, and every other track with smoke that is one of their vehicles boxed twice (:mod:`mlcore.listing`).

    A region goes to one of the two boxes, not always to the same one, so the second track
    can fall short of the persistence rule.  Without its smoke it would be listed beside the
    first as a clean vehicle.
    """
    try:
        listed_as = duplicate_tracks(records, {}, single_frame=False)
    except Exception:  # noqa: BLE001 - the listing must never fail the analysis
        logger.warning("Could not look for duplicate vehicles.", exc_info=True)
        return tracks
    first = {listed_as.get(track, track) for track in tracks}
    return tracks.union(first, (track for track, survivor in listed_as.items() if survivor in first))


def _discard_transient_smoke(
    records: Sequence[dict[str, Any]],
    shortlist: Sequence[tuple[Any, ...]],
    out_root: Path,
    keep: frozenset[int] = frozenset(),
) -> int:
    """Strip the smoke that no tracked vehicle sustained: from the whole run, or from all but *keep*.

    The per-ROI responses were real measurements, but the persistence rule
    (see the ``MIN_SMOKE_TRACK_*`` block) has judged them transient, so the
    run does not report them.  Everything downstream is kept consistent with that
    single decision rather than each consumer re-deriving it:

    * the vehicle records lose their ``smoke`` mapping, so ``total_smoke``,
      ``severity_counts`` and ``overall_severity`` agree, and
      :func:`analysis.worker._persist` -- which recomputes the counts from
      these records but takes ``overall_severity`` from the pipeline -- cannot
      end up logging a spurious disagreement;
    * the shortlisted frames lose their overlays, so the preview a user sees
      does not show a plume the summary denies;
    * the orphaned mask PNGs are unlinked.  Their vehicle crops are kept:
      a crop is a picture of a vehicle and stays valid either way.

    Vehicles whose ``track_index`` is in *keep* (confirmed with the help of helper
    boxes, :mod:`mlcore.smoke_helpers`, or with the smoke map by themselves) are left
    alone, as are helper boxes.

    Returns:
        How many regions were discarded.
    """
    discarded = _strip_smoke(records, out_root, lambda track: track not in keep)
    for entry in shortlist:
        for vehicle in entry[4]:
            if vehicle.get("track_index") not in keep and not vehicle.get("helper"):
                vehicle["smoke"] = None
    return discarded


def _strip_smoke(records: Sequence[dict[str, Any]], out_root: Path, loses: Callable[[Any], bool]) -> int:
    """Take the smoke, and its mask file, from the rows whose ``track_index`` *loses* it; how many had any."""
    discarded = 0
    # A stride-2 carried record shares its source frame's PNG (mlcore.smoke_cver): a file is
    # deleted once, and not at all if a vehicle that keeps its smoke uses it too.
    settled = {str(r["smoke"]["mask_path"]) for r in records if _has_smoke(r) and not loses(r.get("track_index"))}
    for record in records:
        smoke = record.get("smoke")
        if not isinstance(smoke, Mapping) or not loses(record.get("track_index")):
            continue
        discarded += 1
        record["smoke"] = None
        mask_path = smoke.get("mask_path")
        if not mask_path or str(mask_path) in settled:
            continue
        settled.add(str(mask_path))
        try:
            (out_root / str(mask_path)).unlink()
        except OSError as exc:
            logger.warning("Could not remove discarded smoke mask %s: %s", mask_path, exc)
    return discarded


# --------------------------------------------------------------------------- #
# Helper boxes (mlcore.smoke_helpers; only in a run that uses them)
# --------------------------------------------------------------------------- #
def _collect_helpers(collector: HelperVehicles, analyzer: Any, vehicles: Sequence[Mapping[str, Any]],
                     track_ids: Sequence[int], frame_index: int, timestamp: float, raw_frame: np.ndarray,
                     working: np.ndarray, out_root: Path, shortlisted: set[int],
                     interest: Callable[..., Any] = _frame_interest) -> list[int]:
    """Hand one frame's vehicles and helper boxes to *collector*; writes the firing helpers' files.

    Returns the joint track of each helper box.
    """
    rows = []
    for helper in getattr(analyzer, "helper_vehicles", None) or []:
        smoke = helper.get("smoke")
        record: dict[str, Any] = {
            "vehicle_type": helper["vehicle_type"], "bounding_box": helper["bbox"],
            "confidence": helper["confidence"], "frame_number": frame_index, "timestamp_seconds": timestamp,
            "track_index": -1, "crop_path": None, "smoke": None,
        }
        if isinstance(smoke, Mapping):
            record["smoke"] = _reported_smoke(smoke)
        rows.append((helper, record))
    first = collector.row_count
    ids = collector.add(frame_index, timestamp, vehicles, track_ids, rows, working, _drawable,
                        interest, shortlisted, MAX_ANNOTATED_FRAMES)
    # The files come last: from here on the collector knows every record that has one.
    for number, ((helper, record), track) in enumerate(zip(rows, ids), start=first):
        if not _has_smoke(helper):
            continue                    # no crop: most helpers are never reported
        _write_vehicle_artifacts(record, helper, working, out_root, number, collector.budgets[track], prefix="h")
        if collector.plates is not None:
            _offer_plate_crop(collector.plates, track, raw_frame, helper["bbox"])
    return ids


def _remove_unconfirmed_helpers(collector: HelperVehicles, tracks: Sequence[Any], out_root: Path) -> None:
    """Delete the files of helper boxes that are not reported (a carried record can share its mask file)."""
    kept = {id(r) for t in tracks for r in t.records}
    shared = {r["smoke"]["mask_path"] for t in tracks for r in t.records if _has_smoke(r)}
    dropped = []
    for r in collector.records():
        if id(r) not in kept:
            smoke = r.get("smoke") or {}
            dropped.append({"crop_path": r.get("crop_path"),
                            "smoke": {} if smoke.get("mask_path") in shared else smoke})
    _remove_written_artifacts(dropped, out_root)


# --------------------------------------------------------------------------- #
# Number-plate stage (see the "Number-plate reading" block at the top)
# --------------------------------------------------------------------------- #
def _offer_plate_crop(bank: CropBank, track_index: int, raw_frame: np.ndarray, bbox: Mapping[str, Any]) -> None:
    """Offer the raw crop of one smoking detection to the plate crop bank.

    Best effort: a crop that cannot be cut only costs the plate reader one
    candidate appearance, never the frame.
    """
    try:
        patch = crop_region(raw_frame, bbox)
        if patch.size:
            # crop_region clamps the box to the frame the same way.
            origin = (max(0, int(bbox["x"])), max(0, int(bbox["y"])))
            bank.offer(track_index, patch, crop_quality(patch),
                       whole_plate_area(raw_frame.shape[:2], *origin))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not keep a plate crop for track %s: %s", track_index, type(exc).__name__)


def _rows_by_track(records: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    """``{track_index: [row indices]}`` in ascending track order (= first appearance)."""
    rows: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        track = record.get("track_index")
        if track is None:
            continue
        rows.setdefault(int(track), []).append(index)
    return dict(sorted(rows.items()))


def _has_smoke(record: Mapping[str, Any]) -> bool:
    return isinstance(record.get("smoke"), Mapping)


def _where(exc: BaseException) -> str:
    """``file:line in function`` of the innermost frame of *exc* -- no message.

    Exception messages raised while a plate is in hand could carry its text,
    so the plate stage logs where it failed and the exception type only.
    """
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "?"
    last = frames[-1]
    return f"{Path(last.filename).name}:{last.lineno} in {last.name}"


@dataclass(frozen=True)
class _PlateGate:
    """Whether the plate stage can run, decided once before the scan."""

    #: ``"ready"``, or the ``plate_run`` status it will report: ``"off"``,
    #: ``"unavailable"`` or ``"failed"``.
    status: str
    reason: str
    #: Time the check took; counted in ``plate_run["elapsed_s"]``.
    seconds: float

    @property
    def ready(self) -> bool:
        return self.status == "ready"


def _plate_gate(cfg: MLConfig) -> _PlateGate:
    """Check the plate setting and runtime once; never raises an ``Exception``."""
    if not cfg.plate_enabled:
        return _PlateGate("off", PLATE_REASON_OFF, 0.0)
    started = time.perf_counter()
    # Imported here, not at module level: importing mlcore must not load
    # mlcore.plates.runtime (``python -m mlcore.plates.runtime`` would then
    # find itself already in sys.modules and warn).
    try:
        from .plates.runtime import plate_runtime_status

        runtime = plate_runtime_status(cfg)
    except Exception as exc:  # noqa: BLE001 - no plate is in hand yet
        logger.warning("Plate runtime check failed; plates skipped, smoke results unaffected.", exc_info=True)
        return _PlateGate("failed", f"plate runtime check failed ({type(exc).__name__})",
                          time.perf_counter() - started)
    if not runtime.available:
        logger.info("Plate reading unavailable: %s", runtime.reason)
        return _PlateGate("unavailable", runtime.reason, time.perf_counter() - started)
    return _PlateGate("ready", "", time.perf_counter() - started)


# --------------------------------------------------------------------------- #
# Smoke source: the smoke map, else DB-Net-confirmed for videos, else the shipped path
#
# 1. The smoke map (mlcore.smoke_map_source), for photos and videos.
# 2. When its weights are missing, fail their sha256 pins or do not load: videos use
#    DB-Net smoke regions confirmed by the SmokeUNet (mlcore.smoke_cver; the
#    evaluation behind it is cited in MLConfig).  A single still image then uses the
#    shipped exhaust-ROI SmokeUNet path: DB-Net's evidence is multi-frame
#    confirmation and it has no validation on stills.
# 3. Without DB-Net's weights as well, every media uses the shipped path.
#
# ``result["smoke_source"]`` says which one ran and why the better ones did not --
# like ``plate_run``; ``result["smoke_detector"]`` (mlcore.run_notes) says it in one
# sentence for the reader of the result.  ``MLConfig.smoke_source`` can start the list
# at 2 or 3.
#
# When the map fails in the middle of a run, on two tries, the whole file is analysed
# again as if there were no map: every source has its own rule, vehicle detector and
# severity, so one result holds the work of one source only.  DB-Net and the shipped
# path have these in common; there the shipped path takes over from that frame on.
#
# Helper boxes (mlcore.smoke_helpers) go with the smoke map on every device and with
# DB-Net on an Apple GPU (the evaluation is cited on MLConfig.smoke_helper_boxes).
# ``result["smoke_helper_boxes"]`` says whether a run used them.
#
# The smoke map also brings its own vehicle detector (MLConfig.smoke_map_yolo_weights).
# ``result["vehicle_detector"]`` names the one that ran.
# --------------------------------------------------------------------------- #
SMOKE_STATUS_MAP = "smoke_map"
SMOKE_STATUS_DBNET = "dbnet_confirmed"
SMOKE_STATUS_STILL = "still_image"
SMOKE_STATUS_OFF = "off"
SMOKE_STATUS_FALLBACK = "fallback"
SMOKE_REASON_STILL = ("single still image: SmokeUNet exhaust-ROI path (DB-Net confirmation is multi-frame "
                      "evidence and has no validation on stills)")
SMOKE_REASON_NO_FRAMES = "no frame of the video could be processed, so no smoke detector ran"
SMOKE_REASON_NO_PICTURE = "the picture could not be processed, so no smoke detector ran"
SMOKE_REASON_SINGLE_FRAME = ("video with a single sampled frame: SmokeUNet exhaust-ROI path, as for a still image "
                             "(DB-Net confirmation is multi-frame evidence)")
SMOKE_REASON_OFF = "smoke_source is 'unet': SmokeUNet exhaust-ROI path for all media"
#: Followed by why: the end of the reason of a run that should have used the smoke map and could not.
SMOKE_REASON_NO_MAP = "smoke map not used: "
#: Why the smoke map is not corrected by what moves (mlcore.smoke_motion).  Where it is not meant to be:
MOTION_REASON_ONE_FRAME = "a single frame has no motion"
MOTION_REASON_OFF = "switched off"
MOTION_REASONS_BY_DESIGN = (MOTION_REASON_ONE_FRAME, MOTION_REASON_OFF, SMOKE_EXTRAS_LEFT_OUT)
#: Where it is, and the reader failed (or :func:`mlcore.smoke_motion.load_motion_reader` says why there is none):
MOTION_REASON_FAILED = "failed during the run ({}) at frame {}, twice"


@dataclass(frozen=True)
class _SmokeGate:
    """Which smoke source a run uses, decided once before the scan."""

    status: str
    reason: str
    stride: int = 0
    device: str = ""
    grid_fn: Callable[[np.ndarray], np.ndarray] | None = None
    #: Overrides the reported detector (``"none"``: no frame was analysed).
    detector: str | None = None
    #: The run uses helper boxes; never on the shipped path.
    helper_boxes: bool = False
    #: Set up for a single frame (``True``) or for several (``False``).
    one_frame: bool = False
    #: The smoke map's analyser for this media.  Made with the gate, so that an error in
    #: it picks the next source instead of ending the analysis.
    source: Any = None
    #: What corrects the map from the frames around each frame (mlcore.smoke_motion.VideoMotion), or why nothing does.
    motion: Any = None
    motion_reason: str = ""
    #: The smoke map's vehicle detector; ``None``: the run's own (``MLConfig.yolo_weights``).
    vehicle_detector: VehicleDetector | None = None
    #: Why the smoke map runs with the run's own detector although it has another one.
    vehicle_detector_reason: str = ""
    #: Whether this run is to have a second vehicle detector (a video on the smoke map).
    second_wanted: bool = False
    #: That detector, loaded; ``None``: not wanted, or ``second_reason`` says why it cannot run.
    second_detector: SecondVehicleDetector | None = None
    second_reason: str = ""
    #: The better sources that should have run and could not (names of mlcore.run_notes), best first.
    missing: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.grid_fn is not None

    def as_result(self) -> dict[str, Any]:
        if self.status == SMOKE_STATUS_MAP:
            result = {"status": self.status, "detector": "dinov3_smoke_map", "reason": self.reason,
                      "dbnet_stride": None, "smoke_map_stride": self.stride,
                      "motion_reader": {"used": self.motion is not None, "reason": self.motion_reason,
                                        **(self.motion.counts if self.motion is not None else {})}}
            if self.second_wanted:
                second = self.second_detector
                result["second_vehicle_detector"] = Path(second.weights).name if second is not None else None
                result["second_vehicle_detector_reason"] = self.second_reason
            return result
        detector = self.detector or ("dbnet+smokeunet" if self.ready else "smokeunet_exhaust_roi")
        return {
            "status": self.status,
            "detector": detector,
            "reason": self.reason,
            "dbnet_stride": self.stride if self.ready else None,
        }


def _smoke_gate(cfg: MLConfig, kind: str, planned_frames: int | None = None,
                failures: _Failures | None = None) -> _SmokeGate:
    """Decide the smoke source for one media; loads its network once per process.  Never raises.

    *planned_frames* is how many frames the video will yield (``None``: unknown);
    one or fewer is treated like a photo.  *failures*: what has already failed on this media.
    """
    failures = failures or {}
    if cfg.smoke_source == SMOKE_SOURCE_MAP:
        if "smoke_map" not in failures:
            gate = _smoke_map_gate(cfg, kind == "image" or (planned_frames is not None and planned_frames <= 1),
                                   failures)
            if gate.ready:
                return gate
            why = gate.reason
        else:
            why = "it failed during the run ({}) at frame {}, twice; the whole file was analysed again".format(
                *failures["smoke_map"])
        instead = _smoke_gate(replace(cfg, smoke_source=SMOKE_SOURCE_CVER), kind, planned_frames)
        return replace(instead, reason="; ".join(filter(None, (instead.reason, SMOKE_REASON_NO_MAP + why))),
                       missing=("smoke_map", *instead.missing))
    if cfg.smoke_source != SMOKE_SOURCE_CVER:
        return _SmokeGate(SMOKE_STATUS_OFF, SMOKE_REASON_OFF)
    if kind == "image":
        return _SmokeGate(SMOKE_STATUS_STILL, SMOKE_REASON_STILL)
    if planned_frames is not None and planned_frames <= 1:
        return _SmokeGate(SMOKE_STATUS_STILL, SMOKE_REASON_SINGLE_FRAME)
    try:
        from .dbnet import load_dbnet, predict_grid  # noqa: PLC0415
        from .smoke_cver import resolve_stride  # noqa: PLC0415

        # The SmokeUNet is the confirmer: the classical fallback segmenter was
        # never evaluated in that role, so without the checkpoint there is no
        # DB-Net path.
        mode = SmokeSegmenter(cfg).resolved_mode()
        if mode != "unet":
            return _SmokeGate(SMOKE_STATUS_FALLBACK, f"SmokeUNet checkpoint unavailable (segmenter: {mode}); "
                                                     "DB-Net regions need it as the confirmer", missing=("dbnet",))
        device = cfg.torch_device()
        net, reason = load_dbnet(cfg.dbnet_weights, DBNET_SHA256, device)
    except Exception as exc:  # noqa: BLE001 - the shipped path must still run
        logger.warning("DB-Net check failed; using the shipped smoke path.", exc_info=True)
        return _SmokeGate(SMOKE_STATUS_FALLBACK, f"DB-Net check failed ({type(exc).__name__})", missing=("dbnet",))
    if net is None:
        logger.info("DB-Net unavailable, shipped smoke path: %s", reason)
        return _SmokeGate(SMOKE_STATUS_FALLBACK, reason, missing=("dbnet",))

    def grid_fn(raw: np.ndarray) -> np.ndarray:
        return predict_grid(net, raw, device)

    # Without helper boxes the confirmation must not get stricter either (_use_dbnet).
    helper_boxes = (resolve_helper_boxes(cfg.smoke_helper_boxes, device) and _room_for_helpers(cfg)
                    and cfg.conf_threshold <= MAX_VEHICLE_THRESHOLD)
    return _SmokeGate(SMOKE_STATUS_DBNET, "", resolve_stride(cfg.dbnet_stride, device), device_string(device),
                      grid_fn, helper_boxes=helper_boxes)


def _room_for_helpers(cfg: MLConfig) -> bool:
    """A vehicle threshold at or below the helpers' own leaves no box to help with."""
    return cfg.smoke_helper_min_conf < cfg.conf_threshold


def _smoke_map_gate(cfg: MLConfig, one_frame: bool, failures: _Failures) -> _SmokeGate:
    """The smoke map if its weights verify and load, else a gate that is not ready and says why.

    A video of one sampled frame is a photo here (*one_frame*): there is nothing to follow or to count, so it is
    judged by a photo's thresholds, and those go with the full size of the map.
    """
    try:
        from .smoke_cver import resolve_stride  # noqa: PLC0415
        from .smoke_map import load_smoke_map, predict_map  # noqa: PLC0415
        from .smoke_map_source import MapSource  # noqa: PLC0415
        from .smoke_motion import ReaderFailed  # noqa: PLC0415

        device = cfg.torch_device()
        net, reason = load_smoke_map(cfg.smoke_map_backbone, cfg.smoke_map_head, device)
        if net is None:
            logger.info("Smoke map unavailable, next smoke source: %s", reason)
            return _SmokeGate(SMOKE_STATUS_FALLBACK, reason)

        stride = resolve_stride(cfg.smoke_map_stride, device)
        motion, motion_reason = _video_motion(cfg, net, device, stride, one_frame, failures)

        def grid_fn(raw: np.ndarray) -> np.ndarray:
            try:
                if motion is None:
                    return predict_map(net, raw, device, video=not one_frame)
                return motion.correct(lambda: predict_map(net, raw, device, video=True))
            except ReaderFailed as exc:
                raise _MotionReaderFailed(type(exc.__cause__).__name__) from exc
            except Exception as exc:  # noqa: BLE001 - whoever asked for the map, the map failed
                raise _SmokeMapFailed(type(exc).__name__) from exc

        vehicle_detector, vehicle_detector_reason = _smoke_map_vehicle_detector(cfg)
        second_wanted = not one_frame and bool(cfg.smoke_map_second_weights)
        second, second_reason = _second_vehicle_detector(cfg) if second_wanted else (None, "")
        return _SmokeGate(SMOKE_STATUS_MAP, "", stride, device_string(device), grid_fn,
                          helper_boxes=cfg.smoke_helper_boxes != "off" and _room_for_helpers(cfg),
                          one_frame=one_frame,
                          source=MapSource(cfg, grid_fn, stride, one_frame, corrected=motion is not None),
                          motion=motion, motion_reason=motion_reason,
                          vehicle_detector=vehicle_detector,
                          vehicle_detector_reason=vehicle_detector_reason,
                          second_wanted=second_wanted, second_detector=second, second_reason=second_reason)
    except Exception as exc:  # noqa: BLE001 - the next source must still run
        logger.warning("Smoke map check failed; using the next smoke source.", exc_info=True)
        return _SmokeGate(SMOKE_STATUS_FALLBACK, f"smoke map check failed ({type(exc).__name__})")


def _video_motion(cfg: MLConfig, net: Any, device: Any, stride: int, one_frame: bool,
                  failures: _Failures) -> tuple[Any, str]:
    """What corrects the smoke map *net* in one video (``mlcore.smoke_motion.VideoMotion``), or ``(None, why not)``."""
    from .smoke_motion import VideoMotion, load_motion_reader  # noqa: PLC0415

    if one_frame:
        return None, MOTION_REASON_ONE_FRAME
    if not cfg.smoke_motion or not cfg.smoke_extras_on_cpu and device.type == "cpu":
        reason = SMOKE_EXTRAS_LEFT_OUT if cfg.smoke_motion else MOTION_REASON_OFF
        logger.info("Motion reader %s.", reason)
        return None, reason
    if "motion_reader" in failures:
        return None, MOTION_REASON_FAILED.format(*failures["motion_reader"])
    reader, reason = load_motion_reader(cfg.smoke_motion_weights, net, device)
    if reader is None:
        logger.warning("Motion reader not used: %s; the smoke map works without it.", reason)
        return None, reason
    # Where every sampled frame has a map, with a vehicle or without, a GPU can start on the next one early.
    early = stride == 1 and cfg.smoke_map_lines(True)[1] > 0 and device.type != "cpu"
    return VideoMotion(reader, cfg.smoke_motion_min_map, early), ""


def _smoke_map_vehicle_detector(cfg: MLConfig) -> tuple[VehicleDetector | None, str]:
    """The vehicle detector that goes with the smoke map, or ``(None, why not)``; ``""``: none is wanted."""
    if not cfg.smoke_map_yolo_weights:
        return None, ""
    weights = Path(cfg.smoke_map_yolo_weights)
    if not weights.is_file():
        reason = f"{weights.name} not found"
    else:
        detector = VehicleDetector(replace(cfg, yolo_weights=str(weights)))
        if detector.available:
            return detector, ""
        reason = f"{weights.name} does not load"
    logger.warning("Vehicle detector of the smoke map not used: %s; %s finds the vehicles.",
                   reason, Path(cfg.yolo_weights).name)
    return None, reason


def _persistence_rule(cfg: MLConfig, gate: _SmokeGate) -> PersistenceRule:
    """What a vehicle in a video needs to count as smoking; the smoke map has its own values."""
    if gate.status == SMOKE_STATUS_MAP:
        # Where frames are sampled more often than measured, these counts of frames cover the same time.
        closer = max(1.0, SMOKE_MAP_SAMPLE_RATE / max(1, cfg.frame_sample_rate))
        strength_frames, window_rows, puff_hits, puff_run = (
            math.floor(frames * closer + 0.5) for frames in (
                cfg.smoke_map_strength_frames, cfg.smoke_map_window_rows,
                cfg.smoke_map_puff_hits, cfg.smoke_map_puff_run))
        # A frame without a map has the strength of the one before: at stride 2 as many maps are twice the frames.
        return PersistenceRule(cfg.smoke_map_min_hits, cfg.smoke_map_min_run, cfg.smoke_map_min_fraction,
                               cfg.smoke_map_lines(gate.motion is not None)[0],
                               strength_frames * (gate.stride or 1), window_rows, puff_hits, puff_run)
    return PersistenceRule(MIN_SMOKE_TRACK_HITS, MIN_SMOKE_TRACK_RUN, MIN_SMOKE_TRACK_FRACTION)


def _unowned_smoke(cfg: MLConfig, gate: _SmokeGate, fps: float | None) -> UnownedSmoke | None:
    """The collector of smoke without a vehicle for a video of *fps* frames a second; ``None``: it is not looked for."""
    line = cfg.smoke_map_lines(gate.motion is not None)[1]
    if gate.status != SMOKE_STATUS_MAP or line <= 0:
        return None
    return UnownedSmoke(_unowned_rule(cfg, gate, fps, line), MAX_ANNOTATED_FRAMES)


def _unowned_rule(cfg: MLConfig, gate: _SmokeGate, fps: float | None, line: float) -> PersistenceRule:
    """What a chain of regions needs, with the strength *line*."""
    # Its strength is taken over more frames where they lie closer, and over as many maps at every stride as a
    # vehicle's; UnownedSmoke asks no window.
    return _persistence_rule(cfg, gate)._replace(
        min_strength=line, strength_frames=(cfg.smoke_map_strength_frames * (gate.stride or 1)
                                            * frames_per_third(fps, cfg.frame_sample_rate)))


def _any_owner_smoke(cfg: MLConfig, gate: _SmokeGate, fps: float | None) -> AnyOwnerSmoke | None:
    """The collector of smoke whoever owns it; ``None``: not looked for, as on a map without the motion reader."""
    line = cfg.moved_by_sensitivity(cfg.smoke_motion_any_owner_min_strength)
    if gate.status != SMOKE_STATUS_MAP or gate.motion is None or line <= 0:
        return None
    return AnyOwnerSmoke(_unowned_rule(cfg, gate, fps, line), min(ANY_OWNER_PICTURES, MAX_ANNOTATED_FRAMES))


def _alarm_for_good(track: Track, rule: PersistenceRule) -> bool:
    """Whether the vehicle of *track* is confirmed whatever its later rows are.

    It has the counts of a puff, which later rows cannot take away as they can a share, and as many
    strengths as the mean is taken over, which further ones can only raise.
    """
    # The puff counts settle the counts of track_is_persistent; its windows need not be gone through.
    return (track.hits >= rule.puff_hits > 0 and track.longest_run >= rule.puff_run
            and len(track.strengths) >= rule.strength_frames
            and mean_strength(track.strengths, rule.strength_frames) >= rule.min_strength)


def _any_owner_entry(any_owner: AnyOwnerSmoke, rows: int, other_alarm: bool) -> dict[str, Any]:
    """``smoke_persistence``'s ``any_owner``; ``{}`` if it cannot be made.

    Next to another alarm the rule is not asked and no strength is stated (the collector may have stopped).
    """
    try:
        entry = any_owner.report(rows)
        return {"any_owner": {**entry, "strength": None} if other_alarm else entry}
    except Exception:  # noqa: BLE001 - costs this entry only
        logger.warning("Smoke whose owner changes could not be summed up.", exc_info=True)
        return {}


def _report_unowned(unowned: UnownedSmoke, out_root: Path) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    """``(result rows, frames to draw)`` of a video's smoke without a vehicle, with its mask files; never raises.

    The frames have the form of the pipeline's shortlist.
    """
    records: list[dict[str, Any]] = []
    try:
        budget = _ArtifactBudget()
        files: dict[Any, tuple[str | None, dict[str, int] | None]] = {}
        frames: list[tuple[Any, ...]] = []
        for number, row in enumerate(unowned.rows()):
            regions, picture = (row.frame, row.places), unowned.picture(row)
            found = {"vehicle_type": UNIDENTIFIED_VEHICLE_TYPE, "bbox": row.bbox, "confidence": None,
                     "smoke": dict(row.smoke)}
            record = {"vehicle_type": UNIDENTIFIED_VEHICLE_TYPE, "bounding_box": row.bbox, "confidence": None,
                      "frame_number": row.frame_index, "timestamp_seconds": row.timestamp,
                      "track_index": None, "crop_path": None, "smoke": _reported_smoke(row.smoke)}
            records.append(record)
            if picture is not None or (regions not in files and budget.masks < MAX_MASK_ARTIFACTS):
                found["smoke"]["mask"] = row.mask()
            if regions not in files:    # else taken over from the frame before (stride 2): one file for both
                blank = np.broadcast_to(np.uint8(0), row.frame.shape)       # only its size is asked for
                _write_vehicle_artifacts(record, found, blank, out_root, number, budget, prefix="u")
                files[regions] = (record["smoke"]["mask_path"], record["smoke"]["mask_box"])
            record["smoke"]["mask_path"], record["smoke"]["mask_box"] = files[regions]
            if picture is not None:
                drawable = _drawable([found])
                frames.append((smoke_interest(drawable), row.frame_index, row.timestamp, picture, drawable))
        return records, frames
    except Exception:  # noqa: BLE001 - as if none had been found
        logger.warning("Smoke without a vehicle could not be reported.", exc_info=True)
        _remove_written_artifacts(records, out_root)
        return [], []


def _strength(track: Track, rule: PersistenceRule) -> dict[str, float]:
    """The number the strength condition of *rule* judged *track* by, for the result; empty where it is not asked."""
    if rule.min_strength <= 0 or not track.strengths:
        return {}
    return {"strength": round(mean_strength(track.strengths, rule.strength_frames), 6)}


def _planned_frames(probe: Mapping[str, Any], cfg: MLConfig) -> int | None:
    """Frames :func:`iter_frames` will yield for a probed video, or ``None`` if the probe cannot tell."""
    count = int(probe.get("frame_count") or 0)
    if count <= 0:
        return None
    rate = max(1, int(cfg.frame_sample_rate))
    planned = min(-(-count // rate), max(1, int(cfg.max_frames)))
    fps = float(probe.get("fps") or 0.0)
    if fps > 0 and cfg.max_video_seconds:
        planned = min(planned, int(float(cfg.max_video_seconds) * fps) // rate + 1)
    return planned


def _second_vehicle_detector(cfg: MLConfig) -> tuple[SecondVehicleDetector | None, str]:
    """The second vehicle detector, loaded, or ``(None, why not)``.  Never raises."""
    try:
        if not cfg.smoke_extras_on_cpu and cfg.torch_device().type == "cpu":
            logger.info("Second vehicle detector %s.", SMOKE_EXTRAS_LEFT_OUT)
            return None, SMOKE_EXTRAS_LEFT_OUT
        detector = SecondVehicleDetector(cfg)
        reason = detector.load()
    except Exception as exc:  # noqa: BLE001 - the map and the first detector run on
        logger.debug("Second vehicle detector", exc_info=True)
        detector, reason = None, f"it could not be set up ({type(exc).__name__})"
    if not reason:
        return detector, ""
    logger.warning("Second vehicle detector not used: %s.", reason)
    return None, reason


def _smoke_source_result(gate: _SmokeGate, failure: tuple[str, int, int] | None,
                         second_failure: str = "") -> dict[str, Any]:
    """``result["smoke_source"]``; a failure of DB-Net during the run turns it into a fallback."""
    if failure is None:
        result = gate.as_result()
        if second_failure:
            result.update(second_vehicle_detector=None, second_vehicle_detector_reason=second_failure)
        return result
    name, frame_index, earlier = failure
    if earlier:
        rest = (f"that frame and the rest used the SmokeUNet exhaust-ROI path, the {earlier} earlier "
                f"frame{'s' if earlier != 1 else ''} DB-Net")
    else:
        rest = "it was the first frame, so the whole run used the SmokeUNet exhaust-ROI path"
    return {
        "status": SMOKE_STATUS_FALLBACK,
        "detector": "smokeunet_exhaust_roi",
        # gate.reason: why a better source had not been used in the first place.
        "reason": "; ".join(filter(None, (
            f"DB-Net failed during the run ({name}) at frame {frame_index}; {rest}", gate.reason))),
        "dbnet_stride": None,
    }


def _smoke_detector_result(analyzer: Any, gate: _SmokeGate, dbnet_failure: tuple[str, int, int] | None,
                           failures: _Failures, frames: int) -> dict[str, Any]:
    """``result["smoke_detector"]`` of a pass over *frames* frames that *gate* set up; see :mod:`mlcore.run_notes`."""
    better = {name: name in failures for name in gate.missing}
    if gate.status == SMOKE_STATUS_MAP:
        source = "smoke_map"
    elif gate.ready and dbnet_failure is None:
        source = "dbnet"
    else:
        source = "exhaust_roi"
        if gate.ready:
            better["dbnet"] = True
        if analyzer.segmenter.resolved_mode() == "classical":
            source, better["exhaust_roi"] = "classical", False
    finder = getattr(analyzer, "detector", None)
    return run_notes.smoke_detector(source, better, frames=frames,
                                    vehicle_failures=(getattr(finder, "failed", 0), getattr(finder, "asked", 0)),
                                    smaller_vehicle_detector=bool(gate.vehicle_detector_reason),
                                    motion_reader_missing=gate.motion_reason not in ("", *MOTION_REASONS_BY_DESIGN))


def _vehicle_detector_result(cfg: MLConfig, gate: _SmokeGate) -> dict[str, Any]:
    """``result["vehicle_detector"]``: ``model`` (the weights' file stem), and in ``reason`` why the smoke
    map ran without its own detector (``""``: it had it, or there was no map)."""
    weights = gate.vehicle_detector.weights if gate.vehicle_detector is not None else cfg.yolo_weights
    return {"model": Path(weights).stem, "reason": gate.vehicle_detector_reason}


def _helper_boxes_result(gate: _SmokeGate, source_failure: tuple[str, int, int] | None,
                         helper_failure: str | None) -> dict[str, Any]:
    """``result["smoke_helper_boxes"]``: ``used``, and the error (class name) that stopped them part-way, if any."""
    used = gate.helper_boxes and (source_failure is None or source_failure[2] > 0)
    return {"used": used, "failure": helper_failure if used else None}


def _remove_written_artifacts(records: Sequence[Mapping[str, Any]], out_root: Path) -> None:
    """Delete the crop and mask files a discarded pass wrote for *records*."""
    for record in records:
        for rel in (record.get("crop_path"), (record.get("smoke") or {}).get("mask_path")):
            if rel:
                try:
                    (out_root / str(rel)).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove %s: %s", rel, exc)


def _use_smoke_map(analyzer: Any, gate: _SmokeGate) -> None:
    """Switch one run's frame analyzer to the regions of the smoke map, and to its vehicle detector."""
    if gate.vehicle_detector is not None:
        analyzer.detector = gate.vehicle_detector
    analyzer.second = gate.second_detector
    analyzer.helper_boxes = gate.helper_boxes
    analyzer.cver = gate.source


def _use_dbnet(analyzer: Any, cfg: MLConfig, gate: _SmokeGate) -> None:
    """Switch one run's frame analyzer to DB-Net regions confirmed by its SmokeUNet."""
    from .smoke_cver import CVerSource  # noqa: PLC0415

    if gate.helper_boxes:
        # Helper boxes come with their own confirmation threshold, for every region of the run.
        cfg = replace(cfg, cver_confirm_min_prob=cfg.smoke_helper_confirm_min_prob)
    analyzer.helper_boxes = gate.helper_boxes
    analyzer.cver = CVerSource(cfg, getattr(analyzer, "segmenter", None), gate.grid_fn, gate.stride)


def _read_plates(
    records: Sequence[dict[str, Any]],
    bank: CropBank | None,
    gate: _PlateGate,
    cfg: MLConfig,
    out_root: Path,
    progress_cb: ProgressCallback | None,
    smoking: Collection[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the plates of the vehicles that ended up with smoke: of the tracks *smoking*, or of all with a smoking row.

    Returns ``(identified_vehicles, plate_run)``:

    * ``identified_vehicles`` -- one entry per tracked vehicle, ascending
      ``track_index``: ``{"track_index", "vehicle_type" (most frequent over
      its rows), "representative" (index into ``vehicles``: the most
      confident row with a crop, smoking rows first), "crop_path" (the
      representative's), "plate": {"status", "text", "year", "confidence",
      "frames_read", "box", "image_path"}}``.  ``box`` is ``[x1, y1, x2, y2]``
      in pixels of the banked crop the plate was read from: the raw vehicle
      crop (origin = that detection's vehicle box), downscaled only if its
      longest side exceeded ``crops.MAX_CROP_SIDE``; ``image_path`` is
      ``plates/p<track>.jpg``.
      Vehicles with no smoke region, and every vehicle when the stage did not
      run, are ``"skipped"``.
    * ``plate_run`` -- ``{"status": "ran" | "off" | "unavailable" | "failed",
      "reason": str ("" when it ran), "elapsed_s": float}``.

    Whatever goes wrong in the plate code -- runtime check, model loading,
    reading, a malformed reading, writing the images -- is reported as
    ``failed`` (or a missing image), never raised, and the smoke results are
    untouched.  A ``BaseException`` from the progress callback (a cancel)
    propagates.
    """
    started = time.perf_counter()
    tracks = _rows_by_track(records)
    smoky = [track for track, rows in tracks.items()
             if (any(_has_smoke(records[i]) for i in rows) if smoking is None else track in smoking)]

    plates: dict[int, dict[str, Any]] = {}
    if gate.ready:
        status, reason, plates = _run_plate_reader(smoky, bank, cfg, out_root, progress_cb)
    else:
        status, reason = gate.status, gate.reason

    identified = [_identified_vehicle(track, rows, records, plates.get(track)) for track, rows in tracks.items()]
    elapsed = time.perf_counter() - started + gate.seconds
    plate_run = {"status": status, "reason": reason, "elapsed_s": round(elapsed, 3)}

    counts = Counter(entry["plate"]["status"] for entry in identified)
    logger.info(
        "Plate stage %s in %.2fs: %d vehicle(s), %d with smoke; %s.",
        status, elapsed, len(identified), len(smoky),
        ", ".join(f"{name} {counts[name]}" for name in sorted(counts)) or "none",
    )
    return identified, plate_run


def _run_plate_reader(
    smoky: Sequence[int],
    bank: CropBank | None,
    cfg: MLConfig,
    out_root: Path,
    progress_cb: ProgressCallback | None,
) -> tuple[str, str, dict[int, dict[str, Any]]]:
    """``(status, reason, {track: plate})`` once :func:`_plate_gate` said ready."""
    if not smoky:
        return "ran", "", {}

    # Imported lazily for the same reason as the runtime (see _plate_gate),
    # and the ONNX wrappers are only needed when there is something to read.
    try:
        from .plates.reader import PlateReader

        reader = PlateReader(cfg)
    except Exception as exc:  # noqa: BLE001 - no plate is in hand yet
        logger.warning("Plate models failed to load; plates skipped, smoke results unaffected.", exc_info=True)
        return "failed", f"plate models failed to load ({type(exc).__name__})", {}

    results: dict[int, Any] = {}
    plates: dict[int, dict[str, Any]] = {}
    try:
        for position, track in enumerate(smoky):
            # One tick per vehicle: progress for the UI and a cancellation
            # point (a cancel is a BaseException and passes straight through).
            _emit(progress_cb, 76 + (13 * position) // len(smoky), PLATE_STAGE)
            crops = bank.crops(track) if bank is not None else []
            areas = bank.whole_areas(track) if bank is not None else []
            results[track] = _check_cut_off_plate(reader.read_vehicle(crops), areas)
            if bank is not None:
                bank.drop(track)
        # Images only once every vehicle is read, so a failed or cancelled
        # read leaves none behind.
        for track, result in results.items():
            plates[track] = _plate_entry(track, result, out_root)
    except Exception as exc:  # noqa: BLE001 - plate reading must never fail the analysis
        # Type and location only: the message could carry plate text.
        logger.warning(
            "Plate reading failed (%s at %s); plates skipped, smoke results unaffected.",
            type(exc).__name__, _where(exc),
        )
        for entry in plates.values():
            _unlink_artifact(out_root, entry.get("image_path"))
        return "failed", f"plate reading failed ({type(exc).__name__})", {}
    return "ran", "", plates


def _check_cut_off_plate(result: Any, whole_areas: Sequence[Any]) -> Any:
    """``read`` -> ``uncertain`` when the plate box reaches the edge of the picture.

    The OCR's confidence covers only the characters it can see; the rest of
    such a plate may be outside the picture, so an officer has to check it.
    """
    if result.status != "read" or result.box is None or result.crop_index is None:
        return result
    if touches_image_edge(result.box, whole_areas[result.crop_index]):
        return replace(result, status="uncertain")
    return result


#: Statuses a reader may return (``skipped`` is the pipeline's own).
_READ_STATUSES = frozenset({"read", "uncertain", "unreadable", "not_found"})


def _plate_entry(track: int, result: Any, out_root: Path) -> dict[str, Any]:
    """The result-dict ``plate`` mapping for one read vehicle (writes its image).

    Everything is converted before the image is written, so a malformed
    result raises without leaving a file behind.
    """
    status = str(result.status)
    if status not in _READ_STATUSES:
        raise ValueError("unexpected plate status")
    has_text = status in ("read", "uncertain")
    year = result.year if has_text else None
    entry: dict[str, Any] = {
        "status": status,
        "text": str(result.text) if has_text else "",
        "year": str(year) if year is not None else None,
        "confidence": round(float(result.confidence), 6) if has_text else None,
        "frames_read": int(result.frames_read),
        "box": [int(v) for v in result.box] if result.box is not None else None,
        "image_path": None,
    }
    if result.plate_image is not None:
        entry["image_path"] = _write_plate_image(track, result.plate_image, out_root)
    return entry


def _unlink_artifact(out_root: Path, relative: str | None) -> None:
    """Best-effort removal of one artifact written by this run."""
    if not relative:
        return
    try:
        (out_root / relative).unlink()
    except OSError as exc:
        logger.warning("Could not remove plate image %s: %s", relative, type(exc).__name__)


def _write_plate_image(track: int, image: np.ndarray, out_root: Path) -> str | None:
    """Write ``plates/p<track>.jpg``, upscaled to at least PLATE_IMAGE_MIN_HEIGHT px tall."""
    target = out_root / "plates" / f"p{int(track)}.jpg"
    try:
        height, width = image.shape[:2]
        if 0 < height < PLATE_IMAGE_MIN_HEIGHT:
            scale = PLATE_IMAGE_MIN_HEIGHT / float(height)
            image = cv2.resize(
                image, (max(1, int(round(width * scale))), PLATE_IMAGE_MIN_HEIGHT),
                interpolation=cv2.INTER_CUBIC,
            )
        save_frame(image, target, quality=92)
    except (OSError, ValueError, cv2.error) as exc:
        logger.warning("Could not write plate image for track %s: %s", track, type(exc).__name__)
        return None
    return _relative(target, out_root)


def _identified_vehicle(
    track: int,
    rows: Sequence[int],
    records: Sequence[Mapping[str, Any]],
    plate: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """One ``identified_vehicles`` entry (see :func:`_read_plates`)."""
    representative = max(
        rows,
        key=lambda i: (
            records[i].get("crop_path") is not None,
            _has_smoke(records[i]),
            float(records[i].get("confidence") or 0.0),
            -i,
        ),
    )
    # Most frequent label over the track; ties go to the first one seen.
    vehicle_type = Counter(str(records[i].get("vehicle_type")) for i in rows).most_common(1)[0][0]
    return {
        "track_index": int(track),
        "vehicle_type": vehicle_type,
        "representative": int(representative),
        "crop_path": records[representative].get("crop_path"),
        "plate": dict(plate) if plate is not None else dict(_SKIPPED_PLATE),
    }


def _list_duplicates_once(
    records: Sequence[dict[str, Any]],
    identified: list[dict[str, Any]],
    single_frame: bool,
    out_root: Path,
    same_vehicle: Callable[[Mapping[int, Mapping[str, Any]]], dict[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Merge the ``identified_vehicles`` entries that are one vehicle (:mod:`mlcore.listing`).

    *same_vehicle* says which ones are, given each track's plate; without it the rule for
    vehicles boxed twice does.

    The merged entry is built from the rows of all its tracks exactly like any
    other entry, with the best plate reading among them.  The rows of a merged
    track get the survivor's ``track_index``, so whatever links detections to
    vehicles agrees; nothing else in them changes.  A plate image no entry uses
    any more is deleted.  ``smoke_persistence`` keeps the tracker's own ids.

    Never raises an ``Exception``: the smoke result is already computed, so an
    error here is logged and *identified* is returned unmerged, with every row
    as it was.
    """
    try:
        merged, unused_images = _merge_duplicates(records, identified, single_frame, same_vehicle)
    except Exception as exc:  # noqa: BLE001 - the listing must never fail the analysis
        # The stack without the exception's message, which could carry plate text.
        logger.error("Could not merge duplicate vehicles (%s); they are listed unmerged.\nTraceback:\n%s",
                     type(exc).__name__, "".join(traceback.format_tb(exc.__traceback__)))
        return identified

    # Only once the merge is complete: a deleted image cannot be restored.
    for image_path in unused_images:
        try:
            _unlink_artifact(out_root, image_path)
        except Exception as exc:  # noqa: BLE001 - a stray file is harmless
            logger.warning("Could not remove an unused plate image: %s", type(exc).__name__)
    return merged


def _merge_duplicates(
    records: Sequence[dict[str, Any]],
    identified: Sequence[dict[str, Any]],
    single_frame: bool,
    same_vehicle: Callable[[Mapping[int, Mapping[str, Any]]], dict[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[str | None]]:
    """``(merged entries, plate images no longer used)``; relabels *records* last.

    Everything is computed before the first row changes, and an error while
    relabelling restores the rows, so a failure leaves *records* untouched.
    """
    plates = {entry["track_index"]: entry["plate"] for entry in identified}
    listed_as = same_vehicle(plates) if same_vehicle else duplicate_tracks(records, plates, single_frame=single_frame)
    if not listed_as:
        return list(identified), []

    members: dict[int, list[int]] = {}
    for track in plates:
        members.setdefault(listed_as.get(track, track), []).append(track)

    rows = _rows_by_track(records)
    merged: list[dict[str, Any]] = []
    unused_images: list[str | None] = []
    for entry in identified:
        track = entry["track_index"]
        if track in listed_as:
            continue
        if len(members[track]) > 1:
            plate = best_plate([plates[member] for member in members[track]])
            together = sorted(row for member in members[track] for row in rows[member])
            entry = _identified_vehicle(track, together, records, plate)
            unused_images += [plates[member].get("image_path") for member in members[track]
                              if plates[member] is not plate]
        merged.append(entry)

    relabel = [(record, record["track_index"]) for record in records if record["track_index"] in listed_as]
    try:
        for record, track in relabel:
            record["track_index"] = listed_as[track]
    except Exception:
        for record, track in relabel:
            record["track_index"] = track
        raise
    logger.info("%d duplicate track(s) merged: %d vehicle(s) listed.", len(listed_as), len(merged))
    return merged, unused_images


class _ArtifactBudget:
    """Running counters that cap how many files one analysis may emit."""

    __slots__ = ("masks", "smoke_crops", "clean_crops")

    def __init__(self) -> None:
        self.masks = 0
        self.smoke_crops = 0
        self.clean_crops = 0


def _write_annotated(best_frames: Sequence[tuple[Any, ...]], annotated: Callable[..., np.ndarray],
                     out_root: Path) -> tuple[list[str], str | None]:
    """Draw each of *best_frames* with *annotated* and write it: ``(annotated_frames, preview_path)``.

    On a few threads, because OpenCV does nearly all of it and the frames do not depend on each other.  The
    files, their order and the warnings are those of one frame after the other.
    """
    def write(entry: tuple[Any, ...], before: Sequence[Future]) -> tuple[str | None, str | None, tuple[Any, ...]]:
        """The path of the frame, that of the preview if it is the one for it, and what the log has to say.

        That has the text of an error: the error itself would hold on to the picture.
        """
        _interest, frame_index, *shown = entry
        try:
            picture = annotated(frame_index, *shown)
        except Exception as exc:  # noqa: BLE001 - a failed overlay must not lose the run
            return None, None, ("Annotation failed for frame %s: %s", frame_index, str(exc))
        target = out_root / "frames" / f"frame_{frame_index:06d}.jpg"
        try:
            save_frame(picture, target)
        except OSError as exc:
            return None, None, ("Could not write annotated frame %s: %s", target, str(exc))
        rel = _relative(target, out_root)
        # `best_frames` is sorted worst-severity-first, so the first frame
        # written is the highest-severity one; with no smoke anywhere the sort
        # key degrades to "most vehicles", the required fallback.  Keyed on
        # "none before it was written" rather than on rank so that a frame that
        # fails to encode hands the preview to the next best one instead of
        # leaving a run with detections and no preview at all.  The frames before
        # it were begun earlier, so waiting for them here cannot block the pool.
        if any(earlier.result()[0] for earlier in before):
            return rel, None, ()
        preview_target = out_root / "preview.jpg"
        try:
            save_frame(picture, preview_target)
        except OSError as exc:
            return rel, rel, ("Could not write preview: %s", str(exc))
        return rel, _relative(preview_target, out_root), ()

    jobs: list[Future] = []
    with ThreadPoolExecutor(ANNOTATING_THREADS, thread_name_prefix="asg-annotate") as pool:
        for entry in best_frames:
            jobs.append(submit(pool, write, entry, tuple(jobs)))
    paths: list[str] = []
    preview_path: str | None = None
    for job in jobs:
        rel, preview, problem = job.result()
        if problem:
            logger.warning(*problem)
        if rel is not None:
            paths.append(rel)
        preview_path = preview_path or preview
    return paths, preview_path


def _write_vehicle_artifacts(
    record: dict[str, Any],
    detection: Mapping[str, Any],
    frame: np.ndarray,
    out_root: Path,
    index: int,
    budget: "_ArtifactBudget",
    prefix: str = "",
) -> None:
    """Write this vehicle's crop JPEG and (if it smokes) its mask PNG.

    Called while the frame is still in hand so nothing has to be retained
    after the scan moves on.  Failures are logged and leave the corresponding
    path as ``None`` -- an unwritable artifact must not lose the measurement.
    """
    frame_index = int(record["frame_number"])
    smoke = record.get("smoke")
    smoking = smoke is not None

    if record.get("vehicle_type") == UNIDENTIFIED_VEHICLE_TYPE:
        allowed = False                 # there is no vehicle to cut out
    elif smoking:
        allowed = budget.smoke_crops < MAX_SMOKE_CROP_ARTIFACTS
    else:
        allowed = budget.clean_crops < MAX_CLEAN_CROP_ARTIFACTS
    if allowed:
        try:
            patch = crop_region(frame, record["bounding_box"])
            if patch.size:
                target = out_root / "crops" / f"{prefix}v{index:05d}_f{frame_index:06d}.jpg"
                save_frame(patch, target, quality=88)
                record["crop_path"] = _relative(target, out_root)
                if smoking:
                    budget.smoke_crops += 1
                else:
                    budget.clean_crops += 1
        except (OSError, KeyError, cv2.error) as exc:
            logger.warning("Could not write vehicle crop for frame %s: %s", frame_index, exc)

    # A region carried over from the previous analysed frame (stride 2,
    # mlcore.smoke_cver) wrote its mask PNG on that frame; no second copy.
    source_smoke = detection.get("smoke") or {}
    if smoking and source_smoke.get("carried"):
        # Same region, same mask PNG -- but mask_box places it on *this* record's
        # frame, so its position is the carried region's own (moved) roi.
        written = source_smoke.get("_mask_artifact")
        if written:
            smoke["mask_path"] = written[0]
            smoke["mask_box"] = _carried_mask_box(written[1], source_smoke.get("roi"))
        return
    if smoking and budget.masks < MAX_MASK_ARTIFACTS:
        raw = source_smoke.get("mask")
        if raw is None:
            return
        try:
            mask_u8 = _as_bytes(raw)
            target = out_root / "masks" / f"{prefix}m{index:05d}_f{frame_index:06d}.png"
            save_frame(mask_u8, target)
            smoke["mask_path"] = _relative(target, out_root)
            smoke["mask_box"] = _mask_box(detection, mask_u8, frame)
            budget.masks += 1
            if source_smoke.get("source") and isinstance(detection.get("smoke"), dict):
                # remembered on the analyzer's record, which stride-2 carry-over copies
                detection["smoke"]["_mask_artifact"] = (smoke["mask_path"], smoke["mask_box"])
        except (OSError, cv2.error) as exc:
            logger.warning("Could not write smoke mask for frame %s: %s", frame_index, exc)


def _carried_mask_box(written: Mapping[str, int] | None, roi: Mapping[str, Any] | None) -> dict[str, int] | None:
    """The source frame's mask placement moved to a carried record's roi (same PNG, same frame size)."""
    if not written or not roi:
        return None
    try:
        return {**written, "x": int(roi["x"]), "y": int(roi["y"]), "width": int(roi["w"]), "height": int(roi["h"])}
    except (KeyError, TypeError, ValueError):
        return None


def _mask_box(detection: Mapping[str, Any], mask_u8: np.ndarray, frame: np.ndarray) -> dict[str, int] | None:
    """Where the saved mask PNG sits on the frame it was segmented from.

    The mask is a crop of the exhaust ROI, so on its own it cannot be placed.
    Returns ``{x, y, width, height, frame_width, frame_height}`` in source-frame
    pixels (width/height are the PNG's own size), or ``None`` if the ROI is unknown.
    """
    roi = (detection.get("smoke") or {}).get("roi")
    if not roi:
        return None
    try:
        return {
            "x": int(roi["x"]),
            "y": int(roi["y"]),
            "width": int(mask_u8.shape[1]),
            "height": int(mask_u8.shape[0]),
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
        }
    except (KeyError, TypeError, ValueError):
        return None


#: Height and width of the usual videos: lying, standing (1080p and 720p, whose maps are not equally wide), and
#: 4:3.  The map's own warm-up has the size of lying 720p.
_USUAL_SHAPES = ((1080, 1920), (1920, 1080), (1280, 720), (960, 1280))


def _warm_up_for_videos(cfg: MLConfig, gate: _SmokeGate, detector: VehicleDetector) -> None:
    """On a GPU, send a blank frame of every usual shape through the networks of a video on the smoke map.

    The first frame of a new shape costs a GPU 150 to 350 ms, once per process, because the networks are set
    up for that shape.  A processor has no such set-up, and would take seconds.
    """
    device = cfg.torch_device()
    if gate.status != SMOKE_STATUS_MAP or device.type == "cpu":
        return
    from .smoke_map import load_smoke_map, predict_map  # noqa: PLC0415

    net, _reason = load_smoke_map(cfg.smoke_map_backbone, cfg.smoke_map_head, device)       # the one of the gate
    for h, w in _USUAL_SHAPES:
        blank = np.zeros((h, w, 3), np.uint8)
        try:
            detector.detect(blank)
            if gate.second_detector is not None:
                gate.second_detector.look(blank)
            grid = predict_map(net, blank, device, video=True)
            if gate.motion is not None:
                gate.motion.reader.warm_up(grid, h, w)
            continue
        except Exception as exc:  # noqa: BLE001 - a run deals with its own errors
            logger.warning("Warmup for frames of %d x %d failed: %s", w, h, exc)
        # Only here: inside the handler the error still holds on to the tensors of the failed run.
        empty_device_cache(device)


def warmup(config: MLConfig | None = None) -> dict[str, Any]:
    """Load the networks and run each of them, so that the first request is not slow.

    On a GPU those of a video see a frame of every usual shape (:func:`_warm_up_for_videos`).
    Call this once from the worker's startup hook.

    Args:
        config: Pipeline configuration; defaults are used when omitted.

    Returns:
        ``{'device', 'detector_ready', 'vehicle_detector', 'segmenter_ready',
        'segmenter_mode', 'smoke_source', 'elapsed_seconds'}``.
    """
    started = time.time()
    cfg = (config or MLConfig()).validate()

    segmenter = SmokeSegmenter(cfg)
    segmenter_ready = segmenter.warmup()
    smoke_gate = _smoke_gate(cfg, "video")  # loads and warms the smoke map, or DB-Net in its place
    detector = smoke_gate.vehicle_detector or VehicleDetector(cfg)
    detector_ready = detector.warmup()
    if smoke_gate.second_detector is not None:
        smoke_gate.second_detector.warmup()
    _warm_up_for_videos(cfg, smoke_gate, detector)

    info = {
        "device": device_string(cfg.torch_device()),
        "detector_ready": bool(detector_ready),
        "vehicle_detector": _vehicle_detector_result(cfg, smoke_gate),
        "segmenter_ready": bool(segmenter_ready),
        "segmenter_mode": segmenter.mode,
        "smoke_source": smoke_gate.as_result(),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    logger.info("Warmup complete: %s", info)
    return info
