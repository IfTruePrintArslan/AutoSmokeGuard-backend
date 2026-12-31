"""Configuration objects, device selection and asset paths for :mod:`mlcore`.

This module holds the single source of truth for where model weights live and
how the rest of the package picks a torch device.  It must stay free of any
web-framework imports so the ML layer can be unit tested standalone.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import torch

logger = logging.getLogger("asg.ml")

# --------------------------------------------------------------------------- #
# Asset locations
# --------------------------------------------------------------------------- #

#: ``<repo>/backend/mlcore``
PACKAGE_ROOT: Path = Path(__file__).resolve().parent
#: ``<repo>/backend`` -- the directory that owns ``ml_assets`` and ``sample_media``.
BACKEND_ROOT: Path = PACKAGE_ROOT.parent

#: Overridable via ``ASG_ML_ASSETS`` so a deployment can mount weights elsewhere.
ML_ASSETS_DIR: Path = Path(os.environ.get("ASG_ML_ASSETS") or (BACKEND_ROOT / "ml_assets"))

DATASETS_DIR: Path = ML_ASSETS_DIR / "datasets"
COCO128_DIR: Path = DATASETS_DIR / "coco128"
COCO128_IMAGES_DIR: Path = COCO128_DIR / "images" / "train2017"
COCO128_LABELS_DIR: Path = COCO128_DIR / "labels" / "train2017"
SYNTH_DATASET_DIR: Path = DATASETS_DIR / "smoke_synth"

DEFAULT_YOLO_WEIGHTS: Path = ML_ASSETS_DIR / "yolo11n.pt"
#: The larger vehicle detector that goes with the smoke map (``MLConfig.smoke_map_yolo_weights``).
SMOKE_MAP_YOLO_WEIGHTS: Path = ML_ASSETS_DIR / "yolo11s.pt"
DEFAULT_SEGMENTER_WEIGHTS: Path = ML_ASSETS_DIR / "smoke_unet.pt"
TRAINING_CURVE_PATH: Path = ML_ASSETS_DIR / "training_curve.png"
METRICS_PATH: Path = ML_ASSETS_DIR / "metrics.json"

#: Number-plate reading (``mlcore.plates``): the open-image-models YOLOv9 plate
#: detector and the fast-plate-ocr CCT recogniser, both MIT, committed under
#: ``ml_assets/anpr/`` (provenance and licence in ``ml_assets/anpr/SOURCE.md``).
#: Loaded by explicit path only -- nothing is ever downloaded at runtime.
PLATE_ASSETS_DIR: Path = ML_ASSETS_DIR / "anpr"
PLATE_DETECTOR_WEIGHTS: Path = PLATE_ASSETS_DIR / "yolo-v9-t-512-license-plate-end2end.onnx"
PLATE_OCR_WEIGHTS: Path = PLATE_ASSETS_DIR / "cct_s_v2_global.onnx"
PLATE_OCR_CONFIG: Path = PLATE_ASSETS_DIR / "cct_s_v2_global_plate_config.yaml"

#: sha256 of every plate-reading asset, keyed by file name -- the single source
#: of truth (the launcher asks ``python -m mlcore.plates.runtime`` rather than
#: keeping a copy).  ``plate_runtime_status`` refuses a configured file whose
#: name is not listed here or whose digest differs, so a replacement model
#: (e.g. a fine-tuned OCR) needs its own entry.
PLATE_ASSET_SHA256: dict[str, str] = {
    "yolo-v9-t-512-license-plate-end2end.onnx":
        "746fdd358ec110418775d7c9d8d07910d48b1a21471f92bf4421f6510d6daade",
    "cct_s_v2_global.onnx":
        "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
    "cct_s_v2_global_plate_config.yaml":
        "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6",
}

#: Bounds ``MLConfig.validate`` clamps the plate knobs into.
PLATE_CONFIDENCE_MIN: float = 0.30
PLATE_CONFIDENCE_MAX: float = 0.99
#: Crops kept per tracked vehicle: bounds the crop bank's memory on busy video.
PLATE_CROPS_PER_TRACK_MAX: int = 4

#: DB-Net (Chen & Peng 2023) "Coarse2fine" checkpoint -- the region proposer of the
#: video smoke path (:mod:`mlcore.smoke_cver`).  NOT committed: the upstream
#: repository has no licence file, so the launcher / Docker build download it from
#: the authors' Google Drive link (``tools/fetch_dbnet.py``, which repeats these
#: pins; a test keeps the two in step).  Missing or unverified -> shipped path.
DBNET_DIR: Path = ML_ASSETS_DIR / "dbnet"
DBNET_WEIGHTS: Path = DBNET_DIR / "Coarse2fine.pth"
DBNET_SHA256: str = "5b889a47246b2e29b2a22b8bf2a034e185dbc78a414cd8a01f3ead47c9c24e4c"
DBNET_SIZE_BYTES: int = 34_397_165
DBNET_DRIVE_ID: str = "1M7PR7yU48SeyJWkhLPFKyk23ilbAtENb"

#: Smoke map (:mod:`mlcore.smoke_map`): the published DINOv3 ViT-S/16 backbone and
#: the head trained for this project.  The backbone is NOT committed (86 MB, DINOv3
#: License): the launcher / Docker build download it from a pinned revision
#: (``tools/fetch_smoke_map.py``, which repeats these pins; a test keeps the two in
#: step).  The head is committed.  Either missing or unverified -> next smoke source.
SMOKE_MAP_DIR: Path = ML_ASSETS_DIR / "smoke_map"
SMOKE_MAP_BACKBONE: Path = SMOKE_MAP_DIR / "dinov3_vits16.safetensors"
SMOKE_MAP_BACKBONE_SHA256: str = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
SMOKE_MAP_BACKBONE_SIZE_BYTES: int = 86_362_376


def _committed_with_the_map(name: str) -> Path:
    """The file in the smoke map's folder; where ``ASG_ML_ASSETS`` points elsewhere, and nothing put it there, ours."""
    path = SMOKE_MAP_DIR / name
    return path if path.is_file() else BACKEND_ROOT / "ml_assets" / "smoke_map" / name


SMOKE_MAP_HEAD: Path = _committed_with_the_map("smoke_map_head.pt")
SMOKE_MAP_HEAD_SHA256: str = "ba6e0d672e49cbdc0c581ae7af06e29600d485e2c7fadf47b58be8666572b721"
#: Motion reader (:mod:`mlcore.smoke_motion`): heads trained for this project that correct the
#: smoke map of a video.  Committed.  Missing or unverified -> the map works alone.
SMOKE_MOTION_WEIGHTS: Path = _committed_with_the_map("motion_reader.pt")
SMOKE_MOTION_SHA256: str = "76b8729d51170a875735680a504775621c5be80f5802563b00ef3cbca312e7a0"

#: The second vehicle detector of videos on the smoke map (``mlcore.detector.SecondVehicleDetector``):
#: Ultralytics' ``yolo26l-objv1-150.pt``, trained on Objects365, AGPL-3.0.  NOT committed (54 MB): the
#: launcher / Docker build download it (``tools/fetch_vehicle_detector.py``, which repeats these pins; a
#: test keeps the two in step).  Missing or unverified -> the first detector alone.
SMOKE_MAP_SECOND_WEIGHTS: Path = ML_ASSETS_DIR / "yolo26l_objects365.pt"
SMOKE_MAP_SECOND_SHA256: str = "9979d8da65b081857af3a049fb3dc40dc66a341e03a99700433400aa9be17800"
SMOKE_MAP_SECOND_SIZE_BYTES: int = 54_105_317

#: Smoke sources (``MLConfig.smoke_source``), best first.  A source whose weights are
#: missing or do not verify hands over to the next one.
SMOKE_SOURCE_MAP = "smoke_map"   # photos and videos: regions of the smoke map
SMOKE_SOURCE_CVER = "cver"       # videos: DB-Net regions confirmed by SmokeUNet; stills: shipped path
SMOKE_SOURCE_UNET = "unet"       # shipped path for everything
SMOKE_SOURCES = frozenset({SMOKE_SOURCE_MAP, SMOKE_SOURCE_CVER, SMOKE_SOURCE_UNET})

#: How strong a region of the smoke map is: its highest patch, or the mean of its five
#: highest (``MLConfig.smoke_map_score``, ``smoke_map_photo_score``).
SMOKE_MAP_SCORES = frozenset({"max", "top5"})

#: ``vehicle_type`` of smoke that belongs to no vehicle the detector found
#: (``MLConfig.smoke_map_photo_unowned_threshold``, ``smoke_map_unowned_min_strength``).  Not a
#: detected vehicle: no count of vehicles includes it.
UNIDENTIFIED_VEHICLE_TYPE = "unidentified"

#: Photographs with computer-made smoke (``tools/make_samples.py``), for the older smoke
#: detectors.  The smoke map reports none on them: it was trained on real smoke.
SAMPLE_MEDIA_DIR: Path = BACKEND_ROOT / "sample_media"
#: Real footage, for demonstrations and for the smoke map.
REAL_SAMPLE_MEDIA_DIR: Path = BACKEND_ROOT / "sample_media_real"

IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})


# --------------------------------------------------------------------------- #
# Device selection
# --------------------------------------------------------------------------- #

def _cpu_forced() -> bool:
    """Return ``True`` when ``ASG_FORCE_CPU`` asks us to stay on the CPU."""
    return str(os.environ.get("ASG_FORCE_CPU", "")).strip().lower() in {"1", "true", "yes", "on"}


def get_device(prefer: str | None = None) -> torch.device:
    """Pick the best available torch device.

    Preference order is ``cuda`` > ``mps`` > ``cpu``.  Setting the environment
    variable ``ASG_FORCE_CPU=1`` overrides everything and returns ``cpu`` --
    useful for CI and for debugging MPS-specific numerical issues.

    Args:
        prefer: Optional explicit device string (``"cuda"``, ``"mps"``,
            ``"cpu"``, ``"cuda:1"``, ...).  Falls back to auto-selection when
            the requested backend is unavailable.

    Returns:
        A :class:`torch.device`.
    """
    if _cpu_forced():
        return torch.device("cpu")

    if prefer:
        wanted = str(prefer).strip().lower()
        if wanted not in {"", "auto"}:
            backend = wanted.split(":", 1)[0]
            if backend == "cuda" and torch.cuda.is_available():
                return torch.device(wanted)
            if backend == "mps" and torch.backends.mps.is_available():
                return torch.device("mps")
            if backend == "cpu":
                return torch.device("cpu")
            logger.warning("Requested device %r is unavailable; falling back to auto-selection.", prefer)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_string(device: torch.device | str) -> str:
    """Normalise a device to the short string Ultralytics and our API expect."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda":
        return f"cuda:{dev.index}" if dev.index is not None else "cuda:0"
    return dev.type


def empty_device_cache(device: torch.device) -> None:
    """Give the memory back that the allocator of a GPU keeps for later use; never raises."""
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - only an attempt to make room
        logger.debug("Could not empty the cache of %s: %s", device, exc)


# --------------------------------------------------------------------------- #
# MLConfig
# --------------------------------------------------------------------------- #

class SmokeMapRegions(NamedTuple):
    """Which patches of the smoke map make a region, and which regions are smoke."""

    threshold: float
    min_blocks: int
    score: str
    confirm_threshold: float
    #: Strength from which regions that belong to no box are reported as well; 0: never.
    unowned_threshold: float = 0.0


@dataclass
class MLConfig:
    """Tunable knobs for the whole analysis pipeline.

    Every field is a plain scalar or string so the Django settings layer can
    persist and pass these around without adapters.  Use :meth:`from_dict` to
    build one from an untrusted mapping -- unknown keys are ignored on purpose
    so the web layer can hand its settings dict straight through.
    """

    #: Path to Ultralytics COCO detection weights (with the smoke map see
    #: ``smoke_map_yolo_weights``).
    yolo_weights: str = str(DEFAULT_YOLO_WEIGHTS)
    #: Path to the trained :class:`~mlcore.model.SmokeUNet` checkpoint.
    segmenter_weights: str = str(DEFAULT_SEGMENTER_WEIGHTS)
    #: ``None``/``"auto"`` means auto-select; otherwise ``"cuda"``/``"mps"``/``"cpu"``.
    device: str | None = None
    #: Minimum YOLO confidence for a vehicle detection to be kept.
    conf_threshold: float = 0.35
    #: Probability threshold applied to the segmenter's sigmoid output.  With the smoke map
    #: the sensitivity: it moves the map's own thresholds (:meth:`moved_by_sensitivity`).
    mask_threshold: float = 0.5
    #: Process every Nth video frame.
    frame_sample_rate: int = 5
    #: Hard cap on the number of *processed* frames for one video.
    max_frames: int = 300
    #: Hard cap on how much wall-clock video we will read.
    max_video_seconds: int = 300
    #: Severity score (:mod:`mlcore.intensity`) at or below this is ``"low"``.
    #: Mirrors ``intensity.DEFAULT_SEVERITY_LOW_MAX`` and the SystemSetting default.
    severity_low_max: float = 0.50
    #: Severity score at or below this (and above ``severity_low_max``) is ``"moderate"``.
    severity_moderate_max: float = 0.65
    #: Square input resolution of the segmentation network.
    input_size: int = 256
    #: Apply CLAHE + bilateral denoise before detection.
    enhance: bool = True
    #: Read the number plate of every vehicle that ends up with smoke.
    plate_enabled: bool = True
    #: Combined plate confidence at or above which a reading counts as "read"
    #: (below it: "uncertain").  Measured on the P-LPCD evaluation split: the
    #: lowest threshold in 0.30-0.99 whose ``read`` precision reached 90%
    #: (90.6%, 87 of 96) -- backend README, "Plate reading measured on
    #: Pakistani plates".  Kept equal to
    #: ``system_config.rules.PLATE_CONFIDENCE_DEFAULT`` (a test checks).
    plate_confidence_threshold: float = 0.99
    #: Minimum plate-detector score for a plate box to be kept.
    plate_det_conf: float = 0.40
    #: Vehicle crops kept per tracked vehicle for plate reading.
    plate_crops_per_track: int = 4
    #: Plate detector / OCR model / OCR plate config.  Each file must be pinned
    #: in ``PLATE_ASSET_SHA256``; ``ASG_ML_ASSETS`` moves the defaults.
    plate_detector_weights: str = str(PLATE_DETECTOR_WEIGHTS)
    plate_ocr_weights: str = str(PLATE_OCR_WEIGHTS)
    plate_ocr_config: str = str(PLATE_OCR_CONFIG)

    #: Where smoke evidence comes from: ``"smoke_map"`` (photos and videos), ``"cver"``
    #: (videos DB-Net + SmokeUNet confirmation, stills the exhaust-ROI path) or
    #: ``"unet"`` (exhaust-ROI path for everything).  A source that cannot run hands
    #: over to the next one.  ``ASG_SMOKE_SOURCE`` overrides.
    smoke_source: str = SMOKE_SOURCE_MAP

    # -- smoke map (mlcore.smoke_map, mlcore.smoke_map_source) --------------- #
    #: Weight files, sha256-pinned (``SMOKE_MAP_BACKBONE_SHA256``, ``SMOKE_MAP_HEAD_SHA256``).
    smoke_map_backbone: str = str(SMOKE_MAP_BACKBONE)
    smoke_map_head: str = str(SMOKE_MAP_HEAD)
    #: Run the map on every ``N``-th sampled frame of a video; same meaning as
    #: ``dbnet_stride`` below.  ``ASG_SMOKE_MAP_STRIDE`` overrides.
    smoke_map_stride: str = "auto"
    #: Correct the map of a video by what moves between its sampled frames
    #: (:mod:`mlcore.smoke_motion`), and the weight file for it, sha256-pinned
    #: (``SMOKE_MOTION_SHA256``; ``None``: the one of the source tree).  A photo has no motion, and on a
    #: machine without a GPU ``smoke_extras_on_cpu`` below has to be on as well.
    smoke_motion: bool = True
    smoke_motion_weights: str | None = None
    #: It takes time, so it corrects only the maps that have a patch of at least this P(smoke), at most
    #: ``smoke_map_region_threshold``.  The others stay as they are, without a region.  0: it corrects every map.
    smoke_motion_min_map: float = 0.03
    #: Vehicle detector of a run on the smoke map, in place of ``yolo_weights``: a larger one
    #: finds more vehicles, so more smoke has an owner.  The other sources keep
    #: ``yolo_weights``, which they were measured with; so does this one if the file is
    #: missing or does not load.  ``None``: ``yolo11s.pt`` in place of the default
    #: ``yolo11n.pt``, any other ``yolo_weights`` stays.  ``""``: ``yolo_weights`` stays.
    smoke_map_yolo_weights: str | None = None
    #: Second vehicle detector of a video on the smoke map, for the vehicles the first has no class for.
    #: ``None``: ``yolo26l_objects365.pt`` in ``ml_assets``; ``""``: none.  It is asked for boxes from
    #: ``smoke_map_second_conf`` on.  At a ``conf_threshold`` above 0.35 its boxes are listed from the
    #: threshold on, and those under it are helper boxes.
    smoke_map_second_weights: str | None = None
    smoke_map_second_conf: float = 0.25
    #: On a machine without a GPU the second vehicle detector and the motion reader are left out, because
    #: with them a video takes longer there: 4.9 to 6.7 sampled frames a second with them and 6.4 to 6.8
    #: without, in the self-test on the processor of an M4 MacBook Air.  ``True``: they run there too.
    #: ``ASG_SMOKE_EXTRAS_ON_CPU`` overrides.
    smoke_extras_on_cpu: bool = False
    # The thresholds of the map hold at a ``mask_threshold`` of 0.5.  Another one moves the four
    # that decide what is smoke (``smoke_map_min_strength``, ``smoke_map_unowned_min_strength``
    # and the two for photos, ``..._photo_confirm_threshold`` and ``..._photo_unowned_threshold``),
    # not the region thresholds or the counts of frames.  The two that stand in for the first two
    # behind the motion reader move like them.
    #
    # Videos.  Which regions there are, and what a vehicle needs over the frames to count
    # as smoking.
    #: P(smoke) at or above which a patch belongs to a region, and the smallest region
    #: considered, in patches (8-connected).
    smoke_map_region_threshold: float = 0.2
    smoke_map_min_blocks: int = 2
    #: A region's strength: ``"max"``, its highest patch, or ``"top5"``, the mean of its five
    #: highest (of all if it has fewer).  A vehicle's strength on a frame is that of its
    #: strongest region.
    smoke_map_score: str = "max"
    #: A region counts only from this strength on.  0: every region counts, however faint,
    #: and ``smoke_map_min_strength`` judges the vehicle.
    smoke_map_confirm_threshold: float = 0.0
    #: Persistence rule: this many rows with smoke, this many of them in a row, and this
    #: share of the vehicle's rows (what the ``MIN_SMOKE_TRACK_*`` of
    #: :mod:`mlcore.pipeline` are for the other sources).  A vehicle seen on more rows than
    #: ``smoke_map_window_rows`` needs them on some stretch of that many in a row; 0: always
    #: on all its rows.
    smoke_map_min_hits: int = 4
    smoke_map_min_run: int = 3
    smoke_map_min_fraction: float = 0.30
    smoke_map_window_rows: int = 30
    #: A second way to hold these counts, for a short strong puff on a vehicle that is in view
    #: for long: ``smoke_map_puff_hits`` rows with smoke, ``smoke_map_puff_run`` of them in a
    #: row, with no share and no window.  0 hits: off.  The strength below is asked in both ways.
    smoke_map_puff_hits: int = 6
    smoke_map_puff_run: int = 4
    #: ... and this mean strength over its strongest frames, averaged as logits (over all its
    #: frames with smoke if there are fewer).  0: not asked.  A vehicle's is taken over
    #: ``smoke_map_strength_frames`` frames at every frame rate of a video.  That number and the
    #: window, like the puff counts above, are for a ``frame_sample_rate`` of 5 or more; below 5 they grow by 5 / rate.
    #: Where only every other sampled frame has a map, a skipped one takes over its neighbour's
    #: strength.  The number is multiplied by the stride of the map, so it is as many maps in every
    #: run.  (Of 473 clean practice videos 21 raised an alarm there with 6 frames, 13 with 12;
    #: both found 222 of 250 with smoke.)
    smoke_map_min_strength: float = 0.70
    smoke_map_strength_frames: int = 6
    #: Smoke that no box owns (:mod:`mlcore.smoke_unowned`): the strength it needs, its regions
    #: joined over time.  0: it is never looked for.  There is no window and no puff way, and
    #: ``smoke_map_strength_frames`` is the number at three sampled frames a second: at more it
    #: grows with them (:func:`mlcore.tracking.frames_per_third`), and with the stride like a vehicle's.
    smoke_map_unowned_min_strength: float = 0.70
    #: The same two where the motion reader corrects the map (``smoke_motion``).  A corrected map is
    #: surer of what it shows, so these take the place of ``smoke_map_min_strength`` and
    #: ``smoke_map_unowned_min_strength`` in such a run, and only there.  They were chosen with the
    #: reader's file, and another one (``SMOKE_MOTION_SHA256``) needs others.
    smoke_motion_min_strength: float = 0.84
    smoke_motion_unowned_min_strength: float = 0.87
    #: Smoke whose owner changes from frame to frame: behind the motion reader only, and only in a video in
    #: which nothing else raised an alarm, the regions of the map are joined over time whoever owns them, and
    #: what has this strength is reported like smoke without a vehicle, with its hits and run
    #: (:mod:`mlcore.smoke_unowned`).  Moved by ``mask_threshold`` like the two above.  0: off.  Chosen with
    #: the reader's file as those two were: another one needs another line.
    smoke_motion_any_owner_min_strength: float = 0.95
    #: Whether it counts on every frame, or only on frames without a vehicle in view.
    smoke_map_unowned_every_frame: bool = True
    #: One owner for one plume (:mod:`mlcore.plumes`): regions that touching patches of at least
    #: this P(smoke) connect are one plume, and only the vehicle it belongs to is listed with
    #: smoke.  0: every vehicle that some of the smoke was given to is.
    smoke_map_part_threshold: float = 0.1
    # Photos, and videos with a single sampled frame: one look decides, so a region needs
    # the confirm threshold by itself and no persistence rule follows.  Values of their own.
    smoke_map_photo_region_threshold: float = 0.2
    smoke_map_photo_min_blocks: int = 2
    smoke_map_photo_score: str = "top5"
    smoke_map_photo_confirm_threshold: float = 0.50
    #: Smoke in a photo whose vehicle was not found: when no vehicle and no helper box has
    #: smoke, the regions that belong to no box count from this strength on, together as one
    #: finding of the type ``UNIDENTIFIED_VEHICLE_TYPE``.  Higher than the threshold above,
    #: because no vehicle supports it.  0: never.
    smoke_map_photo_unowned_threshold: float = 0.60

    # -- fallback for videos: DB-Net regions confirmed by SmokeUNet ---------- #
    # Selected and measured on the real-footage evaluation protocol (112 tuning
    # items from 52 scenes, scored leave-one-scene-out; a frozen 17-item final
    # test).  Every value below was chosen leave-one-scene-out on the tuning pool
    # with a rule fixed in advance (one clean false alarm counts as much as one
    # missed plume); evidence reviewed on raw/outlined crops and re-checked blind.
    # As shipped (videos this path, still photos the exhaust-ROI path), against
    # the exhaust-ROI SmokeUNet path for everything: tuning pool, smoky clips
    # caught with the evidence on the plume 28/64 (stride 1) and 27/64 (stride 2)
    # vs 19/64; clean false alarms 3/44 and 5/44 vs 8/44.  Final test (scored
    # once): catches 1/3 for all; clean false alarms 3/14 and 1/14 vs 4/14.
    # Backend README, "Fallback for videos: DB-Net regions confirmed by SmokeUNet".
    # Single still images always use the shipped path: the evidence here is
    # multi-frame confirmation, and it has no validation on stills.
    #: DB-Net checkpoint (sha256-pinned, see ``DBNET_SHA256``).  ``ASG_DBNET_WEIGHTS`` overrides.
    dbnet_weights: str = str(DBNET_WEIGHTS)
    #: Run DB-Net on every ``N``-th sampled frame.  ``"auto"``: every frame on a
    #: GPU (mps/cuda), every other frame on CPU, where the skipped frame carries
    #: the previous frame's confirmed regions over (IoU >= ``cver_carry_iou``) --
    #: keeps CPU video >= 5 processed frames/s.  ``ASG_DBNET_STRIDE`` overrides.
    dbnet_stride: str = "auto"
    #: DB-Net block probability at or above which a 16x16 block is smoke.
    cver_block_threshold: float = 0.4
    #: Smallest 8-connected smoke region considered, in blocks.
    cver_min_blocks: int = 2
    #: Region-to-vehicle distance limit, px at 960x540 (scaled by sqrt(frame area)).
    cver_match_distance_px: float = 150.0
    #: A region within this many box heights above a box, overlapping it
    #: horizontally (box widened by ``cver_above_side`` x width each side), goes
    #: to that vehicle -- a stack plume rising clear of the cab.
    cver_above_rise: float = 1.0
    cver_above_side: float = 0.25
    #: SmokeUNet confirmation: pixels inside the region with probability >=
    #: ``cver_confirm_min_prob`` (at least ``cver_confirm_min_pixels``).  Stricter
    #: settings were in the grid and cost recall without removing false alarms.
    #: A run with helper boxes uses ``smoke_helper_confirm_min_prob`` instead.
    cver_confirm_min_pixels: int = 1
    cver_confirm_min_prob: float = 0.5
    #: IoU for carrying a confirmed region onto a skipped frame (stride 2).
    cver_carry_iou: float = 0.3
    #: Helper boxes (mlcore.smoke_helpers), with the smoke map and on the DB-Net path:
    #: vehicle boxes from ``smoke_helper_min_conf`` up to ``conf_threshold`` take part in
    #: the smoke step alone, and reach the result only when confirmed as smoking.
    #: ``"auto"``: with the smoke map on every device; on the DB-Net path on an Apple GPU
    #: (mps) only, not on cuda and CPU, which its final test did not cover.  ``"on"`` /
    #: ``"off"`` (or true / false) replaces that rule.
    #: ``ASG_SMOKE_HELPER_BOXES`` overrides.  The DB-Net path has none above a
    #: ``conf_threshold`` of 0.35 (``smoke_helpers.MAX_VEHICLE_THRESHOLD``): a stricter one
    #: would turn the boxes it leaves out into helper boxes and bring their alarms back.
    #: The final test of the DB-Net path, scored once, on mps, with the threshold below:
    #: 113 of 145 smoky clips caught, 105 without helper boxes; a false alarm on 30 of 141
    #: clean clips both ways.  Backend README, "Helper boxes".
    smoke_helper_boxes: str = "auto"
    smoke_helper_min_conf: float = 0.15
    #: DB-Net path only: takes the place of ``cver_confirm_min_prob``, for every region,
    #: in a run with helper boxes.  The two were tested together, not one by one.
    smoke_helper_confirm_min_prob: float = 0.70

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "MLConfig":
        """Build an :class:`MLConfig` from a mapping, ignoring unknown keys.

        Values are coerced to the declared field types where that is safe, so a
        settings dict sourced from JSON/env strings still produces a usable
        config.  A value that cannot be coerced is dropped with a warning
        rather than raising.
        """
        if not d:
            return cls()

        known = {f.name: f for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in d.items():
            field_def = known.get(key)
            if field_def is None:
                continue
            try:
                kwargs[key] = _coerce(field_def.name, field_def.type, value)
            except (TypeError, ValueError):
                logger.warning("Ignoring MLConfig key %r with uncoercible value %r.", key, value)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable copy of this config."""
        return asdict(self)

    # -- derived ----------------------------------------------------------- #

    def moved_by_sensitivity(self, strength: float) -> float:
        """*strength*, a threshold of the smoke map, moved by ``mask_threshold``: higher is stricter.

        Their logits are added.  So 0.5 changes nothing, and 0.25 and 0.75 make 0.44 and 0.88 of
        0.70: the same step for every threshold, in the unit the map is trained in.  0 means "not
        asked" and stays 0.
        """
        if strength <= 0 or self.mask_threshold == 0.5:
            return strength
        odds = strength / (1 - strength) * self.mask_threshold / (1 - self.mask_threshold)
        return odds / (1 + odds)

    def smoke_map_lines(self, corrected: bool) -> tuple[float, float]:
        """The strength that smoke needs over a video, of a vehicle and without one, on the map
        as it is or *corrected* by the motion reader."""
        owned, unowned = ((self.smoke_motion_min_strength, self.smoke_motion_unowned_min_strength) if corrected
                          else (self.smoke_map_min_strength, self.smoke_map_unowned_min_strength))
        return self.moved_by_sensitivity(owned), self.moved_by_sensitivity(unowned)

    def smoke_map_regions(self, one_frame: bool) -> SmokeMapRegions:
        """What makes a region of the smoke map in a photo (*one_frame*) or a video."""
        if one_frame:
            return SmokeMapRegions(self.smoke_map_photo_region_threshold, self.smoke_map_photo_min_blocks,
                                   self.smoke_map_photo_score,
                                   self.moved_by_sensitivity(self.smoke_map_photo_confirm_threshold),
                                   self.moved_by_sensitivity(self.smoke_map_photo_unowned_threshold))
        return SmokeMapRegions(self.smoke_map_region_threshold, self.smoke_map_min_blocks,
                               self.smoke_map_score, self.smoke_map_confirm_threshold)

    def torch_device(self) -> torch.device:
        """Resolve :attr:`device` into a concrete :class:`torch.device`."""
        return get_device(self.device)

    def resolved_device_string(self) -> str:
        """Short device name (``"mps"``, ``"cpu"``, ``"cuda:0"``)."""
        return device_string(self.torch_device())

    def validate(self) -> "MLConfig":
        """Clamp nonsensical values into a usable range and return ``self``."""
        self.conf_threshold = float(min(max(self.conf_threshold, 0.01), 0.99))
        self.mask_threshold = float(min(max(self.mask_threshold, 0.01), 0.99))
        self.frame_sample_rate = max(1, int(self.frame_sample_rate))
        self.max_frames = max(1, int(self.max_frames))
        self.max_video_seconds = max(1, int(self.max_video_seconds))
        self.input_size = max(64, int(self.input_size) // 32 * 32)
        lo = float(min(max(self.severity_low_max, 0.01), 0.98))
        mo = float(min(max(self.severity_moderate_max, lo + 0.01), 0.99))
        self.severity_low_max, self.severity_moderate_max = lo, mo
        self.plate_confidence_threshold = float(min(max(
            self.plate_confidence_threshold, PLATE_CONFIDENCE_MIN), PLATE_CONFIDENCE_MAX))
        self.plate_det_conf = float(min(max(self.plate_det_conf, 0.01), 0.99))
        self.plate_crops_per_track = min(max(1, int(self.plate_crops_per_track)),
                                         PLATE_CROPS_PER_TRACK_MAX)
        env_source = os.environ.get("ASG_SMOKE_SOURCE", "").strip().lower()
        if env_source in SMOKE_SOURCES:
            self.smoke_source = env_source
        self.smoke_source = str(self.smoke_source or "").strip().lower()
        if self.smoke_source not in SMOKE_SOURCES:
            logger.warning("Unknown smoke_source %r; using %r.", self.smoke_source, SMOKE_SOURCE_MAP)
            self.smoke_source = SMOKE_SOURCE_MAP
        self.smoke_map_backbone = str(self.smoke_map_backbone or SMOKE_MAP_BACKBONE)
        self.smoke_map_head = str(self.smoke_map_head or SMOKE_MAP_HEAD)
        self.smoke_motion_weights = str(self.smoke_motion_weights or SMOKE_MOTION_WEIGHTS)
        env_stride = os.environ.get("ASG_SMOKE_MAP_STRIDE", "").strip().lower()
        self.smoke_map_stride = _stride(env_stride if env_stride in {"auto", "1", "2"} else self.smoke_map_stride)
        for name, least in (("smoke_map_region_threshold", 0.01), ("smoke_map_photo_region_threshold", 0.01),
                            ("smoke_map_confirm_threshold", 0.0), ("smoke_map_photo_confirm_threshold", 0.0),
                            ("smoke_map_photo_unowned_threshold", 0.0), ("smoke_map_min_strength", 0.0),
                            ("smoke_map_unowned_min_strength", 0.0), ("smoke_motion_min_strength", 0.0),
                            ("smoke_motion_unowned_min_strength", 0.0), ("smoke_motion_min_map", 0.0),
                            ("smoke_motion_any_owner_min_strength", 0.0),
                            ("smoke_map_part_threshold", 0.0)):
            setattr(self, name, float(min(max(getattr(self, name), least), 0.999)))
        # Above the region threshold a region would be in no part, and the motion reader would not see its map.
        self.smoke_map_part_threshold = min(self.smoke_map_part_threshold, self.smoke_map_region_threshold)
        self.smoke_motion_min_map = min(self.smoke_motion_min_map, self.smoke_map_region_threshold)
        if self.smoke_map_yolo_weights is None:
            default = self.yolo_weights == str(DEFAULT_YOLO_WEIGHTS)
            self.smoke_map_yolo_weights = str(SMOKE_MAP_YOLO_WEIGHTS) if default else ""
        if self.smoke_map_second_weights is None:
            self.smoke_map_second_weights = str(SMOKE_MAP_SECOND_WEIGHTS)
        self.smoke_map_second_conf = float(min(max(self.smoke_map_second_conf, 0.01), 0.99))
        for name in ("smoke_map_min_blocks", "smoke_map_photo_min_blocks", "smoke_map_min_hits",
                     "smoke_map_min_run", "smoke_map_strength_frames"):
            setattr(self, name, max(1, int(getattr(self, name))))
        for name in ("smoke_map_score", "smoke_map_photo_score"):
            score = str(getattr(self, name) or "").strip().lower()
            if score not in SMOKE_MAP_SCORES:
                logger.warning("Unknown %s %r; using %r.", name, score, getattr(MLConfig, name))
                score = getattr(MLConfig, name)
            setattr(self, name, score)
        self.smoke_map_min_fraction = float(min(max(self.smoke_map_min_fraction, 0.0), 1.0))
        self.smoke_map_window_rows = max(0, int(self.smoke_map_window_rows))
        self.smoke_map_puff_hits = max(0, int(self.smoke_map_puff_hits))
        self.smoke_map_puff_run = max(1, int(self.smoke_map_puff_run))
        self.dbnet_weights = (os.environ.get("ASG_DBNET_WEIGHTS", "").strip()
                              or (str(self.dbnet_weights) if self.dbnet_weights else str(DBNET_WEIGHTS)))
        self.dbnet_stride = _stride(os.environ.get("ASG_DBNET_STRIDE", "").strip() or self.dbnet_stride)
        self.cver_block_threshold = float(min(max(self.cver_block_threshold, 0.01), 0.99))
        self.cver_min_blocks = max(1, int(self.cver_min_blocks))
        self.cver_match_distance_px = max(0.0, float(self.cver_match_distance_px))
        self.cver_above_rise = max(0.0, float(self.cver_above_rise))
        self.cver_above_side = max(0.0, float(self.cver_above_side))
        self.cver_confirm_min_pixels = max(1, int(self.cver_confirm_min_pixels))
        self.cver_confirm_min_prob = float(min(max(self.cver_confirm_min_prob, 0.01), 0.99))
        self.cver_carry_iou = float(min(max(self.cver_carry_iou, 0.0), 1.0))
        env_helpers = os.environ.get("ASG_SMOKE_HELPER_BOXES", "").strip()
        if env_helpers and not _auto_on_off(env_helpers):
            logger.warning("Ignoring ASG_SMOKE_HELPER_BOXES=%r: not auto, on or off.", env_helpers)
            env_helpers = ""
        helper_boxes = env_helpers or self.smoke_helper_boxes
        self.smoke_helper_boxes = _auto_on_off(helper_boxes)
        if not self.smoke_helper_boxes:
            logger.warning("Unknown smoke_helper_boxes %r; using 'auto'.", helper_boxes)
            self.smoke_helper_boxes = "auto"
        env_extras = os.environ.get("ASG_SMOKE_EXTRAS_ON_CPU", "").strip().lower()
        if env_extras in _TRUTHY | _FALSEY:
            self.smoke_extras_on_cpu = env_extras in _TRUTHY
        elif env_extras:
            logger.warning("Ignoring ASG_SMOKE_EXTRAS_ON_CPU=%r: not true or false.", env_extras)
        self.smoke_helper_min_conf = float(min(max(self.smoke_helper_min_conf, 0.01), self.conf_threshold))
        self.smoke_helper_confirm_min_prob = float(min(max(self.smoke_helper_confirm_min_prob, 0.01), 0.99))
        return self


_TRUTHY = {"1", "true", "yes", "on", "t", "y"}
_FALSEY = {"0", "false", "no", "off", "f", "n"}


def _stride(value: Any) -> str:
    """``"1"``, ``"2"`` or, for anything else, ``"auto"``."""
    text = str(value).strip().lower()
    return text if text in {"1", "2"} else "auto"


def _auto_on_off(value: Any) -> str:
    """``"auto"``, ``"on"`` or ``"off"`` for a switch that may also be given as true / false; ``""``: neither."""
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return "on"
    if text in _FALSEY:
        return "off"
    return "auto" if text == "auto" else ""


def _coerce(name: str, declared: Any, value: Any) -> Any:
    """Best-effort coercion of *value* to the type declared for a dataclass field."""
    # ``from __future__ import annotations`` makes field types strings.
    hint = declared if isinstance(declared, str) else getattr(declared, "__name__", str(declared))

    if "bool" in hint:
        if isinstance(value, str):
            low = value.strip().lower()
            if low in _TRUTHY:
                return True
            if low in _FALSEY:
                return False
            raise ValueError(value)
        return bool(value)
    if "int" in hint and "float" not in hint:
        return int(value)
    if "float" in hint:
        return float(value)
    if "str" in hint:
        if value is None:
            if "None" in hint:
                return None
            raise ValueError(f"{name} may not be None")
        return str(value)
    return value
