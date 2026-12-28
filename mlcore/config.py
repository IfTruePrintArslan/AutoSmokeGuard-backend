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
from typing import Any, Mapping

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

#: Smoke sources (``MLConfig.smoke_source``).
SMOKE_SOURCE_CVER = "cver"   # videos: DB-Net regions confirmed by SmokeUNet; stills: shipped path
SMOKE_SOURCE_UNET = "unet"   # shipped path for everything
SMOKE_SOURCES = frozenset({SMOKE_SOURCE_CVER, SMOKE_SOURCE_UNET})

SAMPLE_MEDIA_DIR: Path = BACKEND_ROOT / "sample_media"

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


# --------------------------------------------------------------------------- #
# MLConfig
# --------------------------------------------------------------------------- #

@dataclass
class MLConfig:
    """Tunable knobs for the whole analysis pipeline.

    Every field is a plain scalar or string so the Django settings layer can
    persist and pass these around without adapters.  Use :meth:`from_dict` to
    build one from an untrusted mapping -- unknown keys are ignored on purpose
    so the web layer can hand its settings dict straight through.
    """

    #: Path to Ultralytics COCO detection weights.
    yolo_weights: str = str(DEFAULT_YOLO_WEIGHTS)
    #: Path to the trained :class:`~mlcore.model.SmokeUNet` checkpoint.
    segmenter_weights: str = str(DEFAULT_SEGMENTER_WEIGHTS)
    #: ``None``/``"auto"`` means auto-select; otherwise ``"cuda"``/``"mps"``/``"cpu"``.
    device: str | None = None
    #: Minimum YOLO confidence for a vehicle detection to be kept.
    conf_threshold: float = 0.35
    #: Probability threshold applied to the segmenter's sigmoid output.
    mask_threshold: float = 0.5
    #: Process every Nth video frame.
    frame_sample_rate: int = 5
    #: Hard cap on the number of *processed* frames for one video.
    max_frames: int = 300
    #: Hard cap on how much wall-clock video we will read.
    max_video_seconds: int = 300
    #: Severity score (``intensity.severity_score``) at or below this is ``"low"``.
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

    # -- video smoke source: DB-Net regions confirmed by SmokeUNet ---------- #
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
    # Backend README, "Video smoke: DB-Net regions confirmed by SmokeUNet".
    # Single still images always use the shipped path: the evidence here is
    # multi-frame confirmation, and it has no validation on stills.
    #: ``"cver"`` (videos use DB-Net + SmokeUNet confirmation) or ``"unet"``
    #: (shipped path for everything).  ``ASG_SMOKE_SOURCE`` overrides.
    smoke_source: str = SMOKE_SOURCE_CVER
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
    #: Helper boxes (mlcore.smoke_helpers), videos on the DB-Net path only: vehicle
    #: boxes from ``smoke_helper_min_conf`` up to ``conf_threshold`` take part in the
    #: smoke step alone, and reach the result only when confirmed as smoking.
    #: ``"auto"``: on for an Apple GPU (mps), off for cuda and CPU, which the final test
    #: did not cover; ``"on"`` / ``"off"`` (or true / false) replaces that device rule.
    #: ``ASG_SMOKE_HELPER_BOXES`` overrides.  Off above a ``conf_threshold`` of 0.35
    #: (``smoke_helpers.MAX_VEHICLE_THRESHOLD``): a stricter one would turn the boxes it
    #: leaves out into helper boxes and bring their alarms back.
    #: The final test, scored once, on mps, with the threshold below: 113 of 145 smoky
    #: clips caught, 105 without helper boxes; a false alarm on 30 of 141 clean clips
    #: both ways.  Backend README, "Helper boxes".
    smoke_helper_boxes: str = "auto"
    smoke_helper_min_conf: float = 0.15
    #: Takes the place of ``cver_confirm_min_prob``, for every region, in a run with
    #: helper boxes.  The two were tested together, not one by one.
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
            logger.warning("Unknown smoke_source %r; using %r.", self.smoke_source, SMOKE_SOURCE_CVER)
            self.smoke_source = SMOKE_SOURCE_CVER
        self.dbnet_weights = (os.environ.get("ASG_DBNET_WEIGHTS", "").strip()
                              or (str(self.dbnet_weights) if self.dbnet_weights else str(DBNET_WEIGHTS)))
        self.dbnet_stride = (os.environ.get("ASG_DBNET_STRIDE", "").strip() or str(self.dbnet_stride)).lower()
        if self.dbnet_stride not in {"auto", "1", "2"}:
            self.dbnet_stride = "auto"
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
        self.smoke_helper_min_conf = float(min(max(self.smoke_helper_min_conf, 0.01), self.conf_threshold))
        self.smoke_helper_confirm_min_prob = float(min(max(self.smoke_helper_confirm_min_prob, 0.01), 0.99))
        return self


_TRUTHY = {"1", "true", "yes", "on", "t", "y"}
_FALSEY = {"0", "false", "no", "off", "f", "n"}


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
