"""Vehicle detection built on an Ultralytics YOLO COCO model.

The detector is deliberately forgiving: a missing or corrupt weights file
degrades to "no detections" with a loud log line rather than taking the whole
request down.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_YOLO_WEIGHTS, SMOKE_MAP_SECOND_SHA256, MLConfig, device_string, get_device
from .smoke_helpers import HELPER_VEHICLE_TYPE, MAX_VEHICLE_THRESHOLD
from .tracking import iou
from .weights import PinnedFile

logger = logging.getLogger("asg.ml")

#: COCO class id -> the label the product uses.
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

#: Objects365 class name (lower case) -> the label the product uses; no other class is asked for.
#: ``vehicle``: a vehicle of a type the product has no name for, or one whose class is a guess (the
#: model calls an old bulldozer a "train").
SECOND_VEHICLE_CLASSES: dict[str, str] = {
    **dict.fromkeys(("car", "suv", "van", "sports car", "race car", "ambulance"), "car"),
    **dict.fromkeys(("truck", "pickup truck", "fire truck"), "truck"),
    "bus": "bus",
    "motorcycle": "motorcycle",
    **dict.fromkeys(("machinery vehicle", "crane", "train", "tricycle", "rickshaw"), HELPER_VEHICLE_TYPE),
}
#: The second detector's input size.
SECOND_IMGSZ = 640
#: Sampled frames without a vehicle of its own after which the second detector is no longer asked
#: for that reason (``mlcore.pipeline._FrameAnalyzer._ask_source``).  Its boxes of the frame before
#: that serve once more count like new ones.
SECOND_FOLLOW_FRAMES = 2
#: Looks in a row that added no vehicle after which the second detector pauses (same place): as a rule the first one
#: has all the vehicles of the video then.
SECOND_EMPTY_LOOKS = 4
#: Sampled frames that it leaves out after each look while it pauses.  A look that adds a vehicle ends that.
SECOND_PAUSE_FRAMES = 3

#: A helper box overlapping a kept box this much is the same vehicle (any class).
HELPER_DUPLICATE_IOU = 0.5
#: So is one of two boxes that lies inside the other: this share of the smaller box is
#: in the larger.  Set by geometry, not tuned.  A box on a part of a vehicle lies
#: inside the vehicle's box up to detector jitter; 5 % of each side leaves 0.95 ** 2 =
#: 0.90.  A small vehicle *in front of* a large one is closer to the camera, so it
#: meets the ground lower in the image and sticks out below the larger box: by
#: (camera height / its height) x (1 - its distance / the other's distance) of its
#: own height, 30 % for a car 14 m away before a lorry 20 m away, camera at roof
#: height.  A vehicle wholly inside another's box cannot be told from a part of it.
HELPER_CONTAINED_SHARE = 0.9

#: Fraction of the vehicle box height, measured from the bottom, that can
#: plausibly contain a tailpipe.
EXHAUST_BAND_FRACTION = 0.45
#: How far the exhaust ROI is grown sideways, as a fraction of vehicle width.
EXHAUST_SIDE_EXPANSION = 0.30
#: How far the exhaust ROI is grown downward, as a fraction of the band height.
#: REVERTED from 1.00 to 0.30 (see measurement notes below). On the annotated
#: PoVSSeg test set (150 images, 138 with YOLO detections), raising to 1.00
#: improved median smoke coverage from 27.1% to 94.9% and density (coverage /
#: ROI area) from 4.29 to 10.25, both peaking at 1.00 across the range 0.30-1.50.
#: An upward-expansion term was measured and rejected: 81-93% of annotated smoke
#: lies below the vehicle box, trucks/buses show less above the roofline than
#: cars, and this is a ground-level plume, not a roof stack.
#:
#: BLOCKER: The PoVSSeg test set contains only images with smoke present, so it
#: cannot measure false positives. When 1.00 was applied to the live pipeline on
#: clean vehicles, sample_car_clean.mp4 regressed from 0/49 to 24/49 false smoke
#: detections (0% to 49%, against a 10% tolerance), failing selftest.
#: sample_truck_smoking.mp4 also fell from 29 confirmed regions to 23. The root
#: cause is segmenter precision (~0.15 on small plumes): a larger crop mostly adds
#: road surface for the model to over-paint. Re-apply 1.00 only after segmenter
#: precision is fixed, and re-measure false positives on clean vehicles at the
#: same time (not coverage alone).
EXHAUST_DOWN_EXPANSION = 0.30

# Ultralytics is slow to construct and holds GPU state, so one instance per
# weights path is shared process-wide.  Guarded because Django workers are
# threaded.
_MODEL_CACHE: dict[str, Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _load_yolo(weights: str, device: str) -> Any | None:
    """Load (or fetch from cache) an Ultralytics model for *weights*.

    Returns ``None`` when the weights are missing or unreadable.
    """
    key = f"{os.path.abspath(weights)}|{device}"
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        path = Path(weights)
        if not path.is_file():
            logger.error("YOLO weights not found at %s -- detection disabled.", path)
            _MODEL_CACHE[key] = None
            return None

        try:
            # Imported lazily: ultralytics pulls in torchvision and is not free.
            os.environ.setdefault("YOLO_VERBOSE", "0")
            from ultralytics import YOLO  # noqa: PLC0415

            model = YOLO(str(path))
            model.to(device)
        except Exception as exc:  # noqa: BLE001 - never let a bad file kill a request
            logger.error("Failed to load YOLO weights %s: %s", path, exc)
            _MODEL_CACHE[key] = None
            return None

        logger.info("Loaded YOLO weights %s on %s.", path.name, device)
        _MODEL_CACHE[key] = model
        return model


def clear_model_cache() -> None:
    """Drop every cached YOLO model (used by tests and by hot-reload paths)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def _same_vehicle(a: dict[str, int], b: dict[str, int]) -> bool:
    """Whether two boxes are one vehicle: a large overlap, or one box inside the other."""
    if iou(a, b) >= HELPER_DUPLICATE_IOU:
        return True
    w = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    h = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    smaller = min(a["w"] * a["h"], b["w"] * b["h"])
    return w > 0 and h > 0 and w * h >= HELPER_CONTAINED_SHARE * smaller


class VehicleDetector:
    """Thin wrapper around Ultralytics YOLO restricted to COCO vehicle classes."""

    def __init__(self, config: MLConfig | None = None) -> None:
        """Create a detector.

        Args:
            config: Pipeline configuration.  Defaults to :class:`MLConfig`
                defaults (bundled ``yolo11n.pt``, auto device).
        """
        self.config = config or MLConfig()
        self.weights = str(self.config.yolo_weights or DEFAULT_YOLO_WEIGHTS)
        self.device = device_string(get_device(self.config.device))
        self._model: Any | None = None
        self._loaded = False
        #: Frames it was asked about, and those on which the model gave no answer.
        self.asked = 0
        self.failed = 0

    # -- model lifecycle --------------------------------------------------- #

    @property
    def available(self) -> bool:
        """``True`` when weights loaded successfully and detection can run."""
        return self._ensure_model() is not None

    def _ensure_model(self) -> Any | None:
        if not self._loaded:
            self._model = _load_yolo(self.weights, self.device)
            self._loaded = True
        return self._model

    def warmup(self, size: int = 640) -> bool:
        """Run one throwaway inference so the first real call is not slow.

        Returns:
            ``True`` if the warmup inference completed.
        """
        model = self._ensure_model()
        if model is None:
            return False
        try:
            blank = np.zeros((size, size, 3), dtype=np.uint8)
            model.predict(blank, verbose=False, device=self.device, conf=0.99)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("YOLO warmup failed: %s", exc)
            return False

    # -- inference --------------------------------------------------------- #

    def detect(self, frame_bgr: np.ndarray, conf: float | None = None) -> list[dict[str, Any]]:
        """Detect vehicles in a single BGR frame.

        Args:
            frame_bgr: ``(H, W, 3)`` BGR ``uint8`` array.
            conf: Confidence floor; defaults to ``config.conf_threshold``.

        Returns:
            A list of ``{'bbox': {'x','y','w','h'}, 'vehicle_type': str,
            'confidence': float}`` sorted by descending confidence.  Empty when
            the model is unavailable or nothing matched -- this method never
            raises.
        """
        return [d for _score, d in self._scored(frame_bgr, conf)]

    def detect_with_helpers(
        self, frame_bgr: np.ndarray, helper_conf: float
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """``(detections, helpers)`` from one forward pass.

        ``detections`` is what :meth:`detect` returns.  ``helpers`` are the boxes
        from *helper_conf* up to ``config.conf_threshold``, without those that are the
        same vehicle as a detection or a more confident helper (:func:`_same_vehicle`).
        """
        threshold = float(self.config.conf_threshold)
        scored = self._scored(frame_bgr, min(float(helper_conf), threshold))
        # The raw score decides: 0.34998 is reported as 0.35 but is no detection.
        detections = [d for score, d in scored if score >= threshold]
        helpers: list[dict[str, Any]] = []
        for score, d in scored:
            if score < threshold and not any(_same_vehicle(d["bbox"], k["bbox"]) for k in detections + helpers):
                helpers.append(d)
        return detections, helpers

    def _scored(self, frame_bgr: np.ndarray, conf: float | None) -> list[tuple[float, dict[str, Any]]]:
        """``[(raw score, detection)]`` by descending (rounded) confidence; see :meth:`detect`."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        self.asked += 1
        model = self._ensure_model()
        if model is None:
            self.failed += 1
            return []

        threshold = float(self.config.conf_threshold if conf is None else conf)
        classes, options = self._classes()
        try:
            results = model.predict(
                frame_bgr,
                verbose=False,
                device=self.device,
                conf=threshold,
                classes=sorted(classes),
                **options,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("YOLO inference failed on a frame: %s", exc)
            self.failed += 1
            return []

        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        try:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
            confs = boxes.conf.detach().cpu().numpy().astype(float)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read YOLO boxes: %s", exc)
            self.failed += 1
            return []

        frame_h, frame_w = frame_bgr.shape[:2]
        scored: list[tuple[float, dict[str, Any]]] = []
        for (x1, y1, x2, y2), cls_id, score in zip(xyxy, cls_ids, confs):
            label = classes.get(int(cls_id))
            if label is None or score < threshold:
                continue
            x = int(max(0, min(round(float(x1)), frame_w - 1)))
            y = int(max(0, min(round(float(y1)), frame_h - 1)))
            w = int(max(1, min(round(float(x2)) - x, frame_w - x)))
            h = int(max(1, min(round(float(y2)) - y, frame_h - y)))
            scored.append((
                float(score),
                {
                    "bbox": {"x": x, "y": y, "w": w, "h": h},
                    "vehicle_type": label,
                    "confidence": round(float(score), 4),
                },
            ))

        scored.sort(key=lambda item: item[1]["confidence"], reverse=True)
        return scored

    def _classes(self) -> tuple[dict[int, str], dict[str, Any]]:
        """``({class number: label}, further arguments of predict)``."""
        return COCO_VEHICLE_CLASSES, {}

    # -- geometry ---------------------------------------------------------- #

    @staticmethod
    def exhaust_roi(bbox: dict[str, int], frame_shape: tuple[int, ...]) -> dict[str, int]:
        """Compute the region where exhaust smoke is expected for a vehicle.

        Tailpipes sit low and at the rear of a vehicle, and the plume drifts
        down and outward before dispersing.  The ROI is therefore the bottom
        :data:`EXHAUST_BAND_FRACTION` of the detection box, grown sideways by
        :data:`EXHAUST_SIDE_EXPANSION` of the vehicle width on each side and
        downward by :data:`EXHAUST_DOWN_EXPANSION` of the band height, then
        clamped to the frame.

        Args:
            bbox: Vehicle box as ``{'x','y','w','h'}``.
            frame_shape: The frame's ``.shape`` (``(H, W)`` or ``(H, W, C)``).

        Returns:
            The ROI as ``{'x','y','w','h'}``, guaranteed non-degenerate and
            inside the frame.
        """
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        vx, vy = int(bbox["x"]), int(bbox["y"])
        vw, vh = max(1, int(bbox["w"])), max(1, int(bbox["h"]))

        band_h = max(1, int(round(vh * EXHAUST_BAND_FRACTION)))
        top = vy + vh - band_h

        pad_x = int(round(vw * EXHAUST_SIDE_EXPANSION))
        pad_down = int(round(band_h * EXHAUST_DOWN_EXPANSION))

        x0 = max(0, vx - pad_x)
        y0 = max(0, top)
        x1 = min(frame_w, vx + vw + pad_x)
        y1 = min(frame_h, vy + vh + pad_down)

        # Clamp degenerate results (tiny boxes at the frame edge).
        if x1 <= x0:
            x0, x1 = max(0, min(vx, frame_w - 1)), min(frame_w, max(vx + 1, x0 + 1))
        if y1 <= y0:
            y0, y1 = max(0, min(top, frame_h - 1)), min(frame_h, max(top + 1, y0 + 1))

        return {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)}


class SecondVehicleDetector(VehicleDetector):
    """A YOLO model trained on Objects365, for the vehicles the first detector does not see.

    COCO has no class for a tractor or a machine, and the first detector misses some
    motorcycles seen from close by; their smoke then goes to the neighbour.  What this one
    adds to the first one's detections are vehicles like those.

    :meth:`look` and :meth:`compare` are two steps, because the boxes of one look serve on two
    sampled frames in a row (``mlcore.pipeline._FrameAnalyzer._second_vehicles``).  ``asked`` and
    ``failed`` count the looks alone.
    """

    def __init__(self, config: MLConfig) -> None:
        super().__init__(replace(config, yolo_weights=str(config.smoke_map_second_weights)))
        #: ``{class number: label}``, from the model's own names (:meth:`load`).
        self.classes: dict[int, str] = {}

    def load(self) -> str:
        """Verify and load the weights: ``""``, or why this detector cannot run."""
        path = Path(self.weights)
        usable, reason = PinnedFile("second vehicle detector", path, SMOKE_MAP_SECOND_SHA256,
                                    "fetch it with: python tools/fetch_vehicle_detector.py").status()
        if not usable:
            return reason
        model = self._ensure_model()
        if model is None:
            return f"{path.name} does not load"
        self.classes = {int(number): SECOND_VEHICLE_CLASSES[name.lower()] for number, name in model.names.items()
                        if name.lower() in SECOND_VEHICLE_CLASSES}
        return "" if self.classes else f"{path.name} has none of the vehicle classes"

    def _classes(self) -> tuple[dict[int, str], dict[str, Any]]:
        # Full precision: in half precision, though faster, smoke moved to another vehicle on a practice clip.
        return self.classes, {"imgsz": SECOND_IMGSZ}

    def look(self, frame_bgr: np.ndarray) -> list[tuple[float, dict[str, Any]]] | None:
        """``[(raw score, vehicle)]`` on this picture from ``smoke_map_second_conf`` on, surest first;
        ``None``: the model failed."""
        failed = self.failed
        seen = self._scored(frame_bgr, float(self.config.smoke_map_second_conf))
        return seen if self.failed == failed else None

    def compare(self, seen: list[tuple[float, dict[str, Any]]], known: list[dict[str, Any]],
                helpers: list[dict[str, Any]] = ()) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """``(vehicles, helper boxes)`` of a :meth:`look` beyond *known* and *helpers*, surest first.

        Vehicles are its boxes from ``smoke_map_second_conf`` on, and at a vehicle threshold above
        the default from that threshold on; those under it are helper boxes, as the first
        detector's are.  One vehicle, one box: a box that is the same vehicle
        (:func:`_same_vehicle`) as one of *known* or as a surer one of this model is left out, a
        helper box also when it is the same as one of *helpers*.  New records each time: those of
        a frame are changed further on, and *seen* serves on the next one again.
        """
        conf = float(self.config.smoke_map_second_conf)
        raised = float(self.config.conf_threshold)
        listed_from = max(conf, raised) if raised > MAX_VEHICLE_THRESHOLD else conf
        found: list[dict[str, Any]] = []
        below: list[dict[str, Any]] = []
        for score, d in seen:
            into, others = (found, ()) if score >= listed_from else (below, helpers)
            if not any(_same_vehicle(d["bbox"], k["bbox"]) for k in (*known, *others, *found, *below)):
                into.append({**d, "bbox": dict(d["bbox"])})
        return found, below
