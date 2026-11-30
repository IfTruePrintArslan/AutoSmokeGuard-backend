"""Number-plate detector: open-image-models' YOLOv9-t "end2end" ONNX model.

Pre- and post-processing mirror open-image-models 0.6.0
(``detection/core/yolo_v9/{preprocess,postprocess}.py``) step for step, and
``tests/test_plate_runtime.py`` pins the result to that library's output:

* letterbox to the model's square input -- scale by the limiting side, linear
  resize, pad evenly with grey 114;
* BGR -> RGB, HWC -> CHW, ``/ 255`` as float32, batch of one;
* the exported graph already runs NMS ("end2end") and returns rows
  ``[batch, x1, y1, x2, y2, class, score]`` in letterboxed pixels, which are
  mapped back to the input image (truncated to int like the reference, then
  clipped to the image -- the one addition, so callers can slice crops).
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .runtime import create_session

PAD_VALUE = 114

Box = tuple[int, int, int, int, float]


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize *image* into a ``size`` x ``size`` canvas keeping its aspect ratio.

    Returns the canvas, the scale applied and the ``(dw, dh)`` padding added
    on each side (the reference's ``letterbox`` with ``scaleup=True``).
    """
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w = max(1, int(round(width * ratio)))
    new_h = max(1, int(round(height * ratio)))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    if (width, height) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT,
                               value=(PAD_VALUE, PAD_VALUE, PAD_VALUE))
    return image, ratio, (dw, dh)


def decode_detections(predictions: np.ndarray, *, ratio: float, pad: tuple[float, float],
                      image_hw: tuple[int, int], conf: float) -> list[Box]:
    """End2end rows -> ``(x1, y1, x2, y2, score)`` in input pixels, best first."""
    rows = np.asarray(predictions, dtype=np.float32)
    if rows.ndim == 3:
        rows = rows[0]
    rows = rows.reshape(-1, 7)
    rows = rows[rows[:, 6] >= np.float32(conf)]
    if not len(rows):
        return []
    # float32 arithmetic and truncation towards zero, exactly as the reference.
    xy = rows[:, 1:5].copy()
    xy[:, [0, 2]] = (xy[:, [0, 2]] - np.float32(pad[0])) / np.float32(ratio)
    xy[:, [1, 3]] = (xy[:, [1, 3]] - np.float32(pad[1])) / np.float32(ratio)
    xy = xy.astype(np.int64)
    height, width = image_hw
    xy[:, [0, 2]] = xy[:, [0, 2]].clip(0, width)
    xy[:, [1, 3]] = xy[:, [1, 3]].clip(0, height)

    boxes = [
        (int(x1), int(y1), int(x2), int(y2), float(score))
        for (x1, y1, x2, y2), score in zip(xy, rows[:, 6])
        if x2 > x1 and y2 > y1
    ]
    boxes.sort(key=lambda box: box[4], reverse=True)
    return boxes


def as_bgr(image: np.ndarray) -> np.ndarray | None:
    """3-channel uint8 view of *image*; ``None`` for an empty crop."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"expected a numpy image, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image, got {image.dtype}")
    if image.size == 0:
        return None
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"unsupported image shape {image.shape}")


class PlateDetector:
    """Finds number plates in a BGR image (a vehicle crop or a whole frame).

    The ONNX session is created on first use, once; ``detect`` is safe to
    call from several threads.
    """

    def __init__(self, model_path: Path, conf_threshold: float = 0.40) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self._session = None
        self._input_name = ""
        self._output_name = ""
        self._size = 0
        self._lock = threading.Lock()

    def _ensure_session(self):
        if self._session is None:
            with self._lock:
                if self._session is None:
                    session = create_session(self.model_path)
                    inp = session.get_inputs()[0]
                    shape = list(inp.shape)
                    if (len(shape) != 4 or shape[1] != 3 or not isinstance(shape[2], int)
                            or shape[2] != shape[3]):
                        raise ValueError(f"unexpected plate detector input shape {shape}")
                    self._input_name = inp.name
                    self._output_name = session.get_outputs()[0].name
                    self._size = int(shape[2])
                    self._session = session
        return self._session

    def detect(self, image_bgr: np.ndarray) -> list[Box]:
        """Plate boxes ``(x1, y1, x2, y2, score)`` in *image_bgr* pixels, best first."""
        image = as_bgr(image_bgr)
        if image is None:
            return []
        session = self._ensure_session()
        canvas, ratio, pad = letterbox(image, self._size)
        chw = canvas.transpose(2, 0, 1)[::-1]                    # HWC BGR -> CHW RGB
        tensor = np.ascontiguousarray((chw / 255.0).astype(np.float32))[None]
        (predictions,) = session.run([self._output_name], {self._input_name: tensor})
        return decode_detections(predictions, ratio=ratio, pad=pad,
                                 image_hw=image.shape[:2], conf=self.conf_threshold)
