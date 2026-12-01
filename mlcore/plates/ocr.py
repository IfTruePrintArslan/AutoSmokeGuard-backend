"""Number-plate OCR: fast-plate-ocr's ``cct_s_v2_global`` ONNX recogniser.

Everything model-specific comes from the model's own plate config (YAML), so a
fine-tuned ONNX + config can replace the stock pair without code changes.
Processing mirrors fast-plate-ocr 1.1.0 (``LicensePlateRecognizer.run`` and
``core/process.py``), pinned by the golden test in ``tests/test_plate_runtime.py``:

* each BGR plate crop is converted to the config's colour mode (RGB for the
  stock model) and resized straight to ``img_width`` x ``img_height`` -- or
  letterboxed when ``keep_aspect_ratio`` is set;
* the crops go in as one uint8 NHWC batch: the graph rescales pixels itself;
* the ``plate`` output holds per-slot probabilities over the alphabet: the
  text is the argmax of every slot with trailing pad characters removed, and
  each kept character's confidence is its slot's top probability.  The
  model's region head is never fetched.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

from .detector import as_bgr
from .runtime import create_session

Reading = tuple[str, tuple[float, ...]]

INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}
#: Plates per onnxruntime call; keeps one call's memory small on busy videos.
MAX_BATCH = 32


@dataclass(frozen=True)
class PlateConfig:
    """The inference half of a fast-plate-ocr ``plate_config.yaml``."""

    max_plate_slots: int
    alphabet: str
    pad_char: str
    img_height: int
    img_width: int
    keep_aspect_ratio: bool = False
    interpolation: str = "linear"
    image_color_mode: str = "grayscale"
    padding_color: tuple[int, int, int] = (114, 114, 114)

    @property
    def channels(self) -> int:
        return 3 if self.image_color_mode == "rgb" else 1

    @classmethod
    def from_yaml(cls, path: Path) -> "PlateConfig":
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"{Path(path).name}: not a plate config mapping")
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "PlateConfig":
        try:
            pad = data.get("padding_color", (114, 114, 114))
            padding = (int(pad),) * 3 if isinstance(pad, (int, float)) else tuple(int(c) for c in pad)
            cfg = cls(
                max_plate_slots=int(data["max_plate_slots"]),
                alphabet=str(data["alphabet"]),
                pad_char=str(data["pad_char"]),
                img_height=int(data["img_height"]),
                img_width=int(data["img_width"]),
                keep_aspect_ratio=bool(data.get("keep_aspect_ratio", False)),
                interpolation=str(data.get("interpolation", "linear")),
                image_color_mode=str(data.get("image_color_mode", "grayscale")),
                padding_color=padding,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid plate config: {exc!r}") from exc
        problems = []
        if cfg.max_plate_slots < 1:
            problems.append("max_plate_slots must be >= 1")
        if len(cfg.pad_char) != 1 or cfg.pad_char not in cfg.alphabet:
            problems.append("pad_char must be one character of the alphabet")
        if len(set(cfg.alphabet)) != len(cfg.alphabet):
            problems.append("alphabet has repeated characters")
        if cfg.img_height < 1 or cfg.img_width < 1:
            problems.append("img_height and img_width must be >= 1")
        if cfg.interpolation not in INTERPOLATIONS:
            problems.append(f"unknown interpolation {cfg.interpolation!r}")
        if cfg.image_color_mode not in ("rgb", "grayscale"):
            problems.append(f"unknown image_color_mode {cfg.image_color_mode!r}")
        if len(cfg.padding_color) != 3:
            problems.append("padding_color must be one value or three")
        if problems:
            raise ValueError("invalid plate config: " + "; ".join(problems))
        return cfg


def prepare_plate(crop_bgr: np.ndarray, cfg: PlateConfig) -> np.ndarray:
    """One BGR crop -> the model's ``(img_height, img_width, channels)`` uint8 input."""
    if cfg.image_color_mode == "rgb":
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        border: Any = cfg.padding_color
    else:
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        border = cfg.padding_color[0]
    interpolation = INTERPOLATIONS[cfg.interpolation]
    if not cfg.keep_aspect_ratio:
        img = cv2.resize(img, (cfg.img_width, cfg.img_height), interpolation=interpolation)
    else:
        height, width = img.shape[:2]
        ratio = min(cfg.img_height / height, cfg.img_width / width)
        new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        if (width, height) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
        dw, dh = (cfg.img_width - new_w) / 2, (cfg.img_height - new_h) / 2
        img = cv2.copyMakeBorder(img, round(dh - 0.1), round(dh + 0.1), round(dw - 0.1),
                                 round(dw + 0.1), borderType=cv2.BORDER_CONSTANT, value=border)
    if img.ndim == 2:
        img = img[:, :, None]
    return img


def decode_plates(probs: np.ndarray, alphabet: str, pad_char: str) -> list[Reading]:
    """Per-slot probabilities ``(N, slots, len(alphabet))`` -> ``(text, confidences)``."""
    probs = np.asarray(probs)
    probs = probs.reshape(probs.shape[0], -1, len(alphabet))
    indices = probs.argmax(axis=-1)
    confidences = probs.max(axis=-1)
    readings: list[Reading] = []
    for idx_row, conf_row in zip(indices, confidences):
        text = "".join(alphabet[i] for i in idx_row).rstrip(pad_char)
        readings.append((text, tuple(float(c) for c in conf_row[:len(text)])))
    return readings


class PlateOCR:
    """Reads the characters on plate crops.

    The plate config is parsed (and validated) here; the ONNX session is
    created on first use, once, and ``read_many`` is safe to call from
    several threads.
    """

    def __init__(self, model_path: Path, config_path: Path) -> None:
        self.model_path = Path(model_path)
        self.config = PlateConfig.from_yaml(Path(config_path))
        self._session = None
        self._input_name = ""
        self._output_name = ""
        self._lock = threading.Lock()

    def _ensure_session(self):
        if self._session is None:
            with self._lock:
                if self._session is None:
                    session = create_session(self.model_path)
                    self._check_signature(session)
                    self._session = session
        return self._session

    def _check_signature(self, session) -> None:
        """Refuse a model whose tensors do not fit the plate config it was paired with."""
        cfg = self.config
        inp = session.get_inputs()[0]
        want_in = [cfg.img_height, cfg.img_width, cfg.channels]
        got_in = list(inp.shape)[1:]
        outputs = {out.name: out for out in session.get_outputs()}
        out = outputs["plate"] if "plate" in outputs else session.get_outputs()[0]
        want_out = cfg.max_plate_slots * len(cfg.alphabet)
        dims = [d for d in list(out.shape)[1:] if isinstance(d, int)]
        if (len(got_in) != 3 or any(isinstance(g, int) and g != w for g, w in zip(got_in, want_in))
                or not dims or int(np.prod(dims)) != want_out):
            raise ValueError(
                f"plate OCR model {self.model_path.name} does not match its config: "
                f"input {list(inp.shape)}, output {list(out.shape)}, config wants "
                f"(N, {cfg.img_height}, {cfg.img_width}, {cfg.channels}) -> "
                f"(N, {cfg.max_plate_slots}, {len(cfg.alphabet)})")
        self._input_name = inp.name
        self._output_name = out.name

    def read_many(self, plates_bgr: Sequence[np.ndarray]) -> list[Reading]:
        """``(text, per-character confidences)`` for every crop, in order.

        Text is raw model output (alphabet characters, trailing pads removed);
        an empty crop reads as ``("", ())``.  Plate text is personal data:
        callers must never log it.
        """
        crops = list(plates_bgr)
        readings: list[Reading] = [("", ())] * len(crops)
        positions, batch = [], []
        for position, crop in enumerate(crops):
            image = as_bgr(crop)
            if image is not None:
                positions.append(position)
                batch.append(prepare_plate(image, self.config))
        if not batch:
            return readings
        session = self._ensure_session()
        for start in range(0, len(batch), MAX_BATCH):
            tensor = np.stack(batch[start:start + MAX_BATCH]).astype(np.uint8)
            (probs,) = session.run([self._output_name], {self._input_name: tensor})
            decoded = decode_plates(probs, self.config.alphabet, self.config.pad_char)
            for position, reading in zip(positions[start:start + MAX_BATCH], decoded):
                readings[position] = reading
        return readings
