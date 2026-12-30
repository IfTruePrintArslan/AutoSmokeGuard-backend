"""Motion reader: the smoke map of a video, corrected by what moves.

Faint exhaust smoke hardly shows in a single frame, but it moves, and what is behind it stays.
So every sampled frame of a video is compared with its neighbours, laid onto it: the difference
to their median, made visible, is its *motion picture*.  Small heads, trained for this project,
look at the frame and at its motion picture through the smoke map's own frozen backbone
(:mod:`mlcore.smoke_map`) and correct the map.  A photo has no neighbours and keeps its map.

What a sampled frame goes through (the numbers stand in ``meta`` of the weights file):

1. It is made small: 512 px on the long side, and 480 px for the steps 2 to 4.
2. The homography between it and the frame before it, from tracked corners: what the camera
   did.  Two pictures that do not fit onto each other have a cut between them.
3. Up to five frames before it and five after it, none from behind a cut, are laid onto it.  The
   difference to their median is slightly blurred.  A neighbour counts only where it shows
   something; where fewer than three do, and in a frame with fewer than three neighbours, there
   is no difference.
4. The difference becomes a picture: grey (128) where nothing changed, small changes made
   strong, large ones levelled off.
5. Both pictures go through JPEG once, as those of the training did, and to the size with the
   nearest of five shapes.
6. Both go through the backbone.  Every head turns their features and the map into a correction
   per patch, in logits; the mean of the heads corrects the map.

The heads know only pictures made exactly like this.  ``tests/smoke_motion_reference.py`` is the
training code, and the two must give the same numbers.

The app sees a video once, frame by frame.  :class:`VideoMotion` hands a frame on when the five
after it have been read, and keeps no more than those and the small pictures around it.  They are
made on a thread of their own, while the networks look at the frame in hand.

Weights: ``{"meta": {...}, "heads": [state_dict, ...]}``, tensors only, accepted like the smoke
map's own (:func:`load_motion_reader`).  Without them the map works alone.
"""

from __future__ import annotations

import io
import logging
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields
from itertools import chain, repeat
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import smoke_map
from .config import SMOKE_MOTION_SHA256
from .smoke_map import SmokeMapNet, _ChannelNorm, _ConvBlock
from .weights import PinnedFile

logger = logging.getLogger("asg.ml")

Frame = tuple[int, float, np.ndarray]      # as from preprocess.iter_frames

#: Two pictures have a cut between them when fewer of the tracked corners than this share follow
#: the homography and, laid onto each other, they still differ by more grey levels than this.
_CUT_FOLLOWING, _CUT_DIFFERENCE = 0.15, 18
#: A neighbour shows something where a white picture (255), laid the same way, is still this bright.
_SHOWN = 250
#: A median of fewer neighbours says nothing.
_MIN_NEIGHBOURS = 3
#: Probabilities are kept this far from 0 and 1, which have no logit.
_EDGE = 1e-4
_NO_PATH = "no motion reader weights path configured"

_LOCK = threading.Lock()
_READERS: dict[tuple[str, str], "MotionReader"] = {}


# --------------------------------------------------------------------------- #
# The two pictures of a frame
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PictureSettings:
    """How a frame becomes the two pictures the heads know."""

    #: Long side of the frame for the heads, and of the one its motion is measured on.
    side: int
    motion_side: int
    #: Neighbours on each side.
    reach: int
    blur: float
    gain: float
    #: JPEG quality of the frame and of its motion picture.
    jpeg: Sequence[int]
    #: Patch grids ``(rows, cols)`` the heads were trained on.
    shapes: Sequence[Sequence[int]]
    #: The backbone's patch.
    patch: int

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any], patch: int) -> "PictureSettings":
        return cls(patch=patch, **{field.name: meta[field.name] for field in fields(cls) if field.name != "patch"})


class _Small(NamedTuple):
    """A sampled frame, made small."""

    frame: np.ndarray           # for the heads
    size: tuple[int, int]       # (width, height) they get it in
    bgr: np.ndarray             # to measure the motion on
    grey: np.ndarray


class _Seen(NamedTuple):
    """A frame that has been read; both may still be in the making."""

    small: Future               # its _Small
    step: Future | None         # what _step says of it and the frame before it; the first frame has none


def _shrunk(picture: np.ndarray, side: int) -> np.ndarray:
    """The *picture* with a long side of at most *side* pixels."""
    h, w = picture.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return picture
    return cv2.resize(picture, (max(16, round(w * s)), max(16, round(h * s))), interpolation=cv2.INTER_AREA)


def _small(raw: np.ndarray, settings: PictureSettings) -> _Small:
    h, w = raw.shape[:2]
    rows, cols = min(settings.shapes, key=lambda shape: abs(np.log(shape[0] / shape[1] * w / h)))
    frame = _shrunk(raw, settings.side)
    bgr = _shrunk(frame, settings.motion_side)
    return _Small(frame, (cols * settings.patch, rows * settings.patch), bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def _homography(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, float]:
    """The homography that lays *after* onto *before* (grey), and the share of the tracked corners that follow it.

    With nothing to hold on to, or a result no camera makes: none at all, and 0.
    """
    nothing = np.eye(3), 0.0
    corners = cv2.goodFeaturesToTrack(before, 500, 0.008, 6)
    if corners is None or len(corners) < 10:
        return nothing
    moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, winSize=(21, 21), maxLevel=3)
    found = found.ravel() == 1
    if found.sum() < 10:
        return nothing
    onto, follows = cv2.findHomography(moved[found], corners[found], cv2.RANSAC, 1.5)
    if onto is None or not np.isfinite(onto).all() or abs(np.linalg.det(onto[:2, :2]) - 1) > 0.6:
        return nothing
    return onto, float(follows.mean() * found.mean())


def _step(before: Future, after: Future) -> tuple[np.ndarray, np.ndarray] | None:
    """The homographies that lay the frame *after* onto the one *before* and back; ``None``: a cut is between them."""
    before, after = before.result().grey, after.result().grey
    if before.shape != after.shape:
        return None
    onto, share = _homography(before, after)
    if share < _CUT_FOLLOWING:
        laid = cv2.warpPerspective(after, onto, before.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        if np.abs(laid.astype(np.int16) - before).mean() > _CUT_DIFFERENCE:
            return None
    return onto, np.linalg.inv(onto)


def _neighbours(around: Sequence[_Seen], at: int, reach: int) -> list[tuple[_Small, np.ndarray]]:
    """The frames next to the one at position *at*, up to a cut, each with the homography that lays it onto that one."""
    found, onto = [], np.eye(3)
    for seen in around[at + 1:at + 1 + reach]:
        step = seen.step.result()
        if step is None:
            break
        onto = onto @ step[0]
        found.append((seen.small.result(), onto))
    onto = np.eye(3)
    for k in range(at, max(0, at - reach), -1):
        step = around[k].step.result()
        if step is None:
            break
        onto = onto @ step[1]
        found.append((around[k - 1].small.result(), onto))
    return found


def _without_ends(planes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Two planes fewer: pixel by pixel the smallest and the largest value are gone."""
    planes, n = list(planes), len(planes)

    def order(i: int, j: int) -> None:
        planes[i], planes[j] = cv2.min(planes[i], planes[j]), cv2.max(planes[i], planes[j])

    for i in range(n // 2):
        order(i, n - 1 - i)
    for i in range(1, (n + 1) // 2):
        order(0, i)
    for i in range(n // 2, n - 1):
        order(i, n - 1)
    return planes[1:-1]


def _middle(planes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The middle one of three or more *planes*, pixel by pixel; of an even number the two middle ones.

    What sorting would give, in a small part of the time: among just over half of the planes, the
    smallest and the largest cannot be in the middle of all.  They go, and the next plane joins.
    """
    first = len(planes) // 2 + 2
    held, rest = planes[:first], planes[first:]
    while len(held) > 2:
        held, rest = _without_ends(held) + rest[:1], rest[1:]
    return held


def _difference(this: _Small, neighbours: Sequence[tuple[_Small, np.ndarray]], blur: float) -> np.ndarray:
    """What *this* frame shows and the median of its *neighbours* does not: BGR, ``float32``."""
    h, w = this.grey.shape
    if len(neighbours) < _MIN_NEIGHBOURS:
        return np.zeros((h, w, 3), np.float32)
    white, laid, absent = np.full((h, w), 255, np.uint8), [], np.zeros((h, w), np.uint8)
    for other, onto in neighbours:
        outside = (cv2.warpPerspective(white, onto, (w, h)) < _SHOWN).astype(np.uint8)
        absent += outside
        # Where a neighbour shows nothing, the frame itself stands in: no difference.
        laid.append(cv2.copyTo(this.bgr, outside, cv2.warpPerspective(other.bgr, onto, (w, h))))
    middle = _middle(laid)
    difference = this.bgr.astype(np.float32) - (middle[0].astype(np.float32) + middle[-1]) / 2
    difference[absent > len(neighbours) - _MIN_NEIGHBOURS] = 0
    return cv2.GaussianBlur(difference, (0, 0), blur)


def _jpeg(picture: np.ndarray, quality: int) -> np.ndarray:
    _ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _pictures(around: Sequence[_Seen], at: int, settings: PictureSettings) -> tuple[np.ndarray, np.ndarray]:
    """The frame at position *at* and its motion picture, as the heads get them: ``uint8`` BGR of one size."""
    this = around[at].small.result()
    moving = _difference(this, _neighbours(around, at, settings.reach), settings.blur)
    motion = np.clip(128 + 127 * np.tanh(settings.gain * moving / 127), 0, 255).astype(np.uint8)
    return (cv2.resize(_jpeg(this.frame, settings.jpeg[0]), this.size, interpolation=cv2.INTER_AREA),
            cv2.resize(_jpeg(motion, settings.jpeg[1]), this.size, interpolation=cv2.INTER_LINEAR))


# --------------------------------------------------------------------------- #
# The heads
# --------------------------------------------------------------------------- #

class MotionHead(nn.Module):
    """A correction per patch, in logits, from the features of both pictures and from the map."""

    def __init__(self, dim: int, layers: int, hid: int, depth: int) -> None:
        super().__init__()
        self.rgb, self.mot = (
            nn.ModuleList([nn.Sequential(_ChannelNorm(dim), nn.Conv2d(dim, hid, 1)) for _ in range(layers)])
            for _ in range(2))
        self.n = nn.Conv2d(2, hid, 3, padding=1)
        self.blocks = nn.ModuleList([_ConvBlock(hid) for _ in range(depth)])
        self.out = nn.Sequential(_ChannelNorm(hid), nn.Conv2d(hid, 1, 1))
        #: What the map's own logits are multiplied by before the correction is added.
        self.a = nn.Parameter(torch.ones(1))

    def forward(self, frame: list[torch.Tensor], motion: list[torch.Tensor], logits: torch.Tensor) -> torch.Tensor:
        """*frame*, *motion*: features of the backbone's layers; *logits*: mean and maximum of the map per patch."""
        x = sum(project(f) for project, f in zip(self.rgb, frame, strict=True))
        x = x + sum(project(f) for project, f in zip(self.mot, motion, strict=True))
        x = x + self.n(logits / 4)
        for block in self.blocks:
            x = block(x)
        return self.out(x)[:, 0]


class MotionReader:
    """The heads, on the backbone of the smoke map *net*, and the constants they were trained with."""

    def __init__(self, net: SmokeMapNet, saved: Mapping[str, Any], device: torch.device) -> None:
        meta = saved["meta"]
        self.net, self.device = net, device
        self.settings = PictureSettings.from_meta(meta, net.backbone.patch)
        self.layers = tuple(meta["layers"])
        #: Added to every corrected logit.
        self.shift = float(meta["shift"])
        self.heads: list[MotionHead] = []
        for state in saved["heads"]:
            head = MotionHead(net.backbone.dim, len(self.layers), meta["head"]["hid"], meta["head"]["depth"])
            head.load_state_dict(state, strict=True)
            self.heads.append(head.eval().requires_grad_(False).to(device))
        self._keep = sum(float(head.a) for head in self.heads) / len(self.heads)

    @torch.inference_mode()
    def correct(self, grid: np.ndarray, small: np.ndarray, motion: np.ndarray) -> np.ndarray:
        """The smoke map *grid* of a frame after the correction: P(smoke), ``float32``, on the same patches.

        *small*, *motion*: the frame and its motion picture (:meth:`VideoMotion.pictures`).
        """
        p = np.clip(grid, _EDGE, 1 - _EDGE)
        logits = np.log(p) - np.log(1 - p)
        rows, cols = (side // self.net.backbone.patch for side in small.shape[:2])
        fine = cv2.resize(logits, (4 * cols, 4 * rows), interpolation=cv2.INTER_LINEAR).reshape(rows, 4, cols, 4)
        seen = torch.from_numpy(np.stack([fine.mean((1, 3)), fine.max((1, 3))])[None]).to(self.device)
        features, _ = self.net.features(torch.from_numpy(np.stack([small, motion])).to(self.device), self.layers)
        of_frame, of_motion = [f[:1] for f in features], [f[1:] for f in features]
        change = torch.stack([head(of_frame, of_motion, seen) for head in self.heads]).mean(0)
        change = F.interpolate(change[:, None], size=grid.shape, mode="bilinear", align_corners=False)[0, 0]
        out = 1 / (1 + np.exp(-(logits * self._keep + change.cpu().numpy() + self.shift)))
        if not np.isfinite(out).all():   # would read as "no smoke" further on
            raise FloatingPointError("the corrected smoke map is not finite")
        return out


class VideoMotion:
    """The motion reader on one video.

    The sampled frames go through :meth:`follow`; :meth:`correct` then corrects the map of the
    frame that was handed out last.  Whatever goes wrong on the way is raised there, where the run
    knows what to do when a map fails, and not in its loop over the frames.
    """

    def __init__(self, reader: MotionReader, stride: int = 1) -> None:
        """*stride*: the map runs on every so-manieth sampled frame."""
        self.reader, self.stride = reader, stride
        self._around: tuple[_Seen, ...] = ()       # the frames around the one in hand ...
        self._at = 0                               # ... and its position among them
        self._ready: Future | None = None

    def follow(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        """The same *frames*, each as soon as those that its motion needs have been read."""
        settings = self.reader.settings
        around: deque[_Seen] = deque(maxlen=2 * settings.reach + 1)
        waiting: deque[Frame] = deque()
        handed = 0
        with ThreadPoolExecutor(1, thread_name_prefix="asg-motion") as maker:      # one: in the order of the frames
            for frame in chain(frames, repeat(None)):                              # None: the video is over
                if frame is not None:
                    small = maker.submit(_small, frame[2], settings)
                    around.append(_Seen(small, maker.submit(_step, around[-1].small, small) if around else None))
                    waiting.append(frame)
                    if len(waiting) <= settings.reach:
                        continue
                elif not waiting:
                    return
                self._around, self._at = tuple(around), len(around) - len(waiting)
                # Behind the frame in hand no whole frame is needed any more, and no work piles up.
                self._around[self._at].small.exception()
                self._ready = None
                if handed % self.stride == 0:
                    self._ready = maker.submit(_pictures, self._around, self._at, settings)
                handed += 1
                yield waiting.popleft()

    def pictures(self) -> tuple[np.ndarray, np.ndarray]:
        """The frame in hand and its motion picture, for :meth:`MotionReader.correct`."""
        ready, self._ready = self._ready, None
        if ready is not None:
            return ready.result()
        return _pictures(self._around, self._at, self.reader.settings)      # a second try, or a frame not expected

    def correct(self, grid: np.ndarray) -> np.ndarray:
        """The smoke map *grid* of the frame in hand, corrected."""
        return self.reader.correct(grid, *self.pictures())


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _pinned(path: str | Path) -> PinnedFile:
    return PinnedFile("motion reader", Path(path), SMOKE_MOTION_SHA256, "it is part of the source tree")


def motion_reader_status(path: str | Path | None) -> tuple[bool, str]:
    """``(usable, reason)`` for the weight file; never raises."""
    return _pinned(path).status() if path else (False, _NO_PATH)


def load_motion_reader(path: str | Path | None, net: SmokeMapNet, device: torch.device,
                       ) -> tuple[MotionReader | None, str]:
    """The verified, warmed-up reader that goes with the loaded smoke map *net*, or ``(None, reason)``.  Never raises.

    It is kept as long as the map is the same one, whose backbone it uses.
    """
    if not path:
        return None, _NO_PATH
    file, key = _pinned(path), (str(path), str(device))
    with _LOCK:
        reader = _READERS.get(key)
        if reader is not None and reader.net is net and file.status()[0]:
            return reader, ""
        _READERS.pop(key, None)
        data, reason = file.read()
        if data is None:
            return None, reason
        try:
            saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            if saved["meta"]["backbone_sha256"] != smoke_map.SMOKE_MAP_BACKBONE_SHA256:
                return None, "the motion reader was trained on another backbone"
            reader = MotionReader(net, saved, device)
            rows, cols = reader.settings.shapes[0]
            blank = np.zeros((rows * reader.settings.patch, cols * reader.settings.patch, 3), np.uint8)
            reader.correct(np.zeros((rows, cols), np.float32), blank, blank)   # warm-up
        except Exception as exc:  # noqa: BLE001 - the map can work alone
            logger.info("The motion reader could not be loaded.", exc_info=True)
            return None, f"motion reader could not be loaded ({type(exc).__name__})"
        _READERS[key] = reader
        return reader, ""


def clear_cache() -> None:
    """Forget loaded readers (tests)."""
    with _LOCK:
        _READERS.clear()
