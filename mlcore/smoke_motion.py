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
   nearest of five shapes.  The squarer ones are smaller than in the training: a pass through the
   backbone takes no longer for them than for a 16:9 one.
6. Both go through the backbone.  Every head turns their features and the map into a correction
   per patch, in logits; the mean of the heads corrects the map.

But for that size the heads know only pictures made exactly like this.
``tests/smoke_motion_reference.py`` is the training code, and the two must give the same numbers.

The app sees a video once, frame by frame.  :class:`VideoMotion` hands a frame on when the five
after it have been read, and keeps no more than those and the small pictures around it.

A look at a frame takes two passes through the backbone, so not every frame gets one.  A frame whose
map shows next to nothing keeps that map (``MLConfig.smoke_motion_min_map``).  And after a look that
hardly changed the map the reader rests on the next one: what the look added to the logits is added
to those of that map as well.  It never rests twice in a row.  Of the frames without a look only the
small pictures are made, for the frames next to them.  But after a look that changed the map a lot only
a map that shows nothing can keep the reader from the next frame, and on a GPU the two pictures of that
one are made before its map is there.

Weights: ``{"meta": {...}, "heads": [state_dict, ...]}``, tensors only, accepted like the smoke
map's own (:func:`load_motion_reader`).  Without them the map works alone.
"""

from __future__ import annotations

import copy
import io
import logging
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields
from functools import partial
from itertools import chain, repeat
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import smoke_map
from .config import SMOKE_MOTION_SHA256
from .smoke_map import SmokeMapNet, _ChannelNorm, _ConvBlock, grid_within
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
#: The reader rests after a look that changed the map by at most this much, in logits.  Chosen on practice clips at
#: the strengths that smoke needs on a corrected map (0.84 and 0.87); with others it has to be checked again.
_SMALL_CHANGE = 1.5
#: How much a look changed the map is the mean over so many patches, those on which the map itself is highest: there
#: is the smoke that decides.  Chosen on the same clips.
_HIGHEST_PATCHES = 6
#: The most patches either picture of a frame has: those of a 16:9 one (18 x 32), a little rounded up.  A 4:3 one
#: had a third more in the training (24 x 32).
_PICTURE_PATCHES = 600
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

    def grid(self, h: int, w: int) -> tuple[int, int]:
        """The patch grid of both pictures of an ``h x w`` frame: the nearest shape, or a smaller one like it."""
        rows, cols = min(self.shapes, key=lambda shape: abs(np.log(shape[0] / shape[1] * w / h)))
        return (rows, cols) if rows * cols <= _PICTURE_PATCHES else grid_within(_PICTURE_PATCHES, rows, cols)


class _Small(NamedTuple):
    """A sampled frame, made small."""

    frame: np.ndarray           # for the heads
    size: tuple[int, int]       # (width, height) they get it in
    bgr: np.ndarray             # to measure the motion on
    grey: np.ndarray


def _shrunk(picture: np.ndarray, side: int) -> np.ndarray:
    """The *picture* with a long side of at most *side* pixels."""
    h, w = picture.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return picture
    return cv2.resize(picture, (max(16, round(w * s)), max(16, round(h * s))), interpolation=cv2.INTER_AREA)


def _small(raw: np.ndarray, settings: PictureSettings) -> _Small:
    rows, cols = settings.grid(*raw.shape[:2])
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


def _step(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The homographies that lay the picture *after* onto the one *before* (grey) and back; ``None``: there is a cut."""
    if before.shape != after.shape:
        return None
    onto, share = _homography(before, after)
    if share < _CUT_FOLLOWING:
        laid = cv2.warpPerspective(after, onto, before.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        if np.abs(laid.astype(np.int16) - before).mean() > _CUT_DIFFERENCE:
            return None
    return onto, np.linalg.inv(onto)


class _Seen:
    """A frame that has been read."""

    def __init__(self, small: Future) -> None:
        #: Its _Small, perhaps still in the making.
        self.small = small
        self._step: list[tuple[np.ndarray, np.ndarray] | None] = []

    def step(self, before: "_Seen") -> tuple[np.ndarray, np.ndarray] | None:
        """:func:`_step` from the frame *before* to this one; measured when a frame needs it, and then kept."""
        if not self._step:
            self._step.append(_step(before.small.result().grey, self.small.result().grey))
        return self._step[0]


def _neighbours(around: Sequence[_Seen], at: int, reach: int) -> list[tuple[_Small, np.ndarray]]:
    """The frames next to the one at position *at*, up to a cut, each with the homography that lays it onto that one."""
    found = []
    after = [(k, k, 0) for k in range(at + 1, min(len(around), at + 1 + reach))]
    before = [(k - 1, k, 1) for k in range(at, max(0, at - reach), -1)]
    for way in (after, before):
        onto = np.eye(3)
        for neighbour, k, back in way:
            step = around[k].step(around[k - 1])
            if step is None:
                break
            onto = onto @ step[back]
            found.append((around[neighbour].small.result(), onto))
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


def _as_trained(picture: np.ndarray, quality: int, size: tuple[int, int], how: int) -> np.ndarray:
    """The *picture* after JPEG and in the *size* for the heads, resized as *how* says: ``uint8`` BGR."""
    _ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.resize(cv2.imdecode(data, cv2.IMREAD_COLOR), size, interpolation=how)


def _frame_picture(this: _Small, settings: PictureSettings) -> np.ndarray:
    return _as_trained(this.frame, settings.jpeg[0], this.size, cv2.INTER_AREA)


def _motion_picture(around: Sequence[_Seen], at: int, settings: PictureSettings) -> np.ndarray:
    """That of the frame at position *at*."""
    this = around[at].small.result()
    moving = _difference(this, _neighbours(around, at, settings.reach), settings.blur)
    motion = np.clip(128 + 127 * np.tanh(settings.gain * moving / 127), 0, 255).astype(np.uint8)
    return _as_trained(motion, settings.jpeg[1], this.size, cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# The heads
# --------------------------------------------------------------------------- #

class MotionHead(nn.Module):
    """One head as it was trained: which tensors it has, and their shapes.  :class:`_JoinedHeads` does its work."""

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


class _JoinedHeads:
    """The heads as one network, with a group of channels for each.

    One after the other they would be many small jobs for a GPU.  All of them get the same features,
    so these are normalised once; what a head scales and shifts them by afterwards is folded into
    its projection.
    """

    def __init__(self, heads: Sequence[MotionHead]) -> None:
        def folded(norm: nn.LayerNorm, conv: nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor]:
            """Weight and bias of ``conv(norm(x))`` for an ``x`` that is normalised already."""
            weight = conv.weight.flatten(1)
            return weight * norm.weight, conv.bias + weight @ norm.bias

        def projection(parts: Iterable[nn.ModuleList]) -> tuple[torch.Tensor, torch.Tensor]:
            """One for all heads, on the features of the backbone's layers side by side."""
            each = [list(zip(*(folded(*layer) for layer in part))) for part in parts]
            return (torch.cat([torch.cat(weights, dim=1) for weights, _biases in each]),
                    torch.cat([sum(biases) for _weights, biases in each]))

        self.count = len(heads)
        self.projections = {"frame": projection(head.rgb for head in heads),
                            "motion": projection(head.mot for head in heads)}
        self.map = torch.cat([head.n.weight for head in heads]), torch.cat([head.n.bias for head in heads])
        self.blocks = []
        for same in zip(*(head.blocks for head in heads)):
            conv = torch.cat([block.c.weight for block in same]), torch.cat([block.c.bias for block in same])
            scale = torch.stack([block.n.weight for block in same])[:, None]
            shift = torch.stack([block.n.bias for block in same])[:, None]
            weight = torch.stack([block.p.weight.flatten(1).T for block in same])
            bias = torch.stack([block.p.bias for block in same])[:, None]
            self.blocks.append((conv, scale, shift, weight, bias))
        weights, biases = zip(*(folded(*head.out) for head in heads))
        self.out = torch.stack(weights).transpose(1, 2), torch.stack(biases)[:, None]

    def project(self, part: str, features: Sequence[torch.Tensor]) -> torch.Tensor:
        """The first step, for which the map is not needed yet: ``[1, channels, rows, cols]``.

        *part*: whether the *features* are those of a ``"frame"`` or of its ``"motion"`` picture.
        """
        x = torch.cat([F.layer_norm(f.permute(0, 2, 3, 1), f.shape[1:2]) for f in features], dim=-1)
        return F.linear(x, *self.projections[part]).permute(0, 3, 1, 2)

    def __call__(self, frame: torch.Tensor, motion: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """The correction by each head, in logits: ``[heads, rows, cols]``.

        *frame*, *motion*: the projected pictures; *logits*: mean and maximum of the map per patch.
        """
        rows, cols = logits.shape[2:]

        def by_head(x: torch.Tensor) -> torch.Tensor:
            """``[heads, patches, channels of a head]``, normalised."""
            x = x.reshape(self.count, -1, rows * cols).transpose(1, 2)
            return F.layer_norm(x, x.shape[2:])

        x = frame + motion + F.conv2d(logits / 4, *self.map, padding=1)
        for conv, scale, shift, weight, bias in self.blocks:
            y = F.gelu(by_head(F.conv2d(x, *conv, padding=1, groups=self.count)) * scale + shift)
            x = x + torch.baddbmm(bias, y, weight).transpose(1, 2).reshape(x.shape)
        weight, bias = self.out
        return torch.baddbmm(bias, by_head(x), weight).reshape(self.count, rows, cols)


def _logits(grid: np.ndarray) -> np.ndarray:
    p = np.clip(grid, _EDGE, 1 - _EDGE)
    return np.log(p) - np.log(1 - p)


def _probabilities(logits: np.ndarray) -> np.ndarray:
    """The map with these *logits*; an error if a number in it is not finite, which would read as "no smoke" later."""
    out = 1 / (1 + np.exp(-logits))
    if not np.isfinite(out).all():
        raise FloatingPointError("the corrected smoke map is not finite")
    return out


class MotionReader:
    """The heads, on the backbone of the smoke map *net*, and the constants they were trained with."""

    def __init__(self, net: SmokeMapNet, saved: Mapping[str, Any], device: torch.device) -> None:
        meta = saved["meta"]
        self.net, self.device = net, device
        #: Not a second one: the same weights, with room for the rotary angles of another grid than the map's.
        self.backbone = copy.copy(net.backbone)
        self.settings = PictureSettings.from_meta(meta, net.backbone.patch)
        self.layers = tuple(meta["layers"])
        #: Added to every corrected logit.
        self.shift = float(meta["shift"])
        heads = []
        for state in saved["heads"]:
            head = MotionHead(net.backbone.dim, len(self.layers), meta["head"]["hid"], meta["head"]["depth"])
            head.load_state_dict(state, strict=True)
            heads.append(head.requires_grad_(False).to(device))
        self.heads = _JoinedHeads(heads)
        self._keep = sum(float(head.a) for head in heads) / len(heads)

    @torch.inference_mode()
    def look(self, picture: np.ndarray, part: str) -> torch.Tensor:
        """What the heads get to see of a *picture* (*part*: ``"frame"`` or ``"motion"``).

        A GPU may still be at work on it when this returns.
        """
        x = torch.from_numpy(picture).to(self.device)[None].permute(0, 3, 1, 2).flip(1).float()      # as the map does
        x = ((x - self.net.mean) / self.net.std).to(self.backbone.cls_token.dtype)
        seen = self.heads.project(part, self.backbone(x, self.layers)[0])
        if self.device.type == "mps":
            torch.mps.Event().record()      # it starts now, not when somebody waits for a result
        return seen

    @torch.inference_mode()
    def corrected(self, grid: np.ndarray, frame: torch.Tensor, motion: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """The smoke map *grid* of a frame after the correction, and what that added to its logits.

        Both ``float32`` and on the same patches as *grid*.  *frame*, *motion*: what :meth:`look` made of the
        frame and of its motion picture.
        """
        logits = _logits(grid)
        rows, cols = frame.shape[2:]
        fine = cv2.resize(logits, (4 * cols, 4 * rows), interpolation=cv2.INTER_LINEAR).reshape(rows, 4, cols, 4)
        of_map = torch.from_numpy(np.stack([fine.mean((1, 3)), fine.max((1, 3))])[None]).to(self.device)
        change = self.heads(frame, motion, of_map).mean(0)
        change = F.interpolate(change[None, None], size=grid.shape, mode="bilinear", align_corners=False)[0, 0]
        after = logits * self._keep + change.cpu().numpy() + self.shift
        return _probabilities(after), after - logits

    def correct(self, grid: np.ndarray, small: np.ndarray, motion: np.ndarray) -> np.ndarray:
        """The corrected map alone, from the two pictures themselves."""
        return self.corrected(grid, self.look(small, "frame"), self.look(motion, "motion"))[0]

    def warm_up(self, grid: np.ndarray, h: int, w: int) -> None:
        """Correct *grid* once, from blank pictures as large as those of an ``h x w`` frame."""
        rows, cols = self.settings.grid(h, w)
        blank = np.zeros((rows * self.settings.patch, cols * self.settings.patch, 3), np.uint8)
        self.correct(grid, blank, blank)


class ReaderFailed(Exception):
    """The motion reader failed on a map that was there.  ``__cause__`` is the error itself."""


class VideoMotion:
    """The motion reader on one video.

    The sampled frames go through :meth:`follow`; :meth:`correct` then corrects the map of the
    frame that was handed out last.  Whatever goes wrong on the way is raised there, where the run
    knows what to do when a map fails, and not in its loop over the frames.  It is a
    :class:`ReaderFailed`, unless the map itself failed.
    """

    def __init__(self, reader: MotionReader, least: float = 0.0, early: bool = False) -> None:
        """*least*: a map whose highest patch is below this one shows nothing, and stays as it is.

        *early*: each map is started when the one before it is finished.  Then a GPU makes it while the
        processor measures the smoke of one frame, reads the next one from the file and improves it.
        And where only a map that shows nothing can keep the reader from looking, its two pictures are made
        meanwhile, so that the GPU need not wait for them.
        """
        self.reader, self.least, self.early = reader, least, early
        #: The frames with a map so far, by their number: whether the reader has looked at it.
        self._maps: dict[int | None, bool] = {}
        self._around: tuple[_Seen, ...] = ()       # the frames around the one in hand ...
        self._at = 0                               # ... and its position among them
        self._maker: ThreadPoolExecutor | None = None
        self._number: int | None = None            # that of the frame in hand
        #: The frame after it: its number, and its picture at the size of the map.
        self._next: tuple[int, Future] | None = None
        #: The map that was started last, by the number of its frame.
        self._started: dict[int, torch.Tensor] = {}
        #: How many frames were handed out so far, and how many it were at the last map.
        self._handed = self._mapped = 0
        #: What the look at the last map added to its logits, if that was little, and the same of the map before it;
        #: ``None``: it was a lot, or there was no look.
        self._change: np.ndarray | None = None
        self._change_before: np.ndarray | None = None
        #: Whether a look changed the last map a lot.  Then the next one gets a look too, unless it shows nothing.
        self._looks_again = False
        #: The two pictures of the frame in hand, if they are made ahead.
        self._ahead: tuple[Future, Future] | None = None

    @property
    def counts(self) -> dict[str, int]:
        """The frames with a map so far, and those of them that the reader has looked at.

        One that it rested on is not among the second.  A frame counts once, also when an error behind the map
        made the run ask for it again.
        """
        return {"frames": len(self._maps), "frames_read": sum(self._maps.values())}

    def follow(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        """The same *frames*, each as soon as those that its motion needs have been read."""
        settings = self.reader.settings
        around: deque[_Seen] = deque(maxlen=2 * settings.reach + 1)
        waiting: deque[Frame] = deque()
        fitted: deque[tuple[int, Future]] = deque()        # their numbers, and they at the size of the map
        with ThreadPoolExecutor(1, thread_name_prefix="asg-motion") as self._maker:
            for frame in chain(frames, repeat(None)):          # None: the video is over
                if frame is not None:
                    around.append(_Seen(self._do(_small, frame[2], settings)))
                    if self.early:
                        fitted.append((frame[0], self._do(partial(self.reader.net.fit, video=True), frame[2])))
                    waiting.append(frame)
                    if len(waiting) <= settings.reach:
                        continue
                elif not waiting:
                    return
                self._around, self._at = tuple(around), len(around) - len(waiting)
                # Behind the frame in hand no whole frame is needed any more, and no work piles up.
                self._around[self._at].small.exception()
                if self.early:
                    self._start(*fitted.popleft())
                    self._next = fitted[0] if fitted else None
                self._number = waiting[0][0]
                self._handed += 1
                self._ahead = self._pictures() if self.early and self._looks_again else None
                yield waiting.popleft()

    def _do(self, work: Callable[..., Any], *args: Any) -> Future:
        """*work* on the other thread, or at once where that takes none.

        When the server ends, Python waits for the thread that analyses a video, but no pool accepts work any more.
        """
        try:
            return self._maker.submit(work, *args)
        except RuntimeError:
            done: Future = Future()
            try:
                done.set_result(work(*args))
            except Exception as exc:  # noqa: BLE001 - raised where the result is asked for, as from the thread
                done.set_exception(exc)
            return done

    def _start(self, number: int, picture: Future) -> None:
        """Start the map of the frame with this *number*, if that is not done yet."""
        if number in self._started:
            return
        self._started.clear()
        try:
            self._started[number] = smoke_map.start_map(self.reader.net, picture.result(), self.reader.device)
        except Exception:  # noqa: BLE001 - correct() makes it then, where an error is dealt with
            logger.debug("The smoke map could not be started early.", exc_info=True)

    def correct(self, predict: Callable[[], np.ndarray]) -> np.ndarray:
        """The smoke map of the frame in hand, corrected if it shows anything.

        *predict* makes it, unless it was started early; in a second try it does so in any case.

        Raises:
            ReaderFailed: The map could be made, but not corrected.
        """
        started = self._started.pop(self._number, None)
        grid = predict() if started is None else smoke_map.finish_map(started)
        change, looks = self._to_use_again(), False
        if grid.max() >= self.least:
            looks = change is None or change.shape != grid.shape
            try:
                grid = self._read(grid) if looks else _probabilities(_logits(grid) + change)
            except Exception as exc:  # noqa: BLE001 - whatever it is, the map is good without it
                raise ReaderFailed(type(exc).__name__) from exc
        self._maps[self._number] = looks
        self._looks_again = looks and self._change is None
        if self._next is not None:
            self._start(*self._next)
        return grid

    def _to_use_again(self) -> np.ndarray | None:
        """What a look added to the logits of the map before that of the frame in hand, if the reader may rest on it.

        ``None``: it was too much, or that map had no look, so this one gets one.  A second try has the answer of
        the first, whatever that made of the frame itself.  The map before is that of the last frame or, where only
        every other one has a map, of the one before it.  One from further back says nothing about this frame.
        """
        since = self._handed - self._mapped          # 0: a second try on the same frame
        if since:
            self._change_before, self._mapped = self._change if since <= 2 else None, self._handed
        self._change = None
        return self._change_before

    def _pictures(self) -> tuple[Future, Future]:
        """The frame in hand and its motion picture, in the making on the other thread."""
        around, at, settings = self._around, self._at, self.reader.settings
        return (self._do(lambda: _frame_picture(around[at].small.result(), settings)),
                self._do(_motion_picture, around, at, settings))

    def _read(self, grid: np.ndarray) -> np.ndarray:
        """The map after a look at the frame in hand."""
        ahead, self._ahead = self._ahead, None          # a second try makes them anew
        if ahead is not None:
            picture, motion = ahead[0].result(), ahead[1]
        else:
            settings = self.reader.settings
            motion = self._do(_motion_picture, self._around, self._at, settings)
            picture = _frame_picture(self._around[self._at].small.result(), settings)
        # While the motion picture is in the making a GPU can look at the frame itself.
        frame = self.reader.look(picture, "frame")
        out, change = self.reader.corrected(grid, frame, self.reader.look(motion.result(), "motion"))
        highest = np.argsort(grid, axis=None)[-_HIGHEST_PATCHES:]
        if abs(change.ravel()[highest].mean()) <= _SMALL_CHANGE:
            self._change = change
        return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _pinned(path: str | Path) -> PinnedFile:
    return PinnedFile("motion reader", Path(path), SMOKE_MOTION_SHA256, "it is part of the source tree")


def _for_another_map(meta: Mapping[str, Any]) -> str:
    """Why the reader does not go with the pinned smoke map, or ``""``.

    It learnt to correct the mistakes of one set of map heads, on the features of one backbone.
    """
    if meta["backbone_sha256"] != smoke_map.SMOKE_MAP_BACKBONE_SHA256:
        return "the motion reader was trained on another backbone"
    head = meta.get("map_head_sha256")
    if not head:
        return "the motion reader does not say on which smoke map it was trained"
    return "" if head == smoke_map.SMOKE_MAP_HEAD_SHA256 else "the motion reader was trained on another smoke map"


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
            reason = _for_another_map(saved["meta"])
            if reason:
                return None, reason
            reader = MotionReader(net, saved, device)
            reader.warm_up(np.zeros(reader.settings.grid(480, 854), np.float32), 480, 854)
        except Exception as exc:  # noqa: BLE001 - the map can work alone
            logger.info("The motion reader could not be loaded.", exc_info=True)
            return None, f"motion reader could not be loaded ({type(exc).__name__})"
        _READERS[key] = reader
        return reader, ""


def clear_cache() -> None:
    """Forget loaded readers (tests)."""
    with _LOCK:
        _READERS.clear()
