"""Smoke map: P(smoke from a vehicle) for every 16x16 patch of a whole frame.

A pretrained vision transformer (DINOv3 ViT-S/16, Simeoni et al. 2025, frozen)
sees the whole raw frame; a small head, trained for this project, turns its patch
features into one probability per patch.  The map proposes smoke regions and
judges them at once, so no second network looks at crops.

The transformer is re-declared here in plain torch: the app needs neither
``timm`` nor ``safetensors``.  Tensor names and the order of the operations follow
timm's ``Eva`` and ``RotaryEmbeddingDinoV3`` (Apache-2.0,
https://github.com/huggingface/pytorch-image-models), on which the head was
trained; no code of it is imported.  Its size is read from the weights, so the
"plus" and base versions of the same family load too.

Weights
-------
Two files, both read once and accepted only if those bytes hash to the pins in
:mod:`mlcore.config`, and both holding tensors only (no pickled code):

* the backbone, exactly as published (``safetensors``, 86 MB, DINOv3 License).  It
  is not committed: ``tools/fetch_smoke_map.py`` downloads it at setup;
* the head, committed: ``{"meta": {...}, "heads": [state_dict, ...]}``.  ``meta``
  carries what the network needs -- ``side`` (long side of the input), ``head``
  (settings of :class:`MapHead`), ``backbone_sha256`` -- and may carry provenance.
  Several heads (say, one per training fold) are averaged in probability.

When a file is missing or does not verify, :func:`smoke_map_status` says why and the
pipeline uses the next smoke source (``analyze_media(...)["smoke_source"]``).

Input convention (as in training): the raw decoded frame, not the enhanced working
frame, resized so that its long side is ``side`` px with both sides rounded to a
multiple of the patch -- never padded -- then RGB with ImageNet mean/std.  A frame of
a video that would have more than :data:`VIDEO_PATCHES` patches that way, because it is
squarer than 16:9, is made smaller.  A photo never is, nor the only sampled frame of a
video: the thresholds for a single look go with the full size.
"""

from __future__ import annotations

import io
import logging
import math
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import weights
from .config import SMOKE_MAP_BACKBONE_SHA256, SMOKE_MAP_HEAD_SHA256, SMOKE_SOURCE_MAP, MLConfig
from .weights import PinnedFile, read_safetensors

logger = logging.getLogger("asg.ml")

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_HEAD_DIM = 64                 # width of one attention head, in every size of the family
_ROTARY_BASE = 100.0
_NORM_EPS = 1e-5
#: Blocks (from 0) whose output the head may use, unless the head file names others.
DEFAULT_LAYERS = (3, 7, 11)
#: The most patches a frame of a video gets: those of a 16:9 one at a ``side`` of 896 (1,736 or 1,792), a little
#: rounded up.  The time of a map grows with them, and a 4:3 one would have a third more.
VIDEO_PATCHES = 1800

_LOCK = threading.Lock()
_NETS: dict[tuple[str, str, str], "SmokeMapNet"] = {}


# --------------------------------------------------------------------------- #
# Backbone
# --------------------------------------------------------------------------- #

def _rotary(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(sin, cos)``, each ``[rows * cols, 32]``, of the rotary embedding of a patch grid.

    Patch centres run from -1 to 1 along each side; every head has 16 frequencies for y
    and 16 for x.  Always float32: in half precision the angles would be too coarse.
    """
    periods = _ROTARY_BASE ** (2.0 * torch.arange(_HEAD_DIM // 4, dtype=torch.float32) / (_HEAD_DIM // 2))
    y, x = (2.0 * torch.arange(0.5, n, dtype=torch.float32) / n - 1.0 for n in (rows, cols))
    centres = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).reshape(-1, 2, 1)
    angles = (2.0 * math.pi * centres / periods).flatten(1)
    return angles.sin(), angles.cos()


def _rotate(x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Queries and keys, ``[n, tokens, 2, heads, 64]``, each turned by the position of its token.

    The 64 numbers of a head are 32 pairs, whose first members come first.  Both kinds go in one step
    and in the precision they have: one after the other in float32, a GPU took 116 ms instead of 98 for
    the backbone on a 672 x 896 input.
    """
    sin, cos = rotary
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class _Attention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        n, tokens, dim = x.shape
        heads, qkv = dim // _HEAD_DIM, self.qkv(x)
        qk = _rotate(qkv[..., :2 * dim].reshape(n, tokens, 2, heads, _HEAD_DIM), rotary)
        v = qkv[..., 2 * dim:].reshape(n, tokens, heads, _HEAD_DIM)
        q, k, v = (t.transpose(1, 2) for t in (qk[:, :, 0], qk[:, :, 1], v))
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(n, tokens, dim))


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _GatedMLP(nn.Module):
    """SwiGLU, in the "plus" versions."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1_g = nn.Linear(dim, hidden)
        self.fc1_x = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1_g(x)) * self.fc1_x(x))


class _Layer(nn.Module):
    def __init__(self, dim: int, hidden: int, gated: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=_NORM_EPS)
        self.attn = _Attention(dim)
        self.gamma_1 = nn.Parameter(torch.empty(dim))
        self.norm2 = nn.LayerNorm(dim, eps=_NORM_EPS)
        self.mlp = _GatedMLP(dim, hidden) if gated else _MLP(dim, hidden)
        self.gamma_2 = nn.Parameter(torch.empty(dim))

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.gamma_1 * self.attn(self.norm1(x), rotary)
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class Backbone(nn.Module):
    """DINOv3 vision transformer: class token, register tokens, rotary positions, LayerScale."""

    def __init__(self, dim: int, depth: int, patch: int, registers: int, hidden: int, gated: bool) -> None:
        super().__init__()
        self.dim, self.patch, self.prefix = dim, patch, 1 + registers
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, patch, stride=patch)})
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        self.reg_token = nn.Parameter(torch.empty(1, registers, dim))
        self.blocks = nn.ModuleList([_Layer(dim, hidden, gated) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=_NORM_EPS)
        self._grid: tuple[Any, ...] | None = None

    @classmethod
    def from_tensors(cls, tensors: dict[str, torch.Tensor]) -> "Backbone":
        """The network the *tensors* describe, holding them (strict: none missing, none left over)."""
        gated = "blocks.0.mlp.fc1_g.weight" in tensors
        hidden, dim = tensors[f"blocks.0.mlp.{'fc1_g' if gated else 'fc1'}.weight"].shape
        if dim % _HEAD_DIM:
            raise ValueError(f"backbone width {dim} is not a multiple of {_HEAD_DIM}")
        depth = 1 + max(int(m[1]) for m in map(re.compile(r"blocks\.(\d+)\.").match, tensors) if m)
        with torch.device("meta"):   # the shape only: the values come from the file
            net = cls(dim=dim, depth=depth, patch=tensors["patch_embed.proj.weight"].shape[-1],
                      registers=tensors["reg_token"].shape[1], hidden=hidden, gated=gated)
        net.load_state_dict({name: t.float() for name, t in tensors.items()}, strict=True, assign=True)
        return net

    def _rotary_on(self, rows: int, cols: int, device: torch.device,
                   dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The rotary embedding of all tokens on this grid, ``[1, tokens, 1, 1, 32]`` each, for :func:`_rotate`.

        The prefix tokens have no position: angle 0 leaves them as they are.  Kept, because every
        frame of a clip has the same grid.
        """
        key = (rows, cols, self.prefix, device, dtype)
        grid = self._grid
        if grid is None or grid[0] != key:
            sin, cos = (F.pad(table, (0, 0, self.prefix, 0), value=of_zero)[None, :, None, None].to(dtype).to(device)
                        for table, of_zero in zip(_rotary(rows, cols), (0.0, 1.0)))
            grid = self._grid = (key, (sin, cos))
        return grid[1]

    def forward(self, x: torch.Tensor, layers: tuple[int, ...]) -> tuple[list[torch.Tensor], torch.Tensor]:
        """``([features of each of *layers*, [n, dim, rows, cols]], class token)``, float32."""
        x = self.patch_embed["proj"](x)
        n, dim, rows, cols = x.shape
        rotary = self._rotary_on(rows, cols, x.device, x.dtype)
        x = torch.cat([self.cls_token.expand(n, -1, -1), self.reg_token.expand(n, -1, -1),
                       x.flatten(2).transpose(1, 2)], dim=1)
        kept: dict[int, torch.Tensor] = {}
        for i, block in enumerate(self.blocks):
            x = block(x, rotary)
            if i in layers:
                kept[i] = self.norm(x)
        features = [kept[i][:, self.prefix:].transpose(1, 2).reshape(n, dim, rows, cols).float() for i in layers]
        return features, kept[layers[-1]][:, 0].float()


# --------------------------------------------------------------------------- #
# Head
# --------------------------------------------------------------------------- #

class _ChannelNorm(nn.LayerNorm):
    """LayerNorm over the channels of ``[n, channels, rows, cols]``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _ConvBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.c = nn.Conv2d(width, width, 3, padding=1)
        self.n = _ChannelNorm(width)
        self.p = nn.Conv2d(width, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.p(F.gelu(self.n(self.c(x))))


class MapHead(nn.Module):
    """One logit per patch from the backbone's features.

    ``use`` picks among the backbone's kept layers (projected to ``hid`` channels and
    summed), ``ctx`` adds a projection of the class token to every patch, ``depth``
    counts the 3x3 residual blocks that follow.
    """

    def __init__(self, dim: int, use: tuple[int, ...], hid: int, depth: int, ctx: bool = False) -> None:
        super().__init__()
        self.use = tuple(use)
        self.lat = nn.ModuleList([nn.Sequential(_ChannelNorm(dim), nn.Conv2d(dim, hid, 1)) for _ in self.use])
        self.ctx = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hid)) if ctx else None
        self.blocks = nn.ModuleList([_ConvBlock(hid) for _ in range(depth)])
        self.out = nn.Sequential(_ChannelNorm(hid), nn.Conv2d(hid, 1, 1))

    def forward(self, features: list[torch.Tensor], cls_token: torch.Tensor) -> torch.Tensor:
        x = sum(project(features[i]) for project, i in zip(self.lat, self.use))
        if self.ctx is not None:
            x = x + self.ctx(cls_token)[:, :, None, None]
        for block in self.blocks:
            x = block(x)
        return self.out(x)[:, 0]


def _unit_norm(x: torch.Tensor) -> torch.Tensor:
    """LayerNorm, without weights of its own, over the channels of ``[n, channels, rows, cols]``."""
    return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],)).permute(0, 3, 1, 2)


class _JoinedHeads(nn.Module):
    """Heads of one shape as one network: ``[n, heads, rows, cols]`` logits, those of each :class:`MapHead`.

    One after the other, ten small heads cost as many small jobs for a GPU.  Here their
    convolutions are grouped, one group a head.  The features that all heads get are
    normalised once; each head's own scale and shift of that normalisation are folded
    into the projection that follows it.
    """

    def __init__(self, heads: list[MapHead]) -> None:
        super().__init__()
        first = heads[0]
        self.count, self.use = len(heads), first.use
        self.depth, self.has_ctx = len(first.blocks), first.ctx is not None

        def cat(get) -> torch.Tensor:
            return torch.cat([get(head).detach() for head in heads])

        def folded(norm, layer) -> tuple[torch.Tensor, torch.Tensor]:
            """``layer(norm(x))`` as ``(weight, bias)`` of one layer on the normalised ``x``."""
            weights, biases = [], []
            for head in heads:
                before, after = norm(head), layer(head)
                flat = after.weight.detach().flatten(1)
                weights.append((flat * before.weight.detach()).reshape(after.weight.shape))
                biases.append(after.bias.detach() + flat @ before.bias.detach())
            return torch.cat(weights), torch.cat(biases)

        def keep(name: str, weight: torch.Tensor, bias: torch.Tensor) -> None:
            self.register_buffer(f"{name}_w", weight, persistent=False)
            self.register_buffer(f"{name}_b", bias, persistent=False)

        for j in range(len(self.use)):
            keep(f"lat{j}", *folded(lambda h: h.lat[j][0], lambda h: h.lat[j][1]))
        if self.has_ctx:
            keep("ctx", *folded(lambda h: h.ctx[0], lambda h: h.ctx[1]))
        for i in range(self.depth):
            keep(f"c{i}", cat(lambda h: h.blocks[i].c.weight), cat(lambda h: h.blocks[i].c.bias))
            # one row a head: (heads, 1, 1, width), for tensors with the channels last
            keep(f"n{i}", torch.stack([h.blocks[i].n.weight.detach() for h in heads])[:, None, None],
                 torch.stack([h.blocks[i].n.bias.detach() for h in heads])[:, None, None])
            keep(f"p{i}", cat(lambda h: h.blocks[i].p.weight), cat(lambda h: h.blocks[i].p.bias))
        keep("out", *folded(lambda h: h.out[0], lambda h: h.out[1]))

    def forward(self, features: list[torch.Tensor], cls_token: torch.Tensor) -> torch.Tensor:
        dtype = self.out_w.dtype
        x = sum(F.conv2d(_unit_norm(features[i]).to(dtype), getattr(self, f"lat{j}_w"), getattr(self, f"lat{j}_b"))
                for j, i in enumerate(self.use))
        if self.has_ctx:
            ctx = F.layer_norm(cls_token, (cls_token.shape[-1],)).to(dtype)
            x = x + F.linear(ctx, self.ctx_w, self.ctx_b)[:, :, None, None]
        n, channels, rows, cols = x.shape
        width = channels // self.count
        for i in range(self.depth):
            y = F.conv2d(x, getattr(self, f"c{i}_w"), getattr(self, f"c{i}_b"), padding=1, groups=self.count)
            y = y.reshape(n, self.count, width, rows, cols).permute(0, 1, 3, 4, 2)
            y = F.layer_norm(y, (width,)) * getattr(self, f"n{i}_w") + getattr(self, f"n{i}_b")
            y = F.gelu(y.permute(0, 1, 4, 2, 3).reshape(n, channels, rows, cols))
            x = x + F.conv2d(y, getattr(self, f"p{i}_w"), getattr(self, f"p{i}_b"), groups=self.count)
        y = _unit_norm(x.reshape(n * self.count, width, rows, cols)).reshape(n, channels, rows, cols)
        return F.conv2d(y, self.out_w, self.out_b, groups=self.count)


# --------------------------------------------------------------------------- #
# The whole network
# --------------------------------------------------------------------------- #

def grid_within(most: int, h: int, w: int) -> tuple[int, int]:
    """``(rows, cols)`` of a patch grid in the shape of an ``h x w`` picture: about *most* patches, and never more."""
    s = math.sqrt(most / (h * w))
    rows, cols = (max(1, int(side * s + 0.5)) for side in (h, w))
    while rows * cols > most:           # one less on the side that was rounded up more
        if rows / (h * s) > cols / (w * s):
            rows -= 1
        else:
            cols -= 1
    return rows, cols


class SmokeMapNet(nn.Module):
    """Backbone plus head(s): ``uint8`` BGR ``[n, H, W, 3]`` in, P(smoke) ``[n, rows, cols]`` out."""

    def __init__(self, backbone: Backbone, heads: list[MapHead], side: int,
                 layers: tuple[int, ...] = DEFAULT_LAYERS) -> None:
        super().__init__()
        if not heads or not all(0 <= i < len(layers) for head in heads for i in head.use):
            raise ValueError("the heads do not fit the backbone's layers")
        if not all(0 <= i < len(backbone.blocks) for i in layers):
            raise ValueError("the backbone has too few layers for this head")
        self.backbone, self.heads = backbone, nn.ModuleList(heads)
        #: The heads as one network, on a GPU (:meth:`place`); ``None``: they run one after the other.
        self.joined: _JoinedHeads | None = None
        self.side, self.layers = int(side), tuple(layers)
        for name, value in (("mean", _MEAN), ("std", _STD)):
            self.register_buffer(name, torch.tensor(value).view(1, 3, 1, 1) * 255, persistent=False)

    @classmethod
    def from_files(cls, backbone: dict[str, torch.Tensor], head_file: dict) -> "SmokeMapNet":
        meta, net = head_file["meta"], Backbone.from_tensors(backbone)
        heads = []
        for state in head_file["heads"]:
            head = MapHead(net.dim, **meta["head"])
            head.load_state_dict(state, strict=True)
            heads.append(head)
        return cls(net, heads, side=meta["side"], layers=tuple(meta.get("layers", DEFAULT_LAYERS)))

    def place(self, device: torch.device) -> "SmokeMapNet":
        """Ready to predict on *device*.  On a GPU the backbone runs in half precision, as it
        was evaluated, and the heads as one network in half precision (P within .002 of
        float32); on the CPU everything stays in float32."""
        self.eval().requires_grad_(False).to(device)
        if device.type != "cpu":
            self.backbone.half()
            self.joined = _JoinedHeads(list(self.heads)).half().to(device)
        return self

    def input_size(self, h: int, w: int, video: bool = False) -> tuple[int, int]:
        """``(height, width)`` of the network's input for an ``h x w`` photo, or frame of a *video*."""
        s, patch = self.side / float(max(h, w)), self.backbone.patch
        rows, cols = (max(1, int(round(side * s / patch))) for side in (h, w))
        if video and rows * cols > VIDEO_PATCHES:
            rows, cols = grid_within(VIDEO_PATCHES, h, w)
        return rows * patch, cols * patch

    def fit(self, raw_bgr: np.ndarray, video: bool = False) -> np.ndarray:
        """The picture at its :meth:`input_size`: area average when it shrinks a lot, else bilinear."""
        h, w = raw_bgr.shape[:2]
        rows, cols = self.input_size(h, w, video)
        if (rows, cols) == (h, w):
            return raw_bgr
        how = cv2.INTER_AREA if rows < 0.67 * h else cv2.INTER_LINEAR
        return cv2.resize(raw_bgr, (cols, rows), interpolation=how)

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        x = bgr.permute(0, 3, 1, 2).flip(1).float()   # BGR -> RGB, on the 0-255 scale
        x = ((x - self.mean) / self.std).to(self.backbone.cls_token.dtype)
        features, cls_token = self.backbone(x, self.layers)
        if self.joined is not None:
            return torch.sigmoid(self.joined(features, cls_token).float()).mean(1)
        return torch.stack([torch.sigmoid(head(features, cls_token)) for head in self.heads]).mean(0)


# --------------------------------------------------------------------------- #
# Loading and predicting
# --------------------------------------------------------------------------- #

def _pinned(backbone_path: str | Path, head_path: str | Path) -> tuple[PinnedFile, PinnedFile]:
    return (
        PinnedFile("smoke map backbone", Path(backbone_path), SMOKE_MAP_BACKBONE_SHA256,
                   "fetch it with: python tools/fetch_smoke_map.py"),
        PinnedFile("smoke map head", Path(head_path), SMOKE_MAP_HEAD_SHA256, "it is part of the source tree"),
    )


def smoke_map_status(backbone_path: str | Path | None, head_path: str | Path | None) -> tuple[bool, str]:
    """``(usable, reason)`` for the two weight files; never raises."""
    if not backbone_path or not head_path:
        return False, "no smoke map weights path configured"
    for file in _pinned(backbone_path, head_path):
        usable, reason = file.status()
        if not usable:
            return False, reason
    return True, ""


def smoke_map_in_use(config: MLConfig | None = None) -> bool:
    """Whether runs are going to use the smoke map, from the setting and the files alone: nothing is loaded."""
    cfg = (config or MLConfig()).validate()
    return cfg.smoke_source == SMOKE_SOURCE_MAP and smoke_map_status(cfg.smoke_map_backbone, cfg.smoke_map_head)[0]


def load_smoke_map(
    backbone_path: str | Path | None, head_path: str | Path | None, device: torch.device,
) -> tuple[SmokeMapNet | None, str]:
    """Verified, cached, warmed-up smoke map on *device*, or ``(None, reason)``.  Never raises."""
    if not backbone_path or not head_path:
        return None, "no smoke map weights path configured"
    key = (str(backbone_path), str(head_path), str(device))
    with _LOCK:
        net = _NETS.get(key)
        if net is not None and smoke_map_status(backbone_path, head_path)[0]:
            return net, ""
        _NETS.pop(key, None)
        backbone_file, head_file = _pinned(backbone_path, head_path)
        head_bytes, reason = head_file.read()
        if head_bytes is None:
            return None, reason
        backbone_bytes, reason = backbone_file.read()
        if backbone_bytes is None:
            return None, reason
        try:
            saved = torch.load(io.BytesIO(head_bytes), map_location="cpu", weights_only=True)
            if saved["meta"]["backbone_sha256"] != backbone_file.sha256:
                return None, "the smoke map head was trained on another backbone"
            net = SmokeMapNet.from_files(read_safetensors(backbone_bytes), saved).place(device)
            predict_map(net, np.zeros((480, 854, 3), np.uint8), device)   # warm-up
        except Exception as exc:  # noqa: BLE001 - bad weights must not take the worker down
            logger.warning("The smoke map could not be loaded; using the next smoke source.", exc_info=True)
            return None, f"smoke map could not be loaded ({type(exc).__name__})"
        _NETS[key] = net
        return net, ""


def predict_map(net: SmokeMapNet, raw_bgr: np.ndarray, device: torch.device, video: bool = False) -> np.ndarray:
    """P(smoke) per patch of the resized raw BGR photo, or frame of a *video* that has several: ``float32``,
    ``(rows, cols)``."""
    return finish_map(start_map(net, net.fit(raw_bgr, video), device))


@torch.inference_mode()
def start_map(net: SmokeMapNet, fitted: np.ndarray, device: torch.device) -> torch.Tensor:
    """The first part of :func:`predict_map`: a GPU may still be at work on it, and the processor is free.

    *fitted*: what :meth:`SmokeMapNet.fit` made of the frame.  Doing that twice can give another size.
    """
    frame = torch.from_numpy(np.ascontiguousarray(fitted))
    out = net(frame[None].to(device))[0]
    if device.type == "mps":
        torch.mps.Event().record()      # it starts now, not when somebody waits for the result
    return out


def finish_map(started: torch.Tensor) -> np.ndarray:
    """The second part: the map itself."""
    out = started.cpu().numpy()
    if not np.isfinite(out).all():   # would read as "no smoke" further on
        raise FloatingPointError("the smoke map is not finite")
    return out


def clear_cache() -> None:
    """Forget loaded networks and file hashes (tests)."""
    with _LOCK:
        _NETS.clear()
        weights.clear_cache()
