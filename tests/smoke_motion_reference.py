"""
The training code of the motion reader, for the tests of ``mlcore/smoke_motion.py``.

The heads learnt from pictures that were made exactly like this, so the app has to make the
same ones.  This version takes the list of all sampled frames of a clip at once and sorts
whole stacks of pictures: too slow for the app, but short enough to be read.  Only names, the
layout of the lines and one list of numbers were changed: ``FEWER``.  Where the two differ, the
app is wrong.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: The patch grids of the training.
SHAPES = [(18, 32), (24, 32), (32, 18), (32, 24), (32, 32)]
#: The app takes these in their place, so that a squarer video costs no more than a wide one: at most 600 patches.
FEWER = [(18, 32), (21, 28), (32, 18), (28, 21), (24, 24)]


def small(f, work=480):
    h, w = f.shape[:2]
    s = work / max(h, w)
    if s >= 1:
        return f
    return cv2.resize(f, (max(16, round(w * s)), max(16, round(h * s))), interpolation=cv2.INTER_AREA)


def step(ga, gb):
    """Homography that maps gb onto ga, and the share of the tracked corners that follow it."""
    p = cv2.goodFeaturesToTrack(ga, 500, .008, 6)
    if p is None or len(p) < 10:
        return np.eye(3), 0.
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 10:
        return np.eye(3), 0.
    m, inl = cv2.findHomography(q[ok], p[ok], cv2.RANSAC, 1.5)
    if m is None or not np.isfinite(m).all() or abs(np.linalg.det(m[:2, :2]) - 1) > .6:
        return np.eye(3), 0.
    return m, float(inl.mean() * ok.mean())


def steady(frames, reach=4, blur=1.6):
    """The difference of every frame to the median of its aligned neighbours."""
    S = [small(f) for f in frames]
    G = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in S]
    n = len(S)
    h, w = G[0].shape
    M, cut = [np.eye(3)], [False]
    for t in range(1, n):
        m, q = step(G[t - 1], G[t])                 # frame t onto frame t - 1
        M.append(m)
        a = cv2.warpPerspective(G[t], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        cut.append(q < .15 and float(np.abs(a.astype(np.int16) - G[t - 1]).mean()) > 18)
    full, out = np.full((h, w), 255, np.uint8), []
    for t in range(n):
        near, H = [], np.eye(3)
        for u in range(t + 1, min(n, t + reach + 1)):
            if cut[u]:
                break
            H = H @ M[u]
            near.append((u, H.copy()))
        H = np.eye(3)
        for u in range(t - 1, max(-1, t - reach - 1), -1):
            if cut[u + 1]:
                break
            H = H @ np.linalg.inv(M[u + 1])
            near.append((u, H.copy()))
        if len(near) < 3:
            out.append(np.zeros((h, w, 3), np.float32))
            continue
        W, K = [], np.full((h, w), len(near), np.int16)
        for u, H in near:
            v = cv2.warpPerspective(full, H, (w, h)) < 250
            a = cv2.warpPerspective(S[u], H, (w, h))
            a[v] = S[t][v]                          # where a neighbour shows nothing it does not count as a change
            W.append(a)
            K -= v.astype(np.int16)
        W = np.sort(np.stack(W), 0)
        k = len(W)
        med = (W[(k - 1) // 2].astype(np.float32) + W[k // 2]) / 2
        d = S[t].astype(np.float32) - med
        d[K < 3] = 0
        out.append(cv2.GaussianBlur(d, (0, 0), blur))
    return out


def motion(d):
    return np.clip(128 + 127 * np.tanh(5 * d / 127), 0, 255).astype(np.uint8)


def jpeg(im, quality):
    return cv2.imdecode(cv2.imencode('.jpg', im, [1, quality])[1], 1)


def pictures(raw):
    """``(frame, motion)`` of every frame of a clip, as the network gets them."""
    shape = raw[0].shape[:2]
    fr = [small(im, 512) for im in raw]
    rows, cols = min(FEWER, key=lambda q: abs(np.log(q[0] / q[1] * shape[1] / shape[0])))
    hw = (cols * 16, rows * 16)
    return [(cv2.resize(jpeg(f, 92), hw, interpolation=cv2.INTER_AREA),
             cv2.resize(jpeg(motion(d), 95), hw, interpolation=cv2.INTER_LINEAR))
            for f, d in zip(fr, steady(fr, 5))]


def two_channels(g, rows, cols):
    """The map's logits on the network's grid: mean and maximum of each patch."""
    p = np.clip(g, 1e-4, 1 - 1e-4)
    l = np.log(p) - np.log(1 - p)                                                                       # noqa: E741
    b = cv2.resize(l, (cols * 4, rows * 4), interpolation=cv2.INTER_LINEAR).reshape(rows, 4, cols, 4)
    return np.stack([b.mean((1, 3)), b.max((1, 3))])


class LN2(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c, self.n, self.p = nn.Conv2d(d, d, 3, padding=1), LN2(d), nn.Conv2d(d, d, 1)

    def forward(self, x):
        return x + self.p(F.gelu(self.n(self.c(x))))


class Net(nn.Module):
    """One head: a logit for every patch."""

    def __init__(self, hid, depth, dim):
        super().__init__()
        self.rgb, self.mot = (nn.ModuleList([nn.Sequential(LN2(dim), nn.Conv2d(dim, hid, 1)) for _ in range(3)])
                              for _ in range(2))
        self.n = nn.Conv2d(2, hid, 3, padding=1)
        self.blocks = nn.ModuleList([Block(hid) for _ in range(depth)])
        self.out = nn.Sequential(LN2(hid), nn.Conv2d(hid, 1, 1))
        self.a = nn.Parameter(torch.ones(1))

    def forward(self, fr, fm, n):
        x = sum(m(f) for m, f in zip(self.rgb, fr)) + sum(m(f) for m, f in zip(self.mot, fm)) + self.n(n / 4)
        for b in self.blocks:
            x = b(x)
        return self.out(x)[:, 0] + self.a * n[:, 1]


def corrected(head, fr, fm, g):
    """``q``: the logits of the map *g* after one *head*, from the features of the frame and of its motion."""
    p = np.clip(g, 1e-4, 1 - 1e-4)
    l = np.log(p) - np.log(1 - p)                                                                       # noqa: E741
    n = torch.from_numpy(two_channels(g, *fr[0].shape[2:]).astype(np.float32))[None]
    that = F.interpolate((head(fr, fm, n) - head.a * n[:, 1])[:, None], size=g.shape, mode='bilinear',
                         align_corners=False)[0, 0]
    return l * float(head.a) + that.numpy()
