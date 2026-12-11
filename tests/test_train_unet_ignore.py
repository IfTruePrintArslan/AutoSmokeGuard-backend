"""
The composite round-4 ignore band in training (``mlcore.training.train_unet``).

* a batch without ignored pixels gets exactly the original BCE + Dice;
* ignored pixels take no part in the loss (value or gradient) or in the
  validation confusion matrix;
* only a dataset that declares an ``ignore_value`` decodes it; every other
  dataset sees the round-3 binary target;
* frozen validation tiles keep their round-3 digest when they carry no band.
"""
import hashlib

import numpy as np
import torch
from torch import nn

from mlcore.training import train_unet as T


def _batch(seed=0, n=3, s=16, ignore_share=0.2):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, 1, s, s, generator=g) * 2.0
    target = (torch.rand(n, 1, s, s, generator=g) > 0.7).float()
    ign = torch.rand(n, 1, s, s, generator=g) < ignore_share
    return logits, target, ign


def _reference(logits, target, smooth=1.0, w=0.5):
    """The round-3 BCEDiceLoss.forward, verbatim."""
    bce = nn.BCEWithLogitsLoss()(logits, target)
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum()
    denominator = probs.sum() + target.sum()
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return w * bce + (1.0 - w) * (1.0 - dice)


def test_loss_without_ignore_is_bit_identical_to_round_3():
    crit = T.BCEDiceLoss()
    for seed in range(5):
        logits, target, _ = _batch(seed)
        assert torch.equal(crit(logits, target), _reference(logits, target))


def test_ignored_pixels_take_no_part_in_the_loss():
    crit = T.BCEDiceLoss()
    logits, target, ign = _batch(1)
    t = target.clone()
    t[ign] = T.IGNORE_INDEX
    valid = ~ign
    # value: BCE is the mean over the valid pixels, Dice is summed over them only
    bce = nn.functional.binary_cross_entropy_with_logits(logits[valid], target[valid])
    p = torch.sigmoid(logits)[valid]
    dice = (2.0 * (p * target[valid]).sum() + 1.0) / (p.sum() + target[valid].sum() + 1.0)
    assert torch.allclose(crit(logits, t), 0.5 * bce + 0.5 * (1.0 - dice), atol=1e-6)
    # anything predicted on an ignored pixel changes nothing, and gets no gradient
    other = logits.clone()
    other[ign] = torch.randn(int(ign.sum())) * 9.0
    assert torch.allclose(crit(other, t), crit(logits, t), atol=1e-6)
    x = logits.clone().requires_grad_(True)
    crit(x, t).backward()
    assert torch.all(x.grad[ign] == 0) and torch.any(x.grad[valid] != 0)


def test_confusion_matrix_skips_ignored_pixels():
    _logits, target, ign = _batch(2)
    probs = torch.rand(target.shape, generator=torch.Generator().manual_seed(9))
    t = target.clone()
    t[ign] = T.IGNORE_INDEX
    a, b = T.ConfusionAccumulator(), T.ConfusionAccumulator()
    a.update(probs, t, 0.5)
    keep = (~ign).float()
    b.update(probs * keep, target * keep, 0.5)           # ignored pixels as certain true negatives ...
    assert a.tp == b.tp and a.fp == b.fp and a.fn == b.fn
    assert a.tn == b.tn - float(ign.sum())               # ... except they are not counted at all
    assert a.tp + a.fp + a.fn + a.tn == float((~ign).sum())


class _Tiles(T.SmokeSegDataset):
    def __init__(self, ignore_value=None):
        self.ignore_value = ignore_value
        self.augment = False
        self.size = 8

    def __len__(self):
        return 1

    def _read(self, index):
        mask = np.zeros((8, 8), np.uint8)
        mask[:2] = 255
        mask[2:4] = T.MASK_IGNORE
        return np.zeros((8, 8, 3), np.uint8), mask


def test_only_a_dataset_that_declares_the_band_decodes_it():
    _x, plain = _Tiles()[0]
    assert set(plain.unique().tolist()) == {0.0, 1.0} and float(plain[0, 2:4].sum()) == 0.0   # round-3 view
    _x, banded = _Tiles(T.MASK_IGNORE)[0]
    assert (banded[0, 2:4] == T.IGNORE_INDEX).all() and (banded[0, :2] == 1.0).all() and (banded[0, 4:] == 0).all()


def test_frozen_digest_is_unchanged_without_a_band():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (3, 8, 8, 3), dtype=np.uint8)
    masks = np.stack([np.packbits(rng.random(64) > 0.5) for _ in range(3)])
    h = hashlib.sha256()
    h.update(images.tobytes())
    h.update(masks.tobytes())
    r3 = h.hexdigest()                                    # the round-3 digest: images + packed masks
    assert T.FrozenTiles(images, masks, 8).digest() == r3
    assert T.FrozenTiles(images, masks, 8, ignore_packed=np.zeros_like(masks)).digest() == r3
    band = np.zeros_like(masks)
    band[0, 0] = 0b1000_0000
    banded = T.FrozenTiles(images, masks, 8, ignore_packed=band)
    assert banded.digest() != r3
    _img, m = banded._read(0)
    if not (np.unpackbits(masks[0])[0]):
        assert m[0, 0] == T.MASK_IGNORE
