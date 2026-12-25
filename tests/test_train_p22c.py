"""P21_PLAN A10 (p22cKD): L_max = softplus(max over a clean tile's non-ignore pixels of the logit), no term on smoky
or anchor tiles, off (and byte-identical) for every other mix."""

from __future__ import annotations

import math

import pytest
import torch

from mlcore.training import real_frames as RF
from mlcore.training import train_unet as T

IGN = T.IGNORE_INDEX


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    z = (torch.randn(4, 1, 8, 8, generator=g) * 2).requires_grad_(True)
    y = torch.zeros(4, 1, 8, 8)
    y[1, 0, 2:4, 2:4] = 1.0                      # tile 1: smoky
    y[3] = IGN                                   # tile 3: an anchor (all ignore)
    y[0, 0, 0, 0] = IGN                          # tile 0 clean with one ignore pixel
    grp = torch.tensor([RF.GROUP_CLEAN, RF.GROUP_POS, RF.GROUP_CLEAN, RF.GROUP_ANC])
    return z, y, grp


def test_max_term_is_softplus_of_the_clean_tiles_max():
    z, y, grp = _batch()
    got = T.DistillLoss.max_term(z, y, grp)
    want = torch.stack([torch.nn.functional.softplus(z[2].max()),
                        torch.nn.functional.softplus(z[0].flatten()[1:].max())]).mean()
    assert torch.allclose(got, want)
    z1 = torch.full((1, 1, 4, 4), -2.0)
    z1[0, 0, 1, 2] = 1.5
    one = T.DistillLoss.max_term(z1, torch.zeros(1, 1, 4, 4), torch.tensor([RF.GROUP_CLEAN]))
    assert math.isclose(float(one), math.log1p(math.exp(1.5)), rel_tol=1e-6)


def test_ignore_pixels_are_excluded_and_smoky_and_anchor_tiles_have_no_gradient():
    z, y, grp = _batch()
    z.data[0, 0, 0, 0] = 50.0                    # the ignore pixel is the loudest: it must not count
    T.DistillLoss.max_term(z, y, grp).backward()
    assert z.grad[1].abs().sum() == 0 and z.grad[3].abs().sum() == 0 and z.grad[0, 0, 0, 0] == 0
    assert z.grad[0].abs().sum() > 0 and z.grad[2].abs().sum() > 0
    assert float(T.DistillLoss.max_term(z, y, grp)) < 20
    none = T.DistillLoss.max_term(z.detach(), y, torch.tensor([RF.GROUP_POS] * 3 + [RF.GROUP_ANC]).clamp(0, 2))
    assert float(none) >= 0                       # tile 0 / 2 as POS-group but no label-1: still a clean GT tile


def test_p22c_term_is_off_unless_asked_and_other_losses_are_unchanged():
    z, y, grp = _batch(3)
    u = torch.randn_like(z)
    base = T.DistillLoss()
    t = base.terms(z, y, grp, u)
    assert "max" not in t and "lam_max" not in base.config()
    on = T.DistillLoss(lam_max=1.0).terms(z, y, grp, u)
    assert torch.allclose(on["loss"], t["loss"] + on["max"]) and T.DistillLoss(lam_max=1.0).config()["lam_max"] == 1.0
    assert torch.equal(on["gt"], t["gt"]) and torch.equal(on["anchor_kl"], t["anchor_kl"])
    # p22bKD's loss on a fixed seed batch: exactly the objective the p22a / p22b runs used (no lam_max)
    ref = T.DistillLoss(tau_clean=0.1, lam_anchor=1.0, lam_pos=0.5).terms(z, y, grp, u)["loss"]
    assert torch.equal(ref, t["loss"])
    with pytest.raises(ValueError):
        T.DistillLoss(lam_max=-1.0)


def test_p22c_mix_is_p22b_and_rejects_lam_max_elsewhere():
    assert RF.P22_MIXES["p22cKD"] == RF.P22_MIXES["p22bKD"] and "p22cKD" in T.DESIGN_MIXES and T.LAM_MAX == 1.0
    assert set(RF.P21_MIXES) == {"p21KD", RF.P21A_MIX}
