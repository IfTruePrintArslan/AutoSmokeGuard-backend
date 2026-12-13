"""p20 b' (BPRIME_DESIGN §3, §8 T5): the anti-churn objective ``DistillLoss``, the frozen teacher, the frozen
tiles' groups, the anchor drift and the b' arms of ``train_unet`` (bpD / bpKD, ``--bprime-test-mode``)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP
from mlcore.training import train_unet as T
from tests.test_real_frames_bprime import _bprime_case, _gate_files
from tests.test_real_frames_p18 import _case

POS, CLEAN, ANC = T.GROUP_POS, T.GROUP_CLEAN, T.GROUP_ANC


def _batch(seed=0, n=4, s=16, ignore_share=0.2, groups=(POS, CLEAN, POS, CLEAN)):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, 1, s, s, generator=g) * 2.0
    teacher = torch.randn(n, 1, s, s, generator=g) * 3.0
    target = (torch.rand(n, 1, s, s, generator=g) > 0.7).float()
    target[torch.tensor([gg == CLEAN for gg in groups])] = 0.0
    ign = torch.rand(n, 1, s, s, generator=g) < ignore_share
    return logits, teacher, target, ign, torch.tensor(groups)


def test_groups_match_real_frames():
    assert (T.GROUP_POS, T.GROUP_CLEAN, T.GROUP_ANC) == (RF.GROUP_POS, RF.GROUP_CLEAN, RF.GROUP_ANC)
    assert (T.TAU_CLEAN, T.LAM_ANCHOR, T.LAM_POS, T.TEACHER_CLAMP) == (0.1, 1.0, 0.5, 9.0)
    assert T.SHIPPED_SHA256.startswith("1d2b1de1") and len(T.SHIPPED_SHA256) == 64


def test_hard_targets_and_zero_weights_equal_bce_dice_exactly():
    base, crit = T.BCEDiceLoss(), T.DistillLoss(lam_anchor=0.0, lam_pos=0.0, soft_clean=False)
    assert not crit.needs_teacher
    for seed in range(5):
        logits, teacher, target, ign, groups = _batch(seed)
        assert torch.equal(crit(logits, target, groups, teacher), base(logits, target))      # no ignore pixel
        assert torch.equal(crit(logits, target, groups), base(logits, target))               # no teacher needed
        t = target.clone()
        t[ign] = T.IGNORE_INDEX
        assert torch.equal(crit(logits, t, groups, teacher), base(logits, t))                # with ignore pixels


def test_kl_is_zero_when_the_student_is_the_teacher():
    _logits, teacher, target, _ign, groups = _batch(1)
    u = teacher.clamp(-T.TEACHER_CLAMP, T.TEACHER_CLAMP)
    assert torch.allclose(T.DistillLoss.kl(u, u), torch.zeros_like(u), atol=1e-6)
    other = u + 0.5
    assert bool((T.DistillLoss.kl(u, other) > 0).all())
    crit = T.DistillLoss()
    anc_t = torch.full_like(target, T.IGNORE_INDEX)
    anc_g = torch.full_like(groups, ANC)
    terms = crit.terms(u.clone(), anc_t, anc_g, teacher)
    assert float(terms["anchor_kl"]) == pytest.approx(0.0, abs=1e-6) and float(terms["gt"]) == 0.0
    assert float(crit.terms(other, anc_t, anc_g, teacher)["anchor_kl"]) > 0.01
    flip = crit.terms(torch.full_like(u, 4.6), anc_t, anc_g, torch.full_like(u, -4.6))     # 0.01 -> 0.99
    assert float(flip["anchor_kl"]) == pytest.approx(4.5, abs=0.1)                          # §3.2: ~4.5 nats


def test_the_up_only_term():
    crit = T.DistillLoss()
    s = 8
    target = torch.zeros(3, 1, s, s)
    target[:, :, 2:6, 2:6] = 1.0
    target[:, :, 0, :] = T.IGNORE_INDEX
    groups = torch.tensor([POS, POS, CLEAN])
    u = torch.full((3, 1, s, s), -3.0)
    u[0, :, 2:6, 2:6] = 3.0           # tile 0: shipped confirms its plume
    u[1] = -1.0                       # tile 1: shipped does not confirm (max p_t < 0.5 on y in {1, IGN})
    u[2] = 3.0                        # tile 2: CLEAN, shipped fires -- never in the up-only term
    above = u + 1.0
    assert float(crit.terms(above, target, groups, u)["pos_kl"]) == 0.0       # z >= u everywhere: nothing
    below = u - 1.0
    t = crit.terms(below, target, groups, u)
    k = T.DistillLoss.kl(u, below)[0, :, 2:6, 2:6].mean()
    assert float(t["pos_kl"]) == pytest.approx(float(k), rel=1e-6)            # only tile 0's confirmed pixels
    unconfirmed = crit.terms(below, target, torch.tensor([CLEAN, POS, CLEAN]), u)
    assert float(unconfirmed["pos_kl"]) == 0.0                                 # tile 1 alone: shipped quiet
    mixed = below.clone()
    mixed[0, :, 2:4, 2:6] = u[0, :, 2:4, 2:6] + 2.0                            # half the plume above shipped
    t2 = crit.terms(mixed, target, groups, u)
    k2 = T.DistillLoss.kl(u, mixed)[0, :, 4:6, 2:6].mean()
    assert float(t2["pos_kl"]) == pytest.approx(float(k2), rel=1e-6)
    ign_only = torch.full((1, 1, s, s), T.IGNORE_INDEX)                       # an IGN pixel shipped confirms counts
    ui = torch.full((1, 1, s, s), 2.0)
    assert float(crit.terms(ui - 1.0, ign_only, torch.tensor([POS]), ui)["pos_kl"]) > 0


def test_anchor_pixels_stay_out_of_the_gt_term_and_the_soft_clean_target():
    crit = T.DistillLoss()
    logits, teacher, target, ign, _g = _batch(3)
    groups = torch.tensor([POS, CLEAN, ANC, CLEAN])
    t = target.clone()
    t[ign] = T.IGNORE_INDEX
    t[2] = T.IGNORE_INDEX                                                       # an anchor's stored label
    other = logits.clone()
    other[2] = torch.randn(1, 16, 16) * 9.0
    assert torch.equal(crit.terms(logits, t, groups, teacher)["gt"], crit.terms(other, t, groups, teacher)["gt"])
    u = teacher.clamp(-9.0, 9.0)
    valid = (t != T.IGNORE_INDEX) & (groups.view(-1, 1, 1, 1) != ANC)
    y = torch.where(valid, t, torch.zeros_like(t))
    yhat = torch.where(y >= 0.5, torch.ones_like(y), torch.minimum(torch.sigmoid(u), torch.tensor(0.1)))
    assert bool((yhat[valid & (y == 0)] <= 0.1).all())
    bce = nn.functional.binary_cross_entropy_with_logits(logits[valid], yhat[valid])
    p = torch.sigmoid(logits)[valid]
    dice = (2.0 * (p * y[valid]).sum() + 1.0) / (p.sum() + y[valid].sum() + 1.0)
    got = crit.terms(logits, t, groups, teacher)["gt"]
    assert float(got) == pytest.approx(float(0.5 * bce + 0.5 * (1.0 - dice)), rel=1e-5)
    hard = T.DistillLoss(lam_anchor=0.0, lam_pos=0.0, soft_clean=False)
    assert torch.equal(hard(logits, t, groups, teacher), T.BCEDiceLoss()(logits, t))   # anchors already all IGN
    all_anc = crit.terms(logits, torch.full_like(t, T.IGNORE_INDEX), torch.full((4,), ANC), teacher)
    assert float(all_anc["gt"]) == 0.0 and float(all_anc["loss"]) == pytest.approx(float(all_anc["anchor_kl"]))


def test_gradient_signs():
    crit = T.DistillLoss()
    s = 4
    u = torch.zeros(3, 1, s, s)
    u[0] = -3.0                                       # CLEAN tile: shipped quiet (p_t 0.047)
    u[1] = 0.0                                        # ANC tile
    u[2] = 2.0                                        # POS tile, plume pixels, shipped confirms
    target = torch.zeros(3, 1, s, s)
    target[1] = T.IGNORE_INDEX
    target[2] = 1.0
    groups = torch.tensor([CLEAN, ANC, POS])
    z = torch.zeros(3, 1, s, s)
    z[0] = 1.0                                        # above the teacher on a clean tile
    z[1, :, :2] = 2.0                                 # above the teacher on half the anchor ...
    z[1, :, 2:] = -2.0                                # ... below on the other half
    z[2] = -1.0                                       # below the teacher on a GT-smoke pixel
    z.requires_grad_(True)
    crit(z, target, groups, u).backward()
    g = z.grad
    assert bool((g[0] > 0).all())                      # descent pushes the clean pixel down
    assert bool((g[1, :, :2] > 0).all()) and bool((g[1, :, 2:] < 0).all())     # the anchor springs to shipped
    assert bool((g[2] < 0).all())                      # GT smoke and the up-only term push it up


def test_the_teacher_is_frozen_and_its_sha_checked(tmp_path):
    path = _teacher(tmp_path)
    sha = RP._sha256(path)
    with pytest.raises(ValueError, match="sha256"):
        T.load_teacher(path, 8, "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        T.load_teacher(path, 8, sha[:12])                                      # a prefix is no custody
    with pytest.raises(ValueError, match="base"):
        T.load_teacher(path, 16, sha)
    teacher, rec = T.load_teacher(path, 8, sha)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert rec["sha256"] == sha


def test_frozen_tiles_carry_groups_and_p18_digests_are_unchanged(tmp_path):
    _case(tmp_path)
    idx = tmp_path / "p18" / "index.json"
    shares = {k: v for k, v in RF.P7_MIXES["p18A"].items() if k != "v2"}
    plain = T.freeze_tiles(RF.RealFrameTiles(idx, "val", shares, 10, 1338, resample=False), RF.P7_TILE)
    assert plain.digest() == "e6a12e5e0df9a03ac08c51ab561f9d7bd672a8883d070877e550bed60e5b200f"   # pre-T5 value
    assert plain.groups is None and len(plain[0]) == 2
    grouped = T.freeze_tiles(RF.RealFrameTiles(idx, "val", shares, 10, 1338, resample=False, return_group=True),
                             RF.P7_TILE)
    assert grouped.digest() != plain.digest() and np.array_equal(grouped.images, plain.images)
    x, y, grp = grouped[0]
    assert torch.equal(x, plain[0][0]) and torch.equal(y, plain[0][1]) and grp in (POS, CLEAN)
    assert list(grouped.groups) == [RF.KIND_GROUP[k] for k, *_r in RF.RealFrameTiles(
        idx, "val", shares, 10, 1338, resample=False)._plan]


def test_anchor_drift():
    s = np.array([0.9, 0.05, 0.6, 0.2, 0.01])
    t = np.array([0.05, 0.02, 0.7, 0.8, 0.03])
    d = T.anchor_drift(s, t)
    assert d["n"] == 5 and d["new_fire"] == pytest.approx(1 / 5) and d["quiet"] == 3
    assert d["new_fire_of_quiet"] == pytest.approx(1 / 3) and d["lost_conf"] == pytest.approx(1 / 5)
    assert d["spearman"] == pytest.approx(0.5)          # ranks (4, 1, 3, 2, 0) vs (2, 0, 3, 4, 1)
    assert T.anchor_drift(t, t)["spearman"] == pytest.approx(1.0) and T.anchor_drift(t, t)["new_fire"] == 0.0
    assert T.anchor_drift(np.ones(3), t[:3])["spearman"] is None


# --------------------------------------------------------------------------- #
# the b' arms of train()
# --------------------------------------------------------------------------- #

def _teacher(tmp_path, base=8, seed=0):
    from mlcore.model import SmokeUNet

    torch.manual_seed(seed)
    m = SmokeUNet(in_ch=3, base=base)
    p = tmp_path / f"teacher_b{base}_{seed}.pt"
    torch.save({"state_dict": m.state_dict(), "arch": "SmokeUNet", "base": base}, str(p))
    return p


def _run(T_, tmp_path, opts, distill, **kw):
    init = distill["teacher"] if distill else _teacher(tmp_path, seed=1)     # init = the teacher, as b' does
    args = dict(dataset_root=tmp_path, out_path=tmp_path / "cand.pt", epochs=2, batch_size=4, limit=40,
                warmup_epochs=1, data_source="real_frames", composite=opts, select="val_objective", patience=1000,
                base=8, init_weights=init, distill=distill, bprime_test_mode=True, lr=1e-4)
    args.update(kw)
    return T_.train(**args)


def test_train_unet_bprime_arms(tmp_path, monkeypatch):
    """bpKD and bpD on a toy b' index: the gates are never waived; the arm's flags must agree with its mix; the
    test mode refuses a b' candidate path; outside it the teacher and the init must be shipped; the checkpoint
    records the distill config, the teacher sha and each epoch's anchor drift."""
    _res, _idx, args = _bprime_case(tmp_path)
    index = args[6]
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps({"kept": ["p_train", "p_val"], "toy": False}))
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    sha = RP._sha256(teacher)
    opts = {"index": str(index), "kept": str(kept), "mix": "bpKD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": sha, "lam_anchor": 1.0, "lam_pos": 0.5, "tau_clean": 0.1,
          "hard_targets": False}
    d = {**kd, "lam_anchor": 0.0, "lam_pos": 0.0, "hard_targets": True}
    with pytest.raises(RF.BPrimeGateError, match="g7_bprime.json missing"):
        _run(T, tmp_path, opts, kd)
    _gate_files(index)
    with pytest.raises(ValueError, match="need distill"):
        _run(T, tmp_path, opts, None)
    with pytest.raises(ValueError, match="bpKD trains with"):
        _run(T, tmp_path, opts, {**kd, "hard_targets": True})
    with pytest.raises(ValueError, match="bpKD trains with"):
        _run(T, tmp_path, opts, {**kd, "lam_anchor": 0.0})
    with pytest.raises(ValueError, match="bpD requires --hard-targets --lam-anchor 0 --lam-pos 0"):
        _run(T, tmp_path, {**opts, "mix": "bpD"}, {**d, "lam_pos": 0.5})
    with pytest.raises(ValueError, match="bpD requires"):
        _run(T, tmp_path, {**opts, "mix": "bpD"}, {**d, "hard_targets": False})
    with pytest.raises(ValueError, match="val_objective"):
        _run(T, tmp_path, opts, kd, select="val_loss")
    with pytest.raises(ValueError, match="val_objective"):
        _run(T, tmp_path, {**opts, "mix": "p18A"}, None, select="val_objective", bprime_test_mode=False)
    with pytest.raises(ValueError, match="b' mixes only"):
        _run(T, tmp_path, {**opts, "mix": "p18A"}, kd, select="val_loss", bprime_test_mode=False)
    with pytest.raises(ValueError, match="refuses to write a b' candidate"):
        _run(T, tmp_path, opts, kd, out_path=tmp_path / "p20" / "models" / "x.pt")
    with pytest.raises(ValueError, match="refuses to write a b' candidate"):
        _run(T, tmp_path, opts, kd, out_path=tmp_path / "smoke_unet.candidate_bpKD_a100.pt")
    with pytest.raises(ValueError, match="sha256"):
        _run(T, tmp_path, opts, {**kd, "teacher_sha": "f" * 64})
    with pytest.raises(ValueError, match="shipped"):
        _run(T, tmp_path, opts, kd, bprime_test_mode=False)                 # a toy teacher is not shipped
    with pytest.raises(ValueError, match="p18 mixes only"):
        _run(T, tmp_path, opts, kd, p18_test_mode=True)

    summary = _run(T, tmp_path, opts, kd)
    blob = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    dist = man["distill"]
    assert dist["teacher"]["sha256"] == sha and dist["lam_anchor"] == 1.0 and dist["lam_pos"] == 0.5
    assert dist["tau_clean"] == 0.1 and dist["soft_clean"] and not dist["hard_targets"]
    assert dist["teacher_clamp"] == 9.0 and dist["test_mode"] is True
    assert man["select"] == "val_objective" and man["train"]["mix"] == "bpKD"
    assert man["train"]["bprime"]["gates"]["index_sha256"] == RP._sha256(index)
    assert man["train"]["alloc"]["anc"] == 8 and sum(man["train"]["alloc"].values()) == 40
    assert man["val"]["anchor_val"]["tiles"] == 10 and man["val"]["real_tiles"] == 10
    assert "anc" not in man["val"]["alloc"] and man["val"]["anchor_val"]["alloc"] == {"anc": 10}
    assert man["val"]["anchor_val"]["frozen_sha256"] != man["val"]["frozen_sha256"]
    hist = summary["history"]
    assert len(hist) == 2
    for h in hist:
        dr = h["anchor_drift"]
        assert dr["n"] == 10 and 0.0 <= dr["new_fire"] <= 1.0 and 0.0 <= dr["lost_conf"] <= 1.0
        obj = h["val_loss"] + 0.5 * h["val_kl_pos"] + 1.0 * h["val_kl_anchor"]
        assert h["val_objective"] == pytest.approx(obj, abs=2e-6)
        assert set(h["train_terms"]) == {"gt", "anchor_kl", "pos_kl"} and h["groups"]["ANC"] == 8
    assert summary["best_val_objective"] == pytest.approx(min(h["val_objective"] for h in hist), abs=1e-6)
    assert blob["metrics"]["val_objective"] == summary["best_val_objective"]

    out_d = tmp_path / "cand_d.pt"
    sd = _run(T, tmp_path, {**opts, "mix": "bpD", "train": 4000}, d, out_path=out_d, epochs=1)
    md = torch.load(str(out_d), map_location="cpu", weights_only=False)["dataset_manifest"]
    assert md["distill"]["hard_targets"] and md["distill"]["lam_anchor"] == 0.0 and "anc" not in md["train"]["alloc"]
    h = sd["history"][0]
    assert h["val_objective"] == h["val_loss"] and h["anchor_drift"]["n"] == 10        # scored, no loss

    cli = T._build_arg_parser().parse_args(
        ["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "bpD",
         "--distill-teacher", "t.pt", "--distill-sha", sha, "--hard-targets", "--lam-anchor", "0", "--lam-pos", "0",
         "--select", "val_objective", "--bprime-test-mode"])
    assert cli.real_mix == "bpD" and cli.hard_targets and cli.lam_anchor == 0.0 and cli.bprime_test_mode
    with pytest.raises(SystemExit):
        T.main(["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p18A",
                "--lam-anchor", "1"])
    with pytest.raises(SystemExit):
        T.main(["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "bpKD"])
