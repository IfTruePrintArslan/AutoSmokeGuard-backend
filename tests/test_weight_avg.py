"""Tests for mlcore.training.weight_avg (tiny models, no real checkpoints)."""
from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from mlcore.training import weight_avg as wa


def _tiny(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 1, 1))


def _save(model: nn.Module, path, **meta):
    torch.save({"state_dict": model.state_dict(), "base": 4, **meta}, str(path))
    return path


def test_identical_soup_is_exact(tmp_path):
    m = _tiny(0)
    m[1].running_mean.add_(0.3)
    paths = [_save(m, tmp_path / f"{i}.pt") for i in range(3)]
    out = wa.soup(paths)
    for k, v in m.state_dict().items():
        assert out[k].dtype == v.dtype
        assert torch.equal(out[k], v)


def test_average_of_two_known_tensors(tmp_path):
    a, b = _tiny(0), _tiny(0)
    with torch.no_grad():
        a[0].weight.fill_(1.0)
        b[0].weight.fill_(3.0)
    out = wa.soup([_save(a, tmp_path / "a.pt"), _save(b, tmp_path / "b.pt")])
    assert torch.equal(out["0.weight"], torch.full_like(a[0].weight, 2.0))


def test_wise_endpoints_and_midpoint():
    ship, ft = _tiny(0).state_dict(), _tiny(1).state_dict()
    for k in ship:
        assert torch.equal(wa.wise(ship, ft, 0.0)[k], ship[k])
        if torch.is_floating_point(ship[k]):
            assert torch.equal(wa.wise(ship, ft, 1.0)[k], ft[k])
    mid = wa.wise(ship, ft, 0.5)
    assert torch.allclose(mid["0.weight"], 0.5 * (ship["0.weight"] + ft["0.weight"]), atol=1e-6)
    with pytest.raises(ValueError):
        wa.wise(ship, ft, 1.5)


def test_int_buffers_from_first(tmp_path):
    a, b = _tiny(0), _tiny(0)
    a[1].num_batches_tracked.fill_(7)
    b[1].num_batches_tracked.fill_(99)
    out = wa.soup([_save(a, tmp_path / "a.pt"), _save(b, tmp_path / "b.pt")])
    assert out["1.num_batches_tracked"].dtype == torch.long
    assert int(out["1.num_batches_tracked"]) == 7
    w = wa.wise(a.state_dict(), b.state_dict(), 1.0)
    assert int(w["1.num_batches_tracked"]) == 7


def test_mixed_architecture_refused(tmp_path):
    a = _tiny(0)
    b = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 1, 1))
    with pytest.raises(ValueError, match="architecture"):
        wa.soup([_save(a, tmp_path / "a.pt"), _save(b, tmp_path / "b.pt")])
    with pytest.raises(ValueError, match="architecture"):
        wa.wise(a.state_dict(), b.state_dict(), 0.5)


def test_different_recorded_init_refused(tmp_path):
    m = _tiny(0)
    p1 = _save(m, tmp_path / "a.pt", dataset_manifest={"bprime": {"init_sha256": "aa"}})
    p2 = _save(m, tmp_path / "b.pt", dataset_manifest={"bprime": {"init_sha256": "bb"}})
    with pytest.raises(ValueError, match="init"):
        wa.soup([p1, p2])


def test_cli_soup_wise_and_manifest(tmp_path):
    a, b = _tiny(0), _tiny(1)
    pa, pb = _save(a, tmp_path / "a.pt"), _save(b, tmp_path / "b.pt")
    assert wa.main(["soup", "--out", str(tmp_path / "s.pt"), str(pa), str(pb)]) == 0
    man = json.loads((tmp_path / "s.manifest.json").read_text())
    assert [i["path"] for i in man["inputs"]] == [str(pa), str(pb)] and len(man["inputs"][0]["sha256"]) == 64
    assert wa.main(["wise", "--ship", str(pa), "--ft", str(pb), "--alpha", "0.5", "--out",
                    str(tmp_path / "w.pt")]) == 0
    man = json.loads((tmp_path / "w.manifest.json").read_text())
    assert man["alpha"] == 0.5 and "created_at" in man


def test_cli_refuses_smoke_unet(tmp_path, capsys):
    pa = _save(_tiny(0), tmp_path / "a.pt")
    out = tmp_path / "smoke_unet.pt"
    assert wa.main(["soup", "--out", str(out), str(pa)]) == 2
    assert not out.exists()
    # a symlink or alias resolving to the shipped model is refused too
    shipped = tmp_path / "shipped.pt"
    shipped.write_bytes(b"x")
    alias = tmp_path / "alias.pt"
    alias.symlink_to(shipped)
    with pytest.raises(ValueError):
        wa._refuse_protected(alias, [shipped])


def test_recalibrate_bn_changes_stats_restores_state():
    m = _tiny(0)
    bn = m[1]
    bn.momentum = 0.37
    m.eval()
    before_w = bn.weight.detach().clone()
    before_mean = bn.running_mean.clone()
    loader = [torch.randn(4, 3, 8, 8) * 3 + 2 for _ in range(5)]
    used = wa.recalibrate_bn(m, loader, 3)
    assert used == 3
    assert not torch.equal(bn.running_mean, before_mean)
    assert bn.momentum == 0.37
    assert m.training is False
    assert torch.equal(bn.weight, before_w)
    m.train()
    wa.recalibrate_bn(m, [(torch.randn(2, 3, 8, 8), None)], 10)
    assert m.training is True
