"""Tests for mlcore.training.weight_avg (tiny models, no real checkpoints)."""
from __future__ import annotations

import copy
import json

import pytest
import torch
from torch import nn

from mlcore.model import SmokeUNet
from mlcore.training import weight_avg as wa

SHIP_SHA = "a" * 64


def _tiny(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 1, 1))


def _unet(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return SmokeUNet(in_ch=3, base=4)


def _meta(init=SHIP_SHA, test_mode=False, mix="bpKD", index="i1", kept="k1", record=True):
    train = {"mix": mix, "index_sha256": index, "kept_file": {"sha256": kept}}
    if record:
        train["bprime"] = {"init_sha256": init, "test_mode": test_mode, "mix": mix}
    return {"dataset_manifest": {"train": train}}


def _save(model, path, **meta):
    torch.save({"state_dict": model.state_dict(), "base": 4, **(meta or _meta())}, str(path))
    return path


@pytest.fixture(autouse=True)
def _shipped(monkeypatch):
    monkeypatch.setattr(wa, "SHIPPED_SHA256", SHIP_SHA)


def test_identical_soup_is_exact(tmp_path):
    m = _tiny(0)
    m[1].running_mean.add_(0.3)
    out = wa.soup([_save(m, tmp_path / f"{i}.pt") for i in range(3)])
    for k, v in m.state_dict().items():
        assert out[k].dtype == v.dtype and torch.equal(out[k], v)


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
    assert out["1.num_batches_tracked"].dtype == torch.long and int(out["1.num_batches_tracked"]) == 7
    assert int(wa.wise(a.state_dict(), b.state_dict(), 1.0)["1.num_batches_tracked"]) == 7


def test_mixed_architecture_refused(tmp_path):
    a = _tiny(0)
    b = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 1, 1))
    with pytest.raises(ValueError, match="architecture"):
        wa.soup([_save(a, tmp_path / "a.pt"), _save(b, tmp_path / "b.pt")])
    with pytest.raises(ValueError, match="architecture"):
        wa.wise(a.state_dict(), b.state_dict(), 0.5)


@pytest.mark.parametrize("bad, match", [
    (_meta(record=False), "no b'/p21 run record"),
    (_meta(init="b" * 64), "not the shipped"),
    (_meta(test_mode=True), "test_mode"),
    (_meta(mix="p21KD"), "differs"),
    (_meta(index="i2"), "differs"),
    (_meta(kept="k2"), "differs"),
])
def test_soup_refusals(tmp_path, bad, match):
    m = _tiny(0)
    good = _save(m, tmp_path / "a.pt", **_meta())
    other = _save(m, tmp_path / "b.pt", **bad)
    with pytest.raises(ValueError, match=match):
        wa.soup([good, other])


def test_soup_output_carries_records(tmp_path):
    ps = [_save(_unet(i), tmp_path / f"{i}.pt", **_meta()) for i in range(2)]
    out = tmp_path / "s.pt"
    assert wa.main(["soup", "--no-bn", "--out", str(out), *map(str, ps)]) == 0
    blob = torch.load(str(out), map_location="cpu", weights_only=True)
    assert len(blob["ingredients"]) == 2 and blob["ingredients"][0]["run_record"]["init_sha256"] == SHIP_SHA
    assert blob["dataset_manifest"]["train"]["mix"] == "bpKD"
    man = json.loads((tmp_path / "s.manifest.json").read_text())
    assert man["bn"]["skipped"] is True and "--no-bn" in man["bn_note"]
    assert len(man["inputs"][0]["sha256"]) == 64


def test_wise_cli_checks_ship_and_ft_init(tmp_path):
    ship = _save(_unet(0), tmp_path / "ship.pt", **{})
    sha = wa._sha256(ship)
    ft = _save(_unet(1), tmp_path / "ft.pt", **_meta(init=sha))
    wa.SHIPPED_SHA256 = sha
    out = tmp_path / "w.pt"
    assert wa.main(["wise", "--ship", str(ship), "--ft", str(ft), "--alpha", "0.5", "--no-bn",
                    "--out", str(out)]) == 0
    assert json.loads((tmp_path / "w.manifest.json").read_text())["alpha"] == 0.5
    # ship that is not the shipped model
    other = _save(_unet(2), tmp_path / "other.pt", **{})
    assert wa.main(["wise", "--ship", str(other), "--ft", str(ft), "--alpha", "0.5", "--no-bn",
                    "--out", str(tmp_path / "w2.pt")]) == 2
    # ft initialised from something else
    ft2 = _save(_unet(1), tmp_path / "ft2.pt", **_meta(init="c" * 64))
    assert wa.main(["wise", "--ship", str(ship), "--ft", str(ft2), "--alpha", "0.5", "--no-bn",
                    "--out", str(tmp_path / "w3.pt")]) == 2


def test_cli_refuses_smoke_unet(tmp_path):
    pa = _save(_unet(0), tmp_path / "a.pt", **_meta())
    out = tmp_path / "smoke_unet.pt"
    assert wa.main(["soup", "--no-bn", "--out", str(out), str(pa)]) == 2
    assert not out.exists()
    shipped = tmp_path / "shipped.pt"
    shipped.write_bytes(b"x")
    alias = tmp_path / "alias.pt"
    alias.symlink_to(shipped)
    with pytest.raises(ValueError):
        wa._refuse_protected(alias, [shipped])


def test_cli_bn_needs_inputs_unless_no_bn(tmp_path, capsys):
    pa = _save(_unet(0), tmp_path / "a.pt", **_meta())
    assert wa.main(["soup", "--out", str(tmp_path / "s.pt"), str(pa)]) == 2
    assert "--bn-index" in capsys.readouterr().err


def test_cli_runs_bn_and_records_batches_and_seed(tmp_path, monkeypatch):
    pa = _save(_unet(0), tmp_path / "a.pt", **_meta())
    (tmp_path / "idx.json").write_text("{}")
    (tmp_path / "kept.json").write_text("{}")
    seen = {}

    def fake_loader(index, kept, mix, n_batches, seed, batch_size=4):
        seen.update(mix=mix, n=n_batches, seed=seed)
        return [(torch.randn(2, 3, 32, 32) * 2 + 1, None, None) for _ in range(n_batches)]

    monkeypatch.setattr(wa, "build_bn_loader", fake_loader)
    out = tmp_path / "s.pt"
    assert wa.main(["soup", "--bn-index", str(tmp_path / "idx.json"), "--bn-kept", str(tmp_path / "kept.json"),
                    "--bn-mix", "bpKD", "--bn-batches", "3", "--out", str(out), str(pa)]) == 0
    man = json.loads((tmp_path / "s.manifest.json").read_text())
    assert man["bn"]["batches"] == 3 and man["bn"]["seed"] == 20261217 and man["bn"]["skipped"] is False
    assert seen == {"mix": "bpKD", "n": 3, "seed": 20261217}
    blob = torch.load(str(out), map_location="cpu", weights_only=True)
    orig = _unet(0).state_dict()
    assert not torch.equal(blob["state_dict"]["enc1.block.1.running_mean"] if "enc1.block.1.running_mean" in blob["state_dict"]
                           else next(v for k, v in blob["state_dict"].items() if k.endswith("running_mean")),
                           next(v for k, v in orig.items() if k.endswith("running_mean")))


def test_recalibrate_bn_changes_stats_restores_state():
    m = _tiny(0)
    bn = m[1]
    bn.momentum = 0.37
    m.eval()
    before_w, before_mean = bn.weight.detach().clone(), bn.running_mean.clone()
    loader = [torch.randn(4, 3, 8, 8) * 3 + 2 for _ in range(5)]
    assert wa.recalibrate_bn(m, loader, 3) == 3
    assert not torch.equal(bn.running_mean, before_mean)
    assert bn.momentum == 0.37 and m.training is False and torch.equal(bn.weight, before_w)
    m.train()
    wa.recalibrate_bn(m, [(torch.randn(2, 3, 8, 8), None)], 1)
    assert m.training is True


def test_recalibrate_bn_refuses_short_or_empty_loader():
    m = _tiny(0)
    m[1].momentum = 0.2
    snap = copy.deepcopy(m.state_dict())
    with pytest.raises(ValueError, match="empty"):
        wa.recalibrate_bn(m, [], 3)
    with pytest.raises(ValueError, match="2 of 5"):
        wa.recalibrate_bn(m, [torch.randn(2, 3, 8, 8)] * 2, 5)
    assert m[1].momentum == 0.2 and snap.keys() == m.state_dict().keys()
