"""The faster ways of the smoke map give the numbers of the slower ones.

On a GPU the heads, ten networks of one shape, run as one in half precision.  On the CPU
nothing changed.  Small random networks
(``tiny_smoke_map``).
"""
import pytest
import torch

from mlcore import smoke_map

from . import tiny_smoke_map as tiny


def tensors(arrays):
    return {name: torch.from_numpy(value) for name, value in arrays.items()}


def network(kind, seeds=(2, 3, 4)):
    head_file = {'meta': {'side': tiny.SIDE, 'head': tiny.HEADS[kind], 'layers': tiny.BACKBONES[kind]['layers']},
                 'heads': [tensors(tiny.head(kind, seed)) for seed in seeds]}
    return smoke_map.SmokeMapNet.from_files(tensors(tiny.backbone(kind)), head_file).eval().requires_grad_(False)


def frame(kind='wide'):
    height, width = tiny.PICTURES[kind]
    return torch.from_numpy(tiny.picture(height, width))[None]


def seen_by_heads(net, image):
    x = image.permute(0, 3, 1, 2).flip(1).float()
    return net.backbone((x - net.mean) / net.std, net.layers)


@pytest.mark.parametrize('kind', tiny.HEADS)
def test_the_joined_heads_answer_as_one_after_the_other(kind):
    net = network(kind)
    features, cls_token = seen_by_heads(net, frame())
    each = torch.stack([head(features, cls_token) for head in net.heads], dim=1)
    joined = smoke_map._JoinedHeads(list(net.heads))(features, cls_token)
    assert joined.shape == each.shape
    torch.testing.assert_close(joined, each, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('kind', tiny.HEADS)
def test_in_half_precision_p_stays_within_two_thousandths(kind):
    net = network(kind)
    features, cls_token = seen_by_heads(net, frame())
    each = torch.stack([torch.sigmoid(head(features, cls_token)) for head in net.heads]).mean(0)
    joined = smoke_map._JoinedHeads(list(net.heads)).half()(features, cls_token)
    assert float((torch.sigmoid(joined.float()).mean(1) - each).abs().max()) < 0.002


def test_on_the_cpu_nothing_is_joined_or_halved():
    net = network('plain')
    before = net(frame())
    net.place(torch.device('cpu'))
    assert net.joined is None and net.backbone.cls_token.dtype == torch.float32
    assert torch.equal(net(frame()), before)


def test_a_placed_network_on_a_gpu_uses_the_joined_heads(monkeypatch):
    """``place`` for a device that is not the CPU; the tensors themselves stay where they are."""
    net = network('plain')
    before = net(frame())
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *a, **k: self)
    net.place(torch.device('mps'))
    assert isinstance(net.joined, smoke_map._JoinedHeads) and len(net.heads) == 3
    assert float((net(frame()) - before).abs().max()) < 0.002
