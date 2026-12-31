"""
The smoke map's network and weight files (``mlcore.smoke_map``, ``mlcore.weights``).

The network re-declares a published vision transformer and the head it was trained
with, so what matters is that it answers like the originals.  ``fixtures/smoke_map/``
holds their answers for the small random networks of ``tiny_smoke_map.py`` and, for one
picture, those of the published backbone (checked only where that 86 MB file is on
disk; CI does not have it).

The loader accepts only files whose bytes match a pin, never runs code from them and
never raises: a reason comes back instead, and the pipeline uses another smoke source.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlcore import smoke_map, weights
from mlcore.config import (
    SMOKE_MAP_BACKBONE,
    SMOKE_MAP_BACKBONE_SHA256,
    SMOKE_MAP_BACKBONE_SIZE_BYTES,
    SMOKE_MAP_HEAD,
    SMOKE_MAP_HEAD_SHA256,
)
from mlcore.smoke_map import (
    Backbone,
    SmokeMapNet,
    finish_map,
    load_smoke_map,
    predict_map,
    smoke_map_status,
    start_map,
)
from mlcore.weights import read_safetensors

from . import tiny_smoke_map as tiny

CPU = torch.device('cpu')
REFERENCE = Path(__file__).parent / 'fixtures' / 'smoke_map' / 'reference.npz'


@pytest.fixture(scope='module')
def reference():
    with np.load(REFERENCE) as data:
        return {name: data[name] for name in data.files}


def tensors(arrays):
    return {name: torch.from_numpy(values) for name, values in arrays.items()}


def head_file(kind, seeds=(2,), side=tiny.SIDE, **meta):
    spec = tiny.BACKBONES[kind]
    return {'meta': {'side': side, 'head': tiny.HEADS[kind], 'layers': spec['layers'], **meta},
            'heads': [tensors(tiny.head(kind, seed)) for seed in seeds]}


def tiny_net(kind, seeds=(2,), **kwargs):
    return SmokeMapNet.from_files(tensors(tiny.backbone(kind)), head_file(kind, seeds, **kwargs)).place(CPU)


# --------------------------------------------------------------------------- #
# the network answers like the originals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('picture', tiny.PICTURES)
@pytest.mark.parametrize('kind', tiny.BACKBONES)
def test_small_networks_answer_like_the_originals(reference, kind, picture):
    """Both kinds of transformer, a head on one or on three layers, with and without the class token."""
    want = [reference[f'{kind}/{picture}/{i}'] for i in range(2)]
    assert np.ptp(want[0]) > 0.3, 'a reference that hardly varies would show nothing'
    im = tiny.picture(*tiny.PICTURES[picture])
    first, second = (predict_map(tiny_net(kind, (seed,)), im, CPU) for seed in (2, 5))
    assert first.shape == want[0].shape and first.dtype == np.float32
    np.testing.assert_allclose(first, want[0], atol=2e-3)
    np.testing.assert_allclose(second, want[1], atol=2e-3)
    # several heads: the mean of their probabilities
    both = predict_map(tiny_net(kind, (2, 5)), im, CPU)
    np.testing.assert_allclose(both, (first + second) / 2, atol=1e-6)


def test_the_published_backbone_answers_like_the_original(reference):
    if not weights.PinnedFile('backbone', SMOKE_MAP_BACKBONE, SMOKE_MAP_BACKBONE_SHA256, '').status()[0]:
        pytest.skip('the smoke map backbone is not on disk (python tools/fetch_smoke_map.py)')
    data = SMOKE_MAP_BACKBONE.read_bytes()
    assert len(data) == SMOKE_MAP_BACKBONE_SIZE_BYTES
    net = SmokeMapNet(Backbone.from_tensors(read_safetensors(data)), [smoke_map.MapHead(384, (0,), 8, 0)], side=160)
    net.place(CPU)
    seen = []
    net.backbone.register_forward_hook(lambda _m, _a, out: seen.append(out))
    predict_map(net, tiny.picture(96, 160), CPU)
    (features, cls_token), = seen
    np.testing.assert_allclose(torch.stack([f[0, ::16] for f in features]), reference['published/features'], atol=1e-3)
    np.testing.assert_allclose(cls_token[0, ::4], reference['published/class token'], atol=1e-3)


def turned_one_by_one(rows, cols, prefix):
    """The attention as it was first written, for a grid of this size.

    Queries and keys are turned one after the other, always in float32, and the prefix tokens, which have no
    position, are cut off before and put back after it.
    """
    periods = 100.0 ** (2.0 * torch.arange(16, dtype=torch.float32) / 32)
    y, x = (2.0 * torch.arange(0.5, n, dtype=torch.float32) / n - 1.0 for n in (rows, cols))
    centres = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=-1).reshape(-1, 2, 1)
    angles = (2.0 * math.pi * centres / periods).flatten(1).repeat(1, 2)

    def turned(tokens):
        patches = tokens[:, :, prefix:]
        a, b = patches.chunk(2, dim=-1)
        return torch.cat([tokens[:, :, :prefix],
                          patches * angles.cos() + torch.cat([-b, a], dim=-1) * angles.sin()], dim=2)

    def forward(self, x, *_rotary):
        n, tokens, dim = x.shape
        q, k, v = self.qkv(x).reshape(n, tokens, 3, dim // 64, 64).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(turned(q), turned(k), v)
        return self.proj(x.transpose(1, 2).reshape(n, tokens, dim))

    return forward


@pytest.mark.parametrize('picture', tiny.PICTURES)
@pytest.mark.parametrize('kind', tiny.BACKBONES)
def test_queries_and_keys_turn_together_as_they_did_one_by_one(monkeypatch, kind, picture):
    net, im = tiny_net(kind), tiny.picture(*tiny.PICTURES[picture])
    seen = []
    net.backbone.register_forward_hook(lambda _m, _a, out: seen.append((*out[0], out[1])))
    p = predict_map(net, im, CPU)
    rows, cols = p.shape
    assert net.backbone.prefix == 5, 'the class token and four registers'
    monkeypatch.setattr(smoke_map._Attention, 'forward', turned_one_by_one(rows, cols, net.backbone.prefix))
    np.testing.assert_allclose(p, predict_map(net, im, CPU), atol=1e-5)
    now, before = seen
    torch.testing.assert_close(now, before, atol=1e-5, rtol=1e-5)
    monkeypatch.setattr(smoke_map._Attention, 'forward', turned_one_by_one(cols, rows, net.backbone.prefix))
    assert rows == cols or np.abs(p - predict_map(net, im, CPU)).max() > 1e-3, 'another grid would show'


def test_the_angles_are_float32_whatever_the_network_works_in():
    """In half precision they would be too coarse.  The last grid is kept, and serves that one alone."""
    backbone = tiny_net('plain').backbone
    full = backbone._rotary_on(6, 10, CPU, torch.float32)
    half = backbone._rotary_on(6, 10, CPU, torch.half)
    assert [table.dtype for table in half] == [torch.half] * 2
    assert all(torch.equal(rough, fine.half()) for rough, fine in zip(half, full))
    assert backbone._rotary_on(6, 10, CPU, torch.half) is half
    upright = backbone._rotary_on(10, 6, CPU, torch.half)
    assert upright[0].shape == half[0].shape and not torch.equal(upright[0], half[0]), 'as many patches, another grid'
    backbone.prefix = 1
    assert [table.shape[1] for table in backbone._rotary_on(6, 10, CPU, torch.half)] == [61, 61]


def test_the_committed_head_is_the_pinned_one_and_fits_the_backbone():
    ok, reason = weights.PinnedFile('head', SMOKE_MAP_HEAD, SMOKE_MAP_HEAD_SHA256, '').status()
    assert ok, reason
    saved = torch.load(SMOKE_MAP_HEAD, map_location='cpu', weights_only=True)
    assert saved['meta']['backbone_sha256'] == SMOKE_MAP_BACKBONE_SHA256
    assert len(saved['heads']) == 10, 'SOURCE.md and README.md say ten'
    for state in saved['heads']:
        smoke_map.MapHead(384, **saved['meta']['head']).load_state_dict(state, strict=True)


@pytest.mark.parametrize('height, width, expected', [
    (480, 854, (496, 896)), (1080, 1920, (512, 896)), (2160, 3840, (512, 896)), (480, 640, (672, 896)),
    (480, 270, (896, 512)), (1000, 20, (896, 16)), (896, 896, (896, 896)),
])
def test_input_size_long_side_fixed_both_sides_whole_patches(height, width, expected):
    net = tiny_net('plain', side=896)
    assert net.input_size(height, width) == expected
    fitted = net.fit(np.zeros((height, width, 3), np.uint8))
    assert fitted.shape == (*expected, 3)
    assert net.fit(fitted) is fitted


@pytest.mark.parametrize('frame, photo, video', [
    ((480, 854), (496, 896), (496, 896)), ((720, 1280), (496, 896), (496, 896)),
    ((1080, 1920), (512, 896), (512, 896)), ((1920, 1080), (896, 512), (896, 512)),
    ((500, 1000), (448, 896), (448, 896)),                                         # 2:1
    ((480, 640), (672, 896), (576, 784)), ((640, 480), (896, 672), (784, 576)),    # one of 37 x 49 patches is too many
    ((480, 648), (656, 896), (576, 784)),                                          # by its own shape, not 41 : 56
    ((600, 1024), (528, 896), (512, 880)), ((1080, 1620), (592, 896), (544, 832)),
    ((720, 1000), (640, 896), (576, 800)),                                         # 1,800 patches exactly
    ((1000, 1000), (896, 896), (672, 672))])
def test_a_frame_of_a_video_has_no_more_patches_than_a_wide_one(frame, photo, video):
    """Squarer ones are made smaller for it.  A photo has as many as it ever had."""
    net, picture = tiny_net('plain', side=896), np.zeros((*frame, 3), np.uint8)
    assert (net.input_size(*frame), net.input_size(*frame, video=True)) == (photo, video)
    assert (net.fit(picture).shape, net.fit(picture, video=True).shape) == ((*photo, 3), (*video, 3))
    assert video[0] * video[1] <= smoke_map.VIDEO_PATCHES * 16 * 16


def test_no_shape_of_video_has_too_many_patches_or_is_distorted():
    """Each side is within one patch of what the shape of the frame asks for."""
    net = tiny_net('plain', side=896)
    for height, width in ((h, w) for h in range(90, 2000, 37) for w in range(90, 2000, 41)):
        rows, cols = (side / 16 for side in net.input_size(height, width, video=True))
        assert rows * cols <= smoke_map.VIDEO_PATCHES
        scale = min(896 / max(height, width), (smoke_map.VIDEO_PATCHES * 256 / (height * width)) ** 0.5) / 16
        assert max(abs(rows - height * scale), abs(cols - width * scale)) <= 1, (height, width)


@pytest.mark.parametrize('height, width, how', [
    (144, 240, cv2.INTER_AREA),        # to two thirds of the height, just under the limit of 0.67
    (143, 238, cv2.INTER_LINEAR),      # just over it
    (60, 100, cv2.INTER_LINEAR)])      # enlarged
def test_a_frame_is_averaged_when_it_shrinks_a_lot_and_interpolated_otherwise(height, width, how):
    net, im = tiny_net('plain'), tiny.picture(height, width)
    other = cv2.INTER_LINEAR if how == cv2.INTER_AREA else cv2.INTER_AREA
    np.testing.assert_array_equal(net.fit(im), cv2.resize(im, (160, 96), interpolation=how))
    assert np.any(net.fit(im) != cv2.resize(im, (160, 96), interpolation=other))


# --------------------------------------------------------------------------- #
# the safetensors reader
# --------------------------------------------------------------------------- #
def test_the_reader_returns_every_tensor_unchanged():
    arrays = {'b': np.arange(6, dtype=np.float32).reshape(2, 3), 'a.weight': np.array([0.5, -2], np.float16),
              'scalar': np.array(7, np.float32)}
    data = tiny.safetensors(arrays)
    got = read_safetensors(data)
    assert set(got) == set(arrays)
    for name, values in arrays.items():
        assert got[name].dtype == {4: torch.float32, 2: torch.float16}[values.itemsize]
        np.testing.assert_array_equal(got[name].numpy(), values)


def test_the_readers_tensors_do_not_share_the_files_bytes():
    data = bytearray(tiny.safetensors({'a': np.ones(4, np.float32)}))
    got = read_safetensors(bytes(data))['a']
    got += 1                                                    # writable, and its own
    np.testing.assert_array_equal(read_safetensors(bytes(data))['a'].numpy(), 1)


def test_metadata_is_ignored():
    entry = {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}
    assert set(read_safetensors(tiny.pack({'__metadata__': {'format': 'pt'}, 'a': entry}, b'\0' * 4))) == {'a'}


def _entry(shape=(2,), offsets=(0, 8), dtype='F32', **more):
    return {'dtype': dtype, 'shape': list(shape), 'data_offsets': list(offsets), **more}


ODD_FILES = {
    'empty': b'',
    'shorter than its length field': b'\x02\0\0',
    'a header longer than the file': tiny.pack({'a': _entry()}, b'\0' * 8, length=10_000),
    'a header of 8 GB': tiny.pack({'a': _entry()}, b'\0' * 8, length=1 << 33),
    'a negative header length, if read as signed': b'\xff' * 8 + b'{}',
    'no header': tiny.pack(b'', b'\0' * 8),
    'not JSON': tiny.pack(b'{"a": ', b'\0' * 8),
    'not UTF-8': tiny.pack(b'{"\xff": 1}', b'\0' * 8),
    'a list': tiny.pack([_entry()], b'\0' * 8),
    'an entry that is no object': tiny.pack({'a': [0, 8]}, b'\0' * 8),
    'a missing field': tiny.pack({'a': {'dtype': 'F32', 'shape': [2]}}, b'\0' * 8),
    'an unknown field': tiny.pack({'a': _entry(strides=[1])}, b'\0' * 8),
    'an unexpected dtype': tiny.pack({'a': _entry(dtype='I64', shape=(1,))}, b'\0' * 8),
    'a dtype that is no string': tiny.pack({'a': _entry(dtype=['F32'])}, b'\0' * 8),
    'a negative size': tiny.pack({'a': _entry(shape=(-2,))}, b'\0' * 8),
    'a size that is no integer': tiny.pack({'a': _entry(shape=(2.0,))}, b'\0' * 8),
    'a size that is a truth value': tiny.pack({'a': _entry(shape=(2, True))}, b'\0' * 8),
    'a size that does not match its bytes': tiny.pack({'a': _entry(shape=(3,))}, b'\0' * 8),
    'three offsets': tiny.pack({'a': _entry(offsets=(0, 4, 8))}, b'\0' * 8),
    'offsets the wrong way round': tiny.pack({'a': _entry(offsets=(8, 0))}, b'\0' * 8),
    'values past the end': tiny.pack({'a': _entry(shape=(4,), offsets=(0, 16))}, b'\0' * 8),
    'an overlap': tiny.pack({'a': _entry(), 'b': _entry(offsets=(4, 12))}, b'\0' * 12),
    'a hole': tiny.pack({'a': _entry(), 'b': _entry(offsets=(12, 20))}, b'\0' * 20),
    'bytes left over': tiny.pack({'a': _entry()}, b'\0' * 9),
    'a name twice': tiny.pack(b'{"a": %b, "a": %b}' % ((json.dumps(_entry()).encode(),) * 2), b'\0' * 8),
    'no tensor': tiny.pack({}, b''),
    'only metadata': tiny.pack({'__metadata__': {}}, b''),
}


@pytest.mark.parametrize('name', ODD_FILES)
def test_the_reader_refuses_an_odd_file(name):
    with pytest.raises(ValueError):            # json and UTF-8 errors are ValueErrors too
        read_safetensors(ODD_FILES[name])


# --------------------------------------------------------------------------- #
# the loader
# --------------------------------------------------------------------------- #
_UNPICKLED = []


class _CodeInThePickle:
    def __reduce__(self):
        return (_UNPICKLED.append, (True,))


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Writes a backbone and a head file and makes them the pinned ones."""
    smoke_map.clear_cache()

    def write(backbone=None, head=None, pin=True):
        backbone_bytes = tiny.safetensors(tiny.backbone('plain')) if backbone is None else backbone
        backbone_path, head_path = tmp_path / 'backbone.safetensors', tmp_path / 'head.pt'
        backbone_path.write_bytes(backbone_bytes)
        if head is None:
            head = head_file('plain')
        if isinstance(head, dict) and 'meta' in head:
            head['meta'].setdefault('backbone_sha256', tiny.sha256(backbone_bytes))
        torch.save(head, head_path)
        if pin:
            monkeypatch.setattr(smoke_map, 'SMOKE_MAP_BACKBONE_SHA256', tiny.sha256(backbone_bytes))
            monkeypatch.setattr(smoke_map, 'SMOKE_MAP_HEAD_SHA256', tiny.sha256(head_path.read_bytes()))
        return backbone_path, head_path

    yield write
    smoke_map.clear_cache()


def test_the_loader_returns_a_warm_network_once_per_process(files, reference):
    paths = files()
    assert smoke_map_status(*paths) == (True, '')
    net, reason = load_smoke_map(*paths, CPU)
    assert reason == '' and not net.training
    im = tiny.picture(*tiny.PICTURES['wide'])
    np.testing.assert_allclose(predict_map(net, im, CPU), reference['plain/wide/0'], atol=2e-3)
    assert load_smoke_map(*paths, CPU)[0] is net


def test_every_head_of_the_file_is_loaded_and_counts_the_same(files):
    """The shipped file holds ten, from two trainings."""
    im = tiny.picture(*tiny.PICTURES['wide'])
    alone = [predict_map(tiny_net('plain', (seed,)), im, CPU) for seed in range(10)]
    net, reason = load_smoke_map(*files(head=head_file('plain', range(10))), CPU)
    assert reason == '' and len(net.heads) == 10
    np.testing.assert_allclose(predict_map(net, im, CPU), np.mean(alone, axis=0), atol=1e-6)


def test_missing_files_are_named_with_what_to_do(files, tmp_path):
    backbone, head = files()
    backbone.unlink()
    reason = 'smoke map backbone not found (backbone.safetensors); fetch it with: python tools/fetch_smoke_map.py'
    assert smoke_map_status(backbone, head) == (False, reason)
    assert load_smoke_map(backbone, head, CPU) == (None, reason)
    backbone, head = files()
    head.unlink()
    reason = 'smoke map head not found (head.pt); it is part of the source tree'
    assert smoke_map_status(backbone, head) == (False, reason)
    assert load_smoke_map(backbone, head, CPU) == (None, reason)
    for paths in ((None, head), (backbone, '')):
        assert load_smoke_map(*paths, CPU) == (None, 'no smoke map weights path configured')


@pytest.mark.parametrize('which', [0, 1], ids=['backbone', 'head'])
@pytest.mark.parametrize('damage', [lambda b: b[:-1], lambda b: b[:len(b) // 2], lambda b: b + b'\0', lambda b: b'',
                                    lambda b: b[:200] + bytes([b[200] ^ 1]) + b[201:]],
                         ids=['one byte short', 'half', 'one byte more', 'empty', 'one bit'])
def test_a_damaged_file_is_refused(files, which, damage):
    paths = files()
    paths[which].write_bytes(damage(paths[which].read_bytes()))
    for ok, reason in (smoke_map_status(*paths), load_smoke_map(*paths, CPU)):
        assert not ok
        assert reason.startswith(f'smoke map {("backbone", "head")[which]} failed the sha256 check (got ')


def test_a_file_exchanged_after_loading_is_noticed(files):
    paths = files()
    assert load_smoke_map(*paths, CPU)[0] is not None
    paths[0].write_bytes(b'something else')
    net, reason = load_smoke_map(*paths, CPU)
    assert net is None and 'sha256' in reason


def test_a_head_for_another_backbone_is_refused(files):
    paths = files(head=head_file('plain', backbone_sha256='0' * 64))
    assert load_smoke_map(*paths, CPU) == (None, 'the smoke map head was trained on another backbone')


@pytest.mark.parametrize('backbone, head', [
    (b'pinned, but not a safetensors file', None),
    (tiny.safetensors({k: v for k, v in tiny.backbone('plain').items() if k != 'norm.bias'}), None),
    (tiny.safetensors({**tiny.backbone('plain'), 'extra': np.ones(1, np.float32)}), None),
    (None, {'meta': {'side': 160}, 'heads': []}),
    (None, {**head_file('plain'), 'heads': []}),
    (None, {**head_file('plain'), 'heads': [tensors(tiny.head('plus'))]}),
    (None, head_file('plain', layers=(1, 2, 9))),
    (None, {'meta': {}, 'heads': _CodeInThePickle()}),
], ids=['not a backbone', 'a tensor missing', 'a tensor too many', 'no head settings', 'no head',
        'the tensors of another head', 'a layer the backbone lacks', 'code in the head file'])
def test_pinned_files_are_still_read_strictly_and_never_run_code(files, backbone, head):
    paths = files(backbone, head)
    net, reason = load_smoke_map(*paths, CPU)
    assert net is None and reason.startswith('smoke map could not be loaded (')
    assert _UNPICKLED == [], 'weights_only=True must never run code from the file'


def test_what_is_checked_is_what_is_loaded(files, monkeypatch):
    """Each file is read once: a swap between check and load cannot slip in."""
    paths = files()
    read = []
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda self: read.append(self.name) or original(self))
    assert load_smoke_map(*paths, CPU)[0] is not None
    assert sorted(read) == ['backbone.safetensors', 'head.pt']


def test_a_map_that_is_not_finite_is_an_error_not_a_clean_frame():
    net = tiny_net('plain')
    net.heads[0].out[1].bias.fill_(float('nan'))
    with pytest.raises(FloatingPointError):
        predict_map(net, tiny.picture(96, 160), CPU)


def test_a_map_can_be_started_now_and_finished_later():
    net, first, second = tiny_net('plain'), tiny.picture(96, 160), tiny.picture(200, 330)
    started = [start_map(net, net.fit(picture), CPU) for picture in (first, second)]
    np.testing.assert_array_equal(finish_map(started[0]), predict_map(net, first, CPU))
    np.testing.assert_array_equal(finish_map(started[1]), predict_map(net, second, CPU))


@pytest.mark.parametrize('frame, photo, video', [((480, 640), (42, 56), (36, 49)), ((600, 1024), (33, 56), (32, 55))])
def test_the_map_of_a_video_frame_is_made_on_the_smaller_picture(frame, photo, video):
    net, im = tiny_net('plain', side=896), tiny.picture(*frame)
    smaller = cv2.resize(im, (16 * video[1], 16 * video[0]), interpolation=cv2.INTER_LINEAR)
    got = predict_map(net, im, CPU, video=True)
    assert (predict_map(net, im, CPU).shape, got.shape) == (photo, video)
    np.testing.assert_array_equal(got, finish_map(start_map(net, smaller, CPU)))


def test_the_frame_is_not_changed_and_may_be_a_view():
    net, im = tiny_net('plain'), tiny.picture(200, 330)
    before = im.copy()
    np.testing.assert_array_equal(predict_map(net, im[:, ::-1][:, ::-1], CPU), predict_map(net, im, CPU))
    np.testing.assert_array_equal(im, before)
