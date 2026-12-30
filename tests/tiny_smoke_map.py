"""
Small random networks and pictures for the smoke map's tests: numpy only.

The values come from ``numpy.random.RandomState``, whose stream never changes, so a
network need not be stored: ``fixtures/smoke_map/reference.npz`` holds only what the
original implementations answer when they are given these tensors and pictures.
"""
import hashlib
import json

import numpy as np

#: ``layers``: blocks whose output the head may use; ``gated``: the "plus" version's MLP.
BACKBONES = {
    'plain': {'dim': 128, 'depth': 4, 'hidden': 512, 'gated': False, 'layers': (1, 2, 3)},
    'plus': {'dim': 64, 'depth': 12, 'hidden': 96, 'gated': True, 'layers': (3, 7, 11)},
}
#: Head settings as they stand in a head file.
HEADS = {
    'plain': {'use': (0, 1, 2), 'hid': 24, 'depth': 2, 'ctx': False},
    'plus': {'use': (2,), 'hid': 16, 'depth': 1, 'ctx': True},
}
#: Settings of a head of the motion reader (``mlcore.smoke_motion``), on the ``plain`` backbone.
MOTION_HEAD = {'hid': 24, 'depth': 2, 'rgb': True, 'motion': True}
SIDE = 160
#: height, width: input sizes of a network with that ``SIDE``.  None is resized, because
#: OpenCV rounds a resized picture differently from one platform to the next.
PICTURES = {'wide': (96, 160), 'portrait': (160, 96), 'square': (160, 160)}


def _filled(shapes, seed):
    """Random values of the *shapes* (name -> shape), in the order of the names."""
    rng = np.random.RandomState(seed)
    out = {}
    for name in sorted(shapes):
        shape = shapes[name]
        values = rng.standard_normal(shape)
        if 'gamma' in name:
            values = 0.4 + 0.1 * values
        elif name.endswith('weight') and len(shape) == 1:      # LayerNorm
            values = 1 + 0.2 * values
        elif name.endswith('bias'):
            values = 0.1 * values
        else:
            values = values / np.sqrt(np.prod(shape[1:]))
        out[name] = values.astype(np.float32)
    return out


def backbone(kind, seed=1):
    """Tensors of a DINOv3 vision transformer, under the published names."""
    spec = BACKBONES[kind]
    d, hidden = spec['dim'], spec['hidden']
    shapes = {'patch_embed.proj.weight': (d, 3, 16, 16), 'patch_embed.proj.bias': (d,),
              'cls_token': (1, 1, d), 'reg_token': (1, 4, d), 'norm.weight': (d,), 'norm.bias': (d,)}
    for i in range(spec['depth']):
        block = {'norm1.weight': (d,), 'norm1.bias': (d,), 'norm2.weight': (d,), 'norm2.bias': (d,),
                 'attn.qkv.weight': (3 * d, d), 'attn.proj.weight': (d, d), 'attn.proj.bias': (d,),
                 'gamma_1': (d,), 'gamma_2': (d,), 'mlp.fc2.weight': (d, hidden), 'mlp.fc2.bias': (d,)}
        for name in ('fc1_g', 'fc1_x') if spec['gated'] else ('fc1',):
            block |= {f'mlp.{name}.weight': (hidden, d), f'mlp.{name}.bias': (hidden,)}
        shapes |= {f'blocks.{i}.{name}': shape for name, shape in block.items()}
    return _filled(shapes, seed)


def head(kind, seed=2):
    """State dict of a head on :func:`backbone`'s features."""
    d, spec = BACKBONES[kind]['dim'], HEADS[kind]
    hid = spec['hid']
    shapes = {'out.0.weight': (hid,), 'out.0.bias': (hid,), 'out.1.weight': (1, hid, 1, 1), 'out.1.bias': (1,)}
    for i in range(len(spec['use'])):
        shapes |= {f'lat.{i}.0.weight': (d,), f'lat.{i}.0.bias': (d,),
                   f'lat.{i}.1.weight': (hid, d, 1, 1), f'lat.{i}.1.bias': (hid,)}
    for i in range(spec['depth']):
        shapes |= {f'blocks.{i}.c.weight': (hid, hid, 3, 3), f'blocks.{i}.c.bias': (hid,),
                   f'blocks.{i}.n.weight': (hid,), f'blocks.{i}.n.bias': (hid,),
                   f'blocks.{i}.p.weight': (hid, hid, 1, 1), f'blocks.{i}.p.bias': (hid,)}
    if spec['ctx']:
        shapes |= {'ctx.0.weight': (d,), 'ctx.0.bias': (d,), 'ctx.1.weight': (hid, d), 'ctx.1.bias': (hid,)}
    return _filled(shapes, seed)


def motion_head(seed=4):
    """State dict of a head of the motion reader on the ``plain`` backbone's features."""
    d, hid = BACKBONES['plain']['dim'], MOTION_HEAD['hid']
    shapes = {'n.weight': (hid, 2, 3, 3), 'n.bias': (hid,),
              'out.0.weight': (hid,), 'out.0.bias': (hid,), 'out.1.weight': (1, hid, 1, 1), 'out.1.bias': (1,)}
    for i in range(3):
        for part in ('rgb', 'mot'):
            shapes |= {f'{part}.{i}.0.weight': (d,), f'{part}.{i}.0.bias': (d,),
                       f'{part}.{i}.1.weight': (hid, d, 1, 1), f'{part}.{i}.1.bias': (hid,)}
    for i in range(MOTION_HEAD['depth']):
        shapes |= {f'blocks.{i}.c.weight': (hid, hid, 3, 3), f'blocks.{i}.c.bias': (hid,),
                   f'blocks.{i}.n.weight': (hid,), f'blocks.{i}.n.bias': (hid,),
                   f'blocks.{i}.p.weight': (hid, hid, 1, 1), f'blocks.{i}.p.bias': (hid,)}
    return {**_filled(shapes, seed), 'a': np.array([0.8 + 0.1 * (seed % 4)], np.float32)}


def picture(height, width, seed=3):
    """A smooth coloured BGR picture (a few waves)."""
    rng = np.random.RandomState(seed)
    y, x = np.mgrid[:height, :width] / float(max(height, width))
    channels = []
    for _ in range(3):
        waves = [np.sin(2 * np.pi * (fy * y + fx * x) + phase) for fy, fx, phase in rng.uniform(0.5, 4, (4, 3))]
        channels.append(sum(waves) / 4)
    return np.clip(127.5 + 120 * np.stack(channels, axis=-1), 0, 255).round().astype(np.uint8)


def safetensors(tensors):
    """The *tensors* as the bytes of a ``safetensors`` file."""
    header, values, at = {}, [], 0
    for name, tensor in tensors.items():
        raw = tensor.tobytes()
        header[name] = {'dtype': {'float32': 'F32', 'float16': 'F16'}[tensor.dtype.name],
                        'shape': list(tensor.shape), 'data_offsets': [at, at + len(raw)]}
        values.append(raw)
        at += len(raw)
    return pack(header, b''.join(values))


def pack(header, values, length=None):
    """A file with this *header* (JSON object or raw bytes); *length* overrides its stated size."""
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    return (len(raw) if length is None else length).to_bytes(8, 'little') + raw + values


def sha256(data):
    return hashlib.sha256(data).hexdigest()
