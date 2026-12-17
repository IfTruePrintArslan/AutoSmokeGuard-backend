"""Weight averaging for the smoke-model b' track: uniform soup, WiSE-FT interpolation, BN re-estimation.

CLI::

    python -m mlcore.training.weight_avg soup --out X.pt A.pt B.pt C.pt
    python -m mlcore.training.weight_avg wise --ship S.pt --ft F.pt --alpha 0.5 --out Y.pt

Both write a manifest JSON next to the output.  The CLI never writes the shipped model: an ``--out`` named
``smoke_unet.pt``, or resolving to the same file as the shipped model, is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

PROTECTED_NAME = "smoke_unet.pt"
_SHIPPED_REL = Path("ml_assets") / PROTECTED_NAME


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return (state_dict, metadata) of a checkpoint (a bare state_dict or a train_unet payload)."""
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        meta = {k: v for k, v in blob.items() if k != "state_dict"}
        return dict(blob["state_dict"]), meta
    return dict(blob), {}


def _find_key(obj: Any, key: str) -> Any:
    """First value stored under *key* anywhere in a nested dict/list, or None."""
    if isinstance(obj, Mapping):
        if obj.get(key) is not None:
            return obj[key]
        for v in obj.values():
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


def _check_compatible(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], what: str) -> None:
    if set(a) != set(b):
        diff = sorted(set(a) ^ set(b))[:5]
        raise ValueError(f"{what}: architecture mismatch, keys differ (e.g. {diff})")
    for k in a:
        if tuple(a[k].shape) != tuple(b[k].shape):
            raise ValueError(f"{what}: architecture mismatch at {k}: {tuple(a[k].shape)} vs {tuple(b[k].shape)}")


def _combine(states: Sequence[Mapping[str, torch.Tensor]], weights: Sequence[float]) -> dict[str, torch.Tensor]:
    first = states[0]
    out: dict[str, torch.Tensor] = {}
    for k, ref in first.items():
        if not torch.is_floating_point(ref):
            out[k] = ref.detach().clone()          # integer buffers (num_batches_tracked): from the first state
            continue
        acc = torch.zeros_like(ref, dtype=torch.float64)
        for s, w in zip(states, weights):
            acc += s[k].detach().to(torch.float64) * float(w)
        out[k] = acc.to(ref.dtype)
    return out


def soup(paths: Iterable[Path | str]) -> dict[str, torch.Tensor]:
    """Uniform average of the checkpoints' state_dicts (float64, cast back to each tensor's dtype).

    Refuses mixed architectures and ingredients whose recorded ``init_sha256`` (or ``base_sha256``) differs.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("soup needs at least one checkpoint")
    states, inits = [], []
    for p in paths:
        s, meta = _load(p)
        states.append(s)
        inits.append(_find_key(meta, "init_sha256") or _find_key(meta, "base_sha256"))
    for p, s in zip(paths[1:], states[1:]):
        _check_compatible(states[0], s, p.name)
    recorded = {i for i in inits if i is not None}
    if len(recorded) > 1:
        raise ValueError(f"ingredients have different recorded init/base sha256: {sorted(x[:12] for x in recorded)}")
    n = len(states)
    return _combine(states, [1.0 / n] * n)


def wise(ship_state: Mapping[str, torch.Tensor], ft_state: Mapping[str, torch.Tensor],
         alpha: float) -> dict[str, torch.Tensor]:
    """WiSE-FT: (1 - alpha) * ship + alpha * ft, float64 arithmetic, original dtypes, int buffers from *ship*."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    _check_compatible(ship_state, ft_state, "wise")
    return _combine([ship_state, ft_state], [1.0 - alpha, alpha])


def recalibrate_bn(model: nn.Module, loader: Iterable, n_batches: int) -> int:
    """Re-estimate BatchNorm running statistics as a cumulative average over *n_batches* of *loader*.

    Resets the running stats, sets momentum=None, runs the model in train mode without gradients, then restores
    each BN module's momentum and the model's train/eval mode.  Returns the number of batches used.  A batch may be
    a tensor or a tuple/list whose first element is the input.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    was_training = model.training
    saved = [m.momentum for m in bns]
    used = 0
    try:
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        model.train()
        device = next(model.parameters()).device
        with torch.no_grad():
            for batch in loader:
                if used >= int(n_batches):
                    break
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                model(x.to(device))
                used += 1
    finally:
        for m, mom in zip(bns, saved):
            m.momentum = mom
        model.train(was_training)
    return used


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _refuse_protected(out: Path, shipped: Iterable[Path]) -> None:
    if out.name == PROTECTED_NAME:
        raise ValueError(f"refusing to write {PROTECTED_NAME}")
    resolved = out.resolve()
    for s in shipped:
        if s.exists() and resolved == s.resolve():
            raise ValueError(f"refusing to overwrite the shipped model: {out}")
        if s.exists() and out.exists() and out.samefile(s):
            raise ValueError(f"refusing to overwrite the shipped model: {out}")


def _default_shipped() -> list[Path]:
    return [Path(__file__).resolve().parents[2] / _SHIPPED_REL]


def _write(out: Path, state: dict[str, torch.Tensor], base: Any, manifest: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": state, "arch": "SmokeUNet"}
    if base is not None:
        payload["base"] = int(base)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(out)
    manifest = {**manifest, "output": str(out), "output_sha256": _sha256(out)}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _inputs(paths: Sequence[Path]) -> list[dict[str, str]]:
    return [{"path": str(p), "sha256": _sha256(p)} for p in paths]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("soup", help="uniform weight average of checkpoints")
    ps.add_argument("--out", required=True, type=Path)
    ps.add_argument("paths", nargs="+", type=Path)
    pw = sub.add_parser("wise", help="WiSE-FT interpolation between shipped and a fine-tune")
    pw.add_argument("--ship", required=True, type=Path)
    pw.add_argument("--ft", required=True, type=Path)
    pw.add_argument("--alpha", required=True, type=float)
    pw.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    try:
        shipped = _default_shipped() + ([args.ship] if args.cmd == "wise" else [])
        _refuse_protected(args.out, shipped)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if args.cmd == "soup":
            state = soup(args.paths)
            base = _load(args.paths[0])[1].get("base")
            manifest = {"op": "soup", "inputs": _inputs(args.paths), "alpha": None, "created_at": stamp}
        else:
            ship_state, ship_meta = _load(args.ship)
            ft_state, ft_meta = _load(args.ft)
            state = wise(ship_state, ft_state, args.alpha)
            base = ship_meta.get("base", ft_meta.get("base"))
            manifest = {"op": "wise", "inputs": _inputs([args.ship, args.ft]), "alpha": args.alpha,
                        "created_at": stamp}
        _write(args.out, state, base, manifest)
    except ValueError as exc:
        print(f"weight_avg: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
