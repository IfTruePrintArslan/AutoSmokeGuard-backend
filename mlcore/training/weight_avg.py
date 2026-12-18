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

from .real_frames import P7_MIXES, P21_MIXES, P22_MIXES, RealFrameTiles
from .train_unet import SHIPPED_SHA256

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


def _run_record(meta: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The b'/p21 run record of a checkpoint (``dataset_manifest.train.bprime``); refuses a checkpoint without one."""
    train = (meta.get("dataset_manifest") or {}).get("train") or {}
    rec = train.get("bprime")
    if not isinstance(rec, Mapping):
        raise ValueError(f"{name}: no b'/p21 run record in the checkpoint")
    return dict(rec)


def _ingredient_info(path: Path, meta: Mapping[str, Any]) -> dict[str, Any]:
    rec = _run_record(meta, path.name)
    if rec.get("test_mode"):
        raise ValueError(f"{path.name}: ran in bprime_test_mode")
    if rec.get("init_sha256") != SHIPPED_SHA256:
        raise ValueError(f"{path.name}: init sha256 {str(rec.get('init_sha256'))[:12]} is not the shipped model's")
    train = meta["dataset_manifest"]["train"]
    ident = {"mix": train.get("mix"), "index_sha256": train.get("index_sha256"),
             "kept_sha256": (train.get("kept_file") or {}).get("sha256")}
    return {"path": str(path), "sha256": _sha256(path), "run_record": rec, "dataset_manifest": meta["dataset_manifest"],
            "identity": ident}


def soup_with_records(paths: Iterable[Path | str]) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """:func:`soup` plus each ingredient's record (path, sha256, run record, dataset manifest)."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("soup needs at least one checkpoint")
    states, infos = [], []
    for p in paths:
        s, meta = _load(p)
        states.append(s)
        infos.append(_ingredient_info(p, meta))
    for p, s in zip(paths[1:], states[1:]):
        _check_compatible(states[0], s, p.name)
    for p, info in zip(paths[1:], infos[1:]):
        if info["identity"] != infos[0]["identity"]:
            raise ValueError(f"{p.name}: real-mix / index / kept-list sha differs from {paths[0].name}'s")
    n = len(states)
    return _combine(states, [1.0 / n] * n), infos


def soup(paths: Iterable[Path | str]) -> dict[str, torch.Tensor]:
    """Uniform average of the checkpoints' state_dicts (float64, cast back to each tensor's dtype).

    Refuses an ingredient without a b'/p21 run record, with an init other than the shipped model, that ran in
    bprime_test_mode, or whose mix / index / kept-list sha differs from the others'; and mixed architectures.
    """
    return soup_with_records(paths)[0]


def check_wise_inputs(ship_path: Path | str, ft_path: Path | str) -> dict[str, Any]:
    """Refuse unless *ship_path* is the shipped model and is the fine-tune's recorded init.  Returns the ft record."""
    ship_path, ft_path = Path(ship_path), Path(ft_path)
    ship_sha = _sha256(ship_path)
    if ship_sha != SHIPPED_SHA256:
        raise ValueError(f"{ship_path.name} (sha256 {ship_sha[:12]}) is not the shipped model")
    info = _ingredient_info(ft_path, _load(ft_path)[1])   # also refuses a missing record / test mode / wrong init
    if info["run_record"].get("init_sha256") != ship_sha:
        raise ValueError(f"{ft_path.name} was not initialised from {ship_path.name}")
    return info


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
    a tensor or a tuple/list whose first element is the input.  Raises if the loader is empty or yields fewer than
    *n_batches* batches (the statistics would rest on fewer batches than recorded).
    """
    if int(n_batches) <= 0:
        raise ValueError("n_batches must be positive")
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
    if used == 0:
        raise ValueError("recalibrate_bn: the loader is empty")
    if used < int(n_batches):
        raise ValueError(f"recalibrate_bn: only {used} of {int(n_batches)} batches were available")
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


def _write(out: Path, state: dict[str, torch.Tensor], base: Any, manifest: dict[str, Any],
           extra: Mapping[str, Any] | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": state, "arch": "SmokeUNet", **(extra or {})}
    if base is not None:
        payload["base"] = int(base)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    tmp.replace(out)
    manifest = {**manifest, "output": str(out), "output_sha256": _sha256(out)}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _inputs(paths: Sequence[Path]) -> list[dict[str, str]]:
    return [{"path": str(p), "sha256": _sha256(p)} for p in paths]


BN_BATCH_SIZE = 16


def build_bn_loader(index: Path, kept: Path, mix: str, n_batches: int, seed: int,
                    batch_size: int = BN_BATCH_SIZE):
    """The b' training stream (``RealFrameTiles`` on the mix's shares, ``return_group``), as train_unet builds it."""
    from torch.utils.data import DataLoader  # noqa: PLC0415

    mixes = {**P7_MIXES, **P21_MIXES, **P22_MIXES}
    if mix not in mixes:
        raise ValueError(f"unknown mix {mix!r} (one of {sorted(mixes)})")
    shares = {k: v for k, v in mixes[mix].items() if k != "v2"}
    kept_doc = json.loads(Path(kept).read_text())
    ds = RealFrameTiles(index, "train", shares, int(n_batches) * batch_size, int(seed), kept=kept_doc["kept"],
                        return_group=True)
    gen = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True, generator=gen)


def _bn_step(state: dict[str, torch.Tensor], base: Any, args: argparse.Namespace,
             record: dict[str, Any]) -> dict[str, torch.Tensor]:
    if args.no_bn:
        record["bn"] = {"skipped": True, "note": "--no-bn (tests only): BN statistics are NOT re-estimated"}
        return state
    if not (args.bn_index and args.bn_kept and args.bn_mix):
        raise ValueError("BN re-estimation needs --bn-index, --bn-kept and --bn-mix (or --no-bn in tests)")
    from ..model import SmokeUNet  # noqa: PLC0415

    if base is None:
        raise ValueError("the checkpoints record no base width, so the model cannot be rebuilt for BN re-estimation")
    model = SmokeUNet(in_ch=3, base=int(base))
    model.load_state_dict(state, strict=True)
    loader = build_bn_loader(args.bn_index, args.bn_kept, args.bn_mix, args.bn_batches, args.bn_seed)
    used = recalibrate_bn(model, loader, args.bn_batches)
    record["bn"] = {"skipped": False, "batches": used, "seed": int(args.bn_seed), "mix": args.bn_mix,
                    "index": str(args.bn_index), "index_sha256": _sha256(Path(args.bn_index)),
                    "kept_sha256": _sha256(Path(args.bn_kept))}
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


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
    for sp in (ps, pw):
        sp.add_argument("--bn-index", type=Path, default=None, help="real_frames index for BN re-estimation")
        sp.add_argument("--bn-kept", type=Path, default=None, help="the QA-kept list matching --bn-index")
        sp.add_argument("--bn-mix", default=None, help="real-mix name (e.g. bpKD, p21KD)")
        sp.add_argument("--bn-batches", type=int, default=100)
        sp.add_argument("--bn-seed", type=int, default=20261217)
        sp.add_argument("--no-bn", action="store_true", help="skip BN re-estimation (tests only; recorded)")
    args = ap.parse_args(argv)

    try:
        shipped = _default_shipped() + ([args.ship] if args.cmd == "wise" else [])
        _refuse_protected(args.out, shipped)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if args.cmd == "soup":
            state, infos = soup_with_records(args.paths)
            base = _load(args.paths[0])[1].get("base")
            manifest = {"op": "soup", "inputs": _inputs(args.paths), "alpha": None, "created_at": stamp}
            extra = {"dataset_manifest": infos[0]["dataset_manifest"],
                     "ingredients": [{k: i[k] for k in ("path", "sha256", "run_record", "dataset_manifest")}
                                     for i in infos]}
        else:
            ft_info = check_wise_inputs(args.ship, args.ft)
            ship_state, ship_meta = _load(args.ship)
            ft_state, ft_meta = _load(args.ft)
            state = wise(ship_state, ft_state, args.alpha)
            base = ship_meta.get("base", ft_meta.get("base"))
            manifest = {"op": "wise", "inputs": _inputs([args.ship, args.ft]), "alpha": args.alpha,
                        "created_at": stamp}
            extra = {"dataset_manifest": ft_info["dataset_manifest"],
                     "ingredients": [{k: ft_info[k] for k in ("path", "sha256", "run_record", "dataset_manifest")}],
                     "alpha": float(args.alpha)}
        state = _bn_step(state, base, args, manifest)
        manifest["bn_note"] = manifest["bn"].get("note")
        _write(args.out, state, base, manifest, extra)
    except ValueError as exc:
        print(f"weight_avg: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
