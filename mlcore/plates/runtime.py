"""Can number plates be read on this machine?  Plus the shared ONNX session factory.

Plate reading needs ``onnxruntime`` (it has no wheel for Intel macOS on recent
Pythons, so ``requirements.txt`` skips it there) and the three committed model
files under ``ml_assets/anpr/``, each pinned by sha256 in
``mlcore.config.PLATE_ASSET_SHA256``.  :func:`plate_runtime_status` answers
with a reason the analysis result and the UI can show; the pipeline skips the
plate stage when it says no, and the smoke analysis is unaffected.

``python -m mlcore.plates.runtime`` prints exactly one line --
``plate reading: available`` or ``plate reading: unavailable (<reason>)`` --
and always exits 0.  The developer launcher relays that line, which keeps the
launcher standard-library only and the checksums in one place.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from ..config import PLATE_ASSET_SHA256, MLConfig

REASON_NO_RUNTIME = "onnxruntime is not installed"


@dataclass(frozen=True)
class PlateRuntimeStatus:
    available: bool
    #: ``""`` when available, else one of ``"onnxruntime is not installed"``,
    #: ``"model file missing: <name>"``, ``"model checksum mismatch: <name>"``.
    reason: str


# (resolved path, size, mtime_ns) -> sha256.  A file replaced in place gets a
# new key, so it is hashed again rather than trusted on a stale digest.
_DIGESTS: dict[tuple[str, int, int], str] = {}
_DIGESTS_LOCK = threading.Lock()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    """sha256 of *path*, computed once per process per file version."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _DIGESTS_LOCK:
        if key not in _DIGESTS:
            _DIGESTS[key] = _hash_file(path)
        return _DIGESTS[key]


def _onnxruntime_importable() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, OSError):   # not installed, or a broken native library
        return False
    return True


def plate_runtime_status(cfg: MLConfig | None = None) -> PlateRuntimeStatus:
    """Report whether the plate stage can run with *cfg*'s model files."""
    cfg = cfg or MLConfig()
    if not _onnxruntime_importable():
        return PlateRuntimeStatus(False, REASON_NO_RUNTIME)
    for raw in (cfg.plate_detector_weights, cfg.plate_ocr_weights, cfg.plate_ocr_config):
        path = Path(raw)
        try:
            if not path.is_file():
                return PlateRuntimeStatus(False, f"model file missing: {path.name}")
            digest = _sha256(path)
        except OSError:   # vanished or unreadable between the checks: not usable
            return PlateRuntimeStatus(False, f"model file missing: {path.name}")
        if digest != PLATE_ASSET_SHA256.get(path.name):
            return PlateRuntimeStatus(False, f"model checksum mismatch: {path.name}")
    return PlateRuntimeStatus(True, "")


def create_session(model_path: Path):
    """One CPU ``onnxruntime.InferenceSession`` for *model_path*."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Small fixed pool, no inter-op threads: torch and the other workers share the CPU.
    options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    options.inter_op_num_threads = 1
    options.log_severity_level = 3   # errors only; the worker log is not for graph-optimiser chatter
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
    )


def status_line(status: PlateRuntimeStatus) -> str:
    if status.available:
        return "plate reading: available"
    return f"plate reading: unavailable ({status.reason})"


def main() -> int:
    try:
        status = plate_runtime_status(MLConfig())
    except Exception as exc:   # report, never fail the caller (the launcher)
        status = PlateRuntimeStatus(False, f"status check failed: {type(exc).__name__}")
    print(status_line(status))
    return 0


if __name__ == "__main__":
    sys.exit(main())
