"""Weight files that are used only when their bytes hash to a pinned sha256.

Shared by the loaders of the smoke networks (:mod:`mlcore.dbnet`,
:mod:`mlcore.smoke_map`), whose files are downloaded at setup.  Also reads the
``safetensors`` format, so the app does not need the package of that name.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str:
    """sha256 of *path*, cached by (path, size, mtime) so a worker hashes it once."""
    st = path.stat()
    key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    if key not in _SHA_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


@dataclass(frozen=True)
class PinnedFile:
    """One weight file and its pin.  Nothing here raises; a file that cannot be used gives the reason."""

    #: What messages call it, e.g. ``"DB-Net weights"``.
    name: str
    path: Path
    sha256: str
    #: What to do when it is missing.  Must hold on a developer machine and inside the container alike.
    hint: str

    def _missing(self) -> str:
        return f"{self.name} not found ({self.path.name}); {self.hint}"

    def _refused(self, sha: str) -> str:
        return f"{self.name} failed the sha256 check (got {sha[:12]}...)"

    def status(self) -> tuple[bool, str]:
        """``(usable, reason)`` without loading the file."""
        try:
            if not self.path.is_file():
                return False, self._missing()
            sha = file_sha256(self.path)
        except OSError as exc:
            return False, f"{self.name} unreadable ({type(exc).__name__})"
        return (True, "") if sha == self.sha256 else (False, self._refused(sha))

    def read(self) -> tuple[bytes | None, str]:
        """``(bytes, "")`` if they hash to the pin, else ``(None, reason)`` -- read once, so
        what is checked is exactly what gets loaded."""
        try:
            if not self.path.is_file():
                return None, self._missing()
            data = self.path.read_bytes()
        except OSError as exc:
            return None, f"{self.name} unreadable ({type(exc).__name__})"
        sha = hashlib.sha256(data).hexdigest()
        return (data, "") if sha == self.sha256 else (None, self._refused(sha))


def clear_cache() -> None:
    """Forget every cached digest (tests)."""
    _SHA_CACHE.clear()


# --------------------------------------------------------------------------- #
# safetensors
# --------------------------------------------------------------------------- #

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
#: A few hundred tensors need some 15 KB; anything near this limit is not a file we know.
_MAX_HEADER_BYTES = 1 << 20


def read_safetensors(data: bytes) -> dict[str, torch.Tensor]:
    """Every tensor of a ``safetensors`` file, copied out of *data*.

    Layout: the header's length (8 bytes, little-endian), the header (JSON, name ->
    ``dtype``, ``shape``, ``data_offsets``), then the raw little-endian values.  The
    tensors must fill the rest of the file exactly.  ``ValueError`` on anything else.
    """
    if sys.byteorder != "little":
        raise ValueError("safetensors: this reader needs a little-endian machine")
    size = int.from_bytes(data[:8], "little")
    if len(data) < 8 or not 2 <= size <= min(_MAX_HEADER_BYTES, len(data) - 8):
        raise ValueError("safetensors: bad header length")
    header = json.loads(data[8:8 + size].decode("utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(header, dict):
        raise ValueError("safetensors: the header is not an object")
    header.pop("__metadata__", None)
    values = memoryview(data)[8 + size:]
    tensors: dict[str, torch.Tensor] = {}
    end = 0
    for start, stop, dtype, shape, name in sorted(
        (_header_entry(name, entry) for name, entry in header.items()), key=lambda e: e[:2],
    ):
        if start != end or stop > len(values):
            raise ValueError(f"safetensors: {name} is not where the previous tensor ends")
        # bytearray: a private, writable copy the tensor keeps alive.
        tensors[name] = torch.frombuffer(bytearray(values[start:stop]), dtype=dtype).reshape(shape)
        end = stop
    if not tensors or end != len(values):
        raise ValueError("safetensors: the tensors do not fill the file")
    return tensors


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("safetensors: a name appears twice in the header")
    return out


def _header_entry(name: str, entry: Any) -> tuple[int, int, torch.dtype, list[int], str]:
    if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
        raise ValueError(f"safetensors: unexpected header entry for {name}")
    kind, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
    if not isinstance(kind, str) or kind not in _DTYPES:
        raise ValueError(f"safetensors: unexpected dtype for {name}")
    if not (isinstance(shape, list) and isinstance(offsets, list) and len(offsets) == 2
            and all(type(n) is int and n >= 0 for n in shape + offsets)):
        raise ValueError(f"safetensors: bad shape or offsets for {name}")
    (start, stop), dtype = offsets, _DTYPES[kind]
    if stop <= start or stop - start != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"safetensors: size and shape of {name} do not agree")
    return start, stop, dtype, shape, name
