#!/usr/bin/env python
"""Fetch the real-photo half of P-LPCD for the plate-reading evaluation.

P-LPCD (Zenodo, doi:10.5281/zenodo.17182320) ships as one ~1.24 GB zip.  The
evaluation needs only ``PR-LPCD``: 650 real Punjab plate crops and their
character-box labels, about 13 MB stored in one stretch of the archive.  This
script reads the zip's central directory with HTTP range requests and then
fetches only the byte spans holding those members, so the whole archive is
never downloaded.  Standard library only; the archive is treated as untrusted
data -- members are selected by a strict name pattern (no paths from the
archive reach the file system), size-capped, and CRC-checked before they are
written.

Output (``ml_assets/datasets/plpcd/`` by default, git- and docker-ignored)::

    images/lp_0001.jpg ... lp_0650.jpg
    labels/lp_0001.txt ... lp_0650.txt   (YOLO boxes, one class per character)
    shipped_split.json                   {"lp_0001": "train", ...}

``shipped_split.json`` records the dataset's own train/val folders only for
reference: that split leaks plates across it, so the evaluation re-splits by
plate (``mlcore/training/plpcd_split.json``).  PS-LPCD (the synthetic half,
not fetched here) also ships ``images/test_150``, ``test_500`` and
``test_650``: byte-identical copies of these real photos.  Anything trained
on PS-LPCD must exclude them -- see
``mlcore.training.plates_eval.assert_disjoint_from_test``.  Re-running is cheap: members
already on disk with the right CRC are not fetched again.

Licence: the Zenodo record says CC BY 4.0 but the dataset's README says
CC BY-NC 4.0.  Use it for evaluation/training only and **never commit the
images**.

TLS: certificates are always verified.  When ``certifi`` is importable its CA
bundle is used (python.org builds on macOS have no CA store wired up for
``urllib``); otherwise the system default.  There is deliberately no option to
turn verification off -- if it fails, install certifi or fix the CA store.

``--detection-set`` fetches, the same way, the Kaggle dataset
``muhammadaizaz1/pakistani-number-plates-yolov11`` (CC0; 100 street photos
of Pakistani cars, one YOLO box per number plate) into
``ml_assets/datasets/pk_plate_det/`` for the plate-detector evaluation.
Kaggle serves public datasets without a login.  (The much larger
``musakhanalabazy/pakistan-car-number-plate`` was rejected: despite its name
its test split is mostly US and European plates.)

Run::

    python tools/fetch_plpcd.py [--out DIR]
    python tools/fetch_plpcd.py --detection-set [--out DIR]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import ssl
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

PLPCD_URL = "https://zenodo.org/api/records/17182320/files/P-LPCD.zip/content"
DETECTION_SET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/muhammadaizaz1/pakistani-number-plates-yolov11")

#: PR-LPCD members: ``P-LPCD/PR-LPCD/{images,labels}/{train,val}/lp_NNNN.{jpg,txt}``.
PLPCD_MEMBER = re.compile(
    r"^P-LPCD/PR-LPCD/(?P<kind>images|labels)/(?P<split>train|val)/"
    r"(?P<stem>lp_\d{4})\.(?P<ext>jpg|txt)$", re.ASCII)
#: Detection-set members: ``PAKISTANI-NUMBER-PLATE-YOLO/{images,labels}/<name>.{jpg,txt}``.
DETECTION_MEMBER = re.compile(
    r"^PAKISTANI-NUMBER-PLATE-YOLO/(?P<kind>images|labels)/"
    r"(?P<stem>[A-Za-z0-9][A-Za-z0-9_.-]{0,200})\.(?P<ext>jpg|txt)$", re.ASCII)
_EXPECTED_EXT = {"images": "jpg", "labels": "txt"}

#: No member of either dataset comes close; anything bigger is refused.
MAX_MEMBER_BYTES = 16 * 1024 * 1024
#: The end-of-central-directory search window (EOCD + zip64 records + comment).
TAIL_BYTES = 128 * 1024
#: Central directories larger than this are refused (P-LPCD's is ~9.9 MB).
MAX_CENTRAL_DIRECTORY = 64 * 1024 * 1024
#: Wanted members closer together than this are fetched in one range request.
DEFAULT_MAX_GAP = 1024 * 1024
#: ...but one range request never spans more than this (held in memory).
MAX_SPAN_BYTES = 64 * 1024 * 1024
#: Bytes read past a member's central-directory sizes, for a local header whose
#: extra field is longer than the central directory's copy.
_SLACK = 1024

_EOCD = b"PK\x05\x06"
_ZIP64_LOCATOR = b"PK\x06\x07"
_ZIP64_EOCD = b"PK\x06\x06"
_CENTRAL = b"PK\x01\x02"
_LOCAL = b"PK\x03\x04"


class FetchError(RuntimeError):
    """The archive or the server did not behave as expected."""


class ByteSource(Protocol):
    size: int

    def read(self, start: int, length: int) -> bytes: ...


@dataclass(frozen=True)
class ZipEntry:
    name: str
    method: int
    flags: int
    crc32: int
    compressed_size: int
    size: int
    header_offset: int
    extra_length: int


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #

def ssl_context() -> ssl.SSLContext:
    """A verifying TLS context: certifi's CA bundle when available."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")


class HttpRangeSource:
    """Reads byte ranges of one remote file with ``Range`` requests.

    The URL is resolved once (Kaggle answers with a redirect to a signed
    storage URL), and every response must be ``206`` with the asked-for
    ``Content-Range`` -- a server that ignores ``Range`` would otherwise start
    streaming the whole archive.
    """

    def __init__(self, url: str, *, timeout: float = 60.0, attempts: int = 4) -> None:
        self._context = ssl_context()
        self._timeout = timeout
        self._attempts = attempts
        self.url = url
        head, total, final_url = self._get(url, 0, 1)
        if len(head) != 1 or total is None:
            raise FetchError("server did not report the archive size")
        self.size = total
        self.url = final_url

    def read(self, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if start < 0 or start + length > self.size:
            raise FetchError(f"range {start}+{length} outside the {self.size}-byte archive")
        data, _, _ = self._get(self.url, start, length)
        return data

    def _get(self, url: str, start: int, length: int) -> tuple[bytes, int | None, str]:
        last: Exception | None = None
        for attempt in range(self._attempts):
            if attempt:
                time.sleep(2 ** attempt)
            try:
                return self._get_once(url, start, length)
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                    TimeoutError) as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429:
                    raise FetchError(f"HTTP {exc.code} for {url}") from exc
                last = exc
        raise FetchError(f"could not read bytes {start}+{length}: {last!r}") from last

    def _get_once(self, url: str, start: int, length: int) -> tuple[bytes, int | None, str]:
        request = urllib.request.Request(url, headers={
            "Range": f"bytes={start}-{start + length - 1}",
            "User-Agent": "autosmokeguard-dataset-fetch/1",
            "Accept-Encoding": "identity",
        })
        with urllib.request.urlopen(request, timeout=self._timeout, context=self._context) as resp:
            if resp.status != 206:
                raise FetchError(f"expected 206 Partial Content, got {resp.status} "
                                 "(server ignores Range requests?)")
            match = _CONTENT_RANGE.match(resp.headers.get("Content-Range", ""))
            if not match or int(match.group(1)) != start or int(match.group(2)) != start + length - 1:
                raise FetchError(f"unexpected Content-Range {resp.headers.get('Content-Range')!r}")
            data = resp.read(length + 1)
            if len(data) != length:
                raise ConnectionError(f"short read: {len(data)} of {length} bytes")
            total = None if match.group(3) == "*" else int(match.group(3))
            return data, total, resp.geturl()


# --------------------------------------------------------------------------- #
# ZIP parsing (central directory + local headers only)
# --------------------------------------------------------------------------- #

def _locate_central_directory(source: ByteSource) -> tuple[int, int, int]:
    """``(offset, size, entry count)`` of the central directory."""
    tail_start = max(0, source.size - TAIL_BYTES)
    tail = source.read(tail_start, source.size - tail_start)
    at = tail.rfind(_EOCD)
    if at < 0 or at + 22 > len(tail):
        raise FetchError("no end-of-central-directory record: not a zip archive")
    (_, _, _, _, count, cd_size, cd_offset, _) = struct.unpack("<IHHHHIIH", tail[at:at + 22])
    locator = at - 20
    if locator >= 0 and tail[locator:locator + 4] == _ZIP64_LOCATOR:
        (_, _, z64_offset, _) = struct.unpack("<IIQI", tail[locator:locator + 20])
        if z64_offset >= tail_start and z64_offset + 56 <= source.size:
            record = tail[z64_offset - tail_start:z64_offset - tail_start + 56]
        else:
            record = source.read(z64_offset, 56)
        if record[:4] != _ZIP64_EOCD:
            raise FetchError("zip64 end-of-central-directory record not where the locator says")
        (_, _, _, _, _, _, _, count, cd_size, cd_offset) = struct.unpack("<IQHHIIQQQQ", record)
    if cd_size > MAX_CENTRAL_DIRECTORY or cd_offset + cd_size > source.size:
        raise FetchError("implausible central directory size/offset")
    return cd_offset, cd_size, count


def _zip64_extra(extra: bytes, size: int, csize: int, offset: int) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        tag, length = struct.unpack("<HH", extra[pos:pos + 4])
        body = extra[pos + 4:pos + 4 + length]
        if tag == 0x0001:
            fields = iter(struct.unpack(f"<{len(body) // 8}Q", body[:len(body) // 8 * 8]))
            try:
                if size == 0xFFFFFFFF:
                    size = next(fields)
                if csize == 0xFFFFFFFF:
                    csize = next(fields)
                if offset == 0xFFFFFFFF:
                    offset = next(fields)
            except StopIteration:
                raise FetchError("zip64 extra field is shorter than its member needs") from None
            break
        pos += 4 + length
    return size, csize, offset


def read_central_directory(source: ByteSource) -> list[ZipEntry]:
    """Every member of the remote archive, from its central directory."""
    cd_offset, cd_size, count = _locate_central_directory(source)
    blob = source.read(cd_offset, cd_size)
    entries: list[ZipEntry] = []
    pos = 0
    while pos + 46 <= len(blob) and blob[pos:pos + 4] == _CENTRAL:
        (_, _, _, flags, method, _, _, crc, csize, size, name_len, extra_len, comment_len,
         _, _, _, offset) = struct.unpack("<IHHHHHHIIIHHHHHII", blob[pos:pos + 46])
        name_bytes = blob[pos + 46:pos + 46 + name_len]
        extra = blob[pos + 46 + name_len:pos + 46 + name_len + extra_len]
        size, csize, offset = _zip64_extra(extra, size, csize, offset)
        name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437", "replace")
        entries.append(ZipEntry(name, method, flags, crc, csize, size, offset, extra_len))
        pos += 46 + name_len + extra_len + comment_len
    if len(entries) != count:
        raise FetchError(f"central directory lists {len(entries)} members, expected {count}")
    return entries


def _member_payload(blob: bytes, entry: ZipEntry, blob_start: int,
                    fetch: Callable[[int, int], bytes]) -> bytes:
    """The decompressed, CRC-checked content of *entry* (local header in *blob*)."""
    if entry.flags & 0x1:
        raise FetchError(f"{entry.name}: encrypted members are not supported")
    if entry.size > MAX_MEMBER_BYTES or entry.compressed_size > MAX_MEMBER_BYTES:
        raise FetchError(f"{entry.name}: member larger than {MAX_MEMBER_BYTES} bytes")
    local = entry.header_offset - blob_start
    header = blob[local:local + 30]
    if len(header) < 30:
        header = fetch(entry.header_offset, 30)
    if header[:4] != _LOCAL:
        raise FetchError(f"{entry.name}: no local file header at its offset")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    data_at = entry.header_offset + 30 + name_len + extra_len
    raw = blob[data_at - blob_start:data_at - blob_start + entry.compressed_size]
    if len(raw) != entry.compressed_size:
        raw = fetch(data_at, entry.compressed_size)
    if entry.method == 0:
        data = raw
    elif entry.method == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(raw, entry.size + 1)
    else:
        raise FetchError(f"{entry.name}: unsupported compression method {entry.method}")
    if len(data) != entry.size:
        raise FetchError(f"{entry.name}: size mismatch ({len(data)} != {entry.size})")
    if zlib.crc32(data) != entry.crc32:
        raise FetchError(f"{entry.name}: CRC mismatch")
    return data


def _spans(entries: list[ZipEntry], max_gap: int,
           max_span: int = MAX_SPAN_BYTES) -> Iterator[list[ZipEntry]]:
    """Group members (by archive offset) whose byte ranges are close together.

    A group never spans more than *max_span* bytes unless it is a single
    member (members are capped at ``MAX_MEMBER_BYTES`` anyway).
    """
    group: list[ZipEntry] = []
    end = -1
    for entry in sorted(entries, key=lambda e: e.header_offset):
        if group and (entry.header_offset - end > max_gap
                      or max(end, _member_end(entry)) - group[0].header_offset > max_span):
            yield group
            group = []
            end = -1
        group.append(entry)
        end = max(end, _member_end(entry))
    if group:
        yield group


def _member_end(entry: ZipEntry) -> int:
    return (entry.header_offset + 30 + len(entry.name.encode("utf-8")) + entry.extra_length
            + entry.compressed_size + _SLACK)


def fetch_members(source: ByteSource, entries: list[ZipEntry], *,
                  max_gap: int = DEFAULT_MAX_GAP, max_span: int = MAX_SPAN_BYTES
                  ) -> Iterator[tuple[ZipEntry, bytes]]:
    """``(entry, content)`` for every entry, reading close members in one request."""
    for group in _spans(entries, max_gap, max_span):
        start = group[0].header_offset
        end = min(source.size, max(_member_end(e) for e in group))
        blob = source.read(start, end - start)
        for entry in group:
            yield entry, _member_payload(blob, entry, start, source.read)


# --------------------------------------------------------------------------- #
# Dataset selection and writing
# --------------------------------------------------------------------------- #

def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _on_disk_crc(path: Path) -> int | None:
    try:
        return zlib.crc32(path.read_bytes())
    except OSError:
        return None


def _select(entries: Iterable[ZipEntry], pattern: re.Pattern[str]
            ) -> list[tuple[ZipEntry, str, str, str]]:
    """``(entry, kind, stem, split)`` for members matching *pattern*."""
    chosen = []
    for entry in entries:
        match = pattern.match(entry.name)
        if not match or match.group("ext") != _EXPECTED_EXT[match.group("kind")]:
            continue
        split = match.groupdict().get("split") or "all"
        chosen.append((entry, match.group("kind"), match.group("stem"), split))
    return chosen


def fetch_dataset(out_dir: Path, source: ByteSource, pattern: re.Pattern[str], *,
                  max_gap: int = DEFAULT_MAX_GAP, max_span: int = MAX_SPAN_BYTES,
                  log: Callable[[str], None] = lambda _msg: None) -> dict[str, int]:
    """Fetch every member matching *pattern* to ``out_dir/{images,labels}/``."""
    out_dir = Path(out_dir)
    chosen = _select(read_central_directory(source), pattern)
    if not chosen:
        raise FetchError("no matching members in the archive")
    targets = {}
    for entry, kind, stem, _ in chosen:
        target = out_dir / kind / f"{stem}.{_EXPECTED_EXT[kind]}"
        if target in targets:
            raise FetchError(f"two archive members map to {target.name}")
        targets[target] = entry
    missing = [entry for target, entry in targets.items() if _on_disk_crc(target) != entry.crc32]
    by_entry = {id(entry): target for target, entry in targets.items()}
    log(f"{len(targets)} members, {len(missing)} to fetch "
        f"({sum(e.compressed_size for e in missing) / 1e6:.1f} MB compressed)")
    written = 0
    for entry, data in fetch_members(source, missing, max_gap=max_gap, max_span=max_span):
        _write_atomic(by_entry[id(entry)], data)
        written += 1
    splits = {stem: split for _, kind, stem, split in chosen if kind == "images"}
    if set(splits.values()) != {"all"}:   # the archive has its own split: record it
        _write_atomic(out_dir / "shipped_split.json",
                      (json.dumps(dict(sorted(splits.items())), indent=1) + "\n").encode())
    return {"members": len(targets), "written": written, "skipped": len(targets) - written}


def fetch_plpcd(out_dir: Path, source: ByteSource | None = None, *,
                max_gap: int = DEFAULT_MAX_GAP, max_span: int = MAX_SPAN_BYTES,
                log: Callable[[str], None] = lambda _msg: None) -> dict[str, int]:
    """Fetch PR-LPCD's real plate crops and labels into *out_dir*."""
    source = source if source is not None else HttpRangeSource(PLPCD_URL)
    return fetch_dataset(out_dir, source, PLPCD_MEMBER, max_gap=max_gap, max_span=max_span,
                         log=log)


def fetch_detection_set(out_dir: Path, source: ByteSource | None = None, *,
                        max_gap: int = DEFAULT_MAX_GAP, max_span: int = MAX_SPAN_BYTES,
                        log: Callable[[str], None] = lambda _msg: None) -> dict[str, int]:
    """Fetch the Kaggle CC0 Pakistani car-plate detection set into *out_dir*."""
    source = source if source is not None else HttpRangeSource(DETECTION_SET_URL)
    return fetch_dataset(out_dir, source, DETECTION_MEMBER, max_gap=max_gap, max_span=max_span,
                         log=log)


def _default_datasets_dir() -> Path:
    # Mirrors mlcore.config.DATASETS_DIR without importing mlcore (torch).
    backend = Path(__file__).resolve().parent.parent
    return Path(os.environ.get("ASG_ML_ASSETS") or (backend / "ml_assets")) / "datasets"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--detection-set", action="store_true",
                        help="fetch the Kaggle CC0 Pakistani plate-detection set instead of P-LPCD")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: ml_assets/datasets/plpcd or pk_plate_det)")
    args = parser.parse_args(argv)
    name = "pk_plate_det" if args.detection_set else "plpcd"
    out = args.out or (_default_datasets_dir() / name)
    fetch = fetch_detection_set if args.detection_set else fetch_plpcd
    try:
        summary = fetch(out, log=print)
    except FetchError as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 1
    print(f"{out}: {summary['members']} members ({summary['written']} fetched, "
          f"{summary['skipped']} already present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
