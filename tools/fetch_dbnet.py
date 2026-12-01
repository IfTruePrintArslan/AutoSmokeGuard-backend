#!/usr/bin/env python3
"""Download the DB-Net "Coarse2fine" checkpoint from the authors' Google Drive link.

Standard library only: the launcher calls this before any virtual environment
exists, and the Docker build calls it as a plain script.

The checkpoint (Chen & Peng 2023, "DB-Net: Detecting Vehicle Smoke with Deep
Block Networks") is published by the authors on Google Drive.  The upstream
repository has no licence file, so the weights are not committed to this
repository or baked into a published image by us: each installation downloads
them from the authors' link.  A download is accepted only when its size and
sha256 match the pins below (repeated from ``mlcore/config.py``; a test keeps them
equal).  Anything else is deleted, and the analysis pipeline then uses the
shipped smoke path and says so.

Google Drive serves files of this size through an interstitial "can't scan this
file for viruses" page: the first response is HTML carrying a small form whose
hidden fields (``id``, ``export``, ``confirm``, ``uuid``) must be sent back to get
the file itself.  :func:`fetch` handles that step.

Usage::

    python tools/fetch_dbnet.py                     # -> backend/ml_assets/dbnet/Coarse2fine.pth
    python tools/fetch_dbnet.py --dest PATH

Exit status 0 when the file is present and verified, 1 otherwise (message on stderr).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DBNET_DRIVE_ID = "1M7PR7yU48SeyJWkhLPFKyk23ilbAtENb"
DBNET_SHA256 = "5b889a47246b2e29b2a22b8bf2a034e185dbc78a414cd8a01f3ead47c9c24e4c"
DBNET_SIZE_BYTES = 34_397_165
DOWNLOAD_URL = "https://drive.usercontent.google.com/download"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "ml_assets" / "dbnet" / "Coarse2fine.pth"
USER_AGENT = "AutoSmokeGuard-setup/1.0 (+python-urllib)"
#: Cap on how much of an HTML interstitial page is read.
_MAX_PAGE_BYTES = 2_000_000


class FetchError(RuntimeError):
    """The checkpoint could not be downloaded or did not verify."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, sha256: str = DBNET_SHA256, size: int = DBNET_SIZE_BYTES) -> bool:
    path = Path(path)
    return path.is_file() and path.stat().st_size == size and sha256_of(path) == sha256


def confirm_request(page: str) -> tuple[str, dict[str, str]] | None:
    """``(action URL, form fields)`` of Drive's download-confirmation form, or ``None``."""
    form = re.search(r"<form[^>]*\baction=\"([^\"]+)\"[^>]*>(.*?)</form>", page, re.S | re.I)
    if not form:
        return None
    fields = {}
    for tag in re.findall(r"<input[^>]*>", form.group(2), re.I):
        name = re.search(r"\bname=\"([^\"]*)\"", tag)
        value = re.search(r"\bvalue=\"([^\"]*)\"", tag)
        kind = re.search(r"\btype=\"([^\"]*)\"", tag)
        if name and (not kind or kind.group(1).lower() == "hidden"):
            fields[html.unescape(name.group(1))] = html.unescape(value.group(1)) if value else ""
    if "id" not in fields:
        return None
    return html.unescape(form.group(1)), fields


def _open(url: str, timeout: float, opener):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return opener(request, timeout=timeout)


def _is_html(response) -> bool:
    return "text/html" in (response.headers.get("Content-Type") or "").lower()


def fetch(dest: Path = DEFAULT_DEST, *, file_id: str = DBNET_DRIVE_ID, sha256: str = DBNET_SHA256,
          size: int = DBNET_SIZE_BYTES, timeout: float = 120.0, opener=urllib.request.urlopen,
          progress=None) -> int:
    """Download, verify and atomically install the checkpoint at *dest*; return its size.

    Raises :class:`FetchError` with a readable message on any failure; a partial or
    unverified file is never left at *dest*.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = DOWNLOAD_URL + "?" + urllib.parse.urlencode({"id": file_id, "export": "download"})
    try:
        response = _open(url, timeout, opener)
        if _is_html(response):
            page = response.read(_MAX_PAGE_BYTES).decode("utf-8", "replace")
            response.close()
            confirm = confirm_request(page)
            if confirm is None:
                raise FetchError("Google Drive returned a web page instead of the file and no download "
                                 "confirmation form was found (the link may have changed or its download "
                                 "quota is exhausted; try again later)")
            action, fields = confirm
            response = _open(action + "?" + urllib.parse.urlencode(fields), timeout, opener)
            if _is_html(response):
                response.close()
                raise FetchError("Google Drive still returned a web page after the download confirmation "
                                 "(download quota exhausted or access restricted; try again later)")
        digest = hashlib.sha256()
        got = 0
        with response, part.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0) or size
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                got += len(chunk)
                if got > size * 2:
                    raise FetchError(f"download is larger than expected ({got} bytes); aborted")
                if progress is not None:
                    progress(got, total)
    except FetchError:
        part.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError, ValueError) as exc:
        part.unlink(missing_ok=True)
        raise FetchError(f"download failed: {exc}") from exc
    if got != size or digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise FetchError(f"downloaded file did not verify (size {got}, sha256 {digest.hexdigest()[:12]}...; "
                         f"expected size {size}, sha256 {sha256[:12]}...); it was deleted")
    part.replace(dest)
    return got


def ensure(dest: Path = DEFAULT_DEST, **kwargs) -> str:
    """``"present"`` when *dest* already verifies, ``"downloaded"`` after a good fetch; raises FetchError."""
    dest = Path(dest)
    if verified(dest, kwargs.get("sha256", DBNET_SHA256), kwargs.get("size", DBNET_SIZE_BYTES)):
        return "present"
    if dest.exists():
        dest.unlink()  # wrong or damaged file: never leave it where the pipeline looks
    fetch(dest, **kwargs)
    return "downloaded"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    try:
        state = ensure(args.dest, timeout=args.timeout)
    except FetchError as exc:
        print(f"DB-Net weights: {exc}", file=sys.stderr)
        return 1
    print(f"DB-Net weights: {state} ({args.dest.name}, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
