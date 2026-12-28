#!/usr/bin/env python3
"""Download the DB-Net "Coarse2fine" checkpoint from the authors' Google Drive link.

Standard library only: the launcher calls this before any virtual environment
exists, and the Docker build calls it as a plain script.

The checkpoint (Chen & Peng 2023, "DB-Net: Detecting Vehicle Smoke with Deep
Block Networks") is published by the authors on Google Drive.  It is not
committed to this repository: each installation downloads it from the authors'
link.  A download is accepted only when its size and sha256 match the pins
below (repeated from ``mlcore/config.py``; a test keeps them equal).  Anything
else is deleted, and the analysis pipeline then uses the shipped smoke path and
says so.

Google Drive serves files of this size through an interstitial "can't scan this
file for viruses" page: the first response is HTML carrying a small form whose
hidden fields (``id``, ``export``, ``confirm``, ``uuid``) must be sent back to get
the file itself.  :func:`fetch` handles that step; the form may only send it to
an https Google host.  Everything after the request (deadline, temporary file,
checks, installation) is :func:`install`, which ``fetch_smoke_map.py`` uses too.

The server's certificate is always checked.  python.org's Python for macOS has no
trusted certificates until its "Install Certificates" step is run, so an empty
store is filled from a bundle already on the machine (:func:`trusted_context`).

Usage::

    python tools/fetch_dbnet.py                     # -> <ml assets>/dbnet/Coarse2fine.pth
    python tools/fetch_dbnet.py --dest PATH

``<ml assets>`` is ``$ASG_ML_ASSETS`` when set, else ``backend/ml_assets`` -- the
same rule as ``mlcore/config.py``.  Exit status 0 when the file is present and
verified, 1 otherwise (message on stderr).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import html
import importlib
import os
import re
import ssl
import stat
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

DBNET_DRIVE_ID = "1M7PR7yU48SeyJWkhLPFKyk23ilbAtENb"
DBNET_SHA256 = "5b889a47246b2e29b2a22b8bf2a034e185dbc78a414cd8a01f3ead47c9c24e4c"
DBNET_SIZE_BYTES = 34_397_165
DOWNLOAD_URL = "https://drive.usercontent.google.com/download"
BACKEND_DIR = Path(__file__).resolve().parent.parent
USER_AGENT = "AutoSmokeGuard-setup/1.0 (+python-urllib)"
#: Hosts the confirmation form may send the request to (the host itself or a subdomain).
ALLOWED_HOSTS = ("google.com", "googleusercontent.com", "googleapis.com")
#: Whole download, confirmation page included.
DEADLINE_SECONDS = 15 * 60
#: Temp files of an earlier fetch that was killed (SIGKILL, power loss) are
#: removed by the next fetch once they are this old.
STALE_TEMP_SECONDS = 60 * 60
#: Mode of the installed checkpoint and of a download directory this fetcher
#: creates (readable by a server running as another user).
INSTALLED_MODE = 0o644
DIR_MODE = 0o755
#: Cap on how much of an HTML interstitial page is read.
_MAX_PAGE_BYTES = 2_000_000
#: Where operating systems keep their own CA bundle (macOS and the BSDs,
#: Debian/Ubuntu/Alpine, Fedora/RHEL, openSUSE).
SYSTEM_CA_BUNDLES = (
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
)


def ml_assets_dir() -> Path:
    """``$ASG_ML_ASSETS`` or ``backend/ml_assets`` (the rule ``mlcore/config.py`` uses)."""
    return Path(os.environ.get("ASG_ML_ASSETS") or (BACKEND_DIR / "ml_assets"))


DEFAULT_DEST = ml_assets_dir() / "dbnet" / "Coarse2fine.pth"


class FetchError(RuntimeError):
    """The checkpoint could not be downloaded or did not verify."""


class CertificateError(FetchError):
    """The server's certificate could not be checked against a trusted one."""


def ca_bundles() -> list[Path]:
    """CA bundles that may exist on this machine, best first.

    certifi of the running Python, then of the backend virtualenv (the launcher
    runs on the system Python but has built the virtualenv by now), then the
    operating system's own bundle.
    """
    bundles = []
    try:
        bundles.append(Path(importlib.import_module("certifi").where()))
    except Exception:  # noqa: BLE001 - not installed, or broken: the next one may work
        pass
    for site in ("lib/python*/site-packages", "Lib/site-packages"):
        bundles.extend(sorted((BACKEND_DIR / ".venv").glob(site + "/certifi/cacert.pem")))
    bundles.extend(Path(name) for name in SYSTEM_CA_BUNDLES)
    return bundles


def trusted_context() -> ssl.SSLContext:
    """A certificate-checking TLS context that has certificates to check against.

    Python's own store (which honours ``SSL_CERT_FILE``) is used as it is when it
    holds any; otherwise the first usable bundle of :func:`ca_bundles` is added.
    Checking is never switched off: with no bundle at all the download fails.
    """
    context = ssl.create_default_context()
    if context.cert_store_stats()["x509_ca"]:
        return context
    for bundle in ca_bundles():
        try:
            context.load_verify_locations(cafile=str(bundle))
        except (OSError, ssl.SSLError):  # missing or not a bundle
            continue
        break
    return context


def _is_certificate_failure(exc: BaseException) -> bool:
    return isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, sha256: str = DBNET_SHA256, size: int = DBNET_SIZE_BYTES) -> bool:
    path = Path(path)
    return path.is_file() and path.stat().st_size == size and sha256_of(path) == sha256


def https_on(url: str, hosts: tuple[str, ...]) -> bool:
    """Is *url* https on one of *hosts* or a subdomain of one?"""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in hosts)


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


def confirm_url(action: str, fields: dict[str, str], base: str = DOWNLOAD_URL) -> str:
    """The URL the confirmation form submits to: *action* resolved against *base*,
    its own query merged with *fields*.  Raises :class:`FetchError` unless it is
    https on a Google host."""
    url = urllib.parse.urljoin(base, action)
    parts = urllib.parse.urlsplit(url)
    if not https_on(url, ALLOWED_HOSTS):
        raise FetchError("the download confirmation form points somewhere unexpected "
                         f"({parts.scheme}://{parts.hostname or ''}); not followed")
    query = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    query.update(fields)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(query), ""))


def _temp_pattern(dest: Path) -> re.Pattern[str]:
    """Names :func:`fetch` gives its temporary files (``<dest name>.<random>.part``)."""
    return re.compile(re.escape(dest.name) + r"\.[A-Za-z0-9_]+\.part")


def remove_stale_temps(dest: Path, max_age_s: float = STALE_TEMP_SECONDS, now: float | None = None) -> list[Path]:
    """Delete this fetcher's own temp files next to *dest* that are older than *max_age_s*.

    Only regular files whose names match :func:`_temp_pattern` are touched --
    never *dest* itself, anything else in the directory, or a symlink (it is not
    followed, so neither its age nor its target counts).  Returns what was removed.
    """
    dest = Path(dest)
    pattern = _temp_pattern(dest)
    now = time.time() if now is None else now
    removed = []
    try:
        entries = list(dest.parent.iterdir())
    except OSError:
        return removed
    for entry in entries:
        if entry == dest or not pattern.fullmatch(entry.name):
            continue
        try:
            info = entry.lstat()
            if stat.S_ISREG(info.st_mode) and now - info.st_mtime > max_age_s:
                entry.unlink()
                removed.append(entry)
        except OSError:
            pass
    return removed


def _make_download_dir(folder: Path) -> None:
    """Create *folder* readable by other users (0755 whatever the umask) if it is missing.

    An existing directory keeps its mode.
    """
    if folder.is_dir():
        return
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, DIR_MODE)


def _open(url: str, timeout: float, opener):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return opener(request, timeout=timeout)


def _is_html(response) -> bool:
    return "text/html" in (response.headers.get("Content-Type") or "").lower()


def fetch(dest: Path = DEFAULT_DEST, *, file_id: str = DBNET_DRIVE_ID, sha256: str = DBNET_SHA256,
          size: int = DBNET_SIZE_BYTES, timeout: float = 120.0, deadline_s: float = DEADLINE_SECONDS,
          opener=None, progress=None, clock=time.monotonic) -> int:
    """Download, verify and atomically install the checkpoint at *dest*; return its size.

    *opener* defaults to ``urlopen`` with :func:`trusted_context`.  Failures and what
    is left behind: see :func:`install`.
    """
    if opener is None:
        opener = functools.partial(urllib.request.urlopen, context=trusted_context())
    return install(dest, lambda: _drive_file(file_id, timeout, opener), sha256=sha256, size=size,
                   deadline_s=deadline_s, progress=progress, clock=clock)


def _drive_file(file_id: str, timeout: float, opener):
    """The response that carries the file, past Google Drive's confirmation page if there is one."""
    response = _open(DOWNLOAD_URL + "?" + urllib.parse.urlencode({"id": file_id, "export": "download"}),
                     timeout, opener)
    if not _is_html(response):
        return response
    page = response.read(_MAX_PAGE_BYTES).decode("utf-8", "replace")
    response.close()
    confirm = confirm_request(page)
    if confirm is None:
        raise FetchError("Google Drive returned a web page instead of the file and no download "
                         "confirmation form was found (the link may have changed or its download "
                         "quota is exhausted; try again later)")
    response = _open(confirm_url(*confirm), timeout, opener)
    if _is_html(response):
        response.close()
        raise FetchError("Google Drive still returned a web page after the download confirmation "
                         "(download quota exhausted or access restricted; try again later)")
    return response


def install(dest: Path, request, *, sha256: str, size: int, deadline_s: float = DEADLINE_SECONDS,
            progress=None, clock=time.monotonic) -> int:
    """Save the response *request()* returns as *dest*, if it verifies; return its size.

    Raises :class:`FetchError` with a readable message on any failure (network,
    HTTP protocol, disk, a wrong file, or the whole download taking longer than
    *deadline_s*); a partial or unverified file is never left behind.  The
    download goes to a temporary file of its own next to *dest*, so two fetches
    at once cannot mix their bytes, and the file is hashed again on disk before
    it is moved into place.  A certificate that cannot be checked raises
    :class:`CertificateError`.
    """
    dest = Path(dest)
    deadline = clock() + float(deadline_s)
    part: Path | None = None
    installed = False
    try:
        _make_download_dir(dest.parent)
        remove_stale_temps(dest)
        response = request()
        handle = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False)
        part = Path(handle.name)
        digest = hashlib.sha256()
        got = 0
        with response, handle:
            total = int(response.headers.get("Content-Length") or 0) or size
            while True:
                if clock() > deadline:
                    raise FetchError(f"download took longer than {deadline_s / 60:.0f} minutes; aborted")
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
        if got != size or digest.hexdigest() != sha256:
            raise FetchError(f"downloaded file did not verify (size {got}, sha256 {digest.hexdigest()[:12]}...; "
                             f"expected size {size}, sha256 {sha256[:12]}...); it was deleted")
        if part.stat().st_size != size or sha256_of(part) != sha256:
            raise FetchError("the downloaded file changed on disk before it was installed; it was deleted")
        # NamedTemporaryFile creates 0600; the server may run as another user.
        os.chmod(part, INSTALLED_MODE)
        part.replace(dest)
        installed = True
        return got
    except FetchError:
        raise
    except Exception as exc:  # noqa: BLE001 - network, HTTP protocol (http.client.HTTPException), disk
        kind = CertificateError if _is_certificate_failure(exc) else FetchError
        raise kind(f"download failed: {type(exc).__name__}: {exc}") from exc
    finally:
        if part is not None and not installed:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass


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
    except (FetchError, OSError) as exc:
        print(f"DB-Net weights: {exc}", file=sys.stderr)
        return 1
    print(f"DB-Net weights: {state} ({args.dest.name}, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
