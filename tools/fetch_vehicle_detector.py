#!/usr/bin/env python3
"""Download the second vehicle detector (Objects365) from the Ultralytics assets on GitHub.

Standard library only, like ``fetch_dbnet.py``, whose download code it uses: the
launcher calls this before any virtual environment exists, and the Docker build
calls it as a plain script.

The file is Ultralytics' unchanged ``yolo26l-objv1-150.pt`` (AGPL-3.0, like the
other YOLO weights).  It is too large to commit, so each installation downloads
it.  A download is accepted only when its size and sha256 match the pins below
(repeated from ``mlcore/config.py``; a test keeps them equal).  Without it videos
are analysed with the first vehicle detector alone, and the result says so.

GitHub answers with a redirect to its file servers; it is followed only over https
and only to the hosts of GitHub releases.  The request carries nothing but
Python's default headers.

Usage::

    python tools/fetch_vehicle_detector.py              # -> <ml assets>/yolo26l_objects365.pt
    python tools/fetch_vehicle_detector.py --dest PATH

``<ml assets>`` is ``$ASG_ML_ASSETS`` when set, else ``backend/ml_assets``.  Exit
status 0 when the file is present and verified, 1 otherwise (message on stderr).
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

try:   # imported as tools.fetch_vehicle_detector, or run as a script
    from tools import fetch_dbnet
except ImportError:
    import fetch_dbnet

FetchError = fetch_dbnet.FetchError
CertificateError = fetch_dbnet.CertificateError

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-objv1-150.pt"
WEIGHTS_SHA256 = "9979d8da65b081857af3a049fb3dc40dc66a341e03a99700433400aa9be17800"
WEIGHTS_SIZE_BYTES = 54_105_317
#: Where the download may lead: GitHub and the two file servers of its releases.
ALLOWED_HOSTS = ("github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com")
DEFAULT_DEST = fetch_dbnet.ml_assets_dir() / "yolo26l_objects365.pt"


class OnlyGitHubReleases(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only over https to one of :data:`ALLOWED_HOSTS`."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not fetch_dbnet.https_on(newurl, ALLOWED_HOSTS):
            raise FetchError("GitHub redirected the download somewhere unexpected; not followed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verified(path: Path, sha256: str = WEIGHTS_SHA256, size: int = WEIGHTS_SIZE_BYTES) -> bool:
    return fetch_dbnet.verified(path, sha256, size)


def fetch(dest: Path = DEFAULT_DEST, *, sha256: str = WEIGHTS_SHA256, size: int = WEIGHTS_SIZE_BYTES,
          timeout: float = 120.0, opener=None, progress=None, clock=time.monotonic) -> int:
    """Download, verify and atomically install the weights at *dest*; return their size.

    Raises :class:`FetchError`; what is checked and cleaned up is ``fetch_dbnet.install``'s doing.
    """
    if opener is None:
        https = urllib.request.HTTPSHandler(context=fetch_dbnet.trusted_context())
        opener = urllib.request.build_opener(https, OnlyGitHubReleases()).open
    return fetch_dbnet.install(dest, lambda: opener(urllib.request.Request(WEIGHTS_URL), timeout=timeout),
                               sha256=sha256, size=size, progress=progress, clock=clock)


def ensure(dest: Path = DEFAULT_DEST, **kwargs) -> str:
    """``"present"`` when *dest* already verifies, ``"downloaded"`` after a good fetch; raises FetchError."""
    dest = Path(dest)
    if verified(dest, kwargs.get("sha256", WEIGHTS_SHA256), kwargs.get("size", WEIGHTS_SIZE_BYTES)):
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
        print(f"Second vehicle detector: {exc}", file=sys.stderr)
        return 1
    print(f"Second vehicle detector: {state} ({args.dest.name}, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
