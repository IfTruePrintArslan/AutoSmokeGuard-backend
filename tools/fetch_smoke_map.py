#!/usr/bin/env python3
"""Download the smoke map's backbone (DINOv3 ViT-S/16) from Hugging Face.

Standard library only, like ``fetch_dbnet.py``, whose download code it uses: the
launcher calls this before any virtual environment exists, and the Docker build
calls it as a plain script.

The file is the unchanged ``model.safetensors`` of
``timm/vit_small_patch16_dinov3.lvd1689m`` at a pinned revision, published under the
DINOv3 License (copy in ``ml_assets/smoke_map/``).  It is too large to commit, so
each installation downloads it.  A download is accepted only when its size and
sha256 match the pins below (repeated from ``mlcore/config.py``; a test keeps them
equal).  Without it the analysis pipeline uses the next smoke source and says so.

Hugging Face answers with a redirect to its file servers; it is followed only over
https and only to Hugging Face's own hosts.  The request carries nothing but
Python's default headers.

Usage::

    python tools/fetch_smoke_map.py                 # -> <ml assets>/smoke_map/dinov3_vits16.safetensors
    python tools/fetch_smoke_map.py --dest PATH

``<ml assets>`` is ``$ASG_ML_ASSETS`` when set, else ``backend/ml_assets``.  Exit
status 0 when the file is present and verified, 1 otherwise (message on stderr).
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

try:   # imported as tools.fetch_smoke_map, or run as a script
    from tools import fetch_dbnet
except ImportError:
    import fetch_dbnet

FetchError = fetch_dbnet.FetchError
CertificateError = fetch_dbnet.CertificateError

BACKBONE_URL = ("https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/resolve/"
                "3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors")
BACKBONE_SHA256 = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"
BACKBONE_SIZE_BYTES = 86_362_376
#: Where the download may lead (the host itself or a subdomain); files come from *.hf.co.
ALLOWED_HOSTS = ("huggingface.co", "hf.co")
DEFAULT_DEST = fetch_dbnet.ml_assets_dir() / "smoke_map" / "dinov3_vits16.safetensors"


class OnlyHuggingFace(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only over https to one of :data:`ALLOWED_HOSTS`."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not fetch_dbnet.https_on(newurl, ALLOWED_HOSTS):
            raise FetchError("Hugging Face redirected the download somewhere unexpected; not followed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verified(path: Path, sha256: str = BACKBONE_SHA256, size: int = BACKBONE_SIZE_BYTES) -> bool:
    return fetch_dbnet.verified(path, sha256, size)


def fetch(dest: Path = DEFAULT_DEST, *, sha256: str = BACKBONE_SHA256, size: int = BACKBONE_SIZE_BYTES,
          timeout: float = 120.0, opener=None, progress=None, clock=time.monotonic) -> int:
    """Download, verify and atomically install the backbone at *dest*; return its size.

    Raises :class:`FetchError`; what is checked and cleaned up is ``fetch_dbnet.install``'s doing.
    """
    if opener is None:
        https = urllib.request.HTTPSHandler(context=fetch_dbnet.trusted_context())
        opener = urllib.request.build_opener(https, OnlyHuggingFace()).open
    return fetch_dbnet.install(dest, lambda: opener(urllib.request.Request(BACKBONE_URL), timeout=timeout),
                               sha256=sha256, size=size, progress=progress, clock=clock)


def ensure(dest: Path = DEFAULT_DEST, **kwargs) -> str:
    """``"present"`` when *dest* already verifies, ``"downloaded"`` after a good fetch; raises FetchError."""
    dest = Path(dest)
    if verified(dest, kwargs.get("sha256", BACKBONE_SHA256), kwargs.get("size", BACKBONE_SIZE_BYTES)):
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
        print(f"Smoke map backbone: {exc}", file=sys.stderr)
        return 1
    print(f"Smoke map backbone: {state} ({args.dest.name}, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
