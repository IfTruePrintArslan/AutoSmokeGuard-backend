"""
The single HTTP entry point to ``MEDIA_ROOT`` (security review ASG-04).

``serve_media`` answers every ``GET /media/<path>`` — under ``runserver``,
under gunicorn, and behind the bundled nginx, which now proxies ``/media/``
here instead of reading the volume itself.  One verifier, two ways of
delivering the bytes:

* **Django streams the file** (``ASG['MEDIA_ACCEL_REDIRECT_PREFIX']`` blank,
  the default): ``runserver`` and any deployment without nginx in front.
  Single-range ``Range`` requests are honoured (``206``/``416``), because
  Django's ``FileResponse`` ignores ``Range`` (verified on Django 6.0) and a
  ``<video>`` element cannot seek without it — Safari will not play at all.
* **nginx streams the file** (prefix set, e.g. ``/protected-media/``): the
  view answers with an empty body and ``X-Accel-Redirect: <prefix><path>``;
  nginx re-routes internally to an ``internal`` location aliased onto the
  shared volume and serves it with its own sendfile/Range handling.  The
  internal location is unreachable from outside, so there is no route to
  the files that skips this view.

Order of checks, and why each answer is what it is
--------------------------------------------------
1. ``MediaGuardMiddleware``'s guard (also enforced by the middleware itself,
   ahead of every other layer): ``reports/`` and traversal tricks -> ``404``,
   signed or not.  ``404`` so a blocked path is indistinguishable from a
   missing one.
2. Signature (:func:`common.media_signing.check_signature`) -> ``403`` with
   the project's ``{detail, code, errors}`` envelope.  Checked before the
   filesystem is touched, so a ``403`` says nothing about whether the file
   exists; existence is only ever revealed to a holder of a valid link.
3. Resolution inside ``MEDIA_ROOT`` and existence -> ``404``.
"""
import logging
import mimetypes
import re
from urllib.parse import quote

from django.core.exceptions import SuspiciousFileOperation
from django.http import (
    FileResponse,
    HttpResponse,
    HttpResponseNotFound,
    HttpResponseNotModified,
    JsonResponse,
    StreamingHttpResponse,
)
from django.utils.http import http_date
from django.views.decorators.http import require_safe
from django.views.static import was_modified_since

from . import media_signing
from .middleware import MediaGuardMiddleware
from .storage import from_media_relative

logger = logging.getLogger('asg.media')

#: ``Range: bytes=<first>-<last>`` — one range only.  A multi-range request
#: does not match and is answered with the whole file (RFC 9110 §14.2 lets a
#: server ignore ``Range``); no browser media stack sends one.
_SINGLE_RANGE_RE = re.compile(r'bytes=([0-9]*)-([0-9]*)', flags=re.ASCII)

#: Sentinel for a syntactically valid range that lies past the end of file.
_UNSATISFIABLE = object()

#: Read size for a partial (``206``) response.
_RANGE_BLOCK_SIZE = 64 * 1024


@require_safe
def serve_media(request, path):
    """``GET``/``HEAD /media/<path>?exp=..&sig=..`` — see the module docstring."""
    denial = MediaGuardMiddleware._denial_reason(path)
    if denial is not None:
        logger.warning('Blocked %s /media/%s from %s (%s)', request.method,
                       path, _client(request), denial)
        return HttpResponseNotFound()

    exp_raw = request.GET.get(media_signing.EXP_PARAM)
    verdict = media_signing.check_signature(
        path, exp_raw, request.GET.get(media_signing.SIG_PARAM),
    )
    if verdict is not None:
        return _refuse(request, path, verdict)

    try:
        full_path = from_media_relative(path)
    except SuspiciousFileOperation:
        return HttpResponseNotFound()
    if not full_path.is_file():
        return HttpResponseNotFound()

    content_type = _content_type(full_path)
    prefix = media_signing.accel_redirect_prefix()
    if prefix:
        # nginx keeps the upstream Content-Type on an X-Accel-Redirect; left
        # to Django's default it would be text/html, and with nosniff the
        # browser would then refuse to render the image.
        response = HttpResponse(content_type=content_type)
        response['X-Accel-Redirect'] = prefix + quote(path, safe='/')
    else:
        response = _file_response(request, full_path, content_type)

    response['Cache-Control'] = (
        f'private, max-age={media_signing.seconds_until(int(exp_raw))}'
    )
    response['X-Content-Type-Options'] = 'nosniff'
    return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _client(request):
    return request.META.get('REMOTE_ADDR', '?')


def _refuse(request, path, reason):
    """``403`` in the API's error envelope; never cached."""
    expired = reason == media_signing.EXPIRED
    # An expired link is ordinary (a page left open); anything else is a URL
    # this server did not issue as presented, which is worth a WARNING.
    logger.log(
        logging.INFO if expired else logging.WARNING,
        'Refused %s /media/%s from %s (%s)',
        request.method, path, _client(request), reason,
    )
    if expired:
        body = {'detail': 'This media link has expired. Reload the page to '
                          'get a fresh one.',
                'code': 'media_link_expired', 'errors': None}
    else:
        body = {'detail': 'This media link is not valid.',
                'code': 'media_link_invalid', 'errors': None}
    response = JsonResponse(body, status=403)
    response['Cache-Control'] = 'no-store'
    return response


def _content_type(full_path):
    """Content type by extension; a compressed (``.gz`` ...) file is opaque."""
    content_type, encoding = mimetypes.guess_type(str(full_path))
    if encoding:
        # Never let the browser transparently decompress a stored archive.
        return 'application/octet-stream'
    return content_type or 'application/octet-stream'


def _file_response(request, full_path, content_type):
    """Stream ``full_path`` from Django, honouring a single byte range."""
    stat = full_path.stat()
    last_modified = http_date(stat.st_mtime)
    if not was_modified_since(request.META.get('HTTP_IF_MODIFIED_SINCE'),
                              stat.st_mtime):
        response = HttpResponseNotModified()
        response['Last-Modified'] = last_modified
        return response

    size = stat.st_size
    byte_range = _requested_range(request, size, last_modified)

    if byte_range is _UNSATISFIABLE:
        response = HttpResponse(status=416)
        response['Content-Range'] = f'bytes */{size}'
    elif byte_range is not None:
        start, end = byte_range
        length = end - start + 1
        response = StreamingHttpResponse(
            _read_slice(full_path, start, length),
            status=206, content_type=content_type,
        )
        response['Content-Length'] = str(length)
        response['Content-Range'] = f'bytes {start}-{end}/{size}'
    else:
        response = FileResponse(full_path.open('rb'),
                                 content_type=content_type)

    response['Accept-Ranges'] = 'bytes'
    response['Last-Modified'] = last_modified
    return response


def _requested_range(request, size, last_modified):
    """
    ``(start, end)`` inclusive, ``None`` for the whole file, or
    :data:`_UNSATISFIABLE`.

    ``None`` (serve everything) is the answer for anything this does not
    fully understand — a multi-range or non-``bytes`` request, a reversed
    range, an ``If-Range`` that no longer matches — because a ``200`` with
    the full body is always a correct response to a ``Range`` request.
    """
    header = (request.META.get('HTTP_RANGE') or '').strip()
    if not header:
        return None
    if_range = request.META.get('HTTP_IF_RANGE')
    if if_range is not None and if_range.strip() != last_modified:
        return None

    match = _SINGLE_RANGE_RE.fullmatch(header)
    if match is None:
        return None
    first, last = match.groups()

    if not first:
        if not last:
            return None
        suffix = int(last)              # "bytes=-N": the final N bytes
        if suffix == 0 or size == 0:
            return _UNSATISFIABLE
        return max(0, size - suffix), size - 1

    start = int(first)
    if last and int(last) < start:
        return None                     # reversed: invalid, so ignored
    if start >= size:
        return _UNSATISFIABLE
    end = min(int(last), size - 1) if last else size - 1
    return start, end


def _read_slice(full_path, start, length):
    """
    Yield ``length`` bytes of ``full_path`` from ``start``.

    The file is opened on first iteration rather than up front, so a
    response that is never consumed (a ``HEAD``, a dropped client) leaks no
    handle; the ``with`` closes it on exhaustion or when the server closes
    the generator.
    """
    with full_path.open('rb') as handle:
        handle.seek(start)
        remaining = length
        while remaining > 0:
            chunk = handle.read(min(_RANGE_BLOCK_SIZE, remaining))
            if not chunk:
                return
            remaining -= len(chunk)
            yield chunk
