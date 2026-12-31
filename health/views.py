"""
Liveness / readiness probe.

Sprint 1 shipped a bare ``{"status": "ok"}``.  That is enough to prove the WSGI
worker is breathing but says nothing about whether the service can actually do
its job, so the payload now also reports the three dependencies that can fail
independently of Django itself:

* **database** — a real ``SELECT 1``, not just "the settings parsed".
* **ml_assets** — are the YOLO and U-Net weight files present on disk, and are
  those of the smoke map the pinned ones?  A deployment that forgot to mount
  the model volume, or whose download failed, looks perfectly healthy until the
  first upload; this catches it at boot.
* **worker** — is background analysis enabled in this process?

The endpoint is deliberately unauthenticated and unthrottled: container
orchestrators, uptime monitors and the front end's "backend reachable?" banner
all need it, and none of them can carry a JWT.  It leaks nothing beyond
booleans and a version string.
"""
import logging
from pathlib import Path

from django.conf import settings
from django.db import connections
from django.utils import timezone
from drf_spectacular.utils import extend_schema
from rest_framework import status as http_status
from rest_framework.decorators import (
    api_view,
    authentication_classes,
    permission_classes,
    throttle_classes,
)
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

logger = logging.getLogger('asg.health')

SERVICE_NAME = 'autosmokeguard-backend'


def _database_status():
    """Return 'ok' if the default database answers a trivial query."""
    try:
        with connections['default'].cursor() as cursor:
            cursor.execute('SELECT 1')
            cursor.fetchone()
        return 'ok'
    except Exception:
        # Any driver/connection error at all means "not ready". The detail is
        # already on the ERROR log via django.db; the probe stays opaque.
        return 'error'


def _motion_reader_status():
    """Whether the file that corrects the smoke map of a video is there and is the pinned one."""
    try:
        from mlcore import MLConfig
        from mlcore.smoke_motion import motion_reader_status

        return motion_reader_status(MLConfig().validate().smoke_motion_weights)[0]
    except Exception:  # noqa: BLE001 - a probe reports, it does not fail
        logger.warning('Could not ask mlcore for the motion reader.', exc_info=True)
        return False


def _smoke_map_status():
    """
    Whether both files of the smoke map are there and are the pinned ones;
    anything else is refused by the pipeline, which then uses a weaker detector.

    ``mlcore`` is imported lazily and remembers the checksums, so only the
    first probe of a process reads the files (about 100 MB).
    """
    try:
        from mlcore import MLConfig
        from mlcore.smoke_map import smoke_map_status

        config = MLConfig().validate()
        return smoke_map_status(config.smoke_map_backbone, config.smoke_map_head)[0]
    except Exception:  # noqa: BLE001 - a probe reports, it does not fail
        logger.warning('Could not ask mlcore for the smoke map.', exc_info=True)
        return False


def _second_vehicle_detector_status():
    """Whether the second vehicle detector of videos is there and is the pinned file."""
    try:
        from mlcore import MLConfig
        from mlcore.config import SMOKE_MAP_SECOND_SHA256
        from mlcore.weights import PinnedFile

        path = MLConfig().validate().smoke_map_second_weights
        return bool(path) and PinnedFile('second vehicle detector', Path(path), SMOKE_MAP_SECOND_SHA256,
                                         '').status()[0]
    except Exception:  # noqa: BLE001 - a probe reports, it does not fail
        logger.warning('Could not ask mlcore for the second vehicle detector.', exc_info=True)
        return False


def _ml_asset_status():
    """Report which model weights are there to be used."""
    asg = getattr(settings, 'ASG', {})
    yolo = asg.get('YOLO_WEIGHTS')
    segmenter = asg.get('SEGMENTER_WEIGHTS')
    return {
        'yolo': bool(yolo) and yolo.exists(),
        'segmenter': bool(segmenter) and segmenter.exists(),
        'motion_reader': _motion_reader_status(),
        'smoke_map': _smoke_map_status(),
        'second_vehicle_detector': _second_vehicle_detector_status(),
    }


@extend_schema(
    summary='Service health',
    description='Unauthenticated liveness/readiness probe. Returns 200 when '
                'the service and its database are usable, 503 otherwise.',
    auth=[],
    responses={200: dict, 503: dict},
)
@api_view(['GET'])
@authentication_classes([])
@permission_classes([AllowAny])
@throttle_classes([])
def health_check(request):
    """
    Liveness probe — confirms the service is up, reachable and wired together.

    Answers HTTP 200 with ``status: 'ok'`` when everything required to serve
    traffic is available, or HTTP 503 with ``status: 'degraded'`` when the
    database is unreachable.  Missing ML weights are reported but do **not**
    fail the probe: the API (auth, history, report download) still works
    without them, only new analyses would not.
    """
    database = _database_status()
    asg = getattr(settings, 'ASG', {})

    payload = {
        'status': 'ok' if database == 'ok' else 'degraded',
        'service': SERVICE_NAME,
        'version': settings.SPECTACULAR_SETTINGS.get('VERSION', '1.0.0'),
        'database': database,
        'ml_assets': _ml_asset_status(),
        'worker': 'enabled' if asg.get('WORKER_ENABLED') else 'disabled',
        'time': timezone.now().isoformat(),
    }

    code = (
        http_status.HTTP_200_OK if database == 'ok'
        else http_status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return Response(payload, status=code)
