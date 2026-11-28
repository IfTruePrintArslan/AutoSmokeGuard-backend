"""
Reclaim a report's PDF whenever its row is deleted, by any path.

See ``uploads/signals.py`` (bug B-L6-1).  The path is read from the row before
it vanishes, confined to ``MEDIA_ROOT`` by ``from_media_relative`` and again
by ``delete_paths``.
"""
import logging

from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import GeneratedReport

logger = logging.getLogger('asg.storage')


@receiver(post_delete, sender=GeneratedReport, dispatch_uid='reports.reclaim_pdf')
def reclaim_report_pdf(sender, instance, **kwargs):
    """Remove ``MEDIA_ROOT/<report_path>`` once the row delete commits."""
    relative = instance.report_path
    if not relative:
        return

    def reclaim():
        try:
            from common.storage import delete_paths, from_media_relative
            delete_paths([from_media_relative(relative)])
        except Exception:                                  # noqa: BLE001
            logger.warning('Could not reclaim report PDF %s', relative,
                           exc_info=True)

    transaction.on_commit(reclaim)
