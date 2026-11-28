"""
Reclaim an analysis's artefact tree whenever its row is deleted, by any path.

See ``uploads/signals.py`` for the rationale (bug B-L6-1).  Only the
``analyses/<analysis_id>/`` tree is removed here.  The upload file belongs to
``UploadedMedia`` (one media may have many analyses) and is never touched by
an analysis delete; the PDF is reclaimed by ``reports.signals`` because the
``GeneratedReport`` row cascades from the analysis and fires its own signal.

Admin deletion of an *in-flight* analysis is allowed (only the API refuses
it): the row and current artefacts are removed, and a worker thread that is
still running may recreate part of the directory.  The worker's later row
update affects zero rows and does not crash the delete; the stray directory
is the accepted trade-off.
"""
import logging

from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import AnalysisResult

logger = logging.getLogger('asg.storage')


@receiver(post_delete, sender=AnalysisResult, dispatch_uid='analysis.reclaim_artifacts')
def reclaim_analysis_artifacts(sender, instance, **kwargs):
    """Remove ``MEDIA_ROOT/analyses/<id>/`` once the row delete commits."""
    analysis_id = instance.analysis_id

    def reclaim():
        try:
            from common.storage import analysis_artifact_dir, delete_paths
            delete_paths([analysis_artifact_dir(analysis_id, create=False)])
        except Exception:                                  # noqa: BLE001
            logger.warning('Could not reclaim artefacts of analysis %s',
                           analysis_id, exc_info=True)

    transaction.on_commit(reclaim)
