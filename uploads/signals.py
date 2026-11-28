"""
Reclaim an upload's file whenever its row is deleted, by *any* path.

Cleanup used to live only in the API delete views, so Django admin deletes
(single or bulk), ``User`` cascades and shell ``.delete()`` calls left the
bytes behind (bug B-L6-1).  ``post_delete`` fires for every one of those,
including cascaded rows, so the model layer is the one place that covers them.

The unlink is deferred with ``transaction.on_commit``: if the surrounding
transaction rolls back the row survives and its file must too.  Failures are
logged, never raised - leaking bytes is recoverable, a failed delete is not.
"""
import logging

from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import UploadedMedia

logger = logging.getLogger('asg.storage')


@receiver(post_delete, sender=UploadedMedia, dispatch_uid='uploads.reclaim_media_file')
def reclaim_media_file(sender, instance, **kwargs):
    """Delete the upload's ``FileField`` file once the row delete commits."""
    field_file = instance.file
    name = getattr(field_file, 'name', None)
    if not name:
        return
    storage = field_file.storage

    def reclaim():
        try:
            # FileSystemStorage refuses names escaping MEDIA_ROOT
            # (SuspiciousFileOperation), caught below; delete() is idempotent.
            storage.delete(name)
        except Exception:                                  # noqa: BLE001
            logger.warning('Could not remove upload file %s', name, exc_info=True)

    transaction.on_commit(reclaim)
