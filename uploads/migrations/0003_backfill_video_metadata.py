"""
Best-effort backfill of fps / frame_count (and any missing width, height,
duration) for videos uploaded before those columns existed.

Reading container headers with OpenCV does not decode frames, so this is cheap.
It is deliberately forgiving: a missing file, an unopenable container or an
absent OpenCV leaves the row's values null (the API serves null) and never
fails the migration.  The upload length cap is NOT applied here.
"""
import math

from django.db import migrations


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def backfill(apps, schema_editor):
    try:
        import cv2
    except ImportError:
        return
    Media = apps.get_model('uploads', 'UploadedMedia')
    # The database being migrated, not 'default': `manage.py import_sqlite`
    # migrates a SQLite snapshot through a second connection alias.  (save()
    # below follows the row's own database.)
    rows = Media.objects.using(schema_editor.connection.alias)
    for media in rows.filter(media_type='video', frame_count__isnull=True).iterator():
        try:
            path = media.file.path if media.file else None
            if not path:
                continue
            capture = cv2.VideoCapture(str(path))
            try:
                if not capture.isOpened():
                    continue
                frames = _num(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = _num(capture.get(cv2.CAP_PROP_FPS))
                width = int(_num(capture.get(cv2.CAP_PROP_FRAME_WIDTH))) or None
                height = int(_num(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) or None
            finally:
                capture.release()
            if frames <= 0:
                continue
            media.frame_count = int(frames)
            media.fps = round(fps, 4) if fps > 0 else None
            if media.duration_seconds is None and fps > 0:
                media.duration_seconds = frames / fps
            if media.width is None:
                media.width = width
            if media.height is None:
                media.height = height
            media.save(update_fields=['frame_count', 'fps', 'duration_seconds', 'width', 'height'])
        except Exception:  # noqa: BLE001 - never block a migration on one bad file
            continue


class Migration(migrations.Migration):

    dependencies = [
        ('uploads', '0002_media_fps_frame_count'),
    ]

    operations = [
        migrations.RunPython(backfill, migrations.RunPython.noop),
    ]
