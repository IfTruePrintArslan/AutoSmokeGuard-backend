"""
Query filters for ``GET /api/media``.

Same mechanism as the analysis and history filters: an unrecognised value is a
400 ``validation_error`` (raised by ``DjangoFilterBackend``) rather than a
silently ignored parameter, so a typo never quietly serves the unfiltered list.
An empty value (``?media_type=``) means "no filter", as it does elsewhere.
"""
import django_filters

from .models import MEDIA_TYPE_CHOICES, UploadedMedia


class MediaFilterSet(django_filters.FilterSet):
    """Filters accepted by the media list endpoint."""

    media_type = django_filters.ChoiceFilter(
        choices=MEDIA_TYPE_CHOICES,
        help_text='image | video',
    )

    class Meta:
        model = UploadedMedia
        fields = ('media_type',)
