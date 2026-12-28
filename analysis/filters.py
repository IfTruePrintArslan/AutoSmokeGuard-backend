"""
Query filters for the analysis list and the history screen (UC-08).

The history table is the second-most-hit authenticated endpoint in the
product and the NFR gives it a two-second budget over a few thousand rows, so
every filter here is written with the query plan in mind:

* ``severity``, ``status`` and the date range hit indexed columns on
  ``analysis_result`` directly — no joins at all.
* ``search`` joins ``uploads_media`` on an indexed foreign key, one row to one
  row, so the join cannot multiply the result set.  It upper-cases through
  ICU, not the database's C library locale, so it folds Unicode the same way
  on every server — see :meth:`AnalysisFilter.filter_search`.
* ``vehicle_type`` is the awkward one.  ``.filter(vehicles__vehicle_type=...)``
  joins a *to-many* relation, which returns one row per matching detection —
  a truck seen in forty frames would appear forty times — and the usual fix,
  ``.distinct()``, forces the database to sort or hash the entire result set
  before paginating.  A ``pk__in`` subquery over the covered
  ``(analysis, frame_number)`` index gives the same answer, keeps every row
  unique by construction, and leaves the outer query able to stop at
  ``LIMIT 10``.  No ``.distinct()`` is needed anywhere in this module.

``ordering`` is a strict whitelist: an unrecognised value is a 400 rather
than a silently ignored parameter, so a typo in the front end surfaces
immediately instead of quietly serving the wrong order.
"""
from datetime import datetime, time, timedelta, timezone as dt_timezone

import django_filters
from django import forms
from django.db import connections
from django.db.models import F
from django.db.models.functions import Collate, Upper
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema_field

from .models import (
    STATUS_CHOICES, VEHICLE_UNIDENTIFIED, AnalysisResult, DetectedVehicle,
    IdentifiedVehicle,
)

#: ICU's root-locale collation.  initdb creates it on every PostgreSQL built
#: with ICU, which is the default from PostgreSQL 16 on (and what the
#: postgres:16 images, Homebrew, the EDB Windows installer and the PGDG
#: packages ship).
ICU_COLLATION = 'und-x-icu'


def icu_collation_available(connection):
    """Whether ``connection``'s server has :data:`ICU_COLLATION` (cached)."""
    known = getattr(connection, '_asg_has_icu_collation', None)
    if known is None:
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT EXISTS (SELECT 1 FROM pg_collation WHERE collname = %s)',
                [ICU_COLLATION])
            known = bool(cursor.fetchone()[0])
        connection._asg_has_icu_collation = known
    return known

#: Sort keys the client may ask for, ascending and descending.
ORDERING_FIELDS = (
    ('created_at', 'created_at'),
    ('total_vehicles', 'total_vehicles'),
    ('avg_confidence', 'avg_confidence'),
)

#: Exactly the strings the contract promises to accept for ``?ordering=``.
ALLOWED_ORDERING = tuple(
    prefix + name for name, _label in ORDERING_FIELDS for prefix in ('', '-')
)

SEVERITY_FILTER_CHOICES = (
    ('low', 'Low'),
    ('moderate', 'Moderate'),
    ('high', 'High'),
    ('none', 'None'),
)

VEHICLE_TYPE_FILTER_CHOICES = (
    ('car', 'Car'),
    ('motorcycle', 'Motorcycle'),
    ('bus', 'Bus'),
    ('truck', 'Truck'),
    ('vehicle', 'Vehicle'),
    (VEHICLE_UNIDENTIFIED, 'Vehicle not identified'),
)


class _TzOffsetField(forms.IntegerField):
    """Whole minutes east of UTC; the real-world range is -12:00..+14:00."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('min_value', -840)
        kwargs.setdefault('max_value', 840)
        super().__init__(*args, **kwargs)


class _TzOffsetFilter(django_filters.Filter):
    field_class = _TzOffsetField


class AnalysisFilterSet(django_filters.FilterSet):
    """
    Filters shared by ``GET /api/analysis`` and ``GET /api/history``.

    Every parameter is optional and independent; they compose with ``AND``.
    """

    status = django_filters.ChoiceFilter(
        choices=STATUS_CHOICES,
        help_text='pending | queued | running | done | failed | cancelled',
    )
    severity = django_filters.ChoiceFilter(
        field_name='overall_severity',
        choices=SEVERITY_FILTER_CHOICES,
        help_text="Overall verdict of the run: low | moderate | high | none.",
    )
    vehicle_type = django_filters.ChoiceFilter(
        choices=VEHICLE_TYPE_FILTER_CHOICES,
        method='filter_vehicle_type',
        help_text='Keep analyses containing at least one vehicle of this type.',
    )
    date_from = django_filters.DateFilter(
        method='filter_date_from',
        help_text='Inclusive lower bound on the run date (YYYY-MM-DD). The '
                  'day is the UTC day unless tz_offset is also sent.',
    )
    date_to = django_filters.DateFilter(
        method='filter_date_to',
        help_text='Inclusive upper bound on the run date (YYYY-MM-DD). The '
                  'day is the UTC day unless tz_offset is also sent.',
    )
    tz_offset = _TzOffsetFilter(
        method='filter_noop',
        help_text='Minutes east of UTC of the client (UTC+5 is 300, UTC-5 is '
                  '-300; JS: -new Date().getTimezoneOffset()), range '
                  '-840..840. Makes date_from/date_to local calendar days.',
    )
    search = django_filters.CharFilter(
        method='filter_search',
        help_text='Case-insensitive substring match on the source filename.',
    )
    plate = django_filters.CharFilter(
        method='filter_plate',
        help_text='Number plate, any spelling (LEA-1234, lea1234, LE): '
                  'normalised, then a substring match on the plate text.',
    )
    ordering = django_filters.OrderingFilter(
        fields=ORDERING_FIELDS,
        help_text='One of: ' + ', '.join(ALLOWED_ORDERING),
    )

    class Meta:
        model = AnalysisResult
        fields = ('status', 'severity', 'vehicle_type', 'date_from',
                  'date_to', 'tz_offset', 'search', 'plate', 'ordering')

    def _day_start_utc(self, day):
        """UTC instant of local midnight at the start of ``day``."""
        offset = self.form.cleaned_data.get('tz_offset') or 0
        local = datetime.combine(day, time.min, tzinfo=dt_timezone.utc)
        return local - timedelta(minutes=offset)

    @extend_schema_field(OpenApiTypes.INT)
    def filter_noop(self, queryset, name, value):
        """tz_offset only modifies date_from/date_to; it filters nothing."""
        return queryset

    def filter_date_from(self, queryset, name, value):
        """``created_at`` on or after the start of ``value`` (client's day)."""
        if not value:
            return queryset
        return queryset.filter(created_at__gte=self._day_start_utc(value))

    def filter_date_to(self, queryset, name, value):
        """``created_at`` before the start of the day after ``value``."""
        if not value:
            return queryset
        return queryset.filter(
            created_at__lt=self._day_start_utc(value + timedelta(days=1)))

    def filter_search(self, queryset, name, value):
        """
        Case-insensitive substring match on the source filename.

        Plain ``icontains`` compiles to ``UPPER(...) LIKE UPPER(...)``, and
        PostgreSQL's ``UPPER`` follows the database's C-library locale: in a
        cluster initialised with ``--locale=C`` it folds ASCII only, and no
        libc locale maps "ß" to "SS".  So both sides are upper-cased
        with Unicode's full case mapping instead — the column through the ICU
        collation, the search term with Python's ``str.upper()``, which
        implement the same Unicode rules ("Straße" -> "STRASSE",
        "ünicode" -> "ÜNICODE").  A server built without ICU keeps the plain
        ``icontains`` behaviour.
        """
        if not value:
            return queryset
        if not icu_collation_available(connections[queryset.db]):
            return queryset.filter(media__filename__icontains=value)
        return queryset.annotate(
            _filename_upper=Upper(Collate(F('media__filename'), ICU_COLLATION)),
        ).filter(_filename_upper__contains=value.upper())

    def filter_plate(self, queryset, name, value):
        """
        Analyses with an identified vehicle whose plate contains ``value``.

        The term is normalised exactly like stored plates; one that
        normalises to nothing (``"!!!"``) matches nothing rather than
        everything.  The plate text itself is never logged.
        """
        if not value or not value.strip():
            return queryset
        # Lazy: keeps this module importable without the ML package.
        from mlcore.plates.formats import normalise, split_year
        # Search on the core: "LEA-1234-24" finds a stored "LEA1234".
        needle, _year = split_year(normalise(value))
        if not needle:
            return queryset.none()
        # Subquery, not a join + distinct (see the module docstring).
        matching = IdentifiedVehicle.objects.filter(
            plate_text__icontains=needle).values('analysis_id')
        return queryset.filter(pk__in=matching)

    def filter_vehicle_type(self, queryset, name, value):
        """
        Keep analyses that detected at least one vehicle of ``value``.

        Implemented as a subquery rather than a join + ``.distinct()``; see
        the module docstring for why.
        """
        if not value:
            return queryset
        matching = (
            DetectedVehicle.objects
            .filter(vehicle_type=value)
            .values('analysis_id')
        )
        return queryset.filter(pk__in=matching)
