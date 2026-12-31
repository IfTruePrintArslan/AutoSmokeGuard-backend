"""
Serializers for the analysis API — the frozen wire shapes.

Three conventions run through this module.

**Stored paths are relative; the wire carries URLs.**  Every ``*_path`` column
holds a ``MEDIA_ROOT``-relative string so the media tree can be moved to
another volume or an object store without rewriting rows.  The client can do
nothing useful with that, so every one of them is passed through
:func:`common.storage.media_url` on the way out.  The contract keeps the
``crop_path`` / ``mask_path`` field *names* even though the values are URLs,
so those names are preserved here rather than "corrected".

**The row shape is the unit of reuse.**  ``AnalysisRowSerializer`` is what
``/api/analysis``, ``/api/history`` and the dashboard's ``recent_analyses``
all emit; ``AnalysisDetailSerializer`` extends it rather than redefining it,
so the two can never drift.  ``report_status`` is therefore a *detail* field
only: it answers "is my PDF still coming?", which is a question asked by the
one screen watching one analysis, not by a table of a hundred of them.

**Runtime facts hide inside ``settings_snapshot``.**  The frozen schema has no
column for ``segmenter_mode``, ``device`` or the annotated-frame list, and
adding one would mean a migration this agent is not allowed to write.  The
worker stashes them under a reserved ``_runtime`` key inside the snapshot
JSON; :class:`AnalysisDetailSerializer` lifts them to the top level and
removes the key, so the ``settings_snapshot`` the API exposes stays pure
configuration.
"""
import re

from django.core.exceptions import ObjectDoesNotExist
from drf_spectacular.utils import extend_schema_field
from rest_framework import serializers

from common.storage import media_url

from .models import (
    REPORT_PENDING,
    REPORT_READY,
    REPORT_STATUS_CHOICES,
    SEVERITY_CHOICES,
    public_severity,
    STATUS_CHOICES,
    VEHICLE_TYPE_CHOICES,
    VEHICLE_UNIDENTIFIED,
    PLATE_READ,
    PLATE_SKIPPED,
    PLATE_SOURCE_CHOICES,
    PLATE_SOURCE_OFFICER,
    PLATE_STATUS_CHOICES,
    PLATE_UNCERTAIN,
    AnalysisResult,
    DetectedVehicle,
    IdentifiedVehicle,
    SmokeRegion,
)
from .services import RUNTIME_KEY

# ---------------------------------------------------------------------------
# Leaf shapes
# ---------------------------------------------------------------------------


class MediaBriefSerializer(serializers.Serializer):
    """The media fields an analysis row needs to render a list item."""

    media_id = serializers.UUIDField(read_only=True)
    filename = serializers.CharField(read_only=True)
    media_type = serializers.CharField(read_only=True)
    # The media's OWN properties (not processing time -- that is the
    # analysis's ``duration_seconds``).  Null when unknown / not a video.
    width = serializers.IntegerField(read_only=True, allow_null=True)
    height = serializers.IntegerField(read_only=True, allow_null=True)
    duration_seconds = serializers.FloatField(read_only=True, allow_null=True)
    fps = serializers.FloatField(read_only=True, allow_null=True)
    frame_count = serializers.IntegerField(read_only=True, allow_null=True)
    url = serializers.SerializerMethodField()

    def get_url(self, media) -> str | None:
        """Public URL of the original upload."""
        return media_url(media.file_path or getattr(media.file, 'name', ''))


class ReportBriefSerializer(serializers.Serializer):
    """Just enough of a report for a row to link to it."""

    report_id = serializers.UUIDField(read_only=True)
    generated_at = serializers.DateTimeField(read_only=True)


class BoundingBoxSerializer(serializers.Serializer):
    """
    Pixel box in source-image coordinates.

    Every component defaults to ``0`` so a row whose ``bounding_box`` JSON is
    empty or partial — a half-written record from an older pipeline build —
    renders as a degenerate box instead of blowing up the whole response.
    """

    x = serializers.IntegerField(default=0)
    y = serializers.IntegerField(default=0)
    w = serializers.IntegerField(default=0)
    h = serializers.IntegerField(default=0)


class SeverityCountsSerializer(serializers.Serializer):
    """Histogram of smoke regions by severity band."""

    low = serializers.IntegerField(default=0)
    moderate = serializers.IntegerField(default=0)
    high = serializers.IntegerField(default=0)


# ---------------------------------------------------------------------------
# Detection hierarchy
# ---------------------------------------------------------------------------


class MaskBoxSerializer(serializers.Serializer):
    """Where ``mask_path``'s PNG sits on the frame it was segmented from."""

    x = serializers.IntegerField()
    y = serializers.IntegerField()
    width = serializers.IntegerField()
    height = serializers.IntegerField()
    frame_width = serializers.IntegerField()
    frame_height = serializers.IntegerField()
    frame_index = serializers.IntegerField(allow_null=True)
    timestamp_seconds = serializers.FloatField(allow_null=True)


class SmokeRegionSerializer(serializers.ModelSerializer):
    """One segmented smoke plume hanging off a detected vehicle."""

    mask_path = serializers.SerializerMethodField()
    mask_box = serializers.SerializerMethodField()

    class Meta:
        model = SmokeRegion
        fields = ('smoke_id', 'mask_path', 'mask_box', 'intensity',
                  'severity', 'confidence', 'area_ratio', 'opacity')
        read_only_fields = fields

    @extend_schema_field(MaskBoxSerializer(allow_null=True))
    def get_mask_box(self, region):
        """
        Placement of the mask PNG in source-frame pixels, or ``null``.

        ``frame_index`` / ``timestamp_seconds`` are the owning vehicle's (a
        region is always detected on its vehicle's frame).  ``null`` for rows
        saved before placement was recorded, or when no mask was written.
        """
        box = region.mask_box
        if not region.mask_path or not isinstance(box, dict):
            return None
        try:
            vehicle = region.vehicle
            return {
                'x': int(box['x']), 'y': int(box['y']),
                'width': int(box['width']), 'height': int(box['height']),
                'frame_width': int(box['frame_width']),
                'frame_height': int(box['frame_height']),
                'frame_index': vehicle.frame_number,
                'timestamp_seconds': vehicle.timestamp_seconds,
            }
        except (KeyError, TypeError, ValueError):
            return None

    def get_mask_path(self, region) -> str | None:
        """URL of the binary mask PNG, or ``null`` when none was written."""
        return media_url(region.mask_path)


class DetectedVehicleSerializer(serializers.ModelSerializer):
    """
    One vehicle the detector found, with its smoke region if it had one.

    The contract exposes ``smoke`` as a single object or ``null`` even though
    the schema models it one-to-many.  The pipeline produces at most one
    region per vehicle (it segments a single exhaust ROI), so the first one is
    *the* one; keeping the relation one-to-many leaves room for per-plume
    tracking later without a migration.

    ``smoke_regions`` is read through ``list(...)`` so a prefetched cache is
    used as-is.  Calling ``.first()`` would issue a fresh query per vehicle
    and reintroduce the N+1 the detail view's ``prefetch_related`` removes.

    Smoke that could not be assigned to one of the detected vehicles comes as a row of type
    ``unidentified`` ("Vehicle not identified"), in a video one for each frame
    with it, around the smoke instead of a vehicle: ``confidence``,
    ``crop_path`` and ``identified_vehicle_id`` are ``null``, and
    ``total_vehicles`` does not count it.
    """

    vehicle_type_label = serializers.CharField(source='get_vehicle_type_display',
                                               read_only=True)
    confidence = serializers.SerializerMethodField()
    bounding_box = BoundingBoxSerializer(read_only=True)
    crop_path = serializers.SerializerMethodField()
    smoke = serializers.SerializerMethodField()
    identified_vehicle_id = serializers.UUIDField(read_only=True,
                                                  allow_null=True)

    class Meta:
        model = DetectedVehicle
        fields = ('vehicle_id', 'vehicle_type', 'bounding_box', 'confidence',
                  'frame_number', 'timestamp_seconds', 'crop_path', 'smoke',
                  'identified_vehicle_id', 'vehicle_type_label')
        read_only_fields = fields

    def get_confidence(self, vehicle) -> float | None:
        """Detector confidence, 0-1; ``null`` when no detected vehicle is behind the row."""
        return None if vehicle.vehicle_type == VEHICLE_UNIDENTIFIED else vehicle.confidence

    def get_crop_path(self, vehicle) -> str | None:
        """URL of the cropped vehicle JPEG, or ``null``."""
        return media_url(vehicle.crop_path)

    @extend_schema_field(SmokeRegionSerializer(allow_null=True))
    def get_smoke(self, vehicle):
        """The vehicle's smoke region, or ``null`` when it was clean."""
        regions = list(vehicle.smoke_regions.all())
        if not regions:
            return None
        return SmokeRegionSerializer(regions[0], context=self.context).data


# ---------------------------------------------------------------------------
# Number plates
# ---------------------------------------------------------------------------

#: The one 400 message for an unusable officer-entered plate.
PLATE_INPUT_MESSAGE = 'Enter 2–10 letters and digits, e.g. LEA-1234.'
_PLATE_CORE = re.compile(r'^[A-Z0-9]{2,10}$')


def _plate_formats():
    """``mlcore.plates.formats``, imported lazily (pure Python, no models)."""
    from mlcore.plates import formats
    return formats


def clean_officer_plate(raw):
    """
    Parse an officer-typed plate into ``(text, year)``.

    Officers are authoritative, so the rule is deliberately looser than the
    automatic reader's: after normalisation the core only has to be 2-10 of
    A-Z0-9 (personalised plates exist).  Raises ``ValueError`` otherwise.
    """
    formats = _plate_formats()
    text, year = formats.split_year(formats.normalise(raw))
    if not _PLATE_CORE.match(text):
        raise ValueError(PLATE_INPUT_MESSAGE)
    return text, year or ''


def plate_display(text):
    """Human form of a stored plate, e.g. ``LEA1234`` -> ``LEA-1234``."""
    return _plate_formats().display(text) if text else ''


class PlateSerializer(serializers.Serializer):
    """The plate half of an identified vehicle."""

    text = serializers.CharField()
    display = serializers.CharField()
    text_auto = serializers.CharField()
    year = serializers.CharField()
    year_auto = serializers.CharField()
    status = serializers.ChoiceField(choices=PLATE_STATUS_CHOICES)
    confidence = serializers.FloatField(allow_null=True)
    source = serializers.ChoiceField(choices=PLATE_SOURCE_CHOICES)
    image = serializers.CharField(allow_null=True)
    corrected_at = serializers.DateTimeField(allow_null=True)
    corrected_by = serializers.CharField(allow_null=True)


class IdentifiedVehicleSerializer(serializers.ModelSerializer):
    """
    One physical vehicle with its plate.

    Reads ``detection_count`` / ``has_smoke_flag`` annotations when the
    queryset carries them (see ``views.identified_queryset``) and falls back
    to per-row queries otherwise.
    """

    detections = serializers.SerializerMethodField()
    has_smoke = serializers.SerializerMethodField()
    crop = serializers.SerializerMethodField()
    plate = serializers.SerializerMethodField()

    class Meta:
        model = IdentifiedVehicle
        fields = ('id', 'track_index', 'vehicle_type', 'detections',
                  'has_smoke', 'crop', 'plate')
        read_only_fields = fields

    def get_detections(self, obj) -> int:
        count = getattr(obj, 'detection_count', None)
        return obj.detections.count() if count is None else count

    def get_has_smoke(self, obj) -> bool:
        flag = getattr(obj, 'has_smoke_flag', None)
        if flag is None:
            return SmokeRegion.objects.filter(vehicle__identified_vehicle=obj).exists()
        return bool(flag)

    def get_crop(self, obj) -> str | None:
        return media_url(obj.crop_path)

    @extend_schema_field(PlateSerializer)
    def get_plate(self, obj):
        corrector = obj.plate_corrected_by
        return {
            'text': obj.plate_text,
            'display': plate_display(obj.plate_text),
            'text_auto': obj.plate_text_auto,
            'year': obj.plate_year,
            'year_auto': obj.plate_year_auto,
            'status': obj.plate_status,
            'confidence': obj.plate_confidence,
            'source': obj.plate_source,
            'image': media_url(obj.plate_image_path),
            'corrected_at': (
                serializers.DateTimeField().to_representation(
                    obj.plate_corrected_at)
                if obj.plate_corrected_at else None),
            'corrected_by': corrector.get_full_name() if corrector else None,
        }


class PlateRunSerializer(serializers.Serializer):
    status = serializers.CharField(allow_blank=True)
    reason = serializers.CharField(allow_blank=True)
    counts = serializers.DictField(child=serializers.IntegerField())


#: What an officer may type: ASCII letters, digits, spaces and hyphens.
_OFFICER_CHARS = re.compile(r'^[A-Za-z0-9 \-]*$')
_ASCII_SPACE = ' \t\r\n'


class StrictTextField(serializers.CharField):
    """
    A ``CharField`` that accepts only a real JSON string.

    DRF's stock field coerces numbers (``123`` -> ``"123"``), which would store
    something the officer never typed.
    """

    def to_internal_value(self, data):
        if not isinstance(data, str):
            self.fail('invalid')
        return super().to_internal_value(data)


class PlateCorrectionSerializer(serializers.Serializer):
    """
    Body of ``PATCH .../identified-vehicles/{id}/plate``.

    ``plate_text`` must be a JSON string made only of ASCII letters, digits,
    spaces and hyphens: anything else (``"ÄÖÜ12"``, ``"LEA_1234"``) is a 400
    rather than being silently stripped, so what is saved is what was typed.
    The accepted text is then normalised like the automatic reader's output,
    which still drops province words such as ``PUNJAB`` and splits off a
    registration year.  Blank input reverts to the automatic reading.
    """

    plate_text = StrictTextField(
        allow_blank=True, trim_whitespace=False,
        error_messages={'invalid': PLATE_INPUT_MESSAGE,
                        'null': PLATE_INPUT_MESSAGE,
                        'required': PLATE_INPUT_MESSAGE})

    # The body is required even on PATCH.  drf-spectacular marks a PATCH
    # serializer ``partial`` (every field optional, "Patched" component);
    # this one is never partial, so ignore that assignment.
    @property
    def partial(self):
        return False

    @partial.setter
    def partial(self, value):
        pass

    def validate(self, attrs):
        raw = attrs['plate_text'].strip(_ASCII_SPACE)
        if not raw:
            return {'revert': True}
        if not _OFFICER_CHARS.match(raw):
            raise serializers.ValidationError({'plate_text': [PLATE_INPUT_MESSAGE]})
        try:
            text, year = clean_officer_plate(raw)
        except ValueError:
            raise serializers.ValidationError({'plate_text': [PLATE_INPUT_MESSAGE]})
        return {'revert': False, 'text': text, 'year': year}


# ---------------------------------------------------------------------------
# Analysis rows
# ---------------------------------------------------------------------------


class AnalysisRowSerializer(serializers.ModelSerializer):
    """
    The list shape: one analysis summarised for a table or a card.

    Requires ``select_related('media', 'report')`` on the queryset — without
    it every row costs two extra queries, which is precisely the N+1 the
    history endpoint's performance budget forbids.
    """

    media = MediaBriefSerializer(read_only=True)
    duration_seconds = serializers.FloatField(read_only=True, allow_null=True)
    severity_counts = SeverityCountsSerializer(read_only=True)
    overall_severity = serializers.SerializerMethodField()
    preview_url = serializers.SerializerMethodField()
    report = serializers.SerializerMethodField()

    class Meta:
        model = AnalysisResult
        fields = ('analysis_id', 'media', 'status', 'progress', 'created_at',
                  'start_time', 'end_time', 'duration_seconds',
                  'total_vehicles', 'total_smoke', 'avg_confidence',
                  'overall_severity', 'severity_counts', 'preview_url',
                  'report')
        read_only_fields = fields

    def get_overall_severity(self, analysis) -> str | None:
        """Severity band, ``"none"`` for a clean completed run, else ``null``."""
        return public_severity(analysis.status, analysis.overall_severity)

    def get_preview_url(self, analysis) -> str | None:
        """URL of the annotated preview frame, or ``null``."""
        return media_url(analysis.preview_path)

    @staticmethod
    def _report_of(analysis):
        """The related report, or ``None`` when no PDF has been produced."""
        try:
            return analysis.report
        except ObjectDoesNotExist:
            return None

    @extend_schema_field(ReportBriefSerializer(allow_null=True))
    def get_report(self, analysis):
        """``{report_id, generated_at}`` once a PDF exists, else ``null``."""
        report = self._report_of(analysis)
        if report is None:
            return None
        return ReportBriefSerializer(report).data


class HistoryPlateSerializer(serializers.Serializer):
    """A plate on a history row: never shown without its status."""

    display = serializers.CharField()
    status = serializers.ChoiceField(choices=PLATE_STATUS_CHOICES)
    source = serializers.ChoiceField(choices=PLATE_SOURCE_CHOICES)


class HistoryRowSerializer(AnalysisRowSerializer):
    """
    History row: the list shape plus the owner and up to five plates.

    Requires ``select_related('user')`` and ``prefetch_related(
    'identified_vehicles')`` on the queryset.
    """

    owner = serializers.SerializerMethodField()
    plates = serializers.SerializerMethodField()

    class Meta(AnalysisRowSerializer.Meta):
        fields = AnalysisRowSerializer.Meta.fields + ('owner', 'plates')
        read_only_fields = fields

    def get_owner(self, analysis) -> str:
        return analysis.user.get_full_name()

    @extend_schema_field(HistoryPlateSerializer(many=True))
    def get_plates(self, analysis):
        """Up to five distinct plates, each with the status it carries."""
        shown, seen = [], set()
        for iv in analysis.identified_vehicles.all():
            if not iv.plate_text:
                continue
            if not (iv.plate_status in (PLATE_READ, PLATE_UNCERTAIN)
                    or iv.plate_source == PLATE_SOURCE_OFFICER):
                continue
            display = plate_display(iv.plate_text)
            if display in seen:
                continue
            seen.add(display)
            shown.append({'display': display, 'status': iv.plate_status,
                          'source': iv.plate_source})
            if len(shown) == 5:
                break
        return shown


class SmokeDetectorSerializer(serializers.Serializer):
    """Which smoke detector made a result (``mlcore.run_notes``)."""

    source = serializers.ChoiceField(choices=[
        ('smoke_map', 'Smoke map'),
        ('dbnet', 'DB-Net regions confirmed by SmokeUNet'),
        ('exhaust_roi', 'SmokeUNet at the exhaust of each vehicle'),
        ('classical', 'Image filter at the exhaust of each vehicle'),
    ])
    backup = serializers.BooleanField(
        help_text='Something stood in for a better part of the detector, or '
                  'did not work.')
    note = serializers.CharField(
        allow_blank=True,
        help_text='What and why, in plain sentences; empty when there is '
                  'nothing to say. With `backup` false it names a step that '
                  'only improves the smoke map and did not run.')


class AnalysisDetailSerializer(AnalysisRowSerializer):
    """
    The full result: the row plus every detection and the run's provenance.

    Requires ``select_related('media', 'user', 'report')`` and
    ``prefetch_related('vehicles__smoke_regions')``.
    """

    settings_snapshot = serializers.SerializerMethodField()
    annotated_frames = serializers.SerializerMethodField()
    vehicles = DetectedVehicleSerializer(many=True, read_only=True)
    segmenter_mode = serializers.SerializerMethodField()
    device = serializers.SerializerMethodField()
    report_status = serializers.SerializerMethodField()
    identified_vehicles = IdentifiedVehicleSerializer(many=True,
                                                      read_only=True)
    plate_run = serializers.SerializerMethodField()
    report_stale = serializers.SerializerMethodField()
    smoke_detector = serializers.SerializerMethodField()

    class Meta(AnalysisRowSerializer.Meta):
        # ``report_status`` is appended, never inserted: the key is additive
        # and a client that has never heard of it keeps working unchanged.
        fields = AnalysisRowSerializer.Meta.fields + (
            'settings_snapshot', 'frames_processed', 'error_message',
            'annotated_frames', 'vehicles', 'segmenter_mode', 'device',
            'report_status', 'identified_vehicles', 'plate_run',
            'report_stale', 'smoke_detector',
        )
        read_only_fields = fields

    @extend_schema_field(PlateRunSerializer)
    def get_plate_run(self, analysis):
        """Whether plate reading ran; blank status = pre-feature analysis."""
        return {
            'status': analysis.plate_run_status,
            'reason': analysis.plate_run_reason,
            'counts': analysis.plate_counts or {},
        }

    def get_report_stale(self, analysis) -> bool:
        """A plate was corrected and a PDF exists that does not reflect it.

        ``report_stale_at`` is stamped on every effective correction and
        cleared when a render that began after it finishes, so "stamp set and
        a report exists" is exactly "the PDF is out of date".
        """
        return (analysis.report_stale_at is not None
                and self._report_of(analysis) is not None)

    @staticmethod
    def _runtime(analysis):
        """The worker's stashed runtime facts, or an empty mapping."""
        snapshot = analysis.settings_snapshot or {}
        runtime = snapshot.get(RUNTIME_KEY)
        return runtime if isinstance(runtime, dict) else {}

    @extend_schema_field(SmokeDetectorSerializer(allow_null=True))
    def get_smoke_detector(self, analysis):
        """Which smoke detector ran and whether it was a backup; ``null`` before this was recorded."""
        found = self._runtime(analysis).get('smoke_detector')
        if not isinstance(found, dict) or not found.get('source'):
            return None
        note = str(found.get('note') or '')
        return {'source': str(found['source']), 'backup': bool(found.get('backup')), 'note': note}

    @extend_schema_field(serializers.DictField())
    def get_settings_snapshot(self, analysis):
        """The frozen configuration, with the runtime stash removed."""
        snapshot = dict(analysis.settings_snapshot or {})
        snapshot.pop(RUNTIME_KEY, None)
        return snapshot

    @extend_schema_field(serializers.ListField(child=serializers.CharField()))
    def get_annotated_frames(self, analysis):
        """URLs of the annotated frames the pipeline kept."""
        frames = self._runtime(analysis).get('annotated_frames') or []
        return [url for url in (media_url(frame) for frame in frames) if url]

    def get_segmenter_mode(self, analysis) -> str:
        """``'unet'`` or ``'classical'`` — which segmenter actually ran."""
        return self._runtime(analysis).get('segmenter_mode') or ''

    def get_device(self, analysis) -> str:
        """``'mps'``, ``'cuda:0'`` or ``'cpu'`` — where inference ran."""
        return self._runtime(analysis).get('device') or ''

    @extend_schema_field(serializers.ChoiceField(choices=REPORT_STATUS_CHOICES))
    def get_report_status(self, analysis):
        """
        Where the PDF for this run has got to — the server's own answer.

        Exists so a client never has to infer it from a clock.  ``report``
        being ``null`` on a ``done`` analysis is ambiguous between "the PDF is
        being written right now" and "rendering it failed two seconds in", and
        the only way to tell the difference without this field is to wait out
        the server's entire 30-second budget and see whether one turns up.

        The stored column is reported as-is with one reconciliation: a row
        still on the ``pending`` default that nevertheless *has* a report
        predates this field (or was written by a build without it), and a PDF
        that exists is ``ready`` whatever the column says.  The reconciliation
        is deliberately confined to ``pending`` — a stored ``failed`` survives
        a report row left over from an earlier successful render, because the
        latest attempt really did fail and saying otherwise would re-hide
        exactly what this field was added to surface.

        No extra query: ``report`` is already select_related by the detail
        queryset, and ``get_report`` above reads the same cached relation.
        """
        stored = analysis.report_status or REPORT_PENDING
        if stored == REPORT_PENDING and self._report_of(analysis) is not None:
            return REPORT_READY
        return stored


# ---------------------------------------------------------------------------
# Job status
# ---------------------------------------------------------------------------


class StatusSerializer(serializers.Serializer):
    """
    The polling shape. Built from a ``.values()`` dict, never a model.

    The front end hits this every second while a run is in flight, so it must
    stay a single indexed read of a handful of columns: no related objects, no
    properties, no serializer method fields that lazy-load.
    """

    job_id = serializers.UUIDField(read_only=True)
    analysis_id = serializers.UUIDField(read_only=True)
    status = serializers.ChoiceField(choices=STATUS_CHOICES, read_only=True)
    progress = serializers.IntegerField(read_only=True)
    stage = serializers.CharField(read_only=True, allow_blank=True)
    started_at = serializers.DateTimeField(read_only=True, allow_null=True)
    ended_at = serializers.DateTimeField(read_only=True, allow_null=True)
    error_message = serializers.CharField(read_only=True, allow_blank=True)
    report_id = serializers.UUIDField(read_only=True, allow_null=True)
    total_vehicles = serializers.IntegerField(read_only=True)
    total_smoke = serializers.IntegerField(read_only=True)
    # CharField, not ChoiceField: see SeveritySliceSerializer for why a second
    # field name carrying the severity vocabulary confuses enum naming in the
    # generated OpenAPI document. Values are low|moderate|high|none|null.
    overall_severity = serializers.CharField(read_only=True, allow_null=True)
    # Appended, never inserted (additive, like report_status on the detail).
    # True once a cancel has been accepted for this run: on a ``running`` row
    # it means "stopping" (stage ``cancelling``) so a client can disable its
    # Cancel button and keep polling; on a ``cancelled`` row it is simply
    # always true.
    cancel_requested = serializers.BooleanField(read_only=True)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class AnalysisSettingsSerializer(serializers.Serializer):
    """
    Per-run overrides a client may send with ``POST /api/analyze``.

    Deliberately **unbounded at the boundary**: no ``min_value`` /
    ``max_value``.  A slider that overshoots, a stale front end or a curl typo
    should not cost the user a 400 — the server clamps the value into a range
    the pipeline can survive (see
    :func:`analysis.services.build_settings_snapshot`) and records what it
    actually used in ``settings_snapshot``.  Only genuinely un-coercible input
    (``"abc"`` for a float) is rejected.
    """

    confidence_threshold = serializers.FloatField(required=False)
    frame_sample_rate = serializers.IntegerField(required=False)
    sensitivity = serializers.IntegerField(required=False)
    auto_generate_pdf = serializers.BooleanField(required=False)
    model = serializers.CharField(required=False, allow_blank=True,
                                  max_length=100)


class AnalyzeRequestSerializer(serializers.Serializer):
    """Body of ``POST /api/analyze``."""

    media_id = serializers.UUIDField()
    settings = AnalysisSettingsSerializer(required=False)


class AnalyzeAcceptedSerializer(serializers.Serializer):
    """202 body of ``POST /api/analyze``."""

    job_id = serializers.UUIDField(read_only=True)
    analysis_id = serializers.UUIDField(read_only=True)
    status = serializers.ChoiceField(choices=STATUS_CHOICES, read_only=True)
    message = serializers.CharField(read_only=True)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


class DashboardTotalsSerializer(serializers.Serializer):
    """
    Headline counters and their change versus the preceding window.

    A ``*_delta_pct`` is ``null`` when the preceding window was zero but the
    current one is not (nothing to compare against); ``0.0`` when both are 0.
    """

    analyses = serializers.IntegerField()
    high_severity = serializers.IntegerField()
    reports = serializers.IntegerField()
    avg_confidence = serializers.FloatField()
    analyses_delta_pct = serializers.FloatField(allow_null=True)
    high_delta_pct = serializers.FloatField(allow_null=True)
    reports_delta_pct = serializers.FloatField(allow_null=True)
    confidence_delta_pct = serializers.FloatField(allow_null=True)


class DashboardSparklinesSerializer(serializers.Serializer):
    """Fourteen daily points per metric, oldest first."""

    analyses = serializers.ListField(child=serializers.IntegerField())
    high = serializers.ListField(child=serializers.IntegerField())
    reports = serializers.ListField(child=serializers.IntegerField())
    confidence = serializers.ListField(child=serializers.FloatField())


class DetectionsOverTimePointSerializer(serializers.Serializer):
    """
    One day of the dense, zero-filled activity series.

    ``detections`` is vehicle detections (sum of ``total_vehicles`` over the
    day's DONE analyses); ``high`` is vehicles with at least one high-severity
    smoke region.  Both are vehicle counts, not analysis counts.
    """

    date = serializers.DateField()
    label = serializers.CharField()
    detections = serializers.IntegerField()
    high = serializers.IntegerField()


class SeveritySliceSerializer(serializers.Serializer):
    """
    One wedge of the severity donut, palette colour included.

    ``key`` is a plain ``CharField`` rather than a ``ChoiceField`` even though
    its values are the severity vocabulary: a third field name carrying the
    same choice set makes drf-spectacular emit ambiguous enum component names,
    and the fix for that (``ENUM_NAME_OVERRIDES``) lives in settings, which
    this app does not own.
    """

    key = serializers.CharField()
    label = serializers.CharField()
    value = serializers.IntegerField()
    pct = serializers.IntegerField()
    color = serializers.CharField()


class ProcessingQueueItemSerializer(serializers.Serializer):
    """One job the user currently has in flight."""

    analysis_id = serializers.UUIDField()
    filename = serializers.CharField()
    status = serializers.ChoiceField(choices=STATUS_CHOICES)
    progress = serializers.IntegerField()
    stage = serializers.CharField(allow_blank=True)


class DashboardStatsSerializer(serializers.Serializer):
    """The whole dashboard payload, assembled by ``services.dashboard_stats``."""

    totals = DashboardTotalsSerializer()
    sparklines = DashboardSparklinesSerializer()
    detections_over_time = DetectionsOverTimePointSerializer(many=True)
    severity_distribution = SeveritySliceSerializer(many=True)
    severity_total = serializers.IntegerField()
    severity_ungraded = serializers.IntegerField()
    recent_analyses = AnalysisRowSerializer(many=True)
    processing_queue = ProcessingQueueItemSerializer(many=True)


# ---------------------------------------------------------------------------
# Documentation-only shapes
# ---------------------------------------------------------------------------


class ErrorEnvelopeSerializer(serializers.Serializer):
    """The project-wide failure envelope, declared so the docs show it."""

    detail = serializers.CharField()
    code = serializers.CharField()
    errors = serializers.DictField(allow_null=True, required=False)


class AnalysisConflictSerializer(ErrorEnvelopeSerializer):
    """409 body that also names the run already in flight."""

    analysis_id = serializers.UUIDField()
    job_id = serializers.UUIDField()
    status = serializers.ChoiceField(choices=STATUS_CHOICES)


VEHICLE_TYPE_VALUES = tuple(value for value, _label in VEHICLE_TYPE_CHOICES)
SEVERITY_VALUES = tuple(value for value, _label in SEVERITY_CHOICES)
STATUS_VALUES = tuple(value for value, _label in STATUS_CHOICES)
