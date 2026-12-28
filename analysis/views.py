"""
The analysis HTTP surface: start a run, poll it, cancel it, read it, list it,
chart it.

Design notes that are not obvious from the route table
------------------------------------------------------

**A job is an analysis.**  There is no Job table and no separate job id — the
``job_id`` the front end polls *is* the ``analysis_id``.  One row, one
identifier, and "how far along is my upload?" is an indexed primary-key read
rather than a join.

**``POST /api/analyze`` returns immediately.**  It writes a row, hands the id
to the worker and answers 202.  It never waits for inference: a 90-second
video would otherwise hold a WSGI thread open past every sensible proxy
timeout.  The only exception is the deliberately synchronous test/``--check``
mode (``ASG['WORKER_ENABLED'] = False``), where the run completes inline and
the 202 therefore reports the real, already-terminal status.

**Ownership is enforced in the queryset, not in a permission class.**  A
foreign id must be indistinguishable from a missing one, so the base queryset
is filtered by owner and a mismatch falls out as a 404.  Returning 403 would
confirm that somebody else's analysis exists.  Administrators may read and
delete any single object (support work) but their *lists* and their dashboard
stay scoped to their own rows, so "my numbers" never silently changes meaning
when an account is promoted.  The one exception is the history screen's number
plate search: an administrator who sends ``plate`` searches every user's
analyses (without it, history stays their own).

**Every response body is contract-shaped**, including failures: the standard
``{detail, code, errors}`` envelope from :mod:`common.exceptions`.  The
analysis-scoped 409s add an ``analysis_id`` (and the row's ``status``)
alongside the envelope so the UI can navigate straight to the run in question
instead of showing a dead end.
"""
import logging

from django.db import transaction
from django.db.models import Count, Exists, Q, OuterRef, Prefetch
from django.utils import timezone
from django.shortcuts import get_object_or_404
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import OpenApiParameter, OpenApiResponse, extend_schema
from rest_framework import status as http_status
from rest_framework.generics import ListAPIView
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from django_filters.rest_framework import DjangoFilterBackend

from common.permissions import is_app_admin as _is_admin
from common.exceptions import error_response
from common.pagination import StandardPagination
# The one builder of the contract's ``ReportObj`` (review finding F18). Safe
# at module scope: reports.serializers imports no PDF machinery, so a
# deployment without reportlab still loads this URLconf and still degrades
# through the 503 path in ``AnalysisReportView.post``.
from reports.serializers import ReportListSerializer
from system_config.models import SystemSetting
from uploads.models import UploadedMedia

from . import services
from .filters import ALLOWED_ORDERING, AnalysisFilterSet
from .models import (
    STATUS_DONE,
    STATUS_QUEUED,
    AnalysisResult,
    PLATE_SOURCE_AUTO,
    PLATE_SOURCE_OFFICER,
    IdentifiedVehicle,
    SmokeRegion,
    public_severity,
)
from .serializers import (
    AnalysisConflictSerializer,
    AnalysisDetailSerializer,
    AnalysisRowSerializer,
    AnalyzeAcceptedSerializer,
    AnalyzeRequestSerializer,
    DashboardStatsSerializer,
    ErrorEnvelopeSerializer,
    HistoryRowSerializer,
    IdentifiedVehicleSerializer,
    PlateCorrectionSerializer,
    StatusSerializer,
)

logger = logging.getLogger('asg.analysis')

ANALYSIS_NOT_FOUND = 'No analysis with that id.'
MEDIA_NOT_FOUND = 'No media with that id.'


# ---------------------------------------------------------------------------
# Shared query helpers
# ---------------------------------------------------------------------------

def owned_analyses(user, allow_admin=False):
    """
    Base queryset for one requester.

    ``allow_admin`` widens it to every row for administrators; it is passed
    only by the single-object endpoints and by the history view when an
    administrator searches by ``plate`` -- never by a plain list or the
    dashboard.
    """
    queryset = AnalysisResult.objects.all()
    if allow_admin and _is_admin(user):
        return queryset
    return queryset.filter(user=user)


def row_queryset(user, allow_admin=False):
    """List/row queryset with the two joins ``AnalysisRowSerializer`` needs."""
    return owned_analyses(user, allow_admin).select_related('media', 'report')


def detail_queryset(user, allow_admin=False):
    """
    Detail queryset: two joins plus the whole detection tree in two queries.

    ``Prefetch`` with an explicit ordering keeps the vehicle list stable
    between requests — the model's default ordering is
    ``(frame_number, -confidence)``, and pinning it here documents that the
    API depends on it.
    """
    return (
        owned_analyses(user, allow_admin)
        .select_related('media', 'user', 'report')
        .prefetch_related(
            Prefetch(
                'vehicles__smoke_regions',
                queryset=SmokeRegion.objects.order_by('-intensity'),
            ),
            'vehicles',
            Prefetch('identified_vehicles', queryset=identified_queryset()),
        )
    )


def identified_queryset():
    """Identified vehicles with the counts/flags the serializer reads."""
    return IdentifiedVehicle.objects.select_related(
        'plate_corrected_by',
    ).annotate(
        detection_count=Count('detections', distinct=True),
        has_smoke_flag=Exists(
            SmokeRegion.objects.filter(
                vehicle__identified_vehicle=OuterRef('pk'))),
    ).order_by('track_index')


def conflict_response(detail, analysis, code='analysis_in_progress'):
    """
    409 envelope that also names the run it is about.

    A superset of the standard error envelope: the extra keys let the UI
    offer "view the run that is already going" (or, for a refused cancel,
    show the state the run actually ended in) instead of a dead end.
    """
    return Response(
        {
            'detail': detail,
            'code': code,
            'errors': None,
            'analysis_id': str(analysis.analysis_id),
            'job_id': str(analysis.analysis_id),
            'status': analysis.status,
        },
        status=http_status.HTTP_409_CONFLICT,
    )


def report_payload(report, request=None):
    """
    Serialise a ``GeneratedReport`` into the contract's ``ReportObj``.

    Delegates to ``reports.serializers.ReportListSerializer`` — the *same*
    class ``GET /api/reports`` uses — rather than hand-building the dict.
    This module used to carry its own six-key copy so it would keep importing
    whether or not the reports app had landed; it has landed, and the two
    shapes had already drifted (the copy omitted the nested ``analysis``
    summary that every other ``ReportObj`` in the API carries — review
    finding F18).  One builder, one shape.

    The hard import at the top of this module is deliberate and does not
    resurrect the coupling the copy was avoiding: ``reports.serializers``
    pulls in nothing heavier than ``rest_framework`` and ``common.storage``
    (in particular, *not* ``reports.pdf`` and therefore not ``reportlab``),
    so the "reports cannot render here" degradation path — a lazy import of
    ``reports.services`` raising :class:`services.ReportsUnavailable`, which
    this view turns into a 503 — is completely unaffected.
    """
    return ReportListSerializer(report, context={'request': request}).data


# ---------------------------------------------------------------------------
# POST /api/analyze
# ---------------------------------------------------------------------------

class AnalyzeView(APIView):
    """Accept an upload for analysis and hand it to the worker pool."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Start an analysis',
        description=(
            'Queues the vehicle-detection and smoke-segmentation pipeline for '
            'an uploaded file and returns immediately with a job id — which is '
            'the analysis id. Poll `GET /api/status/{job_id}` for progress.\n\n'
            'Optional per-run `settings` are **clamped**, not rejected: values '
            'outside the safe range are corrected to the nearest allowed one '
            'and the effective configuration is frozen onto the row as '
            '`settings_snapshot`.'
        ),
        request=AnalyzeRequestSerializer,
        responses={
            202: AnalyzeAcceptedSerializer,
            400: OpenApiResponse(ErrorEnvelopeSerializer,
                                 'Malformed body.'),
            404: OpenApiResponse(ErrorEnvelopeSerializer,
                                 'No such media, or it belongs to someone '
                                 'else.'),
            409: OpenApiResponse(AnalysisConflictSerializer,
                                 'That upload already has a run in flight.'),
        },
        tags=['Analysis'],
    )
    def post(self, request):
        """Validate, admit, enqueue — then answer 202 without blocking."""
        payload = AnalyzeRequestSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        data = payload.validated_data

        # Lock-tolerant: this read runs while worker threads are writing
        # results. See services.retry_on_lock.
        media = services.retry_on_lock(
            lambda: UploadedMedia.objects.filter(
                media_id=data['media_id'], user=request.user,
            ).first(),
            'loading the requested media',
        )
        if media is None:
            # Deliberately the same answer for "does not exist" and "not
            # yours" — otherwise this endpoint enumerates other people's ids.
            return error_response(MEDIA_NOT_FOUND, 'media_not_found',
                                  http_status.HTTP_404_NOT_FOUND)

        # Cheap pre-flight so the ordinary "already running" case never pays
        # for a write transaction. It is *not* the guarantee — two clicks
        # 50 ms apart both pass it. services.start_analysis re-asks the same
        # question inside the transaction that does the insert and raises
        # AnalysisInFlight if it lost (review finding F20b).
        in_flight = services.active_analysis_for(media)
        if in_flight is not None:
            return conflict_response(
                'This file is already being analysed.', in_flight,
            )

        try:
            analysis = services.start_analysis(
                user=request.user,
                media=media,
                overrides=data.get('settings') or {},
                setting=SystemSetting.get_solo(),
            )
        except services.AnalysisInFlight as refused:
            logger.info(
                'Concurrent analyze for media %s lost the admission race to '
                'analysis %s; answering 409.',
                media.media_id, refused.analysis.analysis_id,
            )
            return conflict_response(
                'This file is already being analysed.', refused.analysis,
            )

        body = {
            'job_id': str(analysis.analysis_id),
            'analysis_id': str(analysis.analysis_id),
            # The contract freezes this at "queued" and it is honoured: the
            # row's real status is only reported when it is already terminal,
            # which the synchronous test/--check mode (ASG['WORKER_ENABLED']
            # = False) reaches before this line runs. With the threaded
            # worker the row is non-terminal here — but *which* non-terminal
            # value it holds is a race against the worker's claim, which
            # refresh_from_db() would happily report as "running" (review
            # finding F17). Callers poll GET /api/status/{job_id} for the
            # live value; this field just says "accepted, not finished".
            'status': (
                analysis.status if analysis.is_terminal else STATUS_QUEUED
            ),
            'message': (
                'Analysis queued. Poll /api/status/'
                f'{analysis.analysis_id} for progress.'
            ),
        }
        return Response(body, status=http_status.HTTP_202_ACCEPTED)


# ---------------------------------------------------------------------------
# GET /api/status/{job_id}
# ---------------------------------------------------------------------------

#: Exactly the columns ``StatusSerializer`` needs, and nothing else.
STATUS_COLUMNS = (
    'analysis_id', 'status', 'progress', 'stage', 'start_time', 'end_time',
    'error_message', 'total_vehicles', 'total_smoke', 'overall_severity',
    'cancel_requested_at', 'report__report_id',
)


def status_row(user, analysis_id):
    """The ``STATUS_COLUMNS`` of one visible analysis, or ``None``."""
    return (
        owned_analyses(user, allow_admin=True)
        .filter(pk=analysis_id)
        .values(*STATUS_COLUMNS)
        .first()
    )


def status_payload(row):
    """
    ``StatusObj`` from a :func:`status_row` dict.

    Shared by ``GET /api/status/{job_id}`` and ``POST
    /api/analysis/{id}/cancel`` so the cancel response is, by construction,
    exactly what the next poll would have returned.
    """
    return StatusSerializer({
        'job_id': row['analysis_id'],
        'analysis_id': row['analysis_id'],
        'status': row['status'],
        'progress': row['progress'],
        'stage': row['stage'] or '',
        'started_at': row['start_time'],
        'ended_at': row['end_time'],
        'error_message': row['error_message'] or '',
        'report_id': row['report__report_id'],
        'total_vehicles': row['total_vehicles'],
        'total_smoke': row['total_smoke'],
        'overall_severity': public_severity(
            row['status'], row['overall_severity']),
        'cancel_requested': row['cancel_requested_at'] is not None,
    }).data


class StatusView(APIView):
    """Poll one job. Designed to be called once a second, so kept tiny."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Poll analysis progress',
        description=(
            'Cheap status read for a running job. `job_id` is the '
            '`analysis_id`. Returns `report_id` as soon as a PDF exists. '
            '`cancel_requested` is true once `POST /api/analysis/{id}/cancel` '
            'has been accepted; on a still-`running` row it means the run is '
            'stopping (`stage` is `cancelling`).'
        ),
        responses={
            200: StatusSerializer,
            404: OpenApiResponse(ErrorEnvelopeSerializer, 'No such job.'),
        },
        tags=['Analysis'],
    )
    def get(self, request, job_id):
        """One ``SELECT`` of twelve columns, joined to the report id."""
        row = status_row(request.user, job_id)
        if row is None:
            return error_response(ANALYSIS_NOT_FOUND, 'analysis_not_found',
                                  http_status.HTTP_404_NOT_FOUND)
        return Response(status_payload(row))


# ---------------------------------------------------------------------------
# POST /api/analysis/{analysis_id}/cancel
# ---------------------------------------------------------------------------

class AnalysisCancelView(APIView):
    """Stop a run that is still waiting or in flight."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Cancel an analysis',
        description=(
            'Stops a `pending`, `queued` or `running` analysis and answers '
            'with the same `StatusObj` as `GET /api/status/{job_id}`.\n\n'
            '* **Not started yet** (`pending`/`queued`): cancelled at once — '
            'the response already says `status: "cancelled"` and the job will '
            'never run.\n'
            '* **Running**: cancellation is cooperative. The response says '
            '`status: "running"`, `stage: "cancelling"`, '
            '`cancel_requested: true`; the worker stops at its next progress '
            'tick (normally well under a second, never more than a few), '
            'discards the partial artefacts and finishes the row as '
            '`cancelled`. Keep polling `GET /api/status/{job_id}`.\n\n'
            'Idempotent: cancelling a run that is already `cancelled` or '
            'already stopping answers 200 again. A run that has already '
            'ended `done` or `failed` cannot be cancelled (409 '
            '`analysis_already_finished`). A cancelled run gets no report '
            '(`report_status: "skipped"`); start it again with '
            '`POST /api/analyze` for the same `media_id`.'
        ),
        request=None,
        responses={
            200: StatusSerializer,
            404: OpenApiResponse(ErrorEnvelopeSerializer, 'No such analysis.'),
            409: OpenApiResponse(AnalysisConflictSerializer,
                                 'The run has already finished (done or '
                                 'failed); `status` says which.'),
        },
        tags=['Analysis'],
    )
    def post(self, request, analysis_id):
        """Cancel or request cancellation, then report the row as it now is."""
        visible = owned_analyses(request.user, allow_admin=True).filter(
            pk=analysis_id,
        )
        analysis = services.retry_on_lock(
            lambda: visible.only('analysis_id', 'status').first(),
            f'loading analysis {analysis_id} to cancel it',
        )
        if analysis is None:
            return error_response(ANALYSIS_NOT_FOUND, 'analysis_not_found',
                                  http_status.HTTP_404_NOT_FOUND)

        try:
            outcome = services.cancel_analysis(analysis.analysis_id)
        except services.AnalysisAlreadyFinished as refused:
            analysis.status = refused.status
            return conflict_response(
                f'This analysis has already finished ({refused.status}) and '
                f'can no longer be cancelled.',
                analysis, code='analysis_already_finished',
            )
        except AnalysisResult.DoesNotExist:
            # Deleted between the ownership check and the cancel.
            return error_response(ANALYSIS_NOT_FOUND, 'analysis_not_found',
                                  http_status.HTTP_404_NOT_FOUND)

        logger.info('User %s cancelled analysis %s (%s).', request.user.pk,
                    analysis.analysis_id, outcome)
        row = status_row(request.user, analysis.analysis_id)
        if row is None:                               # pragma: no cover
            return error_response(ANALYSIS_NOT_FOUND, 'analysis_not_found',
                                  http_status.HTTP_404_NOT_FOUND)
        return Response(status_payload(row))


# ---------------------------------------------------------------------------
# GET /api/analysis  and  GET /api/history
# ---------------------------------------------------------------------------

class AnalysisListView(ListAPIView):
    """
    The user's analyses, newest first.

    ``GET /api/analysis`` and ``GET /api/history`` are the same query with the
    same filter set; the contract names them separately because they back two
    different screens, and keeping both routes means either can grow its own
    behaviour later without a breaking change.
    """

    serializer_class = AnalysisRowSerializer
    permission_classes = [IsAuthenticated]
    pagination_class = StandardPagination
    # Never used at runtime — ``get_queryset`` always wins. It exists so
    # drf-spectacular can introspect the model without instantiating a
    # request, which it does with an AnonymousUser that our owner filter
    # cannot accept.
    queryset = AnalysisResult.objects.none()
    # Only DjangoFilterBackend: the project-wide defaults also install DRF's
    # SearchFilter and OrderingFilter, which would give two competing
    # (differently spelled) ways to sort and an unwhitelisted `?search=`.
    filter_backends = [DjangoFilterBackend]
    filterset_class = AnalysisFilterSet

    def get_queryset(self):
        """Own rows only -- never widened for administrators (see HistoryView for the plate-search exception)."""
        return row_queryset(self.request.user).order_by('-created_at')

    @extend_schema(
        summary='List analyses',
        description='Paginated analysis rows for the authenticated user.',
        parameters=[
            OpenApiParameter('status', OpenApiTypes.STR,
                             description='pending | queued | running | done | '
                                         'failed | cancelled'),
            OpenApiParameter('page', OpenApiTypes.INT),
            OpenApiParameter('page_size', OpenApiTypes.INT,
                             description='1-100, default 10.'),
        ],
        responses={200: AnalysisRowSerializer(many=True)},
        tags=['Analysis'],
    )
    def get(self, request, *args, **kwargs):
        """Paginated list of the caller's analyses."""
        return super().get(request, *args, **kwargs)


class HistoryView(AnalysisListView):
    """The history screen (UC-08): the same rows with the full filter set."""

    @extend_schema(
        summary='Search analysis history',
        description=(
            'Paginated analysis rows with the full UC-08 filter set. All '
            'parameters are optional and combine with AND.'
        ),
        parameters=[
            OpenApiParameter('severity', OpenApiTypes.STR,
                             description='low | moderate | high | none'),
            OpenApiParameter('vehicle_type', OpenApiTypes.STR,
                             description='car | motorcycle | bus | truck | vehicle | '
                                         'unidentified — keeps runs containing at '
                                         'least one.'),
            OpenApiParameter('status', OpenApiTypes.STR,
                             description='pending | queued | running | done | '
                                         'failed | cancelled'),
            OpenApiParameter('date_from', OpenApiTypes.DATE,
                             description='Inclusive, YYYY-MM-DD. UTC day unless '
                                         'tz_offset is sent.'),
            OpenApiParameter('date_to', OpenApiTypes.DATE,
                             description='Inclusive, YYYY-MM-DD. UTC day unless '
                                         'tz_offset is sent.'),
            OpenApiParameter('tz_offset', OpenApiTypes.INT,
                             description='Optional client offset in minutes '
                                         'east of UTC (UTC+5 = 300; JS '
                                         '-new Date().getTimezoneOffset()), '
                                         '-840..840. With it, date_from/'
                                         'date_to are local calendar days. '
                                         'Out of range or non-integer is a '
                                         '400.'),
            OpenApiParameter('search', OpenApiTypes.STR,
                             description='Substring of the source filename.'),
            OpenApiParameter('plate', OpenApiTypes.STR,
                             description='Number plate in any spelling '
                                         '(LEA-1234, lea1234, LE); substring '
                                         'match. Administrators searching by '
                                         'plate see every user\'s analyses.'),
            OpenApiParameter('ordering', OpenApiTypes.STR,
                             enum=list(ALLOWED_ORDERING)),
            OpenApiParameter('page', OpenApiTypes.INT),
            OpenApiParameter('page_size', OpenApiTypes.INT),
        ],
        responses={200: HistoryRowSerializer(many=True)},
        tags=['Analysis'],
    )
    def get(self, request, *args, **kwargs):
        """Filtered, ordered, paginated history."""
        return super().get(request, *args, **kwargs)

    def get_serializer_class(self):
        return HistoryRowSerializer

    def get_queryset(self):
        """
        Own rows; an administrator searching by plate sees every user's.

        The widening is tied to the presence of the ``plate`` parameter, so
        the default history stays "my analyses" for everyone.
        """
        user = self.request.user
        # Plate search is the one place an administrator's list spans users.
        searching = bool(
            (self.request.query_params.get('plate') or '').strip())
        queryset = (
            row_queryset(user, allow_admin=searching)
            .select_related('user')
            .prefetch_related(
                Prefetch('identified_vehicles',
                         queryset=IdentifiedVehicle.objects.filter(
                             Q(plate_source=PLATE_SOURCE_OFFICER)
                             | ~Q(plate_text='')).only(
                             'id', 'analysis_id', 'track_index',
                             'plate_text', 'plate_status',
                             'plate_source').order_by('track_index')))
        )
        return queryset.order_by('-created_at')


# ---------------------------------------------------------------------------
# GET / DELETE /api/analysis/{analysis_id}
# ---------------------------------------------------------------------------

class AnalysisDetailView(APIView):
    """Read or discard one complete analysis."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Get an analysis',
        description=(
            'The full result: summary, frozen configuration, annotated frame '
            'URLs and every detected vehicle with its smoke region.'
        ),
        responses={
            200: AnalysisDetailSerializer,
            404: OpenApiResponse(ErrorEnvelopeSerializer, 'No such analysis.'),
        },
        tags=['Analysis'],
    )
    def get(self, request, analysis_id):
        """Detail view, four queries regardless of how many vehicles there are."""
        analysis = get_object_or_404(
            detail_queryset(request.user, allow_admin=True), pk=analysis_id,
        )
        serializer = AnalysisDetailSerializer(
            analysis, context={'request': request},
        )
        return Response(serializer.data)

    @extend_schema(
        summary='Delete an analysis',
        description=(
            'Removes the row and its entire artefact directory (preview, '
            'annotated frames, crops, masks). Refused while the run is still '
            'in flight — cancel is not the same thing as delete, and deleting '
            'the row out from under a worker thread would strand its files.'
        ),
        responses={
            204: OpenApiResponse(description='Deleted.'),
            404: OpenApiResponse(ErrorEnvelopeSerializer, 'No such analysis.'),
            409: OpenApiResponse(AnalysisConflictSerializer,
                                 'The run is still in flight.'),
        },
        tags=['Analysis'],
    )
    def delete(self, request, analysis_id):
        """Delete a finished analysis and everything it wrote to disk."""
        analysis = get_object_or_404(
            owned_analyses(request.user, allow_admin=True), pk=analysis_id,
        )
        if not analysis.is_terminal:
            return conflict_response(
                'This analysis is still running; wait for it to finish before '
                'deleting it.',
                analysis,
            )
        services.delete_analysis(analysis)
        return Response(status=http_status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# POST /api/analysis/{analysis_id}/report
# ---------------------------------------------------------------------------

class AnalysisReportView(APIView):
    """Generate (or regenerate) the PDF for a finished analysis."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Generate a report',
        description=(
            'Renders the PDF emission report for a completed analysis, '
            'replacing any previous one: the PDF is always re-rendered and '
            'the existing row is overwritten in place, so `generated_at` '
            'moves forward on every call. Delegates to the reports app, and '
            'answers with the same `ReportObj` shape as `GET /api/reports`.'
        ),
        request=None,
        responses={
            201: OpenApiResponse(ReportListSerializer,
                                 'The generated report.'),
            404: OpenApiResponse(ErrorEnvelopeSerializer, 'No such analysis.'),
            409: OpenApiResponse(ErrorEnvelopeSerializer,
                                 'The analysis has not finished.'),
            503: OpenApiResponse(ErrorEnvelopeSerializer,
                                 'The reports service is unavailable.'),
        },
        tags=['Analysis'],
    )
    def post(self, request, analysis_id):
        """Delegate to ``reports.services`` behind a lazy import."""
        analysis = get_object_or_404(
            owned_analyses(request.user, allow_admin=True)
            .select_related('media', 'user'),
            pk=analysis_id,
        )
        if analysis.status != STATUS_DONE:
            return error_response(
                'A report can only be generated for a completed analysis.',
                'report_not_ready', http_status.HTTP_409_CONFLICT,
            )

        try:
            report = services.generate_report(analysis)
        except services.ReportsUnavailable:
            logger.warning('Report generation requested but reports app is '
                           'not importable')
            return error_response(
                'Report generation is not available on this server yet.',
                'reports_unavailable',
                http_status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        if report is None:                            # pragma: no cover
            return error_response(
                'The report could not be generated.', 'report_failed',
                http_status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(report_payload(report, request=request),
                        status=http_status.HTTP_201_CREATED)


# ---------------------------------------------------------------------------
# PATCH /api/analysis/{analysis_id}/identified-vehicles/{id}/plate
# ---------------------------------------------------------------------------

class IdentifiedVehiclePlateView(APIView):
    """An officer's correction of the number plate read for one vehicle."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Correct a vehicle\'s number plate',
        description=(
            'Sets the plate text by hand (`source` becomes `officer`). The '
            'input is normalised; an empty or blank string reverts to the '
            'automatic reading and year. An officer plate without a year '
            'means no year. If a report already exists it is marked '
            'stale (`report_stale`) until regenerated.'
        ),
        request=PlateCorrectionSerializer,
        responses={
            200: IdentifiedVehicleSerializer,
            400: OpenApiResponse(ErrorEnvelopeSerializer, 'Unusable plate.'),
            404: OpenApiResponse(ErrorEnvelopeSerializer,
                                 'No such analysis or vehicle.'),
        },
        tags=['Analysis'],
    )
    def patch(self, request, analysis_id, vehicle_id):
        analysis = get_object_or_404(
            owned_analyses(request.user, allow_admin=True), pk=analysis_id)
        vehicle = get_object_or_404(
            IdentifiedVehicle.objects.filter(analysis=analysis),
            pk=vehicle_id)
        body = PlateCorrectionSerializer(data=request.data)
        body.is_valid(raise_exception=True)
        data = body.validated_data

        before = (vehicle.plate_text, vehicle.plate_year,
                  vehicle.plate_source)
        with transaction.atomic():
            now = timezone.now()
            if data['revert']:
                vehicle.plate_text = vehicle.plate_text_auto
                vehicle.plate_year = vehicle.plate_year_auto
                vehicle.plate_source = PLATE_SOURCE_AUTO
                vehicle.plate_corrected_by = None
                vehicle.plate_corrected_at = None
            else:
                vehicle.plate_text = data['text']
                # A plate typed without a year means "no year".
                vehicle.plate_year = data['year']
                vehicle.plate_source = PLATE_SOURCE_OFFICER
                vehicle.plate_corrected_by = request.user
                vehicle.plate_corrected_at = now
            vehicle.save(update_fields=[
                'plate_text', 'plate_year', 'plate_source',
                'plate_corrected_by', 'plate_corrected_at'])

            # Stamped on every effective change, whether or not a report
            # exists yet; the API only reports it stale once one does.
            if ((vehicle.plate_text, vehicle.plate_year,
                 vehicle.plate_source) != before):
                analysis.report_stale_at = now
                analysis.save(update_fields=['report_stale_at'])

        # Never log the plate itself (privacy); ids only.
        logger.info('User %s corrected a plate on identified vehicle %s.',
                    request.user.pk, vehicle.pk)
        fresh = identified_queryset().get(pk=vehicle.pk)
        return Response(IdentifiedVehicleSerializer(
            fresh, context={'request': request}).data)


# ---------------------------------------------------------------------------
# GET /api/dashboard/stats
# ---------------------------------------------------------------------------

class DashboardStatsView(APIView):
    """Everything the dashboard renders, in one round trip."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Dashboard statistics',
        description=(
            'Totals with period-over-period deltas, 14-point sparklines, a '
            'dense zero-filled activity series, the severity distribution, '
            'the five most recent runs and everything currently in the '
            'queue — all scoped to the authenticated user.\n\n'
            'A brand-new account gets zeros and empty arrays, never seeded '
            'demo data.'
        ),
        parameters=[
            OpenApiParameter(
                'days', OpenApiTypes.INT,
                description=(
                    f'Window length in days '
                    f'({services.DASHBOARD_DAYS_MIN}-'
                    f'{services.DASHBOARD_DAYS_MAX}, default '
                    f'{services.DASHBOARD_DAYS_DEFAULT}). Out-of-range values '
                    f'are clamped.'
                ),
            ),
        ],
        responses={200: DashboardStatsSerializer},
        tags=['Dashboard'],
    )
    def get(self, request):
        """Aggregate the caller's rows over the requested window."""
        stats = services.dashboard_stats(
            request.user, days=request.query_params.get('days'),
        )
        serializer = DashboardStatsSerializer(
            stats, context={'request': request},
        )
        return Response(serializer.data)


__all__ = [
    'AnalysisCancelView',
    'AnalysisDetailView',
    'AnalysisListView',
    'AnalysisReportView',
    'AnalyzeView',
    'DashboardStatsView',
    'HistoryView',
    'IdentifiedVehiclePlateView',
    'StatusView',
    'owned_analyses',
    'report_payload',
]
