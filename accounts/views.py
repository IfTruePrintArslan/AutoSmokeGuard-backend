"""
Views for the accounts API: register, login, token refresh, logout, the
caller's own profile, and the "forgot password" flow.

Every view is a plain ``APIView`` (not a viewset) because the contract's
paths are flat and verb-specific rather than a resourceful collection.
Views stay thin — validation lives in ``accounts.serializers``, the token
and password-reset mechanics live in ``accounts.services`` — except for the
handful of branches that need one of the contract's specific machine codes
(``email_exists``, ``invalid_credentials``, ``account_disabled``,
``invalid_reset_token``, ``token_not_valid``).  Those are built by hand with
``common.exceptions.error_response`` because the project-wide exception
handler collapses any ``rest_framework.exceptions.ValidationError`` to the
generic ``code="validation_error"``, which would otherwise swallow the
specific code the frontend keys its behaviour off.
"""
import logging

from django.conf import settings
from django.contrib.auth.models import update_last_login
from django.db import IntegrityError, transaction
from drf_spectacular.utils import OpenApiResponse, extend_schema
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.settings import api_settings
from rest_framework.throttling import AnonRateThrottle
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.serializers import TokenRefreshSerializer
from rest_framework_simplejwt.settings import api_settings as jwt_settings
from rest_framework_simplejwt.tokens import RefreshToken

from common.exceptions import error_response

from .models import ROLE_USER, PasswordResetToken, User
from .serializers import (
    LoginSerializer,
    LogoutSerializer,
    PasswordResetConfirmSerializer,
    PasswordResetRequestSerializer,
    PasswordResetValidateResponseSerializer,
    PasswordResetValidateSerializer,
    RefreshSerializer,
    RegisterSerializer,
    UserSerializer,
)
from .services import (
    consume_reset_token,
    create_reset_token,
    dispatch_password_reset_email,
    get_client_ip,
    issue_tokens,
    peek_reset_token_user,
    revoke_all_refresh_tokens,
)

logger = logging.getLogger('asg.accounts')

#: Always the same regardless of whether the account exists — no enumeration.
_RESET_REQUESTED_DETAIL = (
    'If an account exists for that email, a password reset link has been sent.'
)


# ---------------------------------------------------------------------------
# Throttles
#
# Per-client-address limits on the unauthenticated auth endpoints.  Each
# rate lives in ``REST_FRAMEWORK['DEFAULT_THROTTLE_RATES'][scope]`` (env
# ``ASG_THROTTLE_<SCOPE>``, see config/settings.py) rather than in a
# hard-coded ``rate`` attribute, so operators can tune it and an E2E bench
# can relax it without patching code.
#
# "Per client address" means DRF's ``BaseThrottle.get_ident``, which honours
# ``REST_FRAMEWORK['NUM_PROXIES']`` (env ``ASG_TRUSTED_PROXIES``): only the
# X-Forwarded-For hop appended by a trusted proxy is believed, never one the
# client wrote itself.  ``accounts.services.get_client_ip`` delegates to the
# same method, so the audit log names exactly the address being throttled.
# ---------------------------------------------------------------------------

class _ConfiguredAnonRateThrottle(AnonRateThrottle):
    """
    ``AnonRateThrottle`` whose rate is looked up in settings per request.

    ``SimpleRateThrottle.THROTTLE_RATES`` is bound once, when DRF's
    throttling module is imported, so it never sees a later settings change
    (``override_settings``, pytest-django's ``settings`` fixture).  Throttle
    instances are created per request, so reading DRF's live ``api_settings``
    here costs nothing and keeps the configured rate authoritative.
    """

    def get_rate(self):
        self.THROTTLE_RATES = api_settings.DEFAULT_THROTTLE_RATES
        return super().get_rate()


class RegisterRateThrottle(_ConfiguredAnonRateThrottle):
    """
    Registrations per client address (default 20/hour) — blunts scripted
    account creation.
    """

    scope = 'register'


class LoginRateThrottle(_ConfiguredAnonRateThrottle):
    """
    Login attempts per client address (default 10/min) — blunts credential
    stuffing and password brute force.
    """

    scope = 'login'


class PasswordResetRateThrottle(_ConfiguredAnonRateThrottle):
    """
    Reset requests per client address (default 5/hour).

    The endpoint itself never reveals whether an address has an account, so
    this rate limit is the main defence against it being hammered as an
    enumeration or mail-bombing oracle.
    """

    scope = 'password_reset'


class ResetTokenValidateRateThrottle(_ConfiguredAnonRateThrottle):
    """
    Reset-token pre-checks per client address.

    Deliberately uses the ``anon`` scope (default 60/min), the same budget
    ``PasswordResetConfirmView`` already falls under (it has no throttle of
    its own, so DRF's default anon throttle applies). It must NOT use the
    ``password_reset`` scope: a page load that checks the link should not
    spend the 5/hour reset-e-mail budget.
    """

    scope = 'anon'


# ---------------------------------------------------------------------------
# Register / login
# ---------------------------------------------------------------------------

class RegisterView(APIView):
    """Create an account and log the caller straight in."""

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [RegisterRateThrottle]

    @extend_schema(
        summary='Register a new account',
        request=RegisterSerializer,
        responses={201: OpenApiResponse(description='Account created.')},
        tags=['Auth'],
    )
    def post(self, request):
        """
        Create the account, or answer ``400 email_exists``.

        The ``.exists()` probe below is a *fast path*, not the guarantee: two
        submissions of the same form 50 ms apart both pass it, and the loser
        used to hit the UNIQUE index with an uncaught ``IntegrityError`` and
        return 500 instead of the contract's 400 (review finding F20a).

        The insert is therefore wrapped in its own ``atomic()`` block and the
        constraint violation is caught.  The ``atomic()`` is not decoration:
        an ``IntegrityError`` poisons the surrounding transaction, so without
        a savepoint to roll back to, every subsequent query on this
        connection — including the ones DRF makes while rendering the 400 —
        raises ``TransactionManagementError``.  The savepoint makes the
        failed INSERT disappear and leaves the connection usable.
        """
        serializer = RegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        email = serializer.validated_data['email']

        def email_taken():
            return error_response(
                'An account with this email already exists.',
                'email_exists',
                status.HTTP_400_BAD_REQUEST,
                errors={'email': ['An account with this email already exists.']},
            )

        if User.objects.filter(email__iexact=email).exists():
            return email_taken()

        try:
            with transaction.atomic():
                user = User.objects.create_user(
                    email=email,
                    password=serializer.validated_data['password'],
                    full_name=serializer.validated_data.get('full_name', ''),
                    role=ROLE_USER,
                )
        except IntegrityError:
            logger.info(
                'Concurrent signup for %s lost the race for the unique '
                'index; answering 400 email_exists.', email,
            )
            return email_taken()

        tokens = issue_tokens(user)
        logger.info('Registered new account %s', user.email)
        return Response(
            {'user': UserSerializer(user).data, **tokens},
            status=status.HTTP_201_CREATED,
        )


class LoginView(APIView):
    """Authenticate by e-mail/password and issue a fresh token pair."""

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [LoginRateThrottle]

    @extend_schema(
        summary='Log in',
        request=LoginSerializer,
        responses={200: OpenApiResponse(description='Authenticated.')},
        tags=['Auth'],
    )
    def post(self, request):
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        email = serializer.validated_data['email'].strip().lower()
        password = serializer.validated_data['password']
        ip = get_client_ip(request)

        # Looked up (and the password checked) by hand rather than through
        # django.contrib.auth.authenticate(): the stock ModelBackend refuses
        # an inactive user before password checking ever happens, which
        # would make "wrong password" and "disabled account" indistinguishable
        # from here — and the contract wants them reported differently.
        user = User.objects.filter(email__iexact=email).first()

        # Constant-ish work regardless of whether the account exists
        # (security review finding ASG-06).
        #
        # The two failure bodies below are already byte-identical, but the
        # *timing* was not: a missing account short-circuited before any
        # hashing, while a real one paid for a full PBKDF2 verification.
        # Measured on this machine that was ~0.5 ms vs ~97 ms — a ~200x gap
        # that turns this endpoint into a reliable "does this address have an
        # account?" oracle despite the identical responses.
        #
        # Hashing the supplied password against a throw-away user object on
        # the miss path spends the same PBKDF2 budget and closes the gap.
        # This is exactly what django.contrib.auth's own ModelBackend does
        # for the same reason; we cannot call it (see above), so the
        # mitigation is reproduced here.
        if user is None:
            User().set_password(password)
            authenticated = False
        else:
            authenticated = user.check_password(password)

        if not authenticated:
            logger.warning('Failed login attempt for %s from %s', email, ip)
            return error_response(
                'Invalid credentials.', 'invalid_credentials',
                status.HTTP_401_UNAUTHORIZED,
            )

        if not user.is_active:
            logger.warning('Login blocked for disabled account %s from %s',
                           email, ip)
            return error_response(
                'This account has been disabled.', 'account_disabled',
                status.HTTP_401_UNAUTHORIZED,
            )

        # No django.contrib.auth.login() call anywhere in this flow — this
        # API is stateless JWT only, so a successful login must never leave
        # a session behind.
        update_last_login(None, user)
        tokens = issue_tokens(user)
        logger.info('Successful login for %s from %s', email, ip)
        return Response(
            {'user': UserSerializer(user).data, **tokens},
            status=status.HTTP_200_OK,
        )


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

class RefreshTokenView(APIView):
    """
    Exchange a refresh token for a new access token.

    Delegates the actual rotation/blacklist mechanics to SimpleJWT's own
    ``TokenRefreshSerializer`` — it already knows how to honour
    ``ROTATE_REFRESH_TOKENS`` / ``BLACKLIST_AFTER_ROTATION`` — and only
    reshapes the result: adds ``access_expires_in``, and turns a rejected
    token into the project's standard error envelope with
    ``code="token_not_valid"``.

    Two failure modes have to be caught by hand, because neither is a DRF
    exception and the shared handler would therefore turn both into a 500:

    * ``TokenError`` — SimpleJWT's own signalling class, a bare
      ``Exception``: expired, malformed or blacklisted token.
    * ``User.DoesNotExist`` — the serializer resolves the ``user_id`` claim
      with ``get_user_model().objects.get(...)`` and lets the ORM's
      ``DoesNotExist`` escape when the account behind a still-valid token
      has been deleted.  Note what the serializer does *not* do: it never
      catches that, so "is the owner still there?" is only a check from this
      view's point of view because this view makes it one (review finding
      F19 — the docstring used to claim the serializer re-checked the user,
      and a routine account deletion 500'd with a logged traceback).

    Both answer ``401 token_not_valid``, which is exactly what the SPA's
    single-flight refresh interceptor is written against: it clears the
    session and routes to the login screen instead of retrying forever.
    """

    permission_classes = [AllowAny]
    authentication_classes = []

    @extend_schema(
        summary='Refresh an access token',
        request=RefreshSerializer,
        responses={200: OpenApiResponse(description='New access token issued.')},
        tags=['Auth'],
    )
    def post(self, request):
        input_serializer = RefreshSerializer(data=request.data)
        input_serializer.is_valid(raise_exception=True)

        jwt_serializer = TokenRefreshSerializer(data=input_serializer.validated_data)
        try:
            jwt_serializer.is_valid(raise_exception=True)
        except TokenError as exc:
            logger.info('Refresh token rejected: %s', exc)
            return error_response(
                'Token is invalid or expired.', 'token_not_valid',
                status.HTTP_401_UNAUTHORIZED,
            )
        except User.DoesNotExist:
            # A token whose signature and expiry are both fine, but whose
            # account has since been deleted.  Routine, not exceptional.
            logger.info('Refresh token rejected: its account no longer exists.')
            return error_response(
                'Token is invalid or expired.', 'token_not_valid',
                status.HTTP_401_UNAUTHORIZED,
            )

        data = dict(jwt_serializer.validated_data)
        data['access_expires_in'] = int(
            settings.SIMPLE_JWT['ACCESS_TOKEN_LIFETIME'].total_seconds(),
        )
        return Response(data, status=status.HTTP_200_OK)


class LogoutView(APIView):
    """
    Blacklist the caller's OWN refresh token and ignore tokens issued to
    other accounts.

    A refresh token is only blacklisted when its user-id claim matches the
    authenticated caller. A token belonging to someone else is logged and
    left untouched, but the response is still the same 200 — logout must
    not reveal whether a token is valid or whose it is.

    Always answers 200 — a missing, malformed or already-blacklisted token
    is swallowed rather than raised, because a sign-out action must never
    leave the client stuck on an error.
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Log out',
        request=LogoutSerializer,
        responses={200: OpenApiResponse(description='Signed out.')},
        tags=['Auth'],
    )
    def post(self, request):
        serializer = LogoutSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        raw = serializer.validated_data.get('refresh')

        if raw:
            try:
                token = RefreshToken(raw)
                owner = str(token.get(jwt_settings.USER_ID_CLAIM))
                caller = str(getattr(request.user, jwt_settings.USER_ID_FIELD))
                if owner == caller:
                    token.blacklist()
                else:
                    logger.warning(
                        'User %s presented a refresh token belonging to another '
                        'account at logout; ignored', request.user.email,
                    )
            except TokenError:
                pass  # already blacklisted / malformed — never fail logout

        logger.info('User %s signed out', request.user.email)
        return Response({'detail': 'Signed out.'}, status=status.HTTP_200_OK)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------

class MeView(APIView):
    """Read and partially update the authenticated user's own profile."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary='Get the current user',
        responses={200: UserSerializer},
        tags=['Auth'],
    )
    def get(self, request):
        return Response(UserSerializer(request.user).data)

    @extend_schema(
        summary='Update the current user',
        description='Only `full_name` is writable; every other key is ignored.',
        request=UserSerializer,
        responses={200: UserSerializer},
        tags=['Auth'],
    )
    def patch(self, request):
        serializer = UserSerializer(request.user, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(UserSerializer(request.user).data)


# ---------------------------------------------------------------------------
# Password reset
# ---------------------------------------------------------------------------

class PasswordResetRequestView(APIView):
    """
    Start the "forgot password" flow.

    Always returns 200 with the exact same body whether or not the address
    belongs to an account. When it does, a token is minted and — because
    the account is active — the reset link is e-mailed (see
    ``accounts.services.dispatch_password_reset_email``, off the request
    path so response timing does not reveal whether the address exists);
    in ``DEBUG`` the token is also handed back in the body so the UI can
    offer a working link without a real inbox.
    """

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [PasswordResetRateThrottle]

    @extend_schema(
        summary='Request a password reset',
        request=PasswordResetRequestSerializer,
        responses={200: OpenApiResponse(description='Reset requested.')},
        tags=['Auth'],
    )
    def post(self, request):
        serializer = PasswordResetRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        email = serializer.validated_data['email']
        ip = get_client_ip(request)

        user = User.objects.filter(email__iexact=email).first()
        body = {'detail': _RESET_REQUESTED_DETAIL}

        if user is not None:
            token = create_reset_token(user)
            if user.is_active:
                dispatch_password_reset_email(user, token)
            if settings.DEBUG:
                body['debug_token'] = token.token
            logger.info('Password reset requested for %s from %s', email, ip)
        else:
            logger.info('Password reset requested for unknown email %s from %s',
                        email, ip)

        return Response(body, status=status.HTTP_200_OK)


class PasswordResetValidateView(APIView):
    """
    Tell the reset page up front whether its link is still usable.

    Read-only: the token is neither consumed nor extended, and no e-mail is
    sent. Valid means unexpired, unused and known; anything else gets the
    same ``invalid_reset_token`` envelope the confirm endpoint returns, so
    the response reveals nothing about the account behind the token.
    """

    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [ResetTokenValidateRateThrottle]

    @extend_schema(
        summary='Check a password reset token without consuming it',
        request=PasswordResetValidateSerializer,
        responses={
            200: PasswordResetValidateResponseSerializer,
            400: OpenApiResponse(
                description='Token is invalid, expired or already used '
                            '(code invalid_reset_token).'),
        },
        tags=['Auth'],
    )
    def post(self, request):
        serializer = PasswordResetValidateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        if peek_reset_token_user(serializer.validated_data['token']) is None:
            return error_response(
                'That reset link is invalid or has expired.',
                'invalid_reset_token', status.HTTP_400_BAD_REQUEST,
            )
        return Response({'valid': True}, status=status.HTTP_200_OK)


class PasswordResetConfirmView(APIView):
    """Complete the "forgot password" flow and kill every existing session."""

    permission_classes = [AllowAny]
    authentication_classes = []

    @extend_schema(
        summary='Confirm a password reset',
        request=PasswordResetConfirmSerializer,
        responses={200: OpenApiResponse(description='Password updated.')},
        tags=['Auth'],
    )
    def post(self, request):
        serializer = PasswordResetConfirmSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        try:
            user = consume_reset_token(serializer.validated_data['token'])
        except PasswordResetToken.DoesNotExist:
            return error_response(
                'That reset link is invalid or has expired.',
                'invalid_reset_token', status.HTTP_400_BAD_REQUEST,
            )

        # ``User.set_password`` also stamps ``password_changed_at``; the stamp
        # has to be named in ``update_fields`` or it never reaches the
        # database.  Between the two of them:
        #   * ``revoke_all_refresh_tokens`` cuts the renewal chain, and
        #   * ``password_changed_at`` invalidates every access token already
        #     issued (``accounts.authentication``), which blacklisting alone
        #     could not do — security review finding ASG-08.
        user.set_password(serializer.validated_data['password'])
        user.save(update_fields=['password', 'password_changed_at'])
        revoke_all_refresh_tokens(user)
        logger.info('Password reset completed for %s', user.email)
        return Response({'detail': 'Password updated.'}, status=status.HTTP_200_OK)
