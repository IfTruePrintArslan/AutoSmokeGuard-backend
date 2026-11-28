"""System checks for the accounts app."""
from django.conf import settings
from django.core.checks import Tags, Warning, register


@register(Tags.security, deploy=False)
def password_reset_email_configured(app_configs, **kwargs):
    """Warn when "forgot password" cannot possibly deliver an e-mail."""
    if settings.EMAIL_BACKEND.endswith('dummy.EmailBackend'):
        return [Warning(
            'Password-reset e-mail is not configured: EMAIL_BACKEND is the '
            'dummy backend, so no reset link will ever be delivered.',
            hint='Set EMAIL_HOST (and EMAIL_HOST_USER / EMAIL_HOST_PASSWORD) '
                 'or EMAIL_BACKEND in the environment.',
            id='asg.W001',
        )]
    return []
