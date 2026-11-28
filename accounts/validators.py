"""
Password validators beyond Django's built-ins.

Registered in ``AUTH_PASSWORD_VALIDATORS`` so the API enforces the same
letter-and-number rule the sign-up form shows (``frontend/src/lib/validation.js``).
"""
import re

from django.core.exceptions import ValidationError
from django.utils.translation import gettext_lazy as _


class LetterAndDigitValidator:
    """Require at least one ASCII letter and at least one ASCII digit."""

    message = _('Password must contain at least one letter and one number.')

    def validate(self, password, user=None):
        if not (re.search(r'[A-Za-z]', password) and re.search(r'[0-9]', password)):
            raise ValidationError(self.message, code='password_no_letter_or_digit')

    def get_help_text(self):
        return self.message
