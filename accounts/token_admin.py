"""
Admin for simplejwt's token-blacklist models, with working search.

simplejwt's own admin searches ``user__id`` / ``token__user__id``, but this
project's custom ``User`` has ``user_id`` as its primary key and no ``id``
field, so any ``?q=`` search raised ``FieldError`` (HTTP 500).  We subclass the
stock admin classes (keeping their read-only behaviour and columns) and only
swap ``search_fields``.

Importing simplejwt's admin module registers its classes as a side effect, so
it is imported *first* here; that makes the unregister below independent of
the order in which Django autodiscovers each app's ``admin`` module.
"""
from django.contrib import admin
from rest_framework_simplejwt.token_blacklist import admin as jwt_admin
from rest_framework_simplejwt.token_blacklist.models import (
    BlacklistedToken,
    OutstandingToken,
)

for _model in (OutstandingToken, BlacklistedToken):
    if admin.site.is_registered(_model):
        admin.site.unregister(_model)


@admin.register(OutstandingToken)
class OutstandingTokenAdmin(jwt_admin.OutstandingTokenAdmin):
    search_fields = ('user__email', 'user__full_name', 'jti')


@admin.register(BlacklistedToken)
class BlacklistedTokenAdmin(jwt_admin.BlacklistedTokenAdmin):
    search_fields = ('token__user__email', 'token__user__full_name',
                     'token__jti')
