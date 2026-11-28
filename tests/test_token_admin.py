"""Regression: searching simplejwt's token admins used to 500 (FieldError)."""
import pytest
from django.contrib.auth import get_user_model
from django.test import Client
from rest_framework_simplejwt.token_blacklist.models import (
    BlacklistedToken,
    OutstandingToken,
)
from rest_framework_simplejwt.tokens import RefreshToken


@pytest.fixture
def staff_client(db):
    user = get_user_model().objects.create_superuser(
        email='tok-admin@example.com', password='Passw0rd!x', full_name='Tok')
    client = Client()
    client.force_login(user)
    return client


@pytest.fixture
def blacklisted(db, staff_client):
    user = get_user_model().objects.get(email='tok-admin@example.com')
    refresh = RefreshToken.for_user(user)
    refresh.blacklist()
    return refresh


@pytest.mark.django_db
@pytest.mark.parametrize('url', [
    '/admin/token_blacklist/outstandingtoken/',
    '/admin/token_blacklist/blacklistedtoken/',
])
def test_changelist_search_returns_200(staff_client, url):
    assert staff_client.get(url, {'q': 'foo'}).status_code == 200
    assert staff_client.get(url).status_code == 200


@pytest.mark.django_db
@pytest.mark.parametrize('url,model', [
    ('/admin/token_blacklist/outstandingtoken/', OutstandingToken),
    ('/admin/token_blacklist/blacklistedtoken/', BlacklistedToken),
])
def test_search_by_email_and_jti_finds_rows(staff_client, blacklisted, url, model):
    assert model.objects.count() == 1
    by_email = staff_client.get(url, {'q': 'tok-admin@'})
    by_jti = staff_client.get(url, {'q': blacklisted['jti']})
    miss = staff_client.get(url, {'q': 'nobody-here'})

    assert by_email.context['cl'].result_count == 1
    assert by_jti.context['cl'].result_count == 1
    assert miss.context['cl'].result_count == 0


@pytest.mark.django_db
def test_stock_readonly_behaviour_is_kept():
    from django.contrib import admin
    from django.test import RequestFactory
    request = RequestFactory().post('/')
    request.user = get_user_model().objects.create_superuser(
        email='ro@example.com', password='Passw0rd!x', full_name='Ro')
    ma = admin.site._registry[OutstandingToken]
    assert ma.has_add_permission(request) is False
    assert ma.has_change_permission(request) is False
