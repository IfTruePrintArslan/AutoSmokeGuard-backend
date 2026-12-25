"""
PostgreSQL connections must not outlive the request that opened them.

``manage.py runserver`` -- what the launcher runs -- starts a new thread for
every HTTP connection, and Django connections are per thread.  With a
non-zero ``CONN_MAX_AGE`` each finished thread leaves its connection open and
idle, unreachable by any later request, until ``max_connections`` is used up
and every request answers 500.
"""
import gc
import http.client
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from django.contrib.staticfiles.management.commands.runserver import Command
from django.core.servers import basehttp
from django.core.wsgi import get_wsgi_application
from django.db import connection

BACKEND = Path(__file__).resolve().parent.parent


@pytest.fixture
def dev_server(monkeypatch):
    """The threaded server ``manage.py runserver`` builds, on a free port."""
    started = {}
    ready = threading.Event()

    def serve_forever(self, *args, **kwargs):
        started['server'] = self
        ready.set()
        return original(self, *args, **kwargs)

    original = basehttp.WSGIServer.serve_forever
    monkeypatch.setattr(basehttp.WSGIServer, 'serve_forever', serve_forever)
    # http.server looks up the host's name while binding; on a machine with slow
    # reverse DNS (macOS CI runners) that alone takes longer than this test.
    monkeypatch.setattr(socket, 'getfqdn', lambda name='': name)
    thread = threading.Thread(
        target=basehttp.run, args=('127.0.0.1', 0, get_wsgi_application()),
        kwargs={'threading': True, 'server_cls': Command.server_cls},
        daemon=True,
    )
    thread.start()
    assert ready.wait(30), 'the development server did not start'
    server = started['server']
    yield SimpleNamespace(port=server.server_port)
    server.shutdown()
    thread.join(10)
    server.server_close()
    # Finished threads' connections are only released by the collector; the
    # test database cannot be dropped while any of them is still open.
    gc.enable()
    gc.collect()


def _other_connections():
    with connection.cursor() as cursor:
        cursor.execute(
            'SELECT count(*) FROM pg_stat_activity '
            'WHERE datname = current_database() AND pid <> pg_backend_pid()'
        )
        return cursor.fetchone()[0]


@pytest.mark.django_db(transaction=True)
def test_requests_to_the_dev_server_leave_no_connection_open(dev_server):
    before = _other_connections()
    # A collection in the middle would hide the build-up by luck.
    gc.disable()
    for _ in range(20):
        client = http.client.HTTPConnection('127.0.0.1', dev_server.port, timeout=10)
        client.request('GET', '/api/health/', headers={'Connection': 'close'})
        response = client.getresponse()
        assert response.status == 200, response.read()
        response.read()
        client.close()

    # The server closes after sending the response, so allow it a moment.
    deadline = time.monotonic() + 5
    while _other_connections() > before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _other_connections() <= before


def _conn_max_age(**extra):
    env = {k: v for k, v in os.environ.items() if k != 'DB_CONN_MAX_AGE'}
    env.update(extra)
    code = ('from config import settings; '
            "print(settings.DATABASES['default']['CONN_MAX_AGE'])")
    result = subprocess.run([sys.executable, '-c', code], cwd=BACKEND, env=env,
                            capture_output=True, text=True, timeout=60, check=True)
    return int(result.stdout.split()[-1])


def test_connection_reuse_can_still_be_switched_on():
    assert _conn_max_age(DB_CONN_MAX_AGE='60') == 60


def test_the_container_reuses_connections_only_for_gunicorn():
    """
    gunicorn's threads are a fixed pool, so reuse there is bounded by
    workers x threads; the entrypoint opts in for that server only.
    """
    script = (BACKEND / 'docker' / 'entrypoint.sh').read_text(encoding='utf-8')
    export = re.search(r'^export DB_CONN_MAX_AGE="\$\{DB_CONN_MAX_AGE:-60\}"$',
                       script, re.MULTILINE)
    assert export, 'entrypoint.sh no longer sets DB_CONN_MAX_AGE'
    assert export.start() < script.index('exec gunicorn')
