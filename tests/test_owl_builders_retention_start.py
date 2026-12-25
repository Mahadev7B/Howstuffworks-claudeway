"""Retention thread must not start at import, and must start once per PID."""

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

from lesson_platform import owl_builders_http as game_http

ROOT = Path(__file__).resolve().parents[1]
FAKE_DSN = "postgresql://pool-user:pool-secret@127.0.0.1:9/lilowl_pool_test"


def test_register_owl_builders_does_not_start_the_retention_thread(monkeypatch):
    from flask import Flask

    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "1")
    before = {thread.ident for thread in threading.enumerate()}
    app = Flask(__name__)
    game_http.register_owl_builders(app)
    started = [
        thread
        for thread in threading.enumerate()
        if thread.ident not in before and thread.name == "owl-builders-retention"
    ]
    assert started == []
    source = (ROOT / "lesson_platform" / "owl_builders_http.py").read_text(encoding="utf-8")
    register_body = source.split("def register_owl_builders", 1)[1].split("\ndef ", 1)[0]
    assert "_install_retention_timer()" in register_body
    assert "before_request" in register_body


def test_lazy_retention_starter_runs_once_per_pid_and_restarts_after_pid_change(monkeypatch):
    started = []
    real_thread = threading.Thread

    class TrackingThread(real_thread):
        def start(self):
            started.append(self.name)
            # Do not run the real loop: it would touch the database.

    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "1")
    monkeypatch.setattr(game_http.threading, "Thread", TrackingThread)
    previous_pid = game_http._retention_timer_pid
    game_http._retention_timer_pid = None
    parent_pid = os.getpid()
    child_pid = parent_pid + 1
    try:
        game_http._install_retention_timer()
        game_http._install_retention_timer()
        assert started == ["owl-builders-retention"]
        assert game_http._retention_timer_pid == parent_pid

        monkeypatch.setattr(game_http.os, "getpid", lambda: child_pid)
        game_http._install_retention_timer()
        game_http._install_retention_timer()
        assert started == ["owl-builders-retention", "owl-builders-retention"]
        assert game_http._retention_timer_pid == child_pid
    finally:
        game_http._retention_timer_pid = previous_pid


def test_lazy_retention_starter_stays_off_when_background_is_disabled(monkeypatch):
    started = []

    class TrackingThread(threading.Thread):
        def start(self):
            started.append(self.name)

    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "0")
    monkeypatch.setattr(game_http.threading, "Thread", TrackingThread)
    previous_pid = game_http._retention_timer_pid
    game_http._retention_timer_pid = None
    try:
        game_http._install_retention_timer()
        assert started == []
        assert game_http._retention_timer_pid is None
    finally:
        game_http._retention_timer_pid = previous_pid


def test_fresh_app_import_does_not_create_a_pool_or_start_retention():
    """A new interpreter importing app.py must leave the master free of the pool."""
    script = textwrap.dedent(
        f"""
        import os
        import threading

        os.environ["DATABASE_URL"] = {FAKE_DSN!r}
        os.environ["OWL_BUILDERS_ENABLED"] = "1"
        os.environ["OWL_BUILDERS_BACKGROUND"] = "1"
        os.environ["FLASK_SECRET_KEY"] = "fork-import-test"
        os.environ.pop("SITE_PASSWORD", None)

        from lesson_platform import db

        class Cursor:
            rowcount = 0
            def execute(self, sql, params=None):
                self._row = (None,)
            def fetchone(self):
                return (None,)
            def fetchall(self):
                return []
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class Conn:
            def cursor(self, row_factory=None):
                return Cursor()
            def transaction(self):
                return self
            def close(self):
                return None
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        db._direct_connect = lambda: Conn()

        created = []
        real_pool = db.ConnectionPool
        class TrackingPool(real_pool):
            def __init__(self, *args, **kwargs):
                created.append(True)
                raise AssertionError("import must not open a ConnectionPool")
        db.ConnectionPool = TrackingPool

        import app
        from lesson_platform import owl_builders_http as game_http

        assert db._pool is None, db._pool
        assert db._pool_pid is None, db._pool_pid
        assert created == []
        names = [thread.name for thread in threading.enumerate()]
        assert "owl-builders-retention" not in names, names
        assert game_http._retention_timer_pid is None
        print("ok")
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout
    assert "pool-secret" not in result.stdout
    assert "pool-secret" not in result.stderr
