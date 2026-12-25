"""Postgres pool hardening. Mocks only — no live database or network."""

import importlib
import inspect
import os
import threading

import pytest
from psycopg_pool import ConnectionPool

from lesson_platform import db
from lesson_platform import owl_builders_store as store


FAKE_DSN = "postgresql://pool-user:pool-secret@127.0.0.1:9/lilowl_pool_test"


class RecordingConn:
    def __init__(self, *, autocommit=True, fail_check=False):
        self.autocommit = autocommit
        self.fail_check = fail_check
        self.entered = 0
        self.exited = 0
        self.statements = []

    def execute(self, sql, params=None):
        self.statements.append(sql)
        if self.fail_check:
            raise RuntimeError("dead socket postgresql://pool-user:pool-secret@db/internal")
        return self

    def cursor(self, row_factory=None):
        conn = self

        class Cur:
            rowcount = 0

            def execute(self, sql, params=None):
                conn.statements.append(sql)
                conn._row = (None,)

            def fetchone(self):
                return (None,)

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Cur()

    def transaction(self):
        conn = self

        class Tx:
            def __enter__(self):
                return conn

            def __exit__(self, *args):
                return False

        return Tx()

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *args):
        self.exited += 1
        return False


class RecordingPool:
    last_kwargs = None
    last_args = None

    def __init__(self, *args, **kwargs):
        RecordingPool.last_args = args
        RecordingPool.last_kwargs = kwargs
        self.conn = RecordingConn()
        self.timeouts = []
        self.fail = False

    def connection(self, timeout=None):
        self.timeouts.append(timeout)
        if self.fail:
            raise TimeoutError("pool checkout wedged")
        return self.conn


def _assert_connect_protections(kwargs):
    assert kwargs["keepalives"] == 1
    assert kwargs["keepalives_idle"] == 30
    assert kwargs["keepalives_interval"] == 10
    assert kwargs["keepalives_count"] == 3
    assert kwargs["tcp_user_timeout"] == 10000
    assert kwargs["connect_timeout"] == 5
    assert kwargs["options"] == "-c statement_timeout=10000"


def test_connect_kwargs_include_keepalive_and_timeout_protections():
    kwargs = db.connect_kwargs(autocommit=True)
    _assert_connect_protections(kwargs)
    assert kwargs["autocommit"] is True


class InitConn:
    def __init__(self):
        self.closed = False
        self.statements = []

    def cursor(self, row_factory=None):
        conn = self

        class Cur:
            rowcount = 0

            def execute(self, sql, params=None):
                conn.statements.append(sql)
                conn._row = (None,)

            def fetchone(self):
                return (None,)

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Cur()

    def transaction(self):
        conn = self

        class Tx:
            def __enter__(self):
                return conn

            def __exit__(self, *args):
                return False

        return Tx()

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def _snapshot_pool_state():
    return db._pool, db._pool_pid, db._db_ready


def _restore_pool_state(snapshot):
    db._pool, db._pool_pid, db._db_ready = snapshot


def test_init_db_pool_uses_hardened_kwargs_and_builtin_check(monkeypatch):
    previous = _snapshot_pool_state()
    init_conn = InitConn()
    monkeypatch.setattr(db, "ConnectionPool", RecordingPool)
    monkeypatch.setattr(db, "_direct_connect", lambda: init_conn)
    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.delenv("DB_POOL_MAX_SIZE", raising=False)
    monkeypatch.delenv("OWL_BUILDERS_ENABLED", raising=False)
    try:
        db._pool = None
        db._pool_pid = None
        db._db_ready = False
        assert db.init_db() is True
        assert db._pool is None
        assert db._pool_pid is None
        assert init_conn.closed is True
        pool = db._get_pool()
        assert pool is not None
        captured = RecordingPool.last_kwargs
        assert captured["max_size"] == 4
        assert captured["max_idle"] == 60
        assert captured["max_lifetime"] == 300
        assert captured["timeout"] == db._POOL_TIMEOUT_S
        assert captured["check"] is ConnectionPool.check_connection
        assert captured["check"] is db._POOL_CHECK
        _assert_connect_protections(captured["kwargs"])
        assert captured["kwargs"]["autocommit"] is True
    finally:
        _restore_pool_state(previous)


def test_pool_max_size_reads_env_and_stays_safe_by_default(monkeypatch):
    monkeypatch.delenv("DB_POOL_MAX_SIZE", raising=False)
    assert db.pool_max_size() == 4
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "8")
    assert db.pool_max_size() == 8
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "nope")
    assert db.pool_max_size() == 4
    monkeypatch.setenv("DB_POOL_MAX_SIZE", "0")
    assert db.pool_max_size() == 4


def test_direct_connect_receives_the_same_protections(monkeypatch):
    seen = {}

    def fake_connect(dsn, **kwargs):
        seen["dsn"] = dsn
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.setattr(db.psycopg, "connect", fake_connect)
    conn = db._direct_connect()
    assert conn is not None
    assert seen["dsn"] == FAKE_DSN
    _assert_connect_protections(seen["kwargs"])
    assert seen["kwargs"]["autocommit"] is True


def test_admin_connection_uses_the_thirty_second_timeout(monkeypatch):
    pool = RecordingPool()
    previous = db._pool
    db._pool = pool
    try:
        checkout = db.admin_connection()
        assert pool.timeouts == [db._ADMIN_POOL_TIMEOUT_S]
        assert db._ADMIN_POOL_TIMEOUT_S == 30.0
        with checkout:
            pass
    finally:
        db._pool = previous


def test_admin_cached_lessons_checks_out_with_admin_timeout(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    pool = RecordingPool()
    previous = db._pool
    db._pool = pool
    monkeypatch.setattr(app_module, "db_enabled", True)
    client = app_module.app.test_client()
    with client.session_transaction() as session:
        session["admin"] = True
    try:
        response = client.get("/admin/cached-lessons")
        assert response.status_code == 200
        assert pool.timeouts == [30.0]
    finally:
        db._pool = previous


def test_ping_recovers_after_a_failed_check(monkeypatch):
    pool = RecordingPool()
    previous = db._pool
    db._pool = pool
    try:
        pool.conn.fail_check = True
        assert db.ping(timeout=2.5) is False
        pool.conn.fail_check = False
        assert db.ping(timeout=2.5) is True
        assert pool.timeouts == [2.5, 2.5]
        assert pool.conn.entered == pool.conn.exited == 2
    finally:
        db._pool = previous


def test_owl_builders_store_releases_pool_connection_on_error():
    conn = RecordingConn()

    class Pool:
        def connection(self, timeout=None):
            return conn

    previous_pool = store._pool
    previous_ready = store._schema_ready
    store._pool = Pool()
    store._schema_ready = True
    try:
        def boom(_cur):
            raise RuntimeError("query exploded")

        with pytest.raises(store.StoreUnavailable):
            store._tx(boom)
        assert conn.entered == 1
        assert conn.exited == 1

        def reject(_cur):
            raise store.GameRejected("not_found", 404, "")

        with pytest.raises(store.GameRejected):
            store._tx(reject)
        assert conn.entered == 2
        assert conn.exited == 2
    finally:
        store._pool = previous_pool
        store._schema_ready = previous_ready


def test_owl_builders_store_shares_the_app_pool(monkeypatch):
    recorded = {}

    class Pool:
        def connection(self, timeout=None):
            recorded["timeout"] = timeout
            return RecordingConn()

    previous_store_pool = store._pool
    previous_app_pool = db._pool
    previous_ready = store._app_schema_ready
    store._pool = None
    db._pool = Pool()
    store.mark_app_schema_ready(True)
    monkeypatch.delenv("OWL_BUILDERS_USE_TEST_DATABASE", raising=False)
    try:
        checkout = store._borrow()
        assert recorded["timeout"] == db._POOL_TIMEOUT_S
        with checkout:
            pass
    finally:
        store._pool = previous_store_pool
        db._pool = previous_app_pool
        store.mark_app_schema_ready(previous_ready)


def test_healthz_unconfigured_stays_ok(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    previous = db._pool
    db._pool = None
    try:
        response = app_module.app.test_client().get("/healthz")
        assert response.status_code == 200
        assert response.get_json() == {"ok": True}
        assert "no-store" in response.headers["Cache-Control"]
    finally:
        db._pool = previous


def test_healthz_healthy_pool_returns_ok(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    pool = RecordingPool()
    previous = db._pool
    db._pool = pool
    try:
        response = app_module.app.test_client().get("/healthz")
        assert response.status_code == 200
        assert response.get_json() == {"ok": True}
        body = response.get_data(as_text=True)
        assert "pool-secret" not in body
        assert FAKE_DSN not in body
        assert pool.timeouts == [db._HEALTH_TIMEOUT_S]
    finally:
        db._pool = previous


def test_healthz_wedged_pool_returns_503_without_leaking(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    pool = RecordingPool()
    pool.fail = True
    previous = db._pool
    db._pool = pool
    try:
        response = app_module.app.test_client().get("/healthz")
        assert response.status_code == 503
        assert response.get_json() == {"ok": False}
        body = response.get_data(as_text=True)
        assert "pool-secret" not in body
        assert FAKE_DSN not in body
        assert "Traceback" not in body
        assert "TimeoutError" not in body
        assert "wedged" not in body
        assert pool.timeouts == [db._HEALTH_TIMEOUT_S]
        assert db._HEALTH_TIMEOUT_S <= 3
    finally:
        db._pool = previous


def test_builtin_check_connection_exists_on_installed_pool():
    assert hasattr(ConnectionPool, "check_connection")
    source = inspect.getsource(ConnectionPool.check_connection)
    assert "execute" in source


def test_init_db_does_not_leave_an_open_pool(monkeypatch):
    previous = _snapshot_pool_state()
    init_conn = InitConn()
    created = []

    class TrackingPool(RecordingPool):
        def __init__(self, *args, **kwargs):
            created.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(db, "ConnectionPool", TrackingPool)
    monkeypatch.setattr(db, "_direct_connect", lambda: init_conn)
    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.delenv("OWL_BUILDERS_ENABLED", raising=False)
    try:
        db._pool = None
        db._pool_pid = None
        db._db_ready = False
        assert db.init_db() is True
        assert created == []
        assert db._pool is None
        assert db._pool_pid is None
        assert db.enabled() is True
        assert init_conn.closed is True
        assert any(sql == db.SCHEMA or "CREATE TABLE IF NOT EXISTS feedback" in sql for sql in init_conn.statements)
        pool = db._get_pool()
        assert pool is created[0]
        assert db._pool is pool
        assert db._pool_pid == os.getpid()
    finally:
        _restore_pool_state(previous)


def test_get_pool_replaces_inherited_pool_without_closing_it(monkeypatch, caplog):
    import logging
    import os

    previous = _snapshot_pool_state()
    parent_pid = os.getpid()
    child_pid = parent_pid + 1
    created = []

    class InheritedPool:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            raise AssertionError("inherited pool close() must not run after fork")

        def connection(self, timeout=None):
            raise AssertionError("inherited pool must not be used after fork")

    class FreshPool(RecordingPool):
        def __init__(self, *args, **kwargs):
            created.append(self)
            super().__init__(*args, **kwargs)

        def close(self):
            raise AssertionError("fresh worker pool should stay open")

    inherited = InheritedPool()
    monkeypatch.setattr(db, "ConnectionPool", FreshPool)
    monkeypatch.setenv("DATABASE_URL", FAKE_DSN)
    monkeypatch.setattr(db.os, "getpid", lambda: child_pid)
    try:
        db._pool = inherited
        db._pool_pid = parent_pid
        db._db_ready = True
        with caplog.at_level(logging.INFO, logger="lesson_platform.db"):
            pool = db._get_pool()
        assert inherited.close_calls == 0
        assert pool is created[0]
        assert pool is not inherited
        assert db._pool is pool
        assert db._pool_pid == child_pid
        assert "Initialized DB connection pool for pid" in caplog.text
        assert FAKE_DSN not in caplog.text
        assert "pool-secret" not in caplog.text
        again = db._get_pool()
        assert again is pool
        assert len(created) == 1
    finally:
        _restore_pool_state(previous)


def test_reset_pool_after_fork_clears_state_without_closing_or_blocking():
    previous = _snapshot_pool_state()
    previous_lock = db._pool_lock

    class InheritedPool:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            raise AssertionError("fork handler must not close the inherited pool")

    inherited = InheritedPool()
    held = threading.Lock()
    held.acquire()
    db._pool = inherited
    db._pool_pid = os.getpid()
    db._pool_lock = held
    try:
        db._reset_pool_after_fork()
        assert inherited.close_calls == 0
        assert db._pool is None
        assert db._pool_pid is None
        assert db._pool_lock is not held
        assert db._pool_lock.acquire(blocking=False) is True
        db._pool_lock.release()
        # The inherited lock stays held; the child must not wait on it.
        assert held.acquire(blocking=False) is False
    finally:
        if held.locked():
            held.release()
        db._pool_lock = previous_lock
        _restore_pool_state(previous)


def test_register_at_fork_is_wired_when_the_platform_supports_it():
    source = inspect.getsource(db)
    assert "def _reset_pool_after_fork" in source
    assert 'hasattr(os, "register_at_fork")' in source
    assert "os.register_at_fork(after_in_child=_reset_pool_after_fork)" in source
    if hasattr(os, "register_at_fork"):
        assert callable(db._reset_pool_after_fork)
