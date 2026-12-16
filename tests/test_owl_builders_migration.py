"""The Owl Builders migration is idempotent, has no child PII columns, and cleans up."""

import os
import subprocess
import sys
import uuid

import psycopg
import pytest

from lesson_platform import db

ADMIN = "postgresql:///postgres"
EMPTY = "postgresql:///owl_builders_mig_empty"
COPY = "postgresql:///owl_builders_mig_copy"
COLUMNS = {
    "game_players": {"id", "anon_token_hash", "created_at", "last_seen_at"},
    "game_level_progress": {"player_id", "game", "level", "status", "completed_at", "updated_at"},
    "game_homes": {
        "id", "player_id", "level", "title", "pieces", "exterior_style",
        "is_complete", "created_at", "updated_at",
    },
    "game_sessions": {
        "id", "player_id", "level", "current_step", "state",
        "started_at", "updated_at", "ended_at",
    },
}


def _postgres_up() -> bool:
    try:
        psycopg.connect(ADMIN, connect_timeout=3).close()
        return True
    except Exception:
        return False


@pytest.fixture
def databases():
    if not _postgres_up():
        pytest.skip("throwaway Postgres is not available")
    with psycopg.connect(ADMIN, autocommit=True) as admin:
        for name in ("owl_builders_mig_empty", "owl_builders_mig_copy"):
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
            admin.execute(f"CREATE DATABASE {name}")
    yield
    with psycopg.connect(ADMIN, autocommit=True) as admin:
        for name in ("owl_builders_mig_empty", "owl_builders_mig_copy"):
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


def _apply(dsn: str, sql: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql)


def _current_schema_sql() -> str:
    """The app schema, with the historical asker_questions alter able to run.

    SCHEMA alters asker_questions before creating it, which is fine on a
    database that already has the table and is the first failure on an empty
    one. Creating that table at the alter makes this a copy of the live shape.
    """
    prelude = """
CREATE TABLE IF NOT EXISTS asker_questions (
  email TEXT NOT NULL REFERENCES askers(email) ON DELETE CASCADE,
  question_hash TEXT NOT NULL,
  question TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (email, question_hash)
);
"""
    needle = "ALTER TABLE asker_questions ADD COLUMN IF NOT EXISTS generated"
    if needle not in db.SCHEMA:
        raise AssertionError("app schema no longer alters asker_questions before creating it")
    return db.SCHEMA.replace(needle, prelude + needle, 1)


def _columns(dsn: str) -> dict[str, set[str]]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name LIKE 'game\\_%'
            """
        ).fetchall()
    found: dict[str, set[str]] = {}
    for table, column in rows:
        found.setdefault(table, set()).add(column)
    return found


def test_migration_text_is_what_boot_would_apply():
    sql = db.owl_builders_migration_sql()
    assert "PENDING LEGAL REVIEW (Lil Owl Lawyer) of new tables and 30-day retention" in sql
    assert "CREATE TABLE IF NOT EXISTS game_players" in sql
    assert "game_sessions_cleanup" in sql
    assert "game_players_purge" in sql
    assert "CREATE TABLE IF NOT EXISTS askers" not in sql
    assert "REFERENCES askers" not in sql
    assert "DROP TRIGGER" not in sql
    assert "child_name" not in sql
    assert "ip_address" not in sql


def test_migration_is_idempotent_on_an_empty_database_and_on_the_app_schema(databases):
    sql = db.owl_builders_migration_sql()
    _apply(EMPTY, sql)
    _apply(EMPTY, sql)
    assert _columns(EMPTY) == COLUMNS
    with psycopg.connect(EMPTY) as conn:
        assert conn.execute("SELECT to_regclass('public.askers')").fetchone()[0] is None

    _apply(COPY, _current_schema_sql())
    _apply(COPY, sql)
    _apply(COPY, sql)
    assert _columns(COPY) == COLUMNS

    with psycopg.connect(COPY) as conn:
        assert conn.execute("SELECT to_regclass('public.askers')").fetchone()[0] is not None
        fk = conn.execute(
            """
            SELECT pg_get_constraintdef(oid)
            FROM pg_constraint
            WHERE conrelid = 'game_players'::regclass AND contype = 'f'
            """
        ).fetchall()
        assert fk == []
        triggers = conn.execute(
            """
            SELECT count(*)
            FROM pg_trigger
            WHERE tgname = 'game_homes_limit_20' AND NOT tgisinternal
            """
        ).fetchone()[0]
        assert triggers == 1
        player = uuid.uuid4()
        conn.execute(
            "INSERT INTO game_players (id, anon_token_hash) VALUES (%s, %s)",
            (player, "cd" * 32),
        )
        for _ in range(20):
            conn.execute(
                """
                INSERT INTO game_homes (id, player_id, level, title, pieces)
                VALUES (%s, %s, 1, 'Moon Nest', '[]'::jsonb)
                """,
                (uuid.uuid4(), player),
            )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                """
                INSERT INTO game_homes (id, player_id, level, title, pieces)
                VALUES (%s, %s, 1, 'Moon Nest', '[]'::jsonb)
                """,
                (uuid.uuid4(), player),
            )
        conn.rollback()
        shaped = uuid.uuid4()
        conn.execute(
            "INSERT INTO game_players (id, anon_token_hash) VALUES (%s, %s)",
            (shaped, "ef" * 32),
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                """
                INSERT INTO game_homes (id, player_id, level, title, pieces)
                VALUES (%s, %s, 1, 'Moon Nest', %s::jsonb)
                """,
                (
                    uuid.uuid4(),
                    shaped,
                    '[{"type":"wall","size_ft":20,"x":0,"y":0,"rotation":0,"name":"Alice"}]',
                ),
            )
        conn.rollback()


def test_concurrent_migration_applies_once(databases):
    import threading
    errors = []

    def once():
        try:
            with psycopg.connect(EMPTY, autocommit=True) as conn:
                db.apply_owl_builders_migration(conn)
        except Exception as exc:
            errors.append(type(exc).__name__)

    threads = [threading.Thread(target=once) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert _columns(EMPTY) == COLUMNS
    with psycopg.connect(EMPTY) as conn:
        triggers = conn.execute(
            """
            SELECT count(*) FROM pg_trigger
            WHERE tgname = 'game_homes_limit_20' AND NOT tgisinternal
            """
        ).fetchone()[0]
        assert triggers == 1


class _GuardedCursor:
    def __init__(self, inner):
        self.inner = inner

    def execute(self, sql, params=None):
        folded = " ".join(sql.split()).upper()
        if folded.startswith(("CREATE", "ALTER", "DROP", "INSERT", "COMMENT", "DO")) or "PG_ADVISORY" in folded:
            raise AssertionError(folded[:120])
        return self.inner.execute(sql, params)

    def fetchone(self):
        return self.inner.fetchone()

    def __enter__(self):
        self.inner.__enter__()
        return self

    def __exit__(self, *args):
        return self.inner.__exit__(*args)


class _GuardedConn:
    def __init__(self, conn):
        self.conn = conn

    def transaction(self):
        return self.conn.transaction()

    def cursor(self):
        return _GuardedCursor(self.conn.cursor())


def test_current_schema_issues_no_ddl(databases):
    with psycopg.connect(EMPTY, autocommit=True) as conn:
        assert db.apply_owl_builders_migration(conn) is True
        version = conn.execute(
            "SELECT version FROM owl_builders_schema_version WHERE id = 1"
        ).fetchone()[0]
        assert version == db.OWL_BUILDERS_SCHEMA_VERSION
    with psycopg.connect(EMPTY, autocommit=True) as conn:
        assert db.apply_owl_builders_migration(_GuardedConn(conn)) is False
        conn.execute("UPDATE owl_builders_schema_version SET version = %s WHERE id = 1", (db.OWL_BUILDERS_SCHEMA_VERSION + 4,))
        assert db.apply_owl_builders_migration(_GuardedConn(conn)) is False
        conn.execute(db.owl_builders_migration_sql())
        kept = conn.execute("SELECT version FROM owl_builders_schema_version WHERE id = 1").fetchone()[0]
        assert kept == db.OWL_BUILDERS_SCHEMA_VERSION + 4
        assert "GREATEST(owl_builders_schema_version.version, EXCLUDED.version)" in db.owl_builders_migration_sql()


def test_failed_setup_is_retried_and_the_game_recovers(databases, monkeypatch):
    import secrets
    from psycopg_pool import ConnectionPool

    from lesson_platform import owl_builders_store as store

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("OWL_BUILDERS_USE_TEST_DATABASE", raising=False)
    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "0")
    monkeypatch.setenv("FLASK_SECRET_KEY", "owl-retry")
    store.close_test_database()
    store.mark_app_schema_ready(False)
    pool = ConnectionPool(EMPTY, min_size=1, max_size=2, kwargs={"autocommit": True}, open=True)
    previous = db._pool
    db._pool = pool
    calls = {"n": 0}
    real_apply = db.apply_owl_builders_migration

    def flaky(conn):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("lock timeout")
        return real_apply(conn)

    monkeypatch.setattr(db, "apply_owl_builders_migration", flaky)
    started = []

    class FakeThread:
        def __init__(self, *args, **kwargs):
            started.append(kwargs.get("name"))

        def start(self):
            started.append("start")

    try:
        assert db.retry_owl_builders_migration() is False
        assert store.app_schema_ready() is False
        assert db._pool is pool
        import app as app_module
        app_module.app.config.update(TESTING=True)
        client = app_module.app.test_client()
        token = secrets.token_urlsafe(32)
        headers = {"X-Owl-Player": token}
        denied = client.post("/api/owl-builders/session", json={"replay": False}, headers=headers)
        assert denied.status_code == 503
        monkeypatch.setattr(db.threading, "Thread", FakeThread)
        monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "1")
        db._owl_retry_started = False
        db._schedule_owl_builders_migration_retry()
        assert started == ["owl-builders-schema", "start"]
        assert db.retry_owl_builders_migration() is True
        assert store.app_schema_ready() is True
        opened = client.post("/api/owl-builders/session", json={"replay": False}, headers=headers)
        assert opened.status_code == 200
        assert opened.get_json()["step"] == "intro"
    finally:
        pool.close()
        db._pool = previous
        db._owl_retry_started = False
        store.mark_app_schema_ready(False)
        store.close_test_database()


def test_player_purge_keeps_a_recent_player(databases):
    _apply(COPY, db.owl_builders_migration_sql())
    stale = uuid.uuid4()
    recent = uuid.uuid4()
    with psycopg.connect(COPY, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO game_players (id, anon_token_hash, last_seen_at)
            VALUES (%s, %s, NOW() - INTERVAL '13 months')
            """,
            (stale, "11" * 32),
        )
        conn.execute(
            """
            INSERT INTO game_homes (id, player_id, level, title, pieces)
            VALUES (%s, %s, 1, 'Moon Nest', '[]'::jsonb)
            """,
            (uuid.uuid4(), stale),
        )
        conn.execute(
            """
            INSERT INTO game_players (id, anon_token_hash, last_seen_at)
            VALUES (%s, %s, NOW() - INTERVAL '1 day')
            """,
            (recent, "22" * 32),
        )
        with pytest.raises(psycopg.errors.RaiseException):
            conn.execute("SELECT game_players_purge(0)")
        removed = conn.execute("SELECT game_players_purge(12)").fetchone()[0]
        assert removed == 1
        left = conn.execute("SELECT id FROM game_players").fetchall()
        assert left == [(recent,)]
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 0


def test_cleanup_drops_old_sessions_and_keeps_homes(databases):
    _apply(EMPTY, db.owl_builders_migration_sql())
    player = uuid.uuid4()
    home = uuid.uuid4()
    old_idle = uuid.uuid4()
    old_ended = uuid.uuid4()
    fresh_idle = uuid.uuid4()
    fresh_ended = uuid.uuid4()
    with psycopg.connect(EMPTY, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO game_players (id, anon_token_hash) VALUES (%s, %s)",
            (player, "ab" * 32),
        )
        conn.execute(
            """
            INSERT INTO game_homes (id, player_id, level, title, pieces)
            VALUES (%s, %s, 1, 'Star Hollow', '[]'::jsonb)
            """,
            (home, player),
        )
        for sid, step in (
            (old_idle, "wall_2"),
            (old_ended, "celebrate"),
            (fresh_idle, "floor"),
            (fresh_ended, "celebrate"),
        ):
            conn.execute(
                """
                INSERT INTO game_sessions (id, player_id, level, current_step, state)
                VALUES (%s, %s, 1, %s, '{}'::jsonb)
                """,
                (sid, player, step),
            )
        conn.execute(
            """
            UPDATE game_sessions
            SET updated_at = NOW() - INTERVAL '31 days', ended_at = NULL
            WHERE id = %s
            """,
            (old_idle,),
        )
        conn.execute(
            """
            UPDATE game_sessions
            SET updated_at = NOW() - INTERVAL '40 days', ended_at = NOW() - INTERVAL '31 days'
            WHERE id = %s
            """,
            (old_ended,),
        )
        conn.execute(
            """
            UPDATE game_sessions
            SET updated_at = NOW() - INTERVAL '1 day', ended_at = NOW() - INTERVAL '1 day'
            WHERE id = %s
            """,
            (fresh_ended,),
        )
        removed = conn.execute("SELECT game_sessions_cleanup(30)").fetchone()[0]
        assert removed == 2
        left = {row[0] for row in conn.execute("SELECT id FROM game_sessions").fetchall()}
        assert left == {fresh_idle, fresh_ended}
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 1
        assert conn.execute("SELECT game_sessions_cleanup(30)").fetchone()[0] == 0

        conn.execute(
            """
            INSERT INTO game_sessions (id, player_id, level, current_step, state, updated_at)
            VALUES (%s, %s, 1, 'intro', '{}'::jsonb, NOW() - INTERVAL '31 days')
            """,
            (uuid.uuid4(), player),
        )

    env = os.environ.copy()
    env.pop("DATABASE_URL", None)
    env["TEST_DATABASE_URL"] = EMPTY
    env.pop("OWL_BUILDERS_DATABASE_URL", None)
    result = subprocess.run(
        [sys.executable, "-m", "lesson_platform.owl_builders_cleanup"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"
    assert "ab" * 32 not in result.stdout + result.stderr
    with psycopg.connect(EMPTY) as conn:
        assert conn.execute(
            "SELECT count(*) FROM game_sessions WHERE updated_at < NOW() - INTERVAL '30 days'"
        ).fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 1
