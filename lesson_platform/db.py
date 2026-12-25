"""Postgres storage — feedback, API call telemetry, cached lessons, guardrails."""
import hashlib
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

try:
    from zoneinfo import ZoneInfo  # Py 3.9+
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None
_pool_pid: int | None = None
_pool_lock = threading.Lock()
# True after init_db() schema setup succeeds. The live pool is created later,
# on first use inside the current process, so gunicorn workers never inherit
# a ConnectionPool whose background threads died at fork().
_db_ready = False


def _reset_pool_after_fork() -> None:
    """Drop inherited pool state in the child after fork().

    The child must not call close() on the inherited pool: its background
    threads died at fork, so close() can hang. The child may also inherit
    _pool_lock in a held state, so this handler never acquires that lock
    and never blocks. It only clears the globals and installs a fresh lock.
    """
    global _pool, _pool_pid, _pool_lock
    _pool = None
    _pool_pid = None
    _pool_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_after_fork)

# Bound at import so tests that replace ConnectionPool still get the real
# psycopg_pool 3.2.3 check callback.
_POOL_CHECK = ConnectionPool.check_connection

# Hard cap on how long lesson-path operations wait for a pool connection.
# Admin uses a longer timeout (see _ADMIN_POOL_TIMEOUT_S) so it queues rather
# than fails, but still uses the same pool to stay under Render Postgres limits.
_POOL_TIMEOUT_S = 5.0
_ADMIN_POOL_TIMEOUT_S = 30.0
# Background fire-and-forget writes get a much shorter timeout — they are
# non-critical telemetry. If the pool is busy, drop the write immediately
# rather than blocking a slot for 5 seconds and starving synchronous callers.
_BG_POOL_TIMEOUT_S = 0.5
# libpq-level connect timeout (when the pool has to open a new socket).
_CONNECT_TIMEOUT_S = 5
# TCP keepalives detect idle dead sockets. tcp_user_timeout fails a half-open
# socket that still has unacknowledged data, instead of hanging past 90s.
_KEEPALIVES_IDLE_S = 30
_KEEPALIVES_INTERVAL_S = 10
_KEEPALIVES_COUNT = 3
_TCP_USER_TIMEOUT_MS = 10000
# Session statement_timeout for normal queries. Game _tx still sets 3s locally.
_STATEMENT_TIMEOUT_MS = 10000
_POOL_MAX_IDLE_S = 60
_POOL_MAX_LIFETIME_S = 300
# Sync gunicorn workers (render.yaml --workers 2, README default 1). Render
# Postgres basic_256mb allows max_connections=103. Override with DB_POOL_MAX_SIZE
# if the live start command uses gthread (then 8–10 is typical).
_DEFAULT_POOL_MAX_SIZE = 4
# /healthz checkout budget so Render health checks never hang on a wedged pool.
_HEALTH_TIMEOUT_S = 2.5


def pool_max_size() -> int:
    """Connections per process. Default 4; DB_POOL_MAX_SIZE overrides when >= 1."""
    raw = os.getenv("DB_POOL_MAX_SIZE", "").strip()
    if not raw:
        return _DEFAULT_POOL_MAX_SIZE
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_POOL_MAX_SIZE
    return value if value >= 1 else _DEFAULT_POOL_MAX_SIZE


def pool_check():
    """psycopg_pool 3.2.3 checkout check. Equivalent to ConnectionPool.check_connection."""
    return _POOL_CHECK


def connect_kwargs(*, autocommit: bool = True) -> dict:
    """Shared libpq settings for the pool and for every direct connect."""
    return {
        "autocommit": autocommit,
        "connect_timeout": _CONNECT_TIMEOUT_S,
        "keepalives": 1,
        "keepalives_idle": _KEEPALIVES_IDLE_S,
        "keepalives_interval": _KEEPALIVES_INTERVAL_S,
        "keepalives_count": _KEEPALIVES_COUNT,
        "tcp_user_timeout": _TCP_USER_TIMEOUT_MS,
        "options": f"-c statement_timeout={_STATEMENT_TIMEOUT_MS}",
    }

# Background executor for fire-and-forget writes (record_api_call, cache writes,
# pin updates). Lesson generation must never wait on these.
_bg_writer = ThreadPoolExecutor(max_workers=4, thread_name_prefix="db-bg")

# Observability counters for /debug/status endpoint.
_write_stats = {
    "writes_succeeded": 0,
    "writes_failed": 0,
    "last_success_at": None,   # ISO timestamp of last successful write
    "last_failure_at": None,   # ISO timestamp of last failed write
    "last_failure_reason": None,
}


def _record_write_success(label: str) -> None:
    _write_stats["writes_succeeded"] += 1
    _write_stats["last_success_at"] = datetime.utcnow().isoformat() + "Z"
    _write_stats["last_success_label"] = label


def _record_write_failure(label: str, exc: Exception) -> None:
    _write_stats["writes_failed"] += 1
    _write_stats["last_failure_at"] = datetime.utcnow().isoformat() + "Z"
    _write_stats["last_failure_reason"] = f"{label}: {type(exc).__name__}: {str(exc)[:200]}"


def get_write_stats() -> dict:
    """Snapshot of write counters for /debug/status."""
    return dict(_write_stats)


def get_pool_stats() -> dict:
    """Pool internal stats (size/idle/waiting) for /debug/status."""
    pool = _get_pool()
    if pool is None:
        return {"enabled": False}
    try:
        stats = pool.get_stats()
        return {
            "enabled": True,
            "pool_size": stats.get("pool_size", 0),
            "pool_available": stats.get("pool_available", 0),
            "requests_waiting": stats.get("requests_waiting", 0),
            "requests_num": stats.get("requests_num", 0),
            "requests_errors": stats.get("requests_errors", 0),
            "requests_queued": stats.get("requests_queued", 0),
            "connections_lost": stats.get("connections_lost", 0),
        }
    except Exception as exc:
        return {"enabled": True, "error": str(exc)}


def _bg(fn, *args, **kwargs):
    """Fire-and-forget DB write. Returns immediately; logs on submit failure."""
    try:
        _bg_writer.submit(fn, *args, **kwargs)
    except Exception:
        logger.exception("Failed to schedule background DB write")


def _direct_connect():
    """Open a fresh psycopg connection bypassing the pool.

    Used by fire-and-forget writes (telemetry, cache, feedback) so the pool
    stays free for the user-facing read path (cache lookups, rate-limit,
    budget). Slower per write (~50ms) but never blocks and never starves.
    Returns None if DATABASE_URL isn't set.
    """
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return None
    try:
        return psycopg.connect(dsn, **connect_kwargs(autocommit=True))
    except Exception:
        logger.exception("Failed to open direct DB connection")
        return None


def _new_pool() -> ConnectionPool:
    """Build a ConnectionPool for this process. Never call at import time."""
    dsn = os.getenv("DATABASE_URL")
    # Render Postgres basic_256mb allows max_connections=103. Each gunicorn
    # sync worker keeps its own pool. Default max_size=4 stays well under
    # that cap and leaves room for _direct_connect sockets.
    # max_idle=60 / max_lifetime=300 recycle idle sockets.
    # check=ConnectionPool.check_connection (psycopg_pool 3.2.3) drops a
    # dead checkout before the caller sees it.
    # reconnect_timeout=2: fail fast on dead connections instead of
    # piling up reconnect attempts that each take 10s.
    return ConnectionPool(
        dsn,
        min_size=1,
        max_size=pool_max_size(),
        timeout=_POOL_TIMEOUT_S,
        max_idle=_POOL_MAX_IDLE_S,
        max_lifetime=_POOL_MAX_LIFETIME_S,
        kwargs=connect_kwargs(autocommit=True),
        check=_POOL_CHECK,
        reconnect_timeout=2,
    )


def _get_pool() -> ConnectionPool | None:
    """Return this process's pool, creating it on first use.

    gunicorn can import the app in the master and then fork. The child inherits
    the parent's ConnectionPool object, but not its background threads. Using
    that pool, or calling close() on it, can hang or time out forever. Drop the
    inherited reference without close() and open a fresh pool for this PID.
    """
    global _pool, _pool_pid
    pid = os.getpid()
    with _pool_lock:
        if _pool is not None and _pool_pid is not None and _pool_pid != pid:
            logger.info("Discarding inherited DB pool after fork for pid %s", pid)
            _pool = None
            _pool_pid = None
        if _pool is not None:
            if _pool_pid is None:
                # Tests inject a pool without a PID. Adopt it for this process.
                _pool_pid = pid
            return _pool
        if not _db_ready:
            return None
        if not os.getenv("DATABASE_URL"):
            return None
        _pool = _new_pool()
        _pool_pid = pid
        logger.info("Initialized DB connection pool for pid %s", pid)
        return _pool


def close_pool() -> None:
    """Close the pool owned by this process and clear PID tracking."""
    global _pool, _pool_pid
    with _pool_lock:
        pool = _pool
        owner = _pool_pid
        _pool = None
        _pool_pid = None
    if pool is None:
        return
    if owner is not None and owner != os.getpid():
        # Inherited pool: background threads are dead, so close() can hang.
        return
    try:
        pool.close()
    except Exception:
        logger.exception("Failed to close DB pool")


def get_connection(timeout: float = _POOL_TIMEOUT_S):
    """Checkout from the fork-safe pool. Raises if the database is not configured."""
    pool = _get_pool()
    if pool is None:
        raise RuntimeError("DB not configured")
    return pool.connection(timeout=timeout)


SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
  id         SERIAL PRIMARY KEY,
  question   TEXT NOT NULL,
  rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
  comment    TEXT,
  ip_address TEXT,
  city       TEXT,
  region     TEXT,
  country    TEXT,
  user_agent TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_calls (
  id             SERIAL PRIMARY KEY,
  endpoint       TEXT NOT NULL,
  question       TEXT NOT NULL,
  model          TEXT NOT NULL,
  input_tokens   INTEGER NOT NULL DEFAULT 0,
  output_tokens  INTEGER NOT NULL DEFAULT 0,
  input_chars    INTEGER NOT NULL DEFAULT 0,
  output_chars   INTEGER NOT NULL DEFAULT 0,
  cost_usd       NUMERIC(10, 6) NOT NULL DEFAULT 0,
  duration_ms    INTEGER NOT NULL DEFAULT 0,
  success        BOOLEAN NOT NULL,
  error          TEXT,
  ip_address     TEXT,
  ip_hash        TEXT,
  city           TEXT,
  region         TEXT,
  country        TEXT,
  user_agent     TEXT,
  lesson         JSONB,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS api_calls_created_at_idx ON api_calls (created_at DESC);
CREATE INDEX IF NOT EXISTS api_calls_ip_created_idx  ON api_calls (ip_address, created_at DESC);

CREATE TABLE IF NOT EXISTS cached_lessons (
  question_hash TEXT PRIMARY KEY,
  question      TEXT NOT NULL,
  lesson        JSONB NOT NULL,
  hit_count     INTEGER NOT NULL DEFAULT 0,
  last_hit_at   TIMESTAMPTZ,
  pinned        BOOLEAN NOT NULL DEFAULT false,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE cached_lessons ADD COLUMN IF NOT EXISTS pinned BOOLEAN NOT NULL DEFAULT false;

-- Idempotent column adds for pre-existing tables
ALTER TABLE feedback  ADD COLUMN IF NOT EXISTS ip_address TEXT;
ALTER TABLE feedback  ADD COLUMN IF NOT EXISTS city       TEXT;
ALTER TABLE feedback  ADD COLUMN IF NOT EXISTS region     TEXT;
ALTER TABLE feedback  ADD COLUMN IF NOT EXISTS country    TEXT;
ALTER TABLE feedback  ADD COLUMN IF NOT EXISTS user_agent TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS ip_address TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS ip_hash    TEXT;
CREATE INDEX IF NOT EXISTS api_calls_ip_hash_created_idx
  ON api_calls (ip_hash, created_at) WHERE ip_hash IS NOT NULL;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS city       TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS region     TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS country    TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS user_agent TEXT;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS lesson       JSONB;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS input_chars  INTEGER NOT NULL DEFAULT 0;
ALTER TABLE api_calls ADD COLUMN IF NOT EXISTS output_chars INTEGER NOT NULL DEFAULT 0;
ALTER TABLE cached_lessons ADD COLUMN IF NOT EXISTS share_slug TEXT UNIQUE;
CREATE INDEX IF NOT EXISTS cached_lessons_slug_idx ON cached_lessons (share_slug);

CREATE TABLE IF NOT EXISTS published_lessons (
  slug TEXT PRIMARY KEY,
  source_question_hash TEXT NOT NULL,
  question TEXT NOT NULL,
  title TEXT NOT NULL,
  summary TEXT NOT NULL,
  category TEXT NOT NULL,
  sort_order INTEGER NOT NULL DEFAULT 0,
  featured_rank INTEGER,
  cover_slide_index INTEGER NOT NULL DEFAULT 0,
  lesson JSONB NOT NULL,
  thumbnail BYTEA NOT NULL,
  thumbnail_mime TEXT NOT NULL,
  published_at TIMESTAMPTZ,
  approved_for_publish BOOLEAN NOT NULL DEFAULT false,
  active BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS published_lessons_active_order_idx
  ON published_lessons (sort_order, slug) WHERE active = true;
ALTER TABLE published_lessons ADD COLUMN IF NOT EXISTS cover_slide_index INTEGER NOT NULL DEFAULT 0;
ALTER TABLE published_lessons ADD COLUMN IF NOT EXISTS approved_for_publish BOOLEAN NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS published_lesson_audio (
  slug TEXT NOT NULL REFERENCES published_lessons(slug) ON DELETE CASCADE,
  slide_index INTEGER NOT NULL,
  mp3 BYTEA NOT NULL,
  model TEXT NOT NULL,
  voice TEXT NOT NULL,
  source_text_hash TEXT NOT NULL,
  PRIMARY KEY (slug, slide_index)
);
CREATE TABLE IF NOT EXISTS askers (
  email               TEXT PRIMARY KEY,
  subscription_status TEXT NOT NULL DEFAULT 'none',
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_question_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE askers ADD COLUMN IF NOT EXISTS consented_at TIMESTAMPTZ;
ALTER TABLE feedback ALTER COLUMN rating DROP NOT NULL;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS stripe_customer_id TEXT;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS verified_at TIMESTAMPTZ;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS trial_started_at TIMESTAMPTZ;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS waitlist_choice TEXT;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS bonus_lessons INTEGER NOT NULL DEFAULT 0;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS more_requested_at TIMESTAMPTZ;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS waitlist_at TIMESTAMPTZ;
ALTER TABLE asker_questions ADD COLUMN IF NOT EXISTS generated BOOLEAN NOT NULL DEFAULT true;
CREATE TABLE IF NOT EXISTS tts_audio (
  text_hash  TEXT PRIMARY KEY,
  audio      BYTEA NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS email_codes (
  email        TEXT PRIMARY KEY,
  code_hash    TEXT NOT NULL,
  expires_at   TIMESTAMPTZ NOT NULL,
  attempts     INTEGER NOT NULL DEFAULT 0,
  sends        INTEGER NOT NULL DEFAULT 1,
  window_start TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE askers ADD COLUMN IF NOT EXISTS stripe_subscription_id TEXT;
ALTER TABLE askers ADD COLUMN IF NOT EXISTS subscription_updated_at TIMESTAMPTZ;
ALTER TABLE feedback ADD COLUMN IF NOT EXISTS client_id TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS feedback_client_id_idx ON feedback (client_id);
CREATE TABLE IF NOT EXISTS asker_questions (
  email         TEXT NOT NULL REFERENCES askers(email) ON DELETE CASCADE,
  question_hash TEXT NOT NULL,
  question      TEXT NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (email, question_hash)
);
ALTER TABLE asker_questions ADD COLUMN IF NOT EXISTS ip_hash TEXT;
CREATE INDEX IF NOT EXISTS asker_questions_ip_hash_idx ON asker_questions (ip_hash);
"""


def owl_builders_migration_sql() -> str:
    """Game tables. Pending legal review; applied only while the feature flag is on."""
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "migrations",
        "owl_builders_level1.sql",
    )
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _owl_builders_flag_on() -> bool:
    return os.getenv("OWL_BUILDERS_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


# Serializes concurrent boots that actually need DDL. Not a secret.
OWL_BUILDERS_MIGRATION_LOCK = 814201001
OWL_BUILDERS_SCHEMA_VERSION = 1
OWL_BUILDERS_RETRY_S = 300
_owl_retry_started = False


def owl_builders_background_enabled() -> bool:
    """Background retry and retention. Set OWL_BUILDERS_BACKGROUND=0 to keep them off."""
    raw = os.getenv("OWL_BUILDERS_BACKGROUND", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _owl_builders_schema_is_current(cur) -> bool:
    """Read-only. A current schema means this boot must not take DDL locks."""
    cur.execute("SELECT to_regclass('public.owl_builders_schema_version')")
    if cur.fetchone()[0] is None:
        return False
    cur.execute(
        "SELECT version FROM owl_builders_schema_version WHERE id = 1",
    )
    row = cur.fetchone()
    # >= so a database written by newer code still counts as current after a rollback.
    return row is not None and int(row[0]) >= OWL_BUILDERS_SCHEMA_VERSION


def apply_owl_builders_migration(conn) -> bool:
    """Apply game tables only when the schema version is behind.

    Returns True if DDL ran, False if the schema was already current.
    A current schema returns before the advisory lock and before any DDL.
    lock_timeout is 2s and statement_timeout is 10s, and they apply only when
    setup is still required. A failure must not discard the lesson pool.
    """
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SET LOCAL lock_timeout = '2s'")
            cur.execute("SET LOCAL statement_timeout = '10s'")
            if _owl_builders_schema_is_current(cur):
                return False
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (OWL_BUILDERS_MIGRATION_LOCK,),
            )
            if _owl_builders_schema_is_current(cur):
                return False
            cur.execute(owl_builders_migration_sql())
            return True


def init_db() -> bool:
    """Ensure schema exists. Returns True if DB is available.

    Uses a direct connection so gunicorn's master process never opens a
    ConnectionPool before fork(). The pool is created lazily in each worker.
    """
    global _pool, _pool_pid, _db_ready
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        logger.warning("DATABASE_URL not set — DB storage disabled")
        _db_ready = False
        return False
    conn = _direct_connect()
    if conn is None:
        logger.error("DB init failed")
        _db_ready = False
        _pool = None
        _pool_pid = None
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        logger.info("DB ready (feedback + api_calls)")
    except Exception:
        logger.exception("DB init failed")
        _db_ready = False
        _pool = None
        _pool_pid = None
        try:
            conn.close()
        except Exception:
            pass
        return False
    _db_ready = True
    # Schema setup must not open a ConnectionPool. Workers create it on first use.
    _pool = None
    _pool_pid = None
    _refresh_placeholder_summaries(conn)
    # Game tables are a separate transaction. A failure leaves lesson traffic
    # available and the game routes answer 503 until a later boot succeeds.
    if _owl_builders_flag_on():
        _apply_owl_builders_migration_safely(conn)
    try:
        conn.close()
    except Exception:
        pass
    return True


def retry_owl_builders_migration() -> bool:
    """One setup attempt. True when the game schema is ready afterward.

    Does not clear the lesson pool. Safe to call from the background retry.
    """
    from lesson_platform import owl_builders_store as game_store
    pool = _get_pool()
    if pool is None:
        return False
    try:
        with pool.connection(timeout=_POOL_TIMEOUT_S) as conn:
            apply_owl_builders_migration(conn)
    except Exception as exc:
        logger.error("owl builders migration failed: %s", type(exc).__name__)
        game_store.mark_app_schema_ready(False)
        return False
    game_store.mark_app_schema_ready(True)
    return True


def _schedule_owl_builders_migration_retry() -> None:
    """Retry about every 5 minutes until setup succeeds. Does not block boot."""
    global _owl_retry_started
    if not owl_builders_background_enabled() or _owl_retry_started:
        return
    _owl_retry_started = True

    def loop() -> None:
        from lesson_platform import owl_builders_store as game_store
        while not game_store.app_schema_ready():
            time.sleep(OWL_BUILDERS_RETRY_S)
            if not enabled() or game_store.app_schema_ready():
                return
            if retry_owl_builders_migration():
                return

    threading.Thread(target=loop, name="owl-builders-schema", daemon=True).start()


def _apply_owl_builders_migration_on_conn(conn) -> bool:
    """Apply game tables on an existing connection. Never opens the lesson pool."""
    from lesson_platform import owl_builders_store as game_store
    try:
        apply_owl_builders_migration(conn)
    except Exception as exc:
        logger.error("owl builders migration failed: %s", type(exc).__name__)
        game_store.mark_app_schema_ready(False)
        return False
    game_store.mark_app_schema_ready(True)
    return True


def _apply_owl_builders_migration_safely(conn=None) -> None:
    """Run the game migration. Never clears _pool. Retries in the background on failure."""
    if conn is not None:
        if _apply_owl_builders_migration_on_conn(conn):
            return
        _schedule_owl_builders_migration_retry()
        return
    if retry_owl_builders_migration():
        return
    _schedule_owl_builders_migration_retry()


def _refresh_placeholder_summaries(conn=None) -> None:
    """Replace leftover placeholder summaries. A failure leaves the database up.

    Runs in its own transaction so a lock or a timeout cannot roll back schema
    init or mark the worker's database as unavailable. The log line is only
    the exception type.
    """
    try:
        from lesson_platform.site_copy import apply_placeholder_summaries

        def _run(active) -> int:
            with active.transaction():
                with active.cursor() as cur:
                    cur.execute("SET LOCAL statement_timeout = '5s'")
                    cur.execute("SET LOCAL lock_timeout = '2s'")
                    return apply_placeholder_summaries(cur)

        if conn is None:
            with get_connection(timeout=_POOL_TIMEOUT_S) as active:
                updated = _run(active)
        else:
            # Direct init connection stays open for the rest of init_db.
            updated = _run(conn)
        if updated:
            logger.info("Updated %s placeholder lesson descriptions", updated)
    except Exception as exc:
        logger.error(
            "Placeholder lesson descriptions were not updated: %s",
            type(exc).__name__,
        )


def enabled() -> bool:
    return _db_ready or _pool is not None


def ping(timeout: float = _HEALTH_TIMEOUT_S) -> bool:
    """Checkout one pooled connection and verify it. False on any failure.

    The timeout stays short so /healthz cannot hang a Render health check.
    Failures log only the exception type.
    """
    pool = _get_pool()
    if pool is None:
        return False
    try:
        with pool.connection(timeout=timeout) as conn:
            _POOL_CHECK(conn)
        return True
    except Exception as exc:
        logger.error("DB health check failed: %s", type(exc).__name__)
        return False


def admin_connection():
    """Pool checkout for admin routes. Queues up to 30s instead of failing at 5s."""
    return get_connection(timeout=_ADMIN_POOL_TIMEOUT_S)


def _do_save_feedback(params: tuple) -> None:
    # One entry per lesson visit: a thumb and a later comment update the same row.
    sql = """
        INSERT INTO feedback
          (question, rating, comment, ip_address, country, user_agent, client_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (client_id) DO UPDATE SET
          rating  = COALESCE(EXCLUDED.rating, feedback.rating),
          comment = COALESCE(EXCLUDED.comment, feedback.comment)
    """
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(sql, params)
        _record_write_success("save_feedback")
    except Exception as exc:
        logger.exception("Failed to save feedback")
        _record_write_failure("save_feedback", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def save_feedback(
    question: str,
    rating: str | None,
    comment: str | None,
    *,
    client_id: str | None = None,
    ip_address: str | None = None,
    country: str | None = None,
    user_agent: str | None = None,
) -> None:
    if not enabled():
        raise RuntimeError("DB not configured")
    if rating not in ("up", "down", None):
        raise ValueError("rating must be 'up', 'down' or None")
    if rating is None and not comment:
        raise ValueError("a rating or a comment is required")
    params = (
        question[:500],
        rating,
        (comment or "")[:2000] or None,
        None,  # IP addresses are never stored.
        (country or "")[:128] or None,
        (user_agent or "")[:500] or None,
        client_id,
    )
    _bg(_do_save_feedback, params)


def _do_record_api_call(params: tuple) -> None:
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO api_calls
                  (endpoint, question, model, input_tokens, output_tokens,
                   input_chars, output_chars, cost_usd, duration_ms, success, error,
                   ip_address, ip_hash, country, user_agent, lesson)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                params,
            )
        _record_write_success("record_api_call")
    except Exception as exc:
        logger.exception("Failed to record api_call")
        _record_write_failure("record_api_call", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def record_api_call(
    *,
    endpoint: str,
    question: str,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    input_chars: int = 0,
    output_chars: int = 0,
    cost_usd: float = 0.0,
    duration_ms: int = 0,
    success: bool,
    error: str | None = None,
    ip_address: str | None = None,
    ip_hash: str | None = None,
    country: str | None = None,
    user_agent: str | None = None,
    lesson: dict[str, Any] | None = None,
) -> None:
    """Telemetry write — non-blocking. Submits to the background executor and
    returns immediately so lesson generation is never delayed by DB latency."""
    if not enabled():
        return
    # Strip image_data_url before storing — base64 images are ~1MB each and
    # can be regenerated from Flux. Storing them blocks the connection for
    # several seconds and exhausts the pool under concurrent load.
    lesson_slim = None
    if lesson is not None:
        lesson_slim = {
            **lesson,
            "slides": [
                {k: v for k, v in s.items() if k != "image_data_url"}
                for s in lesson.get("slides", [])
            ],
        }
    params = (
        endpoint[:100],
        question[:500],
        model[:100],
        input_tokens,
        output_tokens,
        input_chars,
        output_chars,
        cost_usd,
        duration_ms,
        success,
        (error or "")[:1000] or None,
        None,  # IP addresses are never stored.
        (ip_hash or "")[:128] or None,  # Same network code as the free-lesson cap. Not the raw address.
        (country or "")[:128] or None,
        (user_agent or "")[:500] or None,
        Jsonb(lesson_slim) if lesson_slim is not None else None,
    )
    _bg(_do_record_api_call, params)


def _normalize_question(q: str) -> str:
    q = q.lower().strip()
    q = re.sub(r"[^\w\s]", "", q)
    q = re.sub(r"\s+", " ", q)
    return q


def question_hash(question: str) -> str:
    return hashlib.sha256(_normalize_question(question).encode("utf-8")).hexdigest()


def get_cached_lesson(question: str, ttl_days: int = 30) -> dict[str, Any] | None:
    """Return cached lesson if it exists and hasn't expired.

    Pinned lessons (thumbs-up feedback) ignore TTL and never expire.
    ttl_days=0 disables expiry entirely.
    """
    qhash = question_hash(question)
    conn = _direct_connect()
    if conn is None:
        return None
    try:
        with conn, conn.cursor() as cur:
            if ttl_days > 0:
                cur.execute(
                    """
                    SELECT lesson FROM cached_lessons
                    WHERE question_hash = %s
                      AND (pinned = true OR created_at > NOW() - INTERVAL '1 day' * %s)
                    """,
                    (qhash, ttl_days),
                )
            else:
                cur.execute(
                    "SELECT lesson FROM cached_lessons WHERE question_hash = %s",
                    (qhash,),
                )
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute(
                """
                UPDATE cached_lessons
                SET hit_count = hit_count + 1, last_hit_at = NOW()
                WHERE question_hash = %s
                """,
                (qhash,),
            )
            return row[0]
    except Exception:
        logger.exception("Cache read failed — skipping")
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _do_pin_cached_lesson(qhash: str) -> None:
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE cached_lessons SET pinned = true WHERE question_hash = %s",
                (qhash,),
            )
        _record_write_success("pin_cached_lesson")
    except Exception as exc:
        logger.exception("Pin cached lesson failed — skipping")
        _record_write_failure("pin_cached_lesson", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def pin_cached_lesson(question: str) -> None:
    """Mark a cached lesson as pinned (thumbs-up). Fire-and-forget."""
    if not enabled():
        return
    _bg(_do_pin_cached_lesson, question_hash(question))


def get_lesson_from_calls(question: str) -> dict[str, Any] | None:
    """Return the most recent successfully-generated lesson for this question from api_calls."""
    conn = _direct_connect()
    if conn is None:
        return None
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT lesson FROM api_calls
                WHERE question = %s AND lesson IS NOT NULL AND success = true
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (question[:500],),
            )
            row = cur.fetchone()
            return row[0] if row else None
    except Exception:
        logger.exception("get_lesson_from_calls failed — skipping")
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _do_delete_cached_lesson(qhash: str, label: str) -> None:
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM cached_lessons WHERE question_hash = %s",
                (qhash,),
            )
        logger.info("Deleted stale cache entry for: %s", label)
        _record_write_success("delete_cached_lesson")
    except Exception as exc:
        logger.exception("Cache delete failed — skipping")
        _record_write_failure("delete_cached_lesson", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def delete_cached_lesson(question: str) -> None:
    """Remove a cached lesson so it will be regenerated on next request. Fire-and-forget."""
    if not enabled():
        return
    _bg(_do_delete_cached_lesson, question_hash(question), question[:80])


def _do_save_cached_lesson(qhash: str, question: str, lesson: dict[str, Any]) -> None:
    lesson_slim = lesson
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO cached_lessons (question_hash, question, lesson)
                VALUES (%s, %s, %s)
                ON CONFLICT (question_hash) DO UPDATE
                  SET lesson = EXCLUDED.lesson
                """,
                (qhash, question, Jsonb(lesson_slim)),
            )
        _record_write_success("save_cached_lesson")
    except Exception as exc:
        logger.exception("Cache write failed — skipping")
        _record_write_failure("save_cached_lesson", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def cached_lesson_exists(question: str) -> bool:
    """Cheap check: is there already a saved lesson for this question? False when unsure."""
    if not enabled():
        return False
    try:
        with get_connection(timeout=_POOL_TIMEOUT_S) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cached_lessons WHERE question_hash = %s", (question_hash(question),))
            return cur.fetchone() is not None
    except Exception:
        logger.exception("Saved-lesson check failed")
        return False


def get_saved_tts(text_hash: str) -> bytes | None:
    """A previously made narration clip, so replays never pay for voice again."""
    if not enabled():
        return None
    try:
        with get_connection(timeout=_POOL_TIMEOUT_S) as conn, conn.cursor() as cur:
            cur.execute("SELECT audio FROM tts_audio WHERE text_hash = %s", (text_hash,))
            row = cur.fetchone()
            return bytes(row[0]) if row else None
    except Exception:
        logger.exception("Saved voice lookup failed")
        return None


def _do_save_tts(text_hash: str, audio: bytes) -> None:
    conn = _direct_connect()
    if conn is None:
        return
    try:
        with conn, conn.cursor() as cur:
            cur.execute("INSERT INTO tts_audio (text_hash, audio) VALUES (%s, %s) ON CONFLICT (text_hash) DO NOTHING",
                        (text_hash, audio))
        _record_write_success("save_tts")
    except Exception as exc:
        logger.exception("Saving voice failed — skipping")
        _record_write_failure("save_tts", exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def save_tts(text_hash: str, audio: bytes) -> None:
    if not enabled():
        return
    _bg(_do_save_tts, text_hash, audio)


def save_cached_lesson(question: str, lesson: dict[str, Any]) -> None:
    """Insert a lesson into the cache. Fire-and-forget so the request thread is not delayed."""
    if not enabled():
        return
    _bg(_do_save_cached_lesson, question_hash(question), question[:500], lesson)


def create_share_link(question: str, slug: str, lesson: dict[str, Any] | None = None) -> bool:
    """Assign a share slug to a cached lesson and pin it.

    If `lesson` is provided and the row doesn't exist yet, inserts it first.
    Returns True on success.
    """
    qhash = question_hash(question)
    conn = _direct_connect()
    if conn is None:
        return False
    try:
        with conn, conn.cursor() as cur:
            if lesson is not None:
                cur.execute(
                    """
                    INSERT INTO cached_lessons (question_hash, question, lesson, share_slug, pinned)
                    VALUES (%s, %s, %s, %s, true)
                    ON CONFLICT (question_hash) DO UPDATE
                      SET share_slug = EXCLUDED.share_slug, pinned = true
                    """,
                    (qhash, question[:500], Jsonb(lesson), slug),
                )
            else:
                cur.execute(
                    """
                    UPDATE cached_lessons
                    SET share_slug = %s, pinned = true
                    WHERE question_hash = %s
                    """,
                    (slug, qhash),
                )
            return lesson is not None or cur.rowcount > 0
    except Exception:
        logger.exception("create_share_link failed")
        return False
    finally:
        try:
            conn.close()
        except Exception:
            pass


def get_lesson_by_slug(slug: str) -> dict[str, Any] | None:
    """Return the cached lesson for a share slug, or None if not found."""
    conn = _direct_connect()
    if conn is None:
        return None
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT lesson, question FROM cached_lessons WHERE share_slug = %s",
                (slug,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            lesson, question = row
            lesson["_share_question"] = question
            cur.execute(
                "UPDATE cached_lessons SET hit_count = hit_count + 1, last_hit_at = NOW() WHERE share_slug = %s",
                (slug,),
            )
            return lesson
    except Exception:
        logger.exception("get_lesson_by_slug failed")
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


# Cache the budget total in-process. Recomputing on every TTS call exhausts
# the pool during lesson playback (4 slides × N users × prefetch).
_BUDGET_CACHE_TTL_S = 300.0
_budget_cache: tuple[float, float] | None = None  # (timestamp, value)


def today_spend_usd() -> float:
    """Sum of cost_usd across all api_calls in the last 24h. Cached for 60s.

    Returns 0.0 on failure or when DB unavailable. The cache is fine because
    daily budget enforcement only needs to be approximately correct.
    """
    global _budget_cache
    now = time.time()
    if _budget_cache is not None and now - _budget_cache[0] < _BUDGET_CACHE_TTL_S:
        return _budget_cache[1]
    conn = _direct_connect()
    if conn is None:
        return 0.0
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM api_calls
                WHERE created_at > NOW() - INTERVAL '1 day'
                """
            )
            row = cur.fetchone()
            value = float(row[0]) if row and row[0] is not None else 0.0
            _budget_cache = (now, value)
            return value
    except Exception:
        logger.exception("Budget query failed — skipping")
        return _budget_cache[1] if _budget_cache is not None else 0.0
    finally:
        try:
            conn.close()
        except Exception:
            pass


# Hourly network-code cache: avoids a DB hit on every lesson request.
# Key: (ip_hash, endpoints_tuple). Value: (timestamp, count). The raw address is not a key.
_IP_RATE_CACHE: dict[tuple, tuple[float, int]] = {}
_IP_RATE_CACHE_TTL_S = 30.0


def ip_calls_last_hour(ip_hash: str | None, endpoints: tuple[str, ...]) -> int:
    """Count api_calls for this network code in the last hour. 0 on failure.

    ``ip_hash`` is the same HMAC as the free-lesson cap. A null code, including
    legacy rows that only have an address, does not match. A saved-lesson hit is
    a successful row with no lesson JSON, so it is not counted. A failed call is.
    The purge keeps the code for at least an hour, so rows from this window are
    still present.
    """
    if not ip_hash:
        return 0
    cache_key = (ip_hash, endpoints)
    now = time.time()
    cached = _IP_RATE_CACHE.get(cache_key)
    if cached is not None and now - cached[0] < _IP_RATE_CACHE_TTL_S:
        return cached[1]
    conn = _direct_connect()
    if conn is None:
        return 0
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM api_calls
                WHERE ip_hash = %s
                  AND ip_hash IS NOT NULL
                  AND endpoint = ANY(%s)
                  AND (lesson IS NOT NULL OR success = false)
                  AND created_at > NOW() - INTERVAL '1 hour'
                """,
                (ip_hash, list(endpoints)),
            )
            row = cur.fetchone()
            count = int(row[0]) if row else 0
            _IP_RATE_CACHE[cache_key] = (now, count)
            return count
    except Exception:
        logger.exception("IP rate-limit query failed — skipping")
        return cached[1] if cached is not None else 0
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Admin dashboard queries — read-only, fail-safe (return empty/zero on error)
# ---------------------------------------------------------------------------
# All admin queries reuse the existing api_calls table. Cost is grouped by
# `endpoint` to attribute spend to Claude / Flux / TTS / cache.
_LESSON_GEN_ENDPOINTS = ("/lesson", "/api/lesson")
_FLUX_ENDPOINT = "/internal/flux"
_TTS_ENDPOINT = "/api/tts"

# All admin date buckets are computed in this timezone. Default America/New_York
# (Eastern Time, handles EST/EDT automatically). Override via ADMIN_TZ env var
# with any IANA timezone name (e.g. "America/New_York", "Asia/Kolkata", "UTC").
ADMIN_TZ = os.getenv("ADMIN_TZ", "America/New_York")
_LOCAL_DATE_SQL = f"DATE(created_at AT TIME ZONE '{ADMIN_TZ}')"
_LOCAL_HOUR_SQL = f"EXTRACT(HOUR FROM created_at AT TIME ZONE '{ADMIN_TZ}')::int"

# Comma-separated IPs or IPv6 prefixes to exclude from all admin analytics.
# Full IPs:    ADMIN_IPS=1.2.3.4,2a02:26f7:1234:5678::1
# Prefixes:    ADMIN_IPS=2a02:26f7:1234:   (trailing colon = prefix match)
_raw_admin_ips = [ip.strip() for ip in os.getenv("ADMIN_IPS", "").split(",") if ip.strip()]
ADMIN_IPS: list[str] = [ip for ip in _raw_admin_ips if not ip.endswith(":")]
ADMIN_IP_PREFIXES: list[str] = [ip for ip in _raw_admin_ips if ip.endswith(":")]

def today_start_local() -> datetime:
    """Return the timezone-aware datetime at midnight ADMIN_TZ today.

    Computed in Python and passed as a SQL parameter so we don't rely on
    Postgres timezone arithmetic for the day boundary. Comparable directly
    to `timestamptz` columns.
    """
    if ZoneInfo is not None:
        try:
            tz = ZoneInfo(ADMIN_TZ)
            now = datetime.now(tz)
            return now.replace(hour=0, minute=0, second=0, microsecond=0)
        except Exception:
            logger.warning("ADMIN_TZ %r not found — falling back to UTC", ADMIN_TZ)
    # Last-resort fallback: UTC midnight, with explicit UTC offset.
    from datetime import timezone as _tz
    return datetime.now(_tz.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def _safe_query(default, fn):
    """Run an admin read query via direct connection (bypasses pool).

    Admin queries are infrequent and read-only — using a dedicated connection
    avoids the pool-starvation issues we hit with stale Render Postgres sockets.
    """
    conn = _direct_connect()
    if conn is None:
        return default
    try:
        with conn, conn.cursor() as cur:
            return fn(cur)
    except Exception:
        logger.exception("Admin query failed — returning default")
        return default
    finally:
        try:
            conn.close()
        except Exception:
            pass


# A "real lesson" = a successful generation that stored lesson JSON.
# A saved-lesson hit is success with lesson NULL. Its model is the lesson's own
# model name, not a separate cache label.
_REAL_LESSON_FILTER = "success = true AND endpoint = ANY(%s) AND lesson IS NOT NULL"

_ADMIN_DEFAULTS = {
    "overview": {
        "total_lessons": 0, "lessons_today": 0, "unique_ips_today": 0,
        "cost_today": 0.0, "cost_all_time": 0.0, "avg_cost_per_lesson": 0.0,
        "avg_claude_ms": 0, "avg_flux_ms": 0, "avg_gen_ms": 0,
        "errors_today": 0, "errors_today_total": 0, "today_start_iso": "",
    },
    "lessons_by_day": [],
    "lessons_by_hour": [{"hour": h, "count": 0} for h in range(24)],
    "device_split": {"mobile": 0, "desktop": 0},
    "top_questions": [],
    "cost_by_day": [],
    "cost_by_provider": [],
    "recent_lessons": [],
    "perf_by_day": [],
    "slowest_lessons": [],
    "recent_errors": [],
    "lessons_by_country": [],
    "feedback": {"total": 0, "up": 0, "down": 0, "comments": 0, "last_30d": 0, "rows": [], "available": False},
    "askers": {"total": 0, "new_today": 0, "new_7d": 0, "subscribed": 0, "on_free_month": 0, "waitlist": {"subscribe": 0, "browsing": 0, "price": 0}, "more_requests": 0, "at_limit": 0,
               "questions": 0, "rows": [], "available": False},
}

# Askers who have used this many questions see the subscription message.
ASKER_FREE_QUESTIONS = 3
_ACTIVE_SUBSCRIPTIONS = ["active", "trialing"]


def _local_days(days: int) -> list[str]:
    """The last `days` calendar dates in ADMIN_TZ, oldest first, as YYYY-MM-DD."""
    today = today_start_local().date()
    return [str(today - timedelta(days=offset)) for offset in range(days - 1, -1, -1)]


def _fill_days(rows: list[dict[str, Any]], days: int, empty: dict[str, Any]) -> list[dict[str, Any]]:
    """Charts should show quiet days as zero instead of skipping them."""
    by_date = {r["date"]: r for r in rows}
    return [by_date.get(day, {"date": day, **empty}) for day in _local_days(days)]


def _admin_askers(cur, today_start: datetime, limit: int) -> dict[str, Any]:
    cur.execute("""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE created_at >= %s),
               COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '7 days'),
               COUNT(*) FILTER (WHERE subscription_status = ANY(%s))
        FROM askers
    """, (today_start, _ACTIVE_SUBSCRIPTIONS))
    total, new_today, new_7d, subscribed = (int(v or 0) for v in cur.fetchone())
    cur.execute("""
        SELECT COUNT(*) FROM askers
        WHERE trial_started_at > NOW() - INTERVAL '30 days' AND NOT (subscription_status = ANY(%s))
    """, (_ACTIVE_SUBSCRIPTIONS,))
    on_free_month = int(cur.fetchone()[0] or 0)
    cur.execute("SELECT waitlist_choice, COUNT(*) FROM askers WHERE waitlist_choice IS NOT NULL GROUP BY 1")
    waitlist = {"subscribe": 0, "browsing": 0, "price": 0}
    waitlist.update({choice: int(n) for choice, n in cur.fetchall()})
    cur.execute(f"""
        SELECT a.email,
               to_char(a.created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
               to_char(a.last_question_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
               a.subscription_status,
               COUNT(q.question_hash),
               a.waitlist_choice,
               a.bonus_lessons,
               to_char(a.more_requested_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI')
        FROM askers a
        LEFT JOIN asker_questions q ON q.email = a.email
        GROUP BY a.email, a.created_at, a.last_question_at, a.subscription_status, a.waitlist_choice, a.bonus_lessons, a.more_requested_at
        ORDER BY (a.more_requested_at IS NULL), a.last_question_at DESC
    """)
    rows, at_limit, questions = [], 0, 0
    more_requests = 0
    for email, first_seen, last_question, status, asked, choice, bonus, requested in cur.fetchall():
        more_requests += 1 if requested else 0
        free_limit = ASKER_FREE_QUESTIONS + int(bonus or 0)
        asked = int(asked or 0)
        questions += asked
        is_subscribed = status in _ACTIVE_SUBSCRIPTIONS
        if not is_subscribed and asked >= free_limit:
            at_limit += 1
        rows.append({"email": email, "first_seen": first_seen, "last_question": last_question,
                     "questions": asked, "status": status, "waitlist": choice,
                     "bonus": int(bonus or 0), "requested_more": requested,
                     "free_left": None if is_subscribed else max(free_limit - asked, 0)})
    return {"total": total, "new_today": new_today, "new_7d": new_7d, "subscribed": subscribed,
            "on_free_month": on_free_month, "waitlist": waitlist, "more_requests": more_requests, "at_limit": at_limit, "questions": questions, "rows": rows[:limit],
            "available": True}


def _admin_feedback(cur, limit: int) -> dict[str, Any]:
    cur.execute("""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE rating = 'up'),
               COUNT(*) FILTER (WHERE rating = 'down'),
               COUNT(comment),
               COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '30 days')
        FROM feedback
    """)
    total, up, down, comments, last_30d = (int(v or 0) for v in cur.fetchone())
    cur.execute(f"""
        SELECT to_char(created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
               rating, question, comment, country
        FROM feedback
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))
    rows = [{"created_at": r[0], "rating": r[1], "question": r[2], "comment": r[3],
             "place": location_bucket(r[4])} for r in cur.fetchall()]
    return {"total": total, "up": up, "down": down, "comments": comments, "last_30d": last_30d,
            "rows": rows, "available": True}


# Lessons with no place recorded share one chart bucket, drawn after real places.
UNKNOWN_LOCATION = "Unknown"


def location_bucket(value: object) -> str:
    """Label for a stored place. Null, blank, and whitespace-only values are Unknown."""
    if value is None:
        return UNKNOWN_LOCATION
    text = str(value).strip()
    return text or UNKNOWN_LOCATION


def aggregate_lessons_by_location(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Count lessons by country.

    Each row is one lesson, or a group with a ``count``. A missing key, null, or
    blank country is Unknown. Named countries stay in descending count; Unknown
    is last. The counts sum to the number of lessons.
    """
    country_counts: dict[str, int] = {}
    for row in rows:
        if "count" in row and row["count"] is not None:
            count = int(row["count"])
        else:
            count = 1
        country = location_bucket(row.get("country"))
        country_counts[country] = country_counts.get(country, 0) + count

    named_countries = [(name, n) for name, n in country_counts.items() if name != UNKNOWN_LOCATION]
    named_countries.sort(key=lambda item: (-item[1], item[0]))
    lessons_by_country = [{"country": name, "count": n} for name, n in named_countries]
    unknown_countries = country_counts.get(UNKNOWN_LOCATION, 0)
    if unknown_countries:
        lessons_by_country.append({"country": UNKNOWN_LOCATION, "count": unknown_countries})
    return {"lessons_by_country": lessons_by_country}


def _location_filter_clause(column: str, value: str | None) -> tuple[str, list[Any]] | None:
    """Match one country bucket. Unknown also matches null and blank stored countries."""
    if column != "country":
        raise ValueError(column)
    if not value:
        return None
    if value == UNKNOWN_LOCATION:
        return (
            f"COALESCE(NULLIF(BTRIM({column}), ''), %s) = %s",
            [UNKNOWN_LOCATION, UNKNOWN_LOCATION],
        )
    return (f"{column} = %s", [value])


def _admin_location_charts(cur, endpoints: list[str]) -> dict[str, list[dict[str, Any]]]:
    """All-time lesson counts by country, including lessons whose country was never recorded."""
    cur.execute(f"""
        SELECT country, COUNT(*) AS n
        FROM api_calls
        WHERE {_REAL_LESSON_FILTER}
        GROUP BY country
    """, (endpoints,))
    rows = [
        {"country": country, "count": int(count)}
        for country, count in cur.fetchall()
    ]
    return aggregate_lessons_by_location(rows)


def admin_askers_export() -> list[dict[str, Any]]:
    """Every asker for the admin CSV download. Empty when the DB is unavailable."""
    if not enabled():
        return []
    return _safe_query([], lambda cur: _admin_askers(cur, today_start_local(), limit=1_000_000)["rows"])


def admin_load_all(
    *,
    days_lessons: int = 14,
    days_cost: int = 14,
    days_perf: int = 14,
    limit_questions: int = 15,
    limit_recent: int = 50,
    limit_slowest: int = 10,
    limit_errors: int = 30,
    limit_askers: int = 200,
) -> dict[str, Any]:
    """Run every admin dashboard query in one pool checkout — single connection."""
    import copy
    defaults = copy.deepcopy(_ADMIN_DEFAULTS)

    if not enabled():
        return defaults

    endpoints = list(_LESSON_GEN_ENDPOINTS)

    def _run(cur) -> dict[str, Any]:
        today_start = today_start_local()
        logger.info("Admin load_all: today_start=%s (tz=%s)", today_start.isoformat(), ADMIN_TZ)

        # ── Overview ─────────────────────────────────────────────────────────
        cur.execute(f"SELECT COUNT(*) FROM api_calls WHERE {_REAL_LESSON_FILTER}",
                    (endpoints,))
        total_lessons = int(cur.fetchone()[0] or 0)

        cur.execute(f"""
            SELECT COUNT(*) FROM api_calls
            WHERE {_REAL_LESSON_FILTER} AND created_at >= %s
        """, (endpoints, today_start))
        lessons_today = int(cur.fetchone()[0] or 0)

        cur.execute("SELECT COUNT(*) FROM askers WHERE last_question_at >= %s", (today_start,))
        unique_ips_today = int(cur.fetchone()[0] or 0)  # Emails that asked today; no IPs are kept.

        cur.execute("""
            SELECT COALESCE(SUM(cost_usd), 0) FROM api_calls
            WHERE created_at >= %s
        """, (today_start,))
        cost_today = float(cur.fetchone()[0] or 0.0)

        cur.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM api_calls")
        cost_all_time = float(cur.fetchone()[0] or 0.0)

        avg_cost_per_lesson = (cost_all_time / total_lessons) if total_lessons else 0.0

        cur.execute(f"""
            SELECT COALESCE(AVG(duration_ms), 0) FROM api_calls
            WHERE {_REAL_LESSON_FILTER}
        """, (endpoints,))
        avg_claude_ms = float(cur.fetchone()[0] or 0.0)

        cur.execute("""
            SELECT COALESCE(AVG(duration_ms), 0) FROM api_calls
            WHERE endpoint = %s AND success = true
        """, (_FLUX_ENDPOINT,))
        avg_flux_ms = float(cur.fetchone()[0] or 0.0)

        cur.execute("""
            SELECT COUNT(*) FROM api_calls
            WHERE success = false AND endpoint = ANY(%s) AND created_at >= %s
        """, (endpoints, today_start))
        lesson_errors_today = int(cur.fetchone()[0] or 0)

        cur.execute("""
            SELECT COUNT(*) FROM api_calls
            WHERE success = false AND created_at >= %s
        """, (today_start,))
        all_errors_today = int(cur.fetchone()[0] or 0)

        cur.execute("""
            SELECT COUNT(*),
                   COUNT(*) FILTER (WHERE created_at >= %s)
            FROM api_calls
            WHERE success = true AND endpoint = ANY(%s) AND lesson IS NULL
        """, (today_start, endpoints))
        saved_all_time, saved_today = (int(v or 0) for v in cur.fetchone())

        overview = {
            "saved_copies_all_time": saved_all_time,
            "saved_copies_today": saved_today,
            "total_lessons": total_lessons,
            "lessons_today": lessons_today,
            "unique_ips_today": unique_ips_today,
            "cost_today": round(cost_today, 4),
            "cost_all_time": round(cost_all_time, 4),
            "avg_cost_per_lesson": round(avg_cost_per_lesson, 5),
            "avg_claude_ms": int(avg_claude_ms),
            "avg_flux_ms": int(avg_flux_ms),
            "avg_gen_ms": int(avg_claude_ms + avg_flux_ms),
            "errors_today": lesson_errors_today,
            "errors_today_total": all_errors_today,
            "today_start_iso": today_start.isoformat(),
        }

        # ── Lessons by day ────────────────────────────────────────────────────
        cur.execute(f"""
            SELECT {_LOCAL_DATE_SQL} AS d, COUNT(*) AS n
            FROM api_calls
            WHERE {_REAL_LESSON_FILTER}
              AND created_at > NOW() - INTERVAL '1 day' * %s
            GROUP BY d ORDER BY d
        """, (endpoints, days_lessons))
        lessons_by_day = _fill_days([{"date": str(r[0]), "count": int(r[1])} for r in cur.fetchall()],
                                    days_lessons, {"count": 0})

        # ── Lessons by hour ───────────────────────────────────────────────────
        cur.execute(f"""
            SELECT {_LOCAL_HOUR_SQL} AS h, COUNT(*) AS n
            FROM api_calls
            WHERE {_REAL_LESSON_FILTER}
              AND created_at > NOW() - INTERVAL '7 days'
            GROUP BY h ORDER BY h
        """, (endpoints,))
        hour_rows = {int(r[0]): int(r[1]) for r in cur.fetchall()}
        lessons_by_hour = [{"hour": h, "count": hour_rows.get(h, 0)} for h in range(24)]

        # ── Device split ──────────────────────────────────────────────────────
        cur.execute(f"""
            SELECT user_agent FROM api_calls
            WHERE user_agent IS NOT NULL AND {_REAL_LESSON_FILTER}
              AND created_at > NOW() - INTERVAL '30 days'
        """, (endpoints,))
        mobile = desktop = 0
        for (ua,) in cur.fetchall():
            ua_l = (ua or "").lower()
            if any(k in ua_l for k in ("iphone", "android", "mobile", "ipad")):
                mobile += 1
            else:
                desktop += 1
        device_split = {"mobile": mobile, "desktop": desktop}

        # ── Top questions ─────────────────────────────────────────────────────
        cur.execute("""
            SELECT MIN(question), COUNT(*) AS n
            FROM api_calls
            WHERE success = true AND endpoint = ANY(%s)
            GROUP BY LOWER(TRIM(question)) ORDER BY n DESC
            LIMIT %s
        """, (endpoints, limit_questions))
        top_questions = [{"question": r[0], "count": int(r[1])} for r in cur.fetchall()]

        # ── Cost by day ───────────────────────────────────────────────────────
        cur.execute(f"""
            SELECT {_LOCAL_DATE_SQL} AS d,
                   COALESCE(SUM(CASE WHEN endpoint = ANY(%s) THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN endpoint = %s      THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN endpoint = %s      THEN cost_usd ELSE 0 END), 0)
            FROM api_calls
            WHERE created_at > NOW() - INTERVAL '1 day' * %s
            GROUP BY d ORDER BY d
        """, (endpoints, _FLUX_ENDPOINT, _TTS_ENDPOINT, days_cost))
        cost_by_day = []
        for r in cur.fetchall():
            c, f, t = float(r[1] or 0), float(r[2] or 0), float(r[3] or 0)
            cost_by_day.append({"date": str(r[0]), "claude": round(c, 5),
                                 "flux": round(f, 5), "tts": round(t, 5),
                                 "total": round(c + f + t, 5)})
        cost_by_day = _fill_days(cost_by_day, days_cost, {"claude": 0, "flux": 0, "tts": 0, "total": 0})

        # ── Cost by provider ──────────────────────────────────────────────────
        cur.execute("""
            SELECT
              CASE
                WHEN endpoint = ANY(%s) THEN 'Claude'
                WHEN endpoint = %s      THEN 'Flux'
                WHEN endpoint = %s      THEN 'OpenAI TTS'
                ELSE endpoint
              END AS provider,
              COALESCE(SUM(cost_usd), 0) AS total
            FROM api_calls
            GROUP BY provider ORDER BY total DESC
        """, (endpoints, _FLUX_ENDPOINT, _TTS_ENDPOINT))
        cost_by_provider = [{"provider": r[0], "cost": round(float(r[1] or 0), 5)}
                            for r in cur.fetchall()]

        # ── Recent lessons — single query with correlated subqueries (no N+1) ─
        cur.execute(f"""
            SELECT
              a.id,
              to_char(a.created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
              a.question,
              a.model,
              a.cost_usd,
              a.duration_ms,
              a.user_agent,
              (SELECT COALESCE(SUM(w.cost_usd), 0) FROM api_calls w
               WHERE w.endpoint = %s AND w.success = true
                 AND w.created_at BETWEEN a.created_at AND a.created_at + INTERVAL '5 minutes'),
              (SELECT COALESCE(SUM(w.cost_usd), 0) FROM api_calls w
               WHERE w.endpoint = %s AND w.success = true
                 AND w.created_at BETWEEN a.created_at AND a.created_at + INTERVAL '5 minutes'),
              (SELECT COALESCE(SUM(w.duration_ms), 0) FROM api_calls w
               WHERE w.endpoint = %s AND w.success = true
                 AND w.created_at BETWEEN a.created_at AND a.created_at + INTERVAL '5 minutes')
            FROM api_calls a
            WHERE {_REAL_LESSON_FILTER}
            ORDER BY a.created_at DESC
            LIMIT %s
        """, (_FLUX_ENDPOINT, _TTS_ENDPOINT, _FLUX_ENDPOINT, endpoints, limit_recent))
        recent_lessons = []
        for r in cur.fetchall():
            rid, created_local, question, model, claude_cost, dur_ms, ua, flux_c, tts_c, flux_ms = r
            ua_l = (ua or "").lower()
            device = "mobile" if any(k in ua_l for k in ("iphone", "android", "mobile", "ipad")) else "desktop"
            claude_c = float(claude_cost or 0)
            flux_c = float(flux_c or 0)
            tts_c = float(tts_c or 0)
            recent_lessons.append({
                "id": int(rid),
                "created_at": created_local,
                "question": question,
                "claude_model": model,
                "claude_cost": round(claude_c, 5),
                "flux_cost": round(flux_c, 5),
                "tts_cost": round(tts_c, 5),
                "total_cost": round(claude_c + flux_c + tts_c, 5),
                "duration_ms": int(dur_ms or 0) + int(flux_ms or 0),
                "device": device,
            })

        # ── Perf by day ───────────────────────────────────────────────────────
        cur.execute(f"""
            SELECT {_LOCAL_DATE_SQL} AS d,
                   COALESCE(AVG(CASE WHEN endpoint = ANY(%s) AND lesson IS NOT NULL THEN duration_ms END), 0),
                   COALESCE(AVG(CASE WHEN endpoint = %s THEN duration_ms END), 0)
            FROM api_calls
            WHERE success = true AND created_at > NOW() - INTERVAL '1 day' * %s
            GROUP BY d ORDER BY d
        """, (endpoints, _FLUX_ENDPOINT, days_perf))
        perf_by_day = [{"date": str(r[0]), "claude_ms": int(r[1] or 0), "flux_ms": int(r[2] or 0)}
                       for r in cur.fetchall()]
        perf_by_day = _fill_days(perf_by_day, days_perf, {"claude_ms": None, "flux_ms": None})

        # ── Slowest lessons ───────────────────────────────────────────────────
        cur.execute(f"""
            SELECT to_char(created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
                   question, duration_ms, cost_usd
            FROM api_calls
            WHERE {_REAL_LESSON_FILTER}
            ORDER BY duration_ms DESC
            LIMIT %s
        """, (endpoints, limit_slowest))
        slowest_lessons = [{"created_at": r[0], "question": r[1],
                            "duration_ms": int(r[2] or 0), "cost": round(float(r[3] or 0), 5)}
                           for r in cur.fetchall()]

        # ── Recent errors (last 24 hours only) ────────────────────────────────
        cur.execute(f"""
            SELECT to_char(created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
                   endpoint, question, error
            FROM api_calls
            WHERE success = false
              AND created_at > NOW() - INTERVAL '1 day'
            ORDER BY created_at DESC
            LIMIT %s
        """, (limit_errors,))
        recent_errors = [{"created_at": r[0], "endpoint": r[1], "question": r[2],
                          "error": r[3]}
                         for r in cur.fetchall()]

        # ── Lessons by country (all time) ─────────────────────────────────────
        # A blank country stays in the result and is counted as Unknown.
        location_charts = _admin_location_charts(cur, endpoints)
        lessons_by_country = location_charts["lessons_by_country"]

        try:
            feedback_summary = _admin_feedback(cur, 100)
        except Exception:
            logger.exception("Admin feedback query failed")
            feedback_summary = copy.deepcopy(_ADMIN_DEFAULTS["feedback"])

        try:
            asker_summary = _admin_askers(cur, today_start, limit_askers)
        except Exception:
            logger.exception("Admin askers query failed")
            asker_summary = copy.deepcopy(_ADMIN_DEFAULTS["askers"])

        return {
            "feedback": feedback_summary,
            "askers": asker_summary,
            "overview": overview,
            "lessons_by_day": lessons_by_day,
            "lessons_by_hour": lessons_by_hour,
            "device_split": device_split,
            "top_questions": top_questions,
            "cost_by_day": cost_by_day,
            "cost_by_provider": cost_by_provider,
            "recent_lessons": recent_lessons,
            "perf_by_day": perf_by_day,
            "slowest_lessons": slowest_lessons,
            "recent_errors": recent_errors,
            "lessons_by_country": lessons_by_country,
        }

    return _safe_query(defaults, _run)


def admin_lessons_filtered(
    *,
    country: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return recent lessons filtered by country. One pool checkout.

    A null country is labeled Unknown.
    """
    endpoints = list(_LESSON_GEN_ENDPOINTS)

    def _run(cur):
        clauses = [_REAL_LESSON_FILTER]
        params: list[Any] = [endpoints]
        match = _location_filter_clause("country", country)
        if match:
            clauses.append(match[0])
            params.extend(match[1])
        params.append(limit)
        cur.execute(f"""
            SELECT
              to_char(created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI'),
              question, country, cost_usd, duration_ms, user_agent
            FROM api_calls
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC
            LIMIT %s
        """, params)
        out = []
        for r in cur.fetchall():
            created_local, question, ctry, cost, dur_ms, ua = r
            ua_l = (ua or "").lower()
            device = "mobile" if any(k in ua_l for k in ("iphone", "android", "mobile", "ipad")) else "desktop"
            out.append({
                "created_at": created_local,
                "question": question,
                "country": location_bucket(ctry),
                "cost": round(float(cost or 0), 5),
                "duration_ms": int(dur_ms or 0),
                "device": device,
            })
        return out

    return _safe_query([], _run)


# Individual wrappers kept for backwards-compat; all delegate to admin_load_all
# so callers that import them directly still work.

def admin_overview() -> dict[str, Any]:
    return admin_load_all()["overview"]

def admin_lessons_by_day(days: int = 14) -> list[dict[str, Any]]:
    return admin_load_all(days_lessons=days)["lessons_by_day"]

def admin_lessons_by_hour() -> list[dict[str, Any]]:
    return admin_load_all()["lessons_by_hour"]

def admin_device_split() -> dict[str, int]:
    return admin_load_all()["device_split"]

def admin_top_questions(limit: int = 15) -> list[dict[str, Any]]:
    return admin_load_all(limit_questions=limit)["top_questions"]

def admin_cost_by_day(days: int = 14) -> list[dict[str, Any]]:
    return admin_load_all(days_cost=days)["cost_by_day"]

def admin_cost_by_provider() -> list[dict[str, Any]]:
    return admin_load_all()["cost_by_provider"]

def admin_recent_lessons(limit: int = 50) -> list[dict[str, Any]]:
    return admin_load_all(limit_recent=limit)["recent_lessons"]

def admin_perf_by_day(days: int = 14) -> list[dict[str, Any]]:
    return admin_load_all(days_perf=days)["perf_by_day"]

def admin_slowest_lessons(limit: int = 10) -> list[dict[str, Any]]:
    return admin_load_all(limit_slowest=limit)["slowest_lessons"]

def admin_recent_errors(limit: int = 30) -> list[dict[str, Any]]:
    return admin_load_all(limit_errors=limit)["recent_errors"]
