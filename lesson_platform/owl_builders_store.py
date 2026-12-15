"""Postgres storage for Owl Builders.

Uses the app pool when the feature is on in production. Tests and the local
recording server pass a throwaway DSN via use_test_database(), or set
OWL_BUILDERS_USE_TEST_DATABASE=1 and TEST_DATABASE_URL. This module does not
read DATABASE_URL.

Rows store a hash of the guest token, never the token, and never a child
name, age, email, IP, voice, or location.
"""

from __future__ import annotations

import logging
import os
import secrets
import uuid
from typing import Mapping

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from lesson_platform import owl_builders as rules

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None
_pool_dsn: str | None = None
_schema_ready = False


class StoreUnavailable(Exception):
    """The game database cannot be reached. The message stays generic."""


class GameRejected(Exception):
    def __init__(self, code: str, status: int, caption: str = ""):
        self.code = code
        self.status = status
        self.caption = caption


def use_test_database(dsn: str) -> None:
    """Point the game at a throwaway database. Does not read DATABASE_URL."""
    global _pool, _pool_dsn, _schema_ready
    if _pool is not None and _pool_dsn == dsn:
        return
    close_test_database()
    _pool = ConnectionPool(
        dsn,
        min_size=1,
        max_size=4,
        timeout=10,
        kwargs={"autocommit": True},
        open=True,
    )
    _pool_dsn = dsn
    _schema_ready = False


def close_test_database() -> None:
    global _pool, _pool_dsn, _schema_ready
    if _pool is not None:
        _pool.close()
    _pool = None
    _pool_dsn = None
    _schema_ready = False


def _borrow():
    global _pool
    if _pool is not None:
        return _pool.connection()
    flag = os.getenv("OWL_BUILDERS_USE_TEST_DATABASE", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        dsn = os.getenv("TEST_DATABASE_URL", "").strip()
        if not dsn:
            raise StoreUnavailable("test database is not configured")
        use_test_database(dsn)
        return _pool.connection()
    from lesson_platform import db as app_db
    if not app_db.enabled() or app_db._pool is None:
        raise StoreUnavailable("database is not configured")
    return app_db._pool.connection(timeout=5)


def ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    sql = rules.migration_sql()
    try:
        with _borrow() as conn:
            conn.execute(sql)
    except StoreUnavailable:
        raise
    except Exception as exc:
        logger.error("owl builders schema failed: %s", type(exc).__name__)
        raise StoreUnavailable("schema failed") from exc
    _schema_ready = True


def reset_rows() -> None:
    """Test helper. Removes game rows and leaves the rest of the database."""
    ensure_schema()
    with _borrow() as conn:
        conn.execute(
            "TRUNCATE game_sessions, game_homes, game_level_progress, game_players CASCADE"
        )


def _tx(fn):
    ensure_schema()
    try:
        with _borrow() as conn:
            with conn.transaction():
                with conn.cursor(row_factory=dict_row) as cur:
                    return fn(cur)
    except (StoreUnavailable, GameRejected):
        raise
    except Exception as exc:
        logger.error("owl builders query failed: %s", type(exc).__name__)
        raise StoreUnavailable("query failed") from exc


def _pieces(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    cleaned = []
    for piece in value:
        if isinstance(piece, Mapping):
            cleaned.append({
                "type": piece.get("type"),
                "size_ft": int(piece["size_ft"]),
                "x": int(piece["x"]),
                "y": int(piece["y"]),
                "rotation": int(piece["rotation"]),
            })
    return cleaned


def _uuid(value) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _ensure_player(cur, token_hash: str) -> dict:
    cur.execute(
        """
        INSERT INTO game_players (id, account_id, anon_token_hash)
        VALUES (%s, NULL, %s)
        ON CONFLICT (anon_token_hash) WHERE anon_token_hash IS NOT NULL
        DO UPDATE SET last_seen_at = NOW()
        RETURNING id
        """,
        (uuid.uuid4(), token_hash),
    )
    player_id = cur.fetchone()["id"]
    cur.execute(
        "SELECT id FROM game_players WHERE id = %s FOR UPDATE",
        (player_id,),
    )
    cur.execute(
        """
        INSERT INTO game_level_progress (player_id, game, level, status)
        VALUES (%s, %s, 1, 'in_progress'),
               (%s, %s, 2, 'locked'),
               (%s, %s, 3, 'locked'),
               (%s, %s, 4, 'locked')
        ON CONFLICT (player_id, game, level) DO NOTHING
        """,
        (
            player_id, rules.GAME,
            player_id, rules.GAME,
            player_id, rules.GAME,
            player_id, rules.GAME,
        ),
    )
    cur.execute(
        "UPDATE game_players SET last_seen_at = NOW() WHERE id = %s",
        (player_id,),
    )
    return {"id": player_id}


def _home_count(cur, player_id) -> int:
    cur.execute("SELECT COUNT(*) AS n FROM game_homes WHERE player_id = %s", (player_id,))
    return int(cur.fetchone()["n"])


def _titles(cur, player_id) -> list[str]:
    cur.execute("SELECT title FROM game_homes WHERE player_id = %s ORDER BY created_at", (player_id,))
    return [row["title"] for row in cur.fetchall()]


def _open_home(cur, player_id) -> dict | None:
    cur.execute(
        """
        SELECT id, title, level, pieces, exterior_style, is_complete
        FROM game_homes
        WHERE player_id = %s AND level = %s AND is_complete = FALSE
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (player_id, rules.LEVEL),
    )
    return cur.fetchone()


def _latest_complete(cur, player_id) -> dict | None:
    cur.execute(
        """
        SELECT id, title, level, pieces, exterior_style, is_complete
        FROM game_homes
        WHERE player_id = %s AND level = %s AND is_complete = TRUE
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (player_id, rules.LEVEL),
    )
    return cur.fetchone()


def _session_for_home(cur, player_id, home_id) -> dict | None:
    cur.execute(
        """
        SELECT id, current_step, state, ended_at
        FROM game_sessions
        WHERE player_id = %s AND level = %s
          AND state->>'home_id' = %s
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (player_id, rules.LEVEL, str(home_id)),
    )
    return cur.fetchone()


def _insert_home(cur, player_id) -> dict:
    if _home_count(cur, player_id) >= rules.MAX_HOMES:
        raise GameRejected("home_limit", 409, "Twenty homes is the most we keep.")
    home_id = uuid.uuid4()
    title = rules.next_title(_titles(cur, player_id))
    cur.execute(
        """
        INSERT INTO game_homes (id, player_id, level, title, pieces, exterior_style, is_complete)
        VALUES (%s, %s, %s, %s, '[]'::jsonb, NULL, FALSE)
        RETURNING id, title, level, pieces, exterior_style, is_complete
        """,
        (home_id, player_id, rules.LEVEL, title),
    )
    return cur.fetchone()


def _insert_session(cur, player_id, home_id, step: str) -> dict:
    session_id = uuid.uuid4()
    state = {"csrf": secrets.token_urlsafe(32), "home_id": str(home_id)}
    cur.execute(
        """
        INSERT INTO game_sessions (id, player_id, level, current_step, state)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id, current_step, state, ended_at
        """,
        (session_id, player_id, rules.LEVEL, step, Jsonb(state)),
    )
    return cur.fetchone()


def _csrf(state) -> str | None:
    if isinstance(state, Mapping):
        token = state.get("csrf")
        if isinstance(token, str) and token:
            return token
    return None


def _view_for(home: Mapping, session: Mapping | None, pieces: list, step: str, *, resumed: bool, playlist=None, finished=None) -> dict:
    return rules.build_view(
        step=step,
        pieces=pieces,
        home_id=home["id"],
        home_title=home["title"],
        session_id=None if session is None else session["id"],
        csrf=None if session is None else _csrf(session.get("state")),
        resumed=resumed,
        playlist=playlist,
        finished_step=finished,
    )


def _reconcile(cur, player_id, home, session) -> tuple[str, list]:
    pieces = _pieces(home["pieces"])
    stored = session["current_step"] if session else "intro"
    intro_done = stored != "intro" or bool(pieces)
    step = rules.step_from_pieces(pieces, intro_done=intro_done)
    if session is not None and step != stored and session.get("ended_at") is None:
        cur.execute(
            """
            UPDATE game_sessions
            SET current_step = %s, updated_at = NOW()
            WHERE id = %s AND player_id = %s
            """,
            (step, session["id"], player_id),
        )
        session["current_step"] = step
    return step, pieces


def start_session(token_hash: str, *, replay: bool) -> dict:
    def work(cur):
        player = _ensure_player(cur, token_hash)
        player_id = player["id"]
        incomplete = _open_home(cur, player_id)
        if incomplete is not None:
            if replay:
                raise GameRejected(
                    "finish_this_home",
                    409,
                    "Let's finish this home with the owl first.",
                )
            session = _session_for_home(cur, player_id, incomplete["id"])
            if session is None or session.get("ended_at") is not None:
                step, pieces = _reconcile(cur, player_id, incomplete, None)
                session = _insert_session(cur, player_id, incomplete["id"], step)
            else:
                step, pieces = _reconcile(cur, player_id, incomplete, session)
            return _view_for(incomplete, session, pieces, step, resumed=True)
        complete = _latest_complete(cur, player_id)
        if replay:
            if complete is None:
                raise GameRejected(
                    "finish_this_home",
                    409,
                    "Let's finish a home with the owl first.",
                )
            home = _insert_home(cur, player_id)
            session = _insert_session(cur, player_id, home["id"], "intro")
            return _view_for(home, session, [], "intro", resumed=False)
        if complete is not None:
            pieces = _pieces(complete["pieces"])
            session = _session_for_home(cur, player_id, complete["id"])
            return _view_for(complete, session, pieces, "celebrate", resumed=True)
        home = _insert_home(cur, player_id)
        session = _insert_session(cur, player_id, home["id"], "intro")
        return _view_for(home, session, [], "intro", resumed=False)

    return _tx(work)


def _load_open(cur, token_hash: str, session_id: uuid.UUID):
    cur.execute(
        """
        SELECT id FROM game_players
        WHERE anon_token_hash = %s
        FOR UPDATE
        """,
        (token_hash,),
    )
    player = cur.fetchone()
    if player is None:
        return None
    cur.execute(
        """
        SELECT id, player_id, current_step, state, ended_at
        FROM game_sessions
        WHERE id = %s AND player_id = %s AND level = %s
        """,
        (session_id, player["id"], rules.LEVEL),
    )
    session = cur.fetchone()
    if session is None:
        return None
    state = session["state"] if isinstance(session["state"], Mapping) else {}
    home_id = _uuid(state.get("home_id"))
    if home_id is None:
        return None
    cur.execute(
        """
        SELECT id, title, level, pieces, exterior_style, is_complete
        FROM game_homes
        WHERE id = %s AND player_id = %s
        """,
        (home_id, player["id"]),
    )
    home = cur.fetchone()
    if home is None:
        return None
    cur.execute(
        "UPDATE game_players SET last_seen_at = NOW() WHERE id = %s",
        (player["id"],),
    )
    return player, session, home


def submit_step(token_hash: str, session_id: str, csrf: str, payload: Mapping) -> tuple[dict, int]:
    parsed = _uuid(session_id)
    if parsed is None:
        raise GameRejected("not_found", 404, "")

    def work(cur):
        loaded = _load_open(cur, token_hash, parsed)
        if loaded is None:
            raise GameRejected("not_found", 404, "")
        player, session, home = loaded
        stored = _csrf(session.get("state"))
        if (
            not isinstance(csrf, str)
            or not stored
            or len(csrf) != len(stored)
            or not secrets.compare_digest(stored, csrf)
        ):
            raise GameRejected("csrf_rejected", 403, "")
        pieces = _pieces(home["pieces"])
        step, pieces = _reconcile(cur, player["id"], home, session)
        if rules.asks_for_free(payload):
            result = rules.apply_action(step, pieces, "free")
            _touch_session(cur, session["id"], player["id"])
            view = _view_for(home, session, pieces, step, resumed=True)
            return rules.apply_hint(view, result), 403
        if session.get("ended_at") is not None or home["is_complete"]:
            result = rules._hint(step, "out_of_order")
            view = _view_for(home, session, pieces, "celebrate" if home["is_complete"] else step, resumed=True)
            hinted = rules.apply_hint(view, result)
            return hinted, 200
        result = rules.apply_action(step, pieces, payload.get("action"), payload.get("piece"))
        if not result["ok"]:
            _touch_session(cur, session["id"], player["id"])
            view = _view_for(home, session, pieces, step, resumed=True)
            return rules.apply_hint(view, result), int(result["status"])
        new_pieces = list(pieces)
        if result.get("piece"):
            new_pieces.append(result["piece"])
        nxt = result["next_step"]
        complete = nxt == "celebrate" and rules.home_is_complete(new_pieces)
        if nxt == "celebrate" and not complete:
            refused = rules._hint(step, "not_closed")
            _touch_session(cur, session["id"], player["id"])
            view = _view_for(home, session, pieces, step, resumed=True)
            return rules.apply_hint(view, refused), 200
        cur.execute(
            """
            UPDATE game_homes
            SET pieces = %s, is_complete = %s, exterior_style = NULL, updated_at = NOW()
            WHERE id = %s AND player_id = %s
            """,
            (Jsonb(new_pieces), complete, home["id"], player["id"]),
        )
        cur.execute(
            """
            UPDATE game_sessions
            SET current_step = %s, updated_at = NOW(),
                ended_at = CASE WHEN %s THEN NOW() ELSE ended_at END
            WHERE id = %s AND player_id = %s
            """,
            (nxt, complete, session["id"], player["id"]),
        )
        if complete:
            cur.execute(
                """
                UPDATE game_level_progress
                SET status = 'complete', completed_at = COALESCE(completed_at, NOW()), updated_at = NOW()
                WHERE player_id = %s AND game = %s AND level = 1
                """,
                (player["id"], rules.GAME),
            )
        else:
            cur.execute(
                """
                UPDATE game_level_progress
                SET status = 'in_progress', updated_at = NOW()
                WHERE player_id = %s AND game = %s AND level = 1 AND status <> 'complete'
                """,
                (player["id"], rules.GAME),
            )
        home["pieces"] = new_pieces
        home["is_complete"] = complete
        session["current_step"] = nxt
        return _view_for(
            home,
            session,
            new_pieces,
            nxt,
            resumed=False,
            playlist=result["playlist"],
            finished=result["step"],
        ), 200

    return _tx(work)


def _touch_session(cur, session_id, player_id) -> None:
    cur.execute(
        "UPDATE game_sessions SET updated_at = NOW() WHERE id = %s AND player_id = %s",
        (session_id, player_id),
    )


def progress(token_hash: str) -> dict:
    def work(cur):
        cur.execute(
            "SELECT id FROM game_players WHERE anon_token_hash = %s",
            (token_hash,),
        )
        player = cur.fetchone()
        levels = [
            {"level": number, "status": "locked", "completed_at": None}
            for number in (1, 2, 3, 4)
        ]
        homes = []
        if player is None:
            return {
                "ok": True,
                "game": rules.GAME,
                "levels": levels,
                "homes": homes,
                "free_mode": False,
                "free_camera": False,
                "build_on_your_own": False,
            }
        cur.execute(
            """
            SELECT level, status, completed_at
            FROM game_level_progress
            WHERE player_id = %s AND game = %s
            ORDER BY level
            """,
            (player["id"], rules.GAME),
        )
        by_level = {int(row["level"]): row for row in cur.fetchall()}
        for entry in levels:
            row = by_level.get(entry["level"])
            if row is None:
                continue
            entry["status"] = row["status"]
            completed = row["completed_at"]
            entry["completed_at"] = None if completed is None else completed.isoformat()
        cur.execute(
            """
            SELECT id, title, level, is_complete, pieces
            FROM game_homes
            WHERE player_id = %s
            ORDER BY created_at
            """,
            (player["id"],),
        )
        unlocked = False
        for row in cur.fetchall():
            piece_list = row["pieces"] if isinstance(row["pieces"], list) else []
            done = bool(row["is_complete"]) and rules.home_is_complete(piece_list)
            if done:
                unlocked = True
            homes.append({
                "id": str(row["id"]),
                "title": row["title"],
                "level": int(row["level"]),
                "is_complete": bool(row["is_complete"]),
                "piece_count": len(piece_list),
            })
        return {
            "ok": True,
            "game": rules.GAME,
            "levels": levels,
            "homes": homes,
            "free_mode": False,
            "free_camera": False,
            "build_on_your_own": unlocked,
        }

    return _tx(work)


def get_home(token_hash: str, home_id: str) -> dict:
    parsed = _uuid(home_id)
    if parsed is None:
        raise GameRejected("not_found", 404, "")

    def work(cur):
        cur.execute(
            "SELECT id FROM game_players WHERE anon_token_hash = %s",
            (token_hash,),
        )
        player = cur.fetchone()
        if player is None:
            raise GameRejected("not_found", 404, "")
        cur.execute(
            """
            SELECT id, title, level, pieces, exterior_style, is_complete
            FROM game_homes
            WHERE id = %s AND player_id = %s
            """,
            (parsed, player["id"]),
        )
        home = cur.fetchone()
        if home is None:
            raise GameRejected("not_found", 404, "")
        pieces = _pieces(home["pieces"])
        complete = bool(home["is_complete"]) and rules.home_is_complete(pieces)
        return {
            "ok": True,
            "home": {
                "id": str(home["id"]),
                "title": home["title"],
                "level": int(home["level"]),
                "pieces": pieces,
                "exterior_style": None,
                "is_complete": bool(home["is_complete"]),
                "camera": "inside" if complete else "guided",
                "free_mode": False,
                "free_camera": False,
                "build_on_your_own": complete,
            },
        }

    return _tx(work)


def cleanup_sessions(days: int = 30) -> int:
    """Run the 30-day session cleanup. Homes and players are kept."""
    if days < 1:
        raise ValueError("days")
    ensure_schema()
    with _borrow() as conn:
        row = conn.execute("SELECT game_sessions_cleanup(%s)", (days,)).fetchone()
    return int(row[0])
