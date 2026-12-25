"""HTTP routes for Owl Builders.

CSRF is a token returned by the session call and sent back in X-Owl-Csrf.
The guest id is a random token from the browser, kept in localStorage and
sent in X-Owl-Player. Only its SHA-256 is stored. No new cookie is set.

The guest token is for game saves only: no analytics, no A/B tests, and no
join with the IP hash or the question cap.

Rate limits use the in-memory hasher. The address is not stored or logged.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time

from flask import abort, jsonify, render_template, request, url_for

from lesson_platform import owl_builders as rules
from lesson_platform import owl_builders_store as store
from lesson_platform import ratelimit
from lesson_platform.db import owl_builders_background_enabled
from lesson_platform.geo import _client_ip as trusted_client_ip

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
SESSION_LIMIT = 40
STEP_LIMIT = 180
READ_LIMIT = 120
DELETE_LIMIT = 10
SESSION_FIELDS = frozenset({"replay"})
STEP_FIELDS = frozenset({"action", "piece", "session_id", "csrf_token"})
PIECE_FIELDS = frozenset({"type", "size_ft", "x", "y", "rotation"})
DELETE_FIELDS = frozenset({"confirm"})
# PID that owns the retention thread. A forked worker sees a different PID
# and starts its own thread instead of inheriting a dead one.
_retention_timer_pid: int | None = None
_retention_timer_lock = threading.Lock()


def register_owl_builders(app) -> None:
    @app.get("/play/owl-builders")
    def play_owl_builders():
        if not rules.enabled():
            abort(404)
        audio_base = url_for("static", filename="owl_builders/audio/manifest.json").rsplit("/", 1)[0]
        return render_template(
            "play_owl_builders.html",
            manifest_json=rules.manifest_for_page(),
            audio_base=audio_base,
            three_src=url_for("static", filename="owl_builders/vendor/three.min.js"),
            game_css=url_for("static", filename="owl_builders/owl-builders.css"),
            game_js=url_for("static", filename="owl_builders/owl-builders.js"),
        )

    @app.post("/api/owl-builders/session")
    def owl_builders_session():
        return _guarded(_session, "owl-builders-session", SESSION_LIMIT)

    @app.post("/api/owl-builders/step")
    def owl_builders_step():
        return _guarded(_step, "owl-builders-step", STEP_LIMIT)

    @app.get("/api/owl-builders/progress")
    def owl_builders_progress():
        return _guarded(_progress, "owl-builders-read", READ_LIMIT)

    @app.get("/api/owl-builders/homes/<home_id>")
    def owl_builders_home(home_id: str):
        return _guarded(lambda: _home(home_id), "owl-builders-read", READ_LIMIT)

    @app.post("/api/owl-builders/delete")
    def owl_builders_delete():
        return _guarded(_delete, "owl-builders-delete", DELETE_LIMIT)

    @app.before_request
    def _start_owl_builders_retention_in_worker():
        # gunicorn can import this module in the master and then fork.
        # Start the retention thread on the first request in the worker.
        _install_retention_timer()


def _guarded(handler, bucket: str, limit: int):
    if not rules.enabled():
        return jsonify({"ok": False, "error": "not_found"}), 404
    if not ratelimit.allow(bucket, _visitor_ip(), limit):
        return jsonify({
            "ok": False,
            "error": "too_many",
            "caption": "Let's rest a minute, then try again.",
        }), 429
    try:
        response = handler()
    except store.GameRejected as rejected:
        body = {"ok": False, "error": rejected.code}
        if rejected.caption:
            body["caption"] = rejected.caption
        return jsonify(body), rejected.status
    except store.StoreUnavailable:
        return jsonify({"ok": False, "error": "unavailable"}), 503
    except Exception as exc:
        logger.error("owl builders request failed: %s", type(exc).__name__)
        return jsonify({"ok": False, "error": "unavailable"}), 503
    body, status = response
    prepared = jsonify(body)
    prepared.headers["Cache-Control"] = "no-store"
    return prepared, status


def _visitor_ip() -> str | None:
    """Same trusted address the other APIs rate-limit on. It is not stored."""
    return trusted_client_ip(
        request.headers.get("X-Forwarded-For"),
        request.remote_addr,
        request.headers.get("CF-Connecting-IP"),
    )


def _token_hash() -> str | None:
    """Hash the guest token. Game saves only: no analytics, no A/B tests, no IP join."""
    token = request.headers.get("X-Owl-Player", "")
    if not isinstance(token, str) or TOKEN_RE.fullmatch(token) is None:
        return None
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _unknown(hint_id: str = "hint_07"):
    return {
        "ok": False,
        "error": "unknown_field",
        "hint": "try_again",
        "audio_id": hint_id,
        "caption": rules.line_text(hint_id),
    }, 400


def _extra(payload: dict, allowed: frozenset) -> bool:
    return any(key not in allowed for key in payload)


def _json():
    if not request.is_json:
        return None
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None
    return payload


def _session():
    payload = _json()
    if payload is None:
        return {"ok": False, "error": "bad_request"}, 400
    if _extra(payload, SESSION_FIELDS):
        return _unknown()
    token_hash = _token_hash()
    if token_hash is None:
        return {"ok": False, "error": "player_token_required"}, 400
    if rules.asks_for_free(payload):
        return {
            "ok": False,
            "error": "free_mode_locked",
            "free_mode": False,
            "free_camera": False,
            "build_on_your_own": False,
            "caption": rules.line_text("hint_06"),
        }, 403
    replay = payload.get("replay") is True
    return store.start_session(token_hash, replay=replay), 200


def _step():
    payload = _json()
    if payload is None:
        return {"ok": False, "error": "bad_request"}, 400
    if _extra(payload, STEP_FIELDS):
        return _unknown()
    piece = payload.get("piece")
    if piece is not None and (not isinstance(piece, dict) or _extra(piece, PIECE_FIELDS)):
        return _unknown()
    token_hash = _token_hash()
    if token_hash is None:
        return {"ok": False, "error": "player_token_required"}, 400
    csrf = request.headers.get("X-Owl-Csrf", "")
    if not csrf:
        supplied = payload.get("csrf_token")
        csrf = supplied if isinstance(supplied, str) else ""
    if not csrf:
        return {"ok": False, "error": "csrf_required"}, 403
    return store.submit_step(token_hash, str(payload.get("session_id") or ""), csrf, payload)


def _progress():
    token_hash = _token_hash()
    if token_hash is None:
        return {"ok": False, "error": "player_token_required"}, 400
    # touch=0 is the start-screen save check. It must not count as play.
    touch = request.args.get("touch") != "0"
    return store.progress(token_hash, touch=touch), 200


def _home(home_id: str):
    token_hash = _token_hash()
    if token_hash is None:
        return {"ok": False, "error": "player_token_required"}, 400
    return store.get_home(token_hash, home_id), 200


def _delete():
    payload = _json()
    if payload is None:
        return {"ok": False, "error": "bad_request"}, 400
    if _extra(payload, DELETE_FIELDS):
        return _unknown()
    token_hash = _token_hash()
    if token_hash is None:
        return {"ok": False, "error": "player_token_required"}, 400
    if payload.get("confirm") is not True:
        return {
            "ok": False,
            "error": "confirm_required",
            "hint": "try_again",
            "audio_id": "hint_07",
            "caption": rules.line_text("hint_07"),
        }, 400
    return store.delete_builds(token_hash), 200


def _retention_loop(sleep, *, ticks: int | None = None) -> None:
    """Wake about hourly. run_retention itself skips until 24h after a success.

    A failed run leaves the success stamp unset, so the next hourly tick tries again.
    ``ticks`` stops the loop after that many passes so tests do not wait.
    """
    done = 0
    while True:
        store.run_retention()
        done += 1
        if ticks is not None and done >= ticks:
            return
        sleep(store._RETENTION_TICK_S)


def _install_retention_timer() -> None:
    """Hourly tick per process. OWL_BUILDERS_BACKGROUND=0 keeps the thread off.

    Importing the app must not start this thread: run_retention() opens the
    DB pool, and gunicorn's master would then hold _pool_lock across fork().
    Call this lazily in the worker. A second call in the same PID is a no-op.
    After fork, os.getpid() changes so the child starts its own thread.
    """
    global _retention_timer_pid
    if not owl_builders_background_enabled() or not rules.enabled():
        return
    pid = os.getpid()
    with _retention_timer_lock:
        if _retention_timer_pid == pid:
            return
        _retention_timer_pid = pid

    threading.Thread(
        target=_retention_loop,
        args=(time.sleep,),
        name="owl-builders-retention",
        daemon=True,
    ).start()
