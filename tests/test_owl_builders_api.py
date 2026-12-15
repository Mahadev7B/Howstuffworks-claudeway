"""Owl Builders HTTP. Talks only to TEST_DATABASE_URL, never DATABASE_URL."""

import hashlib
import logging
import os
import secrets

import psycopg
import pytest

from lesson_platform import ratelimit
from lesson_platform import owl_builders as rules
from lesson_platform import owl_builders_store as store

DSN = os.getenv("TEST_DATABASE_URL", "postgresql:///owl_builders_test")


@pytest.fixture
def game(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-api")
    try:
        psycopg.connect(DSN, connect_timeout=3).close()
    except Exception as exc:
        pytest.skip("throwaway Postgres is not available: " + type(exc).__name__)
    import app as app_module
    app_module.app.config.update(TESTING=True)
    ratelimit.reset()
    store.use_test_database(DSN)
    store.reset_rows()
    client = app_module.app.test_client()
    yield client
    ratelimit.reset()


def _headers(token, csrf=None):
    headers = {"X-Owl-Player": token}
    if csrf:
        headers["X-Owl-Csrf"] = csrf
    return headers


def _start(client, token, replay=False):
    response = client.post(
        "/api/owl-builders/session",
        json={"replay": replay, "title": "Alice", "name": "Bob"},
        headers=_headers(token),
    )
    assert "Set-Cookie" not in response.headers
    return response


def _step(client, token, view, payload):
    body = {"session_id": view["session_id"]}
    body.update(payload)
    response = client.post(
        "/api/owl-builders/step",
        json=body,
        headers=_headers(token, view["csrf_token"]),
    )
    assert "Set-Cookie" not in response.headers
    return response


def _play_through(client, token, view):
    if view["step"] == "intro":
        moved = _step(client, token, view, {"action": "continue"})
        assert moved.status_code == 200
        view = moved.get_json()
        assert view["ok"] is True and view["step"] == "wall_1"
    while view["step"] != "celebrate":
        offer = view["offer"]
        placed = _step(client, token, view, {"action": "place", "piece": offer, "title": "Alice"})
        assert placed.status_code == 200, placed.get_json()
        view = placed.get_json()
        assert view["ok"] is True
    return view


def test_guest_hash_resume_and_no_skip(game, caplog):
    client = game
    token = secrets.token_urlsafe(32)
    with caplog.at_level(logging.DEBUG):
        started = _start(client, token)
    assert started.status_code == 200
    view = started.get_json()
    assert view["step"] == "intro"
    assert view["guided_only"] is True
    assert view["free_mode"] is False and view["free_camera"] is False
    assert view["build_on_your_own"] is False
    assert view["home_title"] in rules.HOME_TITLES
    assert view["home_title"] != "Alice"
    assert token not in caplog.text
    assert "203.0.113.9" not in caplog.text

    skipped = _step(client, token, view, {
        "action": "place",
        "step": "celebrate",
        "piece": rules.offer_for("roof"),
        "level": 4,
        "build_on_your_own": True,
        "name": "Bob",
    })
    assert skipped.status_code == 200
    assert skipped.get_json()["ok"] is False
    assert skipped.get_json()["step"] == "intro"

    moved = _step(client, token, view, {"action": "continue"})
    view = moved.get_json()
    assert view["step"] == "wall_1"
    near = dict(view["offer"])
    near["x"] = 0.4
    snapped = _step(client, token, view, {"action": "place", "piece": near})
    assert snapped.get_json()["ok"] is True
    assert snapped.get_json()["pieces"][0]["x"] == 0
    view = snapped.get_json()
    assert view["step"] == "wall_2"

    resumed = _start(client, token).get_json()
    assert resumed["resumed"] is True
    assert resumed["step"] == "wall_2"
    assert resumed["last_finished_step"] == "wall_1"
    assert len(resumed["pieces"]) == 1
    assert resumed["home_id"] == view["home_id"]

    missing = client.post(
        "/api/owl-builders/step",
        json={"session_id": view["session_id"], "action": "place", "piece": view["offer"]},
        headers=_headers(token),
    )
    assert missing.status_code == 403
    wrong = _step(client, token, view, {"action": "place", "piece": view["offer"]})
    # view still holds the pre-resume csrf; the resumed session keeps the same csrf.
    assert wrong.status_code == 200

    with psycopg.connect(DSN) as conn:
        row = conn.execute(
            "SELECT anon_token_hash, account_id FROM game_players"
        ).fetchone()
        assert row[0] == hashlib.sha256(token.encode("utf-8")).hexdigest()
        assert row[1] is None
        assert token not in row[0]
        style = conn.execute("SELECT exterior_style, title FROM game_homes").fetchone()
        assert style[0] is None
        assert style[1] in rules.HOME_TITLES


def test_completion_unlocks_the_button_and_replay_keeps_the_first_home(game):
    client = game
    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    finished = _play_through(client, token, view)
    assert finished["step"] == "celebrate"
    assert finished["camera"] == "inside"
    assert finished["build_on_your_own"] is True
    assert finished["free_mode"] is False and finished["free_camera"] is False
    assert finished["guided_only"] is False
    assert rules.home_is_complete(finished["pieces"]) is True
    first_id = finished["home_id"]

    progress = client.get("/api/owl-builders/progress", headers=_headers(token))
    body = progress.get_json()
    assert progress.status_code == 200
    levels = {item["level"]: item["status"] for item in body["levels"]}
    assert levels == {1: "complete", 2: "locked", 3: "locked", 4: "locked"}
    assert body["build_on_your_own"] is True and body["free_mode"] is False
    assert body["homes"][0]["id"] == first_id and body["homes"][0]["is_complete"] is True

    home = client.get("/api/owl-builders/homes/" + first_id, headers=_headers(token))
    assert home.status_code == 200
    payload = home.get_json()["home"]
    assert payload["camera"] == "inside"
    assert payload["exterior_style"] is None
    assert len(payload["pieces"]) == 7

    stranger = secrets.token_urlsafe(32)
    assert client.get("/api/owl-builders/homes/" + first_id, headers=_headers(stranger)).status_code == 404
    stolen = client.post(
        "/api/owl-builders/step",
        json={"session_id": finished["session_id"], "action": "place", "piece": rules.offer_for("wall_1")},
        headers=_headers(stranger, finished["csrf_token"]),
    )
    assert stolen.status_code == 404

    back = _start(client, token).get_json()
    assert back["home_id"] == first_id and back["step"] == "celebrate" and back["camera"] == "inside"

    locked = _step(client, token, back, {"action": "free", "free_camera": True, "mode": "free"})
    assert locked.status_code == 403
    assert locked.get_json()["free_mode"] is False
    again = client.get("/api/owl-builders/progress", headers=_headers(token)).get_json()
    assert {item["level"]: item["status"] for item in again["levels"]}[4] == "locked"

    replay = _start(client, token, replay=True)
    assert replay.status_code == 200
    fresh = replay.get_json()
    assert fresh["step"] == "intro" and fresh["home_id"] != first_id
    assert fresh["build_on_your_own"] is False and fresh["guided_only"] is True
    homes = client.get("/api/owl-builders/progress", headers=_headers(token)).get_json()["homes"]
    assert len(homes) == 2
    assert homes[0]["id"] == first_id and homes[0]["is_complete"] is True
    assert homes[1]["is_complete"] is False


def test_step_rate_limit(game, monkeypatch):
    client = game
    monkeypatch.setattr("lesson_platform.owl_builders_http.STEP_LIMIT", 2)
    ratelimit.reset()
    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    assert _step(client, token, view, {"action": "continue"}).status_code == 200
    assert _step(client, token, view, {"action": "continue"}).status_code == 200
    blocked = _step(client, token, view, {"action": "continue"})
    assert blocked.status_code == 429
    assert blocked.get_json()["error"] == "too_many"
    assert "Set-Cookie" not in blocked.headers
