"""Owl Builders HTTP. Talks only to TEST_DATABASE_URL, never DATABASE_URL."""

import hashlib
import json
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
        json={"replay": replay},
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
        assert view["ok"] is True and view["step"] == "base"
    while view["step"] != "celebrate":
        offer = view["offer"]
        placed = _step(client, token, view, {"action": "place", "piece": offer})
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
    assert token not in caplog.text
    assert "203.0.113.9" not in caplog.text

    skipped = _step(client, token, view, {
        "action": "place",
        "piece": rules.offer_for("roof_3"),
    })
    assert skipped.status_code == 200
    assert skipped.get_json()["ok"] is False
    assert skipped.get_json()["step"] == "intro"
    smuggled = _step(client, token, view, {
        "action": "place",
        "step": "celebrate",
        "piece": rules.offer_for("roof_3"),
        "level": 4,
        "build_on_your_own": True,
        "name": "Bob",
    })
    assert smuggled.status_code == 400
    assert smuggled.get_json()["error"] == "unknown_field"

    moved = _step(client, token, view, {"action": "continue"})
    view = moved.get_json()
    assert view["step"] == "base"
    near = dict(view["offer"])
    near["x"] = 0.4
    snapped = _step(client, token, view, {"action": "place", "piece": near})
    assert snapped.get_json()["ok"] is True
    assert snapped.get_json()["pieces"][0]["x"] == 0
    view = snapped.get_json()
    assert view["step"] == "step"

    resumed = _start(client, token).get_json()
    assert resumed["resumed"] is True
    assert resumed["step"] == "step"
    assert resumed["last_finished_step"] == "base"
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
            "SELECT anon_token_hash FROM game_players"
        ).fetchone()
        assert row[0] == hashlib.sha256(token.encode("utf-8")).hexdigest()
        assert token not in row[0]
        columns = {
            item[0]
            for item in conn.execute(
                """
                SELECT column_name FROM information_schema.columns
                WHERE table_name = 'game_players'
                """
            ).fetchall()
        }
        assert "account_id" not in columns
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
    assert "next_level" not in finished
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
    assert len(payload["pieces"]) == 6

    stranger = secrets.token_urlsafe(32)
    assert client.get("/api/owl-builders/homes/" + first_id, headers=_headers(stranger)).status_code == 404
    stolen = client.post(
        "/api/owl-builders/step",
        json={"session_id": finished["session_id"], "action": "place", "piece": rules.offer_for("base")},
        headers=_headers(stranger, finished["csrf_token"]),
    )
    assert stolen.status_code == 404

    back = _start(client, token).get_json()
    assert back["home_id"] == first_id and back["step"] == "celebrate" and back["camera"] == "inside"

    locked = _step(client, token, back, {"action": "free"})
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


def test_title_and_name_are_rejected_and_not_stored(game):
    client = game
    token = secrets.token_urlsafe(32)
    rejected = client.post(
        "/api/owl-builders/session",
        json={"replay": False, "title": "Alice", "name": "Bob"},
        headers=_headers(token),
    )
    assert rejected.status_code == 400
    assert rejected.get_json()["error"] == "unknown_field"
    assert rejected.get_json()["hint"] == "try_again"
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 0
    view = _start(client, token).get_json()
    titled = _step(client, token, view, {"action": "continue", "title": "Alice", "name": "Bob"})
    assert titled.status_code == 400
    assert titled.get_json()["error"] == "unknown_field"
    moved = _step(client, token, view, {"action": "continue"})
    assert moved.status_code == 200
    view = moved.get_json()
    extra = dict(view["offer"])
    extra["name"] = "Bob"
    bad_piece = _step(client, token, view, {"action": "place", "piece": extra})
    assert bad_piece.status_code == 400
    with psycopg.connect(DSN) as conn:
        titles = [row[0] for row in conn.execute("SELECT title FROM game_homes").fetchall()]
        assert titles and "Alice" not in titles
        stored = " ".join(row[0] for row in conn.execute("SELECT pieces::text FROM game_homes").fetchall())
        assert "Alice" not in stored and "Bob" not in stored


def test_delete_is_confirmed_and_cannot_erase_another_player(game):
    client = game
    owner = secrets.token_urlsafe(32)
    other = secrets.token_urlsafe(32)
    view = _start(client, owner).get_json()
    home_id = view["home_id"]
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("UPDATE game_players SET last_seen_at = NOW() - INTERVAL '5 days'")
    assert client.get("/api/owl-builders/progress", headers=_headers(owner)).status_code == 200
    with psycopg.connect(DSN) as conn:
        assert conn.execute(
            "SELECT last_seen_at > NOW() - INTERVAL '1 minute' FROM game_players"
        ).fetchone()[0] is True
    assert client.get("/api/owl-builders/homes/" + home_id, headers=_headers(other)).status_code == 404
    stolen = client.post(
        "/api/owl-builders/step",
        json={"session_id": view["session_id"], "action": "continue"},
        headers=_headers(other, view["csrf_token"]),
    )
    assert stolen.status_code == 404
    other_delete = client.post(
        "/api/owl-builders/delete",
        json={"confirm": True},
        headers=_headers(other),
    )
    assert other_delete.status_code == 200
    assert other_delete.get_json() == {"ok": True}
    assert client.get("/api/owl-builders/homes/" + home_id, headers=_headers(owner)).status_code == 200
    unnamed = client.post(
        "/api/owl-builders/delete",
        json={"confirm": True, "name": "Bob"},
        headers=_headers(owner),
    )
    assert unnamed.status_code == 400
    unconfirmed = client.post(
        "/api/owl-builders/delete",
        json={"confirm": False},
        headers=_headers(owner),
    )
    assert unconfirmed.status_code == 400
    deleted = client.post(
        "/api/owl-builders/delete",
        json={"confirm": True},
        headers=_headers(owner),
    )
    assert deleted.status_code == 200
    assert deleted.get_json() == {"ok": True}
    assert "Set-Cookie" not in deleted.headers
    assert client.get("/api/owl-builders/homes/" + home_id, headers=_headers(owner)).status_code == 404
    again = client.post(
        "/api/owl-builders/delete",
        json={"confirm": True},
        headers=_headers(owner),
    )
    assert again.status_code == 200
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 0


def test_retention_purges_only_stale_players(game, monkeypatch):
    client = game
    monkeypatch.setenv("OWL_BUILDERS_RETENTION_MONTHS", "0")
    assert store.retention_months() == 1
    monkeypatch.setenv("OWL_BUILDERS_RETENTION_MONTHS", "nope")
    assert store.retention_months() == 12
    monkeypatch.setenv("OWL_BUILDERS_RETENTION_MONTHS", "12")
    stale = secrets.token_urlsafe(32)
    recent = secrets.token_urlsafe(32)
    _start(client, stale)
    _start(client, recent)
    stale_hash = hashlib.sha256(stale.encode("utf-8")).hexdigest()
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(
            """
            UPDATE game_players
            SET last_seen_at = NOW() - INTERVAL '13 months'
            WHERE anon_token_hash = %s
            """,
            (stale_hash,),
        )
    removed = store.run_retention(force=True)
    assert removed == (0, 1)
    assert client.get("/api/owl-builders/progress", headers=_headers(recent)).status_code == 200
    progress = client.get("/api/owl-builders/progress", headers=_headers(recent)).get_json()
    assert len(progress["homes"]) == 1
    assert client.get("/api/owl-builders/progress", headers=_headers(stale)).get_json()["homes"] == []


def test_error_logs_omit_the_token_and_its_hash(game, monkeypatch, caplog):
    import logging
    client = game
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()

    def explode(*args, **kwargs):
        raise RuntimeError("boom " + token + " " + digest)

    monkeypatch.setattr(store, "start_session", explode)
    with caplog.at_level(logging.DEBUG):
        response = client.post(
            "/api/owl-builders/session",
            json={"replay": False},
            headers=_headers(token),
        )
    assert response.status_code == 503
    assert token not in caplog.text
    assert digest not in caplog.text
    assert "RuntimeError" in caplog.text


def test_a_failed_retention_run_is_retried(game, monkeypatch):
    client = game
    store._last_retention = 0.0
    calls = {"n": 0}
    real_borrow = store._borrow

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("retention down")
        return real_borrow(*args, **kwargs)

    monkeypatch.setattr(store, "_borrow", flaky)
    assert store.run_retention() is None
    assert store._last_retention == 0.0
    assert calls["n"] == 1
    removed = store.run_retention()
    assert removed == (0, 0)
    assert store._last_retention > 0
    # The successful stamp blocks another pass until the day elapses.
    assert store.run_retention() is None
    store._last_retention = 0.0
    token = secrets.token_urlsafe(32)
    assert _start(client, token).status_code == 200


def test_retention_loop_retries_on_the_next_hourly_tick(game, monkeypatch):
    from lesson_platform import owl_builders_http as game_http

    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(store, "_retention_now", lambda: clock["now"])
    store._last_retention = 0.0
    borrows = {"n": 0}
    real_borrow = store._borrow

    def flaky(*args, **kwargs):
        borrows["n"] += 1
        if borrows["n"] == 1:
            raise RuntimeError("retention down")
        return real_borrow(*args, **kwargs)

    monkeypatch.setattr(store, "_borrow", flaky)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)

    game_http._retention_loop(fake_sleep, ticks=3)
    assert sleeps == [store._RETENTION_TICK_S, store._RETENTION_TICK_S]
    assert store._RETENTION_TICK_S < store._RETENTION_INTERVAL_S
    # Tick 1 failed and did not stamp. Tick 2 succeeded. Tick 3 did not touch the database.
    assert borrows["n"] == 2
    assert store._last_retention == clock["now"]
    assert store.run_retention() is None
    assert borrows["n"] == 2
    clock["now"] += store._RETENTION_INTERVAL_S - 1
    assert store.run_retention() is None
    assert borrows["n"] == 2
    clock["now"] += 1
    assert store.run_retention() == (0, 0)
    assert borrows["n"] == 3
    store._last_retention = 0.0


def test_test_database_is_refused_when_database_url_is_set(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://127.0.0.1:9/not-the-test-db")
    monkeypatch.setenv("OWL_BUILDERS_USE_TEST_DATABASE", "1")
    monkeypatch.setenv("TEST_DATABASE_URL", DSN)
    store.close_test_database()
    store.mark_app_schema_ready(False)
    try:
        with pytest.raises(store.StoreUnavailable):
            store._borrow()
        assert store._pool is None
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("OWL_BUILDERS_USE_TEST_DATABASE", raising=False)
        store.mark_app_schema_ready(False)


def test_resume_restores_pieces_title_level_and_step(game):
    client = game
    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    title = view["home_title"]
    home_id = view["home_id"]
    moved = _step(client, token, view, {"action": "continue"})
    assert moved.status_code == 200
    view = moved.get_json()
    placed = _step(client, token, view, {"action": "place", "piece": view["offer"]})
    assert placed.status_code == 200
    view = placed.get_json()
    assert view["step"] == "step"
    assert len(view["pieces"]) == 1
    progress = client.get("/api/owl-builders/progress", headers=_headers(token)).get_json()
    levels = {item["level"]: item["status"] for item in progress["levels"]}
    assert levels[1] == "in_progress"

    resumed = _start(client, token, replay=False).get_json()
    assert resumed["resumed"] is True
    assert resumed["step"] == "step"
    assert resumed["home_title"] == title
    assert resumed["home_id"] == home_id
    assert resumed["pieces"] == view["pieces"]
    assert resumed["level_status"] == "in_progress"
    again = client.get("/api/owl-builders/progress", headers=_headers(token)).get_json()
    assert {item["level"]: item["status"] for item in again["levels"]} == levels


def test_start_fresh_confirm_keeps_or_wipes_the_save(game):
    client = game
    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    home_id = view["home_id"]
    moved = _step(client, token, view, {"action": "continue"}).get_json()
    placed = _step(client, token, moved, {"action": "place", "piece": moved["offer"]}).get_json()
    pieces = placed["pieces"]

    unconfirmed = client.post(
        "/api/owl-builders/delete",
        json={"confirm": False},
        headers=_headers(token),
    )
    assert unconfirmed.status_code == 400
    missing = client.post(
        "/api/owl-builders/delete",
        json={},
        headers=_headers(token),
    )
    assert missing.status_code == 400
    kept = _start(client, token).get_json()
    assert kept["home_id"] == home_id
    assert kept["step"] == "step"
    assert kept["pieces"] == pieces
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 1

    deleted = client.post(
        "/api/owl-builders/delete",
        json={"confirm": True},
        headers=_headers(token),
    )
    assert deleted.status_code == 200
    assert deleted.get_json() == {"ok": True}
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM game_level_progress").fetchone()[0] == 0
    fresh = _start(client, token).get_json()
    assert fresh["step"] == "intro"
    assert fresh["pieces"] == []
    assert fresh["home_id"] != home_id
    assert fresh["level_status"] == "in_progress"
    assert fresh["resumed"] is False


def test_save_check_does_not_create_a_player_or_count_as_play(game):
    client = game
    stranger = secrets.token_urlsafe(32)
    empty = client.get("/api/owl-builders/progress?touch=0", headers=_headers(stranger))
    assert empty.status_code == 200
    assert empty.get_json()["ok"] is True
    assert empty.get_json()["homes"] == []
    plain = client.get("/api/owl-builders/progress", headers=_headers(stranger))
    assert plain.status_code == 200
    assert plain.get_json()["homes"] == []
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 0

    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    moved = _step(client, token, view, {"action": "continue"}).get_json()
    assert _step(client, token, moved, {"action": "place", "piece": moved["offer"]}).status_code == 200
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("UPDATE game_players SET last_seen_at = NOW() - INTERVAL '5 days'")
        before = conn.execute("SELECT last_seen_at FROM game_players").fetchone()[0]
    peeked = client.get("/api/owl-builders/progress?touch=0", headers=_headers(token))
    assert peeked.status_code == 200
    assert len(peeked.get_json()["homes"]) == 1
    with psycopg.connect(DSN) as conn:
        assert conn.execute("SELECT last_seen_at FROM game_players").fetchone()[0] == before
    assert client.get("/api/owl-builders/progress", headers=_headers(token)).status_code == 200
    with psycopg.connect(DSN) as conn:
        assert conn.execute(
            "SELECT last_seen_at > NOW() - INTERVAL '1 minute' FROM game_players"
        ).fetchone()[0] is True


def test_start_screen_waits_for_a_choice_and_creates_no_token(game):
    playwright = pytest.importorskip("playwright.sync_api")
    import threading
    from werkzeug.serving import make_server
    import app as app_module

    server = make_server("127.0.0.1", 0, app_module.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%s/play/owl-builders" % server.server_port
    shots = "/tmp/owl-builders-start"
    os.makedirs(shots, exist_ok=True)
    try:
        with playwright.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(headless=True)
            except Exception as exc:
                pytest.skip("Chromium is not available: " + type(exc).__name__)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            calls = []
            page.on("request", lambda req: calls.append(req.method + " " + req.url))

            page.goto(base, wait_until="networkidle")
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('help you build') !== -1"
            )
            assert page.evaluate("localStorage.getItem('owl-builders-player')") is None
            assert page.locator("#start-resume").is_hidden()
            assert page.locator("#start-fresh").is_hidden()
            assert page.locator("#start-play").is_visible()
            assert not any("/api/owl-builders/session" in item for item in calls)
            page.screenshot(path=shots + "/no-save.png")

            empty_token = secrets.token_urlsafe(32)
            page.evaluate("(token) => localStorage.setItem('owl-builders-player', token)", empty_token)
            calls.clear()
            page.reload(wait_until="networkidle")
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('help you build') !== -1"
            )
            assert page.evaluate("localStorage.getItem('owl-builders-player')") == empty_token
            assert page.locator("#start-resume").is_hidden()
            assert not any("/api/owl-builders/session" in item for item in calls)
            assert any("/api/owl-builders/progress?touch=0" in item for item in calls)
            with psycopg.connect(DSN) as conn:
                assert conn.execute("SELECT count(*) FROM game_players").fetchone()[0] == 0

            token = secrets.token_urlsafe(32)
            view = _start(game, token).get_json()
            title = view["home_title"]
            home_id = view["home_id"]
            moved = _step(game, token, view, {"action": "continue"}).get_json()
            placed = _step(game, token, moved, {"action": "place", "piece": moved["offer"]}).get_json()
            page.evaluate("(token) => localStorage.setItem('owl-builders-player', token)", token)
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#start-resume", state="visible")
            assert page.locator("#start-play").is_hidden()
            assert page.locator("#start-fresh").is_visible()
            assert title in page.locator("#start-note").inner_text()
            assert page.locator("#caption").inner_text() == "You have a home saved here."
            page.screenshot(path=shots + "/resume.png")

            page.locator("#start-fresh").click()
            page.wait_for_selector("#fresh-yes", state="visible")
            assert page.locator("#start-screen").is_hidden()
            assert page.locator("#caption").inner_text() == "Start fresh erases the homes you saved."
            assert page.locator("#fresh-note").inner_text() == "This erases the homes you saved."
            page.screenshot(path=shots + "/fresh-confirm.png")
            with psycopg.connect(DSN) as conn:
                assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 1
            page.locator("#fresh-no").click()
            page.wait_for_selector("#start-resume", state="visible")
            assert page.locator("#fresh-confirm").is_hidden()
            kept = _start(game, token).get_json()
            assert kept["home_id"] == home_id
            assert kept["pieces"] == placed["pieces"]
            assert kept["step"] == "step"

            def fail_delete(route):
                route.fulfill(status=503, content_type="application/json", body='{"ok": false}')

            page.route("**/api/owl-builders/delete", fail_delete)
            page.locator("#start-fresh").click()
            page.locator("#fresh-yes").click()
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('still here') !== -1"
            )
            assert page.locator("#start-resume").is_visible()
            with psycopg.connect(DSN) as conn:
                assert conn.execute("SELECT count(*) FROM game_homes").fetchone()[0] == 1
            page.unroute("**/api/owl-builders/delete", fail_delete)

            page.locator("#start-fresh").click()
            with page.expect_response(lambda response: response.request.method == "POST" and response.url.endswith("/api/owl-builders/session")):
                page.locator("#fresh-yes").click()
            page.wait_for_function(
                "() => document.getElementById('start-screen').hidden && !document.getElementById('plan-icons').hidden"
            )
            fresh = game.get("/api/owl-builders/progress", headers=_headers(token)).get_json()
            assert len(fresh["homes"]) == 1
            assert fresh["homes"][0]["id"] != home_id
            assert fresh["homes"][0]["is_complete"] is False
            assert fresh["homes"][0]["piece_count"] == 0
            browser.close()
    finally:
        server.shutdown()


def test_lets_build_reaches_the_first_wall_and_mute_pauses_audio(game):
    """#start-play enters the guided build. Mute pauses the clip that is playing."""
    playwright = pytest.importorskip("playwright.sync_api")
    import threading
    from urllib.parse import urlsplit
    from werkzeug.serving import make_server
    import app as app_module

    server = make_server("127.0.0.1", 0, app_module.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%s" % server.server_port
    origin = urlsplit(base).scheme + "://" + urlsplit(base).netloc
    try:
        with playwright.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(headless=True)
            except Exception as exc:
                pytest.skip("Chromium is not available: " + type(exc).__name__)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.add_init_script("""
              const Orig = window.Audio;
              window.__audios = [];
              window.Audio = function(src) {
                const audio = new Orig(src);
                const play = audio.play.bind(audio);
                const pause = audio.pause.bind(audio);
                audio.play = function() { return play(); };
                audio.pause = function() { audio.__paused = true; return pause(); };
                window.__audios.push(audio);
                return audio;
              };
            """)
            seen = []
            page.on("request", lambda req: seen.append(req.url))
            page.goto(base + "/play/owl-builders", wait_until="networkidle")
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('help you build') !== -1"
            )
            assert page.locator("#replay").is_hidden()
            assert page.locator("#mute").is_hidden()
            assert page.locator("#delete-builds").is_visible()
            assert page.locator("#start-play").is_visible()
            logo = page.locator("img.owl")
            assert "owl-cutout.png" in logo.get_attribute("src")
            assert logo.evaluate("img => img.naturalWidth") > 0
            assert "/static/fonts/fonts.css" in page.content()
            page.evaluate("() => document.fonts.ready")
            families = page.evaluate("""() => ({
              title: getComputedStyle(document.querySelector('h1')).fontFamily,
              body: getComputedStyle(document.body).fontFamily
            })""")
            assert "Baloo" in families["title"]
            assert "Nunito" in families["body"]

            def fail_session(route):
                route.fulfill(
                    status=503,
                    content_type="application/json",
                    body='{"ok":false,"error":"unavailable"}',
                )

            page.route("**/api/owl-builders/session", fail_session)
            page.locator("#start-play").click()
            page.wait_for_function(
                "() => document.getElementById('start-note').textContent.indexOf('Let\\'s build') !== -1"
            )
            assert page.locator("#start-screen").is_visible()
            page.unroute("**/api/owl-builders/session", fail_session)

            page.locator("#start-play").click()
            page.wait_for_function(
                "() => document.getElementById('start-screen').hidden"
                " && document.getElementById('step-label').textContent === 'Plan the nest'"
                " && !document.getElementById('plan-icons').hidden"
            )
            assert page.locator("#replay").is_visible()
            assert page.locator("#mute").is_visible()
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('Moon Nest') !== -1"
                " || document.getElementById('caption').textContent.indexOf('order we build') !== -1"
            )
            assert not any(url.endswith((".opus", ".mp3")) for url in seen)
            assert page.evaluate("() => (window.__audios || []).length === 0")
            page.locator("#mute").click()
            assert page.locator("#mute").get_attribute("aria-pressed") == "true"
            assert page.locator("#mute").inner_text().strip() == "Unmute"
            page.locator("#stop-voice").click()
            page.locator("#mute").click()
            assert page.locator("#mute").get_attribute("aria-pressed") == "false"
            page.locator("#replay").click()
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('Moon Nest') !== -1"
            )
            assert not any(url.endswith((".opus", ".mp3")) for url in seen)
            page.locator('[data-plan="wall"]').click()
            page.wait_for_function(
                "() => document.getElementById('level1-owl').dataset.mood === 'owl-tilt'"
            )
            for plan in ("base", "step", "wall"):
                page.locator('[data-plan="%s"]' % plan).click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Foundation base'"
            )
            page.locator('[data-piece="round"]').click()
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('rolls away') !== -1"
            )

            def seat(piece, moves, turns=0):
                page.locator('[data-piece="%s"]' % piece).first.click()
                page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
                for _ in range(turns):
                    page.locator("#rotate-piece").click()
                for _ in range(moves):
                    page.locator("#move-right").click()
                page.locator("#place-piece").click()

            seat("base", 1)
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'The steps'"
            )
            seat("step", 1)
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Glass wall'"
            )
            page.locator('[data-piece="notched_wall"]').click()
            page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
            page.locator("#move-right").click()
            page.locator("#move-right").click()
            page.locator("#place-piece").click()
            page.wait_for_function(
                "() => document.getElementById('slot-glow').dataset.glow === 'pale'"
                " && document.getElementById('step-label').textContent === 'Glass wall'"
            )
            page.locator("#rotate-piece").click()
            page.locator("#rotate-piece").click()
            page.locator("#rotate-piece").click()
            page.locator("#place-piece").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Roof piece one'"
            )
            seat("roof", 0)
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Roof piece two'"
            )
            seat("roof", 1)
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Roof piece three'"
            )
            seat("roof", 2)
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Your home'"
            )
            assert page.locator("#place-piece").is_hidden()
            assert page.locator("#complete-badge").is_visible()
            assert page.locator("#tiny-egg").is_visible()
            assert page.locator(".leaf-bed").is_visible()
            assert page.locator("#own").is_visible()
            page.locator("#delete-builds").click()
            page.locator("#delete-yes").click()
            page.wait_for_function(
                "() => !document.getElementById('start-screen').hidden"
                " && document.getElementById('caption').textContent.indexOf('deleted') !== -1"
            )
            assert page.locator("#start-play").is_visible()
            assert any("/static/fonts/" in url and url.endswith(".woff2") for url in seen)
            assert any(url.endswith("/static/brand/owl-cutout.png") for url in seen)
            for url in seen:
                assert urlsplit(url).scheme + "://" + urlsplit(url).netloc == origin, url
                assert "fonts.googleapis.com" not in url
                assert "fonts.gstatic.com" not in url
            browser.close()
    finally:
        server.shutdown()


def test_legacy_level1_sessions_map_instead_of_failing(game):
    client = game
    token = secrets.token_urlsafe(32)
    view = _start(client, token).get_json()
    home_id = view["home_id"]
    session_id = view["session_id"]
    legacy_piece = {"type": "wall", "size_ft": 20, "x": 0, "y": 0, "rotation": 0}
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(
            "UPDATE game_homes SET pieces = %s::jsonb WHERE id = %s",
            (json.dumps([legacy_piece]), home_id),
        )
        conn.execute(
            "UPDATE game_sessions SET current_step = 'wall_2' WHERE id = %s",
            (session_id,),
        )
    resumed = _start(client, token)
    assert resumed.status_code == 200
    body = resumed.get_json()
    assert body["ok"] is True
    assert body["step"] == "step"
    assert body["offer"]["type"] == "step"
    placed = _step(client, token, body, {
        "action": "place",
        "piece": {"type": "wall", "size_ft": 20, "x": 20, "y": 0, "rotation": 90},
    })
    assert placed.status_code == 200
    nxt = placed.get_json()
    assert nxt["ok"] is True
    assert nxt["step"] == "notched_wall"
    progress = client.get("/api/owl-builders/progress", headers=_headers(token))
    assert progress.status_code == 200
    indexed = _step(client, token, nxt, {"action": "place", "piece": nxt["offer"]})
    assert indexed.status_code == 200
    assert indexed.get_json()["ok"] is True


def test_game_transaction_timeouts_do_not_cover_lesson_queries():
    import inspect
    source = inspect.getsource(store._tx)
    assert "statement_timeout = '3s'" in source
    assert "lock_timeout = '1s'" in source
    assert "ensure_schema" not in source
    module = inspect.getsource(store)
    assert "no analytics" in module
    assert "no A/B tests" in module
