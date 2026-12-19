"""Owl Builders levels 2–4. Level 1 still has to finish before the next home opens."""

import secrets
import threading
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest

from lesson_platform import ratelimit
from lesson_platform import owl_builders_levels as levels
from lesson_platform import owl_builders_store as store
from tests.test_owl_builders_api import DSN, _headers, _play_through, _step

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "correct-horse-battery"


@pytest.fixture
def game(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-levels")
    try:
        psycopg.connect(DSN, connect_timeout=3).close()
    except Exception as exc:
        pytest.skip("throwaway Postgres is not available: " + type(exc).__name__)
    import app as app_module
    app_module.app.config.update(TESTING=True)
    monkeypatch.setitem(app_module.app.config, "SESSION_COOKIE_SECURE", False)
    ratelimit.reset()
    store.use_test_database(DSN)
    store.reset_rows()
    client = app_module.app.test_client()
    yield client
    ratelimit.reset()


def _open(client, token, replay=False, level=None):
    body = {"replay": replay}
    if level is not None:
        body["level"] = level
    response = client.post(
        "/api/owl-builders/session",
        json=body,
        headers=_headers(token),
    )
    assert "Set-Cookie" not in response.headers
    return response


def test_level_steps_move_forward_and_refuse_skips():
    opened = levels.apply_action(2, "intro", "continue")
    assert opened["ok"] is True and opened["next_step"] == "expand"
    assert opened["playlist"] == []
    skipped = levels.apply_action(2, "intro", "place")
    assert skipped["ok"] is False and skipped["next_step"] == "intro"
    assert levels.apply_action(2, "expand", "place")["next_step"] == "stair"
    assert levels.apply_action(2, "stair", "place")["next_step"] == "upper"
    assert levels.apply_action(2, "upper", "place")["next_step"] == "celebrate"
    assert levels.apply_action(2, "celebrate", "place")["ok"] is False
    locked = levels.refuse_free("expand")
    assert locked["status"] == 403 and locked["error"] == "free_mode_locked"


def test_level_three_styles_and_level_four_order():
    assert levels.parse_style("brick") == "brick"
    assert levels.parse_style("marble") is None
    assert levels.parse_style(3) is None
    wrap = levels.apply_action(3, "wrap", "style", "stone")
    assert wrap["ok"] is True and wrap["next_step"] == "wrap"
    assert wrap["exterior_style"] == "stone"
    assert "Stone" in wrap["caption"]
    assert levels.apply_action(3, "wrap", "style", "gold")["ok"] is False
    placed = levels.apply_action(3, "wrap", "place", "nope")
    assert placed["ok"] is True and placed["exterior_style"] == "mixed"
    assert levels.apply_action(3, "intro", "continue")["next_step"] == "wrap"
    assert levels.apply_action(4, "wings", "place")["next_step"] == "garden"
    assert levels.apply_action(4, "garden", "place")["next_step"] == "celebrate"
    view = levels.build_view(
        level=4,
        step="celebrate",
        pieces=[],
        home_id="home",
        home_title="Moon Nest",
        session_id="session",
        csrf="csrf",
        resumed=False,
    )
    assert view["level"] == 4 and view["next_level"] is None
    assert view["free_mode"] is False and view["free_camera"] is False
    assert view["build_on_your_own"] is False and view["camera"] == "inside"
    assert view["playlist"] == []


def _begin(client, token, view):
    if view["step"] == "intro":
        moved = _step(client, token, view, {"action": "continue"})
        assert moved.status_code == 200
        view = moved.get_json()
        assert view["ok"] is True
    return view


def _finish_level(client, token, view):
    view = _begin(client, token, view)
    while view["step"] != "celebrate":
        body = {"action": "place"}
        if view.get("level", 1) >= 3:
            body["exterior_style"] = view.get("exterior_style") or "brick"
        placed = _step(client, token, view, body)
        assert placed.status_code == 200, placed.get_json()
        view = placed.get_json()
        assert view["ok"] is True
    return view


def test_levels_unlock_in_order_and_styles_persist(game):
    client = game
    token = secrets.token_urlsafe(32)
    level1 = _play_through(client, token, _open(client, token).get_json())
    assert level1["level"] == 1 and level1["next_level"] == 2
    assert level1["exterior_style"] is None

    early = _open(client, token, level=4)
    assert early.status_code == 403
    assert early.get_json()["error"] == "level_locked"

    level2 = _finish_level(client, token, _open(client, token, level=2).get_json())
    assert level2["level"] == 2 and level2["step"] == "celebrate"
    assert level2["pieces"] == [] and level2["next_level"] == 3
    assert level2["free_mode"] is False and level2["build_on_your_own"] is False

    level3 = _begin(client, token, _open(client, token, level=3).get_json())
    assert level3["step"] == "wrap"
    stone = _step(client, token, level3, {"action": "style", "exterior_style": "stone"})
    assert stone.get_json()["exterior_style"] == "stone" and stone.get_json()["step"] == "wrap"
    siding = _step(client, token, level3, {"action": "style", "exterior_style": "siding"})
    assert siding.get_json()["exterior_style"] == "siding"
    level3 = _step(client, token, level3, {"action": "place", "exterior_style": "brick"}).get_json()
    assert level3["step"] == "celebrate" and level3["exterior_style"] == "brick"

    again = _open(client, token, level=3).get_json()
    assert again["step"] == "celebrate" and again["exterior_style"] == "brick"
    home = client.get("/api/owl-builders/homes/" + again["home_id"], headers=_headers(token))
    assert home.get_json()["home"]["exterior_style"] == "brick"
    assert home.get_json()["home"]["level"] == 3

    level4 = _finish_level(client, token, _open(client, token, level=4).get_json())
    assert level4["level"] == 4 and level4["step"] == "celebrate" and level4["next_level"] is None
    free = _step(client, token, level4, {"action": "free"})
    assert free.status_code == 403 and free.get_json()["free_mode"] is False

    progress = client.get("/api/owl-builders/progress", headers=_headers(token)).get_json()
    assert {item["level"]: item["status"] for item in progress["levels"]} == {
        1: "complete",
        2: "complete",
        3: "complete",
        4: "complete",
    }
    back = _open(client, token, level=1).get_json()
    assert back["level"] == 1 and back["step"] == "celebrate" and back["home_id"] == level1["home_id"]
    replay = _open(client, token, replay=True, level=4)
    assert replay.status_code == 200
    fresh = replay.get_json()
    assert fresh["step"] == "intro" and fresh["level"] == 4 and fresh["home_id"] != level4["home_id"]


def test_scene_file_builds_every_level_without_a_network():
    text = (ROOT / "static/owl_builders/owl-builders-scene.js").read_text(encoding="utf-8")
    for word in ("makeOwl", "brick", "siding", "stone", "dream", "frost", "uOpacity"):
        assert word in text
    assert "fonts.googleapis.com" not in text
    assert "http://" not in text and "https://" not in text


def test_browser_plays_levels_one_through_four(game, monkeypatch):
    """Password gate, then Level 1 through Level 4, with no cross-origin calls."""
    playwright = pytest.importorskip("playwright.sync_api")
    from werkzeug.serving import make_server
    import app as app_module

    monkeypatch.setenv("SITE_PASSWORD", PASSWORD)
    app_module.reset_site_login_limits()
    server = make_server("127.0.0.1", 0, app_module.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%s" % server.server_port
    origin = urlsplit(base).scheme + "://" + urlsplit(base).netloc
    try:
        with playwright.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--use-gl=angle", "--use-angle=swiftshader"],
                )
            except Exception as exc:
                pytest.skip("Chromium is not available: " + type(exc).__name__)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            urls = []
            page.on("pageerror", lambda err: errors.append("page: " + str(err)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on("request", lambda req: urls.append(req.url))

            page.goto(base + "/play/owl-builders", wait_until="networkidle")
            page.wait_for_selector("#password")
            page.fill("#password", PASSWORD)
            page.locator("button[type=submit]").click()
            page.wait_for_selector("#start-play", state="visible")
            assert "/play/owl-builders" in page.url

            page.locator("#start-play").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Wall one'"
            )
            for label in (
                "Wall two",
                "Wall three",
                "Close the room",
                "The floor",
                "The door",
                "The roof",
                "Your home",
            ):
                page.locator("#place").click()
                page.wait_for_function(
                    "(label) => document.getElementById('step-label').textContent === label",
                    arg=label,
                )
            page.wait_for_function("() => document.querySelector('.game').dataset.phase === 'starter'")
            page.locator("#next-level").click()
            page.wait_for_selector("#begin", state="visible")
            assert "Level 2" in page.locator("#step-label").inner_text()
            page.locator("#begin").click()
            for label in (
                "Level 2 · Downstairs",
                "Level 2 · The upstairs",
                "Level 2 · Glass walls",
                "Level 2 · Your home",
            ):
                page.wait_for_function(
                    "(label) => document.getElementById('step-label').textContent === label",
                    arg=label,
                )
                if "Your home" not in label:
                    page.locator("#place").click()
            page.wait_for_function("() => document.querySelector('.game').dataset.phase === 'twostory'")

            page.locator("#next-level").click()
            page.wait_for_selector("#begin", state="visible")
            page.locator("#begin").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Level 3 · The outside'"
            )
            assert page.locator("#swatches").is_visible()
            for style in ("brick", "siding", "stone"):
                page.locator("#swatch-" + style).click()
                page.wait_for_function(
                    "(style) => document.querySelector('.game').dataset.style === style",
                    arg=style,
                )
                assert page.locator("#swatch-" + style).get_attribute("aria-pressed") == "true"
            page.locator("#swatch-stone").click()
            page.wait_for_function("() => document.querySelector('.game').dataset.style === 'mixed'")
            page.locator("#place").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Level 3 · Your home'"
                " && document.querySelector('.game').dataset.phase === 'wrapped'"
            )

            page.locator("#next-level").click()
            page.wait_for_selector("#begin", state="visible")
            page.locator("#begin").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Level 4 · New wings'"
            )
            page.locator("#place").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Level 4 · The garden'"
                " && document.querySelector('.game').dataset.phase === 'wings'"
            )
            page.locator("#place").click()
            page.wait_for_function(
                "() => document.getElementById('step-label').textContent === 'Level 4 · Your home'"
                " && document.querySelector('.game').dataset.phase === 'dream'"
            )
            assert page.locator("#next-level").is_hidden()
            assert page.locator("#again").is_visible()
            page.wait_for_selector("#level-switch button[data-level='1']", state="visible")
            page.locator("#level-switch button[data-level='1']").click()
            page.wait_for_function(
                "() => document.querySelector('.game').dataset.level === '1'"
                " && document.querySelector('.game').dataset.phase === 'starter'"
            )
            assert errors == []
            assert urls
            for url in urls:
                assert urlsplit(url).scheme + "://" + urlsplit(url).netloc == origin, url
            browser.close()
    finally:
        server.shutdown()
        app_module.reset_site_login_limits()
