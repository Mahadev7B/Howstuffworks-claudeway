"""Playwright coverage for the Level 1 Moon Nest character build."""

import os
import secrets
import threading

import psycopg
import pytest

from lesson_platform import owl_builders as rules
from lesson_platform import owl_builders_store as store
from lesson_platform import ratelimit

DSN = os.getenv("TEST_DATABASE_URL", "postgresql:///owl_builders_test")


@pytest.fixture
def game(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-moon")
    try:
        psycopg.connect(DSN, connect_timeout=3).close()
    except Exception as exc:
        pytest.skip("throwaway Postgres is not available: " + type(exc).__name__)
    import app as app_module
    app_module.app.config.update(TESTING=True)
    ratelimit.reset()
    store.use_test_database(DSN)
    store.reset_rows()
    yield app_module.app
    ratelimit.reset()


def _page(game):
    playwright = pytest.importorskip("playwright.sync_api")
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, game, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pw = playwright.sync_playwright().start()
    try:
        browser = pw.chromium.launch(headless=True)
    except Exception as exc:
        pw.stop()
        server.shutdown()
        pytest.skip("Chromium is not available: " + type(exc).__name__)
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    return server, pw, browser, page, "http://127.0.0.1:%s/play/owl-builders" % server.server_port


def _close(server, pw, browser):
    browser.close()
    pw.stop()
    server.shutdown()


def _start_build(page, url):
    page.goto(url, wait_until="networkidle")
    page.locator("#start-play").click()
    page.wait_for_function(
        "() => document.getElementById('start-screen').hidden"
        " && !document.getElementById('plan-icons').hidden"
    )


def _plan(page):
    page.locator('[data-plan="wall"]').click()
    page.wait_for_function("() => document.getElementById('level1-owl').dataset.mood === 'owl-tilt'")
    for name in ("base", "step", "wall"):
        page.locator('[data-plan="%s"]' % name).click()
    page.wait_for_function(
        "() => document.getElementById('step-label').textContent === 'Foundation base'"
    )


def _box_ok(page, selector):
    box = page.locator(selector).bounding_box()
    assert box is not None
    assert box["width"] >= 60 and box["height"] >= 60


def test_planning_archive_controls_and_level_clear(game):
    server, pw, browser, page, url = _page(game)
    try:
        stale_audio = []
        page.on("request", lambda request: stale_audio.append(request.url) if request.url.endswith((".opus", ".mp3")) else None)
        _start_build(page, url)
        assert "level1-empty.png" in (page.locator("#level1-art").get_attribute("src") or "")
        assert page.locator("#plan-icons .plan-icon").count() == 3
        assert page.locator("#level1-owl").is_visible()
        assert page.locator("#carry-piece").is_hidden()
        assert "order we build" in page.locator("#plan-prompt").inner_text()
        assert page.locator("#delete-builds").is_visible()
        header = page.locator(".topbar").bounding_box()
        delete = page.locator("#delete-builds").bounding_box()
        assert header and delete and delete["y"] > header["y"] + header["height"]
        _plan(page)

        page.locator('[data-piece="round"]').click()
        page.wait_for_function(
            "() => document.getElementById('caption').textContent.indexOf('rolls away') !== -1"
        )
        assert page.locator('[data-piece="base"]').is_visible()
        assert page.locator('[data-piece="step"]').is_visible()
        assert page.locator('[data-piece="notched_wall"]').is_visible()
        wall_html = page.locator('[data-piece="notched_wall"] .shape-wall').inner_html()
        assert "notch" in wall_html
        assert "triangle" not in wall_html and "wedge" not in wall_html

        for selector in ("#move-left", "#move-right", "#place-piece"):
            _box_ok(page, selector)
        slot = page.locator("#slot-glow")
        house = page.locator("#level1-art").bounding_box()
        for selector in ("#piece-archive", "#touch-pad"):
            dock = page.locator(selector).bounding_box()
            assert dock and house
            assert dock["y"] >= house["y"] + house["height"] * 0.72

        page.locator('[data-piece="base"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        page.locator("#place-piece").click()
        page.wait_for_function(
            "() => document.getElementById('slot-glow').dataset.glow === 'pale'"
            " && document.getElementById('level1-owl').dataset.mood === 'owl-shake'"
            " && document.getElementById('step-label').textContent === 'Foundation base'"
        )
        page.keyboard.press("ArrowRight")
        page.wait_for_function("() => document.getElementById('slot-glow').dataset.glow === 'amber'")
        page.keyboard.press("ArrowUp")
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'The steps'"
            " && document.getElementById('level1-art').getAttribute('src').indexOf('level1-foundation.png') !== -1"
        )

        page.locator('[data-piece="step"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        page.keyboard.press("d")
        page.keyboard.press(" ")
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'Glass wall'"
            " && document.getElementById('level1-art').getAttribute('src').indexOf('level1-base.png') !== -1"
        )

        _box_ok(page, "#rotate-piece")
        page.locator('[data-piece="notched_wall"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        assert page.locator("#carry-piece").get_attribute("data-kind") == "notched_wall"
        assert page.locator("#carry-piece .carry-notch").is_visible()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowUp")
        page.wait_for_function(
            "() => document.getElementById('slot-glow').dataset.glow === 'pale'"
            " && document.getElementById('step-label').textContent === 'Glass wall'"
        )
        page.keyboard.press("r")
        page.keyboard.press("r")
        page.keyboard.press("r")
        page.wait_for_function("() => document.getElementById('slot-glow').dataset.glow === 'amber'")
        page.locator("#place-piece").click()
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'Roof piece one'"
        )
        assert page.locator(".roof-piece").count() == 3
        assert page.locator('[data-piece="round"]').is_hidden()
        page.keyboard.press("w")
        page.wait_for_function("() => document.getElementById('level1-owl').dataset.mood === 'owl-forward'")
        page.keyboard.press("s")
        page.wait_for_function("() => document.getElementById('level1-owl').dataset.mood === 'owl-back'")
        page.keyboard.press("a")
        page.wait_for_function("() => document.getElementById('level1-owl').dataset.mood === 'owl-left'")
        page.keyboard.press("d")
        page.wait_for_function("() => document.getElementById('level1-owl').dataset.mood === 'owl-right'")

        page.locator('.roof-piece[data-roof="1"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        page.locator("#place-piece").click()
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'Roof piece two'"
            " && document.getElementById('level1-art').getAttribute('src').indexOf('level1-roof-1.png') !== -1"
        )
        page.locator('.roof-piece[data-roof="2"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        page.locator("#move-right").click()
        page.locator("#place-piece").click()
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'Roof piece three'"
            " && document.getElementById('level1-art').getAttribute('src').indexOf('level1-roof-2.png') !== -1"
        )
        page.locator('.roof-piece[data-roof="3"]').click()
        page.wait_for_function("() => !document.getElementById('carry-piece').hidden")
        page.locator("#move-right").click()
        page.locator("#move-right").click()
        page.locator("#place-piece").click()
        page.wait_for_function(
            "() => document.getElementById('step-label').textContent === 'Your home'"
        )
        assert page.locator(".leaf-bed").is_visible()
        assert page.locator(".twig-table").is_visible()
        assert page.locator(".firefly-lantern").is_visible()
        assert page.locator("#tiny-egg").is_visible()
        assert page.locator("#complete-badge").is_visible()
        assert page.locator("#moon-dust").is_visible()
        body = page.inner_text("body").lower()
        assert "score" not in body
        assert "timer" not in body
        page.locator("#mute").click()
        assert page.locator("#mute").get_attribute("aria-pressed") == "true"
        page.locator("#stop-voice").click()
        assert page.locator("#hoot-cue").is_hidden()
        assert page.evaluate("() => typeof (window.AudioContext || window.webkitAudioContext) === 'function'")
        badge = page.locator("#complete-badge").bounding_box()
        owl = page.locator("#level1-owl").bounding_box()
        stage = page.locator(".stage").bounding_box()
        bed = page.locator(".leaf-bed").bounding_box()
        egg = page.locator("#tiny-egg").bounding_box()
        assert badge and owl and stage and bed and egg
        assert owl["y"] >= stage["y"] + stage["height"] * 0.15
        assert badge["x"] > owl["x"] + owl["width"] or badge["y"] + badge["height"] < owl["y"]
        assert bed["y"] > stage["y"] + stage["height"] * 0.35
        assert egg["y"] > stage["y"] + stage["height"] * 0.35
        assert page.locator(".dust-bit").count() >= 8
        assert stale_audio == []
        assert page.evaluate("() => Array.from(document.querySelectorAll('audio')).every((node) => node.paused)")
    finally:
        _close(server, pw, browser)


def test_mobile_touch_targets_stay_large(game):
    server, pw, browser, page, url = _page(game)
    try:
        page.set_viewport_size({"width": 390, "height": 844})
        _start_build(page, url)
        _plan(page)
        for selector in ("#move-left", "#move-right", "#place-piece"):
            _box_ok(page, selector)
        page.locator('[data-piece="base"]').click()
        page.wait_for_function("() => !document.getElementById('slot-glow').hidden")
        slot = page.locator("#slot-glow").bounding_box()
        stage = page.locator(".stage").bounding_box()
        assert slot and stage
        assert slot["width"] > 20 and slot["height"] > 10
        assert slot["x"] >= stage["x"]
        assert slot["y"] >= stage["y"]
        assert slot["x"] + slot["width"] <= stage["x"] + stage["width"]
        assert slot["y"] + slot["height"] <= stage["y"] + stage["height"]
        owl = page.locator("#level1-owl").bounding_box()
        assert owl and owl["width"] > 40
        cue = page.locator("#hoot-cue")
        if cue.is_visible():
            cue_box = cue.bounding_box()
            assert cue_box["x"] >= stage["x"]
            assert cue_box["x"] + cue_box["width"] <= stage["x"] + stage["width"] + 1
    finally:
        _close(server, pw, browser)
