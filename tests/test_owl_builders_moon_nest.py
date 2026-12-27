"""Playwright coverage for the Level 1 Moon Nest pick-and-drag build."""

import os
import threading
import time

import psycopg
import pytest

from lesson_platform import owl_builders_store as store
from lesson_platform import ratelimit

DSN = os.getenv("TEST_DATABASE_URL", "postgresql:///owl_builders_test")

BASE_LINE = "Okay, now you have chosen the base first. So drag and drop it on the base."
STEP_LINE = "Okay, now you chose the step. So drag and drop it on the step."
WALL_LINE = "Okay, now you chose the wall. Now drag and drop it on any of the walls."
ROOF_LINE = "Okay, now you chose a roof piece. So drag and drop it on the roof."
MISS_LINE = "Almost. Drag it onto its spot on the nest."
DONE_LINE = "You did it! The nest is cozy, and a tiny egg is resting here."
ROUND_LINE = "The round piece wiggles, giggling."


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


def _page(game, viewport=None, has_touch=False):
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
    context = browser.new_context(
        viewport=viewport or {"width": 1280, "height": 800},
        has_touch=has_touch,
    )
    page = context.new_page()
    return server, pw, browser, context, page, "http://127.0.0.1:%s/play/owl-builders" % server.server_port


def _close(server, pw, browser, context):
    context.close()
    browser.close()
    pw.stop()
    server.shutdown()


def _start_build(page, url):
    page.goto(url, wait_until="networkidle")
    page.locator("#start-play").click()
    page.wait_for_function(
        "() => document.getElementById('start-screen').hidden"
        " && !document.getElementById('pick-piece').hidden"
        " && document.getElementById('plan-icons') === null"
    )


def _plan(page):
    page.wait_for_function("() => !document.getElementById('pick-piece').hidden")


def _open_picker(page):
    page.locator("#pick-piece").click()
    page.wait_for_function("() => !document.getElementById('piece-picker').hidden")


def _lift(page, selector):
    _open_picker(page)
    page.locator(selector).click()
    page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")


def _spot(page):
    box = page.locator("#drop-spot").bounding_box()
    assert box is not None
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _drag_mouse(page, x, y):
    piece = page.locator("#lifted-piece").bounding_box()
    assert piece is not None
    page.mouse.move(piece["x"] + piece["width"] / 2, piece["y"] + piece["height"] / 2)
    page.mouse.down()
    page.mouse.move(x, y, steps=8)
    page.mouse.up()


def _drag_touch(page, x, y):
    piece = page.locator("#lifted-piece").bounding_box()
    assert piece is not None
    start_x = piece["x"] + piece["width"] / 2
    start_y = piece["y"] + piece["height"] / 2
    session = page.context.new_cdp_session(page)
    session.send("Input.dispatchTouchEvent", {
        "type": "touchStart",
        "touchPoints": [{"x": start_x, "y": start_y}],
    })
    session.send("Input.dispatchTouchEvent", {
        "type": "touchMove",
        "touchPoints": [{"x": x, "y": y}],
    })
    session.send("Input.dispatchTouchEvent", {
        "type": "touchEnd",
        "touchPoints": [],
    })


def _place_mouse(page, selector):
    _lift(page, selector)
    x, y = _spot(page)
    _drag_mouse(page, x, y)


def test_planning_picker_drag_and_level_clear(game):
    server, pw, browser, context, page, url = _page(game)
    try:
        stale_audio = []
        page.on("request", lambda request: stale_audio.append(request.url) if request.url.endswith((".opus", ".mp3")) else None)
        page.goto(url, wait_until="networkidle")
        assert page.locator("#delete-builds").is_visible()
        _start_build(page, url)
        assert "level1-empty.png" in (page.locator("#level1-art").get_attribute("src") or "")
        assert page.locator("#plan-icons").count() == 0
        assert page.locator("#plan-prompt").count() == 0
        assert "order we build" not in page.inner_text("body")
        assert page.locator("#level1-owl").is_visible()
        assert page.locator("#lifted-piece").is_hidden()
        _plan(page)
        assert page.locator("#delete-builds").is_hidden()

        assert page.locator("#pick-piece").is_visible()
        assert page.locator("#piece-picker").is_hidden()
        assert page.locator("#place-piece").count() == 0
        assert page.locator("#rotate-piece").count() == 0
        assert page.locator("#slot-glow").count() == 0
        body = page.inner_text("body")
        assert "Lower" not in body
        assert "Turn" not in body

        _open_picker(page)
        assert page.locator("#picker-title").inner_text() == "Pick a piece"
        assert page.locator('.picker-card[data-piece="base"] .piece-name').inner_text() == "Base"
        assert page.locator('.picker-card[data-piece="step"] .piece-name').inner_text() == "Step"
        assert page.locator('.picker-card[data-piece="notched_wall"] .piece-name').inner_text() == "Wall"
        page.locator('[data-piece="round"]').click()
        page.wait_for_function(
            "() => document.getElementById('caption').textContent.indexOf('wiggles, giggling') !== -1"
        )
        assert page.locator('[data-piece="round"]').is_visible()
        page.locator('[data-piece="step"]').click()
        page.wait_for_function(
            "() => document.getElementById('caption').textContent.indexOf('tilts its head') !== -1"
        )
        page.locator('[data-piece="base"]').click()
        page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
        assert page.locator("#piece-picker").is_hidden()
        assert page.locator("#caption").inner_text() == BASE_LINE
        lifted = page.locator("#lifted-piece").bounding_box()
        art = page.locator("#level1-art").bounding_box()
        dest = _dest_box(page)
        assert lifted and art and dest
        assert page.locator("#dest-outline").is_visible()
        assert page.locator("#dest-outline path").count() >= 1
        assert not _overlap(lifted, dest)
        assert _gap(lifted, dest) >= 60
        assert max(lifted["width"], lifted["height"]) >= 140
        assert page.locator("#lifted-piece .lift-base").evaluate("img => img.naturalWidth") > 0

        miss_x = art["x"] + 24
        miss_y = art["y"] + 24
        _drag_mouse(page, miss_x, miss_y)
        page.wait_for_function(
            "() => document.getElementById('caption').textContent.indexOf('Almost. Drag it onto its spot') !== -1"
            " && !document.getElementById('lifted-piece').hidden"
        )
        page.wait_for_timeout(500)
        page.wait_for_function(
            """() => {
              const piece = document.getElementById('lifted-piece').getBoundingClientRect();
              const path = document.querySelector('#dest-outline path');
              if (!path) return false;
              const dest = path.getBoundingClientRect();
              const gapX = Math.max(0, dest.left - piece.right, piece.left - dest.right);
              const gapY = Math.max(0, dest.top - piece.bottom, piece.top - dest.bottom);
              return gapX >= 60 || gapY >= 60;
            }"""
        )
        returned = page.locator("#lifted-piece").bounding_box()
        dest = _dest_box(page)
        assert returned and dest
        assert not _overlap(returned, dest)
        assert abs(returned["x"] - lifted["x"]) < 8
        assert abs(returned["y"] - lifted["y"]) < 8

        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-foundation.png') !== -1"
        )
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        page.wait_for_function("() => document.getElementById('hoot-cue').hidden", timeout=2500)

        _lift(page, '[data-piece="step"]')
        assert page.locator("#caption").inner_text() == STEP_LINE
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-base.png') !== -1"
        )
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")

        _open_picker(page)
        page.locator('[data-piece="notched_wall"]').click()
        page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
        assert page.locator("#caption").inner_text() == WALL_LINE
        assert page.locator("#lifted-piece").get_attribute("data-kind") == "notched_wall"
        wall_box = page.locator("#lifted-piece").bounding_box()
        assert wall_box
        notch_on_right = page.locator("#lifted-piece .lift-wall img").evaluate(
            """img => {
              const canvas = document.createElement('canvas');
              canvas.width = img.naturalWidth;
              canvas.height = img.naturalHeight;
              const ctx = canvas.getContext('2d');
              ctx.drawImage(img, 0, 0);
              const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
              let rightEdge = 0;
              for (let y = 0; y < canvas.height; y++) {
                for (let x = 0; x < canvas.width; x++) {
                  const i = (y * canvas.width + x) * 4;
                  if (data[i + 3] > 40 && x > rightEdge) rightEdge = x;
                }
              }
              let right = 0, left = 0;
              for (let y = Math.floor(canvas.height * 0.4); y < canvas.height * 0.8; y++) {
                let opaqueLeft = false;
                for (let x = 0; x < canvas.width; x++) {
                  const i = (y * canvas.width + x) * 4;
                  if (data[i + 3] > 40) opaqueLeft = true;
                  else if (opaqueLeft && x < rightEdge) {
                    if (x > canvas.width * 0.62) right += 1;
                    if (x < canvas.width * 0.4) left += 1;
                  }
                }
              }
              return right > left && right > 400;
            }"""
        )
        assert notch_on_right
        wall_img = page.locator("#lifted-piece .lift-wall img")
        assert wall_img.evaluate("img => img.naturalWidth") > 0
        wall = page.locator("#lifted-piece").bounding_box()
        assert wall
        assert max(wall["width"], wall["height"]) >= 140
        assert page.locator("#dest-outline").is_visible()
        assert page.locator("#dest-outline path").count() >= 1
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-wall-4.png') !== -1"
        )
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")

        _open_picker(page)
        assert page.locator('.roof-piece[data-roof="1"] .piece-name').inner_text() == "Left roof"
        assert page.locator('.roof-piece[data-roof="2"] .piece-name').inner_text() == "Middle roof"
        assert page.locator('.roof-piece[data-roof="3"] .piece-name').inner_text() == "Right roof"
        page.locator('.roof-piece[data-roof="1"]').click()
        page.wait_for_function("() => document.getElementById('caption').textContent.indexOf('roof piece') !== -1")
        assert page.locator("#caption").inner_text() == ROOF_LINE
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-roof-1.png') !== -1"
        )
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")

        _place_mouse(page, '.roof-piece[data-roof="2"]')
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-roof-2.png') !== -1"
        )
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _place_mouse(page, '.roof-piece[data-roof="3"]')
        page.wait_for_function(
            "() => document.getElementById('caption').textContent.indexOf('tiny egg') !== -1"
        )
        assert page.locator("#caption").inner_text() == DONE_LINE
        assert page.locator(".leaf-bed").is_hidden()
        assert page.locator("#furniture").is_hidden()
        assert page.locator(".twig-table").is_hidden()
        assert page.locator(".firefly-lantern").is_hidden()
        assert page.locator("#tiny-egg").is_hidden()
        assert page.locator("#complete-badge").is_visible()
        assert page.locator("#moon-dust").is_visible()
        assert page.locator("#delete-builds").is_visible()
        body = page.inner_text("body").lower()
        assert "score" not in body
        assert "timer" not in body
        page.locator("#mute").click()
        assert page.locator("#mute").get_attribute("aria-pressed") == "true"
        assert page.locator("#stop-voice").is_visible()
        page.locator("#stop-voice").click()
        assert page.locator("#caption").inner_text() == DONE_LINE
        assert stale_audio == []
        assert page.evaluate("() => Array.from(document.querySelectorAll('audio')).every((node) => node.paused)")
    finally:
        _close(server, pw, browser, context)


def test_touch_drag_snaps_the_base(game):
    server, pw, browser, context, page, url = _page(game, has_touch=True)
    try:
        _start_build(page, url)
        _plan(page)
        _lift(page, '[data-piece="base"]')
        x, y = _spot(page)
        _drag_touch(page, x, y)
        page.wait_for_function(
            "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-foundation.png') !== -1"
        )
    finally:
        _close(server, pw, browser, context)


def test_keyboard_can_finish_the_level(game):
    server, pw, browser, context, page, url = _page(game)
    try:
        _start_build(page, url)
        _plan(page)
        page.locator("#pick-piece").focus()
        page.keyboard.press("Enter")
        page.wait_for_function("() => !document.getElementById('piece-picker').hidden")
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowLeft")
        page.locator('.picker-card[data-piece="base"]').focus()
        page.keyboard.press("Enter")
        page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")

        def key_drop():
            spot = page.locator("#drop-spot").bounding_box()
            piece = page.locator("#lifted-piece").bounding_box()
            assert spot and piece
            target_x = spot["x"] + spot["width"] / 2
            target_y = spot["y"] + spot["height"] / 2
            cx = piece["x"] + piece["width"] / 2
            cy = piece["y"] + piece["height"] / 2
            while abs(target_x - cx) > 20:
                page.keyboard.press("ArrowRight" if target_x > cx else "ArrowLeft")
                piece = page.locator("#lifted-piece").bounding_box()
                cx = piece["x"] + piece["width"] / 2
            while abs(target_y - cy) > 20:
                page.keyboard.press("ArrowDown" if target_y > cy else "ArrowUp")
                piece = page.locator("#lifted-piece").bounding_box()
                cy = piece["y"] + piece["height"] / 2
            page.keyboard.press("Enter")

        key_drop()
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        for selector in (
            '[data-piece="step"]',
            '[data-piece="notched_wall"]',
            '.roof-piece[data-roof="1"]',
            '.roof-piece[data-roof="2"]',
            '.roof-piece[data-roof="3"]',
        ):
            page.locator("#pick-piece").focus()
            page.keyboard.press("Enter")
            page.wait_for_function("() => !document.getElementById('piece-picker').hidden")
            page.locator(selector).focus()
            page.keyboard.press("Enter")
            page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
            key_drop()
            page.wait_for_function(
                "() => !document.getElementById('pick-piece').hidden || !document.getElementById('complete-badge').hidden"
            )
        page.wait_for_function("() => !document.getElementById('complete-badge').hidden")
        assert page.locator("#caption").inner_text() == DONE_LINE
    finally:
        _close(server, pw, browser, context)


def _build_to_roof(page, url):
    _start_build(page, url)
    _plan(page)
    _place_mouse(page, '[data-piece="base"]')
    page.wait_for_function(
        "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-foundation.png') !== -1"
    )
    page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
    _place_mouse(page, '[data-piece="step"]')
    page.wait_for_function(
        "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-base.png') !== -1"
    )
    page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
    _place_mouse(page, '[data-piece="notched_wall"]')
    page.wait_for_function(
        "() => document.getElementById('level1-art').getAttribute('src').indexOf('level1-wall-4.png') !== -1"
    )
    page.wait_for_function("() => !document.getElementById('pick-piece').hidden")


def test_any_roof_card_fills_the_next_roof_slot(game):
    server, pw, browser, context, page, url = _page(game)
    try:
        _build_to_roof(page, url)
        choices = (
            ('.roof-piece[data-roof="3"]', "level1-roof-1.png"),
            ('.roof-piece[data-roof="1"]', "level1-roof-2.png"),
            ('.roof-piece[data-roof="2"]', None),
        )
        for selector, plate in choices:
            _open_picker(page)
            assert page.locator('.roof-piece[data-roof="1"] .piece-name').inner_text() == "Left roof"
            assert page.locator('.roof-piece[data-roof="2"] .piece-name').inner_text() == "Middle roof"
            assert page.locator('.roof-piece[data-roof="3"] .piece-name').inner_text() == "Right roof"
            page.locator(selector).click()
            page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
            assert page.locator("#piece-picker").is_hidden()
            assert page.locator("#lifted-piece").get_attribute("data-kind") == "roof"
            assert page.locator("#caption").inner_text() == ROOF_LINE
            assert "tilts its head" not in page.locator("#caption").inner_text()
            x, y = _spot(page)
            _drag_mouse(page, x, y)
            if plate:
                page.wait_for_function(
                    "() => document.getElementById('level1-art').getAttribute('src').indexOf('%s') !== -1" % plate
                )
                page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            else:
                page.wait_for_function(
                    "() => document.getElementById('caption').textContent.indexOf('tiny egg') !== -1"
                )
        assert page.locator("#caption").inner_text() == DONE_LINE
        assert page.locator("#complete-badge").is_visible()
        assert page.locator("#tiny-egg").is_hidden()
        assert page.locator(".leaf-bed").is_hidden()
        assert page.locator("#furniture").is_hidden()
    finally:
        _close(server, pw, browser, context)


def test_mute_keeps_caption_and_hoot_clears(game):
    server, pw, browser, context, page, url = _page(game)
    try:
        _start_build(page, url)
        _plan(page)
        assert page.locator("#stop-voice").is_visible()
        _lift(page, '[data-piece="base"]')
        assert page.locator("#caption").inner_text() == BASE_LINE
        page.locator("#mute").click()
        assert page.locator("#mute").get_attribute("aria-pressed") == "true"
        assert page.locator("#caption").inner_text() == BASE_LINE
        page.locator("#stop-voice").click()
        assert page.locator("#caption").inner_text() == BASE_LINE
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function("() => !document.getElementById('hoot-cue').hidden")
        cue = page.locator("#hoot-cue").bounding_box()
        caption = page.locator(".caption-bar").bounding_box()
        nest = page.locator("#level1-art").bounding_box()
        assert cue and caption and nest
        assert cue["y"] >= caption["y"] - 1
        assert cue["y"] + cue["height"] <= caption["y"] + caption["height"] + 1
        assert cue["y"] + cue["height"] <= caption["y"] + caption["height"] + 1
        stage = page.locator(".stage").bounding_box()
        assert stage
        assert stage["y"] >= caption["y"] + caption["height"] - 1
        started = time.time()
        page.wait_for_function("() => document.getElementById('hoot-cue').hidden", timeout=2500)
        assert time.time() - started < 2.2
    finally:
        _close(server, pw, browser, context)


def test_desktop_layout_and_phone_sheet(game):
    server, pw, browser, context, page, url = _page(game)
    try:
        _start_build(page, url)
        _plan(page)
        top = page.locator(".topbar").bounding_box()
        caption = page.locator(".caption-bar").bounding_box()
        art = page.locator("#level1-art").bounding_box()
        pick = page.locator("#pick-piece").bounding_box()
        assert top and caption and art and pick
        assert top["height"] <= 58
        assert caption["height"] <= 64
        assert caption["y"] >= 54
        stage = page.locator(".stage").bounding_box()
        assert stage
        visible_w = min(art["x"] + art["width"], stage["x"] + stage["width"]) - max(art["x"], stage["x"])
        visible_h = min(art["y"] + art["height"], stage["y"] + stage["height"]) - max(art["y"], stage["y"])
        assert visible_w > 1000
        assert visible_h > 560
        assert stage["y"] >= 118
        assert caption["height"] <= 64
        empty_shot = page.locator(".stage").screenshot()
        from io import BytesIO
        from PIL import Image
        import numpy as np
        stage_img = np.array(Image.open(BytesIO(empty_shot)).convert("RGB")).astype(np.int16)
        pencil = (
            (stage_img.sum(axis=2) > 180)
            & (np.abs(stage_img[:, :, 0] - stage_img[:, :, 2]) < 36)
            & (np.abs(stage_img[:, :, 0] - stage_img[:, :, 1]) < 28)
        )
        pencil[-90:, -280:] = False
        assert pencil.any()
        cols = np.where(pencil.any(axis=0))[0]
        assert cols.min() > 8
        assert cols.max() < stage_img.shape[1] - 8
        blue_glass = (stage_img[:, :, 2] > stage_img[:, :, 0] + 28) & (stage_img.sum(axis=2) > 220)
        assert int(blue_glass.sum()) < int(pencil.sum())
        assert pick["width"] >= 200 and pick["height"] >= 64
        assert pick["x"] > 980
        assert page.locator("#delete-builds").is_hidden()
        _open_picker(page)
        picker = page.locator("#piece-picker").bounding_box()
        card = page.locator('.picker-card[data-piece="base"]').bounding_box()
        assert picker and card
        assert picker["width"] >= 560
        assert picker["height"] < 280
        assert card["width"] >= 140 and card["height"] >= 140
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        page.keyboard.press("Escape")
        page.wait_for_function("() => document.getElementById('piece-picker').hidden")
        page.wait_for_function("() => document.getElementById('hoot-cue').hidden", timeout=2500)
        caption = page.locator(".caption-bar").bounding_box()
        art = page.locator("#level1-art").bounding_box()
        pick = page.locator("#pick-piece").bounding_box()
        assert caption and art and pick
        assert caption["height"] >= 48
        _caption_unclipped(page, page.locator("#caption").inner_text())
        phone_stage = page.locator(".stage").bounding_box()
        assert phone_stage
        phone_visible = min(art["x"] + art["width"], phone_stage["x"] + phone_stage["width"]) - max(art["x"], phone_stage["x"])
        phone_visible_h = min(art["y"] + art["height"], phone_stage["y"] + phone_stage["height"]) - max(art["y"], phone_stage["y"])
        assert phone_visible >= 370
        assert phone_visible_h >= 360
        assert phone_stage["height"] >= 640
        assert pick["height"] >= 64
        assert pick["y"] + pick["height"] <= 844
        _open_picker(page)
        sheet = page.locator("#piece-picker").bounding_box()
        card = page.locator('.picker-card[data-piece="base"]').bounding_box()
        assert sheet and card
        assert sheet["y"] > 400
        assert card["width"] >= 88 and card["height"] >= 104
        assert page.locator("#pick-piece").is_hidden()
    finally:
        _close(server, pw, browser, context)


def _overlap(a, b):
    return not (
        a["x"] + a["width"] <= b["x"] + 1
        or b["x"] + b["width"] <= a["x"] + 1
        or a["y"] + a["height"] <= b["y"] + 1
        or b["y"] + b["height"] <= a["y"] + 1
    )


def _dest_box(page):
    return page.evaluate(
        """() => {
          const path = document.querySelector('#dest-outline path');
          if (!path) return null;
          const rect = path.getBoundingClientRect();
          return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
        }"""
    )


def _gap(a, b):
    gap_x = max(0, b["x"] - (a["x"] + a["width"]), a["x"] - (b["x"] + b["width"]))
    gap_y = max(0, b["y"] - (a["y"] + a["height"]), a["y"] - (b["y"] + b["height"]))
    if gap_x and gap_y:
        return (gap_x ** 2 + gap_y ** 2) ** 0.5
    return max(gap_x, gap_y)


def _caption_unclipped(page, expected):
    assert page.locator("#caption").inner_text() == expected
    clipped = page.evaluate(
        """() => {
          const el = document.getElementById('caption');
          const bar = document.querySelector('.caption-bar').getBoundingClientRect();
          const style = getComputedStyle(el);
          if (style.webkitLineClamp && style.webkitLineClamp !== 'none') return true;
          const range = document.createRange();
          range.selectNodeContents(el);
          const rects = Array.from(range.getClientRects());
          if (!rects.length) return true;
          return rects.some((rect) => (
            rect.bottom > bar.bottom + 1
            || rect.top < bar.top - 1
            || rect.right > bar.right + 1
            || rect.left < bar.left - 1
          ));
        }"""
    )
    assert not clipped
    assert "..." not in page.locator("#caption").inner_text()


def _finish_level_mouse(page):
    for selector, plate in (
        ('[data-piece="base"]', "level1-foundation.png"),
        ('[data-piece="step"]', "level1-base.png"),
        ('[data-piece="notched_wall"]', "level1-wall-4.png"),
        ('.roof-piece[data-roof="1"]', "level1-roof-1.png"),
        ('.roof-piece[data-roof="2"]', "level1-roof-2.png"),
        ('.roof-piece[data-roof="3"]', None),
    ):
        _place_mouse(page, selector)
        if plate:
            page.wait_for_function(
                "() => document.getElementById('level1-art').getAttribute('src').indexOf('%s') !== -1" % plate
            )
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        else:
            page.wait_for_function(
                "() => document.getElementById('caption').textContent.indexOf('tiny egg') !== -1"
            )


def test_phone_finished_controls_stay_separate(game):
    for width, height in ((390, 844), (360, 800)):
        server, pw, browser, context, page, url = _page(
            game, viewport={"width": width, "height": height}
        )
        try:
            page.goto(url, wait_until="networkidle")
            start_delete = page.locator("#delete-builds").bounding_box()
            start_play = page.locator("#start-play").bounding_box()
            assert start_delete and start_play
            assert start_delete["height"] >= 44
            assert not _overlap(start_delete, start_play)
            _start_build(page, url)
            _plan(page)
            _finish_level_mouse(page)
            delete = page.locator("#delete-builds").bounding_box()
            own = page.locator("#own").bounding_box()
            again = page.locator("#again").bounding_box()
            title = page.locator("#home-title").bounding_box()
            stop = page.locator("#stop-voice").bounding_box()
            mute = page.locator("#mute").bounding_box()
            assert delete and own and again and title and stop and mute
            assert page.locator("#home-title").inner_text() == "Moon Nest"
            title_text = page.evaluate(
                """() => {
                  const el = document.getElementById('home-title');
                  const range = document.createRange();
                  range.selectNodeContents(el);
                  const rect = range.getBoundingClientRect();
                  return {x: rect.x, y: rect.y, width: rect.width, height: rect.height, scroll: el.scrollWidth, client: el.clientWidth};
                }"""
            )
            assert title_text["scroll"] <= title_text["client"] + 1
            assert title_text["x"] >= 0
            assert title_text["x"] + title_text["width"] <= width + 1
            assert not _overlap(title_text, stop)
            assert not _overlap(title_text, mute)
            assert stop["width"] >= 64 and stop["height"] >= 64
            assert mute["width"] >= 64 and mute["height"] >= 64
            assert mute["x"] + mute["width"] <= width + 1
            top = page.locator(".topbar").bounding_box()
            assert top
            assert top["height"] <= 68
            assert stop["y"] >= top["y"] - 1
            assert stop["y"] + stop["height"] <= top["y"] + top["height"] + 1
            assert abs(title["y"] - stop["y"]) < 24
            assert abs(stop["y"] - mute["y"]) < 8
            assert page.locator("#delete-builds").is_visible()
            assert page.locator("#own").is_visible()
            assert page.locator("#again").is_visible()
            assert delete["height"] >= 44
            assert own["height"] >= 44
            assert again["height"] >= 44
            assert not _overlap(delete, own)
            assert not _overlap(delete, again)
            assert not _overlap(own, again)
            assert delete["y"] + delete["height"] <= height + 1
            assert own["x"] >= 0 and again["x"] + again["width"] <= width + 1
            _caption_unclipped(page, DONE_LINE)
        finally:
            _close(server, pw, browser, context)


def test_phone_coaching_captions_show_the_full_line(game):
    server, pw, browser, context, page, url = _page(
        game, viewport={"width": 390, "height": 844}
    )
    try:
        _start_build(page, url)
        _plan(page)
        _lift(page, '[data-piece="base"]')
        _caption_unclipped(page, BASE_LINE)
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _lift(page, '[data-piece="step"]')
        _caption_unclipped(page, STEP_LINE)
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _lift(page, '[data-piece="notched_wall"]')
        _caption_unclipped(page, WALL_LINE)
        x, y = _spot(page)
        _drag_mouse(page, x, y)
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _lift(page, '.roof-piece[data-roof="3"]')
        _caption_unclipped(page, ROOF_LINE)
        caption = page.locator(".caption-bar").bounding_box()
        assert caption
        assert caption["height"] >= 48
    finally:
        _close(server, pw, browser, context)


def test_lifted_piece_stays_off_the_destination(game):
    for width, height in ((1280, 800), (390, 844), (360, 800)):
        server, pw, browser, context, page, url = _page(
            game, viewport={"width": width, "height": height}
        )
        try:
            _start_build(page, url)
            _plan(page)
            for selector in (
                '[data-piece="base"]',
                '[data-piece="step"]',
                '[data-piece="notched_wall"]',
            ):
                _lift(page, selector)
                page.wait_for_timeout(360)
                lifted = page.locator("#lifted-piece").bounding_box()
                dest = _dest_box(page)
                assert lifted and dest
                assert not _overlap(lifted, dest)
                assert _gap(lifted, dest) >= 60
                parked = lifted
                miss_x = 12
                miss_y = 12
                _drag_mouse(page, miss_x, miss_y)
                page.wait_for_function(
                    "() => document.getElementById('caption').textContent.indexOf('Almost. Drag it onto its spot') !== -1"
                )
                page.wait_for_timeout(500)
                returned = page.locator("#lifted-piece").bounding_box()
                dest = _dest_box(page)
                assert returned and dest
                assert not _overlap(returned, dest)
                stage = page.locator(".stage").bounding_box()
                assert stage
                assert abs((returned["x"] - stage["x"]) - (parked["x"] - stage["x"])) < 12
                # The miss line can change the caption height, so compare the parked spot on the stage.
                assert abs(returned["y"] - parked["y"]) < 40
                x, y = _spot(page)
                _drag_mouse(page, x, y)
                page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            page.locator("#pick-piece").click()
            page.wait_for_function("() => !document.getElementById('piece-picker').hidden")
            page.locator('.roof-piece[data-roof="2"]').click()
            page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
            lifted = page.locator("#lifted-piece").bounding_box()
            dest = _dest_box(page)
            assert lifted and dest
            assert not _overlap(lifted, dest)
            assert _gap(lifted, dest) >= 60
            assert page.locator("#dest-outline path").count() == 2
        finally:
            _close(server, pw, browser, context)


def test_phone_roof_picker_labels_stay_separate(game):
    server, pw, browser, context, page, url = _page(
        game, viewport={"width": 390, "height": 844}
    )
    try:
        _start_build(page, url)
        _plan(page)
        _place_mouse(page, '[data-piece="base"]')
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _place_mouse(page, '[data-piece="step"]')
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _place_mouse(page, '[data-piece="notched_wall"]')
        page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
        _open_picker(page)
        assert page.locator("#pick-piece").is_hidden()
        labels = []
        for roof, name in (("1", "Left roof"), ("2", "Middle roof"), ("3", "Right roof")):
            card = page.locator('.roof-piece[data-roof="%s"]' % roof)
            label = card.locator(".piece-name")
            assert label.inner_text() == name
            box = label.bounding_box()
            card_box = card.bounding_box()
            assert box and card_box
            assert box["x"] >= card_box["x"] - 1
            assert box["x"] + box["width"] <= card_box["x"] + card_box["width"] + 1
            labels.append(box)
        assert not _overlap(labels[0], labels[1])
        assert not _overlap(labels[1], labels[2])
        assert not _overlap(labels[0], labels[2])
        page.locator('.roof-piece[data-roof="2"]').click()
        page.wait_for_function("() => !document.getElementById('lifted-piece').hidden")
        assert page.locator("#caption").inner_text() == ROOF_LINE
        assert page.locator("#lifted-piece").get_attribute("data-kind") == "roof"
    finally:
        _close(server, pw, browser, context)


def test_completion_plate_draws_the_tiny_egg():
    from pathlib import Path
    from PIL import Image
    import numpy as np

    art = Path(__file__).resolve().parents[1] / "static/owl_builders/art"
    complete = np.array(Image.open(art / "level1-complete.png").convert("RGB")).astype(np.int16)
    roof = np.array(Image.open(art / "level1-roof.png").convert("RGB")).astype(np.int16)
    # The egg sits on the deck left of the stairs. The finished roof plate has no egg.
    egg = np.abs(complete[1080:1320, 620:780] - roof[1080:1320, 620:780]).sum()
    doorway = np.abs(complete[860:1100, 840:980] - roof[860:1100, 840:980]).sum()
    assert egg > 80000
    assert doorway < 2000


def test_phone_lifted_wall_stays_put_after_it_appears(game):
    for width, height in ((390, 844), (360, 800)):
        server, pw, browser, context, page, url = _page(
            game, viewport={"width": width, "height": height}
        )
        try:
            _start_build(page, url)
            _plan(page)
            _place_mouse(page, '[data-piece="base"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _place_mouse(page, '[data-piece="step"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _lift(page, '[data-piece="notched_wall"]')
            appeared = page.locator("#lifted-piece").bounding_box()
            page.wait_for_timeout(500)
            settled = page.locator("#lifted-piece").bounding_box()
            owl = page.locator("#level1-owl").bounding_box()
            dest = _dest_box(page)
            assert appeared and settled and owl and dest
            assert abs(settled["x"] - appeared["x"]) < 1
            assert abs(settled["y"] - appeared["y"]) < 1
            assert settled["x"] >= 0
            assert settled["y"] >= 0
            assert settled["x"] + settled["width"] <= width
            assert settled["y"] + settled["height"] <= height
            assert not _overlap(settled, dest)
            assert _gap(settled, dest) >= 60
            assert not _overlap(owl, settled)
            assert owl["x"] >= settled["x"] + settled["width"] - 1
        finally:
            _close(server, pw, browser, context)


def test_phone_owl_stays_beside_the_lifted_wall(game):
    for width, height in ((390, 844), (360, 800)):
        server, pw, browser, context, page, url = _page(
            game, viewport={"width": width, "height": height}
        )
        try:
            _start_build(page, url)
            _plan(page)
            _place_mouse(page, '[data-piece="base"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _place_mouse(page, '[data-piece="step"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _lift(page, '[data-piece="notched_wall"]')
            page.wait_for_timeout(360)
            owl = page.locator("#level1-owl").bounding_box()
            wall = page.locator("#lifted-piece").bounding_box()
            assert owl and wall
            assert not _overlap(owl, wall)
            assert wall["x"] >= 0
            assert wall["y"] >= 0
            assert wall["x"] + wall["width"] <= width
            assert wall["y"] + wall["height"] <= height
            assert owl["x"] >= 0
            assert owl["y"] >= 0
            assert owl["x"] + owl["width"] <= width
            assert owl["y"] + owl["height"] <= height
        finally:
            _close(server, pw, browser, context)


def test_phone_lifted_roof_stays_inside_the_screen(game):
    for width, height in ((390, 844), (360, 800)):
        server, pw, browser, context, page, url = _page(
            game, viewport={"width": width, "height": height}
        )
        try:
            _start_build(page, url)
            _plan(page)
            _place_mouse(page, '[data-piece="base"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _place_mouse(page, '[data-piece="step"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _place_mouse(page, '[data-piece="notched_wall"]')
            page.wait_for_function("() => !document.getElementById('pick-piece').hidden")
            _lift(page, '.roof-piece[data-roof="1"]')
            page.wait_for_timeout(360)
            lifted = page.locator("#lifted-piece").bounding_box()
            roof = page.locator("#lifted-piece .lift-roof").bounding_box()
            dest = _dest_box(page)
            assert lifted and roof and dest
            assert lifted["x"] >= 8
            assert lifted["x"] + lifted["width"] <= width - 8
            assert roof["x"] >= 8
            assert roof["x"] + roof["width"] <= width - 8
            assert not _overlap(lifted, dest)
            assert _gap(lifted, dest) >= 60
        finally:
            _close(server, pw, browser, context)
