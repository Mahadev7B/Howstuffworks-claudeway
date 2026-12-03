"""Hoot's Way Home, Level 1. The route stays behind the site password."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "correct-horse-battery"
WRONG_LINE = "Try again, you've got this!"
FACT = (
    "Owls have huge eyes that soak up tiny bits of light, "
    "so they can see when it's very dark for us."
)
VISIBLE_TITLE = "Pip\u2019s way home"
LATER_LEVELS = (
    "Who's Behind Me",
    "Look With Your Whole Head",
    "Shhh, Silent Flight",
    "Super Ears",
    "Which Hoot Is Mama",
    "Brave Pip",
    "gentle mode",
    "Gentle mode",
    "Level 2",
    "Level 7",
)


def _site(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("FAL_API_KEY", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-way-home-secret")
    app_module = __import__("app")
    app_module.app.config.update(TESTING=True)
    monkeypatch.setitem(app_module.app.config, "SESSION_COOKIE_SECURE", False)
    return app_module, app_module.app.test_client()


def _game_file():
    return json.loads((ROOT / "data" / "way-home.json").read_text(encoding="utf-8"))


def _embedded(html):
    match = re.search(
        r'<script id="way-home-data" type="application/json">(.*?)</script>',
        html,
        re.S,
    )
    assert match, "way-home JSON missing from the page"
    return json.loads(match.group(1))


def test_way_home_is_available_when_the_gate_allows(monkeypatch):
    _, client = _site(monkeypatch)
    page = client.get("/play/way-home")
    assert page.status_code == 200
    assert "Set-Cookie" not in page.headers
    body = page.get_data(as_text=True)
    assert '<meta name="robots" content="noindex, nofollow">' in body
    assert "X-Robots-Tag" not in page.headers
    assert _embedded(body) == _game_file()
    assert f"<title>The Fall \u2014 {VISIBLE_TITLE}</title>" in body
    assert f'<p class="game-title">{VISIBLE_TITLE}</p>' in body
    assert _embedded(body)["title"] == VISIBLE_TITLE
    assert ord(VISIBLE_TITLE[3]) == 0x2019


def test_way_home_redirects_to_login_when_locked_and_opens_after_sign_in(monkeypatch):
    _, client = _site(monkeypatch)
    monkeypatch.setenv("SITE_PASSWORD", PASSWORD)
    locked = client.get("/play/way-home")
    assert locked.status_code == 302
    location = urlsplit(locked.headers["Location"])
    assert location.path == "/login"
    assert parse_qs(location.query)["next"] == ["/play/way-home"]

    signed = client.post("/login", data={"password": PASSWORD, "next": "/play/way-home"})
    assert signed.status_code == 302
    assert urlsplit(signed.headers["Location"]).path == "/play/way-home"
    opened = client.get("/play/way-home")
    assert opened.status_code == 200
    assert '<meta name="robots" content="noindex, nofollow">' in opened.get_data(as_text=True)
    assert opened.headers["X-Robots-Tag"] == "noindex, nofollow"


def test_play_paths_are_skipped_by_the_sitemap_and_robots(monkeypatch):
    app_module, client = _site(monkeypatch)
    assert app_module.public_sitemap_paths() == ["/", "/explore", "/privacy"]
    assert all(not path.startswith("/play") for path in app_module.public_sitemap_paths())
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://www.asklilowl.com")
    sitemap = client.get("/sitemap.xml").get_data(as_text=True)
    assert "/play" not in sitemap
    assert "https://www.asklilowl.com/" in sitemap
    assert "https://www.asklilowl.com/explore" in sitemap
    assert "https://www.asklilowl.com/privacy" in sitemap
    robots = client.get("/robots.txt").get_data(as_text=True)
    assert "Disallow: /play\n" in robots
    assert "Disallow: /admin" in robots and "Disallow: /debug" in robots
    assert "Allow: /" in robots

    monkeypatch.setenv("SITE_PASSWORD", PASSWORD)
    locked_robots = client.get("/robots.txt").get_data(as_text=True)
    assert locked_robots == "User-agent: *\nDisallow: /\n"


def test_level_one_is_the_only_playable_level(monkeypatch):
    _, client = _site(monkeypatch)
    page = client.get("/play/way-home").get_data(as_text=True)
    data = _embedded(page)
    assert [level["id"] for level in data["levels"]] == [1]
    level = data["levels"][0]
    assert level["name"] == "The Fall"
    assert level["interaction"] == "tap"
    assert level["wrongLine"] == WRONG_LINE
    assert [path["correct"] for path in level["paths"]] == [False, True, False]
    assert level["paths"][1]["marker"] == "feather"
    assert data["facts"] == [{"level": 1, "text": FACT}]
    assert "timer" not in level
    assert "gentle" not in json.dumps(data).lower()
    joined = page + (ROOT / "static/play/way-home/way-home.js").read_text(encoding="utf-8")
    for name in LATER_LEVELS:
        assert name not in joined
    assert "<select" not in page
    assert 'data-level="1"' in page


CLIPS = {
    "level-1-start.mp3": "3788117a4b2db17d7e197724b157e45309b4efde028dbb25d1c5ec6ddd5b910d",
    "level-1-choose.mp3": "00b84b52d19b8966b0973975ab86a4ad1fab84ae580b41370018cf8c94ccc5e1",
    "level-1-wrong.mp3": "81c47e6f240898e833f06d3bc9f5326f31e9212e539b1468a7fa20fbbae1b46e",
    "level-1-reward.mp3": "2a578936245ab7b79e9887e1459ed22b29b7bf1f28967a0eb628606507fc8c8c",
    "level-1-fact.mp3": "2cbf15c4bf4bd014181191bba71db8e3165ed26e66c7fa05fc545a2f26a4c7d3",
}


def test_wrong_path_line_captions_and_no_kokoro(monkeypatch):
    _, client = _site(monkeypatch)
    page = client.get("/play/way-home").get_data(as_text=True)
    js = (ROOT / "static/play/way-home/way-home.js").read_text(encoding="utf-8")
    css = (ROOT / "static/play/way-home/way-home.css").read_text(encoding="utf-8")
    raw = (ROOT / "data/way-home.json").read_text(encoding="utf-8")
    for name, digest in CLIPS.items():
        audio = (ROOT / "static/play/way-home/audio" / name).read_bytes()
        assert audio
        assert hashlib.sha256(audio).hexdigest() == digest
        assert name in js
    assert "new Audio(" in js
    assert "speechSynthesis" not in js
    assert "SpeechSynthesisUtterance" not in js
    for text in (page, js, css, raw):
        assert "kokoro-js" not in text.lower()
        assert ".onnx" not in text.lower()
    assert WRONG_LINE in raw
    assert "say(level.wrongLine)" in js
    say_body = js.split("function say(", 1)[1].split("function speakSequence(", 1)[0]
    assert say_body.index("textContent") < say_body.index("speakSequence(")
    speak_body = js.split("function speakSequence(", 1)[1].split("function stopVoice(", 1)[0]
    assert speak_body.index("if (muted)") < speak_body.index(".play(")
    assert "/api/" not in js
    assert "document.cookie" not in js
    assert "localStorage" in js
    assert "hoots-way-home" in js
    assert 'createElement("button")' in js
    assert 'id="mute"' in page and "Stop voice" in page and ">Mute<" in page
    assert 'id="caption"' in page
    assert "--tap-min: 60px" in css
    assert "min-height: var(--tap-min)" in css
    assert "focus-visible" in css


def _css_block(css, header):
    """Return the body of the at-rule or rule that starts with header."""
    start = css.index(header) + len(header)
    depth = 0
    body_start = None
    for index, char in enumerate(css[start:], start):
        if char == "{":
            if depth == 0:
                body_start = index + 1
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return css[body_start:index]
    raise AssertionError(header)


def _font_px(block, selector):
    sizes = []
    cursor = 0
    while True:
        brace = block.find("{", cursor)
        if brace == -1:
            break
        end = block.find("}", brace)
        assert end != -1
        name = " ".join(block[cursor:brace].split())
        body = block[brace + 1:end]
        if name == selector:
            match = re.search(r"font-size:\s*(\d+(?:\.\d+)?)px", body)
            assert match, selector + " has no px font-size"
            sizes.append(float(match.group(1)))
        cursor = end + 1
    assert sizes, selector + " is missing"
    return sizes[-1]


def test_kid_facing_text_meets_the_size_minimums():
    css = (ROOT / "static/play/way-home/way-home.css").read_text(encoding="utf-8")
    base = css.split("@media", 1)[0]
    phone = _css_block(css, "@media (max-width: 420px)")
    titles = {".game-title": (26, 30), "h1": (26, 30)}
    at_least = {
        "#caption": 28,
        ".fact": 24,
        ".path": 24,
        ".medal-name": 24,
        ".pip-name": 24,
        ".controls button": 24,
    }
    for block in (base, phone):
        for selector, (low, high) in titles.items():
            size = _font_px(block, selector)
            assert low <= size <= high
        for selector, low in at_least.items():
            assert _font_px(block, selector) >= low
        for declaration in re.findall(r"font-size:\s*[^;]+", block):
            assert declaration.strip().endswith("px")
            assert "rem" not in declaration


def test_way_home_route_is_not_exempt_from_the_gate():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    gate = source[source.index("def _require_site_password"):source.index("app.before_request")]
    assert "/play" not in gate
    route = source.split("def play_way_home", 1)[1].split("\ndef ", 1)[0]
    assert "logger" not in route
    assert "set_cookie" not in route
    assert "session[" not in route
