"""Owl Pairs stays behind the site gate and only reads local lesson files."""

import ast
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from lesson_platform import ratelimit


ROOT = Path(__file__).parents[1]
QUEUE_PATH = ROOT / "assets" / "editorial" / "lesson-queue.json"
FACTS_PATH = ROOT / "data" / "pairs_facts.json"
TEMPLATE_PATH = ROOT / "templates" / "pairs.html"
PASSWORD = "correct-horse-battery"
_OUTBOUND = (
    "openai", "anthropic", "fal_client", "stripe", "httpx", "requests",
    "urllib", "generate_lesson", "synthesize", "fetch(", "XMLHttpRequest",
    "WebSocket", "sendBeacon", "http://", "https://",
)


@pytest.fixture
def site(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("ADMIN_SECRET", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-pairs-secret")
    app_module = __import__("app")
    app_module.app.config.update(TESTING=True)
    monkeypatch.setitem(app_module.app.config, "SESSION_COOKIE_SECURE", False)
    app_module.reset_site_login_limits()
    ratelimit.reset()
    monkeypatch.setattr(app_module, "generate_lesson", lambda *a, **k: pytest.fail("paid lesson call"))
    monkeypatch.setattr(app_module, "synthesize", lambda *a, **k: pytest.fail("paid voice call"))
    client = app_module.app.test_client()
    yield app_module, client
    app_module.reset_site_login_limits()


def _catalog():
    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    return {item["slug"]: item for item in queue}


def _facts():
    return json.loads(FACTS_PATH.read_text(encoding="utf-8"))


def _publication(title):
    return {
        "lesson": {
            "title": title,
            "slides": [{
                "title": title,
                "narration": "A saved line.",
                "fun_fact": "A saved note.",
                "explanation": "A saved line.",
            }],
        },
        "title": title,
        "summary": "A saved summary.",
        "category": "Library",
    }


def test_pairs_is_locked_when_the_gate_is_on_and_renders_when_unlocked(site, monkeypatch):
    app_module, client = site
    opened = client.get("/play/pairs")
    assert opened.status_code == 200
    assert opened.headers.getlist("Set-Cookie") == []
    html = opened.get_data(as_text=True)
    assert "Owl Pairs" in html
    assert 'id="mute-toggle"' in html
    assert 'id="fact-caption"' in html
    assert 'name="robots" content="noindex, nofollow"' in html

    monkeypatch.setenv("SITE_PASSWORD", PASSWORD)
    locked = client.get("/play/pairs")
    assert locked.status_code == 302
    location = urlsplit(locked.headers["Location"])
    assert location.path == "/login"
    assert parse_qs(location.query)["next"] == ["/play/pairs"]

    signed = client.post("/login", data={"password": PASSWORD, "next": "/play/pairs"})
    assert signed.status_code == 302
    assert urlsplit(signed.headers["Location"]).path == "/play/pairs"
    unlocked = client.get("/play/pairs")
    assert unlocked.status_code == 200
    assert "Owl Pairs" in unlocked.get_data(as_text=True)

    source = (ROOT / "app.py").read_text(encoding="utf-8")
    gate = source[source.index("def _require_site_password"):source.index("app.before_request")]
    assert "/play" not in gate
    assert "/play/pairs" not in gate


def test_facts_cover_every_library_lesson_and_links_resolve(site, monkeypatch):
    app_module, client = site
    catalog = _catalog()
    facts = _facts()
    assert len(catalog) == 30
    assert set(facts) == set(catalog)

    def publication(slug):
        item = catalog.get(slug)
        return _publication(item["title"]) if item else None

    monkeypatch.setattr(app_module.library, "get_published_lesson", publication)
    adapter = app_module.app.url_map.bind("localhost")
    page = client.get("/play/pairs")
    assert page.status_code == 200
    body = page.get_data(as_text=True)

    for slug, entry in facts.items():
        assert isinstance(entry, dict)
        fact = entry.get("fact")
        assert isinstance(fact, str) and fact.strip()
        assert entry.get("lesson_url") == f"/explore/{slug}"
        assert f"/explore/{slug}" in body
        endpoint, args = adapter.match(entry["lesson_url"])
        assert endpoint == "explore_lesson"
        assert args == {"slug": slug}
        thumb_endpoint, thumb_args = adapter.match(f"/explore/{slug}/thumbnail.webp")
        assert thumb_endpoint == "explore_thumbnail"
        assert thumb_args == {"slug": slug}
        lesson = client.get(entry["lesson_url"])
        assert lesson.status_code == 200
        assert slug in lesson.get_data(as_text=True)


def test_no_fact_mentions_360():
    for slug, entry in _facts().items():
        assert "360" not in entry["fact"], slug


def test_template_includes_mute_caption_and_noindex():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="mute-toggle"' in template
    assert ">Mute</button>" in template
    assert 'id="fact-caption"' in template
    assert 'aria-live="polite"' in template
    assert '<meta name="robots" content="noindex, nofollow">' in template
    script = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    assert "speechSynthesis" in script
    assert 'type="button"' in template


def test_play_pairs_is_absent_from_the_sitemap(site, monkeypatch):
    app_module, client = site
    assert "/play" in app_module._SITEMAP_SKIP_PREFIXES
    paths = app_module.public_sitemap_paths()
    assert "/play/pairs" not in paths
    assert all(not path.startswith("/play") for path in paths)
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://www.asklilowl.com")
    body = client.get("/sitemap.xml").get_data(as_text=True)
    assert "/play" not in body
    assert "https://www.asklilowl.com/play/pairs" not in body
    robots = client.get("/robots.txt").get_data(as_text=True)
    assert "/play" not in robots
    assert "Disallow: /admin" in robots
    assert "Disallow: /debug" in robots


def test_new_pairs_code_makes_no_outbound_calls():
    owl = (ROOT / "lesson_platform" / "owl_pairs.py").read_text(encoding="utf-8")
    modules = set()
    for node in ast.walk(ast.parse(owl)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".", 1)[0])
    assert modules <= {"json", "pathlib"}

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    start = app_source.index("def play_pairs")
    route = app_source[start:app_source.index("\n\n", start)]
    assert route.strip() == (
        'def play_pairs():\n'
        '    return render_template("pairs.html", pairs=owl_pairs.pairs_page())'
    )
    assert "logger" not in route
    blob = "\n".join((
        owl,
        route,
        (ROOT / "static" / "pairs.js").read_text(encoding="utf-8"),
        (ROOT / "static" / "pairs.css").read_text(encoding="utf-8"),
        TEMPLATE_PATH.read_text(encoding="utf-8"),
    ))
    lowered = blob.lower()
    for banned in _OUTBOUND:
        assert banned.lower() not in lowered
