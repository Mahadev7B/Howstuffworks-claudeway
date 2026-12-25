"""With the feature flag off, Owl Builders is invisible and the library stays put."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _client(monkeypatch, *, flag=False, password=None):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("OWL_BUILDERS_ENABLED", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-flag")
    if flag:
        monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    if password:
        monkeypatch.setenv("SITE_PASSWORD", password)
    import app as app_module
    app_module.app.config.update(TESTING=True)
    monkeypatch.setitem(app_module.app.config, "SESSION_COOKIE_SECURE", False)
    return app_module, app_module.app.test_client()


def test_flag_off_hides_the_game_and_leaves_the_thirty_lessons(monkeypatch):
    app_module, client = _client(monkeypatch)
    page = client.get("/play/owl-builders")
    assert page.status_code == 404
    assert "Set-Cookie" not in page.headers
    for path in (
        "/api/owl-builders/session",
        "/api/owl-builders/progress",
        "/api/owl-builders/delete",
        "/api/owl-builders/homes/00000000-0000-0000-0000-000000000001",
    ):
        response = client.post(path) if path.endswith(("session", "delete")) else client.get(path)
        assert response.status_code == 404
        assert response.get_json()["error"] == "not_found"
        assert "Set-Cookie" not in response.headers
    hidden = client.get("/static/owl_builders/audio/intro_01.mp3")
    assert hidden.status_code == 404
    home = client.get("/")
    assert home.status_code == 200
    assert b"owl-builders" not in home.data
    assert b"Owl Builders" not in home.data
    assert client.get("/play/way-home").status_code == 200
    queue = json.loads((ROOT / "assets/editorial/lesson-queue.json").read_text(encoding="utf-8"))
    assert len(queue) == 30
    assert queue[0]["slug"] == "why-is-the-sky-blue"
    assert queue[-1]["slug"] == "the-biggest-countries-on-earth"
    assert all("owl-builders" not in item["slug"] for item in queue)
    assert app_module.public_sitemap_paths() == ["/", "/explore", "/privacy"]
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://www.asklilowl.com")
    sitemap = client.get("/sitemap.xml").get_data(as_text=True)
    assert "/play" not in sitemap
    assert "owl-builders" not in sitemap
    robots = client.get("/robots.txt").get_data(as_text=True)
    assert "Disallow: /play\n" in robots


def test_flag_off_stays_404_when_the_site_password_is_on(monkeypatch):
    _, client = _client(monkeypatch, password="correct-horse-battery")
    locked = client.get("/play/owl-builders")
    assert locked.status_code == 404
    assert "login" not in locked.headers.get("Location", "")
    api = client.post("/api/owl-builders/session", json={})
    assert api.status_code == 404
    assert api.get_json()["error"] == "not_found"


def test_flag_on_page_is_gated_like_way_home_and_stays_out_of_the_sitemap(monkeypatch):
    app_module, client = _client(monkeypatch, flag=True)
    page = client.get("/play/owl-builders")
    assert page.status_code == 200
    assert "Set-Cookie" not in page.headers
    body = page.get_data(as_text=True)
    assert '<meta name="robots" content="noindex, nofollow">' in body
    assert "owl_builders/vendor/three.min.js" in body
    assert "unpkg" not in body and "jsdelivr" not in body
    assert "Let's build" in body and "Place it" in body and "Hear it again" in body
    assert "Build on your own" in body
    assert "/play" not in client.get("/sitemap.xml").get_data(as_text=True)
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    gate = source[source.index("def _require_site_password"):source.index("app.before_request")]
    assert '"/play/owl-builders"' not in gate.split("if path in", 1)[1].split("return None", 1)[0]
    monkeypatch.setenv("SITE_PASSWORD", "correct-horse-battery")
    locked = client.get("/play/owl-builders")
    assert locked.status_code == 302
    assert "/login" in locked.headers["Location"]
    client.post("/login", data={"password": "correct-horse-battery", "next": "/play/owl-builders"})
    opened = client.get("/play/owl-builders")
    assert opened.status_code == 200
    assert opened.headers["X-Robots-Tag"] == "noindex, nofollow"
    audio = client.get("/static/owl_builders/audio/intro_01.opus")
    assert audio.status_code == 200
    assert audio.data[:4] == b"OggS"
    complete = client.get("/static/owl_builders/art/level1-complete.png")
    owl = client.get("/static/owl_builders/art/level1-golden-owl.png")
    assert complete.status_code == 200 and complete.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert owl.status_code == 200 and owl.data[:8] == b"\x89PNG\r\n\x1a\n"
    cache = audio.headers["Cache-Control"]
    assert "public" in cache and "max-age=2592000" in cache


def test_client_has_no_cookie_no_cdn_and_no_free_camera():
    js = (ROOT / "static/owl_builders/owl-builders.js").read_text(encoding="utf-8")
    css = (ROOT / "static/owl_builders/owl-builders.css").read_text(encoding="utf-8")
    html = (ROOT / "templates/play_owl_builders.html").read_text(encoding="utf-8")
    assert "document.cookie" not in js
    assert "localStorage" in js
    assert 'localStorage.removeItem(TOKEN_KEY)' in js
    assert "confirm: true" in js
    assert (ROOT / "static/owl_builders/audio/KOKORO-LICENSE").read_text(encoding="utf-8").startswith("                                 Apache License")
    assert "af_heart" in (ROOT / "static/owl_builders/audio/NOTICE").read_text(encoding="utf-8")
    assert "hexgrad" in (ROOT / "static/owl_builders/audio/NOTICE").read_text(encoding="utf-8")
    mit = (ROOT / "static/owl_builders/vendor/LICENSE").read_text(encoding="utf-8")
    assert mit.startswith("The MIT License")
    assert "Copyright © 2010-2023 three.js authors" in mit
    assert "OrbitControls" not in js
    assert "speechSynthesis" not in js
    assert "onerror" in js
    assert "free_camera === true" in js
    frame = js.split("function frameCamera", 1)[1].split("function tick", 1)[0]
    assert "clientX" not in frame and "pointer" not in frame
    joined = js + html
    for banned in ("unpkg.com", "jsdelivr", "google-analytics", "googletagmanager"):
        assert banned not in joined
    vendor = (ROOT / "static/owl_builders/vendor/three.min.js").read_text(encoding="utf-8")
    assert "WebGLRenderer" in vendor
    assert "unpkg.com" not in vendor and "jsdelivr" not in vendor
    for block in (css, css.split("@media", 1)[1]):
        for declaration in __import__("re").findall(r"font-size:\s*[^;]+", block):
            assert declaration.strip().endswith("px")
            size = float(declaration.split(":", 1)[1].replace("px", "").strip())
            assert size >= 24


def test_init_db_skips_game_tables_until_the_flag_is_on(monkeypatch):
    from lesson_platform import db

    class Cursor:
        def __init__(self):
            self.statements = []
            self.rowcount = 0

        def execute(self, sql, params=None):
            self.statements.append(sql)
            self.rowcount = 0
            self._row = (None,)

        def fetchone(self):
            return self._row

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Conn:
        def __init__(self):
            self.cur = Cursor()
            self.closed = False

        def cursor(self):
            return self.cur

        def transaction(self):
            return self

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    previous = (db._pool, db._pool_pid, db._db_ready)
    monkeypatch.setenv("DATABASE_URL", "postgresql://127.0.0.1:9/lilowl_owl_flag")
    monkeypatch.delenv("OWL_BUILDERS_ENABLED", raising=False)
    try:
        off_conn = Conn()
        monkeypatch.setattr(db, "_direct_connect", lambda: off_conn)
        db._pool = None
        db._pool_pid = None
        db._db_ready = False
        assert db.init_db() is True
        assert db._pool is None
        assert off_conn.closed is True
        off = "\n".join(off_conn.cur.statements)
        assert "CREATE TABLE IF NOT EXISTS game_players" not in off
        monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
        on_conn = Conn()
        monkeypatch.setattr(db, "_direct_connect", lambda: on_conn)
        db._pool = None
        db._pool_pid = None
        db._db_ready = False
        assert db.init_db() is True
        assert db._pool is None
        on = "\n".join(on_conn.cur.statements)
        assert "CREATE TABLE IF NOT EXISTS game_players" in on
        assert "PENDING LEGAL REVIEW (Lil Owl Lawyer)" in on
        assert "pg_advisory_xact_lock" in on
        assert "lock_timeout = '2s'" in on
        assert "statement_timeout = '10s'" in on
    finally:
        db._pool, db._pool_pid, db._db_ready = previous
        from lesson_platform import owl_builders_store as game_store
        game_store.mark_app_schema_ready(False)


def test_a_failed_game_migration_leaves_the_lesson_pool_up(monkeypatch, caplog):
    import logging
    from lesson_platform import db

    class Cursor:
        def __init__(self):
            self.rowcount = 0

        def execute(self, sql, params=None):
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Conn:
        def __init__(self):
            self.closed = False

        def cursor(self):
            return Cursor()

        def transaction(self):
            return self

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    previous = (db._pool, db._pool_pid, db._db_ready)
    init_conn = Conn()
    monkeypatch.setattr(db, "_direct_connect", lambda: init_conn)
    monkeypatch.setenv("DATABASE_URL", "postgresql://127.0.0.1:9/lilowl_owl_flag")
    monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    monkeypatch.setenv("OWL_BUILDERS_BACKGROUND", "0")

    def boom(conn):
        raise RuntimeError("leaked-token-should-not-be-logged")

    monkeypatch.setattr(db, "apply_owl_builders_migration", boom)
    try:
        db._pool = None
        db._pool_pid = None
        db._db_ready = False
        with caplog.at_level(logging.ERROR, logger="lesson_platform.db"):
            assert db.init_db() is True
        assert db._pool is None
        assert db.enabled() is True
        assert init_conn.closed is True
        assert "RuntimeError" in caplog.text
        assert "leaked-token-should-not-be-logged" not in caplog.text
        from lesson_platform import owl_builders_store as game_store
        assert game_store.app_schema_ready() is False
    finally:
        db._pool, db._pool_pid, db._db_ready = previous
        from lesson_platform import owl_builders_store as game_store
        game_store.mark_app_schema_ready(False)
