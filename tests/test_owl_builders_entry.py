"""Homepage and /play entries for Owl Builders, gated by OWL_BUILDERS_ENABLED."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "correct-horse-battery"
BANNED_HOSTS = (
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "unpkg.com",
    "jsdelivr",
    "cdnjs",
    "google-analytics",
    "googletagmanager",
)


def _client(monkeypatch, *, flag=False, password=None):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("OWL_BUILDERS_ENABLED", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-owl-entry")
    if flag:
        monkeypatch.setenv("OWL_BUILDERS_ENABLED", "1")
    if password:
        monkeypatch.setenv("SITE_PASSWORD", password)
    import app as app_module
    app_module.app.config.update(TESTING=True)
    monkeypatch.setitem(app_module.app.config, "SESSION_COOKIE_SECURE", False)
    return app_module, app_module.app.test_client()


def _sign_in(client, nxt):
    posted = client.post("/login", data={"password": PASSWORD, "next": nxt})
    assert posted.status_code == 302
    assert urlsplit(posted.headers["Location"]).path == nxt


def test_homepage_shows_owl_builders_after_the_site_password(monkeypatch):
    _, client = _client(monkeypatch, flag=True, password=PASSWORD)
    locked = client.get("/")
    assert locked.status_code == 302
    assert "/login" in locked.headers["Location"]
    _sign_in(client, "/")
    home = client.get("/").get_data(as_text=True)
    assert "Owl Builders" in home
    assert "Build a home" in home
    assert 'href="/play/owl-builders"' in home
    assert "fonts.googleapis.com" not in home
    assert "fonts.gstatic.com" not in home


def test_homepage_hides_owl_builders_when_the_flag_is_off(monkeypatch):
    _, client = _client(monkeypatch, flag=False, password=PASSWORD)
    _sign_in(client, "/")
    home = client.get("/").get_data(as_text=True)
    assert "owl-builders" not in home
    assert "Owl Builders" not in home


def test_play_index_requires_the_site_password(monkeypatch):
    _, client = _client(monkeypatch, flag=True, password=PASSWORD)
    locked = client.get("/play")
    assert locked.status_code == 302
    location = urlsplit(locked.headers["Location"])
    assert location.path == "/login"
    assert parse_qs(location.query)["next"] == ["/play"]
    _sign_in(client, "/play")
    opened = client.get("/play")
    assert opened.status_code == 200
    assert opened.headers["X-Robots-Tag"] == "noindex, nofollow"


def test_play_index_lists_owl_builders_when_the_flag_is_on(monkeypatch):
    _, client = _client(monkeypatch, flag=True)
    page = client.get("/play")
    assert page.status_code == 200
    body = page.get_data(as_text=True)
    assert "Owl Builders" in body
    assert "Build a home" in body
    assert 'href="/play/owl-builders"' in body
    assert "way-home" not in body
    assert 'href="/static/fonts/fonts.css"' in body
    assert "/static/brand/owl-cutout.png" in body
    for host in BANNED_HOSTS:
        assert host not in body
    assert "https://" not in body
    assert "http://" not in body


def test_play_index_hides_owl_builders_when_the_flag_is_off(monkeypatch):
    _, client = _client(monkeypatch, flag=False, password=PASSWORD)
    locked = client.get("/play")
    assert locked.status_code == 302
    assert "/login" in locked.headers["Location"]
    _sign_in(client, "/play")
    body = client.get("/play").get_data(as_text=True)
    assert "owl-builders" not in body
    assert "Owl Builders" not in body
    assert "way-home" not in body


def test_owl_builders_page_still_loads_when_the_flag_is_on(monkeypatch):
    _, client = _client(monkeypatch, flag=True)
    page = client.get("/play/owl-builders")
    assert page.status_code == 200
    body = page.get_data(as_text=True)
    assert "Build a home" in body
    assert "Let's build" in body
    assert 'id="start-play"' in body
    assert 'id="replay" hidden' in body
    assert 'id="delete-builds"' in body
    assert 'id="mute"' in body
    assert "/static/brand/owl-cutout.png" in body
    assert 'href="/static/fonts/fonts.css"' in body
    assert "<ellipse" not in body
    for host in BANNED_HOSTS:
        assert host not in body
    assert "https://" not in body
    assert "http://" not in body


def test_play_stays_out_of_the_sitemap_and_robots(monkeypatch):
    app_module, client = _client(monkeypatch, flag=True)
    assert app_module.public_sitemap_paths() == ["/", "/explore", "/privacy"]
    assert all(not path.startswith("/play") for path in app_module.public_sitemap_paths())
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://www.asklilowl.com")
    sitemap = client.get("/sitemap.xml").get_data(as_text=True)
    assert "/play" not in sitemap
    assert "owl-builders" not in sitemap
    robots = client.get("/robots.txt").get_data(as_text=True)
    assert "Disallow: /play\n" in robots
    monkeypatch.setenv("SITE_PASSWORD", PASSWORD)
    assert client.get("/robots.txt").get_data(as_text=True) == "User-agent: *\nDisallow: /\n"


def test_owl_builders_assets_stay_on_this_site_and_use_site_type():
    html = (ROOT / "templates/play_owl_builders.html").read_text(encoding="utf-8")
    index = (ROOT / "templates/play_index.html").read_text(encoding="utf-8")
    css = (ROOT / "static/owl_builders/owl-builders.css").read_text(encoding="utf-8")
    js = (ROOT / "static/owl_builders/owl-builders.js").read_text(encoding="utf-8")
    for text in (html, index, css, js):
        for host in BANNED_HOSTS:
            assert host not in text
        assert "https://" not in text
        assert "http://" not in text
    assert "url_for('static', filename='fonts/fonts.css')" in html
    assert "url_for('static', filename='brand/owl-cutout.png')" in html
    assert "Baloo 2" in css
    assert "Nunito" in css
    assert ".pause()" in js
    assert "currentAudio" in js
    assert "document.cookie" not in js
    assert 'id="level1-art"' in html
    assert 'id="level1-owl"' in html
    assert 'id="next-level"' not in html
    assert "Next level" not in html
    assert "owl-builders-scene.js" not in html
    assert "three-addons.js" not in html
    assert "level1-golden-owl.png" in js
    assert "level1-complete.png" in js
    assert "level1-empty.png" in js
    assert "level1-foundation.png" in js
    assert "speechSynthesis" in js
    assert "level1UsesSpeech" in js
    assert 'data-level") === "1"' in js
    assert "Pick a piece" in html
    assert "Left roof" in html
    assert "Middle roof" in html
    assert "Right roof" in html
    assert "Lower" not in html
    assert 'id="rotate-piece"' not in html
    assert 'id="place-piece"' not in html
    forget = js.split("function forgetPlayer", 1)[1].split("deleteBtn.addEventListener", 1)[0]
    assert "stopVoice()" in forget
    art = ROOT / "static/owl_builders/art"
    for name in (
        "level1-empty.png",
        "level1-foundation.png",
        "level1-base.png",
        "level1-wall-1.png",
        "level1-wall-2.png",
        "level1-wall-3.png",
        "level1-wall-4.png",
        "level1-floor.png",
        "level1-door.png",
        "level1-roof.png",
        "level1-roof-1.png",
        "level1-roof-2.png",
        "level1-complete.png",
        "level1-golden-owl.png",
    ):
        plate = art / name
        assert plate.is_file() and plate.stat().st_size > 1000
        assert plate.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image
    import numpy as np

    empty = np.array(Image.open(art / "level1-empty.png").convert("RGB")).astype(np.int16)
    foundation = np.array(Image.open(art / "level1-foundation.png").convert("RGB")).astype(np.int16)
    base = np.array(Image.open(art / "level1-base.png").convert("RGB")).astype(np.int16)
    roof_1 = np.array(Image.open(art / "level1-roof-1.png").convert("RGB")).astype(np.int16)
    roof_2 = np.array(Image.open(art / "level1-roof-2.png").convert("RGB")).astype(np.int16)
    wall = np.array(Image.open(art / "level1-wall-4.png").convert("RGB")).astype(np.int16)
    def pencil_mask(plate):
        return (
            (plate.sum(axis=2) > 170)
            & (np.abs(plate[:, :, 0] - plate[:, :, 2]) < 40)
            & (np.abs(plate[:, :, 0] - plate[:, :, 1]) < 30)
        )

    # Empty plot is the pencil platform. The slab and stairs are not there yet.
    assert pencil_mask(empty)[1040:1180, 800:1500].mean() > 0.08
    assert empty[1480:1600, 700:1600].sum(axis=2).mean() < 160
    assert np.abs(foundation[980:1180, 900:1400] - empty[980:1180, 900:1400]).sum() > 200000
    # The connected stairs sit on the base plate, in front of the deck.
    assert np.abs(base[1128:1388, 800:1112] - empty[1128:1388, 800:1112]).sum() > 200000
    assert np.abs(base[1128:1388, 800:1112] - foundation[1128:1388, 800:1112]).sum() > 200000
    left_roof = np.array(Image.open(art / "piece-roof-left.png").convert("RGBA"))
    middle_roof = np.array(Image.open(art / "piece-roof-middle.png").convert("RGBA"))
    right_roof = np.array(Image.open(art / "piece-roof-right.png").convert("RGBA"))
    assert np.abs(left_roof.astype(np.int16) - middle_roof.astype(np.int16)).sum() > 20000
    assert np.abs(middle_roof.astype(np.int16) - right_roof.astype(np.int16)).sum() > 20000
    assert np.abs(left_roof.astype(np.int16) - right_roof.astype(np.int16)).sum() > 20000
    # Graphite, not a blue glass recolor.
    assert pencil_mask(empty).mean() > 0.02
    glass = (empty[:, :, 2] > empty[:, :, 0] + 28) & (empty.sum(axis=2) > 220)
    assert glass.mean() < pencil_mask(empty).mean()
    # Roof panels fill left to right. The right roof stays open until the last piece.
    complete = np.array(Image.open(art / "level1-complete.png").convert("RGB")).astype(np.int16)
    left_1 = np.abs(roof_1[560:820, 640:980] - wall[560:820, 640:980]).sum()
    right_1 = np.abs(roof_1[620:860, 1500:1780] - wall[620:860, 1500:1780]).sum()
    mid_2 = np.abs(roof_2[540:820, 1040:1360] - wall[540:820, 1040:1360]).sum()
    right_2 = np.abs(roof_2[620:860, 1500:1780] - wall[620:860, 1500:1780]).sum()
    right_done = np.abs(complete[620:860, 1500:1780] - wall[620:860, 1500:1780]).sum()
    assert left_1 > 200000
    assert left_1 > right_1 * 2
    assert mid_2 > 200000
    assert right_2 < mid_2
    assert right_done > right_2 + 200000
    for name in (
        "piece-base.png",
        "piece-step.png",
        "piece-wall.png",
        "piece-round.png",
        "piece-roof-left.png",
        "piece-roof-middle.png",
        "piece-roof-right.png",
    ):
        sprite = art / name
        assert sprite.is_file() and sprite.stat().st_size > 1000
    assert not (ROOT / "lesson_platform/owl_builders_levels.py").exists()
    assert not (ROOT / "static/owl_builders/assets/golden-owl.glb").exists()
    assert not (ROOT / "static/owl_builders/owl-builders-scene.js").exists()
    assert not (ROOT / "scripts/build_golden_owl.py").exists()
