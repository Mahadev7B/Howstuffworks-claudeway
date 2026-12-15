"""Public pages load lettering from this site, not from Google."""

import importlib
import re

GOOGLE_FONT_HOSTS = ("fonts.googleapis.com", "fonts.gstatic.com")
LESSON = {
    "title": "Why is the sky blue?",
    "slides": [{
        "title": "Blue light scatters",
        "explanation": "The air scatters it.",
        "fun_fact": "The sky changes color.",
        "narration": "Blue light scatters.",
        "image_data_url": "data:image/png;base64,aA==",
    }],
}


def _assert_no_google_fonts(text: str, label: str) -> None:
    for host in GOOGLE_FONT_HOSTS:
        assert host not in text, f"{host} in {label}"


def _stylesheet_paths(html: str) -> list[str]:
    return re.findall(r'<link[^>]+href="([^"]+\.css)"', html)


def test_main_pages_do_not_request_google_fonts(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SITE_PASSWORD", raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    monkeypatch.setattr(app_module.library, "list_published_cards", lambda: [{
        "slug": "sky-blue", "title": "Why is the sky blue?", "summary": "Light and air",
        "category": "Science", "sort_order": 1, "featured_rank": 1,
    }])
    monkeypatch.setattr(app_module.library, "get_published_lesson", lambda slug: {
        "lesson": LESSON, "title": "Why is the sky blue?", "summary": "Light and air", "category": "Science",
    } if slug == "sky-blue" else None)
    client = app_module.app.test_client()

    pages = {}
    for path in ("/", "/explore", "/explore/sky-blue", "/privacy", "/play/way-home"):
        response = client.get(path)
        assert response.status_code == 200, path
        pages[path] = response.get_data(as_text=True)
        policy = response.headers.get("Content-Security-Policy", "")
        _assert_no_google_fonts(policy, f"CSP {path}")
        # font-src is unset, so same-origin font files stay allowed.
        assert "font-src" not in policy or "'self'" in policy

    monkeypatch.setenv("SITE_PASSWORD", "gate-secret")
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-secret-not-dev")
    monkeypatch.setattr(app_module.app, "secret_key", "test-secret-not-dev")
    login = client.get("/login")
    assert login.status_code == 200
    pages["/login"] = login.get_data(as_text=True)

    from flask import render_template
    with app_module.app.test_request_context("/lesson?q=Why"):
        pages["lesson.html"] = render_template("lesson.html", question="Why is the sky blue?", lesson=LESSON)
        pages["error.html"] = render_template("error.html", question="", error="Try again")
        pages["share.html"] = render_template(
            "share.html", question="Why sky?", slug="share-old", lesson=LESSON, published=False,
        )

    styled = ("/", "/explore", "/explore/sky-blue", "/privacy", "/login", "lesson.html", "error.html", "share.html")
    for label in styled:
        assert 'href="/static/fonts/fonts.css"' in pages[label], label
    assert "fonts.googleapis.com" not in pages["/play/way-home"]

    css_paths = {"/static/style.css", "/static/fonts/fonts.css", "/static/home.css",
                 "/static/library.css", "/static/cinema-theme.css", "/static/waitlist.css",
                 "/static/lesson-cast.css", "/static/play/way-home/way-home.css"}
    for html in pages.values():
        _assert_no_google_fonts(html, "html")
        assert "preconnect" not in html
        css_paths.update(_stylesheet_paths(html))

    font_css = ""
    for path in sorted(css_paths):
        response = client.get(path)
        assert response.status_code == 200, path
        text = response.get_data(as_text=True)
        _assert_no_google_fonts(text, path)
        if path.endswith("/fonts/fonts.css"):
            font_css = text
    assert "@font-face" in font_css
    assert "font-family: 'Baloo 2'" in font_css
    assert "font-family: 'Nunito'" in font_css
    assert "font-family: 'Fredoka'" in font_css
    local_fonts = re.findall(r'url\("([^"]+\.woff2)"\)', font_css)
    assert local_fonts
    assert all(not url.startswith("http") for url in local_fonts)
    sample = client.get("/static/fonts/" + local_fonts[0])
    assert sample.status_code == 200
    assert sample.data[:4] == b"wOF2"
