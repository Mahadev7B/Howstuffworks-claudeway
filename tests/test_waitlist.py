"""3 free lessons, then a subscription waitlist question; saved copies and repeats stay free."""

import importlib
from pathlib import Path

import pytest
from flask import g, render_template

from lesson_platform import askers, ratelimit


@pytest.fixture
def site(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for name in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "STRIPE_SECRET_KEY", "STRIPE_PRICE_ID"):
        monkeypatch.delenv(name, raising=False)
    app_module = importlib.import_module("app")
    app_module.app.config.update(TESTING=True)
    monkeypatch.setattr(app_module.askers.db, "_pool", None)
    askers.reset_memory()
    ratelimit.reset()
    saved_questions = {"Already asked by someone?"}

    def fake_track(endpoint, question, ctx):
        if question not in saved_questions:
            g.lesson_generated = True
        return {"title": question, "slides": []}, None

    monkeypatch.setattr(app_module, "_track_lesson", fake_track)
    monkeypatch.setattr(app_module, "_question_is_saved", lambda q: q in saved_questions)
    monkeypatch.setattr(app_module, "check_question", lambda q: None)
    monkeypatch.setattr(app_module, "_client_context", lambda: {})
    yield app_module.app.test_client()
    askers.reset_memory()
    ratelimit.reset()


def ask(client, question):
    return client.post("/api/lesson", json={"question": question, "email": "mum@example.com", "parent_consent": True})


def answer(client, choice, email="mum@example.com"):
    return client.post("/api/waitlist", json={"email": email, "parent_consent": True, "choice": choice})


def test_three_free_lessons_then_the_waitlist_question(site):
    assert [ask(site, f"Lesson {n}?").get_json()["free_left"] for n in range(3)] == [2, 1, 0]
    blocked = ask(site, "Lesson 4?")
    assert blocked.status_code == 402
    body = blocked.get_json()
    assert body["code"] == "waitlist" and body["waitlist_choice"] is None
    assert "free month" not in body["error"]


def test_saved_copies_and_repeats_stay_free_after_three(site):
    for n in range(3):
        ask(site, f"Lesson {n}?")
    assert ask(site, "Already asked by someone?").status_code == 200
    assert ask(site, "Lesson 0?").status_code == 200


@pytest.mark.parametrize("choice", ["subscribe", "browsing", "price"])
def test_each_answer_is_saved_and_reported_back(site, choice):
    assert answer(site, choice).get_json() == {"ok": True, "choice": choice}
    for n in range(3):
        ask(site, f"Lesson {n}?")
    assert ask(site, "Lesson 4?").get_json()["waitlist_choice"] == choice


def test_answer_can_be_changed(site):
    answer(site, "browsing")
    answer(site, "subscribe")
    assert askers.allowance("mum@example.com", "x")["waitlist_choice"] == "subscribe"


@pytest.mark.parametrize("body,status", [({"email": "mum@example.com", "parent_consent": True, "choice": "free stuff"}, 400),
                                         ({"email": "mum@example.com", "choice": "subscribe"}, 400),
                                         ({"parent_consent": True, "choice": "subscribe"}, 400)])
def test_bad_answers_are_refused(site, body, status):
    assert site.post("/api/waitlist", json=body).status_code == status


def test_free_month_cannot_be_started_from_the_site(site):
    assert site.post("/api/trial/start", json={"email": "mum@example.com", "parent_consent": True}).status_code == 404


def test_lesson_page_asks_when_the_lesson_finishes(site):
    app_module = importlib.import_module("app")
    with app_module.app.test_request_context("/"):
        page = render_template("lesson.html", question="Why?", lesson={"title": "T", "slides": [
            {"title": "S", "explanation": "E", "fun_fact": "F", "narration": "N", "image_data_url": "data:image/png;base64,aA=="}]})
    assert 'id="waitlistBox"' in page and "waitlist.js" in page
    assert "lessonFinished()" in page
    assert "lessons are free" in page


def test_home_says_three_free_lessons_without_a_free_month(site, monkeypatch):
    app_module = importlib.import_module("app")
    monkeypatch.setattr(app_module.library, "list_published_cards", lambda: [])
    page = site.get("/").data
    assert b"Your first 3 lessons are free" in page
    assert b"free month" not in page.lower()
    assert b"waitlist.js" in page


def test_two_more_lessons_after_review_and_the_question_comes_back(site):
    answer(site, "browsing")
    for n in range(3):
        ask(site, f"Lesson {n}?")
    assert ask(site, "Lesson 4?").status_code == 402
    assert askers.grant_bonus("mum@example.com", 2) is True
    reply = ask(site, "Lesson 4?")
    assert reply.status_code == 200
    body = reply.get_json()
    assert body["free_left"] == 1 and body["free_limit"] == 5
    assert body["waitlist_choice"] is None  # Cleared, so the lesson page asks again.
    assert ask(site, "Lesson 5?").get_json()["free_left"] == 0
    blocked = ask(site, "Lesson 6?").get_json()
    assert blocked["code"] == "waitlist"
    assert blocked["error"] == (
        "You've used your free new questions for now. The 30-lesson library is still free to watch, "
        "and subscriptions with more new lessons are coming soon."
    )


def test_grant_needs_an_existing_email(site):
    assert askers.grant_bonus("nobody@example.com", 2) is False


def test_parent_can_ask_for_more_and_approval_clears_the_request(site):
    for n in range(3):
        ask(site, f"Lesson {n}?")
    blocked = ask(site, "Lesson 4?").get_json()
    assert blocked["code"] == "waitlist" and blocked["more_requested"] is False
    sent = site.post("/api/more-lessons", json={"email": "mum@example.com", "parent_consent": True})
    assert sent.get_json() == {"ok": True}
    assert ask(site, "Lesson 4?").get_json()["more_requested"] is True
    askers.grant_bonus("mum@example.com", 2)
    assert askers.allowance("mum@example.com", "x")["more_requested"] is False
    assert ask(site, "Lesson 4?").status_code == 200


def test_more_lessons_needs_consent_and_a_known_email(site):
    assert site.post("/api/more-lessons", json={"email": "mum@example.com"}).status_code == 400
    assert site.post("/api/more-lessons", json={"email": "new@example.com", "parent_consent": True}).status_code == 404


def test_limit_screen_has_the_ask_for_more_button(site, monkeypatch):
    app_module = importlib.import_module("app")
    monkeypatch.setattr(app_module.library, "list_published_cards", lambda: [])
    page = site.get("/").data
    assert b'id="moreBtn"' in page and b"Ask for 2 more free lessons" in page


WAITLIST_COPY = (
    "Want more new lessons? Join the waitlist.",
    "A note for grown-ups: subscriptions aren't open yet, so nothing is charged and no card is needed. "
    "We're planning a subscription with more new lessons for about $4.99 a month (details and price may change). "
    "Tell us which sounds like you, and we'll keep you posted.",
    "I want more new lessons for about $4.99 a month. Add me to the waitlist.",
    "I am just trying it out and may not come back.",
    "I like it, but $4.99 a month is more than I would pay.",
    "Join the waitlist (no payment)",
    "We'll only email this parent address about the waitlist or a subscription, never general marketing. "
    "To be removed, email Asklilowl@gmail.com or use the unsubscribe link in any email.",
    "We'll email you when subscriptions open.",
)
OLD_SUBSCRIBE_TEXT = "Subscribe for $4.99"


def test_new_waitlist_copy_renders_and_old_subscribe_text_is_gone(site, monkeypatch):
    app_module = importlib.import_module("app")
    monkeypatch.setattr(app_module.library, "list_published_cards", lambda: [])
    page = site.get("/").get_data(as_text=True)
    script_response = site.get("/static/waitlist.js")
    assert script_response.status_code == 200
    script = script_response.get_data(as_text=True)
    rendered = page + "\n" + script
    for text in WAITLIST_COPY:
        assert text in rendered
    assert "Join the waitlist (no payment)" in page
    assert OLD_SUBSCRIBE_TEXT not in page
    assert OLD_SUBSCRIBE_TEXT not in script
    assert "{ id: 'subscribe', label: 'I want more new lessons for about $4.99 a month. Add me to the waitlist.' }" in script
    assert "{ id: 'browsing', label: 'I am just trying it out and may not come back.' }" in script
    assert "{ id: 'price', label: 'I like it, but $4.99 a month is more than I would pay.' }" in script
    with app_module.app.test_request_context("/"):
        lesson = render_template("lesson.html", question="Why?", lesson={"title": "T", "slides": [
            {"title": "S", "explanation": "E", "fun_fact": "F", "narration": "N", "image_data_url": "data:image/png;base64,aA=="}]})
    assert "waitlist.js" in lesson and OLD_SUBSCRIBE_TEXT not in lesson
    root = Path(__file__).resolve().parents[1]
    for folder in ("templates", "static"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.suffix in {".html", ".js", ".css"}:
                assert OLD_SUBSCRIBE_TEXT not in path.read_text(encoding="utf-8"), path


WAITLIST_HEADLINE = (
    "You've used your free new questions for now. The 30-lesson library is still free to watch, "
    "and subscriptions with more new lessons are coming soon."
)
SUBSCRIPTION_REQUIRED_MESSAGE = (
    "You've used your free new questions for now. The lesson library is still free to watch. "
    "Subscriptions aren't open yet, but a grown-up can join the waitlist without paying."
)


def test_cap_returns_the_waitlist_headline(site):
    for n in range(3):
        assert ask(site, f"Cap {n}?").status_code == 200
    blocked = ask(site, "Cap 4?")
    assert blocked.status_code == 402
    body = blocked.get_json()
    assert body["code"] == "waitlist"
    assert body["error"] == WAITLIST_HEADLINE


def test_subscription_required_keeps_its_code_and_uses_the_new_message(site, monkeypatch):
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_example")
    monkeypatch.setenv("STRIPE_PRICE_ID", "price_monthly")
    monkeypatch.setattr(askers, "WAITLIST_INSTEAD_OF_TRIAL", False)
    import time
    askers._memory_trial["mum@example.com"] = time.time() - (askers.TRIAL_DAYS + 1) * 86400
    for n in range(3):
        assert ask(site, f"Paid cap {n}?").status_code == 200
    blocked = ask(site, "Paid cap 4?")
    assert blocked.status_code == 402
    body = blocked.get_json()
    assert body["code"] == "subscription_required"
    assert body["error"] == SUBSCRIPTION_REQUIRED_MESSAGE


def test_old_free_lesson_headlines_are_gone_from_templates_and_static():
    root = Path(__file__).resolve().parents[1]
    gone = ("That's your 3 free lessons", "Subscriptions with unlimited lessons")
    files = list((root / "templates").rglob("*.html")) + list((root / "static").rglob("*.js"))
    files += list((root / "static").rglob("*.css"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for phrase in gone:
            assert phrase not in text, path


def test_subscribe_button_handler_does_not_open_checkout():
    """The button only opens the waitlist. Server billing code is out of this check."""
    root = Path(__file__).resolve().parents[1]
    forbidden = ("/api/subscribe", "checkout", "Opening secure checkout")
    client_files = list((root / "templates").rglob("*.html")) + list((root / "static").rglob("*.js"))
    assert client_files
    for path in client_files:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, path
    index = (root / "templates" / "index.html").read_text(encoding="utf-8")
    handler = index.split("subscribeBtn.addEventListener('click'", 1)[1].split("let activeAbort", 1)[0]
    waitlist = (root / "static" / "waitlist.js").read_text(encoding="utf-8")
    for needle in forbidden:
        assert needle not in handler
        assert needle not in waitlist
    assert "Waitlist.render" in handler
    assert "askerEmail" in handler
    assert ".waitlist-choice" in handler


def test_question_box_has_a_minus_button_to_close_it(site, monkeypatch):
    app_module = importlib.import_module("app")
    monkeypatch.setattr(app_module.library, "list_published_cards", lambda: [])
    page = site.get("/").get_data(as_text=True)
    assert 'id="owlMinimize"' in page and 'aria-label="Close the question box"' in page
