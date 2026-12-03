"""Owl Pairs stays behind the site gate and only reads local lesson files."""

import ast
import json
import re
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

    held = set(app_module.library.PUBLISH_ALL_HOLD)

    def publication(slug):
        if slug in held:
            return None
        item = catalog.get(slug)
        return _publication(item["title"]) if item else None

    monkeypatch.setattr(app_module.library, "get_published_lesson", publication)
    adapter = app_module.app.url_map.bind("localhost")
    page = client.get("/play/pairs")
    assert page.status_code == 200
    body = page.get_data(as_text=True)
    deck = {lesson["slug"] for lesson in app_module.owl_pairs.pairs_page()["lessons"]}
    assert deck.isdisjoint(held)
    assert len(deck) == len(catalog) - len(held & set(catalog))

    for slug, entry in facts.items():
        assert isinstance(entry, dict)
        fact = entry.get("fact")
        assert isinstance(fact, str) and fact.strip()
        assert entry.get("lesson_url") == f"/explore/{slug}"
        endpoint, args = adapter.match(entry["lesson_url"])
        assert endpoint == "explore_lesson"
        assert args == {"slug": slug}
        thumb_endpoint, thumb_args = adapter.match(f"/explore/{slug}/thumbnail.webp")
        assert thumb_endpoint == "explore_thumbnail"
        assert thumb_args == {"slug": slug}
        lesson = client.get(entry["lesson_url"])
        if slug in held:
            assert lesson.status_code == 404
            assert f"/explore/{slug}" not in body
            assert slug not in deck
        else:
            assert lesson.status_code == 200
            assert slug in lesson.get_data(as_text=True)
            assert f"/explore/{slug}" in body


def test_held_slugs_never_enter_the_deck_nest_or_links(site):
    app_module, client = site
    held = set(app_module.library.PUBLISH_ALL_HOLD)
    assert "solve-a-2x2-rubiks-cube" in held
    assert "solve-a-2x2-rubiks-cube" in _facts()
    page = app_module.owl_pairs.pairs_page()
    slugs = [lesson["slug"] for lesson in page["lessons"]]
    assert len(slugs) == 29
    assert set(slugs).isdisjoint(held)
    body = client.get("/play/pairs").get_data(as_text=True)
    from html import unescape
    payload = json.loads(unescape(re.search(r'id="pairs-data"[^>]*>(.*?)</script>', body).group(1)))
    for lesson in payload["lessons"]:
        assert lesson["slug"] not in held
        assert lesson["lesson_url"] == "/explore/" + lesson["slug"]
        assert lesson["lesson_url"] not in {f"/explore/{slug}" for slug in held}
    for slug in held:
        assert slug not in body
        assert f"/explore/{slug}" not in body
    assert "solve-a-2x2-rubiks-cube" in _catalog()
    game_js = "\n".join((
        (ROOT / "static" / "pairs.js").read_text(encoding="utf-8"),
        (ROOT / "static" / "pairs-rounds.js").read_text(encoding="utf-8"),
        TEMPLATE_PATH.read_text(encoding="utf-8"),
    ))
    assert "solve-a-2x2-rubiks-cube" not in game_js
    import subprocess
    pool = json.dumps([{"slug": slug} for slug in slugs])
    script = f"""
const rounds = require("./static/pairs-rounds.js");
const pool = {pool};
const banned = "solve-a-2x2-rubiks-cube";
if (pool.some((lesson) => lesson.slug === banned)) process.exit(2);
let deck = [];
let last = "";
for (let n = 0; n < pool.length + 5; n += 1) {{
  const draw = rounds.drawLessons(deck, pool, 1, Math.random, last);
  if (draw.lessons.length !== 1) process.exit(3);
  if (draw.lessons.some((lesson) => lesson.slug === banned)) process.exit(4);
  last = draw.lessons[0].slug;
  deck = draw.deck;
}}
deck = [];
last = "";
for (let n = 0; n < 20; n += 1) {{
  const draw = rounds.drawLessons(deck, pool, 2, Math.random, last);
  if (draw.lessons.length !== 2) process.exit(5);
  if (draw.lessons.some((lesson) => lesson.slug === banned)) process.exit(6);
  last = draw.lessons[draw.lessons.length - 1].slug;
  deck = draw.deck;
}}
console.log("ok");
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr or result.stdout


def test_no_fact_mentions_360():
    for slug, entry in _facts().items():
        assert "360" not in entry["fact"], slug


REVIEWED_FACTS = {
    "the-biggest-countries-on-earth": (
        "Russia is the biggest country by land area. The order of other big countries, "
        "like Canada, the United States, and China, can change if lakes and rivers "
        "inside their borders are counted."
    ),
    "what-is-taekwondo": (
        "Taekwondo is a martial art that developed in Korea. It uses kicks, blocks, and patterns. "
        "Colored belts can mark progress, and many classes teach control and respect."
    ),
    "what-makes-pigeons-special": (
        "A pigeon is a familiar city bird that comes from the wild rock dove. "
        "Pigeons can find their way home using more than one clue."
    ),
    "solve-a-2x2-rubiks-cube": "This lesson shows a move-by-move way to solve a 2×2 Rubik's Cube.",
    "why-is-the-sky-blue": (
        "Air scatters blue sunlight across the sky more than red light. "
        "That is part of why the daytime sky looks blue and sunsets can look red."
    ),
    "where-jumping-spiders-live": (
        "Jumping spiders are tiny, sharp-eyed hunters. "
        "You can look for them (without touching) in gardens, forests, and on sunny walls."
    ),
    "indias-amazing-languages": (
        "Many languages are spoken across India. The Constitution lists 22 of them, "
        "many more are spoken too, and different scripts are used to write them."
    ),
}


def test_reviewed_fact_wording_is_exact():
    facts = _facts()
    catalog = _catalog()
    for slug, fact in REVIEWED_FACTS.items():
        assert facts[slug]["fact"] == fact
        assert slug in catalog
    cube = facts["solve-a-2x2-rubiks-cube"]["fact"]
    assert "2×2" in cube
    assert "2x2" not in cube.lower()
    joined = "\n".join(entry["fact"] for entry in facts.values())
    for stale in (
        "the training builds control and respect",
        "a relative of the wild rock dove",
        "move-by-move draft",
        "Constitution's list of 22",
    ):
        assert stale not in joined


def test_speech_stops_immediately():
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    stop = js[js.index("function stopSpeaking"):js.index("function setMuted")]
    assert "speechSynthesis.cancel()" in stop
    assert "setTimeout" not in stop
    muted = js[js.index("function setMuted"):js.index("function speak")]
    assert "if (muted) stopSpeaking();" in muted
    assert "setTimeout" not in muted
    speak = js[js.index("function speak"):js.index("function selectedSize")]
    assert speak.index("stopSpeaking()") < speak.index("speechSynthesis.speak(")
    assert 'addEventListener("pagehide", stopSpeaking)' in js
    assert 'addEventListener("beforeunload", stopSpeaking)' in js
    assert 'getElementById("stop-speech").addEventListener("click", stopSpeaking)' in js
    assert 'id="stop-speech"' in template
    assert "Stop voice" in template
    assert 'nextRound.addEventListener("click", function () {\n    stopSpeaking();' in js
    assert 'if (event.key !== "Enter") return;' in js


def test_pairs_js_does_not_send_game_state():
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    for banned in ("fetch(", "XMLHttpRequest", "sendBeacon"):
        assert banned not in js
    for banned in ("URLSearchParams", "location.href", "location.search", ".submit(", "navigator.sendBeacon"):
        assert banned not in js
    assert "<form" not in template.lower()
    assert 'type="submit"' not in template


def test_game_ships_no_minecraft_or_rubiks_artwork():
    mark = re.compile(
        r"(minecraft|rubik\w*|creeper|mojang).{0,40}\.(?:png|jpe?g|webp|gif|svg|ico)",
        re.IGNORECASE,
    )
    game_files = [
        TEMPLATE_PATH,
        ROOT / "static" / "pairs.css",
        ROOT / "static" / "pairs.js",
        ROOT / "lesson_platform" / "owl_pairs.py",
        FACTS_PATH,
    ]
    for path in game_files:
        text = path.read_text(encoding="utf-8")
        assert mark.search(text) is None, path.name
        assert "data:image" not in text
    css = (ROOT / "static" / "pairs.css").read_text(encoding="utf-8")
    assert re.findall(r"url\(([^)]+)\)", css) == [
        '"fonts/Inter-Regular.ttf"',
        '"fonts/Inter-SemiBold.ttf"',
        '"fonts/Inter-Bold.ttf"',
        '"card-stars.svg"',
    ]
    images = [
        name for name in re.findall(r"filename='([^']+)'", TEMPLATE_PATH.read_text(encoding="utf-8"))
        if re.search(r"\.(?:png|svg|jpe?g|webp|gif|ico)$", name)
    ]
    assert set(images) == {"favicon.svg", "brand/owl-cutout.png", "brand/wordmark.png"}


def test_face_down_cards_are_not_dashed_and_the_phone_nest_starts_collapsed():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="nest-toggle"' in template
    assert 'aria-expanded="false"' in template
    assert "leaf-back-svg" not in template
    css = (ROOT / "static" / "pairs.css").read_text(encoding="utf-8")
    assert ".leaf-card.is-up:not(.is-matched)" in css
    assert "7px dashed #FFF6D8" in css
    assert ".fact-nest:not(.is-open) .nest-body { display: none; }" in css
    assert "border-radius: 18px" in css


def test_no_leaf_in_user_visible_copy():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    visible = re.findall(r'(?:aria-label|title|alt)="([^"]*)"', template)
    visible.append(re.sub(r"<[^>]+>", " ", template))
    for value in visible:
        assert "leaf" not in value.lower()
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    for value in re.findall(r'"([^"\\]*)"', js):
        cleaned = re.sub(r"leaf-(?:card|grid|face|back|shape)", "", value)
        assert "leaf" not in cleaned.lower(), value


def test_back_colors_never_mark_a_true_pair():
    import subprocess
    script = r"""
const backs = require("./static/pairs-backs.js");
const allowed = new Set(backs.COLORS);
function board(size) {
  const cards = [];
  for (let i = 0; i < size / 2; i += 1) {
    cards.push({ slug: "lesson-" + i });
    cards.push({ slug: "lesson-" + i });
  }
  for (let i = cards.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    const hold = cards[i];
    cards[i] = cards[j];
    cards[j] = hold;
  }
  return cards;
}
for (const size of [2, 4]) {
  for (let trial = 0; trial < 40; trial += 1) {
    const cards = board(size);
    const colors = backs.assignBacks(cards, Math.random);
    if (colors.length !== cards.length) process.exit(2);
    const seen = {};
    cards.forEach((card, index) => {
      if (!allowed.has(colors[index])) process.exit(3);
      (seen[card.slug] = seen[card.slug] || []).push(colors[index]);
    });
    Object.keys(seen).forEach((slug) => {
      if (seen[slug][0] === seen[slug][1]) process.exit(4);
    });
  }
}
console.log("ok");
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr or result.stdout


def test_setup_offers_two_or_four_cards_only():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    sizes = re.findall(r'name="size" value="(\d+)"', template)
    assert sizes == ["2", "4"]
    assert 'name="size" value="2" checked' in template
    for banned in ("3 cards", "6 cards", "12 cards", "16 cards"):
        assert banned not in template
    assert "Next round" in template
    assert 'id="next-round"' in template
    assert "min-height: 60px" in (ROOT / "static" / "pairs.css").read_text(encoding="utf-8")
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    assert "HootRounds.rememberedSize" in js
    assert "HootRounds.drawLessons" in js
    assert "link.href = lesson.lesson_url" in js
    assert 'makeCard(lesson, "fact")' not in js
    assert "this round has" not in js
    assert "size === 12" not in js
    assert "Play again" not in template
    assert "Hoot says" not in template
    assert "leaf" not in re.search(r'class="setup-lead">(.*?)</p>', template).group(1).lower()


def test_saved_long_boards_are_ignored_and_the_series_continues():
    import subprocess
    script = r"""
const rounds = require("./static/pairs-rounds.js");
["6", "12", "16", "3", "8", "0", "", "2", null, undefined].forEach((value) => {
  if (rounds.rememberedSize(value) !== 2) process.exit(2);
});
if (rounds.rememberedSize("4") !== 4) process.exit(3);
if (rounds.rememberedSize(4) !== 4) process.exit(3);

const pool = Array.from({ length: 29 }, (_, i) => ({ slug: "lesson-" + i }));
let deck = [];
let last = "";
const firstPass = [];
for (let i = 0; i < pool.length; i += 1) {
  const draw = rounds.drawLessons(deck, pool, 1, Math.random, last);
  if (draw.lessons.length !== 1) process.exit(4);
  firstPass.push(draw.lessons[0].slug);
  last = draw.lessons[0].slug;
  deck = draw.deck;
}
if (new Set(firstPass).size !== pool.length) process.exit(5);
const extra = rounds.drawLessons(deck, pool, 1, Math.random, last);
if (extra.lessons.length !== 1) process.exit(6);
if (!pool.some((lesson) => lesson.slug === extra.lessons[0].slug)) process.exit(7);
if (extra.lessons[0].slug === last) process.exit(8);

deck = [];
last = "";
for (let i = 0; i < 20; i += 1) {
  const draw = rounds.drawLessons(deck, pool, 2, Math.random, last);
  if (draw.lessons.length !== 2) process.exit(9);
  if (draw.lessons[0].slug === draw.lessons[1].slug) process.exit(10);
  last = draw.lessons[1].slug;
  deck = draw.deck;
}

const only = [{ slug: "solo" }];
const short = rounds.drawLessons([], only, 2, Math.random, "");
if (short.lessons.length !== 1) process.exit(11);
const again = rounds.drawLessons(short.deck, only, 1, Math.random, "solo");
if (again.lessons.length !== 1 || again.lessons[0].slug !== "solo") process.exit(12);

const forced = rounds.drawLessons([], [{ slug: "a" }, { slug: "b" }, { slug: "c" }], 1, () => 0, "a");
if (forced.lessons.length !== 1 || forced.lessons[0].slug === "a") process.exit(13);
console.log("ok");
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr or result.stdout


INTRO_COPY = (
    "Welcome to Hoot's Fact Hunt! Hoot found some fun facts. "
    "Flip two cards to find the matching pair. When they match, the fact goes in Hoot's nest. "
    "Ready? Let's go!"
)


def test_caption_label_is_fun_fact(site):
    _app_module, client = site
    body = client.get("/play/pairs").get_data(as_text=True)
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    assert "Hoot says" not in body
    assert "Hoot says" not in js
    label = re.search(r'class="who"[^>]*>(.*?)</div>', body, re.S)
    text = " ".join(re.sub(r"<[^>]+>", " ", label.group(1)).split())
    assert text == "Fun fact"
    assert "Hoot's Fact Hunt" in body
    assert "Hoot's fact nest" in body
    assert "speak(lesson.fact)" in js


def test_intro_is_local_and_cancels_speech_on_the_way_out():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "pairs.css").read_text(encoding="utf-8")
    intro = template[template.index('id="how-to-play"'):template.index('id="game-setup"')]
    assert INTRO_COPY in intro
    assert "Hoot says" not in intro
    assert "Fun fact" not in intro
    assert ">Start</span>" in intro
    assert ">Skip</span>" in intro
    assert ">Replay</span>" in intro
    assert ".intro-start" in css
    assert "min-height: 60px" in css
    leave = js[js.index("function leaveIntro"):js.index("function selectedSize")]
    assert leave.index("stopSpeaking()") < leave.index("beginSeries()")
    assert "introCaption.textContent" in js
    assert 'document.getElementById("intro-replay").addEventListener("click", speakIntro)' in js
    assert 'document.getElementById("intro-start").addEventListener("click", leaveIntro)' in js
    assert 'document.getElementById("intro-skip").addEventListener("click", leaveIntro)' in js
    assert "hoot-pairs-intro" in js
    assert "localStorage" in js
    assert "document.cookie" not in js
    assert "fetch(" not in js


def test_leaving_the_intro_keeps_an_in_progress_round():
    js = (ROOT / "static" / "pairs.js").read_text(encoding="utf-8")
    leave = js[js.index("function leaveIntro"):js.index("function selectedSize")]
    assert "HootRounds.leavingIntro(roundNumber)" in leave
    resume_at = leave.index('=== "resume"')
    begin_at = leave.index("beginSeries()")
    assert resume_at < begin_at
    resume = leave[resume_at:begin_at]
    assert "return" in resume
    assert "beginSeries" not in resume
    assert "deal(" not in resume
    assert "roundNumber =" not in leave
    assert "lessonDeck" not in leave
    import subprocess
    script = r"""
const rounds = require("./static/pairs-rounds.js");
if (rounds.leavingIntro(0) !== "begin") process.exit(2);
if (rounds.leavingIntro(1) !== "resume") process.exit(3);
if (rounds.leavingIntro(4) !== "resume") process.exit(4);
console.log("ok");
"""
    result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr or result.stdout


def test_template_includes_mute_caption_and_noindex():
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    assert 'id="mute-toggle"' in template
    assert 'class="btn-label">Mute</span>' in template
    assert "Stop voice" in template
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
    assert modules <= {"json", "pathlib", "lesson_platform"}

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
        (ROOT / "static" / "pairs-rounds.js").read_text(encoding="utf-8"),
        (ROOT / "static" / "pairs.css").read_text(encoding="utf-8"),
        TEMPLATE_PATH.read_text(encoding="utf-8"),
    ))
    lowered = blob.lower()
    for banned in _OUTBOUND:
        assert banned.lower() not in lowered
