"""HowStuffWorks - Claudeway

A Flask app that turns any 'How does X work?' question into a kid-friendly
4-slide illustrated lesson with voiceover.

Powered by Claude (single API call per lesson).
Images: Claude-generated SVG (free).
Voiceover: browser Web Speech API (free).
"""
import base64
import hashlib
import hmac
import logging
import os
import re
import sys
import threading
import time
from html import escape as html_escape
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urlsplit

import secrets

from dotenv import load_dotenv
from flask import (
    g,
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from flask.sessions import SecureCookieSessionInterface
from itsdangerous import BadSignature, URLSafeSerializer

from lesson_platform import (
    admin_load_all,
    admin_lessons_filtered,
    check_question,
    create_share_link,
    generate_quiz,
    delete_cached_lesson,
    extract_and_lookup,
    generate_image,
    generate_images_batch,
    generate_lesson,
    get_cached_lesson,
    get_lesson_by_slug,
    get_lesson_from_calls,
    init_db,
    ip_calls_last_hour,
    load_settings,
    pin_cached_lesson,
    record_api_call,
    render_spec,
    save_cached_lesson,
    save_feedback,
    synthesize,
    today_spend_usd,
)
from lesson_platform.db import cached_lesson_exists, get_pool_stats, get_saved_tts, get_write_stats, save_tts
from lesson_platform import spam_log
from lesson_platform.math_check import is_math_question
from lesson_platform.guardrails import refusal_reason
from lesson_platform import askers
from lesson_platform import billing
from lesson_platform import mailer
from lesson_platform import verification
from lesson_platform import ratelimit
from lesson_platform import library
from lesson_platform import library_audio
from lesson_platform import library_import
from lesson_platform.private_api import import_bearer_ok, register_private_api
from lesson_platform.cube_lesson import private_cube_animation
from lesson_platform.site_copy import BRAND_IMAGE_PATH, HOME_DESCRIPTION, HOME_H1, HOME_TITLE
from lesson_platform.owl_builders import enabled as owl_builders_enabled
from lesson_platform.owl_builders_http import register_owl_builders

load_dotenv()

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = load_settings()
app.secret_key = settings.flask_secret_key
app.permanent_session_lifetime = timedelta(days=7)
# HttpOnly and SameSite=Lax are explicit so a cross-site form cannot use the admin cookie.
# Render sets RENDER=true; the cookie is Secure there and stays usable over http in local tests.
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("RENDER", "").strip().lower() == "true",
)

# Site-wide password. Enabled only when SITE_PASSWORD is set and non-empty.
# Leave it unset and every existing route behaves as before. /healthz stays
# open so Render's health check still passes while the gate is on.
_SITE_SESSION_KEY = "site_ok"
_SITE_SESSION_MAX_AGE_S = 30 * 24 * 3600
_SITE_LOGIN_WINDOW_S = 15 * 60
_SITE_LOGIN_LIMIT = 10
# Each gunicorn worker keeps its own count, so the effective limit is up to
# workers x 10. A restart resets the counts. A client already at the limit is
# rejected before the password is checked.
_SITE_LOGIN_WRONG = "That password isn't right. Please try again."
_SITE_LOGIN_LIMITED = "Too many tries. Please wait a few minutes and try again."
_SITE_JSON_PATHS = {
    "/stripe/webhook",
    "/debug/status",
    "/admin/clear-cache",
    "/admin/delete-cached-lesson",
    "/admin/cached-lessons",
    "/admin/lessons-by-location",
}
_site_login_failures: dict[str, deque] = {}
_site_login_lock = threading.Lock()


def _load_signed_session(serializer, raw: str, max_age: int):
    try:
        return serializer.loads(raw, max_age=max_age)
    except BadSignature:
        return None


class _SiteGateSessionInterface(SecureCookieSessionInterface):
    """30-day cookie for the site password. Other sessions keep the 7-day lifetime."""

    def get_expiration_time(self, app, session):
        if _site_session_matches(session.get(_SITE_SESSION_KEY)):
            return datetime.now(timezone.utc) + timedelta(seconds=_SITE_SESSION_MAX_AGE_S)
        return super().get_expiration_time(app, session)

    def open_session(self, app, request):
        serializer = self.get_signing_serializer(app)
        if serializer is None:
            return None
        raw = request.cookies.get(self.get_cookie_name(app))
        if not raw:
            return self.session_class()
        # A site-password cookie is signed for 30 days. Load that window first,
        # then re-check every other session against the existing 7-day lifetime
        # so an admin-only cookie does not live longer when the gate is off.
        data = _load_signed_session(serializer, raw, _SITE_SESSION_MAX_AGE_S)
        if isinstance(data, dict) and _site_session_matches(data.get(_SITE_SESSION_KEY)):
            return self.session_class(data)
        shorter = _load_signed_session(
            serializer, raw, int(app.permanent_session_lifetime.total_seconds())
        )
        if not isinstance(shorter, dict):
            return self.session_class()
        return self.session_class(shorter)

    def save_session(self, app, session, response):
        if not _site_session_matches(session.get(_SITE_SESSION_KEY)):
            return super().save_session(app, session, response)
        name = self.get_cookie_name(app)
        domain = self.get_cookie_domain(app)
        path = self.get_cookie_path(app)
        secure = self.get_cookie_secure(app)
        samesite = self.get_cookie_samesite(app)
        httponly = self.get_cookie_httponly(app)
        if session.accessed:
            response.vary.add("Cookie")
        if not session:
            if session.modified:
                response.delete_cookie(
                    name, domain=domain, path=path, secure=secure,
                    samesite=samesite, httponly=httponly,
                )
                response.vary.add("Cookie")
            return
        if not self.should_set_cookie(app, session):
            return
        expires = self.get_expiration_time(app, session)
        val = self.get_signing_serializer(app).dumps(dict(session))
        response.set_cookie(
            name,
            val,
            max_age=_SITE_SESSION_MAX_AGE_S,
            expires=expires,
            httponly=httponly,
            domain=domain,
            path=path,
            secure=secure,
            samesite=samesite,
        )
        response.vary.add("Cookie")


app.session_interface = _SiteGateSessionInterface()


def public_base_url() -> str:
    """Origin for canonical and social URLs. Never the incoming request host."""
    raw = os.getenv("PUBLIC_BASE_URL", "").strip() or "https://www.asklilowl.com"
    if "://" not in raw:
        raw = "https://" + raw
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc:
        return "https://www.asklilowl.com"
    return f"{parts.scheme}://{parts.netloc}".rstrip("/")


def deploy_lastmod() -> str:
    """W3C date when a page or lesson has no updated or created timestamp.

    Active lessons use published_at. The privacy page uses its updated date.
    published_lessons has no updated_at column, and /, /explore, and /lesson
    have no content timestamp. Those fall back to this file's modification
    time, which is the deploy or build copy on disk.
    """
    modified = datetime.fromtimestamp(os.path.getmtime(__file__), timezone.utc)
    return modified.strftime("%Y-%m-%d")


def w3c_timestamp(value) -> str:
    """Format a real timestamp as a W3C datetime, or the deploy date when it is missing."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return deploy_lastmod()


@app.context_processor
def inject_public_site():
    base = public_base_url()
    return {
        "public_base_url": base,
        "home_title": HOME_TITLE,
        "home_description": HOME_DESCRIPTION,
        "home_h1": HOME_H1,
        "brand_description": HOME_DESCRIPTION,
        "brand_image_url": base + BRAND_IMAGE_PATH,
    }


def _site_password() -> str:
    return os.getenv("SITE_PASSWORD", "").strip()


def _site_gate_enabled() -> bool:
    return bool(_site_password())


# Domain separator so this HMAC is not the password and not the IP hash.
_SITE_PASSWORD_FINGERPRINT_PREFIX = b"site-password|"


def _site_password_fingerprint() -> str | None:
    """HMAC-SHA256 of SITE_PASSWORD, keyed with FLASK_SECRET_KEY.

    None when the signing key is missing, so nothing is stored. The password
    itself is never the return value, and this function does not log it.
    """
    password = _site_password()
    key = os.getenv("FLASK_SECRET_KEY", "").strip()
    if not password or not key or not _signing_key_configured():
        return None
    return hmac.new(
        key.encode("utf-8"),
        _SITE_PASSWORD_FINGERPRINT_PREFIX + password.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _site_session_matches(stored) -> bool:
    """True when the session flag is the fingerprint of the current password."""
    expected = _site_password_fingerprint()
    if not expected or not isinstance(stored, str) or len(stored) != len(expected):
        return False
    return hmac.compare_digest(stored, expected)


def _site_authed() -> bool:
    return _site_session_matches(session.get(_SITE_SESSION_KEY))


def _safe_next(raw: str | None) -> str:
    """Same-site relative path only. Anything else goes home, never off-site."""
    candidate = (raw or "").strip()
    if not candidate.startswith("/") or candidate.startswith("//"):
        return "/"
    if any(char in candidate for char in ("\\", "\r", "\n", "\t", "\x00", " ")):
        return "/"
    parts = urlsplit(candidate)
    if parts.scheme or parts.netloc or "://" in parts.path:
        return "/"
    path = parts.path or "/"
    if path.rstrip("/") in {"/login", "/logout"}:
        return "/"
    return candidate


def _current_target() -> str:
    target = request.path or "/"
    if request.query_string:
        target += "?" + request.query_string.decode("ascii", "ignore")
    return _safe_next(target)


def _request_wants_json() -> bool:
    path = request.path or ""
    if path == "/api" or path.startswith("/api/") or path in _SITE_JSON_PATHS:
        return True
    if request.is_json:
        return True
    # Prefer HTML when the client accepts both, so a normal page visit redirects.
    best = request.accept_mimetypes.best_match(["text/html", "application/json"])
    return best == "application/json"


def _login_redirect():
    return redirect("/login?next=" + quote(_current_target(), safe="/"))


def _site_login_bucket() -> str:
    """One-way code for this client. The address itself is never the key."""
    return askers.ip_hash(_client_ip()) or "missing"


def _prune_site_login(hits: deque, now: float) -> None:
    while hits and now - hits[0] > _SITE_LOGIN_WINDOW_S:
        hits.popleft()


def _site_login_limited(bucket: str) -> bool:
    """True when this hashed IP is already at the failed-login limit.

    Does not record a new try and does not clear a live limit, so a correct
    password cannot bypass the window. Expired tries are dropped so the limit
    lifts when the window passes.
    """
    now = time.time()
    with _site_login_lock:
        hits = _site_login_failures.get(bucket)
        if not hits:
            return False
        _prune_site_login(hits, now)
        if len(hits) >= _SITE_LOGIN_LIMIT:
            return True
        if not hits:
            _site_login_failures.pop(bucket, None)
        return False


def _note_site_login_failure(bucket: str) -> bool:
    """Remember one failed password. True when this IP is already over the limit.

    The submitted password and the raw address are not logged.
    """
    now = time.time()
    with _site_login_lock:
        hits = _site_login_failures.setdefault(bucket, deque())
        _prune_site_login(hits, now)
        if len(hits) >= _SITE_LOGIN_LIMIT:
            if not hits:
                _site_login_failures.pop(bucket, None)
            return True
        hits.append(now)
        if len(_site_login_failures) > 50_000:
            stale = [key for key, values in _site_login_failures.items()
                     if not values or now - values[-1] > _SITE_LOGIN_WINDOW_S]
            for key in stale:
                _site_login_failures.pop(key, None)
        return False


def _clear_site_login_failures(bucket: str) -> None:
    with _site_login_lock:
        _site_login_failures.pop(bucket, None)


def reset_site_login_limits() -> None:
    """Test helper. Drops in-memory failed-login counts."""
    with _site_login_lock:
        _site_login_failures.clear()


def _replace_session(extra: dict | None = None, *, permanent: bool = False) -> None:
    """Start a fresh session, keeping the site-password flag when it is valid."""
    stored = session.get(_SITE_SESSION_KEY)
    keep_gate = _site_session_matches(stored)
    session.clear()
    if keep_gate:
        session[_SITE_SESSION_KEY] = stored
    if extra:
        session.update(extra)
    if permanent or keep_gate:
        session.permanent = True


def _signing_key_configured() -> bool:
    """The gate may sign a session only with a non-empty FLASK_SECRET_KEY."""
    configured = os.getenv("FLASK_SECRET_KEY", "").strip()
    active = app.secret_key
    if isinstance(active, bytes):
        active = active.decode("utf-8", "ignore")
    return bool(configured) and bool(str(active or "").strip())


def _signing_key_unavailable():
    # The log line is only that the key is missing. Do not include the password or the IP.
    logger.error("FLASK_SECRET_KEY is missing")
    if _request_wants_json():
        return jsonify({"ok": False, "error": "signing key missing"}), 503
    return render_template(
        "error.html", question="",
        error="The site password is on, but FLASK_SECRET_KEY is missing.",
    ), 503


def _operator_credential_opens_gate() -> bool:
    """The route's own credential can pass the gate. Other admin routes cannot.

    Private import paths use the bearer token. /debug/status and /admin/clear-cache
    use X-Admin-Secret. Both checks are hmac.compare_digest, and a missing or
    wrong credential does not open the gate.
    """
    path = request.path or ""
    if path == "/api/admin/private-lessons" or path.startswith("/api/admin/private-lessons/"):
        return import_bearer_ok()
    if path in {"/debug/status", "/admin/clear-cache"}:
        return _admin_secret_ok()
    return False


def _owl_builders_path(path: str) -> bool:
    return (
        path == "/play/owl-builders"
        or path.startswith("/play/owl-builders/")
        or path.startswith("/api/owl-builders")
        or path.startswith("/static/owl_builders/")
    )


def _require_site_password():
    path = request.path or "/"
    # Flag off: these routes do not exist. Checked before the password redirect
    # so a locked site still answers 404 instead of advertising the path.
    if _owl_builders_path(path) and not owl_builders_enabled():
        if path.startswith("/api/"):
            return jsonify({"ok": False, "error": "not_found"}), 404
        abort(404)
    if not _site_gate_enabled():
        return None
    # /stripe/webhook stays gated. Stripe is survey-only and no webhook is live.
    if path in {"/healthz", "/robots.txt", "/favicon.ico"} or path.startswith("/static/"):
        return None
    if _operator_credential_opens_gate():
        return None
    if not _signing_key_configured():
        return _signing_key_unavailable()
    if path == "/login":
        return None
    if _site_authed():
        return None
    if _request_wants_json():
        return jsonify({"ok": False, "error": "password required"}), 401
    return _login_redirect()


app.before_request(_require_site_password)
register_private_api(app)
db_enabled = init_db()


def _spawn_purge_timer(loop) -> None:
    """One daemon timer per worker. Tests import this module and must not keep that thread."""
    if "pytest" in sys.modules:
        return
    askers._spawn_purge_daemon(loop)


def _install_purge_timer() -> None:
    askers.start_purge_timer(spawn=_spawn_purge_timer)


_install_purge_timer()


@app.route("/login", methods=["GET", "POST"])
def site_login():
    raw_next = request.form.get("next") if request.method == "POST" else request.args.get("next")
    nxt = _safe_next(raw_next)
    if not _site_gate_enabled() or _site_authed():
        return redirect(nxt)
    if not _signing_key_configured():
        return _signing_key_unavailable()
    error = None
    status = 200
    if request.method == "POST":
        # No global CSRF middleware. The session cookie is SameSite=Lax, which
        # is the same protection the admin password form uses.
        provided = request.form.get("password", "")
        bucket = _site_login_bucket()
        # askers.ip_hash is already at the limit: do not look at the password.
        if _site_login_limited(bucket):
            error = _SITE_LOGIN_LIMITED
            status = 429
        else:
            try:
                # Compare bytes so a different length or encoding is a mismatch.
                # Do not log `provided` — a traceback would keep the password.
                password_ok = hmac.compare_digest(
                    provided.encode("utf-8"), _site_password().encode("utf-8")
                )
            except UnicodeError:
                password_ok = False
            if password_ok:
                fingerprint = _site_password_fingerprint()
                if not fingerprint:
                    return _signing_key_unavailable()
                _clear_site_login_failures(bucket)
                session.clear()
                session[_SITE_SESSION_KEY] = fingerprint
                session.permanent = True
                return redirect(nxt)
            if _note_site_login_failure(bucket):
                error = _SITE_LOGIN_LIMITED
                status = 429
            else:
                error = _SITE_LOGIN_WRONG
                status = 401
    return render_template("site_login.html", error=error, next_path=nxt), status


@app.route("/logout", methods=["GET", "POST"])
def site_logout():
    """Clear the site-password flag. An admin session, if there is one, stays."""
    keep_admin = session.get("admin") is True
    csrf = session.get("library_csrf")
    session.clear()
    if keep_admin:
        session["admin"] = True
        if isinstance(csrf, str):
            session["library_csrf"] = csrf
        session.permanent = True
    if _site_gate_enabled():
        return redirect("/login")
    return redirect(url_for("home"))

# App startup time, used by /debug/status to report uptime.
_STARTED_AT = time.time()


# Short-lived in-memory cache so a freshly-generated lesson (POST /api/lesson)
# is served instantly when the user taps Open Lesson (GET /lesson?q=...).
# Keyed by normalized question; entry expires after 10 minutes.
_RECENT_LESSONS: dict[str, tuple[float, dict]] = {}
_RECENT_TTL_S = 3600  # 1 hour — long enough that refresh after reading a lesson stays a hit


def _recent_key(question: str) -> str:
    return question.strip().lower()


def _recent_get(question: str) -> dict | None:
    key = _recent_key(question)
    entry = _RECENT_LESSONS.get(key)
    if entry is None:
        return None
    ts, data = entry
    if time.time() - ts > _RECENT_TTL_S:
        _RECENT_LESSONS.pop(key, None)
        return None
    return data


def _recent_put(question: str, data: dict) -> None:
    _RECENT_LESSONS[_recent_key(question)] = (time.time(), data)
    # Cheap GC: drop expired entries when dict grows
    if len(_RECENT_LESSONS) > 64:
        cutoff = time.time() - _RECENT_TTL_S
        for k in [k for k, (ts, _) in _RECENT_LESSONS.items() if ts < cutoff]:
            _RECENT_LESSONS.pop(k, None)


# Server-side TTS cache — keyed by SHA256(text), LRU, 1hr TTL, max 64 entries.
# Warm on home-page prefetch, hit instantly when the lesson page loads.
_TTS_CACHE: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
_TTS_CACHE_MAX = 64
_TTS_CACHE_TTL_S = 3600


def _tts_cache_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _tts_cache_get(text: str) -> bytes | None:
    key = _tts_cache_key(text)
    entry = _TTS_CACHE.get(key)
    if entry is None:
        saved = get_saved_tts(key) if db_enabled else None
        if saved is not None:
            _TTS_CACHE[key] = (time.time(), saved)
            _TTS_CACHE.move_to_end(key)
        return saved
    ts, audio = entry
    if time.time() - ts > _TTS_CACHE_TTL_S:
        _TTS_CACHE.pop(key, None)
        return None
    _TTS_CACHE.move_to_end(key)
    return audio


def _tts_cache_put(text: str, audio: bytes) -> None:
    key = _tts_cache_key(text)
    if db_enabled:
        save_tts(key, audio)  # Kept for good, so replaying a lesson never pays for its voice again.
    _TTS_CACHE[key] = (time.time(), audio)
    _TTS_CACHE.move_to_end(key)
    if len(_TTS_CACHE) > _TTS_CACHE_MAX:
        _TTS_CACHE.popitem(last=False)


EXAMPLE_QUESTIONS = [
    "How do rockets fly?",
    "How do aeroplanes fly?",
    "How does rain happen?",
    "How does a volcano erupt?",
    "Why is the sky blue?",
    "How do plants eat sunlight?",
]

# Only POST /api/lesson actually triggers Claude/Flux generation. GET /lesson
# may serve from cache or the in-memory recent-lesson cache, so it must NOT
# be counted toward the hourly lesson limit.
LESSON_ENDPOINTS = ("/api/lesson",)
LESSON_RATE_LIMIT_ENDPOINTS = LESSON_ENDPOINTS
FEEDBACK_HOURLY_LIMIT = 10  # per device, counted in memory only

# Sentinel returned by _guardrail_check when the rate limit is the reason
RATE_LIMIT_ERROR = "rate_limit"

# Phrases that cause Flux to attempt rendering text, producing garbled results.
# Arrows and diagrams are fine visually — only text/word rendering is the issue.
_FLUX_BANNED_PROMPT_WORDS = {
    "text", "label", "labels", "labeled", "labelled",
    "caption", "callout", "callouts", "annotation", "annotated",
    "text overlay", "number", "numbers", "says", "reads",
}

_FLUX_STYLE_SUFFIX = (
    "visually engaging educational illustration, topic-appropriate colors, "
    "clean composition, no text, no letters, no words, no numbers, "
    "no labels, no diagrams, no arrows, no writing of any kind."
)


_NEGATION_TOKENS = {"no", "without", "free", "lacking", "minus"}


def _has_unsafe_banned_word(prompt: str) -> bool:
    """True only if a banned word appears as a positive instruction.

    The system prompt ENDS every image_prompt with phrases like
    "no text, no letters, no words" — those are negations telling Flux NOT to
    render text, and must not trigger the sanitizer. We only want to catch
    positive constructions like "diagram with labels" or "caption saying X".
    """
    import re as _re
    tokens = _re.findall(r"[a-z]+", prompt.lower())
    for i, tok in enumerate(tokens):
        if tok not in _FLUX_BANNED_PROMPT_WORDS:
            continue
        prev = tokens[i - 1] if i > 0 else ""
        if prev in _NEGATION_TOKENS:
            continue  # "no text", "without labels" — safe
        return True
    return False


_COUNT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
# Picture models can't draw numbers or sums: they turn them into nonsense symbols.
_MATH_WRITING = re.compile(
    r"\d|[=+÷×%]|\b(number lines?|calculators?|equations?|formulas?|symbols?|digits?|numerals?|decimals?|"
    r"fractions?|percent|blackboards?|chalkboards?|whiteboards?|worksheets?|textbooks?|recipe cards?|"
    r"price tags?|receipts?|signs?|scoreboards?|clocks?|displayed|displaying|screens? showing)\b",
    re.IGNORECASE,
)
_SAFE_MATH_SCENE = ("A cheerful child at a sunny kitchen table sharing a pizza cut into equal slices, "
                    "with a glass of juice and a chocolate bar broken into equal pieces, bright and colorful")


def _counts_as_words(text: str) -> str:
    """"8 equal slices" -> "eight equal slices", so the count survives without a written number."""
    return re.sub(r"(?<![\d./])\b(\d{1,2})\b(?![\d./%])(?=\s+[a-zA-Z])",
                  lambda m: _COUNT_WORDS[int(m.group(1))] if int(m.group(1)) <= 20 else m.group(1), text)


def _sanitize_flux_prompt(prompt: str, slide_title: str, subject: str, math: bool = False) -> str:
    """Return a safe prompt, replacing it if it contains diagram/arrow language.

    For math lessons, the parts asking for numbers, sums, number lines or writing are dropped and the
    scene kept; if little is left, a fixed math-free scene is used (never the slide title, which would
    make the picture tool try to draw "decimals" or "fractions").
    """
    if math:
        start = prompt.lower().find("visually engaging educational illustration")
        body = (prompt[:start] if start >= 0 else prompt).strip().rstrip(",. ")
        clauses = re.split(r"(?<=[,.;])\s+", _counts_as_words(body))
        kept = [c for c in clauses if not (_MATH_WRITING.search(c) or _has_unsafe_banned_word(c))]
        scene = " ".join(kept).strip().rstrip(",.; ")
        if len(scene.split()) < 10:
            logger.warning("Math picture prompt had little left after cleaning — using a safe scene: %s", prompt[:120])
            scene = _SAFE_MATH_SCENE
        elif kept != clauses:
            logger.info("Math picture prompt cleaned: %s", prompt[:120])
        return f"{scene}, {_FLUX_STYLE_SUFFIX}"
    if _has_unsafe_banned_word(prompt):
        logger.warning("Flux prompt contained banned words — rewriting: %s", prompt[:120])
        return (
            f"A cheerful illustrated scene showing {subject}, {slide_title.lower()}, "
            f"bright and colorful, simple composition, "
            f"{_FLUX_STYLE_SUFFIX}"
        )
    return prompt


def _compress_image(img_bytes: bytes) -> tuple[bytes, str]:
    """Resize to max 800px wide and re-encode as JPEG quality 75.

    Reduces Flux output from ~200KB to ~40-60KB before base64 storage,
    cutting per-lesson DB size from ~800KB to ~200KB.
    """
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(img_bytes))
    if img.width > 800:
        ratio = 800 / img.width
        img = img.resize((800, int(img.height * ratio)), Image.LANCZOS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=75)
    return buf.getvalue(), "image/webp"


def _render_with_flux(slide: dict, ctx: dict) -> bool:
    """Generate image via Flux Schnell. Returns True on success. Records api_call."""
    prompt = (slide.get("image_prompt") or "").strip()
    if not prompt:
        return False
    prompt = _sanitize_flux_prompt(
        prompt,
        slide.get("title", ""),
        slide.get("subject", ""),
        math=bool(slide.get("math_lesson")),
    )
    negative_prompt = (slide.get("image_negative_prompt") or "").strip() or None
    started = time.time()
    try:
        img_bytes, mime, cost = generate_image(prompt, settings, negative_prompt)
    except Exception as exc:  # noqa: BLE001
        duration_ms = int((time.time() - started) * 1000)
        logger.warning("Flux gen failed for slide %s: %s", slide.get("number"), exc)
        record_api_call(
            endpoint="/internal/flux",
            question=prompt[:500],
            model=settings.flux_model,
            duration_ms=duration_ms,
            success=False,
            error=str(exc),
            **ctx,
        )
        return False
    duration_ms = int((time.time() - started) * 1000)
    img_bytes, mime = _compress_image(img_bytes)
    b64 = base64.b64encode(img_bytes).decode("ascii")
    slide["image_data_url"] = f"data:{mime};base64,{b64}"
    slide["image_bytes"] = len(img_bytes)
    slide["image_source"] = "flux"
    record_api_call(
        endpoint="/internal/flux",
        question=prompt[:500],
        model=settings.flux_model,
        cost_usd=cost,
        duration_ms=duration_ms,
        success=True,
        **ctx,
    )
    return True


def _render_with_matplotlib(slide: dict) -> bool:
    spec = slide.get("spec")
    if not isinstance(spec, dict):
        return False
    try:
        img_bytes, mime = render_spec(spec)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Matplotlib render failed: %s", exc)
        return False
    b64 = base64.b64encode(img_bytes).decode("ascii")
    slide["image_data_url"] = f"data:{mime};base64,{b64}"
    slide["image_bytes"] = len(img_bytes)
    slide["image_source"] = "matplotlib"
    return True


def _attach_slide_images(lesson: dict, ctx: dict | None = None) -> None:
    """Attach an `image_data_url` to each slide.

    Provider chosen by settings.image_provider. Falls back to matplotlib if
    Flux is unavailable or fails for a given slide. Mutates lesson in place.
    Flux slides are rendered in parallel for speed.
    """
    if ctx is None:
        ctx = {"country": None, "user_agent": None}
    use_flux = settings.image_provider == "flux" and bool(settings.fal_api_key)
    subject = lesson.get("subject", "")
    is_math = bool((lesson.get("meta") or {}).get("math")) or is_math_question(f"{lesson.get('title', '')} {subject}")
    for s in lesson.get("slides", []):
        s.setdefault("subject", subject)
        if is_math:
            s["math_lesson"] = True
    slides = [s for s in lesson.get("slides", []) if not s.get("image_data_url")]
    rendered_flux = rendered_mpl = 0

    if use_flux and slides:
        prompts = []
        neg_prompts = []
        for s in slides:
            p = (_sanitize_flux_prompt(
                (s.get("image_prompt") or "").strip(),
                s.get("title", ""),
                s.get("subject", ""),
                math=bool(s.get("math_lesson")),
            ) if (s.get("image_prompt") or "").strip() else "")
            prompts.append(p)
            neg_prompts.append((s.get("image_negative_prompt") or "").strip() or None)

        # Use a single batch call when all slides need images
        flux_slides = [(i, s, p) for i, (s, p) in enumerate(zip(slides, prompts)) if p]
        other_slides = [s for s, p in zip(slides, prompts) if not p]

        started_batch = time.time()
        batch_ok = False
        if flux_slides:
            batch_prompts = [p for _, _, p in flux_slides]
            # Use first slide's negative prompt for the batch (usually identical)
            neg = neg_prompts[0]
            try:
                batch_results = generate_images_batch(batch_prompts, settings, neg)
                duration_ms = int((time.time() - started_batch) * 1000)
                total_cost = sum(c for _, _, c in batch_results)
                for (_, slide, _), (img_bytes, mime, cost) in zip(flux_slides, batch_results):
                    img_bytes, mime = _compress_image(img_bytes)
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    slide["image_data_url"] = f"data:{mime};base64,{b64}"
                    slide["image_bytes"] = len(img_bytes)
                    slide["image_source"] = "flux"
                    rendered_flux += 1
                record_api_call(
                    endpoint="/internal/flux",
                    question=batch_prompts[0][:500],
                    model=settings.flux_model,
                    cost_usd=total_cost,
                    duration_ms=duration_ms,
                    success=True,
                    **ctx,
                )
                batch_ok = True
            except Exception as exc:
                duration_ms = int((time.time() - started_batch) * 1000)
                logger.warning("Flux batch failed, falling back to per-slide: %s", exc)
                record_api_call(
                    endpoint="/internal/flux",
                    question=batch_prompts[0][:500],
                    model=settings.flux_model,
                    duration_ms=duration_ms,
                    success=False,
                    error=str(exc),
                    **ctx,
                )

        if not batch_ok and flux_slides:
            # Fallback: parallel per-slide calls
            def _flux_one(args):
                _, slide, _ = args
                return slide, _render_with_flux(slide, ctx)
            with ThreadPoolExecutor(max_workers=4) as ex:
                futures = {ex.submit(_flux_one, a): a for a in flux_slides}
                for fut in as_completed(futures):
                    slide, ok = fut.result()
                    if ok:
                        rendered_flux += 1
                    else:
                        if _render_with_matplotlib(slide):
                            rendered_mpl += 1
                        else:
                            slide["image_data_url"] = None

        for slide in other_slides:
            if _render_with_matplotlib(slide):
                rendered_mpl += 1
            else:
                slide["image_data_url"] = None
    else:
        for slide in slides:
            if _render_with_matplotlib(slide):
                rendered_mpl += 1
            else:
                slide["image_data_url"] = None

    logger.info(
        "Rendered slides — flux: %d, matplotlib: %d, total: %d",
        rendered_flux, rendered_mpl, len(lesson.get("slides", [])),
    )


def _client_ip() -> str | None:
    """The visitor IP. Used in memory or as a one-way hash, never stored raw."""
    from lesson_platform.geo import _client_ip as trusted_client_ip
    return trusted_client_ip(
        request.headers.get("X-Forwarded-For"),
        request.remote_addr,
        request.headers.get("CF-Connecting-IP"),
    )


def _client_context() -> dict:
    """Country, when known, and device details. The IP address is not included."""
    _, country = extract_and_lookup(
        request.headers.get("X-Forwarded-For"), request.remote_addr,
        request.headers.get("CF-Connecting-IP"),
    )
    return {
        "country": country,
        "user_agent": request.headers.get("User-Agent"),
        "ip_hash": askers.ip_hash(_client_ip()),
    }


def _log_refused(endpoint: str, question: str, reason: str) -> None:
    """Note a refused question for the admin page. Capped so a flood of bot requests can't fill the log."""
    ip = _client_ip()
    if not (ratelimit.allow("refused-log", ip, 20) and ratelimit.allow("refused-log-all", "site", 300)):
        return
    spam_log.record(endpoint=endpoint, question=question, reason=reason, ip=ip,
                    forwarded_for=request.headers.get("X-Forwarded-For"), remote_addr=request.remote_addr,
                    user_agent=request.headers.get("User-Agent"))


def _guardrail_check(endpoint: str, ctx: dict) -> str | None:
    """Return an error code/message if a guardrail blocks the request, else None.

    Rate-limit failures return the sentinel string ``RATE_LIMIT_ERROR`` so
    callers can surface HTTP 429.
    """
    spent = today_spend_usd()
    if spent >= settings.daily_budget_usd:
        logger.warning("Daily budget exceeded: $%.4f >= $%.2f", spent, settings.daily_budget_usd)
        return (
            "Daily lesson budget reached. Cached lessons still work — try one of the examples."
        )

    # Only check/log the lesson rate limiter on endpoints that actually
    # trigger generation (POST /api/lesson). GET /lesson, /api/tts, static
    # files etc. are excluded.
    if endpoint in LESSON_RATE_LIMIT_ENDPOINTS:
        digest = askers.ip_hash(_client_ip())
        recent = ip_calls_last_hour(digest, tuple(LESSON_RATE_LIMIT_ENDPOINTS))
        if recent >= settings.per_ip_hourly_limit:
            logger.warning("Hourly lesson limit reached for one network on %s", endpoint)
            return RATE_LIMIT_ERROR
        if not ratelimit.allow("lesson", _client_ip(), settings.per_ip_hourly_limit):
            logger.warning("Hourly lesson limit reached for one device on %s", endpoint)
            return RATE_LIMIT_ERROR
    return None


def _keep_redrawn_pictures(question: str, lesson: dict, had_images: bool) -> None:
    """Older saved lessons lacked pictures; save them once redrawn so they're never paid for twice."""
    slides = lesson.get("slides", [])
    if db_enabled and not had_images and slides and all(s.get("image_data_url") for s in slides):
        save_cached_lesson(question, lesson)
        logger.info("Saved redrawn pictures for an older lesson: %s", question[:80])


def _track_lesson(endpoint: str, question: str, ctx: dict) -> tuple[dict | None, str | None]:
    """Serve from cache if possible; otherwise generate, record, and cache."""
    recent = _recent_get(question)
    if recent is not None:
        logger.info("Recent in-memory cache hit: %s", question[:80])
        return recent, None

    cached = get_cached_lesson(question, settings.lesson_cache_ttl_days) if db_enabled else None
    if cached is not None:
        cached.setdefault("meta", {})["from_cache"] = True
        logger.info("Cache hit for question: %s", question)
        # Were images already baked into the cached lesson row?
        slides_before = cached.get("slides", [])
        had_images = bool(slides_before) and all(s.get("image_data_url") for s in slides_before)
        # Cache may or may not have rendered images embedded; ensure they exist.
        _attach_slide_images(cached, ctx)
        _keep_redrawn_pictures(question, cached, had_images)
        # If every slide is still missing an image the cached spec is broken — bust it.
        slides = cached.get("slides", [])
        if slides and not any(s.get("image_data_url") for s in slides):
            logger.warning("Cached lesson has no renderable images — busting cache: %s", question)
            delete_cached_lesson(question)
            cached = None
        else:
            # Refresh the in-memory recent cache so back/refresh stays instant.
            _recent_put(question, cached)
            record_api_call(
                endpoint=endpoint,
                question=question,
                model=cached.get("meta", {}).get("model", "cache"),
                duration_ms=0,
                cost_usd=0.0,
                success=True,
                **ctx,
            )
            return cached, None

    blocked = _guardrail_check(endpoint, ctx)
    if blocked is not None:
        return None, blocked

    started = time.time()
    g.lesson_generated = True  # A new lesson is being made (saved copies don't count as new).
    try:
        data = generate_lesson(question, settings)
    except Exception as exc:  # noqa: BLE001
        duration_ms = int((time.time() - started) * 1000)
        logger.exception("Lesson generation failed (%s)", endpoint)
        record_api_call(
            endpoint=endpoint,
            question=question,
            model=settings.anthropic_model,
            duration_ms=duration_ms,
            success=False,
            error=str(exc),
            **ctx,
        )
        return None, str(exc)

    meta = data.get("meta", {})
    cost = meta.get("estimated_cost_usd", 0.0)
    if cost > settings.max_cost_per_lesson_usd:
        logger.warning(
            "Lesson cost $%.4f exceeded cap $%.2f — still served but flagged",
            cost,
            settings.max_cost_per_lesson_usd,
        )

    record_api_call(
        endpoint=endpoint,
        question=question,
        model=meta.get("model", settings.anthropic_model),
        input_tokens=meta.get("input_tokens", 0),
        output_tokens=meta.get("output_tokens", 0),
        cost_usd=cost,
        duration_ms=meta.get("generation_time_ms", 0),
        success=True,
        lesson=data,
        **ctx,
    )
    render_started = time.time()
    _attach_slide_images(data, ctx)
    render_ms = int((time.time() - render_started) * 1000)
    total_ms = int((time.time() - started) * 1000)
    logger.info("Flux render %dms | total request %dms", render_ms, total_ms)
    if (data.get("meta") or {}).get("math_problems"):
        # Arithmetic still wrong after a retry: show it this once, but don't save it for the next child.
        logger.warning("Not saving lesson with arithmetic mistakes: %s", question[:80])
        return data, None
    _recent_put(question, data)
    # Always persist to DB immediately — so thumbs-up and redeploys never
    # lose the lesson. Thumbs-up just marks it pinned; it doesn't need to
    # re-save the lesson data.
    if db_enabled:
        save_cached_lesson(question, data)
    return data, None


HOME_SPOTLIGHT_SLUG = "jupiter-the-biggest-planet"
HOME_ROWS = (
    ("animals", "Amazing animals", "Animals"),
    ("technology", "How things work", "Technology"),
    ("earth", "Our wonderful Earth", "Earth & Nature"),
    ("world", "People and places", "World & Culture"),
)


def _home_rows(cards: list[dict]) -> list[dict]:
    known = {category for _, _, category in HOME_ROWS}
    rows = [{"id": row_id, "title": title, "cards": [card for card in cards if card["category"] == category]}
            for row_id, title, category in HOME_ROWS]
    rows.append({"id": "more", "title": "More to explore",
                 "cards": [card for card in cards if card["category"] not in known]})
    return [row for row in rows if row["cards"]]


def _home_spotlight(cards: list[dict]) -> dict | None:
    chosen = next((card for card in cards if card["slug"] == HOME_SPOTLIGHT_SLUG), None)
    if chosen:
        return chosen
    featured = sorted((card for card in cards if card.get("featured_rank") is not None),
                      key=lambda card: card["featured_rank"])
    return featured[0] if featured else (cards[0] if cards else None)


@app.route("/", methods=["GET"])
def home():
    prefill = (request.args.get("q") or "").strip()[:200]
    try:
        cards = library.list_published_cards()
    except RuntimeError:
        cards = []
    return render_template("index.html", examples=EXAMPLE_QUESTIONS, prefill=prefill, cards=cards,
                           free_questions=askers.FREE_QUESTIONS, billing_test_mode=billing.test_mode(),
                           email_verification=verification.required(),
                           subscribe_result=request.args.get("subscribed") or request.args.get("subscribe"),
                           rows=_home_rows(cards), spotlight=_home_spotlight(cards),
                           ask_open=bool(prefill or not cards),
                           show_owl_builders=owl_builders_enabled())


@app.get("/explore")
def explore():
    try:
        cards = library.list_published_cards()
    except RuntimeError:
        cards = []
    categories = {}
    for card in cards:
        categories.setdefault(card["category"], []).append(card)
    featured = sorted((card for card in cards if card.get("featured_rank") is not None),
                      key=lambda card: card["featured_rank"])
    spotlight = featured[0] if featured else (cards[0] if cards else None)
    return render_template("explore.html", categories=categories, cards=cards,
                           featured=featured, spotlight=spotlight)


@app.get("/explore/<slug>")
def explore_lesson(slug: str):
    publication = library.get_published_lesson(slug)
    if publication is None:
        abort(404)
    return render_template("share.html", lesson=library.with_publication_scripts(publication["lesson"]),
                           question=publication["summary"], slug=slug,
                           published=True, publication=publication,
                           cube_animation_data=private_cube_animation(slug, publication["lesson"]),
                           canonical_url=public_base_url() + "/explore/" + slug)


@app.get("/explore/<slug>/thumbnail.webp")
def explore_thumbnail(slug: str):
    result = library.get_published_thumbnail(slug)
    if result is None:
        abort(404)
    body, mime = result
    response = Response(body, mimetype=mime)
    # Social crawlers need a cacheable image. Audio stays no-store.
    response.cache_control.public = True
    response.cache_control.max_age = 86400
    response.set_etag(hashlib.sha256(body).hexdigest())
    return response.make_conditional(request)


@app.get("/explore/<slug>/audio/<int:slide_index>.mp3")
def explore_audio(slug: str, slide_index: int):
    result = library.get_published_audio(slug, slide_index)
    if result is None:
        abort(404)
    return Response(result, mimetype="audio/mpeg",
                    headers={"Cache-Control": "no-store"})


_SITEMAP_SKIP = frozenset({
    "/login", "/logout", "/healthz", "/favicon.ico", "/robots.txt", "/sitemap.xml",
    # No question redirects home. ?q= is a private custom lesson, not a public page.
    "/lesson",
})
# /play is the game. The whole prefix stays out of the public sitemap.
_SITEMAP_SKIP_PREFIXES = ("/admin", "/api", "/debug", "/stripe", "/play")
_SITEMAP_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def public_sitemap_paths() -> list[str]:
    """Public content pages: GET routes that are not admin, API, login, or logout.

    Health checks, robots, the favicon, and this sitemap are not documents.
    /lesson is skipped: with no question it redirects home, and with ?q= it is
    a private custom lesson. /play is a gated game, not a public page.
    Parameterized routes are omitted here; active
    library lessons are added from the catalog.
    """
    found = []
    for rule in app.url_map.iter_rules():
        if "GET" not in (rule.methods or ()):
            continue
        if rule.arguments:
            continue
        path = rule.rule or "/"
        if path in _SITEMAP_SKIP or path.startswith(_SITEMAP_SKIP_PREFIXES):
            continue
        found.append(path)
    return sorted(set(found), key=lambda path: (path != "/", path))


def _sitemap_lastmod(path: str) -> str:
    if path == "/privacy":
        return datetime.strptime(PRIVACY_UPDATED, "%B %d, %Y").date().isoformat()
    return deploy_lastmod()


@app.get("/sitemap.xml")
def sitemap():
    from xml.sax.saxutils import escape
    try:
        cards = library.list_published_cards()
    except RuntimeError:
        cards = []
    base = public_base_url()
    entries = [(base + (path if path != "/" else "/"), _sitemap_lastmod(path))
               for path in public_sitemap_paths()]
    for card in cards:
        slug = card.get("slug") or ""
        if not _SITEMAP_SLUG.fullmatch(slug):
            continue
        entries.append((base + "/explore/" + slug, w3c_timestamp(card.get("published_at"))))
    body = ['<?xml version="1.0" encoding="UTF-8"?>',
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, lastmod in entries:
        body.append("<url><loc>" + escape(loc) + "</loc><lastmod>" + escape(lastmod) + "</lastmod></url>")
    body.append("</urlset>")
    return Response("".join(body), mimetype="application/xml")


@app.get("/privacy")
def privacy():
    return render_template("privacy.html", contact_email=PRIVACY_CONTACT_EMAIL, updated=PRIVACY_UPDATED,
                           free_questions=askers.FREE_QUESTIONS,
                           free_window_hours=askers.free_window_hours())


_WAY_HOME_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "way-home.json")


def _way_home_json() -> str:
    """Kid-facing Way Home copy. Escaped so it can sit inside a script tag."""
    with open(_WAY_HOME_PATH, encoding="utf-8") as handle:
        return handle.read().replace("<", "\\u003c")


@app.get("/play")
def play_index():
    """Game list. The site-password gate is not exempted, and /play stays out of the sitemap."""
    games = []
    if owl_builders_enabled():
        games.append({
            "name": "Owl Builders",
            "description": "Build a home",
            "href": url_for("play_owl_builders"),
        })
    return render_template("play_index.html", games=games)


@app.get("/play/way-home")
def play_way_home():
    """Hoot's Way Home, Level 1. The site-password gate is not exempted."""
    return render_template("play_way_home.html", game_json=_way_home_json())


register_owl_builders(app)


@app.get("/robots.txt")
def robots():
    if _site_gate_enabled():
        return Response("User-agent: *\nDisallow: /\n", mimetype="text/plain")
    return Response("User-agent: *\nAllow: /\nDisallow: /admin\nDisallow: /debug\n"
                    "Disallow: /play\n"
                    "Sitemap: " + public_base_url() + "/sitemap.xml\n",
                    mimetype="text/plain")


PRIVACY_CONTACT_EMAIL = "Asklilowl@gmail.com"
PRIVACY_UPDATED = "December 16, 2026"
app.jinja_env.globals["privacy_contact_email"] = PRIVACY_CONTACT_EMAIL
app.jinja_env.globals["billing_portal_url"] = billing.portal_url

EMAIL_REQUIRED_MESSAGE = "Please enter a grown-up's email to ask your own question."
DEVICE_EMAIL_MESSAGE = ("This device is already set up for another grown-up's email ({email}). "
                        "Please use that email to keep asking questions here.")
DEVICE_COOKIE = "lilowl_device"
DEVICE_COOKIE_MAX_AGE_S = 400 * 24 * 3600
CONSENT_REQUIRED_MESSAGE = "A parent or guardian needs to agree to the privacy policy first."
VERIFY_REQUIRED_MESSAGE = "Please confirm the grown-up's email with the code we send to it."
TRIAL_AVAILABLE_MESSAGE = (
    "You've used your {free} free questions. Start a free month: up to {daily} new questions every 24 hours "
    "for 30 days, no card needed."
)
DAILY_LIMIT_MESSAGE = (
    "That's {daily} new questions in the last 24 hours! You can ask a new one again in about {hours}. "
    "Questions other families already asked still work."
)
TRIAL_ENDED_MESSAGE = "Your free month has ended. Subscriptions are coming soon."
WAITLIST_MESSAGE = (
    "You've used your free new questions for now. The lesson library is still free to watch, "
    "and subscriptions with more new lessons are coming soon."
)
SUBSCRIPTION_MESSAGE = (
    "You've used your free new questions for now. The lesson library is still free to watch. "
    "Subscriptions aren't open yet, but a grown-up can join the waitlist without paying."
)
ASKER_UNAVAILABLE_MESSAGE = "We couldn't check your free lessons just now. Please try again."


def _consent_given(value) -> bool:
    return value is True or str(value).strip().lower() in ("yes", "true", "on", "1")


def _email_refusal(email: str | None, consent, token) -> tuple[str, str, int] | None:
    """Email present, parent agreed, and (when email is set up) the email was confirmed with a code."""
    if email is None:
        return ("email_required", EMAIL_REQUIRED_MESSAGE, 400)
    if not _consent_given(consent):
        return ("consent_required", CONSENT_REQUIRED_MESSAGE, 400)
    if verification.required() and not verification.token_valid(email, token):
        return ("verify_required", VERIFY_REQUIRED_MESSAGE, 401)
    return None


def _device_lock_on() -> bool:
    """One email per device is no longer enforced. Free lessons are counted per network."""
    return False


def _device_signer() -> URLSafeSerializer:
    return URLSafeSerializer(app.secret_key, salt="device-email")


def _device_email() -> str | None:
    raw = request.cookies.get(DEVICE_COOKIE)
    if not raw:
        return None
    try:
        value = _device_signer().loads(raw)
    except BadSignature:
        return None
    return value if isinstance(value, str) else None


def _mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:2]}***@{domain}"


def _device_refusal(email: str | None) -> tuple[str, str, int] | None:
    """Any email may ask. The free-lesson cap is per network, not per device cookie."""
    return None


def _link_device(email: str) -> None:
    """The device cookie is no longer set. The free-lesson cap uses a hash of the client IP."""
    return None


@app.after_request
def _security_headers(response):
    """Headers that do not change how pages render. frame-ancestors matches PR #1's CSP choice."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self'")
    https = request.is_secure or request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower() == "https"
    if https or os.getenv("RENDER", "").strip().lower() == "true":
        response.headers.setdefault("Strict-Transport-Security", "max-age=15552000")
    if _site_gate_enabled():
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if (
        owl_builders_enabled()
        and response.status_code == 200
        and (request.path or "").startswith("/static/owl_builders/audio/")
    ):
        response.headers["Cache-Control"] = "public, max-age=2592000"
    return response


@app.after_request
def _set_device_cookie(response):
    email = getattr(g, "link_device_email", None)
    if email:
        response.set_cookie(DEVICE_COOKIE, _device_signer().dumps(email), max_age=DEVICE_COOKIE_MAX_AGE_S,
                            httponly=True, secure=request.is_secure or request.headers.get("X-Forwarded-Proto") == "https",
                            samesite="Lax")
    return response


def _lesson_ip_hash() -> str | None:
    """One-way code for this request's client IP. The address itself is not kept."""
    return askers.ip_hash(_client_ip())


def _asker_gate(raw_email: str | None, question: str, consent=None, token=None) -> tuple[str | None, dict | None, tuple[str, str, int] | None]:
    """Return (email, allowance, refusal). Refusal is (code, message, HTTP status)."""
    email = askers.normalize_email(raw_email)
    refusal = _email_refusal(email, consent, token)
    if refusal is not None:
        return email, None, refusal
    try:
        allowance = askers.allowance(email, question, is_saved=lambda: _question_is_saved(question),
                                     ip_hash=_lesson_ip_hash())
    except askers.AskerUnavailable:
        return email, None, ("asker_unavailable", ASKER_UNAVAILABLE_MESSAGE, 503)
    reason = allowance["reason"]
    if reason == "waitlist":
        return email, allowance, ("waitlist", WAITLIST_MESSAGE.format(free=allowance["free_limit"]), 402)
    if reason == "trial_available":
        message = TRIAL_AVAILABLE_MESSAGE.format(free=askers.FREE_QUESTIONS, daily=askers.TRIAL_DAILY_NEW)
        return email, allowance, ("trial_available", message, 402)
    if reason == "daily_limit":
        hours = allowance.get("next_slot_hours") or 24
        when = "1 hour" if hours == 1 else f"{hours} hours"
        return email, allowance, ("daily_limit", DAILY_LIMIT_MESSAGE.format(daily=askers.TRIAL_DAILY_NEW, hours=when), 429)
    if reason == "subscription_required":
        message = SUBSCRIPTION_MESSAGE.format(free=askers.FREE_QUESTIONS) if billing.enabled() else TRIAL_ENDED_MESSAGE
        return email, allowance, ("subscription_required", message, 402)
    return email, allowance, None


def _question_is_saved(question: str) -> bool:
    """A saved lesson already exists, so answering costs nothing new."""
    return _recent_get(question) is not None or (db_enabled and cached_lesson_exists(question))


def _lookup_only(question: str, ctx: dict) -> dict | None:
    """Return a cached lesson without ever calling Claude/Flux.

    Checks the in-memory recent cache and the persisted DB cache. Returns
    None if neither has the lesson — caller should redirect rather than
    regenerate.
    """
    recent = _recent_get(question)
    if recent is not None:
        return recent
    cached = get_cached_lesson(question, settings.lesson_cache_ttl_days) if db_enabled else None
    if cached is None:
        return None
    cached.setdefault("meta", {})["from_cache"] = True
    slides_before = cached.get("slides", [])
    had_images = bool(slides_before) and all(s.get("image_data_url") for s in slides_before)
    _attach_slide_images(cached, ctx)
    _keep_redrawn_pictures(question, cached, had_images)
    slides = cached.get("slides", [])
    if slides and not any(s.get("image_data_url") for s in slides):
        logger.warning("Cached lesson has no renderable images — busting cache: %s", question)
        delete_cached_lesson(question)
        return None
    # Refresh the in-memory cache so a follow-up Back/refresh stays instant
    _recent_put(question, cached)
    return cached


@app.route("/lesson", methods=["GET", "POST"])
def lesson():
    if request.method == "GET":
        question = request.args.get("q", "").strip()
    else:
        question = request.form.get("question", "").strip()
    if not question:
        return redirect(url_for("home"))
    if len(question) > 200:
        _log_refused("/lesson", question, "too long")
        return render_template("error.html", question=question[:200],
                               error="Your question is a bit too long — try a shorter version!"), 400

    blocked = check_question(question)
    if blocked:
        _log_refused("/lesson", question, refusal_reason(blocked))
        return render_template("error.html", question=question, error=blocked), 400

    ctx = _client_context()

    # GET = navigation (Back, refresh, share link). NEVER regenerate here.
    # If the lesson isn't cached, send the user back to the home screen with
    # the question pre-filled so they have to explicitly click Ask.
    if request.method == "GET":
        cached = _lookup_only(question, ctx)
        if cached is None:
            logger.info("GET /lesson cache miss — redirecting to home: %s", question[:80])
            return redirect(url_for("home", q=question))
        resp = app.make_response(render_template("lesson.html", question=question, lesson=cached))
        # Browser-cache the rendered page for 10 minutes so a Refresh hits the
        # browser cache and never reaches our server.
        resp.headers["Cache-Control"] = "private, max-age=600"
        return resp

    # POST = explicit form submission (no-JS fallback). Generate if needed.
    if verification.required():
        return render_template("error.html", question=question,
                               error="Please turn on JavaScript so we can confirm the grown-up's email."), 400
    email, allowance, refusal = _asker_gate(request.form.get("email"), question, request.form.get("parent_consent"))
    if refusal is not None:
        return render_template("error.html", question=question, error=refusal[1]), refusal[2]
    data, err = _track_lesson("/lesson", question, ctx)
    if err is not None:
        if err == RATE_LIMIT_ERROR:
            friendly = "Too many questions. Please try again later."
            return render_template("error.html", question=question, error=friendly), 429
        return render_template("error.html", question=question, error=err), 500
    askers.record_question(email, question, generated=bool(getattr(g, "lesson_generated", False)),
                           ip_hash=None if allowance and allowance.get("subscribed") else _lesson_ip_hash())
    resp = app.make_response(render_template("lesson.html", question=question, lesson=data))
    resp.headers["Cache-Control"] = "private, max-age=600"
    return resp


@app.route("/api/lesson", methods=["POST"])
def api_lesson():
    """JSON endpoint for async / client-side fetches."""
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"ok": False, "error": "question is required"}), 400
    if len(question) > 200:
        _log_refused("/api/lesson", question, "too long")
        return jsonify({"ok": False, "error": "Question too long — keep it under 200 characters."}), 400

    blocked = check_question(question)
    if blocked:
        _log_refused("/api/lesson", question, refusal_reason(blocked))
        return jsonify({"ok": False, "error": blocked}), 400

    email, allowance, refusal = _asker_gate(payload.get("email"), question, payload.get("parent_consent"),
                                            payload.get("email_token"))
    if refusal is not None:
        code, message, status = refusal
        body = {"ok": False, "error": message, "code": code}
        if allowance is not None:
            body.update(free_left=allowance["free_left"], free_limit=allowance["free_limit"],
                        waitlist_choice=allowance.get("waitlist_choice"),
                        more_requested=allowance.get("more_requested", False),
                        subscribe_available=billing.enabled() and code == "subscription_required")
        return jsonify(body), status

    ctx = _client_context()
    data, err = _track_lesson("/api/lesson", question, ctx)
    if err is not None:
        if err == RATE_LIMIT_ERROR:
            return jsonify({
                "ok": False,
                "error": "rate_limit",
                "message": "Too many questions. Please try again later.",
            }), 429
        return jsonify({"ok": False, "error": err}), 500
    generated = bool(getattr(g, "lesson_generated", False))
    askers.record_question(email, question, generated=generated,
                           ip_hash=None if allowance.get("subscribed") else _lesson_ip_hash())
    reply = {"ok": True, "lesson": data, "subscribed": allowance["subscribed"], "free_left": None, "new_left_today": None,
             "free_limit": allowance["free_limit"], "waitlist_choice": allowance.get("waitlist_choice")}
    if allowance["subscribed"]:
        pass
    elif allowance["trial"] == "active":
        reply["new_left_today"] = max(allowance["new_left_today"] - (1 if generated and not allowance["repeat"] else 0), 0)
    else:
        reply["free_left"] = max(allowance["free_limit"] - allowance["used"] - (0 if allowance["repeat"] else 1), 0)
    return jsonify(reply)


@app.post("/api/more-lessons")
def api_more_lessons():
    """A parent who used their free lessons asks to try a few more; the admin reviews it."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    refusal = _email_refusal(email, payload.get("parent_consent"), payload.get("email_token"))
    if refusal is not None:
        return jsonify({"ok": False, "code": refusal[0], "error": refusal[1]}), refusal[2]
    if not ratelimit.allow("more-lessons", _client_ip(), 10):
        return jsonify({"ok": False, "error": "Too many tries. Please wait a while and try again."}), 429
    try:
        saved = askers.request_more(email)
    except Exception:
        logger.exception("Could not save a request for more lessons")
        return jsonify({"ok": False, "error": ASKER_UNAVAILABLE_MESSAGE}), 503
    if not saved:
        return jsonify({"ok": False, "error": "Please make a lesson first."}), 404
    return jsonify({"ok": True})


@app.post("/api/waitlist")
def api_waitlist():
    """Save the grown-up's answer to "when subscriptions open, which sounds like you?"."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    refusal = _email_refusal(email, payload.get("parent_consent"), payload.get("email_token"))
    if refusal is not None:
        return jsonify({"ok": False, "code": refusal[0], "error": refusal[1]}), refusal[2]
    choice = str(payload.get("choice") or "")
    if choice not in askers.WAITLIST_CHOICES:
        return jsonify({"ok": False, "error": "Please pick one of the answers."}), 400
    try:
        askers.set_waitlist(email, choice)
    except Exception:
        logger.exception("Could not save a waitlist answer")
        return jsonify({"ok": False, "error": ASKER_UNAVAILABLE_MESSAGE}), 503
    return jsonify({"ok": True, "choice": choice})


def api_trial_start():
    """Start a family's one free month (no card needed)."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    refusal = _email_refusal(email, payload.get("parent_consent"), payload.get("email_token"))
    if refusal is not None:
        return jsonify({"ok": False, "code": refusal[0], "error": refusal[1]}), refusal[2]
    try:
        started, ends = askers.start_trial(email)
    except Exception:
        logger.exception("Could not start a free month")
        return jsonify({"ok": False, "error": ASKER_UNAVAILABLE_MESSAGE}), 503
    if not started:
        return jsonify({"ok": False, "code": "trial_used", "trial_ends": ends,
                        "error": "This email has already had its free month."}), 409
    return jsonify({"ok": True, "trial_ends": ends, "daily": askers.TRIAL_DAILY_NEW})


@app.post("/api/subscribe")
def api_subscribe():
    """Send a parent to Stripe Checkout for the $4.99 monthly subscription."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    refusal = _email_refusal(email, payload.get("parent_consent"), payload.get("email_token"))
    if refusal is not None:
        return jsonify({"ok": False, "code": refusal[0], "error": refusal[1]}), refusal[2]
    if not ratelimit.allow("subscribe", _client_ip(), 10):
        return jsonify({"ok": False, "error": "Too many tries. Please wait a little and try again."}), 429
    try:
        url = billing.create_checkout_url(email)
    except billing.BillingUnavailable as exc:
        return jsonify({"ok": False, "code": "billing_unavailable", "error": str(exc)}), 503
    return jsonify({"ok": True, "url": url})


@app.post("/api/email/start")
def api_email_start():
    """Email a 6-digit code so a grown-up can confirm they own the address."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    if email is None:
        return jsonify({"ok": False, "code": "email_required", "error": EMAIL_REQUIRED_MESSAGE}), 400
    if not _consent_given(payload.get("parent_consent")):
        return jsonify({"ok": False, "code": "consent_required", "error": CONSENT_REQUIRED_MESSAGE}), 400
    if not verification.required():
        return jsonify({"ok": True, "required": False})
    if not ratelimit.allow("email-code", _client_ip(), 10):
        return jsonify({"ok": False, "error": "Too many codes asked for. Please wait a while and try again."}), 429
    try:
        verification.start(email)
    except verification.TooManyCodes:
        return jsonify({"ok": False, "error": "Too many codes asked for. Please wait a while and try again."}), 429
    except mailer.MailUnavailable as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    return jsonify({"ok": True, "required": True})


@app.post("/api/email/verify")
def api_email_verify():
    """Swap a correct code for a token this device keeps."""
    payload = request.get_json(silent=True) or {}
    email = askers.normalize_email(payload.get("email"))
    if email is None:
        return jsonify({"ok": False, "code": "email_required", "error": EMAIL_REQUIRED_MESSAGE}), 400
    if not ratelimit.allow("email-verify", _client_ip(), 30):
        return jsonify({"ok": False, "error": "Too many tries. Please wait a while and try again."}), 429
    token = verification.check(email, payload.get("code"))
    if not token:
        return jsonify({"ok": False, "error": "That code didn't work. Check it, or send a new one."}), 400
    return jsonify({"ok": True, "token": token})


@app.post("/stripe/webhook")
def stripe_webhook():
    """Stripe tells us when a subscription starts, changes or ends. Signed, so it can't be faked."""
    try:
        change = billing.subscription_change(request.get_data(), request.headers.get("Stripe-Signature", ""))
    except billing.BillingUnavailable:
        return jsonify({"ok": False}), 503
    except ValueError:
        return jsonify({"ok": False, "error": "invalid signature"}), 400
    if change is not None:
        try:
            askers.set_subscription(change["email"], change["status"], change["customer_id"], change["subscription_id"])
        except Exception:
            logger.exception("Could not save a Stripe subscription change")
            return jsonify({"ok": False}), 500  # Stripe retries failed deliveries.
        logger.info("Stripe subscription is now %s", change["status"])
    return jsonify({"ok": True})


@app.route("/api/quiz", methods=["POST"])
def api_quiz():
    """Generate a 3-question quiz from a lesson. Expects {lesson: {...}}."""
    payload = request.get_json(silent=True) or {}
    lesson = payload.get("lesson")
    if not isinstance(lesson, dict) or not lesson.get("slides"):
        return jsonify({"ok": False, "error": "lesson is required"}), 400
    if today_spend_usd() >= settings.daily_budget_usd:
        return jsonify({"ok": False, "error": "Daily budget reached"}), 503
    if not ratelimit.allow("quiz", _client_ip(), settings.per_ip_hourly_limit):
        return jsonify({"ok": False, "error": "Too many quizzes. Please try again later."}), 429
    try:
        quiz = generate_quiz(lesson, settings)
        return jsonify({"ok": True, "quiz": quiz})
    except Exception:
        logger.exception("Quiz generation failed")
        return jsonify({"ok": False, "error": "Could not make a quiz just now."}), 500


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    if not db_enabled:
        return jsonify({"ok": False, "error": "feedback storage not configured"}), 503
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    rating = (payload.get("rating") or "").strip() or None
    comment = (payload.get("comment") or "").strip()[:2000] or None
    client_id = str(payload.get("client_id") or "").strip()
    client_id = client_id if 8 <= len(client_id) <= 64 and all(c.isalnum() or c == "-" for c in client_id) else None
    if not question or rating not in ("up", "down", None) or (rating is None and not comment):
        return jsonify({"ok": False, "error": "Choose a thumb or write a comment."}), 400

    ctx = _client_context()
    if not ratelimit.allow("feedback", _client_ip(), FEEDBACK_HOURLY_LIMIT):
        return jsonify({"ok": False, "error": "Too many feedback submissions. Try again later."}), 429

    save_feedback(
        question, rating, comment, client_id=client_id,
        country=ctx.get("country"), user_agent=ctx.get("user_agent"),
    )

    if rating == "up" and db_enabled:
        # Lesson is already saved to cached_lessons on generation — just pin it.
        # If for some reason it's missing (very first deploy, manual DB wipe),
        # fall back to saving from in-memory cache.
        lesson_data = _recent_get(question)
        if lesson_data:
            save_cached_lesson(question, lesson_data)
        pin_cached_lesson(question)
        logger.info("Pinned thumbs-up lesson: %s", question[:80])

    record_api_call(
        endpoint="/api/feedback",
        question=question[:500],
        model="none",
        duration_ms=0,
        success=True,
        **ctx,
    )
    return jsonify({"ok": True})


@app.route("/api/share", methods=["POST"])
def api_share():
    """Generate a permanent share link for a lesson. Pins the lesson in DB."""
    if not db_enabled:
        return jsonify({"ok": False, "error": "DB not configured"}), 503
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"ok": False, "error": "question is required"}), 400

    # Ensure the lesson is saved to DB first (may be only in-memory)
    lesson_data = _recent_get(question)
    if lesson_data is None:
        ctx = _client_context()
        lesson_data = _lookup_only(question, ctx)
    if lesson_data is None:
        return jsonify({"ok": False, "error": "Lesson not found — ask the question first"}), 404

    _recent_put(question, lesson_data)

    slug = secrets.token_urlsafe(8)  # ~11 chars, URL-safe
    # Pass lesson_data so create_share_link can UPSERT atomically
    ok = create_share_link(question, slug, lesson_data)
    if not ok:
        return jsonify({"ok": False, "error": "Could not create share link — try again"}), 500

    share_url = url_for("share_lesson", slug=slug, _external=True)
    return jsonify({"ok": True, "url": share_url, "slug": slug})


@app.route("/s/<slug>")
def share_lesson(slug: str):
    """Render a shared lesson in auto-play read mode."""
    if not db_enabled:
        return redirect(url_for("home"))
    lesson_data = get_lesson_by_slug(slug)
    if lesson_data is None:
        return render_template("error.html", question="", error="This share link has expired or doesn't exist."), 404
    question = lesson_data.pop("_share_question", "")
    # Check in-memory cache first — images already attached, no Flux call needed
    cached = _recent_get(question)
    if cached is not None:
        lesson_data = cached
    else:
        ctx = _client_context()
        _attach_slide_images(lesson_data, ctx)
        _recent_put(question, lesson_data)
    return render_template("share.html", question=question, lesson=lesson_data, slug=slug)


@app.route("/api/tts", methods=["POST"])
def api_tts():
    if not settings.openai_api_key:
        return jsonify({"ok": False, "error": "TTS not configured"}), 503
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text is required"}), 400
    if len(text) > 4096:
        text = text[:4096]

    # Cache hit — return instantly, no OpenAI call, no budget check, no DB write.
    cached_audio = _tts_cache_get(text)
    if cached_audio is not None:
        logger.info("TTS cache hit (%d chars)", len(text))
        return Response(cached_audio, mimetype="audio/mpeg")

    ctx = _client_context()
    spent = today_spend_usd()
    if spent >= settings.daily_budget_usd:
        return jsonify({"ok": False, "error": "Daily budget reached"}), 503
    if not ratelimit.allow("tts", _client_ip(), 60):
        return jsonify({"ok": False, "error": "Too many requests. Please try again later."}), 429

    started = time.time()
    try:
        audio_bytes, cost = synthesize(text, settings)
    except Exception as exc:  # noqa: BLE001
        duration_ms = int((time.time() - started) * 1000)
        logger.exception("TTS synthesis failed")
        record_api_call(
            endpoint="/api/tts",
            question=text[:500],
            model=settings.openai_tts_model,
            duration_ms=duration_ms,
            success=False,
            error=str(exc),
            **ctx,
        )
        return jsonify({"ok": False, "error": "Could not make the audio just now."}), 500

    duration_ms = int((time.time() - started) * 1000)
    _tts_cache_put(text, audio_bytes)
    record_api_call(
        endpoint="/api/tts",
        question=text[:500],
        model=settings.openai_tts_model,
        input_chars=len(text),
        cost_usd=cost,
        duration_ms=duration_ms,
        success=True,
        **ctx,
    )
    return Response(audio_bytes, mimetype="audio/mpeg")


def _lesson_share_text(lesson: dict) -> tuple[str, str]:
    """Title and description for a share preview. The asker's question is not used."""
    title = lesson.get("title") if isinstance(lesson, dict) else None
    title = title.strip() if isinstance(title, str) else ""
    if not title:
        title = "Ask Lil Owl"
    description = ""
    if isinstance(lesson, dict):
        summary = lesson.get("summary")
        if isinstance(summary, str):
            description = summary.strip()
        if not description:
            slides = lesson.get("slides") or []
            first = slides[0] if slides and isinstance(slides[0], dict) else {}
            explanation = first.get("explanation") if isinstance(first, dict) else None
            if isinstance(explanation, str):
                description = explanation.strip()
    if not description:
        description = "An illustrated lesson from Ask Lil Owl."
    return title[:200], description[:500]


def _social_meta(*, title: str, description: str, url: str, image: str, og_type: str) -> str:
    def attr(value: str) -> str:
        return html_escape(value, quote=True)

    return "\n".join((
        f"<title>{attr(title)}</title>",
        f'<meta name="description" content="{attr(description)}">',
        f'<meta property="og:title" content="{attr(title)}">',
        f'<meta property="og:description" content="{attr(description)}">',
        f'<meta property="og:type" content="{attr(og_type)}">',
        f'<meta property="og:url" content="{attr(url)}">',
        f'<meta property="og:image" content="{attr(image)}">',
        '<meta name="twitter:card" content="summary_large_image">',
        f'<meta name="twitter:title" content="{attr(title)}">',
        f'<meta name="twitter:description" content="{attr(description)}">',
    ))


# ── Video export ──────────────────────────────────────────────────────────────
# In-memory job store: job_id -> {status, path, error, created_at}
# Jobs expire after 1 hour; temp files are deleted after serving.
_VIDEO_JOBS: dict[str, dict] = {}
_VIDEO_JOB_TTL_S = 3600


def _video_job_gc() -> None:
    cutoff = time.time() - _VIDEO_JOB_TTL_S
    stale = [k for k, v in _VIDEO_JOBS.items() if v.get("created_at", 0) < cutoff]
    for k in stale:
        job = _VIDEO_JOBS.pop(k, {})
        p = job.get("path")
        if p and os.path.exists(p):
            try:
                os.unlink(p)
            except Exception:
                pass


def _run_video_export(job_id: str, lesson: dict, audio_clips: list[bytes], preset: str) -> None:
    """Background thread: render video from pre-supplied audio, update job status."""
    from lesson_platform.video_export import export_lesson_video
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        return
    try:
        out_path = export_lesson_video(lesson, audio_clips, preset=preset)
        job["path"] = out_path
        job["status"] = "done"
        job["filename"] = f"lil-owl-{secrets.token_hex(4)}.mp4"
        logger.info("Video export done: %s -> %s", job_id, out_path)
    except Exception as exc:
        logger.exception("Video export failed for job %s", job_id)
        job["status"] = "error"
        job["error"] = str(exc)


@app.route("/api/export-video", methods=["POST"])
def api_export_video():
    """Start async video export. Returns {ok, job_id}.

    Expects JSON: { question, preset, slides: [{audio_b64, image_b64}] }
    Browser supplies audio blobs + images it already has — no extra API calls.
    Missing audio falls back to server TTS cache then OpenAI as last resort.
    """
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    preset = payload.get("preset", "vertical")
    if preset not in ("vertical", "landscape"):
        preset = "vertical"

    client_slides = payload.get("slides") or []

    lesson_data = _recent_get(question) if question else None
    if lesson_data is None and question:
        ctx = _client_context()
        lesson_data = _lookup_only(question, ctx)
    if lesson_data is None:
        return jsonify({"ok": False, "error": "Lesson not found — ask the question first"}), 404

    from lesson_platform.video_export import _ffmpeg_available
    if not _ffmpeg_available():
        return jsonify({
            "ok": False,
            "error": "Video export is not available on this server (ffmpeg not installed)",
        }), 503

    # Build audio_clips from browser-supplied blobs, falling back to server cache
    slides = lesson_data.get("slides", [])
    audio_clips = []
    for i, slide in enumerate(slides):
        # 1. Browser sent audio for this slide
        client = client_slides[i] if i < len(client_slides) else {}
        audio_b64 = client.get("audio_b64") if client else None
        if audio_b64:
            try:
                audio_clips.append(base64.b64decode(audio_b64))
                continue
            except Exception:
                pass
        # 2. Server TTS cache (slide was played on this server process)
        text = " ".join(filter(None, [
            slide.get("title", ""), slide.get("subtitle", ""),
            slide.get("explanation", ""), slide.get("fun_fact", ""),
        ]))
        cached = _tts_cache_get(text)
        if cached:
            audio_clips.append(cached)
            continue
        # Browser should have sent audio for all slides — if missing, fail fast
        # rather than making an unexpected API call.
        logger.warning("Video export: no audio for slide %d — browser did not send it", i)
        job_id_ref = None  # will be set after job creation; just append empty
        audio_clips.append(b"")

    # Inject browser-supplied images into lesson slides
    lesson_for_export = dict(lesson_data)
    if any(c.get("image_b64") for c in client_slides if c):
        export_slides = []
        for i, slide in enumerate(slides):
            s = dict(slide)
            client = client_slides[i] if i < len(client_slides) else {}
            img_b64 = client.get("image_b64") if client else None
            if img_b64 and not s.get("image_data_url"):
                s["image_data_url"] = "data:image/jpeg;base64," + img_b64
            export_slides.append(s)
        lesson_for_export = {**lesson_data, "slides": export_slides}

    _video_job_gc()
    job_id = secrets.token_urlsafe(12)
    share_title, share_description = _lesson_share_text(lesson_for_export)
    _VIDEO_JOBS[job_id] = {
        "status": "pending",
        "created_at": time.time(),
        "share_title": share_title,
        "share_description": share_description,
    }

    import threading
    threading.Thread(
        target=_run_video_export,
        args=(job_id, lesson_for_export, audio_clips, preset),
        daemon=True,
    ).start()

    return jsonify({"ok": True, "job_id": job_id})


@app.route("/api/export-video/<job_id>", methods=["GET"])
def api_export_video_status(job_id: str):
    """Poll video export status. Returns {status: pending|done|error}, or serves MP4 when done."""
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "Job not found or expired"}), 404

    status = job.get("status", "pending")

    # ?probe=1 — return JSON status without consuming/serving the file
    if request.args.get("probe") == "1":
        resp = {"ok": True, "status": status, "error": job.get("error")}
        if status == "done":
            resp["stream_url"] = f"/api/export-video/{job_id}/stream"
        return jsonify(resp)

    if status == "done":
        path = job.get("path")
        if not path or not os.path.exists(path):
            return jsonify({"ok": False, "error": "Video file missing"}), 500
        filename = job.get("filename", "lesson.mp4")
        try:
            data = open(path, "rb").read()
        except Exception:
            return jsonify({"ok": False, "error": "Video file unreadable"}), 500
        # Keep job alive for 5 min so iOS can re-fetch; delete file after
        def _delayed_delete(p):
            import time as _t; _t.sleep(300)
            try: os.unlink(p)
            except Exception: pass
        import threading
        threading.Thread(target=_delayed_delete, args=(path,), daemon=True).start()
        _VIDEO_JOBS.pop(job_id, None)
        return Response(
            data,
            status=200,
            mimetype="video/mp4",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(data)),
                "Cache-Control": "no-store",
            },
        )
    elif status == "error":
        err = job.get("error", "Unknown error")
        _VIDEO_JOBS.pop(job_id, None)
        return jsonify({"ok": False, "status": "error", "error": err}), 500
    else:
        return jsonify({"ok": True, "status": "pending"})


@app.route("/api/export-video/<job_id>/stream", methods=["GET"])
def api_export_video_stream(job_id: str):
    """Serve a video page with download instructions for iOS."""
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        return "Video expired — go back and export again.", 404
    path = job.get("path")
    if not path or not os.path.exists(path):
        return "Video file missing — go back and export again.", 500
    video_url = f"/api/export-video/{job_id}/file"
    share_title = job.get("share_title") or "Ask Lil Owl"
    share_description = job.get("share_description") or "An illustrated lesson from Ask Lil Owl."
    meta = _social_meta(
        title=f"{share_title} — Ask Lil Owl",
        description=share_description,
        url=public_base_url() + f"/api/export-video/{job_id}/stream",
        image=public_base_url() + BRAND_IMAGE_PATH,
        og_type="article",
    )
    page = """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  META
  <style>"""
    page = page.replace("META", meta).replace("VIDEO_URL", html_escape(video_url, quote=True))
    # The rest of the page is appended below; VIDEO_URL is substituted there.
    return Response(page + """
    * { margin:0; padding:0; box-sizing:border-box; }
    body { background:#000; min-height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center; font-family:sans-serif; padding:1rem; }
    video { max-width:100%; max-height:70vh; border-radius:12px; display:block; }
    .save-btn { margin-top:1.5rem; background:#FF6B35; color:#fff; border:none; border-radius:50px; padding:1rem 2rem; font-size:1.2rem; font-weight:700; cursor:pointer; text-decoration:none; display:inline-block; }
    .hint { margin-top:1rem; color:#aaa; font-size:0.9rem; text-align:center; line-height:1.5; }
  </style>
</head>
<body>
  <video src="VIDEO_URL" controls autoplay playsinline loop></video>
  <a href="VIDEO_URL" download="lil-owl-lesson.mp4" class="save-btn">⬇ Save Video</a>
  <p class="hint">On iPhone: tap ⬇ Save Video above<br>or tap the share icon ↑ → Save to Photos</p>
</body>
</html>""".replace("VIDEO_URL", html_escape(video_url, quote=True)), mimetype="text/html")


@app.route("/api/export-video/<job_id>/file", methods=["GET"])
def api_export_video_file(job_id: str):
    """Serve the raw MP4 file."""
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "Job not found or expired"}), 404
    path = job.get("path")
    if not path or not os.path.exists(path):
        return jsonify({"ok": False, "error": "Video file missing"}), 500
    try:
        data = open(path, "rb").read()
    except Exception:
        return jsonify({"ok": False, "error": "Video file unreadable"}), 500
    return Response(
        data,
        status=200,
        mimetype="video/mp4",
        headers={
            "Content-Disposition": 'attachment; filename="lil-owl-lesson.mp4"',
            "Content-Length": str(len(data)),
            "Cache-Control": "no-store",
        },
    )


@app.route("/admin/clear-cache", methods=["POST"])
def admin_clear_cache():
    """Wipe saved lessons. Header secret, not a browser session, so it has no CSRF token.

    Send X-Admin-Secret. The value is the Render ADMIN_SECRET and must not go in the URL.
    """
    if not _admin_secret_ok():
        return jsonify({"ok": False, "error": "forbidden"}), 403
    if not ratelimit.allow("admin-clear-cache", _client_ip(), 10):
        return jsonify({"ok": False, "error": "too many tries"}), 429
    if not db_enabled:
        return jsonify({"ok": False, "error": "DB not enabled"}), 503
    from lesson_platform.db import admin_connection
    try:
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM cached_lessons")
            deleted = cur.rowcount
        logger.info("Admin cleared cache: %d rows deleted", deleted)
        return jsonify({"ok": True, "deleted": deleted})
    except Exception:
        logger.exception("Admin clear-cache failed")
        return jsonify({"ok": False, "error": "could not clear the cache"}), 500


@app.route("/admin/delete-cached-lesson", methods=["POST"])
def admin_delete_cached_lesson():
    """Delete a single cached lesson by question text. Requires admin session and CSRF."""
    if not _library_write_allowed():
        return jsonify({"ok": False, "error": "forbidden"}), 403
    if not db_enabled:
        return jsonify({"ok": False, "error": "DB not enabled"}), 503
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify({"ok": False, "error": "question is required"}), 400
    from lesson_platform.db import admin_connection, question_hash
    try:
        qhash = question_hash(question)
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM cached_lessons WHERE question_hash = %s", (qhash,))
            deleted = cur.rowcount
        logger.info("Admin deleted cached lesson: %s (found=%s)", question[:80], deleted > 0)
        return jsonify({"ok": True, "deleted": deleted > 0})
    except Exception:
        logger.exception("Admin delete-cached-lesson failed")
        return jsonify({"ok": False, "error": "could not delete that lesson"}), 500


@app.route("/admin/cached-lessons", methods=["GET"])
def admin_cached_lessons():
    """List all cached lessons. Requires admin session."""
    if not _admin_authed():
        return jsonify({"ok": False, "error": "forbidden"}), 403
    if not db_enabled:
        return jsonify({"ok": False, "error": "DB not enabled"}), 503
    from lesson_platform.db import admin_connection, ADMIN_TZ
    try:
        with admin_connection() as conn, conn.cursor() as cur:
            cur.execute(f"""
                SELECT question,
                       hit_count,
                       pinned,
                       to_char(created_at AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI') AS created,
                       to_char(last_hit_at  AT TIME ZONE '{ADMIN_TZ}', 'YYYY-MM-DD HH24:MI') AS last_hit
                FROM cached_lessons
                ORDER BY hit_count DESC, created_at DESC
            """)
            rows = [{"question": r[0], "hits": r[1], "pinned": r[2],
                     "created": r[3], "last_hit": r[4]} for r in cur.fetchall()]
        return jsonify({"ok": True, "lessons": rows})
    except Exception:
        logger.exception("Admin cached-lessons list failed")
        return jsonify({"ok": False, "error": "could not list saved lessons"}), 500


# ---------------------------------------------------------------------------
# Admin dashboard — read-only views over api_calls. Never touches lesson path.
# ---------------------------------------------------------------------------
def _admin_authed() -> bool:
    return bool(session.get("admin"))


def _admin_password() -> str:
    return os.environ.get("ADMIN_PASSWORD", "")


def _library_csrf_token() -> str:
    token = session.get("library_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["library_csrf"] = token
    return token


def _supplied_csrf() -> str:
    supplied = request.form.get("csrf_token", "")
    if supplied:
        return supplied
    data = request.get_json(silent=True)
    if isinstance(data, dict):
        return str(data.get("csrf_token") or "")
    return ""


def _library_write_allowed() -> bool:
    expected = session.get("library_csrf")
    supplied = _supplied_csrf()
    # Publishing must fail closed if the app still uses its known dev cookie key.
    return bool(app.secret_key != "dev-secret-key" and _admin_authed() and expected and supplied and
                secrets.compare_digest(expected, supplied))


def _admin_secret_ok() -> bool:
    """Constant-time check of X-Admin-Secret. Empty secret never matches."""
    expected = os.environ.get("ADMIN_SECRET", "")
    provided = request.headers.get("X-Admin-Secret", "")
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided.encode(), expected.encode())


app.jinja_env.globals["publish_all_hold"] = library.PUBLISH_ALL_HOLD


@app.get("/admin/published-lessons")
def admin_publications():
    if not _admin_authed():
        return redirect(url_for("admin_login"))
    if not db_enabled:
        return render_template("admin_publications.html", rows=[], csrf_token=_library_csrf_token(),
                               error="Database is unavailable"), 503
    return render_template("admin_publications.html",
                           rows=library.list_editorial_publications(),
                           csrf_token=_library_csrf_token(), error=request.args.get("error"),
                           unsafe_session_key=app.secret_key == "dev-secret-key")


@app.get("/admin/published-lessons/<slug>/preview")
def admin_publication_preview(slug: str):
    if not _admin_authed():
        abort(403)
    if not db_enabled:
        abort(503)
    publication = library.get_editorial_publication(slug)
    if publication is None:
        abort(404)
    metadata = library.get_audio_metadata(slug)
    audio_urls = [
        url_for("admin_publication_audio_preview", slug=slug, slide_index=index,
                v=metadata.get(index, {}).get("source_text_hash", "missing"))
        for index in range(len(publication["lesson"].get("slides", [])))
    ]
    return render_template("share.html", lesson=library.with_publication_scripts(publication["lesson"]),
                           question=publication["summary"], slug=slug,
                           published=True, publication=publication,
                           editorial_preview=True, audio_urls=audio_urls,
                           cube_animation_data=private_cube_animation(slug, publication['lesson']))


@app.post("/admin/published-lessons")
def admin_stage_publication():
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    try:
        rank = request.form.get("featured_rank", "").strip()
        library.stage_cached_lesson(
            request.form.get("question", ""), request.form.get("slug", ""),
            request.form.get("title", ""), request.form.get("summary", ""),
            request.form.get("category", ""), int(request.form.get("sort_order", "0")),
            int(rank) if rank else None,
            int(request.form.get("cover_slide_number", "1")) - 1)
    except ValueError as exc:
        return redirect(url_for("admin_publications", error=str(exc)))
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/import")
def admin_import_publication():
    if not _admin_authed():
        abort(403)
    # Bound the request before multipart parsing; this does not change other routes.
    if request.content_length is None or request.content_length > library_import.MAX_REQUEST_BYTES:
        abort(413)
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    uploaded = request.files.get("package")
    if uploaded is None or not uploaded.filename or not uploaded.filename.lower().endswith(".json"):
        return "Choose one prepared .json lesson package.", 400
    try:
        ready = library_import.prepare_import(uploaded.read(library_import.MAX_PACKET_BYTES + 1))
        if request.form.get("validate_only") == "1":
            return jsonify({"ok": True, "saved": False, "slug": ready.entry["slug"],
                            "slides": 4, "audio_clips": 4})
        result = library_import.save_import(ready)
    except library_import.ImportConflict as exc:
        return str(exc), 409
    except library_import.ImportUnavailable as exc:
        return str(exc), 503
    except ValueError as exc:
        return str(exc), 400
    except Exception:
        logger.exception("Private lesson import failed")
        return "Import outcome is unconfirmed. Check the lesson list before retrying the identical package.", 503
    return redirect(url_for("admin_publication_preview", slug=result["slug"]), code=303)


@app.post("/admin/published-lessons/<slug>/audio")
def admin_generate_publication_audio(slug: str):
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    try:
        library_audio.generate_publication_audio(slug, settings)
    except (ValueError, RuntimeError) as exc:
        return redirect(url_for("admin_publications", error=str(exc)))
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/<slug>/replace-audio")
def admin_replace_publication_audio(slug: str):
    if not _admin_authed():
        abort(403)
    if request.content_length is None or request.content_length > library_import.MAX_REQUEST_BYTES:
        abort(413)
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    try:
        library_import.replace_private_audio(slug, library_import.clips_from_uploads(request.files.getlist("clips")))
    except (ValueError, RuntimeError) as exc:
        return redirect(url_for("admin_publications", error=str(exc)))
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/<slug>/visibility")
def admin_publication_visibility(slug: str):
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    desired = request.form.get("active")
    if desired not in ("0", "1"):
        abort(400)
    if desired == "1" and request.form.get("reviewed_audio") != "1":
        abort(400)
    try:
        if not library.set_publication_active(slug, desired == "1"):
            abort(404)
    except ValueError as exc:
        return redirect(url_for("admin_publications", error=str(exc)))
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/publish-all")
def admin_publish_all():
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    if request.form.get("reviewed_approved") != "1":
        abort(400)
    failed = library.publish_all_approved()["failed"]
    if failed:
        return redirect(url_for("admin_publications", error="Could not publish: " + ", ".join(failed)))
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/unpublish-all")
def admin_unpublish_all():
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    library.unpublish_all()
    return redirect(url_for("admin_publications"))


@app.post("/admin/published-lessons/<slug>/approval")
def admin_publication_approval(slug: str):
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    desired = request.form.get("approved")
    if desired not in ("0", "1"):
        abort(400)
    if not library.set_publication_approved(slug, desired == "1"):
        abort(404)
    return redirect(url_for("admin_publications"))


@app.get("/admin/published-lessons/<slug>/audio/<int:slide_index>.mp3")
def admin_publication_audio_preview(slug: str, slide_index: int):
    if not _admin_authed():
        abort(403)
    if not db_enabled:
        abort(503)
    clip = library.get_editorial_audio(slug, slide_index)
    if clip is None:
        abort(404)
    return Response(clip, mimetype="audio/mpeg", headers={"Cache-Control": "private, no-store"})


@app.get("/admin/published-lessons/<slug>/thumbnail.webp")
def admin_publication_thumbnail_preview(slug: str):
    if not _admin_authed():
        abort(403)
    if not db_enabled:
        abort(503)
    result = library.get_editorial_thumbnail(slug)
    if result is None:
        abort(404)
    return Response(result[0], mimetype=result[1], headers={"Cache-Control": "private, no-store"})


@app.post("/admin/published-lessons/<slug>/cover")
def admin_publication_cover(slug: str):
    if not _library_write_allowed():
        abort(403)
    if not db_enabled:
        abort(503)
    try:
        index = int(request.form.get("cover_slide_number", "")) - 1
        if not library.update_publication_cover(slug, index):
            abort(404)
    except ValueError as exc:
        return redirect(url_for("admin_publications", error=str(exc)))
    return redirect(url_for("admin_publications"))


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        provided = request.form.get("password", "")
        expected = _admin_password()
        if not expected:
            return render_template("admin_login.html",
                                   error="Admin not configured (ADMIN_PASSWORD missing)."), 503
        if provided and secrets.compare_digest(provided.encode(), expected.encode()):
            # Drop any pre-login cookie before starting the admin session.
            # Keep the site-password flag so admin login stays a second layer behind that gate.
            _replace_session({"admin": True}, permanent=True)
            return redirect(url_for("admin_dashboard"))
        if not ratelimit.allow("admin-login-fail", _client_ip(), 10):
            return render_template("admin_login.html",
                                   error="Too many tries. Please wait a while and try again."), 429
        return render_template("admin_login.html", error="Wrong password."), 401
    if _admin_authed():
        return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html", error=None)


@app.post("/admin/logout")
def admin_logout():
    _replace_session()
    return redirect(url_for("admin_login"))


@app.route("/admin", methods=["GET"])
def admin_dashboard():
    if not _admin_authed():
        return redirect(url_for("admin_login"))
    if not db_enabled:
        return render_template("admin.html", db_enabled=False, data={})
    data = admin_load_all(
        days_lessons=14, days_cost=14, days_perf=14,
        limit_questions=15, limit_recent=50,
        limit_slowest=10, limit_errors=30,
    )
    from lesson_platform.db import ADMIN_TZ
    return render_template("admin.html", db_enabled=True, data=data, refused=spam_log.summary(ADMIN_TZ),
                           daily_budget=settings.daily_budget_usd,
                           admin_tz=ADMIN_TZ, free_questions=askers.FREE_QUESTIONS,
                           csrf_token=_library_csrf_token(), asker_result=request.args.get("asker"),
                           mail_enabled=mailer.enabled(),
)


@app.post("/admin/askers/delete")
def admin_delete_asker():
    """Delete one email and the questions linked to it, for a parent's deletion request."""
    if not _library_write_allowed():
        return "Forbidden", 403
    email = askers.normalize_email(request.form.get("email"))
    deleted = askers.delete_asker(email) if email else False
    return redirect(url_for("admin_dashboard", asker="deleted" if deleted else "not-found") + "#emails")


@app.post("/admin/askers/grant")
def admin_grant_asker():
    """After reviewing a parent's email, give their address 2 more free lessons and ask the waitlist question again."""
    if not _library_write_allowed():
        return "Forbidden", 403
    email = askers.normalize_email(request.form.get("email"))
    granted = askers.grant_bonus(email, 2) if email else False
    if granted and mailer.enabled():
        try:
            mailer.send(email, "You have 2 more AskLilOwl lessons", (
                "Hello,\n\nGood news: we've added 2 more free lessons for you on AskLilOwl. "
                "Ask Lil Owl a new question any time at https://www.asklilowl.com\n\n"
                "Thanks for trying AskLilOwl!\nPrivacy questions: Asklilowl@gmail.com\n"))
        except mailer.MailUnavailable:
            logger.warning("Could not email the family about their extra lessons")
    return redirect(url_for("admin_dashboard", asker="granted" if granted else "not-found") + "#emails")


@app.get("/admin/askers.csv")
def admin_askers_csv():
    """Download every asker's email and question count. Admin only."""
    if not _admin_authed():
        return redirect(url_for("admin_login"))
    import csv
    import io
    from lesson_platform.db import admin_askers_export
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["email", "first_seen", "last_question", "questions_asked", "free_left", "subscription_status",
                     "waitlist", "asked_for_more"])
    for row in admin_askers_export():
        email = row["email"]
        if email[:1] in ("=", "+", "-", "@"):
            email = "'" + email  # Keep spreadsheet apps from treating an email as a formula.
        writer.writerow([email, row["first_seen"], row["last_question"], row["questions"],
                         "" if row["free_left"] is None else row["free_left"], row["status"], row.get("waitlist") or "",
                         row.get("requested_more") or ""])
    return Response(buffer.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": 'attachment; filename="asklilowl-emails.csv"',
        "Cache-Control": "no-store",
    })


@app.route("/admin/lessons-by-location", methods=["GET"])
def admin_lessons_by_location():
    """JSON: recent lessons filtered by country. Used by the location filter UI."""
    if not _admin_authed():
        return jsonify({"ok": False, "error": "forbidden"}), 403
    if not db_enabled:
        return jsonify({"ok": False, "lessons": []}), 503
    country = request.args.get("country") or None
    rows = admin_lessons_filtered(country=country, limit=100)
    return jsonify({"ok": True, "lessons": rows})


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(app.static_folder, "favicon.svg", mimetype="image/svg+xml")


@app.route("/healthz")
def healthz():
    """Host health check. Render uses this path and only needs HTTP 200.

    When DATABASE_URL is unset, the process stays healthy without a database so
    local tests and an unconfigured boot still pass. When a pool is configured,
    a short checkout must succeed. A wedged or broken pool returns 503. The
    body never includes connection strings, secrets, or a traceback.
    """
    from lesson_platform import db as db_mod

    headers = {"Cache-Control": "no-store"}
    configured = bool(os.getenv("DATABASE_URL", "").strip()) or db_mod.enabled()
    if not configured:
        return Response('{"ok": true}\n', mimetype="application/json", headers=headers)
    if db_mod.ping(timeout=db_mod._HEALTH_TIMEOUT_S):
        return Response('{"ok": true}\n', mimetype="application/json", headers=headers)
    return Response(
        '{"ok": false}\n',
        status=503,
        mimetype="application/json",
        headers=headers,
    )


def _operator_status_allowed() -> bool:
    """Admin session or X-Admin-Secret. Documented for operators in the README."""
    return _admin_authed() or _admin_secret_ok()


@app.route("/debug/status", methods=["GET"])
def debug_status():
    """Operational snapshot for a signed-in admin or a request with X-Admin-Secret.

    Example, with the secret only in the header:

        curl -sS -H "X-Admin-Secret: $ADMIN_SECRET" https://www.asklilowl.com/debug/status

    The JSON field git_commit is the deployed commit. Do not put the secret in the URL.
    """
    if not _operator_status_allowed():
        return jsonify({"ok": False, "error": "forbidden"}), 403
    import sys
    return jsonify({
        "ok": True,
        "uptime_seconds": int(time.time() - _STARTED_AT),
        "git_commit": os.environ.get("RENDER_GIT_COMMIT", "unknown")[:8],
        "python": sys.version.split()[0],
        "db": {
            "enabled": db_enabled,
            "pool": get_pool_stats(),
            "writes": get_write_stats(),
        },
        "caches": {
            "recent_lessons": len(_RECENT_LESSONS),
            "tts_cache": len(_TTS_CACHE),
        },
        "settings": {
            "image_provider": settings.image_provider,
            "flux_model": settings.flux_model,
            "anthropic_model": settings.anthropic_model,
            "tts_model": settings.openai_tts_model,
            "tts_voice": settings.openai_tts_voice,
            "daily_budget_usd": settings.daily_budget_usd,
        },
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=settings.port, debug=True)
