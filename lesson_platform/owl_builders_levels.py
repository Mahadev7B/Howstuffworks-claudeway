"""Owl Builders levels 2, 3, and 4.

Level 1 stays in owl_builders.py. These levels confirm one stage at a time.
Free build stays locked. No child name, age, or free text is accepted.
"""

from __future__ import annotations

STYLES = ("mixed", "brick", "siding", "stone")

STEPS = {
    2: ("intro", "expand", "stair", "upper", "celebrate"),
    3: ("intro", "wrap", "celebrate"),
    4: ("intro", "wings", "garden", "celebrate"),
}

PLACE = {
    2: frozenset({"expand", "stair", "upper"}),
    3: frozenset({"wrap"}),
    4: frozenset({"wings", "garden"}),
}

COPY = {
    2: {
        "intro": "Your glass home can grow. Let's build a second story.",
        "expand": "Let's open the downstairs. A sofa and a kitchen can glow inside.",
        "stair": "The downstairs is cozy. Now a glass stair, an upstairs floor, and a balcony.",
        "upper": "Frosted walls and a wide roof will finish the upstairs.",
        "celebrate": "Two stories, all glass and glow. The owl loves it.",
    },
    3: {
        "intro": "Time to dress the outside in brick, siding, and stone.",
        "wrap": "Tap a swatch if you like, then tap Place it. The windows stay bright.",
        "celebrate": "Warm lights are on. Brick, siding, and stone, and the owl is still here.",
    },
    4: {
        "intro": "One more home. This one has wings, a tower, and a shining pool.",
        "wings": "Place the lookout tower and the glass porch.",
        "garden": "The wings are up. Now the pool, the trees, and a big owl on the roof.",
        "celebrate": "You built the dream home. Look around. The owl is celebrating with you.",
    },
}

STYLE_COPY = {
    "mixed": "Brick, siding, and stone, together.",
    "brick": "Brick. Warm and strong.",
    "siding": "Siding. Smooth and bright.",
    "stone": "Stone. Quiet and solid.",
}


def steps(level: int) -> tuple[str, ...]:
    return STEPS.get(int(level), ())


def parse_style(value) -> str | None:
    if not isinstance(value, str):
        return None
    if value not in STYLES:
        return None
    return value


def _no(step: str, caption: str, *, status: int = 200, error: str | None = None, hint: str = "try_again") -> dict:
    return {
        "ok": False,
        "status": status,
        "hint": hint,
        "error": error,
        "step": step,
        "next_step": step,
        "piece": None,
        "audio_id": "",
        "playlist": [],
        "caption": caption,
        "exterior_style": None,
    }


def refuse_free(step: str) -> dict:
    return _no(
        step,
        "Let's stay on this step. The piece I picked is the glowing one.",
        status=403,
        error="free_mode_locked",
        hint="free_mode_locked",
    )


def apply_action(level: int, step: str, action, style=None) -> dict:
    """Advance one guided stage, or swap a Level 3 finish. Never free build."""
    sequence = steps(level)
    if not sequence or step not in sequence:
        return _no(step if isinstance(step, str) else "intro", "Let's stay on this step.")
    name = action.strip().lower() if isinstance(action, str) else ""
    if name in {"free", "free_mode"}:
        return refuse_free(step)
    if name == "style":
        if level < 3 or step not in {"wrap", "celebrate"}:
            return _no(step, "Let's finish this piece first.")
        chosen = parse_style(style)
        if chosen is None:
            return _no(step, "Tap brick, siding, or stone.")
        return _yes(step, step, chosen, STYLE_COPY[chosen])
    if name in {"continue", "next", "begin"}:
        if step != "intro":
            return _no(step, "Tap Place it for this piece.")
        nxt = sequence[1]
        return _yes(step, nxt, None, COPY[level][nxt])
    if name == "place":
        if step not in PLACE[level]:
            return _no(step, "Let's stay on this step.")
        chosen = None
        if level >= 3:
            chosen = parse_style(style) or "mixed"
        nxt = sequence[sequence.index(step) + 1]
        return _yes(step, nxt, chosen, COPY[level][nxt])
    return _no(step, "That one bounced back. You can try again.")


def _yes(finished: str, nxt: str, style: str | None, caption: str) -> dict:
    return {
        "ok": True,
        "status": 200,
        "hint": None,
        "error": None,
        "step": finished,
        "next_step": nxt,
        "piece": None,
        "audio_id": "",
        "playlist": [],
        "caption": caption,
        "exterior_style": style,
    }


def build_view(
    *,
    level: int,
    step: str,
    pieces: list,
    home_id,
    home_title: str,
    session_id,
    csrf: str | None,
    resumed: bool,
    exterior_style: str | None = None,
    caption: str | None = None,
    finished_step: str | None = None,
) -> dict:
    """Client view for levels 2–4. free_mode and free_camera stay false."""
    sequence = steps(level)
    complete = step == "celebrate"
    style = exterior_style if exterior_style in STYLES else None
    text = caption or COPY.get(level, {}).get(step) or ""
    previous = None
    if step in sequence:
        index = sequence.index(step)
        if index > 0:
            previous = sequence[index - 1]
    return {
        "ok": True,
        "session_id": None if session_id is None else str(session_id),
        "csrf_token": csrf,
        "home_id": str(home_id),
        "home_title": home_title,
        "level": int(level),
        "step": step,
        "last_finished_step": previous,
        "finished_step": finished_step,
        "offer": None,
        "pieces": list(pieces),
        "audio_id": "",
        "playlist": [],
        "preload": None,
        "caption": text,
        "camera": "inside" if complete else "guided",
        "guided_only": not complete,
        "free_mode": False,
        "free_camera": False,
        "build_on_your_own": False,
        "level_status": "complete" if complete else "in_progress",
        "resumed": bool(resumed),
        "exterior_style": style if level >= 3 else None,
        "coming_soon_audio_id": None,
        "next_level": int(level) + 1 if complete and level < 4 else None,
    }
