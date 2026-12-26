"""Owl Builders Level 1 rules.

The server is the authority. Level 1 is a six-step Moon Nest build:
foundation base, steps, a notched glass wall, then three roof pieces.
Legacy wall/floor/door/roof sessions are mapped onto that sequence.
Free build and a free camera stay locked.

Guest tokens are hashed by the HTTP layer. This module does not see them and
does not store names, ages, emails, or locations.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Mapping

_ON = {"1", "true", "yes", "on"}

GAME = "owl_builders"
LEVEL = 1
MAX_HOMES = 20
WALL_PRESETS = (10, 20, 30)
SNAP_FEET = 0.45
SNAP_DEGREES = 20
DOOR_FT = 4
ROOM_FT = 20

STEPS = (
    "intro",
    "base",
    "step",
    "notched_wall",
    "roof_1",
    "roof_2",
    "roof_3",
    "celebrate",
)

PLACE_STEPS = (
    "base",
    "step",
    "notched_wall",
    "roof_1",
    "roof_2",
    "roof_3",
)

LEGACY_STEPS = (
    "intro",
    "wall_1",
    "wall_2",
    "wall_3",
    "wall_4",
    "floor",
    "door",
    "roof",
    "celebrate",
)

LEGACY_STEP_MAP = {
    "intro": "intro",
    "wall_1": "base",
    "wall_2": "step",
    "wall_3": "notched_wall",
    "wall_4": "notched_wall",
    "floor": "roof_1",
    "door": "roof_2",
    "roof": "roof_3",
    "celebrate": "celebrate",
}

LEGACY_TYPES = frozenset({"wall", "floor", "door", "roof"})
NEW_TYPES = frozenset({"base", "step", "notched_wall", "roof"})
PIECE_TYPES = LEGACY_TYPES | NEW_TYPES

HOME_TITLES = (
    "Moon Nest",
    "Star Hollow",
    "Hoot House",
    "Night Nook",
    "Glow Cottage",
    "Feather Fort",
    "Lantern Lodge",
    "Quiet Roost",
    "Cloud Cabin",
    "Pebble Place",
)

# The owl's Level 1 Moon Nest plan. The child seats each piece in one action.
_OFFERS = {
    "base": {"type": "base", "size_ft": ROOM_FT, "x": 0, "y": 0, "rotation": 0},
    "step": {"type": "step", "size_ft": 8, "x": 6, "y": 0, "rotation": 0},
    "notched_wall": {"type": "notched_wall", "size_ft": ROOM_FT, "x": 0, "y": 20, "rotation": 0},
    "roof_1": {"type": "roof", "size_ft": 8, "x": 0, "y": 0, "rotation": 0},
    "roof_2": {"type": "roof", "size_ft": 8, "x": 8, "y": 0, "rotation": 0},
    "roof_3": {"type": "roof", "size_ft": 8, "x": 16, "y": 0, "rotation": 0},
}

_LEGACY_OFFERS = {
    "wall_1": {"type": "wall", "size_ft": ROOM_FT, "x": 0, "y": 0, "rotation": 0},
    "wall_2": {"type": "wall", "size_ft": ROOM_FT, "x": ROOM_FT, "y": 0, "rotation": 90},
    "wall_3": {"type": "wall", "size_ft": ROOM_FT, "x": ROOM_FT, "y": ROOM_FT, "rotation": 180},
    "wall_4": {"type": "wall", "size_ft": ROOM_FT, "x": 0, "y": ROOM_FT, "rotation": 270},
    "floor": {"type": "floor", "size_ft": ROOM_FT, "x": 0, "y": 0, "rotation": 0},
    "door": {"type": "door", "size_ft": DOOR_FT, "x": 8, "y": 0, "rotation": 0},
    "roof": {"type": "roof", "size_ft": ROOM_FT, "x": 0, "y": 0, "rotation": 0},
}

_DIRECTIONS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}

_ROOT = Path(__file__).resolve().parents[1]
LINES_PATH = _ROOT / "tools" / "owl_builders" / "lines_level1.yaml"
MANIFEST_PATH = _ROOT / "static" / "owl_builders" / "audio" / "manifest.json"
MIGRATION_PATH = _ROOT / "migrations" / "owl_builders_level1.sql"

_script_cache: dict | None = None


def enabled() -> bool:
    """Feature flag. Off unless OWL_BUILDERS_ENABLED is a truthy word."""
    return os.getenv("OWL_BUILDERS_ENABLED", "").strip().lower() in _ON


def migration_sql() -> str:
    return MIGRATION_PATH.read_text(encoding="utf-8")


def normalize_step(step) -> str:
    """Map a stored step name or index onto the current Level 1 sequence."""
    if isinstance(step, bool):
        return "intro"
    if isinstance(step, (int, float)) and float(step).is_integer():
        index = int(step)
        if 0 <= index < len(STEPS):
            return STEPS[index]
        if 0 <= index < len(LEGACY_STEPS):
            return LEGACY_STEP_MAP[LEGACY_STEPS[index]]
        if index >= len(STEPS):
            return "celebrate"
        return "intro"
    name = str(step or "").strip()
    if name in STEPS:
        return name
    if name in LEGACY_STEP_MAP:
        return LEGACY_STEP_MAP[name]
    if name.isdigit():
        return normalize_step(int(name))
    return "intro"


def offer_for(step: str) -> dict | None:
    raw = _OFFERS.get(normalize_step(step))
    return None if raw is None else dict(raw)


def guided_offers() -> dict[str, dict]:
    return {step: dict(piece) for step, piece in _OFFERS.items()}


def next_title(used: list[str]) -> str:
    """A title from the preset list. Never free text from the child."""
    for title in HOME_TITLES:
        if title not in used:
            return title
    return HOME_TITLES[len(used) % len(HOME_TITLES)]


def previous_step(step: str) -> str | None:
    name = normalize_step(step)
    index = STEPS.index(name)
    if index <= 0:
        return None
    return STEPS[index - 1]


def next_step(step: str) -> str:
    name = normalize_step(step)
    index = STEPS.index(name)
    if index >= len(STEPS) - 1:
        return "celebrate"
    return STEPS[index + 1]


def _legacy_pieces(pieces: list[Mapping]) -> bool:
    return any(piece.get("type") in {"wall", "floor", "door"} for piece in pieces)


def _legacy_step_from_pieces(pieces: list[Mapping], *, intro_done: bool) -> str:
    walls = sum(1 for piece in pieces if piece.get("type") == "wall")
    has_floor = any(piece.get("type") == "floor" for piece in pieces)
    has_door = any(piece.get("type") == "door" for piece in pieces)
    has_roof = any(piece.get("type") == "roof" for piece in pieces)
    if walls < 1:
        return "wall_1" if intro_done else "intro"
    if walls < 2:
        return "wall_2"
    if walls < 3:
        return "wall_3"
    if walls < 4:
        return "wall_4"
    if not has_floor:
        return "floor"
    if not has_door:
        return "door"
    if not has_roof:
        return "roof"
    return "celebrate"


def canonical_pieces(pieces: list[Mapping]) -> list[dict]:
    """Turn a stored piece list into the current Level 1 pieces.

    Legacy walls, floor, door, and roof stay readable. In-progress legacy
    homes are shown as the matching Moon Nest pieces so a resume can continue.
    """
    cleaned = []
    for piece in pieces:
        if not isinstance(piece, Mapping):
            continue
        try:
            cleaned.append({
                "type": piece.get("type"),
                "size_ft": int(piece["size_ft"]),
                "x": int(piece["x"]),
                "y": int(piece["y"]),
                "rotation": int(piece["rotation"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    if not cleaned:
        return []
    if legacy_home_is_complete(cleaned):
        return cleaned
    if not _legacy_pieces(cleaned):
        return cleaned
    legacy_step = _legacy_step_from_pieces(cleaned, intro_done=True)
    mapped = LEGACY_STEP_MAP.get(legacy_step, "base")
    if mapped == "celebrate":
        return [dict(_OFFERS[step]) for step in PLACE_STEPS]
    built = []
    for step in PLACE_STEPS:
        if step == mapped:
            break
        built.append(dict(_OFFERS[step]))
    return built


def step_from_pieces(pieces: list[Mapping], *, intro_done: bool) -> str:
    """The step still to do, derived from placed pieces.

    Intro and the foundation both have no pieces, so intro_done tells them
    apart. After that, the pieces are the source of truth.
    """
    if legacy_home_is_complete(list(pieces)):
        return "celebrate"
    current = canonical_pieces(list(pieces)) if _legacy_pieces(list(pieces)) else list(pieces)
    roofs = [piece for piece in current if piece.get("type") == "roof"]
    has_base = any(piece.get("type") == "base" for piece in current)
    has_step = any(piece.get("type") == "step" for piece in current)
    has_wall = any(piece.get("type") == "notched_wall" for piece in current)
    if not has_base:
        return "base" if intro_done else "intro"
    if not has_step:
        return "step"
    if not has_wall:
        return "notched_wall"
    if len(roofs) < 1:
        return "roof_1"
    if len(roofs) < 2:
        return "roof_2"
    if len(roofs) < 3:
        return "roof_3"
    return "celebrate"


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def snap_feet(value) -> int | None:
    """Snap to the 1 ft grid when the point is within SNAP_FEET of a line.

    Mid-cell points are refused so a piece cannot sit between two squares.
    """
    number = _number(value)
    if number is None or abs(number) > 500:
        return None
    nearest = round(number)
    if abs(number - nearest) > SNAP_FEET:
        return None
    return int(nearest)


def snap_rotation(value) -> int | None:
    number = _number(value)
    if number is None:
        return None
    degrees = number % 360
    for cardinal in (0, 90, 180, 270, 360):
        if abs(degrees - cardinal) <= SNAP_DEGREES or abs(degrees - cardinal) >= 360 - SNAP_DEGREES:
            return 0 if cardinal == 360 else cardinal
    return None


def snap_piece(raw: Mapping) -> dict | None:
    """Return the snapped piece, or None when it does not sit on the grid."""
    if not isinstance(raw, Mapping):
        return None
    kind = raw.get("type")
    if kind not in PIECE_TYPES:
        return None
    x = snap_feet(raw.get("x"))
    y = snap_feet(raw.get("y"))
    rotation = snap_rotation(raw.get("rotation"))
    size = _number(raw.get("size_ft"))
    if x is None or y is None or rotation is None or size is None:
        return None
    if not size.is_integer():
        return None
    return {
        "type": kind,
        "size_ft": int(size),
        "x": x,
        "y": y,
        "rotation": rotation,
    }


def _as_int(value) -> int:
    if isinstance(value, bool):
        raise ValueError("not an int")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError("not an int")


def endpoints(piece: Mapping) -> tuple[tuple[int, int], tuple[int, int]]:
    """Start and end of a wall or door on the grid. Rotation 0 runs toward +x."""
    x = _as_int(piece["x"])
    y = _as_int(piece["y"])
    size = _as_int(piece["size_ft"])
    rotation = _as_int(piece["rotation"]) % 360
    dx, dy = _DIRECTIONS[rotation]
    return (x, y), (x + dx * size, y + dy * size)


def _orient(a, b, c) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _overlap_length(a0, a1, b0, b1) -> int:
    if abs(a1[0] - a0[0]) >= abs(a1[1] - a0[1]):
        a_lo, a_hi = sorted((a0[0], a1[0]))
        b_lo, b_hi = sorted((b0[0], b1[0]))
    else:
        a_lo, a_hi = sorted((a0[1], a1[1]))
        b_lo, b_hi = sorted((b0[1], b1[1]))
    return min(a_hi, b_hi) - max(a_lo, b_lo)


def _on_segment(point, start, end) -> bool:
    if _orient(start, end, point) != 0:
        return False
    return (
        min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
        and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    )


def segments_conflict(a0, a1, b0, b1) -> bool:
    """True when two segments overlap, cross, or one ends in the other's middle.

    Sharing only a corner is how walls meet. That is not a conflict.
    """
    if a0 == a1 or b0 == b1:
        return True
    o1 = _orient(a0, a1, b0)
    o2 = _orient(a0, a1, b1)
    o3 = _orient(b0, b1, a0)
    o4 = _orient(b0, b1, a1)
    if o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0:
        return _overlap_length(a0, a1, b0, b1) > 0
    shared = {a0, a1} & {b0, b1}
    if shared:
        for point, start, end in ((b0, a0, a1), (b1, a0, a1), (a0, b0, b1), (a1, b0, b1)):
            if point in shared:
                continue
            if _on_segment(point, start, end) and point not in (start, end):
                return True
        return False
    return o1 * o2 < 0 and o3 * o4 < 0


def piece_conflicts(existing: list[Mapping], piece: Mapping) -> bool:
    kind = piece.get("type")
    if kind == "wall":
        start, end = endpoints(piece)
        for other in existing:
            if other.get("type") != "wall":
                continue
            if segments_conflict(start, end, *endpoints(other)):
                return True
        return False
    if kind == "door":
        start, end = endpoints(piece)
        for other in existing:
            if other.get("type") != "door":
                continue
            if segments_conflict(start, end, *endpoints(other)):
                return True
        return False
    if kind in {"floor", "roof"}:
        for other in existing:
            if other.get("type") == kind and squares_overlap(piece, other):
                return True
        return False
    return True


def room_is_closed(walls: list[Mapping]) -> bool:
    """Four wall segments form one simple loop and nothing overlaps."""
    if len(walls) != 4:
        return False
    if any(wall.get("type") != "wall" for wall in walls):
        return False
    segments = []
    try:
        for wall in walls:
            start, end = endpoints(wall)
            if start == end:
                return False
            segments.append((start, end))
    except (KeyError, ValueError):
        return False
    for index, first in enumerate(segments):
        for second in segments[index + 1:]:
            if segments_conflict(*first, *second):
                return False
    adjacent: dict[tuple[int, int], list] = {}
    for start, end in segments:
        adjacent.setdefault(start, []).append(end)
        adjacent.setdefault(end, []).append(start)
    if len(adjacent) != 4:
        return False
    if any(len(neighbors) != 2 for neighbors in adjacent.values()):
        return False
    start = min(adjacent)
    first = sorted(adjacent[start])[0]
    polygon = [start, first]
    prev, cur = start, first
    while cur != start:
        nxts = [point for point in adjacent[cur] if point != prev]
        if len(nxts) != 1:
            return False
        prev, cur = cur, nxts[0]
        if cur == start:
            break
        polygon.append(cur)
    if len(polygon) != 4:
        return False
    area = 0
    for index, point in enumerate(polygon):
        nxt = polygon[(index + 1) % 4]
        area += point[0] * nxt[1] - nxt[0] * point[1]
    return area != 0


def room_bbox(walls: list[Mapping]) -> tuple[int, int, int, int]:
    points = []
    for wall in walls:
        start, end = endpoints(wall)
        points.extend((start, end))
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def square_bounds(piece: Mapping) -> tuple[int, int, int, int]:
    """Floor and roof cover a square from (x, y) toward +x and +y."""
    if _as_int(piece.get("rotation")) != 0:
        raise ValueError("square rotation")
    x = _as_int(piece["x"])
    y = _as_int(piece["y"])
    size = _as_int(piece["size_ft"])
    if size <= 0:
        raise ValueError("square size")
    return x, y, x + size, y + size


def squares_overlap(left: Mapping, right: Mapping) -> bool:
    try:
        ax0, ay0, ax1, ay1 = square_bounds(left)
        bx0, by0, bx1, by1 = square_bounds(right)
    except (KeyError, ValueError):
        return True
    return ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1


def covers_room(piece: Mapping, walls: list[Mapping]) -> bool:
    try:
        return square_bounds(piece) == room_bbox(walls)
    except (KeyError, ValueError):
        return False


def door_sits_on_wall(door: Mapping, walls: list[Mapping]) -> bool:
    try:
        if _as_int(door.get("size_ft")) <= 0:
            return False
        start, end = endpoints(door)
    except (KeyError, ValueError):
        return False
    if start == end:
        return False
    for wall in walls:
        try:
            wall_start, wall_end = endpoints(wall)
        except (KeyError, ValueError):
            return False
        if _on_segment(start, wall_start, wall_end) and _on_segment(end, wall_start, wall_end):
            return True
    return False


def legacy_home_is_complete(pieces: list[Mapping]) -> bool:
    """Closed 4-wall room, plus one floor, one door on a wall, and one roof."""
    walls = [piece for piece in pieces if piece.get("type") == "wall"]
    floors = [piece for piece in pieces if piece.get("type") == "floor"]
    doors = [piece for piece in pieces if piece.get("type") == "door"]
    roofs = [piece for piece in pieces if piece.get("type") == "roof"]
    if len(pieces) != 7 or len(walls) != 4 or len(floors) != 1 or len(doors) != 1 or len(roofs) != 1:
        return False
    if not room_is_closed(walls):
        return False
    if not covers_room(floors[0], walls) or not covers_room(roofs[0], walls):
        return False
    return door_sits_on_wall(doors[0], walls)


def home_is_complete(pieces: list[Mapping]) -> bool:
    """A Moon Nest with base, steps, notched wall, and three roof pieces.

    Legacy seven-piece glass homes still count as complete.
    """
    cleaned = []
    for piece in pieces:
        if isinstance(piece, Mapping):
            cleaned.append(piece)
    if legacy_home_is_complete(cleaned):
        return True
    bases = [piece for piece in cleaned if piece.get("type") == "base"]
    steps = [piece for piece in cleaned if piece.get("type") == "step"]
    walls = [piece for piece in cleaned if piece.get("type") == "notched_wall"]
    roofs = [piece for piece in cleaned if piece.get("type") == "roof"]
    if len(cleaned) != 6 or len(bases) != 1 or len(steps) != 1 or len(walls) != 1 or len(roofs) != 3:
        return False
    try:
        if int(walls[0].get("rotation")) % 360 != 0:
            return False
    except (TypeError, ValueError):
        return False
    roof_xs = sorted(int(piece.get("x")) for piece in roofs)
    return roof_xs == [0, 8, 16]


def walls_parallel(left: Mapping, right: Mapping) -> bool:
    try:
        a0, a1 = endpoints(left)
        b0, b1 = endpoints(right)
    except (KeyError, ValueError):
        return False
    return (a1[0] - a0[0]) * (b1[1] - b0[1]) - (a1[1] - a0[1]) * (b1[0] - b0[0]) == 0


def walls_perpendicular(left: Mapping, right: Mapping) -> bool:
    try:
        a0, a1 = endpoints(left)
        b0, b1 = endpoints(right)
    except (KeyError, ValueError):
        return False
    return (a1[0] - a0[0]) * (b1[0] - b0[0]) + (a1[1] - a0[1]) * (b1[1] - b0[1]) == 0


def _split_kv(item: str) -> tuple[str, str]:
    key, _, value = item.partition(":")
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1].replace('\\"', '"')
    return key.strip(), value


def load_script(path: Path | None = None) -> dict:
    """Read the Level 1 line sheet. The yaml subset is the one this file writes."""
    global _script_cache
    target = path or LINES_PATH
    if path is None and _script_cache is not None:
        return _script_cache
    header: dict[str, str] = {}
    lines: list[dict] = []
    current: dict | None = None
    for raw in target.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- "):
            current = {}
            lines.append(current)
            key, value = _split_kv(stripped[2:].strip())
            current[key] = value
            continue
        if raw.startswith("    ") and current is not None:
            key, value = _split_kv(stripped)
            current[key] = value
            continue
        if current is None and ":" in stripped:
            key, value = _split_kv(stripped)
            header[key] = value
    if header.get("voice") != "af_heart":
        raise ValueError("Owl Builders lines must use the af_heart voice")
    for line in lines:
        if not line.get("id") or not line.get("text") or not line.get("step") or not line.get("role"):
            raise ValueError("Owl Builders line is missing id, text, step, or role")
    script = {
        "voice": header["voice"],
        "lang": header.get("lang") or "en-us",
        "speed": float(header.get("speed") or "0.95"),
        "lines": lines,
    }
    if path is None:
        _script_cache = script
    return script


def _by_id() -> dict[str, dict]:
    return {line["id"]: line for line in load_script()["lines"]}


def _steps() -> dict[str, dict]:
    blocks: dict[str, dict] = {}
    for line in load_script()["lines"]:
        if line["role"] == "hint":
            continue
        block = blocks.setdefault(line["step"], {"prompt": None, "success": None, "follow": [], "coming_soon": None})
        if line["role"] == "prompt":
            block["prompt"] = line["id"]
        elif line["role"] == "success":
            block["success"] = line["id"]
        elif line["role"] == "follow":
            block["follow"].append(line["id"])
        elif line["role"] == "coming_soon":
            block["coming_soon"] = line["id"]
    return blocks


def _hints() -> dict[str, dict]:
    found = {}
    for line in load_script()["lines"]:
        if line["role"] == "hint" and line.get("hint"):
            found[line["hint"]] = line
    return found


def line_text(line_id: str | None) -> str:
    if not line_id:
        return ""
    line = _by_id().get(line_id)
    return "" if line is None else line["text"]


def enter_playlist(step: str) -> list[str]:
    block = _steps().get(step) or {}
    playlist = []
    if block.get("prompt"):
        playlist.append(block["prompt"])
    playlist.extend(block.get("follow") or [])
    return playlist


def success_playlist(finished: str, nxt: str) -> list[str]:
    block = _steps().get(finished) or {}
    playlist = []
    if block.get("success"):
        playlist.append(block["success"])
    playlist.extend(enter_playlist(nxt))
    return playlist


def coming_soon_id() -> str | None:
    block = _steps().get("celebrate") or {}
    return block.get("coming_soon")


def build_manifest() -> dict:
    script = load_script()
    clips = {}
    for line in script["lines"]:
        clips[line["id"]] = {
            "step": line["step"],
            "role": line["role"],
            "hint": line.get("hint") or None,
            "text": line["text"],
            "opus": line["id"] + ".opus",
            "mp3": line["id"] + ".mp3",
        }
    return {
        "voice": script["voice"],
        "engine": "kokoro-82m",
        "lang": script["lang"],
        "speed": script["speed"],
        "cache_seconds": 2592000,
        "clips": clips,
        "steps": _steps(),
        "hints": {key: line["id"] for key, line in _hints().items()},
    }


def manifest_for_page() -> str:
    if MANIFEST_PATH.exists():
        payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        payload = build_manifest()
    return json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")


def _hint(step: str, key: str, *, status: int = 200, error: str | None = None) -> dict:
    step = normalize_step(step)
    line = _hints().get(key) or _hints()["try_again"]
    result = {
        "ok": False,
        "status": status,
        "hint": key if key in _hints() else "try_again",
        "error": error,
        "step": step,
        "next_step": step,
        "piece": None,
        "audio_id": line["id"],
        "playlist": [line["id"]],
        "caption": line["text"],
    }
    return result


def _advance(finished: str, piece: dict | None) -> dict:
    finished = normalize_step(finished)
    nxt = next_step(finished)
    playlist = success_playlist(finished, nxt) if piece is not None else enter_playlist(nxt)
    if finished == "intro":
        playlist = enter_playlist(nxt)
    audio_id = playlist[0] if playlist else ""
    return {
        "ok": True,
        "status": 200,
        "hint": None,
        "error": None,
        "step": finished,
        "next_step": nxt,
        "piece": None if piece is None else dict(piece),
        "audio_id": audio_id,
        "playlist": playlist,
        "caption": line_text(audio_id),
    }


def _size_matches(raw: Mapping, offer: Mapping) -> bool:
    size = _number(raw.get("size_ft"))
    if size is None or not size.is_integer():
        return False
    return int(size) == int(offer["size_ft"])


def _legacy_piece_matches_step(step: str, submitted: Mapping) -> bool:
    """True when an old client sends the piece that belonged to this progress."""
    mapped = {
        "base": "wall_1",
        "step": "wall_2",
        "notched_wall": "wall_3",
        "roof_1": "floor",
        "roof_2": "door",
        "roof_3": "roof",
    }.get(step)
    if not mapped:
        return False
    offer = _LEGACY_OFFERS[mapped]
    kind = submitted.get("type")
    if kind != offer["type"]:
        # wall_4 also maps onto the notched wall step.
        if step == "notched_wall" and kind == "wall":
            offer = _LEGACY_OFFERS["wall_4"]
        elif step == "step" and kind == "wall":
            offer = _LEGACY_OFFERS["wall_2"]
        else:
            return False
        if kind != offer["type"]:
            return False
    snapped = snap_piece(submitted)
    if snapped is None:
        return False
    if snapped == offer:
        return True
    if step == "notched_wall" and snapped == _LEGACY_OFFERS["wall_4"]:
        return True
    if step == "notched_wall" and snapped.get("type") == "wall":
        return True
    if step == "step" and snapped.get("type") == "wall":
        return True
    if step == "base" and snapped.get("type") == "wall":
        return True
    return False


def coerce_piece(step: str, submitted: Mapping) -> dict | None:
    """Accept a current piece, or map a legacy piece onto the current offer."""
    offer = offer_for(step)
    if offer is None or not isinstance(submitted, Mapping):
        return None
    kind = submitted.get("type")
    if kind == offer["type"]:
        return dict(submitted)
    if kind in LEGACY_TYPES and _legacy_piece_matches_step(step, submitted):
        return dict(offer)
    if kind in LEGACY_TYPES:
        return dict(submitted)
    return dict(submitted)


def evaluate_placement(step: str, pieces: list[Mapping], submitted: Mapping) -> dict:
    """Validate one offered placement. Refuses anything the owl did not offer."""
    step = normalize_step(step)
    if step not in _OFFERS:
        return _hint(step, "out_of_order")
    if not isinstance(submitted, Mapping):
        return _hint(step, "try_again", status=400, error="bad_piece")
    offer = offer_for(step)
    assert offer is not None
    submitted = coerce_piece(step, submitted) or submitted
    kind = submitted.get("type")
    if kind != offer["type"]:
        known = kind in PIECE_TYPES
        return _hint(step, "out_of_order" if known else "unoffered")
    if not _size_matches(submitted, offer):
        return _hint(step, "wrong_size" if kind in {"wall", "notched_wall"} else "unoffered")
    snapped = snap_piece(submitted)
    if snapped is None:
        return _hint(step, "off_grid")
    current = canonical_pieces(list(pieces))
    if snapped != offer:
        return _hint(step, "wrong_spot")
    if any(
        piece.get("type") == snapped.get("type")
        and piece.get("x") == snapped.get("x")
        and piece.get("y") == snapped.get("y")
        for piece in current
        if not (snapped.get("type") == "roof")
    ):
        return _hint(step, "overlap")
    return _advance(step, snapped)


def apply_action(step: str, pieces: list[Mapping], action: str, piece=None) -> dict:
    """One guided action. Free build is refused and does not change the step."""
    step = normalize_step(step)
    name = action.strip().lower() if isinstance(action, str) else ""
    if name in {"free", "free_mode"}:
        refused = _hint(step, "out_of_order", status=403, error="free_mode_locked")
        refused["hint"] = "free_mode_locked"
        return refused
    if name in {"continue", "next", "begin", "plan"}:
        if step != "intro":
            return _hint(step, "out_of_order")
        return _advance("intro", None)
    if name == "place":
        return evaluate_placement(step, pieces, piece if isinstance(piece, Mapping) else {})
    return _hint(step, "try_again", status=400, error="bad_action")


def asks_for_free(payload: Mapping) -> bool:
    """True when the client tries to unlock free build or a free camera."""
    if not isinstance(payload, Mapping):
        return False
    action = str(payload.get("action") or "").strip().lower()
    if action in {"free", "free_mode"}:
        return True
    if payload.get("free_mode") is True or payload.get("free_camera") is True:
        return True
    if str(payload.get("mode") or "").strip().lower() == "free":
        return True
    if str(payload.get("camera") or "").strip().lower() == "free":
        return True
    return False


def build_view(
    *,
    step: str,
    pieces: list[Mapping],
    home_id,
    home_title: str,
    session_id,
    csrf: str | None,
    resumed: bool,
    playlist: list[str] | None = None,
    finished_step: str | None = None,
) -> dict:
    """Client view. free_mode and free_camera stay false in Level 1."""
    step = normalize_step(step)
    finished_step = None if finished_step is None else normalize_step(finished_step)
    normalized = canonical_pieces(list(pieces))
    if legacy_home_is_complete(list(pieces)):
        normalized = [_piece_out(piece) for piece in pieces]
        step = "celebrate"
    complete = step == "celebrate" and home_is_complete(list(pieces) if legacy_home_is_complete(list(pieces)) else normalized)
    playlist = list(playlist if playlist is not None else enter_playlist(step))
    audio_id = playlist[0] if playlist else ""
    return {
        "ok": True,
        "session_id": None if session_id is None else str(session_id),
        "csrf_token": csrf,
        "home_id": str(home_id),
        "home_title": home_title,
        "step": step,
        "last_finished_step": previous_step(step) if step != "intro" else None,
        "finished_step": finished_step,
        "offer": offer_for(step),
        "pieces": normalized,
        "audio_id": audio_id,
        "playlist": playlist,
        "preload": playlist[1] if len(playlist) > 1 else None,
        "caption": line_text(audio_id),
        "camera": "inside" if complete else "guided",
        "guided_only": not complete,
        "free_mode": False,
        "free_camera": False,
        "build_on_your_own": complete,
        "level_status": "complete" if complete else "in_progress",
        "resumed": bool(resumed),
        "exterior_style": None,
        "coming_soon_audio_id": coming_soon_id() if complete else None,
    }


def _piece_out(piece: Mapping) -> dict:
    return {
        "type": piece["type"],
        "size_ft": int(piece["size_ft"]),
        "x": int(piece["x"]),
        "y": int(piece["y"]),
        "rotation": int(piece["rotation"]),
    }


def public_pieces(pieces: list[Mapping]) -> list[dict]:
    if legacy_home_is_complete(list(pieces)):
        return [_piece_out(piece) for piece in pieces]
    return canonical_pieces(list(pieces))


def apply_hint(view: dict, result: dict) -> dict:
    """Overlay a refusal onto the current view without moving the step."""
    merged = dict(view)
    merged["ok"] = False
    merged["hint"] = result.get("hint")
    merged["error"] = result.get("error")
    merged["audio_id"] = result.get("audio_id")
    merged["playlist"] = list(result.get("playlist") or [])
    merged["preload"] = None
    merged["caption"] = result.get("caption") or ""
    merged["finished_step"] = None
    merged["free_mode"] = False
    merged["free_camera"] = False
    if result.get("error") == "free_mode_locked":
        merged["build_on_your_own"] = False if view.get("step") != "celebrate" else view.get("build_on_your_own")
    return merged
