"""Owl Builders Level 1 rules: Moon Nest steps, snap, and legacy mapping."""

import json
from pathlib import Path

from lesson_platform import owl_builders as rules

ROOT = Path(__file__).resolve().parents[1]
PLACE = ("base", "step", "notched_wall", "roof_1", "roof_2", "roof_3")
LEGACY_OFFERS = {
    "wall_1": {"type": "wall", "size_ft": 20, "x": 0, "y": 0, "rotation": 0},
    "wall_2": {"type": "wall", "size_ft": 20, "x": 20, "y": 0, "rotation": 90},
    "wall_3": {"type": "wall", "size_ft": 20, "x": 20, "y": 20, "rotation": 180},
    "wall_4": {"type": "wall", "size_ft": 20, "x": 0, "y": 20, "rotation": 270},
    "floor": {"type": "floor", "size_ft": 20, "x": 0, "y": 0, "rotation": 0},
    "door": {"type": "door", "size_ft": 4, "x": 8, "y": 0, "rotation": 0},
    "roof": {"type": "roof", "size_ft": 20, "x": 0, "y": 0, "rotation": 0},
}


def _plan_pieces():
    pieces = []
    step = "intro"
    begun = rules.apply_action(step, pieces, "continue")
    assert begun["ok"] is True and begun["next_step"] == "base"
    step = begun["next_step"]
    for name in PLACE:
        assert step == name
        offer = rules.offer_for(name)
        shifted = dict(offer)
        shifted["x"] = offer["x"] + 4
        nudged = rules.apply_action(step, pieces, "place", shifted)
        assert nudged["ok"] is False and nudged["next_step"] == step
        if name == "base":
            assert nudged["hint"] == "wrong_spot"
        if name == "notched_wall":
            turned = dict(offer)
            turned["rotation"] = 90
            refused = rules.apply_action(step, pieces, "place", turned)
            assert refused["ok"] is False and refused["hint"] == "wrong_spot"
        placed = rules.apply_action(step, pieces, "place", offer)
        assert placed["ok"] is True
        assert placed["piece"] == offer
        pieces.append(placed["piece"])
        step = placed["next_step"]
    return pieces, step


def test_snap_keeps_near_grid_points_and_refuses_the_middle():
    assert rules.snap_feet(0) == 0
    assert rules.snap_feet(0.45) == 0
    assert rules.snap_feet(0.46) is None
    assert rules.snap_feet(0.5) is None
    assert rules.snap_feet(20.2) == 20
    assert rules.snap_feet(True) is None
    assert rules.snap_rotation(0) == 0
    assert rules.snap_rotation(20) == 0
    assert rules.snap_rotation(21) is None
    assert rules.snap_rotation(80) == 90
    assert rules.snap_rotation(350) == 0
    assert rules.snap_rotation(-90) == 270
    near = dict(rules.offer_for("base"))
    near["x"] = 0.4
    placed = rules.evaluate_placement("base", [], near)
    assert placed["ok"] is True and placed["piece"]["x"] == 0


def test_unoffered_pieces_and_round_distractors_do_not_advance():
    offer = rules.offer_for("base")
    odd = dict(offer)
    odd["size_ft"] = 15
    assert rules.evaluate_placement("base", [], odd)["hint"] == "unoffered"
    assert rules.evaluate_placement("base", [], rules.offer_for("roof_3"))["hint"] == "out_of_order"
    assert rules.apply_action("step", [], "continue")["hint"] == "out_of_order"
    assert rules.apply_action("intro", [], "place", offer)["hint"] == "out_of_order"
    rolled = rules.evaluate_placement("base", [], {"type": "round", "size_ft": 4, "x": 0, "y": 0, "rotation": 0})
    assert rolled["ok"] is False and rolled["hint"] == "unoffered"


def test_segments_overlap_only_when_they_share_more_than_a_corner():
    horizontal = ((0, 0), (20, 0))
    corner = ((20, 0), (20, 20))
    same = ((0, 0), (20, 0))
    stacked = ((10, 0), (30, 0))
    gap = ((21, 0), (30, 0))
    cross = ((10, -5), (10, 5))
    assert rules.segments_conflict(*horizontal, *corner) is False
    assert rules.segments_conflict(*horizontal, *same) is True
    assert rules.segments_conflict(*horizontal, *stacked) is True
    assert rules.segments_conflict(*horizontal, *gap) is False
    assert rules.segments_conflict(*horizontal, *cross) is True
    wall = LEGACY_OFFERS["wall_1"]
    assert rules.piece_conflicts([wall], dict(wall)) is True


def test_guided_walls_close_and_a_gap_does_not():
    walls = [LEGACY_OFFERS[name] for name in ("wall_1", "wall_2", "wall_3", "wall_4")]
    assert rules.room_is_closed(walls) is True
    assert rules.room_is_closed(walls[:3]) is False
    gapped = dict(walls[3])
    gapped["size_ft"] = 10
    assert rules.room_is_closed(walls[:3] + [gapped]) is False
    assert rules.walls_perpendicular(walls[0], walls[1]) is True
    assert rules.walls_parallel(walls[0], walls[2]) is True
    start, end = rules.endpoints(walls[0])
    assert rules.endpoints(walls[1])[0] == end
    assert start == (0, 0) and end == (20, 0)


def test_complete_home_needs_the_six_moon_nest_pieces():
    pieces, step = _plan_pieces()
    assert step == "celebrate"
    assert rules.home_is_complete(pieces) is True
    assert rules.home_is_complete(pieces[:-1]) is False
    locked = rules.apply_action("celebrate", pieces, "free")
    assert locked["status"] == 403 and locked["error"] == "free_mode_locked"
    assert rules.asks_for_free({"free_camera": True, "action": "place"}) is True
    assert rules.asks_for_free({"action": "place", "piece": rules.offer_for("base")}) is False


def test_legacy_steps_and_homes_map_instead_of_failing():
    assert rules.normalize_step("wall_1") == "base"
    assert rules.normalize_step("wall_2") == "step"
    assert rules.normalize_step("floor") == "roof_1"
    assert rules.normalize_step("door") == "roof_2"
    assert rules.normalize_step("roof") == "roof_3"
    assert rules.normalize_step(1) == "base"
    assert rules.normalize_step("99") == "celebrate"
    legacy = [LEGACY_OFFERS[name] for name in ("wall_1", "wall_2", "wall_3", "wall_4", "floor", "door", "roof")]
    assert rules.legacy_home_is_complete(legacy) is True
    assert rules.home_is_complete(legacy) is True
    assert rules.step_from_pieces(legacy[:1], intro_done=True) == "step"
    mapped = rules.apply_action("wall_1", [], "place", LEGACY_OFFERS["wall_1"])
    assert mapped["ok"] is True and mapped["next_step"] == "step"
    view = rules.build_view(
        step="wall_2",
        pieces=legacy[:1],
        home_id="home",
        home_title="Moon Nest",
        session_id="session",
        csrf="csrf",
        resumed=True,
    )
    assert view["step"] == "step"
    assert view["offer"]["type"] == "step"


def test_lines_cover_every_step_and_the_manifest_matches():
    script = rules.load_script()
    assert script["voice"] == "af_heart"
    assert 20 <= len(script["lines"]) <= 30
    ids = [line["id"] for line in script["lines"]]
    assert len(ids) == len(set(ids))
    manifest = json.loads((ROOT / "static/owl_builders/audio/manifest.json").read_text(encoding="utf-8"))
    assert manifest == rules.build_manifest()
    assert manifest["voice"] == "af_heart"
    assert manifest["cache_seconds"] == 2592000
    audio = ROOT / "static/owl_builders/audio"
    for line in script["lines"]:
        opus = (audio / (line["id"] + ".opus")).read_bytes()
        mp3 = (audio / (line["id"] + ".mp3")).read_bytes()
        assert opus[:4] == b"OggS" and len(opus) > 200
        assert (mp3[:3] == b"ID3" or mp3[0] == 0xFF) and len(mp3) > 200
        assert line["text"] == manifest["clips"][line["id"]]["text"]
        assert line["text"]
    for step in rules.STEPS:
        if step == "notched_wall":
            assert manifest["steps"][step]["prompt"] is None
        else:
            assert manifest["steps"][step]["prompt"]
    for key in ("wrong_spot", "off_grid", "overlap", "unoffered", "not_closed", "out_of_order", "try_again", "wrong_size"):
        assert key in manifest["hints"]
    playlist = rules.success_playlist("base", "step")
    assert playlist[0] == "wall1_02" and "wall2_01" in playlist
