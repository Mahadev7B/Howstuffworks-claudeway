#!/usr/bin/env python3
"""Draw Level 1 Moon Nest plates and piece sprites as 3D pencil sketches.

Geometry matches the existing isometric nest (1152 x 864 stage space, saved
at 2x). Each face is filled with graphite, hatched, and outlined with
multi-pass pencil strokes on the night background. The golden owl file is
left unchanged. This script does not read or recolor the old glass plates.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "static" / "owl_builders" / "art"
SCALE = 2
W, H = 1152 * SCALE, 864 * SCALE
NIGHT = np.array([11, 26, 46], dtype=np.float32)

INK = (236, 228, 212, 255)
INK_MID = (206, 198, 182, 230)
INK_SOFT = (168, 160, 146, 190)
GRAPHITE = (92, 88, 80)
PAPER = (176, 168, 152)


def S(points):
    return [(x * SCALE, y * SCALE) for x, y in points]


def night_paper(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    vignette = 1.0 - 0.18 * (
        ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    )
    grain = rng.normal(0, 2.4, size=(H, W, 1))
    fiber = rng.normal(0, 1.1, size=(H, W, 1))
    paper = NIGHT.reshape(1, 1, 3) * vignette[:, :, None] + grain + fiber
    image = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    return image, rng


def hatch(canvas, mask, angle, spacing, color, rng, broken=0.18):
    height, width = mask.shape
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    rad = math.radians(angle)
    dx, dy = math.cos(rad), math.sin(rad)
    nx, ny = -dy, dx
    span = int(math.hypot(width, height))
    origin = (width / 2.0, height / 2.0)
    start = -span
    while start < span:
        ox = origin[0] + nx * start
        oy = origin[1] + ny * start
        wobble = float(rng.normal(0, 1.6))
        prev = None
        segs = 28
        for i in range(segs + 1):
            t = i / segs
            x = ox - dx * span + 2 * dx * span * t + wobble + float(rng.normal(0, 0.9))
            y = oy - dy * span + 2 * dy * span * t + float(rng.normal(0, 0.9))
            if prev and rng.random() > broken:
                draw.line([prev, (x, y)], fill=color, width=1)
            prev = (x, y)
        start += spacing + float(rng.uniform(-1.6, 2.4))
    clipped = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    clipped.paste(layer, mask=Image.fromarray((mask.astype(np.uint8) * 255)))
    canvas.alpha_composite(clipped)


def poly_mask(size, pts):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    return np.array(mask) > 0


def stroke(draw, points, rng, width=3, color=INK, passes=5, jitter=2.8):
    if len(points) < 2:
        return
    dense = [points[0]]
    for start, end in zip(points, points[1:]):
        dist = math.hypot(end[0] - start[0], end[1] - start[1])
        steps = max(1, int(dist / 4))
        for i in range(1, steps + 1):
            t = i / steps
            dense.append((
                start[0] + (end[0] - start[0]) * t,
                start[1] + (end[1] - start[1]) * t,
            ))
    for pass_i in range(passes):
        shaken = []
        drift = float(rng.normal(0, jitter * 0.35))
        for x, y in dense:
            shaken.append((
                x + drift + float(rng.normal(0, jitter * (0.55 + 0.28 * pass_i))),
                y + drift * 0.4 + float(rng.normal(0, jitter * (0.55 + 0.28 * pass_i))),
            ))
        alpha = max(60, color[3] - 26 * pass_i)
        draw.line(
            shaken,
            fill=(color[0], color[1], color[2], alpha),
            width=max(1, width + (1 if pass_i == 0 else 0) - (1 if pass_i > 2 else 0)),
        )


def shade_face(canvas, pts, wash, angle, rng, hatch_color, spacing=10, outline=True):
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.polygon(pts, fill=wash)
    mask = poly_mask(canvas.size, pts)
    hatch(canvas, mask, angle, spacing + 2, hatch_color, rng, broken=0.24)
    hatch(canvas, mask, angle + 88, spacing + 8, (hatch_color[0], hatch_color[1], hatch_color[2], max(40, hatch_color[3] - 40)), rng, broken=0.34)
    if outline:
        jitter = 1.2 if canvas.size[0] < 800 else 2.6
        width = 3 if canvas.size[0] < 800 else 4
        stroke(ImageDraw.Draw(canvas, "RGBA"), list(pts) + [pts[0]], rng, width=width, passes=5, jitter=jitter)


def prism(canvas, top, thick, rng, top_wash, side_wash, left_wash=None):
    bot = [(x, y + thick) for x, y in top]
    faces = []
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2, i))
    faces.sort(key=lambda item: item[1])
    for poly, _y, index in faces:
        wash = left_wash if left_wash and index in (0, 3) else side_wash
        shade_face(canvas, poly, wash, 58 if index % 2 else 118, rng, (118, 112, 102, 120), spacing=9)
    shade_face(canvas, top, top_wash, 28, rng, (128, 122, 110, 110), spacing=11)


def drop_shadow(canvas, pts, rng):
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shifted = [(x + 10, y + 16) for x, y in pts]
    ImageDraw.Draw(shadow, "RGBA").polygon(shifted, fill=(4, 10, 20, 70))
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    canvas.alpha_composite(shadow)


# --- Nest geometry in 1152 x 864 stage space ---------------------------------

PLAT_TOP = [(546, 434), (1028, 556), (641, 726), (158, 567)]
PLAT_THICK = 22
PLAT_LIP = [(168, 572), (1020, 562), (648, 742), (150, 586)]
DECK = [(326, 556), (544, 440), (884, 552), (636, 649)]
DECK_THICK = 20
LEFT_BLOCK = [(226, 512), (278, 490), (348, 514), (296, 536)]
RIGHT_BLOCK = [(852, 502), (894, 482), (956, 500), (914, 520)]
BLOCK_THICK = 26

STAIRS = [
    [(352, 592), (468, 600), (490, 614), (372, 606)],
    [(332, 620), (456, 628), (480, 644), (354, 636)],
    [(312, 650), (444, 658), (468, 674), (334, 666)],
    [(292, 680), (430, 688), (454, 704), (314, 696)],
]
STAIR_LANDING = [(261, 689), (420, 708), (470, 678), (318, 662)]

FRONT = [(296, 338), (640, 400), (638, 612), (300, 534)]
RIGHT = [(642, 400), (918, 330), (910, 532), (640, 612)]
LEFT = [(264, 312), (302, 338), (304, 536), (266, 508)]
BACK = [(314, 322), (892, 316), (864, 498), (334, 508)]
DOOR = [(430, 416), (508, 428), (504, 550), (426, 538)]
ROOF = [(258, 302), (546, 232), (926, 296), (640, 424)]
ROOF_THICK = 16


def draw_platform(canvas, rng):
    drop_shadow(canvas, S(PLAT_TOP), rng)
    shade_face(
        canvas,
        S(PLAT_LIP),
        (128, 122, 110, 230),
        32,
        rng,
        (110, 104, 94, 100),
        spacing=12,
    )
    prism(
        canvas,
        S(PLAT_TOP),
        PLAT_THICK * SCALE,
        rng,
        top_wash=(168, 160, 144, 235),
        side_wash=(118, 112, 102, 240),
        left_wash=(104, 98, 90, 240),
    )
    prism(
        canvas,
        S(LEFT_BLOCK),
        BLOCK_THICK * SCALE,
        rng,
        top_wash=(186, 178, 160, 240),
        side_wash=(124, 118, 106, 240),
    )
    prism(
        canvas,
        S(RIGHT_BLOCK),
        BLOCK_THICK * SCALE,
        rng,
        top_wash=(186, 178, 160, 240),
        side_wash=(124, 118, 106, 240),
    )
    # Light construction ticks along the deck, like a builder's sketch.
    draw = ImageDraw.Draw(canvas, "RGBA")
    stroke(draw, S([(210, 560), (546, 448), (980, 548)]), rng, width=1, color=INK_SOFT, passes=2, jitter=0.8)


def draw_deck(canvas, rng):
    prism(
        canvas,
        S(DECK),
        DECK_THICK * SCALE,
        rng,
        top_wash=(196, 188, 170, 245),
        side_wash=(132, 124, 112, 245),
        left_wash=(116, 110, 100, 245),
    )


def draw_stairs(canvas, rng):
    shade_face(
        canvas,
        S(STAIR_LANDING),
        (150, 142, 128, 230),
        24,
        rng,
        (120, 114, 104, 110),
        spacing=10,
    )
    for tread in STAIRS:
        prism(
            canvas,
            S(tread),
            14 * SCALE,
            rng,
            top_wash=(188, 180, 162, 245),
            side_wash=(126, 118, 106, 245),
        )


def draw_wall(canvas, pts, rng, wash, door=False):
    shade_face(canvas, S(pts), wash, 102, rng, (130, 124, 112, 95), spacing=12)
    if door:
        hole = S(DOOR)
        # Warm doorway, still graphite-and-paper rather than glass blue.
        shade_face(canvas, hole, (214, 196, 160, 230), 90, rng, (150, 132, 100, 90), spacing=8)
        stroke(ImageDraw.Draw(canvas, "RGBA"), hole + [hole[0]], rng, width=3, passes=4, jitter=1.1)
        inner = [(x + 8, y + 10) for x, y in hole]
        stroke(ImageDraw.Draw(canvas, "RGBA"), inner + [inner[0]], rng, width=1, color=INK_SOFT, passes=2, jitter=0.7)


def draw_furniture(canvas, rng):
    draw = ImageDraw.Draw(canvas, "RGBA")
    # Leaf bed
    bed = S([(470, 455), (545, 438), (575, 458), (500, 476)])
    shade_face(canvas, bed, (168, 158, 132, 220), 20, rng, (120, 110, 90, 110), spacing=7)
    # Twig table
    table = S([(560, 470), (620, 456), (648, 472), (588, 486)])
    shade_face(canvas, table, (160, 140, 108, 220), 18, rng, (118, 100, 78, 110), spacing=7)
    legs = [S([(572, 486), (574, 512)]), S([(628, 472), (630, 500)]), S([(640, 478), (642, 504)])]
    for leg in legs:
        stroke(draw, leg, rng, width=2, color=INK_MID, passes=3, jitter=0.8)
    # Lantern
    lamp = S([(600, 500), (628, 494), (632, 528), (604, 534)])
    shade_face(canvas, lamp, (186, 164, 112, 210), 80, rng, (140, 120, 80, 90), spacing=6)
    stroke(draw, S([(608, 494), (616, 482), (626, 494)]), rng, width=2, color=INK_MID, passes=3)


def draw_egg(canvas, rng):
    draw = ImageDraw.Draw(canvas, "RGBA")
    box = [518 * SCALE, 500 * SCALE, 544 * SCALE, 534 * SCALE]
    draw.ellipse(box, fill=(220, 214, 198, 235))
    hatch(canvas, poly_mask(canvas.size, [
        (box[0], (box[1] + box[3]) / 2),
        ((box[0] + box[2]) / 2, box[1]),
        (box[2], (box[1] + box[3]) / 2),
        ((box[0] + box[2]) / 2, box[3]),
    ]), 40, 6, (150, 144, 130, 90), rng)
    stroke(
        draw,
        [
            ((box[0] + box[2]) / 2, box[1]),
            (box[2], (box[1] + box[3]) / 2),
            ((box[0] + box[2]) / 2, box[3]),
            (box[0], (box[1] + box[3]) / 2),
            ((box[0] + box[2]) / 2, box[1]),
        ],
        rng,
        width=2,
        passes=3,
        jitter=0.9,
    )


def _clip_half(poly, origin, axis, keep_positive):
    if not poly:
        return []
    out = []
    prev = poly[-1]
    prev_side = (prev[0] - origin[0]) * axis[0] + (prev[1] - origin[1]) * axis[1]
    prev_in = prev_side >= 0 if keep_positive else prev_side <= 0
    for cur in poly:
        side = (cur[0] - origin[0]) * axis[0] + (cur[1] - origin[1]) * axis[1]
        cur_in = side >= 0 if keep_positive else side <= 0
        if cur_in != prev_in:
            denom = prev_side - side
            t = 0 if abs(denom) < 1e-6 else prev_side / denom
            out.append((prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t))
        if cur_in:
            out.append(cur)
        prev, prev_side, prev_in = cur, side, cur_in
    return out


def roof_slice(index, count=3):
    left, _back, right, _front = ROOF
    axis = (right[0] - left[0], right[1] - left[1])
    length = math.hypot(axis[0], axis[1]) or 1.0
    unit = (axis[0] / length, axis[1] / length)
    t0 = index / count
    t1 = (index + 1) / count
    start = (left[0] + axis[0] * t0, left[1] + axis[1] * t0)
    end = (left[0] + axis[0] * t1, left[1] + axis[1] * t1)
    poly = list(ROOF)
    poly = _clip_half(poly, start, unit, True)
    poly = _clip_half(poly, end, unit, False)
    return poly or list(ROOF)


def draw_roof_panel(canvas, index, rng):
    prism(
        canvas,
        S(roof_slice(index)),
        ROOF_THICK * SCALE,
        rng,
        top_wash=(190, 182, 164, 168),
        side_wash=(128, 120, 108, 190),
    )


def render_stage(stage, seed):
    canvas, rng = night_paper(seed)
    draw_platform(canvas, rng)
    if stage in {"foundation", "base", "wall-1", "wall-2", "wall-3", "wall-4", "roof-1", "roof-2", "complete"}:
        draw_deck(canvas, rng)
    if stage in {"base", "wall-1", "wall-2", "wall-3", "wall-4", "roof-1", "roof-2", "complete"}:
        draw_stairs(canvas, rng)
    walls = {
        "wall-1": ["front"],
        "wall-2": ["front", "right"],
        "wall-3": ["front", "right", "left"],
        "wall-4": ["back", "left", "right", "front"],
        "roof-1": ["back", "left", "right", "front"],
        "roof-2": ["back", "left", "right", "front"],
        "complete": ["back", "left", "right", "front"],
    }.get(stage, [])
    wall_pts = {"front": FRONT, "right": RIGHT, "left": LEFT, "back": BACK}
    wall_wash = {
        "back": (150, 144, 130, 78),
        "left": (142, 136, 124, 86),
        "right": (156, 148, 134, 82),
        "front": (164, 156, 140, 80),
    }
    if walls:
        if "back" in walls:
            draw_wall(canvas, BACK, rng, wall_wash["back"])
        draw_furniture(canvas, rng)
        for name in ("left", "right", "front"):
            if name in walls:
                draw_wall(canvas, wall_pts[name], rng, wall_wash[name], door=(name == "front"))
    if stage in {"roof-1", "roof-2", "complete"}:
        draw_roof_panel(canvas, 0, rng)
    if stage in {"roof-2", "complete"}:
        draw_roof_panel(canvas, 1, rng)
    if stage == "complete":
        draw_roof_panel(canvas, 2, rng)
        draw_egg(canvas, rng)
    return canvas.convert("RGB")


def compress_plate(image):
    arr = np.array(image.convert("RGB"))
    night = np.array([11, 26, 46])
    diff = np.abs(arr.astype(int) - night).sum(2)
    flat = arr.copy()
    flat[diff < 16] = night
    return Image.fromarray(flat).quantize(colors=64, method=Image.Quantize.MEDIANCUT)


def sprite_base():
    rng = np.random.default_rng(41)
    img = Image.new("RGBA", (420, 240), (0, 0, 0, 0))
    prism(img, [(48, 92), (196, 36), (372, 88), (214, 156)], 42, rng,
          top_wash=(196, 188, 170, 245), side_wash=(128, 120, 108, 245))
    return img


def sprite_step():
    rng = np.random.default_rng(42)
    img = Image.new("RGBA", (360, 280), (0, 0, 0, 0))
    treads = [
        [(78, 48), (214, 28), (292, 58), (154, 82)],
        [(58, 108), (204, 86), (286, 118), (138, 144)],
        [(40, 168), (196, 144), (282, 178), (124, 206)],
    ]
    for tread in treads:
        prism(img, tread, 22, rng, top_wash=(190, 182, 164, 245), side_wash=(126, 118, 106, 245))
    return img


def sprite_wall():
    rng = np.random.default_rng(43)
    img = Image.new("RGBA", (280, 360), (0, 0, 0, 0))
    front = [(42, 78), (176, 112), (176, 312), (42, 276)]
    side = [(176, 112), (232, 88), (232, 286), (176, 312)]
    top = [(42, 78), (98, 52), (232, 88), (176, 112)]
    shade_face(img, side, (128, 120, 108, 245), 60, rng, (110, 104, 94, 130), spacing=8)
    shade_face(img, front, (168, 160, 144, 245), 102, rng, (118, 112, 102, 120), spacing=9)
    shade_face(img, top, (196, 188, 170, 245), 24, rng, (128, 122, 110, 110), spacing=8)
    door = [(108, 156), (156, 168), (156, 286), (108, 274)]
    shade_face(img, door, (214, 196, 160, 235), 90, rng, (150, 132, 100, 90), spacing=7)
    return img


def sprite_roof(shift=0):
    rng = np.random.default_rng(44 + abs(shift))
    img = Image.new("RGBA", (400, 230), (0, 0, 0, 0))
    top = [(40 + shift, 86), (188 + shift, 34), (356 + shift, 82), (206 + shift, 146)]
    top = [(min(384, max(12, x)), y) for x, y in top]
    prism(img, top, 28, rng, top_wash=(192, 184, 166, 245), side_wash=(130, 122, 110, 245))
    return img


def sprite_round():
    rng = np.random.default_rng(46)
    img = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse([34, 34, 206, 206], fill=(168, 160, 144, 240))
    yy, xx = np.mgrid[0:240, 0:240]
    mask = ((xx - 120) ** 2 + (yy - 120) ** 2) <= 84 ** 2
    hatch(img, mask, 36, 9, (118, 112, 102, 140), rng)
    hatch(img, mask, 124, 14, (108, 102, 94, 90), rng, broken=0.3)
    pts = []
    for i in range(56):
        t = i / 56 * math.tau
        pts.append((
            120 + math.cos(t) * 86 + float(rng.normal(0, 0.8)),
            120 + math.sin(t) * 86 + float(rng.normal(0, 0.8)),
        ))
    stroke(draw, pts + [pts[0]], rng, width=3, passes=4, jitter=1.25)
    draw.ellipse([78, 62, 124, 104], fill=(216, 210, 196, 90))
    stroke(draw, [(52, 130), (120, 176), (192, 126)], rng, width=2, color=INK_SOFT, passes=3)
    return img


def save_plate(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    compress_plate(image).save(OUT / name, optimize=True)
    print(name, image.size, (OUT / name).stat().st_size)


def main():
    stages = {
        "level1-empty.png": ("empty", 11),
        "level1-foundation.png": ("foundation", 12),
        "level1-base.png": ("base", 13),
        "level1-wall-1.png": ("wall-1", 14),
        "level1-wall-2.png": ("wall-2", 15),
        "level1-wall-3.png": ("wall-3", 16),
        "level1-wall-4.png": ("wall-4", 17),
        "level1-roof-1.png": ("roof-1", 18),
        "level1-roof-2.png": ("roof-2", 19),
        "level1-complete.png": ("complete", 20),
    }
    rendered = {}
    for name, (stage, seed) in stages.items():
        image = render_stage(stage, seed)
        rendered[name] = image
        save_plate(image, name)
    save_plate(rendered["level1-wall-4.png"], "level1-floor.png")
    save_plate(rendered["level1-wall-4.png"], "level1-door.png")
    save_plate(rendered["level1-complete.png"], "level1-roof.png")

    sprites = {
        "piece-base.png": sprite_base(),
        "piece-step.png": sprite_step(),
        "piece-wall.png": sprite_wall(),
        "piece-round.png": sprite_round(),
        "piece-roof.png": sprite_roof(0),
        "piece-roof-left.png": sprite_roof(-10),
        "piece-roof-middle.png": sprite_roof(0),
        "piece-roof-right.png": sprite_roof(10),
    }
    for name, image in sprites.items():
        image.save(OUT / name, optimize=True)
        print(name, image.size, (OUT / name).stat().st_size)


if __name__ == "__main__":
    main()
