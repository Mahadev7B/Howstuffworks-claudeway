#!/usr/bin/env python3
"""Draw Level 1 Moon Nest plates as 3D graphite pencil sketches.

Shape follows the finished glass Moon Nest: a wide platform, two corner
blocks, a raised deck, four walls, a front doorway, a connected staircase,
and a flat roof with an overhang. Style is a pencil drawing: paper-tone
faces, thin construction lines, darker contours, and hatching. The golden
owl file is left unchanged.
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

# Drawing paper, not a beige slab fill.
PAPER = np.array([239, 234, 222], dtype=np.float32)
PAPER_IN = np.array([214, 208, 196], dtype=np.float32)

GRAPHITE = (42, 39, 36, 235)
GRAPHITE_DARK = (24, 22, 20, 250)
GRAPHITE_MID = (70, 66, 60, 140)
GRAPHITE_LIGHT = (132, 126, 116, 70)
HATCH = (58, 54, 48, 125)
HATCH_SOFT = (86, 80, 72, 70)
HATCH_DENSE = (40, 37, 34, 155)


def S(points):
    return [(x * SCALE, y * SCALE) for x, y in points]


def night_paper(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    vignette = 1.0 - 0.14 * (
        ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    )
    grain = rng.normal(0, 1.5, size=(H, W, 1))
    paper = NIGHT.reshape(1, 1, 3) * vignette[:, :, None] + grain
    image = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    return image, rng


def poly_mask(size, pts):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.array(mask) > 0


def paper_fill(canvas, pts, rng, tone=PAPER):
    """Leave the face as drawing paper with a little tooth."""
    mask = poly_mask(canvas.size, pts)
    if not mask.any():
        return mask
    arr = np.array(canvas)
    noise = rng.normal(0, 3.2, size=mask.shape)
    fiber = rng.normal(0, 1.4, size=mask.shape)
    for c in range(3):
        channel = tone[c] + noise + fiber
        arr[:, :, c] = np.where(mask, np.clip(channel, 0, 255), arr[:, :, c])
    arr[:, :, 3] = np.where(mask, 255, arr[:, :, 3])
    canvas.paste(Image.fromarray(arr.astype(np.uint8), "RGBA"))
    return mask


def hatch(canvas, mask, angle, spacing, color, rng, length=18, gap=0.18):
    """Short graphite strokes clipped to one face."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return
    pad = 4
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    local = mask[y0:y1, x0:x1]
    height, width = local.shape
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    rad = math.radians(angle)
    dx, dy = math.cos(rad), math.sin(rad)
    nx, ny = -dy, dx
    span = int(math.hypot(width, height)) + 8
    origin = (width / 2.0, height / 2.0)
    start = -span
    while start < span:
        ox = origin[0] + nx * start
        oy = origin[1] + ny * start
        t = -span
        while t < span:
            stroke = length + float(rng.uniform(-4, 6))
            if rng.random() > gap:
                sx = ox + dx * t + float(rng.normal(0, 0.35))
                sy = oy + dy * t + float(rng.normal(0, 0.35))
                ex = ox + dx * (t + stroke) + float(rng.normal(0, 0.35))
                ey = oy + dy * (t + stroke) + float(rng.normal(0, 0.35))
                draw.line([(sx, sy), (ex, ey)], fill=color, width=1)
            t += stroke + float(rng.uniform(2.5, 6.5))
        start += spacing + float(rng.uniform(-0.5, 0.7))
    clipped = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    clipped.paste(layer, mask=Image.fromarray((local.astype(np.uint8) * 255)))
    canvas.alpha_composite(clipped, dest=(x0, y0))


def _dense(points, step=5.0):
    dense = [points[0]]
    for start, end in zip(points, points[1:]):
        dist = math.hypot(end[0] - start[0], end[1] - start[1])
        n = max(1, int(dist / step))
        for i in range(1, n + 1):
            t = i / n
            dense.append((
                start[0] + (end[0] - start[0]) * t,
                start[1] + (end[1] - start[1]) * t,
            ))
    return dense


def pencil_stroke(draw, points, rng, width=2, color=GRAPHITE, wobble=0.45):
    if len(points) < 2:
        return
    dense = _dense(points)
    shaken = [
        (x + float(rng.normal(0, wobble)), y + float(rng.normal(0, wobble)))
        for x, y in dense
    ]
    draw.line(shaken, fill=color, width=width)


def extend(a, b, amount):
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    return (a[0] - ux * amount, a[1] - uy * amount), (b[0] + ux * amount, b[1] + uy * amount)


def construction_poly(draw, pts, rng, amount=10):
    """Light layout lines that overshoot the corners."""
    ring = list(pts) + [pts[0]]
    for a, b in zip(ring, ring[1:]):
        a2, b2 = extend(a, b, amount)
        pencil_stroke(draw, [a2, b2], rng, width=1, color=GRAPHITE_LIGHT, wobble=0.25)


def contour_poly(draw, pts, rng, width=2):
    ring = list(pts) + [pts[0]]
    pencil_stroke(draw, ring, rng, width=width, color=GRAPHITE_DARK, wobble=0.38)
    pencil_stroke(draw, ring, rng, width=1, color=GRAPHITE_MID, wobble=0.55)


# Each plane gets its own stroke direction so the drawing does not read
# as one sheet of lined paper.
PLANE_HATCH = {
    "roof": -42,
    "platform": 36,
    "deck": -24,
    "front": 90,
    "right": 58,
    "left": 118,
    "side": 90,
    "riser": 90,
    "tread": 32,
    "interior": 96,
}


def sketch_face(
    canvas,
    pts,
    rng,
    shade="light",
    tone=PAPER,
    plane="platform",
    outline=True,
    construct=True,
):
    mask = paper_fill(canvas, pts, rng, tone=tone)
    angle = PLANE_HATCH.get(plane, 18)
    if plane in {"roof", "platform", "deck", "tread"}:
        # Tops stay mostly paper, with strokes that follow the plane.
        hatch(canvas, mask, angle, 14 if shade == "light" else 10, HATCH_SOFT, rng, length=14, gap=0.28)
        if shade != "light":
            hatch(canvas, mask, angle + 58, 18, HATCH_SOFT, rng, length=16, gap=0.45)
    elif plane in {"front", "tread"}:
        hatch(canvas, mask, angle, 9, HATCH, rng, length=18, gap=0.2)
    elif plane == "interior":
        hatch(canvas, mask, angle, 6, HATCH_DENSE, rng, length=14, gap=0.12)
        hatch(canvas, mask, 18, 9, HATCH, rng, length=12, gap=0.22)
    else:
        # Side walls, cheeks, and shadowed thickness.
        hatch(canvas, mask, angle, 6, HATCH_DENSE, rng, length=16, gap=0.12)
        hatch(canvas, mask, angle + 68, 8, HATCH, rng, length=12, gap=0.2)
    draw = ImageDraw.Draw(canvas, "RGBA")
    if construct:
        construction_poly(draw, pts, rng, amount=12)
    if outline:
        contour_poly(draw, pts, rng, width=2)


def prism(canvas, top, thick, rng, top_plane="platform", side_plane="side", front_plane="front"):
    bot = [(x, y + thick) for x, y in top]
    faces = []
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2.0, i))
    faces.sort(key=lambda item: item[1])
    for poly, _y, index in faces:
        # Near faces are the front thickness; the others turn away.
        plane = front_plane if index in (1, 2) else side_plane
        shade = "mid" if index in (1, 2) else "dark"
        sketch_face(canvas, poly, rng, shade=shade, plane=plane)
    sketch_face(canvas, top, rng, shade="light", plane=top_plane)


def drop_shadow(canvas, pts):
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shifted = [(x + 10, y + 14) for x, y in pts]
    ImageDraw.Draw(shadow, "RGBA").polygon(shifted, fill=(6, 10, 18, 70))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    canvas.alpha_composite(shadow)


# --- Nest geometry in 1152 x 864 stage space, traced from the glass plates ---

PLAT = [(546, 434), (985, 534), (641, 700), (160, 565)]
PLAT_THICK = 24

LEFT_BLOCK = [(236, 508), (286, 486), (348, 510), (298, 532)]
RIGHT_BLOCK = [(838, 496), (882, 476), (938, 496), (894, 516)]
BLOCK_THICK = 22

DECK = [(332, 546), (546, 456), (868, 536), (638, 628)]
DECK_THICK = 16

WALL_RISE = 176
WALL_L = (DECK[0][0], DECK[0][1] - WALL_RISE)
WALL_B = (DECK[1][0], DECK[1][1] - WALL_RISE)
WALL_R = (DECK[2][0], DECK[2][1] - WALL_RISE)
WALL_F = (DECK[3][0], DECK[3][1] - WALL_RISE)

FRONT = [WALL_L, WALL_F, DECK[3], DECK[0]]
RIGHT = [WALL_F, WALL_R, DECK[2], DECK[3]]
LEFT = [WALL_B, WALL_L, DECK[0], DECK[1]]
BACK = [WALL_B, WALL_R, DECK[2], DECK[1]]

# Door opening on the front wall. The sill is the back edge of the top step.
DOOR = [(404, 408), (500, 430), (498, 572), (400, 562)]
# The opening reaches the sill so the front wall does not show as a lighter patch.
DOOR_IN = [(416, 422), (488, 440), (487, 570), (413, 560)]

ROOF = [
    (WALL_L[0] - 22, WALL_L[1] - 8),
    (WALL_B[0], WALL_B[1] - 18),
    (WALL_R[0] + 22, WALL_R[1] - 8),
    (WALL_F[0], WALL_F[1] + 10),
]
ROOF_THICK = 14

# Five chunky steps, the accepted connected staircase. index 0 is the bottom.
# The top tread's back edge is the sill, so the jambs land on that step.
# Rise and run stay large enough that each riser stays visible.
STAIR_RISE = 20


def _stair_step(index):
    """Tread corners. 0 is the bottom step. The top step meets the door sill."""
    down = 4 - index
    left = 392 - down * 5
    front = 580 + down * 16
    return [
        (left + 8, front - 18),
        (left + 106, front - 8),
        (left + 118, front + 8),
        (left + 18, front - 2),
    ]


STAIR_TREADS = [_stair_step(i) for i in range(5)]


def draw_platform(canvas, rng):
    drop_shadow(canvas, S(PLAT))
    prism(
        canvas,
        S(PLAT),
        PLAT_THICK * SCALE,
        rng,
        top_plane="platform",
        side_plane="side",
        front_plane="front",
    )
    prism(canvas, S(LEFT_BLOCK), BLOCK_THICK * SCALE, rng, top_plane="platform")
    prism(canvas, S(RIGHT_BLOCK), BLOCK_THICK * SCALE, rng, top_plane="platform")


def draw_deck(canvas, rng):
    prism(
        canvas,
        S(DECK),
        DECK_THICK * SCALE,
        rng,
        top_plane="deck",
        side_plane="side",
        front_plane="front",
    )


def draw_stairs(canvas, rng):
    """Separate steps with visible risers, climbing to the doorway."""
    rise = STAIR_RISE * SCALE
    # Draw from the top step down so nearer steps overlap the ones behind.
    for index in range(len(STAIR_TREADS) - 1, -1, -1):
        face = S(STAIR_TREADS[index])
        low = [(x, y + rise) for x, y in face]
        sketch_face(canvas, [face[1], face[2], low[2], low[1]], rng, shade="dark", plane="side", construct=False)
        sketch_face(canvas, [face[0], face[3], low[3], low[0]], rng, shade="dark", plane="left", construct=False)
        sketch_face(
            canvas,
            [face[3], face[2], low[2], low[3]],
            rng,
            shade="mid",
            plane="riser",
            construct=False,
        )
        sketch_face(canvas, face, rng, shade="light", plane="tread", construct=False)


def draw_wall(canvas, pts, rng, plane, door=False):
    sketch_face(canvas, S(pts), rng, shade="light" if plane == "front" else "dark", plane=plane)
    if door:
        draw_doorway(canvas, rng)


def draw_doorway(canvas, rng):
    """An opening cut through the front wall, with jambs and a dark room."""
    outer = S(DOOR)
    inner = S(DOOR_IN)
    sketch_face(canvas, inner, rng, shade="dark", tone=PAPER_IN, plane="interior", construct=False)
    # Jambs show the wall thickness so the hole reads as an opening.
    sketch_face(canvas, [outer[0], inner[0], inner[3], outer[3]], rng, shade="dark", plane="left", construct=False)
    sketch_face(canvas, [inner[1], outer[1], outer[2], inner[2]], rng, shade="mid", plane="right", construct=False)
    sketch_face(canvas, [outer[0], outer[1], inner[1], inner[0]], rng, shade="mid", plane="front", construct=False)
    draw = ImageDraw.Draw(canvas, "RGBA")
    construction_poly(draw, outer, rng, amount=8)
    contour_poly(draw, outer, rng, width=2)
    contour_poly(draw, inner, rng, width=2)


def draw_threshold(canvas, rng):
    """Seat the jamb feet on the top step and redraw the shared sill."""
    outer = S(DOOR)
    inner = S(DOOR_IN)
    top = S(STAIR_TREADS[-1])
    # Stairs are drawn after the doorway. Put the dark opening back down to the sill.
    sketch_face(canvas, inner, rng, shade="dark", tone=PAPER_IN, plane="interior", construct=False)
    # The top tread covers the jamb feet. Put the feet back on that tread.
    sketch_face(canvas, [outer[0], inner[0], inner[3], outer[3]], rng, shade="dark", plane="left", construct=False)
    sketch_face(canvas, [inner[1], outer[1], outer[2], inner[2]], rng, shade="mid", plane="right", construct=False)
    draw = ImageDraw.Draw(canvas, "RGBA")
    # One sill line, shared by the doorway and the top tread.
    pencil_stroke(draw, [top[0], top[1]], rng, width=2, color=GRAPHITE_DARK, wobble=0.22)
    pencil_stroke(draw, [outer[3], inner[3]], rng, width=2, color=GRAPHITE_DARK, wobble=0.22)
    pencil_stroke(draw, [inner[2], outer[2]], rng, width=2, color=GRAPHITE_DARK, wobble=0.22)
    pencil_stroke(draw, [outer[0], outer[3]], rng, width=2, color=GRAPHITE_DARK, wobble=0.22)
    pencil_stroke(draw, [outer[1], outer[2]], rng, width=2, color=GRAPHITE_DARK, wobble=0.22)
    contour_poly(draw, inner, rng, width=2)


def _clip_x(poly, x_min, x_max):
    """Clip a polygon to a vertical band so roof pieces stay on the flat roof."""
    def clip_edge(points, keep, intersect):
        if not points:
            return []
        out = []
        prev = points[-1]
        prev_in = keep(prev)
        for point in points:
            inside = keep(point)
            if inside:
                if not prev_in:
                    out.append(intersect(prev, point))
                out.append(point)
            elif prev_in:
                out.append(intersect(prev, point))
            prev, prev_in = point, inside
        return out

    def cross(a, b, x):
        if b[0] == a[0]:
            return (x, a[1])
        t = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + (b[1] - a[1]) * t)

    clipped = clip_edge(poly, lambda p: p[0] >= x_min - 0.01, lambda a, b: cross(a, b, x_min))
    return clip_edge(clipped, lambda p: p[0] <= x_max + 0.01, lambda a, b: cross(a, b, x_max))


def roof_panel(index):
    """Left, middle, or right third of the flat roof. index is 0, 1, or 2."""
    xs = [point[0] for point in ROOF]
    left, right = min(xs), max(xs)
    span = (right - left) / 3.0
    return _clip_x(ROOF, left + span * index, left + span * (index + 1))


def draw_roof_panel(canvas, rng, index):
    top = S(roof_panel(index))
    thick = ROOF_THICK * SCALE
    bot = [(x, y + thick) for x, y in top]
    faces = []
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2.0, i))
    faces.sort(key=lambda item: item[1])
    for poly, _y, face_index in faces:
        plane = "front" if face_index in (1, 2) else "side"
        sketch_face(canvas, poly, rng, shade="dark", plane=plane, construct=False)
    sketch_face(canvas, top, rng, shade="light", plane="roof")


def draw_roof(canvas, rng):
    top = S(ROOF)
    thick = ROOF_THICK * SCALE
    bot = [(x, y + thick) for x, y in top]
    faces = []
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2.0, i))
    faces.sort(key=lambda item: item[1])
    for poly, _y, index in faces:
        plane = "front" if index in (1, 2) else "side"
        sketch_face(canvas, poly, rng, shade="dark", plane=plane)
    sketch_face(canvas, top, rng, shade="light", plane="roof")
    draw = ImageDraw.Draw(canvas, "RGBA")
    contour_poly(draw, top, rng, width=2)


def draw_walls(canvas, rng, count=4):
    """Add walls in build order. The finished right wall stays solid."""
    if count >= 3:
        draw_wall(canvas, BACK, rng, "right")
    if count >= 4:
        draw_wall(canvas, LEFT, rng, "left")
    if count >= 2:
        draw_wall(canvas, RIGHT, rng, "right")
    if count >= 1:
        draw_wall(canvas, FRONT, rng, "front", door=True)


def render_empty(seed=11):
    canvas, rng = night_paper(seed)
    draw_platform(canvas, rng)
    return canvas.convert("RGB")


def render_stage(seed, *, deck=False, stairs=False, walls=0, roofs=0):
    canvas, rng = night_paper(seed)
    draw_platform(canvas, rng)
    if deck:
        draw_deck(canvas, rng)
    if walls:
        draw_walls(canvas, rng, walls)
    if stairs:
        draw_stairs(canvas, rng)
    if walls >= 1 and stairs:
        draw_threshold(canvas, rng)
    if roofs >= 3:
        draw_roof(canvas, rng)
    else:
        for index in range(roofs):
            draw_roof_panel(canvas, rng, index)
    return canvas.convert("RGB")


def render_complete(seed=20):
    return render_stage(seed, deck=True, stairs=True, walls=4, roofs=3)


def _egg_outline(cx, cy, width, height, count=56):
    """Egg outline in plate pixels. The crown is narrower than the base."""
    points = []
    for index in range(count):
        angle = -math.pi / 2 + index / count * math.tau
        along = math.sin(angle)
        taper = 0.62 + 0.38 * ((along + 1) / 2) ** 0.85
        points.append((
            (cx + math.cos(angle) * (width / 2) * taper) * SCALE,
            (cy + along * (height / 2)) * SCALE,
        ))
    return points


def draw_tiny_egg(image):
    """Pencil egg resting on the deck beside the stairs, left of the doorway."""
    canvas = image.convert("RGBA")
    rng = np.random.default_rng(11)
    cx, cy, width, height = 352, 580, 58, 76
    points = _egg_outline(cx, cy, width, height)
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow, "RGBA")
    sx, sy = cx * SCALE, (cy + height * 0.46) * SCALE
    shadow_draw.ellipse(
        (
            sx - width * 0.38 * SCALE,
            sy - 4 * SCALE,
            sx + width * 0.40 * SCALE,
            sy + 6 * SCALE,
        ),
        fill=(36, 32, 28, 80),
    )
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(1.6)))
    mask = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    paper_fill(canvas, points, rng, tone=np.array([236, 230, 216], dtype=np.float32))
    hatch(canvas, np.array(mask) > 0, -28, 8, HATCH_SOFT, rng, length=12, gap=0.32)
    draw = ImageDraw.Draw(canvas, "RGBA")
    contour_poly(draw, points, rng, width=2)
    highlight_x = (cx - width * 0.10) * SCALE
    highlight_y = (cy - height * 0.08) * SCALE
    draw.arc(
        (
            highlight_x - 6 * SCALE,
            highlight_y - 8 * SCALE,
            highlight_x + 5 * SCALE,
            highlight_y + 7 * SCALE,
        ),
        200,
        340,
        fill=(250, 246, 236, 180),
        width=2,
    )
    return canvas.convert("RGB")


def sprite_canvas(width, height):
    return Image.new("RGBA", (width, height), (0, 0, 0, 0))


def fit_sprite(canvas, size):
    bbox = canvas.getbbox()
    if not bbox:
        return Image.new("RGBA", size, (0, 0, 0, 0))
    cropped = canvas.crop(bbox)
    cropped.thumbnail((size[0] - 16, size[1] - 16), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    out.paste(cropped, ((size[0] - cropped.width) // 2, (size[1] - cropped.height) // 2), cropped)
    return out


def render_piece_base():
    canvas = sprite_canvas(520, 320)
    rng = np.random.default_rng(31)
    prism(
        canvas,
        [(70, 150), (250, 70), (460, 140), (270, 230)],
        36,
        rng,
        top_plane="deck",
        side_plane="side",
        front_plane="front",
    )
    return fit_sprite(canvas, (420, 240))


def render_piece_step():
    canvas = sprite_canvas(720, 640)
    rng = np.random.default_rng(32)
    rise = 34
    # Connected flight: each riser lands on the tread below it.
    for index in range(4, -1, -1):
        down = 4 - index
        left = 72 + down * 8
        back = 58 + down * 42
        face = [
            (left, back),
            (left + 228, back + 18),
            (left + 266, back + 54),
            (left + 36, back + 36),
        ]
        low = [(x, y + rise) for x, y in face]
        sketch_face(canvas, [face[1], face[2], low[2], low[1]], rng, shade="dark", plane="side", construct=False)
        sketch_face(canvas, [face[0], face[3], low[3], low[0]], rng, shade="dark", plane="left", construct=False)
        sketch_face(canvas, [face[3], face[2], low[2], low[3]], rng, shade="mid", plane="riser", construct=False)
        sketch_face(canvas, face, rng, shade="light", plane="tread", construct=False)
    return fit_sprite(canvas, (360, 280))


def render_piece_wall():
    canvas = sprite_canvas(420, 520)
    rng = np.random.default_rng(33)
    front = [(70, 90), (250, 130), (246, 430), (66, 390)]
    side = [(250, 130), (340, 100), (336, 400), (246, 430)]
    top = [(70, 90), (160, 60), (340, 100), (250, 130)]
    sketch_face(canvas, side, rng, shade="dark", plane="right")
    sketch_face(canvas, front, rng, shade="light", plane="front")
    sketch_face(canvas, top, rng, shade="light", plane="roof", construct=False)
    # Bite out of the right edge, matching the nest wall.
    notch = [(292, 236), (342, 220), (338, 352), (288, 368)]
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.polygon(notch, fill=(0, 0, 0, 0))
    contour_poly(draw, notch, rng, width=2)
    return fit_sprite(canvas, (280, 360))


def render_piece_round():
    canvas = sprite_canvas(280, 280)
    rng = np.random.default_rng(34)
    ring = []
    for step in range(28):
        angle = step / 28 * math.tau
        ring.append((140 + math.cos(angle) * 108, 140 + math.sin(angle) * 108))
    sketch_face(canvas, ring, rng, shade="light", plane="deck")
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.ellipse((78, 70, 128, 112), fill=(248, 244, 234, 180))
    return canvas


def render_piece_roof(kind):
    """Draw the left, middle, or right roof panel so each piece matches its slot."""
    canvas = sprite_canvas(640, 360)
    rng = np.random.default_rng(40 + kind)
    panel = roof_panel(kind - 1)
    xs = [point[0] for point in panel]
    ys = [point[1] for point in panel]
    span_x = max(xs) - min(xs) or 1
    span_y = max(ys) - min(ys) or 1
    # The middle hexagon is taller than it is wide in nest space. Squash it
    # into a flat slab so it does not read as a standing wall.
    if kind == 2:
        scale_x = 460 / span_x
        scale_y = 150 / span_y
        thick = 18
    else:
        scale_x = scale_y = min(420 / span_x, 180 / span_y)
        thick = 28
    top = [
        (80 + (point[0] - min(xs)) * scale_x, 48 + (point[1] - min(ys)) * scale_y)
        for point in panel
    ]
    bot = [(x, y + thick) for x, y in top]
    faces = []
    lip = max(point[1] for point in top) - thick * 1.4
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        # The middle panel keeps only its camera-facing lip.
        if kind == 2 and (a[1] + b[1]) / 2.0 < lip:
            continue
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2.0))
    faces.sort(key=lambda item: item[1])
    for poly, _y in faces:
        sketch_face(canvas, poly, rng, shade="dark", plane="front", construct=False)
    sketch_face(canvas, top, rng, shade="light", plane="roof")
    return fit_sprite(canvas, (400, 230))


def save_plate(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(OUT / name, optimize=True)
    print(name, image.size, (OUT / name).stat().st_size)


def save_sprite(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / name, optimize=True)
    print(name, image.size, (OUT / name).stat().st_size)


def main():
    save_plate(render_empty(), "level1-empty.png")
    save_plate(render_stage(11, deck=True), "level1-foundation.png")
    save_plate(render_stage(11, deck=True, stairs=True), "level1-base.png")
    save_plate(render_stage(11, deck=True, stairs=True, walls=1), "level1-wall-1.png")
    save_plate(render_stage(11, deck=True, stairs=True, walls=2), "level1-wall-2.png")
    save_plate(render_stage(11, deck=True, stairs=True, walls=3), "level1-wall-3.png")
    walled = render_stage(11, deck=True, stairs=True, walls=4)
    save_plate(walled, "level1-wall-4.png")
    save_plate(walled, "level1-floor.png")
    save_plate(walled, "level1-door.png")
    save_plate(render_stage(11, deck=True, stairs=True, walls=4, roofs=1), "level1-roof-1.png")
    save_plate(render_stage(11, deck=True, stairs=True, walls=4, roofs=2), "level1-roof-2.png")
    complete = render_complete(11)
    save_plate(complete, "level1-roof.png")
    save_plate(draw_tiny_egg(complete), "level1-complete.png")
    save_sprite(render_piece_base(), "piece-base.png")
    save_sprite(render_piece_step(), "piece-step.png")
    save_sprite(render_piece_wall(), "piece-wall.png")
    save_sprite(render_piece_round(), "piece-round.png")
    save_sprite(render_piece_roof(1), "piece-roof-left.png")
    save_sprite(render_piece_roof(2), "piece-roof-middle.png")
    save_sprite(render_piece_roof(3), "piece-roof-right.png")
    save_sprite(render_piece_roof(2), "piece-roof.png")


if __name__ == "__main__":
    main()
