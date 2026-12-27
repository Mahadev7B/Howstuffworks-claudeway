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

# Door opening on the front wall, lined up with the stair landing.
DOOR = [(404, 408), (500, 430), (496, 608), (400, 586)]
DOOR_IN = [(416, 422), (488, 440), (484, 596), (412, 578)]

ROOF = [
    (WALL_L[0] - 22, WALL_L[1] - 8),
    (WALL_B[0], WALL_B[1] - 18),
    (WALL_R[0] + 22, WALL_R[1] - 8),
    (WALL_F[0], WALL_F[1] + 10),
]
ROOF_THICK = 14

# Landing sits on the deck in front of the doorway. Five separate steps
# climb from the front of the platform up to that landing.
# Five chunky steps. index 0 is the bottom, nearest the platform front.
# Each higher step moves back toward the doorway.
STAIR_RISE = 15
LANDING = [(416, 578), (510, 592), (522, 606), (428, 592)]


def _stair_step(index):
    """Tread corners. 0 is the bottom step."""
    left = 404 + index * 5
    front = 628 - index * 12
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
    sketch_face(canvas, S(LANDING), rng, shade="light", plane="deck", construct=False)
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
    # A floor receding into the opening, so the door reads as a room.
    floor = S([(418, 552), (478, 564), (484, 594), (412, 578)])
    sketch_face(canvas, floor, rng, shade="mid", tone=PAPER_IN, plane="deck", construct=False)
    # Jambs show the wall thickness so the hole reads as an opening.
    sketch_face(canvas, [outer[0], inner[0], inner[3], outer[3]], rng, shade="dark", plane="left", construct=False)
    sketch_face(canvas, [inner[1], outer[1], outer[2], inner[2]], rng, shade="mid", plane="right", construct=False)
    sketch_face(canvas, [outer[0], outer[1], inner[1], inner[0]], rng, shade="mid", plane="front", construct=False)
    sketch_face(canvas, [inner[3], inner[2], outer[2], outer[3]], rng, shade="light", plane="tread", construct=False)
    draw = ImageDraw.Draw(canvas, "RGBA")
    construction_poly(draw, outer, rng, amount=8)
    contour_poly(draw, outer, rng, width=2)
    contour_poly(draw, inner, rng, width=2)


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
    # Soft shadow under the overhang, hatched onto the wall tops.
    draw = ImageDraw.Draw(canvas, "RGBA")
    contour_poly(draw, top, rng, width=2)


def render_empty(seed=11):
    canvas, rng = night_paper(seed)
    draw_platform(canvas, rng)
    return canvas.convert("RGB")


def render_complete(seed=20):
    canvas, rng = night_paper(seed)
    draw_platform(canvas, rng)
    draw_deck(canvas, rng)
    draw_wall(canvas, BACK, rng, "right")
    draw_wall(canvas, LEFT, rng, "left")
    draw_wall(canvas, RIGHT, rng, "right")
    draw_wall(canvas, FRONT, rng, "front", door=True)
    draw_stairs(canvas, rng)
    draw_roof(canvas, rng)
    return canvas.convert("RGB")


def save_plate(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(OUT / name, optimize=True)
    print(name, image.size, (OUT / name).stat().st_size)


def main():
    save_plate(render_empty(), "level1-empty.png")
    save_plate(render_complete(), "level1-complete.png")


if __name__ == "__main__":
    main()
