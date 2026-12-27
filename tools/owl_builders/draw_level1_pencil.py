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

GRAPHITE = (46, 43, 40, 230)
GRAPHITE_DARK = (32, 30, 28, 245)
GRAPHITE_MID = (78, 73, 66, 150)
GRAPHITE_LIGHT = (118, 112, 102, 95)
HATCH = (62, 58, 52, 118)
HATCH_SOFT = (78, 73, 66, 78)
HATCH_DENSE = (48, 45, 41, 145)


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


def face_angle(pts):
    """Hatch along the longest edge so strokes follow the plane."""
    best = 0.0
    angle = 28.0
    ring = list(pts) + [pts[0]]
    for a, b in zip(ring, ring[1:]):
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        if dist > best:
            best = dist
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return angle


def sketch_face(canvas, pts, rng, shade="light", tone=PAPER, cross=False, outline=True, construct=True):
    mask = paper_fill(canvas, pts, rng, tone=tone)
    angle = face_angle(pts)
    if shade == "light":
        hatch(canvas, mask, angle, 15, HATCH_SOFT, rng, length=24, gap=0.34)
    elif shade == "mid":
        hatch(canvas, mask, angle, 7, HATCH, rng, length=18, gap=0.14)
        if cross:
            hatch(canvas, mask, angle + 64, 10, HATCH_SOFT, rng, length=14, gap=0.26)
    else:
        hatch(canvas, mask, angle, 5, HATCH_DENSE, rng, length=16, gap=0.1)
        hatch(canvas, mask, angle + 70, 7, HATCH, rng, length=13, gap=0.16)
    draw = ImageDraw.Draw(canvas, "RGBA")
    if construct:
        construction_poly(draw, pts, rng, amount=10)
    if outline:
        contour_poly(draw, pts, rng, width=2)


def prism(canvas, top, thick, rng, top_shade="light", side_shade="mid", left_shade="dark"):
    bot = [(x, y + thick) for x, y in top]
    faces = []
    for i in range(len(top)):
        a, b = top[i], top[(i + 1) % len(top)]
        faces.append(([a, b, bot[(i + 1) % len(top)], bot[i]], (a[1] + b[1]) / 2.0, i))
    faces.sort(key=lambda item: item[1])
    for poly, _y, index in faces:
        # Nearer / left faces take more shadow so the volume reads.
        shade = left_shade if index in (0, 3) else side_shade
        sketch_face(canvas, poly, rng, shade=shade, cross=(shade != "light"))
    sketch_face(canvas, top, rng, shade=top_shade, cross=False)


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

# Door on the front wall, left of the wall centre, matching the glass nest.
DOOR = [(378, 404), (492, 430), (486, 616), (372, 590)]

ROOF = [
    (WALL_L[0] - 22, WALL_L[1] - 8),
    (WALL_B[0], WALL_B[1] - 18),
    (WALL_R[0] + 22, WALL_R[1] - 8),
    (WALL_F[0], WALL_F[1] + 10),
]
ROOF_THICK = 14

# Five separate steps. Each tread is a wide isometric slab; the flight
# walks forward and down from the deck, left of the door.
def _stair_tread(index):
    back_y = 616 + index * 22
    left = 404 - index * 18
    return [
        (left, back_y),
        (left + 128, back_y + 16),
        (left + 142, back_y + 34),
        (left + 14, back_y + 18),
    ]


STAIR_TREADS = [_stair_tread(i) for i in range(5)]


def draw_platform(canvas, rng):
    drop_shadow(canvas, S(PLAT))
    prism(
        canvas,
        S(PLAT),
        PLAT_THICK * SCALE,
        rng,
        top_shade="light",
        side_shade="mid",
        left_shade="dark",
    )
    prism(canvas, S(LEFT_BLOCK), BLOCK_THICK * SCALE, rng, top_shade="light", side_shade="mid")
    prism(canvas, S(RIGHT_BLOCK), BLOCK_THICK * SCALE, rng, top_shade="light", side_shade="mid")


def draw_deck(canvas, rng):
    prism(
        canvas,
        S(DECK),
        DECK_THICK * SCALE,
        rng,
        top_shade="light",
        side_shade="mid",
        left_shade="dark",
    )


def draw_stairs(canvas, rng):
    """A connected flight of separate steps, top tread first."""
    landing = S([(418, 604), (546, 620), (560, 636), (430, 620)])
    sketch_face(canvas, landing, rng, shade="light", construct=False)
    # Draw the top step first so each lower tread sits in front of it.
    for index, tread in enumerate(STAIR_TREADS):
        top = S(tread)
        thick = 12 * SCALE
        bot = [(x, y + thick) for x, y in top]
        # Right cheek, then the front riser, then the tread.
        sketch_face(canvas, [top[1], top[2], bot[2], bot[1]], rng, shade="dark", cross=True, construct=False)
        sketch_face(canvas, [top[3], top[2], bot[2], bot[3]], rng, shade="mid", cross=True, construct=False)
        sketch_face(canvas, [top[0], top[3], bot[3], bot[0]], rng, shade="dark", cross=True, construct=False)
        sketch_face(canvas, top, rng, shade="light", construct=False)


def draw_wall(canvas, pts, rng, shade, door=False):
    sketch_face(canvas, S(pts), rng, shade=shade, cross=(shade != "light"))
    if not door:
        return
    hole = S(DOOR)
    # Interior paper, darker only by hatching, so the opening reads as a room.
    paper_fill(canvas, hole, rng, tone=PAPER_IN)
    mask = poly_mask(canvas.size, hole)
    hatch(canvas, mask, 96, 7, HATCH, rng, length=14, gap=0.18)
    hatch(canvas, mask, 18, 10, HATCH_SOFT, rng, length=12, gap=0.28)
    draw = ImageDraw.Draw(canvas, "RGBA")
    construction_poly(draw, hole, rng, amount=6)
    contour_poly(draw, hole, rng, width=2)
    inset = [
        (hole[0][0] + 8, hole[0][1] + 10),
        (hole[1][0] - 8, hole[1][1] + 10),
        (hole[2][0] - 8, hole[2][1] - 8),
        (hole[3][0] + 8, hole[3][1] - 8),
    ]
    pencil_stroke(draw, inset + [inset[0]], rng, width=1, color=GRAPHITE_MID, wobble=0.3)
    # A centre stile so the opening reads as a double door, left ajar.
    mid_top = ((inset[0][0] + inset[1][0]) / 2, (inset[0][1] + inset[1][1]) / 2)
    mid_bot = ((inset[3][0] + inset[2][0]) / 2, (inset[3][1] + inset[2][1]) / 2)
    pencil_stroke(draw, [mid_top, mid_bot], rng, width=1, color=GRAPHITE, wobble=0.28)


def draw_room(canvas, rng):
    """Furniture seated inside the doorway, drawn in the same pencil."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    floor = S([(386, 548), (478, 568), (472, 608), (380, 588)])
    sketch_face(canvas, floor, rng, shade="mid", tone=PAPER_IN, outline=True, construct=False)
    # Leaf bed / sofa, sitting on the interior floor.
    bed = S([(392, 528), (448, 540), (442, 566), (386, 554)])
    sketch_face(canvas, bed, rng, shade="mid", cross=True, construct=False)
    back = S([(392, 528), (448, 540), (446, 522), (390, 510)])
    sketch_face(canvas, back, rng, shade="light", construct=False)
    box = [404 * SCALE, 532 * SCALE, 428 * SCALE, 558 * SCALE]
    draw.ellipse(box, fill=(236, 230, 218, 255))
    pencil_stroke(
        draw,
        [
            ((box[0] + box[2]) / 2, box[1]),
            (box[2], (box[1] + box[3]) / 2),
            ((box[0] + box[2]) / 2, box[3]),
            (box[0], (box[1] + box[3]) / 2),
            ((box[0] + box[2]) / 2, box[1]),
        ],
        rng,
        width=1,
        color=GRAPHITE,
    )
    # Twig table in front of the bed.
    table = S([(448, 548), (476, 554), (472, 572), (444, 566)])
    sketch_face(canvas, table, rng, shade="light", construct=False)
    pencil_stroke(draw, S([(452, 566), (453, 590)]), rng, width=1, color=GRAPHITE)
    pencil_stroke(draw, S([(470, 570), (471, 594)]), rng, width=1, color=GRAPHITE)
    # Lantern on the inner wall beside the door.
    lamp = S([(456, 456), (478, 462), (476, 498), (454, 492)])
    sketch_face(canvas, lamp, rng, shade="light", construct=False)
    pencil_stroke(draw, S([(462, 456), (468, 444), (476, 458)]), rng, width=1, color=GRAPHITE)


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
        shade = "dark" if index in (0, 3) else "mid"
        sketch_face(canvas, poly, rng, shade=shade, cross=True)
    sketch_face(canvas, top, rng, shade="light")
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
    draw_stairs(canvas, rng)
    draw_wall(canvas, BACK, rng, "mid")
    draw_wall(canvas, LEFT, rng, "dark")
    draw_wall(canvas, RIGHT, rng, "mid")
    draw_wall(canvas, FRONT, rng, "light", door=True)
    draw_room(canvas, rng)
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
