#!/usr/bin/env python3
"""Build Level 1 stage plates from Mahadev's single-story target image.

Visible glass is cut from that target: roof slab, front wall, right wall,
left wall, door, base, and steps. The back wall is hidden in the target, so
that stage uses the right-wall glass warped onto the rear face. The golden
owl is not drawn here; the game renders static/owl_builders/assets/golden-owl.glb.
The title band is removed because the game draws its own stage labels.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
TARGET_CANDIDATES = (
    Path("/cursor/stores/self/references/level-1-single-story-target.jpg"),
    ROOT / "tools" / "owl_builders" / "level-1-single-story-target.jpg",
)
OUT = ROOT / "static" / "owl_builders" / "art"

# Target-image coordinates, 1152 x 864.
ROOF = [(258, 302), (546, 232), (926, 296), (640, 424)]
FRONT = [(300, 346), (640, 406), (638, 612), (302, 534)]
RIGHT = [(642, 406), (916, 336), (908, 532), (640, 612)]
LEFT = [(268, 318), (304, 346), (306, 536), (270, 508)]
BACK = [(318, 328), (888, 322), (862, 498), (338, 508)]
DOOR = [(430, 416), (508, 428), (504, 550), (426, 538)]
# Pavilion only: roof and walls. The base, landing, and steps stay outside.
HOUSE = [
    (254, 300),
    (546, 228),
    (930, 292),
    (926, 424),
    (912, 536),
    (640, 620),
    (284, 542),
    (254, 328),
]
# Upper glass tier under the walls, used only to rebuild the empty base.
PLATFORM_TOP = [(268, 508), (560, 448), (948, 500), (636, 616)]


def target_path():
    for path in TARGET_CANDIDATES:
        if path.is_file():
            return path
    raise SystemExit("Level 1 target image is missing")


def load_target():
    image = Image.open(target_path()).convert("RGB")
    arr = np.array(image)
    # Clear "Owl Builders" / "Level 1" and keep the navy sky.
    for y in range(18, 176):
        left = arr[y, 40].astype(np.int16)
        right = arr[y, 1110].astype(np.int16)
        for x in range(300, 860):
            t = (x - 300) / 560
            arr[y, x] = (left * (1 - t) + right * t).astype(np.uint8)
    for x, y in ((360, 48), (790, 62), (430, 118), (710, 132), (520, 88), (610, 70)):
        arr[y, x] = (214, 226, 245)
        if x + 1 < arr.shape[1]:
            arr[y, x + 1] = (168, 190, 220)
    return Image.fromarray(arr)


def polygon_mask(size, points, blur=0.6, grow=0):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    if grow:
        mask = mask.filter(ImageFilter.MaxFilter(grow * 2 + 1))
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


def cut_layer(source, points):
    layer = source.convert("RGBA")
    layer.putalpha(polygon_mask(source.size, points))
    return layer


def paste_layer(base, layer, alpha=255):
    if alpha < 255:
        faded = layer.copy()
        faded.putalpha(faded.getchannel("A").point(lambda value: int(value * alpha / 255)))
        layer = faded
    out = base.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def sky_fill(arr, mask):
    """Replace a masked pavilion with the navy sky beside it.

    The glass edges glow, so the fill walks outward until it reaches dark sky
    instead of copying the bright rim back across the hole.
    """
    clean = arr.copy()
    height, width = mask.shape
    lum = clean.astype(np.int16).sum(axis=2)

    def dark_sample(y, x, step):
        while 0 <= x < width and (mask[y, x] or lum[y, x] > 150):
            x += step
        if x < 0 or x >= width:
            return clean[y, 36]
        return clean[y, x]

    for y in range(height):
        row = mask[y] > 0
        if not row.any():
            continue
        xs = np.where(row)[0]
        left = dark_sample(y, xs[0] - 1, -1)
        right = dark_sample(y, xs[-1] + 1, 1)
        span = max(1, xs[-1] - xs[0])
        t = ((xs - xs[0]) / span)[:, None]
        arr[y, xs] = (left * (1 - t) + right * t).astype(np.uint8)
    return arr


def empty_base(complete):
    """Keep the target base, steps, grid, and sky. Remove the pavilion."""
    arr = np.array(complete)
    house = np.array(polygon_mask(complete.size, HOUSE, blur=0, grow=5))
    platform = np.array(polygon_mask(complete.size, PLATFORM_TOP, blur=0))
    # Keep the target platform rim, landing, and steps. Only the pavilion goes.
    landing = np.array(polygon_mask(complete.size, [(350, 528), (530, 548), (520, 600), (340, 582)], blur=0))
    house[landing > 0] = 0
    sky = house.copy()
    sky[platform > 0] = 0
    arr = sky_fill(arr, sky)

    # Rebuild the covered platform top from the glass that stays visible
    # around the walls, so the empty base keeps the target's frosted slab.
    visible = (platform > 0) & (house == 0)
    if not visible.any():
        visible = platform > 0
    sample = arr[visible]
    cool = sample[:, 2] >= sample[:, 0]
    glass = np.median(sample[cool] if cool.any() else sample, axis=0)
    # The hidden platform top should stay as dark as the visible glass sides.
    glass = glass * 0.62 + np.array([58, 96, 128]) * 0.38
    covered = (house > 0) & (platform > 0)
    shade = (0.92 + (np.arange(arr.shape[0]) - 460) / 800)[:, None]
    filled = np.clip(shade * glass, 0, 255).astype(np.uint8)
    arr[covered] = filled[np.where(covered)[0]]

    image = Image.fromarray(arr)
    # Put back every platform, step, and landing pixel the pavilion mask did not need to remove.
    keep = np.array(complete)
    outside = house == 0
    restored = np.array(image)
    restored[outside] = keep[outside]
    image = Image.fromarray(restored)
    # The wall footprint hid the platform top. Keep the target base everywhere
    # outside the walls, including the glowing tier edges.
    walls = np.array(polygon_mask(complete.size, FRONT, blur=0))
    for poly in (RIGHT, LEFT, BACK):
        walls = np.maximum(walls, np.array(polygon_mask(complete.size, poly, blur=0)))
    rows = np.arange(complete.size[1])[:, None]
    base_keep = (walls == 0) & (rows >= 470)
    restored = np.array(image)
    source = np.array(complete)
    restored[base_keep] = source[base_keep]
    return Image.fromarray(restored)


def warp_back_wall(complete):
    """The rear wall is hidden in the target. Warp the visible right-wall glass onto it."""
    right = cut_layer(complete, RIGHT)
    # Output pixels on the back face sample the visible right-wall glass.
    matrix = _perspective(BACK, RIGHT)
    warped = right.transform(
        complete.size,
        Image.Transform.PERSPECTIVE,
        matrix,
        Image.Resampling.BICUBIC,
    )
    mask = polygon_mask(complete.size, BACK)
    warped.putalpha(Image.fromarray(np.minimum(np.array(warped.getchannel("A")), np.array(mask))))
    return warped


def _perspective(dest_points, source_points):
    """PIL coefficients: a pixel in dest_points samples source_points."""
    matrix = []
    for (x, y), (u, v) in zip(dest_points, source_points):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(source_points, dtype=np.float64).reshape(8)
    return np.linalg.solve(a, b).tolist()


def open_doorway(front_wall, complete):
    """Keep the target door frame, and open the leaves until the door stage."""
    arr = np.array(complete)
    glow = arr[470, 468].astype(np.int16)
    opened = front_wall.copy()
    overlay = Image.new("RGBA", complete.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    inset = [(436, 426), (500, 436), (496, 542), (432, 532)]
    draw.polygon(inset, fill=(int(min(255, glow[0] + 28)), int(min(255, glow[1] + 8)), int(glow[2]), 235))
    opened.alpha_composite(overlay)
    return opened


def remove_roof(complete):
    """Late stages before the roof: keep the target room and lift the roof slab."""
    arr = np.array(complete)
    roof = np.array(polygon_mask(complete.size, ROOF, blur=0, grow=8))
    # Lift the roof slab. Wall faces below the slab stay from the target.
    arr = sky_fill(arr, roof)
    return Image.fromarray(arr)


def save(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    sharp = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
    sharp.save(OUT / name, optimize=True)
    image.save(Path("/tmp") / name.replace(".png", "-src.png"))
    print(name, sharp.size)


def main():
    complete = load_target()
    base = empty_base(complete)
    front = cut_layer(complete, FRONT)
    # Keep the target doorway. A flat fill lost the glass door and the glow.
    front_open = front
    right = cut_layer(complete, RIGHT)
    left = cut_layer(complete, LEFT)
    back = warp_back_wall(complete)
    door = cut_layer(complete, DOOR)
    roof = cut_layer(complete, ROOF)
    room = remove_roof(complete)

    # Rear glass goes down first so the target front wall stays in front.
    wall1 = paste_layer(base, front_open)
    wall2 = paste_layer(wall1, right)
    wall3 = paste_layer(paste_layer(base, back), front_open)
    wall3 = paste_layer(wall3, right)
    wall4 = paste_layer(wall3, left)
    wall4 = paste_layer(wall4, front_open)
    # Closed room and later stages stay on the target plate, with the roof lifted.
    closed = room
    door_set = paste_layer(closed, door)
    finished = complete

    def offer(placed, layer):
        return paste_layer(placed, layer, alpha=120)

    save(base, "level1-base.png")
    save(offer(base, front_open), "level1-wall-1.png")
    save(offer(wall1, right), "level1-wall-2.png")
    save(offer(wall2, back), "level1-wall-3.png")
    save(offer(wall3, left), "level1-wall-4.png")
    save(closed, "level1-floor.png")
    save(offer(closed, door), "level1-door.png")
    save(paste_layer(closed, roof, alpha=235), "level1-roof.png")
    save(finished, "level1-complete.png")
    complete.save("/tmp/level1-complete-src.png")
    base.save("/tmp/level1-base-src.png")
    wall1.save("/tmp/level1-wall1-src.png")
    closed.save("/tmp/level1-closed-src.png")
    door_set.save("/tmp/level1-doorset-src.png")


if __name__ == "__main__":
    main()
