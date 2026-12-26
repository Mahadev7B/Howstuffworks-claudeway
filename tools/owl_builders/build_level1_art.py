#!/usr/bin/env python3
"""Build Level 1 stage plates from Mahadev's single-story target image.

Visible glass is cut from that target: roof slab, front wall, right wall,
left wall, door, base, and steps. The back wall is hidden in the target, so
that stage uses the right-wall glass warped onto the rear face. The Level 1
owl is extracted from the Level 4 golden-owl reference into
static/owl_builders/art/level1-golden-owl.png. The shared golden-owl.glb stays
unchanged for the other levels.
The title is removed by replacing the letter pixels with the sky on the same row.
The completed plate keeps the target house. Intermediate plates reuse the
target base, steps, and glass, and only rebuild surfaces the pavilion hid.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
TARGET_CANDIDATES = (
    Path("/cursor/stores/self/references/level-1-single-story-target.jpg"),
    ROOT / "tools" / "owl_builders" / "level-1-single-story-target.jpg",
)
OUT = ROOT / "static" / "owl_builders" / "art"
OWL_TARGET_CANDIDATES = (
    Path("/cursor/stores/self/references/level-4-dream-home-golden-owl.jpg"),
    ROOT / "tools" / "owl_builders" / "level-4-dream-home-golden-owl.jpg",
)

# Target-image coordinates, 1152 x 864. Roof order: left, back, right, front.
ROOF = [(258, 302), (546, 232), (926, 296), (640, 424)]
FRONT = [(296, 338), (640, 400), (638, 612), (300, 534)]
RIGHT = [(642, 400), (918, 330), (910, 532), (640, 612)]
LEFT = [(264, 312), (302, 338), (304, 536), (266, 508)]
BACK = [(314, 322), (892, 316), (864, 498), (334, 508)]
DOOR = [(430, 416), (508, 428), (504, 550), (426, 538)]
# Pavilion only. The platform sides, landing, and steps stay outside this mask.
HOUSE = [
    (248, 292),
    (546, 220),
    (936, 286),
    (930, 424),
    (914, 530),
    (642, 612),
    (286, 534),
    (256, 336),
]
# Upper glass tier top, including the margin outside the walls.
DECK = [(228, 532), (546, 434), (958, 518), (640, 616)]
LANDING = [(348, 528), (536, 548), (528, 612), (338, 592)]
# Finished wall-top rims, taken from the target where the roof meets the walls.
WALL_TOPS = [
    [(286, 328), (642, 392), (642, 412), (286, 348)],
    [(640, 392), (924, 322), (924, 342), (640, 412)],
    [(260, 306), (304, 330), (304, 350), (260, 326)],
    [(310, 314), (896, 308), (896, 328), (310, 334)],
]
# Wall polygon plus the finished top edge, left point then right point.
WALL_RIMS = (
    (FRONT, (296, 338), (640, 400)),
    (RIGHT, (642, 400), (918, 330)),
    (LEFT, (264, 312), (302, 338)),
    (BACK, (314, 322), (892, 316)),
)

# Seamless sky fitted from the target's outer navy. Built once per run.
SKY = None


def target_path():
    for path in TARGET_CANDIDATES:
        if path.is_file():
            return path
    raise SystemExit("Level 1 target image is missing")


def polygon_mask(size, points, blur=0.6, grow=0):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    if grow:
        mask = mask.filter(ImageFilter.MaxFilter(grow * 2 + 1))
    if blur:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


def remove_title(image):
    """Paint out the title letters and leave the surrounding sky untouched."""
    src = np.array(image)
    height, width = src.shape[:2]
    lum = src.astype(np.int16).sum(axis=2)
    letters = np.zeros((height, width), dtype=bool)
    # Title sits above the roof. The roof edge begins near y=230.
    letters[48:172, 380:790] = lum[48:172, 380:790] > 108
    # JPEG glow around the letters is only a little brighter than the sky.
    glow = np.zeros((height, width), dtype=bool)
    glow[48:172, 380:790] = lum[48:172, 380:790] > 102
    near_letter = np.array(
        Image.fromarray((letters.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(11))
    ) > 0
    letters |= glow & near_letter
    mask = np.array(
        Image.fromarray((letters.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(11))
    ) > 0
    # Keep isolated stars. Letter glow is the connected bright mass.
    stars = np.zeros((height, width), dtype=bool)
    stars[40:180, 300:860] = (lum[40:180, 300:860] > 124) & ~letters[40:180, 300:860]
    # A star is only a few pixels. Drop anything that touches the letter mass.
    star_near = np.array(
        Image.fromarray((letters.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))
    ) > 0
    stars &= ~star_near
    mask &= ~stars

    out = src.astype(np.float32).copy()
    for y in range(40, 180):
        known = [x for x in range(width) if (not mask[y, x]) and lum[y, x] <= 118]
        if len(known) < 12:
            continue
        known_x = np.array(known, dtype=np.float64)
        known_c = src[y, known].astype(np.float64)
        # A quadratic follows the sky glow that sits behind the title.
        smooth = np.zeros((width, 3), dtype=np.float32)
        xs = np.arange(width, dtype=np.float64)
        for channel in range(3):
            coef = np.polyfit(known_x, known_c[:, channel], 2)
            smooth[:, channel] = np.polyval(coef, xs)
        for x in np.where(mask[y])[0]:
            donor_x = known[(int(x) * 7 + y * 13) % len(known)]
            donor = src[y, donor_x].astype(np.float32)
            donor_base = smooth[donor_x]
            out[y, x] = smooth[x] + (donor - donor_base) * 0.85
    # Feather the mask edge back into the original sky.
    soft = np.array(
        Image.fromarray((mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.1))
    ).astype(np.float32) / 255.0
    mix = soft[:, :, None]
    blended = src.astype(np.float32) * (1.0 - mix) + out * mix
    blended[~mask & (soft < 0.02)] = src[~mask & (soft < 0.02)]
    cleaned = np.clip(blended, 0, 255).astype(np.uint8)
    # A second pass removes a faint letter ghost that the first fill left behind.
    clean_lum = cleaned.astype(np.int16).sum(axis=2)
    for y in range(48, 172):
        known = [x for x in range(width) if (not mask[y, x]) and clean_lum[y, x] <= 118]
        if len(known) < 12:
            continue
        known_x = np.array(known, dtype=np.float64)
        fit = np.zeros(width, dtype=np.float32)
        xs = np.arange(width, dtype=np.float64)
        channels = []
        for channel in range(3):
            coef = np.polyfit(known_x, cleaned[y, known, channel].astype(np.float64), 2)
            channels.append(np.polyval(coef, xs))
        fit = channels[0] + channels[1] + channels[2]
        for x in range(380, 790):
            if not mask[y, x]:
                continue
            if abs(float(clean_lum[y, x]) - float(fit[x])) <= 3.5:
                continue
            donor_x = known[(x * 5 + y * 3) % len(known)]
            cleaned[y, x] = np.clip(
                np.array(channels, dtype=np.float32)[:, x]
                + (cleaned[y, donor_x].astype(np.float32) - np.array(channels, dtype=np.float32)[:, donor_x]) * 0.85,
                0,
                255,
            ).astype(np.uint8)
    return Image.fromarray(settle_title_sky(cleaned))


def settle_title_sky(cleaned):
    """Match the old title band to the sky beside it.

    Letter fill can leave the center a little brighter than the surrounding
    navy. Pull only that smooth excess back, and keep the local grain.
    """
    src = cleaned.astype(np.float32)
    height, width = src.shape[:2]
    blur = np.array(
        Image.fromarray(cleaned).filter(ImageFilter.GaussianBlur(6))
    ).astype(np.float32)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[40:184, 340:830] = 1.0
    soft = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
    ).astype(np.float32) / 255.0
    out = src.copy()
    for y in range(16, 210):
        left = np.median(src[y, 70:300], axis=0)
        right = np.median(src[y, 860:1080], axis=0)
        for x in range(width):
            amount = soft[y, x]
            if amount <= 0:
                continue
            t = float(np.clip((x - 185) / (970 - 185), 0, 1))
            expected = left * (1.0 - t) + right * t
            corrected = src[y, x] - (blur[y, x] - expected)
            out[y, x] = src[y, x] * (1.0 - amount) + corrected * amount
    img = np.clip(out, 0, 255)
    blur2 = np.array(
        Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    ).astype(np.float32)
    for y in range(44, 178):
        left = np.median(img[y, 70:300], axis=0)
        right = np.median(img[y, 860:1080], axis=0)
        for x in range(360, 810):
            t = float(np.clip((x - 185) / (970 - 185), 0, 1))
            expected = left * (1.0 - t) + right * t
            if np.abs(blur2[y, x] - expected).sum() > 1.2:
                img[y, x] = img[y, x] - (blur2[y, x] - expected) * 0.85
    # Game-size scaling still left the title band about one step brighter
    # than the sky beside it. Pull that remaining mean back with a wide feather.
    src = img.astype(np.float32)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[36:188, 330:840] = 1.0
    soft = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(22))
    ).astype(np.float32) / 255.0
    out = src.copy()
    for y in range(12, 210):
        left = np.median(src[y, 60:280], axis=0)
        right = np.median(src[y, 880:1100], axis=0)
        delta = src[y, 430:740].mean(axis=0) - (left + right) / 2.0
        for x in range(width):
            amount = soft[y, x]
            if amount:
                out[y, x] = src[y, x] - delta * amount
    # The mean match still left the top of the band a little blue and the
    # lower rows a little dark. Match each row to the sky beside it, with a
    # feather that fades out above the roof so the band edge disappears.
    src = np.clip(out, 0, 255).astype(np.float32)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[18:108, 360:820] = 1.0
    soft = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(16))
    ).astype(np.float32) / 255.0
    out = src.copy()
    for y in range(8, 130):
        left = np.median(src[y, 70:280], axis=0)
        right = np.median(src[y, 880:1080], axis=0)
        side = (left + right) / 2.0
        delta = src[y, 430:740].mean(axis=0) - side
        for x in range(width):
            amount = soft[y, x]
            if amount:
                out[y, x] = src[y, x] - delta * amount * 0.45
    return np.clip(out, 0, 255).astype(np.uint8)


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


def _sky_features(xn, yn):
    return np.stack(
        [np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn, xn ** 3, yn ** 3, xn * xn * yn, yn * yn * xn],
        axis=-1,
    )


def build_sky(reference):
    """Fit a seamless navy sky from untouched outer pixels.

    Grain is taken only from sky whose neighborhood is also sky. Blurring the
    house edge into nearby sky made the old residual strongly negative, and
    that dark rim drew the house and roof outlines.
    """
    global SKY
    src = np.array(reference).astype(np.float32)
    height, width = src.shape[:2]
    lum = src.sum(axis=2)
    local_max = np.array(
        Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    ).astype(np.float32)
    clean = (lum < 118) & (local_max < 128)
    # Include the open center sky as well as the border. Fitting only the
    # border undershoots the center glow and leaves a darker filled region.
    ys, xs = np.where(clean)
    ys, xs = ys[::4], xs[::4]
    xn = (xs.astype(np.float64) - width / 2.0) / (width / 2.0)
    yn = (ys.astype(np.float64) - height / 2.0) / (height / 2.0)
    design = _sky_features(xn, yn)
    yy, xx = np.mgrid[0:height, 0:width]
    xnf = (xx - width / 2.0) / (width / 2.0)
    ynf = (yy - height / 2.0) / (height / 2.0)
    frame = _sky_features(xnf, ynf)
    model = np.zeros_like(src)
    for channel in range(3):
        coef, *_ = np.linalg.lstsq(design, src[ys, xs, channel], rcond=None)
        model[:, :, channel] = frame @ coef

    blur = np.array(Image.fromarray(np.clip(src, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.4))).astype(
        np.float32
    )
    residual = src - blur
    # Mirror-tile a clean outer patch so the grain stays two-dimensional.
    # Copying the nearest edge pixel across a row drew horizontal bands and
    # left the house outline visible against the surrounding sky.
    patch = residual[8:168, 8:138].copy()
    patch_clean = clean[8:168, 8:138]
    if patch_clean.any():
        fill = np.median(patch[patch_clean], axis=0)
        patch[~patch_clean] = fill
    grain = np.zeros_like(residual)
    ph, pw = patch.shape[:2]
    for y in range(height):
        yy = y % (ph * 2)
        if yy >= ph:
            yy = ph * 2 - 1 - yy
        for x0 in range(0, width, pw):
            span = min(pw, width - x0)
            xx = x0 // pw
            if xx % 2 == 0:
                grain[y, x0 : x0 + span] = patch[yy, :span]
            else:
                grain[y, x0 : x0 + span] = patch[yy, pw - span : pw][:, ::-1]
    SKY = np.clip(model + grain * 0.9, 0, 255).astype(np.uint8)
    return SKY


def composite_stage_sky(image, grid_source):
    """Place the stage on the seamless sky and keep the faint floor grid."""
    if SKY is None:
        raise RuntimeError("sky model is not built")
    arr = np.array(image).astype(np.int16)
    grid_src = np.array(grid_source.convert("RGB"))
    sky = SKY.astype(np.int16)
    lum = arr.sum(axis=2)
    sky_lum = sky.sum(axis=2)
    bright = lum > 175
    near = np.array(
        Image.fromarray((bright.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(9))
    ) > 0
    # Keep platform glow only beside the platform. Above it, every sky pixel
    # is replaced so a leftover fringe cannot redraw the house outline.
    rows = np.arange(arr.shape[0])[:, None]
    glow = near & (lum > sky_lum + 16) & (rows >= 428)
    background = (lum < 165) & ~glow
    out = arr.copy()
    out[background] = sky[background]
    # Grid lines are local bright ridges on the target, not a mismatch with the fit.
    local = np.array(Image.fromarray(grid_src).filter(ImageFilter.MedianFilter(9))).astype(np.int16)
    lift = grid_src.astype(np.int16) - local
    # The removed house edge is a bright ridge on the target. Do not copy that
    # ridge back as if it were a floor-grid line.
    house = np.array(polygon_mask(grid_source.size, HOUSE, blur=0, grow=10)) > 0
    roof = np.array(polygon_mask(grid_source.size, ROOF, blur=0, grow=12)) > 0
    grid = (
        background
        & ~house
        & ~roof
        & (grid_src.astype(np.int16).sum(axis=2) < 140)
        & (lift.sum(axis=2) >= 5)
        & (lift.sum(axis=2) <= 28)
    )
    out[grid] = np.clip(sky[grid] + np.clip(lift[grid], 0, 16), 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def sky_fill(arr, mask):
    """Replace a masked region with the fitted navy sky."""
    if SKY is None:
        raise RuntimeError("sky model is not built")
    if not mask.any():
        return arr
    # Include the dark fringe just outside the cut. Those pixels are leftover
    # house edge, and leaving them draws the silhouette back in.
    grown = np.array(Image.fromarray((mask.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(5))) > 0
    lum = arr.astype(np.int16).sum(axis=2)
    sky_lum = SKY.astype(np.int16).sum(axis=2)
    fringe = grown & ~mask & (lum < 150) & (lum + 4 < sky_lum)
    arr[mask | fringe] = SKY[mask | fringe]
    return arr


def heal_sky(arr, y_limit=500):
    """Clear any remaining dark sky speck above the platform."""
    if SKY is None:
        raise RuntimeError("sky model is not built")
    lum = arr.astype(np.int16).sum(axis=2)
    sky_lum = SKY.astype(np.int16).sum(axis=2)
    dark = (lum < 150) & (lum + 3 < sky_lum)
    dark[y_limit:] = False
    arr[dark] = SKY[dark]
    return arr


def perspective(dest_points, source_points):
    """PIL coefficients: a pixel in dest_points samples source_points."""
    matrix = []
    for (x, y), (u, v) in zip(dest_points, source_points):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(source_points, dtype=np.float64).reshape(8)
    return np.linalg.solve(a, b).tolist()


def glass_deck(complete):
    """Frosted platform top, warped from the target roof glass."""
    warped = complete.convert("RGBA").transform(
        complete.size,
        Image.Transform.PERSPECTIVE,
        perspective(DECK, ROOF),
        Image.Resampling.BICUBIC,
    )
    glass = np.array(warped.convert("RGB")).astype(np.float32)
    glass = glass * 0.86 + np.array([62, 104, 138], np.float32) * 0.14
    shade = (0.96 + (np.arange(complete.size[1]) - 450) / 1400.0)[:, None, None]
    return np.clip(glass * shade, 0, 255).astype(np.uint8)


def empty_base(complete):
    """Keep the target base, steps, grid, and sky. Remove the pavilion."""
    build_sky(complete)
    source = np.array(complete)
    arr = source.copy()
    house = np.array(polygon_mask(complete.size, HOUSE, blur=0, grow=3)) > 0
    deck = np.array(polygon_mask(complete.size, DECK, blur=0, grow=0)) > 0
    landing = np.array(polygon_mask(complete.size, LANDING, blur=0, grow=2)) > 0
    house[landing] = False

    # Glow that belongs to the pavilion, and only above the platform.
    lum = source.astype(np.int16).sum(axis=2)
    touch = np.array(Image.fromarray((house.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(15))) > 0
    rows = np.arange(complete.size[1])[:, None]
    glow = touch & (lum > 118) & (rows < 530) & ~landing
    house |= glow

    sky = house & ~deck
    arr = sky_fill(arr, sky)

    glass = glass_deck(complete)
    covered = deck & house & ~landing
    arr[covered] = glass[covered]
    # Soften the join between the rebuilt top and the target rim.
    inner = np.array(polygon_mask(complete.size, DECK, blur=0, grow=0)) > 0
    shrunk = np.array(Image.fromarray((inner.astype(np.uint8) * 255)).filter(ImageFilter.MinFilter(7))) > 0
    band = covered & ~shrunk
    arr[band] = (glass[band].astype(np.float32) * 0.45 + source[band].astype(np.float32) * 0.55).astype(np.uint8)

    # Put back the target platform sides, rim, landing, steps, and sky.
    keep = ~house
    arr[keep] = source[keep]
    walls = np.zeros(house.shape, dtype=bool)
    for points in (FRONT, RIGHT, LEFT, BACK):
        walls |= np.array(polygon_mask(complete.size, points, blur=0, grow=1)) > 0
    margin = deck & ~walls & ~landing
    arr[margin] = source[margin]
    arr[landing] = source[landing]
    below = rows >= 500
    arr[below & ~house] = source[below & ~house]

    # Wall-corner stubs sit above the deck edges, including just outside the corners.
    stubs = np.zeros(house.shape, dtype=bool)
    left_edge, back, right_edge, front = DECK
    for x in range(200, 990):
        if x <= back[0]:
            t = (x - left_edge[0]) / max(1, back[0] - left_edge[0])
            y_edge = left_edge[1] + (back[1] - left_edge[1]) * t
        elif x <= right_edge[0]:
            t = (x - back[0]) / max(1, right_edge[0] - back[0])
            y_edge = back[1] + (right_edge[1] - back[1]) * t
        else:
            y_edge = right_edge[1]
        # Outside the deck corners the platform top is the side corner height.
        if x < left_edge[0]:
            y_edge = left_edge[1]
        y_cut = max(1, int(y_edge) - 2)
        # Stay below the sky. The title band and stars are not wall stubs.
        y_from = min(300, y_cut)
        column = arr[y_from:y_cut, x].astype(np.int16).sum(axis=1)
        stubs[y_from:y_cut, x] = column > 104
    # The landing glow stays. It sits in front of the deck, not above the back edges.
    stubs[landing] = False
    arr = sky_fill(arr, stubs)
    arr[landing] = source[landing]
    # Corner chips sit just above the deck edge. Keep the rim itself.
    chips = np.zeros(house.shape, dtype=bool)
    for x in list(range(200, 280)) + list(range(910, 990)):
        if x <= back[0]:
            t = (x - left_edge[0]) / max(1, back[0] - left_edge[0])
            y_edge = left_edge[1] + (back[1] - left_edge[1]) * t
        elif x <= right_edge[0]:
            t = (x - back[0]) / max(1, right_edge[0] - back[0])
            y_edge = back[1] + (right_edge[1] - back[1]) * t
        else:
            y_edge = right_edge[1]
        if x < left_edge[0]:
            y_edge = left_edge[1]
        y1 = max(1, int(y_edge) - 2)
        y0 = max(0, y1 - 18)
        chips[y0:y1, x] = arr[y0:y1, x].astype(np.int16).sum(axis=1) > 100
    arr = sky_fill(arr, chips)
    # Put the target platform corners back. Those corners sit outside the walls.
    src_lum = source.astype(np.int16).sum(axis=2)
    left_corner = np.zeros(house.shape, dtype=bool)
    left_corner[498:562, 200:260] = src_lum[498:562, 200:260] > 120
    right_corner = np.zeros(house.shape, dtype=bool)
    right_corner[498:562, 920:990] = src_lum[498:562, 920:990] > 120
    arr[left_corner] = source[left_corner]
    arr[right_corner] = source[right_corner]
    # The corner cleanup clips the platform tips. Put the target tips back,
    # and clear any stub that still stands above those tips.
    arr = restore_platform_tips(arr, source)
    arr = join_corner_gaps(arr)
    arr = cool_landing(arr, glass)
    arr = settle_landing(arr)
    arr = soften_deck_seam(arr)
    arr = heal_deck_seam(arr)
    arr = blend_base_joins(arr)
    arr = heal_base_seams(arr)
    arr = fill_rim_holes(arr)
    arr = settle_landing(arr)
    arr = blend_landing_into_deck(arr, glass)
    arr = smooth_landing_deck(arr)
    arr = heal_sky(arr)
    return Image.fromarray(arr)


def smooth_landing_deck(arr):
    """Make the deck above the steps one continuous frosted surface.

    The doorway landing left a cut-out patch. Rebuild that deck from the clean
    glass to its right, including the grain, and feather the join so the repair
    does not read as a rectangle.
    """
    height, width = arr.shape[:2]
    source = arr.astype(np.float32)
    recon = source.copy()
    lum = arr.astype(np.int16).sum(axis=2)
    mask = np.zeros((height, width), dtype=np.float32)
    for y in range(476, 548):
        xs = np.arange(620, 730)
        row = source[y, 620:730]
        row_lum = lum[y, 620:730]
        good = (row_lum > 360) & (row_lum < 540)
        if int(good.sum()) < 20:
            continue
        coefs = [np.polyfit(xs[good], row[good, channel], 1) for channel in range(3)]
        fitted_clean = np.stack([np.polyval(coefs[channel], xs) for channel in range(3)], axis=1)
        grain = (row - fitted_clean)[good]
        for x in range(332, 612):
            value = int(lum[y, x])
            if value < 300 or value >= 545:
                continue
            fitted = np.array([np.polyval(coefs[channel], x) for channel in range(3)], dtype=np.float32)
            recon[y, x] = fitted + grain[(x * 5 + y * 3) % len(grain)] * 0.85
            mask[y, x] = 1.0
    soft = np.array(
        Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(5.0))
    ).astype(np.float32) / 255.0
    soft[lum < 300] = 0
    soft[lum >= 545] = 0
    # Keep the clean deck to the right unchanged.
    soft[:, 612:] = 0
    out = np.clip(source * (1.0 - soft[:, :, None]) + recon * soft[:, :, None], 0, 255).astype(np.uint8)
    # A remaining lighter pad still reads as a rectangle under contrast.
    # Match those rows to the deck immediately beside the pad.
    matched = out.astype(np.float32)
    out_lum = out.astype(np.int16).sum(axis=2)
    pad = np.zeros(out_lum.shape, dtype=np.float32)
    for y in range(500, 546):
        ref = np.median(matched[y, 630:700], axis=0)
        for x in range(348, 575):
            value = int(out_lum[y, x])
            if value < 320 or value >= 545:
                continue
            if np.abs(matched[y, x] - ref).max() < 2.0:
                continue
            matched[y, x] = matched[y, x] * 0.2 + ref * 0.8
            pad[y, x] = 1.0
    soft_pad = np.array(
        Image.fromarray((pad * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4.5))
    ).astype(np.float32) / 255.0
    soft_pad[out_lum < 300] = 0
    soft_pad[out_lum >= 545] = 0
    soft_pad[:, 600:] = 0
    out = np.clip(out.astype(np.float32) * (1.0 - soft_pad[:, :, None]) + matched * soft_pad[:, :, None], 0, 255).astype(
        np.uint8
    )

    # Crisp glowing bevel along the front of the deck, above the steps.
    rim = np.array([214, 234, 246], dtype=np.float32)
    out_lum = out.astype(np.int16).sum(axis=2)
    for x in range(336, 560):
        column = out_lum[528:568, x]
        if column.size == 0 or int(column.max()) < 500:
            continue
        y_edge = 528 + int(np.argmax(column))
        # Step treads sit lower than the deck lip.
        if y_edge > 552:
            continue
        out[y_edge, x] = np.clip(rim, 0, 255).astype(np.uint8)
        if y_edge + 1 < height and out_lum[y_edge + 1, x] < 620:
            below = out[y_edge + 1, x].astype(np.float32)
            out[y_edge + 1, x] = np.clip(below * 0.4 + rim * 0.6, 0, 255).astype(np.uint8)
    return out


def blend_landing_into_deck(arr, glass):
    """Continue the open deck glass across the empty landing.

    Cooling the doorway glow left a flat pad. Copying the deck from the same
    column, just behind the landing, keeps the frosted grain and the raised rim.
    """
    del glass
    height, width = arr.shape[:2]
    source = arr.copy()
    lum = source.astype(np.int16).sum(axis=2)

    top = np.zeros((height, width), dtype=bool)
    for y in range(534, 592):
        for x in range(346, 530):
            if 400 <= lum[y, x] <= 500:
                top[y, x] = True

    filled = source.astype(np.float32).copy()
    for y, x in zip(*np.where(top)):
        src_y = y - 42
        if 0 <= src_y < height and 430 <= lum[src_y, x] <= 520:
            filled[y, x] = source[src_y, x]
            continue
        donor = source[y, 620:700]
        donor_lum = donor.astype(np.int16).sum(axis=1)
        good = donor[(donor_lum > 420) & (donor_lum < 510)]
        if len(good):
            filled[y, x] = np.median(good, axis=0)

    # The doorway left a pale lip. Replace it with the glass just below.
    streak = np.zeros((height, width), dtype=bool)
    streak[536:546, 328:508] = (lum[536:546, 328:508] > 500) & (lum[536:546, 328:508] < 640)
    streak[543:552, 322:350] = lum[543:552, 322:350] > 500
    for y, x in zip(*np.where(streak)):
        donor = None
        for dy in (6, 8, 10, 4, 12):
            yy = y + dy
            if yy < height and 400 <= filled[yy, x].sum() <= 520:
                donor = filled[yy, x]
                break
        if donor is not None:
            filled[y, x] = donor

    mask = top | streak
    soft = np.array(
        Image.fromarray((mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.8))
    ).astype(np.float32) / 255.0
    soft[lum >= 560] = 0
    mix = soft[:, :, None]
    out = np.clip(source.astype(np.float32) * (1.0 - mix) + filled * mix, 0, 255).astype(np.uint8)

    # Finish the pale lip that the first pass left on the landing front.
    out_lum = out.astype(np.int16).sum(axis=2)
    for y in range(540, 552):
        for x in range(328, 512):
            if out_lum[y, x] <= 528:
                continue
            donor = None
            for dy in (10, 12, 14, 8, 16):
                yy = y + dy
                if yy < height and 400 <= out[yy, x].astype(np.int16).sum() <= 520:
                    donor = out[yy, x]
                    break
            if donor is not None:
                out[y, x] = donor

    out_lum = out.astype(np.int16).sum(axis=2)
    for y in range(536, 575):
        for x in range(346, 528):
            if out_lum[y, x] < 530:
                continue
            neigh = out[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3)
            neigh_lum = neigh.astype(np.int16).sum(axis=1)
            good = neigh[(neigh_lum > 400) & (neigh_lum < 520)]
            if len(good) >= 6:
                out[y, x] = np.median(good, axis=0).astype(np.uint8)

    # Keep the left landing rim and the step treads from the cooled base.
    out[520:610, 300:348] = source[520:610, 300:348]
    out[lum >= 560] = source[lum >= 560]

    # The continued glass is still a little warmer than the deck beside it.
    matched = out.astype(np.float32).copy()
    out_lum = out.astype(np.int16).sum(axis=2)
    for y in range(532, 578):
        deck = out[y, 600:700].astype(np.float32)
        deck_lum = deck.sum(axis=1)
        good = deck[(deck_lum > 400) & (deck_lum < 530)]
        if len(good) < 6:
            continue
        ref = good.mean(axis=0)
        for x in range(348, 528):
            if 400 <= out_lum[y, x] <= 530:
                matched[y, x] = out[y, x].astype(np.float32) * 0.28 + ref * 0.72
    match_lum = matched.sum(axis=2)
    for y in range(540, 556):
        for x in range(348, 520):
            below = min(height - 1, y + 5)
            if match_lum[y, x] > match_lum[below, x] + 18 and match_lum[y, x] < 620:
                matched[y, x] = matched[y, x] * 0.35 + matched[below, x] * 0.65
    matched = np.clip(matched, 0, 255).astype(np.uint8)
    matched[520:610, 300:348] = out[520:610, 300:348]
    matched[lum >= 560] = out[lum >= 560]

    # The landing still reads as a lighter pad. Settle its glass toward the deck
    # and keep the raised rim.
    settled = matched.astype(np.float32)
    land_lum = matched.astype(np.int16).sum(axis=2)
    deck = np.median(matched[500:530, 600:700].reshape(-1, 3).astype(np.float32), axis=0)
    pulled = settled.copy()
    land_mask = np.zeros(land_lum.shape, dtype=np.float32)
    for y in range(534, 586):
        for x in range(350, 526):
            if 390 <= land_lum[y, x] <= 545:
                pulled[y, x] = settled[y, x] * 0.35 + deck * 0.65
                land_mask[y, x] = 1.0
    soft_land = np.array(
        Image.fromarray((land_mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.4))
    ).astype(np.float32) / 255.0
    mixed = settled * (1.0 - soft_land[:, :, None]) + pulled * soft_land[:, :, None]
    mixed[520:610, 300:348] = matched[520:610, 300:348]
    mixed[lum >= 560] = matched[lum >= 560]
    return np.clip(mixed, 0, 255).astype(np.uint8)


def platform_top(lum, x, y_min, y_max):
    """First glass row in a column, or None when the column is open sky."""
    bright = np.where(lum[y_min:y_max, x] > 170)[0]
    if not len(bright):
        return None
    return y_min + int(bright[0])


def restore_platform_tips(arr, source):
    """Put the target platform corners back and clear chips above them."""
    height, width = arr.shape[:2]
    lum = source.astype(np.int16).sum(axis=2)
    if lum.shape[1] != width:
        raise SystemExit("platform source size mismatch")

    def sky_pixel(y, x):
        return source[y, 48 if x < width // 2 else width - 49]

    # Left corner is visible on the target beside the wall. Wall columns start near x=288.
    for x in range(248, 292):
        y_top = platform_top(lum, x, 478, 560)
        if y_top is None or lum[478, x] > 170:
            continue
        y0 = max(0, y_top - 2)
        arr[y0:576, x] = source[y0:576, x]
        for y in range(450, y0):
            if arr[y, x].astype(np.int16).sum() > 118:
                arr[y, x] = sky_pixel(y, x)

    # Right corner rim is visible on the target to the right of the wall.
    for x in range(888, 972):
        y_top = platform_top(lum, x, 470, 560)
        if y_top is None or y_top < 476 or lum[470, x] > 170:
            continue
        y0 = max(0, y_top - 2)
        arr[y0:576, x] = source[y0:576, x]

    # Chips left by the removed walls. Keep the restored rim itself.
    base_lum = arr.astype(np.int16).sum(axis=2)
    for x in range(220, 330):
        y_top = platform_top(base_lum, x, 468, 560)
        if y_top is None:
            continue
        for y in range(450, max(450, y_top - 1)):
            if arr[y, x].astype(np.int16).sum() > 118:
                arr[y, x] = sky_pixel(y, x)
    for x in range(840, 980):
        y_top = platform_top(base_lum, x, 468, 560)
        if y_top is None:
            y_top = 520
        for y in range(450, max(450, y_top - 1)):
            if arr[y, x].astype(np.int16).sum() > 118:
                arr[y, x] = sky_pixel(y, 980)
    return arr


def _column_top(lum, x, y0, y1, thresh=150):
    bright = np.where(lum[y0:y1, x] > thresh)[0]
    if not len(bright):
        return None
    return y0 + int(bright[0])


def _deck_sample(arr, x, y):
    """Glass from the deck itself. The warped roof is sky outside the deck."""
    height, width = arr.shape[:2]
    for dy in range(8, 36):
        yy = min(height - 1, y + dy)
        xx = min(width - 1, max(0, x))
        pixel = arr[yy, xx]
        if int(pixel.astype(np.int16).sum()) > 240:
            return pixel
    for xx in range(max(0, x - 30), min(width, x + 31)):
        yy = min(height - 1, y + 16)
        pixel = arr[yy, xx]
        if int(pixel.astype(np.int16).sum()) > 240:
            return pixel
    return np.array([112, 152, 180], dtype=np.uint8)


def join_corner_gaps(arr):
    """Fill the short gap between each corner rim and the deck top."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)

    def fill_gap(x_start, x_end, sample_x):
        step = 1 if x_end > x_start else -1
        rim_y = _column_top(lum, x_start, 450, 560)
        end_y = _column_top(lum, x_end, 450, 560)
        if rim_y is None or end_y is None:
            return
        span = abs(x_end - x_start)
        for i, x in enumerate(range(x_start + step, x_end, step)):
            current = _column_top(lum, x, 450, 560)
            if current is None:
                continue
            t = (i + 1) / float(span)
            y_top = int(round(rim_y + (end_y - rim_y) * t))
            if current <= y_top + 1:
                continue
            for y in range(y_top, current):
                src_y = min(height - 1, end_y + 3 + (y - y_top))
                pixel = arr[src_y, sample_x]
                if int(pixel.astype(np.int16).sum()) < 220:
                    pixel = arr[min(height - 1, current + 4), sample_x]
                if y == y_top:
                    pixel = np.clip(pixel.astype(np.int16) + 36, 0, 255).astype(np.uint8)
                arr[y, x] = pixel
            lum[:, x] = arr[:, x].astype(np.int16).sum(axis=1)
        # Blend the filled rim into the columns on either side.
        for x in range(min(x_start, x_end), max(x_start, x_end) + 1):
            top = _column_top(lum, x, 450, 560)
            if top is None:
                continue
            for y in range(top, min(height - 1, top + 8)):
                left = arr[y, max(0, x - 2)].astype(np.float32)
                right = arr[y, min(width - 1, x + 2)].astype(np.float32)
                if left.sum() < 180 or right.sum() < 180:
                    continue
                arr[y, x] = np.clip(arr[y, x].astype(np.float32) * 0.4 + (left + right) * 0.3, 0, 255).astype(np.uint8)

    fill_gap(286, 330, 360)
    fill_gap(896, 860, 840)
    return arr


def cool_landing(arr, glass):
    """Replace the doorway glow on the empty landing with frosted glass."""
    height, width = arr.shape[:2]
    landing = np.array(polygon_mask((width, height), LANDING, blur=1.2, grow=1)) > 0
    lum = arr.astype(np.int16).sum(axis=2)
    pale = landing & (lum > 500)
    if not pale.any():
        return arr
    soft = np.array(Image.fromarray((pale.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(3.2)))
    mix = (soft.astype(np.float32) / 255.0)[:, :, None] * 0.88
    deck = np.median(arr[505:535, 580:700].reshape(-1, 3).astype(np.float32), axis=0)
    cool = deck.reshape(1, 1, 3) * 0.96 + glass.astype(np.float32) * 0.04
    arr[:] = np.clip(arr.astype(np.float32) * (1.0 - mix) + cool * mix, 0, 255).astype(np.uint8)
    # Soften leftover wall-foot lines on the landing.
    lum = arr.astype(np.int16).sum(axis=2)
    for x in range(340, 536):
        for y in range(528, 575):
            if not landing[min(height - 1, y), x]:
                continue
            left = lum[y, x - 2]
            right = lum[y, x + 2]
            if abs(int(lum[y, x]) - int(left)) > 14 and abs(int(lum[y, x]) - int(right)) > 14:
                arr[y, x] = ((arr[y, x - 2].astype(np.int16) + arr[y, x + 2].astype(np.int16)) // 2).astype(np.uint8)
                lum[y, x] = int(arr[y, x].astype(np.int16).sum())
    return arr


def heal_deck_seam(arr):
    """Replace the dark dotted line under the front-right deck rim."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    for x in range(600, 910):
        # The rim is the brightest row on the front-right edge, not the first glass pixel.
        band = lum[468:540, x]
        if band.max() < 280:
            continue
        top = 468 + int(np.argmax(band))
        glass = arr[min(height - 1, top + 8), x].astype(np.int16)
        if glass.sum() < 280:
            continue
        for y in range(top + 2, min(height - 2, top + 7)):
            left = lum[y, max(0, x - 4)]
            right = lum[y, min(width - 1, x + 4)]
            below = lum[min(height - 1, y + 3), x]
            dark = lum[y, x] + 14 < left or lum[y, x] + 14 < right or lum[y, x] + 16 < below
            if not dark:
                continue
            donor = arr[min(height - 1, top + 8), x]
            arr[y, x] = donor
            lum[y, x] = int(donor.astype(np.int16).sum())
    return arr


def settle_landing(arr):
    """Bring the empty landing down to the frosted deck and keep its rim."""
    height, width = arr.shape[:2]
    landing = np.array(polygon_mask((width, height), LANDING, blur=0, grow=0)) > 0
    inner = np.array(
        Image.fromarray((landing.astype(np.uint8) * 255)).filter(ImageFilter.MinFilter(5))
    ) > 0
    deck = np.median(arr[505:535, 580:700].reshape(-1, 3).astype(np.float32), axis=0)
    lum = arr.astype(np.int16).sum(axis=2)
    deck_lum = float(deck.sum())
    pale = inner & (lum > deck_lum + 8)
    if not pale.any():
        return arr
    soft = np.array(Image.fromarray((pale.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.6)))
    mix = (soft.astype(np.float32) / 255.0)[:, :, None] * 0.97
    # Keep a little of the landing grain so the glass does not go flat.
    target = deck.reshape(1, 1, 3) * 0.98 + arr.astype(np.float32) * 0.02
    arr[:] = np.clip(arr.astype(np.float32) * (1.0 - mix) + target * mix, 0, 255).astype(np.uint8)
    return arr


def blend_base_joins(arr):
    """Blend the restored corner glass into the rebuilt deck without moving the rim."""
    height, width = arr.shape[:2]

    def blend(x_left, x_right, y0, y1):
        span = max(1, x_right - x_left)
        for y in range(y0, y1):
            left = arr[y, x_left].astype(np.float32)
            right = arr[y, x_right].astype(np.float32)
            if left.sum() < 220 or right.sum() < 220:
                continue
            for x in range(x_left + 1, x_right):
                pixel = arr[y, x].astype(np.float32)
                if pixel.sum() < 220:
                    continue
                t = (x - x_left) / float(span)
                guide = left * (1.0 - t) + right * t
                # Keep the local glass, and only pull the seam toward the guide.
                edge = min(x - x_left, x_right - x) / float(span)
                weight = 0.72 * (1.0 - edge * 1.6)
                if weight <= 0.05:
                    continue
                arr[y, x] = np.clip(pixel * (1.0 - weight) + guide * weight, 0, 255).astype(np.uint8)

    # The vertical cut sits where the restored corner meets the rebuilt top.
    blend(268, 324, 492, 528)
    blend(860, 918, 484, 524)
    return arr


def heal_base_seams(arr):
    """Blend the vertical joins where the removed walls met the platform."""
    height, width = arr.shape[:2]

    def heal(seam, y0, y1, left_x, right_x):
        span = float(right_x - left_x)
        for y in range(y0, min(height, y1)):
            left = arr[y, left_x].astype(np.float32)
            right = arr[y, right_x].astype(np.float32)
            if left.sum() < 240 or right.sum() < 240:
                continue
            for x in range(left_x + 1, right_x):
                pixel = arr[y, x].astype(np.float32)
                if pixel.sum() < 220:
                    continue
                t = (x - left_x) / span
                guide = left * (1.0 - t) + right * t
                # Strongest on the seam, fading toward the clean columns.
                dist = abs(x - seam) / max(1.0, span / 2.0)
                weight = max(0.0, 0.88 * (1.0 - dist))
                if weight < 0.08:
                    continue
                arr[y, x] = np.clip(pixel * (1.0 - weight) + guide * weight, 0, 255).astype(np.uint8)

    # Deck top and the short side face under each wall foot.
    heal(288, 484, 540, 268, 322)
    heal(896, 472, 536, 868, 922)
    return arr


def fill_rim_holes(arr):
    """Close sky-colored gaps along the front deck edges."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    edges = (
        ((228, 532), (640, 616)),
        ((640, 616), (958, 518)),
    )
    for (x0, y0), (x1, y1) in edges:
        xa, xb = sorted((x0, x1))
        for x in range(xa, xb + 1):
            t = 0 if x1 == x0 else (x - x0) / float(x1 - x0)
            y_edge = int(round(y0 + (y1 - y0) * t))
            for y in range(max(1, y_edge - 5), min(height - 1, y_edge + 3)):
                if lum[y, x] >= 280:
                    continue
                donors = []
                for dy in (-6, -4, 4, 6):
                    yy = y + dy
                    if 0 <= yy < height and lum[yy, x] > 280:
                        donors.append(arr[yy, x])
                if not donors:
                    continue
                arr[y, x] = np.median(np.stack(donors), axis=0).astype(np.uint8)
                lum[y, x] = int(arr[y, x].astype(np.int16).sum())
    return arr


def soften_deck_seam(arr):
    """Close the dark dotted join along the front-right deck edge."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    for x in range(620, 920):
        # The rim is the brightest row near the front-right edge.
        y0, y1 = 490, 570
        band = lum[y0:y1, x]
        if band.max() < 200:
            continue
        y_edge = y0 + int(np.argmax(band))
        for y in range(max(2, y_edge - 3), min(height - 2, y_edge + 4)):
            left = lum[y, max(0, x - 3)]
            right = lum[y, min(width - 1, x + 3)]
            if lum[y, x] + 10 < left or lum[y, x] + 10 < right:
                arr[y, x] = ((arr[y, x - 3].astype(np.int16) + arr[y, x + 3].astype(np.int16)) // 2).astype(np.uint8)
                lum[y, x] = int(arr[y, x].astype(np.int16).sum())
        # Keep the rim itself continuous.
        rim_left = arr[y_edge, max(0, x - 2)].astype(np.int16)
        rim_right = arr[y_edge, min(width - 1, x + 2)].astype(np.int16)
        if lum[y_edge, x] + 12 < rim_left.sum() or lum[y_edge, x] + 12 < rim_right.sum():
            arr[y_edge, x] = ((rim_left + rim_right) // 2).astype(np.uint8)
    return arr


def warp_back_wall(complete):
    """The rear wall is hidden in the target. Warp the visible right-wall glass onto it."""
    right = cut_layer(complete, RIGHT)
    warped = right.transform(
        complete.size,
        Image.Transform.PERSPECTIVE,
        perspective(BACK, RIGHT),
        Image.Resampling.BICUBIC,
    )
    mask = polygon_mask(complete.size, BACK)
    warped.putalpha(Image.fromarray(np.minimum(np.array(warped.getchannel("A")), np.array(mask))))
    return warped


def wall_top_limit(x):
    """Image row of the finished wall top at column x, or None outside the room."""
    edges = (
        ((262, 314), (296, 340)),
        ((292, 340), (640, 408)),
        ((640, 408), (918, 328)),
        ((314, 318), (896, 312)),
    )
    limits = []
    for (x0, y0), (x1, y1) in edges:
        if x0 <= x <= x1 and x1 != x0:
            t = (x - x0) / (x1 - x0)
            limits.append(y0 + (y1 - y0) * t)
    if not limits:
        return None
    return max(limits)


def wall_rim_y(points_edge, x):
    (x0, y0), (x1, y1) = points_edge
    if x1 == x0:
        return y0
    t = (x - x0) / float(x1 - x0)
    return y0 + (y1 - y0) * t


def remove_roof(complete):
    """Lift the roof slab and leave the wall tops and the open room."""
    build_sky(complete)
    source = np.array(complete)
    arr = source.copy()
    roof = np.array(polygon_mask(complete.size, ROOF, blur=0, grow=9)) > 0
    walls = np.zeros(roof.shape, dtype=bool)
    for points in (FRONT, RIGHT, LEFT, BACK):
        walls |= np.array(polygon_mask(complete.size, points, blur=0, grow=1)) > 0
    remove = np.zeros(roof.shape, dtype=bool)
    height, width = roof.shape
    for x in range(width):
        limit = wall_top_limit(x)
        column = roof[:, x]
        if not column.any():
            continue
        if limit is None:
            remove[:, x] = column
            continue
        # Keep glass below the lowest wall top. Higher rims are restored next.
        y_keep = int(limit) - 3
        remove[:y_keep, x] = column[:y_keep]
        remove[:, x] |= column & ~walls[:, x]
    arr = sky_fill(arr, remove)
    keep = walls & ~remove
    arr[keep] = source[keep]
    arr = restore_wall_rims(arr, source)
    # The back wall is the far vertical face. Filling the opening with one
    # flat sheet reads as a glass lid, so the opening gets the wall face only.
    arr = paint_open_back_wall(arr, complete)
    arr = restore_side_walls(arr, source)
    arr = draw_open_rims(arr, source)
    arr = clear_roof_scraps(arr, source)
    arr = clear_above_open_rims(arr)
    arr = open_wall_tops(arr)
    arr = join_open_wall_corners(arr)
    arr = close_open_rear_corners(arr)
    arr = heal_sky(arr, y_limit=430)
    return Image.fromarray(arr)


def close_open_rear_corners(arr):
    """Join the open wall tops so both rear corners meet the back rim.

    Earlier rim passes left a stepped left corner, a dark notch, and a second
    shelf under the back rim. Rebuild those joins from the wall glass and keep
    one rim on each open edge.
    """
    height, width = arr.shape[:2]
    source = arr.copy()
    rim = np.array([222, 238, 248], dtype=np.float32)

    def back_y(x):
        return 317.0 + 4.0 * float(np.clip((x - 286) / float(898 - 286), 0, 1))

    def left_top(x):
        return 318.0 + (338.0 - 318.0) * ((x - 286) / 18.0)

    def right_top(x):
        return wall_rim_y(((642, 400), (898, 321)), x)

    def glass_at(x, y0):
        samples = []
        for y in range(min(height - 1, int(y0) + 18), min(height, int(y0) + 72)):
            pixel = source[y, min(width - 1, max(0, x))]
            lum = int(pixel.astype(np.int16).sum())
            if 250 < lum < 500:
                samples.append(pixel.astype(np.float32))
        if len(samples) < 4:
            return np.array([122, 160, 188], dtype=np.float32)
        return np.median(np.stack(samples), axis=0)

    # Drop the false shelf that sits a few pixels under the back rim.
    for x in range(310, 890):
        y_back = int(round(back_y(x)))
        if x <= 640:
            y_side = wall_rim_y(((296, 338), (640, 400)), x)
        else:
            y_side = right_top(x)
        for y in range(y_back + 4, max(y_back + 5, int(y_side) - 3)):
            if int(arr[y, x].astype(np.int16).sum()) < 470:
                continue
            donor = None
            for dy in (3, 4, 5, 6):
                yy = y + dy
                if yy < height and 240 < int(source[yy, x].astype(np.int16).sum()) < 460:
                    donor = source[yy, x]
                    break
            arr[y, x] = donor if donor is not None else np.clip(glass_at(x, y_back), 0, 255).astype(np.uint8)

    # Left wall rises in one slope from the front corner to the back rim.
    for x in range(278, 312):
        if x < 286:
            top = 340
        elif x <= 304:
            top = int(np.floor(left_top(x)))
        else:
            top = int(np.floor(back_y(x)))
        for y in range(300, top):
            if arr[y, x].astype(np.int16).sum() > 108:
                arr[y, x] = SKY[y, x]

    for x in range(286, 305):
        y_top = left_top(x)
        yi = int(round(y_top))
        color = glass_at(x, 340)
        for y in range(yi + 1, 348):
            shade = 1.015 - 0.006 * (y - yi)
            arr[y, x] = np.clip(color * shade, 0, 255).astype(np.uint8)
        y0 = int(np.floor(y_top))
        frac = float(y_top - y0)
        arr[y0, x] = np.clip(rim * (1.0 - 0.35 * frac) + color * (0.35 * frac), 0, 255).astype(np.uint8)
        if y0 + 1 < height:
            arr[y0 + 1, x] = np.clip(rim * 0.55 + color * 0.45, 0, 255).astype(np.uint8)

    # One back rim, starting at the left corner and ending on the right wall.
    for x in range(286, 899):
        y_top = int(round(back_y(x)))
        color = glass_at(x, y_top)
        for y in range(298, y_top):
            if arr[y, x].astype(np.int16).sum() > 108:
                arr[y, x] = SKY[y, x]
        y_front = int(round(wall_rim_y(((296, 338), (640, 400)), max(x, 296))))
        if x < 330:
            stop = y_front - 1 if x >= 296 else 346
            for y in range(y_top + 2, max(y_top + 3, stop)):
                lum = int(arr[y, x].astype(np.int16).sum())
                # Keep the bright rim. Only holes and dark notches are filled.
                if lum < 300:
                    arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        else:
            for y in range(y_top + 2, y_top + 7):
                if arr[y, x].astype(np.int16).sum() < 230:
                    arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        arr[y_top, x] = rim.astype(np.uint8)
        arr[y_top + 1, x] = np.clip(rim * 0.5 + color * 0.5, 0, 255).astype(np.uint8)

    # Redraw the left slope after the back rim. Clear only the sky above the
    # higher edge, so the back rim is not erased where the slope sits lower.
    for x in range(286, 305):
        y_slope = left_top(x)
        y_back = back_y(x)
        color = glass_at(x, 340)
        y_clear = int(np.floor(min(y_slope, y_back)))
        for y in range(300, y_clear):
            if arr[y, x].astype(np.int16).sum() > 108:
                arr[y, x] = SKY[y, x]
        # Wall glass fills the corner between the back rim and the outer slope.
        for y in range(int(round(y_back)) + 2, int(np.floor(y_slope))):
            if arr[y, x].astype(np.int16).sum() < 300:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        y0 = int(np.floor(y_slope))
        frac = float(y_slope - y0)
        arr[y0, x] = np.clip(rim * (1.0 - 0.35 * frac) + color * (0.35 * frac), 0, 255).astype(np.uint8)
        if y0 + 1 < height:
            arr[y0 + 1, x] = np.clip(rim * 0.55 + color * 0.45, 0, 255).astype(np.uint8)
        yb = int(round(y_back))
        arr[yb, x] = rim.astype(np.uint8)

    # Fill the dark notch where the left slope meets the front wall.
    for x in range(300, 322):
        color = glass_at(x, 340)
        for y in range(324, 340):
            lum = int(arr[y, x].astype(np.int16).sum())
            if lum < 320:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)

    # Right wall top continues up to the back rim, with no second shelf.
    for x in range(848, 899):
        y_side = int(round(right_top(x)))
        y_back = int(round(back_y(x)))
        y_top = min(y_side, y_back)
        color = glass_at(min(x, 888), 350)
        for y in range(298, y_top):
            if arr[y, x].astype(np.int16).sum() > 108:
                arr[y, x] = SKY[y, x]
        # Raise the rear of the side wall until its rim meets the back rim.
        for y in range(y_top + 2, min(height, y_side + 8)):
            lum = int(arr[y, x].astype(np.int16).sum())
            if lum < 250 or lum > 540:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        arr[y_top, x] = rim.astype(np.uint8)
        arr[y_top + 1, x] = np.clip(rim * 0.5 + color * 0.5, 0, 255).astype(np.uint8)
        if y_back < y_side:
            arr[y_back, x] = rim.astype(np.uint8)

    for x in range(899, 914):
        for y in range(298, 348):
            if arr[y, x].astype(np.int16).sum() > 120:
                arr[y, x] = SKY[y, x]

    # Remove leftover rim bars and dark holes inside the left corner.
    for x in range(286, 328):
        y_slope = left_top(x) if x <= 304 else 999.0
        y_back = back_y(x)
        y_front = wall_rim_y(((296, 338), (640, 400)), max(x, 296))
        color = glass_at(x, 340)
        for y in range(int(y_back) + 3, 342):
            on_slope = x <= 304 and abs(y - y_slope) <= 1.6
            on_front = x >= 296 and abs(y - y_front) <= 1.6
            if on_slope or on_front:
                continue
            lum = int(arr[y, x].astype(np.int16).sum())
            if lum > 500 or lum < 300:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)

    # A short tab left of the wall is leftover roof edge, not glass.
    for x in range(270, 286):
        for y in range(318, 350):
            if arr[y, x].astype(np.int16).sum() > 140:
                arr[y, x] = SKY[y, x]
    return arr


def join_open_wall_corners(arr):
    """Seat one crisp rim on each open wall top and close the rear corners."""
    height, width = arr.shape[:2]
    rim = np.array([220, 238, 248], dtype=np.uint8)
    glass = np.array([112, 154, 184], dtype=np.float32)
    lum = arr.astype(np.int16).sum(axis=2)

    def wall_top(x, y0, y1):
        column = lum[y0:y1, x]
        hits = np.where(column > 240)[0]
        if not len(hits):
            return None
        return y0 + int(hits[0])

    # Drop rims that float above a sky gap. The wall face starts lower.
    for x in range(286, 898):
        face = wall_top(x, 318, 360)
        if face is None:
            continue
        for y in range(300, face):
            if lum[y, x] > 160:
                arr[y, x] = SKY[y, x]
                lum[y, x] = int(SKY[y, x].astype(np.int16).sum())

    def seat(x, face):
        if face is None or face < 1:
            return
        # Raise the glass through a short gap so the rim sits on the wall.
        y = face - 1
        filled = 0
        while y > 300 and filled < 8 and arr[y, x].astype(np.int16).sum() < 200:
            arr[y, x] = np.clip(glass, 0, 255).astype(np.uint8)
            y -= 1
            filled += 1
        top = y + 1
        arr[top, x] = rim
        if top + 1 < height:
            arr[top + 1, x] = np.clip(glass * 0.35 + rim.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        lum[top, x] = int(rim.astype(np.int16).sum())

    for x in range(286, 898):
        face = wall_top(x, 318, 370)
        seat(x, face)

    # The left rear corner was filled as a block. Rebuild that join as a rim
    # on the wall, with glass only below the rim.
    for x in range(284, 322):
        if x <= 306:
            y_top = int(round(wall_rim_y(((286, 330), (306, 326)), x)))
        else:
            y_top = int(round(wall_rim_y(((306, 326), (322, 324)), x)))
        for y in range(308, y_top):
            arr[y, x] = SKY[y, x]
        arr[y_top, x] = rim
        for y in range(y_top + 1, min(height, y_top + 14)):
            if arr[y, x].astype(np.int16).sum() < 230:
                arr[y, x] = glass.astype(np.uint8)
        if y_top + 1 < height:
            arr[y_top + 1, x] = np.clip(glass * 0.35 + rim.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)

    # Clear any bright scrap still sitting in the sky above the seated rims.
    lum = arr.astype(np.int16).sum(axis=2)
    scrap = np.zeros((height, width), dtype=bool)
    for x in range(250, 930):
        face = wall_top(x, 310, 420)
        if face is None:
            scrap[280:350, x] = lum[280:350, x] > 120
            continue
        scrap[270:face, x] = lum[270:face, x] > 120
    if scrap.any():
        arr = sky_fill(arr, scrap)
    return arr


def paint_open_back_wall(arr, complete):
    """Show the rear glass wall through the open top, with no roof cap."""
    height, width = arr.shape[:2]
    source = np.array(complete)
    right = np.array(polygon_mask((width, height), RIGHT, blur=0, grow=0)) > 0
    src_lum = source.astype(np.int16).sum(axis=2)
    glass_pixels = source[right & (src_lum > 280) & (src_lum < 500)]
    if len(glass_pixels) < 20:
        glass = np.array([96, 140, 172], dtype=np.float32)
    else:
        glass = np.median(glass_pixels.astype(np.float32), axis=0)

    def near_rim(x):
        tops = []
        if 296 <= x <= 640:
            tops.append(wall_rim_y(((296, 338), (640, 400)), x))
        if 642 <= x <= 918:
            tops.append(wall_rim_y(((642, 400), (918, 330)), x))
        if 264 <= x <= 304:
            tops.append(wall_rim_y(((264, 312), (302, 338)), x))
        if not tops:
            return None
        return max(tops)

    for x in range(300, 900):
        y_near = near_rim(x)
        if y_near is None or not (314 <= x <= 892):
            continue
        t = (x - 314) / float(892 - 314)
        y_back = 322 + (316 - 322) * t
        y0 = int(round(y_back)) + 2
        y1 = int(round(y_near)) - 1
        if y1 <= y0:
            continue
        span = max(1, y1 - y0)
        for y in range(y0, y1):
            # Vertical shade so the face reads as a wall, not a flat cap.
            shade = 1.04 - 0.16 * ((y - y0) / span)
            grain = ((x * 13 + y * 7) % 5) - 2
            arr[y, x] = np.clip(glass * shade + grain, 0, 255).astype(np.uint8)
    return arr


def open_wall_tops(arr):
    """Clear the flat cap and leave crisp rims on the open wall tops."""
    height, width = arr.shape[:2]
    rim = np.array([214, 236, 248], dtype=np.float32)
    # Highest finished edge at each column: back rim, then the side and front rims.
    edges = (
        ((286, 327), (306, 326)),
        ((306, 326), (896, 330)),
        ((296, 338), (640, 400)),
        ((642, 400), (898, 330)),
        ((286, 328), (302, 338)),
    )
    sky_mask = np.zeros((height, width), dtype=bool)
    for x in range(270, 920):
        tops = []
        for start, end in edges:
            x0, x1 = start[0], end[0]
            if min(x0, x1) <= x <= max(x0, x1):
                tops.append(wall_rim_y((start, end), x))
        if not tops:
            continue
        # Sky begins above the highest wall edge. The room stays open below the back rim.
        y_sky = int(np.floor(min(tops))) - 1
        if y_sky > 0:
            sky_mask[max(0, y_sky - 40) : y_sky, x] = True
    lum = arr.astype(np.int16).sum(axis=2)
    # Only sky and leftover lid scraps above the rims. Do not eat the rim itself.
    sky_mask &= lum < 250
    if sky_mask.any():
        arr = sky_fill(arr, sky_mask)

    def stroke(x0, y0, x1, y1):
        xa, xb = sorted((x0, x1))
        for x in range(xa, xb + 1):
            y = wall_rim_y(((x0, y0), (x1, y1)), x)
            yi = int(round(y))
            if 0 <= yi < height:
                arr[yi, x] = rim.astype(np.uint8)
            if 0 <= yi + 1 < height and arr[yi + 1, x].astype(np.int16).sum() > 180:
                arr[yi + 1, x] = np.clip(arr[yi + 1, x].astype(np.float32) * 0.55 + rim * 0.45, 0, 255).astype(np.uint8)

    stroke(296, 338, 640, 400)
    stroke(642, 400, 898, 330)
    stroke(286, 327, 306, 326)
    stroke(306, 326, 896, 330)
    return arr


def restore_wall_rims(arr, source):
    """Put the visible wall-top rims back after the roof is lifted."""
    height, width = arr.shape[:2]
    src_lum = source.astype(np.int16).sum(axis=2)
    for points, start, end in WALL_RIMS:
        if points is BACK:
            continue
        wall = np.array(polygon_mask((width, height), points, blur=0, grow=3)) > 0
        x_a, x_b = sorted((start[0], end[0]))
        for x in range(max(0, x_a - 1), min(width, x_b + 2)):
            limit = wall_rim_y((start, end), min(max(x, x_a), x_b))
            y0 = max(0, int(limit) - 2)
            y1 = min(height, int(limit) + 14)
            for y in range(y0, y1):
                if wall[y, x] and src_lum[y, x] > 130:
                    arr[y, x] = source[y, x]
    return arr


def place_back_wall(arr, complete):
    """Carry the rear glass up to the rim. Leave the front walls and furniture."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    mask = np.array(polygon_mask((width, height), BACK, blur=0, grow=0)) > 0
    faces = {}
    for x in range(320, 890):
        t = (x - 314) / float(max(1, 892 - 314))
        y_top = int(round(324 + (318 - 324) * min(1.0, max(0.0, t))))
        face = None
        face_y = None
        for y in range(y_top + 6, min(height - 1, y_top + 100)):
            if mask[y, x] and lum[y, x] > 180:
                face = arr[y, x].astype(np.float32)
                face_y = y
                break
        if face is None:
            faces[x] = None
            continue
        faces[x] = (face, face_y)
    # Smooth the rear glass across neighboring columns so the fill is not streaked.
    for x in range(320, 890):
        if faces[x] is None:
            continue
        samples = [faces[k][0] for k in range(max(320, x - 4), min(890, x + 5)) if faces[k] is not None]
        face = np.mean(samples, axis=0)
        face_y = faces[x][1]
        t = (x - 314) / float(max(1, 892 - 314))
        y_top = int(round(324 + (318 - 324) * min(1.0, max(0.0, t))))
        for y in range(y_top + 3, face_y):
            if mask[y, x] and lum[y, x] < 170:
                arr[y, x] = np.clip(face, 0, 255).astype(np.uint8)
                lum[y, x] = int(arr[y, x].astype(np.int16).sum())
    return arr


def clear_roof_scraps(arr, source):
    """Remove the left roof tab and the hook past the right wall corner."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    scrap = np.zeros((height, width), dtype=bool)
    # Roof overhang sits left of the left wall and right of the right wall.
    for x in range(236, 286):
        scrap[286:340, x] = lum[286:340, x] > 108
    for x in range(286, 304):
        rim = wall_rim_y(((286, 328), (302, 338)), min(x, 302))
        scrap[286:max(286, int(rim) - 1), x] = lum[286:max(286, int(rim) - 1), x] > 108
    for x in range(314, 893):
        t = (x - 314) / float(892 - 314)
        rim = 322 + (316 - 322) * t
        scrap[286:max(286, int(rim) - 1), x] = lum[286:max(286, int(rim) - 1), x] > 120
    for x in range(900, 940):
        scrap[286:360, x] = lum[286:360, x] > 108
    # A rim drawn past the right wall is a leftover, not glass.
    for x in range(900, 930):
        scrap[300:336, x] = lum[300:336, x] > 140
    if scrap.any():
        arr = sky_fill(arr, scrap)
    return arr


def composite_back_glass(arr, complete):
    """Put the warped rear glass on the back face, which the roof hid."""
    height, width = arr.shape[:2]
    warped = np.array(warp_back_wall(complete))
    front = np.array(polygon_mask((width, height), FRONT, blur=0, grow=1)) > 0
    right = np.array(polygon_mask((width, height), RIGHT, blur=0, grow=1)) > 0
    left = np.array(polygon_mask((width, height), LEFT, blur=0, grow=0)) > 0
    back = np.array(polygon_mask((width, height), BACK, blur=0, grow=1)) > 0
    lum = arr.astype(np.int16).sum(axis=2)
    # Open sky and the flat rear band are replaced. Furniture stays in front.
    open_face = back & ~front & ~right & ~left & (warped[:, :, 3] > 40)
    rows = np.arange(height)[:, None]
    open_face &= (rows >= 312) & (rows <= 430)
    open_face &= (lum < 200) | (rows <= 400)
    arr[open_face] = warped[:, :, :3][open_face]
    return arr


def restore_side_walls(arr, source):
    """Put the left and right wall faces back, below the roof line."""
    height, width = arr.shape[:2]
    src_lum = source.astype(np.int16).sum(axis=2)
    # Left wall face starts at x=286. Columns to the left are roof overhang.
    for x in range(286, 308):
        rim = wall_rim_y(((286, 328), (302, 338)), min(x, 302))
        y0 = int(round(rim))
        for y in range(max(0, y0), min(height, 530)):
            if src_lum[y, x] > 150:
                arr[y, x] = source[y, x]
    # Right wall face ends near x=898. Columns past that are roof overhang.
    for x in range(860, 900):
        rim = wall_rim_y(((642, 400), (898, 332)), min(max(x, 642), 898))
        y0 = int(round(rim)) - 2
        for y in range(max(0, y0), min(height, 540)):
            if src_lum[y, x] > 150:
                arr[y, x] = source[y, x]
    return arr


def draw_open_rims(arr, source):
    """Seat a finished glass rim on each open wall top."""
    height, width = arr.shape[:2]
    rim = np.array([214, 236, 248], dtype=np.float32)
    face = np.array([132, 168, 196], dtype=np.float32)

    def stroke(x0, y0, x1, y1, x_a, x_b, thickness=3):
        for x in range(x_a, x_b + 1):
            y = wall_rim_y(((x0, y0), (x1, y1)), x)
            y0i = int(np.floor(y))
            frac = y - y0i
            for dy in range(thickness + 1):
                yy = y0i + dy
                if not (0 <= yy < height):
                    continue
                # Split the bright edge across the two rows the slope passes through.
                if dy == 0:
                    weight = 0.9 * (1.0 - frac)
                elif dy == 1:
                    weight = 0.78
                elif dy == thickness:
                    weight = 0.28 * frac + 0.12
                else:
                    weight = 0.42
                color = rim if dy <= 1 else face
                arr[yy, x] = np.clip(
                    arr[yy, x].astype(np.float32) * (1.0 - weight) + color * weight, 0, 255
                ).astype(np.uint8)

    stroke(296, 338, 640, 400, 296, 640, 3)
    stroke(642, 400, 898, 330, 642, 898, 3)
    stroke(286, 327, 306, 326, 286, 306, 3)
    stroke(306, 326, 896, 330, 306, 896, 3)
    return arr


def finish_open_top(arr):
    """Seat the back rim on the walls and close both rear corners."""
    height, width = arr.shape[:2]
    rim = np.array([206, 232, 246], dtype=np.float32)
    face = np.array([124, 164, 192], dtype=np.float32)
    left_corner = (306, 326)
    right_corner = (896, 330)

    def wall_color(x, y):
        for dy in range(6, 28):
            yy = min(height - 1, y + dy)
            pixel = arr[yy, min(width - 1, max(0, x))]
            if int(pixel.astype(np.int16).sum()) > 220:
                return pixel.astype(np.float32)
        return face

    # Left wall rises to the back corner instead of stopping short.
    for x in range(286, left_corner[0] + 1):
        y_new = int(round(wall_rim_y(((286, 327), left_corner), x)))
        color = wall_color(x, y_new + 10)
        # Fill from the finished rim down into the existing glass, including the corner gap.
        y = y_new
        while y < min(height - 1, y_new + 22):
            if arr[y, x].astype(np.int16).sum() < 210:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
            elif y > y_new + 4:
                break
            y += 1
        arr[max(0, y_new), x] = rim.astype(np.uint8)
        if y_new + 1 < height:
            arr[y_new + 1, x] = np.clip(rim * 0.7 + color * 0.3, 0, 255).astype(np.uint8)
    # Close the notch where the left wall meets the back rim.
    for x in range(300, 322):
        y_top = int(round(wall_rim_y(((306, 326), (896, 330)), max(x, 306))))
        color = wall_color(x, y_top + 12)
        for y in range(y_top, min(height, y_top + 14)):
            if arr[y, x].astype(np.int16).sum() < 210:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        arr[y_top, x] = rim.astype(np.uint8)

    # Back wall glass reaches the rim across the whole rear edge.
    for x in range(left_corner[0], right_corner[0] + 1):
        y_top = int(round(wall_rim_y((left_corner, right_corner), x)))
        color = wall_color(x, y_top)
        y = y_top + 2
        while y < min(height - 1, y_top + 36) and arr[y, x].astype(np.int16).sum() < 200:
            arr[y, x] = np.clip(color * 0.92 + face * 0.08, 0, 255).astype(np.uint8)
            y += 1
        arr[max(0, y_top), x] = rim.astype(np.uint8)
        if y_top + 1 < height:
            arr[y_top + 1, x] = np.clip(rim * 0.62 + color * 0.38, 0, 255).astype(np.uint8)

    # Right wall rises to the back corner instead of stopping below the rim.
    for x in range(868, 899):
        y_top = int(round(wall_rim_y(((868, 338), (898, 330)), x)))
        color = wall_color(min(x, 890), y_top + 10)
        y = y_top
        while y < min(height - 1, y_top + 20):
            if arr[y, x].astype(np.int16).sum() < 210:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
            elif y > y_top + 5:
                break
            y += 1
        arr[max(0, y_top), x] = rim.astype(np.uint8)
        if y_top + 1 < height:
            arr[y_top + 1, x] = np.clip(rim * 0.65 + color * 0.35, 0, 255).astype(np.uint8)
    # The back rim meets the right wall. Fill the notch under that join.
    for x in range(868, 897):
        y_back = int(round(wall_rim_y(((306, 326), (896, 330)), x)))
        y_side = int(round(wall_rim_y(((868, 338), (898, 330)), x)))
        color = wall_color(min(x, 890), y_side + 12)
        for y in range(min(y_back, y_side), min(height, max(y_back, y_side) + 8)):
            if arr[y, x].astype(np.int16).sum() < 210:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
    return arr


def join_open_corners(arr):
    """Finish both rear corners so the wall tops meet without a dark shelf."""
    height, width = arr.shape[:2]
    rim = np.array([203, 226, 240], dtype=np.float32)

    def face_at(x, y):
        samples = []
        for dy in range(14, 36):
            yy = min(height - 1, y + dy)
            pixel = arr[yy, min(width - 1, max(0, x))]
            if int(pixel.astype(np.int16).sum()) > 280:
                samples.append(pixel.astype(np.float32))
        if not samples:
            return np.array([96, 138, 168], dtype=np.float32)
        return np.median(np.stack(samples), axis=0)

    def finish_column(x, y_top, depth):
        color = face_at(x, y_top)
        for y in range(y_top + 2, min(height, y_top + depth)):
            pixel = arr[y, x].astype(np.float32)
            # Replace the dark shelf and any sky gap with the wall face below.
            if pixel.sum() < color.sum() + 18 or pixel.sum() < 280:
                arr[y, x] = np.clip(color, 0, 255).astype(np.uint8)
        arr[y_top, x] = np.clip(rim, 0, 255).astype(np.uint8)
        if y_top + 1 < height:
            arr[y_top + 1, x] = np.clip(rim * 0.42 + color * 0.58, 0, 255).astype(np.uint8)

    # Left wall top slopes into the back rim instead of stopping as a flat cap.
    for x in range(286, 318):
        if x <= 306:
            y_top = int(round(wall_rim_y(((286, 328), (306, 326)), x)))
        else:
            y_top = int(round(wall_rim_y(((306, 326), (896, 330)), x)))
        finish_column(x, y_top, 12)

    # Back rim continues into the right post. The wall face fills the shelf under it.
    for x in range(848, 902):
        y_back = int(round(wall_rim_y(((306, 326), (900, 330)), min(x, 900))))
        y_side = int(round(wall_rim_y(((848, 342), (900, 330)), x)))
        finish_column(x, min(y_back, y_side), 16)
    return arr


def clear_above_open_rims(arr):
    """Remove rim scraps that sit in the sky above the finished wall tops."""
    height, width = arr.shape[:2]
    lum = arr.astype(np.int16).sum(axis=2)
    scrap = np.zeros((height, width), dtype=bool)
    for x in range(280, 916):
        # Clear only above the highest finished edge. The back wall sits above the front rim.
        edges = []
        if 286 <= x <= 306:
            edges.append(wall_rim_y(((286, 327), (306, 326)), x))
        if 306 <= x <= 896:
            edges.append(wall_rim_y(((306, 326), (896, 330)), x))
        if 296 <= x <= 640:
            edges.append(wall_rim_y(((296, 338), (640, 400)), x))
        if 642 <= x <= 898:
            edges.append(wall_rim_y(((642, 400), (898, 330)), x))
        if x > 898:
            # Past the right wall, leftover rim pixels are scraps.
            scrap[280:340, x] = lum[280:340, x] > 120
            continue
        if not edges:
            continue
        rim = min(edges)
        y_cut = max(0, int(rim) - 1)
        scrap[280:y_cut, x] = lum[280:y_cut, x] > 120
    if scrap.any():
        arr = sky_fill(arr, scrap)
    return arr


def seat_placed_rims(plate, closed, polygons):
    """Finish each placed wall along its own top edge."""
    arr = np.array(plate.convert("RGB"))
    src = np.array(closed.convert("RGB"))
    height, width = arr.shape[:2]
    src_lum = src.astype(np.int16).sum(axis=2)
    wanted = {tuple(points) for points in polygons}
    for points, (x0, y0), (x1, y1) in WALL_RIMS:
        if tuple(points) not in wanted:
            continue
        mask = np.array(polygon_mask((width, height), points, blur=0, grow=3)) > 0
        for x in range(min(x0, x1), max(x0, x1) + 1):
            t = 0 if x1 == x0 else (x - x0) / (x1 - x0)
            limit = y0 + (y1 - y0) * t
            ya = max(0, int(limit) - 8)
            yb = min(height, int(limit) + 16)
            band = mask[ya:yb, x] & (src_lum[ya:yb, x] > 120)
            arr[ya:yb, x][band] = src[ya:yb, x][band]
    return Image.fromarray(arr)


def owl_target_path():
    for path in OWL_TARGET_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("Level 4 golden owl reference is missing")


def _dilate(mask, radius):
    image = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.array(image.filter(ImageFilter.MaxFilter(radius * 2 + 1))) > 0


def _erode(mask, radius):
    image = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.array(image.filter(ImageFilter.MinFilter(radius * 2 + 1))) > 0


def extract_golden_owl():
    """Cut the Level 4 golden glass owl off its navy sky and roof.

    The matte keeps the amber facets, eyes, ear tufts, lifted wings, and tail.
    Dark navy fringe and the blue-grey roof under the feet are removed, and a
    soft gold glow is rebuilt outside the silhouette.
    """
    src = np.array(Image.open(owl_target_path()).convert("RGB")).astype(np.float32)
    x0, y0, x1, y1 = 444, 128, 732, 288
    crop = src[y0:y1, x0:x1]
    height, width = crop.shape[:2]
    red, green, blue = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    lum = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    warmth = red - blue
    rows = np.arange(height)[:, None] + y0
    cols = np.arange(width)[None, :] + x0

    border = np.zeros((height, width), dtype=bool)
    border[:5, :] = True
    border[:, :5] = True
    border[:, -5:] = True
    sky = crop[border & (lum < 48) & (warmth < -4)].mean(axis=0)
    sky_lum = float(0.2126 * sky[0] + 0.7152 * sky[1] + 0.0722 * sky[2])

    # Stop each column at the last warm tail pixel so the roof edge stays out.
    roof_cut = np.full(width, height, dtype=np.int32)
    for x in range(width):
        warm_rows = np.where((warmth[:, x] > 36) & (lum[:, x] > 70) & (rows[:, 0] < 284))[0]
        if len(warm_rows):
            roof_cut[x] = int(warm_rows.max()) + 1
        else:
            cool = np.where((rows[:, 0] > 268) & (warmth[:, x] < 16) & (lum[:, x] > 40))[0]
            if len(cool):
                roof_cut[x] = int(cool.min())
    below_roof = np.arange(height)[:, None] >= roof_cut[None, :]

    body = (
        (warmth > 24)
        & (lum > 46)
        & ~below_roof
        & (cols > 454)
        & (cols < 720)
        & (rows > 136)
        & (rows < 284)
    )
    seed = (warmth > 80) & (lum > 100) & (rows > 175) & (rows < 245) & (cols > 545) & (cols < 635)
    grown = seed.copy()
    for _ in range(90):
        nxt = _dilate(grown, 1) & body
        if nxt.sum() == grown.sum():
            break
        grown = nxt
    body = grown

    near = _dilate(body, 2)
    lift = np.clip((lum - sky_lum) / 58.0, 0, 1)
    warm = np.clip((warmth - (sky[0] - sky[2])) / 46.0, 0, 1)
    alpha = np.clip(np.maximum(lift * 0.92, warm), 0, 1)
    alpha = np.where(body, np.maximum(alpha, 0.97), alpha)
    alpha = np.where(near & ~below_roof, alpha, 0.0)
    # The source rim is a dark navy-gold mix. Drop it and rebuild a gold edge.
    alpha = np.where((lum < 78) & ~_erode(body, 1), 0, alpha)
    alpha = np.where(below_roof, 0, alpha)

    alpha_image = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    alpha = np.array(alpha_image.filter(ImageFilter.GaussianBlur(0.55))).astype(np.float32) / 255.0
    alpha = np.where(_erode(body, 1), np.maximum(alpha, 0.98), alpha)
    alpha = np.where(below_roof, 0, alpha)
    alpha = np.where(alpha < 0.04, 0, alpha)

    bright = (alpha > 0.88) & (lum > 120) & (warmth > 40)
    color = crop.copy()
    known = bright.copy()
    for _ in range(12):
        acc = np.zeros_like(color)
        count = np.zeros((height, width), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                shifted_known = np.zeros_like(known)
                shifted_color = np.zeros_like(color)
                src_y = slice(max(0, dy), height + min(0, dy))
                src_x = slice(max(0, dx), width + min(0, dx))
                dst_y = slice(max(0, -dy), height + min(0, -dy))
                dst_x = slice(max(0, -dx), width + min(0, -dx))
                shifted_known[dst_y, dst_x] = known[src_y, src_x]
                shifted_color[dst_y, dst_x] = color[src_y, src_x]
                acc += shifted_color * shifted_known[:, :, None]
                count += shifted_known
        fill = (~known) & (count > 0) & ((alpha > 0.02) | _dilate(known, 1))
        color[fill] = acc[fill] / count[fill, None]
        known |= fill

    interior = _erode(alpha > 0.9, 1)
    color = np.where(interior[:, :, None], crop, color)

    silhouette = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    glow = np.array(silhouette.filter(ImageFilter.GaussianBlur(2.8))).astype(np.float32) / 255.0
    glow = np.clip((glow - 0.015) * 0.62, 0, 0.34)
    glow = np.where(alpha > 0.7, 0, glow)
    glow = np.where(below_roof & (rows > 276), 0, glow)

    glow_rgb = np.array([255.0, 206.0, 98.0], np.float32)
    out_alpha = np.clip(alpha + glow * (1.0 - alpha), 0, 1)
    premul = color * alpha[:, :, None] + glow_rgb * (glow * (1.0 - alpha))[:, :, None]
    glow_only = (alpha < 0.05) & (glow > 0.01)
    premul = np.where(glow_only[:, :, None], glow_rgb * glow[:, :, None], premul)
    out_alpha = np.where(glow_only, np.maximum(out_alpha, glow), out_alpha)
    out_rgb = np.where(
        out_alpha[:, :, None] > 1e-4,
        premul / np.clip(out_alpha, 1e-4, 1)[:, :, None],
        0,
    )

    rgba = np.dstack([np.clip(out_rgb, 0, 255), out_alpha * 255]).astype(np.uint8)
    owl = Image.fromarray(rgba, "RGBA")
    owl = owl.crop(owl.getbbox())
    pad = 12
    canvas = Image.new("RGBA", (owl.width + pad * 2, owl.height + pad * 2), (0, 0, 0, 0))
    canvas.paste(owl, (pad, pad), owl)
    owl = canvas

    scale = 4
    pixels = np.array(owl).astype(np.float32)
    alpha_hi = pixels[:, :, 3:4] / 255.0
    premul = pixels[:, :, :3] * alpha_hi
    channels = [
        np.array(
            Image.fromarray(premul[:, :, channel], mode="F").resize(
                (owl.width * scale, owl.height * scale), Image.Resampling.LANCZOS
            )
        )
        for channel in range(3)
    ]
    alpha_big = np.array(
        Image.fromarray(pixels[:, :, 3], mode="F").resize(
            (owl.width * scale, owl.height * scale), Image.Resampling.LANCZOS
        )
    )
    alpha_big = np.clip(alpha_big, 0, 255)
    rgb = np.where(
        alpha_big[:, :, None] > 1.0,
        np.stack(channels, axis=2) / np.clip(alpha_big[:, :, None] / 255.0, 1e-4, 1),
        0,
    )
    rgb = np.clip(rgb, 0, 255)
    sharp = np.array(
        Image.fromarray(rgb.astype(np.uint8)).filter(
            ImageFilter.UnsharpMask(radius=1.0, percent=40, threshold=3)
        )
    ).astype(np.float32)
    rgb = np.where(alpha_big[:, :, None] > 230, sharp, rgb)
    final = np.dstack([rgb, alpha_big]).astype(np.uint8)
    final[final[:, :, 3] < 3] = 0
    return Image.fromarray(final, "RGBA")


def save(image, name):
    OUT.mkdir(parents=True, exist_ok=True)
    sharp = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
    sharp.save(OUT / name, optimize=True)
    image.save(Path("/tmp") / name.replace(".png", "-src.png"))
    print(name, sharp.size)


def _sky_fill_mask(image, mask):
    """Paint masked pixels with same-row sky, keeping the faint background grid."""
    arr = np.array(image.convert("RGB"))
    out = arr.copy()
    height, width = mask.shape
    for y in range(height):
        xs = np.where(mask[y])[0]
        if xs.size == 0:
            continue
        known = np.where(~mask[y] & (arr[y].sum(axis=1) < 150))[0]
        if known.size == 0:
            continue
        for x in xs:
            src = known[np.argmin(np.abs(known - x))]
            out[y, x] = arr[y, src]
    return Image.fromarray(out)


def _curve(points, x):
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / float(x1 - x0)
            return y0 + (y1 - y0) * t
    return float(points[-1][1])


def build_foundation_plate(base, empty):
    """Remove the front stairs and rebuild the foundation face they covered."""
    base_arr = np.array(base.convert("RGB"))
    empty_arr = np.array(empty.convert("RGB"))
    height, width = base_arr.shape[:2]
    lum = base_arr.astype(np.int16).sum(axis=2)
    # Lip and bottom rim meet the intact front face just right of the stairs.
    lip_pts = [(600, 1212), (760, 1220), (900, 1232), (1000, 1242)]
    bot_pts = [(600, 1310), (800, 1322), (1000, 1338)]
    stair_poly = [
        (530, 1210), (640, 1214), (820, 1226), (980, 1238),
        (990, 1380), (930, 1478), (680, 1496), (500, 1446),
        (456, 1328), (470, 1230),
    ]
    mask_img = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_img).polygon(stair_poly, fill=255)
    mask_img = mask_img.filter(ImageFilter.MaxFilter(7))
    mask = np.array(mask_img) > 0
    mask[:, :520] = False
    mask[:, 996:] = False
    for x in range(520, 996):
        mask[: int(round(_curve(lip_pts, x))) + 1, x] = False

    found = base_arr.copy()
    found[mask] = empty_arr[mask]

    # The top tread sits on the lip. Put the deck glass back, then rebuild the face.
    for x in range(600, 996):
        y_lip = int(round(_curve(lip_pts, x)))
        band = base_arr[y_lip - 48 : y_lip - 22, max(0, x - 2) : x + 3]
        band_lum = band.astype(np.int16).sum(axis=2)
        good = band[band_lum > 220]
        deck = np.median(good.astype(np.float32), axis=0) if len(good) >= 4 else base_arr[max(0, y_lip - 30), x].astype(np.float32)
        deck_lum = float(deck.sum())
        for y in range(y_lip - 24, y_lip):
            if found[y, x].astype(np.int16).sum() > deck_lum + 36 or lum[y, x] > deck_lum + 50:
                grain = base_arr[max(0, y_lip - 30), x].astype(np.float32) - deck
                found[y, x] = np.clip(deck + grain * 0.35, 0, 255).astype(np.uint8)
        found[y_lip, x] = np.array([218, 234, 246], dtype=np.uint8)
        y_bot = int(round(_curve(bot_pts, x)))
        for y in range(y_lip + 1, y_bot + 1):
            u = (y - y_lip) / float(max(1, y_bot - y_lip))
            src_y = int(round(1258 + u * (1354 - 1258)))
            found[y, x] = base_arr[min(height - 1, max(0, src_y)), 1040]
        found[y_bot, x] = np.clip(found[y_bot, x].astype(np.int16) + 26, 0, 255).astype(np.uint8)

    lum_found = found.astype(np.int16).sum(axis=2)
    for x in range(520, 996):
        y_bot = int(round(_curve(bot_pts, min(max(x, 600), 1000))))
        for y in range(y_bot + 2, min(height, 1500)):
            if lum_found[y, x] > 136:
                found[y, x] = empty_arr[y, x]

    for x in range(972, 1004):
        t = (x - 972) / 32.0
        y0 = int(round(_curve(lip_pts, min(x, 1000))))
        y1 = int(round(_curve(bot_pts, min(x, 1000)))) + 3
        for y in range(y0, min(height, y1)):
            if lum[y, x] < 170:
                continue
            found[y, x] = np.clip(
                found[y, x].astype(np.float32) * (1.0 - t) + base_arr[y, x].astype(np.float32) * t,
                0,
                255,
            ).astype(np.uint8)
    return Image.fromarray(found)


def build_roof_panel(wall, roof, count):
    """Reveal the roof in three panels along the left-to-right roof axis."""
    wall_arr = np.array(wall.convert("RGB")).astype(np.float32)
    roof_arr = np.array(roof.convert("RGB")).astype(np.float32)
    height, width = wall_arr.shape[:2]
    diff = np.abs(roof_arr - wall_arr).sum(axis=2) > 24
    rows = np.arange(height)[:, None]
    roof_mask = diff & (rows < 1000)
    roof_mask = np.array(
        Image.fromarray((roof_mask.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(15))
    ) > 0
    roof_mask &= rows < 1020
    left = np.array([516.0, 604.0])
    right = np.array([1852.0, 592.0])
    axis = right - left
    axis_len = float(np.dot(axis, axis))
    yy, xx = np.mgrid[0:height, 0:width]
    across = ((xx - left[0]) * axis[0] + (yy - left[1]) * axis[1]) / axis_len
    edge = count / 3.0
    feather = 0.03
    alpha = np.clip((edge + feather - across) / (2.0 * feather), 0.0, 1.0).astype(np.float32)
    alpha = np.where(roof_mask, alpha, 0.0)
    out = wall_arr * (1.0 - alpha[:, :, None]) + roof_arr * alpha[:, :, None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _platform_top_front(x):
    """Front edge of the moonlit platform top, in the 2304-wide plate."""
    if x <= 1280:
        t = float(np.clip((x - 560.0) / (1280 - 560.0), 0, 1))
        return 1224 + (1304 - 1224) * t
    t = float(np.clip((x - 1280.0) / (1800 - 1280.0), 0, 1))
    return 1304 + (1240 - 1304) * t


def build_empty_plate(foundation):
    """Keep the foundation plate's moonlit platform. Remove the slab and stairs.

    The raised foundation and the front steps are the only pieces missing, so
    the pre-base stage is the same perspective nest site the base will sit on.
    """
    found = np.array(foundation.convert("RGB"))
    height, width = found.shape[:2]
    lum = found.astype(np.int16).sum(axis=2)
    slab = [
        (1092, 886),
        (1288, 934),
        (1540, 1004),
        (1768, 1094),
        (1708, 1188),
        (1560, 1248),
        (1320, 1276),
        (1120, 1264),
        (900, 1224),
        (700, 1160),
        (640, 1088),
        (760, 1000),
        (900, 940),
    ]
    mask_img = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_img).polygon(slab, fill=255)
    mask = np.array(mask_img.filter(ImageFilter.MaxFilter(11))) > 0
    for x in range(width):
        mask[int(_platform_top_front(x)) - 4 :, x] = False

    silhouette = lum > 150
    inner = np.array(
        Image.fromarray((silhouette.astype(np.uint8) * 255)).filter(ImageFilter.MinFilter(15))
    ) > 0
    mask &= inner
    # Corner blocks stay. They belong to the platform, not the foundation slab.
    mask[980:1112, 470:655] = False
    mask[955:1112, 1768:1975] = False

    leftover = inner & (lum > 330) & ~mask
    leftover[:, :670] = False
    leftover[:, 1750:] = False
    leftover[:910, :] = False
    for x in range(width):
        leftover[int(_platform_top_front(x)) - 6 :, x] = False
    leftover[980:1112, 470:655] = False
    leftover[955:1112, 1768:1975] = False
    mask |= leftover

    ring = np.array(Image.fromarray((mask.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(29))) > 0
    ring &= ~mask & inner & (lum > 200) & (lum < 310)
    glass = np.median(found[ring], axis=0).astype(np.float32)
    rng = np.random.default_rng(23)
    noise = rng.normal(0.0, 1.6, size=(height, width, 1)).astype(np.float32)
    rows = np.arange(height)[:, None].astype(np.float32)
    lift = 1.0 + 0.05 * np.clip((rows - 980) / 280.0, 0, 1)
    filled = np.clip(glass * lift[:, :, None] + noise, 0, 255)
    soft = np.array(
        Image.fromarray((mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.5))
    ).astype(np.float32) / 255.0
    out = found.astype(np.float32) * (1.0 - soft[:, :, None]) + filled * soft[:, :, None]

    # Match the cleared top to the platform wings, and pull faint slab ghosts back.
    wing = found[1080:1160, 400:540].astype(np.float32)
    wing_glass = np.median(wing.reshape(-1, 3), axis=0)
    top = inner.copy()
    top[:980, :] = False
    top[1288:, :] = False
    top[:, :680] = False
    top[:, 1740:] = False
    top[980:1112, 470:655] = False
    top[955:1112, 1768:1975] = False
    cleared = top & (out.sum(axis=2) < 280)
    if cleared.any():
        delta = wing_glass - np.median(out[cleared], axis=0)
        out[cleared] = np.clip(out[cleared] + delta * 0.85, 0, 255)
    ghost = top & (out.sum(axis=2) > float(wing_glass.sum()) + 36)
    out[ghost] = wing_glass
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def build_progress_plates():
    """Cut empty ground, foundation-only, and smooth roof panels from local plates."""
    base = Image.open(OUT / "level1-base.png").convert("RGB")
    wall = Image.open(OUT / "level1-wall-4.png").convert("RGB")
    roof = Image.open(OUT / "level1-roof.png").convert("RGB")
    arr = np.array(base).astype(np.int16)
    lum = arr.sum(axis=2)
    rows = np.arange(base.size[1])[:, None]
    platform = (lum > 118) & (rows > 840)
    glow = np.array(
        Image.fromarray((platform.astype(np.uint8) * 255)).filter(ImageFilter.MaxFilter(21))
    ) > 0
    # Sky-filled donor only. The displayed empty plate keeps the moonlit platform.
    bare = _sky_fill_mask(base, glow & (rows > 820))
    foundation = build_foundation_plate(base, bare)
    empty = build_empty_plate(foundation)
    roof_1 = build_roof_panel(wall, roof, 1)
    roof_2 = build_roof_panel(wall, roof, 2)

    empty.save(OUT / "level1-empty.png", optimize=True)
    foundation.save(OUT / "level1-foundation.png", optimize=True)
    roof_1.save(OUT / "level1-roof-1.png", optimize=True)
    roof_2.save(OUT / "level1-roof-2.png", optimize=True)
    print("level1-empty.png", empty.size)
    print("level1-foundation.png", foundation.size)
    print("level1-roof-1.png", roof_1.size)
    print("level1-roof-2.png", roof_2.size)


def main():
    complete = remove_title(Image.open(target_path()).convert("RGB"))
    base = empty_base(complete)
    front = cut_layer(complete, FRONT)
    right = cut_layer(complete, RIGHT)
    back = warp_back_wall(complete)
    door = cut_layer(complete, DOOR)
    room = remove_roof(complete)
    left = cut_layer(room, [(286, 328), (304, 338), (306, 536), (288, 508)])

    wall1 = seat_placed_rims(paste_layer(base, front), room, (FRONT,))
    wall2 = seat_placed_rims(paste_layer(wall1, right), room, (FRONT, RIGHT))
    wall3 = seat_placed_rims(paste_layer(paste_layer(paste_layer(base, back), front), right), room, (FRONT, RIGHT, BACK))
    wall4 = seat_placed_rims(paste_layer(wall3, left), room, (FRONT, RIGHT, BACK, LEFT))
    closed = room
    # The roof stage uses the completed plate so the slab stays seated on the walls.
    finished = complete

    def offer(placed, layer, polygon):
        shown = paste_layer(placed, layer, alpha=120)
        return seat_placed_rims(shown, room, (polygon,))

    base = composite_stage_sky(base, complete)
    wall1_plate = composite_stage_sky(offer(base, front, FRONT), complete)
    wall2_plate = composite_stage_sky(offer(wall1, right, RIGHT), complete)
    wall3_plate = composite_stage_sky(offer(wall2, cut_layer(room, BACK), BACK), complete)
    wall4_plate = composite_stage_sky(offer(wall3, left, LEFT), complete)
    closed = composite_stage_sky(closed, complete)
    door_plate = composite_stage_sky(offer(closed, door, DOOR), complete)

    save(base, "level1-base.png")
    save(wall1_plate, "level1-wall-1.png")
    save(wall2_plate, "level1-wall-2.png")
    save(wall3_plate, "level1-wall-3.png")
    save(wall4_plate, "level1-wall-4.png")
    save(closed, "level1-floor.png")
    save(door_plate, "level1-door.png")
    # The approved roof and completed plates stay byte-identical.
    complete.save("/tmp/level1-complete-src.png")
    base.save("/tmp/level1-base-src.png")
    wall2_plate.save("/tmp/level1-wall2-src.png")
    closed.save("/tmp/level1-closed-src.png")
    closed.save("/tmp/level1-room-src.png")
    door_plate.save("/tmp/level1-door-src.png")
    owl = extract_golden_owl()
    OUT.mkdir(parents=True, exist_ok=True)
    owl.save(OUT / "level1-golden-owl.png", optimize=True)
    print("level1-golden-owl.png", owl.size)
    build_progress_plates()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--progress-plates":
        build_progress_plates()
    else:
        main()
