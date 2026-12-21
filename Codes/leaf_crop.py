"""Find the main leaf in a photo and crop to it, so the model sees the leaf, not the room.

Only numpy and Pillow are used (no OpenCV), so the backend needs no new packages.

How it works (on a 96 px copy of the photo, so it takes a few milliseconds):
  1. Mark "leaf-coloured" pixels: green, yellow-green, yellow or brown with some
     colour in them (diseased leaves are not only green). Grey, white, black, blue,
     and very dark or washed-out pixels are not leaf.
  2. Join neighbouring leaf pixels into blobs and pick the blob that is big and
     close to the centre of the photo (people aim the camera at the leaf).
  3. Take that blob's box, add a margin, make it square and crop the full-size photo.

If the leaf already fills most of the photo (like the training photos), or no
clear leaf is found, the photo is left as it is. So photos the model already
handles well are not changed.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

WORK = 96            # analysis size in pixels (longest side)
MARGIN = 0.15        # extra border around the leaf box, as a share of its size
MIN_AREA = 0.03      # leaf box smaller than 3% of the photo: too unsure, don't crop
MAX_AREA = 0.60      # leaf box bigger than 60% of the photo: already fills it, don't crop


def leaf_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of leaf-coloured pixels. rgb: HxWx3 uint8."""
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    # Hue in degrees.
    d = mx - mn + 1e-6
    hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    greenish = (hue >= 45) & (hue <= 170) & (sat > 0.18) & (mx > 0.12)
    yellow_brown = (hue >= 18) & (hue < 45) & (sat > 0.30) & (mx > 0.15) & (mx < 0.97)
    return greenish | yellow_brown


def _clean(mask: np.ndarray) -> np.ndarray:
    """Close small holes (spots on the leaf) and drop specks: 3x3 dilate twice, erode twice."""
    def shift_or(m):
        p = np.pad(m, 1)
        return (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] |
                p[1:-1, 2:] | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])

    def shift_and(m):
        p = np.pad(m, 1, constant_values=True)
        return (p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:] & p[1:-1, :-2] & p[1:-1, 1:-1] &
                p[1:-1, 2:] & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:])

    m = shift_or(shift_or(mask))
    m = shift_and(shift_and(m))
    m = shift_and(m)  # opening: remove 1-2 px specks
    return shift_or(m)


def _blobs(mask: np.ndarray):
    """Yield (pixel_count, (y0, x0, y1, x1), mean_y, mean_x) for each 4-connected blob."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys, xs):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        n = 0
        y0, x0, y1, x1 = sy, sx, sy, sx
        sum_y = sum_x = 0
        while q:
            y, x = q.popleft()
            n += 1
            sum_y += y
            sum_x += x
            y0, x0, y1, x1 = min(y0, y), min(x0, x), max(y1, y), max(x1, x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        yield n, (y0, x0, y1 + 1, x1 + 1), sum_y / n, sum_x / n


def find_leaf_box(image: Image.Image):
    """Return (left, top, right, bottom) in the image's own pixels, or None to keep the whole photo."""
    W, H = image.size
    scale = WORK / max(W, H)
    small = image.convert("RGB").resize((max(1, round(W * scale)), max(1, round(H * scale))), Image.BILINEAR)
    rgb = np.asarray(small)
    h, w = rgb.shape[:2]
    mask = _clean(leaf_mask(rgb))
    total = h * w
    if mask.sum() < 0.02 * total:
        return None

    best, best_score = None, 0.0
    for n, box, cy, cx in _blobs(mask):
        if n < 0.01 * total:
            continue
        # Distance of the blob's centre from the photo's centre, 0 (centre) .. ~1 (corner).
        dist = np.hypot((cy - h / 2) / (h / 2), (cx - w / 2) / (w / 2)) / np.sqrt(2)
        score = n * (1.0 - 0.6 * dist)
        if score > best_score:
            best, best_score = box, score
    if best is None:
        return None

    y0, x0, y1, x1 = best
    bh, bw = y1 - y0, x1 - x0
    side = max(bh, bw) * (1 + 2 * MARGIN)
    side = min(side, max(h, w))
    if (side * side) / total > MAX_AREA or (bh * bw) / total < MIN_AREA:
        return None
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = min(max(cy - side / 2, 0), max(h - side, 0))
    left = min(max(cx - side / 2, 0), max(w - side, 0))
    bottom, right = min(top + side, h), min(left + side, w)
    return (round(left / scale), round(top / scale), round(right / scale), round(bottom / scale))


def crop_to_leaf(image: Image.Image) -> Image.Image:
    """The photo cropped to the main leaf, or the photo unchanged if no crop is needed."""
    box = find_leaf_box(image)
    return image.crop(box) if box else image
