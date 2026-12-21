"""Shared helpers for the real-world robustness work (masks, backgrounds, phone-style photos).

Why this exists: the model scores ~98% on test photos that look like its training
photos (one leaf, plain background, even light), but live phone photos look
different (busy backgrounds, harsh or yellow light, blur, small leaf in frame).
These helpers make training and test photos that look more like phone photos.
Only numpy and Pillow are needed.
"""
from __future__ import annotations

import hashlib
import io
import random
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import leaf_crop

MASK_SIZE = 128


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


# --------------------------------------------------------------------------
# Leaf masks (for photos on a plain background)
# --------------------------------------------------------------------------

def _largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best = None
    for sy, sx in zip(*np.nonzero(mask)):
        if seen[sy, sx]:
            continue
        q, comp = deque([(sy, sx)]), []
        seen[sy, sx] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        if best is None or len(comp) > len(best):
            best = comp
    out = np.zeros_like(mask, dtype=bool)
    if best:
        ys, xs = zip(*best)
        out[list(ys), list(xs)] = True
    return out


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Background = pixels outside the mask reachable from the border; everything else is leaf.
    This keeps brown/dark disease patches inside the leaf even if their colour isn't 'leafy'."""
    h, w = mask.shape
    outside = np.zeros_like(mask, dtype=bool)
    q = deque()
    for y in range(h):
        for x in (0, w - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                q.append((y, x))
    for x in range(w):
        for y in (0, h - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                q.append((ny, nx))
    return ~outside


def leaf_mask_for_compositing(image: Image.Image):
    """MASK_SIZE x MASK_SIZE uint8 mask (255 = leaf) or None if the photo isn't a clean
    single leaf on a plain background (e.g. field photos), where swapping the
    background would cut the leaf badly."""
    small = ImageOps.exif_transpose(image).convert("RGB").resize((MASK_SIZE, MASK_SIZE), Image.BILINEAR)
    rgb = np.asarray(small)
    m = leaf_crop._clean(leaf_crop.leaf_mask(rgb))
    m = _largest_component(m)
    m = _fill_holes(m)
    frac = m.mean()
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
    # The leaf must be a clear object: not tiny, not the whole photo, and mostly not touching the edges.
    if frac < 0.08 or frac > 0.85 or border > 0.30:
        return None
    # How plain is the background? Field photos have a busy, colourful background.
    bg = rgb[~m].astype(np.float32)
    if bg.std(axis=0).mean() > 40:
        return None
    return (m * 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Backgrounds
# --------------------------------------------------------------------------

def procedural_background(rng: random.Random, size: int = 256) -> Image.Image:
    """Soil, table, wall, skin or concrete-like texture with uneven light."""
    palettes = [
        [(92, 64, 43), (120, 88, 60), (70, 50, 35)],        # soil
        [(150, 120, 90), (180, 150, 115), (120, 95, 70)],    # wood / table
        [(200, 200, 195), (170, 170, 165), (230, 228, 220)], # wall / concrete
        [(210, 170, 140), (190, 145, 115), (225, 190, 160)], # hand / skin
        [(60, 90, 50), (90, 120, 60), (40, 60, 35)],         # dark foliage
        [(110, 110, 105), (80, 80, 78), (140, 138, 130)],    # pavement
    ]
    pal = rng.choice(palettes)
    nprng = np.random.default_rng(rng.randrange(1 << 30))
    img = np.zeros((size, size, 3), np.float32)
    for scale in (4, 16, 64):
        noise = nprng.random((scale, scale))
        layer = np.asarray(Image.fromarray((noise * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
                           np.float32) / 255.0
        c = np.array(pal[nprng.integers(len(pal))], np.float32)
        img += layer[..., None] * c * (0.6 if scale == 4 else 0.25)
    img += np.array(pal[0], np.float32) * 0.35
    yy, xx = np.mgrid[0:size, 0:size] / size
    light = 0.75 + 0.5 * (np.cos(nprng.uniform(0, 6.28)) * xx + np.sin(nprng.uniform(0, 6.28)) * yy)
    img = img * light[..., None] / 1.2
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------
# Phone-style degradation (used to build the phone-style valid/test sets)
# --------------------------------------------------------------------------

def composite(leaf: Image.Image, mask: np.ndarray, background: Image.Image, rng: random.Random,
              out_size: int = 384) -> Image.Image:
    """Put the masked leaf on the background, smaller and rotated, somewhere near the centre."""
    leaf = ImageOps.exif_transpose(leaf).convert("RGB")
    bg = ImageOps.fit(background.convert("RGB"), (out_size, out_size), Image.BILINEAR)
    m = Image.fromarray(mask).resize(leaf.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))
    # Crop to the leaf box so the scale below means "leaf size in the frame".
    box = m.getbbox()
    if box:
        leaf, m = leaf.crop(box), m.crop(box)
    angle = rng.uniform(-180, 180)
    leaf = leaf.rotate(angle, resample=Image.BILINEAR, expand=True)
    m = m.rotate(angle, resample=Image.BILINEAR, expand=True)
    target = rng.uniform(0.45, 0.95) * out_size          # leaf's longest side in the frame
    s = target / max(leaf.size)
    leaf = leaf.resize((max(1, int(leaf.width * s)), max(1, int(leaf.height * s))), Image.BILINEAR)
    m = m.resize(leaf.size, Image.BILINEAR)
    max_dx, max_dy = max(0, out_size - leaf.width), max(0, out_size - leaf.height)
    x = int(max_dx * min(max(rng.gauss(0.5, 0.18), 0), 1))
    y = int(max_dy * min(max(rng.gauss(0.5, 0.18), 0), 1))
    bg.paste(leaf, (x, y), m)
    return bg


def photometric(img: Image.Image, rng: random.Random) -> Image.Image:
    """Phone-camera problems: light level, colour cast, shadow, blur, noise, JPEG."""
    x = np.asarray(img.convert("RGB"), np.float32)
    # Light level and gamma (dim room / bright sun).
    x = x * rng.uniform(0.6, 1.35)
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.75, 1.35)
    # Colour cast: warm indoor light or cool shade.
    warm = rng.uniform(-0.15, 0.15)
    x *= np.array([1 + warm, 1.0, 1 - warm], np.float32) * np.array(
        [rng.uniform(0.95, 1.05) for _ in range(3)], np.float32)
    # Saturation.
    grey = x.mean(-1, keepdims=True)
    x = grey + (x - grey) * rng.uniform(0.65, 1.35)
    # Shadow across part of the photo.
    if rng.random() < 0.4:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        a = rng.uniform(0, 2 * np.pi)
        side = (np.cos(a) * (xx - w / 2) + np.sin(a) * (yy - h / 2)) > rng.uniform(-0.2, 0.2) * w
        x[side] *= rng.uniform(0.45, 0.75)
    out = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    # Blur: out of focus or hand shake.
    r = rng.random()
    if r < 0.35:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.2)))
    elif r < 0.5:
        k = 5  # PIL kernels are at most 5x5; repeat for a longer shake
        kernel = [0.0] * (k * k)
        horizontal = rng.random() < 0.5
        for i in range(k):
            kernel[(k // 2) * k + i if horizontal else i * k + k // 2] = 1.0 / k
        for _ in range(rng.choice([1, 2])):
            out = out.filter(ImageFilter.Kernel((k, k), kernel, scale=1))
    # Sensor noise.
    if rng.random() < 0.4:
        n = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 10), (out.height, out.width, 3))
        out = Image.fromarray(np.clip(np.asarray(out, np.float32) + n, 0, 255).astype(np.uint8))
    # JPEG compression.
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=rng.randint(35, 85))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def phone_style(photo: Image.Image, mask, backgrounds: list[Path], rng: random.Random) -> Image.Image:
    """A phone-style version of a dataset photo. Plain-background photos get a new, busy
    background; field photos keep theirs and get the zoom-out + camera problems only."""
    if mask is not None and backgrounds:
        bg_path = backgrounds[rng.randrange(len(backgrounds))]
        with Image.open(bg_path) as bg:
            img = composite(photo, mask, bg, rng)
    else:
        img = ImageOps.exif_transpose(photo).convert("RGB")
        img = ImageOps.fit(img, (384, 384), Image.BILINEAR) if min(img.size) > 384 else img
        if rng.random() < 0.6:  # step back a little: leaf smaller, edges reflected
            pad = int(rng.uniform(0.05, 0.25) * img.width)
            arr = np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            img = Image.fromarray(arr)
        w, h = img.size
        img = img.rotate(rng.uniform(-20, 20), resample=Image.BILINEAR)
        img = img.crop((int(w * 0.14), int(h * 0.14), int(w * 0.86), int(h * 0.86)))  # no black corners
    return photometric(img, rng)
