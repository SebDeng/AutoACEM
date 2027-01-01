"""Synthetic frames with known truth."""

import math

import numpy as np

WEAK_NET = [(70.0, 0.0), (88.0, 75.0), (125.8, 42.5), (97.2, 119.0)]  # radius (px), azimuth (deg)


def add_spot(frame, row, col, height, sigma):
    """One Gaussian, drawn in a local window; nothing when it is off the frame."""
    half = math.ceil(4 * sigma)
    r, c = round(row), round(col)
    if half <= r < frame.shape[0] - half and half <= c < frame.shape[1] - half:
        y, x = np.mgrid[r - half:r + half + 1, c - half:c + half + 1]
        frame[r - half:r + half + 1, c - half:c + half + 1] += height * np.exp(
            -((y - row) ** 2 + (x - col) ** 2) / (2 * sigma ** 2))


def net_pattern(a, b, laue, *, height=60.0, width=15.0, beam=(250.0, 265.0), shape=(512, 512),
                reach=240.0, background=1.0, seed=7, uneven=False):
    """A crystal's pattern: net points under 1/r, brighter on the Laue circle centred at `laue`.

    `uneven` gives each Friedel pair a strength of its own (exponential, mean 1), as the structure
    factors of a real cell do.
    """
    rng, strength = np.random.default_rng(1000 + seed), {}
    frame = np.full(shape, background)
    add_spot(frame, *beam, 5000.0, 2.0)
    laue = np.asarray(laue, dtype=float)
    for h in range(-15, 16):
        for k in range(-15, 16):
            g = h * np.asarray(a) + k * np.asarray(b)
            r = math.hypot(*g)
            if 0 < r < reach:
                own = strength.setdefault(max((h, k), (-h, -k)), rng.exponential() if uneven else 1)
                off = math.hypot(*(g - laue)) - math.hypot(*laue)
                lit = 0.25 + math.exp(-off ** 2 / (2 * width ** 2))
                add_spot(frame, *(g + beam), own * height * lit * 60 / (r + 60), 1.4)
    return np.random.default_rng(seed).poisson(frame).astype(float)


def noisy_frames(with_net, seed, beam=(255.0, 300.0), shape=(512, 512), count=3):
    """Frames of a weak net (or of none) on a camera with column noise and single-pixel hits."""
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    r = np.hypot(y - beam[0], x - beam[1])
    base = 40 * np.exp(-r / 60) + 3
    base[r < 5] += 3000
    out = []
    for _ in range(count):
        f = rng.poisson(base).astype(float) + rng.normal(0, 1.5, shape[1])
        f[rng.integers(0, shape[0], 20), rng.integers(0, shape[1], 20)] += 800
        if with_net:
            for radius, azimuth in WEAK_NET:
                t = math.radians(azimuth)
                for s in (radius, -radius):
                    add_spot(f, beam[0] + s * math.sin(t), beam[1] + s * math.cos(t), 25, 1.5)
        out.append(f)
    return out


def hexagonal_pattern(turns, r100=78.6, beam=(200.0, 210.0), halo=0.0, height=4000.0, seed=3):
    """A pattern on a camera that saturates: a clipped 000 and six spots a ring for each grain's turn (deg)."""
    y, x = np.indices((420, 420))
    r = np.hypot(y - beam[0], x - beam[1])
    frame = 60000 * np.exp(-(r / 9) ** 2) * 3 + halo * np.exp(-r / 80)
    for turn in turns:
        for k in range(6):
            for radius, offset in ((r100, 0), (r100 * math.sqrt(3), 30)):
                t = math.radians(turn + offset + 60 * k)
                add_spot(frame, beam[0] + radius * math.sin(t), beam[1] + radius * math.cos(t),
                         height, 1.8)
    frame += np.random.default_rng(seed).normal(0, 8, frame.shape)
    return np.clip(frame, 0, 65520)
