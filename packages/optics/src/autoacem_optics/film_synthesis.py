"""Seeded reference-conditioned contour quilting, independent of viewport/optics.

New global channel layouts recombine small observed motifs. This is a texture
synthesis model, not a physical deposition simulation or independent specimens.
Based on the overlap/minimum-error-boundary idea of Efros & Freeman (2001):
https://people.eecs.berkeley.edu/~efros/research/quilting.html
Only contour distance is reused; screenshot intensities/noise are never quilted.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np

from .film_reference import _field, reference_observed, reference_provenance, sample_distance

ALGORITHM = "contour-quilting-v1"


def _cut(error: np.ndarray) -> np.ndarray:
    """Keep the old pixels to the left of a minimum-cost top-to-bottom seam."""
    rows, cols = error.shape
    cost = error[0].copy()
    parents = np.zeros((rows, cols), dtype=np.int8)
    for row in range(1, rows):
        choices = np.stack((np.r_[np.inf, cost[:-1]], cost, np.r_[cost[1:], np.inf]))
        direction = np.argmin(choices, axis=0)
        parents[row] = direction - 1
        cost = error[row] + choices[direction, np.arange(cols)]
    path = np.empty(rows, dtype=int)
    path[-1] = int(np.argmin(cost))
    for row in range(rows - 1, 0, -1):
        path[row - 1] = path[row] + parents[row, path[row]]
    return np.arange(cols)[None, :] < path[:, None]


@lru_cache(maxsize=8)
def _source(name: str, pitch_m: float, patch: int):
    field, width, height = _field(name)
    nx, ny = int(width / pitch_m), int(height / pitch_m)
    xs = (np.arange(nx) + 0.5 - nx / 2) * pitch_m
    ys = (np.arange(ny) + 0.5 - ny / 2) * pitch_m
    distance = sample_distance(field, width, height, xs, ys, 0, name) * 1e9
    # All four interpolation neighbours must be observed. An inset also
    # avoids sampling the regularizer's 4 nm reach around an infilled pixel.
    observed = reference_observed(name)
    ix = np.clip(((xs / width + 0.5) * field.shape[1] - 0.5).astype(int), 0, field.shape[1] - 2)
    iy = np.clip(((ys / height + 0.5) * field.shape[0] - 0.5).astype(int), 0, field.shape[0] - 2)
    valid = (
        observed[iy[:, None], ix]
        & observed[iy[:, None] + 1, ix]
        & observed[iy[:, None], ix + 1]
        & observed[iy[:, None] + 1, ix + 1]
    )
    margin = math.ceil(4e-9 / pitch_m)
    padded = np.pad(valid.astype(np.int32), margin)
    summed = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    window = 2 * margin + 1
    valid = (
        summed[window:, window:]
        - summed[:-window, window:]
        - summed[window:, :-window]
        + summed[:-window, :-window]
    ) == window**2
    # Integral image enumerates every wholly observed source window once.
    integral = np.pad(valid.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    counts = (
        integral[patch:, patch:]
        - integral[:-patch, patch:]
        - integral[patch:, :-patch]
        + integral[:-patch, :-patch]
    )
    origins = np.argwhere(counts == patch * patch)
    if not len(origins):
        raise ValueError("synthesis patch does not fit a fully observed source region")
    distance.setflags(write=False)
    origins.setflags(write=False)
    return distance, origins


def validate_synthesis(extent_m: float, pitch_m: float, patch_m: float) -> tuple[int, int]:
    if not all(math.isfinite(v) and v > 0 for v in (extent_m, pitch_m, patch_m)):
        raise ValueError("synthesis extent, pitch and patch must be positive and finite")
    if not 0.5e-9 <= pitch_m <= 2e-9:
        raise ValueError("synthesis pitch must be 0.5--2 nm; the references do not resolve atoms")
    size, patch = math.ceil(extent_m / pitch_m), round(patch_m / pitch_m)
    if not 64 <= size <= 2048:
        raise ValueError("synthesis grid must contain 64--2048 pixels per side")
    if not 16 <= patch <= 256 or patch > size / 3:
        raise ValueError(
            "synthesis patch must be 16--256 pixels and at most one third of the field"
        )
    return size, patch


@lru_cache(maxsize=4)
def synthesized_field(seed: int, reference: str, extent_m: float, pitch_m: float, patch_m: float):
    """A fixed finite world, generated once per seed/settings and cached read-only."""
    size, patch = validate_synthesis(extent_m, pitch_m, patch_m)
    source, origins = _source(reference, pitch_m, patch)
    overlap = patch // 4
    step = patch - overlap
    starts = list(range(0, size - patch + 1, step))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    world = np.zeros((size, size), dtype=np.float32)
    rng = np.random.Generator(np.random.PCG64(seed % (1 << 64)))
    previous_y = previous_x = 0
    for row, y in enumerate(starts):
        top = previous_y + patch - y if row else 0
        for col, x in enumerate(starts):
            left = previous_x + patch - x if col else 0
            chosen = origins[rng.integers(len(origins), size=64)]
            candidates = np.empty((64, patch, patch), dtype=np.float32)
            for i, (sy, sx) in enumerate(chosen):
                part = source[sy : sy + patch, sx : sx + patch]
                part = np.rot90(part, int(rng.integers(4)))
                if rng.integers(2):
                    part = part[:, ::-1]
                candidates[i] = part
            current = world[y : y + patch, x : x + patch]
            # Clip distance inside homogeneous Au: overlap selection should
            # match channel geometry, not the deepest point of a bright island.
            error = (np.clip(candidates, -12, 12) - np.clip(current, -12, 12)) ** 2
            score = np.zeros(64)
            if left:
                score += error[:, :, :left].sum((1, 2))
            if top:
                score += error[:, :top, :].sum((1, 2))
            if top and left:
                score -= error[:, :top, :left].sum((1, 2))
            eligible = np.flatnonzero(score <= score.min() * 1.10 + 1e-8)
            best = int(rng.choice(eligible))
            keep = np.zeros((patch, patch), dtype=bool)
            if left:
                keep[:, :left] |= _cut(error[best, :, :left])
            if top:
                keep[:top, :] |= _cut(error[best, :top, :].T).T
            current[:] = np.where(keep, current, candidates[best])
            previous_x = x
        previous_y = y
    # A fixed, mild contour regularizer removes single-pixel cut kinks.
    weights = np.exp(-0.5 * (np.arange(-3, 4) / 0.7) ** 2)
    weights /= weights.sum()
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (3, 3)
        world = np.apply_along_axis(
            lambda a: np.convolve(a, weights, "valid"), axis, np.pad(world, padding, mode="reflect")
        )
    world = np.asarray(world * 1e-9, dtype="<f4")
    world.setflags(write=False)
    provenance = {
        "model": ALGORITHM,
        "morphology_seed": seed,
        "source_reference": reference,
        "source_fixture_sha256": reference_provenance(reference)["fixture_sha256"],
        "field_sha256": hashlib.sha256(world.tobytes()).hexdigest(),
        "extent_m": size * pitch_m,
        "pixel_size_m": pitch_m,
        "patch_size_px": patch,
        "candidate_count": 64,
        "interpretation": "new arrangement of observed contour motifs; synthetic specimen",
        "unobserved_source_pixels_used": False,
    }
    return world, size * pitch_m, provenance


def synthesized_distance(xs, ys, *, seed, reference, extent_m, pitch_m, patch_m):
    field, extent, _ = synthesized_field(seed, reference, extent_m, pitch_m, patch_m)
    return sample_distance(field, extent, extent, xs, ys, 0, "synthesized Au film")


__all__ = ["synthesized_distance", "synthesized_field", "validate_synthesis"]
