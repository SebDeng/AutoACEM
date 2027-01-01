"""How a crystal's diffraction fades with dose: scans of one field compared, or rows of one scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, edge_radius, find_disc, polar, summed, wavelength_a


@dataclass(frozen=True)
class PatternSummary:
    """One scan's pattern in electrons: the whole field's, and that of each block of positions."""

    whole: np.ndarray
    blocks: np.ndarray
    positions: int
    disc: Disc


def pattern_summary(data: np.ndarray, adu_per_e: float,
                    block: tuple[int, int] = (8, 16)) -> PatternSummary:
    """Sum the patterns over the field and over blocks of (rows, columns) scan positions."""
    by, bx = block
    if min(block) < 1:
        raise ValueError(f"a block of {block} positions holds nothing")
    ny, nx = data.shape[0] // by, data.shape[1] // bx
    if ny * nx < 2:
        raise ValueError(f"a {data.shape[:2]} scan does not hold two blocks of {block}")
    blocks = np.array([[summed(data[i * by:(i + 1) * by, j * bx:(j + 1) * bx]) for j in range(nx)]
                       for i in range(ny)]) / adu_per_e
    whole = summed(data) / adu_per_e
    return PatternSummary(whole, blocks.reshape(-1, *whole.shape),
                          data.shape[0] * data.shape[1], find_disc(whole))


def structure(s: PatternSummary) -> float:
    """How much the disc's pattern varies over the field: the blocks' spread about the mean pattern.

    Inside 0.9 of the disc, binned by 2, with the counting noise's share taken out in quadrature.
    """
    def binned(a: np.ndarray) -> np.ndarray:
        h, w = a.shape[-2] // 2, a.shape[-1] // 2
        return a.reshape(*a.shape[:-2], h, 2, w, 2).sum((-3, -1))

    outside = polar(s.whole.shape, s.disc.y, s.disc.x)[0] >= 0.9 * s.disc.radius
    inside = binned(outside.astype(int)) == 0
    share = binned(s.whole)[inside] / s.whole.sum()
    spread = []
    for block in s.blocks:
        expect = share * block.sum()
        ratio = binned(block)[inside] / expect
        # The block is part of the whole it is compared with, so its noise is smaller by its share.
        noise = np.mean(1 / expect) * (1 - block.sum() / s.whole.sum())
        spread.append(np.sqrt(max(ratio.var() - noise, 0.0)))
    return float(np.mean(spread))


def anisotropy(s: PatternSummary, bins: int = 64) -> float:
    """How uneven the ring just outside the disc is in azimuth, from 2 to 20 px beyond its edge.

    Each azimuth's counts are taken over those the radial mean would give, so a round pattern reads
    zero on any pixel grid. Counting noise is taken out in quadrature. Not a number where the ring
    holds no counts.
    """
    r, phi = polar(s.whole.shape, s.disc.y, s.disc.x)
    outer = min(s.disc.radius + 20, edge_radius(s.whole.shape, s.disc))
    ring = (r > s.disc.radius + 2) & (r < outer)
    if ring.sum() < 8 * bins:
        raise ValueError("the disc leaves no ring of detector around it")
    counts = s.whole[ring]
    shell = np.rint(r[ring]).astype(int)
    size = np.maximum(np.bincount(shell), 1)
    even = (np.bincount(shell, counts) / size)[shell]
    sector = ((phi[ring] + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    expect = np.bincount(sector, even, minlength=bins)
    if not expect.all():
        return float("nan")
    ratio = np.bincount(sector, counts, minlength=bins) / expect
    return float(np.sqrt(max(ratio.var() - np.mean(1 / expect), 0.0)))


def _changed(first: PatternSummary, now: PatternSummary) -> float:
    """The rms relative change of the pattern inside 1.5 disc radii, less the counting noise."""
    near = polar(now.whole.shape, now.disc.y, now.disc.x)[0] < 1.5 * now.disc.radius
    near &= first.whole > 0
    a, b = first.whole[near], now.whole[near]
    ratio = (b / now.whole.sum()) / (a / first.whole.sum()) - 1
    scale = now.whole.sum() / first.whole.sum()
    noise = np.mean(1 / a + 1 / (a * scale))
    return float(np.sqrt(max(np.mean(ratio**2) - noise, 0.0)))


def fading(scans: list[PatternSummary], dose_per_scan: float) -> list[dict]:
    """One row per scan of the same field, in the order taken, against the dose received.

    A crystal fading under the beam shows ``structure`` and ``anisotropy`` falling and ``change``
    (from the first scan) rising. ``outside`` is the share of counts beyond 1.2 disc radii.
    """
    rows = []
    for k, s in enumerate(scans):
        r, _ = polar(s.whole.shape, s.disc.y, s.disc.x)
        rows.append({
            "dose_before": k * dose_per_scan, "dose_after": (k + 1) * dose_per_scan,
            "structure": structure(s), "anisotropy": anisotropy(s),
            "change": _changed(scans[0], s) if k else 0.0,
            "outside": float(s.whole[r > 1.2 * s.disc.radius].sum() / s.whole.sum()),
            "electrons_per_pattern": float(s.whole.sum() / s.positions)})
    return rows


def ring_edges(pattern: np.ndarray, disc: Disc, spacings_a: list[float], mrad_per_px: float,
               kv: float) -> dict[float, float | None]:
    """How sharp the pattern is where each spacing's Bragg discs would end.

    A Bragg disc is the bright-field disc moved by wavelength / d, so its far edge touches the circle
    of radius R + wavelength / d. The value is the median gradient of the log pattern on that circle
    over its median everywhere outside the disc; None where the circle is off the detector, or where
    nothing outside the disc has a gradient.
    """
    r, _ = polar(pattern.shape, disc.y, disc.x)
    if pattern.mean() <= 0:
        raise ValueError("the pattern holds no counts")
    gradient = np.hypot(*np.gradient(np.log(np.clip(pattern, 0, None) + 1e-3 * pattern.mean())))
    outside = (r > disc.radius + 3) & (r < edge_radius(pattern.shape, disc))
    usual = float(np.median(gradient[outside])) if outside.any() else 0.0
    out: dict[float, float | None] = {}
    for d in spacings_a:
        at = disc.radius + wavelength_a(kv) / d / (mrad_per_px * 1e-3)
        on = outside & (np.abs(r - at) < 1)
        out[d] = float(np.median(gradient[on]) / usual) if on.any() and usual > 0 else None
    return out
