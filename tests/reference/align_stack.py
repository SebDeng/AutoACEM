"""Align and average an image stack: the reference ``autoacem.trial.image.judge`` is checked against.

Each frame is aligned to the one before it: first by the field's features coarser than 1 nm, which
no lattice period can alias, then by the lattice's correlation near that.
"""
from __future__ import annotations

import numpy as np


def _coarse(prev: np.ndarray, frame: np.ndarray, px_nm: float, cut_nm: float = 1.0) -> tuple[int, int]:
    """The shift by what is not the lattice: nothing finer than ``cut_nm``, so a period cannot alias it. (dy, dx) px."""
    n0, n1 = prev.shape
    ky = np.fft.fftfreq(n0, d=px_nm)[:, None]
    kx = np.fft.fftfreq(n1, d=px_nm)[None, :]
    keep = np.hypot(kx, ky) < 1.0 / cut_nm
    window = np.outer(np.hanning(n0), np.hanning(n1))
    a = np.fft.fft2(np.fft.ifft2(np.fft.fft2(prev - prev.mean()) * keep).real * window)
    b = np.fft.fft2(np.fft.ifft2(np.fft.fft2(frame - frame.mean()) * keep).real * window)
    c = np.fft.fftshift(np.fft.ifft2(b * np.conj(a)).real)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    return int(iy - n0 // 2), int(ix - n1 // 2)


ALIAS_PX = 8  # the candidates' window, px either way of the coarse guess: a 0.277 nm (110) step is 7.6 px at 36 pm/px; a
              # square window this wide holds at least one whole-cell translation of the true shift for a cell up to ~11 px
TIE = 0.95    # lattice-correlation peaks within this of the best are the true shift or whole cells from it; aliases read lower


def _lattice_cc(prev: np.ndarray, frame: np.ndarray, px_nm: float, cut_nm: float = 1.0) -> np.ndarray:
    """The plain (not whitened) cross-correlation of the two frames' detail finer than ``cut_nm``, centred like the phase one.

    At the true shift every component adds in phase: the sum is all of the lattice's power. At a sublattice alias (a shift that
    maps the strong columns on the strong ones but swaps the two kinds) the weak spots' terms change sign, so it is lower. Phase
    correlation cannot tell them apart: whitening weighs a faint (100) spot as much as a strong (110) one."""
    n0, n1 = prev.shape
    ky = np.fft.fftfreq(n0, d=px_nm)[:, None]
    kx = np.fft.fftfreq(n1, d=px_nm)[None, :]
    fine = np.hypot(kx, ky) >= 1.0 / cut_nm
    window = np.outer(np.hanning(n0), np.hanning(n1))
    a = np.fft.fft2((prev - prev.mean()) * window)
    b = np.fft.fft2((frame - frame.mean()) * window)
    return np.fft.fftshift(np.fft.ifft2(b * np.conj(a) * fine).real)


def _local_maxima(win: np.ndarray, keep: float = 0.2) -> list[tuple[int, int]]:
    """(iy, ix) of the window's local maxima (8 neighbours) over ``keep`` of its highest, strongest first."""
    p = np.pad(win, 1, constant_values=-np.inf)
    centre = p[1:-1, 1:-1]
    is_max = np.ones(win.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= centre >= p[1 + dy : p.shape[0] - 1 + dy, 1 + dx : p.shape[1] - 1 + dx]
    top = win.max()
    pts = [(int(y), int(x)) for y, x in zip(*np.nonzero(is_max & (win >= keep * top)))]
    return sorted(pts, key=lambda q: -win[q])


def align(stack: np.ndarray, max_px: int, px_nm: float | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Each frame to the one before: with ``px_nm``, first the stack's steady drift by what is not the lattice, then the lattice
    near that: the phase correlation's peaks within ``ALIAS_PX``, of which the one with the most lattice correlation wins.

    Without the first step a drift near a lattice period aliases, and the mean loses its (100) spots. The first step alone is not
    enough: a clean thin field has almost nothing coarser than 1 nm, so the coarse guess can be a few px off and the window near it
    can hold a (110) alias. Hence the candidates and the choice by the lattice correlation."""
    acc = stack[0].astype(float).copy()
    total = np.array([0, 0])
    shifts = [(0, 0)]
    # Drift is steady over a stack's 20 s, and one pair's coarse shift can be wrong on a field with little but lattice in it: so
    # the median of the pairs' coarse shifts is every frame's guess.
    if px_nm and len(stack) > 1:
        coarse = np.array([_coarse(stack[k].astype(float), stack[k + 1].astype(float), px_nm) for k in range(len(stack) - 1)])
        velocity = np.round(np.median(coarse, axis=0)).astype(int)
    else:
        velocity = np.array([0, 0])
    prev = stack[0].astype(float)
    for frame in stack[1:]:
        frame = frame.astype(float)
        guess = velocity
        a = np.fft.fft2(prev - prev.mean())
        b = np.fft.fft2(frame - frame.mean())
        r = b * np.conj(a)
        r /= np.abs(r) + 1e-9
        c = np.fft.fftshift(np.fft.ifft2(r).real)
        h, w = c.shape
        cy, cx = h // 2 + guess[0], w // 2 + guess[1]
        if px_nm:
            # The lattice correlation's own peaks in the window: the true shift and whole-cell translations of it read within a
            # few % of each other (a whole cell overlays like columns: harmless to the mean), an alias reads clearly lower (the
            # weak spots' power, twice). Of the peaks within TIE of the best, the one nearest the coarse guess. The phase peak is
            # not used here: the lattice correlation is sharp, and at the phase peak's pixel a true shift 0.8 px away read lower
            # than an alias.
            half = max(max_px, ALIAS_PX)
            lat = _lattice_cc(prev, frame, px_nm)
            win = lat[cy - half : cy + half + 1, cx - half : cx + half + 1]
            peaks = _local_maxima(win)
            near = [q for q in peaks if win[q] >= TIE * win[peaks[0]]]
            iy, ix = min(near, key=lambda q: (q[0] - half) ** 2 + (q[1] - half) ** 2)
        else:  # the lattice alone
            half = max_px
            win = c[cy - half : cy + half + 1, cx - half : cx + half + 1]
            iy, ix = np.unravel_index(np.argmax(win), win.shape)
        total = total + guess + np.array([iy - half, ix - half])
        acc += np.roll(np.roll(frame, -total[0], 0), -total[1], 1)
        shifts.append((int(total[1]), int(total[0])))
        prev = frame
    return acc / len(stack), shifts
