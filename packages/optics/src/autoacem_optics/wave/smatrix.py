"""The scattering matrix (PRISM, Ophus 2017): plane waves through the sample once.

``build_smatrix`` runs every beam inside the aperture through the
multislice as a unit-amplitude plane wave and keeps the exit waves. A
probe's exit wave is then a linear combination with the probe's own
coefficients — defocus, aberrations, tilt and position all live in the
coefficients — so the expensive part is paid once per structure and
aperture and every scan position costs one small matrix product.

With interpolation ``f`` only every f-th beam per axis is kept; the wave
they compose repeats every ``L/f``, so ``reduce`` evaluates it on an
``L/f`` window centred on the position. The window truncation is PRISM's
approximation; ``f = 1`` is exact.

``f`` also buys the memory: ``waves`` costs ``B · ny · nx · 8`` bytes, and
``B`` falls as ``1/f²``. A 63 x 66 Å MoS₂ cell at 80 kV under a 120 mrad
band is 6745 beams on 576², so ``f = 1`` asks 17.9 GB there and 90 GB on a
95 x 99 Å cell, while ``f = 4`` on the same 63 Å cell keeps 425 beams and
asks 1.1 GB. ``f = 1`` is therefore the reference path a test checks
against, not the one the twin scans with.

``waves`` is stored **beams last**, ``(ny, nx, B)``. ``reduce`` copies one
window across every beam per probe position — 7.9 MB at the shipped default,
45 GB for a whole supercell scan — and whether that copy is fast depends
entirely on whether the beams of one pixel are adjacent. Measured on a
laptop (8 x 5 MoS₂, f = 4, 69 beams, a 120 x 120 window): the
gather alone costs 1.02–1.06 ms per position beams-first and 0.28–0.38 ms
beams-last over 6 trials, and the ``reduce`` of a whole supercell scan falls
from 8.0–8.2 s to 3.7–3.9 s, 6 fresh-process runs each (the scan itself, with
the window FFT and the detector reduction, is 4.6–4.7 s — DESIGN §3.13).
Batching the gather without that layout
is a REGRESSION (an einsum over a beams-first chunk runs 1.79–1.86 ms/position),
so the chunk here is a memory bound and not a speed knob.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..aberrations import Aberrations
from .grid import Grid
from .multislice import propagate
from .potential import projected_potential_slices
from .probe import Beams, beam_indices, probe_coefficients, probe_wave
from .structure import Crystal, structure_hash

#: Bytes the window gather in :func:`reduce` may hold at once. The chunk of
#: probe positions is derived from it — ``beams * wy * wx * 8`` bytes per
#: position — so memory is bounded by a number and not by a hand-tuned
#: count that means something different on every grid. It bounds the GATHER
#: TEMPORARY only: a reduce allocates its whole ``(P, wy, wx)`` output up
#: front whatever this says, so chunking the positions themselves stays the
#: caller's job — :func:`~autoacem_optics.wave.scan.scan_signal` does it in
#: 256s. Small on purpose: measured warm on a laptop (10
#: trials each), 8 MB (chunk 1 at the shipped default) runs 0.64–0.66 ms per
#: position and 256 MB (chunk 33) runs 0.88–0.99 ms, because the larger
#: temporaries leave cache. A GPU ``xp`` wants a bigger one.
_GATHER_BUDGET_BYTES: int = 8 * 1024 * 1024


@dataclass(frozen=True, eq=False)
class SMatrix:
    beams: Beams
    #: ``(ny, nx, B)`` complex64 — the exit wave of every beam, BEAMS LAST.
    #: Only :func:`reduce` reads it, and it reads one window across every
    #: beam at a time (see the module docstring).
    waves: Any
    grid: Grid
    ht_v: float
    aperture_rad: float
    structure_hash: str
    slice_thickness_a: float
    #: How far :func:`reduce` may move the lit disc, radians. 0 means the
    #: aperture cannot move and a tilt is the phase-only one this kernel had
    #: before it could; the stored beam set is sized for it, so it is part of
    #: the cache key (cache.smatrix_key).
    tilt_headroom_rad: float = 0.0

    @property
    def window_shape(self) -> tuple[int, int]:
        f = self.beams.interpolation
        return (self.grid.ny // f, self.grid.nx // f)


def _plane_waves(beams: Beams, grid: Grid, rows: slice, *, xp: Any) -> Any:
    """Unit-amplitude exp(2πi g·r) for beams[rows] as a (b, ny, nx) stack."""
    m = beams.m[rows]
    n = beams.n[rows]
    spectrum = xp.zeros((len(m), grid.ny, grid.nx), dtype=xp.complex64)
    spectrum[xp.arange(len(m)), xp.asarray(n), xp.asarray(m)] = 1.0
    return (xp.fft.ifft2(spectrum, axes=(-2, -1)) * (grid.nx * grid.ny)).astype(xp.complex64)


def build_smatrix(
    crystal: Crystal,
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    *,
    interpolation: int = 1,
    slice_thickness_a: float = 1.0,
    tilt_headroom_rad: float = 0.0,
    batch: int = 64,
    xp: Any = np,
) -> SMatrix:
    """Every beam of the aperture through the sample once, kept beams last.

    ``tilt_headroom_rad`` widens the stored beam set to ``alpha + headroom + half a
    quantum's diagonal`` so ONE S-matrix serves every beam tilt inside it: the
    unlit beams stay in the row with a zero coefficient rather than being dropped,
    which keeps the matmul one shape. It is not free — measured on the shipped 8 x 5
    cell at f = 4 (on a laptop): 69 beams and 0.118 GiB at 0 mrad, 191
    beams and 0.328 GiB at 15, 331 beams and 0.568 GiB at 30, the build itself
    1.12-1.14 s, 2.75-2.85 s and 4.84-4.97 s. Every figure here is GiB — ``waves`` is
    ``(ny, nx, B)`` complex64, so 331 beams on a 480**2 grid is 610,099,200 bytes —
    and the seconds are ranges because a wall clock on a shared box is not a digit
    (DESIGN 3.13). The quantum shrinks with f while the band grows, so f = 1 with
    30 mrad of headroom is 4659 beams and 8.0 GiB.

    The build is not the whole bill. :func:`reduce` contracts over the STORED
    width — an unlit beam costs its column in the matmul all the same — so on
    that cell a 2304-position scan takes 1.5 s at headroom 0 against 4.2 s at
    15 mrad, and 4.2 s whether the column is tilted or not. Zero is the default
    and the shipped configuration.
    """
    f = int(interpolation)
    if f < 1:
        raise ValueError("interpolation must be >= 1")
    if grid.nx % f or grid.ny % f:
        raise ValueError(f"grid {grid.nx}x{grid.ny} is not a multiple of interpolation {f}")
    beams = beam_indices(grid, ht_v, aperture_rad, f, headroom_rad=tilt_headroom_rad)
    slices = projected_potential_slices(crystal, grid, slice_thickness_a, xp=xp)
    waves = xp.empty((grid.ny, grid.nx, beams.count), dtype=xp.complex64)
    for start in range(0, beams.count, int(batch)):
        rows = slice(start, min(start + int(batch), beams.count))
        block = propagate(
            _plane_waves(beams, grid, rows, xp=xp), slices, grid, ht_v, slice_thickness_a, xp=xp
        )
        # ``propagate`` works on (b, ny, nx); the transposed assignment is
        # the only place the two layouts meet, and it costs one strided copy
        # of the block rather than a second whole S-matrix.
        waves[:, :, rows] = block.transpose(1, 2, 0)
    return SMatrix(
        beams=beams,
        waves=waves,
        grid=grid,
        ht_v=float(ht_v),
        aperture_rad=float(aperture_rad),
        structure_hash=structure_hash(crystal),
        slice_thickness_a=float(slice_thickness_a),
        tilt_headroom_rad=float(tilt_headroom_rad),
    )


def reduce(
    smatrix: SMatrix,
    positions_a: Any,
    aberrations: Aberrations,
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    gather_bytes: int = _GATHER_BUDGET_BYTES,
    xp: Any = np,
) -> tuple[Any, Any]:
    """Exit-wave windows (P, wy, wx) for probes at ``positions_a`` (P, 2) Å.

    Each window is centred on the position's nearest grid pixel; the
    position's sub-pixel offset from that pixel is exact in the coefficients
    and returned as ``offsets`` (P, 2) Å for callers that shift patterns.
    The offset is wrapped into [−L/2, L/2), so a position in the cell's last
    half-pixel reports the short way back to pixel 0, not a cell length.

    Positions are gathered a chunk at a time — one ``take`` builds the
    chunk's windows contiguously and one ``matmul`` contracts them over the
    beams — with the chunk sized from ``gather_bytes``. That budget bounds
    the gather temporary alone: the ``(P, wy, wx)`` result is allocated in
    full here, 664 MB for a whole shipped-default supercell asked for in one
    call, so chunking the positions is the caller's job and
    :func:`~autoacem_optics.wave.scan.scan_signal` does it in 256s. This is
    the step DESIGN §3.13 measured as the dominant cost of a wave frame;
    measured on a laptop, this ``reduce`` over the whole
    shipped-default supercell (5767 positions, 69 beams, a 120 x 120 window)
    takes 3.7–3.9 s here over 6 runs against 8.0–8.2 s over 6 with a
    beams-first layout and a Python loop; the full ``scan_signal`` over the
    same positions, window FFT and detector reduction included, is 4.6–4.7 s.

    ``tilt_rad`` is the COLUMN's beam tilt. Its disc-moving part is quantised to
    the beam grid and applied by moving the lit aperture inside the stored set;
    the sub-quantum residual stays in ``chi``. With ``tilt_headroom_rad = 0`` the
    aperture cannot move and the whole tilt is the phase-only one, bit for bit.
    """
    grid = smatrix.grid
    wy, wx = smatrix.window_shape
    # The lit disc moves to (the beam-grid's nearest point to) the tilt; the
    # SET does not, so ``beams`` — the width of a coefficient row and of the
    # stored waves — is what it always was.
    aperture = smatrix.beams.at_tilt(tilt_rad)
    beams = aperture.count
    positions = np.array(positions_a, dtype=np.float64).reshape(-1, 2)  # a copy: folded below
    positions[:, 0] %= grid.lx_a
    positions[:, 1] %= grid.ly_a
    c = probe_coefficients(
        aperture,
        smatrix.ht_v,
        aberrations,
        positions,
        window_pixels=wy * wx,
        xp=xp,
    )
    out = xp.empty((len(positions), wy, wx), dtype=xp.complex64)
    offsets = np.empty((len(positions), 2), dtype=np.float64)
    rows_base = np.arange(wy) - wy // 2
    cols_base = np.arange(wx) - wx // 2
    ix = np.round(positions[:, 0] / grid.dx_a).astype(int) % grid.nx
    iy = np.round(positions[:, 1] / grid.dy_a).astype(int) % grid.ny
    offsets[:, 0] = (
        (positions[:, 0] - ix * grid.dx_a + grid.lx_a / 2) % grid.lx_a
    ) - grid.lx_a / 2
    offsets[:, 1] = (
        (positions[:, 1] - iy * grid.dy_a + grid.ly_a / 2) % grid.ly_a
    ) - grid.ly_a / 2
    # A view when ``waves`` is C-contiguous, which is what both producers
    # (``build_smatrix`` and the cache loader) give; ``reshape`` alone would
    # copy the whole S-matrix silently if one ever stopped.
    flat = xp.ascontiguousarray(smatrix.waves).reshape(grid.ny * grid.nx, beams)
    per_position = max(1, beams * wy * wx * 8)
    chunk = max(1, int(gather_bytes) // per_position)
    for start in range(0, len(positions), chunk):
        stop = min(start + chunk, len(positions))
        rows = (rows_base[None, :] + iy[start:stop, None]) % grid.ny
        cols = (cols_base[None, :] + ix[start:stop, None]) % grid.nx
        # One flat index per window pixel, so the copy is a run of ``beams``
        # contiguous complex64 per pixel instead of ``beams`` scattered reads.
        index = xp.asarray((rows[:, :, None] * grid.nx + cols[:, None, :]).reshape(-1))
        window = xp.take(flat, index, axis=0).reshape(stop - start, wy * wx, beams)
        out[start:stop] = xp.matmul(window, c[start:stop, :, None]).reshape(
            stop - start, wy, wx
        )
    return out, offsets


def exit_wave_direct(
    crystal: Crystal,
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    aberrations: Aberrations,
    position_a: tuple[float, float],
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    headroom_rad: float = 0.0,
    slice_thickness_a: float = 1.0,
    xp: Any = np,
) -> Any:
    """One probe through the sample by direct multislice — the reference, and the Ronchigram.

    ``headroom_rad`` lets the tilt move the lit aperture, and so the disc in the
    far field, rather than only the wavefront; a fresh beam set per call makes
    it free here, where the S-matrix path has to store the wider set.
    """
    psi = probe_wave(
        grid,
        ht_v,
        aperture_rad,
        aberrations,
        position_a,
        tilt_rad=tilt_rad,
        headroom_rad=headroom_rad,
        xp=xp,
    )
    slices = projected_potential_slices(crystal, grid, slice_thickness_a, xp=xp)
    return propagate(psi, slices, grid, ht_v, slice_thickness_a, xp=xp)


__all__ = ["SMatrix", "build_smatrix", "exit_wave_direct", "reduce"]
