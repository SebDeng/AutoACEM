"""Scanned signals from an S-matrix, and the stationary-probe Ronchigram."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from ..aberrations import Aberrations
from .coherence import COHERENT, Spread
from .detectors import (
    Annular,
    Pixelated,
    Segmented,
    angles,
    angular_pixel,
    diffraction_patterns,
)
from .grid import Grid
from .multislice import propagate
from .phonons import STILL, Phonons, configurations
from .potential import projected_potential_slices
from .probe import Beams, beam_indices, probe_coefficients
from .smatrix import SMatrix, exit_wave_direct, reduce
from .structure import Crystal


def scan_signal(
    smatrix: SMatrix,
    positions_a: Any,
    aberrations: Aberrations,
    detector: Annular | Segmented | Sequence[Annular | Segmented],
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    chunk: int = 256,
    xp: Any = np,
) -> Any:
    """Detector fraction per probe position, from ONE pass over the positions.

    One detector: ``(P,)`` for an annulus and ``(P, count)`` for a segmented
    ring — the shape that detector's own ``integrate`` returns.

    A SEQUENCE of detectors: ``(D, P)``, where ``D`` is the sum of their
    ``channels`` and the rows follow the sequence, each segmented detector
    contributing its sectors in order. That is the shape the twin scans
    with: the Panther's seventeen segments are seventeen integrations of one
    diffraction pattern, so they cost one pass between them and not
    seventeen (DESIGN §3.15). The masks are built once, concatenated into a
    ``(D, wy*wx)`` matrix, and each chunk of patterns is reduced by a single
    matmul against it.
    """
    positions = np.asarray(positions_a, dtype=np.float64).reshape(-1, 2)
    theta, phi = angles(smatrix.window_shape, smatrix.grid, smatrix.ht_v, xp=xp)
    if isinstance(detector, (Annular, Segmented)):
        parts = []
        for start in range(0, len(positions), int(chunk)):
            windows, _ = reduce(
                smatrix,
                positions[start : start + int(chunk)],
                aberrations,
                tilt_rad=tilt_rad,
                xp=xp,
            )
            parts.append(
                detector.integrate(diffraction_patterns(windows, xp=xp), theta, phi, xp=xp)
            )
        if not parts:  # an empty scan: let the detector shape its own empty answer
            empty = xp.zeros((0, *smatrix.window_shape), dtype=xp.float32)
            parts.append(detector.integrate(empty, theta, phi, xp=xp))
        return xp.concatenate(parts, axis=0).astype(xp.float32)

    detectors = list(detector)
    if not detectors:
        raise ValueError("scan_signal needs at least one detector")
    channels = sum(int(d.channels) for d in detectors)
    if len(positions) == 0:
        # Nothing will be integrated, and the mask table is the one part of
        # this branch that costs real time whether or not it is used: ~70 ms
        # for the twin's seventeen channels on the shipped window.
        return xp.zeros((channels, 0), dtype=xp.float32)
    weights = xp.concatenate(
        [xp.asarray(d.weights(theta, phi, xp=xp)).reshape(d.channels, -1) for d in detectors],
        axis=0,
    )
    out = xp.empty((weights.shape[0], len(positions)), dtype=xp.float32)
    for start in range(0, len(positions), int(chunk)):
        stop = min(start + int(chunk), len(positions))
        windows, _ = reduce(smatrix, positions[start:stop], aberrations, tilt_rad=tilt_rad, xp=xp)
        flat = diffraction_patterns(windows, xp=xp).reshape(stop - start, -1)
        out[:, start:stop] = weights @ flat.T
    return out


def diffraction_series(
    crystal: Crystal,
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    aberrations: Aberrations,
    positions_a: Any,
    max_angle_rad: float,
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    headroom_rad: float = 0.0,
    spread: Spread = COHERENT,
    phonons: Phonons = STILL,
    slice_thickness_a: float = 1.0,
    chunk: int = 16,
    xp: Any = np,
) -> Iterator[Any]:
    """Cropped diffraction patterns for each probe position, by direct multislice.

    ``phonons`` makes the lattice VIBRATE (:mod:`~autoacem_optics.wave.phonons`):
    every pattern becomes the mean intensity over ``phonons.configurations``
    frozen displacements of the atoms, each with its own projected potential,
    so the cost is one multislice batch per configuration and the yield is
    the thermal diffuse background and the Debye–Waller damping the still
    lattice lacks. At :data:`~autoacem_optics.wave.phonons.STILL` — the
    default — the potential is the one still lattice and the loop is the loop
    it always was, byte for byte.

    Yields ``(b, h, w)`` float32 blocks of at most ``chunk`` patterns, in
    position order, each fftshifted and cropped to ``max_angle_rad`` — the
    generator form because a 4D dataset is exactly the thing that must not be
    held in memory all at once.

    Direct multislice, deliberately, not the S-matrix: the diffraction plane
    deserves the supercell's own angular pixel ``lambda / L``, where PRISM's
    ``L/f`` window would sample it ``f`` times more coarsely and quantise the
    disc edge. The projected potential is computed once for the whole series
    and the probes go through in batches, which is where the cost falls from
    the 5.6 ms per position of a bare :func:`ronchigram` loop, which rebuilds
    the potential and the beams every time, to 2.1 ms at the default chunk and
    1.7 ms at ``chunk = 64`` — the 160 x 144 grid of a 3 x 2 MoS2 cell at
    80 kV under a 200 mrad band (one laptop core).

    ``spread`` makes the exposure PARTIALLY COHERENT: each requested position
    becomes ``spread.samples`` probe states — offset in position, in defocus or
    in both — and the block it yields is their weighted sum, so the yielded
    shape is ``(1, h, w)`` per position and the cost is one multislice batch per
    sample through the SAME projected potential. ``chunk`` then batches the
    SAMPLES of one position rather than the positions. At the default
    :data:`~autoacem_optics.wave.coherence.COHERENT` the loop below is the
    loop it always was, which packages/optics/tests/test_wave_coherence.py asserts by
    ``array_equal`` against the same call without the argument. What decides
    that is the PROPERTY and not the singleton: any one-sample, zero-offset
    ``Spread``, however it was built, is ``is_coherent`` and takes the same
    branch, so it too yields ``chunk``-sized blocks rather than one per
    position.

    ``headroom_rad`` lets ``tilt_rad`` move the lit aperture — and so the disc in
    the pattern — by whole beam-grid steps, the sub-quantum remainder staying in
    ``chi``. The beam set is rebuilt per call on this path, so the headroom costs
    only the beams it adds; at the default of 0 the aperture cannot move and the
    tilt is the phase-only one this function always had.

    Every refusal happens here, at the call, not on the first block: a caller
    sizing a 4D dataset must be refused before it commits memory to it, and a
    generator that only validates when iterated cannot do that. That is why the
    beam set is built here too — it carries the tilt's refusals (a headroom past
    the grid's band, a tilt past the headroom) the way this band check carries
    the camera's, and ``adapters.twin_diffraction`` spends its clock only after
    this call returns.
    """
    positions = np.asarray(positions_a, dtype=np.float64).reshape(-1, 2)
    # Named here rather than left to an AttributeError on ``.is_coherent``
    # inside the generator: ``spread=None`` is the plausible way to write 'no
    # spread', and the refusal has to reach the caller BEFORE it commits memory
    # to a 4D dataset, like the band refusal below.
    if not isinstance(spread, Spread):
        raise TypeError(
            f"spread must be a Spread — pass COHERENT (the default) for a fully coherent "
            f"probe, got {spread!r}"
        )
    if not isinstance(phonons, Phonons):
        raise TypeError(
            f"phonons must be a Phonons — pass STILL (the default) for an unmoved lattice, "
            f"got {phonons!r}"
        )
    if max_angle_rad > grid.theta_max_rad(ht_v):
        raise ValueError(
            f"max angle {max_angle_rad * 1e3:.1f} mrad exceeds the grid's band "
            f"({grid.theta_max_rad(ht_v) * 1e3:.1f} mrad)"
        )
    # One beam set for the whole call — the aperture does not move between
    # positions and the sample does not change between probe states, which is
    # the whole reason N probe states cost N *propagations* and not N
    # simulations. Built HERE rather than in the generator so that a headroom
    # the grid cannot carry, or a tilt past the headroom, refuses the CALL.
    beams = beam_indices(grid, ht_v, aperture_rad, 1, headroom_rad=headroom_rad, tilt_rad=tilt_rad)
    return _diffraction_blocks(
        crystal,
        grid,
        ht_v,
        beams,
        aberrations,
        positions,
        max_angle_rad,
        spread,
        phonons,
        slice_thickness_a,
        int(chunk),
        xp,
    )


def _diffraction_blocks(
    crystal: Crystal,
    grid: Grid,
    ht_v: float,
    beams: Beams,
    aberrations: Aberrations,
    positions: Any,
    max_angle_rad: float,
    spread: Spread,
    phonons: Phonons,
    slice_thickness_a: float,
    chunk: int,
    xp: Any,
) -> Iterator[Any]:
    """The blocks of :func:`diffraction_series`, once its arguments are checked."""
    if len(positions) == 0:
        return
    # One projected potential per frozen configuration — the still lattice is
    # one configuration, and then ``stacks`` is the single potential this
    # function always computed once for the whole series.
    stacks = [
        projected_potential_slices(frozen, grid, slice_thickness_a, xp=xp)
        for frozen in configurations(crystal, phonons)
    ]
    theta, _ = angles((grid.ny, grid.nx), grid, ht_v, xp=xp)
    camera = Pixelated(max_angle_rad)
    # The beams came from the caller-facing function, which built them once for
    # the whole call (``probe_wave`` per position would rebuild the beam indices
    # — a whole-grid meshgrid — every time) and let their refusals reach the
    # caller rather than the first ``next()``.
    rows = xp.asarray(beams.n)
    cols = xp.asarray(beams.m)

    def patterns(block: Any, defocus: Any) -> Any:
        c = probe_coefficients(
            beams,
            ht_v,
            aberrations,
            block,
            defocus_offsets_m=defocus,
            window_pixels=grid.pixels,
            xp=xp,
        )
        spectra = xp.zeros((len(block), grid.ny, grid.nx), dtype=xp.complex64)
        spectra[:, rows, cols] = c
        # ifft2 divides by nx*ny; the coefficients are amplitudes of exp(2πi g·r).
        probes = (xp.fft.ifft2(spectra, axes=(-2, -1)) * (grid.nx * grid.ny)).astype(xp.complex64)
        if len(stacks) == 1:
            exit_waves = propagate(probes, stacks[0], grid, ht_v, slice_thickness_a, xp=xp)
            return camera.crop(diffraction_patterns(exit_waves, xp=xp), theta, xp=xp)
        # Frozen phonons: the same probes through every displaced lattice, the
        # INTENSITIES averaged (incoherent between configurations, coherent
        # within each), accumulated in float64 and cast once.
        summed = None
        for slices in stacks:
            exit_waves = propagate(probes, slices, grid, ht_v, slice_thickness_a, xp=xp)
            part = camera.crop(diffraction_patterns(exit_waves, xp=xp), theta, xp=xp)
            summed = part.astype(xp.float64) if summed is None else summed + part
        return (summed / len(stacks)).astype(xp.float32)

    if spread.is_coherent:
        for start in range(0, len(positions), chunk):
            yield patterns(positions[start : start + chunk], None)
        return
    weights = xp.asarray(spread.weights)
    # A spread with no defocus axis — a source, a drift smear — carries an
    # all-zero defocus column, which multiplies by exactly 1 and so is the same
    # ANSWER but not the same COST: one (samples, beams) complex exponential
    # per chunk for nothing. Ask once, here, not once per chunk.
    defoci = spread.defocus_offsets_m if bool(np.any(spread.defocus_offsets_m)) else None
    for position in positions:
        offsets = position[None, :] + spread.offsets_a
        summed = None
        for start in range(0, spread.samples, chunk):
            stop = min(start + chunk, spread.samples)
            part = patterns(offsets[start:stop], None if defoci is None else defoci[start:stop])
            # float64 accumulation of float32 patterns: the weights promote it,
            # and one cast at the end brings the block back to the float32 a
            # pattern is.
            contribution = (part * weights[start:stop, None, None]).sum(axis=0)
            summed = contribution if summed is None else summed + contribution
        yield summed[None].astype(xp.float32)


def ronchigram(
    crystal: Crystal,
    grid: Grid,
    ht_v: float,
    aperture_rad: float,
    aberrations: Aberrations,
    position_a: tuple[float, float],
    max_angle_rad: float,
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
    headroom_rad: float = 0.0,
    slice_thickness_a: float = 1.0,
    xp: Any = np,
) -> tuple[Any, tuple[float, float]]:
    """The far field of one stationary probe on the crystal, cropped to ``max_angle_rad``.

    Returns the fftshifted pattern (h, w) and its angular pixel ``(dy, dx)``
    in radians.

    The pattern is square in pixels but not in angle: the cell fixes the
    reciprocal step per axis, so ``dy = lambda / Ly`` and ``dx = lambda / Lx``
    differ whenever ``grid.lx_a != grid.ly_a`` (15 % on an a x a*sqrt(3)
    cell). It used to return the x pixel alone, and a caller calibrating both
    axes from that one number overstated every y angle by exactly that ratio.
    """
    if max_angle_rad > grid.theta_max_rad(ht_v):
        raise ValueError(
            f"max angle {max_angle_rad * 1e3:.1f} mrad exceeds the grid's band "
            f"({grid.theta_max_rad(ht_v) * 1e3:.1f} mrad)"
        )
    psi = exit_wave_direct(
        crystal,
        grid,
        ht_v,
        aperture_rad,
        aberrations,
        position_a,
        tilt_rad=tilt_rad,
        headroom_rad=headroom_rad,
        slice_thickness_a=slice_thickness_a,
        xp=xp,
    )
    pattern = diffraction_patterns(psi[None], xp=xp)
    theta, _ = angles((grid.ny, grid.nx), grid, ht_v, xp=xp)
    cropped = Pixelated(max_angle_rad).crop(pattern, theta, xp=xp)[0]
    return cropped, angular_pixel((grid.ny, grid.nx), grid, ht_v)


__all__ = ["diffraction_series", "ronchigram", "scan_signal"]
