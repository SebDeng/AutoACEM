"""The twin's wave-optical render path: SI state in, a detector fraction per pixel out.

This module and ``twin_samples.AtomicSample`` are the Å/SI boundary: the
twin and the config are SI, the kernel (``physics.wave``) is ångström
inside. Exactly four call sites convert, all through the one shared
``twin_samples.METRE_TO_ANGSTROM`` — ``AtomicSample.world_to_crystal_a``,
which turns the scan coordinates into the crystal's frame,
``AtomicSample.points_to_crystal_a``, which does the same for the
diffraction path's per-position list, ``render``'s pixel-pitch guard
below, and ``illumination_spread``, which converts the configured source
FWHM ONCE on its way into the coherence kernel (the defocus spread and
the drift path need no conversion of their own: the kernel keeps defocus
in metres, and the drift path goes through ``points_to_crystal_a``).
Everything else on this path is already in the kernel's units: cell
lengths and the Nyquist pitch arrive in Å, angles and the high tension are
unit-free either way.

Three caches, each an exact reuse: the S-matrix per structure /
HT / aperture / grid / interpolation (``SMatrixCache``); one whole-supercell
SIGNAL STACK per optical state — every configured segment at once, at the
Nyquist pitch of incoherent imaging, λ/(4α), positions folded into the
supercell period; and, per frame, a periodic bilinear resampling of one row
of that stack onto the requested pixels. Pixels too coarse to resolve the
lattice get the image's mean — the analytic worlds' resolvability guard,
kept. The detector is NOT in the stack's key: seventeen segments are
seventeen integrations of one diffraction pattern, so an all-detector
acquisition is one supercell scan and a whole detector is the sum of its
segments, formed before any counts are drawn (DESIGN §3.15).

The band the S-matrix is built for follows the widest configured detector
at the current camera length, bucketed to ``_THETA_STEP_RAD`` and then
lifted ``_THETA_MARGIN`` clear of it: a detector edge sitting *on* the band
reads several percent high, because our anti-aliasing mask cuts hard where
abTEM's tapers. At the shipped 140 mm default that is a 240 mrad band on a
480 x 480 grid — the one ``packages/optics/tests/validation`` checks against the
oracle, and 1.5x the grid area of the unmargined one. Past
``_THETA_MAX_CAP_RAD`` the request is refused: a shorter camera length than
this table supports is a wave outside the paraxial regime the Fresnel
propagator assumes, on a grid nothing ordinary can hold.

Known bias — PRISM windowing. Interpolation ``f`` truncates each probe's
exit wave to an L/f window, which costs some of the diffuse intensity the
HAADF collects. Measured against abTEM on a monolayer: +6.9% on the mean
HAADF fraction at f = 2 on a 0.5 nm window, 0.16% at f = 1. At the
shipped defaults (supercell (8, 5) ≈ 2.5 × 2.7 nm, f = 4) the window is
≈ 0.6 nm and the *absolute* fraction is biased by a few percent. Relative
contrast — which column is brighter, how contrast moves with defocus and
camera length — is what transfers to the column, and it is unaffected;
budget for f = 2 (4× the S-matrix memory) when an absolute number matters.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from ..config import IlluminationSpread, TwinBackendConfig, find_segment
from ..errors import AdapterError
from ..physics.aberrations import Aberrations, rotate_aberrations
from ..physics.wave.cache import SMatrixCache
from ..physics.wave.coherence import (
    COHERENT,
    Spread,
    combine,
    defocus_spread,
    gaussian_source,
    path_smear,
)
from ..physics.wave.detectors import Annular, Pixelated, Segmented, angular_pixel
from ..physics.wave.grid import Grid
from ..physics.wave.phonons import STILL, Phonons
from ..physics.wave.probe import split_tilt
from ..physics.wave.scan import diffraction_series, scan_signal
from ..physics.wave.smatrix import SMatrix
from ..physics.wave.units import wavelength_a
from .twin_samples import METRE_TO_ANGSTROM

if TYPE_CHECKING:
    from .twin_samples import AtomicSample

#: The grid is built for the largest angle any detector needs, rounded up to
#: this step so a small camera-length change does not rebuild the S-matrix.
_THETA_STEP_RAD = 0.050
#: How far above that the anti-aliasing band is placed. Our band mask cuts
#: hard where abTEM's tapers, so a detector edge sitting *at* the band reads
#: several percent high: on a 203.4 mrad band the HAADF mean ran 4.4 % over
#: the oracle, and 0.16 % under it once the band moved to 240 mrad
#: (packages/optics/tests/validation/test_against_abtem.py). 1.2 buys that margin, and at
#: the shipped 140 mm default it lands exactly on the validated 240 mrad.
_THETA_MARGIN = 1.2
#: The largest band this renderer will build. Beyond it the Fresnel
#: propagator's paraxial assumption no longer holds, and the grid — which
#: grows as theta_max squared — leaves the memory of an ordinary machine
#: behind; no real STEM detector reaches this angle either.
_THETA_MAX_CAP_RAD = 0.30
#: Whole-supercell SIGNAL STACKS (``_stacks``) kept per renderer, keyed by
#: optical state and camera length. The detector is no longer part of the
#: key: one scan yields every configured segment, so an all-detector
#: acquisition is one entry and cannot evict the state the next frame is
#: about to ask for. A stack is one float32 image per signal at the Nyquist
#: pitch: (17, 79, 73) at the shipped default, 383 kB, so eight of them are
#: 3.0 MB. A bigger supercell or a finer pitch scales it, which is what the
#: bound is here for.
_STACK_CACHE_MAX = 8
#: Pixels coarser than this many Nyquist pitches cannot resolve the lattice.
_UNRESOLVED_PITCHES = 2.0


class WaveRenderer:
    """Images one ``AtomicSample`` through the wave kernel for a twin's state."""

    def __init__(
        self, sample: AtomicSample, config: TwinBackendConfig, cache: SMatrixCache
    ) -> None:
        self._sample = sample
        self._config = config
        self._cache = cache
        self._stacks: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._signal_names: tuple[str, ...] = tuple(
            name for geometry in config.detectors for name in geometry.segment_names()
        )
        self._signal_index = {name: row for row, name in enumerate(self._signal_names)}
        self._grids: dict[float, Grid] = {}

    @property
    def sample(self) -> AtomicSample:
        """The atoms this renderer images: the twin's sample, or its damaged window."""
        return self._sample

    @property
    def nyquist_pitch_a(self) -> float:
        return wavelength_a(self._config.ht_v) / (4.0 * self._config.aperture_rad)

    @property
    def signal_names(self) -> tuple[str, ...]:
        """Every segment this renderer integrates, in the order it scans them."""
        return self._signal_names

    @property
    def cached_states(self) -> int:
        """Optical states the signal-stack cache holds — one per supercell scan."""
        return len(self._stacks)

    def _theta_max_rad(self, camera_length_m: float) -> float:
        """The band the S-matrix is built for: the widest detector, plus margin.

        The camera length is bucketed first (``_THETA_STEP_RAD``, so a small
        change reuses the S-matrix) and the margin is applied to the bucket,
        which keeps the band at least ``_THETA_MARGIN`` above every detector
        edge and puts the shipped default on 240 mrad exactly.
        """
        widest = max(self._config.detectors, key=lambda g: g.angles_at(camera_length_m)[1])
        outer = widest.angles_at(camera_length_m)[1]
        bucket = (
            math.ceil(max(outer, self._config.aperture_rad) / _THETA_STEP_RAD) * _THETA_STEP_RAD
        )
        # Rounded to the nanoradian: the band is a cache key through the grid
        # it sizes, so 0.24 must not become 0.24000000000000002 on one
        # machine and 0.239999999999999997 on the next.
        theta = round(_THETA_MARGIN * bucket, 9)
        if theta > _THETA_MAX_CAP_RAD:
            raise AdapterError(
                f"camera length {camera_length_m * 1e3:.1f} mm puts {widest.name} at "
                f"{outer * 1e3:.0f} mrad, which needs a {theta * 1e3:.0f} mrad band — "
                f"past this renderer's {_THETA_MAX_CAP_RAD * 1e3:.0f} mrad cap, where the "
                f"paraxial propagator stops holding and the grid stops fitting in memory. "
                f"Use a longer camera length."
            )
        return theta

    def _grid(self, camera_length_m: float) -> Grid:
        """The kernel grid for this camera length: the band, at the S-matrix's factor.

        One grid serves both paths on purpose. The S-matrix is built on it and
        the direct-multislice diffraction path uses the same one, so a
        Ronchigram and a HAADF frame taken at the same camera length are the
        same wave optics sampled the same way.

        Memoized on the band, not on the camera length: one exposure asks for
        this grid two or three times (the pixels on the record, then the
        series itself), and a renderer's sample and config are both fixed for
        its lifetime — the twin builds a new ``WaveRenderer`` when the sample
        changes — so the grid is a pure function of the band. The band is
        bucketed to ``_THETA_STEP_RAD`` and capped, so the dictionary holds a
        handful of entries however many camera lengths are swept.
        """
        theta = self._theta_max_rad(camera_length_m)
        grid = self._grids.get(theta)
        if grid is None:
            grid = Grid.for_structure(
                self._sample.crystal,
                self._config.ht_v,
                theta,
                multiple_of=self._config.smatrix_interpolation,
            )
            self._grids[theta] = grid
        return grid

    def _crystal_frame(
        self, aberrations: Aberrations, tilt_rad: tuple[float, float]
    ) -> tuple[Aberrations, tuple[float, float]]:
        """The column's aberrations and beam tilt, turned into the crystal's frame.

        Exact for a coherent probe: the grain's rotation is a rotation of the
        aperture plane, so it is a rotation of the aberration coefficients and
        of the tilt vector.
        """
        theta = self._sample.rotation_rad
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        return (
            rotate_aberrations(aberrations, theta),
            (
                cos_t * tilt_rad[0] + sin_t * tilt_rad[1],
                -sin_t * tilt_rad[0] + cos_t * tilt_rad[1],
            ),
        )

    def _smatrix(self, camera_length_m: float) -> SMatrix:
        return self._cache.get_or_build(
            self._sample.crystal,
            self._grid(camera_length_m),
            self._config.ht_v,
            self._config.aperture_rad,
            interpolation=self._config.smatrix_interpolation,
            tilt_headroom_rad=self._config.beam_tilt_headroom_rad,
        )

    def _ring_detectors(self, camera_length_m: float) -> list[Annular | Segmented]:
        """One kernel detector per configured ring, in ``signal_names`` order.

        A ring with one sector is an annulus and contributes one row; a cut
        ring is a ``Segmented`` and contributes its sectors in order. The
        azimuth and the numbering sense come from the ring, never from here —
        but the azimuth is the COLUMN's, and the pattern it cuts is in the
        crystal's frame (``_crystal_frame``), so a rotated sample turns each
        segment by ``-rotation`` into that frame: ``crystal = R(-rho) column``.
        """
        rotation = float(self._sample.rotation_rad)
        detectors: list[Annular | Segmented] = []
        for geometry in self._config.detectors:
            for ring in geometry.rings:
                inner, outer = geometry.angles_at(camera_length_m, ring=ring.name)
                if ring.segments == 1:
                    detectors.append(Annular(inner, outer))
                else:
                    detectors.append(
                        Segmented(
                            ring.segments,
                            inner,
                            outer,
                            ring.azimuth_rad - rotation,
                            ring.clockwise,
                        )
                    )
        return detectors

    def _rows_for(self, detector: str) -> list[int]:
        """Rows of the signal stack a detector name selects: one, or a detector's.

        The table answers both halves. ``config.find_segment`` is the single
        place that decides whether a string names a segment, and
        ``DetectorGeometry.segment_names`` the single place that says which
        segments a detector has — the same call that built ``signal_names``,
        so a row is selected by the name the scan gave it rather than by a
        prefix that happens to match today.
        """
        segment = find_segment(self._config.detectors, detector)
        if segment is not None:
            return [self._signal_index[segment.name]]
        for geometry in self._config.detectors:
            if geometry.name == detector:
                return [self._signal_index[name] for name in geometry.segment_names()]
        raise AdapterError(
            f"no detector or segment named {detector!r} in the twin's table; "
            f"available: {list(self._signal_names)}"
        )

    def supercell_signals(
        self,
        aberrations: Aberrations,
        tilt_rad: tuple[float, float],
        camera_length_m: float,
    ) -> np.ndarray:
        """Every configured segment over the whole supercell: (S, npy, npx) float32.

        One scan, seventeen answers. Computed in the crystal frame: the
        column's aberrations and tilt are turned into it by the sample's
        rotation (exact for a coherent probe). Positions run at the Nyquist
        pitch of incoherent imaging, folded into the supercell period.
        """
        ab, tilt = self._crystal_frame(aberrations, tilt_rad)
        key = (
            round(ab.c1_m, 13),
            round(ab.a1_m.real, 13),
            round(ab.a1_m.imag, 13),
            round(ab.b2_m.real, 13),
            round(ab.b2_m.imag, 13),
            round(ab.a2_m.real, 13),
            round(ab.a2_m.imag, 13),
            round(ab.c3_m, 13),
            round(ab.c5_m, 13),
            round(tilt[0], 9),
            round(tilt[1], 9),
            round(camera_length_m, 6),
            *(round(part, 13) for term in ab.high_orders for part in (term.real, term.imag)),
        )
        hit = self._stacks.get(key)
        if hit is not None:
            self._stacks.move_to_end(key)
            return hit
        smatrix = self._smatrix(camera_length_m)
        lx, ly = self._sample.crystal.cell_a
        p = self.nyquist_pitch_a
        npx = max(4, math.ceil(lx / p))
        npy = max(4, math.ceil(ly / p))
        xs = np.arange(npx) * (lx / npx)
        ys = np.arange(npy) * (ly / npy)
        positions = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
        signals = scan_signal(
            smatrix, positions, ab, self._ring_detectors(camera_length_m), tilt_rad=tilt
        )
        stack = np.asarray(signals, dtype=np.float32).reshape(len(self._signal_names), npy, npx)
        # The cache hands this very array back to every later caller, so it
        # is frozen: one caller's in-place edit would silently rewrite the
        # optical state for all of them.
        stack.setflags(write=False)
        self._stacks[key] = stack
        while len(self._stacks) > _STACK_CACHE_MAX:
            self._stacks.popitem(last=False)
        return stack

    def supercell_image(
        self,
        aberrations: Aberrations,
        tilt_rad: tuple[float, float],
        detector: str,
        camera_length_m: float,
    ) -> np.ndarray:
        """One detector's or segment's whole supercell, (npy, npx) float32 fractions.

        A whole detector is the SUM of its segments, formed here — before
        any counts are drawn — which is what a real detector's electronics
        do. So ``BF-S`` and the sum of its eight frames agree in expectation
        and differ only by shot noise.
        """
        stack = self.supercell_signals(aberrations, tilt_rad, camera_length_m)
        rows = self._rows_for(detector)
        if len(rows) == 1:
            return stack[rows[0]]
        # Not frozen, unlike the cached stack: this sum is built fresh on
        # every call and handed to one caller, so there is nothing for a
        # later reader to have its state rewritten under.
        return np.asarray(stack[rows].sum(axis=0), dtype=np.float32)

    def render(
        self,
        xs_m: np.ndarray,
        ys_m: np.ndarray,
        *,
        aberrations: Aberrations,
        tilt_rad: tuple[float, float],
        detector: str,
        camera_length_m: float,
    ) -> np.ndarray:
        """Detector fraction on the pixel grid (len(ys), len(xs)), float64."""
        image = self.supercell_image(aberrations, tilt_rad, detector, camera_length_m)
        # The coarser axis decides whether the lattice is resolved at all:
        # under alpha tilt the world is sampled at pixel/cos(alpha) along y,
        # so the two pitches differ and only the larger one can alias.
        px_a = (
            max(abs(float(xs_m[1] - xs_m[0])), abs(float(ys_m[1] - ys_m[0]))) * METRE_TO_ANGSTROM
            if len(xs_m) > 1 and len(ys_m) > 1
            else math.inf
        )
        if px_a > _UNRESOLVED_PITCHES * self.nyquist_pitch_a:
            return np.full((len(ys_m), len(xs_m)), float(image.mean()), dtype=np.float64)
        x_a, y_a = self._sample.world_to_crystal_a(xs_m, ys_m)
        lx, ly = self._sample.crystal.cell_a
        npy, npx = image.shape
        fx = (x_a / lx) * npx
        fy = (y_a / ly) * npy
        ix = np.floor(fx).astype(int)
        iy = np.floor(fy).astype(int)
        wx = fx - ix
        wy = fy - iy
        ix %= npx
        iy %= npy
        ix1 = (ix + 1) % npx
        iy1 = (iy + 1) % npy
        img = image.astype(np.float64)
        return (1.0 - wy) * ((1.0 - wx) * img[iy, ix] + wx * img[iy, ix1]) + wy * (
            (1.0 - wx) * img[iy1, ix] + wx * img[iy1, ix1]
        )

    def mean_signal(
        self,
        aberrations: Aberrations,
        tilt_rad: tuple[float, float],
        detector: str,
        camera_length_m: float,
    ) -> float:
        """The supercell's mean detector fraction — what an unresolved field reads."""
        image = self.supercell_image(aberrations, tilt_rad, detector, camera_length_m)
        return float(image.mean())

    def diffraction_pixels(
        self, camera_length_m: float, shape: tuple[int, int], max_angle_rad: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """((dy, dx) of the pattern, (dy, dx) of the camera), radians.

        Both belong on a frame's record: the pattern's own pixel is the
        supercell's lambda/L and the camera's is 2*max_angle/n, and only the
        pair says whether the camera binned the pattern or interpolated it.
        """
        grid = self._grid(camera_length_m)
        pattern = angular_pixel((grid.ny, grid.nx), grid, self._config.ht_v)
        camera = (
            2.0 * float(max_angle_rad) / int(shape[0]),
            2.0 * float(max_angle_rad) / int(shape[1]),
        )
        return pattern, camera

    def beam_tilt_split(
        self,
        tilt_rad: tuple[float, float],
        camera_length_m: float,
        *,
        interpolation: int = 1,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """(aperture, residual, quantum) for one beam tilt, in the COLUMN's frame.

        What actually happened to the illumination, for a frame's record. The
        split is computed in the CRYSTAL's frame — the beam grid is the cell's
        — and the two tilt vectors are rotated back, because a record in the
        crystal's frame would be a number nobody at the column can use. The
        quantum stays a pair along the crystal's own axes, which is what it is.

        ``interpolation`` is 1 for the diffraction path (which always runs at
        f = 1) and ``smatrix_interpolation`` for a scanned signal, so the two
        planes report their own quanta rather than one standing in for both.
        """
        grid = self._grid(camera_length_m)
        lam = wavelength_a(self._config.ht_v)
        f = int(interpolation)
        quantum = (lam * f / grid.lx_a, lam * f / grid.ly_a)
        _ab, crystal_tilt = self._crystal_frame(Aberrations(), tilt_rad)
        aperture, residual = split_tilt(
            crystal_tilt,
            quantum,
            self._config.beam_tilt_headroom_rad,
            aperture_rad=self._config.aperture_rad,
        )
        theta = -self._sample.rotation_rad
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        def to_column(vector: tuple[float, float]) -> tuple[float, float]:
            return (
                cos_t * vector[0] + sin_t * vector[1],
                -sin_t * vector[0] + cos_t * vector[1],
            )

        return to_column(aperture), to_column(residual), quantum

    def phonon_model(self) -> Phonons:
        """The kernel's frozen-phonon average for this config; ``STILL`` unless configured."""
        model = self._config.phonons.kernel()
        assert isinstance(model, Phonons)
        return model

    def illumination_spread(
        self,
        illumination: IlluminationSpread,
        *,
        drift_path_m: tuple[float, float] = (0.0, 0.0),
    ) -> Spread:
        """The kernel quadrature for this config, in the CRYSTAL's frame.

        A Gaussian source is isotropic, so the grain's rotation does not touch
        it; a drift path is a direction and does, through the same
        ``points_to_crystal_a`` every probe position goes through.
        """
        if illumination.is_coherent:
            return COHERENT
        ht_v = self._config.ht_v
        alpha = self._config.aperture_rad
        parts: list[Spread] = []
        if illumination.source_fwhm_m > 0.0:
            parts.append(
                gaussian_source(
                    illumination.source_fwhm_m * METRE_TO_ANGSTROM,
                    illumination.points,
                    ht_v=ht_v,
                    aperture_rad=alpha,
                )
            )
        if illumination.defocus_spread_m > 0.0:
            parts.append(
                defocus_spread(
                    illumination.defocus_spread_m,
                    illumination.points,
                    ht_v=ht_v,
                    aperture_rad=alpha,
                )
            )
        if illumination.exposure_smear and drift_path_m != (0.0, 0.0):
            path = self._sample.points_to_crystal_a(
                np.array([drift_path_m[0]]), np.array([drift_path_m[1]])
            )[0]
            parts.append(
                path_smear(
                    (float(path[0]), float(path[1])),
                    illumination.points,
                    ht_v=ht_v,
                    aperture_rad=alpha,
                )
            )
        return combine(*parts)

    def diffraction(
        self,
        positions_m: np.ndarray,
        *,
        aberrations: Aberrations,
        tilt_rad: tuple[float, float],
        camera_length_m: float,
        max_angle_rad: float,
        shape: tuple[int, int],
        chunk: int = 16,
        spread: Spread = COHERENT,
        phonons: Phonons = STILL,
    ) -> Iterator[np.ndarray]:
        """Camera-grid diffraction patterns for world positions (P, 2) in metres.

        ``phonons`` averages each pattern over frozen displacements of the
        lattice (``config.phonons``, built by :meth:`phonon_model`); at
        ``STILL`` the lattice is the one still crystal, byte for byte.

        Yields (b, ny, nx) float32 blocks of at most ``chunk`` patterns, in
        position order: fractions of the incident beam per camera pixel, so
        the twin turns them into counts with one multiplication. Direct
        multislice, not the S-matrix — the diffraction plane deserves the
        supercell's own angular pixel rather than PRISM's f-times-coarser
        window grid.

        ``spread`` makes the exposure partially coherent; it is built by
        :meth:`illumination_spread` at the caller, so the adapter can put the
        sample count on the frame's record without building it twice.

        A plain function that RETURNS a generator, deliberately not a
        generator function: every refusal below then fires at the call,
        before the caller has committed memory to a 4D dataset, which is the
        same reason :func:`~autoacem.physics.wave.scan.diffraction_series`
        validates eagerly and hands back ``_diffraction_blocks``. Written with
        ``yield`` in this body, the band refusal would arrive on the first
        ``next()`` — after the allocation it exists to prevent.
        """
        ny, nx = int(shape[0]), int(shape[1])
        if ny < 1 or nx < 1:
            raise AdapterError(f"a camera's pixel shape must be positive, got {shape}")
        grid = self._grid(camera_length_m)
        band = grid.theta_max_rad(self._config.ht_v)
        if max_angle_rad > band:
            raise AdapterError(
                f"a camera reaching {max_angle_rad * 1e3:.0f} mrad at "
                f"{camera_length_m * 1e3:.0f} mm is outside the {band * 1e3:.0f} mrad band "
                f"this renderer builds for its detectors — use a longer camera length, or "
                f"a camera with a smaller maximum angle."
            )
        ab, tilt = self._crystal_frame(aberrations, tilt_rad)
        positions_a = self._sample.points_to_crystal_a(positions_m[:, 0], positions_m[:, 1])
        pattern_pixel = angular_pixel((grid.ny, grid.nx), grid, self._config.ht_v)
        blocks = diffraction_series(
            self._sample.crystal,
            grid,
            self._config.ht_v,
            self._config.aperture_rad,
            ab,
            positions_a,
            max_angle_rad,
            tilt_rad=tilt,
            headroom_rad=self._config.beam_tilt_headroom_rad,
            spread=spread,
            phonons=phonons,
            chunk=chunk,
        )
        camera = Pixelated(max_angle_rad)
        # The kernel's pattern is in the CRYSTAL's frame — positions, tilt and
        # aberrations were turned into it above — and a crystal rotated by rho
        # puts its pattern on the camera rotated by rho. Turned back here, so
        # the camera frame is the column's, as the raster's is; then turned by
        # the camera's own rotation from the column (config.camera_rotation_rad,
        # 0 = unmeasured): a fit of this pattern answers
        # rotate_aberrations(truth, +kappa).
        rotation = float(self._sample.rotation_rad) - float(self._config.camera_rotation_rad)

        def on_the_camera() -> Iterator[np.ndarray]:
            for block in blocks:
                resampled, _ = camera.resample(
                    block, pattern_pixel, (ny, nx), rotation_rad=rotation
                )
                yield resampled

        return on_the_camera()

    def clear(self) -> None:
        """Drop every cache: the rendered signal stacks AND the band grids.

        A deliberate flush means all of it. The stacks are the LRU's and evict
        on their own; ``_grids`` is a plain dict keyed by the scattering band,
        which nothing evicts, so a clear that left it behind would keep the
        one cache with no bound on it.
        """
        self._stacks.clear()
        self._grids.clear()


__all__ = ["WaveRenderer"]
