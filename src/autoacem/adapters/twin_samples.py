"""Sample models for the digital twin — the world under the synthetic beam.

The twin's optics (tilt projection, aberrated-probe PSF, Poisson dose) live
in ``adapters.twin``; what sits on the stage lives here, behind the small
``SampleModel`` seam: given the tilt-transformed world coordinates of the
current scan window, a sample renders the noise-free ideal field. The
image worlds (the FIB lift-out carrier, ``HalfGridSample``, has its own
section further down):

- ``NanoparticleSample`` — the original twin world: gaussian blobs
  (cluster + scattered) over the low-amplitude amorphous value-noise
  texture. Its rendering is frozen: the golden hashes pin it.
- ``AuHoleySample`` — Au nanoparticles on holey carbon, the realistic
  fine-tuning demo stage: micron-scale holes in a textured carbon film,
  and nm-scale Au particles with projected-sphere profiles that show
  crystallographic lattice fringes (d111 = 0.2355 nm, d200 = 0.2039 nm)
  once the pixel size resolves them — so a high-magnification view over
  the origin cluster reproduces the classic final C1/A1/B2 touch-up
  experience: residual aberrations wash the fringes anisotropically
  through the probe PSF, and stigmation visibly restores them.
- ``MoS2Sample`` — one grain of monolayer MoS2: a honeycomb of Mo and S2
  columns at atomic resolution, with a sprinkling of sulphur vacancies for
  landmarks, and the flat film it averages to once the pixel pitch stops
  resolving it. The world a parked probe writes on.

Every sample draws its entire world once from ``np.random.default_rng``
at construction; ``render`` is pure, so renders are deterministic for a
given seed and window.

``AtomicSample`` at the foot of the module is the exception that proves the
seam: under ``physics: wave`` the twin needs atoms, not a density, so it
carries a periodic ``Crystal`` and the rotation it is seated at and lets
``adapters.wave_renderer`` do the imaging.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import ContaminationSpec, SampleSpec
from ..physics.hashing import lattice_hash as _lattice_hash
from ..physics.wave.structure import (
    TMD,
    Crystal,
    contamination_fields,
    graphene,
    mapbi3_slab,
    periodic_lattice_distortion,
    place_contamination,
    tmd_monolayer,
    twisted_bilayer,
    with_vacancies,
)
from . import twin_damage
from .twin_vacancies import SulfurVacancies

# -- shared world constants (module contract, not site config) ---------------
_WORLD_HALF_EXTENT_M = 10e-6  # particle centers uniform in +/- this square
# Amorphous background texture: multi-octave 2-D value noise sampled in WORLD
# coordinates, so empty regions still show low-amplitude structure that moves
# correctly with the stage and scales with the field of view. Amplitudes sum
# to ~0.12 — enough texture that grid-atlas tiles are never black, small
# enough that particles still dominate the sharpness metrics.
_BACKGROUND_OCTAVE_FREQS_PER_M = (2e6, 5e6, 11e6)  # ~2, 5, 11 periods per micrometer
_BACKGROUND_OCTAVE_AMPLITUDES = (0.06, 0.04, 0.02)

# -- NanoparticleSample constants (the original twin world) ------------------
# A quarter of the particles cluster near the origin so the initial view is
# never empty — the physical equivalent of an operator centering a region of
# interest before handing over to automation.
_CLUSTER_HALF_EXTENT_M = 0.8e-6
_RADIUS_MIN_M = 10e-9
_RADIUS_MAX_M = 80e-9
_INTENSITY_MIN = 0.5
_INTENSITY_MAX = 1.0
_CULL_SIGMAS = 6.0  # particles beyond this many radii outside the view are skipped

# -- AuHoleySample constants -------------------------------------------------
_CARBON_BASE_LEVEL = 0.25  # holey-carbon film level under the texture
_HOLE_COUNT = 60
_HOLE_RADIUS_MIN_M = 0.3e-6
_HOLE_RADIUS_MAX_M = 1.2e-6
_HOLE_EDGE_FALLOFF_M = 20e-9  # sigmoid edge scale of a hole rim
_HOLE_FLOOR = 0.01  # interior level as a fraction of the carbon field (near vacuum)
_HOLE_EDGE_REACH = 6.0  # falloffs beyond the rim before a hole stops mattering
# Holes keep clear of the origin so the demo cluster always sits on carbon
# (the operator centered a usable region before handing over).
_HOLE_ORIGIN_KEEPOUT_M = 0.5e-6
# Amorphous carbon shows nm-scale salt-and-pepper structure at high mag; the
# shared background octaves top out at ~11 periods/um and are flat DC across
# a 40 nm window. These extra octaves are Au-sample-only (the nanoparticle
# world's rendering is frozen by the golden hashes).
_AU_FINE_TEXTURE_FREQS_PER_M = (250e6, 600e6)  # ~4 nm and ~1.7 nm periods
_AU_FINE_TEXTURE_AMPLITUDES = (0.03, 0.02)
# Same philosophy as the fringe guard: an octave the pixel pitch cannot
# sample cleanly is skipped, never aliased into moiré clouds.
_FINE_TEXTURE_MIN_PX_PER_PERIOD = 2.5
_AU_CLUSTER_HALF_EXTENT_M = 35e-9  # demo cluster: the high-mag FOV is never empty
# Sputtered/colloidal Au sizes are log-normal: many small particles, a few
# large ones — never a uniform draw.
_AU_RADIUS_MIN_M = 1.8e-9
_AU_RADIUS_MAX_M = 10e-9
_AU_RADIUS_MEDIAN_M = 3.6e-9
_AU_RADIUS_LOG_SIGMA = 0.45
# HAADF intensity scales with projected thickness: small particles are dim.
_AU_THICKNESS_EXPONENT = 0.7  # peak brightness ~ (R / R_max)^exp
_AU_INTENSITY_MIN = 0.8
_AU_INTENSITY_MAX = 1.2
_AU_ON_CARBON_FRACTION = 0.85  # scattered particles rejection-sampled onto carbon
# Cluster particles agglomerate side by side, not through each other:
# placement rejects centers closer than this fraction of the radius sum
# (touching and slight overlap survive; deep ghost overlap does not).
_AU_MIN_SEPARATION_FRACTION = 0.75
_REJECTION_MAX_TRIES = 200
# Faceted outlines: real Au particles are cuboctahedra/decahedra, so the
# projected rim is a low-order polygon, not a circle. The radius is modulated
# by 3-fold + 6-fold harmonics plus a weak high-order roughness term, and the
# projected thickness uses a superelliptic profile (1 - u^p)^(1/2): p = 2 is
# the projected sphere, larger p a flatter top with a steeper, facet-like rim.
_FACET_3FOLD_MAX = 0.09
_FACET_6FOLD_MAX = 0.06
_FACET_ROUGHNESS_MAX = 0.025
_FACET_ROUGHNESS_ORDERS = (7, 13)  # rng.integers bounds for the rough harmonic
_PROFILE_POWER_MIN = 2.5
_PROFILE_POWER_MAX = 6.0
_OUTLINE_REACH_FACTOR = 1.2  # bbox margin above R for the modulated rim
# Lattice fringes: Au d-spacings (meters) and per-particle statistics.
_AU_D111_M = 0.2355e-9
_AU_D200_M = 0.2039e-9
_FRINGE_D111_FRACTION = 0.70  # remaining particles carry d200 fringes
_FRINGE_CROSSED_FRACTION = 0.30  # second fringe set at theta + 90 degrees
_FRINGE_NONE_FRACTION = 0.20  # far from any zone axis: no fringes at all
_FRINGE_CONTRAST = 0.45  # fringe amplitude relative to the thickness envelope
# Fringes appear in patches, not wall-to-wall: local bending/thickness takes
# parts of a particle off the diffraction condition. A per-particle value-
# noise envelope gates the fringe term between these bounds.
_DOMAIN_NOISE_FREQS_PER_R = (1.2, 2.6)  # octaves relative to 1/R
_DOMAIN_THRESHOLD = 0.48
_DOMAIN_SOFTNESS = 0.14
_DOMAIN_FLOOR = 0.1  # never fully zero: the tuning metric keeps its signal
# Multiply-twinned particles: two fringe domains split by a chord, second
# orientation rotated by a twin-like angle.
_TWIN_FRACTION = 0.35
_TWIN_ANGLE_MIN_RAD = 0.98  # ~56 degrees
_TWIN_ANGLE_MAX_RAD = 1.31  # ~75 degrees
_TWIN_CHORD_OFFSET_MAX = 0.35  # chord offset as a fraction of R
# Resolvability guard: fringes join the render only when the current pixel
# size samples the spacing with margin (> 3 px per period) — low-mag views
# show smooth particles, exactly like a real microscope.
_FRINGE_MIN_PX_PER_D = 3.0

# -- MoS2Sample constants (the monolayer lattice world) ----------------------
# Monolayer 2H-MoS2 down [001]: a honeycomb of Mo and S2 columns, the
# canonical HAADF Z-contrast test object and the sample a beam-patterning
# demo actually draws on. ``a`` is the in-plane lattice constant; the row
# spacing an FFT answers with is the {100} one, a * sqrt(3) / 2 = 0.2737 nm.
_MOS2_A_M = 0.3160e-9
# Column width. An atomic column images as the probe convolved with thermal
# vibration; 0.045 nm is a plausible aberration-corrected STEM column and,
# more to the point, narrow enough that Mo and S2 stay resolved across the
# 0.182 nm honeycomb bond.
_MOS2_COLUMN_SIGMA_M = 0.045e-9
# HAADF contrast goes roughly as Z^1.7, so one Mo column (Z 42) against two
# stacked S (Z 16) is about 1 : 0.45. Mo is normalized to 1.0, which puts
# this world on the same brightness scale as its siblings.
_MOS2_MO_WEIGHT = 1.0
_MOS2_S2_WEIGHT = 0.45
# The support and contamination a flake sits on: the shared amorphous
# texture, faint enough that columns dominate any sharpness metric.
_MOS2_BACKGROUND_WEIGHT = 0.05
# Periodic images summed per pixel. The render folds each pixel into its own
# unit cell and sums the columns of the 3 x 3 block of cells around it. The
# nearest column that can fall outside that block is a row spacing away
# (a sqrt(3) / 2 = 6.1 sigma), so the truncation is below 1e-8 of a column
# peak and the sum is continuous across every cell border at that level --
# verified against an explicit lattice sum, which it matches to 9e-9.
_MOS2_IMAGE_CELLS = (-1, 0, 1)
# Resolvability guard, the au_holey idea applied to a lattice: below four
# pixels per lattice constant the columns are not sampled, so they are not
# drawn — a survey frame shows the flat film the lattice averages to rather
# than an aliased moire no microscope would produce.
_MOS2_MIN_PX_PER_A = 4.0
# Which hash octave the vacancy draw uses. Distinct from the texture octaves
# (0..2) so a missing column does not correlate with the support under it.
_MOS2_VACANCY_OCTAVE = 7
# Each Mo atom a pore piles on a cell at its edge adds this share of a Mo column's brightness, up
# to this many atoms (the bright clusters at pore edges; ``twin_vacancies``).
_MOS2_EDGE_MO_GAIN = 0.5
_MOS2_EDGE_MO_CAP = 4


class SampleModel(Protocol):
    """What sits on the twin's stage: a pure renderer over world coordinates.

    A sample that draws a lattice (columns, fringes) also offers ``render_lattice(xs, ys)``:
    the field ``render`` draws and the lattice's part of it, ``None`` where none shows. Without
    it, a probe too wide for the raster's kernel images the lattice through the kernel's fold
    and shows a lattice the probe cannot pass (DESIGN §3.36, "When the height is off")."""

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Noise-free ideal field over the given (tilt-transformed) world grid.

        ``xs``/``ys`` are ascending pixel-center coordinates in meters;
        returns float64 of shape ``(len(ys), len(xs))``. Pure: no state
        mutation, no RNG consumption.
        """
        ...


def _separable_noise(
    xs: np.ndarray, ys: np.ndarray, freq_per_m: float, seed: float
) -> np.ndarray:
    """One octave of bilinear value noise in [0, 1) over a separable grid.

    ``xs``/``ys`` are 1-D coordinates (world- or particle-local); the noise
    is a fixed function of position, frequency, and seed — pure and
    deterministic like ``background_texture``, which layers the same
    construction.
    """
    u = xs * freq_per_m
    v = ys * freq_per_m
    iu = np.floor(u)[None, :]
    iv = np.floor(v)[:, None]
    fu = (u - np.floor(u))[None, :]
    fv = (v - np.floor(v))[:, None]
    h00 = _lattice_hash(iu, iv, 0, seed)
    h10 = _lattice_hash(iu + 1.0, iv, 0, seed)
    h01 = _lattice_hash(iu, iv + 1.0, 0, seed)
    h11 = _lattice_hash(iu + 1.0, iv + 1.0, 0, seed)
    low = h00 * (1.0 - fu) + h10 * fu
    high = h01 * (1.0 - fu) + h11 * fu
    return low * (1.0 - fv) + high * fv


def background_texture(xs: np.ndarray, ys: np.ndarray, seed: float) -> np.ndarray:
    """Low-amplitude amorphous texture: multi-octave 2-D value noise.

    Integer-lattice values come from a deterministic hash of
    (ix, iy, octave, seed) and are bilinearly interpolated, so the texture
    is a fixed feature of the world, not of the viewport.
    """
    texture = np.zeros((ys.size, xs.size), dtype=np.float64)
    octaves = zip(_BACKGROUND_OCTAVE_FREQS_PER_M, _BACKGROUND_OCTAVE_AMPLITUDES, strict=True)
    for octave, (freq_per_m, amplitude) in enumerate(octaves):
        u = xs * freq_per_m  # lattice units along x (columns)
        v = ys * freq_per_m  # lattice units along y (rows)
        iu = np.floor(u)[None, :]
        iv = np.floor(v)[:, None]
        fu = (u - np.floor(u))[None, :]
        fv = (v - np.floor(v))[:, None]
        h00 = _lattice_hash(iu, iv, octave, seed)
        h10 = _lattice_hash(iu + 1.0, iv, octave, seed)
        h01 = _lattice_hash(iu, iv + 1.0, octave, seed)
        h11 = _lattice_hash(iu + 1.0, iv + 1.0, octave, seed)
        along_x_low = h00 * (1.0 - fu) + h10 * fu
        along_x_high = h01 * (1.0 - fu) + h11 * fu
        texture += amplitude * (along_x_low * (1.0 - fv) + along_x_high * fv)
    return np.clip(texture, 0.0, None)


class NanoparticleSample:
    """The original twin world: gaussian blobs over the value-noise texture.

    Draw order (clustered centers, scattered centers, radii, intensities) is
    frozen: with the twin's own generator passed in as ``rng`` the rendering
    and the RNG state the twin keeps for shot noise are what the golden
    hashes pin.
    """

    def __init__(
        self,
        seed: int,
        particle_count: int,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self._seed = float(seed)
        if rng is None:
            rng = np.random.default_rng(seed)
        n = particle_count
        n_cluster = max(1, n // 4)
        clustered = rng.uniform(-_CLUSTER_HALF_EXTENT_M, _CLUSTER_HALF_EXTENT_M, size=(n_cluster, 2))
        scattered = rng.uniform(
            -_WORLD_HALF_EXTENT_M, _WORLD_HALF_EXTENT_M, size=(n - n_cluster, 2)
        )
        self._centers = np.concatenate([clustered, scattered], axis=0)
        self._radii = rng.uniform(_RADIUS_MIN_M, _RADIUS_MAX_M, size=n)
        self._intensities = rng.uniform(_INTENSITY_MIN, _INTENSITY_MAX, size=n)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        cx = self._centers[:, 0]
        cy = self._centers[:, 1]
        reach = _CULL_SIGMAS * self._radii
        visible = (
            (cx > xs[0] - reach)
            & (cx < xs[-1] + reach)
            & (cy > ys[0] - reach)
            & (cy < ys[-1] + reach)
        )
        if np.any(visible):
            r = self._radii[visible][:, None]
            amp = self._intensities[visible]
            gx = np.exp(-0.5 * ((xs[None, :] - cx[visible][:, None]) / r) ** 2)
            gy = np.exp(-0.5 * ((ys[None, :] - cy[visible][:, None]) / r) ** 2)
            image = np.einsum("k,ki,kj->ij", amp, gy, gx)
        else:
            image = np.zeros((ys.size, xs.size), dtype=np.float64)
        return image + background_texture(xs, ys, self._seed)

    def projected_thickness_m(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Each blob as a particle 2r thick at its centre, falling off like its render.

        For the TEM physics (``adapters.twin_tem_content``), which needs metres of
        material where ``render`` has a brightness. ``render`` is untouched.
        """
        cx = self._centers[:, 0]
        cy = self._centers[:, 1]
        reach = _CULL_SIGMAS * self._radii
        visible = (
            (cx > xs[0] - reach)
            & (cx < xs[-1] + reach)
            & (cy > ys[0] - reach)
            & (cy < ys[-1] + reach)
        )
        if not np.any(visible):
            return np.zeros((ys.size, xs.size), dtype=np.float64)
        r = self._radii[visible][:, None]
        gx = np.exp(-0.5 * ((xs[None, :] - cx[visible][:, None]) / r) ** 2)
        gy = np.exp(-0.5 * ((ys[None, :] - cy[visible][:, None]) / r) ** 2)
        return np.einsum("k,ki,kj->ij", 2.0 * self._radii[visible], gy, gx)


class AuHoleySample:
    """Au nanoparticles on holey carbon — the realistic fine-tuning stage.

    World: a carbon film at level 0.25 carrying the amorphous texture (plus
    Au-only nm-scale fine octaves, so carbon is grainy at high mag), punched
    by ~60 micron-scale holes (smooth sigmoid rims, near-vacuum interiors).

    Particles are built to survive a microscopist's eye, not a renderer's:
    log-normal sizes (many small, few large, 1.8-10 nm), faceted outlines
    (3-fold/6-fold radius harmonics plus weak roughness — polygonal rims,
    not circles), superelliptic projected-thickness profiles (flat tops with
    facet-steep edges; p = 2 recovers the projected sphere), and HAADF peak
    brightness scaling with thickness so small particles are dim. A quarter
    cluster near the origin with agglomerate spacing (touching allowed, deep
    ghost overlap rejected); of the rest, ~85% are rejection-sampled onto
    carbon and the remainder land anywhere (hole-edge particles are
    realistic).

    Lattice fringes (d111 70% / d200 30%, 20% of particles fringeless) are
    gated by the resolvability guard (pixel size < d/3) and appear in
    *patchy on-zone domains* — a per-particle value-noise envelope — never
    wall-to-wall. ~35% of fringed particles are multiply twinned: two
    domains split by a chord, second orientation rotated by ~56-75 degrees.
    """

    def __init__(self, seed: int, particle_count: int) -> None:
        self._seed = float(seed)
        rng = np.random.default_rng(seed)

        # Holes first: centers uniform over the world, rejected while they
        # would cover the origin keep-out disc (the operator centered a
        # usable carbon region before handing over to automation).
        hole_centers = np.empty((_HOLE_COUNT, 2), dtype=np.float64)
        hole_radii = np.empty(_HOLE_COUNT, dtype=np.float64)
        for i in range(_HOLE_COUNT):
            for _ in range(_REJECTION_MAX_TRIES):
                center = rng.uniform(-_WORLD_HALF_EXTENT_M, _WORLD_HALF_EXTENT_M, size=2)
                radius = rng.uniform(_HOLE_RADIUS_MIN_M, _HOLE_RADIUS_MAX_M)
                if np.hypot(center[0], center[1]) > radius + _HOLE_ORIGIN_KEEPOUT_M:
                    break
            hole_centers[i] = center
            hole_radii[i] = radius
        self._hole_centers = hole_centers
        self._hole_radii = hole_radii

        # Sizes first (log-normal, clipped): the cluster placement needs them
        # to keep agglomerates side by side instead of interpenetrating.
        n = particle_count
        n_cluster = max(1, n // 4)
        n_rest = n - n_cluster
        n_carbon = round(_AU_ON_CARBON_FRACTION * n_rest)
        self._radii = np.clip(
            rng.lognormal(np.log(_AU_RADIUS_MEDIAN_M), _AU_RADIUS_LOG_SIGMA, size=n),
            _AU_RADIUS_MIN_M,
            _AU_RADIUS_MAX_M,
        )

        # Cluster placement with agglomerate spacing: reject centers closer
        # than 0.75 x the radius sum to anything already placed (best effort
        # — the last try stands if the box is genuinely full).
        clustered = np.empty((n_cluster, 2), dtype=np.float64)
        for i in range(n_cluster):
            pos = np.zeros(2)
            for _ in range(_REJECTION_MAX_TRIES):
                pos = rng.uniform(
                    -_AU_CLUSTER_HALF_EXTENT_M, _AU_CLUSTER_HALF_EXTENT_M, size=2
                )
                if i == 0:
                    break
                dist = np.hypot(
                    clustered[:i, 0] - pos[0], clustered[:i, 1] - pos[1]
                )
                min_sep = _AU_MIN_SEPARATION_FRACTION * (
                    self._radii[:i] + self._radii[i]
                )
                if np.all(dist > min_sep):
                    break
            clustered[i] = pos
        on_carbon = np.empty((n_carbon, 2), dtype=np.float64)
        for i in range(n_carbon):
            for _ in range(_REJECTION_MAX_TRIES):
                pos = rng.uniform(-_WORLD_HALF_EXTENT_M, _WORLD_HALF_EXTENT_M, size=2)
                dist = np.hypot(hole_centers[:, 0] - pos[0], hole_centers[:, 1] - pos[1])
                if np.all(dist > hole_radii):
                    break
            on_carbon[i] = pos
        anywhere = rng.uniform(
            -_WORLD_HALF_EXTENT_M, _WORLD_HALF_EXTENT_M, size=(n_rest - n_carbon, 2)
        )
        self._centers = np.concatenate([clustered, on_carbon, anywhere], axis=0)
        self._intensities = rng.uniform(_AU_INTENSITY_MIN, _AU_INTENSITY_MAX, size=n)

        # Faceted-outline and profile parameters, all drawn now (render stays
        # pure): radius harmonics r(phi) = R (1 + a3 cos(3 phi + p3) + ...),
        # and the superelliptic thickness power.
        self._facet3 = rng.uniform(0.02, _FACET_3FOLD_MAX, size=n)
        self._facet3_phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
        self._facet6 = rng.uniform(0.01, _FACET_6FOLD_MAX, size=n)
        self._facet6_phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
        self._rough_amp = rng.uniform(0.005, _FACET_ROUGHNESS_MAX, size=n)
        self._rough_order = rng.integers(*_FACET_ROUGHNESS_ORDERS, size=n)
        self._rough_phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
        self._profile_power = rng.uniform(_PROFILE_POWER_MIN, _PROFILE_POWER_MAX, size=n)

        # Per-particle crystallography, all drawn now so render stays pure.
        self._thetas = rng.uniform(0.0, np.pi, size=n)
        self._d_spacings = np.where(rng.random(n) < _FRINGE_D111_FRACTION, _AU_D111_M, _AU_D200_M)
        self._crossed = rng.random(n) < _FRINGE_CROSSED_FRACTION
        self._fringed = rng.random(n) >= _FRINGE_NONE_FRACTION  # far from zone axis: none
        self._phases = rng.uniform(0.0, 2.0 * np.pi, size=n)
        self._phases_crossed = rng.uniform(0.0, 2.0 * np.pi, size=n)
        # Twinned particles: a chord splits two fringe domains.
        self._twinned = rng.random(n) < _TWIN_FRACTION
        self._twin_delta = rng.uniform(_TWIN_ANGLE_MIN_RAD, _TWIN_ANGLE_MAX_RAD, size=n)
        self._twin_chord_angle = rng.uniform(0.0, np.pi, size=n)
        self._twin_chord_offset = rng.uniform(
            -_TWIN_CHORD_OFFSET_MAX, _TWIN_CHORD_OFFSET_MAX, size=n
        )
        self._twin_phases = rng.uniform(0.0, 2.0 * np.pi, size=n)
        # Per-particle seeds for the on-zone domain envelopes.
        self._domain_seeds = rng.uniform(0.0, 1000.0, size=n)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return self._fields(xs, ys, split=False)[0]

    def render_lattice(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The field :meth:`render` draws, and the part of it the particles' fringes are
        (``None`` where no fringe shows in the frame). The twin images the fringes with the
        probe itself where its kernel cannot hold the probe, as it does a lamella's columns
        (``twin_raster.lattice_transfer``, DESIGN §3.36)."""
        return self._fields(xs, ys, split=True)

    def _fields(
        self, xs: np.ndarray, ys: np.ndarray, *, split: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """The field, and with ``split`` the fringes' part of it once a particle in the frame
        shows them (``None`` until then)."""
        # Resolvability guard input: the actual sampling pitch of this window.
        px = float(abs(xs[1] - xs[0])) if xs.size > 1 else np.inf
        fringes: np.ndarray | None = None

        texture = background_texture(xs, ys, self._seed)
        octaves = zip(
            _AU_FINE_TEXTURE_FREQS_PER_M, _AU_FINE_TEXTURE_AMPLITUDES, strict=True
        )
        for octave, (freq, amplitude) in enumerate(octaves):
            if px < 1.0 / (freq * _FINE_TEXTURE_MIN_PX_PER_PERIOD):
                texture += amplitude * _separable_noise(
                    xs, ys, freq, self._seed + 51.3 + octave
                )
        field = _CARBON_BASE_LEVEL + texture
        field *= self._hole_coverage(xs, ys) * (1.0 - _HOLE_FLOOR) + _HOLE_FLOOR

        cx = self._centers[:, 0]
        cy = self._centers[:, 1]
        reach = self._radii * _OUTLINE_REACH_FACTOR  # modulated rim can exceed R
        visible = np.flatnonzero(
            (cx > xs[0] - reach)
            & (cx < xs[-1] + reach)
            & (cy > ys[0] - reach)
            & (cy < ys[-1] + reach)
        )
        for k in visible:
            radius = self._radii[k]
            span = radius * _OUTLINE_REACH_FACTOR
            i0, i1 = np.searchsorted(xs, (cx[k] - span, cx[k] + span))
            j0, j1 = np.searchsorted(ys, (cy[k] - span, cy[k] + span))
            if i0 >= i1 or j0 >= j1:
                continue
            dx = xs[i0:i1] - cx[k]
            dy = ys[j0:j1] - cy[k]
            rho = np.hypot(dx[None, :], dy[:, None])
            phi = np.arctan2(dy[:, None], dx[None, :])
            # Faceted rim: low-order radius harmonics + weak roughness.
            r_eff = radius * (
                1.0
                + self._facet3[k] * np.cos(3.0 * phi + self._facet3_phase[k])
                + self._facet6[k] * np.cos(6.0 * phi + self._facet6_phase[k])
                + self._rough_amp[k]
                * np.cos(self._rough_order[k] * phi + self._rough_phase[k])
            )
            # Superelliptic projected thickness: flat top, facet-steep edge.
            u = np.clip(rho / r_eff, 0.0, 1.0)
            profile = np.sqrt(np.clip(1.0 - u ** self._profile_power[k], 0.0, None))
            amplitude = np.full_like(profile, self._intensities[k])
            # HAADF brightness follows projected thickness: small particles dim.
            thickness = (radius / _AU_RADIUS_MAX_M) ** _AU_THICKNESS_EXPONENT
            d = self._d_spacings[k]
            if self._fringed[k] and px < d / _FRINGE_MIN_PX_PER_D:
                cos_t = np.cos(self._thetas[k])
                sin_t = np.sin(self._thetas[k])
                along = dx[None, :] * cos_t + dy[:, None] * sin_t
                fringe = np.cos(2.0 * np.pi / d * along + self._phases[k])
                if self._twinned[k]:
                    # Two domains split by a chord: the far side carries the
                    # twin orientation (theta + delta), its own phase.
                    theta2 = self._thetas[k] + self._twin_delta[k]
                    along2 = dx[None, :] * np.cos(theta2) + dy[:, None] * np.sin(theta2)
                    fringe2 = np.cos(2.0 * np.pi / d * along2 + self._twin_phases[k])
                    chord = self._twin_chord_angle[k]
                    side = (
                        dx[None, :] * np.cos(chord) + dy[:, None] * np.sin(chord)
                    ) > self._twin_chord_offset[k] * radius
                    fringe = np.where(side, fringe, fringe2)
                elif self._crossed[k]:  # second set at theta + 90 degrees, same d
                    across = -dx[None, :] * sin_t + dy[:, None] * cos_t
                    fringe = fringe + np.cos(
                        2.0 * np.pi / d * across + self._phases_crossed[k]
                    )
                # Patchy on-zone domains: never wall-to-wall fringes.
                noise = 0.6 * _separable_noise(
                    dx, dy, _DOMAIN_NOISE_FREQS_PER_R[0] / radius, self._domain_seeds[k]
                ) + 0.4 * _separable_noise(
                    dx, dy, _DOMAIN_NOISE_FREQS_PER_R[1] / radius,
                    self._domain_seeds[k] + 11.7,
                )
                envelope = np.clip(
                    (noise - _DOMAIN_THRESHOLD) / _DOMAIN_SOFTNESS, _DOMAIN_FLOOR, 1.0
                )
                term = _FRINGE_CONTRAST * fringe * envelope
                amplitude += term
                if split:
                    if fringes is None:
                        fringes = np.zeros_like(field)
                    fringes[j0:j1, i0:i1] += profile * thickness * term
            field[j0:j1, i0:i1] += profile * thickness * amplitude
        return field, fringes

    def carbon_coverage(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The holey film's coverage in [0, 1], for the TEM physics."""
        return self._hole_coverage(xs, ys)

    def au_thickness_m(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Projected Au thickness, metres: each particle a sphere of its radius.

        The facets and fringes ``render`` draws are left out: the TEM physics
        needs how much gold a pixel holds, not how a HAADF detector sees it.
        """
        out = np.zeros((ys.size, xs.size), dtype=np.float64)
        cx = self._centers[:, 0]
        cy = self._centers[:, 1]
        visible = np.flatnonzero(
            (cx > xs[0] - self._radii)
            & (cx < xs[-1] + self._radii)
            & (cy > ys[0] - self._radii)
            & (cy < ys[-1] + self._radii)
        )
        for k in visible:
            radius = self._radii[k]
            i0, i1 = np.searchsorted(xs, (cx[k] - radius, cx[k] + radius))
            j0, j1 = np.searchsorted(ys, (cy[k] - radius, cy[k] + radius))
            if i0 >= i1 or j0 >= j1:
                continue
            rho2 = (xs[i0:i1][None, :] - cx[k]) ** 2 + (ys[j0:j1][:, None] - cy[k]) ** 2
            out[j0:j1, i0:i1] += 2.0 * np.sqrt(np.clip(radius * radius - rho2, 0.0, None))
        return out

    def _hole_coverage(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Carbon coverage in [0, 1]: ~1 on film, ~0 inside holes, sigmoid rims."""
        coverage = np.ones((ys.size, xs.size), dtype=np.float64)
        reach = self._hole_radii + _HOLE_EDGE_REACH * _HOLE_EDGE_FALLOFF_M
        cx = self._hole_centers[:, 0]
        cy = self._hole_centers[:, 1]
        near = np.flatnonzero(
            (cx > xs[0] - reach)
            & (cx < xs[-1] + reach)
            & (cy > ys[0] - reach)
            & (cy < ys[-1] + reach)
        )
        for k in near:
            r = np.hypot(xs[None, :] - cx[k], ys[:, None] - cy[k])
            # tanh form of the logistic sigmoid: overflow-safe far from the rim.
            coverage *= 0.5 * (
                1.0 + np.tanh(0.5 * (r - self._hole_radii[k]) / _HOLE_EDGE_FALLOFF_M)
            )
        return coverage


class MoS2Sample:
    """A monolayer MoS2 flake: one honeycomb grain, image only.

    The atomic-resolution world. A single grain of monolayer 2H-MoS2 seen
    down [001], rotated by an angle drawn from the seed (the hexagonal
    lattice repeats every 60 degrees, so ``uniform(0, pi/3)`` covers every
    distinct orientation): Mo columns on one sublattice, S2 columns on the
    other — the (1/3, 2/3) site of the primitive cell, one bond length
    a / sqrt(3) away — rendered as analytic gaussian columns weighted 1.0
    and 0.45 by Z contrast. A sprinkling of S vacancies, deterministic in
    the cell index, gives an image landmarks a drift or a park can be
    measured against.

    Rendering is analytic and per pixel: fractional lattice coordinates in
    the rotated basis, folded into the unit cell, summed over the 3 x 3
    block of periodic images around it. So it costs O(pixels) whatever the
    field of view covers, stays pure, and never materializes a column list
    the way a particle world does.

    Resolvability, as on ``AuHoleySample``: a lattice the pixel pitch cannot
    sample (fewer than four pixels per ``a``) is not drawn. The render then
    returns the lattice's own area average — the level a real detector reads
    off an unresolved monolayer — plus the background texture, so a survey
    frame is honest, cheap, and free of moire that is a renderer's artefact
    rather than a fact about the sample.

    The beam knocks out sulfur (DESIGN §3.38, "Damage at dose"): with the dose that damages
    (``dose_e_a2``: a park's and an exposure's always, a frame's only on a world with
    ``dose_from_imaging``, §3.38 "One switch for imaging damage") and the twin's high tension
    (``ht_v``), the electrons knock out bottom sulfur, the one at the exit surface, at
    ``twin_damage``'s cross-section, and an S2 column that loses it becomes one S (half its
    weight) for good. Where they land is
    ``twin_vacancies``': next to each other and in lines along the zigzag rows, starting from
    the grown-in vacancies, not uniformly. Molybdenum stays (at most 8.9 eV at 300 kV). The twin's
    dose ledger also thins the sample where the probe rested (``TwinMicroscope._removal``),
    which is what a park on this world shows.
    """

    def __init__(self, seed: int, vacancy_fraction: float = 0.005) -> None:
        self._seed = float(seed)
        self._vacancy_fraction = float(vacancy_fraction)
        #: The dose that damages each place, e/A^2, on the frame's axes (the twin's account by
        #: its one rule), and the high tension it came at. None: no damage.
        self.dose_e_a2: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
        self.ht_v = 300e3
        #: The bottom sulfur the beam has knocked out, site by site (``twin_vacancies``).
        self.vacancies = SulfurVacancies(seed, grown=self._grown_in)
        rng = np.random.default_rng(seed)
        # The whole world, drawn once: one grain, one orientation.
        self._rotation_rad = float(rng.uniform(0.0, np.pi / 3.0))

    def _grown_in(self, site: tuple[int, int]) -> bool:
        """Whether a site's S2 column is missing from the start (the grown-in vacancies)."""
        h = _lattice_hash(np.array([float(site[0])]), np.array([float(site[1])]),
                          _MOS2_VACANCY_OCTAVE, self._seed)  # fmt: skip
        return bool(h[0] < self._vacancy_fraction)

    def _sulfur_xy(self, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the S2 column of cell (i, j) sits in the stage frame, metres."""
        f, g = i + 1.0 / 3.0, j + 2.0 / 3.0
        gx = (f - 0.5 * g) * _MOS2_A_M
        gy = g * (_MOS2_A_M * math.sqrt(3.0) / 2.0)
        c, s = math.cos(self._rotation_rad), math.sin(self._rotation_rad)
        return c * gx - s * gy, s * gx + c * gy

    def _bring_up(self, xs: np.ndarray, ys: np.ndarray, dose: np.ndarray, cells: set) -> None:
        """Bring the sites of ``cells`` up to the dose the frame's place has had."""
        sites = sorted(cells)
        ii = np.array([c[0] for c in sites], dtype=np.float64)
        jj = np.array([c[1] for c in sites], dtype=np.float64)
        x, y = self._sulfur_xy(ii, jj)
        dx = float(xs[1] - xs[0]) if xs.size > 1 else 1.0
        dy = float(ys[1] - ys[0]) if ys.size > 1 else 1.0
        ix = np.rint((x - xs[0]) / dx).astype(np.int64)
        iy = np.rint((y - ys[0]) / dy).astype(np.int64)
        inside = (ix >= 0) & (ix < xs.size) & (iy >= 0) & (iy < ys.size)
        here = np.zeros(len(sites))
        here[inside] = dose[iy[inside], ix[inside]]
        sigma_a2 = twin_damage.KNOCK_ON["MoS2"].cross_section_m2(self.ht_v) * 1e20
        self.vacancies.advance(sites, here, sigma_a2)

    @property
    def rotation_rad(self) -> float:
        """How this grain is seated — ground truth for a test that measures it."""
        return self._rotation_rad

    @property
    def mean_level(self) -> float:
        """The lattice's area average: what an unresolved frame reads.

        Each column integrates to its weight times 2 pi sigma^2 over a cell
        of area a^2 sqrt(3) / 2, and a vacant site contributes nothing — so
        the flat film the resolvability guard returns is the *same* material
        the resolved render shows, not a level chosen to look right.
        """
        cell_area = _MOS2_A_M**2 * math.sqrt(3.0) / 2.0
        column_area = 2.0 * math.pi * _MOS2_COLUMN_SIGMA_M**2
        weight = _MOS2_MO_WEIGHT + _MOS2_S2_WEIGHT * (1.0 - self._vacancy_fraction)
        return weight * column_area / cell_area

    @staticmethod
    def _column(df: np.ndarray, dg: np.ndarray, two_sigma_sq: float) -> np.ndarray:
        """A gaussian column (df, dg) fractional cells away from each pixel.

        The basis is a1 = a (1, 0), a2 = a (-1/2, sqrt(3)/2), so a fractional
        offset carries into meters as (df - dg/2, dg sqrt(3)/2) * a.
        """
        dx = (df - 0.5 * dg) * _MOS2_A_M
        dy = dg * (_MOS2_A_M * math.sqrt(3.0) / 2.0)
        return np.exp(-(dx * dx + dy * dy) / two_sigma_sq)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        columns, rest = self._layers(xs, ys)
        return rest if columns is None else columns + rest

    def render_lattice(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The field :meth:`render` draws, and the part of it the columns are (``None`` where
        the frame cannot sample the lattice). The twin images the columns with the probe itself
        where its kernel cannot hold the probe, as it does a lamella's
        (``twin_raster.lattice_transfer``, DESIGN §3.36); the support's texture is the rest."""
        columns, rest = self._layers(xs, ys)
        return (rest, None) if columns is None else (columns + rest, columns)

    def _layers(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        """The columns' image, ``None`` on a frame too coarse for the lattice, and the rest of
        the field: the support's texture, and on that coarse frame the lattice's mean."""
        px = float(abs(xs[1] - xs[0])) if xs.size > 1 else np.inf
        background = _MOS2_BACKGROUND_WEIGHT * background_texture(xs, ys, self._seed)
        # The share of sites whose bottom sulfur the dose has knocked out, per pixel.
        gone = None
        if self.dose_e_a2 is not None:
            dose = self.dose_e_a2(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
            if np.any(dose > 0.0):
                gone = twin_damage.lost_share("MoS2", dose, self.ht_v) / twin_damage.KNOCK_ON["MoS2"].most
        if px > _MOS2_A_M / _MOS2_MIN_PX_PER_A:
            if gone is None:
                return None, background + self.mean_level
            cell_area = _MOS2_A_M**2 * math.sqrt(3.0) / 2.0
            column_area = 2.0 * math.pi * _MOS2_COLUMN_SIGMA_M**2
            lost = 0.5 * _MOS2_S2_WEIGHT * (1.0 - self._vacancy_fraction) * gone
            return None, background + self.mean_level - lost * column_area / cell_area

        # Stage frame -> the grain's frame -> fractional lattice coordinates:
        # every pixel becomes a cell index (i, j) plus a position (u, v)
        # inside that cell. The inverse of the basis above.
        cos_t = math.cos(self._rotation_rad)
        sin_t = math.sin(self._rotation_rad)
        grain_x = cos_t * xs[None, :] + sin_t * ys[:, None]
        grain_y = -sin_t * xs[None, :] + cos_t * ys[:, None]
        root3 = math.sqrt(3.0)
        f = grain_x / _MOS2_A_M + grain_y / (_MOS2_A_M * root3)
        g = 2.0 * grain_y / (_MOS2_A_M * root3)
        cell_i = np.floor(f)
        cell_j = np.floor(g)
        u = f - cell_i
        v = g - cell_j

        knocked = None
        porous: set = set()
        piled: dict = {}
        if gone is not None:  # the dose brings the sites in view up; their state is the sample's
            base_i, base_j = cell_i.astype(np.int64), cell_j.astype(np.int64)
            cells = {
                (int(a) + di, int(b) + dj)
                for a, b in set(zip(base_i.ravel().tolist(), base_j.ravel().tolist(), strict=True))
                for di in _MOS2_IMAGE_CELLS
                for dj in _MOS2_IMAGE_CELLS
            }
            self._bring_up(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), dose, cells)
            knocked = {c for c in cells if c in self.vacancies.vacant}
            porous = {c for c in cells if c in self.vacancies.pores}
            piled = {c: n for c, n in self.vacancies.edge_mo.items() if c in cells}
        image = np.zeros((ys.size, xs.size), dtype=np.float64)
        two_sigma_sq = 2.0 * _MOS2_COLUMN_SIGMA_M**2
        for di in _MOS2_IMAGE_CELLS:
            for dj in _MOS2_IMAGE_CELLS:
                here = (cell_i + di) * 1e7 + (cell_j + dj)
                mo = _MOS2_MO_WEIGHT
                if porous:  # a pore took the cell: its Mo and both S are gone
                    mo = mo * ~np.isin(here, _cell_keys(porous))
                if piled:  # the Mo a pore piled on its edge reads brighter
                    extra = np.zeros(here.shape)
                    for c, n in piled.items():
                        extra = extra + min(n, _MOS2_EDGE_MO_CAP) * (here == c[0] * 1e7 + c[1])
                    mo = mo * (1.0 + _MOS2_EDGE_MO_GAIN * extra)
                image += mo * self._column(di - u, dj - v, two_sigma_sq)
                # A vacancy is a property of the site, not of the viewport:
                # the hash of the cell index decides it the same way from
                # every frame that ever covers this cell.
                present = (
                    _lattice_hash(
                        cell_i + di, cell_j + dj, _MOS2_VACANCY_OCTAVE, self._seed
                    )
                    >= self._vacancy_fraction
                )
                weight = _MOS2_S2_WEIGHT * present
                if knocked:  # the bottom sulfur knocked out: one S of the two left
                    weight = weight * (1.0 - 0.5 * np.isin(here, _cell_keys(knocked)))
                if porous:
                    weight = weight * ~np.isin(here, _cell_keys(porous))
                image += weight * self._column(
                    di - u + 1.0 / 3.0, dj - v + 2.0 / 3.0, two_sigma_sq
                )
        if porous:  # over a pore there is nothing, not even the support's texture
            background = background * ~np.isin(cell_i * 1e7 + cell_j, _cell_keys(porous))
        return image, background


def _cell_keys(cells: set) -> np.ndarray:
    """Cell indices as the float keys the render compares against."""
    return np.array([a * 1e7 + b for a, b in cells], dtype=np.float64)


# -- half grid (FIB lift-out carrier) -----------------------------------------
# Twin-world constants for the lamella survey (DESIGN §3.1, scene 2), following
# a common carrier: PELCO FIB Lift-Out grids, Ted Pella 10GM04 or similar. From the public product page: Cu grids 25 µm ± 5 thick; posts
# 60 x 25 x 190 µm (W x D x H); a thin support ridge around the posts (Cu
# variant); each post is labelled by a dot pattern beneath it. The post PITCH
# is not given there, so 450 µm is a stand-in. The scale disproportion is the
# point: the searchable strip is millimetres while the STEM FOV ceiling is
# ~22.4 µm.
_HG_RADIUS_M = 1.525e-3  # 3.05 mm grid diameter
_HG_POST_COUNT = 4  # the 10GM04 format
_HG_POST_PITCH_M = 450e-6  # [?] stand-in, not on the product page
_HG_POST_HEIGHT_M = 190e-6  # vendor: 190 µm above the flat edge
_HG_POST_HALF_WIDTH_M = 30e-6  # vendor: 60 µm wide, rectangular
_HG_RIDGE_WIDTH_M = 12e-6  # the thin ridge around the posts (Cu)
_HG_RIDGE_LEVEL = 0.72  # ridge is support metal: bright, but not full bulk
_HG_EDGE_SOFT_M = 0.4e-6  # metal/vacuum transition width (edge sharpness)
_HG_BULK_LEVEL = 1.0  # HAADF: 25 µm Cu saturates high
_HG_THIN_LEVEL = 0.35  # an electron-transparent lamella window
_HG_DOT_LEVEL = 0.45  # post-label dots: etched, thinner metal, darker
_HG_DOT_RADIUS_M = 6e-6
_HG_DOT_SPACING_M = 20e-6  # center-to-center along the label row
_HG_DOT_ROW_DEPTH_M = 40e-6  # label row sits this far below the flat edge
# A lamella hangs off a tooth's SIDE, never its top face: the lift-out is
# welded to a flank, so it sits on an x = const edge of the
# post, not on the y = const tip. This is the geometry the whole detection
# rung turns on - a search that tiles post tips finds nothing, and a contour
# read along a flank finds a square bump where the flank should be straight.
# The flank it attaches to is the outside of the post *and its support
# ridge*, so the window reaches into vacuum clear of both and is not hidden
# under the brighter ridge. Dimensions are plausible lift-out numbers, not
# measured [?].
# Size: a typical lift-out, 2-5 um wide and at most 10 um long, hung as a
# cantilever, which is the only arrangement that can be imaged: it has to
# reach clear of the post or the beam passes through post AND window and sees
# neither. So the 10 um is the REACH out from the flank and the 2-5 um is the
# extent ALONG it.
_HG_LAMELLA_OUT_M = 10e-6  # reach out from the flank
_HG_LAMELLA_ALONG_MIN_M = 2e-6  # extent along the flank
_HG_LAMELLA_ALONG_MAX_M = 5e-6
_HG_LAMELLA_WELD_M = 1.5e-6  # how far it laps back onto the metal (the weld) [?]
# Where along the post height a weld sits, as a fraction of it. Lift-out
# practice puts it in the upper half, away from the root [?].
_HG_LAMELLA_BAND = (0.45, 0.90)
_HG_TEXTURE_AMPLITUDE = 0.08  # mild mottle so bulk and thin are not flat fields


@dataclass(frozen=True)
class PostSpec:
    """One post, as the measurement sees it: where it stands, how wide, how tall.

    ``x_center_m`` is along the chord from the chord midpoint (``x = 0``),
    which is the same x the measurement scripts report (the disc centre is
    displaced in y only, so their "x from centre" transfers verbatim).
    """

    x_center_m: float
    half_width_m: float
    height_m: float  # above the flat edge


@dataclass(frozen=True)
class GridProfile:
    """A half grid's morphology as data, so worlds are swapped, not rewritten.

    CARRIER frame convention: the flat edge is ``y = 0``, metal fills
    ``y < 0``, and the disc centre sits at ``(0, +chord_offset_m)``.

    MOUNTING convention: rotation is about the DISC CENTRE, not the flat edge.
    ``HalfGridSample`` places that centre at its declared stage-frame mount
    offset, zero by default. The flat edge therefore sits ``chord_offset_m``
    along the negative carrier normal from that offset on a measured world. On
    the vendor stand-in the chord offset is zero, so its edge goes through the
    offset itself.

    What stays module constants above rather than profile fields: ridge, dot
    and lamella geometry, edge softness, material levels — unmeasured on a
    real grid, shared by both worlds, and flagged ``[?]`` where they are
    stand-ins.
    """

    name: str
    disc_radius_m: float
    # Signed: positive puts the disc centre on the VACUUM side (y > 0), so
    # the metal segment is less than half the disc. An estimate on the
    # measured grid: fits of its size spread over 25-230 um.
    chord_offset_m: float
    posts: tuple[PostSpec, ...]  # left to right; post i carries i + 1 label dots
    # Two raised end walls where the grid is held, from |x| = wall_inner_x_m
    # out to the rim, standing wall_height_m above the chord. None = the
    # vendor stand-in world, which ends at the flat edge.
    wall_inner_x_m: float | None
    wall_height_m: float
    provenance: str
    # The disc's BOTTOM is a second flat, parallel to the working edge, this
    # far below it: the cut that lets a half grid stand upright. None = no
    # cut, the disc bottom is the rim (the vendor stand-in).
    bottom_cut_depth_m: float | None = None

    @property
    def chord_half_length_m(self) -> float:
        """Where the flat edge meets the rim: half the chord, not the radius.

        Equal to the radius only when the chord is a diameter — the vendor
        stand-in. Drawing the edge at the radius on a measured world
        overshoots the rim by the sagitta's worth (~4 um at 110 um offset,
        but the principle is what the overlay is for).
        """
        return math.sqrt(max(self.disc_radius_m**2 - self.chord_offset_m**2, 0.0))


VENDOR_STANDIN = GridProfile(
    name="vendor",
    disc_radius_m=_HG_RADIUS_M,
    chord_offset_m=0.0,
    posts=tuple(
        PostSpec(
            x_center_m=(i - (_HG_POST_COUNT - 1) / 2.0) * _HG_POST_PITCH_M,
            half_width_m=_HG_POST_HALF_WIDTH_M,
            height_m=_HG_POST_HEIGHT_M,
        )
        for i in range(_HG_POST_COUNT)
    ),
    wall_inner_x_m=None,
    wall_height_m=0.0,
    provenance=(
        "the public product page + stand-ins: 450 um pitch flagged [?], "
        "all posts 60 um wide, edge through the disc centre, no end walls. "
        "Its renders must keep reproducing bit-for-bit."
    ),
)

# A real 10GM04, measured from a calibrated micrograph
# (scripts/measure_grid_image.py). The posts are NOT evenly pitched: an inner
# pair stands 201 um apart and an outer pair further out, so nothing here may
# be derived from a pitch.
MEASURED_10GM04 = GridProfile(
    name="measured-10gm04",
    disc_radius_m=1498.5e-6,  # 2.997 mm measured against a 3.05 nominal
    chord_offset_m=110e-6,  # on the vacuum side
    posts=(
        PostSpec(x_center_m=-456e-6, half_width_m=55e-6, height_m=174e-6),
        PostSpec(x_center_m=-101e-6, half_width_m=25.5e-6, height_m=181e-6),
        PostSpec(x_center_m=100e-6, half_width_m=28e-6, height_m=178e-6),
        PostSpec(x_center_m=454e-6, half_width_m=54e-6, height_m=167e-6),
    ),
    wall_inner_x_m=1075e-6,
    wall_height_m=380e-6,
    provenance=(
        "measured on a real 10GM04 from a calibrated micrograph. The "
        "120-degree notch on the wide posts is not modelled; ridge, dots "
        "and lamella dimensions remain the shared stand-ins."
    ),
    bottom_cut_depth_m=1174e-6,
)

_GRID_PROFILES = {profile.name: profile for profile in (VENDOR_STANDIN, MEASURED_10GM04)}


def grid_profile(name: str) -> GridProfile:
    """The one place a carrier name becomes geometry.

    Everything that lets a caller choose a world — ``TwinBackendConfig``,
    ``Scenario``, the GUI pickers, the sweep scripts — resolves through
    here, so the set of worlds that exist is this dictionary and nowhere
    else.
    """
    try:
        return _GRID_PROFILES[name]
    except KeyError:
        known = ", ".join(sorted(_GRID_PROFILES))
        raise ValueError(f"unknown carrier profile {name!r} — the worlds are: {known}") from None


def grid_profile_digest(profile: GridProfile) -> str:
    """Canonical SHA-256 identity of the exact declared profile payload."""
    payload = {
        "schema": "autoacem.grid-profile",
        "version": 1,
        "profile": asdict(profile),
    }
    canonical = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OrientedBox:
    """A ground-truth rectangle that need not be parallel to a stage axis.

    An axis-aligned box cannot describe a rotated post without inflating it —
    a 60 x 190 um post at 30 degrees presents a hull of 2.51x its own area, and
    scoring through that hull credits frames that touched nothing. So ground
    truth carries the rectangle itself: a centre, a half-extent along its own
    axis, a half-extent across it, and that axis as a unit vector.
    """

    cx: float
    cy: float
    half_u: float
    half_v: float
    ux: float
    uy: float

    def corners(self) -> tuple[tuple[float, float], ...]:
        """The four corners, stage frame, counter-clockwise from (-u, -v)."""
        vx, vy = -self.uy, self.ux
        return tuple(
            (
                self.cx + su * self.half_u * self.ux + sv * self.half_v * vx,
                self.cy + su * self.half_u * self.uy + sv * self.half_v * vy,
            )
            for su, sv in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
        )

    def aabb(self) -> tuple[float, float, float, float]:
        """The axis-aligned hull — a drawing convenience, never a scoring test."""
        xs = [px for px, _ in self.corners()]
        ys = [py for _, py in self.corners()]
        return (min(xs), min(ys), max(xs), max(ys))


class HalfGridSample:
    """A PELCO FIB lift-out half grid: posts on the flat edge, labelled by dots.

    Geometry (world coordinates, meters): the metal half-disc occupies
    ``y < 0`` with its flat edge along ``y = 0``; rectangular posts protrude
    upward (+y) at a fixed pitch centred on ``x = 0``, each surrounded by a
    thin support ridge; beneath post ``i`` a row of ``i + 1`` etched dots
    labels it — the feature that lets a navigator identify *which* post a
    single frame is under. HAADF levels: vacuum ~0, bulk ~1, thin window and
    dots in between — the classes the carrier classifier must separate.

    **A lamella is welded to a post's flank, not its tip.**
    It is a cantilever of thin material hanging off an ``x = const`` edge of
    a post: 10 um out into vacuum past the support ridge, only 2-5 um along
    the flank, welded ~1.5 um back onto the metal. Nothing
    sits on the ``y = const`` top face. So the feature to hunt is a *narrow
    bump on a vertical silhouette* — a couple of microns of a 190 um flank —
    and a rung that tiles post tips images nothing at all.

    Which posts carry lamellae, which flank each is on, and how far up that
    flank it sits are all deterministic in the seed, so a survey test can
    assert against known ground truth.
    """

    def __init__(
        self,
        seed: int,
        lamella_count: int,
        rotation_rad: float = 0.0,
        profile: GridProfile = VENDOR_STANDIN,
        mount_offset_x_m: float = 0.0,
        mount_offset_y_m: float = 0.0,
    ) -> None:
        self._rot = float(rotation_rad)
        self._cos_rot = math.cos(self._rot)
        self._sin_rot = math.sin(self._rot)
        self._mount_offset_x_m = float(mount_offset_x_m)
        self._mount_offset_y_m = float(mount_offset_y_m)
        if not math.isfinite(self._mount_offset_x_m) or not math.isfinite(self._mount_offset_y_m):
            raise ValueError("mount offsets must be finite")
        self._seed = float(seed)
        self._profile = profile
        rng = np.random.default_rng(seed)
        count = int(np.clip(lamella_count, 0, len(profile.posts)))
        self._post_x = np.array([spec.x_center_m for spec in profile.posts])
        carriers = rng.permutation(len(profile.posts))[:count]
        self._lamella_posts = carriers
        # Which flank, and how far up it: -1 is the left face, +1 the right.
        # The height draw is a FRACTION of the post, multiplied out per post
        # below — the RNG consumption is identical across profiles, so the
        # seed decides which posts carry windows, not the geometry.
        self._lamella_side = rng.choice(np.array([-1.0, 1.0]), size=count)
        self._lamella_y_frac = rng.uniform(
            _HG_LAMELLA_BAND[0], _HG_LAMELLA_BAND[1], size=count
        )
        self._lamella_along = rng.uniform(
            _HG_LAMELLA_ALONG_MIN_M, _HG_LAMELLA_ALONG_MAX_M, size=count
        )
        #: Whether ``render`` draws each lamella as its flat window. A subclass that draws
        #: its own lamellae (``twin_lamella.LamellaHalfGrid``) turns it off.
        self._draw_windows = True

    @property
    def profile(self) -> GridProfile:
        """The morphology this world was built from."""
        return self._profile

    def _lamella_center_y_m(self, index: int) -> float:
        """Window centre height: the drawn fraction of ITS post's height."""
        post = self._profile.posts[int(self._lamella_posts[index])]
        return float(self._lamella_y_frac[index]) * post.height_m

    @property
    def post_sites(self) -> list[tuple[float, int]]:
        """Ground truth for tests: (x center, dot count) per post, left to right.

        Guarded like its siblings ``post_boxes`` and ``lamella_boxes``: the
        x values here are carrier-frame with no y at all, so on a rotated
        carrier they are not stage coordinates of anything.
        """
        if self._rot != 0.0:
            raise ValueError(
                "post_sites reports carrier-frame x centres with no y, and this "
                f"carrier is seated at {math.degrees(self._rot):.1f} degrees — "
                "use post_shapes, whose centres (cx, cy) are stage-frame at any "
                "rotation; the dot count for post i is i + 1"
            )
        return [(float(x), i + 1) for i, x in enumerate(self._post_x)]

    def _to_stage(self, x: float, y: float) -> tuple[float, float]:
        """Carrier-frame point -> stage frame. The inverse of render's transform.

        The mount rotates about the DISC CENTRE, then translates that centre
        to the declared stage-frame offset. A zero translation keeps the
        vendor world bit-identical to the old edge-through-origin anchoring.
        """
        off = self._profile.chord_offset_m
        yc = y if off == 0.0 else y - off
        c, s = self._cos_rot, self._sin_rot
        return (
            c * x - s * yc + self._mount_offset_x_m,
            s * x + c * yc + self._mount_offset_y_m,
        )

    def carrier_silhouette_m(
        self, *, rim_samples: int = 361
    ) -> tuple[tuple[float, float], ...]:
        """Return the complete mounted carrier boundary as a closed stage polyline.

        The boundary is constructed only from profile morphology in the
        carrier frame: rim arcs, chord, optional bottom cut and end walls,
        plus every post's own measured width and height. Ridge, dots and
        lamellae are deliberately absent. Every completed carrier-frame point
        passes through :meth:`_to_stage` exactly once, so arbitrary seating and
        mount translation cannot inflate the geometry into an axis-aligned
        hull.
        """
        if isinstance(rim_samples, bool) or not isinstance(rim_samples, int):
            raise TypeError("rim_samples must be an integer")
        if rim_samples < 8:
            raise ValueError("rim_samples must be at least eight")

        profile = self._profile

        def reject_profile(reason: str) -> None:
            raise ValueError(f"invalid carrier silhouette profile: {reason}")

        radius = profile.disc_radius_m
        offset = profile.chord_offset_m
        if not math.isfinite(radius) or radius <= 0.0:
            reject_profile("disc radius must be positive and finite")
        if not math.isfinite(offset) or abs(offset) >= radius:
            reject_profile("chord must cross the disc at two distinct points")
        if not math.isfinite(self._rot):
            reject_profile("carrier rotation must be finite")

        half_chord = math.sqrt(radius**2 - offset**2)
        wall_inner = profile.wall_inner_x_m
        wall_outer: float | None = None
        if wall_inner is None:
            if not math.isfinite(profile.wall_height_m) or profile.wall_height_m != 0.0:
                reject_profile("wall height requires an inner wall position")
            top_left_x = -half_chord
            top_right_x = half_chord
        else:
            wall_height = profile.wall_height_m
            if not math.isfinite(wall_inner) or not 0.0 < wall_inner < half_chord:
                reject_profile("inner wall position must lie strictly inside the chord")
            if not math.isfinite(wall_height) or wall_height <= 0.0:
                reject_profile("wall height must be positive and finite")
            wall_radicand = radius**2 - (wall_height - offset) ** 2
            if wall_radicand <= 0.0:
                reject_profile("wall top does not intersect the rim at two points")
            wall_outer = math.sqrt(wall_radicand)
            if wall_outer <= wall_inner:
                reject_profile("wall top does not reach outward from its inner edge")
            top_left_x = -wall_inner
            top_right_x = wall_inner

        bottom_x: float | None = None
        if profile.bottom_cut_depth_m is not None:
            bottom_depth = profile.bottom_cut_depth_m
            if not math.isfinite(bottom_depth) or bottom_depth <= 0.0:
                reject_profile("bottom cut depth must be positive and finite")
            bottom_radicand = radius**2 - (bottom_depth + offset) ** 2
            if bottom_radicand <= 0.0:
                reject_profile("bottom cut does not intersect the rim at two points")
            bottom_x = math.sqrt(bottom_radicand)

        ordered_posts = sorted(profile.posts, key=lambda item: item.x_center_m)
        previous_right = top_left_x
        for post in ordered_posts:
            if not isinstance(post, PostSpec):
                reject_profile("every post must be a PostSpec")
            if not all(
                math.isfinite(value)
                for value in (post.x_center_m, post.half_width_m, post.height_m)
            ):
                reject_profile("post geometry must be finite")
            if post.half_width_m <= 0.0 or post.height_m <= 0.0:
                reject_profile("post width and height must be positive")
            left = post.x_center_m - post.half_width_m
            right = post.x_center_m + post.half_width_m
            if left <= previous_right:
                reject_profile("posts must be separated by a positive working-edge gap")
            if right >= top_right_x:
                reject_profile("posts must lie strictly inside the working edge")
            previous_right = right

        carrier_path: list[tuple[float, float]] = [(-half_chord, 0.0)]

        def append_point(x_m: float, y_m: float) -> None:
            point = (float(x_m), float(y_m))
            if point != carrier_path[-1]:
                carrier_path.append(point)

        def append_clockwise_arc(
            start_angle: float,
            end_angle: float,
            end_point: tuple[float, float],
        ) -> None:
            while end_angle >= start_angle:
                end_angle -= 2.0 * math.pi
            segment_count = max(
                1,
                math.ceil(
                    (start_angle - end_angle)
                    / (2.0 * math.pi)
                    * (rim_samples - 1)
                ),
            )
            for angle in np.linspace(start_angle, end_angle, segment_count + 1)[1:-1]:
                append_point(radius * math.cos(angle), offset + radius * math.sin(angle))
            append_point(*end_point)

        if wall_inner is not None:
            wall_height = profile.wall_height_m
            assert wall_outer is not None
            append_clockwise_arc(
                math.atan2(-offset, -half_chord),
                math.atan2(wall_height - offset, -wall_outer),
                (-wall_outer, wall_height),
            )
            append_point(-wall_inner, wall_height)
            append_point(-wall_inner, 0.0)
            top_left_x = -wall_inner
            top_right_x = wall_inner

        for post in ordered_posts:
            left = post.x_center_m - post.half_width_m
            right = post.x_center_m + post.half_width_m
            append_point(left, 0.0)
            append_point(left, post.height_m)
            append_point(right, post.height_m)
            append_point(right, 0.0)
        append_point(top_right_x, 0.0)

        if wall_inner is not None:
            wall_height = profile.wall_height_m
            assert wall_outer is not None
            append_point(wall_inner, wall_height)
            append_point(wall_outer, wall_height)
            append_clockwise_arc(
                math.atan2(wall_height - offset, wall_outer),
                math.atan2(-offset, half_chord),
                (half_chord, 0.0),
            )

        right_chord_angle = math.atan2(-offset, half_chord)
        if profile.bottom_cut_depth_m is None:
            append_clockwise_arc(
                right_chord_angle,
                math.atan2(-offset, -half_chord),
                carrier_path[0],
            )
        else:
            bottom_y = -profile.bottom_cut_depth_m
            assert bottom_x is not None
            append_clockwise_arc(
                right_chord_angle,
                math.atan2(bottom_y - offset, bottom_x),
                (bottom_x, bottom_y),
            )
            append_point(-bottom_x, bottom_y)
            append_clockwise_arc(
                math.atan2(bottom_y - offset, -bottom_x),
                math.atan2(-offset, -half_chord),
                carrier_path[0],
            )

        return tuple(self._to_stage(x_m, y_m) for x_m, y_m in carrier_path)

    @property
    def post_shapes(self) -> list[OrientedBox]:
        """Ground truth: each post as the rectangle it actually is."""
        shapes: list[OrientedBox] = []
        for spec in self._profile.posts:
            half_height = spec.height_m / 2.0
            cx, cy = self._to_stage(spec.x_center_m, half_height)
            shapes.append(
                OrientedBox(
                    cx=cx,
                    cy=cy,
                    half_u=spec.half_width_m,
                    half_v=half_height,
                    ux=self._cos_rot,
                    uy=self._sin_rot,
                )
            )
        return shapes

    @property
    def wall_shapes(self) -> list[OrientedBox]:
        """Ground truth: the two end walls, where the profile has them.

        No recipe has a term for a wall: ``map_carrier_edge`` would read
        one as a tooth. In practice the walls start at
        |x| = 1075 um, just past the stage's 990 um travel, so a sweep clips
        at the stage before reaching one; the boxes exist so the GUI can
        draw and name the metal an operator sees at the map's edge.

        A wall's true outer boundary is the rim ARC, and a rectangle cannot
        be an arc — so this is the INSCRIBED rectangle: its outer edge sits
        where the rim is narrowest over the wall's height (at the wall top),
        keeping every point of the box inside rendered metal. The rim bulges
        up to ~25 um past the box lower down; a box drawn to the chord's end
        instead would put its top-outer corner ~20 um into rendered vacuum,
        which is exactly the lie an OrientedBox exists to avoid.
        """
        inner = self._profile.wall_inner_x_m
        if inner is None:
            return []
        # Rim x at height y is sqrt(R^2 - (y - offset)^2); over the wall's
        # 0..height band the minimum is at the largest |y - offset|.
        reach = max(
            abs(self._profile.wall_height_m - self._profile.chord_offset_m),
            abs(self._profile.chord_offset_m),
        )
        outer = math.sqrt(max(self._profile.disc_radius_m**2 - reach**2, 0.0))
        half_height = self._profile.wall_height_m / 2.0
        shapes: list[OrientedBox] = []
        for side in (-1.0, 1.0):
            cx, cy = self._to_stage(side * (inner + outer) / 2.0, half_height)
            shapes.append(
                OrientedBox(
                    cx=cx,
                    cy=cy,
                    half_u=(outer - inner) / 2.0,
                    half_v=half_height,
                    ux=self._cos_rot,
                    uy=self._sin_rot,
                )
            )
        return shapes

    @property
    def post_flank_offsets_m(self) -> list[float]:
        """Per post: how far its flank stands from its centre line.

        A post's flank is its own half-width plus the shared support ridge —
        the line the map rung reports and a lamella is welded to. Per post,
        because the measured grid has two width classes 27 um apart, and one
        shared number stands inside the wide posts' metal.
        """
        return [spec.half_width_m + _HG_RIDGE_WIDTH_M for spec in self._profile.posts]

    @property
    def post_boxes(self) -> list[tuple[float, float, float, float]]:
        """Ground truth: each post's (x0, y0, x1, y1) bounding box, in metres.

        The teeth are what the survey is ultimately hunting, so their extent
        has to be readable from outside this module — the search lab draws
        them and scores "did the run actually image a tooth" against them.
        """
        if self._rot != 0.0:
            raise ValueError(
                "post_boxes is an axis-aligned box and this carrier is seated at "
                f"{math.degrees(self._rot):.1f} degrees — use post_shapes, which "
                "carries the rectangle itself. The axis-aligned hull of a rotated "
                "60 x 190 um post reaches 2.74x its own area, so anything scored "
                "through it credits frames that touched nothing."
            )
        off = self._profile.chord_offset_m
        return [
            (
                spec.x_center_m - spec.half_width_m + self._mount_offset_x_m,
                0.0 - off + self._mount_offset_y_m,
                spec.x_center_m + spec.half_width_m + self._mount_offset_x_m,
                spec.height_m - off + self._mount_offset_y_m,
            )
            for spec in self._profile.posts
        ]

    @property
    def carrier_radius_m(self) -> float:
        """Radius of the metal half-disc: how far the carrier reaches at all."""
        return self._profile.disc_radius_m

    @property
    def chord_half_length_m(self) -> float:
        """Half the flat edge's true length — the radius only when the chord
        is a diameter, which the measured grid's is not."""
        return self._profile.chord_half_length_m

    @property
    def flat_edge_y_m(self) -> float:
        """Stage y of the flat edge on an unrotated carrier.

        On an unrotated carrier the edge is the mount's stage y minus the
        profile's chord offset. Guarded like ``post_boxes``: on a seated
        carrier the edge is not a horizontal line and has no single y.
        """
        if self._rot != 0.0:
            raise ValueError(
                "flat_edge_y_m is the horizontal edge's stage height, and this "
                f"carrier is seated at {math.degrees(self._rot):.1f} degrees — "
                "use flat_edge_segment_m, which is valid at any seating"
            )
        return self._mount_offset_y_m - self._profile.chord_offset_m

    def flat_edge_segment_m(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The flat edge as the stage-frame segment it actually is.

        Valid at any seating: the endpoints are the chord's own ends
        (``chord_half_length_m``, not the radius) pushed through the mount,
        so a drawn edge ends at the rim and sits ``chord_offset_m`` from the
        declared stage-frame mount offset.
        """
        half = self._profile.chord_half_length_m
        return (self._to_stage(-half, 0.0), self._to_stage(half, 0.0))

    @property
    def lamella_shapes(self) -> list[OrientedBox]:
        """Ground truth: each window as the rectangle it actually is."""
        shapes: list[OrientedBox] = []
        for index, (post_index, side, along) in enumerate(
            zip(self._lamella_posts, self._lamella_side, self._lamella_along, strict=True)
        ):
            post = self._profile.posts[int(post_index)]
            flank = post.half_width_m + _HG_RIDGE_WIDTH_M
            inner = post.x_center_m + side * (flank - _HG_LAMELLA_WELD_M)
            outer = post.x_center_m + side * (flank + _HG_LAMELLA_OUT_M)
            cx, cy = self._to_stage((inner + outer) / 2.0, self._lamella_center_y_m(index))
            shapes.append(
                OrientedBox(
                    cx=cx,
                    cy=cy,
                    half_u=abs(outer - inner) / 2.0,
                    half_v=float(along) / 2.0,
                    ux=self._cos_rot,
                    uy=self._sin_rot,
                )
            )
        return shapes

    def _lamella_boxes_carrier(self) -> list[tuple[float, float, float, float]]:
        """Each window's (x0, y0, x1, y1) rectangle in the carrier's own frame.

        Valid at any rotation, because it never leaves the carrier frame — no
        ``_to_stage`` call, so no axis-aligned hull is claimed about a rotated
        rectangle. ``render`` already works entirely in this frame (see the
        transform at the top of it) and needs exactly this, unguarded, on
        every call; the public ``lamella_boxes`` below serves the same
        numbers to outside callers, but only once the carrier is unrotated
        and this frame coincides with the stage frame.
        """
        boxes: list[tuple[float, float, float, float]] = []
        for index, (post_index, side, along) in enumerate(
            zip(self._lamella_posts, self._lamella_side, self._lamella_along, strict=True)
        ):
            post = self._profile.posts[int(post_index)]
            flank = post.half_width_m + _HG_RIDGE_WIDTH_M
            inner = post.x_center_m + side * (flank - _HG_LAMELLA_WELD_M)
            outer = post.x_center_m + side * (flank + _HG_LAMELLA_OUT_M)
            x0, x1 = (inner, outer) if inner <= outer else (outer, inner)
            y_center = self._lamella_center_y_m(index)
            boxes.append(
                (
                    float(x0),
                    float(y_center - along / 2.0),
                    float(x1),
                    float(y_center + along / 2.0),
                )
            )
        return boxes

    @property
    def lamella_boxes(self) -> list[tuple[float, float, float, float]]:
        """Ground truth: each window's (x0, y0, x1, y1) rectangle, in metres.

        The window hangs off a flank, so it spans outward in x from a weld a
        few microns inside the metal to ``_HG_LAMELLA_OUT_M`` clear of it,
        and only ``_HG_LAMELLA_H_M`` in y. The flank it hangs from is the
        outside of the post *and* its support ridge — a window welded to the
        bare post would sit under the brighter ridge and be invisible, which
        is a rendering artefact, not a fact about grids.
        """
        if self._rot != 0.0:
            raise ValueError(
                "lamella_boxes is an axis-aligned box and this carrier is seated at "
                f"{math.degrees(self._rot):.1f} degrees — use lamella_shapes, which "
                "carries the rectangle itself. A window is a thin sliver "
                "(~11.5 x 2-5 um), and the axis-aligned hull of a rotated sliver "
                "reaches nearly 4x its own area for the thinnest windows, so "
                "anything scored through it credits frames that touched nothing."
            )
        off = self._profile.chord_offset_m
        return [
            (
                x0 + self._mount_offset_x_m,
                y0 - off + self._mount_offset_y_m,
                x1 + self._mount_offset_x_m,
                y1 - off + self._mount_offset_y_m,
            )
            for x0, y0, x1, y1 in self._lamella_boxes_carrier()
        ]

    @property
    def lamella_sites(self) -> list[tuple[float, float]]:
        """Ground truth for tests: (x, y) world centers of each thin window.

        Guarded in its own name, so that a caller who never touched
        ``lamella_boxes`` gets no traceback about it.
        """
        if self._rot != 0.0:
            raise ValueError(
                "lamella_sites reports carrier-frame window centres, and this "
                f"carrier is seated at {math.degrees(self._rot):.1f} degrees — "
                "use lamella_shapes, whose centres (cx, cy) are stage-frame at "
                "any rotation"
            )
        return [((x0 + x1) / 2.0, (y0 + y1) / 2.0) for x0, y0, x1, y1 in self.lamella_boxes]

    @property
    def lamella_posts(self) -> list[int]:
        """Which post carries each window, in the same order as the boxes."""
        return [int(index) for index in self._lamella_posts]

    @staticmethod
    def _soft(distance: np.ndarray) -> np.ndarray:
        """0→1 over the edge-softness width; positive distance = inside."""
        return np.clip(distance / _HG_EDGE_SOFT_M + 0.5, 0.0, 1.0)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        # Stage frame -> carrier frame. This is the whole of rotation support:
        # every geometry expression below works in the carrier's own frame and
        # none of them needs to know the grid is turned. First remove the
        # stage-frame mount translation, then rotate into the carrier frame.
        c, s = self._cos_rot, self._sin_rot
        stage_x = xs[None, :] - self._mount_offset_x_m
        stage_y = ys[:, None] - self._mount_offset_y_m
        x = c * stage_x + s * stage_y
        y = -s * stage_x + c * stage_y
        profile = self._profile
        # The stage-frame translation was removed above. Finish undoing the
        # mount by shifting the rotated coordinates by the chord offset.
        # Skipped at exactly 0.0: the vendor world's arrays stay bit-identical.
        if profile.chord_offset_m != 0.0:
            y = y + profile.chord_offset_m
        # Half-moon: inside the disc AND below the flat edge. The chord need
        # not be a diameter: the disc centre sits at (0, +chord_offset) while
        # the edge stays y = 0, so a positive offset leaves the metal segment
        # under half the disc (the measured grid). The subtraction is
        # skipped at exactly 0.0 so the vendor world's arrays stay
        # bit-identical.
        y_disc = y if profile.chord_offset_m == 0.0 else y - profile.chord_offset_m
        radial = self._soft(profile.disc_radius_m - np.hypot(x, y_disc))
        bulk = radial * self._soft(-y)
        # The bottom cut, where the profile has one: the metal ends at a
        # second flat parallel to the working edge, well short of the rim —
        # the visible reason the real metal segment is markedly less than
        # half the disc. Skipped when None so the vendor world's arrays stay
        # bit-identical.
        if profile.bottom_cut_depth_m is not None:
            bulk = bulk * self._soft(profile.bottom_cut_depth_m + y)
        ridge = np.zeros_like(bulk)
        for spec in profile.posts:
            # Rectangular post standing on the flat edge, its own width and
            # height: the measured grid has two width classes and no two
            # posts the same height.
            core = (
                self._soft(spec.half_width_m - np.abs(x - spec.x_center_m))
                * self._soft(y + _HG_EDGE_SOFT_M)
                * self._soft(spec.height_m - y)
            )
            bulk = np.maximum(bulk, core)
            # The support ridge: a halo widening the post laterally. Coarse
            # model of the thin ridge around the posts. It
            # stops at the tip height on purpose: above the tip is where a
            # lamella hangs, and that region must read thin, not ridge.
            halo = (
                self._soft(spec.half_width_m + _HG_RIDGE_WIDTH_M - np.abs(x - spec.x_center_m))
                * self._soft(y + _HG_EDGE_SOFT_M)
                * self._soft(spec.height_m - y)
            )
            ridge = np.maximum(ridge, halo)
        # The end walls, where the profile has them: the same expression
        # template as a post, but bounded outward by the disc itself — the
        # wall runs from |x| = wall_inner_x_m to the rim, which is what
        # multiplying by the radial term says.
        if profile.wall_inner_x_m is not None:
            wall = (
                self._soft(np.abs(x) - profile.wall_inner_x_m)
                * self._soft(y + _HG_EDGE_SOFT_M)
                * self._soft(profile.wall_height_m - y)
                * radial
            )
            bulk = np.maximum(bulk, wall)
        # Post labels: post i carries i+1 etched dots below the edge. Dots are
        # thinner metal, so they darken bulk rather than adding to it.
        dots = np.zeros_like(bulk)
        for index, spec in enumerate(profile.posts):
            n_dots = index + 1
            row_x0 = spec.x_center_m - (n_dots - 1) * _HG_DOT_SPACING_M / 2.0
            for j in range(n_dots):
                r = np.hypot(x - (row_x0 + j * _HG_DOT_SPACING_M), y + _HG_DOT_ROW_DEPTH_M)
                dots = np.maximum(dots, self._soft(_HG_DOT_RADIUS_M - r))
        # Lamella windows welded to the flanks: thin, so metal wins where both
        # — the weld end is buried, and the part reaching into vacuum is the
        # signal. A square bump on an otherwise straight vertical silhouette.
        thin = np.zeros_like(bulk)
        # Unguarded carrier-frame boxes, not the public lamella_boxes: this
        # loop already works in the carrier frame (see the transform above),
        # and the public accessor now refuses a rotated carrier outright.
        for x0, y0, x1, y1 in self._lamella_boxes_carrier() if self._draw_windows else ():
            window = self._soft((x1 - x0) / 2.0 - np.abs(x - (x0 + x1) / 2.0)) * self._soft(
                (y1 - y0) / 2.0 - np.abs(y - (y0 + y1) / 2.0)
            )
            thin = np.maximum(thin, window)
        # Accepted limitation: background_texture takes
        # the unrotated 1-D axes and is separable by construction, so the
        # surface texture stays in the stage frame rather than turning with the
        # material. The classifier works on percentile levels, so this does not
        # reach any classification decision.
        texture = 1.0 + _HG_TEXTURE_AMPLITUDE * (
            background_texture(
                (xs - self._mount_offset_x_m) * 1e3,
                (ys - self._mount_offset_y_m) * 1e3,
                self._seed,
            )
            - 0.5
        )
        field = np.maximum.reduce(
            [bulk * _HG_BULK_LEVEL, ridge * _HG_RIDGE_LEVEL, thin * _HG_THIN_LEVEL]
        )
        # Dots carve into whatever metal they sit on, never below the dot level.
        field = np.where(dots > 0.5, np.minimum(field, _HG_DOT_LEVEL), field)
        return field * texture


# -- the atomic world (physics: wave) ----------------------------------------
# Atoms, not densities: what the wave kernel puts through a multislice. The
# analytic worlds above render a field; these hand over a periodic crystal
# and the rotation it is seated at, and adapters.wave_renderer images it.

#: The Å/SI conversion, named once and shared: the twin and its config are SI,
#: ``physics.wave`` is ångström inside, and exactly three call sites cross —
#: ``AtomicSample.world_to_crystal_a`` and ``AtomicSample.points_to_crystal_a``
#: below (the scan raster and the per-position diffraction series), and the
#: pixel-pitch guard in ``adapters.wave_renderer.WaveRenderer.render``, which
#: imports this.
METRE_TO_ANGSTROM = 1e10

#: The largest XYZ file this reader will take in. A structure that images in
#: this twin is thousands of atoms, not millions, and the path can arrive
#: over HTTP (``POST /api/twin/sample``), so the read is bounded before it
#: starts rather than after the machine has swallowed the file.
_XYZ_MAX_BYTES = 64 * 1024 * 1024

#: Element symbols in atomic-number order, Z = 1..103 (the range Crystal accepts).
_ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu "
    "Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np "
    "Pu Am Cm Bk Cf Es Fm Md No Lr"
)
_SYMBOL_TO_Z = {s: z for z, s in enumerate(_ELEMENT_SYMBOLS.split(), start=1)}


def read_xyz(path: Path | str) -> Crystal:
    """An extended-XYZ file (Å) with ``Lattice="lx 0 0 0 ly 0 0 0 lz"`` in its comment line.

    The in-plane cell is required: a periodic kernel cannot guess it, and a
    bounding box would wrap a flake into its own neighbour.

    Every way the file can disagree with itself is refused by name, because
    the crystal it returns becomes a ``structure_hash`` and that hash is an
    S-matrix cache key: a file read half-way would publish confident physics
    under a perfectly plausible key, on disk, for every later run to reuse.

    Two rules hold for every refusal below, because this path is reachable
    from the network (``POST /api/twin/sample``) and its messages come back
    in the response body. The file is measured before it is read, so a
    pointed-at 40 GB blob is refused rather than loaded; and no message ever
    quotes what the file contained — it says what was expected and where,
    which is what an operator with the file in front of them needs, and
    turns nothing here into a reader for files the operator cannot see.
    """
    path = Path(path)
    size = path.stat().st_size
    if size > _XYZ_MAX_BYTES:
        raise ValueError(
            f"{path}: {size} bytes is past the {_XYZ_MAX_BYTES}-byte limit on an XYZ file"
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: not an XYZ file")
    try:
        count = int(lines[0].strip())
    except ValueError as error:
        raise ValueError(f"{path}: the first line must be an atom count") from error
    match = re.search(r'Lattice="([^"]+)"', lines[1])
    if match is None:
        raise ValueError(f'{path}: the comment line must carry Lattice="lx 0 0 0 ly 0 0 0 lz"')
    try:
        lattice = [float(v) for v in match.group(1).split()]
    except ValueError as error:
        # float() puts the offending text in its own message, so it is
        # caught here rather than allowed to carry a line of the file out.
        raise ValueError(f"{path}: the Lattice must be nine numbers") from error
    # Row-major (ax ay az bx by bz cx cy cz): rectangular means every
    # off-diagonal is zero, c included — the in-plane cell is (ax, by).
    if len(lattice) != 9 or any(lattice[i] for i in (1, 2, 3, 5, 6, 7)):
        raise ValueError(f"{path}: only a rectangular in-plane Lattice is supported")
    atom_lines = lines[2 : 2 + count]
    if len(atom_lines) != count:
        raise ValueError(
            f"{path}: the header says {count} atoms, the file carries {len(atom_lines)}"
        )
    numbers, positions = [], []
    for number, line in enumerate(atom_lines, start=1):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"{path}: atom line {number} needs four fields, 'symbol x y z'")
        symbol, x, y, z = fields[:4]
        if symbol.isdigit():
            numbers.append(int(symbol))
        elif symbol in _SYMBOL_TO_Z:
            numbers.append(_SYMBOL_TO_Z[symbol])
        else:
            raise ValueError(
                f"{path}: atom line {number} names an unknown element; the first field "
                "must be a symbol or an atomic number in Z = 1..103"
            )
        try:
            positions.append((float(x), float(y), float(z)))
        except ValueError as error:
            raise ValueError(
                f"{path}: atom line {number} needs three numbers after the symbol"
            ) from error
    return Crystal(np.array(numbers), np.array(positions), (lattice[0], lattice[4]))


#: Floor on a crater's sigma, so a zero-radius park is a pixel and not a
#: division by zero.
_MIN_CRATER_SIGMA_A = 1e-3
#: The film's element: what a rebuild reads back out of a crystal to hand to
#: the next placement as the atoms already there.
_CARBON_Z = 6
#: How many sigma of a crater are folded in before the sum is truncated. The
#: image range per axis is ``ceil(_CRATER_SIGMA_REACH * sigma / period)``, at
#: least one, so a park that fits inside the cell keeps the 3 x 3 fold it
#: always had and a wide one grows the window instead of losing its tail.
#: Six, not four: a park lands anywhere in the cell, so the NEAR side of the
#: window is only ``images * period`` and the reach has to cover that. Worst
#: case over sixteen park positions x sigma 1/2/5/10 A on the 2 x 2 MoS2 cell
#: (measured on a laptop), as a relative error on the deposited electrons:
#: 1.1e-05 at four, 2.4e-07 at five, 4.2e-08 at six and 4.2e-08 at eight — six
#: is where truncation stops dominating and the sampling floor takes over.
_CRATER_SIGMA_REACH = 6.0


def _rect_sides(corners: np.ndarray) -> tuple[float, float]:
    """The two side lengths of a rectangle given by its corners, in order."""
    return (
        float(np.hypot(*(corners[1] - corners[0]))),
        float(np.hypot(*(corners[2] - corners[1]))),
    )


def _signed_area(corners: np.ndarray) -> float:
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class ContaminationMap:
    """The a-C thickness over one supercell face, in angstrom, that dose grows.

    Coarse on purpose — the field's own pitch, a couple of angstrom — because
    it is a *thickness*, not a structure: atoms are re-placed from it by
    ``AtomicSample.with_contamination`` whenever the twin decides to rebuild,
    which is far less often than the map moves.

    Every deposit is in the CRYSTAL frame and in angstrom, folded into the
    supercell period like every other position the wave path handles. Two
    consequences worth naming. A rectangle deposits the LOCAL areal dose
    wherever any periodic image of a point lies inside it, never the sum over
    the copies it swept — a 2 um scan lays the same dose on a spot as a 2 nm
    one does, and summing would multiply it by the number of copies in the
    field. A park, by contrast, lands on one image and is recorded for all of
    them: the same approximation that makes a supercell's vacancy pattern
    repeat (DESIGN section 3.13), and the reason a burn mark on this twin is a
    burn mark on every copy of the cell.

    A ``side="both"`` film has a field per face and a deposit grows EVERY face
    by the full local dose, so the mass laid down is twice a one-sided film's
    and ``mean_a`` is the mean per face rather than the total. The twin has no
    model for which surface a cracked hydrocarbon lands on, and splitting the
    dose between them would be a guess dressed as physics; growing both at the
    full rate is the conservative reading, and it is the caller's to know.

    Host (numpy) code, and small: a few hundred float64.
    """

    def __init__(
        self,
        cell_a: tuple[float, float],
        fields_a: Mapping[str, np.ndarray],
        spec: ContaminationSpec,
    ) -> None:
        if not fields_a:
            raise ValueError("a contamination map needs at least one face")
        self._cell_a = (float(cell_a[0]), float(cell_a[1]))
        self._fields = {
            face: np.array(field, dtype=np.float64) for face, field in fields_a.items()
        }
        self._spec = spec

    @classmethod
    def from_spec(cls, cell_a: tuple[float, float], spec: ContaminationSpec) -> ContaminationMap:
        """The map a fresh sample starts from — zero everywhere at coverage 0."""
        return cls(
            cell_a,
            contamination_fields(
                cell_a,
                thickness_a=spec.thickness_a,
                coverage=spec.coverage,
                patch_a=spec.patch_a,
                seed=spec.seed,
                side=spec.side,
            ),
            spec,
        )

    @property
    def cell_a(self) -> tuple[float, float]:
        return self._cell_a

    @property
    def shape(self) -> tuple[int, int]:
        return next(iter(self._fields.values())).shape

    @property
    def spec(self) -> ContaminationSpec:
        return self._spec

    @property
    def fields(self) -> dict[str, np.ndarray]:
        """A copy per face, so a caller placing atoms cannot edit the map."""
        return {face: field.copy() for face, field in self._fields.items()}

    @property
    def mean_a(self) -> float:
        """Mean thickness over the whole cell, bare parts included."""
        return float(np.mean([field.mean() for field in self._fields.values()]))

    @property
    def max_a(self) -> float:
        return float(max(field.max() for field in self._fields.values()))

    def _pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.shape
        lx, ly = self._cell_a
        return (np.arange(nx) + 0.5) * (lx / nx), (np.arange(ny) + 0.5) * (ly / ny)

    def _grow(self, dose_e_per_a2: np.ndarray, rate: float, cap: float) -> None:
        for field in self._fields.values():
            np.minimum(field + float(rate) * dose_e_per_a2, float(cap), out=field)

    def deposit_point(
        self,
        x_a: float,
        y_a: float,
        electrons: float,
        *,
        sigma_a: float,
        rate_a_per_e_per_a2: float,
        max_thickness_a: float,
    ) -> None:
        """A crater of ``electrons`` total, Gaussian with ``sigma_a``, wrapped.

        The park is folded into the cell first, then summed over as many
        periodic images per axis as ``_CRATER_SIGMA_REACH`` sigma reaches —
        never a fixed 3 x 3, which conserves the dose only while the crater is
        small against the cell. At the shipped 5 A crater on the 2 x 2 MoS2
        test cell a 3 x 3 fold keeps 91.5 % of the electrons it was handed and
        silently loses the rest; the window below keeps them to a few parts in
        a hundred million.

        Sampling is the other error, and the map cannot fix it: below the
        field's own pitch (``patch_a / 4``, at most 2 A) a crater is one or two
        pixels and its integral runs a few percent either way depending on
        where in a pixel the park landed — 0.963 to 1.037 of the true dose at
        sigma 0.5 A on a 1 A pitch. A map that coarse records the mass
        approximately and the shape not at all, which is what a thickness map
        is for; a park that must be resolved needs a finer ``patch_a``.
        """
        if float(electrons) <= 0.0 or float(rate_a_per_e_per_a2) <= 0.0:
            return
        lx, ly = self._cell_a
        x0, y0 = float(x_a) % lx, float(y_a) % ly  # fold the park into the cell first
        xs, ys = self._pixel_centres()
        sigma = max(float(sigma_a), _MIN_CRATER_SIGMA_A)
        images_x = max(1, math.ceil(_CRATER_SIGMA_REACH * sigma / lx))
        images_y = max(1, math.ceil(_CRATER_SIGMA_REACH * sigma / ly))
        dose = np.zeros(self.shape, dtype=np.float64)
        for image_x in range(-images_x, images_x + 1):
            for image_y in range(-images_y, images_y + 1):
                dx = xs - (x0 + image_x * lx)
                dy = ys - (y0 + image_y * ly)
                dose += np.exp(-(dy[:, None] ** 2 + dx[None, :] ** 2) / (2.0 * sigma**2))
        dose *= float(electrons) / (2.0 * np.pi * sigma**2)
        self._grow(dose, rate_a_per_e_per_a2, max_thickness_a)

    def deposit_rect(
        self,
        corners_a: np.ndarray,
        electrons_per_a2: float,
        *,
        rate_a_per_e_per_a2: float,
        max_thickness_a: float,
    ) -> None:
        """The local areal dose, wherever a periodic image of a point was swept.

        ``corners_a`` is the swept rectangle's four corners in the crystal
        frame, in order — the scan is axis-aligned in the WORLD frame, and the
        grain's rotation turns it, so a bounding box would grow up to twice
        the area the beam touched.

        The rasterisation is exact against every periodic image. The
        whole-cell shortcut fires on the rectangle's own SHORTER SIDE, not on
        its bounding box: a rectangle whose narrow width exceeds the cell
        diagonal contains a disc of radius greater than the lattice's covering
        radius, so every point of the cell has an image inside it and the
        shortcut and the exact fold agree by construction. A bounding-box rule
        gets this wrong in the direction that matters — a banded live view
        (``ScanRegion(top=0.49, height=0.02)``) at a 100 nm field spans 39.6
        periods along the fast axis and 0.73 across it, and would take the
        shortcut on the long axis alone and grow 100 % of the cell where the
        beam touched 73 % of it. The exact loop walks the bounding box's
        images and stops the moment the cell is covered, so the ordinary
        full-field scan costs a handful of images rather than the 1 400 its
        bounding box spans.
        """
        dose_per_a2 = float(electrons_per_a2)
        if dose_per_a2 <= 0.0 or float(rate_a_per_e_per_a2) <= 0.0:
            return
        corners = np.asarray(corners_a, dtype=np.float64).reshape(4, 2)
        lx, ly = self._cell_a
        if min(_rect_sides(corners)) > math.hypot(lx, ly):
            covered = np.ones(self.shape, dtype=bool)
        else:
            low, high = corners.min(axis=0), corners.max(axis=0)
            xs, ys = self._pixel_centres()
            covered = np.zeros(self.shape, dtype=bool)
            winding = math.copysign(1.0, _signed_area(corners))
            images = [
                (image_x, image_y)
                for image_x in range(math.floor(low[0] / lx) - 1, math.ceil(high[0] / lx) + 1)
                for image_y in range(math.floor(low[1] / ly) - 1, math.ceil(high[1] / ly) + 1)
            ]
            for image_x, image_y in images:
                px = xs + image_x * lx
                py = ys + image_y * ly
                inside = np.ones(self.shape, dtype=bool)
                for corner in range(4):
                    ax, ay = corners[corner]
                    bx, by = corners[(corner + 1) % 4]
                    cross = (bx - ax) * (py[:, None] - ay) - (by - ay) * (px[None, :] - ax)
                    inside &= winding * cross >= 0.0
                covered |= inside
                if covered.all():
                    break
        self._grow(np.where(covered, dose_per_a2, 0.0), rate_a_per_e_per_a2, max_thickness_a)


class AtomicSample:
    """Atoms on the stage: a periodic crystal and how it is seated (a rotation).

    Not a ``SampleModel``: it has no density to render. The twin's
    ``WaveRenderer`` images it through the kernel; this class only knows the
    crystal and how world coordinates map into the crystal's frame — the
    same rotation the analytic MoS2 grain applies, so both worlds are seated
    the same way for the same seed.
    """

    def __init__(
        self,
        crystal: Crystal,
        rotation_rad: float,
        spec: SampleSpec,
        *,
        base_crystal: Crystal | None = None,
        contamination: ContaminationMap | None = None,
        built_fields: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self._crystal = crystal
        self._rotation_rad = float(rotation_rad)
        self._spec = spec
        # The lattice WITHOUT its film: every rebuild places atoms onto this,
        # never onto the last rebuild's output, or the film would compound.
        self._base_crystal = crystal if base_crystal is None else base_crystal
        self._contamination = contamination
        # The thickness this sample's carbons were placed for. The map itself
        # moves under the beam, so the sample has to remember the state it was
        # atomised at or the next rebuild cannot tell which volume is new.
        # None means "never atomised", which is what makes a first build a
        # first build.
        self._built_fields = (
            None
            if built_fields is None
            else {face: np.array(field, dtype=np.float64) for face, field in built_fields.items()}
        )

    @classmethod
    def from_spec(cls, spec: SampleSpec, *, contamination_map: bool = False) -> AtomicSample:
        rng = np.random.default_rng(spec.seed)
        drawn = float(rng.uniform(0.0, np.pi / 3.0))
        rotation = drawn if spec.rotation_rad is None else float(spec.rotation_rad)
        if spec.kind in TMD:
            # The chalcogen the vacancy draw removes is the material's own, not
            # a hardcoded sulphur: a WSe2 monolayer loses Se2 columns.
            crystal = with_vacancies(
                tmd_monolayer(spec.kind, spec.repeats),
                spec.vacancy_fraction,
                spec.seed,
                element=TMD[spec.kind].chalcogen_z,
            )
        elif spec.kind == "bilayer":
            # No vacancies: which layer a missing column belongs to is a
            # modelling decision nobody has asked for, and with_vacancies
            # would take them from both.
            crystal = twisted_bilayer(
                spec.layers[0],
                spec.layers[1],
                *spec.twist,
                stacking=spec.stacking,
                interlayer_shift_a=(
                    spec.interlayer_shift_pm[0] * 0.01,
                    spec.interlayer_shift_pm[1] * 0.01,
                ),
            )
            if spec.displacement is not None:
                # A known-amplitude moire-periodic field on the atoms, top layer +u, bottom -u.
                crystal = periodic_lattice_distortion(
                    crystal,
                    amplitude_a=spec.displacement.amplitude_pm * 0.01,
                    polarisation=spec.displacement.polarisation,
                    phase_rad=spec.displacement.phase_rad,
                )
        elif spec.kind == "graphene":
            crystal = graphene(spec.repeats)
        elif spec.kind == "mapbi3":
            # No vacancy draw: with_vacancies removes whole columns of one
            # element, and a perovskite's damage is partial iodine occupancy
            # (Yuan et al. 2025), a knob nobody has asked the twin for yet.
            crystal = mapbi3_slab(
                spec.repeats,
                3 if spec.thickness_uc is None else spec.thickness_uc,
                ma_orientation=spec.ma_orientation,
                defects=tuple((str(k), int(i), int(j)) for k, i, j in spec.point_defects),
            )
        elif spec.kind == "file":
            assert spec.path is not None
            crystal = read_xyz(spec.path)
        else:
            raise ValueError(f"{spec.kind!r} is not an atomic sample")
        film = spec.contamination
        if film is None and contamination_map:
            # A beam that grows contamination needs somewhere to grow it, even
            # on a flake that arrived clean.
            film = ContaminationSpec()
        if film is None:
            return cls(crystal, rotation, spec)
        return cls(
            crystal,
            rotation,
            spec,
            base_crystal=crystal,
            contamination=ContaminationMap.from_spec(crystal.cell_a, film),
        ).with_contamination()

    @property
    def crystal(self) -> Crystal:
        return self._crystal

    @property
    def base_crystal(self) -> Crystal:
        """The lattice without its contamination — what a rebuild places onto."""
        return self._base_crystal

    @property
    def contamination(self) -> ContaminationMap | None:
        return self._contamination

    def with_contamination(self, *, rebuild_index: int = 0) -> AtomicSample:
        """This sample, re-atomised from its own thickness map.

        The single path from a map to atoms: the first build and every rebuild
        after a burn go through it, so a sample that GREW into a state is the
        same sample as one BUILT in it.

        A rebuild THICKENS the film rather than re-drawing it. Every carbon
        already placed comes back at exactly the coordinates it had and only
        the volume the dose added is sampled, because the amorphous speckle is
        not decoration — it is the landmark a drift measurement or a
        Ronchigram-based aberration fit registers on, and re-drawing it under
        a recipe that had just measured it would be a silent lie. The kept
        atoms are handed to :func:`place_contamination` together with the
        thickness they were placed for; ``rebuild_index`` separates one step's
        random stream from the next's, so a burn sequence is reproducible.
        """
        if self._contamination is None:
            return self
        film = self._contamination.spec
        fields = self._contamination.fields
        existing = None
        if self._built_fields is not None:
            crystal_now = self._crystal
            existing = crystal_now.positions_a[crystal_now.numbers == _CARBON_Z]
        crystal = place_contamination(
            self._base_crystal,
            fields,
            seed=film.seed,
            density_per_a3=film.density_per_a3,
            gap_a=film.gap_a,
            min_distance_a=film.min_distance_a,
            existing_a=existing,
            previous_fields_a=self._built_fields,
            rebuild_index=rebuild_index,
        )
        return AtomicSample(
            crystal,
            self._rotation_rad,
            self._spec,
            base_crystal=self._base_crystal,
            contamination=self._contamination,
            built_fields=fields,
        )

    @property
    def rotation_rad(self) -> float:
        return self._rotation_rad

    @property
    def spec(self) -> SampleSpec:
        return self._spec

    def world_to_crystal_a(
        self, xs_m: np.ndarray, ys_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage-frame metres → crystal-frame ångström, broadcast to (len(ys), len(xs))."""
        cos_t = math.cos(self._rotation_rad)
        sin_t = math.sin(self._rotation_rad)
        xs = np.asarray(xs_m, dtype=np.float64) * METRE_TO_ANGSTROM
        ys = np.asarray(ys_m, dtype=np.float64) * METRE_TO_ANGSTROM
        x_a = cos_t * xs[None, :] + sin_t * ys[:, None]
        y_a = -sin_t * xs[None, :] + cos_t * ys[:, None]
        return x_a, y_a

    def points_to_crystal_a(self, xs_m: np.ndarray, ys_m: np.ndarray) -> np.ndarray:
        """Stage-frame metres to crystal-frame ångström, point by point: (P, 2).

        The per-position sibling of :meth:`world_to_crystal_a`, which
        broadcasts one row and one column of scan coordinates into a whole
        raster. A drifting 4D scan has an (x, y) per probe position and no
        grid to broadcast, so it needs the element-wise map — through the same
        rotation and the same single METRE_TO_ANGSTROM conversion.
        """
        cos_t = math.cos(self._rotation_rad)
        sin_t = math.sin(self._rotation_rad)
        xs = np.asarray(xs_m, dtype=np.float64).reshape(-1) * METRE_TO_ANGSTROM
        ys = np.asarray(ys_m, dtype=np.float64).reshape(-1) * METRE_TO_ANGSTROM
        return np.stack([cos_t * xs + sin_t * ys, -sin_t * xs + cos_t * ys], axis=-1)


__all__ = [
    "MEASURED_10GM04",
    "METRE_TO_ANGSTROM",
    "VENDOR_STANDIN",
    "AtomicSample",
    "AuHoleySample",
    "ContaminationMap",
    "GridProfile",
    "HalfGridSample",
    "MoS2Sample",
    "NanoparticleSample",
    "OrientedBox",
    "PostSpec",
    "SampleModel",
    "background_texture",
    "grid_profile",
    "grid_profile_digest",
    "read_xyz",
]
