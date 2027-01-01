"""Bend contours in the image: a crystal's per-pixel lattice tilt -> TEM factor, STEM deltas.

A world that knows how its crystals bend (the half grid's lamellae,
:mod:`.worlds.lamella_bending`) gives imaging, per crystalline footprint
(``worlds.base.Footprint.crystal``), a :class:`CrystalPatch`: which crystal, its
orientation in the view frame (and in the world frame), each pixel's lattice tilt in
the view frame (sub-sampled where a pixel spans more tilt than a contour is wide), the
pixel's crystalline thickness and the diffraction parameters the world drew
(:class:`DiffractionParams`). This module turns patches into what the image needs,
following the integration notes of :mod:`.diffraction`:

- TEM (:func:`tem_factors`): the bright-field factor N B of
  :func:`.diffraction.bend_contrast` per pixel, averaged over its sub-samples, divided by
  the orientation average of the same factor (the double count: ``phasetable`` already
  removes the crystal's elastic scattering beyond the acceptance as if it were amorphous,
  and the mean Bragg loss is part of that), and faded to 1 between 0.75 ``max_nm`` and
  ``max_nm`` of crystalline thickness (the two-beam gains of thick crystals are not
  trustworthy, and a frame there is dark anyway). The anomalous absorption is tied to the
  acceptance (below). Imaging multiplies the footprint's transmitted signal by the factor
  and bounds the product at the open level: a crystal cannot transmit more than reaches
  it (the "unscattered level" of integration note 1); with the tie that bound is a guard
  that rarely binds.
- STEM (:func:`stem_deltas`): :func:`.diffraction.stem_bend_factors` per channel, averaged
  over sub-samples, less its own orientation average (the same double count: the phase
  tables already move the crystal's mean elastic scattering, Bragg beams included, out of
  the bright-field disc; without it a 2 mrad probe over an 80 nm SrTiO3 window lost 8-26%
  of the beam everywhere), and faded the same way; imaging adds
  clear e^-M delta_d to each channel (integration note 2: only the unscattered beam
  Bragg-diffracts). Off unless ``stem_max`` > 0: at a typical survey geometry (300 kV,
  alpha 30 mrad, BF-S 0-9.8, DF-S 10.1-51.7, HAADF 61-200 mrad) a bent 150 nm SrTiO3 window
  gave |delta_d| < 5e-5 on every channel at descan offsets of 0-3 mrad (the low-order
  Bragg beams land inside the probe disc and Friedel pairs cancel), while the
  per-reflection tables cost 70 (4 reflections) to 160 ms (12) a view, and the
  orientation average 0.1-0.2 s once per (crystal, probe, detectors, A) (2026-10-14).
  Imaging leaves them out of the label's own-contrast (they cancel there to second order).

Choices, and why:

- **Borrmann gain kept** (``gain="kept"``, the default; :mod:`.diffraction` says what
  each choice costs):
  ``bend_contrast(borrmann=True)``, so a contour keeps both flanks, the dark s < 0 side and
  the bright s > 0 side (anomalous transmission), as a real image with the objective
  aperture out shows (bright arcs beside dark ones). ``gain="clipped"`` is the factor clipped to
  [0, 1], which flattens the bright flank (diffraction's module docstring).
- **Absorption tied to the acceptance**: the phase tables' mean loss of the crystal at
  this acceptance, mu_0 = -ln T / t (the smallest over 5-400 nm, so the cap holds at every
  thickness), caps each reflection's anomalous absorption (A_g = min(A, xi_g mu_0 / 2 pi):
  U'_g <= U'_0), and ``loss_bound`` c bounds the compounded anomalous loss of the
  reflections excited together (N >= exp(-c mu_0 t)); ``diffraction.bend_contrast``'s
  ``mean_absorption_per_nm`` and ``anomalous_loss_bound``. Without it, with no objective
  aperture (mu_0 1/350 nm for SrTiO3 at 30 mrad), A = 0.1 made the anomalous coefficient of
  SrTiO3 002 3.6 times the mean (Si 111: 8 times), so windows sat pinned at the vacuum
  level and zone poles went near black (0.03 at 100 nm), against a real zone region at
  0.85 of its window. With a 20 um aperture (mu_0 1/67 nm) A = 0.1 is
  consistent and the cap does not bind.
- **The normalisation** is a 1-D table in thickness per (crystal, high tension, acceptance
  partition, model, A, loss bound): the factor for 1536 fixed, uniformly random beam
  directions (identity orientation, tilt_x uniform in (-pi, pi], tilt_y =
  arcsin(uniform(-1, 1)), integration note 1) on every allowed reflection up to the |g|
  range :func:`.diffraction.default_reflections` draws from (the whole pool, uncapped, so
  the reflection caps are not part of its key), on 16 thickness nodes. Since imaging bounds
  the product at the open level, the table is the n that keeps the orientation average of
  the bounded product at the mass-thickness value T: mean(min(bf, n / T)) = n (bisection),
  T the crystal's own ``phasetable`` transmission at that thickness; for thin crystals that
  is the plain mean. Acceptances that put the same reflections inside share one table (the
  "partition": how many distinct 2 theta_B lie below the acceptance; mu_0 is read at the
  partition's representative acceptance), and A is tabulated on a 0.01 grid and
  interpolated linearly, so a continuous acceptance or A prior builds at most a few dozen
  tables per crystal and high tension, each 0.02-0.3 s.
- **Defocus** (``defocus_m``): a reflection inside the acceptance passes the aperture,
  and in focus its Bragg beam lands where it left, so its contour shows only through the
  anomalous absorption (weak with no objective aperture, by the tie above). Defocused by
  df, the image of each Bragg beam is displaced by df x lambda g (df 2 theta_B, along +g
  for df > 0): the pixel loses N D_g and N D_g of the point df lambda g behind it arrives
  (the coupled share from :func:`.diffraction.bend_contrast`, read off a raster of the
  crystal's pixels in the view, 0 where no crystal lies). A flat crystal of one thickness
  is unchanged; a bent one shows each low-order contour as a dark band with a bright
  displaced companion, as real images with the objective aperture out do, and walls and wedges show
  displaced thickness fringes. A source point beyond the view is not computed: a pixel within the
  displacement of the view's edge keeps its own Bragg image (a band |df 2 theta_B| wide shows the
  in-focus contrast), and the source's transmission is taken as the pixel's own. The orientation
  average of the change is 0, so the normalisation is unchanged. Only patches that say
  where their pixels lie (``pixels``, ``view``) are defocused.
- **One reflection set per crystal**: chosen with :func:`.diffraction.default_reflections`
  from the crystal's WORLD orientation and its whole tilt range (``max_tilt_rad``, from the
  world), not from the pixels a view holds, so two views of one lamella compute the same
  contours (the set is invariant under the view's rotation and mirror). Cached per
  (crystal, high tension, orientation, tilt range, acceptance, caps).
- **Sub-samples are per pixel**: a tilt source returns each pixel's own number of samples
  (a flat sample array and per-pixel counts), so only the steep pixels pay for them; the
  tilts are computed per batch of pixels (at most ``_MAX_SAMPLES`` samples) and never
  kept, which bounds the memory of a large view (a 1024^2 view of a buckled window held
  445 MB with one sub-sample count for the whole lamella, ~120 MB now, 2026-10-15).

API:

- :class:`DiffractionParams` (``absorption_ratio``, ``bf_model``, ``gain``,
  ``normalisation``, ``max_outside``, ``max_inside``, ``max_nm``, ``stem_max``,
  ``loss_bound``, ``defocus_m``), :class:`CrystalPatch` (``tilts(slice)`` -> flat
  (tilt_x, tilt_y) and the per-pixel sample counts, ``max_tilt_rad``, ``take(index)``;
  tilt given or from a lazy :class:`TiltSource`; optional ``pixels`` and ``view``).
- ``tem_factors(patches, optics)`` -> list (per patch) of float32 factors or None.
- ``stem_deltas(patches, optics)`` -> list (per patch) of dict channel -> float32 or None.
- ``orientation_mean(crystal, phase, ht_v, acceptance_rad, params, thickness_nm)`` ->
  float32 normalisation at those thicknesses; ``mean_absorption(phase, ht_v,
  acceptance_rad)`` -> mu_0 (1/nm).
- ``clear_caches()``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from . import _detmath as dm
from . import diffraction, phasetable
from .crystals import CRYSTALS, Reflections
from .scattering import wavelength_a
from .types import StemDetector, StemOptics, TemOptics

#: The bright-field models and gain treatments a patch may ask for.
_BF_MODELS = ("dynamical", "symmetric")
_GAINS = ("kept", "clipped")
_NORMALISATIONS = ("orientation", "none")
#: Uniformly random beam directions of the orientation average, and their fixed seed.
_DIRECTIONS = 1536
_DIRECTION_SEED = 20261014
#: Thickness nodes of the normalisation table: geometric from this (nm) to ``max_nm``.
_NORM_T0_NM = 1.0
_NORM_NODES = 16
#: The reflection pool the acceptance partitions are read from reaches this |g| (1/A).
_PARTITION_G_MAX = 3.0
#: The contour factor fades to 1 from this share of ``max_nm`` to ``max_nm``.
_FADE_START = 0.75
#: The absorption ratio's grid in the normalisation tables (interpolated between).
_A_STEP = 0.01
#: Thicknesses (nm) mu_0 = -ln T / t is read at; the smallest is used.
_MU0_T_NM = (5.0, 10.0, 20.0, 40.0, 70.0, 100.0, 150.0, 200.0, 300.0, 400.0)
#: Most samples (pixels times sub-samples) per diffraction call: bounds a view's memory.
_MAX_SAMPLES = 1 << 20
#: The most samples a lazy tilt source gives one pixel (4 x 4).
MAX_SAMPLES_PER_PIXEL = 16
#: A Bragg image displaced by less than this (view pixels) is left in place (defocus).
_MIN_SHIFT_PX = 0.05
#: The STEM orientation average is keyed on the probe rounded to these (rad, 1, rad).
_STEM_ANGLE_STEP = 1e-4
_STEM_CL_STEP = 1e-3


@dataclass(frozen=True)
class DiffractionParams:
    """How a crystal's bend contours are computed (the world draws these; see module doc).

    ``absorption_ratio``: A = xi_g / xi'_g (capped per reflection by the mean absorption
    at the view's acceptance); ``bf_model``: ``"dynamical"`` or ``"symmetric"``;
    ``gain``: ``"kept"`` (Borrmann gain kept, product bounded at the open level) or
    ``"clipped"``; ``normalisation``: ``"orientation"`` or ``"none"``;
    ``max_outside`` / ``max_inside``: the reflection caps of
    :func:`.diffraction.default_reflections`; ``max_nm``: the crystalline thickness from
    which contours fade out (to none at ``max_nm``); ``stem_max``: the cap on reflections
    of the STEM deltas, 0 for none (module docstring: at a typical survey geometry they
    stay below 5e-5 of the beam and cost 70-160 ms a view); ``loss_bound``: c of
    :func:`.diffraction.bend_contrast`'s ``anomalous_loss_bound`` (the anomalous losses of
    reflections excited together compound to at most c times the mean loss);
    ``defocus_m``: the TEM image's defocus (m; module docstring, "Defocus"): each
    reflection inside the acceptance forms its Bragg image displaced by defocus x lambda g.
    """

    absorption_ratio: float = 0.1
    bf_model: str = "dynamical"
    gain: str = "kept"
    normalisation: str = "orientation"
    max_outside: int = diffraction.DEFAULT_MAX_REFLECTIONS
    max_inside: int = diffraction.DEFAULT_MAX_INSIDE
    max_nm: float = 400.0
    stem_max: int = 0
    loss_bound: float = 1.0
    defocus_m: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.absorption_ratio < 1.0:
            raise ValueError("absorption_ratio must lie in [0, 1)")
        if not (0.0 < self.loss_bound <= 10.0):
            raise ValueError("loss_bound must lie in (0, 10]")
        if not (math.isfinite(self.defocus_m) and abs(self.defocus_m) <= 1e-3):
            raise ValueError("defocus_m must lie within +-1 mm")
        if self.bf_model not in _BF_MODELS:
            raise ValueError(f"bf_model must be one of {_BF_MODELS}")
        if self.gain not in _GAINS:
            raise ValueError(f"gain must be one of {_GAINS}")
        if self.normalisation not in _NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {_NORMALISATIONS}")
        if self.max_outside < 0 or self.max_inside < 0 or self.stem_max < 0:
            raise ValueError("reflection caps must be >= 0")
        if not (self.max_nm > 0.0 and math.isfinite(self.max_nm)):
            raise ValueError("max_nm must be positive and finite")


class TiltSource(Protocol):
    """Where a patch's tilt comes from when it is not given as arrays: a crystal's
    lattice tilt as one view samples it, computed (e.g. solved) on first use.

    ``tilts(x_m, y_m)`` returns the samples of the pixels centred there, flat and in
    pixel order (tilt_x, tilt_y float32 (m,)), and how many each pixel has (counts (n,),
    1 to ``MAX_SAMPLES_PER_PIXEL``)."""

    @property
    def max_tilt_rad(self) -> float: ...

    def tilts(
        self, x_m: np.ndarray, y_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True, eq=False)
class CrystalPatch:
    """Per-pixel diffraction inputs of one crystalline footprint (see the module docstring).

    ``key`` groups the patches of one crystal (one lamella: they share one diffraction
    call); ``crystal`` is a ``crystals.CRYSTALS`` key and ``phase`` the ``materials``
    phase it is imaged as; ``orientation`` (3, 3) maps crystal vectors to the VIEW frame
    (``diffraction.orientation_in_view``), ``orientation_world`` to the world frame;
    ``thickness_nm`` (n,) float32 is the crystalline core of each pixel.

    The tilt, either given: ``tilt_x`` / ``tilt_y`` (n, k) float32, k sub-samples of
    each pixel, view frame, the convention of :func:`.diffraction.tilt_matrix` (the
    lattice normal turning towards +x / +y), with ``max_tilt`` the crystal's whole tilt
    range; or lazy: a ``source`` (:class:`TiltSource`) and the pixels' world centres
    ``x_m`` / ``y_m`` (n,), so that nothing is computed (a plate solved) unless imaging
    needs the tilt (``tilts()``, ``max_tilt_rad``). The tilt range and the world
    orientation choose the reflection set, so they are the crystal's, not the view's.
    Tilts are computed per call and not kept, so a patch (and a view holding it) stays
    light: imaging asks for them in chunks of pixels. ``pixels`` (n,) and ``view`` (ny,
    nx, pixel_m), optional: where the pixels lie in the view, which defocus needs to
    displace the Bragg images (module docstring, "Defocus"); without them a patch is
    imaged in focus.
    """

    key: int
    crystal: str
    phase: str
    orientation: np.ndarray
    orientation_world: np.ndarray
    thickness_nm: np.ndarray
    params: DiffractionParams = DiffractionParams()
    tilt_x: np.ndarray | None = None
    tilt_y: np.ndarray | None = None
    max_tilt: float | None = None
    source: TiltSource | None = None
    x_m: np.ndarray | None = None
    y_m: np.ndarray | None = None
    pixels: np.ndarray | None = None
    view: tuple[int, int, float] | None = None

    def __post_init__(self) -> None:
        if self.crystal not in CRYSTALS:
            raise KeyError(f"unknown crystal {self.crystal!r}; known: {sorted(CRYSTALS)}")
        n = np.shape(self.thickness_nm)[0] if np.ndim(self.thickness_nm) else -1
        for name in ("orientation", "orientation_world"):
            if np.shape(getattr(self, name)) != (3, 3):
                raise ValueError(f"{name} must be a (3, 3) matrix")
        if self.source is None:
            tx, ty = np.shape(self.tilt_x), np.shape(self.tilt_y)
            if len(tx) != 2 or tx != ty or tx[0] != n or tx[1] < 1 or self.max_tilt is None:
                raise ValueError(
                    "give tilt_x and tilt_y as (n, k) with n = len(thickness_nm) and "
                    "max_tilt, or a source with x_m and y_m"
                )
        elif np.shape(self.x_m) != (n,) or np.shape(self.y_m) != (n,):
            raise ValueError("x_m and y_m must be (n,) with n = len(thickness_nm)")
        if (self.pixels is None) != (self.view is None):
            raise ValueError("give pixels and view together")
        if self.pixels is not None and np.shape(self.pixels) != (n,):
            raise ValueError("pixels must be (n,) with n = len(thickness_nm)")

    def __len__(self) -> int:
        return int(np.shape(self.thickness_nm)[0])

    @property
    def samples_per_pixel(self) -> int:
        """The most samples one pixel may have (given: k; lazy: the protocol's bound)."""
        if self.source is None:
            return int(np.shape(self.tilt_x)[1])
        return MAX_SAMPLES_PER_PIXEL

    @property
    def max_tilt_rad(self) -> float:
        """The crystal's whole tilt range (rad); a lazy source computes it now."""
        if self.source is None:
            return float(self.max_tilt)  # type: ignore[arg-type]
        return float(self.source.max_tilt_rad)

    def tilts(self, sl: slice = slice(None)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tilt_x, tilt_y) float32 (m,), the samples of the pixels ``sl`` in pixel order,
        and the samples per pixel (n,) (a lazy source computes them now)."""
        if self.source is None:
            tx = np.asarray(self.tilt_x, np.float32)[sl]
            n, k = tx.shape
            return (tx.reshape(-1), np.asarray(self.tilt_y, np.float32)[sl].reshape(-1),
                    np.full(n, k, np.int64))  # fmt: skip
        tx, ty, counts = self.source.tilts(
            np.asarray(self.x_m)[sl], np.asarray(self.y_m)[sl]
        )
        return (np.asarray(tx, np.float32), np.asarray(ty, np.float32),
                np.asarray(counts, np.int64))  # fmt: skip

    def take(self, index: Any) -> CrystalPatch:
        """The patch on a subset (or a repetition) of its pixels, rows in ``index`` order."""
        idx = np.asarray(index)
        pixels = None if self.pixels is None else np.asarray(self.pixels)[idx]
        if self.source is None:
            return dataclasses.replace(
                self,
                tilt_x=np.asarray(self.tilt_x)[idx],
                tilt_y=np.asarray(self.tilt_y)[idx],
                thickness_nm=np.asarray(self.thickness_nm)[idx],
                pixels=pixels,
            )
        return dataclasses.replace(
            self,
            x_m=np.asarray(self.x_m)[idx],
            y_m=np.asarray(self.y_m)[idx],
            thickness_nm=np.asarray(self.thickness_nm)[idx],
            pixels=pixels,
        )


# --------------------------------------------------------------------------- reflection sets


def _matrix_key(u: np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(x), 12) for x in np.asarray(u, dtype=np.float64).ravel())


@functools.lru_cache(maxsize=512)
def _reflections(
    crystal: str,
    ht_v: float,
    u_key: tuple[float, ...],
    max_tilt_rad: float,
    acceptance_rad: float | None,
    max_outside: int,
    max_inside: int,
) -> Reflections:
    """:func:`.diffraction.default_reflections` for one crystal's world orientation, cached."""
    u = np.array(u_key, dtype=np.float64).reshape(3, 3)
    return diffraction.default_reflections(
        CRYSTALS[crystal],
        ht_v,
        u,
        max_tilt_rad,
        acceptance_rad,
        max_count=max_outside,
        max_inside=max_inside,
    )


# --------------------------------------------------------------------------- the absorption


@functools.lru_cache(maxsize=512)
def mean_absorption(phase: str, ht_v: float, acceptance_rad: float) -> float:
    """mu_0 (1/nm): the phase tables' mean loss of ``phase`` at this acceptance, -ln T / t,
    the smallest over ``_MU0_T_NM`` (module docstring, "Absorption tied")."""
    table = phasetable.tem_table((phase,), float(ht_v), float(acceptance_rad))
    t = np.asarray(_MU0_T_NM, dtype=np.float32)
    trans = phasetable.tem_signal(table, {phase: t[None, :]})[0].astype(np.float64)
    mu = -np.log(np.clip(trans, 1e-30, 1.0)) / t.astype(np.float64)
    return float(mu.min())


# --------------------------------------------------------------------------- normalisation


@functools.lru_cache(maxsize=1)
def _directions() -> tuple[np.ndarray, np.ndarray]:
    """Fixed uniformly random beam directions as tilts (integration note 1).

    The same table on every platform: the uniforms are lo + (hi - lo) u from
    ``rng.random`` (two NumPy passes, each rounded), not ``Generator.uniform``, whose C
    fuses the multiply-add on macOS arm64 only, and the
    arcsine is ``_detmath``'s, not the platform's (``np.arcsin`` differed between NumPy's
    AVX2 and AVX-512 kernels in 309 of 4096 probes). 1536 scalar calls,
    about 5 ms once per process."""
    rng = np.random.default_rng(_DIRECTION_SEED)

    def uniform(lo: float, hi: float) -> np.ndarray:
        return lo + (hi - lo) * rng.random(_DIRECTIONS)

    tx = uniform(-math.pi, math.pi)
    ty = np.array([dm.asin(v) for v in uniform(-1.0, 1.0).tolist()])
    return tx.astype(np.float32), ty.astype(np.float32)


@functools.lru_cache(maxsize=64)
def _shell_edges(crystal: str, ht_v: float) -> np.ndarray:
    """The distinct Bragg angles 2 theta_B (rad, ascending) of the crystal's reflections."""
    pool = diffraction._reflection_pool(CRYSTALS[crystal], float(ht_v), _PARTITION_G_MAX)
    return np.unique(np.round(pool.two_theta_rad, 12))


def _partition(crystal: str, ht_v: float, acceptance_rad: float) -> tuple[int, float]:
    """(how many distinct 2 theta_B lie below the acceptance, a representative acceptance
    with the same reflections inside)."""
    edges = _shell_edges(crystal, ht_v)
    acc = float(acceptance_rad)
    n_in = int(np.searchsorted(edges, acc, side="left"))  # inside: 2 theta < acceptance
    if n_in == 0:
        return 0, 0.5 * float(edges[0])
    if n_in >= edges.size:
        return n_in, acc
    return n_in, 0.5 * float(edges[n_in - 1] + edges[n_in])


def _norm_nodes(max_nm: float) -> np.ndarray:
    return np.geomspace(_NORM_T0_NM, max(max_nm, 2.0 * _NORM_T0_NM), _NORM_NODES)


@functools.lru_cache(maxsize=256)
def _norm_table(
    crystal: str,
    phase: str,
    ht_v: float,
    n_in: int,
    acc_rep: float,
    params: DiffractionParams,
) -> np.ndarray:
    """The normalisation on :func:`_norm_nodes` for one acceptance partition (module doc);
    ``params`` reduced to the fields it reads (:func:`_table_params`), A on its grid."""
    cr = CRYSTALS[crystal]
    pool = diffraction._reflection_pool(
        cr, float(ht_v), diffraction.default_g_max_inv_a(acc_rep, ht_v)
    )
    nodes = _norm_nodes(params.max_nm)
    tx, ty = _directions()
    m = tx.size
    bf, _ = diffraction.bend_contrast(
        cr,
        np.eye(3),
        ht_v,
        np.repeat(nodes.astype(np.float32), m),
        np.tile(tx, nodes.size),
        np.tile(ty, nodes.size),
        acc_rep,
        reflections=pool,
        absorption_ratio=params.absorption_ratio,
        bf_model=params.bf_model,  # type: ignore[arg-type]
        borrmann=params.gain == "kept",
        return_df=False,
        mean_absorption_per_nm=mean_absorption(phase, ht_v, acc_rep),
        anomalous_loss_bound=params.loss_bound,
    )
    bf = bf.reshape(nodes.size, m).astype(np.float64)
    table = phasetable.tem_table((phase,), ht_v, acc_rep)
    t_mt = phasetable.tem_signal(table, {phase: nodes[None, :].astype(np.float32)})[0]
    out = np.empty(nodes.size)
    for i in range(nodes.size):
        out[i] = _bounded_mean(bf[i], max(float(t_mt[i]), 1e-12))
    return out


def _bounded_mean(bf: np.ndarray, t_mt: float) -> float:
    """n with mean(min(bf, n / T)) = n: the product T bf / n, bounded at 1, averages to T.

    n = 0 is always a root; the one wanted is the largest, in (0, mean(bf)]: g(n) =
    mean(min(bf, n / T)) - n is positive just above 0 (slope 1 / T - 1 > 0 for T < 1) and
    <= 0 at mean(bf). Bisection.
    """
    hi = float(bf.mean())
    if hi <= 0.0:
        return 1.0
    if float(np.minimum(bf, hi / t_mt).mean()) >= hi * (1.0 - 1e-9):
        return hi  # the bound never binds at the plain mean
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(bf, mid / t_mt).mean()) > mid:
            lo = mid
        else:
            hi = mid
    return max(lo, 1e-6)


def _table_params(params: DiffractionParams, absorption_ratio: float) -> DiffractionParams:
    """The fields a normalisation table depends on, and only those, the rest at their
    defaults, so that its cache key holds nothing else: A, the BF model, the gain, the
    thickness nodes (``max_nm``) and the loss bound. Not the caps (it uses the pool), nor
    the defocus, which it never images (in the key, every new defocus
    the half-grid and thinned-disc priors drew rebuilt an identical table, 25-300 ms)."""
    return DiffractionParams(
        absorption_ratio=absorption_ratio,
        bf_model=params.bf_model,
        gain=params.gain,
        max_nm=params.max_nm,
        loss_bound=params.loss_bound,
    )


def _a_grid(a: float) -> tuple[float, float, float]:
    """(A below on the ``_A_STEP`` grid, A above, the weight of the one above)."""
    k = math.floor(a / _A_STEP + 1e-9)
    lo = round(k * _A_STEP, 10)
    x = (a - lo) / _A_STEP
    if x < 1e-6:
        return lo, lo, 0.0
    hi = round((k + 1) * _A_STEP, 10)
    if hi >= 1.0:  # A < 1: no node above
        return lo, lo, 0.0
    return lo, hi, x


def orientation_mean(
    crystal: str,
    phase: str,
    ht_v: float,
    acceptance_rad: float,
    params: DiffractionParams,
    thickness_nm: Any,
) -> np.ndarray:
    """The normalisation (module docstring) at ``thickness_nm``, float32, log-interpolated
    in thickness and linear in A between its grid's tables."""
    n_in, acc_rep = _partition(crystal, float(ht_v), float(acceptance_rad))
    lo, hi, x = _a_grid(params.absorption_ratio)
    table = _norm_table(crystal, phase, float(ht_v), n_in, acc_rep, _table_params(params, lo))
    if x > 0.0:
        upper = _norm_table(
            crystal, phase, float(ht_v), n_in, acc_rep, _table_params(params, hi)
        )
        table = table + (upper - table) * x
    nodes = _norm_nodes(params.max_nm)
    # the nodes are uniform in log t: index arithmetic instead of a search
    t = np.clip(np.asarray(thickness_nm, dtype=np.float32), nodes[0], nodes[-1])
    xt = np.log(t)
    xt -= np.float32(math.log(nodes[0]))
    xt *= np.float32((nodes.size - 1) / math.log(nodes[-1] / nodes[0]))
    i = np.minimum(xt.astype(np.intp), nodes.size - 2)
    xt -= i
    tab = table.astype(np.float32)
    low = tab[i]
    return low + (tab[i + 1] - low) * xt


@functools.lru_cache(maxsize=64)
def _stem_norm_table(
    crystal: str,
    ht_v: float,
    alpha_rad: float,
    detectors: tuple[StemDetector, ...],
    cl_scale: float,
    descan_offset_rad: float,
    absorption_ratio: float,
    max_nm: float,
) -> dict[str, np.ndarray]:
    """Per channel, the orientation average of the STEM delta on :func:`_norm_nodes` (the
    same random directions, every allowed reflection of the STEM |g| range)."""
    cr = CRYSTALS[crystal]
    pool = diffraction._reflection_pool(cr, float(ht_v), diffraction.DEFAULT_G_MAX_INV_A)
    nodes = _norm_nodes(max_nm).astype(np.float32)
    tx, ty = _directions()
    m = tx.size
    deltas = diffraction.stem_bend_factors(
        cr,
        np.eye(3),
        ht_v,
        np.repeat(nodes, m),
        np.tile(tx, nodes.size),
        np.tile(ty, nodes.size),
        alpha_rad,
        detectors,
        cl_scale,
        reflections=pool,
        absorption_ratio=absorption_ratio,
        descan_offset_rad=descan_offset_rad,
    )
    return {k: v.reshape(nodes.size, m).mean(axis=1, dtype=np.float64) for k, v in deltas.items()}


def _stem_mean(
    crystal: str, optics: StemOptics, params: DiffractionParams, thickness_nm: np.ndarray
) -> dict[str, np.ndarray]:
    """The orientation-averaged STEM delta per channel at ``thickness_nm`` (float32)."""

    def rnd(x: float, step: float) -> float:
        return round(round(float(x) / step) * step, 10)

    table = _stem_norm_table(
        crystal,
        float(optics.ht_v),
        max(rnd(optics.alpha_rad, _STEM_ANGLE_STEP), _STEM_ANGLE_STEP),
        tuple(optics.detectors),
        max(rnd(optics.cl_scale, _STEM_CL_STEP), _STEM_CL_STEP),
        rnd(optics.descan_offset_rad, _STEM_ANGLE_STEP),
        min(rnd(params.absorption_ratio, _A_STEP), 1.0 - _A_STEP),
        float(params.max_nm),
    )
    nodes = _norm_nodes(params.max_nm)
    x = np.log(np.clip(np.asarray(thickness_nm, np.float64), nodes[0], nodes[-1]))
    return {k: np.interp(x, np.log(nodes), v).astype(np.float32) for k, v in table.items()}


# --------------------------------------------------------------------------- per-pixel


def _groups(patches: Sequence[CrystalPatch | None]) -> list[list[int]]:
    """Indices of the non-empty patches, grouped by crystal key (tilts not computed)."""
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(patches):
        if p is not None and len(p):
            groups.setdefault(int(p.key), []).append(i)
    return list(groups.values())


def _fade_weight(thickness_nm: np.ndarray, max_nm: float) -> np.ndarray | None:
    """1 below ``_FADE_START`` max_nm, falling linearly to 0 at max_nm; None if all 1."""
    start = _FADE_START * max_nm
    if float(np.max(thickness_nm, initial=0.0)) <= start:
        return None
    return np.clip((max_nm - thickness_nm) / (max_nm - start), 0.0, 1.0).astype(np.float32)


Piece = tuple[int, int, int]  # (patch index, first pixel, last pixel + 1)


def _batches(patches: Sequence[CrystalPatch | None], idx: list[int]) -> Iterator[list[Piece]]:
    """The group's pixels as batches of pieces, each batch at most ``_MAX_SAMPLES``
    samples at the patches' most samples per pixel (so tilts are computed, and kept,
    one batch at a time)."""
    batch: list[Piece] = []
    room = _MAX_SAMPLES
    for i in idx:
        p = patches[i]
        assert p is not None
        per = max(p.samples_per_pixel, 1)
        start, n = 0, len(p)
        while start < n:
            take = min(n - start, max(room // per, 0))
            if take == 0:
                yield batch
                batch, room = [], _MAX_SAMPLES
                take = min(n - start, max(_MAX_SAMPLES // per, 1))
            batch.append((i, start, start + take))
            room -= take * per
            start += take
    if batch:
        yield batch


def _batch_inputs(
    patches: Sequence[CrystalPatch | None], batch: list[Piece]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A batch's thickness (n,), sample tilts (m,) and samples per pixel (n,)."""
    t, tx, ty, counts = [], [], [], []
    for i, a, b in batch:
        p = patches[i]
        assert p is not None
        x, y, c = p.tilts(slice(a, b))
        t.append(np.asarray(p.thickness_nm, np.float32)[a:b])
        tx.append(x)
        ty.append(y)
        counts.append(c)

    def cat(parts: list[np.ndarray]) -> np.ndarray:
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    return cat(t), cat(tx), cat(ty), cat(counts)


def _pixel_mean(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per pixel, the mean of its consecutive samples (float32)."""
    if counts.size == values.size:
        return np.asarray(values, np.float32).reshape(-1)
    starts = np.cumsum(counts) - counts
    sums = np.add.reduceat(np.asarray(values, np.float64).reshape(-1), starts)
    return (sums / counts).astype(np.float32)


def _scatter(values: np.ndarray, batch: list[Piece], out: dict[int, np.ndarray]) -> None:
    """Per-pixel batch values back into each patch's array."""
    start = 0
    for i, a, b in batch:
        out[i][a:b] = values[start : start + b - a]
        start += b - a


@dataclass(frozen=True)
class _Moved:
    """The reflections inside the acceptance whose Bragg images defocus displaces: their
    rows in the reflection set and displacements in view pixels (columns, rows)."""

    index: np.ndarray
    shift_px: np.ndarray


def _displaced_set(
    patches: Sequence[CrystalPatch | None], idx: list[int], refl: Reflections, acc: float,
    ht: float,
) -> _Moved | None:  # fmt: skip
    """The inside reflections a defocus displaces by at least ``_MIN_SHIFT_PX`` (module
    docstring, "Defocus"), or None (in focus, none inside, or a patch of the group that
    does not say where its pixels lie)."""
    p0 = patches[idx[0]]
    assert p0 is not None
    if p0.params.defocus_m == 0.0 or any(patches[i].view is None for i in idx):  # type: ignore[union-attr]
        return None
    inside = np.flatnonzero(refl.two_theta_rad < acc)
    if inside.size == 0:
        return None
    g_view = refl.g[inside] @ np.asarray(p0.orientation, np.float64).T  # 1/A, view frame
    pixel_m = float(p0.view[2])  # type: ignore[index]
    shift = p0.params.defocus_m * wavelength_a(ht) * g_view[:, :2] / pixel_m
    keep = np.hypot(shift[:, 0], shift[:, 1]) >= _MIN_SHIFT_PX
    if not keep.any():
        return None
    return _Moved(inside[keep], shift[keep])


class _Raster:
    """The pixels of one crystal in a view, on a raster of their bounding box padded by
    ``pad`` zero pixels: images on them are read back displaced by up to ``pad`` - 2
    pixels (module docstring, "Defocus")."""

    def __init__(self, pixels: np.ndarray, shape: tuple[int, int], pad: int) -> None:
        self.ny, self.nx = int(shape[0]), int(shape[1])
        rows, cols = np.divmod(np.asarray(pixels, np.int64), self.nx)
        self.rows, self.cols = rows, cols
        self.r0, self.c0 = int(rows.min()), int(cols.min())
        self.h, self.w = int(rows.max()) - self.r0 + 1, int(cols.max()) - self.c0 + 1
        self.pad = int(pad)
        self.width = self.w + 2 * self.pad
        self.local = (rows - self.r0) * self.w + (cols - self.c0)  # in the bounding box
        self.padded = (rows - self.r0 + self.pad) * self.width + (cols - self.c0 + self.pad)

    def shifted(self, values: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Per pixel p, ``values`` read at p - shift (bilinear; ``shift`` in pixels, columns
        then rows, at most ``pad`` - 2): 0 where no pixel of the crystal lies, the pixel's
        own value where p - shift falls beyond the view (what lies there is not computed).
        Where several entries share a pixel the raster holds one of them."""
        own = np.asarray(values, np.float32)
        h, w, pad = self.h, self.w, self.pad
        raster = np.zeros((h + 2 * pad) * self.width, np.float32)
        raster[self.padded] = own
        grid = raster.reshape(h + 2 * pad, self.width)
        fy, fx = -float(shift[1]), -float(shift[0])
        iy, ix = math.floor(fy), math.floor(fx)
        if max(abs(iy), abs(ix)) + 2 > pad:
            raise ValueError("a displacement beyond the raster's pad")
        by, ax = np.float32(fy - iy), np.float32(fx - ix)
        read = np.zeros((h, w), np.float32)
        for dy, dx, wgt in ((0, 0, (1 - by) * (1 - ax)), (0, 1, (1 - by) * ax),
                            (1, 0, by * (1 - ax)), (1, 1, by * ax)):  # fmt: skip
            if wgt != 0.0:
                r, c = pad + iy + dy, pad + ix + dx
                read += np.float32(wgt) * grid[r : r + h, c : c + w]
        out = read.ravel()[self.local]
        sy, sx = float(shift[1]), float(shift[0])
        if (self.r0 - sy < 0.0 or self.r0 + h - 1 - sy > self.ny - 1.0
                or self.c0 - sx < 0.0 or self.c0 + w - 1 - sx > self.nx - 1.0):  # fmt: skip
            src_r = self.rows - sy
            src_c = self.cols - sx
            beyond = (src_r < 0.0) | (src_r > self.ny - 1.0) | (src_c < 0.0)
            beyond |= src_c > self.nx - 1.0
            out = np.where(beyond, own, out)
        return out


def _pad(moved: _Moved) -> int:
    """The raster pad holding every displacement of ``moved``."""
    return int(np.ceil(np.abs(moved.shift_px).max(initial=0.0))) + 3


def _shifted(
    values: np.ndarray, pixels: np.ndarray, shape: tuple[int, int], shift: np.ndarray
) -> np.ndarray:
    """``values`` on ``pixels`` (flat indices into a view of ``shape``) read at p - shift
    (:meth:`_Raster.shifted`)."""
    pad = int(np.ceil(np.abs(np.asarray(shift, np.float64)).max())) + 3
    return _Raster(pixels, shape, pad).shifted(values, shift)


def _apply_displaced(
    patches: Sequence[CrystalPatch | None],
    idx: list[int],
    moved: _Moved,
    images: dict[int, np.ndarray],
    raw: dict[int, np.ndarray],
) -> None:
    """raw += sum_j (N D_j displaced by d_j) - N D_j: each inside reflection's Bragg image
    leaves its pixel and lands d_j away (module docstring, "Defocus")."""
    p0 = patches[idx[0]]
    assert p0 is not None and p0.view is not None
    shape = (int(p0.view[0]), int(p0.view[1]))
    pixels = np.concatenate([np.asarray(patches[i].pixels) for i in idx])  # type: ignore[union-attr]
    raster = _Raster(pixels, shape, _pad(moved))
    delta = np.zeros(pixels.size, np.float32)
    for k in range(moved.index.size):
        own = np.concatenate([images[i][k] for i in idx])
        delta += raster.shifted(own, moved.shift_px[k])
        delta -= own
    start = 0
    for i in idx:
        n = raw[i].size
        raw[i] += delta[start : start + n]
        np.maximum(raw[i], np.float32(0.0), out=raw[i])
        start += n


def tem_factors(
    patches: Sequence[CrystalPatch | None], optics: TemOptics
) -> list[np.ndarray | None]:
    """Per patch, the TEM bright-field factor of each pixel (module docstring), or None."""
    out: list[np.ndarray | None] = [None] * len(patches)
    ht, acc = float(optics.ht_v), float(optics.acceptance_rad)
    for idx in _groups(patches):
        p0 = patches[idx[0]]
        assert p0 is not None
        par = p0.params
        refl = _reflections(
            p0.crystal,
            ht,
            _matrix_key(p0.orientation_world),
            round(float(p0.max_tilt_rad), 9),
            acc,
            par.max_outside,
            par.max_inside,
        )
        mu0 = mean_absorption(p0.phase, ht, acc)
        raw = {i: np.empty(len(patches[i]), np.float32) for i in idx}  # type: ignore[arg-type]
        moved = _displaced_set(patches, idx, refl, acc, ht)
        images = (
            {}
            if moved is None
            else {i: np.empty((moved.index.size, len(patches[i])), np.float32) for i in idx}  # type: ignore[arg-type]
        )
        for batch in _batches(patches, idx):
            t, tx, ty, counts = _batch_inputs(patches, batch)
            bf, df = diffraction.bend_contrast(
                CRYSTALS[p0.crystal],
                p0.orientation,
                ht,
                np.repeat(t, counts) if tx.size != t.size else t,
                tx,
                ty,
                acc,
                reflections=refl,
                absorption_ratio=par.absorption_ratio,
                bf_model=par.bf_model,  # type: ignore[arg-type]
                borrmann=par.gain == "kept",
                return_df=moved is not None,
                mean_absorption_per_nm=mu0,
                anomalous_loss_bound=par.loss_bound,
                df_only=None if moved is None else moved.index.tolist(),
            )
            _scatter(_pixel_mean(bf, counts), batch, raw)
            if moved is not None:
                for k, j in enumerate(moved.index):
                    one = _pixel_mean(df[refl.keys[j]], counts)
                    start = 0
                    for i, a, b in batch:
                        images[i][k, a:b] = one[start : start + b - a]
                        start += b - a
        if moved is not None:  # the inside reflections' Bragg images, displaced
            _apply_displaced(patches, idx, moved, images, raw)
        for i in idx:
            p = patches[i]
            assert p is not None
            t = np.asarray(p.thickness_nm, np.float32)
            f = raw[i]
            if par.normalisation == "orientation":
                f = f / orientation_mean(p0.crystal, p0.phase, ht, acc, par, t)
            w = _fade_weight(t, par.max_nm)
            if w is not None:
                f = np.float32(1.0) + (f - np.float32(1.0)) * w
            out[i] = f.astype(np.float32, copy=False)
    return out


def stem_deltas(
    patches: Sequence[CrystalPatch | None], optics: StemOptics
) -> list[dict[str, np.ndarray] | None]:
    """Per patch, the STEM channels' delta_d of each pixel (module docstring), or None."""
    out: list[dict[str, np.ndarray] | None] = [None] * len(patches)
    ht, alpha = float(optics.ht_v), float(optics.alpha_rad)
    on = [p if p is not None and p.params.stem_max > 0 else None for p in patches]
    names = [d.name for d in optics.detectors]
    for idx in _groups(on):
        p0 = patches[idx[0]]
        assert p0 is not None
        par = p0.params
        refl = _reflections(
            p0.crystal,
            ht,
            _matrix_key(p0.orientation_world),
            round(float(p0.max_tilt_rad) + alpha, 9),
            None,
            par.stem_max,
            0,
        )
        raw = {
            name: {i: np.zeros(len(patches[i]), np.float32) for i in idx}  # type: ignore[arg-type]
            for name in names
        }
        for batch in _batches(patches, idx):
            t, tx, ty, counts = _batch_inputs(patches, batch)
            # thicker than max_nm fades to nothing: a thinner table (rows follow the thickest)
            t_eff = np.minimum(t, np.float32(par.max_nm))
            deltas = diffraction.stem_bend_factors(
                CRYSTALS[p0.crystal],
                p0.orientation,
                ht,
                np.repeat(t_eff, counts) if tx.size != t.size else t_eff,
                tx,
                ty,
                alpha,
                optics.detectors,
                optics.cl_scale,
                reflections=refl,
                absorption_ratio=par.absorption_ratio,
                descan_offset_rad=optics.descan_offset_rad,
            )
            for name, d in deltas.items():
                _scatter(_pixel_mean(d, counts), batch, raw[name])
        for i in idx:
            p = patches[i]
            assert p is not None
            t = np.asarray(p.thickness_nm, np.float32)
            t_eff = np.minimum(t, np.float32(par.max_nm))
            mean = (
                _stem_mean(p0.crystal, optics, par, t_eff)
                if par.normalisation == "orientation"
                else None
            )
            w = _fade_weight(t, par.max_nm)
            per: dict[str, np.ndarray] = {}
            for name in names:
                v = raw[name][i]
                if mean is not None:
                    v = v - mean[name]
                if w is not None:
                    v = v * w
                per[name] = v.astype(np.float32, copy=False)
            out[i] = per
    return out


def clear_caches() -> None:
    """Forget every cached reflection set, normalisation table and mean absorption."""
    _reflections.cache_clear()
    _norm_table.cache_clear()
    _stem_norm_table.cache_clear()
    _shell_edges.cache_clear()
    mean_absorption.cache_clear()


__all__ = [
    "CrystalPatch",
    "DiffractionParams",
    "TiltSource",
    "clear_caches",
    "mean_absorption",
    "orientation_mean",
    "stem_deltas",
    "tem_factors",
]
