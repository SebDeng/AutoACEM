"""Per-phase scattering tables: everything per-pixel imaging needs, precomputed.

Per pixel the imaging kernel only gathers and multiplies; all angular physics
lives here, computed once per optical setting and cached.

Event model (Poisson in the number of elastic events n, with M the expected
number in a pixel, M = sum_p a_p mu_p over the phases' amounts a_p):

- n = 0, probability e^-M: the electron keeps its incident direction;
- n = 1, probability M e^-M: one event drawn from the event-weighted mixture of
  the phases' single-event distributions;
- n >= 2, probability 1 - e^-M (1 + M): the angular distribution of the n-fold
  vector sum, TABULATED per phase on a log-M grid by Monte Carlo (a single
  Gaussian of the summed mean-square angle is wrong by 1.4-3.2x for M ~ 1-7: it
  is a narrow core plus a single-scatter tail). Mixtures use the event-weighted
  rule G(M) = sum_p (M_p / M) G_p(M), within ~3% of mixture Monte Carlo.
- Inelastic events are forward, except that in TEM the fraction of the Lenz
  halo (Lorentzian of width theta_E, cut at 10 mrad) outside the acceptance is
  lost; it matters for small apertures.

STEM: the incident direction is uniform in the probe disc (semi-angle alpha);
the fraction landing in an annulus [b1, b2] (scaled by 1 / cl_scale, displaced
by the descan offset) defines, per detector d:
  K_d  = disc overlap of unscattered electrons,
  A_pd = single-event fraction (disc-convolved),
  G_pd(M) = n >= 2 conditional fraction, tabulated on LOGM_GRID.
So s_d = clear * [e^-M K_d + M e^-M sum_p (M_p/M) A_pd + P2(M) sum_p (M_p/M) G_pd(M)].
Every detector gets the direct-beam term: at a survey camera length the
bright-field disc can land on DF-S, so vacuum reads bright.

TEM: parallel illumination, a centred contrast acceptance beta:
  I = clear * [e^-M + M e^-M sum_p (M_p/M) B_p + P2(M) sum_p (M_p/M) H_p(M)]
      * exp(-sum_p a_p mu_in_p f_out_p(beta)).

API:

- ``LOGM_GRID``: np.ndarray of log10(M) nodes, M_j = 1e-3 * 2^(j/4) for
  j = 0..80 (M = 1e-3 .. 1049): four nodes per doubling of M.
- ``StemTable`` (frozen dataclass): ``channels`` (detector names), ``phases``
  (phase keys), ``mu`` (phase -> elastic events per unit), ``k0`` (channel ->
  K_d), ``a1`` (phase -> channel -> A_pd), ``g2`` (phase -> channel ->
  np.ndarray on LOGM_GRID), plus the optical setting it was built for.
- ``stem_table(phase_keys, ht_v, alpha_rad, detectors, cl_scale=1.0,
  descan_offset_rad=0.0)`` -> StemTable; ``detectors`` a tuple of
  ``types.StemDetector``; ``phase_keys`` keys of ``materials.PHASES`` (or
  ``materials.Phase`` objects, for phases outside the table); cached on its
  arguments; deterministic (seeded Monte Carlo).
- ``TemTable``: ``phases``, ``mu``, ``mu_in``, ``b1`` (phase -> B_p), ``h2``
  (phase -> np.ndarray on LOGM_GRID), ``f_out`` (phase -> inelastic fraction lost).
- ``tem_table(phase_keys, ht_v, acceptance_rad)`` -> TemTable, cached.
- ``stem_signal(table, amounts, opaque)`` -> dict channel -> fraction of incident
  electrons reaching that detector, per pixel (float32 arrays), using the formula
  above; ``amounts`` maps phase key -> per-pixel amount array; phases absent from
  ``amounts`` contribute nothing (a key the table does not hold is an error).
- ``tem_signal(table, amounts, opaque)`` -> per-pixel transmitted fraction inside
  the acceptance (float32).
- ``clear_caches()`` drops every cached table (tests, memory).
- ``PLURAL_CACHE_SIZE``: how many (phase, HT) Monte Carlos are cached (every phase of
  the table at three high tensions; ~0.53 MB each, see the constant).
Both signals cost no more than a few gathers, exps and FMAs per pixel and per
phase (about 10 ms for 3 STEM channels at 512^2 with 4 phases on one core;
measured 6.4 ms for STEM and 4.2 ms for TEM on a 2026 laptop).

How the tables are built, and why it is cheap:

- The Monte Carlo depends only on the phase and the high tension, never on the
  detectors, so it runs once per (phase, HT) and is cached as radial histograms
  of the n >= 2 vector sums on every LOGM_GRID node. A STEM or TEM table for a
  new probe angle, camera length, descan offset or acceptance is then a few
  matrix-vector products (milliseconds), so a generator may draw those per view.
- Common random numbers: each electron draws one uniform u and one sequence of
  events; on every node its n is the n >= 2 Poisson quantile of u at that M, and
  its sum the cumulative sum of its first n events. The curves G(M) are then
  smooth across nodes and the cost is one event sequence per electron, not one
  per node.
- Above M = 32.8 each node is the vector sum of two independent samples of the
  node four steps (one doubling) below: Poisson(M) is the sum of two
  Poisson(M/2), and the n >= 2 condition is negligible there (P < 2e-6).
- The incident direction is not sampled: for a sum vector S the fraction of the
  uniform probe disc that lands in the annulus is the exact lens-area kernel at
  |S| (azimuth-averaged against the descan offset), which is the expectation of
  sampling it and has lower variance.
- N_ELECTRONS = 131072 per node: the binomial bound is 0.5 / sqrt(N) = 0.0014;
  the doubled nodes reuse each sample in two sums, which raises their error up
  to ~1.5x that. Measured seed-to-seed spread over 8 seeds (Si and Au, 300 kV,
  HAADF / DF-S / BF-S at alpha 30 mrad, TEM at 11.8 and 30 mrad): at most 0.0022
  on any entry. One (phase, HT) costs ~0.45 s on one core.
- Above the last node (M > 1049, e.g. > 140 um of Si or > 11 um of Au) the n >= 2
  fractions are held at their last value; such material is opaque in practice
  and a world should mark it so.
- TEM's H_p(M) is made non-increasing with a running minimum. It cannot rise:
  the single-event density is radially decreasing, so is every n-fold sum's,
  and a centred disc then holds less after each further event. Only the far
  tail (M > 100, H ~ 1e-4, a few electrons per node) is touched.

Per pixel, s_d = e^-M (K_d + sum_p M_p A_pd) + (P2(M) / M) sum_p M_p G_pd(M):
e^-M and P2 / M are exact (expm1 avoids the cancellation in P2 at small M), and
only the Monte Carlo tables G are interpolated, linearly in log10 M between
LOGM_GRID nodes (held flat below the first node, where n >= 2 means n = 2). One
log, one exp, one expm1, then two gathers and a few multiply-adds per phase and
channel. At M = 0 every M_p is 0 and the signal is exactly K (STEM) or 1 (TEM).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from . import scattering as sc
from .materials import Phase
from .materials import phase as lookup_phase
from .types import StemDetector

#: log10 of the step between nodes: four nodes per doubling of M.
LOGM_STEP = math.log10(2.0) / 4.0
#: log10(M) nodes of the n >= 2 tables: M_j = 1e-3 * 2^(j/4), j = 0..80.
LOGM_GRID = -3.0 + LOGM_STEP * np.arange(81)
LOGM_GRID.setflags(write=False)

#: Electrons per Monte Carlo node (measured error <= 0.0022 per entry; see the docstring).
N_ELECTRONS = 131072
#: Last node sampled directly (M = 32.8); nodes above are built by doubling.
_DIRECT_TOP = 60
_DOUBLING = 4  # nodes per doubling of M
_CHUNK = 16384  # electrons per Monte Carlo chunk (bounds the transient memory)
# The salt keeps the name the package had when the tables were first drawn: changing it
# redraws every plural table and so every view.
_SEED_SALT = "autoacem-lowmag plural-v1"

#: Radial histogram of the summed angle: bin 0 is [0, R_MIN), bins 1..N_BINS are
#: log-spaced up to R_MAX, the last bin is [R_MAX, inf). 0.77% wide bins.
R_MIN_RAD = 1e-5
R_MAX_RAD = 2.0
N_BINS = 1600
_EDGES = np.geomspace(R_MIN_RAD, R_MAX_RAD, N_BINS + 1)
_DLOG = math.log(R_MAX_RAD / R_MIN_RAD) / N_BINS
_R_REP = np.concatenate([[0.5 * R_MIN_RAD], np.sqrt(_EDGES[:-1] * _EDGES[1:]), [R_MAX_RAD]])


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


class _ReadOnly(Mapping[str, Any]):
    """A read-only mapping that pickles (``types.MappingProxyType`` does not).

    Cached tables are shared by every caller, so nothing may change them in
    place; a generator that ships tables to worker processes must still be able
    to pickle them.
    """

    __slots__ = ("_d",)

    def __init__(self, d: Mapping[str, Any]) -> None:
        self._d = dict(d)

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def __repr__(self) -> str:
        return repr(self._d)


def _frozen(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return _ReadOnly(d)


# -- tables ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StemTable:
    """Per-phase STEM scattering numbers for one optical setting (see the module docstring)."""

    channels: tuple[str, ...]
    phases: tuple[str, ...]
    mu: Mapping[str, float]
    k0: Mapping[str, float]
    a1: Mapping[str, Mapping[str, float]]
    g2: Mapping[str, Mapping[str, np.ndarray]]
    ht_v: float = float("nan")
    alpha_rad: float = float("nan")
    cl_scale: float = 1.0
    descan_offset_rad: float = 0.0
    _lerp: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._lerp is None:
            tab = np.empty((len(self.phases), len(self.channels), 2, len(LOGM_GRID)), np.float32)
            for i, p in enumerate(self.phases):
                for j, d in enumerate(self.channels):
                    tab[i, j] = _lerp_table(self.g2[p][d])
            object.__setattr__(self, "_lerp", _ro(tab))


@dataclass(frozen=True, eq=False)
class TemTable:
    """Per-phase TEM scattering numbers for one high tension and acceptance."""

    phases: tuple[str, ...]
    mu: Mapping[str, float]
    mu_in: Mapping[str, float]
    b1: Mapping[str, float]
    h2: Mapping[str, np.ndarray]
    f_out: Mapping[str, float]
    ht_v: float = float("nan")
    acceptance_rad: float = float("nan")
    _lerp: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._lerp is None:
            tab = np.empty((len(self.phases), 2, len(LOGM_GRID)), np.float32)
            for i, p in enumerate(self.phases):
                tab[i] = _lerp_table(self.h2[p])
            object.__setattr__(self, "_lerp", _ro(tab))


def _lerp_table(plural: np.ndarray) -> np.ndarray:
    """A node table and its step to the next node (0 after the last), for gathers.

    With the last step 0 a lookup clamped to the last node returns that node exactly.
    """
    g = np.asarray(plural, dtype=np.float64)
    if g.shape != LOGM_GRID.shape:
        raise ValueError(f"plural tables live on LOGM_GRID ({LOGM_GRID.size} nodes)")
    return np.stack([g, np.diff(g, append=g[-1])]).astype(np.float32)


# -- the Monte Carlo of plural scattering ------------------------------------------------


def _seed(phase: Phase, ht_v: float) -> int:
    comp = ",".join(f"{int(z)}:{float(n).hex()}" for z, n in phase.composition)
    text = f"{_SEED_SALT}|{comp}|{float(ht_v).hex()}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def _poisson_quantile(m: float, u: np.ndarray, at_least: int) -> np.ndarray:
    """Smallest n >= at_least with P(N <= n | N >= at_least) >= u, N ~ Poisson(m)."""
    hi = int(m + 12.0 * math.sqrt(m) + 30.0)
    n = np.arange(at_least, hi + 1)
    log_fact = np.cumsum(np.log(np.arange(1, hi + 1)))
    log_p = n * math.log(m) - np.concatenate([[0.0], log_fact])[n]
    c = np.cumsum(np.exp(log_p - log_p.max()))
    c /= c[-1]
    c[-1] = 1.0
    return at_least + np.searchsorted(c, u, side="left")


def _radial_bins(r: np.ndarray) -> np.ndarray:
    x = np.floor((np.log(np.maximum(r, 1e-300)) - math.log(R_MIN_RAD)) / _DLOG) + 1.0
    return np.clip(x, 0, N_BINS + 1).astype(np.intp)


@dataclass(frozen=True)
class _Plural:
    """One phase's angular distributions at one HT, as masses per radial bin.

    ``plural`` is kept in float32 when that is exact: each entry
    is a count of electrons over N_ELECTRONS = 2^17, a dyadic fraction of at most 18
    significant bits, so float32 holds it exactly and :meth:`plural64` gives back the
    float64 table bit for bit, in half the memory.
    """

    single: np.ndarray  # (N_BINS + 2,) one event
    plural: np.ndarray  # (len(LOGM_GRID), N_BINS + 2) n >= 2 sums, per node

    def plural64(self) -> np.ndarray:
        """The n >= 2 table in float64 (what the tables are built from)."""
        return np.asarray(self.plural, dtype=np.float64)


#: Entries of the Monte Carlo cache: one per (phase, HT) a process meets. It must hold
#: every pair a preset can draw, or the LRU evicts and rebuilds them (~0.45 s each) all
#: through a long run: the generic preset met 193 pairs in 700 views and rebuilt 20-45
#: tables per 100 views at the former 128. The phase table
#: (95 phases) at three high tensions is 285 pairs; an entry is ~0.53 MB (the float32
#: table, 81 x 1602 x 4 bytes, plus the float64 single-event row), so a full cache is
#: ~170 MB. ``test_phasetable`` checks the size against the phases and the presets' HTs.
PLURAL_CACHE_SIZE = 320


# feature "layered lamellae": 64 held too few (a layered half grid emits up to ~50 phases
# at two high tensions; 128 would hold too few, see PLURAL_CACHE_SIZE)
@lru_cache(maxsize=PLURAL_CACHE_SIZE)
def _plural(phase: Phase, ht_v: float) -> _Plural:
    rng = np.random.default_rng(_seed(phase, ht_v))
    draw = sc.angle_sampler(phase, ht_v, rng)
    n_nodes = len(LOGM_GRID)
    m_nodes = 10.0**LOGM_GRID
    counts = np.zeros((n_nodes, N_BINS + 2), np.float64)
    keep = range(_DIRECT_TOP + 1 - _DOUBLING, _DIRECT_TOP + 1)
    kept: dict[int, list[np.ndarray]] = {j: [] for j in keep}
    nb = N_BINS + 2
    for start in range(0, N_ELECTRONS, _CHUNK):
        n_el = min(_CHUNK, N_ELECTRONS - start)
        u = rng.random(n_el)
        n_top = _poisson_quantile(float(m_nodes[_DIRECT_TOP]), u, 2)
        first = np.concatenate([[0], np.cumsum(n_top)[:-1]])
        total = int(n_top.sum())
        theta = draw(total)
        phi = rng.random(total) * (2.0 * math.pi)
        cx = np.concatenate([[0.0], np.cumsum(theta * np.cos(phi))])
        cy = np.concatenate([[0.0], np.cumsum(theta * np.sin(phi))])
        del theta, phi
        x0, y0 = cx[first], cy[first]
        for j in range(_DIRECT_TOP + 1):
            n = np.minimum(_poisson_quantile(float(m_nodes[j]), u, 2), n_top)
            sx = cx[first + n] - x0
            sy = cy[first + n] - y0
            counts[j] += np.bincount(_radial_bins(np.hypot(sx, sy)), minlength=nb)
            if j in kept:
                kept[j].append(np.stack([sx, sy]))
    window = {j: np.concatenate(kept[j], axis=1) for j in keep}
    for j in range(_DIRECT_TOP + 1, n_nodes):
        base = window.pop(j - _DOUBLING)
        order = rng.permutation(N_ELECTRONS)
        partner = np.empty(N_ELECTRONS, np.intp)
        partner[order] = np.roll(order, -1)  # one N-cycle: nobody is paired with itself
        s = base + base[:, partner]
        counts[j] = np.bincount(_radial_bins(np.hypot(s[0], s[1])), minlength=nb)
        window[j] = s
    plural = counts / N_ELECTRONS
    stored = plural.astype(np.float32)
    if not np.array_equal(stored, plural):  # exact while N_ELECTRONS is 2^k <= 2^24
        stored = plural
    f = sc.single_event_fraction(phase, ht_v, _EDGES)
    single = np.concatenate([[f[0]], np.diff(f), [1.0 - f[-1]]])
    return _Plural(single=_ro(single), plural=_ro(stored))


def _hist_cdf(plural: np.ndarray, radius: float) -> np.ndarray:
    """Fraction of each node's sums with |S| < radius (linear in log r inside a bin)."""
    if math.isinf(radius):
        return np.ones(plural.shape[0])
    if radius <= 0.0:
        return np.zeros(plural.shape[0])
    cum = np.cumsum(plural, axis=1)
    if radius < R_MIN_RAD:
        return plural[:, 0] * (radius / R_MIN_RAD) ** 2  # the first bin is a disc of ~flat density
    if radius >= R_MAX_RAD:
        return cum[:, N_BINS]
    k = min(int((math.log(radius) - math.log(R_MIN_RAD)) / _DLOG) + 1, N_BINS)
    frac = (math.log(radius) - math.log(_EDGES[k - 1])) / _DLOG
    return cum[:, k - 1] + frac * plural[:, k]


# -- building ----------------------------------------------------------------------------


def _resolve(phase_keys: Iterable[str | Phase]) -> tuple[Phase, ...]:
    if isinstance(phase_keys, (str, Phase)):
        phase_keys = (phase_keys,)
    phases = tuple(k if isinstance(k, Phase) else lookup_phase(k) for k in phase_keys)
    keys = [p.key for p in phases]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate phase keys: {keys}")
    return phases


def stem_table(
    phase_keys: Iterable[str | Phase],
    ht_v: float,
    alpha_rad: float,
    detectors: Iterable[StemDetector],
    cl_scale: float = 1.0,
    descan_offset_rad: float = 0.0,
) -> StemTable:
    """The STEM table of these phases for one probe, detector set and camera length (cached)."""
    dets = tuple(detectors)
    names = [d.name for d in dets]
    if not dets or len(set(names)) != len(names):
        raise ValueError(f"need at least one detector, with unique names: {names}")
    for d in dets:
        if not (0.0 <= d.inner_rad < d.outer_rad):
            raise ValueError(f"detector {d.name!r} needs 0 <= inner < outer")
    if not (cl_scale > 0.0 and math.isfinite(cl_scale)):
        raise ValueError("cl_scale must be positive and finite")
    if not (alpha_rad >= 0.0 and math.isfinite(alpha_rad)):
        raise ValueError("alpha_rad must be non-negative and finite")
    return _stem_table(
        _resolve(phase_keys),
        float(ht_v),
        float(alpha_rad),
        dets,
        float(cl_scale),
        abs(float(descan_offset_rad)),
    )


@lru_cache(maxsize=256)
def _stem_table(
    phases: tuple[Phase, ...],
    ht_v: float,
    alpha_rad: float,
    detectors: tuple[StemDetector, ...],
    cl_scale: float,
    descan_offset_rad: float,
) -> StemTable:
    channels = tuple(d.name for d in detectors)
    k0: dict[str, float] = {}
    kernels: dict[str, np.ndarray] = {}
    for d in detectors:
        b1, b2 = d.inner_rad / cl_scale, d.outer_rad / cl_scale
        k0[d.name] = float(sc.disc_annulus_fraction(descan_offset_rad, alpha_rad, b1, b2))
        kernels[d.name] = sc.ring_kernel(_R_REP, alpha_rad, b1, b2, descan_offset_rad)
    mu: dict[str, float] = {}
    a1: dict[str, Mapping[str, float]] = {}
    g2: dict[str, Mapping[str, np.ndarray]] = {}
    for p in phases:
        tab = _plural(p, ht_v)
        plural = tab.plural64()
        mu[p.key] = sc.phase_mu(p, ht_v)[0]
        a1[p.key] = _frozen({c: float(tab.single @ kernels[c]) for c in channels})
        g2[p.key] = _frozen({c: _ro(plural @ kernels[c]) for c in channels})
    return StemTable(
        channels=channels,
        phases=tuple(p.key for p in phases),
        mu=_frozen(mu),
        k0=_frozen(k0),
        a1=_frozen(a1),
        g2=_frozen(g2),
        ht_v=ht_v,
        alpha_rad=alpha_rad,
        cl_scale=cl_scale,
        descan_offset_rad=descan_offset_rad,
    )


def tem_table(phase_keys: Iterable[str | Phase], ht_v: float, acceptance_rad: float) -> TemTable:
    """The TEM table of these phases for one high tension and contrast acceptance (cached).

    ``acceptance_rad`` may be ``math.inf``: every electron passes (elastic and
    inelastic), so the signal is the clear fraction.
    """
    if not acceptance_rad > 0.0:
        raise ValueError("acceptance_rad must be positive")
    return _tem_table(_resolve(phase_keys), float(ht_v), float(acceptance_rad))


@lru_cache(maxsize=256)
def _tem_table(phases: tuple[Phase, ...], ht_v: float, acceptance_rad: float) -> TemTable:
    mu, mu_in, b1, h2, f_out = {}, {}, {}, {}, {}
    for p in phases:
        tab = _plural(p, ht_v)
        mu[p.key], mu_in[p.key] = sc.phase_mu(p, ht_v)
        b1[p.key] = float(sc.single_event_fraction(p, ht_v, acceptance_rad))
        # H(M) cannot rise (module docstring); the running minimum removes the
        # binomial noise of the far tail without touching the rest.
        h = np.minimum.accumulate(np.clip(_hist_cdf(tab.plural64(), acceptance_rad), 0.0, 1.0))
        h2[p.key] = _ro(h)
        weights = [n * sc.inelastic_sigma_a2(z, ht_v) for z, n in p.composition]
        lost = [
            w * sc.inelastic_fraction_outside(z, ht_v, acceptance_rad)
            for w, (z, _) in zip(weights, p.composition, strict=True)
        ]
        f_out[p.key] = float(sum(lost) / sum(weights)) if sum(weights) > 0 else 0.0
    return TemTable(
        phases=tuple(p.key for p in phases),
        mu=_frozen(mu),
        mu_in=_frozen(mu_in),
        b1=_frozen(b1),
        h2=_frozen(h2),
        f_out=_frozen(f_out),
        ht_v=ht_v,
        acceptance_rad=acceptance_rad,
    )


def clear_caches() -> None:
    """Forget every cached table and Monte Carlo (the next call rebuilds them)."""
    _plural.cache_clear()
    _stem_table.cache_clear()
    _tem_table.cache_clear()


# -- per-pixel signals -------------------------------------------------------------------


def _gather_inputs(
    phases: tuple[str, ...], mu: Mapping[str, float], amounts: Mapping[str, Any], opaque: Any
) -> tuple[list[int], list[np.ndarray], np.ndarray, np.ndarray | None]:
    """(indices of the phases present, their event arrays M_p, M, clear), float32."""
    unknown = [k for k in amounts if k not in mu]
    if unknown:
        raise KeyError(f"amounts hold phases the table was not built for: {unknown}")
    present = [k for k in phases if k in amounts]
    if present:
        shape = np.shape(amounts[present[0]])
    elif opaque is not None:
        shape = np.shape(opaque)
    else:
        raise ValueError("need at least one amount array or an opaque array to know the shape")
    m_total = np.zeros(shape, np.float32)
    m_parts = []
    for k in present:
        mp = np.multiply(np.asarray(amounts[k], dtype=np.float32), np.float32(mu[k]))
        if mp.shape != m_total.shape:
            raise ValueError(f"amount of {k!r} has shape {mp.shape}, expected {shape}")
        np.maximum(mp, np.float32(0.0), out=mp)
        m_total += mp
        m_parts.append(mp)
    clear = None
    if opaque is not None:
        clear = np.subtract(np.float32(1.0), np.asarray(opaque, dtype=np.float32))
        np.clip(clear, np.float32(0.0), np.float32(1.0), out=clear)
    index = {k: i for i, k in enumerate(phases)}
    return [index[k] for k in present], m_parts, m_total, clear


def _event_split(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(e^-M, P2(M) / M or 0, node index, fraction to the next node) of every pixel's M."""
    e = np.negative(m)
    np.exp(e, out=e)
    p2m = np.negative(m)
    np.expm1(p2m, out=p2m)
    np.negative(p2m, out=p2m)
    p2m -= m * e  # P2 = 1 - e^-M - M e^-M, without the cancellation at small M
    np.divide(p2m, m, out=p2m, where=m > 0.0)  # at M = 0, P2 is already exactly 0
    with np.errstate(divide="ignore"):
        x = np.log10(m)
    x -= np.float32(LOGM_GRID[0])
    x *= np.float32(1.0 / LOGM_STEP)
    np.clip(x, np.float32(0.0), np.float32(LOGM_GRID.size - 1), out=x)
    i = x.astype(np.intp)
    x -= i
    return e, p2m, i, x


def _plural_sum(
    tab: np.ndarray,
    idx: list[int],
    m_parts: list[np.ndarray],
    mf_parts: list[np.ndarray],
    i: np.ndarray,
) -> np.ndarray:
    """sum_p M_p G_p(M), G (``tab[p, 0]``, steps ``tab[p, 1]``) linear in log10 M."""
    acc = np.zeros_like(m_parts[0]) if m_parts else np.zeros(i.shape, np.float32)
    for p, mp, mf in zip(idx, m_parts, mf_parts, strict=True):
        v = tab[p, 0][i]  # fancy indexing: several times faster than np.take(out=...)
        v *= mp
        acc += v
        v = tab[p, 1][i]
        v *= mf
        acc += v
    return acc


def stem_signal(
    table: StemTable, amounts: Mapping[str, Any], opaque: Any = None
) -> dict[str, np.ndarray]:
    """Fraction of the incident electrons reaching each detector, per pixel (float32).

    ``amounts`` maps phase keys to per-pixel amounts (the phase's unit);
    ``opaque`` is the covered fraction that stops the beam (None: nothing).
    """
    idx, m_parts, m, clear = _gather_inputs(table.phases, table.mu, amounts, opaque)
    e, p2m, i, f = _event_split(m)
    mf_parts = [mp * f for mp in m_parts]
    tab = table._lerp
    assert tab is not None
    out: dict[str, np.ndarray] = {}
    for c, name in enumerate(table.channels):
        acc = _plural_sum(tab[:, c], idx, m_parts, mf_parts, i)
        acc *= p2m
        single = np.full_like(m, np.float32(table.k0[name]))
        for p, mp in zip(idx, m_parts, strict=True):
            a = np.float32(table.a1[table.phases[p]][name])
            if a != 0.0:
                single += mp * a
        single *= e
        acc += single
        if clear is not None:
            acc *= clear
        out[name] = acc
    return out


def tem_signal(table: TemTable, amounts: Mapping[str, Any], opaque: Any = None) -> np.ndarray:
    """Fraction of the incident electrons inside the acceptance, per pixel (float32)."""
    idx, m_parts, m, clear = _gather_inputs(table.phases, table.mu, amounts, opaque)
    e, p2m, i, f = _event_split(m)
    mf_parts = [mp * f for mp in m_parts]
    tab = table._lerp
    assert tab is not None
    acc = _plural_sum(tab, idx, m_parts, mf_parts, i)
    acc *= p2m
    single = np.ones_like(m)
    loss = None
    for p, mp in zip(idx, m_parts, strict=True):
        k = table.phases[p]
        single += mp * np.float32(table.b1[k])
        c = table.mu_in[k] * table.f_out[k] / table.mu[k]  # a mu_in f_out = M_p mu_in f_out / mu
        if c > 0.0:
            term = mp * np.float32(c)
            loss = term if loss is None else np.add(loss, term, out=loss)
    single *= e
    acc += single
    if loss is not None:
        np.negative(loss, out=loss)
        acc *= np.exp(loss, out=loss)
    if clear is not None:
        acc *= clear
    return acc


__all__ = [
    "LOGM_GRID",
    "LOGM_STEP",
    "N_ELECTRONS",
    "PLURAL_CACHE_SIZE",
    "StemTable",
    "TemTable",
    "clear_caches",
    "stem_signal",
    "stem_table",
    "tem_signal",
    "tem_table",
]
