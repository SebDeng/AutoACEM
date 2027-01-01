"""Per-phase tables and the per-pixel signals: contrast order, plural scattering, speed."""

from __future__ import annotations

import itertools
import math
import pickle

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import materials as m
from autoacem_scene import phasetable as pt
from autoacem_scene import scattering as sc
from autoacem_scene.types import StemDetector

# Typical survey rings: HAADF 61-200, DF-S 10.13-51.71, BF-S 0-9.81 mrad. Test data, not code.
DETS = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)


def _px(value: float) -> np.ndarray:
    return np.full((1, 1), value, np.float32)


def _stem(table: pt.StemTable, opaque: float = 0.0, **amounts: float) -> dict[str, float]:
    sig = pt.stem_signal(table, {k: _px(v) for k, v in amounts.items()}, _px(opaque))
    return {k: float(v[0, 0]) for k, v in sig.items()}


def _tem(table: pt.TemTable, opaque: float = 0.0, **amounts: float) -> float:
    return float(pt.tem_signal(table, {k: _px(v) for k, v in amounts.items()}, _px(opaque))[0, 0])


@pytest.fixture(scope="module")
def stem300() -> pt.StemTable:
    return pt.stem_table(("graphene", "MoS2", "a-C", "Si", "Au"), 300e3, 30e-3, DETS)


def test_logm_grid_covers_the_contract_range():
    # Contract: nodes cover at least M = 1e-3 .. 100; four per doubling of M.
    grid = pt.LOGM_GRID
    assert grid[0] <= -3.0 + 1e-12 and grid[-1] >= 2.0
    assert not grid.flags.writeable
    np.testing.assert_allclose(np.diff(grid), math.log10(2.0) / 4.0)


def test_direct_beam_overlap_and_dfs_order(stem300):
    # Computed: K = 0.886 on DF-S, 0.107 on BF-S, 0 on HAADF at
    # alpha 30 mrad, 300 kV; so DF-S reads vacuum > thin film > opaque = 0.
    assert stem300.k0["DF-S"] == pytest.approx(0.886, abs=1e-3)
    assert stem300.k0["BF-S"] == pytest.approx(0.107, abs=1e-3)
    assert stem300.k0["HAADF"] == 0.0
    vac = _stem(stem300)
    film = _stem(stem300, **{"a-C": 10.0})
    opaque = _stem(stem300, opaque=1.0, **{"a-C": 10.0})
    assert vac["DF-S"] > film["DF-S"] > opaque["DF-S"] == 0.0
    assert vac["BF-S"] > film["BF-S"] > opaque["BF-S"] == 0.0
    # Vacuum is exactly the disc overlap, in float32.
    for name in stem300.channels:
        assert vac[name] == float(np.float32(stem300.k0[name]))


def test_haadf_order_of_common_films(stem300):
    # Mass-thickness order: vacuum < graphene 1L < 2L < 10 nm a-C < 150 nm Si.
    h = [
        _stem(stem300)["HAADF"],
        _stem(stem300, graphene=1.0)["HAADF"],
        _stem(stem300, graphene=2.0)["HAADF"],
        _stem(stem300, **{"a-C": 10.0})["HAADF"],
        _stem(stem300, Si=150.0)["HAADF"],
    ]
    assert h[0] == 0.0
    assert all(a < b for a, b in itertools.pairwise(h))
    # A bilayer is twice a monolayer while both are single scattering.
    assert h[2] / h[1] == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize(
    ("ht_v", "alpha", "ratio"), [(300e3, 30e-3, 16.37), (80e3, 21.4e-3, 14.01)]
)
def test_mos2_per_layer_is_14_to_16_times_graphene(ht_v, alpha, ratio):
    # A separate integration over the same detectors gives 16.37 at 300 kV (alpha 30 mrad)
    # and 14.01 at 80 kV (alpha 21.4 mrad).
    t = pt.stem_table(("graphene", "MoS2"), ht_v, alpha, DETS[:1])
    r = _stem(t, MoS2=1.0)["HAADF"] / _stem(t, graphene=1.0)["HAADF"]
    assert r == pytest.approx(ratio, rel=0.03)
    assert 14.0 * 0.97 <= r <= 16.0 * 1.05


def test_monolayer_mos2_haadf_from_the_table():
    # MoS2 1L, 61-200 mrad, alpha 30 mrad, 80 kV,
    # single scattering 4.56e-3 (wave twin 4.28e-3). Plural adds ~1% at M = 0.03.
    t = pt.stem_table(("MoS2",), 80e3, 30e-3, DETS[:1])
    mu = t.mu["MoS2"]
    assert (1.0 - math.exp(-mu)) * t.a1["MoS2"]["HAADF"] == pytest.approx(4.56e-3, rel=0.10)
    assert _stem(t, MoS2=1.0)["HAADF"] == pytest.approx(4.56e-3, rel=0.10)


# An independent Monte Carlo reference: Si at 300 kV,
# alpha 30 mrad, independent electrons with Poisson-many Lobato events, fractions of
# the incident beam; and TEM BF (parallel beam) inside 11.8 mrad.
SI_HAADF_MC = {150.0: 0.0449, 500.0: 0.1560, 1000.0: 0.3008}
SI_TEM_MC = {150.0: 0.6794, 500.0: 0.2794, 1000.0: 0.0995}


def test_thick_silicon_haadf_rises_then_falls(stem300):
    for t_nm, ref in SI_HAADF_MC.items():
        assert _stem(stem300, Si=t_nm)["HAADF"] == pytest.approx(ref, rel=0.15)
    curve = [_stem(stem300, Si=t)["HAADF"] for t in (50, 150, 500, 1000, 5000, 20000)]
    peak = int(np.argmax(curve))
    assert 0 < peak < len(curve) - 1
    assert curve[-1] < _stem(stem300, Si=1000.0)["HAADF"]  # 20 um below 1 um (MC: 0.276 vs 0.301)


def test_tem_bright_field_falls_with_silicon_thickness():
    t = pt.tem_table(("Si",), 300e3, 11.8e-3)
    for t_nm, ref in SI_TEM_MC.items():
        assert _tem(t, Si=t_nm) == pytest.approx(ref, rel=0.15)
    curve = [_tem(t, Si=x) for x in (0, 10, 50, 150, 500, 1000, 5000, 20000)]
    assert curve[0] == 1.0
    assert all(a > b for a, b in itertools.pairwise(curve))
    # Never rises, out to material no electron crosses (M ~ 7000, past the last node).
    far = [_tem(t, Si=x) for x in np.geomspace(10.0, 1e6, 200)]
    assert all(a >= b - 1e-9 for a, b in itertools.pairwise(far))  # float32 rounding on plateaus


def test_tem_inelastic_halo_outside_a_small_aperture():
    # ``tem_optics``' Lenz halo cut at 10 mrad, 300 kV,
    # extra BF loss outside 2.9 mrad: a-C 10 nm 0.0381, Si 150 nm 0.4330; none at 11.8.
    small = pt.tem_table(("a-C", "Si"), 300e3, 2.9e-3)
    for key, a, ref in (("a-C", 10.0, 0.0381), ("Si", 150.0, 0.4330)):
        lost = 1.0 - math.exp(-a * small.mu_in[key] * small.f_out[key])
        assert lost == pytest.approx(ref, rel=0.03)
    assert pt.tem_table(("a-C",), 300e3, 11.8e-3).f_out["a-C"] == 0.0
    # Everything passes an unlimited acceptance.
    wide = pt.tem_table(("Si",), 300e3, math.inf)
    assert _tem(wide, Si=500.0) == pytest.approx(1.0, abs=1e-6)


def _direct_mc(parts, ht_v, alpha, dets, beta, n_el, seed):
    """Independent mixture Monte Carlo: Poisson events, species by event share, Lobato
    angles by inverse CDF, random azimuths, a uniform point in the probe disc."""
    rng = np.random.default_rng(seed)
    rates = np.array([a * sc.phase_mu(p, ht_v)[0] for p, a in parts])
    total = float(rates.sum())
    n = rng.poisson(total, n_el)
    owner = np.repeat(np.arange(n_el), n)
    which = rng.choice(len(parts), size=owner.size, p=rates / total)
    theta = np.empty(owner.size)
    for k, (p, _) in enumerate(parts):
        sel = which == k
        theta[sel] = sc.angle_sampler(p, ht_v, rng)(int(sel.sum()))
    phi = rng.random(owner.size) * 2.0 * math.pi
    sx = np.bincount(owner, theta * np.cos(phi), minlength=n_el)
    sy = np.bincount(owner, theta * np.sin(phi), minlength=n_el)
    r = alpha * np.sqrt(rng.random(n_el))
    ps = rng.random(n_el) * 2.0 * math.pi
    rad = np.hypot(sx + r * np.cos(ps), sy + r * np.sin(ps))
    stem = {d.name: float(np.mean((rad >= d.inner_rad) & (rad < d.outer_rad))) for d in dets}
    return stem, float(np.mean(np.hypot(sx, sy) < beta))


def test_mixture_rule_against_a_direct_mixture_monte_carlo(stem300):
    # The event-share rule G = sum (M_p/M) G_p(M) is
    # within ~3% of a mixture MC on the n >= 2 part; the whole signal must be within 5%.
    au, ac = m.phase("Au"), m.phase("a-C")
    ref_stem, ref_tem = _direct_mc(
        [(au, 20.0), (ac, 10.0)], 300e3, 30e-3, DETS, 11.8e-3, 300_000, seed=11
    )
    got = _stem(stem300, Au=20.0, **{"a-C": 10.0})
    for name in ("HAADF", "DF-S", "BF-S"):
        assert got[name] == pytest.approx(ref_stem[name], rel=0.05), name
    tem = pt.tem_table(("Au", "a-C"), 300e3, 11.8e-3)
    assert _tem(tem, Au=20.0, **{"a-C": 10.0}) == pytest.approx(ref_tem, rel=0.05)
    # An independent Monte Carlo of the same specimen: HAADF 0.1638, TEM 0.3583.
    assert got["HAADF"] == pytest.approx(0.1638, rel=0.05)


@pytest.mark.parametrize("node", [36, 52, 66])
def test_plural_tables_match_a_direct_conditional_monte_carlo(node):
    # The tables' n >= 2 entries against an independent MC at the node's M (nodes
    # 36 and 52 are sampled directly, 66 is built by doubling); 4-sigma binomial bound.
    si = m.phase("Si")
    mval = 10.0 ** float(pt.LOGM_GRID[node])
    rng = np.random.default_rng(100 + node)
    n_el = 40_000 if mval < 50 else 20_000
    n = rng.poisson(mval, 4 * n_el)
    n = n[n >= 2][:n_el]
    if n.size < n_el:  # small M: keep drawing until there are enough n >= 2 electrons
        extra = rng.poisson(mval, 200 * n_el)
        n = np.concatenate([n, extra[extra >= 2]])[:n_el]
    owner = np.repeat(np.arange(n_el), n)
    theta = sc.angle_sampler(si, 300e3, rng)(owner.size)
    phi = rng.random(owner.size) * 2.0 * math.pi
    sx = np.bincount(owner, theta * np.cos(phi), minlength=n_el)
    sy = np.bincount(owner, theta * np.sin(phi), minlength=n_el)
    r = 30e-3 * np.sqrt(rng.random(n_el))
    ps = rng.random(n_el) * 2.0 * math.pi
    rad = np.hypot(sx + r * np.cos(ps), sy + r * np.sin(ps))
    stem = pt.stem_table(("Si",), 300e3, 30e-3, DETS)
    for d in DETS:
        ref = float(np.mean((rad >= d.inner_rad) & (rad < d.outer_rad)))
        got = float(stem.g2["Si"][d.name][node])
        sigma = math.sqrt(max(ref * (1 - ref), 1e-4) * (1 / n_el + 1 / pt.N_ELECTRONS))
        assert abs(got - ref) <= 4 * sigma + 1e-3, (d.name, got, ref)
    tem = pt.tem_table(("Si",), 300e3, 11.8e-3)
    ref = float(np.mean(np.hypot(sx, sy) < 11.8e-3))
    sigma = math.sqrt(max(ref * (1 - ref), 1e-4) * (1 / n_el + 1 / pt.N_ELECTRONS))
    assert abs(float(tem.h2["Si"][node]) - ref) <= 4 * sigma + 1e-3


def test_zero_material_is_exact_and_opaque_is_dark(stem300):
    shape = (3, 4)
    zero = {k: np.zeros(shape, np.float32) for k in stem300.phases}
    sig = pt.stem_signal(stem300, zero, np.zeros(shape, np.float32))
    for name in stem300.channels:
        assert sig[name].dtype == np.float32 and sig[name].shape == shape
        assert np.all(sig[name] == np.float32(stem300.k0[name]))
    dark = pt.stem_signal(stem300, {"Si": np.full(shape, 100.0, np.float32)}, np.ones(shape))
    assert all(np.all(v == 0.0) for v in dark.values())
    tem = pt.tem_table(("Si", "a-C"), 300e3, 2.9e-3)
    t = pt.tem_signal(tem, {"Si": np.zeros(shape, np.float32)}, None)
    assert t.dtype == np.float32 and np.all(t == 1.0)
    # Half-covered pixels pass half the beam.
    half = pt.tem_signal(tem, {"a-C": np.full(shape, 10.0)}, np.full(shape, 0.5))
    full = pt.tem_signal(tem, {"a-C": np.full(shape, 10.0)}, None)
    np.testing.assert_allclose(half, 0.5 * full, rtol=1e-6)


def test_absent_phases_contribute_nothing_and_unknown_ones_are_errors(stem300):
    rng = np.random.default_rng(5)
    ac = rng.uniform(0, 40, (16, 16)).astype(np.float32)
    alone = pt.stem_table(("a-C",), 300e3, 30e-3, DETS)
    a = pt.stem_signal(stem300, {"a-C": ac})
    b = pt.stem_signal(alone, {"a-C": ac})
    for name in stem300.channels:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-6, atol=1e-9)
    with pytest.raises(KeyError):
        pt.stem_signal(alone, {"a-C": ac, "PMMA": ac})
    with pytest.raises(ValueError):
        pt.stem_signal(alone, {}, None)


def test_signals_are_smooth_in_thickness(stem300):
    # No stair-steps from the table lookup: the HAADF of a thickness ramp is smooth.
    ramp = np.geomspace(1.0, 3000.0, 4000).astype(np.float32).reshape(1, -1)
    h = pt.stem_signal(stem300, {"Si": ramp})["HAADF"][0].astype(np.float64)
    first, second = np.abs(np.diff(h)), np.abs(np.diff(h, 2))
    print(f"max first difference {first.max():.2e}, max second difference {second.max():.2e}")
    # A nearest-node lookup would jump by ~1e-2 between fine nodes.
    assert first.max() < 1e-3 and second.max() < 5e-4


def test_camera_length_scales_the_rings_and_descan_moves_the_disc():
    a = pt.stem_table(("a-C",), 300e3, 30e-3, DETS, cl_scale=2.0)
    halved = tuple(StemDetector(d.name, d.inner_rad / 2.0, d.outer_rad / 2.0) for d in DETS)
    b = pt.stem_table(("a-C",), 300e3, 30e-3, halved)
    for name in a.channels:
        assert a.k0[name] == pytest.approx(b.k0[name], abs=1e-12)
        assert a.a1["a-C"][name] == pytest.approx(b.a1["a-C"][name], abs=1e-12)
        np.testing.assert_allclose(a.g2["a-C"][name], b.g2["a-C"][name], atol=1e-12)
    centred = pt.stem_table(("a-C",), 300e3, 30e-3, DETS)
    off = pt.stem_table(("a-C",), 300e3, 30e-3, DETS, descan_offset_rad=25e-3)
    vac = _stem(off)
    for d in DETS:
        k = float(sc.disc_annulus_fraction(25e-3, 30e-3, d.inner_rad, d.outer_rad))
        assert off.k0[d.name] == pytest.approx(k)
        assert vac[d.name] == pytest.approx(k, rel=1e-6)
    # Shifted 25 mrad, the 30 mrad disc spills past BF-S and past DF-S's outer edge and
    # onto HAADF; scattered electrons are redistributed too.
    assert off.k0["BF-S"] < centred.k0["BF-S"] and off.k0["DF-S"] < centred.k0["DF-S"]
    assert off.k0["HAADF"] == 0.0 and off.a1["a-C"]["HAADF"] > centred.a1["a-C"]["HAADF"]
    # An 8 mrad error moves nothing: BF-S and DF-S's inner circle stay inside the disc,
    # and the disc stays inside DF-S's outer circle.
    small = pt.stem_table(("a-C",), 300e3, 30e-3, DETS, descan_offset_rad=8e-3)
    for name in ("DF-S", "BF-S"):
        assert small.k0[name] == pytest.approx(centred.k0[name], abs=1e-12)


def test_tables_are_read_only_and_pickle(stem300):
    with pytest.raises(TypeError):
        stem300.mu["Si"] = 1.0  # type: ignore[index]
    with pytest.raises(ValueError):
        stem300.g2["Si"]["HAADF"][0] = 1.0
    copy = pickle.loads(pickle.dumps(stem300))
    np.testing.assert_array_equal(copy.g2["Si"]["HAADF"], stem300.g2["Si"]["HAADF"])
    assert pt.stem_table(["graphene", "MoS2", "a-C", "Si", "Au"], 300e3, 30e-3, list(DETS)) is (
        stem300
    )


def test_bad_arguments_are_errors():
    with pytest.raises(KeyError):
        pt.stem_table(("unobtainium",), 300e3, 30e-3, DETS)
    with pytest.raises(ValueError):
        pt.stem_table(("a-C", "a-C"), 300e3, 30e-3, DETS)
    with pytest.raises(ValueError):
        pt.stem_table(("a-C",), 300e3, 30e-3, (StemDetector("x", 0.05, 0.01),))
    with pytest.raises(ValueError):
        pt.stem_table(("a-C",), 300e3, 30e-3, DETS, cl_scale=0.0)
    with pytest.raises(ValueError):
        pt.tem_table(("a-C",), 300e3, 0.0)


@pytest.mark.slow
def test_stem_signal_speed_at_512_with_four_phases():
    # Contract target: <= 10 ms for 3 channels at 512^2 with 4 phases on one core;
    # bounded at about twice the cost at rest, scaled by the machine's load (_timing).
    table = pt.stem_table(("a-C", "graphene", "hydrocarbon", "PMMA"), 300e3, 30e-3, DETS)
    rng = np.random.default_rng(0)
    n = 512
    amounts = {
        "a-C": rng.uniform(0, 30, (n, n)).astype(np.float32),
        "graphene": rng.integers(0, 4, (n, n)).astype(np.float32),
        "hydrocarbon": rng.uniform(0, 3, (n, n)).astype(np.float32),
        "PMMA": rng.uniform(0, 50, (n, n)).astype(np.float32),
    }
    amounts["a-C"][:100] = 0.0
    amounts["PMMA"][:300] = 0.0
    opaque = np.zeros((n, n), np.float32)
    opaque[:, :32] = 1.0
    pt.stem_signal(table, amounts, opaque)
    clock = Clock()
    ms = 1e3 * float(np.median([clock.time(pt.stem_signal, table, amounts, opaque)
                                for _ in range(9)]))  # fmt: skip
    clock.check(ms, 14.0, "stem_signal 512^2, 4 phases, 3 channels, median of 9")


@pytest.mark.slow
def test_tables_are_deterministic_and_build_fast():
    # Same arguments -> identical tables, also after the caches are dropped (seeded MC).
    keys = ("graphene", "Au")
    first = pt.stem_table(keys, 300e3, 30e-3, DETS)
    tem_first = pt.tem_table(keys, 300e3, 11.8e-3)
    pt.clear_caches()
    clock = Clock()
    again, build_s = clock.run(pt.stem_table, keys, 300e3, 30e-3, DETS)
    tem_again = pt.tem_table(keys, 300e3, 11.8e-3)
    assert again is not first
    clock.check(1e3 * build_s, 1900.0, "stem_table build, 2 phases from cold")
    for k in keys:
        assert again.mu[k] == first.mu[k]
        for name in first.channels:
            assert again.a1[k][name] == first.a1[k][name]
            np.testing.assert_array_equal(again.g2[k][name], first.g2[k][name])
        np.testing.assert_array_equal(tem_again.h2[k], tem_first.h2[k])
        assert tem_again.b1[k] == tem_first.b1[k]


# ---------------------------------------------------------------------------------------------
# the Monte Carlo cache holds every (phase, HT) a process meets
# ---------------------------------------------------------------------------------------------


def test_the_cached_monte_carlo_is_exact_in_float32() -> None:
    """The n >= 2 table is kept in float32 only because it is exact there: whole electrons
    over N_ELECTRONS = 2^17, so the float64 tables built from it are unchanged."""
    tab = pt._plural(m.phase("graphene"), 300e3)
    assert tab.plural.dtype == np.float32 and tab.plural64().dtype == np.float64
    counts = tab.plural64() * pt.N_ELECTRONS
    np.testing.assert_array_equal(counts, np.round(counts))
    assert 0.0 <= counts.min() and counts.max() <= pt.N_ELECTRONS < 2**24
    assert pt.N_ELECTRONS & (pt.N_ELECTRONS - 1) == 0  # a power of two
