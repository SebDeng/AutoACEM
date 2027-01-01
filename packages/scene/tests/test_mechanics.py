"""Thin-plate mechanics of a stressed lamella: closed forms, exact plate cases, buckling, speed.

Every comparison of a small SI number goes through :func:`_rel` (``abs=0``):
``pytest.approx``'s default absolute tolerance of 1e-12 would pass any value
near a picometre or a femtojoule.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import mechanics as M

SI = M.plate_material("Si")
SI0 = M.PlateMaterial(SI.youngs_pa, 0.0, SI.density_kg_m3)  # nu = 0: a strip is a beam
H = 50e-9  # pixel, m


def _rel(expected: float, rel: float = 1e-12) -> Any:
    """``pytest.approx`` with a relative tolerance only."""
    return pytest.approx(expected, rel=rel, abs=0.0)


def _strip(
    ny: int, nx: int, t: float = 100e-9, clamp_cols: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A uniform strip along x, clamped over its first ``clamp_cols`` columns."""
    t_map = np.full((ny, nx), t)
    inside = np.ones((ny, nx), dtype=bool)
    clamp = np.zeros((ny, nx), dtype=bool)
    clamp[:, :clamp_cols] = True
    return t_map, inside, clamp


def _x_from_clamp(nx: int, clamp_cols: int) -> np.ndarray:
    """Distance (m) of each column's pixel centre from the clamp's outer pixel edge."""
    return (np.arange(nx) + 0.5 - clamp_cols) * H


def _window(n: int, ratio: int = 1, rim: int = 3, t: float = 50e-9):
    """A window of n x ratio*n free pixels clamped all round (a rigid frame)."""
    ny, nx = n + 2 * rim, ratio * n + 2 * rim
    t_map = np.full((ny, nx), t)
    inside = np.ones((ny, nx), dtype=bool)
    clamp = np.ones((ny, nx), dtype=bool)
    clamp[rim:-rim, rim:-rim] = False
    return t_map, inside, clamp


def _framed(ny: int = 40, nx: int = 80, t_window: float = 60e-9):
    """A 1 um frame with a thin window, welded along its left edge."""
    t_map = np.full((ny, nx), 1e-6)
    t_map[ny // 4 : 3 * ny // 4, nx // 4 : 3 * nx // 4] = t_window
    inside = np.ones_like(t_map, dtype=bool)
    clamp = np.zeros_like(inside)
    clamp[:, :4] = True
    return t_map, inside, clamp


def _plane_residual(w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Least-squares plane coefficients of w over mask (zero for a re-gauged free piece)."""
    rr, cc = np.nonzero(mask)
    basis = np.stack([np.ones(rr.size), rr, cc], axis=1).astype(float)
    coef, *_ = np.linalg.lstsq(basis, w[rr, cc], rcond=None)
    return coef


def _clamped_clamped_strip(n: int, ny: int = 4, nc: int = 3, t: float = 100e-9):
    """A strip of n free pixels between two clamps; its length L and bending stiffness EI."""
    nx = n + 2 * nc
    t_map = np.full((ny, nx), t)
    inside = np.ones((ny, nx), dtype=bool)
    clamp = np.zeros((ny, nx), dtype=bool)
    clamp[:, :nc] = True
    clamp[:, -nc:] = True
    return t_map, inside, clamp, n * H, SI0.youngs_pa * t**3 / 12


def _midspan(w: np.ndarray) -> float:
    """Deflection at the middle of an even strip (the mean of the two central columns)."""
    row, nx = w.shape[0] // 2, w.shape[1]
    return 0.5 * float(w[row, nx // 2 - 1] + w[row, nx // 2])


# ---------------------------------------------------------------------------------------------
# materials and closed forms
# ---------------------------------------------------------------------------------------------


def test_vrh_average_is_exact_for_an_isotropic_solid_and_matches_known_aggregates() -> None:
    e, nu = 200e9, 0.3
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e / (2 * (1 + nu))
    e2, nu2 = M.isotropic_from_cubic(lam + 2 * mu, lam, mu)
    assert e2 == _rel(e)
    assert nu2 == _rel(nu)
    # textbook polycrystal values: Si ~163 GPa / 0.22, Cu ~127 GPa / 0.34, Au ~78 GPa / 0.42
    si, cu, au = (M.PLATE_MATERIALS[k] for k in ("Si", "Cu", "Au"))
    assert si.youngs_pa == _rel(162.7e9, 2e-3)
    assert si.poisson == pytest.approx(0.223, abs=2e-3)
    assert 130e9 < si.youngs_pa < 188e9  # between E<100> and E<111>
    assert cu.youngs_pa == _rel(127e9, 0.02)
    assert cu.poisson == pytest.approx(0.345, abs=0.005)
    assert au.youngs_pa == _rel(78e9, 0.02)
    assert au.poisson == pytest.approx(0.42, abs=0.01)
    assert M.PLATE_MATERIALS["SrTiO3"].youngs_pa == _rel(287e9, 0.02)
    assert si.biaxial_modulus_pa == _rel(si.youngs_pa / (1 - si.poisson))
    assert si.plate_modulus_pa == _rel(si.youngs_pa / (1 - si.poisson**2))
    with pytest.raises(ValueError):
        M.isotropic_from_cubic(100e9, 120e9, 50e9)


def test_material_table_is_valid_and_says_where_each_number_comes_from() -> None:
    assert {"Si", "SrTiO3", "PtC", "a-C", "Cu", "Au"} <= set(M.PLATE_MATERIALS)
    for key, mat in M.PLATE_MATERIALS.items():
        assert mat.youngs_pa > 0 and -1 < mat.poisson < 0.5 and mat.density_kg_m3 > 0, key
        assert mat.source, key
    for key in ("PtC", "a-C"):
        assert M.PLATE_MATERIALS[key].source.startswith("assumed")
    assert M.plate_material("Si") is M.PLATE_MATERIALS["Si"]
    with pytest.raises(KeyError, match="known"):
        M.plate_material("unobtainium")
    for bad in ((-1.0, 0.3, 1000.0), (1e9, 0.5, 1000.0), (1e9, 0.3, 0.0)):
        with pytest.raises(ValueError):
            M.PlateMaterial(*bad)


def test_stoney_curvature_against_hand_values() -> None:
    # 1 GPa x 2 nm on 100 nm, E = 130 GPa and nu = 0.28: M = 180.6 GPa, the Si(001) wafer value
    k = M.stoney_curvature(1e9, 2e-9, 100e-9, 130e9, 0.28)
    assert k == _rel(6 * 1e9 * 2e-9 / (130e9 / 0.72 * (100e-9) ** 2))
    assert k == _rel(6646.15, 1e-5)
    assert M.stoney_curvature(-1e9, 2e-9, 100e-9, 130e9, 0.28) == -k
    assert M.stoney_curvature(1e9, 2e-9, 50e-9, 130e9, 0.28) == _rel(4 * k)
    assert M.stoney_curvature(0.5e9, 4e-9, 100e-9, 130e9, 0.28) == _rel(k)
    arr = M.stoney_curvature(1e9, 2e-9, np.array([100e-9, 200e-9]), 130e9, 0.28)
    np.testing.assert_allclose(arr, [k, k / 4], rtol=1e-12)
    # 1-5 nm net mismatch at 0.5-1 GPa on 100 nm of Si: radii ~70-700 um
    r_small = 1 / M.stoney_curvature(1e9, 5e-9, 100e-9, SI.youngs_pa, SI.poisson)
    r_large = 1 / M.stoney_curvature(0.5e9, 1e-9, 100e-9, SI.youngs_pa, SI.poisson)
    assert 60e-6 < r_small < 80e-6
    assert 600e-6 < r_large < 800e-6


def test_buckling_critical_stress_and_rigidity_against_hand_values() -> None:
    # E = 130 GPa, nu = 0.28, simply supported long plate (k = 4)
    s1 = M.buckling_critical_stress(50e-9, 5e-6, 130e9, 0.28)
    hand = 4 * math.pi**2 * 130e9 * (50e-9) ** 2 / (12 * (1 - 0.28**2) * (5e-6) ** 2)
    assert s1 == _rel(hand)
    assert s1 == _rel(46.4e6, 2e-3)
    assert M.buckling_critical_stress(100e-9, 2e-6, 130e9, 0.28) == _rel(1.160e9, 2e-3)
    assert M.buckling_critical_stress(50e-9, 5e-6, 130e9, 0.28, k=1.0) == _rel(s1 / 4)
    # D = E t^3 / (12 (1 - nu^2)) = 1.1755e-11 J for 100 nm: a value an absolute 1e-12 would hide
    d = M.flexural_rigidity(100e-9, 130e9, 0.28)
    assert d == _rel(130e9 * 1e-21 / (12 * (1 - 0.28**2)))
    assert d == _rel(1.17549e-11, 1e-4)


@pytest.mark.parametrize("nc", [1, 3])
def test_gravity_is_sub_picometre_and_the_plate_solver_reproduces_the_cantilever(nc: int) -> None:
    """Self-weight: ~0.21 pm for 100 nm x 10 um of Si; the solver matches the beam.

    A one-pixel clamp holds the slope like a wide one: the post continues beyond it.
    """
    d = M.cantilever_gravity_deflection(10e-6, 100e-9, SI)
    assert d == _rel(1.5 * 2329 * 9.80665 * 1e-20 / (SI.youngs_pa * 1e-14))
    assert d == _rel(2.1053e-13, 1e-4)
    assert d < 1e-12  # negligible against milling stresses
    ny, nx = 6, 128 + nc
    t, inside, clamp = _strip(ny, nx, clamp_cols=nc)
    sol = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(include_gravity=True), SI0)
    length = (nx - nc) * H
    assert M.cantilever_gravity_deflection(length, 100e-9, SI0) == _rel(3.5324e-14, 1e-4)
    q = SI0.density_kg_m3 * M.STANDARD_GRAVITY_M_S2 * 100e-9
    ei = SI0.youngs_pa * (100e-9) ** 3 / 12
    x = _x_from_clamp(nx, nc)[nc:]
    beam = -q * x**2 * (6 * length**2 - 4 * length * x + x**2) / (24 * ei)  # gravity along -z
    np.testing.assert_allclose(sol.w_m[ny // 2, nc:], beam, rtol=0, atol=2e-3 * abs(beam[-1]))
    up = M.solve_plate(
        t, H, inside, clamp, M.LamellaLoads(include_gravity=True, gravity_z=1.0), SI0
    )
    np.testing.assert_allclose(up.w_m, -sol.w_m, rtol=1e-9, atol=1e-30)
    assert np.all(sol.w_m[:, :nc] == 0.0) and np.all(sol.tilt_x_rad[:, :nc] == 0.0)
    # the weld is rigid whatever thickness the map gives its pixels (none, here)
    bare = M.solve_plate(
        np.where(clamp, 0.0, t),
        H,
        inside & ~clamp,
        clamp,
        M.LamellaLoads(include_gravity=True),
        SI0,
    )
    np.testing.assert_allclose(bare.w_m, sol.w_m, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("ny", [1, 2])
def test_a_strip_one_or_two_pixels_wide_bends_as_a_beam_of_youngs_modulus(ny: int) -> None:
    """Free long edges leave the cross curvature free (anticlastic): a narrow strip has
    rigidity E t^3 / 12, not D, which the free-edge weight D (1 - nu^2) carries."""
    mat = M.PlateMaterial(SI.youngs_pa, 0.3, SI.density_kg_m3)
    t, inside, clamp = _strip(ny, 131)
    sol = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(include_gravity=True), mat)
    beam = -M.cantilever_gravity_deflection(128 * H, 100e-9, mat)
    assert sol.w_m[0, -1] == _rel(beam, 0.01)  # D would give 9% less


# ---------------------------------------------------------------------------------------------
# exact and near-exact plate cases
# ---------------------------------------------------------------------------------------------


def test_uniaxial_eigen_curvature_on_a_clamped_strip_is_exact() -> None:
    ny, nx, nc, kap = 12, 96, 3, 1e4
    t, inside, clamp = _strip(ny, nx, clamp_cols=nc)
    sol = M.solve_plate(
        t, H, inside, clamp, M.LamellaLoads(eigen_curvature_per_m=(kap, 0.0, 0.0)), SI
    )
    x = _x_from_clamp(nx, nc)
    # w = k x^2 / 2 from the clamp's edge, the first free column held at zero (-k h^2 / 8);
    # exact but for the regularising springs (1e-4 of the softest mode, ~1e-5 here)
    expect = 0.5 * kap * x[nc:] ** 2 - kap * H**2 / 8
    np.testing.assert_allclose(
        sol.w_m[:, nc:], np.broadcast_to(expect, (ny, nx - nc)), rtol=1e-4, atol=1e-6 * expect[1]
    )
    # the tilt too, at the far free edge as well (second-order one-sided difference there)
    tilt = np.broadcast_to(np.arctan(kap * x[nc:]), (ny, nx - nc))
    np.testing.assert_allclose(sol.tilt_x_rad[:, nc:], tilt, rtol=1e-4)
    assert np.abs(sol.tilt_y_rad).max() < 1e-6 * np.abs(sol.tilt_x_rad).max()
    np.testing.assert_allclose(sol.mean_curvature[:, nc:], kap / 2, rtol=1e-4)
    assert np.all(sol.w_m[:, :nc] == 0.0)
    assert sol.info["iterations"] <= 1 and sol.info["residual"] < 1e-8
    # mirrored (clamp on the right): the free edge's one-sided difference looks the other way
    flip = M.solve_plate(
        t[:, ::-1],
        H,
        inside[:, ::-1],
        clamp[:, ::-1],
        M.LamellaLoads(eigen_curvature_per_m=(kap, 0.0, 0.0)),
        SI,
    )
    np.testing.assert_allclose(flip.tilt_x_rad[:, ::-1], -sol.tilt_x_rad, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(flip.w_m[:, ::-1], sol.w_m, rtol=1e-9, atol=1e-20)


@pytest.mark.parametrize("ny", [8, 12])
def test_uniform_eigen_curvature_bends_a_clamped_strip_as_k_x2_over_2(ny: int) -> None:
    """Isotropic curvature: within 2% for a strip 8+ times longer than wide.

    Not exact: the clamp forbids the cross curvature near it, so there the moment
    balance makes the curvature along the strip (1 + nu) k over a length ~ the
    width, which is why the error scales with width / length.
    """
    nx, nc, kap = 131, 3, 1e4
    t, inside, clamp = _strip(ny, nx, clamp_cols=nc)
    sol = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(eigen_curvature_per_m=kap), SI)
    x = _x_from_clamp(nx, nc)
    mid = ny // 2
    assert sol.w_m[mid, -1] == _rel(0.5 * kap * x[-1] ** 2, 0.02)
    assert sol.tilt_x_rad[mid, -1] == _rel(math.atan(kap * x[-1]), 0.02)
    # far from the clamp the free plate is a sphere: mean curvature k
    assert sol.mean_curvature[mid, nx - 3 * ny] == _rel(kap, 1e-3)


def test_an_eigen_twist_gives_a_saddle_on_a_free_plate() -> None:
    """A free plate realises any constant eigen-curvature exactly: w = kxy x y."""
    ny, nx, kxy = 20, 40, 1e4
    t = np.full((ny, nx), 100e-9)
    inside = np.ones_like(t, dtype=bool)
    sol = M.solve_plate(t, H, inside, None, M.LamellaLoads(eigen_curvature_per_m=(0, 0, kxy)), SI)
    yy, xx = np.mgrid[:ny, :nx] * H
    ref = kxy * (xx - xx.mean()) * (yy - yy.mean())
    np.testing.assert_allclose(sol.w_m, ref, rtol=0, atol=1e-4 * abs(ref).max())
    flip = M.solve_plate(t, H, inside, None, M.LamellaLoads(eigen_curvature_per_m=(0, 0, -kxy)), SI)
    np.testing.assert_allclose(flip.w_m, -sol.w_m, rtol=1e-9, atol=1e-25)


def test_symmetric_damage_layers_give_no_deflection() -> None:
    t, inside, clamp = _strip(32, 64)
    loads = M.LamellaLoads(
        front_stress_pa=-1e9, back_stress_pa=-1e9, front_layer_m=3e-9, back_layer_m=3e-9
    )
    sol = M.solve_plate(t, H, inside, clamp, loads, SI)
    assert np.all(sol.w_m == 0.0) and not sol.buckled
    assert np.all(sol.info["eigen_curvature_per_m"][0] == 0.0)
    # a window in a thick frame: the layers compress it, but below critical nothing bends
    t_map = np.full((40, 80), 1e-6)
    t_map[8:32, 16:64] = 100e-9
    inside = np.ones_like(t_map, dtype=bool)
    clamp = np.zeros_like(inside)
    clamp[:, :4] = True
    thin = dataclasses.replace(loads, front_layer_m=0.2e-9, back_layer_m=0.2e-9)
    sol = M.solve_plate(t_map, H, inside, clamp, thin, SI)
    assert 0.0 < sol.info["buckling_ratio"][0] < 1.0 and sol.info["membrane"] == "linear"
    assert np.all(sol.w_m == 0.0) and not sol.buckled


def test_a_thinner_strip_curves_more_by_the_square_of_the_thickness_ratio() -> None:
    ny, nx = 12, 320
    t = np.full((ny, nx), 200e-9)
    t[:, nx // 2 :] = 100e-9
    inside = np.ones((ny, nx), dtype=bool)
    loads = M.LamellaLoads(front_stress_pa=-1e9, front_layer_m=2e-9, layer_prestress=False)
    sol = M.solve_plate(t, H, inside, None, loads, SI)
    thick = sol.mean_curvature[:, nx // 4]
    thin = sol.mean_curvature[:, 3 * nx // 4]
    # (t_thick / t_thin)^2, times the layer's lever inside each thickness, (1 - h / t)
    np.testing.assert_allclose(thin / thick, 4.0 * (1 - 2 / 100) / (1 - 2 / 200), rtol=1e-3)
    k_thin = M.stoney_curvature(-1e9, 2e-9, 100e-9, SI.youngs_pa, SI.poisson) * (1 - 2 / 100)
    np.testing.assert_allclose(thin, k_thin, rtol=1e-3)
    assert k_thin < 0.0  # a compressive layer on the front turns the front convex
    # a piece that touches no clamp is pinned, then returned relative to its own plane
    assert sol.info["free_components"] == 1 and sol.info["components"] == 1
    np.testing.assert_allclose(_plane_residual(sol.w_m, inside), 0.0, atol=1e-12 * H)


def test_cg_energy_falls_monotonically_and_both_preconditioners_agree() -> None:
    ny, nx = 14, 30
    t = np.full((ny, nx), 120e-9)
    t[4:10, 10:24] = 40e-9  # a window 3x thinner
    inside = np.ones((ny, nx), dtype=bool)
    inside[6:9, 26:29] = False  # a hole
    clamp = np.zeros((ny, nx), dtype=bool)
    clamp[3:11, :3] = True  # a weld patch
    cap = np.zeros((ny, nx), dtype=bool)
    cap[-3:, :] = True
    loads = M.LamellaLoads(
        front_stress_pa=-0.8e9,
        front_layer_m=3e-9,
        back_stress_pa=-0.8e9,
        back_layer_m=1e-9,
        deposits=(M.Deposit(cap, 0.4e9, 200e-9, "front", name="cap"),),
        random_mismatch_rms_n_per_m=0.1,
        random_length_m=0.3e-6,
        random_seed=2,
        buckling_modes=0,
    )
    fast = M.solve_plate(t, H, inside, clamp, loads, SI)
    slow = M.solve_plate(
        t, H, inside, clamp, loads, SI, preconditioner="jacobi", tol=1e-11, max_iter=50000
    )
    e = np.asarray(slow.info["energy_history_j"])
    assert e[0] == 0.0 and e[-1] < 0.0
    assert np.all(np.diff(e) <= 1e-12 * abs(e[-1]))
    assert slow.info["residual"] <= 1e-11 and slow.info["iterations"] > 100
    assert fast.info["iterations"] <= 2 and fast.info["residual"] <= 1e-8
    np.testing.assert_allclose(fast.w_m, slow.w_m, rtol=0, atol=1e-7 * float(abs(slow.w_m).max()))
    # energies here are ~5e-16 J: compared relatively
    assert fast.info["energy_history_j"][-1] == _rel(e[-1], 1e-9)
    bad: Any = "multigrid"
    with pytest.raises(ValueError):
        M.solve_plate(t, H, inside, clamp, loads, SI, preconditioner=bad)


def test_block_factorization_matches_a_dense_solve() -> None:
    rng = np.random.default_rng(0)
    for n0, n1 in [(1, 5), (2, 5), (3, 4), (4, 1), (5, 7), (9, 6), (17, 4)]:
        plate = rng.random((n0, n1)) > 0.15
        clamped = plate & (rng.random((n0, n1)) > 0.85)
        dof = plate & ~clamped
        d = rng.uniform(1e-3, 3.0, (n0, n1))  # rigidity contrast of 3000
        e = rng.standard_normal((3, n0, n1))
        c, _rhs = M._assemble_bending(plate, clamped, d, e[0], e[1], e[2], 0.3)
        c[(0, 0)] += np.where(dof, 0.05, 0.0)
        sd = np.where(dof, 1.0 / np.sqrt(np.where(dof, c[(0, 0)], 1.0)), 0.0)
        ck = M._mask_and_scale(c, dof, sd)
        ck[(0, 0)] = np.where(dof, ck[(0, 0)], 1.0)
        n = n0 * n1
        dense = np.stack([M._apply(ck, np.eye(n)[p].reshape(n0, n1)).ravel() for p in range(n)], 1)
        np.testing.assert_allclose(dense, dense.T, atol=1e-12)
        b = rng.standard_normal((n0, n1, 3)) * dof[..., None]
        x = M._BlockLDL(ck).solve(b)
        for i in range(3):
            ref = np.linalg.solve(dense, b[..., i].ravel()).reshape(n0, n1)
            np.testing.assert_allclose(x[..., i], ref, rtol=0, atol=1e-10 * max(1, abs(ref).max()))
        np.testing.assert_allclose(M._BlockLDL(ck).solve(b[..., 0]), x[..., 0], atol=1e-14)


def test_the_solution_does_not_depend_on_which_axis_is_long() -> None:
    ny, nx = 20, 36
    t = np.full((ny, nx), 100e-9)
    t[5:15, 10:30] = np.linspace(40e-9, 80e-9, 20)
    inside = np.ones((ny, nx), dtype=bool)
    inside[0:3, 30:] = False
    clamp = np.zeros((ny, nx), dtype=bool)
    clamp[4:16, :3] = True
    kxx, kyy, kxy = 1e4, -3e3, 2e3
    a = M.solve_plate(
        t, H, inside, clamp, M.LamellaLoads(eigen_curvature_per_m=(kxx, kyy, kxy)), SI
    )
    b = M.solve_plate(
        t.T, H, inside.T, clamp.T, M.LamellaLoads(eigen_curvature_per_m=(kyy, kxx, kxy)), SI
    )
    scale = float(abs(a.w_m).max())
    assert scale > 0.0
    np.testing.assert_allclose(b.w_m.T, a.w_m, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(b.tilt_y_rad.T, a.tilt_x_rad, rtol=0, atol=1e-9)
    np.testing.assert_allclose(b.tilt_x_rad.T, a.tilt_y_rad, rtol=0, atol=1e-9)
    np.testing.assert_allclose(b.mean_curvature.T, a.mean_curvature, rtol=1e-7, atol=1e-6)
    # an anisotropic prestress swaps its components with the axes
    t2 = np.full((ny, nx), 50e-9)
    pre = M.LamellaLoads(prestress_pa=(-40e6, -10e6), eigen_curvature_per_m=(kxx, kyy, kxy))
    swapped = dataclasses.replace(
        pre, prestress_pa=(-10e6, -40e6), eigen_curvature_per_m=(kyy, kxx, kxy)
    )
    p = M.solve_plate(t2, H, inside, clamp, pre, SI)
    q = M.solve_plate(t2.T, H, inside.T, clamp.T, swapped, SI)
    assert q.info["buckling_ratio"][0] == _rel(p.info["buckling_ratio"][0], 1e-6)
    np.testing.assert_allclose(q.w_m.T, p.w_m, rtol=0, atol=1e-6 * float(abs(p.w_m).max()))
    np.testing.assert_allclose(q.info["prestress_pa"][1].T, p.info["prestress_pa"][0])


# ---------------------------------------------------------------------------------------------
# masks: holes, deposits, welds, islands
# ---------------------------------------------------------------------------------------------


def test_a_hole_is_the_same_as_zero_thickness_and_returns_zeros() -> None:
    ny, nx = 24, 48
    t, inside, clamp = _strip(ny, nx)
    yy, xx = np.mgrid[:ny, :nx]
    hole = (yy - 12) ** 2 + (xx - 30) ** 2 < 25
    loads = M.LamellaLoads(
        front_stress_pa=-1e9, front_layer_m=2e-9, random_mismatch_rms_n_per_m=0.2
    )
    a = M.solve_plate(t, H, inside & ~hole, clamp, loads, SI)
    b = M.solve_plate(np.where(hole, 0.0, t), H, inside, clamp, loads, SI)
    for name in ("w_m", "tilt_x_rad", "tilt_y_rad", "mean_curvature"):
        arr = getattr(a, name)
        np.testing.assert_array_equal(arr, getattr(b, name))
        assert np.all(arr[hole] == 0.0) and np.all(np.isfinite(arr))
    assert abs(a.w_m).max() > 0.0


def test_a_stressed_face_deposit_bends_the_plate_and_its_face_sets_the_sign() -> None:
    ny, nx = 32, 64
    t, inside, clamp = _strip(ny, nx)
    band = np.zeros((ny, nx), dtype=bool)
    band[-4:, :] = True  # a band along the top edge

    def bend(stress: float, face: M.Face, lever: float | None = None) -> np.ndarray:
        dep = M.Deposit(band, stress, 300e-9, face, lever_m=lever, name="deposit")
        return M.solve_plate(t, H, inside, clamp, M.LamellaLoads(deposits=(dep,)), SI).w_m

    front, back = bend(1e9, "front"), bend(1e9, "back")
    assert abs(front).max() > 1e-9
    np.testing.assert_allclose(back, -front, rtol=1e-9, atol=1e-25)
    np.testing.assert_array_equal(bend(0.0, "front"), 0.0)
    # tensile on the front pulls the front face short: the plate turns concave toward +z
    assert front[-1, -1] > 0.0
    # a cap through the thickness, centred on the mid-plane, exerts no moment
    np.testing.assert_array_equal(bend(1e9, "front", lever=0.0), 0.0)
    # off-centre by e it bends by sigma h e: linear in the lever
    np.testing.assert_allclose(bend(1e9, "front", lever=40e-9), 2 * bend(1e9, "front", 20e-9))


def test_a_weld_patch_holds_zero_deflection_and_slope() -> None:
    ny, nx = 40, 80
    t = np.full((ny, nx), 100e-9)
    inside = np.ones((ny, nx), dtype=bool)
    weld = np.zeros((ny, nx), dtype=bool)
    weld[14:26, :4] = True  # only part of the left edge
    loads = M.LamellaLoads(eigen_curvature_per_m=2e4)
    sol = M.solve_plate(t, H, inside, weld, loads, SI)
    assert np.all(sol.w_m[weld] == 0.0) and np.all(sol.tilt_x_rad[weld] == 0.0)
    assert sol.info["free_components"] == 0
    # just outside the weld the plate leaves flat; far away it is tilted
    assert abs(sol.tilt_x_rad[20, 4]) < 0.05 * abs(sol.tilt_x_rad[20, -2])
    # above and below the weld the free left edge curls (no clamp holds it)
    assert abs(sol.w_m[2, 1]) > 10 * abs(sol.w_m[20, 4])


def test_an_island_off_the_clamp_is_pinned_and_returned_relative_to_its_plane() -> None:
    ny, nx = 24, 60
    t, inside, clamp = _strip(ny, nx)
    inside[:, 30:33] = False  # cut: the right part floats
    loads = M.LamellaLoads(front_stress_pa=1e9, front_layer_m=2e-9)
    sol = M.solve_plate(t, H, inside, clamp, loads, SI)
    assert sol.info["components"] == 2 and sol.info["free_components"] == 1
    island = inside.copy()
    island[:, :33] = False
    np.testing.assert_allclose(_plane_residual(sol.w_m, island), 0.0, atol=1e-12 * H)
    k = M.stoney_curvature(1e9, 2e-9, 100e-9, SI.youngs_pa, SI.poisson) * (1 - 2 / 100)
    np.testing.assert_allclose(sol.mean_curvature[6:18, 40:52], k, rtol=1e-6)


def test_a_free_piece_carries_no_net_prestress() -> None:
    """Nothing can push a free body: a uniform prestress on an unclamped plate is removed."""
    t, inside, _ = _strip(16, 32)
    sol = M.solve_plate(t, H, inside, None, M.LamellaLoads(prestress_pa=-1e9), SI)
    for s in sol.info["prestress_pa"]:
        assert abs(s).max() < 1e-6 * 1e9
    assert not sol.buckled and np.all(sol.w_m == 0.0)


# ---------------------------------------------------------------------------------------------
# membrane force: beam-columns, maps, eccentricity
# ---------------------------------------------------------------------------------------------


def _beam_column_midspan(q: float, p: float, length: float, ei: float) -> float:
    """Mid-span deflection of a clamped-clamped beam under load q (+z) and compression p.

    ``EI w'''' + P w'' = q``; tension is ``p < 0`` (``cos`` turns ``cosh``).
    """
    if p == 0.0:
        return q * length**4 / (384 * ei)
    k = np.sqrt(complex(p / ei))
    c = q * length / (2 * p * k * np.sin(k * length / 2))
    return float((-q * length**2 / (8 * p) + c * (1 - np.cos(k * length / 2))).real)


@pytest.mark.parametrize("frac", [0.5, -1.0])
def test_a_beam_column_below_critical_matches_the_closed_form(frac: float) -> None:
    """Self-weight on a clamped-clamped strip under axial compression (amplified) or tension
    (stiffened): the sub-critical solve ``(K - G) w = b`` against the beam-column."""
    t, inside, clamp, length, ei = _clamped_clamped_strip(128)
    p_cr = 4 * math.pi**2 * ei / length**2  # N/m: Euler, clamped-clamped
    loads = M.LamellaLoads(include_gravity=True, prestress_pa=(-frac * p_cr / 100e-9, 0.0))
    sol = M.solve_plate(t, H, inside, clamp, loads, SI0)
    q = -SI0.density_kg_m3 * M.STANDARD_GRAVITY_M_S2 * 100e-9
    assert sol.info["membrane"] == "linear"
    assert _midspan(sol.w_m) == _rel(_beam_column_midspan(q, frac * p_cr, length, ei), 2e-3)
    if frac > 0:
        assert sol.info["buckling_ratio"][0] == _rel(frac, 2e-3)
    bare = M.solve_plate(t, H, inside, clamp, dataclasses.replace(loads, buckling_modes=0), SI0)
    assert bare.info["membrane"] == "off"
    assert _midspan(bare.w_m) == _rel(_beam_column_midspan(q, 0.0, length, ei), 2e-3)


def _eccentric_step_midspan(p: float, ei: float, length: float, offset: float) -> float:
    """Clamped-clamped strip whose middle half sits ``offset`` below the ends (z0 = -offset).

    ``EI w'''' + P w'' = -P z0''``, integrated twice and solved piecewise (symmetric):
    inner ``w = offset + C0 + A cos(k xi)``, outer ``w = C0 + B cos(k xi) + D sin(k xi)``.
    """
    k = math.sqrt(p / ei)
    c4, s4 = math.cos(k * length / 4), math.sin(k * length / 4)
    c2, s2 = math.cos(k * length / 2), math.sin(k * length / 2)
    mat = np.array([[0, c4, -c4, -s4], [0, -s4, s4, -c4], [1, 0, c2, s2], [0, 0, -s2, c2]])
    c0, a, _b, _d = np.linalg.solve(mat, np.array([-offset, 0.0, 0.0, 0.0]))
    return offset + c0 + a


def test_an_offset_mid_plane_bows_a_compressed_strip_as_the_closed_form() -> None:
    """One-sided thinning: the membrane force acts eccentrically (the imperfection G z0)."""
    t, inside, clamp, length, ei = _clamped_clamped_strip(128)
    p_cr = 4 * math.pi**2 * ei / length**2
    offset = 2e-9  # small against the thickness: the linear regime
    z0 = np.zeros_like(t)
    z0[:, 3 + 32 : 3 + 96] = -offset
    for frac in (0.01, 0.3):
        loads = M.LamellaLoads(prestress_pa=(-frac * p_cr / 100e-9, 0.0), midplane_offset_m=z0)
        sol = M.solve_plate(t, H, inside, clamp, loads, SI0)
        ref = _eccentric_step_midspan(frac * p_cr, ei, length, offset)
        assert _midspan(sol.w_m) == _rel(ref, 2e-3)
        assert ref < 0.0  # it bows further the way it is offset
    # the small-force limit: the step's moments P offset bend the middle by -P e L^2 / (32 EI)
    small = _eccentric_step_midspan(1e-6 * p_cr, ei, length, offset)
    assert small == _rel(-1e-6 * p_cr * offset * length**2 / (32 * ei), 1e-4)
    # without a membrane force, or with the coupling off, an offset does nothing
    still = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(midplane_offset_m=z0), SI0)
    off = M.solve_plate(t, H, inside, clamp, dataclasses.replace(loads, buckling_modes=0), SI0)
    assert np.all(still.w_m == 0.0) and np.all(off.w_m == 0.0)


def test_a_framed_window_thinned_from_one_side_bows_toward_its_offset() -> None:
    t, inside, clamp = _framed()
    window = t < 1e-7
    out = []
    for sign in (-1.0, 1.0):
        z0 = np.where(window, sign * 0.47e-6, 0.0)
        loads = M.LamellaLoads(prestress_pa=-20e6, midplane_offset_m=z0)
        sol = M.solve_plate(t, 100e-9, inside, clamp, loads, SI)
        assert sol.info["buckling_ratio"][0] < 1.0
        bow = sol.w_m[20, 40] - sol.w_m[10, 40]  # window centre minus its rim
        assert math.copysign(1.0, bow) == sign
        out.append(sol.w_m)
    np.testing.assert_allclose(out[1], -out[0], rtol=1e-9, atol=1e-25)


def test_prestress_as_a_map_or_a_uniaxial_pair() -> None:
    t, inside, clamp = _window(16, ratio=8)
    ref = M.buckling_critical_stress(50e-9, 16 * H, SI.youngs_pa, SI.poisson, k=1.0)
    scalar = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-2 * ref), SI)
    field = np.full(t.shape, -2 * ref)
    mapped = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=field), SI)
    assert mapped.info["buckling_ratio"] == scalar.info["buckling_ratio"]
    # equibiaxial, a long clamped strip: k -> 3.76 (finite length and 16 px put it a bit above)
    assert 3.75 < 2 / scalar.info["buckling_ratio"][0] < 3.9
    # uniaxial along the strip: k -> 6.97 with 0.66 b half-waves (Timoshenko & Gere)
    uni = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=(-5 * ref, 0.0)), SI)
    assert 6.97 < 5 / uni.info["buckling_ratio"][0] < 7.3
    sxx, syy = uni.info["prestress_pa"]
    free = ~clamp
    assert np.all(sxx[free] == -5 * ref) and np.all(syy == 0.0)
    # a compressed band only (half the window): less compression, a lower ratio, and the
    # mode leans into the band
    band = np.zeros(t.shape)
    band[: t.shape[0] // 2] = -2 * ref
    half = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=band), SI)
    assert 0.0 < half.info["buckling_ratio"][0] < scalar.info["buckling_ratio"][0]
    shape = np.abs(half.info["mode_shapes"][0])
    assert shape[: t.shape[0] // 2].sum() > 1.2 * shape[t.shape[0] // 2 :].sum()


def test_per_pixel_damage_layers() -> None:
    """A 30 kV frame and a low-kV polished window: layer maps, local Stoney, common strain."""
    t, inside, clamp = _framed()
    window = t < 1e-7
    layer = np.where(window, 2e-9, 20e-9)
    k, _, _ = M.eigen_curvature_field(
        t, H, M.LamellaLoads(front_stress_pa=-1e9, front_layer_m=layer), SI
    )
    stoney = M.stoney_curvature(-1e9, layer, t, SI.youngs_pa, SI.poisson) * (1 - layer / t)
    np.testing.assert_allclose(k, stoney, rtol=1e-12)
    loads = M.LamellaLoads(
        front_stress_pa=-1e9, front_layer_m=layer, back_stress_pa=-1e9, back_layer_m=layer
    )
    sol = M.solve_plate(t, H, inside, clamp, loads, SI)
    free = inside & ~clamp
    sh = -1e9 * 2 * layer
    expect = sh / t - sh[free].sum() / t[free].sum()  # one common strain over the piece
    sxx, syy = sol.info["prestress_pa"]
    np.testing.assert_allclose(sxx[free], expect[free], rtol=1e-9)
    np.testing.assert_array_equal(sxx, syy)
    assert sxx[20, 40] < 0.0 < sxx[2, 40]
    assert np.all(sol.info["eigen_curvature_per_m"][0] == 0.0)  # symmetric: no bending load


# ---------------------------------------------------------------------------------------------
# buckling
# ---------------------------------------------------------------------------------------------


def test_a_clamped_square_window_buckles_at_its_known_load() -> None:
    """Equibiaxial compression of a clamped square: k = 16/3 by one-term Galerkin (a bound)."""
    t, inside, clamp = _window(32)
    ref = M.buckling_critical_stress(50e-9, 32 * H, SI.youngs_pa, SI.poisson, k=1.0)
    sol = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-2.0 * ref), SI)
    k = 2.0 / sol.info["buckling_ratio"][0]
    assert 5.1 < k < 16 / 3 * 1.005
    assert not sol.buckled  # 2 / 5.3 of critical: no imperfection, nothing to amplify
    assert np.all(sol.w_m == 0.0)
    over = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-1.5 * k * ref), SI)
    assert over.buckled and over.info["buckling_ratio"][0] == _rel(1.5, 1e-3)
    assert over.info["membrane"] == "post-buckled"


def test_post_buckling_amplitude_follows_the_von_karman_estimate() -> None:
    t, inside, clamp = _window(24)
    ref = M.buckling_critical_stress(50e-9, 24 * H, SI.youngs_pa, SI.poisson, k=1.0)
    below = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-2.0 * ref), SI)
    mu1 = below.info["buckling_ratio"][0]  # sigma / sigma_cr at this load
    sigma_cr = 2.0 * ref / mu1
    sub = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-0.5 * sigma_cr), SI)
    assert sub.info["buckling_ratio"][0] == _rel(0.5, 1e-3)
    assert not sub.buckled and np.all(sub.w_m == 0.0)

    signs = set()
    for seed in range(6):
        loads = M.LamellaLoads(prestress_pa=-2.0 * sigma_cr, buckling_seed=seed)
        sol = M.solve_plate(t, H, inside, clamp, loads, SI)
        mu = sol.info["buckling_ratio"][0]
        assert mu == _rel(2.0, 1e-3)
        a = sol.info["mode_amplitude_m"][0]
        assert abs(a) == _rel(2 / math.sqrt(3) * 50e-9 * math.sqrt(mu - 1), 1e-9)
        assert abs(sol.w_m).max() == _rel(abs(a), 1e-9)
        assert sol.buckled and sol.info["bending_projection_m"][0] == 0.0
        # the geometric bound, 2 pi sqrt(eps) / k, lies ~2.85x above the accommodation
        # amplitude for a clamped square at mu = 2: it never binds an elastic mode
        assert 2.5 < sol.info["mode_amplitude_cap_m"][0] / abs(a) < 3.2
        signs.add(math.copysign(1.0, a))
        again = M.solve_plate(t, H, inside, clamp, loads, SI)
        np.testing.assert_array_equal(again.w_m, sol.w_m)
    assert signs == {-1.0, 1.0}  # the seed picks the direction when nothing else does

    # an asymmetric layer is an imperfection: it picks the direction for every seed
    for seed in range(4):
        loads = M.LamellaLoads(
            prestress_pa=-2.0 * sigma_cr,
            front_stress_pa=1e9,
            front_layer_m=1e-9,
            layer_prestress=False,
            buckling_seed=seed,
        )
        sol = M.solve_plate(t, H, inside, clamp, loads, SI)
        a_b = sol.info["bending_projection_m"][0]
        assert a_b != 0.0
        assert math.copysign(1.0, sol.info["mode_amplitude_m"][0]) == math.copysign(1.0, a_b)


def test_a_post_buckled_solution_is_the_bending_solution_plus_the_mode() -> None:
    t, inside, clamp = _window(24)
    ref = M.buckling_critical_stress(50e-9, 24 * H, SI.youngs_pa, SI.poisson, k=1.0)
    loads = M.LamellaLoads(
        prestress_pa=-12.0 * ref, front_stress_pa=1e9, front_layer_m=1e-9, layer_prestress=False
    )
    sol = M.solve_plate(t, H, inside, clamp, loads, SI)
    bend = M.solve_plate(t, H, inside, clamp, dataclasses.replace(loads, buckling_modes=0), SI)
    info = sol.info
    assert sol.buckled and info["membrane"] == "post-buckled"
    a, a_b = info["mode_amplitude_m"][0], info["bending_projection_m"][0]
    assert info["linear_projection_m"][0] == a_b and abs(a) > 3 * abs(a_b) > 0.0
    phi = info["mode_shapes"][0]
    assert abs(phi).max() == 1.0
    np.testing.assert_allclose(sol.w_m, bend.w_m + (a - a_b) * phi, rtol=0, atol=1e-6 * abs(a))


def test_below_critical_compression_amplifies_the_bending() -> None:
    t, inside, clamp = _window(24)
    ref = M.buckling_critical_stress(50e-9, 24 * H, SI.youngs_pa, SI.poisson, k=1.0)
    imperfect = M.LamellaLoads(
        random_mismatch_rms_n_per_m=0.2, random_seed=5, layer_prestress=False
    )
    flat = M.solve_plate(t, H, inside, clamp, dataclasses.replace(imperfect, buckling_modes=0), SI)
    sol = M.solve_plate(
        t, H, inside, clamp, dataclasses.replace(imperfect, prestress_pa=-2.0 * ref), SI
    )
    mu = sol.info["buckling_ratio"][0]
    a_b = sol.info["bending_projection_m"][0]
    a = sol.info["mode_amplitude_m"][0]
    assert mu < 1.0 and sol.info["membrane"] == "linear" and not sol.buckled
    assert sol.info["membrane_residual"] <= 1e-8
    # the single-mode equation's cubic term is (a / (c t))^2 ~ 1e-4 here: nearly linear,
    # and the linear solve's own projection on the mode says the same to the mode's accuracy
    assert a == _rel(a_b / (1.0 - mu), 1e-3)
    assert sol.info["linear_projection_m"][0] == _rel(a, 1e-2)
    assert abs(sol.w_m).max() > abs(flat.w_m).max()


def test_a_block_hinged_on_a_one_pixel_ligament_stays_bounded() -> None:
    """A one-pixel neck has no twist stiffness: only the weak springs hold the block.

    Its linearised ratio is meaningless (huge); the geometric cap keeps the wave
    to what the misfit can feed, and every elastic case above stays below it.
    """
    t = np.full((30, 60), 100e-9)
    inside = np.zeros((30, 60), dtype=bool)
    inside[:, :25] = True
    inside[14, 25:35] = True
    inside[:, 35:] = True
    clamp = np.zeros_like(inside)
    clamp[:, :3] = True
    sol = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(prestress_pa=-50e6), SI)
    assert sol.info["buckling_ratio"][0] > 1e3
    cap = sol.info["mode_amplitude_cap_m"][0]
    assert abs(sol.info["mode_amplitude_m"][0]) == _rel(cap)
    assert 0.0 < cap < 0.2e-6 and np.all(np.isfinite(sol.w_m))
    assert abs(sol.w_m).max() == _rel(cap, 1e-9)


def test_damage_layers_compress_a_thin_window_in_a_frame_until_it_buckles() -> None:
    pixel = 200e-9  # a 4.8 x 9.6 um window
    t_map = np.full((48, 96), 1e-6)
    t_map[12:36, 24:72] = 50e-9
    inside = np.ones_like(t_map, dtype=bool)
    clamp = np.zeros_like(inside)
    clamp[:, :4] = True
    sh = -2 * 1e9 * 3e-9  # both faces, compressive
    loads = M.LamellaLoads(
        front_stress_pa=-1e9, front_layer_m=3e-9, back_stress_pa=-1e9, back_layer_m=3e-9
    )
    sol = M.solve_plate(t_map, pixel, inside, clamp, loads, SI)
    sigma, syy = sol.info["prestress_pa"]
    np.testing.assert_array_equal(sigma, syy)  # the layers' compression is equibiaxial
    expect = sh * (1 / 50e-9 - 1 / 1e-6)  # the frame holds the window at its own strain
    assert sigma[24, 48] == _rel(expect, 0.05)
    assert sigma[24, 48] < 0.0 < sigma[2, 48]  # the frame takes the balancing tension
    free = inside & ~clamp
    assert abs((sigma * t_map)[free].sum()) < 1e-9 * abs(sh) * free.sum()  # self-equilibrated
    assert sol.buckled and sol.info["buckling_ratio"][0] > 1.0
    window = t_map < 1e-7
    assert abs(sol.w_m[window]).max() > 20 * abs(sol.w_m[~window]).max()
    # symmetric layers: no imperfection, so the wave is c t sqrt(mu - 1) with t the WINDOW's
    mu, t_mode = sol.info["buckling_ratio"][0], sol.info["mode_thickness_m"][0]
    assert sol.info["bending_projection_m"][0] == 0.0
    assert t_mode == _rel(50e-9, 0.02)
    c = 2 / math.sqrt(3)
    assert abs(sol.info["mode_amplitude_m"][0]) == _rel(c * t_mode * math.sqrt(mu - 1), 1e-9)


# ---------------------------------------------------------------------------------------------
# load fields, determinism, validation, regime flags
# ---------------------------------------------------------------------------------------------


def test_eigen_curvature_sources_add_with_their_signs_and_levers() -> None:
    ny, nx = 6, 10
    t = np.tile(np.linspace(50e-9, 150e-9, nx), (ny, 1))
    e, nu = SI.youngs_pa, SI.poisson
    stoney = M.stoney_curvature(-1e9, 2e-9, t, e, nu)
    kxx, kyy, kxy = M.eigen_curvature_field(
        t, H, M.LamellaLoads(front_stress_pa=-1e9, front_layer_m=2e-9), SI
    )
    np.testing.assert_allclose(kxx, stoney * (1 - 2e-9 / t), rtol=1e-12)  # lever (t - h) / 2
    np.testing.assert_array_equal(kxx, kyy)
    np.testing.assert_array_equal(kxy, 0.0)
    back, _, _ = M.eigen_curvature_field(
        t, H, M.LamellaLoads(back_stress_pa=-1e9, back_layer_m=2e-9), SI
    )
    np.testing.assert_allclose(back, -stoney * (1 - 2e-9 / t), rtol=1e-12)
    # a plate thinned to its own damage layer has no lever left: bounded, then zero
    rim = np.array([[1e-6, 10e-9, 4e-9, 2e-9, 1e-9]])
    k_rim, _, _ = M.eigen_curvature_field(
        rim, H, M.LamellaLoads(front_stress_pa=-1e9, front_layer_m=2e-9), SI
    )
    assert np.all(np.isfinite(k_rim)) and k_rim[0, 3] == 0.0 and k_rim[0, 4] == 0.0
    assert abs(k_rim[0, 2]) < abs(M.stoney_curvature(-1e9, 2e-9, 4e-9, e, nu))
    mask = np.zeros((ny, nx), dtype=bool)
    mask[:, 4:] = True
    on_face = M.Deposit(mask, -1e9, 2e-9, "front")
    k_dep, _, _ = M.eigen_curvature_field(t, H, M.LamellaLoads(deposits=(on_face,)), SI)
    np.testing.assert_allclose(k_dep, np.where(mask, stoney * (1 + 2e-9 / t), 0.0), rtol=1e-12)
    k_half, _, _ = M.eigen_curvature_field(
        np.full((ny, nx), 100e-9),
        H,
        M.LamellaLoads(deposits=(dataclasses.replace(on_face, lever_m=50e-9),)),
        SI,
    )
    k_ref = M.stoney_curvature(-1e9, 2e-9, 100e-9, e, nu)
    np.testing.assert_allclose(k_half, np.where(mask, k_ref, 0.0), rtol=1e-12)
    aniso = M.eigen_curvature_field(
        t, H, M.LamellaLoads(eigen_curvature_per_m=(1.0, 2.0, np.full((ny, nx), 3.0))), SI
    )
    for arr, v in zip(aniso, (1.0, 2.0, 3.0), strict=True):
        np.testing.assert_array_equal(arr, v)
    plate = np.ones((ny, nx), dtype=bool)
    plate[0] = False
    out = M.eigen_curvature_field(t, H, M.LamellaLoads(eigen_curvature_per_m=7.0), SI, plate)
    assert np.all(out[0][0] == 0.0) and np.all(out[0][1:] == 7.0)


def test_the_random_mismatch_bends_each_pixel_by_its_local_thickness() -> None:
    """A force mismatch (N/m), not a curvature: a 60 nm window bends ~280x its 1 um frame."""
    t, _, _ = _framed()
    loads = M.LamellaLoads(
        random_mismatch_rms_n_per_m=0.3,
        random_length_m=0.5e-6,
        random_seed=3,
        front_layer_m=2e-9,
        back_layer_m=4e-9,
    )
    k, k_yy, _ = M.eigen_curvature_field(t, H, loads, SI)
    m = M.smooth_random_field(t.shape, H, 0.3, 0.5e-6, 3)
    lever = 0.5 * (t - 3e-9)  # the mean of the two layers' centroids
    np.testing.assert_allclose(k, 12 * m * lever * (1 - SI.poisson) / (SI.youngs_pa * t**3))
    np.testing.assert_array_equal(k, k_yy)
    window = t < 1e-7
    assert np.abs(k[window]).mean() > 100 * np.abs(k[~window]).mean()


def test_smooth_random_field_has_its_ensemble_rms_correlation_and_seed() -> None:
    shape, pixel, ell = (256, 256), 10e-9, 40e-9  # ~650 independent correlation areas
    f = M.smooth_random_field(shape, pixel, 0.3, ell, seed=4)
    assert f.shape == shape and abs(float(f.mean())) < 1e-12
    np.testing.assert_array_equal(f, M.smooth_random_field(shape, pixel, 0.3, ell, seed=4))
    # each realisation scatters by ~3%; eight of them average to the ensemble rms
    rms = [float(M.smooth_random_field(shape, pixel, 0.3, ell, s).std()) for s in range(8)]
    assert np.mean(rms) == _rel(0.3, 0.03) and all(0.25 < r < 0.35 for r in rms)
    g = M.smooth_random_field(shape, pixel, 0.3, ell, seed=5)
    assert abs(np.corrcoef(f.ravel(), g.ravel())[0, 1]) < 0.1
    lag = round(ell / pixel)
    c1 = np.corrcoef(f[:, :-lag].ravel(), f[:, lag:].ravel())[0, 1]
    c3 = np.corrcoef(f[:, : -3 * lag].ravel(), f[:, 3 * lag :].ravel())[0, 1]
    assert c1 == pytest.approx(math.exp(-0.5), abs=0.1)  # Gaussian covariance at one length
    assert abs(c3) < 0.15
    # a correlation length far beyond the grid is a near-uniform offset, which belongs to
    # the mean loads: what is left is weak, not a full-rms gradient
    long = M.smooth_random_field((64, 64), pixel, 0.3, 50 * 64 * pixel, seed=1)
    assert float(long.std()) < 0.05 * 0.3
    np.testing.assert_array_equal(M.smooth_random_field(shape, pixel, 0.0, ell, 1), 0.0)


def test_smooth_random_field_is_the_same_field_at_any_pixel() -> None:
    """The noise lives on a lattice fixed in physical units: the same seed on a grid twice
    as fine samples the same field (its 2 x 2 cell means agree with the coarse cells to
    the field's own variation within a cell), so the solver's pixel is a resolution, not
    another specimen."""
    ell, rms = 1.5e-6, 5.0
    coarse = M.smooth_random_field((48, 80), 100e-9, rms, ell, 7)
    fine = M.smooth_random_field((96, 160), 50e-9, rms, ell, 7)
    pooled = fine.reshape(48, 2, 80, 2).mean(axis=(1, 3))
    assert np.linalg.norm(coarse - pooled) / np.linalg.norm(coarse) < 0.01
    other = M.smooth_random_field((96, 160), 50e-9, rms, ell, 8)
    assert abs(np.corrcoef(fine.ravel(), other.ravel())[0, 1]) < 0.3
    # a grid that ends earlier holds the same values where the two overlap, up to its mean
    # and the kernel's cut at 3.5 lengths (exp(-3.5^2) ~ 5e-6)
    part = M.smooth_random_field((96, 120), 50e-9, rms, ell, 7)
    d = part - fine[:, :120]
    assert float(np.ptp(d)) < 1e-5 * rms


def test_solutions_are_deterministic() -> None:
    t_map = np.full((40, 80), 1e-6)
    t_map[10:30, 20:60] = 50e-9
    inside = np.ones_like(t_map, dtype=bool)
    clamp = np.zeros_like(inside)
    clamp[:, :4] = True
    loads = M.LamellaLoads(
        front_stress_pa=-1e9,
        front_layer_m=3e-9,
        back_stress_pa=-1e9,
        back_layer_m=2e-9,
        random_mismatch_rms_n_per_m=0.2,
        random_seed=9,
        buckling_modes=2,
    )
    a = M.solve_plate(t_map, H, inside, clamp, loads, SI)
    b = M.solve_plate(t_map, H, inside, clamp, loads, SI)
    for name in ("w_m", "tilt_x_rad", "tilt_y_rad", "mean_curvature"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.info["buckling_ratio"] == b.info["buckling_ratio"]
    c = M.solve_plate(t_map, H, inside, clamp, dataclasses.replace(loads, random_seed=10), SI)
    assert not np.array_equal(a.w_m, c.w_m)


def test_inputs_are_validated() -> None:
    t, inside, clamp = _strip(8, 16)
    bad_face: Any = "side"
    loads = M.LamellaLoads()
    with pytest.raises(ValueError):
        M.solve_plate(t[0], H, inside, clamp, loads, SI)
    with pytest.raises(ValueError):
        M.solve_plate(t, 0.0, inside, clamp, loads, SI)
    with pytest.raises(ValueError):
        M.solve_plate(t, H, inside[:, :-1], clamp, loads, SI)
    bad_loads: list[dict[str, Any]] = [
        {"front_layer_m": -1e-9},
        {"buckling_modes": -1},
        {"front_stress_pa": math.nan},
        {"back_layer_m": np.array([[1e-9, math.inf]])},
        {"prestress_pa": math.nan},
        {"prestress_pa": (-1e6, math.nan)},
        {"prestress_pa": (-1e6, 0.0, 0.0)},
        {"eigen_curvature_per_m": np.array([[0.0, math.nan]])},
        {"eigen_curvature_per_m": (1.0, 2.0)},
        {"midplane_offset_m": math.nan},
        {"random_mismatch_rms_n_per_m": -0.1},
        {"random_length_m": 0.0},
    ]
    for bad in bad_loads:
        with pytest.raises(ValueError):
            M.LamellaLoads(**bad)
    with pytest.raises(ValueError):
        M.Deposit(np.zeros((8, 16), dtype=bool), 1e9, 1e-7, bad_face)
    with pytest.raises(ValueError):
        M.Deposit(np.zeros((8, 16), dtype=bool), math.nan, 1e-7)
    wrong = M.Deposit(np.zeros((4, 4), dtype=bool), 1e9, 1e-7)
    with pytest.raises(ValueError, match="mask shape"):
        M.solve_plate(t, H, inside, clamp, M.LamellaLoads(deposits=(wrong,)), SI)
    for field in ("prestress_pa", "front_layer_m", "midplane_offset_m"):
        wrong_shape: dict[str, Any] = {field: np.zeros((3, 3))}
        with pytest.raises(ValueError, match=field):
            M.solve_plate(t, H, inside, clamp, M.LamellaLoads(**wrong_shape), SI)
    # a grid too large to factor is refused before any work
    with pytest.raises(ValueError, match="GiB"):
        M.solve_plate(np.zeros((1024, 1024)), H, np.ones((1024, 1024), bool), None, loads, SI)
    with pytest.raises(ValueError, match="coarser"):
        M.solve_plate(t, H, inside, clamp, loads, SI, max_factor_bytes=1e3)
    # an empty plate returns zeros and the same info keys as a solved one
    empty = M.solve_plate(t, H, np.zeros_like(inside), None, loads, SI)
    solved = M.solve_plate(t, H, inside, clamp, M.LamellaLoads(eigen_curvature_per_m=1e3), SI)
    assert np.all(empty.w_m == 0.0) and not empty.buckled
    assert set(empty.info) == set(solved.info)
    clamp_only = M.solve_plate(t, H, inside, np.ones_like(inside), loads, SI)
    assert np.all(clamp_only.w_m == 0.0) and clamp_only.info["n_dof"] == 0


def test_the_small_deflection_flag() -> None:
    """Ordinary 100 nm cases are linear; a 30 nm lamella under 5 nm at 2 GPa is not."""
    t, inside, clamp = _strip(32, 64, t=100e-9)
    ok = M.LamellaLoads(front_stress_pa=-1e9, front_layer_m=2e-9, layer_prestress=False)
    sol = M.solve_plate(t, 80e-9, inside, clamp, ok, SI)
    assert sol.info["small_deflection"] and sol.info["gaussian_sagitta_over_thickness"] < 0.5
    thin = M.LamellaLoads(front_stress_pa=-2e9, front_layer_m=5e-9, layer_prestress=False)
    sol = M.solve_plate(np.full_like(t, 30e-9), 80e-9, inside, clamp, thin, SI)
    assert not sol.info["small_deflection"] and sol.info["gaussian_sagitta_over_thickness"] > 3


# ---------------------------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------------------------


def _lamella_128x256() -> tuple[np.ndarray, np.ndarray, np.ndarray, M.LamellaLoads]:
    """A 20 x 10 um lamella at 80 nm: 1 um frame, two windows (one wedged), cap, weld."""
    ny, nx = 128, 256
    t = np.full((ny, nx), 1e-6)
    t[20:100, 40:120] = 60e-9
    t[20:100, 140:230] = np.linspace(40e-9, 90e-9, 90)
    cap = np.zeros((ny, nx), dtype=bool)
    cap[110:, :] = True
    t[cap] = 1.5e-6
    inside = np.ones((ny, nx), dtype=bool)
    inside[:8, 200:] = False
    weld = np.zeros((ny, nx), dtype=bool)
    weld[30:100, :6] = True
    loads = M.LamellaLoads(
        front_stress_pa=-1e9,
        front_layer_m=3e-9,
        back_stress_pa=-1e9,
        back_layer_m=2e-9,
        # a cap through the thickness, 30 nm off the window mid-plane
        deposits=(M.Deposit(cap, 0.5e9, 1.5e-6, lever_m=30e-9, name="cap"),),
        random_mismatch_rms_n_per_m=0.25,
        random_length_m=2e-6,
        random_seed=3,
    )
    return t, inside, weld, loads


@pytest.mark.slow
def test_speed_of_a_128_by_256_lamella() -> None:
    """Target <= 100 ms on one core at 128 x 256; reported, and bounded at about twice the
    cost at rest, scaled by the machine's load (``_timing``)."""
    t, inside, weld, loads = _lamella_128x256()
    times = {}
    clock = Clock()
    for name, ld in (
        ("bending", dataclasses.replace(loads, buckling_modes=0)),
        ("bending + 1 buckling mode", loads),
    ):
        sol = M.solve_plate(t, 80e-9, inside, weld, ld, SI)
        ts = []
        for _ in range(5):
            sol, dt = clock.run(M.solve_plate, t, 80e-9, inside, weld, ld, SI)
            ts.append(dt)
        times[name] = 1e3 * float(np.median(ts))
        print(
            name,
            round(times[name], 1),
            "ms",
            {k: round(v, 1) for k, v in sol.info["timing_ms"].items()},
        )
    assert sol.buckled  # the thin windows do buckle under these layers
    clock.check(times["bending"], 110.0, "plate solve, bending")
    clock.check(times["bending + 1 buckling mode"], 150.0, "plate solve, buckling")
