"""Computed bend contours of the half grid's lamellae: plate mechanics -> lattice tilt ->
two-beam diffraction contrast (``worlds.lamella_bending``, ``contours``, ``imaging``).

What is held: determinism and the cache (one solve per lamella, whatever the views);
views of one lamella agree (aligned sub-views exactly, rotated and mirrored views at
shared points); an amorphous lamella and a stress-free one show no contours of their own;
the tilt sign between mechanics and diffraction; the acceptance dependence (a small
aperture darkens contours more than none, and none still shows them); the double-count
normalisation keeps a lamella's mean near its mass-thickness value; STEM deltas where the
geometry lets Bragg beams cross a ring; the spec's new fields; and the cost (slow)."""

from __future__ import annotations

import math
import pickle
import threading

import numpy as np
import pytest

from _timing import Clock
from autoacem_scene import contours, diffraction, imaging, phasetable
from autoacem_scene.crystals import CRYSTALS, reflections_for
from autoacem_scene.types import Grid, StemDetector, StemOptics, TemOptics
from autoacem_scene.worlds import lamella_bending as LB
from autoacem_scene.worlds.fib_half_grid import FibHalfGrid, FibHalfGridSpec

#: One SrTiO3 lamella with one window milled out to the lamella's edge, strongly and
#: asymmetrically damaged (a bend with contours), nothing else on it; a coarse mechanics
#: grid keeps the tests fast.
BENT = {
    "lamella_count": [1, 1],
    "window_count": [1, 1],
    "lamella_phase": "SrTiO3",
    "window_nm": [120.0, 120.0],
    "window_width_um": [4.0, 4.0],
    "window_length_um": [5.0, 5.0],
    "window_wedge_nm_per_um": [0.0, 0.0],
    "window_steps": [0, 0],
    "curtain_fraction": 0.0,
    "lamella_contamination_mean": 0.0,
    "lamella_missing_fraction": 0.0,
    "window_broken_fraction": 0.0,
    "needle_stub_fraction": 0.0,
    "redeposition_fraction": 0.0,
    "window_open_fraction": 1.0,
    "damage_nm": [15.0, 15.0],
    "damage_stress_mpa": [-2000.0, -2000.0],
    "damage_asymmetry": [0.7, 0.7],
    "crystal_misorientation_deg": [3.0, 3.0],
    "bend_grid_px": 128,
}
#: A 20 um aperture at an objective focal length of 1.7 mm.
APERTURE_20UM = 20e-6 / (2.0 * 1.7e-3)
NO_APERTURE = 30e-3


def _window_centre(lam, k: int = 0) -> tuple[float, float]:
    """World (x, y) of a window's centre."""
    win = lam.windows[k]
    s, q = 0.5 * (win["s0"] + win["s1"]), lam.cap_band + 0.5 * win["length"]
    if lam.cap_edge == "far":
        uu, vv = lam.reach - q, s
    elif lam.cap_edge == "top":
        uu, vv = s, lam.extent / 2 - q
    else:
        uu, vv = s, q - lam.extent / 2
    return (lam.anchor[0] + uu * lam.u[0] + vv * lam.v[0],
            lam.anchor[1] + uu * lam.u[1] + vv * lam.v[1])  # fmt: skip


def _tem(w: FibHalfGrid, g: Grid, acc: float) -> tuple[np.ndarray, object]:
    """The TEM image as a transmitted fraction (a flat beam), and the map."""
    mm = w.render(g)
    o = TemOptics(300e3, acc, 1e-9, 1.0, 1.0)
    img = imaging.tem_expected(mm, o, phases=w.phases())
    return img / imaging.tem_electrons_per_pixel(o, g), mm


def _erode(m: np.ndarray, n: int) -> np.ndarray:
    """``m`` less ``n`` pixels at its edges (the array's border counts as outside)."""
    for _ in range(n):
        p = np.pad(m, 1, constant_values=False)
        m = m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def _window_mask(mm, g: Grid, erode: int = 2) -> np.ndarray:
    """The window's own pixels (weight ~1), eroded."""
    win = next(i for i in mm.instances if i.cls == "thin_window")
    m = np.zeros(g.nx * g.ny, bool)
    m[win.pixels[win.weights > 0.999]] = True
    return _erode(m.reshape(g.shape), erode)


def _factors(mm, optics) -> np.ndarray:
    """The view's TEM contour factor per pixel (1 where no crystal), from its patches."""
    out = np.ones(mm.grid.nx * mm.grid.ny, np.float32)
    fps = [f for f in mm.footprints if f.crystal is not None]
    for f, r in zip(fps, contours.tem_factors([f.crystal for f in fps], optics), strict=True):
        out[f.pixels] = r
    return out.reshape(mm.grid.shape)


# ---------------------------------------------------------------------------------------------
# solving once, determinism
# ---------------------------------------------------------------------------------------------


def test_bending_is_deterministic_and_solved_once_per_lamella() -> None:
    LB.clear_cache()
    w = FibHalfGrid(5, BENT)
    lam = w.lamellae[0]
    cx, cy = _window_centre(lam)
    g = Grid(64, 64, 50e-9, cx, cy)
    # rendering and a STEM image (its deltas off by default) ask for no tilt: no solve
    mm = w.render(g)
    imaging.stem_expected(mm, StemOptics(300e3, 30e-3, (StemDetector("HAADF", 0.06, 0.2),)),
                          phases=w.phases())  # fmt: skip
    assert LB.cache_info()["solves"] == 0
    _tem(w, g, APERTURE_20UM)
    assert LB.cache_info()["solves"] == 1
    # other views, rotated and mirrored, and a new world object of the same seed and spec
    _tem(w, Grid(80, 48, 30e-9, cx + 1e-6, cy, 0.7, mirror=True), NO_APERTURE)
    w2 = FibHalfGrid(5, BENT)
    _tem(w2, Grid(64, 64, 50e-9, cx, cy, 2.0), APERTURE_20UM)
    info = LB.cache_info()
    assert info["solves"] == 1 and info["hits"] >= 2
    a, b = w.bending(0), w2.bending(0)
    assert a is b  # the cached solution itself
    # a changed mechanical field is another solution; a diffraction field is not
    FibHalfGrid(5, dict(BENT, damage_asymmetry=[0.5, 0.5])).bending(0)
    FibHalfGrid(5, dict(BENT, diffraction_absorption_ratio=0.12)).bending(0)
    assert LB.cache_info()["solves"] == 2
    # cleared, the same inputs give the same field again
    LB.clear_cache()
    c = FibHalfGrid(5, BENT).bending(0)
    assert c is not a
    np.testing.assert_array_equal(c.tilt_u, a.tilt_u)
    np.testing.assert_array_equal(c.tilt_v, a.tilt_v)
    assert c.max_tilt_rad > 0.01  # this lamella is bent: tens of mrad across its window


def test_the_drawn_loads_and_crystal_follow_the_spec() -> None:
    w = FibHalfGrid(5, BENT)
    lam = w.lamellae[0]
    m = lam.mech
    assert m["damage_stress_pa"] == pytest.approx(-2.0e9)
    assert abs(m["damage_asym"]) == pytest.approx(0.7)
    assert lam.crystal is not None and lam.crystal["name"] == "SrTiO3"
    assert math.degrees(lam.crystal["misorientation_rad"]) == pytest.approx(3.0)
    u = lam.crystal["U"]
    np.testing.assert_allclose(u @ u.T, np.eye(3), atol=1e-12)
    # the zone axis [001] lies 3 deg off the beam
    zone = u @ np.array([0.0, 0.0, 1.0])
    assert math.degrees(math.acos(zone[2])) == pytest.approx(3.0, abs=1e-9)
    # the geometry's own draws are untouched by the bending model
    other = FibHalfGrid(5, dict(BENT, bend_model="none"))
    assert other.lamellae[0].windows[0]["s0"] == lam.windows[0]["s0"]
    assert other.lamellae[0].frame_nm == lam.frame_nm


def test_a_solution_beyond_the_model_is_flagged_and_bounded() -> None:
    """A 10 nm window under strong layers buckles far past critical: it leaves small
    deflection (flagged) and its linear-theory tilt reaches tens of degrees, which is
    bounded at ``bend_max_tilt_deg`` with the field's shape kept."""
    spec = dict(BENT, window_nm=[10.0, 10.0], damage_nm=[25.0, 25.0], window_min_nm=5.0,
                damage_stress_mpa=[-3000.0, -3000.0], damage_asymmetry=[0.9, 0.9])  # fmt: skip
    w = FibHalfGrid(5, spec)
    st = w.bending(0)
    assert st is not None and not st.info["small_deflection"] and st.info["buckled"]
    assert st.info["tilt_scale"] < 1.0
    assert st.max_tilt_rad == pytest.approx(math.radians(10.0))
    loose = FibHalfGrid(5, dict(spec, bend_max_tilt_deg=45.0)).bending(0)
    assert loose is not None and loose.max_tilt_rad > st.max_tilt_rad
    ratio = st.tilt_u[st.problem.inside] / np.where(
        loose.tilt_u[st.problem.inside] == 0.0, 1.0, loose.tilt_u[st.problem.inside]
    )
    keep = np.abs(loose.tilt_u[st.problem.inside]) > 1e-3
    np.testing.assert_allclose(ratio[keep], st.info["tilt_scale"] / loose.info["tilt_scale"],
                               rtol=1e-4)  # fmt: skip
    cx, cy = _window_centre(w.lamellae[0])
    mm = w.render(Grid(32, 32, 100e-9, cx, cy))
    lam = next(i for i in mm.instances if i.cls == "lamella")
    assert lam.attrs["crystal"] == "SrTiO3" and lam.attrs["zone"] == "001"
    win = next(i for i in mm.instances if i.cls == "thin_window")
    # computed contours: the labels do not know how strong (-1); the solution does
    assert win.attrs["bent"] == -1 and win.attrs["open_side"] in ("low", "high")


# ---------------------------------------------------------------------------------------------
# views agree
# ---------------------------------------------------------------------------------------------


def test_an_aligned_sub_view_shows_the_same_contours() -> None:
    w = FibHalfGrid(5, BENT)
    cx, cy = _window_centre(w.lamellae[0])
    big = Grid(160, 160, 25e-9, cx, cy, 0.4, mirror=True)
    i0, j0, n = 37, 51, 64
    c = big.pixel_to_world(np.array([j0 + n / 2.0]), np.array([i0 + n / 2.0]))
    small = Grid(n, n, big.pixel_m, float(c[0][0]), float(c[1][0]), big.rotation_rad, True)
    for acc in (APERTURE_20UM, NO_APERTURE):
        a, _ = _tem(w, big, acc)
        b, _ = _tem(w, small, acc)
        np.testing.assert_allclose(b, a[i0 : i0 + n, j0 : j0 + n], rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize(("rot", "mirror"), [(0.9, False), (2.3, True), (-1.2, True)])
def test_rotated_and_mirrored_views_agree_where_they_sample_the_same_point(
    rot: float, mirror: bool
) -> None:
    """Views centred on one world point (odd pixel counts: a pixel centre there) see the
    same contour factor at that point, however they are turned and mirrored: the tilt and
    the orientation turn with the view, the excitation errors do not."""
    w = FibHalfGrid(5, dict(BENT, diffraction_sample_mrad=1e3))  # one sample per pixel
    lam = w.lamellae[0]
    cx, cy = _window_centre(lam)
    st = w.bending(0)
    assert st is not None
    rng = np.random.default_rng(3)
    for acc in (APERTURE_20UM, NO_APERTURE):
        o = TemOptics(300e3, acc, 1e-9, 1.0, 1.0)
        for _ in range(6):
            x = cx + rng.uniform(-1.2e-6, 1.2e-6)
            y = cy + rng.uniform(-1.2e-6, 1.2e-6)
            ref = _factors(w.render(Grid(9, 9, 20e-9, x, y)), o)[4, 4]
            got = _factors(w.render(Grid(9, 9, 20e-9, x, y, rot, mirror)), o)[4, 4]
            assert got == pytest.approx(ref, rel=2e-4, abs=1e-5)


# ---------------------------------------------------------------------------------------------
# no contours where there is no crystal or no bending
# ---------------------------------------------------------------------------------------------


def test_an_amorphous_lamella_shows_no_contours() -> None:
    spec = dict(BENT, lamella_phase="SiNx")
    w = FibHalfGrid(5, spec)
    assert w.lamellae[0].crystal is None and w.bending(0) is None
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(96, 96, 40e-9, cx, cy, 0.3)
    mm = w.render(g)
    assert all(f.crystal is None for f in mm.footprints)
    plain = FibHalfGrid(5, dict(spec, bend_model="none"))
    for acc in (APERTURE_20UM, NO_APERTURE):
        np.testing.assert_array_equal(_tem(w, g, acc)[0], _tem(plain, g, acc)[0])


def test_no_stress_no_bending_and_no_contours_but_the_orientations_own() -> None:
    """Without loads the plate stays flat, the lattice tilt is 0, and a window of one
    thickness has one contour factor everywhere: the orientation's own level."""
    spec = dict(BENT, damage_stress_mpa=[0.0, 0.0], cap_stress_mpa=[0.0, 0.0],
                weld_stress_mpa=[0.0, 0.0], prestress_mpa=[0.0, 0.0],
                mismatch_rms_n_per_m=[0.0, 0.0], crystal_misorientation_deg=[0.0, 0.0])  # fmt: skip
    w = FibHalfGrid(5, spec)
    st = w.bending(0)
    assert st is not None
    assert float(np.abs(st.w_m).max()) == 0.0 and st.max_tilt_rad == 0.0
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(96, 96, 30e-9, cx, cy, 0.3)
    for acc in (APERTURE_20UM, NO_APERTURE):
        o = TemOptics(300e3, acc, 1e-9, 1.0, 1.0)
        mm = w.render(g)
        f = _factors(mm, o)[_window_mask(mm, g)]
        assert f.size > 1000
        assert float(f.max() - f.min()) < 1e-5
        # the orientation's own level: on the zone axis this window is darker than average
        assert float(f.mean()) != pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------------------------
# the tilt's sign, from the plate to the image
# ---------------------------------------------------------------------------------------------


def test_the_state_tilt_is_the_negative_slope_of_the_deflection_along_the_beam() -> None:
    """Mechanics: tilt = arctan(dw/dx), w along +z, the lamella's (u, v) right-handed so +z
    is the beam; diffraction: the lattice normal turns towards +x by -dh/dx. The state's
    tilt must be -dw/du, -dw/dv of the solved deflection."""
    w = FibHalfGrid(5, BENT)
    st = w.bending(0)
    assert st is not None
    lam = w.lamellae[0]
    assert lam.u[0] * lam.v[1] - lam.u[1] * lam.v[0] == pytest.approx(1.0)
    assert st.info["tilt_scale"] == 1.0
    p = st.problem
    dw_dv, dw_du = np.gradient(st.w_m.astype(np.float64), p.pixel_m)
    # away from edges and the clamp, where the solver's slopes are one-sided
    inner = _erode(p.inside & ~p.clamp, 2)
    tol = 1e-3 * st.max_tilt_rad
    np.testing.assert_allclose(st.tilt_u[inner], -np.arctan(dw_du[inner]), atol=tol)
    np.testing.assert_allclose(st.tilt_v[inner], -np.arctan(dw_dv[inner]), atol=tol)


@pytest.mark.parametrize(("rot", "mirror"), [(0.0, False), (1.1, True), (2.5, False)])
def test_a_known_curvature_puts_the_contour_on_the_right_side(rot: float, mirror: bool) -> None:
    """A plate bowed along u, w = kappa u^2 / 2 with kappa > 0 (concave towards the beam
    direction), turns its lattice normal by -kappa u. A reflection g along +u reaches Bragg
    where the normal has turned towards g by theta_B: at u = -theta_B / kappa < 0, and
    nowhere on the other side. Carried through the view's rotation and mirror."""
    w = FibHalfGrid(5, BENT)
    lam = w.lamellae[0]
    st = w.bending(0)
    assert st is not None
    kappa, u_c = 2e4, 2e-6  # the bowl's bottom 2 um out of the post
    uu = st.u0 + (np.arange(st.tilt_u.shape[1]) + 0.5) * st.pixel_m
    tu = np.broadcast_to(-kappa * (uu - u_c), st.tilt_u.shape).astype(np.float32)
    fake = LB.BendState(st.u0, st.v0, st.pixel_m, tu, np.zeros_like(tu), 0.2, kappa, {},
                        st.problem)  # fmt: skip
    cr = CRYSTALS["SrTiO3"]
    # the crystal: [001] along the beam, [200] along the lamella's +u
    phi = math.atan2(lam.u[1], lam.u[0])
    u_world = LB.lamella_orientation("SrTiO3", (0, 0, 1), lam.u, 0.0, 0.0, 0.0)
    g_world = u_world @ (np.array([2.0, 0.0, 0.0]) / cr.a)
    assert math.atan2(g_world[1], g_world[0]) == pytest.approx(phi, abs=1e-9)
    refl = reflections_for(cr, [[2, 0, 0]], 300e3)
    theta_b = 0.5 * float(refl.two_theta_rad[0])
    # a line of points along u through the lamella's middle, in a turned view
    g = Grid(8, 8, 1e-8, 0.0, 0.0, rot, mirror)
    ucol = (math.cos(rot), math.sin(rot))
    flip = -1.0 if mirror else 1.0
    urow = (-math.sin(rot) * flip, math.cos(rot) * flip)
    us = np.linspace(-3.0, 3.0, 601) * theta_b / kappa  # u - u_c
    xs = lam.anchor[0] + (us + u_c) * lam.u[0]
    ys = lam.anchor[1] + (us + u_c) * lam.u[1]
    tx, ty = LB.view_tilts(fake, lam, xs, ys, ucol, urow)
    u_view = diffraction.orientation_in_view(u_world, g)
    bf, _ = diffraction.bend_contrast(cr, u_view, 300e3, 100.0, tx, ty, 1e-3, reflections=refl,
                                      bf_model="symmetric")  # fmt: skip
    u_dark = us[int(np.argmin(bf))]
    assert u_dark == pytest.approx(-theta_b / kappa, abs=0.05 * theta_b / kappa)
    # on the +u side the normal turns away from g: no contour of +g there
    assert float(bf[us > 0.5 * theta_b / kappa].min()) > float(bf.min()) + 0.3


# ---------------------------------------------------------------------------------------------
# what the image shows
# ---------------------------------------------------------------------------------------------


def test_a_small_aperture_darkens_contours_more_than_none_and_none_still_shows_them() -> None:
    """With the aperture in, Bragg losses make deep dark contours with a bright (Borrmann)
    flank; with it out only the anomalous absorption shows, bounded by the mean absorption
    at that acceptance (U'_g <= U'_0): dark contours remain, the bright flank is weak."""
    w = FibHalfGrid(5, BENT)
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(128, 128, 30e-9, cx, cy, 0.3)
    mm = w.render(g)
    m = _window_mask(mm, g)
    out = {}
    for acc in (APERTURE_20UM, NO_APERTURE):
        f = _factors(mm, TemOptics(300e3, acc, 1e-9, 1.0, 1.0))[m]
        lo, med, hi = np.percentile(f, [2, 50, 98])
        out[acc] = (lo / med, hi / med)
    small, none = out[APERTURE_20UM], out[NO_APERTURE]
    assert small[0] < none[0]  # deeper dark contours with the aperture in
    assert none[0] < 0.85  # and still dark ones with it out (anomalous absorption)
    assert small[1] > 1.05  # the bright flank kept
    # with it out the anomalous gain stays below exp(mu_0 t) of this 120 nm window
    t_core = 120.0 - 2.0 * 15.0
    mu0 = contours.mean_absorption("SrTiO3", 300e3, NO_APERTURE)
    assert 1.02 < none[1] < math.exp(mu0 * t_core)


def test_without_the_gain_the_bright_flank_is_clipped() -> None:
    w = FibHalfGrid(5, dict(BENT, diffraction_gain="clipped", diffraction_normalisation="none"))
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(96, 96, 30e-9, cx, cy)
    mm = w.render(g)
    f = _factors(mm, TemOptics(300e3, NO_APERTURE, 1e-9, 1.0, 1.0))[_window_mask(mm, g)]
    assert float(f.max()) <= 1.0 and float(f.min()) < 0.95


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
    ])  # fmt: skip


@pytest.mark.parametrize("acc", [APERTURE_20UM, NO_APERTURE])
def test_the_normalisation_keeps_the_orientation_average_at_the_mass_thickness(
    acc: float,
) -> None:
    """The double count (diffraction integration note 1): ``phasetable`` already removes the
    orientation-averaged Bragg loss, so the factor is divided by its orientation average.
    Over random orientations a bent 120 nm SrTiO3 window (+-40 mrad of tilt) then averages
    1 within a few per cent once imaging's bound (the product at most the open level) is
    applied; unnormalised it is darker at the small aperture. One window at one
    orientation may differ by tens of per cent: that is its orientation, not a bias."""
    rng = np.random.default_rng(11)
    n = 1500
    tx = np.linspace(-0.04, 0.04, n).astype(np.float32)[:, None]
    ty = np.float32(0.6) * tx[::-1]
    t = np.full(n, 120.0, np.float32)
    o = TemOptics(300e3, acc, 1e-9, 1.0, 1.0)
    table = phasetable.tem_table(("SrTiO3",), 300e3, acc)
    t_mt = float(phasetable.tem_signal(table, {"SrTiO3": t[:1][None, :]})[0, 0])
    means = {"orientation": [], "none": []}
    for _ in range(60):
        u = _random_rotation(rng)
        for norm, values in means.items():
            par = contours.DiffractionParams(normalisation=norm)
            patch = contours.CrystalPatch(0, "SrTiO3", "SrTiO3", u, u, t, par, tx, ty, 0.05)
            f = contours.tem_factors([patch], o)[0]
            values.append(float(np.minimum(f * t_mt, 1.0).mean()) / t_mt)
    avg = {k: float(np.mean(v)) for k, v in means.items()}
    sem = float(np.std(means["orientation"]) / math.sqrt(len(means["orientation"])))
    print(f"acceptance {acc * 1e3:.1f} mrad: normalised {avg['orientation']:.3f} "
          f"(+- {sem:.3f}), raw {avg['none']:.3f}")  # fmt: skip
    assert abs(avg["orientation"] - 1.0) < 0.04 + 2.0 * sem
    if acc < 10e-3:
        assert avg["none"] < avg["orientation"] - 0.04


def test_a_bent_windows_mean_stays_within_its_orientations_range() -> None:
    """In the world: the window's mean bright field over its mass-thickness value, across
    a few lamellae and both apertures, is near 1 on average (reported) and never absurd."""
    ratios = []
    for seed in range(4):
        spec = dict(BENT, crystal_misorientation_deg=[0.0, 90.0])
        w = FibHalfGrid(seed, spec)
        flat = FibHalfGrid(seed, dict(spec, bend_model="none"))
        cx, cy = _window_centre(w.lamellae[0])
        g = Grid(64, 64, 60e-9, cx, cy)
        for acc in (APERTURE_20UM, NO_APERTURE):
            a, mm = _tem(w, g, acc)
            b, _ = _tem(flat, g, acc)
            m = _window_mask(mm, g)
            ratios.append(float(a[m].mean() / b[m].mean()))
    print("window mean BF over mass thickness:", np.round(ratios, 3))
    assert all(0.2 < r < 1.35 for r in ratios)
    assert abs(float(np.mean(ratios)) - 1.0) < 0.25


def test_orientation_mean_is_one_partition_table() -> None:
    """Acceptances that put the same reflections inside share one normalisation table; thin
    crystals barely diffract (the table tends to 1)."""
    par = contours.DiffractionParams()
    contours.clear_caches()
    t = np.array([1.0, 50.0, 150.0, 300.0])
    a = contours.orientation_mean("SrTiO3", "SrTiO3", 300e3, 5.0e-3, par, t)
    b = contours.orientation_mean("SrTiO3", "SrTiO3", 300e3, 5.5e-3, par, t)
    np.testing.assert_array_equal(a, b)
    assert contours._norm_table.cache_info().currsize == 1
    assert a[0] == pytest.approx(1.0, abs=0.01)
    assert 0.8 < float(a[2]) < 1.2


def test_the_normalisation_table_is_shared_across_defocus() -> None:
    """The table never images the defocus, nor uses the reflection caps, so views at
    another defocus share it; a field it does read still makes a table of its own."""
    contours.clear_caches()
    t = np.array([1.0, 50.0, 150.0, 300.0])

    def mean(**kw: float) -> np.ndarray:
        par = contours.DiffractionParams(**kw)
        return contours.orientation_mean("SrTiO3", "SrTiO3", 300e3, 5.0e-3, par, t)

    a = mean(defocus_m=3.1e-6)
    np.testing.assert_array_equal(mean(defocus_m=-7.4e-6), a)
    np.testing.assert_array_equal(mean(defocus_m=0.0, max_outside=3, max_inside=1), a)
    assert contours._norm_table.cache_info().currsize == 1
    mean(defocus_m=3.1e-6, loss_bound=2.0)
    assert contours._norm_table.cache_info().currsize == 2
    contours.clear_caches()


def test_stem_deltas_appear_where_bragg_beams_cross_a_ring_and_never_in_haadf() -> None:
    """A narrow probe (2 mrad) inside a 3 mrad bright-field disc: Bragg beams (2 theta_B
    7-10 mrad) leave it, so the contours show in BF and DF and not in HAADF; at a typical
    survey geometry (30 mrad probe) they vanish, which is why they are off by default."""
    w = FibHalfGrid(5, dict(BENT, diffraction_stem_max=8))
    off = FibHalfGrid(5, BENT)
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(96, 96, 30e-9, cx, cy)
    dets = (StemDetector("HAADF", 61e-3, 200e-3), StemDetector("DF", 4e-3, 40e-3),
            StemDetector("BF", 0.0, 3e-3))  # fmt: skip
    o = StemOptics(300e3, 2e-3, dets)
    on_img = imaging.stem_expected(w.render(g), o, phases=w.phases())
    off_img = imaging.stem_expected(off.render(g), o, phases=off.phases())
    m = _window_mask(w.render(g), g)
    rel = {k: np.abs(on_img[k] - off_img[k])[m].max() / off_img[k][m].mean() for k in on_img}
    assert rel["HAADF"] < 1e-6
    assert rel["BF"] > 0.02 and rel["DF"] > 0.01


# ---------------------------------------------------------------------------------------------
# every load reaches the plate where it should
# ---------------------------------------------------------------------------------------------

#: BENT with every load off (its damage asymmetry stays, at zero stress).
QUIET = dict(
    BENT, damage_stress_mpa=[0.0, 0.0], cap_stress_mpa=[0.0, 0.0], weld_stress_mpa=[0.0, 0.0],
    prestress_mpa=[0.0, 0.0], mismatch_rms_n_per_m=[0.0, 0.0],
    midplane_offset_fraction=[0.0, 0.0], crystal_misorientation_deg=[0.0, 0.0],
)  # fmt: skip


def _problem(spec: dict) -> tuple[FibHalfGrid, object, LB.BendProblem]:
    w = FibHalfGrid(5, spec)
    lam = w.lamellae[0]
    return w, lam, LB.build_problem(lam, w.spec, w.region_nm)


def _uv(prob: LB.BendProblem) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = prob.inside.shape
    uu = prob.u0 + (np.arange(nx) + 0.5) * prob.pixel_m
    vv = prob.v0 + (np.arange(ny) + 0.5) * prob.pixel_m
    return np.meshgrid(uu, vv)


@pytest.mark.parametrize(
    "load",
    [
        {"damage_stress_mpa": [-800.0, -800.0]},  # asymmetric layers (BENT's a = 0.7)
        {"cap_stress_mpa": [-800.0, -800.0], "cap_lever_fraction": [0.1, 0.1]},
        {"weld_stress_mpa": [-800.0, -800.0], "weld_two_face_fraction": 0.0},  # one face
        {"mismatch_rms_n_per_m": [3.0, 3.0]},
        {
            "damage_stress_mpa": [-800.0, -800.0],
            "damage_asymmetry": [0.0, 0.0],
            "midplane_offset_fraction": [0.5, 0.5],
        },
    ],
)
def test_each_load_alone_bends_the_lamella(load: dict) -> None:
    flat = FibHalfGrid(5, QUIET).bending(0)
    assert flat is not None and float(np.abs(flat.w_m).max()) == 0.0
    st = FibHalfGrid(5, dict(QUIET, **load)).bending(0)
    assert st is not None and float(np.abs(st.w_m).max()) > 1e-9


@pytest.mark.parametrize("far", [1.0, 0.0])
def test_the_caps_in_plane_force_lies_along_the_cap(far: float) -> None:
    _, lam, prob = _problem(dict(QUIET, cap_stress_mpa=[-1000.0, -1000.0],
                                 lamella_cap_far_fraction=far))  # fmt: skip
    sxx, syy = (np.asarray(a) for a in prob.loads.prestress_pa)
    along, across = (syy, sxx) if lam.cap_edge == "far" else (sxx, syy)
    assert float(np.abs(along).max()) > 1e7  # tens of MPa and more under the cap
    assert float(np.abs(across).max()) == 0.0


def test_the_clamp_is_the_overlap_within_the_weld_pad_which_loads_frame_and_cap() -> None:
    _, lam, prob = _problem(dict(QUIET, weld_stress_mpa=[-1000.0, -1000.0]))
    uu, vv = _uv(prob)
    weld = lam.weld
    ax, ay = lam.anchor
    wv = (weld["x"] - ax) * lam.v[0] + (weld["y"] - ay) * lam.v[1]
    hv = weld["half"][1]
    assert prob.clamp.any()
    assert np.all(uu[prob.clamp] <= 0.0) and np.all(np.abs(vv[prob.clamp] - wv) <= hv)
    overlap = prob.inside & (uu <= 0.0)
    assert prob.clamp.sum() < overlap.sum()  # the pad is narrower than the lamella
    pads = [d for d in prob.loads.deposits if d.name == "weld"]
    assert pads
    for d in pads:
        assert np.all(np.isin(prob.regions[d.mask], (LB.FRAME, LB.CAP)))
        assert not (d.mask & prob.clamp).any()


def test_the_midplane_offset_sits_on_the_thinned_cells() -> None:
    _, lam, prob = _problem(dict(QUIET, midplane_offset_fraction=[0.5, 0.5]))
    z0 = np.asarray(prob.loads.midplane_offset_m)
    frame = lam.frame_nm * 1e-9
    thin = prob.inside & (prob.thickness_m < frame)
    assert np.all(z0[~thin] == 0.0)
    np.testing.assert_allclose(np.abs(z0[thin]), 0.25 * (frame - prob.thickness_m[thin]))


def test_the_tilt_reaches_two_cells_past_the_plate() -> None:
    """A pixel at the plate's edge reads its edge's tilt: the field is extended past the
    plate by the mean of the neighbours already set (``_dilate``)."""
    holed = dict(BENT, window_broken_fraction=1.0, window_hole_fraction=[0.5, 0.5])
    st = FibHalfGrid(5, holed).bending(0)  # a hole: cells inside the grid off the plate
    assert st is not None
    p = st.problem
    have = p.inside.copy()  # plate and clamp
    for _ in range(2):
        nb = np.zeros(have.shape)
        acc = np.zeros(have.shape)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(have, shift, axis)
            v = np.roll(np.where(have, st.tilt_u, 0.0), shift, axis)
            if axis == 0:
                m[0 if shift == 1 else -1, :] = False
                v[0 if shift == 1 else -1, :] = 0.0
            else:
                m[:, 0 if shift == 1 else -1] = False
                v[:, 0 if shift == 1 else -1] = 0.0
            nb += m
            acc += v
        ring = ~have & (nb > 0)
        assert ring.any()
        np.testing.assert_allclose(st.tilt_u[ring], (acc / np.maximum(nb, 1))[ring],
                                   rtol=1e-4, atol=1e-7)  # fmt: skip
        have |= ring
    assert float(np.abs(st.tilt_u[have & ~p.inside]).max()) > 0.0


# ---------------------------------------------------------------------------------------------
# the image: bounded, faded, sub-sampled, on the regions asked
# ---------------------------------------------------------------------------------------------


def test_the_image_never_exceeds_the_open_level() -> None:
    for defocus in (0.0, 15.0):
        w = FibHalfGrid(5, dict(BENT, diffraction_defocus_um=defocus))
        cx, cy = _window_centre(w.lamellae[0])
        g = Grid(96, 96, 40e-9, cx, cy, 0.3)
        for acc in (APERTURE_20UM, NO_APERTURE):
            img, _ = _tem(w, g, acc)
            assert float(img.max()) <= 1.0 + 1e-5


def test_a_patch_holds_the_crystalline_core() -> None:
    """The damage layers on both faces are amorphous: 120 nm less 2 x 15 nm diffracts."""
    w = FibHalfGrid(5, BENT)
    cx, cy = _window_centre(w.lamellae[0])
    mm = w.render(Grid(48, 48, 40e-9, cx, cy))
    cores = [np.median(f.crystal.thickness_nm) for f in mm.footprints if f.crystal is not None]
    assert any(c == pytest.approx(90.0, abs=0.5) for c in cores)


def test_contours_fade_out_at_max_nm() -> None:
    u = diffraction.orientation_from_zone(CRYSTALS["SrTiO3"], (0, 0, 1), 0.2)
    n = 301
    tx = np.linspace(-0.03, 0.03, n).astype(np.float32)[:, None]
    o = TemOptics(300e3, APERTURE_20UM, 1e-9, 1.0, 1.0)

    def factor(t: float, max_nm: float) -> np.ndarray:
        par = contours.DiffractionParams(max_nm=max_nm, normalisation="none")
        patch = contours.CrystalPatch(0, "SrTiO3", "SrTiO3", u, u, np.full(n, t, np.float32),
                                      par, tx, 0.5 * tx, 0.03)  # fmt: skip
        return contours.tem_factors([patch], o)[0]

    np.testing.assert_array_equal(factor(250.0, 200.0), 1.0)  # at and beyond max_nm: none
    full, faded = factor(170.0, 1000.0), factor(170.0, 200.0)
    assert float(np.abs(full - 1.0).max()) > 0.1
    np.testing.assert_allclose(faded - 1.0, 0.6 * (full - 1.0), atol=1e-5)  # (200-170)/50


def test_sub_samples_follow_each_pixel_and_turn_with_the_view() -> None:
    """A coarse pixel spanning more tilt than ``diffraction_sample_mrad`` is sampled k x k;
    at k = 4 its factor is the mean of the four-times-finer view's pixels inside it,
    whatever the view's rotation and mirror, and point sampling misses it."""
    w = FibHalfGrid(5, BENT)
    lam = w.lamellae[0]
    st = w.bending(0)
    assert st is not None
    cx, cy = _window_centre(lam)
    p = 4 * 20e-9
    coarse = Grid(25, 25, p, cx, cy, 0.7, mirror=True)
    fine = Grid(100, 100, p / 4, cx, cy, 0.7, mirror=True)
    o = TemOptics(300e3, APERTURE_20UM, 1e-9, 1.0, 1.0)
    mmc = w.render(coarse)
    got = _factors(mmc, o)
    point = FibHalfGrid(5, dict(BENT, diffraction_sample_mrad=1e3))
    ref = _factors(point.render(fine), o).reshape(25, 4, 25, 4).mean(axis=(1, 3))
    once = _factors(point.render(coarse), o)
    x, y = coarse.pixel_to_world(*np.meshgrid(np.arange(25) + 0.5, np.arange(25) + 0.5))
    k = LB.pixel_samples(st, lam, x.ravel(), y.ravel(), p, 1.0).reshape(25, 25)
    inner = _window_mask(mmc, coarse, erode=1) & (k == 4)
    assert inner.sum() > 20
    np.testing.assert_allclose(got[inner], ref[inner], rtol=2e-4, atol=1e-5)
    assert float(np.abs(once - ref)[inner].mean()) > 5.0 * float(np.abs(got - ref)[inner].mean())


def test_frames_show_contours_only_when_asked() -> None:
    for regions, frames in (("windows", False), ("all", True)):
        w = FibHalfGrid(5, dict(BENT, diffraction_regions=regions))
        c = w.lamellae[0].corners().mean(axis=0)
        mm = w.render(Grid(64, 64, 100e-9, float(c[0]), float(c[1])))
        # a frame's patch is thick throughout; a wall's thins to its window
        thick = [f for f in mm.footprints
                 if f.crystal is not None and np.percentile(f.crystal.thickness_nm, 5) > 500.0]  # fmt: skip
        assert bool(thick) == frames


def test_the_absorption_ratio_changes_the_contours() -> None:
    raw = dict(BENT, diffraction_normalisation="none")  # the contrast itself, not its table
    w = {a: FibHalfGrid(5, dict(raw, diffraction_absorption_ratio=a)) for a in (0.05, 0.15)}
    cx, cy = _window_centre(w[0.05].lamellae[0])
    g = Grid(64, 64, 40e-9, cx, cy)
    o = TemOptics(300e3, APERTURE_20UM, 1e-9, 1.0, 1.0)
    f = {a: _factors(world.render(g), o) for a, world in w.items()}
    assert float(np.abs(f[0.05] - f[0.15]).max()) > 0.02


# ---------------------------------------------------------------------------------------------
# defocus: the Bragg images of reflections inside the acceptance move
# ---------------------------------------------------------------------------------------------


def test_a_bragg_image_moves_by_its_displacement() -> None:
    shape = (12, 16)
    pixels = np.arange(12 * 16)
    one = np.zeros(pixels.size, np.float32)
    one[5 * 16 + 7] = 1.0
    moved = contours._shifted(one, pixels, shape, np.array([3.0, 2.0])).reshape(shape)
    assert moved[7, 10] == pytest.approx(1.0) and float(moved.sum()) == pytest.approx(1.0)
    half = contours._shifted(one, pixels, shape, np.array([0.5, 0.0])).reshape(shape)
    assert half[5, 7] == pytest.approx(0.5) and half[5, 8] == pytest.approx(0.5)
    # a source beyond the view: the pixel keeps its own image; within it but off the
    # crystal: none arrives
    part = pixels[(pixels % 16) >= 4]
    edge = np.ones(part.size, np.float32)
    got = contours._shifted(edge, part, shape, np.array([2.0, 0.0])).reshape(12, 12)
    np.testing.assert_allclose(got[:, :2], 0.0)  # from the uncovered columns 2-3
    got = contours._shifted(edge, part, shape, np.array([-2.0, 0.0])).reshape(12, 12)
    np.testing.assert_allclose(got[:, -2:], 1.0)  # from beyond the view's right edge


def test_the_displacement_is_defocus_times_two_theta_along_g() -> None:
    w = FibHalfGrid(5, dict(BENT, diffraction_defocus_um=10.0))
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(32, 32, 20e-9, cx, cy, 0.4)
    mm = w.render(g)
    patches = [f.crystal for f in mm.footprints if f.crystal is not None]
    p0 = patches[0]
    refl = contours._reflections(p0.crystal, 300e3, contours._matrix_key(p0.orientation_world),
                                 round(p0.max_tilt_rad, 9), NO_APERTURE, 16, 8)  # fmt: skip
    moved = contours._displaced_set(patches, list(range(len(patches))), refl, NO_APERTURE, 300e3)
    assert moved is not None and moved.index.size > 0
    for j, d in zip(moved.index, moved.shift_px, strict=True):
        g_view = refl.g[j] @ np.asarray(p0.orientation).T
        assert np.hypot(*d) * g.pixel_m == pytest.approx(10e-6 * refl.two_theta_rad[j], rel=0.01)
        assert np.dot(d, g_view[:2]) > 0.0  # along +g
    assert contours._displaced_set(patches, [0], refl, APERTURE_20UM * 0.1, 300e3) is None


def test_defocus_moves_contours_and_spares_a_flat_crystal() -> None:
    """A flat crystal of one thickness has one Bragg image everywhere: moving it changes
    nothing inside the window; a bent one gains dark and bright pairs, its mean kept."""
    for spec, bent in ((QUIET, False), (BENT, True)):
        w0 = FibHalfGrid(5, spec)
        w1 = FibHalfGrid(5, dict(spec, diffraction_defocus_um=15.0))
        cx, cy = _window_centre(w0.lamellae[0])
        g = Grid(96, 96, 30e-9, cx, cy, 0.3)
        a, mm = _tem(w0, g, NO_APERTURE)
        b, _ = _tem(w1, g, NO_APERTURE)
        m = _window_mask(mm, g, erode=12)  # farther in than any displacement (~0.2 um)
        assert m.sum() > 200
        if bent:
            assert float(np.abs(b - a)[m].max()) > 0.05
            assert float(b[m].mean()) == pytest.approx(float(a[m].mean()), rel=0.05)
        else:
            np.testing.assert_allclose(b[m], a[m], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(("rot", "mirror"), [(0.5 * math.pi, False), (math.pi, True)])
def test_defocus_turns_with_the_view(rot: float, mirror: bool) -> None:
    """Views turned by quarter turns (and mirrored) sample the same pixel centres; the
    displaced Bragg images turn with them, so the pixels agree."""
    w = FibHalfGrid(5, dict(BENT, diffraction_defocus_um=15.0))
    cx, cy = _window_centre(w.lamellae[0])
    n, px = 41, 20e-9
    o = TemOptics(300e3, NO_APERTURE, 1e-9, 1.0, 1.0)
    a = _factors(w.render(Grid(n, n, px, cx, cy, 0.0)), o)
    b = _factors(w.render(Grid(n, n, px, cx, cy, rot, mirror)), o)
    # each of a's pixels, away from the view's edges (where sources fall beyond it), is
    # one of b's: find it through the world
    margin = 12
    jj, ii = np.meshgrid(np.arange(margin, n - margin), np.arange(margin, n - margin))
    xw, yw = Grid(n, n, px, cx, cy).pixel_to_world(jj + 0.5, ii + 0.5)
    xb, yb = Grid(n, n, px, cx, cy, rot, mirror).world_to_pixel(xw, yw)
    mapped = b[np.floor(yb).astype(int), np.floor(xb).astype(int)]
    np.testing.assert_allclose(mapped, a[margin : n - margin, margin : n - margin],
                               rtol=1e-3, atol=1e-4)  # fmt: skip


def test_an_aligned_sub_view_shows_the_same_defocused_contours_away_from_its_edges() -> None:
    w = FibHalfGrid(5, dict(BENT, diffraction_defocus_um=15.0))
    cx, cy = _window_centre(w.lamellae[0])
    big = Grid(160, 160, 25e-9, cx, cy, 0.4, mirror=True)
    i0, j0, n = 37, 51, 64
    c = big.pixel_to_world(np.array([j0 + n / 2.0]), np.array([i0 + n / 2.0]))
    small = Grid(n, n, big.pixel_m, float(c[0][0]), float(c[1][0]), big.rotation_rad, True)
    a, _ = _tem(w, big, NO_APERTURE)
    b, _ = _tem(w, small, NO_APERTURE)
    m = 10  # 15 um x 10 mrad = 0.15 um = 6 px: farther in, every source is in both views
    np.testing.assert_allclose(b[m:-m, m:-m], a[i0 + m : i0 + n - m, j0 + m : j0 + n - m],
                               rtol=2e-4, atol=1e-6)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# STEM through the unscattered beam, normalised
# ---------------------------------------------------------------------------------------------


def test_stem_deltas_act_through_the_unscattered_beam() -> None:
    dets = (StemDetector("BF", 0.0, 3e-3),)
    o = StemOptics(300e3, 2e-3, dets)
    table = phasetable.stem_table(("SrTiO3",), 300e3, 2e-3, dets)
    hook = imaging._StemCrystals(o, table)
    a = np.array([0.0, 50.0, 200.0], np.float32)
    for opaque in (None, np.array([0.0, 0.2, 0.5], np.float32)):
        inside = {"BF": np.full(3, 0.5, np.float32)}
        hook.apply({"BF": np.full(3, -0.1, np.float32)}, {"SrTiO3": a}, opaque, inside)
        clear = 1.0 if opaque is None else 1.0 - opaque
        want = 0.5 - 0.1 * clear * np.exp(-a * table.mu["SrTiO3"])
        np.testing.assert_allclose(inside["BF"], want, rtol=1e-6)


def test_stem_deltas_average_to_nothing_over_orientations() -> None:
    """The double count: the phase tables already move the crystal's mean Bragg scattering
    off the bright-field disc, so the deltas are taken less their orientation average."""
    dets = (StemDetector("HAADF", 61e-3, 200e-3), StemDetector("DF", 4e-3, 40e-3),
            StemDetector("BF", 0.0, 3e-3))  # fmt: skip
    o = StemOptics(300e3, 2e-3, dets)
    rng = np.random.default_rng(5)
    n = 400
    tx = rng.uniform(-0.1, 0.1, n).astype(np.float32)[:, None]
    ty = rng.uniform(-0.1, 0.1, n).astype(np.float32)[:, None]
    t = np.full(n, 80.0, np.float32)
    means: dict[str, list[float]] = {"orientation": [], "none": []}
    for _ in range(24):
        u = _random_rotation(rng)
        for norm, values in means.items():
            par = contours.DiffractionParams(normalisation=norm, stem_max=16)
            patch = contours.CrystalPatch(0, "SrTiO3", "SrTiO3", u, u, t, par, tx, ty, 0.15)
            values.append(float(contours.stem_deltas([patch], o)[0]["BF"].mean()))
    raw, fixed = float(np.mean(means["none"])), float(np.mean(means["orientation"]))
    print(f"mean BF delta over orientations: raw {raw:+.4f}, normalised {fixed:+.4f}")
    assert raw < -0.03
    assert abs(fixed) < 0.3 * abs(raw)


# ---------------------------------------------------------------------------------------------
# the cache, the gate, the labels, pickling, threads
# ---------------------------------------------------------------------------------------------


def test_the_cache_keeps_one_solution_per_contour_region_choice() -> None:
    """The tilt range, gradient and bound are taken over the regions that show contours:
    a solution cached for one choice must not serve the other (the image would depend on
    what the process solved first)."""
    LB.clear_cache()
    a = FibHalfGrid(5, BENT).bending(0)
    b = FibHalfGrid(5, dict(BENT, diffraction_regions="all")).bending(0)
    assert LB.cache_info()["solves"] == 2 and a is not b
    LB.clear_cache()
    c = FibHalfGrid(5, dict(BENT, diffraction_regions="all")).bending(0)
    assert c is not None and b is not None
    assert (c.max_tilt_rad, c.grad_rad_per_m) == (b.max_tilt_rad, b.grad_rad_per_m)


def test_a_coarse_view_computes_no_contours_and_solves_nothing() -> None:
    spec = dict(BENT, diffraction_max_pixel_nm=80.0)
    w = FibHalfGrid(5, spec)
    cx, cy = _window_centre(w.lamellae[0])
    LB.clear_cache()
    coarse = Grid(48, 48, 100e-9, cx, cy)
    mm = w.render(coarse)
    assert all(f.crystal is None for f in mm.footprints)
    img, _ = _tem(w, coarse, NO_APERTURE)
    assert LB.cache_info()["solves"] == 0
    plain, _ = _tem(FibHalfGrid(5, dict(spec, bend_model="none")), coarse, NO_APERTURE)
    np.testing.assert_array_equal(img, plain)
    win = next(i for i in mm.instances if i.cls == "thin_window")
    assert win.attrs["bent"] == 0
    fine = w.render(Grid(48, 48, 50e-9, cx, cy))
    assert any(f.crystal is not None for f in fine.footprints)
    assert next(i for i in fine.instances if i.cls == "thin_window").attrs["bent"] == -1


def test_the_bent_label_says_what_kind_of_contours_a_window_shows() -> None:
    cx, cy = _window_centre(FibHalfGrid(5, BENT).lamellae[0])
    g = Grid(32, 32, 50e-9, cx, cy)
    for spec, want in (
        (dict(QUIET), -1),  # computed (here flat): the labels cannot say how strong
        (dict(BENT, bend_model="none"), 0),
        (dict(BENT, lamella_phase="SiNx"), 0),
        (dict(BENT, bend_model="procedural", bend_fraction=1.0), 1),
    ):
        mm = FibHalfGrid(5, spec).render(g)
        assert next(i for i in mm.instances if i.cls == "thin_window").attrs["bent"] == want


def test_bending_finds_a_lamella_by_its_index() -> None:
    w = FibHalfGrid(5, dict(BENT, lamella_count=[3, 3]))
    for lam in w.lamellae:
        st = w.bending(lam.index)
        assert st is not None and st.problem.inside.any()
    with pytest.raises(KeyError):
        w.bending(99)


def test_a_view_pickles_without_its_world_or_solution() -> None:
    w = FibHalfGrid(5, dict(BENT, diffraction_defocus_um=10.0))
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(64, 64, 30e-9, cx, cy, 0.2)
    o = TemOptics(300e3, NO_APERTURE, 1e-9, 1.0, 1.0)
    mm = w.render(g)
    img = imaging.tem_expected(mm, o, phases=w.phases())
    src = next(f.crystal for f in mm.footprints if f.crystal is not None).source
    assert src.state is not None  # solved by the image
    blob = pickle.dumps(src)
    assert len(blob) < 200_000 and not hasattr(src, "world")
    back = pickle.loads(pickle.dumps(mm))
    np.testing.assert_array_equal(imaging.tem_expected(back, o, phases=w.phases()), img)


def test_concurrent_views_get_one_consistent_solution() -> None:
    LB.clear_cache()
    out: list[LB.BendState | None] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            out.append(FibHalfGrid(5, BENT).bending(0))
        except BaseException as e:  # noqa: BLE001 - collected for the assertion
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(out) == 6 and all(s is not None for s in out)
    for s in out[1:]:
        np.testing.assert_array_equal(s.tilt_u, out[0].tilt_u)  # type: ignore[union-attr]
    assert LB.cache_info()["size"] == 1


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"bend_model": "painted"},
        {"damage_asymmetry": [0.0, 1.0]},
        {"damage_stress_mpa": [-500.0, -1000.0]},
        {"crystal_zone_uvw": [0, 0, 0]},
        {"crystal_zone_uvw": [0, 1]},
        {"diffraction_gain": "both"},
        {"diffraction_regions": "frames"},
        {"diffraction_absorption_ratio": 1.0},
        {"bend_grid_px": 16},
        {"diffraction_max_inside": -1},
        {"window_open_fraction": 1.5},
        {"cap_lever_fraction": [0.0, 0.8]},
        {"damage_stress_mpa": [-1e12, 0.0]},
        {"prestress_mpa": [-6000.0, 0.0]},
        {"crystal_inplane_deg": [0.0, 1e9]},
        {"cap_force_depth_fraction": 50.0},
        {"crystal_zone_uvw": [0.5, 0, 0]},
        {"mismatch_rms_n_per_m": [0.0, 1e4]},
        {"diffraction_loss_bound": 0.0},
        {"diffraction_max_pixel_nm": 0.0},
        {"diffraction_defocus_um": 5000.0},
    ],
)
def test_the_spec_refuses_bad_bending_values(bad: dict) -> None:
    with pytest.raises(ValueError):
        FibHalfGridSpec.from_dict(bad)


def test_the_spec_round_trips_its_bending_fields() -> None:
    s = FibHalfGridSpec.from_dict({"crystal_zone_uvw": [0, 1, 1], "damage_stress_mpa": [-3e3, 2e2]})
    assert s.crystal_zone_uvw == (0, 1, 1)
    assert FibHalfGridSpec.from_dict(s.to_dict()) == s


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_contour_cost_at_512() -> None:
    """Target <= ~30 ms added to a 512^2 TEM view holding one lamella (warm), the window
    filling about half of it at the SA 8200x pixel; the first solve reported."""
    spec = dict(BENT, bend_grid_px=FibHalfGridSpec().bend_grid_px)
    LB.clear_cache()
    w = FibHalfGrid(5, spec)
    flat = FibHalfGrid(5, dict(spec, bend_model="none"))
    clock = Clock()
    st, first = clock.run(w.bending, 0)
    first *= 1e3
    assert st is not None
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(512, 512, 12.18e-9, cx, cy, 0.4)
    out = {}
    for acc in (APERTURE_20UM, NO_APERTURE):
        o = TemOptics(300e3, acc, 1e-9, 1.0, 1.0)
        ms = {}
        for name, world in (("bent", w), ("flat", flat)):
            imaging.tem_expected(world.render(g), o, phases=world.phases())  # warm the tables
            ts = [clock.time(lambda world=world, o=o: imaging.tem_expected(
                world.render(g), o, phases=world.phases())) for _ in range(5)]  # fmt: skip
            ms[name] = 1e3 * float(np.median(ts))
        out[acc] = ms["bent"] - ms["flat"]
    mm = w.render(g)
    share = sum(len(f.crystal) for f in mm.footprints if f.crystal is not None) / (512 * 512)
    print(f"first solve {first:.0f} ms on {st.info['grid']} ({st.info['membrane']}); "
          f"added per 512^2 TEM view, crystal on {share:.0%} of it: "
          f"{out[APERTURE_20UM]:.1f} ms at 20 um, {out[NO_APERTURE]:.1f} ms with none")  # fmt: skip
    clock.check(max(out.values()), 60.0, "bend contours added to a TEM view")


@pytest.mark.slow
def test_contour_cost_and_memory_of_a_steep_1024_view() -> None:
    """A 40 nm window far past buckling (tilt gradient ~1e5 /m: 3-4 sub-samples per side
    where it is steep) in a 1024^2 view at the SA 2150x pixel, defocused, no aperture:
    each pixel is sub-sampled as its own tilt span needs and the samples go through the
    kernels in bounded batches, so the added time and memory stay bounded."""
    import tracemalloc

    spec = dict(
        BENT, window_nm=[40.0, 40.0], window_width_um=[12.0, 12.0],
        window_length_um=[14.0, 14.0], lamella_extent_um=[16.0, 16.0],
        lamella_reach_um=[24.0, 24.0], damage_nm=[20.0, 20.0],
        damage_stress_mpa=[-2500.0, -2500.0], damage_asymmetry=[0.9, 0.9],
        mismatch_rms_n_per_m=[15.0, 15.0], diffraction_max_inside=12,
        diffraction_defocus_um=15.0, bend_grid_px=FibHalfGridSpec().bend_grid_px,
    )  # fmt: skip
    w = FibHalfGrid(0, spec)
    flat = FibHalfGrid(0, dict(spec, bend_model="none"))
    st = w.bending(0)
    assert st is not None and st.grad_rad_per_m > 5e4
    cx, cy = _window_centre(w.lamellae[0])
    g = Grid(1024, 1024, 23.7e-9, cx, cy, 0.2)
    o = TemOptics(300e3, NO_APERTURE, 1e-9, 1.0, 1.0)
    ms = {}
    clock = Clock()
    for name, world in (("bent", w), ("flat", flat)):
        imaging.tem_expected(world.render(g), o, phases=world.phases())  # warm the tables
        ts = [clock.time(lambda world=world: imaging.tem_expected(
            world.render(g), o, phases=world.phases())) for _ in range(3)]  # fmt: skip
        ms[name] = 1e3 * min(ts)
    mm = w.render(g)
    tracemalloc.start()
    imaging.tem_expected(mm, o, phases=w.phases())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    share = sum(len(f.crystal) for f in mm.footprints if f.crystal is not None) / 1024**2
    added = ms["bent"] - ms["flat"]
    print(f"1024^2, crystal on {share:.0%}: +{added:.0f} ms over {ms['flat']:.0f} ms; "
          f"peak traced {peak / 1e6:.0f} MB")  # fmt: skip
    clock.check(added, 310.0, "bend contours added to a steep 1024^2 view")
    assert peak < 400e6  # ~125 MB (one view held 445 MB before the per-pixel sampling)
