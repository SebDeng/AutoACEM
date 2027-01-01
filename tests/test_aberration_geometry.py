"""The disc geometry and the phase between two overlapping discs.

Pure numpy: no twin. Every assertion here is against closed-form circle
arithmetic or against the analytic form of chi, so a geometry bug cannot hide
behind a fit that converged anyway.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.analysis.aberration import DiscGeometry, hexagonal_orders, overlap_phase
from autoacem.physics.aberrations import Aberrations, chi, wavelength_m

HT_V = 80e3
ALPHA = 30e-3
A_MOS2_M = 3.160e-10
PIXEL_RAD = 2.0 * 100e-3 / 1024  # the Flucam at 140 mm: 0.1953 mrad


def _geometry(*, azimuth_rad: float = 0.0, shells: int = 3, margin_px: int = 8) -> DiscGeometry:
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=azimuth_rad, ht_v=HT_V, aperture_rad=ALPHA, shells=shells
    )
    return DiscGeometry(
        aperture_rad=ALPHA,
        ht_v=HT_V,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=margin_px * PIXEL_RAD,
    )


def test_the_three_shells_are_where_mos2_puts_them() -> None:
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=3
    )
    assert len(orders) == 18 and len(labels) == 18
    lam = wavelength_m(HT_V)
    radii = sorted({round(lam * math.hypot(*g) * 1e3, 3) for g in orders})
    # {100} at 15.26 mrad and {110} at 26.43 mrad. {200} is
    # the third shell at twice the first. All three are computed from `a`, not
    # quoted: d({100}) = a*sqrt(3)/2 and d({110}) = a/2.
    assert radii == pytest.approx([15.257, 26.426, 30.514], abs=0.01)
    # ...and the labels are Miller indices on the hexagonal basis, so a shell
    # is a value of h^2 - hk + k^2.
    shells = sorted({h * h - h * k + k * k for h, k in labels})
    assert shells == [1, 3, 4]
    assert all(
        count == 6
        for count in [sum(1 for h, k in labels if h * h - h * k + k * k == s) for s in shells]
    )


def test_no_order_is_kept_whose_disc_does_not_overlap_the_direct_one() -> None:
    # Two discs of radius alpha overlap while their separation is under 2*alpha,
    # so that is the whole selection rule and `shells` can only ask for less.
    orders, _labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=99
    )
    lam = wavelength_m(HT_V)
    assert orders  # the rule keeps a set, it does not empty it
    assert max(lam * math.hypot(*g) for g in orders) < 2.0 * ALPHA
    # At 30 mrad that is seven shells and 54 orders. DESIGN section 3.19 table 8
    # records why only three of them ship.
    assert len(orders) == 54


def test_the_overlap_rule_is_the_only_cap_even_on_a_lattice_that_needs_more_indices() -> None:
    # The search range over (h, k) has to be DERIVED, and from the hexagonal
    # basis's own packing: |h b1 + k b2| = g1 sqrt(h^2 - hk + k^2), and
    # sqrt(h^2 - hk + k^2) >= (sqrt3 / 2) max(|h|, |k|) with EQUALITY at k = 2h.
    # So for r = 2*alpha / (lam g1) the bound is ceil(2r / sqrt3), and anything
    # slacker truncates silently: a fixed +-8 loses orders from a 10 A cell, and
    # r + 1 -- which forgets the sqrt3/2 -- is right at MoS2 (r = 3.93) and
    # keeps 788 of 804 orders at 12 A and 2128 of 2244 at 20 A.
    lam = wavelength_m(HT_V)

    def brute_force(a_m: float) -> set[tuple[int, int]]:
        """Every (h, k) whose disc overlaps, from a sweep eight indices wider."""
        g1 = 2.0 / (math.sqrt(3.0) * a_m)
        b1 = (g1 * math.cos(-math.pi / 6.0), g1 * math.sin(-math.pi / 6.0))
        b2 = (g1 * math.cos(math.pi / 2.0), g1 * math.sin(math.pi / 2.0))
        wide = math.ceil(2.0 * (2.0 * ALPHA) / (math.sqrt(3.0) * lam * g1)) + 8
        return {
            (h, k)
            for h in range(-wide, wide + 1)
            for k in range(-wide, wide + 1)
            if (h, k) != (0, 0)
            and lam * math.hypot(h * b1[0] + k * b2[0], h * b1[1] + k * b2[1]) < 2.0 * ALPHA
        }

    # `shells` is a SEPARATE cap and would confound this, so it is set past the
    # number of distinct shells each set has (52, 71 and 179 respectively) and
    # only the overlap rule is left deciding.
    for a_m, count, max_index in ((10.0e-10, 558, 14), (12.0e-10, 804, 17), (20.0e-10, 2244, 28)):
        orders, labels = hexagonal_orders(
            a_m, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=1000
        )
        assert max(lam * math.hypot(*g) for g in orders) < 2.0 * ALPHA
        assert set(labels) == brute_force(a_m), a_m
        assert len(orders) == count
        assert max(max(abs(h), abs(k)) for h, k in labels) == max_index

    # And `shells` really is the other cap: 20 A has 179 distinct shells, so
    # asking for 99 of them returns a strict subset and says nothing about the
    # index bound.
    capped, _ = hexagonal_orders(
        20.0e-10, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=99
    )
    assert len(capped) == 1158


def test_the_azimuth_turns_the_whole_set_and_nothing_else() -> None:
    plain, _ = hexagonal_orders(A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=3)
    turned, _ = hexagonal_orders(
        A_MOS2_M, azimuth_rad=math.radians(17.0), ht_v=HT_V, aperture_rad=ALPHA, shells=3
    )
    lam = wavelength_m(HT_V)
    assert sorted(round(lam * math.hypot(*g), 9) for g in plain) == pytest.approx(
        sorted(round(lam * math.hypot(*g), 9) for g in turned)
    )
    # 60 degrees is the set's own symmetry, so it maps the set onto itself:
    # every turned vector lands on a plain one, well inside a milliradian of
    # scattering angle (the set's own spacing is 15 mrad).
    sixty, _ = hexagonal_orders(
        A_MOS2_M, azimuth_rad=math.radians(60.0), ht_v=HT_V, aperture_rad=ALPHA, shells=3
    )
    for g in sixty:
        nearest = min(math.hypot(g[0] - q[0], g[1] - q[1]) for q in plain)
        assert lam * nearest < 1e-6  # radians; 15000x under the set's spacing


def test_a_geometry_refuses_what_it_cannot_place() -> None:
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=1
    )
    # 512 px at the Flucam's pitch reaches 50 mrad, which holds a 30 mrad disc.
    shape = (512, 512)
    with pytest.raises(ValueError, match="aperture_rad"):
        DiscGeometry(0.0, HT_V, (PIXEL_RAD, PIXEL_RAD), shape, orders, labels)
    with pytest.raises(ValueError, match="one label per order"):
        DiscGeometry(ALPHA, HT_V, (PIXEL_RAD, PIXEL_RAD), shape, orders, labels[:2])
    with pytest.raises(ValueError, match="angular pixel"):
        DiscGeometry(ALPHA, HT_V, (0.0, PIXEL_RAD), shape, orders, labels)
    with pytest.raises(ValueError, match="edge_margin_rad"):
        DiscGeometry(
            ALPHA,
            HT_V,
            (PIXEL_RAD, PIXEL_RAD),
            shape,
            orders,
            labels,
            edge_margin_rad=ALPHA,
        )
    # A frame that does not reach the aperture would make `direct_mask` the
    # WHOLE FRAME -- 4096 of 4096 pixels at 64 px -- and every area computed
    # from it a statement about a circle nobody imaged. Refused by name.
    with pytest.raises(ValueError, match="does not hold the direct disc"):
        DiscGeometry(ALPHA, HT_V, (PIXEL_RAD, PIXEL_RAD), (64, 64), orders, labels)
    # And an order past 2*alpha has no lune: an empty mask here, an all-zero
    # pair of design columns in the fit, and a rank-deficient solve reported as
    # a measurement. {100} is 15.26 mrad, so a 7 mrad aperture cannot reach it.
    with pytest.raises(ValueError, match="it has no lune"):
        DiscGeometry(7e-3, HT_V, (PIXEL_RAD, PIXEL_RAD), shape, orders, labels)
    # And a geometry cannot be built without naming its orders at all. The
    # labels are the KEYS of everything this class returns, so a default would
    # have to invent (h, k) pairs that name no reflection -- and every pair but
    # (0, 0) IS a reflection somewhere, so no invented pair is safe.
    # `hexagonal_orders` returns the vectors and their labels together.
    with pytest.raises(TypeError, match="order_labels"):
        DiscGeometry(ALPHA, HT_V, (PIXEL_RAD, PIXEL_RAD), shape, orders)  # type: ignore[call-arg]


def test_an_order_is_refused_at_the_radius_the_masks_are_actually_cut_at() -> None:
    # The edge margin trims BOTH discs, so the angle at which two of them stop
    # overlapping is 2*inner_radius_rad and not 2*alpha. Measured: the seven
    # shells that overlap a bare 30 mrad aperture run out to 55.015 mrad, and a
    # 20-pixel margin cuts every disc to 26.094 mrad -- 52.188 mrad between
    # centres -- so eighteen of the fifty-four have no lune left. Compared
    # against 2*alpha = 60 mrad this geometry constructs without a word and
    # hands the fit eighteen all-zero pairs of design columns.
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=99
    )
    assert len(orders) == 54
    with pytest.raises(ValueError, match="it has no lune"):
        DiscGeometry(
            ALPHA,
            HT_V,
            (PIXEL_RAD, PIXEL_RAD),
            (1024, 1024),
            orders,
            labels,
            edge_margin_rad=20 * PIXEL_RAD,
        )
    # ...and with no margin the same set is legal and every lune non-empty,
    # which is what says the refusal is about the margin and not the shells.
    bare = DiscGeometry(ALPHA, HT_V, (PIXEL_RAD, PIXEL_RAD), (1024, 1024), orders, labels)
    assert all(mask.any() for mask in bare.lune_masks().values())


def test_the_direct_disc_has_the_area_a_circle_has() -> None:
    geometry = _geometry(margin_px=0)
    counted = int(geometry.direct_mask().sum()) * PIXEL_RAD**2
    assert counted == pytest.approx(math.pi * ALPHA**2, rel=0.01)
    # An edge margin shrinks it by exactly the radius it removes.
    trimmed = _geometry(margin_px=8)
    inner = ALPHA - 8 * PIXEL_RAD
    assert int(trimmed.direct_mask().sum()) * PIXEL_RAD**2 == pytest.approx(
        math.pi * inner**2, rel=0.01
    )


def test_every_lune_has_the_area_and_the_place_two_overlapping_circles_have() -> None:
    geometry = _geometry(margin_px=0)
    lam = geometry.wavelength_m
    masks = geometry.lune_masks()
    wx, wy = geometry.angles()
    assert set(masks) == set(geometry.order_labels)
    for label, g in zip(geometry.order_labels, geometry.orders_inv_m):
        d = lam * math.hypot(*g)
        r = ALPHA
        # WHERE, and not only how big. The lens of two equal circles is
        # symmetric about the midpoint of their centres, so its centroid is at
        # w_g / 2 -- the one statement that distinguishes the +g lune from the
        # -g one. Area cannot: the lens is centrosymmetric, so |+w_g| and
        # |-w_g| give the same number, and a lune placed on the wrong side of
        # the disc would pass every other assertion in this file.
        tx, ty = lam * g[0], lam * g[1]
        centroid = (float(wx[masks[label]].mean()), float(wy[masks[label]].mean()))
        # Measured: the worst of the eighteen sits 0.005 mrad from w_g / 2, and
        # 0.02 mrad is 4x that. The nearest wrong answer is -w_g / 2, which is
        # 15 to 31 mrad away.
        assert centroid == pytest.approx((tx / 2.0, ty / 2.0), abs=0.02e-3), label
        # The circle-circle lens: 2 r^2 acos(d/2r) - (d/2) sqrt(4r^2 - d^2).
        analytic = 2.0 * r * r * math.acos(d / (2.0 * r)) - (d / 2.0) * math.sqrt(
            4.0 * r * r - d * d
        )
        counted = int(masks[label].sum()) * PIXEL_RAD**2
        assert counted == pytest.approx(analytic, rel=0.02), label
    # Eighteen orders and an 8 px margin leave the mean lune covering 0.481 of
    # the direct disc (DESIGN section 3.19 table 3 records this).
    assert _geometry(margin_px=8).overlap_fraction() == pytest.approx(0.481, abs=0.01)


def test_pure_defocus_makes_the_overlap_phase_a_plane_wave() -> None:
    # chi is QUADRATIC in w for C1 and A1, and Q(w) - Q(w - wg) is therefore
    # LINEAR in w: the fringe in each lune is a plane wave whose wavevector is
    # what carries C1 and A1. Asserted against the closed form, not sampled.
    c1 = 3e-9
    geometry = _geometry(margin_px=8)
    lam = geometry.wavelength_m
    phase = overlap_phase(geometry, Aberrations(c1_m=c1))
    wx, wy = geometry.angles()
    for label, g in zip(geometry.order_labels, geometry.orders_inv_m):
        wg = (lam * g[0], lam * g[1])
        expected = (2.0 * math.pi * c1 / lam) * (wx * wg[0] + wy * wg[1]) - (math.pi * c1 / lam) * (
            wg[0] ** 2 + wg[1] ** 2
        )
        inside = np.isfinite(phase[label])
        assert inside.any()
        assert phase[label][inside] == pytest.approx(expected[inside], abs=1e-9)


def test_no_aberration_is_no_phase_and_no_overlap_is_no_number() -> None:
    geometry = _geometry(margin_px=8)
    phase = overlap_phase(geometry, Aberrations())
    for label in geometry.order_labels:
        values = phase[label]
        inside = np.isfinite(values)
        # At zero aberration every lune's fringe is a CONSTANT (exactly zero),
        # which is why one pattern at focus carries nothing: the cos column
        # becomes the lune's own indicator and the design matrix loses rank.
        assert np.allclose(values[inside], 0.0)
        # And outside the overlap there is no phase difference to report, so
        # the array says NaN rather than a number nobody may use.
        assert not np.isfinite(values[~inside]).any()
        assert inside.sum() == int(geometry.lune_masks()[label].sum())


def test_the_odd_terms_enter_the_lune_with_the_sign_chi_gives_them() -> None:
    # The defocus test above asserts the ARITHMETIC of chi's even part; the
    # Friedel test below asserts only that the odd part is LARGE. Between them
    # a sign flip on B2 and A2 -- chi(w) - chi(wg - w) instead of
    # chi(w) - chi(w - wg) -- leaves the even part untouched, moves the phase by
    # up to 3.9 rad and passes both. So the odd terms get the same closed-form
    # treatment C1 gets, written out from the CEOS series in
    # `autoacem_optics/aberrations.py` rather than called from it.
    geometry = _geometry(margin_px=8)
    lam = geometry.wavelength_m
    wx, wy = geometry.angles()
    b2 = complex(40e-9, -15e-9)
    a2 = complex(50e-9, 30e-9)

    def chi_b2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # chi = (2 pi / lam) Re[B2 w^2 conj(w)] = (2 pi / lam) |w|^2 (B2x x - B2y y).
        return (2.0 * math.pi / lam) * (x * x + y * y) * (b2.real * x - b2.imag * y)

    def chi_a2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # chi = (2 pi / 3 lam) Re[A2 conj(w)^3]
        #     = (2 pi / 3 lam) [A2x (x^3 - 3 x y^2) - A2y (y^3 - 3 x^2 y)].
        return (2.0 * math.pi / (3.0 * lam)) * (
            a2.real * (x**3 - 3.0 * x * y**2) - a2.imag * (y**3 - 3.0 * x**2 * y)
        )

    # First: these ARE chi's odd terms, checked against the module that owns the
    # convention, so a sign written wrong here would be caught here.
    assert chi_b2(wx, wy) == pytest.approx(chi(wx, wy, Aberrations(b2_m=b2), lam), abs=1e-9)
    assert chi_a2(wx, wy) == pytest.approx(chi(wx, wy, Aberrations(a2_m=a2), lam), abs=1e-9)

    # Then: the lune carries their difference, term for term and sign for sign.
    for ab, closed in ((Aberrations(b2_m=b2), chi_b2), (Aberrations(a2_m=a2), chi_a2)):
        phase = overlap_phase(geometry, ab)
        for label, angle in zip(geometry.order_labels, geometry.order_angles_rad()):
            tx, ty = angle
            expected = closed(wx, wy) - closed(wx - tx, wy - ty)
            inside = np.isfinite(phase[label])
            assert inside.any()
            # Measured: the module matches this to 9e-16 rad over a 0 to 1.56 rad
            # range, and the sign-flipped odd part misses it by 2.76 rad.
            assert phase[label][inside] == pytest.approx(expected[inside], abs=1e-9), label


def test_the_odd_terms_are_what_the_plus_and_minus_g_lunes_disagree_about() -> None:
    # B2 and A2 are the ODD terms of chi, so they break the pattern's Friedel
    # symmetry and are isolated by comparing the +g and -g lunes. Here it is,
    # as arithmetic. For an EVEN chi (C1, A1),
    # dchi_{-g}(-w) == dchi_{+g}(w); adding B2 or A2 breaks exactly that.
    geometry = _geometry(margin_px=8)
    labels = {label: index for index, label in enumerate(geometry.order_labels)}
    pairs = [
        (label, (-label[0], -label[1])) for label in labels if (-label[0], -label[1]) in labels
    ]
    assert pairs, "the shells are centrosymmetric, so every order has its mate"

    def flipped(values: np.ndarray) -> np.ndarray:
        # w -> -w on a grid whose centre is at (n-1)/2 is a reversal of both axes.
        return values[::-1, ::-1]

    even = overlap_phase(geometry, Aberrations(c1_m=2e-9, a1_m=complex(1e-9, -0.5e-9)))
    for plus, minus in pairs:
        both = np.isfinite(even[plus]) & np.isfinite(flipped(even[minus]))
        assert both.any()
        assert even[plus][both] == pytest.approx(flipped(even[minus])[both], abs=1e-9)

    odd = overlap_phase(
        geometry,
        Aberrations(c1_m=2e-9, a1_m=complex(1e-9, -0.5e-9), b2_m=40e-9, a2_m=50e-9),
    )
    broken = []
    for plus, minus in pairs:
        both = np.isfinite(odd[plus]) & np.isfinite(flipped(odd[minus]))
        broken.append(float(np.abs(odd[plus][both] - flipped(odd[minus])[both]).max()))
    # Re-measured through this module rather than inherited: the largest
    # asymmetry is 3.93 rad. The smallest is 0.24 rad, on the two orders lying along +-y,
    # where a real B2 and a real A2 have least to say -- which is why the
    # assertion is on the MAXIMUM. A lower bound at 0.5 rad, 7.9x under that
    # maximum, so this is "plainly broken" and not a threshold anybody tuned.
    assert max(broken) > 0.5
