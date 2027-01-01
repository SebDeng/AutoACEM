"""The real-space grid follows from the wavelength and the largest angle asked for."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.wave.grid import Grid, next_fast_length
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a


def test_next_fast_length_is_a_235_smooth_multiple() -> None:
    assert next_fast_length(100) == 100
    assert next_fast_length(101) == 108
    assert next_fast_length(101, multiple_of=4) == 108
    assert next_fast_length(97, multiple_of=8) == 120


def test_next_fast_length_refuses_a_multiple_no_length_can_satisfy() -> None:
    with pytest.raises(ValueError, match="2-3-5 smooth"):
        next_fast_length(10, multiple_of=7)
    with pytest.raises(ValueError, match="must be >= 1"):
        next_fast_length(10, multiple_of=0)
    with pytest.raises(ValueError, match="2-3-5 smooth"):
        Grid.for_structure(mos2_monolayer(), 80e3, 0.1, multiple_of=7)


def test_sampling_rule_dx_at_most_lambda_over_three_theta() -> None:
    c = mos2_monolayer((8, 5))
    for ht in (80e3, 200e3):
        g = Grid.for_structure(c, ht, theta_max_rad=0.200)
        limit = wavelength_a(ht) / (3.0 * 0.200)
        assert g.dx_a <= limit and g.dy_a <= limit
        assert g.theta_max_rad(ht) >= 0.200 - 1e-9
    g80 = Grid.for_structure(c, 80e3, 0.200)
    assert g80.dx_a == pytest.approx(0.0696, abs=0.003)
    assert g80.lx_a == pytest.approx(c.cell_a[0]) and g80.ly_a == pytest.approx(c.cell_a[1])


def test_multiple_of_is_honoured_for_prism_windows() -> None:
    g = Grid.for_structure(mos2_monolayer((3, 2)), 80e3, 0.200, multiple_of=4)
    assert g.nx % 4 == 0 and g.ny % 4 == 0


def test_reciprocal_grids_and_band_mask() -> None:
    g = Grid(nx=12, ny=10, lx_a=6.0, ly_a=5.0)
    assert g.dx_a == pytest.approx(0.5) and g.dy_a == pytest.approx(0.5)
    kx, ky = g.kx(np), g.ky(np)
    assert kx.shape == (12,) and ky.shape == (10,)
    assert kx[1] == pytest.approx(1.0 / 6.0) and ky[1] == pytest.approx(1.0 / 5.0)
    k2 = g.k2(np)
    assert k2.shape == (10, 12)
    assert k2[0, 0] == 0.0 and k2[0, 1] == pytest.approx(kx[1] ** 2)
    assert g.kmax_inv_a == pytest.approx((2.0 / 3.0) * 1.0)  # 2/3 of Nyquist 1/(2*0.5)
    mask = g.band_mask(np)
    assert mask.dtype == bool and mask[0, 0] and not mask[0, 6]
    assert np.array_equal(mask, k2 <= g.kmax_inv_a**2)
