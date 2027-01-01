import numpy as np
import pytest

from tiltrecon import NoResult, sim
from tiltrecon.change import compare as pictures
from tiltrecon.volumes import compare as volumes


def test_turn_drift_and_a_local_push_come_back():
    a, b = sim.lattice_pair(turn_deg=0.8, stretch=0.01, bump_a=0.6)
    n = pictures(a, b, 0.25, fast_axis_deg=0.0).numbers
    assert n["fitted"]
    assert n["turn_deg"] == pytest.approx(0.8, abs=0.15)
    assert n["strain"] == pytest.approx(0.01, abs=0.003)
    assert n["shift_a"] == pytest.approx([7 * 0.25, -11 * 0.25], abs=0.4)
    assert n["corr_in_particle"] > 0.9
    assert 0.15 < n["left_max_a"] < 0.6  # the fit takes up part of the 0.6 A push


@pytest.mark.parametrize("turn", [-4.0, -2.0, 2.0, 3.0, 6.0])
def test_a_larger_turn_does_not_make_the_patches_slip(turn):
    """Without the turns tried first, 4 deg here is fitted a lattice period off and correlates at 0.51."""
    a, b = sim.lattice_pair(turn_deg=turn, stretch=0.0, bump_a=0.0)
    n = pictures(a, b, 0.25, fast_axis_deg=0.0).numbers
    assert n["turn_deg"] == pytest.approx(turn, abs=0.1)
    assert n["corr_in_particle"] > 0.95 and n["left_max_a"] < 0.1


def test_without_the_fast_axis_no_turn_is_claimed():
    a, b = sim.lattice_pair()
    assert pictures(a, b, 0.25).numbers["turn_deg"] is None


def test_a_low_correlation_is_not_zero_for_another_lattice():
    """Failure mode: two particles with nothing in common but their outline are still fitted, with a
    strain no drift makes, and correlate well above zero."""
    a, _ = sim.lattice_pair(seed=7)
    b, _ = sim.lattice_pair(seed=8, spacing_a=2.04)
    n = pictures(a, b, 0.25, fast_axis_deg=0.0).numbers
    assert n["fitted"]
    assert 0.1 < n["corr_in_particle"] < 0.5
    assert n["strain"] > 0.05


def test_noise_alone_is_not_fitted():
    a, b = sim.lattice_pair()
    noise = np.random.default_rng(0).normal(size=b[0].shape)
    n = pictures(a, (noise, b[1]), 0.25, fast_axis_deg=0.0).numbers
    assert not n["fitted"] and n["turn_deg"] is None
    assert n["corr_in_particle"] < 0.2


def ellipsoid(rz, ry, rx, dz=0.0, n=80):
    z, y, x = np.indices((n, n, n)) - n / 2
    return (((z - dz) / rz) ** 2 + (y / ry) ** 2 + (x / rx) ** 2 < 1).astype(float)


def test_the_same_shape_moved_and_another_shape():
    a = ellipsoid(30, 24, 20)
    same = volumes(a, ellipsoid(30, 24, 20, dz=5.3), 0.1, 0.6)
    assert same["shift_nm"][0] == pytest.approx(-0.53, abs=0.03)
    assert same["dice"] > 0.97 and same["corr"] > 0.97
    assert same["a"]["widths_nm"] == pytest.approx([6.0, 4.8, 4.0], abs=0.3)
    other = volumes(a, ellipsoid(26, 24, 24), 0.1, 0.6)
    assert other["dice"] < 0.93
    assert other["corr"] < same["corr"] - 0.05


def test_a_width_cut_by_the_box_is_said():
    cut = volumes(*[ellipsoid(30, 24, 20)[15:-15]] * 2, 0.1, 0.6)
    assert cut["a"]["touches_box"]


def test_a_small_particle_in_a_large_box_is_refused():
    for r in (5, 11):  # 0.1 and 1.1 % of the box; the second would read a tenth too large
        speck = ellipsoid(r, r, r)
        with pytest.raises(NoResult, match="crop"):
            volumes(speck, speck, 0.1, 0.6)
