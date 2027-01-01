"""Imaging modes: dose -> electrons per pixel -> expected electrons per channel.

Twin-free: material maps are built by hand. The checks are the ones a
low-magnification operator relies on: DF-S reads vacuum bright because the
bright-field disc lands on it, HAADF reads a hole darker than the film around
it, opaque material reads nothing, and the expected electrons scale with dose.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_scene import imaging
from autoacem_scene.types import Grid, MaterialMap, StemDetector, StemOptics, TemOptics

E = 1.602176634e-19

# Typical survey rings at 300 kV: only test geometry here.
DETECTORS = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)


def _three_regions(grid: Grid, film_nm: float = 50.0) -> MaterialMap:
    """Columns: vacuum (left third), a-C film (middle), opaque (right)."""
    a = np.zeros(grid.shape, np.float32)
    third = grid.nx // 3
    a[:, third : 2 * third] = film_nm
    opaque = np.zeros(grid.shape, np.float32)
    opaque[:, 2 * third :] = 1.0
    return MaterialMap(grid, {"a-C": a}, opaque, [])


def _stem(**kw: object) -> StemOptics:
    base: dict[str, object] = {
        "ht_v": 300e3,
        "alpha_rad": 30e-3,
        "detectors": DETECTORS,
        "current_a": 40e-12,
        "dwell_s": 1e-6,
    }
    base.update(kw)
    return StemOptics(**base)  # type: ignore[arg-type]


def test_stem_electrons_per_pixel_and_dose() -> None:
    grid = Grid(16, 16, 50e-9)
    optics = _stem(current_a=40e-12, dwell_s=2e-6)
    n0 = imaging.stem_electrons_per_pixel(optics)
    assert n0 == pytest.approx(40e-12 * 2e-6 / E, rel=1e-12)
    assert n0 == pytest.approx(499.3, rel=1e-3)  # 40 pA x 2 us
    assert imaging.stem_dose_e_per_a2(optics, grid) == pytest.approx(n0 / 500.0**2, rel=1e-12)


def test_doubling_dwell_doubles_expected_electrons() -> None:
    grid = Grid(30, 12, 40e-9)
    mm = _three_regions(grid)
    one = imaging.stem_expected(mm, _stem(dwell_s=1e-6))
    two = imaging.stem_expected(mm, _stem(dwell_s=2e-6))
    four_current = imaging.stem_expected(mm, _stem(dwell_s=1e-6, current_a=80e-12))
    for name in one:
        np.testing.assert_allclose(two[name], 2.0 * one[name], rtol=1e-6)
        np.testing.assert_allclose(four_current[name], 2.0 * one[name], rtol=1e-6)


def test_stem_dfs_reads_vacuum_bright_and_opaque_zero() -> None:
    grid = Grid(30, 8, 40e-9)
    out = imaging.stem_expected(_three_regions(grid), _stem())
    n0 = imaging.stem_electrons_per_pixel(_stem())
    vac, film, opq = out["DF-S"][:, 5], out["DF-S"][:, 15], out["DF-S"][:, 25]
    # the bright-field disc lands on DF-S: vacuum carries K = 0.886 of the beam
    assert vac[0] == pytest.approx(0.886 * n0, rel=0.01)
    assert np.all(vac > film)
    assert np.all(opq == 0.0)
    for name in ("HAADF", "BF-S"):
        assert np.all(out[name][:, 25] == 0.0)


def test_stem_haadf_hole_darker_than_film() -> None:
    grid = Grid(30, 8, 40e-9)
    out = imaging.stem_expected(_three_regions(grid, film_nm=12.0), _stem())
    hole, film = out["HAADF"][:, 5], out["HAADF"][:, 15]
    assert np.all(hole == 0.0)  # 61-200 mrad sees none of a 30 mrad disc
    assert np.all(film > 0.0)


def test_stem_efficiency_per_channel() -> None:
    grid = Grid(30, 8, 40e-9)
    mm = _three_regions(grid)
    full = imaging.stem_expected(mm, _stem())
    part = imaging.stem_expected(mm, _stem(), {"DF-S": 0.5})
    np.testing.assert_allclose(part["DF-S"], 0.5 * full["DF-S"], rtol=1e-6)
    np.testing.assert_array_equal(part["HAADF"], full["HAADF"])
    scalar = imaging.stem_expected(mm, _stem(), 0.25)
    np.testing.assert_allclose(scalar["BF-S"], 0.25 * full["BF-S"], rtol=1e-6)


def test_stem_channels_follow_detector_order() -> None:
    grid = Grid(9, 9, 40e-9)
    out = imaging.stem_expected(_three_regions(grid), _stem())
    assert list(out) == ["HAADF", "DF-S", "BF-S"]
    assert all(v.dtype == np.float32 and v.shape == grid.shape for v in out.values())


def test_stem_view_with_no_phases() -> None:
    """A view of vacuum and bars only: no table phases, still well defined."""
    grid = Grid(10, 4, 40e-9)
    opaque = np.zeros(grid.shape, np.float32)
    opaque[:, 5:] = 1.0
    out = imaging.stem_expected(MaterialMap(grid, {}, opaque, []), _stem())
    n0 = imaging.stem_electrons_per_pixel(_stem())
    assert out["DF-S"][0, 0] == pytest.approx(0.886 * n0, rel=0.01)
    assert out["DF-S"][0, 7] == 0.0


def test_table_phase_set_does_not_change_the_signal() -> None:
    """Building the table for the world's whole phase set (cache reuse) changes nothing."""
    grid = Grid(30, 6, 40e-9)
    mm = _three_regions(grid)
    own = imaging.stem_expected(mm, _stem())
    wide = imaging.stem_expected(mm, _stem(), phases=("Au", "a-C", "graphene"))
    for name in own:
        np.testing.assert_allclose(wide[name], own[name], rtol=1e-6, atol=1e-6)
    with pytest.raises(KeyError):
        imaging.stem_expected(mm, _stem(), phases=("Au",))


def test_probe_sigma_px() -> None:
    grid = Grid(8, 8, 20e-9)
    assert imaging.probe_sigma_px(_stem(probe_sigma_m=30e-9), grid) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        imaging.probe_sigma_px(_stem(probe_sigma_m=-1.0), grid)


def _tem(**kw: object) -> TemOptics:
    base: dict[str, object] = {
        "ht_v": 300e3,
        "acceptance_rad": 5e-3,
        "current_a": 1e-9,
        "exposure_s": 0.01,
        "beam_radius_m": 2e-6,
    }
    base.update(kw)
    return TemOptics(**base)  # type: ignore[arg-type]


def test_tem_dose_formula() -> None:
    optics = _tem(current_a=2e-9, exposure_s=0.1, beam_radius_m=50e-6)
    r_a = 50e-6 * 1e10
    expect = 2e-9 * 0.1 / (E * math.pi * r_a * r_a)
    assert imaging.tem_dose_e_per_a2(optics) == pytest.approx(expect, rel=1e-12)
    grid = Grid(8, 8, 100e-9)
    assert imaging.tem_electrons_per_pixel(optics, grid) == pytest.approx(expect * 1000.0**2)


def test_tem_vacuum_inside_the_disc_gets_dose_times_area_and_outside_nothing() -> None:
    grid = Grid(64, 64, 100e-9)  # 6.4 um field
    optics = _tem(beam_radius_m=2e-6, beam_edge_frac=0.05)
    mm = MaterialMap(grid, {}, np.zeros(grid.shape, np.float32), [])
    out = imaging.tem_expected(mm, optics)
    per_px = imaging.tem_electrons_per_pixel(optics, grid)
    assert out[32, 32] == pytest.approx(per_px, rel=1e-6)
    assert np.all(out[0, :] == 0.0) and np.all(out[:, 0] == 0.0)  # corners lie outside r
    # the soft edge is area-averaged: the total is the disc's dose x its area
    total = float(out.sum(dtype=np.float64))
    disc = per_px * math.pi * (2e-6 / 100e-9) ** 2
    assert total == pytest.approx(disc, rel=0.01)


def test_tem_disc_follows_its_world_centre_and_the_view_frame() -> None:
    grid = Grid(40, 40, 100e-9, center_x_m=5e-6, rotation_rad=0.7, mirror=True)
    optics = _tem(beam_radius_m=1e-6, beam_center_m=(5e-6, 0.0))
    prof = imaging.illumination_profile(grid, optics)
    assert prof[20, 20] == 1.0 and prof[0, 0] == 0.0
    off = imaging.illumination_profile(grid, _tem(beam_radius_m=1e-6, beam_center_m=(0.0, 0.0)))
    assert np.all(off == 0.0)
    flood = imaging.illumination_profile(grid, _tem(beam_radius_m=1e-3, beam_center_m=(0, 0)))
    assert np.all(flood == 1.0)


def test_tem_film_darker_than_vacuum_and_opaque_zero() -> None:
    grid = Grid(30, 6, 40e-9)
    out = imaging.tem_expected(_three_regions(grid), _tem(beam_radius_m=1e-3))
    vac, film, opq = out[:, 5], out[:, 15], out[:, 25]
    assert np.all(vac > film) and np.all(film > 0.0) and np.all(opq == 0.0)
    # a smaller contrast aperture throws more of the film's scattering away
    small = imaging.tem_expected(
        _three_regions(grid), _tem(beam_radius_m=1e-3, acceptance_rad=2e-3)
    )
    assert small[0, 15] / small[0, 5] < film[0] / vac[0]


def test_one_material_map_feeds_both_modes() -> None:
    """STEM and TEM read the same map; the film is darker than vacuum in BF-type channels."""
    grid = Grid(30, 6, 40e-9)
    mm = _three_regions(grid, film_nm=30.0)
    stem = imaging.stem_expected(mm, _stem())
    tem = imaging.tem_expected(mm, _tem(beam_radius_m=1e-3))
    assert stem["BF-S"][0, 15] < stem["BF-S"][0, 5]
    assert tem[0, 15] < tem[0, 5]
    assert stem["HAADF"][0, 15] > stem["HAADF"][0, 5]


def test_bad_optics_are_refused() -> None:
    with pytest.raises(ValueError):
        imaging.tem_dose_e_per_a2(_tem(beam_radius_m=0.0))
    with pytest.raises(ValueError):
        imaging.stem_electrons_per_pixel(_stem(current_a=-1e-12))
