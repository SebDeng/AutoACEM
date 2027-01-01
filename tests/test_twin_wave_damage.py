"""MoS2's damage on the wave path (DESIGN §3.38, "What 4D and iDPC see of the damage"): the
knocked-out sulfur, the pores and the piled metal as atoms the multislice goes through, so
HAADF, the Panther's segments and a 4D scan see them from one model; and the 4D scan and the
diffraction exposure booked as the dose they are."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AtomicSample
from autoacem.adapters.twin_wave_damage import METAL_METAL_A, WaveDamage
from autoacem.analysis.dpc import dpc_from_segments
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import (
    BeamShift,
    DiffractionSettings,
    FourDSettings,
    ScanSettings,
)

A = 3.160  # MoS2's a, A
B = A * math.sqrt(3.0)
H = 1.59  # its sulfur height, A
FOV = 2.0e-9


def _wave(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (4, 3),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "smatrix_interpolation": 2,
        "smatrix_cache_dir": None,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


def _damage(**updates: object) -> tuple[WaveDamage, AtomicSample]:
    sample = AtomicSample.from_spec(_wave(**updates).sample_spec())
    return WaveDamage(sample), sample


def _none(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(x))


def _atoms(crystal) -> list[tuple[int, float, float, float]]:
    return sorted(
        (int(n), round(p[0], 3), round(p[1], 3), round(p[2], 3))
        for n, p in zip(crystal.numbers, crystal.positions_a, strict=True)
    )


# -- the atoms ------------------------------------------------------------------


def test_without_dose_the_window_is_the_crystal_as_loaded() -> None:
    damage, sample = _damage()
    damage.bring_up((0.0, 0.0), _none, 80e3)
    assert damage.crystal(sample.crystal) is sample.crystal
    assert damage.state()["knocked_out"] == 0


def test_the_sites_are_the_vacancy_models_lattice() -> None:
    damage, _ = _damage()
    # a1 = a (1, 0) and a2 = a (-1/2, sqrt(3)/2) between nearest sulfur columns
    xy = damage.column_xy_a([(0, 0), (1, 0), (0, 1), (1, 1)])
    assert np.allclose(xy[0], (0.0, B / 3.0))
    assert np.allclose(xy[1] - xy[0], (A, 0.0))
    assert np.allclose(xy[2] - xy[0], (-A / 2.0, B / 2.0))
    assert np.allclose(xy[3] - xy[0], (A / 2.0, B / 2.0))
    assert damage.sites_at(xy) == [(0, 0), (1, 0), (0, 1), (1, 1)]


def test_a_knocked_site_loses_its_exit_sulfur_and_nothing_else() -> None:
    damage, sample = _damage()
    damage.bring_up((0.0, 0.0), _none, 80e3)
    site = (0, 0)
    damage.vacancies.vacant.add(site)
    before, after = _atoms(sample.crystal), _atoms(damage.crystal(sample.crystal))
    (gone,) = [a for a in before if a not in after]
    x, y = damage.column_xy_a([site])[0]
    # the exit surface is the largest z: the kernel's slices run from the smallest
    assert gone[0] == 16 and gone[3] == pytest.approx(H)
    assert (gone[1], gone[2]) == pytest.approx((x % (4 * A), y % (3 * B)), abs=1e-3)
    assert len(after) == len(before) - 1


def test_a_pore_takes_its_cell_and_piles_metal_on_its_edge() -> None:
    damage, sample = _damage()
    damage.bring_up((0.0, 0.0), _none, 80e3)
    damage.vacancies.pores.add((0, 0))
    damage.vacancies.edge_mo[(1, 0)] = 5  # capped at two atoms
    before, after = _atoms(sample.crystal), _atoms(damage.crystal(sample.crystal))
    gone = [a for a in before if a not in after]
    added = [a for a in after if a not in before]
    assert sorted(a[0] for a in gone) == [16, 16, 42]  # its metal and both sulfur
    metal = next(a for a in gone if a[0] == 42)
    assert (metal[1], metal[2]) == pytest.approx((0.0, 0.0), abs=1e-3)  # a/sqrt(3) below its S2
    x, y = damage.column_xy_a([(1, 0)])[0] - [0.0, B / 3.0]
    assert [a[0] for a in added] == [42, 42]
    assert {(a[1], a[2]) for a in added} == {(round(x, 3), round(y, 3))}
    assert sorted(a[3] for a in added) == pytest.approx([-2 * METAL_METAL_A, -METAL_METAL_A])
    assert damage.state()["pore_cells"] == 1 and damage.state()["edge_metal"] == 2


def test_the_grown_in_vacancies_are_the_ones_the_crystal_was_built_without() -> None:
    damage, sample = _damage(vacancy_fraction=0.2)
    damage.bring_up((0.0, 0.0), _none, 80e3)
    sulfur = sample.crystal.positions_a[sample.crystal.numbers == 16, :2]
    held = {(round(x, 2), round(y, 2)) for x, y in sulfur}
    for site in damage._sites:
        x, y = damage.column_xy_a([site])[0]
        key = (round(x % (4 * A), 2), round(y % (3 * B), 2))
        assert damage.vacancies.missing(site) == (key not in held)


def test_damage_stays_where_the_dose_fell() -> None:
    damage, sample = _damage(ht_v=300e3)

    def burnt(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # 3e6 e/A^2 on a patch 1 nm across the origin, nothing elsewhere
        return np.where((np.abs(x) < 0.5e-9) & (np.abs(y) < 0.5e-9), 3e6, 0.0)

    damage.bring_up((0.0, 0.0), burnt, 300e3)
    here = damage.state()["knocked_out"]
    assert here > 0
    damage.bring_up((20e-9, 0.0), burnt, 300e3)  # a fresh place: the lattice as grown
    assert damage.state()["knocked_out"] == 0
    assert damage.crystal(sample.crystal) is sample.crystal
    damage.bring_up((0.0, 0.0), burnt, 300e3)  # back: the same damage, no more
    assert damage.state()["knocked_out"] == here


def test_wse2_and_friends_take_no_damage() -> None:
    twin = TwinMicroscope(_wave(sample="wse2"))
    assert twin.wave_damage() is None


# -- what the detectors see ---------------------------------------------------------


@pytest.fixture(scope="module")
def pair() -> tuple[TwinMicroscope, TwinMicroscope]:
    """Two twins on the same field, one with the sulfur column under the centre half knocked
    out and one as grown."""
    twins = []
    for knock in (False, True):
        twin = TwinMicroscope(_wave())
        twin.set_defocus(0.0)
        twin.set_field_of_view(FOV)
        if knock:
            twin._wave_damage.vacancies.vacant.add((0, 0))
        twins.append(twin)
    return twins[0], twins[1]


def _site_px(size: int) -> tuple[int, int]:
    """The pixel (row, column) over sulfur column (0, 0), at (0, a / sqrt(3)) with no rotation."""
    px = FOV / size
    return round((B / 3.0 * 1e-10 + FOV / 2.0) / px - 0.5), round((FOV / 2.0) / px - 0.5)


def test_haadf_sees_one_sulfur_of_the_column_gone(pair) -> None:
    grown, knocked = pair
    s = ScanSettings(size_px=64, dwell_time_s=1e-6)
    before = grown.render_ideal(s, "HAADF")
    after = knocked.render_ideal(s, "HAADF")
    assert knocked.wave_damage()["rebuilds"] == 1 and grown.wave_damage()["rebuilds"] == 0
    drop = before - after
    peak = np.unravel_index(np.argmax(drop), drop.shape)
    row, col = _site_px(64)
    assert abs(peak[0] - row) <= 1 and abs(peak[1] - col) <= 1
    # one S of two: about half the column's own signal above the lattice's floor
    column = before[row, col] - np.percentile(before, 5)
    assert 0.3 < drop[peak] / column < 0.7
    # the same state renders again without another structure
    knocked.render_ideal(s, "HAADF")
    assert knocked.wave_damage()["rebuilds"] == 1


def test_the_segments_and_their_idpc_see_it_too(pair) -> None:
    grown, knocked = pair
    s = ScanSettings(size_px=64, dwell_time_s=1e-6)
    segments = grown.list_stem_segments()
    images = []
    for twin in (grown, knocked):
        lit = {name: twin.render_ideal(s, name) for name in segments}
        images.append(
            dpc_from_segments(
                lit, twin._config.detectors, "DF-S", FOV / 64, high_pass_rad_per_m=2 * np.pi / FOV,
                rotation_rad=0.0, flip=False,
            ).idpc
        )
    change = np.abs(images[0] - images[1])
    peak = np.unravel_index(np.argmax(change), change.shape)
    row, col = _site_px(64)
    assert abs(peak[0] - row) <= 2 and abs(peak[1] - col) <= 2
    assert change.max() > 0.05 * np.ptp(images[0])


def test_a_4d_scan_sees_it_and_is_booked_as_dose() -> None:
    n = 12
    dwell = 1e-2  # 2e6 electrons a pattern: the shot noise is far below a sulfur's share
    settings = FourDSettings(camera="EMPAD", size_px=n, dwell_time_s=dwell)
    adf, twins = [], []
    for knock in (False, True):
        twin = TwinMicroscope(_wave())
        twin.set_defocus(0.0)
        twin.set_field_of_view(FOV)
        if knock:
            twin._wave_damage.vacancies.vacant.add((0, 0))
        series = twin.acquire_4d(settings).collect()
        pixel = float(np.mean(series.frames[0].metadata.extra["angular_pixel_rad"]))
        ny, nx = series.pattern_shape
        ky, kx = np.mgrid[0:ny, 0:nx]
        r = np.hypot(kx - (nx - 1) / 2.0, ky - (ny - 1) / 2.0) * pixel
        dark_field = r > 1.5 * twin._config.aperture_rad  # a virtual ADF, clear of the disc
        adf.append(np.array([f.data[dark_field].sum() for f in series.frames]).reshape(n, n))
        twins.append(twin)
    # the virtual ADF of the 4D scan loses the sulfur where the HAADF does
    drop = adf[0] - adf[1]
    row, col = _site_px(n)
    peak = np.unravel_index(np.argmax(drop), drop.shape)
    assert abs(peak[0] - row) <= 1 and abs(peak[1] - col) <= 1
    assert drop[peak] > 5.0 * np.sqrt(adf[0][peak])
    assert twins[1].wave_damage()["rebuilds"] == 1
    # and the scan is dose, as a raster is
    event = twins[0].dose_account()[-1]
    assert event.kind == "4d" and not event.round
    electrons = twins[0].current_probe_current() * dwell * n * n / 1.602176634e-19
    assert event.electrons == pytest.approx(electrons, rel=1e-6)
    assert event.width_m == pytest.approx(FOV) and event.height_m == pytest.approx(FOV)


def test_a_diffraction_exposure_is_booked_where_the_probe_rested() -> None:
    twin = TwinMicroscope(_wave())
    twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=0.01))
    (event,) = twin.dose_account()
    assert event.kind == "exposure" and event.round
    assert event.width_m == pytest.approx(twin._config.resting_probe_diameter_m)
    assert event.electrons == pytest.approx(twin.current_probe_current() * 0.01 / 1.602176634e-19)


def test_scans_knock_out_sulfur_with_dose_from_imaging() -> None:
    twin = TwinMicroscope(_wave(dose_from_imaging=True))
    twin.set_defocus(0.0)
    twin.set_field_of_view(FOV)
    # 32 x 32 at 30 ms: about 1.4e7 e/A^2, where sigma D at 80 kV (7.7 barn) is about one. At
    # 80 kV the S-matrix is a second's work; at 300 kV this test would take a minute and a half.
    twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=30e-3), ["HAADF"])
    twin.render_ideal(ScanSettings(size_px=16, dwell_time_s=1e-6), "HAADF")
    state = twin.wave_damage()
    assert state["knocked_out"] + state["pore_cells"] > 0
    assert state["rebuilds"] >= 1


def test_without_it_imaging_spares_the_atoms_and_a_park_does_not() -> None:
    # The wave path's standing rule for its damage ledger: a stationary probe always deposits,
    # imaging only with dose_from_imaging, so every wave frame taken without it is unchanged.
    twin = TwinMicroscope(_wave())
    twin.set_defocus(0.0)
    twin.set_field_of_view(FOV)
    s = ScanSettings(size_px=32, dwell_time_s=30e-3)
    clean = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), "HAADF")
    twin.acquire_stem_frames(s, ["HAADF"])
    after = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), "HAADF")
    assert twin.wave_damage()["knocked_out"] == 0 and twin.wave_damage()["rebuilds"] == 0
    assert np.array_equal(clean, after)
    # ten seconds on a 2 nm spot: about 6e6 e/A^2 on some thirty sulfur sites
    twin.park_beam(BeamShift(x=0.0, y=0.0), 10.0)
    twin.unpark_beam()
    twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), "HAADF")
    assert twin.wave_damage()["knocked_out"] + twin.wave_damage()["pore_cells"] > 0


def test_the_dose_at_points_is_the_dose_maps_own() -> None:
    from autoacem.adapters import twin_damage, twin_dose

    events = [
        twin_dose.DoseEvent(kind="scan", x_m=0.0, y_m=0.0, width_m=2e-9, height_m=1e-9,
                            round=False, electrons=1e6, at_s=0.0),
        twin_dose.DoseEvent(kind="park", x_m=0.5e-9, y_m=0.2e-9, width_m=0.6e-9, height_m=0.6e-9,
                            round=True, electrons=3e5, at_s=1.0),
    ]  # fmt: skip
    xs = np.linspace(-1.5e-9, 1.5e-9, 31)
    ys = np.linspace(-1e-9, 1e-9, 21)
    grid = twin_damage.dose_map_e_a2(events, xs, ys)
    gx, gy = np.meshgrid(xs, ys)
    assert np.array_equal(twin_damage.dose_at_points_e_a2(events, gx, gy), grid)
