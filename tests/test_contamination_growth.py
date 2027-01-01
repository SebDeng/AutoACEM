"""Contamination grows where the beam has been, and the S-matrix is rebuilt when it must be."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AtomicSample, ContaminationMap
from autoacem.config import (
    ContaminationSpec,
    SampleSpec,
    TwinBackendConfig,
    TwinContaminationConfig,
)
from autoacem.instrument.types import (
    BeamShift,
    DiffractionSettings,
    FourDSettings,
    ScanSettings,
)
from autoacem.physics.wave.structure import (
    contaminate,
    contamination_fields,
    mos2_monolayer,
    place_contamination,
    structure_hash,
)

_CARBON_Z = 6

_ELECTRON_CHARGE_C = 1.602176634e-19
_CURRENT_A = 30e-12
_RATE = 1e-4  # angstrom of a-C per electron per square angstrom
_SCAN = ScanSettings(size_px=32, dwell_time_s=1e-5)
_FOV_M = 2e-9
# A park's crater on this cell is 8.5 to 9.6 times its own mean, against a
# ceiling of (lx * ly) / (2 pi sigma^2) = 11.0 that only a grid landing exactly
# on the park would reach. The assertions below ask for a factor of five, which
# a wash (a factor of one) cannot reach and the sampling error cannot cost.
_CRATER_OVER_WASH = 5.0


def _cell_a() -> tuple[float, float]:
    return (2 * 3.16, 2 * 3.16 * math.sqrt(3.0))


def _map(**updates: object) -> ContaminationMap:
    spec = ContaminationSpec(**{"coverage": 0.0, "patch_a": 4.0, **updates})  # type: ignore[arg-type]
    return ContaminationMap.from_spec(_cell_a(), spec)


def _twin(**updates: object) -> TwinMicroscope:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (2, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "smatrix_interpolation": 2,
        "probe_current_a": _CURRENT_A,
        "crater_radius_m": 1e-10,  # a 1 A crater, so a park's mass fits inside the cell
        "dose_from_imaging": True,
        "sample_contamination": ContaminationSpec(coverage=0.0, patch_a=4.0),
        "contamination": TwinContaminationConfig(growth_a_per_e_per_a2=_RATE),
        # The film is checked to the electron at the declared current: the cold FEG's fall
        # (DESIGN §3.46) pinned off.
        "models": {"cold_feg": False},
    }
    values.update(updates)
    twin = TwinMicroscope(TwinBackendConfig(**values))  # type: ignore[arg-type]
    twin.set_defocus(0.0)
    twin.set_field_of_view(_FOV_M)
    return twin


def _scan_dose_e_per_a2(size_px: int = 32, dwell_s: float = 1e-5, fov_m: float = _FOV_M) -> float:
    """Electrons per square angstrom one frame lays on the sample."""
    pixel_a = fov_m / size_px * 1e10
    return (_CURRENT_A / _ELECTRON_CHARGE_C) * dwell_s / (pixel_a * pixel_a)


def test_a_map_starts_from_its_spec_and_reports_its_own_thickness() -> None:
    bare = _map()
    assert bare.mean_a == 0.0 and bare.max_a == 0.0
    assert bare.shape[0] > 4 and bare.shape[1] > 3  # a 1 A pitch on a 6.3 x 10.9 A cell
    filmed = _map(coverage=0.5, thickness_a=6.0)
    assert filmed.max_a > 6.0  # thin edges, thick centres
    assert 0.0 < filmed.mean_a < 6.0  # averaged over the bare half too
    assert filmed.spec.coverage == 0.5


def test_a_rectangle_smaller_than_the_cell_grows_only_what_it_covered() -> None:
    """The whole point: a burn mark is where the beam was, not everywhere."""
    lx, ly = _cell_a()
    grid = _map()
    corners = np.array([[1.0, 2.0], [4.0, 2.0], [4.0, 6.0], [1.0, 6.0]])
    grid.deposit_rect(corners, 1000.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=50.0)
    field = grid.fields["top"]
    grown = field > 0.0
    assert grown.any() and not grown.all()
    assert np.allclose(field[grown], 1000.0 * _RATE)  # the LOCAL dose, wherever it landed
    ny, nx = field.shape
    xs = (np.arange(nx) + 0.5) * (lx / nx)
    ys = (np.arange(ny) + 0.5) * (ly / ny)
    inside = (ys[:, None] > 2.0) & (ys[:, None] < 6.0) & (xs[None, :] > 1.0) & (xs[None, :] < 4.0)
    assert np.array_equal(grown, inside)


def test_a_rectangle_larger_than_the_cell_grows_all_of_it_at_the_local_dose() -> None:
    """Folding must not multiply the dose by the number of copies it swept."""
    lx, ly = _cell_a()
    # 6.3 A of half-width is a 12.6 A side, just under the 12.64 A cell
    # diagonal, so it goes through the exact fold; 5000 takes the shortcut.
    for half in (6.3, 5000.0):
        grid = _map()
        corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
        grid.deposit_rect(corners, 1000.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=50.0)
        assert np.allclose(grid.fields["top"], 1000.0 * _RATE), half
    assert 12.6 < math.hypot(lx, ly) < 12.7  # the first half-width really is the exact path


def test_the_shortcut_reads_the_rectangles_narrow_side_not_its_bounding_box() -> None:
    """A banded live view is a band on the film, not a wash over the whole cell.

    ``ScanRegion(top=0.49, height=0.02)`` at a 100 nm field on the shipped
    8 x 5 supercell spans 39.6 periods along the fast axis and 0.73 across it.
    A shortcut that fired on the bounding box would see the 39.6 and grow
    100 % of the cell; the beam touched 73 % of it.
    """
    cell = (8 * 3.16, 5 * 3.16 * math.sqrt(3.0))
    grid = ContaminationMap.from_spec(cell, ContaminationSpec(coverage=0.0, patch_a=4.0))
    fov_a = 1000.0  # 100 nm
    y0 = -fov_a / 2 + 0.49 * fov_a
    y1 = -fov_a / 2 + 0.51 * fov_a
    band = np.array([[-fov_a / 2, y0], [fov_a / 2, y0], [fov_a / 2, y1], [-fov_a / 2, y1]])
    grid.deposit_rect(band, 1000.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=50.0)
    field = grid.fields["top"]
    grown = field > 0.0
    assert 0.70 < grown.mean() < 0.78  # 20 of 27 rows; the continuous answer is 0.7308
    assert np.allclose(field[grown], 1000.0 * _RATE)  # still the LOCAL dose
    # Exactly the rows whose y has an image inside the band, and every column.
    ny, nx = field.shape
    ys = (np.arange(ny) + 0.5) * (cell[1] / ny)
    folded = np.mod(ys - y0, cell[1])
    expected = (folded <= (y1 - y0))[:, None] & np.ones((1, nx), dtype=bool)
    assert np.array_equal(grown, expected)
    # And the full square at the same field still covers everything, cheaply.
    square = _map()
    wide = np.array([[-500.0, -500.0], [500.0, -500.0], [500.0, 500.0], [-500.0, 500.0]])
    square.deposit_rect(wide, 1000.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=50.0)
    assert np.allclose(square.fields["top"], 1000.0 * _RATE)


def test_a_turned_rectangle_is_rasterised_and_not_replaced_by_its_bounding_box() -> None:
    grid = _map()
    side = 3.0
    centre = np.array([3.0, 5.0])
    turned = np.array(
        [
            centre + side * np.array([math.cos(t), math.sin(t)])
            for t in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
        ]
    )
    grid.deposit_rect(turned, 1000.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=50.0)
    field = grid.fields["top"]
    ny, nx = field.shape
    lx, ly = _cell_a()
    xs = (np.arange(nx) + 0.5) * (lx / nx)
    ys = (np.arange(ny) + 0.5) * (ly / ny)
    # A corner of the bounding box is outside the turned square, and stays bare.
    corner_y = int(np.argmin(np.abs(ys - (5.0 - side * 0.95))))
    corner_x = int(np.argmin(np.abs(xs - (3.0 - side * 0.95))))
    assert field[corner_y, corner_x] == 0.0
    assert field.max() == pytest.approx(1000.0 * _RATE)


def test_a_park_deposits_a_crater_carrying_exactly_the_electrons_it_was_given() -> None:
    lx, ly = _cell_a()
    grid = _map()
    electrons = 1.0e6
    grid.deposit_point(
        lx / 2.0,
        ly / 2.0,
        electrons,
        sigma_a=1.0,
        rate_a_per_e_per_a2=_RATE,
        max_thickness_a=1e9,
    )
    field = grid.fields["top"]
    # A crater, not a wash: the centre is far above the mean.
    assert field.max() > _CRATER_OVER_WASH * field.mean()
    # And its integral is the dose it was handed, to the sampling error of a
    # Gaussian resolved at one sigma per pixel.
    ny, nx = field.shape
    integrated = float(field.sum()) * (lx / nx) * (ly / ny) / _RATE
    assert integrated == pytest.approx(electrons, rel=1e-4)


def test_a_park_is_folded_into_the_cell_before_it_is_deposited() -> None:
    """A park two periods away is the same park: the cell is all there is."""
    lx, ly = _cell_a()
    here, away = _map(), _map()
    for grid, (x, y) in ((here, (2.0, 3.0)), (away, (2.0 + 2 * lx, 3.0 - ly))):
        grid.deposit_point(x, y, 1.0e6, sigma_a=1.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=1e9)
    assert np.allclose(away.fields["top"], here.fields["top"])
    assert here.max_a > 0.0


def test_growth_stops_at_the_cap() -> None:
    grid = _map()
    corners = np.array([[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]])
    for _ in range(5):
        grid.deposit_rect(corners, 1e5, rate_a_per_e_per_a2=_RATE, max_thickness_a=12.0)
    assert grid.max_a == pytest.approx(12.0)
    assert grid.mean_a == pytest.approx(12.0)


def test_the_default_is_no_growth_no_map_and_a_ledger_nobody_has_to_re_read() -> None:
    """Zero is the truthful answer for an unmeasured rate, and it costs nothing."""
    assert TwinContaminationConfig().growth_a_per_e_per_a2 == 0.0
    assert TwinContaminationConfig().provisional is True
    assert TwinContaminationConfig().rebuild_step_a == 0.5
    assert not TwinContaminationConfig().grows
    assert TwinBackendConfig().contamination == TwinContaminationConfig()

    twin = _twin(contamination=TwinContaminationConfig(), sample_contamination=None)
    assert isinstance(twin._sample, AtomicSample) and twin._sample.contamination is None
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    # Exactly the two keys every caller written before today compares against.
    assert twin.dose_ledger() == {"points": 0, "scans": 1}


def test_a_scan_grows_the_map_by_exactly_the_dose_it_deposited() -> None:
    twin = _twin()
    assert twin.dose_ledger()["contamination_mean_a"] == 0.0
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    step = _RATE * _scan_dose_e_per_a2()
    assert step == pytest.approx(0.47935, rel=1e-4)  # 4793 e/A^2 at 1e-4 A per e/A^2
    ledger = twin.dose_ledger()
    assert ledger["contamination_mean_a"] == pytest.approx(step, rel=1e-9)
    assert ledger["contamination_max_a"] == pytest.approx(step, rel=1e-9)
    assert ledger["scans"] == 1
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger()["contamination_mean_a"] == pytest.approx(2 * step, rel=1e-9)


def test_a_blanked_beam_grows_nothing_at_all() -> None:
    twin = _twin()
    twin.blank_beam()
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    twin.park_beam(BeamShift(), dwell_s=1e-3)
    twin.unpark_beam()
    twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert twin.dose_ledger()["contamination_mean_a"] == 0.0
    assert twin.dose_ledger()["contamination_rebuilds"] == 0
    # And imaging dose that the config has switched off grows nothing either.
    quiet = _twin(dose_from_imaging=False)
    quiet.acquire_stem_frames(_SCAN, ["HAADF"])
    assert quiet.dose_ledger()["contamination_mean_a"] == 0.0


def test_a_park_an_exposure_and_a_4d_scan_all_reach_the_map() -> None:
    """Every deposit on the ledger is a deposit on the film — all four of them."""
    lx, ly = _cell_a()
    electrons = _CURRENT_A / _ELECTRON_CHARGE_C * 1e-3
    expected = _RATE * electrons / (lx * ly)

    parked = _twin()
    parked.park_beam(BeamShift(), dwell_s=1e-3)
    parked.unpark_beam()
    assert parked.dose_ledger()["contamination_mean_a"] == pytest.approx(expected, rel=1e-4)
    # A crater, not a wash.
    assert parked.dose_ledger()["contamination_max_a"] > _CRATER_OVER_WASH * expected

    exposed = _twin()
    exposed.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert exposed.dose_ledger()["contamination_mean_a"] == pytest.approx(expected, rel=1e-4)

    scanned = _twin()
    scanned.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-5)).collect()
    assert scanned.dose_ledger()["contamination_mean_a"] == pytest.approx(
        _RATE * _scan_dose_e_per_a2(size_px=4), rel=1e-9
    )


def test_the_sample_is_re_atomised_only_when_the_map_has_moved_by_the_rebuild_step() -> None:
    """One build for a burn under the step, two for a burn over it.

    Each rebuild is a new structure and so a new S-matrix, which is seconds on
    a small cell and minutes on a large one; the policy is a threshold on the
    map's mean thickness since the last build, not a rebuild per frame. One
    frame here grows 0.47935 A, so with a 0.5 A step frames two and four cross
    it and frames one and three do not.
    """
    twin = _twin(
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE, rebuild_step_a=0.5)
    )
    counts = []
    for _ in range(4):
        twin.acquire_stem_frames(_SCAN, ["HAADF"])
        counts.append(twin.dose_ledger()["contamination_rebuilds"])
    assert counts == [0, 1, 1, 2]
    assert (twin._sample.crystal.numbers == 6).sum() > 0  # carbon really did arrive
    assert twin._sample.base_crystal is not twin._sample.crystal
    assert (twin._sample.base_crystal.numbers == 6).sum() == 0  # the lattice stays clean

    patient = _twin(
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE, rebuild_step_a=2.0)
    )
    for _ in range(4):
        patient.acquire_stem_frames(_SCAN, ["HAADF"])
    assert patient.dose_ledger()["contamination_rebuilds"] == 0  # 1.917 A, still under 2
    patient.acquire_stem_frames(_SCAN, ["HAADF"])
    assert patient.dose_ledger()["contamination_rebuilds"] == 1


def test_a_rebuilt_sample_is_darker_or_brighter_but_never_the_same_frame() -> None:
    """The film has to reach the image, or none of this was worth building."""
    twin = _twin(
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE * 20, rebuild_step_a=0.5)
    )
    before = twin.render_ideal(_SCAN, "HAADF")
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger()["contamination_rebuilds"] >= 1
    after = twin.render_ideal(_SCAN, "HAADF")
    assert not np.array_equal(before, after)
    assert after.mean() > before.mean()  # a-C scatters; it does not remove anything


def test_load_sample_puts_a_clean_flake_on_the_stage() -> None:
    twin = _twin()
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger()["contamination_mean_a"] > 0.0
    twin.load_sample(
        SampleSpec(
            kind="mos2",
            seed=42,
            repeats=(2, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            contamination=ContaminationSpec(coverage=0.0, patch_a=4.0),
        )
    )
    ledger = twin.dose_ledger()
    assert ledger == {
        "points": 0,
        "scans": 0,
        "contamination_mean_a": 0.0,
        "contamination_max_a": 0.0,
        "contamination_rebuilds": 0,
    }
    assert (twin._sample.crystal.numbers == 6).sum() == 0


# -- the crater's own arithmetic ---------------------------------------------


def test_a_wide_crater_keeps_every_electron_it_was_given() -> None:
    """The fold follows the crater; a fixed 3 x 3 would throw the tails away.

    At the config's default 5 A crater on this 6.3 x 10.9 A cell a 3 x 3 fold
    keeps 0.9146 of the dose it was handed and loses the rest without saying
    so. The image range is derived from sigma instead, and conserves the dose
    to a few parts in a hundred million from anywhere in the cell.
    """
    lx, ly = _cell_a()
    electrons = 1.0e6
    for x0, y0 in ((lx / 2, ly / 2), (0.0, 0.0), (0.25 * lx, 0.75 * ly)):
        grid = _map()
        grid.deposit_point(
            x0, y0, electrons, sigma_a=5.0, rate_a_per_e_per_a2=_RATE, max_thickness_a=1e9
        )
        field = grid.fields["top"]
        ny, nx = field.shape
        integrated = float(field.sum()) * (lx / nx) * (ly / ny) / _RATE
        assert integrated == pytest.approx(electrons, rel=1e-6), (x0, y0)
    # A 5 A crater on a 6.3 A period really is wider than one cell.
    assert 5.0 > lx / 2


def test_a_crater_below_the_field_pitch_records_its_mass_and_not_its_shape() -> None:
    """What a coarse map can and cannot say about a sub-pixel park.

    The field's pitch here is 1 A and the crater half of that, so the map
    samples one or two pixels of a Gaussian it cannot resolve: the integral
    runs a few percent either way depending on where in a pixel the park
    landed (0.963 to 1.037 over the cell), and the shape is gone. That is the
    honest limit of a thickness map, not a bug — a park that has to be
    resolved needs a finer ``patch_a``.
    """
    lx, ly = _cell_a()
    electrons = 1.0e6
    ratios = []
    for x0, y0 in ((lx / 2, ly / 2), (0.0, 0.0), (1.3, 2.7), (0.5266, 0.4976)):
        grid = _map()
        grid.deposit_point(
            x0, y0, electrons, sigma_a=0.5, rate_a_per_e_per_a2=_RATE, max_thickness_a=1e9
        )
        field = grid.fields["top"]
        ny, nx = field.shape
        ratios.append(float(field.sum()) * (lx / nx) * (ly / ny) / _RATE / electrons)
    assert all(0.95 < ratio < 1.05 for ratio in ratios), ratios
    assert max(ratios) - min(ratios) > 0.02  # and the spread IS the sampling error


def test_the_deposit_footprint_is_the_craters_until_a_site_measures_them_apart() -> None:
    lx, ly = _cell_a()
    shared = _twin()
    apart = _twin(
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE, deposit_sigma_m=4e-10)
    )
    assert TwinContaminationConfig().deposit_sigma_m is None
    for twin in (shared, apart):
        twin.park_beam(BeamShift(), dwell_s=1e-3)
        twin.unpark_beam()
    # Same electrons either way — the footprint spreads them, it does not add.
    electrons = _CURRENT_A / _ELECTRON_CHARGE_C * 1e-3
    for twin in (shared, apart):
        assert twin.dose_ledger()["contamination_mean_a"] == pytest.approx(
            _RATE * electrons / (lx * ly), rel=1e-4
        )
    # A 4 A footprint is flatter than the 1 A crater the fixture parks with.
    assert apart.dose_ledger()["contamination_max_a"] < shared.dose_ledger()["contamination_max_a"]


# -- the film thickens, it is not re-drawn ------------------------------------


def _carbons(crystal: object) -> np.ndarray:
    return crystal.positions_a[crystal.numbers == _CARBON_Z]  # type: ignore[attr-defined]


def _closest_pair_a(points: np.ndarray, cell: tuple[float, float]) -> float:
    """Smallest carbon-carbon distance, minimum image in x and y."""
    lx, ly = cell
    best = math.inf
    for index in range(len(points)):
        rest = points[index + 1 :]
        if not len(rest):
            continue
        dx = np.abs(points[index, 0] - rest[:, 0])
        dx = np.minimum(dx, lx - dx)
        dy = np.abs(points[index, 1] - rest[:, 1])
        dy = np.minimum(dy, ly - dy)
        dz = points[index, 2] - rest[:, 2]
        best = min(best, float(np.sqrt(dx * dx + dy * dy + dz * dz).min()))
    return best


def test_a_first_build_is_bit_for_bit_what_it_always_was() -> None:
    """The growth path must not have moved a single atom of a fresh film."""
    dirty = contaminate(mos2_monolayer((3, 2)), thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11)
    assert structure_hash(dirty) == "03a0beb07fedecf3"  # recorded before growth existed
    assert int((dirty.numbers == _CARBON_Z).sum()) == 49


def test_a_rebuild_thickens_the_film_and_keeps_every_atom_where_it_was() -> None:
    """The speckle IS the landmark, so it may not be re-rolled under a recipe."""
    base = mos2_monolayer((6, 4))
    cell = base.cell_a
    before_fields = contamination_fields(
        cell, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, side="top"
    )
    first = place_contamination(base, before_fields, seed=11)
    old = _carbons(first)
    assert len(old) > 100  # a film worth registering on

    after_fields = {face: field + 2.0 for face, field in before_fields.items()}
    grown = place_contamination(
        base,
        after_fields,
        seed=11,
        existing_a=old,
        previous_fields_a=before_fields,
        rebuild_index=1,
    )
    new = _carbons(grown)
    # Every carbon that was there is still there, at exactly its coordinates.
    assert np.array_equal(new[: len(old)], old)
    # And the added ones are the volume the dose added, at the film's density.
    added = len(new) - len(old)
    expected = 0.10 * 2.0 * cell[0] * cell[1]
    assert abs(added - expected) < 0.10 * expected, (added, expected)
    # The exclusion saw the old atoms as well as the new ones.
    assert _closest_pair_a(new, cell) >= 1.4 - 1e-9
    # A re-draw would have kept none of them — which is the defect this fixes.
    redrawn = _carbons(place_contamination(base, after_fields, seed=11))
    survivors = sum(
        1 for atom in old if len(redrawn) and np.linalg.norm(redrawn - atom, axis=1).min() < 0.1
    )
    assert survivors < 0.05 * len(old)


def test_a_burn_keeps_its_speckle_across_the_twins_own_rebuilds() -> None:
    twin = _twin(
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE * 20, rebuild_step_a=0.5)
    )
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger()["contamination_rebuilds"] == 1
    first = _carbons(twin._sample.crystal)
    assert len(first) > 0
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    assert twin.dose_ledger()["contamination_rebuilds"] == 2
    second = _carbons(twin._sample.crystal)
    assert len(second) > len(first)
    assert np.array_equal(second[: len(first)], first)


def test_the_pair_of_growth_arguments_is_refused_one_at_a_time() -> None:
    base = mos2_monolayer((3, 2))
    fields = contamination_fields(
        base.cell_a, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, side="top"
    )
    with pytest.raises(ValueError, match="a pair"):
        place_contamination(base, fields, seed=11, existing_a=np.zeros((0, 3)))
    with pytest.raises(ValueError, match="a pair"):
        place_contamination(base, fields, seed=11, previous_fields_a=fields)


# -- a burn is a chain, and it does not fill the disk -------------------------


def test_a_burn_chain_leaves_one_film_on_disk_beside_the_clean_lattice(tmp_path: Path) -> None:
    """127 MB an entry on the shipped cell: a hundred dead films is 12.7 GB."""
    twin = _twin(
        smatrix_cache_dir=tmp_path,
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=_RATE, rebuild_step_a=0.5),
    )

    def on_disk() -> int:
        return len(list(tmp_path.glob("*.npz")))

    twin.render_ideal(_SCAN, "HAADF")
    assert on_disk() == 1  # the clean lattice
    while twin.dose_ledger()["contamination_rebuilds"] < 2:
        twin.acquire_stem_frames(_SCAN, ["HAADF"])
    twin.render_ideal(_SCAN, "HAADF")  # the second film's S-matrix
    assert twin.dose_ledger()["contamination_rebuilds"] == 2
    assert on_disk() == 2  # the lattice and the film now on the stage, and nothing else
    assert (twin._sample.crystal.numbers == _CARBON_Z).sum() > 0
