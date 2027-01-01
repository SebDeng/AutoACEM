"""A lamella of any crystal down any zone (DESIGN §3.40): the trial's twin with its SrTiO3
replaced by silicon down [110], every table named as a crystal and a zone and computed on
demand. What the FluCam look shows is still read by zonewalk's own pole reader, and the atomic
columns are drawn on silicon's projected cell, dumbbells and all.

The tables here are computed coarse, into a folder of the test's own, so the module runs in
about a minute; the twin's own tables are the defaults of ``autoacem_optics.wave.tables``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import twin_kikuchi, twin_lattice
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import create_microscope, load_config
from autoacem.instrument.types import CameraSettings, StagePosition
from autoacem_optics.wave import tables

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
DEG = math.pi / 180.0
MAP = np.array([[16.0, 40.0], [40.0, -18.0]])  # the trial config's pole px per degree
LOOK = CameraSettings(camera="Flucam", exposure_s=1.0)
SI = "Si [110]"

pole = pytest.importorskip("zonewalk.pole")


@pytest.fixture(scope="module")
def coarse(tmp_path_factory):
    """Tables a few times coarser than the twin's, kept in a folder of this module's."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUTOACEM_BLOCH_TABLES", str(tmp_path_factory.mktemp("bloch")))
        mp.setattr(tables, "KIKUCHI", {**tables.KIKUCHI, "step_deg": 0.25, "n_beams": 40,
                                       "g_max": 1.3, "oversample": 1})  # fmt: skip
        mp.setattr(tables, "ROCKING", {**tables.ROCKING, "step_deg": 0.3, "n_beams": 32,
                                       "g_max": 1.3, "oversample": 1})  # fmt: skip
        mp.setattr(tables, "COLUMNS", {**tables.COLUMNS, "cells": 2,
                                       "thickness_nm": [20.0, 60.0, 140.0],
                                       "tilt_ladder_mrad": [0.0, 10.0, 25.0, 50.0]})  # fmt: skip
        tables._cached.cache_clear()
        twin_kikuchi._potential.cache_clear()
        yield
    tables._cached.cache_clear()
    twin_kikuchi._potential.cache_clear()


def _mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _centre(mic: TwinMicroscope, x: float, y: float) -> None:
    for _ in range(4):
        here, drive = mic.stage_pose(), mic.get_stage()
        tx = drive.x + (x - here.x_m) * math.cos(here.beta_rad)
        ty = drive.y + (y - here.y_m)
        mic.move_stage(StagePosition(x=tx - 3 * UM, y=ty - 3 * UM))
        mic.move_stage(StagePosition(x=tx, y=ty))
        z = mic.eucentric_z()
        mic.move_stage(StagePosition(z=z - 3 * UM))
        mic.move_stage(StagePosition(z=z))


def _tilt(mic: TwinMicroscope, alpha_deg: float, beta_deg: float) -> None:
    x, y = mic.stage_pose().x_m, mic.stage_pose().y_m
    mic.move_stage(StagePosition(alpha=alpha_deg * DEG, beta=(beta_deg - 2.0) * DEG))
    mic.move_stage(StagePosition(beta=beta_deg * DEG))
    _centre(mic, x, y)


@pytest.fixture
def silicon(coarse) -> TwinMicroscope:
    """The trial's twin with a silicon lamella cut down [110], on its window, ready to look."""
    config = load_config(TRIAL)
    lamella = config.backend.lamella.model_copy(
        update={"kikuchi_table": SI, "rocking_table": SI, "columns_table": SI}
    )
    config = config.model_copy(update={"backend": config.backend.model_copy(update={"lamella": lamella})})
    mic = create_microscope(config)
    _centre(mic, *_mid(mic._sample.lamella_parts()[0]["window"]))
    mic.set_screen_inserted(True)
    mic.set_detector_inserted("HAADF", False)
    mic.set_column_valves(True)
    mic.unblank_beam()
    return mic


def test_zonewalk_reads_silicon_s_pole_where_the_tilt_puts_it(silicon) -> None:
    _tilt(silicon, 4.5, -4.5)
    truth = silicon.zone_truth()
    reading = pole.read_look(np.asarray(silicon.acquire_camera(LOOK).data, dtype=float))
    assert reading.found and reading.bands >= 3, reading.why
    assert reading.pole_px == pytest.approx(tuple(MAP @ np.array(truth)), abs=8.0)


def test_silicon_s_star_is_not_square(silicon) -> None:
    # Down [110] the zone keeps two mirrors and a half turn, not a cubic <001>'s quarter turns.
    master = twin_kikuchi.master_of(SI, 300e3)
    assert master.about["symmetry"] == ["1", "2", "mx", "my"]
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-0.3, 0.3, 400), rng.uniform(-0.3, 0.3, 400)
    here = master.sample(x, y, 1000.0)
    assert master.sample(-x, y, 1000.0) == pytest.approx(here, abs=1e-6)
    assert float(np.abs(master.sample(-y, x, 1000.0) - here).max()) > 0.05


def test_the_columns_are_drawn_on_silicon_s_projected_cell(silicon) -> None:
    sample = silicon._sample
    _tilt(silicon, *sample.zone_tilt_deg)
    table = sample._column_table()
    a1, a2 = np.linalg.norm(table.plane_cell_a, axis=1)
    assert (a1, a2) == pytest.approx((5.431, 5.431 / math.sqrt(2.0)), rel=1e-6)
    x, y = _mid(sample.lamella_parts()[0]["window"])
    found = sample._where(x, y)
    assert found is not None
    index, s, t = found
    terms = sample._column_terms(index, float(s[0]), float(t[0]))
    assert terms
    plane = table.plane_g * 1e10
    lamella = sample.lamellae[index]
    # One cell of the pattern, in the crystal's own axes (u along x of the zone's frame).
    n = 48
    cell = table.plane_cell_a * 1e-10
    f = (np.arange(n) + 0.5) / n
    fu, fv = np.meshgrid(f, f, indexing="ij")
    u = fu * cell[0, 0] + fv * cell[1, 0]
    v = fu * cell[0, 1] + fv * cell[1, 1]
    pattern = twin_lattice.pattern_of(terms, u, v, a_m=0.0, plane_g_per_m=plane)
    shifted = twin_lattice.pattern_of(terms, u + cell[0, 0], v + cell[0, 1], a_m=0.0, plane_g_per_m=plane)
    assert shifted == pytest.approx(pattern, abs=1e-9)
    # Four atoms in silicon's projected [110] cell, as two dumbbells: four bright columns.
    padded = np.pad(pattern, 1, mode="wrap")
    centre = padded[1:-1, 1:-1]
    peak = np.ones_like(centre, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                peak &= centre > padded[1 + dx : n + 1 + dx, 1 + dy : n + 1 + dy]
    bright = peak & (centre > pattern.mean() + pattern.std())
    assert int(bright.sum()) == 4
    assert lamella.columns(s, t, 0.0, 0.0, terms, plane) is not None


def test_a_square_cell_draws_as_the_side_it_names() -> None:
    terms = [(1, 0, 0.2 + 0.1j), (1, 1, 0.05), (0, 2, -0.03j)]
    u, v = np.meshgrid(np.linspace(0, 1e-9, 7), np.linspace(0, 1e-9, 5))
    a = 0.3905e-9
    square = twin_lattice.pattern_of(terms, u, v, a_m=a, pixel_m=0.02e-9)
    same = twin_lattice.pattern_of(terms, u, v, a_m=0.0, pixel_m=0.02e-9, plane_g_per_m=np.eye(2) / a)
    assert same == pytest.approx(square, abs=1e-12)


# -- a lamella's crystal from a seed -----------------------------------------------------


def test_a_seed_draws_a_crystal_a_zone_a_turn_and_a_cut() -> None:
    from autoacem.adapters import twin_crystals
    from autoacem_optics.wave import cif

    assert twin_crystals.draw(4) == twin_crystals.draw(4)
    seen = set()
    for seed in range(60):
        d = twin_crystals.draw(seed)
        assert d.zone in [z for z, _ in twin_crystals.ZONES[d.crystal]]
        assert 0.0 <= d.turn_deg < 360.0
        assert twin_crystals.CUT_DEG[0] <= math.hypot(*d.zone_tilt_deg) <= twin_crystals.CUT_DEG[1] + 1e-3
        seen.add(d.spec)
    assert len(seen) == sum(len(twin_crystals.ZONES[name]) for name in cif.names())
    only = {twin_crystals.draw(s, ("Si",)).crystal for s in range(10)}
    assert only == {"Si"}


def _seed_for(crystal: str, zone: tuple[int, int, int]) -> int:
    from autoacem.adapters import twin_crystals

    return next(s for s in range(1000) if (twin_crystals.draw(s).crystal, twin_crystals.draw(s).zone) == (crystal, zone))


def _world(seed: int, *, draws: bool):
    from autoacem.adapters.twin_weather import still

    config = still(load_config(TRIAL))
    backend = config.backend.model_copy(update={"seed": seed, "models": {"crystal_from_seed": draws}})
    mic = create_microscope(config.model_copy(update={"backend": backend}))
    assert isinstance(mic, TwinMicroscope)
    return mic


def test_every_shipped_crystal_has_its_zones_and_its_handbook_density() -> None:
    """The cells the twin ships, the four from the scene package among them, weigh
    what the handbooks say a cubic centimetre of each does, to 1.5 %."""
    from autoacem.adapters import twin_crystals
    from autoacem_optics.wave import cif

    weight = {6: 12.011, 7: 14.007, 8: 15.999, 12: 24.305, 13: 26.982, 14: 28.086, 22: 47.867,
              31: 69.723, 38: 87.62}  # fmt: skip
    handbook = {"Al2O3": 3.987, "AlN": 3.255, "GaN": 6.15, "MgO": 3.58, "Si": 2.329, "SiC": 3.21,
                "SrTiO3": 5.12}  # fmt: skip
    assert set(cif.names()) == set(handbook) == set(twin_crystals.ZONES)
    for name in cif.names():
        cell, _ = cif.shipped(name)
        grams = sum(weight[s.z] * s.occ for s in cell.sites) / 6.02214e23
        assert grams / (cell.volume_a3 * 1e-24) == pytest.approx(handbook[name], rel=0.015), name


def test_a_world_draws_its_crystal_from_its_seed_only_when_it_says_so() -> None:
    """The model ``crystal_from_seed`` (DESIGN §3.40): off, the trial's measured lamella; on, the
    crystal, zone, turn and cut its seed draws, and the measured case keeps the shipped tables."""
    from autoacem.adapters import twin_crystals

    measured = _seed_for(*twin_crystals.MEASURED)
    plain = _world(measured, draws=False)
    assert plain.crystal_truth() is None
    assert plain._sample.kikuchi_table == "kikuchi-srtio3-001-300kv.npz"

    drawn = _world(measured, draws=True)
    assert drawn.crystal_truth() == twin_crystals.draw(measured).truth()
    assert drawn._sample.kikuchi_table == "kikuchi-srtio3-001-300kv.npz"
    assert drawn._sample.columns_table == "columns-srtio3-001-300kv-30mrad.npz"

    silicon = _world(_seed_for("Si", (1, 1, 0)), draws=True)
    assert silicon.crystal_truth()["crystal"] == "Si"
    assert silicon._sample.kikuchi_table == "Si [1 1 0]"
    # The twin is built without a table: one is computed or read the first time it is looked at.


def test_the_lamella_is_its_own_crystal_by_mass_thickness_in_tem() -> None:
    """A lamella cut from silicon images in TEM as silicon, not as the measured SrTiO3."""
    from autoacem.adapters import twin_crystals
    from autoacem.adapters.twin_lamella import crystal_phase
    from autoacem_optics.wave import cif

    sto = dict(crystal_phase("kikuchi-srtio3-001-300kv.npz").composition)
    assert sto[38] == pytest.approx(dict(twin_crystals.composition(cif.shipped("SrTiO3")[0]))[38], rel=2e-3)
    si = dict(crystal_phase("Si [110]").composition)
    assert set(si) == {14}
    assert si[14] == pytest.approx(8 / 5.431**3 * 10.0, rel=1e-9)  # atoms per Å² in a nanometre
    silicon = _world(_seed_for("Si", (1, 1, 0)), draws=True)
    xs = ys = np.linspace(-1e-6, 1e-6, 5)
    phases, _ = silicon._sample.tem_maps(xs, ys)
    assert dict(phases[0][0].composition) == si


def test_the_haadf_follows_how_strongly_the_crystal_scatters() -> None:
    from autoacem.adapters import twin_crystals
    from autoacem_optics.wave import cif

    sto = twin_crystals.haadf_power(cif.shipped("SrTiO3")[0])
    # Silicon about a third of SrTiO3 on the window, wurtzite GaN a quarter more.
    assert twin_crystals.haadf_power(cif.shipped("Si")[0]) / sto == pytest.approx(0.339, abs=0.002)
    assert twin_crystals.haadf_power(cif.shipped("GaN")[0]) / sto == pytest.approx(1.239, abs=0.002)


def test_a_drawn_twin_starts_as_far_off_its_zone_as_it_was_cut(coarse) -> None:
    from autoacem.adapters import twin_crystals

    drawn = twin_crystals.draw(4)
    assert drawn.spec == "Si [1 1 0]"
    config = load_config(TRIAL)
    backend = twin_crystals.apply(config.backend, drawn)
    assert backend.lamella.haadf_per_nm == pytest.approx(config.backend.lamella.haadf_per_nm * 0.339, rel=0.01)
    assert backend.zone_look.star_turn_deg == pytest.approx(52.0 + drawn.turn_deg)
    mic = create_microscope(config.model_copy(update={"backend": backend}))
    _centre(mic, *_mid(mic._sample.lamella_parts()[0]["window"]))
    assert math.hypot(*mic.zone_truth()) == pytest.approx(math.hypot(*drawn.zone_tilt_deg), abs=0.6)
    assert mic._sample._column_table().about["symmetry"] == ["1", "2", "mx", "my"]


def test_a_crystal_from_a_cif_counts_in_the_world_by_its_content(tmp_path) -> None:
    from importlib import resources

    from autoacem.adapters import twin_release

    shipped = resources.files("autoacem_optics.wave").joinpath("data", "crystals", "Si.cif").read_text()
    backend = load_config(TRIAL).backend

    def world(name: str) -> str:
        lamella = backend.lamella.model_copy(update={"kikuchi_table": name})
        return twin_release.world_fingerprint(backend.model_copy(update={"lamella": lamella}))

    (tmp_path / "a.cif").write_text(shipped)
    (tmp_path / "b.cif").write_text(shipped)
    (tmp_path / "c.cif").write_text(shipped.replace("0.46", "0.50"))
    assert world(f"{tmp_path / 'a.cif'} [110]") == world(f"{tmp_path / 'b.cif'} [110]")
    assert world(f"{tmp_path / 'a.cif'} [110]") != world(f"{tmp_path / 'c.cif'} [110]")
    assert world(f"{tmp_path / 'a.cif'} [110]") != world(f"{tmp_path / 'a.cif'} [001]")
    assert world("Si [110]") != world("SrTiO3 [001]")
