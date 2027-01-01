"""Recipe tests: registry, single_haadf end-to-end, autofocus convergence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import autoacem.recipes as recipes_pkg
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, ScanSettings, StagePosition
from autoacem.recipes import RECIPES
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine
from autoacem.recipes.single_haadf import SingleHaadf
from autoacem.recipes.stigmate import StigmateHillClimb


def _make_stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, Engine]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=500))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, Engine(twin, store, bus)


def _nv(img: np.ndarray) -> float:
    mean = float(img.mean())
    assert mean > 0, "no signal in rendered window"
    return float(img.var()) / mean**2


def _best_signal_position(twin: TwinMicroscope) -> StagePosition:
    """Find the stage position (on a coarse grid) with the strongest ideal signal.

    Keeps the convergence tests independent of where the seeded particle
    layout happens to put density.
    """
    settings = ScanSettings(size_px=128, dwell_time_s=5e-7)
    best_sum, best_pos = -1.0, StagePosition(x=0.0, y=0.0)
    for x in np.linspace(-8e-6, 8e-6, 5):
        for y in np.linspace(-8e-6, 8e-6, 5):
            pos = StagePosition(x=float(x), y=float(y))
            twin.move_stage(pos)
            total = float(twin.render_ideal(settings).sum())
            if total > best_sum:
                best_sum, best_pos = total, pos
    assert best_sum > 0, "twin world has no signal in any probed window"
    return best_pos


def test_registry_maps_names_to_classes() -> None:
    assert RECIPES["single_haadf"] is SingleHaadf
    assert RECIPES["autofocus_hill_climb"] is AutofocusHillClimb
    assert recipes_pkg.SingleHaadf is SingleHaadf
    assert recipes_pkg.AutofocusHillClimb is AutofocusHillClimb


def test_recipe_class_declarations() -> None:
    assert SingleHaadf.name == "single_haadf"
    assert SingleHaadf.optical_mode is OpticalMode.STEM
    assert SingleHaadf.keep_on_success == frozenset()
    assert AutofocusHillClimb.name == "autofocus_hill_climb"
    assert AutofocusHillClimb.optical_mode is OpticalMode.STEM
    assert AutofocusHillClimb.keep_on_success == frozenset({"defocus_m"})


def test_param_defaults_match_spec() -> None:
    p = SingleHaadf.Params()
    assert p.size_px == 512
    assert p.dwell_time_s == pytest.approx(1e-6)
    assert p.detector == "HAADF"
    a = AutofocusHillClimb.Params()
    assert a.detector == "HAADF"
    assert a.size_px == 256
    assert a.dwell_time_s == pytest.approx(5e-7)
    assert a.initial_step_m == pytest.approx(5e-7)
    assert a.min_step_m == pytest.approx(2e-8)
    assert a.max_iterations == 48


def test_single_haadf_produces_retrievable_archival_frame(tmp_path: Path) -> None:
    _twin, _store, engine = _make_stack(tmp_path)
    result = engine.run(SingleHaadf(), {"size_px": 64})
    assert result.succeeded is True
    assert result.recipe == "single_haadf"
    key = result.summary["key"]
    assert key.startswith("single-haadf-")
    assert result.data_keys == [key]
    assert (tmp_path / "acquisitions" / f"{key}.h5").is_file()
    # a fresh store must read the frame back from disk
    frames = DataStore(tmp_path).get_frames(key)
    assert len(frames) == 1
    frame = frames[0]
    assert frame.data.shape == (64, 64)
    assert frame.data.dtype == np.uint16
    assert frame.metadata.detector == "HAADF"
    assert result.summary["mean"] == pytest.approx(float(frame.data.mean()))
    assert result.summary["max"] == int(frame.data.max())


def test_autofocus_converges_and_keeps_defocus(tmp_path: Path) -> None:
    twin, _store, engine = _make_stack(tmp_path)
    pos = _best_signal_position(twin)
    twin.move_stage(pos)
    assert twin.get_defocus() == pytest.approx(1e-6)  # deliberately off-focus start

    result = engine.run(AutofocusHillClimb())
    assert result.succeeded is True
    summary = result.summary
    best = summary["best_defocus_m"]
    assert abs(best) < 1e-7
    assert summary["best_metric"] > 0
    assert 1 <= summary["iterations"] <= 48

    # keep_on_success leaves the tuned defocus live; everything else is restored
    assert twin.get_defocus() == pytest.approx(best)
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert twin.get_stage().x == pytest.approx(pos.x)
    assert twin.get_stage().y == pytest.approx(pos.y)
    assert twin.is_beam_blanked() is False

    assert result.data_keys[-1] == summary["key"]
    assert summary["key"].startswith("autofocus-final-")
    assert (tmp_path / "acquisitions" / f"{summary['key']}.h5").is_file()
    probe_keys = [k for k in result.data_keys if k.startswith("autofocus-probe-")]
    assert probe_keys
    assert not (tmp_path / "acquisitions" / f"{probe_keys[0]}.h5").exists()  # ephemeral

    # noise-free check that the tuned defocus really is sharper than the start
    settings = ScanSettings(size_px=256, dwell_time_s=5e-7)
    twin.set_defocus(1e-6)
    nv_start = _nv(twin.render_ideal(settings))
    twin.set_defocus(best)
    nv_best = _nv(twin.render_ideal(settings))
    assert nv_best > nv_start


def test_stigmate_class_declarations_and_defaults() -> None:
    assert RECIPES["stigmate_hill_climb"] is StigmateHillClimb
    assert StigmateHillClimb.name == "stigmate_hill_climb"
    assert StigmateHillClimb.optical_mode is OpticalMode.STEM
    assert StigmateHillClimb.keep_on_success == frozenset({"aberrations"})
    p = StigmateHillClimb.Params()
    assert p.detector == "HAADF"
    assert p.size_px == 192
    assert p.dwell_time_s == pytest.approx(4e-6)
    # Final-touch-up scale: a 100 nm default can walk A1 to -100 nm at survey
    # magnification.
    assert p.initial_step_m == pytest.approx(4e-9)
    assert p.min_step_m == pytest.approx(0.5e-9)
    assert p.max_iterations == 60


def test_stigmate_converges_and_tuned_a1_survives_restore(tmp_path: Path) -> None:
    twin, _store, engine = _make_stack(tmp_path)
    pos = _best_signal_position(twin)
    twin.move_stage(pos)
    # A realistic stigmation sequence: focused view at stigmation
    # magnification, then a deliberately mis-stigmated corrector.
    twin.set_field_of_view(5e-7)
    twin.set_defocus(0.0)
    twin.set_control_value("A1.x", 150e-9)
    twin.set_control_value("A1.y", -100e-9)
    settings = ScanSettings(size_px=192, dwell_time_s=4e-6)
    nv_seeded = _nv(twin.render_ideal(settings))

    # A coarse 180 nm capture is an explicit power-user choice now: the
    # defaults are final-touch-up scale (4 nm steps, 30 nm excursion bound).
    result = engine.run(
        StigmateHillClimb(),
        {"initial_step_m": 100e-9, "min_step_m": 5e-9, "max_excursion_m": 400e-9},
    )
    assert result.succeeded is True
    summary = result.summary
    best_x = summary["best_a1_x_m"]
    best_y = summary["best_a1_y_m"]
    assert np.hypot(best_x, best_y) < 20e-9  # from |A1| = 180 nm seeded
    assert summary["best_metric"] > 0
    assert 1 <= summary["iterations"] <= 60

    # keep_on_success={"aberrations"}: the tuned A1 survives the engine
    # restore; everything else returns to the pre-recipe state.
    assert twin.get_control_value("A1.x") == pytest.approx(best_x, abs=1e-12)
    assert twin.get_control_value("A1.y") == pytest.approx(best_y, abs=1e-12)
    assert twin.get_field_of_view() == pytest.approx(5e-7)
    assert twin.get_defocus() == pytest.approx(0.0, abs=1e-15)
    assert twin.get_stage().x == pytest.approx(pos.x)

    assert result.data_keys[-1] == summary["key"]
    assert summary["key"].startswith("stigmate-final-")
    assert (tmp_path / "acquisitions" / f"{summary['key']}.h5").is_file()
    probe_keys = [k for k in result.data_keys if k.startswith("stigmate-probe-")]
    assert probe_keys
    assert not (tmp_path / "acquisitions" / f"{probe_keys[0]}.h5").exists()  # ephemeral

    # noise-free check that the tuned A1 really is sharper than the seeded one
    nv_tuned = _nv(twin.render_ideal(settings))
    assert nv_tuned > nv_seeded
