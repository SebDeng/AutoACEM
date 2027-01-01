"""Where a session begins: the column as the last session left it, from a seed (DESIGN §3.39)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from autoacem.adapters import twin_release, twin_start
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, create_microscope, load_config
from autoacem.errors import AdapterError
from autoacem.instrument.microscope import VALVES_CLOSED
from autoacem.instrument.types import OpticalMode, StagePosition

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"


def _trial() -> TwinMicroscope:
    twin = create_microscope(load_config(TRIAL))
    assert isinstance(twin, TwinMicroscope)
    return twin


def test_a_seed_is_one_start_and_seeds_differ() -> None:
    twin = _trial()
    assert twin_start.draw(7, twin) == twin_start.draw(7, _trial())
    starts = {twin_start.draw(seed, twin).stage_um for seed in range(50)}
    assert len(starts) == 50


def test_every_draw_stays_inside_the_records() -> None:
    twin = _trial()
    labels = {m.label for m in twin.list_magnifications()}
    measured = twin._config.corrector.start
    kinds: dict[str, int] = {}
    modes = {"tem": 0, "stem": 0}
    for seed in range(400):
        s = twin_start.draw(seed, twin)
        kinds[s.stage_kind] = kinds.get(s.stage_kind, 0) + 1
        modes[s.mode] += 1
        x, y, z = s.stage_um
        alpha, beta = s.tilt_deg
        if s.stage_kind == "origin":
            assert max(abs(x), abs(y)) <= 3.0 and abs(z) <= 0.5 and max(abs(alpha), abs(beta)) <= 0.02
        else:
            assert math.hypot(x, y) <= 400.0 and -45.0 <= z <= 5.0
            assert max(abs(alpha), abs(beta)) <= (7.0 if s.stage_kind == "zone" else 0.1)
        assert s.magnification in labels and s.spot in (1, 2, 4, 5, 6) and s.c2 in ("150", "70", "50")
        assert 0.0 <= s.stem_focus_nm <= 382.0
        assert 36.0 <= s.probe_current_pa <= 80.0 and 19.6 <= s.haadf_gain <= 33.0
        assert (2.4 <= s.emission_ua <= 3.3) if s.flash_advised else (3.2 <= s.emission_ua <= 4.3)
        for term, (low, high) in twin_start.CORRECTOR_RELOAD.items():
            vx, vy = s.corrector_reload[term]
            assert low - 1e-15 <= math.hypot(vx, vy) <= high + 1e-15
            # the measured case's direction
            mx, my = measured[term]
            assert vx * my - vy * mx == pytest.approx(0.0, abs=1e-18 * max(1.0, abs(mx) + abs(my)))
            assert vx * mx + vy * my > 0.0
    assert set(kinds) == {"origin", "flat", "zone"} and min(kinds.values()) > 60
    assert min(modes.values()) > 120


def test_a_start_is_laid_down_off_the_clock_and_out_of_the_log() -> None:
    twin = _trial()
    start = twin_start.begin(twin, 3)
    assert twin.twin_time_s == 0.0
    assert twin.write_log() == []
    assert twin.door_log() == [{"twin_s": 0.0, "door": "begin_from", "seed": 3}]
    assert twin.start_state() == start.to_dict()


def test_the_twin_is_left_as_the_start_says() -> None:
    for seed in range(8):
        twin = _trial()
        s = twin_start.begin(twin, seed)
        stage = twin.get_stage()
        assert (stage.x, stage.y, stage.z) == pytest.approx(tuple(v * 1e-6 for v in s.stage_um))
        assert (stage.alpha, stage.beta) == pytest.approx(tuple(math.radians(v) for v in s.tilt_deg))
        assert twin.get_optical_mode() == (OpticalMode.STEM if s.mode == "stem" else OpticalMode.TEM)
        assert twin.get_projector_mode() == "imaging"
        assert twin.get_magnification().label == s.magnification
        assert twin.get_spot_size_index() == s.spot
        c2 = twin.get_aperture("C2")
        assert c2.selected == s.c2 and c2.state == "inserted"
        assert {twin.get_aperture(m).state for m in ("objective", "SA")} == {"retracted"}
        assert twin.get_column_valves() == VALVES_CLOSED
        assert twin.get_defocus() == pytest.approx(s.stem_focus_nm * 1e-9)
        assert twin.get_detector_gain("HAADF") == pytest.approx(s.haadf_gain)
        assert twin.is_beam_blanked() == s.blanked
        assert twin._config.probe_current_a == pytest.approx(s.probe_current_pa * 1e-12)
        # The gun is as far from its flash as shows the emission drawn (DESIGN §3.46), and
        # advises a flash where the start says so (an unadvised start is above the threshold).
        gun = twin.gun_reading()
        assert gun is not None and gun["emission_ua"] == pytest.approx(s.emission_ua)
        assert gun["advised"] == s.flash_advised
        # the corrector holds the day's reload state, and a reload goes back to it
        assert twin.corrector_state()["A2"] == pytest.approx(s.corrector_reload["A2"])
        twin.correct_aberration("A2", 1e-9, 0.0)
        twin.reload_alignment()
        assert twin.corrector_state()["A2"] == pytest.approx(s.corrector_reload["A2"])


def test_a_start_comes_before_the_session_not_in_it() -> None:
    twin = _trial()
    twin.move_stage(StagePosition(x=1e-6))
    with pytest.raises(AdapterError, match="before the session begins"):
        twin_start.begin(twin, 0)


def test_the_truth_names_the_world_it_was_built_as_and_the_start() -> None:
    twin = _trial()
    before = twin.provenance()
    assert before["start"] is None
    start = twin_start.begin(twin, 5)
    after = twin.provenance()
    # a start declares the day's probe current and reload state; the world is still the one built
    assert after["world"] == before["world"] == twin_release.world_fingerprint(load_config(TRIAL).backend)[:16]
    assert after["start"] == start.to_dict() and after["twin"] == before["twin"]


def test_a_twin_without_a_corrector_takes_a_start() -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    start = twin_start.begin(twin, 11)
    assert start.corrector_reload == {}
    assert twin.write_log() == [] and twin.twin_time_s == 0.0
