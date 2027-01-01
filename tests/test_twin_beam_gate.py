"""One rule for whether the beam reaches the specimen (DESIGN §3.37): every path that puts the beam
on the specimen asks ``twin_states.BEAM_RULES``, so a door that stops the beam stops it everywhere
and the dose account books nothing; with the beam on, each path books as before. Also: a corrector
write with the gateway down is refused, one holder serves every reader, and a single tilt holds no
beta that a reader could not see."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters import twin_kikuchi, twin_start
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_states import BEAM_RULES, GATEWAY_REFUSED
from autoacem.config import ContaminationSpec, TwinBackendConfig, TwinContaminationConfig
from autoacem.errors import AdapterError
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import (
    BeamShift,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    ScanSettings,
    StagePosition,
)
from twin_world import centre, mid, trial_twin

LOOK = CameraSettings(camera="Flucam", exposure_s=1.0)
SCAN = ScanSettings(size_px=32, dwell_time_s=1e-6)
EXPOSURE = DiffractionSettings(camera="EMPAD", exposure_s=0.01)
FOURD = FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-3)


def _flat(**updates: object) -> TwinMicroscope:
    """The analytic twin on its flat stage: frames and parks, at its declared current (the cold
    FEG's fall, DESIGN §3.46, pinned off)."""
    values = {"seed": 1, "models": {"cold_feg": False}, **updates}
    return TwinMicroscope(TwinBackendConfig(**values), events=None)  # type: ignore[arg-type]


def _wave(**updates: object) -> TwinMicroscope:
    """A small MoS2 wave twin: diffraction exposures and 4D scans."""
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
        **updates,
    }
    twin = TwinMicroscope(TwinBackendConfig(**values), events=None)  # type: ignore[arg-type]
    twin.set_defocus(0.0)
    twin.set_field_of_view(2.0e-9)
    return twin


def _kinds(twin: TwinMicroscope) -> list[str]:
    return [event.kind for event in twin.dose_account()]


def _trip(twin: TwinMicroscope) -> None:
    twin.set_high_tension(0.0)


def _blank(twin: TwinMicroscope) -> None:
    twin.blank_beam()


def _close(twin: TwinMicroscope) -> None:
    twin.set_column_valves(False)


# -- the table ----------------------------------------------------------------------------


def test_every_kind_has_a_rule_and_the_scan_generator_s_ignore_the_blanker_where_told() -> None:
    assert set(BEAM_RULES) == {
        "frame", "park", "4d", "exposure", "look", "tem_camera", "screen", "tableau",
    }  # fmt: skip
    # A 4D scan is not among them: whether one runs with the blanker in is unmeasured.
    assert {k for k, r in BEAM_RULES.items() if r.blanker == "scan"} == {"frame", "park"}
    assert {k for k, r in BEAM_RULES.items() if r.valves == "always"} == {
        "look", "tem_camera", "screen", "tableau",
    }  # fmt: skip
    assert all(rule.record for rule in BEAM_RULES.values())
    with pytest.raises(Exception, match="no beam rule"):
        _flat()._beam_reaches_specimen("saed")


#: Each kind's answer, written out here rather than read from ``BEAM_RULES``: whether closed
#: valves stop it on every world, and whether a world whose scans ignore the blanker lights it
#: blanked. ``tableau`` is the trial gateway stand-in's rule (trial/twin_tools.py), which asks it
#: (``tests/test_trial_on_twin.py``).
EXPECTED = {
    "frame": (False, True),
    "park": (False, True),
    "4d": (False, False),
    "exposure": (False, False),
    "look": (True, False),
    "tem_camera": (True, False),
    "screen": (True, False),
    "tableau": (True, False),
}


@pytest.mark.parametrize("needs_valves", [False, True], ids=["valves-free", "needs-valves"])
@pytest.mark.parametrize("ignores", [False, True], ids=["blanker-world", "scan-world"])
def test_the_predicate_answers_each_kind_under_each_door(needs_valves, ignores) -> None:
    twin = _flat(beam_needs_valves=needs_valves, scan_ignores_blanker=ignores)
    for ht_ok in (True, False):
        twin.set_high_tension(None if ht_ok else 0.0)
        for valves_open in (True, False):
            twin.set_column_valves(valves_open)
            for blanked in (False, True):
                if blanked:
                    twin.blank_beam()
                else:
                    twin.unblank_beam()
                for kind, (valves_always, scan_lit) in EXPECTED.items():
                    valves_ok = valves_open or not (valves_always or needs_valves)
                    blanker_ok = not blanked or (scan_lit and ignores)
                    want = ht_ok and valves_ok and blanker_ok
                    state = f"{kind}: ht {ht_ok}, valves {valves_open}, blanked {blanked}"
                    assert twin._beam_reaches_specimen(kind) is want, state


# -- every path asks its own row ----------------------------------------------------------


def _deny(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path asks the predicate, by its own kind: answer each "no" and keep the kinds."""
    asked: list[str] = []

    def spy(self: TwinMicroscope, kind: str) -> bool:
        asked.append(kind)
        return False

    monkeypatch.setattr(TwinMicroscope, "_beam_reaches_specimen", spy)
    return asked


def test_the_frame_park_exposure_and_4d_paths_ask_their_own_rows(monkeypatch) -> None:
    flat, wave = _flat(), _wave()
    asked = _deny(monkeypatch)
    flat.acquire_stem_frames(SCAN, ["HAADF"])
    assert set(asked) == {"frame"} and flat.dose_account() == []
    asked.clear()
    flat.park_beam(BeamShift(x=10e-9, y=0.0), 0.5)
    flat.unpark_beam()
    assert set(asked) == {"park"} and flat.dose_ledger()["points"] == 0
    asked.clear()
    frame = wave.acquire_diffraction(EXPOSURE)
    assert set(asked) == {"exposure"} and wave.frame_truth(frame)["illumination"]["samples"] == 0
    asked.clear()
    stream = wave.acquire_4d(FOURD)
    stream.collect()
    assert set(asked) == {"4d"} and stream.record["electrons_per_pattern"] == 0.0
    assert flat.dose_account() == [] and wave.dose_account() == []


def test_the_look_its_panel_the_tem_camera_and_the_screen_ask_their_own_rows(
    window, tem, monkeypatch
) -> None:
    asked = _deny(monkeypatch)
    frame = window.acquire_camera(LOOK)
    assert set(asked) == {"look"} and window.frame_truth(frame)["lit"] is False
    asked.clear()
    panel, _ = twin_kikuchi.panel(window)
    assert set(asked) == {"look"} and panel.max() < 10
    asked.clear()
    frame = tem.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05))
    assert set(asked) == {"tem_camera"} and tem.frame_truth(frame)["lit"] is False
    asked.clear()
    assert tem.measure_screen_current() == 0.0 and set(asked) == {"screen"}
    assert window.dose_account() == [] and tem.dose_account() == []
    assert "tem_exposures" not in tem.dose_ledger()


# -- closed valves on a world that does not need them -------------------------------------


def test_where_the_world_does_not_need_the_valves_they_stop_no_scan_park_or_exposure() -> None:
    flat, wave = _flat(), _wave()  # the twin's valves start closed
    flat.acquire_stem_frames(SCAN, ["HAADF"])
    flat.park_beam(BeamShift(x=10e-9, y=0.0), 0.5)
    flat.unpark_beam()
    wave.acquire_diffraction(EXPOSURE)
    wave.acquire_4d(FOURD).collect()
    assert _kinds(flat) == ["scan", "park"] and _kinds(wave) == ["exposure", "4d"]


@pytest.mark.parametrize("mode", [OpticalMode.STEM, OpticalMode.TEM], ids=["stem", "tem"])
def test_the_screen_reads_nothing_with_the_valves_closed_on_any_world(mode) -> None:
    twin = _flat()  # no beam_needs_valves, and the valves start closed
    twin.set_optical_mode(mode)
    twin.set_screen_inserted(True)
    assert twin.measure_screen_current() == 0.0
    twin.set_column_valves(True)
    assert twin.measure_screen_current() > 0.0


def test_a_look_and_a_tem_exposure_need_the_valves_on_any_world(window, tem) -> None:
    for twin in (window, tem):
        # The trial's world without beam_needs_valves: these rows need the valves anyway.
        twin._config = twin._config.model_copy(update={"beam_needs_valves": False})
        twin.set_column_valves(False)
    look = window.acquire_camera(LOOK)
    exposure = tem.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05))
    assert window.frame_truth(look)["lit"] is False and tem.frame_truth(exposure)["lit"] is False
    # Whether the beam was on is the twin's to know, not the frames' (DESIGN §3.42).
    assert "lit" not in look.metadata.extra and "lit" not in exposure.metadata.extra
    assert window.dose_account() == [] and tem.dose_account() == []


# -- frames -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world", "door"),
    [({}, _blank), ({}, _trip), ({"beam_needs_valves": True}, _close)],
    ids=["blanked", "ht-tripped", "valves-closed"],
)
def test_a_frame_with_the_beam_stopped_books_nothing(world, door) -> None:
    twin = _flat(**world)
    if world.get("beam_needs_valves"):
        twin.set_column_valves(True)
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    assert _kinds(twin) == ["scan"]
    door(twin)
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    assert _kinds(twin) == ["scan"]


def test_a_blanked_frame_is_lit_where_scans_ignore_the_blanker() -> None:
    twin = _flat(scan_ignores_blanker=True)
    twin.blank_beam()
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    assert _kinds(twin) == ["scan"] and twin.is_beam_blanked()
    _trip(twin)  # but not with the high tension away
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    assert _kinds(twin) == ["scan"]


# -- parks --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world", "door"),
    [({}, _blank), ({}, _trip), ({"beam_needs_valves": True}, _close),
     ({"scan_ignores_blanker": True}, _trip)],
    ids=["blanked", "ht-tripped", "valves-closed", "ht-tripped-scan-world"],
)  # fmt: skip
def test_a_park_with_the_beam_stopped_is_a_dry_move(world, door) -> None:
    twin = _flat(**world)
    if world.get("beam_needs_valves"):
        twin.set_column_valves(True)
    door(twin)
    twin.park_beam(BeamShift(x=10e-9, y=0.0), 0.5)
    twin.unpark_beam()
    assert twin.dose_account() == [] and twin.dose_ledger()["points"] == 0


def test_a_park_with_the_beam_on_books_a_probe_at_rest() -> None:
    twin = _flat(beam_needs_valves=True)
    twin.set_column_valves(True)
    twin.park_beam(BeamShift(x=10e-9, y=0.0), 0.5)
    (event,) = twin.dose_account()
    assert event.kind == "park" and event.round and twin.dose_ledger()["points"] == 1
    assert event.electrons == pytest.approx(twin.current_probe_current() * 0.5 / 1.602176634e-19)


def test_a_blanked_park_burns_where_scans_ignore_the_blanker() -> None:
    """On a column whose scans ignore the blanker, a park with is_beam_blanked True burns too."""
    twin = _flat(scan_ignores_blanker=True)
    twin.blank_beam()
    twin.park_beam(BeamShift(x=10e-9, y=0.0), 0.5)
    twin.unpark_beam()
    (event,) = twin.dose_account()
    assert event.kind == "park" and twin.dose_ledger()["points"] == 1
    assert twin.is_beam_blanked()  # the park did not touch the blanker


# -- the stationary exposure --------------------------------------------------------------


def test_an_exposure_with_the_beam_stopped_books_nothing_and_reads_the_dark_frame() -> None:
    blanked, tripped = _wave(), _wave()
    blanked.blank_beam()
    _trip(tripped)
    dark = blanked.acquire_diffraction(EXPOSURE)
    also = tripped.acquire_diffraction(EXPOSURE)
    assert blanked.dose_account() == [] and tripped.dose_account() == []
    assert tripped.dose_ledger()["points"] == 0
    assert np.array_equal(dark.data, also.data)  # what a dark exposure always returned
    assert tripped.frame_truth(also)["illumination"]["samples"] == 0
    assert not also.metadata.is_beam_blanked  # the blanker reads what it read


def test_an_exposure_needs_the_valves_where_the_world_does_and_the_blanker_always() -> None:
    twin = _wave(beam_needs_valves=True, scan_ignores_blanker=True)
    twin.acquire_diffraction(EXPOSURE)  # the twin's valves start closed
    assert twin.dose_account() == []
    twin.set_column_valves(True)
    twin.blank_beam()  # an exposure is not a scan: no record lets it ignore the blanker
    twin.acquire_diffraction(EXPOSURE)
    assert twin.dose_account() == []
    twin.unblank_beam()
    twin.acquire_diffraction(EXPOSURE)
    assert _kinds(twin) == ["exposure"]


# -- the 4D scan --------------------------------------------------------------------------


def test_a_4d_scan_with_the_beam_stopped_books_nothing_and_reads_dark_patterns() -> None:
    blanked, tripped = _wave(), _wave()
    blanked.blank_beam()
    _trip(tripped)
    dark = blanked.acquire_4d(FOURD).collect()
    stream = tripped.acquire_4d(FOURD)
    also = stream.collect()
    assert blanked.dose_account() == [] and tripped.dose_account() == []
    assert all(
        np.array_equal(a.data, b.data) for a, b in zip(dark.frames, also.frames, strict=True)
    )
    assert stream.record["electrons_per_pattern"] == 0.0 and stream.record["dose_e_per_m2"] == 0.0
    assert stream.record["blanked"] is False  # the blanker reads what it read


def test_a_4d_scan_with_the_valves_closed_books_nothing() -> None:
    twin = _wave(beam_needs_valves=True)
    twin.acquire_4d(FOURD).collect()
    assert twin.dose_account() == []
    twin.set_column_valves(True)
    twin.acquire_4d(FOURD).collect()
    assert _kinds(twin) == ["4d"]


def test_a_blanked_4d_scan_stays_dark_where_scans_ignore_the_blanker() -> None:
    """Whether a 4D scan runs with the blanker in is unmeasured, so the blanker stops it."""
    plain, scan_world = _wave(), _wave(scan_ignores_blanker=True)
    plain.blank_beam()
    scan_world.blank_beam()
    want = plain.acquire_4d(FOURD).collect()
    stream = scan_world.acquire_4d(FOURD)
    got = stream.collect()
    assert scan_world.dose_account() == []
    assert all(np.array_equal(a.data, b.data) for a, b in zip(want.frames, got.frames, strict=True))
    assert stream.record["blanked"] is True and stream.record["electrons_per_pattern"] == 0.0
    assert scan_world.is_beam_blanked()


# -- the sample's own ledger, where imaging dose counts -----------------------------------


def _soiling(**updates: object) -> TwinMicroscope:
    """The wave twin with imaging dose on and a film that grows where the beam has been."""
    return _wave(
        dose_from_imaging=True,
        sample_contamination=ContaminationSpec(coverage=0.0, patch_a=4.0),
        contamination=TwinContaminationConfig(growth_a_per_e_per_a2=1e-4),
        **updates,
    )


def _scan_and_4d(twin: TwinMicroscope) -> None:
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    twin.acquire_4d(FOURD).collect()


@pytest.mark.parametrize(
    ("world", "door"),
    [({}, _trip), ({"beam_needs_valves": True}, _close)],
    ids=["ht-tripped", "valves-closed"],
)
def test_a_stopped_beam_leaves_the_sample_s_ledger_and_film_alone(world, door) -> None:
    twin = _soiling(**world)
    if world.get("beam_needs_valves"):
        twin.set_column_valves(True)
    _scan_and_4d(twin)  # the beam on: one scan each, and a film
    ledger = twin.dose_ledger()
    assert ledger["scans"] == 2 and ledger["contamination_mean_a"] > 0.0
    door(twin)
    _scan_and_4d(twin)
    assert twin.dose_ledger() == ledger


def test_a_blanked_frame_charges_the_ledger_where_scans_ignore_the_blanker_and_a_4d_does_not():
    twin = _soiling(scan_ignores_blanker=True)
    twin.blank_beam()
    twin.acquire_4d(FOURD).collect()
    assert twin.dose_ledger()["scans"] == 0 and twin.dose_ledger()["contamination_mean_a"] == 0.0
    twin.acquire_stem_frames(SCAN, ["HAADF"])
    assert twin.dose_ledger()["scans"] == 1 and twin.dose_ledger()["contamination_mean_a"] > 0.0


# -- the FluCam look and its panel --------------------------------------------------------


@pytest.fixture
def window() -> TwinMicroscope:
    """The trial's twin on the window, in STEM, the screen in, HAADF out, the beam open."""
    twin = trial_twin()
    centre(twin, *mid(twin._sample.lamella_parts()[0]["window"]))
    twin.set_screen_inserted(True)
    twin.set_detector_inserted("HAADF", False)
    twin.set_column_valves(True)
    twin.unblank_beam()
    return twin


@pytest.mark.parametrize("door", [_blank, _trip, _close], ids=["blanked", "ht-tripped", "valves-closed"])
def test_a_look_with_the_beam_stopped_is_dark_and_books_nothing(window, door) -> None:
    lit = np.asarray(window.acquire_camera(LOOK).data, dtype=float)
    assert _kinds(window) == ["look"]
    door(window)
    frame = window.acquire_camera(LOOK)
    assert _kinds(window) == ["look"]
    assert window.frame_truth(frame)["lit"] is False
    assert np.asarray(frame.data, dtype=float).max() < 400 and lit.max() > 60000
    panel, _ = twin_kikuchi.panel(window)
    assert panel.max() < 10


def test_a_look_s_panel_shows_the_disc_with_the_beam_on(window) -> None:
    panel, _ = twin_kikuchi.panel(window)
    assert panel.max() > 100


# -- the TEM camera and the screen current ------------------------------------------------


@pytest.fixture
def tem() -> TwinMicroscope:
    """The trial's twin in TEM, LM, the screen in and the valves open, over the lamella."""
    twin = trial_twin()
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_screen_inserted(True)
    twin.set_objective_lens_mode("LM")
    twin.set_magnification("LM 1150 x")
    twin.set_beam_diameter(1.5e-4)
    twin.set_column_valves(True)
    centre(twin, *mid(twin._sample.lamella_boxes[0]))
    return twin


@pytest.mark.parametrize("door", [_blank, _trip, _close], ids=["blanked", "ht-tripped", "valves-closed"])
def test_a_tem_exposure_and_the_screen_with_the_beam_stopped_book_and_read_nothing(tem, door) -> None:
    settings = CameraSettings(camera="Flucam", exposure_s=0.05)
    assert tem.measure_screen_current() > 0.0
    tem.acquire_camera(settings)
    assert _kinds(tem) == ["tem"] and tem.dose_ledger()["tem_exposures"] == 1
    door(tem)
    frame = tem.acquire_camera(settings)
    assert _kinds(tem) == ["tem"] and tem.dose_ledger()["tem_exposures"] == 1
    truth = tem.frame_truth(frame)
    assert truth["lit"] is False and truth["dose_e_per_a2"] == 0.0
    assert "dose_e_per_a2" not in frame.metadata.extra
    assert tem.measure_screen_current() == 0.0


# -- the gateway and the holder -----------------------------------------------------------


def test_a_corrector_write_with_the_gateway_down_is_refused_and_changes_nothing() -> None:
    twin = trial_twin()
    held = twin.corrector_state()
    twin.set_gateway(False)
    with pytest.raises(ConnectionRefusedError) as refused:
        twin.correct_aberration("A1", 1e-9, 0.0)
    assert refused.value.errno == GATEWAY_REFUSED[0]
    assert twin.corrector_state() == held
    assert not [w for w in twin.write_log() if w["name"] == "correct_aberration"]
    twin.set_gateway(True)
    twin.correct_aberration("A1", 1e-9, 0.0)
    assert twin.corrector_state() != held


def test_the_holder_a_door_puts_in_is_the_one_every_reader_reads() -> None:
    twin = trial_twin()  # the config's holder is a double tilt
    assert twin.get_stage().beta is not None
    twin.set_holder("SingleTilt")
    assert twin.get_stage().beta is None and twin.snapshot().stage.beta is None
    assert twin.get_stage_limits()["beta"] == (0.0, 0.0)
    assert twin.acquire_stem_frames(SCAN, ["HAADF"])[0].metadata.stage.beta is None
    twin.set_holder(None)
    assert twin.get_stage().beta is not None and twin.get_stage_limits()["beta"][1] > 0.0
    assert twin.acquire_stem_frames(SCAN, ["HAADF"])[0].metadata.stage.beta is not None


def test_a_single_tilt_put_in_holds_no_beta_that_no_reader_could_see() -> None:
    twin = trial_twin()
    start = twin_start.begin(twin, 0)  # a zone start: left tilted in beta
    assert start.stage_kind == "zone" and twin.get_stage().beta != 0.0
    tilted = twin.snapshot()
    twin.set_holder("SingleTilt")
    assert twin._drive.beta == 0.0 and twin._stage.beta == 0.0
    assert twin.door_log()[-1]["beta_was"] == pytest.approx(math.radians(start.tilt_deg[1]))
    with pytest.raises(AdapterError, match="single tilt"):
        twin.move_stage(StagePosition(beta=0.5 * math.pi / 180))
    with pytest.raises(AdapterError, match="single tilt"):
        twin.move_stage(StagePosition(beta=0.5 * math.pi / 180), relative=True)
    twin.move_stage(StagePosition(alpha=0.01, beta=0.0))  # alpha moves, and a beta of 0 is no move
    twin.restore(tilted)  # a snapshot from the double tilt: no beta to restore
    assert twin._drive.beta == 0.0 and twin.get_stage().beta is None


def test_a_start_under_a_single_tilt_lays_down_no_beta() -> None:
    twin = trial_twin()
    twin.set_holder("SingleTilt")
    start = twin_start.begin(twin, 0)
    assert start.tilt_deg[1] != 0.0 and twin._drive.beta == 0.0


def test_a_single_tilt_in_the_config_has_no_beta_in_its_limits_either() -> None:
    twin = _flat(holder="single_tilt")
    assert twin.get_stage().beta is None
    assert twin.get_stage_limits()["beta"] == (0.0, 0.0)
    twin.set_holder("DoubleTilt")  # a door's holder over the config's
    assert twin.get_stage().beta is not None and twin.get_stage_limits()["beta"][1] > 0.0
