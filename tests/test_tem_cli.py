"""``autoacem tem``: the command policy, the runner, the step log, frames and preflight.

Twin only: a number stays in its sub-mode, a camera length needs diffraction,
a refusal is logged ``failed`` and exits non-zero, nothing reaches the column
while the STOP flag exists, and the step log keeps its format.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.cli import _run_tem_preflight, main
from autoacem.config import (
    CetaDiffractionConfig,
    SiteConfig,
    TemSurfaceConfig,
    TwinBackendConfig,
    TwinTemConfig,
    TwinTemOpticsConfig,
    VncObserverConfig,
)
from autoacem.instrument.microscope import VALVES_CLOSED
from autoacem.instrument.types import CameraLength, Magnification
from autoacem.tem.commands import (
    COMMANDS,
    TemRefused,
    choose_camera_length,
    choose_magnification,
    command_schemas,
)
from autoacem.tem.door import Door
from autoacem.tem.journal import Journal, parse_src
from autoacem.tem.observe import (
    NullObserver,
    VncObserver,
    frame_info,
    frame_warnings,
    make_observer,
    wait_settled,
)
from autoacem.tem.preflight import column_checks, grade_estop, safety_checks
from autoacem.tem.runner import MissingProvenance, TemSession, read_state, run_action

# -- policy -----------------------------------------------------------------------


def _m(label: str, nominal: float, lens: str, sub: str) -> Magnification:
    return Magnification(label=label, nominal=nominal, lens_mode=lens, sub_mode=sub)


TABLE = [
    _m("SA 11000 x", 11000, "HM", "SA"),
    _m("SA 46000 x", 46453, "HM", "SA"),
    _m("SA 96000 x", 96000, "HM", "SA"),
    _m("Mh 52000 x", 52436, "HM", "Mh"),
    _m("Mh 480 kx", 480312, "HM", "Mh"),
]


def test_a_number_stays_in_the_current_sub_mode() -> None:
    """'mag 50000' from SA 14000x stays in SA: the nearest number, Mh 52000x, is another mode."""
    current = _m("SA 14000 x", 14039, "HM", "SA")
    target, note = choose_magnification("50000", current, TABLE)
    assert target.label == "SA 46000 x"
    assert "Mh 52000 x" in note and "exact label" in note


def test_an_exact_label_changes_sub_mode() -> None:
    current = _m("SA 14000 x", 14039, "HM", "SA")
    target, note = choose_magnification("Mh 480 kx", current, TABLE)
    assert target.label == "Mh 480 kx" and note == ""
    with pytest.raises(TemRefused, match="no magnification labelled"):
        choose_magnification("SA 50000 x", current, TABLE)


def test_the_nearest_camera_length_preset_is_chosen() -> None:
    presets = [
        CameraLength(label="D 110 mm", nominal_m=0.11),
        CameraLength(label="D 340 mm", nominal_m=0.34),
    ]
    assert choose_camera_length(300, presets).label == "D 340 mm"
    assert choose_camera_length(120, presets).label == "D 110 mm"
    with pytest.raises(TemRefused, match="no camera lengths"):
        choose_camera_length(340, [])


def test_every_command_has_a_reflectable_schema() -> None:
    schemas = command_schemas()
    assert set(schemas) == set(COMMANDS)
    assert schemas["stage-rel"]["params"]["properties"]["dx_um"]["type"] == "number"
    assert schemas["mag"]["optics"] is True and schemas["valves"]["optics"] is False
    json.dumps(schemas)  # an MCP layer will serialise these


# -- the runner, on the twin ----------------------------------------------------------


def _config(tmp_path: Path, **tem: Any) -> SiteConfig:
    return SiteConfig(
        name="twin-tem-test",
        backend=TwinBackendConfig(tem=TwinTemConfig(start_optical_mode="tem")),
        tem=TemSurfaceConfig(
            journal_root=tmp_path, stop_flag=tmp_path / "STOP", pid_dir=tmp_path / "pids", **tem
        ),
    )


@pytest.fixture
def session(tmp_path: Path):
    config = _config(tmp_path)
    s = TemSession(config, microscope=TwinMicroscope(config.backend), hard_exit=False)
    yield s
    s.close()


def _act(session: TemSession, name: str, **raw: Any):
    return run_action(session, name, raw, why="test", src=["user:test"], expect="it happens")


def test_the_valves_open_only_in_vacuum_ready_and_always_close(tmp_path: Path) -> None:
    """Start only in vacuum Ready; on a vacuum warning, close the valves first. The vacuum is
    read, never assumed (DESIGN §3.37)."""
    config = _config(tmp_path)
    config = config.model_copy(
        update={"backend": config.backend.model_copy(update={"vacuum_state": "Pumping"})}
    )
    mic = TwinMicroscope(config.backend)
    s = TemSession(config, microscope=mic, hard_exit=False)
    try:
        refused = _act(s, "valves", state="open")
        assert not refused.ok and isinstance(refused.error, TemRefused)
        assert "'Pumping', not Ready" in str(refused.error)
        assert refused.column_changed == "no" and mic.get_column_valves() == VALVES_CLOSED
        assert _act(s, "valves", state="close").ok
    finally:
        s.close()


def test_an_action_is_logged_from_the_drivers_provenance(session: TemSession) -> None:
    outcome = _act(session, "valves", state="open")
    assert outcome.ok and outcome.result == "column valves open"
    entry = session.journal.entries()[-1]
    assert entry["kind"] == "act" and entry["verdict"] == "unverified"
    assert entry["what"] == "valves open" and entry["expect"] == "it happens"
    assert entry["src"] == [{"type": "user", "ref": "test"}]
    # The vacuum read first (DESIGN §3.37), the write, the read-back.
    assert [s["kind"] for s in entry["steps"]] == ["ReadTem", "SetTem", "ReadTem"]
    assert entry["tool"] == "autoacem tem" and entry["backend"] == "twin"


def test_units_are_micrometres_in_and_metres_on_the_wire(session: TemSession) -> None:
    assert _act(session, "stage-rel", dx_um=1.5, dy_um=-2.0, dz_um=0.0).ok
    stage = session.microscope.get_stage()
    assert (stage.x, stage.y) == pytest.approx((1.5e-6, -2.0e-6))
    assert _act(session, "tilt", alpha_deg=-3.91, beta_deg=-1.3).ok
    assert math.degrees(session.microscope.get_stage().beta) == pytest.approx(-1.3)
    outcome = _act(session, "beam-shift", dx_um=5.0, dy_um=-2.0)
    assert outcome.result == "beam_shift (0.00, 0.00) -> (5.00, -2.00) um"
    assert session.microscope.get_tem_deflector("beam_shift") == pytest.approx((5e-6, -2e-6))
    outcome = _act(session, "beam-tilt", dx=0.005, dy=0.0)
    assert session.microscope.get_tem_deflector("beam_tilt") == pytest.approx((0.005, 0.0))


@pytest.mark.parametrize(
    ("name", "raw", "match"),
    [
        ("stage-rel", {"dx_um": 250.0}, "per-move cap of 200.0 um"),
        ("tilt", {"alpha_deg": 15.5}, "authorised"),
        ("beam-shift", {"dx_um": 21.0}, "per-step cap of 20 um"),
        ("image-shift", {"dy_um": 0.6}, "per-step cap of 0.5 um"),
        ("stig-cond", {"dx": 0.06}, "per-step cap of 0.05"),
        ("beam-tilt", {"dy": -0.051}, "per-step cap of 0.05"),
    ],
)
def test_the_configured_caps_refuse_before_the_wire(
    session: TemSession, name: str, raw: dict[str, Any], match: str
) -> None:
    before = session.microscope.get_tem_state()
    outcome = _act(session, name, **raw)
    assert not outcome.ok and match in outcome.result
    assert outcome.entry["verdict"] == "failed"
    after = session.microscope.get_tem_state()
    assert after.stage == before.stage and after.deflectors == before.deflectors


def test_the_caps_come_from_the_config(tmp_path: Path) -> None:
    config = _config(tmp_path, bounds={"max_stage_step_um": 5.0, "max_tilt_deg": 2.0})
    s = TemSession(config, microscope=TwinMicroscope(config.backend), hard_exit=False)
    assert not _act(s, "stage-rel", dx_um=6.0).ok
    assert not _act(s, "tilt", beta_deg=2.5).ok
    assert _act(s, "tilt", beta_deg=1.9).ok
    s.close()


def test_camera_length_is_refused_in_imaging_then_set_in_diffraction(session: TemSession) -> None:
    refused = _act(session, "camera-length", mm=340)
    assert not refused.ok and "only in diffraction" in refused.result
    assert _act(session, "projector", mode="diffraction").ok
    # With the screen out a shorter camera length could shrink the 000
    # onto the Ceta, so it changes only with the screen in.
    out = _act(session, "camera-length", mm=330)
    assert not out.ok and "screen is out" in out.result and out.column_changed == "no"
    assert _act(session, "screen", state="in").ok
    done = _act(session, "camera-length", mm=330)
    assert done.ok and done.result.startswith("camera_length = D 340 mm")


def test_acquire_saves_the_frame_and_never_takes_the_ceta_in_diffraction(
    session: TemSession,
) -> None:
    """DESIGN §3.29: the camera verb through the policy layer. SAED never goes to the
    Ceta by default; the policy refuses it before the driver is asked."""
    assert _act(session, "valves", state="open").ok
    assert _act(session, "screen", state="in").ok
    done = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8)
    assert done.ok, done.result
    assert "Flucam tem-image 128x128" in done.result
    stem = done.result.split("-> ")[1].removesuffix(".npy")
    run = session.journal.run_dir()
    assert np.load(run / f"{stem}.npy").shape == (128, 128)
    assert (run / f"{stem}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert _act(session, "projector", mode="diffraction").ok
    refused = _act(session, "acquire", camera="BM-Ceta", exposure_s=0.2)
    assert not refused.ok and "never recorded on the Ceta" in refused.result
    assert "tem.ceta_diffraction.mode: low_current" in refused.result  # who may change it
    # Read the mode, read the projector, refuse: the camera was never asked.
    assert [s["kind"] for s in session.journal.entries()[-1]["steps"]] == ["ReadTem", "ReadTem"]
    pattern = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8)
    # The column's frame claims no angular scale, and since DESIGN §3.42 neither does the twin's.
    assert pattern.ok and "tem-diffraction" in pattern.result
    assert "scale uncalibrated" in pattern.result


def _ceta_session(tmp_path: Path, current_a: float) -> TemSession:
    """A twin whose parallel beam carries ``current_a``, with the low-current rule on."""
    config = SiteConfig(
        name="twin-tem-ceta",
        backend=TwinBackendConfig(
            tem=TwinTemConfig(
                start_optical_mode="tem", optics=TwinTemOpticsConfig(beam_current_a=current_a)
            )
        ),
        tem=TemSurfaceConfig(
            journal_root=tmp_path,
            stop_flag=tmp_path / "STOP",
            pid_dir=tmp_path / "pids",
            ceta_diffraction=CetaDiffractionConfig(mode="low_current"),
        ),
    )
    twin = TwinMicroscope(config.backend, ceta_diffraction=config.tem.ceta_diffraction)
    session = TemSession(config, microscope=twin, hard_exit=False)
    for name, raw in (
        ("valves", {"state": "open"}),
        ("blank", {"state": "on"}),
        ("projector", {"mode": "diffraction"}),
    ):
        assert _act(session, name, **raw).ok
    return session


def _where(steps: list[dict[str, Any]], kind: str, **match: Any) -> int:
    return next(
        i
        for i, s in enumerate(steps)
        if s["kind"] == kind and all(s.get(k) == v for k, v in match.items())
    )


def test_a_pattern_goes_to_the_ceta_at_a_measured_low_current(tmp_path: Path) -> None:
    """With the rule on, a pattern may go to the Ceta at about 5 pA on the screen. The current is
    read with the beam on the screen; then the screen comes out, the beam opens for each exposure
    alone, and the screen goes back in."""
    assert TemSurfaceConfig().ceta_diffraction.mode == "refuse"  # off unless the site sets it
    session = _ceta_session(tmp_path, 3e-12)
    done = _act(
        session, "acquire", camera="BM-Ceta", exposure_s=0.2, binning=8, frames=2, unblank=True
    )
    assert done.ok, done.result
    assert "BM-Ceta tem-diffraction" in done.result
    steps = done.entry["steps"]
    read = _where(steps, "ReadTem", item="screen_current")
    lifted = _where(steps, "SetTem", control="screen", value=False)
    exposed = _where(steps, "AcquireCamera")
    assert steps[read - 1]["kind"] == "Blank" and steps[read - 1]["blanked"] is False
    assert read < lifted < exposed
    assert steps[-1]["kind"] == "SetTem" and steps[-1]["value"] is True  # screen back in
    mic = session.microscope
    assert mic.get_screen_position() == "inserted" and mic.is_beam_blanked()
    stem = done.result.split("-> ")[1].split(",")[0].removesuffix(".npy")
    sidecar = json.loads((session.journal.run_dir() / f"{stem}.json").read_text())
    conditions = sidecar["extra"]["conditions"]
    assert conditions["screen_current_a"] == pytest.approx(3e-12)
    assert conditions["ceta_cap_a"] == pytest.approx(5e-12)
    session.close()


def test_a_pattern_on_the_ceta_stops_above_the_cap_with_the_screen_in(tmp_path: Path) -> None:
    session = _ceta_session(tmp_path, 1e-9)
    refused = _act(session, "acquire", camera="BM-Ceta", exposure_s=0.2, binning=8, unblank=True)
    assert not refused.ok and "1000.00 pA, above the 5 pA cap" in refused.result
    assert "AcquireCamera" not in [s["kind"] for s in refused.entry["steps"]]
    mic = session.microscope
    assert mic.get_screen_position() == "inserted" and mic.is_beam_blanked()
    session.close()


@pytest.mark.parametrize(
    ("raw", "beam", "match"),
    [
        ({}, "on", "only with --unblank"),
        ({"unblank": True, "throwaway_s": 0.5}, "on", "spend dose"),
        ({"unblank": True}, "off", "the beam is open"),
    ],
)
def test_a_pattern_on_the_ceta_refuses_before_the_beam_opens(
    tmp_path: Path, raw: dict[str, Any], beam: str, match: str
) -> None:
    session = _ceta_session(tmp_path, 3e-12)
    assert _act(session, "blank", state=beam).ok
    refused = _act(session, "acquire", camera="BM-Ceta", exposure_s=0.2, binning=8, **raw)
    assert not refused.ok and match in refused.result
    assert "Blank" not in [s["kind"] for s in refused.entry["steps"]]
    assert refused.column_changed == "no"
    session.close()


@pytest.fixture
def stem_session(tmp_path: Path):
    """A twin in STEM: the probe's focus and stigmator for corrector work."""
    config = SiteConfig(
        name="twin-stem-test",
        backend=TwinBackendConfig(),
        tem=TemSurfaceConfig(
            journal_root=tmp_path, stop_flag=tmp_path / "STOP", pid_dir=tmp_path / "pids"
        ),
    )
    s = TemSession(config, microscope=TwinMicroscope(config.backend), hard_exit=False)
    yield s
    s.close()


def test_stem_focus_steps_the_objective_defocus_in_nanometres(stem_session: TemSession) -> None:
    mic = stem_session.microscope
    start = mic.get_defocus()
    done = _act(stem_session, "stem-focus", dz_nm=10.0)
    assert done.ok, done.result
    assert mic.get_defocus() == pytest.approx(start + 10e-9)
    assert done.result.startswith("defocus ") and done.result.endswith(" nm")
    over = _act(stem_session, "stem-focus", dz_nm=25.0)
    assert not over.ok and "exceeds the 20 nm cap" in over.result
    target = start * 1e9 + 50.0
    to = _act(stem_session, "stem-focus", to_nm=target)
    assert to.ok and "3 steps" in to.result
    assert mic.get_defocus() == pytest.approx(target * 1e-9, abs=1e-12)
    far = _act(stem_session, "stem-focus", to_nm=target + 150.0)
    assert not far.ok and "max_stem_focus_travel_nm" in far.result


def test_stem_stig_steps_the_condenser_stigmator_under_its_own_cap(
    stem_session: TemSession,
) -> None:
    mic = stem_session.microscope
    x0, y0 = mic.get_tem_deflector("condenser_stigmator")
    done = _act(stem_session, "stem-stig", dx=0.001, dy=-0.0005)
    assert done.ok, done.result
    assert mic.get_tem_deflector("condenser_stigmator") == pytest.approx((x0 + 0.001, y0 - 0.0005))
    over = _act(stem_session, "stem-stig", dx=0.003)
    assert not over.ok and "per-step cap of 0.002" in over.result


def test_stem_controls_refuse_in_tem_and_tem_optics_refuse_in_stem(
    session: TemSession, stem_session: TemSession
) -> None:
    refused = _act(session, "stem-focus", dz_nm=5.0)
    assert not refused.ok and "STEM-mode control" in refused.result
    assert refused.column_changed == "no"
    assert not _act(session, "stem-stig", dx=0.001).ok
    tem_only = _act(stem_session, "focus", dz_um=0.1)
    assert not tem_only.ok and "TEM-mode optics control" in tem_only.result


def test_tilt_moves_alpha_then_beta_never_both_at_once(session: TemSession) -> None:
    """Tilt alpha then beta, never both together: a combined move can jump the
    specimen by micrometres, unseen by the stage encoders."""
    done = _act(session, "tilt", alpha_deg=4, beta_deg=4)
    assert done.ok and done.result == "tilt now a=4.00 b=4.00 deg"
    moves = [s for s in session.journal.entries()[-1]["steps"] if s["kind"] == "Move"]
    assert [list(m["axes"]) for m in moves] == [["alpha"], ["beta"]]
    again = _act(session, "tilt", alpha_deg=4, beta_deg=-2)  # alpha unchanged: one move
    assert again.ok
    moves = [s for s in session.journal.entries()[-1]["steps"] if s["kind"] == "Move"]
    assert [list(m["axes"]) for m in moves] == [["beta"]]


def test_diff_shift_steps_the_image_tilt_within_its_bound(session: TemSession) -> None:
    """The diffraction shift is AutoScript's image_tilt (radians), bounded per step."""
    done = _act(session, "diff-shift", dx=0.001, dy=-0.0005)
    assert done.ok, done.result
    assert session.microscope.get_tem_deflector("image_tilt") == pytest.approx((0.001, -0.0005))
    refused = _act(session, "diff-shift", dx=0.02)
    assert not refused.ok
    assert session.microscope.get_tem_deflector("image_tilt") == pytest.approx((0.001, -0.0005))


def test_focus_steps_the_defocus_within_its_bound(session: TemSession) -> None:
    before = session.microscope.get_defocus()
    done = _act(session, "focus", dz_um=0.5)
    assert done.ok, done.result
    assert session.microscope.get_defocus() == pytest.approx(before + 0.5e-6)
    refused = _act(session, "focus", dz_um=5.0)
    assert not refused.ok and "exceeds" in refused.result
    assert session.microscope.get_defocus() == pytest.approx(before + 0.5e-6)


def test_spot_sets_the_spot_number_and_reads_it_back(session: TemSession) -> None:
    done = _act(session, "spot", index="3")
    assert done.ok and done.result == "spot_size_index = 3"
    steps = [s["kind"] for s in session.journal.entries()[-1]["steps"]]
    assert steps[-2:] == ["SetTem", "ReadTem"]  # after the TEM-mode check
    refused = _act(session, "spot", index=12)
    assert not refused.ok and "invalid spot parameters" in refused.result
    assert session.microscope.get_spot_size_index() == 3


def test_acquire_unblank_opens_the_beam_for_the_exposure_only(session: TemSession) -> None:
    """``--unblank``: the beam is open for the exposure and blanked again afterwards, and two
    exposures in one second keep both frames, each with its metadata beside it."""
    assert _act(session, "valves", state="open").ok
    assert _act(session, "screen", state="in").ok
    assert _act(session, "blank", state="on").ok
    dark = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8)
    lit = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    assert dark.ok and lit.ok, (dark.result, lit.result)
    assert session.microscope.is_beam_blanked()
    assert session.journal.entries()[-1]["what"].endswith("unblanked")
    run = session.journal.run_dir()
    dark_stem = dark.result.split("-> ")[1].removesuffix(".npy")
    lit_stem = lit.result.split("-> ")[1].removesuffix(".npy")
    assert dark_stem != lit_stem
    assert np.load(run / f"{dark_stem}.npy").max() < np.load(run / f"{lit_stem}.npy").max()
    meta = json.loads((run / f"{lit_stem}.json").read_text(encoding="utf-8"))
    assert meta["detector"] == "Flucam" and meta["is_beam_blanked"] is False


def _with_twin(tmp_path: Path) -> tuple[TemSession, TwinMicroscope]:
    config = _config(tmp_path)
    twin = TwinMicroscope(config.backend)
    return TemSession(config, microscope=twin, hard_exit=False), twin


def _ready_to_expose(session: TemSession, screen: str = "in") -> None:
    for name, state in (("valves", "open"), ("screen", screen), ("blank", "on")):
        assert _act(session, name, state=state).ok


def test_acquire_unblank_refuses_with_the_screen_out_before_the_beam_opens(
    session: TemSession,
) -> None:
    """The FluCam films the screen; with it out, the beam reaches the
    Ceta. The refusal comes before the beam opens, not after."""
    _ready_to_expose(session, screen="out")
    refused = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    assert not refused.ok and "fluorescent screen" in refused.result
    assert session.microscope.is_beam_blanked()
    assert "Blank" not in [s["kind"] for s in refused.entry["steps"]]
    assert refused.column_changed == "no"


def test_acquire_unblank_blanks_again_when_the_exposure_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoacem.errors import AdapterError

    session, twin = _with_twin(tmp_path)
    _ready_to_expose(session)

    def held(settings: Any) -> Any:
        raise AdapterError("the FluCam is held by another program")

    monkeypatch.setattr(twin, "acquire_camera", held)
    failed = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    assert not failed.ok and "held by another program" in failed.result
    assert twin.is_beam_blanked()
    session.close()


def test_acquire_unblank_fails_loudly_when_the_beam_does_not_blank_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver records a failed scope restore and carries on; the
    action must not then report success with the beam left open."""
    from autoacem.errors import AdapterError

    session, twin = _with_twin(tmp_path)
    _ready_to_expose(session)

    def stuck() -> None:
        raise AdapterError("optics.blanker.blank: RPC timeout")

    monkeypatch.setattr(twin, "blank_beam", stuck)
    failed = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    assert not failed.ok and "blank it now" in failed.result
    assert "restore failed" in failed.result and "RPC timeout" in failed.result
    assert failed.entry["verdict"] == "failed" and failed.entry["restore_failed"]
    assert not twin.is_beam_blanked()
    # The dose is spent: the counts are kept.
    kept = failed.result.split("frame kept: ")[1]
    assert (session.journal.run_dir() / kept.split("-> ")[1].split(";")[0]).exists()
    session.close()


def test_acquire_unblank_leaves_an_open_beam_open_and_refuses_the_ceta(
    session: TemSession,
) -> None:
    """A beam found open stays open (the operator's go signal), and the Ceta never gets an
    --unblank: its refusal would come with the beam already open."""
    for name, state in (("valves", "open"), ("screen", "in"), ("blank", "off")):
        assert _act(session, name, state=state).ok
    lit = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    assert lit.ok, lit.result
    assert not session.microscope.is_beam_blanked()
    assert _act(session, "blank", state="on").ok
    ceta = _act(session, "acquire", camera="BM-Ceta", exposure_s=0.2, unblank=True)
    assert not ceta.ok and "FluCam only" in ceta.result
    assert "Blank" not in [s["kind"] for s in ceta.entry["steps"]]
    assert session.microscope.is_beam_blanked()


def test_tilt_checks_both_axes_before_either_moves(session: TemSession) -> None:
    """A beta past the cap is refused before alpha moves, though the tilt is two moves."""
    refused = _act(session, "tilt", alpha_deg=10, beta_deg=40)
    assert not refused.ok and "nothing was moved" in refused.result
    stage = session.microscope.get_stage()
    assert stage.alpha == 0.0 and (stage.beta or 0.0) == 0.0
    assert refused.column_changed == "no"
    cap = session.tem.bounds.max_tilt_deg  # exactly the cap is authorised
    assert _act(session, "tilt", alpha_deg=cap).ok


def test_no_command_takes_a_nan(session: TemSession) -> None:
    """`abs(nan) > cap` is False: a bound written as a comparison would pass it."""
    before = session.microscope.get_defocus()
    for name, raw in (
        ("focus", {"dz_um": float("nan")}),
        ("tilt", {"alpha_deg": float("nan")}),
        ("diff-shift", {"dx": float("inf")}),
    ):
        outcome = _act(session, name, **raw)
        assert not outcome.ok and f"invalid {name} parameters" in outcome.result
    assert session.microscope.get_defocus() == before
    binned = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=3)
    assert not binned.ok and "binning is 1, 2, 4 or 8" in binned.result


def test_optics_commands_are_refused_outside_tem(session: TemSession) -> None:
    from autoacem.instrument.types import OpticalMode

    session.microscope.set_optical_mode(OpticalMode.STEM)
    for name, raw in (
        ("mag", {"value": "SA 46000 x"}),
        ("beam-shift", {"dx_um": 1.0}),
        ("projector", {"mode": "diffraction"}),
    ):
        outcome = _act(session, name, **raw)
        assert not outcome.ok and "TEM-mode optics control" in outcome.result
    assert _act(session, "valves", state="open").ok  # not an optics control


def test_mag_by_number_stays_in_sa_on_the_twin(session: TemSession) -> None:
    outcome = _act(session, "mag", value="50000")
    assert outcome.result.startswith("magnification = SA 46000 x (asked 50000)")
    assert "'Mh 52000 x'" in outcome.result


def test_aperture_adjust_needs_an_inserted_aperture(session: TemSession) -> None:
    assert not _act(session, "aperture-pos", mechanism="SA", dx_um=3.0).ok
    assert _act(session, "aperture", mechanism="SA", size="40").result == "SA: inserted, 40"
    assert _act(session, "aperture-pos", mechanism="SA", dx_um=3.0).ok
    assert not _act(session, "aperture-pos", mechanism="SA", dx_um=60.0).ok
    assert _act(session, "aperture", mechanism="SA", size="out").result == "SA: retracted"


def test_invalid_parameters_are_a_logged_refusal(session: TemSession) -> None:
    outcome = _act(session, "stage-rel")
    assert not outcome.ok and "non-zero" in outcome.result
    assert session.journal.entries()[-1]["verdict"] == "failed"


def test_an_action_without_why_or_source_is_refused_and_not_logged(session: TemSession) -> None:
    with pytest.raises(MissingProvenance):
        run_action(session, "valves", {"state": "open"}, why="", src=["user:x"])
    with pytest.raises(MissingProvenance):
        run_action(session, "valves", {"state": "open"}, why="w", src=[])
    with pytest.raises(MissingProvenance, match="not one of"):
        run_action(session, "valves", {"state": "open"}, why="w", src=["rumour:x"])
    assert session.journal.entries() == []


def test_nothing_reaches_the_column_while_the_stop_flag_exists(tmp_path: Path) -> None:
    config = _config(tmp_path)
    twin = TwinMicroscope(config.backend)
    (tmp_path / "STOP").write_text('{"t": "now", "by": "operator"}', encoding="utf-8")
    s = TemSession(config, microscope=twin, hard_exit=False)
    outcome = _act(s, "valves", state="open")
    assert not outcome.ok and "EStopEngaged" in outcome.result
    assert s.journal.entries()[-1]["verdict"] == "failed"
    assert twin.get_column_valves() == "closed"
    s.close()


def test_a_stop_during_a_session_refuses_the_next_call(tmp_path: Path) -> None:
    config = _config(tmp_path)
    twin = TwinMicroscope(config.backend)
    s = TemSession(config, microscope=twin, hard_exit=False)
    assert _act(s, "valves", state="open").ok
    (tmp_path / "STOP").write_text("x", encoding="utf-8")
    assert not _act(s, "valves", state="close").ok
    assert twin.get_column_valves() == "open"
    s.close()


def test_the_state_read_is_logged_as_an_observation(session: TemSession) -> None:
    state = read_state(session, why="look first", src=["guide:manual"])
    entry = session.journal.entries()[-1]
    assert entry["kind"] == "observe" and entry["verdict"] == "n/a"
    assert json.loads(entry["saw"])["magnification"]["label"] == state.magnification.label


# -- the step log ---------------------------------------------------------------------

EXPLOG_KEYS = [
    "seq",
    "t",
    "kind",
    "what",
    "why",
    "src",
    "expect",
    "saw",
    "verdict",
    "frames",
    "cmd",
    "result",
]


def test_the_journal_continues_an_explog_file(tmp_path: Path) -> None:
    journal = Journal(tmp_path, date="2026-09-30")
    old = {k: "" for k in EXPLOG_KEYS} | {
        "seq": 1,
        "kind": "act",
        "src": [],
        "frames": [],
        "verdict": "unverified",
        "frame_info": [],
    }
    journal.path.write_text(json.dumps(old) + "\n" + json.dumps(old | {"seq": 2}) + "\n")
    entry = journal.add("note", "from autoacem", why="w", src=["repo:x"])
    assert entry["seq"] == 3
    assert list(entry)[: len(EXPLOG_KEYS)] == EXPLOG_KEYS
    assert journal.path == tmp_path / "runs" / "2026-09-30" / "log.jsonl"
    report = journal.report().read_text(encoding="utf-8")
    assert "## 3. [note] from autoacem" in report and "3 entries" in report


def test_sources_are_kind_colon_ref() -> None:
    assert parse_src(["guide:manual §2", {"type": "screen", "ref": "f.png"}]) == [
        {"type": "guide", "ref": "manual §2"},
        {"type": "screen", "ref": "f.png"},
    ]
    with pytest.raises(ValueError):
        parse_src(["hearsay:x"])


# -- frames ----------------------------------------------------------------------------


def _frame(*, ui: bool = True, mode: str | None = "HDR", noise: float = 0.0, seed: int = 0):
    config = VncObserverConfig()
    img = np.full((1310, 3840, 3), 60, dtype=np.uint8)
    x0, y0, x1, y1 = config.flucam_box
    rng = np.random.default_rng(seed)
    view = img[y0:y1, x0:x1]
    view[..., 1] = np.clip(80 + rng.normal(0, noise, view.shape[:2]), 0, 255).astype(np.uint8)
    if ui:
        view[10:40, 10:60] = (130, 40, 50)  # the dark-red overlay: 1500 px
    if mode is not None:
        x = config.modes[mode]
        img[config.mode_row_y - 2 : config.mode_row_y + 3, x - 25 : x + 26] = (240, 230, 40)
    return img


def test_frame_info_reads_usability_and_display_mode() -> None:
    config = VncObserverConfig()
    info = frame_info(_frame(), config)
    assert info["ui_visible"] and info["display"] == ["HDR"]
    hidden = frame_info(_frame(ui=False), config)
    assert not hidden["ui_visible"] and hidden["display"] == []
    small = frame_info(np.zeros((600, 800, 3), dtype=np.uint8), config)
    assert not small["ui_visible"] and "unexpected frame size" in small["note"]


def test_wait_settled_waits_for_a_still_view_and_reports_a_timeout() -> None:
    config = VncObserverConfig()
    frames = [_frame(noise=40, seed=i) for i in range(4)] + [_frame()] * 5
    feed = iter(frames)
    clock = iter(np.arange(0.0, 100.0, 0.6))
    _image, report = wait_settled(
        lambda: next(feed), config, sleep=lambda s: None, clock=lambda: float(next(clock))
    )
    assert report["settled"] is True and report["diffs"][-3:] == [0.0, 0.0, 0.0]
    moving = (_frame(noise=40, seed=i) for i in range(100))
    clock = iter(np.arange(0.0, 100.0, 0.6))
    _, report = wait_settled(
        lambda: next(moving), config, sleep=lambda s: None, clock=lambda: float(next(clock))
    )
    assert report["settled"] is False and "still changing" in report["note"]


def test_frame_warnings_name_a_hidden_ui_a_changed_mode_and_an_unsettled_view() -> None:
    before = {"path": "a.png", "ui_visible": True, "display": ["HDR"]}
    after = {
        "path": "b.png",
        "ui_visible": True,
        "display": ["Linear"],
        "settled": False,
        "after_s": 15.2,
        "note": "view still changing",
    }
    warnings = frame_warnings([before, after])
    assert any("NOT SETTLED" in w for w in warnings)
    assert any("display mode changed" in w for w in warnings)
    hidden = frame_warnings([{"path": "c.png", "ui_visible": False}])
    assert "TEM UI NOT VISIBLE" in hidden[0]
    assert frame_warnings([{"observer": "none"}]) == []


def test_the_vnc_observer_saves_frames_into_the_run_folder(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    journal = Journal(tmp_path)
    observer = VncObserver(VncObserverConfig(), journal, grabber=_frame, sleep=lambda s: None)
    seen = observer.grab("before")
    assert seen.path.startswith("frames/") and (journal.run_dir() / seen.path).exists()
    assert seen.info["ui_visible"] and seen.info["display"] == ["HDR"]


def test_the_observer_is_a_no_op_on_the_twin_and_off_windows(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    config = VncObserverConfig(title_prefix="spectra-")
    assert isinstance(make_observer("none", config, journal, "autoscript"), NullObserver)
    assert isinstance(make_observer("vnc", config, journal, "twin"), NullObserver)
    import sys

    if sys.platform != "win32":
        observer = make_observer("vnc", config, journal, "autoscript")
        assert isinstance(observer, NullObserver) and "Windows" in observer.note


# -- preflight ---------------------------------------------------------------------------

FACTS = {
    "column": {"holder": "DoubleTilt"},
    "apertures": {"C1": "2000", "C2": "150", "C3": "1000"},
    "saved_values": {"beam_tilt": [0.0281, 0.09706]},
    "known_positions_valid_if_holder_unchanged": {
        "day_start_stage": {"x_um": 0, "y_um": 0},
        "zone_STO_001": {"x_um": 225.54, "y_um": 394.49},
    },
}


def test_preflight_checks_the_column_against_the_site_facts(session: TemSession) -> None:
    mic = session.microscope
    mic.set_tem_deflector("beam_tilt", 0.0281, 0.09706)
    mic.move_stage(mic.get_stage().model_copy(update={"x": 225.0e-6, "y": 395.0e-6}))
    checks = {c["name"]: c for c in column_checks(mic.get_tem_state(), FACTS)}
    assert checks["holder"]["ok"] is True
    assert checks["aperture C2"]["ok"] is True
    assert checks["beam tilt = saved value"]["ok"] is True
    assert checks["image shift = 0"]["ok"] is True
    assert checks["stage vs known positions"]["ok"] is True
    assert "zone_STO_001" in checks["stage vs known positions"]["detail"]
    mic.set_tem_deflector("image_shift", 0.3e-6, 0.0)
    mic.set_aperture("C2", "50")
    checks = {c["name"]: c for c in column_checks(mic.get_tem_state(), FACTS)}
    assert checks["image shift = 0"]["ok"] is False
    assert checks["aperture C2"]["ok"] is False


def test_safety_checks_want_a_configured_absent_stop_flag(tmp_path: Path) -> None:
    on_column = {c["name"]: c for c in safety_checks(Door(None), "estop.py", on_column=True)}
    assert on_column["STOP flag configured"]["ok"] is False
    (tmp_path / "STOP").write_text("pressed", encoding="utf-8")
    flagged = {
        c["name"]: c for c in safety_checks(Door(tmp_path / "STOP"), "estop.py", on_column=True)
    }
    assert (
        flagged["STOP flag absent"]["ok"] is False
        and flagged["STOP flag absent"]["detail"] == "pressed"
    )


@pytest.mark.parametrize(
    ("result", "passed"),
    [
        ("[+0.04 s] beam blank sent; [+0.07 s] read back: is_beam_blanked = True", True),
        ("[+1.40 s] beam blank sent; [+1.45 s] read back: is_beam_blanked = True", False),
        ("[+0.04 s] beam blank sent; [+0.07 s] read back: is_beam_blanked = False", False),
        ("killed 1234 (registered)", False),
    ],
)
def test_the_estop_drill_is_graded_from_its_own_log_entry(
    tmp_path: Path, result: str, passed: bool
) -> None:
    journal = Journal(tmp_path)
    journal.add(
        "estop", "E-STOP pressed by the operator", src=["user:E-stop button"], result=result
    )
    ok, message = grade_estop(journal, wait_s=0.0)
    assert ok is passed, message


def test_the_estop_grading_waits_then_says_there_was_no_press(tmp_path: Path) -> None:
    ok, message = grade_estop(Journal(tmp_path), wait_s=0.0)
    assert not ok and "no 'E-STOP pressed' entry" in message


def test_doctor_runs_the_tem_preflight(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = _write_config(tmp_path)
    ok = _run_tem_preflight(str(path))
    out = capsys.readouterr().out
    assert "TEM preflight: STOP flag absent" in out
    assert ok is True  # the twin: no site facts, nothing failed


# -- the CLI -------------------------------------------------------------------------------


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "twin-tem.yaml"
    path.write_text(
        "name: twin-tem\n"
        "backend:\n  kind: twin\n  tem:\n    start_optical_mode: tem\n"
        f"tem:\n  journal_root: {tmp_path.as_posix()}\n"
        f"  stop_flag: {(tmp_path / 'STOP').as_posix()}\n",
        encoding="utf-8",
    )
    return path


def _entries(tmp_path: Path) -> list[dict[str, Any]]:
    [log] = list((tmp_path / "runs").glob("*/log.jsonl"))
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_the_cli_runs_one_action_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cfg = str(_write_config(tmp_path))
    code = main(["tem", "valves", "open", "--config", cfg, "--why", "w", "--src", "user:t"])
    assert code == 0 and "RESULT: column valves open" in capsys.readouterr().out
    assert _entries(tmp_path)[-1]["verdict"] == "unverified"


def test_the_cli_takes_the_config_before_the_command_too(tmp_path: Path) -> None:
    cfg = str(_write_config(tmp_path))
    assert (
        main(["tem", "--config", cfg, "aperture", "SA", "40", "--why", "w", "--src", "user:t"]) == 0
    )


def test_a_cli_refusal_exits_two_with_a_banner(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cfg = str(_write_config(tmp_path))
    code = main(["tem", "camera-length", "340", "--config", cfg, "--why", "w", "--src", "user:t"])
    err = capsys.readouterr().err
    assert code == 2 and "FAILED" in err and "did NOT change" in err
    assert _entries(tmp_path)[-1]["verdict"] == "failed"
    code = main(["tem", "valves", "open", "--config", cfg])
    assert code == 2 and "--why" in capsys.readouterr().err


def test_the_cli_refuses_while_the_stop_flag_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cfg = str(_write_config(tmp_path))
    (tmp_path / "STOP").write_text("pressed", encoding="utf-8")
    code = main(["tem", "valves", "open", "--config", cfg, "--why", "w", "--src", "user:t"])
    assert code == 2 and "E-stop is engaged" in capsys.readouterr().err
    code = main(["tem", "state", "--config", cfg])
    assert code == 2


def test_the_cli_state_note_and_report(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    cfg = str(_write_config(tmp_path))
    assert main(["tem", "state", "--config", cfg]) == 0
    assert json.loads(capsys.readouterr().out.split("\n(")[0])["optical_mode"] == "tem"
    assert (
        main(
            [
                "tem",
                "note",
                "verify",
                "saw the disk centred",
                "--config",
                cfg,
                "--why",
                "check",
                "--src",
                "screen:f.png",
                "--verdict",
                "ok",
            ]
        )
        == 0
    )
    assert main(["tem", "report", "--config", cfg]) == 0
    kinds = [e["kind"] for e in _entries(tmp_path)]
    assert kinds == ["observe", "verify"]


def test_the_cli_lists_the_commands_as_json(capsys: pytest.CaptureFixture) -> None:
    assert main(["tem", "commands", "--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(COMMANDS)


# -- refusals, and what the step log says of them ------------------------------------


def test_a_column_without_a_configured_stop_flag_is_refused(tmp_path: Path) -> None:
    from autoacem.config import AutoScriptBackendConfig

    twin = TwinMicroscope(TwinBackendConfig())
    config = SiteConfig(
        name="column",
        backend=AutoScriptBackendConfig(host="mpc"),
        tem=TemSurfaceConfig(journal_root=tmp_path),
    )
    s = TemSession(config, microscope=twin, hard_exit=False)
    outcome = _act(s, "valves", state="open")
    assert not outcome.ok and "tem.stop_flag is not configured" in outcome.result
    assert outcome.column_changed == "no" and twin.get_column_valves() == "closed"
    s.close()


def test_a_misspelt_tem_key_fails_the_config() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TemSurfaceConfig.model_validate({"stopflag": "C:/STOP"})
    with pytest.raises(ValidationError):
        TemSurfaceConfig.model_validate({"bounds": {"max_tilt": 20}})


def test_a_sub_mode_is_read_from_the_label_when_the_column_leaves_it_empty() -> None:
    bare = [m.model_copy(update={"sub_mode": None}) for m in TABLE]
    current = _m("SA 14000 x", 14039, "HM", "SA").model_copy(update={"sub_mode": None})
    target, note = choose_magnification("50000", current, bare)
    assert target.label == "SA 46000 x" and "Mh 52000 x" in note
    with pytest.raises(TemRefused, match="exact label"):
        choose_magnification("50000", None, TABLE)


def test_the_banner_says_whether_the_column_may_have_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cfg = str(_write_config(tmp_path))
    main(["tem", "camera-length", "340", "--config", cfg, "--why", "w", "--src", "user:t"])
    assert "Nothing reached the column" in capsys.readouterr().err
    assert _entries(tmp_path)[-1]["column_changed"] == "no"
    # a name the mechanism lacks is refused against its own list, before the wire
    main(["tem", "aperture", "SA", "7", "--config", cfg, "--why", "w", "--src", "user:t"])
    assert "Nothing reached the column" in capsys.readouterr().err
    # an AdapterError from a write may be a read-back that disagrees after it
    from autoacem.tem.runner import column_changed

    assert column_changed([{"kind": "SetTem", "error": "AdapterError: reads 'x'"}]) == "maybe"
    assert column_changed([{"kind": "Move"}, {"kind": "Move", "error": "SafetyError: cap"}]) == (
        "maybe"
    )
    assert column_changed(
        [{"kind": "ReadTem"}, {"kind": "Deflect", "error": "SafetyError: x"}]
    ) == ("no")


def test_a_failing_disconnect_does_not_undo_a_logged_result(tmp_path: Path) -> None:
    config = _config(tmp_path)
    twin = TwinMicroscope(config.backend)

    def broken_close() -> None:
        raise RuntimeError("socket already gone")

    twin.close = broken_close  # type: ignore[method-assign]
    s = TemSession(config, microscope=twin, hard_exit=False)
    assert _act(s, "valves", state="open").ok
    s.close()  # warns, does not raise
