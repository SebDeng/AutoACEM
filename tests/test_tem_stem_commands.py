"""``autoacem tem``'s commands for a trial's STEM side: ``optical-mode``, ``detector``,
``haadf-gain``, ``park`` and ``state``. Twin only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.cli import main
from autoacem.config import SiteConfig, TemSurfaceConfig, TwinBackendConfig, TwinTemConfig
from autoacem.instrument.types import OpticalMode
from autoacem.tem.runner import TemSession, read_state, run_action


def _config(tmp_path: Path, mode: str) -> SiteConfig:
    return SiteConfig(
        name="twin-tem-stem-test",
        backend=TwinBackendConfig(tem=TwinTemConfig(start_optical_mode=mode)),
        tem=TemSurfaceConfig(
            journal_root=tmp_path, stop_flag=tmp_path / "STOP", pid_dir=tmp_path / "pids"
        ),
    )


def _session(tmp_path: Path, mode: str, twin: TwinMicroscope | None = None) -> TemSession:
    config = _config(tmp_path, mode)
    microscope = twin if twin is not None else TwinMicroscope(config.backend)
    return TemSession(config, microscope=microscope, hard_exit=False)


@pytest.fixture
def tem(tmp_path: Path):
    s = _session(tmp_path, "tem")
    yield s
    s.close()


@pytest.fixture
def stem(tmp_path: Path):
    s = _session(tmp_path, "stem")
    yield s
    s.close()


def _act(session: TemSession, command: str, **raw: Any):
    return run_action(session, command, raw, why="test", src=["user:test"])


def _kinds(outcome: Any) -> list[str]:
    return [step["kind"] for step in outcome.entry["steps"]]


# -- optical-mode ---------------------------------------------------------------------


def test_the_mode_switch_waits_for_closed_valves(tem: TemSession) -> None:
    """A mode switch can unblank the beam, so the valves close first."""
    assert _act(tem, "valves", state="open").ok
    refused = _act(tem, "optical-mode", mode="stem")
    assert not refused.ok and "valves close first" in refused.result
    assert refused.column_changed == "no" and "SetTem" not in _kinds(refused)
    assert tem.microscope.get_optical_mode() is OpticalMode.TEM


def test_the_mode_switch_reads_back_and_says_when_nothing_changed(tem: TemSession) -> None:
    assert _act(tem, "blank", state="on").ok
    done = _act(tem, "optical-mode", mode="stem")
    assert done.ok and done.result == "optical_mode tem -> stem"
    assert tem.microscope.get_optical_mode() is OpticalMode.STEM
    again = _act(tem, "optical-mode", mode="stem")
    assert again.ok and again.result == "optical_mode = stem (already)"
    assert _kinds(again) == ["ReadTem"]


class _UnblankingTwin(TwinMicroscope):
    """A twin whose mode switch opens the beam, as the column's does."""

    def set_optical_mode(self, mode: OpticalMode) -> None:
        super().set_optical_mode(mode)
        self.unblank_beam()


def test_the_mode_switch_blanks_again_when_it_opened_the_beam(tmp_path: Path) -> None:
    config = _config(tmp_path, "tem")
    twin = _UnblankingTwin(config.backend)
    session = _session(tmp_path, "tem", twin)
    assert _act(session, "blank", state="on").ok
    done = _act(session, "optical-mode", mode="stem")
    assert done.ok and "the switch unblanked the beam, blanked again" in done.result
    assert twin.is_beam_blanked()
    session.close()


def test_the_mode_switch_leaves_an_open_beam_as_it_found_it(tmp_path: Path) -> None:
    config = _config(tmp_path, "tem")
    twin = _UnblankingTwin(config.backend)
    session = _session(tmp_path, "tem", twin)
    assert _act(session, "blank", state="off").ok
    done = _act(session, "optical-mode", mode="stem")
    assert done.ok and "blanked again" not in done.result
    assert not twin.is_beam_blanked()
    session.close()


def test_the_mode_switch_fails_loudly_when_the_beam_will_not_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, "tem")
    twin = _UnblankingTwin(config.backend)
    session = _session(tmp_path, "tem", twin)
    assert _act(session, "blank", state="on").ok
    monkeypatch.setattr(twin, "blank_beam", lambda: None)
    failed = _act(session, "optical-mode", mode="stem")
    assert not failed.ok and "blank it now" in failed.result
    assert failed.column_changed == "maybe"
    session.close()


# -- detector and haadf-gain --------------------------------------------------------


def test_a_detector_goes_out_and_in_and_reads_back(stem: TemSession) -> None:
    out = _act(stem, "detector", detector="HAADF", state="out")
    assert out.ok and out.result == "HAADF inserted -> retracted"
    assert stem.microscope.get_detector_insertion("HAADF") == "retracted"
    back = _act(stem, "detector", detector="HAADF", state="in")
    assert back.ok and back.result == "HAADF retracted -> inserted"
    assert _kinds(back) == ["ReadDetector", "InsertDetector", "ReadDetector"]


def test_an_unknown_detector_is_refused_by_name(stem: TemSession) -> None:
    refused = _act(stem, "detector", detector="haadf", state="out")
    assert not refused.ok and "no STEM detector named 'haadf'" in refused.result
    assert refused.column_changed == "no"


def test_the_haadf_gain_is_set_and_read_back(stem: TemSession) -> None:
    done = _act(stem, "haadf-gain", gain=26.0)
    assert done.ok and done.result == "HAADF gain 33 -> 26"
    assert stem.microscope.get_detector_gain("HAADF") == 26.0
    assert stem.microscope.get_detector_gain("BF-S") == 33.0  # only the HAADF


def test_a_gain_outside_the_columns_range_is_refused_there(stem: TemSession) -> None:
    """The API refuses outside 0-81; the command adds no range of its own."""
    refused = _act(stem, "haadf-gain", gain=90.0)
    assert not refused.ok and "outside 0-81" in refused.result
    assert stem.microscope.get_detector_gain("HAADF") == 33.0
    nan = _act(stem, "haadf-gain", gain=float("nan"))
    assert not nan.ok and "invalid haadf-gain parameters" in nan.result


# -- park and stem-fov ------------------------------------------------------------------


def test_park_blanks_an_open_beam_before_it_moves_the_probe(stem: TemSession) -> None:
    mic = stem.microscope
    assert not mic.is_beam_blanked()
    done = _act(stem, "park", x=0.25, y=0.75)
    assert done.ok and done.result.startswith("parked at (0.250, 0.750) of a ")
    assert "the beam was open, blanked first" in done.result
    assert mic.is_beam_blanked() and mic.get_paused_probe_position() == (0.25, 0.75)
    kinds = _kinds(done)
    assert kinds.index("Blank") < kinds.index("SetTem")
    again = _act(stem, "park", x=0.5, y=0.5)
    assert again.ok and "blanked first" not in again.result and "Blank" not in _kinds(again)


def test_park_keeps_park_py_s_margin_and_takes_no_nan(stem: TemSession) -> None:
    for x, y in ((0.01, 0.5), (0.5, 0.98), (float("nan"), 0.5)):
        refused = _act(stem, "park", x=x, y=y)
        assert not refused.ok and "invalid park parameters" in refused.result
    assert stem.microscope.get_paused_probe_position() == (0.5, 0.5)


def test_park_and_stem_fov_refuse_in_tem(tem: TemSession) -> None:
    for command, raw in (("park", {"x": 0.5, "y": 0.5}), ("stem-fov", {"nm": 247.0})):
        refused = _act(tem, command, **raw)
        assert not refused.ok and "STEM-mode control" in refused.result
        assert refused.column_changed == "no"


def test_stem_fov_sets_the_field_in_nanometres(stem: TemSession) -> None:
    done = _act(stem, "stem-fov", nm=247.0)
    assert done.ok and done.result == "field of view 2000 -> 247 nm (asked 247 nm)"
    assert stem.microscope.get_field_of_view() == pytest.approx(247e-9)


# -- state ------------------------------------------------------------------------------


def test_state_in_stem_reads_the_scan_and_the_detectors(stem: TemSession) -> None:
    """What Close-Column read through AutoScript, and what the new commands set."""
    assert _act(stem, "haadf-gain", gain=26.0).ok
    assert _act(stem, "detector", detector="BF-S", state="out").ok
    state = read_state(stem)
    assert state.vacuum == "Ready" and state.column_valves == "closed"
    assert state.blanked is False
    assert state.field_of_view_m == pytest.approx(2e-6)
    assert state.paused_probe == (0.5, 0.5)
    assert state.detectors == {"HAADF": "inserted", "BF-S": "retracted", "DF-S": "inserted"}
    assert state.detector_gains == {"HAADF": 26.0, "BF-S": 33.0, "DF-S": 33.0}
    assert state.unread == {}


def test_state_in_tem_has_the_vacuum_and_no_scan(tem: TemSession) -> None:
    state = read_state(tem)
    assert state.vacuum == "Ready"
    assert state.field_of_view_m is None and state.paused_probe is None
    assert state.detectors == {} and state.detector_gains == {}
    assert state.unread == {}


def test_state_reports_what_it_cannot_read_and_keeps_the_rest(
    stem: TemSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoacem.errors import AdapterError

    def broken(detector: str) -> float:
        raise AdapterError("gain read timed out")

    monkeypatch.setattr(stem._inner, "get_detector_gain", broken)
    state = read_state(stem)
    assert state.detector_gains == {} and state.detectors["HAADF"] == "inserted"
    assert "gain read timed out" in state.unread["detector_gains.HAADF"]


# -- the CLI ----------------------------------------------------------------------------


def _write_config(tmp_path: Path, mode: str) -> Path:
    path = tmp_path / f"twin-{mode}.yaml"
    path.write_text(
        "name: twin-tem\n"
        f"backend:\n  kind: twin\n  tem:\n    start_optical_mode: {mode}\n"
        f"tem:\n  journal_root: {tmp_path.as_posix()}\n"
        f"  stop_flag: {(tmp_path / 'STOP').as_posix()}\n",
        encoding="utf-8",
    )
    return path


def test_the_cli_takes_the_new_commands_positionally(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cfg = str(_write_config(tmp_path, "stem"))
    tail = ["--config", cfg, "--why", "w", "--src", "user:t", "--no-frames"]
    for argv, line in (
        (["park", "0.25", "0.75"], "RESULT: parked at (0.250, 0.750)"),
        (["detector", "HAADF", "out"], "RESULT: HAADF inserted -> retracted"),
        (["haadf-gain", "26"], "RESULT: HAADF gain 33 -> 26"),
        (["stem-fov", "247"], "RESULT: field of view 2000 -> 247 nm"),
        (["optical-mode", "stem"], "RESULT: optical_mode = stem (already)"),
    ):
        assert main(["tem", *argv, *tail]) == 0, argv
        assert line in capsys.readouterr().out


def test_the_cli_lists_the_stem_commands_with_their_tag(capsys: pytest.CaptureFixture) -> None:
    assert main(["tem", "commands"]) == 0
    out = capsys.readouterr().out
    assert any(line.startswith("park ") and "[STEM mode]" in line for line in out.splitlines())
    assert any(
        line.startswith("optical-mode ") and "[" not in line for line in out.splitlines()
    )
