"""The column's door, on a stand-in AutoScript client in front of the simulator. Nothing here reaches a column.

The client answers the calls the backend makes, as the vendor's does, and logs each one: what goes out, what
does not, and in which units. Its frames are the simulator's with AutoScript's rows, so a whole goto through the
door also checks that the backend's flip and its stage move agree with the map.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stemnav.backends.column import AutoScriptColumn
from stemnav.backends.sim import Scenario, SimColumn, scenario_with
from stemnav.driver import StopSignal
from stemnav.errors import RunFailed
from stemnav.profile import Profile
from stemnav.session import Paths, run_frame, run_goto, status_report
from stemnav_helpers import address_of_pixel

WRITES = ("blank", "acquire", "relative_move", "set fov", "set rotation", "unblank")


class StagePosition:
    """The vendor's structure, as far as a relative move needs it: metres, only the axes given."""

    def __init__(self, **axes: float) -> None:
        self.axes = dict(axes)
        for k, v in axes.items():
            setattr(self, k, v)


class SimClient:
    """The AutoScript surface the backend uses, in front of the simulator."""

    def __init__(self, sim: SimColumn, *, mode: str = "Stem", valves: str = "Opened") -> None:
        self.sim = sim
        self.log: list[str] = []
        outer = self

        class Blanker:
            @property
            def is_beam_blanked(self) -> bool:
                return bool(sim.d.blanked)

            def blank(self) -> None:
                outer.log.append("blank")
                sim.blank()

        class Optics:
            blanker = Blanker()
            optical_mode = mode

            @property
            def scan_field_of_view(self) -> float:
                return sim.d.field_nm * 1e-9

            @scan_field_of_view.setter
            def scan_field_of_view(self, value: float) -> None:
                outer.log.append(f"set fov {value:.4g}")
                sim.set_field(value * 1e9)

            @property
            def scan_rotation(self) -> float:
                return sim.d.scan_rotation_rad

            @scan_rotation.setter
            def scan_rotation(self, value: float) -> None:
                outer.log.append("set rotation")

        class Stage:
            @property
            def position(self) -> Any:
                st = sim.state()
                return type("P", (), {
                    "x": st.stage_um["x"] * 1e-6, "y": st.stage_um["y"] * 1e-6, "z": st.stage_um["z"] * 1e-6,
                    "a": np.radians(st.tilt_deg["alpha"]), "b": np.radians(st.tilt_deg["beta"]),
                })()

            def relative_move(self, move: StagePosition) -> None:
                outer.log.append(f"relative_move {sorted(move.axes.items())}")
                sim.move_stage(move.axes.get("x", 0.0) * 1e6, move.axes.get("y", 0.0) * 1e6)

            def get_axis_limits(self, axis: str) -> Any:
                size = 1.398 if axis in ("a", "b") else 1e-3  # radians for a tilt, metres for a travel
                return type("L", (), {"min": -size, "max": size})()

        class Acquisition:
            def acquire_stem_images(self, names: list[str], size: int, dwell: float) -> list[Any]:
                outer.log.append(f"acquire {names} {size} {dwell}")
                return [type("I", (), {"data": sim.scan_raw(size, dwell, names[0])})()]

        self.optics = Optics()
        self.specimen = type("S", (), {"stage": Stage()})()
        self.acquisition = Acquisition()
        self.vacuum = type("V", (), {"state": "Ready",
                                      "column_valves": type("C", (), {"state": valves})()})()

    def writes(self) -> list[str]:
        return [line for line in self.log if line.startswith(WRITES)]


@pytest.fixture
def vendor(monkeypatch) -> None:
    """The vendor's package, as far as the backend imports it: only StagePosition."""
    package = type(sys)("autoscript_tem_microscope_client")
    structures = type(sys)("autoscript_tem_microscope_client.structures")
    structures.StagePosition = StagePosition
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", package)
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client.structures", structures)


def _door(sim: SimColumn, **kwargs: Any) -> tuple[AutoScriptColumn, SimClient]:
    client = SimClient(sim, **kwargs)
    column = AutoScriptColumn(client=client)
    column.sleep = lambda s: sim.sleep(s)  # the settle is real time on a column
    column.clock = sim.clock
    return column, client


def test_status_reads_and_sends_nothing(shipped: Profile, tmp_path: Path) -> None:
    sim = SimColumn(seed=1)
    column, client = _door(sim)
    out = status_report(column, shipped, Paths(tmp_path), on_column=True)
    assert client.writes() == []
    assert out["status"] == "not ready"  # the shipped policy is off
    assert out["state"]["scan_rotation_rad"] == 0.0 and out["field_nm"] == pytest.approx(5560.0)
    assert out["state"]["tilt_deg"]["alpha"] == pytest.approx(1.0)


def test_a_frame_goes_out_as_it_did_on_the_column_with_the_rows_flipped(profile: Profile) -> None:
    sim = SimColumn(scenario_with(Scenario(), {"drift_nm_per_min": (0.0, 0.0)}), seed=1)
    column, client = _door(sim)
    frame = column.scan(192, 2e-6, "HAADF")
    assert client.log == ["acquire ['HAADF'] 192 2e-06"]
    sim.d.drawn -= 1  # the same noise again, from the simulator's own door
    direct = sim.scan(192, 2e-6, "HAADF")
    assert (frame == direct).all()  # AutoScript's rows, flipped by the backend: this package's frames
    assert column.is_blanked() is False  # the frame left the beam open, as on the column


def test_a_stage_move_is_relative_in_metres_with_only_the_axes_that_move(vendor) -> None:
    sim = SimColumn(seed=1)
    column, client = _door(sim)
    column.move_stage(1.5, 0.0)
    column.move_stage(0.0, -0.4)
    column.move_stage(0.0, 0.0)
    assert client.log == ["relative_move [('x', 1.5e-06)]", "relative_move [('y', -4e-07)]"]


def test_the_field_is_written_in_metres_and_the_scan_rotation_never(shipped: Profile, tmp_path: Path) -> None:
    sim = SimColumn(seed=1)
    column, client = _door(sim)
    column.set_field(2780.0)
    assert client.log == ["set fov 2.78e-06"]
    assert sim.d.field_nm == pytest.approx(2780.0)
    source = Path(sys.modules["stemnav.backends.column"].__file__).read_text(encoding="utf-8")
    assert '"scan_rotation"' not in source and "scan_rotation =" not in source


def _on(tmp_path: Path) -> Profile:
    local = tmp_path / "local.toml"
    local.write_text(
        '[policy]\nframes = "on"\nmoves = "on"\nhost = "somewhere"\n'
        'confirmed = ["stage_move_cap", "stage_approach_legs", "stage_first_run_watched"]\n',
        encoding="utf-8",
    )
    return Profile.load("acem_spectra_ultra_300kv", policy=local)


def test_a_whole_goto_through_the_columns_door_arrives(vendor, tmp_path: Path) -> None:
    """The flip and the move agree with the map: the target arrives, and every frame is kept beside the record."""
    profile = _on(tmp_path)
    from dataclasses import replace

    profile = replace(profile, frame=replace(profile.frame, px=192))
    sim = SimColumn(seed=3)
    column, client = _door(sim)
    paths = Paths(tmp_path / "state")
    stop = StopSignal([paths.stop_file])
    made = run_frame(column, profile, paths, field_nm=5560.0, on_column=True, stop=stop)
    assert made["status"] == "done", made["reason"]
    ref = Path(made["reference"])
    address = address_of_pixel(sim, ref, 40.0, 150.0)
    result = run_goto(column, profile, paths, reference_path=ref, px=(40.0, 150.0), on_column=True, stop=stop)
    assert result["status"] == "done", result["reason"]
    assert float(np.hypot(*sim.offset_of(address))) < 45.0
    assert any(line.startswith("relative_move") for line in client.log)
    # Every frame was followed by a blank before anything else went out.
    for k, line in enumerate(client.log):
        if line.startswith("acquire"):
            assert client.log[k + 1] == "blank", client.log[k : k + 3]
    kept = list(Path(result["record"]).with_suffix("").parent.glob(f"{result['run']}_frames/*.npy"))
    assert len(kept) == result["stands"]["frames"]
    assert Path(result["last_frame"]).exists() and "round" in Path(result["last_frame"]).name


def test_a_column_not_ready_is_refused_before_anything_goes_out(vendor, tmp_path: Path) -> None:
    profile = _on(tmp_path)
    for kwargs, name in (({"mode": "Tem"}, "STEM"), ({"valves": "Closed"}, "column valves")):
        sim = SimColumn(seed=1)
        column, client = _door(sim, **kwargs)
        paths = Paths(tmp_path / name)
        from stemnav.errors import Refused

        with pytest.raises(Refused, match=name):
            run_frame(column, profile, paths, field_nm=5560.0, on_column=True,
                      stop=StopSignal([paths.stop_file]))
        assert client.writes() == []


class _Hangs(SimClient):
    def __init__(self, sim: SimColumn) -> None:
        super().__init__(sim)
        self.optics.blanker.blank = lambda: time.sleep(30)


def test_an_autoscript_call_that_never_returns_ends_in_a_named_failure() -> None:
    column = AutoScriptColumn(client=_Hangs(SimColumn(seed=1)), timeout_s=0.1)
    with pytest.raises(RunFailed, match="AutoScript did not answer blank"):
        column.blank()


def test_a_tilt_is_read_in_degrees_and_a_single_tilt_holder_reads_beta_0() -> None:
    sim = SimColumn(scenario_with(Scenario(), {"tilt_deg": (6.9, -6.4)}), seed=1)
    column, _ = _door(sim)
    state = column.state()
    assert state.tilt_deg == pytest.approx({"alpha": 6.9, "beta": -6.4})
    single = SimClient(sim)
    position = single.specimen.stage.position
    position.b = None
    single.specimen = type("S", (), {"stage": type("St", (), {
        "position": position, "get_axis_limits": lambda _s, _a: type("L", (), {"min": -1, "max": 1})(),
    })()})()
    assert AutoScriptColumn(client=single).state().tilt_deg["beta"] == 0.0
