"""That it stands alone, that a profile says everything a column-specific number could, and the column's calls."""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import zonewalk
from zonewalk.backends.column import AutoScriptColumn
from zonewalk.errors import Refused, RunFailed
from zonewalk.profile import Profile, ProfileError

_SOURCE = Path(zonewalk.__file__).parent
_STDLIB = set(sys.stdlib_module_names)
#: Imported only inside the function that needs them, for the site that has them.
_AT_CALL = {"PIL", "autoscript_tem_microscope_client", "mcp_http"}
_PROFILE = _SOURCE / "profiles" / "acem_spectra_ultra_300kv.toml"


def _imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_the_core_needs_only_numpy() -> None:
    allowed = _STDLIB | {"numpy", "zonewalk"}
    for path in _SOURCE.rglob("*.py"):
        extra = _imports(path) - allowed
        assert extra <= _AT_CALL, (path, extra)
        if path.parent.name != "backends":
            assert not extra, (path, extra)


def _top_level_imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            out.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_what_a_site_supplies_is_imported_only_at_call() -> None:
    for path in _SOURCE.rglob("*.py"):
        assert not _top_level_imports(path) & _AT_CALL, path


def test_nothing_comes_from_autoacem_or_probetune(tmp_path: Path) -> None:
    for path in _SOURCE.rglob("*.py"):
        assert not {m for m in _imports(path) if m.startswith(("autoacem", "probetune"))}, path
    code = (
        "import sys\n"
        "from zonewalk.cli import main\n"
        f"status = main(['walk', '--backend', 'sim', '--fresh', '--json', '--state-dir', {str(tmp_path)!r}, "
        "'--current-pa', '74', '--budget', '1e9', '--seed', '3'])\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'pyqtgraph', 'autoacem', 'autoacem_optics', 'probetune', 'PIL')]\n"
        "assert status == 0 and not bad, (status, bad)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]


def _calls_in(path: Path) -> dict[str, list[str]]:
    """Each function of a file, and the attribute calls it makes."""
    out: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef):
            out[node.name] = [
                c.func.attr for c in ast.walk(node) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            ]
    return out


def test_the_stage_moves_only_where_it_should() -> None:
    """Tilt and Z go out, each through one function of the column backend: x, y and Z
    relative, a tilt absolute and one axis at a time. Nothing else in the package moves a stage."""
    for path in _SOURCE.rglob("*.py"):
        calls = _calls_in(path)
        for name, attrs in calls.items():
            for attr in ("relative_move", "absolute_move", "relative_move_safe", "absolute_move_safe"):
                if attr in attrs:
                    assert path.name == "column.py", (path, name)
                    assert (name, attr) in (
                        ("move_stage", "relative_move"), ("move_z", "relative_move"), ("tilt", "absolute_move")
                    ), (name, attr)
    column = (_SOURCE / "backends" / "column.py").read_text(encoding="utf-8")
    assert column.count("StagePosition(") == 1  # one place builds a vendor position
    assert "self._position(x=dx_um * 1e-6, y=dy_um * 1e-6)" in column
    assert "self._position(z=dz_um * 1e-6)" in column


def test_the_only_camera_read_raw_is_the_flucam() -> None:
    """A STEM probe is far more than a camera such as the Ceta may take: the camera's name is a literal, never a parameter."""
    for path in _SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "acquire_camera_image":
                assert path.name == "column.py"
                assert isinstance(node.args[0], ast.Name) and node.args[0].id == "FLUCAM"
    from zonewalk.backends import column

    assert column.FLUCAM == "Flucam" and column.FLUCAM_PX == 1024


# -- profiles ------------------------------------------------------------------------------------


def test_every_number_shipped_carries_its_source() -> None:
    table = ""
    for raw in _PROFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("["):
            table = line
        if table == "[open]" or not line or line.startswith(("#", "[")):
            continue
        if "=" in line and table not in ("[profile]", "[policy]"):
            key = line.split("=")[0].strip()
            if key == "stage_map":  # its source is the comment over it
                continue
            assert "#" in line, f"{table} {key} has no source"


def test_the_shipped_policy_is_off() -> None:
    p = Profile.load("acem_spectra_ultra_300kv")
    assert (p.policy.looks, p.policy.parks, p.policy.stage_moves, p.policy.tilts) == ("off",) * 4
    assert p.policy.camera == "smartcam"
    assert p.policy.confirmed == ()


def test_tilt_items_are_asked_only_of_a_tilt_and_flucam_items_of_a_flucam_look() -> None:
    p = Profile.load("acem_spectra_ultra_300kv")
    walk = p.unconfirmed(stage_moves=False, tilts=False, flucam=False)
    assert not [k for k in walk if k.startswith(("tilt_", "flucam_", "stage_"))]
    tilt = p.unconfirmed()
    assert {"tilt_lateral_shift", "tilt_first_run_watched", "flucam_haadf_retract_insert"} <= set(tilt)


def test_a_camera_is_smartcam_or_flucam(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\ncamera = "ceta"\n', encoding="utf-8")
    with pytest.raises(ProfileError, match="smartcam or flucam"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


def test_no_address_lives_in_a_shipped_profile() -> None:
    for path in (_SOURCE / "profiles").glob("*.toml"):
        text = path.read_text(encoding="utf-8")
        assert "192.168" not in text and "host" not in text, path


def test_a_local_policy_turns_it_on_and_only_the_policy(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nlooks = "on"\nconfirmed = ["stage_move_cap"]\n', encoding="utf-8")
    p = Profile.load("acem_spectra_ultra_300kv", policy=local)
    assert p.policy.looks == "on" and p.policy.parks == "off"
    assert "stage_move_cap" not in p.unconfirmed()
    assert "stage_first_run_watched" in p.unconfirmed()
    assert "stage_first_run_watched" not in p.unconfirmed(stage_moves=False)
    local.write_text("[walk]\nreach_nm = 9e9\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="holds .policy. only"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


def test_confirming_what_is_not_open_is_refused(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nconfirmed = ["anything_goes"]\n', encoding="utf-8")
    with pytest.raises(ProfileError, match="anything_goes"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


def test_a_policy_is_on_or_off(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nlooks = "maybe"\n', encoding="utf-8")
    with pytest.raises(ProfileError, match="on or off"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


def _copy_with(tmp_path: Path, old: str, new: str) -> Path:
    text = _PROFILE.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "p.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_a_misspelt_cap_does_not_pass_as_no_cap(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="max_mov_um"):
        Profile.load(_copy_with(tmp_path, "max_move_um =", "max_mov_um ="))


def test_a_number_left_out_is_refused(tmp_path: Path) -> None:
    text = "\n".join(
        line for line in _PROFILE.read_text(encoding="utf-8").splitlines()
        if not line.startswith("reach_nm")
    )
    path = tmp_path / "p.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ProfileError, match="reach_nm"):
        Profile.load(path)


def test_an_unknown_section_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.toml"
    path.write_text(_PROFILE.read_text(encoding="utf-8") + "\n[tilts]\nmax = 30\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="tilts"):
        Profile.load(path)


def test_a_cap_is_positive(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="positive"):
        Profile.load(_copy_with(tmp_path, "reach_nm = 1500.0", "reach_nm = -1500.0"))


def test_the_record_never_holds_the_address() -> None:
    p = Profile.load("acem_spectra_ultra_300kv")
    with_host = replace(p, policy=replace(p.policy, host="10.0.0.9"))
    assert "10.0.0.9" not in str(with_host.to_dict())


def test_the_shipped_numbers_are_the_measured_ones() -> None:
    p = tomllib.loads(_PROFILE.read_text(encoding="utf-8"))
    assert p["walk"]["field_nm"] == 5560.0
    assert p["camera"]["alpha_mrad"] == 30.0
    assert p["limits"] == {"alpha_deg": 35.0}  # the holder's rating, enforced
    assert p["tilt"]["max_step_deg"] == 3.0 and p["tilt"]["tol_deg"] == 0.2  # the step and the tolerance
    assert p["tilt"]["map_alpha_px_per_deg"] == [16.0, 38.0]  # by patch match
    assert p["tilt"]["beta_axis_x_um"] == 21.0  # from 12 Z scans on two lamellae


# -- the column's calls, on a stand-in ------------------------------------------------------------


class _Position:
    def __init__(self, **axes: float) -> None:
        self.__dict__.update(axes)


class _FakeClient:
    """Only what AutoScript was seen to do: nothing here reaches a microscope."""

    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.structures = SimpleNamespace(StagePosition=_Position)
        client = self

        class _Blanker:
            is_beam_blanked = True

            def blank(self) -> None:
                client.calls.append("blank")
                self.is_beam_blanked = True

            def unblank(self) -> None:
                client.calls.append("unblank")
                self.is_beam_blanked = False

        self.optics = SimpleNamespace(
            blanker=_Blanker(),
            optical_mode=SimpleNamespace(value="Stem"),
            scan_rotation=0.0,
            scan_field_of_view=5.56e-6,
            paused_scan_beam_position=SimpleNamespace(x=0.25, y=0.75),
        )
        self.vacuum = SimpleNamespace(
            state="Ready", column_valves=SimpleNamespace(state=SimpleNamespace(value="Opened"))
        )

        class _Stage:
            position = SimpleNamespace(x=30e-6, y=338e-6, z=1e-6, a=np.radians(-4.0), b=None)

            def get_axis_limits(self, axis: str) -> Any:
                if axis in ("y", "b"):
                    raise RuntimeError("no answer")
                size = 1.398 if axis == "a" else 1e-3
                return SimpleNamespace(min=-size, max=size)

            def relative_move(self, position: Any) -> None:
                client.calls.append(("move", *(getattr(position, k, None) for k in "xyzab")))

            def absolute_move(self, position: Any) -> None:
                client.calls.append(("goto", *(getattr(position, k, None) for k in "xyzab")))

        self.specimen = SimpleNamespace(stage=_Stage())

        class _Acquisition:
            def acquire_stem_images(self, names: list[str], px: int, dwell: float) -> list[Any]:
                client.calls.append(("scan", names, px, dwell))
                data = np.arange(px * px, dtype=np.uint16).reshape(px, px)
                return [SimpleNamespace(data=data)]

            def acquire_camera_image(self, camera: str, size: int, exposure: float) -> Any:
                client.calls.append(("camera", camera, size, exposure))
                return SimpleNamespace(data=np.full((size, size), 7, dtype=np.uint16))

        self.acquisition = _Acquisition()

        class _Detector:
            insertion_state = "Inserted"

            def retract(self) -> None:
                client.calls.append("haadf out")
                self.insertion_state = "Retracted"

            def insert(self) -> None:
                client.calls.append("haadf in")
                self.insertion_state = "Inserted"

        haadf = _Detector()

        def scanning_detector(name: str) -> Any:
            client.calls.append(("detector", name))
            return haadf

        self.detectors = SimpleNamespace(
            get_scanning_detector=scanning_detector, screen=SimpleNamespace(position="Inserted")
        )


def _column(shipped: Profile, **kw: Any) -> tuple[AutoScriptColumn, _FakeClient]:
    client = _FakeClient()
    return AutoScriptColumn(shipped, client=client, camera=SimpleNamespace(frame=None), **kw), client


def test_a_column_with_no_host_is_refused_before_it_tries(shipped: Profile) -> None:
    with pytest.raises(Refused, match="no host"):
        AutoScriptColumn(shipped)


def test_the_frame_rows_are_flipped_as_the_adapters_are(shipped: Profile) -> None:
    """The stage map and the park's y were measured on frames flipped this way (``scan_flip_y``)."""
    column, client = _column(shipped)
    image = column.scan(4, 1e-6)
    assert ("scan", ["HAADF"], 4, 1e-6) in client.calls
    assert image[0, 0] == 12 and image[-1, 0] == 0


def test_the_state_is_read_in_the_tools_units(shipped: Profile) -> None:
    column, _ = _column(shipped)
    state = column.state()
    assert state.optical_mode == "Stem"
    assert state.vacuum == "Ready"
    assert state.valves == "Opened"
    assert state.field_nm == pytest.approx(5560.0)
    assert state.park == (0.25, 0.75)
    assert state.stage_um == pytest.approx({"x": 30.0, "y": 338.0, "z": 1.0})
    assert state.tilt_deg["alpha"] == pytest.approx(-4.0)
    assert state.tilt_deg["beta"] == 0.0  # a single-tilt holder


def test_an_axis_the_column_will_not_answer_for_is_left_out(shipped: Profile) -> None:
    column, _ = _column(shipped)
    assert set(column.state().stage_limits_um) == {"x", "z"}  # y would not answer
    assert set(column.state().tilt_limits_deg) == {"alpha"}  # nor would b, on a single-tilt holder
    assert column.state().tilt_limits_deg["alpha"][1] == pytest.approx(80.1, abs=0.01)


def test_a_stage_move_is_relative_and_in_x_and_y_only(shipped: Profile) -> None:
    column, client = _column(shipped)
    column.move_stage(1.5, -0.25)
    assert ("move", pytest.approx(1.5e-6), pytest.approx(-0.25e-6), None, None, None) in client.calls


def test_a_z_move_is_relative_and_in_z_only(shipped: Profile) -> None:
    column, client = _column(shipped)
    column.move_z(-12.5)
    assert client.calls == [("move", None, None, pytest.approx(-12.5e-6), None, None)]


def test_a_tilt_is_absolute_one_axis_in_radians(shipped: Profile) -> None:
    column, client = _column(shipped)
    column.tilt(alpha_deg=6.9)
    column.tilt(beta_deg=-6.4)
    assert client.calls == [
        ("goto", None, None, None, pytest.approx(np.radians(6.9)), None),
        ("goto", None, None, None, None, pytest.approx(np.radians(-6.4))),
    ]
    for both in ({"alpha_deg": 1.0, "beta_deg": 1.0}, {}):
        with pytest.raises(Refused, match="one axis"):
            column.tilt(**both)
    assert len(client.calls) == 2


def test_the_flucam_frame_is_the_flucam_at_1024(shipped: Profile) -> None:
    column, client = _column(shipped)
    frame = column.flucam_frame(0.25)
    assert client.calls == [("camera", "Flucam", 1024, 0.25)]
    assert frame.shape == (1024, 1024) and frame.dtype == float


def test_the_haadf_detector_goes_and_reads_back(shipped: Profile) -> None:
    column, client = _column(shipped)
    assert column.haadf_inserted() is True
    column.retract_haadf()
    assert column.haadf_inserted() is False
    column.insert_haadf()
    assert column.haadf_inserted() is True
    assert ("detector", "HAADF") in client.calls and "haadf out" in client.calls and "haadf in" in client.calls
    state = column.state()
    assert state.haadf_inserted is True and state.screen_inserted is True
    client.detectors.get_scanning_detector("HAADF").insertion_state = "Retracting"
    assert column.haadf_inserted() is None  # moving is not in


def test_a_park_writes_the_vendors_attribute(shipped: Profile) -> None:
    column, client = _column(shipped)
    column.set_park(0.1, 0.2)
    assert client.optics.paused_scan_beam_position == (0.1, 0.2)


def test_the_blanker_goes_through_and_reads_back(shipped: Profile) -> None:
    column, client = _column(shipped)
    column.unblank()
    assert column.is_blanked() is False
    column.blank()
    assert column.is_blanked() is True
    assert client.calls == ["unblank", "blank"]


def test_a_call_that_does_not_come_back_is_named(shipped: Profile) -> None:
    import threading

    column, client = _column(shipped, timeout_s=0.1)
    gate = threading.Event()
    client.optics.blanker.blank = gate.wait
    try:
        with pytest.raises(RunFailed, match="did not answer blank"):
            column.blank()
    finally:
        gate.set()


def test_a_connection_message_cannot_reach_stdout(shipped: Profile, capsys, monkeypatch) -> None:
    class _Loud:
        def __init__(self) -> None:
            print("Client connecting...")

        def connect(self, host: str, port: int) -> None:
            print(f"Client connected to {host}")

    module = SimpleNamespace(TemMicroscopeClient=_Loud)
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", module)
    on = replace(shipped, policy=replace(shipped.policy, host="10.0.0.9"))
    AutoScriptColumn(on, camera=SimpleNamespace(frame=None))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Client connected" in captured.err
