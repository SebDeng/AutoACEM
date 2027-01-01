"""That it stands alone, and that a profile says everything a column-specific number could."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import probetune
from probetune.cli import main
from probetune.profile import Profile, ProfileError

_SOURCE = Path(probetune.__file__).parent
_STDLIB = set(sys.stdlib_module_names)
#: Imported only inside the function that needs them, for a site or a person who has them.
_OPTIONAL_AT_CALL = {"matplotlib", "autoscript_tem_microscope_client"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_no_source_file_imports_autoacem() -> None:
    for path in _SOURCE.rglob("*.py"):
        assert not {m for m in _imports(path) if m.startswith("autoacem")}, path


def test_the_core_needs_only_numpy() -> None:
    allowed = _STDLIB | {"numpy", "probetune"} | _OPTIONAL_AT_CALL
    for path in _SOURCE.rglob("*.py"):
        if "gui" in path.parts:
            continue
        assert _imports(path) <= allowed, (path, _imports(path) - allowed)


def test_a_tune_runs_with_no_qt_and_no_autoacem_in_the_process(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "from probetune.cli import main\n"
        f"status = main(['tune', '--backend', 'sim', '--fresh', '--gui-idle', '--json', '--state-dir', {str(tmp_path)!r}, "
        "'--seed', '5', '--verify-n', '0'])\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'pyqtgraph', 'autoacem', "
        "'autoacem_optics')]\n"
        "assert status == 0 and not bad, (status, bad)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]


def test_the_simulator_keeps_its_files_apart_from_the_columns(tmp_path: Path, capsys) -> None:
    code = main(["tune", "--backend", "sim", "--fresh", "--gui-idle", "--json", "--state-dir",
                 str(tmp_path), "--seed", "2"])
    assert code == 0
    capsys.readouterr()
    assert (tmp_path / "sim" / "ledger.jsonl").exists()
    assert not (tmp_path / "ledger.jsonl").exists()
    assert not (tmp_path / "fast_offset.json").exists()


def test_the_simulator_can_rehearse_a_blind_injection_and_seals_it(tmp_path: Path, capsys) -> None:
    code = main(
        ["tune", "--backend", "sim", "--fresh", "--gui-idle", "--json", "--state-dir", str(tmp_path),
         "--seed", "2", "--inject", "C3=3,S3=1,D4=6,B4=15", "--measure-offset"]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "sealed in" in captured.err
    sealed = list((tmp_path / "sim" / "injections").glob("*.json"))
    assert len(sealed) == 1 and set(json.loads(sealed[0].read_text())) == {"C3", "S3", "D4", "B4"}


def test_a_real_corrector_refuses_an_injection(tmp_path: Path, capsys) -> None:
    code = main(
        ["tune", "--backend", "ceos", "--host", "127.0.0.1", "--port", "9", "--gui-idle",
         "--state-dir", str(tmp_path), "--inject", "S3=1"]
    )
    assert code == 2
    assert "for the simulator" in capsys.readouterr().err


# -- profiles -------------------------------------------------------------------------


def test_the_shipped_profile_holds_what_the_recorded_tunes_ran_under() -> None:
    p = Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")
    assert p.probe.alpha_rad == pytest.approx(0.03)
    assert p.gain["A1"] == 1.30 and p.gain["C1"] == 0.8
    assert p.sigma(0.5)["A1"] == pytest.approx(0.43e-9 * (0.7 / 0.5) ** 0.5)
    assert p.sigma()["A1"] == 0.43e-9
    assert p.sigma(0.5, 2.0)["A1"] == pytest.approx(0.86e-9)
    # Neither is written: a write of either moves the low orders with it.
    assert p.planner.never_write == ("S3", "B4")
    assert p.policy.max_step_m["B2"] == pytest.approx(150e-9)
    assert p.to_dict()["gain"]["A1"] == 1.30


def test_no_address_lives_in_a_shipped_profile() -> None:
    for path in (_SOURCE / "profiles").glob("*.toml"):
        text = path.read_text(encoding="utf-8")
        assert "192.168" not in text and "host" not in text, path


def test_a_local_policy_turns_it_on_and_only_the_policy(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nmeasure = "on"\nwrites = "on"\nsemantics = "compensate"\n')
    p = Profile.load("acem_spectra_ultra_300kv", policy=local)
    assert p.policy.writes == "on" and p.policy.max_step_m["A1"] == pytest.approx(50e-9)
    local.write_text('[gain]\nA1 = 9.0\n')
    with pytest.raises(ProfileError, match="holds .policy. only"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)
    local.write_text('[policy]\nmeasure = "on"\nno_such_setting = "on"\n')
    with pytest.raises(ProfileError, match="unknown .policy. key: no_such_setting"):
        Profile.load("acem_spectra_ultra_300kv", policy=local)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"typo": {}}, "unknown profile section"),
        ({"planner": {"never_writes": ["S3"]}}, "unknown .planner. key"),
        ({"probe": {"alpha_mrad": 30.0}}, "needs kv"),
        ({"gain": {"A1": -1.0}}, "gain.A1 is positive"),
        ({"policy": {"writes": "yes"}}, "policy.writes is one of"),
        ({"policy": {"max_step_m": {"Q9": 1e-9}}}, "not a writable term"),
        ({"tableau": {"probe_px": [25.0, 15.0]}}, "is a window"),
    ],
)
def test_a_profile_that_cannot_be_used_says_why(change: dict, match: str) -> None:
    base = {
        "probe": {"alpha_mrad": 30.0, "kv": 300.0},
        "noise_m": {k: 1e-9 for k in _NEEDED},
        "gain": {k: 1.0 for k in _NEEDED},
    }
    data = {**base, **change}
    if "gain" in change:
        data["gain"] = {**base["gain"], **change["gain"]}
    with pytest.raises(ProfileError, match=match):
        Profile.from_dict(data)


_NEEDED = ("A2", "B2", "A1", "C3", "S3", "A3", "D4", "B4", "A4", "WD", "C1")


def test_a_term_with_no_noise_or_gain_is_refused() -> None:
    p = Profile.load("acem_spectra_ultra_300kv")
    with pytest.raises(ProfileError, match="no noise or gain for A1"):
        replace(p, noise_m={k: v for k, v in p.noise_m.items() if k != "A1"})


def test_an_unknown_profile_says_so() -> None:
    with pytest.raises(ProfileError, match="no profile at"):
        Profile.load("nowhere")
