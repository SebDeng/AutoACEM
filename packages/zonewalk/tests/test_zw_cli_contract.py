"""The contract for an agent tool, through the command line itself."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from zonewalk.cli import main


def _run(capsys, *argv: str) -> tuple[int, dict[str, Any]]:
    code = main([*argv, "--json"])
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1, captured.out  # exactly one object, whatever happens
    return code, json.loads(lines[0])


def _sim(tmp_path: Path, command: str, *more: str) -> tuple[str, ...]:
    return (command, "--backend", "sim", "--state-dir", str(tmp_path), *more)


DOSE = ("--current-pa", "74", "--budget", "1e9")


def test_a_walk_then_a_centring_in_separate_processes(tmp_path: Path, capsys) -> None:
    """As an agent runs it: each a process of its own, the simulator's state carried between them."""
    code, walked = _run(capsys, *_sim(tmp_path, "walk", *DOSE, "--seed", "3", "--fresh"))
    assert code == 0 and walked["status"] == "done", walked["reason"]
    assert walked["zone"]["target"]["nearest_look_nm"] >= 25.0
    kept = list(Path(walked["record"]).parent.glob(f"{walked['run']}_frames/*.npy"))
    assert len(kept) == walked["dose"]["looks"]  # each look's pixels, beside the record
    code, centred = _run(capsys, *_sim(tmp_path, "centre", *DOSE))
    assert code == 0 and centred["status"] == "done", centred["reason"]
    assert centred["residual_nm"] <= 30.0
    assert centred["left"]["probe_from_field_centre_nm"][0] == pytest.approx(0.0, abs=31.0)
    # The ledger came along: the burns are off the field's centre, and they are counted.
    assert centred["left"]["nearest_look_nm"] >= 15.0
    assert centred["dose"]["peak_e_per_a2"] > 5e6
    code, look = _run(capsys, *_sim(tmp_path, "status"))
    assert look["state"]["stage_um"] == centred["left"]["stage_um"]


@pytest.mark.parametrize("command", ["status", "look", "walk", "centre", "tilt"])
def test_no_command_defaults_to_a_backend(capsys, command: str) -> None:
    code, out = _run(capsys, command, *([] if command == "status" else DOSE))
    assert code == 2 and out["status"] == "refused"
    assert "backend" in out["reason"]


@pytest.mark.parametrize("missing", ["--current-pa", "--budget"])
def test_the_current_and_the_budget_have_no_default(tmp_path: Path, capsys, missing: str) -> None:
    given = ("--budget", "1e9") if missing == "--current-pa" else ("--current-pa", "74")
    code, out = _run(capsys, *_sim(tmp_path, "look", *given))
    assert code == 2 and out["status"] == "refused"
    assert missing in out["reason"]
    assert not (tmp_path / "sim" / "runs").exists()


def test_a_bad_budget_is_refused(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "look", "--current-pa", "74", "--budget", "-1"))
    assert code == 2 and out["status"] == "refused"
    code, out = _run(capsys, *_sim(tmp_path, "look", "--current-pa", "x", "--budget", "1"))
    assert code == 2 and out["status"] == "refused"


def test_a_budget_under_a_look_is_refused_with_its_arithmetic(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "walk", "--current-pa", "74", "--budget", "3000"))
    assert code == 2 and out["status"] == "refused"
    assert "e/A^2" in out["reason"] and "3e+03" in out["reason"]


def test_status_names_the_stop_file_and_it_stops(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "status"))
    assert code == 0 and out["status"] == "done"
    stop = Path(out["stop_file"])
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text("", encoding="utf-8")
    code, out = _run(capsys, *_sim(tmp_path, "status"))
    assert code == 2 and "stop file" in out["reason"]
    code, out = _run(capsys, *_sim(tmp_path, "walk", *DOSE))
    assert code == 2 and out["status"] == "refused" and "stop file" in out["reason"]


def test_status_gives_no_dose(tmp_path: Path, capsys) -> None:
    _run(capsys, *_sim(tmp_path, "status"))
    assert not (tmp_path / "sim" / "dose.jsonl").exists()
    assert not (tmp_path / "sim" / "runs").exists()


def test_a_failure_still_prints_one_object_and_exits_2(tmp_path: Path, capsys, monkeypatch) -> None:
    from zonewalk import cli

    def boom(*a: Any, **k: Any) -> None:
        raise ValueError("something nobody thought of")

    monkeypatch.setattr(cli, "run_command", boom)
    code, out = _run(capsys, *_sim(tmp_path, "look", *DOSE))
    assert code == 2 and out["status"] == "failed"
    assert "something nobody thought of" in out["reason"]


def test_human_output_says_the_same_thing(tmp_path: Path, capsys) -> None:
    code = main(list(_sim(tmp_path, "look", *DOSE, "--seed", "3")))
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("done:")
    assert "left:" in out and "record:" in out


# -- a column, with no column ------------------------------------------------------------------------


def _column(tmp_path: Path, command: str, *more: str) -> tuple[str, ...]:
    return (command, "--backend", "column", "--state-dir", str(tmp_path), *more)


def test_the_shipped_policy_refuses_a_column_without_connecting(tmp_path: Path, capsys, monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", None)  # an import would raise
    for command in ("look", "walk", "centre", "tilt"):
        code, out = _run(capsys, *_column(tmp_path, command, *DOSE))
        assert code == 2 and out["status"] == "refused", out
        assert "shipped policy is off" in out["reason"]
    assert not (tmp_path / "column" / "runs").exists()


def _policy(tmp_path: Path, text: str) -> str:
    path = tmp_path / "local.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_a_policy_with_open_limits_unconfirmed_is_refused(tmp_path: Path, capsys) -> None:
    policy = _policy(tmp_path, '[policy]\nlooks = "on"\nparks = "on"\nstage_moves = "on"\nhost = "x"\n')
    code, out = _run(capsys, *_column(tmp_path, "walk", *DOSE, "--policy", policy))
    assert code == 2 and out["status"] == "refused"
    assert "stop and ask" in out["reason"]
    assert "smartcam_under_parked_disc" in out["reason"]
    assert "stage_" not in out["reason"]  # a walk does not move the stage
    code, out = _run(capsys, *_column(tmp_path, "centre", *DOSE, "--policy", policy))
    assert code == 2 and "stage_move_cap" in out["reason"]


def test_status_on_a_column_lists_what_nobody_has_said(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_column(tmp_path, "status"))
    assert code == 2 and out["status"] == "refused"
    assert "no host" in out["reason"]
    assert "stage_move_cap" in out["open_limits"]
    assert "plain_disc_threshold" in out["open_limits"]
    assert all(out["open_limits"].values())


def test_look_needs_only_looks_on(tmp_path: Path, capsys) -> None:
    policy = _policy(tmp_path, '[policy]\nlooks = "on"\n')
    code, out = _run(capsys, *_column(tmp_path, "centre", *DOSE, "--policy", policy))
    assert code == 2 and "parks" in out["reason"]


def test_a_tilt_needs_its_own_switch_and_its_own_open_items(tmp_path: Path, capsys, monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", None)  # an import would raise
    walk_on = '[policy]\nlooks = "on"\nparks = "on"\nstage_moves = "on"\nhost = "x"\n'
    code, out = _run(capsys, *_column(tmp_path, "tilt", *DOSE, "--policy", _policy(tmp_path, walk_on)))
    assert code == 2 and "policy.tilts is off" in out["reason"]
    tilts_on = walk_on + 'tilts = "on"\n'
    code, out = _run(capsys, *_column(tmp_path, "tilt", *DOSE, "--policy", _policy(tmp_path, tilts_on)))
    assert code == 2 and "stop and ask" in out["reason"]
    for item in ("tilt_lateral_shift", "tilt_first_run_watched", "flucam_haadf_retract_insert", "stage_move_cap"):
        assert item in out["reason"], item
    code, out = _run(capsys, *_column(tmp_path, "walk", *DOSE, "--policy", _policy(tmp_path, tilts_on)))
    assert "tilt_" not in out["reason"] and "flucam_" not in out["reason"]
    assert not (tmp_path / "column" / "runs").exists()


def test_a_flucam_look_asks_the_flucam_items(tmp_path: Path, capsys) -> None:
    policy = _policy(tmp_path, '[policy]\nlooks = "on"\ncamera = "flucam"\nhost = "x"\n')
    code, out = _run(capsys, *_column(tmp_path, "look", *DOSE, "--policy", policy))
    assert code == 2 and "flucam_under_parked_probe" in out["reason"] and "tilt_" not in out["reason"]


def test_a_tilt_on_the_simulator_with_a_short_exposure(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "tilt", *DOSE, "--fresh", "--seed", "3", "--exposure-s", "0.1"))
    assert code == 0 and out["status"] == "done", out["reason"]
    assert out["left"]["blanked"] is True and out["left"]["haadf_inserted"] is True
    assert all(v == pytest.approx(0.3) for v in out["dose"]["look_open_s_each"])  # 0.1 s and the camera's 0.2
    lines = Path(out["record"]).read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["profile"]["flucam"]["exposure_s"] == 0.1


@pytest.mark.parametrize("seconds", ["0", "-1", "2.5"])
def test_an_exposure_out_of_range_is_refused(tmp_path: Path, capsys, seconds: str) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "look", *DOSE, "--exposure-s", seconds))
    assert code == 2 and out["status"] == "refused" and "--exposure-s" in out["reason"]


def test_pole_reads_a_look_kept_in_a_file(tmp_path: Path, capsys) -> None:
    import numpy as np

    with np.load(Path(__file__).parent / "data" / "flucam_looks_2026-11-05.npz") as stored:
        star, control = stored["204004_raw_a1b0_noHAADF"], stored["203914_raw_a1b0"]
    np.save(tmp_path / "star.npy", star)
    np.savez_compressed(tmp_path / "control.npz", look=control)
    code, out = _run(capsys, "pole", str(tmp_path / "star.npy"))
    assert code == 0 and out["status"] == "done"
    assert out["look"]["pole_px"] == pytest.approx([95.0, -159.25], abs=2.0)  # half size: a fixture
    assert out["look"]["off_deg"] == pytest.approx(9.0, abs=0.5)  # the scale follows the frame's size
    code, out = _run(capsys, "pole", str(tmp_path / "control.npz"))
    assert code == 2 and out["status"] == "failed" and "HAADF" in out["reason"]
    code, out = _run(capsys, "pole", str(tmp_path / "none.npy"))
    assert code == 2 and out["status"] == "refused"


def test_simulator_flags_are_refused_on_a_column(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_column(tmp_path, "look", *DOSE, "--fresh"))
    assert code == 2 and "simulator" in out["reason"]
    code, out = _run(capsys, *_column(tmp_path, "look", *DOSE, "--seed", "1"))
    assert code == 2 and "simulator" in out["reason"]


def test_an_unknown_key_in_a_policy_is_refused(tmp_path: Path, capsys) -> None:
    policy = _policy(tmp_path, '[policy]\nstage_moves_cap = 3\n')
    code, out = _run(capsys, *_sim(tmp_path, "status", "--policy", policy))
    assert code == 2 and out["status"] == "refused"
    assert "stage_moves_cap" in out["reason"]


def test_a_missing_policy_file_is_refused(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "status", "--policy", str(tmp_path / "none.toml")))
    assert code == 2 and "no policy file" in out["reason"]


def test_a_missing_profile_is_refused(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, *_sim(tmp_path, "status", "--profile", "nothing_here"))
    assert code == 2 and "no profile" in out["reason"]
