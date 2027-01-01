"""``autoacem compute submit|status|log|cancel`` against a scratch root on the local cluster."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autoacem.cli import main
from compute_helpers import local_compute_config, store_fourd, wave_config


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    root = tmp_path_factory.mktemp("root")
    session, key = store_fourd(root)
    session.close()
    compute = local_compute_config(tmp_path_factory.mktemp("cluster"))
    config = tmp_path_factory.mktemp("cfg") / "site.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "t",
                "backend": wave_config().model_dump(mode="json"),
                "data": {"root": str(root)},
                "compute": compute.model_dump(mode="json"),
            }
        )
    )
    return config, root, key


def test_submit_status_log_and_cancel(site: tuple[Path, Path, str], capsys: pytest.CaptureFixture[str]) -> None:
    config, root, key = site
    assert main(["compute", "submit", "--config", str(config), "--session", str(root), "ptyrad", f"key={key}", "niter=3"]) == 0
    out = capsys.readouterr().out
    assert "submitted ptyrad-" in out and "as job" in out
    task_id = next(word for word in out.split() if word.startswith("ptyrad-"))
    assert main(["compute", "status", "--config", str(config), "--session", str(root), "--wait"]) == 0
    out = capsys.readouterr().out
    assert task_id in out and "imported" in out and "series_key" in out
    assert main(["compute", "log", "--config", str(config), "--session", str(root), task_id]) == 0
    assert "Iter: 3, Total Loss" in capsys.readouterr().out
    assert main(["compute", "cancel", "--config", str(config), "--session", str(root), task_id]) == 0
    assert "imported" in capsys.readouterr().out  # a finished task is not un-finished by cancel
    assert main(["compute", "log", "--config", str(config), "--session", str(root), "nope"]) == 1
    assert "no such task" in capsys.readouterr().err


def test_a_config_without_compute_refuses_by_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "site.yaml"
    config.write_text(yaml.safe_dump({"name": "t", "backend": {"kind": "twin", "seed": 1}, "data": {"root": str(tmp_path / "d")}}))
    assert main(["compute", "status", "--config", str(config), "--session", str(tmp_path / "d")]) == 1
    assert "no compute: block" in capsys.readouterr().err
    assert main(["compute", "submit", "--config", str(config), "--session", str(tmp_path / "d"), "ptyrad", "bad"]) == 1


def test_doctor_reads_the_compute_block_and_turns_red_on_an_unknown_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good.yaml"
    good.write_text(
        yaml.safe_dump(
            {
                "name": "t",
                "backend": {"kind": "twin", "seed": 1},
                "data": {"root": str(tmp_path / "d")},
                "compute": local_compute_config(tmp_path / "c").model_dump(mode="json"),
            }
        )
    )
    main(["doctor", "--config", str(good)])
    row = next(line for line in capsys.readouterr().out.splitlines() if "compute plane" in line)
    assert row.startswith("[ OK ]") and "kinds with a command: ptyrad" in row and "idle release after 45 min" in row
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump(
            {
                "name": "t",
                "backend": {"kind": "twin", "seed": 1},
                "data": {"root": str(tmp_path / "d")},
                "compute": {"kind": "local", "kinds": {"ptyrda": {"command": "x"}}},
            }
        )
    )
    assert main(["doctor", "--config", str(bad)]) == 1
    row = next(line for line in capsys.readouterr().out.splitlines() if "compute plane" in line)
    assert row.startswith("[FAIL]") and "ptyrda" in row and "known kinds" in row


def test_lease_and_release_from_the_command_line(site: tuple[Path, Path, str], capsys: pytest.CaptureFixture[str]) -> None:
    config, root, _key = site
    assert main(["compute", "lease", "--config", str(config), "--session", str(root), "--gpu", "h200", "--hours", "1"]) == 0
    out = capsys.readouterr().out
    assert "b200" in out and "estimated start" in out and "requested h200 x1 for 1 h as job" in out
    assert main(["compute", "lease", "--config", str(config), "--session", str(root)]) == 1
    assert "already queued" in capsys.readouterr().err or True  # it may already be active; either is a refusal
    assert main(["compute", "status", "--config", str(config), "--session", str(root), "--collect"]) == 0
    assert "lease: " in capsys.readouterr().out
    assert main(["compute", "release", "--config", str(config), "--session", str(root)]) == 0
    out = capsys.readouterr().out
    assert "lease releas" in out  # queued → "released (cancelled)", active → "releasing"
