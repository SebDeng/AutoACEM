"""The command line and the report, on the simulator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from probetune.cli import main
from probetune.record import RunModel, Tail, read_events
from probetune.report import compare, landing, run_report


def _state(tmp_path: Path) -> list[str]:
    # The simulator's scenario goes with the first entry's gains. With the second's WD gain of 0.77, the
    # scenario's WD needs 17 mrad sent, over the 15 mrad cap.
    return ["--backend", "sim", "--state-dir", str(tmp_path / "state"), "--seed", "3",
            "--response", "2026-11-03"]


def _dir(tmp_path: Path) -> list[str]:
    return ["--state-dir", str(tmp_path / "state")]


def _tune(tmp_path: Path, *extra: str, capsys=None) -> dict:
    code = main(["tune", "--fresh", "--gui-idle", "--json", *_state(tmp_path), *extra])
    assert code == 0
    assert capsys is not None
    return json.loads(capsys.readouterr().out)


def test_a_tune_from_the_command_line(tmp_path: Path, capsys) -> None:
    result = _tune(tmp_path, capsys=capsys)
    assert result["status"] == "done"
    assert Path(result["record"]).exists()
    assert result["checks"]["mean_d50_pm"] < 70


def test_the_ledger_and_undo_and_rebase(tmp_path: Path, capsys) -> None:
    result = _tune(tmp_path, capsys=capsys)
    assert result["writes"] > 0
    assert main(["undo", "--gui-idle", *_state(tmp_path)]) == 0
    assert "undid ledger" in capsys.readouterr().out
    assert main(["ledger", *_state(tmp_path)]) == 0
    assert "outstanding" in capsys.readouterr().out
    assert main(["rebase", "reloaded for the test", *_state(tmp_path)]) == 0
    assert "rebased" in capsys.readouterr().out
    assert main(["undo", "--all", "--gui-idle", *_state(tmp_path)]) == 0
    assert "nothing is open" in capsys.readouterr().out


def test_a_tune_without_the_operators_word_is_refused(tmp_path: Path, capsys) -> None:
    assert main(["tune", "--fresh", *_state(tmp_path)]) == 2
    assert "S-CORR GUI" in capsys.readouterr().err


def test_the_real_backend_needs_an_address(tmp_path: Path, capsys) -> None:
    assert main(["status", "--backend", "ceos", *_dir(tmp_path)]) == 2
    assert "--host" in capsys.readouterr().err


def test_a_shipped_profile_cannot_measure_on_the_real_backend(tmp_path: Path, capsys) -> None:
    code = main(
        ["tune", "--backend", "ceos", "--host", "127.0.0.1", "--port", "9", "--gui-idle",
         "--exposure-set", *_dir(tmp_path)]
    )
    assert code == 2
    assert "policy.measure is off" in capsys.readouterr().err


def test_status_says_what_is_true(tmp_path: Path, capsys) -> None:
    assert main(["status", "--json", *_state(tmp_path)]) == 0
    checks = {c["name"]: c for c in json.loads(capsys.readouterr().out)}
    assert checks["STEM"]["ok"] and checks["writes"]["ok"]


def test_a_check_writes_nothing(tmp_path: Path, capsys) -> None:
    assert main(["check", "-n", "2", "--json", *_state(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["writes"] == 0 and result["checks"]["n"] == 2


def test_the_report_tells_a_run(tmp_path: Path, capsys) -> None:
    result = _tune(tmp_path, capsys=capsys)
    assert main(["report", result["record"]]) == 0
    text = capsys.readouterr().out
    assert "D50 pm" in text and "checks:" in text and "the tune:" in text
    assert "profile: ACEM Spectra Ultra" in text
    model = RunModel.from_file(Path(result["record"]))
    assert "S1" in run_report(model)


def test_the_report_compares_runs_and_judges_landings(tmp_path: Path, capsys) -> None:
    records = [_tune(tmp_path, capsys=capsys)["record"] for _ in range(2)]
    models = [(Path(r).stem, RunModel.from_file(Path(r))) for r in records]
    table = compare(models)
    assert table.count(" quick ") == 2
    text = landing(m for _, m in models)
    # The first step carries the scenario's kick; a later one lands within noise.
    first_a2 = next(line for line in text.splitlines() if line.startswith("first  A2"))
    assert "(" in first_a2
    assert "later" in text


def test_a_figure_needs_matplotlib_or_says_so(tmp_path: Path, capsys) -> None:
    pytest.importorskip("matplotlib")
    result = _tune(tmp_path, capsys=capsys)
    out = tmp_path / "d50.png"
    assert main(["report", result["record"], "--figure", str(out)]) == 0
    assert out.stat().st_size > 1000


def test_a_tail_reads_only_whole_lines(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    tail = Tail(path)
    assert tail.poll() == []
    path.write_text('{"event": "a"}\n{"event": "b"', encoding="utf-8")
    assert [e["event"] for e in tail.poll()] == ["a"]
    with path.open("a", encoding="utf-8") as fh:
        fh.write('}\n{"event": "c"}\n')
    assert [e["event"] for e in tail.poll()] == ["b", "c"]
    assert [e["event"] for e in read_events(path)] == ["a", "b", "c"]
