"""CLI tests: doctor self-check and an end-to-end twin run, all in-process."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from autoacem.cli import main
from autoacem.data.store import DataStore
from autoacem.survey_contract import SurveyContract, contract_digest


def _write_config(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "outputs"
    cfg = tmp_path / "site.yaml"
    cfg.write_text(
        "name: cli-twin\n"
        "backend:\n"
        "  kind: twin\n"
        "  seed: 3\n"
        "  particle_count: 200\n"
        "survey:\n"
        "  revision: cli-test-v1\n"
        "  stage_envelope:\n"
        "    center_x_m: 0.0\n"
        "    center_y_m: 0.0\n"
        "    radius_m: 0.00099\n"
        "  budget:\n"
        "    default_total_frames: 80\n"
        "    maximum_total_frames: 400\n"
        "data:\n"
        f'  root: "{root.as_posix()}"\n',
        encoding="utf-8",
    )
    return cfg, root


def test_python_dash_m_reaches_the_cli() -> None:
    """Desktop launchers start the console as ``pythonw -m autoacem``.

    ``pythonw`` has no console window to flash, which is the whole point of a
    double-click icon — but it only works if the package is runnable as a
    module. The entry must be the same ``main`` the ``autoacem`` script uses.
    """
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "autoacem", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,  # the return code is the assertion, not an exception
    )
    assert completed.returncode == 0
    assert "search-lab" in completed.stdout
    assert "console" in completed.stdout


def test_doctor_passes_without_config(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[ OK ]" in out
    assert "[FAIL]" not in out
    assert "workflow navigator:" in out


def test_doctor_fails_cleanly_on_missing_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["doctor", "--config", str(tmp_path / "missing.yaml")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[FAIL]" in out


def test_doctor_passes_with_valid_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    rc = main(["doctor", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[FAIL]" not in out


def test_run_single_haadf_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, root = _write_config(tmp_path)
    rc = main(
        ["run", "--config", str(cfg), "--recipe", "single_haadf", "--param", "size_px=64"]
    )
    captured = capsys.readouterr()
    assert rc == 0
    out = captured.out
    payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert payload["recipe"] == "single_haadf"
    assert payload["succeeded"] is True
    assert len(payload["data_keys"]) == 1
    key = payload["data_keys"][0]
    assert key.startswith("single-haadf-")
    assert (root / "acquisitions" / f"{key}.h5").is_file()

    (frame,) = DataStore(root).get_frames(key)
    assert frame.data.shape == (64, 64)  # --param size_px=64 was applied
    assert frame.data.dtype == np.uint16

    log = root / "logs" / "events.jsonl"
    assert log.is_file()
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
    kinds = {r["kind"] for r in records}
    assert "recipe.started" in kinds
    assert "recipe.finished" in kinds


def test_status_prints_a_reading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command an operator runs FIRST on site, before opening anything."""
    cfg, _root = _write_config(tmp_path)
    rc = main(["status", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "column status" in out
    assert "Vacuum" in out and "Holder" in out
    assert "Not readable yet" in out


def test_status_markdown_is_a_table_to_paste(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    rc = main(["status", "--config", str(cfg), "--markdown"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("### Column readback (twin) [MEASURED ")
    assert "| Indicator | Source | Value | State | Note |" in out


def test_status_reports_a_config_error_like_every_other_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It used to traceback. On site the most likely first failure of this
    command is a missing client wheel or an unreachable server, and it must
    print one line like `run` does, not a stack trace.
    """
    rc = main(["status", "--config", str(tmp_path / "nope.yaml")])
    captured = capsys.readouterr()
    assert rc == 1
    assert "error:" in captured.err


def test_status_still_reports_when_the_disconnect_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    """A failed close must not throw away a reading already in hand."""
    from autoacem.adapters.twin import TwinMicroscope
    from autoacem.errors import AdapterError

    def bad_close(self) -> None:
        raise AdapterError("disconnect failed")

    monkeypatch.setattr(TwinMicroscope, "close", bad_close)
    cfg, _root = _write_config(tmp_path)
    rc = main(["status", "--config", str(cfg)])
    assert rc == 0
    assert "column status" in capsys.readouterr().out


def test_run_reports_config_error_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["run", "--config", str(tmp_path / "nope.yaml"), "--recipe", "single_haadf"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "error:" in captured.err


def test_bench_search_prints_the_loaded_contract_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    contract = SurveyContract(
        revision="cli-test-v1",
        stage_envelope={"center_x_m": 0.0, "center_y_m": 0.0, "radius_m": 0.00099},
        budget={"default_total_frames": 80, "maximum_total_frames": 400},
    )

    rc = main(
        [
            "bench-search",
            "--config",
            str(cfg),
            "--trials",
            "1",
            "--pattern",
            "ray_geometric",
            "--max-frames",
            "12",
        ]
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "cli-test-v1" in captured.out
    assert contract_digest(contract) in captured.out
    assert "legacy-unbounded" not in captured.out


def test_bench_search_legacy_mode_is_explicitly_non_operational(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(
        [
            "bench-search",
            "--legacy-unbounded",
            "--trials",
            "1",
            "--pattern",
            "ray_geometric",
            "--max-frames",
            "12",
        ]
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "legacy-unbounded=true" in captured.out
    assert "non-operational" in captured.err.lower()


def test_run_with_a_session_writes_under_its_hidden_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, root = _write_config(tmp_path)
    folder = tmp_path / "share" / "exp"
    assert (
        main(
            [
                "session",
                "new",
                str(folder),
                "--config",
                str(cfg),
                "--name",
                "lamella 3",
                "--operator",
                "Ada",
                "--sample",
                "10GM04",
            ]
        )
        == 0
    )
    door = folder / "lamella 3.acem"
    assert door.is_file()
    assert "session created" in capsys.readouterr().out

    rc = main(
        [
            "run",
            "--config",
            str(cfg),
            "--recipe",
            "single_haadf",
            "--param",
            "size_px=32",
            "--session",
            str(door),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    key = payload["data_keys"][0]
    assert (folder / ".autoacem" / "acquisitions" / f"{key}.h5").is_file()
    assert not (root / "acquisitions").exists()

    central = [
        json.loads(line)
        for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [e["kind"] for e in central if e["kind"].startswith("session.")] == [
        "session.opened",
        "session.closed",
    ]
    assert central[0]["payload"]["operator"] == "Ada"
    mine = (folder / ".autoacem" / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "recipe.finished" in mine

    assert main(["session", "info", str(door)]) == 0
    info = capsys.readouterr().out
    assert "lamella 3" in info and "Ada" in info and "series: 1" in info


def test_session_subcommands_report_errors_like_every_other_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    assert main(["session", "info", str(tmp_path / "nowhere.acem")]) == 1
    assert "error:" in capsys.readouterr().err
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x.txt").write_text("x")
    rc = main(["session", "new", str(busy), "--config", str(cfg), "--name", "n", "--operator", "o"])
    assert rc == 1 and "not empty" in capsys.readouterr().err


def test_session_repair_rewrites_a_deleted_door(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    folder = tmp_path / "exp"
    main(["session", "new", str(folder), "--config", str(cfg), "--name", "e", "--operator", "o"])
    main(
        [
            "run",
            "--config",
            str(cfg),
            "--recipe",
            "single_haadf",
            "--param",
            "size_px=32",
            "--session",
            str(folder),
        ]
    )
    (folder / "e.acem").unlink()
    capsys.readouterr()
    assert main(["session", "repair", str(folder), "--config", str(cfg)]) == 0
    assert "door written" in capsys.readouterr().out
    assert (folder / "e.acem").is_file()


def test_doctor_checks_a_session(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, _root = _write_config(tmp_path)
    folder = tmp_path / "exp"
    main(["session", "new", str(folder), "--config", str(cfg), "--name", "e", "--operator", "o"])
    capsys.readouterr()
    assert main(["doctor", "--config", str(cfg), "--session", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] session opens" in out
    assert "[ OK ] session folder writable" in out
    assert "[ OK ] session tree hidden" in out
    assert "[ OK ] session series stamped" in out
    assert "[ OK ] session references resolve" in out

    (folder / "e.acem").unlink()
    assert main(["doctor", "--config", str(cfg), "--session", str(folder)]) == 1
    assert "[FAIL] session opens" in capsys.readouterr().out


def test_doctor_reports_ephemeral_layout_keys_instead_of_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The console legitimately records RAM-only keys in its layout; a restore
    that finds one gone leaves the panel empty. Doctor must count them, not
    fail a healthy session."""
    cfg, _root = _write_config(tmp_path)
    folder = tmp_path / "exp"
    main(["session", "new", str(folder), "--config", str(cfg), "--name", "e", "--operator", "o"])
    layout = {"type": "panel", "state": {"key": "single-haadf-20260101T000000-abcdef"}}
    (folder / ".autoacem" / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    capsys.readouterr()
    assert main(["doctor", "--config", str(cfg), "--session", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] session references resolve" in out
    assert "1 layout key" in out


def test_twin_current_reads_and_declares_through_the_service(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io
    import json as _json

    from autoacem.cli import _build_parser, _cmd_twin_current

    seen: dict[str, object] = {}

    def fake_opener(request, timeout=None):  # urllib's shape: an untyped Request
        seen["url"] = request.full_url
        seen["method"] = request.get_method()
        body = request.data
        seen["body"] = None if body is None else _json.loads(body.decode("utf-8"))
        amps = 30e-12 if seen["body"] is None else seen["body"]["probe_current_a"]
        return io.BytesIO(_json.dumps({"probe_current_a": amps}).encode("utf-8"))

    assert _cmd_twin_current("http://127.0.0.1:8000", None, opener=fake_opener) == 0
    assert seen["method"] == "GET" and str(seen["url"]).endswith("/api/twin/probe-current")
    assert "30.000 pA" in capsys.readouterr().out
    # Picoamps at the command line, amperes on the wire.
    assert _cmd_twin_current("http://127.0.0.1:8000", 40.0, opener=fake_opener) == 0
    assert seen["method"] == "POST"
    assert seen["body"]["probe_current_a"] == pytest.approx(40e-12)  # type: ignore[index]
    assert "40.000 pA" in capsys.readouterr().out
    assert _cmd_twin_current("http://127.0.0.1:8000", -1.0, opener=fake_opener) == 1
    assert "positive" in capsys.readouterr().err

    def failing_opener(request, timeout=None):  # urllib's shape
        raise OSError("connection refused")

    assert _cmd_twin_current("http://127.0.0.1:1", None, opener=failing_opener) == 1
    assert "error:" in capsys.readouterr().err
    args = _build_parser().parse_args(["twin", "current", "55"])
    assert args.twin_command == "current" and args.picoamps == 55.0
    assert _build_parser().parse_args(["twin", "current"]).picoamps is None


def test_twin_sample_posts_the_spec_to_a_running_service(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io
    import json as _json

    from autoacem.cli import _cmd_twin_sample
    from autoacem.config import SampleSpec

    seen: dict[str, object] = {}

    def fake_opener(request, timeout=None):  # urllib's shape: an untyped Request
        seen["url"] = request.full_url
        seen["method"] = request.get_method()
        seen["body"] = _json.loads(request.data.decode("utf-8"))
        return io.BytesIO(_json.dumps({"sample": seen["body"]}).encode("utf-8"))

    spec = SampleSpec(kind="mos2", seed=3, rotation_rad=0.1, repeats=(3, 2))
    assert _cmd_twin_sample("http://127.0.0.1:8000", spec, opener=fake_opener) == 0
    assert seen["url"] == "http://127.0.0.1:8000/api/twin/sample" and seen["method"] == "POST"
    assert seen["body"]["kind"] == "mos2" and seen["body"]["repeats"] == [3, 2]
    assert "mos2" in capsys.readouterr().out

    def failing_opener(request, timeout=None):  # urllib's shape
        raise OSError("connection refused")

    assert _cmd_twin_sample("http://127.0.0.1:1", spec, opener=failing_opener) == 1
    assert "error:" in capsys.readouterr().err
    rc = main(
        ["twin", "sample", "--url", "http://127.0.0.1:1", "--kind", "mos2", "--rotation-deg", "12"]
    )
    assert rc == 1  # nothing is listening; the parser and the spec-building path ran


def test_the_twin_sample_url_defaults_to_the_port_serve_binds() -> None:
    """Two defaults that disagree are a subcommand that never works without
    --url: `autoacem serve` binds one port, `twin sample` posts to another."""
    from autoacem.cli import _build_parser

    serve = _build_parser().parse_args(["serve", "--config", "site.yaml"])
    sample = _build_parser().parse_args(["twin", "sample", "--kind", "mos2"])
    assert sample.url == f"http://127.0.0.1:{serve.port}"


def test_twin_sample_takes_a_bilayer_s_layers_twist_and_stacking() -> None:
    """The angle is a cell: --twist names the coprime pair, and a bad pair is refused here."""
    from autoacem.cli import _build_parser

    argv = ["twin", "sample", "--kind", "bilayer", "--layers", "mos2", "ws2"]
    args = _build_parser().parse_args([*argv, "--twist", "2", "1", "--stacking", "AB"])
    assert tuple(args.layers) == ("mos2", "ws2")
    assert tuple(args.twist) == (2, 1) and args.stacking == "AB"
    # The defaults are the shipped (3, 2) R-type fixture, as SampleSpec's are.
    plain = _build_parser().parse_args(["twin", "sample", "--kind", "bilayer"])
    assert tuple(plain.twist) == (3, 2) and tuple(plain.layers) == ("mos2", "mos2")
    # (4, 2) is (2, 1) with a larger cell: SampleSpec refuses it, and so does the command.
    assert main(["twin", "sample", "--kind", "bilayer", "--twist", "4", "2"]) == 1


def test_doctor_exercises_the_wave_kernel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, _root = _write_config(tmp_path)
    assert main(["doctor", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] wave kernel" in out and "ms per probe position" in out


def test_doctor_lists_the_camera_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A camera's geometry decides what a diffraction frame means, so it is reported.

    Every maximum angle in the shipped table is a provisional stand-in, and the
    doctor is where a fresh machine says so out loud.
    """
    cfg, _root = _write_config(tmp_path)
    assert main(["doctor", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] camera table" in out
    assert "EMPAD 128x128" in out and "provisional" in out
    # A site config may already have replaced the stand-ins, so the row reads
    # the table the run would actually use and says which one that was.
    assert "camera table — this config's:" in out
    assert main(["doctor"]) == 0
    assert "camera table — shipped default:" in capsys.readouterr().out

    # A config the run could not load falls back to the shipped table, and the
    # row must SAY so: a bare "shipped default" beside a --config would read as
    # "your config ships these angles", which is the one thing it does not mean.
    broken = tmp_path / "broken.yaml"
    broken.write_text("backend: {kind: nonsense}\n", encoding="utf-8")
    main(["doctor", "--config", str(broken)])
    assert "camera table — shipped default (the given config did not load):" in (
        capsys.readouterr().out
    )


def test_doctor_counts_the_probe_states_one_exposure_would_actually_sum(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The smear axis costs `points` only over a sample that is moving.

    `IlluminationSpread.sample_count()` defaults `smear=False`, so reading it
    bare printed "1 probe state(s)" for a config whose every exposure sums 29 —
    the one number in this row an operator would act on. Measured:
    the same two configs, through `acquire_diffraction`, sum 29 and 1.
    """

    def _row(noise: str) -> str:
        cfg = tmp_path / f"smear{len(noise)}.yaml"
        cfg.write_text(
            "name: doctor-probe-states\n"
            "backend:\n"
            "  kind: twin\n"
            "  illumination:\n"
            "    exposure_smear: true\n"
            "    points: 29\n" + noise,
            encoding="utf-8",
        )
        assert main(["doctor", "--config", str(cfg)]) == 0
        (row,) = [
            line for line in capsys.readouterr().out.splitlines() if "probe state(s)" in line
        ]
        return row

    assert "illumination 29 probe state(s)" in _row(
        "  noise:\n    drift_velocity_m_per_s: [2.0e-9, -1.0e-9]\n"
    )
    # and a still stage smears nothing, so the same switch costs one probe
    assert "illumination 1 probe state(s)" in _row("")


def test_doctor_lists_the_two_provisional_recipe_tables(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The unmeasured numbers a recipe defaults to belong on the same roster.

    ``AutofocusConfig`` and ``AberrationMeasureConfig`` carry the same
    table-level ``provisional`` flag as the camera and detector tables, and one
    of their fields turns every aberration azimuth this platform reports:
    ``pattern_rotation_rad`` at 0.0 means "nobody has measured the rotation
    between the camera and the corrector", not "they are aligned"
    (DESIGN §3.19 table 6). A doctor that prints every
    other provisional table and not these two has a blind spot exactly where
    the answer is turned.
    """
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    (row,) = [line for line in out.splitlines() if "recipe measurement defaults" in line]
    assert row.startswith("[ OK ]")
    # Both tables, both marked, and the two fields an operator gets wrong.
    assert "AutofocusConfig step 2 nm" in row
    assert "ring g 6.329 1/nm" in row
    assert "camera-to-corrector rotation 0.0000 rad" in row
    assert "HT 80 kV" in row
    assert row.count("[provisional]") == 2


def test_doctor_says_a_zero_ring_is_the_cross_check_switched_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """0.0 in ``ring_g_inv_m`` is not a small number, and the row must not print one.

    With no ring declared ``AutofocusParabola`` keeps nothing — it runs
    measure-only and refuses ``coarse_first`` outright — so a doctor that
    printed "ring g 0.000 1/nm" would be reporting a frequency where the
    truthful reading is "the second opinion is off".
    """
    import autoacem.config as config_module
    from autoacem.config import AutofocusConfig

    # The check reads the table off the module at call time, so patching the
    # constant is enough — no config file carries these two tables today.
    monkeypatch.setattr(config_module, "AUTOFOCUS_DEFAULTS", AutofocusConfig(ring_g_inv_m=0.0))
    assert main(["doctor"]) == 0
    (row,) = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "recipe measurement defaults" in line
    ]
    assert "ring g 0 (cross-check OFF, so nothing is kept)" in row


def test_doctor_lists_the_segment_table(capsys: pytest.CaptureFixture[str]) -> None:
    """The segment table is a site fact, so a fresh machine prints it before use."""
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] STEM detector segments" in out
    assert "17 segments" in out
    assert "HAADF 1" in out and "BF-S 8" in out and "DF-S 8" in out
    assert "provisional: BF-S, DF-S" in out


def test_doctor_reads_the_segment_table_the_config_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A site file may already have replaced the stand-ins, so the row reads its table.

    The vocabulary a recipe on this machine may write is the table the RUN
    uses, not the one the package ships, so a config
    that names HAADF alone must print one segment and no provisional row —
    and the line has to say which table it read, exactly as the camera row
    beside it does.
    """
    cfg = tmp_path / "haadf-only.yaml"
    cfg.write_text(
        "name: one-detector\n"
        "backend:\n"
        "  kind: twin\n"
        "  detectors:\n"
        "    - name: HAADF\n"
        "      provisional: false\n"
        "      rings:\n"
        "        - name: Single\n"
        "          inner_rad: 0.061\n"
        "          outer_rad: 0.200\n"
        f'data:\n  root: "{(tmp_path / "outputs").as_posix()}"\n',
        encoding="utf-8",
    )
    assert main(["doctor", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "STEM detector segments — this config's: 1 segment (HAADF 1)" in out
    assert "provisional: none" in out

    assert main(["doctor"]) == 0
    assert "STEM detector segments — shipped default: 17 segments" in capsys.readouterr().out


def test_doctor_lists_the_sample_kinds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Which worlds this build can put on the stage, and how fast a film grows on them.

    A fresh machine cannot be told the sample library in advance any more than
    it can be told the camera table (DESIGN §3.16), and the contamination
    growth rate is a provisional zero until somebody measures it on the
    column — so the row says so out loud.
    """
    cfg, _root = _write_config(tmp_path)
    assert main(["doctor", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "[ OK ] sample kinds" in out
    for kind in ("mos2", "ws2", "mose2", "wse2", "graphene", "bilayer", "file"):
        assert kind in out
    assert "nanoparticles" in out and "half_grid" in out
    # The dichalcogenide table itself, because a lattice constant decides where
    # every ring in a diffraction pattern lands.
    assert "wse2 3.282" in out
    # A twin config carries a contamination block whether or not it writes
    # one, so this IS the run's own rate — and it is still the unmeasured zero,
    # which the row must not pass off as a measurement.
    assert "this config's: contamination growth 0 A per e/A^2 [provisional]" in out

    assert main(["doctor"]) == 0
    assert "shipped default: contamination growth 0 A per e/A^2 [provisional]" in (
        capsys.readouterr().out
    )

    # A rate somebody has measured: the row reads the run's own config and
    # drops the flag, exactly as the camera and segment rows read theirs.
    measured = tmp_path / "measured.yaml"
    measured.write_text(
        "name: burned\n"
        "backend:\n"
        "  kind: twin\n"
        "  physics: wave\n"
        "  sample: mos2\n"
        "  contamination:\n"
        "    growth_a_per_e_per_a2: 1.0e-4\n"
        "    provisional: false\n"
        f'data:\n  root: "{(tmp_path / "outputs").as_posix()}"\n',
        encoding="utf-8",
    )
    assert main(["doctor", "--config", str(measured)]) == 0
    out = capsys.readouterr().out
    assert "this config's: contamination growth 0.0001 A per e/A^2" in out
    assert "this config's: contamination growth 0.0001 A per e/A^2 [provisional]" not in out

    # A config the run could not load falls back to the shipped rate and says
    # so: a bare "shipped default" beside a --config would read as "your config
    # ships this rate", which is the one thing it does not mean.
    broken = tmp_path / "broken.yaml"
    broken.write_text("backend: {kind: nonsense}\n", encoding="utf-8")
    main(["doctor", "--config", str(broken)])
    assert "shipped default (the given config did not load): contamination growth 0" in (
        capsys.readouterr().out
    )


def test_the_sample_row_refuses_a_kind_that_reaches_no_world(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name in ``SampleKind`` and in neither frozen set builds nothing.

    ``TwinBackendConfig`` refuses such a kind under both ``physics: wave`` and
    ``physics: analytic``, and the console's sample dialog would still offer it
    — so the row that reads the vocabulary out is where the gap has to surface,
    red and by name, rather than at the first ``load_sample``.
    """
    from typing import Literal

    from autoacem import config as config_module

    monkeypatch.setattr(config_module, "SampleKind", Literal["mos2", "half_grid", "unobtainium"])
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] sample kinds" in out
    assert "no world builds them: unobtainium" in out
