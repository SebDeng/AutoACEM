"""``SlurmOverSsh`` over a recording transport: the Slurm vocabulary, no cluster."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pytest

from autoacem.compute.config import ComputeConfig, KindConfig
from autoacem.compute.slurm import SlurmOverSsh, parse_free_gpus, parse_test_only, render_sbatch
from autoacem.errors import ComputeError


class RecordingTransport:
    """Answers canned outputs per command word; records every call."""

    def __init__(self, answers: dict[str, tuple[int, bytes, bytes]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.inputs: list[bytes | None] = []
        self.uploads: list[tuple[Path, str]] = []
        self.downloads: list[tuple[str, list[str], Path]] = []
        self.answers = answers or {}

    def run(self, argv: Sequence[str], *, input: bytes | None = None, timeout: float = 60.0):
        self.calls.append(list(argv))
        self.inputs.append(input)
        key = argv[0] if argv[0] != "sh" else argv[-1].split()[0]
        code, out, err = self.answers.get(key, (0, b"", b""))
        return subprocess.CompletedProcess(list(argv), code, out, err)

    def upload_tree(self, local: Path, remote: str) -> int:
        self.uploads.append((local, remote))
        return 42

    def download_files(self, remote: str, rel_paths: Sequence[str], local: Path) -> None:
        self.downloads.append((remote, list(rel_paths), local))

    def describe(self) -> str:
        return "fake"


def _config(**updates) -> ComputeConfig:
    values = {
        "kind": "slurm-ssh",
        "host": "cluster.example.org",
        "user": "someone",
        "remote_root": "/nfs/x/autoacem",
        "partition": "gpu",
        "account": "acct",
        "gpu_types": ("b200", "h200"),
        "kinds": {"ptyrad": KindConfig(command="ptyrad run {params}", walltime_minutes=90)},
    }
    values.update(updates)
    return ComputeConfig(**values)


def test_the_job_script_carries_the_sites_facts_and_a_typed_gpu_request() -> None:
    script = render_sbatch(
        _config(), name="autoacem-x", gpu_type="b200", gpus=2, hours=1.5, output="/nfs/x/out", command="python3 w --once t"
    )
    lines = script.splitlines()
    assert lines[0] == "#!/bin/bash"
    assert "#SBATCH --partition=gpu" in lines and "#SBATCH --account=acct" in lines
    assert "#SBATCH --gpus=b200:2" in lines and "#SBATCH --cpus-per-task=16" in lines
    assert "#SBATCH --mem=192G" in lines and "#SBATCH --time=01:30:00" in lines
    assert lines[-1] == "exec python3 w --once t"
    no_account = render_sbatch(
        _config(account=None), name="n", gpu_type="h200", gpus=1, hours=0.01, output="o", command="c"
    )
    assert "--account" not in no_account and "#SBATCH --time=00:01:00" in no_account


def test_the_scheduler_estimate_is_parsed_or_none() -> None:
    text = "sbatch: Job 1234567 to start at 2026-01-05T15:21:21 using 1 processors on nodes node01 in partition gpu"
    when = parse_test_only(text)
    assert isinstance(when, datetime) and when.tzinfo is not None
    assert when.astimezone().strftime("%H:%M:%S") == datetime.fromisoformat("2026-01-05T15:21:21").astimezone().strftime("%H:%M:%S")
    assert parse_test_only("sbatch: error: Invalid generic resource (gres) specification") is None
    assert parse_test_only("") is None


def test_submit_uploads_the_worker_once_and_submits_a_typed_job() -> None:
    transport = RecordingTransport({"sha256sum": (1, b"", b"no such file"), "sbatch": (0, b"12345;cluster\n", b"")})
    cluster = SlurmOverSsh(_config(), transport)
    task = "/nfs/x/autoacem/sessions/s1/tasks/ptyrad-1"
    assert cluster.submit_task(task, name="autoacem-ptyrad-1", walltime_minutes=90) == "12345"
    words = [c[0] for c in transport.calls]
    assert words.count("sha256sum") == 1
    written = [i for i in transport.inputs if i]
    assert any(b"def run_task" in w for w in written)  # the worker went up
    script = next(w for w in written if w.startswith(b"#!/bin/bash"))
    assert b"#SBATCH --gpus=b200:1" in script and b"--once /nfs/x/autoacem/sessions/s1/tasks/ptyrad-1" in script
    assert b"#SBATCH --time=01:30:00" in script
    assert transport.calls[-1][:2] == ["sbatch", "--parsable"]
    # The second task on the same session reuses the uploaded worker.
    cluster.submit_task(task + "b", name="n", walltime_minutes=10)
    assert [c[0] for c in transport.calls].count("sha256sum") == 1


def test_a_lease_is_the_worker_in_serve_mode_with_the_idle_timeout() -> None:
    transport = RecordingTransport({"sbatch": (0, b"777\n", b"")})
    cluster = SlurmOverSsh(_config(), transport)
    job = cluster.submit_lease(
        "/nfs/x/autoacem/sessions/s1", name="autoacem-s1", gpu_type="h200", gpus=1, hours=4, idle_minutes=45
    )
    assert job == "777"
    script = next(i for i in transport.inputs if i and i.startswith(b"#!/bin/bash"))
    assert b"--gpus=h200:1" in script and b"--time=04:00:00" in script
    assert b"--serve /nfs/x/autoacem/sessions/s1 --idle-minutes 45 --poll-s 2" in script
    assert b"lease-%j.out" in script
    assert any(c[0] == "sh" and "rm -f /nfs/x/autoacem/sessions/s1/stop" in c[-1] for c in transport.calls)


def test_job_state_reads_squeue_then_sacct() -> None:
    transport = RecordingTransport({"squeue": (0, b"RUNNING\n", b"")})
    assert SlurmOverSsh(_config(), transport).job_state("1") == "RUNNING"
    transport = RecordingTransport({"squeue": (0, b"", b""), "sacct": (0, b"CANCELLED by 123\n", b"")})
    assert SlurmOverSsh(_config(), transport).job_state("1") == "CANCELLED"
    transport = RecordingTransport({"squeue": (1, b"", b"slurm_load_jobs error: Invalid job id"), "sacct": (0, b"", b"")})
    assert SlurmOverSsh(_config(), transport).job_state("1") == "GONE"


def test_an_ssh_that_never_reached_the_cluster_is_not_a_gone_job() -> None:
    """A laptop off the network must not turn every held lease into a lost one."""
    transport = RecordingTransport({"squeue": (255, b"", b"ssh: Could not resolve hostname cluster")})
    with pytest.raises(ComputeError, match="cannot ask"):
        SlurmOverSsh(_config(), transport).job_state("1")
    transport = RecordingTransport({"squeue": (0, b"", b""), "sacct": (255, b"", b"ssh: connect timed out")})
    with pytest.raises(ComputeError, match="cannot ask"):
        SlurmOverSsh(_config(), transport).job_state("1")


def test_estimates_ask_the_scheduler_with_the_typed_request() -> None:
    transport = RecordingTransport({"sbatch": (0, b"", b"sbatch: Job 1 to start at 2026-01-05T22:23:08 using 1 processors on nodes n in partition gpu")})
    when = SlurmOverSsh(_config(), transport).estimate_start(gpu_type="b200", gpus=1, hours=4)
    assert when is not None and when.astimezone().strftime("%H:%M") == datetime.fromisoformat("2026-01-05T22:23:08").astimezone().strftime("%H:%M")
    argv = transport.calls[-1]
    assert argv[:2] == ["sbatch", "--test-only"] and "--gpus=b200:1" in argv and "--account=acct" in argv
    assert argv[-2:] == ["--wrap", "true"]


def test_files_stay_under_the_compute_root_and_come_back_by_pattern(tmp_path: Path) -> None:
    transport = RecordingTransport({"find": (0, b"fake_run/model_iter0050.hdf5\nfake_run/model_iter0600.hdf5\nfake_run/x.png\n", b""), "cat": (0, b'{"state": "done"}', b""), "tail": (0, b"tail-bytes", b"")})
    cluster = SlurmOverSsh(_config(), transport)
    with pytest.raises(ComputeError, match="outside the compute root"):
        cluster.read_text("/etc/passwd")
    assert cluster.read_text("/nfs/x/autoacem/s/done.json") == '{"state": "done"}'
    assert cluster.read_from("/nfs/x/autoacem/s/log", 10) == b"tail-bytes"
    assert transport.calls[-1] == ["tail", "-c", "+11", "/nfs/x/autoacem/s/log"]
    brought = cluster.get_files("/nfs/x/autoacem/s/output", ["*model_iter*.hdf5"], tmp_path)
    assert brought == ["fake_run/model_iter0050.hdf5", "fake_run/model_iter0600.hdf5"]
    assert transport.downloads[-1][1] == brought
    assert cluster.put_tree(tmp_path, "/nfs/x/autoacem/s/input") == 42
    cluster.write_text("/nfs/x/autoacem/s/task.json", "{}")
    assert transport.inputs[-1] == b"{}" and "mkdir -p /nfs/x/autoacem/s" in transport.calls[-1][-1]


def test_a_lapsed_login_is_a_sentence_naming_the_fix() -> None:
    transport = RecordingTransport({"true": (255, b"", b"someone@cluster: Permission denied (keyboard-interactive).")})
    with pytest.raises(ComputeError, match="log in once first"):
        SlurmOverSsh(_config(), transport).connect()
    SlurmOverSsh(_config(), RecordingTransport()).connect()  # a reachable login says nothing


def test_free_gpus_count_total_minus_used_on_schedulable_nodes_only() -> None:
    # Rows as sinfo prints them: a planned mix (mix-), a down node, a draining one.
    text = (
        "node01   gpu:rtx_pro_6000_blackwell:8(S:0-1)   gpu:rtx_pro_6000_blackwell:2(IDX:4,6)   mix-\n"
        "node02   gpu:rtx_pro_6000_blackwell:8(S:0-1)   gpu:rtx_pro_6000_blackwell:0(IDX:N/A)   down*\n"
        "node03   gpu:h200:8(S:0-1)                     gpu:h200:6(IDX:0-3,6-7)                 mix\n"
        "node04   gpu:h100:4(S:0-1)                     gpu:h100:4(IDX:0-3)                     drng\n"
        "node05   gpu:h100:4(S:0-1)                     gpu:h100:4(IDX:0-3)                     alloc\n"
        "node06   gpu:l40s:4(S:0-1)                     gpu:l40s:0(IDX:N/A)                     idle~\n"
    )
    assert parse_free_gpus(text) == {
        "rtx_pro_6000_blackwell": (6, 8),
        "h200": (2, 8),
        "h100": (0, 4),
        "l40s": (4, 4),
    }
