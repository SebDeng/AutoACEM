"""The fan-out submitter's lease choice: only leases with time left take tasks."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from autoacem.compute.protocol import LeaseRecord

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compute_fanout.py"


@pytest.fixture(scope="module")
def fanout():
    spec = importlib.util.spec_from_file_location("compute_fanout", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compute_fanout"] = module
    spec.loader.exec_module(module)
    return module


def _lease(state: str, ends_in: timedelta | None, now: datetime) -> LeaseRecord:
    return LeaseRecord(state=state, ends_at=None if ends_in is None else now + ends_in)


def test_a_lease_about_to_end_takes_no_task_when_a_margin_is_asked(fanout) -> None:
    now = datetime(2026, 9, 24, 7, 0, tzinfo=UTC)
    ending = _lease("active", timedelta(minutes=5), now)
    fresh = _lease("active", timedelta(hours=1), now)
    assert fanout.has_lease_margin(ending, 0, now=now)  # no margin asked: any active lease
    assert not fanout.has_lease_margin(ending, 15, now=now)
    assert fanout.has_lease_margin(fresh, 15, now=now)
    # An end nobody knows passes; a lease that is not active never does.
    assert fanout.has_lease_margin(_lease("active", None, now), 15, now=now)
    assert not fanout.has_lease_margin(_lease("queued", timedelta(hours=1), now), 0, now=now)
    # A naive end time is read as UTC, the compute plane's clock.
    naive = LeaseRecord(state="active", ends_at=(now + timedelta(minutes=30)).replace(tzinfo=None))
    assert fanout.has_lease_margin(naive, 15, now=now)


class _ShellTransport:
    """Runs the raw check's script on this machine, as the cluster's shell would."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def describe(self) -> str:
        return "a local shell"

    def run(self, argv, *, input=None, timeout=60.0):
        import subprocess

        self.calls.append(list(argv))
        argv = list(argv)
        if sys.platform == "darwin":  # the cluster's GNU stat, spelled for the Mac's BSD one
            argv[-1] = argv[-1].replace("stat -c %s", "stat -f %z")
        return subprocess.run(argv, input=input, capture_output=True, timeout=timeout, check=False)


def test_the_raw_check_asks_over_the_sites_transport_and_wants_the_full_size(fanout, tmp_path: Path) -> None:
    # A Windows PC may have no BatchMode ssh to lean on: the check rides whatever transport the site uses.
    whole, partial = tmp_path / "whole.raw", tmp_path / "partial.raw"
    whole.write_bytes(b"x" * 100)
    partial.write_bytes(b"x" * 40)
    missing = tmp_path / "missing.raw"
    transport = _ShellTransport()
    present = fanout.raws_present(transport, {str(whole): 100, str(partial): 100, str(missing): None})
    assert present == {str(whole): True, str(partial): False, str(missing): False}
    assert len(transport.calls) == 1 and transport.calls[0][:2] == ["bash", "-c"]
