"""What the tests share beyond fixtures, under a name no other package's tests use."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from zonewalk.backends.sim import Scenario, SimColumn
from zonewalk.driver import StopSignal
from zonewalk.profile import Profile
from zonewalk.session import Paths, run_command

#: A seed whose walk runs the usual way: test moves, Newton steps, a star, a scan.
SEED = 3


def drive(
    command: str,
    sim: SimColumn,
    profile: Profile,
    paths: Paths,
    *,
    current_pa: float = 74.0,
    budget: float = 1e9,
    stop: StopSignal | None = None,
) -> dict[str, Any]:
    """One run on the simulator, as the command line does it."""
    return run_command(
        command,
        sim,
        profile,
        paths,
        on_column=False,
        current_pa=current_pa,
        budget=budget,
        stop=stop or StopSignal([paths.stop_file]),
        keep_frames=False,
    )


def events(result: dict[str, Any]) -> list[dict[str, Any]]:
    lines = Path(result["record"]).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def scenario(**changes: Any) -> Scenario:
    return replace(Scenario(), **changes)
