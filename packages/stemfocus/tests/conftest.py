"""What the tests share: a profile under the simulator's policy, and a way to run it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from stemfocus.backends.sim import Scenario, SimColumn, scenario_with
from stemfocus.driver import StopSignal
from stemfocus.profile import Profile
from stemfocus.session import Paths, run_focus


@pytest.fixture(scope="session")
def shipped() -> Profile:
    return Profile.load("acem_spectra_ultra_300kv")


@pytest.fixture(scope="session")
def sim_profile(shipped: Profile) -> Profile:
    _, policy = Scenario.load("sim_pt_cap")
    return replace(shipped, policy=replace(shipped.policy, **policy))


@pytest.fixture(scope="session")
def base_scenario() -> Scenario:
    return Scenario.load("sim_pt_cap")[0]


RunIt = Callable[..., tuple[dict[str, Any], SimColumn]]


@pytest.fixture
def run_sim(tmp_path: Path, sim_profile: Profile, base_scenario: Scenario) -> RunIt:
    """A run on the simulator: focus sits at Z = 0, and the changes say where the column starts."""

    def go(
        *,
        profile: Profile | None = None,
        start: str = "coarse",
        seed: int = 1,
        stop: StopSignal | None = None,
        on_frame: Callable[[SimColumn], None] | None = None,
        keep_frames: bool = False,
        **changes: Any,
    ) -> tuple[dict[str, Any], SimColumn]:
        scenario = scenario_with(base_scenario, {"z_focus_m": 0.0, **changes})
        column = SimColumn(scenario, seed=seed)
        column.on_frame = on_frame
        paths = Paths.under(tmp_path, "sim")
        result = run_focus(
            column, profile or sim_profile, paths, start=start, stop=stop, keep_frames=keep_frames
        )
        return result, column

    return go
