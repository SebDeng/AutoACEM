"""Shared fixtures: every test runs on the simulator or on stored frames, in a temporary folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from stemnav.backends.sim import SimColumn
from stemnav.profile import Profile
from stemnav.session import Paths
from stemnav_helpers import fast


@pytest.fixture(scope="session")
def shipped() -> Profile:
    return Profile.load("acem_spectra_ultra_300kv")


@pytest.fixture(scope="session")
def profile(shipped: Profile) -> Profile:
    """The shipped numbers with small frames: only the time a test takes changes."""
    return fast(shipped)


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths(tmp_path / "state")


@pytest.fixture
def sim() -> SimColumn:
    return SimColumn(seed=1)
