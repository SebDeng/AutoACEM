"""Shared fixtures: every test runs on the simulator or on stored frames, in a temporary folder."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zonewalk.backends.sim import SimColumn
from zonewalk.profile import Profile
from zonewalk.session import Paths
from zw_helpers import SEED

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def shipped() -> Profile:
    return Profile.load("acem_spectra_ultra_300kv")


@pytest.fixture(scope="session")
def profile(shipped: Profile) -> Profile:
    """The shipped numbers, with smaller frames: only the time a test takes changes."""
    return replace(shipped, frame=replace(shipped.frame, px=512))


@pytest.fixture(scope="session")
def records() -> dict[str, Any]:
    return json.loads((DATA / "records_2026-11-03.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def frames() -> dict[str, np.ndarray]:
    with np.load(DATA / "smartcam_frames.npz") as stored:
        return {k: stored[k] for k in stored.files}


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths(tmp_path / "state")


@pytest.fixture
def sim() -> SimColumn:
    return SimColumn(seed=SEED)
