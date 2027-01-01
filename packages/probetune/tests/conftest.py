"""Shared fixtures: every test runs on the simulator, in a temporary folder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from probetune.engine import TuneConfig
from probetune.profile import Policy, Profile
from probetune.session import Backends, Paths, open_sim


@pytest.fixture(scope="session")
def profile() -> Profile:
    # The recorded tunes and the simulator's scenario go with the response file's first entry. The shipped
    # file uses the second (test_response.py checks that).
    return Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths.under(tmp_path / "state")


@pytest.fixture
def sim(profile: Profile, paths: Paths) -> Backends:
    backends = open_sim(profile, paths, seed=7, exposure_s=0.5, fresh=True)
    backends.corrector.gateway.seed_offsets(
        __import__("probetune.offsets", fromlist=["OffsetBook"]).OffsetBook(paths.offsets), 0.5
    )
    backends.set_exposure = lambda seconds: None
    return backends


@pytest.fixture
def quick() -> TuneConfig:
    return TuneConfig.quick()


@pytest.fixture
def open_window(request):
    """Open windows on a simulator, and close each properly: its running calls first.

    Not ``qtbot.addWidget``: pytest-qt deletes what it was given before fixtures tear down, which can
    be while a status read is still running.
    """
    qtbot = request.getfixturevalue("qtbot")
    from probetune.gui.window import TuneWindow

    opened = []

    def make(connector, **kw):
        win = TuneWindow(connector, **kw)
        win.show()
        opened.append(win)
        return win

    yield make
    for win in opened:
        win.close()
        qtbot.waitUntil(lambda w=win: not w.isVisible() and not w._busy(), timeout=20000)
        win.deleteLater()


def with_policy(profile: Profile, **changes: object) -> Profile:
    """The profile under another policy."""
    return replace(profile, policy=replace(profile.policy, **changes))


__all__ = ["Policy", "with_policy"]
