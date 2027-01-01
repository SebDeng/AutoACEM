"""Shared fixtures for the low-magnification simulator tests."""

import gc

import pytest

from _platforms import elsewhere


def pytest_collection_finish(session):
    """Freeze what collection built (the modules, the items and their parameters): it lives
    for the whole session, so the collection after each test need not walk it again."""
    gc.collect()
    gc.freeze()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Free each test's reference cycles before the next test starts.

    A render's state is cyclic (its line batches' closures read it back), and the cycles
    hold its per-pixel arrays. A world's ``render`` releases them (``_common._RenderBase.
    release``), but a test that steps through a render
    itself (``_Render(w, g).run()``, to read its state) keeps them, as may a test's own
    objects. Python's cyclic collector counts objects, not bytes, so it ran too seldom to
    free them between tests. Collecting here, once the test's fixtures
    and arguments are gone, frees them, so no test carries memory into the next and a run
    peaks at its heaviest test. Nothing a test computes changes."""
    try:
        return (yield)
    finally:
        gc.collect()


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Say so where the exact-byte pins were not compared (``_platforms``): the suite then
    held the cross-platform contract only."""
    why = elsewhere()
    if why:
        terminalreporter.write_line(f"exact-byte pins not compared ({why})")
