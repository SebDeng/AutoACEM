"""An opt-in memory probe for the suite, loaded only with ``-p _memtrace``.

For each test it records the memory alive at the test's start (what earlier tests left
behind) and at its peak, as ``tracemalloc`` counts them: the Python and NumPy memory alive,
whatever the platform's allocator keeps resident. ::

    PYTHONTRACEMALLOC=1 PYTHONPATH=tests nice -n 10 uv run pytest -p _memtrace -m bigmem -q

writes one row per test to ``memtrace.tsv`` (or ``$MEMTRACE_OUT``) and ends the summary with
the run's high-water mark and the most alive at any test's start. Tracing slows a run about
threefold, so the timing checks fail under it, and so does the one test that runs
``tracemalloc`` itself (``test_lamella_bending``'s steep 1024^2 view, which also stops it:
the probe starts it again before the next test, and says so, but from then on it no longer
counts what was alive before): read only the memory it reports.
"""

from __future__ import annotations

import os
import tracemalloc

GIB = 2**30

#: (node id, bytes alive at the test's start, peak bytes alive during it)
_rows: list[tuple[str, int, int]] = []
#: tests before which a stopped trace was started again
_restarted: list[str] = []
_start = 0
_on = False


def pytest_sessionstart(session):
    global _on
    _on = tracemalloc.is_tracing()


def pytest_runtest_logstart(nodeid, location):
    global _start
    if _on and not tracemalloc.is_tracing():
        tracemalloc.start()
        _restarted.append(nodeid)
    if tracemalloc.is_tracing():
        _start = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()


def pytest_runtest_logfinish(nodeid, location):
    if tracemalloc.is_tracing():
        _rows.append((nodeid, _start, tracemalloc.get_traced_memory()[1]))


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    if not _on:
        tr.write_line("memtrace: tracemalloc is off (set PYTHONTRACEMALLOC=1); nothing measured")
        return
    if not _rows:
        return
    path = os.environ.get("MEMTRACE_OUT", "memtrace.tsv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("nodeid\talive_at_start_bytes\tpeak_bytes\n")
        f.writelines(f"{n}\t{a}\t{p}\n" for n, a, p in _rows)
    top = max(_rows, key=lambda r: r[2])
    left = max(_rows, key=lambda r: r[1])
    tr.write_line(f"memtrace: {len(_rows)} tests, rows in {path}")
    tr.write_line(f"memtrace: alive at the peak {top[2] / GIB:.2f} GiB in {top[0]}")
    tr.write_line(f"memtrace: most alive at a test's start {left[1] / GIB:.2f} GiB, "
                  f"before {left[0]}")  # fmt: skip
    for n, _, p in sorted(_rows, key=lambda r: -r[2])[:5]:
        tr.write_line(f"memtrace:   {p / GIB:6.2f} GiB  {n}")
    for n in _restarted:
        tr.write_line(f"memtrace: a test stopped tracemalloc; started again before {n}")
