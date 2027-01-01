"""Load-tolerant timing for the cost tests.

A cost test states its bounds as times on the reference machine at rest (a 2026 laptop,
one core). On a loaded or slower machine the same work takes longer, so the test also
times a fixed calibration workload in the same process, one run before each of its own
(``Clock.time``), and every bound is multiplied by how much slower the calibration ran than
on the reference machine at rest (``Clock.slowdown``, never below 1). Load slows the
calibration and the work alike, so the ratio holds; a regression slows only the work.
Bounds sit at about twice the cost measured at rest, or at the budget a test guards when
that is tighter but still at least ~1.5x the cost (a budget tighter than that is passed as
``budget=`` and held at rest only, below), so a 3x regression fails at any load.

Usage::

    clock = Clock()
    ms = 1e3 * min(clock.time(world.render, grid) for _ in range(3))
    clock.check(ms, 40.0, "films_on_grid at 512^2")  # 40 ms on the reference at rest

The calibration is numpy work of the kind the worlds do: elementwise float32 maps and a
distance field with its mask (~20 %), a gather (~20 %), a scatter-add (~15 %), a running
sum along rows, forward and inverse FFTs (~40 %), and a sort of 1/16 of the pixels (~5 %);
~2.9 ms at rest. It slows as they do when other processes share the cores, their caches
and memory bandwidth, and when the scheduler moves a busy machine's niced process to an
efficiency core (measured: a films and a particles render 3.7x and 3.6x slower
there, the calibration 3.4x). ``CALIBRATION_REF_MS`` is its median on the reference
machine at rest. Sorting is kept to a small share, because numpy picks
``np.sort``'s SIMD kernel per architecture, so on another CPU it would not slow as the
worlds' work does.

Off the reference platform (Apple silicon under macOS, ``on_reference()``) the work's mix
and the calibration's may run at other relative speeds -- another CPU's SIMD, cache and
memory system -- so every bound there is also multiplied by ``OFF_REFERENCE_SLACK``: a CI
runner checks that nothing has grown out of all proportion; the reference machine checks
the bounds as written. A budget a test guards that is tighter than ~1.5x the cost at rest
(40 ms per view, say) is asserted only on the reference at rest
(``Clock.check(..., budget=)``): under load the slowdown tracks the work to within ~35 %,
which would make it flake.
"""

from __future__ import annotations

import math
import os
import platform
import time
from collections.abc import Callable
from typing import Any

import numpy as np

#: The calibration's median at rest on the reference machine (Apple M5 Max,
#: one core, ``nice -n 10``), in ms of ``time.perf_counter``; ``time.process_time`` gives
#: the same within a few percent.
CALIBRATION_REF_MS = 2.82

#: Every bound is multiplied by this off the reference platform (``on_reference``).
OFF_REFERENCE_SLACK = 2.0

#: A machine whose slowdown is at most this runs at rest: only then is a ``budget`` asserted.
AT_REST = 1.15

_N = 512
_RNG = np.random.default_rng(20261015)
_A = _RNG.random((_N, _N), dtype=np.float32)
_IDX = _RNG.integers(0, _N * _N, _N * _N)
_BINS = _RNG.integers(0, _N * _N // 4, _N * _N)
_FEW = _RNG.integers(0, _N * _N, _N * _N // 16)
_X = np.arange(_N, dtype=np.float32) - np.float32(_N / 2)


def calibration_work() -> float:
    """The fixed calibration workload (pure numpy, deterministic; the mix is in the module
    docstring)."""
    a = _A
    b = a * np.float32(1.7) + np.float32(0.3)
    np.sqrt(b, out=b)
    r2 = _X[None, :] ** 2 + _X[:, None] ** 2
    w = np.where(r2 < np.float32(200.0**2), np.exp(r2 * np.float32(-1e-4)), np.float32(0.0))
    np.cumsum(w, axis=1, out=w)
    c = np.take(b.ravel(), _IDX)
    c *= a.ravel()
    h = np.bincount(_BINS, weights=c, minlength=_N * _N // 4)
    d = np.sort(c[_FEW])
    e = np.fft.rfft2(a)
    f = np.fft.irfft2(e * np.float32(0.5), s=a.shape)
    return float(d[0]) + float(e.real[0, 0]) + float(h[0]) + float(w[0, -1]) + float(f[0, 0])


def on_reference() -> bool:
    """Whether this is the reference platform the bounds were measured on: Apple silicon
    under macOS (any of its machines: the calibration takes up their speed differences)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _load() -> str:
    try:
        return f"load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores"
    except OSError:  # pragma: no cover - no load average on this platform
        return "load unknown"


class Clock:
    """Times work alongside the calibration, and scales bounds by the slowdown seen.

    ``timer`` is ``time.perf_counter`` (wall) by default; a test that times its own CPU
    passes ``time.process_time``, and the calibration is then timed the same way.
    """

    def __init__(self, timer: Callable[[], float] = time.perf_counter) -> None:
        self.timer = timer
        self.calibrations: list[float] = []

    def calibrate(self, runs: int = 1) -> None:
        """Time the calibration ``runs`` times (seconds, kept in ``calibrations``)."""
        for _ in range(runs):
            t0 = self.timer()
            calibration_work()
            self.calibrations.append(self.timer() - t0)

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
        """``fn(*args, **kwargs)`` after one run of the calibration: (its result, seconds)."""
        self.calibrate()
        t0 = self.timer()
        out = fn(*args, **kwargs)
        return out, self.timer() - t0

    def time(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> float:
        """Seconds ``fn(*args, **kwargs)`` took, after one run of the calibration."""
        return self.run(fn, *args, **kwargs)[1]

    def slowdown(self) -> float:
        """How much slower than the reference at rest this process runs now: the median
        calibration over ``CALIBRATION_REF_MS``, at least 1 (five calibrations at least)."""
        if len(self.calibrations) < 5:
            self.calibrate(5 - len(self.calibrations))
        med = 1e3 * float(np.median(self.calibrations))
        return max(1.0, med / CALIBRATION_REF_MS)

    def slack(self) -> float:
        """``OFF_REFERENCE_SLACK`` off the reference platform, else 1."""
        return 1.0 if on_reference() else OFF_REFERENCE_SLACK

    def bound(self, value: float) -> float:
        """A bound of ``value`` on the reference machine at rest, as it applies here and now."""
        return value * self.slowdown() * self.slack()

    def at_rest(self) -> bool:
        """Whether this is the reference platform running at rest (slowdown <= AT_REST)."""
        return on_reference() and self.slowdown() <= AT_REST

    def check(
        self,
        measured: float,
        bound: float,
        what: str = "",
        unit: str = "ms",
        *,
        budget: float | None = None,
    ) -> None:
        """Assert ``measured`` is under ``bound`` (on the reference at rest) times the
        slowdown (and ``OFF_REFERENCE_SLACK`` off the reference platform); the numbers go to
        stdout (``pytest -s``) and into the message. ``budget``, a tighter bound the test
        guards (under ~1.5x the cost at rest), is asserted too, times the slowdown, but only
        when ``at_rest()``: ``bound`` is then the regression bound, about twice the cost."""
        s = self.slowdown()
        line = (
            f"{what}: {measured:.3g} {unit} against {bound:g} {unit} x slowdown {s:.2f} "
            f"({measured / s:.3g} {unit} at rest; calibration median "
            f"{1e3 * float(np.median(self.calibrations)):.2f} ms, reference "
            f"{CALIBRATION_REF_MS} ms; {_load()})"
        )
        if not on_reference():
            line += f"; off the reference platform, x {OFF_REFERENCE_SLACK:g}"
        if budget is not None:
            line += f"; budget {budget:g} {unit} " + (
                "asserted at rest" if self.at_rest() else "not asserted (not at rest)"
            )
        print("TIMING", line)
        assert math.isfinite(measured) and measured < self.bound(bound), line
        if budget is not None and self.at_rest():
            assert measured < budget * s, line
