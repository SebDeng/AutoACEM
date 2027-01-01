"""Stigmate: coordinate-descent hill climb on two-fold astigmatism (A1).

The research plane's first tuning strategy: drive the CEOS "A1.x"/"A1.y"
controls (the Cartesian split of complex A1, meters) through the generic
string-control seam, maximizing the same normalized-variance sharpness
metric as autofocus with the same step-halving pattern, one axis at a time.
The tuned A1 survives the engine's state restore via
``keep_on_success = {"aberrations"}`` — bounded by ``max_excursion_m``: a
walk that leaves the touch-up range means the metric is not tracking A1
(fringes unresolved at survey magnification, where huge A1 can even
*reward* the variance metric); such runs fail and the engine restores the
starting corrector state instead of keeping the walk.

A second, looser copy of that bound is enforced **before the write** as a
runaway backstop (10x, `_PREWRITE_BOUND_FACTOR`), so a walk that has entirely
lost the plot is refused on the way to the column instead of applied and
regretted. It is deliberately far outside the range a real search uses: the
guard keeps the final say on the walk as a whole, and the guard's message —
which tells the operator what to do about it — is what they read.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field

from ..instrument.types import OpticalMode
from ..plans import (
    Axis,
    Bound,
    DwellSeconds,
    Plan,
    ScanParams,
    SizePx,
    commit,
    guard,
    hill_climb,
)
from ..plans.metrics import metric
from .engine import Recipe

#: One word to change when the fringe-band (FFT ring) metric lands — the fix
#: this recipe's own docstring has been asking for.
_METRIC = "normalized_variance"

#: How much slack the pre-write bound gives the post-hoc guard.
#:
#: The bound is a RUNAWAY BACKSTOP, not the guard. A search legitimately
#: explores well beyond the touch-up range and comes back inside it — a coarse
#: 100 nm-step capture reaches ~200 nm from the start before converging — and
#: the operator-facing refusal is the guard's message, which names what to do
#: about it. At 2x the bound the wire refusal fired first and replaced that
#: message with arithmetic; at 10x only a walk that has genuinely lost the
#: plot is stopped at the wire.
_PREWRITE_BOUND_FACTOR = 10.0

#: ...and never tighter than the search's own stride. A coarse capture with
#: 100 nm steps legitimately reaches several hundred nm from the start before
#: it converges; a backstop that fires inside the search's normal range is not
#: a backstop, it is a worse guard with a worse message.
_PREWRITE_STEP_FACTOR = 8.0


class StigmateHillClimb(Recipe):
    name: ClassVar[str] = "stigmate_hill_climb"
    title: ClassVar[str] = "Stigmate"
    category: ClassVar[str] = "tuning"
    summary: ClassVar[str] = (
        "Hill-climb the A1 stigmators for the sharpest image, then keep them."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    keep_on_success: ClassVar[frozenset[str]] = frozenset({"aberrations"})

    class Params(ScanParams):
        size_px: SizePx = 192
        # Longer dwell than autofocus: the A1 metric gradient is weak near
        # convergence, so stigmation buys signal-to-noise with beam time
        # (192^2 px at 4 us is still only ~150 ms per probe frame).
        dwell_time_s: DwellSeconds = 4e-6
        # Final-touch-up scale: A1 residuals are usually a few nm, so the
        # walk starts at 4 nm and refines to sub-nm. (A 100 nm first step can
        # walk A1 away at survey magnification.)
        initial_step_m: float = Field(
            default=4e-9, json_schema_extra={"unit": "m", "scale": "nm"}
        )
        min_step_m: float = Field(
            default=0.5e-9, json_schema_extra={"unit": "m", "scale": "nm"}
        )
        max_iterations: int = 60
        # Excursion bound: a final touch-up has no business moving A1 more
        # than this from where it started. Global normalized variance is a
        # WEAK A1 metric (a genuine fringe recovery improves it by only
        # ~0.4% — envelopes dominate), and at survey magnification it can
        # even reward huge A1 (anisotropic smearing measured +5% at 550 nm),
        # so improvement thresholds cannot protect this recipe; the bound
        # can. A fringe-band (FFT ring) metric would be the real fix.
        max_excursion_m: float = Field(
            default=30e-9, json_schema_extra={"unit": "m", "scale": "nm"}
        )

    def plan(self, params: StigmateHillClimb.Params) -> Plan[dict[str, Any]]:
        settings = params.scan_settings()
        ax = Axis.control("A1.x", restore="keep")
        ay = Axis.control("A1.y", restore="keep")
        bound = Bound(
            max_excursion=max(
                _PREWRITE_BOUND_FACTOR * params.max_excursion_m,
                _PREWRITE_STEP_FACTOR * params.initial_step_m,
            ),
            reason=(
                "The sharpness metric is not tracking stigmation at this "
                "magnification; zoom in to a fringe-bearing area first. "
                "Nothing was kept."
            ),
        )

        result = yield from hill_climb(
            [ax, ay],
            settings=settings,
            detector=params.detector,
            metric=metric(_METRIC),
            initial_step=params.initial_step_m,
            min_step=params.min_step_m,
            max_iterations=params.max_iterations,
            prefix="stigmate-probe",
            # Stigmate puts a rejected candidate back before trying the other
            # axis, so each axis is explored around a corrector state that is
            # otherwise the current best.
            revert_rejected=True,
            bound=bound,
        )

        yield from guard(
            result,
            fail_when=lambda r: r.excursion > params.max_excursion_m,
            # No improvement term, deliberately: see the max_excursion_m note.
            message=lambda r: (
                f"A1 walked {r.excursion * 1e9:.1f} nm from the start, beyond the "
                f"{params.max_excursion_m * 1e9:.0f} nm excursion bound — the "
                "sharpness metric is not tracking stigmation at this "
                "magnification (lattice fringes unresolved?); zoom in to a "
                "fringe-bearing area first. Nothing was kept."
            ),
        )

        key = yield from commit(
            result.best,
            settings=settings,
            detector=params.detector,
            prefix="stigmate-final",
        )
        return {
            "best_a1_x_m": float(result.best[ax]),
            "best_a1_y_m": float(result.best[ay]),
            "best_metric": float(result.best_metric),
            "metric_improvement": float(result.improvement),
            "iterations": result.iterations,
            "key": key,
        }


__all__ = ["StigmateHillClimb"]
