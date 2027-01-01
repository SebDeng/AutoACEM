"""Autofocus: hill-climb defocus to maximize image sharpness.

Sharpness metric is the normalized variance (var / mean^2) of the frame,
which is dose-insensitive to first order. The found focus survives the
engine's state restore via ``keep_on_success`` — but only when the metric
actually responded to defocus: a blind metric (featureless view, survey
magnification) fails the run, and the engine's failure path restores the
starting state instead of keeping a noise-picked "optimum".

The search itself is :func:`autoacem.plans.steps.hill_climb`, shared with
``stigmate``. What is left here is what actually differs between the two:
which axis, which metric, and which guard predicate.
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
    commit,
    guard,
    hill_climb,
)
from ..plans.metrics import metric
from .engine import Recipe

#: One word to change when the fringe-band (FFT ring) metric lands.
_METRIC = "normalized_variance"


class AutofocusHillClimb(Recipe):
    name: ClassVar[str] = "autofocus_hill_climb"
    title: ClassVar[str] = "Autofocus"
    category: ClassVar[str] = "tuning"
    summary: ClassVar[str] = (
        "Search defocus for the sharpest image, then keep that focus."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    keep_on_success: ClassVar[frozenset[str]] = frozenset({"defocus_m"})

    class Params(ScanParams):
        # Values stay SI internally; "unit"/"scale" schema extras tell every UI
        # face (web forms, future MCP) how to present them to humans.
        dwell_time_s: DwellSeconds = 5e-7
        initial_step_m: float = Field(
            default=5e-7, json_schema_extra={"unit": "m", "scale": "nm"}
        )
        min_step_m: float = Field(
            default=2e-8, json_schema_extra={"unit": "m", "scale": "nm"}
        )
        max_iterations: int = 48
        # Blindness threshold: a walk that ends beyond 2x min_step from the
        # start must have improved the metric by at least this fraction, or
        # the "optimum" was noise and the run fails (state restored).
        # Calibrated on the twin: a genuine fine-focus recovery measures
        # ~2.4% (metric dominated by particle envelopes), a coarse recovery
        # 8-40%, a blind walk at survey magnification +0.05%.
        min_improvement: float = Field(default=0.01, ge=0.0, le=1.0)
        # Run-level runaway bound, measured from the driver's per-run baseline
        # rather than from each climb's own start — which is what makes it
        # survive composition. A workflow that refocuses every few tiles gets
        # one guard per climb, each judged against where THAT climb began, so
        # a blind view lets the focus random-walk across an atlas while every
        # individual guard passes; this is the limit on the whole excursion.
        #
        # The default is deliberately loose, because a FIRST focus legitimately
        # travels microns (the twin boots 1 um off-focus on purpose). A
        # workflow that refocuses to chase drift should pass a much tighter one
        # — see SurveyTuneAtlas.refocus_max_excursion_m — since a drift
        # correction has no business moving focus by more than a fraction of a
        # micron.
        max_excursion_m: float = Field(
            default=2e-5, gt=0.0, json_schema_extra={"unit": "m", "scale": "um"}
        )

    def plan(self, params: AutofocusHillClimb.Params) -> Plan[dict[str, Any]]:
        settings = params.scan_settings()
        axis = Axis.defocus(restore="keep")

        result = yield from hill_climb(
            [axis],
            settings=settings,
            detector=params.detector,
            metric=metric(_METRIC),
            initial_step=params.initial_step_m,
            min_step=params.min_step_m,
            max_iterations=params.max_iterations,
            prefix="autofocus-probe",
            # Autofocus leaves a rejected candidate where it is; the next
            # probe writes over it and the commit fixes the end state. Stigmate
            # reverts. That difference was invisible until it became this flag.
            revert_rejected=False,
            bound=Bound(
                max_excursion=params.max_excursion_m,
                reason=(
                    "The view has no focus-sensitive features at this "
                    "magnification; move to a feature-rich area or zoom in. "
                    "Nothing was kept."
                ),
            ),
        )

        yield from guard(
            result,
            fail_when=lambda r: (
                r.excursion > 2.0 * params.min_step_m
                and r.improvement < params.min_improvement
            ),
            message=lambda r: (
                f"no focus signal: defocus walked {r.excursion * 1e9:.0f} nm from "
                f"the start for only {r.improvement:.1%} metric improvement "
                f"(threshold {params.min_improvement:.0%}) — the view has no "
                "focus-sensitive features at this magnification; move to a "
                "feature-rich area or zoom in. Nothing was kept."
            ),
        )

        key = yield from commit(
            result.best,
            settings=settings,
            detector=params.detector,
            prefix="autofocus-final",
        )
        return {
            "best_defocus_m": float(result.best[axis]),
            "best_metric": float(result.best_metric),
            "metric_improvement": float(result.improvement),
            "iterations": result.iterations,
            "key": key,
        }


__all__ = ["AutofocusHillClimb"]
