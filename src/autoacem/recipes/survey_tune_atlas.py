"""Survey, tune, atlas — the first workflow composed from other workflows.

Focus the current view, then tile an atlas across the stage, refocusing every
few tiles as the sample's height drifts under the beam. Written before the
plan protocol this needed a seventh bespoke loop; written on it, the body is
four statements and the interesting parts are borrowed whole:

* ``AutofocusHillClimb().plan(...)`` runs inside this plan through ``yield
  from`` — guards, bounds, provenance and all — because a plan composes with
  Python's own operator and nothing else;
* ``tile(between=..., every=...)`` is where "refocus every N tiles" lives, so
  the periodic retune is two arguments rather than a hand-written loop.

Its parameters are its children's: ``Params`` nests
``AutofocusHillClimb.Params`` and ``GridAtlas.Params`` rather than re-declaring
their fields flat. Nesting is the promotion mechanism — the form shows a group
per child, and what this workflow lifts to its own top level
(``refocus_every``) is what it genuinely owns.

**A refocus that finds no signal fails the whole run, deliberately.** The guard
is latched by the driver precisely so a composing plan cannot shrug it off, and
tiling on blindly after the metric went flat is worse than stopping: the
already-acquired tiles are on disk flagged ``complete=False``, and the engine
restores the column. A partial, honest atlas beats a full, blurred one.

That guard alone is not enough, and the gap is worth naming: it judges each
refocus against where *that* refocus began, so on a marginal view the focus can
random-walk across the map while every individual guard passes. The run-level
``refocus_max_excursion_m`` is the limit that survives composition, because the
driver measures it from the run's baseline rather than the climb's — but it is
a runaway backstop, not a drift budget: the baseline is where the run started,
so the opening search spends from the same allowance. Bounding the refocuses
alone would need a bound the driver can rebase mid-run; it cannot, and that is
recorded rather than papered over.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field

from ..instrument.types import OpticalMode
from ..plans import Axis, Plan, Read, montage_step, tile
from .autofocus import AutofocusHillClimb
from .engine import Recipe
from .grid_atlas import GridAtlas


class SurveyTuneAtlas(Recipe):
    """Survey, tune, atlas: focus, then tile a map, refocusing as it goes."""

    name: ClassVar[str] = "survey_tune_atlas"
    title: ClassVar[str] = "Survey, tune, atlas"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Focus the view, then tile an atlas across the stage, refocusing every "
        "few tiles."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    # The focus this workflow finds is worth keeping; the stage is not.
    keep_on_success: ClassVar[frozenset[str]] = frozenset({"defocus_m"})

    class Params(BaseModel):
        focus: AutofocusHillClimb.Params = Field(
            default_factory=AutofocusHillClimb.Params
        )
        atlas: GridAtlas.Params = Field(default_factory=GridAtlas.Params)
        #: Tiles between refocuses. 0 focuses once at the start and never again.
        refocus_every: int = Field(default=3, ge=0, le=400)
        #: How far the focus may travel from where this run started, in total.
        #:
        #: The per-climb guard cannot see this: it judges each refocus against
        #: where that refocus began, so on a marginal view the focus can
        #: random-walk across the map while every individual guard passes. The
        #: driver measures this one from the RUN's baseline, so it is the limit
        #: that survives composition.
        #:
        #: Honest about what that means: the baseline is the defocus at the
        #: start of the run, so this budget covers the opening search AND all
        #: the drift corrections together. It catches a runaway, not a slow
        #: walk that stays inside the budget — bounding the refocuses alone
        #: would need the driver to rebase a bound mid-run, which it cannot.
        refocus_max_excursion_m: float = Field(
            default=2e-6, gt=0.0, json_schema_extra={"unit": "m", "scale": "um"}
        )

    def plan(self, params: SurveyTuneAtlas.Params) -> Plan[dict[str, Any]]:
        focus = yield from AutofocusHillClimb().plan(params.focus)

        # The periodic retunes are drift corrections, not searches: same
        # recipe, much tighter runaway bound.
        refocus_params = params.focus.model_copy(
            update={"max_excursion_m": params.refocus_max_excursion_m}
        )

        def refocus(_row: int, _col: int) -> Plan[dict[str, Any]]:
            return AutofocusHillClimb().plan(refocus_params)

        walked = yield from tile(
            rows=params.atlas.rows,
            cols=params.atlas.cols,
            overlap=params.atlas.overlap,
            settings=params.atlas.scan_settings(),
            detector=params.atlas.detector,
            key_prefix="atlas-tiles",
            label="atlas tile",
            between=refocus if params.refocus_every else None,
            every=params.refocus_every,
        )
        map_key = yield from montage_step(
            walked.tiles,
            rows=params.atlas.rows,
            cols=params.atlas.cols,
            overlap=params.atlas.overlap,
            key_prefix="atlas-map",
        )
        # Read the focus back rather than reporting the opening autofocus's
        # answer: with refocus_every set, the last periodic retune is what the
        # column actually holds and what keep_on_success keeps. Reporting the
        # first one would name a defocus that has not been true for most of
        # the run.
        final_focus = yield Read(axis=Axis.defocus())
        return {
            "initial_focus_m": focus["best_defocus_m"],
            "final_focus_m": final_focus,
            "focus_iterations": focus["iterations"],
            "refocus_every": params.refocus_every,
            "tiles": params.atlas.rows * params.atlas.cols,
            "rows": params.atlas.rows,
            "cols": params.atlas.cols,
            "step_m": walked.step_m,
            "field_of_view_m": walked.field_of_view_m,
            "tiles_key": walked.key,
            "map_key": map_key,
            "keys": [walked.key, map_key],
        }


__all__ = ["SurveyTuneAtlas"]
