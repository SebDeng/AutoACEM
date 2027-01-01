"""Recipe registry and public re-exports."""

from __future__ import annotations

from .approach_roi import ApproachRoi
from .autofocus import AutofocusHillClimb
from .autofocus_parabola import AutofocusParabola
from .beam_pattern import BeamPattern
from .engine import Engine, ModeLockedMicroscope, Recipe, RecipeContext, RecipeResult
from .find_carrier_edge import FindCarrierEdge
from .find_carrier_frame import FindCarrierFrame
from .find_carrier_teeth import FindCarrierTeeth
from .focal_series import FocalSeries
from .grid_atlas import GridAtlas
from .idpc import Idpc
from .inspect_flanks import InspectFlanks
from .map_carrier_edge import MapCarrierEdge
from .measure_aberrations import MeasureAberrations
from .measure_drift import MeasureDrift
from .ptychography_scan import PtychographyScan
from .single_haadf import SingleHaadf
from .stigmate import StigmateHillClimb
from .survey_tune_atlas import SurveyTuneAtlas
from .tilt_series import TiltSeries
from .trace_carrier_boundary import TraceCarrierBoundary

RECIPES: dict[str, type[Recipe]] = {
    SingleHaadf.name: SingleHaadf,
    AutofocusHillClimb.name: AutofocusHillClimb,
    AutofocusParabola.name: AutofocusParabola,
    StigmateHillClimb.name: StigmateHillClimb,
    GridAtlas.name: GridAtlas,
    FocalSeries.name: FocalSeries,
    TiltSeries.name: TiltSeries,
    SurveyTuneAtlas.name: SurveyTuneAtlas,
    FindCarrierEdge.name: FindCarrierEdge,
    FindCarrierTeeth.name: FindCarrierTeeth,
    MapCarrierEdge.name: MapCarrierEdge,
    InspectFlanks.name: InspectFlanks,
    TraceCarrierBoundary.name: TraceCarrierBoundary,
    BeamPattern.name: BeamPattern,
    MeasureDrift.name: MeasureDrift,
    MeasureAberrations.name: MeasureAberrations,
    PtychographyScan.name: PtychographyScan,
    ApproachRoi.name: ApproachRoi,
    Idpc.name: Idpc,
}

__all__ = [
    "RECIPES",
    "ApproachRoi",
    "AutofocusHillClimb",
    "AutofocusParabola",
    "BeamPattern",
    "Engine",
    "FindCarrierEdge",
    "FindCarrierFrame",
    "FindCarrierTeeth",
    "FocalSeries",
    "GridAtlas",
    "Idpc",
    "InspectFlanks",
    "MapCarrierEdge",
    "MeasureAberrations",
    "MeasureDrift",
    "ModeLockedMicroscope",
    "PtychographyScan",
    "Recipe",
    "RecipeContext",
    "RecipeResult",
    "SingleHaadf",
    "StigmateHillClimb",
    "SurveyTuneAtlas",
    "TiltSeries",
    "TraceCarrierBoundary",
]
