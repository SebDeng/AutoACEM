"""Dock panels of the AutoACEM console."""

from .column_board import ColumnBoardPanel
from .compute_panel import ComputePanel
from .engineering_panel import EngineeringPanel
from .image_panel import ImagePanel
from .instrument_panel import InstrumentPanel
from .log_panel import LogPanel
from .metadata_panel import MetadataPanel
from .positions_panel import PositionsPanel
from .results_panel import ResultsPanel
from .run_panel import RunPanel

__all__ = [
    "ColumnBoardPanel",
    "ComputePanel",
    "EngineeringPanel",
    "ImagePanel",
    "InstrumentPanel",
    "LogPanel",
    "MetadataPanel",
    "PositionsPanel",
    "ResultsPanel",
    "RunPanel",
]
