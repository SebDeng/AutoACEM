"""Tools: what serves the picture the operator is watching (DESIGN §3.25).

A workflow (a recipe) makes data: it owns the column for its duration and ends.
A tool does not: it works beside the live view — the drift tracker jogging the
piezo, later the focus and stigmation watchers — for as long as the operator
keeps it on, across the workflows that run meanwhile. So tools belong to the
console, not to a run, and every running one is visible in one place (the
Tools sidebar panel and a status-bar segment).

Qt-free: a tool is a controller fed live frames; the console gives it a
window (``qtui.tool_views``) and a place in the list.
"""

from __future__ import annotations

from .base import Tool, ToolManager, ToolState
from .drift import DriftTracker, DriftTrackerParams

#: Every tool the console offers, in menu order.
TOOLS: dict[str, type[Tool]] = {
    DriftTracker.name: DriftTracker,
}

__all__ = ["TOOLS", "DriftTracker", "DriftTrackerParams", "Tool", "ToolManager", "ToolState"]
