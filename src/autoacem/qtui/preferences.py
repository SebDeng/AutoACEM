"""Console preferences that outlive a session, on the same QSettings store.

Session *layout* lives in ``session.json`` next to the data (it belongs to the
data root); preferences are per-operator and per-machine, so they ride in
QSettings alongside the theme choice.
"""

from __future__ import annotations

from dataclasses import dataclass

from .theme import console_settings
from .workspace import DEFAULT_MAX_PANELS

_MAX_PANELS_KEY = "workspace/max_panels"
_LIVE_VIEW_SIZE_KEY = "live_view/size_px"
_LIVE_VIEW_DWELL_KEY = "live_view/dwell_us"

# One tile is legitimate (a single big viewport); past a couple of dozen the
# tiles are postage stamps and the operator wants another workspace anyway.
MIN_PANELS_PER_WORKSPACE = 1
MAX_PANELS_PER_WORKSPACE = 32


def clamp_max_panels(value: int) -> int:
    return max(MIN_PANELS_PER_WORKSPACE, min(MAX_PANELS_PER_WORKSPACE, int(value)))


def load_max_panels() -> int:
    """Tiles one workspace grows to before new data opens another workspace."""
    raw = console_settings().value(_MAX_PANELS_KEY, DEFAULT_MAX_PANELS)
    try:
        return clamp_max_panels(int(raw))
    except (TypeError, ValueError):  # a hand-edited or stale value must not brick the console
        return DEFAULT_MAX_PANELS


def save_max_panels(value: int) -> None:
    console_settings().setValue(_MAX_PANELS_KEY, clamp_max_panels(value))


_COLUMN_EXPANDED_KEY = "instrument/column_expanded"


def load_column_expanded() -> bool:
    """Whether the Instrument dock opens with the column board unfolded (default: folded)."""
    raw = console_settings().value(_COLUMN_EXPANDED_KEY, False)
    return str(raw).lower() in ("1", "true", "yes")


def save_column_expanded(expanded: bool) -> None:
    console_settings().setValue(_COLUMN_EXPANDED_KEY, bool(expanded))


_SIDEBAR_KEY = "sidebar/panel"
DEFAULT_SIDEBAR_PANEL = "run"


def load_sidebar_panel() -> str:
    """The sidebar panel the console opens with; ``""`` means folded."""
    raw = console_settings().value(_SIDEBAR_KEY, DEFAULT_SIDEBAR_PANEL)
    return str(raw) if raw is not None else DEFAULT_SIDEBAR_PANEL


def save_sidebar_panel(name: str) -> None:
    console_settings().setValue(_SIDEBAR_KEY, str(name))


# -- live view ------------------------------------------------------------------
#
# Live view is for framing and focusing, so frame rate beats pixel count: a
# full-size frame at survey dwell would arrive every few seconds and feel
# broken. The default, 512 px at 1 us, is ~0.26 s of scan. It is a preference
# and not site config because it is taste (how much detail against how much
# lag), and the column does not care.
DEFAULT_LIVE_VIEW_SIZE_PX = 512
DEFAULT_LIVE_VIEW_DWELL_US = 1.0
# 64 px is a thumbnail; past 2048 a frame is seconds even at 1 us. 0.1 us
# is below any scan generator's floor; at 200 us a 512 frame is already 52 s,
# which is a scan, not a view. Neither bound is a hardware limit — ScanSettings
# holds those — they keep the dialog from offering a "live" view that is not.
MIN_LIVE_VIEW_SIZE_PX = 64
MAX_LIVE_VIEW_SIZE_PX = 2048
MIN_LIVE_VIEW_DWELL_US = 0.1
MAX_LIVE_VIEW_DWELL_US = 200.0


@dataclass(frozen=True)
class LiveViewPreference:
    """How the free-running live view scans: frame edge and per-pixel dwell."""

    size_px: int = DEFAULT_LIVE_VIEW_SIZE_PX
    dwell_us: float = DEFAULT_LIVE_VIEW_DWELL_US

    @property
    def frame_time_s(self) -> float:
        """One frame's scan time, flyback and overheads aside — what the operator waits."""
        return self.size_px * self.size_px * self.dwell_us * 1e-6


def clamp_live_view(pref: LiveViewPreference) -> LiveViewPreference:
    return LiveViewPreference(
        size_px=max(MIN_LIVE_VIEW_SIZE_PX, min(MAX_LIVE_VIEW_SIZE_PX, int(pref.size_px))),
        dwell_us=max(MIN_LIVE_VIEW_DWELL_US, min(MAX_LIVE_VIEW_DWELL_US, float(pref.dwell_us))),
    )


def load_live_view() -> LiveViewPreference:
    """The live view's scan, as last saved; the shipped default when unset or unreadable."""
    settings = console_settings()
    try:
        size_px = int(settings.value(_LIVE_VIEW_SIZE_KEY, DEFAULT_LIVE_VIEW_SIZE_PX))
        dwell_us = float(settings.value(_LIVE_VIEW_DWELL_KEY, DEFAULT_LIVE_VIEW_DWELL_US))
    except (TypeError, ValueError):  # as for max_panels: a stale value must not brick the console
        return LiveViewPreference()
    return clamp_live_view(LiveViewPreference(size_px=size_px, dwell_us=dwell_us))


def save_live_view(pref: LiveViewPreference) -> None:
    pref = clamp_live_view(pref)
    settings = console_settings()
    settings.setValue(_LIVE_VIEW_SIZE_KEY, pref.size_px)
    settings.setValue(_LIVE_VIEW_DWELL_KEY, pref.dwell_us)


__all__ = [
    "DEFAULT_LIVE_VIEW_DWELL_US",
    "DEFAULT_LIVE_VIEW_SIZE_PX",
    "DEFAULT_SIDEBAR_PANEL",
    "MAX_LIVE_VIEW_DWELL_US",
    "MAX_LIVE_VIEW_SIZE_PX",
    "MAX_PANELS_PER_WORKSPACE",
    "MIN_LIVE_VIEW_DWELL_US",
    "MIN_LIVE_VIEW_SIZE_PX",
    "MIN_PANELS_PER_WORKSPACE",
    "LiveViewPreference",
    "clamp_live_view",
    "clamp_max_panels",
    "load_column_expanded",
    "load_live_view",
    "load_max_panels",
    "load_sidebar_panel",
    "save_column_expanded",
    "save_live_view",
    "save_max_panels",
    "save_sidebar_panel",
]


# -- the Claude panel's terminal (DESIGN §3.26) ------------------------------------

_TERMINAL_FONT_KEY = "claude/font_px"
DEFAULT_TERMINAL_FONT_PX = 13
MIN_TERMINAL_FONT_PX = 8
MAX_TERMINAL_FONT_PX = 32


def clamp_terminal_font_px(value: int) -> int:
    return max(MIN_TERMINAL_FONT_PX, min(MAX_TERMINAL_FONT_PX, int(value)))


def load_terminal_font_px() -> int:
    """The terminal's font size; Ctrl+wheel over the terminal changes it."""
    raw = console_settings().value(_TERMINAL_FONT_KEY, DEFAULT_TERMINAL_FONT_PX)
    try:
        return clamp_terminal_font_px(int(raw))
    except (TypeError, ValueError):
        return DEFAULT_TERMINAL_FONT_PX


def save_terminal_font_px(value: int) -> None:
    console_settings().setValue(_TERMINAL_FONT_KEY, clamp_terminal_font_px(value))
