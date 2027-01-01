"""Verbs on the data: what a series can be asked for, by the kind of series it is.

A reconstruction is asked for on the 4D series, an atom count on the HAADF
frame, the inspector on any image — from the Results gallery, from a
window's context menu, from the palette — and the same registry answers all
three, so a new capability (a new compute kind, say) is one entry here and
every surface grows it. This module is Qt-free: it says which verbs apply;
the console says what each one does.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Verb:
    name: str
    label: str
    #: The data kinds the verb applies to; ``"any"`` for every series.
    kinds: frozenset[str]
    #: Needs the compute plane (a configured, reachable manager with the kind).
    needs_compute: bool = False
    #: Only offered from a window showing the series (it acts on the view).
    in_window_only: bool = False


def data_kind(attrs: Mapping[str, str], key: str = "") -> str:
    """What a stored series is: ``4d``, ``reconstruction``, ``panther`` or ``frame``.

    From its root attributes, and — for the Panther's raw segments, which a
    plan stashes like any frames — from the key the ``idpc`` workflow gives
    them (``data.panther.SEGMENTS_PREFIX``).
    """
    if key.startswith("panther-segments-"):
        return "panther"
    plane = str(attrs.get("plane", ""))
    if plane == "diffraction":
        return "4d"
    if plane == "reconstruction":
        return "reconstruction"
    return "frame"


VERBS: tuple[Verb, ...] = (
    Verb("open", "Open in a workspace window", frozenset({"any"})),
    Verb("reconstruct", "Reconstruct on GPU…", frozenset({"4d"}), needs_compute=True),
    Verb("idpc", "Reconstruct iDPC…", frozenset({"panther"})),
    Verb("export_npz", "Export segments (.npz)…", frozenset({"panther"})),
    Verb("metadata", "Show metadata", frozenset({"any"}), in_window_only=True),
    Verb("engineer", "Atomic engineering on this frame", frozenset({"frame"}), in_window_only=True),
    # What the window shows, levels and colormap included (DESIGN §3.26).
    Verb("claude", "Send to Claude", frozenset({"any"}), in_window_only=True),
)


def verbs_for(kind: str, *, compute: bool, in_window: bool) -> list[Verb]:
    """The verbs a series of ``kind`` gets, in menu order."""
    chosen = []
    for verb in VERBS:
        if "any" not in verb.kinds and kind not in verb.kinds:
            continue
        if verb.needs_compute and not compute:
            continue
        if verb.in_window_only and not in_window:
            continue
        chosen.append(verb)
    return chosen


__all__ = ["VERBS", "Verb", "data_kind", "verbs_for"]
