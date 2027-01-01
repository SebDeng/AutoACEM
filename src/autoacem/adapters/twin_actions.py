"""What an action costs on the column's clock (DESIGN §3.43, the model ``action_time``).

**Why.** Drift, the weather, emission and damage cost only what time costs. Without it, a
650 um move cost what a 1 um one did, a detector went in at no cost, a register Set took no time
at all, and a restore teleported the stage. An agent that measured a drift rate from two frames'
times read the wall clock of a twin running at ``time_scale = 0``.

**What it charges.** Only what a record times (the facts ``time.*`` in ``twin_facts``, each with
its source): a stage move by how far its longest axis travels, interpolated on the measured
rungs; a Z write; a tilt of alpha or beta; a detector's insertion and retraction; a FEG register
Set; loading the alignment file; a flash. The axes of one move travel together, so a move costs
its slowest part. An action with no record (an aperture, the spot, the screen, the valves, the
bare optical-mode switch) costs nothing.

**What it does not.** It adds no settle the records do not have: the stage's call blocks until it
has settled, and the tools' own waits already reach the clock through
``trial/twin_tools``. The acquisitions keep the clock block's overheads (``clock`` in a world's
config), and the optics writes their ``optics_settle_s``.

Pure functions of the facts: the twin calls them and spends what they return.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..instrument.types import StagePosition

if TYPE_CHECKING:
    from .twin_facts import Facts

#: The model's name in ``twin_models``.
MODEL = "action_time"


def _lateral_s(rungs: Sequence[Sequence[float]], distance_um: float) -> float:
    """A lateral move's time for its longest axis' ``distance_um``, on the measured rungs."""
    points = sorted((float(d), float(s)) for d, s in rungs)
    if distance_um <= points[0][0]:
        return points[0][1]  # any real move pays the shortest rung
    for (d0, s0), (d1, s1) in itertools.pairwise(points):
        if distance_um <= d1:
            return s0 + (s1 - s0) * (distance_um - d0) / (d1 - d0)
    (d0, s0), (d1, s1) = points[-2], points[-1]
    return s1 + (s1 - s0) * (distance_um - d1) / (d1 - d0)


def stage_move_s(facts: Facts, before: StagePosition, after: StagePosition) -> float:
    """What moving the stage from ``before`` to ``after`` costs: the command's transaction for a
    move that goes nowhere, else its slowest part (the longest lateral axis on the rungs, a Z
    write, an alpha or a beta tilt), since the axes of one move travel together. Each part is a
    record of a whole call, transaction included, so none is added to another."""

    def moved(axis: str) -> float:
        a, b = getattr(before, axis), getattr(after, axis)
        if a is None or b is None:
            return 0.0
        return abs(float(b) - float(a))

    parts: list[float] = []
    lateral_um = max(moved("x"), moved("y")) * 1e6
    if lateral_um > 0.0:
        parts.append(_lateral_s(facts.value("time.stage.lateral_s"), lateral_um))
    if moved("z") > 0.0:
        parts.append(float(facts.value("time.stage.z_s")))
    if moved("alpha") > 0.0:
        parts.append(float(facts.value("time.stage.alpha_s")))
    if moved("beta") > 0.0:
        parts.append(float(facts.value("time.stage.beta_s")))
    # A move that goes nowhere still costs the command; a real
    # one costs its slowest part, each record its own call's whole time.
    return max(parts) if parts else float(facts.value("time.stage.noop_s"))


def detector_s(facts: Facts, detector: str, inserted: bool) -> float:
    """What inserting (``inserted``) or retracting ``detector`` costs; nothing if never timed."""
    table = facts.value("time.detector.insert_s" if inserted else "time.detector.retract_s")
    return float(table.get(detector, 0.0))


def register_s(facts: Facts, register: str) -> float:
    """What loading and Setting the FEG register ``register`` costs, by whether its name ends in
    STEM or TEM; nothing for a name that ends in neither."""
    table = facts.value("time.gui.register_s")
    name = str(register).strip().upper()
    if name.endswith("STEM"):
        return float(table.get("STEM", 0.0))
    if name.endswith("TEM"):
        return float(table.get("TEM", 0.0))
    return 0.0


def finite_seconds(seconds: float) -> float:
    """``seconds`` as a cost the clock takes: finite and not negative."""
    seconds = float(seconds)
    return seconds if math.isfinite(seconds) and seconds > 0.0 else 0.0


__all__ = ["MODEL", "detector_s", "finite_seconds", "register_s", "stage_move_s"]
