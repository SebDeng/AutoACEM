"""Drive a plan with canned replies — no instrument, no store, no threads.

This is what makes a plan's *control logic* unit-testable. ``hill_climb``'s
step-halving, direction flipping and stopping rule can be asserted against a
synthetic metric landscape in milliseconds, instead of only ever being
observed indirectly through a twin acquisition that takes half a second per
probe.

Use :func:`run_scripted` for the logic and the real engine for the physics.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import Any, TypeVar

from .messages import (
    Acquire,
    Compute,
    Guard,
    GuardFailure,
    Msg,
    Read,
    ReadStageLimits,
    Set,
    Stash,
)

T = TypeVar("T")


def run_scripted(
    plan: Generator[Msg, Any, T],
    respond: Callable[[Msg], Any],
) -> tuple[list[Msg], T]:
    """Run ``plan`` to completion, answering each message with ``respond``.

    Returns every message the plan yielded, in order, and its return value —
    so a test can assert on the *sequence of intents* as well as the outcome.
    """
    messages: list[Msg] = []
    reply: Any = None
    while True:
        try:
            msg = plan.send(reply)
        except StopIteration as done:
            return messages, done.value
        messages.append(msg)
        reply = respond(msg)


def landscape_responder(
    metric_of: Callable[[dict[str, float]], float],
    *,
    start: dict[str, float] | None = None,
) -> Callable[[Msg], Any]:
    """A responder that models the column as a dict of axis labels to values.

    ``metric_of`` turns that state into a score, so a test writes the objective
    landscape directly (``lambda s: -abs(s["defocus"] - 3e-8)``) and asserts
    that the search finds its peak.
    """
    state = dict(start or {})

    def respond(msg: Msg) -> Any:
        if isinstance(msg, Read):
            return state.setdefault(msg.axis.label, 0.0)
        if isinstance(msg, Set):
            state[msg.axis.label] = msg.value
            return None
        if isinstance(msg, Acquire):
            return [_ScriptedValue(metric_of(dict(state)))] * len(msg.detectors)
        if isinstance(msg, ReadStageLimits):
            # A scripted column has no stage, so it knows no travel —
            # which a plan must read as 'do not clip', not 'no limit'.
            return {}
        if isinstance(msg, Stash):
            return f"scripted-{msg.prefix}"
        if isinstance(msg, Guard):
            # Faithful to the driver: a guard failure is raised here, never by
            # the plan, so the scripted band tests the same contract.
            if msg.failed:
                raise GuardFailure(msg.message)
            return None
        if isinstance(msg, Compute):
            frame = msg.args[0] if msg.args else None
            if isinstance(frame, _ScriptedValue):
                return float(frame)
            return msg.fn(*msg.args, **dict(msg.kwargs))
        return None

    return respond


class _ScriptedValue(float):
    """A float that also answers ``.data`` — stands in for a scored frame."""

    @property
    def data(self) -> _ScriptedValue:
        return self


__all__ = ["landscape_responder", "run_scripted"]
