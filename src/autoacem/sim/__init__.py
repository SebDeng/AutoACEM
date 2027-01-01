"""Searches run against the twin: one trial, or a sweep across scenarios.

The twin says what *one* run looks like. The search lab (console: Twin ▸
Search lab…) asks the next question — what the same search does from many
parked positions, detectors and noise levels — and that is what lives here.
Nothing in this package is used by a real run.
"""

from .edge_search import (
    PARK_RING_M,
    Scenario,
    SearchCancelled,
    SweepRow,
    TrialOutcome,
    default_scenarios,
    run_trial,
    sweep,
    twin_responder,
)

__all__ = [
    "PARK_RING_M",
    "Scenario",
    "SearchCancelled",
    "SweepRow",
    "TrialOutcome",
    "default_scenarios",
    "run_trial",
    "sweep",
    "twin_responder",
]
