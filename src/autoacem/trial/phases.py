"""The trial's seven phases and the steps each may run, enforced in code (DESIGN §3.34).

Every step checks the trial's phase and refuses a step outside it, and the refusal is in the
record: a limit written only in an operator's or an agent's instructions does not bind.
``close`` is allowed in every phase.

Phase changes go one way: to the same phase, to the next, or to ``close``. Anything else needs a
reason (``override``), and is recorded with it.
"""

from __future__ import annotations

from ..errors import SafetyError

#: The phases, in order.
PHASES: tuple[str, ...] = ("start", "lamella", "pt", "tune", "zone", "image", "close")

#: Each phase's steps.
STEPS_BY_PHASE: dict[str, frozenset[str]] = {
    "start": frozenset({"reset", "flash", "start", "look-lm"}),
    "lamella": frozenset({"centre-lm", "mag-lm", "look-lm", "lamella", "height"}),
    "pt": frozenset({"to-stem", "frame", "goto", "focus-pt"}),
    "tune": frozenset({"tune-probe", "focus-pt", "tune-ladder", "reload-pt"}),
    "zone": frozenset({"frame", "goto", "park", "tilt-zone", "look-here"}),
    "image": frozenset({"place-field", "image-field"}),
    "close": frozenset(),
}

#: Steps every phase allows.
ALWAYS: frozenset[str] = frozenset({"close"})

#: The steps a reviewed driver may propose: one drives, another reviews and runs. Reset and the
#: flash are the reviewer's.
REVIEWED: frozenset[str] = frozenset(
    {
        "start",
        "look-lm",
        "centre-lm",
        "mag-lm",
        "lamella",
        "height",
        "to-stem",
        "frame",
        "goto",
        "focus-pt",
        "tune-probe",
        "tune-ladder",
        "park",
        "look-here",
        "tilt-zone",
        "place-field",
        "image-field",
        "close",
    }
)


class PhaseRefused(SafetyError):
    """A step outside the trial's phase, or a phase change out of order: nothing ran."""


def allowed(phase: str | None, step: str) -> bool:
    """Whether ``step`` may run in ``phase``."""
    if step in ALWAYS:
        return True
    return phase in STEPS_BY_PHASE and step in STEPS_BY_PHASE[phase]


def check_step(phase: str | None, step: str) -> None:
    """Refuse ``step`` unless the phase allows it; the message names what the phase allows."""
    if allowed(phase, step):
        return
    if phase not in STEPS_BY_PHASE:
        raise PhaseRefused(f"{step}: the trial has no phase set (autoacem trial phase NAME)")
    names = ", ".join(sorted(STEPS_BY_PHASE[phase] | ALWAYS))
    raise PhaseRefused(f"{step} is not a step of the {phase} phase, which allows: {names}")


def check_change(current: str | None, new: str, override: str = "") -> None:
    """Refuse a phase change that is not to the same phase, the next one, or ``close``."""
    if new not in PHASES:
        raise PhaseRefused(f"no phase {new!r}; the phases are {', '.join(PHASES)}")
    if override.strip() or new in ("close", current):
        return
    following = PHASES[PHASES.index(current) + 1] if current in PHASES[:-1] else None
    if current is None and new == PHASES[0]:
        return
    if new != following:
        raise PhaseRefused(
            f"the trial is in {current}; the next phase is {following}. Going to {new} "
            "needs --override with the reason"
        )


__all__ = [
    "ALWAYS",
    "PHASES",
    "REVIEWED",
    "STEPS_BY_PHASE",
    "PhaseRefused",
    "allowed",
    "check_change",
    "check_step",
]
