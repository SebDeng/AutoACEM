"""Exception hierarchy for AutoACEM.

Every error raised by the platform derives from AutoAcemError so callers can
catch platform failures without swallowing programming errors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .survey_contract import MotionDecision


class AutoAcemError(Exception):
    """Base class for all AutoACEM errors."""


class ConfigError(AutoAcemError):
    """Configuration file missing, malformed, or failing schema validation."""


class AdapterError(AutoAcemError):
    """A hardware/backend adapter failed to execute a command."""


class NotSupportedError(AdapterError):
    """The configured backend does not support the requested capability."""


class RecipeError(AutoAcemError):
    """A recipe failed during execution."""


class SurveyExhausted(RecipeError):
    """A bounded survey ended without finding its requested feature."""


class DataStoreError(AutoAcemError):
    """A stored series was used inconsistently (mixed frame shapes, writes
    after close). Not a missing key — that stays a KeyError."""


class SessionError(AutoAcemError):
    """A work session could not be created, opened or repaired: no door, two
    doors, a foreign or newer-format file, a folder that is not empty."""


class ComputeError(AutoAcemError):
    """The compute plane refused or lost something: a kind without a command, a
    task the cluster cannot run, a result that will not import."""


class SafetyError(AutoAcemError):
    """A safety boundary was about to be violated; the action was refused."""


class SurveySafetyViolation(SafetyError):
    """A stage move was refused by the configured survey motion policy."""

    def __init__(self, decision: MotionDecision) -> None:
        self.decision = decision
        if decision.reason == "survey_envelope":
            message = (
                "stage destination is outside the configured survey envelope — "
                "the move was refused before it was commanded"
            )
        elif decision.reason == "axis_limit":
            message = (
                "stage destination is outside the column's travel — "
                "the move was refused before it was commanded"
            )
        else:
            message = (
                "stage destination has unknown XY coordinates and cannot be checked "
                "against the survey envelope — the move was refused before it was commanded"
            )
        super().__init__(message)


class ModeLockViolation(SafetyError):
    """An optical-mode switch was attempted while a recipe holds the mode lock.

    STEM<->TEM round trips walk the aberrations, so
    a recipe declares its optical mode once and implicit switching is refused.
    """
