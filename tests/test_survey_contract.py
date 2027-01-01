"""Tests for the configuration-owned survey safety contract."""

from __future__ import annotations

import pytest

from autoacem.instrument.types import StagePosition
from autoacem.survey_contract import MotionPolicy, SurveyContract, contract_digest


def test_circle_rejects_a_box_corner() -> None:
    """A rectangular adapter limit must not allow an unsafe radial corner."""
    contract = SurveyContract.for_testing(radius_m=990e-6)

    decision = MotionPolicy(contract).decide(
        StagePosition(x=800e-6, y=800e-6),
        relative=False,
        current=StagePosition(x=0.0, y=0.0),
        axis_limits={"x": (-990e-6, 990e-6), "y": (-990e-6, 990e-6)},
    )

    assert not decision.allowed
    assert decision.reason == "survey_envelope"
    assert decision.radius_m == pytest.approx((800e-6**2 + 800e-6**2) ** 0.5)


def test_relative_move_is_resolved_against_current_stage() -> None:
    """Relative moves are judged at their destination, not their increment."""
    decision = MotionPolicy(SurveyContract.for_testing(990e-6)).decide(
        StagePosition(x=200e-6),
        relative=True,
        current=StagePosition(x=850e-6, y=0.0),
        axis_limits={},
    )

    assert not decision.allowed
    assert decision.reason == "survey_envelope"
    assert decision.target.x == pytest.approx(1_050e-6)


def test_axis_limit_can_tighten_the_survey_envelope() -> None:
    """Adapter limits may make the configured radial region stricter."""
    decision = MotionPolicy(SurveyContract.for_testing(radius_m=990e-6)).decide(
        StagePosition(x=600e-6, y=0.0),
        relative=False,
        current=StagePosition(x=0.0, y=0.0),
        axis_limits={"x": (-500e-6, 500e-6)},
    )

    assert not decision.allowed
    assert decision.reason == "axis_limit"
    assert decision.radius_m == pytest.approx(600e-6)


def test_missing_current_xy_is_refused_when_a_move_omits_xy() -> None:
    """A radial guarantee cannot be made without a finite absolute XY target."""
    decision = MotionPolicy(SurveyContract.for_testing(radius_m=990e-6)).decide(
        StagePosition(z=1e-6),
        relative=False,
        current=StagePosition(x=None, y=0.0, z=0.0),
        axis_limits={},
    )

    assert not decision.allowed
    assert decision.reason == "unknown_xy"
    assert decision.radius_m is None


@pytest.mark.parametrize("coordinate", [float("nan"), float("inf")])
def test_non_finite_xy_is_refused_by_active_enforcement(coordinate: float) -> None:
    """NaN and infinity cannot be treated as a safe survey destination."""
    decision = MotionPolicy(SurveyContract.for_testing(radius_m=990e-6)).decide(
        StagePosition(x=coordinate, y=0.0),
        relative=False,
        current=StagePosition(x=0.0, y=0.0),
        axis_limits={},
    )

    assert not decision.allowed
    assert decision.reason == "unknown_xy"
    assert decision.radius_m is None


def test_contract_digest_is_stable_for_equivalent_contracts() -> None:
    """Comparable contracts get the same provenance identifier."""
    first = SurveyContract.for_testing(radius_m=990e-6)
    equivalent = SurveyContract.model_validate(first.model_dump())

    assert contract_digest(first) == contract_digest(equivalent)
    assert len(contract_digest(first)) == 64
