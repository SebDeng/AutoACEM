"""The column status reader: four states, and never an exception.

Twin-only and Qt-free, like the module under test. The point of most of these
is not that a value is rendered but that a FAILURE is rendered honestly: a
column raises on attribute access for anything unlicensed, so
a status panel that cannot survive a refused read is a status panel that will
be blank on the day it matters.
"""

from __future__ import annotations

import math

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.instrument.types import OpticalMode, StagePosition
from autoacem.status import (
    NOT_YET_READABLE,
    format_markdown,
    format_table,
    read_column_status,
)

_LIMITS = {
    "x": (-1e-3, 1e-3),
    "y": (-1e-3, 1e-3),
    "alpha": (-math.radians(35), math.radians(35)),
}


def _twin(**kwargs) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10, **kwargs))


def _read(mic, **kwargs):
    return read_column_status(mic, backend="twin", stage_limits=_LIMITS, **kwargs)


class _Refusing:
    """A backend that answers one read badly, and delegates the rest.

    The house convention for capability tests (see tests/test_instrument_panel)
    is a duck-typed stand-in rather than a mock framework.
    """

    def __init__(self, inner: TwinMicroscope, method: str, exc: Exception) -> None:
        self._inner = inner
        self._method = method
        self._exc = exc

    def __getattr__(self, name: str):
        if name == self._method:

            def raise_it(*_a, **_k):
                raise self._exc

            return raise_it
        return getattr(self._inner, name)


# -- the happy path ----------------------------------------------------------


def test_a_healthy_twin_reads_green_everywhere() -> None:
    mic = _twin()
    try:
        status = _read(mic, identity="AutoACEM Digital Twin")
        assert status.get("vacuum").value == "Ready"
        assert status.get("mode").value == "STEM"
        assert status.get("beam").value == "open"
        assert status.get("holder").state == "ok"
        assert status.get("stage").state == "ok"
        # Only the backend row objects, and rightly: this is not the column.
        assert status.get("backend").state == "attention"
        assert status.worst == "attention"
    finally:
        mic.close()


def test_the_backend_row_says_plainly_that_a_twin_is_not_the_column() -> None:
    """The cheapest safety feature here: nothing else in the window tells an
    operator at a glance that their session reaches no instrument."""
    mic = _twin()
    try:
        entry = _read(mic).get("backend")
        assert entry.state == "attention"
        assert "not the column" in entry.detail
    finally:
        mic.close()


# -- absent vs unknown -------------------------------------------------------


def test_a_capability_the_backend_lacks_reads_absent_not_unknown() -> None:
    """"Cannot" and "did not" are different answers, and the operator needs
    them separated: absent is settled architecture, unknown is a failure to
    find out. On AutoScript the corrector is the real instance of this — the
    corrector is driven through its own software, not through this transport.
    """
    mic = _twin()
    try:
        proxy = _Refusing(mic, "get_control_value", NotSupportedError("no controls"))
        entry = _read(proxy).get("corrector")
        assert entry.state == "absent"
        assert "driven through its own software" in entry.detail
    finally:
        mic.close()


def test_a_read_that_fails_reads_unknown_and_carries_the_reason() -> None:
    mic = _twin()
    try:
        proxy = _Refusing(
            mic, "get_vacuum_state", AdapterError("Valid Analytical license is needed")
        )
        entry = _read(proxy).get("vacuum")
        assert entry.state == "unknown"
        assert "license" in entry.detail
    finally:
        mic.close()


def test_one_refused_read_never_takes_down_the_rest() -> None:
    """The reason this module exists as a per-field reader at all."""
    mic = _twin()
    try:
        proxy = _Refusing(mic, "get_stage", AdapterError("stage not answering"))
        status = _read(proxy)
        assert status.get("holder").state == "unknown"
        assert status.get("stage").state == "unknown"
        assert status.get("vacuum").state == "ok", "the other reads still happened"
        assert status.get("mode").state == "ok"
    finally:
        mic.close()


def test_the_reader_never_raises_even_when_everything_fails() -> None:
    mic = _twin()
    mic.close()  # every read now raises AdapterError
    status = _read(mic)
    for key in ("vacuum", "mode", "beam", "holder", "stage", "detectors"):
        assert status.get(key).state == "unknown", key
    assert status.worst == "unknown"


@pytest.mark.parametrize(
    "method",
    ["get_vacuum_state", "get_optical_mode", "is_beam_blanked", "get_stage",
     "list_stem_detectors", "get_control_value"],
)
def test_the_reader_survives_an_adapter_that_breaks_its_own_contract(method) -> None:
    """Not hypothetical. AutoScriptMicroscope iterates the detector list and
    floats the stage axes OUTSIDE its own _vendor() wrapper, so a server that
    answers a property with something unexpected produces a bare TypeError,
    not an AutoAcemError. This reader runs inline while the console window is
    being built, so one of those escaping means no console at all.
    """
    mic = _twin()
    try:
        proxy = _Refusing(mic, method, TypeError("vendor returned None"))
        status = _read(proxy)  # must not raise
        assert any(e.state == "unknown" for e in status.entries)
    finally:
        mic.close()


def test_the_mode_is_read_exactly_once() -> None:
    """It used to be read twice — once for the entry and once for the enum —
    on the false belief that the adapters cache within a read cycle. On the
    column that is a doubled round trip against the DESIGN 4.0 budget, and the
    second read sat outside the try that makes this module safe.
    """
    mic = _twin()
    calls: list[int] = []
    real = mic.get_optical_mode

    class _Counting:
        def __getattr__(self, name):
            if name == "get_optical_mode":
                def counted():
                    calls.append(1)
                    return real()

                return counted
            return getattr(mic, name)

    try:
        status = _read(_Counting())
        assert calls == [1], "one read per board refresh, not two"
        assert status.get("mode").value == "STEM"
    finally:
        mic.close()


def test_an_identity_that_failed_to_read_is_not_rendered_green() -> None:
    """The callers pass their own fallback string on failure, so "the string
    is non-empty" cannot be the test for whether describe() answered."""
    mic = _twin()
    try:
        entry = _read(
            mic, identity="autoscript - identity unavailable", identity_ok=False
        ).get("identity")
        assert entry.state == "unknown"
        assert "did not answer" in entry.detail
    finally:
        mic.close()


# -- the states that want a human --------------------------------------------


def test_an_unfamiliar_vacuum_word_asks_for_attention_and_to_be_recorded() -> None:
    """An unfamiliar vacuum word is not a fault; it is a fact nobody has
    written down yet.
    """
    mic = _twin(vacuum_state="Pumping")
    try:
        entry = _read(mic).get("vacuum")
        assert entry.state == "attention"
        assert entry.value == "Pumping"
        assert "record it in your site notes" in entry.detail
    finally:
        mic.close()


def test_a_blanked_beam_is_flagged_but_not_called_a_fault() -> None:
    mic = _twin()
    try:
        mic.blank_beam()
        entry = _read(mic).get("beam")
        assert entry.state == "attention"
        assert entry.value == "BLANKED"
        assert "legitimate" in entry.detail
    finally:
        mic.close()


def test_a_stage_outside_our_declared_limits_blames_the_limit_not_the_stage() -> None:
    """This indicator judges OUR belief about the stage. The linear limits are
    an admitted guess, so it may never harden into an accusation.
    """
    mic = _twin()
    try:
        mic.move_stage(StagePosition(x=1.5e-3))  # outside the +/-1000 um guess
        entry = _read(mic).get("stage")
        assert entry.state == "attention"
        assert "x reads" in entry.value
        assert "declared limits" in entry.detail
    finally:
        mic.close()


# -- the holder --------------------------------------------------------------


def test_a_single_tilt_holder_is_reported_and_is_not_a_fault() -> None:
    """A single-tilt holder is normal and the whole stack already handles it."""
    mic = _twin(holder="single_tilt")
    try:
        assert mic.get_stage().beta is None
        entry = _read(mic).get("holder")
        assert entry.state == "ok"
        assert "single-tilt" in entry.value
        assert "inferred" in entry.detail, "say that this is not a holder read"
    finally:
        mic.close()


def test_a_single_tilt_twin_still_acquires() -> None:
    """The renderer dereferences beta unconditionally, so reporting it as None
    must not be done by putting None into the twin's own state.
    """
    mic = _twin(holder="single_tilt")
    try:
        from autoacem.instrument.types import ScanSettings

        frames = mic.acquire_stem_frames(
            ScanSettings(size_px=32, dwell_time_s=1e-6), detectors=["HAADF"]
        )
        assert frames[0].data.shape == (32, 32)
    finally:
        mic.close()


def test_a_double_tilt_holder_is_the_default() -> None:
    mic = _twin()
    try:
        assert mic.get_stage().beta is not None
        assert "double-tilt" in _read(mic).get("holder").value
    finally:
        mic.close()


# -- the detector roster -----------------------------------------------------


def test_a_roster_read_in_tem_says_it_is_not_the_stem_roster() -> None:
    """The list is mode-gated, and re-reading it in STEM means writing the
    optical mode. The board says so and does nothing about it.
    """
    mic = _twin()
    try:
        mic.set_optical_mode(OpticalMode.TEM)
        entry = _read(mic).get("detectors")
        assert entry.state == "ok"
        assert "mode-gated" in entry.detail
    finally:
        mic.close()


# -- rendering ---------------------------------------------------------------


def test_the_text_report_survives_a_cp1252_console() -> None:
    """A Windows PC's console can be cp1252, where one unencodable character
    loses the whole report. Anything bound for a
    terminal has to encode there.
    """
    mic = _twin(holder="single_tilt", vacuum_state="Pumping")
    try:
        mic.blank_beam()
        mic.move_stage(StagePosition(x=1.5e-3))
        status = _read(mic, identity="Titan (autoscript)")
        # Every amber branch is taken, which is where the detail strings — the
        # ones most likely to carry a stray typographic dash — come from.
        assert {status.get(k).state for k in ("vacuum", "beam", "stage")} == {
            "attention"
        }
        for text in (format_table(status), format_markdown(status)):
            text.encode("cp1252")  # raises if a stray symbol comes back
        assert "Not readable yet" in format_table(status)
    finally:
        mic.close()


def test_the_markdown_export_is_a_table_to_paste() -> None:
    """The loop is read -> paste -> commit; a fact left in a terminal
    scrollback is a fact the next person does not have.
    """
    mic = _twin()
    try:
        md = format_markdown(_read(mic))
        assert md.startswith("### Column readback (twin) [MEASURED ")
        assert "| Indicator | Source | Value | State |" in md
        assert "`vacuum.state`" in md
        for missing in NOT_YET_READABLE:
            assert missing in md
    finally:
        mic.close()


def test_the_export_carries_the_note_that_justifies_a_state() -> None:
    """What gets pasted into a record must not be an unqualified claim: the
    holder row is an inference, and an unfamiliar vacuum word is something the
    reader is being asked to record.
    """
    mic = _twin(vacuum_state="Pumping")
    try:
        md = format_markdown(_read(mic))
        assert "| Indicator | Source | Value | State | Note |" in md
        assert "record it in your site notes" in md
        assert "inferred from the stage readback" in md
    finally:
        mic.close()


def test_worst_summarises_the_whole_reading() -> None:
    mic = _twin()
    try:
        status = read_column_status(mic, backend="autoscript")
        assert status.worst == "ok"
        blanked = _twin()
        blanked.blank_beam()
        assert read_column_status(blanked, backend="autoscript").worst == "attention"
        blanked.close()
    finally:
        mic.close()


@pytest.mark.parametrize("as_markdown", [False, True])
def test_rendering_a_fully_failed_read_still_produces_a_report(as_markdown) -> None:
    mic = _twin()
    mic.close()
    status = _read(mic)
    render = format_markdown if as_markdown else format_table
    assert render(status)
