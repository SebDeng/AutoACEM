"""The CEOS backend: the policy's ladder, the ledger, the wire. Runs against a stand-in gateway."""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from probetune.backends.ceos import CeosCorrector, Ledger, parse_coefficients
from probetune.backends.ceos_rpc import (
    METHOD_NOT_FOUND,
    CeosRpcError,
    CeosRpcProtocolError,
    call,
    decode_netstring,
    encode_netstring,
)
from probetune.backends.column import AutoScriptColumn, ManualColumn
from probetune.errors import ProbetuneError, Refused
from probetune.profile import Policy, ProfileError

_START = {"C1": (0.8e-9, 0.0), "A1": (16.3e-9, -5.0e-9), "WD": (1.5e-3, 0.5e-3)}
_SIGN_TEST = Policy(
    measure="on", writes="sign_test", max_step_m={"C1": 50e-9}, max_total_m={"C1": 100e-9}
)
_ON = Policy(
    measure="on",
    writes="on",
    semantics="compensate",
    max_step_m={"C1": 50e-9, "A1": 30e-9},
    max_total_m={"C1": 100e-9, "A1": 30e-9},
)


class FakeGateway:
    """``semantics`` picks what a value does. ``asymmetry`` stands in for hysteresis."""

    def __init__(self, semantics: str = "compensate", asymmetry: float = 0.0, mode: str = "STEM"):
        self.semantics, self.asymmetry, self.mode = semantics, asymmetry, mode
        self.state = dict(_START)

    def __call__(self, method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "getInfo":
            return {"mode": self.mode, "correctorType": "FAKE", "kernelVersion": "0"}
        if method in ("measureC1A1", "acquireTableau"):
            return {"aberrations": {k: list(v) for k, v in self.state.items()}}
        if method == "correctAberration":
            p = params or {}
            value = [float(v) for v in p["value"]]
            vx, vy = value[0], value[1] if len(value) > 1 else 0.0
            sign = 1.0 if self.semantics == "offset" else -1.0
            dx, dy = sign * vx, sign * vy
            if dx < 0.0:
                dx *= 1.0 - self.asymmetry
            x, y = self.state.get(p["name"], (0.0, 0.0))
            self.state[p["name"]] = (x + dx, y + dy)
            return {"applied": p["name"]}
        raise CeosRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")


def _corrector(
    tmp_path: Path, policy: Policy = _SIGN_TEST, **fake: Any
) -> tuple[CeosCorrector, FakeGateway]:
    gateway = FakeGateway(**fake)
    return CeosCorrector(policy, gateway, Ledger(tmp_path / "ledger.jsonl")), gateway


# -- reading a reply ------------------------------------------------------------------


def test_coefficients_are_read_from_the_shapes_a_reply_may_take() -> None:
    nested = {"aberrations": {"C1": 1e-9, "A1": [2e-9, -3e-9], "note": "x", "B2": {"x": 4e-9}}}
    assert parse_coefficients(nested) == {"C1": (1e-9,), "A1": (2e-9, -3e-9), "B2": (4e-9, 0.0)}
    assert parse_coefficients({"C1": 5e-9}) == {"C1": (5e-9,)}
    assert parse_coefficients([1, 2]) == {} and parse_coefficients(None) == {}
    assert parse_coefficients({"aberrations": {"flag": True}}) == {}


# -- the ladder -----------------------------------------------------------------------


def test_everything_is_off_until_a_site_sets_it(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, Policy())
    assert "FAKE" in corrector.info().summary()  # getInfo reads, and is never gated
    with pytest.raises(Refused, match="policy.measure is off"):
        corrector.measure_c1a1()
    with pytest.raises(Refused, match="policy.writes is off"):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    assert gateway.state == _START
    assert [c["method"] for c in corrector.calls] == ["getInfo"]


def test_the_sign_test_writes_c1_alone_and_tells_the_semantics(tmp_path: Path) -> None:
    for semantics, direction in (("compensate", -1.0), ("offset", +1.0)):
        corrector, gateway = _corrector(tmp_path / semantics, semantics=semantics)
        before = corrector.measure_c1a1().coefficients["C1"][0]
        entry = corrector.nudge("C1", (20e-9, 0.0), gui_idle=True)
        after = corrector.measure_c1a1().coefficients["C1"][0]
        assert after - before == pytest.approx(direction * 20e-9)
        assert entry["change_m"] is None  # nobody knows the semantics yet
        with pytest.raises(Refused, match="allows C1 alone"):
            corrector.nudge("A1", (5e-9, 0.0), gui_idle=True)
        corrector.undo(gui_idle=True)
        assert gateway.state["C1"] == pytest.approx(_START["C1"])
        assert corrector.ledger.outstanding() == {}


@pytest.mark.parametrize(
    ("policy", "name", "value", "gui_idle", "match"),
    [
        (_SIGN_TEST, "C1", (10e-9, 0.0), False, "--gui-idle"),
        (_SIGN_TEST, "C1", (60e-9, 0.0), True, "per-call cap"),
        (_SIGN_TEST, "C1", (10e-9, 1e-9), True, "C1 is a scalar"),
        (_SIGN_TEST, "C1", (float("nan"), 0.0), True, "not a finite value"),
        (_SIGN_TEST, "C5", (1e-9, 0.0), True, "writes only"),
        (_SIGN_TEST, "WD", (1e-3, 0.0), True, "allows C1 alone"),
        (_ON, "C3", (1e-6, 0.0), True, "no cap"),
        (_ON, "B2", (10e-9, 0.0), True, "no cap"),
        (replace(_ON, semantics="unknown"), "A1", (1e-9, 0.0), True, "unknown"),
    ],
)
def test_a_write_outside_the_ladder_is_refused_before_it_is_sent(
    tmp_path: Path, policy: Policy, name: str, value: tuple[float, float], gui_idle: bool, match: str
) -> None:
    corrector, gateway = _corrector(tmp_path, policy)
    with pytest.raises(Refused, match=match):
        corrector.nudge(name, value, gui_idle=gui_idle)
    assert gateway.state == _START and corrector.ledger.entries() == []
    assert "correctAberration" not in [c["method"] for c in corrector.calls]


def test_the_ledger_caps_a_walk_of_small_steps(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path, _ON)
    corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    with pytest.raises(Refused, match="ledger would stand at 40.00 nm"):
        corrector.nudge("A1", (20e-9, 0.0), gui_idle=True)
    assert corrector.nudge("A1", (-10e-9, 0.0), gui_idle=True)["change_m"] == [10e-9, -0.0]


def test_undo_walks_the_ledger_back_newest_first(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, _ON)
    corrector.nudge("C1", (30e-9, 0.0), gui_idle=True)
    corrector.nudge("A1", (0.0, 15e-9), gui_idle=True)
    first = corrector.undo(gui_idle=True)
    assert first is not None and first["name"] == "A1" and first["undo_of"] == 2
    second = corrector.undo(gui_idle=True)
    assert second is not None and second["name"] == "C1" and second["undo_of"] == 1
    assert corrector.undo(gui_idle=True) is None
    assert gateway.state["A1"] == pytest.approx(_START["A1"])
    assert Ledger(tmp_path / "ledger.jsonl").outstanding() == {}  # a new process sees the same


def test_a_rebase_forgets_what_a_reload_took_back(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path, _ON)
    corrector.nudge("A1", (25e-9, 0.0), gui_idle=True)
    entry = corrector.ledger.rebase("reloaded the routine alignment")
    assert entry["dropped"]["A1"][0] == pytest.approx(25e-9)
    assert corrector.ledger.outstanding() == {} and corrector.undo(gui_idle=True) is None
    corrector.nudge("A1", (25e-9, 0.0), gui_idle=True)  # the cap starts again
    assert len(corrector.ledger.entries()) == 3  # and nothing is ever removed


def test_the_corrector_is_written_and_measured_in_stem_only(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, mode="TEM")
    with pytest.raises(Refused, match="STEM only"):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    with pytest.raises(Refused, match="STEM only"):
        corrector.measure_c1a1()
    assert gateway.state == _START


def test_a_sites_door_refuses_before_anything_is_sent_and_books_nothing(tmp_path: Path) -> None:
    gateway = FakeGateway()
    calls = {"n": 0}

    class Engaged(ProbetuneError):
        pass

    def door() -> None:
        calls["n"] += 1
        if calls["n"] > 1:  # getInfo passes, then the operator presses STOP
            raise Engaged("E-stop is engaged")

    corrector = CeosCorrector(_SIGN_TEST, gateway, Ledger(tmp_path / "l.jsonl"), before_call=door)
    with pytest.raises(Engaged):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    assert corrector.ledger.entries() == [] and gateway.state == _START


def test_a_write_that_fails_on_the_wire_is_booked_as_sent(tmp_path: Path) -> None:
    gateway = FakeGateway()

    def flaky(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "correctAberration":
            raise TimeoutError("no reply in 5 s")
        return gateway(method, params, timeout_s)

    corrector = CeosCorrector(_SIGN_TEST, flaky, Ledger(tmp_path / "l.jsonl"))
    with pytest.raises(TimeoutError):
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
    (entry,) = corrector.ledger.entries()
    assert entry["result"] == {"error": "TimeoutError: no reply in 5 s"}
    assert corrector.ledger.outstanding() == {"C1": (10e-9, 0.0)}  # the worse case, for the caps


def test_a_write_is_booked_before_it_goes_out(tmp_path: Path) -> None:
    """A process killed mid-call must leave the write already booked."""
    gateway = FakeGateway()
    ledger = Ledger(tmp_path / "l.jsonl")
    seen: list[Any] = []

    def watching(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "correctAberration":
            seen.append(ledger.entries()[-1]["result"])
        return gateway(method, params, timeout_s)

    corrector = CeosCorrector(_SIGN_TEST, watching, ledger)
    entry = corrector.nudge("C1", (10e-9, 0.0), gui_idle=True, why="the test", run="r1")
    assert seen == ["pending"] and entry["result"] == {"applied": "C1"}
    assert entry["why"] == "the test" and entry["run"] == "r1"


def test_c1_goes_on_the_wire_as_the_policy_says(tmp_path: Path) -> None:
    for form, wire in (("pair", [10e-9, 0.0]), ("single", [10e-9])):
        corrector, _ = _corrector(tmp_path / form, replace(_SIGN_TEST, c1_value=form))
        corrector.nudge("C1", (10e-9, 0.0), gui_idle=True)
        sent = [c for c in corrector.calls if c["method"] == "correctAberration"]
        assert sent[0]["params"] == {"name": "C1", "value": wire}


def test_an_undo_sends_the_inverse_and_hysteresis_stays(tmp_path: Path) -> None:
    corrector, gateway = _corrector(tmp_path, asymmetry=0.1)
    corrector.nudge("C1", (20e-9, 0.0), gui_idle=True)
    undo = corrector.undo(gui_idle=True)
    assert undo is not None and undo["value_m"] == [-20e-9, -0.0] and undo["undo_of"] == 1
    assert corrector.ledger.outstanding() == {}
    assert gateway.state["C1"][0] != pytest.approx(_START["C1"][0], abs=1e-12)


# -- a tableau's request --------------------------------------------------------------


def _requests(corrector: CeosCorrector) -> list[dict[str, Any]]:
    return [c["params"] for c in corrector.calls if c["method"] == "acquireTableau"]


def test_a_tableau_is_held_to_its_types_and_angles(tmp_path: Path) -> None:
    corrector, _ = _corrector(tmp_path)
    corrector.tableau("Standard", 18.0)
    assert _requests(corrector) == [{"tabType": "Standard", "angle": 18.0}]
    for bad in (("Quick", 9.0), ("Fast", 41.0)):
        with pytest.raises(Refused):
            corrector.tableau(*bad)


def test_a_sites_own_parameters_go_beside_the_type_and_the_angle(tmp_path: Path) -> None:
    policy = replace(_SIGN_TEST, tableau_params={"Standard": {"example": "value", "other": 3}})
    corrector, _ = _corrector(tmp_path, policy)
    corrector.tableau("Standard", 18.0)
    corrector.tableau("Fast", 9.0)
    assert _requests(corrector) == [
        {"example": "value", "other": 3, "tabType": "Standard", "angle": 18.0},
        {"tabType": "Fast", "angle": 9.0},
    ]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"Standard": {"angle": 20.0}}, "may not set angle"),
        ({"Standard": {"tabType": "Fast"}}, "may not set tabType"),
        ({"Fast": {"example": 1, "TabType": "Enhanced"}}, "may not set TabType"),
        ({"Quick": {"example": 1}}, "is by Fast, Standard, Enhanced"),
        ({"example": 1}, "is by Fast, Standard, Enhanced"),
        ({"Standard": "example"}, "is a table of parameters"),
        ({"Standard": {"example": float("nan")}}, "cannot be sent as JSON"),
        ({"Standard": {"example": date(2026, 1, 1)}}, "cannot be sent as JSON"),
    ],
)
def test_a_sites_own_parameters_are_checked(params: dict[str, Any], match: str) -> None:
    with pytest.raises(ProfileError, match=match):
        Policy(tableau_params=params)


def test_a_cap_is_a_positive_length_on_a_writable_name() -> None:
    with pytest.raises(ProfileError, match="positive"):
        Policy(max_step_m={"C1": -1e-9})
    with pytest.raises(ProfileError, match="not a writable term"):
        Policy(max_step_m={"C5": 1e-9})
    assert Policy(max_step_m={"WD": 3e-3, "D4": 4e-6}).max_step_m["WD"] == 3e-3


# -- the wire -------------------------------------------------------------------------


def test_a_netstring_round_trips_and_a_stranger_fails_by_name() -> None:
    assert encode_netstring(b"abc") == b"3:abc,"
    assert decode_netstring(b"3:abc,rest") == (b"abc", b"rest")
    assert decode_netstring(b"3:ab") is None
    assert decode_netstring(b"12") is None
    with pytest.raises(CeosRpcProtocolError):
        decode_netstring(b"HTTP/1.1 200 OK\r\n")
    with pytest.raises(CeosRpcProtocolError, match="trailing comma"):
        decode_netstring(b"3:abcX")


def _serve(reply: bytes) -> tuple[socket.socket, list[bytes]]:
    server = socket.create_server(("127.0.0.1", 0))
    got: list[bytes] = []

    def handle() -> None:
        conn, _ = server.accept()
        with conn:
            got.append(conn.recv(65536))
            conn.sendall(reply)

    threading.Thread(target=handle, daemon=True).start()
    return server, got


def _frame(body: dict) -> bytes:
    return encode_netstring(json.dumps(body).encode())


def test_a_call_goes_over_a_socket_and_returns_the_result() -> None:
    server, got = _serve(_frame({"jsonrpc": "2.0", "id": 1, "result": {"mode": "STEM"}}))
    with server:
        port = server.getsockname()[1]
        assert call("127.0.0.1", port, "getInfo", timeout_s=2.0) == {"mode": "STEM"}
    length, _, body = got[0].partition(b":")
    assert json.loads(body[: int(length)])["method"] == "getInfo"


def test_an_error_reply_is_named() -> None:
    reply = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "Method not found"}}
    server, _ = _serve(_frame(reply))
    with server, pytest.raises(CeosRpcError) as caught:
        call("127.0.0.1", server.getsockname()[1], "nothing", timeout_s=2.0)
    assert caught.value.code == METHOD_NOT_FOUND


def test_a_reply_that_is_not_ours_is_refused() -> None:
    server, _ = _serve(_frame({"jsonrpc": "2.0", "id": 99, "result": 1}))
    with server, pytest.raises(CeosRpcProtocolError, match="not ours"):
        call("127.0.0.1", server.getsockname()[1], "getInfo", timeout_s=2.0)


# -- the column -----------------------------------------------------------------------


def test_a_manual_column_says_it_cannot_say() -> None:
    column = ManualColumn()
    column.blank()
    column.unblank()
    assert column.is_blanked() is None and column.field_of_view_m() is None


class _FakeBlanker:
    is_beam_blanked = False

    def blank(self) -> None:
        self.is_beam_blanked = True

    def unblank(self) -> None:
        self.is_beam_blanked = False


class _FakeOptics:
    blanker = _FakeBlanker()
    scan_field_of_view = 2.47e-7


class _FakeClient:
    optics = _FakeOptics()


def test_autoscript_is_reached_by_the_names_the_vendor_uses() -> None:
    column = AutoScriptColumn("unused", client=_FakeClient())
    column.blank()
    assert column.is_blanked() is True
    column.unblank()
    assert column.is_blanked() is False
    assert column.field_of_view_m() == pytest.approx(2.47e-7)
