"""Measure, write and undo the corrector over the CEOS gateway, under a policy and a ledger.

``measureC1A1`` and ``acquireTableau`` measure: they write nothing to the corrector but drive the
column, so ``policy.measure`` gates them. ``correctAberration`` writes, gated by ``policy.writes``:
``sign_test`` allows ``C1`` alone, and ``on`` allows the rest once the sign test has said what a
value does (``policy.semantics``). Every value is bounded per call and against the ledger's
outstanding sum. A term with no cap is not written.

``undo`` sends the inverse value, which changes only the term the write changed.

``policy.tableau_params`` adds a site's own parameters to a tableau's request, beside its type and angle.

Before every call the corrector asks ``before_call``, a site's door. Before every measurement or
write it reads ``getInfo`` and refuses outside STEM. Every write goes into the ledger before it is
sent, so a process killed mid-call leaves it booked as sent, the worse case for the caps.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import Refused
from ..files import read_text, replace_file
from ..profile import TABLEAU_TYPES, Policy
from ..terms import SCALAR, WRITABLE

#: What a measurement's one-line summary shows.
LOW_ORDER: tuple[str, ...] = ("C1", "A1", "B2", "A2")

#: ``(method, params, timeout_s) -> result``: ``ceos_rpc.call`` bound to a host, or a simulator.
Transport = Callable[[str, "dict[str, Any] | None", float], Any]


def _size_text(name: str, size: float) -> str:
    return f"{size * 1e3:.3f} mrad" if name == "WD" else f"{size * 1e9:.2f} nm"


def _numbers(value: Any) -> tuple[float, ...] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, (list, tuple)) and value:
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return tuple(float(v) for v in value)
        return None
    if isinstance(value, dict) and "x" in value:
        return _numbers([value.get("x"), value.get("y", 0.0)])
    return None


def parse_coefficients(result: Any) -> dict[str, tuple[float, ...]]:
    """Every coefficient a reply carries, metres (``WD`` radians).

    Reads ``result["aberrations"]`` when there is one, else ``result`` itself, and takes each entry
    that is a number, a list of numbers or an ``{x, y}`` object.
    """
    table = result.get("aberrations", result) if isinstance(result, dict) else None
    if not isinstance(table, dict):
        return {}
    out: dict[str, tuple[float, ...]] = {}
    for name, value in table.items():
        numbers = _numbers(value)
        if numbers is not None:
            out[str(name)] = numbers
    return out


@dataclass(frozen=True)
class Info:
    """What ``getInfo`` says about the corrector behind the gateway."""

    mode: str
    version: str
    corrector_type: str
    kernel_version: str
    current_setting: str
    raw: dict[str, Any]

    @classmethod
    def from_reply(cls, result: Any) -> Info:
        reply = result if isinstance(result, dict) else {}
        return cls(
            mode=str(reply.get("mode", "")),
            version=str(reply.get("version", "")),
            corrector_type=str(reply.get("correctorType", "")),
            kernel_version=str(reply.get("kernelVersion", "")),
            current_setting=str(reply.get("currentSetting", "")),
            raw=dict(reply),
        )

    def summary(self) -> str:
        return (
            f"{self.corrector_type or 'corrector'} kernel {self.kernel_version or '?'}, "
            f"mode {self.mode or '?'}, setting {self.current_setting or '?'}"
        )


@dataclass(frozen=True)
class Measurement:
    """One measurement: what was asked, what came back, and the coefficients read from it."""

    method: str
    params: dict[str, Any]
    coefficients: dict[str, tuple[float, ...]]
    raw: Any
    elapsed_s: float

    def summary(self, names: tuple[str, ...] = LOW_ORDER) -> str:
        """``C1 +1.2 nm, A1 |3.4| nm (+3.0, -1.6), ...``; the names this reply lacks are skipped."""
        parts = []
        for name in names:
            value = self.coefficients.get(name)
            if value is None:
                continue
            if len(value) == 1 or name == "C1":
                parts.append(f"{name} {value[0] * 1e9:+.2f} nm")
            else:
                x, y = value[0], value[1]
                size = math.hypot(x, y) * 1e9
                parts.append(f"{name} |{size:.2f}| nm ({x * 1e9:+.2f}, {y * 1e9:+.2f})")
        return ", ".join(parts) or "no low-order coefficient in the reply (see raw)"


class Ledger:
    """Every value sent to ``correctAberration``, one JSON object per line.

    An entry is ``{seq, t, name, value_m, change_m, undo_of, result}``, plus whatever the caller
    adds (why, which run). ``value_m`` is what went on the wire, ``change_m`` the change it implies,
    ``None`` while the semantics are unknown. An entry is written before its call goes out, with
    ``result`` ``"pending"``, and ``settle`` fills in the reply after. Entries are never removed,
    and the ledger is not scoped to a day: an undo tomorrow still sees what was sent tonight.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in read_text(self.path).splitlines()
            if line.strip()
        ]

    def live(self) -> list[dict[str, Any]]:
        """The entries since the last rebase: what the corrector still carries.

        A rebase marks that the corrector was put back to a saved state by other means (a reload
        from the microscope's own interface): the writes before it are gone, so they neither count
        against ``max_total_m`` nor can be undone.
        """
        entries = self.entries()
        last = max((i for i, e in enumerate(entries) if e.get("rebase")), default=-1)
        return entries[last + 1 :]

    def outstanding(self) -> dict[str, tuple[float, float]]:
        """The sum of every value sent since the last rebase, per name."""
        out: dict[str, tuple[float, float]] = {}
        for entry in self.live():
            x, y = out.get(entry["name"], (0.0, 0.0))
            out[entry["name"]] = (x + entry["value_m"][0], y + entry["value_m"][1])
        # Undoing by the inverse leaves floating-point dust (1e-19 m) that is not a write.
        return {k: v for k, v in out.items() if math.hypot(*v) > 1e-15}

    def last_open(self) -> dict[str, Any] | None:
        """The most recent write since the last rebase that is not an undo and is not undone."""
        entries = self.live()
        undone = {e["undo_of"] for e in entries if e.get("undo_of") is not None}
        for entry in reversed(entries):
            if entry.get("undo_of") is None and entry["seq"] not in undone:
                return entry
        return None

    def append(
        self,
        name: str,
        value_m: tuple[float, float],
        change_m: tuple[float, float] | None,
        undo_of: int | None,
        result: Any,
        **extra: Any,
    ) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "seq": len(self.entries()) + 1,
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": name,
            "value_m": [float(value_m[0]), float(value_m[1])],
            "change_m": None if change_m is None else [float(change_m[0]), float(change_m[1])],
            "undo_of": undo_of,
            "result": result,
            **extra,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def rebase(self, reason: str) -> dict[str, Any]:
        """Mark the corrector as reloaded: nothing sent before this entry is outstanding."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        dropped = {k: [float(v[0]), float(v[1])] for k, v in self.outstanding().items()}
        entry = {
            "seq": len(self.entries()) + 1,
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rebase": True,
            "reason": reason,
            "dropped": dropped,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def settle(self, seq: int, result: Any) -> dict[str, Any]:
        """Fill in entry ``seq``'s reply, rewriting the file whole and atomically."""
        entries = self.entries()
        for entry in entries:
            if entry["seq"] == seq:
                entry["result"] = result
                settled = entry
                break
        else:
            raise KeyError(f"no ledger entry {seq}")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(e, default=str) + "\n" for e in entries), encoding="utf-8"
        )
        replace_file(tmp, self.path)
        return settled


class CeosCorrector:
    """The corrector behind the gateway, as the policy allows it to be used."""

    def __init__(
        self,
        policy: Policy,
        transport: Transport,
        ledger: Ledger,
        *,
        before_call: Callable[[], None] | None = None,
    ) -> None:
        self.policy = policy
        self.ledger = ledger
        self._transport = transport
        self._doors: list[Callable[[], None]] = [before_call] if before_call else []
        #: Every call this object sent, in order.
        self.calls: list[dict[str, Any]] = []

    # -- the doors --------------------------------------------------------------------

    def add_door(self, door: Callable[[], None]) -> None:
        """Something to ask before every call; it refuses by raising."""
        self._doors.append(door)

    def remove_door(self, door: Callable[[], None]) -> None:
        self._doors.remove(door)

    def _check_doors(self) -> None:
        for door in list(self._doors):
            door()

    # -- the wire ---------------------------------------------------------------------

    def _call(
        self, method: str, params: dict[str, Any] | None, timeout_s: float, *, door: bool = True
    ) -> Any:
        if door:
            self._check_doors()
        record: dict[str, Any] = {"kind": "rpc", "method": method, "params": params}
        self.calls.append(record)
        started = time.monotonic()
        try:
            result = self._transport(method, params, timeout_s)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["elapsed_s"] = round(time.monotonic() - started, 3)
        return result

    def info(self) -> Info:
        return Info.from_reply(self._call("getInfo", None, self.policy.call_timeout_s))

    def _require_stem(self, what: str) -> None:
        mode = self.info().mode
        if "stem" not in mode.casefold():
            raise Refused(
                f"{what}: the corrector reports mode {mode!r}; it is measured and written in "
                "STEM only"
            )

    # -- measuring ----------------------------------------------------------------------

    def _measure(self, method: str, params: dict[str, Any] | None) -> Measurement:
        if self.policy.measure != "on":
            raise Refused(
                f"{method} drives the column and policy.measure is off; a site turns it on in "
                "its local policy file"
            )
        self._require_stem(method)
        started = time.monotonic()
        result = self._call(method, params, self.policy.measure_timeout_s)
        return Measurement(
            method=method,
            params=dict(params or {}),
            coefficients=parse_coefficients(result),
            raw=result,
            elapsed_s=round(time.monotonic() - started, 3),
        )

    def measure_c1a1(self) -> Measurement:
        """CEOS's quick C1/A1 measurement (``measureC1A1``)."""
        return self._measure("measureC1A1", None)

    def tableau(self, tab_type: str, angle: float) -> Measurement:
        """A Zemlin tableau and the full measurement (``acquireTableau``).

        How far it fits is the gateway's own default, unless ``policy.tableau_params`` says more.
        """
        if tab_type not in TABLEAU_TYPES or not (
            math.isfinite(angle) and 0.0 < angle <= 40.0
        ):
            raise Refused(
                f"a tableau is Fast, Standard or Enhanced at 0-40 mrad, not {tab_type!r} at "
                f"{angle!r}"
            )
        extra = self.policy.tableau_params.get(tab_type, {})
        return self._measure("acquireTableau", {**extra, "tabType": tab_type, "angle": angle})

    # -- writing ------------------------------------------------------------------------

    def change_of(self, value_m: tuple[float, float]) -> tuple[float, float] | None:
        """The change in the aberration a value implies, by the measured semantics."""
        if self.policy.semantics == "offset":
            return value_m
        if self.policy.semantics == "compensate":
            return (-value_m[0], -value_m[1])
        return None

    def _refuse_write(self, name: str, value_m: tuple[float, float], gui_idle: bool) -> None:
        policy = self.policy
        if policy.writes == "off":
            raise Refused(
                "policy.writes is off: nothing is sent to correctAberration until a site sets "
                "sign_test, then on, in its local policy file"
            )
        if name not in WRITABLE:
            raise Refused(f"{name}: automation writes only {', '.join(WRITABLE)}")
        if policy.writes == "sign_test" and name != "C1":
            raise Refused(
                f"{name}: writes are at sign_test, which allows C1 alone, the one write that "
                "tells compensation from offset"
            )
        if policy.writes == "on" and policy.semantics == "unknown":
            raise Refused(
                "writes are on but policy.semantics is unknown: record what the sign test showed "
                "(offset or compensate) before any other write"
            )
        if not gui_idle:
            raise Refused(
                "a write needs the operator's word that neither the S-CORR GUI nor Sherpa is "
                "driving the corrector (--gui-idle, or the window's check box)"
            )
        if not all(math.isfinite(v) for v in value_m):
            raise Refused(f"{name}: {value_m!r} is not a finite value")
        if name in SCALAR and value_m[1] != 0.0:
            raise Refused(f"{name} is a scalar: give one value")
        step_cap = policy.max_step_m.get(name)
        total_cap = policy.max_total_m.get(name)
        if step_cap is None or total_cap is None:
            raise Refused(
                f"{name} has no cap in policy.max_step_m and max_total_m: a name without both "
                "is not written"
            )
        size = math.hypot(*value_m)
        if size > step_cap:
            raise Refused(
                f"{name} {_size_text(name, size)} exceeds the {_size_text(name, step_cap)} "
                "per-call cap (policy.max_step_m)"
            )
        x, y = self.ledger.outstanding().get(name, (0.0, 0.0))
        after = math.hypot(x + value_m[0], y + value_m[1])
        if after > total_cap:
            raise Refused(
                f"{name}: the ledger would stand at {_size_text(name, after)}, past the "
                f"{_size_text(name, total_cap)} cap (policy.max_total_m); undo or rebase first"
            )

    def _wire(self, name: str, value_m: tuple[float, float]) -> list[float]:
        if name == "C1" and self.policy.c1_value == "single":
            return [value_m[0]]
        return [value_m[0], value_m[1]]

    def _send(
        self, name: str, value_m: tuple[float, float], undo_of: int | None, **extra: Any
    ) -> dict[str, Any]:
        self._require_stem("correctAberration")
        params = {"name": name, "value": self._wire(name, value_m)}
        # Asked before the write is booked, and not again: a door that refused after would leave a
        # write booked as sent that never was, and an undo would then send its inverse.
        self._check_doors()
        seq = self.ledger.append(
            name, value_m, self.change_of(value_m), undo_of, "pending", **extra
        )["seq"]
        try:
            result = self._call(
                "correctAberration", params, self.policy.call_timeout_s, door=False
            )
        except Exception as exc:
            # It may or may not have been applied: measure before trusting either.
            self.ledger.settle(seq, {"error": f"{type(exc).__name__}: {exc}"})
            raise
        return self.ledger.settle(seq, result)

    def nudge(
        self, name: str, value_m: tuple[float, float], *, gui_idle: bool, **extra: Any
    ) -> dict[str, Any]:
        """Send one bounded value to ``correctAberration``; return its ledger entry."""
        value_m = (float(value_m[0]), float(value_m[1]))
        self._refuse_write(name, value_m, gui_idle)
        return self._send(name, value_m, None, **extra)

    def undo(self, *, gui_idle: bool, **extra: Any) -> dict[str, Any] | None:
        """Send the inverse of the newest open write; ``None`` when nothing is open."""
        entry = self.ledger.last_open()
        if entry is None:
            return None
        name, seq = entry["name"], int(entry["seq"])
        value_m = (-float(entry["value_m"][0]), -float(entry["value_m"][1]))
        self._refuse_write(name, value_m, gui_idle)
        return self._send(name, value_m, seq, **extra)


__all__ = [
    "LOW_ORDER",
    "CeosCorrector",
    "Info",
    "Ledger",
    "Measurement",
    "Transport",
    "parse_coefficients",
]
