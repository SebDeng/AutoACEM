"""Measure, nudge and undo the corrector over the CEOS gateway, with a ledger (DESIGN §3.31).

``adapters.ceos_rpc`` deliberately wraps only ``getInfo``. The other three
methods live here, behind a ladder of permissions (``corrector.policy``):

* ``measureC1A1`` and ``acquireTableau`` measure. They write nothing to the
  corrector, but they drive the column, so ``policy.measure`` gates them.
* ``correctAberration`` writes, gated by ``policy.writes``. ``sign_test``
  allows ``C1`` alone, and ``on`` allows the low orders once the sign test has
  said what a value does (``policy.semantics``). Every value is bounded per
  call and against the ledger's outstanding sum.
* ``undo`` sends the inverse value, which changes only the term the write
  changed. It is exact only for a linear corrector without hysteresis, and the
  measurement after it shows the residue. Every write goes into the ledger
  before it is sent.

Before every call the corrector asks ``before_call`` (the operator's E-stop
door), and before every measurement or write it reads ``getInfo`` and refuses
outside STEM. Replies are kept whole, because their shape may differ between
installations. The one read here is asyncroscopy's: ``result.aberrations``, keyed
by CEOS names, in metres (``WD`` in radians), with ``C1`` and ``C3`` scalar.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..adapters.ceos_rpc import CeosInfo
from ..errors import SafetyError

if TYPE_CHECKING:
    from ..config import CorrectorPolicyConfig

#: The low orders: what a measurement's summary shows.
LOW_ORDER: tuple[str, ...] = ("C1", "A1", "B2", "A2")
#: What automation may write: the low orders, ``WD`` and the high orders up to fourth. A name is
#: written only with both caps in ``corrector.policy``, and only C1 until the sign test has set
#: ``semantics``. ``WD`` is an angle: radians where the others are metres.
WRITABLE: tuple[str, ...] = (*LOW_ORDER, "WD", "C3", "A3", "S3", "A4", "D4", "B4")
#: The rotationally symmetric terms: one value, the second component zero.
SCALAR: tuple[str, ...] = ("C1", "C3")


def _size_text(name: str, size: float) -> str:
    return f"{size * 1e3:.3f} mrad" if name == "WD" else f"{size * 1e9:.2f} nm"


#: ``(method, params, timeout_s) -> result``: ``ceos_rpc.call`` bound to a host, or a fake.
Transport = Callable[[str, "dict[str, Any] | None", float], Any]


class CorrectorRefused(SafetyError):
    """A corrector call refused before it was sent: nothing reached the corrector."""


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
    """Every CEOS-named coefficient a measurement's reply carries, metres (``WD`` radians).

    Reads ``result["aberrations"]`` when there is one, else ``result`` itself, and
    takes each entry that is a number, a list of numbers or an ``{x, y}`` object.
    Anything else is left to the raw reply, which the caller keeps.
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
        return ", ".join(parts) or "no low-order coefficient read from the reply (see raw)"


class Ledger:
    """Every value sent to ``correctAberration``, one JSON object per line.

    An entry is ``{seq, t, name, value_m, change_m, undo_of, result}``. ``value_m``
    is what went on the wire, as ``(x, y)`` metres. ``change_m`` is the change in
    the aberration it implies, ``None`` while the semantics are unknown.
    ``undo_of`` points at the write an undo took back. ``value_m`` of an undo is
    the inverse, so the outstanding sum stays true. An entry is written before
    its call goes out, with ``result`` ``"pending"``, and ``settle`` fills in the
    reply after. A process the E-stop kills mid-call leaves the write booked as
    sent, the worse case. Entries are never removed. The ledger is not scoped to a
    day: an undo tomorrow still sees what was sent today.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def live(self) -> list[dict[str, Any]]:
        """The entries since the last rebase: what the corrector still carries.

        A rebase marks that the corrector was put back to a saved state by other means (an
        alignment reloaded from the TEM UI): the writes before it are gone, so
        they neither count against ``max_total_m`` nor can be undone.
        """
        entries = self.entries()
        last = max((i for i, e in enumerate(entries) if e.get("rebase")), default=-1)
        return entries[last + 1 :]

    def outstanding(self) -> dict[str, tuple[float, float]]:
        """The sum of every value sent since the last rebase, per name: what an undo of
        everything sends back."""
        out: dict[str, tuple[float, float]] = {}
        for entry in self.live():
            x, y = out.get(entry["name"], (0.0, 0.0))
            out[entry["name"]] = (x + entry["value_m"][0], y + entry["value_m"][1])
        # a tolerance: undoing by the inverse leaves floating-point dust (1e-19 m) that is not a write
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
        tmp.replace(self.path)
        return settled


class Corrector:
    """The corrector behind the gateway, as ``corrector.policy`` allows it to be used."""

    def __init__(
        self,
        policy: CorrectorPolicyConfig,
        transport: Transport,
        ledger: Ledger,
        *,
        timeout_s: float = 5.0,
        before_call: Callable[[], None] | None = None,
    ) -> None:
        self.policy = policy
        self.ledger = ledger
        self._transport = transport
        self._timeout_s = timeout_s
        self._before_call = before_call or (lambda: None)
        #: Every call this object sent, in order: the step log's ``steps``.
        self.calls: list[dict[str, Any]] = []

    # -- the wire ---------------------------------------------------------------------

    def _call(self, method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        self._before_call()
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

    def info(self) -> CeosInfo:
        return CeosInfo.from_reply(self._call("getInfo", None, self._timeout_s))

    def _require_stem(self, what: str) -> None:
        mode = self.info().mode
        if "stem" not in mode.casefold():
            raise CorrectorRefused(
                f"{what}: the corrector reports mode {mode!r}; it is measured and written "
                "in STEM only (getInfo)"
            )

    # -- measuring ----------------------------------------------------------------------

    def _measure(self, method: str, params: dict[str, Any] | None) -> Measurement:
        if self.policy.measure != "on":
            raise CorrectorRefused(
                f"{method} drives the column and corrector.policy.measure is off; turn "
                "it on in the site config once the corrector may be measured"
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
        """A Zemlin tableau and the full measurement (``acquireTableau``)."""
        if tab_type not in ("Fast", "Standard", "Enhanced") or not (
            math.isfinite(angle) and 0.0 < angle <= 40.0
        ):
            raise CorrectorRefused(
                f"a tableau is Fast, Standard or Enhanced at 0-40 mrad, not {tab_type!r} at "
                f"{angle!r}"
            )
        return self._measure("acquireTableau", {"tabType": tab_type, "angle": angle})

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
            raise CorrectorRefused(
                "corrector.policy.writes is off: nothing is sent to correctAberration until the "
                "site config sets sign_test, then on"
            )
        if name not in WRITABLE:
            raise CorrectorRefused(
                f"{name}: automation writes only {', '.join(WRITABLE)}"
            )
        if policy.writes == "sign_test" and name != "C1":
            raise CorrectorRefused(
                f"{name}: writes are at sign_test, which allows C1 alone, the one write that "
                "tells compensation from offset"
            )
        if policy.writes == "on" and policy.semantics == "unknown":
            raise CorrectorRefused(
                "writes are on but corrector.policy.semantics is unknown: record what the sign "
                "test showed (offset or compensate) before any other write"
            )
        if not gui_idle:
            raise CorrectorRefused(
                "a write needs the operator's word that neither the S-CORR GUI nor Sherpa is "
                "driving the corrector (--gui-idle): no write while a GUI session drives it"
            )
        if not all(math.isfinite(v) for v in value_m):
            raise CorrectorRefused(f"{name}: {value_m!r} is not a finite value")
        if name in SCALAR and value_m[1] != 0.0:
            raise CorrectorRefused(f"{name} is a scalar: give one value")
        step_cap = policy.max_step_m.get(name)  # type: ignore[call-overload]
        total_cap = policy.max_total_m.get(name)  # type: ignore[call-overload]
        if step_cap is None or total_cap is None:
            raise CorrectorRefused(
                f"{name} has no bound in corrector.policy.max_step_m and max_total_m: a name "
                "without both is not written"
            )
        size = math.hypot(*value_m)
        if size > step_cap:
            raise CorrectorRefused(
                f"{name} {_size_text(name, size)} exceeds the {_size_text(name, step_cap)} per-call "
                "cap (corrector.policy.max_step_m)"
            )
        x, y = self.ledger.outstanding().get(name, (0.0, 0.0))
        after = math.hypot(x + value_m[0], y + value_m[1])
        if after > total_cap:
            raise CorrectorRefused(
                f"{name}: the ledger would stand at {_size_text(name, after)}, past the "
                f"{_size_text(name, total_cap)} cap (corrector.policy.max_total_m); undo first"
            )

    def _wire(self, name: str, value_m: tuple[float, float]) -> list[float]:
        if name == "C1" and self.policy.c1_value == "single":
            return [value_m[0]]
        return [value_m[0], value_m[1]]

    def _booked(
        self, seq: int, method: str, params: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        """Send the call a pending ledger entry stands for, then settle the entry."""
        try:
            result = self._call(method, params, timeout_s)
        except Exception as exc:
            # It may or may not have been applied: measure before trusting either.
            self.ledger.settle(seq, {"error": f"{type(exc).__name__}: {exc}"})
            raise
        return self.ledger.settle(seq, result)

    def _send(self, name: str, value_m: tuple[float, float], undo_of: int | None) -> dict[str, Any]:
        self._require_stem("correctAberration")
        params = {"name": name, "value": self._wire(name, value_m)}
        self._before_call()  # the door, before anything is booked
        # Booked before it goes out: whatever happens to this process from here, the
        # ledger says it was sent, the worse case for the caps, and an undo takes it back.
        seq = self.ledger.append(name, value_m, self.change_of(value_m), undo_of, "pending")["seq"]
        return self._booked(seq, "correctAberration", params, self._timeout_s)

    def nudge(self, name: str, value_m: tuple[float, float], *, gui_idle: bool) -> dict[str, Any]:
        """Send one bounded value to ``correctAberration``; return its ledger entry."""
        value_m = (float(value_m[0]), float(value_m[1]))
        self._refuse_write(name, value_m, gui_idle)
        return self._send(name, value_m, None)

    def undo(self, *, gui_idle: bool) -> dict[str, Any] | None:
        """Send the inverse of the newest open write; ``None`` when nothing is open."""
        entry = self.ledger.last_open()
        if entry is None:
            return None
        name, seq = entry["name"], int(entry["seq"])
        value_m = (-float(entry["value_m"][0]), -float(entry["value_m"][1]))
        self._refuse_write(name, value_m, gui_idle)
        return self._send(name, value_m, seq)


__all__ = [
    "LOW_ORDER",
    "SCALAR",
    "WRITABLE",
    "Corrector",
    "CorrectorRefused",
    "Ledger",
    "Measurement",
    "Transport",
    "parse_coefficients",
]
