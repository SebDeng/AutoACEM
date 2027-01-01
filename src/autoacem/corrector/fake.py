"""A stand-in CEOS gateway: a corrector state, a semantics and a little noise (DESIGN §3.31).

For the tests and for rehearsing ``autoacem corrector`` on the twin, never for
physics. It answers the four methods in the shapes ``corrector.client`` reads
(asyncroscopy's ``result.aberrations``); a given gateway's reply may differ.
``semantics`` picks what ``correctAberration(v)`` does, because which one the
real kernel does is what the sign test measures; ``compensate`` is the default.
``load`` puts a whole state back, as an alignment reload does. ``asymmetry``
makes a change along -x act ``1 - asymmetry`` as strongly as one along +x, a
stand-in for hysteresis, under which an inverse step is not an exact undo.
``coupling`` adds a fixed share of one coefficient's change to another,
``(source, target) -> factor``, the way a real corrector's elements are
coupled. It ships empty: the factors belong to one corrector and have to be
measured on it.

With ``path`` the state persists as JSON, so one CLI call sees what the last
one wrote.

With ``twin`` the state is the twin's own corrector, which is part of its probe
(DESIGN §3.35): a reading reads it, a correction goes through the twin's
``correct_aberration`` (so the first write after a reload lands with its kick),
and the frames that follow show the result. ``semantics`` is then the twin's,
which compensates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

#: Metres, (x, y); C1 and C3 carry y = 0. Plausible starting values for a simulation.
DEFAULT_STATE: dict[str, tuple[float, float]] = {
    "C1": (0.8e-9, 0.0),
    "A1": (16.3e-9, -5.0e-9),
    "B2": (0.0, -36.1e-9),
    "A2": (-52.9e-9, -100.2e-9),
    "C3": (-1.0e-6, 0.0),
    "A3": (0.3e-6, 0.1e-6),
    "S3": (0.1e-6, -0.1e-6),
    "D4": (1.0e-6, 0.5e-6),
    "B4": (2.0e-6, -1.0e-6),
    "A4": (3.0e-6, 1.0e-6),
    "WD": (1.5e-3, 0.5e-3),  # radians: the beam's tilt off the axis
}
_C1A1 = ("C1", "A1", "WD")  # a real measureC1A1 may return WD too


class FakeGateway:
    """``(method, params, timeout_s) -> result``, like ``ceos_rpc.call`` bound to a host."""

    def __init__(
        self,
        *,
        semantics: Literal["offset", "compensate"] = "compensate",
        noise_m: float = 0.0,
        coupling: dict[tuple[str, str], float] | None = None,
        asymmetry: float = 0.0,
        mode: str = "STEM",
        seed: int = 0,
        path: Path | None = None,
        twin: Any = None,
    ) -> None:
        if twin is not None and twin.corrector_state() is None:
            raise ValueError("this twin has no corrector (backend.corrector is unset)")
        self.twin = twin
        self.semantics = semantics
        self.noise_m = float(noise_m)
        self.coupling = dict(coupling or {})
        self.asymmetry = float(asymmetry)
        self.mode = mode
        self.path = None if path is None else Path(path)
        self._rng = np.random.default_rng(seed)
        self.state: dict[str, tuple[float, float]] = dict(DEFAULT_STATE)
        if self.path is not None and self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.state = {k: (float(v[0]), float(v[1])) for k, v in saved.items()}

    def load(self, state: dict[str, tuple[float, float]]) -> None:
        """Replace every coefficient, as a reload of the corrector's alignment does."""
        self.state = dict(state)
        if self.twin is not None:
            self.twin.set_corrector_state(self.state)
        self._save()

    def _save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.state, indent=1), encoding="utf-8")

    def _read(self, names: tuple[str, ...] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, (x, y) in self.state.items():
            if names is not None and name not in names:
                continue
            dx, dy = self._rng.normal(0.0, self.noise_m, 2) if self.noise_m else (0.0, 0.0)
            out[name] = x + dx if name in ("C1", "C3") else [x + dx, y + dy]
        return {"aberrations": out}

    def _apply(self, name: str, change: tuple[float, float]) -> None:
        if change[0] < 0.0:
            change = (change[0] * (1.0 - self.asymmetry), change[1])
        x, y = self.state.get(name, (0.0, 0.0))
        self.state[name] = (x + change[0], y + change[1])
        for (source, target), factor in self.coupling.items():
            if source == name:
                tx, ty = self.state.get(target, (0.0, 0.0))
                self.state[target] = (tx + factor * change[0], ty + factor * change[1])

    def __call__(self, method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if self.twin is not None:
            # A gateway that is not running refuses every call, a reading as much as a write
            # (the twin's gateway door, DESIGN §3.37).
            refuse = getattr(self.twin, "_refuse_if_gateway_down", None)
            if refuse is not None:
                refuse()
            self.state = dict(self.twin.corrector_state())
        if method == "getInfo":
            return {
                "host": "fake",
                "mode": self.mode,
                "version": "fake",
                "correctorType": "FAKE",
                "kernelVersion": "0",
                "currentSetting": "fake",
                "currentLabel": "",
                "measurementRange": {"C1": 5e-6, "A1": 5e-6},
            }
        if method == "measureC1A1":
            return self._read(_C1A1)
        if method == "acquireTableau":
            return self._read()
        if method == "correctAberration":
            p = params or {}
            value = [float(v) for v in p["value"]]
            vx, vy = value[0], value[1] if len(value) > 1 else 0.0
            if self.twin is not None:
                self.twin.correct_aberration(str(p["name"]), vx, vy)
                return {"applied": p["name"]}
            sign = 1.0 if self.semantics == "offset" else -1.0
            self._apply(str(p["name"]), (sign * vx, sign * vy))
            self._save()
            return {"applied": p["name"]}
        from ..adapters.ceos_rpc import METHOD_NOT_FOUND, CeosRpcError

        raise CeosRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")


__all__ = ["DEFAULT_STATE", "FakeGateway"]
