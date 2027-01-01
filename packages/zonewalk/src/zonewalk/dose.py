"""Dose, by plain arithmetic, and the ledger that refuses past a budget.

    electrons = current x seconds / e        dose = electrons / area

So 74 pA for 1 s is 4.6 x 10^8 electrons. Over (100 nm)^2, which is 10^6 A^2, that is about 460 e/A^2. (An
easy slip is a factor of 100 low: (100 nm)^2 is not 10^8 A^2.) Over the 2 nm a parked probe burns,
about 314 A^2, it is 1.5 x 10^6 e/A^2. A parked look spends its spot: the budget says whether it may.

The ledger holds where the dose went. A frame lands on the whole field; a parked look lands on one place. It
outlives a run, since a specimen does not forget: a look at a place that has had a look counts both.
Positions are frame offsets from the field's centre at the ledger's start, carried across stage moves by the
shift the frames measured.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ELEMENTARY_CHARGE = 1.602176634e-19


def electrons(current_pa: float, seconds: float) -> float:
    return current_pa * 1e-12 * seconds / ELEMENTARY_CHARGE


def over_field(current_pa: float, seconds: float, field_nm: float) -> float:
    """e/A^2 from a scan spread over a square field."""
    return electrons(current_pa, seconds) / (field_nm * 10.0) ** 2


def over_spot(current_pa: float, seconds: float, diameter_nm: float) -> float:
    """e/A^2 from a parked probe spread over a disc."""
    return electrons(current_pa, seconds) / (math.pi * (diameter_nm * 5.0) ** 2)


@dataclass(frozen=True)
class Spot:
    """A parked look's dose, at a place on the specimen."""

    x_nm: float
    y_nm: float
    dose: float


class DoseBook:
    """The dose so far: on the whole field, and at each place a look has landed."""

    def __init__(self, *, same_place_nm: float, path: Path | None = None) -> None:
        self.same_place_nm = same_place_nm
        self.path = None if path is None else Path(path)
        self.field = 0.0
        self.spots: list[Spot] = []
        self.shift_nm = np.zeros(2)
        self.place: dict[str, float] | None = None

    # -- reading ----------------------------------------------------------------------------

    def _on_specimen(self, offset_nm: Any) -> np.ndarray:
        return np.asarray(offset_nm, dtype=float) - self.shift_nm

    def at(self, offset_nm: Any) -> float:
        """The dose at this frame offset so far, e/A^2."""
        x, y = self._on_specimen(offset_nm)
        near = (s.dose for s in self.spots if math.hypot(s.x_nm - x, s.y_nm - y) <= self.same_place_nm)
        return self.field + sum(near)

    def peak(self) -> float:
        """The dose at the worst place so far, e/A^2."""
        worst = self.field
        for s in self.spots:
            worst = max(worst, self.at(np.array([s.x_nm, s.y_nm]) + self.shift_nm))
        return worst

    def nearest_look_nm(self, offset_nm: Any) -> float | None:
        """How far this frame offset is from the nearest parked look, or ``None`` if none yet."""
        if not self.spots:
            return None
        x, y = self._on_specimen(offset_nm)
        return min(math.hypot(s.x_nm - x, s.y_nm - y) for s in self.spots)

    # -- booking ----------------------------------------------------------------------------

    def _write(self, entry: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def _apply(self, entry: dict[str, Any]) -> None:
        kind = entry["kind"]
        if kind == "look":
            self.spots.append(Spot(entry["x_nm"], entry["y_nm"], entry["dose"]))
        elif kind == "frame":
            self.field += entry["dose"]
        elif kind == "moved":
            self.shift_nm = np.asarray(entry["shift_nm"], dtype=float)
        elif kind == "place":
            self.place = entry["place"]
        elif kind == "elsewhere":
            self.field, self.spots, self.shift_nm = 0.0, [], np.zeros(2)
            self.place = entry["place"]

    def _book(self, entry: dict[str, Any]) -> None:
        self._write(entry)
        self._apply(entry)

    def add_look(self, offset_nm: Any, dose: float, **about: Any) -> None:
        x, y = self._on_specimen(offset_nm)
        self._book({"kind": "look", "x_nm": float(x), "y_nm": float(y), "dose": dose, **about})

    def add_frame(self, dose: float, **about: Any) -> None:
        self._book({"kind": "frame", "dose": dose, **about})

    def moved(self, shift_nm: Any) -> None:
        """The specimen now sits this far from where it did at the ledger's start, in the frame."""
        self._book({"kind": "moved", "shift_nm": [float(v) for v in shift_nm]})

    def note_place(self, place: dict[str, float]) -> None:
        """Where the stage is: read when a run ends, and compared when the next one begins."""
        self._book({"kind": "place", "place": place})

    def check_place(
        self, place: dict[str, float], *, same_stage_um: float, same_tilt_deg: float
    ) -> str | None:
        """Start afresh if the stage has moved since. Says so, because the earlier dose then does not count."""
        if self.place is None:
            self.note_place(place)
            return None
        moved = max(abs(place[k] - self.place[k]) for k in ("x_um", "y_um", "z_um"))
        turned = max(abs(place[k] - self.place[k]) for k in ("alpha_deg", "beta_deg"))
        if moved <= same_stage_um and turned <= same_tilt_deg:
            return None
        self._book({"kind": "elsewhere", "place": place})
        return (
            f"the stage has moved {moved:.2f} um and {turned:.2f} deg since this ledger last saw it, "
            "so the dose it holds is taken to be elsewhere and does not count"
        )

    @classmethod
    def load(cls, path: Path, *, same_place_nm: float) -> DoseBook:
        book = cls(same_place_nm=same_place_nm, path=path)
        if Path(path).exists():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:  # a half-written last line, from a killed run
                    continue
                book._apply(entry)
        return book


__all__ = ["DoseBook", "Spot", "electrons", "over_field", "over_spot"]
