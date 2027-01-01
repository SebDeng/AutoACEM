"""Saved stage positions: the registry the column will not keep for us.

AutoScript exposes no way to register stage positions with the microscope,
so AutoACEM owns them. Each survey rung banks
its important points when it completes — the edge anchor, the measured
carrier line and tooth roots, every confirmed lamella — and the console can
later show a banked point and drive the stage back to it.

The store is a JSON file under the configured data root: positions are
session artefacts tied to the mounted grid, so they live with the data they
were measured from, never in code or site config.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .instrument.types import utc_now
from .recipes import FindCarrierEdge, FindCarrierTeeth, InspectFlanks
from .recipes.engine import RecipeResult

PositionKind = Literal["edge_anchor", "tooth_root", "lamella", "manual"]


def _new_position_id() -> str:
    return uuid.uuid4().hex


class SavedPosition(BaseModel):
    """One banked stage point, and where it came from."""

    model_config = ConfigDict(frozen=True)

    position_id: str = Field(default_factory=_new_position_id)
    label: str
    x_m: float
    y_m: float
    kind: PositionKind
    #: The recipe that measured this point; ``None`` for a manual bank.
    recipe: str | None
    #: The archived series the measurement's evidence lives in, if any.
    data_key: str | None
    saved_at: datetime


class PositionStore:
    """A JSON-file-backed list of saved positions with atomic writes."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._positions: list[SavedPosition] = []
        if self._path.exists():
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            self._positions = [SavedPosition.model_validate(item) for item in payload]

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def bank(label: str, kind: PositionKind, x_m: float, y_m: float) -> SavedPosition:
        """A manually banked point: no recipe, no evidence series."""
        return SavedPosition(
            label=label, x_m=x_m, y_m=y_m, kind=kind, recipe=None, data_key=None, saved_at=utc_now()
        )

    def list(self) -> tuple[SavedPosition, ...]:
        return tuple(self._positions)

    def add(self, position: SavedPosition) -> None:
        self.extend([position])

    def extend(self, positions: list[SavedPosition]) -> None:
        self._positions.extend(positions)
        self._write()

    def remove(self, position_id: str) -> None:
        self._positions = [
            position for position in self._positions if position.position_id != position_id
        ]
        self._write()

    def rename(self, position_id: str, label: str) -> None:
        """Relabel one position in place; identity and provenance survive."""
        self._positions = [
            position.model_copy(update={"label": label})
            if position.position_id == position_id
            else position
            for position in self._positions
        ]
        self._write()

    def _write(self) -> None:
        payload = json.dumps(
            [position.model_dump(mode="json") for position in self._positions],
            indent=2,
            sort_keys=True,
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        scratch = self._path.with_suffix(".json.tmp")
        scratch.write_text(payload, encoding="utf-8")
        scratch.replace(self._path)


def _planar(value: Any) -> tuple[float, float] | None:
    try:
        x, y = float(value["x"]), float(value["y"])
    except (KeyError, TypeError, ValueError):
        return None
    return x, y


def positions_from_result(result: RecipeResult) -> list[SavedPosition]:
    """The points a completed run banked, in the recipe's own vocabulary.

    Harvesting reads only the published summary — no recipe re-runs, no
    truth. An unmapped recipe banks nothing; a summary missing its expected
    geometry banks the points it does carry.
    """
    saved_at = utc_now()
    data_key = result.data_keys[0] if result.data_keys else None

    def bank(label: str, kind: PositionKind, x_m: float, y_m: float) -> SavedPosition:
        return SavedPosition(
            label=label,
            x_m=x_m,
            y_m=y_m,
            kind=kind,
            recipe=result.recipe,
            data_key=data_key,
            saved_at=saved_at,
        )

    summary = result.summary
    positions: list[SavedPosition] = []
    if result.recipe == FindCarrierEdge.name:
        try:
            x_m, y_m = float(summary["anchor_x_m"]), float(summary["anchor_y_m"])
        except (KeyError, TypeError, ValueError):
            return []
        positions.append(bank("edge anchor", "edge_anchor", x_m, y_m))
    elif result.recipe == FindCarrierTeeth.name:
        fit = summary.get("main_edge_fit")
        anchor = _planar(fit.get("anchor")) if isinstance(fit, dict) else None
        if anchor is not None:
            positions.append(bank("carrier line anchor", "edge_anchor", *anchor))
        for index, tooth in enumerate(summary.get("teeth", []), start=1):
            for side in ("departure", "return"):
                root = _planar(tooth.get(f"{side}_root")) if isinstance(tooth, dict) else None
                if root is not None:
                    positions.append(bank(f"tooth {index} {side} root", "tooth_root", *root))
    elif result.recipe == InspectFlanks.name:
        for finding in summary.get("lamellae", []):
            try:
                x_m, y_m = float(finding["flank_x_m"]), float(finding["center_y_m"])
            except (KeyError, TypeError, ValueError):
                continue
            tooth_index = finding.get("tooth_index")
            flank = finding.get("flank")
            if tooth_index is not None and flank is not None:
                label = f"lamella: tooth {tooth_index} {flank} flank"
            else:
                label = f"lamella at ({x_m * 1e6:.1f}, {y_m * 1e6:.1f}) um"
            positions.append(bank(label, "lamella", x_m, y_m))
    return positions


__all__ = ["PositionKind", "PositionStore", "SavedPosition", "positions_from_result"]
