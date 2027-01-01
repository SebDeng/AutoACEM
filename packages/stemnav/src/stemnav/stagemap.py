"""The stage map: how far the picture moves per stage nm, and the scan rotation, field and frames it holds for.

A map is image nm per stage nm (rows image x and y, columns stage x and y), in this package's frame convention
(``geometry``). It is only true at the scan rotation it was measured at. **At another scan rotation it is
rotated**, because the scan rotation turns the raster and nothing else: a stage move moves the specimen the
same way, and the picture of it turns with the raster. The sense is measured: between overviews at -20 deg
and at 0 deg, the content turned by +20 deg (x toward y), read two ways, by the moves
and by the frames' spectra (``tests/test_stemnav_real.py``). So ``M(theta) = R(sense * (theta - theta_0))
@ M(theta_0)`` with ``sense = +1`` in these frames. A profile may turn rotating off; then a map holds only at
its own rotation, and anything else is refused until a calibration at the new one.

Two more checks, which catch a map read in the wrong convention: its handedness (the sign of its determinant,
+1 in these frames, so a map from frames flipped the other way reads -1), and its scale and skew
(each column within a range of 1, the columns within some degrees of square).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .geometry import CONVENTION, rotation


@dataclass(frozen=True)
class MapRules:
    """What a map must be to be used, from a profile's ``[map]``."""

    rotate: bool = True
    rotation_sense: int = 1
    handedness: int = 1
    max_field_ratio: float = 4.0
    tilt_note_deg: float = 5.0
    scale_range: tuple[float, float] = (0.6, 1.4)
    max_skew_deg: float = 25.0
    #: A rotation this small is no rotation: read-back noise.
    same_rotation_deg: float = 0.05


@dataclass(frozen=True)
class StageMap:
    """One measured map and the conditions it was measured under."""

    matrix: tuple[tuple[float, float], tuple[float, float]]
    scan_rotation_rad: float
    field_nm: float
    convention: str
    measured_at: str
    source: str
    tilt_deg: tuple[float, float] | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def array(self) -> np.ndarray:
        return np.array(self.matrix, dtype=float)

    def at(self, scan_rotation_rad: float, sense: int = 1) -> np.ndarray:
        """The map at another scan rotation: the raster turned, and the picture of a move with it."""
        turn = sense * (scan_rotation_rad - self.scan_rotation_rad)
        return rotation(turn) @ self.array()

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": [list(row) for row in self.matrix],
            "scan_rotation_rad": self.scan_rotation_rad,
            "scan_rotation_deg": math.degrees(self.scan_rotation_rad),
            "field_nm": self.field_nm,
            "convention": self.convention,
            "measured_at": self.measured_at,
            "source": self.source,
            "tilt_deg": None if self.tilt_deg is None else list(self.tilt_deg),
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageMap:
        m = data["matrix"]
        tilt = data.get("tilt_deg")
        return cls(
            matrix=((float(m[0][0]), float(m[0][1])), (float(m[1][0]), float(m[1][1]))),
            scan_rotation_rad=float(data["scan_rotation_rad"]),
            field_nm=float(data["field_nm"]),
            convention=str(data["convention"]),
            measured_at=str(data.get("measured_at", "")),
            source=str(data.get("source", "")),
            tilt_deg=None if tilt is None else (float(tilt[0]), float(tilt[1])),
            detail=dict(data.get("detail", {})),
        )


@dataclass(frozen=True)
class Judgement:
    """Whether a map may be used now, and the matrix to use."""

    ok: bool
    reasons: tuple[str, ...]
    notes: tuple[str, ...]
    matrix: np.ndarray | None
    rotated_by_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "notes": list(self.notes),
            "matrix_now": None if self.matrix is None else self.matrix.tolist(),
            "rotated_by_deg": self.rotated_by_deg,
        }


def shape_problems(matrix: np.ndarray, rules: MapRules) -> list[str]:
    """What is wrong with a matrix as a stage map in this convention, whoever measured it."""
    out = []
    m = np.asarray(matrix, dtype=float)
    det = float(np.linalg.det(m))
    if det == 0.0 or not np.isfinite(det):
        return ["the map is singular: no stage move gives some picture moves"]
    if int(np.sign(det)) != rules.handedness:
        out.append(
            "the map is the mirror image of this convention's (its determinant has the other sign): "
            "were its frames flipped the other way up?"
        )
    lo, hi = rules.scale_range
    for k, axis in enumerate("xy"):
        length = float(np.hypot(*m[:, k]))
        if not lo <= length <= hi:
            out.append(
                f"stage {axis} moves the picture {length:.2f} nm per nm, outside {lo:g} to {hi:g}"
            )
    a = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    b = math.degrees(math.atan2(m[1, 1], m[0, 1]))
    between = abs(((b - a) + 180.0) % 360.0 - 180.0)
    if abs(between - 90.0) > rules.max_skew_deg:
        out.append(
            f"the stage axes move the picture {between:.0f} deg apart, more than "
            f"{rules.max_skew_deg:g} deg from square"
        )
    return out


def judge(
    stage_map: StageMap,
    rules: MapRules,
    *,
    scan_rotation_rad: float | None,
    field_nm: float | None,
    tilt_deg: tuple[float, float] | None,
) -> Judgement:
    """May this map drive the stage now, and as which matrix."""
    reasons: list[str] = []
    notes: list[str] = []
    if stage_map.convention != CONVENTION:
        reasons.append(
            f"the map was measured in {stage_map.convention!r} frames, and this package's are "
            f"{CONVENTION!r}"
        )
    reasons += shape_problems(stage_map.array(), rules)
    rotated = 0.0
    matrix: np.ndarray | None = None
    if scan_rotation_rad is None:
        reasons.append("the scan rotation cannot be read, so the map cannot be turned to it")
    else:
        rotated = math.degrees(scan_rotation_rad - stage_map.scan_rotation_rad)
        if abs(rotated) <= rules.same_rotation_deg:
            rotated = 0.0
            matrix = stage_map.array()
        elif rules.rotate:
            matrix = stage_map.at(scan_rotation_rad, rules.rotation_sense)
            notes.append(
                f"the map was measured at scan rotation "
                f"{math.degrees(stage_map.scan_rotation_rad):+.2f} deg and is turned by {rotated:+.2f} deg"
            )
        else:
            reasons.append(
                f"the map was measured at scan rotation {math.degrees(stage_map.scan_rotation_rad):+.2f} "
                f"deg and the scan now reads {math.degrees(scan_rotation_rad):+.2f} deg; this profile does "
                "not turn a map: calibrate at this rotation"
            )
    if field_nm is not None and field_nm > 0.0:
        ratio = max(field_nm / stage_map.field_nm, stage_map.field_nm / field_nm)
        if ratio > rules.max_field_ratio:
            reasons.append(
                f"the map was measured at a {stage_map.field_nm:.0f} nm field and this one is "
                f"{field_nm:.0f} nm, more than {rules.max_field_ratio:g} times apart: calibrate at "
                "a field nearer this one"
            )
    if tilt_deg is not None and stage_map.tilt_deg is not None:
        apart = max(abs(tilt_deg[0] - stage_map.tilt_deg[0]), abs(tilt_deg[1] - stage_map.tilt_deg[1]))
        if apart > rules.tilt_note_deg:
            notes.append(
                f"the map was measured at alpha {stage_map.tilt_deg[0]:+.1f}, beta "
                f"{stage_map.tilt_deg[1]:+.1f} deg, {apart:.1f} deg from this tilt: the frames correct "
                "what it misses"
            )
    if reasons:
        matrix = None
    return Judgement(not reasons, tuple(reasons), tuple(notes), matrix, rotated)


__all__ = ["Judgement", "MapRules", "StageMap", "judge", "shape_problems"]
