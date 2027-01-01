"""The scan as a matrix, and the defocus as a matrix, both in the detector's frame.

The scan matrix ``S`` (nm) has the slow and the fast step as its columns, each (y, x) with x right
and y down on the detector. Whatever rotation or mirror lies between scan and detector is in it.
The defocus matrix ``D`` (nm) is the curvature of the aberration function at the axis: its mean is
C10 and the rest C12, in the sign and frame of ``empadtune`` (C10 > 0 is under focus).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scan:
    """The scan's steps. ``step_nm``, ``ratio`` and ``rotation_deg`` are empadtune's arguments."""

    #: The fast step.
    step_nm: float
    #: The slow step over the fast one.
    ratio: float
    #: The fast step's direction on the detector, from +x toward +y.
    rotation_deg: float
    #: How far the two steps are from a right angle.
    shear_deg: float = 0.0
    #: True when the slow step lies 90 deg after the fast one instead of before it.
    mirrored: bool = False

    def matrix(self) -> np.ndarray:
        """S, nm a step: columns (slow, fast), rows (y, x)."""
        fast = np.radians(self.rotation_deg)
        slow = fast + np.radians((90.0 if self.mirrored else -90.0) + self.shear_deg)
        s, f = self.step_nm * self.ratio, self.step_nm
        return np.array([[s * np.sin(slow), f * np.sin(fast)], [s * np.cos(slow), f * np.cos(fast)]])

    @classmethod
    def of(cls, matrix: np.ndarray) -> Scan:
        """The same scan read from its matrix."""
        slow, fast = (complex(matrix[1, k], matrix[0, k]) for k in (0, 1))
        between = float(np.degrees(np.angle(slow / fast)))
        mirrored = between > 0
        return cls(abs(fast), abs(slow) / abs(fast), float(np.degrees(np.angle(fast))),
                   between - (90.0 if mirrored else -90.0), mirrored)


@dataclass(frozen=True)
class Defocus:
    """C10 and C12 of one probe, nm; ``azimuth_deg`` is C12's direction on the detector."""

    c10_nm: float
    c12_nm: float
    azimuth_deg: float
    #: How far the scan's assumed rotation is off: add it to ``rotation_deg``.
    turn_deg: float

    @classmethod
    def of(cls, matrix: np.ndarray) -> Defocus:
        """Read from D. A true D is symmetric; a wrong scan rotation turns it, and is undone here."""
        turn = np.arctan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1])
        turn = (turn + np.pi / 2) % np.pi - np.pi / 2  # the sign of C10 stays as it was measured
        c, s = np.cos(turn), np.sin(turn)
        d = np.array([[c, s], [-s, c]]) @ matrix
        twice = complex(d[1, 1] - d[0, 0], d[0, 1] + d[1, 0])
        return cls(float(np.trace(d) / 2), abs(twice) / 2, float(np.degrees(np.angle(twice)) / 2),
                   float(np.degrees(turn)))

    @property
    def plausible(self) -> bool:
        """False when C12 exceeds C10: a probe beside a line focus, or a scan taken as mirrored."""
        return self.c12_nm < abs(self.c10_nm)
