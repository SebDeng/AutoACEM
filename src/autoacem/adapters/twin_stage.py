"""The twin's goniometer: where the specimen really is under the beam (DESIGN §3.35).

On a flat stage the read-back is the specimen's position, Z does nothing and a tilt only
foreshortens the picture, so nothing a trial does about height could pass or fail for the right
reason. This module is the rigid body behind ``stage.kinematics: goniometer``.

**The one assumption.** The x, y and z drives and the beta cup all ride on the alpha tilt, and
alpha's axis crosses the optical axis at the eucentric height. In order, from the specimen out:

1. a specimen point ``(X, Y, h)`` in the holder's plane, ``h`` its height above that plane;
2. beta turns it about an axis along y at ``x = beta_axis_x_m``, ``beta_pivot_depth_m`` below
   the plane;
3. the drives carry it by ``(-x, -y, z_scale * (z - eucentric_z_m))``;
4. alpha turns all of that about the lab's x axis.

The specimen point that ends on the optical axis, and its height there, follow in closed form
(:func:`pose`). What comes out is what a column does:

- off the eucentric height by ``dZ``, the picture moves ``2 dZ sin(A)`` between alpha = +A and
  -A, and not at all at the eucentric height;
- a beta tilt raises a specimen ``x`` from beta's axis by about ``x tan(beta)``, so the Z that
  brings it back is ``-x tan(beta)`` of read-back (zonewalk's profile, the axis at x = 21 um).
  Z scans measure the read-back, so the rise is held in read-back units: ``z_scale x tan(beta)``
  of true height (below);
- at an alpha tilt that height change, and any Z move, shifts the field by ``sin(alpha)`` of
  it: about 0.4 um per degree of beta near alpha 5 deg, as in zonewalk's simulator.

Z also carries y with it, 0.033 um per um, and the y read-back shows it. That is a cross-talk of
the drives, not this geometry: ``stage.z_to_y``, which the twin applies to the read-back itself.

**What ``z_scale`` acts on.** ``z_scale`` (0.79 in the trial's world) is the Z read-back's true
rise per unit (DESIGN §3.35). The read-back that brings a beta step back is
``-(x - 21 um) tan(beta)``, with no ``1 / z_scale``. To keep both, what beta does to the height
(the lever, the specimen's own height turning, the pivot's depth) is ``z_scale`` times its
geometry, and the height on the flat stage is the specimen's own. Without that factor the Z after
a beta step would need 1/0.79 = 1.27 times what it should.

**What it does not model.** A stage whose y moves in the lab's plane, not on alpha, would change
the height by ``dy tan(alpha)`` instead. Beyond that, the height is taken as constant across one
field, so a tilted field has no focus gradient and no keystone, and the two tilts foreshorten
independently.

**The drives' play.** A drive that reverses moves nothing until it has taken its play up, and
its read-back does not say so (:class:`Play`). The model is stemnav's and stemfocus's: the
specimen stays within the play above the drive.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from ..config import TwinStageConfig
from ..instrument.types import StagePosition

#: The linear axes a :class:`Play` follows, in the order of ``TwinStageConfig.backlash_m``.
_LINEAR = ("x", "y", "z")
#: How often the height under the axis is read again: it depends on the place, which depends
#: on it. A height map changes over micrometres and the place moves by less, so this settles.
_HEIGHT_PASSES = 3


@dataclass(frozen=True)
class Pose:
    """Where the specimen is under the optical axis."""

    #: The specimen point on the axis, in the holder's plane, metres.
    x_m: float
    y_m: float
    #: Its height above alpha's axis along the holder's normal, metres: zero at the eucentric
    #: height. This is what an alpha tilt turns into a sideways move.
    height_error_m: float
    #: Its height above the eucentric plane along the beam, metres: what defocuses the probe.
    lab_height_m: float
    #: The true tilts, radians: beta after its play.
    alpha_rad: float
    beta_rad: float

    def optical_stage(self, z_m: float) -> StagePosition:
        """The stage as the twin's renderers read it.

        Every sampling path takes ``stage + offset / cos`` as the specimen coordinate
        (``twin_raster.specimen_coordinates``), foreshortening about the stage position, so the
        stage is the specimen point on the axis itself.
        """
        return StagePosition(
            x=self.x_m,
            y=self.y_m,
            z=z_m,
            alpha=self.alpha_rad,
            beta=self.beta_rad,
        )


def pose(
    config: TwinStageConfig,
    true: StagePosition,
    height_m: Callable[[float, float], float] | None = None,
) -> Pose:
    """The specimen point on the optical axis and its height, for drives truly at ``true``."""
    x, y, z = float(true.x or 0.0), float(true.y or 0.0), float(true.z or 0.0)
    alpha, beta = float(true.alpha or 0.0), float(true.beta or 0.0)
    # Positive beta raises what is on the +x side of its axis.
    sin_b, cos_b = -math.sin(beta), math.cos(beta)
    axis, depth = config.beta_axis_x_m, config.beta_pivot_depth_m
    lift = config.z_scale * (z - config.eucentric_z_m)

    point_x, point_y, error = x, y, 0.0
    for _ in range(_HEIGHT_PASSES):
        h = config.specimen_height_m
        if height_m is not None:
            h += float(height_m(point_x, point_y))
        point_x = axis + (x - axis - (h + depth) * sin_b) / cos_b
        # What beta does to the height, in read-back units (above); the height on the flat stage,
        # and so the eucentric Z, is the specimen's own.
        turned = h * (cos_b - 1.0) - depth * (1.0 - cos_b) - (point_x - axis) * sin_b
        error = lift + h + config.z_scale * turned
        point_y = y + error * math.tan(alpha)
    return Pose(
        x_m=point_x,
        y_m=point_y,
        height_error_m=error,
        lab_height_m=error / math.cos(alpha),
        alpha_rad=alpha,
        beta_rad=beta,
    )


@dataclass
class Play:
    """Each drive's lost motion: the read-back, the drive behind it, and the specimen.

    ``held`` stays within the play above ``drive``: a move up takes the specimen with it, and a
    move down moves nothing until the play is taken up. A short x or y move turns the drive by
    only ``short_response`` of what was asked, and the read-back says the whole move was made.
    """

    config: TwinStageConfig
    drive: dict[str, float] = field(default_factory=dict)
    held: dict[str, float] = field(default_factory=dict)

    def _backlash(self, axis: str) -> float:
        if axis == "beta":
            return self.config.beta_backlash_rad
        if axis in _LINEAR:
            return self.config.backlash_m[_LINEAR.index(axis)]
        return 0.0

    def follow(self, before: StagePosition, after: StagePosition) -> StagePosition:
        """The specimen's true position after the read-back went from ``before`` to ``after``."""
        out: dict[str, float] = {}
        for axis in ("x", "y", "z", "alpha", "beta"):
            was, now = float(getattr(before, axis) or 0.0), float(getattr(after, axis) or 0.0)
            leg = now - was
            drive = self.drive.get(axis, was)
            held = self.held.get(axis, drive)
            if leg != 0.0:
                short = axis in ("x", "y") and abs(leg) < self.config.short_move_m
                drive += leg * (self.config.short_response if short else 1.0)
                held = min(max(held, drive), drive + self._backlash(axis))
            self.drive[axis], self.held[axis] = drive, held
            out[axis] = held
        return StagePosition(**out)


__all__ = ["Play", "Pose", "pose"]
