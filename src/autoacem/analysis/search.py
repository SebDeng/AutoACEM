"""Where to look next: the search patterns the carrier hunt can wear.

The carrier's flat edge is a **half-plane boundary spanning millimetres**
while the STEM FOV ceiling is ~22.4 um. That disproportion,
not image processing, is what decides how expensive a search is, and the
geometry cuts two ways:

- A square-ring spiral pays for **area**. Reaching distance ``d`` at step
  ``s`` costs ``(2d/s + 1)^2`` stops, and all but a handful of each ring's
  stops sit on the wrong side of the start. Its virtue is that it assumes
  nothing: it will find a target of any shape, anywhere, eventually.
- Metal is **absorbing along a ray, over the range that matters**. Walk
  outward from vacuum in a fixed direction and, once a stop lands on the
  carrier, the next stops along that ray keep landing on it: the flat edge
  is straight over hundreds of microns, so there is nothing to step *over*.
  A ray search can therefore grow its radius geometrically and reach
  distance ``d`` in ``log2(d/s)`` stops per direction. It pays for
  **distance**, not area.

  The absorbing property is **local, and it expires**. The carrier is a
  3.05 mm disc, not a true half-plane: a ray that doubles past the far side
  comes out into vacuum again, and the search sees two vacuum stops with the
  entire grid hidden between them. Measured on the twin, that is not
  theoretical - a coarse star tuned for nearby parks (4 rays, 300 um) drops
  from 28/28 to 9/20 when the start is 2-4 mm out, while a finer one
  (8 rays, 120 um) holds 18/20 on the same problems. Reach past the carrier
  scale is not worth buying; resolution near it is.

The three shipped patterns separate two independent design choices, so a
benchmark can attribute the win (:mod:`autoacem.sim.edge_search`):

==================  ==============  =================  =====================
name                stop layout     radius schedule    assumes
==================  ==============  =================  =====================
``spiral``          square rings    linear             nothing
``ray``             star of rays    linear             boundary spans a ray
``ray_geometric``   star of rays    geometric (x2)     boundary is absorbing
==================  ==============  =================  =====================

``ray`` is the safe middle: it keeps the bounded step that a *mesh* grid
needs (bars alternate with holes, so metal is not absorbing there and a
doubling jump can clear a whole bar) while dropping the spiral's wasted
area. ``ray_geometric`` is for lift-out half grids, where the carrier really
is a half-plane.

Patterns are pure and open-loop by construction: they see every probe so far
but the shipped three do not need it, because the *caller* closes the loop -
:class:`~autoacem.recipes.find_carrier_edge.FindCarrierEdge` stops the walk
the moment its probes straddle the boundary and hands over to bisection.
The ``probes`` argument is the seam an adaptive pattern would use; keeping it
in the protocol costs nothing and means adding one is not a refactor.

Offsets are metres relative to wherever the operator parked. Nothing here
touches the microscope: these run inside ``Compute`` steps, like the rest of
:mod:`autoacem.analysis`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .carrier import FrameClass, FrameObservation

# Four, measured - not the eight that symmetry argues for. A wide star is
# insurance against a target so small that only one direction finds it, and
# the flat edge is the opposite of that: every half-plane contains at least
# one ray of a four-star and generically two, which is all a half-plane
# needs. The rays a wider star adds are not free, because the frame budget
# is fixed and every extra direction costs a radius of reach. On the twin,
# over 28 parked positions within 1.4 mm, four rays anchored in a median of
# 12 frames against eight rays' 24, at the same 28/28 hit rate
# (docs/DESIGN.md 3.6). Raise it on a mesh grid, where the target really can
# hide from a given direction.
_DEFAULT_RAY_COUNT = 4
# Doubling: the coarsest schedule that still cannot skip an absorbing
# boundary, and the one that makes the straddling gap exactly one radius -
# so the bisection that follows starts from a known bound.
_DEFAULT_GROWTH = 2.0


@dataclass(frozen=True)
class Probe:
    """One search stop: where it was, and what the frame there read.

    ``observation`` is ``None`` for stops acquired before the run's levels
    locked - the classifier cannot speak until it has seen contrast, and a
    pattern must not mistake "not yet known" for "vacuum".
    """

    dx: float
    dy: float
    observation: FrameObservation | None = None

    @property
    def on_carrier(self) -> bool | None:
        """Whether this stop stands on carrier material; ``None`` if unknown.

        THIN and EDGE both count as carrier: a suspended window is carrier
        material, and a boundary frame is by definition touching it.
        """
        if self.observation is None:
            return None
        return self.observation.klass is not FrameClass.VACUUM


class SearchPattern(Protocol):
    """Proposes the next stop, or ``None`` when the frame budget is spent."""

    def next_offset(self, probes: Sequence[Probe]) -> tuple[float, float] | None: ...

    def reach_m(self) -> float:
        """Farthest distance from the start this pattern's budget can reach."""


def spiral_offsets(limit: int) -> Iterator[tuple[int, int]]:
    """(ix, iy) grid offsets: origin first, then square rings outward.

    Ring k is walked top row left-to-right, right column top-to-bottom,
    bottom row right-to-left, left column bottom-to-top - deterministic so a
    rerun retraces the same ground.
    """
    if limit <= 0:
        return
    yield (0, 0)
    produced = 1
    k = 1
    while produced < limit:
        ring: list[tuple[int, int]] = []
        ring.extend((i, k) for i in range(-k, k + 1))
        ring.extend((k, j) for j in range(k - 1, -k - 1, -1))
        ring.extend((i, -k) for i in range(k - 1, -k - 1, -1))
        ring.extend((-k, j) for j in range(-k + 1, k))
        for offset in ring:
            yield offset
            produced += 1
            if produced >= limit:
                return
        k += 1


class SpiralPattern:
    """Square rings outward at a fixed step - the original search."""

    name = "spiral"

    def __init__(self, *, step_m: float, max_frames: int) -> None:
        self._step = step_m
        self._max_frames = max_frames
        self._offsets = spiral_offsets(max_frames)

    def next_offset(self, probes: Sequence[Probe]) -> tuple[float, float] | None:
        cell = next(self._offsets, None)
        if cell is None:
            return None
        return (cell[0] * self._step, cell[1] * self._step)

    def reach_m(self) -> float:
        # A budget of n stops completes rings up to k = (isqrt(n) - 1) // 2;
        # the farthest stop on ring k is its corner.
        rings = 0 if self._max_frames <= 1 else max(0, (math.isqrt(self._max_frames) - 1) // 2)
        return self._step * rings * math.sqrt(2.0)


class RayPattern:
    """A star of rays walked radius by radius: the origin, then ring by ring.

    Radii are visited nearest-first and every direction is probed at a radius
    before the next radius opens, so the boundary this finds is the *nearest*
    one - the anchor lands near where the operator parked rather than
    wherever a ray happened to run furthest.

    ``growth`` is the radius schedule: ``1.0`` steps linearly (``s, 2s,
    3s, ...``), anything above compounds (``s, 2s, 4s, ...``). The budget is
    shared across directions, so a wider star trades reach for the certainty
    that some ray points into the carrier.
    """

    def __init__(
        self,
        *,
        step_m: float,
        max_frames: int,
        rays: int = _DEFAULT_RAY_COUNT,
        growth: float = 1.0,
        phase_rad: float = 0.0,
        phase_step_rad: float = 0.0,
        allow_uncovered: bool = False,
        name: str | None = None,
    ) -> None:
        # The guard is a worst-case rule: a half-plane can hide from two rays.
        # A benchmark can also ask an average-case question under a stated
        # prior, so the guard stays for every shipped name
        # and a candidate opts out by naming what it gives up - coverage - in
        # the argument itself, rather than by the guard quietly disappearing.
        if rays < 3 and not allow_uncovered:
            raise ValueError("a star needs at least three rays to cover every half-plane")
        if rays < 1:
            raise ValueError(f"a star needs at least one ray, got {rays}")
        self.name = name or ("ray_geometric" if growth > 1.0 else "ray")
        self._step = step_m
        # One stop is spent on the origin itself; the rest divide among the
        # radii. Preserve complete rings at ordinary budgets, but cap the
        # first ring when a caller reserves most of the stops for refinement.
        radius_count = max(1, (max_frames - 1) // rays)
        self._offsets: list[tuple[float, float]] = [(0.0, 0.0)]
        for k in range(radius_count):
            radius = step_m * (growth**k if growth > 1.0 else k + 1)
            for j in range(rays):
                # phase_step_rad turns ring k by k of itself, so successive
                # radii probe directions the earlier ones did not. At 0.0 this
                # is the shipped star, offset for offset.
                angle = phase_rad + k * phase_step_rad + 2.0 * math.pi * j / rays
                self._offsets.append((radius * math.cos(angle), radius * math.sin(angle)))
        self._offsets = self._offsets[:max(0, max_frames)]
        self._index = 0

    def next_offset(self, probes: Sequence[Probe]) -> tuple[float, float] | None:
        if self._index >= len(self._offsets):
            return None
        offset = self._offsets[self._index]
        self._index += 1
        return offset

    def reach_m(self) -> float:
        return max((math.hypot(dx, dy) for dx, dy in self._offsets), default=0.0)


def _spiral(step_m: float, max_frames: int, rays: int) -> SearchPattern:
    return SpiralPattern(step_m=step_m, max_frames=max_frames)


def _ray(step_m: float, max_frames: int, rays: int) -> SearchPattern:
    return RayPattern(step_m=step_m, max_frames=max_frames, rays=rays, growth=1.0,
                      name="ray")


def _ray_geometric(step_m: float, max_frames: int, rays: int) -> SearchPattern:
    return RayPattern(step_m=step_m, max_frames=max_frames, rays=rays,
                      growth=_DEFAULT_GROWTH, name="ray_geometric")


def _ray_offset(step_m: float, max_frames: int, rays: int) -> SearchPattern:
    """``ray_geometric`` with each radius turned half a sector past the last.

    The shipped star re-probes the same few directions at every radius. This
    one spends the same budget on directions the earlier radii did not try -
    a different bet on where the boundary is.
    """
    return RayPattern(step_m=step_m, max_frames=max_frames, rays=rays,
                      growth=_DEFAULT_GROWTH, phase_step_rad=math.pi / rays,
                      name="ray_offset")


def _flip(step_m: float, max_frames: int, rays: int) -> SearchPattern:
    """Commit hard in one direction, then the opposite one.

    Two rays cannot cover every half-plane, which is exactly why the shipped
    guard refuses them. That cost is better measured than argued, so this
    candidate opts out of the guard explicitly and pays for it in whatever the
    benchmark says it pays.
    """
    return RayPattern(step_m=step_m, max_frames=max_frames, rays=2, growth=1.0,
                      allow_uncovered=True, name="flip")


# The one list of pattern names. A new candidate becomes an ordinary
# registered pattern with no further wiring; that is only true while this
# mapping is the single place a name is written down.
PATTERN_FACTORIES: dict[str, Any] = {
    "spiral": _spiral,
    "ray": _ray,
    "ray_geometric": _ray_geometric,
    "ray_offset": _ray_offset,
    "flip": _flip,
}
PATTERN_NAMES = tuple(PATTERN_FACTORIES)


def make_pattern(
    name: str, *, step_m: float, max_frames: int, rays: int = _DEFAULT_RAY_COUNT
) -> SearchPattern:
    """Build a search pattern by name. Raises ``ValueError`` on an unknown one.

    ``rays`` is ignored by ``spiral``, whose ring shape is fixed, and by
    ``flip``, which is two rays by definition.
    """
    factory = PATTERN_FACTORIES.get(name)
    if factory is None:
        raise ValueError(
            f"unknown search pattern {name!r}; known: {', '.join(PATTERN_NAMES)}"
        )
    return factory(step_m, max_frames, rays)


__all__ = [
    "PATTERN_FACTORIES",
    "PATTERN_NAMES",
    "Probe",
    "RayPattern",
    "SearchPattern",
    "SpiralPattern",
    "make_pattern",
    "spiral_offsets",
]
