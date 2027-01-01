"""2D flakes transferred onto a TEM grid: the world of a twist-angle survey (DESIGN §3.29).

The world is a Cu mesh at true millimetre scale, a support film on it, and
flakes on top of that. The flakes are what a user's transfer method made:
- a base layer over the whole flake;
- often a second layer covering part of it, twisted by an angle drawn from
  ``TransferGridSpec``'s distribution;
- sometimes a thicker AB-stacked piece.

A flake's edges run along its own crystal's zigzag and armchair directions,
as exfoliated and transferred flakes break. A twisted top layer's edges run
along *its* directions, so the twist shows in the outline as well as in the
diffraction pattern.

The world serves both planes:
- ``render`` is the analytic STEM signal, the same seam every analytic world
  has;
- ``tem_maps`` is what each pixel is made of, for the TEM physics in
  ``adapters.tem_optics``.

``truth()`` is the ground truth a survey's scorer reads, every region with
its layers and twist. Everything is drawn once from the seed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..config import TransferGridSpec
from ..physics.wave.structure import Crystal, graphene, tmd_monolayer
from .tem_optics import AMORPHOUS_CARBON, Layer, Phase
from .twin_samples import _separable_noise

#: A standard 3.05 mm grid: the disc, and its solid rim.
_GRID_RADIUS_M = 1.525e-3
_RIM_INNER_M = 1.40e-3
#: Flakes land where the stage can reach them (±1 mm travel).
_FLAKE_FIELD_RADIUS_M = 0.9e-3
#: The width over which an edge goes from out to in.
_EDGE_SOFT_M = 0.2e-6
#: Interlayer spacings, Å.
_INTERLAYER_A = {"graphene": 3.35}
_TMD_INTERLAYER_A = 6.15
#: Twist bins when a region's twist varies across it, degrees.
_TWIST_BIN_DEG = 0.02
_PLACEMENT_TRIES = 200
#: The analytic (STEM) signal per layer, and of the film and the bars.
_SIGNAL_PER_LAYER = {"graphene": 0.03}
_TMD_SIGNAL_PER_LAYER = 0.15
_FILM_SIGNAL_PER_NM = 0.02
_BULK_SIGNAL = 1.0


def _soft(distance: np.ndarray) -> np.ndarray:
    """0 to 1 across the edge width; positive distance is inside."""
    return np.clip(distance / _EDGE_SOFT_M + 0.5, 0.0, 1.0)


def _hash01(i: np.ndarray, j: np.ndarray, salt: int) -> np.ndarray:
    """A uniform [0, 1) per integer lattice node, deterministic, vectorised."""
    a = (np.asarray(i, dtype=np.int64) * 73856093) & 0xFFFFFFFF
    b = (np.asarray(j, dtype=np.int64) * 19349663) & 0xFFFFFFFF
    h = (a ^ b ^ ((salt * 83492791) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = (h * 2654435761) & 0xFFFFFFFF
    return h.astype(np.float64) / 4294967296.0


@dataclass(frozen=True)
class Polygon:
    """A convex polygon as half-planes n . p <= d, stage metres."""

    normals: np.ndarray  # (k, 2)
    offsets: np.ndarray  # (k,)
    center: tuple[float, float]
    radius_m: float  # bounding circle

    @staticmethod
    def crystalline(
        center: tuple[float, float],
        orientation_rad: float,
        half_extents: Sequence[float],
    ) -> Polygon:
        """Edges along the twelve 30-degree directions of a hexagonal crystal."""
        angles = orientation_rad + np.arange(12) * (math.pi / 6.0)
        normals = np.column_stack([np.cos(angles), np.sin(angles)])
        reach = np.asarray(half_extents, dtype=np.float64)
        offsets = normals @ np.asarray(center) + reach
        return Polygon(normals, offsets, center, float(reach.max()) / math.cos(math.pi / 12))

    def distance_inside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The signed distance to the nearest edge, positive inside (broadcasting)."""
        result = None
        for (nx, ny), d in zip(self.normals, self.offsets, strict=True):
            margin = d - (nx * x + ny * y)
            result = margin if result is None else np.minimum(result, margin)
        assert result is not None
        return result

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.distance_inside(np.asarray(x), np.asarray(y)) >= 0.0

    def vertices(self) -> list[tuple[float, float]]:
        """The corners, counter-clockwise, by clipping a bounding square."""
        cx, cy = self.center
        r = self.radius_m * 2.0
        poly = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]
        for (nx, ny), d in zip(self.normals, self.offsets, strict=True):
            out: list[tuple[float, float]] = []
            for k, p in enumerate(poly):
                q = poly[(k + 1) % len(poly)]
                fp = d - (nx * p[0] + ny * p[1])
                fq = d - (nx * q[0] + ny * q[1])
                if fp >= 0:
                    out.append(p)
                if (fp >= 0) != (fq >= 0):
                    t = fp / (fp - fq)
                    out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            poly = out
            if not poly:
                break
        return [(float(x), float(y)) for x, y in poly]


@dataclass(frozen=True)
class Region:
    """One stack of layers on one flake.

    Its area is ``inside`` minus every polygon in ``excludes``. Layers are
    (rotation_rad, shift_a, z_a). ``twist_deg`` is the top layer's twist on
    the base, for a twisted bilayer. When ``twist_rate_rad_per_m`` is
    non-zero, the top layer's rotation grows along ``gradient_dir`` from the
    flake's centre.
    """

    flake: int
    kind: str  # "monolayer" | "bilayer" | "multilayer"
    inside: tuple[Polygon, ...]
    excludes: tuple[Polygon, ...]
    layers: tuple[tuple[float, tuple[float, float], float], ...]
    twist_deg: float | None = None
    twist_rate_rad_per_m: float = 0.0
    gradient_dir: tuple[float, float] = (1.0, 0.0)
    gradient_origin: tuple[float, float] = (0.0, 0.0)

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    def mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        weight = None
        for polygon in self.inside:
            w = _soft(polygon.distance_inside(x, y))
            weight = w if weight is None else np.minimum(weight, w)
        assert weight is not None
        for polygon in self.excludes:
            weight = weight * (1.0 - _soft(polygon.distance_inside(x, y)))
        return weight

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.mask(np.asarray(x), np.asarray(y)) >= 0.5


@dataclass(frozen=True)
class _Flake:
    outline: Polygon
    regions: tuple[Region, ...] = field(default_factory=tuple)


class TransferGridSample:
    """Flakes on a holey-carbon Cu grid, seeded; analytic in STEM and phase maps in TEM."""

    def __init__(self, seed: int, spec: TransferGridSpec) -> None:
        self._spec = spec
        self._seed = int(seed)
        rng = np.random.default_rng([int(seed), 0x7F1A])
        self._pitch_m = 25.4e-3 / spec.mesh
        self._bar_half_m = spec.bar_width_um * 1e-6 / 2.0
        rotation = (
            rng.uniform(-math.pi, math.pi)
            if spec.grid_rotation_deg is None
            else math.radians(spec.grid_rotation_deg)
        )
        self._grid_cos = math.cos(rotation)
        self._grid_sin = math.sin(rotation)
        self._crystal = _monolayer(spec.material)
        self._interlayer_a = _INTERLAYER_A.get(spec.material, _TMD_INTERLAYER_A)
        self._layer_signal = _SIGNAL_PER_LAYER.get(spec.material, _TMD_SIGNAL_PER_LAYER)
        self._flakes = self._draw_flakes(rng)
        self._phases: dict[tuple, Phase] = {}

    # -- the world ---------------------------------------------------------------

    @property
    def spec(self) -> TransferGridSpec:
        return self._spec

    def _draw_flakes(self, rng: np.random.Generator) -> tuple[_Flake, ...]:
        spec = self._spec
        low, high = (v * 1e-6 for v in spec.flake_size_um)
        flakes: list[_Flake] = []
        placed: list[tuple[float, float, float]] = []
        b = self._crystal.cell_a[1]
        for _ in range(spec.flake_count):
            size = math.exp(rng.uniform(math.log(low), math.log(high)))
            orientation = rng.uniform(0.0, math.pi / 3.0)
            extents = size / 2.0 * rng.uniform(0.55, 1.0, size=12)
            bilayer = rng.uniform() < spec.bilayer_fraction
            multilayer = rng.uniform() < spec.multilayer_fraction
            twist_deg = abs(rng.normal(spec.twist_mean_deg, spec.twist_sigma_deg)) % 60.0
            top_offset = rng.uniform(-0.3, 0.3, size=2) * size
            top_scale = rng.uniform(0.3, 0.7)
            top_extents = size / 2.0 * top_scale * rng.uniform(0.6, 1.0, size=12)
            multi_offset = rng.uniform(-0.3, 0.3, size=2) * size
            multi_extents = size / 2.0 * rng.uniform(0.15, 0.35) * rng.uniform(0.6, 1.0, size=12)
            multi_layers = int(rng.integers(3, 9))
            gradient_angle = rng.uniform(0.0, 2.0 * math.pi)
            center = None
            for _ in range(_PLACEMENT_TRIES):
                r = _FLAKE_FIELD_RADIUS_M * math.sqrt(rng.uniform())
                a = rng.uniform(0.0, 2.0 * math.pi)
                cx, cy = r * math.cos(a), r * math.sin(a)
                if all(math.hypot(cx - px, cy - py) > (size / 2 + pr) for px, py, pr in placed):
                    center = (cx, cy)
                    break
            if center is None:
                continue
            placed.append((center[0], center[1], size / 2.0))
            outline = Polygon.crystalline(center, orientation, extents)
            top_poly = Polygon.crystalline(
                (center[0] + top_offset[0], center[1] + top_offset[1]),
                orientation + math.radians(twist_deg),
                top_extents,
            )
            multi_poly = Polygon.crystalline(
                (center[0] + multi_offset[0], center[1] + multi_offset[1]),
                orientation,
                multi_extents,
            )
            base = (orientation, (0.0, 0.0), 0.0)
            n = len(flakes)
            excludes_mono: list[Polygon] = []
            regions: list[Region] = []
            if multilayer:
                stack = [base]
                for k in range(1, multi_layers):
                    stack.append(self._stacked_layer(orientation, k, b))
                regions.append(
                    Region(n, "multilayer", (outline, multi_poly), (), tuple(stack))
                )
                excludes_mono.append(multi_poly)
            if bilayer:
                top = (orientation + math.radians(twist_deg), (0.0, 0.0), self._interlayer_a)
                regions.append(
                    Region(
                        n,
                        "bilayer",
                        (outline, top_poly),
                        (multi_poly,) if multilayer else (),
                        (base, top),
                        twist_deg=float(twist_deg),
                        twist_rate_rad_per_m=math.radians(spec.twist_gradient_deg_per_um) * 1e6,
                        gradient_dir=(math.cos(gradient_angle), math.sin(gradient_angle)),
                        gradient_origin=top_poly.center,
                    )
                )
                excludes_mono.append(top_poly)
            regions.insert(0, Region(n, "monolayer", (outline,), tuple(excludes_mono), (base,)))
            flakes.append(_Flake(outline, tuple(regions)))
        return tuple(flakes)

    def _stacked_layer(
        self, orientation: float, k: int, b: float
    ) -> tuple[float, tuple[float, float], float]:
        """Layer k of a natural stack: AB (Bernal) for graphene, 2H for a TMD."""
        z = k * self._interlayer_a
        if self._spec.material == "graphene":
            return (orientation, (0.0, (b / 3.0) if k % 2 else 0.0), z)
        return (orientation + (math.pi if k % 2 else 0.0), (0.0, 0.0), z)

    def regions(self) -> list[Region]:
        return [region for flake in self._flakes for region in flake.regions]

    def truth(self) -> list[dict]:
        """Every region: its flake, kind, layer count, twist, outline (stage metres)."""
        out = []
        for flake_index, flake in enumerate(self._flakes):
            for region in flake.regions:
                polygon = region.inside[-1]
                out.append(
                    {
                        "flake": flake_index,
                        "kind": region.kind,
                        "layers": region.layer_count,
                        "twist_deg": region.twist_deg,
                        "twist_gradient_deg_per_um": (
                            math.degrees(region.twist_rate_rad_per_m) * 1e-6
                            if region.twist_deg is not None
                            else None
                        ),
                        "base_orientation_deg": math.degrees(region.layers[0][0]) % 60.0,
                        "outline_m": flake.outline.vertices(),
                        "region_hull_m": polygon.vertices(),
                        "center_m": polygon.center,
                    }
                )
        return out

    def region_at(self, x: float, y: float) -> Region | None:
        """The topmost region at a stage point, or None off every flake."""
        for flake in self._flakes:
            cx, cy = flake.outline.center
            if math.hypot(x - cx, y - cy) > flake.outline.radius_m:
                continue
            for region in reversed(flake.regions):
                if bool(region.contains(np.array(x), np.array(y))):
                    return region
        return None

    # -- what a pixel is made of -------------------------------------------------

    def _grid_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, s = self._grid_cos, self._grid_sin
        return c * x + s * y, -s * x + c * y

    def opaque(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """1 on the Cu bars and the rim, 0 in the openings."""
        x = xs[None, :]
        y = ys[:, None]
        u, v = self._grid_frame(x, y)
        p = self._pitch_m
        du = np.abs(u - p * np.round(u / p))
        dv = np.abs(v - p * np.round(v / p))
        bars = np.maximum(_soft(self._bar_half_m - du), _soft(self._bar_half_m - dv))
        r = np.hypot(x, y)
        rim = _soft(r - _RIM_INNER_M)
        beyond = _soft(r - _GRID_RADIUS_M)
        return np.clip(np.maximum(bars, rim) * (1.0 - beyond), 0.0, 1.0)

    def film_nm(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The support film's thickness, nm, holes and lace included."""
        spec = self._spec
        shape = (ys.size, xs.size)
        if spec.film == "none" or spec.film_thickness_nm <= 0.0:
            return np.zeros(shape)
        if spec.film == "continuous":
            return np.full(shape, spec.film_thickness_nm)
        if spec.film == "lacey":
            noise = _separable_noise(xs, ys, 1.0 / 1.5e-6, self._seed + 17.0)
            return spec.film_thickness_nm * _soft((noise - 0.45) * 2e-6)
        u, v = self._grid_frame(xs[None, :], ys[:, None])
        hp = spec.hole_pitch_um * 1e-6
        i = np.round(u / hp).astype(np.int64)
        j = np.round(v / hp).astype(np.int64)
        jitter_u = (_hash01(i, j, self._seed + 1) - 0.5) * 0.2 * hp
        jitter_v = (_hash01(i, j, self._seed + 2) - 0.5) * 0.2 * hp
        radius = spec.hole_diameter_um * 1e-6 / 2.0 * (0.9 + 0.2 * _hash01(i, j, self._seed + 3))
        d = np.hypot(u - (i * hp + jitter_u), v - (j * hp + jitter_v))
        return spec.film_thickness_nm * _soft(d - radius)

    def _phase(self, region: Region, extra_twist_rad: float = 0.0) -> Phase:
        key = (id(region), round(extra_twist_rad, 9))
        phase = self._phases.get(key)
        if phase is None:
            layers = []
            for k, (rotation, shift, z) in enumerate(region.layers):
                twist = extra_twist_rad if (region.kind == "bilayer" and k == 1) else 0.0
                layers.append(Layer(self._crystal, rotation + twist, shift, z))
            phase = Phase.stack(
                f"flake{region.flake}:{region.kind}:{len(layers)}L"
                + (f":{region.twist_deg:.3f}deg" if region.twist_deg is not None else ""),
                layers,
                mosaic_rad=math.radians(self._spec.wrinkle_mosaic_deg),
            )
            self._phases[key] = phase
        return phase

    def tem_maps(
        self, xs: np.ndarray, ys: np.ndarray, *, resolve_gradient: bool = False
    ) -> tuple[list[tuple[Phase, np.ndarray]], np.ndarray]:
        """``(phase maps, opaque)`` over the separable grid ``xs`` x ``ys`` (metres).

        Film amounts are in nanometres, and flake amounts are the share of
        each pixel the region covers. With ``resolve_gradient``, a bilayer
        whose twist varies is split into twist bins of 0.02 degrees. That is
        what a selected area averages over; an image does not need it.
        """
        maps: list[tuple[Phase, np.ndarray]] = []
        film = self.film_nm(xs, ys)
        if np.any(film > 0.0):
            maps.append((Phase.amorphous("support a-C", AMORPHOUS_CARBON), film))
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        for flake in self._flakes:
            cx, cy = flake.outline.center
            r = flake.outline.radius_m
            if cx + r < x0 or cx - r > x1 or cy + r < y0 or cy - r > y1:
                continue
            i0, i1 = np.searchsorted(xs, (cx - r, cx + r)) if xs[0] <= xs[-1] else (0, xs.size)
            j0, j1 = np.searchsorted(ys, (cy - r, cy + r)) if ys[0] <= ys[-1] else (0, ys.size)
            if i0 >= i1 or j0 >= j1:
                continue
            sx = xs[i0:i1][None, :]
            sy = ys[j0:j1][:, None]
            for region in flake.regions:
                mask = region.mask(sx, sy)
                if not np.any(mask > 0.0):
                    continue
                if resolve_gradient and region.twist_rate_rad_per_m > 0.0:
                    gx, gy = region.gradient_dir
                    ox, oy = region.gradient_origin
                    along = (sx - ox) * gx + (sy - oy) * gy
                    extra = region.twist_rate_rad_per_m * along
                    bins = np.round(np.degrees(extra) / _TWIST_BIN_DEG) * _TWIST_BIN_DEG
                    bins = np.broadcast_to(bins, mask.shape)
                    for value in np.unique(bins[mask > 0.0]):
                        part = np.where(bins == value, mask, 0.0)
                        full = np.zeros((ys.size, xs.size))
                        full[j0:j1, i0:i1] = part
                        maps.append((self._phase(region, math.radians(float(value))), full))
                else:
                    full = np.zeros((ys.size, xs.size))
                    full[j0:j1, i0:i1] = mask
                    maps.append((self._phase(region), full))
        return maps, self.opaque(xs, ys)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The analytic STEM signal: bars as bulk, the film and the flakes by thickness."""
        opaque = self.opaque(xs, ys)
        signal = self.film_nm(xs, ys) * _FILM_SIGNAL_PER_NM
        maps, _ = self.tem_maps(xs, ys)
        for phase, amount in maps:
            if phase.kind == "layers":
                signal = signal + amount * len(phase.layers) * self._layer_signal
        return opaque * _BULK_SIGNAL + (1.0 - opaque) * signal


def _monolayer(material: str) -> Crystal:
    return graphene() if material == "graphene" else tmd_monolayer(material)


__all__ = ["Polygon", "Region", "TransferGridSample"]
