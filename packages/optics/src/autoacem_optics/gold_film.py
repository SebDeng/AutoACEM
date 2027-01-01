"""A seeded projected Au film, continuous in world coordinates across zooms.

Empirical reference modes use screen-derived contour geometry; synthesized
mode recombines observed local contours into seed-dependent global layouts.
The original procedural mode uses warped cellular boundaries. A separate
grain field carries d111/d200 texture only when the scan resolves it. This is
an effective scattering specimen for probe-convolution experiments, NOT an
atomistic reconstruction or a dynamical HAADF calculation. Thickness, grain
orientations and fringe contrast are explicit hypotheses.

All lengths are SI. No viewport-sized random draws or image normalization:
moving the stage, cropping, and changing magnification keep the same world.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .film_reference import reference_distance, reference_provenance
from .film_synthesis import synthesized_distance, synthesized_field, validate_synthesis
from .hashing import lattice_hash


def _smooth(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _noise(x: np.ndarray, y: np.ndarray, period: float, seed: int) -> np.ndarray:
    u, v = x / period, y / period
    i, j = np.floor(u), np.floor(v)
    a, b = _smooth(u - i), _smooth(v - j)
    return (1 - b) * (
        (1 - a) * lattice_hash(i, j, 0, seed) + a * lattice_hash(i + 1, j, 0, seed)
    ) + b * ((1 - a) * lattice_hash(i, j + 1, 0, seed) + a * lattice_hash(i + 1, j + 1, 0, seed))


def _cells(
    x: np.ndarray,
    y: np.ndarray,
    period: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest site and the closest boundary of its jittered Voronoi cell.

    Sites jitter inside their own cells. The 5 x 5 neighbourhood includes
    both nearest sites even beside a cell corner. Return nearest-site IDs,
    nearest distance, and distance to the closest cell boundary.
    """
    u, v = np.broadcast_arrays(x / period, y / period)
    i, j = np.floor(u), np.floor(v)
    shape = u.shape
    d1 = np.full(shape, np.inf)
    sx1, sy1, ix, iy = (np.zeros(shape) for _ in range(4))
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ci, cj = i + dx, j + dy
            sx = ci + 0.05 + 0.9 * lattice_hash(ci, cj, 1, seed)
            sy = cj + 0.05 + 0.9 * lattice_hash(ci, cj, 2, seed)
            d = (u - sx) ** 2 + (v - sy) ** 2
            first = d < d1
            d1 = np.where(first, d, d1)
            sx1, sy1 = np.where(first, sx, sx1), np.where(first, sy, sy1)
            ix, iy = np.where(first, ci, ix), np.where(first, cj, iy)
    # The second-nearest SITE need not give the closest BISECTOR. Using
    # just that site makes the channel width jump where the runner-up
    # changes. Minimise over the actual half-plane boundaries instead.
    edge = np.full(shape, np.inf)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ci, cj = i + dx, j + dy
            sx = ci + 0.05 + 0.9 * lattice_hash(ci, cj, 1, seed)
            sy = cj + 0.05 + 0.9 * lattice_hash(ci, cj, 2, seed)
            d = (u - sx) ** 2 + (v - sy) ** 2
            separation = np.hypot(sx - sx1, sy - sy1)
            candidate = np.full(shape, np.inf)
            np.divide(d - d1, 2 * separation, out=candidate, where=separation > 1e-12)
            edge = np.minimum(edge, candidate)
    edge *= period
    return ix, iy, np.sqrt(d1) * period, edge


@dataclass(frozen=True)
class GoldFilm:
    """Hypothetical connected Au film with separately seeded crystalline texture.

    Empirical modes use finite packaged contours, with a declared reflected
    halo. Feature/gap/channel controls below apply only to procedural mode.
    ``channel_fraction`` controls how much of the cell boundary remains open;
    it is not the measured gold area fraction. Width and feature size jointly
    set coverage. Signals are relative units, with a declared linear nominal
    mass-thickness response, not calibrated scattering probabilities.
    """

    seed: int = 42
    morphology: str = "procedural"
    reference_padding_m: float = 50e-9
    synthesis_reference: str = "reference_a"
    synthesis_extent_m: float = 900e-9
    synthesis_pixel_m: float = 1e-9
    synthesis_patch_m: float = 100e-9
    nominal_thickness_m: float = 10e-9
    feature_size_m: float = 55e-9
    gap_width_m: float = 6e-9
    edge_width_m: float = 1.5e-9
    channel_fraction: float = 0.68
    grain_size_m: float = 12e-9
    fringe_contrast: float = 0.35
    fringed_fraction: float = 0.85
    thickness_variation: float = 0.15
    carbon_signal: float = 0.06
    gold_signal_per_nm: float = 0.075

    def __post_init__(self) -> None:
        if self.morphology not in {
            "procedural",
            "synthesized",
            "reference_a",
            "reference_b",
            "reference_c",
        }:
            raise ValueError("morphology must be procedural, synthesized or reference_a/b/c")
        if self.synthesis_reference not in {"reference_a", "reference_b", "reference_c"}:
            raise ValueError("synthesis_reference must be reference_a/b/c")
        validate_synthesis(self.synthesis_extent_m, self.synthesis_pixel_m, self.synthesis_patch_m)
        if not np.isfinite(self.reference_padding_m) or self.reference_padding_m < 0:
            raise ValueError("reference_padding_m must be nonnegative and finite")
        for name in (
            "nominal_thickness_m",
            "feature_size_m",
            "gap_width_m",
            "edge_width_m",
            "grain_size_m",
            "gold_signal_per_nm",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in (
            "channel_fraction",
            "fringe_contrast",
            "fringed_fraction",
            "thickness_variation",
            "carbon_signal",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def coverage(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Smooth Au occupancy [0, 1]; carbon continues beneath the dark gaps."""
        if self.morphology == "synthesized":
            distance = synthesized_distance(
                xs,
                ys,
                seed=self.seed,
                reference=self.synthesis_reference,
                extent_m=self.synthesis_extent_m,
                pitch_m=self.synthesis_pixel_m,
                patch_m=self.synthesis_patch_m,
            )
            return _smooth(distance / self.edge_width_m + 0.5)
        if self.morphology != "procedural":
            distance = reference_distance(xs, ys, self.morphology, self.reference_padding_m)
            return _smooth(distance / self.edge_width_m + 0.5)
        x, y = xs[None, :], ys[:, None]
        scale = self.feature_size_m
        # Smooth non-periodic warping removes straight polygon sides. Its
        # field is evaluated in world coordinates, including outside the view.
        wx = x + 0.8 * scale * (_noise(x, y, scale * 0.65, self.seed + 11) - 0.5)
        wy = y + 0.8 * scale * (_noise(x, y, scale * 0.65, self.seed + 23) - 0.5)
        ix, iy, radial, edge = _cells(wx, wy, scale, self.seed)
        width = self.gap_width_m * (0.45 + 1.1 * _noise(x, y, scale * 0.4, self.seed + 37))
        # Fade out sections of a channel, connecting adjacent Au domains and
        # rounding the ends instead of leaving every polygon fully enclosed.
        continuity = _noise(x, y, scale * 0.55, self.seed + 41)
        opening = _smooth((self.channel_fraction - continuity) / 0.22)
        # Close by narrowing, not by making an entire channel translucent:
        # the latter leaves long grey seams through otherwise solid gold.
        half_width = (width + self.edge_width_m) * opening / 2 - self.edge_width_m / 2
        gap = 1 - _smooth((edge - half_width) / self.edge_width_m + 0.5)
        # A subset of cell centres carries a small isolated opening.
        hole_radius = self.gap_width_m * (0.2 + 0.45 * lattice_hash(ix, iy, 8, self.seed))
        holes = (lattice_hash(ix, iy, 9, self.seed) < 0.24) * (
            1 - _smooth((radial - hole_radius) / self.edge_width_m + 0.5)
        )
        return (1 - gap) * (1 - holes)

    def morphology_provenance(self) -> dict:
        """Identify geometry independently of optics and image noise."""
        if self.morphology == "synthesized":
            return dict(
                synthesized_field(
                    self.seed,
                    self.synthesis_reference,
                    self.synthesis_extent_m,
                    self.synthesis_pixel_m,
                    self.synthesis_patch_m,
                )[2]
            )
        if self.morphology.startswith("reference_"):
            return {
                **reference_provenance(self.morphology),
                "reference_padding_m": self.reference_padding_m,
            }
        return {"model": "procedural cells", "morphology_seed": self.seed}

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Relative scattering field on ascending, regular pixel centres (metres)."""
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        x, y = xs[None, :], ys[:, None]
        gold = self.coverage(xs, ys)
        # Rotated, overlapping scales avoid an axis-aligned checkerboard of
        # thickness values. These are height hypotheses, not detector noise.
        texture = (
            2
            * (
                0.6 * _noise(x, y, self.grain_size_m * 0.7, self.seed + 53)
                + 0.4
                * _noise(
                    (x + y) / np.sqrt(2),
                    (y - x) / np.sqrt(2),
                    self.grain_size_m * 0.31,
                    self.seed + 59,
                )
            )
            - 1
        )
        thickness_nm = self.nominal_thickness_m * 1e9 * (1 + self.thickness_variation * texture)
        signal = self.carbon_signal + gold * thickness_nm * self.gold_signal_per_nm
        if len(xs) < 2 or len(ys) < 2 or self.fringe_contrast == 0:
            return signal
        pitch = max(abs(xs[1] - xs[0]), abs(ys[1] - ys[0]))
        # Two known Au spacings, already used by AuHoleySample. The fringe
        # amplitudes/orientations are hypotheses, not measured atomic columns.
        if pitch >= 0.2355e-9 / 2:
            return signal
        ix, iy, _radial, edge = _cells(x, y, self.grain_size_m, self.seed + 101)
        angle = np.pi * lattice_hash(ix, iy, 3, self.seed)
        spacing = np.where(lattice_hash(ix, iy, 4, self.seed) < 0.7, 0.2355e-9, 0.2039e-9)
        phase = 2 * np.pi * lattice_hash(ix, iy, 5, self.seed)
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        fringe = np.cos(2 * np.pi * along / spacing + phase)
        crossed = lattice_hash(ix, iy, 6, self.seed) < 0.3
        fringe = (fringe + 0.6 * crossed * np.cos(2 * np.pi * across / spacing)) / (
            1 + 0.6 * crossed
        )
        # Smoothly remove unresolvable fringes before they alias; suppress
        # texture at grain boundaries and in grains away from a zone axis.
        resolved = _smooth((spacing / pitch - 2) / 2)
        envelope = _smooth(edge / (self.grain_size_m * 0.12))
        envelope *= lattice_hash(ix, iy, 7, self.seed) < self.fringed_fraction
        return signal + (
            gold
            * thickness_nm
            * self.gold_signal_per_nm
            * self.fringe_contrast
            * resolved
            * envelope
            * fringe
        )


__all__ = ["GoldFilm"]
