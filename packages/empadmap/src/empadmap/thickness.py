"""Thickness from the electrons a specimen scatters past the detector's edge.

For a known composition the fraction lost gives t = -ln(kept / vacuum) x the mean free path for
elastic scattering beyond the edge. Only the largest circle about the disc that the detector holds
is counted, which makes the edge one angle.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .data import Disc, components, edge_radius, find_disc, polar, summed, wavelength_a

BOHR_A = 0.529177
ELECTRON_REST_KEV = 510.999
AVOGADRO_PER_A3_CM3 = 0.602214076  # 1/mol x cm^3/A^3
#: f(Z, g^2): the electron scattering factor in angstrom, g = 2 sin(theta / 2) / wavelength in 1/A.
Factor = Callable[[int, np.ndarray], np.ndarray]


def screened_rutherford(z: int, g2: np.ndarray) -> np.ndarray:
    """The Wentzel scattering factor: a nucleus screened over the Thomas-Fermi radius."""
    radius = 0.885 * BOHR_A * z ** (-1 / 3)
    return 2 * z / BOHR_A / (4 * np.pi**2 * g2 + radius**-2)


def tabulated(parameters: Mapping[int, tuple[list[float], list[float]]]) -> Factor:
    """Factors from a table of (a, b) per element: f = sum a (2 + b g^2) / (1 + b g^2)^2.

    This is the form of Lobato and Van Dyck, Acta Cryst. A70, 636 (2014), whose Table gives a and b.
    """
    def factor(z: int, g2: np.ndarray) -> np.ndarray:
        if z not in parameters:
            raise ValueError(f"the table of scattering factors has no element {z}")
        return sum(a * (2 + b * g2) / (1 + b * g2) ** 2
                   for a, b in zip(*parameters[z], strict=True))

    return factor


def mean_free_path_nm(atoms: Mapping[int, float], molar_mass: float, density_g_cm3: float,
                      edge_mrad: float, kv: float, factor: Factor = screened_rutherford) -> float:
    """The mean free path, nm, for elastic scattering beyond ``edge_mrad``.

    ``atoms`` is atomic number -> atoms per formula unit, ``molar_mass`` that unit's, in g/mol.
    """
    angle = np.linspace(edge_mrad * 1e-3, 0.5, 20000)
    g2 = (2 * np.sin(angle / 2) / wavelength_a(kv)) ** 2
    gamma = 1 + kv / ELECTRON_REST_KEV
    units = density_g_cm3 / molar_mass * AVOGADRO_PER_A3_CM3
    per_a = units * sum(n * np.trapezoid((gamma * factor(z, g2)) ** 2 * 2 * np.pi * np.sin(angle),
                                         angle) for z, n in atoms.items())
    return float(0.1 / per_a)


@dataclass(frozen=True)
class ThicknessMap:
    """Counts kept over the vacuum's and the thickness it means, not a number where black."""

    transmission: np.ndarray
    thickness_nm: np.ndarray
    vacuum: float
    edge_mrad: float
    mean_free_path_nm: float
    disc: Disc


def thickness_map(data: np.ndarray, mrad_per_px: float, path_nm: Callable[[float], float],
                  vacuum: tuple[slice, slice] | None = None) -> ThicknessMap:
    """Thickness at every scan position; ``path_nm`` gives the mean free path for an edge in mrad.

    ``vacuum`` is the part of the scan (rows, columns) that sees no specimen. Without it the median
    of the brightest 3 % is taken, which needs vacuum in the field and reads it about 2.2 standard
    deviations of a frame's counts too high.
    """
    disc = find_disc(summed(data))
    edge_px = edge_radius(data.shape[2:], disc)
    circle = polar(data.shape[2:], disc.y, disc.x)[0] <= edge_px
    kept = np.array([np.asarray(row, dtype=float)[:, circle].sum(1) for row in data])
    lit = kept > 0.05 * np.percentile(kept, 99)
    if vacuum is None:
        level = float(np.median(kept[lit & (kept >= np.percentile(kept[lit], 97))]))
    else:
        level = float(kept[vacuum].mean()) if kept[vacuum].size else 0.0
    if level <= 0:
        raise ValueError("the vacuum region holds no counts")
    transmission = np.where(lit, kept / level, np.nan)
    edge = edge_px * mrad_per_px
    path = path_nm(edge)
    return ThicknessMap(transmission, -np.log(np.clip(transmission, 1e-3, None)) * path, level,
                        edge, path, disc)


def thin_patches(found: ThicknessMap, thin_nm: float, min_positions: int = 3) -> list[dict]:
    """Connected places between a quarter of ``thin_nm`` and ``thin_nm``, the largest first."""
    t = found.thickness_nm
    with np.errstate(invalid="ignore"):
        mask = (t > 0.25 * thin_nm) & (t <= thin_nm)
    patches = [{"row": float(c[:, 0].mean()), "col": float(c[:, 1].mean()), "positions": len(c),
                "thickness_nm": float(np.median(t[c[:, 0], c[:, 1]]))}
               for c in components(mask) if len(c) >= min_positions]
    return sorted(patches, key=lambda p: -p["positions"])
