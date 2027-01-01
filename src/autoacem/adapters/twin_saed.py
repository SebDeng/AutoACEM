"""A 3D crystal's selected-area pattern, by Bloch waves (DESIGN §3.29, "SAED of a 3D crystal").

This module works out what a crystal under the selected-area aperture sends to the camera, for any
crystal down any zone the twin has Bloch tables for (DESIGN §3.40): its zone's net of spots, where
an amorphous model would show a halo.

**Each place under the aperture is its own crystal.** The aperture selects a disc of the
specimen, sampled on the camera transaction's grid (``twin_tem_camera``). At each sample the
crystal has its own thickness and its own turn: the stage's true tilt plus the lamella's bend
there, the same off-zone direction the bend contours and the FluCam look read
(``LamellaHalfGrid.saed_crystal``). The parallel beam enters along the optical axis, tilted by
the beam tilt, so in the crystal's axes it points along a direction of its own at each place.

**The beams** are the Bloch waves' for that direction and thickness (``bloch.solve`` and
``bloch.beams``): ``|phi_g|^2`` is the share of the beam in reflection ``g``, the direct beam
among them, put where ``k + g`` leaves (the stage frame's angles, then the pattern geometry the
2D layers use). So the spots have their dynamical intensities: a reflection the structure
factor forbids still fills by double diffraction (silicon's 002 down [110], through 1-11 and
-111), because every point of the crystal's lattice can be a beam (``solve``'s ``floor``), and
SrTiO3's weak 100 is fed by its strong 110 and 0-10. A bent crystal under the aperture is many
orientations, and its spots are their sum.

**What leaves the beams.** The Bloch waves' absorption is thermal diffuse scattering: it goes
to wide angles as the Einstein model scatters it (``kikuchi.diffuse_per_a``, the crystal's own
atoms and Debye-Waller factors), and where the crystal is thick enough the Kikuchi table about
its zone draws its bands into it (``kikuchi.Master.sample``, the table the FluCam look reads),
blurred by how much the crystal turns across the aperture; the first SAED of a crystal whose
table is not kept yet has no bands (``_crystal``). Electrons that lose energy in the crystal are
still diffracted: an unfiltered pattern keeps them in the spots, each spread by a halo of the
losses' characteristic angle (``tem_optics.Spots``). How many lose energy and how wide the halo
is follow the log-ratio rule of EELS thickness measurement, the crystal's mean loss of a few
tens of eV to its valence electrons (``energy_loss``), not Lenz's atomic model, whose angle is
ten times wider. The Pt cap and anything else amorphous stays as ``tem_optics`` draws it, with
Lenz's halo.

**Cost.** Places are grouped by their direction in the crystal, binned to
``DIRECTION_STEP``, and their thickness, to ``THICKNESS_STEP_A``; each group's beams are kept
(by crystal, beam energy, direction bin and thickness bin), so a second pattern of the same area
solves nothing. The first pattern of an area costs about a thousand directions (about 4 s on a
laptop for SrTiO3 with 150 beams), and the crystal's potential about a second once. A shell of
reflections that rank alike is kept whole, so a crystal exactly on its zone keeps the zone's
symmetry.

**What it is not.** Each place diffracts on its own: the column of crystal under one sample is
a perfect slab with its surface normal to the zone, and neighbours do not interfere. The spots
of one reflection are summed as intensities over the area, so a bent crystal's spot does not
split, and beams that leave the same way (a reflection and one of a higher Laue zone over it)
add as intensities, not amplitudes. Thermal diffuse scattering is single, and the electrons it
sends are not diffracted again. The illumination's convergence widens every spot
(``TwinTemOpticsConfig``'s ``illumination_semi_angle_rad``) but is not solved for. The deposit
on the crystal scatters the beam on its way, but not each diffracted beam into a halo of its own.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from autoacem_optics.wave import bloch, kikuchi, tables

from . import tem_optics, twin_kikuchi

#: Beams a direction, at least (whole shells: ``bloch.solve``'s ``whole_shells``), chosen out to
#: this far, 1/Å: past it a spot is far weaker than the diffuse scattering under it at the
#: camera lengths SAED is taken at. 150 is where SrTiO3's weak {100}, nearly all double
#: diffraction, has converged: on the trial window (SA 40, 300 kV, on zone), summed over the
#: area, 100/110 is 0.027 at 64 beams and 0.051, 0.050, 0.050 at 150, 200, 250; 200/110 is
#: 0.57 and 0.64, 0.64, 0.64; the share in the spots 0.627 and 0.592, 0.585, 0.586. Silicon's
#: 002/111 down [110] was converged at 64 already (0.845, 0.881, 0.874 at 50 nm for 64, 150,
#: 250). A first pattern costs 2.1 s at 64 beams, 5.4 s at 150, 8.9 s at 200.
N_BEAMS = 150
G_MAX = 1.8
#: A reflection absent only by its structure factor is a candidate beam as strong, for the
#: choosing, as this share of the crystal's strongest reflection. Between 0.02 and 0.1 silicon's
#: 002 down [110] comes out the same within 2 % at every thickness up to 100 nm (150 beams).
FLOOR_SHARE = 0.05
#: Directions are grouped this finely (gnomonic, so radians about the zone): a 140 nm crystal's
#: spot at 1.4 1/Å changes on 0.5 mrad. Thicknesses this finely, Å.
DIRECTION_STEP = 5e-4
THICKNESS_STEP_A = 20.0
#: The beams kept, by crystal, energy, direction and thickness bin: about a kilobyte each.
_CACHE_MAX = 40_000
_POTENTIALS_MAX = 4
#: The diffuse scattering's distribution is tabled out to this angle over the wavelength, 1/Å
#: (where ``tem_optics`` cuts its cross-sections).
_TDS_Q_MAX = 12.0
#: The mean energy loss of Malis, Cheng & Egerton (1988): 7.6 Z_eff^0.36 eV (``energy_loss``).
_MALIS_EV = 7.6
_MALIS_EXPONENT = 0.36
_REST_ENERGY_EV = 510_998.95
#: Where ``tem_optics.saed_pattern`` rolls each spot's inelastic halo off, radians: the losses
#: counted are those within it.
_HALO_CUT_RAD = 10e-3


class Slab(Protocol):
    """What a sample says of its crystal over the selected area (``twin_lamella.CrystalSlab``)."""

    key: str
    table: str
    first_axis: tuple[float, float]


@dataclass(frozen=True)
class CrystalPattern:
    """What the crystal under the aperture sends: its beams, the share of the beam it spreads
    over each camera pixel, and a record for the frame."""

    spots: tem_optics.Spots
    diffuse: np.ndarray
    record: dict[str, Any]


_BEAMS: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_POTENTIALS: OrderedDict[tuple, tuple[bloch.Potential, float]] = OrderedDict()
_TDS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_STATS = {"hits": 0, "misses": 0, "directions_solved": 0}


def cache_info() -> dict[str, int]:
    """How the beams' cache has done: hits, misses, directions solved, entries kept."""
    return {**_STATS, "size": len(_BEAMS)}


def clear_cache() -> None:
    """Forget every kept beam, potential and diffuse table."""
    _BEAMS.clear()
    _POTENTIALS.clear()
    _TDS.clear()
    for key in _STATS:
        _STATS[key] = 0


def _cell_key(cell: bloch.Cell) -> str:
    text = json.dumps(bloch.describe(cell), sort_keys=True, default=float)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _potential(cell: bloch.Cell, key: str, ht_v: float) -> tuple[bloch.Potential, float]:
    """The crystal's potential at ``ht_v`` and the floor its beams are chosen with."""
    name = (key, round(float(ht_v), 3))
    hit = _POTENTIALS.get(name)
    if hit is not None:
        _POTENTIALS.move_to_end(name)
        return hit
    pot = bloch.potential(cell, ht_v, G_MAX)
    _, _, strength = pot.candidates
    made = (pot, FLOOR_SHARE * float(strength.max()))
    _POTENTIALS[name] = made
    if len(_POTENTIALS) > _POTENTIALS_MAX:
        _POTENTIALS.popitem(last=False)
    return made


def beams(
    cell: bloch.Cell, ht_v: float, bins: np.ndarray, *, key: str | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each bin's beams, ``(hkl (N, 3), intensity (N,))``: ``bins`` are ``(ix, iy, it)``, the
    direction ``(ix, iy) * DIRECTION_STEP`` gnomonic in the crystal's axes and the thickness
    ``it * THICKNESS_STEP_A``. Kept, and solved only for directions not kept yet."""
    key = key or _cell_key(cell)
    energy = round(float(ht_v), 3)
    bins = np.asarray(bins, dtype=np.int64).reshape(-1, 3)
    out: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(bins)
    missing: list[int] = []
    for i, b in enumerate(bins):
        hit = _BEAMS.get((key, energy, int(b[0]), int(b[1]), int(b[2])))
        if hit is None:
            missing.append(i)
        else:
            out[i] = hit
    _STATS["hits"] += len(bins) - len(missing)
    _STATS["misses"] += len(missing)
    if missing:
        pot, floor = _potential(cell, key, ht_v)
        wanted = bins[missing]
        directions, which = np.unique(wanted[:, :2], axis=0, return_inverse=True)
        which = np.asarray(which).reshape(-1)
        unit = np.column_stack([directions * DIRECTION_STEP, np.ones(len(directions))])
        waves = bloch.solve(pot, unit, N_BEAMS, floor=floor, whole_shells=True)
        _STATS["directions_solved"] += len(directions)
        thickness = wanted[:, 2].astype(np.float64) * THICKNESS_STEP_A
        for start in range(0, len(missing), 256):
            sl = slice(start, start + 256)
            d = which[sl]
            rate = 2j * math.pi * waves.gamma[d] - 2.0 * math.pi * waves.q[d]
            amplitude = np.einsum(
                "pgj,pj->pg", waves.c[d], waves.excitation[d] * np.exp(rate * thickness[sl, None])
            )
            intensity = (np.abs(amplitude) ** 2).astype(np.float32)
            for j, i in enumerate(missing[sl]):
                made = (waves.hkl[d[j]].astype(np.int16), intensity[j])
                b = bins[i]
                _BEAMS[(key, energy, int(b[0]), int(b[1]), int(b[2]))] = made
                out[i] = made
        while len(_BEAMS) > _CACHE_MAX:
            _BEAMS.popitem(last=False)
    return out  # type: ignore[return-value]


def axes(off_a: np.ndarray, off_b: np.ndarray, first: tuple[float, float]) -> np.ndarray:
    """The crystal's axes in the lab, ``(..., 3, 3)``, rows its ``x``, ``y`` and zone: the zone
    ``off_a`` and ``off_b`` radians off the beam the way alpha and beta tilt, its first axis
    across the beam along ``first`` (beta's way, alpha's way).

    The frame is the FluCam look's (``twin_kikuchi._frame``), which the bend contours and
    ``LamellaHalfGrid.beam_in_crystal`` share: ``x`` beta's way, ``y`` alpha's way, and a
    positive ``off_a`` puts the zone at ``+y``. It is not ``tem_optics.tilt_matrix``'s, which
    the 2D layers' patterns use: that turns a specimen-fixed axis to ``-y`` for a positive
    alpha. So a 3D crystal's off-zone pattern, and the beam tilt that brings it back to its
    zone, are mirrored in ``y`` against a tilted 2D layer's. No record fixes either sign on the
    camera (``config.py``'s ``diffraction_rotation_rad`` is marked unknown, and DESIGN §3.40
    leaves the sign between the scan's frame and the camera's unmeasured), so both are
    conventions until one is measured (DESIGN §3.29)."""
    off_a, off_b = np.broadcast_arrays(np.asarray(off_a, float), np.asarray(off_b, float))
    zone = np.stack([np.tan(off_b), np.tan(off_a), np.ones(off_a.shape)], axis=-1)
    zone /= np.linalg.norm(zone, axis=-1, keepdims=True)
    f = np.array([first[0], first[1], 0.0])
    x = f - (zone @ f)[..., None] * zone
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    y = np.cross(zone, x)
    return np.stack([x, y, zone], axis=-2)


def energy_loss(cell: bloch.Cell, ht_v: float) -> tuple[float, float]:
    """The crystal's inelastic mean free path (Å), for losses within the halo's cut, and the
    characteristic angle of its inelastic halo (radians).

    By the rule the log-ratio thickness measurement uses (Malis, Cheng & Egerton, J. Electron
    Microsc. Tech. 8, 193 (1988); Egerton, Electron Energy-Loss Spectroscopy in the Electron
    Microscope, 3rd ed. (2011), ch. 5): a mean loss ``E_m = 7.6 Z_eff^0.36`` eV, with
    ``Z_eff = sum f Z^1.3 / sum f Z^0.3`` over the atoms' fractions ``f``; the losses spread as
    a Lorentzian of characteristic angle ``E_m / (gamma m0 v^2)`` (Egerton, ch. 3); and the mean
    free path for losses within ``beta`` is ``106 F E0 / (E_m ln(2 beta E0 / E_m))`` nm, with
    ``E0`` in keV, ``beta`` in mrad, ``E_m`` in eV and ``F = (1 + E0/1022) / (1 + E0/511)^2``.

    Most of what a solid's electrons lose goes to its valence electrons and plasmons, tens of
    eV, so the halo is narrow: SrTiO3 at 300 kV has ``E_m`` 22 eV, 0.045 mrad and 132 nm.
    Lenz's atomic model, which ``tem_optics`` keeps for amorphous phases, gives the same crystal
    0.51 mrad (its 13.5 Z eV is the mean ionisation energy, not the mean loss) and 61 nm.
    """
    z = np.array([s.z for s in cell.sites], dtype=np.float64)
    f = np.array([s.occ for s in cell.sites], dtype=np.float64)
    f = f / f.sum()
    z_eff = float((f * z**1.3).sum() / (f * z**0.3).sum())
    e_m = _MALIS_EV * z_eff**_MALIS_EXPONENT
    e0_kev = float(ht_v) / 1e3
    gamma = 1.0 + float(ht_v) / _REST_ENERGY_EV
    angle = e_m / (gamma * (1.0 - 1.0 / gamma**2) * _REST_ENERGY_EV)
    f_rel = (1.0 + e0_kev / 1022.0) / (1.0 + e0_kev / 511.0) ** 2
    beta_mrad = _HALO_CUT_RAD * 1e3
    path_nm = 106.0 * f_rel * e0_kev / (e_m * math.log(2.0 * beta_mrad * e0_kev / e_m))
    return path_nm * 10.0, angle


def _tds_profile(cell: bloch.Cell, key: str, ht_v: float, cone_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """The thermal diffuse scattering's distribution per steradian, normalised to one over all
    angles: ``(theta, density)``."""
    name = (key, round(float(ht_v), 3), round(float(cone_rad), 9))
    hit = _TDS.get(name)
    if hit is not None:
        return hit
    lam = tem_optics.wavelength(ht_v)
    atoms = [(s.z, s.occ / cell.volume_a3, s.b_a2) for s in cell.sites]
    grid = np.geomspace(1e-6, _TDS_Q_MAX * lam, 1500)
    density = kikuchi.diffuse_per_a(atoms, ht_v, grid, cone_rad)
    integrand = density * 2.0 * math.pi * grid * grid  # p 2 pi theta d theta in d ln theta
    norm = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(grid))))
    made = (np.concatenate([[0.0], grid]), np.concatenate([[density[0]], density]) / max(norm, 1e-300))
    _TDS[name] = made
    return made


def _camera_angles(geometry: tem_optics.PatternGeometry) -> np.ndarray:
    """Each camera pixel's angle from the direct beam in the stage frame, ``(2, rows, cols)``:
    the inverse of ``PatternGeometry.to_pixels``."""
    rows, cols = geometry.shape
    m = np.array(geometry.matrix, dtype=np.float64)
    c, s = math.cos(geometry.rotation_rad), math.sin(geometry.rotation_rad)
    back = np.linalg.inv(np.array([[c, -s], [s, c]]) @ m)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    u = (xx + 0.5 - geometry.center_px[0]) * geometry.pixel_rad
    v = (yy + 0.5 - geometry.center_px[1]) * geometry.pixel_rad
    return np.stack([back[0, 0] * u + back[0, 1] * v, back[1, 0] * u + back[1, 1] * v])


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    return float((values * weights).sum() / total) if total > 0.0 else 0.0


def pattern(
    slab: Slab,
    base: np.ndarray,
    thickness_a: np.ndarray,
    off_a: np.ndarray,
    off_b: np.ndarray,
    geometry: tem_optics.PatternGeometry,
    *,
    ht_v: float,
    tau: tuple[float, float],
    illumination_rad: float,
) -> CrystalPattern:
    """What the crystal under the aperture sends to the camera.

    The arrays are over the selected area's samples, any shape alike: ``base`` the share of the
    incident beam each sample sends into the crystal (its share of the area, what the metal
    lets by, what the other phases leave unscattered), ``thickness_a`` the crystal along the
    beam (Å), and the turn off the zone (radians, alpha's way and beta's way). ``tau`` is the
    beam tilt in the stage frame (radians).
    """
    cell, master = _crystal(slab.table, ht_v)
    key = _cell_key(cell)
    base = np.asarray(base, dtype=np.float64).ravel()
    t_a = np.asarray(thickness_a, dtype=np.float64).ravel()
    a = np.asarray(off_a, dtype=np.float64).ravel()
    b = np.asarray(off_b, dtype=np.float64).ravel()
    keep = (base > 0.0) & (t_a > 0.0)
    base, t_a, a, b = base[keep], t_a[keep], a[keep], b[keep]
    path_a, halo_rad = energy_loss(cell, ht_v)
    # Electrons that lose energy are diffracted all the same: they stay in the spots, blurred
    # by the losses' halo (``tem_optics.Spots``), and the Bloch waves carry the whole beam.
    elastic = base
    lost = float((base * -np.expm1(-t_a / path_a)).sum())
    inelastic_share = lost / float(base.sum()) if base.sum() > 0.0 else 0.0

    k_lab = np.array([tau[0], tau[1], 1.0])
    k_lab /= np.linalg.norm(k_lab)
    turn = axes(a, b, slab.first_axis)
    incident = turn @ k_lab  # the beam in the crystal's axes, each place
    ix = np.rint(incident[:, 0] / incident[:, 2] / DIRECTION_STEP).astype(np.int64)
    iy = np.rint(incident[:, 1] / incident[:, 2] / DIRECTION_STEP).astype(np.int64)
    it = np.rint(t_a / THICKNESS_STEP_A).astype(np.int64)
    groups, inverse = np.unique(np.column_stack([ix, iy, it]), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    weight = np.bincount(inverse, elastic, len(groups))
    alive = weight > 0.0
    mean_a = np.bincount(inverse, elastic * a, len(groups))[alive] / weight[alive]
    mean_b = np.bincount(inverse, elastic * b, len(groups))[alive] / weight[alive]
    groups, weight = groups[alive], weight[alive]
    found = beams(cell, ht_v, groups, key=key) if len(groups) else []

    absorbed = 0.0
    hkl_all: list[np.ndarray] = []
    theta_all: list[np.ndarray] = []
    w_all: list[np.ndarray] = []
    if found:
        k0 = 1.0 / tem_optics.wavelength(ht_v)
        turn_g = axes(mean_a, mean_b, slab.first_axis)
        # Whole shells give each solve's batch its own number of beams: pad with 000 at no
        # intensity, which the merge drops.
        n = max(len(i) for _, i in found)
        hkl = np.zeros((len(found), n, 3), dtype=np.int64)  # (G, N, 3)
        intensity = np.zeros((len(found), n))  # (G, N)
        for j, (h, i) in enumerate(found):
            hkl[j, : len(i)] = h
            intensity[j, : len(i)] = i
        leaving = k0 * (turn_g @ k_lab)[:, None, :] + cell.g(hkl)
        lab = np.einsum("gni,gij->gnj", leaving, turn_g)
        theta = lab[..., :2] / lab[..., 2:3] - k_lab[:2] / k_lab[2]
        absorbed = float((weight * np.clip(1.0 - intensity.sum(axis=1), 0.0, 1.0)).sum())
        hkl_all.append(hkl.reshape(-1, 3))
        theta_all.append(theta.reshape(-1, 2))
        w_all.append((weight[:, None] * intensity).reshape(-1))
    spots, reflections = _merge(hkl_all, theta_all, w_all)
    spots = tem_optics.Spots(
        spots.theta, spots.weight, spots.spread_rad,
        inelastic_share=inelastic_share,
        inelastic_angle_rad=halo_rad,
    )  # fmt: skip

    # Where the diffuse scattering and its bands come from: the absorbed share's places.
    tds_w = np.zeros(len(a))
    if found:
        lost = np.clip(1.0 - intensity.sum(axis=1), 0.0, 1.0)
        per_group = np.zeros(len(alive))
        per_group[np.flatnonzero(alive)] = lost
        tds_w = elastic * per_group[inverse]
    if tds_w.sum() <= 0.0:
        tds_w = elastic
    centre = (_weighted_mean(a, tds_w), _weighted_mean(b, tds_w))
    spread = math.sqrt(max(
        _weighted_mean((a - centre[0]) ** 2 + (b - centre[1]) ** 2, tds_w) / 2.0, 0.0))  # fmt: skip
    t_mean = _weighted_mean(t_a, tds_w)

    angles = _camera_angles(geometry)
    radius = np.hypot(angles[0], angles[1])
    area = geometry.pixel_rad**2
    grid, density = _tds_profile(cell, key, ht_v, illumination_rad)
    diffuse = absorbed * np.interp(radius, grid, density, right=0.0) * area
    bands = "none"
    if master is None:
        bands = "none: the Kikuchi table is not kept yet, and an SAED does not compute one"
    elif absorbed > 0.0:
        if abs(float(master.about["ht_v"]) - float(ht_v)) > 1.0:
            bands = f"none: the Kikuchi table is for {master.about['ht_v'] / 1e3:.0f} kV"
        else:
            lab_dir = np.stack([angles[0] + k_lab[0] / k_lab[2], angles[1] + k_lab[1] / k_lab[2],
                                np.ones(radius.shape)])  # fmt: skip
            frame = axes(np.array(centre[0]), np.array(centre[1]), slab.first_axis)
            v = np.einsum("ij,jrc->irc", frame, lab_dir)
            relief = master.sample(v[0] / v[2], v[1] / v[2], t_mean) - 1.0
            relief = tem_optics.gaussian_blur(relief, spread / geometry.pixel_rad)
            diffuse = diffuse * (1.0 + relief)
            bands = "computed: the Kikuchi table of the crystal, blurred by its turn across the area"

    record = {
        "model": "saed_crystals: Bloch waves at each place's turn and thickness",
        "table": slab.table,
        "beams": N_BEAMS,
        "groups": len(groups),
        "in_beams": float(spots.weight.sum()),
        "thermal_diffuse": absorbed,
        "inelastic_share": inelastic_share,
        "inelastic_angle_mrad": halo_rad * 1e3,
        "off_zone_mrad": (centre[0] * 1e3, centre[1] * 1e3),
        "turn_spread_mrad": spread * 1e3,
        "thickness_nm": t_mean / 10.0,
        "kikuchi": bands,
        "strongest": reflections,
    }
    return CrystalPattern(spots, diffuse, record)


def _merge(
    hkl: list[np.ndarray], theta: list[np.ndarray], weight: list[np.ndarray]
) -> tuple[tem_optics.Spots, list[dict[str, Any]]]:
    """One spot per reflection: its weights summed over the area, its place their mean, and
    how far the place wanders its spread. And the strongest few, for the record."""
    if not hkl:
        empty = np.zeros((0, 2))
        return tem_optics.Spots(empty, np.zeros(0), np.zeros(0)), []
    h, t, w = np.concatenate(hkl), np.concatenate(theta), np.concatenate(weight)
    live = w > 0.0
    h, t, w = h[live], t[live], w[live]
    unique, inverse = np.unique(h, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    total = np.bincount(inverse, w, len(unique))
    mean = np.stack([np.bincount(inverse, w * t[:, i], len(unique)) for i in (0, 1)], axis=1)
    mean /= total[:, None]
    wander = ((t - mean[inverse]) ** 2).sum(axis=1)
    spread = np.sqrt(np.clip(np.bincount(inverse, w * wander, len(unique)) / total / 2.0, 0.0, None))
    order = np.argsort(total)[::-1][:12]
    top = [{"hkl": [int(v) for v in unique[i]], "share": float(total[i])} for i in order]
    return tem_optics.Spots(mean, total, spread), top


def _crystal(table: str, ht_v: float) -> tuple[bloch.Cell, kikuchi.Master | None]:
    """The crystal a lamella's table names, and its Kikuchi table if one is kept.

    A file (``*.npz``, shipped or a path) is read, which is cheap, and the crystal is the one
    it was computed for. A crystal down a zone (``Si [110]``) is that crystal turned to the
    zone (``tables.oriented``, as the tables turn it), and its Kikuchi table is read only if it
    is kept already: an SAED never computes one. That is 16 minutes for silicon [110] and 31
    for GaN on a laptop (DESIGN §3.40), which the crystal's first FluCam look spends; until
    then its pattern has no bands.
    """
    if table.endswith(".npz"):
        master = twin_kikuchi.master_of(table, ht_v)
        return kikuchi.cell_of(master), master
    crystal, zone = tables.parse_spec(table)
    cell = tables.oriented(crystal, zone)
    try:
        return cell, tables.resolve("kikuchi", table, ht_v, compute=False)
    except FileNotFoundError:
        return cell, None


__all__ = [
    "DIRECTION_STEP",
    "FLOOR_SHARE",
    "G_MAX",
    "N_BEAMS",
    "THICKNESS_STEP_A",
    "CrystalPattern",
    "Slab",
    "axes",
    "beams",
    "cache_info",
    "clear_cache",
    "energy_loss",
    "pattern",
]
