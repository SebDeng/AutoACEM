"""How the half grid's lamellae bend, and the lattice tilt their bend contours follow.

A thinned FIB lamella bends under the stresses milling and mounting leave in it: the
amorphous damage layers on its faces, the Pt/C cap, the weld to the post (gravity is
negligible: :func:`.mechanics.cantilever_gravity_deflection`); its bend contours follow
from that bending, so they are computed, not painted. This module is the
half grid's side of that chain:

1. **The plate** (:func:`build_problem`). Per lamella, a lamella-local grid in its (u, v)
   frame (u out of the post, v along the flank: right-handed, so the plate's +z is the
   beam direction), its pixel chosen from the lamella's size so the grid holds at most
   ``bend_grid_px`` pixels along its long side and half that across (about 96 x 120 to
   96 x 192 for 8-16 x 5-10 um lamellae at the default 192: 60-100 nm cells,
   30 ms median per solve against 14 ms at 128 and 61 ms at 256, the windows' tilt and
   its gradient within 5% across the three, 24 SrTiO3 lamellae; 192 keeps a margin for steep
   buckled windows). Each cell is classified into the lamella's regions (frame, window, ramp, cap,
   the cap thinned over a window) at its centre, and holds that region's TOTAL thickness (damage
   layers included, curtains damped by the cell's box transfer). The weld is the clamp: the overlap
   onto the post (u <= 0) within the weld pad's extent along the flank.
2. **The loads** (the world draws them per lamella from its spec; every default and
   prior is in ``FibHalfGridSpec`` and the presets):

   - damage layers on both faces: the lamella's ``damage_nm`` per face, made
     asymmetric by ``damage_asymmetry`` (front d (1 + a), back d (1 - a): the total,
     and so the rendered Ga and amorphous host, stays 2 d), stress ``damage_stress_mpa``
     made asymmetric by ``damage_stress_asymmetry`` likewise;
   - the Pt/C cap as a :class:`.mechanics.Deposit` through the lamella's thickness with
     a lever near 0 (``cap_lever_fraction`` of the local thickness, either sign; the
     mechanics notes: never the face-layer lever), stress ``cap_stress_mpa``; its
     in-plane force as ``prestress_pa`` along the cap, from a plane-sections estimate
     (:func:`cap_prestress`: the cap's misfit balanced by a uniform strain and an
     in-plane bending of the section within ``cap_force_depth_fraction`` of the cap's
     length of it, tapered over a cap width at the lamella's free ends; the mechanics
     module's follow-up, a plane-stress solve, would replace it);
   - the weld pad on one face (or both, which cancel) as a face Deposit, stress
     ``weld_stress_mpa``;
   - a uniform in-plane ``prestress_mpa`` through the clamp;
   - a smooth random front-minus-back mismatch (``mismatch_rms_n_per_m``,
     ``mismatch_length_um``; non-uniform milling), drawn on a lattice fixed in physical
     units (``mechanics.smooth_random_field``), so ``bend_grid_px`` resolves it and never
     redraws it (below buckling the window tilt changed by a relative 0.44 between grids
     192 and 320 when it was drawn per grid, 0.04 now);
   - a mid-plane offset of the thinned regions, ``midplane_offset_fraction`` of
     (t_frame - t) / 2, either sign (thinning more from one face);
   - ``bend_buckling_modes`` buckling modes (0: pure bending).

3. **Solve once, cache** (:func:`bend_state`): :func:`.mechanics.solve_plate` on that
   grid, cached on (world seed, the world's hash ``tag``, lamella index, the spec's
   mechanical fields and ``diffraction_regions``, over which the tilt range and bound are
   taken), so every view of the lamella, and every world object built with the same seed,
   tag and spec, reuses it (``cache_info()`` counts solves and hits; a lock guards the cache for
   loader threads). It is solved lazily (:class:`TiltField`): only when imaging first
   asks for a tilt, so a view that never does (STEM with its deltas off, or a view
   coarser than ``diffraction_max_pixel_nm``, which gets no patch) costs no solve. The
   field holds :class:`BendInputs` (seed, spec, key, region thickness, tag), not the world,
   and a pickled field leaves its solution behind. Beyond the model: a solution that
   leaves small deflection (``info["small_deflection"]`` False: its Gaussian sagitta
   reaches the plate's thickness) is flagged, and one whose lattice tilt exceeds
   ``bend_max_tilt_deg`` anywhere that shows contours (a 10-30 nm window far past
   buckling reaches tens of degrees in a linear, small-slope theory) is downgraded:
   its tilt field scaled to that amplitude (``info["tilt_scale"]`` < 1), shape kept.
   The flags live in the solution (``FibHalfGrid.bending(i).info``), not on the
   labels: putting them there would solve every lamella every view shows.
4. **The tilt in a view** (:func:`view_tilts`): bilinear on the lamella grid (extended
   two cells past the plate, so a pixel at an edge reads its edge's tilt), converted to
   the diffraction convention (the lattice normal turning towards +u is -dw/du, with w
   along the beam: ``diffraction`` integration note 3) and rotated into the view frame
   with the view's rotation and mirror, as :func:`.diffraction.orientation_in_view`
   does for the orientation. A view pixel spanning more tilt than
   ``diffraction_sample_mrad`` is sub-sampled (k x k points, k <= 4), so a contour
   narrower than a pixel is area-averaged, not point-sampled; k is each pixel's own
   (:func:`pixel_samples`: the largest tilt gradient of the cells the pixel covers,
   ``BendState.grad_cell``), so flat pixels of a steep lamella pay for no samples.
5. **The crystal** (:func:`lamella_orientation`): the lamella's phase links to a
   ``crystals.CRYSTALS`` entry (``materials.CRYSTAL_KEY``; amorphous phases and
   MAPbI3 have none, and no contours); its zone ``crystal_zone_uvw`` lies along the
   beam, misoriented by ``crystal_misorientation_deg`` about a random in-plane axis,
   with the crystal's reference direction (100 for a cubic crystal on [001]) at
   ``crystal_inplane_deg`` from the slab's depth axis (the original surface normal).

Units: metres and radians, nm for thickness where the world uses nm.

API: :class:`BendInputs`, :class:`BendProblem`, :class:`BendState`, :class:`TiltField`,
:func:`build_problem`, :func:`cap_prestress`, :func:`bend_state`, :func:`view_tilts`,
:func:`sub_samples`, :func:`pixel_samples`, :func:`pixel_gradient`,
:func:`lamella_orientation`, :func:`crystal_of`, :func:`contour_regions`,
:func:`mechanical_key`, :func:`cache_info`, :func:`clear_cache`.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import diffraction
from ..contours import MAX_SAMPLES_PER_PIXEL
from ..crystals import CRYSTALS
from ..materials import CRYSTAL_KEY
from ..mechanics import PLATE_MATERIALS, Deposit, LamellaLoads, PlateMaterial, solve_plate

#: Region codes of the lamella grid.
OUTSIDE, FRAME, WINDOW, RAMP, CAP, CAP_WINDOW = -1, 0, 1, 2, 3, 4
KIND_CODES = {"frame": FRAME, "window": WINDOW, "ramp": RAMP, "ibid": CAP, "ebid": CAP,
              "cap_window": CAP_WINDOW}  # fmt: skip
#: Cells the tilt field is extended by past the plate (bilinear reads at edges).
_DILATE = 2
#: Most sub-samples per pixel side (k x k at most ``contours.MAX_SAMPLES_PER_PIXEL``).
_MAX_SUB = math.isqrt(MAX_SAMPLES_PER_PIXEL)
#: Cached solutions kept (least recently used dropped).
_CACHE_MAX = 32
#: Spec fields that do not change a lamella's mechanics (left out of the cache key) ...
_NOT_MECHANICAL = ("diffraction_", "crystal_", "placement_")
#: ... except these, which change what a solution holds (the regions its tilt range,
#: gradient and bound are taken over).
_KEY_EXTRA = ("diffraction_regions",)

_CACHE: OrderedDict[tuple[Any, ...], BendState] = OrderedDict()
_STATS = {"solves": 0, "hits": 0}
#: Guards the cache's lookups and inserts (a free-threaded interpreter, loader threads);
#: two threads missing one key may both solve it (the same result: deterministic).
_LOCK = threading.Lock()


@dataclass(frozen=True, eq=False)
class BendProblem:
    """The plate problem of one lamella (module docstring, steps 1-2), on its grid.

    ``u0`` / ``v0`` is the grid's corner in the lamella's (u, v) frame (m), ``pixel_m`` its
    cell; arrays are (ny, nx) with columns along u, rows along v. ``regions`` holds the
    region codes (``FRAME``, ``WINDOW``, ``RAMP``, ``CAP``, ``CAP_WINDOW``,
    ``OUTSIDE``); ``thickness_m`` the total thickness.
    """

    u0: float
    v0: float
    pixel_m: float
    thickness_m: np.ndarray
    inside: np.ndarray
    clamp: np.ndarray
    regions: np.ndarray
    loads: LamellaLoads
    material: PlateMaterial


@dataclass(frozen=True, eq=False)
class BendState:
    """A lamella's solved bending, as views need it (module docstring, steps 3-4).

    ``tilt_u`` / ``tilt_v`` (float32, the grid's shape, extended past the plate): the
    lattice tilt in the diffraction convention (the normal turning towards +u / +v),
    rad. ``max_tilt_rad`` and ``grad_rad_per_m``: the largest tilt and the 99th
    percentile of the tilt gradient over the cells that show contours; ``grad_cell``
    (float32, the grid's shape): each cell's tilt gradient |grad tilt| (rad/m, the
    largest over the cell and its 8 neighbours), from which a view sub-samples each pixel
    as finely as its own tilt span needs. ``info``: the
    solver's regime and flags (``membrane``, ``buckled``, ``small_deflection``,
    ``gaussian_sagitta_over_thickness``, ``buckling_ratio``, ``tilt_scale`` (< 1 when
    the tilt was bounded at ``bend_max_tilt_deg``), ``grid``, ``timing_ms``, ...);
    ``problem`` and ``w_m`` (the solver's deflection along the beam, m, unscaled) for
    diagnostics.
    """

    u0: float
    v0: float
    pixel_m: float
    tilt_u: np.ndarray
    tilt_v: np.ndarray
    max_tilt_rad: float
    grad_rad_per_m: float
    info: dict[str, Any]
    problem: BendProblem
    w_m: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))
    grad_cell: np.ndarray | None = field(repr=False, default=None)

    @property
    def tilt_uv(self) -> np.ndarray:
        """(ny * nx,) complex64: tilt_u + i tilt_v per cell, flat (one gather fetches both,
        several times faster than indexing an (n, 2) array)."""
        tab = self.__dict__.get("_tilt_uv")
        if tab is None:
            tab = (self.tilt_u + 1j * self.tilt_v).astype(np.complex64).ravel()
            object.__setattr__(self, "_tilt_uv", tab)
        return tab


# --------------------------------------------------------------------------- the crystal


def lamella_orientation(
    crystal: str,
    zone_uvw: tuple[float, float, float],
    depth_axis: tuple[float, float],
    inplane_rad: float,
    misorientation_rad: float,
    azimuth_rad: float,
) -> np.ndarray:
    """The crystal -> world rotation (3, 3) of a lamella (module docstring, step 5).

    ``zone_uvw`` along the beam (+z), the crystal's reference direction
    (:func:`.diffraction.orientation_from_zone`'s +x) turned onto the world direction
    ``depth_axis`` and then by ``inplane_rad`` about +z, and the whole tilted by
    ``misorientation_rad`` about the in-plane axis at ``azimuth_rad``.
    """
    u0 = diffraction.orientation_from_zone(CRYSTALS[crystal], zone_uvw, 0.0)
    phi = math.atan2(depth_axis[1], depth_axis[0]) + inplane_rad
    c, s = math.cos(phi), math.sin(phi)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    a = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0])
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    m = float(misorientation_rad)
    tilt = np.eye(3) * math.cos(m) + math.sin(m) * k + (1.0 - math.cos(m)) * np.outer(a, a)
    return tilt @ rz @ u0


def crystal_of(phase: str) -> str | None:
    """The ``crystals.CRYSTALS`` key of a phase that shows bend contours, or None."""
    key = CRYSTAL_KEY.get(phase)
    return key if key in CRYSTALS and phase in PLATE_MATERIALS else None


# --------------------------------------------------------------------------- the plate


def _grid(lam: Any, grid_px: int) -> tuple[float, float, float, int, int]:
    """(u0, v0, pixel, nx, ny) of a lamella's mechanics grid (module docstring, step 1)."""
    lu = lam.reach + lam.overlap
    lv = lam.extent
    n_long, n_short = int(grid_px), max(int(grid_px) // 2, 2)
    h = max(max(lu, lv) / n_long, min(lu, lv) / n_short)
    nx, ny = max(math.ceil(lu / h - 1e-9), 2), max(math.ceil(lv / h - 1e-9), 2)
    return -lam.overlap, -0.5 * lam.extent, h, nx, ny


def _slab_of_uv(lam: Any, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slab coordinates (s along the cap, q into the slab from the cap's outer edge)."""
    if lam.cap_edge == "far":
        return v, lam.reach - u
    if lam.cap_edge == "top":
        return u, lam.extent / 2 - v
    return u, v + lam.extent / 2


def cap_prestress(
    lam: Any,
    sc: np.ndarray,
    qc: np.ndarray,
    thickness_m: np.ndarray,
    inside: np.ndarray,
    stress_pa: float,
    youngs_pa: float,
    depth_fraction: float,
) -> np.ndarray:
    """The in-plane stress along the cap (Pa, per cell) its misfit puts into the lamella.

    Plane sections across the cap's direction s: the cap band (q < cap band) carries its
    intrinsic ``stress_pa``, the section takes a strain eps0 + eps1 (q - qbar) so that
    the force and the moment over the section vanish (weights: the thickness averaged
    along s), within an effective depth min(slab depth, ``depth_fraction`` x the cap's
    length) (Saint-Venant: a self-equilibrated load along a band of length L decays
    over ~L / 2 into the plate). Tapered as 1 - exp(-d / band) towards the lamella's
    free ends d (a free edge carries no normal stress). An estimate: the mechanics
    module's follow-up is a plane-stress solve.
    """
    out = np.zeros(thickness_m.shape)
    if stress_pa == 0.0 or not inside.any():
        return out
    _, _, s0, s1, depth = lam.slab()
    band = lam.cap_band
    d_eff = min(depth, depth_fraction * (s1 - s0))
    axis_s = 0 if lam.cap_edge == "far" else 1  # the grid axis along which s varies
    t_in = np.where(inside, thickness_m, 0.0)
    w_line = t_in.mean(axis=axis_s)
    q_line = qc.mean(axis=axis_s)
    w_line = np.where(q_line <= d_eff, w_line, 0.0)
    cap_line = (q_line < band).astype(np.float64)
    total = float(w_line.sum())
    if total <= 0.0:
        return out
    qbar = float((w_line * q_line).sum() / total)
    eps0 = -stress_pa * float((w_line * cap_line).sum()) / (youngs_pa * total)
    inertia = float((w_line * (q_line - qbar) ** 2).sum())
    eps1 = 0.0
    if inertia > 0.0:
        eps1 = -stress_pa * float((w_line * cap_line * (q_line - qbar)).sum()) / (
            youngs_pa * inertia
        )
    sig_line = stress_pa * cap_line + youngs_pa * (eps0 + eps1 * (q_line - qbar))
    sig_line = np.where(q_line <= d_eff, sig_line, 0.0)
    sig = np.expand_dims(sig_line, axis_s)
    ends = np.maximum(np.minimum(sc - s0, s1 - sc), 0.0)
    taper = 1.0 - np.exp(-ends / max(band, 1e-12))
    return np.where(inside, sig * taper, 0.0)


def build_problem(lam: Any, spec: Any, region_nm: Any) -> BendProblem:
    """The plate problem of one lamella (module docstring, steps 1-2).

    ``lam`` is the world's ``_Lamella`` with its ``mech`` draws; ``region_nm(lam, kind,
    k, sc, qc, ps)`` the world's region thickness (nm) at slab points.
    """
    u0, v0, h, nx, ny = _grid(lam, spec.bend_grid_px)
    uc = u0 + (np.arange(nx) + 0.5) * h
    vc = v0 + (np.arange(ny) + 0.5) * h
    uu, vv = np.meshgrid(uc, vc)
    sc, qc = _slab_of_uv(lam, uu, vv)
    s_br, q_br, table, kinds, _ = lam.cells()
    i_s = np.searchsorted(s_br, sc, side="right")
    i_q = np.searchsorted(q_br, qc, side="right")
    reg = table[i_s, i_q]
    t_nm = np.zeros(uu.shape)
    regions = np.full(uu.shape, OUTSIDE, dtype=np.int8)
    for r, (kind, k) in enumerate(kinds):
        sel = reg == r
        if not sel.any():
            continue
        regions[sel] = KIND_CODES[kind]
        t_nm[sel] = region_nm(lam, kind, k, sc[sel], qc[sel], (h, h))
    inside = regions >= 0
    t_m = np.where(inside, t_nm * 1e-9, 0.0)
    # the clamp: the overlap onto the post within the weld pad's extent along the flank
    weld = lam.weld
    ax, ay = lam.anchor
    wv = (weld["x"] - ax) * lam.v[0] + (weld["y"] - ay) * lam.v[1]
    hu, hv = weld["half"]
    clamp = inside & (uu <= 0.0) & (np.abs(vv - wv) <= hv)
    if not clamp.any():
        clamp = inside & (uu <= 0.0)
    if not clamp.any():
        clamp = inside & (uu <= float(uu[inside].min()) + h)
    m = lam.mech
    # feature "layered lamellae": a layered lamella's plate is its substrate's
    mat = PLATE_MATERIALS[getattr(lam, "plate_phase", None) or spec.lamella_phase]
    d = lam.damage_nm * 1e-9
    frame = lam.frame_nm * 1e-9
    deposits: list[Deposit] = []
    cap_mask = regions == CAP
    if m["cap_stress_pa"] != 0.0:
        if cap_mask.any():
            deposits.append(
                Deposit(cap_mask, m["cap_stress_pa"], frame, "front",
                        m["cap_lever"] * frame, "cap")
            )  # fmt: skip
        for k, win in enumerate(lam.windows):
            sel = (regions == CAP_WINDOW) & (reg == _region_index(kinds, "cap_window", k))
            if sel.any():
                tw = win["t0"] * 1e-9
                deposits.append(
                    Deposit(sel, m["cap_stress_pa"], tw, "front", m["cap_lever"] * tw,
                            f"cap over window {k}")
                )  # fmt: skip
    if m["weld_stress_pa"] != 0.0:
        # on the frame and the cap only: a pad the world draws reaching a thinned window
        # (1.5-5 um pads, windows 1 um clear of the overlap) would put a micrometre of
        # stressed Pt on 100 nm of crystal, which no FIB operator welds onto
        pad = inside & ~clamp & (np.abs(uu) <= hu) & (np.abs(vv - wv) <= hv)
        pad &= np.isin(regions, (FRAME, CAP))
        if pad.any():
            per_face = weld["nm"] / weld["faces"] * 1e-9
            faces = ("front", "back") if weld["faces"] == 2 else (m["weld_face"],)
            for face in faces:
                deposits.append(Deposit(pad, m["weld_stress_pa"], per_face, face, None, "weld"))
    sxx = np.where(inside, m["prestress_pa"], 0.0)
    syy = sxx.copy()
    cap_sig = cap_prestress(
        lam, sc, qc, t_m, inside, m["cap_stress_pa"], mat.youngs_pa, spec.cap_force_depth_fraction
    )
    if lam.cap_edge == "far":
        syy = syy + cap_sig
    else:
        sxx = sxx + cap_sig
    z0 = np.where(inside & (t_m < frame), m["midplane_fraction"] * 0.5 * (frame - t_m), 0.0)
    loads = LamellaLoads(
        front_stress_pa=m["damage_stress_pa"] * (1.0 + m["stress_asym"]),
        front_layer_m=d * (1.0 + m["damage_asym"]),
        back_stress_pa=m["damage_stress_pa"] * (1.0 - m["stress_asym"]),
        back_layer_m=d * (1.0 - m["damage_asym"]),
        deposits=tuple(deposits),
        prestress_pa=(sxx, syy),
        layer_prestress=True,
        midplane_offset_m=z0,
        random_mismatch_rms_n_per_m=m["mismatch_rms"],
        random_length_m=m["mismatch_length_m"],
        random_seed=m["mismatch_seed"],
        buckling_modes=int(spec.bend_buckling_modes),
        buckling_seed=m["buckling_seed"],
    )
    return BendProblem(u0, v0, h, t_m, inside, clamp, regions, loads, mat)


def _region_index(kinds: list[tuple[str, int]], kind: str, k: int) -> int:
    try:
        return kinds.index((kind, k))
    except ValueError:
        return -2


def contour_regions(spec: Any) -> tuple[int, ...]:
    """The region codes whose crystal shows bend contours (``diffraction_regions``)."""
    if spec.diffraction_regions == "all":
        return (WINDOW, RAMP, FRAME)
    return (WINDOW, RAMP)


def _dilate(a: np.ndarray, ok: np.ndarray, n: int) -> np.ndarray:
    """``a`` extended ``n`` cells past ``ok`` by the mean of the 4-neighbours already set."""
    out = np.where(ok, a, 0.0)
    have = ok.copy()
    for _ in range(n):
        acc = np.zeros(out.shape)
        cnt = np.zeros(out.shape)
        for sl_dst, sl_src in (
            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ):
            acc[sl_dst] += np.where(have[sl_src], out[sl_src], 0.0)
            cnt[sl_dst] += have[sl_src]
        new = ~have & (cnt > 0)
        out[new] = acc[new] / cnt[new]
        have |= new
    return out


def mechanical_key(spec: Any) -> str:
    """A digest of the spec's fields that change a lamella's solution (its mechanics, and
    the regions its tilt range is taken over)."""
    d = {
        k: v
        for k, v in spec.to_dict().items()
        if not k.startswith(_NOT_MECHANICAL) or k in _KEY_EXTRA
    }
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class BendInputs:
    """What solving a world's lamella needs from the world, and nothing else (so a view's
    lazy :class:`TiltField` does not carry the world): its seed, spec, the spec's
    :func:`mechanical_key`, ``region_nm(lam, kind, k, sc, qc, ps)``, the region
    thickness (nm) at slab points (a module-level function or a partial of one), and the
    world's hash namespace ``tag`` (two worlds of one seed and spec under different tags
    draw different lamellae, so the cache keys on it)."""

    seed: int
    spec: Any
    mechanical_key: str
    region_nm: Callable[..., np.ndarray]
    tag: str


def bend_state(world: Any, lam: Any) -> BendState | None:
    """The lamella's solved bending (cached; module docstring, step 3), or None when it
    shows no computed contours (another ``bend_model``, an amorphous phase, a lost
    lamella, or no region that shows them). ``world``: anything with ``seed``, ``spec``,
    ``mechanical_key``, ``region_nm`` and ``tag`` (the world itself, or its
    :class:`BendInputs`)."""
    spec = world.spec
    if spec.bend_model != "mechanics" or lam.missing or lam.crystal is None:
        return None
    if spec.diffraction_regions == "windows" and not lam.windows:
        return None
    key = (world.seed, world.tag, lam.index, world.mechanical_key)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            _STATS["hits"] += 1
            return hit
    t0 = time.perf_counter()
    prob = build_problem(lam, spec, world.region_nm)
    t1 = time.perf_counter()
    sol = solve_plate(
        prob.thickness_m, prob.pixel_m, prob.inside, prob.clamp, prob.loads, prob.material
    )
    t2 = time.perf_counter()
    plate = prob.inside & ~prob.clamp
    tu = _dilate(-sol.tilt_x_rad, plate | prob.clamp, _DILATE)
    tv = _dilate(-sol.tilt_y_rad, plate | prob.clamp, _DILATE)
    shows = np.isin(prob.regions, contour_regions(spec)) & plate
    max_tilt = float(np.hypot(tu, tv)[shows].max()) if shows.any() else 0.0
    # beyond the model (linear plate, small slopes): the field kept, its amplitude bounded
    bound = math.radians(spec.bend_max_tilt_deg)
    scale = bound / max_tilt if max_tilt > bound else 1.0
    if scale < 1.0:
        tu, tv, max_tilt = tu * scale, tv * scale, bound
    grad99 = 0.0
    g = [np.gradient(a, prob.pixel_m) for a in (tu, tv)]
    grad = np.sqrt(g[0][0] ** 2 + g[0][1] ** 2 + g[1][0] ** 2 + g[1][1] ** 2)
    # only where the tilt is the plate's (dilated cells included), not across its rim
    grad = np.where(_dilate_mask(plate | prob.clamp, _DILATE - 1), grad, 0.0)
    if shows.any():
        grad99 = float(np.percentile(grad[shows], 99.0))
    grad_cell = _max_filter(grad, 1).astype(np.float32)
    info = {
        k: sol.info[k]
        for k in (
            "membrane", "buckling_ratio", "mode_amplitude_m", "small_deflection",
            "gaussian_sagitta_over_thickness", "deflection_over_thickness", "n_dof",
        )
    }  # fmt: skip
    info["buckled"] = bool(sol.buckled)
    info["tilt_scale"] = scale
    info["timing_ms"] = {
        "build": 1e3 * (t1 - t0),
        "solve": 1e3 * (t2 - t1),
        "total": 1e3 * (time.perf_counter() - t0),
        **{f"solver_{k}": v for k, v in sol.info["timing_ms"].items()},
    }
    info["grid"] = tuple(prob.thickness_m.shape)
    state = BendState(
        prob.u0, prob.v0, prob.pixel_m, tu.astype(np.float32), tv.astype(np.float32),
        max_tilt, grad99, info, prob, sol.w_m.astype(np.float32), grad_cell,
    )  # fmt: skip
    with _LOCK:
        _CACHE[key] = state
        _STATS["solves"] += 1
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return state


def _dilate_mask(ok: np.ndarray, n: int) -> np.ndarray:
    """``ok`` grown by ``n`` cells (4-neighbours)."""
    out = ok.copy()
    for _ in range(max(n, 0)):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
    """The largest value of ``a`` within ``r`` cells (a square), separable."""
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        if r <= 0 or n < 2:
            continue
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = p.take(np.arange(n), axis=axis)
        for d in range(1, 2 * r + 1):
            np.maximum(acc, p.take(np.arange(d, d + n), axis=axis), out=acc)
        out = acc
    return out


def cache_info() -> dict[str, int]:
    """Solves and cache hits since the last :func:`clear_cache`, and the entries kept."""
    with _LOCK:
        return {**_STATS, "size": len(_CACHE)}


def clear_cache() -> None:
    """Forget every cached solution and reset the counters."""
    with _LOCK:
        _CACHE.clear()
        _STATS["solves"] = _STATS["hits"] = 0


# --------------------------------------------------------------------------- views


def _grid_coords(
    state: BendState, lam: Any, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Float32 grid coordinates (column, row; cell centres at integers) of world points."""
    # offsets from the anchor in float32 (micrometre lamellae: 1e-11 m of rounding)
    dx = (np.asarray(x, dtype=np.float64) - lam.anchor[0]).astype(np.float32)
    dy = (np.asarray(y, dtype=np.float64) - lam.anchor[1]).astype(np.float32)
    inv = 1.0 / state.pixel_m
    fj = dx * np.float32(lam.u[0] * inv)
    fj += dy * np.float32(lam.u[1] * inv)
    fj += np.float32(-state.u0 * inv - 0.5)
    fi = dx * np.float32(lam.v[0] * inv)
    fi += dy * np.float32(lam.v[1] * inv)
    fi += np.float32(-state.v0 * inv - 0.5)
    return fj, fi


def _bilinear(
    tab: np.ndarray, shape: tuple[int, int], fj: np.ndarray, fi: np.ndarray
) -> np.ndarray:
    """Bilinear reads of the flat grid ``tab`` (``shape``) at grid coordinates (clamped to
    the grid: a point past an edge reads the edge)."""
    ny, nx = shape
    np.clip(fj, 0.0, nx - 1.0, out=fj)
    np.clip(fi, 0.0, ny - 1.0, out=fi)
    j0 = np.minimum(fj.astype(np.intp), nx - 2)
    i0 = np.minimum(fi.astype(np.intp), ny - 2)
    a = fj - j0
    b = fi - i0
    k = i0 * nx + j0
    top = tab[k] * (1.0 - a) + tab[k + 1] * a
    bot = tab[k + nx] * (1.0 - a) + tab[k + nx + 1] * a
    return top * (1.0 - b) + bot * b


def view_tilts(
    state: BendState,
    lam: Any,
    x: np.ndarray,
    y: np.ndarray,
    ucol: tuple[float, float],
    urow: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """The lattice tilt at world points (x, y) in a view's frame (module docstring, step 4).

    ``ucol`` / ``urow``: the world directions of the view's +x (columns) and +y (rows),
    the mirror included. Returns float32 (tilt_x, tilt_y) in the convention of
    :func:`.diffraction.tilt_matrix`.
    """
    tuv = _bilinear(state.tilt_uv, state.tilt_u.shape, *_grid_coords(state, lam, x, y))
    tu, tv = tuv.real, tuv.imag
    # the tilt vector in the world, then its components along the view's axes
    r = np.array(
        [
            [lam.u[0] * ucol[0] + lam.u[1] * ucol[1], lam.v[0] * ucol[0] + lam.v[1] * ucol[1]],
            [lam.u[0] * urow[0] + lam.u[1] * urow[1], lam.v[0] * urow[0] + lam.v[1] * urow[1]],
        ],
        dtype=np.float32,
    )
    return r[0, 0] * tu + r[0, 1] * tv, r[1, 0] * tu + r[1, 1] * tv


def sub_samples(state: BendState, pixel_m: float, sample_mrad: float) -> int:
    """Sub-samples per pixel side of the steepest pixel: the lamella's 99th-percentile
    tilt span over ``sample_mrad``, 1..4 (:func:`pixel_samples` gives each pixel its own)."""
    span = state.grad_rad_per_m * pixel_m / max(sample_mrad * 1e-3, 1e-9)
    return int(min(max(math.ceil(span - 1e-9), 1), _MAX_SUB))


def pixel_samples(
    state: BendState,
    lam: Any,
    x: np.ndarray,
    y: np.ndarray,
    pixel_m: float,
    sample_mrad: float,
    grad: np.ndarray | None = None,
) -> np.ndarray:
    """Sub-samples per pixel side of the pixels centred at world points (x, y): each
    pixel's own tilt span (the largest tilt gradient of the cells it covers, times its
    size) over ``sample_mrad``, 1..4. ``grad``: ``state.grad_cell`` already widened to the
    pixel (:func:`pixel_gradient`), else it is widened here."""
    g = pixel_gradient(state, pixel_m) if grad is None else grad
    ny, nx = g.shape
    fj, fi = _grid_coords(state, lam, x, y)
    j = np.clip(np.rint(fj), 0, nx - 1).astype(np.intp)
    i = np.clip(np.rint(fi), 0, ny - 1).astype(np.intp)
    span = g[i, j] * np.float32(pixel_m / max(sample_mrad * 1e-3, 1e-9))
    return np.clip(np.ceil(span - 1e-6), 1, _MAX_SUB).astype(np.int64)


def pixel_gradient(state: BendState, pixel_m: float) -> np.ndarray:
    """``state.grad_cell`` widened so that a cell holds the largest gradient a pixel of
    ``pixel_m`` centred there covers (``grad_cell`` already spans 3 x 3 cells)."""
    g = state.grad_cell
    if g is None:  # a state built by hand: the lamella's percentile everywhere
        return np.full(state.tilt_u.shape, state.grad_rad_per_m, np.float32)
    extra = max(math.ceil(0.5 * pixel_m / state.pixel_m + 0.5) - 1, 0)
    return _max_filter(g, extra) if extra > 0 else g


_UNSOLVED = object()


class TiltField:
    """One lamella's lattice tilt as one view samples it (``contours.TiltSource``).

    Lazy: the plate is solved (or taken from the cache) only when imaging first asks
    for a tilt, so a view that never needs one (STEM with its deltas off) costs no
    solve. ``inputs`` is what solving needs (:class:`BendInputs`: not the world, so a
    view stays light); ``ucol`` / ``urow`` are the view's axes in the world (the mirror in
    ``urow``), ``pixel_m`` its pixel; a pixel spanning more tilt than
    ``spec.diffraction_sample_mrad`` is sampled at k x k points, k its own
    (:func:`pixel_samples`). A pickled field leaves its solution behind (the cache, or a
    solve, gives it back).
    """

    def __init__(
        self,
        inputs: Any,
        lam: Any,
        ucol: tuple[float, float],
        urow: tuple[float, float],
        pixel_m: float,
    ) -> None:
        self.inputs, self.lam = inputs, lam
        self.ucol, self.urow, self.pixel_m = ucol, urow, pixel_m
        self._state: Any = _UNSOLVED
        self._grad: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_state"], state["_grad"] = None, None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._state = _UNSOLVED

    @property
    def state(self) -> BendState | None:
        if self._state is _UNSOLVED:
            self._state = bend_state(self.inputs, self.lam)
        return self._state

    @property
    def max_tilt_rad(self) -> float:
        st = self.state
        return 0.0 if st is None else st.max_tilt_rad

    def tilts(
        self, x_m: np.ndarray, y_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tilt_x, tilt_y) float32 (m,), the samples of the pixels centred at (x_m, y_m) in
        pixel order, and the samples per pixel (n,) (``contours.TiltSource``)."""
        st = self.state
        x = np.asarray(x_m, dtype=np.float64).reshape(-1)
        y = np.asarray(y_m, dtype=np.float64).reshape(-1)
        n = x.size
        if st is None:
            z = np.zeros(n, np.float32)
            return z, z.copy(), np.ones(n, np.int64)
        if self._grad is None:
            self._grad = pixel_gradient(st, self.pixel_m)
        k = pixel_samples(
            st, self.lam, x, y, self.pixel_m, self.inputs.spec.diffraction_sample_mrad,
            self._grad,
        )  # fmt: skip
        counts = k * k
        if int(k.max(initial=1)) > 1:
            pix = np.repeat(np.arange(n), counts)
            j = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
            kk = k[pix]
            a = j // kk
            b = j - a * kk
            oa = ((a + 0.5) / kk - 0.5) * self.pixel_m
            ob = ((b + 0.5) / kk - 0.5) * self.pixel_m
            x = x[pix] + oa * self.ucol[0] + ob * self.urow[0]
            y = y[pix] + oa * self.ucol[1] + ob * self.urow[1]
        tx, ty = view_tilts(st, self.lam, x, y, self.ucol, self.urow)
        return (tx.astype(np.float32, copy=False), ty.astype(np.float32, copy=False),
                counts)  # fmt: skip


__all__ = [
    "CAP",
    "CAP_WINDOW",
    "FRAME",
    "KIND_CODES",
    "OUTSIDE",
    "RAMP",
    "WINDOW",
    "BendInputs",
    "BendProblem",
    "BendState",
    "TiltField",
    "bend_state",
    "build_problem",
    "cache_info",
    "cap_prestress",
    "clear_cache",
    "contour_regions",
    "crystal_of",
    "lamella_orientation",
    "mechanical_key",
    "pixel_gradient",
    "pixel_samples",
    "sub_samples",
    "view_tilts",
]
