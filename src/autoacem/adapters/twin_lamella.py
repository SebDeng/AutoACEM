"""A FIB lamella as the trial meets it: a thin window, a thick rim, a weld and a Pt cap.

The half grid's lamella was one flat rectangle at one grey level (``twin_samples``), which is
all a survey needs. A trial needs what an operator reads off the 11 um frame:

- the **thin window**: a large dark-grey area, often with faint bands;
- the **thick rim** at the weld on the post and at the far end: white, saturated, smooth;
- the **Pt cap**: a thick, light-grey, uniform block on the far side of the window, about 2-3 um
  deep, with a sharp, straight interface to the crystal (the original sample surface), often a
  row of bright particles along it, and vacuum beyond its outer edge;
- and what is **not** the cap: a thin (100-150 nm) grainy, jagged band on the window's edge
  against the vacuum. That is the lamella's bottom edge, narrower than the field, and easy to
  take for the cap. Here it is 0.11 um wide: the decoy.

That the white rim is not the Pt, and the jagged band is not either, are the judgements the trial
turns on, so both must be there to be mistaken for it. This module is that lamella in its own
frame, with no twin in it:

    s   outward from the post's flank, 0 at the lamella's inner end, metres
    t   along the flank from the lamella's bottom edge, metres; the cap is at the top

For each place it says what is there (:meth:`Lamella.parts`), how thick (:meth:`thickness_nm`),
what the HAADF detector reads as a share of its full signal (:meth:`haadf`), how much of the
probe reaches the screen (:meth:`transmission`), and how the crystal is turned by the lamella's
bend (:meth:`tilt_mrad`). Everything is a function of the place alone and fixed by the seed, so
a stage move moves all of it and two frames of one place agree.

**Where the numbers come from.** A SrTiO3 lamella measured on a column's frames
(``config.LamellaSpec`` has each number): its sizes, the cap's depth, how sharp and straight each
edge is, the band's width and wander, the particles' spacing, and every level as a ratio to the
cap above the vacuum, with the cap at 21000 counts. The cap's texture has the spectrum stemfocus
uses for a real cap (its scenario's ``psd_*``), laid down as that simulator lays its specimen
down, so the defocus rings a frame of it shows are the ones a column shows; the window's own
texture is what stays put between the frames of real stacks at 3 Mx. The bend is about 1 degree a
micrometre (zonewalk's scenario). Which way the cap faces is drawn from the seed: every
specimen's pose differs. The thicknesses are not measured, only their ratio.

**What it is not.** The grey levels are a mass-thickness stand-in, not a scattering
calculation, and the window's faint bands are thickness (curtaining), not diffraction contrast.
There is no amorphous skin, no redeposition, no damage, and the bend does not change as the
probe dwells. The band on the bottom edge is drawn as the cap is, grain and level, because it is
easily taken for the cap: what it really is (redeposit, amorphised crystal) is not modelled.

**In TEM.** An image takes the crystal as amorphous by its mass-thickness, with the bend's
contours on top (:meth:`LamellaHalfGrid.diffraction_contrast`). A selected-area pattern
diffracts it: :meth:`LamellaHalfGrid.saed_crystal` gives the thickness and the turn at each
place, and ``twin_saed`` its Bloch waves (DESIGN §3.29, the twin's model ``saed_crystals``).
The Pt deposit stays amorphous in both.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

from autoacem_optics.wave import columns as column_tables
from autoacem_optics.wave import tables as bloch_tables

from ..config import LamellaSpec
from . import twin_lattice
from .tem_optics import Phase, composition_per_nm
from .twin_samples import _HG_LAMELLA_WELD_M, _HG_RIDGE_WIDTH_M, HalfGridSample

#: Plane waves in the bend's ripple.
_RIPPLE_WAVES = 24
#: The cap's grain is laid down as two tiles of this many pixels a side, each noise shaped to
#: the measured spectrum: a fine one for frames that resolve the grain, and a coarse one whose
#: period is longer than any field that shows the cap. Pixel sizes, nm.
_TILE_PX = 2048
_TILE_NM = (0.25, 2.0)
#: A frame coarser than this, nm a pixel, reads the coarse tile.
_COARSE_FROM_NM = 1.0
#: The grain ends: the spectrum rolls off past this wavenumber, 1/nm (grains of about 2 nm).
_GRAIN_K = 0.5
#: The window's texture was measured to 1.5 /nm; past that it rolls off.
_WINDOW_K = 1.5
#: Each texture's own noise stream, so the cap and the window are not one pattern.
_STREAM = {"cap": 0xCA9, "window": 0x3D0}
#: The width over which one part gives way to the next, metres.
_EDGE_M = 0.02e-6
#: How far past a lamella's box its parts are worked out: the bottom edge's jag reaches out.
_MARGIN_M = 0.3e-6
#: The half grid's metal stops a TEM beam past this level of its rendered field, over this
#: span (``twin_tem_content``'s numbers for the same field).
_OPAQUE_FROM, _OPAQUE_SPAN = 0.6, 0.25

_NOTE = "a FIB lamella by mass-thickness: SrTiO3 and a Pt deposit, their crystals not modelled"
#: A particle's edge, metres: the frame resolves it, as a focused probe would.
_PARTICLE_EDGE_M = 3e-9
#: The measured lamella's crystal by mass-thickness, SrTiO3 at 5.11 g/cm³: a lamella that names
#: its tables by file (the shipped SrTiO3 [001] ones) is of it.
_CRYSTAL = Phase.amorphous(
    "lamella crystal", composition_per_nm(5.11, {38: 1, 22: 1, 8: 3}), note=_NOTE
)


def crystal_phase(kikuchi_table: str) -> Phase:
    """The lamella's crystal by mass-thickness: SrTiO3 for tables named by file, otherwise the
    crystal its tables are named for (``Si [110]``), from that crystal's own cell
    (``twin_crystals.composition``, DESIGN §3.40). Same key either way, so a pattern finds it."""
    if kikuchi_table.endswith(".npz"):
        return _CRYSTAL
    from autoacem_optics.wave import cif, tables

    from .twin_crystals import composition

    crystal, _ = tables.parse_spec(kikuchi_table)
    cell, _ = cif.crystal(crystal)
    note = f"a FIB lamella by mass-thickness: {crystal} and a Pt deposit, their crystals not modelled"
    return Phase.amorphous(_CRYSTAL.key, composition(cell), note=note)
DEPOSIT = Phase.amorphous("Pt deposit", composition_per_nm(10.0, {78: 1, 6: 2}), note=_NOTE)


class CrystalSlab(NamedTuple):
    """The lamella's crystal over a grid, as a selected-area pattern needs it
    (``adapters.twin_saed``, DESIGN §3.29): which phase of :meth:`LamellaHalfGrid.tem_maps` it
    is, the table that names its crystal and zone, the way its first axis points across the
    beam (beta's way, alpha's way), and at each place its thickness along its normal (nm) and
    how far it is off its zone the way alpha and beta tilt (radians): the stage's true tilt and
    the bend there, as the bend contours and the FluCam look take them."""

    key: str
    table: str
    first_axis: tuple[float, float]
    thickness_nm: np.ndarray
    off_a_rad: np.ndarray
    off_b_rad: np.ndarray


def _soft(distance: np.ndarray | float, width: float = _EDGE_M) -> np.ndarray:
    """0 to 1 across ``width``; positive distance is inside."""
    return np.clip(np.asarray(distance, dtype=np.float64) / width + 0.5, 0.0, 1.0)


class Lamella:
    """One lamella of ``out`` by ``along`` metres, in its own frame. ``inner_m`` of it, from its
    inner end, laps onto the post (the weld), and the window starts past that and the rim."""

    #: What the cap's measured spectrum is multiplied by, in amplitude, to be the cap's own
    #: contrast (DESIGN §3.14.1). The spectrum was measured on raw frames, about their mean, and
    #: those frames sat on a dark offset: on a frame that sits on none, the raw contrast is the
    #: one to draw (1.0). The twin sets it when its frames carry a dark level.
    cap_contrast_gain: float = 1.0

    @staticmethod
    def natural_size(params: LamellaSpec, inner_m: float = 0.0) -> tuple[float, float]:
        """The lamella the spec's measured parts make: ``(out, along)`` metres."""
        out = inner_m + params.rim_m[0] + params.window_m[0] + params.rim_m[1]
        return out, params.window_m[1] + params.cap_m

    def __init__(
        self, params: LamellaSpec, out_m: float, along_m: float, seed: int, inner_m: float = 0.0
    ) -> None:
        room = params.cap_m + params.edge_band_m + 0.5e-6
        reach = inner_m + params.rim_m[0] + params.window_m[0] + 0.1e-6
        if not (out_m > reach and along_m > room):
            raise ValueError(
                f"a lamella {out_m * 1e6:.2f} by {along_m * 1e6:.2f} um has no room for a "
                f"{params.cap_m * 1e6:.2f} um cap over a window"
            )
        self.params = params
        self.inner_m = float(inner_m)
        self.out_m = float(out_m)
        self.along_m = float(along_m)
        rng = np.random.default_rng([int(seed), 0x1A3E11A])
        self._seed = int(seed)
        self._tiles: dict[tuple[int, int], np.ndarray] = {}
        # The bottom edge is jagged: a few waves along s.
        self._jag_k = rng.uniform(2e6, 2.5e7, 12)
        self._jag_phase = rng.uniform(0.0, 2.0 * math.pi, 12)
        # The bend's ripple, on top of its smooth slopes: two components, each a few waves.
        k_ripple = rng.uniform(0.5, 1.5, (2, _RIPPLE_WAVES)) / params.ripple_m
        a_ripple = rng.uniform(0.0, 2.0 * math.pi, (2, _RIPPLE_WAVES))
        self._ripple_k = (k_ripple * np.cos(a_ripple), k_ripple * np.sin(a_ripple))
        self._ripple_phase = rng.uniform(0.0, 2.0 * math.pi, (2, _RIPPLE_WAVES))
        # Curtaining runs down from the cap: stripes across s.
        self._curtain_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        # The particles along the interface: where each sits along s, and how large it is.
        self._particles = np.zeros((0, 2))
        if params.particle_spacing_m is not None:
            pr = np.random.default_rng([int(seed), 0x9A47])
            gaps = pr.uniform(0.3, 1.7, int(self.out_m / params.particle_spacing_m) + 2)
            centres = np.cumsum(gaps * params.particle_spacing_m) - pr.uniform(0.0, 1.0) * params.particle_spacing_m
            centres = centres[(centres > 0.0) & (centres < self.out_m)]
            radii = params.particle_radius_m * pr.uniform(0.6, 1.4, centres.size)
            self._particles = np.column_stack([centres, radii])

    # -- where the parts are --------------------------------------------------------------------

    @property
    def interface_t(self) -> float:
        """Where the cap meets the crystal: the original sample surface, straight."""
        return self.along_m - self.params.cap_m

    @property
    def window_box(self) -> tuple[float, float, float, float]:
        """The thin window, ``(s0, t0, s1, t1)``: from the band on the bottom edge to the cap."""
        p = self.params
        s0 = self.inner_m + p.rim_m[0]
        return (s0, p.edge_band_m, s0 + p.window_m[0], self.interface_t)

    @property
    def cap_box(self) -> tuple[float, float, float, float]:
        """The Pt cap over the window, ``(s0, t0, s1, t1)``: the light-grey block a trial focuses
        on. The cap runs the lamella's whole length, and over the rims it is as white as they
        are."""
        s0, _, s1, t1 = self.window_box
        return (s0, t1, s1, self.along_m)

    @property
    def edge_box(self) -> tuple[float, float, float, float]:
        """The band on the window's bottom edge, ``(s0, t0, s1, t1)``: not the cap."""
        s0, t0, s1, _ = self.window_box
        return (s0, 0.0, s1, t0)

    def _bottom(self, s: np.ndarray) -> np.ndarray:
        """The lamella's bottom edge at ``s``, jagged about ``t = 0``."""
        jag = np.zeros_like(s, dtype=np.float64)
        for k, phase in zip(self._jag_k, self._jag_phase, strict=True):
            jag = jag + np.sin(2.0 * math.pi * k * s + phase)
        return self.params.edge_jag_m * jag / math.sqrt(len(self._jag_k) / 2.0)

    def parts(self, s: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """How much of each place is window, the band on its bottom edge, cap and rim: four
        shares that sum to the body."""
        s, t = np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64)
        bottom = self._bottom(s)
        p = self.params
        # Each edge as sharp as the column's frames show it: ``_soft``'s width is the 10-90 %
        # one over 0.8, a linear rise.
        body = (
            _soft(self.out_m / 2.0 - np.abs(s - self.out_m / 2.0))
            * _soft(t - bottom)
            * _soft(self.along_m - t, p.cap_edge_m / 0.8)
        )
        s0, t0, s1, _ = self.window_box
        # Beside the window the rim rises in a sharp step (a cut face); across the cap the rim's
        # edge is as soft as the window's wall tail (measured: 0.22-0.33 um).
        capped = _soft(t - self.interface_t, p.interface_m / 0.8)
        step, soft = p.wall_step_m / 0.8, p.wall_m / 0.8
        sharp_span = _soft(s - s0, step) * _soft(s1 - s, step)
        soft_span = _soft(s - s0, soft) * _soft(s1 - s, soft)
        span = body * ((1.0 - capped) * sharp_span + capped * soft_span)
        cap = span * capped
        below = span - cap
        window = below * _soft(t - bottom - t0)
        edge = below - window
        return {
            "window": window,
            "edge": edge,
            "cap": cap,
            "rim": np.clip(body - span, 0.0, None),
        }

    def particles(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """How much of each place is a particle on the cap's interface, 0 to 1."""
        s, t = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64))
        out = np.zeros(s.shape)
        if not self._particles.size:
            return out
        reach = float(self._particles[:, 1].max()) + 2.0 * _PARTICLE_EDGE_M
        near = np.abs(t - self.interface_t) < reach
        if not near.any():
            return out
        sn, tn = s[near], t[near]
        share = np.zeros(sn.shape)
        for centre, radius in self._particles:
            close = np.abs(sn - centre) < reach
            if close.any():
                r = np.hypot(sn[close] - centre, tn[close] - self.interface_t)
                share[close] = np.maximum(share[close], _soft(radius - r, _PARTICLE_EDGE_M))
        out[near] = share
        return out

    # -- what each place is ---------------------------------------------------------------------

    def _window_nm(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        p = self.params
        _, t0, _, t1 = self.window_box
        along = np.clip((t1 - t) / (t1 - t0), 0.0, 1.0)  # 0 at the cap, 1 at the bottom edge
        wedge = p.window_nm[0] + (p.window_nm[1] - p.window_nm[0]) * along
        curtain = p.curtain_nm * np.sin(2.0 * math.pi * s / p.curtain_period_m + self._curtain_phase)
        # The window thickens toward each side wall over its last ``wall_m``.
        s0, _, s1, _ = self.window_box
        near = np.clip(1.0 - np.minimum(s - s0, s1 - s) / p.wall_m, 0.0, 1.0)
        return (wedge + curtain * along) * (1.0 + p.wall_rise * near)

    def thickness_nm(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nanometres of the crystal and of the Pt deposit at each place."""
        s, t = np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64)
        parts = self.parts(s, t)
        crystal = parts["window"] * self._window_nm(s, t) + parts["rim"] * self.params.rim_nm
        capped = parts["cap"] + self._cap_over_rim(s, t, parts)
        return crystal, capped * self.params.cap_nm + parts["edge"] * self.params.edge_nm

    def _cap_over_rim(self, s: np.ndarray, t: np.ndarray, parts: dict[str, np.ndarray]) -> np.ndarray:
        """The share of the cap that lies over the rims, where the rim is the part named."""
        sharp = self.params.interface_m / 0.8
        return parts["rim"] * _soft(np.asarray(t, dtype=np.float64) - self.interface_t, sharp)

    def _tile(self, level: int, reduce: int, which: str = "cap") -> np.ndarray:
        """One of a texture's two tiles, averaged over ``reduce`` of its pixels a side.

        White noise shaped to the measured spectrum, as stemfocus's simulator shapes its
        specimen, so a frame's power spectrum is that spectrum times the probe's and nothing
        else. ``which`` is the cap's grain or the window's own texture. Built when first read,
        and kept.
        """
        key = (which, level, reduce)
        if key not in self._tiles:
            if reduce > 1:
                base = self._tile(level, 1, which)
                n = _TILE_PX // reduce
                self._tiles[key] = base.reshape(n, reduce, n, reduce).mean(axis=(1, 3))
            else:
                pixel = _TILE_NM[level]
                f = np.fft.fftfreq(_TILE_PX) / pixel
                k = np.maximum(np.hypot(f[:, None], f[None, :]), 1e-6)
                p = self.params
                if which == "cap":
                    known, levels, end = p.cap_psd_k_inv_nm, p.cap_psd_contrast2_nm2, _GRAIN_K
                else:
                    known, levels, end = p.window_psd_k_inv_nm, p.window_psd_contrast2_nm2, _WINDOW_K
                log_psd = np.interp(np.log(k), np.log(known), np.log(levels))
                psd = np.exp(log_psd - (k / end) ** 2)
                psd[0, 0] = 0.0
                rng = np.random.default_rng([self._seed, _STREAM[which], level])
                noise = np.fft.fft2(rng.standard_normal((_TILE_PX, _TILE_PX)))
                tile = np.fft.ifft2(noise * np.sqrt(psd) / pixel).real
                self._tiles[key] = tile.astype(np.float32)
        return self._tiles[key]

    def texture(self, s: np.ndarray, t: np.ndarray, pixel_m: float = 0.0, which: str = "cap") -> np.ndarray:
        """A measured texture as a contrast about zero: the cap's grain, or the window's own.

        ``pixel_m`` is the pixel a frame integrates over. The texture finer than it averages
        out within the pixel, which is what keeps a coarse frame from aliasing it.
        """
        s, t = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64))
        pixel_nm = pixel_m * 1e9
        level = 1 if pixel_nm >= _COARSE_FROM_NM else 0
        reduce = 1
        while reduce * 2 * _TILE_NM[level] <= pixel_nm and reduce < _TILE_PX // 8:
            reduce *= 2
        tile = self._tile(level, reduce, which)
        n = tile.shape[0]
        step = _TILE_NM[level] * reduce * 1e-9
        u, v = s / step - 0.5, t / step - 0.5
        iu, iv = np.floor(u), np.floor(v)
        fu, fv = u - iu, v - iv
        i0, j0 = iu.astype(np.int64) % n, iv.astype(np.int64) % n
        i1, j1 = (i0 + 1) % n, (j0 + 1) % n
        return (
            tile[j0, i0] * (1 - fu) * (1 - fv)
            + tile[j0, i1] * fu * (1 - fv)
            + tile[j1, i0] * (1 - fu) * fv
            + tile[j1, i1] * fu * fv
        )

    def cap_texture(self, s: np.ndarray, t: np.ndarray, pixel_m: float = 0.0) -> np.ndarray:
        """The cap's grain as a contrast about zero, with the spectrum measured on the cap."""
        grain = self.texture(s, t, pixel_m, "cap")
        return grain if self.cap_contrast_gain == 1.0 else grain * self.cap_contrast_gain

    def window_texture(self, s: np.ndarray, t: np.ndarray, pixel_m: float = 0.0) -> np.ndarray:
        """The window's own texture as a contrast about zero, with the spectrum measured on
        the real window's 3 Mx stacks."""
        return self.texture(s, t, pixel_m, "window")

    def columns(
        self,
        s: np.ndarray,
        t: np.ndarray,
        pixel_m: float = 0.0,
        visibility: float = 1.0,
        terms: list[tuple[int, int, complex]] | None = None,
        plane_g_per_m: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """The crystal's columns as a factor on the window's signal, mean 1; ``None`` when a
        frame this coarse, or a crystal this far off its zone, shows none. ``terms`` are the
        columns as computed for this tilt and thickness (``wave.columns``), on the projected
        cell ``plane_g_per_m`` gives (the table's); without them the spec's motif is drawn,
        faded by ``visibility``."""
        p = self.params
        if terms is not None:
            phi = math.radians(p.lattice_rotation_deg)
            u = s * math.cos(phi) + t * math.sin(phi)
            v = -s * math.sin(phi) + t * math.cos(phi)
            return twin_lattice.pattern_of(
                terms, u, v, a_m=p.lattice_a_m, pixel_m=pixel_m, plane_g_per_m=plane_g_per_m
            )
        if p.lattice_a_m <= 0.0 or visibility < 1e-3:
            return None
        if not twin_lattice.coefficients(p.lattice_motif, p.lattice_a_m, p.column_sigma_m, pixel_m):
            return None
        phi = math.radians(p.lattice_rotation_deg)
        u = s * math.cos(phi) + t * math.sin(phi)
        v = -s * math.sin(phi) + t * math.cos(phi)
        pattern = twin_lattice.pattern(
            u, v, motif=p.lattice_motif, a_m=p.lattice_a_m, sigma_m=p.column_sigma_m,
            pixel_m=pixel_m,
        )
        return 1.0 + (1.0 - p.lattice_background) * visibility * (pattern - 1.0)

    def haadf(
        self,
        s: np.ndarray,
        t: np.ndarray,
        pixel_m: float = 0.0,
        visibility: float = 0.0,
        terms: list[tuple[int, int, complex]] | None = None,
        plane_g_per_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """What the HAADF detector reads, as a share of its full signal: vacuum 0, the rim 1.

        ``visibility`` is how much of the crystal's columns shows, 0 to 1: one on the zone,
        none far off it (``twin_lattice.visibility``). ``terms`` and ``plane_g_per_m`` are a
        columns table's, as :meth:`columns` takes them.
        """
        s, t = np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64)
        p, parts = self.params, self.parts(s, t)
        signal = parts["window"] * p.haadf_per_nm * self._window_nm(s, t)
        on_window = parts["window"] > 0.0
        if np.any(on_window):
            # The window's own texture, only where there is window, as the cap's grain below.
            s_all, t_all = np.broadcast_arrays(s, t)
            own = np.ones(on_window.shape)
            own[on_window] = 1.0 + self.window_texture(s_all[on_window], t_all[on_window], pixel_m)
            signal = signal * own
            columns = self.columns(s, t, pixel_m, visibility, terms, plane_g_per_m)
            if columns is not None:
                signal = signal * np.clip(columns, 0.0, None)
        if np.any(parts["rim"] > 0.0):
            s0, _, s1, _ = self.window_box
            post_side = np.broadcast_to(s, parts["rim"].shape) < (s0 + s1) / 2.0
            signal = signal + parts["rim"] * np.where(post_side, p.rim_haadf[0], p.rim_haadf[1])
        # The cap is deposited across the whole lamella: over the rims it adds to them (white
        # there, light grey over the window).
        deposit = (parts["cap"] + self._cap_over_rim(s, t, parts)) * p.cap_haadf
        deposit = deposit + parts["edge"] * p.edge_haadf
        on_cap = deposit > 0.0
        if np.any(on_cap):
            # The grain only where there is cap: a frame of the window never reads the tiles.
            s_all, t_all = np.broadcast_arrays(s, t)
            grain = np.zeros(on_cap.shape)
            grain[on_cap] = 1.0 + self.cap_texture(s_all[on_cap], t_all[on_cap], pixel_m)
            signal = signal + deposit * np.clip(grain, 0.0, None)
        if self._particles.size:
            signal = signal + self.particles(s, t) * p.particle_haadf
        return signal

    def transmission(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The share of the probe that still reaches the screen: 1 in vacuum, little in the rim."""
        crystal, deposit = self.thickness_nm(s, t)
        mfp_crystal, mfp_deposit = self.params.mean_free_path_nm
        return np.exp(-crystal / mfp_crystal - deposit / mfp_deposit)

    def tilt_mrad(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How the bend turns the crystal at each place, two components, mrad: zero at the
        window's centre, a smooth slope across it, and a ripple on top."""
        s, t = np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64)
        s0, t0, s1, t1 = self.window_box
        ds, dt = (s - (s0 + s1) / 2.0) * 1e6, (t - (t0 + t1) / 2.0) * 1e6
        jac = self.params.bend_mrad_per_um
        out = [jac[0][0] * ds + jac[0][1] * dt, jac[1][0] * ds + jac[1][1] * dt]
        scale = self.params.ripple_mrad / math.sqrt(_RIPPLE_WAVES / 2.0)
        for c in (0, 1):
            ripple = np.zeros(np.broadcast(s, t).shape)
            for i in range(_RIPPLE_WAVES):
                ripple = ripple + np.sin(
                    2.0 * math.pi * (self._ripple_k[0][c, i] * s + self._ripple_k[1][c, i] * t)
                    + self._ripple_phase[c, i]
                )
            out[c] = out[c] + scale * ripple
        return out[0], out[1]


class LamellaHalfGrid(HalfGridSample):
    """The half grid with the trial's lamellae on its posts, in place of the flat windows.

    The posts, the labels and where each lamella hangs are the half grid's own, so every
    ground-truth door it has still answers. What changes is what a lamella shows: the STEM
    field (:meth:`render`), the TEM phases (:meth:`tem_maps`), how much of the probe passes
    (:meth:`transmission`) and how the crystal is turned (:meth:`local_tilt_rad`).

    ``field_of`` turns a HAADF signal (a share of full scale) into the level of the half
    grid's rendered field that reads as that signal: the twin's measured carrier response is
    not a straight line, and the twin passes its inverse.
    """

    def __init__(
        self,
        *args: object,
        lamella: LamellaSpec,
        field_of: Callable[[np.ndarray], np.ndarray] | None = None,
        first_axis: tuple[float, float] = (1.0, 0.0),
        probe: tuple[float, float] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._draw_windows = False
        self._field_of = field_of
        #: The stage tilt (alpha, beta), degrees, that puts the crystal's zone along the beam.
        self.zone_tilt_deg = (float(lamella.zone_tilt_deg[0]), float(lamella.zone_tilt_deg[1]))
        self.kikuchi_table = lamella.kikuchi_table
        #: The crystal by mass-thickness in TEM: the one the tables are of (DESIGN §3.40).
        self._crystal = crystal_phase(lamella.kikuchi_table)
        self.rocking_table = lamella.rocking_table
        self.columns_table = lamella.columns_table
        #: The twin's beam energy (V) and probe semi-angle (rad), to hold the columns' table to.
        self._probe = probe
        #: Which way the crystal's first axis points across the beam, as a direction in the
        #: plane of the stage's tilts: so much the way beta tilts, so much the way alpha does.
        size = math.hypot(*first_axis)
        self._first_axis = (first_axis[0] / size, first_axis[1] / size)
        #: The stage's true tilt now, radians: the twin says so on every move, because how
        #: much of the lattice a frame shows depends on it.
        self.stage_tilt_rad = (0.0, 0.0)
        self._half_width_rad = lamella.lattice_half_width_mrad * 1e-3
        #: The lamella's size is the measured one's (``LamellaSpec``), not the half grid's
        #: stand-in of 10 um out and 2-5 um along the flank: the measured one is the other way
        #: round.
        self._lamella_size = Lamella.natural_size(lamella, _HG_LAMELLA_WELD_M)
        #: Which way each lamella's cap faces along the flank, +1 up and -1 down: the
        #: specimen's, from the seed, as every sample's orientation is different. The flank it
        #: hangs on, and so which end is the post's, is the half grid's own draw. Its own stream,
        #: so the half grid's draws are what they were.
        count = len(self._lamella_side)
        self._cap_way = np.random.default_rng([int(self._seed), 0xF11B]).choice(
            np.array([-1.0, 1.0]), size=count
        )
        #: Each lamella: drawn, or its shapes from the scene's FIB process (``geometry``).
        make: Callable[..., Lamella] = Lamella
        if lamella.geometry == "scene":
            from .twin_scene_lamella import SceneLamella

            make = SceneLamella  # type: ignore[assignment]
        self.lamellae = [
            make(lamella, x1 - x0, y1 - y0, int(self._seed) * 131 + index, _HG_LAMELLA_WELD_M)
            for index, (x0, y0, x1, y1) in enumerate(self._lamella_boxes_carrier())
        ]

    def set_cap_contrast_gain(self, gain: float) -> None:
        """Draw every cap's grain at ``gain`` times its measured raw contrast
        (``Lamella.cap_contrast_gain``): the twin's word when its frames carry a dark level."""
        for lamella in self.lamellae:
            target = getattr(lamella, "_borrowed", lamella)  # a scene lamella borrows its grain
            target.cap_contrast_gain = float(gain)

    def _lamella_boxes_carrier(self) -> list[tuple[float, float, float, float]]:
        """Each lamella's ``(x0, y0, x1, y1)`` in the carrier's frame, at the measured size:
        where the half grid hangs it (its post, flank and height), out from the flank by the
        lamella's own length, with the weld lapping back onto the metal as before."""
        out, along = self._lamella_size
        boxes: list[tuple[float, float, float, float]] = []
        for index, (post_index, side) in enumerate(
            zip(self._lamella_posts, self._lamella_side, strict=True)
        ):
            post = self._profile.posts[int(post_index)]
            inner = post.x_center_m + side * (post.half_width_m + _HG_RIDGE_WIDTH_M - _HG_LAMELLA_WELD_M)
            outer = inner + side * out
            x0, x1 = (inner, outer) if inner <= outer else (outer, inner)
            y_center = self._lamella_center_y_m(index)
            boxes.append((float(x0), float(y_center - along / 2.0), float(x1), float(y_center + along / 2.0)))
        return boxes

    def _bend_on_stage(self, index: int, along_s, along_t):
        """The bend's two components in the lamella's frame, mrad, as tilts about the stage's
        axes, radians: ``(alpha's, beta's)``. A lamella mirrored on its post, or with its cap
        facing down, has its bend mirrored with it."""
        mirror = 1.0 if self._lamella_side[index] > 0 else -1.0
        return self._cap_way[index] * along_t * 1e-3, mirror * along_s * 1e-3

    # -- frames --------------------------------------------------------------------------------

    def _carrier(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stage coordinates to the carrier's own frame, as ``render`` turns them."""
        c, s = self._cos_rot, self._sin_rot
        stage_x = np.asarray(xs, dtype=np.float64) - self._mount_offset_x_m
        stage_y = np.asarray(ys, dtype=np.float64) - self._mount_offset_y_m
        x = c * stage_x + s * stage_y
        y = -s * stage_x + c * stage_y
        if self._profile.chord_offset_m != 0.0:
            y = y + self._profile.chord_offset_m
        return x, y

    def _local(
        self, index: int, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Carrier coordinates to lamella ``index``'s own: ``s`` outward from the post."""
        x0, y0, x1, y1 = self._lamella_boxes_carrier()[index]
        s = x - x0 if self._lamella_side[index] > 0 else x1 - x
        return s, (y - y0 if self._cap_way[index] > 0 else y1 - y)

    def _each(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> Iterator[tuple[int, tuple[slice, slice], np.ndarray, np.ndarray]]:
        """For each lamella the grid touches: its index, the slices it covers, and ``s, t``."""
        x, y = self._carrier(xs[None, :], ys[:, None])
        for index, (x0, y0, x1, y1) in enumerate(self._lamella_boxes_carrier()):
            near = (
                (x > x0 - _MARGIN_M) & (x < x1 + _MARGIN_M)
                & (y > y0 - _MARGIN_M) & (y < y1 + _MARGIN_M)
            )
            if not near.any():
                continue
            rows = np.flatnonzero(near.any(axis=1))
            cols = np.flatnonzero(near.any(axis=0))
            block = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            s, t = self._local(index, x[block], y[block])
            yield index, block, s, t

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return self._fields(xs, ys, split=False)[0]

    def render_lattice(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The field :meth:`render` draws, and the part of it the crystal's columns are: the
        field less the same field without them. ``None`` where no lattice shows in the frame.

        The twin images the columns with the probe itself where its kernel cannot hold the
        probe (``twin_raster.lattice_transfer``, DESIGN §3.36), and the rest as before."""
        field, bare = self._fields(xs, ys, split=True)
        return field, (None if bare is None else field - bare)

    def _fields(
        self, xs: np.ndarray, ys: np.ndarray, *, split: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """The field, and with ``split`` the field without the columns once any lamella in the
        frame shows them (``None`` until then)."""
        field = super().render(xs, ys)
        bare: np.ndarray | None = None
        pixel = float(abs(xs[1] - xs[0])) if xs.size > 1 else 0.0
        for index, block, s, t in self._each(xs, ys):
            # One field is small against the bend, so the crystal's turn is taken at its middle.
            middle = (s.shape[0] // 2, s.shape[1] // 2)
            visible, terms, plane = 0.0, None, None
            if self.columns_table is None:
                visible = twin_lattice.visibility(
                    self._off_zone_rad(index, s[middle], t[middle]), self._half_width_rad
                )
            else:
                plane = self._column_table().plane_g * 1e10  # 1/m
                # A frame shows the columns once it resolves the coarsest fringe, 1/|G1|.
                if 0.0 < pixel < 0.5 / float(np.linalg.norm(plane[0])):
                    terms = self._column_terms(index, s[middle], t[middle])
            signal = np.clip(self.lamellae[index].haadf(s, t, pixel, visible, terms, plane), 0.0, 1.0)
            level = signal if self._field_of is None else self._field_of(signal)
            if split and (terms is not None or visible > 0.0):
                if bare is None:
                    bare = field.copy()
                plain = np.clip(self.lamellae[index].haadf(s, t, pixel, 0.0, None, None), 0.0, 1.0)
                plain = plain if self._field_of is None else self._field_of(plain)
                bare[block] = np.maximum(bare[block], plain)
            elif bare is not None:
                bare[block] = np.maximum(bare[block], level)
            # The metal wins where both are, as on the flat windows: the weld end is buried.
            field[block] = np.maximum(field[block], level)
        return field, bare

    def tem_maps(
        self, xs: np.ndarray, ys: np.ndarray, *, resolve_gradient: bool = False
    ) -> tuple[list[tuple[Phase, np.ndarray]], np.ndarray]:
        """The phases over the grid ``xs`` x ``ys``, and what stops the beam outright."""
        metal = super().render(xs, ys)
        opaque = np.clip((metal - _OPAQUE_FROM) / _OPAQUE_SPAN, 0.0, 1.0)
        crystal, deposit = np.zeros_like(metal), np.zeros_like(metal)
        for index, block, s, t in self._each(xs, ys):
            c, d = self.lamellae[index].thickness_nm(s, t)
            crystal[block] = np.maximum(crystal[block], c)
            deposit[block] = np.maximum(deposit[block], d)
        clear = 1.0 - opaque
        return [(self._crystal, crystal * clear), (DEPOSIT, deposit * clear)], opaque

    def saed_crystal(self, xs: np.ndarray, ys: np.ndarray) -> CrystalSlab | None:
        """The crystal over the grid ``xs`` x ``ys`` for a selected-area pattern: in
        :meth:`tem_maps` it is amorphous by mass-thickness, and this says what a pattern needs
        to diffract it instead (:class:`CrystalSlab`). ``None`` where the grid holds none."""
        shape = (len(ys), len(xs))
        thickness, off_a, off_b = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        zone_a, zone_b = (math.radians(v) for v in self.zone_tilt_deg)
        for index, block, s, t in self._each(xs, ys):
            crystal_nm, _ = self.lamellae[index].thickness_nm(s, t)
            along_s, along_t = self.lamellae[index].tilt_mrad(s, t)
            bend_a, bend_b = self._bend_on_stage(index, along_s, along_t)
            take = crystal_nm > thickness[block]
            thickness[block] = np.where(take, crystal_nm, thickness[block])
            off_a[block] = np.where(take, self.stage_tilt_rad[0] + bend_a - zone_a, off_a[block])
            off_b[block] = np.where(take, self.stage_tilt_rad[1] + bend_b - zone_b, off_b[block])
        if not np.any(thickness > 0.0):
            return None
        return CrystalSlab(_CRYSTAL.key, self.kikuchi_table, self._first_axis, thickness, off_a, off_b)

    def _column_terms(self, index: int, s: float, t: float) -> list[tuple[int, int, complex]] | None:
        """The columns of lamella ``index`` at ``(s, t)`` as its table has them for the tilt
        and the thickness there; ``None`` where there is no crystal."""
        table = self._column_table()
        if self._probe is not None:
            want = (float(table.about["ht_v"]), float(table.about["aperture_rad"]))
            if abs(want[0] - self._probe[0]) > 1.0 or abs(want[1] - self._probe[1]) > 1e-6:
                raise ValueError(
                    f"the crystal's columns are tabled for {want[0] / 1e3:.0f} kV and a "
                    f"{want[1] * 1e3:.1f} mrad probe; the twin is at {self._probe[0] / 1e3:.0f} kV "
                    f"and {self._probe[1] * 1e3:.1f} mrad. Set `ht_v` and `aperture_rad` to the "
                    "table's, or `lamella.columns_table` to null"
                )
        crystal_nm, _ = self.lamellae[index].thickness_nm(np.array([s]), np.array([t]))
        if float(crystal_nm[0]) <= 0.0:
            return None
        along_s, along_t = self.lamellae[index].tilt_mrad(np.array([s]), np.array([t]))
        bend_a, bend_b = self._bend_on_stage(index, float(along_s[0]), float(along_t[0]))
        off_a = self.stage_tilt_rad[0] + bend_a - math.radians(self.zone_tilt_deg[0])
        off_b = self.stage_tilt_rad[1] + bend_b - math.radians(self.zone_tilt_deg[1])
        x, y = self.beam_in_crystal(np.array(off_a), np.array(off_b))
        slant = math.cos(self.stage_tilt_rad[0]) * math.cos(self.stage_tilt_rad[1])
        return table.terms((float(x), float(y)), float(crystal_nm[0]) * 10.0 / slant)

    def _column_table(self) -> column_tables.Columns:
        """The columns table, by its file name or as a crystal down a zone (``Si [110]``),
        computed for the twin's beam energy and probe if it is not kept yet
        (``autoacem_optics.wave.tables``)."""
        if self.columns_table is None:
            raise ValueError("this lamella has no columns table")
        ht_v, aperture = self._probe if self._probe is not None else (300e3, 30e-3)
        return bloch_tables.resolve("columns", self.columns_table, ht_v, aperture_rad=aperture)

    def beam_in_crystal(self, off_a: np.ndarray, off_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the beam points in the crystal's axes, gnomonic about the zone, for a crystal
        ``off_a`` and ``off_b`` radians off its zone the way alpha and beta tilt. The same
        frame as the FluCam look's (``twin_kikuchi.crystal_coordinates``)."""
        zx, zy = np.tan(off_b), np.tan(off_a)
        norm = np.sqrt(1.0 + zx * zx + zy * zy)
        fx, fy = self._first_axis
        dot = (fx * zx + fy * zy) / norm
        across = np.sqrt(1.0 - dot * dot)
        return -dot / across, (zx * fy - zy * fx) / across

    def diffraction_contrast(self, xs: np.ndarray, ys: np.ndarray, aperture_rad: float) -> np.ndarray:
        """What the crystal's turn does to a TEM image over the grid ``xs`` x ``ys``: the share
        of the beam inside the aperture against its average over directions. One off the
        crystal. Where the bent lamella passes a Bragg angle this is a dark line: a bend
        contour."""
        out = np.ones((len(ys), len(xs)))
        if self.rocking_table is None:
            return out
        ht_v = self._probe[0] if self._probe is not None else 300e3
        table = bloch_tables.resolve("rocking", self.rocking_table, ht_v)
        slant = math.cos(self.stage_tilt_rad[0]) * math.cos(self.stage_tilt_rad[1])
        for index, block, s, t in self._each(xs, ys):
            crystal_nm, _ = self.lamellae[index].thickness_nm(s, t)
            along_s, along_t = self.lamellae[index].tilt_mrad(s, t)
            bend_a, bend_b = self._bend_on_stage(index, along_s, along_t)
            off_a = self.stage_tilt_rad[0] + bend_a - math.radians(self.zone_tilt_deg[0])
            off_b = self.stage_tilt_rad[1] + bend_b - math.radians(self.zone_tilt_deg[1])
            x, y = self.beam_in_crystal(off_a, off_b)
            out[block] = table.sample(x, y, crystal_nm * 10.0 / slant, aperture_rad)
        return out

    # -- a place ---------------------------------------------------------------------------------

    def _where(self, x_m: float, y_m: float) -> tuple[int, np.ndarray, np.ndarray] | None:
        """The lamella under a stage point, with the point in its frame; ``None`` off them all."""
        x, y = self._carrier(np.array([x_m]), np.array([y_m]))
        for index, (x0, y0, x1, y1) in enumerate(self._lamella_boxes_carrier()):
            if x0 - _MARGIN_M < x[0] < x1 + _MARGIN_M and y0 - _MARGIN_M < y[0] < y1 + _MARGIN_M:
                s, t = self._local(index, x, y)
                return index, s, t
        return None

    def transmission(self, x_m: float, y_m: float) -> float:
        """The share of a probe at a stage point that reaches the screen: the metal passes none."""
        if float(super().render(np.array([x_m]), np.array([y_m]))[0, 0]) > _OPAQUE_FROM:
            return 0.0
        found = self._where(x_m, y_m)
        if found is None:
            return 1.0
        index, s, t = found
        return float(self.lamellae[index].transmission(s, t)[0])

    def set_stage_tilt(self, alpha_rad: float, beta_rad: float) -> None:
        """The stage's true tilt, from the twin: what the lattice's contrast depends on."""
        self.stage_tilt_rad = (float(alpha_rad), float(beta_rad))

    def _off_zone_rad(self, index: int, s: float, t: float) -> float:
        """How far lamella ``index``'s crystal is off its zone at ``(s, t)``, radians."""
        along_s, along_t = self.lamellae[index].tilt_mrad(np.array([s]), np.array([t]))
        bend_a, bend_b = self._bend_on_stage(index, float(along_s[0]), float(along_t[0]))
        off_a = self.stage_tilt_rad[0] + bend_a - math.radians(self.zone_tilt_deg[0])
        off_b = self.stage_tilt_rad[1] + bend_b - math.radians(self.zone_tilt_deg[1])
        return math.hypot(off_a, off_b)

    def thickness_at(self, x_m: float, y_m: float) -> tuple[float, float, bool]:
        """At a stage point: nanometres of crystal, nanometres of Pt deposit, and whether the
        grid's metal is there instead."""
        if float(super().render(np.array([x_m]), np.array([y_m]))[0, 0]) > _OPAQUE_FROM:
            return 0.0, 0.0, True
        found = self._where(x_m, y_m)
        if found is None:
            return 0.0, 0.0, False
        index, s, t = found
        crystal, deposit = self.lamellae[index].thickness_nm(s, t)
        return float(crystal[0]), float(deposit[0]), False

    def local_tilt_rad(self, x_m: float, y_m: float) -> tuple[float, float]:
        """How the lamella's bend turns the crystal at a stage point, radians about the stage's
        x and y; zero off the lamellae. A lamella on a left flank is the mirror of one on a
        right flank, and its bend is mirrored with it."""
        found = self._where(x_m, y_m)
        if found is None:
            return (0.0, 0.0)
        index, s, t = found
        along_s, along_t = self.lamellae[index].tilt_mrad(s, t)
        bend_a, bend_b = self._bend_on_stage(index, float(along_s[0]), float(along_t[0]))
        return (bend_a, bend_b)

    def lamella_parts(self) -> list[dict[str, tuple[float, float, float, float]]]:
        """Ground truth: each lamella's window, the cap over it and the band on the window's
        bottom edge (``edge``, not the cap), ``(x0, y0, x1, y1)`` in stage metres. Refused on a
        rotated carrier, as ``lamella_boxes`` is."""
        out = []
        for index, (x0, y0, x1, y1) in enumerate(self.lamella_boxes):
            lamella, right = self.lamellae[index], self._lamella_side[index] > 0
            up = self._cap_way[index] > 0
            parts = {}
            boxes = (("window", lamella.window_box), ("cap", lamella.cap_box), ("edge", lamella.edge_box))
            for name, (s0, t0, s1, t1) in boxes:
                xa, xb = (x0 + s0, x0 + s1) if right else (x1 - s1, x1 - s0)
                ya, yb = (y0 + t0, y0 + t1) if up else (y1 - t1, y1 - t0)
                parts[name] = (xa, ya, xb, yb)
            out.append(parts)
        return out


__all__ = ["DEPOSIT", "CrystalSlab", "Lamella", "LamellaHalfGrid"]
