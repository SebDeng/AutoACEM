"""The trial's lamella with its geometry from the scene's FIB process (DESIGN §3.38).

``twin_lamella.Lamella`` draws a lamella to sizes measured on a real one: rectangles,
straight walls, a painted jag. This keeps its contract (``parts``, ``thickness_nm``, ``haadf``,
``transmission``, ``tilt_mrad``, the boxes) and takes the geometry from one lamella of the scene
world's FIB process (``autoacem_scene``, ``thinning_model: fib``), built to the measured size:
the window's thickness from the thinning's direction, tilt error and end point, its walls along
the ion beam at the lamella's turn on the post, the bottom edge worn back and jagged with a lip
along it, the unthinned end at the post, and whatever the thinning broke through.

* **Frames.** The trial's lamella frame (``s`` out from its inner end, ``t`` up from the bottom
  edge, the cap at the top) is the slab's as ``s_slab = s - inner`` and ``q = along - t``.
* **Parts.** Window is the material in a window's box below the cap and above the bottom edge's
  band; edge is that band (the lip and the jags: what the column's grainy band is); cap is the
  cap over the window's span; rim is the rest. What broke through is no part.
* **Levels.** The trial's own (``LamellaSpec``'s mass-thickness levels on the process's
  thicknesses, capped at the rims' measured levels), so the judge's and the tools'
  calibrations hold.
* **Borrowed.** The textures, the particles on the interface, the columns and the bend are a
  trial ``Lamella``'s of the same seed: functions of the place, not of the geometry.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from autoacem_scene.worlds.fib_half_grid import (
    FibHalfGrid,
    _fib_edge_line,
    _fib_nm,
    _in_box,
)

from ..config import LamellaSpec
from .twin_lamella import Lamella

_UM = 1e-6
#: The FIB process of the trial's lamella: an AutoTEM-like draw (DESIGN §3.38, "What AutoTEM
#: does") whose window is the thickness the trial's levels were calibrated on, 140 nm under the
#: cap and 60 nm at the bottom edge (faces closing in by 0.42 deg a side), a measured turn on
#: the post, worn edge and attachment, the band on the bottom edge as measured
#: (``LamellaSpec.edge_band_m``, 0.11 um, its edge 25 nm rms off a line), and the trial's rims.
PROCESS: dict[str, Any] = {
    "thinning_model": "fib",
    "lamella_phase": "SrTiO3",
    "fib_inverted_fraction": 0.0,
    "fib_tilt_error_deg": [0.42, 0.42],
    "fib_endpoint_error_nm": [0.0, 0.0],
    "window_nm": [60.0, 60.0],
    "window_min_nm": 5.0,
    "window_steps": [0, 0],
    "fib_bottom_open_fraction": 1.0,
    "fib_mount_rotation_deg": [4.5, 4.5],
    "fib_recess_um": [0.45, 0.45],
    "fib_corner_um": [0.2, 0.2],
    "fib_edge_jag_um": [0.025, 0.025],
    "fib_edge_jag_period_um": [0.1, 0.1],
    "fib_lip_um": [0.11, 0.11],
    "fib_lip_nm": [200.0, 200.0],
    "fib_attachment_nm": [4500.0, 4500.0],
    "fib_attachment_gap_um": [0.0, 0.0],
    "curtain_fraction": 0.0,
    "lamella_frame_nm": [2000.0, 2000.0],
}


def _world_spec(params: LamellaSpec, out_m: float, along_m: float, inner_m: float) -> dict:
    """A scene spec whose one lamella is the measured size, its window where the trial's is:
    ``rim_m[0]`` out from the lamella's inner end, ``window_m`` across and run out to the bottom edge,
    the cap ``cap_m`` deep, the far rim ``rim_m[1]``."""
    wall = params.rim_m[1] / _UM
    # The scene places a window ``overlap + wall + margin`` out from the flank; with no margin
    # the slab laps ``rim0 - wall`` onto the post. The rest of the trial's lap lies under the
    # post's metal, which wins there anyway.
    overlap = params.rim_m[0] / _UM - wall
    if overlap <= 0.0:
        raise ValueError("the trial's post-side rim must be wider than its far rim")
    return {
        **PROCESS,
        "lamella_count": [1, 1],
        "lamella_missing_fraction": 0.0,
        "lamella_cap_far_fraction": 0.0,
        "lamella_angle_spread_deg": 0.0,
        "lamella_dz_um": [0.0, 0.0],
        "lamella_reach_um": [(out_m - inner_m) / _UM] * 2,
        "lamella_extent_um": [along_m / _UM] * 2,
        "lamella_weld_overlap_um": [overlap, overlap],
        "lamella_frame_wall_um": [wall, wall],
        "window_margin_um": 0.0,
        "cap_band_um": [params.cap_m / _UM] * 2,
        "window_count": [1, 1],
        "window_width_um": [params.window_m[0] / _UM] * 2,
        "window_length_um": [params.window_m[1] / _UM] * 2,
        "needle_stub_fraction": 0.0,
        "redeposition_fraction": 0.0,
        "lamella_contamination_mean": 0.0,
    }


class SceneLamella:
    """A trial lamella of ``out`` by ``along`` metres whose geometry is the FIB process's;
    ``inner_m`` of it laps onto the post. ``process`` overrides the scene spec's process."""

    natural_size = staticmethod(Lamella.natural_size)

    def __init__(
        self,
        params: LamellaSpec,
        out_m: float,
        along_m: float,
        seed: int,
        inner_m: float = 0.0,
        process: dict[str, Any] | None = None,
    ) -> None:
        self.params = params
        self.inner_m, self.out_m, self.along_m = float(inner_m), float(out_m), float(along_m)
        self._borrowed = Lamella(params, out_m, along_m, seed, inner_m)
        spec = {**_world_spec(params, out_m, along_m, inner_m), **(process or {})}
        self.world = FibHalfGrid(int(seed), spec)
        if len(self.world.lamellae) != 1:
            raise ValueError("the scene world found no place for the lamella")
        self.slab_lamella = self.world.lamellae[0]
        self._least = self.world.spec.window_min_nm

    # -- frames and parts -------------------------------------------------------------------

    def _slab(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, t = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64))
        return s - self.inner_m, self.along_m - t

    def _regions(self, s: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """Each place's process thickness (nm, flat), and which part it is (flat masks)."""
        L = self.slab_lamella
        sc, qc = self._slab(s, t)
        shape = sc.shape
        sc, qc = sc.ravel(), qc.ravel()
        _, _, s0, s1, depth = L.slab()
        inside = (sc > s0) & (sc < s1) & (qc > 0.0) & (qc < depth)
        nm = np.zeros(sc.size)
        if inside.any():
            nm[inside] = _fib_nm(L, sc[inside], qc[inside], (0.0, 0.0), self._least, True)
        body = nm > 0.0
        win = L.windows[0]
        boxed = _in_box(L, win, sc, qc)
        found = _fib_edge_line(L, sc, qc, (0.0, 0.0))
        band = max(win.get("lip", 0.0), self.params.edge_band_m)
        near_edge = np.zeros(sc.size, dtype=bool) if found is None else (found[0] - qc) < band
        capped = qc < L.cap_band
        over = (sc >= win["s0"]) & (sc <= win["s1"])
        cap = body & capped & over
        edge = body & boxed & near_edge & ~capped
        window = body & boxed & ~near_edge & ~capped
        rim = body & ~(cap | edge | window)
        return {
            "shape": shape, "nm": nm, "capped": capped, "cap": cap, "edge": edge,
            "window": window, "rim": rim,
        }  # fmt: skip

    def parts(self, s: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
        """How much of each place is window, the band on its bottom edge, cap and rim."""
        r = self._regions(s, t)
        return {
            k: r[k].reshape(r["shape"]).astype(np.float64) for k in ("window", "edge", "cap", "rim")
        }

    @property
    def interface_t(self) -> float:
        """Where the cap meets the crystal: the original sample surface, straight."""
        return self.along_m - self.slab_lamella.cap_band

    @property
    def window_box(self) -> tuple[float, float, float, float]:
        """The thin window, ``(s0, t0, s1, t1)``, at the cap (the walls lean with the beam)."""
        L, win = self.slab_lamella, self.slab_lamella.windows[0]
        band = max(win.get("lip", 0.0), self.params.edge_band_m)
        t0 = L.fib["recess"] + 2.0 * L.fib["jag"] + band
        return (win["s0"] + self.inner_m, t0, win["s1"] + self.inner_m, self.interface_t)

    @property
    def cap_box(self) -> tuple[float, float, float, float]:
        """The cap over the window, ``(s0, t0, s1, t1)``."""
        s0, _, s1, t1 = self.window_box
        return (s0, t1, s1, self.along_m)

    @property
    def edge_box(self) -> tuple[float, float, float, float]:
        """The band on the window's bottom edge, ``(s0, t0, s1, t1)``: not the cap. Under the
        process it lies on the worn-back edge, with vacuum below it, not on the lamella's own
        bottom edge."""
        win = self.slab_lamella.windows[0]
        band = max(win.get("lip", 0.0), self.params.edge_band_m)
        s0, t0, s1, _ = self.window_box
        return (s0, t0 - band, s1, t0)

    # -- what each place is -------------------------------------------------------------------

    def thickness_nm(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nanometres of crystal and of the cap's deposit at each place: the process's
        thickness below the cap and the cap's (thinned with the window over it)."""
        r = self._regions(s, t)
        crystal = np.where(r["capped"], 0.0, r["nm"]).reshape(r["shape"])
        deposit = np.where(r["capped"], r["nm"], 0.0).reshape(r["shape"])
        return crystal, deposit

    def haadf(
        self,
        s: np.ndarray,
        t: np.ndarray,
        pixel_m: float = 0.0,
        visibility: float = 0.0,
        terms: list[tuple[int, int, complex]] | None = None,
        plane_g_per_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """What the HAADF detector reads, as a share of its full signal, on the trial's levels:
        the crystal ``haadf_per_nm`` on its thickness, up to the rims' measured levels (the
        post's side and the far end's), the window with its own texture and columns, the cap
        and the band with the cap's grain, the particles on the interface."""
        p, b = self.params, self._borrowed
        r = self._regions(s, t)
        shape = r["shape"]
        s_all, t_all = (
            a.ravel() for a in np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
        )
        s0, _, s1, _ = self.window_box
        rim_level = np.where(s_all < 0.5 * (s0 + s1), p.rim_haadf[0], p.rim_haadf[1])
        # The crystal below the cap, and under the cap over the rims (white there, light grey over
        # the window).
        crystal = (~r["capped"] & (r["nm"] > 0.0) & ~r["edge"]) | (r["capped"] & r["rim"])
        signal = np.where(crystal, np.minimum(p.haadf_per_nm * r["nm"], rim_level), 0.0)
        win = r["window"]
        if win.any():
            signal[win] *= 1.0 + b.window_texture(s_all[win], t_all[win], pixel_m)
            columns = b.columns(s_all[win], t_all[win], pixel_m, visibility, terms, plane_g_per_m)
            if columns is not None:
                signal[win] *= np.clip(columns, 0.0, None)
        # The cap over the window, light grey; over the rims it adds to them, white.
        deposit = np.where(r["cap"], p.cap_haadf, 0.0)
        deposit = deposit + np.where(r["capped"] & r["rim"], p.cap_haadf, 0.0)
        deposit = deposit + np.where(r["edge"], p.edge_haadf, 0.0)
        on = deposit > 0.0
        if on.any():
            grain = 1.0 + b.cap_texture(s_all[on], t_all[on], pixel_m)
            signal[on] += deposit[on] * np.clip(grain, 0.0, None)
        signal = signal + b.particles(s_all, t_all) * p.particle_haadf
        return signal.reshape(shape)

    def transmission(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The share of the probe that still reaches the screen."""
        crystal, deposit = self.thickness_nm(s, t)
        mfp_crystal, mfp_deposit = self.params.mean_free_path_nm
        return np.exp(-crystal / mfp_crystal - deposit / mfp_deposit)

    # -- borrowed: functions of the place -----------------------------------------------------

    def tilt_mrad(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._borrowed.tilt_mrad(s, t)

    def particles(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self._borrowed.particles(s, t)

    def texture(self, s, t, pixel_m: float = 0.0, which: str = "cap") -> np.ndarray:
        return self._borrowed.texture(s, t, pixel_m, which)

    def cap_texture(self, s, t, pixel_m: float = 0.0) -> np.ndarray:
        return self._borrowed.cap_texture(s, t, pixel_m)

    def window_texture(self, s, t, pixel_m: float = 0.0) -> np.ndarray:
        return self._borrowed.window_texture(s, t, pixel_m)

    def columns(self, s, t, pixel_m: float = 0.0, visibility: float = 1.0, terms=None, plane_g_per_m=None):
        return self._borrowed.columns(s, t, pixel_m, visibility, terms, plane_g_per_m)


__all__ = ["PROCESS", "SceneLamella"]
