"""A seeded specimen world from ``autoacem_scene`` behind the twin's sample (DESIGN §3.38).

The twin asks a sample for pictures on separable axes (pixel centres in the specimen frame,
metres) and, here as on the wave path, for each detector's share of the beam: the electrons a
dwell delivers make the counts (dose-true). A scene world renders a material map (per-phase
amounts, the opaque share, labelled instances) on a square grid; this wraps one so the twin can
scan it, and keeps its labels as the twin's truth.

* **Where.** The world's own coordinates, plus the sample's mount offset, are the specimen frame;
  the carrier's rotation turns the grid.
* **Pixels.** A grid has one pixel size. Under a tilt the twin's two pitches differ (the specimen
  frame is the stage divided by the cosines), so the world is rendered at the finer pitch and
  read back on the twin's axes, bilinearly. A pitch finer than ``MIN_PIXEL_M`` is drawn the same
  way at that floor: the field is the one asked, and the picture no sharper than 0.5 nm.
* **The signal.** Each detector's share is the scene's physics (``imaging.stem_expected``: the
  phase tables with plural scattering, the crystal's contours), for the twin's high tension,
  convergence and the detector's angles at the camera length. The twin's probe blur, drift, scan
  noise and counting noise follow as for any sample.
* **The truth.** ``instances`` lists the labelled objects in a field (carrier, posts, lamellae,
  thin windows, Pt caps, welds, redeposition, contamination...), each with its box in the specimen
  frame. A scorer reads it; an operator never does.
* **Which world.** The scene spec's ``world``: ``fib_half_grid`` (the default: a FIB lift-out
  half grid and its lamellae), ``films_on_grid`` (a TEM grid with support and 2D films: graphene,
  TMDs, their flakes, folds, scrolls, bubbles, residue) or ``particles_on_film`` (particles,
  nanosheets and their habits on a support film). The rest of the spec is that world's.

* **TEM.** ``tem_maps`` gives the twin's TEM path (``twin_tem_content``) each scene phase as a
  phase of its own composition (atoms per square angstrom per nm, or per layer for a 2D crystal:
  the scene's convention is the twin's), on each pixel's open share, and what stops the beam.
  The twin's optics, aperture and camera do the rest, so a TEM image is mass-thickness contrast:
  a crystal's diffraction (SAED, bend contours) is not carried, and a particle smaller than a
  pixel is its volume spread over the pixel.

* **Damage at dose.** The twin gives the sample the dose that damages (``dose_e_a2``, e/A^2 at
  the view's places: a park's and an exposure's always, imaging's only with
  ``dose_from_imaging``, DESIGN §3.38), and ``twin_damage`` says what that did: graphene's
  carbon and MoS2's bottom sulfur knocked out (from physics, at the twin's high tension), a
  beam-sensitive crystal's share left (its critical dose). Knocked-out atoms leave the view's
  signal (on the STEM shares their element's part of a phase's, weighted ``Z ** 1.64``; in TEM
  exactly); the truth gives each object the dose the account booked on it
  (``account_e_a2``, damaging or not) and its state.

Not yet: SAED and the crystals' diffraction, the FluCam look and the zone (the trial's lamella
keeps those, ``twin_lamella``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from autoacem_scene import imaging
from autoacem_scene.materials import CRITICAL_DOSE_E_A2, PHASES
from autoacem_scene.types import Grid, StemDetector, StemOptics
from autoacem_scene.worlds.fib_half_grid import FibHalfGrid
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid
from autoacem_scene.worlds.particles_on_film import ParticlesOnFilm

from . import twin_damage
from .tem_optics import Phase

#: The finest pitch a scene world is asked to draw, metres: below it a view would need the atomic
#: regime, which this wrapper does not draw (the trial's lamella does, DESIGN §3.35).
MIN_PIXEL_M = 0.5e-9
#: A HAADF detector's signal per atom goes about as Z to this (Krivanek et al., Nature 464, 571
#: (2010)): what a knocked-out element takes from a phase's STEM share.
HAADF_Z_POWER = 1.64
#: The labels whose material is the world's film phase.
_FILM_CLASSES = ("film_", "flake", "stack", "domain", "fold", "scroll", "bubble")
#: The worlds a scene sample may be, by the spec's ``world``.
WORLDS = {
    "fib_half_grid": FibHalfGrid,
    "films_on_grid": FilmsOnGrid,
    "particles_on_film": ParticlesOnFilm,
}


class SceneHalfGrid:
    """A specimen drawn by one of ``autoacem_scene``'s seeded worlds (``WORLDS``; the FIB lift-out
    half grid unless the spec's ``world`` says otherwise)."""

    def __init__(
        self,
        seed: int,
        spec: Mapping[str, Any] | None = None,
        *,
        ht_v: float,
        alpha_rad: float,
        mount_m: tuple[float, float] = (0.0, 0.0),
        rotation_rad: float = 0.0,
    ) -> None:
        spec = dict(spec or {})
        name = str(spec.pop("world", "fib_half_grid"))
        if name not in WORLDS:
            raise ValueError(f"scene world {name!r} is not one of {sorted(WORLDS)}")
        self.world_name = name
        self.world = WORLDS[name](int(seed), spec)
        self._tem_phases: dict[str, Phase] = {}
        #: The dose that damages each place, e/A^2, on the specimen frame's separable axes: the
        #: twin's account by its one rule (``TwinMicroscope._dose_damages``). None: no damage.
        self.dose_e_a2: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
        #: The dose the account booked on each place, damaging or not: what the truth reports
        #: as an object's ``dose_e_a2``. None: the damaging dose stands in for it.
        self.account_e_a2: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
        self.ht_v = float(ht_v)
        self.alpha_rad = float(alpha_rad)
        self.mount_m = (float(mount_m[0]), float(mount_m[1]))
        if rotation_rad != 0.0:
            # The read-back and the truth's boxes take the grid's axes as the frame's; a turned
            # carrier needs both turned with it (not built).
            raise NotImplementedError("a scene half grid is mounted unturned (carrier_rotation_rad 0)")
        self.rotation_rad = 0.0

    # -- geometry ---------------------------------------------------------------------------

    def _grid(self, xs: np.ndarray, ys: np.ndarray) -> tuple[Grid, bool]:
        """The square grid that covers the twin's axes, and whether it is the twin's own. It is
        the twin's own only when its pitch is square and no finer than ``MIN_PIXEL_M``; otherwise
        the grid covers the same axes at the drawable pitch and is read back on them
        (``_on_axes``), so the field drawn is always the field asked, never a larger one."""
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        dx = float(xs[1] - xs[0]) if len(xs) > 1 else float(ys[1] - ys[0]) if len(ys) > 1 else 1e-6
        dy = float(ys[1] - ys[0]) if len(ys) > 1 else dx
        cx = 0.5 * (xs[0] + xs[-1]) - self.mount_m[0]
        cy = 0.5 * (ys[0] + ys[-1]) - self.mount_m[1]
        if math.isclose(dx, dy, rel_tol=1e-9) and dx >= MIN_PIXEL_M:
            return Grid(len(xs), len(ys), dx, cx, cy, self.rotation_rad), True
        pixel = max(min(dx, dy), MIN_PIXEL_M)
        nx = math.ceil((xs[-1] - xs[0]) / pixel) + 2
        ny = math.ceil((ys[-1] - ys[0]) / pixel) + 2
        return Grid(nx, ny, pixel, cx, cy, self.rotation_rad), False

    def _on_axes(self, image: np.ndarray, grid: Grid, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """``image`` (on ``grid``) read back at the twin's pixel centres, bilinearly."""
        gx = grid.center_x_m + (np.arange(grid.nx) - 0.5 * (grid.nx - 1)) * grid.pixel_m
        gy = grid.center_y_m + (np.arange(grid.ny) - 0.5 * (grid.ny - 1)) * grid.pixel_m
        lx = np.asarray(xs, dtype=float) - self.mount_m[0]
        ly = np.asarray(ys, dtype=float) - self.mount_m[1]
        rows = np.array([np.interp(lx, gx, row) for row in image])
        return np.array([np.interp(ly, gy, col) for col in rows.T]).T

    # -- damage at dose -----------------------------------------------------------------------

    def _dose_on(
        self, grid: Grid, which: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    ) -> np.ndarray | None:
        """The damaging dose (or ``which``) at a world grid's pixel centres, e/A^2 (ny, nx); None
        without an account or a dose."""
        which = self.dose_e_a2 if which is None else which
        if which is None:
            return None
        gx = grid.center_x_m + (np.arange(grid.nx) - 0.5 * (grid.nx - 1)) * grid.pixel_m
        gy = grid.center_y_m + (np.arange(grid.ny) - 0.5 * (grid.ny - 1)) * grid.pixel_m
        dose = which(gx + self.mount_m[0], gy + self.mount_m[1])
        return dose if np.any(dose > 0.0) else None

    def _knocked_out(self, material: Any, grid: Grid) -> dict[str, np.ndarray]:
        """Each knock-on phase in the view: the share of its leaving element gone (ny, nx)."""
        dose = self._dose_on(grid)
        if dose is None:
            return {}
        return {
            key: twin_damage.lost_share(key, dose, self.ht_v)
            for key in material.amounts
            if key in twin_damage.KNOCK_ON
        }

    # -- what the twin asks -----------------------------------------------------------------

    def detector_fraction(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        detector: str,
        detectors: Sequence[Any],
        camera_length_m: float,
    ) -> np.ndarray:
        """The share of the beam that reaches ``detector`` at each pixel, float64 (ny, nx)."""
        geometry = next((g for g in detectors if g.name == detector), None)
        if geometry is None:
            raise KeyError(f"no detector {detector!r}; the twin's are {[g.name for g in detectors]}")
        inner, outer = geometry.angles_at(camera_length_m)
        optics = StemOptics(
            ht_v=self.ht_v,
            alpha_rad=self.alpha_rad,
            detectors=(StemDetector(detector, float(inner), float(outer)),),
            current_a=1.602176634e-19,  # one electron a pixel: the expectation is the share
            dwell_s=1.0,
        )
        grid, own = self._grid(xs, ys)
        material = self.world.render(grid)
        for key, lost in self._knocked_out(material, grid).items():
            kept = twin_damage.signal_kept(key, PHASES[key].composition, lost, HAADF_Z_POWER)
            amount = material.amounts[key]
            material.amounts[key] = (np.asarray(amount).reshape(lost.shape) * kept).astype(
                amount.dtype
            ).reshape(amount.shape)
        share = np.asarray(
            imaging.stem_expected(material, optics, phases=self.world.phases())[detector],
            dtype=np.float64,
        )
        return share if own else self._on_axes(share, grid, xs, ys)

    def render(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """The world's opaque share: what a caller that asks for no detector is shown."""
        grid, own = self._grid(xs, ys)
        material = self.world.render(grid)
        opaque = material.opaque
        image = (
            np.zeros((grid.ny, grid.nx))
            if opaque is None
            else np.asarray(opaque, dtype=np.float64).reshape(grid.ny, grid.nx)
        )
        return image if own else self._on_axes(image, grid, xs, ys)

    def _tem_phase(self, key: str, part: str = "") -> Phase:
        """The twin's phase for a scene phase: its own composition, by mass-thickness. ``part``
        "leaves" is only a knock-on phase's leaving element, "stays" the rest."""
        name = f"{key}/{part}" if part else key
        if name not in self._tem_phases:
            scene = PHASES[key]
            composition = tuple((int(z), float(n)) for z, n in scene.composition)
            if part:
                leaving = twin_damage.KNOCK_ON[key].z
                composition = tuple(
                    (z, n) for z, n in composition if (z == leaving) == (part == "leaves")
                )
            self._tem_phases[name] = Phase.amorphous(
                f"scene {name}",
                composition,
                note=f"{key} from the scene world by mass-thickness ({scene.kind}, its "
                "diffraction not modelled)",
            )
        return self._tem_phases[name]

    def tem_maps(
        self, xs: np.ndarray, ys: np.ndarray, *, resolve_gradient: bool = False
    ) -> tuple[list[tuple[Phase, np.ndarray]], np.ndarray]:
        """The phases over the twin's axes for its TEM path, and what stops the beam outright:
        each scene phase's amount (nm, or layers) on the pixel's open share."""
        grid, own = self._grid(xs, ys)
        material = self.world.render(grid)
        shape = (grid.ny, grid.nx)
        opaque = (
            np.zeros(shape)
            if material.opaque is None
            else np.clip(np.asarray(material.opaque, dtype=np.float64).reshape(shape), 0.0, 1.0)
        )
        open_share = 1.0 - opaque
        knocked = self._knocked_out(material, grid)
        phases = []
        for key, amount in material.amounts.items():
            here = np.asarray(amount, dtype=np.float64).reshape(shape) * open_share
            if not np.any(here > 0.0):
                continue
            parts = [(self._tem_phase(key), here)]
            if key in knocked:  # what stays, and the leaving element's share that is left
                parts = [
                    (self._tem_phase(key, part), here * (1.0 - knocked[key] if part == "leaves" else 1.0))
                    for part in ("stays", "leaves")
                ]
            for phase, amount_here in parts:
                if np.any(amount_here > 0.0):
                    phases.append((phase, amount_here if own else self._on_axes(amount_here, grid, xs, ys)))
        return phases, opaque if own else self._on_axes(opaque, grid, xs, ys)

    def instances(
        self, center_m: tuple[float, float], fov_m: float, px: int = 256
    ) -> list[dict[str, Any]]:
        """Truth: the labelled objects in a square field, each with its box in the specimen frame."""
        pixel = float(fov_m) / int(px)
        grid = Grid(
            int(px), int(px), pixel, center_m[0] - self.mount_m[0], center_m[1] - self.mount_m[1],
            self.rotation_rad,
        )  # fmt: skip
        material = self.world.render(grid)
        # What the account booked here, and what of it damaged: equal on a world whose imaging
        # damages, and the second only a park's or an exposure's on one whose imaging does not.
        dose = self._dose_on(grid, self.account_e_a2)
        damaging = self._dose_on(grid) if self.account_e_a2 is not None else dose
        film = getattr(getattr(self.world, "spec", None), "film_phase", None)
        out = []
        for inst in material.instances:
            pixels = np.asarray(inst.pixels)
            if not pixels.size:
                continue
            attrs = {k: v for k, v in inst.attrs.items() if isinstance(v, (int, float, str))}
            if dose is not None:
                here = float(np.median(dose.ravel()[pixels]))
                attrs["dose_e_a2"] = here
                hurt = 0.0 if damaging is None else float(np.median(damaging.ravel()[pixels]))
                phase = attrs.get("phase") or attrs.get("material")
                if phase is None and film and str(inst.cls).startswith(_FILM_CLASSES):
                    phase = film
                if phase:
                    attrs.update(twin_damage.phase_state(str(phase), hurt, self.ht_v, CRITICAL_DOSE_E_A2))
            i, j = np.divmod(pixels, grid.nx)
            x = grid.center_x_m + (j - 0.5 * (grid.nx - 1)) * pixel + self.mount_m[0]
            y = grid.center_y_m + (i - 0.5 * (grid.ny - 1)) * pixel + self.mount_m[1]
            out.append({
                "id": int(inst.id),
                "parent_id": int(inst.parent_id),
                "cls": str(inst.cls),
                "box_m": [float(x.min()), float(y.min()), float(x.max()), float(y.max())],
                "pixels": int(pixels.size),
                "attrs": attrs,
            })  # fmt: skip
        return out


__all__ = ["MIN_PIXEL_M", "WORLDS", "SceneHalfGrid"]
