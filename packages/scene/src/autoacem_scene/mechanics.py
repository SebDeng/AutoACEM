"""Thin-plate mechanics of a stressed FIB lamella: out-of-plane deflection and local tilt.

Why this exists: a thinned FIB lamella is not flat. Its bend contours (the dark
bands an operator sees sweep across a crystalline window as the stage tilts)
follow the local tilt of the lattice, and that tilt follows from how the lamella
bends under the stresses milling and mounting leave in it: the amorphous damage
layers on its faces, the Pt/C cap, the weld to the post. Gravity
is negligible: a 100 nm x 10 um Si cantilever sags ~0.2 pm under its own weight
(:func:`cantilever_gravity_deflection`), while a net damage-layer mismatch of
1-5 nm at 0.5-1 GPa bends it to radii of tens to hundreds of micrometres
(:func:`stoney_curvature`), i.e. degrees of tilt across a 10 um lamella against
Bragg angles of 0.15-0.3 degrees. So the tilt field is computed here from the
stresses, not painted, and a caller turns it into bend contours.

The model, and why each choice:

- **Kirchhoff plate with eigen-curvature.** A stressed layer bonded to one face
  makes the plate want to curve (Stoney); where that wanted curvature cannot be
  realised (a clamp, a stiffer neighbour, a change of thickness) the plate
  carries bending stress. The deflection ``w`` minimises the bending energy of
  the mismatch between the actual and the wanted (eigen-) curvature,
  ``1/2 int D [ (k - k0) : (k - k0) ]_nu dA`` with the isotropic plate's
  ``nu``-coupled norm and ``D = E t^3 / (12 (1 - nu^2))`` from the LOCAL
  thickness. Free edges need no special code: they are where the energy has no
  terms, and the discrete minimiser meets the free-edge conditions on its own.
- **Loads as eigen-curvature.** Damage layers (front/back face stress and
  thickness, each a scalar or a per-pixel map, since a 30 kV frame and a
  2-5 kV polished window carry layers about ten times apart): Stoney's
  curvature ``6 sigma h / (M t^2)``, ``M = E / (1 - nu)``, with the local
  thickness, so a thin window wants to curve about ``(t_frame / t_window)^2``
  times more than its frame (times ``1 - h / t``, the layer's lever inside the
  thickness: exact for a layer as stiff as the plate, and bounded where a wedge
  thins to the layer itself). Non-uniform milling: a smooth seeded random field
  (fixed in physical units, so the solver's pixel resolves it, never redraws it)
  of the front-minus-back force mismatch ``Delta(sigma h)`` in N/m (1 nm at
  1 GPa is 1 N/m), turned into curvature by the same local-thickness lever, so
  it bends a thin window as much more than its frame as a real mismatch does.
  Deposits on a face (a protective or weld deposit): a stressed layer at a lever
  arm ``e`` from the mid-plane, eigen-moment ``m = sigma h e`` per unit length,
  eigen-curvature ``m / (D (1 + nu))``; where the deposit ends this is exactly a
  line moment on the plate around it. Anything else (a measured map, a uniaxial
  test load) can be given directly as eigen-curvature.
- **The Pt/C cap is not a face layer.** On a lift-out lamella the cap is a band
  along the top edge that runs through the lamella's thickness, centred on the
  mid-plane when thinning was symmetric. Its moment is ``sigma h e`` with ``e``
  its centroid's offset from the window mid-plane (``Deposit(lever_m=e)``,
  often ~0); its real action is the in-plane force it puts into the lamella
  under it, which enters as ``prestress_pa`` (a per-pixel map, or a uniaxial
  ``(sxx, syy)`` pair: a cap along x pushes along x). Computing that map is a
  plane-stress problem this module does not solve yet (Integration notes).
- **Membrane coupling and buckling, computed.** The in-plane membrane force
  enters through the geometric stiffness ``G`` (``1/2 sum N (dw)^2``):
  compression from the damage layers in thin windows a thicker frame holds
  (``N ~ sigma h - t sum(sigma h) / sum(t)`` per pixel over each connected
  piece, the frame's common strain; an estimate this module makes when
  ``layer_prestress`` is on), plus the caller's ``prestress_pa``. A window
  thinned more from one side has its mid-plane offset from the frame's
  (``midplane_offset_m``, ``z0``): the membrane force then acts eccentrically,
  which is the initial imperfection ``G z0`` on the right-hand side. The
  linearised stability problem ``G phi = mu K phi`` (``K`` the bending
  stiffness) is solved for its largest ratios ``mu = sigma / sigma_cr``. Below
  critical (every computed ``mu < 1``) the deflection solves
  ``(K - G) w = b + G z0``, which amplifies every mode and lets tension
  stiffen. Above critical, the bending solution (``K w = b + G z0``) carries the
  computed modes at the amplitude of the single-mode von Karman equation
  ``(1 - mu) a + a^3 / (c t)^2 = a_b`` (``a_b``: the bending solution's
  projection on the mode), whose stable root is the post-buckling amplitude
  ``c t sqrt(mu - 1)`` without an imperfection, its sign set by the bending or,
  when there is none, by a seed; the computed modes get this nonlinear
  amplitude below critical too (it saturates the linear ``a_b / (1 - mu)``
  near critical). ``c = 2 / sqrt(3)`` is exact for a misfit-driven
  (displacement-controlled) clamped-clamped strip in its first mode: the excess
  length ``(eps - eps_cr)`` is taken up by a ``1 - cos`` wave of amplitude ``a``,
  ``a^2 pi^2 / (4 b^2) = eps - eps_cr``, with ``eps_cr = pi^2 t^2 / (3 b^2)``.
  Plates under other edge conditions differ by order-one factors. No wave may
  exceed what its own misfit can feed (``2 pi sqrt(eps) / k``), a bound that
  only soft spurious modes reach. The modes come from a block (LOBPCG-type)
  iteration on ``K^-1 G`` with the factorization, started from ``K^-1`` of the
  compression field; it stops when the ratios change by under ``eig_tol``
  (2%: ~0.1% left in the ratios, a few per cent in the shapes). The
  sub-critical solve is conjugate gradients preconditioned by ``K^-1`` with
  the computed modes deflated, so it converges in a few steps.
  ``buckling_modes=0`` switches the membrane coupling off (pure bending).
- **Solver.** The discrete energy's stiffness matrix is assembled as stencil
  coefficient arrays (13-point, from the curvature differences), then factored
  exactly by block LDL^T along the grid's long axis (blocks are lines of the
  short axis; the 4th-order stencil makes the matrix block-pentadiagonal, and
  the k <-> k+2 coupling is diagonal, which keeps each step at one m x m inverse
  and two products). That factorization preconditions conjugate gradients on
  the matrix-free stencil operator, which then converges at once and only
  guards against rounding. Why direct rather than multigrid: a thickness ratio
  of 100 between frame and window is a rigidity ratio of 10^6, which defeats
  simple smoothers but costs a direct factorization nothing; and the factor is
  reused by the buckling eigen-solve and the sub-critical solve (a few block
  solves). Cost ~ n_long * n_short^3 and memory ~ 24 n_long n_short^2 bytes
  (100 MB at 128 x 256; ``max_factor_bytes``, 1 GiB by default, refuses a grid
  that would need more, e.g. a 1024 x 1024 view map at ~25 GB). Timings: see
  the speed test (``-m slow``) and :func:`solve_plate`. Solve on a mechanics
  grid and interpolate the smooth tilt field to the view.

Conventions (and sources):

- Arrays are ``(ny, nx)`` on a lamella-local grid, ``array[i, j]`` row ``i``
  (+y), column ``j`` (+x), square pixels of ``pixel_m``; the plate normal is
  +z, and the **front** face is the one at +z. Which face meets the beam is the
  caller's (the world's) business.
- ``w_m`` is the mid-surface deflection along +z in metres; ``tilt_x_rad`` is
  ``arctan(dw/dx)`` (the surface rises along +x when positive), ``tilt_y_rad``
  likewise (central differences inside, second-order one-sided ones at free
  edges); ``mean_curvature`` is ``(w_xx + w_yy) / 2`` in 1/m, positive for a
  bowl that opens toward +z. A tensile layer on the front face makes positive
  curvature (the front face shortens and turns concave); a compressive one
  (Ga-implanted amorphous Si) negative.
- Stress is tensile-positive, in Pa; a compressive prestress is negative.
  Membrane forces are N/m (stress times the local thickness).
- A pixel is plate where ``inside`` is set and its thickness is finite and
  positive, plus every ``clamp`` pixel. Clamp pixels are rigid: held at
  ``w = 0`` with zero slope at their outer pixel edge, whatever the clamp's
  width (beyond a clamp pixel the post continues, so a missing neighbour is
  taken as held too; a one-pixel clamp is not a hinge), and they report zero
  tilt and curvature. Eigen-curvature loads then come out exact in tilt (``w``
  is offset by ``-k0 h^2 / 8``, the first free pixel being held at zero), and
  transverse loads converge at second order in the pixel.
- A connected piece of plate that touches no clamp is free: it is held by three
  pins (a statically determinate support, which carries no reaction from a
  self-equilibrated load) and its deflection is returned relative to its own
  least-squares plane, since only the stage sets its absolute tilt.
- Outside the plate every returned array is 0.
- Materials: isotropic. Cubic crystals get their Voigt-Reuss-Hill aggregate
  modulus (:func:`isotropic_from_cubic`); a real lamella's in-plane modulus
  depends on its orientation (Si: 130 GPa along <100> to 188 GPa along <111>,
  Hopcroft, Nix & Kenny, J. Microelectromech. Syst. 19, 229 (2010)).

Limits, stated so nobody mistakes them for physics:

- Small deflection (linear Kirchhoff). A doubly curved shape needs membrane
  strain that linear theory leaves out; once the sagitta of the bending
  solution's Gaussian curvature across the plate approaches the thickness, a
  real plate curls more cylindrically than this solution
  (``info["gaussian_sagitta_over_thickness"]`` says how close a solution is: a
  free disc bifurcates to a cylinder near 1.8, ``kappa R^2 / t ~ 4 / sqrt(1 +
  nu)``; ``info["small_deflection"]`` is False above 1.0;
  ``deflection_over_thickness`` is the cruder classical yardstick, which a pure
  cylindrical bend may exceed harmlessly). A 100 nm lamella under 1-5 nm at
  0.5-1 GPa stays near 0.04-0.4; a 30 nm one under 5 nm at 2 GPa reaches ~7.
- The membrane force is an estimate, not an in-plane solve: the layer-induced
  part assumes one common strain per connected piece (the frame holds the
  window), free edges are not unloaded, and the eccentric moment of an offset
  mid-plane uses the mean of the two pixels' forces across a step. Above
  critical only the computed modes feel it (the rest of the plate keeps its
  bending solution), and several modes superpose independently, which is right
  for windows far apart and an overestimate within one window. Below critical,
  modes beyond ``buckling_modes`` are amplified linearly, without saturation.
- Deposits do not add stiffness; include them in ``thickness_m`` if they should.
- A one-pixel ligament is a hinge at this resolution (weak springs, 1e-4 of the
  softest bending mode, keep the matrix regular, and the amplitude bound keeps a
  hinged piece from "buckling" without limit).

API:

- :class:`PlateMaterial` (``youngs_pa``, ``poisson``, ``density_kg_m3``,
  ``source``), :func:`isotropic_from_cubic`, :data:`PLATE_MATERIALS`
  (``Si``, ``SrTiO3``, ``PtC``, ``a-C``, ``Cu``, ``Au``), :func:`plate_material`.
- :func:`flexural_rigidity`, :func:`stoney_curvature`,
  :func:`buckling_critical_stress`, :func:`cantilever_gravity_deflection`.
- :class:`Deposit`, :class:`LamellaLoads`, :func:`smooth_random_field`,
  :func:`eigen_curvature_field`.
- :func:`solve_plate` -> :class:`PlateSolution`.

Integration notes (``worlds/lamella_bending.py`` wires this into the FIB half-grid
world; it follows them and says where it
departs: the cap's in-plane force as a plane-sections estimate, a weld pad bending
only the frame and cap it sits on, and a bound on the tilt beyond the model):

- The world supplies a lamella-local thickness map (frame, windows, cap, bulk;
  metres, damage layers included), the ``inside`` mask, a ``clamp`` mask for the
  weld to the post, and draws from preset priors: the damage-layer stresses and
  thicknesses per face (maps when the frame and the polished windows differ),
  the random mismatch's rms and length, any mid-plane offset of one-sided
  thinning, and the seeds. All defaults here are zero loads: nothing site- or
  specimen-specific is assumed.
- The cap: give it as ``Deposit(cap_mask, stress, z_extent, lever_m=e)`` with
  ``e`` its centroid's offset from the window mid-plane (~0 after symmetric
  thinning), never with the face-layer default lever, which would make it the
  dominant bending load for the wrong reason. Its in-plane force belongs in
  ``prestress_pa`` (a map or a uniaxial pair). Follow-up: a plane-stress solve
  for the cap's and the layers' eigenstrain. It is this solver's problem in
  dual form: the Airy stress function of the force resultants minimises the
  same 4th-order energy with the compliance ``1 / (E t)`` in place of ``D`` and
  ``-nu`` in place of ``nu``; free edges become clamped ones, the weld a free
  one, and each hole a rigid island with three free gauge constants. Until
  then, a caller may pass a beam (plane-sections) estimate along the cap.
- Solve once per lamella on a mechanics grid of ~64 x 128 to 128 x 256 and cache
  the result (keyed on the inputs); interpolate ``tilt_x_rad`` / ``tilt_y_rad``
  bilinearly to each view's pixels, rotate them into the view frame and add the
  stage tilt. A bend contour of reflection ``g`` is where the local excitation
  error ``s_g`` (stage + lattice tilt about the axis normal to ``g``) passes
  zero; ``texture.bend_contours`` (a painted stand-in) can then be replaced by
  a two-beam rocking curve of ``s_g`` and the thickness.
- Flag or skip lamellae whose ``info["small_deflection"]`` is False (a very thin
  lamella under strong layers): their tilt field is beyond this model.
- ``materials.Phase`` describes composition for scattering; a phase ->
  :class:`PlateMaterial` key (e.g. ``Si`` -> ``PLATE_MATERIALS["Si"]``) belongs
  in the world spec or in ``materials.py``, not here.
- No new dependency: NumPy only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Face = Literal["front", "back"]

#: Standard gravity, m/s^2 (CGPM 1901 conventional value).
STANDARD_GRAVITY_M_S2 = 9.80665

# ---------------------------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlateMaterial:
    """An isotropic elastic plate material.

    ``source`` says where the numbers come from, or ``assumed:`` when nothing
    better is available; a caller may always pass its own material.
    """

    youngs_pa: float
    poisson: float
    density_kg_m3: float
    source: str = ""

    def __post_init__(self) -> None:
        if not (self.youngs_pa > 0.0 and math.isfinite(self.youngs_pa)):
            raise ValueError("youngs_pa must be positive and finite")
        if not (-1.0 < self.poisson < 0.5):
            raise ValueError("poisson must lie in (-1, 0.5) for a stable isotropic solid")
        if not (self.density_kg_m3 > 0.0 and math.isfinite(self.density_kg_m3)):
            raise ValueError("density_kg_m3 must be positive and finite")

    @property
    def biaxial_modulus_pa(self) -> float:
        """``E / (1 - nu)``: the modulus an equibiaxial in-plane strain meets (Stoney's)."""
        return self.youngs_pa / (1.0 - self.poisson)

    @property
    def plate_modulus_pa(self) -> float:
        """``E / (1 - nu^2)``: the modulus of a plate in cylindrical bending."""
        return self.youngs_pa / (1.0 - self.poisson**2)


def isotropic_from_cubic(c11_pa: float, c12_pa: float, c44_pa: float) -> tuple[float, float]:
    """Voigt-Reuss-Hill aggregate ``(E, nu)`` of a cubic crystal's stiffnesses.

    Why an aggregate: the plate model is isotropic, and the Hill average is the
    standard isotropic stand-in for an orientation the caller has not given.
    Bulk ``K = (c11 + 2 c12) / 3`` (Voigt and Reuss agree for cubic); shear
    ``G_V = (c11 - c12 + 3 c44) / 5``, ``G_R = 5 / (4 (s11 - s12) + 3 s44)`` with
    ``s11 - s12 = 1 / (c11 - c12)`` and ``s44 = 1 / c44``; ``G = (G_V + G_R) / 2``;
    then ``E = 9 K G / (3 K + G)`` and ``nu = (3 K - 2 G) / (2 (3 K + G))``.
    """
    if not (c11_pa > abs(c12_pa) and c44_pa > 0.0 and c11_pa + 2.0 * c12_pa > 0.0):
        raise ValueError("stiffnesses do not describe a stable cubic crystal")
    k = (c11_pa + 2.0 * c12_pa) / 3.0
    g_v = (c11_pa - c12_pa + 3.0 * c44_pa) / 5.0
    g_r = 5.0 / (4.0 / (c11_pa - c12_pa) + 3.0 / c44_pa)
    g = 0.5 * (g_v + g_r)
    youngs = 9.0 * k * g / (3.0 * k + g)
    poisson = (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g))
    return youngs, poisson


def _cubic(c11_gpa: float, c12_gpa: float, c44_gpa: float, rho: float, src: str) -> PlateMaterial:
    e, nu = isotropic_from_cubic(c11_gpa * 1e9, c12_gpa * 1e9, c44_gpa * 1e9)
    return PlateMaterial(e, nu, rho, src)


#: Isotropic plate materials, keyed like :data:`.materials.PHASES` where both exist.
#: Cubic crystals: Voigt-Reuss-Hill averages of the stiffnesses named in ``source``.
PLATE_MATERIALS: dict[str, PlateMaterial] = {
    "Si": _cubic(
        165.7,
        63.9,
        79.6,
        2329.0,
        "VRH average of c11 = 165.7, c12 = 63.9, c44 = 79.6 GPa as tabulated by Hopcroft, "
        "Nix & Kenny, J. Microelectromech. Syst. 19, 229 (2010): E = 162.7 GPa, nu = 0.223; "
        "density 2329 kg/m3. A lamella's own in-plane E is 130-188 GPa by orientation.",
    ),
    "SrTiO3": _cubic(
        318.1,
        102.5,
        123.6,
        5117.0,
        "VRH average of room-temperature c11 = 318.1, c12 = 102.5, c44 = 123.6 GPa "
        "(ultrasonic, Bell & Rupprecht, Phys. Rev. 129, 90 (1963), as tabulated by Wachtman, "
        "Wheat & Marzullo, J. Res. NBS 67A (1963); reported values differ by a few per cent): "
        "E ~ 287 GPa, nu ~ 0.23; density from a = 3.905 A, 5117 kg/m3. Approximate.",
    ),
    "PtC": PlateMaterial(
        100e9,
        0.30,
        10000.0,
        "assumed: ion-beam-deposited Pt/C is Pt nanocrystals in a C/Ga matrix whose reported "
        "moduli span tens to ~150 GPa with the deposition conditions; density assumed "
        "between a-C and Pt. No measurement in this repository.",
    ),
    "a-C": PlateMaterial(
        100e9,
        0.20,
        2000.0,
        "assumed: evaporated/sputtered amorphous carbon, modulus spans tens to a few "
        "hundred GPa with sp3 fraction; density 2.0 g/cm3 as in materials.PHASES['a-C'].",
    ),
    "Cu": _cubic(
        168.4,
        121.4,
        75.4,
        8960.0,
        "VRH average of c11 = 168.4, c12 = 121.4, c44 = 75.4 GPa (Simmons & Wang, Single "
        "Crystal Elastic Constants and Calculated Aggregate Properties, MIT Press 1971): "
        "E = 127 GPa, nu = 0.345; density 8960 kg/m3.",
    ),
    "Au": _cubic(
        192.3,
        163.1,
        42.0,
        19300.0,
        "VRH average of c11 = 192.3, c12 = 163.1, c44 = 42.0 GPa (Simmons & Wang 1971): "
        "E = 78 GPa, nu = 0.42; density 19300 kg/m3.",
    ),
}


# BEGIN feature "layered lamellae" (worlds/layer_stacks.py): the substrates a
# layered lamella's plate is taken as (its films are thin beside them). Appended; the
# entries above are unchanged. Bending amplitudes follow the drawn stresses far more than
# these moduli, so approximate values serve.
def _layered_update(table: dict, new: dict, name: str) -> None:
    """Add this feature's entries to a shared table; an entry another block already holds
    with another value is an error (two features' blocks merged must be reconciled, not
    silently overwritten)."""
    clash = sorted(str(k) for k in new if k in table and table[k] != new[k])
    if clash:
        raise RuntimeError(f'feature "layered lamellae": {name} already holds {clash} with '
                           "other values; reconcile the two blocks")
    table.update(new)


_layered_update(
    PLATE_MATERIALS,
    {
        "MgO": _cubic(
            297.0,
            95.2,
            155.7,
            3580.0,
            "VRH average of room-temperature c11 = 297.0, c12 = 95.2, c44 = 155.7 GPa, the "
            "values commonly tabulated for MgO (Simmons & Wang 1971): E ~ 305 GPa, nu ~ 0.18; "
            "density 3580 kg/m3. Approximate.",
        ),
        "Al2O3": PlateMaterial(
            400e9,
            0.23,
            3986.0,
            "assumed: sapphire's isotropic average, about the VRH value of its single-crystal "
            "constants (c11 ~ 497, c33 ~ 501, c44 ~ 147 GPa as widely tabulated); density "
            "3986 kg/m3",
        ),
        "SiC": PlateMaterial(
            440e9,
            0.19,
            3210.0,
            "assumed: 4H-SiC's isotropic modulus, ~400-450 GPa by direction in the literature; "
            "density 3210 kg/m3",
        ),
        "LaAlO3": PlateMaterial(
            300e9,
            0.24,
            6520.0,
            "assumed: a perovskite oxide's modulus of the order of SrTiO3's (287 GPa); density "
            "6520 kg/m3",
        ),
        "DyScO3": PlateMaterial(
            250e9,
            0.25,
            6900.0,
            "assumed: a rare-earth scandate's modulus somewhat below SrTiO3's; density "
            "6900 kg/m3",
        ),
    },
    "PLATE_MATERIALS",
)
# END feature "layered lamellae"


def plate_material(key: str) -> PlateMaterial:
    """The plate material ``key``; a KeyError names the known keys."""
    try:
        return PLATE_MATERIALS[key]
    except KeyError:
        raise KeyError(
            f"unknown plate material {key!r}; known: {sorted(PLATE_MATERIALS)}"
        ) from None


# ---------------------------------------------------------------------------------------------
# closed forms
# ---------------------------------------------------------------------------------------------


def flexural_rigidity(thickness_m: Any, youngs_pa: float, poisson: float) -> Any:
    """Plate bending rigidity ``D = E t^3 / (12 (1 - nu^2))`` in N m (J)."""
    t = np.asarray(thickness_m, dtype=np.float64)
    d = youngs_pa * t**3 / (12.0 * (1.0 - poisson**2))
    return float(d) if d.ndim == 0 else d


def stoney_curvature(
    stress_pa: Any, layer_m: Any, plate_m: Any, youngs_pa: float, poisson: float
) -> Any:
    """Curvature (1/m) a thin stressed layer on one face gives the plate under it.

    Stoney's equation with the plate's biaxial modulus ``M = E / (1 - nu)``:
    ``kappa = 6 sigma h / (M t^2)``. It is the thin-layer limit (``h << t``) of the
    layer force ``sigma h`` acting at the lever ``t / 2``, so it carries no
    information about the layer's own modulus. Sign: positive (the face carrying
    the layer turns concave) for a tensile layer, negative for a compressive one.
    """
    s = np.asarray(stress_pa, dtype=np.float64)
    h = np.asarray(layer_m, dtype=np.float64)
    t = np.asarray(plate_m, dtype=np.float64)
    k = 6.0 * s * h * (1.0 - poisson) / (youngs_pa * t**2)
    return float(k) if k.ndim == 0 else k


def buckling_critical_stress(
    thickness_m: Any, width_m: Any, youngs_pa: float, poisson: float, k: float = 4.0
) -> Any:
    """Compressive stress magnitude (Pa) at which a plate strip of width ``b`` buckles.

    ``sigma_cr = k pi^2 E t^2 / (12 (1 - nu^2) b^2)``. Coefficients: uniaxial
    compression of a long plate, ``k = 4`` with simply supported and ``6.97``
    with clamped long edges (Timoshenko & Gere, Theory of Elastic Stability);
    equibiaxial compression (what damage layers give), ``k = 2`` for a simply
    supported square and ``1`` for a long simply supported strip (exact,
    ``sin sin`` modes), ``16/3`` for a clamped square (one-term Galerkin with
    ``(1 - cos)(1 - cos)``, an upper bound; converged ~5.30) and ``3.76`` for a
    long clamped strip, which buckles at a finite wavelength (1.31 b per
    half-wave) rather than as a column across ``b`` (``k = 4``); the uniaxial
    clamped value 6.97 has 0.66 b half-waves.
    """
    t = np.asarray(thickness_m, dtype=np.float64)
    b = np.asarray(width_m, dtype=np.float64)
    s = k * math.pi**2 * youngs_pa * t**2 / (12.0 * (1.0 - poisson**2) * b**2)
    return float(s) if s.ndim == 0 else s


def cantilever_gravity_deflection(
    length_m: float,
    thickness_m: float,
    material: PlateMaterial,
    g_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> float:
    """Tip deflection (m) of a cantilever under its own weight, its plane horizontal.

    Euler-Bernoulli: uniform load ``q = rho g b t`` per length, ``I = b t^3 / 12``,
    ``delta = q L^4 / (8 E I) = 3 rho g L^4 / (2 E t^2)`` (independent of the
    width). This is the worst orientation (gravity along the plate normal); it
    exists to show gravity is negligible against the stresses milling leaves.
    """
    return (
        1.5 * material.density_kg_m3 * g_m_s2 * length_m**4 / (material.youngs_pa * thickness_m**2)
    )


# ---------------------------------------------------------------------------------------------
# loads
# ---------------------------------------------------------------------------------------------


def _check_finite(value: Any, name: str, non_negative: bool = False) -> None:
    """Raise unless ``value`` (a scalar or array) is finite (and non-negative if asked)."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")


def _field(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    """``value`` (a scalar or an array of ``shape``) broadcast to ``shape`` as float64."""
    arr = np.asarray(value, dtype=np.float64)
    try:
        return np.broadcast_to(arr, shape)
    except ValueError:
        raise ValueError(f"{name} has shape {arr.shape}; expected a scalar or {shape}") from None


@dataclass(frozen=True, eq=False)
class Deposit:
    """A stressed deposit whose force acts off the plate's mid-plane.

    ``mask`` (bool, the lamella-local grid) is where it lies; ``stress_pa`` its
    intrinsic biaxial stress (tensile positive); ``thickness_m`` its extent along
    the plate normal; ``face`` the side its lever points to. Its force
    ``sigma h`` per unit length acts at ``lever_m`` from the plate's mid-plane;
    where the deposit ends, its eigen-moment ``sigma h e`` is a line moment on
    the plate around it.

    Two geometries, two levers:

    - a deposit **on a face** (a protective layer, the weld's Pt on the face):
      the default ``lever_m=None``, ``(t + h) / 2``, a layer outside
      ``thickness_m``;
    - the **Pt/C cap of a lift-out lamella**, a band along the top edge that runs
      through the lamella's thickness: ``lever_m`` is its centroid's offset from
      the window mid-plane, ~0 after symmetric thinning. Its main action is the
      in-plane force it exerts, which goes into ``LamellaLoads.prestress_pa``;
      the face-layer default would make it bend the lamella for the wrong reason.
    """

    mask: np.ndarray
    stress_pa: float
    thickness_m: float
    face: Face = "front"
    lever_m: float | None = None
    name: str = "deposit"

    def __post_init__(self) -> None:
        if self.face not in ("front", "back"):
            raise ValueError("face must be 'front' or 'back'")
        _check_finite(self.stress_pa, "deposit stress_pa")
        _check_finite(self.thickness_m, "deposit thickness_m", non_negative=True)
        if self.lever_m is not None:
            _check_finite(self.lever_m, "deposit lever_m")


@dataclass(frozen=True, eq=False)
class LamellaLoads:
    """Everything that bends a lamella. Every default is zero load.

    Why zeros: the stresses are specimen- and milling-specific, so the world
    draws them from priors; nothing here is a fact about a site. Orders of
    magnitude for those priors (estimates): Ga-FIB damage layers
    of a few nm (low-kV polish) to a few tens of nm (30 kV), compressive, with a
    net front/back mismatch of 1-5 nm at 0.5-1 GPa.

    - ``front_stress_pa``/``front_layer_m``, ``back_stress_pa``/``back_layer_m``:
      damage layer on each face, each a scalar or an (ny, nx) map (a frame milled
      at 30 kV and a window polished at 2-5 kV differ ~10x). Their difference
      bends (Stoney, with the local thickness); their sum, with
      ``layer_prestress``, compresses thin windows a thicker frame holds:
      ``N = sigma h - t sum(sigma h) / sum(t)`` per pixel over each connected
      piece (one common strain), self-equilibrated by construction.
    - ``deposits``: stressed deposits, see :class:`Deposit` (the cap's lever).
    - ``prestress_pa``: in-plane stress applied from outside the layers (through
      the clamp, or a cap's force), compressive negative: a scalar or (ny, nx)
      map (equibiaxial), or a pair ``(sxx, syy)`` of scalars or maps (a cap
      along x pushes along x). On a piece that touches no clamp its net force is
      removed, since nothing can push a free body.
    - ``midplane_offset_m``: the mid-plane's height (+z, m; scalar or map)
      relative to the frame's, e.g. ``-(t_frame - t_window) / 2`` in a window
      thinned only from the front. The membrane force then acts eccentrically:
      the initial imperfection ``G z0``.
    - ``include_gravity``: self-weight, ``gravity_z`` being the component of the
      unit gravity vector along +z (-1: front face up, the plate horizontal).
    - ``random_mismatch_rms_n_per_m``/``random_length_m``/``random_seed``: a
      smooth random front-minus-back force mismatch ``Delta(sigma h)`` (N/m;
      1 nm at 1 GPa is 1 N/m) with a Gaussian covariance of that correlation
      length, for non-uniform milling; it bends each pixel by the local-thickness
      lever, like the layers whose mean it varies about.
    - ``eigen_curvature_per_m``: extra eigen-curvature, 1/m: a scalar or (ny, nx)
      array (isotropic) or a tuple ``(kxx, kyy, kxy)`` of scalars or arrays.
    - ``buckling_modes``: how many buckling modes to compute; 0 switches the
      membrane coupling off altogether (pure bending).
    - ``postbuckling_coeff``: ``c`` in ``a = c t sqrt(sigma / sigma_cr - 1)``;
      ``2 / sqrt(3)`` is exact for a misfit-driven clamped strip (module doc).
    - ``buckling_seed``: picks each mode's direction when no bending does.
    """

    front_stress_pa: Any = 0.0
    front_layer_m: Any = 0.0
    back_stress_pa: Any = 0.0
    back_layer_m: Any = 0.0
    deposits: tuple[Deposit, ...] = ()
    prestress_pa: Any = 0.0
    layer_prestress: bool = True
    midplane_offset_m: Any = 0.0
    include_gravity: bool = False
    gravity_z: float = -1.0
    random_mismatch_rms_n_per_m: float = 0.0
    random_length_m: float = 1e-6
    random_seed: int = 0
    eigen_curvature_per_m: Any = 0.0
    buckling_modes: int = 1
    postbuckling_coeff: float = 2.0 / math.sqrt(3.0)
    buckling_seed: int = 0

    def __post_init__(self) -> None:
        for name in ("front_stress_pa", "back_stress_pa", "midplane_offset_m", "gravity_z"):
            _check_finite(getattr(self, name), name)
        for name in ("front_layer_m", "back_layer_m"):
            _check_finite(getattr(self, name), name, non_negative=True)
        for name, n in (("prestress_pa", 2), ("eigen_curvature_per_m", 3)):
            value = getattr(self, name)
            if isinstance(value, tuple):
                if len(value) != n:
                    raise ValueError(f"{name} as a tuple must have {n} entries")
                for part in value:
                    _check_finite(part, name)
            else:
                _check_finite(value, name)
        _check_finite(self.random_mismatch_rms_n_per_m, "random_mismatch_rms_n_per_m", True)
        if not (self.random_length_m > 0.0 and math.isfinite(self.random_length_m)):
            raise ValueError("random_length_m must be positive and finite")
        if self.buckling_modes < 0:
            raise ValueError("buckling_modes must be non-negative")
        if not (self.postbuckling_coeff > 0.0 and math.isfinite(self.postbuckling_coeff)):
            raise ValueError("postbuckling_coeff must be positive and finite")


#: The random field's noise lattice: this share of the correlation length apart (the
#: variance ripple of a Gaussian kernel sampled this finely is ~1e-8), at most this many
#: points along an axis (beyond it the lattice coarsens: a correlation length far below
#: the plate's pixel is white per cell anyway), and the kernel cut at this many lengths.
_RANDOM_LATTICE_STEP = 0.5
_RANDOM_LATTICE_MAX = 4096
_RANDOM_KERNEL_CUT = 3.5


def _hash_normals(seed: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Standard normals at integer lattice points (i, j): a counter-based hash (splitmix64
    of seed, i, j; Box-Muller), so a point's value never depends on which others are drawn."""
    with np.errstate(over="ignore"):
        base = (np.uint64(seed & 0xFFFFFFFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)
                + (i.astype(np.int64).astype(np.uint64)[:, None] * np.uint64(0xD1B54A32D192ED03))
                + (j.astype(np.int64).astype(np.uint64)[None, :] * np.uint64(0x8CB92BA72F3D8DD7)))  # fmt: skip

        def mix(z: np.ndarray) -> np.ndarray:
            z = z + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return z ^ (z >> np.uint64(31))

        a = mix(base)
        b = mix(a)
    u1 = ((a >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)
    u2 = (b >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def smooth_random_field(
    shape: tuple[int, int], pixel_m: float, rms: float, length_m: float, seed: int
) -> np.ndarray:
    """A smooth, seeded, zero-mean random field (units of ``rms``) of correlation ``length_m``.

    White noise on a lattice fixed in physical units (``_RANDOM_LATTICE_STEP`` of the
    correlation length apart, anchored at the grid's corner, each point's value hashed
    from the seed and its integer position) convolved with the Gaussian kernel
    ``exp(-r^2 / l^2)`` and evaluated at the cell centres: its covariance is
    ``exp(-r^2 / (2 l^2))``, and since the lattice does not depend on the pixel, the same
    seed on another pixel size samples the SAME field (the solver's resolution is then a
    resolution, not another specimen). The kernel is separable, so the
    evaluation is two small matrix products. It is scaled by the kernel's exact ensemble
    standard deviation, not by the realisation's: a realisation's rms scatters about
    ``rms`` by ~1/sqrt(number of correlation areas), and a correlation length longer
    than the grid gives a weak gradient rather than a full-amplitude one. Its mean over
    the grid is removed: the mean belongs to the deterministic loads it varies about.
    """
    ny, nx = shape
    if rms == 0.0:
        return np.zeros(shape)
    ell = float(length_m)
    cut = _RANDOM_KERNEL_CUT * ell
    span = max(ny, nx) * pixel_m + 2.0 * cut
    step = max(_RANDOM_LATTICE_STEP * ell, span / _RANDOM_LATTICE_MAX)

    def weights(n: int) -> tuple[np.ndarray, np.ndarray]:
        """(lattice indices, kernel weights (cells, lattice)) along one axis."""
        centres = (np.arange(n) + 0.5) * pixel_m
        lo = math.floor((0.5 * pixel_m - cut) / step)
        hi = math.ceil((centres[-1] + cut) / step)
        idx = np.arange(lo, hi + 1)
        d = centres[:, None] - idx[None, :] * step
        return idx, np.exp(-((d / ell) ** 2))

    iy, wy = weights(ny)
    ix, wx = weights(nx)
    noise = _hash_normals(int(seed), iy, ix)
    field = wy @ noise @ wx.T
    # each cell's variance: sum of the squared weights, ~ (sqrt(pi / 2) l / step) per axis
    var = (math.sqrt(0.5 * math.pi) * ell / step) ** 2
    field -= field.mean()
    return field * (rms / math.sqrt(var))


def eigen_curvature_field(
    thickness_m: np.ndarray,
    pixel_m: float,
    loads: LamellaLoads,
    material: PlateMaterial,
    plate: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The curvature ``(kxx, kyy, kxy)`` (1/m) the loads make each pixel want.

    Isotropic parts (damage layers, deposits, the random mismatch, a scalar or
    array ``eigen_curvature_per_m``) go into ``kxx`` and ``kyy`` alike. Zero
    outside ``plate`` (default: where the thickness is finite and positive).

    A damage layer is part of ``thickness_m``: its force ``sigma h`` acts at
    its centroid, ``(t - h) / 2`` from the mid-plane, which is Stoney's
    curvature times ``1 - h / t`` and, for a layer as stiff as the plate, the
    exact bilayer result. It matters where the plate thins toward the layer's
    own thickness (a wedge's rim): Stoney's ``1 / t^2`` would diverge there,
    while a plate that is all damage layer has no lever left and does not curl.
    The random mismatch acts at the mean of the two layers' levers.
    """
    t = np.asarray(thickness_m, dtype=np.float64)
    shape = t.shape
    if plate is None:
        plate = np.isfinite(t) & (t > 0.0)
    ok = plate & np.isfinite(t) & (t > 0.0)
    ts = np.where(ok, t, 1.0)
    e, nu = material.youngs_pa, material.poisson
    iso = np.zeros(shape)
    fs = _field(loads.front_stress_pa, shape, "front_stress_pa")
    fh = _field(loads.front_layer_m, shape, "front_layer_m")
    bs = _field(loads.back_stress_pa, shape, "back_stress_pa")
    bh = _field(loads.back_layer_m, shape, "back_layer_m")
    for stress, layer, sign in ((fs, fh, 1.0), (bs, bh, -1.0)):
        if np.any((layer > 0.0) & (stress != 0.0)):
            lever = 0.5 * np.maximum(ts - layer, 0.0)
            iso += sign * 12.0 * stress * layer * lever * (1.0 - nu) / (e * ts**3)
    for dep in loads.deposits:
        mask = np.asarray(dep.mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"deposit {dep.name!r} mask shape {mask.shape} != {shape}")
        if dep.thickness_m == 0.0 or dep.stress_pa == 0.0:
            continue
        lever = 0.5 * (ts + dep.thickness_m) if dep.lever_m is None else dep.lever_m
        k = 12.0 * dep.stress_pa * dep.thickness_m * lever * (1.0 - nu) / (e * ts**3)
        iso += np.where(mask, k if dep.face == "front" else -k, 0.0)
    if loads.random_mismatch_rms_n_per_m > 0.0:
        mismatch = smooth_random_field(
            shape,
            pixel_m,
            loads.random_mismatch_rms_n_per_m,
            loads.random_length_m,
            loads.random_seed,
        )
        lever = 0.5 * np.maximum(ts - 0.5 * (fh + bh), 0.0)
        iso += 12.0 * mismatch * lever * (1.0 - nu) / (e * ts**3)
    extra = loads.eigen_curvature_per_m
    if isinstance(extra, tuple):
        if len(extra) != 3:
            raise ValueError("eigen_curvature_per_m as a tuple must be (kxx, kyy, kxy)")
        kxx = iso + _field(extra[0], shape, "eigen_curvature_per_m[0]")
        kyy = iso + _field(extra[1], shape, "eigen_curvature_per_m[1]")
        kxy = _field(extra[2], shape, "eigen_curvature_per_m[2]").copy()
    else:
        iso = iso + _field(extra, shape, "eigen_curvature_per_m")
        kxx, kyy, kxy = iso, iso.copy(), np.zeros(shape)
    return np.where(ok, kxx, 0.0), np.where(ok, kyy, 0.0), np.where(ok, kxy, 0.0)


# ---------------------------------------------------------------------------------------------
# discrete operators (internal layout: axis 0 is the grid's long axis, axis 1 its short one)
# ---------------------------------------------------------------------------------------------

#: Stiffness of a clamp's rim terms relative to the plate there. The weld is rigid; with
#: stiff rim terms a clamp converges at second order in the pixel (self-weight cantilever,
#: tip error 0.09% at 32 px and 0.004% at 128 px), with the plate's own stiffness only at
#: first order (13% and 3%). Eigen-curvature loads are exact either way.
_CLAMP_RIM_WEIGHT = 1e3

#: The offsets a plate stiffness stencil can couple (second differences along
#: each axis, the cross term of the Laplacian, the twist cell).
_K_OFFSETS = (
    (0, 0),
    (1, 0),
    (-1, 0),
    (2, 0),
    (-2, 0),
    (0, 1),
    (0, -1),
    (0, 2),
    (0, -2),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)
_G_OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))

Stencil = dict[tuple[int, int], np.ndarray]


def _slices(n: int, d: int) -> tuple[slice, slice]:
    """(target, source) slices so that target[i + d] pairs with source[i] inside [0, n)."""
    return slice(max(d, 0), n + min(d, 0)), slice(max(-d, 0), n - max(d, 0))


def _add_at(target: np.ndarray, values: np.ndarray, shift: tuple[int, int]) -> None:
    """``target[p + shift] += values[p]`` wherever ``p + shift`` lies on the grid."""
    t0, s0 = _slices(target.shape[0], shift[0])
    t1, s1 = _slices(target.shape[1], shift[1])
    target[t0, t1] += values[s0, s1]


def _shifted(a: np.ndarray, shift: tuple[int, int], fill: Any = 0) -> np.ndarray:
    """``out[p] = a[p + shift]``, ``fill`` where ``p + shift`` is off the grid."""
    out = np.full(a.shape, fill, dtype=a.dtype)
    s0, t0 = _slices(a.shape[0], shift[0])
    s1, t1 = _slices(a.shape[1], shift[1])
    out[t0, t1] = a[s0, s1]
    return out


def _add_term(
    c: Stencil,
    rhs: np.ndarray | None,
    weight: np.ndarray,
    nodes: tuple[tuple[tuple[int, int], float], ...],
    target: np.ndarray | None,
) -> None:
    """Add ``1/2 weight (F w - target)^2`` to the energy, F a stencil anchored at each node.

    The stiffness gains ``weight F^T F`` and the load ``weight F^T target``; terms
    are anchored at every grid node and ``weight`` is zero where one does not exist.
    """
    for ou, cu in nodes:
        for ov, cv in nodes:
            _add_at(c[(ov[0] - ou[0], ov[1] - ou[1])], weight * (cu * cv), ou)
        if rhs is not None and target is not None:
            _add_at(rhs, weight * (cu * target), ou)


def _apply(c: Stencil, x: np.ndarray) -> np.ndarray:
    """``(A x)[p] = sum_o c[o][p] x[p + o]`` for x of shape (n0, n1) or (n0, n1, k).

    Several vectors go one at a time: broadcasting the coefficients over a
    trailing axis is ~2.5x slower than the plain 2D loop.
    """
    if x.ndim == 3:
        return np.stack([_apply(c, x[..., i]) for i in range(x.shape[2])], axis=2)
    n0, n1 = x.shape
    xp = np.zeros((n0 + 4, n1 + 4))
    xp[2:-2, 2:-2] = x
    y = np.zeros_like(x)
    for (d0, d1), coef in c.items():
        y += coef * xp[2 + d0 : 2 + d0 + n0, 2 + d1 : 2 + d1 + n1]
    return y


def _assemble_bending(
    plate: np.ndarray,
    clamped: np.ndarray,
    d_rel: np.ndarray,
    e00: np.ndarray,
    e11: np.ndarray,
    e01: np.ndarray,
    nu: float,
) -> tuple[Stencil, np.ndarray]:
    """Stiffness stencil and load of the discrete plate energy (pixel units, D / D_ref).

    Energy terms, each over one pixel's area:
    - at a node with both second differences inside the plate:
      ``D [(1 - nu)(ex^2 + ey^2) + nu (ex + ey)^2] / 2`` (the isotropic norm);
    - at a node with only one: ``D (1 - nu^2) e^2 / 2``, the norm minimised over
      the missing curvature, which is what a free edge's zero moment leaves;
    - at each cell whose four nodes are free plate: ``(1 - nu) D_cell exy^2``.
    ``e`` is curvature minus eigen-curvature, both times the pixel size. Terms sit
    at free nodes and on a clamp's rim (clamp nodes whose stencil reaches a free
    node); the rim carries no eigen-curvature and ``_CLAMP_RIM_WEIGHT`` times the
    stiffness, the weld being rigid. A rim node's stencil may reach off the plate:
    the post continues there, so that neighbour is a virtual node held at zero
    (it is no unknown, and the stencil's coupling to it is dropped). Without
    that, a one-pixel clamp would hold no slope and act as a hinge.
    """
    n0, n1 = plate.shape
    free = plate & ~clamped
    pp = np.pad(plate, 1)
    pf = np.pad(free, 1)
    # node terms: at every plate node whose stencil reaches a free node (the clamp nodes on
    # a clamp's rim hold the slope; their eigen-curvature is zero, the clamp being rigid)
    v0 = plate & ((pp[:-2, 1:-1] & pp[2:, 1:-1]) | clamped) & (free | pf[:-2, 1:-1] | pf[2:, 1:-1])
    v1 = plate & ((pp[1:-1, :-2] & pp[1:-1, 2:]) | clamped) & (free | pf[1:-1, :-2] | pf[1:-1, 2:])
    both = v0 & v1
    w00 = np.where(both, 1.0 - nu, np.where(v0, 1.0 - nu * nu, 0.0)) * d_rel
    w11 = np.where(both, 1.0 - nu, np.where(v1, 1.0 - nu * nu, 0.0)) * d_rel
    wlap = np.where(both, nu, 0.0) * d_rel
    rim = clamped * _CLAMP_RIM_WEIGHT
    w00 *= np.where(clamped, rim, 1.0)
    w11 *= np.where(clamped, rim, 1.0)
    wlap *= np.where(clamped, rim, 1.0)
    cell = np.zeros_like(plate)
    cell[:-1, :-1] = plate[:-1, :-1] & plate[1:, :-1] & plate[:-1, 1:] & plate[1:, 1:]
    d_cell = np.zeros_like(d_rel)
    d_cell[:-1, :-1] = 0.25 * (d_rel[:-1, :-1] + d_rel[1:, :-1] + d_rel[:-1, 1:] + d_rel[1:, 1:])
    e_cell = np.zeros_like(e01)
    e_cell[:-1, :-1] = 0.25 * (e01[:-1, :-1] + e01[1:, :-1] + e01[:-1, 1:] + e01[1:, 1:])
    wtw = np.where(cell, 2.0 * (1.0 - nu), 0.0) * d_cell

    c: Stencil = {o: np.zeros((n0, n1)) for o in _K_OFFSETS}
    rhs = np.zeros((n0, n1))
    _add_term(c, rhs, w00, (((-1, 0), 1.0), ((0, 0), -2.0), ((1, 0), 1.0)), e00)
    _add_term(c, rhs, w11, (((0, -1), 1.0), ((0, 0), -2.0), ((0, 1), 1.0)), e11)
    if nu != 0.0:
        lap = (((-1, 0), 1.0), ((1, 0), 1.0), ((0, -1), 1.0), ((0, 1), 1.0), ((0, 0), -4.0))
        _add_term(c, rhs, wlap, lap, e00 + e11)
    twist = (((0, 0), 1.0), ((1, 1), 1.0), ((1, 0), -1.0), ((0, 1), -1.0))
    _add_term(c, rhs, wtw, twist, e_cell)
    return c, rhs


def _assemble_geometric(
    plate: np.ndarray, free: np.ndarray, p_rel0: np.ndarray, p_rel1: np.ndarray
) -> Stencil:
    """Geometric stiffness of the membrane force: ``1/2 sum P (dw)^2``.

    ``p_rel0``/``p_rel1`` are the compression (positive; tension negative) per
    node along each axis; an edge takes the mean of its two free nodes, or the
    free node's value where the other is clamped.
    """
    c: Stencil = {o: np.zeros(plate.shape) for o in _G_OFFSETS}
    for axis, p_rel in ((0, p_rel0), (1, p_rel1)):
        sl_a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        sl_b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        ok = plate[sl_a] & plate[sl_b]
        fa, fb = free[sl_a], free[sl_b]
        pa, pb = p_rel[sl_a], p_rel[sl_b]
        pe = np.where(fa & fb, 0.5 * (pa + pb), np.where(fa, pa, pb))
        pe = np.where(ok & (fa | fb), pe, 0.0)
        e = np.zeros(plate.shape)
        e[sl_a] = pe
        off = (1, 0) if axis == 0 else (0, 1)
        _add_term(c, None, e, (((0, 0), 1.0), (off, -1.0)), None)
    return c


def _mask_and_scale(c: Stencil, dof: np.ndarray, sd: np.ndarray) -> Stencil:
    """Keep only DOF-DOF couplings and scale by ``sd_p sd_q`` (symmetric Jacobi scaling)."""
    out: Stencil = {}
    for o, coef in c.items():
        m = dof & _shifted(dof, o, False)
        s = sd * _shifted(sd, o, 0.0)
        scaled = np.where(m, coef * s, 0.0)
        if o == (0, 0) or np.any(scaled):
            out[o] = scaled
    return out


class _BlockLDL:
    """Exact block LDL^T of a symmetric block-pentadiagonal stencil matrix.

    Blocks are the lines ``k`` of the long axis (length ``m`` each). After
    eliminating line ``k`` with pivot ``S_k``, line ``k + 1`` gains
    ``-R1^T S^-1 R1`` and line ``k + 2`` gains ``-a S^-1 a`` (``a`` the diagonal
    k <-> k+2 coupling of the second difference along the long axis), and the
    coupling (k+1, k+2) gains ``-F1^T a`` with ``F1 = S^-1 R1``. One ``m x m``
    inverse and two products per line. Each line keeps
    ``H_k = [S^-1; F1^T; a S^-1]`` (3m x m), so a solve is one product and one
    update per line and pass (the solve is Python-overhead bound, the memory
    is ``24 n_long m^2`` bytes).
    """

    def __init__(self, c: Stencil) -> None:
        diag = c[(0, 0)]
        n0, m = diag.shape
        self.n0, self.m = n0, m
        a = c[(2, 0)] if (2, 0) in c else np.zeros((n0, m))
        idx_d, val_d = self._band_layout(c, 0, (-2, -1, 0, 1, 2), m, n0)
        idx_u, val_u = self._band_layout(c, 1, (-1, 0, 1), m, n0)
        hk = np.zeros((n0, 3 * m, m))
        # the band buffers stay zero off their bands: each line only rewrites the bands
        band_d, band_u = np.zeros(m * m), np.zeros(m * m)
        bd, bu = band_d.reshape(m, m), band_u.reshape(m, m)
        s, r1, piv, tmp = (np.empty((m, m)) for _ in range(4))
        upd = np.zeros((m, m))
        for k in range(n0):
            band_d[idx_d] = val_d[k]
            np.subtract(bd, upd, out=s)
            if k >= 2:
                np.multiply(hk[k - 2, 2 * m :], a[k - 2], out=tmp)
                s -= tmp
            # rounding leaves an antisymmetric part in the pivot that the recurrence
            # amplifies (~3x per line on a plate); the exact pivot is symmetric
            np.add(s, s.T, out=piv)
            piv *= 0.5
            si = np.linalg.inv(piv)
            hk[k, :m] = si
            if k < n0 - 2:
                np.multiply(si, a[k][:, None], out=hk[k, 2 * m :])
            if k < n0 - 1:
                band_u[idx_u] = val_u[k]
                if k >= 1:
                    np.multiply(hk[k - 1, m : 2 * m], a[k - 1], out=tmp)
                    np.subtract(bu, tmp, out=r1)
                else:
                    r1[...] = bu
                np.matmul(r1.T, si, out=hk[k, m : 2 * m])  # F1^T = R1^T S^-1
                np.matmul(hk[k, m : 2 * m], r1, out=upd)  # R1^T S^-1 R1
        self.h = hk
        # per-line views for the solves: [S^-1; F1^T; a S^-1] and its tail transposed
        self._fwd = list(hk)
        self._back = [hk[k, m : m + min(2, n0 - 1 - k) * m].T for k in range(n0)]

    @staticmethod
    def _band_layout(
        c: Stencil, d0: int, bands: tuple[int, ...], m: int, n0: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flat indices of the bands of an m x m block and their values for every line."""
        idx, vals = [np.zeros(0, dtype=np.int64)], [np.zeros((n0, 0))]
        for db in bands:
            if (d0, db) not in c:
                continue
            r = np.arange(max(0, -db), min(m, m - db))
            idx.append(r * m + r + db)
            vals.append(c[(d0, db)][:, r])
        return np.concatenate(idx), np.concatenate(vals, axis=1)

    def solve(self, b: np.ndarray) -> np.ndarray:
        """``A^-1 b`` for b of shape (n0, m) or (n0, m, k)."""
        vec = b.ndim == 2
        z = (b[..., None] if vec else b).astype(np.float64, copy=True)
        n0, m = self.n0, self.m
        p = z.shape[2]
        y = np.empty((n0, 3 * m, p))
        fwd, back = self._fwd, self._back
        zf = z.reshape(n0 * m, p)
        for k in range(n0):
            # [S^-1 z_k; F1^T z_k; a S^-1 z_k]: y_k and the updates of lines k+1 and k+2
            yk = y[k]
            np.matmul(fwd[k], z[k], out=yk)
            end = min(k + 3, n0) * m
            zf[(k + 1) * m : end] -= yk[m : m + end - (k + 1) * m]
        x = np.empty_like(z)
        xf = x.reshape(n0 * m, p)
        x[n0 - 1] = y[n0 - 1, :m]
        for k in range(n0 - 2, -1, -1):
            # x_k = y_k - [F1, S^-1 a] [x_{k+1}; x_{k+2}]
            end = min(k + 3, n0) * m
            np.subtract(y[k, :m], back[k] @ xf[(k + 1) * m : end], out=x[k])
        return x[..., 0] if vec else x


def _pcg(
    apply_a: Callable[[np.ndarray], np.ndarray],
    precond: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, list[float]]:
    """Preconditioned CG from ``x0 = M^-1 b``; returns x, iterations, rel. residual, energies.

    The energy ``x^T A x / 2 - b^T x`` is recorded at the start (0, for x = 0), after
    the first preconditioner solve and after every CG step, so a caller can see it
    fall monotonically.
    """
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros_like(b), 0, 0.0, [0.0]
    x = precond(b) if x0 is None else x0.copy()
    r = b - apply_a(x)
    energies = [0.0, -0.5 * float(np.vdot(x, b + r))]
    res = float(np.linalg.norm(r)) / bnorm
    it = 0
    if res <= tol or max_iter <= 0:
        return x, it, res, energies
    z = precond(r)
    p = z.copy()
    rz = float(np.vdot(r, z))
    while it < max_iter:
        ap = apply_a(p)
        pap = float(np.vdot(p, ap))
        if pap <= 0.0:
            break
        alpha = rz / pap
        x += alpha * p
        r -= alpha * ap
        it += 1
        energies.append(-0.5 * float(np.vdot(x, b + r)))
        res = float(np.linalg.norm(r)) / bnorm
        if res <= tol:
            break
        z = precond(r)
        rz_new = float(np.vdot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, it, res, energies


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components: labels 0..n-1 (-1 outside) and n.

    Min-label propagation with pointer jumping, all in array operations; the
    rounds needed grow with the logarithm of a component's extent for compact
    shapes (lamella masks), not with its pixel count.
    """
    n0, n1 = mask.shape
    size = mask.size
    flat_mask = mask.ravel()
    lab = np.where(mask, np.arange(size).reshape(n0, n1), size)
    j0 = mask[1:, :] & mask[:-1, :]
    j1 = mask[:, 1:] & mask[:, :-1]
    while True:
        new = lab.copy()
        np.minimum(new[1:, :], np.where(j0, lab[:-1, :], size), out=new[1:, :])
        np.minimum(new[:-1, :], np.where(j0, lab[1:, :], size), out=new[:-1, :])
        np.minimum(new[:, 1:], np.where(j1, lab[:, :-1], size), out=new[:, 1:])
        np.minimum(new[:, :-1], np.where(j1, lab[:, 1:], size), out=new[:, :-1])
        flat = new.ravel()
        for _ in range(4):
            flat[flat_mask] = flat[flat[flat_mask]]
        if np.array_equal(new, lab):
            break
        lab = new
    out = np.full((n0, n1), -1, dtype=np.int64)
    if not flat_mask.any():
        return out, 0
    roots, inverse = np.unique(lab[mask], return_inverse=True)
    out[mask] = inverse
    return out, int(roots.size)


def _pins(coords: np.ndarray) -> list[int]:
    """Up to three well-spread, non-collinear points of a free component (row indices)."""
    if len(coords) <= 2:
        return list(range(len(coords)))
    p1 = int(np.argmin(coords[:, 0] * 1e6 + coords[:, 1]))
    d1 = ((coords - coords[p1]) ** 2).sum(axis=1)
    p2 = int(np.argmax(d1))
    u = coords[p2] - coords[p1]
    rel = coords - coords[p1]
    dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0]) / max(math.hypot(*u), 1e-12)
    p3 = int(np.argmax(dist))
    return [p1, p2, p3] if dist[p3] >= 0.99 else [p1, p2]


def _top_modes(
    solve_k: Callable[[np.ndarray], np.ndarray],
    apply_g: Callable[[np.ndarray], np.ndarray],
    dof: np.ndarray,
    x: np.ndarray,
    kx: np.ndarray,
    n_modes: int,
    max_iter: int = 30,
    tol: float = 2e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Largest ratios ``mu`` of ``G phi = mu K phi``, their modes and K-products (LOBPCG-type).

    ``x`` (n0, m, p) is the start block and ``kx`` its K-product (the caller
    solved ``x = K^-1 kx``). Each step applies ``K^-1 G`` to the block (an
    exact solve with the factorization, so ``K W = G X`` needs no product) and
    does Rayleigh-Ritz on [X, K^-1 G X, previous direction] in the K inner
    product. It stops when the wanted ratios change by less than ``tol``
    (relative) between steps. Their error falls ~10x per step once converging
    (6%, 1.4%, 0.07%, 0.006% on a windowed lamella), so the default leaves ~0.1%
    in the ratios and a few per cent in the modes, well inside the order-one
    uncertainty of the post-buckling coefficient.
    """
    shape, n = dof.shape, dof.size
    mask = dof[..., None]
    p = x.shape[2]
    nm = min(n_modes, p)
    # each block is kept with its K and G products: (V, K V, G V), flattened to (n, p)
    cur = (x.reshape(n, p), kx.reshape(n, p), apply_g(x).reshape(n, p))
    prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    mu = np.full(p, np.nan)
    it = 0
    for it in range(1, max_iter + 1):
        w = solve_k(cur[2].reshape(shape + (p,))) * mask
        blocks = [cur, (w.reshape(n, p), cur[2], apply_g(w).reshape(n, p))]
        if prev is not None:
            blocks.append(prev)
        ks = np.block([[bi[0].T @ bj[1] for bj in blocks] for bi in blocks])
        gs = np.block([[bi[0].T @ bj[2] for bj in blocks] for bi in blocks])
        lam, v = np.linalg.eigh(0.5 * (ks + ks.T))
        keep = lam > max(float(lam.max()), 0.0) * 1e-12
        if not keep.any():
            break
        t = v[:, keep] / np.sqrt(lam[keep])
        mus, u = np.linalg.eigh(t.T @ (0.5 * (gs + gs.T)) @ t)
        # the block narrows if the basis turned dependent (e.g. every start vector
        # collapsed onto one soft mode)
        order = np.argsort(mus, kind="stable")[::-1][: min(p, t.shape[1])]
        coef = t @ u[:, order]
        cuts = np.cumsum([0] + [b[0].shape[1] for b in blocks])
        parts = [coef[cuts[i] : cuts[i + 1]] for i in range(len(blocks))]
        cur = _combine(blocks, parts, 0)
        prev = _combine(blocks, parts, 1)
        p, nm = len(order), min(nm, len(order))
        mu_new = mus[order]
        change = np.abs(mu_new[:nm] - mu[:nm]) / np.maximum(np.abs(mu_new[:nm]), 1e-12)
        mu = mu_new
        if np.all(change < tol):
            break
    return mu[:nm], cur[0][:, :nm].reshape(shape + (nm,)), cur[1][:, :nm].reshape(shape + (nm,)), it


def _combine(
    blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]], parts: list[np.ndarray], first: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``sum_i block_i @ part_i`` over blocks ``first..``, for a block and its K and G products."""
    out = [blocks[first][j] @ parts[first] for j in range(3)]
    for i in range(first + 1, len(blocks)):
        for j in range(3):
            out[j] += blocks[i][j] @ parts[i]
    return out[0], out[1], out[2]


def _amplitude_cap(
    phi: np.ndarray,
    plate: np.ndarray,
    sigma0: np.ndarray,
    sigma1: np.ndarray,
    h: float,
    biaxial_pa: float,
) -> float:
    """Largest amplitude (m) a buckling wave of shape ``phi`` (peak 1) can physically take.

    A misfit-driven wave takes up excess length: its mean square slope is about
    twice the compressive misfit strain it relieves, so no mode should exceed
    ``2 pi sqrt(eps) / k``, with ``eps`` its slope-weighted compressive strain
    (``-sigma / M`` along each axis, weighted by the slope along it) and ``k``
    its Rayleigh wavenumber (``|grad phi|^2 / phi^2``). The accommodation
    amplitude grows as ``sqrt(mu - 1)`` and this bound as ``sqrt(mu)``, so their
    ratio only rises toward critical: 2.85 for a clamped square at ``mu = 2``,
    and above 1.2 for the clamped strips and squares tried. It does not bind on
    elastic modes; it guards against soft spurious ones (a block hinged on a
    one-pixel ligament has no stiffness to stop it, and its linearised ratio is
    meaningless).
    """
    g2 = np.zeros_like(phi)
    strain = 0.0
    for axis, sigma in ((0, sigma0), (1, sigma1)):
        lo = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        hi = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        d2 = np.where(plate[lo] & plate[hi], (phi[hi] - phi[lo]) ** 2, 0.0)
        ga = np.zeros_like(phi)
        ga[lo] += 0.5 * d2
        ga[hi] += 0.5 * d2
        g2 += ga
        strain += float((np.maximum(-sigma, 0.0) * ga).sum())
    total = float(g2.sum())
    if total <= 0.0:
        return 0.0
    k = math.sqrt(total / float((phi**2).sum())) / h
    eps = strain / total / biaxial_pa
    return 2.0 * math.pi * math.sqrt(eps) / k


def _buckling_start(
    p_rel0: np.ndarray, p_rel1: np.ndarray, dof: np.ndarray, n_modes: int
) -> np.ndarray:
    """Start block for the buckling modes: the compression field, signed at random.

    ``K^-1`` of a load where the plate is compressed is a smooth bump in each
    compressed window, close to the first modes; the fixed-seed signs make the
    other columns independent. Fixed seed: the modes must not depend on the
    caller's seeds.
    """
    p = n_modes + 2  # a 2-4 column solve costs what a 2-column one does
    rng = np.random.default_rng(0x5EED)
    load = np.where(dof, np.maximum(p_rel0, 0.0) + np.maximum(p_rel1, 0.0), 0.0)
    load /= max(float(load.max()), 1e-300)
    signs = rng.choice([-1.0, 1.0], size=dof.shape + (p,))
    signs[..., 0] = 1.0
    return load[..., None] * signs


def _mode_amplitude(a_b: float, mu: float, t: float, c: float, sign: float) -> float:
    """Root of ``(1 - mu) a + a^3 / (c t)^2 = a_b`` on the stable branch.

    With an imperfection, the largest root of its sign (the global minimum of the
    single-mode energy), however small: below critical a gravity-sized
    imperfection is amplified, not dropped. Without one (or, above critical,
    with one under 1e-6 of ``c t``, which only rounding makes), ``0`` below
    critical and ``sign c t sqrt(mu - 1)`` above. Solved in ``x = a / (c t)``,
    ``x^3 + (1 - mu) x = beta``, by Newton's method from an upper bound of the
    wanted root: the cubic is convex and increasing there, so the iterates fall
    monotonically onto it, for any ``beta`` from rounding size to large.
    """
    s = c * t
    beta = a_b / s
    if beta == 0.0 or (mu > 1.0 and abs(beta) < 1e-6):
        return sign * s * math.sqrt(mu - 1.0) if mu > 1.0 else 0.0
    b, p = abs(beta), 1.0 - mu
    # an upper bound of the largest positive root of x^3 + p x = b
    x = min(b / p, b ** (1.0 / 3.0)) if p > 0.0 else math.sqrt(-p) + b ** (1.0 / 3.0)
    for _ in range(200):
        step = (x**3 + p * x - b) / (3.0 * x * x + p)
        x -= step
        if abs(step) <= 1e-15 * x:
            break
    return math.copysign(x * s, beta)


def _gaussian_sagitta(w_m: np.ndarray, plate: np.ndarray, free: np.ndarray, h: float) -> float:
    """Sagitta (m) of a bowl of the bending solution's Gaussian curvature across the plate.

    Why: linear plate theory ignores the membrane strain a doubly curved shape
    needs; that strain over the bending strain is about this sagitta over the
    thickness. The 99th percentile of ``|w_xx w_yy - w_xy^2|`` over free pixels
    (robust to single-pixel spikes at steps) and the shorter side of the free
    plate's bounding box set it.
    """
    s0 = _masked_slope(w_m, plate, 0, h)
    k00 = _masked_curvature(w_m, plate, 0, h)
    k11 = _masked_curvature(w_m, plate, 1, h)
    k01 = _masked_slope(s0, plate, 1, h)
    gauss = np.abs(k00 * k11 - k01**2)[free]
    rows, cols = np.nonzero(free)
    extent = h * min(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    return math.sqrt(float(np.percentile(gauss, 99))) * extent**2 / 8.0


def _masked_slope(f: np.ndarray, mask: np.ndarray, axis: int, h: float) -> np.ndarray:
    """df/dx along ``axis``: central inside, second-order one-sided at an edge.

    At an edge with two plate pixels inward, ``(-3 f0 + 4 f1 - f2) / 2h``: exact
    for a parabola like the central difference, where a two-point difference
    would report the slope half a pixel inward (an error of ~1 / (2 n) of the
    edge slope on an n-pixel plate). With one pixel inward, the two-point one.
    """
    sp = (1, 0) if axis == 0 else (0, 1)
    sm = (-1, 0) if axis == 0 else (0, -1)
    sp2 = (2 * sp[0], 2 * sp[1])
    sm2 = (2 * sm[0], 2 * sm[1])
    fp, fm = _shifted(f, sp, 0.0), _shifted(f, sm, 0.0)
    fpp, fmm = _shifted(f, sp2, 0.0), _shifted(f, sm2, 0.0)
    mp, mm = _shifted(mask, sp, False) & mask, _shifted(mask, sm, False) & mask
    mpp, mmm = mp & _shifted(mask, sp2, False), mm & _shifted(mask, sm2, False)
    out = np.where(
        mp & mm,
        0.5 * (fp - fm),
        np.where(
            mpp,
            0.5 * (-3.0 * f + 4.0 * fp - fpp),
            np.where(
                mmm,
                0.5 * (3.0 * f - 4.0 * fm + fmm),
                np.where(mp, fp - f, np.where(mm, f - fm, 0.0)),
            ),
        ),
    )
    return np.where(mask, out / h, 0.0)


def _masked_curvature(f: np.ndarray, mask: np.ndarray, axis: int, h: float) -> np.ndarray:
    """d2f/dx2 along ``axis`` where defined; an edge node takes its inward neighbour's value."""
    sp = (1, 0) if axis == 0 else (0, 1)
    sm = (-1, 0) if axis == 0 else (0, -1)
    fp, fm = _shifted(f, sp, 0.0), _shifted(f, sm, 0.0)
    mp, mm = _shifted(mask, sp, False) & mask, _shifted(mask, sm, False) & mask
    ok = mp & mm
    k = np.where(ok, (fp - 2.0 * f + fm) / h**2, 0.0)
    kp, km = _shifted(k, sp, 0.0), _shifted(k, sm, 0.0)
    okp, okm = _shifted(ok, sp, False), _shifted(ok, sm, False)
    k = np.where(ok, k, np.where(mp & okp, kp, np.where(mm & okm, km, 0.0)))
    return np.where(mask, k, 0.0)


# ---------------------------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PlateSolution:
    """A lamella's deflection and the tilt field bend contours follow (module doc conventions).

    ``w_m`` (m, along +z), ``tilt_x_rad``/``tilt_y_rad`` (``arctan`` of the
    slopes), ``mean_curvature`` (1/m), all (ny, nx) float64 and 0 outside the
    plate and on clamps; ``buckled`` when any computed mode is past critical.
    ``info`` holds the solver's diagnostics and the load fields (the same keys
    for every solution, an empty plate included):

    - ``method``, ``iterations``, ``residual`` and ``energy_history_j`` (bending
      energy minus its constant, J, per CG step) of the bending solve ``K w = b``;
    - ``membrane``: ``"off"`` (no membrane force, or ``buckling_modes=0``),
      ``"linear"`` (every computed ratio below 1: ``(K - G) w = b`` solved, then
      the computed modes set to their nonlinear amplitude) or ``"post-buckled"``
      (the bending solution plus the computed modes at their post-buckling
      amplitude); ``membrane_iterations``/``membrane_residual`` of the linear solve;
    - ``eigen_curvature_per_m`` ((kxx, kyy, kxy)), ``prestress_pa`` ((sxx, syy),
      Pa, the membrane force over the local thickness the solve used),
      ``midplane_offset_m``;
    - per computed mode: ``buckling_ratio`` (sigma / sigma_cr), ``mode_amplitude_m``,
      ``bending_projection_m`` (``a_b``), ``linear_projection_m`` (what the
      returned amplitude replaced), ``mode_thickness_m``, ``mode_amplitude_cap_m``
      (the geometric bound), ``mode_shapes`` ((ny, nx), peak 1);
      ``eig_iterations``;
    - ``gaussian_sagitta_over_thickness``, ``small_deflection`` (that ratio below
      1) and ``deflection_over_thickness`` (module doc, Limits); ``n_dof``,
      ``components``/``free_components``, ``timing_ms``.
    """

    w_m: np.ndarray
    tilt_x_rad: np.ndarray
    tilt_y_rad: np.ndarray
    mean_curvature: np.ndarray
    buckled: bool
    info: dict[str, Any]


def _base_info(shape: tuple[int, int]) -> dict[str, Any]:
    """The info dict of a solution with nothing solved: every key, zero values."""
    z = np.zeros(shape)
    return {
        "method": "none",
        "iterations": 0,
        "residual": 0.0,
        "energy_history_j": [0.0],
        "membrane": "off",
        "membrane_iterations": 0,
        "membrane_residual": 0.0,
        "n_dof": 0,
        "components": 0,
        "free_components": 0,
        "eigen_curvature_per_m": (z, z.copy(), z.copy()),
        "prestress_pa": (z.copy(), z.copy()),
        "midplane_offset_m": z.copy(),
        "buckling_ratio": [],
        "mode_amplitude_m": [],
        "bending_projection_m": [],
        "linear_projection_m": [],
        "mode_thickness_m": [],
        "mode_amplitude_cap_m": [],
        "mode_shapes": [],
        "eig_iterations": 0,
        "deflection_over_thickness": 0.0,
        "gaussian_sagitta_over_thickness": 0.0,
        "small_deflection": True,
        "timing_ms": {},
    }


def solve_plate(
    thickness_m: np.ndarray,
    pixel_m: float,
    inside: np.ndarray,
    clamp: np.ndarray | None,
    loads: LamellaLoads,
    material: PlateMaterial,
    *,
    tol: float = 1e-8,
    max_iter: int = 50,
    eig_tol: float = 2e-2,
    preconditioner: Literal["block", "jacobi"] = "block",
    max_factor_bytes: float = float(1 << 30),
) -> PlateSolution:
    """Deflection and tilt of a stressed plate of variable thickness (module doc).

    ``thickness_m`` (ny, nx) in metres; ``inside`` (bool) the lamella; ``clamp``
    (bool or None) pixels held at zero deflection and slope (the weld to the
    post). ``tol`` is CG's relative residual; ``eig_tol`` the relative change of
    the buckling ratios at which their iteration stops; ``preconditioner="jacobi"``
    swaps the exact block factorization for the diagonal, a slow independent path
    kept to check the fast one (membrane coupling and buckling are then not
    computed). ``max_factor_bytes`` refuses a grid whose factorization
    (``24 n_long n_short^2`` bytes) would need more memory: solve on a coarser
    mechanics grid and interpolate.

    Speed (one core of a 2026 laptop, the speed test's 128 x 256
    lamella, best of 9): 48 ms bending only (38 of them to factor), 69 ms
    post-buckled with one mode, 78 ms with three, 80 ms below critical with the
    linear ``(K - G)`` solve (5 CG steps, 11 ms); 64 x 128 takes 9, 14 and
    17 ms. Other jobs on the machine can add 1.5x or more.
    """
    clock = {"start": time.perf_counter()}
    t_in = np.asarray(thickness_m, dtype=np.float64)
    if t_in.ndim != 2:
        raise ValueError("thickness_m must be a 2D array")
    if not (pixel_m > 0.0 and math.isfinite(pixel_m)):
        raise ValueError("pixel_m must be positive and finite")
    if preconditioner not in ("block", "jacobi"):
        raise ValueError("preconditioner must be 'block' or 'jacobi'")
    shape = t_in.shape
    ny, nx = shape
    inside_a = np.asarray(inside, dtype=bool)
    clamp_a = np.zeros(shape, dtype=bool) if clamp is None else np.asarray(clamp, dtype=bool)
    if inside_a.shape != shape or clamp_a.shape != shape:
        raise ValueError("inside and clamp must have the thickness map's shape")
    n_long, n_short = max(ny, nx), min(ny, nx)
    factor_bytes = 24.0 * n_long * n_short**2
    if preconditioner == "block" and factor_bytes > max_factor_bytes:
        raise ValueError(
            f"a {ny} x {nx} grid needs ~{factor_bytes / 2**30:.1f} GiB to factor "
            f"(max_factor_bytes = {max_factor_bytes / 2**30:.1f} GiB); solve on a coarser "
            "mechanics grid (64 x 128 to 128 x 256) and interpolate the tilt"
        )
    finite = np.isfinite(t_in)
    free_px = inside_a & finite & (t_in > 0.0) & ~clamp_a
    plate_o = free_px | clamp_a
    zeros = np.zeros(shape)
    kxx_o, kyy_o, kxy_o = eigen_curvature_field(t_in, pixel_m, loads, material, free_px)
    pre = loads.prestress_pa
    sxx_in, syy_in = pre if isinstance(pre, tuple) else (pre, pre)
    sxx_o = _field(sxx_in, shape, "prestress_pa")
    syy_o = _field(syy_in, shape, "prestress_pa")
    z0_o = _field(loads.midplane_offset_m, shape, "midplane_offset_m")
    sh_o = _field(loads.front_stress_pa, shape, "front_stress_pa") * _field(
        loads.front_layer_m, shape, "front_layer_m"
    ) + _field(loads.back_stress_pa, shape, "back_stress_pa") * _field(
        loads.back_layer_m, shape, "back_layer_m"
    )
    info = _base_info(shape)
    info["eigen_curvature_per_m"] = (kxx_o, kyy_o, kxy_o)
    if not free_px.any():
        info["midplane_offset_m"] = np.where(plate_o, z0_o, 0.0)
        return PlateSolution(zeros, zeros.copy(), zeros.copy(), zeros.copy(), False, info)
    e_mod, nu = material.youngs_pa, material.poisson
    h = pixel_m

    # internal layout: lines of the short axis along the long axis
    transpose = nx >= ny

    def to_int(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a.T) if transpose else np.asarray(a)

    def to_out(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a.T) if transpose else a

    plate = to_int(plate_o)
    clamped = to_int(clamp_a)
    free = to_int(free_px)
    t_max = float(t_in[free_px].max())
    t_int = to_int(np.where(plate_o, np.nan_to_num(t_in, nan=0.0), 0.0))
    t_eff = np.where(clamped, np.maximum(t_int, t_max), t_int)
    k00, k11 = (to_int(kxx_o), to_int(kyy_o)) if transpose else (to_int(kyy_o), to_int(kxx_o))
    k01 = to_int(kxy_o)
    # internal axis 0 is x when transposed
    s_axis = (to_int(sxx_o), to_int(syy_o)) if transpose else (to_int(syy_o), to_int(sxx_o))
    n0, n1 = plate.shape

    # connected pieces; a piece without clamp is held by three pins and re-gauged
    labels, n_comp = _label_components(plate)
    held = set(np.unique(labels[clamped]).tolist())
    free_comps = [c for c in range(n_comp) if c not in held]
    pins = np.zeros_like(plate)
    comp_pixels: dict[int, np.ndarray] = {}
    for comp in free_comps:
        rr, cc = np.nonzero(labels == comp)
        comp_pixels[comp] = np.stack([rr, cc], axis=1)
        for i in _pins(comp_pixels[comp].astype(np.float64)):
            pins[rr[i], cc[i]] = True
    dof = free & ~pins

    t_ref = float(np.median(t_int[free]))
    d_ref = flexural_rigidity(t_ref, e_mod, nu)
    d_rel = np.where(plate, (t_eff / t_ref) ** 3, 0.0)
    e00, e11, e01 = (np.where(free, k * h, 0.0) for k in (k00, k11, k01))

    # membrane force (N/m, tension positive) per node and axis: the caller's prestress, its
    # net force removed on free pieces, plus the layers' common-strain estimate
    n_user = [np.where(free, s * t_int, 0.0) for s in s_axis]
    for comp in free_comps:
        sel = (labels == comp) & free
        tc = t_int[sel]
        for nu_axis in n_user:
            nu_axis[sel] -= tc * nu_axis[sel].sum() / tc.sum()
    n_layer = np.zeros((n0, n1))
    if loads.layer_prestress and np.any(sh_o[free_px] != 0.0):
        sh = to_int(sh_o)
        for comp in range(n_comp):
            sel = (labels == comp) & free
            if not sel.any():
                continue
            tc, sc = t_int[sel], sh[sel]
            n_layer[sel] = sc - tc * sc.sum() / tc.sum()
    n_mem = [n_user[0] + n_layer, n_user[1] + n_layer]
    t_div = np.where(free, t_int, 1.0)
    sigma = [np.where(free, n / t_div, 0.0) for n in n_mem]
    p_rel = [np.where(free, -n * h * h / d_ref, 0.0) for n in n_mem]

    # stiffness, load, regularisation, scaling
    c_raw, rhs = _assemble_bending(plate, clamped, d_rel, e00, e11, e01, nu)
    if loads.include_gravity:
        q = material.density_kg_m3 * STANDARD_GRAVITY_M_S2 * loads.gravity_z * t_int
        rhs += np.where(free, q * h**3 / d_ref, 0.0)
    span = float(max(n0, n1))
    c_raw[(0, 0)] += np.where(dof, 1e-4 * d_rel / span**4, 0.0)
    diag = np.where(dof, c_raw[(0, 0)], 1.0)
    sd = np.where(dof, 1.0 / np.sqrt(np.maximum(diag, 1e-300)), 0.0)
    c_k = _mask_and_scale(c_raw, dof, sd)
    c_k[(0, 0)] = np.where(dof, c_k[(0, 0)], 1.0)

    # membrane coupling: needs the factorization, buckling_modes > 0 and a force somewhere
    membrane = (
        preconditioner == "block"
        and loads.buckling_modes > 0
        and bool(np.any(p_rel[0][free] != 0.0) or np.any(p_rel[1][free] != 0.0))
    )
    c_g: Stencil = {}
    z0 = to_int(np.where(plate_o, z0_o, 0.0))
    if membrane:
        c_g_raw = _assemble_geometric(plate, free, p_rel[0], p_rel[1])
        c_g = _mask_and_scale(c_g_raw, dof, sd)
        if np.any(z0 != 0.0):
            # the eccentric membrane force: (K - G) w = b + G z0 (z0 in pixels, as w)
            rhs = rhs + _apply(c_g_raw, z0 / h)
    b = np.where(dof, rhs * sd, 0.0)
    clock["assemble"] = time.perf_counter()

    def apply_k(x: np.ndarray) -> np.ndarray:
        return _apply(c_k, x)

    ldl: _BlockLDL | None = None
    precond: Callable[[np.ndarray], np.ndarray]
    if preconditioner == "block":
        ldl = _BlockLDL(c_k)
        precond = ldl.solve
    else:
        precond = np.copy  # the scaled system has a unit diagonal
    clock["factor"] = time.perf_counter()
    # buckling needs compression somewhere free; its start block rides on the first solve
    compression = membrane and bool(np.any(p_rel[0][dof] > 0.0) or np.any(p_rel[1][dof] > 0.0))
    x0 = x_start = start = None
    if ldl is not None and compression:
        start = _buckling_start(p_rel[0], p_rel[1], dof, loads.buckling_modes)
        both = ldl.solve(np.concatenate([b[..., None], start], axis=2))
        x0, x_start = both[..., 0], both[..., 1:] * dof[..., None]
    y_b, iters, res, energies = _pcg(apply_k, precond, b, tol, max_iter, x0)
    clock["cg"] = time.perf_counter()
    sagitta = _gaussian_sagitta(sd * y_b * h, plate, free, h)

    # buckling: the largest load ratios of the linearised stability problem
    mu_arr = np.zeros(0)
    modes = kmodes = np.zeros((n0, n1, 0))
    eig_iters = 0
    if ldl is not None and x_start is not None and start is not None:

        def apply_g(x: np.ndarray) -> np.ndarray:
            return _apply(c_g, x)

        mu_arr, modes, kmodes, eig_iters = _top_modes(
            ldl.solve, apply_g, dof, x_start, start, loads.buckling_modes, tol=eig_tol
        )
    clock["buckling"] = time.perf_counter()

    # below critical: (K - G) w = b, CG preconditioned by K^-1 with the computed modes
    # deflated (exact for an exact mode: K^-1 + phi phi^T (1 / (1 - mu) - 1) / phi^T K phi)
    y_ref = y_b
    regime = "off"
    m_iters, m_res = 0, 0.0
    if membrane and ldl is not None and (mu_arr.size == 0 or float(mu_arr.max()) < 1.0):
        regime = "linear"
        defl = [
            (
                modes[..., i],
                1.0 / (1.0 - float(mu)) - 1.0,
                float(np.vdot(modes[..., i], kmodes[..., i])),
            )
            for i, mu in enumerate(mu_arr)
            if float(mu) > 0.0
        ]
        c_a = {o: (c_k[o] - c_g[o]) if o in c_g else c_k[o] for o in c_k}
        for o in c_g:
            c_a.setdefault(o, -c_g[o])
        solve_k = ldl.solve

        def apply_a(x: np.ndarray) -> np.ndarray:
            return _apply(c_a, x)

        def precond_a(r: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
            z = solve_k(r) if z is None else z.copy()
            for phi, coef, norm in defl:
                z += phi * (float(np.vdot(phi, r)) * coef / norm)
            return z

        if float(np.linalg.norm(b)) > 0.0:
            y_lin, m_iters, m_res, _ = _pcg(apply_a, precond_a, b, tol, max_iter, precond_a(b, y_b))
            if np.all(np.isfinite(y_lin)) and m_res <= max(tol, 1e-6):
                y_ref = y_lin
            else:  # the computed ratios were optimistic: fall back to the bending solution
                regime = "post-buckled"
    elif membrane:
        regime = "post-buckled"
    clock["membrane"] = time.perf_counter()

    # each computed mode at its nonlinear (single-mode von Karman) amplitude
    w_px = sd * y_ref
    mode_info: dict[str, list[Any]] = {
        k: []
        for k in (
            "buckling_ratio",
            "mode_amplitude_m",
            "bending_projection_m",
            "linear_projection_m",
            "mode_thickness_m",
            "mode_amplitude_cap_m",
            "mode_shapes",
        )
    }
    if mu_arr.size:
        signs = np.random.default_rng(loads.buckling_seed).choice([-1.0, 1.0], size=mu_arr.size)
        for i, mu in enumerate(mu_arr):
            if not mu > 0.0:
                continue
            phi_w = sd * modes[..., i]
            peak = phi_w.flat[int(np.argmax(np.abs(phi_w)))]
            phi_w = phi_w / peak
            # projections on the mode in the K inner product, in metres at the mode's peak
            norm = float(np.vdot(modes[..., i], kmodes[..., i]))
            a_b = float(np.vdot(kmodes[..., i], y_b)) / norm * peak * h
            a_ref = float(np.vdot(kmodes[..., i], y_ref)) / norm * peak * h
            wt = phi_w**2
            t_mode = float((wt * t_int).sum() / wt.sum())
            a = _mode_amplitude(a_b, float(mu), t_mode, loads.postbuckling_coeff, float(signs[i]))
            cap = _amplitude_cap(phi_w, plate, sigma[0], sigma[1], h, material.biaxial_modulus_pa)
            a = math.copysign(min(abs(a), max(cap, abs(a_b))), a)
            w_px = w_px + (a - a_ref) / h * phi_w
            mode_info["buckling_ratio"].append(float(mu))
            mode_info["mode_amplitude_m"].append(a)
            mode_info["bending_projection_m"].append(a_b)
            mode_info["linear_projection_m"].append(a_ref)
            mode_info["mode_thickness_m"].append(t_mode)
            mode_info["mode_amplitude_cap_m"].append(cap)
            mode_info["mode_shapes"].append(to_out(np.where(plate, phi_w, 0.0)))

    # free pieces: relative to their own least-squares plane
    for px in comp_pixels.values():
        rr, cc = px[:, 0], px[:, 1]
        basis = np.stack([np.ones(len(rr)), rr.astype(float), cc.astype(float)], axis=1)
        coef, *_ = np.linalg.lstsq(basis, w_px[rr, cc], rcond=None)
        w_px[rr, cc] -= basis @ coef

    w_o = to_out(np.where(plate, w_px * h, 0.0))
    slope_x = _masked_slope(w_o, plate_o, 1, h)
    slope_y = _masked_slope(w_o, plate_o, 0, h)
    kxx = _masked_curvature(w_o, plate_o, 1, h)
    kyy = _masked_curvature(w_o, plate_o, 0, h)
    tilt_x, tilt_y = np.arctan(slope_x), np.arctan(slope_y)
    curv = 0.5 * (kxx + kyy)
    w_o = np.where(plate_o, w_o, 0.0)
    # clamps are rigid: no tilt, no curvature
    tilt_x, tilt_y, curv = (np.where(free_px, a, 0.0) for a in (tilt_x, tilt_y, curv))
    t_safe = np.where(free_px, t_in, np.inf)
    s_out = (to_out(sigma[0]), to_out(sigma[1]))
    clock["end"] = time.perf_counter()
    info.update(
        {
            "method": "block-LDL-preconditioned CG" if ldl is not None else "Jacobi CG",
            "iterations": iters,
            "residual": res,
            "energy_history_j": [e * d_ref for e in energies],
            "membrane": regime,
            "membrane_iterations": m_iters,
            "membrane_residual": m_res,
            "n_dof": int(dof.sum()),
            "components": n_comp,
            "free_components": len(free_comps),
            "prestress_pa": s_out if transpose else (s_out[1], s_out[0]),
            "midplane_offset_m": np.where(plate_o, z0_o, 0.0),
            "eig_iterations": eig_iters,
            "deflection_over_thickness": float(np.max(np.abs(w_o) / t_safe)),
            "gaussian_sagitta_over_thickness": float(sagitta / t_ref),
            "small_deflection": bool(sagitta / t_ref < 1.0),
            "timing_ms": {
                "assemble": 1e3 * (clock["assemble"] - clock["start"]),
                "factor": 1e3 * (clock["factor"] - clock["assemble"]),
                "cg": 1e3 * (clock["cg"] - clock["factor"]),
                "buckling": 1e3 * (clock["buckling"] - clock["cg"]),
                "membrane": 1e3 * (clock["membrane"] - clock["buckling"]),
                "total": 1e3 * (clock["end"] - clock["start"]),
            },
        }
    )
    info.update(mode_info)
    buckled = any(m >= 1.0 for m in mode_info["buckling_ratio"])
    return PlateSolution(w_o, tilt_x, tilt_y, curv, buckled, info)


__all__ = [
    "PLATE_MATERIALS",
    "STANDARD_GRAVITY_M_S2",
    "Deposit",
    "LamellaLoads",
    "PlateMaterial",
    "PlateSolution",
    "buckling_critical_stress",
    "cantilever_gravity_deflection",
    "eigen_curvature_field",
    "flexural_rigidity",
    "isotropic_from_cubic",
    "plate_material",
    "smooth_random_field",
    "solve_plate",
    "stoney_curvature",
]
