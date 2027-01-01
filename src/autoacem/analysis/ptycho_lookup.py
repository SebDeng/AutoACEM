"""A lookup table for a 4D-STEM scan: dose, step, defocus and window from the column's numbers.

Every number here is arithmetic on quantities the repository already
records — the EMPAD's angular pixel and frame-time floor, the convergence
semi-angle at each high tension — and on three relations: the geometric
ceiling ``(alpha + theta_max) / lambda``, the single-side-band limit
``lambda / (2 alpha)``, and the dose a raster lays down, ``I t / (e s^2)``.
It answers, in one call, the questions that come up when a scan is planned:

- what dose a step lays down at a current the column has, and what step a
  target dose forces once the frame time and the current are at their floors;
- how much defocus that step needs before the probe overlaps its neighbours
  (the defocused geometry), and whether the probe then still fits the
  reconstruction's real-space window, which only the camera length sets
  (``lambda / angular pixel``; zero-padding the patterns refines the object
  pixel and leaves the window alone);
- which lattice spacings the raster still lets SSB read, ``1 / (2 s)``.

It predicts nothing about the reconstruction: dose thresholds, column
widths and resolved pairs are the twin's to measure, and a row
here only says whether an acquisition is geometrically possible. The probe
widths are the aberration-free Airy figures — an approximation the twin's
own probe does not need — and a defocus below the depth of focus is
reported as "focused".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from ..config import ACEM_CAMERAS, CameraGeometry
from ..physics.wave.units import interaction_parameter, wavelength_a

ELEMENTARY_CHARGE_C = 1.602176634e-19

#: The EMPAD's frame-time floor: 1100 frames per second.
EMPAD_FRAME_FLOOR_S = 1.0 / 1100.0
#: A typical constant drift: 3 Å over a 65 s scan.
TYPICAL_DRIFT_M_PER_S = 4.6e-12
#: The convergence semi-angle at each high tension. 200 kV has no measured
#: value, so it is absent.
COLUMN_APERTURE_RAD: dict[float, float] = {80e3: 21.4e-3, 300e3: 30e-3}

EMPAD: CameraGeometry = next(c for c in ACEM_CAMERAS if c.name == "EMPAD")


@dataclass(frozen=True)
class Feature:
    """A projected spacing worth reading, in ångström, and its name."""

    name: str
    spacing_a: float


MAPBI3_LATTICE_A = 8.849
#: Tetragonal MAPbI3 [001], the ``h + k = 4n`` reflections every column adds
#: to, and the equatorial iodine pair the 8.7° octahedral tilt splits.
MAPBI3_FEATURES: tuple[Feature, ...] = (
    Feature("(220)", MAPBI3_LATTICE_A / math.sqrt(8.0)),
    Feature("(400)", MAPBI3_LATTICE_A / 4.0),
    Feature("(440)", MAPBI3_LATTICE_A / math.sqrt(32.0)),
    Feature("(620)", MAPBI3_LATTICE_A / math.sqrt(40.0)),
    Feature("(800)", MAPBI3_LATTICE_A / 8.0),
    Feature("I pair", 0.96),
)

TMD_LATTICE_A = 3.16
_TMD_D100 = TMD_LATTICE_A * math.sqrt(3.0) / 2.0
#: A hexagonal dichalcogenide's first six orders, ``d_100 / sqrt(h^2 + hk +
#: k^2)``, out to the (220) at 0.79 Å.
TMD_FEATURES: tuple[Feature, ...] = (
    Feature("(100)", _TMD_D100),
    Feature("(110)", _TMD_D100 / math.sqrt(3.0)),
    Feature("(200)", _TMD_D100 / 2.0),
    Feature("(210)", _TMD_D100 / math.sqrt(7.0)),
    Feature("(300)", _TMD_D100 / 3.0),
    Feature("(220)", _TMD_D100 / math.sqrt(12.0)),
)

Material = Literal["mapbi3", "tmd", "none"]
MATERIALS: dict[str, tuple[tuple[Feature, ...], float | None]] = {
    "mapbi3": (MAPBI3_FEATURES, MAPBI3_LATTICE_A),
    "tmd": (TMD_FEATURES, TMD_LATTICE_A),
    "none": ((), None),
}


def column_aperture_rad(ht_v: float) -> float:
    """The semi-angle the column runs at ``ht_v``, or a ValueError naming the blank."""
    try:
        return COLUMN_APERTURE_RAD[float(ht_v)]
    except KeyError:
        known = ", ".join(f"{v / 1e3:g} kV" for v in sorted(COLUMN_APERTURE_RAD))
        raise ValueError(
            f"no convergence semi-angle is on record for {ht_v / 1e3:g} kV (known: {known}); "
            "give --aperture-mrad"
        ) from None


@dataclass(frozen=True)
class Column:
    """One acquisition setting: the optics, the camera, and the current and frame time."""

    ht_v: float
    aperture_rad: float
    camera_length_m: float = 0.270
    current_a: float = 5e-12
    frame_s: float = EMPAD_FRAME_FLOOR_S
    camera: CameraGeometry = EMPAD
    scan_size: int = 96
    #: The probe diameter a step must be covered by, in steps.
    overlap: float = 3.0

    def __post_init__(self) -> None:
        for name in ("ht_v", "aperture_rad", "camera_length_m", "current_a", "frame_s", "overlap"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.scan_size < 1:
            raise ValueError(f"scan_size must be at least 1, got {self.scan_size!r}")


@dataclass(frozen=True)
class Geometry:
    """What the optics and the camera fix before any scan is chosen. Lengths in ångström."""

    wavelength_a: float
    #: The interaction parameter, rad per (V·Å): the phase per projected potential.
    sigma_rad_per_v_a: float
    angular_pixel_rad: float
    edge_rad: float
    disc_radius_px: float
    #: The reconstruction's object pixel, ``lambda / (2 theta_max)``.
    object_pixel_a: float
    #: The real-space window a probe must fit in, ``lambda / angular pixel``.
    window_a: float
    #: The geometric ceiling, ``lambda / (alpha + theta_max)``.
    ceiling_a: float
    #: SSB's transfer limit, ``lambda / (2 alpha)``.
    ssb_limit_a: float
    #: An aberration-free probe: its FWHM and the Airy first-zero diameter.
    probe_fwhm_a: float
    airy_diameter_a: float
    #: The depth of focus, ``lambda / alpha^2``.
    depth_of_focus_a: float
    electrons_per_pattern: float


def geometry(col: Column) -> Geometry:
    lam = wavelength_a(col.ht_v)
    n = col.camera.shape[1]
    edge = col.camera.max_angle_rad * col.camera.reference_camera_length_m / col.camera_length_m
    pixel = 2.0 * edge / n
    alpha = col.aperture_rad
    return Geometry(
        wavelength_a=lam,
        sigma_rad_per_v_a=interaction_parameter(col.ht_v),
        angular_pixel_rad=pixel,
        edge_rad=edge,
        disc_radius_px=alpha / pixel,
        object_pixel_a=lam / (2.0 * edge),
        window_a=lam / pixel,
        ceiling_a=lam / (alpha + edge),
        ssb_limit_a=lam / (2.0 * alpha),
        probe_fwhm_a=0.52 * lam / alpha,
        airy_diameter_a=1.22 * lam / alpha,
        depth_of_focus_a=lam / (alpha * alpha),
        electrons_per_pattern=electrons_per_pattern(col.current_a, col.frame_s),
    )


def electrons_per_pattern(current_a: float, frame_s: float) -> float:
    return current_a * frame_s / ELEMENTARY_CHARGE_C


def dose_e_per_a2(electrons: float, step_a: float) -> float:
    """``I t / (e s^2)``: the electrons one pattern holds, spread over one step's square."""
    return electrons / (step_a * step_a)


def step_for_dose_a(electrons: float, dose_e_per_a2_: float) -> float:
    """The step that lays ``dose`` down when every pattern holds ``electrons``."""
    if dose_e_per_a2_ <= 0.0:
        raise ValueError(f"dose must be positive, got {dose_e_per_a2_!r}")
    return math.sqrt(electrons / dose_e_per_a2_)


def probe_diameter_a(col: Column, defocus_m: float) -> float:
    """The probe's diameter at ``defocus``: the Airy disc and the shadow ``2 alpha df`` in quadrature."""
    g = geometry(col)
    shadow = 2.0 * col.aperture_rad * abs(defocus_m) * 1e10
    return math.hypot(g.airy_diameter_a, shadow)


def defocus_for_overlap_m(col: Column, step_a: float) -> float:
    """The smallest |defocus| that makes the probe ``col.overlap`` steps wide; 0 if it already is."""
    g = geometry(col)
    wanted = col.overlap * step_a
    if wanted <= g.airy_diameter_a:
        return 0.0
    return math.sqrt(wanted * wanted - g.airy_diameter_a**2) / (2.0 * col.aperture_rad) * 1e-10


@dataclass(frozen=True)
class Row:
    """One scan: a step and everything it fixes."""

    step_a: float
    dose_e_per_a2: float
    field_a: float
    scan_s: float
    #: The drift accumulated over the scan at the rate given, or None without one.
    drift_a: float | None
    #: SSB's raster limit, ``2 s``: a spacing below it is not sampled.
    raster_limit_a: float
    #: The focused probe's Airy diameter over the step.
    focused_overlap: float
    #: |defocus| for ``col.overlap``, metres; 0 when the focused probe already overlaps.
    defocus_m: float
    #: True when that defocus is below the depth of focus, i.e. the scan is a focused one.
    focused: bool
    probe_diameter_a: float
    #: The probe against the reconstruction's window: at or under 1 fits.
    window_fill: float

    @property
    def fits_window(self) -> bool:
        return self.window_fill <= 1.0

    def passes(self, feature: Feature) -> bool:
        """Whether the raster samples the feature's spacing for SSB."""
        return feature.spacing_a >= self.raster_limit_a


def row_for_step(col: Column, step_a: float, *, drift_m_per_s: float | None = None) -> Row:
    if step_a <= 0.0:
        raise ValueError(f"step must be positive, got {step_a!r}")
    g = geometry(col)
    scan_s = col.scan_size * col.scan_size * col.frame_s
    defocus_m = defocus_for_overlap_m(col, step_a)
    probe = probe_diameter_a(col, defocus_m)
    return Row(
        step_a=step_a,
        dose_e_per_a2=dose_e_per_a2(g.electrons_per_pattern, step_a),
        field_a=col.scan_size * step_a,
        scan_s=scan_s,
        drift_a=None if drift_m_per_s is None else drift_m_per_s * scan_s * 1e10,
        raster_limit_a=2.0 * step_a,
        focused_overlap=g.airy_diameter_a / step_a,
        defocus_m=defocus_m,
        focused=defocus_m * 1e10 < g.depth_of_focus_a,
        probe_diameter_a=probe,
        window_fill=probe / g.window_a,
    )


def row_for_dose(col: Column, dose_e_per_a2_: float, *, drift_m_per_s: float | None = None) -> Row:
    step = step_for_dose_a(geometry(col).electrons_per_pattern, dose_e_per_a2_)
    return row_for_step(col, step, drift_m_per_s=drift_m_per_s)


def _fmt(x: float, digits: int = 3) -> str:
    """A number for the table: fixed for the readable range, scientific outside it."""
    if x == 0.0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.{digits}g}"
    return f"{x:.2e}"


def render_geometry(col: Column) -> list[str]:
    g = geometry(col)
    return [
        (
            f"{col.ht_v / 1e3:g} kV, alpha {col.aperture_rad * 1e3:g} mrad, {col.camera.name} at "
            f"{col.camera_length_m * 1e3:g} mm, {col.scan_size}x{col.scan_size} positions, "
            f"{col.frame_s * 1e3:.3g} ms per pattern"
        ),
        f"  lambda {g.wavelength_a * 100:.3f} pm, sigma {g.sigma_rad_per_v_a * 1e3:.3f} mrad/(V.A)",
        (
            f"  camera: {g.angular_pixel_rad * 1e3:.3f} mrad/px, edge {g.edge_rad * 1e3:.1f} mrad, "
            f"bright-field disc radius {g.disc_radius_px:.1f} px"
        ),
        (
            f"  reconstruction: object pixel {g.object_pixel_a:.3f} A, probe window "
            f"{g.window_a:.1f} A, geometric ceiling {g.ceiling_a * 100:.1f} pm"
        ),
        (
            f"  probe: FWHM {g.probe_fwhm_a:.2f} A, Airy diameter {g.airy_diameter_a:.2f} A, "
            f"depth of focus {g.depth_of_focus_a / 10:.2g} nm; "
            f"SSB limit lambda/2alpha {g.ssb_limit_a:.3f} A"
        ),
    ]


def rows_for(
    col: Column,
    *,
    currents_a: tuple[float, ...],
    steps_a: tuple[float, ...] = (),
    doses: tuple[float, ...] = (),
    drift_m_per_s: float | None = None,
) -> list[tuple[float, Row]]:
    """One row per current and step, then per current and target dose, each paired with its current."""
    rows: list[tuple[float, Row]] = []
    for current_a in currents_a:
        c = replace(col, current_a=current_a)
        rows += [(current_a, row_for_step(c, s, drift_m_per_s=drift_m_per_s)) for s in steps_a]
        rows += [(current_a, row_for_dose(c, d, drift_m_per_s=drift_m_per_s)) for d in doses]
    return rows


def tabulate(
    rows: list[tuple[float, Row]],
    *,
    features: tuple[Feature, ...] = (),
    lattice_a: float | None = None,
) -> tuple[list[str], list[list[str]]]:
    """The table as strings: its header and one line per (current, row), for any renderer."""
    head = ["pA", "step A", "field nm"]
    if lattice_a is not None:
        head.append("cells")
    head += ["e/pattern", "dose e/A2", "scan s"]
    if rows and rows[0][1].drift_a is not None:
        head.append("drift A")
    head += ["SSB raster A", "focused x", "defocus nm", "probe A", "window"]
    if features:
        head.append("SSB passes")
    table: list[list[str]] = []
    for current_a, r in rows:
        line = [_fmt(current_a * 1e12), _fmt(r.step_a), _fmt(r.field_a / 10.0)]
        if lattice_a is not None:
            line.append(f"{(r.field_a / lattice_a) ** 2:.0f}")
        line += [_fmt(r.dose_e_per_a2 * r.step_a**2), _fmt(r.dose_e_per_a2), _fmt(r.scan_s)]
        if r.drift_a is not None:
            line.append(_fmt(r.drift_a, 2))
        line += [
            _fmt(r.raster_limit_a),
            _fmt(r.focused_overlap, 2),
            "focused" if r.focused else _fmt(r.defocus_m * 1e9),
            _fmt(r.probe_diameter_a),
            f"{r.window_fill:.0%}" + ("" if r.fits_window else " NO"),
        ]
        if features:
            passing = [f.name for f in features if r.passes(f)]
            line.append(", ".join(passing) if passing else "none")
        table.append(line)
    return head, table


def render_rows(
    rows: list[tuple[float, Row]],
    *,
    features: tuple[Feature, ...] = (),
    lattice_a: float | None = None,
    markdown: bool = False,
) -> list[str]:
    """One line per (current, row), aligned text or a Markdown table."""
    head, table = tabulate(rows, features=features, lattice_a=lattice_a)
    widths = [max([len(h), *(len(row[i]) for row in table)]) for i, h in enumerate(head)]
    if markdown:
        out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
        out += ["| " + " | ".join(row) + " |" for row in table]
        return out
    out = ["  ".join(h.ljust(w) for h, w in zip(head, widths, strict=True))]
    out += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in table]
    return out


def lookup(
    col: Column,
    *,
    currents_a: tuple[float, ...],
    steps_a: tuple[float, ...] = (),
    doses: tuple[float, ...] = (),
    drift_m_per_s: float | None = None,
    material: str = "none",
    markdown: bool = False,
) -> str:
    """The whole table as text: the geometry, then one row per current and step or dose."""
    if material not in MATERIALS:
        raise ValueError(f"material is one of {sorted(MATERIALS)}, got {material!r}")
    features, lattice_a = MATERIALS[material]
    rows = rows_for(
        col, currents_a=currents_a, steps_a=steps_a, doses=doses, drift_m_per_s=drift_m_per_s
    )
    lines = render_geometry(col)
    if features:
        lines.append(
            "  features: "
            + ", ".join(f"{f.name} {f.spacing_a:.2f} A" for f in features)
            + " (SSB passes = the raster samples it; PtyRAD is not raster-limited)"
        )
    lines.append("")
    lines += render_rows(rows, features=features, lattice_a=lattice_a, markdown=markdown)
    lines.append("")
    lines.append(
        "  defocus: |C1| for the probe to cover "
        f"{col.overlap:g} steps (either sign; the twin's C1 < 0 is underfocus); "
        "window: probe over lambda/angular-pixel, over 100 % wraps in the reconstruction."
    )
    return "\n".join(lines)


__all__ = [
    "COLUMN_APERTURE_RAD",
    "EMPAD",
    "EMPAD_FRAME_FLOOR_S",
    "MAPBI3_FEATURES",
    "MATERIALS",
    "TMD_FEATURES",
    "TYPICAL_DRIFT_M_PER_S",
    "Column",
    "Feature",
    "Geometry",
    "Row",
    "column_aperture_rad",
    "defocus_for_overlap_m",
    "dose_e_per_a2",
    "electrons_per_pattern",
    "geometry",
    "lookup",
    "probe_diameter_a",
    "render_geometry",
    "render_rows",
    "row_for_dose",
    "row_for_step",
    "rows_for",
    "step_for_dose_a",
    "tabulate",
]
