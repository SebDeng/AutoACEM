"""Inject a known aberration, measure it, and print what came back.

The validation sweep of the aberration fit, and the SOURCE of DESIGN
section 3.19's envelope tables. Run from the repo root:

    .venv/bin/python scripts/measure_aberration_envelope.py            # the full sweep
    .venv/bin/python scripts/measure_aberration_envelope.py --quick    # one row per block
    .venv/bin/python scripts/measure_aberration_envelope.py --spread   # the second pass
    .venv/bin/python scripts/measure_aberration_envelope.py --only c1 --only odd

Every table DESIGN section 3.19 carries is printed by one of the blocks below,
so a reader who wants to check a number runs the block that made it rather than
trusting the section. `--only` names blocks; `--list` names them all.

Cost on a laptop: a three-pattern Flucam series is ~0.25 s and needs no
S-matrix, a `stride = 2` seven-parameter fit 11-16 s and a three-parameter one
5-7 s, so the full sweep is about half an hour. `--spread` is minutes PER
SERIES (a 1 A source at points=17 is 289 probe states and a 5 nm defocus spread
another 17, so 4913 multislices per pattern), which is why it runs the ladder's
three rows and not thirty.

This is a script and not a test on purpose: the suite's budget is a minute per
file, the sweep is what produces the numbers a test then asserts one row of,
and a number nobody can reproduce by running one command is not a measurement.
Nothing in `src/` imports it and nothing may.
"""

from __future__ import annotations

import argparse
import cmath
import math
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.aberration import (
    AberrationFit,
    DiscGeometry,
    ZemlinFit,
    fit_aberrations,
    hexagonal_orders,
    scan_azimuth,
    zemlin_b2,
)
from autoacem.analysis.focus import parabola_vertex, ring_power
from autoacem.config import IlluminationSpread, TwinBackendConfig, TwinNoiseConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import DiffractionSettings, ScanSettings
from autoacem.physics.aberrations import (
    CONTROL_NAMES,
    Aberrations,
    rotate_aberrations,
    wavelength_m,
)
from autoacem.plans import (
    Bound,
    PlanDriver,
    tilt_tableau,
)
from autoacem.plans.metrics import normalized_variance
from autoacem.recipes.engine import RecipeContext

ALPHA = 30e-3
HT_V = 80e3
A_MOS2_M = 3.160e-10
#: The Flucam at 1024^2 over +-100 mrad: 0.1953 mrad per pixel.
PIXEL_RAD = 2.0 * 100e-3 / 1024
#: The defocus series the estimator takes, applied through `set_defocus`.
OFFSETS_M = (0.0, 20e-9, 40e-9)
#: The truth every ladder row injects, in the plan's own units: C1 +1.0,
#: A1 (+0.7, -0.7), B2 (+40, +20), A2 (-30, +50) nm.
TRUTH = Aberrations(
    c1_m=1.0e-9,
    a1_m=complex(0.7e-9, -0.7e-9),
    b2_m=complex(40e-9, 20e-9),
    a2_m=complex(-30e-9, 50e-9),
)
#: The first-order half of it, for the blocks that hold B2 and A2 at zero.
TRUTH_C1_A1 = Aberrations(c1_m=1.0e-9, a1_m=complex(0.7e-9, -0.7e-9))
#: The cross-check's truth: B2 alone, on the x axis, at the magnitude table 5b
#: says the CBED fit resolves (40 nm; a 10 nm one comes back its own size
#: wrong). C1 = 0 because a tableau brackets the focus it reads.
TRUTH_ZEMLIN = Aberrations(b2_m=complex(40e-9, 0.0))
EXPOSURES = (1e-3, 1e-2, 1e-1)

#: The autofocus block's own optics: MoS2's {110} at d = a/2, a 4 nm field and
#: 128 px frames -- 31.25 pm per pixel.
G110_INV_M = 1.0 / 1.58e-10
RING_WIDTH_INV_M = 0.10e10
FIELD_M = 4e-9
SIZE_PX = 128


def build_twin(
    illumination: IlluminationSpread | None = None,
    *,
    c3_m: float = 0.0,
    rotation_rad: float | None = 0.0,
    noise: TwinNoiseConfig | None = None,
) -> TwinMicroscope:
    """The sweep's column: `configs/twin-mos2-wave.yaml`'s optics, time_scale 0.

    `rotation_rad=None` is what the shipped config carries and draws 0.8105 rad
    from seed 42 -- the `frame` block's turned grain. `noise=None` keeps the
    shipped noise block (drift 20/-10 pm/s, which over a 10 ms exposure is
    0.2 pm); the autofocus block passes an all-off one so only shot noise
    remains.
    """
    fields: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (8, 5),
        "rotation_rad": rotation_rad,
        "vacancy_fraction": 0.005,
        "ht_v": HT_V,
        "aperture_rad": ALPHA,
        "probe_current_a": 30e-12,
        "camera_length_m": 0.140,
        "c3_m": c3_m,
        "time_scale": 0.0,
    }
    if illumination is not None:
        fields["illumination"] = illumination
    if noise is not None:
        fields["noise"] = noise
    config = TwinBackendConfig(**fields)  # type: ignore[arg-type]
    # `extra="ignore"` drops a misspelled knob SILENTLY, and every number this
    # script prints would then be measured on a column nobody configured.
    for name, value in fields.items():
        assert getattr(config, name) == value, f"{name!r} never reached the config"
    return TwinMicroscope(config)


def geometry(shells: int = 3, margin_px: int = 8) -> DiscGeometry:
    orders, labels = hexagonal_orders(
        A_MOS2_M, azimuth_rad=0.0, ht_v=HT_V, aperture_rad=ALPHA, shells=shells
    )
    return DiscGeometry(
        aperture_rad=ALPHA,
        ht_v=HT_V,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=margin_px * PIXEL_RAD,
    )


def series(twin: TwinMicroscope, truth: Aberrations, exposure_s: float) -> list[np.ndarray]:
    """Put a known truth on the column and take the defocus series at it.

    The only corrector writes in this plan are these: a sweep injecting a truth
    so the estimator can be scored against it. `MeasureAberrations` writes
    nothing.
    """
    controls = truth.to_controls()
    out = []
    for offset in OFFSETS_M:
        twin.set_defocus(truth.c1_m + offset)
        for name in CONTROL_NAMES:
            if name != "C1":  # C1 IS the defocus, and set_defocus above is it
                twin.set_control_value(name, controls[name])
        frame = twin.acquire_diffraction(
            DiffractionSettings(camera="Flucam", exposure_s=exposure_s)
        )
        out.append(frame.data.astype(np.float64))
    return out


def measure(
    twin: TwinMicroscope,
    disc: DiscGeometry,
    truth: Aberrations,
    exposure_s: float,
    *,
    stride: int = 2,
    fit: tuple[str, ...] = ("C1", "A1", "B2", "A2"),
    radial_c3: bool = False,
    c1_search_m: float = 4e-9,
) -> tuple[dict[str, float], AberrationFit, float]:
    """One series, one fit: `(error per control, the fit, wall seconds)`."""
    started = time.perf_counter()
    patterns = series(twin, truth, exposure_s)
    result = fit_aberrations(
        patterns,
        disc,
        defocus_offsets_m=OFFSETS_M,
        fit=fit,
        stride=stride,
        radial_c3=radial_c3,
        c1_search_m=c1_search_m,
    )
    wanted = truth.to_controls()
    got = result.aberrations.to_controls()
    error = {name: got[name] - wanted[name] for name in CONTROL_NAMES}
    return error, result, time.perf_counter() - started


def _nm(value: float) -> str:
    return f"{value * 1e9:+.3f}"


#: Every line this script prints, kept so the run can be written to `outputs/`
#: as well as to a terminal nobody will still have open tomorrow.
_TRANSCRIPT: list[str] = []


def _say(text: str = "") -> None:
    print(text, flush=True)
    _TRANSCRIPT.append(text)


def _command(tail: str) -> None:
    _say(f"`.venv/bin/python scripts/measure_aberration_envelope.py {tail}`")
    _say()


# --------------------------------------------------------------------------
# The autofocus half: DESIGN section 3.19 tables 1 and 2.
# --------------------------------------------------------------------------


def block_focus(quick: bool) -> None:
    """The metric curve, the ring's transfer zero, and the vertex's step."""
    _command("--only focus")
    # `rotation_rad=None` -- the SHIPPED grain, which is what an autofocus runs
    # on. The aberration blocks pin it to 0 so the order set's azimuth is known
    # a priori; here nothing depends on the azimuth and the shipped column is
    # the honest one to measure the metric curve on.
    scope = build_twin(noise=TwinNoiseConfig(), rotation_rad=None)
    scope.set_field_of_view(FIELD_M)
    pixel_m = FIELD_M / SIZE_PX
    settings = ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4)

    def frames(c1_m: float, repeats: int) -> tuple[list[float], list[float]]:
        scope.set_defocus(c1_m)
        nvs, rings = [], []
        for _ in range(repeats):
            data = scope.acquire_stem_frames(settings, ("HAADF",))[0].data.astype(np.float64)
            nvs.append(normalized_variance(data))
            rings.append(ring_power(data, pixel_m, G110_INV_M, RING_WIDTH_INV_M))
        return nvs, rings

    points = (0, 2) if quick else (-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8)
    repeats = 2 if quick else 5
    started = time.perf_counter()
    _say("## Table 1 -- the metric curve, 100 us dwell, every noise source off")
    _say()
    _say("| C1 nm | normalized variance | its sd | {110} ring power | its sd |")
    _say("|---|---|---|---|---|")
    curve: dict[int, tuple[float, float]] = {}
    for nm in points:
        nvs, rings = frames(nm * 1e-9, repeats)
        curve[nm] = (statistics.fmean(nvs), statistics.fmean(rings))
        _say(
            f"| {nm:+d} | {statistics.fmean(nvs):.4f} | {statistics.stdev(nvs):.4f} "
            f"| {statistics.fmean(rings):.4f} | {statistics.stdev(rings):.4f} |"
        )
    _say()
    zero_m = 1.0 / (wavelength_m(HT_V) * G110_INV_M**2)
    _say(f"The {{110}} transfer zero 1/(lambda g^2) = {zero_m * 1e9:.3f} nm.")
    _say()

    _say("## Table 2 -- the three-point vertex, and the step it moves with")
    _say()
    _say("| dwell | step | vertex nm | its sd nm | curvature /m^2 |")
    _say("|---|---|---|---|---|")
    vertex_repeats = 3 if quick else 20
    for dwell_s in (1e-4,) if quick else (1e-5, 1e-4):
        probe_settings = ScanSettings(size_px=SIZE_PX, dwell_time_s=dwell_s)
        for step_m in (2e-9, 4e-9):
            vertices, curvatures = [], []
            for _ in range(vertex_repeats):
                probes = []
                for x in (-step_m, 0.0, step_m):
                    scope.set_defocus(x)
                    data = scope.acquire_stem_frames(probe_settings, ("HAADF",))[0].data
                    probes.append((x, normalized_variance(data.astype(np.float64))))
                vertex, curvature = parabola_vertex(probes)
                vertices.append(vertex)
                curvatures.append(curvature)
            _say(
                f"| {dwell_s * 1e6:.0f} us | +-{step_m * 1e9:.0f} nm "
                f"| {statistics.fmean(vertices) * 1e9:+.4f} "
                f"| {statistics.stdev(vertices) * 1e9:.4f} "
                f"| {statistics.fmean(curvatures):.4g} |"
            )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()
    scope.close()


# --------------------------------------------------------------------------
# The pattern itself: DESIGN section 3.19 table 3.
# --------------------------------------------------------------------------


def block_pattern(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """What the fit is reading, before any fitting happens."""
    _command("--only pattern")
    started = time.perf_counter()
    wx, wy = disc.angles()
    radius = np.hypot(wx, wy)
    inside = radius <= ALPHA
    twin.set_defocus(0.0)
    for name in CONTROL_NAMES:
        if name != "C1":
            twin.set_control_value(name, 0.0)
    began = time.perf_counter()
    frame = twin.acquire_diffraction(DiffractionSettings(camera="Flucam", exposure_s=1e-2))
    one_exposure_s = time.perf_counter() - began
    data = frame.data.astype(np.float64)
    _say("## Table 3 -- the pattern the fit works on, 10 ms")
    _say()
    _say(f"* direct disc mean **{data[inside].mean():.2f}** counts")
    _say(f"* outside the disc **{data[~inside].mean():.4f}** counts")
    _say(f"* ratio **{100.0 * data[~inside].mean() / data[inside].mean():.2f} %**")
    _say(
        f"* shot noise per pixel inside the disc **{100.0 / math.sqrt(data[inside].mean()):.0f} %**"
    )
    core = radius <= 0.85 * ALPHA
    contrasts = []
    for c1_nm in (0.0, 20.0) if quick else (0.0, 2.0, 5.0, 20.0, 40.0):
        # Noise-free, straight from the renderer: no camera, no Poisson draw.
        (block,) = twin._wave.diffraction(
            np.array([[0.0, 0.0]]),
            aberrations=Aberrations(c1_m=c1_nm * 1e-9),
            tilt_rad=(0.0, 0.0),
            camera_length_m=0.140,
            max_angle_rad=100e-3,
            shape=(1024, 1024),
        )
        pattern = np.asarray(block[0], dtype=np.float64)
        contrasts.append((c1_nm, float(pattern[core].std() / pattern[core].mean())))
    _say(
        "* noise-free in-disc contrast (std/mean inside 0.85 alpha): "
        + ", ".join(f"**{value:.4f}** at C1 = {c1:+.0f} nm" for c1, value in contrasts)
    )
    design = geometry()
    _say(
        f"* mean lune coverage of the direct disc, three shells: **{design.overlap_fraction():.4f}**"
    )
    _say(
        f"* one Flucam exposure **{one_exposure_s:.3f} s**; a three-pattern series is three of them"
    )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# The exposure ladder: DESIGN section 3.19 table 4.
# --------------------------------------------------------------------------


def _ladder(
    twin: TwinMicroscope,
    disc: DiscGeometry,
    exposures: Sequence[float],
    repeats: int,
    *,
    stride: int,
    fit: tuple[str, ...],
    truth: Aberrations,
    label: str,
) -> None:
    _say(f"| {label} | " + " | ".join(CONTROL_NAMES) + " |")
    _say("|---|" + "---|" * len(CONTROL_NAMES))
    footnotes: list[str] = []
    for exposure_s in exposures:
        errors: list[dict[str, float]] = []
        sigmas: list[dict[str, float]] = []
        walls: list[float] = []
        residuals: list[float] = []
        refused = 0
        for _ in range(repeats):
            try:
                error, result, wall = measure(
                    twin, disc, truth, exposure_s, stride=stride, fit=fit
                )
            except ValueError as exc:
                # The C1 capture refusal is an ANSWER about this row, not a
                # crash: a draw whose fitted C1 lands outside the coarse grid
                # is refused inside the fit, and a sweep that fell over there
                # would report nothing about the rows after it.
                if "capture range" not in str(exc):
                    raise
                refused += 1
                continue
            errors.append(error)
            sigmas.append(dict(result.sigma))
            walls.append(wall)
            residuals.append(result.residual)
        tag = f"**{exposure_s * 1e3:.0f} ms**"
        if refused:
            cells = [f"{refused} of {repeats} outside the C1 capture range"]
            cells += [""] * (len(CONTROL_NAMES) - 1)
            _say(f"| {tag} refused | " + " | ".join(cells) + " |")
        if not errors:
            continue

        def cell(values: list[float]) -> str:
            return f"{statistics.fmean(values) * 1e9:+.3f}"

        # One draw is an ERROR, not a bias: a bias is a mean over draws, and
        # labelling a single draw as one would be the whole point of the
        # ladder quietly lost.
        _say(
            f"| {tag} {'bias' if repeats > 1 else 'error'} | "
            + " | ".join(cell([e[name] for e in errors]) for name in CONTROL_NAMES)
            + " |"
        )
        if repeats > 1:
            _say(
                f"| {tag} scatter | "
                + " | ".join(
                    f"{statistics.stdev([e[name] for e in errors]) * 1e9:.3f}"
                    for name in CONTROL_NAMES
                )
                + " |"
            )
        _say(
            f"| {tag} reported sigma | "
            + " | ".join(
                (
                    f"{statistics.fmean([s[name] for s in sigmas]) * 1e9:.3f}"
                    if name in sigmas[0]
                    else "held"
                )
                for name in CONTROL_NAMES
            )
            + " |"
        )
        footnotes.append(
            f"* {exposure_s * 1e3:.0f} ms: `1 - R^2` {statistics.fmean(residuals):.4f}, "
            f"{statistics.fmean(walls):.1f} s per series-and-fit"
        )
    _say()
    for line in footnotes:
        _say(line)


def block_ladder(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """Inject and recover over 1 / 10 / 100 ms at the shipped stride 2."""
    _command("--only ladder")
    started = time.perf_counter()
    _say("## Table 4 -- inject and recover, the exposure ladder")
    _say()
    _say(
        "Truth C1 +1.0, A1 (+0.7, -0.7), B2 (+40, +20), A2 (-30, +50) nm; "
        f"stride 2, seven free parameters, {1 if quick else 3} repeat(s) per row. "
        "All values nm."
    )
    _say()
    _ladder(
        twin,
        disc,
        (1e-2,) if quick else EXPOSURES,
        1 if quick else 3,
        stride=2,
        fit=("C1", "A1", "B2", "A2"),
        truth=TRUTH,
        label="exposure",
    )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# C1 over +-2 nm: DESIGN section 3.19 table 4b.
# --------------------------------------------------------------------------


def block_c1(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """`C1` over +-2 nm, at every exposure."""
    _command("--only c1")
    started = time.perf_counter()
    _say("## Table 4b -- C1 over +-2 nm, stride 2, C1 and A1 free")
    _say()
    _say(
        r"| exposure | truth C1 nm | fitted C1 nm | error nm | sigma nm | \|A1 err\| nm "
        "| 1-R^2 | wall |"
    )
    _say("|---|---|---|---|---|---|---|---|")
    values = (1.0,) if quick else (-2.0, -1.0, 0.0, 1.0, 2.0)
    for exposure_s in (1e-2,) if quick else EXPOSURES:
        for c1_nm in values:
            truth = Aberrations(c1_m=c1_nm * 1e-9, a1_m=complex(0.7e-9, -0.7e-9))
            error, result, wall = measure(twin, disc, truth, exposure_s, stride=2, fit=("C1", "A1"))
            a1_error = abs(result.aberrations.a1_m - truth.a1_m)
            _say(
                f"| {exposure_s * 1e3:.0f} ms | {c1_nm:+.1f} "
                f"| {result.aberrations.c1_m * 1e9:+.3f} | {_nm(error['C1'])} "
                f"| {result.sigma['C1'] * 1e9:.3f} | {a1_error * 1e9:.3f} "
                f"| {result.residual:.4f} | {wall:.1f} s |"
            )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# |A1| at eight azimuths: DESIGN section 3.19 table 5.
# --------------------------------------------------------------------------


def block_a1(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """|A1| over 0-2 nm at eight azimuths, at every exposure."""
    _command("--only a1")
    started = time.perf_counter()
    _say("## Table 5 -- |A1| over 0-2 nm at eight azimuths, stride 2, C1 +1 nm")
    _say()
    _say(
        r"| exposure | truth \|A1\| nm | truth az | fitted \|A1\| nm | fitted az "
        "| az error | C1 err nm |"
    )
    _say("|---|---|---|---|---|---|---|---|")
    magnitudes = (1.0,) if quick else (0.0, 0.5, 1.0, 2.0)
    azimuths = (0.0,) if quick else tuple(np.arange(0.0, 180.0, 22.5))
    for exposure_s in (1e-2,) if quick else EXPOSURES:
        for magnitude_nm in magnitudes:
            # At |A1| = 0 every azimuth is the same truth, so one row says what
            # eight would: the rectification floor a magnitude estimator has.
            for azimuth_deg in azimuths if magnitude_nm else (0.0,):
                a1 = (
                    magnitude_nm
                    * 1e-9
                    * complex(
                        math.cos(2 * math.radians(azimuth_deg)),
                        math.sin(2 * math.radians(azimuth_deg)),
                    )
                )
                truth = Aberrations(c1_m=1e-9, a1_m=a1)
                error, result, _wall = measure(
                    twin, disc, truth, exposure_s, stride=2, fit=("C1", "A1")
                )
                got = result.aberrations.a1_m
                if magnitude_nm:
                    got_deg = (math.degrees(float(np.angle(got))) / 2.0) % 180.0
                    delta = abs(got_deg - azimuth_deg % 180.0)
                    az_error = f"{min(delta, 180.0 - delta):.2f} deg"
                    truth_az = f"{azimuth_deg:.1f} deg"
                    got_az = f"{got_deg:.2f} deg"
                else:
                    az_error = truth_az = got_az = "n/a"
                _say(
                    f"| {exposure_s * 1e3:.0f} ms | {magnitude_nm:.1f} | {truth_az} "
                    f"| {abs(got) * 1e9:.3f} | {got_az} | {az_error} | {_nm(error['C1'])} |"
                )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# B2 and A2 at three magnitudes: DESIGN section 3.19 table 5b.
# --------------------------------------------------------------------------


def block_odd(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """B2 and A2 at 10 / 40 / 100 nm, at every exposure, stride 2."""
    _command("--only odd")
    started = time.perf_counter()
    _say("## Table 5b -- B2 and A2 at three magnitudes, stride 2, seven free parameters")
    _say()
    _say(
        r"| exposure | term | \|truth\| nm | \|error\| nm | sigma x/y nm | C1 err nm "
        "| 1-R^2 | wall |"
    )
    _say("|---|---|---|---|---|---|---|---|")
    magnitudes = (40.0,) if quick else (10.0, 40.0, 100.0)
    for exposure_s in (1e-2,) if quick else EXPOSURES:
        for magnitude_nm in magnitudes:
            for label, kwargs in (
                ("B2", {"b2_m": magnitude_nm * 1e-9 * complex(0.6, 0.8)}),
                ("A2", {"a2_m": magnitude_nm * 1e-9 * complex(-0.6, 0.8)}),
            ):
                truth = Aberrations(
                    c1_m=1e-9,
                    a1_m=complex(0.7e-9, -0.7e-9),
                    **kwargs,  # type: ignore[arg-type]
                )
                error, result, wall = measure(twin, disc, truth, exposure_s, stride=2)
                got = result.aberrations.to_controls()
                wanted = truth.to_controls()
                delta = complex(
                    got[f"{label}.x"] - wanted[f"{label}.x"],
                    got[f"{label}.y"] - wanted[f"{label}.y"],
                )
                _say(
                    f"| {exposure_s * 1e3:.0f} ms | {label} | {magnitude_nm:.0f} "
                    f"| {abs(delta) * 1e9:.2f} "
                    f"| {result.sigma[f'{label}.x'] * 1e9:.2f} / "
                    f"{result.sigma[f'{label}.y'] * 1e9:.2f} "
                    f"| {_nm(error['C1'])} | {result.residual:.4f} | {wall:.1f} s |"
                )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# The frame the answer is in: DESIGN section 3.19 table 6.
# --------------------------------------------------------------------------


def block_frame(disc: DiscGeometry, quick: bool) -> None:
    """The same truth on a turned grain, scored against both candidate truths."""
    _command("--only frame")
    started = time.perf_counter()
    turned = build_twin(rotation_rad=None)
    rotation = float(turned._wave._sample.rotation_rad)  # seed 42's own draw
    _say("## Table 6 -- the frame the answer is in")
    _say()
    _say(f"Seed 42 draws `rotation_rad` = **{rotation:.7f} rad**. 100 ms, stride 2.")
    _say()
    _say("| compared against | " + " | ".join(CONTROL_NAMES) + " |")
    _say("|---|" + "---|" * len(CONTROL_NAMES))
    _, result, wall = measure(turned, disc, TRUTH, 1e-1 if not quick else 1e-2, stride=2)
    got = result.aberrations.to_controls()
    for name, reference in (
        (f"rotate_aberrations(truth, +{rotation:.4f})", rotate_aberrations(TRUTH, rotation)),
        ("the column-frame truth itself", TRUTH),
    ):
        wanted = reference.to_controls()
        _say(
            f"| {name} | " + " | ".join(_nm(got[key] - wanted[key]) for key in CONTROL_NAMES) + " |"
        )
    _say()
    _say(
        "The azimuth of the ORDER SET is a separate measurement and does not "
        "track the grain: the twin renders the diffraction plane in the "
        "crystal's frame, so the lattice sits at its own azimuth 0 on both "
        "grains and what the rotation moves is the aberrations."
    )
    azimuth_rad, contrast = scan_azimuth(
        series(turned, TRUTH_C1_A1, 1e-2),
        aperture_rad=ALPHA,
        ht_v=HT_V,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        lattice_a_m=A_MOS2_M,
        defocus_offsets_m=OFFSETS_M,
        edge_margin_rad=8 * PIXEL_RAD,
    )
    _say()
    _say(
        f"Azimuth scan on the turned grain: **{math.degrees(azimuth_rad):.1f} deg**, "
        f"contrast **{contrast:.4f}**."
    )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s (fit {wall:.1f} s)")
    _say()
    turned.close()


# --------------------------------------------------------------------------
# C3: DESIGN section 3.19 table 7.
# --------------------------------------------------------------------------


def block_c3(disc: DiscGeometry, quick: bool) -> None:
    """C3 as an eighth free parameter, against a column that carries one."""
    _command("--only c3")
    started = time.perf_counter()
    _say("## Table 7 -- C3 as an eighth free parameter, 100 ms, stride 2")
    _say()
    _say("| injected C3 um | fitted C3 um | its sigma um | n sigma from truth | C1 err nm | wall |")
    _say("|---|---|---|---|---|---|")
    for c3_um in (0.0,) if quick else (0.0, 1.0, 5.0):
        scope = build_twin(c3_m=c3_um * 1e-6)
        error, result, wall = measure(scope, disc, TRUTH_C1_A1, 1e-1, stride=2, radial_c3=True)
        assert result.c3_m is not None and result.c3_sigma_m is not None
        away = abs(result.c3_m - c3_um * 1e-6) / result.c3_sigma_m
        _say(
            f"| {c3_um:.2f} | {result.c3_m * 1e6:+.3f} | {result.c3_sigma_m * 1e6:.3f} "
            f"| {away:.1f} | {_nm(error['C1'])} | {wall:.1f} s |"
        )
        scope.close()
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# How many orders, and how many pixels: tables 8 and 9.
# --------------------------------------------------------------------------


def block_shells(twin: TwinMicroscope, quick: bool) -> None:
    """Why three shells and not seven."""
    _command("--only shells")
    started = time.perf_counter()
    _say("## Table 8 -- why 18 orders and not 54, 100 ms, stride 2")
    _say()
    _say(
        "| shells | orders | max lambda g mrad | 1-R^2 | C1 nm | A1.x nm | B2.x nm | A2.y nm | wall |"
    )
    _say("|---|---|---|---|---|---|---|---|---|")
    patterns = series(twin, TRUTH, 1e-1)
    for shells in (3,) if quick else (3, 4, 7):
        disc = geometry(shells=shells)
        began = time.perf_counter()
        result = fit_aberrations(patterns, disc, defocus_offsets_m=OFFSETS_M, stride=2)
        wall = time.perf_counter() - began
        got = result.aberrations.to_controls()
        wanted = TRUTH.to_controls()
        reach = max(wavelength_m(HT_V) * math.hypot(*g) for g in disc.orders_inv_m)
        _say(
            f"| {shells} | {len(disc.orders_inv_m)} | {reach * 1e3:.2f} | {result.residual:.4f} "
            f"| {_nm(got['C1'] - wanted['C1'])} | {_nm(got['A1.x'] - wanted['A1.x'])} "
            f"| {_nm(got['B2.x'] - wanted['B2.x'])} | {_nm(got['A2.y'] - wanted['A2.y'])} "
            f"| {wall:.1f} s |"
        )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


def block_stride(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """What decimation costs, and which components pay it."""
    _command("--only stride")
    started = time.perf_counter()
    _say("## Table 9 -- the stride ladder, 10 ms, seven free parameters")
    _say()
    _say("| stride | pixels | fit wall | C1 nm | A1.x nm | A1.y nm | B2.x nm | A2.y nm |")
    _say("|---|---|---|---|---|---|---|---|")
    patterns = series(twin, TRUTH, 1e-2)
    wanted = TRUTH.to_controls()
    for stride in (4,) if quick else (1, 2, 3, 4):
        began = time.perf_counter()
        result = fit_aberrations(patterns, disc, defocus_offsets_m=OFFSETS_M, stride=stride)
        wall = time.perf_counter() - began
        pixels = int(disc.direct_mask()[::stride, ::stride].sum())
        got = result.aberrations.to_controls()
        _say(
            f"| {stride} | {pixels} | {wall:.1f} s | "
            + " | ".join(
                _nm(got[name] - wanted[name]) for name in ("C1", "A1.x", "A1.y", "B2.x", "A2.y")
            )
            + " |"
        )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


def block_margin(twin: TwinMicroscope, quick: bool) -> None:
    """What the edge margin buys, and why it is not cosmetic.

    The camera resamples the pattern onto its own grid, so the aperture edge is
    a ramp a pixel or two wide rather than a step, and a fit that keeps it fits
    the ramp.
    """
    _command("--only margin")
    started = time.perf_counter()
    _say("## Table 8b -- the edge margin, 100 ms, stride 2, three shells")
    _say()
    _say("| margin px | inner radius mrad | 1-R^2 | C1 nm | A1.x nm | B2.x nm | A2.y nm | wall |")
    _say("|---|---|---|---|---|---|---|---|")
    patterns = series(twin, TRUTH, 1e-1)
    wanted = TRUTH.to_controls()
    for margin_px in (8,) if quick else (0, 3, 8, 16):
        disc = geometry(margin_px=margin_px)
        began = time.perf_counter()
        result = fit_aberrations(patterns, disc, defocus_offsets_m=OFFSETS_M, stride=2)
        wall = time.perf_counter() - began
        got = result.aberrations.to_controls()
        _say(
            f"| {margin_px} | {disc.inner_radius_rad * 1e3:.2f} | {result.residual:.4f} | "
            + " | ".join(_nm(got[name] - wanted[name]) for name in ("C1", "A1.x", "B2.x", "A2.y"))
            + f" | {wall:.1f} s |"
        )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


def block_azimuth(twin: TwinMicroscope, quick: bool) -> None:
    """The order set's azimuth, scanned rather than assumed."""
    _command("--only azimuth")
    started = time.perf_counter()
    _say("## Table 10 -- the azimuth of the reflection set, scanned")
    _say()
    patterns = series(twin, TRUTH_C1_A1, 1e-2)
    step_deg = 5.0 if quick else 2.5
    azimuth_rad, contrast = scan_azimuth(
        patterns,
        aperture_rad=ALPHA,
        ht_v=HT_V,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        lattice_a_m=A_MOS2_M,
        defocus_offsets_m=OFFSETS_M,
        edge_margin_rad=8 * PIXEL_RAD,
        step_rad=math.radians(step_deg),
    )
    _say(
        f"Grid over [0, 60) degrees at {step_deg} deg, stride 4: best "
        f"**{math.degrees(azimuth_rad):.1f} deg** against a truth of 0.0, "
        f"contrast **{contrast:.4f}**."
    )
    _say()
    _say("| declared lattice a pm | best azimuth | contrast |")
    _say("|---|---|---|")
    for a_pm in (316.0,) if quick else (316.0, 350.0, 500.0, 730.0, 1000.0, 1500.0):
        found, found_contrast = scan_azimuth(
            patterns,
            aperture_rad=ALPHA,
            ht_v=HT_V,
            angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
            shape=(1024, 1024),
            lattice_a_m=a_pm * 1e-12,
            defocus_offsets_m=OFFSETS_M,
            edge_margin_rad=8 * PIXEL_RAD,
            step_rad=math.radians(step_deg),
        )
        _say(f"| {a_pm:.0f} | {math.degrees(found):.1f} deg | {found_contrast:.4f} |")
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# The two declarations the answer rests on: DESIGN section 3.19 table 10b.
# --------------------------------------------------------------------------


def block_declared(twin: TwinMicroscope, quick: bool) -> None:
    """What a wrong lattice constant and a wrong HT do to a confident C1.

    Both enter the fit ONLY through the geometry, so this measures them where
    they act: the same three patterns, refitted against a geometry built from
    a declaration that is wrong. `MeasureAberrations` checks the lattice from
    the image plane before it ever gets here, and checks the HT nowhere.
    """
    _command("--only declared")
    started = time.perf_counter()
    _say("## Table 10b -- a wrong declaration, and the C1 it is answered with")
    _say()
    _say(
        "One 10 ms series at the truth C1 +1.0, A1 (+0.7, -0.7) nm, refitted "
        "against geometries built from a declaration that is wrong. Stride 2, "
        "C1 and A1 free."
    )
    _say()
    patterns = series(twin, TRUTH_C1_A1, 1e-2)

    def refit(disc: DiscGeometry, c1_search_m: float = 4e-9) -> tuple[float, float]:
        result = fit_aberrations(
            patterns,
            disc,
            defocus_offsets_m=OFFSETS_M,
            fit=("C1", "A1"),
            stride=2,
            c1_search_m=c1_search_m,
        )
        return result.aberrations.c1_m, result.sigma["C1"]

    _say(
        "`at +-4 nm` is the shipped C1 search, where a declaration wrong "
        "enough to push the fitted C1 out of the window is refused for being "
        "outside the capture range -- by a message that names DEFOCUS. The "
        "answer columns come from a 16 nm search, which is what the wrong "
        "declaration is worth when the grid can hold it."
    )
    _say()
    _say(
        "| declared lattice a pm | error % | at +-4 nm | fitted C1 nm | sigma nm "
        "| n sigma from truth |"
    )
    _say("|---|---|---|---|---|---|")
    for a_pm in (316.0,) if quick else (316.0, 330.0, 332.0, 350.0, 400.0, 500.0, 730.0):
        disc = geometry_at(a_m=a_pm * 1e-12)
        try:
            shipped, _sigma = refit(disc)
            verdict = f"{shipped * 1e9:+.3f} nm"
        except ValueError as exc:
            verdict = "**refused**" if "capture range" in str(exc) else f"refused: {exc}"
        c1_m, sigma = refit(disc, c1_search_m=16e-9)
        _say(
            f"| {a_pm:.0f} | {100.0 * (a_pm * 1e-12 - A_MOS2_M) / A_MOS2_M:+.1f} "
            f"| {verdict} | {c1_m * 1e9:+.3f} | {sigma * 1e9:.3f} "
            f"| {abs(c1_m - TRUTH_C1_A1.c1_m) / sigma:.1f} |"
        )
    _say()
    _say("| declared HT kV | fitted C1 nm | sigma nm | n sigma from truth |")
    _say("|---|---|---|---|")
    for ht_kv in (80.0,) if quick else (40.0, 80.0, 160.0):
        c1_m, sigma = refit(geometry_at(ht_v=ht_kv * 1e3))
        _say(
            f"| {ht_kv:.0f} | {c1_m * 1e9:+.3f} | {sigma * 1e9:.3f} "
            f"| {abs(c1_m - TRUTH_C1_A1.c1_m) / sigma:.1f} |"
        )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


def geometry_at(*, a_m: float = A_MOS2_M, ht_v: float = HT_V) -> DiscGeometry:
    """A geometry built from a possibly-wrong declaration, everything else fixed."""
    orders, labels = hexagonal_orders(a_m, azimuth_rad=0.0, ht_v=ht_v, aperture_rad=ALPHA, shells=3)
    return DiscGeometry(
        aperture_rad=ALPHA,
        ht_v=ht_v,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=8 * PIXEL_RAD,
    )


# --------------------------------------------------------------------------
# The capture range: DESIGN section 3.19's hole.
# --------------------------------------------------------------------------


def block_capture(twin: TwinMicroscope, disc: DiscGeometry, quick: bool) -> None:
    """How far from focus the fit still answers, and what it answers past that."""
    _command("--only capture")
    started = time.perf_counter()
    _say("## Table 4c -- the capture range, 10 ms, stride 2, C1 and A1 free")
    _say()
    _say(
        "The C1 coarse grid runs over +-`c1_search_m` = +-4 nm at 0.5 nm "
        "(`fit_aberrations`' shipped defaults). A truth outside it has no grid "
        "point to start from."
    )
    _say()
    _say(
        "Each row twice: once at that shipped window, where the guard either "
        "refuses or answers, and once at a `c1_search_m` of 16 nm, which is "
        "what the same patterns are worth when the grid can hold their C1."
    )
    _say()
    _say(
        "| truth C1 nm | at +-4 nm | at +-16 nm: fitted C1 nm | error nm "
        "| sigma nm | n sigma | 1-R^2 |"
    )
    _say("|---|---|---|---|---|---|---|")
    for c1_nm in (12.0,) if quick else (0.0, 4.0, 6.0, 8.0, 10.0, 12.0, -12.0):
        truth = Aberrations(c1_m=c1_nm * 1e-9, a1_m=complex(0.7e-9, -0.7e-9))
        try:
            _error, shipped, _wall = measure(twin, disc, truth, 1e-2, stride=2, fit=("C1", "A1"))
            verdict = f"{shipped.aberrations.c1_m * 1e9:+.3f} nm"
        except ValueError as exc:
            verdict = "**refused**" if "capture range" in str(exc) else f"refused: {exc}"
        error, result, _wall = measure(
            twin, disc, truth, 1e-2, stride=2, fit=("C1", "A1"), c1_search_m=16e-9
        )
        sigma = result.sigma["C1"]
        _say(
            f"| {c1_nm:+.1f} | {verdict} | {result.aberrations.c1_m * 1e9:+.3f} "
            f"| {_nm(error['C1'])} | {sigma * 1e9:.3f} | {abs(error['C1']) / sigma:.0f} "
            f"| {result.residual:.4f} |"
        )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()


# --------------------------------------------------------------------------
# The second pass: DESIGN section 3.19 table 11.
# --------------------------------------------------------------------------


def block_spread(disc: DiscGeometry, quick: bool) -> None:
    """The ladder's rows again, under partial coherence."""
    _command("--spread")
    started = time.perf_counter()
    # DESIGN section 3.18: neither number is a measurement. They are
    # illustrative, and the point of the pass is the SIZE of the shift.
    spread = IlluminationSpread(
        source_fwhm_m=1e-10, defocus_spread_m=5e-9, points=17, provisional=True
    )
    twin = build_twin(spread)
    _say("## Table 11 -- the second pass: a 1 A source and a 5 nm defocus spread")
    _say()
    _say(
        f"`IlluminationSpread(source_fwhm_m=1e-10, defocus_spread_m=5e-9, points=17)` "
        f"= **{spread.sample_count()} probe states per pattern**. Same truth as "
        f"table 4, stride 2, seven free parameters, one draw per row."
    )
    _say()
    _ladder(
        twin,
        disc,
        (1e-1,) if quick else EXPOSURES,
        1,
        stride=2,
        fit=("C1", "A1", "B2", "A2"),
        truth=TRUTH,
        label="exposure, spread on",
    )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()
    twin.close()


# --------------------------------------------------------------------------
# The Zemlin cross-check: DESIGN section 3.19 tables 12 to 15.
# --------------------------------------------------------------------------

#: The beam-tilt headroom for the tableau: 15 mrad is 191 beams and 0.328 GiB
#: of S-matrix (DESIGN section 3.18), enough for two quanta on either axis.
HEADROOM_RAD = 15e-3
#: The tableau's own cross, in units of the SCANNED plane's quantum
#: (lambda*f/L at f = 4 on the 8 x 5 cell): 6.607 mrad in x, 6.103 in y.
QX_RAD, QY_RAD = 6.607e-3, 6.103e-3
CROSS_RAD = ((0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0), (0.0, QY_RAD), (0.0, -QY_RAD))
#: The same cross asked for OFF the beam lattice: every arm still lands on the
#: cross above's aperture, so the two runs share a `beam_tilt_aperture_rad`
#: record and differ only in what stayed in chi.
OFF_LATTICE_RAD = ((0.0, 0.0), (4e-3, 0.0), (-4e-3, 0.0), (0.0, 3.8e-3), (0.0, -3.8e-3))


def _tilted_twin(rotation_rad: float | None, supercell: tuple[int, int] = (8, 5)) -> TwinMicroscope:
    """`build_twin`'s column with the headroom that lets a tilt move the disc."""
    config = TwinBackendConfig(
        physics="wave",
        sample="mos2",
        seed=42,
        supercell=supercell,
        rotation_rad=rotation_rad,
        vacancy_fraction=0.005,
        ht_v=HT_V,
        aperture_rad=ALPHA,
        probe_current_a=30e-12,
        camera_length_m=0.140,
        smatrix_interpolation=4,
        beam_tilt_headroom_rad=HEADROOM_RAD,
        noise=TwinNoiseConfig(),
        time_scale=0.0,
    )
    # `extra="ignore"` drops a misspelled knob silently, and a dropped headroom
    # is a phase-only tilt that moves no disc and reads B2 = 0 all day.
    assert config.beam_tilt_headroom_rad == HEADROOM_RAD
    assert config.smatrix_interpolation == 4
    assert config.supercell == supercell
    twin = TwinMicroscope(config)
    twin.set_field_of_view(FIELD_M)
    return twin


def _quantum_rad(twin: TwinMicroscope) -> tuple[float, float]:
    """The SCANNED plane's tilt quantum, read off a frame rather than assumed."""
    frame = twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ("HAADF",))[0]
    quantum = frame.metadata.extra["beam_tilt_quantum_rad"]
    return (float(quantum[0]), float(quantum[1]))


def _tableau(
    twin: TwinMicroscope,
    tilts_rad: Sequence[tuple[float, float]] = CROSS_RAD,
    step_m: float = 2e-9,
) -> tuple[ZemlinFit, float]:
    """One tableau THROUGH THE DRIVER, and its wall clock.

    Through the driver and not by hand: the bounds before every write, the
    per-step provenance and the scope that puts all three axes back are the
    driver's, and a sweep that reproduced them by hand would be measuring
    different code from the one that ships.
    """
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        driver = PlanDriver(
            RecipeContext(
                microscope=twin,
                datastore=DataStore(Path(tmp)),
                events=EventBus(),
                data_keys=[],
                recipe_name="zemlin-sweep",
            )
        )

        def plan() -> Any:
            return (
                yield from tilt_tableau(
                    tilts_rad=tilts_rad,
                    settings=ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4),
                    detector="HAADF",
                    step_m=step_m,
                    repeats=2,
                    prefix="zemlin",
                    bound=Bound(lo=-10e-9, hi=10e-9, reason="the sweep's own window"),
                )
            )

        fit = driver.drive(plan())
    return fit, time.perf_counter() - started


def _inject_b2(twin: TwinMicroscope, b2_m: complex) -> None:
    """The only corrector writes in this plan: a sweep injecting a known truth."""
    twin.set_defocus(0.0)
    for name in CONTROL_NAMES:
        if name != "C1":
            twin.set_control_value(name, 0.0)
    twin.set_control_value("B2.x", b2_m.real)
    twin.set_control_value("B2.y", b2_m.imag)


def _fit_row(label: str, fit: ZemlinFit, truth: complex, wall: float) -> str:
    error = "" if truth == 0 else f" {(abs(fit.b2_m) / abs(truth) - 1.0) * 100:+.1f} %"
    return (
        f"| {label} | {_nm(fit.b2_m.real)} +- {fit.b2_sigma_m[0] * 1e9:.3f} "
        f"| {_nm(fit.b2_m.imag)} +- {fit.b2_sigma_m[1] * 1e9:.3f} "
        f"| {abs(fit.b2_m) * 1e9:.3f}{error} "
        f"| {_nm(fit.round_term_m)} +- {fit.round_sigma_m * 1e9:.0f} "
        f"| {fit.residual_m * 1e12:.1f} pm | {wall:.1f} s |"
    )


_FIT_HEADER = "| run | `B2.x` nm | `B2.y` nm | magnitude nm | round nm/rad^2 | residual | wall |"
_FIT_RULE = "|---|---|---|---|---|---|---|"


def block_zemlin(quick: bool) -> None:
    """The tilt tableau, its divisor, its floor, and the CBED fit beside it."""
    _command("--only zemlin")
    started = time.perf_counter()
    truth_b2 = complex(40e-9, 0.0)
    disc = geometry()

    _say("## Table 12 -- the tableau's own vertices, and the B2 they make")
    _say()
    _say(
        f"Unturned grain, `beam_tilt_headroom_rad = {HEADROOM_RAD * 1e3:.0f}e-3`, "
        f"128 px over a {FIELD_M * 1e9:.0f} nm field at 100 us, a +-2 nm parabola "
        f"with two frames per point, five tilts through `plans.steps.tilt_tableau` "
        f"and the driver. The quantum is {QX_RAD * 1e3:.3f} / {QY_RAD * 1e3:.3f} "
        f"mrad per axis (DESIGN section 3.18), so this cross is ON the beam "
        f"lattice and its residual is ~0.1 urad."
    )
    _say()
    twin = _tilted_twin(0.0)

    # What a tilted render costs, measured rather than asserted: the moved
    # aperture invalidates the renderer's signal-stack cache.
    settings = ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4)
    _inject_b2(twin, truth_b2)
    twin.acquire_stem_frames(settings, ("HAADF",))  # the S-matrix build
    twin.set_control_value("beam_tilt.x", QX_RAD)
    began = time.perf_counter()
    tilted_frame = twin.acquire_stem_frames(settings, ("HAADF",))[0]
    tilted_s = time.perf_counter() - began
    began = time.perf_counter()
    twin.acquire_stem_frames(settings, ("HAADF",))
    repeat_s = time.perf_counter() - began
    record = tilted_frame.metadata.extra
    twin.set_control_value("beam_tilt.x", 0.0)

    rows: list[tuple[str, ZemlinFit, complex, float]] = []
    for label, injected in (("`B2 = 0`", 0j), ("`B2.x = +40 nm`", truth_b2)):
        _inject_b2(twin, injected)
        fit, wall = _tableau(twin)
        rows.append((label, fit, injected, wall))
        if quick:
            break

    _say(
        "| injected | " + " | ".join(f"vertex {n}" for n in ("(0)", "+x", "-x", "+y", "-y")) + " |"
    )
    _say("|---|---|---|---|---|---|")
    for label, fit, _injected, _wall in rows:
        _say(f"| {label} | " + " | ".join(f"{v * 1e9:+.4f}" for _x, _y, v in fit.probes) + " |")
    _say()
    _say("(nm.) And the split the column reported for the `+x` arm, in mrad:")
    _say()
    _say(
        f"request ({record['beam_tilt_rad'][0] * 1e3:+.4f}, "
        f"{record['beam_tilt_rad'][1] * 1e3:+.4f}); "
        f"aperture ({record['beam_tilt_aperture_rad'][0] * 1e3:+.4f}, "
        f"{record['beam_tilt_aperture_rad'][1] * 1e3:+.4f}); "
        f"residual ({record['beam_tilt_residual_rad'][0] * 1e3:+.4f}, "
        f"{record['beam_tilt_residual_rad'][1] * 1e3:+.4f}). The fit divides by "
        f"aperture + residual."
    )
    _say()
    _say(_FIT_HEADER)
    _say(_FIT_RULE)
    for label, fit, injected, wall in rows:
        _say(_fit_row(label, fit, injected, wall))
    _say()
    _say(
        f"The first scan after the aperture moves **{tilted_s:.2f} s**; a repeat at "
        f"that same tilt **{repeat_s * 1e3:.1f} ms**."
    )
    _say()

    # The other route, on the same column and the same injected truth.
    _inject_b2(twin, truth_b2)
    _, cbed_flat, cbed_flat_wall = measure(
        twin, disc, TRUTH_ZEMLIN, 1e-2 if quick else 1e-1, stride=2
    )
    _say(
        f"The CBED fit on the same column and the same truth, 100 ms, stride 2: "
        f"`B2` = ({_nm(cbed_flat.aberrations.b2_m.real)}, "
        f"{_nm(cbed_flat.aberrations.b2_m.imag)}) nm "
        f"+- ({cbed_flat.sigma['B2.x'] * 1e9:.3f}, {cbed_flat.sigma['B2.y'] * 1e9:.3f}), "
        f"`1 - R^2` {cbed_flat.residual:.4f}, {cbed_flat_wall:.1f} s."
    )
    _say()

    _say("## Table 13 -- the divisor: the same apertures, two different requests")
    _say()
    _say(
        "Same grain, same injected truth, and a cross asked for at "
        "4.000 / 3.800 mrad -- under one quantum, so every arm lands on the SAME "
        "aperture as table 12's and the difference is entirely what stayed in "
        "chi. The vertices are then fitted three ways."
    )
    _say()
    # The CBED series above walked the defocus out to +40 nm and left it there,
    # and a tableau brackets whatever centre it READS: put the column back on
    # the truth's own focus before asking it another question.
    _inject_b2(twin, truth_b2)
    off_fit, off_wall = _tableau(twin, OFF_LATTICE_RAD)
    vertices = [v for _x, _y, v in off_fit.probes]
    apertures = tuple(
        (
            float(np.sign(x)) * QX_RAD if y == 0 else 0.0,
            0.0 if y == 0 else float(np.sign(y)) * QY_RAD,
        )
        for x, y in OFF_LATTICE_RAD
    )
    against_aperture = zemlin_b2(apertures, vertices, step_m=off_fit.step_m)
    against_request = zemlin_b2(OFF_LATTICE_RAD, vertices, step_m=off_fit.step_m)
    _say("| vertices nm | " + " | ".join(f"{v * 1e9:+.4f}" for v in vertices) + " |")
    _say("|---|---|---|---|---|---|")
    _say(
        "| tilts asked mrad | "
        + " | ".join(f"{x * 1e3:+.3f},{y * 1e3:+.3f}" for x, y in OFF_LATTICE_RAD)
        + " |"
    )
    _say(
        "| apertures mrad | "
        + " | ".join(f"{x * 1e3:+.3f},{y * 1e3:+.3f}" for x, y in apertures)
        + " |"
    )
    _say()
    _say(_FIT_HEADER)
    _say(_FIT_RULE)
    _say(_fit_row("**divided by the whole tilt (shipped)**", off_fit, truth_b2, off_wall))
    _say(_fit_row("divided by the aperture alone", against_aperture, truth_b2, 0.0))
    _say(_fit_row("divided by the request", against_request, truth_b2, 0.0))
    _say()
    twin.close()

    _say("## Table 12b -- the floor, on two cells and both axes")
    _say()
    _say(
        "Nothing injected. A tableau still answers, and what it answers is the "
        "number a 'corrected' `B2` has to be compared against."
    )
    _say()
    small = _tilted_twin(0.0, supercell=(6, 4))
    small_q = _quantum_rad(small)
    small_cross = (
        (0.0, 0.0),
        (small_q[0], 0.0),
        (-small_q[0], 0.0),
        (0.0, small_q[1]),
        (0.0, -small_q[1]),
    )
    _inject_b2(small, 0j)
    small_fit, small_wall = _tableau(small, small_cross)
    _say("| cell | quantum mrad | +-x vertices differ | +-y differ | `B2.x` nm | `B2.y` nm |")
    _say("|---|---|---|---|---|---|")
    for label, quantum, fit in (
        ("8 x 5 (shipped)", (QX_RAD, QY_RAD), rows[0][1]),
        ("6 x 4", small_q, small_fit),
    ):
        probes = fit.probes
        dx = (probes[1][2] - probes[2][2]) * 1e12
        dy = (probes[3][2] - probes[4][2]) * 1e12
        _say(
            f"| {label} | {quantum[0] * 1e3:.4f} / {quantum[1] * 1e3:.4f} "
            f"| {dx:+.2f} pm | {dy:+.2f} pm "
            f"| {_nm(fit.b2_m.real)} +- {fit.b2_sigma_m[0] * 1e9:.3f} "
            f"| {_nm(fit.b2_m.imag)} +- {fit.b2_sigma_m[1] * 1e9:.3f} |"
        )
    _say()
    _say(f"The (6, 4) tableau cost {small_wall:.1f} s.")
    _say()
    small.close()

    _say("## Tables 14 and 15 -- the turned grain: the frames, and the bias")
    _say()
    turned = _tilted_twin(None)
    rotation = float(turned._wave._sample.rotation_rad)
    _inject_b2(turned, truth_b2)
    column_cross, column_wall = _tableau(turned, CROSS_RAD)
    # The SAME applied magnitudes as the unturned run, by asking in the column's
    # frame for a cross that is on the CRYSTAL's lattice: q * exp(+i theta).
    turn = cmath.exp(1j * rotation)
    crystal_cross = tuple(
        ((complex(x, y) * turn).real, (complex(x, y) * turn).imag) for x, y in CROSS_RAD
    )
    crystal_fit, crystal_wall = _tableau(turned, crystal_cross)
    _, cbed, cbed_wall = measure(turned, disc, TRUTH_ZEMLIN, 1e-2 if quick else 1e-1, stride=2)
    camera = cbed.aberrations.b2_m
    # `_crystal_frame` renders rotate_aberrations(column, +rotation), so the map
    # back is a turn by -rotation -- the same call, not a hand-rolled phase.
    column = rotate_aberrations(cbed.aberrations, -rotation).b2_m
    _say(f"Seed 42 draws `rotation_rad` = **{rotation:.7f} rad**.")
    _say()
    _say("| route | frame it answers in | `B2.x` | `B2.y` | sigma (x / y) | wall |")
    _say("|---|---|---|---|---|---|")
    _say(
        f"| tilt tableau, column-frame cross | the COLUMN's | "
        f"{_nm(column_cross.b2_m.real)} | {_nm(column_cross.b2_m.imag)} "
        f"| {column_cross.b2_sigma_m[0] * 1e9:.3f} / "
        f"{column_cross.b2_sigma_m[1] * 1e9:.3f} | {column_wall:.1f} s |"
    )
    _say(
        f"| tilt tableau, crystal-frame cross | the COLUMN's | "
        f"{_nm(crystal_fit.b2_m.real)} | {_nm(crystal_fit.b2_m.imag)} "
        f"| {crystal_fit.b2_sigma_m[0] * 1e9:.3f} / "
        f"{crystal_fit.b2_sigma_m[1] * 1e9:.3f} | {crystal_wall:.1f} s |"
    )
    _say(
        f"| CBED overlap fit | the CAMERA's | {_nm(camera.real)} | {_nm(camera.imag)} "
        f"| {cbed.sigma['B2.x'] * 1e9:.3f} / {cbed.sigma['B2.y'] * 1e9:.3f} "
        f"| {cbed_wall:.1f} s |"
    )
    _say(
        f"| that fit, `rotate_aberrations(fit, -{rotation:.4f})` | the COLUMN's "
        f"| {_nm(column.real)} | {_nm(column.imag)} | - | - |"
    )
    _say()
    for label, fit in (
        ("column-frame cross", column_cross),
        ("crystal-frame cross", crystal_fit),
    ):
        applied = [complex(x, y) for x, y, _v in fit.probes]
        _say(
            f"The {label}'s divisors, column frame (mrad): "
            + ", ".join(f"({t.real * 1e3:+.3f}, {t.imag * 1e3:+.3f})" for t in applied)
            + "."
        )
    _say()
    _say("| the bias, attributed | grain | applied tau mrad | magnitude nm | error |")
    _say("|---|---|---|---|---|")
    for label, grain, magnitude, fit in (
        ("table 12, on-lattice cross", "unturned", QX_RAD, rows[-1][1]),
        ("table 13, off-lattice cross", "unturned", 4e-3, off_fit),
        ("table 14, crystal-frame cross", "turned", QX_RAD, crystal_fit),
        ("table 14, column-frame cross", "turned", QX_RAD, column_cross),
    ):
        _say(
            f"| {label} | {grain} | {magnitude * 1e3:.3f} "
            f"| {abs(fit.b2_m) * 1e9:.3f} "
            f"| {(abs(fit.b2_m) / abs(truth_b2) - 1.0) * 100:+.1f} % |"
        )
    _say()
    disagreement = abs(column_cross.b2_m - column)
    _say(
        f"|tableau - fit| in the column's frame: **{disagreement * 1e9:.2f} nm** on an "
        f"injected {abs(truth_b2) * 1e9:.0f}; the tableau is "
        f"{abs(column_cross.b2_m) * 1e9:.2f} nm and the fit {abs(column) * 1e9:.2f}, "
        f"which is {disagreement / column_cross.b2_sigma_m[0]:.1f} sigma of the "
        f"tableau's and {disagreement / cbed.sigma['B2.x']:.1f} of the fit's."
    )
    _say()
    _say(f"block wall {time.perf_counter() - started:.1f} s")
    _say()
    turned.close()


_BLOCKS = (
    "focus",
    "pattern",
    "ladder",
    "c1",
    "a1",
    "odd",
    "capture",
    "frame",
    "c3",
    "shells",
    "stride",
    "margin",
    "azimuth",
    "declared",
    "zemlin",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="The validation sweep of the aberration fit (DESIGN section 3.19).")
    parser.add_argument("--quick", action="store_true", help="one row per block")
    parser.add_argument("--spread", action="store_true", help="the partial-coherence pass")
    parser.add_argument(
        "--only", action="append", default=[], choices=_BLOCKS, help="run only these blocks"
    )
    parser.add_argument("--list", action="store_true", help="name the blocks and stop")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where the transcript is written; default outputs/aberration-envelope/",
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(_BLOCKS))
        return
    # `outputs/` is gitignored (a run's transcript is data, not source), and
    # DESIGN section 3.19 quotes what lands there.
    stem = "envelope-spread" if args.spread else "envelope"
    if args.only:
        stem += "-" + "-".join(sorted(args.only))
    if args.quick:
        stem += "-quick"
    out = args.out or Path("outputs/aberration-envelope") / f"{stem}.md"

    disc = geometry()
    started = time.perf_counter()
    _say(f"# The aberration envelope sweep, {time.strftime('%Y-%m-%d %H:%M')}")
    _say()
    _say(
        "Twin: `physics=wave`, MoS2, seed 42, 8x5 supercell, 0.5 % vacancies, "
        "80 kV / 30 mrad / 30 pA, Flucam 1024^2 at 140 mm (0.1953 mrad per "
        "pixel), `time_scale = 0`; the defocus series is applied through "
        "`set_defocus` at 0 / +20 / +40 nm; 18 orders (three shells) and an "
        "8-pixel edge margin."
    )
    _say()
    if args.spread:
        block_spread(disc, args.quick)
    else:
        wanted = set(args.only) if args.only else set(_BLOCKS)
        twin = build_twin()
        if "focus" in wanted:
            block_focus(args.quick)
        if "pattern" in wanted:
            block_pattern(twin, disc, args.quick)
        if "ladder" in wanted:
            block_ladder(twin, disc, args.quick)
        if "c1" in wanted:
            block_c1(twin, disc, args.quick)
        if "a1" in wanted:
            block_a1(twin, disc, args.quick)
        if "odd" in wanted:
            block_odd(twin, disc, args.quick)
        if "capture" in wanted:
            block_capture(twin, disc, args.quick)
        if "frame" in wanted:
            block_frame(disc, args.quick)
        if "c3" in wanted:
            block_c3(disc, args.quick)
        if "shells" in wanted:
            block_shells(twin, args.quick)
        if "stride" in wanted:
            block_stride(twin, disc, args.quick)
        if "margin" in wanted:
            block_margin(twin, args.quick)
        if "azimuth" in wanted:
            block_azimuth(twin, args.quick)
        if "declared" in wanted:
            block_declared(twin, args.quick)
        if "zemlin" in wanted:
            block_zemlin(args.quick)
        twin.close()
    _say(f"total wall {time.perf_counter() - started:.1f} s")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(_TRANSCRIPT) + "\n", encoding="utf-8")
    print(f"[transcript written to {out}]", flush=True)


if __name__ == "__main__":
    main()
