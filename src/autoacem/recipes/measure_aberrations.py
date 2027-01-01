"""Measure the low-order aberrations from the crystal's own CBED disc overlaps.

**Measure-only**: this recipe has no ``correct`` parameter, an empty
``keep_on_success``, and it writes no aberration control anywhere. A corrector
can have more than one client at once, so which of them may write it is a
decision to take before the loop is closed; closing it is then a small step.

What it does: step the defocus through a short series of known offsets, take
one camera exposure at each, and fit ``chi`` to the interference fringes where
the diffracted discs overlap the direct one — ``C1``, ``A1``, and on request
``B2`` and ``A2``, with a ``C3`` radial residual it reports and never promises.

``DESIGN §3.19`` is this work's record — the measured envelope, the two capture
ranges, the frame the answer is in, and what the declarations below are and are
not worth — and it is produced by ``scripts/measure_aberration_envelope.py``,
which anybody can rerun. The numbers quoted in this module were measured through
THIS recipe rather than through that sweep, so where the two differ they are two
measurements of the same thing and each says which it is.

**Seven things it will not pretend.**

* **The answer is in the camera's frame.** The fit reads the orders where the
  camera puts them, so its ``A1``/``B2``/``A2`` azimuths are the camera's, and
  the corrector's ``A1.x``/``A1.y`` axes are not necessarily the same. The
  summary carries ``frame`` — ``"pattern"`` or ``"corrector"`` — and turns the
  answer only when ``pattern_rotation_rad`` was declared. That angle has to be
  measured on each column; on the twin it is
  ``TwinBackendConfig.camera_rotation_rad``, zero unless set — the test fixture
  sets 0.8105 rad, DESIGN §3.19's number — and ignoring it there puts ``A2``
  out by 84 nm (DESIGN §3.19 table 6). Declaring the
  angle TURNS the answer; it does not measure it, so ``frame_verified`` is
  False in every summary this recipe can produce, beside ``ht_verified`` and
  for the same reason. What would flip it is a measurement:
  inject a known ``A1`` at a commanded azimuth, measure it here, and the angle
  between the two IS the rotation — at two azimuths, because one cannot tell a
  rotation from a reflection.
* **The lattice is checked from the OTHER plane, before any exposure.** The
  first thing this recipe does is take one SCANNED frame and read the sample's
  shortest lattice translation off it
  (``analysis.drift.lattice_periods``, which confirms every translation against
  the frame before returning it). Measured on the twin over three corrector
  states — clean, ``A1`` only, and 40/58 nm of ``B2``/``A2`` — it reads 3.159,
  3.161 and 3.165 Å against a true 3.160, a worst error of **0.16 %**. A
  declared ``lattice_a_m`` further than ``lattice_tolerance`` from that is
  **refused by name**, having spent one HAADF frame and no camera exposure.
  ``measure_azimuth`` then measures where that lattice POINTS on the pattern,
  which is the other half and a separate question.

  This is not belt and braces; it is the only check there is, because **the
  diffraction plane cannot make it**. Measured on the twin with the check off,
  at stride 4 with ``C1`` and ``A1`` free (declared ``a``; azimuth contrast;
  reported ``C1`` against a truth of +1.000 nm): 316 pm, 0.1096, **+1.009** |
  330 pm, 0.1121, **+2.528** | 350 pm, 0.1148, **+4.425** | 400 pm, 0.0945,
  +9.061 | 500 pm, 0.0627, -1.191 | 730 pm, 0.0646, +6.963. The last four
  needed ``c1_search_m`` widened to 16 nm to be taken at all: at the shipped
  ±4 nm the wrong scale puts the fitted ``C1`` outside the capture range and
  the fit refuses — a refusal about DEFOCUS, not a check on the lattice, and
  it does not reach the errors that matter. **330 pm is a 4.4 % error, inside
  the 5 % bar this recipe refuses at, and it is answered +2.53 nm against a
  truth of +1.00 — 17 of its own sigma.** At this recipe's own defaults an
  **11 %** error moves ``C1`` by 3.3 nm at **72 of its own sigma** (with the
  search widened to hold it), at a contrast indistinguishable from the true
  lattice's, and the error is not monotonic, so "my answer is scaled by my
  error" is not available either. Five probes on the pattern itself were built and measured
  and none was sound enough to ship: (1) the azimuthally integrated profile
  outside the direct disc — the diffracted discs carry 0.8 % of the direct one
  and overlap it almost entirely (``lambda|g_100|`` = 15.26 mrad against
  ``2 alpha`` = 60), so their edges are 0.8 % steps on a profile already
  falling 30 % across the aperture, and the step at ``lambda|g| + alpha`` =
  45.3 mrad is 0.063 counts against a 0.025 neighbour-to-neighbour slope;
  (2) the six-fold modulation of the pattern cross-correlated with the
  direct-disc template — noise; (3) the same modulation of the in-disc profile
  at ``alpha - lambda|g|`` = 14.7 mrad — no kink; (4) the band-passed lune
  centroid, which should sit at ``lambda g / 2`` = 7.63 mrad and reads 0.9 to
  1.4 mrad, because every pair of orders separated by ``g`` contributes at the
  same fringe frequency from its own lune and the centroids cancel; (5) the
  fringe frequency itself, ``(C1 + d)|g|``, which is the one signal that IS
  there (measured peaks 154 and 256 cycles/rad at ``d`` = 40 nm against 150 and
  259 predicted) — but every estimator on it is defeated by the freedom in
  ``C1`` or by shell collisions, and it is blind to ``lambda`` by construction.
  The image plane has none of these problems: there, the lattice is the
  picture.
* **The accelerating voltage is still a declaration, and the fit's accuracy is
  conditional on it.** Only the product ``lambda |g|`` reaches the geometry and
  the pattern cannot separate the two — the fringe frequency is
  ``C1 |w_g| / lambda = C1 |g|``, with ``lambda`` cancelled — so the frame
  above verifies ``|g|`` and nothing verifies ``lambda``. Measured, a declared
  160 kV against a true 80 is ANSWERED with ``C1`` out by +0.80 nm at ten of
  its own sigma, and a declared 40 kV by +0.94 nm at six: a plausible number,
  not a wild one. ``ht_verified`` is False in every summary this recipe can
  produce and there is no parameter that would change it; to close it, read the
  HT off the column and compare.
* **The sigma is a precision.** Measured on the twin, the ``C1`` bias is
  +0.08 to +0.18 nm from 1 ms to 100 ms — it does not fall with dose, because it
  is a MODEL bias — while the reported sigma falls to 0.015 nm. The summary
  carries both, and DESIGN §3.19 carries the bias in metres keyed by exposure,
  stride and which terms were free.
* **An unconverged fit is not an answer.** Levenberg-Marquardt that ran out of
  iterations reports wherever it was standing, with an error bar computed from
  that same half-finished Jacobian. The recipe refuses it by name rather than
  putting a well-formed sigma on a number the optimiser had not finished
  moving.
* **There is a CAPTURE RANGE in ``C1``, and outside it the fit refuses.** The
  estimator starts Levenberg-Marquardt from the minimum of a coarse ``C1`` grid
  over ±``c1_search_m`` — ±4 nm at 0.5 nm as shipped — and a minimum that lands
  on an ENDPOINT means the cost was still falling where the grid ran out: the
  defocus this column carries is outside the window. Started from that edge
  anyway the answer is confident and wrong. Measured through this recipe, a
  truth of +12 nm comes back as **-5.30 ± 0.11 nm** — 17.3 nm out, 156 of its
  own sigma — with the lattice verified at 316.1 pm, ``1 - R^2`` at 0.87
  against the 0.995 bar, the overlap fraction and the azimuth contrast those of
  a good run, and ``converged`` True. So ``fit_aberrations`` refuses on the
  GRID's own minimum, and the way in is ``recipes.AutofocusParabola``: this
  recipe wants the column near its optimum anyway, because past about ±13 nm
  the image-plane check above reads ``a/2`` and refuses a correct declaration.
  Widening ``c1_search_m`` also works and is a deliberate act — a ±16 nm search
  answers that same +12 nm column at **+12.00 nm, 0.1 sigma**, for four times
  the grid — but a wrong ``lattice_a_m`` lands in the same refusal, so widening
  can answer a wrong declaration instead of refusing it. **It fires ahead of
  this recipe's own four bounds**, because it happens inside the fit: a probe
  that is not on a crystal at all now reads the capture refusal rather than the
  azimuth scan's.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field

from ..config import ABERRATION_DEFAULTS
from ..instrument.types import OpticalMode, ScanSettings
from ..physics.aberrations import rotate_aberrations
from ..plans import (
    AberrationSeriesResult,
    Bound,
    Guard,
    ImageLatticeResult,
    Plan,
    aberration_series,
    image_lattice,
)
from .engine import Recipe

#: An electron, in coulombs — for pricing a series' dose when the operator told
#: us the beam current. The fourth copy, and deliberately so: a recipe
#: importing an adapter to borrow a constant would invert the layering
#: (DESIGN §4), exactly as `measure_drift` records.
_ELECTRON_CHARGE_C = 1.602176634e-19


class MeasureAberrations(Recipe):
    """Measure C1, A1 and the odd terms from a short CBED defocus series."""

    name: ClassVar[str] = "measure_aberrations"
    title: ClassVar[str] = "Measure aberrations"
    category: ClassVar[str] = "tuning"
    summary: ClassVar[str] = (
        "Take a short defocus series of diffraction patterns and fit the "
        "low-order aberrations to the interference in the disc overlaps."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    #: It MEASURES. Nothing is earned, nothing survives the engine's restore,
    #: and the defocus this series walked goes back where it was found.
    keep_on_success: ClassVar[frozenset[str]] = frozenset()

    class Params(BaseModel):
        camera: str = ABERRATION_DEFAULTS.camera
        exposure_s: float = Field(
            default=ABERRATION_DEFAULTS.exposure_s,
            gt=0.0,
            le=10.0,
            json_schema_extra={"unit": "s", "scale": "ms"},
        )
        patterns: int = Field(default=ABERRATION_DEFAULTS.patterns, ge=2, le=16)
        #: A step of ZERO is refused by the estimator rather than clamped: a
        #: series at one defocus cannot tell chi from -chi.
        defocus_step_m: float = Field(
            default=ABERRATION_DEFAULTS.defocus_step_m,
            ge=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        ht_v: float = Field(default=ABERRATION_DEFAULTS.ht_v, gt=0.0)
        lattice_a_m: float = Field(
            default=ABERRATION_DEFAULTS.lattice_a_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "pm"},
        )
        shells: int = Field(default=ABERRATION_DEFAULTS.shells, ge=1, le=8)
        #: One SCANNED frame before the series, and the sample's own shortest
        #: lattice translation read off it. The only check on `lattice_a_m`
        #: there is; off, `lattice_verified` reads False and the answer rests
        #: on the declaration alone.
        verify_lattice: bool = ABERRATION_DEFAULTS.verify_lattice
        lattice_size_px: int = Field(default=ABERRATION_DEFAULTS.lattice_size_px, ge=16, le=8192)
        lattice_dwell_time_s: float = Field(
            default=ABERRATION_DEFAULTS.lattice_dwell_time_s,
            gt=0.0,
            le=1.0,
            json_schema_extra={"unit": "s", "scale": "us"},
        )
        lattice_detector: str = ABERRATION_DEFAULTS.lattice_detector
        lattice_tolerance: float = Field(
            default=ABERRATION_DEFAULTS.lattice_tolerance, gt=0.0, le=1.0
        )
        measure_azimuth: bool = ABERRATION_DEFAULTS.measure_azimuth
        azimuth_rad: float = ABERRATION_DEFAULTS.azimuth_rad
        azimuth_step_rad: float = Field(default=ABERRATION_DEFAULTS.azimuth_step_rad, gt=0.0)
        min_azimuth_contrast: float = Field(
            default=ABERRATION_DEFAULTS.min_azimuth_contrast, ge=0.0, le=1.0
        )
        edge_margin_px: int = Field(default=ABERRATION_DEFAULTS.edge_margin_px, ge=0, le=64)
        stride: int = Field(default=ABERRATION_DEFAULTS.stride, ge=1, le=16)
        #: C1 and A1 are always fitted; the odd terms are opt-in because they
        #: need the dose (DESIGN §3.19 table 4) and cost fit time.
        fit_b2: bool = True
        fit_a2: bool = True
        radial_c3: bool = ABERRATION_DEFAULTS.radial_c3
        c1_search_m: float = Field(default=ABERRATION_DEFAULTS.c1_search_m, gt=0.0)
        c1_step_m: float = Field(default=ABERRATION_DEFAULTS.c1_step_m, gt=0.0)
        max_iterations: int = Field(default=ABERRATION_DEFAULTS.max_iterations, ge=1, le=1000)
        pattern_rotation_rad: float = ABERRATION_DEFAULTS.pattern_rotation_rad
        max_defocus_excursion_m: float = Field(
            default=ABERRATION_DEFAULTS.max_defocus_excursion_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        min_overlap_fraction: float = Field(
            default=ABERRATION_DEFAULTS.min_overlap_fraction, ge=0.0, le=1.0
        )
        max_residual: float = Field(default=ABERRATION_DEFAULTS.max_residual, gt=0.0, le=1.0)
        probe_current_a: float = Field(
            default=ABERRATION_DEFAULTS.probe_current_a,
            ge=0.0,
            json_schema_extra={"unit": "A", "scale": "pA"},
        )

        def lattice_settings(self) -> ScanSettings:
            return ScanSettings(
                size_px=self.lattice_size_px, dwell_time_s=self.lattice_dwell_time_s
            )

        def offsets_m(self) -> tuple[float, ...]:
            return tuple(index * self.defocus_step_m for index in range(self.patterns))

        def fit_groups(self) -> tuple[str, ...]:
            groups = ["C1", "A1"]
            if self.fit_b2:
                groups.append("B2")
            if self.fit_a2:
                groups.append("A2")
            return tuple(groups)

    def acquisition_budget(self, params: Any) -> int | None:
        # The lattice frame is an acquisition like any other, and the driver's
        # ledger is a hard refusal — leaving it out would refuse the last
        # exposure of the series rather than the frame that was forgotten.
        return int(params.patterns) + (1 if params.verify_lattice else 0)

    def exposure_budget_s(self, params: Any) -> float | None:
        """A stationary probe is a stationary probe whatever the message is called.

        Every exposure of the series spends this ledger as a ``Park`` of the
        same seconds would (DESIGN §3.14), so the driver can refuse the one
        that would overrun it before the shutter opens.
        """
        return float(params.exposure_s) * int(params.patterns)

    def plan(self, params: MeasureAberrations.Params) -> Plan[dict[str, Any]]:
        # THE IMAGE PLANE FIRST, and before any camera exposure: one scanned
        # frame, the sample's own shortest lattice translation off it, and a
        # refusal if it disagrees with what the operator declared. A wrong
        # `lattice_a_m` is the failure this recipe cannot see from the
        # diffraction plane (see the module docstring), and it costs one HAADF
        # frame to close — so it is closed before the probe ever stands still.
        lattice: ImageLatticeResult | None = None
        if params.verify_lattice:
            lattice = yield from image_lattice(
                settings=params.lattice_settings(),
                detector=params.lattice_detector,
                prefix="aberration-lattice",
            )
            yield from _refuse_a_lattice_the_image_disagrees_with(lattice, params)

        series = yield from aberration_series(
            camera=params.camera,
            exposure_s=params.exposure_s,
            offsets_m=params.offsets_m(),
            ht_v=params.ht_v,
            lattice_a_m=params.lattice_a_m,
            shells=params.shells,
            azimuth_rad=params.azimuth_rad,
            measure_azimuth=params.measure_azimuth,
            azimuth_step_rad=params.azimuth_step_rad,
            edge_margin_px=params.edge_margin_px,
            stride=params.stride,
            fit_groups=params.fit_groups(),
            radial_c3=params.radial_c3,
            c1_search_m=params.c1_search_m,
            c1_step_m=params.c1_step_m,
            max_iterations=params.max_iterations,
            prefix="aberration-series",
            bound=Bound(
                max_excursion=params.max_defocus_excursion_m,
                reason=(
                    "This series would walk the defocus further than a measurement "
                    "has any business doing. Nothing was kept."
                ),
            ),
        )
        if series.preview:
            # A dry run has no patterns and therefore no answer. Return the
            # SHAPE of the summary with the measured fields left out, exactly
            # as `MeasureDrift` returns its partial summary for a preview.
            return {
                "preview": True,
                "frame": "corrector" if params.pattern_rotation_rad else "pattern",
                "pattern_rotation_rad": float(params.pattern_rotation_rad),
                "frame_rotation_rad": float(params.pattern_rotation_rad),
                "lattice_a_m": float(params.lattice_a_m),
                "lattice_a_measured_m": None,
                "ht_v": float(params.ht_v),
                "shells": int(params.shells),
                "lattice_verified": False,
                "frame_verified": False,
                "ht_verified": False,
                "frames": _frames(params),
                "offsets_m": list(series.offsets_m),
                "centre_defocus_m": series.centre_defocus_m,
                "exposure_s": series.exposure_s,
                "dose_e": _dose_e(params),
                "keys": list(series.keys),
            }
        assert series.fit is not None  # `preview` is False, so both are set
        yield from _refuse_a_fit_that_read_nothing(series, params)

        # Everything above is in the PATTERN's frame. This is the one place it
        # is turned, and the summary says whether it was.
        turned = rotate_aberrations(series.fit.aberrations, -params.pattern_rotation_rad)
        rotated = params.pattern_rotation_rad != 0.0
        return {
            "c1_m": float(turned.c1_m),
            "a1_x_m": turned.a1_m.real,
            "a1_y_m": turned.a1_m.imag,
            "b2_x_m": turned.b2_m.real,
            "b2_y_m": turned.b2_m.imag,
            "a2_x_m": turned.a2_m.real,
            "a2_y_m": turned.a2_m.imag,
            # The sigma is NOT rotated: it is a per-control precision and a
            # rotation mixes the pairs. Reported as the fit gave it, in the
            # pattern's frame, and labelled by `frame` below like everything else.
            "sigma": dict(series.fit.sigma),
            "c3_m": series.fit.c3_m,
            "c3_sigma_m": series.fit.c3_sigma_m,
            # "pattern" is the camera's frame; "corrector" means the answer was
            # turned by a rotation the operator declared. There is no third
            # state, and a zero rotation is not a measurement of one.
            "frame": "corrector" if rotated else "pattern",
            "pattern_rotation_rad": float(params.pattern_rotation_rad),
            # The same angle under `AberrationFit`'s own field name, so a
            # reader holding the dataclass and the summary side by side sees
            # ONE angle and not two: the fit itself always answers at
            # `frame_rotation_rad = 0.0` (the camera's frame) and this is the
            # rotation this run applied to it.
            "frame_rotation_rad": float(params.pattern_rotation_rad),
            "azimuth_rad": series.azimuth_rad,
            "azimuth_contrast": series.azimuth_contrast,
            # WHAT THIS RUN ASSUMED, beside what it measured. The engine
            # records the params in the run record, but a caller reading the
            # summary alone had no way to see the lattice the answer rests on
            # — and with `measure_azimuth` off its only trace was a NaN
            # contrast, which is a record by accident.
            "lattice_a_m": float(params.lattice_a_m),
            # What the IMAGE said, beside what the operator declared.
            "lattice_a_measured_m": None if lattice is None else lattice.a_m,
            "ht_v": float(params.ht_v),
            "shells": int(params.shells),
            "azimuth_measured": bool(params.measure_azimuth),
            # True only when a scanned frame confirmed the declared lattice.
            # The azimuth scan checks the order set's ANGLE and never its
            # SCALE, so with `verify_lattice` off a 4.4 % error in
            # `lattice_a_m` -- inside the tolerance this recipe refuses at --
            # is absorbed into a confident C1 that is 17 sigma wrong, and an
            # 11 % one into 72 sigma (module docstring).
            "lattice_verified": bool(lattice is not None and lattice.a_m is not None),
            # NEVER True, and there is no parameter that would make it so. Only
            # the product `lambda |g|` reaches the geometry, and the pattern
            # cannot separate the two: the fringe frequency is `C1 |g|`, with
            # lambda cancelled out. A declared voltage 2x wrong is answered at
            # ten sigma. Read the HT off the column; this is not a knob.
            # NEVER True either, and for the same shape of reason: the
            # rotation above is a DECLARATION. `frame: "corrector"` means "the
            # answer was turned by the angle the operator gave", never "the
            # angle was measured" -- nothing in this recipe reads the
            # camera-to-corrector rotation off the column, and there is no
            # parameter that would make it. What would close it is a
            # measurement: inject a known A1 on the corrector and measure it
            # here, and the angle between what went in and what came back IS the
            # rotation.
            "frame_verified": False,
            "ht_verified": False,
            "frames": _frames(params),
            "residual": series.fit.residual,
            "orders_used": series.fit.orders_used,
            "overlap_fraction": series.fit.overlap_fraction,
            "iterations": series.fit.iterations,
            "converged": series.fit.converged,
            "offsets_m": list(series.offsets_m),
            "centre_defocus_m": series.centre_defocus_m,
            "exposure_s": series.exposure_s,
            "dose_e": _dose_e(params),
            # A zero is "nobody told us the beam current", not "no dose": the
            # twin's ledger still charges one point per exposure and the film
            # still grows (DESIGN section 3.16).
            "dose_note": None if params.probe_current_a > 0.0 else "probe current not measured",
            "preview": False,
            "keys": list(series.keys),
        }


def _frames(params: MeasureAberrations.Params) -> int:
    """Acquisitions this run makes: the lattice frame, then the series."""
    return int(params.patterns) + (1 if params.verify_lattice else 0)


def _refuse_a_lattice_the_image_disagrees_with(
    lattice: ImageLatticeResult, params: MeasureAberrations.Params
) -> Plan[None]:
    """The declared lattice against the one the picture repeats under.

    Two refusals and both are cheap: they cost one scanned frame and no camera
    exposure, and they fire before the probe stands still, so a refused run
    has spent one frame's dose and nothing else.

    A preview has a frame of zeros and no lattice to find, so it checks
    nothing — the outline wants the shape of the run, and the shape includes
    this frame.
    """
    if lattice.preview:
        return
    yield Guard(
        failed=lattice.a_m is None,
        message=(
            f"this frame does not repeat under any translation it confirms, so there is "
            f"no lattice here to measure aberrations from: the disc overlaps this recipe "
            f"fits are the crystal's own, and an amorphous film, a blank or a view off "
            f"the specimen has none. The frame was "
            f"{lattice.field_of_view_m * 1e9:.2f} nm wide at "
            f"{lattice.pixel_size_m * 1e12:.1f} pm per pixel. Move to a crystalline "
            f"area, narrow the field until the lattice is resolved — MoS2's 3.16 A "
            f"needs about 30 pm per pixel — or FOCUS: a badly defocused column has "
            f"no lattice in the picture either, and this recipe wants the column "
            f"near its optimum anyway. Nothing was measured."
        ),
    )
    assert lattice.a_m is not None  # the guard above raises when it is None
    error = abs(lattice.a_m - params.lattice_a_m) / params.lattice_a_m
    yield Guard(
        failed=error > params.lattice_tolerance,
        message=(
            f"the declared lattice constant is not this sample's: lattice_a_m says "
            f"{params.lattice_a_m * 1e12:.0f} pm and the scanned frame repeats under "
            f"{lattice.a_m * 1e12:.0f} pm, {error * 100:.1f} % apart against a "
            f"{params.lattice_tolerance * 100:.1f} % bar. This is refused rather than "
            f"answered because the diffraction plane cannot catch it: an 11 % error here "
            f"puts C1 out by 3.3 nm — 72 of its own sigma at this recipe's defaults — with "
            f"the azimuth contrast indistinguishable from the true lattice's, and a 4.4 % "
            f"error, which is INSIDE this bar, is still answered 1.5 nm out at 17 sigma. "
            f"Three things can put a run here and only one of them is the declaration: "
            f"the sample; the scan's magnification, which is what the measured value "
            f"stands on and which this recipe cannot calibrate; "
            f"and DEFOCUS — past about ±13 nm the "
            f"strongest translation a HAADF frame confirms is a/2 rather than a, so a "
            f"CORRECT declaration is refused at roughly half its value (DESIGN "
            f"section 3.19, and `analysis.drift.lattice_periods`' own note). "
            f"Nothing was measured."
        ),
    )


def _dose_e(params: MeasureAberrations.Params) -> float:
    """Electrons this series put on one spot, or 0.0 where the current is unknown.

    A stationary probe for ``exposure_s`` per pattern. Not per area: the probe
    footprint at focus is not a number this recipe has, and inventing one to
    make the units prettier would be worse than the honest count. Three 10 ms
    exposures at 30 pA is 5.6e6 electrons, which the twin's own dose ledger
    charges as three points and grows contamination from (DESIGN §3.16).
    """
    if params.probe_current_a <= 0.0:
        return 0.0
    return float(params.probe_current_a / _ELECTRON_CHARGE_C * params.exposure_s * params.patterns)


def _refuse_a_fit_that_read_nothing(
    series: AberrationSeriesResult, params: MeasureAberrations.Params
) -> Plan[None]:
    """The four refusals, in the order they become knowable.

    Never reached on a preview: the caller returns before this, because a dry
    run has no geometry to check and no fit to judge.
    """
    assert series.geometry is not None and series.fit is not None
    yield Guard(
        failed=series.geometry.overlap_fraction() < params.min_overlap_fraction,
        message=(
            f"the declared lattice puts almost no disc overlap on this camera: the mean "
            f"lune covers {series.geometry.overlap_fraction():.3f} of the direct disc "
            f"against a {params.min_overlap_fraction:.2f} bound. Check lattice_a_m "
            f"({params.lattice_a_m * 1e12:.0f} pm), the camera length and the aperture — "
            f"two discs of radius alpha overlap only while they are closer than 2 alpha. "
            f"Nothing was measured."
        ),
    )
    yield Guard(
        failed=(params.measure_azimuth and series.azimuth_contrast < params.min_azimuth_contrast),
        message=(
            f"no orientation of this lattice explains these patterns better than any "
            f"other: the azimuth scan's best is {series.azimuth_contrast:.3f} better than "
            f"its worst, against a {params.min_azimuth_contrast:.3f} bar. Either the "
            f"declared lattice_a_m is not this sample's, or the probe is not on a "
            f"crystal. Nothing was measured."
        ),
    )
    yield Guard(
        failed=not series.fit.converged,
        message=(
            f"the fit did not converge: Levenberg-Marquardt used all "
            f"{params.max_iterations} of its iterations without settling, so this answer "
            f"is wherever it was standing when the budget ran out — and its sigma comes "
            f"from that same half-finished Jacobian, which makes it a well-formed error "
            f"bar around a number still moving. Hold the terms the dose cannot carry "
            f"(fit_b2, fit_a2, radial_c3), or raise max_iterations. Nothing was measured."
        ),
    )
    yield Guard(
        failed=series.fit.residual > params.max_residual,
        message=(
            f"the fit explained nothing: it leaves {series.fit.residual:.4f} of the "
            f"patterns' own variance against a {params.max_residual:.3f} bar. On the "
            f"twin a 10 ms series leaves 0.84 and a 100 ms one 0.23, so this is not a "
            f"noisy answer — it is no answer. Nothing was measured."
        ),
    )


__all__ = ["MeasureAberrations"]
