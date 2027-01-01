"""What the twin's diffraction plane actually looks like, and why the model is a sum.

Two measurements that do no fitting at all, and then the inject/recover rows
of DESIGN section 3.19 table 4. If either measurement stops holding, the
first-order lune model of `analysis/aberration.py` stops being justified and
the fit's envelope -- DESIGN section 3.19, measured by
`scripts/measure_aberration_envelope.py` -- stops meaning anything, so they
are the first two tests in the file and the fits come after them.

The last test is the one row of that envelope this suite pins: the C1 bias
does not fall with dose while the fit's own sigma does. It is the statement
the whole section turns on and the one a reader is most likely to misread as
accuracy.

Cost: the diffraction path is DIRECT multislice and needs no S-matrix at all,
so a Flucam exposure is ~71 ms and the two measurements are under three
seconds. The five fitted tests carry the file to ~39 s, of which one
`stride = 2` fit is 12 -- see that test for why it is the one row that cannot
be decimated.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.aberration import DiscGeometry, fit_aberrations, hexagonal_orders
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import DiffractionSettings
from autoacem.physics.aberrations import Aberrations

ALPHA = 30e-3
PIXEL_RAD = 2.0 * 100e-3 / 1024
#: The defocus series the estimator takes, applied through `set_defocus`.
OFFSETS_M = (0.0, 20e-9, 40e-9)

#: Every knob this file sets on the twin, in one place, so the guard below can
#: check that each of them landed.
_OPTICS: dict[str, object] = {
    "physics": "wave",
    "sample": "mos2",
    "seed": 42,
    "supercell": (8, 5),
    "rotation_rad": 0.0,
    "vacancy_fraction": 0.005,
    "ht_v": 80e3,
    "aperture_rad": ALPHA,
    "probe_current_a": 30e-12,
    "camera_length_m": 0.140,
    "time_scale": 0.0,
}


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    config = TwinBackendConfig(**_OPTICS)  # type: ignore[arg-type]
    # TwinBackendConfig takes pydantic's DEFAULT extra="ignore", so a knob
    # misspelled above is SILENTLY DROPPED and every number below would then
    # be measured on a twin nobody configured. Each one is checked to have
    # landed before a single electron is fired.
    for name, value in _OPTICS.items():
        assert getattr(config, name) == value, (
            f"{name!r} never reached the config — extra='ignore' dropped it"
        )
    return TwinMicroscope(config)


def _radius(shape: tuple[int, int]) -> np.ndarray:
    ny, nx = shape
    wy = (np.arange(ny) - (ny - 1) / 2.0)[:, None] * PIXEL_RAD
    wx = (np.arange(nx) - (nx - 1) / 2.0)[None, :] * PIXEL_RAD
    return np.hypot(wx, wy)


def test_the_diffracted_discs_are_weak_which_is_why_the_model_is_a_sum(
    twin: TwinMicroscope,
) -> None:
    twin.set_defocus(0.0)
    frame = twin.acquire_diffraction(DiffractionSettings(camera="Flucam", exposure_s=1e-2))
    data = frame.data.astype(np.float64)
    radius = _radius(data.shape)
    inside = radius <= ALPHA
    # Measured through this tree: 22.41 counts inside, 0.1832 outside -- the
    # diffracted discs carry 0.82 % of the direct disc. To first
    # order in that amplitude the intensity inside the direct disc is the
    # direct beam plus ONE interference term per order, and the order-to-order
    # cross terms are second order. The bound is 2 %, 2.4x the measurement.
    assert data[~inside].mean() / data[inside].mean() < 0.02
    # ...and the direct disc is really there.
    assert data[inside].mean() > 50.0 * data[~inside].mean()


def test_the_fringes_appear_with_defocus_and_vanish_at_focus(
    twin: TwinMicroscope,
) -> None:
    # Noise-free, straight from the renderer: at C1 = 0 with no other
    # aberration the overlap phase is identically zero (see
    # tests/test_aberration_geometry.py) and there is nothing in the disc to
    # fit. Defocus is what puts the fringes there, which is why the estimator
    # takes a series at KNOWN applied offsets rather than one pattern.
    assert twin._wave is not None
    contrasts = {}
    # 0 / +20 / +40 nm is the defocus series the estimator will actually take,
    # and +2 / +5 nm are where the metric peaks; the bounds below need both.
    for c1_nm in (0.0, 2.0, 5.0, 20.0, 40.0):
        (block,) = twin._wave.diffraction(
            np.array([[0.0, 0.0]]),
            aberrations=Aberrations(c1_m=c1_nm * 1e-9),
            tilt_rad=(0.0, 0.0),
            camera_length_m=0.140,
            max_angle_rad=100e-3,
            shape=(1024, 1024),
        )
        pattern = np.asarray(block[0], dtype=np.float64)
        core = _radius(pattern.shape) <= 0.85 * ALPHA
        contrasts[c1_nm] = float(pattern[core].std() / pattern[core].mean())
    # Re-measured 0.0457 / 0.1578 / 0.1951 / 0.0973 / 0.0982 at
    # 0 / +2 / +5 / +20 / +40 nm. The
    # metric is NOT monotonic in defocus -- it peaks near +5 nm and falls back
    # -- so an ABSOLUTE bound on the focus reading stops separating "nothing to
    # fit" from "fully fringed": 0.095 would have sat 3 % under the +40 nm
    # reading, which is a series member the fit uses. The claim is therefore
    # stated as a SEPARATION from the series itself.
    series = min(contrasts[20.0], contrasts[40.0])
    # 1.5x, and NOT the 2x this cell happens to read. The render is
    # bit-deterministic, so determinism is not the question -- what varies is
    # what is rendered, and this ratio moves with knobs `_OPTICS` sets three
    # lines above the assertion. Measured over the variants that matter:
    #
    #   supercell (8, 5), the shipped one : 2.127   (42 % over the bound)
    #   supercell (6, 4)                  : 1.962   (31 %)
    #   supercell (10, 6)                 : 2.262   (51 %)
    #   +50 nm as a third series member   : 2.011   (34 %)
    #
    # A 2x bound is red at (6, 4) and 0.5 % clear at +50 nm. 1.5x survives all
    # four with 31 % to spare and is still far above "no separation at all".
    # It does NOT survive partial coherence -- an IlluminationSpread at
    # sigma = 5 nm reads 1.350 -- and this test does not exercise it: it calls
    # the renderer directly with no `spread`, so the claim is a coherent one.
    assert series > 1.5 * contrasts[0.0]
    # Where the fringes are strongest it is the robust claim: 3.45x on the
    # shipped cell and 3.44x at its worst over the three supercells, against a
    # 3x bound -- 15 % at best and 14.7 % at worst.
    assert contrasts[2.0] > 3.0 * contrasts[0.0]
    # One absolute anchor so a uniformly noisy pattern cannot satisfy the
    # ratios: the peak reads 0.1951 against a 0.10 lower bound, 1.95x above it.
    assert contrasts[5.0] > 0.10
    assert contrasts[5.0] > contrasts[2.0] > contrasts[0.0]


def _series(
    twin: TwinMicroscope, truth: Aberrations, offsets: tuple[float, ...], exposure_s: float
) -> list[np.ndarray]:
    """Inject a known aberration and take the defocus series at it.

    The ONLY corrector writes in this plan: a test putting a known truth on
    the twin so the estimator can be scored against it. `MeasureAberrations`
    writes nothing.
    """
    controls = truth.to_controls()
    patterns = []
    for offset in offsets:
        twin.set_defocus(truth.c1_m + offset)
        for name in ("A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y"):
            twin.set_control_value(name, controls[name])
        frame = twin.acquire_diffraction(
            DiffractionSettings(camera="Flucam", exposure_s=exposure_s)
        )
        patterns.append(frame.data.astype(np.float64))
    return patterns


@pytest.fixture(scope="module")
def geometry() -> DiscGeometry:
    orders, labels = hexagonal_orders(
        3.160e-10, azimuth_rad=0.0, ht_v=80e3, aperture_rad=ALPHA, shells=3
    )
    return DiscGeometry(
        aperture_rad=ALPHA,
        ht_v=80e3,
        angular_pixel_rad=(PIXEL_RAD, PIXEL_RAD),
        shape=(1024, 1024),
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=8 * PIXEL_RAD,
    )


def test_c1_and_a1_come_back_off_the_twins_own_disc_overlaps(
    twin: TwinMicroscope, geometry: DiscGeometry
) -> None:
    truth = Aberrations(c1_m=1.0e-9, a1_m=complex(0.7e-9, -0.7e-9))
    patterns = _series(twin, truth, OFFSETS_M, 1e-2)
    result = fit_aberrations(
        patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=("C1", "A1"), stride=4
    )
    got = result.aberrations
    # DESIGN section 3.19 table 4 measured the 10 ms row at the shipped
    # stride 2 over three draws: C1 bias +0.182 nm and A1 bias
    # +0.037 / -0.054 nm -- 37 to 78 pm over the exposure ladder.
    # Re-measured HERE, at the stride 4 this test can afford, over eight draws: C1 error +0.01 to
    # +0.22 nm and |A1 - truth| 0.028 to 0.147 nm. The bounds are 0.6 and
    # 0.35 nm -- 2.8x and 2.4x the worst draw seen.
    assert abs(got.c1_m - truth.c1_m) < 0.6e-9
    assert abs(got.a1_m - truth.a1_m) < 0.35e-9
    # The sigma is a PRECISION and it is asserted on its own, never against
    # the error above: 0.067 to 0.077 nm over the same eight draws, so 0.2 nm
    # is 2.6x the worst. What makes it a precision rather than an accuracy is
    # DESIGN section 3.19's dose ladder, where it falls to 0.015 nm at 100 ms
    # while the C1 bias stays at +0.17 -- eleven times its own error bar. At
    # stride 4 the two are merely comparable, which is the same statement with
    # a quarter of the pixels. Read them together or not at all.
    assert result.sigma["C1"] < 0.2e-9
    # `1 - R^2`, and the upper bound is deliberately close: the design carries
    # a constant background column, so this quantity is structurally <= 1.0 and
    # a 1.0 ceiling is a bound the number cannot cross. Measured here 0.7613 at
    # stride 4 (the module records ~0.75 at 10 ms), so 0.9 is a margin of 1.18x
    # -- thin, and it is the honest place for it: what it still catches is a
    # fit that explained less than a tenth of the patterns' own variance.
    assert 0.0 < result.residual < 0.9


def test_the_azimuth_of_a1_comes_back_which_is_what_an_image_metric_cannot_do(
    twin: TwinMicroscope, geometry: DiscGeometry
) -> None:
    # Normalized variance reads 0.9986 against 0.9991 for
    # arg(A1)/2 = 0 and 90 degrees -- blind to the azimuth to five parts in ten
    # thousand. Here are the two same cases, measured.
    found = {}
    for azimuth_deg in (0.0, 90.0):
        a1 = 1e-9 * complex(
            math.cos(2 * math.radians(azimuth_deg)), math.sin(2 * math.radians(azimuth_deg))
        )
        patterns = _series(twin, Aberrations(c1_m=1e-9, a1_m=a1), OFFSETS_M, 1e-2)
        got = fit_aberrations(
            patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=("C1", "A1"), stride=4
        ).aberrations.a1_m
        found[azimuth_deg] = got
    for azimuth_deg, got in found.items():
        recovered_deg = math.degrees(np.angle(got)) / 2.0 % 180.0
        wanted = azimuth_deg % 180.0
        error_deg = min(abs(recovered_deg - wanted), 180.0 - abs(recovered_deg - wanted))
        # Re-measured over the same eight azimuths at stride 4: the worst is
        # 7.5 degrees (at 135) and the two THIS test runs read 0.8 and 5.2.
        # 15 degrees is 2.9x the worst of the two asserted, 2.0x the sweep's.
        assert error_deg < 15.0, azimuth_deg
        # Magnitude reads LOW at every azimuth. At the two run here it read
        # 0.960 and 0.911 nm -- 4 and 9 % low, so 40 % is 4.4x the worse of
        # them. Across the whole eight-azimuth sweep the worst is 31 %
        # (0.687 nm at 135 degrees), which this test does not run.
        assert abs(got) == pytest.approx(1e-9, rel=0.40), azimuth_deg
    # The two are 90 degrees apart in the ANSWER, not only in the truth.
    separation = abs(
        (math.degrees(np.angle(found[0.0])) - math.degrees(np.angle(found[90.0]))) / 2.0
    ) % 180.0
    # Measured 84.0 degrees against a truth of 90, so the 15 degree tolerance
    # is 2.5x the 6.0 degrees seen.
    assert min(separation, 180.0 - separation) == pytest.approx(90.0, abs=15.0)


def test_the_odd_terms_come_back_too_when_the_dose_is_there(
    twin: TwinMicroscope, geometry: DiscGeometry
) -> None:
    truth = Aberrations(
        c1_m=1.0e-9,
        a1_m=complex(0.7e-9, -0.7e-9),
        b2_m=complex(40e-9, 20e-9),
        a2_m=complex(-30e-9, 50e-9),
    )
    patterns = _series(twin, truth, OFFSETS_M, 1e-2)
    # The ONE row in this file at the shipped stride 2, and the 12 s it costs
    # is not a preference. DESIGN section 3.19 table 9: C1 and A1 survive
    # decimation and the odd terms do not. Re-measured here over three draws
    # each -- |B2 - truth| / |A2 - truth| in nm:
    #
    #   stride 2 : 0.12 / 1.02 ,  1.63 / 2.09 ,  2.91 / 3.00    (12.3 s)
    #   stride 4 : 3.12 / 8.29 ,  4.09 / 9.69 ,  7.79 / 3.24    ( 4.2 s)
    #
    # and a fourth stride 4 draw reached 11.1 nm on A2. So at stride 4 the
    # bound below is RED, and the cheap fit cannot carry this claim at all.
    got = fit_aberrations(patterns, geometry, defocus_offsets_m=OFFSETS_M, stride=2).aberrations
    # 10 nm is 3.4x and 3.3x the worst stride 2 draw above.
    assert abs(got.b2_m - truth.b2_m) < 10e-9
    assert abs(got.a2_m - truth.a2_m) < 10e-9
    # ...and they are not zero, which a fit that ignored the odd terms would
    # also satisfy the bounds above with, at these magnitudes. Lower bounds at
    # half the injected magnitude: measured 44.7-46.1 nm against a 22.4 nm
    # bound and 56.8-58.6 against 29.2, so the measurements sit 2.0x and 1.9x
    # ABOVE the bounds -- which is where a lower bound's margin belongs.
    assert abs(got.b2_m) > 0.5 * abs(truth.b2_m)
    assert abs(got.a2_m) > 0.5 * abs(truth.a2_m)


def test_c3_is_reported_with_an_error_bar_the_value_does_not_deserve(
    twin: TwinMicroscope, geometry: DiscGeometry
) -> None:
    # C3 is not promised: the fit
    # reports it as a labelled radial residual with its own error bar, and the
    # TEST ASSERTS THE ERROR BAR RATHER THAN THE VALUE. DESIGN section 3.19
    # table 7 measured +0.763 um with a 0.112 um sigma at stride 2 -- seven
    # sigma from a truth of zero. Re-measured here at 100 ms and stride 4 over
    # three draws: +0.776 / +0.829 / +1.511 um against sigmas of 0.153 /
    # 0.149 / 0.194 um, so 5.1 to 7.8 sigma. Same verdict, cheaper.
    truth = Aberrations(c1_m=1.0e-9, a1_m=complex(0.7e-9, -0.7e-9))
    patterns = _series(twin, truth, OFFSETS_M, 1e-1)
    result = fit_aberrations(
        patterns, geometry, defocus_offsets_m=OFFSETS_M, radial_c3=True, stride=4
    )
    assert result.c3_m is not None and result.c3_sigma_m is not None
    # The error bar is small -- 0.5 um is 2.6x the worst sigma measured.
    assert 0.0 < result.c3_sigma_m < 0.5e-6
    # ...and the value is many of them away from the truth of zero, which is
    # the measurement that settles the question: at
    # alpha = 30 mrad, near the optimum, C3 is NOT usable and its own sigma
    # does not say so. A lower bound at 3 sigma, 1.7x under the smallest
    # ratio measured (5.1) -- below the measurement, as a lower bound's
    # margin must be.
    assert abs(result.c3_m) > 3.0 * result.c3_sigma_m
    assert "C3" not in result.sigma  # C3 is not a CONTROL_NAMES entry


def test_the_c1_bias_is_a_model_bias_and_does_not_fall_with_dose(
    twin: TwinMicroscope, geometry: DiscGeometry
) -> None:
    """One row of DESIGN section 3.19's exposure ladder, pinned.

    The whole envelope turns on this: the C1 error is a MODEL bias -- the
    first-order lune approximation of `analysis/aberration.py` -- so dose buys
    precision and not accuracy, and no error bar the fit reports covers it.
    This test is what stops section 3.19 being quietly re-read as accuracy.

    Measured through this tree at the stride 4 this file can
    afford, six fresh Poisson draws per exposure (the scratch calibration
    beside DESIGN section 3.19's sweep):

      10 ms  C1 error  +0.009 +0.215 +0.116 +0.030 +0.048 +0.179 nm
             sigma      0.069  0.077  0.076  0.069  0.067  0.082 nm
      100 ms C1 error  +0.163 +0.100 +0.152 +0.138 +0.102 +0.110 nm
             sigma      0.029  0.030  0.029  0.029  0.029  0.029 nm

    So the sigma falls by 2.2x to 2.9x over the decade and the error does not:
    it stays positive at every one of the twelve draws and its mean goes
    +0.099 -> +0.127 nm. Bias and sigma are asserted SEPARATELY below, each
    against an absolute bound in metres -- never one against the other, which
    is the rule DESIGN section 3.17 set and section 3.19 inherits.
    """
    truth = Aberrations(c1_m=1.0e-9, a1_m=complex(0.7e-9, -0.7e-9))
    errors: dict[float, float] = {}
    sigmas: dict[float, float] = {}
    for exposure_s in (1e-2, 1e-1):
        patterns = _series(twin, truth, OFFSETS_M, exposure_s)
        result = fit_aberrations(
            patterns, geometry, defocus_offsets_m=OFFSETS_M, fit=("C1", "A1"), stride=4
        )
        errors[exposure_s] = result.aberrations.c1_m - truth.c1_m
        sigmas[exposure_s] = result.sigma["C1"]

    # THE SIGMA, on its own. A lower bound, so its margin sits below the
    # measurement: the worst ratio over the six paired draws is 2.23 and this
    # is 1.5x under it.
    assert sigmas[1e-2] > 1.5 * sigmas[1e-1]
    # ...and an absolute ceiling on the 100 ms precision: measured 0.0285 to
    # 0.0302 nm, so 0.08 nm is 2.6x the worst.
    assert sigmas[1e-1] < 0.08e-9

    # THE BIAS, on its own, in metres. The sign first: positive at all twelve
    # draws above, and at every draw of tasks 4 and 5 before them.
    assert errors[1e-2] > 0.0
    assert errors[1e-1] > 0.0
    # Then the size at 100 ms, where the fit's own error bar is smallest. A
    # lower bound again: the smallest of the six draws is +0.0997 nm and this
    # is 2.5x under it. Dose has not made the error small; it has made the
    # error bar small, and section 3.19 states the two separately for exactly
    # this reason.
    assert errors[1e-1] > 0.04e-9
    # And the error does not MOVE with dose either: the widest gap any pairing
    # of the twelve draws above could give is 0.154 nm, so 0.5 nm is 3.2x it.
    assert abs(errors[1e-2] - errors[1e-1]) < 0.5e-9
