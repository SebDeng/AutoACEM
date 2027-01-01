"""The twin's own focus envelope: DESIGN section 3.19 tables 1 and 2.

Every number asserted here was measured through this tree, at
`configs/twin-mos2-wave.yaml`'s optics with EVERY noise source off (only shot
noise remains), a 4 nm field and 128 px frames -- 79.35 HAADF counts per pixel
at a 100 us dwell.

Cost, measured rather than estimated: the twin renders one
supercell per DISTINCT defocus, so this file's bill is THIRTEEN renders plus
one S-matrix build -- 65 s, all but 5 ms of it in the module `curve`
fixture, at ~5 s a render. Every test here
reads that one table, so nothing renders twice: the renderer's stack cache
holds eight optical states (`wave_renderer._STACK_CACHE_MAX`), so a test that
re-rendered +-2 and +-4 nm after the thirteen-point sweep would MISS on both
and pay 11.3 s for frames it already had. All thirteen points are load
bearing -- the monotonicity walk needs 0, +-1, +-2, +-3, +-4, +-6, +-8 -- so
this is the floor without dropping an assertion.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.focus import focus_estimate, parabola_vertex, ring_power
from autoacem.config import TwinBackendConfig, TwinNoiseConfig
from autoacem.instrument.types import ScanSettings
from autoacem.physics.aberrations import wavelength_m
from autoacem.plans.metrics import normalized_variance

#: MoS2's {110} spatial frequency: d = a/2 = 1.58 A.
G110_INV_M = 1.0 / 1.58e-10
#: The ring's half width, DESIGN section 3.19 table 1.
WIDTH_INV_M = 0.10e10
FIELD_M = 4e-9
SIZE_PX = 128
PIXEL_M = FIELD_M / SIZE_PX

#: Thirteen renders and an S-matrix: 66 s, which is what the marker is for.
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    scope = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(8, 5),
            vacancy_fraction=0.005,
            ht_v=80e3,
            aperture_rad=30e-3,
            probe_current_a=30e-12,
            camera_length_m=0.140,
            smatrix_interpolation=4,
            noise=TwinNoiseConfig(),  # every source off; shot noise is not one
            time_scale=0.0,
        )
    )
    scope.set_field_of_view(FIELD_M)
    return scope


def _frame(twin: TwinMicroscope, c1_m: float) -> np.ndarray:
    twin.set_defocus(c1_m)
    settings = ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4)
    return twin.acquire_stem_frames(settings, ("HAADF",))[0].data.astype(np.float64)


@pytest.fixture(scope="module")
def curve(twin: TwinMicroscope) -> dict[int, tuple[float, float]]:
    points = (-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8)
    out: dict[int, tuple[float, float]] = {}
    for nm in points:
        frame = _frame(twin, nm * 1e-9)
        out[nm] = (
            normalized_variance(frame),
            ring_power(frame, PIXEL_M, G110_INV_M, WIDTH_INV_M),
        )
    return out


def test_normalized_variance_peaks_at_the_twins_own_focus(curve) -> None:
    nv = {nm: value[0] for nm, value in curve.items()}
    assert max(nv, key=lambda nm: nv[nm]) == 0
    # DESIGN section 3.19 table 1 measured 1.7680 +- 0.0033 over five frames;
    # this tree re-measured 1.7701 on one. 10 % is 30x that scatter.
    assert nv[0] == pytest.approx(1.7680, rel=0.10)
    # ...and falls monotonically out to +-8 nm on BOTH sides, which is what
    # a hill climb needs and what the ring metric below does not do.
    for side in (1, -1):
        walk = [nv[side * nm] for nm in (0, 1, 2, 3, 4, 6, 8)]
        assert walk == sorted(walk, reverse=True)


def test_the_ring_metrics_transfer_zero_is_where_the_physics_says(curve) -> None:
    ring = {nm: value[1] for nm, value in curve.items()}
    # The {110} transfer crosses zero at 1/(lambda g^2). This is a PHYSICS
    # assertion: the number is computed from lambda and g, not quoted.
    zero_m = 1.0 / (wavelength_m(80e3) * G110_INV_M**2)
    assert zero_m == pytest.approx(5.978e-9, rel=0.01)
    # So the sampled minimum is the point nearest that zero, on both sides...
    assert min((6, 8), key=lambda nm: ring[nm]) == 6
    assert min((-6, -8), key=lambda nm: ring[nm]) == -6
    # ...and beyond it the metric COMES BACK UP -- a secondary maximum at
    # +-8 nm, re-measured 0.2786 and 0.2887 against 0.0419 and 0.0568 at +-6
    # (table 1's five-frame means: 0.2784 / 0.2869 against 0.0417 / 0.0556).
    # Two lower bounds on the RATIO, re-measured 6.65 and 5.09 against a bound
    # of 4.0, so the margins are 1.66x and 1.27x -- named because a lower
    # bound's margin sits below its measurement.
    assert ring[8] > 4.0 * ring[6]
    assert ring[-8] > 4.0 * ring[-6]
    # Normalized variance does not: it is still falling out there.
    nv = {nm: value[0] for nm, value in curve.items()}
    assert nv[8] < nv[6] and nv[-8] < nv[-6]
    # And the ring peaks with nv, which is why it is a cross-check at all.
    assert max(ring, key=lambda nm: ring[nm]) == 0


def test_the_three_point_vertex_lands_near_focus_and_moves_with_its_step(curve) -> None:
    # The probes come out of the SAME thirteen frames table 1 is built from --
    # 0, +-2 and +-4 nm are all in it -- so this test renders nothing at all.
    vertices: dict[float, float] = {}
    estimates = {}
    for step_nm in (2, 4):
        step = step_nm * 1e-9
        probes = [(nm * 1e-9, curve[nm][0]) for nm in (-step_nm, 0, step_nm)]
        vertices[step] = parabola_vertex(probes)[0]
        estimates[step] = focus_estimate(probes, metric="normalized_variance", metric_sigma=0.0044)
    # ACCURACY, not precision: table 2 measured -0.1685 nm at +-2 nm and
    # -0.0933 nm at +-4 nm at 100 us over 20 repeats each, against the twin's
    # own C1 = 0; these thirteen frames give -0.166 and -0.095. The bound is
    # 0.4 nm, which is 2.4x the larger of the two.
    assert abs(vertices[2e-9]) < 0.4e-9
    assert abs(vertices[4e-9]) < 0.4e-9
    # And the whole point of reporting the step: the answer MOVES with it,
    # table 2's 75 pm at 100 us (82 pm at 10 us), re-measured 70.8 pm on
    # these frames. A lower bound, 1.42x under the re-measurement and 1.50x
    # under the table's.
    assert abs(vertices[2e-9] - vertices[4e-9]) > 50e-12
    # The +-2 nm step is the one that reads FURTHER from zero, at both doses.
    assert abs(vertices[2e-9]) > abs(vertices[4e-9])
    # And this is where step_m earns its place in FocusEstimate: the SAME
    # twin, the same metric and the same fit give two different answers, and
    # the only thing that tells them apart is the step each was measured at.
    for step, estimate in estimates.items():
        assert estimate.step_m == pytest.approx(step)
        assert estimate.c1_m == pytest.approx(vertices[step])
        assert estimate.metric == "normalized_variance"
        assert estimate.curvature < 0.0  # a peak; a trough would be refused
    # The sigma is a PRECISION and does not cover the step dependence -- this
    # is the refutation of "within its own error bar", not an instance of it.
    # Measured 6.42 pm at +-2 nm and 4.70 pm at +-4 nm against a 70.8 pm
    # shift, i.e. ratios of 11.0 and 15.1; 4x is a lower bound 2.76x under
    # the smaller of the two.
    shift = abs(vertices[2e-9] - vertices[4e-9])
    for estimate in estimates.values():
        assert shift > 4.0 * estimate.sigma_m
