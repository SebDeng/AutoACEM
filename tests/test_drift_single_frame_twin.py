"""The single-frame estimator against the twin's own truth: bias, sigma, refusals.

The twin knows its drift exactly (``TwinNoiseConfig.drift_velocity_m_per_s``),
so every number here is an error against a known answer. Bounds carry at least
2x margin over what was measured (the envelope in DESIGN §3.17.1) unless
the comment beside them says otherwise.

Every twin in this file shares the two caches the wave kernel derives from a
structure, exactly as ``tests/test_measure_drift.py`` does and for the same
reason: an unshared twin spends seconds scanning its supercell before it can
hand over a frame, and this file wants three structures (the plain lattice,
one at 5 % vacancies, one under a contamination film) over a dozen twins. What
is NOT shared is the column — every test gets a twin at its construction
defaults, its own clock and its own seeded stream.

Cost: three wave S-matrix builds (the plain lattice, the vacancy-rich one and
the contaminated one) and about seventy frames — measured 25.5 s for the file
on an idle Apple M1, of which the three builds are all but two seconds. The
dwell-pair tests added frames rather than builds, which is why eight pairs
cost about a second.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.drift import (
    ScanCalibration,
    _apparent_order,
    _halves_velocity_gap,
    _phase_curvature,
    _reciprocal_peaks,
    drift_from_dwell_pair,
    drift_from_frame,
)
from autoacem.config import (
    ContaminationSpec,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.physics.wave.cache import SMatrixCache
from autoacem.physics.wave.structure import structure_hash

DRIFT_M_PER_S = (100e-12, -50e-12)
FIELD_M = 4e-9
#: The headline case: 512 x 512 at 16 us over a 4 nm field. Pixel
#: 7.8125 pm, T_line 8.192 ms, the frame 4.194 s, 12.7 HAADF counts/px.
SIZE_PX = 512
DWELL_S = 1.6e-5
LINE_PERIOD_S = DWELL_S * SIZE_PX
CONTAMINATION = ContaminationSpec(coverage=0.4, thickness_a=6.0, patch_a=20.0, seed=1)
#: A calibration declared at 1e-3, which is a 0.95 pm/s bias floor here.
CALIBRATION = ScanCalibration(sigma=((1e-3, 1e-3), (1e-3, 1e-3)), source="declared")
#: 1 % anisotropy and 0.5 % skew: the scan the estimator is not told about
#: (``TwinNoiseConfig.scan_distortion``).
DISTORTION = ((1.01, 0.005), (0.005, 1.0))
#: The truth in IMAGE axes, which is what this estimator reports and what a
#: beam-shift correction takes: ``M^-1 v`` = (+99.260, -50.496) pm/s.
IMAGE_TRUTH_M_PER_S = tuple(np.linalg.solve(np.asarray(DISTORTION), np.asarray(DRIFT_M_PER_S)))

Kernel = tuple[SMatrixCache, dict[str, Any]]


@pytest.fixture(scope="module")
def kernel(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Kernel]:
    """Both tiers of the wave caches, one signal stack per structure.

    Released here rather than per twin: each S-matrix is of order a gigabyte
    while it is resident, and a module that leaves a dozen behind runs the
    machine out of memory somewhere else entirely.
    """
    directory: Path = tmp_path_factory.mktemp("smatrix")
    cache = SMatrixCache(directory)
    stacks: dict[str, Any] = {}
    yield cache, stacks
    cache.clear_memory()
    stacks.clear()


def _twin(kernel: Kernel, **noise: object) -> TwinMicroscope:
    shared_cache, shared_stacks = kernel
    contamination = noise.pop("contamination", None)
    vacancy_fraction = float(noise.pop("vacancy_fraction", 0.005))  # type: ignore[arg-type]
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(8, 5),
            vacancy_fraction=vacancy_fraction,
            ht_v=80e3,
            aperture_rad=30e-3,
            probe_current_a=30e-12,
            camera_length_m=0.140,
            smatrix_interpolation=4,
            sample_contamination=contamination,  # type: ignore[arg-type]
            clock=TwinClockConfig(acquire_overhead_s=0.4),
            noise=TwinNoiseConfig(**noise),  # type: ignore[arg-type]
            time_scale=0.0,
        )
    )
    # Every knob this file sets is silently DROPPED by a typo — both models
    # take pydantic's default `extra="ignore"` — so each one is read back
    # from the twin that was actually built before anything is measured on it.
    assert twin._config.sample_contamination is contamination
    assert twin._config.vacancy_fraction == vacancy_fraction
    # ``is_off`` rather than ``drifts_the_sample``, because this file also
    # builds twins whose only noise is a raster knob: a distortion moves no
    # sample and a flyback moves no sample, and both still have to arrive.
    assert twin._config.noise.is_off == (not noise)
    assert twin._wave is not None, "these fixtures are all wave-optical"
    key = structure_hash(twin._sample.crystal)
    twin._smatrix_cache = shared_cache
    twin._wave._cache = shared_cache
    twin._wave._stacks = shared_stacks.setdefault(key, twin._wave._stacks)
    twin.set_defocus(0.0)
    twin.set_field_of_view(FIELD_M)
    return twin


def _frames(
    twin: TwinMicroscope,
    count: int,
    *,
    size_px: int = SIZE_PX,
    dwell_time_s: float = DWELL_S,
) -> tuple[list[np.ndarray], float, float]:
    """The frames, their pixel size, and the line period DERIVED from them.

    Every velocity in this file divides by that period, so a dwell that came
    back different from the one asked for — or a ``flyback_s`` reaching
    a default — would scale every number here by the same factor with nothing
    objecting. It is therefore read off the frame's own metadata and the
    frame's own width rather than written out beside the request, and the
    dwell is asserted to be the one that was asked for.
    """
    settings = ScanSettings(size_px=size_px, dwell_time_s=dwell_time_s)
    out, pixel, line_period_s = [], 0.0, 0.0
    for _ in range(count):
        (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
        data = frame.data.astype(np.float64)
        assert frame.metadata.dwell_time_s == dwell_time_s
        assert data.shape == (size_px, size_px)
        out.append(data)
        pixel = frame.metadata.pixel_size_m
        line_period_s = frame.metadata.dwell_time_s * data.shape[1] + twin._config.noise.flyback_s
    return out, pixel, line_period_s


def _reference_orders_at(
    kernel: Kernel, size_px: int, *, dwell_time_s: float = DWELL_S, **build: object
) -> tuple[tuple[tuple[float, float], ...], float, float]:
    """The reflections this field carries with the drift switched OFF.

    Ground truth for the tests, and NOT a route the shipped design offers: the
    design forbids a reference step that assumes a moment of small drift,
    which is exactly what this is. The shipped way to earn these is
    ``drift_from_dwell_pair``, and the test named
    ``..._the_pair_earns_the_reference_the_rest_of_this_file_cheats_for`` is
    what ties the two together.
    """
    twin = _twin(kernel, **build)
    (frame,), pixel, line_period_s = _frames(twin, 1, size_px=size_px, dwell_time_s=dwell_time_s)
    from autoacem.analysis.drift import _apparent_order, _reciprocal_peaks

    orders = tuple(_apparent_order(frame, pixel, g) for g in _reciprocal_peaks(frame, pixel))
    twin.close()
    return orders, pixel, line_period_s


def _reference_orders(
    kernel: Kernel, **build: object
) -> tuple[tuple[tuple[float, float], ...], float, float]:
    return _reference_orders_at(kernel, SIZE_PX, **build)


def test_one_frame_measures_the_drift_the_twin_knows_it_has(kernel: Kernel) -> None:
    """The headline: v to under a pm/s from ONE frame, against sixteen for 6 pm/s.

    Measured over four frames: v = (+99.895, -50.263) pm/s, bias
    (-0.105, -0.263), scatter (0.032, 0.076), the fit's own sigma
    (0.0848, 0.2410). The bounds below are 1 pm/s of bias and 0.3 pm/s of
    scatter, 3.8x and 3.9x the measurement.
    """
    orders, pixel, line_period_s = _reference_orders(kernel)
    # The period is derived from the frames themselves (`_frames`); this is
    # the one place it is checked against the cadence the file documents.
    assert line_period_s == pytest.approx(LINE_PERIOD_S)
    # The reference this field yields is one the row DFT can genuinely
    # separate, and by how much is a property of the FIELD rather than of the
    # sampling: the two orders' fast-axis components differ by 3.43 samples of
    # 1/nx — 12.7 lattice constants of MoS2 across the 4 nm field — against
    # the TWO samples `drift_from_frame` refuses below, so the whole file
    # rests on 1.7x of margin. A LOWER bound, so it sits under the
    # measurement (3.0 against 3.43) rather than over it.
    fast = sorted(abs(g[0] * pixel) for g in orders)
    assert (fast[1] - fast[0]) * SIZE_PX > 3.0

    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    frames, _, _ = _frames(twin, 4)
    twin.close()
    velocities = np.array(
        [
            drift_from_frame(
                frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders
            ).velocity_m_per_s
            for frame in frames
        ]
    )
    assert abs(velocities[:, 0].mean() - 100e-12) < 1e-12
    assert abs(velocities[:, 1].mean() + 50e-12) < 1e-12
    assert velocities[:, 0].std(ddof=1) < 0.3e-12
    assert velocities[:, 1].std(ddof=1) < 0.3e-12
    # And the sigma is a bound the answer clears by a lot on both axes, which
    # is what lets a correction be written on either: 1178 and 209 sigma.
    one = drift_from_frame(frames[0], pixel, line_period_s, calibration=CALIBRATION, orders=orders)
    assert abs(one.velocity_m_per_s[0]) > 3.0 * one.sigma_m_per_s[0]
    assert abs(one.velocity_m_per_s[1]) > 3.0 * one.sigma_m_per_s[1]
    # The sigma is a PRECISION and not a scatter, and here is the size of the
    # difference: it over-states the frame-to-frame scatter by 2.7x in x and
    # 3.2x in y, because the per-row residual is the sample's own structure
    # and that structure repeats identically from frame to frame. Both
    # directions are asserted — under-stating would be the dangerous one, and
    # the 10x upper bound carries 3.1x over the worse of the two.
    for axis in (0, 1):
        scatter = float(velocities[:, axis].std(ddof=1))
        assert one.sigma_m_per_s[axis] > scatter
        assert one.sigma_m_per_s[axis] < 10.0 * scatter
    assert one.bias_floor_m_per_s == pytest.approx(1e-3 * pixel / line_period_s)


@pytest.mark.parametrize(
    ("label", "build", "bias_bound_m_per_s"),
    [
        ("5 % vacancies", {"vacancy_fraction": 0.05}, 2e-12),
        ("a 6 A contamination film", {"contamination": CONTAMINATION}, 2e-12),
    ],
)
def test_what_changes_a_reflection_s_amplitude_does_not_move_its_phase_slope(
    label: str, build: dict, bias_bound_m_per_s: float, kernel: Kernel
) -> None:
    """Vacancies and a film change how bright a reflection is, not where it is.

    Measured bias against (+100, -50) pm/s: (-0.217, -0.728) with 5 %
    vacancies and (-0.103, -0.467) contaminated, with scatters of
    (0.070, 0.255) and (0.066, 0.085) over four frames. The bounds are 2 pm/s
    of bias and 0.6 pm/s of scatter, 2.7x and 2.4x the worst of them.

    The residuals are 0.108 to 0.110 rad with the vacancies and 0.104 to
    0.105 contaminated, against the 0.3 rad bar — 2.7x. It is the tightest
    margin in this design and that is why `frame_residual_max_rad` is a
    config field rather than a literal.

    Note what the film does NOT do: it is spread over the whole flake rather
    than banded across a strip of rows, so it never produces the dead band the
    weight-aware unwrap exists for. It dims every row a little, the answer is
    unmoved and the residual barely moves off a clean frame's 0.099; the
    synthetic notch of ``tests/test_drift_frame.py`` is what tests the band.
    """
    orders, pixel, line_period_s = _reference_orders(kernel, **build)
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, **build)
    frames, _, _ = _frames(twin, 4)
    twin.close()
    estimates = [
        drift_from_frame(frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders)
        for frame in frames
    ]
    velocities = np.array([e.velocity_m_per_s for e in estimates])
    assert abs(velocities[:, 0].mean() - 100e-12) < bias_bound_m_per_s
    assert abs(velocities[:, 1].mean() + 50e-12) < bias_bound_m_per_s
    # The scatter is asserted apart from the bias because they are different
    # failures: a bias is the reference being wrong and a scatter is the
    # picture being noisy, and only one of the two is fixed by more frames.
    assert velocities[:, 0].std(ddof=1) < 0.6e-12
    assert velocities[:, 1].std(ddof=1) < 0.6e-12
    assert max(e.residual_rms_rad for e in estimates) < 0.3


def test_a_settle_after_a_stage_move_is_read_from_one_frame(kernel: Kernel) -> None:
    """300 pm decaying over 2 s, from a single 4.2 s frame.

    Measured: tau 2.0298 s and |A| 305.22 pm, and the same frame fitted as a
    straight line leaves 0.382 rad of residual — above the bar — and reports
    +41.2 pm/s for a truth of +100. The bounds are 15 % on both, against 1.7 %
    and 1.5 % measured, so each carries 8.8x and 10x the error.
    """
    orders, pixel, line_period_s = _reference_orders(kernel)
    twin = _twin(
        kernel,
        drift_velocity_m_per_s=DRIFT_M_PER_S,
        drift_settle_amplitude_m=300e-12,
        drift_settle_time_s=2.0,
    )
    # `drifts_the_sample` is what `_twin` checks for every test in this file,
    # and it answers true on the velocity alone — so the two knobs this test
    # is actually about are read back here, where a typo would otherwise be
    # ignored in silence and leave a frame with no settle in it at all.
    assert twin._config.noise.drift_settle_amplitude_m == 300e-12
    assert twin._config.noise.drift_settle_time_s == 2.0
    _frames(twin, 1)  # spend some clock before the move
    twin.move_stage(StagePosition(x=1e-6, y=0.0))
    (frame,), _, _ = _frames(twin, 1)
    twin.close()

    fitted = drift_from_frame(
        frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders, fit_settle=True
    )
    assert fitted.settle is not None
    amplitude, tau = fitted.settle
    assert amplitude == pytest.approx(300e-12, rel=0.15)
    assert tau == pytest.approx(2.0, rel=0.15)
    with pytest.raises(ValueError, match="do not follow the model"):
        drift_from_frame(frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders)


def test_one_frame_gets_right_what_the_two_frame_series_gets_wrong_by_a_lattice(
    kernel: Kernel,
) -> None:
    """DESIGN §3.17's row 2, measured again by the other estimator.

    A clean lattice at a 100 us dwell is where the two-frame series fails: the
    sample walks 7.29 px between frames, more than half a lattice constant, and
    the series returns -54.3 +- 1.7 / -13.0 +- 1.7 pm/s — one translation out,
    with the wrong sign, confidently. The same fixture, ONE frame: measured
    (+100.21, -50.49) pm/s, bias (+0.21, -0.49), sigma (0.333, 0.929) — 301
    and 54 sigma, with a scatter of (0.142, 0.513) over the four. The bound
    below is 3 pm/s of bias, 6x the worst, and 1.5 pm/s of scatter, 2.9x.

    Note what changed and what did not: 128 px, the same field, the same
    estimator. What the frame route needs is a long LINE PERIOD, not many
    pixels — 12.8 ms here against 1.28 ms in the test below, and that alone
    moves it from unusable to 26 sigma.
    """
    orders, pixel, line_period_s = _reference_orders_at(kernel, 128, dwell_time_s=1e-4)
    assert line_period_s == pytest.approx(1e-4 * 128)
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    frames, _, _ = _frames(twin, 4, size_px=128, dwell_time_s=1e-4)
    twin.close()
    velocities = np.array(
        [
            drift_from_frame(
                frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders
            ).velocity_m_per_s
            for frame in frames
        ]
    )
    assert abs(velocities[:, 0].mean() - 100e-12) < 3e-12
    assert abs(velocities[:, 1].mean() + 50e-12) < 3e-12
    # Bias and scatter separately, because they are different failures.
    assert velocities[:, 0].std(ddof=1) < 1.5e-12
    assert velocities[:, 1].std(ddof=1) < 1.5e-12


def test_at_the_series_own_cadence_one_frame_is_worth_the_series_it_replaces(
    kernel: Kernel,
) -> None:
    """The series route's shipped cadence, where the frame route is weakest and still competitive.

    At 128 px / 10 us the line period is 1.28 ms and the whole frame shears by
    0.52 px, so this is a hundredth of the phase ramp the headline cadence
    writes. Eight frames measured a bias of (-0.65, -3.90) pm/s against a
    truth of (+100, -50) and a scatter of (6.06, 8.54) — against (0.032,
    0.076) at 512 px / 16 us, so the same estimator is two hundred times
    noisier here. What it is NOT is unusable: the two-frame series reports
    about 6 pm/s of sigma over SIXTEEN frames on this fixture, and this is one
    frame in 0.164 s.

    Every one of these eight frames reads 13 to 19 sigma in x and 3.3 to 5.0
    in y, so there is no refusal to assert and the property that
    survives is the one measured above: the bias and the scatter, each on its own. `auto` is decided
    from these numbers rather than from a significance gate.
    """
    orders, pixel_512, _ = _reference_orders(kernel)
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    frames, pixel, line_period_s = _frames(twin, 8, size_px=128, dwell_time_s=1e-5)
    twin.close()
    assert line_period_s == pytest.approx(1e-5 * 128)
    # The orders are earned at 512 px and used at 128: a reciprocal vector is
    # in 1/m and does not know the sampling. The pixel size does, and it is
    # the frame's own.
    assert pixel > 3.0 * pixel_512
    estimates = [
        drift_from_frame(frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders)
        for frame in frames
    ]
    velocities = np.array([e.velocity_m_per_s for e in estimates])
    sigmas = np.array([e.sigma_m_per_s for e in estimates])

    # The bias, over eight frames: (-0.65, -3.90) pm/s. The bound is 10 pm/s,
    # 2.6x the worse of them.
    assert abs(velocities[:, 0].mean() - 100e-12) < 10e-12
    assert abs(velocities[:, 1].mean() + 50e-12) < 10e-12
    # And the scatter, which is the number that says what this cadence costs:
    # (6.06, 8.54) pm/s. The upper bound is 20 pm/s, 2.3x the worse — one
    # frame here is no worse than the sixteen-frame series it replaces. The
    # lower bound is 1 pm/s and sits 6x UNDER the measurement on purpose: it
    # is what keeps this from silently becoming the headline cadence's 0.076
    # if the fixture ever changes underneath it.
    for axis in (0, 1):
        scatter = float(velocities[:, axis].std(ddof=1))
        assert scatter < 20e-12
        assert scatter > 1e-12
        # The reported sigma tracks that scatter rather than swamping it,
        # which is what an honest standard error means here: mean sigma
        # (6.34, 13.20) pm/s against the scatter, so 1.05x and 1.55x. The
        # band is a factor of four either way, 2.6x the worse departure.
        assert 0.25 < float(sigmas[:, axis].mean()) / scatter < 4.0


def test_a_scan_distortion_biases_one_frame_by_what_the_calibration_bounds(
    kernel: Kernel,
) -> None:
    """The confound, measured — and the same frame with the calibration declared.

    With the scan's 0.5 % skew ignored (an identity declared) the single frame
    reads (+95.20, -50.38) pm/s against an image-axes truth of
    (+99.26, -50.50) — 4.06 pm/s out in x, and ``sigma_C * pixel / T_line``
    for that skew is 4.77. With the right matrix declared the same frame reads
    (+99.22, -50.88), bias (-0.04, -0.39).
    """
    orders, pixel, line_period_s = _reference_orders(kernel)
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, scan_distortion=DISTORTION)
    # The knob is read back before anything is measured against it: a scan
    # this frame was not distorted by would make every number below a lie.
    assert twin._config.noise.distorts_the_raster
    (frame,), _, _ = _frames(twin, 1)
    twin.close()

    ignored = drift_from_frame(frame, pixel, line_period_s, calibration=CALIBRATION, orders=orders)
    declared = drift_from_frame(
        frame,
        pixel,
        line_period_s,
        calibration=ScanCalibration(
            matrix=DISTORTION, sigma=((1e-3, 1e-3), (1e-3, 1e-3)), source="declared"
        ),
        orders=orders,
    )
    # Ignoring the scan costs about what the floor for that skew would be:
    # 4.06 pm/s measured against 0.005 * pixel / T_line = 4.77, a ratio of
    # 0.85. What is asserted is a factor of two either side of that floor —
    # the upper bar carries 2.3x over the measurement and the lower one sits
    # 1.7x under it — because the claim is an order of magnitude and not a
    # coincidence. It is the whole reason `bias_floor_m_per_s` is reported.
    floor = 0.005 * pixel / line_period_s
    missed = abs(ignored.velocity_m_per_s[0] - IMAGE_TRUTH_M_PER_S[0])
    assert 0.5 * floor < missed < 2.0 * floor
    # Declared, the same frame lands within a pm/s of the image-axes truth:
    # measured (-0.04, -0.39) pm/s, so the bound carries 24x and 2.6x.
    assert abs(declared.velocity_m_per_s[0] - IMAGE_TRUTH_M_PER_S[0]) < 1e-12
    assert abs(declared.velocity_m_per_s[1] - IMAGE_TRUTH_M_PER_S[1]) < 1e-12


def test_the_dwell_pair_recovers_the_velocity_under_a_scan_it_was_not_told_about(
    kernel: Kernel,
) -> None:
    """Eight pairs, nothing declared, a distorted scan: bias, scatter and sigma.

    Mean over eight pairs (+99.265, -50.385) pm/s against an image-axes truth
    of (+99.260, -50.496): a bias of (+0.005, +0.112), so the 1 pm/s bound
    carries 200x and 8.9x. The scatter is (0.095, 0.193) against a bound of
    0.5 pm/s, 2.6x on the worse axis.

    Bias and scatter are asserted apart because they are different failures,
    and the sigma is asserted against the scatter because it is a promise
    about one: mean sigma (0.170, 0.485) pm/s, so it over-states the
    frame-to-frame scatter by 1.79x and 2.52x — the same over-statement, and
    for the same reason, as the single-frame route's 2.7x and 3.2x at the top
    of this file. The per-row residual is the sample's own structure and that
    structure repeats from frame to frame. The band asserted is a factor of
    ten above the scatter, 4.0x over the worse of the two, and a lower bound
    at the scatter itself, which is the direction that would be dangerous.

    That sigma carries the extrapolation's lever arm (1.886x at this ratio);
    its coverage is measured in ``tests/test_drift_frame.py``, where 300 draws
    at each of two ratios put the truth inside the 1-sigma interval 0.67 to
    0.72 of the time.

    And on the twin rather than in prose: the same pair given the SPECIMEN's
    own lattice returns ((1.00997, 0.00514), (0.00531, 1.00036)) for a scan of
    ((1.01, 0.005), (0.005, 1.00)) — 3.6e-4 out, against a bound of 1e-3.
    """
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, scan_distortion=DISTORTION)
    assert twin._config.noise.distorts_the_raster
    longs, pixel, long_period_s = _frames(twin, 8)
    shorts, _, short_period_s = _frames(twin, 8, dwell_time_s=DWELL_S / 4.0)
    twin.close()
    assert short_period_s == pytest.approx(long_period_s / 4.0)

    estimates = [
        drift_from_dwell_pair(a, b, pixel, long_period_s, short_period_s)
        for a, b in zip(longs, shorts, strict=True)
    ]
    velocities = np.array([e.velocity_m_per_s for e in estimates])
    sigmas = np.array([e.sigma_m_per_s for e in estimates])
    floors = np.array([e.bias_floor_m_per_s for e in estimates])
    assert estimates[0].frames == 2
    assert estimates[0].calibration.source == "not measured (no declared lattice)"
    # The bias: (+0.005, +0.112) pm/s, so 200x and 8.9x.
    assert abs(velocities[:, 0].mean() - IMAGE_TRUTH_M_PER_S[0]) < 1e-12
    assert abs(velocities[:, 1].mean() - IMAGE_TRUTH_M_PER_S[1]) < 1e-12
    for axis in (0, 1):
        scatter = float(velocities[:, axis].std(ddof=1))
        # (0.095, 0.193) pm/s: the upper bound carries 2.6x on the worse axis,
        # and the lower one sits 4.7x under the smaller so a fixture that
        # stopped scattering at all could not pass in silence.
        assert 0.02e-12 < scatter < 0.5e-12
        # And the sigma against that scatter, which is what a standard error
        # has to be measured against: 1.79x and 2.52x, so the upper bar
        # carries 4.0x. The lower bar is 0.5x rather than 1.0x on purpose —
        # a PERFECTLY calibrated sigma equals the scatter and must pass, and
        # on twelve pairs of this same fixture the x axis reads 1.19x — while
        # still catching a sigma that is half of what it should be.
        assert 0.5 * scatter < float(sigmas[:, axis].mean()) < 10.0 * scatter
    # The floor it prices itself with, through the same lever the sigma takes:
    # 0.088 to 0.467 pm/s over the eight, so the upper bound carries 2.1x. The
    # lower one keeps a floor of exactly zero — a calibration nobody measured —
    # from passing as a measurement.
    assert 0.0 < floors.min()
    assert floors.max() < 1e-12
    # And what that floor is NOT: a bound on the total error. Over these eight
    # pairs |err| / floor runs 0.25 to 2.82, so the floor lands inside the
    # spread rather than above it — the calibration's own price is not the
    # statistics, which is what the sigma is for. Both bars sit 2x from the
    # measurement, on the side that keeps the claim honest.
    errors = np.hypot(*(velocities - np.asarray(IMAGE_TRUTH_M_PER_S)).T)
    assert (errors / floors).min() < 0.5
    assert (errors / floors).max() > 1.5

    # On the twin rather than in prose:
    # the same pair, given the SPECIMEN's own lattice, returns the scan matrix.
    specimen, _, _ = _reference_orders(kernel)
    measured = drift_from_dwell_pair(
        longs[0], shorts[0], pixel, long_period_s, short_period_s, orders=specimen
    ).calibration
    assert measured.source == "measured (dwell pair)"
    # 3.6e-4 measured, so this bound carries 2.7x.
    assert np.abs(np.asarray(measured.matrix) - np.asarray(DISTORTION)).max() < 1e-3


def test_the_dwell_pair_refuses_a_column_that_is_still_settling(kernel: Kernel) -> None:
    """The pair's T -> 0 line cannot be drawn through a settle, and it now says so.

    The reference is ``h = (T_b u_a - T_a u_b) / (T_b - T_a)``, a two-point
    line, so it assumes each frame's shear is LINEAR in the line period. A
    settle is curvature; the two frames carry different amounts of it; the
    earned reference is therefore wrong, and it is wrong in the one place
    nothing else on the route looks — ``max_field_mismatch`` compares the two
    frames' FAST components, which are wrong together, and the residual gate
    prices the fit rather than the reference.

    **Two tells, because one of them has a blind spot.** The curvature of the
    phase within a frame is sharp when the settle is fast against the 4.194 s
    frame and goes quiet when it is slow: at ``A = 80 pm`` it reads 124.0 at
    ``tau = 2 s`` and **8.39 at tau = 5 s**, under its own 10.0 bar, on a pair
    that is 60 sigma wrong. So the first tell is the velocity GAP between the
    long frame's two halves — a velocity change in m/s, which is the quantity
    that corrupts the extrapolation rather than a measure of how well a
    quadratic can be seen. It reads 10.00 on that same pair against a bar of
    3.0, and 0.49 on the same column not settling.

    Both counterfactuals are measured here rather than recorded in prose,
    because the bars are keywords: lifted, the pair answers and the answer is
    the failure this refuses.
    """
    steady = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    (steady_long,), pixel, long_period_s = _frames(steady, 1)
    (steady_short,), _, short_period_s = _frames(steady, 1, dwell_time_s=DWELL_S / 4.0)
    steady.close()

    # The gentle settle: tau longer than the frame, where the curvature tell
    # is blind. 5 % vacancies, which is `tests/test_measure_drift.py`'s own
    # fixture and the one the recipe reaches this through.
    gentle = _twin(
        kernel,
        drift_velocity_m_per_s=DRIFT_M_PER_S,
        drift_settle_amplitude_m=80e-12,
        drift_settle_time_s=5.0,
        vacancy_fraction=0.05,
    )
    assert gentle._config.noise.drift_settle_amplitude_m == 80e-12
    assert gentle._config.noise.drift_settle_time_s == 5.0
    gentle.move_stage(StagePosition(x=1e-6, y=0.0))
    (gentle_long,), gentle_pixel, gentle_long_s = _frames(gentle, 1)
    (gentle_short,), _, gentle_short_s = _frames(gentle, 1, dwell_time_s=DWELL_S / 4.0)
    gentle.close()

    # The fast settle, where both tells fire.
    fast = _twin(
        kernel,
        drift_velocity_m_per_s=DRIFT_M_PER_S,
        drift_settle_amplitude_m=600e-12,
        drift_settle_time_s=2.0,
    )
    assert fast._config.noise.drift_settle_amplitude_m == 600e-12
    fast.move_stage(StagePosition(x=1e-6, y=0.0))
    (fast_long,), _, fast_long_s = _frames(fast, 1)
    (fast_short,), _, fast_short_s = _frames(fast, 1, dwell_time_s=DWELL_S / 4.0)
    fast.close()

    def _tells(frame: np.ndarray, pixel_size_m: float, period_s: float) -> tuple[float, float]:
        seeds = tuple(
            _apparent_order(frame, pixel_size_m, g)
            for g in _reciprocal_peaks(frame, pixel_size_m)
        )
        gap, _ = _halves_velocity_gap(frame, pixel_size_m, period_s, seeds)
        return gap, max(_phase_curvature(frame, pixel_size_m, u) for u in seeds)

    steady_gap, steady_curvature = _tells(steady_long, pixel, long_period_s)
    gentle_gap, gentle_curvature = _tells(gentle_long, gentle_pixel, gentle_long_s)
    fast_gap, fast_curvature = _tells(fast_long, pixel, fast_long_s)

    # The blind spot, asserted rather than described: at tau = 5 s the
    # curvature tell would have passed this pair (8.39 against its 10.0 bar)
    # and the velocity gap catches it (10.00 against 3.0).
    assert gentle_curvature < 10.0
    assert gentle_gap > 3.0
    # 0.49 and 0.41 on the same column at a constant velocity, so the 1.5 bound
    # carries 3.1x and 3.7x and both bars sit further above it again.
    assert steady_gap < 1.5
    assert steady_curvature < 1.5
    # 65.5 and 124.0 measured on the fast settle: lower bounds, 3.3x and 6.2x
    # under, because what is claimed is that both tells see it and not by how
    # much.
    assert fast_gap > 20.0
    assert fast_curvature > 20.0

    # The refusals themselves, in the order they are reached.
    with pytest.raises(ValueError, match="cannot fit a settle"):
        drift_from_dwell_pair(
            gentle_long,
            gentle_short,
            gentle_pixel,
            gentle_long_s,
            gentle_short_s,
            fit_settle=True,
        )
    for pair in (
        (gentle_long, gentle_short, gentle_pixel, gentle_long_s, gentle_short_s),
        (fast_long, fast_short, pixel, fast_long_s, fast_short_s),
    ):
        with pytest.raises(ValueError, match="not moving at one velocity"):
            drift_from_dwell_pair(*pair)
    # And the curvature tell alone, on the settle it CAN see, with the
    # velocity gap lifted so the second net is tested rather than shadowed.
    with pytest.raises(ValueError, match="still settling"):
        drift_from_dwell_pair(
            fast_long,
            fast_short,
            pixel,
            fast_long_s,
            fast_short_s,
            settle_velocity_sigma=1e9,
        )

    # And what the refusal is protecting the caller from, measured with the
    # bars lifted: (+87.48, -49.79) pm/s for a truth of (+100, -50) at a sigma
    # of 0.207 — 60 sigma — behind a 0.114 rad residual the 0.300 gate passes.
    would_have = drift_from_dwell_pair(
        gentle_long,
        gentle_short,
        gentle_pixel,
        gentle_long_s,
        gentle_short_s,
        settle_velocity_sigma=1e9,
        settle_curvature_sigma=1e9,
    )
    assert would_have.residual_rms_rad < 0.3  # 0.114: the gate never sees it
    error = abs(would_have.velocity_m_per_s[0] - DRIFT_M_PER_S[0])
    # 12.5 pm/s measured; a lower bound, 1.7x under, because the claim is that
    # the answer is badly wrong and not that it is wrong by any exact amount.
    assert error > 7e-12
    assert error > 10.0 * would_have.sigma_m_per_s[0]

    # The pair that is NOT settling still answers, which is the half a refusal
    # alone would not prove: (+99.79, -50.33) pm/s measured, and the bound is
    # 5 pm/s, 15x that error.
    steady_pair = drift_from_dwell_pair(
        steady_long, steady_short, pixel, long_period_s, short_period_s
    )
    assert abs(steady_pair.velocity_m_per_s[0] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(steady_pair.velocity_m_per_s[1] - DRIFT_M_PER_S[1]) < 5e-12

    # And the route the refusal sends the operator to reads the same frames
    # right: one frame, its own curvature, against a declared reference.
    # Measured (+101.63, -50.50) pm/s on the fast settle and a 610.3 pm settle
    # over 2.030 s; the bound below is 5 pm/s.
    orders, _, _ = _reference_orders(kernel)
    fitted = drift_from_frame(
        fast_long, pixel, fast_long_s, calibration=CALIBRATION, orders=orders, fit_settle=True
    )
    assert abs(fitted.velocity_m_per_s[0] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(fitted.velocity_m_per_s[1] - DRIFT_M_PER_S[1]) < 5e-12
    assert fitted.settle is not None
    assert fitted.settle[1] == pytest.approx(2.0, rel=0.15)


def test_the_pair_earns_the_reference_the_rest_of_this_file_cheats_for(
    kernel: Kernel,
) -> None:
    """The one test that ties the shipped route to the drift-free ground truth.

    Every other test here takes its `orders` from a drift-free frame, which is
    exactly the moment of small drift a design may not assume. The pair
    earns the same reference without one: measured agreement 1.0e-5 and 3.1e-6 cycles/px, which is 0.036 % and 0.011 % of
    |h| against the 0.1 % asserted — 2.8x and 9.1x.
    """
    still_orders, pixel, _ = _reference_orders(kernel, scan_distortion=DISTORTION)
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, scan_distortion=DISTORTION)
    assert twin._config.noise.distorts_the_raster
    (long_frame,), _, long_period_s = _frames(twin, 1)
    (short_frame,), _, short_period_s = _frames(twin, 1, dwell_time_s=DWELL_S / 4.0)
    twin.close()

    earned = drift_from_dwell_pair(
        long_frame, short_frame, pixel, long_period_s, short_period_s
    ).reference_orders_inv_m
    # Against +-g: a picture carries every reflection with both signs, and
    # which of the two a peak search lands on is not what is being measured.
    signed = [np.asarray(g) * sign for g in still_orders for sign in (1.0, -1.0)]
    for order in earned:
        best = min(float(np.hypot(*(np.asarray(order) - g))) for g in signed)
        # 0.1 % of |h|, against 0.036 % and 0.011 % measured.
        assert best < 0.001 * float(np.hypot(*order))


def test_a_flyback_scales_the_answer_and_two_frame_widths_recover_it(kernel: Kernel) -> None:
    """Measuring an undeclared flyback, run on the twin so the recipe is known to work.

    A flyback the estimate does not know about inflates the velocity by
    ``(W*dwell + F) / (W*dwell)``: measured 1.2491x at 256 columns and 1.1225x
    at 512 for a 1 ms flyback, against 1.2441 and 1.1221 predicted — 0.40 %
    and 0.04 % out, against the 2 % asserted, so 5.1x and 47x. The intercept
    of the two recovers F = 1.040 ms against a truth of 1.000, 4.0 % high
    against the 10 % asserted, and the corrected speed is 111.4 pm/s against
    111.8.
    """
    flyback_s = 1e-3
    speeds = {}
    for width in (256, 512):
        orders, pixel, _ = _reference_orders_at(kernel, width)
        twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, flyback_s=flyback_s)
        assert twin._config.noise.delays_the_line
        (frame,), _, true_period_s = _frames(twin, 1, size_px=width, dwell_time_s=DWELL_S)
        twin.close()
        assert true_period_s == pytest.approx(DWELL_S * width + flyback_s)
        # Told the naive line period -- flyback_s = 0.0, which is what
        # DriftMeasureConfig ships and what each site has to fill.
        speeds[width] = drift_from_frame(
            frame, pixel, DWELL_S * width, calibration=CALIBRATION, orders=orders
        ).speed_m_per_s
    truth = float(np.hypot(*DRIFT_M_PER_S))
    assert speeds[256] / truth == pytest.approx(
        (256 * DWELL_S + flyback_s) / (256 * DWELL_S), rel=0.02
    )
    assert speeds[512] / truth == pytest.approx(
        (512 * DWELL_S + flyback_s) / (512 * DWELL_S), rel=0.02
    )
    ratio = speeds[256] / speeds[512]
    recovered = DWELL_S * 256 * 512 * (ratio - 1.0) / (512 - ratio * 256)
    assert recovered == pytest.approx(flyback_s, rel=0.10)  # measured 4.0 % high, so 2.5x


def test_the_pair_s_sigma_reads_the_period_ratio_and_its_floor_takes_the_same_lever(
    kernel: Kernel,
) -> None:
    """One frame a, two frame bs: what changes between the ends of the range.

    The fit runs on the SAME long frame at both ratios, so the only thing that
    can move its sigma is the extrapolation's lever — which is what makes this
    comparison sharp rather than statistical. Measured 0.478 pm/s in y at a
    ratio of 4 and 1.796 at 1.25, a ratio of 3.7541 against the 3.7500 that
    ``sqrt(2) r / (r - 1)`` predicts between those two ratios: 0.11 % apart,
    so the 2 % tolerance carries 18x.

    The floor moves with the same lever and with the pair's own consistency,
    which is a noisy statistic: 0.403 and 0.222 pm/s here. What is asserted
    about it is only that it is positive and small at both ends, because which
    of the two is larger is the consistency's draw and not a property.
    """
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S, scan_distortion=DISTORTION)
    assert twin._config.noise.distorts_the_raster
    (long_frame,), pixel, long_period_s = _frames(twin, 1)
    (wide,), _, wide_period_s = _frames(twin, 1, dwell_time_s=DWELL_S / 4.0)
    (close_,), _, close_period_s = _frames(twin, 1, dwell_time_s=DWELL_S / 1.25)
    twin.close()

    ends = {
        ratio: drift_from_dwell_pair(long_frame, frame, pixel, long_period_s, period)
        for ratio, frame, period in ((4.0, wide, wide_period_s), (1.25, close_, close_period_s))
    }
    for estimate in ends.values():
        # 0.403 and 0.222 pm/s against a 1 pm/s bar, 2.5x and 4.5x.
        assert 0.0 < estimate.bias_floor_m_per_s < 1e-12
    lever = (np.sqrt(2.0) * 1.25 / 0.25) / (np.sqrt(2.0) * 4.0 / 3.0)
    assert ends[1.25].sigma_m_per_s[1] / ends[4.0].sigma_m_per_s[1] == pytest.approx(
        lever, rel=0.02
    )


def test_the_pair_s_floor_bounds_a_calibration_error_through_the_same_lever(
    kernel: Kernel,
) -> None:
    """The one construction where the error is ENTIRELY the calibration's.

    Frame b taken at a field 0.2 % smaller is a pure scale error between the
    two frames, and 0.2 % is the largest mismatch ``max_field_mismatch``
    admits (measured consistency 1.9e-3 against the 4e-3 bar), so the pair
    answers and everything it is wrong by is the calibration. That is what
    ``bias_floor_m_per_s`` claims to bound, and it only does with the
    extrapolation's lever on it: the velocity misses by 0.78 of the levered
    floor at a period ratio of 4 and 0.87 at 1.25, and by 1.47 and 6.15 of the
    unlevered one.

    The margin on the levered side is 1.29x and 1.15x, and it is thin on
    purpose: the assertion IS the contract (the floor bounds this error)
    rather than a threshold with slack, so widening it to the file's usual 2x
    would stop testing the claim. The unlevered lower bounds beside it are
    what fail if the lever is ever taken back off.
    """
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    (long_frame,), pixel, long_period_s = _frames(twin, 1)
    for ratio, unlevered_bound in ((4.0, 1.2), (1.25, 3.0)):
        twin.set_field_of_view(FIELD_M / 1.002)
        (mismatched,) = twin.acquire_stem_frames(
            ScanSettings(size_px=SIZE_PX, dwell_time_s=DWELL_S / ratio), ["HAADF"]
        )
        twin.set_field_of_view(FIELD_M)
        # The knob is the field of view and it is read back from the frame.
        assert pixel / mismatched.metadata.pixel_size_m == pytest.approx(1.002)

        estimate = drift_from_dwell_pair(
            long_frame,
            mismatched.data.astype(np.float64),
            pixel,
            long_period_s,
            long_period_s / ratio,
        )
        # It passes the same-field bar: 1.9e-3 against 4e-3, so this is the
        # error the pair REPORTS on rather than one it refuses.
        assert estimate.calibration.worst_sigma < 4e-3
        error = float(
            np.hypot(*(np.asarray(estimate.velocity_m_per_s) - np.asarray(DRIFT_M_PER_S)))
        )
        # 2.65 pm/s at ratio 4 and 10.99 at 1.25, against floors of 3.41 and
        # 12.63: the floor bounds them, by 1.29x and 1.15x.
        assert error < estimate.bias_floor_m_per_s
        # And without the lever it would not: 1.47x and 6.15x over the
        # unlevered floor, against these lower bounds of 1.2x and 3.0x.
        lever = np.sqrt(2.0) * ratio / (ratio - 1.0)
        assert error > unlevered_bound * estimate.bias_floor_m_per_s / lever
    twin.close()


def test_a_frame_at_another_magnification_is_not_the_same_field_and_is_refused(
    kernel: Kernel,
) -> None:
    """Everything else in this route runs on frame a; this is what looks at frame b.

    A magnification change between the two frames is otherwise a confident
    answer with a clean residual, because the extrapolation has no way to know
    that ``u_b`` was measured on a different field: measured (+101.30, -63.46)
    pm/s for a truth of (+100, -50), 13.5 pm/s out in y at a residual of
    0.105 rad and a sigma of 0.48 — 28 sigma wrong.

    What sees it is the fast-axis consistency the floor is already priced on,
    because a magnification scales a reflection's fast component and drift
    cannot: 9.8e-3 with the second frame's field 1 % smaller, against 2.9e-4
    for the same pair at the same field. The bar is 4e-3 — 3.1x over the
    worst legitimate reading measured anywhere (1.3e-3, at 128 px / 10 us) and
    2.4x under this one.
    """
    twin = _twin(kernel, drift_velocity_m_per_s=DRIFT_M_PER_S)
    (long_frame,), pixel, long_period_s = _frames(twin, 1)
    (same_field,), _, short_period_s = _frames(twin, 1, dwell_time_s=DWELL_S / 4.0)
    # The control: the same field answers, and prices itself at 2.9e-4.
    control = drift_from_dwell_pair(long_frame, same_field, pixel, long_period_s, short_period_s)
    assert control.calibration.worst_sigma < 4e-3  # 2.9e-4 measured, 14x
    assert abs(control.velocity_m_per_s[0] - DRIFT_M_PER_S[0]) < 1e-12

    twin.set_field_of_view(FIELD_M / 1.01)
    (magnified,) = twin.acquire_stem_frames(
        ScanSettings(size_px=SIZE_PX, dwell_time_s=DWELL_S / 4.0), ["HAADF"]
    )
    twin.close()
    # The knob this test turns is the field of view, and it is read back from
    # the frame that came out before anything is asserted about it.
    assert pixel / magnified.metadata.pixel_size_m == pytest.approx(1.01)

    with pytest.raises(ValueError, match="do not carry the same field"):
        drift_from_dwell_pair(
            long_frame,
            magnified.data.astype(np.float64),
            pixel,
            long_period_s,
            short_period_s,
        )
    # And what the refusal is worth: told to allow it, the same pair answers
    # 13.5 pm/s wrong in y with a residual the model gate never sees.
    allowed = drift_from_dwell_pair(
        long_frame,
        magnified.data.astype(np.float64),
        pixel,
        long_period_s,
        short_period_s,
        max_field_mismatch=1.0,
    )
    assert abs(allowed.velocity_m_per_s[1] - DRIFT_M_PER_S[1]) > 10e-12
    assert allowed.residual_rms_rad < 0.3  # 0.105: the gate never fires
