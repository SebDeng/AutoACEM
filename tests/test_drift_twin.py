"""The estimator against the twin's own truth: bias, scatter, and the alias.

Nothing here is assumed. The twin knows its drift exactly
(``TwinNoiseConfig.drift_velocity_m_per_s``), so every number below is an
error against a known answer, and almost every bound on an error carries at
least twice the margin over what was measured — the envelope table in
DESIGN §3.17.

Four bounds do not, and they are named here rather than left to be found.
The alias row's two distance bounds are 0.5 px on the mean (1.47x
the measured 0.340) and 2.0 px per pair (1.87x the measured 1.069). Row 5's
velocity is held inside 5 sigma against a measured 3.50, because that 3.5 is
a real per-pair bias rather than scatter and no error model absorbs it. Row
3's sigma bound of 10 pm/s stands against a measured 6.0 (1.67x). And
the readings that are pinned rather than bounded — the lattice constant and
its contrast in focus, a/2 past the depth of focus — are pins on a
deterministic fixture (seed 42 at ``time_scale = 0``), not margins.

Cost: five wave-optical S-matrix builds and one change of defocus, 42 s for
the file on an Apple M1. Every frame at a fixed focus is ~2 ms after the
build, so the frames themselves are free and the bill is the physics; the
slowest single test is the 11.3 s one that also refocuses.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.drift import (
    ShiftEstimate,
    _repeat_contrast,
    accumulate,
    estimate_shift,
    fit_drift,
    lattice_ambiguity,
    lattice_periods,
)
from autoacem.config import (
    ContaminationSpec,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.instrument.types import ScanSettings

#: The truth every test in this file measures against.
DRIFT_M_PER_S = (100e-12, -50e-12)
FIELD_M = 4e-9
FRAMES = 16
#: The contaminated fixture, and the band that answers on it: keep
#: everything coarser than 6.3 A, i.e. suppress the lattice and register on
#: the film instead.
CONTAMINATION = ContaminationSpec(coverage=0.4, thickness_a=6.0, patch_a=20.0, seed=1)
KEEP_COARSER_THAN_M = 6.3e-10


def _twin(
    *, vacancy_fraction: float = 0.005, contamination: ContaminationSpec | None = None
) -> TwinMicroscope:
    """The wave twin of ``configs/twin-mos2-wave.yaml``, drifting and nothing else."""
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
            sample_contamination=contamination,
            clock=TwinClockConfig(acquire_overhead_s=0.4),
            noise=TwinNoiseConfig(drift_velocity_m_per_s=DRIFT_M_PER_S),
            time_scale=0.0,
        )
    )
    twin.set_defocus(0.0)
    twin.set_field_of_view(FIELD_M)
    return twin


def _series(
    twin: TwinMicroscope, *, dwell_time_s: float, frames: int = FRAMES
) -> tuple[list[np.ndarray], list[float], float]:
    """``frames`` HAADF frames, their virtual instrument times, and the pixel.

    The times come from the twin's own clock (``extra["twin_time_s"]``): at
    ``time_scale = 0`` the wall clock says a 0.56 s frame took 2 ms, and a
    velocity fitted against that is off by a factor of 280.
    """
    settings = ScanSettings(size_px=128, dwell_time_s=dwell_time_s)
    images: list[np.ndarray] = []
    times: list[float] = []
    pixel_size_m = 0.0
    for _ in range(frames):
        (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
        images.append(frame.data.astype(np.float64))
        times.append(float(frame.metadata.extra["twin_time_s"]))
        pixel_size_m = frame.metadata.pixel_size_m
    return images, times, pixel_size_m


def _shortest_period_m(frame: np.ndarray, pixel_size_m: float) -> float:
    periods = lattice_periods(frame, pixel_size_m)
    assert periods, "the twin's MoS2 frame has to look periodic"
    return min(float(np.hypot(*period)) for period in periods)


def _pairwise(
    images: list[np.ndarray],
    times: list[float],
    pixel_size_m: float,
    *,
    radius_m: float,
    keep_periods_m: tuple[float | None, float | None] | None = None,
):
    """Every consecutive pair, and the error of each against the known drift."""
    estimates = [
        estimate_shift(
            images[i - 1],
            images[i],
            pixel_size_m,
            search_radius_m=radius_m,
            keep_periods_m=keep_periods_m,
        )
        for i in range(1, len(images))
    ]
    errors = np.array(
        [
            [
                estimates[i - 1].dx_m - DRIFT_M_PER_S[0] * (times[i] - times[i - 1]),
                estimates[i - 1].dy_m - DRIFT_M_PER_S[1] * (times[i] - times[i - 1]),
            ]
            for i in range(1, len(images))
        ]
    )
    return estimates, errors / pixel_size_m


def _fit(estimates, times: list[float], **kwargs):
    """Fit a pairwise series the way :func:`plans.steps.drift_series` does.

    The reference frame is a point of the series: zero displacement at its own
    time. ``errors="accumulated"`` differences the design, so a chain handed
    over without it spends the first of the fifteen intervals the series paid
    for — and this file measures DESIGN §3.17's envelope, which is the
    envelope of the shipped step, so it fits what the step fits.
    """
    walked = accumulate(estimates)
    reference = ShiftEstimate(
        dx_m=0.0,
        dy_m=0.0,
        confidence=float("inf"),
        ambiguity_m=estimates[0].ambiguity_m,
        search_radius_m=None,
        lattice_confirmed=estimates[0].lattice_confirmed,
    )
    return fit_drift((reference, *walked), [t - times[0] for t in times], **kwargs)


def _nearest_translation_px(
    ambiguity: tuple[tuple[float, float], ...],
    error_px: np.ndarray,
    pixel_size_m: float,
) -> float:
    """How far an error sits from the nearest translation the frame allows.

    Zero, each reported translation and its negative, and the sums and
    differences of any two: the lattice points a single answer can be out by.
    """
    translations = [(0.0, 0.0)]
    for period in ambiguity:
        for sign in (1.0, -1.0):
            translations.append((sign * period[0], sign * period[1]))
    for first in ambiguity:
        for second in ambiguity:
            translations.append((first[0] - second[0], first[1] - second[1]))
            translations.append((first[0] + second[0], first[1] + second[1]))
    return min(
        float(np.hypot(error_px[0] - t[0] / pixel_size_m, error_px[1] - t[1] / pixel_size_m))
        for t in translations
    )


# -- what works ---------------------------------------------------------------


def test_vacancies_at_ten_microseconds_measure_the_drift_through_a_narrow_window() -> None:
    """Row 3 of DESIGN §3.17: an aperiodic landmark is all it takes.

    Measured: bias (+0.066, +0.035) px, RMS (0.404, 0.320) px, fitted
    (+103.6 +- 6.0, -48.0 +- 4.8) pm/s against a truth of (+100, -50).
    Bounds are 0.3 px of bias (4.5x), 1.0 px of RMS (2.5x) and 25 pm/s of
    velocity error (6.9x the worst component measured).

    The fit is told ``errors="accumulated"`` because that is what
    :func:`accumulate` builds, and the difference is the error bar rather
    than the answer: undeclared the same series reads (+106.3 +- 1.4,
    -45.9 +- 1.4), which is 4.5 and 3.0 sigma from a truth the twin knows.
    Declared, it is 0.61 and 0.41 sigma out — so this row can assert a
    3 sigma criterion, and does.
    """
    twin = _twin(vacancy_fraction=0.05)
    images, times, pixel_size_m = _series(twin, dwell_time_s=1e-5)

    # In focus the frame reads its own lattice, and that reading is what the
    # window below is built from. Measured 10.084 and 10.103 px against the
    # 10.11 px a = 3.16 A occupies at 4 nm over 128, confirmed at contrasts of
    # 1.048 and 1.040 — 1.8x the 0.5 bar, and the bound below keeps 16 % under
    # the measurement so a cross-CPU FFT has room.
    periods = lattice_periods(images[0], pixel_size_m)
    assert len(periods) == 2
    for period in periods:
        assert float(np.hypot(*period)) / pixel_size_m == pytest.approx(10.11, rel=0.02)
        contrast = _repeat_contrast(images[0], period[0] / pixel_size_m, period[1] / pixel_size_m)
        assert contrast > 0.9  # measured 1.048 and 1.040, and the bar it clears is 0.5

    shortest = min(float(np.hypot(*period)) for period in periods)
    # The window is 0.49 of the frame's OWN measured translation, never of a
    # nominal lattice constant: at 100 us the measured one is 2.7 % shorter.
    estimates, errors = _pairwise(images, times, pixel_size_m, radius_m=0.49 * shortest)

    assert abs(errors[:, 0].mean()) < 0.3
    assert abs(errors[:, 1].mean()) < 0.3
    assert errors[:, 0].std() < 1.0
    assert errors[:, 1].std() < 1.0

    fit = _fit(estimates, times, errors="accumulated")
    assert abs(fit.vx_m_per_s - DRIFT_M_PER_S[0]) < 25e-12  # measured 3.6 pm/s
    assert abs(fit.vy_m_per_s - DRIFT_M_PER_S[1]) < 25e-12  # measured 2.0 pm/s
    assert 0.0 < fit.vx_sigma_m_per_s < 1e-11  # measured 6.0 pm/s
    # The spec's criterion, where it holds: the truth is inside 3 sigma.
    assert abs(fit.vx_m_per_s - DRIFT_M_PER_S[0]) < 3.0 * fit.vx_sigma_m_per_s  # 0.61 sigma
    assert abs(fit.vy_m_per_s - DRIFT_M_PER_S[1]) < 3.0 * fit.vy_sigma_m_per_s  # 0.41 sigma
    # One point per frame acquired: the reference frame at zero displacement
    # plus its fifteen pairs, spanning every interval the series paid for.
    assert fit.frames == FRAMES
    assert fit.span_s == pytest.approx((FRAMES - 1) * 0.5638, rel=0.01)


def test_the_low_pass_band_on_the_spectrum_answers_through_a_wide_window() -> None:
    """Row 5, the largest single win: suppress the lattice and the film answers.

    Measured on the contaminated fixture at 100 us through a +-3 a window:
    bias (-0.254, +0.021) px, RMS (0.271, 0.149) px, fitted
    (+96.1 +- 1.11, -49.7 +- 0.61) pm/s with the accumulated error model
    declared. Bounds are 0.6 px of bias (2.4x), 0.6 px of RMS (2.2x) and
    10 pm/s of velocity error (2.6x).

    And this row does NOT get the 3 sigma criterion, which is the honest half
    of it. The 3.9 pm/s the velocity is out by is 3.5 sigma, and it is not a
    covariance model that is missing: the per-pair bias of -0.254 px is a
    real, systematic error — the band leaves the film's own structure to
    register on, and that structure is not perfectly stationary — repeated
    identically by every one of the fifteen pairs. No error model absorbs a
    bias, by construction; a sigma is a scatter. What this asserts is that
    the bias stays inside 5 sigma (measured 3.50), and DESIGN §3.17 carries
    the accuracy beside the precision because the two are different numbers.
    """
    twin = _twin(contamination=CONTAMINATION)
    images, times, pixel_size_m = _series(twin, dwell_time_s=1e-4)
    shortest = _shortest_period_m(images[0], pixel_size_m)
    estimates, errors = _pairwise(
        images,
        times,
        pixel_size_m,
        radius_m=3.0 * shortest,
        keep_periods_m=(KEEP_COARSER_THAN_M, None),
    )

    assert abs(errors[:, 0].mean()) < 0.6
    assert abs(errors[:, 1].mean()) < 0.6
    assert errors[:, 0].std() < 0.6
    assert errors[:, 1].std() < 0.6

    fit = _fit(estimates, times, errors="accumulated")
    assert abs(fit.vx_m_per_s - DRIFT_M_PER_S[0]) < 10e-12  # measured 3.9 pm/s
    assert abs(fit.vy_m_per_s - DRIFT_M_PER_S[1]) < 10e-12  # measured 0.3 pm/s
    # The sigma is a PRECISION and the bias above is the accuracy: the two are
    # different numbers and this file asserts both. DESIGN §3.17 says so too.
    assert fit.vx_sigma_m_per_s < 2.5e-12  # measured 1.11 pm/s
    # A real bias, not a mis-modelled covariance: 3.50 sigma, bound 5.
    assert abs(fit.vx_m_per_s - DRIFT_M_PER_S[0]) < 5.0 * fit.vx_sigma_m_per_s
    assert abs(fit.vy_m_per_s - DRIFT_M_PER_S[1]) < 3.0 * fit.vy_sigma_m_per_s  # 0.54 sigma


# -- what does not, and how it announces itself -------------------------------


def test_a_clean_lattice_at_a_hundred_microseconds_is_wrong_by_a_lattice_vector() -> None:
    """Row 2, the measurement this whole design is shaped around.

    The sample moves 6.5 px between frames, more than half of a = 10.1 px, so
    the true peak is outside any window the lattice allows and the estimator
    locks onto the aliased one. The assertion is the AMBIGUITY, not the value:
    the error has to BE a lattice translation, so the test passes for the
    right reason. Measured: |mean error| = 10.348 px and it sits 0.340 px from
    the nearest lattice translation. Two bounds are asserted on that and
    neither has the file's usual 2x: the mean error is held to
    0.5 px (1.47x the measurement), and each individual pair to 2.0 px
    (1.87x the worst of the fifteen, 1.069 px, which is the per-pair scatter
    added back — 0.42 px per axis). The "wrong by at least 5 px" floor is a
    lower bound and sits at half the measured error, as it must.
    """
    twin = _twin(vacancy_fraction=0.0)
    images, times, pixel_size_m = _series(twin, dwell_time_s=1e-4)
    periods = lattice_periods(images[0], pixel_size_m)
    shortest = min(float(np.hypot(*period)) for period in periods)
    estimates, errors = _pairwise(images, times, pixel_size_m, radius_m=0.49 * shortest)

    mean_error = errors.mean(axis=0)
    assert float(np.hypot(*mean_error)) > 5.0  # confidently, uselessly wrong

    # The ambiguity is asserted on the ESTIMATES, not recomputed from the
    # frame: ``ambiguity_m`` is the field a caller (and the recipe's guard) reads,
    # so it is the one that has to carry the answer. Here it does, and the
    # error IS one of the translations it names — 0.340 px from it, against
    # the 0.5 px bound.
    assert all(estimate.ambiguity_m for estimate in estimates)
    assert all(estimate.lattice_confirmed for estimate in estimates)
    assert _nearest_translation_px(estimates[0].ambiguity_m, mean_error, pixel_size_m) < 0.5

    # Pair by pair the same holds with the per-pair scatter added back in: the
    # worst of the fifteen sits 1.069 px from a translation, against a bound of
    # 2.0 and a per-axis RMS of 0.42 px.
    for estimate, error in zip(estimates, errors, strict=True):
        assert _nearest_translation_px(estimate.ambiguity_m, error, pixel_size_m) < 2.0

    # And the scatter is SMALL, which is the trap: precision is not accuracy.
    assert errors[:, 0].std() < 1.0

    # Past the depth of focus the frame's strongest fringes are the second
    # order, and what the picture is MEASURED to repeat under halves with
    # them: at C1 = +20 nm on this same twin the confirmed shortest
    # translation is 5.107 px = a/2, not a. What the ESTIMATOR refuses on is
    # the wide reading, `lattice_ambiguity`, and on this frame that is tighter
    # again — measured 4.341 px, so a refusal radius of 2.171 px against the
    # 2.554 px this confirmed reading would allow. Both move the same way:
    # a window a caller could have had is refused rather than an alias
    # admitted, which is wrong in the safe direction.
    twin.set_defocus(20e-9)
    (defocused,) = twin.acquire_stem_frames(ScanSettings(size_px=128, dwell_time_s=1e-4), ["HAADF"])
    halved = _shortest_period_m(defocused.data.astype(np.float64), pixel_size_m)
    assert halved / pixel_size_m == pytest.approx(5.05, abs=0.1)


def test_a_wide_window_on_a_crystal_is_refused_and_a_declared_band_lifts_it() -> None:
    twin = _twin(vacancy_fraction=0.0)
    images, _times, pixel_size_m = _series(twin, dwell_time_s=1e-5, frames=2)
    shortest = _shortest_period_m(images[0], pixel_size_m)
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(images[0], images[1], pixel_size_m, search_radius_m=3.0 * shortest)
    admitted = estimate_shift(
        images[0],
        images[1],
        pixel_size_m,
        search_radius_m=3.0 * shortest,
        keep_periods_m=(KEEP_COARSER_THAN_M, None),
    )
    assert admitted.search_radius_m == pytest.approx(3.0 * shortest)
    assert admitted.ambiguity_m  # still reported: the lattice did not go away


def test_the_same_band_applied_to_the_frames_returns_a_lattice_constant_instead() -> None:
    """Filtering the frames first looks like a no-op, and it is not one.

    It is not bit-identical — the cancellation is algebraic and float64 only
    manages it to round-off — but that is the small half. The large half is
    that the frame route is wrong in both directions at once.

    It buys no window, because whitening divides the attenuation straight back
    out and the comb returns to the cross-power spectrum at full weight. What
    the caller is left with in the window they can have is (-9.098, +3.265) px
    — 9.67 px, a whole lattice translation — where the same band declared on
    the SPECTRUM biases by (-0.254, +0.021) px. The bound is "more than 4 px
    out", less than half the measured error.

    And it works on the evidence rather than on the answer. The filtered frame
    still carries the comb (r = +0.65 under the lattice vector, against +0.89
    unfiltered), but it is smooth now, so it repeats under half that vector
    nearly as well and the CONTRAST falls from +1.11 to +0.19 —
    ``lattice_periods`` stops reporting a lattice while the lattice is still
    there. That is why the window answers to ``lattice_ambiguity`` instead:
    +0.19 is over its floor, the wide window is refused, and the estimate that
    comes out of the narrow one says ``lattice_confirmed is False`` rather
    than pretending the comb went away. (When the window answered to
    confirmation alone, the wide window this admitted returned the identical
    aliased answer, to the last bit over fifteen pairs.) The band belongs on
    the normalised cross-power spectrum, where it is a declaration the
    estimator can check against the frame's own first order, and nowhere else.
    """
    twin = _twin(contamination=CONTAMINATION)
    images, times, pixel_size_m = _series(twin, dwell_time_s=1e-4)
    shortest = _shortest_period_m(images[0], pixel_size_m)

    ky = np.fft.fftfreq(images[0].shape[0], d=pixel_size_m)[:, None]
    kx = np.fft.fftfreq(images[0].shape[1], d=pixel_size_m)[None, :]
    kc = 1.0 / KEEP_COARSER_THAN_M
    weight = np.exp(-(ky**2 + kx**2) / (2.0 * kc * kc))
    filtered = [np.real(np.fft.ifft2(np.fft.fft2(image) * weight)) for image in images]

    # `lattice_periods` reports nothing, and it is right to: the frame no
    # longer repeats under its own comb well enough to say so (contrast 0.19).
    # The grey band does report it, and the window answers to the grey band.
    assert lattice_periods(filtered[0], pixel_size_m) == ()
    assert len(lattice_ambiguity(filtered[0], pixel_size_m)) == 2
    with pytest.raises(ValueError, match="modulo the lattice"):
        estimate_shift(filtered[0], filtered[1], pixel_size_m, search_radius_m=3.0 * shortest)

    admitted = estimate_shift(
        filtered[0], filtered[1], pixel_size_m, search_radius_m=0.49 * shortest
    )
    assert admitted.ambiguity_m  # it still says what it could be wrong by
    assert admitted.lattice_confirmed is False  # and that it never confirmed it

    _estimates, narrow = _pairwise(filtered, times, pixel_size_m, radius_m=0.49 * shortest)
    assert float(np.hypot(*narrow.mean(axis=0))) > 4.0
