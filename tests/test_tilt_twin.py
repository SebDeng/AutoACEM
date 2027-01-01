"""A beam tilt the twin can see: the disc on the camera, the metal it lands on."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.dpc import dpc_components, idpc
from autoacem.config import TwinBackendConfig, TwinNoiseConfig
from autoacem.instrument.types import DiffractionSettings, FourDSettings, ScanSettings

_BRIGHT = ("BF-S/Outer1", "BF-S/Outer2", "BF-S/Outer3", "BF-S/Outer4")
_EDGE = ("DF-S/Outer1", "DF-S/Outer2", "DF-S/Outer3", "DF-S/Outer4")


def _twin(**updates: object) -> TwinMicroscope:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 0.030,
        "smatrix_interpolation": 2,
        "camera_length_m": 0.140,
    }
    values.update(updates)
    scope = TwinMicroscope(TwinBackendConfig(**values))  # type: ignore[arg-type]
    scope.set_defocus(0.0)
    scope.set_field_of_view(1e-9)
    return scope


def _centre_of_mass_x(frame) -> float:
    data = np.asarray(frame.data, dtype=np.float64)
    nx = data.shape[1]
    pitch = 2.0 * frame.metadata.extra["max_angle_rad"] / nx
    xs = (np.arange(nx) - (nx - 1) / 2.0) * pitch
    return float((data.sum(axis=0) * xs).sum() / data.sum())


def test_the_default_leaves_the_disc_where_it_is_and_says_so() -> None:
    """Without headroom the aperture does not move, pinned as the DEFAULT behaviour: at
    beam_tilt_headroom_rad = 0 a 15 mrad tilt moves the pattern's centre of
    mass by 0.112 mrad (measured), and the frame's record admits that the
    aperture did not move rather than implying it did."""
    assert TwinBackendConfig().beam_tilt_headroom_rad == 0.0
    twin = _twin()
    twin.set_defocus(20e-9)
    # 1 ms at 30 pA puts ~1.9e7 electrons on the camera, so the shot-noise
    # error on a centre of mass is ~0.007 mrad — two orders under the effect.
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-3)
    still = _centre_of_mass_x(twin.acquire_diffraction(settings))
    twin.set_control_value("beam_tilt.x", 15e-3)
    frame = twin.acquire_diffraction(settings)
    assert abs(_centre_of_mass_x(frame) - still) < 5e-4  # 4x the 0.112 mrad measured
    # The tilt as set is the frame's; its split into the beam grid's quanta is the twin's
    # truth (DESIGN §3.42).
    assert frame.metadata.extra["beam_tilt_rad"] == pytest.approx((15e-3, 0.0))
    assert "beam_tilt_quantum_rad" not in frame.metadata.extra
    extra = twin.frame_truth(frame)
    assert extra["beam_tilt_aperture_rad"] == (0.0, 0.0)
    assert extra["beam_tilt_residual_rad"] == pytest.approx((15e-3, 0.0))
    assert extra["beam_tilt_quantum_rad"][0] == pytest.approx(4.405e-3, rel=1e-3)


def test_with_headroom_the_ronchigram_disc_walks_by_the_quantised_tilt() -> None:
    """Measured: 15 mrad quantises to 13.214 mrad on this cell at the
    diffraction path's f = 1, and the EMPAD's centre of mass moves 13.2131 —
    0.001 mrad out. The tolerance is one camera pixel read off the frame, so
    the measured EMPAD (1.689 mrad/px) and any future row are judged by their
    own pixel."""
    twin = _twin(beam_tilt_headroom_rad=0.040)
    twin.set_defocus(20e-9)
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-3)
    still = _centre_of_mass_x(twin.acquire_diffraction(settings))
    twin.set_control_value("beam_tilt.x", 15e-3)
    frame = twin.acquire_diffraction(settings)
    truth = twin.frame_truth(frame)
    quantum = truth["beam_tilt_quantum_rad"][0]
    aperture = truth["beam_tilt_aperture_rad"]
    assert aperture[0] == pytest.approx(13.214e-3, rel=1e-3)
    assert abs(aperture[0] - 15e-3) <= quantum / 2 + 1e-15
    shift = _centre_of_mass_x(frame) - still
    pixel = 2.0 * frame.metadata.extra["max_angle_rad"] / frame.data.shape[1]
    assert shift == pytest.approx(aperture[0], abs=pixel)  # within one camera pixel
    assert truth["beam_tilt_residual_rad"][0] == pytest.approx(15e-3 - aperture[0])


def test_a_tilt_past_the_headroom_is_refused_by_the_field_that_would_fix_it() -> None:
    """And refused before anything is spent, on all three acquisitions.

    The split is pure, so it belongs above the clock, the dose ledger and the
    seeded stream. The scanned path is the one that has to be watched: a
    caller who raises the headroom and retries must get the frame a first-try
    scan would have produced, and it cannot if the refusal already drew the
    row offsets. Scan noise is switched on here precisely so that stream
    would move if the refusal were late.
    """
    twin = _twin(beam_tilt_headroom_rad=0.010, noise=TwinNoiseConfig(scan_noise_rms_m=2e-11))
    assert twin._config.noise.moves_the_raster  # or the RNG assertion below proves nothing
    twin.set_control_value("beam_tilt.x", 20e-3)

    def spent() -> tuple[float, dict[str, float | int], dict[str, object]]:
        return (twin.twin_time_s, twin.dose_ledger(), twin._rng.bit_generator.state)

    before = spent()
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert spent() == before
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    assert spent() == before
    with pytest.raises(ValueError, match="beam_tilt_headroom_rad"):
        twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-6))
    assert spent() == before


def test_the_segments_read_the_tilt_and_the_bright_field_can_only_lose() -> None:
    """The mirror image of the Panther's azimuth test (DESIGN section 3.15).

    At tilt 0 the 30 mrad disc covers all of BF-S (0-9.81 mrad) and DF-S/Inner,
    and its edge lies on DF-S/Outer (18-51.71 mrad on the stand-in split), so
    the four quadrants of each ring read the same: 0.15 % apart on BF-S/Outer
    and 0.65 % on DF-S/Outer, the crystal's own asymmetry across +/-y on this
    3 x 2 cell and not the illumination. Tilted to +x by one quantum (8.810
    mrad), the bright field has nothing to lose: BF-S's edge is 20 mrad inside
    the disc, and its quadrants hold to 0.26 %. The edge moves across
    DF-S/Outer: measured, the -x pair falls to 0.4674/0.4668 and the +x pair
    rises to 1.5317/1.5329. One supercell scan per state, ~0.8 s each after a
    0.33 s S-matrix build.
    """
    twin = _twin(beam_tilt_headroom_rad=0.020)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    names = _BRIGHT + _EDGE
    flat = {name: float(twin.render_ideal(settings, detector=name).mean()) for name in names}
    # 1 %, not 0.1 %: the measured spread is 0.65 % and it is the crystal's
    for ring in (_BRIGHT, _EDGE):
        values = [flat[name] for name in ring]
        assert max(values) == pytest.approx(min(values), rel=1e-2)
    twin.set_control_value("beam_tilt.x", 8.810e-3)
    tilted = {name: float(twin.render_ideal(settings, detector=name).mean()) for name in names}
    twin.set_control_value("beam_tilt.x", 0.0)
    ratio = {name: tilted[name] / flat[name] for name in names}
    # measured 0.9974-1.0005: nothing of BF-S is uncovered at this tilt
    assert all(abs(ratio[name] - 1.0) < 0.01 for name in _BRIGHT)
    far = max(ratio["DF-S/Outer2"], ratio["DF-S/Outer3"])
    near = min(ratio["DF-S/Outer1"], ratio["DF-S/Outer4"])
    assert far < 0.75  # measured 0.4674 — a 0.53 effect asserted at 0.25
    assert near > 1.25  # measured 1.5317


def test_a_scanned_frame_records_the_tilt_of_ITS_OWN_plane() -> None:
    """Each plane has its own beam grid, so each reports its own quantum.

    The scanned path keeps every f-th beam, so on this fixture at f = 2 its
    quantum is 8.810 mrad; the Ronchigram's direct multislice runs at f = 1 and
    quantises to 4.405 mrad. A frame carrying the other plane's number would be
    worse than a frame carrying none.
    """
    twin = _twin(beam_tilt_headroom_rad=0.020)
    twin.set_control_value("beam_tilt.x", 15e-3)
    (frame,) = twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    assert frame.metadata.extra["beam_tilt_rad"] == pytest.approx((15e-3, 0.0))
    extra = twin.frame_truth(frame)
    assert extra["beam_tilt_quantum_rad"][0] == pytest.approx(8.810e-3, rel=1e-3)
    assert extra["beam_tilt_aperture_rad"][0] == pytest.approx(17.619e-3, rel=1e-3)
    assert extra["beam_tilt_residual_rad"][0] == pytest.approx(15e-3 - 17.619e-3, rel=1e-3)
    # the analytic path has no beam grid to quantise against and says nothing
    analytic = TwinMicroscope(TwinBackendConfig(seed=42))
    (plain,) = analytic.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    assert "beam_tilt_rad" not in plain.metadata.extra


def test_a_tilt_moves_the_haadf_and_breaks_the_idpc() -> None:
    """Two honest negatives, both measured, both stated rather than wished away.

    HAADF is NOT invariant under a tilt on a thin crystal: +4.22 % at one
    quantum here and +18.96 % at two. (On the shipped 8 x 5 at f = 4 the same
    request reads +9.7 % to +12.0 % at 13.214 mrad — a RANGE, because that
    config leaves `rotation_rad` seeded and the tilt is quantised in the
    crystal's frame; measured as a whole-cell mean, 32 px over a 2.5 nm field
    at C1 = 0 and headroom 15 mrad, +9.68 % at rotation 0, +10.60 % at seed 42
    and +12.03 % at seeds 0, 1 and 7. This fixture is quoted instead wherever a
    number is wanted, because it is fully specified here and reproduces digit
    for digit.) And a CONSTANT-OFFSET descan does not restore iDPC: correlation
    0.8416 at one quantum, 0.4703 at two, because the DPC projection's gain
    varies with azimuth once the disc is off the ring's centre. A detector-side
    descan would restore it — at C1 = 0 the pattern is rigidly translated
    (correlation 0.999992) — but that is not what is measured here.
    """
    twin = _twin(beam_tilt_headroom_rad=0.020)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    geometry = next(g for g in twin._config.detectors if g.name == "BF-S")
    pixel = 1e-9 / 32

    def state() -> tuple[float, np.ndarray]:
        haadf = float(twin.render_ideal(settings, detector="HAADF").mean())
        frames = {
            name: twin.render_ideal(settings, detector=name) for name in geometry.segment_names()
        }
        dx, dy = dpc_components(frames, geometry, "Inner")
        image = idpc(dx - dx.mean(), dy - dy.mean(), pixel, high_pass_rad_per_m=2 * np.pi / 1e-9)
        return haadf, image

    flat_haadf, flat_image = state()
    twin.set_control_value("beam_tilt.x", 8.810e-3)
    tilted_haadf, tilted_image = state()
    # measured 1.0422: the 0.0422 effect against a 0.01 lower margin is 4.2x,
    # and the upper bound leaves 0.1078 of headroom, 2.6x
    assert 1.01 < tilted_haadf / flat_haadf < 1.15
    correlation = float(np.corrcoef(flat_image.ravel(), tilted_image.ravel())[0, 1])
    assert 0.5 < correlation < 0.98, f"iDPC correlation {correlation:.4f}"
