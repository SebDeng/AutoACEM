"""Partial coherence where it is visible: the twin's diffraction plane."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import IlluminationSpread, TwinBackendConfig, TwinNoiseConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import DiffractionSettings, FourDSettings

_ALPHA = 0.030
#: What a contrast comparison below is exposed for. NOT a physics number: at
#: this config's 30 pA an in-disc EMPAD pixel counts 148 electrons per
#: MILLIsecond, so a 1 ms frame carries 1/sqrt(148) = 0.082 of shot noise and
#: the 0.065 of lattice contrast being measured disappears under it. 100 ms
#: puts 14802 counts on that pixel (0.008 of shot noise, an eighth of the
#: signal) and the brightest pixel of the whole frame at 20175 of the EMPAD's
#: 65535 well — 3.2x clear of the saturation tests/test_diffraction.py pins.
_EXPOSURE_S = 1e-1


def _config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": _ALPHA,
        "smatrix_interpolation": 2,
        "camera_length_m": 0.140,
    }
    values.update(updates)
    config = TwinBackendConfig(**values)  # type: ignore[arg-type]
    # TwinBackendConfig takes pydantic's DEFAULT extra="ignore", so a field
    # name misspelled here — or misspelled on the model, which is the same
    # mistake seen from the other side — is SILENTLY DROPPED rather than
    # refused, and every assertion below would then be comparing a twin
    # against itself. So each keyword this helper is handed is checked to
    # have landed. That the field is also READ, and not merely stored, is
    # what the contrast tests further down measure: a nonzero source or
    # defocus spread has to change the pattern.
    for name, value in updates.items():
        assert getattr(config, name) == value, (
            f"{name!r} never reached the config — extra='ignore' dropped it"
        )
    return config


def _twin(**updates: object) -> TwinMicroscope:
    scope = TwinMicroscope(_config(**updates))
    scope.set_defocus(20e-9)  # a Ronchigram wants a shadow image, not a point probe
    scope.set_field_of_view(2e-9)
    return scope


def _disc_contrast(frame) -> float:
    """std / mean of the counts inside 0.85 alpha — the fringe visibility an
    operator reads off the screen, in one number."""
    data = np.asarray(frame.data, dtype=np.float64)
    ny, nx = data.shape
    pitch = 2.0 * frame.metadata.extra["max_angle_rad"] / ny
    ys = (np.arange(ny) - (ny - 1) / 2.0) * pitch
    xs = (np.arange(nx) - (nx - 1) / 2.0) * pitch
    inside = np.hypot(*np.meshgrid(xs, ys, indexing="xy")) <= 0.85 * _ALPHA
    values = data[inside]
    return float(values.std() / values.mean())


def test_the_default_is_fully_coherent_and_says_so() -> None:
    """Every switch off, and the frame records that it was off — so a consumer
    never has to guess whether a pattern was summed."""
    spread = TwinBackendConfig().illumination
    assert spread == IlluminationSpread()
    assert spread.is_coherent
    assert spread.sample_count() == 1
    assert spread.provisional  # the source size is a stand-in, not a measurement
    twin = _twin()
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    # How the renderer summed it is the twin's truth, not the frame's (DESIGN §3.42).
    assert "illumination" not in frame.metadata.extra
    assert twin.frame_truth(frame)["illumination"] == {
        "samples": 1,
        "source_fwhm_m": 0.0,
        "defocus_spread_m": 0.0,
        "exposure_smear": False,
        "drift_path_m": (0.0, 0.0),
    }


def test_points_must_be_odd_so_the_coherent_sample_exists() -> None:
    with pytest.raises(ValueError, match="ODD"):
        IlluminationSpread(source_fwhm_m=1e-10, points=8)


def test_one_column_has_one_source_size() -> None:
    """The image path convolves the scanned image with it; the diffraction path
    sums over probe positions. Same source, two paths — two different nonzero
    numbers is a modelling mistake and is refused by name."""
    same = _config(
        noise=TwinNoiseConfig(source_fwhm_m=1e-10),
        illumination=IlluminationSpread(source_fwhm_m=1e-10, points=3),
    )
    assert same.illumination.source_fwhm_m == same.noise.source_fwhm_m
    with pytest.raises(ValueError, match="noise.source_fwhm_m.*illumination.source_fwhm_m"):
        _config(
            noise=TwinNoiseConfig(source_fwhm_m=1e-10),
            illumination=IlluminationSpread(source_fwhm_m=2e-10, points=3),
        )


def test_a_source_size_washes_the_lattice_fringes_out_of_the_disc() -> None:
    """The fringes a source size washes out, on the twin. Measured
    with the EMPAD at 140 mm, C1 = +20 nm, noise-free expectation:
    in-disc std/mean 0.0654 coherent, 0.0295 at a 1 A source (ratio 0.451).
    Through the camera at _EXPOSURE_S the shot noise lifts both a little and
    the ratio reads 0.466. The assertion is 0.7, well clear of either.
    Cost: 289 probe states, 0.6 s of multislice."""
    settings = DiffractionSettings(camera="EMPAD", exposure_s=_EXPOSURE_S)
    sharp = _disc_contrast(_twin().acquire_diffraction(settings))
    blurred = _disc_contrast(
        _twin(illumination=IlluminationSpread(source_fwhm_m=1e-10, points=17)).acquire_diffraction(
            settings
        )
    )
    assert sharp > 0.04
    assert blurred < 0.7 * sharp


def test_a_defocus_spread_washes_them_out_too_and_keeps_the_dose() -> None:
    """Measured: in-disc contrast 0.0654 -> 0.0461 noise-free at sigma = 5 nm,
    a ratio of 0.705, and 0.715 through the camera here. The pattern's total
    moves by 1.4e-4 noise-free and 7.4e-4 as drawn — an incoherent sum
    redistributes intensity, it does not create or destroy it."""
    settings = DiffractionSettings(camera="EMPAD", exposure_s=_EXPOSURE_S)
    illumination = IlluminationSpread(defocus_spread_m=5e-9, points=15)
    sharp_frame = _twin().acquire_diffraction(settings)
    spread_twin = _twin(illumination=illumination)
    spread_frame = spread_twin.acquire_diffraction(settings)
    assert _disc_contrast(spread_frame) < 0.85 * _disc_contrast(sharp_frame)
    # 1 % is 13x the 7.4e-4 this draw moves by, and 70x the noise-free 1.4e-4.
    assert float(spread_frame.data.mean()) == pytest.approx(
        float(sharp_frame.data.mean()), rel=0.01
    )
    # The config's own arithmetic and the kernel's actual quadrature, tied: a
    # `sample_count` that drifted from what `illumination_spread` builds would
    # price a 4D refusal with a number no scan would ever pay.
    assert (
        spread_twin.frame_truth(spread_frame)["illumination"]["samples"]
        == illumination.sample_count()
    )
    assert illumination.sample_count() == 15


def test_a_short_quadrature_is_refused_by_name_at_the_exposure() -> None:
    """config.py may not import the kernel, so the Nyquist rule is enforced
    where the kernel is: at the first exposure, naming illumination.points.

    Before the clock and the dose ledger, though. The source and defocus
    widths are static config, so the exposure validates them eagerly — a
    config error must not leave a phantom point on the ledger that
    `twin_raster.removal` would later read as a crater nobody deposited.
    Only the smear axis is late-bound, because its path is not knowable
    until the exposure has a start time.
    """
    twin = _twin(illumination=IlluminationSpread(source_fwhm_m=1e-10, points=9))
    before = (twin.twin_time_s, twin.dose_ledger())
    with pytest.raises(ValueError, match=r"needs at least 17 ODD .*illumination\.points"):
        twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert (twin.twin_time_s, twin.dose_ledger()) == before
    with pytest.raises(ValueError, match=r"needs at least 17 ODD .*illumination\.points"):
        twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-6)).collect()
    assert (twin.twin_time_s, twin.dose_ledger()) == before


def test_the_exposure_smears_along_the_twins_own_drift() -> None:
    """No new site number: the drift model and the clock are already there.
    Measured with v = (2, -1) nm/s over the 100 ms exposure — a 2.24 A path,
    13 nodes: in-disc contrast 0.0654 -> 0.0407 noise-free, 0.0658 -> 0.0415
    through the camera, a ratio of 0.631 against the 0.8 asserted."""
    noise = TwinNoiseConfig(drift_velocity_m_per_s=(2e-9, -1e-9))
    settings = DiffractionSettings(camera="EMPAD", exposure_s=_EXPOSURE_S)
    still = _twin(noise=noise).acquire_diffraction(settings)
    smeared_twin = _twin(
        noise=noise, illumination=IlluminationSpread(exposure_smear=True, points=13)
    )
    smeared = smeared_twin.acquire_diffraction(settings)
    record = smeared_twin.frame_truth(smeared)["illumination"]
    assert record["samples"] == 13
    assert record["exposure_smear"] is True
    # SIGNED, because the sign is the whole physics of the smear and a
    # magnitude assertion passes on its own mirror image. The probe position
    # is `stage + shift - offset`, so a sample walking +x carries the probe -x
    # ACROSS the specimen: v = (+2, -1) nm/s for 100 ms moves the sample
    # (+2, -1) A and the probe's path is (-2, +1) A. Get that backwards and a
    # smeared Ronchigram trails the wrong way.
    path = record["drift_path_m"]
    assert path == pytest.approx((-2.0e-10, 1.0e-10), rel=1e-6)
    assert float(np.hypot(*path)) == pytest.approx(2.236e-10, rel=0.02)
    assert _disc_contrast(smeared) < 0.8 * _disc_contrast(still)
    # and with no drift at all the switch costs nothing: one sample, coherent
    dry = _twin(illumination=IlluminationSpread(exposure_smear=True, points=13))
    frame = dry.acquire_diffraction(settings)
    assert dry.frame_truth(frame)["illumination"]["samples"] == 1


def test_a_blanked_exposure_sums_nothing_and_says_zero() -> None:
    """A dark frame has no diffraction plane, so no quadrature is built for it.

    Not `samples: 1` either: one is what a coherent probe pays, and this
    exposure paid nothing. The short-quadrature refusal is skipped for the
    same reason — `points=9` is far too few for a 1 A source, and there is no
    pattern here for it to get wrong.
    """
    twin = _twin(illumination=IlluminationSpread(source_fwhm_m=1e-10, points=9))
    twin.blank_beam()
    frame = twin.acquire_diffraction(DiffractionSettings(camera="EMPAD", exposure_s=1e-3))
    assert frame.metadata.is_beam_blanked
    assert twin.frame_truth(frame)["illumination"] == {
        "samples": 0,
        "source_fwhm_m": 1e-10,
        "defocus_spread_m": 0.0,
        "exposure_smear": False,
        "drift_path_m": (0.0, 0.0),
    }


def test_a_4d_scan_refuses_a_spread_it_was_not_told_to_pay_for() -> None:
    """N x a two-minute scan is not a thing to discover after starting it.
    The refusal carries the arithmetic and the field."""
    twin = _twin(illumination=IlluminationSpread(source_fwhm_m=1e-11, points=3))
    with pytest.raises(AdapterError, match=r"apply_to_4d"):
        twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)).collect()
    try:
        twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)).collect()
    except AdapterError as error:
        assert "9 probe states" in str(error)
        assert "4 positions" in str(error)
        assert "36" in str(error)


def test_a_4d_scan_that_was_told_to_pay_for_it_does() -> None:
    """End to end, and the patterns really change.

    A 0.1 A source is too narrow to prove anything here: its 3-node quadrature
    spans +/- 0.13 A, the pattern moves by less than the uint16 counts can
    show, and the scan comes out BIT-IDENTICAL to the coherent one — so a
    `spread=` dropped from ``_patterns`` would pass such a test. A 1 A source
    at 17 nodes is 289 probe states per position, 1156 multislices for this
    2 x 2 scan (2.3 s), and the arrays differ. Same seed on both twins, so the
    Poisson stream is the same one: what differs is the expectation it drew
    from, and `array_equal` is therefore the whole assertion.
    """
    settings = FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)
    coherent_twin = _twin()
    coherent = coherent_twin.acquire_4d(settings).collect()
    spread_twin = _twin(
        illumination=IlluminationSpread(source_fwhm_m=1e-10, points=17, apply_to_4d=True)
    )
    series = spread_twin.acquire_4d(settings).collect()
    assert len(series.frames) == 4
    record = spread_twin.frame_truth(series.frames[0])["illumination"]
    assert record["samples"] == 289
    assert record["source_fwhm_m"] == 1e-10
    summed = np.stack([np.asarray(f.data) for f in series.frames])
    sharp = np.stack([np.asarray(f.data) for f in coherent.frames])
    assert not np.array_equal(summed, sharp)
    # ... and the coherent scan of the same field still records that it summed
    # nothing, so the two records are distinguishable as well as the data.
    assert coherent_twin.frame_truth(coherent.frames[0])["illumination"]["samples"] == 1


def test_a_blanked_4d_scan_sums_nothing_and_says_zero_too() -> None:
    """The single-exposure rule, applied to the scan (DESIGN section 3.18).

    A blanked 4D scan runs ``_dark()`` — no multislice, no probe states — so
    a record saying 289 would be a bill for work nothing did. It reads zero,
    exactly as ``acquire_diffraction`` does for a dark frame, while the
    configured widths beside it still say what was asked for.
    """
    twin = _twin(illumination=IlluminationSpread(source_fwhm_m=1e-10, points=17, apply_to_4d=True))
    twin.blank_beam()
    series = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5)).collect()
    for frame in series.frames:
        assert frame.metadata.is_beam_blanked
        assert twin.frame_truth(frame)["illumination"]["samples"] == 0
        assert twin.frame_truth(frame)["illumination"]["source_fwhm_m"] == 1e-10
