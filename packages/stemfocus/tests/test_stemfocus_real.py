"""The rulers on real frames: the same numbers as when they were recorded, and the same honesty.

``tests/data`` holds crops of real frames, the spectra of real full frames, and what was read from both. A
crop is too small to read what a run would read: a pair on it is compared with the recorded reading of the
same crop, and that pins the code. How right a pair is on a real frame is what ``full`` says, in the same
file, and what the replays below measure.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from stemfocus.profile import PairStage, Profile
from stemfocus.rulers import (
    RingSpectrum,
    pair_offset,
    peak_of,
    ring_spectrum,
    saturated_fraction,
    sharpness,
    texture_snr,
)

DATA = Path(__file__).parent / "data"
EXPECTED = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
FRAMES = np.load(DATA / "frames.npz")
SPECTRA = np.load(DATA / "spectra.npz")

#: How far a 192 px crop's noise floor, and a pair's margin, may sit from their record. A radial bin is
#: ``floor(hypot(fx, fy) * n)``, and where n is no power of two a pixel whose radius is a whole number lands
#: on either side of a bin's edge by the last bit of the platform's ``hypot``. On these crops that is eight
#: pixels, (36, 77) and its mirrors at radius 85: bin 85 with glibc, bin 84 where the record was made. They
#: sit in the noise floor's bins, move the floor by up to 1.2e-4 of itself, and reach the margin (2.5e-4)
#: and the texture through it. The bins of a 128 px crop are the same everywhere, and so are both radii and
#: the offset.
FLOOR_REL = 2e-4
MARGIN_REL = 3e-4


def _noise_rel(frame: np.ndarray) -> float:
    n = frame.shape[0]
    return 1e-12 if n & (n - 1) == 0 else FLOOR_REL


def _stage(profile: Profile, name: str) -> PairStage:
    return {"fine": profile.fine, "medium": profile.medium}[name]


def _read(a: RingSpectrum, b: RingSpectrum, stage: PairStage, step_m: float):
    return pair_offset(
        a, b, step_m=step_m, calibration=stage.calibration, span_m=stage.span_m,
        resolution_m=stage.resolution_m, band_inv_m=stage.band_m,
        texture_band_inv_m=stage.texture_band_m, texture_threshold=stage.texture_threshold,
        texture_radius_m=stage.texture_radius_m,
    )


def test_the_fixtures_stay_small() -> None:
    total = sum(p.stat().st_size for p in DATA.iterdir() if p.is_file())
    assert total < 1.5e6


@pytest.mark.parametrize("name", sorted(EXPECTED["frames"]))
def test_each_frame_reads_what_was_recorded(name: str) -> None:
    want = EXPECTED["frames"][name]
    frame = FRAMES[name]
    spectrum = ring_spectrum(frame, want["pixel_m"])
    assert spectrum.noise == pytest.approx(want["crop"]["noise"], rel=_noise_rel(frame))
    assert spectrum.power[:16] == pytest.approx(np.array(want["crop"]["power_first_16"]), rel=1e-10)
    assert saturated_fraction(frame) == pytest.approx(want["crop"]["saturated"], abs=1e-12)
    score = sharpness(frame)
    if math.isnan(want["crop"]["sharpness"]):
        assert math.isnan(score)
    else:
        assert score == pytest.approx(want["crop"]["sharpness"], rel=1e-10)


@pytest.mark.parametrize("name", sorted(EXPECTED["pairs"]))
def test_each_pair_reads_what_was_recorded(name: str, shipped: Profile) -> None:
    pair = EXPECTED["pairs"][name]
    a, b = pair["frames"]
    pixel = EXPECTED["frames"][a]["pixel_m"]
    got = _read(
        ring_spectrum(FRAMES[a], pixel), ring_spectrum(FRAMES[b], pixel),
        _stage(shipped, pair["stage"]), pair["step_m"],
    )
    want = pair["crop"]
    assert got.offset_m == pytest.approx(want["offset_m"], abs=1e-12)
    assert got.radius_a_m == pytest.approx(want["radius_a_m"], rel=1e-9)
    assert got.radius_b_m == pytest.approx(want["radius_b_m"], rel=1e-9)
    assert got.margin == pytest.approx(want["margin"], rel=MARGIN_REL)
    assert got.at_edge == want["at_edge"]
    # Texture is the power over the floor, less one: so one more than it is what goes as the floor does.
    assert 1.0 + got.texture_a == pytest.approx(1.0 + want["texture_a"], rel=FLOOR_REL)
    assert 1.0 + got.texture_b == pytest.approx(1.0 + want["texture_b"], rel=FLOOR_REL)


@pytest.mark.parametrize(
    ("name", "tolerance_nm"),
    [("obj_under", 8), ("obj_near", 4), ("obj_over", 2), ("z_near", 2), ("z_far", 30), ("z_saturated", 95)],
)
def test_on_the_full_frames_those_pairs_read_near_the_truth(name: str, tolerance_nm: float) -> None:
    pair = EXPECTED["pairs"][name]
    assert abs(pair["full"]["offset_m"] - pair["true_offset_m"]) * 1e9 <= tolerance_nm


def test_the_sweeps_top_is_the_one_that_was_recorded() -> None:
    sweep = EXPECTED["sweep_450kx"]
    peak = peak_of(sweep["positions_nm"], sweep["sharpness"])
    assert peak.at == pytest.approx(sweep["original_best_nm"], abs=1e-6)
    assert peak.bracketed


def test_a_featureless_view_reads_under_every_threshold_that_could_call_it_focus(
    shipped: Profile,
) -> None:
    frame = EXPECTED["frames"]["featureless"]
    spectrum = ring_spectrum(FRAMES["featureless"], frame["pixel_m"])
    assert texture_snr(spectrum, shipped.medium.texture_band_m) < shipped.medium.texture_threshold


def test_a_frame_of_the_pt_near_focus_reads_over_the_sweeps_threshold(shipped: Profile) -> None:
    frame = EXPECTED["frames"]["obj_near_a"]
    spectrum = ring_spectrum(FRAMES["obj_near_a"], frame["pixel_m"])
    assert texture_snr(spectrum, shipped.sweep.texture_band_m) > shipped.sweep.min_texture


def test_a_saturated_frame_is_seen(shipped: Profile) -> None:
    full = EXPECTED["frames"]["z_saturated_a"]["full"]["saturated"]
    assert full > shipped.frame.max_saturated
    assert EXPECTED["frames"]["sweep_+0050.0"]["full"]["saturated"] < shipped.frame.max_saturated


# -- closed loop on real spectra ------------------------------------------------------------------


def _series(region: int) -> tuple[np.ndarray, list[RingSpectrum], float]:
    delta = SPECTRA[f"r{region}_delta"].astype(np.float64)
    power = SPECTRA[f"r{region}_power"].astype(np.float64)
    noise = SPECTRA[f"r{region}_noise"].astype(np.float64)
    k = SPECTRA[f"r{region}_k"].astype(np.float64)
    pixel = float(SPECTRA[f"r{region}_pixel"])
    spectra = [
        RingSpectrum(k_inv_m=k, power=power[i], noise=float(noise[i]), pixel_m=pixel)
        for i in range(delta.size)
    ]
    return delta, spectra, EXPECTED[f"region_{region}_truth_delta_nm"]


@pytest.mark.parametrize("region", [1, 9])
def test_the_objective_gets_there_in_one_pair_and_stays_in_two(region: int, shipped: Profile) -> None:
    """The steps claim, on the objective, from every start within reach on two areas of Pt."""
    stage = shipped.fine
    delta, spectra, truth = _series(region)
    first, second = [], []
    for start in delta[(delta >= -250) & (delta <= 190)]:
        position = float(start)
        for rounds, out in ((1, first), (2, second)):
            ia = int(np.argmin(np.abs(delta - position)))
            ib = int(np.argmin(np.abs(delta - (position + 60.0))))
            e = _read(spectra[ia], spectra[ib], stage, (delta[ib] - delta[ia]) * 1e-9)
            assert not e.at_edge, (region, start, rounds)
            position = float(delta[ia] - e.offset_m * 1e9)
            out.append(position - truth)
    assert np.abs(first).max() <= 40.0
    assert np.abs(second).max() <= 15.0
    assert np.median(np.abs(first)) <= 8.0


@pytest.mark.parametrize("tag", ["204304", "211023"])
def test_after_a_reload_one_pair_lands_on_the_texture(tag: str, shipped: Profile) -> None:
    """The probe a tune really starts from: uncorrected, recorded at 450 kx, from every start."""
    x = SPECTRA[f"reload{tag}_nm"].astype(np.float64)
    power = SPECTRA[f"reload{tag}_power"].astype(np.float64)
    noise = SPECTRA[f"reload{tag}_noise"].astype(np.float64)
    k = SPECTRA[f"reload{tag}_k"].astype(np.float64)
    pixel = float(SPECTRA[f"reload{tag}_pixel"])
    spectra = [
        RingSpectrum(k_inv_m=k, power=power[i], noise=float(noise[i]), pixel_m=pixel)
        for i in range(x.size)
    ]
    best = EXPECTED[f"reload{tag}_best_nm"]
    stage, sweep = shipped.fine, shipped.sweep
    errors, landed = [], []
    for start in x[(x >= -500.0) & (x <= 440.0)]:
        ia = int(np.argmin(np.abs(x - start)))
        ib = int(np.argmin(np.abs(x - (start + 60.0))))
        e = _read(spectra[ia], spectra[ib], stage, (x[ib] - x[ia]) * 1e-9)
        answer = float(x[ia] - e.offset_m * 1e9)
        errors.append(answer - best)
        at = int(np.argmin(np.abs(x - answer)))
        landed.append(texture_snr(spectra[at], sweep.texture_band_m) >= sweep.min_texture)
    assert np.mean(landed) >= 0.97
    assert np.max(np.abs(np.array(errors)[landed])) <= 45.0
    assert np.median(np.abs(errors)) <= 15.0


def _z_series(sweep: str) -> tuple[np.ndarray, list[RingSpectrum], float]:
    z = SPECTRA[f"z{sweep}_z"].astype(np.float64)
    power = SPECTRA[f"z{sweep}_power"].astype(np.float64)
    noise = SPECTRA[f"z{sweep}_noise"].astype(np.float64)
    k = SPECTRA[f"z{sweep}_k"].astype(np.float64)
    pixel = float(SPECTRA[f"z{sweep}_pixel"])
    spectra = [
        RingSpectrum(k_inv_m=k, power=power[i], noise=float(noise[i]), pixel_m=pixel)
        for i in range(z.size)
    ]
    return z, spectra, EXPECTED[f"z_{sweep}_truth_m"]


def _z_errors(sweep: str, shipped: Profile) -> list[tuple[float, float]]:
    z, spectra, truth = _z_series(sweep)
    out = []
    for i in range(z.size - 2):
        e = _read(spectra[i], spectra[i + 2], shipped.medium, z[i + 2] - z[i])
        out.append((z[i] - truth, z[i] - e.offset_m - truth))
    return out


@pytest.mark.parametrize("sweep", ["up", "dn"])
def test_a_z_pair_within_0_7_um_is_trustworthy_on_this_sweep(sweep: str, shipped: Profile) -> None:
    near = [abs(err) for start, err in _z_errors(sweep, shipped) if abs(start) <= 0.7e-6]
    assert near and max(near) <= 0.2e-6


def test_a_far_z_pair_is_not_to_be_trusted_on_its_own(shipped: Profile) -> None:
    """Why the run has a walk to fall back on, and why only a sweep's peak can claim focus."""
    far = [
        abs(err)
        for sweep in ("up", "dn")
        for start, err in _z_errors(sweep, shipped)
        if abs(start) > 0.7e-6
    ]
    assert max(far) > 1.0e-6
