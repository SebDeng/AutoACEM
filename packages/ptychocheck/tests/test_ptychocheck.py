"""Every check against a synthetic set whose truth is known, and against the ways it can lie."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from ptychocheck import (
    Recon,
    compare_halves,
    disc_check,
    fit_probe,
    frc_pair,
    load,
    load_patterns,
    overlap_test,
    raster_test,
    scan_report,
    verdict,
)
from ptychocheck.arrays import electron_wavelength_a, fourier_shift, gaussian
from ptychocheck.cli import main
from ptychocheck.frc import register
from ptychocheck.probe import chi_basis
from ptychocheck.raster import harmonics, scan_basis
from ptychocheck.synth import make_probe, patterns, raster

KV, WINDOW, MRAD_PER_PX, CONV = 300.0, 64, 1.0, 20.0
STEP_A, LATTICE_A, SCAN = 1.6, 2.0, (40, 40)
DX = electron_wavelength_a(KV) / (WINDOW * MRAD_PER_PX * 1e-3)


def film(shape: tuple[int, int], seed: int) -> np.ndarray:
    noise = gaussian(np.random.default_rng(seed).standard_normal(shape), 1.2)
    return noise / noise.std()


def wave(shape: tuple[int, int], g: np.ndarray, phase: float = 0.0) -> np.ndarray:
    yy, xx = np.indices(shape)
    return np.cos(2 * np.pi * (g[0] * yy + g[1] * xx) + phase)


@pytest.fixture(scope="module")
def truth() -> tuple[Recon, np.ndarray, np.ndarray]:
    """A thin crystal on film, its patterns at 20 000 electrons each, and its lattice's g."""
    positions = raster(SCAN, STEP_A / DX)
    shape = tuple((np.ceil(positions.max(axis=0)).astype(int) + WINDOW + 4).tolist())
    turn = np.radians(20)
    g = np.array([np.sin(turn), np.cos(turn)]) * DX / LATTICE_A
    phase = 0.05 * film(shape, 0) + 0.1 * wave(shape, g)
    probe = make_probe(WINDOW, MRAD_PER_PX, CONV, KV, 150.0)
    frames = patterns(np.exp(1j * phase), probe, positions, 2e4, np.random.default_rng(1))
    recon = Recon(phase, DX, positions, positions, SCAN, WINDOW, probe[None])
    return recon, np.stack(list(frames)), g


def copy_of(recon: Recon, g: np.ndarray, hk: tuple[int, int]) -> Recon:
    """What the solver may return instead: the same lattice displaced by a raster vector."""
    recip = np.linalg.inv(scan_basis(recon.positions, SCAN)[0])
    shape = recon.phase.shape
    return replace(recon, phase=0.05 * film(shape, 0) + 0.1 * wave(shape, g + np.array(hk) @ recip))


# ---- the FRC ---------------------------------------------------------------------------------


def test_registration_finds_a_roll_with_its_sign():
    a = film((160, 160), 3)
    b = np.roll(a, (5, -9), axis=(0, 1))
    assert register(a, b) == pytest.approx((-5, 9), abs=0.05)
    assert register(a, b, guess=(-3, 7), radius_px=6, band_px=(3, 30)) == pytest.approx(
        (-5, 9), abs=0.05
    )
    assert np.allclose(fourier_shift(b, -5, 9), a)


def test_frc_reads_the_shared_detail_and_not_the_noise():
    a = film((400, 400), 4)
    noise = [0.8 * np.random.default_rng(s).standard_normal(a.shape) for s in (5, 6)]
    r = frc_pair(a + noise[0], fourier_shift(a, -7.3, 4.6) + noise[1], dx_a=0.4)
    assert r["shift_px"] == pytest.approx([7.3, -4.6], abs=0.2)
    bands = {b["d_min_a"]: b["frc"] for b in r["bands"]}
    assert bands[5.0] > 0.9 and abs(bands[0.8]) < 0.1
    assert 1.1 < r["below_one_seventh_a"] < 1.8
    assert r["below_half_bit_a"] >= r["below_one_seventh_a"]


def test_frc_of_unrelated_films_is_raised_by_a_shared_raster_print(truth):
    """The failure the raster test exists for: nothing in common but the scan."""
    recon, _, _ = truth
    shape = recon.phase.shape
    _, grid = harmonics(scan_basis(recon.positions, SCAN)[0], 0.5)
    print_ = sum(wave(shape, v) for v in grid[np.hypot(*grid.T) < 0.45])
    pair = [0.05 * film(shape, s) + 0.05 * print_ for s in (7, 8)]
    plain = frc_pair(*pair, DX, guess=(0, 0))
    masked = frc_pair(*pair, DX, guess=(0, 0), raster=grid)
    near = np.abs(np.array(plain["k_per_a"]) - 1 / STEP_A) < 0.02  # the rings of its fundamental
    assert np.array(plain["frc"])[near].max() > 0.8
    assert np.array(masked["frc"])[near].max() < 0.4
    caught = raster_test(replace(recon, phase=pair[0]), 1.0, 6.0)
    assert not caught["pass"] and caught["grid_fraction"] > 0.3


def test_frc_refuses_fields_that_hardly_overlap():
    with pytest.raises(ValueError, match="overlap"):
        frc_pair(film((100, 100), 1), film((100, 100), 2), 0.4, guess=(25, 0))


# ---- half sets -------------------------------------------------------------------------------


def lattice(shift: tuple[float, float], phases: np.ndarray) -> np.ndarray:
    g1, g2 = np.array([0, 1 / 12.5]), np.array([1 / 9.3, 1 / 33])
    gs, size = (g1, g2, g1 + g2, 2 * g1), (1.0, 0.8, 0.5, 0.4)
    return sum(
        s * wave((256, 256), g, p - 2 * np.pi * g @ np.array(shift))
        for g, s, p in zip(gs, size, phases, strict=True)
    ) + 0.5 * np.random.default_rng(int(abs(shift[0]) * 10)).standard_normal((256, 256))


def test_halves_close_whatever_their_shift_and_unrelated_ones_do_not():
    phases = np.array([0.0, 0.7, 1.4, 2.1])
    same = compare_halves(lattice((0, 0), phases), lattice((6.2, -3.1), phases), 0.5, 2.0, 15.0)
    assert len(same["closures"]) == 2 and same["mean_abs_closure_deg"] < 5
    assert same["mean_cos"] > 0.99
    off = (np.array(same["common_shift_a"]) / 0.5 - (6.2, -3.1)) @ np.array(
        [[0, 1 / 12.5], [1 / 9.3, 1 / 33]]
    ).T
    assert np.allclose(off, np.round(off), atol=0.02)  # the shift, but for a lattice vector
    other = compare_halves(
        lattice((0, 0), phases),
        lattice((6.2, -3.1), np.array([0.0, 0.7, 3.9, -0.6])),
        0.5,
        2.0,
        15.0,
    )
    assert other["mean_abs_closure_deg"] > 90


def test_halves_without_a_lattice_are_refused():
    with pytest.raises(ValueError, match="no lattice"):
        compare_halves(film((128, 128), 1), film((128, 128), 2), 0.5, 2.0, 15.0)


# ---- the raster ------------------------------------------------------------------------------


def test_raster_test_passes_the_truth_and_names_its_lattice(truth):
    recon, _, _ = truth
    r = raster_test(recon, 1.0, 6.0)
    assert r["pass"] and r["grid_fraction"] == 0 and not r["alias_pairs"]
    assert r["step_slow_a"] == pytest.approx(STEP_A) and r["harmonics_in_band"] >= 2
    assert r["lattice"][0]["d_a"] == pytest.approx(LATTICE_A, rel=0.01)
    assert r["lattice"][0]["amp_rad"] == pytest.approx(0.1, rel=0.2)


def test_raster_test_measures_a_print_and_refuses_a_band_without_harmonics(truth):
    recon, _, _ = truth
    _, grid = harmonics(scan_basis(recon.positions, SCAN)[0], 0.3)
    printed = replace(recon, phase=recon.phase + 0.08 * wave(recon.phase.shape, grid[0]))
    r = raster_test(printed, 1.0, 6.0)
    assert not r["pass"] and "raster print" in r["why"][0]
    assert r["grid_strongest"][0]["amp_rad"] == pytest.approx(0.08, rel=0.15)
    blind = raster_test(printed, 1.9, 6.0)  # every harmonic is finer than the band: nothing seen
    assert blind["grid_fraction"] == 0
    assert not blind["pass"] and "not tested" in blind["why"][0]


def test_raster_test_pairs_a_lattice_with_its_aliased_copy(truth):
    recon, _, g = truth
    both = replace(recon, phase=recon.phase + copy_of(recon, g, (-1, -1)).phase)
    r = raster_test(both, 1.0, 6.0)
    assert not r["pass"] and r["alias_fraction"] > 0.05
    assert [abs(v) for v in r["alias_pairs"][0]["hk"]] == [1, 1]


def test_a_lone_copy_passes_the_raster_test_and_only_the_patterns_tell(truth):
    """The failure of the raster test: a whole lattice displaced leaves no pair behind."""
    recon, data, g = truth
    basis = scan_basis(recon.positions, SCAN)[0]
    fake = copy_of(recon, g, (-1, -1))
    r = raster_test(fake, 1.0, 6.0)
    assert r["pass"] and r["lattice"][0]["d_a"] == pytest.approx(2.08, abs=0.03)
    for model, member in ((recon, [0, 0]), (fake, [1, 1])):
        peak = np.array(raster_test(model, 1.0, 6.0)["lattice"][0]["g_px"])
        o = overlap_test(data, SCAN, peak, basis, WINDOW, DX, flip_ud=False)
        assert o["best_hk"] in (member, [-v for v in member])
        assert o["true_member"] == (member == [0, 0])
        assert o["best_score"] > 1.2 * o["runner_up_score"]
        assert o["d_in_data_a"] == pytest.approx(LATTICE_A, rel=0.05)
    assert verdict(disc_check(raster_test(recon, 1.0, 6.0), data, flip_ud=False))["pass"]
    caught = verdict(disc_check(r, data, flip_ud=False))
    assert not caught["pass"] and "no disc in the data" in caught["why"][0]


def test_overlap_test_follows_the_flip_and_skips_harmonics(truth):
    recon, data, g = truth
    basis = scan_basis(recon.positions, SCAN)[0]
    mirrored = data[:, ::-1][:, np.r_[WINDOW - 1, : WINDOW - 1]]  # row 0 stays the edge row
    assert overlap_test(mirrored, SCAN, g, basis, WINDOW, DX, flip_ud=True)["true_member"]
    assert not overlap_test(data, SCAN, np.linalg.inv(basis)[0], basis, WINDOW, DX, False)["tested"]


def test_a_lattice_that_sits_on_the_raster_reads_as_the_raster(truth):
    """A false alarm by construction: only another raster can tell the two apart."""
    recon, _, _ = truth
    harmonic = np.linalg.inv(scan_basis(recon.positions, SCAN)[0])[0]
    r = raster_test(
        replace(recon, phase=recon.phase + 0.1 * wave(recon.phase.shape, harmonic)), 1.0, 6.0
    )
    assert not r["pass"] and r["grid_strongest"][0]["d_a"] == pytest.approx(STEP_A)


def test_scan_report_reads_the_affine_the_refinement_applied(truth):
    recon, _, _ = truth
    turn = np.radians(2.0)
    change = 1.03 * np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    jitter = np.random.default_rng(2).normal(0, 0.1, recon.positions.shape)
    r = scan_report(replace(recon, positions=recon.positions @ change.T + jitter))
    assert r["start"]["fast_a"] == pytest.approx(STEP_A)
    assert r["end"]["fast_a"] == pytest.approx(1.03 * STEP_A, rel=1e-3)
    assert r["end"]["fast_direction_deg"] == pytest.approx(2.0, abs=0.05)
    assert r["end"]["slow_from_fast_deg"] == pytest.approx(90, abs=0.1)
    assert r["end"]["not_affine_rms_px"] == pytest.approx(0.14, abs=0.02)


# ---- the probe -------------------------------------------------------------------------------


def probe_with(**aberrations: float) -> np.ndarray:
    """A 64 px probe with these terms (A; the cosine part, or the sine part with a trailing s)."""
    angle = (np.arange(WINDOW) - WINDOW // 2) * MRAD_PER_PX * 1e-3
    ty, tx = np.meshgrid(angle, angle, indexing="ij")
    names, basis = chi_basis(ty, tx, electron_wavelength_a(KV))
    coef = [aberrations.get(n + ("s" if part else ""), 0.0) for n, part in names]
    far = (np.hypot(ty, tx) < CONV * 1e-3) * np.exp(1j * basis @ np.array(coef))
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(far)))


def test_probe_fit_recovers_known_aberrations():
    main_mode = probe_with(
        C1=150, A1=30, A1s=-20, B2=300, B2s=100, A2s=200, C3=2e4, S3=1e4, tilt=25
    )
    r = fit_probe(np.stack([0.3 * np.roll(main_mode, 4, 0), main_mode]), DX, KV)
    a = r["aberrations"]
    assert r["fits"] and r["residual_rms_rad"] < 1e-6
    assert a["C1_nm"] == pytest.approx(15) and a["A1_nm"] == pytest.approx(np.hypot(3, 2))
    assert a["A1_deg"] == pytest.approx(np.degrees(np.arctan2(-2, 3)) / 2)
    assert a["B2_nm"] == pytest.approx(np.hypot(30, 10)) and a["A2_nm"] == pytest.approx(20)
    assert a["C3_um"] == pytest.approx(2) and a["S3_um"] == pytest.approx(1)
    assert r["aperture_mrad"] == pytest.approx(CONV, rel=0.02)
    flipped = fit_probe(main_mode, DX, KV, sign=-1)["aberrations"]
    assert flipped["C1_nm"] == pytest.approx(-15)


def test_probe_fit_says_so_when_the_phase_is_undersampled():
    """A defocus that turns the phase by more than pi a pixel cannot be read, and is not claimed."""
    assert fit_probe(probe_with(C1=300), DX, KV)["fits"]
    assert not fit_probe(probe_with(C1=900), DX, KV)["fits"]


# ---- files and the command line --------------------------------------------------------------


def test_a_ptyrad_file_reads_like_the_arrays(truth, tmp_path):
    h5py = pytest.importorskip("h5py")
    recon, _, _ = truth
    path, moved = tmp_path / "model.hdf5", np.full(recon.positions.shape, 0.25)
    with h5py.File(path, "w") as f:
        f["optimizable_tensors/objp"] = np.stack([recon.phase / 2, recon.phase / 2])[None]
        f["optimizable_tensors/probe_pos_shifts"] = moved
        f["optimizable_tensors/probe"] = np.stack([recon.probe.real, recon.probe.imag], -1)
        f["model_attributes/crop_pos"] = recon.positions - 0.25
        f["model_attributes/dx"], f["model_attributes/meas_Npix"] = DX, WINDOW
        f["model_attributes/N_scan_slow"], f["model_attributes/N_scan_fast"] = SCAN
    r = load(path)
    assert np.allclose(r.phase, recon.phase) and np.allclose(r.probe, recon.probe)
    assert np.allclose(r.positions, recon.positions) and r.scan_shape == SCAN
    assert raster_test(r, 1.0, 6.0)["pass"]
    frames = np.zeros((6, 130, 128), np.float32)
    frames[:, :128] = np.arange(6)[:, None, None]
    frames.tofile(tmp_path / "scan.raw")
    assert load_patterns(tmp_path / "scan.raw", (2, 3))[5].min() == 5
    with pytest.raises(ValueError, match="positions"):
        load_patterns(tmp_path / "scan.raw", (2, 2))


def test_the_command_line_runs_its_own_control(tmp_path, capsys):
    out = tmp_path / "set"
    numbers = (
        "--step-a 1.5 --kv 300 --conv-mrad 20 --mrad-per-px 1 --defocus-a 200 --electrons 5000"
    )
    assert (
        main(
            [
                "synth",
                str(out),
                "--scan",
                "36",
                "36",
                *numbers.split(),
                "--lattice-a",
                "2.5",
                "--window",
                "64",
                "--json",
            ]
        )
        == 0
    )
    made = json.loads(capsys.readouterr().out)
    assert made["electrons_per_a2"] == pytest.approx(5000 / 2.25)
    counts = np.load(out / "patterns.npy")
    assert counts.shape == (36, 36, 64, 64) and counts.sum(axis=(2, 3)).mean() == pytest.approx(
        5000, rel=0.01
    )
    model = str(out / "truth.npz")
    assert (
        main(
            [
                "raster",
                model,
                "--dmin",
                "1.2",
                "--dmax",
                "6",
                "--patterns",
                made["patterns"],
                "--flip-ud",
                "no",
                "--json",
            ]
        )
        == 0
    )
    r = json.loads(capsys.readouterr().out)
    assert r["grid_fraction"] < 0.05 and r["lattice"][0]["d_a"] == pytest.approx(2.5, rel=0.03)
    assert r["lattice"][0]["disc_px"] == pytest.approx(64 * r["dx_a"] / 2.5, rel=0.03)
    assert main(["raster", model, "--dmin", "1.2", "--dmax", "6", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pass"]
    assert main(["probe", model, "--kv", "300", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["aberrations"]["C1_nm"] == pytest.approx(
        20, rel=0.01
    )
    assert (
        main(
            ["overlap", model, made["patterns"], "--dmin", "1.2", "--dmax", "6", "--flip-ud", "no"]
        )
        == 0
    )
    assert main(["scan", model]) == 0
    assert main(["frc", model, model, "--mask-raster"]) == 0
    assert main(["halves", model, model, "--dmin", "1.2", "--dmax", "6", "--json"]) == 0
    capsys.readouterr()


def test_what_cannot_be_answered_exits_2(tmp_path, capsys):
    np.save(tmp_path / "phase.npy", film((64, 64), 1))
    path = str(tmp_path / "phase.npy")
    assert main(["frc", path, path, "--json"]) == 2
    assert "pixel" in json.loads(capsys.readouterr().out)["error"]
    assert main(["raster", path, "--dmin", "1", "--dmax", "4"]) == 2
    assert main(["scan", str(tmp_path / "missing.npz")]) == 2
