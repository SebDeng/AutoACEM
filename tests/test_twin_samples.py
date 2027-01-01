"""Sample-model tests: seam refactor safety, the Au-on-holey-carbon world,
lattice-fringe spectra with the resolvability guard, and the fine-tuning
demo — stigmation and autofocus converging on the realistic sample."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AuHoleySample, MoS2Sample, NanoparticleSample
from autoacem.config import TwinBackendConfig, load_config
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import BeamShift, ScanSettings
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine
from autoacem.recipes.stigmate import StigmateHillClimb

_D111_M = 0.2355e-9
_DEMO_FOV_M = 40e-9


def _au_twin(**updates: object) -> TwinMicroscope:
    """The fine-tuning demo column: Au on holey carbon, per configs/twin-au.yaml."""
    return TwinMicroscope(
        TwinBackendConfig(seed=42, particle_count=150, sample="au_holey", **updates)  # type: ignore[arg-type]
    )


def _nv(img: np.ndarray) -> float:
    mean = float(img.mean())
    assert mean > 0, "no signal in rendered window"
    return float(img.var()) / mean**2


def _grid(center: float, half_extent: float, size: int) -> np.ndarray:
    """Pixel-center world coordinates, matching the twin's sampling layout."""
    px = 2.0 * half_extent / size
    return center - half_extent + (np.arange(size) + 0.5) * px


def _ring_power(img: np.ndarray, k_bins: float) -> tuple[float, float, float]:
    """(band mean, neighbor-annulus mean, band max/median) around radius k_bins.

    The band is |k| within +/-10% of the fringe frequency; the neighbors are
    annuli just inside and outside it, so a spectral ring of fringe spots
    shows up as band mean >> neighbor mean and a spiky max/median.
    """
    n = img.shape[0]
    power = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    fy, fx = np.mgrid[0:n, 0:n]
    radius = np.hypot(fx - n // 2, fy - n // 2)
    band = (radius >= 0.9 * k_bins) & (radius <= 1.1 * k_bins)
    neighbors = ((radius >= 0.7 * k_bins) & (radius < 0.85 * k_bins)) | (
        (radius > 1.15 * k_bins) & (radius <= 1.3 * k_bins)
    )
    assert band.any() and neighbors.any(), "spectral band lies outside the FFT grid"
    return (
        float(power[band].mean()),
        float(power[neighbors].mean()),
        float(power[band].max() / np.median(power[band])),
    )


# -- refactor safety ---------------------------------------------------------


def test_nanoparticle_render_matches_pre_seam_reference() -> None:
    """The seam extraction left the default world's rendering bit-compatible.

    Golden mean/std captured at seed 3; identical floating-point operations must
    reproduce them to numerical identity. Re-baseline only for a deliberate
    world change.
    """
    twin = TwinMicroscope(TwinBackendConfig(seed=3, particle_count=40))
    img = twin.render_ideal(ScanSettings(size_px=128, dwell_time_s=1e-6))
    assert float(img.mean()) == pytest.approx(0.08854115970437837, rel=1e-9)
    assert float(img.std()) == pytest.approx(0.09856153273923361, rel=1e-9)
    dense = TwinMicroscope(TwinBackendConfig(seed=3, particle_count=500))
    img = dense.render_ideal(ScanSettings(size_px=256, dwell_time_s=1e-6))
    assert float(img.mean()) == pytest.approx(0.442580986761802, rel=1e-9)
    assert float(img.std()) == pytest.approx(0.42037265999396395, rel=1e-9)


def test_nanoparticle_sample_standalone_matches_twin_path() -> None:
    """Constructed without the twin's rng, the sample renders the same world."""
    xs = _grid(0.0, 1e-6, 128)
    standalone = NanoparticleSample(3, 40)
    shared_rng = NanoparticleSample(3, 40, rng=np.random.default_rng(3))
    direct = standalone.render(xs, xs)
    assert direct.dtype == np.float64
    assert direct.shape == (128, 128)
    assert np.array_equal(direct, shared_rng.render(xs, xs))
    assert np.array_equal(direct, standalone.render(xs, xs))  # render is pure


def test_default_config_selects_nanoparticles_and_au_differs() -> None:
    assert TwinBackendConfig().sample == "nanoparticles"
    settings = ScanSettings(size_px=128, dwell_time_s=1e-6)
    plain = TwinMicroscope(TwinBackendConfig(seed=42, particle_count=150))
    au = TwinMicroscope(
        TwinBackendConfig(seed=42, particle_count=150, sample="au_holey")
    )
    assert not np.array_equal(plain.render_ideal(settings), au.render_ideal(settings))


# -- the Au-on-holey-carbon world -------------------------------------------


def test_au_holey_layout_contract() -> None:
    sample = AuHoleySample(42, 150)
    # ~60 holes over the world, radii 0.3-1.2 um, none covering the origin
    assert sample._hole_radii.shape == (60,)
    assert np.all(sample._hole_radii >= 0.3e-6) and np.all(sample._hole_radii <= 1.2e-6)
    origin_dist = np.hypot(sample._hole_centers[:, 0], sample._hole_centers[:, 1])
    assert np.all(origin_dist > sample._hole_radii)  # demo cluster sits on carbon
    # particles: a quarter clustered tight around the origin, Au-scale sizes
    assert sample._centers.shape == (150, 2)
    cluster = sample._centers[: 150 // 4]
    assert np.all(np.abs(cluster) <= 35e-9)
    assert np.all(sample._radii >= 1.8e-9) and np.all(sample._radii <= 10e-9)
    assert np.all(sample._intensities >= 0.8) and np.all(sample._intensities <= 1.2)


def test_au_sizes_are_lognormal_many_small_few_large() -> None:
    radii = AuHoleySample(42, 150)._radii
    assert float(np.median(radii)) < 4.5e-9  # most particles are small
    assert float((radii < 3e-9).mean()) > 0.2
    assert float((radii > 7e-9).mean()) < 0.15  # large ones are rare


def test_au_cluster_agglomerates_do_not_interpenetrate() -> None:
    sample = AuHoleySample(42, 150)
    n_cluster = 150 // 4
    centers = sample._centers[:n_cluster]
    radii = sample._radii[:n_cluster]
    dist = np.hypot(
        centers[:, 0][:, None] - centers[:, 0][None, :],
        centers[:, 1][:, None] - centers[:, 1][None, :],
    )
    sums = radii[:, None] + radii[None, :]
    upper = np.triu_indices(n_cluster, k=1)
    # Touching and slight overlap are the agglomerate look; deep ghost
    # overlap (centers closer than half the radius sum) must be rare.
    assert float((dist[upper] < 0.5 * sums[upper]).mean()) < 0.05


def test_au_holey_hole_interiors_near_vacuum_and_carbon_textured() -> None:
    sample = AuHoleySample(42, 150)
    # Deep inside the widest hole the film is gone: ~1% of the carbon level.
    widest = int(np.argmax(sample._hole_radii))
    cx, cy = sample._hole_centers[widest]
    half = float(sample._hole_radii[widest]) / 4.0
    interior = sample.render(_grid(cx, half, 64), _grid(cy, half, 64))
    assert float(interior.mean()) < 0.02
    # On carbon near the origin (kept hole-free) the film carries the value-
    # noise texture on the 0.25 base level: bright and visibly structured.
    carbon = sample.render(_grid(0.0, 1e-7, 64), _grid(0.3e-6, 1e-7, 64))
    assert float(carbon.mean()) > 0.2
    assert float(interior.mean()) < 0.1 * float(carbon.mean())


def test_au_holey_wide_view_shows_dark_holes_on_textured_carbon() -> None:
    twin = _au_twin()
    twin.set_defocus(0.0)
    twin.set_field_of_view(1e-5)
    img = twin.render_ideal(ScanSettings(size_px=512, dwell_time_s=1e-6))
    dark = float(np.percentile(img, 1))
    carbon = float(np.percentile(img, 50))
    assert dark < 0.1 * carbon  # hole interiors are near vacuum
    assert carbon > 0.15  # the median pixel is film, not hole
    assert float(img.std()) > 0.02  # textured, never a flat tile


def test_au_holey_lattice_fringes_at_demo_magnification() -> None:
    """FOV 40 nm/512 px resolves d111: a spectral ring at |k| = 1/d111."""
    twin = _au_twin()
    twin.set_defocus(0.0)
    twin.set_field_of_view(_DEMO_FOV_M)
    img = twin.render_ideal(ScanSettings(size_px=512, dwell_time_s=1e-6))
    band, neighbors, spikiness = _ring_power(img, _DEMO_FOV_M / _D111_M)
    assert band > 10.0 * neighbors  # fringe ring towers over the background
    assert spikiness > 50.0  # discrete per-particle spots, not diffuse noise


def test_au_holey_resolvability_guard_blanks_low_magnification() -> None:
    """At FOV 2 um the pixel size fails px < d/3: no fringes, no alias junk."""
    twin = _au_twin()
    twin.set_defocus(0.0)
    twin.set_field_of_view(2e-6)
    img = twin.render_ideal(ScanSettings(size_px=512, dwell_time_s=1e-6))
    # The same fractional FFT band that carried the d111 ring at 40 nm.
    band, neighbors, _ = _ring_power(img, _DEMO_FOV_M / _D111_M)
    assert band < 2.0 * neighbors


def test_au_holey_render_is_deterministic_and_pure() -> None:
    settings = ScanSettings(size_px=256, dwell_time_s=1e-6)
    a = _au_twin()
    b = _au_twin()
    for twin in (a, b):
        twin.set_defocus(0.0)
        twin.set_field_of_view(_DEMO_FOV_M)
    first = a.render_ideal(settings)
    assert np.array_equal(first, b.render_ideal(settings))
    assert np.array_equal(first, a.render_ideal(settings))  # render is pure


# -- the monolayer MoS2 world -------------------------------------------------

_MOS2_A_M = 0.3160e-9
_MOS2_ROW_SPACING_M = _MOS2_A_M * np.sqrt(3.0) / 2.0  # {100} rows, 0.2737 nm
_MOS2_FOV_M = 20e-9  # 512 px across this resolves the lattice with margin
_MOS2_SULPHUR_MAX = 0.7  # a peak below this is an S2 column, above it Mo


def _mos2(vacancy_fraction: float = 0.005) -> MoS2Sample:
    """The lattice world of configs/twin-mos2.yaml."""
    return MoS2Sample(42, vacancy_fraction)


def _radial_power_peak_bin(img: np.ndarray, dc_bins: int = 10) -> int:
    """Radius, in FFT bins, of the strongest ring outside the DC region.

    The lattice answers as a ring rather than a band because the grain's
    orientation is drawn from the seed: the six spots move with it, their
    radius does not.
    """
    n = img.shape[0]
    power = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    fy, fx = np.mgrid[0:n, 0:n]
    radius = np.hypot(fx - n // 2, fy - n // 2).astype(int).ravel()
    profile = np.bincount(radius, power.ravel()) / np.maximum(np.bincount(radius), 1)
    return dc_bins + int(np.argmax(profile[dc_bins : n // 2]))


def _column_peaks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Mo, S2) column pixels: strict local maxima split by Z-contrast level."""
    inner = img[1:-1, 1:-1]
    rows, cols = inner.shape
    peak = np.ones(inner.shape, dtype=bool)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            if (di, dj) != (1, 1):
                peak &= inner > img[di : di + rows, dj : dj + cols]
    bright = inner >= _MOS2_SULPHUR_MAX
    return (
        np.argwhere(peak & bright) + 1,
        np.argwhere(peak & ~bright & (inner > 0.2)) + 1,
    )


def test_mos2_render_is_deterministic_and_pure() -> None:
    xs = _grid(0.0, _MOS2_FOV_M / 2.0, 128)
    a = _mos2()
    b = _mos2()
    first = a.render(xs, xs)
    assert np.array_equal(first, b.render(xs, xs))  # the seed is the whole world
    assert np.array_equal(first, a.render(xs, xs))  # render is pure
    # A different seed is a differently oriented grain, not the same picture.
    assert not np.array_equal(first, MoS2Sample(43).render(xs, xs))


def test_mos2_lattice_ring_sits_at_the_100_row_spacing() -> None:
    """FOV 20 nm / 512 px: the strongest ring is 1 / (a * sqrt(3) / 2)."""
    xs = _grid(0.0, _MOS2_FOV_M / 2.0, 512)
    img = _mos2().render(xs, xs)
    expected_bin = _MOS2_FOV_M / _MOS2_ROW_SPACING_M
    peak_bin = _radial_power_peak_bin(img)
    assert abs(peak_bin - expected_bin) < 0.03 * expected_bin
    mo_columns, s2_columns = _column_peaks(img)
    assert len(mo_columns) > 0 and len(s2_columns) > 0
    assert 0.95 < float(img.max()) < 1.10  # the scale its siblings are drawn on


def test_mos2_is_a_honeycomb_of_z_contrast_columns() -> None:
    """A ring gives the row spacing; only the basis makes it a honeycomb.

    Every Mo column has S2 neighbours one bond length a / sqrt(3) away, and
    the two stand at the Z-contrast levels 1.0 and 0.45. Neither fact is
    visible in an FFT ring at the {100} spacing, so both are asserted here:
    the sublattice offset is the part of the lattice a ring cannot see.
    """
    fov, size = 3e-9, 512
    xs = _grid(0.0, fov / 2.0, size)
    img = MoS2Sample(42, 0.0).render(xs, xs)
    mo_columns, s2_columns = _column_peaks(img)
    bond_px = np.hypot(
        mo_columns[:, None, 0] - s2_columns[None, :, 0],
        mo_columns[:, None, 1] - s2_columns[None, :, 1],
    ).min(axis=1)
    bond_m = float(np.median(bond_px)) * fov / size
    assert bond_m == pytest.approx(_MOS2_A_M / np.sqrt(3.0), rel=0.05)
    mo_level = float(img[tuple(mo_columns.T)].mean())
    s2_level = float(img[tuple(s2_columns.T)].mean())
    assert mo_level == pytest.approx(1.0, rel=0.05)
    assert s2_level == pytest.approx(0.45, rel=0.05)


def test_mos2_grain_is_seated_at_the_angle_the_seed_drew() -> None:
    """The {100} spots stand 30 degrees off the grain's own axes.

    A lattice rendered at the right spacing but the wrong orientation — a
    rotation applied backwards, say — passes every ring test there is, so
    the angle is checked against the world's declared ``rotation_rad``,
    modulo the lattice's own 60-degree symmetry.
    """
    sample = _mos2()
    xs = _grid(0.0, _MOS2_FOV_M / 2.0, 512)
    img = sample.render(xs, xs)
    size = img.shape[0]
    power = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    rows, cols = np.mgrid[0:size, 0:size]
    dy = rows - size // 2
    dx = cols - size // 2
    radius = np.hypot(dx, dy)
    ring = (radius > 10) & (radius < size // 2)
    spot = np.unravel_index(int(np.argmax(np.where(ring, power, 0.0))), power.shape)
    spot_deg = np.degrees(np.arctan2(dy[spot], dx[spot])) % 60.0
    expected_deg = (np.degrees(sample.rotation_rad) + 30.0) % 60.0
    assert (spot_deg - expected_deg + 30.0) % 60.0 - 30.0 == pytest.approx(0.0, abs=1.0)


def test_mos2_is_an_honest_flat_film_at_survey_magnification() -> None:
    """FOV 2 um: 3.9 nm pixels cannot sample 0.316 nm, so nothing is claimed.

    The gate returns the lattice's own area average, so the film is neither
    an aliased moire nor a level invented for low magnification: it is what
    the resolved render averages to.
    """
    survey = _mos2().render(_grid(0.0, 1e-6, 512), _grid(0.0, 1e-6, 512))
    assert float(survey.std()) < 0.01 * float(survey.mean())
    xs = _grid(0.0, _MOS2_FOV_M / 2.0, 512)
    resolved = _mos2().render(xs, xs)
    assert float(survey.mean()) == pytest.approx(float(resolved.mean()), rel=0.05)


def test_mos2_vacancies_remove_sulphur_columns_and_only_those() -> None:
    xs = _grid(0.0, 4e-9, 512)
    perfect = MoS2Sample(42, 0.0).render(xs, xs)
    defective = MoS2Sample(42, 0.02).render(xs, xs)
    perfect_mo, perfect_s2 = _column_peaks(perfect)
    defective_mo, defective_s2 = _column_peaks(defective)
    # 1:1 stoichiometry: a perfect grain has one S2 site per Mo site, so an
    # undamaged count should match up to the handful the field's edge crops.
    assert abs(len(perfect_mo) - len(perfect_s2)) <= 2
    assert len(defective_s2) < len(perfect_s2)  # sulphur columns are missing
    assert len(defective_mo) == len(perfect_mo)  # only sulphur: the metal is intact
    assert float(defective.mean()) < float(perfect.mean())


def test_a_park_thins_the_mos2_lattice_where_the_probe_rested() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=42, sample="mos2"))
    twin.set_defocus(0.0)  # the twin starts off-focus; a crater needs a sharp view
    twin.set_field_of_view(2e-8)
    settings = ScanSettings(size_px=512, dwell_time_s=1e-6)
    before = twin.render_ideal(settings)
    twin.park_beam(BeamShift(), dwell_s=0.2)
    twin.unpark_beam()
    after = twin.render_ideal(settings)
    middle = (slice(250, 262), slice(250, 262))
    corner = (slice(0, 32), slice(0, 32))
    assert float(after[middle].mean()) < 0.1 * float(before[middle].mean())
    assert float(after[corner].mean()) == pytest.approx(float(before[corner].mean()), rel=1e-6)
    assert twin.dose_ledger() == {"points": 1, "scans": 0}

# -- the fine-tuning demo: final touch-up on the realistic sample ------------


def _demo_stack(tmp_path: Path, **updates: object) -> tuple[TwinMicroscope, Engine]:
    twin = _au_twin(**updates)
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, Engine(twin, store, bus)


def test_fine_stigmation_converges_on_au_holey(tmp_path: Path) -> None:
    """The money demo: residual A1 washes the high-mag view anisotropically
    through the aberrated-probe PSF; the hill climb restores it to <1 nm."""
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    twin, engine = _demo_stack(tmp_path, models={"keyed_noise": False})
    twin.set_field_of_view(_DEMO_FOV_M)
    twin.set_defocus(0.0)
    twin.set_control_value("A1.x", 4e-9)
    twin.set_control_value("A1.y", -3e-9)
    settings = ScanSettings(size_px=256, dwell_time_s=4e-6)
    nv_seeded = _nv(twin.render_ideal(settings))

    result = engine.run(
        StigmateHillClimb(),
        {
            "size_px": 256,
            "dwell_time_s": 4e-6,
            "initial_step_m": 4e-9,
            "min_step_m": 0.25e-9,
        },
    )
    assert result.succeeded is True
    summary = result.summary
    assert np.hypot(summary["best_a1_x_m"], summary["best_a1_y_m"]) < 1e-9
    assert 1 <= summary["iterations"] <= 60
    # keep_on_success leaves the tuned stigmators live, and the noise-free
    # view really is sharper than the mis-stigmated start.
    assert twin.get_control_value("A1.x") == pytest.approx(
        summary["best_a1_x_m"], abs=1e-12
    )
    assert _nv(twin.render_ideal(settings)) > nv_seeded


def test_autofocus_converges_on_au_holey(tmp_path: Path) -> None:
    twin, engine = _demo_stack(tmp_path)
    twin.set_field_of_view(_DEMO_FOV_M)
    twin.set_defocus(15e-9)  # a modest final-touch-up defocus error
    result = engine.run(
        AutofocusHillClimb(), {"initial_step_m": 10e-9, "min_step_m": 0.5e-9}
    )
    assert result.succeeded is True
    assert abs(result.summary["best_defocus_m"]) < 2e-9
    assert 1 <= result.summary["iterations"] <= 48


def test_autofocus_survey_run_never_keeps_an_unearned_walk(tmp_path: Path) -> None:
    """At survey magnification autofocus can walk defocus away from focus on a
    flat metric and keep it. The contract: a kept defocus is either near the start or earned
    its keep with a real metric improvement; a noise walk fails the run and
    the engine restores the starting state."""
    twin, engine = _demo_stack(tmp_path)
    twin.set_field_of_view(2e-6)
    twin.set_defocus(1e-6)  # the twin's deliberate boot defocus
    try:
        result = engine.run(AutofocusHillClimb(), {})
    except RecipeError as exc:
        assert "no focus signal" in str(exc)
        assert twin.get_defocus() == pytest.approx(1e-6)  # restored, not walked
    else:
        moved = abs(result.summary["best_defocus_m"] - 1e-6)
        assert moved <= 2 * 4e-8 or result.summary["metric_improvement"] >= 0.01


def test_stigmate_survey_run_never_keeps_a_far_walk(tmp_path: Path) -> None:
    """The same for stigmation: a 100 nm step lets the walk reach
    A1 = (-25, -100) nm at survey magnification and keep it (global variance can even
    REWARD huge A1 there). The excursion bound fails such runs; anything kept
    stays within touch-up range."""
    twin, engine = _demo_stack(tmp_path)
    twin.set_field_of_view(2e-6)
    twin.set_defocus(1e-6)
    try:
        engine.run(StigmateHillClimb(), {"initial_step_m": 100e-9})
    except RecipeError as exc:
        # Either mechanism may fire — the post-hoc guard on the finished walk,
        # or the pre-write backstop when the walk runs away monotonically (at
        # survey magnification the variance metric REWARDS growing A1, so it
        # does). The contract is the same for both and is what is asserted:
        # the excursion is named, the corrector is restored, and the operator
        # is told what to do about it rather than being handed arithmetic.
        assert "excursion bound" in str(exc)
        assert "zoom in to a fringe-bearing area" in str(exc)
        assert twin.get_control_value("A1.x") == pytest.approx(0.0)  # restored
        assert twin.get_control_value("A1.y") == pytest.approx(0.0)
    else:
        kept = np.hypot(
            twin.get_control_value("A1.x"), twin.get_control_value("A1.y")
        )
        assert kept <= 30e-9 * 1.001


# -- config wiring -----------------------------------------------------------


def test_twin_au_config_loads() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "twin-au.yaml")
    assert cfg.name == "dev-twin-au"
    assert cfg.backend.kind == "twin"
    assert cfg.backend.sample == "au_holey"
    assert cfg.backend.seed == 42
    assert cfg.backend.particle_count == 150
    assert cfg.backend.time_scale == pytest.approx(1.0)
    assert cfg.data.root == Path("outputs")


def test_config_rejects_unknown_sample() -> None:
    with pytest.raises(ValidationError):
        TwinBackendConfig(sample="diamond")  # type: ignore[arg-type]


def test_twin_mos2_config_loads_and_the_twin_dispatches_the_lattice() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "twin-mos2.yaml")
    assert cfg.name == "dev-twin-mos2"
    assert cfg.backend.kind == "twin"
    assert cfg.backend.sample == "mos2"
    assert cfg.backend.vacancy_fraction == pytest.approx(0.005)
    twin = TwinMicroscope(TwinBackendConfig(sample="mos2"))
    assert isinstance(twin._sample, MoS2Sample)
