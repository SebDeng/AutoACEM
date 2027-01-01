"""The twin renders MoS2 through the wave kernel at the column's own angles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters import twin_samples
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AtomicSample, read_xyz
from autoacem.config import SampleSpec, TwinBackendConfig, load_config
from autoacem.errors import AdapterError
from autoacem.instrument.types import ScanSettings, StagePosition

_A = 0.3160e-9
_ROW = _A * np.sqrt(3.0) / 2.0  # {100} row spacing, 0.2737 nm


def _wave_config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "smatrix_interpolation": 2,
        "smatrix_cache_dir": None,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    scope = TwinMicroscope(_wave_config())
    scope.set_defocus(0.0)
    scope.set_field_of_view(2e-9)
    return scope


def test_config_validation_ties_physics_to_the_sample_kind() -> None:
    assert TwinBackendConfig().physics == "analytic"
    with pytest.raises(ValidationError, match="wave"):
        TwinBackendConfig(physics="wave", sample="nanoparticles")
    with pytest.raises(ValidationError, match="analytic"):
        TwinBackendConfig(physics="analytic", sample="graphene")
    with pytest.raises(ValidationError, match="path"):
        TwinBackendConfig(physics="wave", sample="file")
    with pytest.raises(ValidationError, match="smatrix_interpolation"):
        TwinBackendConfig(smatrix_interpolation=7)  # not 2-3-5 smooth: no such grid
    with pytest.raises(ValidationError, match="supercell"):
        TwinBackendConfig(supercell=(0, 5))
    spec = _wave_config().sample_spec()
    assert isinstance(spec, SampleSpec) and spec.kind == "mos2" and spec.is_atomic
    assert spec.repeats == (3, 2) and spec.rotation_rad == 0.0 and spec.seed == 42


def test_atomic_sample_from_spec_seats_the_grain_and_folds_coordinates() -> None:
    sample = AtomicSample.from_spec(SampleSpec(kind="mos2", seed=42, repeats=(2, 2)))
    assert 0.0 <= sample.rotation_rad < np.pi / 3.0  # drawn from the seed, like the analytic world
    fixed = AtomicSample.from_spec(
        SampleSpec(kind="mos2", seed=42, repeats=(2, 2), rotation_rad=0.3)
    )
    assert fixed.rotation_rad == pytest.approx(0.3)
    xs = np.array([0.0, 1e-10])
    ys = np.array([0.0])
    x_a, y_a = fixed.world_to_crystal_a(xs, ys)
    assert x_a.shape == (1, 2)
    assert x_a[0, 1] == pytest.approx(np.cos(0.3)) and y_a[0, 1] == pytest.approx(-np.sin(0.3))


def test_haadf_frame_shows_the_lattice_and_z_contrast(twin: TwinMicroscope) -> None:
    settings = ScanSettings(size_px=64, dwell_time_s=10e-6)
    image = twin.render_ideal(settings, detector="HAADF")
    assert image.shape == (64, 64) and image.dtype == np.float64
    assert np.array_equal(image, twin.render_ideal(settings, detector="HAADF"))  # deterministic
    # Strongest ring at the {100} row spacing: FOV / 0.2737 nm ~ 7.3 bins.
    power = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean()))) ** 2
    fy, fx = np.mgrid[0:64, 0:64]
    radius = np.hypot(fx - 32, fy - 32).astype(int).ravel()
    profile = np.bincount(radius, power.ravel()) / np.maximum(np.bincount(radius), 1)
    peak = 3 + int(np.argmax(profile[3:32]))
    assert abs(peak - 2e-9 / _ROW) <= 1.0
    # Signal is a fraction of the incident intensity: a monolayer scatters a few percent.
    assert 1e-4 < float(image.max()) < 0.3
    # Two brightness classes of local maxima: Mo above S2.
    inner = image[1:-1, 1:-1]
    peaks = np.ones(inner.shape, dtype=bool)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            if (di, dj) != (1, 1):
                peaks &= inner > image[di : di + 62, dj : dj + 62]
    levels = np.sort(inner[peaks])
    assert levels.size >= 6 and levels[-1] > 1.5 * levels[0]


def test_bright_field_is_the_complement_of_dark_field(twin: TwinMicroscope) -> None:
    settings = ScanSettings(size_px=32, dwell_time_s=10e-6)
    haadf = twin.render_ideal(settings, detector="HAADF")
    bf = twin.render_ideal(settings, detector="BF-S")
    # BF-S is two rings reaching 9.81 mrad, and the whole detector is their
    # sum: 9.81 mrad inside the 30 mrad probe aperture, so about (9.81/30)^2 of
    # an unscattered beam can reach it, and almost all of that survives the
    # monolayer — the beam stays in the bright field. Measured 0.1085 against
    # the 0.1069 ceiling, 1.4 % over (DESIGN §3.15).
    ceiling = (9.81e-3 / 30e-3) ** 2
    assert 0.95 * ceiling < bf.mean() < 1.05 * ceiling
    assert bf.mean() > 10.0 * haadf.mean()  # bright field dwarfs the dark field
    assert np.corrcoef(haadf.ravel(), bf.ravel())[0, 1] < 0.0  # columns dark in BF


def test_camera_length_moves_the_detector_and_the_signal(twin: TwinMicroscope) -> None:
    settings = ScanSettings(size_px=16, dwell_time_s=10e-6)
    at_140 = twin.render_ideal(settings, detector="HAADF").mean()
    twin.set_camera_length(0.270)
    try:
        at_270 = twin.render_ideal(settings, detector="HAADF").mean()
        (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
        assert frame.metadata.collection_angles_rad[0] == pytest.approx(61e-3 * 140 / 270)
    finally:
        twin.set_camera_length(0.140)
    assert at_270 > 1.5 * at_140  # the inner angle drops to 32 mrad: more scattering collected


def test_counts_follow_probe_current_and_dwell() -> None:
    dim = TwinMicroscope(_wave_config(probe_current_a=10e-12, seed=7))
    bright = TwinMicroscope(_wave_config(probe_current_a=100e-12, seed=7))
    for scope in (dim, bright):
        scope.set_defocus(0.0)
        scope.set_field_of_view(2e-9)
    settings = ScanSettings(size_px=16, dwell_time_s=20e-6)
    (a,) = dim.acquire_stem_frames(settings, ["HAADF"])
    (b,) = bright.acquire_stem_frames(settings, ["HAADF"])
    assert a.data.dtype == np.uint16
    assert 5.0 < b.data.mean() / max(a.data.mean(), 1e-9) < 20.0
    (c,) = bright.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=2e-6), ["HAADF"])
    assert 5.0 < b.data.mean() / max(c.data.mean(), 1e-9) < 20.0


def test_survey_magnification_is_an_honest_flat_film(twin: TwinMicroscope) -> None:
    twin.set_field_of_view(2e-7)
    try:
        image = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), detector="HAADF")
    finally:
        twin.set_field_of_view(2e-9)
    assert float(image.std()) < 1e-3 * float(image.mean())
    resolved = twin.render_ideal(ScanSettings(size_px=64, dwell_time_s=1e-6), detector="HAADF")
    assert float(image.mean()) == pytest.approx(float(resolved.mean()), rel=0.1)


def test_region_is_the_crop_of_the_full_frame_and_stage_moves_translate(
    twin: TwinMicroscope,
) -> None:
    from autoacem.instrument.types import ScanRegion

    full = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), detector="HAADF")
    crop = twin.render_ideal(
        ScanSettings(
            size_px=32,
            dwell_time_s=1e-6,
            region=ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25),
        ),
        detector="HAADF",
    )
    assert np.array_equal(crop, full[16:24, 8:24])
    twin.move_stage(StagePosition(x=3.16e-10 * 3))  # one supercell along x: periodic
    try:
        moved = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6), detector="HAADF")
    finally:
        twin.move_stage(StagePosition(x=0.0))
    assert np.allclose(moved, full, rtol=1e-3, atol=1e-6 * float(full.max()))


def test_rotation_turns_the_lattice_in_the_frame() -> None:
    a = TwinMicroscope(_wave_config(rotation_rad=0.0, supercell=(3, 2)))
    b = TwinMicroscope(_wave_config(rotation_rad=np.radians(20.0), supercell=(3, 2)))
    for scope in (a, b):
        scope.set_defocus(0.0)
        scope.set_field_of_view(2e-9)
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)

    def spot_angle(image: np.ndarray) -> float:
        power = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean()))) ** 2
        rows, cols = np.mgrid[0:64, 0:64]
        dy, dx = rows - 32, cols - 32
        ring = (np.hypot(dx, dy) > 4) & (np.hypot(dx, dy) < 12)
        spot = np.unravel_index(int(np.argmax(np.where(ring, power, 0.0))), power.shape)
        return float(np.degrees(np.arctan2(dy[spot], dx[spot])) % 60.0)

    turned = spot_angle(b.render_ideal(settings, detector="HAADF"))
    flat = spot_angle(a.render_ideal(settings, detector="HAADF"))
    delta = (turned - flat + 30.0) % 60.0 - 30.0
    assert abs(abs(delta) - 20.0) < 3.0


def test_vacancies_remove_s2_columns_in_the_wave_world() -> None:
    perfect = TwinMicroscope(_wave_config(vacancy_fraction=0.0, supercell=(4, 3)))
    # 0.2 is the schema's ceiling on vacancy_fraction, and a heavily holed film.
    holed = TwinMicroscope(_wave_config(vacancy_fraction=0.2, supercell=(4, 3)))
    for scope in (perfect, holed):
        scope.set_defocus(0.0)
        scope.set_field_of_view(2.5e-9)
    settings = ScanSettings(size_px=48, dwell_time_s=1e-6)
    p = perfect.render_ideal(settings, detector="HAADF")
    h = holed.render_ideal(settings, detector="HAADF")
    assert h.mean() < p.mean()
    assert h.max() == pytest.approx(p.max(), rel=0.05)  # Mo columns intact


def test_the_wave_config_example_loads_and_lists_the_table(tmp_path: Path) -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "twin-mos2-wave.yaml")
    assert cfg.backend.kind == "twin" and cfg.backend.physics == "wave"
    assert cfg.backend.sample == "mos2"
    twin = TwinMicroscope(
        cfg.backend.model_copy(update={"supercell": (2, 2), "smatrix_cache_dir": tmp_path})
    )
    assert twin.list_stem_detectors() == ["HAADF", "BF-S", "DF-S"]
    assert len(twin.list_stem_segments()) == 17
    assert list(tmp_path.glob("*.npz")) == []  # nothing built until a frame asks
    twin.set_field_of_view(1e-9)
    twin.render_ideal(ScanSettings(size_px=16, dwell_time_s=1e-6), detector="HAADF")
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_read_xyz_needs_a_lattice_and_builds_a_crystal(tmp_path: Path) -> None:
    path = tmp_path / "flake.xyz"
    path.write_text(
        '3\nLattice="6.32 0 0 0 5.47 0 0 0 10" origin=test\nMo 0 0 0\nS 0 1.82 1.59\nS 0 1.82 -1.59\n',
        encoding="utf-8",
    )
    crystal = read_xyz(path)
    assert crystal.cell_a == pytest.approx((6.32, 5.47)) and crystal.numbers.tolist() == [
        42,
        16,
        16,
    ]
    bad = tmp_path / "bad.xyz"
    bad.write_text("1\nno lattice here\nC 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Lattice"):
        read_xyz(bad)


def test_read_xyz_refuses_a_file_that_disagrees_with_itself(tmp_path: Path) -> None:
    """A half-read file would be hashed and cached as if it were the structure."""
    lattice = 'Lattice="6.32 0 0 0 5.47 0 0 0 10"'
    short = tmp_path / "short.xyz"
    short.write_text(f"5\n{lattice}\nMo 0 0 0\nS 0 1.82 1.59\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header says 5 atoms, the file carries 2"):
        read_xyz(short)
    alien = tmp_path / "alien.xyz"
    alien.write_text(f"1\n{lattice}\nXx 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown element"):
        read_xyz(alien)
    headerless = tmp_path / "headerless.xyz"
    headerless.write_text(f"Mo 0 0 0\n{lattice}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an atom count"):
        read_xyz(headerless)
    skewed = tmp_path / "skewed.xyz"
    skewed.write_text('1\nLattice="6.32 0 0 0 5.47 0 1 1 10"\nMo 0 0 0\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rectangular"):
        read_xyz(skewed)


def test_read_xyz_bounds_the_read_and_never_quotes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path arrives over HTTP, so the refusals must not read the file out loud.

    ``POST /api/twin/sample`` puts a ValueError raised here into a 400 body.
    A message that quoted the line it choked on would turn the route into a
    first-line reader for every file the service user can open, and an
    unbounded read would turn it into a way to hand the process a 40 GB blob.
    """
    lattice = 'Lattice="6.32 0 0 0 5.47 0 0 0 10"'
    secret = "SECRET-PAYROLL-2026"
    cases = [
        (f"{secret}\n{secret}\n", "the first line must be an atom count"),
        (f'1\nLattice="{secret} 0 0 0 0 0 0 0 0"\nMo 0 0 0\n', "must be nine numbers"),
        (f"1\n{lattice}\n{secret}\n", "four fields"),
        (f"1\n{lattice}\nXx 0 0 0 {secret}\n", "unknown element"),
        (f"1\n{lattice}\nMo 0 0 {secret}\n", "three numbers after the symbol"),
    ]
    for index, (text, expected) in enumerate(cases):
        path = tmp_path / f"case{index}.xyz"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=expected) as caught:
            read_xyz(path)
        assert secret not in str(caught.value), str(caught.value)

    # The size is taken from the filesystem before a byte is read, so the
    # limit is enforced on the file rather than on what fitted into memory.
    monkeypatch.setattr(twin_samples, "_XYZ_MAX_BYTES", 8)
    big = tmp_path / "big.xyz"
    big.write_text(f"1\n{lattice}\nMo 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="past the 8-byte limit") as caught:
        read_xyz(big)
    assert str(big) in str(caught.value)  # which file, and how big it is allowed to be


def test_round_residuals_reach_the_probe(twin: TwinMicroscope) -> None:
    """C3/C5 are twin state, not driven controls — and now they are reachable.

    ``Aberrations`` has carried them and ``chi`` has used them since the
    kernel landed, but nothing on the twin could set them: the config had no
    field and ``_current_aberrations`` left them at zero, so the supercell
    cache hashed a number that could never change.
    """
    assert TwinBackendConfig().c3_m == 0.0 and TwinBackendConfig().c5_m == 0.0
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    corrected = twin.render_ideal(settings, detector="HAADF")
    residual = TwinMicroscope(_wave_config(c3_m=1e-3))
    residual.set_defocus(0.0)
    residual.set_field_of_view(2e-9)
    blurred = residual.render_ideal(settings, detector="HAADF")

    def contrast(image: np.ndarray) -> float:
        return float(image.std() / image.mean())

    assert not np.allclose(corrected, blurred)
    # 1 mm of Cs at 30 mrad is ~300 radians of phase across the aperture: the
    # probe is spread over the cell and the lattice contrast goes with it.
    assert contrast(blurred) < 0.5 * contrast(corrected)


def test_a_short_camera_length_is_refused_rather_than_built(twin: TwinMicroscope) -> None:
    """The band grows as CL shrinks; past the cap it is neither paraxial nor affordable."""
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    twin.set_camera_length(0.050)
    try:
        with pytest.raises(AdapterError) as caught:
            twin.acquire_stem_frames(settings, ["HAADF"])
        message = str(caught.value)
        assert "50.0 mm" in message and "HAADF" in message and "560 mrad" in message
        assert "300 mrad" in message and "longer camera length" in message
        # The refusal is a refusal, not a half-move: nothing about the twin
        # changed, and the operator's next frame at a sane camera length works.
        assert twin.get_camera_length() == 0.050
    finally:
        twin.set_camera_length(0.140)
    assert twin.render_ideal(settings, detector="HAADF").shape == (16, 16)
