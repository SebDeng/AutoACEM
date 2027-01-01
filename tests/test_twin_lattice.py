"""The lattice at 3 Mx (DESIGN §3.35, piece 5): the columns, and that a frame shows them only
with the crystal near its zone, the probe tuned and the focus right. The trial's twin draws
the columns its crystal's table computes (``autoacem_optics.wave.columns``); the motif of the
first tests is what a twin without a table draws."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from autoacem.adapters import twin_lattice
from autoacem.instrument.types import ScanSettings, StagePosition
from twin_world import TUNED, centre, mid, to_zone, trial_twin

A = 0.3905e-9
SIGMA = 28e-12
STO = ((0.0, 0.0, 1.0), (0.5, 0.5, 0.62), (0.5, 0.0, 0.12), (0.0, 0.5, 0.12))
FIELD = 18.5e-9  # 512 px of 36 pm: the trial's last frames


# -- the columns --------------------------------------------------------------------------------


def _at(x: float, y: float) -> float:
    return float(twin_lattice.pattern(np.array([x * A]), np.array([y * A]),
                                      motif=STO, a_m=A, sigma_m=SIGMA)[0])


def test_each_column_stands_where_the_motif_puts_it_by_its_weight() -> None:
    sr, tio, o, between = _at(0, 0), _at(0.5, 0.5), _at(0.5, 0), _at(0.25, 0.25)
    assert sr > tio > o > 1.0 > between
    assert tio / sr == pytest.approx(0.62, abs=0.01) and o / sr == pytest.approx(0.12, abs=0.01)
    assert abs(between) < 0.02
    assert _at(1, 0) == pytest.approx(sr) and _at(3.5, -2.5) == pytest.approx(tio)


def test_the_pattern_keeps_the_mean_so_the_window_s_grey_level_stands() -> None:
    px = FIELD / 512
    u = np.arange(512) * px
    pattern = twin_lattice.pattern(u[None, :], u[:, None], motif=STO, a_m=A, sigma_m=SIGMA,
                                   pixel_m=px)
    assert float(pattern.mean()) == pytest.approx(1.0, abs=0.01)


def test_a_frame_too_coarse_to_hold_the_lattice_shows_none() -> None:
    assert twin_lattice.coefficients(STO, A, SIGMA, 0.25e-9) == []
    assert len(twin_lattice.coefficients(STO, A, SIGMA, 36e-12)) > 40
    flat = twin_lattice.pattern(np.linspace(0, 5e-9, 50), np.zeros(50), motif=STO, a_m=A,
                                sigma_m=SIGMA, pixel_m=0.25e-9)
    assert np.all(flat == 1.0)


def test_the_contrast_halves_at_the_half_width_and_is_gone_a_degree_off() -> None:
    assert twin_lattice.visibility(0.0, 8e-3) == 1.0
    assert twin_lattice.visibility(8e-3, 8e-3) == pytest.approx(0.5)
    assert twin_lattice.visibility(17.5e-3, 8e-3) < 0.05


# -- the trial's last frame ---------------------------------------------------------------------


def _dark(mic, frame) -> float:
    """The dark level a frame sits on, as the twin's truth of it says (DESIGN §3.14.1, §3.42):
    the counts no electron made. 0 on a twin whose detector has no levels."""
    assert "detector_levels" not in frame.metadata.extra  # the twin's to know, not the frame's
    return float(mic.frame_truth(frame).get("detector_levels", {}).get("dark_counts", 0.0))


def _contrast(mic, px: int = 256) -> float:
    """The signal's contrast: its spread over its level above the dark."""
    mic.set_field_of_view(FIELD * px / 512)
    frames = mic.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=4e-6), ["HAADF"])
    data = np.asarray(frames[0].data, dtype=float)
    return float(data.std() / (data.mean() - _dark(mic, frames[0])))


@pytest.fixture(scope="module")
def on_zone():
    """The trial's twin on the window, on its zone, in focus, as the reload left the probe."""
    mic = trial_twin()
    centre(mic, *mid(mic._sample.lamella_parts()[0]["window"]))
    to_zone(mic)
    mic.set_column_valves(True)
    return mic


def test_atoms_need_the_zone_the_tune_and_the_focus_all_three(on_zone) -> None:
    mic = on_zone
    mic.set_defocus(-mic.corrector_state()["C1"][0] / 1.37)
    untuned = _contrast(mic)  # on the zone and in focus, but the reload's probe
    mic.set_corrector_state(TUNED)
    mic.set_defocus(0.0)
    atoms = _contrast(mic)
    mic.set_defocus(40e-9 / 1.37)
    defocused = _contrast(mic)
    mic.set_defocus(0.0)
    assert atoms > 0.3  # columns, on the background that 100 nm of crystal fills in
    assert untuned < 0.1 and defocused < 0.1  # shot noise and little else
    # A height error does what a focus error does: 60 nm of Z is 47 nm of focus.
    here = mic.get_stage().z
    mic.move_stage(StagePosition(z=here + 60e-9))
    assert _contrast(mic) < 0.1
    mic.move_stage(StagePosition(z=here - 3e-6))
    mic.move_stage(StagePosition(z=here))
    assert _contrast(mic) == pytest.approx(atoms, rel=0.1)


def _spot(data: np.ndarray, at: tuple[int, int]) -> float:
    """How strong one fringe is: the frame's Fourier amplitude at ``at``, against its mean."""
    f = np.abs(np.fft.fft2(data - data.mean())) / data.size / data.mean()
    return float(f[at[0] % data.shape[0], at[1] % data.shape[1]])


def _frame(mic, px: int = 256) -> np.ndarray:
    """A frame's signal above its dark level."""
    mic.set_field_of_view(FIELD * px / 512)
    frames = mic.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=4e-6), ["HAADF"])
    return np.asarray(frames[0].data, dtype=float) - _dark(mic, frames[0])


def test_a_tilt_takes_the_fringes_across_it_first(on_zone) -> None:
    mic = on_zone
    mic.set_corrector_state(TUNED)
    mic.set_defocus(0.0)
    on = _frame(mic)
    # The two strongest fringes of the frame on its zone: the two {110} sets.
    f = np.abs(np.fft.fft2(on - on.mean()))
    f[0, 0] = 0.0
    n = on.shape[0]

    def strongest() -> tuple[int, int]:
        row, col = np.unravel_index(np.argmax(f), f.shape)
        f[row, col], f[-row, -col] = 0.0, 0.0
        return (int((row + n // 2) % n - n // 2), int((col + n // 2) % n - n // 2))

    first = strongest()
    # Its partner is the strongest spot as far out: the HAADF's lag along the fast axis
    # (DESIGN §3.14.1) takes 7 % off the set whose spots lie across it, and a {200} spot can
    # then outshine it.
    radius = math.hypot(*first)
    rows, cols = np.meshgrid(np.fft.fftfreq(n, 1.0 / n), np.fft.fftfreq(n, 1.0 / n), indexing="ij")
    f[np.abs(np.hypot(rows, cols) - radius) > 0.1 * radius] = 0.0
    second = strongest()
    assert abs(first[0] * second[0] + first[1] * second[1]) < 0.1 * (first[0] ** 2 + first[1] ** 2)
    strong = (_spot(on, first), _spot(on, second))
    # A third of a degree is nothing under a 30 mrad probe.
    to_zone(mic, off_deg=(0.3, 0.0))
    near = _frame(mic)
    assert _spot(near, first) > 0.9 * strong[0] and _spot(near, second) > 0.9 * strong[1]
    # Two degrees: one set of planes is still nearly edge-on and keeps its fringes, the other
    # has lost most of its own. Lines, where there were atoms.
    to_zone(mic, off_deg=(2.0, 0.0))
    lines = _frame(mic)
    kept = sorted((_spot(lines, first) / strong[0], _spot(lines, second) / strong[1]))
    to_zone(mic)
    assert kept[0] < 0.5 and kept[1] > 1.5 * kept[0]
    assert lines.std() / lines.mean() < 0.8 * on.std() / on.mean()


def test_far_off_the_zone_and_off_every_plane_there_is_no_lattice(on_zone) -> None:
    mic = on_zone
    mic.set_corrector_state(TUNED)
    mic.set_defocus(0.0)
    on = _contrast(mic)
    # 7 degrees off, midway between the {100} and {110} planes: solve for the stage's tilt
    # that puts the beam there in the crystal's axes.
    fx, fy = mic._sample._first_axis
    turn, far = math.radians(22.5), math.radians(7.0)
    want = np.array([far * math.cos(turn), far * math.sin(turn)])
    b, a = np.linalg.solve(np.array([[-fx, -fy], [fy, -fx]]), want)
    to_zone(mic, off_deg=(math.degrees(a), math.degrees(b)))
    x, y = mic._sample.beam_in_crystal(np.array(a), np.array(b))
    assert math.hypot(float(x), float(y)) == pytest.approx(far, rel=0.05)
    lost = _contrast(mic)
    to_zone(mic)
    assert lost < 0.1 < on


def test_the_lattice_is_where_the_crystal_is_and_nowhere_else(on_zone) -> None:
    mic = on_zone
    mic.set_corrector_state(TUNED)
    mic.set_defocus(0.0)
    assert _contrast(mic) > 0.3
    window = mid(mic._sample.lamella_parts()[0]["window"])
    centre(mic, *mid(mic._sample.lamella_parts()[0]["cap"]))
    cap = _contrast(mic)  # grain, and no columns
    centre(mic, *window)
    assert 0.1 < cap < 0.5
    # A frame of the whole window is too coarse to hold a lattice: its grey level stands.
    mic.set_field_of_view(5.56e-6)
    frames = mic.acquire_stem_frames(ScanSettings(size_px=256, dwell_time_s=2e-6), ["HAADF"])
    middle = np.asarray(frames[0].data, dtype=float)[118:138, 118:138]
    assert float(middle.std() / middle.mean()) < 0.1


def test_the_columns_table_is_held_to_the_twin_s_probe() -> None:
    from autoacem.adapters.twin_weather import still
    from autoacem.config import create_microscope, load_config
    from twin_world import TRIAL

    config = still(load_config(TRIAL))
    wrong = config.model_copy(update={"backend": config.backend.model_copy(update={"aperture_rad": 21.4e-3})})
    mic = create_microscope(wrong)
    centre(mic, *mid(mic._sample.lamella_parts()[0]["window"]))
    mic.set_column_valves(True)
    mic.set_field_of_view(FIELD / 2)
    with pytest.raises(ValueError, match="tabled for 300 kV and a 30.0 mrad probe"):
        mic.acquire_stem_frames(ScanSettings(size_px=256, dwell_time_s=4e-6), ["HAADF"])
    # A frame too coarse to hold a lattice never asks the table.
    mic.set_field_of_view(5.56e-6)
    mic.acquire_stem_frames(ScanSettings(size_px=256, dwell_time_s=2e-6), ["HAADF"])


# -- far from focus: no phantom (DESIGN §3.36) --------------------------------------------------

#: ``image-field``'s search frame: 512 px over its 3 Mx field, 4 us a pixel.
SEARCH_FIELD_M = 794.0699 * 140.0 / 3000.0 * 1e-9
SEARCH = ScanSettings(size_px=512, dwell_time_s=4e-6)
#: Frequencies of that frame's grid (row, rfft column) in SrTiO3's band, 2.6 to 5.2 /nm: where
#: the trial's lamella puts its {100}, {110} and {200} spots.
BAND = ((17, 94), (111, 77), (34, 188))
#: Probe defoci where the kernel's fold made a phantom on that frame (DESIGN §3.36: 92, 69, 416
#: and 1292 at the first four). The probe is computed on its own grid up to 870 nm; at 1250 and
#: 1400 nm it is past the largest grid, and only the columns' mean passes.
FAR_M = (370e-9, 730e-9, 870e-9, 1250e-9, 1400e-9)
#: probetune fine's shape stack (``probetune.profile.Fine``): 1024 px of 10 nm.
SHAPE_FIELD_M = 1.0e-8
SHAPE = ScanSettings(size_px=1024, dwell_time_s=1e-6)


def _autocorrelation(aberrations, q: np.ndarray, wavelength: float, alpha: float, dk: float) -> complex:
    """The probe intensity's transfer at ``q`` (1/m) straight from its definition: the aperture's
    autocorrelation with the wave's phase, summed on a grid of ``dk`` that resolves it."""
    from autoacem.physics import chi

    edge = alpha / wavelength
    k = (np.arange(int(2 * edge / dk) + 4) - (int(2 * edge / dk) + 4) / 2) * dk
    kx, ky = np.meshgrid(k, k)
    inside = (wavelength * kx) ** 2 + (wavelength * ky) ** 2 <= alpha**2
    shifted = (wavelength * (kx + q[0])) ** 2 + (wavelength * (ky + q[1])) ** 2 <= alpha**2
    both = inside & shifted
    here = chi(wavelength * kx[both], wavelength * ky[both], aberrations, wavelength)
    there = chi(wavelength * (kx[both] + q[0]), wavelength * (ky[both] + q[1]), aberrations, wavelength)
    return complex(np.sum(np.exp(1j * (here - there))) / inside.sum())


def test_far_from_focus_the_columns_pass_what_the_probe_passes() -> None:
    from autoacem.adapters import twin_raster
    from autoacem.physics import Aberrations, wavelength_m

    px = SEARCH_FIELD_M / 512
    optics = (wavelength_m(300e3), 30e-3)
    sampling = max(optics[0], 2 * 1.15 * px * optics[1])  # the kernel's (twin_raster)
    tuned = Aberrations(c1_m=0.0, a2_m=20e-9 + 10e-9j, b2_m=4e-9 - 3e-9j, c3_m=-0.956e-6)
    # In focus the kernel holds the probe, and the columns are imaged as they always were.
    assert twin_raster.lattice_transfer({}, tuned, (0.0, 0.0), px, (512, 512), optics) is None
    far = dataclasses.replace(tuned, c1_m=870e-9)
    lattice = twin_raster.lattice_transfer({}, far, (0.0, 0.0), px, (512, 512), optics)
    kernel = twin_raster.psf_transfer({}, far, (0.0, 0.0), px, (512, 512), optics)
    assert lattice is not None
    for row, col in BAND:
        q = np.array([np.fft.rfftfreq(512, d=px)[col], np.fft.fftfreq(512, d=px)[row]])
        truth = abs(_autocorrelation(far, q, sampling, optics[1], 0.006e9))
        # 870 nm out, the probe passes ~1e-4 where it passes ~0.65 in focus. The lattice's
        # transfer meets that within a third, a finite grid's error at that level; the kernel's
        # fold passed up to 140 times more, which was the phantom of DESIGN §3.36.
        assert 0.6 < abs(lattice[row, col]) / truth < 1.6
        assert truth < 5e-4
    q = np.array([np.fft.rfftfreq(512, d=px)[77], np.fft.fftfreq(512, d=px)[111]])
    assert abs(kernel[111, 77]) > 50 * abs(_autocorrelation(far, q, sampling, optics[1], 0.006e9))


def test_past_the_largest_grid_only_the_columns_mean_passes() -> None:
    from autoacem.adapters import twin_raster
    from autoacem.physics import Aberrations, wavelength_m

    px = SEARCH_FIELD_M / 512
    optics = (wavelength_m(300e3), 30e-3)
    # The probe grid is 129 px * fill / 0.5; past 2048 px only the mean is kept.
    edge = twin_raster._LATTICE_PROBE_MAX_PX * twin_raster._PROBE_FILL / 129
    under, over = Aberrations(c1_m=1100e-9), Aberrations(c1_m=1400e-9)
    assert twin_raster.probe_fill(under, (0.0, 0.0), px, 129, optics) < edge
    assert twin_raster.probe_fill(over, (0.0, 0.0), px, 129, optics) > edge
    computed = twin_raster.lattice_transfer({}, under, (0.0, 0.0), px, (512, 512), optics)
    mean = twin_raster.lattice_transfer({}, over, (0.0, 0.0), px, (512, 512), optics)
    assert computed is not None and np.count_nonzero(np.abs(computed) > 1e-9) > 1000
    assert mean is not None and mean.shape == computed.shape
    assert mean[0, 0] == 1.0 and np.count_nonzero(mean) == 1


def _search_score(mic) -> float:
    from autoacem.trial.image.scores import lattice_only

    frames = mic.acquire_stem_frames(SEARCH, ["HAADF"])
    return lattice_only(np.asarray(frames[0].data, dtype=float), SEARCH_FIELD_M * 1e9 / 512)


def test_far_from_focus_the_search_finds_no_lattice_and_in_focus_it_is_as_it_was(
    on_zone, monkeypatch
) -> None:
    from autoacem.adapters import twin_raster
    from autoacem.trial.image.search import found_lattice

    mic = on_zone
    mic.set_corrector_state(TUNED)
    mic.set_field_of_view(SEARCH_FIELD_M)
    mic.set_defocus(0.0)
    focus = mic._ideal_image(SEARCH)
    mic.set_defocus(600e-9 / 1.37)
    noise = [_search_score(mic) for _ in range(3)]
    after = []
    for c1 in FAR_M:
        # The objective's setting for this probe defocus: the trial's defocus scale is 1.37.
        # 870 nm is DESIGN §3.36's: the objective at ~-240 nm with the height off.
        mic.set_defocus(c1 / 1.37)
        assert mic._probe_aberrations().c1_m == pytest.approx(c1)
        after.append(_search_score(mic))
    # No lattice by image-field's rule: noise frames score 14 to 21 (``trial/image/search.py``).
    assert max(after) < 40 and not any(found_lattice([*noise, score]) for score in after)
    # In focus nothing changed: the frame is the one the kernel alone made, to the bit.
    monkeypatch.setattr(twin_raster, "_PROBE_FILL", math.inf)
    mic.set_defocus(0.0)
    kernel_focus = mic._ideal_image(SEARCH)
    monkeypatch.undo()
    assert np.array_equal(focus, kernel_focus)
    assert _search_score(mic) > 1e4


def test_a_dosed_frame_far_from_focus_keeps_its_mark_and_shows_no_lattice(on_zone) -> None:
    mic = on_zone
    mic.set_corrector_state(TUNED)
    mic.set_field_of_view(SEARCH_FIELD_M)
    mic.set_defocus(870e-9 / 1.37)
    clean = mic._ideal_image(SEARCH)
    # Scan dose thins the frame's left half to 40 % (``twin_raster.removal``). The columns there
    # are thinned with the rest of the field; were they not, the field less the columns would
    # carry them, negated, through the kernel's fold.
    config = mic._config
    per_m2 = -math.log(0.4) * config.sputter_dwell_s / (2.0 * math.pi * config.crater_radius_m**2)
    # The field's middle on the specimen, foreshortened about the stage position as the raster is.
    middle, _ = mic._on_specimen(
        float(mic._stage.x) + mic._beam_shift.x, float(mic._stage.y) + mic._beam_shift.y
    )
    rect = (middle - 1e-6, -1.0, middle, 1.0, per_m2)
    mic._dose_rects.append(rect)
    try:
        dosed = mic._ideal_image(SEARCH)
        score = _search_score(mic)
    finally:
        mic._dose_rects.remove(rect)
    left, right = slice(32, 224), slice(288, 480)
    assert dosed[:, left].mean() / clean[:, left].mean() == pytest.approx(0.4, abs=0.03)
    assert dosed[:, right].mean() / clean[:, right].mean() == pytest.approx(1.0, abs=0.03)
    assert score < 40


def test_in_the_weather_the_drifted_canvas_shows_no_phantom_either(monkeypatch) -> None:
    from pathlib import Path

    from autoacem.adapters import twin_raster
    from autoacem.adapters.twin_weather import with_weather
    from autoacem.config import create_microscope, load_config
    from twin_world import TRIAL

    weather = Path(__file__).resolve().parents[1] / "configs" / "twin-weather.yaml"
    mic = create_microscope(with_weather(load_config(TRIAL), weather))
    centre(mic, *mid(mic._sample.lamella_parts()[0]["window"]))
    to_zone(mic)
    mic.set_column_valves(True)
    mic.set_corrector_state(TUNED)
    mic.set_field_of_view(SEARCH_FIELD_M)
    shapes: list[tuple[int, int]] = []
    real = twin_raster.lattice_transfer

    def spy(cache, aberrations, tilt_rad, px, shape, optics):
        shapes.append((int(shape[0]), int(shape[1])))
        return real(cache, aberrations, tilt_rad, px, shape, optics)

    monkeypatch.setattr(twin_raster, "lattice_transfer", spy)
    scores = []
    for c1 in (860e-9, 870e-9, 880e-9):
        mic.set_defocus(c1 / 1.37)
        scores.append(_search_score(mic))
    # The twin before scored 88, 323 and 62 at these (DESIGN §3.36).
    assert max(scores) < 40
    # The drift pads the canvas's axes by different amounts, and the probe is folded onto a
    # canvas that is not square.
    assert shapes and any(rows != cols for rows, cols in shapes)


def _largest_fringed_particle(gold) -> int:
    """The largest gold particle with one set of fringes: a test's field to put them in."""
    plain = np.flatnonzero(gold._fringed & ~gold._twinned & ~gold._crossed)
    return int(plain[np.argmax(gold._radii[plain])])


def test_each_lattice_world_says_which_part_of_its_field_the_lattice_is(on_zone, monkeypatch) -> None:
    from autoacem.adapters.twin_samples import (
        _MOS2_BACKGROUND_WEIGHT,
        AuHoleySample,
        MoS2Sample,
        background_texture,
    )

    grid = (np.arange(128) - 64) * (SEARCH_FIELD_M / 512)
    coarse = (np.arange(64) - 32) * 20e-9
    # The lamella: its columns are the field less the same field drawn without them.
    lamellae = on_zone._sample
    x, y = mid(lamellae.lamella_parts()[0]["window"])
    field, columns = lamellae.render_lattice(x + grid, y + grid)
    assert np.array_equal(field, lamellae.render(x + grid, y + grid))
    assert columns is not None and columns.std() > 0.1 * field.mean()
    monkeypatch.setattr(lamellae, "_column_terms", lambda *args: None)
    assert np.allclose(field - columns, lamellae.render(x + grid, y + grid), rtol=0.0, atol=1e-12)
    monkeypatch.undo()
    assert lamellae.render_lattice(x + coarse, y + coarse)[1] is None
    # MoS2: its columns, on the support's texture.
    mos2 = MoS2Sample(42, 0.005)
    field, columns = mos2.render_lattice(grid, grid)
    assert np.array_equal(field, mos2.render(grid, grid))
    assert columns is not None
    texture = _MOS2_BACKGROUND_WEIGHT * background_texture(grid, grid, 42.0)
    assert np.allclose(field - columns, texture, rtol=0.0, atol=1e-12)
    field, none = mos2.render_lattice(coarse, coarse)
    assert none is None and np.array_equal(field, mos2.render(coarse, coarse))
    # Gold: each particle's fringes, at its own spacing, and nothing else.
    gold = AuHoleySample(42, 150)
    k = _largest_fringed_particle(gold)
    px = 12.8e-9 / 512
    xs = gold._centers[k][0] + (np.arange(256) - 128) * px
    ys = gold._centers[k][1] + (np.arange(256) - 128) * px
    field, fringes = gold.render_lattice(xs, ys)
    assert np.array_equal(field, gold.render(xs, ys))
    assert fringes is not None
    power = np.abs(np.fft.rfft2(fringes))
    power[0, 0] = 0.0
    row, col = np.unravel_index(np.argmax(power), power.shape)
    spacing = 1.0 / math.hypot(np.fft.fftfreq(256, d=px)[row], np.fft.rfftfreq(256, d=px)[col])
    assert spacing == pytest.approx(gold._d_spacings[k], rel=0.05)
    coarse_gold = gold._centers[k][0] + coarse, gold._centers[k][1] + coarse
    assert gold.render_lattice(*coarse_gold)[1] is None


@pytest.mark.parametrize("world", ["mos2", "au_holey"])
def test_far_from_focus_mos2_and_the_gold_fringes_show_no_phantom_either(world, monkeypatch) -> None:
    from autoacem.adapters import twin_raster
    from autoacem.adapters.twin import TwinMicroscope
    from autoacem.config import TwinBackendConfig
    from autoacem.trial.image.scores import lattice_only
    from autoacem.trial.image.search import found_lattice

    if world == "mos2":
        # ``configs/twin-mos2.yaml``'s world at an atomic field. The twin before scored 3,839,
        # 123,912 and 34,693 here, and over the rule at 49 of 101 defoci from 300 to 1300 nm
        # (DESIGN §3.36).
        mic = TwinMicroscope(TwinBackendConfig(seed=42, sample="mos2", vacancy_fraction=0.005))
        field, far = 37.06e-9, (430e-9, 730e-9, 1250e-9)
    else:
        # ``configs/twin-au.yaml``'s world on a particle's fringes; before, 7,022, 2,672 and
        # 3,981, and over the rule at 16 of 61 defoci from 100 to 1300 nm.
        mic = TwinMicroscope(TwinBackendConfig(seed=42, sample="au_holey", particle_count=150))
        k = _largest_fringed_particle(mic._sample)
        x, y = mic._sample._centers[k]
        mic.move_stage(StagePosition(x=float(x), y=float(y)))
        field, far = 12.8e-9, (260e-9, 520e-9, 780e-9)
    settings = ScanSettings(size_px=512, dwell_time_s=4e-6)
    mic.set_field_of_view(field)

    def score() -> float:
        frames = mic.acquire_stem_frames(settings, ["HAADF"])
        return lattice_only(np.asarray(frames[0].data, dtype=float), field * 1e9 / 512)

    mic.set_defocus(0.0)
    assert mic._probe_aberrations().c1_m == pytest.approx(0.0, abs=1e-12)
    assert score() > 1e4
    mic.set_defocus(600e-9)
    noise = [score() for _ in range(2)]
    after = []
    for c1 in far:
        mic.set_defocus(c1)
        assert mic._probe_aberrations().c1_m == pytest.approx(c1)
        after.append(score())
    assert max(after) < 40 and not any(found_lattice([*noise, a]) for a in after)
    # In focus the frame is the kernel's, to the bit (both drawn after the same dose: the
    # frames' electrons knock out MoS2's sulfur).
    mic.set_defocus(0.0)
    focus = mic._ideal_image(settings)
    monkeypatch.setattr(twin_raster, "_PROBE_FILL", math.inf)
    assert np.array_equal(focus, mic._ideal_image(settings))


def test_on_probetune_s_shape_field_the_threshold_is_the_pixel_s(on_zone, monkeypatch) -> None:
    from autoacem.adapters import twin_raster

    mic = on_zone
    mic.set_field_of_view(SHAPE_FIELD_M)
    px = SHAPE_FIELD_M / 1024
    optics = twin_raster.probe_optics(mic._config)
    # The tuned probe in focus is well inside the kernel's 1.26 nm: the frame is the kernel's.
    mic.set_corrector_state(TUNED)
    mic.set_defocus(0.0)
    tuned = mic._ideal_image(SHAPE)
    monkeypatch.setattr(twin_raster, "_PROBE_FILL", math.inf)
    assert np.array_equal(tuned, mic._ideal_image(SHAPE))
    monkeypatch.undo()
    # The reload's untuned probe, in focus, spans 1.56 of it on these 9.8 pm pixels. Its columns
    # now pass what the probe passes, to a few per cent; the kernel's fold passed up to 4 times
    # that (DESIGN §3.36).
    reload = trial_twin().corrector_state()
    try:
        mic.set_corrector_state(reload)
        mic.set_defocus(-reload["C1"][0] / 1.37)
        probe, tilt = mic._probe_aberrations(), mic._beam_tilt_rad
    finally:
        mic.set_corrector_state(TUNED)
        mic.set_defocus(0.0)
    assert probe.c1_m == pytest.approx(0.0, abs=1e-12)
    assert twin_raster.probe_fill(probe, tilt, px, 129, optics) > 1.0
    transfer = twin_raster.lattice_transfer({}, probe, tilt, px, (1024, 1024), optics)
    assert transfer is not None
    sampling = max(optics[0], 2 * 1.15 * px * optics[1])  # the kernel's (twin_raster)
    for row, col in ((26, 26), (0, 26), (36, 5), (37, 0)):
        q = np.array([np.fft.rfftfreq(1024, d=px)[col], np.fft.fftfreq(1024, d=px)[row]])
        truth = abs(_autocorrelation(probe, q, sampling, optics[1], 0.04e9))
        assert abs(transfer[row, col]) == pytest.approx(truth, rel=0.03)
