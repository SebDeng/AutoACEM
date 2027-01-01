"""The trial's lamella (DESIGN §3.35, piece 2): its parts, what each reads, and the cap's grain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_lamella import Lamella
from autoacem.adapters.twin_samples import HalfGridSample
from autoacem.config import LamellaSpec, TwinBackendConfig, create_microscope, load_config
from autoacem.instrument.microscope import OpticalMode
from autoacem.instrument.types import CameraSettings, ScanSettings, StagePosition

UM = 1e-6
#: The weld's lap under the post (``twin_samples``), and the lamella the measured parts make.
LAP = 1.5 * UM
OUT, ALONG = Lamella.natural_size(LamellaSpec(), LAP)

#: What reference frames of a lamella read, above the vacuum, as multiples of the cap's level: a
#: 300 kV 11 um frame (B) and a 5.56 um overview (O).
COLUMN = {
    "window at the interface": (0.46, 0.55),  # O, B
    "window at the bottom edge": (0.24, 0.30),  # B, O
    "band on the bottom edge": (0.37, 0.37),  # B
    "rim at the far end": (1.26, 1.41),  # B, O
    "rim beside the weld": (1.37, 2.1),  # B saturated (at least), O
}


@pytest.fixture(scope="module")
def lamella() -> Lamella:
    return Lamella(LamellaSpec(), OUT, ALONG, seed=42, inner_m=LAP)


def _at(lamella: Lamella, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The middle of a part, as one-element arrays."""
    s0, t0, s1, t1 = lamella.window_box
    where = {
        "window": ((s0 + s1) / 2, (t0 + t1) / 2),
        "cap": ((s0 + s1) / 2, (t1 + ALONG) / 2),
        "cap over the rim": ((s1 + OUT) / 2, (t1 + ALONG) / 2),
        "rim": ((s1 + OUT) / 2, (t0 + t1) / 2),
        "weld side": ((LAP + s0) / 2, (t0 + t1) / 2),
        "vacuum": ((s0 + s1) / 2, ALONG + 0.5 * UM),
        "below": ((s0 + s1) / 2, -0.5 * UM),
    }[name]
    return np.array([where[0]]), np.array([where[1]])


def test_the_lamella_is_the_measured_one_s_size(lamella) -> None:
    # The reference frames (LamellaSpec): a window 4.0 um across and 5.4 um from
    # the interface to the bottom edge, a cap 2.6 um deep, rims of 2.0 and 0.7 um.
    s0, t0, s1, t1 = lamella.window_box
    assert s1 - s0 == pytest.approx(4.0 * UM) and t1 == pytest.approx(5.4 * UM)
    assert ALONG - t1 == pytest.approx(2.6 * UM) and t0 == pytest.approx(0.11 * UM)
    assert OUT == pytest.approx(LAP + 2.0 * UM + 4.0 * UM + 0.7 * UM)


def test_every_place_is_window_edge_cap_or_rim_and_vacuum_is_none(lamella) -> None:
    places = (
        ("window", "window"), ("cap", "cap"), ("cap over the rim", "rim"), ("rim", "rim"),
        ("weld side", "rim"),
    )  # fmt: skip
    for name, part in places:
        shares = lamella.parts(*_at(lamella, name))
        assert shares[part][0] == pytest.approx(1.0), name
        assert sum(float(v[0]) for v in shares.values()) == pytest.approx(1.0)
    for name in ("vacuum", "below"):
        assert sum(float(v[0]) for v in lamella.parts(*_at(lamella, name)).values()) == 0.0


def test_the_cap_is_a_block_behind_a_straight_sharp_interface(lamella) -> None:
    # A thick, uniform block 2-3 um deep, bounded by a sharp, straight interface to the crystal:
    # 4 nm sharp, 2.6 nm rms.
    s0, _, s1, t1 = lamella.window_box
    s = np.linspace(s0 + 0.3 * UM, s1 - 0.3 * UM, 300)
    t = np.linspace(t1 - 0.5 * UM, ALONG + 0.3 * UM, 4000)
    cap = lamella.parts(s[None, :], t[:, None])["cap"]
    first = t[np.argmax(cap > 0.5, axis=0)]
    assert np.ptp(first) < 0.002 * UM and first.mean() == pytest.approx(t1, abs=0.002 * UM)
    deep = (cap > 0.5).sum(axis=0) * (t[1] - t[0])
    assert deep == pytest.approx(2.6 * UM, abs=0.03 * UM)
    rise = t[np.argmax(cap > 0.9, axis=0)] - t[np.argmax(cap > 0.1, axis=0)]
    assert float(np.median(rise)) < 0.006 * UM
    # A row of particles on it, about 66 nm apart (C: 50 over 4 um), and none off it.
    line = lamella.particles(np.linspace(s0, s1, 20000), np.full(20000, t1 + 0.002 * UM))
    count = int((np.diff((line > 0.5).astype(int)) == 1).sum())
    assert 35 < count < 90
    assert lamella.particles(s, np.full(s.shape, t1 + 0.3 * UM)).max() == 0.0


def test_the_band_on_the_bottom_edge_is_thin_jagged_and_not_the_cap(lamella) -> None:
    # The skill: "not the thin (100-150 nm) grainy, jagged band on the window's edge against
    # the vacuum". B: 107 nm wide, the edge 25 nm rms off a line.
    s0, _, s1, _ = lamella.window_box
    s = np.linspace(s0 + 0.3 * UM, s1 - 0.3 * UM, 600)
    t = np.linspace(-0.3 * UM, 0.5 * UM, 1600)
    parts = lamella.parts(s[None, :], t[:, None])
    width = (parts["edge"] > 0.5).sum(axis=0) * (t[1] - t[0])
    assert 0.09 * UM < float(np.median(width)) < 0.15 * UM
    assert float(width.max()) < 0.247 * UM  # narrower than focus-pt's field
    outer = t[np.argmax(parts["edge"] > 0.5, axis=0)]
    assert 0.015 * UM < float(outer.std()) < 0.04 * UM
    assert parts["cap"].max() == 0.0


def test_the_levels_are_the_column_s_against_the_cap(lamella) -> None:
    # Each as a multiple of the cap above the vacuum, against what the frames B and O read
    # (COLUMN); the cap itself is at 21000 counts of full scale 80000, the twin's chosen level at
    # gain 33 (DESIGN §3.14.1; stemfocus's 21000 was a raw mean at gain 26).
    px = 10.7e-9
    s0, t0, s1, t1 = lamella.window_box
    cap = float(lamella.haadf(np.linspace(s0 + 0.5 * UM, s1 - 0.5 * UM, 200)[None, :],
                              np.linspace(t1 + 0.3 * UM, ALONG - 0.3 * UM, 30)[:, None], px).mean())
    assert cap == pytest.approx(0.26, rel=0.05)
    mid = (s0 + s1) / 2

    def level(s_m: float, t_m: float) -> float:
        return float(np.median(lamella.haadf(np.full(50, s_m) + np.linspace(-0.2, 0.2, 50) * UM,
                                             np.full(50, t_m), px))) / cap

    got = {
        "window at the interface": level(mid, t1 - 0.05 * UM),
        "window at the bottom edge": level(mid, t0 + 0.05 * UM),
        "rim at the far end": level((s1 + OUT) / 2, (t0 + t1) / 2),
        "rim beside the weld": level((LAP + s0) / 2, (t0 + t1) / 2),
    }
    band = lamella.haadf(np.linspace(s0 + 0.3 * UM, s1 - 0.3 * UM, 400)[None, :],
                         np.linspace(-0.02, 0.1, 30)[:, None] * UM, px)
    got["band on the bottom edge"] = float(np.percentile(band, 90)) / cap
    for name, (lo, hi) in COLUMN.items():
        assert lo * 0.85 <= got[name] <= hi * 1.15, (name, got[name])
    assert float(lamella.haadf(*_at(lamella, "vacuum"), px)[0]) == 0.0


def test_the_window_thins_toward_its_bottom_edge_and_the_rim_stops_the_probe(lamella) -> None:
    s0, t0, s1, t1 = lamella.window_box
    mid = np.array([(s0 + s1) / 2])
    near_cap, _ = lamella.thickness_nm(mid, np.array([t1 - 0.1 * UM]))
    near_bottom, _ = lamella.thickness_nm(mid, np.array([t0 + 0.1 * UM]))
    assert 125 < near_cap[0] < 150 and 55 < near_bottom[0] < 75
    # And thickens toward each side wall, then steps into the rim.
    at_wall, _ = lamella.thickness_nm(np.array([s0 + 0.01 * UM]), np.array([(t0 + t1) / 2]))
    inside, _ = lamella.thickness_nm(np.array([s0 + 0.5 * UM]), np.array([(t0 + t1) / 2]))
    assert at_wall[0] == pytest.approx(1.45 * inside[0], rel=0.1)  # less the curtaining, +-6 nm
    crystal, deposit = lamella.thickness_nm(*_at(lamella, "cap"))
    assert crystal[0] == 0.0 and deposit[0] == pytest.approx(180.0)
    # "If you focus on the rim ... the probe current reads far low."
    assert lamella.transmission(*_at(lamella, "rim"))[0] < 0.05
    assert lamella.transmission(*_at(lamella, "window"))[0] > 0.7
    assert lamella.transmission(*_at(lamella, "vacuum"))[0] == 1.0


def test_the_cap_s_grain_has_the_spectrum_measured_on_the_real_cap(lamella) -> None:
    # stemfocus's scenario: contrast^2 nm^2 of 0.02 at 0.01 /nm and 0.1 at 0.1 /nm.
    n, px = 512, 247e-9 / 512
    s0, _, s1, t1 = lamella.window_box
    s = (s0 + s1) / 2 + (np.arange(n) - n / 2) * px
    t = (t1 + ALONG) / 2 + (np.arange(n) - n / 2)[:, None] * px
    texture = lamella.cap_texture(s[None, :], t)
    power = np.abs(np.fft.fft2(texture)) ** 2 / texture.size * (px * 1e9) ** 2
    f = np.fft.fftfreq(n) / (px * 1e9)
    k = np.hypot(f[:, None], f[None, :])
    low = float(power[(k > 0.007) & (k < 0.014)].mean())
    high = float(power[(k > 0.07) & (k < 0.14)].mean())
    assert low == pytest.approx(0.02, rel=0.6) and high == pytest.approx(0.1, rel=0.4)
    assert high > 2.5 * low  # the spectrum rises to the grain, as the real one does
    assert abs(float(texture.mean())) < 0.1


def test_the_window_s_own_texture_has_the_spectrum_of_the_real_stacks(lamella) -> None:
    # LamellaSpec.window_psd_*: five 3 Mx stacks, what stays put between frames.
    spec = LamellaSpec()
    n, px = 1024, 37.06e-9 / 1024  # the image chain's 3 Mx frame
    s0, t0, s1, t1 = lamella.window_box
    s = (s0 + s1) / 2 + (np.arange(n) - n / 2) * px
    t = (t0 + t1) / 2 + (np.arange(n) - n / 2)[:, None] * px
    texture = lamella.window_texture(s[None, :], t, px)
    power = np.abs(np.fft.fft2(texture)) ** 2 / texture.size * (px * 1e9) ** 2
    f = np.fft.fftfreq(n) / (px * 1e9)
    k = np.hypot(f[:, None], f[None, :])
    # From 0.14 to 0.78 /nm, where one 37 nm field holds enough of each ring to say.
    for want_k, want in zip(spec.window_psd_k_inv_nm[2:6], spec.window_psd_contrast2_nm2[2:6], strict=True):
        got = float(power[(k > want_k / 1.3) & (k < want_k * 1.3)].mean())
        assert got == pytest.approx(want, rel=0.5), want_k
    assert float(texture.std()) < 0.02  # under the columns, a few tenths of a percent
    # Only the window carries it: the cap's grain is the cap's.
    assert lamella.window_texture(s[None, :2], t[:2]).tolist() != lamella.cap_texture(s[None, :2], t[:2]).tolist()


def test_a_coarse_pixel_averages_the_grain_out(lamella) -> None:
    s0, _, s1, t1 = lamella.window_box
    s = np.linspace(s0, s1, 300)[None, :]
    t = np.linspace(t1 + 0.1 * UM, ALONG - 0.1 * UM, 40)[:, None]
    fine = lamella.cap_texture(s, t, 0.5e-9).std()
    coarse = lamella.cap_texture(s, t, 10.7e-9).std()
    assert coarse < 0.5 * fine


def test_the_bend_is_about_a_degree_a_micrometre_and_fixed_to_the_place(lamella) -> None:
    s0, t0, s1, t1 = lamella.window_box
    mid_t = np.array([(t0 + t1) / 2])
    a = lamella.tilt_mrad(np.array([(s0 + s1) / 2 - 1 * UM]), mid_t)
    b = lamella.tilt_mrad(np.array([(s0 + s1) / 2 + 1 * UM]), mid_t)
    per_um = np.hypot(b[0][0] - a[0][0], b[1][0] - a[1][0]) / 2.0
    assert 10.0 < per_um < 30.0  # 17.5 mrad is one degree
    again = lamella.tilt_mrad(np.array([(s0 + s1) / 2 + 1 * UM]), mid_t)
    assert again[0][0] == b[0][0] and again[1][0] == b[1][0]


def test_the_seed_fixes_the_lamella_and_another_seed_is_another(lamella) -> None:
    same = Lamella(LamellaSpec(), OUT, ALONG, seed=42, inner_m=LAP)
    other = Lamella(LamellaSpec(), OUT, ALONG, seed=43, inner_m=LAP)
    s, t = _at(lamella, "cap")
    assert same.cap_texture(s, t)[0] == lamella.cap_texture(s, t)[0]
    assert other.cap_texture(s, t)[0] != lamella.cap_texture(s, t)[0]


def test_a_lamella_too_small_for_its_cap_is_refused() -> None:
    with pytest.raises(ValueError, match="no room"):
        Lamella(LamellaSpec(), OUT, 0.5 * UM, seed=1)


# -- on the twin: the trial's world (configs/twin-trial.yaml) ---------------------------------

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"


@pytest.fixture(params=["drawn", "scene"])
def twin(request):
    """The trial's twin in STEM, valves open, at the first lamella's eucentric height: its
    lamellae drawn, and with their shapes from the scene's FIB process (DESIGN §3.38).
    Held still: stemfocus's ruler reads one picture (DESIGN §3.36)."""
    from autoacem.adapters.twin_weather import still

    config = still(load_config(TRIAL))
    backend = config.backend
    lamella = backend.lamella.model_copy(update={"geometry": request.param})
    config = config.model_copy(update={"backend": backend.model_copy(update={"lamella": lamella})})
    mic = create_microscope(config)
    mic.set_column_valves(True)
    mic.set_defocus(0.0)
    return mic


def _go(mic, x: float, y: float) -> None:
    """A move that ends upward on x, y and Z, so each drive's play is taken up."""
    mic.move_stage(StagePosition(x=x - 3 * UM, y=y - 3 * UM))
    mic.move_stage(StagePosition(x=x, y=y))
    mic.move_stage(StagePosition(z=mic.eucentric_z() - 3 * UM))
    mic.move_stage(StagePosition(z=mic.eucentric_z()))


def _mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _frame(mic, field_m: float, px: int = 512, dwell: float = 2.6e-6) -> np.ndarray:
    mic.set_field_of_view(field_m)
    frames = mic.acquire_stem_frames(ScanSettings(size_px=px, dwell_time_s=dwell), ["HAADF"])
    return np.asarray(frames[0].data, dtype=float)


def test_the_trial_s_twin_has_a_window_and_a_cap_on_each_lamella(twin) -> None:
    parts = twin._sample.lamella_parts()
    assert len(parts) == 2
    for part, box in zip(parts, twin._sample.lamella_boxes, strict=True):
        wx0, wy0, wx1, wy1 = part["window"]
        cx0, cy0, cx1, cy1 = part["cap"]
        ex0, ey0, ex1, ey1 = part["edge"]
        assert box[0] < wx0 < wx1 < box[2] and (cx0, cx1) == (wx0, wx1) == (ex0, ex1)
        # The cap and the band at opposite ends of the window, whichever way the cap faces.
        # Drawn, the band is the lamella's bottom edge; from the FIB process it lies on the
        # window's worn-back edge, above the frame's.
        worn = twin._sample.lamellae[0].params.geometry == "scene"
        if cy0 >= wy1:
            assert ey0 < ey1 == wy0 < wy1 == cy0 < cy1 == box[3]
            assert box[1] < ey0 if worn else box[1] == ey0
        else:
            assert box[1] == cy0 < cy1 == wy0 < wy1 == ey0 < ey1
            assert ey1 < box[3] if worn else ey1 == box[3]
        assert cy1 - cy0 == pytest.approx(2.6 * UM) and ey1 - ey0 == pytest.approx(0.11 * UM)
        assert wx1 - wx0 == pytest.approx(4.0 * UM)


def test_which_way_the_cap_faces_is_the_specimen_s(tmp_path) -> None:
    # Every sample's orientation is different. Over a few seeds both ways
    # occur, and the parts are where the operator looks for them either way.
    from autoacem.trial.rehearse import Operator

    config = load_config(TRIAL)
    ways = set()
    for seed in range(1, 9):
        mic = create_microscope(config.model_copy(update={"backend": config.backend.model_copy(update={"seed": seed})}))
        for index in range(2):
            part = mic._sample.lamella_parts()[index]
            ways.add(part["cap"][1] >= part["window"][3])
            op = Operator(mic, index)
            for place, name in ((op.cap, "cap"), (op.window, "window")):
                x0, y0, x1, y1 = part[name]
                assert x0 < place[0] < x1 and y0 < place[1] < y1, (seed, index, name)
    assert ways == {True, False}


def _far_rim(twin, index: int = 0) -> tuple[float, float]:
    """The middle of the thick rim at the lamella's far end, away from the post."""
    part, box = twin._sample.lamella_parts()[index], twin._sample.lamella_boxes[index]
    wx0, wy0, wx1, wy1 = part["window"]
    left = twin._sample._lamella_side[index] < 0  # on a post's left flank, it reaches to -x
    return ((box[0] + wx0) / 2 if left else (wx1 + box[2]) / 2, (wy0 + wy1) / 2)


def test_an_overview_reads_as_the_column_s(twin) -> None:
    # The 11 um frame, read as the column's frames were read (COLUMN): each part above the
    # vacuum against the cap. The column's vacuum sat at the detector's offset, about 1450
    # counts, and so does the twin's since its detector has levels (DESIGN §3.14.1; until then
    # it sat at nothing, and this test read the parts against zero).
    part, box = twin._sample.lamella_parts()[0], twin._sample.lamella_boxes[0]
    _go(twin, *_mid(box))
    field, px = 11e-6, 1024
    frame = _frame(twin, field, px)
    here = twin.stage_pose()

    def level(place: tuple[float, float], half: int = 4) -> float:
        col = round((place[0] - here.x_m) / (field / px) + px / 2)
        row = round((place[1] - here.y_m) / (field / px) + px / 2)
        return float(np.median(frame[row - half : row + half, col - half : col + half]))

    wx0, wy0, wx1, wy1 = part["window"]
    up = part["cap"][1] >= wy1  # the cap above the window in stage y
    at_cap, at_edge = (wy1 - 0.08 * UM, wy0 + 0.08 * UM) if up else (wy0 + 0.08 * UM, wy1 - 0.08 * UM)
    beyond = box[3] + 0.8 * UM if up else box[1] - 0.8 * UM
    vacuum = level((_mid(part["cap"])[0], beyond))  # vacuum beyond the cap
    assert vacuum == pytest.approx(1450.0, abs=60.0)  # the HAADF's dark level at its offset

    def above(place: tuple[float, float]) -> float:
        return level(place) - vacuum

    cap = above(_mid(part["cap"]))
    got = {
        "window at the interface": above(((wx0 + wx1) / 2, at_cap)) / cap,
        "window at the bottom edge": above(((wx0 + wx1) / 2, at_edge)) / cap,
        "rim at the far end": above(_far_rim(twin)) / cap,
    }
    # The cap at gain 33: the twin's chosen level above the vacuum, inside the column's range at
    # that gain (14650 to 47550 above it: DESIGN §3.35). stemfocus's 21000 is a raw mean at gain 26
    # on ~8335 of dark (the lamella.cap_psd_* facts), not this.
    assert cap == pytest.approx(21000, rel=0.1)
    for name, value in got.items():
        lo, hi = COLUMN[name]
        assert lo * 0.85 <= value <= hi * 1.15, (name, value)
    # The counts are a level, not a number of electrons: a longer dwell reads the same.
    slow = _frame(twin, field, 256, dwell=2.0e-5)
    window = level(_mid(part["window"]))
    assert float(np.median(slow)) == pytest.approx(float(np.median(frame)), rel=0.05)
    assert window < 0.5 * cap


def test_the_probe_current_reads_far_low_on_the_rim(twin) -> None:
    # The thick rim scatters the beam past the screen's reading: the probe current reads far low.
    part, box = twin._sample.lamella_parts()[0], twin._sample.lamella_boxes[0]
    full = twin.current_probe_current()
    twin.set_screen_inserted(True)
    readings = {}
    places = {
        "window": _mid(part["window"]),
        "cap": _mid(part["cap"]),
        "rim": _far_rim(twin),
        "vacuum": (_mid(part["cap"])[0], box[3] + 2 * UM),
    }
    for name, place in places.items():
        _go(twin, *place)
        twin.unblank_beam()
        readings[name] = twin.measure_screen_current() / full
        twin.blank_beam()
    assert readings["vacuum"] == pytest.approx(1.0)
    assert readings["rim"] < 0.05
    assert 0.5 < readings["cap"] < readings["window"] < 1.0


def test_stemfocus_s_own_ruler_reads_the_twin_s_cap(twin) -> None:
    # The tool's pair of frames, with its profile's numbers for the objective at 160 kx
    # (acem_spectra_ultra_300kv.toml, [fine]): the twin's 30 mrad and its defocus scale of
    # 1.37 are the 0.0407 the column gave. With the texture prior the tool runs with: the
    # twin's far frames carry the column's floor since its detector has levels (DESIGN §3.14.1;
    # 0.4 in the texture band, against 0.35 and 0.38 on the column's own far pairs in
    # stemfocus's tests/data), and without the prior a bare pair falls into the far tie its
    # tool card describes ("focus half way between them": -30 nm for +160 to +300 nm here).
    rulers = pytest.importorskip("stemfocus.rulers")
    part = twin._sample.lamella_parts()[0]
    _go(twin, *_mid(part["cap"]))
    field, px, step = 247e-9, 512, 60e-9
    calibration = rulers.RingCalibration(slope=0.0407, intercept_m=-0.75e-9, core_m=1.2e-9)
    for offset in (-180e-9, 90e-9, 240e-9):
        spectra = []
        for setting in (offset, offset + step):
            twin.set_defocus(setting)
            spectra.append(rulers.ring_spectrum(_frame(twin, field, px), field / px))
        found = rulers.pair_offset(
            spectra[0],
            spectra[1],
            step_m=step,
            calibration=calibration,
            span_m=600e-9,
            resolution_m=2e-9,
            band_inv_m=(0.0, 0.6e9),
            texture_band_inv_m=(0.15e9, 0.45e9),
            texture_threshold=1.5,
            texture_radius_m=70e-9,
        )
        assert found.offset_m == pytest.approx(offset, abs=15e-9), offset
        assert not found.at_edge


def test_an_lm_look_shows_the_lamella_lighter_than_the_post(twin) -> None:
    box = twin._sample.lamella_boxes[0]
    twin.set_column_valves(False)
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_screen_inserted(True)
    twin.set_objective_lens_mode("LM")
    twin.set_magnification("LM 1150 x")
    twin.set_beam_diameter(1.5e-4)
    twin.set_column_valves(True)
    _go(twin, *_mid(box))
    look = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.05))
    data, px = np.asarray(look.data, dtype=float), look.metadata.pixel_size_m
    centre = float(np.median(data[500:524, 500:524]))
    beam = float(np.percentile(data, 99))
    assert 0.2 * beam < centre < 0.95 * beam  # there, and not opaque
    assert px == pytest.approx(41.6e-9, rel=0.01)


def test_without_a_lamella_spec_the_half_grid_is_what_it_was() -> None:
    mic = TwinMicroscope(TwinBackendConfig(sample="half_grid", lamella_count=2), events=None)
    assert type(mic._sample) is HalfGridSample
    assert not hasattr(mic._sample, "transmission") and mic._probe_transmission() == 1.0
