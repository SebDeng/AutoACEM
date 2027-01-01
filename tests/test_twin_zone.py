"""The crystal's orientation and the FluCam look at it (DESIGN §3.35, piece 4): where the pole is
by the stage's tilt and the lamella's bend, read with zonewalk's own pole reader; and the
pattern itself, computed from the crystal, held to real looks."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import twin_kikuchi
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, create_microscope, load_config
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.instrument.types import CameraSettings, StagePosition
from autoacem_optics.wave import kikuchi

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
DEG = math.pi / 180.0
#: The trial config's map: pole px per degree of alpha (first column) and beta (second).
MAP = np.array([[16.0, 40.0], [40.0, -18.0]])
#: zonewalk's own exposure, which the looks' levels are for.
LOOK = CameraSettings(camera="Flucam", exposure_s=1.0)
#: The camera's level where no electron lands, counts.
DARK = 50.0
#: Raw looks at a crystal near its zone, binned by 2 (zonewalk's fixtures).
REAL = Path(__file__).resolve().parents[1] / "packages/zonewalk/tests/data/flucam_looks_2026-11-05.npz"

pole = pytest.importorskip("zonewalk.pole")


def _mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _centre(mic: TwinMicroscope, x: float, y: float) -> None:
    """Bring a place on the specimen under the probe at the eucentric height, by the twin's
    truth. Every move ends upward, so each drive's play is taken up."""
    for _ in range(4):
        here, drive = mic.stage_pose(), mic.get_stage()
        tx = drive.x + (x - here.x_m) * math.cos(here.beta_rad)
        ty = drive.y + (y - here.y_m)
        mic.move_stage(StagePosition(x=tx - 3 * UM, y=ty - 3 * UM))
        mic.move_stage(StagePosition(x=tx, y=ty))
        z = mic.eucentric_z()
        mic.move_stage(StagePosition(z=z - 3 * UM))
        mic.move_stage(StagePosition(z=z))


def _tilt(mic: TwinMicroscope, alpha_deg: float, beta_deg: float) -> None:
    """Both tilts, beta reached from below so that its play is taken up; then the place and
    the height found again, which every tilt on this stage costs (zonewalk does the same)."""
    x, y = mic.stage_pose().x_m, mic.stage_pose().y_m
    mic.move_stage(StagePosition(alpha=alpha_deg * DEG, beta=(beta_deg - 2.0) * DEG))
    mic.move_stage(StagePosition(beta=beta_deg * DEG))
    _centre(mic, x, y)


@pytest.fixture
def twin() -> TwinMicroscope:
    """The trial's twin as a zone look needs it: on the window, the screen in, HAADF out."""
    mic = create_microscope(load_config(TRIAL))
    _centre(mic, *_mid(mic._sample.lamella_parts()[0]["window"]))
    mic.set_screen_inserted(True)
    mic.set_detector_inserted("HAADF", False)
    mic.set_column_valves(True)
    mic.unblank_beam()
    return mic


def _read(mic: TwinMicroscope):
    return pole.read_look(np.asarray(mic.acquire_camera(LOOK).data, dtype=float))


def test_the_pole_is_where_the_tilt_and_the_bend_put_it(twin) -> None:
    truth = twin.zone_truth()
    # Untilted, the crystal is about 9 degrees off.
    assert math.hypot(*truth) == pytest.approx(9.4, abs=0.6)
    _tilt(twin, 4.5, -4.5)  # near enough for the star to be on the frame
    truth = twin.zone_truth()
    reading = _read(twin)
    assert reading.found and reading.bands >= 4, reading.why
    assert reading.pole_px == pytest.approx(tuple(MAP @ np.array(truth)), abs=6.0)
    assert reading.disc_px == pytest.approx((518.0, 498.0), abs=3.0)


def test_tilting_by_what_the_look_says_brings_the_pole_to_the_disc(twin) -> None:
    _tilt(twin, 4.5, -4.5)
    first = _read(twin)
    off = np.linalg.solve(MAP, np.array(first.pole_px))  # degrees of (alpha, beta) to undo
    here = twin.get_stage()
    _tilt(twin, here.alpha / DEG - off[0], here.beta / DEG - off[1])
    assert math.hypot(*twin.zone_truth()) < 0.25
    second = _read(twin)
    assert second.found and second.off_px() < 10.0
    assert second.fourfold > 0.3 and second.fourfold > first.fourfold + 0.2


def test_a_walk_across_the_bent_window_moves_the_pole(twin) -> None:
    _tilt(twin, 6.0, -6.0)
    before = np.array(twin.zone_truth())
    x, y = _mid(twin._sample.lamella_parts()[0]["window"])
    _centre(twin, x + 1.0 * UM, y)
    after = np.array(twin.zone_truth())
    # About a degree a micrometre.
    assert 0.5 < float(np.hypot(*(after - before))) < 2.0
    reading = _read(twin)
    # "The pole's distance is loose while it is far off; only its direction is sharp"
    # (zonewalk's tool card): within 6 px near the disc, a sixth of the distance further out.
    # Over 18 places of the window 0.6 to 2.1 deg off it missed by 2 to 12 px.
    want = MAP @ after
    assert reading.found
    assert reading.pole_px == pytest.approx(tuple(want), abs=max(6.0, float(np.hypot(*want)) / 6.0))


def test_beta_s_play_is_in_the_pole_and_not_in_the_read_back(twin) -> None:
    _tilt(twin, 6.0, -6.0)
    there = np.array(twin.zone_truth())
    twin.move_stage(StagePosition(beta=-6.2 * DEG))  # a reversal of 0.2 deg: inside the play
    assert twin.get_stage().beta == pytest.approx(-6.2 * DEG)
    assert np.array(twin.zone_truth()) == pytest.approx(there, abs=1e-9)


def test_with_the_detector_in_the_star_is_gone(twin) -> None:
    _tilt(twin, 5.5, -5.5)
    assert _read(twin).found
    twin.set_detector_inserted("HAADF", True)
    assert not _read(twin).found


def test_only_crystal_shows_bands(twin) -> None:
    _tilt(twin, 5.5, -5.5)
    part, box = twin._sample.lamella_parts()[0], twin._sample.lamella_boxes[0]
    places = {
        "the Pt cap": _mid(part["cap"]),
        "vacuum": (_mid(part["cap"])[0], box[3] + 2 * UM),
    }
    for name, (x, y) in places.items():
        _centre(twin, x, y)
        assert twin.zone_truth() is None, name
        assert not _read(twin).found, name


def test_a_blanked_look_is_dark_and_the_dose_is_booked_only_when_open(twin) -> None:
    looks = len(twin.dose_account())
    lit = np.asarray(twin.acquire_camera(LOOK).data, dtype=float)
    assert len(twin.dose_account()) == looks + 1
    event = twin.dose_account()[-1]
    assert event.kind == "look"
    # The look's current: the world's 87.5 pA, less what the cold FEG fell since the world began
    # (DESIGN §3.46: ~2 %/h at this hour), read at the look's moment.
    current = twin.current_probe_current()
    assert current == pytest.approx(87.5e-12, rel=1e-3)
    assert event.electrons == pytest.approx(current * LOOK.exposure_s / 1.602176634e-19, rel=1e-9)
    window = _mid(twin._sample.lamella_parts()[0]["window"])
    assert (event.x_m, event.y_m) == pytest.approx(window, abs=1e-9)
    twin.blank_beam()
    dark = np.asarray(twin.acquire_camera(LOOK).data, dtype=float)
    assert len(twin.dose_account()) == looks + 1
    assert dark.max() < 400 and lit.max() > 60000


def test_a_shorter_look_is_dimmer(twin) -> None:
    _tilt(twin, 5.5, -5.5)
    long = np.asarray(twin.acquire_camera(LOOK).data, dtype=float)
    short = np.asarray(
        twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.2)).data, dtype=float
    )
    # What the electrons add to the camera's own level scales with the exposure.
    assert np.median(short) - DARK == pytest.approx((np.median(long) - DARK) / 5.0, rel=0.2)


def test_the_look_needs_the_screen_and_a_twin_set_up_for_it(twin) -> None:
    twin.set_screen_inserted(False)
    with pytest.raises(AdapterError, match="screen is retracted"):
        twin.acquire_camera(LOOK)
    plain = TwinMicroscope(TwinBackendConfig(), events=None)
    plain.set_screen_inserted(True)
    with pytest.raises(NotSupportedError, match="needs TEM mode"):
        plain.acquire_camera(LOOK)
    assert plain.zone_truth() is None


# -- the pattern itself ------------------------------------------------------------------------


def _drawn(
    twin: TwinMicroscope,
    off_deg: tuple[float, float] | None,
    *,
    nm: float = 100.0,
    dose: float = 4.0,
    turn: float | None = None,
    haadf_in: bool = False,
    deposit_nm: float = 0.0,
    disc_px: tuple[float, float] | None = None,
    discs: bool = False,
) -> np.ndarray:
    """A look drawn straight from the camera's model, binned by 2 as the reader works.
    ``discs`` adds the crystal's convergent-beam pattern, as a look through the twin has it."""
    config = twin._config.zone_look
    update = {} if turn is None else {"star_turn_deg": turn}
    if disc_px is not None:
        update["disc_px"] = disc_px
    master = kikuchi.load()
    frame = twin_kikuchi.draw(
        config.model_copy(update=update),
        np.random.default_rng(4),
        lit=True,
        dose=dose,
        off_deg=off_deg,
        crystal_nm=nm,
        diffuse=twin_kikuchi._diffuse(twin, master, nm, deposit_nm),
        ht_v=twin._config.ht_v,
        disc=0.8,
        haadf_in=haadf_in,
        master=master,
        pot=twin_kikuchi._potential(kikuchi.SRTIO3_001, twin._config.ht_v) if discs else None,
    )
    return frame[::2, ::2]


def _ring(frame: np.ndarray, centre: tuple[float, float], radius: float) -> float:
    """The level on a ring about the disc, clear of the bands: its lower third."""
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
    away = np.hypot(xx - centre[0], yy - centre[1])
    return float(np.percentile(frame[(away > radius - 3) & (away < radius + 3)], 30)) - DARK


def _detail(frame: np.ndarray) -> np.ndarray:
    return frame / np.maximum(pole.box(frame, 12), 1.0) - 1.0


def _alike(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    a, b = a[where] - a[where].mean(), b[where] - b[where].mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


@pytest.mark.skipif(not REAL.exists(), reason="zonewalk's real looks are not in this checkout")
@pytest.mark.parametrize("name", ["204004_raw_a1b0_noHAADF", "204813_raw_a4bm4_p0707", "205058_raw_a69bm64_p0707"])
def test_the_computed_star_lies_on_the_real_one(twin, name) -> None:
    with np.load(REAL) as stored:
        real = stored[name].astype(float)
    seen = pole.read_look(real)
    assert seen.found
    off = np.linalg.solve(MAP, 2.0 * np.array(seen.pole_px))
    disc = (2.0 * seen.disc_px[0], 2.0 * seen.disc_px[1])
    ours = _drawn(twin, tuple(off), disc_px=disc, discs=True)
    read = pole.read_look(ours)
    # The reader finds the same pole on both, and the same four strongest bands.
    assert read.found and read.pole_px == pytest.approx(seen.pole_px, abs=3.0)
    for real_band in seen.lines[:4]:
        apart = min(abs((real_band.normal_deg - b.normal_deg + 90.0) % 180.0 - 90.0) for b in read.lines[:4])
        assert apart < 4.0, real_band
    # Pixel for pixel the fine structure is alike, and only with the crystal turned as the
    # calculation says: the narrow strong bands are {110}, the wide ones {100}. Turned by 45
    # degrees (zonewalk's simulator's reading of the star) it is not.
    yy, xx = np.mgrid[0:512, 0:512]
    from_disc = np.hypot(xx - seen.disc_px[0], yy - seen.disc_px[1])
    from_pole = np.hypot(xx - seen.disc_px[0] - seen.pole_px[0], yy - seen.disc_px[1] - seen.pole_px[1])
    where = (from_disc > 85) & (from_pole > 25) & (from_pole < 260) & (real < 30000)
    where &= (xx > 15) & (xx < 497) & (yy > 15) & (yy < 497)
    right = _alike(_detail(real), _detail(ours), where)
    wrong = _alike(_detail(real), _detail(_drawn(twin, tuple(off), turn=7.0, disc_px=disc)), where)
    assert right > 0.3 and right > wrong + 0.1


@pytest.mark.skipif(not REAL.exists(), reason="zonewalk's real looks are not in this checkout")
def test_the_halo_falls_with_angle_as_the_real_one_does(twin) -> None:
    with np.load(REAL) as stored:
        real = stored["204004_raw_a1b0_noHAADF"].astype(float)
    seen = pole.read_look(real)
    ours = _drawn(twin, tuple(np.linalg.solve(MAP, 2.0 * np.array(seen.pole_px))), dose=1.0)
    centre = (twin._config.zone_look.disc_px[0] / 2, twin._config.zone_look.disc_px[1] / 2)
    radii = (60.0, 75.0, 90.0, 110.0, 130.0)  # 51 to 111 mrad
    theirs = np.array([_ring(real, seen.disc_px, r) for r in radii])
    mine = np.array([_ring(ours, centre, r) for r in radii])
    # The shape is the atoms' thermal cross-section: within a quarter over a factor of 13.
    assert mine / mine[3] == pytest.approx(theirs / theirs[3], rel=0.25)
    assert 8.0 < theirs[0] / theirs[4] < 20.0
    # The level hangs on the place's thickness and the disc's unmeasured level: the same order.
    assert 0.2 < mine[3] / theirs[3] < 5.0


def test_the_halo_is_what_the_material_under_the_probe_scatters(twin) -> None:
    centre = (twin._config.zone_look.disc_px[0] / 2, twin._config.zone_look.disc_px[1] / 2)
    thin = _ring(_drawn(twin, (3.0, -2.0), nm=50.0, dose=1.0), centre, 110.0)
    thick = _ring(_drawn(twin, (3.0, -2.0), nm=100.0, dose=1.0), centre, 110.0)
    assert thick == pytest.approx(1.9 * thin, rel=0.15)  # twice the crystal, a little less than twice
    # Platinum scatters far more than the crystal, and nothing scatters nothing.
    cap = _ring(_drawn(twin, None, nm=0.0, deposit_nm=100.0, dose=1.0), centre, 110.0)
    assert cap > 4.0 * thick
    assert abs(_ring(_drawn(twin, None, nm=0.0, dose=1.0), centre, 110.0)) < 25.0  # the camera's own spread


def test_the_detector_in_shadows_the_screen_past_its_hole(twin) -> None:
    centre = (twin._config.zone_look.disc_px[0] / 2, twin._config.zone_look.disc_px[1] / 2)
    out = _drawn(twin, (3.0, -2.0), dose=1.0)
    shadowed = _drawn(twin, (3.0, -2.0), dose=1.0, haadf_in=True)
    # As two real looks read: a few percent inside the hole, nothing past it.
    assert _ring(shadowed, centre, 75.0) == pytest.approx(0.035 * _ring(out, centre, 75.0), rel=0.3)
    assert abs(_ring(shadowed, centre, 160.0)) < 25.0 < 0.2 * _ring(out, centre, 160.0)


def test_the_star_s_bands_are_as_wide_as_the_lattice_makes_them(twin) -> None:
    config = twin._config.zone_look
    frame = _drawn(twin, (0.0, 0.0), dose=8.0)
    per_rad = math.sqrt(abs(np.linalg.det(MAP))) / 2.0 * 180.0 / math.pi  # binned px a radian
    centre = (config.disc_px[0] / 2, config.disc_px[1] / 2)
    lam = 0.019687  # A at 300 kV

    def width(run_deg: float) -> float:
        """The band that runs out from the pole at ``run_deg``: its width at half height."""
        t, d = math.radians(run_deg), np.arange(-22.0, 22.5, 0.5)
        profile = np.zeros(len(d))
        for along in np.linspace(120.0, 180.0, 31):
            x = centre[0] + along * math.cos(t) - d * math.sin(t)
            y = centre[1] + along * math.sin(t) + d * math.cos(t)
            profile += frame[np.round(y).astype(int), np.round(x).astype(int)]
        floor = (profile[:8].mean() + profile[-8:].mean()) / 2.0
        return 0.5 * float(np.count_nonzero(profile > (profile.max() + floor) / 2.0))

    # {110} runs 45 degrees from where the crystal's first axis shows; {100} along it.
    narrow = width(config.star_turn_deg + 45.0)
    wide = width(config.star_turn_deg)
    assert narrow == pytest.approx(lam * math.sqrt(2.0) / 3.905 * per_rad, rel=0.2)  # 110
    assert wide == pytest.approx(lam * 2.0 / 3.905 * per_rad, rel=0.2)  # 200, not 100
    assert wide > 1.2 * narrow


def test_a_thin_place_shows_fainter_bands_than_a_thick_one(twin) -> None:
    def contrast(nm: float) -> float:
        frame = _drawn(twin, (4.0, -3.0), nm=nm, dose=40.0 * 100.0 / nm)  # the same halo level
        return float(_detail(frame)[100:200, 300:420].std())

    # Channelling needs depth to set in: a film of a few nanometres shows almost no bands.
    assert contrast(6.0) < 0.5 * contrast(100.0)


def test_the_look_refuses_a_twin_at_another_beam_energy() -> None:
    config = load_config(TRIAL)
    wrong = config.model_copy(update={"backend": config.backend.model_copy(update={"ht_v": 200e3})})
    mic = create_microscope(wrong)
    _centre(mic, *_mid(mic._sample.lamella_parts()[0]["window"]))
    mic.set_screen_inserted(True)
    mic.set_column_valves(True)
    mic.unblank_beam()
    with pytest.raises(AdapterError, match="table is for 300 kV"):
        mic.acquire_camera(LOOK)


# -- the discs ---------------------------------------------------------------------------------


@pytest.mark.skipif(not REAL.exists(), reason="zonewalk's real looks are not in this checkout")
def test_on_the_zone_the_saturated_disc_is_wider_as_on_the_real_look(twin) -> None:
    # zonewalk's card: "disc radius is 82 to 85 px except on the zone". Read with the tool's
    # own disc finder, binned px. The twin swells less than the real look did: how much hangs
    # on the disc's level under saturation, which nobody measured.
    with np.load(REAL) as stored:
        real = {k: stored[k].astype(float) for k in ("204004_raw_a1b0_noHAADF", "205058_raw_a69bm64_p0707")}
    radius = {}
    for name, nm in (("204004_raw_a1b0_noHAADF", 100.0), ("205058_raw_a69bm64_p0707", 140.0)):
        seen = pole.read_look(real[name])
        off = tuple(np.linalg.solve(MAP, 2.0 * np.array(seen.pole_px)))
        ours = pole.read_look(_drawn(twin, off, nm=nm, dose=1.0, discs=True))
        radius[name] = (seen.disc_r_px, ours.disc_r_px)
    off_zone, on_zone = radius["204004_raw_a1b0_noHAADF"], radius["205058_raw_a69bm64_p0707"]
    assert off_zone[1] == pytest.approx(off_zone[0], abs=2.5)  # 42.5 on the real look
    assert on_zone[0] > off_zone[0] + 8.0  # the real one: 53.3
    assert off_zone[1] + 2.0 < on_zone[1] < on_zone[0] + 2.0


def test_the_discs_hold_every_electron_the_crystal_did_not_scatter_away(twin) -> None:
    config = twin._config.zone_look
    pot = twin_kikuchi._potential(kikuchi.SRTIO3_001, twin._config.ht_v)
    lit = math.pi * (config.disc_radius_px / 2.0) ** 2  # the bright-field disc, binned px
    # A film of no thickness leaves the disc as it is in vacuum.
    none = twin_kikuchi.discs(config, pot, (2.0, -1.0), 0.001)
    assert float(none.sum()) == pytest.approx(lit, rel=0.02)
    yy, xx = np.mgrid[0:512, 0:512]
    inside = np.hypot(xx - config.disc_px[0] / 2, yy - config.disc_px[1] / 2) < config.disc_radius_px / 2
    assert float(none[~inside].sum()) < 0.03 * lit
    # 100 nm of crystal: thermal scattering has taken its share (280 nm mean free path), and
    # what is left is the direct disc and the diffracted ones, most of which lie over it: a
    # reflection moves a disc of 33 mrad by 5 to 20 mrad.
    for off_deg in ((6.0, -5.0), (0.0, 0.0)):
        here = twin_kikuchi.discs(config, pot, off_deg, 100.0)
        assert float(here.sum()) == pytest.approx(lit * math.exp(-100.0 / 280.0), rel=0.2)
        assert 0.005 * lit < float(here[~inside].sum()) < 0.15 * lit
