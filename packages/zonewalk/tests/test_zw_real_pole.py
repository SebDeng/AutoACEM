"""The pole reader held to recorded raw FluCam looks.

The fixtures are the looks binned by 2, so a fixture pixel is two of the camera's. The by-eye numbers are
approximate, so the expectations here are the reader's, checked by eye on overlays of the 1024 px looks: lines drawn
through the reported pole along the four strongest bands sit on the bands' centres, and the same lines through the disc
centre do not. Where that disagrees with the eye, a test says so.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from zonewalk.errors import NoPattern
from zonewalk.pole import box, find_disc, read_look

DATA = Path(__file__).parent / "data"
#: Camera pixels per fixture pixel.
BIN = 2
#: The profile's scale on the 1024 px preset: alpha +1 deg moved the star (16, 38) px by patch match.
PX_PER_DEG = 41.0


@pytest.fixture(scope="module")
def looks() -> dict[str, np.ndarray]:
    with np.load(DATA / "flucam_looks_2026-11-05.npz") as stored:
        return {k: stored[k] for k in stored.files}


@pytest.fixture(scope="module")
def about() -> dict[str, dict]:
    return json.loads((DATA / "flucam_looks_2026-11-05.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def read(looks) -> dict[str, object]:
    return {name: read_look(frame) for name, frame in looks.items()}


def _pole(reading) -> np.ndarray:
    """The pole from the disc centre, camera px."""
    assert reading.pole_px is not None, reading.why
    return np.array(reading.pole_px) * BIN


def _star(reading) -> np.ndarray:
    """Where the star is on the camera, px: the disc centre plus the pole."""
    return (np.array(reading.disc_px) + np.array(reading.pole_px)) * BIN


def test_the_fixtures_say_where_each_look_was_taken(looks, about) -> None:
    assert set(looks) == set(about)
    for name, frame in looks.items():
        assert frame.shape == (512, 512) and frame.dtype == np.uint16, name
        assert about[name]["raw_max"] == 65520.0, name  # the disc saturates on every one


def test_with_haadf_in_there_are_no_bands_and_it_says_why(read) -> None:
    """The negative control: the detector's 42.6 mrad hole shadows the screen, and only the disc and a halo show."""
    reading = read["203914_raw_a1b0"]
    assert reading.pole_px is None
    assert reading.bands <= 1
    assert "HAADF" in reading.why and "no pole" in reading.why


def test_the_first_star_is_up_right_and_about_9_degrees_off(read) -> None:
    pole = _pole(read["204004_raw_a1b0_noHAADF"])
    assert pole == pytest.approx((190.0, -318.5), abs=4.0)
    assert pole == pytest.approx((188.0, -320.0), abs=10.0)  # by eye
    assert np.hypot(*pole) / PX_PER_DEG == pytest.approx(9.0, abs=0.5)
    assert read["204004_raw_a1b0_noHAADF"].bands >= 4


def test_the_on_zone_look_reads_near_the_centre_with_a_four_fold_star(read) -> None:
    """Called on the zone by eye. The reader puts the pole 38 px (0.36 disc radii, about 0.9 deg) lower
    left of the disc centre, and the overlay agrees: the four main bands meet there. Near, not on."""
    reading = read["205058_raw_a69bm64_p0707"]
    pole = _pole(reading)
    assert pole == pytest.approx((-24.0, 30.0), abs=4.0)
    assert reading.off_radii() < 0.5
    assert reading.fourfold_at_pole >= 0.75  # a four-fold [001] star about its pole
    assert reading.bands >= 5 and reading.residual_px < 2.0


def test_the_pole_moves_as_the_patches_moved(looks, read) -> None:
    """Alpha +1 deg and beta +1 deg at one place: the star's motion by the reader against a patch match of the
    high-passed looks, and against an earlier patch match (16, 38) and (21, -2) px."""
    first = read["204004_raw_a1b0_noHAADF"]
    for name, matched in (("204116_raw_a2b0", (16.0, 38.0)), ("204146_raw_a1b1", (21.0, -2.0))):
        by_reader = _star(read[name]) - _star(first)
        by_patch = _patch_shift(looks["204004_raw_a1b0_noHAADF"], looks[name], _star(first) / BIN) * BIN
        assert by_reader == pytest.approx(by_patch, abs=4.0), name
        assert by_reader == pytest.approx(matched, abs=5.0), name


def test_the_look_after_the_first_step_reads_between(read) -> None:
    """At alpha 4.0, beta -3.98, after the first step: the star at the disc's edge."""
    pole = _pole(read["204813_raw_a4bm4_p0707"])
    assert pole == pytest.approx((45.0, -145.0), abs=12.0)  # checked by eye on the overlay
    far = np.hypot(*_pole(read["204004_raw_a1b0_noHAADF"]))
    near = np.hypot(*_pole(read["205058_raw_a69bm64_p0707"]))
    assert near < np.hypot(*pole) < far


def test_the_last_tilt_correction_moved_the_pole_as_alpha_does(read) -> None:
    """Alpha 6.90 -> 6.21 at the same place: the pole should move by -0.69 of alpha's (16, 38) px/deg. It did, and
    both looks read the pole off the centre, 1.2 and 0.7 deg, where the eye saw it centred."""
    before, after = _pole(read["213734_raw_mistilt_check"]), _pole(read["215043_check_a62"])
    assert after - before == pytest.approx(-0.69 * np.array([16.0, 38.0]), abs=8.0)
    assert after == pytest.approx((27.5, 3.0), abs=4.0)
    assert 20.0 < np.hypot(*after) < 40.0


def _thin(look: np.ndarray, share: float, seed: int) -> np.ndarray:
    """A shorter exposure, from a 1 s look: each detected quantum kept with probability ``share``. A fixture pixel
    is the mean of four, at about 2.2 counts a quantum (pixel noise against level), with 27 counts of read noise."""
    rng = np.random.default_rng(seed)
    quanta = np.round(4.0 * look.astype(float) / 2.2).astype(np.int64)
    kept = 2.2 * rng.binomial(quanta, share) / 4.0 + rng.normal(0.0, 27.0 / 2.0, look.shape)
    return np.clip(np.round(kept / 4.0) * 4.0, 0.0, 65520.0)


@pytest.mark.parametrize("seconds", [0.25, 0.1])
@pytest.mark.parametrize("name", ["204004_raw_a1b0_noHAADF", "205058_raw_a69bm64_p0707", "213734_raw_mistilt_check"])
def test_a_shorter_exposure_reads_the_same_pole(looks, read, name: str, seconds: float) -> None:
    """A 1 s look thinned in software. The pole holds to 4 px at 0.25 and 0.1 s on every look here; at 0.05 s a
    pole 9 deg off is lost in 1 to 3 of 4 tries. A real short look loses more (TOOL-CARD). 213734 at 0.25 s
    jumps to the mask's edge, 96 px away, unless the rim beside the disc is taken out."""
    reading = read_look(_thin(looks[name], seconds, seed=2))
    assert np.array(reading.pole_px) * BIN == pytest.approx(_pole(read[name]), abs=5.0)


def test_with_haadf_in_a_short_exposure_finds_nothing_either(looks) -> None:
    assert read_look(_thin(looks["203914_raw_a1b0"], 0.25, seed=1)).pole_px is None


def test_a_full_size_frame_reads_the_same_as_its_fixture(looks, read) -> None:
    look = looks["204813_raw_a4bm4_p0707"]
    started = time.perf_counter()
    reading = read_look(np.repeat(np.repeat(look, 2, axis=0), 2, axis=1))
    seconds = time.perf_counter() - started
    assert reading.binning == 2
    assert reading.pole_px == pytest.approx(_pole(read["204813_raw_a4bm4_p0707"]), abs=2.0)
    assert seconds < 5.0  # about 0.7 s on a desktop PC


def test_the_disc_is_the_circle_inside_the_saturation(looks) -> None:
    """A bright band beside the disc saturates too. The circle inside does not follow it: on these looks the
    centre held to a few pixels, and the radius to 41 to 44 fixture px, except on the zone where all is bright."""
    for name, frame in looks.items():
        cx, cy, r = find_disc(frame)
        assert 255.0 < cx < 263.0 and 245.0 < cy < 254.0, name
        if name != "205058_raw_a69bm64_p0707":
            assert 40.0 < r < 45.0, name


def test_a_blank_frame_is_no_pattern() -> None:
    noise = np.random.default_rng(0).normal(100.0, 30.0, (512, 512)).clip(0.0)
    with pytest.raises(NoPattern, match="no bright disc"):
        read_look(noise)


# -- an independent patch match --------------------------------------------------------------------------------


def _bands_only(look: np.ndarray) -> np.ndarray:
    stretched = np.log1p(np.clip(look.astype(float) - np.percentile(look, 1), 0.0, None))
    return stretched - box(stretched, 12)


def _patch_shift(a: np.ndarray, b: np.ndarray, at: np.ndarray, half: int = 40, search: int = 30) -> np.ndarray:
    """Where the patch of ``a`` about ``at`` went in ``b``, fixture px: normalised correlation, then a parabola."""
    ha, hb = _bands_only(a), _bands_only(b)
    x, y = round(float(at[0])), round(float(at[1]))
    patch = ha[y - half : y + half, x - half : x + half]
    patch = (patch - patch.mean()) / patch.std()
    scores = np.full((2 * search + 1, 2 * search + 1), -np.inf)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            w = hb[y + dy - half : y + dy + half, x + dx - half : x + dx + half]
            if w.shape == patch.shape:
                scores[dy + search, dx + search] = float(((w - w.mean()) / w.std() * patch).mean())
    i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)

    def vertex(m: float, c: float, p: float) -> float:
        d = m - 2.0 * c + p
        return 0.0 if d >= 0.0 else 0.5 * (m - p) / d

    return np.array([
        j - search + vertex(scores[i, j - 1], scores[i, j], scores[i, j + 1]),
        i - search + vertex(scores[i - 1, j], scores[i, j], scores[i + 1, j]),
    ])
