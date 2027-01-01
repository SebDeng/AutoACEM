"""The pole reader against 15 recorded SmartCam frames of a bent STO lamella, and what was read from each.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from zonewalk.backends.velox import cut_panel
from zonewalk.errors import NoPattern, RunFailed
from zonewalk.kikuchi import find_disc, read_frame
from zonewalk.plans import NO_POLE, ON_ZONE, PLAIN_DISC, POLE, classify
from zonewalk.profile import Profile


def _names(records: dict[str, Any]) -> list[str]:
    return list(records["frames"])


def test_every_kept_frame_reads_what_the_original_read(frames, records) -> None:
    for name in _names(records):
        was = records["frames"][name]
        now = read_frame(frames[name])
        assert [now.disc.x, now.disc.y] == was["centre"], name
        assert now.disc.r == was["radius_px"], name
        assert now.fan == pytest.approx(was["fan"], abs=1e-9), name
        assert now.fan_at_centre == pytest.approx(was["fan_at_centre"], abs=1e-9), name
        assert now.contrast == pytest.approx(was["contrast"], abs=1e-9), name
        assert now.s90 == pytest.approx(was["s90"], abs=1e-9), name
        assert now.s180 == pytest.approx(was["s180"], abs=1e-9), name
        if was["pole_rel_px"] is None:
            assert now.pole_px is None, name
        else:
            assert now.pole_px == pytest.approx(tuple(was["pole_rel_px"]), abs=1e-9), name
            assert now.pole_mrad(was["mrad_per_px"]) == pytest.approx(
                tuple(was["offset_mrad"]), abs=1e-9
            ), name


def test_the_start_of_the_walk_is_57_mrad_off(frames, records) -> None:
    was = records["frames"]["172411_hunt0"]
    reading = read_frame(frames["172411_hunt0"])
    assert np.hypot(*reading.pole_mrad(was["mrad_per_px"])) == pytest.approx(57.6, abs=0.1)
    assert reading.pole_px[1] > reading.disc.r  # outside the disc, and found


def _verdict(frame: np.ndarray, shipped: Profile) -> str:
    camera = shipped.camera
    return classify(read_frame(frame), on_zone_s90=camera.on_zone_s90, bands_min=camera.bands_min)


def test_the_star_is_on_the_zone_and_shows_no_pole(frames, shipped) -> None:
    assert _verdict(frames["172458_hunt9"], shipped) == ON_ZONE
    assert _verdict(frames["172927_sym_+0_-40"], shipped) == ON_ZONE
    assert read_frame(frames["172458_hunt9"]).pole_px is None


def test_a_pole_at_the_centre_is_not_the_zone(frames, shipped) -> None:
    """A band through the centre reads as a pole there. So a walk arrives by the four-fold score."""
    for name in ("173446_sym_+0_+0", "174849_sym_+80_+40"):
        reading = read_frame(frames[name])
        assert np.hypot(*reading.pole_px) < 4.0, name
        assert reading.s90 < 0.5, name
        assert _verdict(frames[name], shipped) == POLE, name


def test_neither_a_pole_nor_a_star(frames, shipped) -> None:
    assert _verdict(frames["172658_sym_-250_-250"], shipped) == NO_POLE


def test_a_blanked_frame_is_refused_as_no_pattern(frames) -> None:
    with pytest.raises(NoPattern, match="shows nothing"):
        find_disc(frames["blanked_panel"])


def test_repeated_parks_read_the_same_pole(frames, records) -> None:
    first = records["park_test"]["172224_parktest0_0.504_0.503"]["pole_mrad"]
    again = records["park_test"]["172233_parktest2_0.504_0.503"]["pole_mrad"]
    assert np.hypot(first[0] - again[0], first[1] - again[1]) < 1.5


def _without_bands(frame: np.ndarray) -> np.ndarray:
    """A real disc with its bands averaged away: its rim and brightness, nothing else."""
    disc = find_disc(frame)
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
    radius = np.round(np.hypot(yy - disc.y, xx - disc.x)).astype(int)
    means = np.bincount(radius.ravel(), weights=frame.ravel().astype(float))
    means /= np.maximum(np.bincount(radius.ravel()), 1)
    return means[radius]


def test_a_plain_disc_looks_like_a_star_to_the_symmetry_score_alone(frames, shipped) -> None:
    """Why ``bands_min`` exists: no vacuum frame was kept, so this one is made from a real disc."""
    plain = _without_bands(frames["172458_hunt9"])
    reading = read_frame(plain)
    assert reading.s90 > shipped.camera.on_zone_s90
    assert reading.bands < shipped.camera.bands_min
    assert _verdict(plain, shipped) == PLAIN_DISC


def test_the_lowest_band_strength_kept_is_well_over_the_threshold(frames, records, shipped) -> None:
    lowest = min(read_frame(frames[name]).bands for name in _names(records))
    assert lowest > 1.5 * shipped.camera.bands_min


# -- the site's window -----------------------------------------------------------------------------


def test_the_window_cut_gives_the_panel_and_the_scale(frames, shipped, records) -> None:
    panel, mrad_per_px = cut_panel(frames["window_hunt9"], shipped.velox)
    assert mrad_per_px == pytest.approx(records["frames"]["172458_hunt9"]["mrad_per_px"], abs=1e-6)
    assert np.array_equal(panel, frames["172458_hunt9"].astype(float))


def test_a_window_with_no_scale_bar_is_refused(frames, shipped) -> None:
    with pytest.raises(RunFailed, match="no scale bar"):
        cut_panel(np.zeros_like(frames["window_hunt9"]), shipped.velox)
