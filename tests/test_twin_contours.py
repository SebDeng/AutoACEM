"""Bend contours (DESIGN §3.35): what a TEM look shows of the lamella's crystal as it turns under
the beam, from the crystal's own transmission table."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.config import create_microscope, load_config
from autoacem.instrument.types import CameraSettings, OpticalMode, StagePosition
from twin_world import TRIAL, centre, mid, trial_twin

UM = 1e-6
LM_RAD = 4e-3


def _grid(twin, part: str = "window", n: int = 96) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = twin._sample.lamella_parts()[0][part]
    pad = 0.08 * min(x1 - x0, y1 - y0)
    return np.linspace(x0 + pad, x1 - pad, n), np.linspace(y0 + pad, y1 - pad, n)


def test_the_window_shows_contours_and_nothing_else_does() -> None:
    twin = trial_twin()
    window = twin._sample.diffraction_contrast(*_grid(twin), LM_RAD)
    assert window.std() > 0.12 and window.min() < 0.6
    assert 0.7 < window.mean() < 1.3  # about the level the crystal's mass gives it
    cap = twin._sample.diffraction_contrast(*_grid(twin, "cap"), LM_RAD)
    assert cap == pytest.approx(1.0)
    box = twin._sample.lamella_boxes[0]
    xs = np.linspace(box[2] + 3 * UM, box[2] + 6 * UM, 16)
    assert twin._sample.diffraction_contrast(xs, xs * 0 + box[1], LM_RAD) == pytest.approx(1.0)


def test_a_tilt_moves_the_contours() -> None:
    twin = trial_twin()
    xs, ys = _grid(twin)
    before = twin._sample.diffraction_contrast(xs, ys, LM_RAD)
    assert twin._sample.diffraction_contrast(xs, ys, LM_RAD) == pytest.approx(before)
    twin.move_stage(StagePosition(alpha=math.radians(1.5)))
    after = twin._sample.diffraction_contrast(xs, ys, LM_RAD)

    def alike(a: np.ndarray, b: np.ndarray) -> float:
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))

    assert alike(before, after) < 0.5


def test_on_the_zone_the_star_is_drawn_on_the_window() -> None:
    twin = trial_twin()
    zone = twin._sample.zone_tilt_deg
    twin.move_stage(StagePosition(alpha=math.radians(zone[0]), beta=math.radians(zone[1] - 2.0)))
    twin.move_stage(StagePosition(beta=math.radians(zone[1])))
    # Somewhere on the bent window the crystal is exactly on its zone, and the direct beam is
    # weakest there: every plane of the zone diffracts at once. A strong two-beam contour can
    # darken one pixel as much, so it is the darkest percent of the window that is held to it.
    xs, ys = _grid(twin, n=160)
    contrast = twin._sample.diffraction_contrast(xs, ys, LM_RAD)
    sample = twin._sample
    rows, cols = np.nonzero(contrast <= np.percentile(contrast, 1.0))
    off = []
    for iy, ix in zip(rows, cols, strict=True):
        found = sample._where(float(xs[ix]), float(ys[iy]))
        assert found is not None
        off.append(sample._off_zone_rad(found[0], float(found[1][0]), float(found[2][0])))
    near = np.array(off) < math.radians(1.0)
    assert float(np.median(off)) < math.radians(1.0) and near.mean() > 0.75


def test_with_everything_let_through_the_contours_nearly_go() -> None:
    twin = trial_twin()
    xs, ys = _grid(twin)
    narrow = twin._sample.diffraction_contrast(xs, ys, LM_RAD)
    open_ = twin._sample.diffraction_contrast(xs, ys, 30e-3)
    assert open_.std() < 0.5 * narrow.std()


def _lm_look(twin) -> np.ndarray:
    twin.set_column_valves(False)
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_screen_inserted(True)
    twin.set_objective_lens_mode("LM")
    twin.set_magnification("LM 2300 x")
    twin.set_beam_diameter(1.5e-4)
    twin.set_column_valves(True)
    centre(twin, *mid(twin._sample.lamella_parts()[0]["window"]))
    look = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=2.0))
    data = np.asarray(look.data, dtype=float)
    assert "aperture_rad" not in look.metadata.extra
    assert twin.frame_truth(look)["aperture_rad"] == pytest.approx(LM_RAD)
    # The window, 4.0 by 3.3 um inside its 4.0 um width and 5.3 um height, binned until the
    # shot noise is small against a contour.
    n = data.shape[0] // 2
    patch = data[n - 96 : n + 96, n - 80 : n + 80]
    return patch.reshape(24, 8, 20, 8).mean(axis=(1, 3))


def test_an_lm_look_shows_them_and_a_flat_crystal_does_not() -> None:
    bent = _lm_look(trial_twin())
    config = load_config(TRIAL)
    lamella = config.backend.lamella.model_copy(update={"rocking_table": None})
    flat_twin = create_microscope(
        config.model_copy(update={"backend": config.backend.model_copy(update={"lamella": lamella})})
    )
    flat = _lm_look(flat_twin)
    # The two twins differ only in the table: what is left of one look over the other is the
    # crystal's turn, dark lines across a window that its mass alone leaves smooth.
    turned = bent / flat
    assert turned.std() > 0.1 and turned.min() < 0.8 * np.median(turned)


def test_the_lm_series_has_its_own_acceptance_only_if_told() -> None:
    config = load_config(TRIAL)
    assert config.backend.tem.optics.lm_acceptance_rad == pytest.approx(LM_RAD)
    plain = type(config.backend.tem.optics)()
    assert plain.lm_acceptance_rad is None  # then LM takes `acceptance_rad`, as before
