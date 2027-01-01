"""The 16 x 10 config: a field that nearly fits inside one supercell, and its bill.

The shipped 8 x 5 cell repeats every 2.53 x 2.74 nm, so on the 4 nm field the
drift envelope was measured at, EVERY point carries a landmark more than once
-- 100 % of the field, measured. The 16 x 10 cell takes that to 2.3 %: a
landmark appears once over 97.7 % of the field's area and twice in FOUR
corner regions, one at each corner, because the grain is seated at
46.44 degrees and the cell's short edge (5.056 nm) is under the 5.520 nm a
translation would have to clear before it could no longer land inside a 4 nm
square. The four are two pairs, and only the first pair is a practical hazard:
0.514 x 0.336 nm covering 1.09 % of the field each on one diagonal, and
0.032 x 0.228 nm covering 0.05 % each on the other, the second pair being one
31.25 pm frame pixel wide. The geometry test below measures all of that from
the config rather than taking it on trust.

This file is also the one place in the suite that pays for the big cell: the
S-matrix takes 21.9 s to build on an Apple M1 (322.6 s at the default
interpolation, which is why the config uses 8). Everything after the build is
~2 ms a frame, and the geometry test builds no S-matrix at all.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, load_config
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.recipes import MeasureDrift
from autoacem.recipes.engine import Engine

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
#: The drift the config declares, and therefore the truth this file measures
#: against. Kept here rather than read from the file so a silent edit to the
#: yaml fails the test instead of moving the target with it.
DRIFT_M_PER_S = (100e-12, -50e-12)
FIELD_M = 4e-9
#: Sulphur, whose columns the vacancy draw removes — the landmarks a
#: registration on this fixture actually has to work from.
_SULPHUR = 16
_A_PER_M = 1e10


def _seating(backend: TwinBackendConfig) -> tuple[float, tuple[float, float]]:
    """How the grain is seated and how big its cell is, off the twin itself.

    Read from a built twin rather than recomputed here: the seating is a
    seeded draw inside the sample (`uniform(0, pi/3)`), and a test that
    reproduced the draw would be asserting its own arithmetic. No frame is
    acquired, so no S-matrix is built.
    """
    twin = TwinMicroscope(backend)
    try:
        return float(twin._sample.rotation_rad), tuple(twin._sample.crystal.cell_a)
    finally:
        twin.close()


def _wrapping_translations(
    rotation_rad: float, cell_a: tuple[float, float], span: int = 4
) -> list[tuple[float, float]]:
    """Supercell translations that still land inside the field, world metres.

    The renderer wraps world into the cell with `ix %= npx`
    (`wave_renderer.render`), so a landmark is drawn again wherever a
    supercell translation, rotated back into the world frame, falls inside
    the scanned square.
    """
    cos_t, sin_t = math.cos(rotation_rad), math.sin(rotation_rad)
    lx, ly = cell_a
    inside = []
    for m, n in itertools.product(range(-span, span + 1), repeat=2):
        if m == 0 and n == 0:
            continue
        gx, gy = m * lx, n * ly
        tx = (cos_t * gx - sin_t * gy) / _A_PER_M
        ty = (sin_t * gx + cos_t * gy) / _A_PER_M
        if abs(tx) < FIELD_M and abs(ty) < FIELD_M:
            inside.append((tx, ty))
    return inside


def _sliver_mask(
    rotation_rad: float, cell_a: tuple[float, float], size: int = 2001
) -> tuple[np.ndarray, np.ndarray]:
    """Where in the field a landmark is drawn more than once, and the grid."""
    half = FIELD_M / 2.0
    axis = np.linspace(-half, half, size)
    xs, ys = np.meshgrid(axis, axis)
    mask = np.zeros(xs.shape, dtype=bool)
    for tx, ty in _wrapping_translations(rotation_rad, cell_a):
        mask |= (np.abs(xs + tx) <= half) & (np.abs(ys + ty) <= half)
    return mask, axis


def _vacancy_columns_a(backend: TwinBackendConfig) -> np.ndarray:
    """The sulphur columns this config's vacancy draw removed, crystal angstrom.

    A vacancy is an absence, so it is found by difference: the same cell built
    with `vacancy_fraction = 0` carries every column, and what is missing from
    the shipped one is the landmark set. Two twins, no frames, no S-matrix.
    """

    def columns(config: TwinBackendConfig) -> set[tuple[float, float]]:
        twin = TwinMicroscope(config)
        try:
            crystal = twin._sample.crystal
            sulphur = crystal.numbers == _SULPHUR
            return {tuple(np.round(xy, 4)) for xy in crystal.positions_a[sulphur][:, :2]}
        finally:
            twin.close()

    missing = columns(backend.model_copy(update={"vacancy_fraction": 0.0})) - columns(backend)
    return np.array(sorted(missing), dtype=np.float64)


def _images_in_field(
    rotation_rad: float,
    cell_a: tuple[float, float],
    columns_a: np.ndarray,
    span: int = 4,
) -> list[tuple[float, float]]:
    """Every world position at which the given crystal columns are drawn."""
    cos_t, sin_t = math.cos(rotation_rad), math.sin(rotation_rad)
    lx, ly = cell_a
    half = FIELD_M / 2.0
    seen = []
    for vx, vy in columns_a:
        for m, n in itertools.product(range(-span, span + 1), repeat=2):
            gx, gy = vx + m * lx, vy + n * ly
            wx = (cos_t * gx - sin_t * gy) / _A_PER_M
            wy = (sin_t * gx + cos_t * gy) / _A_PER_M
            if abs(wx) <= half and abs(wy) <= half:
                seen.append((wx, wy))
    return seen


def test_the_large_config_is_the_shipped_one_with_a_bigger_cell() -> None:
    """And the shipped one is untouched, which is the point of a second file."""
    large = load_config(CONFIGS / "twin-mos2-wave-large.yaml")
    default = load_config(CONFIGS / "twin-mos2-wave.yaml")
    assert isinstance(large.backend, TwinBackendConfig)
    assert isinstance(default.backend, TwinBackendConfig)

    assert large.backend.supercell == (16, 10)
    # f = 8 on a 16 x 10 cell truncates the exit wave to the same PRISM window
    # as f = 4 on 8 x 5: the same approximation, a quarter of the five-minute
    # build the default interpolation would cost here.
    assert large.backend.smatrix_interpolation == 8
    assert large.backend.noise.drift_velocity_m_per_s == DRIFT_M_PER_S
    # The four differences the config's header lists, and no fifth one.
    assert large.backend.vacancy_fraction == 0.05
    assert default.backend.vacancy_fraction == 0.005
    assert default.backend.supercell == (8, 5)
    assert default.backend.smatrix_interpolation == 4
    for field in ("physics", "sample", "seed", "ht_v", "aperture_rad", "probe_current_a"):
        assert getattr(large.backend, field) == getattr(default.backend, field)
    assert large.backend.clock == default.backend.clock
    assert large.backend.camera_length_m == default.backend.camera_length_m


def test_a_landmark_appears_once_except_in_four_corner_slivers() -> None:
    """What "a field inside one copy of the cell" is actually worth: 97.7 %.

    The absolute is false and the measurement is the point. The grain is
    seated at 46.44 degrees, so a supercell translation can only stop landing
    inside a 4 nm square once the cell edge reaches
    ``F / max(|cos|, |sin|)`` = **5.520 nm** — and 16 x 10 is 5.056 x 5.473 nm.
    Four translations still land, one at each corner of the field:
    ``g = (+-1, 0)`` covering 1.09 % of it each (0.514 x 0.336 nm, on the
    bottom-left/top-right diagonal) and ``g = (0, +-1)`` 0.05 % each
    (0.032 x 0.228 nm, the other diagonal, one frame pixel wide). Measured, a
    landmark is drawn twice over **2.28 %** of the field and once over the
    other 97.7 %.

    That is still the whole reason the config exists, and this test asserts the
    comparison rather than the absolute: on the shipped 8 x 5 cell the same
    field measures **100.00 %** — twelve translations land inside it and there
    is nowhere on it a landmark appears only once.

    And the landmarks this fixture actually registers on are clear of the
    slivers, which is the claim a registration experiment needs. Seed 42
    removes eleven sulphur columns from the 16 x 10 cell; six of them are drawn
    on the field, each **exactly once**, and none sits in the mask. Two routes
    to one statement, deliberately: the copy count is arithmetic on the
    translations, the mask is geometry on the field, and a bug in either would
    have to be reproduced in the other to pass.

    The clearance of the landmarks is a property of **seed 42**, not of the
    cell: the seed drives the seating and the vacancy draw together, and over
    seeds 0-39 exactly one (seed 37, seated at 42.25 degrees) puts two of its
    nine drawn landmark images inside a sliver. Changing the seed in the yaml
    re-opens that question, and this test is what asks it — it pins the
    46.44 degree seating, so a seed edit fails here rather than quietly
    seating a landmark in a corner.

    Costs no S-matrix: four twins are built and none is asked for a frame.
    """
    large = load_config(CONFIGS / "twin-mos2-wave-large.yaml").backend
    default = load_config(CONFIGS / "twin-mos2-wave.yaml").backend
    assert isinstance(large, TwinBackendConfig)
    assert isinstance(default, TwinBackendConfig)

    rotation_rad, cell_a = _seating(large)
    assert math.degrees(rotation_rad) == pytest.approx(46.44, abs=0.01)
    assert cell_a == pytest.approx((50.56, 54.73), abs=0.01)
    # Why the slivers exist at all, in one line: the short edge is under the
    # bound, so the config could not have been clean at 16 x 10.
    tight_bound_m = FIELD_M / max(abs(math.cos(rotation_rad)), abs(math.sin(rotation_rad)))
    assert tight_bound_m == pytest.approx(5.520e-9, rel=0.01)
    assert min(cell_a) / _A_PER_M < tight_bound_m

    mask, axis = _sliver_mask(rotation_rad, cell_a)
    assert len(_wrapping_translations(rotation_rad, cell_a)) == 4
    assert float(mask.mean()) == pytest.approx(0.0228, abs=0.002)

    # The comparison the config is FOR, on the same field.
    default_rotation, default_cell = _seating(default)
    default_mask, _axis = _sliver_mask(default_rotation, default_cell)
    assert len(_wrapping_translations(default_rotation, default_cell)) == 12
    assert float(default_mask.mean()) == 1.0  # nowhere on it is a landmark unique

    columns = _vacancy_columns_a(large)
    assert len(columns) == 11  # seed 42's draw over the 16 x 10 cell
    drawn = _images_in_field(rotation_rad, cell_a, columns)
    assert len(drawn) == 6  # six on the field, and six is also the copy COUNT
    # ... which is the same statement said twice: one image per column that
    # reaches the field, and none of those images inside the sliver mask.
    for wx, wy in drawn:
        row = int(np.argmin(np.abs(axis - wy)))
        col = int(np.argmin(np.abs(axis - wx)))
        assert not bool(mask[row, col])


@pytest.mark.slow
def test_a_drift_series_on_a_field_inside_one_supercell(tmp_path: Path) -> None:
    """SLOW (25.4 s): the only test in the suite that builds the 16 x 10 cell.

    Measured through this config: pairwise bias (+0.139, +0.037) px, RMS
    (0.544, 0.214) px, fitted (+107.7 +- 8.1, -47.9 +- 3.2) pm/s against a
    truth of (+100, -50). The bound is 25 pm/s, 3.2x the worst component
    measured — a single sixteen-frame block at 10 us is worth about 10 % of
    the velocity and this test says so rather than pretending otherwise.

    The same fixture with a bare clock reads (+94.4 +- 5.8, -59.5 +- 5.3):
    this config carries the shipped 0.05 s optics settle, so `set_defocus` and
    `set_field_of_view` put the series 0.1 s and 10 pm further along before
    frame one, and one block's answer moves by more than 10 pm/s with it
    (DESIGN §3.17, row 7 and the note under the table).
    """
    config = load_config(CONFIGS / "twin-mos2-wave-large.yaml")
    twin = TwinMicroscope(config.backend)
    twin.set_defocus(0.0)
    # Inside one 5.06 x 5.47 nm copy of the cell over 97.7 % of its area;
    # four corner regions still wrap, and the test above measures which.
    twin.set_field_of_view(FIELD_M)
    bus = EventBus()
    engine = Engine(twin, DataStore(tmp_path, events=bus), bus)

    try:
        result = engine.run(MeasureDrift(), {"correct": "none"})
    finally:
        # A 16 x 10 S-matrix is the biggest single thing this suite holds; the
        # next file to run should not inherit it (tests/test_measure_drift.py's
        # module docstring, on the same hazard at a quarter of the size).
        twin._smatrix_cache.clear_memory()
        twin.close()

    assert result.succeeded is True
    summary = result.summary
    assert abs(summary["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 25e-12
    assert abs(summary["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 25e-12
    assert summary["shortest_period_m"] == pytest.approx(3.16e-10, rel=0.03)
