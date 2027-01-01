"""The registration, the frame convention and the stage map, pinned to recorded HAADF overviews.

``tests/data`` holds the frames, binned, and what the full frames read. Everything about a real column that this
package claims is held here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stemnav.errors import RunFailed
from stemnav.geometry import edge_map, fit_map, locate, register, rotation, structure
from stemnav.plans import checked
from stemnav.profile import Profile
from stemnav.stagemap import MapRules, shape_problems
from stemnav_helpers import nm_per_px, real_frames, real_meta, real_move_um

GAIN = "overview_5560nm_195506"
CROSS = ("overview_5560nm_195950", "overview_2780nm_200024")
#: The three moves at scan rotation -20 deg the map is fitted from. The first reversed x.
FIT = [
    ("overview_5560nm_195835", "overview_5560nm_195913"),
    ("overview_5560nm_195913", "overview_5560nm_195950"),
    CROSS,
]
#: At scan rotation 0, alpha 6.9 and beta -6.4 deg. The second is 55 min long, drift included.
AT_ZERO = [
    ("overview_5560nm_205319", "overview_5560nm_205354"),
    ("overview_5560nm_205354", "overview_5560nm_214930"),
]
#: The stage map zonewalk ships (packages/zonewalk profiles); its scan rotation is not recorded.
ZONEWALK_MAP = np.array([[-0.555193136501647, 0.23849701485064068], [-0.1549025968594413, -0.8424995013330043]])


def _shift_nm(a: str, b: str) -> tuple[np.ndarray, float, float]:
    frames = real_frames()
    if (a, b) == CROSS:
        reg = locate(frames[a], frames[b], sigma_px=1.0)
    else:
        reg = register(frames[a], frames[b], sigma_px=1.0)
    return reg.shift_nm(nm_per_px(a)), reg.quality, reg.ambiguity


def _full_frame_shift_nm(a: str, b: str) -> np.ndarray:
    """What the full 1024 px frames read; the binned ones are held to it below."""
    pair = next(p for p in real_meta()["full_frame_pairs"] if (p["reference"], p["frame"]) == (a, b))
    return np.array(pair["shift_nm"])


def _fit() -> tuple[float, float, np.ndarray]:
    """The map at -20 deg, with the backlash the reversal lost fitted: (backlash um, rms nm, map)."""
    moves = np.array([real_move_um(a, b) for a, b in FIT])
    shifts = np.array([_full_frame_shift_nm(a, b) for a, b in FIT])
    best = None
    for lost in np.arange(0.0, 0.8, 0.002):
        m = moves.copy()
        m[0, 0] += lost
        matrix, rms = fit_map(m, shifts)
        if best is None or rms < best[1]:
            best = (float(lost), rms, matrix)
    assert best is not None
    return best


@pytest.fixture(scope="module")
def fitted() -> tuple[float, float, np.ndarray]:
    return _fit()


def test_the_scan_rotation_is_recorded_with_each_frame() -> None:
    frames = real_meta()["frames"]
    assert frames["overview_5560nm_195950"]["scan_rotation_deg"] == pytest.approx(-20.0)
    assert frames["overview_2780nm_200024"]["scan_rotation_deg"] == pytest.approx(-20.0)
    assert frames["overview_5560nm_201726"]["scan_rotation_deg"] == pytest.approx(0.0)


def test_the_binned_frames_read_what_the_full_frames_read() -> None:
    for pair in real_meta()["full_frame_pairs"]:
        a, b = pair["reference"], pair["frame"]
        if a == GAIN:
            continue
        shift, quality, ambiguity = _shift_nm(a, b)
        assert shift == pytest.approx(pair["shift_nm"], abs=15.0), (a, b)
        assert pair["quality"] > 8.0 and pair["ambiguity"] < 0.75, (a, b)
        if (a, b) != CROSS:  # binned, the small field inside the large one is right but less sure
            assert quality > 8.0 and ambiguity < 0.75, (a, b)


def test_a_pair_across_the_gain_change_is_refused_not_misread(shipped: Profile) -> None:
    """The detector's gain was raised after the first frame: the Pt saturates, and its edges are other edges."""
    frames = real_frames()
    full = next(p for p in real_meta()["full_frame_pairs"]
                if p["reference"] == GAIN and p["frame"].endswith("195835"))
    assert full["ambiguity"] > 0.9  # the full frames read it 1.3 um wrong, and said so
    with pytest.raises(RunFailed, match="two ways"):
        checked(shipped, frames[GAIN], frames["overview_5560nm_195835"], nm_per_px(GAIN), "the frame")


def test_the_right_pairs_pass_the_shipped_checks(shipped: Profile) -> None:
    frames = real_frames()
    for a, b in [*FIT[:2], *AT_ZERO]:
        reg = checked(shipped, frames[a], frames[b], nm_per_px(a), "the frame")
        assert reg.quality > shipped.register.min_quality


def test_every_real_frame_has_structure(shipped: Profile) -> None:
    for name, frame in real_frames().items():
        assert structure(frame) > shipped.frame.min_structure, name


def test_the_map_at_minus_20_deg_is_the_one_shipped(fitted, shipped: Profile) -> None:
    lost, rms, matrix = fitted
    assert lost == pytest.approx(0.39, abs=0.05)  # an x/y backlash of 200 to 400 nm is expected
    assert rms < 15.0
    assert shipped.map.scan_rotation_deg == -20.0 and shipped.map.field_nm == 5560.0
    assert np.array(shipped.map.matrix) == pytest.approx(matrix, abs=0.005)
    lengths = np.hypot(matrix[0], matrix[1])
    assert lengths == pytest.approx([0.89, 0.956], abs=0.01)


def test_without_the_backlash_the_reversed_move_reads_x_short() -> None:
    moves = np.array([real_move_um(a, b) for a, b in FIT])
    shifts = np.array([_full_frame_shift_nm(a, b) for a, b in FIT])
    plain, rms = fit_map(moves, shifts)
    assert float(np.hypot(*plain[:, 0])) == pytest.approx(0.78, abs=0.02)
    assert rms > 25.0


def test_the_map_is_square_and_right_handed_in_these_frames(shipped: Profile) -> None:
    matrix = np.array(shipped.map.matrix)
    assert np.linalg.det(matrix) > 0.0
    assert shape_problems(matrix, MapRules()) == []
    a = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    b = math.degrees(math.atan2(matrix[1, 1], matrix[0, 1]))
    assert abs(((b - a) + 180.0) % 360.0 - 180.0) == pytest.approx(90.0, abs=2.0)


def test_frames_the_other_way_up_give_a_mirrored_map_and_it_is_refused() -> None:
    """AutoScript's own rows: the convention mixed up is caught before a move, not after."""
    frames = real_frames()
    moves, shifts = [], []
    for a, b in FIT[:2]:
        reg = register(frames[a][::-1], frames[b][::-1], sigma_px=1.0)
        moves.append(real_move_um(a, b))
        shifts.append(reg.shift_nm(nm_per_px(a)))
    raw, _ = fit_map(np.array(moves), np.array(shifts))
    assert np.linalg.det(raw) < 0.0
    assert any("mirror" in p for p in shape_problems(raw, MapRules()))


def test_at_rotation_0_x_moves_the_picture_left_and_y_moves_it_up(shipped: Profile) -> None:
    """Read off the overviews by eye: +X to the left about 0.85, +Y up about 0.94."""
    m0 = shipped.map.stage_map().at(0.0, shipped.map.rotation_sense)
    assert m0[0, 0] == pytest.approx(-0.85, abs=0.05) and abs(m0[1, 0]) < 0.35
    assert m0[1, 1] == pytest.approx(-0.94, abs=0.05) and abs(m0[0, 1]) < 0.35


def test_turned_to_rotation_0_the_map_predicts_the_moves_made_there(shipped: Profile) -> None:
    stored = shipped.map.stage_map()
    errors = {}
    for sense in (1, -1):
        m0 = stored.at(0.0, sense)
        errors[sense] = [
            float(np.hypot(*(m0 @ real_move_um(a, b) * 1e3 - _shift_nm(a, b)[0]))) for a, b in AT_ZERO
        ]
    diagonal, pure_x = errors[1]
    assert pure_x < 120.0  # 1.5 um of picture
    assert diagonal < 450.0  # 2.5 um of picture, after a reversal, at alpha 6.9 and beta -6.4
    # Turned the other way, 40 deg off: 2 sin 20 deg of each move, and more.
    assert errors[-1][0] > 1800.0 and errors[-1][1] > 900.0
    assert shipped.map.rotation_sense == 1


def _angular_profile(frame: np.ndarray) -> np.ndarray:
    power = np.abs(np.fft.fftshift(np.fft.fft2(edge_map(frame, 2.0)))) ** 2
    power = np.log1p(power / np.median(power))  # so that one bright edge does not decide it alone
    h, w = power.shape
    y, x = np.mgrid[:h, :w]
    x, y = x - w // 2, y - h // 2
    r = np.hypot(x, y)
    keep = (r > 4) & (r < h // 4)
    theta = np.degrees(np.arctan2(y, x)) % 180.0
    hist, _ = np.histogram(theta[keep], bins=180, range=(0, 180), weights=power[keep])
    return hist / hist.sum()


def _turn_deg(a: np.ndarray, b: np.ndarray) -> int:
    """How far b's content is turned from a's, x toward y, by the frames' spectra (whole degrees)."""
    pa, pb = _angular_profile(a), _angular_profile(b)
    best = max(range(180), key=lambda k: float(np.dot(np.roll(pa, k), pb)))
    return best if best <= 90 else best - 180


def test_the_frames_turned_by_plus_20_deg_when_the_scan_went_from_minus_20_to_0() -> None:
    """The sense, read without the stage: the same lamella's edges, before and after the scan was turned."""
    frames = real_frames()
    for before in ("overview_5560nm_195913", "overview_5560nm_195950"):
        assert _turn_deg(frames[before], frames["overview_5560nm_201726"]) == pytest.approx(20, abs=2)
    for a, b in (AT_ZERO[0], FIT[0]):  # one scan rotation: no turn
        assert _turn_deg(frames[a], frames[b]) == pytest.approx(0, abs=2)


def test_zonewalks_map_points_where_this_one_does_at_rotation_0(shipped: Profile) -> None:
    """Its columns carry backlash (0.58, 0.88), so only their directions are compared."""
    m0 = shipped.map.stage_map().at(0.0, 1)
    for k in range(2):
        ours = math.degrees(math.atan2(m0[1, k], m0[0, k]))
        theirs = math.degrees(math.atan2(ZONEWALK_MAP[1, k], ZONEWALK_MAP[0, k]))
        assert abs(((ours - theirs) + 180.0) % 360.0 - 180.0) < 4.0


def test_a_half_field_shift_reads_right() -> None:
    """3 um at a 5.56 um field: 0.42 of it. A correlation that is not padded can read its wrap-around."""
    shift, _, _ = _shift_nm("overview_5560nm_195835", "overview_5560nm_195913")
    assert shift[0] == pytest.approx(2322.0, abs=15.0)
    assert np.allclose(rotation(0.0), np.eye(2))
