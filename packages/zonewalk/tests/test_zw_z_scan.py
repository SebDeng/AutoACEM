"""The Z scan after a beta step: when to run one, and what its frames are scored on.

AutoACEM DESIGN §3.35: a scan runs when the height a beta step moves calls for it, not the angle. 0.1 deg is 0.47 um
of height 272 um from the axis and 1.06 um at 606 um, which leaves the far one out of a focus search's reach. And a
bright edge leaving the field can move a scan's peak by 1.2 um.
"""

from __future__ import annotations

import numpy as np

from zonewalk.backends.sim import SimColumn
from zonewalk.geometry import blur, shared_sharpness, sharpness
from zw_helpers import SEED, drive, scenario

NIGHT = {"start_tilt_deg": (1.0, 0.0), "zone_tilt_deg": (6.9, -6.4)}


def _scan_through_a_bright_edge() -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Seven frames of a Z scan, sharpest at the fifth, the field moving 6 px a frame and a bright rim at the
    first frame's left edge leaving it by the fifth."""
    rng = np.random.default_rng(0)
    specimen = blur(rng.normal(size=(300, 400)), 2.0) + 5.0
    specimen[:, :24] += 40.0
    frames, shifts = [], []
    for k in range(7):
        x0 = 6 * k
        frames.append(blur(specimen[50:250, x0 : x0 + 220], 0.5 + 1.5 * abs(k - 4)))
        shifts.append((-float(x0), 0.0))
    return frames, shifts


def test_a_bright_edge_leaving_the_field_does_not_move_the_sharpest_frame() -> None:
    frames, shifts = _scan_through_a_bright_edge()
    whole = [sharpness(f) for f in frames]
    shared = shared_sharpness(frames, shifts)
    assert int(np.argmax(whole)) == 3  # the rim's edge, still in the field, won the whole frame's score
    assert int(np.argmax(shared)) == 4
    assert abs(shared[3] - shared[5]) < 0.1 * shared[4]  # one frame either side of focus, alike


def test_one_frame_is_scored_whole() -> None:
    frames, _ = _scan_through_a_bright_edge()
    assert shared_sharpness(frames[:1], [(0.0, 0.0)]) == [sharpness(frames[0])]


def test_a_lamella_far_from_betas_axis_is_scanned_whenever_the_height_moved_a_quarter_micrometre(
    profile, paths
) -> None:
    """At 606 um from the axis a step of 0.03 deg moves the height 0.3 um: a rule of 0.1 deg would let 1.06 um by."""
    sim = SimColumn(scenario(**NIGHT), seed=SEED)
    sim.d.stage_um["x"] = 606.0 + profile.tilt.beta_axis_x_um
    result = drive("tilt", sim, profile, paths)
    assert result["status"] == "done", result["reason"]
    limit = profile.tilt.z_min_height_um
    summed = [t["unscanned_um"] for t in result["tilts"] if "unscanned_um" in t]
    assert summed
    assert len(result["z_scans"]) == sum(abs(u) >= limit for u in summed)
    assert abs(sim.defocus_um()) < 1.0


def test_a_field_that_moved_past_a_quarter_of_itself_is_scored_whole() -> None:
    frames, _ = _scan_through_a_bright_edge()
    far = [(-60.0 * k, 0.0) for k in range(len(frames))]  # the field gone past a quarter: nothing in every frame
    assert shared_sharpness(frames, far) == [sharpness(f) for f in frames]
