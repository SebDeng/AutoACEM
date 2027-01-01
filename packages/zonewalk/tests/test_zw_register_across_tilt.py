"""Registration across a real tilt: recorded frames where the window's corner moved about 1.8 um in a 5.56 um field.

A Hanning taper on the edge maps reads 0.5 and 0.7 um for reg0 and reg1, which would send the probe to the wrong
place. A flat-top taper gets those right and reads reg2 as (-130, -75) nm at this size. The window's corner, read by eye in the frames,
gives the answer, and these frames hold both failures: register has to take neither surface's highest peak on trust.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zonewalk.geometry import register

DATA = Path(__file__).parent / "data" / "tilt_frames_2026-11-06.npz"
NM_PER_PX = 5560.0 / 512

# by eye, from the window's corner in each frame, and within the tolerance of all three forms of the fix at full size
EXPECTED_NM = {"reg0": (-680.0, 1700.0), "reg1": (-650.0, 1700.0), "reg2": (-820.0, 830.0)}


@pytest.mark.parametrize("name", sorted(EXPECTED_NM))
def test_a_large_shift_across_a_tilt_registers_on_the_windows_corner(name: str) -> None:
    frames = np.load(DATA)
    dx, dy, quality = register(frames["tilt_ref"], frames[name])
    want = EXPECTED_NM[name]
    assert np.hypot(dx * NM_PER_PX - want[0], dy * NM_PER_PX - want[1]) < 120.0
    assert quality >= 8.0


def test_a_frame_registers_on_itself() -> None:
    frames = np.load(DATA)
    dx, dy, _ = register(frames["tilt_ref"], frames["tilt_ref"])
    assert abs(dx) < 0.01 and abs(dy) < 0.01
