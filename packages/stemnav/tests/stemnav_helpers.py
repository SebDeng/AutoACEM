"""What the tests share beyond fixtures, under a name no other package's tests use."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from stemnav.driver import StopSignal
from stemnav.geometry import pixel_to_offset_nm
from stemnav.profile import Profile
from stemnav.record import read_events
from stemnav.reference import Reference
from stemnav.session import Paths, run_frame, run_goto

DATA = Path(__file__).parent / "data"
#: A frame size that keeps the simulator quick. Only the time a test takes changes.
SIM_PX = 192


@cache
def real_meta() -> dict[str, Any]:
    return json.loads((DATA / "overviews_2026-11-05.json").read_text(encoding="utf-8"))


@cache
def real_frames() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in ("overviews_rot-20_2026-11-05.npz", "overviews_rot0_2026-11-05.npz"):
        with np.load(DATA / name) as stored:
            out.update({k: stored[k].astype(float) for k in stored.files})
    return out


def real_move_um(a: str, b: str) -> np.ndarray:
    """The stage's read-back between two of the real frames, um."""
    frames = real_meta()["frames"]
    sa, sb = frames[a]["stage_um"], frames[b]["stage_um"]
    return np.array([sb[0] - sa[0], sb[1] - sa[1]])


def nm_per_px(stem: str) -> float:
    return real_meta()["frames"][stem]["field_nm"] / real_frames()[stem].shape[0]


def fast(profile: Profile, px: int = SIM_PX) -> Profile:
    """A profile with small frames: only the time a test takes changes."""
    return replace(profile, frame=replace(profile.frame, px=px))


def take_reference(sim: Any, profile: Profile, paths: Paths, field_nm: float = 5560.0) -> Path:
    """A reference on the simulator, as `stemnav frame` takes it."""
    result = run_frame(
        sim, profile, paths, field_nm=field_nm, on_column=False, stop=StopSignal([paths.stop_file]),
    )
    assert result["status"] == "done", result["reason"]
    return Path(result["reference"])


def goto(sim: Any, profile: Profile, paths: Paths, ref: Path, **kwargs: Any) -> dict[str, Any]:
    """A goto on the simulator, as the command line runs it."""
    stop = kwargs.pop("stop", None) or StopSignal([paths.stop_file])
    return run_goto(sim, profile, paths, reference_path=ref, on_column=False, stop=stop, **kwargs)


def address_of_pixel(sim: Any, ref: Path, u: float, v: float) -> np.ndarray:
    """The truth: the stage address of a reference's pixel, as the simulator knew it when the reference was
    taken. Valid only while nothing has moved since."""
    reference = Reference.load(ref)
    offset = pixel_to_offset_nm(u, v, reference.data.shape, reference.nm_per_px)
    return sim.address_of(offset)


def events(result: dict[str, Any]) -> list[dict[str, Any]]:
    return read_events(Path(result["record"]))
