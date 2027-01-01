"""``autoacem tem``: the commands that take several steps.

Twin only. ``diff-shift --to`` and ``focus --to``: an absolute target reached
in capped steps, never a relative step back after a refusal.
``acquire --frames N --throwaway S``: several exposures in one call, each saved
with the column's conditions beside it. ``centre-on``: a pixel picked on a
saved image becomes a stage move.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import SiteConfig, TemSurfaceConfig, TwinBackendConfig, TwinTemConfig
from autoacem.errors import AdapterError
from autoacem.tem import cli as tem_cli
from autoacem.tem.commands import COMMANDS
from autoacem.tem.runner import TemSession, run_action


def _config(tmp_path: Path, **tem: Any) -> SiteConfig:
    return SiteConfig(
        name="twin-tem-workflows",
        backend=TwinBackendConfig(tem=TwinTemConfig(start_optical_mode="tem")),
        tem=TemSurfaceConfig(
            journal_root=tmp_path, stop_flag=tmp_path / "STOP", pid_dir=tmp_path / "pids", **tem
        ),
    )


def _session(tmp_path: Path, **tem: Any) -> tuple[TemSession, TwinMicroscope]:
    config = _config(tmp_path, **tem)
    twin = TwinMicroscope(config.backend)
    return TemSession(config, microscope=twin, hard_exit=False), twin


@pytest.fixture
def setup(tmp_path: Path):
    session, twin = _session(tmp_path)
    yield session, twin
    session.close()


def _act(session: TemSession, name: str, **raw: Any):
    return run_action(session, name, raw, why="test", src=["user:test"], expect="it happens")


def _ready(session: TemSession) -> None:
    for name, state in (("valves", "open"), ("screen", "in"), ("blank", "on")):
        assert _act(session, name, state=state).ok


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    tem_cli.add_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(["tem", *argv])


# -- an absolute target for a relative control ----------------------------------


def test_diff_shift_to_goes_in_steps_under_the_cap_and_lands(setup) -> None:
    session, twin = setup
    done = _act(session, "diff-shift", to=(-0.0096, -0.0024))
    assert done.ok, done.result
    assert twin.get_tem_deflector("image_tilt") == pytest.approx((-0.0096, -0.0024))
    assert done.result.endswith("(target (-0.00960, -0.00240), 2 steps)")
    steps = [s for s in done.entry["steps"] if s["kind"] == "Deflect"]
    assert len(steps) == 2
    assert all(max(abs(s["dx"]), abs(s["dy"])) <= 0.005 for s in steps)
    assert done.entry["what"] == "diff-shift to (-0.0096, -0.0024) rad"


def test_a_refused_step_is_followed_by_a_target_not_a_step_back(setup) -> None:
    """-6 mrad is refused against the 5 mrad cap. The way back is the set point itself: a
    relative 'back' step after a refusal would leave image_tilt off it."""
    session, twin = setup
    set_point = (-0.00959, -0.00241)
    assert _act(session, "diff-shift", to=set_point).ok
    refused = _act(session, "diff-shift", dx=-0.006)
    assert not refused.ok and "per-step cap" in refused.result
    assert refused.column_changed == "no"
    assert twin.get_tem_deflector("image_tilt") == pytest.approx(set_point)
    back = _act(session, "diff-shift", to=set_point)
    assert back.ok and "0 steps" in back.result
    assert twin.get_tem_deflector("image_tilt") == pytest.approx(set_point)


@pytest.mark.parametrize(
    ("start", "goal"),
    [
        ((0.0, 0.0), (0.015, 0.0)),  # the whole travel, three caps
        ((-0.00359, -0.00241), (-0.00859, -0.00241)),  # exactly one cap
        ((0.0012, 0.0), (0.0112, -0.0031)),
    ],
)
def test_diff_shift_to_a_whole_number_of_caps_lands(setup, start, goal) -> None:
    """Split at the cap itself, a read-back's rounding pushes a step 1 ulp over it, and
    about one whole-cap target in three stops part-way."""
    session, twin = setup
    twin.set_tem_deflector("image_tilt", *start)
    done = _act(session, "diff-shift", to=goal)
    assert done.ok, done.result
    assert twin.get_tem_deflector("image_tilt") == pytest.approx(goal)


def test_focus_to_a_whole_number_of_caps_lands(setup) -> None:
    session, twin = setup
    twin.set_defocus(-0.703e-6)
    done = _act(session, "focus", to_um=-4.703)
    assert done.ok, done.result
    assert twin.get_defocus() * 1e6 == pytest.approx(-4.703)


def test_diff_shift_to_beyond_its_travel_moves_nothing(setup) -> None:
    session, twin = setup
    refused = _act(session, "diff-shift", to=(0.02, 0.0))
    assert not refused.ok and "max_image_tilt_travel" in refused.result
    assert "nothing was moved" in refused.result and refused.column_changed == "no"
    assert twin.get_tem_deflector("image_tilt") == (0.0, 0.0)


def test_diff_shift_to_stops_with_the_read_back_when_a_step_fails(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, twin = setup
    real = twin.set_tem_deflector
    calls = []

    def second_fails(name: str, x: float, y: float) -> None:
        calls.append((x, y))
        if len(calls) == 2:
            raise AdapterError("RPC timeout")
        real(name, x, y)

    monkeypatch.setattr(twin, "set_tem_deflector", second_fails)
    failed = _act(session, "diff-shift", to=(-0.008, 0.0))
    assert not failed.ok
    assert "stopped after 1 of 2 steps: it reads (-0.00400, 0.00000)" in failed.result
    assert "target is (-0.00800, 0.00000)" in failed.result and "RPC timeout" in failed.result
    assert failed.column_changed == "maybe"
    assert twin.get_tem_deflector("image_tilt") == pytest.approx((-0.004, 0.0))


def test_a_step_and_a_target_together_are_refused(setup) -> None:
    session, _ = setup
    both = _act(session, "diff-shift", dx=0.001, to=(0.0, 0.0))
    assert not both.ok and "not both" in both.result
    both = _act(session, "focus", dz_um=0.5, to_um=-0.7)
    assert not both.ok and "not both" in both.result
    nan = _act(session, "diff-shift", to=(float("nan"), 0.0))
    assert not nan.ok and "invalid diff-shift parameters" in nan.result


def test_focus_to_reaches_the_target_in_steps_and_refuses_past_its_travel(setup) -> None:
    session, twin = setup
    start = twin.get_defocus() * 1e6
    done = _act(session, "focus", to_um=start - 0.7)
    assert done.ok and "1 step)" in done.result, done.result
    assert twin.get_defocus() * 1e6 == pytest.approx(start - 0.7)
    far = _act(session, "focus", to_um=start + 4.3)
    assert far.ok and "3 steps)" in far.result, far.result
    assert twin.get_defocus() * 1e6 == pytest.approx(start + 4.3)
    sets = [s for s in far.entry["steps"] if s["kind"] == "SetTem"]
    assert len(sets) == 3
    refused = _act(session, "focus", to_um=start + 4.3 - 6.5)
    assert not refused.ok and "max_focus_travel_um" in refused.result
    assert twin.get_defocus() * 1e6 == pytest.approx(start + 4.3)


def test_the_cli_takes_a_target() -> None:
    args = _parse("diff-shift", "--to", "-0.0096", "-0.0024", "--why", "w", "--src", "user:t")
    assert tem_cli._params(args, "diff-shift") == {"dx": 0.0, "dy": 0.0, "to": (-0.0096, -0.0024)}
    args = _parse("focus", "--to", "-0.7")
    assert tem_cli._params(args, "focus") == {"dz_um": 0.0, "to_um": -0.7}
    args = _parse("focus", "--dz", "0.5")
    assert tem_cli._params(args, "focus") == {"dz_um": 0.5}
    with pytest.raises(SystemExit):
        _parse("diff-shift", "--to", "nan", "0")


# -- several exposures in one call ------------------------------------------------


def test_acquire_frames_saves_every_frame_with_its_conditions(setup) -> None:
    session, twin = setup
    _ready(session)
    assert _act(session, "projector", mode="diffraction").ok
    assert _act(session, "diff-shift", to=(-0.0096, -0.0024)).ok
    done = _act(
        session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True, frames=3
    )
    assert done.ok, done.result
    assert done.result.startswith("3 x 0.2 s Flucam tem-diffraction 128x128 over ")
    stems = [part.removesuffix(".npy") for part in done.result.split("-> ")[1].split(", ")]
    assert len(set(stems)) == 3
    run = session.journal.run_dir()
    for i, stem in enumerate(stems, start=1):
        meta = json.loads((run / f"{stem}.json").read_text(encoding="utf-8"))
        assert meta["extra"]["series"] == {"index": i, "of": 3}
        conditions = meta["extra"]["conditions"]
        assert conditions["deflector.image_tilt"] == pytest.approx([-0.0096, -0.0024])
        assert conditions["projector_mode"] == "diffraction"
        assert "camera_length" in conditions and "spot_size_index" in conditions
        assert "unread" not in conditions
        assert meta["is_beam_blanked"] is False
    assert twin.is_beam_blanked()
    assert done.entry["frames"] == [f"{stem}.png" for stem in stems]
    # Each frame through its own scoped unblank: the scope's close blanks again.
    steps = [(s["kind"], s.get("blanked", s.get("action"))) for s in done.entry["steps"]]
    scoped = [s for s in steps if s[0] in ("Blank", "Scope", "AcquireCamera")]
    unit = [("Scope", "open"), ("Blank", False), ("AcquireCamera", None), ("Scope", "close")]
    assert scoped == unit * 3
    assert done.entry["what"] == "acquire Flucam 0.2 s x3 bin 8 unblanked"


def test_a_throwaway_is_exposed_and_not_saved(setup) -> None:
    session, _ = setup
    _ready(session)
    done = _act(
        session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, frames=2, throwaway_s=0.1
    )
    assert done.ok, done.result
    exposures = [s["exposure_s"] for s in done.entry["steps"] if s["kind"] == "AcquireCamera"]
    assert exposures == [0.1, 0.2, 0.2]
    assert len(done.result.split("-> ")[1].split(", ")) == 2
    assert "after a 0.1 s throwaway" in done.entry["what"]


def test_one_frame_also_carries_its_conditions(setup) -> None:
    session, _ = setup
    _ready(session)
    done = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8)
    assert done.ok
    stem = done.result.split("-> ")[1].removesuffix(".npy")
    meta = json.loads((session.journal.run_dir() / f"{stem}.json").read_text(encoding="utf-8"))
    conditions = meta["extra"]["conditions"]
    assert "deflector.image_tilt" in conditions and conditions["magnification"]["label"]
    assert "series" not in meta["extra"]


def test_a_condition_that_cannot_be_read_is_named_not_fatal(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, twin = setup
    _ready(session)

    def no_beam_stop() -> str:
        raise AdapterError("optics.beam_stopper: not available")

    monkeypatch.setattr(twin, "get_beam_stop", no_beam_stop)
    done = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8)
    assert done.ok, done.result
    stem = done.result.split("-> ")[1].removesuffix(".npy")
    meta = json.loads((session.journal.run_dir() / f"{stem}.json").read_text(encoding="utf-8"))
    assert "not available" in meta["extra"]["conditions"]["unread"]["beam_stop"]


def test_a_failed_exposure_keeps_the_frames_before_it_and_blanks(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, twin = setup
    _ready(session)
    real = twin.acquire_camera
    taken = []

    def third_fails(settings: Any) -> Any:
        taken.append(settings)
        if len(taken) == 3:
            raise AdapterError("the FluCam is held by another program")
        return real(settings)

    monkeypatch.setattr(twin, "acquire_camera", third_fails)
    failed = _act(
        session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True, frames=4
    )
    assert not failed.ok and "exposure 3 of 4 did not complete" in failed.result
    assert failed.result.count("frame kept: ") == 2
    assert len(failed.entry["frames"]) == 2
    assert twin.is_beam_blanked()


def test_a_stop_between_frames_keeps_them_and_opens_the_beam_no_more(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A STOP between frames lands before the next unblank, and the frames already taken
    are saved."""
    session, twin = setup
    _ready(session)
    real = twin.acquire_camera
    taken = []

    def stop_after_the_third(settings: Any) -> Any:
        frame = real(settings)
        taken.append(frame)
        if len(taken) == 3:
            assert session.stop is not None
            session.stop.set()
        return frame

    monkeypatch.setattr(twin, "acquire_camera", stop_after_the_third)
    stopped = _act(
        session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True, frames=6
    )
    assert not stopped.ok and "Stopped" in stopped.result
    assert stopped.result.count("frame kept: ") == 3 and len(stopped.entry["frames"]) == 3
    unblanks = [s for s in stopped.entry["steps"] if s["kind"] == "Blank"]
    assert len(unblanks) == 3 and len(taken) == 3
    assert twin.is_beam_blanked()


def test_one_call_asks_for_at_most_a_minute_of_exposure(setup) -> None:
    session, _ = setup
    refused = _act(session, "acquire", camera="Flucam", exposure_s=5.0, frames=13)
    assert not refused.ok and "65 s of exposure in one call" in refused.result


def test_the_driver_holds_the_call_to_its_budget(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget is a backstop the driver enforces, whatever the plan does."""
    import dataclasses

    session, _ = setup
    _ready(session)
    stingy = dataclasses.replace(COMMANDS["acquire"], budget=lambda p: (1, p.exposure_s))
    monkeypatch.setitem(COMMANDS, "acquire", stingy)
    refused = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, frames=2)
    assert not refused.ok and "acquisition budget of 1" in refused.result


def test_the_cli_takes_frames_and_a_throwaway() -> None:
    args = _parse("acquire", "Flucam", "--exposure", "1", "--frames", "10", "--throwaway", "0.5")
    raw = tem_cli._params(args, "acquire")
    assert raw["frames"] == 10 and raw["throwaway_s"] == 0.5 and raw["exposure_s"] == 1.0


# -- C11a: a pixel on a saved image becomes a stage move -------------------------------


def _image(session: TemSession, binning: int = 8) -> tuple[str, dict[str, Any]]:
    _ready(session)
    done = _act(
        session, "acquire", camera="Flucam", exposure_s=0.2, binning=binning, unblank=True
    )
    assert done.ok, done.result
    stem = done.result.split("-> ")[1].removesuffix(".npy")
    meta = json.loads((session.journal.run_dir() / f"{stem}.json").read_text(encoding="utf-8"))
    return stem, meta


def test_centre_on_moves_the_stage_by_the_picked_offset(setup) -> None:
    """+X stage moves the picture left and +Y moves it down: a feature
    40 px right of and 20 px above the centre needs +40 px of x and +20 px of y."""
    session, twin = setup
    stem, meta = _image(session)
    ps_um = meta["pixel_size_m"] * 1e6
    c = (128 - 1) / 2
    before = twin.get_stage()
    done = _act(session, "centre-on", frame=stem, u=c + 40, v=c - 20)
    assert done.ok, done.result
    after = twin.get_stage()
    assert (after.x - before.x) * 1e6 == pytest.approx(40 * ps_um)
    assert (after.y - before.y) * 1e6 == pytest.approx(20 * ps_um)
    assert (after.alpha, after.beta) == (before.alpha, before.beta)
    assert "owed" not in done.result
    card = [f for f in done.entry["frames"] if "_pick_" in f]
    assert len(card) == 1 and (session.journal.run_dir() / card[0]).is_file()
    assert done.entry["what"] == f"centre-on ({c + 40:g}, {c - 20:g}) of {Path(stem).name}"


def test_centre_on_follows_the_configured_handedness(tmp_path: Path) -> None:
    """A camera turned 90 degrees: +x stage moves the picture down, +y moves it left."""
    session, twin = _session(tmp_path, stage_to_image=((0.0, 1.0), (-1.0, 0.0)))
    stem, meta = _image(session)
    ps_um = meta["pixel_size_m"] * 1e6
    c = (128 - 1) / 2
    done = _act(session, "centre-on", frame=stem, u=c + 40, v=c)
    assert done.ok, done.result
    stage = twin.get_stage()
    assert stage.x * 1e6 == pytest.approx(0.0, abs=1e-9)
    assert stage.y * 1e6 == pytest.approx(40 * ps_um)
    session.close()


def test_centre_on_owes_what_the_stage_cannot_step(setup) -> None:
    session, twin = setup
    stem, meta = _image(session)
    ps_um = meta["pixel_size_m"] * 1e6
    small = 0.1 / ps_um  # 0.1 um of picture, below the 0.3 um the stage can step
    c = (128 - 1) / 2
    refused = _act(session, "centre-on", frame=stem, u=c + small, v=c)
    assert not refused.ok and "below the 0.3 um" in refused.result
    assert refused.column_changed == "no" and twin.get_stage().x == 0.0
    done = _act(session, "centre-on", frame=stem, u=c + 40, v=c + small)
    assert done.ok and "owed (+0.00, -0.10) um" in done.result, done.result
    assert twin.get_stage().y == 0.0


def test_centre_on_refuses_a_frame_the_stage_has_left(setup) -> None:
    session, _ = setup
    stem, _ = _image(session)
    assert _act(session, "stage-rel", dx_um=2.0).ok
    refused = _act(session, "centre-on", frame=stem, u=100, v=40)
    assert not refused.ok and "stage x moved" in refused.result
    assert "take a new frame" in refused.result and refused.column_changed == "no"
    stem, _ = _image(session)
    assert _act(session, "tilt", alpha_deg=1.0).ok
    refused = _act(session, "centre-on", frame=stem, u=100, v=40)
    assert not refused.ok and "alpha moved" in refused.result


def test_centre_on_refuses_a_pattern_a_pixel_off_the_frame_and_an_unknown_frame(setup) -> None:
    session, _ = setup
    stem, _ = _image(session)
    off = _act(session, "centre-on", frame=stem, u=128, v=10)
    assert not off.ok and "outside the 128x128 frame" in off.result
    assert _act(session, "projector", mode="diffraction").ok
    pattern = _act(session, "acquire", camera="Flucam", exposure_s=0.2, binning=8, unblank=True)
    pattern_stem = pattern.result.split("-> ")[1].removesuffix(".npy")
    refused = _act(session, "centre-on", frame=pattern_stem, u=10, v=10)
    assert not refused.ok and "no real-space pixel size" in refused.result
    missing = _act(session, "centre-on", frame="frames/nothing_here", u=10, v=10)
    assert not missing.ok and "no saved frame" in missing.result


def test_centre_on_refuses_a_look_it_cannot_take_before_it_moves(setup) -> None:
    session, twin = setup
    stem, _ = _image(session)
    assert _act(session, "screen", state="out").ok
    refused = _act(session, "centre-on", frame=stem, u=100, v=40, look_s=0.2, unblank=True)
    assert not refused.ok and "fluorescent screen" in refused.result
    assert refused.column_changed == "no" and twin.get_stage().x == 0.0


def test_a_look_that_fails_after_the_move_reports_the_move(
    setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the look fails, the move's report and the pick card are kept, and the failure
    does not read as a refusal before the column."""
    session, twin = setup
    stem, _ = _image(session)

    def held(settings: Any) -> Any:
        raise AdapterError("the FluCam is held by another program")

    monkeypatch.setattr(twin, "acquire_camera", held)
    failed = _act(session, "centre-on", frame=stem, u=100, v=40, look_s=0.2, unblank=True)
    assert not failed.ok and failed.column_changed == "maybe"
    assert "TemFailed: stage moved (" in failed.result and "then the look failed" in failed.result
    assert "held by another program" in failed.result
    assert any("_pick_" in f for f in failed.entry["frames"])
    assert twin.get_stage().x != 0.0 and twin.is_beam_blanked()


def test_centre_on_looks_after_the_move_and_draws_the_centre(setup) -> None:
    session, twin = setup
    stem, _ = _image(session)
    run = session.journal.run_dir()
    c = (128 - 1) / 2
    # The frame by any of its names: the .npy, the .json, or the stem under the run.
    done = _act(
        session, "centre-on", frame=str(run / f"{stem}.json"), u=c - 30, v=c, look_s=0.2,
        unblank=True,
    )
    assert done.ok, done.result
    assert twin.is_beam_blanked()
    pngs = done.entry["frames"]
    assert len(pngs) == 3  # the look, its centre card, the pick card
    assert any("_centre_" in f for f in pngs) and any("_pick_" in f for f in pngs)
    card = next(f for f in pngs if "_centre_" in f)
    assert (run / card).read_bytes().startswith(b"\x89PNG")
    assert [s["kind"] for s in done.entry["steps"]].count("AcquireCamera") == 1
    assert math.isclose(twin.get_stage().x * 1e6, -30 * _pixel_um(run, stem))


def _pixel_um(run: Path, stem: str) -> float:
    return json.loads((run / f"{stem}.json").read_text(encoding="utf-8"))["pixel_size_m"] * 1e6


def test_the_cli_takes_a_pick() -> None:
    args = _parse("centre-on", "--frame", "frames/x", "--u", "10", "--v", "20", "--look", "0.5")
    assert tem_cli._params(args, "centre-on") == {
        "frame": "frames/x", "u": 10.0, "v": 20.0, "look_s": 0.5, "unblank": False,
    }


def test_render_card_marks_the_pick_and_the_centre() -> None:
    from autoacem.tem.runner import render_card

    data = np.random.default_rng(0).poisson(100, (64, 64)).astype(np.uint16)
    rgb = render_card(data, ((10.0, 20.0, "pick"), (31.5, 31.5, "centre")))
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[20, 10]) == (255, 64, 64)
    ring = (rgb == np.array((64, 255, 64), dtype=np.uint8)).all(axis=2)
    assert ring.any() and not ring[31, 31]
