"""A whole trial on the twin, in one world (DESIGN §3.35, piece 7): the rehearsal from start to
finish, the four tools on the twin, and that what one step leaves the next one meets."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import pytest

from autoacem.config import SiteConfig, load_config
from autoacem.trial import twin_tools
from autoacem.trial.rehearse import RehearsalRefused, rehearse
from autoacem.trial.tools import ToolRefused
from twin_world import TRIAL, centre, mid, trial_config, trial_twin

pytest.importorskip("stemnav")
pytest.importorskip("stemfocus")
pytest.importorskip("zonewalk")
pytest.importorskip("probetune")

#: A trial's steps in the order a rehearsal runs them.
STEPS = [
    "new", "reset", "flash", "start", "centre-lm", "mag-lm", "centre-lm", "mag-lm", "centre-lm",
    "lamella", "height", "to-stem", "frame", "goto", "focus-pt", "tune-probe", "frame", "goto",
    "park", "tilt-zone", "place-field", "image-field", "close",
]  # fmt: skip


def _rehearsed(tmp_path_factory, lamella: int):
    root = tmp_path_factory.mktemp(f"rehearsal{lamella}")
    said: list[str] = []
    # The regression rehearsal holds the world still: lamella 0's tilt walk is known to break in
    # the weather the world now carries (DESIGN §3.36), and stays there as a hard case; the
    # weather's own rehearsal is below.
    done = rehearse(trial_config(), root / "session", say=said.append, lamella=lamella)
    return done, root / "session", said


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One rehearsal for the module: it is a whole trial, about a minute."""
    return _rehearsed(tmp_path_factory, 0)


@pytest.fixture(scope="module")
def run_other(tmp_path_factory):
    """The same trial on the twin's other lamella: 179 um from beta's axis, not 608."""
    return _rehearsed(tmp_path_factory, 1)


def _image_row(done) -> dict:
    rows = [json.loads(line) for line in Path(done.record).read_text(encoding="utf-8").splitlines()]
    (image,) = [r for r in rows if r["step"] == "image"]
    return image["data"]


def test_a_whole_trial_runs_on_the_twin_from_start_to_finish(run) -> None:
    done, _, said = run
    assert done.ok, (done.stopped_at, [s for s in done.steps if s["status"] != "ok"])
    assert [s["step"] for s in done.steps] == STEPS
    assert all(s["status"] == "ok" for s in done.steps)
    assert any(line.startswith("tilt-zone: ok") for line in said)
    # About a quarter of an hour on the twin's clock: a tune is nine minutes of it.
    # The twin's clock charges the column's overheads (DESIGN §3.36): about 28 min here.
    assert 8.0 < done.truth["twin_minutes"] < 40.0


def test_the_truth_names_the_twin_the_world_and_the_start(run) -> None:
    """Which twin and which world a rehearsal ran in (DESIGN §3.39): beside it, a score means
    something. Without a start seed the twin began from its own fixed state."""
    from autoacem.adapters import twin_release

    done, _session, _said = run
    head = done.truth["provenance"]
    assert head["twin"] == twin_release.twin_fingerprint()[:16]
    assert head["world"] == twin_release.world_fingerprint(trial_config().backend)[:16]
    assert head["start"] is None


def test_every_phase_left_its_entry_in_the_trial_s_record(run) -> None:
    done, session, _ = run
    record = Path(done.record)
    assert record == session / ".autoacem" / "trials" / "trial_1.jsonl"
    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows if r["step"] != "phase"] == [
        "trial", "reset", "flash", "t0", "lamella", "height", "stem", "focus", "tune", "tilt",
        "place", "image",
    ]  # fmt: skip
    assert [r["phase"] for r in rows if r["step"] == "phase"] == [
        "lamella", "pt", "tune", "zone", "image", "close",
    ]  # fmt: skip


def test_what_stands_in_is_said(run) -> None:
    done, _, _ = run
    # The height and the image are the trial's own steps now; only the screen is by hand.
    assert len(done.stand_ins) == 1 and "screen" in done.stand_ins[0]
    assert done.to_dict()["stand_ins"] == done.stand_ins


def test_the_steps_changed_one_world(run) -> None:
    done, _, _ = run
    truth = done.truth
    # tilt-zone tilted the twin's stage, and the crystal under the probe is on its zone: it
    # started about 9 degrees off. Where on the bent window decides the tilt: the zone lies
    # along the beam at (6.9, -6.4) at the window's centre, and the spot is 0.67 um from the cap.
    assert truth["off_zone_total_deg"] < 0.6
    assert math.hypot(*truth["stage_tilt_deg"]) > 6.0
    # And the height was kept through it, within what the image chain can reach: zonewalk finds
    # Z after each beta step "to about a micrometre" (its tool card), and `image-field` searches
    # +-500 nm of the objective, 685 nm at the probe.
    assert abs(truth["height_error_nm"]) < 685.0
    # tune-probe tuned the twin's probe: the reload left B2 at 160 nm and A2 at 170. Where they end
    # depends on the tableaus' noise: over eight draws B2 ended at 2-62 nm and A2 at 4-44; this
    # world's draw ends at 45 and 42. A bound of 25 would hold for some draws only (DESIGN §3.35,
    # piece 7).
    corrector = truth["corrector_nm"]
    for term, bound in (("A1", 6.0), ("B2", 55.0), ("A2", 55.0)):
        assert math.hypot(*corrector[term]) < bound, term
    assert abs(corrector["C3"][0]) < 2000.0  # from -3744
    # The looks and the frames of every tool are in the twin's one dose account, and so are
    # the tableaus (the gate's C1A1 and the tune's).
    assert truth["dose_events"]["look"] >= 3 and truth["dose_events"]["scan"] >= 30
    assert truth["dose_events"]["tableau"] >= 2


@pytest.mark.parametrize("which", ["run", "run_other"])
def test_both_lamellae_end_in_an_atomic_image_the_judge_passes(which, request) -> None:
    # The whole trial with the truth operator, the trial's own `height` and `image-field`: on
    # each lamella the stack passes the judge, for a physical reason: the zone, the tune and
    # the focus are the ones the steps found.
    done, _, said = request.getfixturevalue(which)
    assert done.ok, (done.stopped_at, [s for s in done.steps if s["status"] != "ok"])
    judged = _image_row(done)
    assert judged["pass"] is True
    assert max(judged["stretch"]) <= 1.2 and judged["lattice_nm"] == pytest.approx([0.39, 0.39], abs=0.01)
    assert all(v == 100 for v in judged["orders"].values())
    assert any(line.startswith("image-field: ok") for line in said)
    assert abs(done.truth["height_error_nm"]) < 685.0 and done.truth["off_zone_total_deg"] < 0.6


def test_the_trial_passes_on_lamellae_shaped_by_the_fib_process(tmp_path) -> None:
    """The lamellae with their shapes from the scene's FIB process (``LamellaSpec.geometry``,
    DESIGN §3.38): walls along the ion beam, the bottom edge worn back, the unthinned
    end at the post. On the trial's levels the whole trial still ends in an image the judge
    passes, on lamella 1.

    The tableau's noise is pinned to a draw on which the tune converges (probetune's base seed 2):
    this test is about the lamellae's shapes. On base 1 this world's tune ends with B2 and A2
    near 44 and 41 nm and the judge stops the trial, as one noise draw in a few does on any
    lamella (the spread, ``test_the_steps_changed_one_world``; DESIGN §3.35)."""
    config = load_config(TRIAL)
    lamella = config.backend.lamella.model_copy(update={"geometry": "scene"})
    tune = config.trial.probetune.model_copy(update={"seed": 2})
    # And the gun pinned too (cold_feg, DESIGN §3.46): its flash and fall move the dose and so
    # the tune's path, which is not what this test is about.
    models = {**config.backend.models, "cold_feg": False}
    config = config.model_copy(
        update={
            "backend": config.backend.model_copy(update={"lamella": lamella, "models": models}),
            "trial": config.trial.model_copy(update={"probetune": tune}),
        }
    )
    done = rehearse(config, tmp_path / "session", say=lambda _: None, lamella=1)
    assert done.ok, (done.stopped_at, [s for s in done.steps if s["status"] != "ok"])
    judged = _image_row(done)
    assert judged["pass"] is True and judged["lattice_nm"] == pytest.approx([0.39, 0.39], abs=0.01)
    # zonewalk's map and the truth part by 0.47-0.72 deg on this lamella across the draws and
    # the clocks seen (base 2 and 3, with and without the action times of DESIGN §3.43).
    assert done.truth["off_zone_total_deg"] < 0.8


def test_each_tool_s_own_record_says_it_ran_on_the_twin(run) -> None:
    _, session, _ = run
    for tool in ("stemnav", "stemfocus", "zonewalk", "probetune"):
        records = sorted((session / ".autoacem" / "tools" / tool).rglob("*.jsonl"))
        records = [r for r in records if "runs" in r.parts]
        assert records, tool
        assert any('"twin"' in r.read_text(encoding="utf-8") for r in records), tool
    # And nothing was left where the rehearsal was started from.
    assert sorted(p.name for p in (session / ".autoacem").iterdir()) >= ["journal", "tools", "trials"]


# -- the tools, one at a time ---------------------------------------------------------------------


def _base(tmp_path: Path, tool: str) -> list[str]:
    return ["--backend", "sim", "--state-dir", str(tmp_path / tool)]


def _on(place: str):
    twin = trial_twin()
    centre(twin, *mid(twin._sample.lamella_parts()[0][place]))
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    return twin, twin_tools.caller(twin)


def test_the_names_this_rests_on_are_still_in_each_tool() -> None:
    assert set(twin_tools._DOORS) == {"stemnav", "stemfocus", "zonewalk", "probetune"}
    for tool, (name, _) in twin_tools._DOORS.items():
        assert hasattr(importlib.import_module(f"{tool}.cli"), name), (tool, name)


def test_a_tool_s_simulator_is_back_in_its_place_after_a_call(tmp_path) -> None:
    import stemnav.cli

    kept = stemnav.cli.SimColumn
    _, call = _on("window")
    assert call("stemnav", ["status", *_base(tmp_path, "stemnav"), "--json"]).status == "ready"
    assert stemnav.cli.SimColumn is kept
    with pytest.raises(ToolRefused, match="on the twin only"):
        twin_tools.caller(object())("stemnav", ["status"])  # type: ignore[arg-type]
    assert stemnav.cli.SimColumn is kept


def test_stemnav_brings_a_point_of_its_frame_to_the_centre(tmp_path) -> None:
    twin, call = _on("window")
    base = _base(tmp_path, "stemnav")
    frame = call("stemnav", ["frame", *base, "--fov-nm", "11000", "--json"])
    assert frame.done and frame.result["stands"]["frames"] == 1
    before = twin.stage_pose()
    moved = call("stemnav", ["goto", *base, "--ref", frame.result["reference"], "--nm", "1500", "800", "--json"])
    assert moved.done and moved.result["arrived"]
    after = twin.stage_pose()
    # The stage's own map is 18 degrees from the column's, which is the tool's profile: it
    # gets there by registering each move, in a move or two more.
    assert (after.x_m - before.x_m) * 1e9 == pytest.approx(1500.0, abs=60.0)
    assert (after.y_m - before.y_m) * 1e9 == pytest.approx(800.0, abs=60.0)


def test_stemfocus_finds_near_focus_on_the_cap_from_a_micrometre_off(tmp_path) -> None:
    twin, call = _on("cap")
    assert twin._probe_defocus_m() == pytest.approx(1.37e-6, rel=0.01)
    done = call("stemfocus", ["focus", *_base(tmp_path, "stemfocus"), "--from", "coarse", "--json"])
    assert done.done and done.result["near_focus"] and done.result["backend"] == "twin"
    assert abs(twin._probe_defocus_m()) < 40e-9


def test_a_tableau_reads_the_twin_s_focus_and_cannot_be_read_on_crystal(tmp_path) -> None:
    base = _base(tmp_path, "probetune")
    twin, call = _on("cap")
    twin.set_field_of_view(2.470439e-7)
    twin.set_defocus(100e-9)  # 137 nm at the probe, and the reload's C1 of 14 nm
    seen = call("probetune", ["measure", "c1a1", *base])
    assert seen.done
    assert seen.result["state"]["C1"][0] == pytest.approx(137e-9 + 14e-9, abs=8e-9)
    # The same call with the field on the crystal window: nothing amorphous to read.
    centre(twin, *mid(twin._sample.lamella_parts()[0]["window"]))
    blind = call("probetune", ["measure", "c1a1", *base])
    assert not blind.done and "Image contrast too low" in blind.reason


def _two_tableaus(tmp_path: Path) -> list[dict]:
    """Two C1A1 tableaus on the cap of a fresh twin of the trial's world, each its own call
    with the ``--seed 1`` the trial's config passes."""
    twin, call = _on("cap")
    twin.set_field_of_view(2.470439e-7)
    base = [*_base(tmp_path, "probetune"), "--seed", "1"]
    reads = [call("probetune", ["measure", "c1a1", *base]) for _ in range(2)]
    assert all(r.done for r in reads), [r.reason for r in reads]
    return [r.result["state"] for r in reads]


def test_two_tableaus_differ_and_the_same_world_run_again_repeats_them(tmp_path) -> None:
    """Each opening of probetune on the twin draws its noise's seed from the world, the tool and
    how many times it was opened (``twin_tools._opening_seed``). With the config's seed passed
    through, every call drew the same noise and measuring twice earned nothing."""
    first = _two_tableaus(tmp_path / "a")
    assert first[0] != first[1]
    # The same probe read twice: they differ by the tableau's noise, not by a change.
    assert first[0]["C1"][0] == pytest.approx(first[1]["C1"][0], abs=5e-9)
    assert _two_tableaus(tmp_path / "b") == first


def test_a_tableau_is_cleaner_at_more_current_by_the_square_root(tmp_path) -> None:
    """A tableau's noise is photon noise (DESIGN §3.47): the same draw, on two fresh twins of one
    world, errs by 1/sqrt(current). Hence the method: the spot fixed, the probe tuned at gun lens
    1, the gun lens raised to lower the current for imaging."""
    errs, currents = {}, {}
    for lens in (1.0, 4.0):
        twin, call = _on("cap")
        twin.set_field_of_view(2.470439e-7)
        twin.set_control_value("gun_lens", lens)
        truth = twin_tools._probe_truth(twin)["C1"].real
        base = [*_base(tmp_path / f"gl{lens:g}", "probetune"), "--seed", "1"]
        seen = call("probetune", ["measure", "c1a1", *base])
        assert seen.done, seen.reason
        errs[lens] = seen.result["state"]["C1"][0] - truth
        currents[lens] = twin.current_probe_current()
    assert currents[1.0] / currents[4.0] == pytest.approx(136.14 / 36.1, rel=1e-3)  # the table
    assert errs[1.0] != 0.0
    assert errs[4.0] / errs[1.0] == pytest.approx(math.sqrt(currents[1.0] / currents[4.0]), rel=1e-6)


def test_the_tableau_s_noise_scale_follows_the_current() -> None:
    twin = trial_twin()
    assert twin_tools.tableau_noise_scale(twin) == pytest.approx(1.0)  # the preset, 87.5 pA
    twin.set_aperture("C2", "50")
    assert twin_tools.tableau_noise_scale(twin) == pytest.approx(70 / 50)
    twin.set_aperture("C2", "70")
    twin.set_gun_lens(1.0)
    assert twin_tools.tableau_noise_scale(twin) < 0.85


def test_a_tableau_books_its_beam_time_on_its_field_as_a_scan_would(tmp_path, monkeypatch) -> None:
    """The probe is on the field for the whole call (19 s for a C1A1): the twin's probe current
    for that time over the field, at the place and size a scan of the field is booked."""
    from autoacem.adapters.twin import TwinMicroscope
    from autoacem.instrument.types import ScanSettings
    from probetune.backends.sim import Scenario

    twin, call = _on("cap")
    twin.set_field_of_view(2.470439e-7)
    before = twin.dose_account()
    assert call("probetune", ["measure", "c1a1", *_base(tmp_path, "probetune")]).done
    (tableau,) = twin.dose_account()[len(before) :]
    seconds = Scenario.load("sim_acem_reload").c1a1_s
    assert tableau.kind == "tableau" and seconds == pytest.approx(19.0)
    assert tableau.electrons == pytest.approx(twin.current_probe_current() * seconds / 1.602176634e-19)
    had = sum(e.e_per_a2 for e in before if e.covers(tableau.x_m, tableau.y_m))
    assert twin.dose_at(tableau.x_m, tableau.y_m) == pytest.approx(had + tableau.e_per_a2)
    assert tableau.e_per_a2 > 1000.0  # 87.5 pA for 19 s over 247 nm
    twin.set_screen_inserted(False)
    twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    scan = twin.dose_account()[-1]
    assert scan.kind == "scan"
    assert (scan.x_m, scan.y_m, scan.width_m, scan.height_m) == pytest.approx(
        (tableau.x_m, tableau.y_m, tableau.width_m, tableau.height_m)
    )
    # Whether the beam reaches the specimen is the twin's "tableau" row: where it says no, the
    # corrector cannot read a picture and nothing is booked.
    asked: list[str] = []

    def no_beam(self: TwinMicroscope, kind: str) -> bool:
        asked.append(kind)
        return False

    monkeypatch.setattr(TwinMicroscope, "_beam_reaches_specimen", no_beam)
    held = len(twin.dose_account())
    blind = call("probetune", ["measure", "c1a1", *_base(tmp_path, "probetune")])
    assert not blind.done and "Image contrast too low" in blind.reason
    assert asked == ["tableau"] and len(twin.dose_account()) == held


def test_a_zone_look_on_the_cap_finds_no_crystal(tmp_path) -> None:
    _, call = _on("cap")
    args = [*_base(tmp_path, "zonewalk"), "--current-pa", "87.5", "--budget", "1e9", "--json"]
    look = call("zonewalk", ["look", *args])
    assert look.done and look.result["look"]["verdict"] == "plain_disc"
    tilt = call("zonewalk", ["tilt", *args])
    assert not tilt.done


def test_a_rehearsal_is_for_the_twin_and_a_lamella(tmp_path) -> None:
    config = load_config(TRIAL)
    column = SiteConfig.model_validate(
        {**config.model_dump(mode="json"), "backend": {"kind": "autoscript", "host": "127.0.0.1"}}
    )
    with pytest.raises(RehearsalRefused, match="on the twin only"):
        rehearse(column, tmp_path / "a")
    bare = config.model_copy(update={"backend": config.backend.model_copy(update={"lamella": None})})
    with pytest.raises(RehearsalRefused, match="no lamella"):
        rehearse(bare, tmp_path / "b")


def test_in_the_column_s_weather_the_trial_still_ends_in_an_image_the_judge_passes(tmp_path) -> None:
    """The weather (DESIGN §3.36) moves the probe, the focus and the specimen under every step, on
    a clock that charges what the column spends. On lamella 1, 179 um from beta's axis, the trial
    still passes, and its stack drifts under a nanometre.

    Lamella 0, 608 um from beta's axis, is not held here: in the weather its tilt walk ends 0.55
    to 2.1 um off in height, or loses the field, depending on the drift (§3.36)."""
    # The trial's world carries the weather by default: no overlay.
    done = rehearse(load_config(TRIAL), tmp_path / "session", lamella=1)
    assert done.ok, (done.stopped_at, [s for s in done.steps if s["status"] != "ok"])
    image = _image_row(done)
    assert image["pass"] and 0.0 < image["drift_nm"] < 2.0
    tuned = [s for s in done.steps if s["step"] in ("tune-probe", "image-field")]
    assert all(s["weather_nm"]["A1"] for s in tuned)
    assert done.truth["weather_nm"]["A1"]
