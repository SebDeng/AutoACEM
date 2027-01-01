"""What a write does, as measured and measured again.

- The gains come from a response file with one entry per study; the file names the entry in use, and a run may name
  another.
- B4 is never written, and a tune stops for a person when the terms it never writes alone hold the D50 over its goal.
- Couplings (what a write moves elsewhere) are planned with only when a tune asks.
- A C1A1 writes A1 only when it reads A1 at 3 nm or more, first or after a Standard: a small one is not trusted.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from probetune.cli import _parser, _tune_config
from probetune.engine import Elapsed, Emit, Measure, Stats, TuneConfig, Write, WriteResult
from probetune.engine import quick_or_full as tune
from probetune.errors import RunFailed
from probetune.planner import landed, make_plan, step_of
from probetune.profile import Profile, ProfileError, read_response
from probetune.terms import to_state

_SHIPPED = Profile.load("acem_spectra_ultra_300kv")
_PROFILE_TEXT = (
    Path(__file__).parents[1] / "src" / "probetune" / "profiles" / "acem_spectra_ultra_300kv.toml"
).read_text(encoding="utf-8")

_TWO_ENTRIES = """
use = "old"

[[entry]]
id = "old"
source = "a first study"
[entry.gain]
A1 = 1.30
A2 = 1.31
B2 = 1.0
WD = 1.0
C1 = 0.8
C3 = 1.0
S3 = 1.0
A3 = 1.0
D4 = 1.0
B4 = 1.0
A4 = 1.0

[[entry]]
id = "new"
source = "a second study"
[entry.gain]
A1 = 0.99
A2 = 1.25
B2 = 1.23
WD = 0.77
C1 = 0.83
C3 = 1.11
S3 = 0.90
A3 = 0.99
D4 = 1.0
B4 = 0.32
A4 = 1.0
[entry.turn_deg]
WD = 12.7
[[entry.coupling]]
from = "B2"
to = "B4"
matrix = [[42.8, 0.0], [0.0, 42.8]]
z = 20
[[entry.coupling]]
from = "C3"
to = "C1"
matrix = [[6.7e-4]]
[entry.recorded]
anisotropy = { WD = 1.36 }
"""


def _site(tmp_path: Path, response: str = _TWO_ENTRIES) -> Path:
    profile = tmp_path / "column.toml"
    profile.write_text(_PROFILE_TEXT, encoding="utf-8")
    (tmp_path / "acem_spectra_ultra_300kv.response.toml").write_text(response, encoding="utf-8")
    return profile


def _state(**um_or_nm: float) -> dict:
    """A reading: low orders in nm (A1, A2, B2, C1), WD in mrad, high orders in um; unnamed terms small."""
    base = {"A1": 0.3, "A2": 10.0, "B2": 5.0, "C1": 0.2, "WD": 0.1, "C3": 0.1, "S3": 0.05,
            "A3": 0.1, "D4": 0.5, "B4": 1.0, "A4": 1.0}
    base.update(um_or_nm)
    out = {}
    for k, v in base.items():
        scale = 1e-9 if k in ("A1", "A2", "B2", "C1") else 1e-3 if k == "WD" else 1e-6
        out[k] = [v * scale, 0.0]
    return to_state(out)


# --- the response file --------------------------------------------------------------------------


def test_the_shipped_profile_runs_on_the_entry_its_response_file_names() -> None:
    # The first entry stays in the file, for the replays.
    assert _SHIPPED.response == "acem_spectra_ultra_300kv.response.toml#2026-11-07"
    old = Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")
    assert old.gain["A1"] == 1.30 and old.gain["C1"] == 0.8 and old.gain["B2"] == 1.0
    assert not old.turn_deg and not old.coupling


def test_the_shipped_file_holds_both_studies_and_uses_the_second() -> None:
    second = Profile.load("acem_spectra_ultra_300kv", response="2026-11-07")
    assert second.gain["A1"] == pytest.approx(0.99, abs=0.01)
    assert second.gain["B2"] == pytest.approx(1.23, abs=0.01)
    assert second.gain["WD"] == pytest.approx(0.77, abs=0.01) and second.turn_deg["WD"] == pytest.approx(12.7)
    assert second.gain["B4"] == pytest.approx(0.32, abs=0.01)
    assert ("B2", "B4") in second.coupling and ("C3", "C1") in second.coupling
    assert _SHIPPED.response.endswith("#2026-11-07")


def test_a_run_may_name_another_entry_without_editing_the_file(tmp_path: Path) -> None:
    path = _site(tmp_path)
    assert Profile.load(path).gain["A1"] == 1.30
    new = Profile.load(path, response="new")
    assert new.gain["A1"] == 0.99 and new.gain["B4"] == 0.32
    assert new.turn_deg == {"WD": 12.7}
    assert new.coupling[("B2", "B4")] == ((42.8, 0.0), (0.0, 42.8))
    assert new.coupling[("C3", "C1")] == ((6.7e-4,),)
    assert new.response.endswith("#new")
    entry, ids = read_response(tmp_path / "acem_spectra_ultra_300kv.response.toml", "new")
    assert ids == ["old", "new"] and entry.source == "a second study"
    with pytest.raises(ProfileError, match="no entry 'newest'"):
        Profile.load(path, response="newest")


def test_a_profile_takes_its_gains_from_one_place(tmp_path: Path) -> None:
    path = _site(tmp_path)
    path.write_text(_PROFILE_TEXT + "\n[gain]\nA1 = 1.0\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="not both"):
        Profile.load(path)
    with pytest.raises(ProfileError, match="has no \\[response\\] file"):
        Profile.load(_bare(tmp_path), response="new")


def _bare(tmp_path: Path) -> Path:
    head, _, tail = _PROFILE_TEXT.partition("[response]")
    gains = "[gain]\n" + "\n".join(f"{k} = 1.0" for k in ("A1", "A2", "B2", "WD", "C1", "C3", "S3",
                                                          "A3", "D4", "B4", "A4")) + "\n"
    rest = tail.split("\n", 2)[2]  # drop the [response] table's file line
    bare = tmp_path / "bare.toml"
    bare.write_text(head + gains + rest, encoding="utf-8")
    return bare


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ('[[entry.coupling]]\nfrom = "B2"\nto = "B4"\nmatrix = [[1.0]]\n', "2 x 2 matrix"),
        ('[[entry.coupling]]\nfrom = "B2"\nto = "B9"\nmatrix = [[1.0, 0.0], [0.0, 1.0]]\n',
         "writable terms"),
        ("[entry.turn_deg]\nC1 = 3.0\n", "two-component"),
        ("[entry.gian]\nA1 = 1.0\n", "unknown key"),
    ],
)
def test_a_misspelt_or_misshapen_entry_is_refused(tmp_path: Path, change: str, match: str) -> None:
    old = _TWO_ENTRIES.split("[[entry]]\nid = \"new\"")[0]
    path = _site(tmp_path, old + change)
    with pytest.raises(ProfileError, match=match):
        Profile.load(path)


# --- the planner ----------------------------------------------------------------------------------


def test_b4_is_never_written_however_large() -> None:
    assert "B4" in _SHIPPED.planner.never_write and "S3" in _SHIPPED.planner.never_write
    plan = make_plan(_state(B4=20.0, A2=150.0), _SHIPPED, _SHIPPED.sigma(0.7))
    assert "B4" not in [w.term for w in plan.writes]
    assert "A2" in [w.term for w in plan.writes]


def test_a_turned_write_is_sent_turned_back_and_lands_as_planned() -> None:
    p = replace(_SHIPPED, gain={**_SHIPPED.gain, "WD": 0.77}, turn_deg={"WD": 12.7})
    value = np.array([2e-3, -1e-3])
    sent, fraction = step_of("WD", value, p, p.sigma(0.7))
    shrink = fraction * 0.77
    assert np.allclose(landed("WD", sent, p), shrink * value)
    assert not np.allclose(sent / np.linalg.norm(sent), value / np.linalg.norm(value))


def test_couplings_change_nothing_unless_a_tune_asks(tmp_path: Path) -> None:
    coupled = Profile.load(_site(tmp_path), response="new")
    plain = replace(coupled, coupling={})
    state = _state(B2=80.0, A2=150.0, C3=6.0)
    a = make_plan(state, coupled, coupled.sigma(0.7))
    b = make_plan(state, plain, plain.sigma(0.7))
    assert [(w.term, list(w.each)) for w in a.writes] == [(w.term, list(w.each)) for w in b.writes]


def test_with_couplings_a_write_moves_the_terms_it_moves(tmp_path: Path) -> None:
    p = Profile.load(_site(tmp_path), response="new")
    state = _state(B2=80.0, A2=150.0, C3=6.0, C1=0.0)
    plain = make_plan(state, p, p.sigma(0.7))
    coupled = make_plan(state, p, p.sigma(0.7), couplings=True)
    b2 = next(w for w in coupled.writes if w.term == "B2")
    sent = b2.each * b2.pieces
    assert np.allclose(coupled.model["B4"], state["B4"] - 42.8 * sent)
    assert np.allclose(plain.model["B4"], state["B4"])
    # The C3 step's focus change is planned in the same plan: a C1 write that the plain plan has not.
    assert "C3" in [w.term for w in coupled.writes]
    assert "C1" in [w.term for w in coupled.writes] and "C1" not in [w.term for w in plain.writes]


# --- the engine -----------------------------------------------------------------------------------


def _drive(cfg: TuneConfig, profile: Profile, replies: list[tuple[str, dict]]):
    plan = tune(cfg, profile, None)
    queue = iter(replies)
    asked, writes, notes = [], [], []
    answer = None
    while True:
        try:
            intent = plan.send(answer)
        except StopIteration as stop:
            return asked, writes, notes, stop.value
        answer = None
        if isinstance(intent, Measure):
            kind, state = next(queue)
            assert intent.kind == kind, (intent.kind, kind)
            asked.append(kind)
            answer = state
        elif isinstance(intent, Write):
            writes.append((intent.round, intent.term))
            answer = WriteResult(sent=True)
        elif isinstance(intent, Elapsed):
            answer = 0.0
        elif isinstance(intent, Stats):
            answer = {}
        elif isinstance(intent, Emit) and intent.event == "note":
            notes.append(intent.data["text"])


def _c1a1(a1_nm: float, c1_nm: float = 0.5) -> dict:
    return to_state({"A1": [a1_nm * 1e-9, 0.0], "C1": [c1_nm * 1e-9, 0.0]})


def test_a_large_a1_is_corrected_by_c1a1_first_and_a_small_one_is_left_to_the_tableau() -> None:
    cfg = TuneConfig.full(c1a1_first=3, verify_n=0)
    asked, writes, notes, summary = _drive(
        cfg, _SHIPPED, [("C1A1", _c1a1(8.0)), ("C1A1", _c1a1(1.2)), ("Standard", _state())]
    )
    assert asked == ["C1A1", "C1A1", "Standard"]
    assert ("C1", "A1") in writes and not [w for w in writes if w[0] == "C2"]
    assert any("not trusted" in n for n in notes)
    assert summary["reason"].startswith("goal reached")


def test_the_c1a1_after_the_first_standard_writes_nothing_on_a_small_a1() -> None:
    cfg = TuneConfig.full(c1a1_follow=1, verify_n=0)
    asked, writes, _, summary = _drive(
        cfg, _SHIPPED,
        [("Standard", _state(A2=200.0, A1=6.0)), ("C1A1", _c1a1(0.9)), ("Standard", _state())],
    )
    assert asked == ["Standard", "C1A1", "Standard"]
    assert [w for w in writes if w[0] == "R1"] and not [w for w in writes if w[0] == "R1.C1"]
    held = next(r for r in summary["rounds"] if r["round"] == "R1.C1")
    assert "nothing written" in held["held"]


def test_the_c1a1_after_the_first_standard_still_writes_a_large_a1() -> None:
    cfg = TuneConfig.full(c1a1_follow=1, verify_n=0)
    _, writes, _, _ = _drive(
        cfg, _SHIPPED,
        [("Standard", _state(A2=200.0, A1=6.0)), ("C1A1", _c1a1(5.0)), ("Standard", _state())],
    )
    assert ("R1.C1", "A1") in writes


@pytest.mark.parametrize("mode", ["full", "quick"])
def test_a_tune_stops_for_a_person_when_the_unwritten_terms_alone_miss_the_goal(mode: str) -> None:
    cfg = replace(TuneConfig.full() if mode == "full" else TuneConfig.quick(), verify_n=0)
    asked, writes, notes, summary = _drive(cfg, _SHIPPED, [("Standard", _state(B4=45.0))])
    assert asked == ["Standard"] and not writes
    assert "never writes (S3, B4)" in summary["reason"] and "a person decides" in summary["reason"]
    assert any("over target and never written: B4 45.0 um" in n for n in notes)
    assert summary["rounds"][0]["unwritten_d50_pm"] > cfg.goal_pm


def test_couplings_asked_of_an_entry_without_them_stop_the_run_before_anything() -> None:
    first = Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")
    with pytest.raises(RunFailed, match="records none"):
        next(tune(TuneConfig.full(couplings=True), first, None))


def test_the_command_line_carries_the_new_settings() -> None:
    args = _parser().parse_args([
        "tune", "--backend", "sim", "--mode", "full", "--response", "2026-11-07",
        "--c1a1-first", "2", "--c1a1-min-a1-nm", "4", "--couplings",
    ])
    cfg = _tune_config(args)
    assert args.response == "2026-11-07"
    assert (cfg.c1a1_first, cfg.couplings, cfg.c1a1_min_a1_m) == (2, True, pytest.approx(4e-9))
    plain = _tune_config(_parser().parse_args(["tune", "--backend", "sim"]))
    assert (plain.c1a1_first, plain.couplings, plain.c1a1_min_a1_m) == (0, False, 3e-9)
