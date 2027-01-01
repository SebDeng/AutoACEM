"""``autoacem trial``'s image chain and height (DESIGN §3.34).

Level 1: the plan's logic on a scripted column, and the measures checked against the reference
scripts in ``tests/reference`` (``fast_image.py``, ``roundness.py``, ``align_stack.py``,
``fft_resolution.py``, ``euc_pair.py``) on the same inputs, so they cannot drift apart. Level 2:
each step on the twin, which has no lattice at 3 Mx and no eucentric shift, so there the steps
take their stop paths, through the door and the step log.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from autoacem.config import SiteConfig, TrialImageConfig, create_microscope
from autoacem.instrument.microscope import OpticalMode
from autoacem.plans.messages import (
    Acquire,
    Blank,
    Compute,
    Intent,
    Read,
    ReadBlanker,
    ReadTem,
    Set,
)
from autoacem.plans.testing import run_scripted
from autoacem.session import Session
from autoacem.tem.runner import TemSession
from autoacem.trial import cli, height
from autoacem.trial.image import judge as judge_mod
from autoacem.trial.image import scores, search

REFERENCE = Path(__file__).resolve().parent / "reference"
SRC = ["user:test, the image chain and the height"]


def _load(name: str, path: Path):
    """A reference script as a module; nothing in it runs at import."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def originals():
    """The reference scripts: roundness, fast_image, align_stack, euc_pair. Nothing is left in
    ``sys.modules`` for other tests to find."""
    names = ("roundness", "fast_image", "align_stack", "euc_pair")
    try:
        return types.SimpleNamespace(
            **{name: _load(name, REFERENCE / f"{name}.py") for name in names}
        )
    finally:
        for name in names:
            sys.modules.pop(name, None)


# -- a lattice to judge --------------------------------------------------------------------------


def _lattice(n=512, px=0.0362, a=0.3905, sigma=0.045, shift=(0.0, 0.0), seed=0, stretch=1.0):
    """A perovskite-like [001] image: bright corner columns, dimmer centre ones, and noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n] * px
    xx, yy = xx + shift[0], yy + shift[1]

    def column(ox: float, oy: float) -> np.ndarray:
        dx = ((xx / a + ox) % 1 - 0.5) * a
        dy = ((yy / a + oy) % 1 - 0.5) * a
        return np.exp(-(dx**2 / stretch**2 + dy**2) / (2 * sigma**2))

    # A field is never a lattice alone: thickness and edges give it features coarser than 1 nm,
    # which the alignment's first step registers by (align_stack.py).
    blobs = sum(
        np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 2.0**2))
        for x0, y0 in ((4.0, 5.0), (12.0, 9.0), (7.0, 15.0), (15.0, 3.0))
    )
    img = (1000 * column(0.5, 0.5) + 450 * column(0.0, 0.0) + 100) * (1 + 0.6 * blobs)
    return rng.poisson(img).astype(np.float32)


@pytest.fixture(scope="module")
def stack_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stack")
    stack = np.stack(
        [_lattice(sigma=0.05, shift=(0.03 * k, 0.01 * k), seed=k) for k in range(5)]
    )
    np.save(folder / "stack.npy", stack)
    (folder / "summary.json").write_text(json.dumps({"px_nm": 0.0362, "best_nm": -231.0}))
    return folder


# -- level 1: the measures are the scripts' --------------------------------------------------


def test_the_column_shape_is_roundness_s(originals) -> None:
    img = _lattice(stretch=1.25)
    mine, theirs = scores.column_shape(img, 0.0362), originals.roundness.column_shape(img, 0.0362)
    for key in ("stretch", "axis_deg", "d_nm"):
        assert mine[key] == pytest.approx(theirs[key], rel=1e-12)
    assert mine["stretch"][0] > 1.15  # it sees the stretch it was given


def test_the_alignment_is_align_stack_s(originals, stack_folder) -> None:
    stack = np.load(stack_folder / "stack.npy")
    mine, shifts = judge_mod.align(stack, 2, 0.0362)
    theirs, their_shifts = originals.align_stack.align(stack, 2, 0.0362)
    assert shifts == their_shifts
    np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("optics", [None, (60.0, 21.43)], ids=["no cutoff", "60 kV cutoff"])
def test_fft_resolution_gives_what_the_script_printed(stack_folder, tmp_path, optics) -> None:
    mean = judge_mod.align(np.load(stack_folder / "stack.npy"), 2, 0.0362)[0]
    np.save(tmp_path / "mean.npy", mean)
    a = float(np.max(scores.column_shape(mean, 0.0362)["d_nm"]))
    args = [] if optics is None else ["--kv", f"{optics[0]:g}", "--alpha-mrad", f"{optics[1]:g}"]
    printed = subprocess.run(
        [sys.executable, str(REFERENCE / "fft_resolution.py"), str(tmp_path / "mean.npy"),
         "--px-nm", "0.0362", "--a-nm", f"{a:.4f}", "--snr", "5", *args],
        capture_output=True, text=True, check=True, cwd=REFERENCE,
    ).stdout
    kv, alpha = (None, None) if optics is None else optics
    fft = judge_mod.fft_resolution(mean, 0.0362, float(f"{a:.4f}"), kv=kv, alpha_mrad=alpha)
    # The printout, read back, against the numbers.
    import re

    bins = [(float(lo), float(hi), int(n), int(p5)) for lo, hi, n, p5 in
            re.findall(r"^\s*(\d+)-(\d+)\s+(\d+)\s+(\d+)%\s+\d+%", printed, flags=re.MULTILINE)]
    assert [(round(lo), round(hi), n) for lo, hi, n, _, _ in fft["bins"]] == [
        (lo, hi, n) for lo, hi, n, _ in bins
    ]
    orders = {"a": a, "a/rt2": a / 2**0.5, "a/2": a / 2, "a/(2rt2)": a / (2 * 2**0.5)}
    table = {}
    for name, d in orders.items():
        hit = [b for b in bins if b[0] - 2 <= d * 1000 <= b[1] + 2]
        table[name] = hit[0][3] if hit else None
    assert judge_mod.order_table(fft, a) == table
    finest = re.search(r"finest single Friedel pair.*?: ([\d.]+) pm.*?(\d+) of (\d+) pairs", printed)
    assert float(f"{fft['finest']['d_pm']:.1f}") == float(finest.group(1))
    assert [fft["passed"], len(fft["pairs"])] == [int(finest.group(2)), int(finest.group(3))]
    consistent = re.search(r"consistent FFT resolution.*?: (\d+) pm", printed)
    assert int(f"{fft['consistent_pm']:.0f}") == int(consistent.group(1))
    backed = re.search(r"finest spacing its family backs.*?: ([\d.]+) pm.*?(\d+) of (\d+) family", printed)
    assert float(f"{fft['backed']['pair']['d_pm']:.1f}") == float(backed.group(1))
    assert [fft["backed"]["passing"], fft["backed"]["family"]] == [
        int(backed.group(2)), int(backed.group(3))
    ]
    cutoff = re.search(r"aperture cutoff.*?: ([\d.]+) pm; past it (\d+) of (\d+) pairs pass", printed)
    if optics is None:
        assert cutoff is None and fft["cutoff_pm"] is None and fft["past_cutoff"] is None
    else:
        assert float(f"{fft['cutoff_pm']:.1f}") == float(cutoff.group(1))
        assert fft["past_cutoff"] == [int(cutoff.group(2)), int(cutoff.group(3))]


def _through_aperture(kv: float, alpha_mrad: float, plant=(), n=512, px=0.0362, a=0.392, seed=0):
    """Sr and Ti-O columns imaged through an ideal round aperture (its incoherent transfer), with
    lattice spots planted past the cutoff, and white noise."""
    theta = np.radians(25.0)
    g1 = np.array([np.cos(theta), np.sin(theta)]) / a
    g2 = np.array([-np.sin(theta), np.cos(theta)]) / a
    yy, xx = np.mgrid[:n, :n] * px
    u, v = xx * g1[0] + yy * g1[1], xx * g2[0] + yy * g2[1]

    def columns(u0: float, v0: float, height: float) -> np.ndarray:
        du, dv = (u - u0) - np.round(u - u0), (v - v0) - np.round(v - v0)
        return height * np.exp(-(du**2 + dv**2) * a**2 / (2 * 0.03**2))

    q = np.hypot(np.fft.fftfreq(n, px)[:, None], np.fft.fftfreq(n, px)[None, :])
    s = np.minimum(q * judge_mod.aperture_cutoff_pm(kv, alpha_mrad) / 1000, 1.0)
    otf = (2 / np.pi) * (np.arccos(s) - s * np.sqrt(1 - s**2))
    img = np.fft.ifft2(np.fft.fft2(columns(0, 0, 1.0) + columns(0.5, 0.5, 0.6)) * otf).real
    for h, k in plant:
        g = h * g1 + k * g2
        img = img + 0.01 * np.cos(2 * np.pi * (g[0] * xx + g[1] * yy))
    return img + np.random.default_rng(seed).normal(0, 0.03, img.shape)


def test_a_lone_pair_past_the_cutoff_is_not_the_finest_spacing() -> None:
    """A single pair passes by chance now and then; its family and the cutoff say so."""
    img = _through_aperture(60.0, 21.43, plant=[(4, 1)])  # (4, 1): 95 pm, past 113.5 pm
    free = judge_mod.fft_resolution(img, 0.0362, 0.392)
    assert free["finest"]["d_pm"] < 113.5 <= free["backed"]["pair"]["d_pm"]
    bound = judge_mod.fft_resolution(img, 0.0362, 0.392, kv=60.0, alpha_mrad=21.43)
    assert bound["cutoff_pm"] == pytest.approx(113.5, abs=0.1)
    assert bound["past_cutoff"][0] >= 1
    assert bound["backed"]["pair"]["d_pm"] >= 113.5 and bound["consistent_pm"] >= 113.5
    # A periodic artefact with the lattice's own symmetry fools the family; only the optics don't.
    family = _through_aperture(60.0, 21.43, plant=[(4, 1), (1, 4), (4, -1), (1, -4)])
    assert judge_mod.fft_resolution(family, 0.0362, 0.392)["backed"]["pair"]["d_pm"] < 100
    with_optics = judge_mod.fft_resolution(family, 0.0362, 0.392, kv=60.0, alpha_mrad=21.43)
    assert with_optics["backed"]["pair"]["d_pm"] >= 113.5
    with pytest.raises(ValueError, match="together"):
        judge_mod.fft_resolution(img, 0.0362, 0.392, kv=60.0)


def test_the_cutoff_needs_both_numbers() -> None:
    assert TrialImageConfig(kv=80.0, alpha_mrad=21.43).kv == 80.0
    with pytest.raises(ValueError, match="together"):
        TrialImageConfig(kv=80.0)


def test_the_judge_passes_a_round_lattice_and_never_overwrites(stack_folder) -> None:
    v = judge_mod.judge(stack_folder)
    assert v["pass"] is True and max(v["stretch"]) <= 1.2
    assert set(v["orders_pct_at_snr5"]) == {"a", "a/rt2", "a/2", "a/(2rt2)"}
    assert (stack_folder / "mean.png").read_bytes()[:4] == b"\x89PNG"
    assert json.loads((stack_folder / "mean.json").read_text())["defocus_nm"] == -231.0
    judge_mod.judge(stack_folder)
    assert len(list(stack_folder.glob("judge_again_*.json"))) == 1
    assert json.loads((stack_folder / "judge.json").read_text())["pass"] is True


def test_the_search_rules_are_fast_image_s(originals) -> None:
    fi = originals.fast_image
    assert search.search_offsets(30, 100) == fi.search_offsets(30, 100)
    for s in ([30.0], [15, 18, 200], [15, 18, 100], [50.0]):
        assert search.found_lattice(list(s)) == fi.found_lattice(list(s))
    rows = [{"defocus_nm": f, "hi": h, "stretch": st} for f, h, st in
            [(-4, 100, 1.4), (-2, 900, 1.1), (0, 1000, 1.3), (2, 300, None)]]
    assert search.needs_more(rows) == fi.needs_more(rows)
    assert search.high_orders_stand_out(rows) == fi.high_orders_stand_out(rows)
    assert search.pick_focus(rows, 0.4) == fi.pick_focus(rows, 0.4)


# -- level 1: the plan on a scripted column ---------------------------------------------------


class _Frame:
    def __init__(self, f: float) -> None:
        self.data = np.full((4, 4), f)


def _column(low, hi, stretch, start_nm=-100.0):
    """A scripted column: the defocus it holds, and scores that depend only on it."""
    state = {"defocus": start_nm * 1e-9, "sets": []}

    def respond(msg):
        if isinstance(msg, ReadTem):
            return "stem"
        if isinstance(msg, ReadBlanker):
            return True
        if isinstance(msg, Read):
            return state["defocus"]
        if isinstance(msg, Set):
            if msg.axis.kind == "defocus":
                state["defocus"] = msg.value
                state["sets"].append(round(msg.value * 1e9, 1))
            return None
        if isinstance(msg, Acquire):
            return [_Frame(state["defocus"] * 1e9)]
        if isinstance(msg, Compute):
            f = float(msg.args[0][0, 0])
            if msg.label == "lattice score":
                return low(f)
            if msg.label == "high orders":
                return hi(f)
            s = stretch(f)
            return s if isinstance(s, str) else {
                "stretch": [s, s], "axis_deg": [0.0, 0.0], "d_nm": [0.39, 0.276]
            }
        return None

    return state, respond


def _low(peak):
    return lambda f: 20000.0 if abs(f - peak) < 20 else 200.0 if abs(f - peak) < 60 else 15.0


def _hi(peak, top=5000.0):
    return lambda f: 30.0 + top * float(np.exp(-0.5 * ((f - peak) / 4.0) ** 2))


def test_the_plan_finds_the_focus_and_stacks_at_the_roundest(tmp_path, originals) -> None:
    cfg = TrialImageConfig()
    state, respond = _column(_low(-231), _hi(-229), lambda f: 1.0 + abs(f + 227) / 10)
    _, plan = search.image_plan(cfg, tmp_path, (("user", "test"),), clock=lambda: 0.0)
    msgs, done = run_scripted(plan, respond)
    assert done.found and done.believed and done.peak_nm == pytest.approx(-229, abs=2)
    # The roundest of the 2 nm frames, the stretch's minimum at -227 nm lying between two.
    assert done.chosen == search.pick_focus(done.round_rows, cfg.keep)
    assert done.chosen["defocus_nm"] == pytest.approx(-227, abs=1.01)
    assert state["sets"][-1] == done.chosen["defocus_nm"]  # the stack's focus is kept
    stacks = [m for m in msgs if isinstance(m, Acquire) and m.purpose == "series"]
    assert len(stacks) == cfg.stack_frames
    assert np.load(tmp_path / "stack.npy").shape[0] == cfg.stack_frames
    assert all(m.bound.lo == pytest.approx(-500e-9) and m.bound.hi == pytest.approx(500e-9)
               for m in msgs if isinstance(m, Set) and m.axis.kind == "defocus")
    assert [m.what for m in msgs if isinstance(m, Intent)][1:] == ["the columns", "the stack"]
    # The search went outward the way fast_image's LatticeSearch went, frame for frame.
    asked = []
    theirs = originals.fast_image.LatticeSearch(
        lambda f: asked.append(f) or _low(-231)(f), -100.0, limit_nm=500.0
    )
    assert theirs.next_peak() == pytest.approx(next(e["lattice_at_nm"] for e in done.events
                                                     if "lattice_at_nm" in e))
    assert [r["defocus_nm"] for r in done.tried] == asked


def test_a_tail_is_searched_past(tmp_path) -> None:
    # A lattice peak at +20 nm with no high orders (a tail), the true one at -231 nm.
    def low(f):
        return max(_low(-231)(f), _low(20)(f))

    def hi(f):
        return _hi(-229)(f) if f < -150 else 25.0

    _, respond = _column(low, hi, lambda f: 1.1, start_nm=0.0)
    _, plan = search.image_plan(TrialImageConfig(), tmp_path, (("user", "t"),), clock=lambda: 0.0)
    _, done = run_scripted(plan, respond)
    assert done.found and len(done.rejected) == 1 and done.rejected[0]["best_hi"] == 25.0
    assert done.peak_nm == pytest.approx(-229, abs=2)


def test_no_focus_puts_the_objective_back_and_says_so(tmp_path) -> None:
    state, respond = _column(lambda f: 15.0, lambda f: 20.0, lambda f: 1.0, start_nm=-80.0)
    run, plan = search.image_plan(TrialImageConfig(), tmp_path, (("user", "t"),), clock=lambda: 0.0)
    with pytest.raises(search.NoFocus, match="the height is wrong"):
        run_scripted(plan, respond)
    assert state["sets"][-1] == -80.0 and not run.found
    search.write_summary(run, TrialImageConfig())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["found"] is False and len(summary["tried"]) == len(run.tried) > 30


def test_the_plan_blanks_first_and_refuses_outside_stem(tmp_path) -> None:
    _, plan = search.image_plan(TrialImageConfig(), tmp_path, (("user", "t"),))
    assert isinstance(next(plan), Intent)
    assert isinstance(plan.send(None), ReadTem)
    with pytest.raises(Exception, match="not STEM"):
        plan.send("tem")
    _, plan = search.image_plan(TrialImageConfig(), tmp_path, (("user", "t"),))
    next(plan)
    plan.send(None)
    assert isinstance(plan.send("stem"), ReadBlanker)
    assert isinstance(plan.send(False), Blank)


# -- level 1: the height ----------------------------------------------------------------------


def test_the_match_is_euc_pair_s(originals) -> None:
    rng = np.random.default_rng(3)
    a = height.smooth(rng.normal(size=(120, 120)))
    b = np.roll(np.roll(a, -3, 0), 7, 1)
    mine = height.match(a, b, 60, 60, 20, 10)
    assert mine == originals.euc_pair.match(a, b, 60, 60, 20, 10)
    assert mine[0] == pytest.approx(7, abs=0.3) and mine[1] == pytest.approx(-3, abs=0.3)
    np.testing.assert_array_equal(height.smooth(a), originals.euc_pair.smooth(a))


def test_two_pairs_give_the_height_as_euc_pair_did() -> None:
    p0 = {"alpha_deg": 10.0, "z_um": 0.0, "shift_um": [1.389, 0.0]}
    p1 = {"alpha_deg": 10.0, "z_um": -4.0, "shift_um": [0.0, 0.0]}
    out = height.against(p1, p0)
    assert out["um_of_shift_per_um_z"] == pytest.approx(-0.3472, abs=1e-4)
    assert out["eucentric_z_um"] == pytest.approx(-4.0) and out["move_z_um"] == 0.0
    # The shift shrank by 1.042 um going 4 um down, and 0.347 um are left: 1.332 um further down.
    p1 = {"alpha_deg": 10.0, "z_um": -4.0, "shift_um": [0.347, 0.0]}
    assert height.against(p1, p0)["move_z_um"] == pytest.approx(-1.332, abs=0.001)
    still = height.against({"alpha_deg": 10.0, "z_um": -4.0, "shift_um": [1.389, 0.0]}, p0)
    assert np.isnan(still["move_z_um"])  # no shift between heights: no height


# -- level 2: on the twin ---------------------------------------------------------------------


class _KeepOpen(TemSession):
    def close(self) -> None:
        self.door.close()


def _site(tmp_path, *, mode, **trial):
    config = SiteConfig.model_validate(
        {
            "name": "trial-image-test",
            "backend": {"kind": "twin"},
            "tem": {"journal_root": str(tmp_path / "journal")},
            "gui": {"kind": "twin", "step_period_s": 0, "flash_settle_s": 0, "level_period_s": 0},
            "trial": {"flash_settle_s": 0, **trial},
        }
    )
    Session.create(tmp_path / "session", name="t", operator="test", site="test").close()
    mic = create_microscope(config)
    mic.set_optical_mode(mode)
    if mode is OpticalMode.TEM:
        mic.set_screen_inserted(True)
    return config, mic


def _ns(**kw):
    kw.setdefault("src", SRC)
    kw.setdefault("trial", None)
    return argparse.Namespace(**kw)


def _run(config, mic, name, **kw):
    session = _KeepOpen(config, microscope=mic, hard_exit=False)
    return cli.run_step(name, _ns(**kw), config, session=session, sleep=lambda s: None)


def _trial(config, tmp_path, phase):
    args = _ns(number=1, session=str(tmp_path / "session"), driver="pytest", phase=phase)
    assert cli.new_trial(args, config).status == "ok"


def _rows(tmp_path):
    path = tmp_path / "session" / ".autoacem" / "trials" / "trial_1.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _journal(tmp_path):
    out = []
    for path in sorted((tmp_path / "journal").rglob("*.jsonl")):
        out += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [e for e in out if isinstance(e, dict) and "seq" in e]


SMALL = {
    # Small frames over a small field, so each resolves its band as the real ones do.
    "field_nm": 2.3,
    "search_px": 32,
    "px": 64,
    # Offsets 0, +-200, +-400: a hit and its passes stay inside the +-500 nm window.
    "search_step_nm": 200.0,
    "local_reach_nm": 15.0,
    "extend_max": 1,
    "span_nm": 2.0,
    "least_hi": 1e12,
}


def test_image_field_on_the_twin_runs_through_the_driver_and_stops_on_no_focus(tmp_path) -> None:
    config, mic = _site(tmp_path, mode=OpticalMode.STEM, image=SMALL)
    mic.set_defocus(-30e-9)  # the twin starts at 1 um, outside the search's window
    start = mic.get_defocus()
    _trial(config, tmp_path, "image")
    result = _run(config, mic, "image-field")
    assert result.status == "stop" and "NO STACK" in result.lines
    assert mic.get_defocus() == pytest.approx(start)  # put back
    assert mic.is_beam_blanked()
    out = Path(result.out)
    assert out.parent == tmp_path / "session" / ".autoacem" / "trials"
    assert json.loads((out / "summary.json").read_text())["found"] is False
    row = _rows(tmp_path)[-1]
    assert row["step"] == "image" and row["data"]["failed"] is True
    entry = [e for e in _journal(tmp_path) if e.get("tool") == "autoacem trial plan"][-1]
    assert entry["verdict"] == "failed" and entry["out"] == str(out)
    assert [p["what"] for p in entry["steps"]][-1] == "the objective back"


def test_image_field_is_refused_by_the_e_stop(tmp_path) -> None:
    config, mic = _site(tmp_path, mode=OpticalMode.STEM, image=SMALL)
    flag = tmp_path / "STOP"
    flag.write_text("operator", encoding="utf-8")
    config = config.model_copy(update={"tem": config.tem.model_copy(update={"stop_flag": flag})})
    _trial(config, tmp_path, "image")
    before = mic.get_defocus()
    result = _run(config, mic, "image-field")
    assert result.status == "failed" and "E-stop is engaged" in result.reason
    assert mic.get_defocus() == before


def test_height_on_the_twin_moves_as_measure_height_did(tmp_path) -> None:
    # The twin's look does not move with tilt, so the shifts are noise; the moves are the point.
    config, mic = _site(
        tmp_path, mode=OpticalMode.TEM, height={"half_px": 12, "reach_px": 4, "settle_s": 0}
    )
    _trial(config, tmp_path, "lamella")
    z0 = mic.get_stage().z * 1e6
    result = _run(config, mic, "height", cu=200, cv=200)
    assert result.status == "ok" and len(result.pairs) == 3
    p0, p1, p2 = result.pairs
    assert p1.z_um == pytest.approx(round(z0 - 4.0, 3)) and p1.eucentric_z_um is not None
    assert p2.z_um == pytest.approx(p1.z_um + p1.move_z_um, abs=2e-3)
    assert mic.get_stage().alpha == pytest.approx(0.0)
    assert Path(p0.frames[0]).with_name(f"euc_{p0.label}.json").is_file()
    row = _rows(tmp_path)[-1]
    assert row["step"] == "height" and row["data"]["z_um"] == p2.z_um
    dz = [a for e in _journal(tmp_path) for a in [e.get("what", "")] if "stage" in a.lower()]
    assert len(dz) == 4  # down past, up, to the height past it, up


def test_height_with_no_slope_stops_before_any_move(tmp_path, monkeypatch) -> None:
    config, mic = _site(tmp_path, mode=OpticalMode.TEM, height={"settle_s": 0})
    _trial(config, tmp_path, "lamella")
    monkeypatch.setattr(height, "match", lambda *a: (5.0, 0.0, 0.9))  # the same at both heights
    z0 = mic.get_stage().z
    result = _run(config, mic, "height", cu=200, cv=200)
    assert result.status == "stop" and "no slope" in result.reason and len(result.pairs) == 2
    assert (mic.get_stage().z - z0) * 1e6 == pytest.approx(-4.0, abs=1e-6)  # the trial height only
    assert mic.get_stage().alpha == pytest.approx(0.0)


def test_a_pair_that_breaks_off_tilts_back(tmp_path, monkeypatch) -> None:
    config, mic = _site(tmp_path, mode=OpticalMode.TEM, height={"settle_s": 0})
    _trial(config, tmp_path, "lamella")

    def broken(ctx, why):
        raise RuntimeError("the camera went away")

    monkeypatch.setattr(height, "look", broken)
    result = _run(config, mic, "height", cu=200, cv=200)
    assert result.status == "failed" and "the camera went away" in result.reason
    assert result.column_changed == "maybe"
    assert mic.get_stage().alpha == pytest.approx(0.0)


def test_the_command_line_takes_height_and_image_field() -> None:
    from autoacem.cli import _build_parser

    parser = _build_parser()
    args = parser.parse_args(["trial", "height", "515", "520"])
    assert (args.trial_command, args.cu, args.cv) == ("height", 515, 520)
    assert parser.parse_args(["trial", "image-field"]).trial_command == "image-field"


def test_frames_too_coarse_for_their_band_are_refused() -> None:
    TrialImageConfig()  # 512 and 1024 px over 37 nm resolve both bands
    with pytest.raises(ValueError, match="search_px 256"):
        TrialImageConfig(search_px=256)
    with pytest.raises(ValueError, match="px 512"):
        TrialImageConfig(px=512)
