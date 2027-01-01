"""The parabola autofocus on the twin: found, reported with its step, refused.

Twin-only and seeded, at DESIGN section 3.19 table 2's settings: 128 px over a
4 nm field, 100 us dwell, every noise source off so only shot noise remains.
The twin's own optimum is C1 = 0, so "did it work" has a numerical answer.

Cost: one S-matrix (~7 s) shared across the file, then ~5 s per DISTINCT
defocus (the supercell is re-rendered) and ~1 ms per repeat at one that has
already been rendered -- measured on this tree rather than estimated. The
whole file is ~2 minutes, which is what `pytest.mark.slow` is on it for. The composition
test deliberately gives the coarse climb a 4 nm stride rather than its 500 nm
default, because every step of that climb is a fresh render and because the
climb's own capture range on this field is +-8 nm (see that test).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import AUTOFOCUS_DEFAULTS, AutofocusConfig, TwinBackendConfig, TwinNoiseConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.physics.wave.cache import SMatrixCache
from autoacem.plans import GuardFailure
from autoacem.recipes import RECIPES, AutofocusHillClimb, AutofocusParabola
from autoacem.recipes.engine import Engine

FIELD_M = 4e-9
Stack = Callable[..., tuple[TwinMicroscope, DataStore, Engine]]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def kernel(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[SMatrixCache, dict]]:
    cache = SMatrixCache(tmp_path_factory.mktemp("smatrix"))
    stacks: dict[str, Any] = {}
    yield cache, stacks
    cache.clear_memory()
    stacks.clear()


@pytest.fixture
def stack(tmp_path: Path, kernel: tuple[SMatrixCache, dict]) -> Iterator[Stack]:
    shared_cache, shared_stacks = kernel
    built: list[TwinMicroscope] = []

    def build(
        start_defocus_m: float = 0.0, keyed_noise: bool = True
    ) -> tuple[TwinMicroscope, DataStore, Engine]:
        twin = TwinMicroscope(
            TwinBackendConfig(
                physics="wave",
                sample="mos2",
                seed=42,
                supercell=(8, 5),
                vacancy_fraction=0.005,
                ht_v=80e3,
                aperture_rad=30e-3,
                probe_current_a=30e-12,
                camera_length_m=0.140,
                smatrix_interpolation=4,
                noise=TwinNoiseConfig(),
                time_scale=0.0,
                models={"keyed_noise": keyed_noise},
            )
        )
        built.append(twin)
        assert twin._wave is not None
        twin._smatrix_cache = shared_cache
        twin._wave._cache = shared_cache
        twin._wave._stacks = shared_stacks.setdefault("mos2-8x5", twin._wave._stacks)
        twin.set_field_of_view(FIELD_M)
        twin.set_defocus(start_defocus_m)
        store = DataStore(tmp_path / f"run{len(built)}")
        return twin, store, Engine(twin, store, EventBus())

    yield build
    for twin in built:
        twin.close()


def test_the_parabola_finds_the_twins_own_focus_and_keeps_it(stack: Stack) -> None:
    # STARTS AT +1 nm, not the +3 nm this test was drafted with, and the
    # difference is the recipe's capture range rather than a softened test:
    # re-measured on this tree, the nv triple at (1, 3, 5) nm reads 1.576 /
    # 0.739 / 0.156, which is CONVEX -- three points down one flank, no
    # maximum between them -- and `focus_estimate` refuses it. At +2 nm the
    # bracket (0, 2, 4) is a peak but its vertex lands at -4.1 nm, outside
    # its own bracket, and the extrapolation guard refuses that. So a +-2 nm
    # bracket answers from about |C1| <= 1 step, and everything past it is
    # `coarse_first`'s job -- which is what the composition test below runs.
    twin, _store, engine = stack(start_defocus_m=1e-9)
    result = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, step_m=2e-9),
    )
    summary = result.summary
    # ACCURACY against the twin's own zero. Measured: a +-2 nm parabola
    # centred on the answer sits 0.168 nm out (DESIGN section 3.19 table 2's
    # 0.169 nm, re-measured here) and one refinement from 1 nm away lands
    # inside 0.3 nm. The bound is 1.0 nm, 3x the measurement.
    assert abs(summary["defocus_m"]) < 1.0e-9
    # keep_on_success: the found focus survives the engine's restore, and this
    # is the regime that KEEPS -- the ring was declared and agreed.
    assert AutofocusParabola.keep_on_success == frozenset({"defocus_m"})
    assert summary["regime"] == "fine_only"
    assert summary["kept"] is True
    assert summary["kept_reason"].startswith("kept:")
    assert twin.get_defocus() == pytest.approx(summary["defocus_m"], abs=1e-15)
    # The sigma is a PRECISION and is much smaller than the accuracy above.
    # Measured 3.24 pm from this +1 nm start (4-15 pm across the starts in
    # DESIGN section 3.19 table 2); 100 pm is the loose upper bound this
    # asserts -- 31x the measurement here.
    assert 0.0 < summary["sigma_m"] < 100e-12


def test_the_answer_carries_the_step_it_was_measured_at(stack: Stack) -> None:
    answers = {}
    for step in (2e-9, 4e-9):
        _twin, _store, engine = stack(start_defocus_m=0.0)
        summary = engine.run(
            AutofocusParabola(),
            AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, step_m=step, refine=False),
        ).summary
        assert summary["step_m"] == pytest.approx(step)
        assert summary["metric"] == "normalized_variance"
        assert len(summary["probes"]) == 3
        answers[step] = summary["defocus_m"]
    # The reason the field exists: the answer MOVES with the step, measured
    # 75 pm at 100 us (DESIGN section 3.19 table 2) and re-measured 74 pm on this tree
    # at three frames a point (-168 pm at +-2 nm against -94 pm at +-4 nm).
    # A lower bound, so its margin sits BELOW the measurement: 1.48x under.
    assert abs(answers[2e-9] - answers[4e-9]) > 50e-12


def test_three_probes_that_are_not_a_peak_are_refused_and_nothing_is_kept(
    stack: Stack,
) -> None:
    # Centred at +6 nm with a +-2 nm step the three probes are 0.3765,
    # 0.0587 and 0.0301 (DESIGN section 3.19 table 1) -- monotone down the
    # tail, so the parabola through them opens UPWARD and its "vertex" is a
    # minimum. That is not a focus and the run says so.
    twin, _store, engine = stack(start_defocus_m=6e-9)
    with pytest.raises(RecipeError, match="not a peak") as refusal:
        engine.run(
            AutofocusParabola(),
            AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, step_m=2e-9),
        )
    # And it arrived as a GUARD, not as a bare ValueError out of the analysis
    # layer. `focus_estimate` refuses a trough by raising, which the driver
    # hands straight back to the plan; only a `Guard` becomes a latched
    # `GuardFailure`, and only the plan's own message carries the remediation.
    # Both halves are asserted because the analysis layer's sentence and the
    # plan's are different sentences.
    assert isinstance(refusal.value.__cause__, GuardFailure)
    assert "coarse_first=True" in str(refusal.value)
    assert "Nothing was kept." in str(refusal.value)
    # The engine's failure path restored the defocus this run found.
    assert twin.get_defocus() == pytest.approx(6e-9, abs=1e-15)


def test_the_ring_cross_check_can_veto_the_variance_answer(stack: Stack) -> None:
    # Measured on DESIGN section 3.19 table 1's means, the ring's own vertex
    # at a +-2 nm step sits at -0.263 nm against normalized variance's
    # -0.169 nm: they disagree by 94 pm, re-measured 92 pm here (-260 pm
    # against -168 pm). The shipped bound is 0.5 nm -- an upper bound at 5.4x
    # the measurement -- so they agree; a 10 pm bound is one they cannot meet,
    # and the run then fails by name rather than reporting a number one of its
    # two metrics rejects.
    _twin, _store, engine = stack(start_defocus_m=0.0)
    ok = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False),
    ).summary
    assert ok["ring_defocus_m"] is not None
    assert abs(ok["ring_disagreement_m"]) < 0.5e-9

    _twin2, _store2, engine2 = stack(start_defocus_m=0.0)
    with pytest.raises(RecipeError, match="two metrics disagree"):
        engine2.run(
            AutofocusParabola(),
            AutofocusParabola.Params(
                size_px=128,
                dwell_time_s=1e-4,
                refine=False,
                max_ring_disagreement_m=10e-12,
            ),
        )


def test_the_ring_check_is_off_when_no_ring_is_declared(stack: Stack) -> None:
    _twin, _store, engine = stack(start_defocus_m=0.0)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False, ring_g_inv_m=0.0),
    ).summary
    # No ring, no cross-check, and NO silent zero standing in for one.
    assert summary["ring_defocus_m"] is None
    assert summary["ring_disagreement_m"] is None
    # ...so this run MEASURES and does not keep, even here where it started
    # inside the capture range and the answer is right: the recipe cannot tell
    # this bracket from the +25 nm one in the test below, and the rule is the
    # same for both. The column is back at the start, not at the vertex.
    assert summary["regime"] == "fine_only_measure"
    assert summary["kept"] is False
    assert abs(summary["defocus_m"]) < 1.0e-9
    assert _twin.get_defocus() == pytest.approx(0.0, abs=1e-15)
    assert summary["defocus_m"] != pytest.approx(0.0, abs=1e-12)  # it MOVED the answer


def test_a_fine_run_with_no_cross_check_measures_but_does_not_keep(stack: Stack) -> None:
    # THE failure this recipe cannot detect on its own, and what it does about
    # it. A +-2 nm bracket at +25 nm sits on one of normalized variance's far
    # local maxima: the probes read 0.354 / 0.299 / 0.108, which is CONCAVE with its
    # vertex INSIDE its own bracket, so the not-a-peak guard and the
    # extrapolation guard both pass it. The answer is +23.193 nm -- 23
    # nanometres from the twin's own zero -- with a 10.0 pm error bar.
    # Nothing in three points can measure the distance to true focus, so with
    # no second opinion declared the run reports the vertex and gives the
    # column back.
    twin, store, engine = stack(start_defocus_m=25e-9)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False, ring_g_inv_m=0.0),
    ).summary
    assert summary["regime"] == "fine_only_measure"
    assert summary["kept"] is False
    assert "measure-only" in summary["kept_reason"]
    # The vertex is REPORTED and it is nowhere near focus. A lower bound, so
    # its margin sits below the measurement: 20 nm against +23.193 nm.
    assert abs(summary["defocus_m"]) > 20e-9
    assert 0.0 < summary["sigma_m"] < 100e-12  # precision, with no accuracy behind it
    # ...and THIS is the assertion the regime exists for: the column is where
    # the run found it, to the picometre, while `keep_on_success` still names
    # `defocus_m` at the class level.
    assert twin.get_defocus() == pytest.approx(25e-9, abs=1e-15)
    # The witness frame at the vertex is still archived: it is a measurement,
    # and a measurement is data.
    assert len(store.list_keys()) > 0

    # The same bracket with the ring declared is REFUSED -- the cross-check is
    # the only thing that can tell this apart from focus, which is why it is
    # what the keep depends on.
    twin2, _store2, engine2 = stack(start_defocus_m=25e-9)
    with pytest.raises(RecipeError, match="two metrics disagree"):
        engine2.run(
            AutofocusParabola(),
            AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False),
        )
    assert twin2.get_defocus() == pytest.approx(25e-9, abs=1e-15)


def test_a_ring_that_cannot_fit_its_own_probes_is_no_second_opinion(stack: Stack) -> None:
    # Declaring a ring is not the same as getting an answer out of one. At a
    # 1 nm step from +9 nm the ring's three readings have no maximum between
    # them, so `focus_parabola` returns `ring=None` (correctly: that is a fact
    # about the cross-check, not a failure), the disagreement guard has
    # nothing to compare, and a keep keyed on "a ring was declared" would
    # write +8.594 nm -- 8.6 nm from the twin's own zero -- to the column.
    # The keep is keyed on the ring having ANSWERED, so this run measures.
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    twin, _store, engine = stack(start_defocus_m=9e-9, keyed_noise=False)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False, step_m=1e-9),
    ).summary
    assert summary["ring_defocus_m"] is None
    assert summary["ring_disagreement_m"] is None
    assert summary["kept"] is False
    assert summary["regime"] == "fine_only_measure"
    assert "no vertex of its own" in summary["kept_reason"]
    # The column is where the run found it, to the picometre -- the whole
    # point, since the reported vertex is 8.6 nm from focus.
    assert twin.get_defocus() == pytest.approx(9e-9, abs=1e-15)
    assert abs(summary["defocus_m"]) > 8e-9  # lower bound, 1.07x under the +8.594 nm
    # And the tell an operator reads: the sigma is an order of magnitude wider
    # than a real answer's. Measured 167 pm here against 3.24 pm from +1 nm;
    # the bound is 100 pm, 1.67x under this measurement and 30x over that one,
    # which is what makes it a discriminator rather than a threshold.
    assert summary["sigma_m"] > 100e-12


def test_a_ring_this_frame_cannot_see_is_refused_before_any_beam_time(stack: Stack) -> None:
    # A 20 nm field over 128 px samples to a Nyquist of 3.2 1/nm and the {110}
    # g is 6.33. Left to `ring_power` this run
    # dies mid-acquisition with a message about an FFT grid, nine frames in;
    # the recipe knows the field of view before it opens the beam and refuses
    # there, with both remedies in the message.
    twin, store, engine = stack(start_defocus_m=0.0)
    twin.set_field_of_view(20e-9)
    with pytest.raises(RecipeError, match="cannot be seen in this frame") as refusal:
        engine.run(
            AutofocusParabola(),
            AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False),
        )
    # size_px / 2(g + width) = 8.7 nm at 128 px on this ring: the message
    # names the ceiling rather than leaving it to be derived.
    assert "8.7 nm" in str(refusal.value)
    assert "ring_g_inv_m = 0.0" in str(refusal.value)
    # Nothing was acquired: the refusal is a Guard, and it fires before the
    # first Acquire rather than after the ninth. This test renders nothing at
    # all, which is why it is its own test and not a coda to another.
    assert store.list_keys() == []
    assert twin.get_defocus() == pytest.approx(0.0, abs=1e-15)


def test_a_coarse_recovery_without_the_cross_check_is_refused(stack: Stack) -> None:
    # A coarse recovery cannot even be DEMOTED to measure-only, which is why
    # this one is refused outright rather than run: the hill climb commits its
    # own answer to the column before the parabola ever starts, so there is no
    # "report and give it back" available. And the climb is what lands the
    # bracket at +25 nm, where the parabola answers +23.193 nm with a
    # 10.0 pm error bar (the test above measures exactly that bracket).
    # The refusal is at plan time, before it acquires anything.
    twin, store, engine = stack(start_defocus_m=20e-9)
    with pytest.raises(RecipeError, match="a coarse recovery needs the cross-check"):
        engine.run(
            AutofocusParabola(),
            AutofocusParabola.Params(
                size_px=128, dwell_time_s=1e-4, coarse_first=True, ring_g_inv_m=0.0
            ),
        )
    assert store.list_keys() == []
    assert twin.get_defocus() == pytest.approx(20e-9, abs=1e-15)


def test_past_the_capture_range_the_cross_check_is_what_refuses(stack: Stack) -> None:
    # The same +20 nm start with the ring ON, which is the only configuration
    # the recipe now allows. The climb settles at +25 nm (a local maximum of
    # normalized variance: 0.299 there against 0.030 at +8 nm), the parabola
    # finds a perfectly good peak at +23.219 nm, and the RING puts it
    # 1037 pm away -- past the 500 pm bound, so the run refuses instead of
    # keeping a 23 nm error. Measured for THIS configuration (20 nm stride,
    # 5 nm floor).
    twin, _store, engine = stack(start_defocus_m=20e-9)
    with pytest.raises(RecipeError, match="two metrics disagree"):
        engine.run(
            AutofocusParabola(),
            AutofocusParabola.Params(
                size_px=128,
                dwell_time_s=1e-4,
                refine=False,
                coarse_first=True,
                coarse=AutofocusHillClimb.Params(
                    size_px=128,
                    dwell_time_s=1e-4,
                    initial_step_m=20e-9,
                    min_step_m=5e-9,
                    max_iterations=12,
                ),
            ),
        )
    # The engine restored the start: the climb's own commit is undone with it,
    # so a refused recovery leaves the column exactly where it was found.
    assert twin.get_defocus() == pytest.approx(20e-9, abs=1e-15)


def test_the_pre_write_bound_is_anchored_where_the_fine_search_starts(stack: Stack) -> None:
    # Which anchor the bound uses, pinned. `Bound(lo, hi)` is anchored at the
    # FINE search's start; `Bound(max_excursion=...)` would be anchored at the
    # RUN's baseline, because that is where the driver reads it (driver.py's
    # `_baseline`, set by the hill climb's own first Read).
    #
    # Composed from +6 nm with a 3 nm window: under lo/hi the window is
    # [-3, +3] nm around the climb's answer (0 nm) and the +-2 nm probes fit;
    # under max_excursion it would be 3 nm around +6 nm and the FIRST probe,
    # 8 nm away, would be refused. Only the shipped anchoring runs.
    _twin, _store, engine = stack(start_defocus_m=6e-9)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(
            size_px=128,
            dwell_time_s=1e-4,
            refine=False,
            coarse_first=True,
            max_excursion_m=3e-9,
            coarse=AutofocusHillClimb.Params(
                size_px=128,
                dwell_time_s=1e-4,
                initial_step_m=4e-9,
                min_step_m=1e-9,
                max_iterations=12,
            ),
        ),
    ).summary
    assert summary["regime"] == "coarse_then_fine"
    assert abs(summary["defocus_m"]) < 2.0e-9

    # And the window is a real refusal, not decoration: one picometre of it
    # and the first probe is turned away BEFORE the write, with the recipe's
    # own sentence appended to the driver's arithmetic. Nothing is acquired,
    # so this half renders nothing.
    twin2, store2, engine2 = stack(start_defocus_m=0.0)
    with pytest.raises(RecipeError, match="refused before the write") as refusal:
        engine2.run(
            AutofocusParabola(),
            AutofocusParabola.Params(
                size_px=128, dwell_time_s=1e-4, refine=False, max_excursion_m=1e-12
            ),
        )
    assert "A fine focus has no business travelling this far" in str(refusal.value)
    assert store2.list_keys() == []
    assert twin2.get_defocus() == pytest.approx(0.0, abs=1e-15)


def test_one_frame_a_point_has_no_scatter_and_says_so(stack: Stack) -> None:
    # `repeats = 1` is documented three times as "no scatter to measure, so
    # the sigma is NaN, which is the honest answer". This is that path: the
    # vertex is still a number and the error bar is explicitly not one.
    _twin, _store, engine = stack(start_defocus_m=0.0)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(size_px=128, dwell_time_s=1e-4, refine=False, repeats=1),
    ).summary
    assert math.isnan(summary["metric_sigma"])
    assert math.isnan(summary["sigma_m"])
    # NaN is in the ANSWER's error bar and nowhere else: the vertex, the step
    # and the ring's own vertex are all real numbers.
    assert abs(summary["defocus_m"]) < 1.0e-9
    assert summary["step_m"] == pytest.approx(2e-9)
    assert summary["ring_defocus_m"] is not None
    # One frame a point is one third of the frames, and the budget says so.
    assert (
        AutofocusParabola().acquisition_budget(AutofocusParabola.Params(repeats=1, refine=False))
        == 4
    )


def test_the_coarse_climb_composes_in_front_of_it(stack: Stack) -> None:
    # The SAME +6 nm the test above refuses, and here it succeeds: that is
    # the composition claim, made against its own counter-example.
    #
    # Not the +60 nm this test was drafted with. Re-measured on this tree,
    # normalized variance beyond +-8 nm is not a tail a climb can walk down
    # but a field of LOCAL MAXIMA -- 0.030 at 8 nm and 0.026 at 30 nm, but
    # 0.300 at 25 nm, 0.248 at 45-50 nm and 0.228 at 110 nm. A climb dropped
    # at 60 nm converges on one of them: with a 20 nm stride it settled at
    # +50.0 nm and the parabola refused the bracket there, correctly. On this
    # 4 nm field the climb's capture range is the same +-8 nm the metric has,
    # and what composition buys is the 6 nm of it the parabola cannot
    # bracket. Further out than that is a stage or a magnification problem,
    # not a search-parameter problem, and the recipe docstring says so.
    twin, _store, engine = stack(start_defocus_m=6e-9)
    summary = engine.run(
        AutofocusParabola(),
        AutofocusParabola.Params(
            size_px=128,
            dwell_time_s=1e-4,
            coarse_first=True,
            coarse=AutofocusHillClimb.Params(
                size_px=128,
                dwell_time_s=1e-4,
                initial_step_m=4e-9,
                min_step_m=1e-9,
                max_iterations=12,
            ),
        ),
    ).summary
    assert summary["coarse"] is not None
    # Measured: the climb hands over at 0.0 nm and the parabola answers
    # -0.17 nm. 2.0 nm is 2x the 1.0 nm bound above and 12x the measurement.
    assert abs(summary["defocus_m"]) < 2.0e-9
    assert twin.get_defocus() == pytest.approx(summary["defocus_m"], abs=1e-15)
    # A composed run declares NO acquisition budget, because the climb's frame
    # count is not knowable before it runs and the driver's budget is a hard
    # refusal. Uncomposed it is exact.
    assert (
        AutofocusParabola().acquisition_budget(AutofocusParabola.Params(coarse_first=True)) is None
    )
    assert (
        AutofocusParabola().acquisition_budget(AutofocusParabola.Params(repeats=3, refine=True))
        == 19
    )


def test_the_defaults_are_one_table_and_the_table_says_it_is_provisional() -> None:
    assert RECIPES["autofocus_parabola"] is AutofocusParabola
    params = AutofocusParabola.Params()
    assert params.step_m == AUTOFOCUS_DEFAULTS.step_m
    assert params.repeats == AUTOFOCUS_DEFAULTS.repeats
    assert params.ring_g_inv_m == AUTOFOCUS_DEFAULTS.ring_g_inv_m
    assert params.max_ring_disagreement_m == AUTOFOCUS_DEFAULTS.max_ring_disagreement_m
    # The ring is a property of the SAMPLE and the step of the COLUMN, and
    # neither has been measured on this one.
    assert AutofocusConfig().provisional is True
    # ...and `provisional` is a mark on the table, never a run-time parameter.
    assert "provisional" not in AutofocusParabola.Params.model_fields
