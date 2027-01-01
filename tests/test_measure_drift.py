"""The drift recipe on the twin: measured, corrected, and refused when it must be.

Twin-only and seeded. The twin knows its own drift, so "did the recipe work"
is a question with a numerical answer here; the bounds are DESIGN §3.17's
measured envelope with at least twice the margin, and each says so.

Cost: fifteen twins over three structures, and 28.8 s on a laptop against this
file's one-minute budget. The twins of one structure share the two caches the
wave kernel derives from it (:data:`SHARED_KERNEL_CACHES`) instead of each
building its own: an unshared twin spends 4.2 s scanning its supercell before
it can hand over a frame and 2 ms on every frame after, so the bill is not the
frames. Four of the fifteen twins pay that 4.2 s — one per structure, plus the
one deliberately unshared below.

What is NOT shared is the column: every test still gets a twin at its
construction defaults, its own clock, its own seeded stream and its own store,
so nothing here depends on what ran before it.
``test_a_shared_stack_is_the_same_frame_as_a_twin_that_built_its_own`` is what
holds that claim up, bit for bit, rather than leaving it to be believed.

The outline test acquires nothing: a dry run has no frames. Every twin is
closed by the fixture, and the shared S-matrices go out of memory with the
module — each is of order a gigabyte while it is resident, and a file that
leaves fifteen of them behind runs the machine out of memory somewhere else
entirely.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    DRIFT_DEFAULTS,
    ContaminationSpec,
    DriftMeasureConfig,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.physics.wave.cache import SMatrixCache
from autoacem.physics.wave.structure import structure_hash
from autoacem.plans.messages import Acquire
from autoacem.recipes import RECIPES, MeasureDrift
from autoacem.recipes.engine import Engine
from autoacem.recipes.measure_drift import _RESIDUAL_WINDOW_EDGE, _residual_is_bounded

DRIFT_M_PER_S = (100e-12, -50e-12)
TRUTH_SPEED_M_PER_S = float(np.hypot(*DRIFT_M_PER_S))
FIELD_M = 4e-9
#: The contaminated fixture and the band that answers on it: keep everything
#: coarser than 6.3 A — 2.0x the lattice, so it genuinely suppresses the comb —
#: and register on the film instead (DESIGN §3.17 row 5).
CONTAMINATION = ContaminationSpec(coverage=0.4, thickness_a=6.0, patch_a=20.0, seed=1)
KEEP_COARSER_THAN_M = 6.3e-10
#: The main case, and the cadence the frame routes are for: 512 px over the 4
#: nm field at 16 us, so the line period is 8.192 ms and one frame is 4.194 s.
#: The two-frame series cannot run here — its pairs walk 514 pm between frames
#: through this field's own 144.3 pm window (154.4 pm is the 128 px cadence's;
#: the shortest period a 512 px frame reports is 294.4 pm) — and that is the
#: same fact from the other side: a long line is what one frame reads its drift
#: from.
HEADLINE = {"size_px": 512, "dwell_time_s": 1.6e-5}
HEADLINE_LINE_PERIOD_S = 1.6e-5 * 512
#: The shipped default run, recorded on the twin the `stack` fixture builds at
#: `probe_current_a = 30e-12`. It is here so that "auto resolves to the
#: two-frame route and a default run is bit-identical" is a test rather than a
#: claim: the velocity, its sigma, the residual, the window, the dose
#: and the sixteen frames' own bytes.
MAIN_DEFAULT_RUN = {
    "vx_m_per_s": 1.0364199063564131e-10,
    "vy_m_per_s": -4.8033721150208086e-11,
    "vx_sigma_m_per_s": 5.98520299353409e-12,
    "vy_sigma_m_per_s": 4.746392533528977e-12,
    "residual_m": 1.611549569169031e-11,
    "period_s": 0.56384,
    "span_s": 8.4576,
    "search_radius_m": 1.544130997914362e-10,
    "shortest_period_m": 3.1512877508456366e-10,
    "dose_e_per_nm2": 30678265.402789544,
}
#: SHA-256 over the sixteen series frames' own bytes, in order, from that same
#: pair of runs. uint16 frames hash exactly, which is what
#: `tests/test_twin_golden.py` already relies on.
MAIN_DEFAULT_FRAMES_SHA256 = "f50d6b98c7e0c330f3674ed1d997a55106526dc389e16730345a7d480f6ec20c"

Stack = Callable[..., tuple[TwinMicroscope, DataStore, Engine]]

#: The two caches the wave kernel DERIVES from a structure, and the only twin
#: internals this file touches. Neither is column state: ``_smatrix_cache``
#: holds the scattering matrix, keyed by structure, grid and energy, and
#: ``_wave._stacks`` holds the whole-supercell signal stack, keyed by optical
#: state and camera length. Both are pure functions of the structure and the
#: optics, so twins built from the SAME structure and config may share them
#: and see the same frames to the last bit — which
#: ``test_a_shared_stack_is_the_same_frame_as_a_twin_that_built_its_own``
#: asserts rather than assumes. Twins of DIFFERENT structures must not share
#: ``_stacks``, because a structure is NOT part of its key, and the failure is
#: silent: forced onto one key, two different samples return byte-identical
#: frames with nothing objecting. So the pool below is keyed on
#: ``structure_hash`` of the crystal the twin actually built — the same
#: identity the S-matrix cache uses on disk — rather than on the arguments
#: that were meant to produce it. The optics `_stacks` also leaves out of its
#: key (energy, aperture, interpolation, the detector roster) are literals in
#: this fixture and cannot vary.
SHARED_KERNEL_CACHES = ("_smatrix_cache", "_wave._stacks")


@pytest.fixture(scope="module")
def smatrix_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One S-matrix cache DIRECTORY for the file — the on-disk tier."""
    return tmp_path_factory.mktemp("smatrix")


@pytest.fixture(scope="module")
def kernel(smatrix_cache: Path) -> Iterator[tuple[SMatrixCache, dict[str, Any]]]:
    """The in-memory tier of both caches, one signal stack per structure.

    Module-scoped because that is the unit the saving is measured over: the
    file builds fifteen twins over three structures and only four of them pay
    the 4.2 s the kernel needs to scan a supercell — one per structure, plus
    the one test that deliberately opts out.

    Released here rather than per twin. Each S-matrix is of order a gigabyte
    while it is resident, and leaving them to the garbage collector once made
    the whole suite fail somewhere else entirely (a Qt survey acquiring zero
    tiles) — the worst kind of test dependency, invisible from either end.
    """
    cache = SMatrixCache(smatrix_cache)
    stacks: dict[str, Any] = {}
    yield cache, stacks
    cache.clear_memory()
    stacks.clear()


@pytest.fixture
def stack(
    tmp_path: Path,
    smatrix_cache: Path,
    kernel: tuple[SMatrixCache, dict[str, Any]],
) -> Iterator[Stack]:
    """A twin at its construction defaults, a store and an engine.

    ``share=False`` opts one twin out of the file's caches so it builds its own
    — 4.2 s, and the only reason to want it is to check that sharing changed
    nothing.
    """
    shared_cache, shared_stacks = kernel
    built: list[TwinMicroscope] = []
    unshared: list[TwinMicroscope] = []

    def build(
        *,
        vacancy_fraction: float = 0.05,
        contamination: ContaminationSpec | None = None,
        drift_m_per_s: tuple[float, float] = DRIFT_M_PER_S,
        flyback_s: float = 0.0,
        settle_m: float = 0.0,
        settle_time_s: float = 1.0,
        share: bool = True,
        action_time: bool = True,
        keyed_noise: bool = True,
        cold_feg: bool = True,
    ) -> tuple[TwinMicroscope, DataStore, Engine]:
        twin = TwinMicroscope(
            TwinBackendConfig(
                physics="wave",
                sample="mos2",
                seed=42,
                supercell=(8, 5),
                vacancy_fraction=vacancy_fraction,
                ht_v=80e3,
                aperture_rad=30e-3,
                probe_current_a=30e-12,
                camera_length_m=0.140,
                smatrix_interpolation=4,
                smatrix_cache_dir=smatrix_cache,
                sample_contamination=contamination,
                clock=TwinClockConfig(acquire_overhead_s=0.4),
                noise=TwinNoiseConfig(
                    drift_velocity_m_per_s=drift_m_per_s,
                    flyback_s=flyback_s,
                    drift_settle_amplitude_m=settle_m,
                    drift_settle_time_s=settle_time_s,
                ),
                time_scale=0.0,
                models={
                    "action_time": action_time, "keyed_noise": keyed_noise, "cold_feg": cold_feg
                },
            )
        )
        built.append(twin)
        if share:
            # The atoms this twin was actually built from, not the arguments
            # that were supposed to produce them. A drift velocity reaches
            # `TwinNoiseConfig` and no cache, so the twins that differ only in
            # it hash the same and share one stack; a sample that differs by an
            # atom cannot, whatever it was asked for.
            assert twin._wave is not None, "these fixtures are all wave-optical"
            key = structure_hash(twin._sample.crystal)
            twin._smatrix_cache = shared_cache
            twin._wave._cache = shared_cache
            twin._wave._stacks = shared_stacks.setdefault(key, twin._wave._stacks)
        else:
            unshared.append(twin)
        twin.set_defocus(0.0)
        twin.set_field_of_view(FIELD_M)
        bus = EventBus()
        store = DataStore(tmp_path / f"run{len(built)}", events=bus)
        return twin, store, Engine(twin, store, bus)

    yield build
    for twin in unshared:
        # Its own gigabyte, and nothing else will ask for it.
        twin._smatrix_cache.clear_memory()
    for twin in built:
        twin.close()


def test_the_recipe_is_registered_and_says_what_it_does_to_the_column() -> None:
    assert RECIPES[MeasureDrift.name] is MeasureDrift
    assert MeasureDrift.category == "tuning"
    assert MeasureDrift.title and MeasureDrift.summary
    # The correction is the result, so it must not be restored away.
    assert MeasureDrift.keep_on_success == frozenset({"beam_shift", "stage"})
    # And the defaults are the one table in config.py, not a second copy.
    defaults = MeasureDrift.Params()
    assert defaults.frames == DRIFT_DEFAULTS.frames
    assert defaults.dwell_time_s == DRIFT_DEFAULTS.dwell_time_s
    assert defaults.correct == "none"  # measuring is safe; correcting is asked for


def test_a_shared_stack_is_the_same_frame_as_a_twin_that_built_its_own(
    stack: Stack,
) -> None:
    """The file's whole cost model, in one assertion.

    Every other test here trusts that a twin handed the file's S-matrix and
    signal stack images the sample exactly as a twin that computed them would.
    That trust is what takes the file from 58.9 s to 28.8 s, so it is checked
    rather than assumed: same structure, same optics, same column state, and
    the two frames must agree to the last bit. They do — both caches are pure
    functions of the structure and the optics, and neither carries a clock, a
    seeded stream or a written axis.

    The unshared twin is the only 4.2 s in this file that buys no measurement,
    and it is the price of the other thirty.
    """
    shared, _store, _engine = stack()
    own, _store_own, _engine_own = stack(share=False)
    settings = ScanSettings(size_px=128, dwell_time_s=1e-5)

    (from_shared,) = shared.acquire_stem_frames(settings, ["HAADF"])
    (from_own,) = own.acquire_stem_frames(settings, ["HAADF"])

    assert np.array_equal(from_shared.data, from_own.data)
    # And the clocks agree too, which is the other half of "at its
    # construction defaults": a shared cache must not carry time with it.
    assert from_shared.metadata.extra["twin_time_s"] == from_own.metadata.extra["twin_time_s"]


def test_a_window_narrower_than_the_cadence_it_admits_is_refused_at_load() -> None:
    """The cadence rule and the window it will be measured through are one config.

    ``alias_fraction`` says how far the sample may move between frames; the
    window says how far the estimator may look. Untied, a site could admit a
    step no window will ever hold — and the failure is silent: the pairs are
    clamped at the window edge and nothing refuses. Both doors validate the
    same rule, because the recipe reads ``Params`` and only the table's
    defaults come from ``DriftMeasureConfig``.

    The shipped pair passes and is the reason the bar is what it is: 0.5 is the
    cadence rule (``a/2``) and 0.49 the widest window ``estimate_shift`` will
    admit, so the window is allowed to fall one step short of the bar and no
    further.
    """
    assert DriftMeasureConfig().alias_fraction == 0.5
    assert MeasureDrift.Params().search_radius_fraction == 0.49

    # A cadence rule looser than any window the estimator will ever allow.
    with pytest.raises(ValidationError, match="no window can hold"):
        DriftMeasureConfig(alias_fraction=0.9)
    with pytest.raises(ValidationError, match="no window can hold"):
        MeasureDrift.Params(alias_fraction=0.9)
    # And a window narrowed under the step the cadence rule still admits.
    with pytest.raises(ValidationError, match="narrower than the step"):
        DriftMeasureConfig(alias_fraction=0.3, search_radius_fraction=0.2)
    with pytest.raises(ValidationError, match="narrower than the step"):
        MeasureDrift.Params(alias_fraction=0.3, search_radius_fraction=0.2)
    # A tighter cadence than the window is safe, and stays allowed.
    assert MeasureDrift.Params(alias_fraction=0.2).alias_fraction == 0.2

    # With a band declared BOTH windows have to hold the step, because which
    # of the two the run takes is decided on the reference frame — the band
    # only earns the landmark window when it is measured to suppress the comb
    # — and no config can know that ratio. Checking only the landmark one let
    # a band of 1.21x the lattice, which suppresses nothing, ride beside a
    # 0.1 window: the run then measured a 158 pm cadence through a 31 pm one
    # and nothing objected until the witness, seventeen acquisitions later.
    with pytest.raises(ValidationError, match="landmark_radius_fraction 0.4 is narrower"):
        MeasureDrift.Params(keep_coarser_than_m=6.3e-10, landmark_radius_fraction=0.4)
    with pytest.raises(ValidationError, match="search_radius_fraction 0.1 is narrower"):
        MeasureDrift.Params(keep_coarser_than_m=3.8e-10, search_radius_fraction=0.1)
    # ...and without a band the landmark field is not in play: nothing reads it.
    assert MeasureDrift.Params(landmark_radius_fraction=0.4).landmark_radius_fraction == 0.4
    # The route row 5 actually drives stays open, both windows and all.
    assert MeasureDrift.Params(
        keep_coarser_than_m=KEEP_COARSER_THAN_M, dwell_time_s=1e-4
    ).landmark_radius_fraction == DRIFT_DEFAULTS.landmark_radius_fraction


def test_a_declared_band_moves_the_cadence_rule_to_the_landmark_window(
    stack: Stack,
) -> None:
    """A suppressing band does not stand the cadence rule down, it moves it.

    A band that suppresses the comb removes the lattice the pairs would wrap
    around, so ``a/2`` stops being the bar — but the window it earns
    (``landmark_radius_fraction``, three lattice constants) is a hard clamp
    just the same, and a sample that outruns it has its pairs pinned at the
    edge with nothing objecting. The rule therefore follows the window that
    will actually be used instead of standing down.

    Measured on row 5's contaminated flake at a 100 us dwell: the window is
    3.0 x 307 pm = 922 pm, and a prior of 1 nm/s moves the sample 2038 pm
    between frames. Refused at the reconnaissance, two frames in.
    """
    flake, _store, engine = stack(vacancy_fraction=0.005, contamination=CONTAMINATION)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "dwell_time_s": 1e-4,
                "method": "two_frame",
                "keep_coarser_than_m": KEEP_COARSER_THAN_M,
                "expected_drift_m_per_s": 1e-9,
                "correct": "beam_shift",
            },
            observe_step=watch,
        )
    message = str(excinfo.value)
    # The landmark window's refusal, and it says which window: not the
    # lattice's sentence, which would send the operator to declare the band
    # they already declared.
    assert "wider than the window this band earns" in message
    assert "modulo the lattice" not in message
    assert len(acquires) == 2
    # And the refusal invariant, on the newest refusal: nothing was written.
    assert flake.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)
    assert flake.get_beam_shift().y == pytest.approx(0.0, abs=1e-15)
    assert flake.get_stage().x == pytest.approx(0.0, abs=1e-15)


def test_the_significance_and_landmark_gates_come_from_the_config_and_reach_the_step(
    stack: Stack,
) -> None:
    """Two algorithm bounds that were step arguments until now, and are config.

    ``alias_fraction`` was already a ``Params`` field, so a site could loosen
    the cadence refusal and could not touch either of these — which is the
    wrong way round, since the significance gate is the one that decides
    whether a correction is written at all. Both are ``DriftMeasureConfig``
    fields now, and this asserts the two halves that matter: the default comes
    from that one table, and a value an operator sets reaches the step rather
    than being shadowed by a literal.

    ``min_significance = 1.0`` is the measured counterfactual of the test
    below — the same fit, the same twin, and y written after all.
    """
    defaults = MeasureDrift.Params()
    assert defaults.min_significance == DRIFT_DEFAULTS.min_significance == 3.0
    assert defaults.landmark_radius_fraction == DRIFT_DEFAULTS.landmark_radius_fraction == 3.0

    # The gate, loosened: y fits -5.62 +- 2.80 pm/s = 2.01 sigma on a truth of
    # zero, so 3.0 holds it (the test below) and 1.0 lets it through.
    # Measured at a current that does not fall (cold_feg off, DESIGN §3.46).
    _twin, _store, engine = stack(drift_m_per_s=(100e-12, 0.0), cold_feg=False)
    loosened = engine.run(
        MeasureDrift(),
        {"correct": "none", "expected_drift_m_per_s": 100e-12, "min_significance": 1.0},
    )
    assert loosened.summary["significant_axes"] == ["x", "y"]

    # The window, narrowed: the same suppressing band as row 5, through two
    # lattice constants instead of the config's three.
    _flake, _store_flake, flake_engine = stack(vacancy_fraction=0.005, contamination=CONTAMINATION)
    banded = flake_engine.run(
        MeasureDrift(),
        {
            "dwell_time_s": 1e-4,
            "method": "two_frame",
            "keep_coarser_than_m": KEEP_COARSER_THAN_M,
            "landmark_radius_fraction": 2.0,
            "correct": "none",
        },
    )
    summary = banded.summary
    assert summary["search_radius_m"] == pytest.approx(2.0 * summary["shortest_period_m"])


def test_a_known_drift_is_measured_within_the_envelope(stack: Stack) -> None:
    """Row 3 of DESIGN §3.17, driven end to end through the engine.

    Measured through this recipe: (+103.6 +- 6.0, -48.0 +- 4.8) pm/s against
    (+100, -50). The bound is 25 pm/s, 6.9x the worst component measured. The
    sigma is the accumulated reading — the only one calibrated on a chain —
    and its bound of 20 pm/s is 3.3x the 6.0 measured.
    """
    _twin, store, engine = stack()
    result = engine.run(MeasureDrift(), {"probe_current_a": 30e-12})

    assert result.succeeded is True
    summary = result.summary
    assert abs(summary["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 25e-12
    assert abs(summary["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 25e-12
    assert 0.0 < summary["vx_sigma_m_per_s"] < 2e-11
    assert "correction" not in summary  # correct="none" writes nothing

    # The ambiguity is reported whether or not the answer needed it, and so is
    # which reading it is: this frame repeats under 3.16 A, measurably.
    assert summary["shortest_period_m"] == pytest.approx(3.16e-10, rel=0.03)
    assert summary["lattice_confirmed"] is True
    assert summary["search_radius_m"] == pytest.approx(0.49 * summary["shortest_period_m"])
    # The series is on disk, one key, every frame of it.
    assert len(store.read_frames(summary["series_key"])) == DRIFT_DEFAULTS.frames
    assert result.data_keys == [summary["series_key"]]
    # 30 pA, 10 us, 128 px over 4 nm: 1.92e6 e/nm2 a frame, 3.07e7 for sixteen.
    assert summary["dose_e_per_nm2"] == pytest.approx(3.07e7, rel=0.02)
    # And every interval the series paid for is in the fit. The points are the
    # reference frame at zero displacement plus its fifteen accumulated pairs,
    # so the fit spans the whole series rather than one frame period short of
    # it — dropping the first pair cost 15 pm/s of accuracy for nothing.
    assert summary["frames"] == DRIFT_DEFAULTS.frames
    assert summary["span_s"] == pytest.approx(
        (DRIFT_DEFAULTS.frames - 1) * summary["period_s"], rel=0.01
    )


def test_the_correction_puts_the_field_back_and_the_engine_leaves_it_there(
    stack: Stack,
) -> None:
    """Measured: 31.3 pm of residual where the field would have walked 1009 pm, 32x.

    The bound is 250 pm, 8.0x the measured residual, and it is asserted beside
    a FLOOR on how far the field would have walked — 700 pm against a measured
    1030 pm of correction — because a test that only checked the residual
    would pass on a twin that never drifted at all. A floor is the one place
    the 2x-margin rule reads the other way: the margin has to sit BELOW the
    measurement, and 700 pm is 1.5x under it.
    """
    twin, _store, engine = stack()
    result = engine.run(
        MeasureDrift(),
        {"correct": "beam_shift", "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S},
    )

    assert result.succeeded is True
    correction = result.summary["correction"]
    assert correction["actuator"] == "beam_shift"
    assert correction["magnitude_m"] > 700e-12
    assert result.summary["residual_shift_m"] < 250e-12
    # The shift is still on the column: the engine keeps what the run earned.
    shift = twin.get_beam_shift()
    assert shift.x == pytest.approx(correction["dx_m"])
    assert shift.y == pytest.approx(correction["dy_m"])
    assert len(result.data_keys) == 2  # the series and the witness


def test_the_stage_takes_the_correction_when_the_deflectors_are_declined(
    stack: Stack,
) -> None:
    """``correct="stage"`` is a threshold of zero — one mechanism, three names.

    The mechanism only: the stage's move takes the column's ~1.75 s (DESIGN §3.43), the field
    drifts on meanwhile, and this recipe does not lead its correction by it, so with the action
    times on the witness lands 144 pm off at its window's edge. They are pinned off here."""
    twin, _store, engine = stack(action_time=False)
    result = engine.run(
        MeasureDrift(),
        {"correct": "stage", "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S},
    )

    correction = result.summary["correction"]
    assert correction["actuator"] == "stage"
    assert twin.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)
    stage = twin.get_stage()
    assert stage.x == pytest.approx(correction["dx_m"])
    assert stage.y == pytest.approx(correction["dy_m"])
    assert result.summary["residual_shift_m"] < 250e-12


def test_a_cadence_that_would_alias_is_refused_before_the_dose_is_spent(
    stack: Stack,
) -> None:
    """The `|v|·T < a/2` rule, on the field where it bites.

    Clean MoS2 at a 100 us dwell: the sample moves 228 pm between frames on a
    field that repeats every 307 pm. The refusal happens after TWO frames, not
    sixteen, and names both fixes.
    """
    _twin, _store, engine = stack(vacancy_fraction=0.0)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "dwell_time_s": 1e-4,
                "method": "two_frame",
                "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S,
            },
            observe_step=watch,
        )
    message = str(excinfo.value)
    assert "modulo the lattice" in message
    assert "Shorten the cadence" in message
    assert "keep_coarser_than_m" in message
    assert len(acquires) == 2  # two frames of reconnaissance, not sixteen


def test_a_band_that_does_not_suppress_the_lattice_buys_no_window(stack: Stack) -> None:
    """The bypass the refusal's own remedy must not open.

    A low-pass merely COARSER than the lattice suppresses nothing — 1.20x
    still passes 0.49 of the first lattice order — and lifting the alias
    refusal for it returns (-53, -17) pm/s on a truth of (+100, -50), which
    is the alias, confidently. So the band is measured against the estimator's
    own bar (1.794x) and this one is refused exactly as no band would be.
    """
    _twin, _store, engine = stack(vacancy_fraction=0.0)
    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "dwell_time_s": 1e-4,
                "method": "two_frame",
                "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S,
                "keep_coarser_than_m": 1.20 * 3.16e-10,
            },
        )
    message = str(excinfo.value)
    assert "modulo the lattice" in message
    # ...and the message is not the no-band one: a caller who declared a band
    # is told what THEIR band did, rather than being sent to declare the band
    # they already declared. Without this the recipe could drop
    # keep_coarser_than_m on the floor and this test would still pass.
    assert "The band declared here" in message
    assert "1.23x that translation and suppresses nothing" in message


def test_a_suppressing_band_registers_on_the_landmark_and_its_fit_is_corrected(
    stack: Stack,
) -> None:
    """Row 5 of DESIGN §3.17, through the recipe: the landmark route, end to end.

    A band 2.05x the lattice really does suppress the comb, and then the
    window is no longer the lattice's to cap: it widens to three lattice
    constants, and through it this recipe measures (+96.1 +- 1.1, -49.7 +-
    0.6) pm/s. Left at 0.49 a, the same suppressing band answers +65.3 pm/s —
    which is why the widening is asserted here and not only the velocity.

    No prior is declared and none is needed: a suppressed lattice is not a
    lattice to wrap around, which is the same reason the cadence check stands
    down here. What is NOT stood down is the significance refusal the next
    test pins — 96.1 against a sigma of 1.1 is 87 sigma, so this fit corrects,
    and 3528 pm of correction over 32.6 s leaves 140 pm of residual against a
    300 pm bound (2.1x), on a walk of 3646 pm. Both halves of that pair
    matter: a rule that refused this run would have closed the landmark route
    it was written to open.
    """
    twin, _store, engine = stack(vacancy_fraction=0.005, contamination=CONTAMINATION)
    result = engine.run(
        MeasureDrift(),
        {
            "dwell_time_s": 1e-4,
            "method": "two_frame",
            "keep_coarser_than_m": KEEP_COARSER_THAN_M,
            "correct": "beam_shift",
        },
    )

    summary = result.summary
    # 25 pm/s, ~8x the measured error of row 5 on either axis.
    assert abs(summary["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 25e-12
    assert abs(summary["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 25e-12
    # The window is the landmark's, not the lattice's: three periods, not half.
    assert summary["search_radius_m"] == pytest.approx(3.0 * summary["shortest_period_m"])
    # And the correction went out: 2000 pm is a FLOOR, 1.8x under the 3528 measured.
    correction = summary["correction"]
    assert correction["actuator"] == "beam_shift"
    assert correction["magnitude_m"] > 2000e-12
    assert summary["residual_shift_m"] < 300e-12  # 2.1x the 140 pm measured
    # The whole correction is on the column, both components of it: a run that
    # reports a correction the column does not hold is wrong, and a nested
    # scope must not revert one component of the pair either.
    assert twin.get_beam_shift().x == pytest.approx(correction["dx_m"])
    assert twin.get_beam_shift().y == pytest.approx(correction["dy_m"])


def test_a_fit_that_cannot_tell_the_drift_from_zero_refuses_to_correct(
    stack: Stack,
) -> None:
    """A band proves the comb is suppressed, never that a landmark survived it.

    Clean MoS2 is a field whose only structure IS the comb, so a band that
    suppresses it leaves nothing to register on — and the band stands the
    cadence rules down, because a suppressed lattice has no vector to wrap
    around. Measured on exactly that input (1.85x band, no prior,
    correct="beam_shift"): the series fits (+16.5 +- 33.3, +1.2 +- 37.3) pm/s
    against a truth of (+100, -50) and, before this refusal existed, applied
    117 pm of correction on a sigma forty times its own velocity with nothing
    anywhere objecting.

    The sigma is the one number that answers, and it answers both readings at
    once — no drift to see, or no landmark to see it with — which is why the
    message names both and sends the operator to measure-only rather than
    guessing between them.
    """
    twin, _store, engine = stack(vacancy_fraction=0.0)
    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "dwell_time_s": 1e-4,
                "method": "two_frame",
                "correct": "beam_shift",
                "keep_coarser_than_m": 1.80 * 3.16e-10,
            },
        )
    message = str(excinfo.value)
    assert "a correction needs a drift the fit can tell from zero" in message
    assert "drifting slower than this cadence resolves" in message  # the first reading
    assert "no landmark to register on" in message  # and the second
    assert "correct='none'" in message  # and the route out of both
    assert twin.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)
    assert twin.get_beam_shift().y == pytest.approx(0.0, abs=1e-15)

    # And the route the message names is open, on this very input: the gate is
    # on the WRITING path only. Without this half, a guard that refused every
    # route would pass the rest of the file — every other measuring test here
    # fits at 17 sigma or better and would never notice.
    measured = engine.run(
        MeasureDrift(),
        {"dwell_time_s": 1e-4, "method": "two_frame", "keep_coarser_than_m": 1.80 * 3.16e-10},
    )
    assert measured.succeeded is True
    assert "correction" not in measured.summary
    assert measured.summary["significant_axes"] == []  # nothing resolved, and it says so
    # ... and this really is the gate's blind zone rather than a lucky pass:
    # both components sit under three times their own error bar.
    assert abs(measured.summary["vx_m_per_s"]) < 3.0 * measured.summary["vx_sigma_m_per_s"]
    assert abs(measured.summary["vy_m_per_s"]) < 3.0 * measured.summary["vy_sigma_m_per_s"]


def test_correcting_on_a_periodic_field_with_no_prior_is_refused_by_name(
    stack: Stack,
) -> None:
    """Measuring with no prior is honest; correcting with none is not.

    With the defaults on a clean lattice at 100 us the recipe applied
    (-57, -14) pm/s — the alias — and nothing refused it, because a wrapped
    estimate's own `|v|·T` passes the cadence check that the truth fails.
    Nothing in the series can catch that, so a run that intends to ACT is
    stopped at the reconnaissance instead, and the same run with
    ``correct="none"`` still measures and reports the ambiguity beside it.
    """
    twin, _store, engine = stack(vacancy_fraction=0.0)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {"dwell_time_s": 1e-4, "method": "two_frame", "correct": "beam_shift"},
            observe_step=watch,
        )
    message = str(excinfo.value)
    assert "a correction on a periodic field needs an expected drift or a landmark" in message
    assert "keep_coarser_than_m" in message
    assert len(acquires) == 2  # refused on the reconnaissance, not after the dose
    assert twin.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)


def test_a_prior_the_drift_outruns_is_refused_after_the_fit_and_before_the_column(
    stack: Stack,
) -> None:
    """The prior is an UPPER bound on the speed, and a fit that beats it voids it.

    ``expected_drift_m_per_s`` is what arms the cadence check before the dose
    is spent, and the check is one-sided: a prior LARGER than the truth
    refuses a cadence that would have been fine, and a prior smaller than the
    truth admits one that aliases. Measured on clean MoS2 at a 100 us dwell
    with a 20 pm/s prior against a 112 pm/s truth: the pre-fit arm passes
    (20 x 2.038 = 41 pm, under the 154 pm bar), the pairs wrap, and the
    wrapped fit's own |v|.T (114 pm) passes the same bar — so before this
    refusal the run applied 1820 pm of correction in the WRONG direction
    against a 3646 pm walk and reported 102 pm of residual, which is the
    window (151 pm) and not the field.

    What catches it is the prior contradicting itself: the fit came back
    56 +- 2.4 pm/s, three sigma above the 20 pm/s the operator declared as a
    bound. That is not a measurement of the drift — the fit is wrapped — but
    it is proof that the number which armed the cadence check was too small.
    A prior the alias keeps the fit UNDER is not caught anywhere, which is
    what the docstrings and DESIGN §3.17 now say rather than promising a
    backstop the tree does not have.

    It costs the whole series, like the blindness refusal and for the same
    reason: the fit does not exist until the dose is spent.
    """
    twin, _store, engine = stack(vacancy_fraction=0.0)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "dwell_time_s": 1e-4,
                "method": "two_frame",
                "correct": "beam_shift",
                "expected_drift_m_per_s": 20e-12,
            },
            observe_step=watch,
        )
    message = str(excinfo.value)
    assert "the drift outran the prior that armed this series" in message
    assert "expected_drift_m_per_s" in message
    assert len(acquires) == DRIFT_DEFAULTS.frames  # the whole series, no witness
    # Nothing was applied, and the column is where the run found it.
    assert twin.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)
    assert twin.get_beam_shift().y == pytest.approx(0.0, abs=1e-15)

    # And measuring the same field is still allowed: the prior arms a
    # correction's cadence check, and a run that writes nothing needs no
    # bound on a number it is not acting on.
    measured = engine.run(
        MeasureDrift(),
        {"dwell_time_s": 1e-4, "method": "two_frame", "expected_drift_m_per_s": 20e-12},
    )
    assert measured.succeeded is True
    assert "correction" not in measured.summary


def test_a_residual_pinned_at_the_window_edge_is_reported_as_no_measurement() -> None:
    """``residual_shift_m`` is bounded by the window, so it cannot fail on its own.

    The witness is registered through the same window the pairs were, and
    ``estimate_shift`` guarantees its answer lies inside it — so on the
    shipped route the number is bounded above by 154 pm whatever the field
    did, and a residual at the edge of that box says the field is at least
    that far away and possibly a whole lattice vector further. It is a bound,
    never a proof, and the recipe refuses to report it as one.

    The bar is a fraction of the window rather than an absolute: the window
    is the frame's own, and 0.9 of it is the last tenth where the estimate is
    indistinguishable from a clamp. Measured, the correcting routes this file
    drives sit at 0.20 (the default correction, 31 pm through a 154 pm window)
    and 0.68 (the aliased prior of the test above, before its own refusal
    takes that run out) — and one route does reach the edge, which the test
    below drives end to end. This one pins the rule itself.
    """
    assert _RESIDUAL_WINDOW_EDGE == 0.9
    radius = 154e-12
    assert _residual_is_bounded(0.95 * radius, radius) is True
    assert _residual_is_bounded(_RESIDUAL_WINDOW_EDGE * radius, radius) is True
    assert _residual_is_bounded(0.42 * radius, radius) is False
    # No window means no edge: an aperiodic field caps nothing, and a bound
    # that is not there must not be reported as one.
    assert _residual_is_bounded(1.0, None) is False


def test_a_correction_the_witness_cannot_confirm_fails_and_is_taken_back(
    stack: Stack,
) -> None:
    """The window edge, reached by a shipped route rather than by construction.

    A held axis is what gets there. Truth (+100, +16) pm/s at the shipped
    dwell with an honest prior (101.3 pm/s, the truth speed): x fits
    +109.15 +- 5.59 and y +10.12 +- 3.94 — 2.57 sigma, under the 3.0 bar — so
    y is held at an exact zero and the field keeps walking on it, 144 pm over
    the 9.02 s horizon. The witness then registers 155 pm from the reference
    through a 155 pm window: the estimate IS the window, so the run reports
    no residual and fails by name.

    Three things are asserted, and the third is the one nothing else here
    covers. This is the only refusal that fires AFTER a write — the
    984.7 pm ``Shift`` went out and was earned — so "the beam shift goes back
    where this run found it" is the engine's end-of-run restore doing it on a
    failed run, not the absence of a write. It costs seventeen acquisitions,
    the whole series plus the witness, which is the most expensive refusal on
    this recipe and is why the dose taxonomy in DESIGN §3.17 names it.
    """
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    twin, _store, engine = stack(drift_m_per_s=(100e-12, 16e-12), keyed_noise=False)
    before = twin.get_beam_shift()
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg.purpose)

    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "correct": "beam_shift",
                "expected_drift_m_per_s": float(np.hypot(100e-12, 16e-12)),
            },
            observe_step=watch,
        )
    message = str(excinfo.value)
    assert "the residual lies beyond the verification window" in message
    assert "the correction did not take" in message
    # The whole series and the witness: this refusal cannot be made earlier.
    assert len(acquires) == DRIFT_DEFAULTS.frames + 1
    assert acquires[-1] == "witness"
    # And the column is where the recipe found it — put back by the restore,
    # since the Shift really was issued and earned before this refusal.
    assert twin.get_beam_shift().x == pytest.approx(before.x, abs=1e-15)
    assert twin.get_beam_shift().y == pytest.approx(before.y, abs=1e-15)
    assert twin.get_beam_shift().x == 0.0


def test_the_axis_the_fit_cannot_resolve_is_written_as_zero(stack: Stack) -> None:
    """One axis drifting, the other exactly still: the gate is per component.

    A whole-fit gate lets a strong axis carry a weak one through, and the weak
    one is then a noise draw of size ``sigma * T`` written onto the column.
    Measured here with a truth of (+100, 0) pm/s: x fits +102.53 +- 4.46 pm/s
    (23.0 sigma) and y fits -5.76 +- 2.61 (2.21 sigma), and when y rode along
    it was written -52.0 pm on an axis whose truth is zero — larger than the
    whole run's 43.6 pm residual. Held at zero instead, the residual is
    23.1 pm.

    The bound asserted is that residual against the 52.0 pm write that was
    declined: holding the blind axis costs less than one blind write. The x
    floor of 700 pm is 1.32x under the 925 pm applied, and it is a floor
    because a test that only checked y would pass on a recipe that corrected
    nothing at all.
    """
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    twin, _store, engine = stack(drift_m_per_s=(100e-12, 0.0), keyed_noise=False)
    result = engine.run(
        MeasureDrift(),
        {"correct": "beam_shift", "expected_drift_m_per_s": 100e-12},
    )

    summary = result.summary
    assert summary["significant_axes"] == ["x"]
    correction = summary["correction"]
    assert correction["applied_axes"] == ["x"]
    # And WHY the other one was held, in the number that decided it: 2.21
    # against the 3.0 bar. "Held" and "did not move" are different statements
    # about a column, and only one of them is on the record without this.
    assert list(correction["held_axes"]) == ["y"]
    assert correction["held_axes"]["y"] == pytest.approx(2.21, abs=0.05)
    # An exact zero, not a small number: the axis was held, not measured.
    assert correction["dy_m"] == 0.0
    assert twin.get_beam_shift().y == 0.0
    assert correction["dx_m"] > 700e-12
    assert twin.get_beam_shift().x == pytest.approx(correction["dx_m"])
    assert summary["residual_shift_m"] < 50e-12


def test_a_correction_bigger_than_the_run_may_move_the_field_is_refused(
    stack: Stack,
) -> None:
    """A ~1 nm correction against a 100 pm allowance: refused, nothing applied."""
    twin, _store, engine = stack()
    with pytest.raises(RecipeError) as excinfo:
        engine.run(
            MeasureDrift(),
            {
                "correct": "beam_shift",
                "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S,
                "max_correction_m": 1e-10,
            },
        )
    assert "re-measure before correcting" in str(excinfo.value)
    assert twin.get_beam_shift().x == pytest.approx(0.0, abs=1e-15)


def test_the_outline_previews_the_whole_run_without_touching_the_column(
    stack: Stack,
) -> None:
    """The console's preview button, on a workflow whose plan branches.

    The branch is `correct_drift`'s Shift-versus-Move, and in a dry run it
    would otherwise be decided by the wall-clock spacing of frames that are
    all zeros — a velocity of micrometres per second, and a preview whose
    shape depends on how fast the machine ran. `drift_series` skips the fit on
    a dry run for exactly this reason, so the preview is the deflector branch,
    every time. Running it twice and comparing is what pins that; asserting
    the labels alone would not.
    """
    twin, _store, engine = stack()
    before = twin.get_beam_shift()
    params = {"frames": 4, "correct": "auto"}
    outline = engine.outline(MeasureDrift(), params)
    assert outline == engine.outline(MeasureDrift(), params)  # not timing-dependent

    assert outline["acquisitions"] == 5  # four series frames and the witness
    labels = [step["label"] for step in outline["steps"]]
    assert "drift series" in labels and "drift frame" in labels
    assert "correct drift" in labels
    # It still branches on numbers a dry run does not have, and says so rather
    # than promising a shape it cannot know.
    assert outline["approximate"] is True
    assert twin.get_beam_shift().x == pytest.approx(before.x)


def test_the_default_run_is_the_two_frame_series_bit_for_bit(
    stack: Stack,
) -> None:
    """`auto` on the shipped cadence spends nothing new, and measures the same run.

    The frame the defaults ask for lasts 0.164 s, under the half second
    `frame_route_min_duration_s` asks of a frame route, and that gate is read
    off the table before anything is acquired. It is the right answer on the
    numbers: at 128 px / 10 us the dwell pair's sigma and levered bias floor
    come to (32, 40) pm/s against the sixteen-frame series' (6.0, 4.8) — 5.3x
    and 8.4x — with four pairs answering (95, -47), (97, -90), (99, -69) and
    (115, -27) pm/s against a truth of (+100, -50).

    It is also what keeps a default run measuring exactly what it always
    measured, and that is what this asserts: every number of the recorded run,
    and the sixteen frames' own bytes. The fitted numbers are compared at 1e-9
    relative rather than with `==` because a least-squares solve may differ in
    its last bit on another BLAS; the frames are compared exactly, because they
    are integers.
    """
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44), at
    # a current that does not fall (cold_feg off, §3.46).
    _twin, store, engine = stack(keyed_noise=False, cold_feg=False)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    result = engine.run(MeasureDrift(), {"probe_current_a": 30e-12}, observe_step=watch)
    summary = result.summary

    assert MeasureDrift.Params().method == "auto"
    assert summary["method"] == "two_frame"
    assert summary["method_reason"].startswith("the frame is 0.164 s long")
    assert MeasureDrift.Params().frame_duration_s() == pytest.approx(0.16384)
    # Sixteen frames and not seventeen: the route was decided from the table.
    assert len(acquires) == DRIFT_DEFAULTS.frames
    for key, value in MAIN_DEFAULT_RUN.items():
        assert summary[key] == pytest.approx(value, rel=1e-9), key
    digest = hashlib.sha256()
    for frame in store.read_frames(summary["series_key"]):
        digest.update(np.ascontiguousarray(frame.data).tobytes())
    assert digest.hexdigest() == MAIN_DEFAULT_FRAMES_SHA256
    # And the six keys the frame routes add are present and empty here, so a
    # reader of any run finds the same shape.
    assert summary["line_period_s"] is None
    assert summary["bias_floor_m_per_s"] is None
    assert summary["calibration_source"] == ""
    assert summary["reference_orders_inv_m"] == []
    assert summary["reference_line_period_s"] is None
    assert summary["reference"] == {}

    # And the bar binds on a fully armed run too: a declared reference, a
    # measured scan and a measured flyback do not buy a frame route on a
    # frame this short, because what they answer is which route is TRUSTWORTHY
    # and this gate answers which one is worth its dose. Four frames, because
    # what is under test is the decision and not the fit.
    armed = engine.run(
        MeasureDrift(),
        {
            "frames": 4,
            "scan_calibration_sigma": 1e-3,
            "flyback_s": 0.0,
            "reference_orders_inv_m": [3.7e9, 1.0e9, 1.0e9, 3.7e9],
            "reference_line_period_s": 128 * 1e-5,
        },
    ).summary
    assert armed["method"] == "two_frame"
    assert armed["method_reason"].startswith("the frame is 0.164 s long")


def test_auto_takes_the_dwell_pair_when_the_line_period_earns_it(stack: Stack) -> None:
    """The route that needs nothing declared, on the cadence that earns it.

    512 px at 16 us is a 4.194 s frame, over `frame_route_min_duration_s`, and
    the reconnaissance frame confirms a lattice: that is the whole of what the
    pair asks for. **Nothing is declared here** — no reference, no calibration
    sigma, no flyback — because the pair needs none of the three: it earns the
    reference, measures the calibration, and a flyback common to both frames
    cancels in its extrapolation. Measured over
    eight pairs against a truth of (+100, -50) pm/s: bias (+0.02, +0.10),
    scatter (0.16, 0.46), worst error (0.27, 0.77). The 5 pm/s bound below is
    6.5x that worst error.

    Two frames, where the series spends sixteen for 6 pm/s of sigma — and the
    series cannot run at this cadence at all: its pairs would walk 514 pm
    through a 144.3 pm window.
    """
    _twin, _store, engine = stack()
    summary = engine.run(MeasureDrift(), dict(HEADLINE)).summary

    assert summary["method"] == "dwell_pair"
    assert summary["method_reason"].startswith("a lattice")
    assert summary["frames"] == 2
    assert summary["line_period_s"] == pytest.approx(HEADLINE_LINE_PERIOD_S)
    # Nothing was declared, so the pair reports the identity and says why.
    assert summary["calibration_source"] == "not measured (no declared lattice)"
    assert abs(summary["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(summary["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 5e-12
    # And the reference it earned is reported, so the next run can declare it.
    assert len(summary["reference_orders_inv_m"]) == 4
    # The pair's floor is a bias and no error model absorbs one, so it is
    # reported apart from the sigma — and it rides INTO the gate beside it:
    # what `significant_axes` was decided on is the two in quadrature, so the
    # reported sigma is strictly above the floor. Measured here: a levered
    # floor of 0.36 pm/s and a fit sigma of 0.20, so 0.41 reaches the gate.
    assert 0.0 < summary["bias_floor_m_per_s"] < 2e-12
    assert summary["vx_sigma_m_per_s"] > summary["bias_floor_m_per_s"]
    assert summary["vy_sigma_m_per_s"] > summary["bias_floor_m_per_s"]

    # And the cadence where this matters most, which is why the pair is gated
    # on the lattice alone: at 128 px / 100 us the series' pairs walk 408 pm
    # through a 154 pm window, and an unarmed `auto` on the two-frame route
    # answers (-59.2, -14.1) pm/s — the alias, confidently, 160 sigma from the
    # truth. The 1.638 s frame is over the bar, so the pair takes it instead
    # and is right to 0.4 pm/s. The bound below is 5 pm/s, 12x that error.
    aliasing = engine.run(MeasureDrift(), {"dwell_time_s": 1e-4}).summary
    assert aliasing["method"] == "dwell_pair"
    assert abs(aliasing["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(aliasing["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 5e-12


def test_a_declared_reference_runs_on_one_frame(stack: Stack) -> None:
    """One frame, and a velocity with a sigma and a bias floor beside it.

    The reference is the one the pair earned in the run above, which is the
    only way this route is reachable without a lattice measured elsewhere:
    a single frame cannot read its own reference (demodulating at the frame's
    own reflections measures zero to machine precision). Measured against a
    truth of (+100, -50) pm/s: (+99.9, -50.2), and the bound below is 5 pm/s.

    Three declarations reach this route and all three are the single frame's
    own: the reference, the calibration sigma and a measured flyback. The
    last run below is what happens when one of them is missing — `auto` sends
    the same field to the pair instead, and the pair measures the calibration
    it was not given.
    """
    _twin, _store, engine = stack()
    earned = engine.run(MeasureDrift(), dict(HEADLINE)).summary
    summary = engine.run(
        MeasureDrift(),
        {
            **HEADLINE,
            "method": "single_frame",
            "scan_calibration_sigma": 1e-3,
            # A MEASURED zero, which is a value; None is "nobody timed it"
            # and refuses this route by name.
            "flyback_s": 0.0,
            # The reference AND the line period it was earned under, pasted
            # from the earning run's summary under the names that take them.
            **earned["reference"],
            "probe_current_a": 30e-12,
        },
    ).summary

    assert summary["method"] == "single_frame"
    assert summary["frames"] == 1
    assert summary["calibration_source"] == "declared"
    assert abs(summary["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(summary["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 5e-12
    # sigma_C * pixel / T_line, reported apart from the sigma because a bias is
    # not a precision: 1e-3 * 7.8125 pm / 8.192 ms = 0.954 pm/s.
    assert summary["bias_floor_m_per_s"] == pytest.approx(
        1e-3 * (FIELD_M / 512) / HEADLINE_LINE_PERIOD_S
    )

    # And the same reference on a column whose scan is NOT measured takes the
    # pair instead: `auto` will not send a single frame somewhere it cannot
    # tell a scan shear from the sample, and the pair does not need to be
    # told — it solves for the calibration from the declared orders and says
    # so, which is the route that would earn `scan_calibration_sigma` itself.
    unmeasured = engine.run(MeasureDrift(), {**HEADLINE, **earned["reference"]}).summary
    assert unmeasured["method"] == "dwell_pair"
    assert unmeasured["method_reason"].startswith("a lattice and a declared reference")
    assert unmeasured["calibration_source"] == "measured (dwell pair)"

    # And the reference the earning run emitted is the pair it must be: four
    # numbers and the line period they were extrapolated under, which is this
    # run's own. Declaring one without the other is refused at the door.
    assert earned["reference"] == {
        "reference_orders_inv_m": earned["reference_orders_inv_m"],
        "reference_line_period_s": earned["reference_line_period_s"],
    }
    assert earned["reference_line_period_s"] == pytest.approx(HEADLINE_LINE_PERIOD_S)
    # One dwell, at 512 px over the 4 nm field: 4.909e7 e/nm2, which is DEARER
    # than the whole sixteen-frame series' 3.068e7 and cheaper in time.
    electrons = 30e-12 / 1.602176634e-19
    area_nm2 = ((FIELD_M / 512) * 1e9) ** 2
    assert summary["dose_e_per_nm2"] == pytest.approx(electrons * 1.6e-5 / area_nm2, rel=1e-9)


def test_the_frame_routes_refuse_by_name_and_leave_the_column_alone(
    stack: Stack,
) -> None:
    """Four refusals the frame routes owe the operator, and the invariant on each.

    A single frame needs three things it cannot invent: the reference orders,
    because its own reflections are the drifted ones and demodulating at them
    measures a slope of zero; a scan calibration sigma, because inside one
    frame a constant drift and a constant scan shear are the same picture; and
    a measured flyback, because its velocity is a pure multiple of the line
    period it assumes. The shipped table declares none of the three —
    `scan_calibration_sigma` is 0.0 and `flyback_s` is None — so all three
    refusals are on the default path of an operator who asks for this route by
    name, and the fourth below is the pair's own.
    """
    twin, _store, engine = stack()
    before = twin.get_beam_shift()

    # The flyback first, because it is the one refusal that costs nothing: it
    # is a statement about the table and needs no frame to make.
    assert MeasureDrift.Params().flyback_s is None
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    with pytest.raises(RecipeError, match="needs a measured flyback"):
        engine.run(
            MeasureDrift(),
            {
                **HEADLINE,
                "method": "single_frame",
                "scan_calibration_sigma": 1e-3,
                "reference_orders_inv_m": [3.7e9, 1.0e9, 1.0e9, 3.7e9],
                "reference_line_period_s": HEADLINE_LINE_PERIOD_S,
            },
            observe_step=watch,
        )
    assert acquires == []
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)

    with pytest.raises(RecipeError, match="reference reciprocal vectors"):
        engine.run(
            MeasureDrift(),
            {
                **HEADLINE,
                "method": "single_frame",
                "scan_calibration_sigma": 1e-3,
                "flyback_s": 0.0,
            },
        )
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)

    assert MeasureDrift.Params().scan_calibration_sigma == 0.0
    with pytest.raises(RecipeError, match="sigma of zero"):
        engine.run(
            MeasureDrift(),
            {
                **HEADLINE,
                "method": "single_frame",
                "flyback_s": 0.0,
                "reference_orders_inv_m": [3.7e9, 1.0e9, 1.0e9, 3.7e9],
                "reference_line_period_s": HEADLINE_LINE_PERIOD_S,
            },
        )
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)

    # And the pair's own: two frames that are not the same field. The knob is
    # a config field because the right value is the column's — 4e-3 is set by
    # the noisiest cadence in the envelope and a 512 px-only column should
    # declare 1e-3 — so this asserts that the number an operator sets reaches
    # the estimator rather than being shadowed by its default. 1e-6 is under
    # every legitimate reading ever measured (0.9e-4 to 1.3e-3), so it refuses
    # a pair that is in fact one field, which is exactly the point: the
    # refusal is the operator's number talking.
    with pytest.raises(RecipeError, match="do not carry the same field"):
        engine.run(
            MeasureDrift(),
            {**HEADLINE, "method": "dwell_pair", "max_field_mismatch": 1e-6},
        )
    after = twin.get_beam_shift()
    assert (after.x, after.y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(0.0, abs=1e-15)


def test_a_settling_column_never_reaches_the_dwell_pair_through_this_recipe(
    stack: Stack,
) -> None:
    """The one route that can answer a settling column confidently and wrongly.

    The pair's reference is a two-point line through ``T = 0``, so it assumes
    each frame's shear is linear in the line period. A settle is curvature and
    the two frames carry different amounts of it, so the earned reference is
    wrong — and with ``model="velocity+settle"`` the settle column of the fit
    then absorbs what is left, so the residual gate never fires. Without the
    settle gate, on this file's own fixture at ``A = 600 pm`` and ``tau = 2
    s``, ``auto`` takes the pair and reports (+67.6, -48.9) pm/s against a
    truth of (+100, -50) at a sigma of (0.31, 0.51) — **106 sigma wrong in x**
    — both axes significant, a 504.2 pm correction written to the deflectors
    and the witness confirming it at 65.7 pm through a 144 pm window. At ``A =
    300 pm`` the same run was 29 sigma wrong and corrected 597.8 pm.

    Three runs, three fresh twins, because a settle decays with the clock and
    every one of them wants the column just after its own stage move. Each
    leaves the column exactly where it found it.
    """
    settle = {"settle_m": 600e-12, "settle_time_s": 2.0}
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    # `auto` with a settle declared never routes to the pair: the single frame
    # fits a settle from one frame's curvature and the series from sixteen
    # points, and the pair can do neither. Nothing here arms the single frame,
    # so this goes to the series — which refuses this cadence by name, before
    # the dose, because its own pairs would walk 514 pm through a 144 pm
    # window. Three acquisitions: `auto`'s reconnaissance frame and the two
    # the series spends deciding.
    twin, _store, engine = stack(**settle)
    twin.move_stage(StagePosition(x=1e-6, y=0.0))
    before = twin.get_beam_shift()
    with pytest.raises(RecipeError, match="modulo the lattice"):
        engine.run(
            MeasureDrift(),
            {
                **HEADLINE,
                "model": "velocity+settle",
                "correct": "beam_shift",
                "expected_drift_m_per_s": TRUTH_SPEED_M_PER_S,
            },
            observe_step=watch,
        )
    assert len(acquires) == 3
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(1e-6)

    # And `model="velocity"` — the default, where nothing has said there is a
    # settle at all — is protected by the estimator instead: the pair reads
    # the column off the frames before it extrapolates and refuses by name.
    # Two acquisitions, and no correction.
    twin, _store, engine = stack(**settle)
    twin.move_stage(StagePosition(x=1e-6, y=0.0))
    before = twin.get_beam_shift()
    acquires.clear()
    with pytest.raises(RecipeError, match="not moving at one velocity"):
        engine.run(
            MeasureDrift(),
            {**HEADLINE, "correct": "beam_shift"},
            observe_step=watch,
        )
    assert len(acquires) == 2
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(1e-6)

    # The same route on a GENTLE settle — 80 pm over 5 s, longer than the
    # 4.194 s frame — which is where the curvature of the phase inside one
    # frame goes quiet (8.39 against its own 10.0 bar) and the pair would
    # answer: measured (+87.48, -49.79) pm/s for a truth of (+100, -50) at a
    # sigma of 0.23, 60 sigma wrong, both axes significant, 528.6 pm written
    # to the deflectors and the witness confirming it at 24.4 pm. What sees it
    # is the velocity GAP between the long frame's two halves.
    twin, _store, engine = stack(settle_m=80e-12, settle_time_s=5.0)
    twin.move_stage(StagePosition(x=1e-6, y=0.0))
    before = twin.get_beam_shift()
    acquires.clear()
    with pytest.raises(RecipeError, match="not moving at one velocity"):
        engine.run(
            MeasureDrift(),
            {**HEADLINE, "correct": "beam_shift"},
            observe_step=watch,
        )
    assert len(acquires) == 2
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(1e-6)

    # And the operator who asks for the pair BY NAME with a settle declared is
    # refused with the estimator's own words rather than talked into another
    # route, which is this recipe's rule for an explicit `method`.
    twin, _store, engine = stack(**settle)
    twin.move_stage(StagePosition(x=1e-6, y=0.0))
    before = twin.get_beam_shift()
    with pytest.raises(RecipeError, match="cannot fit a settle"):
        engine.run(
            MeasureDrift(),
            {**HEADLINE, "method": "dwell_pair", "model": "velocity+settle"},
        )
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)


def test_auto_falls_back_to_two_frame_on_a_field_with_no_lattice(tmp_path: Path) -> None:
    """No lattice, no phase — and the reconnaissance frame is what that costs.

    An analytic aperiodic twin, so this test builds no S-matrix at all and
    pays nothing for its own structure. Seventeen acquisitions instead of
    sixteen is the price of asking, and the dose ledger counts the extra frame
    rather than pretending the series was the whole run.
    """
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=42,
            sample="nanoparticles",
            clock=TwinClockConfig(acquire_overhead_s=0.4),
            noise=TwinNoiseConfig(drift_velocity_m_per_s=DRIFT_M_PER_S),
            time_scale=0.0,
        )
    )
    # The knob this test measures against, read back off the twin that was
    # actually built: both models take pydantic's extra="ignore".
    assert twin._config.noise.drifts_the_sample
    twin.set_field_of_view(FIELD_M)
    bus = EventBus()
    store = DataStore(tmp_path / "aperiodic", events=bus)
    acquires: list[Any] = []

    def watch(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Acquire):
            acquires.append(msg)

    summary = (
        Engine(twin, store, bus)
        .run(
            MeasureDrift(),
            {**HEADLINE, "frames": 4, "probe_current_a": 30e-12},
            observe_step=watch,
        )
        .summary
    )

    assert summary["method"] == "two_frame"
    assert summary["method_reason"].startswith("no confirmed lattice")
    assert len(acquires) == 5  # the reconnaissance frame and four series frames
    # And the record says which was which: the frame `auto` spent to decide is
    # the one frame here that went to a route the run did not take, and a
    # reader who cannot tell it from the series cannot tell what the decision
    # cost.
    assert [msg.purpose for msg in acquires] == ["reconnaissance"] + ["series"] * 4
    # And the ledger says so: five dwells, not four.
    electrons = 30e-12 / 1.602176634e-19
    area_nm2 = ((FIELD_M / 512) * 1e9) ** 2
    assert summary["dose_e_per_nm2"] == pytest.approx(
        electrons * 5 * 1.6e-5 / area_nm2, rel=1e-9
    )
    twin.close()


def test_auto_falls_back_when_the_row_dft_cannot_separate_the_declared_orders(
    stack: Stack,
) -> None:
    """The field constraint, by name — and `auto` answers it with the series.

    `row_phases` selects on a reflection's FAST component alone, so two
    declared orders whose fast components sit within two DFT samples of each
    other are one measurement and not two, and the 2x2 solve is handed the
    same number twice. The bar is a field of view rather than a pixel count:
    the comparison is |g1x - g2x| * pixel against 2 / columns and the columns
    cancel, so for the shipped MoS2's 0.857 /nm separation it is a field under
    2.0 / 0.857 nm = 2.333 nm. The reference declared here is that case in its
    starkest form — two orders with the SAME fast component — and `auto` does
    not spend a frame route on it: it falls back to the series and says why.
    """
    twin, _store, engine = stack()
    summary = engine.run(
        MeasureDrift(),
        {
            **HEADLINE,
            "frames": 4,
            # All three of the single frame's declarations, so this is the
            # last gate standing between `auto` and that route.
            "scan_calibration_sigma": 1e-3,
            "flyback_s": 0.0,
            "reference_orders_inv_m": [3.7e9, 1.0e9, 3.7e9, -1.0e9],
            "reference_line_period_s": HEADLINE_LINE_PERIOD_S,
        },
    ).summary

    assert summary["method"] == "two_frame"
    assert summary["method_reason"].startswith("the declared reference")
    assert "row DFT" in summary["method_reason"]
    # An operator who asks for the route by name still gets the estimator's
    # own refusal, in full, and the column is where the run found it.
    before = twin.get_beam_shift()
    with pytest.raises(RecipeError, match="cannot tell reference orders"):
        engine.run(
            MeasureDrift(),
            {
                **HEADLINE,
                "method": "single_frame",
                "scan_calibration_sigma": 1e-3,
                "flyback_s": 0.0,
                "reference_orders_inv_m": [3.7e9, 1.0e9, 3.7e9, -1.0e9],
                "reference_line_period_s": HEADLINE_LINE_PERIOD_S,
            },
        )
    after = twin.get_beam_shift()
    assert (after.x, after.y) == (before.x, before.y)


def test_the_dose_ledger_counts_the_dwells_the_method_spent(stack: Stack) -> None:
    """Two dwells, and the second one shorter — not `frames` of them.

    The frame routes are cheaper in frames and in time and DEARER in dose: the
    pair is 6.14e7 e/nm2 against the sixteen-frame series' 3.068e7 at
    128 px / 10 us, because a 512 px frame at 16 us puts sixteen times the
    electrons through a sixteenth of the area.
    """
    _twin, _store, engine = stack()
    summary = engine.run(
        MeasureDrift(),
        {**HEADLINE, "probe_current_a": 30e-12},
    ).summary

    assert summary["method"] == "dwell_pair"
    electrons = 30e-12 / 1.602176634e-19
    area_nm2 = ((FIELD_M / 512) * 1e9) ** 2
    expected = electrons * (1.6e-5 + 1.6e-5 / DRIFT_DEFAULTS.dwell_pair_ratio) / area_nm2
    assert summary["dose_e_per_nm2"] == pytest.approx(expected, rel=1e-9)
    assert summary["dose_e_per_nm2"] > MAIN_DEFAULT_RUN["dose_e_per_nm2"]


def test_the_headline_case_measures_from_two_frames_and_takes_the_drift_out(
    stack: Stack,
) -> None:
    """End to end on one long-dwell frame pair: correction, witness and all.

    The series' correction path, reused, on a velocity two frames measured. What is NOT here is
    `expected_drift_m_per_s`: the frame routes need no prior on |v|, because nothing they read can
    wrap by a lattice vector — the per-row phase step is a four-hundredth of a cycle.

    Measured: a 674 pm correction over a 6.043 s horizon, and 8.6 pm of
    residual through this field's own 144.3 pm window. The floor below is
    500 pm, 1.35x under the correction, and it is a floor because a test that
    only checked the residual would pass on a twin that never drifted.
    """
    twin, _store, engine = stack()
    summary = engine.run(
        MeasureDrift(),
        {**HEADLINE, "correct": "beam_shift", "probe_current_a": 30e-12},
    ).summary

    assert summary["method"] == "dwell_pair"
    correction = summary["correction"]
    assert correction["applied_axes"] == ["x", "y"]
    assert correction["actuator"] == "beam_shift"
    assert correction["magnitude_m"] > 500e-12
    # The witness would have failed the run at the window's edge (144.3 pm
    # wide, so the guard fires at 129.9); measured end to end on the twin,
    # 8.6 pm, and the bound is 100 pm — 11.6x the measurement and inside the
    # edge.
    assert summary["residual_shift_m"] is not None
    assert summary["residual_shift_m"] < 100e-12
    shift = twin.get_beam_shift()
    assert shift.x == pytest.approx(correction["dx_m"])
    assert shift.y == pytest.approx(correction["dy_m"])
    # Three frames reached this spot — the pair and the witness — and the
    # ledger counts all three. Left out, the witness is one frame in three on
    # a frame route, and the number reported would be 55.6 % of what the
    # column received.
    electrons = 30e-12 / 1.602176634e-19
    area_nm2 = ((FIELD_M / 512) * 1e9) ** 2
    spent = 1.6e-5 + 1.6e-5 / DRIFT_DEFAULTS.dwell_pair_ratio + 1.6e-5
    assert summary["dose_e_per_nm2"] == pytest.approx(electrons * spent / area_nm2, rel=1e-9)


def test_a_frame_route_that_cannot_tell_the_drift_from_zero_refuses_to_correct(
    stack: Stack,
) -> None:
    """The refusal invariant on the new blindness gate, at the cadence that bites.

    The series' rule, per component: a correction needs a velocity the fit
    can tell from zero at `min_significance` sigma, and for the frame routes
    the sigma it is told is the fit's statistical error and the calibration's
    bias floor **in quadrature** — a component smaller than the bias its own
    scan could be putting there is not a measurement of the sample.

    A column that is not drifting at 128 px / 10 us is where that bites: four
    pairs measured 0.00 to 1.44 sigma there, 2.1x under the 3 sigma bar, on a
    truth of exactly zero. Asked to CORRECT, the run is refused and nothing is
    written — measuring the same field is still allowed, which is the last
    assertion here.
    """
    twin, _store, engine = stack(drift_m_per_s=(0.0, 0.0))
    assert not twin._config.noise.drifts_the_sample
    before = twin.get_beam_shift()

    with pytest.raises(RecipeError, match="tell its drift from zero"):
        engine.run(
            MeasureDrift(),
            {"method": "dwell_pair", "correct": "beam_shift"},
        )
    after = twin.get_beam_shift()
    assert (after.x, after.y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(0.0, abs=1e-15)

    # And the same measurement, not corrected, comes back with its sigma
    # rather than as a refusal: reporting a number a reader can weigh is not
    # the same act as applying it.
    summary = engine.run(MeasureDrift(), {"method": "dwell_pair"}).summary
    assert summary["significant_axes"] == []
    assert summary["vx_sigma_m_per_s"] > 0.0
    # And what the gate saw is the pair's own price on itself: the levered
    # bias floor is IN the reported sigma, in quadrature with the fit's own
    # error. Measured here, (-20.6, -43.9) pm/s against sigma (15.2, 30.5) —
    # 1.35 and 1.44 sigma, 2.1x under the bar — of which 5.8 pm/s is floor.
    # The bound below is a lower one and sits 5.8x under the measurement,
    # because the claim is that the floor reaches the gate at all, not that
    # it is any particular size on a column that is not drifting.
    assert summary["bias_floor_m_per_s"] > 1e-12
    assert summary["vx_sigma_m_per_s"] > summary["bias_floor_m_per_s"]


def test_the_pair_s_own_bar_is_the_one_the_operator_set(stack: Stack) -> None:
    """`min_dwell_pair_ratio` reaches the ESTIMATOR, not only the load check.

    Two numbers for one bound came apart in both directions. Upward, a run
    could ask for a ratio the estimator refuses and pay two frames of dose to
    find out (`dwell_pair_ratio = 1.1`, refused at load now). Downward — the
    half a validator alone would not fix — a column that deliberately loosens
    the bar was still measured against the estimator's own 1.25, so the run
    below could not exist: it declares 1.05, asks for 1.1, and is measured.

    It is a bad measurement and that is the point of the bar rather than a
    failure of it: at a ratio of 1.1 the extrapolation's leverage is 15.6x,
    and the sigma this run reports says so. Nothing is corrected here.
    """
    _twin, _store, engine = stack()
    summary = engine.run(
        MeasureDrift(),
        {
            **HEADLINE,
            "method": "dwell_pair",
            "min_dwell_pair_ratio": 1.05,
            "dwell_pair_ratio": 1.1,
        },
    ).summary
    assert summary["method"] == "dwell_pair"
    assert summary["frames"] == 2
    # The leverage is on the sigma, and this run wears it: measured
    # (1.67, 4.03) pm/s against the same pair's (0.49, 0.66) at the shipped
    # ratio of 4 on this fixture, 3.4x and 6.1x. The bound is a LOWER one —
    # a pair this close cannot report a tight sigma — and sits 1.7x under the
    # measurement, which is what makes it a bound rather than a transcription.
    assert summary["vx_sigma_m_per_s"] > 1e-12
    # And the ratio the operator declared is refused at load without the bar
    # moved with it, which is the other direction and costs no dose at all.
    with pytest.raises(ValidationError, match="under min_dwell_pair_ratio"):
        MeasureDrift.Params(dwell_pair_ratio=1.1)


def test_two_frame_widths_recover_the_columns_flyback(
    stack: Stack,
) -> None:
    """The flyback, measured from the recipe's own summary.

    `summary["period_s"]` is the site's only route to `flyback_s`, and
    `flyback_s` is what a single frame's velocity is a pure multiple of — so
    a refactor of that one summary key would move a measured value with nothing
    saying so. The arithmetic: `period_s` is `rows x T_second + gap`, the gap is the
    per-acquisition overhead PLUS `rows x flyback`, and two DIFFERENT widths
    are what separate the two terms (from same-sized frames they cannot be
    separated at all — the flyback cancels between any two intervals).

    On this twin, with a real 1 ms flyback and a 0.4 s acquire overhead
    injected, it returns 1.000000 ms and 0.400000 s — exactly, because a
    virtual clock has no jitter. The bounds are 1 ns and 1 us, which is what
    "exactly" is worth asserting as; a real column's jitter is divided by the
    width difference, so take medians there.
    """
    _twin, _store, engine = stack(flyback_s=1e-3)
    dwell_s = 1.6e-5
    gaps: dict[int, float] = {}
    for width in (256, 512):
        summary = engine.run(
            MeasureDrift(),
            {"method": "dwell_pair", "size_px": width, "dwell_time_s": dwell_s},
        ).summary
        assert summary["method"] == "dwell_pair"
        # `flyback_s` is left unset on purpose — None is "nobody has timed it",
        # and it is what keeps the pair's own clock check from refusing the run
        # that is trying to make the measurement.
        assert summary["line_period_s"] == pytest.approx(width * dwell_s)
        second_period_s = width * dwell_s / DRIFT_DEFAULTS.dwell_pair_ratio
        gaps[width] = summary["period_s"] - width * second_period_s

    flyback_s = (gaps[512] - gaps[256]) / (512 - 256)
    overhead_s = gaps[256] - 256 * flyback_s
    assert flyback_s == pytest.approx(1e-3, abs=1e-9)
    assert overhead_s == pytest.approx(0.4, abs=1e-6)
    # And the gaps themselves, because the checklist asks the operator to
    # record them: 0.656 s at 256 rows and 0.912 s at 512, each of which is
    # 0.4 + rows x 1 ms.
    assert gaps[256] == pytest.approx(0.4 + 256 * 1e-3, abs=1e-6)
    assert gaps[512] == pytest.approx(0.4 + 512 * 1e-3, abs=1e-6)


def test_a_reference_is_four_numbers_or_none_and_the_new_bounds_hold() -> None:
    """The `Params` surface the three routes added, and what it refuses.

    Beside `test_a_window_narrower_than_the_cadence_it_admits_is_refused_at_load`,
    which is the same argument for the two-frame route's windows: every number
    a column could change is a `DriftMeasureConfig` field, the recipe reads it
    off `Params`, and both doors validate.
    """
    assert MeasureDrift.Params().orders() is None
    reference = {
        "reference_orders_inv_m": [1e9, 2e9, 3e9, 4e9],
        "reference_line_period_s": 1.28e-3,
    }
    assert MeasureDrift.Params(**reference).orders() == ((1e9, 2e9), (3e9, 4e9))
    with pytest.raises(ValidationError, match="four numbers"):
        MeasureDrift.Params(reference_orders_inv_m=[1e9, 2e9], reference_line_period_s=1.28e-3)
    # And the two halves of a reference are refused apart, in both directions:
    # four floats with no period is what made a 13 sigma error look like a
    # normal run.
    for half in ("reference_orders_inv_m", "reference_line_period_s"):
        with pytest.raises(ValidationError, match="orders AND the line period"):
            MeasureDrift.Params(**{half: reference[half]})
    # The period is compared to the run's own through `max_field_mismatch`:
    # a mismatch of x reports a velocity wrong by exactly x, so the same 4e-3
    # bar that says "one field" says "one cadence".
    assert MeasureDrift.Params(**reference).reference_matches_this_cadence() is True
    assert (
        MeasureDrift.Params(**reference, size_px=512, dwell_time_s=1.6e-5)
        .reference_matches_this_cadence()
        is False
    )
    assert (
        MeasureDrift.Params(**{**reference, "reference_line_period_s": 1.28e-3 * 1.003})
        .reference_matches_this_cadence()
        is True
    )

    # The line period the recipe will use, flyback included — and the flyback
    # is a site value whose default is None, "nobody has timed it", which
    # is a different statement from a measured zero and the whole reason this
    # one field is not a float.
    assert DRIFT_DEFAULTS.flyback_s is None
    assert MeasureDrift.Params().the_flyback_is_measured() is False
    assert MeasureDrift.Params(flyback_s=0.0).the_flyback_is_measured() is True
    # An unmeasured flyback is zero for the ARITHMETIC — it is the best
    # available number for the two routes that can absorb it — and still not a
    # measurement, which is what the predicate above carries.
    assert MeasureDrift.Params(size_px=512, dwell_time_s=1.6e-5).line_period_s() == pytest.approx(
        8.192e-3
    )
    assert MeasureDrift.Params(
        size_px=512, dwell_time_s=1.6e-5, flyback_s=1e-3
    ).line_period_s() == pytest.approx(9.192e-3)

    # And the three declarations the single frame is armed by, none of which
    # the dwell pair asks for.
    armed = {**reference, "scan_calibration_sigma": 1e-3, "flyback_s": 0.0}
    assert MeasureDrift.Params(**armed).arms_the_single_frame() is True
    for missing in ("scan_calibration_sigma", "flyback_s"):
        without = {k: v for k, v in armed.items() if k != missing}
        assert MeasureDrift.Params(**without).arms_the_single_frame() is False, missing
    # The reference is refused as a half, so "missing" it means both halves.
    no_reference = {k: v for k, v in armed.items() if k not in reference}
    assert MeasureDrift.Params(**no_reference).arms_the_single_frame() is False

    # The defaults are the one table, not a second copy.
    defaults = MeasureDrift.Params()
    for field in (
        "dwell_pair_ratio",
        "min_dwell_pair_ratio",
        "scan_calibration_sigma",
        "flyback_s",
        "frame_residual_max_rad",
        "max_field_mismatch",
        "max_acquire_overhead_s",
        "frame_route_min_duration_s",
    ):
        assert getattr(defaults, field) == getattr(DRIFT_DEFAULTS, field), field
    assert DriftMeasureConfig().provisional is True

    # And the bounds, on both doors.
    for door in (DriftMeasureConfig, MeasureDrift.Params):
        with pytest.raises(ValidationError):
            door(dwell_pair_ratio=1.0)  # the extrapolation divides by T_b - T_a
        # A ratio the ESTIMATOR would refuse is refused here instead, where it
        # costs nothing: 1.1 would otherwise load clean and spend two frames of
        # dose before `drift_from_dwell_pair`'s own bar fired. The bar is a
        # field beside the ratio so the two cannot come apart.
        with pytest.raises(ValidationError, match="under min_dwell_pair_ratio"):
            door(dwell_pair_ratio=1.1)
        with pytest.raises(ValidationError, match="under min_dwell_pair_ratio"):
            door(dwell_pair_ratio=4.0, min_dwell_pair_ratio=8.0)
        with pytest.raises(ValidationError):
            door(min_dwell_pair_ratio=1.0)
        with pytest.raises(ValidationError):
            door(frame_residual_max_rad=0.0)  # a bar of zero refuses every frame
        with pytest.raises(ValidationError):
            door(scan_calibration_sigma=-1e-3)
        with pytest.raises(ValidationError):
            door(flyback_s=-1e-3)
        with pytest.raises(ValidationError):
            door(max_field_mismatch=0.0)
        with pytest.raises(ValidationError):
            door(max_acquire_overhead_s=0.0)
        with pytest.raises(ValidationError):
            door(frame_route_min_duration_s=-1.0)


def test_an_undeclared_flyback_never_reaches_the_single_frame_route(stack: Stack) -> None:
    """The hazard the single frame's gate exists for, on a column that has one.

    A twin with a real 1 ms flyback: every line costs 9.192 ms where a run
    that has not been told reads 8.192, and what one frame measures is a phase
    slope per ROW, so its velocity comes out by exactly that ratio — 1.1221
    predicted, 1.1236 measured: +112.4 pm/s against a truth of +100, behind a
    sigma of 0.96. Nothing in that route can see it, which is why the gate is
    on the table and not on the answer.

    So `auto` on this column takes the pair — nearly immune, because a flyback
    common to both frames cancels in the extrapolation's ``T_b - T_a``, and it
    needs nothing declared — and takes the single frame only once the flyback
    is declared measured.

    The reference here is earned by a pair that WAS told the flyback, and that
    is not a detail: the pair's reference is an extrapolation to zero line
    period, so one earned under an assumed ``T_line`` is only valid with that
    same assumption. Earned with the flyback ignored and used with it
    declared, this same field measures +88.6 pm/s — the two errors are equal
    and opposite, and mixing the assumptions is what leaves one standing. So
    the reference travels with its own period and a mismatch is refused by
    name, which is the first of the two closures at the end of this test.

    The second is the pair's own clock, which costs nothing: it already holds
    two frames' start times, and the gap between them contradicts a flyback
    declared away. That is the only check anything here has on a flyback that
    is declared and WRONG — the velocity scales by T_true / T_declared and the
    horizon scales with it, so the correction is right, the fit residual moves
    by 0.02 pm and the witness residual gets SMALLER. What is not a hazard is
    a wrong declaration used consistently: a reference earned under it and
    used under it cancels exactly, which is the same algebra read backwards.
    """
    twin, _store, engine = stack(flyback_s=1e-3)
    # The knob this test measures against, read back off the twin that was
    # actually built: `TwinNoiseConfig` takes pydantic's extra="ignore".
    assert twin._config.noise.delays_the_line
    earned = engine.run(MeasureDrift(), {**HEADLINE, "flyback_s": 1e-3}).summary
    assert earned["method"] == "dwell_pair"
    armed = {**HEADLINE, "scan_calibration_sigma": 1e-3, **earned["reference"]}

    # Everything the single frame needs except the flyback: `auto` sends it to
    # the pair and says which of the three was missing. Measured (+99.3,
    # -49.7) pm/s; the bound is 5 pm/s, 6.7x the worse component.
    undeclared = engine.run(MeasureDrift(), armed).summary
    assert undeclared["method"] == "dwell_pair"
    assert "no measured flyback" in undeclared["method_reason"]
    assert abs(undeclared["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(undeclared["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 5e-12

    # Declared, and the same field answers from one frame: measured (+100.1,
    # -49.8) pm/s, so the same 5 pm/s bound carries 20x.
    declared = engine.run(MeasureDrift(), {**armed, "flyback_s": 1e-3}).summary
    assert declared["method"] == "single_frame"
    assert declared["line_period_s"] == pytest.approx(HEADLINE_LINE_PERIOD_S + 1e-3)
    assert abs(declared["vx_m_per_s"] - DRIFT_M_PER_S[0]) < 5e-12
    assert abs(declared["vy_m_per_s"] - DRIFT_M_PER_S[1]) < 5e-12

    # And the failure to avoid: the same reference under a flyback declared
    # ZERO measures +112.4 pm/s at a sigma of 0.96. Both roads to it are
    # closed, and the two closures are different statements.
    #
    # The reference's own period closes the first, before anything is
    # acquired: it was earned at 9.192 ms and this run scans at 8.192, and a
    # reference used under another period scales the answer by the ratio.
    before = twin.get_beam_shift()
    with pytest.raises(RecipeError, match="earned at a line period of"):
        engine.run(MeasureDrift(), {**armed, "method": "single_frame", "flyback_s": 0.0})
    assert (twin.get_beam_shift().x, twin.get_beam_shift().y) == (before.x, before.y)

    # The instrument's clock closes the second, at no extra dose: the pair's
    # two frames started 0.912 s further apart than the declared line period
    # accounts for — 0.4 s of the twin's own acquire overhead plus 512 lines
    # of the millisecond that was declared away — against the 0.6 s bar. With
    # the flyback declared right the same number is 0.4000 s and the earning
    # run above passed, which is the other half of this assertion.
    with pytest.raises(RecipeError, match="does not agree with the declared flyback"):
        engine.run(MeasureDrift(), {**HEADLINE, "method": "dwell_pair", "flyback_s": 0.0})
    after = twin.get_beam_shift()
    assert (after.x, after.y) == (before.x, before.y)
    assert twin.get_stage().x == pytest.approx(0.0, abs=1e-15)
