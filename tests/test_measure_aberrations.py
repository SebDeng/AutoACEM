"""The aberration recipe on the twin: measured, framed, and keeping nothing.

Twin-only and seeded. Every corrector write in this file is a TEST injecting a
known truth; the recipe itself writes no aberration control at all:
it only measures.

Cost: the diffraction path is direct multislice and needs no S-matrix, so the
three exposures of a series cost ~0.25 s; the fit is what costs, and the runs
below use stride 4 except where an odd term is asserted. Two twins are built,
one per grain rotation the file needs, and each is shared by every test that
wants it -- the shape `tests/test_aberration_twin.py` uses, for the reason it
gives: a fresh twin per test rebuilds a sample nothing asked to change.
Cost has a second half since the lattice check landed: every run now takes one
SCANNED frame first, and a scan needs the S-matrix (~6 s once per twin) and a
fresh supercell render (~4.8 s) for every DISTINCT corrector state -- a repeat
at a state already rendered is 1.3 ms. That carries the file from 58 s to
93 s, past the minute, so it is marked `slow`; the alternative was dropping a
test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import ABERRATION_DEFAULTS, AberrationMeasureConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.physics.aberrations import Aberrations, rotate_aberrations
from autoacem.recipes import RECIPES, MeasureAberrations
from autoacem.recipes.engine import Engine

pytestmark = pytest.mark.slow

TRUTH = Aberrations(c1_m=1.0e-9, a1_m=complex(0.7e-9, -0.7e-9))

#: Every knob this file sets on the twin, in one place, so the guard in
#: `_config` can check that each of them landed.
_OPTICS: dict[str, object] = {
    "physics": "wave",
    "sample": "mos2",
    "seed": 42,
    "supercell": (8, 5),
    "rotation_rad": 0.0,
    "vacancy_fraction": 0.005,
    "ht_v": 80e3,
    "aperture_rad": 30e-3,
    "probe_current_a": 30e-12,
    "camera_length_m": 0.140,
    "time_scale": 0.0,
}


def _config(**overrides: object) -> TwinBackendConfig:
    knobs = {**_OPTICS, **overrides}
    config = TwinBackendConfig(**knobs)  # type: ignore[arg-type]
    # TwinBackendConfig takes pydantic's DEFAULT extra="ignore", so a knob
    # misspelled above is SILENTLY DROPPED and every number below would then
    # be measured on a twin nobody configured.
    for name, value in knobs.items():
        assert getattr(config, name) == value, (
            f"{name!r} never reached the config — extra='ignore' dropped it"
        )
    return config


#: The recipe's lattice check reads a SCANNED frame, so the twin has to be at
#: atomic resolution for there to be a lattice in it: 4 nm over 128 px is
#: 31.25 pm per pixel, where MoS2's 3.160 A translation is 10.11 px. The twin's
#: own default field is 2 um -- 15.6 nm per pixel -- where no lattice exists at
#: any dose, and the recipe refuses by name rather than reporting a number.
FIELD_M = 4e-9


@pytest.fixture(scope="module")
def twin() -> TwinMicroscope:
    """The unturned grain: the pattern and the corrector share one frame."""
    scope = TwinMicroscope(_config())
    scope.set_field_of_view(FIELD_M)
    return scope


@pytest.fixture(scope="module")
def turned_twin() -> TwinMicroscope:
    """A twin whose camera is turned 0.8105 rad from its corrector.

    `camera_rotation_rad` is the twin's stand-in for a column's unmeasured
    camera-to-corrector rotation. The grain is drawn from the seed as the
    shipped config does (`rotation_rad=None`, 0.8105 rad on seed 42), and the
    camera is turned by the SAME angle, so the patterns are bit for bit the
    ones every number in this file was measured on.
    """
    scope = TwinMicroscope(_config(rotation_rad=None, camera_rotation_rad=0.8105))
    scope.set_field_of_view(FIELD_M)
    return scope


def _engine(twin: TwinMicroscope, tmp_path: Path) -> Engine:
    return Engine(twin, DataStore(tmp_path), EventBus())


def _inject(twin: TwinMicroscope, truth: Aberrations) -> None:
    """The ONLY corrector writes in this file: a test putting a known truth on.

    It CLEARS first, and that is not tidiness. The twins are module-scoped, so
    what one test leaves on the column the next one inherits: the odd-terms
    test below leaves B2 = (40, 20) and A2 = (-30, 50) nm, and measured with
    those still on, the C1+A1 test's errors go from 0.009-0.215 / 0.028-0.147
    nm to 0.300-0.533 / 0.234-0.297 -- 89 % and 85 % of its own bounds, so its
    stated 2.8x and 2.4x margins would silently become ~1.1x if the file were
    reordered. Writing every control in `Aberrations()` first costs nothing and
    makes each test's column its own.
    """
    for name, value in Aberrations().to_controls().items():
        if name != "C1":
            twin.set_control_value(name, value)
    twin.set_defocus(truth.c1_m)
    for name, value in truth.to_controls().items():
        if name != "C1":
            twin.set_control_value(name, value)


def _params(**overrides: object) -> MeasureAberrations.Params:
    base: dict[str, object] = {
        "stride": 4,
        "fit_b2": False,
        "fit_a2": False,
        "measure_azimuth": False,
    }
    base.update(overrides)
    return MeasureAberrations.Params(**base)


def test_the_recipe_measures_c1_and_a1_and_keeps_nothing(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    _inject(twin, TRUTH)
    before = twin.snapshot()
    summary = _engine(twin, tmp_path).run(MeasureAberrations(), _params()).summary
    # Measured THROUGH THIS RECIPE at stride 4 and 10 ms: over five draws the
    # C1 error ran +0.009 to +0.215 nm and |A1 - truth| 0.028 to 0.147 nm, and
    # four further draws through this harness read up to +0.301 nm of C1 error.
    # The bounds are 0.6 and 0.35 nm -- 1.99x and 2.4x the worst draw seen.
    # (DESIGN section 3.19 table 4 measured the same row at the shipped stride
    # 2 over three draws: C1 bias +0.182 nm, A1 bias +0.037 / -0.054 nm -- 37
    # to 78 pm over the ladder.)
    assert abs(summary["c1_m"] - TRUTH.c1_m) < 0.6e-9
    assert abs(complex(summary["a1_x_m"], summary["a1_y_m"]) - TRUTH.a1_m) < 0.35e-9
    # It MEASURES. Nothing is kept, nothing was written, and the column is
    # exactly where the run found it.
    assert MeasureAberrations.keep_on_success == frozenset()
    after = twin.snapshot()
    assert after.defocus_m == pytest.approx(before.defocus_m, abs=1e-15)
    assert after.extra["aberrations"] == before.extra["aberrations"]
    # ...and the summary says which frame the answer is in, unprompted.
    assert summary["frame"] == "pattern"
    assert summary["pattern_rotation_rad"] == 0.0
    assert summary["frame_rotation_rad"] == 0.0
    # ...and NOTHING verified that frame, which the summary says in the same
    # breath as it says the frame. `frame_verified` is False in every summary
    # this recipe can produce, exactly like `ht_verified` below: declaring
    # `pattern_rotation_rad` TURNS the answer, it does not measure the angle.
    assert summary["frame_verified"] is False
    assert summary["sigma"]["C1"] > 0.0
    assert "B2.x" not in summary["sigma"]  # held, so no error bar
    assert summary["converged"] is True
    # ...and what it ASSUMED, beside what it measured. `ht_verified` is False
    # on every run this recipe can make, and the lattice was False on every
    # run until the image-plane check landed. From the DIFFRACTION plane
    # nothing checks the lattice's SCALE -- the azimuth scan checks the order
    # set's angle only -- so with `verify_lattice` off an 11 % error in
    # lattice_a_m is absorbed into a C1 that is 72 of its own sigma wrong
    # (module docstring). A caller reading the summary alone must be able to
    # see which lattice the answer rests on.
    assert summary["lattice_a_m"] == pytest.approx(ABERRATION_DEFAULTS.lattice_a_m)
    assert summary["ht_v"] == pytest.approx(ABERRATION_DEFAULTS.ht_v)
    assert summary["shells"] == ABERRATION_DEFAULTS.shells
    # The image plane checked the lattice the diffraction plane rests on: one
    # HAADF frame before the series, and `lattice_periods` read 3.159-3.165 A
    # against the declared 3.160 over the corrector states this file uses.
    # 1 % is 6x the worst of those errors.
    assert summary["lattice_verified"] is True
    assert summary["lattice_a_measured_m"] == pytest.approx(3.160e-10, rel=0.01)
    assert summary["frames"] == 1 + 3  # the lattice frame, then the series
    # The VOLTAGE is not checked and cannot be: only the product lambda|g|
    # reaches the geometry and the fringe frequency has lambda cancelled out.
    assert summary["ht_verified"] is False
    assert summary["azimuth_measured"] is False
    # The shipped probe current is 0.0 ("not measured"), so the dose reads
    # zero while the twin's ledger still charges three points. The summary
    # says which of the two zeros this is.
    assert summary["dose_e"] == 0.0
    assert summary["dose_note"] == "probe current not measured"


def test_the_answer_is_in_the_cameras_frame_and_the_rotation_says_so(
    turned_twin: TwinMicroscope, tmp_path: Path
) -> None:
    # The camera is turned by `camera_rotation_rad` from the corrector, so a
    # fit against the pattern returns rotate_aberrations(column_truth,
    # +rotation). (The crystal's own rotation no longer reaches the camera
    # frame; the fixture turns both by seed 42's 0.8105 rad so the patterns
    # are the ones this file's numbers were measured on.)
    assert turned_twin._wave is not None
    rotation = float(turned_twin._config.camera_rotation_rad)
    assert rotation == pytest.approx(0.8105, abs=0.001)
    assert float(turned_twin._wave._sample.rotation_rad) == pytest.approx(rotation, abs=0.001)
    _inject(turned_twin, TRUTH)

    raw = _engine(turned_twin, tmp_path).run(MeasureAberrations(), _params()).summary
    turned = rotate_aberrations(TRUTH, rotation)
    # Measured over three draws on this twin: |A1 - turned truth| is 0.210 to
    # 0.237 nm, so the 0.5 nm bound is 2.1x the worst. It is wider than the
    # unturned twin's 0.35 for a reason worth writing down -- the rotated
    # truth is a different A1, and the fit's magnitude bias (DESIGN section
    # 3.19 table 5: |A1| reads LOW on 46 of the 48 rows at 10 and 100 ms, by
    # about 0.07-0.11 nm, which is 20 % at |A1| = 0.5 nm and 4 % at 2 nm --
    # an offset rather than a scale error) is a larger absolute error on it.
    assert abs(complex(raw["a1_x_m"], raw["a1_y_m"]) - turned.a1_m) < 0.5e-9
    # ...and NOT the column-frame truth, which is 1.435 nm away from the
    # rotated one. Measured |A1 - column truth| 1.204 to 1.405 nm; the 0.8 nm
    # LOWER bound sits 1.5x under the worst of the three, which is where a
    # lower bound's margin belongs.
    assert abs(complex(raw["a1_x_m"], raw["a1_y_m"]) - TRUTH.a1_m) > 0.8e-9

    # Declaring the rotation turns the answer back into the corrector's frame.
    fixed = (
        _engine(turned_twin, tmp_path / "b")
        .run(MeasureAberrations(), _params(pattern_rotation_rad=rotation))
        .summary
    )
    # Measured 0.098 to 0.149 nm over three draws; 0.35 nm is 2.3x the worst.
    assert abs(complex(fixed["a1_x_m"], fixed["a1_y_m"]) - TRUTH.a1_m) < 0.35e-9
    assert fixed["frame"] == "corrector"
    assert fixed["frame_rotation_rad"] == pytest.approx(rotation)
    # ...and the corrector's frame is still a DECLARATION. Nothing on either
    # run read the angle back off the column, so the flag is False on both --
    # the one that used the rotation and the one that did not.
    assert raw["frame_verified"] is False
    assert fixed["frame_verified"] is False
    # C1 is round: `rotate_aberrations` does not touch it, so the declared
    # rotation cannot move it and both runs answer inside one envelope. They
    # are NOT bit-identical, and that is the shared twin talking rather than
    # the rotation: two runs draw two independent Poisson series off one noise
    # stream. Measured over three pairs of runs, the C1 error on this twin is
    # +0.063 to +0.298 nm raw and -0.109 to +0.394 nm declared, so 0.9 nm is
    # 2.3x the worst of those six. It is wider than the unturned twin's 0.6
    # because there are six more draws of the same +0.17 nm bias behind it,
    # not because C1 is worse in kind here.
    assert abs(raw["c1_m"] - TRUTH.c1_m) < 0.9e-9
    assert abs(fixed["c1_m"] - TRUTH.c1_m) < 0.9e-9


def test_the_azimuth_is_measured_rather_than_assumed(twin: TwinMicroscope, tmp_path: Path) -> None:
    _inject(twin, TRUTH)
    summary = (
        _engine(twin, tmp_path).run(MeasureAberrations(), _params(measure_azimuth=True)).summary
    )
    # The crystal is at azimuth 0 in its own frame, and the set repeats every
    # 60 degrees, so both ends are right. Measured: the scan's minimum lands
    # on 0.0 degrees, and 6 degrees is 2.4x the scan's own 2.5 degree step.
    found = np.degrees(summary["azimuth_rad"]) % 60.0
    assert min(found, 60.0 - found) < 6.0
    # And the contrast is reported, because a scan that found nothing looks
    # exactly like one that found something until you read it. Measured
    # 0.1096 here; the 0.02 lower bound is 5.5x under it.
    assert summary["azimuth_contrast"] > 0.02


def test_a_lattice_that_is_not_there_is_refused_rather_than_answered(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    # A lattice far enough from this sample's puts the whole order set where
    # the pattern has no fringes, no azimuth explains it better than any other,
    # and the scan's contrast collapses. That is the refusal that catches a
    # probe that is not on a crystal.
    #
    # WHICH lattice matters, and how wrong it has to be is not obvious.
    # Measured through this code on the twin's own 10 ms series, contrast
    # against declared lattice constant:
    #
    #   316 pm (the truth) : 0.1096 at 0.0 deg
    #   730 pm (2.3x)      : 0.0519 at 0.0 deg
    #   1000 pm (3.2x)     : 0.0109 at 0.0 deg
    #   1500 pm (4.7x)     : 0.0058 at 22.5 deg
    #
    # so a lattice 2.3x wrong does not collapse the contrast: a wrong |g|
    # along the RIGHT azimuth still lays its lunes across the real fringes and
    # reads half the true contrast. The scan measures an ANGLE, and it is the
    # angle that stops being findable -- at 1500 pm the best azimuth is 22.5
    # degrees, which is nothing, and 0.0058 is 3.4x under the 0.02 bar.
    #
    # TWO guards stand in front of that one now and this test names both.
    # `verify_lattice=False` steps past the image-plane check, which catches a
    # declaration this wrong FIRST and cheaply. What is left is the fit's own
    # C1 CAPTURE RANGE: a lattice 4.7x wrong moves the fringe frequency, the
    # C1 that fits it lands outside the coarse grid, and the grid's minimum
    # sits on an endpoint -- so the series is refused inside the fit, before
    # the recipe's four bounds are ever read. Measured here, that refusal
    # survives every search width worth trying: +-8, +-16 and +-32 nm all
    # land on the upper edge. The azimuth guard is therefore not reachable
    # through a wrong lattice any more, and
    # `test_an_azimuth_bar_a_good_series_cannot_clear_is_the_scans_own_refusal`
    # at the end of this file reaches it the only way left -- by asking for a
    # contrast a good run does not have. That test lives at the END because
    # this module shares one twin and one noise stream: an extra run in the
    # middle re-draws every series after it, and the bounds below were
    # measured on the draws this order produces.
    _inject(twin, TRUTH)
    with pytest.raises(RecipeError, match="outside this fit's C1 capture range"):
        _engine(twin, tmp_path).run(
            MeasureAberrations(),
            _params(
                measure_azimuth=True,
                verify_lattice=False,
                lattice_a_m=1.5e-9,
                min_azimuth_contrast=0.02,
            ),
        )


def test_a_series_that_never_moved_the_defocus_is_refused(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    _inject(twin, TRUTH)
    with pytest.raises(RecipeError, match="one defocus"):
        _engine(twin, tmp_path).run(MeasureAberrations(), _params(defocus_step_m=0.0))


def test_a_fit_that_ran_out_of_iterations_is_refused_rather_than_reported(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    # An unconverged fit is a snapshot of wherever Levenberg-Marquardt happened
    # to be standing, and it carries a sigma computed from that Jacobian --
    # a perfectly formed error bar around a number the optimiser had not
    # finished moving. `max_iterations` is the cheap deterministic way in, and
    # it is not a hypothetical: measured over 27 runs the loop takes 8 to 61
    # iterations, so `fit_aberrations`' own default of 60 refuses about one
    # run in twenty-seven -- which is why ABERRATION_DEFAULTS.max_iterations
    # is 300.
    _inject(twin, TRUTH)
    with pytest.raises(RecipeError, match="did not converge"):
        _engine(twin, tmp_path).run(MeasureAberrations(), _params(max_iterations=1))


def test_the_odd_terms_are_measured_when_they_are_asked_for(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    truth = Aberrations(
        c1_m=1.0e-9,
        a1_m=complex(0.7e-9, -0.7e-9),
        b2_m=complex(40e-9, 20e-9),
        a2_m=complex(-30e-9, 50e-9),
    )
    _inject(twin, truth)
    before = twin.dose_ledger()["points"]
    summary = (
        _engine(twin, tmp_path)
        .run(
            MeasureAberrations(),
            _params(stride=2, fit_b2=True, fit_a2=True, probe_current_a=30e-12),
        )
        .summary
    )
    # Measured through this recipe over SIX draws at stride 2 and 10 ms, on 45
    # and 58 nm injections: |B2 - truth| 0.12 / 1.21 / 1.63 / 2.82 / 2.91 /
    # 4.43 nm and |A2 - truth| 1.02 / 2.09 / 2.25 / 3.00 / 4.68 / 5.60. The
    # first three of each were this file's original three draws and the 10 nm
    # bound was written on them at a claimed 3.3x; three fresh draws reached
    # 5.60 on A2, which makes that claim 1.8x and the bound too tight to state
    # honestly. 10 nm is 2.3x B2's worst; A2 gets 15 nm, 2.7x its own.
    assert abs(complex(summary["b2_x_m"], summary["b2_y_m"]) - truth.b2_m) < 10e-9
    assert abs(complex(summary["a2_x_m"], summary["a2_y_m"]) - truth.a2_m) < 15e-9
    assert set(summary["sigma"]) == {"C1", "A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y"}
    # Dose is priced and reported, exactly as MeasureDrift prices its series:
    # three 10 ms exposures at 30 pA on ONE spot is 5.617e6 electrons. (The
    # plan's header note 10 says 5.6e5 -- an order of magnitude out, and this
    # is the arithmetic it was meant to be: 3 * 30e-12 * 1e-2 / 1.602e-19.)
    assert summary["dose_e"] == pytest.approx(5.617e6, rel=0.01)
    assert summary["dose_note"] is None  # the current WAS declared here
    # ...and the twin's own ledger carries the three points that spent it.
    assert twin.dose_ledger()["points"] - before == 3


@pytest.mark.parametrize(
    ("declared_pm", "note"),
    [
        # 1.11x wrong: the declaration that puts C1 out by 3.3 nm at 72 of its
        # own sigma at this recipe's defaults, with every diffraction-plane
        # guard that can see it green (module docstring). The guard normalises
        # by the DECLARED value, the way the
        # refusal message reports it, so this reads 9.7 % against the shipped
        # 5 % bar -- 1.94x over it. (Against the MEASURED 316 pm the same
        # error is 11 %, which is how the module docstring's ladder names it;
        # the two denominators differ and the code's is the declared one.)
        (350.0, "an 11 % error, which the pattern cannot see at all"),
        # 2.31x wrong: 56.7 % against the bar by the same denominator, 11.3x
        # over it.
        (730.0, "a 2.3x error"),
    ],
)
def test_a_lattice_the_image_disagrees_with_is_refused_before_any_exposure(
    twin: TwinMicroscope, tmp_path: Path, declared_pm: float, note: str
) -> None:
    """The image plane makes the check the diffraction plane cannot."""
    _inject(twin, TRUTH)
    before = twin.snapshot()
    exposures_before = twin.dose_ledger()["points"]
    with pytest.raises(RecipeError, match="the declared lattice constant is not"):
        _engine(twin, tmp_path).run(MeasureAberrations(), _params(lattice_a_m=declared_pm * 1e-12))
    # Refused BEFORE the camera: the ledger's points are stationary exposures,
    # and this run made none. It spent one scanned frame and stopped.
    assert twin.dose_ledger()["points"] == exposures_before, note
    after = twin.snapshot()
    assert after.defocus_m == pytest.approx(before.defocus_m, abs=1e-15)
    assert after.extra["aberrations"] == before.extra["aberrations"]


def test_a_view_with_no_lattice_in_it_is_refused_by_name(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    """`lattice_periods` returning nothing is a refusal, not a missing number.

    Widening the field to the twin's own 2 um default is 15.6 nm per pixel,
    where MoS2's 3.16 A translation is a fifth of a pixel and no dose recovers
    it. That is the same answer an amorphous film or a view off the specimen
    gives, and it has the same consequence: the disc overlaps this recipe fits
    are the crystal's own, so a run without a crystal has nothing to measure.
    Free, and it happens before any exposure.
    """
    _inject(twin, TRUTH)
    before_fov = twin.get_field_of_view()
    exposures_before = twin.dose_ledger()["points"]
    try:
        twin.set_field_of_view(2e-6)
        with pytest.raises(RecipeError, match="does not repeat under any translation"):
            _engine(twin, tmp_path).run(MeasureAberrations(), _params())
    finally:
        twin.set_field_of_view(before_fov)
    assert twin.dose_ledger()["points"] == exposures_before


def test_a_wrong_voltage_is_still_answered_because_nothing_can_check_it(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    """The hole that is left, pinned so it cannot close unnoticed.

    The scanned frame verifies |g|; nothing verifies lambda, because only their
    product reaches the geometry and the fringe frequency is C1|g| with lambda
    cancelled out. So a declared accelerating voltage 2x wrong is absorbed into
    a confident answer rather than refused, and the only honest thing to assert
    about a failure mode with no guard in front of it is that it happens and
    how big it is. If a future probe ever catches this, the test fails loudly
    and is where the change gets recorded.
    """
    _inject(twin, TRUTH)
    wrong_ht = _engine(twin, tmp_path).run(MeasureAberrations(), _params(ht_v=160e3)).summary
    # Measured +0.796 nm at a 0.078 nm sigma -- ten sigma, and a plausible
    # number rather than a wild one, which is what makes the HT a thing to read
    # off the column rather than to assume.
    #
    # The BOUND is not that draw. Six fresh draws of this same run read +0.437
    # to +0.946 nm, and one draw taken off a shifted position of this module's
    # shared noise stream read +0.280 -- so a 0.3 nm bound would be a
    # lower bound written on a single draw, and it would fail on a stream that
    # moves. 0.1 nm is 2.8x under the smallest of the seven, which is where a
    # lower bound's margin belongs.
    assert abs(wrong_ht["c1_m"] - TRUTH.c1_m) > 0.1e-9
    assert wrong_ht["ht_v"] == pytest.approx(160e3)
    assert wrong_ht["ht_verified"] is False
    # ...and the lattice check passed on the same run, which is the point: the
    # two are independent and only one of them is checkable.
    assert wrong_ht["lattice_verified"] is True


def test_the_outline_has_the_shape_of_the_run_and_acquires_nothing(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    before = twin.snapshot()
    outline = _engine(twin, tmp_path).outline(MeasureAberrations(), _params())
    # `PlanDriver.outline` returns {"acquisitions", "steps", "approximate", ...}
    # and a step is one Mark PHASE, not one message.
    assert outline["acquisitions"] == 1 + 3  # the lattice frame, then the series
    labels = [step["label"] for step in outline["steps"]]
    assert "lattice frame" in labels
    assert "aberration exposure" in labels
    # ...and the fit is a phase of its own, so a preview shows it even though
    # a preview cannot run it.
    assert "chi fit" in labels
    assert not outline["approximate"]
    # Nothing was written: an outline reads, it does not set.
    assert twin.snapshot().defocus_m == pytest.approx(before.defocus_m, abs=1e-15)
    assert twin.snapshot().extra["aberrations"] == before.extra["aberrations"]


def test_the_defaults_are_one_table_and_the_table_says_it_is_provisional() -> None:
    assert RECIPES["measure_aberrations"] is MeasureAberrations
    params = MeasureAberrations.Params()
    assert params.exposure_s == ABERRATION_DEFAULTS.exposure_s
    assert params.defocus_step_m == ABERRATION_DEFAULTS.defocus_step_m
    assert params.lattice_a_m == ABERRATION_DEFAULTS.lattice_a_m
    assert params.ht_v == ABERRATION_DEFAULTS.ht_v
    assert params.pattern_rotation_rad == ABERRATION_DEFAULTS.pattern_rotation_rad
    assert params.verify_lattice == ABERRATION_DEFAULTS.verify_lattice is True
    assert params.lattice_tolerance == ABERRATION_DEFAULTS.lattice_tolerance
    assert params.lattice_size_px == ABERRATION_DEFAULTS.lattice_size_px
    assert AberrationMeasureConfig().provisional is True
    assert "provisional" not in MeasureAberrations.Params.model_fields
    # Measure only: there is no way to ask this recipe to write the corrector.
    assert "correct" not in MeasureAberrations.Params.model_fields


def test_a_column_outside_the_c1_capture_range_is_refused_rather_than_answered(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    """The hole DESIGN section 3.19 named, closed by the grid's own minimum.

    At a truth of +12 nm every guard this recipe has is green -- the lattice
    is verified from the image plane at 316.1 pm, the overlap fraction and the
    azimuth contrast are the ones a good run has, `1 - R^2` is 0.87 against a
    0.995 bar and the fit converged -- and the answer is -5.30 nm with a
    0.11 nm sigma beside it: 17.3 nm out, 156 of its own sigma, and nothing in
    the summary says so. What catches it is neither the answer nor a bound on
    it but the COARSE GRID: the C1 search runs over +-4 nm and its minimum
    sits on the -4 nm endpoint, so the cost was still falling where the grid
    ran out and the defocus this column carries is outside the fit's capture
    range.

    The way in is the autofocus, not a wider grid, and the refusal says so.
    """
    _inject(twin, Aberrations(c1_m=12e-9, a1_m=complex(0.7e-9, -0.7e-9)))
    before = twin.snapshot()
    exposures_before = twin.dose_ledger()["points"]
    with pytest.raises(RecipeError, match="outside this fit's C1 capture range"):
        _engine(twin, tmp_path).run(MeasureAberrations(), _params())
    # It costs the series -- the grid cannot be read before the patterns are --
    # and it keeps nothing: the defocus the series walked goes back.
    assert twin.dose_ledger()["points"] - exposures_before == 3
    after = twin.snapshot()
    assert after.defocus_m == pytest.approx(before.defocus_m, abs=1e-15)
    assert after.extra["aberrations"] == before.extra["aberrations"]


def test_an_azimuth_bar_a_good_series_cannot_clear_is_the_scans_own_refusal(
    twin: TwinMicroscope, tmp_path: Path
) -> None:
    """The azimuth guard, reached the only way that is left to reach it.

    It was written for the probe that is not on a crystal, and the C1 capture
    refusal now stands in front of that case (see
    `test_a_lattice_that_is_not_there_is_refused_rather_than_answered`). What
    is still testable is the guard itself: the true lattice reads a contrast
    of 0.1096 to 0.1121 over the draws in this file, so a 0.15 bar is one no
    series here can clear and the refusal that fires is the azimuth scan's.

    Last in the file on purpose: this module shares one twin and one noise
    stream, and a run inserted earlier re-draws every series after it.
    """
    _inject(twin, TRUTH)
    with pytest.raises(RecipeError, match="no orientation of this lattice"):
        _engine(twin, tmp_path).run(
            MeasureAberrations(),
            _params(measure_azimuth=True, min_azimuth_contrast=0.15),
        )
