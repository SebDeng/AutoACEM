"""The tilt tableau: B2 from the defocus a tilt induces, on the twin's quantised tilt.

Three bands. The **pure** one is exact arithmetic on data that obeys the
relation, in milliseconds. The **scripted** one drives
`plans.steps.tilt_tableau` against a column that is a dictionary — no
instrument, no store — and is where the step's contract is pinned: every write
bounded, the WHOLE tilt fitted (aperture plus residual, because chi cannot tell
them apart), and the column put back on all three axes it touched. The **twin**
one is ONE test, it is marked `slow`, and its cost is DECLARED rather than
discovered: **175 to 205 s**, measured over four runs on two machines -- a band
and not a digit, for the reason DESIGN section 3.13 gives for the same class of
measurement: machine state alone moves it by about 15 %. One scan after the
aperture moves costs 12.05 s against 1.4 ms for a repeat at that same tilt,
because the moved aperture invalidates the renderer's signal-stack cache, and a
five-tilt tableau is fifteen such renders on top of a 15 mrad-headroom S-matrix
build. That cost is itself the finding that makes the CBED fit the primary and
this the cross-check (DESIGN section 3.19), so it is not a cost to be optimised
away here -- it is the measurement.

The S-matrix at `beam_tilt_headroom_rad = 15e-3` is 191 beams and 0.328 GiB
(DESIGN section 3.18); the fixture closes the twin so it does not outlive the
module.
"""

from __future__ import annotations

import cmath
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.aberration import ZemlinFit, zemlin_b2
from autoacem.config import TwinBackendConfig, TwinNoiseConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import ScanSettings
from autoacem.physics.aberrations import Aberrations, chi, rotate_aberrations, wavelength_m
from autoacem.plans import (
    Acquire,
    Bound,
    Compute,
    PlanDriver,
    Read,
    Scope,
    Set,
    Stash,
    tilt_tableau,
)
from autoacem.plans.messages import Msg
from autoacem.plans.testing import run_scripted
from autoacem.recipes.engine import RecipeContext

FIELD_M = 4e-9
SIZE_PX = 128
HEADROOM_RAD = 15e-3
#: The scanned plane's tilt quantum on the shipped 8 x 5 cell at `f = 4`:
#: lambda*f/L per axis, 6.607 mrad in x and 6.103 in y (DESIGN section 3.18).
#: Literals on purpose -- asking for a round number would leave a sub-quantum
#: residual in chi and quietly change what is being measured, and a test that
#: read the quantum off a frame would pass whatever the kernel did to it.
QX_RAD, QY_RAD = 6.607e-3, 6.103e-3
CROSS_RAD = ((0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0), (0.0, QY_RAD), (0.0, -QY_RAD))


# -- band 1: the relation, inverted exactly ---------------------------------


def test_the_relation_inverts_exactly_on_data_that_obeys_it() -> None:
    # vertex(tau) = vertex(0) - 4 Re(B2 tau) - R |tau|^2, which is LINEAR in
    # (vertex(0), B2.x, B2.y, R) -- so the tableau is one least-squares solve
    # and not an optimiser.
    b2 = complex(40e-9, -15e-9)
    round_term = 1.2e-6
    zero = -0.17e-9
    tilts = list(CROSS_RAD)
    defocus = [
        zero - 4.0 * (b2.real * tx - b2.imag * ty) - round_term * (tx * tx + ty * ty)
        for tx, ty in tilts
    ]
    fit = zemlin_b2(tilts, defocus)
    assert isinstance(fit, ZemlinFit)
    assert fit.b2_m == pytest.approx(b2, abs=1e-15)
    assert fit.round_term_m == pytest.approx(round_term, rel=1e-9)
    assert fit.defocus_at_zero_m == pytest.approx(zero, abs=1e-15)
    assert fit.residual_m < 1e-18
    assert fit.tilts == 5


def test_a_tableau_that_cannot_separate_its_own_unknowns_is_refused() -> None:
    with pytest.raises(ValueError, match="one defocus per tilt"):
        zemlin_b2([(0.0, 0.0), (QX_RAD, 0.0)], [0.0])
    with pytest.raises(ValueError, match="at least four"):
        zemlin_b2([(0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0)], [0.0, 1e-9, -1e-9])
    with pytest.raises(ValueError, match="cannot separate"):
        # Four tilts all on one axis leave B2.y and the round term degenerate
        # with each other on that axis alone.
        zemlin_b2(
            [(0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0), (2 * QX_RAD, 0.0)],
            [0.0, 1e-9, -1e-9, 2e-9],
        )


def test_zero_tilt_dependence_reads_zero_b2() -> None:
    fit = zemlin_b2(list(CROSS_RAD), [-0.17e-9] * 5)
    assert abs(fit.b2_m) < 1e-15
    assert abs(fit.round_term_m) < 1e-9


def test_a_tableau_with_no_spare_tilt_reports_no_error_bar() -> None:
    """Four tilts determine four unknowns exactly, so there is no scatter.

    A zero sigma there would be a precision claim made out of nothing, which
    is the failure DESIGN section 3.19 spends a page on. `focus_parabola`
    answers NaN when `repeats = 1` for the same reason.
    """
    tilts = [(0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0), (0.0, QY_RAD)]
    defocus = [-0.17e-9 - 4.0 * 40e-9 * tx for tx, _ in tilts]
    fit = zemlin_b2(tilts, defocus)
    assert fit.tilts == 4
    assert fit.b2_m.real == pytest.approx(40e-9, rel=1e-9)
    assert np.isnan(fit.b2_sigma_m[0]) and np.isnan(fit.b2_sigma_m[1])
    assert np.isnan(fit.round_sigma_m)
    assert np.isnan(fit.residual_m)


# -- band 2: the step's contract, against a column that is a dictionary ------


@dataclass(frozen=True)
class _Record:
    extra: dict[str, Any]


@dataclass(frozen=True)
class _ScriptedFrame:
    """Just enough Frame for `focus_parabola` and `tilt_tableau` to read."""

    data: np.ndarray
    metadata: _Record


@dataclass
class _ScriptedColumn:
    """A column with a known `B2`, splitting its tilt exactly as the twin does.

    The metric is answered analytically from the state, so the whole step runs
    in milliseconds and the arithmetic under test is the STEP's, not a
    renderer's: the peak of the metric sits at the defocus that CANCELS the
    tilt-induced one, which is the sign the whole tableau turns on.

    **And the induced defocus comes from the FULL tilt**, aperture plus
    residual, because that is what the kernel does: `probe_coefficients`
    evaluates chi at `omega = lambda g + tau_residual` over a beam set whose
    lit disc `Beams.at_tilt` has centred on `tau_aperture`, so inside the disc
    `omega = nu + tau_aperture + tau_residual`. Verified against `chi` itself
    (`test_the_induced_defocus_is_the_whole_tilts_and_not_the_apertures`).
    A column defining its vertex from the aperture alone would assert the
    step's assumption instead of testing it.

    `rotation_rad` turns the grain, because the beam lattice the tilt is
    quantised on is the CRYSTAL's: a column-frame request goes into the
    crystal's frame, lands on a lattice point there, and comes back out
    (`adapters/wave_renderer.py`'s `_crystal_frame` / `beam_tilt_split`).
    """

    b2_m: complex
    round_term_m: float
    quantum_rad: tuple[float, float]
    rotation_rad: float = 0.0
    curvature: float = -1.2e17
    state: dict[str, float] = field(default_factory=dict)
    seen: list[Msg] = field(default_factory=list)
    scopes: list[tuple[str, dict[str, float]]] = field(default_factory=list)

    def split_rad(self) -> tuple[complex, complex, complex]:
        """`(request, aperture, residual)` in the COLUMN's frame."""
        request = complex(
            self.state.get("control.beam_tilt.x", 0.0),
            self.state.get("control.beam_tilt.y", 0.0),
        )
        crystal = request * cmath.exp(-1j * self.rotation_rad)
        qx, qy = self.quantum_rad
        landed = complex(round(crystal.real / qx) * qx, round(crystal.imag / qy) * qy)
        aperture = landed * cmath.exp(1j * self.rotation_rad)
        return request, aperture, request - aperture

    def vertex_m(self) -> float:
        full = self.split_rad()[0]  # = aperture + residual, by construction
        return -4.0 * (self.b2_m.real * full.real - self.b2_m.imag * full.imag) - (
            self.round_term_m * (full.real * full.real + full.imag * full.imag)
        )

    def respond(self, msg: Msg) -> Any:
        self.seen.append(msg)
        if isinstance(msg, Read):
            return self.state.setdefault(msg.axis.label, 0.0)
        if isinstance(msg, Set):
            self.state[msg.axis.label] = msg.value
            return None
        if isinstance(msg, Acquire):
            request, aperture, residual = self.split_rad()
            return [
                _ScriptedFrame(
                    data=np.zeros((2, 2)),
                    metadata=_Record(
                        {
                            "beam_tilt_rad": (request.real, request.imag),
                            "beam_tilt_aperture_rad": (aperture.real, aperture.imag),
                            "beam_tilt_residual_rad": (residual.real, residual.imag),
                        }
                    ),
                )
            ] * len(msg.detectors)
        if isinstance(msg, Stash):
            return f"scripted-{msg.prefix}"
        if isinstance(msg, Scope):
            # Faithful to `plans/driver.py`: open reads every listed axis and
            # close writes back what it read. Without it this band could not
            # see the restore the step now owns.
            if msg.action == "open":
                self.scopes.append(
                    (
                        msg.label,
                        {
                            axis.label: self.state.setdefault(axis.label, 0.0)
                            for axis in msg.touches
                        },
                    )
                )
            else:
                _label, base = self.scopes.pop()
                self.state.update(base)
            return None
        if isinstance(msg, Compute):
            if msg.label == "metric":
                offset = self.state.get("defocus", 0.0) - self.vertex_m()
                return 1.0 + self.curvature * offset * offset
            return msg.fn(*msg.args, **dict(msg.kwargs))
        return None


def _tableau(column: _ScriptedColumn, **overrides: Any) -> ZemlinFit:
    kwargs: dict[str, Any] = {
        "tilts_rad": CROSS_RAD,
        "settings": ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4),
        "detector": "HAADF",
        "step_m": 2e-9,
        "repeats": 2,
        "prefix": "zemlin",
        "bound": Bound(lo=-20e-9, hi=20e-9, reason="the test's own window"),
    }
    kwargs.update(overrides)
    _messages, fit = run_scripted(tilt_tableau(**kwargs), column.respond)
    return fit


#: An OFF-LATTICE cross: with a 5 mrad quantum every one of these requests
#: lands on the ±5 mrad aperture, so aperture and full tilt are 20 to 32 %
#: apart and a step that divided by the wrong one is caught by the ratio.
OFF_LATTICE_RAD = ((0.0, 0.0), (4e-3, 0.0), (-4e-3, 0.0), (0.0, 3.8e-3), (0.0, -3.8e-3))


def test_the_tableau_divides_by_the_whole_tilt_and_not_by_the_part_that_moved_the_disc() -> None:
    """Aperture plus residual, because that is the tilt chi actually saw.

    The quantised part moves the lit disc and the remainder stays in
    `chi(omega + tau)`; both shift the effective defocus and the image cannot
    tell them apart. So a tableau that divided the vertex shift by
    `beam_tilt_aperture_rad` alone would report a `B2` scaled by
    aperture/full — here 5 / 4 = 1.25 in x and 5 / 3.8 = 1.32 in y — and the
    second half of this test is the arithmetic that proves the first half
    would catch it.
    """
    column = _ScriptedColumn(
        b2_m=complex(40e-9, -15e-9), round_term_m=1.2e-6, quantum_rad=(5e-3, 5e-3)
    )
    fit = _tableau(column, tilts_rad=OFF_LATTICE_RAD)
    assert fit.b2_m == pytest.approx(complex(40e-9, -15e-9), abs=1e-13)
    assert fit.round_term_m == pytest.approx(1.2e-6, rel=1e-6)
    # The evidence it carries is the tilt it DIVIDED BY, which is the full one.
    assert [tx for tx, _ty, _v in fit.probes] == pytest.approx([t[0] for t in OFF_LATTICE_RAD])
    assert [ty for _tx, ty, _v in fit.probes] == pytest.approx([t[1] for t in OFF_LATTICE_RAD])

    apertures = ((0.0, 0.0), (5e-3, 0.0), (-5e-3, 0.0), (0.0, 5e-3), (0.0, -5e-3))
    against_the_aperture = zemlin_b2(list(apertures), [v for _x, _y, v in fit.probes])
    # 4 / 5 = 0.80 in x and 3.8 / 5 = 0.76 in y: the same vertices fitted
    # against the apertures return (+32.0, -11.4) nm for a (+40, -15) truth --
    # 20 % and 24 % out, ten times the 2 % bar below.
    assert abs(against_the_aperture.b2_m.real - 40e-9) > 0.02 * 40e-9
    assert abs(against_the_aperture.b2_m.imag + 15e-9) > 0.02 * 15e-9


def test_a_turned_grain_moves_the_aperture_off_axis_and_the_answer_not_at_all() -> None:
    """The tableau answers in the frame its tilts were COMMANDED in.

    The beam lattice is the crystal's, so on a turned grain a column-frame
    request lands on an aperture that is neither the right length nor the
    right direction — here (6.607, 0) mrad becomes (+8.976, +0.582). The full
    tilt is still the request, `4 Re(B2 tau)` is a scalar, and the answer comes
    back in the column's frame with no rotation applied to it. A step dividing
    by the aperture would report a `B2` both rotated and rescaled, which is
    what the `B2.y` assertion below is for.
    """
    truth = complex(40e-9, -15e-9)
    column = _ScriptedColumn(
        b2_m=truth,
        round_term_m=0.0,
        quantum_rad=(QX_RAD, QY_RAD),
        rotation_rad=0.8104849,
    )
    # What this grain does to the +x arm of the cross, checked before the run
    # so the assertion is not reading a column the scope has already restored.
    column.state["control.beam_tilt.x"] = QX_RAD
    request, aperture, residual = column.split_rad()
    assert abs(aperture) == pytest.approx(8.995e-3, rel=1e-3), "36 % longer than asked for"
    assert aperture.imag == pytest.approx(0.582e-3, rel=1e-2), "and off the commanded axis"
    assert abs(residual) == pytest.approx(2.442e-3, rel=1e-2), "a third of the request, in chi"
    assert request == pytest.approx(aperture + residual, abs=1e-15)
    column.state.clear()

    fit = _tableau(column)
    assert fit.b2_m == pytest.approx(truth, abs=1e-13)


def test_the_camera_frames_answer_turns_into_the_columns_by_the_grains_own_angle() -> None:
    """The one line DESIGN section 3.19's two-frame table rests on.

    `adapters/wave_renderer.py`'s `_crystal_frame` renders
    `rotate_aberrations(column, +rotation)`, so what the CAMERA measures is
    that — and the map back is `rotate_aberrations(camera, -rotation)`, which
    is what `scripts/measure_aberration_envelope.py` applies before comparing
    the two routes. Pinned here because nothing under `tests/` imports that
    script.
    """
    rotation = 0.8104849
    column = Aberrations(b2_m=complex(40e-9, 0.0), a1_m=complex(0.7e-9, -0.7e-9))
    camera = rotate_aberrations(column, rotation)
    assert camera.b2_m == pytest.approx(column.b2_m * cmath.exp(1j * rotation), abs=1e-18)
    back = rotate_aberrations(camera, -rotation)
    assert back.b2_m == pytest.approx(column.b2_m, abs=1e-18)
    assert back.a1_m == pytest.approx(column.a1_m, abs=1e-18)
    # And the sign is the load-bearing half: turning the WRONG way lands
    # 51.6 nm away on a 40 nm truth, which is larger than the answer.
    wrong_way = rotate_aberrations(camera, rotation).b2_m
    assert abs(wrong_way - column.b2_m) > abs(column.b2_m)


def test_the_induced_defocus_is_the_whole_tilts_and_not_the_apertures() -> None:
    """The premise, checked against `chi` rather than against a comment.

    `autoacem_optics/wave/probe.py` evaluates chi at `omega = lambda g + residual` over
    a beam set whose lit disc is centred on the aperture, so inside the disc
    `omega = nu + aperture + residual`. Fit the quadratic-in-`nu` part and the
    defocus it induces is `4 Re(B2 (aperture + residual))` — including the row
    where the aperture does not move at all and the column still acquires
    0.480 nm of defocus.
    """
    lam = wavelength_m(80e3)
    ab = Aberrations(b2_m=complex(40e-9, 0.0))
    axis = np.linspace(-30e-3, 30e-3, 9)
    nx, ny = np.meshgrid(axis, axis)
    inside = np.hypot(nx, ny) <= 30e-3
    x, y = nx[inside], ny[inside]
    design = np.stack([np.ones_like(x), x, y, x * x + y * y, x * x - y * y, 2 * x * y], axis=1)

    def induced_c1_m(aperture: float, residual: float) -> float:
        phase = chi(nx + aperture + residual, ny, ab, lam)
        solution, *_ = np.linalg.lstsq(design, phase[inside], rcond=None)
        return float(solution[3]) / (np.pi / lam)

    for aperture, residual in ((6.6071e-3, -1e-7), (6.6071e-3, -2.6071e-3), (0.0, 3e-3)):
        assert induced_c1_m(aperture, residual) == pytest.approx(
            4.0 * 40e-9 * (aperture + residual), rel=1e-6
        )
    # The clincher, stated as its own assertion: an unmoved aperture still
    # costs 0.480 nm, where the aperture-only model predicts exactly zero.
    assert induced_c1_m(0.0, 3e-3) == pytest.approx(0.48e-9, rel=1e-6)


def test_a_tableau_puts_the_defocus_back_where_it_found_it() -> None:
    """The bracket ends at centre + step; the step's own scope undoes that."""
    column = _ScriptedColumn(b2_m=40e-9, round_term_m=0.0, quantum_rad=(QX_RAD, QY_RAD))
    column.state["defocus"] = 3e-9
    _tableau(column)
    assert column.state["defocus"] == pytest.approx(3e-9)
    assert column.state["control.beam_tilt.x"] == pytest.approx(0.0)
    assert column.state["control.beam_tilt.y"] == pytest.approx(0.0)


def test_the_step_the_vertices_were_measured_at_travels_with_the_answer() -> None:
    """75 pm of step is 2.8 nm of `B2` at one quantum, so it is provenance."""
    column = _ScriptedColumn(b2_m=40e-9, round_term_m=0.0, quantum_rad=(QX_RAD, QY_RAD))
    fit = _tableau(column, step_m=2e-9)
    assert fit.step_m == pytest.approx(2e-9)
    assert zemlin_b2(list(CROSS_RAD), [0.0, 1e-9, -1e-9, 0.5e-9, -0.5e-9]).step_m != fit.step_m


def test_every_write_a_tableau_makes_is_bounded_before_it_lands() -> None:
    """Tilt writes included -- the axis the bracket's bound cannot cover.

    A defocus window is in metres and a tilt window in radians, so one Bound
    cannot serve both; the step derives the tilt's from the tableau it was
    handed unless the caller declares one.
    """
    column = _ScriptedColumn(b2_m=40e-9, round_term_m=0.0, quantum_rad=(QX_RAD, QY_RAD))
    _tableau(column)
    writes = [msg for msg in column.seen if isinstance(msg, Set)]
    assert writes, "a tableau that writes nothing measured nothing"
    assert all(msg.bound is not None for msg in writes)
    tilt_writes = [msg for msg in writes if msg.axis.label.startswith("control.beam_tilt")]
    assert len(tilt_writes) == 2 * len(CROSS_RAD)
    for msg in tilt_writes:
        assert msg.bound is not None
        assert msg.bound.lo == pytest.approx(-QX_RAD)
        assert msg.bound.hi == pytest.approx(QX_RAD)


def test_a_declared_tilt_window_is_the_one_that_is_used() -> None:
    column = _ScriptedColumn(b2_m=40e-9, round_term_m=0.0, quantum_rad=(QX_RAD, QY_RAD))
    _tableau(column, tilt_bound=Bound(lo=-1e-3, hi=1e-3, reason="a window of the caller's"))
    tilt_writes = [
        msg
        for msg in column.seen
        if isinstance(msg, Set) and msg.axis.label.startswith("control.beam_tilt")
    ]
    # The length first: `all()` over an empty list is green, so without this a
    # tableau that stopped writing tilts at all would pass the line below.
    assert len(tilt_writes) == 2 * len(CROSS_RAD)
    assert all(msg.bound is not None and msg.bound.hi == pytest.approx(1e-3) for msg in tilt_writes)


def test_a_tilt_set_that_cannot_answer_is_refused_before_any_beam_time() -> None:
    """The refusal reads only the tilts, so it costs no frame at all."""
    column = _ScriptedColumn(b2_m=40e-9, round_term_m=0.0, quantum_rad=(QX_RAD, QY_RAD))
    with pytest.raises(ValueError, match="cannot separate"):
        _tableau(column, tilts_rad=((0.0, 0.0), (QX_RAD, 0.0), (-QX_RAD, 0.0), (2 * QX_RAD, 0.0)))
    assert not [msg for msg in column.seen if isinstance(msg, Acquire)]


# -- band 3: the twin ---------------------------------------------------------


def _twin_config() -> TwinBackendConfig:
    knobs: dict[str, Any] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (8, 5),
        # The unturned grain: the tableau answers in the COLUMN's frame and the
        # injected truth is written in it, so a rotation would only add a
        # comparison this test is not the place for (the sweep does it).
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.005,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "probe_current_a": 30e-12,
        "camera_length_m": 0.140,
        "smatrix_interpolation": 4,
        "beam_tilt_headroom_rad": HEADROOM_RAD,
        "time_scale": 0.0,
    }
    config = TwinBackendConfig(noise=TwinNoiseConfig(), **knobs)  # type: ignore[arg-type]
    # TwinBackendConfig takes pydantic's DEFAULT extra="ignore", so a knob
    # misspelled above is SILENTLY DROPPED -- and a dropped headroom is a
    # phase-only tilt, which would move no disc and read B2 = 0 all day.
    for name, value in knobs.items():
        assert getattr(config, name) == value, (
            f"{name!r} never reached the config — extra='ignore' dropped it"
        )
    return config


@pytest.fixture(scope="module")
def tilted_twin() -> Iterator[TwinMicroscope]:
    twin = TwinMicroscope(_twin_config())
    twin.set_field_of_view(FIELD_M)
    yield twin
    # 0.328 GiB of S-matrix; a module that leaves it resident makes the next
    # file's build compete with it for memory.
    twin.close()


@pytest.mark.slow
def test_b2_shows_up_in_the_defocus_a_tilt_induces(
    tilted_twin: TwinMicroscope, tmp_path: Path
) -> None:
    twin = tilted_twin
    twin.set_control_value("B2.x", 40e-9)
    twin.set_control_value("B2.y", 0.0)
    # The twin boots a micron out; the tableau brackets whatever centre it
    # READS, so the centre is put where the injected truth says focus is.
    twin.set_defocus(0.0)
    driver = PlanDriver(
        RecipeContext(
            microscope=twin,
            datastore=DataStore(tmp_path),
            events=EventBus(),
            data_keys=[],
            recipe_name="test",
        )
    )

    def plan() -> Any:
        return (
            yield from tilt_tableau(
                tilts_rad=CROSS_RAD,
                settings=ScanSettings(size_px=SIZE_PX, dwell_time_s=1e-4),
                detector="HAADF",
                step_m=2e-9,
                repeats=2,
                prefix="zemlin",
                bound=Bound(lo=-10e-9, hi=10e-9, reason="the test's own window"),
            )
        )

    fit = driver.drive(plan())
    # Measured (DESIGN section 3.19 table 12): the vertex moves -1.3464 nm per
    # x quantum against a textbook -1.0571, so the recovered |B2| comes back
    # 27 % HIGH -- 50.95 nm for an injected 40. The bound is 60 %, which is 2.2x
    # the measured error, and table 15 measures the bias going the OTHER way
    # (-4.7 %) on a turned grain at the same applied magnitude -- which is why
    # the bound is two-sided and wide, and why this is a cross-check rather
    # than a second measurement.
    assert abs(fit.b2_m) == pytest.approx(40e-9, rel=0.60)
    # ...and it is on the RIGHT AXIS, which is the half a cross-check is for.
    # B2.y reads +0.482 nm against a 0.2-0.5 nm floor measured on two cells
    # with nothing on the column at all (table 12b), so this bound is on the
    # ratio: 0.0095 measured against 0.20, a margin of 21x.
    assert fit.b2_m.real > 0.0
    assert abs(fit.b2_m.imag) < 0.20 * abs(fit.b2_m.real)
    # The round channel is NOT a clean C3 here: with C3 = 0 on the column it
    # still reads a nonzero |tau|^2 term (+2566 nm per squared radian, which is
    # +0.112 nm at one x quantum), because the same tilt induces 0.529 nm of
    # astigmatism and that reshapes the metric curve the parabola is fitted to.
    # Reported, never promised -- hence the name, and hence an assertion that
    # it is nonzero rather than one that it is C3.
    # A magnitude and not just "nonzero": an lstsq output is never bit-exactly
    # zero, so `!= 0.0` cannot fail and a mutant that stopped fitting the
    # |tau|^2 column at all would still pass it. Two draws through this test
    # read +2566 and +2994 nm per squared radian; 500 nm/rad^2 is 5.1x under
    # the smaller of them, which is where a lower bound's margin belongs.
    assert fit.round_term_m > 500e-9
    assert fit.step_m == pytest.approx(2e-9)
    # The step's own scope put the column back: a tableau leaves no tilt on a
    # column somebody else is about to use, and no defocus either.
    assert twin.get_control_value("beam_tilt.x") == pytest.approx(0.0)
    assert twin.get_control_value("beam_tilt.y") == pytest.approx(0.0)
    assert twin.get_defocus() == pytest.approx(0.0)
