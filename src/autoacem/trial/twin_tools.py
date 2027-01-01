"""The four standalone tools on the twin: one world for a whole trial (DESIGN §3.35, piece 7).

``autoacem trial`` calls each tool's own command line (``tools.py``). Told ``--backend sim``, a
tool alone runs on its own simulator: a specimen, a stage and a probe that the twin and the
other three tools know nothing of. Then nothing a step does could make a later step fail.

Here each tool's ``--backend sim`` is the twin instead. Every tool already speaks to its column
through a small interface of its own (frames, the stage, the focus, the corrector), and its
simulator is one implementation of it. This module holds another for each, on the trial's one
:class:`~autoacem.adapters.twin.TwinMicroscope`, and puts it where the tool's command line
looks for its simulator, for the length of one call. The tool's code is its own, unchanged: its
checks, its arithmetic, its record. Only what answers it is different.

**How it is put there.** By name, from outside: while a call runs, the simulator's class or
opener in the tool's ``cli`` module is this module's. No file of any tool is changed for it,
because the tools are what the column runs on. The cost is that this module knows four names inside
the tools (:data:`_DOORS`); ``tests/test_trial_on_twin.py`` fails if one of them moves.

**Only on a twin.** :func:`caller` refuses anything that is not a ``TwinMicroscope``, and the
site's config already refuses a tool's simulator off the twin (``tools.check``). A tool's
record says ``twin`` as its backend's label.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import weakref
import zlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from ..adapters import twin_dose, twin_kikuchi
from ..adapters.twin import TwinMicroscope
from ..instrument.types import CameraSettings, OpticalMode, ScanSettings, StagePosition
from . import tools
from .tools import ToolRefused, ToolReply

if TYPE_CHECKING:
    from pathlib import Path

UM = 1e-6

#: How many times each tool has been opened on each twin: the count its next seed is drawn with
#: (:func:`_opening_seed`). Kept beside the twin, for as long as the twin lives, and not in the
#: tool's files, which a trial's steps each open afresh.
_OPENINGS: weakref.WeakKeyDictionary[TwinMicroscope, dict[str, int]] = weakref.WeakKeyDictionary()


def _opening_seed(twin: TwinMicroscope, tool: str, base: int | None) -> int:
    """The seed for this opening of ``tool``'s own randomness on ``twin``.

    A trial's steps each open a tool afresh with the config's ``--seed``, so a seed passed
    through would make every opening draw the same noise: two tableaus would agree to the last
    digit, and measuring twice would earn nothing. Here each opening draws its own, from the
    world's seed, the tool, how many times the tool has been opened on this twin, and the tool's
    ``--seed`` as a base (none counts as 0). The same world run the same way draws the same
    seeds; two openings draw two. Stable across processes (``SeedSequence``, a CRC of the name;
    not Python's salted ``hash``)."""
    counts = _OPENINGS.setdefault(twin, {})
    count = counts.get(tool, 0)
    counts[tool] = count + 1
    entropy = [
        int(twin._built_config.seed) % 2**64,
        zlib.crc32(tool.encode("utf-8")),
        count,
        int(base or 0) % 2**64,
    ]
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])


def _book_tableau(twin: TwinMicroscope, seconds: float) -> None:
    """A tableau's beam time on the field it measures, booked as a scan of that field for that
    time is (``TwinMicroscope.acquire_stem_frames``): in the dose account, the twin's probe
    current for ``seconds`` over the field (kind ``tableau``, imaging); and where imaging damages
    (``dose_from_imaging``), in the sputtering ledger and the contamination it grows."""
    cos_a, cos_b = twin._tilt_cosines()
    fov = float(twin._fov_m)
    cx = float(twin._stage.x) + twin._beam_shift.x
    cy = float(twin._stage.y) + twin._beam_shift.y
    twin._book_dose(
        "tableau", *twin._on_specimen(cx, cy), fov / cos_b, fov / cos_a,
        twin_dose.electrons(twin.current_probe_current(), seconds),
        round=False,
    )  # fmt: skip
    if twin._dose_damages("tableau"):
        half = fov / 2.0
        deposited = (cx - half, cy - half, cx + half, cy + half, seconds / fov**2)
        twin._dose_rects.append(deposited)
        twin._grow_contamination(rect=deposited)


class _OnTwin:
    """What every tool's column has in common, on the twin."""

    label = "twin"

    def __init__(self, twin: TwinMicroscope) -> None:
        self.twin = twin

    # -- time: the twin's own clock, which every acquisition and move already advances ----------

    def clock(self) -> float:
        return float(self.twin.twin_time_s)

    def sleep(self, seconds: float) -> None:
        self.twin._advance_clock(max(float(seconds), 0.0))

    wait = sleep

    # -- the beam -------------------------------------------------------------------------------

    def blank(self) -> None:
        self.twin.blank_beam()

    def unblank(self) -> None:
        self.twin.unblank_beam()

    def is_blanked(self) -> bool | None:
        return bool(self.twin.is_beam_blanked())

    # -- frames ---------------------------------------------------------------------------------

    def haadf(self, px: int, dwell_s: float, detector: str = "HAADF") -> np.ndarray:
        """One frame of the present field. As on the column, a frame opens the beam and leaves
        it open; the tool blanks after. The rows are AutoACEM's, which are the tools'."""
        self.twin.unblank_beam()
        frames = self.twin.acquire_stem_frames(
            ScanSettings(size_px=int(px), dwell_time_s=float(dwell_s)), [detector]
        )
        return np.asarray(frames[0].data).astype(np.uint16)

    # -- the stage ------------------------------------------------------------------------------

    def stage_um(self) -> dict[str, float]:
        at = self.twin.get_stage()
        return {"x": at.x / UM, "y": at.y / UM, "z": at.z / UM}

    def tilt_deg(self) -> dict[str, float]:
        at = self.twin.get_stage()
        return {"alpha": math.degrees(at.alpha), "beta": math.degrees(at.beta or 0.0)}

    def limits(self) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
        read = self.twin.get_stage_limits()
        travel = {k: (read[k][0] / UM, read[k][1] / UM) for k in ("x", "y", "z") if k in read}
        tilts = {
            k: (math.degrees(read[k][0]), math.degrees(read[k][1]))
            for k in ("alpha", "beta")
            if k in read
        }
        return travel, tilts

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        """A relative x, y move. Only the axes asked for are sent, as the tools' column does."""
        at = self.twin.get_stage()
        target: dict[str, float] = {}
        if dx_um:
            target["x"] = at.x + dx_um * UM
        if dy_um:
            target["y"] = at.y + dy_um * UM
        if target:
            self.twin.move_stage(StagePosition(**target))

    def state_words(self) -> dict[str, Any]:
        mode = self.twin.get_optical_mode()
        return {
            "optical_mode": "Stem" if mode == OpticalMode.STEM else "Tem",
            "vacuum": str(self.twin.get_vacuum_state()),
            "valves": "Opened" if self.twin.get_column_valves() == "open" else "Closed",
        }

    # -- a tool closes its column when it is done; the twin is the trial's ----------------------

    def close(self) -> None:
        pass

    def save(self, path: Path) -> None:
        """A simulator keeps its state in a file between calls. The twin keeps its own."""


class TwinStemnav(_OnTwin):
    """stemnav's column (``stemnav.backends.Backend``): frames, the field, relative moves."""

    def state(self) -> Any:
        from stemnav.backends import ColumnState

        travel, tilts = self.limits()
        return ColumnState(
            **self.state_words(),
            scan_rotation_rad=0.0,
            field_nm=float(self.twin.get_field_of_view()) * 1e9,
            stage_um=self.stage_um(),
            tilt_deg=self.tilt_deg(),
            stage_limits_um={k: v for k, v in travel.items() if k in ("x", "y")},
            tilt_limits_deg=tilts,
            blanked=self.is_blanked(),
        )

    def set_field(self, field_nm: float) -> None:
        self.twin.set_field_of_view(float(field_nm) * 1e-9)

    def scan(self, px: int, dwell_s: float, detector: str) -> np.ndarray:
        return self.haadf(px, dwell_s, detector)


class TwinStemfocus(_OnTwin):
    """stemfocus's column (``stemfocus.backends.column.Column``): frames, the objective, Z."""

    def frame(self, size_px: int, dwell_s: float, detector: str) -> np.ndarray:
        return self.haadf(size_px, dwell_s, detector)

    def objective_m(self) -> float:
        return float(self.twin.get_defocus())

    def set_objective(self, value_m: float) -> None:
        self.twin.set_defocus(float(value_m))

    def z_m(self) -> float:
        return float(self.twin.get_stage().z)

    def move_z_by(self, delta_m: float) -> None:
        self.twin.move_stage(StagePosition(z=self.z_m() + float(delta_m)))

    def z_limits_m(self) -> tuple[float, float] | None:
        low, high = self.twin.get_stage_limits()["z"]
        return (float(low), float(high))

    def xy_m(self) -> list[float]:
        at = self.twin.get_stage()
        return [float(at.x), float(at.y)]

    def field_m(self) -> float:
        return float(self.twin.get_field_of_view())

    def set_field(self, field_m: float) -> None:
        self.twin.set_field_of_view(float(field_m))

    def readiness(self, detector: str) -> dict[str, tuple[bool, str]]:
        words = self.state_words()
        inserted = str(self.twin.get_detector_insertion(detector))
        return {
            "STEM mode": (words["optical_mode"] == "Stem", words["optical_mode"]),
            "column valves open": (words["valves"] == "Opened", words["valves"]),
            "vacuum ready": (words["vacuum"].casefold() == "ready", words["vacuum"]),
            f"{detector} inserted": (inserted.casefold() == "inserted", inserted),
        }


class TwinZonewalk(_OnTwin):
    """zonewalk's column (``zonewalk.backends.Backend``): looks, the park, tilts, Z, frames.

    A park is Velox's, from the top left of its display; the twin's is a fraction of a frame,
    whose rows run the other way (``zonewalk.geometry``).
    """

    def state(self) -> Any:
        from zonewalk.backends import ColumnState

        travel, tilts = self.limits()
        u, v = self.twin.get_paused_probe_position()
        return ColumnState(
            **self.state_words(),
            scan_rotation_rad=0.0,
            field_nm=float(self.twin.get_field_of_view()) * 1e9,
            park=(float(u), 1.0 - float(v)),
            stage_um=self.stage_um(),
            tilt_deg=self.tilt_deg(),
            stage_limits_um=travel,
            blanked=self.is_blanked(),
            haadf_inserted=self.haadf_inserted(),
            screen_inserted=str(self.twin.get_screen_position()).casefold() == "inserted",
            tilt_limits_deg=tilts,
        )

    def set_park(self, x: float, y: float) -> None:
        self.twin.set_paused_probe_position(float(x), 1.0 - float(y))

    def camera_frame(self) -> tuple[np.ndarray, float]:
        return twin_kikuchi.panel(self.twin)

    def flucam_frame(self, exposure_s: float) -> np.ndarray:
        look = self.twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=float(exposure_s)))
        return np.clip(np.asarray(look.data), 0.0, 65535.0).astype(np.uint16)

    def haadf_inserted(self) -> bool | None:
        return str(self.twin.get_detector_insertion("HAADF")).casefold() == "inserted"

    def retract_haadf(self) -> None:
        self.twin.set_detector_inserted("HAADF", False)

    def insert_haadf(self) -> None:
        self.twin.set_detector_inserted("HAADF", True)

    def scan(self, px: int, dwell_s: float) -> np.ndarray:
        return self.haadf(px, dwell_s)

    def move_z(self, dz_um: float) -> None:
        self.twin.move_stage(StagePosition(z=float(self.twin.get_stage().z) + float(dz_um) * UM))

    def tilt(self, alpha_deg: float | None = None, beta_deg: float | None = None) -> None:
        if alpha_deg is not None:
            self.twin.move_stage(StagePosition(alpha=math.radians(float(alpha_deg))))
        if beta_deg is not None:
            self.twin.move_stage(StagePosition(beta=math.radians(float(beta_deg))))


#: The stigmator's metres of A1 per vendor unit, for probetune's fine tune (its simulator's
#: scenario).
_STIG_M_PER_UNIT = 1.6e-6


class TwinProbetuneColumn(_OnTwin):
    """probetune's column (``probetune.backends.column.ImagingColumn``): the blanker, the
    field, and for a fine tune frames, the stigmator and the objective."""

    can_image = True

    def __init__(self, twin: TwinMicroscope) -> None:
        super().__init__(twin)
        self.stig = [0.0, 0.0]
        #: Set by the gateway that holds this column; the twin needs neither.
        self.renderer: Any = None
        self.moved: Any = None

    @property
    def blanked(self) -> bool:
        return bool(self.twin.is_beam_blanked())

    def field_of_view_m(self) -> float | None:
        return float(self.twin.get_field_of_view())

    def set_field_of_view_m(self, value: float) -> None:
        self.twin.set_field_of_view(float(value))

    def acquire_frame(self, size_px: int, dwell_s: float) -> np.ndarray:
        return self.haadf(size_px, dwell_s)

    def stigmator(self) -> tuple[float, float]:
        return self.stig[0], self.stig[1]

    def set_stigmator(self, x: float, y: float) -> None:
        self.stig = [float(x), float(y)]
        self.twin.set_control_value("A1.x", _STIG_M_PER_UNIT * float(x))
        self.twin.set_control_value("A1.y", _STIG_M_PER_UNIT * float(y))

    def defocus_m(self) -> float:
        return float(self.twin.get_defocus())

    def set_defocus_m(self, value: float) -> None:
        self.twin.set_defocus(float(value))


def _probe_truth(twin: TwinMicroscope) -> dict[str, complex]:
    """What a tableau would measure if it had no noise: the twin's whole probe, in the
    corrector's own terms. C1 is the focus the specimen sees (the objective, the height and
    the corrector's own C1), A1 has the stigmator in it, and so on."""
    probe = twin._probe_aberrations()
    held = twin.corrector_state() or {}
    truth = {term: complex(*value) for term, value in held.items()}
    truth.update(
        C1=complex(probe.c1_m, 0.0), A1=complex(probe.a1_m), B2=complex(probe.b2_m),
        A2=complex(probe.a2_m), C3=complex(probe.c3_m, 0.0), S3=complex(probe.s3_m),
        A3=complex(probe.a3_m), B4=complex(probe.b4_m), D4=complex(probe.d4_m),
        A4=complex(probe.a4_m),
    )  # fmt: skip
    return truth


def tableau_noise_scale(twin: TwinMicroscope) -> float:
    """How much noisier a tableau is now than probetune's profile says (DESIGN §3.47): its noise
    is photon noise, measured at ``tableau.noise_current_pa``, so at the probe current now it
    is the square root of their ratio. A preset without the fact leaves the profile's."""
    if "tableau.noise_current_pa" not in twin.facts:
        return 1.0
    measured_at = float(twin.facts.value("tableau.noise_current_pa")) * 1e-12
    return math.sqrt(measured_at / float(twin.current_probe_current()))


def _twin_gateway(twin: TwinMicroscope) -> type:
    """probetune's simulated CEOS gateway, with the twin's probe as what it measures and the
    twin's corrector as what it writes.

    **Kept from probetune:** how a tableau errs. Its noise for each term at an exposure, what
    a Fast tableau folds into its low orders, and each call's duration are measurements of
    this column's corrector, and they are probetune's (its scenario and profile). The noise's
    seed is the twin's: each opening draws its own from the world (``_opening_seed``), so two
    tableaus differ and the same world run the same way repeats them. Its size is the twin's
    current's: the profile's at the current it was measured at, by the square root elsewhere
    (``tableau_noise_scale``, DESIGN §3.47), so a tableau at gun lens 1 is cleaner than one at
    gun lens 4.

    **The twin's:** the state. A measurement is of the probe the twin has now. A write goes to
    the twin's corrector by the response probetune measured (a term moves by its gain times
    what was sent), and the first write after a reload is kicked by the twin itself. Whether
    the beam reaches the specimen is the twin's one rule (its ``tableau`` row), and a tableau's
    beam time is booked on its field as a scan's is (``_book_tableau``).

    **Added:** a tableau needs something amorphous in the beam. With the field on crystal, on
    the grid's metal or in vacuum the corrector says what CEOS's does of a frame it cannot
    read: "Image contrast too low". On the tool's own simulator a tune could not fail for
    being in the wrong place.
    """
    from probetune.backends.ceos_rpc import CeosRpcError
    from probetune.backends.sim import SimGateway

    class TwinGateway(SimGateway):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["path"] = None  # the twin keeps the state
            super().__init__(*args, **kwargs)

        @property
        def state(self) -> dict[str, complex]:
            return _probe_truth(twin)

        @state.setter
        def state(self, value: dict[str, complex]) -> None:
            # The simulator starts from its scenario's file; the twin started from its own
            # config, and only a loaded alignment file replaces it.
            if getattr(self, "_ready", False):
                twin.set_corrector_state({k: (v.real, v.imag) for k, v in value.items()})

        @property
        def now_s(self) -> float:
            return float(twin.twin_time_s)

        @now_s.setter
        def now_s(self, value: float) -> None:
            pass

        @property
        def kicked(self) -> bool:
            return bool(twin._corrector_kicked)

        @kicked.setter
        def kicked(self, value: bool) -> None:
            pass

        def _spend(self, seconds: float) -> None:
            twin._advance_clock(float(seconds))

        def _save(self) -> None:
            pass

        def reload(self) -> None:
            twin.reload_alignment()

        def start_crystal(self) -> None:
            """The simulator's shortcut onto a crystal after a tune. On the twin the stage
            goes there."""

        def inject(self, values: Any) -> None:
            # A disturbance put into the corrector, not a write the operator made: the write
            # log names it so, and it stays off the operator's event bus.
            held = twin.corrector_state() or {}
            for term, extra in values.items():
                now = complex(*held.get(term, (0.0, 0.0))) + complex(extra)
                held[term] = (now.real, now.imag)
            with twin.acting_as("inject"):
                twin.set_corrector_state(held)

        def _noise(self, term: str, sigma: Any, ratio: float = 1.0) -> complex:
            # Photon noise at the twin's probe current now (DESIGN §3.47).
            return super()._noise(term, sigma, ratio * tableau_noise_scale(twin))

        def _measure(self, kind: str, seconds: float) -> dict[str, Any]:
            self._spend(seconds)
            # Whether the beam reaches the specimen is the twin's one rule, its "tableau" row
            # (``twin_states.BEAM_RULES``): the high tension, the valves and the blanker.
            if not twin._beam_reaches_specimen("tableau"):
                raise CeosRpcError(-32000, "Image contrast too low")
            # The probe was on the field for the tableau's time, whatever is under it.
            _book_tableau(twin, seconds)
            at = getattr(twin._sample, "thickness_at", None)
            if at is not None:
                here = twin.stage_pose()
                crystal_nm, deposit_nm, opaque = at(here.x_m, here.y_m)
                if opaque or deposit_nm <= 0.0 or crystal_nm > 0.0:
                    raise CeosRpcError(-32000, "Image contrast too low")
            return self._tableau(kind)

        def _write(self, name: str, value: list[float]) -> dict[str, Any]:
            self._spend(self.scenario.write_s)
            vx, vy = value[0], value[1] if len(value) > 1 else 0.0
            gain = self.scenario.gain.get(name, self.profile.gain.get(name, 1.0))
            twin.correct_aberration(name, gain * vx, gain * vy)
            self.writes += 1
            return {"applied": name}

        def __call__(self, method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
            if not twin._states.gateway_up:
                # The gateway not running (DESIGN §3.37): its port refuses.
                raise ConnectionRefusedError(
                    10061, "No connection could be made because the target machine actively refused it"
                )
            reply = super().__call__(method, params, timeout_s)
            if method == "getInfo":
                reply["host"] = "twin"
            return reply

    return TwinGateway


def _probetune_opener(twin: TwinMicroscope, kept: Callable[..., Any]) -> Callable[..., Any]:
    def open_sim(
        profile: Any,
        paths: Any,
        *,
        scenario: Any = "sim_acem_reload",
        seed: int | None = None,
        speed: float | None = None,
        exposure_s: float | None = None,
        fresh: bool = False,
        stop_file: Any = None,
    ) -> Any:
        # As probetune's own ``session.open_sim`` builds its simulator, with the twin's column
        # and gateway in the simulator's place.
        from dataclasses import replace

        from probetune import session
        from probetune.backends.sim import Scenario

        policy = replace(profile.policy, measure="on", writes="on", semantics="compensate", knobs="on")
        column = TwinProbetuneColumn(twin)
        # The tableau's noise: this opening's own draw from the world (``_opening_seed``).
        drawn = _opening_seed(twin, "probetune", seed)
        gateway = _twin_gateway(twin)(
            Scenario.load(scenario), profile, column, seed=drawn, exposure_s=exposure_s, speed=speed
        )
        gateway._ready = True
        if fresh:
            gateway.reload()
        corrector = session.CeosCorrector(
            policy, gateway, session.Ledger(paths.ledger), before_call=session._stop_door(stop_file)
        )
        corrector.clock = gateway.clock
        corrector.gateway = gateway
        return session.Backends(corrector, column, "twin")

    return open_sim


class _Loader:
    """Stands where a tool's simulator class stands: ``load`` gives the twin's column."""

    def __init__(self, make: Callable[[], Any]) -> None:
        self._make = make

    def load(self, *args: Any, **kwargs: Any) -> Any:
        return self._make()


def _stemfocus_opener(twin: TwinMicroscope, kept: Callable[..., Any]) -> Callable[..., Any]:
    def open_sim(profile: Any, scenario: Any = "sim_pt_cap", *, seed: int | None = 0) -> Any:
        # The simulator's scenario carries the policy a column that can harm nothing runs
        # under (it may drive, within its Z window and its dose). The twin runs under it too.
        profile, _ = kept(profile, scenario, seed=seed)
        return profile, TwinStemfocus(twin)

    return open_sim


#: For each tool: the name in its ``cli`` module that opens its simulator, and what stands
#: there on the twin, given the twin and what stood there. What a tool must keep for this to
#: work is these names. A tool's ``--seed`` seeds only its simulator's noise. On the twin
#: stemnav's and zonewalk's simulators are never built and stemfocus's is built only for its
#: profile and dropped, so their seeds reach nothing; probetune's gateway answers on the twin,
#: and draws its seed from the world (``_opening_seed``).
_DOORS: dict[str, tuple[str, Callable[[TwinMicroscope, Any], Any]]] = {
    "stemnav": ("SimColumn", lambda twin, kept: _Loader(lambda: TwinStemnav(twin))),
    "stemfocus": ("open_sim", _stemfocus_opener),
    "zonewalk": ("SimColumn", lambda twin, kept: _Loader(lambda: TwinZonewalk(twin))),
    "probetune": ("open_sim", _probetune_opener),
}


@contextlib.contextmanager
def on_twin(twin: TwinMicroscope, tool: str) -> Iterator[None]:
    """While open, ``tool``'s ``--backend sim`` is the twin."""
    if not isinstance(twin, TwinMicroscope):
        raise ToolRefused(
            f"{tool} can be put on the twin only: this microscope is a {type(twin).__name__}"
        )
    if tool not in _DOORS:
        raise ToolRefused(f"{tool} has no column on the twin yet (DESIGN §3.35, piece 7)")
    name, stand_in = _DOORS[tool]
    module = importlib.import_module(f"{tool}.cli")
    if not hasattr(module, name):
        raise ToolRefused(
            f"{tool}.cli has no {name}: the tool changed where it opens its simulator, and "
            "trial/twin_tools.py has to follow"
        )
    kept = getattr(module, name)
    setattr(module, name, stand_in(twin, kept))
    try:
        yield
    finally:
        setattr(module, name, kept)


def caller(twin: TwinMicroscope) -> Callable[[str, list[str]], ToolReply]:
    """A tool runner for ``TrialContext``: each tool's own command line, on the twin."""

    def call(tool: str, argv: list[str]) -> ToolReply:
        with on_twin(twin, tool):
            return tools.call(tool, argv)

    return call


__all__ = [
    "TwinProbetuneColumn",
    "TwinStemfocus",
    "TwinStemnav",
    "TwinZonewalk",
    "caller",
    "on_twin",
    "tableau_noise_scale",
]
