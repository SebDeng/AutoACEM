"""The TEM-mode surface: the ABC, the twin, the AutoScript calls.

The AutoScript half runs against a fake of the 1.18 object tree; no vendor
package and no column are needed.
"""

from __future__ import annotations

import math
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    AutoScriptBackendConfig,
    CetaDiffractionConfig,
    TwinBackendConfig,
    TwinTemConfig,
    TwinTemOpticsConfig,
)
from autoacem.errors import AdapterError, NotSupportedError, RecipeError, SafetyError
from autoacem.events import EventBus
from autoacem.instrument.microscope import TEM_DEFLECTORS, Microscope
from autoacem.instrument.types import BeamShift, CameraSettings, OpticalMode, StagePosition
from autoacem.plans.driver import PlanDriver
from autoacem.plans.messages import (
    Deflect,
    Intent,
    Move,
    ReadTem,
    SetTem,
    StageBound,
)
from autoacem.recipes.engine import RecipeContext
from autoacem.tem.door import Door, EStopEngaged, through_door

# -- the ABC ------------------------------------------------------------------


class _Bare(Microscope):
    """The smallest backend: every abstract method, nothing optional."""

    def describe(self): ...
    def list_stem_detectors(self):
        return []

    def get_optical_mode(self):
        return OpticalMode.TEM

    def set_optical_mode(self, mode): ...
    def get_field_of_view(self):
        return 1e-6

    def set_field_of_view(self, meters): ...
    def get_defocus(self):
        return 0.0

    def set_defocus(self, meters): ...
    def blank_beam(self): ...
    def unblank_beam(self): ...
    def is_beam_blanked(self):
        return True

    def get_stage(self):
        return StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=None)

    def move_stage(self, position, *, relative=False): ...
    def acquire_stem_frames(self, settings, detectors):
        return []

    def snapshot(self): ...
    def restore(self, snap, *, allow_mode_switch=False): ...
    def close(self): ...


def test_the_abc_refuses_every_tem_verb_by_default() -> None:
    mic = _Bare()
    for call in (
        mic.get_column_valves,
        lambda: mic.set_column_valves(True),
        mic.get_screen_position,
        mic.get_projector_mode,
        mic.list_magnifications,
        lambda: mic.set_magnification("SA 46000 x"),
        lambda: mic.get_tem_deflector("image_shift"),
        lambda: mic.set_aperture("SA", "40"),
        mic.list_camera_lengths,
        mic.get_holder_type,
    ):
        with pytest.raises(NotSupportedError):
            call()


def test_a_state_read_survives_a_raw_vendor_exception() -> None:
    class _Raw(_Bare):
        def get_column_valves(self) -> str:
            raise RuntimeError("proxy went away")

    state = _Raw().get_tem_state()
    assert state.unread["column_valves"] == "RuntimeError: proxy went away"
    assert state.blanked is True


def test_a_state_read_reports_what_it_cannot_read_instead_of_failing() -> None:
    state = _Bare().get_tem_state()
    assert state.optical_mode == "tem"
    assert state.blanked is True
    assert state.stage is not None and state.stage.beta is None
    assert "column_valves" in state.unread and "projector_mode" in state.unread
    assert state.deflectors == {} and state.apertures == {}


# -- the twin -------------------------------------------------------------------


def _twin(mode: OpticalMode = OpticalMode.TEM, **tem: Any) -> TwinMicroscope:
    twin = TwinMicroscope(TwinBackendConfig(tem=TwinTemConfig(**tem)))
    twin.set_optical_mode(mode)
    return twin


def test_the_twin_keeps_tem_state() -> None:
    twin = _twin()
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    twin.set_projector_mode("diffraction")
    twin.set_beam_stop("half")
    twin.set_aperture("SA", "40")
    twin.set_aperture_position("SA", 3e-6, -1e-6)
    twin.set_tem_deflector("image_shift", 2e-7, 0.0)
    state = twin.get_tem_state()
    assert state.unread == {}
    assert (state.column_valves, state.screen, state.projector_mode) == (
        "open",
        "inserted",
        "diffraction",
    )
    assert state.beam_stop == "half"
    assert state.apertures["SA"].state == "inserted" and state.apertures["SA"].selected == "40"
    assert state.apertures["SA"].position_m == (3e-6, -1e-6)
    assert state.deflectors["image_shift"] == (2e-7, 0.0)
    assert set(state.deflectors) == set(TEM_DEFLECTORS)
    assert state.holder == "DoubleTilt"


def test_each_aperture_slot_keeps_its_own_position() -> None:
    twin = _twin()
    twin.set_aperture("SA", "40")
    twin.set_aperture_position("SA", 5e-6, 0.0)
    twin.set_aperture("SA", "10")
    assert twin.get_aperture("SA").position_m == (0.0, 0.0)
    twin.set_aperture("SA", "40")
    assert twin.get_aperture("SA").position_m == (5e-6, 0.0)


def test_a_magnification_is_set_by_its_exact_label_and_switches_lens_mode() -> None:
    twin = _twin()
    assert twin.get_magnification().label == "SA 14000 x"
    twin.set_magnification("lm2300x")  # spaces and case aside
    assert twin.get_objective_lens_mode() == "LM"
    twin.set_objective_lens_mode("HM")
    assert twin.get_magnification().label == "SA 14000 x"  # the column remembers per mode
    with pytest.raises(AdapterError, match="no magnification labelled"):
        twin.set_magnification("SA 50000 x")


def test_the_twin_screen_current_needs_open_valves_an_open_blanker_and_the_screen() -> None:
    twin = _twin()
    assert twin.measure_screen_current() == 0.0
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    # In TEM the screen sees the parallel beam's current, not the STEM probe's.
    assert twin.measure_screen_current() == pytest.approx(TwinTemConfig().optics.beam_current_a)
    twin.set_optical_mode(OpticalMode.STEM)
    assert twin.measure_screen_current() == pytest.approx(twin.current_probe_current())
    twin.blank_beam()
    assert twin.measure_screen_current() == 0.0


def test_the_twin_clips_the_intensity_as_the_column_does() -> None:
    twin = _twin(beam_diameter_max_m=3.42e-3)
    twin.set_beam_diameter(10e-3)
    assert twin.get_beam_diameter() == pytest.approx(3.42e-3)
    with pytest.raises(AdapterError):
        twin.set_beam_diameter(0.0)


def test_camera_lengths_exist_only_in_diffraction_in_tem() -> None:
    twin = _twin()
    assert twin.list_camera_lengths() == []
    with pytest.raises(SafetyError, match="only in diffraction"):
        twin.set_camera_length(0.34)
    twin.set_projector_mode("diffraction")
    labels = [c.label for c in twin.list_camera_lengths()]
    assert "D 340 mm" in labels
    # With the screen out a shorter camera length could shrink the 000
    # onto the Ceta below it.
    with pytest.raises(SafetyError, match="screen is out"):
        twin.set_camera_length(0.34)
    twin.set_screen_inserted(True)
    twin.set_camera_length(0.34)
    assert twin.get_tem_state().camera_length.label == "D 340 mm"
    with pytest.raises(AdapterError, match="presets"):
        twin.set_camera_length(0.3)


def test_the_stem_camera_length_stays_continuous() -> None:
    twin = _twin(OpticalMode.STEM)
    twin.set_camera_length(0.123)  # a STEM recipe's value, not a preset
    assert twin.get_camera_length() == pytest.approx(0.123)


def test_the_tem_beam_shift_is_refused_in_stem_where_the_park_seam_owns_it() -> None:
    twin = _twin(OpticalMode.STEM)
    with pytest.raises(AdapterError, match="TEM-mode control"):
        twin.set_tem_deflector("beam_shift", 1e-6, 0.0)
    twin.set_tem_deflector("image_shift", 1e-7, 0.0)  # not the park seam's deflector
    twin.set_beam_shift(BeamShift(x=1e-8))  # the STEM seam is untouched
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_tem_deflector("beam_shift", -120e-6, -99e-6)
    assert twin.get_tem_deflector("beam_shift") == (-120e-6, -99e-6)


def test_the_twin_can_start_in_tem_for_a_shell_rehearsal() -> None:
    twin = TwinMicroscope(TwinBackendConfig(tem=TwinTemConfig(start_optical_mode="tem")))
    assert twin.get_optical_mode() is OpticalMode.TEM
    assert TwinMicroscope(TwinBackendConfig()).get_optical_mode() is OpticalMode.STEM


def test_twin_tem_config_refuses_a_start_outside_its_tables() -> None:
    with pytest.raises(ValueError, match="not an HM row"):
        TwinTemConfig(start_magnification={"HM": "SA 1 x", "LM": "LM 2300 x"})


# -- AutoScript, against a fake 1.18 client ----------------------------------------


class _E(str, Enum):
    """An AutoScript-style (str, Enum): str() gives 'Kind.MEMBER', not the word."""


ProjectorMode = _E("ProjectorMode", {"IMAGING": "Imaging", "DIFFRACTION": "Diffraction"})
LensMode = _E("ObjectiveLensMode", {"HM": "HM", "LM": "LM"})
Insertion = _E(
    "RetractableDeviceState",
    {"INSERTED": "Inserted", "RETRACTED": "Retracted", "HALF": "HalfInserted"},
)


class _Mech:
    def __init__(self, names: list[str], inserted: str | None) -> None:
        self.apertures = [SimpleNamespace(name=n) for n in names]
        self.aperture = next((a for a in self.apertures if a.name == inserted), None)
        self.insertion_state = Insertion.INSERTED if inserted else Insertion.RETRACTED
        self.position = SimpleNamespace(x=0.0, y=0.0)

    def insert(self) -> None:
        self.insertion_state = Insertion.INSERTED

    def retract(self) -> None:
        self.insertion_state = Insertion.RETRACTED


class _Stopper:
    def __init__(self) -> None:
        self.insertion_state = Insertion.RETRACTED

    def insert(self) -> None:
        self.insertion_state = Insertion.INSERTED

    def half_insert(self) -> None:
        self.insertion_state = Insertion.HALF

    def retract(self) -> None:
        self.insertion_state = Insertion.RETRACTED


def _mag(label: str, nominal: float, lens: str, sub: str) -> SimpleNamespace:
    return SimpleNamespace(
        label=label,
        nominal=nominal,
        objective_lens_mode=LensMode[lens],
        magnification_sub_mode=sub,
    )


class _CameraLength:
    def __init__(self, optics: Any) -> None:
        self._optics = optics
        self._items = [
            SimpleNamespace(label="D 110 mm", nominal=0.11),
            SimpleNamespace(label="D 340 mm", nominal=0.34),
        ]
        self.value = self._items[0]

    @property
    def available_values(self) -> list[Any]:
        # A column's answer in imaging is an empty list.
        return self._items if self._optics.projector_mode is ProjectorMode.DIFFRACTION else []


class _Screen:
    def __init__(self) -> None:
        self.position = Insertion.RETRACTED

    def insert(self) -> None:
        self.position = Insertion.INSERTED

    def retract(self) -> None:
        self.position = Insertion.RETRACTED

    def measure_current(self) -> float:
        return 1.2e-9


class _Valves:
    def __init__(self) -> None:
        self.state = "Closed"

    def open(self) -> None:
        self.state = "Opened"

    def close(self) -> None:
        self.state = "Closed"


def _fake_client() -> SimpleNamespace:
    optics = SimpleNamespace(
        optical_mode="Tem",
        projector_mode=ProjectorMode.IMAGING,
        objective_lens_mode=LensMode.HM,
        spot_size_index=5,
        beam_diameter=1e-6,
        illumination_mode="Parallel",
        blanker=SimpleNamespace(is_beam_blanked=False),
        deflectors=SimpleNamespace(
            beam_shift=SimpleNamespace(x=-1.07e-6, y=-0.87e-6),
            image_shift=SimpleNamespace(x=0.0, y=0.0),
            beam_tilt=SimpleNamespace(x=0.0281, y=0.09706),
            image_tilt=SimpleNamespace(x=0.0, y=0.0),
        ),
        stigmators=SimpleNamespace(condenser_stigmator=SimpleNamespace(x=-0.0044, y=0.0136)),
        aperture_mechanisms=SimpleNamespace(
            C1=_Mech(["2000"], "2000"),
            C2=_Mech(["150", "50"], "150"),
            C3=_Mech(["1000"], "1000"),
            objective=_Mech(["20", "10"], None),
            SA=_Mech(["40", "10"], None),
        ),
        beam_stopper=_Stopper(),
    )
    table = [
        _mag("SA 14000 x", 14039, "HM", "SA"),
        _mag("SA 46000 x", 46453, "HM", "SA"),
        _mag("Mh 52000 x", 52436, "HM", "Mh"),
    ]
    optics.magnification = SimpleNamespace(value=table[0], available_values=table)
    optics.camera_length = _CameraLength(optics)
    stage = SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0, z=0.0, a=0.0, b=0.0),
        is_moving=False,
        get_holder_type=lambda: "DoubleTilt",
    )
    return SimpleNamespace(
        optics=optics,
        vacuum=SimpleNamespace(column_valves=_Valves(), state="Ready"),
        detectors=SimpleNamespace(screen=_Screen()),
        specimen=SimpleNamespace(stage=stage),
    )


@pytest.fixture(autouse=True)
def _vendor_enumerations(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client's ``enumerations`` module, as the adapter imports it on site.

    Only that module: ``structures`` stays missing, so points and stage
    positions take the adapter's stand-in path, as in the other fake-client tests.
    """
    package = ModuleType("autoscript_tem_microscope_client")
    package.enumerations = SimpleNamespace(  # type: ignore[attr-defined]
        ProjectorMode=ProjectorMode, ObjectiveLensMode=LensMode
    )
    monkeypatch.setitem(sys.modules, "autoscript_tem_microscope_client", package)


def _autoscript(tem_controls: str = "on") -> tuple[AutoScriptMicroscope, SimpleNamespace]:
    client = _fake_client()
    config = AutoScriptBackendConfig(host="fake", tem_controls=tem_controls)
    return AutoScriptMicroscope(config, client_factory=lambda: client), client


def test_autoscript_camera_checks_the_ceta_rule_then_refuses() -> None:
    """DESIGN §3.29: the camera call is unverified on a column, so it refuses. The
    diffraction rule still comes first, so a Ceta in diffraction learns it may never have it."""
    from autoacem.instrument.types import CameraSettings

    mic, client = _autoscript("on")
    with pytest.raises(NotSupportedError, match="tem_camera: off"):
        mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0))
    with pytest.raises(NotSupportedError, match="tem_camera: off"):
        mic.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=1.0))  # imaging
    client.optics.projector_mode = ProjectorMode.DIFFRACTION
    with pytest.raises(SafetyError, match="never recorded on the Ceta"):
        mic.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=1.0))


def _flucam(
    tem_camera: str = "flucam", ceta_diffraction: CetaDiffractionConfig | None = None
) -> tuple[AutoScriptMicroscope, SimpleNamespace, list]:
    """A fake client whose FluCam answers ``acquire_camera_image`` with 16-bit counts."""
    client = _fake_client()
    calls: list = []

    def acquire_camera_image(camera, size, exposure):
        calls.append((camera, size, exposure))
        data = np.full((size, size), 96, dtype=np.uint16)  # a 12-bit sensor, shifted by four
        data[0, 0] = 65520
        return SimpleNamespace(data=data, metadata=None)

    client.acquisition = SimpleNamespace(acquire_camera_image=acquire_camera_image)
    flucam = SimpleNamespace(exposure_time_limits=SimpleNamespace(min=0.001, max=10.0))
    client.detectors.get_camera_detector = lambda name: flucam
    config = AutoScriptBackendConfig(host="fake", tem_controls="on", tem_camera=tem_camera)
    mic = AutoScriptMicroscope(
        config, client_factory=lambda: client, ceta_diffraction=ceta_diffraction
    )
    return mic, client, calls


def test_autoscript_spot_size_is_a_tem_control_and_is_read_back() -> None:
    mic, client = _autoscript("off")
    with pytest.raises(NotSupportedError, match="spot size"):
        mic.set_spot_size_index(5)
    mic, client = _autoscript("on")
    client.optics.spot_size_index = 1
    mic.set_spot_size_index(5)
    assert client.optics.spot_size_index == 5 and mic.get_spot_size_index() == 5


def test_autoscript_tem_focus_is_a_tem_control_and_never_a_nan() -> None:
    """`focus` writes no TEM defocus with `tem_controls: off`."""
    mic, client = _autoscript("off")
    client.optics.focusing = SimpleNamespace(tem=SimpleNamespace(defocus=0.0))
    with pytest.raises(NotSupportedError, match="tem_controls: off"):
        mic.set_defocus(1e-6)
    assert client.optics.focusing.tem.defocus == 0.0
    mic, client = _autoscript("on")
    client.optics.focusing = SimpleNamespace(tem=SimpleNamespace(defocus=0.0))
    mic.set_defocus(1e-6)
    assert client.optics.focusing.tem.defocus == 1e-6
    with pytest.raises(SafetyError, match="not a number"):
        mic.set_defocus(float("nan"))
    assert client.optics.focusing.tem.defocus == 1e-6


def test_autoscript_flucam_full_scale_is_the_sensors_even_when_binned() -> None:
    """A binned frame can average away the multiple-of-16 pattern; the saturation test
    must still use 65520, and an unread defocus is marked, not stored as zero."""
    from autoacem.instrument.types import CameraSettings

    mic, client, _ = _flucam()

    def averaged(camera, size, exposure):
        data = np.full((size, size), 97, dtype=np.uint16)
        data[0, 0] = 65520
        return SimpleNamespace(data=data, metadata=None)

    client.acquisition = SimpleNamespace(acquire_camera_image=averaged)
    frame = mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    assert frame.metadata.extra["full_scale"] == 65520
    assert frame.metadata.extra["saturated_fraction"] == pytest.approx(1 / 256**2)
    assert frame.metadata.defocus_m == 0.0 and "defocus_unread" in frame.metadata.extra


def test_autoscript_reads_the_flucam_only_when_switched_on() -> None:
    """``tem_camera: flucam`` reads the FluCam's counts with the state that places them;
    the Ceta stays refused, and the diffraction rule still comes first."""
    from autoacem.instrument.types import CameraSettings

    mic, client, calls = _flucam("off")
    with pytest.raises(NotSupportedError, match="tem_camera: off"):
        mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5))
    assert calls == []

    mic, client, calls = _flucam()
    frame = mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    assert calls == [("Flucam", 256, 0.5)]
    assert frame.data.shape == (256, 256) and frame.data.dtype == np.uint16
    meta = frame.metadata
    assert meta.detector == "Flucam" and meta.extra["plane"] == "tem-image"
    assert meta.camera_length_m is None and meta.extra["magnification"]["label"] == "SA 14000 x"
    assert meta.extra["exposure_limits_s"] == (0.001, 10.0)
    assert meta.extra["full_scale"] == 65520 and meta.extra["unused_low_bits"] == 4
    assert meta.extra["saturated_fraction"] == pytest.approx(1 / 256**2)
    with pytest.raises(NotSupportedError, match="BM-Ceta"):
        mic.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=0.5))

    client.optics.projector_mode = ProjectorMode.DIFFRACTION
    pattern = mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5))
    assert pattern.metadata.extra["plane"] == "tem-diffraction"
    assert pattern.metadata.pixel_size_m == 0.0
    assert pattern.metadata.camera_length_m == mic.get_camera_length()
    with pytest.raises(SafetyError, match="never recorded on the Ceta"):
        mic.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=0.5))
    with pytest.raises(SafetyError, match="outside the Flucam's"):
        mic.acquire_camera(CameraSettings(camera="Flucam", exposure_s=20.0))
    assert len(calls) == 2  # neither refusal reached the camera


def test_autoscript_reads_the_tem_state_in_our_words() -> None:
    mic, _ = _autoscript("off")  # reads are always on
    state = mic.get_tem_state()
    assert state.unread == {}
    assert state.column_valves == "closed" and state.vacuum == "Ready"
    assert state.projector_mode == "imaging"
    assert state.objective_lens_mode == "HM"
    assert state.magnification.label == "SA 14000 x" and state.magnification.sub_mode == "SA"
    assert state.apertures["C2"].selected == "150" and state.apertures["SA"].state == "retracted"
    assert state.deflectors["beam_tilt"] == (0.0281, 0.09706)
    assert state.screen_current_a == pytest.approx(1.2e-9)
    assert state.camera_length is None  # imaging: not even asked for


def test_autoscript_tem_writes_are_off_until_the_smoke_test() -> None:
    mic, client = _autoscript("off")
    for call in (
        lambda: mic.set_column_valves(True),
        lambda: mic.set_magnification("SA 46000 x"),
        lambda: mic.set_tem_deflector("image_shift", 1e-7, 0.0),
        lambda: mic.set_aperture("SA", "40"),
        lambda: mic.set_camera_length(0.34),
    ):
        with pytest.raises(NotSupportedError, match="tem_controls: off"):
            call()
    assert client.vacuum.column_valves.state == "Closed"


def test_autoscript_valves_screen_and_beam_stop_read_back() -> None:
    mic, client = _autoscript()
    mic.set_column_valves(True)
    assert mic.get_column_valves() == "open" and client.vacuum.column_valves.state == "Opened"
    mic.set_screen_inserted(True)
    assert mic.get_screen_position() == "inserted"
    mic.set_beam_stop("half")
    assert mic.get_beam_stop() == "half"
    mic.set_beam_stop("retracted")
    assert mic.get_beam_stop() == "retracted"


def test_autoscript_sets_a_magnification_by_the_vendor_item_with_that_label() -> None:
    mic, client = _autoscript()
    mic.set_magnification("SA46000x")
    assert client.optics.magnification.value.label == "SA 46000 x"
    with pytest.raises(AdapterError, match="no magnification labelled"):
        mic.set_magnification("SA 50000 x")


def test_autoscript_selects_and_inserts_an_aperture_by_name() -> None:
    mic, client = _autoscript()
    mic.set_aperture("SA", "40")
    sa = client.optics.aperture_mechanisms.SA
    assert sa.aperture.name == "40" and sa.insertion_state is Insertion.INSERTED
    mic.set_aperture_position("SA", 376.8e-6, 3275.4e-6)
    assert (sa.position.x, sa.position.y) == (376.8e-6, 3275.4e-6)
    mic.set_aperture("SA", None)
    assert mic.get_aperture("SA").state == "retracted"
    with pytest.raises(AdapterError, match="no SA aperture named"):
        mic.set_aperture("SA", "7")


def test_autoscript_camera_length_is_refused_in_imaging_and_a_preset_in_diffraction() -> None:
    mic, client = _autoscript()
    with pytest.raises(SafetyError, match="only in diffraction"):
        mic.set_camera_length(0.34)
    with pytest.raises(SafetyError, match="only in diffraction"):
        mic.get_camera_length()
    mic.set_projector_mode("diffraction")
    assert client.optics.projector_mode is ProjectorMode.DIFFRACTION
    with pytest.raises(SafetyError, match="screen is out"):
        mic.set_camera_length(0.34)
    mic.set_screen_inserted(True)
    mic.set_camera_length(0.34)
    assert mic.get_camera_length() == pytest.approx(0.34)
    assert mic.get_tem_state().camera_length.label == "D 340 mm"
    with pytest.raises(AdapterError, match="no camera length of 300 mm"):
        mic.set_camera_length(0.3)


def test_autoscript_tem_beam_shift_is_tem_only_and_in_vendor_axes() -> None:
    mic, client = _autoscript()
    mic.set_tem_deflector("beam_shift", -120e-6, -99e-6)
    shift = client.optics.deflectors.beam_shift
    assert (shift.x, shift.y) == (-120e-6, -99e-6)  # no frame rotation, no reach
    client.optics.optical_mode = "Stem"
    with pytest.raises(AdapterError, match="beam-park seam"):
        mic.set_tem_deflector("beam_shift", 0.0, 0.0)


def test_autoscript_waits_out_a_mechanism_in_motion(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoacem.adapters import autoscript

    monkeypatch.setattr(autoscript, "_MECHANISM_POLL_S", 0.0)
    monkeypatch.setattr(autoscript, "_MECHANISM_SETTLE_S", 1.0)

    class _MovingScreen:
        """Reads 'Inserting' twice after insert() returns, then 'Inserted'."""

        def __init__(self) -> None:
            self.moved = False
            self.words = iter(["Inserting", "Inserting"])
            self.reads = 0

        @property
        def position(self) -> Any:
            self.reads += 1
            if not self.moved:
                return Insertion.RETRACTED
            return next(self.words, Insertion.INSERTED)

        def insert(self) -> None:
            self.moved = True

    mic, client = _autoscript()
    client.detectors.screen = _MovingScreen()
    mic.set_screen_inserted(True)
    assert client.detectors.screen.reads == 4  # before, two mid-move, settled


def test_autoscript_condenser_stigmator_lives_under_stigmators() -> None:
    mic, client = _autoscript()
    mic.set_tem_deflector("condenser_stigmator", 0.01, 0.02)
    stig = client.optics.stigmators.condenser_stigmator
    assert (stig.x, stig.y) == (0.01, 0.02)


# -- the door -----------------------------------------------------------------------


def test_the_door_guards_every_microscope_method(tmp_path: Path) -> None:
    public = {
        name
        for name in dir(Microscope)
        if not name.startswith("_") and callable(getattr(Microscope, name, None))
    }
    door = Door(tmp_path / "STOP")
    guarded = through_door(_twin(), door)
    assert isinstance(guarded, Microscope)
    assert public <= set(vars(type(guarded)))
    assert guarded.get_column_valves() == "closed"
    (tmp_path / "STOP").write_text('{"by": "operator"}', encoding="utf-8")
    with pytest.raises(EStopEngaged, match="operator"):
        guarded.get_column_valves()
    with pytest.raises(EStopEngaged):
        guarded.blank_beam()
    guarded.close()  # closing is never what a stop forbids


def test_the_watcher_sets_the_stop_when_the_flag_appears(tmp_path: Path) -> None:
    door = Door(tmp_path / "STOP", poll_s=0.01)
    event = door.watch(hard_exit=False)
    assert not event.is_set()
    (tmp_path / "STOP").write_text("x", encoding="utf-8")
    assert event.wait(2.0)


def test_registration_writes_the_estop_pid_file_format(tmp_path: Path) -> None:
    psutil = pytest.importorskip("psutil")
    door = Door(None, tmp_path / "pids")
    note = door.register()
    pid_file = tmp_path / "pids" / str(psutil.Process().pid)
    assert "registered" in note and pid_file.exists()
    # estop.py's check: the start time in the file matches the live process
    assert abs(float(pid_file.read_text()) - psutil.Process().create_time()) < 0.01
    door.unregister()
    assert not pid_file.exists()


# -- the driver's new messages ------------------------------------------------------


def _driver(mic: Microscope, **kw: Any) -> PlanDriver:
    ctx = RecipeContext(microscope=mic, datastore=None, events=EventBus(), data_keys=[])  # type: ignore[arg-type]
    return PlanDriver(ctx, **kw)


def _intent(what: str = "test") -> Intent:
    return Intent(what=what, why="because", src=(("user", "test"),), expect="it moves")


def test_an_intent_needs_a_reason_and_a_known_source() -> None:
    with pytest.raises(RecipeError, match="reason"):
        Intent(what="x", why=" ", src=(("user", "t"),))
    with pytest.raises(RecipeError, match="source"):
        Intent(what="x", why="w", src=())
    with pytest.raises(RecipeError, match="not one of"):
        Intent(what="x", why="w", src=(("rumour", "t"),))


def test_the_driver_keeps_each_step_under_its_intent() -> None:
    twin = _twin()
    driver = _driver(twin)

    def plan():
        yield _intent("open the valves")
        yield SetTem("column_valves", True)
        return (yield ReadTem("column_valves"))

    assert driver.drive(plan()) == "open"
    [record] = driver.provenance
    assert record["why"] == "because" and record["src"] == [{"type": "user", "ref": "test"}]
    assert record["verdict"] == "unverified"
    assert [s["kind"] for s in record["steps"]] == ["SetTem", "ReadTem"]
    assert record["steps"][1]["reply"] == "open"
    assert all(t.get("intent") == 0 for t in driver.trace[1:])


def test_a_refused_step_fails_its_intent_before_the_wire() -> None:
    twin = _twin()
    driver = _driver(twin)

    def plan():
        yield _intent()
        yield Deflect("image_shift", 1e-6, 0.0, max_step=0.5e-6, unit="um", unit_scale=1e6)

    with pytest.raises(SafetyError, match=r"\(1, 0\) um exceeds the per-step cap of 0.5 um"):
        driver.drive(plan())
    assert twin.get_tem_deflector("image_shift") == (0.0, 0.0)
    assert driver.provenance[0]["verdict"] == "failed"
    assert "SafetyError" in driver.provenance[0]["error"]


def test_a_refusal_raised_by_the_plan_itself_fails_the_intent() -> None:
    driver = _driver(_twin())

    def plan():
        yield _intent()
        raise RecipeError("refused by the plan")

    with pytest.raises(RecipeError):
        driver.drive(plan())
    assert driver.provenance[0]["verdict"] == "failed"


def test_a_deflect_returns_the_columns_before_and_after() -> None:
    twin = _twin()
    twin.set_tem_deflector("beam_tilt", 0.0281, 0.09706)
    driver = _driver(twin)

    def plan():
        return (yield Deflect("beam_tilt", 0.005, 0.0, max_step=0.05))

    out = driver.drive(plan())
    assert out["before"] == (0.0281, 0.09706)
    assert out["after"] == pytest.approx((0.0331, 0.09706))


def test_a_stage_bound_caps_steps_and_tilts_before_the_move() -> None:
    twin = _twin()
    driver = _driver(twin)
    bound = StageBound(max_step_m=200e-6, max_tilt_rad=math.radians(15))

    def step(position: StagePosition, relative: bool):
        yield Move(position=position, relative=relative, bound=bound)

    driver.drive(step(StagePosition(x=150e-6), True))
    with pytest.raises(SafetyError, match="per-move cap"):
        driver.drive(step(StagePosition(y=-201e-6), True))
    with pytest.raises(SafetyError, match="authorised"):
        driver.drive(step(StagePosition(alpha=math.radians(16)), False))
    driver.drive(step(StagePosition(alpha=math.radians(10)), False))
    with pytest.raises(SafetyError, match="authorised"):
        driver.drive(step(StagePosition(alpha=math.radians(6)), True))  # lands at 16
    assert twin.get_stage().x == pytest.approx(150e-6)
    assert twin.get_stage().alpha == pytest.approx(math.radians(10))


def test_a_stop_refuses_the_next_tem_write_but_keeps_the_intent() -> None:
    import threading

    twin = _twin()
    stop = threading.Event()
    stop.set()
    driver = _driver(twin, stop=stop)

    def plan():
        yield _intent()
        yield SetTem("column_valves", True)

    from autoacem.plans.messages import Stopped

    with pytest.raises(Stopped):
        driver.drive(plan())
    assert twin.get_column_valves() == "closed"
    assert driver.provenance[0]["verdict"] == "failed"


# -- a pattern on the Ceta at a measured low current --------------------------------------

_LOW_CURRENT = CetaDiffractionConfig(mode="low_current")
_CETA_PATTERN = CameraSettings(camera="BM-Ceta", exposure_s=0.1, binning=8)


def _ceta_twin(current_a: float) -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(tem=TwinTemConfig(optics=TwinTemOpticsConfig(beam_current_a=current_a))),
        ceta_diffraction=_LOW_CURRENT,
    )
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_projector_mode("diffraction")
    return twin


def _read_then_lift(mic: Microscope) -> None:
    """The command's order: the reading with the beam on the screen, then the screen out."""
    mic.set_screen_inserted(True)
    mic.unblank_beam()
    mic.measure_screen_current()
    mic.blank_beam()
    mic.set_screen_inserted(False)


def test_the_twins_ceta_permit_rests_on_a_standing_reading() -> None:
    """The adapter's own check, independent of the command's: a reading taken with the
    beam on the screen, not voided by a write since, and young enough."""
    twin = _ceta_twin(3e-12)
    with pytest.raises(SafetyError, match="measured first"):
        twin.acquire_camera(_CETA_PATTERN)
    _read_then_lift(twin)
    twin.acquire_camera(_CETA_PATTERN)
    twin.acquire_camera(_CETA_PATTERN)  # an exposure leaves the reading standing
    twin.set_spot_size_index(3)
    with pytest.raises(SafetyError, match="voided by set_spot_size_index"):
        twin.acquire_camera(_CETA_PATTERN)
    # A reading with the beam blanked says nothing about the beam.
    twin.set_screen_inserted(True)
    twin.measure_screen_current()
    twin.set_screen_inserted(False)
    with pytest.raises(SafetyError, match="measured first"):
        twin.acquire_camera(_CETA_PATTERN)
    _read_then_lift(twin)
    twin._advance_clock(_LOW_CURRENT.max_reading_age_s + 1.0)
    with pytest.raises(SafetyError, match="s old"):
        twin.acquire_camera(_CETA_PATTERN)


def test_the_twins_ceta_permit_refuses_above_the_cap_and_without_the_policy() -> None:
    twin = _ceta_twin(1e-9)
    _read_then_lift(twin)
    with pytest.raises(SafetyError, match="above the 5 pA cap"):
        twin.acquire_camera(_CETA_PATTERN)
    plain = _twin()  # no policy: the default rule
    plain.set_column_valves(True)
    plain.set_projector_mode("diffraction")
    _read_then_lift(plain)
    with pytest.raises(SafetyError, match="never recorded on the Ceta"):
        plain.acquire_camera(_CETA_PATTERN)


class _Blanker:
    def __init__(self) -> None:
        self.is_beam_blanked = True

    def blank(self) -> None:
        self.is_beam_blanked = True

    def unblank(self) -> None:
        self.is_beam_blanked = False


def _ceta_autoscript(
    tem_camera: str, current_a: float
) -> tuple[AutoScriptMicroscope, SimpleNamespace, list]:
    mic, client, calls = _flucam(tem_camera, _LOW_CURRENT)
    client.optics.blanker = _Blanker()
    client.optics.projector_mode = ProjectorMode.DIFFRACTION
    client.detectors.screen.measure_current = lambda: current_a
    return mic, client, calls


def test_autoscript_reads_the_ceta_for_patterns_only_under_the_permit() -> None:
    """``tem_camera: flucam+ceta`` adds the Ceta for patterns, at the Ceta's own size,
    and only on the adapter's own reading; its imaging read stays unverified."""
    mic, client, calls = _ceta_autoscript("flucam+ceta", 3e-12)
    with pytest.raises(SafetyError, match="measured first"):
        mic.acquire_camera(_CETA_PATTERN)
    _read_then_lift(mic)
    pattern = mic.acquire_camera(_CETA_PATTERN)
    assert calls[-1] == ("BM-Ceta", 4096 // 8, 0.1)
    assert pattern.metadata.extra["plane"] == "tem-diffraction"
    client.optics.projector_mode = ProjectorMode.IMAGING
    with pytest.raises(NotSupportedError, match="patterns only"):
        mic.acquire_camera(_CETA_PATTERN)

    mic, client, calls = _ceta_autoscript("flucam", 3e-12)  # the camera gate still holds
    _read_then_lift(mic)
    with pytest.raises(NotSupportedError, match="tem_camera: flucam"):
        mic.acquire_camera(_CETA_PATTERN)
    assert calls == []

    mic, client, calls = _ceta_autoscript("flucam+ceta", 1.2e-9)
    _read_then_lift(mic)
    with pytest.raises(SafetyError, match="above the 5 pA cap"):
        mic.acquire_camera(_CETA_PATTERN)
    assert calls == []
