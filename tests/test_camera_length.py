"""Camera length is an optical axis; detector angles follow it from config."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel, ValidationError

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    DetectorGeometry,
    HybridBackendConfig,
    RingGeometry,
    TwinBackendConfig,
)
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.events import EventBus
from autoacem.instrument.microscope import Microscope
from autoacem.instrument.types import OpticalMode, ScanSettings
from autoacem.plans import Axis, Plan, Read, Set
from autoacem.recipes.engine import Engine, ModeLockedMicroscope, Recipe
from autoacem.session import Session


def test_detector_geometry_scales_with_camera_length() -> None:
    haadf = DetectorGeometry(
        name="HAADF",
        rings=(RingGeometry(name="Single", inner_rad=61e-3, outer_rad=200e-3),),
        provisional=False,
    )
    assert haadf.angles_at(0.140) == pytest.approx((61e-3, 200e-3))
    inner, outer = haadf.angles_at(0.270)
    assert inner == pytest.approx(61e-3 * 140 / 270) and outer == pytest.approx(200e-3 * 140 / 270)
    with pytest.raises(ValidationError):
        RingGeometry(name="bad", inner_rad=0.2, outer_rad=0.1)
    # A camera length is a positive distance: zero would divide, and a
    # negative would reflect every angle through the optic axis.
    for impossible in (0.0, -0.140):
        with pytest.raises(ValueError, match="camera length must be positive"):
            haadf.angles_at(impossible)


def test_twin_camera_length_is_state_and_frames_carry_the_angles() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=3))
    assert twin.get_camera_length() == pytest.approx(0.140)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.metadata.camera_length_m == pytest.approx(0.140)
    assert frame.metadata.collection_angles_rad == pytest.approx((61e-3, 200e-3))
    twin.set_camera_length(0.270)
    assert twin.get_camera_length() == pytest.approx(0.270)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.metadata.collection_angles_rad == pytest.approx(
        (61e-3 * 140 / 270, 200e-3 * 140 / 270)
    )
    with pytest.raises(AdapterError):
        twin.set_camera_length(5.0)
    with pytest.raises(AdapterError):
        twin.set_camera_length(0.0)


def test_snapshot_restore_carries_camera_length() -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    snap = twin.snapshot()
    assert snap.camera_length_m == pytest.approx(0.140)
    twin.set_camera_length(0.5)
    twin.restore(snap)
    assert twin.get_camera_length() == pytest.approx(0.140)


def test_the_abc_default_refuses_and_the_proxy_forwards() -> None:
    class _Bare(TwinMicroscope):
        def get_camera_length(self) -> float:  # simulate a backend without the read
            return Microscope.get_camera_length(self)

        def set_camera_length(self, meters: float) -> None:  # ... nor the write
            Microscope.set_camera_length(self, meters)

    bare = _Bare(TwinBackendConfig())
    with pytest.raises(NotSupportedError):
        bare.get_camera_length()
    with pytest.raises(NotSupportedError):
        bare.set_camera_length(0.27)
    twin = TwinMicroscope(TwinBackendConfig())
    proxy = ModeLockedMicroscope(twin)
    proxy.set_camera_length(0.27)
    assert proxy.get_camera_length() == pytest.approx(0.27)
    assert twin.get_camera_length() == pytest.approx(0.27)


def test_axis_camera_length_is_a_plan_axis_the_engine_restores_or_keeps(tmp_path: Path) -> None:
    axis = Axis.camera_length()
    assert axis.kind == "camera_length" and axis.label == "camera_length"
    assert axis.keep_field == "camera_length_m"

    class _SetCl(Recipe):
        name: ClassVar[str] = "set_cl"
        optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

        class Params(BaseModel):
            meters: float = 0.27

        def plan(self, params: Any) -> Plan[dict[str, Any]]:
            yield Set(axis=Axis.camera_length(), value=params.meters)
            return {"read": (yield Read(axis=Axis.camera_length()))}

    class _KeepCl(_SetCl):
        name: ClassVar[str] = "keep_cl"
        keep_on_success: ClassVar[frozenset[str]] = frozenset({"camera_length_m"})
        # Recipe.__init_subclass__ requires plan() (or run()) in the subclass's
        # own __dict__; this one differs from its parent only in what it keeps.
        plan = _SetCl.plan

    twin = TwinMicroscope(TwinBackendConfig())
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    result = engine.run(_SetCl(), {"meters": 0.27})
    assert result.summary["read"] == pytest.approx(0.27)
    assert twin.get_camera_length() == pytest.approx(0.140)  # restored with the snapshot
    engine.run(_KeepCl(), {"meters": 0.35})
    assert twin.get_camera_length() == pytest.approx(0.35)  # kept, as declared
    session.close()


def test_hybrid_routes_camera_length_to_its_twin() -> None:
    inner = TwinMicroscope(TwinBackendConfig(seed=1))
    twin = TwinMicroscope(TwinBackendConfig(seed=2))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=twin)
    try:
        hybrid.set_camera_length(0.27)
        assert hybrid.get_camera_length() == pytest.approx(0.27)
        assert twin.get_camera_length() == pytest.approx(0.27)
        # the vendor side has no surface yet
        assert inner.get_camera_length() == pytest.approx(0.140)
    finally:
        hybrid.close()


def test_hybrid_snapshot_carries_the_camera_length_it_alone_holds() -> None:
    """Twin-owned state must ride in the snapshot or restore silently skips it.

    ``TwinMicroscope.restore`` treats a ``None`` camera length as "this
    snapshot knows nothing about the axis" and leaves it alone, so a hybrid
    snapshot that did not merge the twin's value would let a plan's camera
    length outlive the run without a word.
    """
    inner = TwinMicroscope(TwinBackendConfig(seed=1))
    twin = TwinMicroscope(TwinBackendConfig(seed=2))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=twin)
    try:
        hybrid.set_camera_length(0.350)
        snap = hybrid.snapshot()
        assert snap.camera_length_m == pytest.approx(0.350)
        hybrid.set_camera_length(0.270)
        hybrid.restore(snap)
        assert hybrid.get_camera_length() == pytest.approx(0.350)
        assert twin.get_camera_length() == pytest.approx(0.350)
    finally:
        hybrid.close()


def test_hybrid_frames_carry_the_twins_camera_length_and_its_angles() -> None:
    """A hybrid frame is the twin's picture, so it wears the twin's optics.

    The inner adapter keeps the default camera length throughout, so a frame
    that reported *its* value — or ``None``, which the metadata contract reads
    as "this backend cannot tell you" — would be visibly wrong.
    """

    class _InnerTwin(TwinMicroscope):
        """A twin standing in for the simulator's offline-image path."""

        def inject_offline_image(self, data: Any) -> None:
            self.injected = data

    inner = _InnerTwin(TwinBackendConfig(seed=1))
    twin = TwinMicroscope(TwinBackendConfig(seed=2))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=twin)
    try:
        hybrid.set_camera_length(0.270)
        settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
        (frame,) = hybrid.acquire_stem_frames(settings, ["HAADF"])
        assert frame.metadata.camera_length_m == pytest.approx(0.270)
        assert frame.metadata.collection_angles_rad == pytest.approx(
            (61e-3 * 140 / 270, 200e-3 * 140 / 270)
        )
        assert inner.get_camera_length() == pytest.approx(0.140)
    finally:
        hybrid.close()
