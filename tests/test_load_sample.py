"""A sample can be swapped at runtime on the twin and the hybrid; runs keep the instrument."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import AtomicSample, AuHoleySample, NanoparticleSample
from autoacem.config import HybridBackendConfig, SampleSpec, TwinBackendConfig
from autoacem.errors import AdapterError
from autoacem.events import EventBus
from autoacem.instrument.types import BeamShift, Frame, ScanSettings

_WAVE = TwinBackendConfig(
    physics="wave",
    sample="mos2",
    supercell=(2, 2),
    rotation_rad=0.0,
    smatrix_interpolation=2,
    vacancy_fraction=0.0,
)


class _InjectableTwin(TwinMicroscope):
    """A twin that also plays the offline simulator's ``inject_offline_image`` seam.

    The hybrid renders on its twin, injects the pixels into the AutoScript
    side and re-acquires them through the vendor path; standing a second twin
    in for that side is what lets this file acquire a real hybrid frame
    without the vendor package.
    """

    def __init__(self, config: TwinBackendConfig) -> None:
        super().__init__(config)
        self._injected: np.ndarray | None = None

    def inject_offline_image(self, data: np.ndarray) -> None:
        self._injected = np.array(data)

    def acquire_stem_frames(self, settings: ScanSettings, detectors: Sequence[str]) -> list[Frame]:
        frames = super().acquire_stem_frames(settings, detectors)
        if self._injected is None:
            return frames
        return [Frame(data=np.array(self._injected), metadata=f.metadata) for f in frames]


def _mean_abs_diff(a: Frame, b: Frame) -> float:
    return float(np.abs(a.data.astype(np.float64) - b.data.astype(np.float64)).mean())


def test_load_sample_swaps_the_analytic_world_and_resets_the_ledger() -> None:
    bus = EventBus()
    seen: list[dict] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "command" else None)
    twin = TwinMicroscope(TwinBackendConfig(seed=3), events=bus)
    assert isinstance(twin._sample, NanoparticleSample)
    assert twin.current_sample().kind == "nanoparticles"
    twin.set_field_of_view(2e-8)
    twin.park_beam(BeamShift(), dwell_s=0.1)
    twin.unpark_beam()
    assert twin.dose_ledger() == {"points": 1, "scans": 0}
    before = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6))

    twin.load_sample(SampleSpec(kind="au_holey", seed=5, particle_count=100))

    assert isinstance(twin._sample, AuHoleySample)
    assert twin.current_sample() == SampleSpec(kind="au_holey", seed=5, particle_count=100)
    assert twin.dose_ledger() == {"points": 0, "scans": 0}  # a new sample has no old damage
    after = twin.render_ideal(ScanSettings(size_px=32, dwell_time_s=1e-6))
    assert not np.array_equal(before, after)
    assert any(p.get("name") == "load_sample" and p.get("kind") == "au_holey" for p in seen)


def test_load_sample_is_refused_while_the_probe_is_busy_and_for_the_wrong_physics() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=3))
    twin.park_beam(BeamShift(), dwell_s=0.0)
    with pytest.raises(AdapterError, match="parked"):
        twin.load_sample(SampleSpec(kind="au_holey"))
    twin.unpark_beam()
    with pytest.raises(AdapterError, match="analytic"):
        twin.load_sample(SampleSpec(kind="graphene"))  # no analytic renderer for graphene
    assert twin.current_sample().kind == "nanoparticles"  # the refusal changed nothing
    twin.start_live_view(ScanSettings(size_px=16, dwell_time_s=1e-6), "HAADF")
    try:
        with pytest.raises(AdapterError, match="live view"):
            twin.load_sample(SampleSpec(kind="au_holey"))
    finally:
        twin.stop_live_view()


def test_load_sample_on_the_wave_twin_rebuilds_the_renderer() -> None:
    twin = TwinMicroscope(_WAVE)
    twin.set_defocus(0.0)
    twin.set_field_of_view(1e-9)
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    mos2 = twin.render_ideal(settings, detector="HAADF")
    twin.load_sample(SampleSpec(kind="graphene", repeats=(2, 2), rotation_rad=0.0))
    assert isinstance(twin._sample, AtomicSample) and twin.current_sample().kind == "graphene"
    graphene = twin.render_ideal(settings, detector="HAADF")
    assert graphene.mean() < 0.3 * mos2.mean()  # carbon scatters far less into the HAADF
    with pytest.raises(AdapterError, match="wave"):
        twin.load_sample(SampleSpec(kind="nanoparticles"))


def test_a_sample_that_cannot_be_built_leaves_the_stage_exactly_as_it_was(tmp_path: Path) -> None:
    """A half-switched twin would render through a broken world and lie about it."""
    twin = TwinMicroscope(_WAVE)
    twin.set_defocus(0.0)
    twin.set_field_of_view(1e-9)
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    before = twin.render_ideal(settings, detector="HAADF")

    # A structure read off the disk is the one sample that can fail to build
    # after the guards have all passed.
    with pytest.raises(AdapterError, match="cannot put 'file' on the stage"):
        twin.load_sample(SampleSpec(kind="file", path=tmp_path / "not-here.xyz"))

    assert twin.current_sample() == _WAVE.sample_spec()
    # Not merely the spec: the world behind it. A twin left with the new
    # sample and no renderer raises AttributeError on the next render.
    assert np.array_equal(twin.render_ideal(settings, detector="HAADF"), before)
    (frame,) = twin.acquire_stem_frames(settings, ["HAADF"])
    assert frame.data.shape == (16, 16)


def test_a_hybrid_config_refuses_a_pair_its_twin_could_not_render() -> None:
    """At load_config, not at connect time with a vendor session already open."""
    with pytest.raises(ValidationError, match="needs an atomic sample"):
        HybridBackendConfig(host="fakes", physics="wave", sample="nanoparticles")
    with pytest.raises(ValidationError, match="no renderer for 'graphene'"):
        HybridBackendConfig(host="fakes", physics="analytic", sample="graphene")
    # 'file' needs a path, and this backend has no field to carry one.
    with pytest.raises(ValidationError, match="extended-XYZ"):
        HybridBackendConfig(host="fakes", physics="wave", sample="file")
    assert HybridBackendConfig(host="fakes", physics="wave", sample="graphene").sample == "graphene"


def test_hybrid_forwards_load_sample_to_its_twin_and_builds_the_configured_kind() -> None:
    bus = EventBus()
    seen: list[dict] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "command" else None)
    inner = _InjectableTwin(TwinBackendConfig(seed=1))
    hybrid = HybridTwinMicroscope(
        HybridBackendConfig(host="fakes", sample="au_holey"), bus, inner=inner
    )
    try:
        assert hybrid.current_sample().kind == "au_holey"
        settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
        (first,) = hybrid.acquire_stem_frames(settings, ["HAADF"])
        (again,) = hybrid.acquire_stem_frames(settings, ["HAADF"])

        hybrid.load_sample(SampleSpec(kind="nanoparticles", seed=9))

        assert hybrid.current_sample() == SampleSpec(kind="nanoparticles", seed=9)
        assert hybrid._twin.current_sample().kind == "nanoparticles"
        # The pixels follow, not just the label: the frame moves far further
        # than two frames of the same world move under shot noise alone.
        (swapped,) = hybrid.acquire_stem_frames(settings, ["HAADF"])
        assert _mean_abs_diff(swapped, again) > 5.0 * _mean_abs_diff(again, first)
        # The twin runs silent, so the hybrid is what records the switch.
        assert any(
            p.get("name") == "load_sample" and p.get("kind") == "nanoparticles" for p in seen
        )
    finally:
        hybrid.close()
