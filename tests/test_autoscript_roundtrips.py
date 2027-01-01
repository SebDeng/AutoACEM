"""Round-trip budget of the AutoScript adapter (DESIGN 4.0).

Every vendor attribute access is a network round trip on real hardware. The
adapter is the single writer of instrument state, so after a first (cold)
acquisition the hot path must serve state from its write-through cache:
a thousand-tile atlas pays zero extra reads instead of six per tile.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.config import AutoScriptBackendConfig
from autoacem.instrument.types import ScanSettings, StagePosition


class _Counter:
    def __init__(self) -> None:
        self.reads: dict[str, int] = {}

    def hit(self, name: str) -> None:
        self.reads[name] = self.reads.get(name, 0) + 1


class _FakePosition:
    x, y, z, a, b = 1e-6, 2e-6, 0.0, 0.0, 0.0


class _FakeStage:
    def __init__(self, counter: _Counter) -> None:
        self._counter = counter

    @property
    def position(self) -> _FakePosition:
        self._counter.hit("stage.position")
        return _FakePosition()

    def absolute_move(self, pos: object) -> None:
        pass

    def relative_move(self, pos: object) -> None:
        pass


class _FakeFocusChannel:
    def __init__(self, counter: _Counter, name: str) -> None:
        self._counter = counter
        self._name = name
        self._defocus = 1e-6

    @property
    def defocus(self) -> float:
        self._counter.hit(self._name)
        return self._defocus

    @defocus.setter
    def defocus(self, value: float) -> None:
        self._defocus = value


class _FakeBlanker:
    def __init__(self, counter: _Counter) -> None:
        self._counter = counter
        self._blanked = False

    @property
    def is_beam_blanked(self) -> bool:
        self._counter.hit("blanked")
        return self._blanked

    def blank(self) -> None:
        self._blanked = True

    def unblank(self) -> None:
        self._blanked = False


class _FakeOptics:
    def __init__(self, counter: _Counter) -> None:
        self._counter = counter
        self._mode = "Stem"
        self._fov = 2e-6
        self.blanker = _FakeBlanker(counter)

        class _Focusing:
            pass

        class _Stem:
            pass

        self.focusing = _Focusing()
        self.focusing.stem = _Stem()
        # STEM defocus is the objective channel; intensity is
        # parked and off the hot path, so it gets no round-trip counter.
        self.focusing.stem.objective = _FakeFocusChannel(counter, "defocus.stem")
        self.focusing.stem.intensity = SimpleNamespace(defocus=0.0)
        self.focusing.tem = _FakeFocusChannel(counter, "defocus.tem")

    @property
    def optical_mode(self) -> str:
        self._counter.hit("mode")
        return self._mode

    @optical_mode.setter
    def optical_mode(self, value: str) -> None:
        self._mode = value

    @property
    def scan_field_of_view(self) -> float:
        self._counter.hit("fov")
        return self._fov

    @scan_field_of_view.setter
    def scan_field_of_view(self, value: float) -> None:
        self._fov = value

    @property
    def scan_rotation(self) -> float:
        self._counter.hit("scan_rotation")
        return 0.0


class _FakeImage:
    data = np.zeros((64, 64), dtype=np.uint16)
    metadata = None  # forces the fov/size pixel-size fallback


class _FakeAcquisition:
    def acquire_stem_images(self, detectors: list, size: int, dwell: float) -> list:
        return [_FakeImage() for _ in detectors]


class _FakeClient:
    def __init__(self, counter: _Counter) -> None:
        self.optics = _FakeOptics(counter)
        self.specimen = type("S", (), {})()
        self.specimen.stage = _FakeStage(counter)
        self.acquisition = _FakeAcquisition()

    def disconnect(self) -> None:
        pass


_STATE_READS = ("mode", "fov", "defocus.stem", "stage.position", "blanked", "scan_rotation")


def _adapter() -> tuple[AutoScriptMicroscope, _Counter]:
    counter = _Counter()
    adapter = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="test"),
        client_factory=lambda: _FakeClient(counter),
    )
    return adapter, counter


def test_hot_acquisitions_pay_zero_state_reads() -> None:
    adapter, counter = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)

    adapter.acquire_stem_frames(settings, ["HAADF"])  # cold: one read per item
    cold = {k: counter.reads.get(k, 0) for k in _STATE_READS}
    assert all(v == 1 for v in cold.values()), cold

    for _ in range(10):  # hot: the cache serves everything
        adapter.acquire_stem_frames(settings, ["HAADF"])
    hot = {k: counter.reads.get(k, 0) for k in _STATE_READS}
    assert hot == cold, f"hot path leaked round trips: {hot} vs {cold}"


def test_writes_keep_cache_warm_but_relative_moves_do_not() -> None:
    adapter, counter = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    adapter.acquire_stem_frames(settings, ["HAADF"])

    adapter.set_defocus(5e-7)
    adapter.set_field_of_view(1e-6)
    adapter.blank_beam()
    adapter.unblank_beam()
    adapter.move_stage(StagePosition(x=3e-6), relative=False)  # merges into cache
    before = dict(counter.reads)
    frames = adapter.acquire_stem_frames(settings, ["HAADF"])
    assert dict(counter.reads) == before  # our own writes never force re-reads
    assert frames[0].metadata.defocus_m == 5e-7
    assert frames[0].metadata.stage.x == 3e-6
    assert frames[0].metadata.stage.y == 2e-6  # untouched axis kept from cache

    adapter.move_stage(StagePosition(z=1e-7), relative=True)  # offsets: unknown result
    adapter.acquire_stem_frames(settings, ["HAADF"])
    assert counter.reads["stage.position"] == before["stage.position"] + 1


def test_refresh_state_forces_full_reread() -> None:
    adapter, counter = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    adapter.acquire_stem_frames(settings, ["HAADF"])
    adapter.refresh_state()
    adapter.acquire_stem_frames(settings, ["HAADF"])
    assert all(counter.reads[k] == 2 for k in _STATE_READS), counter.reads
