"""Before/after observation of a column action: what the operator's screen showed.

The observation is a grab of the window that mirrors the TEM UI on this PC. A
frame can mislead in three ways: the TEM UI is hidden behind something else, the
FluCam display mode changed between two frames then compared, or the frame was
read mid-normalisation after a fixed sleep. So every frame carries its
usability and display mode, and an after-frame is taken only once the view has settled
(``wait_settled``), or says it never did.

The observer is pluggable: :class:`VncObserver` on Windows, :class:`NullObserver`
(no frames, said so) on the twin and every other machine. The pixel geometry is
the site's (``VncObserverConfig``); a changed layout reads
as "UI not visible", never as a wrong reading.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..config import VncObserverConfig
from .journal import Journal

#: Edge of the square thumbnail two frames are compared at.
_THUMB_PX = 113


@dataclass(frozen=True)
class Observation:
    """One grabbed frame: its path relative to the run folder (``None`` if no
    frame was taken) and what ``frame_info`` says about it."""

    path: str | None
    info: dict[str, Any] = field(default_factory=dict)


class Observer(Protocol):
    name: str

    def grab(self, label: str, *, settle: bool = False, min_wait_s: float = 0.0) -> Observation: ...


class ObserverUnavailable(RuntimeError):
    """The observer cannot grab on this machine right now (no viewer, not Windows)."""


class NullObserver:
    """No frames: the twin, and any machine with no mirrored TEM UI."""

    def __init__(self, note: str = "no observer configured") -> None:
        self.name = "none"
        self.note = note

    def grab(self, label: str, *, settle: bool = False, min_wait_s: float = 0.0) -> Observation:
        return Observation(path=None, info={"observer": "none", "note": self.note})


# -- frame analysis ------------------------------------------------------------


def _rgb(image: Any) -> np.ndarray:
    """An RGB image as an int16 (H, W, 3) array, from an array, a PIL image or a path."""
    if isinstance(image, np.ndarray):
        array = image
    else:
        if isinstance(image, (str, Path)):
            from PIL import Image

            image = Image.open(image)
        array = np.asarray(image.convert("RGB"))
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    return np.asarray(array[..., :3], dtype=np.int16)


def frame_info(image: Any, config: VncObserverConfig) -> dict[str, Any]:
    """Is this frame usable, and what was the FluCam display doing?

    ``ui_visible``: the TEM UI's dark-red overlay is in the FluCam view (the
    desktop shown when the UI is hidden has orange pixels the green test
    excludes). ``display``: the lit display-mode buttons. ``signal``: the view
    has any contrast. Read nothing into a frame whose ``ui_visible`` is False.
    """
    a = _rgb(image)
    min_w, min_h = config.min_frame_px
    if a.shape[0] < min_h or a.shape[1] < min_w:
        return {"ui_visible": False, "note": f"unexpected frame size {a.shape[1]}x{a.shape[0]}"}
    x0, y0, x1, y1 = config.flucam_box
    view = a[y0:y1, x0:x1]
    red = (
        (view[..., 0] > view[..., 1] + 40)
        & (view[..., 0] > view[..., 2] + 40)
        & (view[..., 1] < 80)
    )
    ui = int(red.sum()) >= config.min_overlay_px
    modes = []
    y = config.mode_row_y
    for name, x in config.modes.items():
        patch = a[y - 2 : y + 3, x - 25 : x + 26].reshape(-1, 3)
        yellow = (patch[:, 0] > 200) & (patch[:, 1] > 200) & (patch[:, 2] < 150)
        if patch.size and yellow.mean() > 0.6:
            modes.append(name)
    green = view[..., 1].astype(float)[~red]
    if green.size == 0:
        green = np.zeros(1)
    lo, hi = np.percentile(green, 5), np.percentile(green, 99.5)
    return {
        "ui_visible": ui,
        "display": modes if ui else [],
        "signal": bool(hi - lo >= 20),
        "p5": round(float(lo), 1),
        "p99_5": round(float(hi), 1),
        "clipped_low_pct": round(float((green <= 1).mean() * 100), 1),
        "saturated_pct": round(float((green >= 250).mean() * 100), 2),
    }


def _thumb(image: Any, config: VncObserverConfig) -> np.ndarray:
    x0, y0, x1, y1 = config.flucam_box
    view = _rgb(image)[y0:y1, x0:x1, 1].astype(float)
    block = max(1, min(view.shape) // _THUMB_PX)
    rows, cols = (view.shape[0] // block) * block, (view.shape[1] // block) * block
    view = view[:rows, :cols]
    return view.reshape(rows // block, block, cols // block, block).mean(axis=(1, 3))


def frame_diff(a: Any, b: Any, config: VncObserverConfig) -> float:
    """Mean |difference| of two frames' FluCam thumbnails, grey levels."""
    return float(np.mean(np.abs(_thumb(a, config) - _thumb(b, config))))


def wait_settled(
    grab: Callable[[], Any],
    config: VncObserverConfig,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Any, dict[str, Any]]:
    """Grab until ``settle_need`` consecutive differences are below ``settled_diff``
    with the UI visible; return (image, report). A timeout is reported, not hidden:
    a running wobbler or a drifting stage never settles."""
    t0 = clock()
    previous, still, diffs = grab(), 0, []
    while True:
        sleep(config.settle_period_s)
        current = grab()
        diff = frame_diff(previous, current, config)
        diffs.append(round(diff, 2))
        info = frame_info(current, config)
        still = still + 1 if (diff < config.settled_diff and info["ui_visible"]) else 0
        elapsed = round(clock() - t0, 1)
        if still >= config.settle_need:
            return current, {"settled": True, "after_s": elapsed, "diffs": diffs, **info}
        if clock() - t0 > config.settle_timeout_s:
            return current, {
                "settled": False,
                "after_s": elapsed,
                "diffs": diffs,
                "note": "view still changing (wobbler on? normalizing? drift?) or UI hidden",
                **info,
            }
        previous = current


def frame_warnings(infos: list[dict[str, Any]]) -> list[str]:
    """Plain-language warnings to read before interpreting a before/after pair."""
    out: list[str] = []
    labels = ("before", "after")
    real = [(label, info) for label, info in zip(labels, infos, strict=False) if info.get("path")]
    for label, info in real:
        if not info.get("ui_visible"):
            out.append(
                f"{label}-frame: TEM UI NOT VISIBLE (hidden window or changed layout): "
                "do not measure it"
            )
        if info.get("settled") is False:
            out.append(
                f"{label}-frame: view NOT SETTLED after {info.get('after_s')} s "
                f"({info.get('note', '')})"
            )
    if (
        len(real) == 2
        and all(info.get("ui_visible") for _, info in real)
        and real[0][1].get("display") != real[1][1].get("display")
    ):
        out.append(
            f"display mode changed {real[0][1].get('display')} -> {real[1][1].get('display')}: "
            "intensities are not comparable between these frames"
        )
    return out


def same_display(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two frames may be compared by intensity only if both show the UI in the same mode."""
    return bool(
        a.get("ui_visible") and b.get("ui_visible") and a.get("display") == b.get("display")
    )


# -- the window that mirrors the TEM UI ---------------------------------------------


def _find_viewer(title_prefix: str) -> int:  # pragma: no cover - Windows only
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)  # type: ignore[attr-defined]
    def callback(hwnd: int, _: int) -> bool:
        length = user32.GetWindowTextLengthW(hwnd)
        if length and user32.IsWindowVisible(hwnd):
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if buffer.value.startswith(title_prefix):
                found.append(hwnd)
        return True

    user32.EnumWindows(callback, 0)
    if not found:
        raise ObserverUnavailable(f"no window whose title starts with {title_prefix!r}")
    return found[0]


def _grab_window(hwnd: int) -> Any:  # pragma: no cover - Windows only
    """PrintWindow(PW_RENDERFULLCONTENT): renders the window even when covered. Read-only."""
    import ctypes
    import ctypes.wintypes as wt

    from PIL import Image

    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
    user32.SetProcessDPIAware()
    rect = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    hdc_win = user32.GetWindowDC(hwnd)
    hdc = gdi32.CreateCompatibleDC(hdc_win)
    bmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    gdi32.SelectObject(hdc, bmp)
    ok = user32.PrintWindow(hwnd, hdc, 2)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]

    header = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buffer = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(hdc, bmp, 0, h, buffer, ctypes.byref(header), 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(hdc)
    user32.ReleaseDC(hwnd, hdc_win)
    if not ok:
        raise ObserverUnavailable("PrintWindow failed on the mirrored TEM UI")
    return Image.frombuffer("RGB", (w, h), buffer, "raw", "BGRX", 0, 1)


class VncObserver:
    """Grabs the mirrored TEM UI into ``runs/<date>/frames/`` of the journal."""

    def __init__(
        self,
        config: VncObserverConfig,
        journal: Journal,
        *,
        grabber: Callable[[], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = "vnc"
        self._config = config
        self._journal = journal
        self._grabber = grabber
        self._sleep = sleep

    def _grab_image(self) -> Any:
        if self._grabber is not None:
            return self._grabber()
        if self._config.title_prefix is None:  # pragma: no cover - caught by make_observer
            raise ObserverUnavailable("tem.vnc.title_prefix is not configured")
        return _grab_window(_find_viewer(self._config.title_prefix))  # pragma: no cover

    def grab(self, label: str, *, settle: bool = False, min_wait_s: float = 0.0) -> Observation:
        if settle:
            self._sleep(min_wait_s)
            image, info = wait_settled(self._grab_image, self._config, sleep=self._sleep)
        else:
            image = self._grab_image()
            info = frame_info(image, self._config)
        name = f"frames/{time.strftime('%H%M%S')}_{label}.png"
        target = self._journal.run_dir() / name
        if isinstance(image, np.ndarray):
            from PIL import Image

            image = Image.fromarray(np.asarray(image, dtype=np.uint8))
        image.save(target)
        return Observation(path=name, info={"observer": "vnc", "path": name, **info})


def make_observer(kind: str, config: VncObserverConfig, journal: Journal, backend: str) -> Observer:
    """The observer this machine and backend can have.

    ``vnc`` only on Windows, only against the column (a twin has no screen to
    grab), and only with the window's title configured; anything else is a
    :class:`NullObserver` whose note says why, so a missing frame is explained.
    """
    if kind != "vnc":
        return NullObserver("observer: none")
    if backend == "twin":
        return NullObserver("the twin has no screen to grab")
    if sys.platform != "win32":
        return NullObserver("the window observer is Windows-only")
    if config.title_prefix is None:
        return NullObserver("tem.vnc.title_prefix is not configured")
    return VncObserver(config, journal)


__all__ = [
    "NullObserver",
    "Observation",
    "Observer",
    "ObserverUnavailable",
    "VncObserver",
    "frame_diff",
    "frame_info",
    "frame_warnings",
    "make_observer",
    "same_display",
    "wait_settled",
]
