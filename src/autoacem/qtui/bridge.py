"""EventBus → Qt bridge: engine events delivered on the GUI thread.

Recipes run on worker threads; the bus calls subscribers there. Emitting a Qt
signal from a non-GUI thread is safe — the connection is queued — so this
QObject is the entire thread boundary of the console.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..events import Event, EventBus


class EventBridge(QObject):
    """Re-emits every bus event as a Qt signal on the GUI thread."""

    event_received = Signal(object)  # Event

    def __init__(self, bus: EventBus, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._unsubscribe = bus.subscribe(self._on_event)

    def _on_event(self, event: Event) -> None:
        self.event_received.emit(event)

    def close(self) -> None:
        self._unsubscribe()


class LiveFrameBridge(QObject):
    """Microscope live-sink → Qt signal: partial frames on the GUI thread.

    Deliberately a separate in-process channel, NOT the EventBus: image
    arrays must never enter the event stream (the JSONL sink would try to
    serialize them, and the log would drown in per-band noise). ``as_sink``
    is handed to ``Microscope.set_live_sink`` and is called from the recipe
    worker thread; emitting the signal from there is thread-safe — the
    cross-thread connection is queued onto the GUI thread.
    """

    partial_received = Signal(object, dict)  # (np.ndarray partial frame, info)

    def as_sink(self, data: object, info: dict) -> None:
        """Thread-safe live sink: forward one partial frame to the GUI thread."""
        self.partial_received.emit(data, info)


__all__ = ["EventBridge", "LiveFrameBridge"]
