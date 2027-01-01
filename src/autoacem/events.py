"""The event bus — seed of the observation plane.

Everything notable (recipe lifecycle, adapter commands, telemetry) is emitted
as an Event. Subscribers never affect the emitter: a failing subscriber is
recorded and skipped, because observation must not perturb control.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    time: datetime
    source: str  # e.g. "engine", "adapter.twin", "recipe.single_haadf"
    kind: str  # e.g. "recipe.started", "command", "frame.acquired"
    payload: dict[str, Any] = Field(default_factory=dict)


Subscriber = Callable[[Event], None]


class EventBus:
    """Thread-safe in-process pub/sub."""

    def __init__(self) -> None:
        self._subscribers: list[Subscriber] = []
        self._lock = threading.Lock()

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        """Register a subscriber; returns an unsubscribe callable."""
        with self._lock:
            self._subscribers.append(subscriber)

        def unsubscribe() -> None:
            with self._lock:
                if subscriber in self._subscribers:
                    self._subscribers.remove(subscriber)

        return unsubscribe

    def emit(self, source: str, kind: str, payload: dict[str, Any] | None = None) -> Event:
        event = Event(
            time=datetime.now(UTC),
            source=source,
            kind=kind,
            payload=payload or {},
        )
        with self._lock:
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber(event)
            except Exception:  # observation must never perturb control
                logger.exception("event subscriber failed; continuing")
        return event


class JsonlSink:
    """Append events to a JSON-lines file — the minimal audit log."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def __call__(self, event: Event) -> None:
        line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


__all__ = ["Event", "EventBus", "JsonlSink", "Subscriber"]
