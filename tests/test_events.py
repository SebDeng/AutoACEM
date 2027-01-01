"""Tests for the event bus and the JSONL audit sink."""

from __future__ import annotations

import json
from pathlib import Path

from autoacem.events import Event, EventBus, JsonlSink


def test_emit_returns_event_and_notifies_subscribers() -> None:
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    event = bus.emit("tester", "unit.ping", {"a": 1})
    assert isinstance(event, Event)
    assert event.source == "tester"
    assert event.kind == "unit.ping"
    assert event.payload == {"a": 1}
    assert event.time.tzinfo is not None
    assert seen == [event]


def test_emit_default_payload_is_empty_dict() -> None:
    bus = EventBus()
    event = bus.emit("tester", "unit.ping")
    assert event.payload == {}


def test_unsubscribe_stops_delivery_and_is_idempotent() -> None:
    bus = EventBus()
    seen: list[Event] = []
    unsubscribe = bus.subscribe(seen.append)
    bus.emit("tester", "one")
    unsubscribe()
    unsubscribe()  # second call must be harmless
    bus.emit("tester", "two")
    assert [e.kind for e in seen] == ["one"]


def test_failing_subscriber_does_not_block_others() -> None:
    bus = EventBus()
    seen: list[Event] = []

    def bad(_event: Event) -> None:
        raise RuntimeError("subscriber exploded")

    bus.subscribe(bad)
    bus.subscribe(seen.append)
    event = bus.emit("tester", "unit.ping")  # must not raise
    assert seen == [event]


def test_jsonl_sink_appends_parseable_lines(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "events.jsonl"  # parent dir must be auto-created
    bus = EventBus()
    bus.subscribe(JsonlSink(path))
    bus.emit("tester", "first", {"n": 1})
    bus.emit("tester", "second", {"n": 2})
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert [r["kind"] for r in records] == ["first", "second"]
    assert records[0]["source"] == "tester"
    assert records[0]["payload"] == {"n": 1}
    assert "time" in records[0]
