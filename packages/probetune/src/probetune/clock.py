"""The wall clock, as an aware local time: a record says which day and which zone it means."""

from __future__ import annotations

from datetime import UTC, datetime


def now() -> datetime:
    return datetime.now(UTC).astimezone()


__all__ = ["now"]
