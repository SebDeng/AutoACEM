"""What Claude has looked at: the spool between Claude Code and the console (DESIGN §3.26).

Claude Code puts an image in front of the model only when its Read tool opens one,
or when the operator pastes or drops one into the prompt. The console starts its
Claude with a PostToolUse hook on Read, which is this module run as
``python -m autoacem.terminal.seen``. For each image Claude reads it drops one small
JSON file into the session's ``.autoacem/claude/views/`` folder; the console's
Claude panel watches that folder and shows each image as it arrives. Code, text and
every other file Claude reads are ignored: the panel is for the pictures.

A folder of one-file-per-event, not a socket: two Reads in parallel run two hooks
at once, and a file renamed into place cannot interleave with another. A folder
also outlives the console, so a reopened session still has its history. It works
the same when the session folder is on a network share.

Standard library only: the hook runs once per Read, so it must start fast, and it
must never fail the tool it observes. Every error is swallowed and the exit is 0.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

#: The spool folder, set in Claude's environment by the console.
ENV_VIEWS = "AUTOACEM_CLAUDE_VIEWS"

#: What Claude Code's Read shows the model as a picture.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})

#: How an image reached Claude: it read it, or the operator sent, pasted or dropped it.
SOURCES = ("read", "sent", "pasted", "dropped")


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def record(spool: Path, image: Path, source: str, **extra: object) -> Path:
    """Append one entry to the spool; returns the entry's file."""
    spool.mkdir(parents=True, exist_ok=True)
    # Sortable by time, unique across processes: the panel reads them in order.
    name = f"{time.time_ns():020d}-{os.getpid()}-{secrets.token_hex(2)}.json"
    entry = {
        "image": str(image),
        "source": source,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
    }
    temporary = spool / f".{name}.tmp"
    temporary.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, spool / name)
    return spool / name


def read_spool(spool: Path, after: str = "") -> list[tuple[str, dict]]:
    """The entries named after ``after``, oldest first, as (name, entry)."""
    try:
        names = sorted(
            name
            for name in os.listdir(spool)
            if name.endswith(".json") and not name.startswith(".") and name > after
        )
    except OSError:
        return []
    entries: list[tuple[str, dict]] = []
    for name in names:
        try:
            entry = json.loads((spool / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(entry, dict) and isinstance(entry.get("image"), str):
            entries.append((name, entry))
    return entries


def image_from_event(event: dict) -> Path | None:
    """The image a PostToolUse event says Claude just read, or ``None``."""
    if event.get("tool_name") != "Read":
        return None
    tool_input = event.get("tool_input")
    raw = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = Path(str(event.get("cwd") or os.getcwd())) / path
    if not is_image(path) or not path.is_file():
        return None
    return path


def main() -> int:
    try:
        spool = os.environ.get(ENV_VIEWS)
        if spool:
            # Claude Code writes UTF-8; a localized Windows stdin would not decode it.
            event = json.loads(sys.stdin.buffer.read().decode("utf-8"))
            image = image_from_event(event) if isinstance(event, dict) else None
            if image is not None:
                record(Path(spool), image, "read")
    except Exception:  # noqa: BLE001, S110 — a hook must never fail the Read it watches
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
