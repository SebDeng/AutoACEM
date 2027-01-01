"""A trial's record as a timeline: the reader the rows ``autoacem trial`` writes must keep satisfying.

A trial's time runs from its T0 (the reload) to the stack being written. A step's time runs from the
end of the step before it, so the gaps between steps, which are the operator deciding, count toward
the step they lead to.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ORDER = ("t0", "lamella", "height", "stem", "focus", "tune", "tilt", "place", "image")


def sec(a: str, b: str) -> float:
    start, end = (datetime.strptime(t, "%H:%M:%S") for t in (a, b))  # noqa: DTZ007 - clock times
    return (end - start).total_seconds() % 86400


def read_trial(path: Path) -> dict:
    rows = [json.loads(line.lstrip("\ufeff")) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    head = rows[0]
    steps = {r["step"]: r for r in rows[1:]}
    out = {"number": head.get("number"), "driver": head.get("driver"), "steps": {}, "data": {k: v.get("data", {}) for k, v in steps.items()}}
    t0 = steps.get("t0")
    if not t0:
        return out
    out["t0"] = t0["start"]
    out["valves_open"] = t0["data"].get("valves_open")
    prev = t0["start"]
    for name in ORDER:
        s = steps.get(name)
        if not s:
            continue
        end = s["data"].get("stack_done") if name == "image" and s["data"].get("stack_done") else s["end"]
        if name == "t0":
            out["steps"][name] = sec(t0["start"], s["data"].get("valves_open") or s["end"])
            prev = s["data"].get("valves_open") or s["end"]
        else:
            out["steps"][name] = sec(prev, end)
            prev = end
    img = steps.get("image")
    if img and img["data"].get("stack_done"):
        out["total"] = sec(t0["start"], img["data"]["stack_done"])
        out["pass"] = img["data"].get("pass", "no stack")
    return out
