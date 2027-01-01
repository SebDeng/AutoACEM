"""The lift-out carriers' templates: 21 half-grid layouts, as data (DESIGN §3.38).

Each entry of ``data/liftout_templates.json`` holds the numbers of one layout and is named by
its shape: the post count and what sets the layout apart. A spec names one with
``liftout.template`` and gives its values under ``liftout.templates.<name>``
(``worlds._liftout_spec``).
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    text = resources.files("autoacem_scene").joinpath("data/liftout_templates.json").read_text(
        encoding="utf-8"
    )
    return json.loads(text)


def liftout_templates() -> dict[str, dict[str, Any]]:
    """Every template by name: a fresh copy, so a caller may change its own."""
    return json.loads(json.dumps(_load()["templates"]))


def liftout_spec(name: str, **spec: Any) -> dict[str, Any]:
    """A half-grid spec that draws the template ``name``, with any other spec keys given."""
    templates = liftout_templates()
    if name not in templates:
        raise KeyError(f"no lift-out template {name!r}; the templates are {sorted(templates)}")
    return {f"liftout.templates.{name}": templates[name], "liftout.template": name, **spec}


__all__ = ["liftout_spec", "liftout_templates"]
