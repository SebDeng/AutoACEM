"""Backend adapters implementing the Microscope command surface.

``AutoScriptMicroscope`` and ``HybridTwinMicroscope`` are exported lazily
(module ``__getattr__``) so that importing this package never touches the
AutoScript adapter module — the vendor client package is optional and
site-installed, never a dependency.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .twin import TwinMicroscope

if TYPE_CHECKING:  # pragma: no cover - typing aid only
    from .autoscript import AutoScriptMicroscope
    from .hybrid import HybridTwinMicroscope

__all__ = ["AutoScriptMicroscope", "HybridTwinMicroscope", "TwinMicroscope"]


def __getattr__(name: str) -> object:
    if name == "AutoScriptMicroscope":
        from .autoscript import AutoScriptMicroscope

        return AutoScriptMicroscope
    if name == "HybridTwinMicroscope":
        from .hybrid import HybridTwinMicroscope

        return HybridTwinMicroscope
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
