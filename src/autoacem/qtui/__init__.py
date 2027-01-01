"""Qt operator console (PySide6 + pyqtgraph): the desktop face of AutoACEM.

Workspace panels in the manner of Nion Swift, one unified control bar, and two
themes, light by default. The console runs the engine in-process; the FastAPI
service remains the API/agent face.
"""

from __future__ import annotations

import ctypes
import os
import sys


def _preload_windows_icu() -> None:
    """Pin System32's ICU before Qt loads (conda-based interpreters).

    Conda distributions call ``os.add_dll_directory`` on their ``Library/bin``,
    which can hold an old ICU (58-era) ``icuuc.dll`` without the unsuffixed
    exports that Qt >= 6.11's ``Qt6Core.dll`` links against. User DLL
    directories are searched *before* System32, so ``import PySide6.QtCore``
    dies with ``WinError 127`` unless the Windows ICU shim is already in
    memory. Preloading it by full path pins the correct module by name;
    a no-op everywhere else.
    """
    if sys.platform != "win32":
        return
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for name in ("icuuc.dll", "icuin.dll"):
        path = os.path.join(system32, name)
        if os.path.isfile(path):
            try:
                ctypes.WinDLL(path)
            except OSError:
                pass  # let the Qt import surface the real error


_preload_windows_icu()
