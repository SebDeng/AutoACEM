"""Desktop launchers: double-click icons over an existing checkout.

The app is not "packaged": it runs from a repo checkout with a uv-managed
venv. What a double-click icon needs is only an entry that opens no console
window and knows where the checkout is:

* macOS — a minimal ``AutoACEM.app`` whose executable stub ``exec``\\ s the
  repo venv's Python as ``python -m autoacem console``. Generated here,
  because the stub bakes in this machine's absolute paths.
* Windows — a desktop shortcut targeting ``.venv\\Scripts\\pythonw.exe -m
  autoacem console`` (``pythonw`` owns no console window). Shortcuts are COM
  objects, so that generator is ``scripts/make_windows_shortcut.ps1``.

The vendor SDK never enters any launcher: the console imports it lazily
from the machine's own installation, exactly as when launched by hand.
"""

from __future__ import annotations

import plistlib
import stat
from pathlib import Path

_APP_NAME = "AutoACEM"
_STUB_NAME = "autoacem-console"


def write_macos_app(destination: Path, *, repo_root: Path, config: Path) -> Path:
    """Write ``AutoACEM.app`` under ``destination`` and return its path.

    The bundle is three files: Info.plist, an executable shell stub, and
    nothing else. The stub bakes in this checkout's venv Python and the
    chosen site config, and reports a missing venv through a dialog rather
    than dying silently — a double-click has no terminal to complain to.
    """
    repo_root = repo_root.resolve()
    config = config.resolve()
    python = repo_root / ".venv" / "bin" / "python"

    app = destination / f"{_APP_NAME}.app"
    macos_dir = app / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True, exist_ok=True)
    (app / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps(
            {
                "CFBundleName": _APP_NAME,
                "CFBundleDisplayName": _APP_NAME,
                "CFBundleIdentifier": "org.autoacem.console",
                "CFBundleExecutable": _STUB_NAME,
                "CFBundlePackageType": "APPL",
                "LSMinimumSystemVersion": "11.0",
                # Double-clicking a session's .acem file opens the console on
                # it: LaunchServices hands the path to the running Qt app as a
                # FileOpen event (console._ConsoleApplication).
                "CFBundleDocumentTypes": [
                    {
                        "CFBundleTypeName": "AutoACEM session",
                        "CFBundleTypeExtensions": ["acem"],
                        "CFBundleTypeRole": "Editor",
                        "LSHandlerRank": "Owner",
                    }
                ],
            }
        )
    )
    stub = macos_dir / _STUB_NAME
    stub.write_text(
        "#!/bin/bash\n"
        f'PYTHON="{python}"\n'
        'if [ ! -x "$PYTHON" ]; then\n'
        '  osascript -e \'display alert "AutoACEM" message '
        f'"No venv at {python}. Run uv sync in the checkout first."\' \n'
        "  exit 1\n"
        "fi\n"
        f'cd "{repo_root}"\n'
        f'exec "$PYTHON" -m autoacem console --config "{config}"\n'
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return app


__all__ = ["write_macos_app"]
