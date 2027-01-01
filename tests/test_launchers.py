"""Desktop launchers: the double-click icons over an existing checkout.

Nothing here bundles Python — the launchers point at the repo's own venv,
which is how the app already runs. Twin-only, filesystem-only tests.
"""

from __future__ import annotations

import os
import plistlib
from pathlib import Path

from autoacem.cli import main
from autoacem.launchers import write_macos_app


def test_macos_app_bundle_launches_the_console_from_the_repo_venv(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    python = repo / ".venv" / "bin" / "python"
    python.write_text("#!/bin/sh\n")
    config = repo / "configs" / "twin-half-grid.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("name: t\n")

    app = write_macos_app(tmp_path / "Applications", repo_root=repo, config=config)

    assert app == tmp_path / "Applications" / "AutoACEM.app"
    plist = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    assert plist["CFBundleName"] == "AutoACEM"
    stub = app / "Contents" / "MacOS" / plist["CFBundleExecutable"]
    assert os.access(stub, os.X_OK)
    text = stub.read_text()
    assert str(python) in text
    assert str(config) in text
    assert "-m autoacem" in text and "console" in text


def test_launcher_subcommand_writes_the_app_where_asked(tmp_path: Path) -> None:
    config = tmp_path / "site.yaml"
    config.write_text("name: t\nbackend:\n  kind: twin\n")

    code = main(["launcher", "--dest", str(tmp_path / "apps"), "--config", str(config)])

    assert code == 0
    assert (tmp_path / "apps" / "AutoACEM.app" / "Contents" / "Info.plist").is_file()


def test_macos_bundle_claims_acem_documents(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")
    config = repo / "site.yaml"
    config.write_text("name: t\n")
    app = write_macos_app(tmp_path / "Applications", repo_root=repo, config=config)
    plist = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    (doc_type,) = plist["CFBundleDocumentTypes"]
    assert doc_type["CFBundleTypeExtensions"] == ["acem"]
    assert doc_type["LSHandlerRank"] == "Owner"


def test_windows_shortcut_script_registers_the_acem_association() -> None:
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "make_windows_shortcut.ps1"
    ).read_text(encoding="utf-8")
    assert r"Software\Classes\.acem" in script
    assert "AutoACEM.Session" in script
    assert '--session `"%1`"' in script
