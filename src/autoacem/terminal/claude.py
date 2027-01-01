"""How the console's Claude panel starts Claude Code (DESIGN §3.26).

The panel hosts the ``claude`` CLI itself, the same program an operator runs
in a terminal. Everything about *what* to run is decided here, free of Qt, so
that ``autoacem doctor`` can ask the same questions the panel will:

- **which executable**: ``claude.command`` from the site config when given, otherwise
  ``PATH``, otherwise the places Claude Code's installers put it. A console started
  by double-clicking a ``.acem`` door inherits Explorer's PATH, not a shell's, so
  the standard install locations are probed rather than assumed.
- **where**: the repository checkout when the console runs from one, so Claude Code
  reads ``CLAUDE.md`` and the docs exactly as it does in a terminal. Otherwise the
  session folder.
- **what it is told**: a short note about the console it is running in (which config,
  which backend, which session and where its files are). It is written to a file
  under the session's hidden tree and passed with ``--append-system-prompt-file``.
  It is not passed as an argument because an npm-installed ``claude.cmd`` runs
  through cmd.exe, which ends a command at a newline and expands ``%``.
- **what it reports**: a PostToolUse hook on Read (``seen``), added with
  ``--settings`` from a file beside the note, so every picture Claude reads shows
  up in the panel's "Claude's view".

The CLI keeps every capability it has in a terminal (shell, edits, its own permission
prompts). By design the panel is that terminal, not an agent interface: an
allowlist belongs to a future MCP interface, not here.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .seen import ENV_VIEWS
from .views import CLAUDE_DIR, views_dir

#: Folder under a session's hidden tree that holds the panel's context note,
#: the hook settings, the view spool and the pictures (``views``).
CONTEXT_DIR = CLAUDE_DIR
CONTEXT_NAME = "console-context.md"
SETTINGS_NAME = "settings.json"

#: Environment the console sets for its Claude so scripts it writes can find the
#: session without being told. Documented in DESIGN §3.26.
ENV_CONSOLE_PID = "AUTOACEM_CONSOLE_PID"
ENV_CONFIG = "AUTOACEM_CONFIG"
ENV_BACKEND = "AUTOACEM_BACKEND"
ENV_SESSION_FOLDER = "AUTOACEM_SESSION_FOLDER"
ENV_SESSION_DOOR = "AUTOACEM_SESSION_DOOR"


@dataclass(frozen=True)
class ConsoleContext:
    """What the console knows about itself that its Claude should too."""

    site: str
    backend: str
    config_path: Path | None
    session_name: str
    operator: str
    session_folder: Path
    session_internal: Path
    session_door: Path | None
    console_pid: int = field(default_factory=os.getpid)

    @property
    def is_scratch(self) -> bool:
        return self.session_door is None


@dataclass(frozen=True)
class ClaudeLaunch:
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    context_file: Path
    settings_file: Path
    views_dir: Path


def find_repository_root(start: Path | None = None) -> Path | None:
    """The AutoACEM checkout this code runs from, or ``None`` for an installed wheel."""
    here = Path(__file__).resolve() if start is None else Path(start).resolve()
    for folder in (here, *here.parents):
        if (
            (folder / "pyproject.toml").is_file()
            and (folder / "CLAUDE.md").is_file()
            and (folder / "src" / "autoacem").is_dir()
        ):
            return folder
    return None


def _install_locations(env: Mapping[str, str]) -> list[Path]:
    """Where Claude Code's installers put the CLI, most likely first."""
    home = Path(env.get("USERPROFILE") or env.get("HOME") or Path.home())
    if sys.platform == "win32":
        appdata = env.get("APPDATA")
        found = [
            home / ".local" / "bin" / "claude.exe",  # the native installer
            home / ".claude" / "local" / "claude.exe",
            home / ".claude" / "local" / "claude.cmd",
        ]
        if appdata:
            found.append(Path(appdata) / "npm" / "claude.cmd")  # npm install -g
        return found
    return [
        home / ".local" / "bin" / "claude",
        home / ".claude" / "local" / "claude",
        Path("/opt/homebrew/bin/claude"),
        Path("/usr/local/bin/claude"),
    ]


def find_claude(command: str | None = None, env: Mapping[str, str] | None = None) -> Path | None:
    """Resolve the CLI to run: the configured command, else PATH, else an install location."""
    env = os.environ if env is None else env
    search_path = env.get("PATH", os.defpath)
    if command:
        candidate = Path(command).expanduser()
        if candidate.is_file():
            return candidate
        resolved = shutil.which(command, path=search_path)
        return Path(resolved) if resolved else None
    resolved = shutil.which("claude", path=search_path)
    if resolved:
        return Path(resolved)
    for candidate in _install_locations(env):
        if candidate.is_file():
            return candidate
    return None


def python_command(python: str | None = None) -> str:
    """The console's interpreter as a command prefix a hook shell can run.

    Quoted only when the path has a space; forward slashes on Windows, which
    Git Bash (where Claude Code runs hooks there) and CreateProcess both take.
    """
    path = python or sys.executable
    if sys.platform == "win32":
        path = path.replace("\\", "/")
    return f'"{path}"' if any(ch.isspace() for ch in path) else path


def hook_settings(python_cmd: str) -> dict:
    """Claude Code settings the console adds with ``--settings`` (merged with the
    operator's own): a PostToolUse hook on Read that reports pictures (``seen``)."""
    return {
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": "Read",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{python_cmd} -m autoacem.terminal.seen",
                            "timeout": 10,
                        }
                    ],
                }
            ]
        }
    }


def render_context(ctx: ConsoleContext, *, python_cmd: str | None = None) -> str:
    """The note appended to Claude Code's system prompt inside the console."""
    py = python_cmd or python_command()
    session = (
        "a scratch session (no door; nothing attributed to an operator)"
        if ctx.is_scratch
        else f"session {ctx.session_name!r} of operator {ctx.operator or '(unnamed)'}, "
        f"door {ctx.session_door}"
    )
    config = str(ctx.config_path) if ctx.config_path is not None else "(not recorded)"
    intro = (
        "You are Claude Code in the Claude panel of the AutoACEM operator console: "
        "the operator talks to you from a terminal docked in the console window "
        "(or popped out of it)."
    )
    ownership = (
        "The console owns the live connection to the instrument. AutoACEM's "
        "adapter is the single writer of instrument state and tracks what it "
        "wrote, so a second client driving the column from here leaves the "
        "console's picture of it wrong. Before you connect to the instrument "
        "yourself, say so and ask. When the operator wants an acquisition, "
        "prefer telling them which recipe to run in the console and with which "
        "parameters."
    )
    variables = (
        f"Scripts you run see {ENV_SESSION_FOLDER}, {ENV_SESSION_DOOR}, "
        f"{ENV_CONFIG}, {ENV_BACKEND} and {ENV_CONSOLE_PID} in their environment."
    )
    pictures = (
        "The operator sees what you see. Every image you open with Read (PNG, "
        "JPEG, GIF, WebP, BMP) appears beside this terminal in the console's "
        "\"Claude's view\". Pictures the operator sends you from an image window "
        "arrive pasted into the prompt with a one-line caption; the JSON file of "
        "the same name beside each one holds its key, frame, pixel size and "
        "levels. Stored frames are HDF5, which you cannot see: run "
        f"`{py} -m autoacem look --list` for the session's series and "
        f"`{py} -m autoacem look <key> [--frame N]` to render one. It prints the "
        "PNG's path and its scale; then Read that PNG."
    )
    lines = [
        "# Running inside the AutoACEM console",
        "",
        intro,
        "",
        f"- Console process: pid {ctx.console_pid}",
        f"- Site config: {ctx.site!r}, file {config}",
        f"- Backend: {ctx.backend}",
        f"- Session: {session}",
        f"- Session folder: {ctx.session_folder}",
        f"- Session stores (DataStore, positions, logs/events.jsonl): {ctx.session_internal}",
        "",
        ownership,
        "",
        pictures,
        "",
        variables,
        "",
    ]
    return "\n".join(lines)


def terminal_environment(base: Mapping[str, str], ctx: ConsoleContext) -> dict[str, str]:
    """The child's environment: the console's own, as a terminal emulator would set it."""
    env = dict(base)
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    # A console started from VS Code's terminal inherits TERM_PROGRAM=vscode, and
    # the CLI would then believe it runs inside VS Code.
    env["TERM_PROGRAM"] = "AutoACEM"
    env.pop("TERM_PROGRAM_VERSION", None)
    env[ENV_CONSOLE_PID] = str(ctx.console_pid)
    env[ENV_BACKEND] = ctx.backend
    env[ENV_SESSION_FOLDER] = str(ctx.session_folder)
    env[ENV_VIEWS] = str(views_dir(ctx.session_internal))
    if ctx.config_path is not None:
        env[ENV_CONFIG] = str(ctx.config_path)
    else:
        env.pop(ENV_CONFIG, None)
    if ctx.session_door is not None:
        env[ENV_SESSION_DOOR] = str(ctx.session_door)
    else:
        env.pop(ENV_SESSION_DOOR, None)
    return env


def build_launch(
    executable: Path,
    ctx: ConsoleContext,
    *,
    extra_args: Sequence[str] = (),
    cwd: Path | None = None,
    resume: bool = False,
    base_env: Mapping[str, str] | None = None,
    python: str | None = None,
) -> ClaudeLaunch:
    """Everything the panel needs to start one Claude, its files written.

    ``resume`` adds ``--continue``: the most recent conversation in ``cwd``, which
    is what reopening the panel after a console restart should offer. ``python``
    is the interpreter the hook and ``autoacem look`` run with (default: this one).
    """
    workdir = Path(cwd) if cwd is not None else (find_repository_root() or ctx.session_folder)
    folder = ctx.session_internal / CONTEXT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    py = python_command(python)
    context_file = folder / CONTEXT_NAME
    context_file.write_text(render_context(ctx, python_cmd=py), encoding="utf-8")
    # A file, not a JSON argument: through an npm claude.cmd, cmd.exe would
    # mangle the quotes.
    settings_file = folder / SETTINGS_NAME
    settings_file.write_text(json.dumps(hook_settings(py), indent=2), encoding="utf-8")
    argv: list[str] = [
        str(executable),
        "--append-system-prompt-file",
        str(context_file),
        "--settings",
        str(settings_file),
    ]
    if _outside(ctx.session_folder, workdir):
        argv += ["--add-dir", str(ctx.session_folder)]
    if resume:
        argv.append("--continue")
    argv += list(extra_args)
    env = terminal_environment(os.environ if base_env is None else base_env, ctx)
    return ClaudeLaunch(
        argv=tuple(argv),
        cwd=workdir,
        env=env,
        context_file=context_file,
        settings_file=settings_file,
        views_dir=views_dir(ctx.session_internal),
    )


def _outside(folder: Path, workdir: Path) -> bool:
    try:
        Path(folder).resolve().relative_to(Path(workdir).resolve())
    except ValueError:
        return True
    return False


__all__ = [
    "ClaudeLaunch",
    "ConsoleContext",
    "build_launch",
    "find_claude",
    "find_repository_root",
    "hook_settings",
    "python_command",
    "render_context",
    "terminal_environment",
]
