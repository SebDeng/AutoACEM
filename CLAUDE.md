# AutoACEM, for coding agents

AutoACEM automates an aberration-corrected STEM and brings a digital twin to develop on. Read
[docs/DESIGN.md](docs/DESIGN.md) before you change code, and [docs/SAFETY.md](docs/SAFETY.md) before anything that could
reach a real instrument. Code cites the design as "DESIGN §x.y".

## Rules

- **Never run against hardware.** Work on the twin (`configs/twin*.yaml`) and the simulators (`--backend sim`). Only a
  person decides to connect a column, and that person watches. Do not set `AUTOACEM_LIVE_AUTOSCRIPT`.
- **Tests use the twin only.** A test never needs an instrument, a network or vendor software.
- **Write a `plan()`, not a `run()`.** A workflow yields messages (`plans/messages.py`) and the driver
  (`plans/driver.py`) executes them. Stop, progress, bounds, state restore and the step record come from the driver.
  Compose with `yield from`, and look in `plans/steps.py` before you write a loop. `recipes/survey_tune_atlas.py` shows
  the pattern. DESIGN §3.5 is the contract.
- **No site constants in code.** Addresses, limits, calibrations and detector names belong in the config
  (`src/autoacem/config.py`). A site's own file goes in `configs/local/`, which git ignores.
- **A new action that can move, expose or retune a column ships off**, and the site's config turns it on. The stage,
  tilt, focus, scans, blanker and detector commands that exist have no such switch (docs/SAFETY.md). Do not widen a
  limit or change a default to make something pass.
- **No vendor software in the repository.** AutoScript and similar clients are imported lazily, in the adapters.
- **The packages stand alone.** Nothing under `packages/` imports `autoacem`. Each tool has a `TOOL-CARD.md` that says
  when it is wrong: read it before you use the tool, and update it when you change what the tool does.
- **Everything committed is in English**, in plain short sentences. Comments say why, not what.

## Commands

```bash
uv sync --extra dev
uv run ruff check .                                 # line length 100; do not reformat lines you did not change
uv run pytest tests -m "not slow"                   # the twin; set QT_QPA_PLATFORM=offscreen without a display
uv run pytest packages/stemnav/tests                # one package
uv run autoacem doctor --config configs/twin.yaml   # the installation
uv run autoacem run --config configs/twin.yaml --recipe single_haadf
```

## Collaboration

`.claude/hooks/guard_git.py` (Claude Code) and `.githooks/` (every git client) refuse what this section forbids. Other
agents run `git config core.hooksPath .githooks` once per checkout. If a guard stops you, do what it says. Do not work
around it.

- Start each task on a new branch from an up-to-date `main`: `git switch -c <your-name>/<topic>`. One task, one branch,
  one pull request.
- Never commit on `main` or push to it. Never force-push, except `--force-with-lease` on your own branch. Never skip
  hooks, rewrite history, or merge with `gh pr merge --admin`.
- Keep acquisition data, keys and files over 5 MB out of git.
- Before you open a pull request, merge `main`, run ruff and pytest, and put the counts in the template. On a `uv.lock`
  conflict take `main`'s file and run `uv lock`.
- Say in the pull request whether the change can reach a real instrument. A maintainer reviews and merges those.
