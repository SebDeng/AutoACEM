# Contributing

Bug reports, questions and pull requests are welcome. You do not need a microscope: everything is developed and tested
on the digital twin.

## Set up

```bash
uv sync --extra dev
git config core.hooksPath .githooks
uv run autoacem doctor --config configs/twin.yaml
```

The hooks stop commits on `main`, files over 5 MB and anything that looks like a key.

## Make a change

1. Open an issue first if the change is large, so nobody works for nothing.
2. Start a branch from `main`: `git switch -c <your-name>/<topic>`. One topic per pull request.
3. Change the code together with its tests and its documents. [docs/DESIGN.md](docs/DESIGN.md) says how the parts fit
   together. New workflows are plans (DESIGN §3.5).
4. Run `uv run ruff check .` and `uv run pytest -m "not slow"`, and `uv run pytest packages/<name>/tests -m "not slow"`
   for each package you changed.
5. Open the pull request and fill in the template. CI runs these checks for every package.

Changes written with a coding agent are fine. Read them yourself before you ask someone else to. The agent's rules are
in [CLAUDE.md](CLAUDE.md).

## Changes that can reach a real instrument

Say so in the pull request. Keep the new action off by default, put its limits in the config, and say what it has run
on: the twin, a simulator or a real column. Read [docs/SAFETY.md](docs/SAFETY.md).

## What not to send

- Vendor software, manuals, or text copied from them.
- Data, addresses, account names or keys from your site.
- Other people's specimens or results without their consent.

Contributions are under the [MIT licence](LICENSE), like the rest of the code.
