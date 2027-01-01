# probetune

Tune a CEOS-corrected STEM probe to the smallest computed probe: measure, plan, write, check. The tool reads
the corrector's own measurements over the CEOS gateway, computes the probe they imply, plans the writes that
shrink it most, sends them under caps, and measures again. On a crystal, `probetune fine` tunes A2, A1 and C1
from the image instead.

It works without AutoACEM. The core needs only NumPy; the window needs PySide6 and pyqtgraph (the `gui` extra).
It is written for Windows, where microscope PCs are, and also runs on macOS and Linux.

Read [`TOOL-CARD.md`](TOOL-CARD.md) before using it on a column: it says when the tool is right to use, and
when it lies.

## Try it, with no microscope

```console
uv run probetune gui --backend sim
uv run probetune tune --backend sim --fresh --gui-idle --exposure 0.5 --exposure-set
uv run probetune fine --backend sim --gui-idle
uv run probetune report "~/.probetune/sim/runs/*/quick_*.jsonl"
```

`--fresh` starts from a reload of the alignment. The simulator answers the gateway's methods in the gateway's
shapes, so everything above the socket runs as it does on a column: the policy, the caps, the ledger, the plan
and the record. Its numbers are those of one 300 kV column. For a fine tune it renders the probe its coefficients
imply on an SrTiO3 lattice, with shot noise.

It is not optics. It rehearses a procedure and tests the tool's logic. It cannot say what a column will do, and it
knows nothing of a crystal's thickness, channelling or damage.

## Use it on a column

A shipped profile cannot drive a column, because its policy is off. A site turns the policy on with a local
file, and only after the sign test below has shown what a written value does:

```toml
# configs/local/probetune-policy.toml
[policy]
measure = "on"
writes = "on"
semantics = "compensate"
stop_file = "the path of your E-stop's flag, if you have one"
```

```console
uv run probetune status --backend ceos --host GATEWAY --autoscript-host MICROSCOPE --profile my-column.toml --policy configs/local/probetune-policy.toml
uv run probetune gui --backend ceos --host GATEWAY --autoscript-host MICROSCOPE --profile my-column.toml --policy configs/local/probetune-policy.toml
```

Every command names its backend: nothing defaults to the simulator, or to a column. Without `--autoscript-host`
the tool cannot blank the beam or read the field, so a run also needs `--by-hand`, your word that you hold the
beam open and have set the field. A fine tune needs `--autoscript-host`, and `knobs = "on"` in the local policy.

For a script or an agent, every run command takes `--json`, and exits 0 only if the run did what it set out to:

```console
probetune tune --backend ceos ... --writes dry          # measures, plans, writes nothing
probetune tune --backend ceos ... --gui-idle --started-by agent
probetune check --backend ceos ... -n 3
probetune report RUN.jsonl --landing --figure d50.png   # --figure needs the figures extra
```

A person can watch an agent's run, and stop it, from another process:

```console
probetune gui --watch RUN.jsonl --stop-file STOP
```

## Your own column: what to measure

The shipped numbers belong to one Spectra Ultra with an S-CORR. Copy `acem_spectra_ultra_300kv.toml` and its
`.response.toml` from `src/probetune/profiles/`, and replace what is below. Unknown keys are refused, so a
misspelt one cannot pass unnoticed.

| In the profile | What it is | How to get it |
|---|---|---|
| `[probe]` | Voltage, convergence angle, source size, chromatic blur | Your optics. The last two set the floor the D50 cannot go under |
| `[tableau] field_m` | The field at which the corrector reads the probe | The field your corrector is calibrated for. At another field its numbers look real and are not |
| `[tableau] probe_px` | The probe widths, in pixels, a fit is valid at | The width of your good tableaux, with a margin |
| `[noise_m]` | One Standard's noise per term, per component | Six Standards in a row with nothing written between them: the standard deviation. Note the exposure in `reference_exposure_s` |
| `policy.semantics` | Whether a written value is added or compensated | The sign test, below. First of all writes |
| `[gain]`, or a response file | What one unit sent does to its own term, and to others | Pulses, below. Start from 1 for each term if you have nothing |
| `[planner] never_write` | Terms whose write does more harm than good | The same pulses: a term that drags A1 or C1 along belongs here |
| `[policy.tableau_params]` | Extra parameters for a tableau's request, by tableau type. Empty by default | Only if your gateway's default fit leaves out the fourth orders: see below |
| `[policy.max_step_m]`, `[policy.max_total_m]` | The caps per call, and on the sum outstanding | Your judgement. Start low |
| `[dose]` | Screen current, and the images in each tableau | Measure the current on the day |
| `[fine]` | What round columns read on your crystal, and the steps | `probetune fine --dry-run` on a good probe shows the readings |

**The sign test.** One small C1 write, read before and after, tells whether the corrector adds a value or
compensates it. With `measure = "on"` and `writes = "sign_test"` in the local policy, which allows C1 alone:

```python
from probetune.profile import Profile
from probetune.session import Paths, open_ceos

profile = Profile.load("my-column.toml", policy="sign-test.toml")
paths = Paths.default_ceos("GATEWAY", 7072)
b = open_ceos(profile, paths, "GATEWAY", autoscript_host="MICROSCOPE")
b.column.unblank()
try:
    before = b.corrector.measure_c1a1().coefficients["C1"][0]
    b.corrector.nudge("C1", (20e-9, 0.0), gui_idle=True, why="sign test")
    after = b.corrector.measure_c1a1().coefficients["C1"][0]
    b.corrector.undo(gui_idle=True)
finally:
    b.column.blank()
print(f"C1 moved by {(after - before) * 1e9:+.1f} nm for +20 nm sent")
```

About -20 nm means `semantics = "compensate"`, and the planner is written for that. About +20 nm means `offset`:
record it, and do not tune, because the plans would push the wrong way.

**The fourth orders.** A tune needs D4, B4 and A4 from every Standard, and asks for the gateway's default fit.
`probetune tune --writes dry` shows whether they come back: if they do not, the run fails at its first Standard and
names the missing terms. If your gateway's default fit does not return the fourth orders, pass the parameters your
vendor's documentation gives, in the local policy file:

```toml
[policy.tableau_params.Standard]
example = "value"    # a stand-in: the names and values are your vendor's
```

They are sent as written, beside the tableau's type and angle, which they may not set. The simulator ignores them.

**The pulses.** For each term: read a Standard, send a kick, read, undo, read. The response is the kicked reading
less the mean of the readings either side, so drift cancels. Use two kick sizes, all four directions for a
two-component term, and a fresh spot for each term. The gain is the change per value sent, the turn is the angle
it lands at, and what moves in the other terms is the coupling. Add the result as a new `[[entry]]` of the
response file and name it in `use`. The header of `acem_spectra_ultra_300kv.response.toml` states the signs and
units. Gains change with service and with a new alignment, so measure them again then.

**Fast's offset.** A quick tune corrects Fast tableaux by a stored offset. A new column has none, and the tool
measures it in the first run (`--measure-offset` does it again).

Then run `probetune tune --writes dry` and read the plan, and then `--writes confirm`, which asks before each
write. Another voltage is another profile: the shipped 80 and 60 kV ones are provisional, scaled from 300 kV.

## How it is built

| Module | What it holds | Touches the column? |
|---|---|---|
| `probe.py` | chi in the CEOS notation, the probe's D50 and image | no |
| `profile.py` | a column's numbers and its policy, from a TOML file | no |
| `planner.py` | a measured state to the writes for it | no |
| `engine.py` | the quick and full tunes, as generators that yield what to do next | no |
| `fine.py`, `lattice.py` | the fine tune on a crystal, and the rulers it reads the image with | no |
| `driver.py` | executes those intents: the beam, the stop, the checks, the record | through a backend |
| `record.py` | the event stream and the model the window and the report both read | no |
| `backends/ceos.py` | the gateway's calls, under the policy, the caps and the ledger | yes |
| `backends/column.py` | the blanker and the field, through AutoScript or by hand | yes |
| `backends/sim.py` | the simulated corrector and column | no |
| `session.py` | the files, the one-writer lock and the checks before a run | through a backend |
| `gui/` | the window, on the same `session.run_tune` as the command line | through a backend |

Another corrector needs only a new backend with `measure_c1a1`, `tableau`, `nudge`, `undo` and `info`.

## Tests

```console
uv run pytest packages/probetune/tests
```

They need no hardware. `test_planner_replay.py` and `test_engine_replay.py` feed in the recorded readings of tunes
on a corrected column and require the same writes, to four decimals: 64 planned rounds and 8 whole tunes. A
change to the method must either keep them or say why not.
