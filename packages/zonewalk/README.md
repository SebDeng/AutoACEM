# zonewalk

Get a crystal on zone at the place being imaged, for agents: where is the zone from here, tilt the stage until the
Kikuchi pole sits on the disc, walk the parked probe to the on-zone patch, bring that patch to the field's centre,
with the dose budgeted. It comes after `probetune`: once the probe is tuned, the zone is what remains.

It stands alone. The core needs only NumPy and imports nothing from AutoACEM or `probetune`. It has no window. It is
written for Windows, where microscope PCs are, and also runs on macOS and Linux.

**It tilts, behind a switch that is off** (`tilts`): alpha to the holder's rating, +-35 deg in the shipped profile, and
beta as the column's `get_axis_limits` reads. `tilt` reads raw FluCam looks with the HAADF detector out, finds where the
Kikuchi bands meet (`pole.py`), and steps alpha and beta by a map that it corrects as it goes, finding Z and the field
again after each step. `walk` then walks the probe across a *bent* crystal, at fixed tilt, to where it is on the zone.
`look` and `tilt` have run on one column, the one the numbers come from; `walk` and `centre`, as this package runs them,
on the simulator only. Read `TOOL-CARD.md` before using it on a column.

## Try it, with no microscope

```console
uv run zonewalk status --backend sim --fresh
uv run zonewalk look   --backend sim --current-pa 74 --budget 1e8
uv run zonewalk walk   --backend sim --current-pa 74 --budget 1e8
uv run zonewalk centre --backend sim --current-pa 74 --budget 1e8
uv run zonewalk tilt   --backend sim --current-pa 74 --budget 1e8 --fresh
uv run zonewalk pole   path/to/a_kept_look.npy
```

Add `--json` for exactly one JSON object. The exit status is 0 if it did what it set out to, 2 if it was refused,
stopped or failed. The simulator draws bands and edges for the real reader and registration to work on, with
numbers measured on a column. It tests the tool's logic, and it cannot say what a column will do; `backends/sim.py`
says what it cannot show.

## Layout

| File | What it holds |
|---|---|
| `kikuchi.py` | Pure. A SmartCam panel to a disc, a pole and a four-fold score |
| `pole.py` | Pure. A raw FluCam look to the disc, the bands, where they meet, and a four-fold score |
| `geometry.py` | Pure. Park against frame, the stage map, registering frames |
| `zone.py` | Pure. The bend map, Newton and Broyden steps, the scan's patch and target |
| `dose.py` | Pure arithmetic, and the ledger |
| `plans.py` | The workflows, as generators that yield intent: look, walk, centre, tilt |
| `driver.py` | The one place that opens the beam, moves the HAADF detector, tilts, spends dose, honours a stop and writes the record |
| `session.py` | The refusals that come before any dose, and one run from end to end |
| `backends/sim.py`, `backends/column.py`, `backends/velox.py` | The simulator; AutoScript; the SmartCam camera, cut from a screenshot of Velox |
| `profiles/*.toml` | A column's numbers, each with its source. The shipped policy is off |

## Tests

`uv run pytest packages/zonewalk/tests`. The `test_zw_real_*` files hold the pure parts to recorded frames and
readings of bent STO lamellae (`tests/data`). Everything else runs on the simulator or a stand-in for the AutoScript
client. No test needs hardware.

## On another column

The column backend speaks AutoScript TEM, which a site installs itself. Copy
`src/zonewalk/profiles/acem_spectra_ultra_300kv.toml`, change what differs, and pass it with `--profile`. What is most
likely to differ:

- `[limits] alpha_deg`, your holder's rating;
- `[centre] stage_map`, and `[tilt]` with its map, `beta_axis_x_um` and backlash;
- `[flucam] px_per_deg`, which holds at one camera length;
- `[velox]`, the layout of the SmartCam panel on your screen, and `lambda_nm` at your voltage.

The SmartCam camera needs a screenshot of the Velox window, which a site supplies as a small module of its own
(`mcp_screenshot` in `backends/column.py` says what it must offer). With `camera = "flucam"` no screenshot is needed for
`look`. For a microscope with another vendor's interface, write a backend with the methods of `backends/__init__.py`.
