# stemnav

A tool for agents. Take a reference STEM frame, point at a pixel (or an offset in nm), and the tool brings that
point to the centre of the field by stage moves: closed loop, every move checked by registering a new frame
against the reference. A move that went the wrong way stops it after that one move. The core needs only NumPy,
it has no window, and it depends on nothing in AutoACEM or its other tools.

It is for the moves that are easy to get wrong by hand: which way a stage axis takes the picture depends on the
column, the scan rotation and whether the frames are flipped. The stage map and the registration are pinned to
recorded HAADF overviews of a real lamella. It has run on one column, the one its numbers come from; on any other, its
first run is a watched one. Read `TOOL-CARD.md` first: it says when the tool is right to use and when it lies.

## Try it, with no microscope

```console
uv run stemnav status    --backend sim
uv run stemnav frame     --backend sim --fov-nm 5560 --json        # writes ref_<time>.npy, .json and .png
uv run stemnav goto      --backend sim --ref <the .npy> --px 800 300 --json
uv run stemnav calibrate --backend sim --fov-nm 5560
uv run stemnav report    --backend sim
```

The simulator keeps its stage between commands, as a column does; `--fresh` forgets it.

## Pixels and offsets

One convention, everywhere: AutoACEM's frames, which are AutoScript's with the rows flipped (`scan_flip_y`).
`--px U V` counts from the top left of the reference, U to the right along the columns and V down the rows, exactly as
the reference's `.png` shows it. `--nm DX DY` is from the field's centre, DX to the right
and DY down the picture. In the shipped profile, at scan rotation 0, a +X stage move takes the picture left and a
+Y move takes it up. Another column may differ: `stemnav calibrate` measures it.

## How it is built

| Layer | File | What it holds |
|---|---|---|
| The rulers | `geometry.py` | Registration, the frame convention, a move from an offset: pure, pinned to real frames |
| The map | `stagemap.py` | A stage map and the scan rotation, field and frames it holds for; turning it with the scan |
| The method | `plans.py` | `frame`, `calibrate` and `goto` as generators that yield intents and touch nothing |
| The driver | `driver.py` | The stop, the beam, the legs of a move, the limits, read-backs, the record |
| The backends | `backends/` | AutoScript, and a simulator |
| The numbers | `profiles/*.toml` | A column's numbers, each with its source; the shipped policy is off |
| The door | `session.py`, `cli.py`, `reference.py` | Refusals before dose; the commands; the reference's files |

`uv run pytest packages/stemnav/tests` runs without hardware. `tests/data` holds the recorded overviews the
registration and the map are pinned to.

## On another column

The column backend speaks AutoScript TEM, which a site installs itself. Copy
`src/stemnav/profiles/acem_spectra_ultra_300kv.toml`, change what differs, and pass it with `--profile`. Check at
least `[frame]`, `[fov]`, `[moves]` and `[limits]`, where `alpha_deg` is your holder's rating. The stage map comes from
`stemnav calibrate`. `TOOL-CARD.md`, "Before it", shows the local policy file that turns a column on. For a microscope
with another vendor's interface, write a backend with the methods of `backends/__init__.py`.
