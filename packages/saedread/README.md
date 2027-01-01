# saedread

Reads selected-area and low-count electron diffraction patterns from saved frames. NumPy only. It talks to no
microscope: every command reads `.npy` files (one 2D frame each) or numbers, and prints what it read.

| Question | Command |
|---|---|
| What is on this frame of one crystal: the 000, the spots, the 2D net, the mistilt? | `pattern` |
| The pattern is weak and the camera noisy: which reflections are real? | `repeat` |
| Which zone of a known cell has this net? | `zones` |
| Can the cell make these two reflections at all, if weaker ones were missed? | `pairs` |
| Is the diffraction focused and stigmated? | `beam`, then `stig` |
| A hexagonal layer: one grain or several, and at what turn? | `hexagonal` |

```console
saedread pattern frame.npy --camera-constant 250 --kv 300 --png read.png
saedread repeat f1.npy f2.npy f3.npy --camera-constant 250
saedread zones --d1 3.14 --d2 3.14 --angle 70.5 --cell 5.431 5.431 5.431 90 90 90 \
    --condition hkl:h+k=2n --condition hkl:k+l=2n --scale-tol 0.05
saedread pairs --da 1.920 --db 1.638 --angle 90 --cell 5.431 5.431 5.431 90 90 90 \
    --condition hkl:h+k=2n --condition hkl:k+l=2n --check 1.246:1,1
saedread beam focus1.npy focus2.npy
saedread stig -- -0.05:0.50:30 0.00:0.20:28 0.05:0.30:-61
saedread hexagonal a.npy b.npy --r100 78
```

For `stig` each point is stigmator value : ellipticity : long axis, and the `--` lets a value be negative. The camera
constant is d (A) times the spot's radius (px) on the frame as saved, so it goes with one camera length
and one binning. It has no default: measure it on a standard. `--json` prints one JSON object. Exit status 0 means it
did what it set out to, 2 that it could not.

**Read `TOOL-CARD.md` before believing an answer**: it says what was checked, and when each reading lies.

From Python, the same readers are functions: `read_pattern`, `repeated_reflections`, `match_zones`, `match_pairs`,
`beam_shape`, `stigmator_zero`, `read_hexagonal`.

Tests, all on synthetic frames with known truth:

```console
python -m pytest packages/saedread/tests
```
