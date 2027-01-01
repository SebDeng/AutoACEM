# autoacem-scene

Seeded specimen worlds, their labels and the dose-true low-magnification signal, for AutoACEM's
twin (DESIGN §3.38). It needs only NumPy and `autoacem_optics`.

- **Signal**: single-atom scattering, plural scattering tables, STEM and TEM imaging, detector
  and camera models, and bend contours from a local tilt field.
- **FIB worlds**: half grids and lift-out grids by template (`data/liftout_templates.json`),
  lamellae with windows, caps and welds, how they bend, and layered stacks.
- **Grids, films and particles**: `films_on_grid` and `particles_on_film` on a mesh or a catalogue
  grid (`data/grid_templates.json`), and the finder glyphs (`data/hole_fonts.json`).

Run the tests with:

```console
uv run pytest packages/scene/tests
```

A world is a pure function of its seed and its spec. The tests compare exact bytes only on the
platform that recorded them (`tests/_platforms.py`); elsewhere they compare the instance tree and
sums within a tolerance.
