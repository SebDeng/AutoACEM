# What AutoACEM takes from Nion Swift

Nion Swift and its instrumentation packages are public, and they already solve
many problems that a microscope-control platform meets:

- [nionswift](https://github.com/nion-software/nionswift), the application;
- [nionswift-instrumentation-kit](https://github.com/nion-software/nionswift-instrumentation-kit),
  the protocols for instruments, scans and cameras;
- [nionswift-usim](https://github.com/nion-software/nionswift-usim), the
  simulated microscope.

This page records the design ideas AutoACEM adopts from them, and how it stages
the work.

## 1. One interface for the twin and the microscope

Nion's simulated microscope plugs into the same protocols as real hardware. The
user interface, the acquisition pipeline, the tests and the development of
tuning algorithms all run against it and need not know that it is a simulator.
Three choices make that work:

1. **Unify at the protocol, assemble through a registry.** A backend is a
   registered component, and switching means registering another one. A real and
   a simulated instrument can live in one process.
2. **The simulator's skeleton belongs to the platform.** The simulator package
   adds only physics: control values, the sample model and the frames. The twin
   is then the same skeleton with a physics plug, not a parallel implementation.
3. **Split the instrument into three parts:** a controller (parameters, probe,
   scan context), small device protocols (scan, camera) and a shared shell
   (threads, frame-parameter profiles, channels, events) that real and simulated
   devices both get for free.

AutoACEM takes this in stages, and each one is useful by itself:

- **v0, the hybrid backend** (`autoscript-hybrid`): the twin's frames go into the
  official offline simulator through `service.offline.set_image()`, behind the
  real client and server. The API and the physics are then both realistic, and no
  beam is needed (DESIGN §3.3).
- **v1, the three parts:** a microscope controller, device protocols and a
  shared shell, with a component registry. The `Microscope` class becomes a
  facade over them, and recipes keep working.
- **v1+, acquisition combinators:** a partial-update event protocol (channel,
  count or slice, partial or complete) and stream combinators for sequences,
  combined channels, framed operators, actions and accumulation. Spectrum
  images, 4D-STEM, tilt series, montages and frame averages are then
  compositions and not separate loops. Data are reserved first and written in
  parts, so a very large set never passes through memory whole.

## 2. The control model

In order of priority:

1. **Four ways to set a value:** `set`, `set_delta`, `set_and_confirm` (with a
   tolerance and a timeout) and `inform`. Stage moves, aperture changes and
   high-tension changes need to confirm that they converged, and that belongs in
   the interface and not in a sleep. `inform` updates the books without driving
   anything, which is what writing back a calibration needs.
2. **A control graph:** an output is a weighted sum of inputs plus a local value,
   with an optional expression. Changes reach the dependents, and an output can
   be set without disturbing them. The twin gets coupled parameters for free,
   and the AutoScript adapter keeps a map from control names to properties.
3. **A probe abstraction:** a normalized `probe_position` from 0 to 1, a
   `probe_state` (parked or scanning) kept on a stack, and a `ScanContext` (size,
   centre, field, rotation) as the one place that knows where the beam is on the
   sample.
4. **2D controls with axis systems:** one physical deflection seen in several
   coordinate frames (image, scan, corrector) as converted views, not copies.
5. **Value streams:** subscribe to a control's value and receive a value or an
   error.
6. **Frame-parameter profiles:** parameter sets that serialize to JSON, with
   named presets for viewing and recording.
7. **Metadata groups:** the instrument's state goes into a frame's metadata by
   declared groups of controls, with the same structure from the twin and from
   the instrument.
8. **Drift as a component of its own:** a drift tracker, and a drift source in
   the twin that can be switched on to test correction algorithms.

## 3. User interface

The operator's console is a desktop application in PySide6 and pyqtgraph. It has
a workspace of free tiles, one control bar for the selected panel, workspace
tabs, a session that is also the record of the experiment, results drawn on the
images, lazy frames with a cache bounded in bytes, and a light and a dark theme.

The FastAPI service stays beside it as the interface for programs and agents.
Both use the same engine.

Hot data paths (decoding a 4D-STEM stream, scaling live images, rendering large
twin frames) may move to native code when a profile shows that Python is the
bottleneck. Profile first, bind narrowly, and keep a pure-Python fallback for
the tests.

## 4. Non-goals for now

- No Tango. Nion Swift does not use it either.
- No rewrite. The three parts change the inside of the instrument layer. The
  `Microscope` facade, the recipes, the service API and the tests keep their
  contracts.
- No copy of Nion's physics models. The twin's fidelity comes from its own
  physics and from data (DESIGN §3.3).
