# Running this on a real instrument

An electron microscope can be damaged by software: a stage can hit a pole piece, a beam can destroy a specimen or a
detector, and a corrector can be left far from its alignment. You are responsible for your column. This document holds
general rules. It does not replace your vendor's manuals, your facility's rules or the person who looks after the
instrument. Where they are stricter, follow them.

## Before the first connection

1. **Get permission** from whoever is responsible for the instrument, and agree on who watches.
2. **Rehearse on the twin**, with the same recipe and the same parameters. Use **Preview plan** in the console to see
   the steps. The twin shows that the steps are the ones you meant. It does not show that they are safe on your column.
3. **Write your own config** in `configs/local/`. Never point a shipped config or profile at a column as it is.
4. **Set your own limits.** Take the stage travel, the tilt range for the holder that is in, the allowed detector
   exposure and the corrector's step sizes from your vendor and your facility. The numbers in this repository come from
   one column or from the twin. A limit you do not know is a reason to stop and ask, not to guess.
5. **Know how to stop.** Know the vendor's own stop for the stage and how to close the column valves, and have both in
   reach. `stemfocus`, `stemnav` and `zonewalk` also stop when a file named `STOP` appears in their state folder.
   `probetune` and `autoacem tem` watch such a file only if you name one (`--stop-file`, `tem.stop_flag`). Try the stop
   before the run that may need it.
6. **Check the installation** with `autoacem doctor` and your config.

## What ships off

- The standalone tools refuse a column until a local policy file turns each permission on. Every command must name its
  backend, so a simulator run never becomes a column run by accident.
- In AutoACEM, steering the beam for patterning (`beam_control`), the piezo stage (`piezo_jog`), TEM controls such as
  valves, screen, apertures and camera length (`tem_controls`), TEM cameras (`tem_camera`) and the corrector
  (`corrector`) are off until your config turns them on.
- A `gui:` block in the config lets the `autoacem trial` commands work the vendor's own windows, the gun flash
  included. There is no such block by default, and no second switch behind it.

**What has no switch:** the stage and its tilt, the optical mode, focus, field of view, scans, where the probe is
parked, the blanker, and putting a detector in or out and setting its gain. As soon as a config names a real instrument,
a recipe or the console can change these. Opening the wrong config is enough, so check the instrument's name in the
console's status bar before you press Run. `configs/autoscript-offline.yaml` and `configs/autoscript-hybrid.yaml` are
such configs when they are opened on the microscope's own computer.

Turn on one permission at a time. Leave the others off.

## The first runs

1. **Read before you write.** Start with commands that change nothing: `autoacem status`, and each tool's `status`.
2. **Watch.** The first run of each recipe and each tool on a column has a person at the microscope, for its whole
   length.
3. **Use a specimen you can lose**, at low dose, far from anything fragile.
4. **Make the first move small**, and check its direction in an image. Axes, signs and rotations differ between
   columns, and change with the scan rotation and the high tension.
5. **Save the corrector's alignment first**, with the vendor's software, and know how to load it again.
6. **Take a frame at the end.** A result counts when an image shows it, not when a program says so.

## Every run

- **One program drives the column.** Nothing in AutoACEM locks out a second program. Close other live views and scripts.
- **A stop takes effect at the next step.** A scan or a stage move that has started finishes. Keep each move small
  enough that finishing it is harmless.
- **If a move went the wrong way, stop.** Do not correct it blind. Find out why first.
- **If a read-back and an image disagree, believe the image** and stop.
- **Check the vacuum and the valves** yourself before the beam is opened.
- **Count the dose.** Every frame a loop takes is dose on the specimen.
- **Leave the column as the next person expects it**: beam blanked or valves closed, stage and high tension as your
  facility asks. A recipe restores the state it changed, but a crash or a lost connection can prevent that.

## Networks and agents

- The HTTP service has no login. Keep it on the local machine. Do not open it to a network.
- Treat an AI agent like a new user: watched, with the fewest permissions that let it do the job, and with a person who
  can stop it. Do not let an agent raise a limit or turn on a permission by itself.

## After a problem

Stop, close the valves, and tell the person responsible for the instrument. Keep the logs: each session and each tool
writes a record of what was sent. If the cause is in this code, please open an issue and say what was sent and what the
column did. Leave out addresses, names and anything else that belongs to your site.
