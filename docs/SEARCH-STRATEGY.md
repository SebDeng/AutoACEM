# The carrier-edge search: what it costs and where it works

Rung 1 of the lamella survey walks a pattern outward until a frame lands on
metal, then bisects. DESIGN.md §3.6 first chose the pattern, the number of rays
and the step by counting **frames**, over a **box-shaped** set of start
positions, at **zero grid rotation**. Those are the wrong terms for the
question. This document holds the measurement that replaces them: 25.1 million
searches on the digital twin.

Every number below was measured on the twin unless it says otherwise. To compare
the patterns yourself at a small scale:

```bash
uv run autoacem bench-search --config configs/twin-half-grid.yaml
uv run autoacem search-lab
```

The search lab shows one search frame by frame, on the map of the carrier:

![Search lab: a star search from a parked position, and a comparison of three patterns](screenshots/search-lab.png)

## 1. What we are optimising for

The search should give a feasible region as large as possible in a short time.
The fallback is a search that finds the edge from *any* position.

Three things follow:

- **The feasible region is an objective, not a constraint.** "How much of the
  disc can an operator park in" is a quantity to maximise, and it trades against
  time.
- **Time is the cost, not frames.** In the twin a stop costs 0.70 s of settling
  and overhead, against about 4 ms of scanning, and travel comes on top. A frame
  count leaves out the term that matters (§5.1).
- **There is a floor: a search that works from anywhere.** No pattern here is
  close. The best one guarantees 23.0 % of the disc when the seating angle is
  unknown (§5.5). Whether a pattern can reach 100 % is open.

## 2. The world the search lives in

| | |
|---|---|
| **Carrier** | a FIB lift-out half grid: metal at `y < 0` in the carrier's frame, a flat edge along `y = 0`, four posts of 60 × 190 µm at ±225 and ±675 µm, and etched label dots under each post |
| **Seating angle θ** | the grid is glued to a holder and goes in at an angle nobody controls. The twin rotates about the centre of the carrier's disc, then moves that centre to the configured mount offset. It sits on the stage's origin only when the offset is zero |
| **Envelope** | a scan position more than **990 µm** from the stage's origin is a failure. The envelope is a circle about the origin, and the search walks outward from wherever the operator parked. These are two centres that have nothing to do with each other, and the search knows neither |
| **Stage speed** | **82.5 µm/s** in the cost model |
| **Prior** | start positions in a disc of about 800 µm radius around the grid's centre. About half of them lie inside the metal |
| **Budget** | 80 frames |

§5.1 to §5.6 were measured with an envelope of 1100 µm, which was the default
then. §7 says what the change to 990 µm should do.

`carrier_rotation_rad` holds the nominal orientation. `run_trial` and
`twin_responder` need the same `SurveyContract` as the driver;
`legacy_unbounded=True` is the explicit opt-out, for reproducing old numbers
only.

**There are two carriers.** The table describes `carrier="vendor"`, an evenly
spaced stand-in, and every number in this document was measured on it.
`carrier="measured-10gm04"` follows the outline of a real PELCO 10GM04 half grid:
posts at −456, −101, +100 and +454 µm in two widths, the disc's centre about
110 µm off the flat edge, and end walls from |x| = 1075 µm. Choose it in
`TwinBackendConfig`, in `Scenario`, with `bench-search --carrier`, or in the two
twin windows. Three things change on it:

- The walls start 85 µm beyond the envelope, so no search inside the envelope
  touches one.
- The posts are not evenly spaced, so a search that predicts posts from a pitch
  predicts wrongly.
- The carrier is mounted by the centre of its disc, so the flat edge lies about
  110 µm below the stage's origin, and a frame at the origin is pure vacuum. On
  the stand-in the edge passes through the origin at every angle when the mount
  offset is zero. A rule such as "walk toward the origin" works only there.

![Search lab with the grid seated at 30 degrees](screenshots/search-lab-seated.png)

## 3. The reward

```
time(start)   = stops · C_stop + travel / v_stage        [feasible]
              = infinite                                 [not feasible]
reward(start) = t_reference / time(start)                → 0 when infeasible
```

`t_reference` is the median time of the shipped configuration (`ray_geometric`,
4 rays, 200 µm step) over the feasible cells inside the prior disc: **34.6 s** at
`v_stage` = 82.5 µm/s. So **a reward of 1.0 means "as good as what ships
today"**, and a start that cannot be done scores 0. `C_stop` is the twin's
0.70 s.

A reward and a cost hold the same information. An infinite cost has no place on a
colour scale, and its reciprocal has one. The twin's stops and travel are stored,
so another stage speed can be applied afterwards without a new sweep.

**A ratio says little when one term dominates.** Travel is 75 % of the time at
82.5 µm/s and 39 % at 0.4 mm/s, so the numerator and the denominator move
together. Two strategies that read 0.760 and 0.760 at the faster speed read 0.996
and 0.992 at the slower one. **Always report the seconds beside the reward.**

## 4. The strategies

All five are registered in `PATTERN_FACTORIES` in `analysis/search.py`, the one
place where a pattern's name is written down. A new entry there appears in the
search lab, in `bench-search` and in the recipe's form with no more wiring.

| Name | Geometry | Status |
|---|---|---|
| `spiral` | square rings outward at a fixed step | shipped |
| `ray` | 4 rays, the radius grows linearly | shipped |
| `ray_geometric` | 4 rays, the radius doubles | **shipped default** |
| `ray_offset` | `ray_geometric` with ring `k` turned by `k · π/rays`, so successive radii probe new directions | candidate |
| `flip` | two rays: one way, then the opposite | candidate |

**The `rays ≥ 3` guard stays.** Its reason is the worst case: a half-plane can
hide from two rays. §5.4 measures it, and the argument holds. `flip` opts out
through an `allow_uncovered` argument that names what it gives up.

## 5. What was measured

The 25.1 million searches are enumerated, not sampled. The case space is
`(x, y, θ)`, and it is small enough for a grid. The numbers therefore carry no
sampling error, only the resolution and the angle ladder they were run on.

### 5.1 Only one thing ends a search, and it is the visit order

Over the whole step ladder at θ = 0, **no run used up its frame budget** for
`ray_geometric` or `ray_offset`. Every failure was the same: a scan position left
the envelope.

`RayPattern` emits, at every radius, in a fixed order: `+x`, `+y`, `−x`, `−y`.
The guard aborts at the first probe that crosses the envelope, so the later rays
are never reached. At an 800 µm step:

| Ray | Emitted | Feasible starts keeping this probe inside | All starts |
|---|---|---|---|
| `+x` | first | **100.0 %** | 56.4 % |
| `+y` | second | 97.1 % | 56.4 % |
| `−x` | third | 45.0 % | 56.4 % |
| `−y` | fourth | 42.5 % | 56.4 % |

The first row has no exception at any step: `+x` inside is a **hard constraint**,
not a tendency. The map is therefore not symmetric. On the `+x` side 12.6 % of
the starts survive, on the `−x` side 45.1 %. Rays 3 and 4 sit below the baseline
because feasible starts lie toward `−x` and `−y`, which pushes those probes
further out. That does no harm, because the run has found metal before it
reaches them.

**Under an envelope the visit order decides survival, not just travel.**

### 5.2 The seating angle cannot be skipped, and 13 samples cover it

Turning the lab frame by −θ maps the problem onto θ = 0, because the carrier
turns about the stage's origin and the envelope is a circle about the same
origin. But the star's rays turn too, and four rays in a fixed order become a
*different sequence*. **Rotation and the pattern's phase are one axis**, and it
matters:

| Angle separation | Cells that disagree | | Samples over 0–180° | Map error | Aggregate error |
|---|---|---|---|---|---|
| 6° | 4.5 % | | 31 | 1.1 % | 0.25 pt |
| 30° | 18.9 % | | 21 | 1.5 % | 0.32 pt |
| 90° | 28.8 % | | 13 | 2.7 % | 0.58 pt |
| 150° | 17.7 % | | 7 | 5.4 % | 1.11 pt |
| 180° | **8.0 %** | | 3 | 13.0 % | 2.16 pt |

The disagreement peaks at 90° and falls back to 8.0 % at 180°, so **the ladder
only needs to cover 0–180°**. Thirteen angles put the aggregate within 0.58
points of a 61-angle reference, against a total swing of 12.8 points: the
feasible share runs from **36.1 % at 135°**, the worst angle, to **48.8 % near
75°**.

### 5.3 Resolution: 2.5 µm resolves the boundary, interpolation does not

One boundary computed twice, at 2.5 µm and at 25 µm per cell:

| | Feasible | Boundary relief | Distinct boundary heights |
|---|---|---|---|
| 2.5 µm | 37.6 % | 190.0 µm | 5 |
| 25 µm | 34.9 % | 175.0 µm | 2 |

The large structure survives the coarser grid: the trough, its width and the
narrowest infeasible band (77.5 µm) all read correctly at 25 µm. The boundary's
own fine steps are lost, because four of the five heights lie within 10 µm of
each other.

**Interpolating a coarse grid is not an option.** Dropping every other row and
column of an 81 × 81 map and interpolating back gets the feasible answer **wrong
for 2.3 % of the cells**. It misses the reward by more than 0.25 for **10.9 %**,
with a maximum error of **5.8**, wider than the whole colour scale. The field is
piecewise constant with cliffs, so interpolation is harmless where it is flat and
wrong on the few per cent that carry the information. **Every cell of a map is
one computed search**, drawn with nearest-neighbour scaling.

There is no adaptive refinement of the boundary, on purpose. A refiner that
misses a region makes a map that looks fine. Uniform enumeration cannot fail that
way.

### 5.4 All five, at a 20 µm step, θ = 0

| Pattern | Feasible | Left the envelope | Ran out of frames | Median reward |
|---|---|---|---|---|
| `spiral` | 14.9 % | 12.6 % | **72.5 %** | 0.88 |
| `ray` | 37.2 % | 43.1 % | 19.7 % | 0.39 |
| `ray_geometric` | 43.1 % | 56.9 % | 0.0 % | 0.56 |
| `ray_offset` | 38.9 % | 61.1 % | 0.0 % | 0.59 |
| `flip` | 10.0 % | 74.3 % | 15.8 % | **1.68** |

The two failure columns separate the strategies by *kind*. The spiral runs out of
frames: it does not leave the envelope, it never gets there. `flip` is a
horizontal stripe on the map, because two rays along ±x cross metal only where a
post rises into their path.

**One step does not describe a pattern.** 14.9 % is the spiral at a 20 µm step,
where its reach is hopeless. Over the whole ladder its best is **42.6 % at a
122 µm step**, within four points of the best pattern here.

`flip` also has the **highest median reward**, and that is the trap these two
columns show. The few starts it can serve are already on the edge, where any
search is cheap. **Read the feasible share and the reward together.** Over the
ladder `flip` peaks at 10.0 % feasible, against 44.0 % and 46.4 % for the two
stars. The guard on two rays is right.

### 5.5 Averaged over the angle, the comparison changes

Nobody controls the seating angle, so the real question at a start is what
happens there over the angles one may get. Nineteen angles over 0–180°, at a
122 µm step:

| | Works at every angle | Works at some angle | Expected reward | Median start works at |
|---|---|---|---|---|
| `ray_geometric` | 20.0 % | 92.9 % | 0.758 | 6 of 19 |
| `ray_offset` | **23.0 %** | 92.9 % | 0.758 | 6 of 19 |

- **Only a fifth of the parking disc is safe when the angle is unknown.** The
  median start works at six of nineteen angles.
- **On average the two strategies are the same**, 0.758 each. The candidate is
  slower where it works and works in more places, and the two cancel.
- **The difference is all in the robust part**: 23.0 % guaranteed against 20.0 %.
  The candidate's guaranteed region is nearly convex and the shipped star's is
  notched. An operator can aim for a region in one piece.

Angle by angle at that step, the candidate has the larger feasible share at 13 of
19 angles and the better reward at 4 of 19: **more robust, slower**.

### 5.6 At 82.5 µm/s the shipped choice is on neither end

Each pattern at the step where it is most feasible, 1100 µm envelope, θ = 0,
timed at that speed:

| Pattern | Best feasible | at step | Median time when it works |
|---|---|---|---|
| `spiral` | 42.6 % | 122 µm | **27.6 s** |
| `ray` | 46.1 % | 54 µm | 50.7 s |
| `ray_geometric` *(shipped)* | 44.0 % | 54 µm | 36.2 s |
| `ray_offset` | **46.4 %** | 122 µm | 36.2 s |
| `flip` | 10.0 % | 20 µm | 13.4 s |

`ray_offset` is more feasible than the shipped star in the same time. `spiral` is
24 % faster and 3.8 points less feasible than the best.

Which of the two wins on time depends on the stage speed. An estimate puts the
crossover near 0.37 mm/s, and far below it, at 82.5 µm/s, the spiral does win.
The crossover also moves with the step. On the starts both can serve, the star is
1.7 times faster at a 20 µm step and the spiral 1.09 times faster at 427 µm.

## 6. Cost of the measurement

One search takes about 30 ms of core time on a laptop, about 4.1 ms per frame. A
frame is a 64 px twin render. The cost does **not** depend on the dwell time, so
it is compute and not simulated acquisition.

| Sweep | Searches | Core-hours |
|---|---|---|
| 25 µm, 30 steps, one angle | 0.20 M | 1.6 |
| 5 µm, 24 steps, one angle | 3.9 M | 17 |
| 5 µm, 1 step, 19 angles | 2.9 M | 13 |
| 2.5 µm, 30 steps, 21 angles | 404 M | 1,818 |

**Resolution is the expensive axis, not the angle.** Going from 25 to 2.5 µm
costs 100 times as much. Covering the angle properly costs 21 times.

## 7. What is not measured yet

- **The angle ladder covered one step, 122 µm.** The two strategies peak at
  different steps (122 and 291 µm), so the candidate's guaranteed region at its
  own best step is unknown.
- **`spiral`, `ray` and `flip` have no angle ladder.**
- **Every sweep predates the 990 µm envelope.** The new envelope leaves 190 µm
  beyond the prior disc, so the best step has to move toward the small end. The
  circle also leaves out the corners of the stage's square reach. They hold about
  27 % more area and almost none of the prior, so the circle stays.
- **The offset between the grid's centre and the stage's origin decides what an
  informed search could do.** It differs with each loading. Until it is read, a
  search cannot use it.
- **The search cannot see the envelope, and the envelope is the only thing that
  ends it.** Skipping an offset outside the envelope, instead of failing on it,
  is the obvious repair. It is not measured here.
- **No pattern has been tried against the floor of §1.** Nothing here comes near
  "finds the edge from any position".
- **Some axes are still closed:** a schedule of radii that is not geometric, a
  reach that depends on direction, and the visit order of §5.1, which the
  measurements make the most interesting of the three.
- **The time model here is simple.** A real stage move also has a constant
  overhead of seconds, moves its axes together, and accelerates over short
  distances. All three favour patterns with **fewer stops**, and the second
  favours diagonal steps. The twin has a model of this now (DESIGN §3.43). The
  sweeps in §5 do not use it.

## More pictures

The search lab zoomed to the frames of one search:

![Search lab, the acquired frames over the carrier](screenshots/search-lab-frames.png)

The third rung, which walks the flanks of the posts and finds a lamella:

![Search lab, walking the flanks](screenshots/search-lab-rungs.png)

The flank inspector (`autoacem flank-inspector`) on one lamella:

![Flank inspector: one frame, its silhouette and the verdict](screenshots/flank-inspector.png)
