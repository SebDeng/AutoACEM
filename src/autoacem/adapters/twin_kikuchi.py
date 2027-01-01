"""A FluCam look at the diffraction plane in STEM: the disc, the halo and the Kikuchi star.

The trial tilts to a zone by looks (zonewalk): the probe rests on thin crystal, the
HAADF detector is pulled out, and a raw FluCam frame shows a saturated bright-field disc, a
smooth halo, and a star of bright bands that meet at the pole. Where the pole sits against the
disc says how far off the zone the crystal is, and which way.

**Where the pole is.** The crystal's zone lies along the beam at one stage tilt
(``LamellaSpec.zone_tilt_deg``); the stage's true tilt, play and all, and the lamella's bend at
the place under the probe say how far off it is now, and a measured map puts that on the camera
(``TwinZoneLookConfig.pole_px_per_deg``: about 41 px a degree). So a tilt moves the pole, a walk
across the bent window moves it, a place on the Pt cap shows no bands, and vacuum shows only the
disc.

**The pattern.** Computed, not drawn: the crystal's Kikuchi pattern from Bloch waves
(``autoacem_optics.wave.kikuchi``), for the lamella's crystal at the beam's energy and the
thickness under the probe. Each camera pixel is a direction; turned into the crystal's axes it
is read off the zone's table. So the bands have the widths the lattice gives them, the minor
poles and the lines of higher Laue zones are where they belong, and a thin place shows fainter
bands than a thick one. What the camera adds is its own: the halo's shape (the diffuse
envelope's place on the frame), the saturated disc, a blur, noise and stripes.

**The halo.** Also computed: what the crystal and the deposit under the probe scatter
diffusely from the beam's cone to each angle, by each atom's scattering factor and how far it
vibrates (``kikuchi.diffuse_per_a``), single scattering. Against looks on a column its fall with
angle agrees within a fifth from 50 to 130 mrad, and the looks have up to three times more past
200 mrad. Down a zone the beam is channelled onto the atoms and scatters more, so the halo
brightens there.

**The discs.** Computed as well: the beam is a cone, and each direction in it is diffracted by
the crystal into beams of its own (``bloch.beams``), each landing a reciprocal-lattice vector
away. Summed over the cone that is the convergent-beam pattern: the bright-field disc with the
crystal's structure in it, and the diffracted discs about it and over it, which are what make
the saturated blob wider than the disc on a zone and draw arcs beside it off one. Directions
are summed as intensities: where discs overlap, a focused probe's interference between them is
left out.

**What is still missing.** The softening of the bands by electrons that lost energy on the
way, and that interference. The table is of one crystal and one zone (SrTiO3 [001]); far from
it, past the table's edge, there are no bands.

With the detector in, its hole shadows the screen past it: the star is gone, as on the column.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from autoacem_optics.wave import bloch, kikuchi
from autoacem_optics.wave import tables as bloch_tables

from ..config import TwinZoneLookConfig
from ..errors import AdapterError
from ..instrument.microscope import DETECTOR_INSERTED
from ..instrument.types import CameraSettings, Frame, FrameMetadata, OpticalMode
from .twin_lamella import DEPOSIT
from .twin_raster import ELECTRON_CHARGE_C

if TYPE_CHECKING:
    from .twin import TwinMicroscope

#: The bright-field disc's level under its saturation, counts a half-frame pixel at the
#: reference charge. Not measured: the disc saturates on every look. 7e5 is between what real
#: looks ask for, whose saturated disc swells on the zone. Much above 7e5 the diffracted discs
#: beside the direct one saturate off the zone too and pull the reader's disc centre by 5 px,
#: which real looks do not show; much below it the disc does not swell on the zone at all.
_DISC_LEVEL = 7.0e5
#: The camera where no electron lands: mean and spread, counts (measured on the screen past the
#: detector's shadow).
_DARK = (50.0, 25.0)
#: The camera's step, its full scale, and its column stripes' spread, counts.
_STEP, _FULL_SCALE, _STRIPES = 16.0, 65520.0, 12.0
#: The camera's own blur, half-frame px (measured on the disc's edge).
_CAMERA_BLUR = 1.5
#: With the HAADF detector in, what still reaches the screen past the disc: this share, out to
#: this radius and with this edge, half-frame px (measured on one place with the detector in and
#: out).
_SHADOW = (0.035, 120.0, 8.0)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    f = np.fft.fftfreq(image.shape[0])
    g = np.exp(-2.0 * (math.pi * sigma) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(image) * g).real


def first_axis(config: TwinZoneLookConfig | None) -> tuple[float, float]:
    """Which way the crystal's first axis points across the beam, in the plane of the stage's
    tilts (beta's way, alpha's way): the direction that shows at ``star_turn_deg`` on the
    camera, read back through the measured map. With no look set up, beta's way."""
    if config is None:
        return (1.0, 0.0)
    back = np.linalg.inv(np.asarray(config.pole_px_per_deg, dtype=float))
    turn = math.radians(config.star_turn_deg)
    da, db = back @ np.array([math.cos(turn), math.sin(turn)])
    size = math.hypot(da, db)
    return (float(db / size), float(da / size))


def crystal_coordinates(
    config: TwinZoneLookConfig, off_deg: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Each half-frame pixel's direction in the crystal's axes, gnomonic about the zone.

    A pixel is a direction off the beam by the measured map, read backwards: so many degrees
    the way alpha tilts and so many the way beta does. The zone is the direction ``off_deg``
    off the beam, and the crystal's first axis is the one whose planes' normal shows at
    ``star_turn_deg`` on the camera.
    """
    n = config.frame_px // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    px, py = 2.0 * xx - config.disc_px[0], 2.0 * yy - config.disc_px[1]
    back = np.linalg.inv(np.asarray(config.pole_px_per_deg, dtype=float))
    a = np.tan(np.radians(back[0, 0] * px + back[0, 1] * py))
    b = np.tan(np.radians(back[1, 0] * px + back[1, 1] * py))
    zone, first, second = _frame(config, off_deg)
    along = b * zone[0] + a * zone[1] + zone[2]
    x = (b * first[0] + a * first[1] + first[2]) / along
    y = (b * second[0] + a * second[1] + second[2]) / along
    return x, y


#: The discs are summed on a grid this many half-frame pixels coarse, with this many beams a
#: direction from reflections out to this far, 1/A. The camera's blur is wider than the grid.
_DISC_STRIDE, _DISC_BEAMS, _DISC_G_MAX = 2, 40, 1.3


def master_of(table: str, ht_v: float) -> kikuchi.Master:
    """The crystal's Kikuchi table, by its file name or as a crystal down a zone (``Si [110]``),
    computed for ``ht_v`` if it is not kept yet (``autoacem_optics.wave.tables``)."""
    return bloch_tables.resolve("kikuchi", table, ht_v)


@lru_cache(maxsize=2)
def _potential(table: str, ht_v: float) -> bloch.Potential:
    return bloch.potential(kikuchi.cell_of(master_of(table, ht_v)), ht_v, _DISC_G_MAX)


def _frame(
    config: TwinZoneLookConfig, off_deg: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The crystal's axes as directions in the frame of the stage's tilts (beta's way, alpha's
    way, along the beam): the zone ``off_deg`` off the beam, the first axis, the second."""
    zone = np.array([math.tan(math.radians(off_deg[1])), math.tan(math.radians(off_deg[0])), 1.0])
    zone /= np.linalg.norm(zone)
    first = np.array([*first_axis(config), 0.0])
    first -= (first @ zone) * zone
    first /= np.linalg.norm(first)
    return zone, first, np.cross(zone, first)


def discs(
    config: TwinZoneLookConfig,
    pot: bloch.Potential,
    off_deg: tuple[float, float],
    crystal_nm: float,
    stride: int = _DISC_STRIDE,
) -> np.ndarray:
    """The convergent-beam pattern on the half-frame grid, as a share of the bright-field
    disc's level in vacuum: the direct disc and every diffracted one.

    Each direction of the cone, on a grid ``_DISC_STRIDE`` pixels coarse, is solved for its
    beams, and each beam's intensity is put where it lands: its direction is the incident one
    moved by the reflection, in the crystal's axes, read back through the camera's map.
    """
    n = config.frame_px // 2
    m = n // stride
    to_px = np.asarray(config.pole_px_per_deg, dtype=float)
    back = np.linalg.inv(to_px)
    cx, cy = config.disc_px[0] / 2.0, config.disc_px[1] / 2.0
    yy, xx = np.mgrid[0:m, 0:m].astype(np.float64)
    hx, hy = (xx + 0.5) * stride - 0.5, (yy + 0.5) * stride - 0.5  # half-frame px
    lit = np.hypot(hx - cx, hy - cy) < config.disc_radius_px / 2.0
    px, py = 2.0 * hx[lit] - config.disc_px[0], 2.0 * hy[lit] - config.disc_px[1]
    a = np.tan(np.radians(back[0, 0] * px + back[0, 1] * py))
    b = np.tan(np.radians(back[1, 0] * px + back[1, 1] * py))
    zone, first, second = _frame(config, off_deg)
    lab = np.stack([b, a, np.ones_like(a)], axis=1)
    lab /= np.linalg.norm(lab, axis=1, keepdims=True)
    axes = np.stack([first, second, zone])  # rows: the crystal's axes in the lab's frame
    waves = bloch.solve(pot, lab @ axes.T, _DISC_BEAMS)
    intensity = np.abs(bloch.beams(waves, crystal_nm * 10.0)) ** 2  # (D, N)
    out_crystal = pot.k0 * (lab @ axes.T)[:, None, :] + pot.cell.g(waves.hkl)
    out_lab = out_crystal @ axes
    alpha_deg = np.degrees(np.arctan2(out_lab[..., 1], out_lab[..., 2]))
    beta_deg = np.degrees(np.arctan2(out_lab[..., 0], out_lab[..., 2]))
    fx = ((to_px[0, 0] * alpha_deg + to_px[0, 1] * beta_deg + config.disc_px[0]) / 2.0 + 0.5) / stride - 0.5
    fy = ((to_px[1, 0] * alpha_deg + to_px[1, 1] * beta_deg + config.disc_px[1]) / 2.0 + 0.5) / stride - 0.5
    ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - ix, fy - iy
    coarse = np.zeros((m, m))
    for dx, dy, weight in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        jx, jy = ix + dx, iy + dy
        ok = (jx >= 0) & (jx < m) & (jy >= 0) & (jy < m)
        np.add.at(coarse, (jy[ok], jx[ok]), (intensity * weight)[ok])
    return np.repeat(np.repeat(coarse, stride, axis=0), stride, axis=1)


def draw(
    config: TwinZoneLookConfig,
    rng: np.random.Generator,
    *,
    lit: bool,
    dose: float,
    off_deg: tuple[float, float] | None,
    crystal_nm: float,
    diffuse: list[tuple[float, list[tuple[int, float, float | None]]]],
    ht_v: float,
    disc: float,
    haadf_in: bool,
    master: kikuchi.Master | None = None,
    pot: bloch.Potential | None = None,
) -> np.ndarray:
    """One raw look, counts, at the camera's 1024 px preset.

    ``dose`` is the exposure's charge over the reference's. ``off_deg`` is how far the crystal
    is off its zone, degrees of (alpha, beta), or ``None`` where there is no crystal, and
    ``crystal_nm`` its thickness along the beam; ``master`` is its Kikuchi table. ``diffuse``
    is what scatters the halo: for each material its effective thickness, Å, and its atoms
    (``kikuchi.diffuse_per_a``), the crystal first. ``disc`` is the share of the beam that
    stays in the disc. With ``pot``, the crystal's potential, the disc is the crystal's
    convergent-beam pattern (:func:`discs`) and ``disc`` is what else the beam passed through.
    """
    n = config.frame_px // 2
    if not lit:
        small = np.clip(rng.normal(_DARK[0], _DARK[1], (n, n)), 0.0, None)
        return np.repeat(np.repeat(np.round(small / _STEP) * _STEP, 2, axis=0), 2, axis=1)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy, r = config.disc_px[0] / 2.0, config.disc_px[1] / 2.0, config.disc_radius_px / 2.0
    from_disc = np.hypot(xx - cx, yy - cy)
    in_disc = from_disc < r
    # The camera's angles: a half-frame pixel's solid angle, and the cone the disc is.
    per_deg2 = abs(float(np.linalg.det(np.asarray(config.pole_px_per_deg, dtype=float)))) / 4.0
    pixel_sr = math.radians(1.0) ** 2 / per_deg2
    theta = np.radians(from_disc / math.sqrt(per_deg2))
    cone = math.radians(r / math.sqrt(per_deg2))
    ladder = np.linspace(0.0, float(theta.max()) + 1e-6, 160)
    beam = _DISC_LEVEL * math.pi * r * r * pixel_sr  # the whole beam, counts times steradians
    glow = np.zeros((n, n))
    for index, (thickness_a, atoms) in enumerate(diffuse):
        if thickness_a <= 0.0:
            continue
        part = beam * thickness_a * np.interp(
            theta, ladder, kikuchi.diffuse_per_a(atoms, ht_v, ladder, cone)
        )
        if index == 0 and off_deg is not None and crystal_nm > 0.0 and master is not None:
            x, y = crystal_coordinates(config, off_deg)
            # Down a zone the beam is channelled onto the atoms and scatters more; and what it
            # scatters leaves the crystal by the same channels, which is the pattern.
            part *= float(master.sample(x[in_disc], y[in_disc], crystal_nm * 10.0, relative=True).mean())
            # The pattern is the crystal's, detector in or out. With it in, what reaches the
            # screen is the shadow's share of it (below): at the looks' camera length that is
            # the star's first disc radius and a half, faint, where nothing could be read; at a
            # shorter one more of the star is inside the hole. How much shows there is not
            # measured: this is the measured shadow carried to another scale.
            part *= master.sample(x, y, crystal_nm * 10.0)
        glow += part
    if haadf_in:
        # The detector takes what falls on it: past its hole only a little reaches the screen.
        share, radius, edge = _SHADOW
        glow *= share / (1.0 + np.exp(np.clip((from_disc - radius) / edge, -50.0, 50.0)))
    spot = in_disc.astype(np.float64)
    if pot is not None and off_deg is not None and crystal_nm > 0.0:
        spot = discs(config, pot, off_deg, crystal_nm)
    if haadf_in:
        # The detector's metal stops the discs as it stops the halo. At the looks' own camera
        # length the bright-field disc is well inside the hole; at a longer one it is not.
        spot = spot * (from_disc < _SHADOW[1] + 3.0 * _SHADOW[2])
    counts = _blur(glow + spot * (_DISC_LEVEL * disc), _CAMERA_BLUR) * dose + _DARK[0]
    counts = counts + rng.normal(0.0, 1.0, counts.shape) * np.sqrt(_STEP * np.clip(counts, 0, None))
    counts = counts + rng.normal(0.0, _STRIPES, (1, n))
    small = np.clip(counts, 0.0, _FULL_SCALE)
    return np.repeat(np.repeat(np.round(small / _STEP) * _STEP, 2, axis=0), 2, axis=1)


#: The camera panel a tool reads (Velox's view of the screen): its size, px, and its display.
#: Velox shows it at "High Contrast", a stretch of the camera's levels: a share of the disc's
#: own level under ``_PANEL_BLACK`` is black, and the disc's level is ``_PANEL_GREY``. On a real
#: panel the disc reads 230 to 247, the dark bands across it about 100, and nothing shows outside
#: it but the brightest streaks.
_PANEL_PX, _PANEL_GREY, _PANEL_BLACK = (200, 200), 235.0, 0.45


def _disc_now(twin: TwinMicroscope) -> tuple[TwinZoneLookConfig, float]:
    """The look's set-up with the disc at the probe's semi-angle now, and how much brighter
    each of its pixels is than at the declared one (DESIGN §3.45). ``disc_radius_px`` is the
    disc at the world's declared ``aperture_rad``; another C2 scales the cone and its radius
    with it, and the same beam spread over another area. The camera's scale stays."""
    config = twin._config.zone_look
    assert config is not None
    scale = twin.current_alpha_rad() / float(twin._config.aperture_rad)
    # The camera length: the config's numbers are of the twin's own at its start. At another the
    # whole pattern is that much larger or smaller on the camera and as much fainter or brighter
    # a pixel; the detector's shadow, cast on the screen itself, stays where it is. No look of
    # the column at another camera length stands behind this: it is the geometry alone.
    length = float(twin._camera_length_m) / float(twin._config.camera_length_m)
    if scale == 1.0 and length == 1.0:
        return config, 1.0
    update: dict[str, object] = {"disc_radius_px": config.disc_radius_px * scale * length}
    if length != 1.0:
        update["pole_px_per_deg"] = tuple(
            tuple(v * length for v in row) for row in config.pole_px_per_deg
        )
    return config.model_copy(update=update), (scale * length) ** -2


def panel(twin: TwinMicroscope) -> tuple[np.ndarray, float]:
    """What the camera's panel shows of the bright-field disc now, 8-bit grey, and its mrad a
    pixel: the look zonewalk's ``look``, ``walk`` and ``centre`` read.

    The screen's camera at high contrast shows the disc unsaturated and little outside it, so
    this is the inside of the disc: the crystal's convergent-beam pattern (:func:`discs`, at
    every binned pixel), which near a zone is the zone's star in dark lines. Vacuum, the
    deposit and metal show a plain disc or none. The detector's being in or out changes
    nothing inside the disc.

    **Its scale is Velox's, not the tilt map's.** Velox's scale bar reads the disc as the
    probe's semi-angle (30 mrad, zonewalk's profile checks it), and the map of pole against
    stage tilt reads the same disc as 35 mrad. The two scales differ by a sixth. The panel says
    what Velox's bar would.
    """
    config = twin._config.zone_look
    if config is None:
        raise AdapterError("the twin has no zone look set up (backend.zone_look)")
    book = twin._tem
    if book.screen != DETECTOR_INSERTED:
        raise AdapterError("the camera views the fluorescent screen, and the screen is retracted")
    twin._advance_clock(twin._config.clock.acquire_overhead_s)
    n = config.frame_px // 2
    # Velox's scale: the declared semi-angle across the declared disc. The disc drawn below is
    # the semi-angle C2 gives now, on the same scale.
    mrad_per_px = float(twin._config.aperture_rad) * 1e3 / (config.disc_radius_px / 2.0)
    config, _ = _disc_now(twin)
    rows, cols = _PANEL_PX
    cx, cy = round(config.disc_px[0] / 2.0), round(config.disc_px[1] / 2.0)
    window = (slice(cy - rows // 2, cy + rows // 2), slice(cx - cols // 2, cx + cols // 2))
    rng = twin._stream("panel", twin._tem_rng)
    # The "look" row of ``twin_states.BEAM_RULES``: the high tension, the valves, the blanker.
    lit = twin._beam_reaches_specimen("look")
    x, y = twin._probe_place()
    at = getattr(twin._sample, "thickness_at", None)
    crystal_nm, _, opaque = (0.0, 0.0, False) if at is None else at(x, y)
    if not lit or opaque:
        dark = np.clip(rng.normal(0.3, 0.3, _PANEL_PX), 0.0, 255.0)
        return dark.astype(np.uint8), mrad_per_px
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    plain = (np.hypot(xx - config.disc_px[0] / 2.0, yy - config.disc_px[1] / 2.0)
             < config.disc_radius_px / 2.0).astype(np.float64)  # fmt: skip
    pattern = plain
    off = off_zone_deg(twin)
    if off is not None and crystal_nm > 0.0:
        slant = math.cos(float(twin._stage.alpha)) * math.cos(float(twin._stage.beta))
        pot = _potential(twin._sample.kikuchi_table, float(twin._config.ht_v))
        pattern = discs(config, pot, off, crystal_nm / slant, stride=1)
    level = float(np.percentile(pattern[plain > 0.0], 80))
    shown = (_blur(pattern, 0.8)[window] / max(level, 1e-6) - _PANEL_BLACK) / (1.0 - _PANEL_BLACK)
    grey = _PANEL_GREY * np.clip(shown, 0.0, None) + rng.normal(0.0, 1.5, shown.shape)
    return np.clip(grey, 0.0, 255.0).astype(np.uint8), mrad_per_px


def off_zone_deg(twin: TwinMicroscope) -> tuple[float, float] | None:
    """How far the crystal under the resting probe is off its zone, degrees of (alpha, beta);
    ``None`` where there is no crystal to say."""
    sample = twin._sample
    zone = getattr(sample, "zone_tilt_deg", None)
    at = getattr(sample, "thickness_at", None)
    if zone is None or at is None:
        return None
    x, y = twin._probe_place()
    crystal_nm, _, opaque = at(x, y)
    if opaque or crystal_nm <= 0.0:
        return None
    bend = sample.local_tilt_rad(x, y)
    stage = twin._stage
    return (
        math.degrees(float(stage.alpha) + bend[0]) - zone[0],
        math.degrees(float(stage.beta) + bend[1]) - zone[1],
    )


def _diffuse(
    twin: TwinMicroscope, master: kikuchi.Master | None, crystal_nm: float, deposit_nm: float
) -> list[tuple[float, list[tuple[int, float, float | None]]]]:
    """What scatters the halo under the probe: the crystal, then the deposit. Each material's
    thickness is cut down as its own mean free path takes the beam away (what has left the
    disc once is counted once)."""
    lamella = twin._config.lamella
    free = (500.0, 400.0) if lamella is None else lamella.mean_free_path_nm
    out: list[tuple[float, list[tuple[int, float, float | None]]]] = []
    for nm, path_nm, atoms in (
        (crystal_nm, free[0], _crystal_atoms(master)),
        (deposit_nm, free[1], [(z, per_nm / 10.0, None) for z, per_nm in DEPOSIT.composition]),
    ):
        out.append((10.0 * path_nm * (1.0 - math.exp(-nm / path_nm)) if nm > 0.0 else 0.0, atoms))
    return out


def annulus_factor(
    twin: TwinMicroscope, reference: tuple[float, float], now: tuple[float, float]
) -> float:
    """How much more or less an annular detector takes at another camera length than at the
    twin's own: what the crystal scatters diffusely into the annulus (``kikuchi.diffuse_per_a``,
    as the look's halo is drawn), and the bright-field disc where the annulus reaches into it.
    One number for a frame, of a window 130 nm thick: the Pt and the rim are not followed."""
    config = twin._config
    table = getattr(twin._sample, "kikuchi_table", None)
    atoms = _crystal_atoms(master_of(table, float(config.ht_v)) if table else None)
    if not atoms:
        return 1.0
    cone = float(twin.current_alpha_rad())

    def taken(inner: float, outer: float) -> float:
        theta = np.linspace(inner, outer, 240)
        per_sr = kikuchi.diffuse_per_a(atoms, float(config.ht_v), theta, cone)
        diffuse = 1300.0 * float(np.trapezoid(per_sr * 2.0 * math.pi * np.sin(theta), theta))
        disc = max(0.0, min(outer, cone) ** 2 - min(inner, cone) ** 2) / (cone * cone)
        return diffuse + disc

    was = taken(*reference)
    return taken(*now) / was if was > 0.0 else 1.0


def _crystal_atoms(master: kikuchi.Master | None) -> list[tuple[int, float, float | None]]:
    if master is None:
        return []
    cell = kikuchi.cell_of(master)
    return [(site.z, site.occ / cell.volume_a3, site.b_a2) for site in cell.sites]


def acquire_look(twin: TwinMicroscope, settings: CameraSettings) -> Frame:
    """One FluCam exposure in STEM, the probe at rest: the look zonewalk reads."""
    config = twin._config.zone_look
    assert config is not None
    book = twin._tem
    if book.screen != DETECTOR_INSERTED:
        raise AdapterError(
            "the FluCam views the fluorescent screen, and the screen is retracted; insert it"
        )
    if twin.is_live_view_running():
        raise AdapterError("a live view is running; stop it before a FluCam look")
    started = twin._advance_clock(settings.exposure_s + twin._config.clock.acquire_overhead_s)
    twin._settle(settings.exposure_s)
    # The "look" row of ``twin_states.BEAM_RULES``: the high tension, the valves, the blanker.
    lit = twin._beam_reaches_specimen("look")
    current = float(twin.current_probe_current())
    config, brighter = _disc_now(twin)
    # The levels are per pixel: the same charge over a smaller disc is brighter in each.
    dose = current * settings.exposure_s / config.reference_charge_c * brighter
    x, y = twin._probe_place()
    at = getattr(twin._sample, "thickness_at", None)
    crystal_nm, deposit_nm, opaque = (0.0, 0.0, False) if at is None else at(x, y)
    off = off_zone_deg(twin)
    master = None
    if off is not None:
        master = master_of(twin._sample.kikuchi_table, float(twin._config.ht_v))
        if abs(float(master.about["ht_v"]) - float(twin._config.ht_v)) > 1.0:
            raise AdapterError(
                f"the crystal's Kikuchi table is for {master.about['ht_v'] / 1e3:.0f} kV and the "
                f"twin is at {twin._config.ht_v / 1e3:.0f} kV; set `ht_v` to the table's"
            )
    through = 0.0 if opaque else twin._probe_transmission()
    pot = None
    if master is not None and crystal_nm > 0.0:
        # The crystal's own share is in its Bloch waves; what is left for ``disc`` is the
        # deposit over it.
        pot = _potential(twin._sample.kikuchi_table, float(twin._config.ht_v))
        lamella = twin._config.lamella
        path_nm = 400.0 if lamella is None else lamella.mean_free_path_nm[1]
        through = math.exp(-deposit_nm / path_nm)
    haadf_in = "HAADF" not in twin._retracted
    # The beam's path through a tilted lamella is longer than the lamella is thick.
    slant = math.cos(float(twin._stage.alpha)) * math.cos(float(twin._stage.beta))
    crystal_nm, deposit_nm = crystal_nm / slant, deposit_nm / slant
    data = draw(
        config,
        twin._stream("look", twin._tem_rng),
        lit=lit,
        dose=dose,
        off_deg=off,
        crystal_nm=crystal_nm,
        diffuse=[] if opaque else _diffuse(twin, master, crystal_nm, deposit_nm),
        ht_v=float(twin._config.ht_v),
        disc=through,
        haadf_in=haadf_in,
        master=master,
        pot=pot,
    ).astype(np.float32)
    if lit:
        spot = twin._config.resting_probe_diameter_m
        twin._book_dose(
            "look", x, y, spot, spot, current * settings.exposure_s / ELECTRON_CHARGE_C, round=True
        )
    metadata = FrameMetadata(
        acquired_at=twin._stamp(started),
        detector="Flucam",
        optical_mode=OpticalMode.STEM,
        # The pixels are angles on the screen: no real-space size is true of them.
        field_of_view_m=0.0,
        pixel_size_m=0.0,
        defocus_m=twin._defocus_m,
        dwell_time_s=settings.exposure_s,
        stage=twin._reported_stage(),
        is_beam_blanked=twin._blanked,
        scan_rotation_rad=None,
        beam_shift=None,
        camera_length_m=twin._camera_length_m,
        collection_angles_rad=None,
        extra={
            "source": "twin",
            "plane": "stem-look",
            "twin_time_s": started,
            "haadf": "inserted" if haadf_in else "retracted",
        },
    )
    # Whether the look was lit and what made its pattern are the twin's to know, not the
    # look's metadata (DESIGN §3.42): an operator tells a crystal from its picture.
    twin._keep_truth(
        "Flucam",
        started,
        {
            "lit": lit,
            "pattern": "computed: Bloch-wave Kikuchi table of the crystal"
            if master is not None
            else "none",
        },
        metadata.acquired_at,
    )
    twin._emit("acquire_camera", camera="Flucam", exposure_s=settings.exposure_s, plane="stem-look")
    return Frame(data=data, metadata=metadata)


__all__ = [
    "acquire_look",
    "crystal_coordinates",
    "discs",
    "draw",
    "first_axis",
    "off_zone_deg",
    "panel",
]
