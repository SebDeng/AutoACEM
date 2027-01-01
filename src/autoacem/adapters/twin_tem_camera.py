"""The twin's TEM camera exposure: the image or the pattern on the FluCam or the Ceta.

This is the transaction around ``adapters.tem_optics``, as
``adapters.twin_diffraction`` is the one around the wave kernel. It:
- refuses what must be refused, first among them the Ceta in diffraction;
- advances the virtual clock and paces the exposure;
- works out where the beam, the selected area and the apertures are;
- asks ``adapters.twin_tem_content`` what the specimen is made of there, and
  in diffraction asks the sample for a 3D crystal under the aperture, whose
  pattern ``adapters.twin_saed`` works out by Bloch waves (the twin's model
  ``saed_crystals``);
- draws the FluCam's diffraction at the column's measured scale, a fact of
  the twin (model ``flucam_diffraction_scale``), where ``config.py``'s
  geometry is a stand-in;
- turns the fraction of the beam on each pixel into electrons, and those
  into camera counts, from the twin's own TEM stream;
- records the exposure on the TEM dose ledger.

It reads the twin's privates, as the diffraction module does, and lists them:
- state: ``_blanked``, ``_camera_length_m``, ``_config``, ``_defocus_m``,
  ``_mode``, ``_sample``, ``_stage``, ``_tem``, ``_tem_rng``;
- methods: ``_advance_clock``, ``_beam_reaches_specimen``, ``_emit``, ``_ensure_open``,
  ``_on_specimen``, ``_piezo_displaced``, ``_reported_stage``, ``_sample_offsets_m``,
  ``_settle``, and the public ``get_magnification`` and
  ``is_live_view_running``.

None of them belongs to the STEM paths' random stream. The golden hashes do
not move.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import CameraGeometry, TwinCameraResponse
from ..errors import AdapterError, NotSupportedError
from ..instrument.microscope import (
    DETECTOR_INSERTED,
    is_ceta,
    refuse_ceta_in_diffraction,
)
from ..instrument.types import (
    CameraSettings,
    Frame,
    FrameMetadata,
    OpticalMode,
    StagePosition,
)
from . import tem_optics, twin_kikuchi, twin_saed
from .twin_diffraction import resolve_camera
from .twin_raster import ELECTRON_CHARGE_C, specimen_coordinates, tilt_cosines
from .twin_tem_content import tem_maps

if TYPE_CHECKING:
    from .twin import TwinMicroscope

#: The cameras a TEM exposure can use on the twin: the FluCam under the
#: screen's view, and the Ceta below it.
_TEM_CAMERAS = ("Flucam", "BM-Ceta")
#: Patterns and images are rendered no larger than this and then repeated
#: up to the camera's pixels: a 4k Ceta frame costs its noise, not its physics.
_RENDER_MAX_PX = 1024
#: Samples per axis across the selected area.
_SELECTED_AREA_SAMPLES = 48


def _is_flucam(name: str) -> bool:
    return "flucam" in name.casefold()


def _resolve(twin: TwinMicroscope, name: str) -> CameraGeometry:
    if not any(name.casefold() == c.casefold() for c in _TEM_CAMERAS):
        raise NotSupportedError(
            f"{name!r} is not a TEM camera on the twin; TEM exposures go to {list(_TEM_CAMERAS)}"
        )
    for camera in twin._config.cameras:
        if camera.name.casefold() == name.casefold():
            return camera
    return resolve_camera(twin._config, name)


def _aperture_diameter_m(name: str) -> float:
    try:
        return float(name) * 1e-6
    except ValueError as exc:
        raise AdapterError(f"aperture {name!r} does not name its diameter in micrometres") from exc


def _counts(
    rng: np.random.Generator, expected_e: np.ndarray, response: TwinCameraResponse
) -> tuple[np.ndarray, float]:
    """Poisson electrons through gain, offset, readout and the well; and the saturated share."""
    electrons = rng.poisson(np.clip(expected_e, 0.0, None))
    counts = electrons * response.gain_counts_per_e + response.offset_counts
    if response.readout_sigma_counts > 0.0:
        counts = counts + rng.normal(0.0, response.readout_sigma_counts, counts.shape)
    saturated = float(np.mean(counts >= response.saturation_counts))
    return np.clip(counts, 0.0, response.saturation_counts).astype(np.float32), saturated


def _upsample(image: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return image
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1) / (factor * factor)


def acquire_camera(twin: TwinMicroscope, settings: CameraSettings) -> Frame:
    """One TEM exposure on a camera (DESIGN §3.29)."""
    twin._ensure_open()
    book = twin._tem
    # This refusal comes before every other question: diffraction can damage the Ceta.
    refuse_ceta_in_diffraction(settings.camera, book.projector, twin._ceta)
    if (
        twin._mode is OpticalMode.STEM
        and _is_flucam(settings.camera)
        and twin._config.zone_look is not None
    ):
        # The probe at rest, seen on the screen: the look the trial tilts by (DESIGN §3.35).
        return twin_kikuchi.acquire_look(twin, settings)
    if twin._mode is not OpticalMode.TEM:
        raise NotSupportedError(
            "a TEM camera exposure needs TEM mode; in STEM a camera is read through "
            "acquire_diffraction or acquire_4d"
        )
    if twin.is_live_view_running():
        raise AdapterError("a live view is running; stop it before a TEM exposure")
    camera = _resolve(twin, settings.camera)
    screen_in = book.screen == DETECTOR_INSERTED
    if _is_flucam(camera.name) and not screen_in:
        raise AdapterError(
            "the FluCam views the fluorescent screen, and the screen is retracted; insert it"
        )
    if is_ceta(camera.name) and screen_in:
        raise AdapterError("the fluorescent screen is in, and it shadows the Ceta; retract it")
    optics = twin._config.tem.optics
    # The beam's current now: the optics' declared one, followed by the condenser (DESIGN §3.45).
    beam_current_a = twin._tem_beam_current()
    response = optics.flucam if _is_flucam(camera.name) else optics.ceta
    rows, cols = (camera.shape[0] // settings.binning, camera.shape[1] // settings.binning)
    factor = max(1, math.ceil(max(rows, cols) / _RENDER_MAX_PX))
    while rows % factor or cols % factor:
        factor += 1
    render_shape = (rows // factor, cols // factor)

    started = twin._advance_clock(settings.exposure_s + twin._config.clock.acquire_overhead_s)
    twin._settle(settings.exposure_s)
    # The "tem_camera" row of ``twin_states.BEAM_RULES``: the high tension, the valves, the
    # blanker.
    lit = twin._beam_reaches_specimen("tem_camera")

    stage = twin._stage
    offset = (0.0, 0.0)
    if twin._config.noise.drifts_the_sample or twin._piezo_displaced():
        offset = tuple(
            twin._sample_offsets_m(
                1, settings.exposure_s, started, rng=twin._tem_rng, scan_noise=False
            )[0]
        )
    tilt = (float(stage.alpha), float(stage.beta or 0.0))
    ht_v = float(twin._config.ht_v)
    lens = book.lens_mode
    factor_reported = optics.reported_beam_diameter_factor.get(lens, 1.0)
    beam_diameter = book.beam_diameter_m / factor_reported
    beam_radius = beam_diameter / 2.0
    beam_shift = book.deflectors["beam_shift"]
    axis = np.array([float(stage.x or 0.0), float(stage.y or 0.0)])
    beam_center = axis + np.array(beam_shift)
    tilt_vendor = book.deflectors["beam_tilt"]
    tau = (
        tilt_vendor[0] * optics.beam_tilt_rad_per_unit,
        tilt_vendor[1] * optics.beam_tilt_rad_per_unit,
    )
    objective = _objective_aperture(twin, optics, tau)
    selected = _selected_area(twin, optics, axis)
    world = _World(twin, offset, stage)

    extra: dict[str, Any] = {
        "source": "twin",
        "twin_time_s": started,
        "lit": lit,
        "ht_v": ht_v,
        "tilt_rad": tilt,
        "beam": {
            "current_a": beam_current_a,
            "diameter_reported_m": book.beam_diameter_m,
            "diameter_m": beam_diameter,
            "center_m": tuple(float(v) for v in beam_center),
            "tilt_rad": tau,
        },
        "apertures": {
            "objective": None
            if objective is None
            else {"radius_rad": objective.radius_rad, "center_rad": objective.center_rad},
            "SA": None if selected is None else selected.record(),
        },
        "beam_stop": book.beam_stop,
        "camera_response": response.model_dump(),
        "binning": settings.binning,
        "provisional": optics.provisional,
    }
    beam_area_a2 = math.pi * (beam_radius * 1e10) ** 2
    electrons_per_a2 = beam_current_a * settings.exposure_s / ELECTRON_CHARGE_C
    electrons_per_a2 /= beam_area_a2

    if book.projector == "diffraction":
        expected, plane_extra, camera_length = _diffraction(
            twin, camera, settings, render_shape, world, selected, beam_center, beam_radius,
            objective, tau, tilt, ht_v,
        )
        pixel_size = 0.0
        fov = 0.0
        extra["plane"] = "tem-diffraction"
    else:
        expected, plane_extra = _image(
            twin, camera, settings, render_shape, world, selected, beam_center, beam_radius,
            objective, tilt, ht_v,
        )
        camera_length = None
        pixel_size = plane_extra["pixel_size_m"]
        fov = pixel_size * cols
        extra["plane"] = "tem-image"
    extra.update(plane_extra)
    expected_e = expected * (beam_current_a * settings.exposure_s / ELECTRON_CHARGE_C)
    if not lit:
        expected_e = np.zeros_like(expected_e)
    expected_e = tem_optics.gaussian_blur(expected_e, response.psf_sigma_px / factor)
    expected_e = _upsample(expected_e, factor)
    rng = twin._stream(f"tem/{camera.name}", twin._tem_rng)
    data, saturated = _counts(rng, expected_e, response)
    extra["saturated_fraction"] = saturated
    extra["dose_e_per_a2"] = electrons_per_a2 if lit else 0.0
    if lit:
        book.exposures.append(
            (
                float(beam_center[0]),
                float(beam_center[1]),
                float(beam_radius),
                float(beam_current_a * settings.exposure_s / ELECTRON_CHARGE_C),
            )
        )
        twin._book_dose(
            "tem",
            *twin._on_specimen(float(beam_center[0]), float(beam_center[1])),
            2.0 * float(beam_radius),
            2.0 * float(beam_radius),
            float(beam_current_a * settings.exposure_s / ELECTRON_CHARGE_C),
            round=True,
        )
    acquired_at = twin._stamp(started)
    extra = _column_metadata(twin, camera.name, started, extra, acquired_at)
    metadata = FrameMetadata(
        acquired_at=acquired_at,
        detector=camera.name,
        optical_mode=OpticalMode.TEM,
        # A diffraction frame's pixels are angles; the honest real-space values
        # are zero, and the selected area is in extra["apertures"]["SA"].
        field_of_view_m=fov,
        pixel_size_m=pixel_size,
        defocus_m=twin._defocus_m,
        dwell_time_s=settings.exposure_s,
        stage=twin._reported_stage(),
        is_beam_blanked=twin._blanked,
        # The stage-to-camera map is a mirror on this column, which no
        # rotation expresses; it is in extra instead.
        scan_rotation_rad=None,
        beam_shift=None,
        camera_length_m=camera_length,
        collection_angles_rad=None,
        extra=extra,
    )
    twin._emit(
        "acquire_camera",
        camera=camera.name,
        exposure_s=settings.exposure_s,
        plane=extra["plane"],
    )
    return Frame(data=data, metadata=metadata)


#: What a TEM exposure's metadata does not carry because the column's does not (DESIGN §3.42):
#: the twin's own knowledge of it, kept for ``TwinMicroscope.frame_truth``. Whether the beam
#: reached the specimen, the stage's true tilt (beta's backlash in it; ``metadata.stage`` is the
#: read-back), the apertures' true geometry, the camera's response model, where the pattern's
#: centre falls, the selected area's truth, the phases and the crystal under it, the dose, the
#: stage-to-camera map and image rotation (the column's adapter claims none), the twin's notes,
#: and the calibration the column does not write in a frame: the high tension, the camera
#: length's label, nominal and true values (``metadata.camera_length_m`` is the column's read),
#: and the angular pixel, true and nominal (the column's adapter claims no scale, and
#: ``tem/runner`` prints "scale uncalibrated"). The column says none of these: an operator
#: measures them.
TEM_TRUTH_KEYS = (
    "lit",
    "ht_v",
    "camera_length",
    "angular_pixel_rad",
    "angular_pixel_nominal_rad",
    "max_angle_rad",
    "tilt_rad",
    "stage_to_camera",
    "image_rotation_rad",
    "apertures",
    "camera_response",
    "provisional",
    "center_px",
    "selected_area",
    "unscattered_fraction",
    "phases",
    "crystal",
    "notes",
    "dose_e_per_a2",
    "aperture_rad",
    "aperture_center_rad",
    "bright_field",
)


def _column_metadata(
    twin: TwinMicroscope, camera: str, started: float, extra: dict[str, Any], acquired_at: Any
) -> dict[str, Any]:
    """A TEM exposure's metadata as the column gives it; the rest to the twin's truth.

    The beam keeps only the diameter the console reports. The camera length is the column's
    read in ``metadata.camera_length_m``; its true value, and the angular pixel the true one
    makes (2.6 % from the nominal), are the truth an operator finds by indexing a known pattern.
    """
    truth = {key: extra.pop(key) for key in TEM_TRUTH_KEYS if key in extra}
    beam = extra.pop("beam", None)
    if beam is not None:
        truth["beam"] = beam
        extra["beam"] = {"diameter_reported_m": beam["diameter_reported_m"]}
    twin._keep_truth(camera, started, truth, acquired_at)
    return extra


class _World:
    """Stage coordinates to the sample's, at the instant the exposure starts.

    The sample has drifted by ``offset``. A tilted specimen is foreshortened about the tilt
    axis, which passes through the optical axis, so only the distance from the stage position
    is divided by cos, through the helper every STEM path uses
    (``twin_raster.specimen_coordinates``). Dividing the whole stage coordinate instead would
    scale about the stage's origin: a field 64 um from it would move ~1 um at alpha 10 degrees
    with no height error.
    """

    def __init__(
        self, twin: TwinMicroscope, offset: tuple[float, float], stage: StagePosition
    ) -> None:
        self.sample = twin._sample
        self.offset = offset
        self.stage = stage
        cos_a, cos_b = tilt_cosines(stage)
        self.thickness = 1.0 / max(cos_a * cos_b, 1e-6)

    def axes(self, xs_world: np.ndarray, ys_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return specimen_coordinates(
            xs_world - self.offset[0], ys_world - self.offset[1], self.stage
        )

    def maps(self, xs_world: np.ndarray, ys_world: np.ndarray, *, resolve_gradient: bool):
        xs, ys = self.axes(xs_world, ys_world)
        content = tem_maps(self.sample, xs, ys, resolve_gradient=resolve_gradient)
        # A tilted specimen is thicker along the beam by 1 / (cos a cos b); a
        # layer's coverage is a share of the area, so only thicknesses scale.
        scaled = [
            (phase, amount * (self.thickness if phase.kind != "layers" else 1.0))
            for phase, amount in content.phases
        ]
        return scaled, content.opaque, content.notes


class _SelectedArea:
    def __init__(self, name: str, center: np.ndarray, radius: float) -> None:
        self.name = name
        self.center = center
        self.radius = radius

    def record(self) -> dict[str, Any]:
        return {
            "aperture": self.name,
            "diameter_at_specimen_m": 2.0 * self.radius,
            "center_m": (float(self.center[0]), float(self.center[1])),
        }


def _selected_area(twin: TwinMicroscope, optics: Any, axis: np.ndarray) -> _SelectedArea | None:
    book = twin._tem
    if not book.inserted.get("SA", False):
        return None
    name = book.selected["SA"]
    diameter = _aperture_diameter_m(name)
    position = np.array(book.positions.get(("SA", name), (0.0, 0.0)))
    return _SelectedArea(
        name,
        axis + position / optics.sa_magnification,
        diameter / (2.0 * optics.sa_magnification),
    )


def _objective_aperture(
    twin: TwinMicroscope, optics: Any, tau: tuple[float, float]
) -> tem_optics.Aperture | None:
    book = twin._tem
    if not book.inserted.get("objective", False):
        return None
    name = book.selected["objective"]
    radius = _aperture_diameter_m(name) / (2.0 * optics.objective_focal_m)
    position = book.positions.get(("objective", name), (0.0, 0.0))
    # The aperture sits in the back focal plane; tilting the illumination by
    # tau moves the pattern under it, so relative to the direct beam the
    # aperture's centre is its own offset minus tau.
    center = (
        position[0] / optics.objective_focal_m - tau[0],
        position[1] / optics.objective_focal_m - tau[1],
    )
    return tem_optics.Aperture(radius_rad=radius, center_rad=center)


def _image(
    twin: TwinMicroscope,
    camera: CameraGeometry,
    settings: CameraSettings,
    render_shape: tuple[int, int],
    world: _World,
    selected: _SelectedArea | None,
    beam_center: np.ndarray,
    beam_radius: float,
    objective: tem_optics.Aperture | None,
    tilt: tuple[float, float],
    ht_v: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The fraction of the beam on each pixel of an image, and its geometry."""
    optics = twin._config.tem.optics
    book = twin._tem
    mag = twin.get_magnification()
    native_px = 1e-6 / (optics.image_px_per_um_per_nominal * mag.nominal)
    pixel = native_px * settings.binning
    rows, cols = render_shape
    render_px = pixel * (camera.shape[1] // settings.binning) / cols
    # Camera pixel -> stage offset: the inverse of stage_to_camera, after the
    # per-label rotation.
    matrix = np.array(optics.stage_to_camera, dtype=np.float64)
    angle = optics.image_rotation_rad.get(mag.label, 0.0)
    c, s = math.cos(angle), math.sin(angle)
    to_camera = np.array([[c, -s], [s, c]]) @ matrix
    to_stage = np.linalg.inv(to_camera)
    center = np.array([float(twin._stage.x or 0.0), float(twin._stage.y or 0.0)]) + np.array(
        book.deflectors["image_shift"]
    )
    u = (np.arange(cols) + 0.5 - cols / 2.0) * render_px
    v = (np.arange(rows) + 0.5 - rows / 2.0) * render_px
    uu, vv = np.meshgrid(u, v)
    sx = center[0] + to_stage[0, 0] * uu + to_stage[0, 1] * vv
    sy = center[1] + to_stage[1, 0] * uu + to_stage[1, 1] * vv
    # Render on a separable stage grid over the field's bounding box, then
    # sample it at each camera pixel: the sample worlds are separable.
    x0, x1 = float(sx.min()), float(sx.max())
    y0, y1 = float(sy.min()), float(sy.max())
    nx = max(2, round((x1 - x0) / render_px) + 1)
    ny = max(2, round((y1 - y0) / render_px) + 1)
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    maps, opaque, notes = world.maps(xs, ys, resolve_gradient=False)
    acceptance = optics.acceptance_rad
    if mag.lens_mode == "LM" and optics.lm_acceptance_rad is not None:
        acceptance = optics.lm_acceptance_rad
    aperture = objective or tem_optics.Aperture(radius_rad=acceptance)
    transmitted = tem_optics.transmitted_image(
        maps, opaque, ht_v=ht_v, tilt_rad=tilt, aperture=aperture
    )
    # A crystal passes more or less of the beam as it is turned: bend contours. The phases
    # above give its average level; this is the part that turns with it. On the specimen's
    # own coordinates, as the phases are: on the stage grid itself a tilted lamella's bend
    # contours would sit off the lamella by the foreshortening.
    turned = getattr(twin._sample, "diffraction_contrast", None)
    if turned is not None and aperture.passes_direct_beam:
        transmitted = transmitted * turned(*world.axes(xs, ys), aperture.radius_rad)
    fx = (sx - x0) / max(x1 - x0, 1e-30) * (nx - 1)
    fy = (sy - y0) / max(y1 - y0, 1e-30) * (ny - 1)
    image = _bilinear(transmitted, fx, fy)
    # Electrons per pixel per incident electron: the pixel's share of the
    # illuminated disc.
    inside_beam = np.hypot(sx - beam_center[0], sy - beam_center[1]) <= beam_radius
    share = render_px * render_px / (math.pi * beam_radius * beam_radius)
    fraction = image * inside_beam * share
    if selected is not None:
        # In imaging the SA aperture sits in the first image plane: only the
        # selected disc reaches the camera, which is how it is centred.
        fraction = fraction * (
            np.hypot(sx - selected.center[0], sy - selected.center[1]) <= selected.radius
        )
    return fraction, {
        "pixel_size_m": pixel,
        "magnification": mag.model_dump(),
        "stage_to_camera": optics.stage_to_camera,
        "image_rotation_rad": angle,
        "aperture_rad": aperture.radius_rad,
        "aperture_center_rad": aperture.center_rad,
        "bright_field": aperture.passes_direct_beam,
        "notes": list(notes),
    }


def _bilinear(image: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    ny, nx = image.shape
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
    tx = np.clip(fx - x0, 0.0, 1.0)
    ty = np.clip(fy - y0, 0.0, 1.0)
    top = image[y0, x0] * (1 - tx) + image[y0, x0 + 1] * tx
    bottom = image[y0 + 1, x0] * (1 - tx) + image[y0 + 1, x0 + 1] * tx
    return top * (1 - ty) + bottom * ty


def _diffraction(
    twin: TwinMicroscope,
    camera: CameraGeometry,
    settings: CameraSettings,
    render_shape: tuple[int, int],
    world: _World,
    selected: _SelectedArea | None,
    beam_center: np.ndarray,
    beam_radius: float,
    objective: tem_optics.Aperture | None,
    tau: tuple[float, float],
    tilt: tuple[float, float],
    ht_v: float,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """The fraction of the beam on each pixel of a selected-area pattern."""
    optics = twin._config.tem.optics
    book = twin._tem
    nominal = float(twin._camera_length_m)
    true_length = nominal * optics.camera_length_scale
    rows, cols = render_shape
    full_cols = camera.shape[1] // settings.binning
    nominal_px = _nominal_angular_pixel(twin, camera, nominal) * settings.binning
    true_px = nominal_px / optics.camera_length_scale
    render_px = true_px * full_cols / cols
    # Where the selected area is, and what it sees.
    if selected is not None:
        center, radius = selected.center, selected.radius
    else:
        center, radius = beam_center, beam_radius
    n = _SELECTED_AREA_SAMPLES
    xs = center[0] + np.linspace(-radius, radius, n)
    ys = center[1] + np.linspace(-radius, radius, n)
    xx, yy = np.meshgrid(xs, ys)
    weight = (np.hypot(xx - center[0], yy - center[1]) <= radius) & (
        np.hypot(xx - beam_center[0], yy - beam_center[1]) <= beam_radius
    )
    weight = weight.astype(np.float64)
    maps, opaque, notes = world.maps(xs, ys, resolve_gradient=True)
    # A 3D crystal under the aperture diffracts by its Bloch waves (``twin_saed``), not as the
    # amorphous phase its mass-thickness is in ``maps``.
    slab = None
    if twin.models.on("saed_crystals"):
        own = getattr(world.sample, "saed_crystal", None)
        slab = None if own is None else own(*world.axes(xs, ys))
    total_weight = float(weight.sum())
    contributions: list[tem_optics.Contribution] = []
    unscattered = 0.0
    base = np.zeros_like(weight)
    if total_weight > 0.0:
        exponent = np.zeros_like(weight)
        grouped: dict[str, tuple[tem_optics.Phase, np.ndarray]] = {}
        for phase, amount in maps:
            if slab is not None and phase.key == slab.key:
                continue
            exponent = exponent + amount * (
                tem_optics.mu_elastic(phase, ht_v) + tem_optics.mu_inelastic(phase, ht_v)
            )
            held = grouped.get(phase.key)
            grouped[phase.key] = (phase, amount if held is None else held[1] + amount)
        clear = 1.0 - np.clip(opaque, 0.0, 1.0)
        through = weight * clear * np.exp(-exponent)
        if slab is not None:
            crystal = slab.thickness_nm > 0.0
            base = np.where(crystal, through, 0.0) / total_weight
            through = np.where(crystal, 0.0, through)
        unscattered = float(through.sum() / total_weight)
        for phase, amount in grouped.values():
            amount = amount * clear
            if phase.kind == "layers":
                coverage = float((weight * amount).sum() / total_weight)
                if coverage > 0.0:
                    contributions.append(tem_optics.Contribution(phase, coverage, 1.0))
            else:
                present = weight * (amount > 0.0)
                share = float(present.sum())
                if share > 0.0:
                    mean = float((weight * amount).sum() / share)
                    contributions.append(
                        tem_optics.Contribution(phase, share / total_weight, mean)
                    )
    # The incident electrons this pattern is made of: the selected share of the beam.
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0])
    area = total_weight * cell
    beam_share = min(1.0, area / (math.pi * beam_radius * beam_radius))
    matrix = optics.stage_to_camera
    geometry_tau = np.array(matrix, dtype=np.float64) @ np.array(tau)
    c, s = math.cos(optics.diffraction_rotation_rad), math.sin(optics.diffraction_rotation_rad)
    geometry_tau = np.array([[c, -s], [s, c]]) @ geometry_tau
    center_px = (
        cols / 2.0 + geometry_tau[0] / render_px,
        rows / 2.0 + geometry_tau[1] / render_px,
    )
    geometry = tem_optics.PatternGeometry(
        shape=(rows, cols),
        pixel_rad=render_px,
        center_px=center_px,
        matrix=matrix,
        rotation_rad=optics.diffraction_rotation_rad,
    )
    stop = None
    if book.beam_stop != "retracted":
        scale = cols / full_cols
        stop = tem_optics.BeamStop(
            position=book.beam_stop,
            rod_half_width_px=optics.beam_stop.rod_half_width_px * scale,
            disc_radius_px=optics.beam_stop.disc_radius_px * scale,
            half_gap_px=optics.beam_stop.half_gap_px * scale,
        )
    crystal_pattern = None
    if slab is not None and float(base.sum()) > 0.0:
        crystal_pattern = twin_saed.pattern(
            slab,
            base,
            slab.thickness_nm * world.thickness * 10.0,
            slab.off_a_rad,
            slab.off_b_rad,
            geometry,
            ht_v=ht_v,
            tau=tau,
            illumination_rad=optics.illumination_semi_angle_rad,
        )
        # The lamella's note says its crystal is not modelled, which is the image's truth and
        # not this pattern's.
        stale = {phase.note for phase, _ in maps if phase.key == slab.key}
        notes = (
            *(n for n in notes if n not in stale),
            (
                "the crystal diffracts by its Bloch waves at each place's turn and thickness; "
                "anything amorphous (the Pt deposit) as before"
            ),
        )
    pattern = tem_optics.saed_pattern(
        contributions,
        unscattered,
        ht_v=ht_v,
        tilt_rad=tilt,
        geometry=geometry,
        spot_sigma_rad=optics.illumination_semi_angle_rad / 2.0,
        beam_stop=stop,
        spots=None if crystal_pattern is None else crystal_pattern.spots,
        diffuse=None if crystal_pattern is None else crystal_pattern.diffuse,
    )
    if objective is not None:
        # In diffraction the objective aperture sits in the plane being
        # recorded: it cuts the pattern to its disc, around the optical axis.
        yy_px, xx_px = np.mgrid[0:rows, 0:cols]
        ax = cols / 2.0 + (objective.center_rad[0] + tau[0]) / render_px
        ay = rows / 2.0 + (objective.center_rad[1] + tau[1]) / render_px
        pattern = pattern * (
            np.hypot(xx_px + 0.5 - ax, yy_px + 0.5 - ay) <= objective.radius_rad / render_px
        )
    camera_length_label = f"D {nominal * 1e3:g} mm"
    return (
        pattern * beam_share,
        {
            "camera_length": {
                "label": camera_length_label,
                "nominal_m": nominal,
                "true_m": true_length,
            },
            "angular_pixel_rad": true_px,
            "angular_pixel_nominal_rad": nominal_px,
            "max_angle_rad": true_px * full_cols / 2.0,
            "center_px": (
                center_px[0] * full_cols / cols,
                center_px[1] * (camera.shape[0] // settings.binning) / rows,
            ),
            "selected_area": {
                "center_m": (float(center[0]), float(center[1])),
                "diameter_m": 2.0 * radius,
                "beam_share": beam_share,
            },
            "unscattered_fraction": unscattered,
            "phases": [
                {"key": c.phase.key, "coverage": c.coverage, "amount": c.amount}
                for c in contributions
            ],
            "crystal": None if crystal_pattern is None else crystal_pattern.record,
            "notes": list(notes),
        },
        nominal,
    )


def _nominal_angular_pixel(twin: TwinMicroscope, camera: CameraGeometry, nominal_m: float) -> float:
    """The nominal angle a camera pixel spans in TEM diffraction, radians, at binning 1.

    The camera's geometry in ``config.py`` is a stand-in for the FluCam (100 mrad at 140 mm:
    12.4 px a nominal mrad at 340 mm). With the model ``flucam_diffraction_scale`` on, the
    FluCam takes the column's measured scale instead, a fact of the twin (DESIGN §3.29):
    6.55 raw px a mrad at D 340 mm, in proportion to the camera length.
    """
    if _is_flucam(camera.name) and twin.models.on("flucam_diffraction_scale"):
        per_mrad = float(twin.facts.value("camera.flucam.diffraction_px_per_mrad"))
        reference = float(twin.facts.value("camera.flucam.diffraction_reference_m"))
        return 1e-3 / (per_mrad * nominal_m / reference)
    return 2.0 * camera.max_angle_at(nominal_m) / camera.shape[1]


__all__ = ["acquire_camera"]
