"""One view of a world: its material map, expected electrons, counts, labels and meta.

``render_view`` chains a world's ``render(grid)``, the imaging mode
(``imaging.stem_expected`` or ``tem_expected``), the detector (``detectors.stem_counts`` or
``camera_counts``) and the labels' visibility at the view's dose (DESIGN §3.38). A view's meta
names this function as its source; the twin keeps its own record of how the view was taken.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import detectors, imaging, labels
from .types import (
    AutoContrast,
    CameraResponse,
    Grid,
    Mode,
    StemOptics,
    StemResponse,
    TemOptics,
    View,
)

#: What a view's meta names as its source.
SOURCE = "autoacem_scene.render.render_view"
#: The TEM camera's channel name.
TEM_CHANNEL = "BF"


def _finder_layout(world: Any) -> Any:
    """A finder carrier's glyph layout, or ``None`` for a world without one."""
    hook = getattr(world, "finder_layout", None)
    if hook is None:
        return None
    from . import finder  # only a world with the hook needs it

    return finder.finder_layout(world)


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    return labels._plain(value)


def _sigma_eff(read_noise_e: float, quant_step: float, gain: float) -> float:
    q = quant_step / gain if gain > 0.0 else 0.0
    return math.sqrt(read_noise_e * read_noise_e + q * q / 12.0)  # x * x: pow(x, 2) is libm's


def _clip_e(offset: float, gain: float, clip_max: float) -> tuple[float, float] | None:
    """The readout's range [0, clip_max] counts in electrons (``labels.Channel.clip_e``)."""
    if not gain > 0.0:
        return None
    return (-offset / gain, (clip_max - offset) / gain)


def _stem_responses(
    response: StemResponse | Mapping[str, StemResponse], optics: StemOptics
) -> dict[str, StemResponse]:
    names = [d.name for d in optics.detectors]
    if isinstance(response, StemResponse):
        return dict.fromkeys(names, response)
    if not isinstance(response, Mapping):
        raise TypeError("STEM response must be a StemResponse or a mapping channel -> StemResponse")
    missing = [n for n in names if n not in response]
    if missing:
        raise KeyError(f"no StemResponse for channels {missing}")
    return {n: response[n] for n in names}


def render_view(
    world: Any,
    grid: Grid,
    mode: Mode,
    optics: StemOptics | TemOptics,
    response: StemResponse | Mapping[str, StemResponse] | CameraResponse,
    rng: np.random.Generator,
    label_lo: float = 3.0,
    label_hi: float = 5.0,
    *,
    camera_excess_f: float | None = None,
    stem_contrast: Mapping[str, AutoContrast] | None = None,
) -> View:
    """Render one view of ``world``: material map, expected electrons, counts, labels, meta.

    Deterministic for a given Generator state. See the module docstring for the
    response forms and the TEM grid convention.
    """
    if mode not in ("STEM", "TEM"):
        raise ValueError(f"mode must be 'STEM' or 'TEM', got {mode!r}")
    if not isinstance(optics, StemOptics if mode == "STEM" else TemOptics):
        raise TypeError(f"{mode} views need {'StemOptics' if mode == 'STEM' else 'TemOptics'}")
    material = world.render(grid)
    if material.grid != grid:
        raise ValueError("the world rendered a different grid than it was asked for")
    instances = [inst for inst in material.instances if np.size(inst.pixels)]
    phases = tuple(world.phases())
    # the open share of each pixel: a known factor of every film-borne background (labels)
    transmit = None
    if material.opaque is not None and np.any(material.opaque):
        transmit = 1.0 - np.asarray(material.opaque, dtype=np.float64)
    counts: dict[str, np.ndarray] = {}
    expected: dict[str, np.ndarray] = {}
    channels: dict[str, labels.Channel] = {}
    meta: dict[str, Any] = {
        "package": "autoacem_scene",
        "source": SOURCE,
        "numpy": np.__version__,
        "vocabulary_version": labels.VOCABULARY_VERSION,
        "domain": "twin",
        "mode": mode,
        "grid": _plain(grid),
        "world": {
            "class": f"{type(world).__module__}.{type(world).__qualname__}",
            "seed": int(world.seed),
            "phases": list(phases),
        },
        "labels": {"lo": float(label_lo), "hi": float(label_hi)},
    }
    if mode == "STEM":
        assert isinstance(optics, StemOptics)
        responses = _stem_responses(response, optics)
        sharp = imaging.stem_expected(
            material, optics, {n: r.efficiency for n, r in responses.items()}, phases=phases
        )
        sigma = imaging.probe_sigma_px(optics, grid)
        if stem_contrast:
            # the operator's brightness and contrast, set from the frame's own signal
            set_by = {}
            for name in [n for n in responses if n in stem_contrast]:
                responses[name], set_by[name] = detectors.auto_contrast(
                    sharp[name], responses[name], stem_contrast[name]
                )
            meta["auto_contrast"] = set_by
        for name, resp in responses.items():
            c, blurred = detectors.stem_counts(sharp[name], resp, rng, sigma, fast_axis=1)
            readout = _sigma_eff(resp.read_noise_e, resp.quant_step, resp.gain_counts_per_e)
            var = detectors.noise_variance_e(blurred, resp.excess_f, readout)
            counts[name], expected[name] = c, blurred
            # the fast-axis filter acts before the readout noise; the range clips the counts
            channels[name] = labels.Channel(
                blurred, var, sharp[name], sigma, None, transmit,
                fast_axis_lag1=resp.fir_lag1, readout_var_e=readout * readout,
                clip_e=_clip_e(resp.offset_counts, resp.gain_counts_per_e, resp.clip_max),
            )  # fmt: skip
        meta.update(
            optics=_plain(optics),
            response={n: _plain(r) for n, r in responses.items()},
            dose_e_per_a2=imaging.stem_dose_e_per_a2(optics, grid),
            electrons_per_pixel=imaging.stem_electrons_per_pixel(optics),
            blur_px=sigma,
        )
    else:
        assert isinstance(optics, TemOptics)
        if not isinstance(response, CameraResponse):
            raise TypeError("TEM views need a CameraResponse")
        k = int(response.binning)
        if k < 1 or k != response.binning:
            raise ValueError(f"binning must be a positive integer, got {response.binning!r}")
        cam_f = response.excess_f if camera_excess_f is None else float(camera_excess_f)
        on_grid = dataclasses.replace(
            response, binning=1, psf_sigma_px=response.psf_sigma_px / k, excess_f=cam_f
        )
        sharp_bf = imaging.tem_expected(material, optics, phases=phases)
        c, _ = detectors.camera_counts(sharp_bf, on_grid, rng)
        readout = _sigma_eff(response.read_noise_e, response.quant_step, response.gain_counts_per_e)
        var = detectors.noise_variance_e(sharp_bf, cam_f, readout)
        # the PSF acts after the noise, before the readout noise: the label takes what it
        # leaves (module docstring); the illumination is a known scale of every instance's
        # contrast; the range clips the counts
        illum = imaging.illumination_profile(grid, optics)
        scale = None if float(illum.min()) >= 1.0 else illum
        counts[TEM_CHANNEL], expected[TEM_CHANNEL] = c, sharp_bf
        channels[TEM_CHANNEL] = labels.Channel(
            sharp_bf, var, sharp_bf, 0.0, scale, transmit,
            post_blur_px=on_grid.psf_sigma_px, readout_var_e=readout * readout,
            clip_e=_clip_e(response.offset_counts, response.gain_counts_per_e, response.clip_max),
        )  # fmt: skip
        meta.update(
            optics=_plain(optics),
            response=_plain(response),
            camera_excess_f=cam_f,
            dose_e_per_a2=imaging.tem_dose_e_per_a2(optics),
            electrons_per_pixel=imaging.tem_electrons_per_pixel(optics, grid),
            blur_px=on_grid.psf_sigma_px,
        )
    if instances:
        # instances that record their own material are scored by the contrast they cause
        own = None
        if any(getattr(i, "own", None) for i in instances):
            eff = (
                {n: r.efficiency for n, r in _stem_responses(response, optics).items()}
                if mode == "STEM"
                else None
            )
            # (TEM: the view's own expectation, for instances that own crystal patches)
            exp_tem = expected.get(TEM_CHANNEL) if mode == "TEM" else None
            own = imaging.instance_contrast(
                material, optics, instances, eff, phases=phases, expected=exp_tem
            )
        labels.visibility(instances, grid, channels, label_lo, label_hi, own_contrast=own)
    # finder carriers: what the view shows of each index glyph, and
    # the view's address on the carrier; geometry only, and only for a world with the hook
    layout = _finder_layout(world)
    if layout is not None:
        from . import finder  # only a world with the hook needs it

        finder.annotate(instances, layout, grid)
        meta["address"] = finder.view_address(layout, grid)
    meta["channels"] = list(counts)
    # a channel that detects nothing (a STEM response of efficiency 0) carries no signal
    if mode == "STEM":
        resp_of = _stem_responses(response, optics)  # type: ignore[arg-type]
        meta["channel_available"] = {n: bool(resp_of[n].efficiency > 0.0) for n in counts}
    else:
        meta["channel_available"] = dict.fromkeys(counts, True)
    meta["n_instances"] = len(instances)
    # a scene world (``scene.world.Scene``) records what its factory built; no other has it
    describe = getattr(world, "scene_meta", None)
    if callable(describe):
        meta["scene"] = _plain(describe())
    return View(
        mode=mode,
        grid=grid,
        counts=counts,
        expected_e=expected,
        material=material,
        instances=instances,
        meta=meta,
    )
