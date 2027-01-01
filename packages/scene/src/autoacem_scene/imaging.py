"""Imaging modes: a MaterialMap and an optical setting -> expected electrons per pixel.

Both modes read the same MaterialMap, so a STEM view and a TEM view of the same
place agree about what is there; only the physics of the mode differs.

STEM (``stem_expected``): electrons per pixel N0 = I * dwell / e; per detector
channel the expected detected electrons are N0 * efficiency * s_d, with s_d from
``phasetable.stem_signal`` (direct beam on every detector, single and plural
scattering). Opaque material gives s_d = 0 for every detector.

TEM (``tem_expected``): the illuminated disc (radius r at the specimen, soft
edge, centre given in world metres) carries a dose D = I t / (e pi r^2) e/A^2;
expected electrons per pixel = D * pixel area * illumination profile *
``phasetable.tem_signal``. Outside the disc the camera sees nothing.

API:

- ``stem_dose_e_per_a2(optics, grid)`` and ``stem_electrons_per_pixel(optics)``.
- ``tem_dose_e_per_a2(optics)``.
- ``stem_expected(material, optics, efficiency=None)`` -> dict channel ->
  float32 expected electrons (before the probe blur, which ``detectors``
  applies).
- ``tem_expected(material, optics)`` -> float32 expected electrons per pixel
  (before the camera PSF).
- ``probe_sigma_px(optics, grid)``: the probe blur in pixels.
- ``instance_contrast(material, optics, instances, efficiency=None)`` -> dict
  instance id -> dict channel -> the expected electrons each instance with
  ``own`` material adds on its pixels (``types.Instance``): S(map) - S(map less
  its own material), for the labels.

Also: ``illumination_profile(grid, optics)`` (the TEM disc, 0..1 per pixel),
``tem_electrons_per_pixel(optics, grid)`` (the dose times one pixel's area, at the
disc's centre) and ``disc_blur_add(out, grid, pixels, values, radius_px)`` (a
defocused probe's disc).

Notes on the choices made here:

- ``efficiency`` is a float for every channel or a mapping channel -> float
  (each STEM detector has its own chain, :class:`~autoacem_scene.types.StemResponse`);
  a channel missing from the mapping is detected with efficiency 1. ``detectors``
  does not apply it again: what it receives are DETECTED electrons.
- ``phases`` (keyword, both modes) names the phase set the scattering table is
  built for. A generator passes ``world.phases()``, so one cached table serves
  every view of the world whatever subset of its phases a view holds; by default
  the table holds exactly the phases in ``material.amounts`` (sorted, so the
  same set always hits the same cache entry).
- Compact dense objects. A MaterialMap with a ``compact`` attribute
  (``worlds.base.CompactMaterialMap``: phase -> (footprint coverage c, amount
  in the footprints)) is imaged as the area average it is: a pixel's signal is
  (1 - c) S(background) + c S(background + amount / c), the background being
  the pixel's amounts less the compact part. The signal is nonlinear in
  thickness, so spreading a 50 nm gold sphere's volume over a 156 nm pixel and
  imaging the mean made it 2-3x too dark in TEM; this keeps a particle's
  integrated contrast the same at every pixel size (within ~10%, from the
  footprint's own thickness spread). Only the pixels the footprints touch are
  evaluated twice. Without the attribute nothing changes.
- Footprints. A CompactMaterialMap's ``footprints`` (``worlds.base.Footprint``:
  pixels, coverage of the open part c_k, amounts of several phases) are regions
  of a pixel at their own thickness: the signal there is S(bg) + sum_k c_k
  (S(bg + a_k / c_k) - S(bg)), bg being the amounts less every footprint's (and
  compact object's) part. A rim where a 25 um sheet thins to nothing over 0.2 um,
  imaged as its area average at LM 40x, was 1.4-3x too bright in HAADF and up to
  50x too dark in DF-S; eight thickness bands per pixel bring it within ~10%.
  Footprints are disjoint from compact objects, so their order does not matter.
  A footprint's optional ``bragg`` (fraction B per pixel, lattice spacing d, open
  share o) is the share of its electrons a crystal diffracts by lambda / d (bend
  contours): in TEM it leaves the image when lambda / d exceeds the acceptance
  (the signal there times 1 - B), and B o of it does when the acceptance passes
  the reflection (without an objective aperture a TEM image still shows strong
  contours); in STEM,
  under a 20-30 mrad probe, it is left out (bend contours are weak there and
  absent in HAADF). That is the procedural stand-in; computed contours come with a
  footprint's optional ``crystal`` (a :class:`~.contours.CrystalPatch`: the crystal,
  its orientation in the view and each pixel's lattice tilt and crystalline
  thickness). All of one crystal's patches go through one diffraction call per view
  (``contours``); in TEM the footprint's signal S(bg + amounts / c) is multiplied by
  the normalised bright-field factor and bounded at the open level (1 - opaque), in
  STEM each channel gains clear e^-M delta_d (only the unscattered beam diffracts).
- Layers (``worlds.base.Layer``): material ``dz`` out of the focal plane. In
  STEM the probe there is a disc of radius alpha |dz| (alpha the convergence
  semi-angle), so the signal a layer adds, S(map) - S(map less the layer) on its
  pixels, is spread over that disc (``disc_blur_add``: an area-weighted disc,
  edges of the view mirrored). A lamella 20 um above its neighbour's focus at 30
  mrad is blurred by 0.6 um. TEM mass-thickness contrast is not blurred by
  defocus to first order (the electrons a specimen scatters out of the
  acceptance make it), so TEM ignores layers.
- Instance contrast (``instance_contrast``): a thin deposit on a structured
  background (a scan mark on a lamella's cap and window) is labelled by the
  contrast it causes itself, evaluated on its own pixels with and without its
  material (a map restricted to those pixels, so the cost follows the
  instance's size); in STEM on a defocused layer it is spread by the same disc
  and read back on its pixels (what spreads beyond them is lost to the label: a
  conservative score). An instance whose id is also the key of crystal patches
  (a grain or a twin of the thinned disc, 2026-10-15) owns their diffraction too:
  in TEM its background is its pixels with those patches imaged without
  contours, the orientation average the phase tables hold, so its own contrast
  is its diffraction against the average grain at its thickness. (The half
  grid keys its patches by lamella index, which no hashed instance id is in
  practice.)
- The TEM disc's soft edge is a linear ramp, centred on r, of width
  ``hypot(beam_edge_frac * r, pixel)``: at least one pixel wide, so a disc edge
  crossing a coarse pixel is area-averaged instead of point-sampled (the
  package's no-point-sampling rule). The plateau carries exactly D; the ramp adds
  pi w^2 / 12 to the disc's area (0.02 % at a 5 % edge), which is ignored.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from . import contours, phasetable, scattering
from .types import Grid, MaterialMap, StemOptics, TemOptics

#: Elementary charge, C (exact, SI 2019).
ELEMENTARY_CHARGE_C = 1.602176634e-19

Efficiency = float | Mapping[str, float] | None


def stem_electrons_per_pixel(optics: StemOptics) -> float:
    """Incident electrons per pixel, N0 = I * dwell / e: the probe parks one dwell per pixel."""
    _positive(optics.current_a, "current_a", allow_zero=True)
    _positive(optics.dwell_s, "dwell_s", allow_zero=True)
    return optics.current_a * optics.dwell_s / ELEMENTARY_CHARGE_C


def stem_dose_e_per_a2(optics: StemOptics, grid: Grid) -> float:
    """Areal dose of one STEM frame, e/A^2: N0 spread over one pixel's area."""
    return stem_electrons_per_pixel(optics) / grid.pixel_area_a2


def tem_dose_e_per_a2(optics: TemOptics) -> float:
    """Areal dose inside the illuminated disc, D = I t / (e pi r^2), e/A^2."""
    _positive(optics.current_a, "current_a", allow_zero=True)
    _positive(optics.exposure_s, "exposure_s", allow_zero=True)
    _positive(optics.beam_radius_m, "beam_radius_m")
    r_a = optics.beam_radius_m * 1e10
    return optics.current_a * optics.exposure_s / (ELEMENTARY_CHARGE_C * math.pi * r_a * r_a)


def tem_electrons_per_pixel(optics: TemOptics, grid: Grid) -> float:
    """Incident electrons on one pixel at the disc's centre: D * pixel area."""
    return tem_dose_e_per_a2(optics) * grid.pixel_area_a2


def probe_sigma_px(optics: StemOptics, grid: Grid) -> float:
    """The probe's Gaussian blur in pixels of this grid (``probe_sigma_m / pixel_m``)."""
    if not (optics.probe_sigma_m >= 0.0 and math.isfinite(optics.probe_sigma_m)):
        raise ValueError(f"probe_sigma_m must be finite and >= 0, got {optics.probe_sigma_m!r}")
    return optics.probe_sigma_m / grid.pixel_m


def _positive(value: float, name: str, *, allow_zero: bool = False) -> None:
    ok = value >= 0.0 if allow_zero else value > 0.0
    if not (ok and math.isfinite(value)):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")


def _compact(material: MaterialMap) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The map's compact objects (phase -> (coverage, amount)), or none."""
    compact = getattr(material, "compact", None)
    if not compact:
        return {}
    out = {}
    for key, (cov, amt) in compact.items():
        if key not in material.amounts:
            raise KeyError(f"compact phase {key!r} is not in the map's amounts")
        cov = np.asarray(cov, dtype=np.float32)
        amt = np.asarray(amt, dtype=np.float32)
        if cov.shape != material.grid.shape or amt.shape != material.grid.shape:
            raise ValueError(f"compact {key!r} must have the grid's shape {material.grid.shape}")
        out[key] = (cov, amt)
    return out


#: Footprint entries covering less of a pixel than this stay in the background.
_MIN_FOOTPRINT = 1e-6


class _Footprint(NamedTuple):
    """A footprint as imaging uses it: its kept entries (see ``_footprints``)."""

    pixels: np.ndarray
    coverage: np.ndarray
    amounts: dict[str, np.ndarray]
    bragg: Any
    crystal: Any


def _footprints(material: MaterialMap) -> list[_Footprint]:
    """The map's footprints, entries under ``_MIN_FOOTPRINT`` dropped (their amounts stay
    in the background), each with its optional ``bragg`` (procedural contours) and
    ``crystal`` (a :class:`~.contours.CrystalPatch`: computed contours) on the same
    entries."""
    fps = getattr(material, "footprints", None)
    if not fps:
        return []
    n = material.grid.nx * material.grid.ny
    out = []
    for fp in fps:
        pix = np.asarray(fp.pixels, dtype=np.int64)
        cov = np.asarray(fp.coverage, dtype=np.float32)
        if pix.shape != cov.shape or (pix.size and (pix.min() < 0 or pix.max() >= n)):
            raise ValueError("a footprint's pixels and coverage must match and lie in the view")
        keep = cov > _MIN_FOOTPRINT
        amounts = {}
        for key, a in fp.amounts.items():
            if key not in material.amounts:
                raise KeyError(f"footprint phase {key!r} is not in the map's amounts")
            a = np.asarray(a, dtype=np.float32)
            if a.shape != pix.shape:
                raise ValueError(f"footprint amounts of {key!r} must match its pixels")
            amounts[key] = a[keep]
        bragg = getattr(fp, "bragg", None)
        if bragg is not None:
            open_share = float(bragg[2]) if len(bragg) > 2 else 0.0
            bragg = (np.asarray(bragg[0], dtype=np.float32)[keep], float(bragg[1]), open_share)
        crystal = getattr(fp, "crystal", None)
        if crystal is not None:
            if len(crystal) != pix.size:
                raise ValueError("a footprint's crystal patch must match its pixels")
            crystal = crystal if bool(np.all(keep)) else crystal.take(np.flatnonzero(keep))
        if np.any(keep):
            out.append(
                _Footprint(
                    pix[keep], np.minimum(cov[keep], np.float32(1.0)), amounts, bragg, crystal
                )
            )
    return out


class _Crystals:
    """Computed bend contours in one imaging call (``contours``): ``prepare`` the
    footprints' crystal patches (one diffraction call per crystal), then ``apply`` each
    result to its footprint's signal."""

    def prepare(self, patches: list[Any]) -> list[Any]:
        raise NotImplementedError

    def apply(
        self,
        result: Any,
        sub: Mapping[str, np.ndarray],
        opaque: np.ndarray | None,
        inside: dict[str, np.ndarray],
    ) -> None:
        raise NotImplementedError


class _TemCrystals(_Crystals):
    """TEM: the footprint's transmitted signal times the contour factor, bounded at the
    open level (a crystal cannot transmit more than reaches it)."""

    def __init__(self, optics: TemOptics) -> None:
        self.optics = optics

    def prepare(self, patches: list[Any]) -> list[Any]:
        return contours.tem_factors(patches, self.optics)

    def apply(
        self,
        result: Any,
        sub: Mapping[str, np.ndarray],
        opaque: np.ndarray | None,
        inside: dict[str, np.ndarray],
    ) -> None:
        clear = np.float32(1.0) if opaque is None else np.float32(1.0) - opaque
        for arr in inside.values():
            arr *= result
            np.minimum(arr, clear, out=arr)


class _StemCrystals(_Crystals):
    """STEM: each channel gains clear e^-M delta_d (only the unscattered beam
    Bragg-diffracts; ``diffraction`` integration note 2)."""

    def __init__(self, optics: StemOptics, table: phasetable.StemTable) -> None:
        self.optics = optics
        self.table = table

    def prepare(self, patches: list[Any]) -> list[Any]:
        return contours.stem_deltas(patches, self.optics)

    def apply(
        self,
        result: Any,
        sub: Mapping[str, np.ndarray],
        opaque: np.ndarray | None,
        inside: dict[str, np.ndarray],
    ) -> None:
        m = None
        for key, a in sub.items():
            term = np.asarray(a, np.float32) * np.float32(self.table.mu[key])
            m = term if m is None else m + term
        coherent = np.ones(1, np.float32) if m is None else np.exp(-np.maximum(m, 0.0))
        if opaque is not None:
            coherent = coherent * (np.float32(1.0) - opaque)
        for name, delta in result.items():
            if name in inside:
                inside[name] += coherent * delta
                np.maximum(inside[name], np.float32(0.0), out=inside[name])


def _with_compact(
    material: MaterialMap,
    signal: Callable[[Mapping[str, np.ndarray], np.ndarray | None], Any],
    bragg_loss: Callable[[float], float] | None = None,
    crystals: _Crystals | None = None,
) -> Any:
    """``signal(amounts, opaque)`` of the map, compact objects and footprints mixed in.

    ``signal`` returns one array or a dict of arrays (channels) of the map's
    shape; each is replaced, on the pixels a compact object touches, by (1 - c)
    S(bg) + c S(bg + amount / c), summed over the compact phases (footprints of
    different phases are taken as disjoint), and on a footprint's pixels it gains
    c (S(bg + amounts / c) - S(bg)). ``bragg_loss(d)`` (TEM): True when a crystal
    of spacing d diffracts out of the acceptance (all of a footprint's Bragg share
    leaves the image), False when the acceptance passes it (its open share leaves).
    ``crystals``: the computed bend contours of footprints that carry a crystal patch
    (``_TemCrystals`` / ``_StemCrystals``), applied to S(bg + amounts / c).
    """
    compact = _compact(material)
    fps = _footprints(material)
    if not compact and not fps:
        return signal(material.amounts, material.opaque)
    bg = dict(material.amounts)
    for key, (_, amt) in compact.items():
        bg[key] = np.maximum(bg[key] - amt, np.float32(0.0))
    for fp in fps:
        for key, a in fp.amounts.items():
            if bg[key] is material.amounts[key]:
                bg[key] = np.array(bg[key], dtype=np.float32, copy=True)
            bg[key].reshape(-1)[fp.pixels] -= a  # a footprint's pixels are unique
    if fps:
        for key in {k for fp in fps for k in fp.amounts}:
            np.maximum(bg[key], np.float32(0.0), out=bg[key])
    out = signal(bg, material.opaque)
    arrays = out if isinstance(out, dict) else {"": out}
    opaque = None if material.opaque is None else np.asarray(material.opaque, np.float32).ravel()
    results: list[Any] = [None] * len(fps)
    if crystals is not None and any(fp.crystal is not None for fp in fps):
        results = crystals.prepare([fp.crystal for fp in fps])
    deltas = []
    for (pix, cov, amounts, bragg, _), result in zip(fps, results, strict=True):
        sub = {k: np.asarray(a, np.float32).ravel()[pix] for k, a in bg.items()}
        for key, a in amounts.items():
            sub[key] = sub[key] + a / cov
        op_sub = None if opaque is None else opaque[pix]
        inside = signal(sub, op_sub)
        inside = inside if isinstance(inside, dict) else {"": inside}
        if bragg is not None and bragg_loss is not None:
            share = 1.0 if bragg_loss(bragg[1]) else bragg[2]
            if share > 0.0:
                keep = np.float32(1.0) - np.clip(bragg[0], 0.0, 1.0) * np.float32(share)
                inside = {name: arr * keep for name, arr in inside.items()}
        if result is not None and crystals is not None:
            crystals.apply(result, sub, op_sub, inside)
        deltas.append(
            (pix, {name: cov * (inside[name] - arr.reshape(-1)[pix]) for name, arr in arrays.items()})
        )
    for key, (cov, amt) in compact.items():
        idx = np.flatnonzero(cov.ravel() > 0.0)
        if idx.size == 0:
            continue
        c = np.minimum(cov.ravel()[idx], np.float32(1.0))
        sub = {k: np.asarray(a, np.float32).ravel()[idx] for k, a in bg.items()}
        sub[key] = sub[key] + amt.ravel()[idx] / c
        inside = signal(sub, None if opaque is None else opaque[idx])
        inside = inside if isinstance(inside, dict) else {"": inside}
        for name, arr in arrays.items():
            flat = arr.reshape(-1)
            flat[idx] += c * (inside[name] - flat[idx])
    for pix, delta in deltas:
        for name, arr in arrays.items():
            flat = arr.reshape(-1)
            flat[pix] = np.maximum(flat[pix] + delta[name], 0.0)  # rounding where it is ~0
    return out


class _SubMap(NamedTuple):
    """A map restricted to some pixels, as one row (duck-typed as a CompactMaterialMap)."""

    grid: Grid
    amounts: dict[str, np.ndarray]
    opaque: np.ndarray | None
    compact: dict[str, tuple[np.ndarray, np.ndarray]]
    footprints: list[Any]


class _Fp(NamedTuple):
    pixels: np.ndarray
    coverage: np.ndarray
    amounts: dict[str, np.ndarray]
    bragg: Any = None
    crystal: Any = None


def _sub_map(
    material: MaterialMap,
    pixels: np.ndarray,
    minus: Mapping[str, np.ndarray] | None = None,
    drop: frozenset[int] = frozenset(),
    unpatch: np.ndarray | None = None,
) -> _SubMap:
    """The map on ``pixels`` (flat indices, which may repeat) as a 1 x m map: its amounts
    there less ``minus`` (phase -> (m,) amounts) and less the dropped footprints' amounts
    (indices into the map's footprints); the other footprints and the compact objects
    follow their pixels to every entry that holds them. ``unpatch`` (m,): per entry a
    crystal patch key whose patch is left off there (the footprint kept, without
    contours)."""
    pix = np.asarray(pixels, dtype=np.int64).ravel()
    m = pix.size
    amounts = {
        k: np.asarray(a, dtype=np.float32).reshape(-1)[pix].copy()
        for k, a in material.amounts.items()
    }
    for k, v in (minus or {}).items():
        if k in amounts:
            amounts[k] -= np.asarray(v, dtype=np.float32)
    opaque = None
    if material.opaque is not None:
        opaque = np.asarray(material.opaque, dtype=np.float32).reshape(-1)[pix][None, :]
    order = np.argsort(pix, kind="stable")
    sp = pix[order]

    def remap(fpp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.searchsorted(sp, fpp, side="left")
        cnt = np.searchsorted(sp, fpp, side="right") - lo
        rep = np.repeat(np.arange(fpp.size), cnt)
        off = np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return rep, order[lo[rep] + off]

    fps = []
    for i, fp in enumerate(getattr(material, "footprints", None) or []):
        rep, pos = remap(np.asarray(fp.pixels, dtype=np.int64))
        if pos.size == 0:
            continue
        if i in drop:
            for k, a in fp.amounts.items():
                amounts[k][pos] -= np.asarray(a, dtype=np.float32)[rep]
            continue
        bragg = getattr(fp, "bragg", None)
        if bragg is not None:
            bragg = (np.asarray(bragg[0])[rep], *bragg[1:])
        crystal = getattr(fp, "crystal", None)
        cov = np.asarray(fp.coverage)[rep]
        amts = {k: np.asarray(a)[rep] for k, a in fp.amounts.items()}
        if crystal is not None and unpatch is not None:
            plain = np.asarray(unpatch)[pos] == int(crystal.key)
            if plain.any():
                sel = np.flatnonzero(plain)
                fps.append(
                    _Fp(pos[sel], cov[sel], {k: a[sel] for k, a in amts.items()},
                        None if bragg is None else (bragg[0][sel], *bragg[1:]), None)
                )  # fmt: skip
                keep = np.flatnonzero(~plain)
                if keep.size == 0:
                    continue
                rep, pos, cov = rep[keep], pos[keep], cov[keep]
                amts = {k: a[keep] for k, a in amts.items()}
                if bragg is not None:
                    bragg = (bragg[0][keep], *bragg[1:])
        if crystal is not None:
            crystal = crystal.take(rep)
        fps.append(_Fp(pos, cov, amts, bragg, crystal))
    compact = {
        k: (np.asarray(c).reshape(-1)[pix][None, :], np.asarray(a).reshape(-1)[pix][None, :])
        for k, (c, a) in (getattr(material, "compact", None) or {}).items()
    }
    for k in amounts:
        amounts[k] = np.maximum(amounts[k], np.float32(0.0))[None, :]
    grid = Grid(max(m, 1), 1, material.grid.pixel_m)
    return _SubMap(grid, amounts, opaque, compact, fps)


def _disc_kernel(radius_px: float) -> np.ndarray:
    """A disc of radius ``radius_px``, each cell weighted by its (approximate) area inside
    the rim, normalised to sum 1."""
    k = math.ceil(radius_px) + 1
    y, x = np.mgrid[-k : k + 1, -k : k + 1]
    ker = np.clip(radius_px + 0.5 - np.hypot(x, y), 0.0, 1.0)
    return ker / ker.sum()


def disc_blur_add(
    out: np.ndarray, grid: Grid, pixels: np.ndarray, values: np.ndarray, radius_px: float
) -> None:
    """Add ``values`` at ``pixels`` (flat) to ``out`` (flat, the grid's pixels), spread
    over a disc of ``radius_px`` (a defocused probe): FFT convolution over the pixels'
    box grown by the disc, mirrored where the box meets the view's edge. Below half a
    pixel the values are added as they are."""
    _disc_blur_add_many([out], grid, pixels, np.asarray(values)[None, :], radius_px)


def _disc_blur_add_many(
    outs: list[np.ndarray], grid: Grid, pixels: np.ndarray, values: np.ndarray, radius_px: float
) -> None:
    """``disc_blur_add`` of several channels at once: ``values`` (C, m), one ``outs`` each
    (one kernel transform for all of them)."""
    pix = np.asarray(pixels, dtype=np.int64)
    vals = np.asarray(values, dtype=np.float64)
    if pix.size == 0:
        return
    if radius_px < 0.5:
        for out, v in zip(outs, vals, strict=True):
            np.add.at(out, pix, v.astype(out.dtype))
        return
    k = math.ceil(radius_px) + 1
    rows, cols = np.divmod(pix, grid.nx)
    i0, i1 = max(int(rows.min()) - k, 0), min(int(rows.max()) + k + 1, grid.ny)
    j0, j1 = max(int(cols.min()) - k, 0), min(int(cols.max()) + k + 1, grid.nx)
    h, w = i1 - i0, j1 - j0
    img = np.zeros((len(outs), h, w))
    for c, v in enumerate(vals):
        np.add.at(img[c], (rows - i0, cols - j0), v)
    # a wide disc is a low-pass: blur block sums of f x f pixels with a disc of radius / f,
    # then interpolate back (the blurred field is smooth on that scale; sums are kept)
    f = max(1, int(radius_px // _DISC_COARSE_PX))
    if f > 1:
        hc, wc = -(-h // f), -(-w // f)
        img = np.pad(img, ((0, 0), (0, hc * f - h), (0, wc * f - w)), mode="symmetric")
        img = img.reshape(len(outs), hc, f, wc, f).sum(axis=(2, 4))
    ker = _disc_kernel(radius_px / f)
    kc = ker.shape[0] // 2
    pad = np.pad(img, ((0, 0), (kc, kc), (kc, kc)), mode="symmetric")
    shape = (pad.shape[1] + 2 * kc, pad.shape[2] + 2 * kc)
    full = np.fft.irfft2(np.fft.rfft2(pad, shape) * np.fft.rfft2(ker, shape), shape)
    blurred = full[:, 2 * kc : 2 * kc + img.shape[1], 2 * kc : 2 * kc + img.shape[2]]
    if f > 1:
        blurred = _upsample(blurred, f, h, w) / (f * f)
    for out, b in zip(outs, blurred, strict=True):
        view = out.reshape(grid.ny, grid.nx)
        view[i0:i1, j0:j1] += b.astype(out.dtype)


#: A defocus disc wider than this (pixels) is blurred on blocks of radius / this pixels.
_DISC_COARSE_PX = 12


def _upsample(a: np.ndarray, f: int, h: int, w: int) -> np.ndarray:
    """Bilinear values at the centres of an h x w grid of pixels f times finer than the
    (C, hc, wc) blocks of ``a`` (clamped at the edges)."""

    def axis(n: int, nc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = (np.arange(n) + 0.5) / f - 0.5
        y0 = np.clip(np.floor(y), 0, nc - 1).astype(np.int64)
        y1 = np.minimum(y0 + 1, nc - 1)
        t = np.clip(y - y0, 0.0, 1.0)
        return y0, y1, t

    r0, r1, tr = axis(h, a.shape[1])
    c0, c1, tc = axis(w, a.shape[2])
    rows = a[:, r0] * (1.0 - tr)[None, :, None] + a[:, r1] * tr[None, :, None]
    return rows[:, :, c0] * (1.0 - tc) + rows[:, :, c1] * tc


def _defocus_layers(
    material: MaterialMap,
    signal: Callable[[Mapping[str, np.ndarray], np.ndarray | None], Any],
    out: dict[str, np.ndarray],
    alpha_rad: float,
    crystals: _Crystals | None = None,
) -> None:
    """Spread the signal each out-of-focus layer adds over its probe disc (STEM)."""
    for layer in getattr(material, "layers", None) or []:
        radius_px = alpha_rad * abs(layer.dz_m) / material.grid.pixel_m
        pix = np.asarray(layer.pixels, dtype=np.int64)
        if radius_px < 0.5 or pix.size == 0:
            continue
        sub = _sub_map(material, pix, layer.amounts, frozenset(layer.footprints))
        without = _with_compact(sub, signal, None, crystals)  # type: ignore[arg-type]
        flats, deltas = [], []
        for name, arr in out.items():
            flat = arr.reshape(-1)
            w = without[name].reshape(-1)
            deltas.append(flat[pix].astype(np.float64) - w)
            flat[pix] = w
            flats.append(flat)
        _disc_blur_add_many(flats, material.grid, pix, np.array(deltas), radius_px)
        for flat in flats:
            np.maximum(flat, 0.0, out=flat)  # rounding where it is ~0


def instance_contrast(
    material: MaterialMap,
    optics: StemOptics | TemOptics,
    instances: Iterable[Any],
    efficiency: Efficiency = None,
    *,
    phases: Iterable[str] | None = None,
    expected: np.ndarray | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """The expected electrons each instance with ``own`` material adds on its pixels.

    Per instance id, per channel (the STEM detectors, or ``"BF"`` in TEM), an array
    aligned with ``instance.pixels``: S(map) - S(map less ``instance.own``), as
    ``stem_expected`` (before the probe blur) or ``tem_expected`` (before the PSF)
    would give them. In STEM an instance with ``attrs["dz_um"]`` lies on a
    defocused layer: its contrast is spread by that probe disc and read back on
    its pixels. All instances are evaluated in one restricted map (two signal
    evaluations over their pixels, whatever the view's size). In TEM an instance
    whose id keys crystal patches of the map owns their contours too (module
    docstring): ``_own_crystal_contrast``, which reads S(map) from ``expected`` (the
    view's ``tem_expected``) when given.
    """
    todo = [i for i in instances if getattr(i, "own", None) and np.size(i.pixels)]
    if not todo:
        return {}
    out_crystal: dict[int, dict[str, np.ndarray]] = {}
    if isinstance(optics, TemOptics):
        fps = getattr(material, "footprints", None) or []
        keyed = {int(c.key) for fp in fps if (c := getattr(fp, "crystal", None)) is not None}
        owners = [i for i in todo if int(i.id) in keyed]
        if owners:
            todo = [i for i in todo if int(i.id) not in keyed]
            out_crystal = _own_crystal_contrast(material, optics, owners, phases, expected)
            if not todo:
                return out_crystal
    keys = _phase_keys(material, phases)
    pix = np.concatenate([np.asarray(i.pixels, dtype=np.int64) for i in todo])
    minus: dict[str, np.ndarray] = {}
    start = 0
    for inst in todo:
        n = inst.pixels.size
        for k, v in inst.own.items():
            if k not in minus:
                minus[k] = np.zeros(pix.size, dtype=np.float32)
            minus[k][start : start + n] = np.asarray(v, dtype=np.float32)
        start += n
    with_ = _sub_map(material, pix)
    without = _sub_map(material, pix, minus)
    if isinstance(optics, StemOptics):
        table = phasetable.stem_table(
            keys, optics.ht_v, optics.alpha_rad, optics.detectors, optics.cl_scale,
            optics.descan_offset_rad,
        )  # fmt: skip

        def sig(amounts: Mapping[str, np.ndarray], opaque: np.ndarray | None) -> Any:
            return phasetable.stem_signal(table, amounts, opaque)

        # STEM bend deltas add the same to both maps but for e^-M: second order, left out
        a, b = _with_compact(with_, sig), _with_compact(without, sig)  # type: ignore[arg-type]
        n0 = stem_electrons_per_pixel(optics)
        delta = {
            d.name: (a[d.name] - b[d.name]).ravel().astype(np.float64)
            * n0 * _efficiency(efficiency, d.name)
            for d in optics.detectors
        }  # fmt: skip
    else:
        table_t = phasetable.tem_table(keys, optics.ht_v, optics.acceptance_rad)
        wavelength_m = scattering.wavelength_a(optics.ht_v) * 1e-10

        def sig_t(amounts: Mapping[str, np.ndarray], opaque: np.ndarray | None) -> Any:
            return phasetable.tem_signal(table_t, amounts, opaque)

        def bragg_loss(d_m: float) -> bool:
            return wavelength_m / d_m > optics.acceptance_rad

        hook_t = _TemCrystals(optics)
        a = _with_compact(with_, sig_t, bragg_loss, hook_t)  # type: ignore[arg-type]
        b = _with_compact(without, sig_t, bragg_loss, hook_t)  # type: ignore[arg-type]
        lit = illumination_profile(material.grid, optics).ravel()[pix]
        n_px = tem_electrons_per_pixel(optics, material.grid)
        delta = {"BF": (a - b).ravel().astype(np.float64) * lit * n_px}
    out: dict[int, dict[str, np.ndarray]] = {}
    start = 0
    npix = material.grid.nx * material.grid.ny
    for inst in todo:
        n = inst.pixels.size
        part = {name: v[start : start + n] for name, v in delta.items()}
        dz = float(inst.attrs.get("dz_um", 0.0) or 0.0) * 1e-6
        if isinstance(optics, StemOptics) and dz > 0.0:
            radius_px = optics.alpha_rad * dz / material.grid.pixel_m
            if radius_px >= 0.5:
                names = list(part)
                tmps = [np.zeros(npix) for _ in names]
                _disc_blur_add_many(
                    tmps, material.grid, inst.pixels, np.array([part[n] for n in names]), radius_px
                )
                part = {n: t[inst.pixels] for n, t in zip(names, tmps, strict=True)}
        out[int(inst.id)] = part
        start += n
    out.update(out_crystal)
    return out


def _own_crystal_contrast(
    material: MaterialMap,
    optics: TemOptics,
    owners: list[Any],
    phases: Iterable[str] | None,
    expected: np.ndarray | None,
) -> dict[int, dict[str, np.ndarray]]:
    """TEM contrast of instances that own crystal patches (a grain, a twin): S(map) -
    S(map less ``own``, its own patches imaged without contours), per instance pixel.
    S(map) is the view's ``expected`` when given (one evaluation fewer, and the
    contours as the view computed them), else the restricted map's."""
    keys = _phase_keys(material, phases)
    pix = np.concatenate([np.asarray(i.pixels, dtype=np.int64) for i in owners])
    owner = np.concatenate([np.full(i.pixels.size, int(i.id), np.int64) for i in owners])
    minus: dict[str, np.ndarray] = {}
    start = 0
    for inst in owners:
        n = inst.pixels.size
        for k, v in inst.own.items():
            if k not in minus:
                minus[k] = np.zeros(pix.size, dtype=np.float32)
            minus[k][start : start + n] = np.asarray(v, dtype=np.float32)
        start += n
    table_t = phasetable.tem_table(keys, optics.ht_v, optics.acceptance_rad)
    wavelength_m = scattering.wavelength_a(optics.ht_v) * 1e-10

    def sig_t(amounts: Mapping[str, np.ndarray], opaque: np.ndarray | None) -> Any:
        return phasetable.tem_signal(table_t, amounts, opaque)

    def bragg_loss(d_m: float) -> bool:
        return wavelength_m / d_m > optics.acceptance_rad

    scale = illumination_profile(material.grid, optics).ravel()[pix].astype(np.float64)
    scale *= tem_electrons_per_pixel(optics, material.grid)
    without = _sub_map(material, pix, minus, unpatch=owner)
    b = _with_compact(without, sig_t, bragg_loss, _TemCrystals(optics))  # type: ignore[arg-type]
    b_e = np.asarray(b, dtype=np.float64).ravel() * scale
    if expected is not None:
        a_e = np.asarray(expected, dtype=np.float64).ravel()[pix]
    else:
        a = _with_compact(_sub_map(material, pix), sig_t, bragg_loss, _TemCrystals(optics))  # type: ignore[arg-type]
        a_e = np.asarray(a, dtype=np.float64).ravel() * scale
    delta = a_e - b_e
    out: dict[int, dict[str, np.ndarray]] = {}
    start = 0
    for inst in owners:
        n = inst.pixels.size
        out[int(inst.id)] = {"BF": delta[start : start + n]}
        start += n
    return out


def _phase_keys(material: MaterialMap, phases: Iterable[str] | None) -> tuple[str, ...]:
    if phases is None:
        return tuple(sorted(material.amounts))
    keys = tuple(sorted(set(phases)))
    missing = [k for k in material.amounts if k not in keys]
    if missing:
        raise KeyError(f"material holds phases outside the table's set: {missing}")
    return keys


def _efficiency(efficiency: Efficiency, channel: str) -> float:
    if efficiency is None:
        return 1.0
    if isinstance(efficiency, Mapping):
        value = float(efficiency.get(channel, 1.0))
    else:
        value = float(efficiency)
    _positive(value, f"efficiency of {channel!r}", allow_zero=True)
    return value


def stem_expected(
    material: MaterialMap,
    optics: StemOptics,
    efficiency: Efficiency = None,
    *,
    phases: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Expected DETECTED electrons per pixel on every detector, before the probe blur.

    N0 * efficiency * s_d, with s_d the fraction of incident electrons that reach
    detector d (``phasetable.stem_signal``). Channels come in the order of
    ``optics.detectors``.
    """
    keys = _phase_keys(material, phases)
    table = phasetable.stem_table(
        keys,
        optics.ht_v,
        optics.alpha_rad,
        optics.detectors,
        optics.cl_scale,
        optics.descan_offset_rad,
    )
    def sig(amounts: Mapping[str, np.ndarray], opaque: np.ndarray | None) -> Any:
        return phasetable.stem_signal(table, amounts, opaque)

    hook = _StemCrystals(optics, table)
    signal = _with_compact(material, sig, None, hook)
    _defocus_layers(material, sig, signal, optics.alpha_rad, hook)
    n0 = stem_electrons_per_pixel(optics)
    out: dict[str, np.ndarray] = {}
    for det in optics.detectors:
        s = signal[det.name]
        s *= np.float32(n0 * _efficiency(efficiency, det.name))
        out[det.name] = s
    return out


def illumination_profile(grid: Grid, optics: TemOptics) -> np.ndarray:
    """Share of the disc's plateau dose each pixel receives, float32 0..1.

    A linear ramp across the disc's edge (module docstring): 1 inside r - w/2,
    0 outside r + w/2. A view entirely inside or outside the disc costs nothing.
    """
    _positive(optics.beam_radius_m, "beam_radius_m")
    if not (optics.beam_edge_frac >= 0.0 and math.isfinite(optics.beam_edge_frac)):
        raise ValueError(f"beam_edge_frac must be finite and >= 0, got {optics.beam_edge_frac!r}")
    r = optics.beam_radius_m
    w = math.hypot(optics.beam_edge_frac * r, grid.pixel_m)
    cx, cy = (float(v) for v in optics.beam_center_m)
    # the view's corners bound its distances from the disc's centre
    xc, yc = grid.pixel_to_world(
        np.array([0.0, grid.nx, 0.0, grid.nx]), np.array([0.0, 0.0, grid.ny, grid.ny])
    )
    far = float(np.hypot(xc - cx, yc - cy).max())
    if far <= r - w / 2.0:
        return np.ones(grid.shape, dtype=np.float32)
    x0, y0, x1, y1 = grid.world_bounds()
    near_x = min(max(cx, x0), x1)
    near_y = min(max(cy, y0), y1)
    if math.hypot(near_x - cx, near_y - cy) >= r + w / 2.0:
        return np.zeros(grid.shape, dtype=np.float32)
    cols = np.arange(grid.nx, dtype=np.float64) + 0.5
    rows = np.arange(grid.ny, dtype=np.float64)[:, None] + 0.5
    x, y = grid.pixel_to_world(cols[None, :], rows)
    rho = np.hypot(x - cx, y - cy)
    prof = (r - rho) / w + 0.5
    np.clip(prof, 0.0, 1.0, out=prof)
    return prof.astype(np.float32)


def tem_expected(
    material: MaterialMap, optics: TemOptics, *, phases: Iterable[str] | None = None
) -> np.ndarray:
    """Expected electrons per pixel arriving at the camera, before its PSF.

    D * pixel area * illumination profile * the fraction inside the contrast
    acceptance (``phasetable.tem_signal``).
    """
    keys = _phase_keys(material, phases)
    table = phasetable.tem_table(keys, optics.ht_v, optics.acceptance_rad)
    profile = illumination_profile(material.grid, optics)
    wavelength_m = scattering.wavelength_a(optics.ht_v) * 1e-10

    def bragg_loss(d_m: float) -> bool:
        return wavelength_m / d_m > optics.acceptance_rad

    out = _with_compact(
        material,
        lambda amounts, opaque: phasetable.tem_signal(table, amounts, opaque),
        bragg_loss,
        _TemCrystals(optics),
    )
    out *= profile
    out *= np.float32(tem_electrons_per_pixel(optics, material.grid))
    return out


__all__ = [
    "ELEMENTARY_CHARGE_C",
    "disc_blur_add",
    "illumination_profile",
    "instance_contrast",
    "probe_sigma_px",
    "stem_dose_e_per_a2",
    "stem_electrons_per_pixel",
    "stem_expected",
    "tem_dose_e_per_a2",
    "tem_electrons_per_pixel",
    "tem_expected",
]
