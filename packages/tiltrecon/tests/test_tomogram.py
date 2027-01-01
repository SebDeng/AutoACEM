import numpy as np
import pytest

from tiltrecon import NoResult, onto_positions, sim, sirt, tomogram
from tiltrecon.arrays import components, filled, grown, shifted, shrunk, smooth

OPTIONS = {"blur_a": 4.0, "iters": 60, "rounds": 1}


def likeness(vol, truth):
    pad = (len(vol) - len(truth)) // 2
    return float(np.corrcoef(vol.ravel(), np.pad(truth, pad).ravel())[0, 1])


@pytest.fixture(scope="module")
def series():
    return sim.series(40)


def test_the_axis_and_the_volume_come_back():
    series = sim.series(32)
    vol, rec = tomogram(series.shapes, series.details, series.tilts_deg, 1.0, **OPTIONS)
    assert rec["axis_deg"] == pytest.approx(series.axis_deg, abs=3.0)
    assert likeness(vol, series.volume) > 0.9
    assert rec["scale"] == pytest.approx(0.05 / 40, rel=0.6)
    assert rec["mismatch"] < 0.03
    assert max(miss for _, miss in rec["axis_curve"]) > 3 * rec["mismatch"]
    assert rec["missing_wedge_deg"] == 40.0


def test_the_mismatch_does_not_know_the_hand(series):
    """Failure mode: the axis turned by 180 deg gives the mirror image, and fits just as well."""
    runs = [tomogram(series.shapes, series.details, series.tilts_deg, 1.0, axis_deg=a, **OPTIONS)
            for a in (17.0, 197.0)]
    (right, one), (wrong, two) = runs
    assert two["mismatch"] == pytest.approx(one["mismatch"], rel=1e-3)
    assert np.allclose(wrong, right[::-1, ::-1, ::-1], atol=1e-3 * right.max())
    assert likeness(right, series.volume) > likeness(wrong, series.volume) + 0.005


def test_a_tilt_without_a_particle_is_left_out_and_named(series):
    shapes = [*series.shapes[:5], np.full((40, 40), 300.0)]
    details = [*series.details[:5], np.zeros((40, 40))]
    _, rec = tomogram(shapes, details, [*series.tilts_deg[:5], 80.0], 1.0, axis_deg=17.0,
                      blur_a=4.0, iters=5, rounds=0)
    assert len(rec["tilts"]) == 5
    assert [t["deg"] for t in rec["left_out"]] == [80.0]


def test_no_scale_is_made_up_when_the_channels_disagree(series):
    noise = list(np.random.default_rng(0).normal(size=(15, 40, 40)))
    with pytest.raises(NoResult, match="no scale"):
        tomogram(series.shapes, noise, series.tilts_deg, 1.0, axis_deg=17.0, iters=1)


def test_the_shape_alone_is_enough(series):
    vol, rec = tomogram(series.shapes, [None] * 15, series.tilts_deg, 1.0, axis_deg=17.0,
                        channel="shape", iters=40, rounds=1)
    assert likeness(vol, series.volume) > 0.9
    assert rec["tilts"][0]["slow_parts_corr"] is None


def test_back_projection_is_the_transpose_of_projection():
    rng = np.random.default_rng(0)
    pr = sirt.projector(20, [-50.0, 0.0, 33.0])
    f = rng.random((3, len(pr.inside))).astype(np.float32)
    p = rng.random((3, 3, 20)).astype(np.float32)
    assert (sirt._forward(pr, f) * p).sum() == pytest.approx(
        (f * sirt._backward(pr, p)).sum(), rel=1e-5)
    assert sirt._forward(pr, f).sum() == pytest.approx(3 * f.sum(), rel=1e-5)


def test_a_scan_picture_lands_on_its_positions():
    m, t = np.array([[2.0, 0.3], [-0.3, 2.0]]), np.array([6.0, 12.0])
    at = np.indices((16, 16)).reshape(2, -1).T
    scan = smooth((np.indices((16, 16)) == np.array([9, 5])[:, None, None]).all(axis=0), 1.5)
    img, rms = onto_positions(scan, at @ m.T + t, (48, 48))
    peak = np.unravel_index(np.argmax(img), img.shape)
    assert rms < 1e-9
    assert np.abs(np.array(peak) - (m @ [9, 5] + t)).max() <= 1.0


def test_the_picture_operations():
    mask = np.zeros((9, 9), bool)
    mask[1:6, 1:6] = True
    mask[3, 3] = mask[1, 1] = False
    mask[8, 8] = True
    assert components(mask).max() > 0
    assert len(np.unique(components(mask))) == 3
    assert filled(mask)[3, 3] and not filled(mask)[1, 1]
    assert grown(mask, 1)[7, 8] and not shrunk(mask, 1)[2, 3]
    assert not shrunk(np.ones((5, 5), bool), 1)[0].any()
    a = np.arange(12.0).reshape(3, 4)
    assert np.allclose(shifted(a, (0, 1.5))[:, 2:], a[:, 1:3] - 0.5)
    assert smooth(np.ones((5, 40)), 3.0) == pytest.approx(1.0)
