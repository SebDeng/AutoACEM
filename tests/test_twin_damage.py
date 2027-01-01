"""Damage at dose (DESIGN §3.38): knock-on from physics for graphene and
MoS2, a beam-sensitive crystal's loss at its critical dose, and both in the twin's scene worlds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters import twin_damage as D
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import ScanSettings, StagePosition

BARN = 1e-28


def _sigma_b(phase: str, kv: float) -> float:
    return D.KNOCK_ON[phase].cross_section_m2(kv * 1e3) / BARN


def test_graphene_is_safe_at_80_kv_and_knocked_out_above_it() -> None:
    # Meyer et al. (2012): the lattice is undisturbed at 80 keV and damage starts a few keV
    # above; the static formula alone would put the onset near 110 keV.
    assert _sigma_b("graphene", 80) < 1e-6
    assert _sigma_b("graphene", 100) > 0.05
    static_100 = float(D.mckinley_feshbach_m2(100e3, 6, D.max_transfer_ev(100e3, 12.011), 21.14))
    assert static_100 == 0.0
    assert 5.0 < _sigma_b("graphene", 300) < 40.0
    assert _sigma_b("graphene", 200) < _sigma_b("graphene", 300)


def test_mos2_sulfur_matches_what_was_measured() -> None:
    # 5-12 barn at 20-80 kV (electronic excitation; Kretschmer et al. 2020), flat from 55 to 80 kV
    # and rising above (Speckmann et al., arXiv:2302.10529), about 10^2 barn at 200 kV.
    low = [_sigma_b("MoS2", kv) for kv in (55, 60, 70, 80)]
    assert all(3.0 < s < 15.0 for s in low) and max(low) / min(low) < 2.0
    assert _sigma_b("MoS2", 90) > 1.5 * _sigma_b("MoS2", 80)
    assert 50.0 < _sigma_b("MoS2", 200) < 300.0
    # the ground state alone gives nothing below its threshold's beam energy
    assert float(D.mckinley_feshbach_m2(80e3, 16, D.max_transfer_ev(80e3, 32.06), 6.8)) == 0.0


def test_a_dose_takes_its_share_and_no_more() -> None:
    sigma_a2 = D.KNOCK_ON["MoS2"].cross_section_m2(300e3) * 1e20
    lost = D.lost_share("MoS2", np.array([0.0, 1.0 / sigma_a2, 1e12]), 300e3)
    assert lost[0] == 0.0 and lost[1] == pytest.approx(0.5 * (1.0 - math.exp(-1.0)))
    assert lost[2] == pytest.approx(0.5)  # only the bottom sulfur of each site
    assert D.crystalline_share(30.0, np.array([30.0]))[0] == pytest.approx(math.exp(-1.0))


def test_the_dose_map_puts_each_event_where_it_fell() -> None:
    class Event:
        def __init__(self, x, y, w, h, round_, e):
            self.x_m, self.y_m, self.width_m, self.height_m, self.round = x, y, w, h, round_
            self.e_per_a2 = e

    xs = np.linspace(-10e-9, 10e-9, 21)
    ys = np.linspace(-10e-9, 10e-9, 21)
    dose = D.dose_map_e_a2([Event(0, 0, 10e-9, 10e-9, False, 5.0), Event(5e-9, 0, 4e-9, 4e-9, True, 2.0)], xs, ys)
    assert dose[10, 10] == 5.0 and dose[0, 0] == 0.0 and dose[10, 15] == 2.0 and dose[10, 18] == 0.0


def _films(kv: float, film: str = "graphene", *, dose_from_imaging: bool = False) -> TwinMicroscope:
    return TwinMicroscope(
        TwinBackendConfig(
            sample="scene_half_grid", seed=5, ht_v=kv, aperture_rad=0.030, probe_current_a=50e-12,
            scene={"world": "films_on_grid", "film_phase": film}, dose_from_imaging=dose_from_imaging,
        )
    )  # fmt: skip


def _over_a_hole(mic: TwinMicroscope) -> tuple[float, float]:
    wide = mic._sample.instances((0.0, 0.0), 200e-6, px=256)
    sq = max((t for t in wide if t["cls"] == "square"), key=lambda t: t["pixels"])
    middle = ((sq["box_m"][0] + sq["box_m"][2]) / 2, (sq["box_m"][1] + sq["box_m"][3]) / 2)
    hole = next(t for t in mic._sample.instances(middle, 12e-6, px=256) if t["cls"] == "hole")
    return ((hole["box_m"][0] + hole["box_m"][2]) / 2, (hole["box_m"][1] + hole["box_m"][3]) / 2)


@pytest.mark.parametrize(("film", "kv", "drop"), [("graphene", 300e3, (0.05, 0.20)), ("graphene", 80e3, (0.0, 1e-6)),
                                                  ("MoS2", 300e3, (0.08, 0.15)), ("MoS2", 80e3, (0.005, 0.02))])  # fmt: skip
def test_a_dosed_film_sends_less_to_haadf(film: str, kv: float, drop: tuple[float, float]) -> None:
    """At 10^6 e/A^2 over a hole: graphene loses 15 % of its carbon at 300 kV (a 10 % drop of the
    view's share, whose hydrocarbon residue stays) and nothing at 80 kV; MoS2 loses 40 % of its
    sulfur at 300 kV (a 12 % drop) and 4 % at 80 kV (1 %)."""
    mic = _films(kv, film)
    sample = mic._sample
    x, y = _over_a_hole(mic)
    xs, ys = x + np.linspace(-20e-9, 20e-9, 32), y + np.linspace(-20e-9, 20e-9, 32)
    args = ("HAADF", mic._config.detectors, mic._camera_length_m)
    sample.dose_e_a2 = None
    fresh = sample.detector_fraction(xs, ys, *args).mean()
    sample.dose_e_a2 = lambda a, b: np.full((b.size, a.size), 1e6)
    dosed = sample.detector_fraction(xs, ys, *args).mean()
    assert drop[0] <= 1.0 - dosed / fresh <= drop[1]


def test_the_truth_says_what_the_dose_did() -> None:
    # Frames damage only on a world whose imaging damages (DESIGN §3.38, "One switch").
    mic = _films(300e3, "MoS2", dose_from_imaging=True)
    x, y = _over_a_hole(mic)
    mic.move_stage(StagePosition(x=x, y=y))
    mic.set_field_of_view(20e-9)
    mic.unblank_beam()
    for _ in range(2):  # 2 x 1.6 x 10^5 e/A^2
        mic.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=2e-3), ["HAADF"])
    (film,) = [t for t in mic.scene_instances(px=64) if t["cls"] == "film_1L"]
    dose = film["attrs"]["dose_e_a2"]
    assert dose == pytest.approx(sum(e.e_per_a2 for e in mic.dose_account()), rel=0.01)
    assert film["attrs"]["knocked_out_share"] == pytest.approx(float(D.lost_share("MoS2", np.array(dose), 300e3)))


def test_a_knocked_out_element_leaves_the_tem_phases_exactly() -> None:
    from autoacem.adapters.twin_tem_content import tem_maps

    mic = _films(300e3, "MoS2")
    sample = mic._sample
    x, y = _over_a_hole(mic)
    xs, ys = x + np.linspace(-5e-9, 5e-9, 8), y + np.linspace(-5e-9, 5e-9, 8)
    sample.dose_e_a2 = lambda a, b: np.full((b.size, a.size), 1e12)
    phases = {p.key: (p, a) for p, a in tem_maps(sample, xs, ys).phases}
    stays, leaves = phases["scene MoS2/stays"], phases["scene MoS2/leaves"]
    assert [z for z, _ in stays[0].composition] == [42] and [z for z, _ in leaves[0].composition] == [16]
    assert np.allclose(leaves[1], 0.5 * stays[1])  # half the sulfur gone, all the molybdenum kept


# -- at atomic resolution: the twin's MoS2 monolayer -------------------------------------------


def _mos2_sites(dose: float, kv: float = 300e3):
    """The atomic MoS2 sample's 2 nm render at a uniform dose, and the same sample undamaged:
    the knock-out alone, its lines held still and no pores."""
    from autoacem.adapters.twin_samples import MoS2Sample

    sample = MoS2Sample(3, 0.0)
    sample.ht_v = kv
    sample.vacancies.line_move, sample.vacancies.pore_line = 0.0, 10**6
    xs = ys = np.linspace(-1e-9, 1e-9, 400)
    fresh = sample.render(xs, ys)
    sample.dose_e_a2 = lambda a, b: np.full((b.size, a.size), dose)
    return fresh, sample.render(xs, ys)


def test_an_atomic_mos2_loses_its_bottom_sulfur_and_keeps_its_molybdenum() -> None:
    fresh, dosed = _mos2_sites(1e9)  # every bottom sulfur gone
    mo = fresh > 0.9 * fresh.max()
    assert np.allclose(dosed[mo], fresh[mo], rtol=0.02)  # Mo columns as they were
    # the lattice's signal loses half its S2 share: 0.5 * 0.45 / 1.45 of it
    lattice = lambda img: float(img.mean() - np.percentile(img, 1))
    assert lattice(dosed) / lattice(fresh) == pytest.approx(1.0 - 0.5 * 0.45 / 1.45, rel=0.03)
    assert np.array_equal(_mos2_sites(0.0)[1], fresh)  # no dose, no change, bit for bit


def test_lost_sulfur_never_comes_back() -> None:
    """Lines move (a row's sulfur fills the old row) and pores take whole cells, but the sulfur
    the beam took is not returned: what is missing only grows."""
    from autoacem.adapters.twin_samples import MoS2Sample

    sample = MoS2Sample(3, 0.0)
    xs = ys = np.linspace(-1.5e-9, 1.5e-9, 300)
    sample.render(xs, ys)
    lost = []
    for dose in (1e5, 3e5, 6e5, 1e6):
        sample.dose_e_a2 = lambda a, b, d=dose: np.full((b.size, a.size), d)
        sample.render(xs, ys)
        v = sample.vacancies
        lost.append(len(v.vacant) + 2 * len(v.pores))  # a pore cell lost both its sulfur
    assert lost == sorted(lost) and lost[-1] > lost[0]


def test_lines_move_and_open_pores_at_300_kv_not_at_80() -> None:
    """Frame by frame over a 5 nm field (1.7 x 10^5 e/A^2 a frame): at 300 kV lines shift and a
    pore opens at a line's end, with molybdenum piled on its edge; at 80 kV, after the same dose,
    no pore."""
    from autoacem.adapters.twin_samples import MoS2Sample

    xs = ys = np.linspace(-2.5e-9, 2.5e-9, 400)
    found = {}
    for kv in (300e3, 80e3):
        sample = MoS2Sample(3, 0.005)
        sample.ht_v = kv
        sample.render(xs, ys)
        for frame in range(1, 8):
            sample.dose_e_a2 = lambda a, b, d=frame * 1.7e5: np.full((b.size, a.size), d)
            image = sample.render(xs, ys)
        found[kv] = (sample.vacancies, image)
    v300, image = found[300e3]
    assert v300.moves > 0 and v300.pores and sum(v300.edge_mo.values()) > 0
    assert float(image.min()) == 0.0  # vacuum where the pore is
    assert not found[80e3][0].pores


def test_vacancies_cluster_and_line_up_rather_than_scatter() -> None:
    """Sulfur vacancies do not appear uniformly. At 300 kV over a 5 nm field the beam takes the
    measured share of the bottom sulfur, but the vacancies mostly touch each other and line up
    along the zigzag rows, far beyond what scattering them uniformly would give."""
    from autoacem.adapters.twin_samples import MoS2Sample
    from autoacem.adapters.twin_vacancies import line_lengths, neighboured_share

    sample = MoS2Sample(3, 0.005)
    xs = ys = np.linspace(-2.5e-9, 2.5e-9, 500)
    sample.render(xs, ys)
    dose = 5e4
    sample.dose_e_a2 = lambda a, b: np.full((b.size, a.size), dose)
    sample.render(xs, ys)
    dosed = [s for s, d in sample.vacancies._dose.items() if d > 0]
    vacant = sample.vacancies.vacant
    share = len([s for s in dosed if s in vacant]) / len(dosed)
    expected = 1.0 - math.exp(-D.KNOCK_ON["MoS2"].cross_section_m2(300e3) * 1e20 * dose)
    assert share == pytest.approx(expected, rel=0.4)  # the measured rate, in total
    uniform = 1.0 - (1.0 - share) ** 6
    assert neighboured_share(vacant) > 2.0 * uniform
    assert max(line_lengths(vacant)) >= 3


def test_an_atomic_series_dims_its_sulfur_at_300_kv_not_at_80() -> None:
    """A focused 2 nm field, 3 x 10^5 e/A^2 a frame, as Speckmann et al. imaged MoS2: after 8
    frames 300 kV has knocked out nearly every bottom sulfur and opened pores, 80 kV has taken
    about one in seven and kept its molybdenum."""
    drops = {}
    for kv in (300e3, 80e3):
        # Frames damage only on a world whose imaging damages (DESIGN §3.38, "One switch"). The
        # same switch lets frames feed the sputter stand-in (§3.12), which at this dwell would
        # thin the field by 1 - exp(-6) a frame; it is held still so the frames show knock-on.
        mic = TwinMicroscope(TwinBackendConfig(sample="mos2", seed=3, ht_v=kv, aperture_rad=0.030,
                                               probe_current_a=25e-12, dose_from_imaging=True,
                                               sputter_dwell_s=1e12))  # fmt: skip
        mic.unblank_beam()
        mic.set_field_of_view(2e-9)
        mic.set_defocus(0.0)
        settings = ScanSettings(size_px=128, dwell_time_s=48e-6)
        frames = [np.asarray(mic.acquire_stem_frames(settings, ["HAADF"])[0].data, float) for _ in range(8)]
        drops[kv] = 1.0 - frames[-1].mean() / frames[0].mean()
        if kv == 80e3:
            peak = [float(np.percentile(f, 99.5)) for f in (frames[0], frames[-1])]
            assert peak[1] == pytest.approx(peak[0], rel=0.02)  # molybdenum stays
        else:
            assert mic._sample.vacancies.pores  # 300 kV has opened pores, taking Mo with them
    assert drops[300e3] > 0.10 and drops[80e3] < 0.04
