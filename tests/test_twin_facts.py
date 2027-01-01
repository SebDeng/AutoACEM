"""The column's facts in the twin's own module (DESIGN §3.41): a preset by name, a world's
overrides on top, checked when the twin is built, and counted in the world's fingerprint."""

from __future__ import annotations

import pytest

from autoacem.adapters import twin_facts, twin_release
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.errors import ConfigError

EXAMPLE = {
    "detector.haadf.counts_per_electron": twin_facts.Fact(380.0, "counts/e", "an example, not a record"),
    "gun.flash_advised_days": twin_facts.Fact([1, 3, 7], "day", "an example"),
    "illumination.currents_pa": twin_facts.Fact([[1, 160.0], [2, 60.0]], "spot, pA", "an example"),
    "corrector.name": twin_facts.Fact("CEOS", "", "an example"),
}


@pytest.fixture
def example(monkeypatch):
    monkeypatch.setitem(twin_facts.PRESETS, "example", EXAMPLE)
    return "example"


def test_the_twin_is_built_with_the_column_s_preset_by_default() -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    assert twin.facts.preset == twin_facts.DEFAULT_PRESET == "acem-spectra-ultra"
    assert twin.facts.truth() == {"preset": "acem-spectra-ultra", "overrides": {}}


def test_a_fact_is_read_with_its_unit_and_source(example) -> None:
    twin = TwinMicroscope(TwinBackendConfig(facts=example))
    assert twin.facts.value("detector.haadf.counts_per_electron") == 380.0
    fact = twin.facts.fact("detector.haadf.counts_per_electron")
    assert fact.unit == "counts/e" and fact.source == "an example, not a record"
    assert "corrector.name" in twin.facts and twin.facts.keys() == sorted(EXAMPLE)
    with pytest.raises(KeyError, match="did you mean detector.haadf.counts_per_electron"):
        twin.facts.value("detector.haadf.count_per_electron")


def test_a_world_sets_a_fact_otherwise_and_says_so(example) -> None:
    config = TwinBackendConfig(
        facts=example,
        facts_overrides={"detector.haadf.counts_per_electron": 250, "illumination.currents_pa": [[1, 150.0], [2, 55.0], [3, 20.0]]},
    )
    twin = TwinMicroscope(config)
    assert twin.facts.value("detector.haadf.counts_per_electron") == 250
    assert twin.facts.value("illumination.currents_pa")[2] == [3, 20.0]  # a longer table is fine
    assert twin.facts.fact("detector.haadf.counts_per_electron").source.startswith("the world's override")
    assert twin.facts.value("corrector.name") == "CEOS"
    assert twin.facts.truth()["overrides"] == config.facts_overrides


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"detector.haadf.count_per_electron": 1.0}, "did you mean detector.haadf.counts_per_electron"),
        ({"detector.haadf.counts_per_electron": "many"}, "is a number"),
        ({"illumination.currents_pa": [160.0, 60.0]}, "is a list"),
        ({"corrector.name": 3}, "is a str"),
        ({"detector.haadf.counts_per_electron": float("nan")}, "must be finite"),
    ],
)
def test_an_override_must_name_a_fact_and_keep_its_kind(example, overrides, match) -> None:
    with pytest.raises(ConfigError, match=match):
        TwinMicroscope(TwinBackendConfig(facts=example, facts_overrides=overrides))


def test_a_preset_that_does_not_exist_is_refused_with_the_names_there_are() -> None:
    with pytest.raises(ConfigError, match="did you mean acem-spectra-ultra"):
        TwinMicroscope(TwinBackendConfig(facts="acem-spectra-ultr"))


def test_the_preset_and_the_overrides_are_in_the_world_s_fingerprint(example) -> None:
    base = twin_release.world_fingerprint(TwinBackendConfig(facts=example))
    changed = twin_release.world_fingerprint(
        TwinBackendConfig(facts=example, facts_overrides={"detector.haadf.counts_per_electron": 250.0})
    )
    assert base != changed
    assert base != twin_release.world_fingerprint(TwinBackendConfig())


def test_every_shipped_fact_says_where_it_comes_from() -> None:
    for name, facts in twin_facts.PRESETS.items():
        for key, fact in facts.items():
            assert key.count(".") >= 1, (name, key)
            assert isinstance(fact, twin_facts.Fact) and fact.source.strip(), (name, key)


# -- which models a world runs (twin_models) ---------------------------------------------------


@pytest.fixture
def two_models(monkeypatch):
    from autoacem.adapters import twin_models

    monkeypatch.setitem(twin_models.MODELS, "levels", twin_models.Model(True, "an example: on by default"))
    monkeypatch.setitem(twin_models.MODELS, "decay", twin_models.Model(False, "an example: off by default"))
    return twin_models


def test_a_world_runs_the_defaults_unless_it_says_otherwise(two_models) -> None:
    twin = TwinMicroscope(TwinBackendConfig())
    assert twin.models.on("levels") and not twin.models.on("decay")
    pinned = TwinMicroscope(TwinBackendConfig(models={"levels": False, "decay": True}))
    assert not pinned.models.on("levels") and pinned.models.on("decay")
    # The truth lists every model, the shipped ones too (saed_crystals and
    # others): the two examples are among them.
    truth = pinned.models.truth()
    assert {name: truth[name] for name in ("decay", "levels")} == {"decay": True, "levels": False}
    assert set(truth) == set(two_models.MODELS)
    with pytest.raises(KeyError, match="did you mean levels"):
        twin.models.on("level")


def test_a_model_the_twin_does_not_know_is_refused(two_models) -> None:
    with pytest.raises(ConfigError, match="did you mean levels"):
        TwinMicroscope(TwinBackendConfig(models={"level": True}))


def test_a_choice_is_true_or_false_and_nothing_else() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TwinBackendConfig(models={"levels": 1})
    with pytest.raises(ValidationError):
        TwinBackendConfig(models={"levels": "yes"})


def test_a_world_s_models_are_in_its_fingerprint(two_models) -> None:
    assert twin_release.world_fingerprint(TwinBackendConfig()) != twin_release.world_fingerprint(
        TwinBackendConfig(models={"levels": False})
    )
