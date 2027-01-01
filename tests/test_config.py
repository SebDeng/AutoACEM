"""Tests for site configuration loading, validation, and backend selection."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from autoacem.config import SiteConfig, TwinBackendConfig, create_microscope, load_config
from autoacem.errors import ConfigError
from autoacem.instrument.microscope import Microscope


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_valid_twin_config(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    cfg_file = _write(
        tmp_path / "site.yaml",
        "name: bench-twin\n"
        "backend:\n"
        "  kind: twin\n"
        "  seed: 12\n"
        "  particle_count: 80\n"
        "data:\n"
        f'  root: "{root.as_posix()}"\n',
    )
    cfg = load_config(cfg_file)
    assert cfg.name == "bench-twin"
    assert cfg.backend.kind == "twin"
    assert cfg.backend.seed == 12
    assert cfg.backend.particle_count == 80
    assert cfg.data.root == root


def test_load_applies_defaults(tmp_path: Path) -> None:
    cfg_file = _write(tmp_path / "site.yaml", "name: minimal\nbackend:\n  kind: twin\n")
    cfg = load_config(cfg_file)
    assert cfg.backend.seed == 0
    assert cfg.backend.particle_count == 40
    assert cfg.data.root == Path("outputs")
    assert cfg.survey is None


def test_half_grid_campaign_example_has_a_closed_survey_contract() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "twin-half-grid.yaml"

    cfg = load_config(config_path)

    assert cfg.backend.kind == "twin"
    assert cfg.backend.sample == "half_grid"
    assert cfg.survey is not None
    assert cfg.survey.cost_models[0].name == "twin-recorded-overhead"


@pytest.mark.parametrize(
    ("survey", "message"),
    [
        (
            (
                "stage_envelope:\n"
                "    center_x_m: 0.0\n"
                "    center_y_m: 0.0\n"
                "    radius_m: 0.0\n"
                "  budget:\n"
                "    default_total_frames: 80\n"
                "    maximum_total_frames: 400\n"
            ),
            "radius_m",
        ),
        (
            (
                "stage_envelope:\n"
                "    center_x_m: 0.0\n"
                "    center_y_m: 0.0\n"
                "    radius_m: 0.00099\n"
                "  budget:\n"
                "    default_total_frames: 80\n"
                "    maximum_total_frames: 400\n"
                "  cost_models:\n"
                "    - name: repeated\n"
                "      stop_s: 0.70\n"
                "      stage_speed_m_s: 8.25e-5\n"
                "      provenance: first\n"
                "    - name: repeated\n"
                "      stop_s: 0.80\n"
                "      stage_speed_m_s: 8.25e-5\n"
                "      provenance: second\n"
            ),
            "cost_models",
        ),
        (
            (
                "stage_envelope:\n"
                "    center_x_m: 0.0\n"
                "    center_y_m: 0.0\n"
                "    radius_m: 0.00099\n"
                "  budget:\n"
                "    default_total_frames: 401\n"
                "    maximum_total_frames: 400\n"
            ),
            "default_total_frames",
        ),
    ],
)
def test_load_rejects_invalid_survey_contract(tmp_path: Path, survey: str, message: str) -> None:
    """Site configuration owns and validates the survey safety contract."""
    cfg_file = _write(
        tmp_path / "bad-survey.yaml",
        "name: bench-twin\nbackend:\n  kind: twin\nsurvey:\n  revision: test-v1\n  " + survey,
    )

    with pytest.raises(ConfigError, match=message):
        load_config(cfg_file)


def test_load_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "does-not-exist.yaml")


def test_load_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    cfg_file = _write(tmp_path / "broken.yaml", "name: [unclosed\n")
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_load_non_mapping_root_raises_config_error(tmp_path: Path) -> None:
    cfg_file = _write(tmp_path / "list.yaml", "- just\n- a list\n")
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_load_schema_violation_raises_config_error(tmp_path: Path) -> None:
    cfg_file = _write(
        tmp_path / "bad.yaml",
        "name: bad\nbackend:\n  kind: twin\n  particle_count: 9999\n",
    )
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_load_missing_backend_raises_config_error(tmp_path: Path) -> None:
    cfg_file = _write(tmp_path / "nobackend.yaml", "name: lonely\n")
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_load_unknown_backend_kind_raises_config_error(tmp_path: Path) -> None:
    cfg_file = _write(tmp_path / "unknown.yaml", "name: x\nbackend:\n  kind: gatan\n")
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_create_microscope_twin_returns_microscope() -> None:
    cfg = SiteConfig(name="t", backend=TwinBackendConfig(seed=1, particle_count=5))
    mic = create_microscope(cfg)
    assert isinstance(mic, Microscope)
    mic.close()


def test_create_microscope_autoscript_routes_to_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_microscope constructs the AutoScript adapter with the backend config.

    The adapter class is monkeypatched so no connection (and no vendor package)
    is needed — construction wiring is what is under test here.
    """
    import autoacem.adapters.autoscript as autoscript_module

    captured: dict[str, object] = {}

    class _FakeAdapter:
        def __init__(
            self,
            config: object,
            events: object = None,
            *,
            client_factory=None,
            ceta_diffraction=None,
        ) -> None:
            captured["config"] = config
            captured["ceta_diffraction"] = ceta_diffraction

    monkeypatch.setattr(autoscript_module, "AutoScriptMicroscope", _FakeAdapter)
    cfg = SiteConfig.model_validate(
        {"name": "real", "backend": {"kind": "autoscript", "host": "192.0.2.1"}}
    )
    mic = create_microscope(cfg)
    assert isinstance(mic, _FakeAdapter)
    assert captured["config"] is cfg.backend
    # The adapter gets the site's Ceta policy, so its own check matches the command's.
    assert captured["ceta_diffraction"] is cfg.tem.ceta_diffraction


def test_mos2_example_config_selects_the_lattice_world() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "twin-mos2.yaml"

    cfg = load_config(config_path)

    assert cfg.backend.kind == "twin"
    assert cfg.backend.sample == "mos2"
    assert cfg.backend.vacancy_fraction == pytest.approx(0.005)


def test_vacancy_fraction_is_a_fraction_and_defaults_to_a_sprinkling() -> None:
    assert TwinBackendConfig().vacancy_fraction == pytest.approx(0.005)
    assert TwinBackendConfig(vacancy_fraction=0.0).vacancy_fraction == 0.0
    for refused in (-0.001, 0.21):
        with pytest.raises(ValidationError):
            TwinBackendConfig(vacancy_fraction=refused)
