"""The ``compute:`` block: site facts with the cluster's rules built into the validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from autoacem.compute.config import IDLE_CEILING_MINUTES, ComputeConfig, KindConfig
from autoacem.config import SiteConfig, TwinBackendConfig


def test_a_slurm_cluster_needs_its_host_user_and_root() -> None:
    with pytest.raises(ValidationError, match="needs host, user, remote_root"):
        ComputeConfig(kind="slurm-ssh")
    cfg = ComputeConfig(
        kind="slurm-ssh", host="cluster.example.org", user="someone", remote_root="/nfs/x", account="acct"
    )
    assert cfg.partition == "gpu" and cfg.gpu_types == ("b200", "h200") and cfg.gpus == 1


def test_the_idle_ceiling_is_the_facilitys_rule_unless_a_human_asserts_an_exemption() -> None:
    ComputeConfig(kind="local", idle_minutes=IDLE_CEILING_MINUTES)
    with pytest.raises(ValidationError, match="idle-GPU rule allows"):
        ComputeConfig(kind="local", idle_minutes=IDLE_CEILING_MINUTES + 1)
    assert ComputeConfig(kind="local", idle_minutes=240, idle_rule_exemption=True).idle_minutes == 240


def test_a_kind_is_a_template_with_named_placeholders() -> None:
    kind = KindConfig(setup=("module load miniconda/24.11.3", "conda activate ptyrad"), command="ptyrad run {params} --gpuid {gpu}")
    assert kind.walltime_minutes == 90 and kind.progress_regex is None
    with pytest.raises(ValidationError):
        KindConfig(command="x", walltime_minutes=0)


def test_the_site_config_carries_the_block_and_defaults_to_none() -> None:
    site = SiteConfig(name="t", backend=TwinBackendConfig(seed=1))
    assert site.compute is None
    site = SiteConfig(
        name="t",
        backend=TwinBackendConfig(seed=1),
        compute={"kind": "local", "kinds": {"ptyrad": {"command": "echo {params}"}}},  # type: ignore[arg-type]
    )
    assert site.compute is not None and site.compute.kinds["ptyrad"].command == "echo {params}"
    with pytest.raises(ValidationError, match="max_lease_hours"):
        ComputeConfig(kind="local", default_lease_hours=6, max_lease_hours=4)
