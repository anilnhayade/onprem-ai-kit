from __future__ import annotations

from pathlib import Path

import pytest

from onprem_ai_kit.sizing import Scenario, compare_gpus, load_scenario, size_deployment

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_default_concurrency_is_ten_percent() -> None:
    scenario = Scenario(users=200, model="llama-3.1-8b", gpu="l40s")
    assert scenario.resolved_concurrency() == 20


def test_legal_firm_example_sizes() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "legal-firm-200.yaml"))
    assert result.model.id == "llama-3.1-70b"
    assert result.quant.id == "int4"
    assert result.gpu.id == "h100-sxm"
    assert result.gpu_count >= 2
    assert result.ha.scheme == "n+1"
    assert result.servers == result.ha.total_servers
    assert result.power.rack_kw > 0
    assert result.cost.capex.high > result.cost.capex.low


def test_gov_helpdesk_example() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "gov-helpdesk-2000.yaml"))
    assert result.concurrency == 160
    assert result.scenario.region == "gcc"
    assert result.ha.enabled is True
    assert result.gpu_count >= 1


def test_agency_workstation_without_ha() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "agency-workstation-20.yaml"))
    assert result.gpu.id == "rtx-4090"
    assert result.ha.enabled is False
    assert result.ha.spare_servers == 0
    assert result.servers >= 1


def test_auto_pick_gpu_when_omitted() -> None:
    result = size_deployment(Scenario(users=20, model="qwen2.5-7b", quantization="int4"))
    assert result.gpu.id
    assert result.replica.vram.total_gb > 0


def test_compare_returns_one_row_per_gpu() -> None:
    scenario = Scenario(users=50, model="llama-3.1-8b", quantization="int4", gpu=None)
    rows = compare_gpus(scenario, ["l40s", "rtx-4090", "h100-pcie"])
    assert [row.gpu.id for row in rows] == ["l40s", "rtx-4090", "h100-pcie"]


def test_size_rejects_zero_users() -> None:
    with pytest.raises(ValueError):
        size_deployment(Scenario(users=0, model="llama-3.1-8b", gpu="l40s"))


def test_to_dict_contains_vram_and_cost() -> None:
    payload = size_deployment(
        Scenario(users=10, model="mistral-7b", quantization="int8", gpu="rtx-6000-ada")
    ).to_dict()
    assert "vram" in payload
    assert payload["cost"]["illustrative"] is True
    assert payload["vram"]["weights_gb"] > 0


def test_context_warning_when_over_max() -> None:
    result = size_deployment(
        Scenario(
            users=4,
            model="gemma-2-9b",
            quantization="int4",
            context_length=16384,
            gpu="l40s",
        )
    )
    assert any("max_context" in warning for warning in result.warnings)
