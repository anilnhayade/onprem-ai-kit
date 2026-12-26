from __future__ import annotations

import pytest

from onprem_ai_kit.catalog import get_gpu, get_model, list_gpus, list_models

REQUIRED_MODELS = {
    "llama-3.1-8b",
    "llama-3.1-70b",
    "llama-3.1-405b",
    "qwen2.5-7b",
    "qwen2.5-32b",
    "qwen2.5-72b",
    "mistral-7b",
    "mixtral-8x7b",
    "deepseek-r1-distill-llama-8b",
    "deepseek-v3",
    "gemma-2-9b",
    "gemma-3-27b",
}

REQUIRED_GPUS = {
    "h100-sxm",
    "h200-sxm",
    "b200",
    "l40s",
    "a100-80gb",
    "rtx-6000-ada",
    "rtx-4090",
    "rtx-5090",
    "mi300x",
}


def test_required_models_present() -> None:
    ids = {m.id for m in list_models()}
    assert ids >= REQUIRED_MODELS


def test_required_gpus_present() -> None:
    ids = {g.id for g in list_gpus()}
    assert ids >= REQUIRED_GPUS


def test_moe_models_have_active_params() -> None:
    mixtral = get_model("mixtral-8x7b")
    assert mixtral.moe is True
    assert mixtral.active_params_b < mixtral.params_b
    v3 = get_model("deepseek-v3")
    assert v3.attention == "mla"
    assert v3.kv_lora_rank == 512


def test_gpu_prices_are_ranges() -> None:
    for gpu in list_gpus():
        assert gpu.price_usd_low > 0
        assert gpu.price_usd_high >= gpu.price_usd_low
        assert gpu.vram_gb > 0
        assert gpu.tdp_w > 0


def test_unknown_model_and_gpu() -> None:
    with pytest.raises(KeyError, match="Unknown model"):
        get_model("not-a-model")
    with pytest.raises(KeyError, match="Unknown GPU"):
        get_gpu("voodoo5")


def test_model_lookup_by_name() -> None:
    assert get_model("Llama 3.1 8B").id == "llama-3.1-8b"
