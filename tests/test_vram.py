from __future__ import annotations

import pytest

from onprem_ai_kit.catalog import get_gpu, get_model
from onprem_ai_kit.vram import (
    GIB,
    kv_bytes_per_token,
    kv_cache_bytes,
    tensor_parallel_for,
    usable_vram_bytes,
    vram_breakdown,
)


def test_llama_70b_kv_bytes_per_token_fp16() -> None:
    model = get_model("llama-3.1-70b")
    # 2 * 80 layers * 8 KV heads * 128 head_dim * 2 bytes = 327,680
    assert kv_bytes_per_token(model, 2.0) == 327_680


def test_llama_8b_kv_bytes_per_token() -> None:
    model = get_model("llama-3.1-8b")
    # 2 * 32 * 8 * 128 * 2 = 131,072
    assert kv_bytes_per_token(model, 2.0) == 131_072


def test_gemma2_9b_uses_explicit_head_dim() -> None:
    model = get_model("gemma-2-9b")
    # 2 * 42 * 8 * 256 * 2 = 344,064
    assert kv_bytes_per_token(model, 2.0) == 344_064


def test_deepseek_v3_mla_kv() -> None:
    model = get_model("deepseek-v3")
    # 61 * (512 + 64) * 2 = 70,272
    assert kv_bytes_per_token(model, 2.0) == 70_272


def test_kv_cache_scales_with_context_and_concurrency() -> None:
    model = get_model("llama-3.1-70b")
    one = kv_cache_bytes(model, 8192, 1)
    many = kv_cache_bytes(model, 8192, 4)
    assert many == one * 4
    assert one == 327_680 * 8192


def test_kv_rejects_bad_inputs() -> None:
    model = get_model("llama-3.1-8b")
    with pytest.raises(ValueError):
        kv_bytes_per_token(model, 0)
    with pytest.raises(ValueError):
        kv_cache_bytes(model, 0, 1)
    with pytest.raises(ValueError):
        kv_cache_bytes(model, 128, 0)


def test_vram_breakdown_components_sum() -> None:
    model = get_model("llama-3.1-8b")
    gpu = get_gpu("rtx-4090")
    breakdown = vram_breakdown(model, "int4", 4096, 2, gpu=gpu)
    parts = (
        breakdown.weights_bytes
        + breakdown.kv_cache_bytes
        + breakdown.activation_bytes
        + breakdown.runtime_overhead_bytes
        + breakdown.fragmentation_bytes
    )
    assert breakdown.total_bytes == pytest.approx(parts)
    assert breakdown.weights_gb > 3
    assert breakdown.tensor_parallel >= 1


def test_70b_fp16_needs_multiple_80gb_gpus() -> None:
    model = get_model("llama-3.1-70b")
    gpu = get_gpu("h100-sxm")
    breakdown = vram_breakdown(model, "fp16", 8192, 8, gpu=gpu)
    assert breakdown.weights_gb > 130
    assert breakdown.tensor_parallel >= 2


def test_int4_70b_fits_on_fewer_gpus_than_fp16() -> None:
    model = get_model("llama-3.1-70b")
    gpu = get_gpu("h100-sxm")
    fp16 = vram_breakdown(model, "fp16", 4096, 4, gpu=gpu)
    int4 = vram_breakdown(model, "int4", 4096, 4, gpu=gpu)
    assert int4.weights_bytes < fp16.weights_bytes
    assert int4.tensor_parallel <= fp16.tensor_parallel


def test_tensor_parallel_is_power_of_two() -> None:
    gpu = get_gpu("l40s")
    tp = tensor_parallel_for(100 * GIB, gpu)
    assert tp in {1, 2, 4, 8, 16}


def test_usable_vram_applies_utilization() -> None:
    gpu = get_gpu("h100-sxm")
    assert usable_vram_bytes(gpu, 0.9) == pytest.approx(gpu.vram_bytes * 0.9)
    with pytest.raises(ValueError):
        usable_vram_bytes(gpu, 0)
