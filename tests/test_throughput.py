from __future__ import annotations

import pytest

from onprem_ai_kit.catalog import get_gpu, get_model
from onprem_ai_kit.throughput import decode_bytes_per_step, estimate_throughput


def test_decode_bytes_include_weights_and_kv() -> None:
    model = get_model("llama-3.1-8b")
    step = decode_bytes_per_step(model, "fp16", 1024, 1)
    weights = model.active_params * 2
    kv = 131_072 * 1024
    assert step == pytest.approx(weights + kv)


def test_moe_decode_uses_active_params() -> None:
    model = get_model("mixtral-8x7b")
    step = decode_bytes_per_step(model, "fp16", 512, 1)
    active = model.active_params * 2
    total = model.params * 2
    assert step < total
    assert step > active


def test_h100_faster_than_l40s_for_same_model() -> None:
    model = get_model("llama-3.1-8b")
    h100 = estimate_throughput(model, get_gpu("h100-sxm"), "int4", 4096, 4, 1)
    l40s = estimate_throughput(model, get_gpu("l40s"), "int4", 4096, 4, 1)
    assert h100.decode_tokens_per_s > l40s.decode_tokens_per_s
    assert h100.ttft_ms < l40s.ttft_ms


def test_latency_fields_are_positive() -> None:
    est = estimate_throughput(
        get_model("qwen2.5-7b"),
        get_gpu("rtx-4090"),
        "q4_k_m",
        8192,
        2,
        1,
        prompt_tokens=512,
        output_tokens=256,
    )
    assert est.ttft_ms > 0
    assert est.itl_ms > 0
    assert est.e2e_latency_s > 0
    assert est.per_user_decode_tokens_per_s > 0


def test_a100_fp8_falls_back_to_fp16_compute() -> None:
    gpu = get_gpu("a100-80gb")
    assert gpu.compute_tflops("fp8") == gpu.fp16_tflops
    assert get_gpu("h100-sxm").compute_tflops("fp8") == 1979


def test_throughput_rejects_bad_tp() -> None:
    with pytest.raises(ValueError):
        estimate_throughput(get_model("mistral-7b"), get_gpu("l40s"), "int4", 1024, 1, 0)
