from __future__ import annotations

import pytest

from onprem_ai_kit.quant import get_quantization, list_quantizations, weight_bytes


def test_fp16_bytes_per_param() -> None:
    assert get_quantization("fp16").bytes_per_param == 2.0
    assert get_quantization("bf16").bytes_per_param == 2.0


def test_fp8_and_int8() -> None:
    assert get_quantization("fp8").bytes_per_param == 1.0
    assert get_quantization("int8").bytes_per_param == pytest.approx(1.05)


def test_int4_family_aliases() -> None:
    assert get_quantization("int4").bytes_per_param == pytest.approx(0.55)
    assert get_quantization("awq").id == "awq"
    assert get_quantization("gptq").bytes_per_param == get_quantization("int4").bytes_per_param


def test_gguf_q4_k_m_uses_measured_bpw() -> None:
    q = get_quantization("q4_k_m")
    assert q.bits_per_weight == 4.85
    assert q.bytes_per_param == pytest.approx(4.85 / 8.0)


def test_gguf_q8_0() -> None:
    assert get_quantization("q8_0").bytes_per_param == pytest.approx(8.5 / 8.0)


def test_unknown_quant_raises() -> None:
    with pytest.raises(KeyError, match="Unknown quantization"):
        get_quantization("nf3")


def test_weight_bytes_llama_70b_fp16() -> None:
    params = 70.55 * 1_000_000_000
    assert weight_bytes(params, "fp16") == pytest.approx(params * 2.0)


def test_weight_bytes_rejects_negative() -> None:
    with pytest.raises(ValueError):
        weight_bytes(-1, "fp16")


def test_list_quantizations_canonical_only() -> None:
    ids = [q.id for q in list_quantizations()]
    assert "fp16" in ids
    assert "bf16" not in ids
    assert "q4_k_m" in ids
