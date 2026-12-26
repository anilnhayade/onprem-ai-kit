"""Throughput and latency estimates.

Decode is treated as memory-bandwidth bound. Prefill is treated as compute
bound. Efficiency factors are planning defaults, not measured SLOs.
See docs/methodology.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from onprem_ai_kit.catalog import GpuSpec, ModelSpec
from onprem_ai_kit.quant import Quantization, get_quantization, weight_bytes
from onprem_ai_kit.vram import kv_bytes_per_token

DEFAULT_MEMORY_EFFICIENCY = 0.55
DEFAULT_COMPUTE_EFFICIENCY = 0.35
DEFAULT_TP_EFFICIENCY = 0.85


@dataclass(frozen=True)
class ThroughputEstimate:
    """Replica-level speed and latency."""

    decode_tokens_per_s: float
    prefill_tokens_per_s: float
    per_user_decode_tokens_per_s: float
    ttft_ms: float
    itl_ms: float
    e2e_latency_s: float
    bytes_per_decode_step: float


def decode_bytes_per_step(
    model: ModelSpec,
    quant: Quantization | str,
    context_length: int,
    batch: int,
    kv_bytes: float = 2.0,
) -> float:
    """Bytes read from HBM for one decode step of `batch` sequences.

    Weights are read once per step (active parameters for MoE). Each sequence
    also reads its KV cache for the tokens already in context.
    """
    q = quant if isinstance(quant, Quantization) else get_quantization(quant)
    weights = weight_bytes(model.active_params, q)
    kv = kv_bytes_per_token(model, kv_bytes) * context_length * batch
    return weights + kv


def estimate_throughput(
    model: ModelSpec,
    gpu: GpuSpec,
    quant: Quantization | str,
    context_length: int,
    concurrency: int,
    tensor_parallel: int,
    prompt_tokens: int = 512,
    output_tokens: int = 256,
    memory_efficiency: float = DEFAULT_MEMORY_EFFICIENCY,
    compute_efficiency: float = DEFAULT_COMPUTE_EFFICIENCY,
) -> ThroughputEstimate:
    """Estimate replica throughput and user-visible latency."""
    if tensor_parallel < 1:
        raise ValueError("tensor_parallel must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    q = quant if isinstance(quant, Quantization) else get_quantization(quant)

    tp_scale = tensor_parallel * (DEFAULT_TP_EFFICIENCY ** max(tensor_parallel.bit_length() - 1, 0))
    effective_bw = gpu.bandwidth_bytes_s * memory_efficiency * tp_scale
    step_bytes = decode_bytes_per_step(model, q, context_length, concurrency, q.kv_bytes)
    step_time = step_bytes / effective_bw
    aggregate_decode = concurrency / step_time
    per_user = aggregate_decode / concurrency

    tflops = gpu.compute_tflops(q.id) * 1_000_000_000_000 * compute_efficiency * tp_scale
    flops_per_token = 2.0 * model.active_params
    prefill = tflops / flops_per_token

    ttft_s = prompt_tokens / prefill
    itl_s = 1.0 / per_user
    e2e = ttft_s + output_tokens * itl_s
    return ThroughputEstimate(
        decode_tokens_per_s=aggregate_decode,
        prefill_tokens_per_s=prefill,
        per_user_decode_tokens_per_s=per_user,
        ttft_ms=ttft_s * 1000.0,
        itl_ms=itl_s * 1000.0,
        e2e_latency_s=e2e,
        bytes_per_decode_step=step_bytes,
    )
