"""VRAM formulas: weights, KV cache, activations, and runtime overhead.

All formulas are documented in docs/methodology.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from onprem_ai_kit.catalog import GpuSpec, ModelSpec
from onprem_ai_kit.quant import Quantization, get_quantization, weight_bytes

GIB = 1024**3
CUDA_RUNTIME_BYTES = 1.25 * GIB
FRAGMENTATION_FRACTION = 0.05
DEFAULT_GPU_UTILIZATION = 0.90


@dataclass(frozen=True)
class VramBreakdown:
    """Memory required to serve one replica."""

    weights_bytes: float
    kv_cache_bytes: float
    activation_bytes: float
    runtime_overhead_bytes: float
    fragmentation_bytes: float
    total_bytes: float
    kv_bytes_per_token: float
    tensor_parallel: int
    per_gpu_bytes: float

    @property
    def weights_gb(self) -> float:
        return self.weights_bytes / GIB

    @property
    def kv_cache_gb(self) -> float:
        return self.kv_cache_bytes / GIB

    @property
    def overhead_gb(self) -> float:
        extra = self.activation_bytes + self.runtime_overhead_bytes + self.fragmentation_bytes
        return extra / GIB

    @property
    def total_gb(self) -> float:
        return self.total_bytes / GIB

    @property
    def per_gpu_gb(self) -> float:
        return self.per_gpu_bytes / GIB


def kv_bytes_per_token(model: ModelSpec, kv_bytes: float = 2.0) -> float:
    """KV cache bytes stored per token for one sequence.

    GQA/MHA:
        2 * layers * kv_heads * head_dim * kv_bytes
    MLA (DeepSeek-V3/R1):
        layers * (kv_lora_rank + qk_rope_head_dim) * kv_bytes
    """
    if kv_bytes <= 0:
        raise ValueError("kv_bytes must be positive")
    if model.attention == "mla":
        if model.kv_lora_rank <= 0 or model.qk_rope_head_dim <= 0:
            raise ValueError(f"{model.id} is MLA but missing kv_lora_rank / qk_rope_head_dim")
        return model.layers * (model.kv_lora_rank + model.qk_rope_head_dim) * kv_bytes
    return 2 * model.layers * model.num_kv_heads * model.head_dim * kv_bytes


def kv_cache_bytes(
    model: ModelSpec,
    context_length: int,
    concurrency: int,
    kv_bytes: float = 2.0,
) -> float:
    """Total KV cache for `concurrency` sequences of `context_length` tokens."""
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    return kv_bytes_per_token(model, kv_bytes) * context_length * concurrency


def activation_bytes(model: ModelSpec, context_length: int, concurrency: int) -> float:
    """Inference activation workspace.

    Planning estimate used by several serving stacks:
        concurrency * context * hidden * 2 bytes * 4 live tensors
    Capped so a huge context does not dominate the plan without a warning.
    """
    live_tensors = 4
    bytes_fp16 = 2
    raw = concurrency * context_length * model.hidden_size * bytes_fp16 * live_tensors
    # Sliding-window / chunked prefill keeps this from scaling without bound.
    cap = 8 * GIB * max(concurrency, 1)
    return float(min(raw, cap))


def usable_vram_bytes(gpu: GpuSpec, utilization: float = DEFAULT_GPU_UTILIZATION) -> float:
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    return gpu.vram_bytes * utilization


def tensor_parallel_for(
    total_bytes: float,
    gpu: GpuSpec,
    utilization: float = DEFAULT_GPU_UTILIZATION,
) -> int:
    """Smallest power-of-two GPU count that can hold `total_bytes`."""
    usable = usable_vram_bytes(gpu, utilization)
    if usable <= 0:
        raise ValueError("GPU usable VRAM must be positive")
    needed = 1
    while needed * usable < total_bytes:
        needed *= 2
        if needed > 16:
            break
    return needed


def vram_breakdown(
    model: ModelSpec,
    quant: Quantization | str,
    context_length: int,
    concurrency: int,
    gpu: GpuSpec | None = None,
    utilization: float = DEFAULT_GPU_UTILIZATION,
    kv_bytes: float | None = None,
) -> VramBreakdown:
    """Full VRAM breakdown for one replica, optionally split by tensor parallel."""
    q = quant if isinstance(quant, Quantization) else get_quantization(quant)
    kv_width = q.kv_bytes if kv_bytes is None else kv_bytes
    weights = weight_bytes(model.params, q)
    kv = kv_cache_bytes(model, context_length, concurrency, kv_width)
    activations = activation_bytes(model, context_length, concurrency)
    runtime = CUDA_RUNTIME_BYTES
    subtotal = weights + kv + activations + runtime
    fragmentation = subtotal * FRAGMENTATION_FRACTION
    total = subtotal + fragmentation
    tp = 1
    per_gpu = total
    if gpu is not None:
        tp = tensor_parallel_for(total, gpu, utilization)
        per_gpu = total / tp
    return VramBreakdown(
        weights_bytes=weights,
        kv_cache_bytes=kv,
        activation_bytes=activations,
        runtime_overhead_bytes=runtime,
        fragmentation_bytes=fragmentation,
        total_bytes=total,
        kv_bytes_per_token=kv_bytes_per_token(model, kv_width),
        tensor_parallel=tp,
        per_gpu_bytes=per_gpu,
    )
