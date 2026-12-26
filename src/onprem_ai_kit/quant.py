"""Quantization formats and bytes-per-parameter.

Bytes-per-parameter values are planning figures. GGUF K-quants store extra
scales, so Q4_K_M is closer to 4.85 bits/weight than a flat 4 bits.
See docs/methodology.md.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Quantization:
    """A weight (and default KV) storage format."""

    id: str
    name: str
    bits_per_weight: float
    overhead_factor: float
    kv_bytes: float
    aliases: tuple[str, ...] = ()

    @property
    def bytes_per_param(self) -> float:
        """Effective bytes stored per parameter, including format overhead."""
        return (self.bits_per_weight / 8.0) * self.overhead_factor


# overhead_factor covers scales, zero-points, and packing that the nominal
# bit-width does not. KV cache defaults to FP16 unless the format is already
# 8-bit or narrower and the caller does not override kv_dtype.
_QUANTS: tuple[Quantization, ...] = (
    Quantization("fp16", "FP16 / BF16", 16.0, 1.0, 2.0, ("bf16", "float16", "bfloat16")),
    Quantization("fp8", "FP8", 8.0, 1.0, 2.0, ("fp8_e4m3",)),
    Quantization("int8", "INT8", 8.0, 1.05, 2.0, ("w8a8",)),
    Quantization("int4", "INT4", 4.0, 1.10, 2.0, ()),
    Quantization("awq", "AWQ INT4", 4.0, 1.10, 2.0, ()),
    Quantization("gptq", "GPTQ INT4", 4.0, 1.10, 2.0, ()),
    Quantization("q4_k_m", "GGUF Q4_K_M", 4.85, 1.0, 2.0, ("q4km", "gguf-q4_k_m")),
    Quantization("q8_0", "GGUF Q8_0", 8.5, 1.0, 2.0, ("q8", "gguf-q8_0")),
)

_BY_ID: dict[str, Quantization] = {}
for _quant in _QUANTS:
    _BY_ID[_quant.id] = _quant
    for _alias in _quant.aliases:
        _BY_ID[_alias] = _quant


def list_quantizations() -> list[Quantization]:
    """Return canonical quantization formats (aliases omitted)."""
    return list(_QUANTS)


def get_quantization(name: str) -> Quantization:
    """Look up a quantization by id or alias. Raises KeyError if unknown."""
    key = name.strip().lower().replace("-", "_")
    if key not in _BY_ID:
        known = ", ".join(q.id for q in _QUANTS)
        raise KeyError(f"Unknown quantization {name!r}. Known: {known}")
    return _BY_ID[key]


def weight_bytes(params: float, quant: Quantization | str) -> float:
    """Bytes needed to store `params` weights at the given quantization.

    `params` is an absolute parameter count, not billions.
    """
    q = quant if isinstance(quant, Quantization) else get_quantization(quant)
    if params < 0:
        raise ValueError("params must be non-negative")
    return params * q.bytes_per_param
