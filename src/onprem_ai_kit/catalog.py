"""Load the bundled model and GPU catalogs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Architecture fields needed for VRAM and throughput estimates."""

    id: str
    name: str
    family: str
    params_b: float
    active_params_b: float
    layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_context: int
    attention: str
    source: str
    moe: bool = False
    experts: int = 0
    experts_per_token: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0

    @property
    def params(self) -> float:
        return self.params_b * 1_000_000_000

    @property
    def active_params(self) -> float:
        return self.active_params_b * 1_000_000_000


@dataclass(frozen=True)
class GpuSpec:
    """Hardware fields needed for fit, throughput, power, and cost."""

    id: str
    name: str
    vendor: str
    vram_gb: float
    memory_bandwidth_gb_s: float
    fp16_tflops: float
    fp8_tflops: float
    tdp_w: float
    max_per_server: int
    form_factor: str
    interconnect: str
    price_usd_low: float
    price_usd_high: float
    notes: str = ""

    @property
    def vram_bytes(self) -> float:
        return self.vram_gb * (1024**3)

    @property
    def bandwidth_bytes_s(self) -> float:
        return self.memory_bandwidth_gb_s * 1_000_000_000

    def compute_tflops(self, quant_id: str) -> float:
        """Dense tensor TFLOPS used for prefill. FP8 falls back to FP16."""
        if quant_id == "fp8" and self.fp8_tflops > 0:
            return self.fp8_tflops
        return self.fp16_tflops


def _load_catalog(stem: str) -> dict[str, Any]:
    """Load YAML when PyYAML is available, otherwise the generated JSON copy.

    The JSON copies exist so the browser demo can run under Pyodide, which
    does not ship PyYAML.
    """
    root = resources.files("onprem_ai_kit.data")
    yaml_name = f"{stem}.yaml"
    json_name = f"{stem}.json"
    try:
        import yaml
    except ImportError:
        yaml = None  # type: ignore[assignment]
    if yaml is not None:
        text = (root / yaml_name).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    else:
        text = (root / json_name).read_text(encoding="utf-8")
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{stem} catalog must contain a mapping")
    return data


def _model_from_dict(raw: dict[str, Any]) -> ModelSpec:
    return ModelSpec(
        id=str(raw["id"]),
        name=str(raw["name"]),
        family=str(raw["family"]),
        params_b=float(raw["params_b"]),
        active_params_b=float(raw.get("active_params_b", raw["params_b"])),
        layers=int(raw["layers"]),
        hidden_size=int(raw["hidden_size"]),
        num_attention_heads=int(raw["num_attention_heads"]),
        num_kv_heads=int(raw["num_kv_heads"]),
        head_dim=int(raw["head_dim"]),
        max_context=int(raw["max_context"]),
        attention=str(raw.get("attention", "gqa")),
        source=str(raw.get("source", "")),
        moe=bool(raw.get("moe", False)),
        experts=int(raw.get("experts", 0)),
        experts_per_token=int(raw.get("experts_per_token", 0)),
        kv_lora_rank=int(raw.get("kv_lora_rank", 0)),
        qk_rope_head_dim=int(raw.get("qk_rope_head_dim", 0)),
    )


def _gpu_from_dict(raw: dict[str, Any]) -> GpuSpec:
    return GpuSpec(
        id=str(raw["id"]),
        name=str(raw["name"]),
        vendor=str(raw["vendor"]),
        vram_gb=float(raw["vram_gb"]),
        memory_bandwidth_gb_s=float(raw["memory_bandwidth_gb_s"]),
        fp16_tflops=float(raw["fp16_tflops"]),
        fp8_tflops=float(raw.get("fp8_tflops", 0.0)),
        tdp_w=float(raw["tdp_w"]),
        max_per_server=int(raw["max_per_server"]),
        form_factor=str(raw["form_factor"]),
        interconnect=str(raw["interconnect"]),
        price_usd_low=float(raw["price_usd_low"]),
        price_usd_high=float(raw["price_usd_high"]),
        notes=str(raw.get("notes", "")),
    )


@lru_cache(maxsize=1)
def list_models() -> tuple[ModelSpec, ...]:
    data = _load_catalog("models")
    models = data.get("models")
    if not isinstance(models, list):
        raise ValueError("models.yaml must contain a models list")
    return tuple(_model_from_dict(item) for item in models)


@lru_cache(maxsize=1)
def list_gpus() -> tuple[GpuSpec, ...]:
    data = _load_catalog("gpus")
    gpus = data.get("gpus")
    if not isinstance(gpus, list):
        raise ValueError("gpus.yaml must contain a gpus list")
    return tuple(_gpu_from_dict(item) for item in gpus)


def get_model(model_id: str) -> ModelSpec:
    key = model_id.strip().lower()
    for model in list_models():
        if model.id == key or model.name.lower() == key:
            return model
    known = ", ".join(m.id for m in list_models())
    raise KeyError(f"Unknown model {model_id!r}. Known: {known}")


def get_gpu(gpu_id: str) -> GpuSpec:
    key = gpu_id.strip().lower()
    for gpu in list_gpus():
        if gpu.id == key or gpu.name.lower() == key:
            return gpu
    known = ", ".join(g.id for g in list_gpus())
    raise KeyError(f"Unknown GPU {gpu_id!r}. Known: {known}")
