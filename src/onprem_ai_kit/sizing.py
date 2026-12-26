"""End-to-end deployment sizing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from typing import Any

from onprem_ai_kit.catalog import GpuSpec, ModelSpec, get_gpu, get_model, list_gpus
from onprem_ai_kit.cost import CostEstimate, estimate_cost
from onprem_ai_kit.ha import HaLayout, ha_layout
from onprem_ai_kit.power import DEFAULT_PUE, PowerEstimate, estimate_power
from onprem_ai_kit.quant import Quantization, get_quantization
from onprem_ai_kit.throughput import ThroughputEstimate, estimate_throughput
from onprem_ai_kit.vram import DEFAULT_GPU_UTILIZATION, VramBreakdown, vram_breakdown

DEFAULT_CONCURRENCY_RATIO = 0.10
DEFAULT_TARGET_TOKENS_PER_S = 20.0
DEFAULT_PROMPT_TOKENS = 512
DEFAULT_OUTPUT_TOKENS = 256


@dataclass
class Scenario:
    """Inputs for a sizing run."""

    users: int
    model: str
    quantization: str = "int4"
    context_length: int = 8192
    concurrency: int | None = None
    gpu: str | None = None
    gpus: list[str] = field(default_factory=list)
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS
    output_tokens: int = DEFAULT_OUTPUT_TOKENS
    target_tokens_per_s: float = DEFAULT_TARGET_TOKENS_PER_S
    ha: bool = True
    region: str = "us"
    pue: float = DEFAULT_PUE
    gpu_memory_utilization: float = DEFAULT_GPU_UTILIZATION
    name: str = "untitled"
    notes: str = ""

    def resolved_concurrency(self) -> int:
        if self.concurrency is not None:
            if self.concurrency < 1:
                raise ValueError("concurrency must be >= 1")
            return self.concurrency
        if self.users < 1:
            raise ValueError("users must be >= 1")
        return max(1, ceil(self.users * DEFAULT_CONCURRENCY_RATIO))


@dataclass(frozen=True)
class ReplicaPlan:
    concurrency: int
    tensor_parallel: int
    gpus: int
    vram: VramBreakdown
    throughput: ThroughputEstimate


@dataclass(frozen=True)
class SizingResult:
    scenario: Scenario
    model: ModelSpec
    gpu: GpuSpec
    quant: Quantization
    concurrency: int
    replica: ReplicaPlan
    replicas: int
    gpu_count: int
    servers: int
    ha: HaLayout
    power: PowerEstimate
    cost: CostEstimate
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": asdict(self.scenario),
            "model": {
                "id": self.model.id,
                "name": self.model.name,
                "params_b": self.model.params_b,
                "active_params_b": self.model.active_params_b,
            },
            "gpu": {
                "id": self.gpu.id,
                "name": self.gpu.name,
                "vram_gb": self.gpu.vram_gb,
            },
            "quantization": self.quant.id,
            "concurrency": self.concurrency,
            "vram": {
                "weights_gb": round(self.replica.vram.weights_gb, 2),
                "kv_cache_gb": round(self.replica.vram.kv_cache_gb, 2),
                "overhead_gb": round(self.replica.vram.overhead_gb, 2),
                "total_gb": round(self.replica.vram.total_gb, 2),
                "per_gpu_gb": round(self.replica.vram.per_gpu_gb, 2),
                "kv_bytes_per_token": self.replica.vram.kv_bytes_per_token,
                "tensor_parallel": self.replica.tensor_parallel,
            },
            "throughput": {
                "decode_tokens_per_s": round(self.replica.throughput.decode_tokens_per_s, 1),
                "prefill_tokens_per_s": round(self.replica.throughput.prefill_tokens_per_s, 1),
                "per_user_decode_tokens_per_s": round(
                    self.replica.throughput.per_user_decode_tokens_per_s, 2
                ),
                "ttft_ms": round(self.replica.throughput.ttft_ms, 1),
                "itl_ms": round(self.replica.throughput.itl_ms, 2),
                "e2e_latency_s": round(self.replica.throughput.e2e_latency_s, 2),
            },
            "replicas": self.replicas,
            "gpu_count": self.gpu_count,
            "servers": self.servers,
            "ha": asdict(self.ha),
            "power": {
                "gpu_watts": round(self.power.gpu_watts, 1),
                "host_watts": round(self.power.host_watts, 1),
                "it_watts": round(self.power.it_watts, 1),
                "facility_watts": round(self.power.facility_watts, 1),
                "rack_kw": round(self.power.rack_kw, 2),
                "cooling_btu_hr": round(self.power.cooling_btu_hr, 0),
                "pue": self.power.pue,
            },
            "cost": {
                "currency": self.cost.currency,
                "illustrative": True,
                "region": self.cost.region,
                "kwh_usd": self.cost.kwh_usd,
                "gpu_capex": self.cost.gpu_capex.as_dict(),
                "server_capex": self.cost.server_capex.as_dict(),
                "capex": self.cost.capex.as_dict(),
                "annual_power_opex": self.cost.annual_power_opex.as_dict(),
                "three_year_tco": self.cost.three_year_tco.as_dict(),
            },
            "warnings": list(self.warnings),
        }


def load_scenario(path: str | Path) -> Scenario:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load scenario files") from exc
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("scenario file must contain a mapping")
    return scenario_from_mapping(raw)


def scenario_from_mapping(raw: dict[str, Any]) -> Scenario:
    gpus = raw.get("gpus") or []
    if isinstance(gpus, str):
        gpus = [part.strip() for part in gpus.split(",") if part.strip()]
    concurrency = raw.get("concurrency")
    return Scenario(
        users=int(raw["users"]),
        model=str(raw["model"]),
        quantization=str(raw.get("quantization", raw.get("quant", "int4"))),
        context_length=int(raw.get("context_length", raw.get("context", 8192))),
        concurrency=int(concurrency) if concurrency is not None else None,
        gpu=str(raw["gpu"]) if raw.get("gpu") else None,
        gpus=list(gpus),
        prompt_tokens=int(raw.get("prompt_tokens", DEFAULT_PROMPT_TOKENS)),
        output_tokens=int(raw.get("output_tokens", DEFAULT_OUTPUT_TOKENS)),
        target_tokens_per_s=float(raw.get("target_tokens_per_s", DEFAULT_TARGET_TOKENS_PER_S)),
        ha=bool(raw.get("ha", True)),
        region=str(raw.get("region", "us")),
        pue=float(raw.get("pue", DEFAULT_PUE)),
        gpu_memory_utilization=float(raw.get("gpu_memory_utilization", DEFAULT_GPU_UTILIZATION)),
        name=str(raw.get("name", "untitled")),
        notes=str(raw.get("notes", "")),
    )


def _replica_concurrency(total_concurrency: int, replicas: int) -> int:
    return max(1, ceil(total_concurrency / replicas))


def plan_replica(
    model: ModelSpec,
    gpu: GpuSpec,
    quant: Quantization,
    context_length: int,
    concurrency: int,
    scenario: Scenario,
) -> ReplicaPlan:
    vram = vram_breakdown(
        model,
        quant,
        context_length,
        concurrency,
        gpu=gpu,
        utilization=scenario.gpu_memory_utilization,
    )
    tp = vram.tensor_parallel
    throughput = estimate_throughput(
        model,
        gpu,
        quant,
        context_length,
        concurrency,
        tensor_parallel=tp,
        prompt_tokens=scenario.prompt_tokens,
        output_tokens=scenario.output_tokens,
    )
    return ReplicaPlan(
        concurrency=concurrency,
        tensor_parallel=tp,
        gpus=tp,
        vram=vram,
        throughput=throughput,
    )


def _warnings(
    scenario: Scenario,
    model: ModelSpec,
    gpu: GpuSpec,
    replica: ReplicaPlan,
    servers: int,
) -> tuple[str, ...]:
    notes: list[str] = []
    if scenario.context_length > model.max_context:
        notes.append(
            f"Requested context {scenario.context_length} exceeds {model.id} "
            f"max_context {model.max_context}."
        )
    if replica.tensor_parallel > gpu.max_per_server:
        notes.append(
            f"Tensor parallel {replica.tensor_parallel} exceeds {gpu.max_per_server} "
            f"GPUs per {gpu.id} server. Multi-node TP is not modelled in v0.1.0."
        )
    if replica.vram.per_gpu_bytes > gpu.vram_bytes * scenario.gpu_memory_utilization:
        notes.append("Model does not fit even at the maximum tensor-parallel width.")
    if gpu.form_factor == "workstation" and scenario.users > 50:
        notes.append("Workstation GPUs are a poor fit for more than a small team.")
    if replica.throughput.per_user_decode_tokens_per_s < scenario.target_tokens_per_s:
        notes.append(
            "Per-user decode is below the target tokens/sec. "
            "Add replicas, shorten context, or pick a faster GPU."
        )
    if servers == 1 and scenario.ha:
        notes.append("N+1 still adds a spare, so the HA layout uses two servers.")
    if model.moe:
        notes.append(
            "MoE VRAM uses total parameters. Decode bandwidth uses active parameters."
        )
    if model.attention == "mla":
        notes.append("KV cache uses the MLA compressed formula, not GQA.")
    return tuple(notes)


def pick_gpu(scenario: Scenario, model: ModelSpec, quant: Quantization) -> GpuSpec:
    """Choose the lowest mid-price GPU that can host a replica and meet the target."""
    concurrency = scenario.resolved_concurrency()
    candidates = list(list_gpus())
    scored: list[tuple[float, int, GpuSpec]] = []
    for gpu in candidates:
        replica = plan_replica(model, gpu, quant, scenario.context_length, concurrency, scenario)
        if replica.tensor_parallel > 16:
            continue
        if replica.tensor_parallel > gpu.max_per_server and gpu.form_factor == "workstation":
            continue
        replicas = _replicas_needed(scenario, replica, concurrency)
        gpu_count = replicas * replica.tensor_parallel
        servers = max(1, ceil(gpu_count / gpu.max_per_server))
        ha = ha_layout(servers, scenario.ha)
        mid_price = (gpu.price_usd_low + gpu.price_usd_high) / 2.0
        chassis = 1.0
        score = ha.total_servers * chassis * mid_price * gpu_count
        meets = replica.throughput.per_user_decode_tokens_per_s >= scenario.target_tokens_per_s
        # Prefer GPUs that meet the latency target, then lower cost.
        rank = (0 if meets else 1, score, gpu_count)
        scored.append((rank[0] * 1e18 + rank[1], gpu_count, gpu))
    if not scored:
        raise RuntimeError("No GPU in the catalog can host this scenario.")
    scored.sort(key=lambda item: (item[0], item[1], item[2].id))
    return scored[0][2]


def _replicas_needed(scenario: Scenario, replica: ReplicaPlan, concurrency: int) -> int:
    by_latency = 1
    if replica.throughput.per_user_decode_tokens_per_s < scenario.target_tokens_per_s:
        # Split concurrency across replicas so each user sees a lighter batch.
        # Recompute is done by the caller after choosing replica count.
        by_latency = max(
            1,
            ceil(
                scenario.target_tokens_per_s
                / max(replica.throughput.per_user_decode_tokens_per_s, 0.01)
            ),
        )
    by_concurrency = max(1, ceil(concurrency / max(replica.concurrency, 1)))
    return max(by_latency, by_concurrency)


def size_deployment(scenario: Scenario) -> SizingResult:
    """Size GPUs, servers, power, HA, and cost for one scenario."""
    if scenario.users < 1:
        raise ValueError("users must be >= 1")
    model = get_model(scenario.model)
    quant = get_quantization(scenario.quantization)
    gpu = get_gpu(scenario.gpu) if scenario.gpu else pick_gpu(scenario, model, quant)
    concurrency = scenario.resolved_concurrency()

    # First pass: one replica holding all concurrency.
    replica = plan_replica(model, gpu, quant, scenario.context_length, concurrency, scenario)
    replicas = 1
    if replica.throughput.per_user_decode_tokens_per_s < scenario.target_tokens_per_s:
        replicas = max(
            1,
            ceil(
                scenario.target_tokens_per_s
                / max(replica.throughput.per_user_decode_tokens_per_s, 0.01)
            ),
        )
        per_replica = _replica_concurrency(concurrency, replicas)
        replica = plan_replica(
            model, gpu, quant, scenario.context_length, per_replica, scenario
        )
        # If splitting helped, keep it. If not, still keep extra replicas for capacity.
        if replica.throughput.per_user_decode_tokens_per_s < scenario.target_tokens_per_s:
            replicas = max(
                replicas,
                ceil(
                    scenario.target_tokens_per_s
                    / max(replica.throughput.per_user_decode_tokens_per_s, 0.01)
                ),
            )

    gpu_count = replicas * replica.tensor_parallel
    active_servers = max(1, ceil(gpu_count / gpu.max_per_server))
    ha = ha_layout(active_servers, scenario.ha)
    # Power the spare too: N+1 hardware is installed even if idle.
    spare_gpus = (ha.total_servers - active_servers) * min(gpu.max_per_server, gpu_count)
    powered_gpus = gpu_count + spare_gpus
    power = estimate_power(gpu, powered_gpus, ha.total_servers, scenario.pue)
    cost = estimate_cost(gpu, powered_gpus, ha.total_servers, power, region=scenario.region)
    warnings = _warnings(scenario, model, gpu, replica, active_servers)
    return SizingResult(
        scenario=scenario,
        model=model,
        gpu=gpu,
        quant=quant,
        concurrency=concurrency,
        replica=replica,
        replicas=replicas,
        gpu_count=powered_gpus,
        servers=ha.total_servers,
        ha=ha,
        power=power,
        cost=cost,
        warnings=warnings,
    )


def compare_gpus(scenario: Scenario, gpu_ids: list[str]) -> list[SizingResult]:
    results: list[SizingResult] = []
    for gpu_id in gpu_ids:
        clone = Scenario(**{**scenario.__dict__, "gpu": gpu_id})
        results.append(size_deployment(clone))
    return results
