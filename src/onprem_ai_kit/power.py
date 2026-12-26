"""Rack power and cooling estimates."""

from __future__ import annotations

from dataclasses import dataclass

from onprem_ai_kit.catalog import GpuSpec

WATTS_TO_BTU_PER_HOUR = 3.412
DEFAULT_PUE = 1.40

# Host overhead besides GPU TDP: CPUs, DIMMs, NICs, fans, PSU losses.
HOST_OVERHEAD_W = {
    "sxm": 1800.0,
    "oam": 1800.0,
    "pcie": 900.0,
    "workstation": 350.0,
}


@dataclass(frozen=True)
class PowerEstimate:
    gpu_watts: float
    host_watts: float
    it_watts: float
    facility_watts: float
    rack_kw: float
    cooling_btu_hr: float
    pue: float


def host_overhead_w(gpu: GpuSpec) -> float:
    return HOST_OVERHEAD_W.get(gpu.form_factor, 900.0)


def estimate_power(
    gpu: GpuSpec,
    gpu_count: int,
    server_count: int,
    pue: float = DEFAULT_PUE,
) -> PowerEstimate:
    """IT load plus facility cooling at the given PUE.

    cooling_btu_hr uses facility watts so the HVAC figure includes PUE overhead.
    """
    if gpu_count < 0 or server_count < 0:
        raise ValueError("gpu_count and server_count must be non-negative")
    if pue < 1.0:
        raise ValueError("PUE must be >= 1.0")
    gpu_watts = gpu_count * gpu.tdp_w
    host_watts = server_count * host_overhead_w(gpu)
    it_watts = gpu_watts + host_watts
    facility_watts = it_watts * pue
    return PowerEstimate(
        gpu_watts=gpu_watts,
        host_watts=host_watts,
        it_watts=it_watts,
        facility_watts=facility_watts,
        rack_kw=facility_watts / 1000.0,
        cooling_btu_hr=facility_watts * WATTS_TO_BTU_PER_HOUR,
        pue=pue,
    )
