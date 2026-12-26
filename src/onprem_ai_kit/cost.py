"""Illustrative capex and opex ranges. Not quotes."""

from __future__ import annotations

from dataclasses import dataclass

from onprem_ai_kit.catalog import GpuSpec
from onprem_ai_kit.power import PowerEstimate

# Chassis / integration adder per server, illustrative USD.
SERVER_CHASSIS_USD = {
    "sxm": (80000.0, 150000.0),
    "oam": (70000.0, 140000.0),
    "pcie": (15000.0, 40000.0),
    "workstation": (2500.0, 6000.0),
}

# Electricity, USD per kWh. Planning defaults, not tariffs.
REGION_KWH_USD = {
    "us": 0.12,
    "eu": 0.25,
    "in": 0.08,
    "gcc": 0.08,
}

HOURS_PER_YEAR = 8760
DEFAULT_UTILIZATION = 0.70
DEFAULT_YEARS = 3


@dataclass(frozen=True)
class CostRange:
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return {"low": round(self.low, 2), "high": round(self.high, 2)}


@dataclass(frozen=True)
class CostEstimate:
    gpu_capex: CostRange
    server_capex: CostRange
    capex: CostRange
    annual_power_opex: CostRange
    three_year_tco: CostRange
    region: str
    kwh_usd: float
    currency: str = "USD"
    illustrative: bool = True


def _chassis(gpu: GpuSpec) -> tuple[float, float]:
    return SERVER_CHASSIS_USD.get(gpu.form_factor, (15000.0, 40000.0))


def estimate_cost(
    gpu: GpuSpec,
    gpu_count: int,
    server_count: int,
    power: PowerEstimate,
    region: str = "us",
    utilization: float = DEFAULT_UTILIZATION,
    years: int = DEFAULT_YEARS,
) -> CostEstimate:
    region_key = region.strip().lower()
    if region_key not in REGION_KWH_USD:
        known = ", ".join(sorted(REGION_KWH_USD))
        raise KeyError(f"Unknown region {region!r}. Known: {known}")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    kwh = REGION_KWH_USD[region_key]
    gpu_capex = CostRange(gpu_count * gpu.price_usd_low, gpu_count * gpu.price_usd_high)
    chassis_low, chassis_high = _chassis(gpu)
    server_capex = CostRange(server_count * chassis_low, server_count * chassis_high)
    capex = CostRange(gpu_capex.low + server_capex.low, gpu_capex.high + server_capex.high)
    annual_kwh = (power.facility_watts / 1000.0) * HOURS_PER_YEAR * utilization
    # ±20% band around the regional default tariff.
    annual = CostRange(annual_kwh * kwh * 0.8, annual_kwh * kwh * 1.2)
    tco = CostRange(capex.low + years * annual.low, capex.high + years * annual.high)
    return CostEstimate(
        gpu_capex=gpu_capex,
        server_capex=server_capex,
        capex=capex,
        annual_power_opex=annual,
        three_year_tco=tco,
        region=region_key,
        kwh_usd=kwh,
    )
