from __future__ import annotations

import pytest

from onprem_ai_kit.catalog import get_gpu
from onprem_ai_kit.cost import REGION_KWH_USD, estimate_cost
from onprem_ai_kit.ha import ha_layout
from onprem_ai_kit.power import WATTS_TO_BTU_PER_HOUR, estimate_power


def test_btu_conversion_constant() -> None:
    assert WATTS_TO_BTU_PER_HOUR == 3.412


def test_power_scales_with_gpu_count() -> None:
    gpu = get_gpu("h100-sxm")
    one = estimate_power(gpu, 8, 1, pue=1.4)
    two = estimate_power(gpu, 16, 2, pue=1.4)
    assert two.it_watts == pytest.approx(one.it_watts * 2)
    assert one.cooling_btu_hr == pytest.approx(one.facility_watts * 3.412)
    assert one.rack_kw == pytest.approx(one.facility_watts / 1000.0)


def test_pue_must_be_at_least_one() -> None:
    with pytest.raises(ValueError):
        estimate_power(get_gpu("l40s"), 1, 1, pue=0.9)


def test_ha_n_plus_one() -> None:
    layout = ha_layout(3, enabled=True)
    assert layout.scheme == "n+1"
    assert layout.spare_servers == 1
    assert layout.total_servers == 4


def test_ha_disabled() -> None:
    layout = ha_layout(2, enabled=False)
    assert layout.total_servers == 2
    assert layout.spare_servers == 0


def test_ha_rejects_zero_servers() -> None:
    with pytest.raises(ValueError):
        ha_layout(0)


def test_cost_ranges_are_ordered() -> None:
    gpu = get_gpu("h100-sxm")
    power = estimate_power(gpu, 8, 2)
    cost = estimate_cost(gpu, 8, 2, power, region="us")
    assert cost.capex.low < cost.capex.high
    assert cost.annual_power_opex.low < cost.annual_power_opex.high
    assert cost.three_year_tco.low > cost.capex.low
    assert cost.illustrative is True


def test_eu_power_costs_more_than_india() -> None:
    gpu = get_gpu("l40s")
    power = estimate_power(gpu, 4, 1)
    eu = estimate_cost(gpu, 4, 1, power, region="eu")
    india = estimate_cost(gpu, 4, 1, power, region="in")
    assert eu.annual_power_opex.low > india.annual_power_opex.low
    assert set(REGION_KWH_USD) == {"us", "eu", "in", "gcc"}


def test_unknown_region() -> None:
    gpu = get_gpu("rtx-4090")
    power = estimate_power(gpu, 1, 1)
    with pytest.raises(KeyError, match="Unknown region"):
        estimate_cost(gpu, 1, 1, power, region="mars")
