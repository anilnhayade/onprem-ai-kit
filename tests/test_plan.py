from __future__ import annotations

import json
from pathlib import Path

from onprem_ai_kit.plan import plan_payload, render_json, render_markdown
from onprem_ai_kit.sizing import load_scenario, size_deployment

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_markdown_plan_has_required_sections() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "legal-firm-200.yaml"))
    text = render_markdown(result)
    for heading in (
        "# Deployment plan",
        "## Bill of materials",
        "## Power and cooling",
        "## High availability",
        "## Phased rollout",
        "## Assumptions",
        "## Caveats",
    ):
        assert heading in text
    assert "illustrative" in text.lower() or "Illustrative" in text


def test_json_plan_round_trip() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "agency-workstation-20.yaml"))
    payload = json.loads(render_json(result))
    assert payload["tool"]["name"] == "onprem-ai-kit"
    assert payload["bill_of_materials"]
    assert payload["phased_rollout"]
    assert payload["assumptions"]
    assert payload["caveats"]


def test_plan_payload_includes_ha() -> None:
    result = size_deployment(load_scenario(EXAMPLES / "gov-helpdesk-2000.yaml"))
    payload = plan_payload(result)
    assert payload["ha"]["scheme"] == "n+1"
    assert payload["power"]["cooling_btu_hr"] > 0
