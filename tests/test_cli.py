from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from onprem_ai_kit.cli import app
from onprem_ai_kit.version import __version__

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_models_table() -> None:
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "llama-3.1-70b" in result.stdout
    assert "deepseek-v3" in result.stdout


def test_models_json() -> None:
    result = runner.invoke(app, ["models", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert any(item["id"] == "qwen2.5-32b" for item in payload)


def test_gpus_table() -> None:
    result = runner.invoke(app, ["gpus"])
    assert result.exit_code == 0
    assert "h100-sxm" in result.stdout
    assert "illustrative" in result.stdout.lower()


def test_gpus_json() -> None:
    result = runner.invoke(app, ["gpus", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert any(item["id"] == "mi300x" for item in payload)


def test_size_flags() -> None:
    result = runner.invoke(
        app,
        [
            "size",
            "--users",
            "200",
            "--model",
            "llama-3.1-70b",
            "--quant",
            "int4",
            "--context",
            "8192",
            "--gpu",
            "h100-sxm",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "H100" in result.stdout
    assert "VRAM" in result.stdout


def test_size_json() -> None:
    result = runner.invoke(
        app,
        ["size", "--users", "20", "--model", "qwen2.5-7b", "--gpu", "rtx-4090", "--json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["gpu"]["id"] == "rtx-4090"
    assert payload["vram"]["total_gb"] > 0


def test_size_scenario_file() -> None:
    result = runner.invoke(app, ["size", "--scenario", str(EXAMPLES / "legal-firm-200.yaml")])
    assert result.exit_code == 0, result.stdout
    assert "70B" in result.stdout or "llama" in result.stdout.lower()


def test_size_missing_inputs() -> None:
    result = runner.invoke(app, ["size"])
    assert result.exit_code != 0


def test_size_unknown_model() -> None:
    result = runner.invoke(app, ["size", "--users", "4", "--model", "nope"])
    assert result.exit_code == 1
    assert "Unknown model" in result.stdout or "Unknown model" in result.stderr


def test_compare_table() -> None:
    result = runner.invoke(
        app,
        [
            "compare",
            "--users",
            "40",
            "--model",
            "llama-3.1-8b",
            "--gpus",
            "l40s,rtx-4090",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "l40s" in result.stdout
    assert "rtx-4090" in result.stdout


def test_compare_json() -> None:
    result = runner.invoke(
        app,
        ["compare", "--users", "10", "--model", "mistral-7b", "--gpus", "l40s,a100-80gb", "--json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert len(payload) == 2


def test_plan_markdown(tmp_path: Path) -> None:
    out = tmp_path / "plan.md"
    result = runner.invoke(
        app,
        [
            "plan",
            "--scenario",
            str(EXAMPLES / "agency-workstation-20.yaml"),
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.stdout
    text = out.read_text(encoding="utf-8")
    assert "Bill of materials" in text
    assert "Phased rollout" in text


def test_plan_json(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    result = runner.invoke(
        app,
        [
            "plan",
            "--users",
            "20",
            "--model",
            "qwen2.5-7b",
            "--gpu",
            "rtx-4090",
            "--format",
            "json",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["gpu"]["id"] == "rtx-4090"


def test_quants_command() -> None:
    result = runner.invoke(app, ["quants"])
    assert result.exit_code == 0
    assert "q4_k_m" in result.stdout
