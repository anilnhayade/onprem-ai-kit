"""Typer CLI for onprem-ai-kit."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from onprem_ai_kit.catalog import list_gpus, list_models
from onprem_ai_kit.plan import render_json, render_markdown
from onprem_ai_kit.quant import list_quantizations
from onprem_ai_kit.sizing import (
    Scenario,
    SizingResult,
    compare_gpus,
    load_scenario,
    size_deployment,
)
from onprem_ai_kit.version import __version__

app = typer.Typer(
    name="onprem-ai-kit",
    help="Size and plan private, on-premise LLM deployments.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console(width=120)
err_console = Console(stderr=True, width=120)


def _version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the package version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    _ = version


def _scenario_from_flags(
    scenario_file: Path | None,
    users: int | None,
    model: str | None,
    quantization: str,
    context: int,
    concurrency: int | None,
    gpu: str | None,
    ha: bool,
    region: str,
    prompt_tokens: int,
    output_tokens: int,
    target_tokens_per_s: float,
) -> Scenario:
    if scenario_file is not None:
        loaded = load_scenario(scenario_file)
        if users is not None:
            loaded.users = users
        if model is not None:
            loaded.model = model
        if gpu is not None:
            loaded.gpu = gpu
        if concurrency is not None:
            loaded.concurrency = concurrency
        return loaded
    if users is None or model is None:
        raise typer.BadParameter("Provide --scenario or both --users and --model.")
    return Scenario(
        users=users,
        model=model,
        quantization=quantization,
        context_length=context,
        concurrency=concurrency,
        gpu=gpu,
        ha=ha,
        region=region,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        target_tokens_per_s=target_tokens_per_s,
    )


def _print_size(result: SizingResult) -> None:
    summary = Table(title=f"Sizing: {result.model.name} on {result.gpu.name}")
    summary.add_column("Field")
    summary.add_column("Value", justify="right")
    rows = [
        ("Users / concurrency", f"{result.scenario.users} / {result.concurrency}"),
        ("Quantization", result.quant.id),
        ("Context", str(result.scenario.context_length)),
        ("GPU", result.gpu.name),
        ("Tensor parallel", str(result.replica.tensor_parallel)),
        ("Replicas", str(result.replicas)),
        ("GPU count (incl. HA)", str(result.gpu_count)),
        ("Servers (incl. HA)", str(result.servers)),
        ("HA scheme", result.ha.scheme),
        ("Weights", f"{result.replica.vram.weights_gb:.2f} GiB"),
        ("KV cache", f"{result.replica.vram.kv_cache_gb:.2f} GiB"),
        ("Overhead", f"{result.replica.vram.overhead_gb:.2f} GiB"),
        ("VRAM total / replica", f"{result.replica.vram.total_gb:.2f} GiB"),
        ("VRAM per GPU", f"{result.replica.vram.per_gpu_gb:.2f} GiB"),
        ("Decode tokens/sec", f"{result.replica.throughput.decode_tokens_per_s:.1f}"),
        ("Per-user tokens/sec", f"{result.replica.throughput.per_user_decode_tokens_per_s:.2f}"),
        ("TTFT", f"{result.replica.throughput.ttft_ms:.1f} ms"),
        ("Inter-token latency", f"{result.replica.throughput.itl_ms:.2f} ms"),
        ("Rack power", f"{result.power.rack_kw:.2f} kW"),
        ("Cooling", f"{result.power.cooling_btu_hr:,.0f} BTU/hr"),
        (
            "Capex (illustrative)",
            f"${result.cost.capex.low:,.0f} – ${result.cost.capex.high:,.0f}",
        ),
        (
            "3-year TCO (illustrative)",
            f"${result.cost.three_year_tco.low:,.0f} – ${result.cost.three_year_tco.high:,.0f}",
        ),
    ]
    for field, value in rows:
        summary.add_row(field, value)
    console.print(summary)
    if result.warnings:
        console.print("[yellow]Warnings[/yellow]")
        for warning in result.warnings:
            console.print(f"  • {warning}")
    console.print(
        "[dim]Planning estimates only. Prices are illustrative. "
        "See docs/methodology.md.[/dim]"
    )


@app.command()
def size(
    scenario: Path | None = typer.Option(None, "--scenario", "-s", help="YAML scenario file."),
    users: int | None = typer.Option(None, "--users", "-u", help="Named users."),
    model: str | None = typer.Option(None, "--model", "-m", help="Model id."),
    quantization: str = typer.Option("int4", "--quantization", "--quant", "-q"),
    context: int = typer.Option(8192, "--context", "-c", help="Context length in tokens."),
    concurrency: int | None = typer.Option(None, "--concurrency", help="Concurrent requests."),
    gpu: str | None = typer.Option(None, "--gpu", "-g", help="GPU id. Auto-picks if omitted."),
    ha: bool = typer.Option(True, "--ha/--no-ha", help="Add an N+1 spare server."),
    region: str = typer.Option("us", "--region", help="us | eu | in | gcc"),
    prompt_tokens: int = typer.Option(512, "--prompt-tokens"),
    output_tokens: int = typer.Option(256, "--output-tokens"),
    target_tokens_per_s: float = typer.Option(20.0, "--target-tps"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of tables."),
) -> None:
    """Size GPUs, VRAM, throughput, power, HA, and cost."""
    try:
        spec = _scenario_from_flags(
            scenario,
            users,
            model,
            quantization,
            context,
            concurrency,
            gpu,
            ha,
            region,
            prompt_tokens,
            output_tokens,
            target_tokens_per_s,
        )
        result = size_deployment(spec)
    except (KeyError, ValueError, RuntimeError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if json_out:
        console.print_json(json.dumps(result.to_dict()))
        return
    _print_size(result)


@app.command("models")
def models_cmd(
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List the open-weight model catalog."""
    models = list_models()
    if json_out:
        payload = [
            {
                "id": m.id,
                "name": m.name,
                "params_b": m.params_b,
                "active_params_b": m.active_params_b,
                "layers": m.layers,
                "hidden_size": m.hidden_size,
                "kv_heads": m.num_kv_heads,
                "moe": m.moe,
            }
            for m in models
        ]
        console.print_json(json.dumps(payload))
        return
    table = Table(title="Model catalog")
    table.add_column("ID", no_wrap=True)
    table.add_column("Name", no_wrap=True)
    table.add_column("Params", justify="right")
    table.add_column("Active", justify="right")
    table.add_column("L", justify="right")
    table.add_column("KV", justify="right")
    table.add_column("MoE")
    for model in models:
        table.add_row(
            model.id,
            model.name,
            f"{model.params_b:g}B",
            f"{model.active_params_b:g}B",
            str(model.layers),
            str(model.num_kv_heads),
            "yes" if model.moe else "no",
        )
    console.print(table)


@app.command("gpus")
def gpus_cmd(
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List the GPU catalog. Prices are illustrative."""
    gpus = list_gpus()
    if json_out:
        payload = [
            {
                "id": g.id,
                "name": g.name,
                "vram_gb": g.vram_gb,
                "bandwidth_gb_s": g.memory_bandwidth_gb_s,
                "fp16_tflops": g.fp16_tflops,
                "fp8_tflops": g.fp8_tflops,
                "tdp_w": g.tdp_w,
                "price_usd_low": g.price_usd_low,
                "price_usd_high": g.price_usd_high,
                "price_note": "illustrative",
            }
            for g in gpus
        ]
        console.print_json(json.dumps(payload))
        return
    table = Table(title="GPU catalog (prices illustrative)")
    table.add_column("ID", no_wrap=True)
    table.add_column("Name")
    table.add_column("VRAM", justify="right")
    table.add_column("BW GB/s", justify="right")
    table.add_column("FP16", justify="right")
    table.add_column("FP8", justify="right")
    table.add_column("TDP", justify="right")
    table.add_column("Price USD")
    for gpu in gpus:
        fp8 = f"{gpu.fp8_tflops:g}" if gpu.fp8_tflops else "—"
        table.add_row(
            gpu.id,
            gpu.name,
            f"{gpu.vram_gb:g} GB",
            f"{gpu.memory_bandwidth_gb_s:g}",
            f"{gpu.fp16_tflops:g}",
            fp8,
            f"{gpu.tdp_w:g} W",
            f"{gpu.price_usd_low:,.0f}–{gpu.price_usd_high:,.0f}",
        )
    console.print(table)
    console.print("[dim]Price ranges are illustrative planning bands, not quotes.[/dim]")


@app.command()
def compare(
    scenario: Path | None = typer.Option(None, "--scenario", "-s"),
    users: int | None = typer.Option(None, "--users", "-u"),
    model: str | None = typer.Option(None, "--model", "-m"),
    quantization: str = typer.Option("int4", "--quantization", "--quant", "-q"),
    context: int = typer.Option(8192, "--context", "-c"),
    concurrency: int | None = typer.Option(None, "--concurrency"),
    gpus: str = typer.Option(
        "h100-sxm,l40s,rtx-4090,mi300x",
        "--gpus",
        help="Comma-separated GPU ids.",
    ),
    ha: bool = typer.Option(True, "--ha/--no-ha"),
    region: str = typer.Option("us", "--region"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare several GPU options for the same workload."""
    try:
        spec = _scenario_from_flags(
            scenario,
            users,
            model,
            quantization,
            context,
            concurrency,
            None,
            ha,
            region,
            512,
            256,
            20.0,
        )
        ids = [part.strip() for part in gpus.split(",") if part.strip()]
        if not ids:
            raise ValueError("Provide at least one GPU id in --gpus.")
        results = compare_gpus(spec, ids)
    except (KeyError, ValueError, RuntimeError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if json_out:
        console.print_json(json.dumps([item.to_dict() for item in results]))
        return
    table = Table(title=f"Compare GPUs for {results[0].model.name}")
    table.add_column("GPU", no_wrap=True)
    table.add_column("TP", justify="right")
    table.add_column("GPUs", justify="right")
    table.add_column("Servers", justify="right")
    table.add_column("VRAM/GPU", justify="right")
    table.add_column("tok/s/user", justify="right")
    table.add_column("TTFT ms", justify="right")
    table.add_column("kW", justify="right")
    table.add_column("Capex USD")
    for item in results:
        table.add_row(
            item.gpu.id,
            str(item.replica.tensor_parallel),
            str(item.gpu_count),
            str(item.servers),
            f"{item.replica.vram.per_gpu_gb:.1f} GiB",
            f"{item.replica.throughput.per_user_decode_tokens_per_s:.1f}",
            f"{item.replica.throughput.ttft_ms:.0f}",
            f"{item.power.rack_kw:.1f}",
            f"{item.cost.capex.low:,.0f}–{item.cost.capex.high:,.0f}",
        )
    console.print(table)


@app.command()
def plan(
    scenario: Path | None = typer.Option(None, "--scenario", "-s"),
    users: int | None = typer.Option(None, "--users", "-u"),
    model: str | None = typer.Option(None, "--model", "-m"),
    quantization: str = typer.Option("int4", "--quantization", "--quant", "-q"),
    context: int = typer.Option(8192, "--context", "-c"),
    concurrency: int | None = typer.Option(None, "--concurrency"),
    gpu: str | None = typer.Option(None, "--gpu", "-g"),
    ha: bool = typer.Option(True, "--ha/--no-ha"),
    region: str = typer.Option("us", "--region"),
    output: Path = typer.Option(Path("deployment-plan.md"), "--output", "-o"),
    fmt: str = typer.Option("markdown", "--format", "-f", help="markdown | json"),
    json_out: bool = typer.Option(False, "--json", help="Write JSON regardless of --format."),
) -> None:
    """Write a Markdown or JSON deployment plan."""
    try:
        spec = _scenario_from_flags(
            scenario,
            users,
            model,
            quantization,
            context,
            concurrency,
            gpu,
            ha,
            region,
            512,
            256,
            20.0,
        )
        result = size_deployment(spec)
    except (KeyError, ValueError, RuntimeError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    use_json = json_out or fmt.lower() == "json" or output.suffix.lower() == ".json"
    text = render_json(result) if use_json else render_markdown(result)
    output.write_text(text, encoding="utf-8")
    console.print(f"Wrote {output}")


@app.command("quants")
def quants_cmd() -> None:
    """List supported quantization formats."""
    table = Table(title="Quantizations")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Bits/weight", justify="right")
    table.add_column("Bytes/param", justify="right")
    for quant in list_quantizations():
        table.add_row(
            quant.id,
            quant.name,
            f"{quant.bits_per_weight:g}",
            f"{quant.bytes_per_param:.3f}",
        )
    console.print(table)
