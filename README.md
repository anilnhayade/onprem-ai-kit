# onprem-ai-kit

**Size and plan a private LLM deployment from users and models to GPUs, power, HA, and cost.**

[![CI](https://github.com/anilnhayade/onprem-ai-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/anilnhayade/onprem-ai-kit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/onprem-ai-kit.svg)](https://pypi.org/project/onprem-ai-kit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-brightgreen.svg)](pyproject.toml)

VRAM calculators stop at “will this model fit?”. onprem-ai-kit starts from a user count and ends with a GPU type, replica layout, rack power, cooling, N+1 servers, and an exportable plan. Built for freelancers, small agencies, and enterprise or government IT teams in the US, Europe, India, and the GCC who must keep inference on their own hardware.

<p align="center">
  <img src="docs/demo.gif" alt="Terminal demo: list models, size a 200-seat legal firm, compare GPUs, write a plan" width="900">
</p>

<p align="center"><sub>Invented scenario. Reproduce with <code>vhs docs/demo.tape</code>.</sub></p>

## 30-second quickstart

```bash
pipx install onprem-ai-kit
# or: uvx onprem-ai-kit size --users 200 --model llama-3.1-70b --quant int4 --context 8192
onprem-ai-kit size --users 200 --model llama-3.1-70b --quant int4 --context 8192 --gpu h100-sxm
```

Until the package is published, install from this repository:

```bash
git clone https://github.com/anilnhayade/onprem-ai-kit.git
cd onprem-ai-kit
python -m pip install -e .
onprem-ai-kit size --scenario examples/legal-firm-200.yaml
```

Write a plan:

```bash
onprem-ai-kit plan --scenario examples/legal-firm-200.yaml --output legal-plan.md
onprem-ai-kit compare --scenario examples/legal-firm-200.yaml --gpus h100-sxm,h200-sxm,l40s,mi300x
```

A static browser demo lives in [`web/`](web/). It runs the same Python core through Pyodide. GitHub Pages can host it after the owner enables Pages.

## Sample output

Invented 200-seat legal firm, Llama 3.1 70B INT4, 8k context, H100 SXM:

```
Users / concurrency       200 / 24
GPU                       NVIDIA H100 SXM
Tensor parallel           2
Replicas                  1
GPU count (incl. HA)      4
Servers (incl. HA)        2
Weights                   36.14 GiB
KV cache                  60.00 GiB
Overhead                  18.72 GiB
VRAM total / replica      114.86 GiB
Decode tokens/sec         728.2
Per-user tokens/sec       30.34
TTFT                      245.5 ms
Rack power                8.96 kW
Cooling                   30,572 BTU/hr
Capex (illustrative)      $260,000 – $460,000
```

KV cache dominates this run: 24 concurrent 8k sequences on a 70B GQA model. The formulas are in [docs/methodology.md](docs/methodology.md).

## How it compares

Checked against the public README of [LLM-VRAM-Quant-Calculator](https://github.com/MockingbirdSqueeze/LLM-VRAM-Quant-Calculator) (~20 stars, December 2026) and typical VRAM-only web calculators.

| | onprem-ai-kit | LLM-VRAM-Quant-Calculator | Typical VRAM web calculator |
| --- | --- | --- | --- |
| Weight + KV + overhead | Yes | Yes, VRAM and context | Often yes |
| Starts from users / concurrency | Yes | No | Rarely |
| GPU type and count | Yes, catalog + auto-pick | Fit against a card you already have | Sometimes a GPU list |
| Tokens/sec and latency | Yes, bandwidth / compute estimates | No | Rarely |
| Servers, rack kW, cooling BTU/hr | Yes | No | No |
| N+1 HA layout | Yes | No | No |
| Capex / opex ranges | Yes, labelled illustrative | No | No |
| Exportable Markdown / JSON plan | Yes | No | No |
| CLI + YAML scenarios | Yes | Windows GUI | Browser form |
| Runs offline | Yes | Yes | Usually yes |

Use a VRAM calculator if you already own a GPU and only need a fit check. Use onprem-ai-kit when you have to buy, power, and staff a private deployment.

## CLI

| Command | Purpose |
| --- | --- |
| `size` | Size from flags or a YAML scenario. `--json` for machines. |
| `models` | List the open-weight catalog. |
| `gpus` | List the GPU catalog. Prices are illustrative. |
| `compare` | Several GPUs side by side for one workload. |
| `plan` | Write Markdown or JSON: BOM, power, HA, rollout, caveats. |
| `quants` | List quantization formats. |

Scenario files for three invented deployments are in [`examples/`](examples/).

## Catalogs

Models: Llama 3.x 8B/70B/405B, Qwen2.5 7B/32B/72B, Mistral 7B, Mixtral 8x7B/8x22B, DeepSeek-R1 distills, DeepSeek-V3/R1, Gemma 2/3.

GPUs: H100 SXM/PCIe, H200, B200, L40S, A100 80GB, RTX 6000 Ada, RTX 4090, RTX 5090, MI300X.

Quantizations: fp16/bf16, fp8, int8, int4/awq/gptq, GGUF Q4_K_M and Q8_0.

## Accuracy disclaimer

Every figure is a **planning estimate**. Real engines differ: paged attention, prefix cache, chunked prefill, CUDA graphs, and scheduler settings all move VRAM and tokens/sec. Price ranges are illustrative, not quotes. Measure on the target stack before you buy hardware. This tool does not certify regulatory compliance.

## FAQ

**Does this replace a benchmark?**  
No. It narrows the hardware shortlist. Run the model on the chosen GPU with your context and concurrency before you sign a purchase order.

**Why is KV cache so large in the legal-firm sample?**  
KV grows with concurrency × context. 24 sequences at 8k tokens on Llama 3.1 70B is 60 GiB of FP16 KV, larger than the INT4 weights.

**Are the dollar figures quotes?**  
No. They are labelled illustrative ranges so a plan has an order of magnitude. Replace them with your reseller numbers.

**Can I use this on an air-gapped network?**  
Yes. The CLI and catalogs are local. The browser demo needs Pyodide from a CDN unless you vendor it.

**Does auto-pick always choose the cheapest GPU?**  
It prefers a GPU that meets the per-user tokens/sec target, then a lower illustrative cost. Override with `--gpu`.

**Is consumer hardware supported?**  
RTX 4090 and 5090 are in the catalog for labs and small agencies. They are a poor fit for 24/7 multi-tenant serving.

## Roadmap

- Multi-node tensor parallel
- Measured efficiency profiles for vLLM, llama.cpp, and TensorRT-LLM
- More models (Llama 4, Qwen3, Phi)
- Optional electricity tariffs by country
- Vendored Pyodide for fully offline Pages hosting

## Launch status

This repository is **v0.1.0** and is not published to PyPI yet. The PyPI badge stays empty until the first trusted-publish tag. Release steps are in [RELEASING.md](RELEASING.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [docs/good-first-issues.md](docs/good-first-issues.md).

## License

MIT © 2026 Anil Nhayade
