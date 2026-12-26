# Methodology

onprem-ai-kit uses transparent planning formulas. Every number in a `size` or `plan` run can be recomputed from the catalog fields and the equations below. These are **estimates**, not measurements from a live serving engine.

## Sources

### Model architecture

Layer counts, hidden sizes, attention heads, and KV heads come from public model cards and `config.json` files:

- Llama 3.1 / 3.3: [Meta Llama 3.1 model card](https://huggingface.co/meta-llama/Llama-3.1-70B), Grattafiori et al., *The Llama 3 Herd of Models*, 2024.
- Qwen2.5: [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) and the Qwen Hugging Face cards.
- Mistral 7B and Mixtral: Jiang et al., Mistral 7B (2023) and Mixtral of Experts (2024).
- DeepSeek-V3 / R1: [DeepSeek-V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3) (`kv_lora_rank=512`, `qk_rope_head_dim=64`, 61 layers). Distills reuse the Llama or Qwen student architecture named on the model card.
- Gemma 2 / 3: Google Gemma model cards. Gemma stores `head_dim` independently of `hidden_size / heads`, so the catalog records `head_dim` explicitly.

### GPU hardware

VRAM, memory bandwidth, dense tensor TFLOPS, and TDP come from vendor datasheets:

- NVIDIA H100, H200, B200, L40S, A100, RTX 6000 Ada, RTX 4090, RTX 5090 datasheets and architecture whitepapers.
- AMD Instinct MI300X datasheet.

Dense TFLOPS are used, not the sparse (2:4) figures printed on many NVIDIA sheets. Sparse peaks assume a pruned model and are not a planning default.

GPU **price ranges are illustrative** street/OEM bands for order-of-magnitude capex. They are not quotes.

### Serving math

- KV cache layout: Pope et al., *Efficiently Scaling Transformer Inference*, 2022; Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- Grouped-query attention: Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023.
- Multi-head latent attention: DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024.
- GGUF Q4_K_M ≈ 4.85 bits/weight and Q8_0 ≈ 8.5 bits/weight: llama.cpp / GGUF community measurements of stored size, not the nominal 4-bit or 8-bit width.
- Watts to BTU/hr: 1 W = 3.412 BTU/hr (standard unit conversion).

## Weight memory

```
weight_bytes = total_params * (bits_per_weight / 8) * overhead_factor
```

| Format | bits/weight | overhead | bytes/param |
| --- | ---: | ---: | ---: |
| fp16 / bf16 | 16 | 1.00 | 2.000 |
| fp8 | 8 | 1.00 | 1.000 |
| int8 | 8 | 1.05 | 1.050 |
| int4 / awq / gptq | 4 | 1.10 | 0.550 |
| GGUF Q4_K_M | 4.85 | 1.00 | 0.606 |
| GGUF Q8_0 | 8.5 | 1.00 | 1.063 |

MoE models store **total** parameters. Decode bandwidth uses **active** parameters.

## KV cache

GQA / MHA, one token, one sequence:

```
kv_bytes_per_token = 2 * layers * kv_heads * head_dim * kv_element_bytes
```

The leading 2 is key and value. Default `kv_element_bytes` is 2 (FP16), even when weights are quantized.

Worked example, Llama 3.1 70B, FP16 KV:

```
2 * 80 * 8 * 128 * 2 = 327,680 bytes/token
```

At 8,192 context and 24 concurrent sequences:

```
327,680 * 8192 * 24 = 64,424,509,440 bytes ≈ 60.00 GiB
```

MLA (DeepSeek-V3 / R1) stores a compressed latent instead of per-head K and V:

```
kv_bytes_per_token = layers * (kv_lora_rank + qk_rope_head_dim) * kv_element_bytes
```

DeepSeek-V3: `61 * (512 + 64) * 2 = 70,272` bytes/token.

Total KV cache:

```
kv_cache_bytes = kv_bytes_per_token * context_length * concurrency
```

## Activations, runtime, fragmentation

```
activation_bytes = min(concurrency * context * hidden_size * 2 * 4, 8 GiB * concurrency)
runtime_overhead = 1.25 GiB
fragmentation = 5% of (weights + KV + activations + runtime)
total = weights + KV + activations + runtime + fragmentation
```

The activation term is a planning workspace, not a trace of a specific kernel. Chunked prefill and paged attention change the real figure.

Usable VRAM defaults to 90% of the catalog capacity (`gpu_memory_utilization`).

Tensor parallel is the smallest power of two that fits `total` into `usable_vram * tp`.

## Throughput and latency

Decode is treated as memory-bandwidth bound:

```
bytes_per_step = active_weight_bytes + kv_bytes_per_token * context * batch
effective_bw = bandwidth * 0.55 * tp * 0.85^(log2(tp))
decode_tokens_per_s = batch / (bytes_per_step / effective_bw)
```

Prefill is treated as compute bound:

```
flops_per_token = 2 * active_params
prefill_tokens_per_s = dense_tflops * 1e12 * 0.35 * tp_scale / flops_per_token
```

FP8 uses the GPU FP8 TFLOPS when the catalog lists a non-zero value. A100 has no native FP8, so FP8 prefill falls back to FP16 TFLOPS.

```
TTFT = prompt_tokens / prefill_tokens_per_s
ITL = 1 / per_user_decode_tokens_per_s
end_to_end = TTFT + output_tokens * ITL
```

Default prompt is 512 tokens and default output is 256 tokens. Efficiency factors (0.55 memory, 0.35 compute, 0.85 per TP doubling) are planning defaults. A tuned vLLM or TensorRT-LLM deployment can land well above or below these numbers.

If per-user decode is below `--target-tps` (default 20), the sizer adds replicas and splits concurrency.

## Concurrency

If `--concurrency` is omitted:

```
concurrency = max(1, ceil(users * 0.10))
```

Ten percent is a chat-style default. A helpdesk with short turns may be higher; a batch summariser may be lower. Set concurrency explicitly when you know it.

## Servers, power, cooling

```
active_servers = ceil(replica_gpus / max_gpus_per_server)
HA servers = active_servers + 1     # when HA is on
IT_watts = gpu_count * TDP + servers * host_overhead
facility_watts = IT_watts * PUE
rack_kW = facility_watts / 1000
cooling_BTU_hr = facility_watts * 3.412
```

Default PUE is 1.40. Host overhead is 1,800 W for SXM/OAM nodes, 900 W for PCIe servers, and 350 W for a workstation. HA spare GPUs are included in the powered count.

## Cost

Capex is GPU count times the catalog price range, plus a chassis band by form factor. Annual power opex is:

```
kWh = facility_kW * 8760 * 0.70 utilization
opex = kWh * regional_tariff * [0.8, 1.2]
```

Regional tariffs are planning defaults: US $0.12, EU $0.25, India $0.08, GCC $0.08 per kWh. Three-year TCO is capex plus three years of power opex. Staff, support contracts, networking, and building work are **not** included.

## What this does not model

- Multi-node tensor parallel
- Prefix caching, speculative decoding, or continuous-batching schedulers
- CPU offload and NVMe swap
- Network storage of weights
- Regulatory certification
- Real vendor quotes
