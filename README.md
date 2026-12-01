<div align="center" id="logo">
<img src="docs/assets/atom_logo.png" alt="logo" width="400" margin="10px"></img>

[![CI](https://github.com/ROCm/ATOM/actions/workflows/atom-test.yaml/badge.svg)](https://github.com/ROCm/ATOM/actions/workflows/atom-test.yaml)
[![Benchmark](https://github.com/ROCm/ATOM/actions/workflows/atom-benchmark.yaml/badge.svg)](https://github.com/ROCm/ATOM/actions/workflows/atom-benchmark.yaml)
[![Dashboard](https://img.shields.io/badge/Performance-Dashboard-blue)](https://rocm.github.io/ATOM/benchmark-dashboard/)

</div>

--------------------------------------------------------------------------------

**ATOM** (AiTer Optimized Model) is a lightweight vLLM-like implementation, focusing on integration and optimization based on [AITER](https://github.com/ROCm/aiter).

## 📢 News

- **[2026/12]** ATOM now supports **GLM-OCR** (`GlmOcrForConditionalGeneration`, image input) and **WeMM-Video** (`WeMMVideoForConditionalGeneration`, image, audio and video input) on the native engine and OpenAI-compatible chat API. See the [GLM-OCR recipe](recipes/GLM-OCR.md) and the [WeMM-Video recipe](recipes/WeMM-Video.md).
- **[2026/12]** Qwen3.5 fixes: the vision encoder attends within each frame (multi-image and video requests were wrong), and a tied `lm_head` (Qwen3.5-4B) is a `ParallelLMHead` again.
- **[2026/12]** gfx1201 (RX 9070 XT): greedy decoding and Qwen3.5's `GemmaRMSNorm` now fall back from the CDNA-only aiter kernels automatically (`ATOM_ENABLE_AITER_FUSED_QK_GEMMA_RMSNORM`, `ATOM_ENABLE_AITER_FUSED_GEMMA_RMSNORM_GROUP_QUANT`).
- **[2026/11] Featured ROCm Blog:** [FlyDSL Mono Kernels for High-Interactivity LLM Serving in ATOM](https://rocm.blogs.amd.com/software-tools-optimization/flydsl-mono-atom/README.html) shows how ATOM brings FlyDSL mono kernels into decode for GLM-5.2, Kimi-K3, DeepSeek-V4.1, and MiniMax-M3, fusing a layer's stages so weight loads, ready outputs, and reductions overlap. On MI355X, MiniMax-M3 at TP4 and batch 1 moves from 11.47 ms per decode step with separate kernels to 7.00 ms with FlyDSL Mono (1.64x), and to 6.26 ms with indexer context parallelism (1.83x); DeepSeek-V4.1-Flash in vLLM at TP2 and concurrency 1 raises 90th-percentile interactivity from 318.1 to 429.1 tokens/s/user (1.35x). See [shared FlyDSL mono decode](atom/mono/).
- **[2026/11] Featured KVCache.AI Blog:** [ATOM Meets Mooncake: A Shared KV Pool for Agentic Serving on AMD Instinct GPUs](https://kvcache.ai/blog/atom-meets-mooncake/) shows how ATOM, serving agentic workloads with P/D disaggregation, pools the prefill and decode sides' host memory into one KV pool with Mooncake Store. On one 8x MI355X server ATOM serves around a hundred concurrent agent sessions at about 44K tokens/s per GPU and reuses over 95% of prompt tokens; on four MI350X servers at NeuroSpark AI, one shared pool reaches up to about 2x the throughput of per-server pools. See [Mooncake Store offload](atom/kv_transfer/offload/README.md#mooncake-store-offload-without-lmcache-mooncake_store).
- **[2026/08]** ATOM now supports **Qwen3.8** (`Qwen3_5MoeForCausalLM`, text-only MoE). The [amd/Qwen3.8-2.4T-A95B-Quark-MXFP4](https://huggingface.co/amd/Qwen3.8-2.4T-A95B-Quark-MXFP4) checkpoint, whose MoE (expert) weights are quantized to MXFP4, runs directly on a single 8-rank MI355 machine.
- **[2026/07] Featured AMD Developer Article:** [Day 0 Kimi-K3 Inference Deployment with ATOM on AMD Instinct MI355X GPUs](https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-on-amd-instinct-gpus.html) walks through Day 0 deployment of the 2.78T-parameter Kimi-K3 (KDA + Gated MLA) on a single 8x MI355X node with TP8 — why the ~1.56 TB checkpoint fits, how the weights are distributed under TP8, and how to bring the model up with ATOM and run a minimal correctness check. See [Kimi-K3 recipe](recipes/Kimi-K3.md).
- **[2026/07]** ATOM now supports **DeepSeek-V4-Pro DSpark** speculative decoding — a semi-autoregressive block drafter (parallel backbone + Markov head + confidence head) with confidence-scheduled ragged verification, FP8 KV cache, DP attention, and PIECEWISE CUDA graphs. See [DSpark recipe](recipes/DSpark.md).
- **[2026/06]** ATOM now supports **MiniMax-M3** inference on the native OpenAI-compatible server path, including MXFP4/MXFP8 checkpoints, FP8 KV cache, and EAGLE3 speculative decoding. See [MiniMax-M3 recipe](recipes/MiniMax-M3.md).
- **[2026/06] Featured ROCm Blog:** [DP Attention and TBO for DeepSeek-V4 on MI355X](https://rocm.blogs.amd.com/software-tools-optimization/atom-optimiztion/README.html) highlights how ATOM optimizes DeepSeek-V4 inference on AMD Instinct MI355X GPUs with DP Attention using all-gather/reduce-scatter and Two-Batch Overlap, achieving strongly competitive DeepSeek-V4 inference performance.
- **[2026/06] Featured ROCm Blog:** [ATOMesh: Unlocking AMD Hardware for Scalable LLM Serving](https://rocm.blogs.amd.com/software-tools-optimization/atomesh-inference/README.html) explains how ATOMesh orchestrates distributed inference on AMD GPUs with ATOM, AITER, MORI, and RCCL.
- **[2026/06] Featured ROCm Blog:** [ATOM: Unlocking Extreme AMD Instinct Inference with Software-Hardware Co-Optimization](https://rocm.blogs.amd.com/software-tools-optimization/atom-inference-engine/README.html) covers ATOM architecture, feature scope, model coverage, and benchmark dashboard usage.
- **[2026/06]** Experimental **Navi 4 (RDNA4 / gfx1201)** support — AMD Radeon RX 9070 / RX 9070 XT and Radeon AI PRO R9700. See the [Qwen3-8B-FP8](recipes/Qwen3-8B-FP8.md) and [Ministral-3-8B](recipes/Ministral-3-8B.md) recipes.
- **[2026/06]** ATOM now supports **GLM-5.2** (`glm_moe_dsa`) in FP8, including the new **IndexShare** DSA schedule (shared layers reuse the preceding full layer's indexer). See [GLM-5.2 recipe](recipes/GLM-5.md#glm-52-indexshare).
- **[2026/05] Featured ROCm Blog:** [vLLM-ATOM: Unlocking Native AMD Performance in the vLLM Ecosystem](https://rocm.blogs.amd.com/software-tools-optimization/vllm-atom/README.html) shows how ATOM integrates with vLLM as an AMD-optimized plugin path.
- **[2026/05]** ATOM now supports **Qwen3.5 multimodal image+text inference** on the native engine and OpenAI-compatible chat API. See [Qwen3.5 multimodal recipe](recipes/Qwen3.5_multimodel.md).
- **[2026/05]** ATOM now supports **online quantization** — re-quantize unquantized or FP8-block source checkpoints to PTPC-FP8 / MXFP4 mixed precision at load time via `--online_quant_config`, no offline re-packing required. See [online quantization guide](docs/online_quantization_guide.md).
- **[2026/05]** [Dissecting DeepSeek V4 Compressor](https://rocm.github.io/ATOM/dissecting_dsv4_compressor) — interactive animation visualizing how the CSA/HCA compressor state cache works (overlap mechanism, prefill vs decode, bulk compression vs sequential accumulation).
- **[2026/05]** **DeepSeek V4-Pro PD disaggregation** — Prefill/Decode separation now supports DeepSeek V4-Pro with Mooncake RDMA KV cache transfer. See [V4 recipe](recipes/DeepSeek-V4.md#pd-disaggregation-with-mooncake-prefill-decode-separation) and [PD guide](recipes/pd_disaggregation_guide.md).
- **[2026/05]** ATOM now supports **Prefill/Decode (P/D) disaggregation** with [Mooncake](https://github.com/kvcache-ai/Mooncake) RDMA push-mode KV cache transfer. See [PD disaggregation guide](recipes/pd_disaggregation_guide.md).
- **[2026/03]** ATOM now supports **Prefill/Decode (P/D) disaggregation** — run prefill and decode on separate GPU nodes with RDMA-based KV cache transfer via [MORI-IO](https://github.com/ROCm/mori). See [disaggregation docs](atom/kv_transfer/disaggregation/README.md).

## 🚀 Features

- **ROCm Optimized**: Built on AMD's ROCm platform with [AITER](https://github.com/ROCm/aiter) kernels (ASM, CK, Triton)
- **OpenAI-Compatible API**: Drop-in server with `/v1/chat/completions` and `/v1/completions` endpoints
- **Piecewise torch.compile**: 4 compilation levels with CUDA graph capture for low-latency decode
- **Multi-GPU Parallelism**: Tensor parallelism (TP), data parallelism (DP), and expert parallelism (EP) with MORI all-to-all
- **Two-Batch Overlap (TBO)**: Following [DeepSeek's system design](https://arxiv.org/abs/2501.12948), TBO splits each batch into two micro-batches and pipelines them across compute and communication streams. Effectively hiding expert-parallel communication latency and reducing peak memory usage. See [recipe](recipes/TBO.md)
- **Quantization**: FP8, MXFP4, INT8, INT4 with auto-detection from HuggingFace configs
- **Speculative Decoding**: Multi-Token Prediction (MTP) with EAGLE proposer
- **Prefix Caching**: xxhash64-based KV cache block sharing across sequences

### Supported Models

| Model Family | HF Architecture | Dense/MoE | Notes |
|---|---|---|---|
| [Llama](https://huggingface.co/meta-llama) | `LlamaForCausalLM` | Dense | Llama 2, Llama 3, Llama 3.1 |
| [Qwen3](https://huggingface.co/Qwen) | `Qwen3ForCausalLM` | Dense | |
| [Qwen3-MoE](https://huggingface.co/Qwen) | `Qwen3MoeForCausalLM` | MoE | 128 experts, top-8 routing |
| [Qwen3-Next](https://huggingface.co/Qwen) | `Qwen3NextForCausalLM` | MoE | Hybrid full attention + Gated DeltaNet |
| [Qwen3.8](https://huggingface.co/amd/Qwen3.8-2.4T-A95B-Quark-MXFP4) | `Qwen3_5MoeForCausalLM` | MoE | 2.4T total / A95B active, 512 experts top-10, hybrid full attention + Gated DeltaNet, 1-layer MTP. MXFP4 MoE weights |
| [DeepSeek V2/V3](https://huggingface.co/deepseek-ai) | `DeepseekV3ForCausalLM` | MoE | MLA attention, MTP speculative decoding |
| [Mixtral](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) | `MixtralForCausalLM` | MoE | 8 experts, top-2 routing |
| [GLM-4-MoE](https://huggingface.co/THUDM) | `Glm4MoeForCausalLM` | MoE | |
| [GLM-5 / GLM-5.2](https://huggingface.co/zai-org/GLM-5.2-FP8) | `GlmMoeDsaForCausalLM` | MoE | MLA + DSA sparse attention, similar to DeepSeek V3.2; GLM-5.2 adds IndexShare. See [recipe](recipes/GLM-5.md) |
| [GPT-OSS](https://huggingface.co/openai) | `GptOssForCausalLM` | MoE | Sliding window + attention sinks |
| [Kimi-K2](https://huggingface.co/moonshotai/Kimi-K2-Thinking) | via `--trust-remote-code` | MoE | See [recipe](recipes/Kimi-K2-Thinking.md) |
| [MiMo V2/V2.5](https://huggingface.co/XiaomiMiMo) | `MiMoV2ForCausalLM` | MoE | Hybrid full + SWA attention, 3-layer MTP. See [recipe](recipes/MiMo-V2.md) |
| [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | `GlmOcrForConditionalGeneration` | Dense | Image input. See [recipe](recipes/GLM-OCR.md) |
| [WeMM-Video](https://huggingface.co/tencent/WeMM-Video-4B) | `WeMMVideoForConditionalGeneration` | Dense | Image, audio and video input; Qwen3.5-4B based. See [recipe](recipes/WeMM-Video.md) |

## 📋 Requirements

- AMD GPU with ROCm support
- Docker

## 🛠️ Installation

### Option A: Nightly Image (Recommended)

Pre-built image with AITER + ATOM ready to use:

```bash
docker pull rocm/atom-dev:latest

docker run -it --network=host \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -v $HOME:/home/$USER \
  -v /mnt:/mnt \
  -v /data:/data \
  --shm-size=16G \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  rocm/atom-dev:latest
```

### Option B: Build from Base ROCm Image

#### 1. Pull and run the base image

```bash
docker pull rocm/pytorch:rocm7.0.2_ubuntu24.04_py3.12_pytorch_release_2.8.0

docker run -it --network=host \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -v $HOME:/home/$USER \
  -v /mnt:/mnt \
  -v /data:/data \
  --shm-size=16G \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  rocm/pytorch:rocm7.0.2_ubuntu24.04_py3.12_pytorch_release_2.8.0
```

#### 2. Install AITER and ATOM inside the container

```bash
pip install amd-aiter
git clone https://github.com/ROCm/ATOM.git && pip install ./ATOM
```

## 💡 Usage

### Basic Example

Before running the example, please install ninja and the Hugging Face CLI, and log in to your account.
```bash
pip install ninja
pip install -U "huggingface_hub"
hf auth login
```

The default optimization level is 3 (piecewise torch.compile with CUDA graphs).

```bash
python -m atom.examples.simple_inference --model meta-llama/Meta-Llama-3-8B --kv-cache-dtype fp8
```

> **Note:** First-time execution may take approximately 10 minutes for model compilation.

> **Flags accept both spellings:** every long flag can be written kebab-case or
> snake_case interchangeably (e.g. `--kv-cache-dtype` == `--kv_cache_dtype`).

### Serving

Start an OpenAI-compatible server:

```bash
# Single GPU
python -m atom.entrypoints.openai_server --model Qwen/Qwen3-0.6B --kv-cache-dtype fp8

# Multi-GPU with tensor parallelism
python -m atom.entrypoints.openai_server --model deepseek-ai/DeepSeek-R1 --kv-cache-dtype fp8 -tp 8

# With MTP speculative decoding
python -m atom.entrypoints.openai_server --model deepseek-ai/DeepSeek-R1 --kv-cache-dtype fp8 -tp 8 \
  --method mtp --num-speculative-tokens 3
```

## 📊 Performance

### Live Benchmark Dashboard

**[rocm.github.io/ATOM/benchmark-dashboard](https://rocm.github.io/ATOM/benchmark-dashboard/)**

The dashboard tracks nightly performance across models and configurations:

- **Interactive vs Throughput** — tok/s/user vs tok/s/gpu tradeoff across concurrency levels
- **Throughput & Latency trends** — Output throughput, TTFT, TPOT over time, grouped by model
- **Regression detection** — Automatic alerts when throughput drops >5% or latency increases >10%
- **Profiler trace collection** — On regression, automatically re-runs with PyTorch profiler and uploads traces

Models tracked: DeepSeek-R1-0528 (FP8 & MTP3), GLM-5-FP8, gpt-oss-120b

### Online Serving Throughput

![DS R1 Performance](./docs/assets/ds_r1_performance.png)

For more information, visit [InferenceX](https://inferencex.semianalysis.com/).

### Benchmarking

Run an online throughput benchmark against a running server:

```bash
python -m atom.benchmarks.benchmark_serving \
  --model=deepseek-ai/DeepSeek-R1 --backend=vllm --base-url=http://localhost:8000 \
  --dataset-name=random \
  --random-input-len=1024 --random-output-len=1024 \
  --random-range-ratio=0.8 \
  --num-prompts=1280 --max-concurrency=128 \
  --request-rate=inf --ignore-eos \
  --save-result --percentile-metrics="ttft,tpot,itl,e2el"
```

### Profiling & Trace Analysis

#### Collect a Trace

Launch the server with `--torch-profiler-dir` and `--mark-trace`:

```bash
python -m atom.entrypoints.openai_server \
  --model deepseek-ai/DeepSeek-R1 --kv-cache-dtype fp8 -tp 8 \
  --torch-profiler-dir ./trace --mark-trace
```

Collect traces via benchmark `--profile` flag (auto start/stop):

```bash
python -m atom.benchmarks.benchmark_serving \
  --model=deepseek-ai/DeepSeek-R1 --backend=vllm --base-url=http://localhost:8000 \
  --dataset-name=random --random-input-len=1024 --random-output-len=1024 \
  --num-prompts=128 --max-concurrency=128 \
  --request-rate=inf --ignore-eos --profile
```

Or control profiling manually on a running server:

```bash
curl -X POST http://127.0.0.1:8000/start_profile
# ... run your workload ...
curl -X POST http://127.0.0.1:8000/stop_profile
```

#### Analyze the Trace

```bash
# Kernel breakdown per layer → Excel
python tools/parse_trace.py ./trace/rank_0/DeepSeek-R1_ts_*.json.gz

# Performance summary → Markdown report
python tools/analyze_trace_summary.py ./trace/rank_0/DeepSeek-R1_ts_*.json.gz
```

| Output | Description |
|---|---|
| `prefill_breakdown.xlsx` | Per-kernel duration, call count, pct%, module grouping, cross-layer averages |
| `decode_breakdown.xlsx` | Same for decode phase, with CUDAGraph kernel mapping |
| `performance_summary.md` | Prefill/decode/draft step timing, iteration breakdown |

### Accuracy Validation

```bash
pip install lm-eval[api]

# Start server, then run evaluation
lm_eval --model local-completions \
  --model_args model=meta-llama/Meta-Llama-3-8B,base_url=http://localhost:8000/v1/completions,num_concurrent=64,max_retries=3,tokenized_requests=False \
  --tasks gsm8k --num_fewshot 5
```

## 📚 Documentation

**Full documentation: [rocm.docs.amd.com/projects/atom/en/latest/](https://rocm.docs.amd.com/projects/atom/en/latest/)**

| Topic | Description | Guide |
|---|---|---|
| Architecture | System overview, request lifecycle, component design | [Architecture Guide](docs/architecture_guide.md) |
| Configuration | Config classes, CLI arguments, environment variables | [Configuration Guide](docs/configuration_guide.md) |
| Model Support | Supported models, weight loading, adding new architectures | [Model Support Guide](docs/model_support_guide.md) |
| Model Operations | AITER kernel integration, linear/attention/MoE/norm wrappers | [Model Ops Guide](docs/model_ops_guide.md) |
| Scheduling & KV Cache | Batch scheduling, block allocation, prefix caching | [Scheduling Guide](docs/scheduling_kv_cache_guide.md) |
| Compilation | torch.compile levels, CUDA graphs, piecewise compilation | [Compilation Guide](docs/compilation_cudagraph_guide.md) |
| Distributed | Tensor/data/expert parallelism, multi-GPU deployment | [Distributed Guide](docs/distributed_guide.md) |
| Serving & Benchmarks | OpenAI API server, benchmarking, profiling, speculative decoding | [Serving Guide](docs/serving_benchmarking_guide.md) |
| Observability (experimental) | Opt-in request tracing, configuration and test tools | [OpenTelemetry Guide](docs/observability/README.md) |
| Environment Variables | All `ATOM_*` variable definitions | [Env Vars](docs/environment_variables.md) |

**Deployment Recipes:**

- [DeepSeek-V4.1-Flash AgentX](recipes/DeepSeek-V4.1-Flash-Agentic.md) — per-concurrency TP2/TP4/DTP2/DEP2 settings, DSpark5, fixed AL=3.51 benchmark commands matching the InferenceX config
- [DeepSeek-R1](recipes/DeepSeek-R1.md) — FP8/MXFP4 with MTP speculative decoding on 8 GPUs
- [Qwen3-235B-A22B](recipes/Qwen3-235b.md) — TP8 + EP with FP8 KV cache
- [Qwen3-Next](recipes/Qwen3-Next.md) — Hybrid GDN + MoE architecture
- [Qwen3.8-Flash-Next](recipes/Qwen3.8-Flash-Next.md) — Hybrid GDN + sparse attention (QSA) + n-gram memory, multimodal;
- [GLM-OCR](recipes/GLM-OCR.md) — document OCR on one 16 GB card (bf16)
- [WeMM-Video](recipes/WeMM-Video.md) — image, audio and video input (FP8 and BF16)
- [Kimi-K2-Thinking](recipes/Kimi-K2-Thinking.md) — MXFP4 MoE on 4 GPUs
- [GLM-5](recipes/GLM-5.md) — FP8 MoE with MLA on 8 GPUs
- [GPT-OSS-120B](recipes/GPT-OSS.md) — Single GPU or DP+EP on 2 GPUs
- [TBO (Two-Batch Overlap)](recipes/TBO.md) — Compute-communication overlap for MoE models with DP attention
- [PD Disaggregation (Mooncake)](recipes/pd_disaggregation_guide.md) — Prefill/Decode separation with RDMA KV cache transfer (DeepSeek-R1, DeepSeek-V4-Pro)

**Framework Integration:**

- [vLLM Plugin Backend](docs/vllm_plugin_backend_guide.md) — ATOM as the out-of-tree plugin backend for vLLM

## Acknowledgements

This project was adapted from [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).

## Support & Reporting Issues

We welcome issues and contributions! Please use the GitHub Issues page to report bugs or request features: https://github.com/ROCm/ATOM/issues
