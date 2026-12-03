# Training Backends

Lumen manages the quantized training lifecycle and delegates parallelism, optimizer execution and data loading to the training backend. The same `LumenConfig` semantics apply on each backend.

| Backend | Integration | Parallelism | Use |
|---|---|---|---|
| **Megatron-LM** | Spec patching through `lumen/models/megatron.py`; FP8 parameter and gradient buffers aligned with the distributed optimizer; a patch registry for Megatron source and runtime changes | TP / PP / DP / EP, sequence parallelism | Large-scale pretraining, MoE, DeepSeek-V4 |
| **PyTorch FSDP / FSDP2** | `lumen/models/fsdp.py`: FP8 or packed-FP4 parameter all-gather, FP8 parameter storage, optimizer hooks | Full / grad-op sharding, DP × EP for MoE | Hugging Face models, LoRA SFT, Qwen3-30B-A3B |
| **DeepSpeed ZeRO** | `lumen/models/deepspeed.py`: patches the model in place before `deepspeed.initialize`, then wires FP8 scaling state into the engine and optimizer; scaling-state checkpoint/resume | ZeRO-1/2 with BF16 or Lumen FP8 compute, ZeRO-3 with BF16 compute | Hugging Face-style Llama 2 / Llama 3.1 pretraining |
| **VeOmni** | `LumenConfig` switches plus VeOmni-specific workarounds in the example | FSDP2 | Diffusion models (Qwen-Image, Wan2.1) |

Megatron training is selected per example by its launcher (for example `run_pretrain_qwen3_8b.sh`), FSDP by `run_qwen3_fsdp.sh` or `BACKEND=fsdp` in the Llama 2 launcher. Quantization flags for Megatron are `--linear-fp8` / `--linear-fp4`, `--fp8-format` and `--linear-fp8-scaling`; the full list is in {doc}`/advance/feature_catalog`.

DeepSpeed is selected by its own entry points, `run_deepspeed_pretrain_llama2_7b.sh` (`ZERO_STAGE=1|2|3`) and `pretrain_llama31_deepspeed.py`. Unsupported DeepSpeed combinations fail before the model is patched; see {doc}`/advance/distributed`.

## In RL

AtomRL uses Lumen inside its FSDP2 and Megatron training engines, and VeOmni actors in FlowGRPO. See the [AtomRL backends page](https://rocm.github.io/ATOM/atomrl/about/backends.html).

Details: {doc}`/advance/distributed`.
