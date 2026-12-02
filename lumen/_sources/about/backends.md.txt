# Training Backends

Lumen manages the quantized training lifecycle and delegates parallelism, optimizer execution and data loading to the training backend. The same `LumenConfig` semantics apply on each backend.

| Backend | Integration | Parallelism | Use |
|---|---|---|---|
| **Megatron-LM** | Spec patching through `atomrl/lumen/models/megatron.py`; FP8 parameter and gradient buffers aligned with the distributed optimizer; a patch registry for Megatron source and runtime changes | TP / PP / DP / EP, sequence parallelism | Large-scale pretraining, MoE, DeepSeek-V4 |
| **PyTorch FSDP / FSDP2** | `atomrl/lumen/models/fsdp.py`: FP8 or packed-FP4 parameter all-gather, FP8 parameter storage, optimizer hooks | Full / grad-op sharding, DP × EP for MoE | Hugging Face models, LoRA SFT, Qwen3-30B-A3B |
| **VeOmni** | `LumenConfig` switches plus VeOmni-specific workarounds in the example | FSDP2 | Diffusion models (Qwen-Image, Wan2.1) |

Megatron training is selected per example by its launcher (for example `run_pretrain_qwen3_8b.sh`), FSDP by `run_qwen3_fsdp.sh` or `BACKEND=fsdp` in the Llama 2 launcher. Quantization flags for Megatron are `--linear-fp8` / `--linear-fp4`, `--fp8-format` and `--linear-fp8-scaling`; the full list is in {doc}`/advance/feature_catalog`.

DeepSpeed ZeRO support is in review; see {doc}`/roadmap`.

## In RL

AtomRL uses Lumen inside its FSDP2 and Megatron training engines, and VeOmni actors in FlowGRPO. See the [AtomRL backends page](https://rocm.github.io/ATOM/atomrl/about/backends.html).

Details: {doc}`/advance/distributed`.
