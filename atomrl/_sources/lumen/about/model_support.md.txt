# Model Support

## Models with recipes

Each model below has launch scripts under [`atomrl/lumen/examples`](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen/examples) and a page in the E2E examples.

| Model | Backends | Precision | Page |
|---|---|---|---|
| Llama 2 7B / 70B | Megatron, FSDP, DeepSpeed ZeRO (7B pretrain) | BF16, FP8 (incl. FP8 attention), LoRA | {doc}`/lumen/examples/llama2_sft` |
| Llama 3.1 8B | Megatron, FSDP, DeepSpeed ZeRO | BF16, FP8 hybrid, FP8 blockwise, MXFP8 attention | {doc}`/lumen/examples/llama31_pretrain` |
| Qwen3-8B | Megatron, FSDP / FSDP2 | BF16, FP8 delayed / blockwise2d, MXFP4, LoRA | {doc}`/lumen/examples/qwen3` |
| Qwen3-30B-A3B (MoE, 128 experts) | FSDP2 (DP×EP), Megatron | BF16, FP8 blockwise2d | {doc}`/lumen/examples/qwen3` |
| DeepSeek-V4-Flash (4-layer and full 43-layer) | Megatron, TP4 / PP4 / EP4 | BF16 (opt-in FP8 linear via `LUMEN_DSV4_LINEAR_FP8=1`) | {doc}`/lumen/examples/dsv4` |
| Qwen-Image, Wan2.1 (DiT + VAE) | VeOmni FSDP2 | BF16 | {doc}`/lumen/examples/veomni` |

## Other models

`LumenConfig(...).enable(model)` patches `nn.Linear`, attention and normalization modules in place, so other Hugging Face-style models can use Lumen without model code changes. On Megatron, architectures go through Lumen's spec patching (`lumen/models/megatron.py`). Validate numerics on a new architecture with a short run against a BF16 baseline before relying on it.

Training kernels for Kimi-K3 / K3.1 and GLM-5.3 are tracked on the {doc}`/lumen/roadmap`.

## Hardware

| Architecture | GPUs | Notes |
|---|---|---|
| gfx942 (CDNA3) | MI300X, MI308X, MI325X | FP8 recipes; the Qwen3 LoRA ladder and Qwen3-30B-A3B ran on MI308X, the Megatron TE comparison on MI325X |
| gfx950 (CDNA4) | MI350X, MI355X | All runbook rows, including MXFP4 (gfx950 only) |
