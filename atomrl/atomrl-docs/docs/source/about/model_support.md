# Model Support

"Validated" means a recorded smoke passed in the published ROCm release image; other rows state their evidence.

## RL models

| Workload | Model / checkpoint | Training backend | Rollout | Status |
|---|---|---|---|---|
| GRPO quick start | Qwen3-0.6B | FSDP2, BF16 or FP8 | ATOM | Validated, 1 GPU |
| DAPO / GRPO | Qwen3-8B-Base | FSDP2, BF16 or FP8 | vLLM or ATOM, BF16 or FP8 | Validated, 1×8 MI355X |
| DAPO / GRPO MoE | Qwen3-30B-A3B-Base | FSDP2 or Megatron EP=8 | vLLM or ATOM | Validated, 1–2 nodes; R3 is exercised on the vLLM path |
| GRPO MoE | DeepSeek-V4-Flash-BF16 | Megatron TP4 / PP4 / EP4 | vLLM FP8 | Three-node long-run recipe |
| FlowGRPO | Qwen-Image (20B DiT) | VeOmni, with optional Lumen actor patches | vLLM-Omni; Qwen3-VL-8B reward model | 300-step MI350X results recorded |
| DAPO / GRPO | Llama 3.1 8B Instruct | Dense FSDP2, including FP8 configs | vLLM or ATOM | Configuration coverage; not in the release smoke catalog |

## Other Hugging Face checkpoints

The generic Megatron GPT bridge loads other Llama- and Qwen-style dense or routed-MoE checkpoints. This is a compatibility path only: validate each architecture before relying on it.

## SDDD (draft distillation) models

| Teacher | Draft | Teacher execution | Transfer | Status |
|---|---|---|---|---|
| Qwen3-8B | Eagle3 | HF forward | — | Validated smoke, 1 GPU |
| Kimi K2.5 (1T MoE) | Eagle3 | ATOM MXFP4 or mixed BF16 | Mooncake / MORI | 1×8 MI350X long-run recipe |
| Kimi-K3 | DSpark (MLA draft) | ATOM DSpark proposer | Mooncake | Runtime support in ATOM; no recorded AtomRL distillation run |

## Hardware

AtomRL targets the AMD Instinct MI300 and MI350 architectures. The release image is validated on MI350X and MI355X (gfx950). MI450 is a target with no recorded run.

See {doc}`performance` for measured results and {doc}`/examples/catalog` for one-command recipes.
