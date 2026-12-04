# Training and Generation Backends

## Training backends

AtomRL trains with [Lumen](https://github.com/ROCm/ATOM/tree/main/atomrl/lumen) on PyTorch FSDP2 or Megatron-Core, selected with `policy.training_backend` in the YAML config:

| `policy.training_backend` | Engine | Use |
|---|---|---|
| `fsdp2` (default) | PyTorch FSDP2 | Dense models and the Qwen3-30B-A3B FSDP2 examples; FP8 training through Lumen; LoRA |
| `megatron` | Megatron-Core `GPTModel` (Qwen3 dense / MoE), TP / PP / EP / DP | The two-node Qwen3-30B-A3B GRPO examples (TP=4, EP=8) |
| `megatron_native` | Megatron-Core with the TransformerEngine layer spec, native TP / PP / CP groups, pipeline schedule, distributed optimizer and distributed checkpointing; R3 replay from vLLM expert ids | The Megatron DAPO examples, for example Qwen3-30B-A3B at EP=8 (example 7) |
| `megatron_lumen_dsv4` | `megatron` with Lumen's DeepSeek-V4 layer spec | DeepSeek-V4-Flash at TP4 / PP4 / EP4 |

The Megatron engines support sequence parallelism, MORI MoE dispatch and a ModelSpec registry.

| Feature | FSDP2 | Megatron-Core |
|---|---|---|
| Dense FP8 training | Yes | Yes |
| MoE training | Limited | Yes |
| FP8 rollout (ATOM) | Yes | Yes |
| R3 router replay | Yes | Yes |
| Training–inference separation | Yes | Yes |
| Multi-node | Yes | Yes |

Parallelism details and placement: {doc}`/advance/distributed`. Diffusion RL (FlowGRPO) trains on VeOmni through verl-omni instead; see {doc}`/examples/flowgrpo_training`.

## Generation backends

The rollout engine is selected with `policy.generation_backend`:

- **ATOM** (`atom`) — AMD's inference engine: FP8 and MXFP4, MoE expert parallelism, speculative decoding, pause/resume around weight updates and RCCL weight receive. 1.9× faster per step than vLLM on Qwen3-30B-A3B DAPO ({doc}`performance`).
- **vLLM** (`vllm`) — ROCm vLLM, including FP8 (per-block) rollout and R3 routing replay for MoE.

Diffusion RL uses vLLM-Omni.

## Weight sync between them

The transport follows the placement: CUDA IPC when the trainer and rollout share a node, RCCL over RDMA across nodes, and a shared folder for debugging. See {doc}`/advance/weight_sync`.
