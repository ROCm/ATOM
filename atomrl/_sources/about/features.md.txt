# Features and Roadmap

## Available now

- **Learning algorithms** — GRPO, DAPO and PPO for LLMs; FlowGRPO for diffusion models (through verl-omni); SDDD draft distillation for Eagle3 and DSpark speculative decoding. See {doc}`/advance/algorithms`.
- **Training backends** — PyTorch FSDP2 and Megatron-Core (TP / EP / DP / PP / CP, sequence parallelism, distributed optimizer), with LoRA. See {doc}`backends`.
- **Rollout engines** — ATOM and vLLM, colocated with training or on dedicated GPUs and nodes.
- **Asynchronous RL** — synchronous, one-step off-policy and fully async scheduling with partial rollout. See {doc}`/advance/async_training`.
- **Weight sync** — CUDA IPC on one node, RCCL over RDMA across nodes, and a shared-folder fallback; ATOM pauses and resumes generation around an update. See {doc}`/advance/weight_sync`.
- **End-to-end low precision** — FP8 rollout (blockwise W8A8), FP8 KV cache, FP8 training through Lumen (hybrid E4M3/E5M2, blockwise 2D), MXFP8 / MXFP4 inference, and TIS / MIS rollout correction. See {doc}`/advance/fp8_quantization`.
- **MoE RL** — R3 routing replay, fused routing with aux loss, expert parallelism and MORI MoE dispatch. See {doc}`/advance/moe_r3`.
- **Multi-node** — disaggregated training and rollout across nodes, with a site file that describes the hosts. See {doc}`/environment/clusters`.
- **Framework integrations** — in-tree plugins let verl and vime use the AtomRL training engines and ATOM rollout (verl's automatic plugin discovery ships with ROCm/ATOM#3847). See {doc}`/advance/plugins`.
- **Reproducible examples** — each example runs with one command in the published release image; the validated ones pass against recorded references, and the catalog marks long-run and not-yet-run rows. See {doc}`/examples/catalog`.
- **AMD kernels and communication** — [AITER](https://github.com/ROCm/aiter) (ASM / FlyDSL / HIP / Triton), [MORI](https://github.com/ROCm/mori) and [Mooncake](https://github.com/kvcache-ai/Mooncake).

## Planned / in progress

The following are open or draft pull requests; the {doc}`/roadmap` page links each one with its status and reported results.

- **Train/inference alignment** — score centering for vLLM rollout, and bitwise train/inference consistency on ATOM rollout for Qwen3.
- **GRPO performance optimization** — in progress on MI355X, using NeMo-RL v0.8's GRPO performance cases as the benchmark, with online FP8 expert requantization in weight sync.
- **Memory and scale** — releasing FSDP2 staging memory, loading FSDP2 shards from CPU with parameter offload, and sharded data parallelism for the Megatron-native engine.
- **Observability** — AtomRL Insight: where an RL step's time goes, data staleness and token utilization.
- **New examples** — SimWAM NAVSIM FlowGRPO, and Kimi-K3 DSpark SDDD transfer optimization.
- **Framework integrations** — refreshed verl, VIME, MILES and slime adapters.
- **Lumen** — DeepSpeed ZeRO, MXFP4 through upstream AITER APIs, and Kimi-K3/K3.1 and GLM-5.3 training kernels; see the [Lumen roadmap](https://rocm.github.io/ATOM/lumen/roadmap.html).
