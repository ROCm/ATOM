# Weight synchronization

After every policy update the rollout engine has to serve the new weights. AtomRL picks the transport from the placement of the trainer and the rollout replicas, and ATOM checks that every sync leaves the weights whole.

## Transports

| Transport | When | How |
|---|---|---|
| CUDA IPC | Trainer and rollout share a node (colocated or on separate GPUs) | The trainer exports bucketed tensors; the rollout maps them through IPC handles and loads them. Buckets are double-buffered so export and load overlap. |
| RCCL over RDMA | Trainer and rollout on different nodes | The trainer broadcasts each bucket over an RCCL group to every rollout replica (RoCE GPU Direct RDMA). ATOM receives straight into its resident GPU memory. |
| Shared folder | Debugging, or no RDMA | The trainer writes the weights to a shared path and the rollout reloads them (`WEIGHT_SYNC_BACKEND=shared_folder` in the GRPO launchers). |

Measured on the two-node GRPO examples (Qwen3-30B-A3B, 2×8 MI355X, RoCE): 3.9–4.4 s from the trainer to 4 vLLM replicas, 4.5–5.0 s to 4 ATOM replicas. See {doc}`/examples/grpo_training`.

## MoE experts and FP8 rollout

- **Expert stacks.** MoE experts are sent to the rollout as stacked tensors and loaded with one copy each, instead of one tensor per expert.
- **FP8 experts.** The ATOM fixes for FP8 expert weight sync and CUDA graph release across sleep/wake are in [ROCm/ATOM#2028](https://github.com/ROCm/ATOM/pull/2028). Requantizing FP8 experts online during an RL weight sync (needed for Qwen3-30B-A3B FP8 rollout) is in review; see {doc}`/roadmap`.
- **Routers.** Under online FP8 rollout with an fp32 router, MoE routers stay unquantized.

## ATOM rollout: pause, resume and RCCL receive

Two ATOM changes make ATOM a full rollout engine for asynchronous RL:

- **Pause and resume generation** ([ROCm/ATOM#3059](https://github.com/ROCm/ATOM/pull/3059)). `AsyncLLMEngine.pause_generation()` stops scheduling; the weight update that follows preempts running sequences; after `resume_generation()` they recompute their context on the new weights and keep their tokens and logprobs. Any command that changes the KV pool or the weights (`clear_kv_cache`, `release_memory` / `resume_memory` on the KV cache, the last bucket of a weight update) now preempts running sequences itself, or refuses when it cannot do so safely (for example while a P/D engine has requests in flight). Under pipeline parallelism the head stage retires its in-flight batches first.
- **Receive trained weights over RCCL** ([ROCm/ATOM#3058](https://github.com/ROCm/ATOM/pull/3058)). `AsyncLLMEngine.receive_weights_rdma(group_name, version)` is a weight-update command next to the direct, SHM and IPC paths. Joining and leaving the RCCL group (`init_rdma_weight_group` / `destroy_rdma_weight_group`) go through `collective_rpc`. The engine raises one fence at a sync's first update and lowers it at FINISH; a sync that fails after writing leaves the engine fenced and forces the next sync to write every parameter. A trainer that disappears mid-stream fails the stream on every rank instead of ending the engine.

`collective_rpc` across all DP and TP ranks, with capability discovery at startup, is in [ROCm/ATOM#2297](https://github.com/ROCm/ATOM/pull/2297).

## Memory around a sync

With a colocated rollout, the trainer's caching allocator can hold most of the GPU when the rollout allocates its reload buffers. The RDMA path runs `gc.collect()` and `empty_cache()` before it sends. The same for the IPC path, an opt-in actor allocator cap, and releasing FSDP2 staging memory after sharding are in review; see {doc}`/roadmap`.

Related pages: {doc}`/advance/async_training`, {doc}`/advance/distributed`.
