# Distributed Training

AtomRL scales along two axes: **training backend parallelism** (FSDP2 vs Megatron-Core) and **cluster orchestration** (Ray placement, multi-node SLURM). This page summarizes how the pieces fit together.

## FSDP2 backend

`policy.training_backend: fsdp2` selects the PyTorch FSDP2 integration under
`atomrl/engine/training/fsdp_backend.py`. It is the default dense-model backend.

Strengths:

- Native integration with Hugging Face–style module trees
- Works well for single-node and moderate multi-node jobs
- Compatible with Lumen FP8 hooks via `FP8TrainingManager`

## Megatron-Native backend

`policy.training_backend: megatron_native` selects the TransformerEngine-based
Megatron-Core engine. Configure tensor, pipeline, and context parallel sizes via
`policy.training.megatron_cfg` (`MegatronConfig` in {doc}`/api/config`).

Megatron-Native supports TP / PP / CP / EP, the distributed optimizer and sequence parallelism. MoE dispatch can go through MORI (`ENABLE_MORI=true` in the DAPO launcher), and architectures resolve through a `ModelSpec` registry that includes the DeepSeek-V3 family. Two sibling engines share the Megatron-Core base: `megatron` (used by the two-node GRPO examples) and `megatron_lumen_dsv4` (DeepSeek-V4-Flash at TP4 / PP4 / EP4 on Lumen's DeepSeek-V4 layer spec); see {doc}`/about/backends`.

## Backend support matrix

| Capability | FSDP2 | Megatron-Native |
| --- | --- | --- |
| Dense BF16 training | Yes | Yes |
| Dense FP8 training | Yes | Yes |
| MoE training | Limited | Yes (validated: Qwen3-30B-A3B EP=8; DeepSeek-V4-Flash TP4/PP4/EP4 is a long-run recipe with no recorded pass) |
| FP8 rollout (ATOM) | Yes | Yes |
| R3 router replay | Yes | Yes |
| FSDP parameter sharding | Yes | No (Megatron FSDP and FSDP2 for this engine are in review; see {doc}`/roadmap`) |
| Tensor / pipeline / context / expert parallelism | No | Yes |
| Megatron dist-checkpoint | No | Yes |
| Multi-node, training–inference separation | Yes | Yes |

```{note}
The validated MoE recipes are Qwen3-30B-A3B (FSDP2 and Megatron EP=8). DeepSeek-V4-Flash (Megatron) ships as a three-node long-run recipe with no recorded pass yet. Other routed-MoE checkpoints go through the generic Megatron GPT bridge; validate each architecture before use.
```

## Training and rollout placement

Rollout can be colocated with training (the same GPUs, with the rollout sleeping during the update), on separate GPUs of the same node, or on separate nodes. Weights move over CUDA IPC on one node and over RCCL with RDMA across nodes; see {doc}`/advance/weight_sync`. Two-node examples: {doc}`/examples/grpo_training` (synchronous, trainer and rollout on separate nodes) and {doc}`/examples/dapo_training` (fully async, one node each).

## Multi-node launch

At minimum, align YAML cluster fields with the physical allocation:

```yaml
cluster:
  num_nodes: 2
  gpus_per_node: 8
  ray_address: null    # or "auto" / explicit head address
```

For SLURM, keep the driver command in a single variable so `sbatch` can reuse it:

```bash
bash scripts/launch_slurm.sh 4 configs/grpo_dense_fp8.yaml \
  policy.model_name=Qwen/Qwen3-8B
```

Adapt `scripts/ray.sub` to export `RAY_ADDRESS`, NCCL/MORI environment variables, and conda/module initialization for your site.

## Ray cluster setup

Ray options:

- **Single-node local** — default `ray.init()` inside controller utilities when `cluster.ray_address` is unset.
- **Head + workers** — set `cluster.ray_address` to `ray://<head-ip>:10001` (port depends on your Ray version and firewall rules).

Ensure object store memory (`--object-store-memory`) and `/dev/shm` size are adequate for `DataProto` payloads containing long responses and MoE router tensors.

### Ray controller dispatch modes

With `controller.ray.enabled: true`, each role's dispatch mode is one of
`dp_compute_proto` (default), `dp_compute`, `dp_compute_proto_with_func`,
`dp_compute_metric`, `one_to_all`, `all_to_all` and `rank_zero`. `broadcast` is
accepted as an alias of `one_to_all`; `direct_rollout_method` is rejected on the
controller dispatch path. `configs/recipes/ray_controller_dispatch_modes_1n8g.yaml`
exercises them on one node.

## SLURM integration

Typical pattern:

1. `sbatch` allocates nodes and GPUs.
2. Prolog starts Ray head on rank 0 and Ray workers on other ranks.
3. Rank 0 executes the `COMMAND` Python entrypoint with `cluster.ray_address` pointing at the head.

Validate networking (`NCCL_SOCKET_IFNAME`, RoCE GIDs) independently of AtomRL—distributed hangs here manifest as “stuck rollout” rather than Python tracebacks.

Related pages: {doc}`/quickstart/quick_start`, {doc}`/architecture`, {doc}`/api/config`.
