# MORI pull weight sync

`weight_sync.backend: mori_pull` moves the trainer's weights into the rollout engines
with [MORI](https://github.com/ROCm/mori)'s `mori.pull`. Instead of the trainer pushing
a gathered state dict, each rollout rank reads exactly the bytes it needs, straight from
the trainer ranks that hold them: over XGMI inside a node, over RDMA across nodes.

It works from a precomputed **plan**: which bytes of every rollout parameter come from
which trainer parameter. The plan is built once per layout by loading a synthetic
checkpoint through the trainer's and the rollout's own loaders, so it matches whatever
the engines do to the weights (fusing, permuting, sharding), and then cached.

## Requirements

- A MORI build that ships `mori.pull` and the engine's strided reads
  (`IOEngine.batch_read_strided`). Startup fails with a clear error if `mori.pull` is
  missing. Until both are in a MORI release, build MORI from the pull requests listed
  in the atomrl pull request that introduced this backend.
- The Ray controller with the vLLM rollout (`generation_backend: vllm`) and a
  Megatron-native DDP trainer. Startup refuses any other
  `policy.training_backend`; the backend is not wired into the other rollout paths.
- `policy.generation.vllm_cfg.enable_sleep_mode: false`. The sync reads into weight memory
  registered once at startup, which a sleeping engine releases; sleeping only helps when the
  trainer and the rollout share GPUs. Startup refuses a run with sleep mode on.
- BF16 weights. vLLM's online `fp8_per_block` quantization is supported (vLLM quantizes
  the BF16 tensors the plan delivers); other quantizations are rejected.
  `fp8_per_block` needs the rollout on a different node from the trainer; the same-node
  (xgmi) reader has no checkpoint loader, and startup refuses that layout.
- The plan file is read by path on every rank, so for now `plan_cache_dir` must be on a
  filesystem all nodes share. Building a plan runs probe processes and needs a node
  with a visible GPU.

## Configuration

```yaml
weight_sync:
  backend: mori_pull
  mori_pull:
    plan: auto                 # a plan.pt path, or "auto": build at startup and cache
    plan_cache_dir: /shared/atomrl/mori_pull/plans
    window: 0                  # XGMI rounds in flight per rollout rank; <= 0 = no cap
    num_streams: 64
    strided: true              # strided reads where MORI has them
    startup_check: true        # verify the plan once before training (skipped on resume)
    verify: false              # verify every sync (slow; for debugging)
```

For expert-parallel rollouts set `policy.generation.vllm_cfg.enable_expert_parallel:
true`; the plan is built for that layout.

With `plan: auto`, the cache key covers the checkpoint, the trainer and rollout
layouts, the hooks that patch the rollout engine, and the versions and sources of the
code that builds the plan. A change to any of them builds a new plan on the next run.

To build a plan ahead of time, or inspect it:

```bash
python -m atomrl.mori_pull build-plan --model /path/to/model \
    --trainer megatron:engine_config.json --rollout vllm:vllm_kwargs.json \
    --n-trainer 8 --n-vllm 8 --cache-dir /shared/atomrl/mori_pull/plans --verify
```

`--verify` replays the plan against real checkpoint loads and fails on any mismatch. A plan
is published to the cache only after the check passes; a cached plan that was built without
`--verify` is rebuilt and checked when you ask for it. The cache key covers the replica
count, the round and piece sizes, `--interleave` and the model's `config.json`.

## What to look at

Each step logs these metrics:

| Metric | Meaning |
| --- | --- |
| `timing/weight_sync_mori_pull_s` | The whole sync: prepare, receive, prefix-cache reset |
| `timing/weight_sync_mori_pull_transfer_s` | The slowest rollout rank's pull |
| `weight_sync/backend_mori_pull` | 1.0 when the backend is active |

Every rollout and trainer rank also prints one greppable line per sync starting with
`ATOMRL_MORI_PULL_STATS`, with scalar counters (reads, bytes, seconds, average read size).
Startup logs `mori_pull weight sync ready in ...` with the transports in use
(`xgmi`, `rdma` or both) and, with `startup_check`, `mori_pull startup check passed`.

## Tuning

The transfer reads its switches from the environment. They are forwarded to the vLLM
actors (variables starting `MORI_PULL_` or `ATOMRL_MORI_PULL_`), so set them before
launching the job. The results below used the defaults.

| Variable | Default | Effect |
| --- | --- | --- |
| `MORI_PULL_RDMA_QPS` | `4` | Queue pairs per transfer |
| `MORI_PULL_RDMA_CHUNK_MB` | `16` | Chunk size of RDMA reads (`0` disables chunking) |
| `MORI_PULL_RDMA_BATCH_MB` | `256` | Size of one network batch |
| `MORI_PULL_RDMA_WINDOW` | `3` | Network batches in flight per rail |

## Reproducing the numbers

Measured on Qwen3-30B-A3B (61.1 GB), BF16, with the trainer (Megatron, TP4 EP8) on one
node and vLLM replicas on another, over RDMA (8 MI355X GPUs and 8 Pollara NICs per
node), with the default tuning. `transfer_s` is the slowest rank's pull; four steps
per layout, and the four steps agree to within 1.5%:

| vLLM layout on the 8 rollout GPUs | `transfer_s` |
| --- | --- |
| TP8 with expert parallel (1 replica) | 0.165 s |
| TP4 with expert parallel (2 replicas) | 0.176 to 0.179 s |
| TP2 with expert parallel (4 replicas) | 0.205 s |
| TP1 (8 replicas) | 0.215 s |

The 61.1 GB has to cross one node's NICs, so the floor is about 0.160 s: TP8 with
expert parallel is within 3% of it.

To re-create them:

1. On both nodes, export the fabric settings (Ray workers inherit the raylet's
   environment): `MORI_RDMA_DEVICES` (the RDMA NICs), `MORI_IB_GID_INDEX`,
   `MORI_SOCKET_IFNAME`, and `MORI_IO_RAIL_AFFINITY=1` if NIC *i* of one node reaches
   only NIC *i* of the other. Then start one Ray cluster over the two nodes, the head on
   the rollout node.
2. Run `examples/DAPO/run_dapo.sh` with `RAY_ROLE=driver`,
   `CONFIG_OVERRIDE=examples/DAPO/configs/dapo_qwen3moe_a3b_ray_megatron_smoke.yaml`
   and `STEPS=4`. Pass the `weight_sync` block above, the cluster layout
   (`controller.ray.actor.topology_tags.node_ip` and
   `controller.ray.rollout.topology_tags.node_ip` set to the two node addresses,
   `process_on_nodes=[8]` for both), the trainer sizes
   (`policy.training.megatron_cfg.tensor_model_parallel_size=4`,
   `expert_model_parallel_size=8`, `expert_tensor_parallel_size=1`), the rollout layout
   you want (`policy.generation.vllm_cfg.tensor_parallel_size`,
   `enable_expert_parallel`) and `checkpointing.resume=false` as `EXTRA_OVERRIDE`.
3. Read `timing/weight_sync_mori_pull_transfer_s` from the step lines in the log.

The first run of a layout builds its plan (minutes, on a node with visible GPUs); later
runs read it from `plan_cache_dir`. A healthy run logs `mori_pull weight sync ready`
and `mori_pull startup check passed` before the first step.

## Using it from another framework

`atomrl/mori_pull/README.md` in the source tree describes the extension points: the
dispatcher, the trainer and rollout sides, the plan inputs, and how to add an engine.
