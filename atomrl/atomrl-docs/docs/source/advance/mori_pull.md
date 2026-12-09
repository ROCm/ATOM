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

- A MORI build that ships `mori.pull`. Startup fails with a clear error if it is missing.
  Until it is in a release, use the `sudhu/mori-pull` branch of
  [sudhu2k/mori](https://github.com/sudhu2k/mori/tree/sudhu/mori-pull).
- The Ray controller with the vLLM rollout (`generation_backend: vllm`) and a
  Megatron-native DDP trainer. Startup refuses any other
  `policy.training_backend`; the backend is not wired into the other rollout paths.
- BF16 weights. vLLM's online `fp8_per_block` quantization is supported (vLLM quantizes
  the BF16 tensors the plan delivers); other quantizations are rejected.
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

`--verify` replays the plan against real checkpoint loads and fails on any mismatch.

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
launching the job. The defaults are what the results below used, except where noted.

| Variable | Default | Effect |
| --- | --- | --- |
| `MORI_PULL_SPREAD_BUFFER` | `0` | Without strided reads, read small-row tensors whole into a buffer and spread them with a local copy, instead of one read per row |
| `MORI_PULL_NODE_PACK` | `0` | Pack strided mirror regions after they land; off, the second stage reads them in place |
| `MORI_PULL_RELAY` | `auto` | XGMI relay between replicas; `auto` turns it on when HIP is 7.15 or newer |
| `MORI_PULL_NIC_MATCH` | `visible` | Match NICs to GPUs over the process's visible GPUs, or over every GPU of the node (`node`; the results below used `node`) |
| `MORI_PULL_XGMI_WINDOW` | `0` | XGMI rounds in flight when `window` is unset |
| `MORI_PULL_RDMA_QPS` | `4` | Queue pairs per transfer |
| `MORI_PULL_RDMA_CHUNK_MB` | `16` | Chunk size of RDMA reads (`0` disables chunking) |
| `MORI_PULL_RDMA_BATCH_MB` | `256` | Size of one network batch |
| `MORI_PULL_RDMA_WINDOW` | `3` | Network batches in flight per rail |

## Reproducing the numbers

Measured on Qwen3-30B-A3B, BF16, with the trainer (Megatron, TP4 EP8) on one node and
vLLM replicas on another, over RDMA (MI355X with Pollara NICs; also MI300X with Broadcom
bnxt). `transfer_s` is the slowest rank's pull:

| vLLM layout on the 8 rollout GPUs | `transfer_s` (MI355X) |
| --- | --- |
| TP8 with expert parallel (1 replica) | 0.165 s |
| TP4 with expert parallel (2 replicas) | 0.176 to 0.179 s |
| TP2 with expert parallel (4 replicas) | 0.205 s |
| TP1 (8 replicas) | 0.215 s |

To re-create them, use atomrl `sudhu/atomrl-weight-sync` ([sudhu2k/ATOM](https://github.com/sudhu2k/ATOM))
and MORI `sudhu/mori-pull`, set `MORI_PULL_NODE_PACK=0` and `MORI_PULL_NIC_MATCH=node`, and
start from `examples/DAPO/configs/dapo_qwen3moe_a3b_ray_megatron_smoke.yaml` with the
`weight_sync` block above and the layouts you want.

```{note}
These numbers were measured before the refactor that moved the code into
`atomrl.mori_pull` and rebased MORI on upstream. They have not yet been re-run on the
current branches.
```

## Using it from another framework

`atomrl/mori_pull/README.md` in the source tree describes the extension points: the
dispatcher, the trainer and rollout sides, the plan inputs, and how to add an engine.
