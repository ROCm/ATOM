---
name: atomrl-dsv41-rl
description: >-
  Runs DeepSeek-V4.1-Flash RL (GRPO / DAPO, LoRA or full-parameter) with AtomRL
  on AMD Instinct MI355X: picks the layout for LoRA (one 8-GPU node) or
  full-parameter (two nodes), budgets GPU memory, host memory and NVMe, sets
  the switches that the measured configurations use, checks correctness with
  train-inference mismatch and paired convergence, and diagnoses the known
  failures. Use when asked to train, tune, reproduce or debug DeepSeek-V4.1
  RL on MI355X, or to compare it against Miles on the same MI355X nodes.
---

# DeepSeek-V4.1-Flash RL on MI355X

The worked example is `examples/DSv41RL/` (configs, `run_dsv41.sh`, `aiter_patch/`,
`aiter_shim/`): LoRA with verl #8403's DAPO recipe and full-parameter with Miles'
DeepSeek-V4.1-Flash recipe. Image:
`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`. Its numbers, switches and failure catalog are in [reference.md](reference.md).

## Use When

- Training DeepSeek-V4.1-Flash with GRPO or DAPO on MI355X, LoRA or full-parameter.
- A DeepSeek-V4.1 run is slow, runs out of memory, hangs at a wake-up, or its
  train-inference mismatch moves.
- Comparing a DeepSeek-V4.1 RL result with another framework run on the same MI355X nodes.

## Choose The Setup

| | LoRA | Full-parameter |
|---|---|---|
| GPUs | 1 node x 8 | 2 nodes x 8 |
| Trainable | rank 32 on layers 20-39: attention, shared expert, routed experts (shared-outer) | all parameters; router and expert bias frozen |
| Training layout | Megatron EP8, PP1 | Megatron TP1 / PP2 / EP8 (DeepSeek-V4.1 trains with TP1 only) |
| Rollout | ATOM, 2 replicas of TP4 with expert parallel 4, `max_num_seqs` 512, FP8 dense + FP4 experts as released | ATOM, one TP8 x EP8 engine per node, BF16 experts and BF16 dense |
| Weight sync | adapter only (3.53 GB with routed-expert LoRA) | all parameters every step, zero-copy IPC on the same GPU, pipeline-group broadcast across nodes |
| Optimizer state | on GPU (small) | streamed per step: expert fp32 master in host memory when it fits, BF16 moments on NVMe |
| Step time measured | 203.0 s | 140.6 s |

Pick the fast full-parameter setup only if each node has room for the expert fp32 master
(1.09 TB per 8-GPU node) plus the offloaded trainer weights (0.61 TB); the measured run
used about 2.27 TB of about 2.9 TB at a weight sync. Otherwise put the master on NVMe
and expect about +48 s per step.

## Budget Memory Before The First Run

- **LoRA, GPU**: trainer peak about 170 GB allocated / 202-206 GB reserved; ATOM sleeps
  between phases with its weights moved to pinned host memory (`sleep_keeps_weights`;
  the frozen routed experts are not synced, so they must survive sleep). At start ATOM
  peaks at about 79 GB and gets about 5.4 GB of KV at `gpu_memory_utilization` 0.86. Set ATOM's
  `gpu_memory_utilization` so the KV cache just fits a step: ATOM sizes KV from the
  free memory at start, keeps it during training, and also reserves a state pool of
  about 5.28 MB per `max_num_seqs` slot. Expert parallel shrinks ATOM's weights and
  the freed memory turns into KV unless the utilization goes down. If it does not fit,
  adjust `gpu_memory_utilization` first (0.85 leaves too little KV for 512 sequences once
  the routed adapters are loaded), then `max_num_seqs`, then the trainer's packing budgets.
- **Full-parameter, GPU**: per GPU about 34B expert parameters: 68 GB BF16 weights,
  136 GB fp32 gradients, about 27 GB for the non-expert part, 20-30 GB of
  activations with full recompute; peak about 236 GB reserved.
- **Full-parameter, host and disk**: optimizer state is about 272 GB per GPU and fits
  neither GPU nor host; stream it. Evict the model files from the page cache after
  loading (they can hold over 500 GiB and stall driver allocations).

## Switches That Matter

Set these together; each is measured in reference.md.

- Environment: `GPU_MAX_HW_QUEUES=4` (8 oversubscribes the hardware queues when the
  trainer and ATOM share a GPU and stalls training kernels about 30% of the time);
  `ATOM_UTILITY_TIMEOUT_S=900`; `ATOMRL_DISABLE_CUSTOM_AR=0`. `run_dsv41.sh` sets these.
- Training: sparse-attention Triton kernel, mHC fused kernel, MoE permute fusion,
  BF16-in / fp32-out GEMMs, sequence packing (10,240 tokens for the update, 20,480 for
  log-prob), whole-layer recompute without nested part recompute. Keep the old-policy
  pass and the update on the same kernels.
- Rollout: CUDA graphs on (off costs about +155 s per LoRA step); for full-parameter,
  allocate weights during the sync, keep the KV cache resident through sleep, capture
  decode graphs only, and wait for the driver to reclaim the trainer's freed memory
  before waking the KV cache.
- Optional, reported separately: `algorithm.skip_zero_advantage=true` leaves rows whose
  advantage is zero out of the update and out of the old-policy pass (their gradient is
  zero; the loss denominator stays the full batch). It changes per-step work against a
  reference that trains those rows, and it refuses to run with a KL or entropy term.

Exact names and values: reference.md, "Switches".

## Correctness Gates

Every counted run passes all of these:

- Same per-step work as the reference: prompts, responses per step, length cap,
  every forward the reference runs.
- Train-inference mismatch on response tokens (r = rollout log-prob - old-policy
  log-prob): report k1 = mean(r), k3 = mean(e^r - r - 1) and |Δ| = mean|r|; k1 alone
  hides cancellation. Measured: LoRA k3 about 6.6e-3 and |Δ| about 0.045, flat over
  25 steps; full-parameter |Δ| 0.017-0.027.
- `ppo_kl` at the 1e-5 level (one optimizer update per step), PPO clip fraction
  steady, gradient norm finite.
- A kernel change is judged against the model's own noise floor: an
  arithmetic-only reordering already moves per-token log-probs by about 0.05 on
  average. Measure that floor on the same input first.
- Convergence: a run with the training learning rate, same prompt order as the
  reference run, paired per-step accuracy within noise (per-step SD about 0.01 for
  LoRA), and validation accuracy rising like the reference run's.

## Workflow

```
- [ ] 1 Pick LoRA or full-parameter; budget GPU, host memory and NVMe
- [ ] 2 Start from the example configuration; confirm every switch took effect in the log
- [ ] 3 Short run (7 steps): steps 2-6, phase times, mismatch, pre-wake free memory per step
- [ ] 4 Fix what the failure catalog names before tuning anything else
- [ ] 5 Three runs for step time; one 25-step (LoRA) or 80-step (full) run for convergence
- [ ] 6 Compare on the same nodes and work, with the same statistic; state every difference
```

## Hard Rules

- Compare LoRA with LoRA and full-parameter with full-parameter.
- Use the same statistic on both sides and check what each phase contains (Miles'
  rollout wait includes the weight sync).
- Skipping zero-advantage rows or the old-policy pass goes in its own row, not the
  headline, unless the other side does the same.
- Log pre-wake free memory every step in long runs; a leak of 1-2 GiB per wake ends
  a run after 5-8 wakes and a 7-step run does not show it.
