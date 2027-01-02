# AtomRL Strategy Search Reference

AtomRL's Ray path with Megatron native training and ATOM rollout, as measured on
MI355X with `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125`. Re-check a knob
against the code before relying on it after an upgrade. The final GRPOPerf tables
and limits: [report.en.md](../../../examples/GRPOPerf/report/report.en.md); every adopted change with its
evidence: [performance_journey.en.md](../../../examples/GRPOPerf/report/performance_journey.en.md); a command per
row: [strategy_report.en.md](../../../examples/GRPOPerf/report/strategy_report.en.md).

## Knobs

| Key | Default | Notes |
|---|---|---|
| `algorithm.force_on_policy_ratio` | false | Old log-probs from the training forward, one forward less. Megatron native only; works with rollout IS (`token` / `sequence`, weights formed in the loss), refused with `rollout_is_batch_normalize`, rollout RS and `bypass_mode`. Use it only where the reference does |
| `algorithm.grpo.kl_coeff`, `algorithm.kl_penalty` | 0, `kl` | KL to the initial model; `k3` is NeMo-RL's. Adds a reference forward per step |
| `controller.ray.ref_in_actor` | false | Reference forward through the actors' own model with the initial weights swapped in, held on the GPU (or in pinned host memory with `policy.training.megatron_cfg.reference_weights_on_cpu`); no reference workers |
| `algorithm.adv_estimator` | from `algorithm.name` | `grpo_leave_one_out` is NeMo-RL's GRPO advantage |
| `policy.training.megatron_cfg.moe_permute_fusion` | false | Fused MoE permute / sort / unpermute (NeMo-RL's default); MoE training about 9% faster |
| `megatron_cfg.moe_expert_load_dump`, `moe_expert_placement` | -, - | Dump per-expert token counts in a 1-2-step run, then place experts on the EP ranks by that load. Routing, each expert's tokens and the summation order are unchanged (bit-identical under random placements, GPU test) |
| `megatron_cfg.moe_router_sorted_topk` | false | Sort the router's top-k as the training forward does; unsorted, 85-88% of token log-probs differed between two identical no-grad forwards |
| `megatron_cfg.moe_expert_probs_dtype` | - | `fp32` routing probabilities for the experts: level B (about 4.4e-6 of bf16 outputs differ by 1 ulp); used only in the FP8-training rows, which are not counted |
| `megatron_cfg.{reference_weights_on_cpu,release_grads_between_updates,recompute_num_layers}` | false, false, - | What lets dense Qwen3-32B train at TP1 x DP16 colocated: reference weights in pinned host memory, gradient buffers freed while ATOM runs, 16 of 64 layers recomputed |
| `megatron_cfg.{grad_reduce_in_fp32,overlap_grad_reduce,ddp_bucket_size}` | true, false, - | NeMo-RL v0.8: BF16 gradient reduction, overlapped, in 40M-element buckets. Setup refuses `ddp_bucket_size` without `overlap_grad_reduce`, because megatron-core would drop it; one 65 GB bucket deadlocked 32B TP1 x DP16 after a few steps |
| `megatron_cfg.{apply_rope_fusion,bias_activation_fusion}` | false, false | NeMo-RL turns both on (32B reference forward -12%, training -9%) |
| `megatron_cfg.{tensor,pipeline,context,expert}_model_parallel_size` | 1 | No VPP. A MoE with TP > 1 turns sequence parallel on. EP ranks are consecutive, so EP stays inside a node |
| `megatron_cfg.enable_dynamic_batch`, `max_tokens_per_gpu` | false, 0 (21504) | Token budget of a training / log-prob micro batch. GRPOPerf uses true / 16384, and 8192 for Qwen3-32B; Qwen3-30B-A3B on one node already peaks near 238 GB |
| `megatron_cfg.freeze_moe_router`, `moe_router_dtype`, `moe_router_load_balancing_type` | false, fp32, aux_loss | NeMo-RL's GRPO freezes the router, in fp64, with no load balancing |
| `controller.ray.actor.{num_workers,process_on_nodes,topology_tags.node_ips}` | - | Trainer placement, e.g. `[8,4]` with `node_ips=A,B`; do not set `node_ip` and `node_ips` together |
| `controller.ray.rollout.{num_workers,process_on_nodes,topology_tags.node_ip}` | 0 | > 0 separates rollout GPUs; required for 1-step off |
| `controller.ray.one_step_off_policy` | false | Overlaps generation with training; needs `vllm_cfg.enable_sleep_mode: false` |
| `policy.generation.atom_cfg.{tensor_parallel_size,gpu_memory_utilization,online_quant_config}` | 1, 0.6, - | `transport: ray_http`. FP8 formats: `ptpc_fp8` (MoE), `per_block_fp8` (dense), `mxfp8` (`online_quant_config.global_quant_config=mxfp8`). `ptpc_fp8` on Qwen3-235B-A22B is not numerically sound |
| `policy.generation.vllm_cfg.{max_num_seqs,max_num_batched_tokens}` | 64, 8192 | Read by ATOM too; `max_num_seqs` at least the rows per replica |
| `policy.generation.vllm_cfg.update_weights_bucket_megabytes` | 512 | Bucket size of the colocated IPC weight sync |

No effect on this path: `num_ppo_epochs`, `num_mini_batches`, `balance_batch`,
`train_micro_batch_size`, and `policy.max_token_len_per_gpu` for Megatron. A
misspelled key under `engine_kwargs` is dropped silently, and a new `megatron_cfg`
key reaches the engine only if the actor forwards it; prove a new option took effect
(memory, a profile) before recording its result. Only the native engine supports
gradient reduction overlap.

Environment variables used by the final configurations:

| Variable | Effect |
|---|---|
| `NVTE_USE_RMSNORM_TRITON=1` with `ATOMRL_TE_TRITON_RMSNORM_BACKWARD_ONLY=1` | TE's Triton RMSNorm for the backward only (level B); the first alone is TE's own switch, both directions. ROCm TE's untuned backward for hidden 5120 took 0.88 ms against 0.05 ms; look for TE's "Falling back to general normalization kernel" warning on a new model |
| `ATOMRL_ATOM_PARALLEL_LAUNCH=1` | Generation replicas start in parallel (Qwen3-8B's eight: 330 -> 60 s); the step is unchanged |
| `ATOMRL_DISABLE_CUSTOM_AR=0` | Colocated ATOM with TP > 1 (see Pitfalls) |
| `ATOMRL_TE_GROUPED_FP8_QUANT=1` | FP8 training: three launches quantize every local expert's input, instead of five for each expert that got tokens; bit-identical to TE's path. TE skips empty experts, so with every row on one of 32 its own path is faster (2.89 against 3.20 ms, forward and backward) |
| `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE`, `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` | Tuned GEMM tables for block-FP8 / MXFP8 generation (`examples/GRPOPerf/aiter/`), level B |
| `AITER_JIT_DIR` | aiter kernels pre-built on the node's disk |
| `PYTORCH_ALLOC_CONF=`, `PYTORCH_CUDA_ALLOC_CONF=` | `expandable_segments` off: colocated rows need it, separated rows gain from it |
| `NCCL_CROSS_NIC=0` | Eight nodes on a rail-only network |

## Reading A Step

Each step logs one `step=N key=value ...` line.

- Phases: `timing_s/{gen,old_log_prob,ref,update_actor,update_weights}`;
  `timing_s/step` is their sum and is the step time NeMo-RL's Tokens/s/GPU uses.
  `timing/step_s` is measured differently and can be a few seconds shorter.
- Throughput: `perf/throughput` (NeMo-RL's Tokens/s/GPU) and `perf/total_num_tokens`.
- Correctness: `rollout_corr/token_mult_prob_error`, `entropy`, `ref_kl`,
  `rollout_corr/rollout_is_mean`, `actor/grad_norm`.
- ATOM preemptions appear only in the replica logs (`ATOM[i] kv: ... preemptions=`).

`examples/GRPOPerf/metrics.py <trainer.log> --gpus N` gives the steps 3-8
throughput, the phase means and NeMo-RL's gate.

## Harness

```bash
cd atomrl
bash examples/run.sh <id or alias> --site <site.yaml> --atom-src .. --no-check \
  [--steps N] [--override key=value ...] [--env K=V ...] [--dry-run]
```

- With `--atom-src ..` also pass `--image release=atomrl:release`, a locally built
  image: this checkout's ATOM imports `spec_verify_pick` from AITER, which the default
  261125 image does not have, and stops with an `ImportError` as it starts.
- Aliases: GRPOPerf's B1-B4, F1-F4, and its other layouts `B2-12P4`, `F2-12P4`,
  `B1-1N` (B1's colocated layout on one node, for training-side experiments);
  Qwen3-32B `Q32-ON` (16 GPUs) and `Q32-OFF` (32 GPUs); Qwen3-235B-A22B `Q235-ON-SEP`
  (32 GPUs separated), `Q235-ON-SEP8` (64 GPUs separated) and `Q235-ON8` (64 GPUs
  colocated); `-MX` variants for MXFP8 generation (not `Q235-ON8`), `-F8` for
  FP8 (Qwen3-32B only).
- Overrides are OmegaConf dotlist, no spaces in values; `{hosts[0].ip}` and
  `{rdma.interface}` expand from the site file ([site.example.yaml](../../../examples/site.example.yaml)).
- Results land in `<results_dir>/<time>-<label>/<id>/trainer.log`.
- `--no-check` when the configuration differs from the entry's: its throughput check
  holds the entry's own configuration.

## Pitfalls

- `run_grpo.sh` defaults `NCCL_SOCKET_IFNAME=ens11np0`; one-node entries set it to
  `{rdma.interface}`. A trainer group across nodes needs `GLOO_SOCKET_IFNAME`, or
  Gloo advertises 127.0.0.1.
- On the 261125 image's torch, colocated runs set `PYTORCH_ALLOC_CONF` and
  `PYTORCH_CUDA_ALLOC_CONF` empty: with `expandable_segments` a sleeping ATOM keeps
  its memory, and CUDA IPC of a VMM buffer fails.
- The ATOM compile cache lives under `<root>/<Ray job id>/replica_N`, and a fresh
  Ray cluster's first job id is always the same: a cache from another precision, TP
  size or ATOM checkout is loaded as is and fails (or misbehaves) in warmup. Give
  each its own `ATOM_TORCH_COMPILE_CACHE_ROOT`. A fresh cache costs about 2 minutes
  per replica on the first run.
- For ATOM TP > 1 the Ray launcher disables custom all-reduce by default.
  With custom all-reduce off, the default all-gather uses RCCL too.
  An explicit `ATOM_USE_CUSTOM_ALL_GATHER` overrides the default. Older launchers
  may need `--env ATOM_USE_CUSTOM_ALL_GATHER=0` with a sleeping replica.
- The Q32 and Q235 entries were measured with custom all-reduce on
  (`ATOMRL_DISABLE_CUSTOM_AR=0`) and keep it.
- The eight 400 Gb/s NICs per node are rail-only: only same-index NICs reach each
  other. Every data-parallel group needs the same GPUs on each node (14 + 18 or
  18 + 14 splits fail with `status=12` at the first training collective), and eight
  nodes need `NCCL_CROSS_NIC=0` (the eight-node entries set it). Inside a container the NICs work only with the
  host's matching `libionic` mounted; check `ibv_devices` in every container.
- Pre-build aiter's kernels (`AITER_JIT_DIR` on the node's disk): a kernel compiled
  during the measured steps adds 35-40 s to that step. After changing the tuned
  block-FP8 GEMM table, rebuild that one GEMM module into its own directory (the MXFP8
  table needs no rebuild).
- Size a colocated KV cache by the GPU with the least free memory at wake-up, over
  full 10-step runs: free memory differs between ranks (235B at 0.80 once had
  69.8 GB free on one GPU against about 70-72 GB needed).
- 2048 samples not divisible by the trainer count skip row balancing silently.

## Candidate Priorities (GRPOPerf)

In order of measured payoff, each with why it computes the same training and why
it is faster. "Pre-alignment" numbers were taken before GRPOPerf ran NeMo-RL's GRPO
(KL 0, one old-log-prob forward); the mechanisms, and so the relative effects, carry
over.

1. **Fused MoE permutations** (`moe_permute_fusion=true`, level A).
   - Equivalent: the same tokens are copied to the same experts, sorted by the same
     chunk order and combined with the same router weights; only the kernels change.
     Copies and sorts are exact; the weighted unpermute can sum a token's top-k
     outputs in another order, a bf16 rounding difference that the step-1 comparison
     and the gate cover. It is NeMo-RL's default.
   - Faster: unfused, each MoE layer runs three separate permutation passes over the
     token tensor (top-k copy before the all-to-all, `sort_chunks_by_idxs` either
     side of it, the weighted unpermute after combine), and `sort_chunks` needs the
     per-chunk token counts on the host: one device-to-host copy and stream sync per
     layer and micro batch, during which the GPU idles. TE's fused kernels do each
     pass once on the device, with no sync. Measured pre-alignment: old-log-prob
     forward -9.8%, training -9.3%. The gain grows with local experts, top-k and
     micro batches; none for dense models.
2. **Rebalance trainer and rollout GPUs in 1-step off** (level A).
   - Equivalent: the same 2048 samples per step, the same one-step staleness and one
     optimizer step; only which GPUs train and which generate, and the expert
     parallelism of training (EP4 x DP3 instead of EP8), which partitions the same
     experts differently. The data-parallel gradient reduction is an fp32 sum in
     another order, a rounding-level difference.
   - Faster: a 1-step-off step is max(generation, forwards + training) + sync. At
     8 + 8 the trainers are the slower side and the rollout GPUs wait. Moving four GPUs
     to training shortens the critical side; generation, now with twice the rows per
     replica, stays shorter because MoE decode is bound by reading the experts'
     weights, which more rows per replica share. B2 / F2 at 12 + 4: +13% pre-alignment.
     Decode time per step fits `a + c x rows per replica` from two measured points
     (predicted 126 s, measured 126 s); training does not scale with trainer count
     (smaller EP, gradients across nodes, an uneven sample split: 138 s against 104 s
     predicted linearly).
3. **Find the critical path first.** Not a change, but it decides which ones can
   help: in 1-step off, when generation is slower than the forwards plus training,
   shortening training gains nothing (B3 / F3: generation 132-134 s, the other side
   126-127 s).
4. **FP8 rollout where the task allows it** (level B: rollout log-probs change).
   - Equivalent within a tolerance: the policy is trained in BF16 and only the
     sampler's weights are quantized (attention, router and `lm_head` stay BF16);
     the importance-sampling correction weighs each token by the train / rollout
     probability ratio, and `token_mult_prob_error` measures the mismatch every step.
     Allowed only where the reference also runs FP8 generation.
   - Faster only when decode reads weights: Qwen3-30B-A3B decode reads nearly every
     expert per step, so FP8 halves those bytes (13% faster decode). Dense Qwen3-8B
     with many rows per replica spends 77-91% of decode bytes on the KV cache, so FP8
     weights help little (F4: +1.3% only with a tuned GEMM table). Dense Qwen3-32B
     gains from MXFP8 generation with a tuned table (1,802 against 1,673
     tokens/s/GPU on-policy).
5. **Memory and sync settings** (`gpu_memory_utilization`, sync buckets, sleep level;
   level A, no value changes) only when the timings show room: B4's weight sync is
   2.9 s, so bucket sizes are not worth a run.

Found in the later rounds, after the alignment (final numbers in
[performance_journey.en.md](../../../examples/GRPOPerf/report/performance_journey.en.md)):

6. **Expert placement by measured load** (`moe_expert_placement`, level A).
   Equivalent: only which rank holds an expert changes. Faster: every all-to-all and
   grouped GEMM waits for the busiest rank, which drops from 1.55x to 1.26x the mean.
   Measured: one node training -7.7%, reference -10%; two nodes +3.0% to +5.3% on the
   four 30B rows.
7. **Skip the frozen router's weight gradient** (built in, level A). Equivalent:
   autograd discarded it; loss, gradients and updates bit-identical (unit test).
   Faster: an fp64 GEMM reduced over tokens at 4.6 TFLOP/s, 73% of the fp64 router's
   extra cost. Measured: 30B training -3.2%.
8. **Log-prob forwards in the training row order, sorted top-k** (level A).
   Equivalent: a row's log-prob does not depend on the worker. Faster: length-balanced
   shards. Measured: 30B reference 19.7 -> 16.7 s (+2.1%); the reference and training
   forwards agree to -2.4e-9 in step-1 `ref_kl`.
9. **Dense models: TP1 x DP before TP** (level A). Equivalent: layout and memory
   placement only (recomputation, reference weights in host memory, gradient buffers
   released). Faster: MI355X's eight GPUs are a full mesh with one link between each
   pair, and at TP2 / TP4 the collectives took 35-51% of 32B's reference forward and
   training. Measured: screening on-policy +35%, 1-step off +55%. Re-compare
   generation's TP whenever the sync cost changes: 32B on-policy at TP1 x 16 instead
   of TP2, generation 136 -> 122 s (+5.6%).
10. **Colocated weight sync overlapping the driver's memory clearing** (level A).
    Equivalent: only when the engine wakes. Faster: the trainers free about 164 GiB a
    GPU each step and the driver clears it for seconds; waking into it evicts the
    trainers' memory (it deadlocked a later collective). Wait on the device's used
    VRAM in sysfs, not on `torch.cuda.mem_get_info()`, which counts freed memory at
    once. Measured: 32B sync 11.3 -> 7.5 s, +1.7%.
11. **Big MoE: export the weights only for the sender** (level A). Equivalent: the
    exported tensors are byte-identical. Faster: the pipeline-parallel export gave
    every rank a full model copy, though the RDMA sender is the only consumer.
    Measured: 235B sync 197 -> 50 s on 200 Gb/s, step -23%. Work out who needs the
    bytes before counting calls: batching the small tensors changed nothing.
12. **Colocate a big MoE once the weight receive is fast** (level A). Equivalent:
    layout and sync only; every GPU receives the same bytes. Faster: 235B on 64 GPUs
    with 8 replicas of 64 sequences decodes faster than 2 of 256 (generation
    204.4 -> 133.0 s), but only after the colocated receive relays each 4 GiB bucket
    along the GPUs (492 -> 87 ms). Measured: 153 -> 193 tokens/s/GPU (+26%) at
    generation TP8; 179 (+17%) at TP4, which the gate needs. One 32-GPU step suggested about 7% from more replicas; measure replica
    scaling at the target size.
13. **Every NIC** (level A): one 32B gradient reduce-scatter + all-gather
    8.1 -> 2.1 s, 235B sync 50 -> 21 s.
14. **Memory** (level A): 8B on-policy KV cache 0.60 -> 0.68 once a rotary-table cache
    that pinned freed segments is cleared (+1.6% on the same node; ATOM's log shows
    the preemptions, the trainer's counter does not); `expandable_segments` off on
    separated rows (+1.9% on 8B and 30B 1-step off).
15. **Level-B kernels where a profile shows an untuned one**: Triton RMSNorm backward
    for hidden 5120 (training -6.1 s a step, gate unchanged); a tuned MXFP8 GEMM
    table for 32B generation (155.4 -> 98.0 s, +22%); a tuned block-FP8 table (32B
    +4.3%, 8B +1.3%). Tune only the shapes in use: a full aiter tuning has about
    2,400 candidates a shape.

Not optimizations: skipping a forward the reference runs (`force_on_policy_ratio`
where the reference recipe does not set it), dropping or changing the KL or any loss
term, truncating prompts or responses, changing the batch or the staleness,
`bypass_mode`. Each makes a step cheaper by computing a different training.

## Layout And Network (2 x 8 MI355X, one usable 200 Gb/s NIC per node)

- Keep per-layer communication (EP, TP) inside a node; across nodes only what
  happens once a step (weight sync, data-parallel gradients). EP16 across the two
  nodes: 6.7x slower than EP8.
- Dense Qwen3-8B fits one GPU: TP2 + SP trains 2.4x slower than TP1 x DP (223 s
  against 93 s), TP2 x PP4 slower still (NeMo-RL's B3 / B4 layouts: about 2,700 and
  2,300 tokens/s/GPU against about 6,300, pre-alignment).
- With the default settings, cross-node fp32 gradient reduction does not overlap
  compute (about 3.8 s, 2% of B1's step). On `megatron_native`,
  `overlap_grad_reduce: true` starts it during the last backward.
- The Qwen3-32B and Qwen3-235B-A22B rows (2 to 8 nodes) ran with eight 400 Gb/s NICs
  per node (rail-only, see Pitfalls); the Qwen3-30B-A3B rows on one 200 Gb/s NIC.

## Correctness Notes

- ATOM occasionally returns a single token with a rollout log-prob near 0 where
  training has about -20, pushing `token_mult_prob_error` to tens or 1e9 for that
  step. An HF reference confirmed the rollout side is off. Repeat a run whose last
  step hits one.
- On a MoE the separate old-log-prob forward and the training forward already differ
  (`ppo_kl` 1e-5 to 5e-5, dense about 1e-6), and taking the old log-probs from the
  training forward lowered B1's gradient norm by about 28% (dense B4 unchanged).
  NeMo-RL's recipes do the same; compare gradients offline before calling the two
  equivalent elsewhere.
- NeMo-RL's fp64 router is the main cost of its GRPO settings on the MoE: B1-1N trains
  in 106.4 s a step with it, 95.2 s with fp32 (reference forward 40 s against 36 s). That
  was measured before item 7 above (skip the frozen router's weight gradient), whose fp64
  GEMM was 73% of the extra cost. An fp32 router is not an equivalent fix (near-tied top-k
  choices differ). The KL term adds about 2%; freezing the router changes
  nothing measurable.
- `ref_kl` at step 1, when the policy is still the reference, is the difference
  between two forward paths: about -2.4e-9 with the training row order and the
  sorted top-k. Without them it was 8e-5 on Qwen3-8B and 1.7e-3 on Qwen3-30B-A3B
  (routing flips).
- `bypass_mode` changes the training semantics (level C); it is not a way to skip
  a forward.
- Generation's tensor parallelism changes the gate: 235B colocated passed in 1 of 5
  runs at TP8 and 2 of 2 at TP4. Standalone generation on one node reproduces it at
  TP8 and not at TP4 (a generation-side numerical issue under investigation); TP4
  reduces rather than removes it, and is about 8% slower.
- An HF transformers BF16 recompute of 235B colocated outlier sequences sided with
  training in 49 of 60: the generation side was wrong.
- 235B `ptpc_fp8` generation (at TP8): the gate and `grad_norm` went NaN together at
  step 5, the NaN gradient was applied, and the average response length then rose
  from 5,485 to 6,795 at accuracy 0. Those rows are n/a.
- MXFP8 generation on dense Qwen3-8B on-policy has no passing run: single-token
  outliers on digits, which an HF fake-quantization check traces to the W8A8 numerics
  themselves, not to a kernel.
- Convergence (GRPOPerf): NeMo-RL's own Llama-3.1-8B-Instruct example
  (`grpo_math_8B_megatron`) on AtomRL raises validation accuracy from 0.418 to 0.529
  over its first 300 steps, and the tables' Qwen3-8B on-policy and Qwen3-30B-A3B
  1-step off configurations at learning rate 3e-6 gain +0.052 to +0.065 in MATH-500
  accuracy (mean of 4 samples, evaluated every 20 steps) in 200 steps with every
  generation precision. At the performance recipes' 3e-7 the policy barely moves,
  hence the training learning rate. Details:
  [correctness.en.md](../../../examples/GRPOPerf/report/correctness.en.md).

## Measured Results (GRPOPerf final measurement, NeMo-RL's GRPO)

Mean of the gate-passing runs, steps 3-8. In 1-step-off rows generation overlaps the
trainers.

| Case | Configuration | Tokens/s/GPU | Step (s) | Phases (s) |
|---|---|---|---|---|
| B1 | colocated EP8 x DP2, permute fusion, expert placement, sorted top-k | 2,720 | 154.3 | generation 71.3, reference 17.9, training 58.0, sync 6.9 |
| B2-12P4 | 1-step off, 12 + 4, as B1, `expandable_segments` off | 3,163 | 132.8 | generation 128.1 (overlapped), reference 26.2, training 88.0, sync 4.0 |
| B4 | colocated TP1 x DP8, KV 0.68 | 5,511 | 156.3 | generation 83.9, reference 15.3, training 50.8, sync 6.0 |
| B3 | 1-step off on one node | 6,349 | 135.7 | generation 133.8 (overlapped), reference 29.2, training 98.8, sync 0.5 |
| Q32-ON | TP1 x DP16, generation TP1 x 16 | 1,673 | 255.1 | generation 122.0, reference 31.3, training 94.6, sync 7.1 |
| Q32-OFF | 1-step off, 32 GPUs, training as Q32-ON | 1,652 | 129.0 | generation 122.7 (overlapped), reference 31.3, training 94.7, sync 2.1 |
| Q32-ON-MX | as Q32-ON, MXFP8 generation, tuned table | 1,802 | 236.1 | generation 103.2, reference 31.1, training 94.1, sync 7.5 |
| Q235-ON8 | 64 GPUs colocated, generation TP4 | 179 | 249.8 | generation 157.0, reference 11.7, training 41.3, sync 39.7 |
| Q235-ON-SEP8-MX | 64 GPUs separated, MXFP8 generation | 156 | 285.2 | generation 198.1, reference 14.1, training 49.8, sync 23.2 |

All four tables: [report.en.md](../../../examples/GRPOPerf/report/report.en.md); a command per row:
[strategy_report.en.md](../../../examples/GRPOPerf/report/strategy_report.en.md).

## Dead Ends (AtomRL on the 261125 image)

| Attempt | Result |
|---|---|
| MoE `flex` dispatcher (MORI) | the image's megatron-core has no MORI fields; fails at start |
| ATOM rollout with EP | the weight reload refuses expert-parallel MoE layers |
| ATOM `data_parallel_size > 1` | exclusive with the RDMA weight sync |
| Qwen3-30B-A3B one-node colocated, `gpu_memory_utilization=0.75` | ATOM runs out of memory waking its KV cache after step 3; 0.65 works, with little margin once the actors also hold the reference weights (one run with a trainable router ran out at step 4) |
| Megatron native FP8 training (TE `tensorwise`) | 30B grouped expert GEMMs slower than BF16 (no tuned hipBLASLt kernels); TE has no `blockwise` or `mxfp8` on ROCm. With an earlier, two-launch version of the grouped quantizer still 3-7% slower than BF16 training, and no run passes the gate |
| Expert all-to-all overlapped with compute (`overlap_moe_expert_parallel_comm`) | bit-identical, but two micro batches' activations stay alive: out of memory on the 30B rows |
| Collective-library tuning for the expert all-to-all (7 settings) | within 1%; the loss was load imbalance, fixed by expert placement |
| Uneven 1-step-off splits on the rail-only network (14 + 18, 18 + 14) | `status=12`; PXN lets the all-to-all through but not the data-parallel ring |
| 235B colocated on 32 GPUs | does not fit: about 118 GB a GPU for training plus about 59 GB of generation weights |
| 32B: RMSNorm forward in Triton too; block recomputation of only 40 of the 64 layers with fp32 gradient buffers | reference forward 30.7 -> 35.2 s; out of memory (each layer kept costs about 1.9 GB) |
| Weight fan-out with one stream per destination GPU | 2.3x faster, against 5.7x for relaying the bucket along the GPUs |
| 8B: larger micro batches; more reward workers; another attention kernel | out of memory at step 1; 83.3 vs 83.2 s; 86.1 vs 83.2 s |
