# DeepSeek-V4.1-Flash RL on MI355X: Reference

Numbers come from `examples/DSv41RL/measured/runs.csv` unless a source is named.
Settings are the ones in the example configurations
`configs/dapo_dsv41_flash_lora_routed_1node.yaml` and `configs/grpo_dsv41_flash_fullparam_2node.yaml`.

## Switches

**Environment**

| Variable | Value | Why |
|---|---|---|
| `GPU_MAX_HW_QUEUES` | 4 | With 8, the trainer and ATOM hold 27-28 KFD queues per GPU, past what the hardware scheduler maps at once; training kernels are suspended about 30% of the time. Full-parameter 237.0 → 204.3 s, LoRA +69 s per step when set back to 8 |
| `ATOM_TOKEN_GRAPH_SIZES` | empty (full-parameter) | Skips prefill token-graph capture, where wake-ups hung (see Failures) |
| `ATOM_UTILITY_TIMEOUT_S` | 900 (default 300) | Two-node re-capture at a wake-up can exceed 300 s and lose the job; a wake-up that really hangs still fails within 15 minutes |
| `ATOMRL_DISABLE_CUSTOM_AR` | 0 | AtomRL turns ATOM's custom all-reduce on only when this is 0; ATOM rebuilds the communicator at every sleep so it no longer leaks |
| `NVTE_USE_GROUPED_GEMM_TRITON` | 1 (`run_dsv41.sh`'s default) | Transformer Engine's MoE grouped GEMM on Triton: hipBLASLt's Stream-K grouped GEMM can deadlock in the first step's log-prob pass (see Failures) |
| `ATOM_NATIVE_GROUP32_BF16` | 1 (full-parameter; default 0) | Serves the dense layers in BF16 so the full sync is a copy, as Miles does |
| `ATOM_AITER_FLYDSL_MOE_KERNELS` | the example's `aiter_patch/moe_kernels.py` (routed-expert LoRA, when aiter lacks the hook; it loads `silu_and_mul_fq.py` from the same directory) | Lets the LoRA delta enter the FP4 MoE before the activation |
| `FLYDSL_RUNTIME_CACHE_DIR` | a writable directory | The image's precompiled FlyDSL cache is owned by root |
| `RAY_AUTH_MODE` | disabled (two nodes) | Ray 2.61 turns on token auth by default |

**Training** (under `policy.training.megatron_cfg.` unless noted; values from
`configs/dapo_dsv41_flash_lora_routed_1node.yaml` and `configs/grpo_dsv41_flash_fullparam_2node.yaml`)

| Switch | LoRA | Full | Measured effect |
|---|---|---|---|
| `dsv41_lora` | rank 32, alpha 32, layers 20-39, `merge: false`, targets `attn.wq_a, attn.wkv, attn.wq_b, attn.wo_a, attn.wo_b, ffn.shared_experts.w1/w3/w2, ffn.experts` | — | routed-expert LoRA adds +4.5 s update, +0.9 s old-policy; the routed adapter shares the model-width factor across experts (`RoutedExpertLoRA`) |
| `dsv41_sparse_attention_kernel` | true | true | update 363.6 → 259.9 s, step −103 s (LoRA, same node); also frees the memory the packing below needs |
| `dsv41_mhc_kernel`, `moe_permute_fusion` | true, true | true, true | LoRA 237.8 → 198.8 s (three runs each) |
| `dsv41_logprob_attention`, `dsv41_logprob_mhc` | reference, reference | reference, reference | keep the old-policy pass on the update's kernels; mixing them doubled the loss on a small model |
| `dsv41_bf16_gemm` | true | true | update −3 to −4% |
| `enable_dynamic_batch`, `max_tokens_per_gpu`, `log_prob_max_tokens_per_gpu` | true, 10,240, 20,480 | false (one sequence per micro-batch; 128 sequences a step) | packing off costs +65 s per LoRA step |
| `recompute_granularity`, `dsv41_recompute_parts` | full, false | full, default (nested) | update −11% (LoRA) |
| `empty_cache_between_passes` | true | true | lets the larger packing fit (no `expandable_segments` on ROCm here) |
| `dsv41_train_routed_experts`, `moe_router_freeze_gate` | — | true, true | full-parameter as Miles |
| `expert_optimizer_stream` | — | `{master: host, moments: disk, moment_dtype: bf16, dir: <node-local NVMe>, check: true}` | master on disk costs +48 s per step (update 86.2 → 134.2 s, all disk I/O) |
| `offload_params_during_rollout` | — | true (pinned host memory) | offloading to NVMe instead costs about +25 s per step |
| `weight_sync.backend` (top level) | adapter sync (`merge: false`) | `ipc_tensors`, `bucket_size_mb: 1024` | zero-copy on the same GPU; the other pipeline stage arrives one bucket per round |
| `weight_sync.settle_before_kv_wake_s` | — | 30 | waits for the driver to reclaim the trainer's freed memory before waking the KV cache |
| `moe.r3` (top level) | — | `enabled: true`, `replay_mode: hard_assignment` (the trainer asks ATOM to return routed experts) | routing replay; on a small model the train-inference KL dropped 0.39 → 0.07 |
| `deterministic_mode` | — | true (as Miles) | |
| `dsv41_quant_points` | `attn_out_fp8: true`, the others false | same | training-side fake quantization points |
| `algorithm.skip_zero_advantage` | optional row | optional row | covers both the update and the old-policy pass; LoRA 203.0 → 118.6 s, full-parameter 140.6 → 125.8 s; denominator stays the full batch; training accuracy stays within the run-to-run spread (four 40-step runs each way: −0.005 ± 0.013); `actor/entropy` then covers the trained rows only; rejected with a KL or entropy term |
| `algorithm.score_zero_advantage_rows` | false | false | true adds a forward to score π_old on every row, so mismatch metrics cover the whole batch again |

**ATOM** (under `policy.generation.`)

| Setting | LoRA | Full |
|---|---|---|
| tensor / expert parallel | `atom_cfg.tensor_parallel_size` 4, `engine_kwargs.enable_expert_parallel` true (2 replicas on 8 GPUs) | `atom_cfg.tensor_parallel_size` 8, `atom_cfg.expert_parallel_size` 8 (one engine per node) |
| `vllm_cfg.max_num_seqs` | 512 (each replica takes its whole batch at once) | 64 |
| `atom_cfg.gpu_memory_utilization` | 0.86 (0.85 runs out of KV with the routed adapters; 0.90 without expert parallel) | 0.556 with the KV cache resident |
| `engine_kwargs.sleep_keeps_kv_cache` | true, as in the full-parameter config | true |
| `engine_kwargs.allocate_weights_on_sync` | — | true |
| `engine_kwargs.lora_config` | rank 32, alpha 32, same targets as training | — |
| KV | `kv_cache_dtype` bf16, `index_cache_dtype` fp8, block 16, no prefix caching | same |
| sleep | `sleep_keeps_weights: true` | `sleep_keeps_weights: false` (no host copy; every weight comes back through the sync); `engine_kwargs.sleep_keep_params: ["attn.indexer.", "ffn.gate.", "vision.", "aligner.", "image_"]` stay (never synced); about 7.2 GiB per GPU stays on the device while asleep |
| CUDA graph | `compilation_config.level` 0, capture sizes 1-8, 16, 32, 64, 96, 128, 192, 256, 384, 512 | `compilation_config.level` 0, `enforce_eager: false`, decode only (`ATOM_TOKEN_GRAPH_SIZES` empty) |

- BF16 routed experts come from the checkpoint, not a switch: `tools/convert_bf16_experts.py`
  writes `expert_dtype: bf16` into its `config.json`.
- R3: `moe.r3.enabled: true` makes AtomRL ask ATOM to return the routed experts
  (`enable_return_routed_experts`); the LoRA examples keep it off.
- ATOM's mono decode path does not support LoRA, R3 or BF16 dense layers and turns itself off
  when any is on.

## Reading A Step

- Colocated step = generation + old-policy log-prob + update + weight sync, in series.
- LoRA (203.0 s): 62.7 / 39.8 / 90.5 / 9.4 s. Generation is latency-bound: each
  decode step is about 27 ms and barely changes with batch size; the truncated half
  of the responses runs all 2,048 steps together.
- Full-parameter (140.6 s): 32.4 / 5.4 / 69.0 / 33.7 s. The update includes about
  47 s of streamed Adam, 36 s of it waiting on NVMe; the sync is the zero-copy transfer
  (28.6 s), parking the trainer's parameters (2 s) and waking ATOM's KV cache (3 s). GPU compute is a small part: about 2 PFLOP per GPU per step, under 1 s at
  BF16 peak.
- Profiles: concurrent streams overlap; TE runs grouped expert GEMMs on four streams,
  so summing kernel times overstates them about 3x. Use GPU occupancy over time.
- A training-only benchmark (no ATOM) measures kernel gains; the colocated run kept
  75-95% of them.

## Host Memory, Disk And One-Time Costs (full-parameter, per 8-GPU node)

| Item | Size | Where |
|---|---|---|
| Expert fp32 master (33.97B parameters per GPU x 4 B x 8) | 1.09 TB | pinned host memory (`master: host`) |
| Trainer BF16 weights offloaded during generation (1,145 GiB over 16 ranks) | 0.61 TB | pinned host memory |
| BF16 Adam moments | 1.09 TB, read and written in full every step | node-local NVMe; streamed Adam about 47 s per step, 36 s of it waiting on I/O |
| Measured at a weight sync | about 2.27 TB used of about 2.9 TB | |
| Master on disk instead (not enough host memory) | 2.17 TB on NVMe | update +48 s per step; the first step gets shorter (no master to pin) |

- Evict the model files from the page cache once the model is loaded (`posix_fadvise`
  DONTNEED on the checkpoint files; no root needed). Otherwise over 500 GiB of page cache
  squeezes host memory and driver allocations stall during re-capture.
- One-time: Ray and Megatron about 1.5 min; the two ATOM engines start one after the other,
  about 6.5 min each; the first step takes 340-373 s against about 165 s later (pinning the
  master and first-time captures).

## Failures

| Symptom | Cause | Fix |
|---|---|---|
| Every training kernel 1.4-1.8x slower only in the colocated run | Hardware queue oversubscription (`GPU_MAX_HW_QUEUES=8`) | Set 4; count queues in `/sys/class/kfd/kfd/proc/*/queues/*/gpuid` |
| Free memory before each wake-up drops 1-2.4 GiB; resource error after 5-8 wake-ups | CUDA graph re-capture leaks: torch BLAS workspace, a new stream per capture, RCCL MSCCL, custom all-reduce IPC handles to graph buffers | ATOM rebuilds the custom all-reduce communicator at sleep; log pre-wake free memory every step |
| "Custom all-reduce off" runs still leak | The environment switch only turns off all-gather; ATOM binds the all-reduce at import | Pass `disable_custom_all_reduce` in engine kwargs and also turn off custom all-gather; costs about 10% generation, so fixing the leak is better |
| A wake-up hangs about 295 s while capturing prefill token graphs; ranks wait 7 to 1 | One rank's memory allocation stalls in the driver while another process on the same GPU frees or allocates a large block | Skip prefill token graphs; wait for memory to settle before waking the KV cache |
| Waking ATOM weights takes 15-41 s | ATOM asks for the memory the trainer freed in the same second; the driver reclaims about 20 GB/s | `allocate_weights_on_sync` |
| One node re-captures much slower than the other | Host memory pressure: the model files sit in the page cache | Evict them after loading |
| Single-node LoRA without sleep fails with RCCL out of resources | Not enough memory for both | Sleep ATOM between phases |
| Trainer OOM after turning on expert parallel in ATOM | ATOM turned the freed weight memory into KV, which stays during training | Lower `gpu_memory_utilization`; count the per-slot state pool |
| A run stalls in the first step's old-policy log-prob pass, without an error: on one rank a few workgroups of hipBLASLt's Stream-K grouped GEMM never leave the Stream-K fixup wait, the other ranks block in the MoE all-to-all | hipBLASLt's Stream-K kernels for the MoE experts' grouped GEMM deadlock (ROCm 7.2.4 / Transformer Engine 2.15; 8 of 69 single-node LoRA runs) | `NVTE_USE_GROUPED_GEMM_TRITON=1`, `run_dsv41.sh`'s default: the grouped GEMM runs on Triton and the Stream-K kernel is never launched (34 runs since, none stalled; step time within about 1%). Applies to BF16 with `gradient_accumulation_fusion` off |
| Importance weights wrong at temperature ≠ 1 | Rollout scored sampled tokens at temperature 1, the trainer at the sampling temperature | Score at the sampling temperature on both sides |
| Two identical training forwards differ | `topk` ties are non-deterministic in this torch | Break ties by the smaller index |
| `torch.compile` fails | Inductor calls `nvcc` (permission) and emits `libdevice.fma`, missing in this Triton | Use hand-written Triton kernels |
| Loss doubles after a kernel swap in one pass | Old-policy and update passes on different kernels | Keep both passes on the same kernels |
| Routed-expert LoRA refused or wrong in ATOM | aiter's FlyDSL MoE stage 1 lacks the `pre_act_hook` the LoRA delta needs | Point `ATOM_AITER_FLYDSL_MOE_KERNELS` at the example's `aiter_patch/moe_kernels.py` |
| Routed-expert adapter values wrong with expert parallel off | aiter `silu_and_mul_fq` does not pad the scale span to 8 columns (TP4 intermediate width 640) | Keep expert parallel on, or apply the example's `aiter_patch/silu_and_mul_fq.py` |
| ATOM's DeepSeek-V4.1 MoE asks for `tensor_model_parallel_all_reduce_add` | The image's aiter predates the change that adds it | Use an image with newer aiter, or a shim |
| `PermissionError` at the first weight sync | A read-only `tokenizer.json` left by an earlier run in the host's `/dev/shm` sync directory | Copy with a writable mode (fixed in AtomRL) or move the directory away |
| OOM when a run starts right after another | The previous run was still in its update | Start only after the previous log prints its exit line |
| Mismatch metrics look smaller with `skip_zero_advantage` | They cover only the trained rows | Read them as such, or set `score_zero_advantage_rows` |
| Distributed checkpoint of full-parameter saves only 48 of 384 experts | It treats the 8 EP ranks' local expert names as replicas and keeps one | `ATOMRL_CHECKPOINT_FORMAT=rank_local` |
| `skip_zero_advantage` refused together with routing replay, or a batch with all advantages zero skips the optimizer step | Older AtomRL | Use a version where both are handled (the example's branch) |
| A two-node run exits at start | A data path exists on one node only | Check every path on both nodes before launching |
| The patched `moe_kernels.py` stops matching after an image change | It is aiter's file at the image's commit plus the hook | Redo the patch for the new aiter, or drop it once aiter carries `pre_act_hook` |
| ATOM refuses partial syncs after a failed sync | The weights are marked incomplete | Run one full sync |
| ATOM refuses FP8 tensors in a sync with `ATOM_NATIVE_GROUP32_BF16=1` | The dense layers are BF16 there; casting would drop the scales | Send unquantized BF16 |
| ATOM refuses base weights in a sync with LoRA on | A LoRA model takes adapters only; the base stays as loaded | Send adapters only (`merge: false`) |
| One extra graph re-capture (about 5 s) in the first sync | A routed-expert adapter turned non-zero switches that layer to the adapted path | Expected once |
| Trainer OOM with `sleep_keeps_kv_cache` | The KV pool stays allocated through training | Size `gpu_memory_utilization` to what the rollout needs |

## Do Not

- MTP speculative decoding at this batch: lossless, 3.3 tokens accepted per forward,
  but each verification processes 6x the tokens and generation got 7-10% slower.
- Swap the MoE communication backend to fix all-to-all time: about 60% of it waits for
  the busiest rank (expert imbalance); a new backend saves 4-6 s per step.
- Merge LoRA into the FP4 base for sync: every step would dequantize, add and requantize
  20 layers x 384 experts.
- Put skipped zero-advantage rows' loss into a smaller denominator.
- Chase the train-inference gap with batch invariance alone: with both sides batch
  invariant (`ATOM_DETERMINISTIC=2` cuts rollout throughput 29%, +10.8% per LoRA step) |Δ|
  stays at 0.045; the gap comes from FP8 quantization points amplifying small differences
  through expert selection. Matching every training operator to ATOM's halves the error in the
  first layers and still ends at 0.043-0.045 after 40 layers.
- Keep a second aiter patch that avoids split-K in the routed-LoRA first stage: it saves about
  0.7 s a step for three more patched aiter files.

## Measured Results

| Row | Hardware | Step | Convergence |
|---|---|---|---|
| LoRA (with routed-expert LoRA) | 8 x MI355X | 203.0 s (25-step mean 206.4 s), median of three runs | validation 50.5 → 67.6% in 25 steps |
| LoRA, rows with gradient only | 8 x MI355X | 118.6 s (124.4 s), median of three runs | 50.6 → 67.9% |
| Full-parameter | 16 x MI355X | 140.6 s (median, 80 steps) | validation 0.49 → 0.80 in 80 steps |
| Full-parameter, rows with gradient only | 16 x MI355X | 125.8 s (median, 80 steps) | 0.49 → 0.78 |
| Full-parameter, optimizer fully on NVMe and eager rollout (earlier configuration) | 16 x MI355X | 420.0 s | — |
| Miles ported to the same 16 x MI355X, tuned (`miles-mi355x/`) | 16 x MI355X | 291.9 s (median of steps 4-24; AtomRL 145.0 s on the same steps) | see `report/miles-mi355x.zh.md` |
