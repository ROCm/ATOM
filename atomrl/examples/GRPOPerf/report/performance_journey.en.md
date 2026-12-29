# From first runs to the final measurement: what was optimized, what was fixed, and the evidence

> AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X, running the GRPO performance cases defined by NeMo-RL v0.8. [中文](performance_journey.zh.md). How every run was checked (NeMo-RL's metric and gate) and the convergence results: [correctness.en.md](correctness.en.md). The method is kept as an agent skill in this repository, [`atomrl/.claude/skills/atomrl-strategy-search/`](../../../.claude/skills/atomrl-strategy-search/SKILL.md) (§5).
> Final numbers come from the final measurement (all rows except Qwen3-235B-A22B on one frozen code version, two or more 10-step runs, steps 3-8, NeMo-RL's metric and correctness gate). Per-change numbers come from controlled comparisons recorded during the search: the same code base, differing only in that change. Only changes that keep NeMo-RL's algorithm, work per step and number formats count (level A); level-B kernel changes are marked; anything that changes the training semantics is reported separately and never counted.

## 1. At a glance

The starting point is the first configuration that ran NeMo-RL's recipe after the algorithm was aligned with NeMo-RL (same software, same code base, same seed for the 30B comparison); for Qwen3-8B it is two runs each of 30 November 2026. The runs behind it are `b1-aligned` and `b2-aligned` in [measured/runs.csv](../measured/runs.csv) for Qwen3-30B-A3B and, with their commits, [measured/start_runs.csv](../measured/start_runs.csv) for the rest. Earlier numbers are left out: before the alignment the runs did different work per step.

| Case (GPUs, generation) | Starting point: tokens/s/GPU | Final: tokens/s/GPU | Gain | Main levers |
|---|---|---|---|---|
| Qwen3-30B-A3B on-policy (16, BF16) | 2,543 | 2,720 | +7.0% | expert placement by measured load, skipping the frozen router's weight gradient, log-prob forwards in the training row order |
| Qwen3-30B-A3B 1-step off (16, BF16) | 2,800 | 3,163 | +13.0% | the same, plus `expandable_segments` off; the 12 + 4 GPU split and permute fusion were already in the starting point |
| Qwen3-32B on-policy (16, BF16) | 1,002 | 1,673 | +67% | training at TP1 × DP16, all eight 400 Gb/s NICs, weight sync overlapping the driver's memory clearing, Triton RMSNorm backward (level B) |
| Qwen3-32B 1-step off (32, BF16) | 819 | 1,652 | +102% | training at TP1 × DP16, the 400 Gb/s NICs, Triton RMSNorm backward (level B) |
| Qwen3-32B on-policy (16, MXFP8) | 938 | 1,802 | +92% | as BF16, plus a tuned MXFP8 GEMM table (level B) |
| Qwen3-32B 1-step off (32, MXFP8) | 819 | 1,664 | +103% | as BF16, plus a tuned MXFP8 GEMM table (level B) |
| Qwen3-235B-A22B (32, BF16 / MXFP8) | 153 / 154 | 215 / 218 | +41% / +41% | weight export assembled only for the sender, the 400 Gb/s NICs |
| Qwen3-235B-A22B (64, BF16) | 153, separated | 179, colocated | +17% | colocating training and generation on all 64 GPUs, made possible by rewriting the colocated weight receive |
| Qwen3-8B on-policy / 1-step off (8, BF16) | 5,376 / 6,252 | 5,511 / 6,349 | +2.5% / +1.6% | no faster equivalent configuration; on-policy more KV-cache memory once a cache-pinning bug was fixed, 1-step off `expandable_segments` off |

- The 235B 32-GPU rows ran on half the case's 64 GPUs and are kept as references; the tables count the 64-GPU rows. The 64-GPU colocated layout generates at tensor parallelism 4; tensor parallelism 8 is about 8% faster but has a numerical issue, so it is not used.

## 2. How it went

| Round | Starting point | What it found | Cost |
|---|---|---|---|
| 1 | default configurations, before the NeMo-RL alignment | MoE permute fusion; the 12 + 4 training / generation split for 30B 1-step off | 16 runs in 6.7 hours (about 107 GPU-hours); 3 failures diagnosed and fixed |
| 2 | the aligned baseline: what does NeMo-RL's fp64 router cost? | skipping the frozen router's weight gradient (A); fp32 routing probabilities (B, not counted) | about 140 GPU-hours, plus one 200-step run |
| 3 | a kernel-level profile of the 30B training step | expert placement by measured load (A); two reproducibility fixes | about 140 GPU-hours, plus one 200-step run |
| 4 | the first 32B and 235B configurations on NeMo-RL's recipes (32B at 819–1,002 tokens/s/GPU) | 32B training at TP1; Triton RMSNorm backward and tuned MXFP8 GEMMs (B); 235B export only for the sender; the 400 Gb/s NICs | 4 nodes, about 500 GPU-hours |
| 5 | 32B on-policy | weight sync overlapping the driver's clearing; generation at TP1 (1,583 → 1,672 tokens/s/GPU) | 4 nodes, about 5 hours |
| 6 | eight nodes and a list of candidates | KV-cache memory for 8B, `expandable_segments` off, tuned FP8 GEMM tables (B), parallel replica launch, 235B colocated on 64 GPUs with the weight receive rewritten | 4 → 8 nodes, about 30 hours |
| Final measurement | round 6's configurations, frozen | 24 rows + the 64-GPU 235B rows, repeat runs where the gate fell short; 3 more problems fixed on the way | 8 nodes, about 37 hours |
| 235B colocated, final | generation tensor parallelism for 235B colocated | generation at tensor parallelism 4, 2 of 2 runs pass the gate | 8 nodes |

## 3. Optimizations adopted

### Level A (mathematically equivalent)

| Change | Why it is equivalent | Evidence |
|---|---|---|
| MoE permute fusion | the permutation is an exact gather / scatter; one fused kernel does the same operations | 30B trainers 9% faster (one node: old-log-prob 41.0 → 37.0 s, training 102.4 → 92.9 s) |
| Rebalancing training and generation GPUs (30B 1-step off: 8 + 8 → 12 + 4) | only the GPU split changes; samples per step, algorithm and staleness stay | the trainers were the slow side (147.5 s against 89 s of generation); 12 + 4 alone +7.4%, with permute fusion +12.8% |
| Skipping the frozen router's weight gradient | autograd discarded it anyway; loss, gradients and updates are bit-identical (unit test) | 30B training on one node 106.0 → 102.6 s (−3.2%) |
| Expert placement by measured load | routing and every expert's computation are unchanged; only which rank holds an expert changes; logits, gradients and exported weights bit-identical under random placements (GPU test) | busiest of 8 ranks 1.55× → 1.26× the mean; one node training 96.3 → 88.9 s (−7.7%), reference forward 37.0 → 33.2 s (−10%); two nodes +3.0% to +5.3% on the four 30B rows |
| Log-prob forwards in the training step's row order | a row's log-prob does not depend on which worker computes it | reference forward 30B on-policy 19.7 → 16.7 s (+2.1% throughput), 8B on-policy 17.3 → 15.4 s; also makes these forwards bit-identical to training |
| 32B training at TP1 × DP16 | only the parallel layout and where memory lives change (recomputation, reference weights in host memory) | at TP2 / TP4 the collectives took 35-51% of the reference forward and training (one link between each pair of GPUs); screening: on-policy +35%, 1-step off +55% |
| Weight sync overlapping the driver's memory clearing (32B on-policy) | only when the generation engine wakes changes; every allocation lands in already-free memory | sync 11.3 → 7.5 s, +1.7% |
| 32B on-policy generation at TP1 × 16 | only generation's parallelism changes | generation 136 → 122 s, throughput 1,583 → 1,672 (+5.6%) |
| 235B weight export assembled only for the sender | exported tensors byte-identical (8-GPU test) | sync 197 → 50 s on 200 Gb/s, step −23% |
| All eight 400 Gb/s NICs per node | only the network changes | one 32B gradient reduce-scatter + all-gather 8.1 → 2.1 s; 32B on-policy +2.4%, 1-step off +6.1%; 235B sync 50 → 21 s |
| 8B on-policy KV-cache memory 0.60 → 0.68, after clearing a cache that pinned memory | only how much KV cache is reserved changes | +1.6% on the same node and code, preemption near 0; 8B on-policy +2.5% in the final tables |
| `expandable_segments` off on the separated rows | only the memory allocator's behavior changes | 8B 1-step off +1.9% (sync 2.3 → 0.5 s), 30B 1-step off also +1.9% |
| 235B colocated on 64 GPUs, with the colocated weight receive rewritten | layout and sync implementation only; every GPU receives the same bytes (byte-for-byte test) | each 4 GiB bucket 492 → 87 ms, the generation engine's side of the sync 130 → 31-36 s; 64 GPUs separated 153 → colocated 193 at tensor parallelism 8 (not counted) and 179 at tensor parallelism 4 (counted) |
| Generation replicas launched in parallel | start-up order only | 8B's 8 replicas 330 → 60 s; step time unchanged |
| Grouped FP8 quantizer (Table 2's 30B rows, FP8 training): the inputs of every expert of a grouped GEMM quantized together | the bytes equal TransformerEngine's, split by split (GPU test) | 32 experts, 65,536 rows: 0.80-0.94 → 0.32 ms with three launches instead of five for each expert that got tokens. Table 2's rows ran an earlier version with two launches, and are not counted |

### Level B (numerical path changes, objective does not; marked wherever used)

| Change | Evidence | How it was checked |
|---|---|---|
| Triton RMSNorm backward (32B rows) | 0.88 → 0.05 ms per 8192 × 5120; training −6.1 s a step (on-policy +2.3%, 1-step off +4.9%) | gate and train-generation mismatch unchanged (1.016) |
| Tuned GEMM table for 32B MXFP8 generation | generation 155.4 → 98.0 s, on-policy +22% | gate 1.04-1.05, train-generation KL at the BF16-generation level |
| Tuned GEMM table for 8B / 32B block-FP8 generation | 32B on-policy +4.3%, 8B +1.3%; all 60 kernels in the table have error ratio 0 | both 32B FP8-generation rows pass the gate twice (medians about 1.04) |
| fp32 routing probabilities for the experts (Table 2's 30B rows, FP8 training) | the probability-weighted SwiGLU no longer runs in fp64; router logits, softmax and top-k stay fp64 | about 4e-6 of the bf16 activations move by one ulp; used only in these rows, which are not counted |

NeMo-RL's own defaults, matched and not counted as optimizations: BF16 gradient reduction (32B training −18%), RoPE and SwiGLU fusion (32B reference −12%, training −9%), DDP gradient reduction overlapped in 40M-element buckets.

## 4. Problems found and fixed

| Problem | What happened | Fix and evidence |
|---|---|---|
| 1. 32B on-policy hang | colocated, the trainers release about 164 GiB a GPU each step; the generation engine allocated before the driver finished clearing it, the trainers' memory was evicted and a later collective deadlocked | wait for the driver (read used VRAM in sysfs) before waking; the wait then overlapped with the weight transfer, leaving about 1-2 s |
| 2. Deadlock of a 65 GB single-bucket reduce-scatter (32B TP1 × DP16) | the whole gradient buffer was one collective and hung after a few steps | NeMo-RL's overlapped reduction in 40M-element buckets; no longer occurs |
| 3. FP8 training read stale weights | the dense-model training loop never told the FP8 layer to refresh its weight copy, so every forward used the first FP8 weights | set the flag per micro-batch; 8B FP8 training re-measured |
| 4. RDMA preflight failure with the 400 Gb/s NICs | the check required an exact NIC name while the collective library matches by prefix | select NICs with the library's syntax |
| 5. Harness reused containers without comparing mounts | runs meant for 400 Gb/s actually ran over 200 Gb/s | compare mounts before reuse; those numbers discarded and re-measured |
| 6. Stale compile cache after switching quantization | a block-FP8 run picked up the previous MXFP8 run's compiled graphs | one cache directory per layout / quantization |
| 7. The tuned block-FP8 GEMM table needs its runtime module rebuilt | kernels missing from the compiled registry | rebuild that one module (71 s) into its own directory; the MXFP8 table needs none, its kernels are FlyDSL ones that AITER compiles when it uses them |
| 8. 64 GPUs crossed network rails | a small all-gather paired NICs of different index across the eight nodes | `NCCL_CROSS_NIC=0` |
| 9. 8B KV-cache wake-up out of memory at 0.68 | a dozen cached 1-2 MiB rotary tables pinned whole 9 GiB segments, 29-48 GiB a GPU | clear that cache before handing memory back (adopted above) |
| 10. ~40 s stalls in 8B on-policy | first written up as KV-cache preemption; actually a kernel compiled on the fly in a cold container (37.6 s) | pre-build the kernels on the node's disk; stalls gone |
| 11. Reference KL not zero at step 1 | the reference forward packed different rows than training (8B about 8e-5, 30B 1.7e-3) | forwards in the training row order: step-1 `ref_kl` −2.4e-9, zero within rounding |
| 12. 30B no-grad forwards not reproducible | unsorted top-k came back in a different order each run; 85-88% of token log-probs differed between identical forwards | sort as the training forward does; bit-identical, no cost in speed |
| 13. 235B colocated gate at tensor parallelism 8 | the outliers trace to the generation side at tensor parallelism 8 | Table 1 runs generation at tensor parallelism 4: 2 of 2 pass |

## 5. The method, as an agent skill

The search's method is kept in this repository as an agent skill, with what these rounds taught added to it, so that the next search starts from it: [`atomrl/.claude/skills/atomrl-strategy-search/`](../../../.claude/skills/atomrl-strategy-search/SKILL.md).

- [SKILL.md](../../../.claude/skills/atomrl-strategy-search/SKILL.md): the workflow (task card, baseline on the same software, phase decomposition, candidates each with why it is equivalent and why it is faster, short screening runs, validation under the gate, report), the change levels A / B / C, the gates, optimizing before measuring, what to do when the gate is unstable, and how to verify convergence.
- [reference.md](../../../.claude/skills/atomrl-strategy-search/reference.md): AtomRL's knobs, the candidate priorities with the effects measured here, pitfalls, correctness notes and dead ends.
- [strategy_report.en.md](strategy_report.en.md): this search written up in sections 1 to 4 of the skill's report format, with a command for every row.

Full results: [report.en.md](report.en.md) ([中文](report.zh.md)); correctness and convergence: [correctness.en.md](correctness.en.md).
