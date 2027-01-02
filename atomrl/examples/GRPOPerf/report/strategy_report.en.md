# Strategy search report: AtomRL GRPO on AMD Instinct MI355X

> [中文](strategy_report.zh.md). Written with the strategy-search method (the agent skill [`atomrl/.claude/skills/atomrl-strategy-search/`](../../../.claude/skills/atomrl-strategy-search/SKILL.md)): lock the semantics, take a baseline on the same software, decompose each step into phases, keep only equivalent candidates (each with why it is equivalent and why it is faster), predict their effect, screen them with 2–4-step runs, validate the final configuration with 10-step runs under NeMo-RL's correctness gate, and report. Companion documents: [report.en.md](report.en.md) (the four tables), [correctness.en.md](correctness.en.md) (the gate and the convergence runs) and [performance_journey.en.md](performance_journey.en.md) (the history). This report has sections 1 to 4 of the skill's format; the attempts that were rejected are in the skill's [reference.md](../../../.claude/skills/atomrl-strategy-search/reference.md), under Dead Ends.

## 1. Result

With NeMo-RL v0.8's GRPO recipes fixed (algorithm, samples per step, lengths, staleness, data), the search over Qwen3-8B, Qwen3-30B-A3B, Qwen3-32B and Qwen3-235B-A22B on 1 to 8 nodes raises throughput per GPU by +7.0% and +13.0% on 30B, +67% to +103% on 32B and +17% on 235B at 64 GPUs over the starting points on the same recipes; the final rows reach 2,604–3,163 tokens/s/GPU on 30B, 1,652–1,802 on 32B, 5,511–6,349 on 8B and 156–179 on 235B at 64 GPUs. Every counted run passes NeMo-RL's correctness gate ([correctness.en.md](correctness.en.md)).

| Case (GPUs, generation) | Final: tokens/s/GPU, step (s) | Starting point on the same recipe | Gain from the search |
|---|---|---|---|
| Qwen3-30B-A3B on-policy (16, BF16) | 2,720, 154.3 | 2,543 | +7.0% |
| Qwen3-30B-A3B 1-step off (16, BF16) | 3,163, 132.8 | 2,800 | +13.0% |
| Qwen3-30B-A3B 1-step off (16, MXFP8) | 2,893, 144.9 | — | — |
| Qwen3-8B on-policy / 1-step off (8, BF16) | 5,511, 156.3 / 6,349, 135.7 | 5,376 / 6,252 | +2.5% / +1.6% |
| Qwen3-32B on-policy (16, BF16) | 1,673, 255.1 | 1,002 | +67% |
| Qwen3-32B 1-step off (32, BF16) | 1,652, 129.0 | 819 | +102% |
| Qwen3-32B on-policy (16, MXFP8) | 1,802, 236.1 | 938 | +92% |
| Qwen3-32B 1-step off (32, MXFP8) | 1,664, 128.0 | 819 | +103% |
| Qwen3-235B-A22B on-policy (64, BF16) | 179, 249.8 | 153 (separated, same 64 GPUs) | +17% |
| Qwen3-235B-A22B on-policy (64, MXFP8) | 156, 285.2 | — | — |
| Qwen3-235B-A22B on-policy (32, BF16 / MXFP8), reference | 215 / 218 | 153 / 154 | +41% / +41% |

- **Metric.** NeMo-RL v0.8's tokens/s/GPU (all tokens of a step / step time / all GPUs), steps 3–8 of 10-step runs, mean of the counted runs (two or more per row, except one for Qwen3-8B 1-step off with MXFP8 generation). The 30B starting point is the configuration right after the NeMo-RL alignment, on the same image, code base and seed; the 32B and 235B starting points are the first configurations that ran NeMo-RL's recipes (earlier code, 200 Gb/s networking), so their gains include the changes the search found in code. The 8B starting points are runs of 30 November 2026 (two each); the separated 64-GPU 235B one is the run of three that passes the gate, and the two 32-GPU 235B ones are steps 3–6 of 6-step runs. The 30B starting runs are `b1-aligned` and `b2-aligned` in [measured/runs.csv](../measured/runs.csv), every other one is in [measured/start_runs.csv](../measured/start_runs.csv) with its commit; `Q235-ON-SEP-MX`'s (154) did not pass the gate. 8B had no faster equivalent configuration; its gains are the two settings in §2.
- **Layouts.** The recipes fix the work per step; each row's parallel layout and GPU split were searched (§2).
- **Correctness.** Algorithm, samples per step, lengths, staleness and number formats are unchanged. The passing 8B / 30B / 32B runs have gate medians of 1.013–1.074; with equal weights the reference and training forwards agree to −2.4e-9 in step-1 reference KL. Level-B kernel changes are marked. FP8 training (Table 2) and Qwen3-8B on-policy with MXFP8 generation have no passing run; they are listed with the mean of all runs, marked † (gate not passed), as a performance reference only. Trained for 200 steps at a training learning rate, the tables' Qwen3-8B and Qwen3-30B-A3B configurations gain +0.052 to +0.065 in MATH-500 accuracy with every generation precision.

## 2. Methods used

| Method | Level | What changed | Why it is equivalent | Why it is faster | Rows | Measured |
|---|---|---|---|---|---|---|
| MoE permute fusion | A | `moe_permute_fusion` (also NeMo-RL's default) | the permutation is an exact gather / scatter; one kernel does the same operations | 30B MoE training runs at about 5% compute utilization, much of it in small-op launches and memory round trips | 30B | trainers 9% faster (one node: training 102.4 → 92.9 s) |
| Training / generation split by the critical path | A | 30B 1-step off: 12 training + 4 generation GPUs (`B2-12P4`, `F2-12P4`) | only the split; samples, algorithm and staleness stay | a step is max(generation, trainers) + sync; the trainers were the slow side (147.5 s against 89 s) and weight-read-bound generation stays efficient on fewer replicas | 30B 1-step off | +7.4% alone, +12.8% with permute fusion |
| Skip the frozen router's weight gradient | A | on whenever the router is frozen | autograd discarded it; loss, gradients and updates bit-identical (unit test) | an fp64 GEMM reduced over tokens at 4.6 TFLOP/s, 73% of the fp64 router's extra cost | 30B | training −3.2% |
| Expert placement by measured load | A | `moe_expert_placement: <counts.json>` | routing, each expert's tokens and the summation order unchanged; bit-identical under random placements (GPU test) | the busiest of 8 ranks drops from 1.55× to 1.26× the mean; every all-to-all and grouped GEMM waits for it | 30B | one node: training −7.7%, reference −10%; two nodes +3.0% to +5.3% |
| Log-prob forwards in the training row order; sorted top-k | A | built in; `moe_router_sorted_topk: true` | a row's log-prob does not depend on the worker; sorting as the training forward does | length-balanced shards | 30B, 8B | 30B reference 19.7 → 16.7 s (+2.1%); forwards bit-identical |
| 32B training at TP1 × DP16 | A | TP1; 16 of 64 layers recomputed; reference weights in host memory | parallel layout and memory placement only | at TP2 / TP4 collectives took 35–51% of the reference forward and training (one link between each pair of GPUs) | 32B | screening: on-policy +35%, 1-step off +55% |
| 32B on-policy generation at TP1 × 16 | A | `policy.generation.atom_cfg.tensor_parallel_size=1` | generation parallelism only | at TP2 two all-reduces per layer share one link | 32B on-policy | generation 136 → 122 s, +5.6% |
| Weight sync overlapping the driver's memory clearing | A | wake when the device has room; KV cache after the clearing | every allocation lands in free memory | the engine used to wait 5.1 s for about 164 GiB to be cleared | colocated rows | 32B sync 11.3 → 7.5 s, +1.7% |
| Weight export assembled only for the sender | A | 235B pipeline-parallel export | exported tensors byte-identical (8-GPU test) | every rank used to receive a full model copy, competing for the NIC | 235B | sync 197 → 50 s on 200 Gb/s, step −23% |
| All eight 400 Gb/s NICs per node | A | site file with every NIC | network only | one 32B gradient reduce-scatter + all-gather 8.1 → 2.1 s | 32B, 235B | 32B +2.4% / +6.1%; 235B sync 50 → 21 s |
| More KV-cache memory for 8B on-policy | A | `gpu_memory_utilization=0.68`, after clearing a rotary-table cache that pinned memory | KV-cache reservation only | at 0.60 generation preempted and recomputed prefixes | 8B on-policy | +1.6% on the same node; +2.5% in the final tables |
| `expandable_segments` off on separated rows | A | `PYTORCH_ALLOC_CONF=` | allocator behavior only | freed trainer memory returns to the pool; less sync and training time | 1-step off rows | 8B and 30B +1.9% |
| 235B colocated on 64 GPUs, colocated weight receive rewritten | A | `Q235-ON8` with generation at TP4 | layout and sync implementation only; every GPU receives the same bytes (test) | 8 replicas of 64 sequences decode faster than 2 of 256; each 4 GiB bucket relayed along the GPUs in 87 ms instead of 492 ms | 235B BF16 | engine side of the sync 130 → 31–36 s; 153 → 179 (+17%, generation at TP4) |
| Generation replicas launched in parallel | A | `ATOMRL_ATOM_PARALLEL_LAUNCH=1` | start-up order only | replicas used to start one by one | all | 8B start-up 330 → 60 s; step unchanged |
| Grouped FP8 quantizer | A | `ATOMRL_TE_GROUPED_FP8_QUANT=1` | the bytes equal TransformerEngine's, split by split (GPU test) | three launches quantize the inputs of every expert of a grouped GEMM, instead of five for each expert that got tokens | 30B with FP8 training (Table 2, not counted) | 32 experts, 65,536 rows: 0.80–0.94 → 0.32 ms; the rows ran an earlier version with two launches (§4.2) |
| Triton RMSNorm backward | B | 32B rows | same formula, different reduction order | the untuned backward for hidden 5120 took 0.88 ms against 0.05 ms | 32B | training −6.1 s a step (+2.3% / +4.9%); gate unchanged (1.016) |
| Tuned MXFP8 GEMM table | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` | same GEMM, other tile configurations | the default tiles were slow for the 32B MLP shapes | 32B MXFP8 | generation 155.4 → 98.0 s (+22%) |
| Tuned block-FP8 GEMM table | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE` | same GEMM, other tiles; all 60 kernels with error ratio 0 | the image had no table for these shapes | 8B / 32B FP8 generation | 32B +4.3%, 8B +1.3% |

- **Where a method does not apply.** Permute fusion and expert placement are MoE-only. TP1 is for 32B, where recomputation and host memory make it fit. Colocating 235B needs 64 GPUs: on 32 it does not fit (about 118 GB a GPU for training plus about 59 GB of generation weights). 235B colocated at generation TP8 is about 8% faster than TP4 but has a numerical issue, so it is not used.
- **NeMo-RL's own defaults**, matched and not counted: BF16 gradient reduction, RoPE and SwiGLU fusion, overlapped DDP gradient reduction in 40M-element buckets.

## 3. Results (full validation)

Each row is the mean over steps 3–8 of its counted runs, the gate-passing ones; a row without a passing run gives the mean of all its runs, marked † (gate not passed). The phases are means over the same runs; in 1-step off rows generation overlaps the trainers, so the phases do not add up to the step. "Counted runs" is the number of gate-passing runs.

| Table (train / gen) | Case | GPUs | Counted runs | tok/s/GPU | Step (s) | Generation | Old log-prob | Reference | Training | Weight sync | Gate medians of the counted runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,720 | 154.3 | 71.3 | — | 17.9 | 58.0 | 6.9 | 1.022 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 | 3,163 | 132.8 | 128.1 | — | 26.2 | 88.0 | 4.0 | 1.022 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 | 5,511 | 156.3 | 83.9 | — | 15.3 | 50.8 | 6.0 | 1.013 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 | 6,349 | 135.7 | 133.8 | — | 29.2 | 98.8 | 0.5 | 1.013 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 | 1,673 | 255.1 | 122.0 | — | 31.3 | 94.6 | 7.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 | 1,652 | 129.0 | 122.7 | — | 31.3 | 94.7 | 2.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 | 215 | 415.7 | 208.6 | — | 34.6 | 151.8 | 20.6 | 1.060–1.061 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 | 179 | 249.8 | 157.0 | — | 11.7 | 41.3 | 39.7 | 1.065–1.066 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | 0 | 2,492† | 168.3 | 61.3 | 18.8 | 18.5 | 61.9 | 7.5 | 1.077–1.188 |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 0 | 2,711† | 154.7 | 115.6 | 28.2 | 27.5 | 93.8 | 4.9 | 1.147–3.106 |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | 0 | 6,115† | 140.6 | 81.4 | — | 12.4 | 40.6 | 5.9 | 6.919–58.027 |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | 0 | 6,205† | 138.9 | 137.1 | — | 23.3 | 78.6 | 0.6 | 2.855–144.494 |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | 0 | 1,649† | 258.6 | 148.4 | — | 23.7 | 79.5 | 6.9 | 1.135–1.190 |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | 0 | 1,747† | 122.1 | 119.3 | — | 23.8 | 80.1 | 2.4 | 1.096–1.303 |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | | | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,566 | 163.4 | 61.1 | 18.1 | 17.8 | 58.5 | 7.7 | 1.037–1.042 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 2,889 | 145.1 | 114.1 | 26.4 | 26.1 | 87.7 | 4.8 | 1.033–1.035 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 | 5,583 | 153.9 | 81.7 | — | 15.3 | 50.7 | 6.0 | 1.034–1.074 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 | 6,205 | 138.8 | 137.0 | — | 29.2 | 98.9 | 0.6 | 1.033–1.071 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 | 1,692 | 252.2 | 119.2 | — | 31.2 | 94.4 | 7.2 | 1.039–1.043 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 | 1,659 | 128.6 | 119.3 | — | 31.3 | 94.7 | 2.4 | 1.038–1.039 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | | | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,604 | 161.2 | 59.1 | 17.8 | 17.5 | 58.2 | 8.3 | 1.034–1.035 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 2,893 | 144.9 | 109.5 | 26.3 | 26.0 | 87.2 | 5.3 | 1.034–1.038 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | 0 | 5,458† | 157.5 | 84.7 | — | 15.4 | 51.1 | 6.1 | 1.124–12.289 |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 | 6,249 | 137.7 | 136.0 | — | 29.1 | 98.6 | 0.6 | 1.052 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 | 1,802 | 236.1 | 103.2 | — | 31.1 | 94.1 | 7.5 | 1.043–1.050 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 | 1,664 | 128.0 | 108.4 | — | 31.3 | 94.3 | 2.2 | 1.038–1.070 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 | 218 | 409.0 | 201.2 | — | 34.5 | 151.2 | 22.1 | 1.079–1.080 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 | 156 | 285.2 | 198.1 | — | 14.1 | 49.8 | 23.2 | 1.080–1.086 |

## 4. How to reproduce

### 4.1 Environment

| Item | Value |
|---|---|
| Hardware | AMD Instinct MI355X, 8 GPUs per node, 1–8 nodes |
| Network | Qwen3-30B-A3B rows: one 200 Gb/s NIC per node; Qwen3-32B and Qwen3-235B-A22B rows: eight 400 Gb/s RoCE v2 NICs per node (rail-only: only same-index NICs reach each other); Qwen3-8B: one node |
| Image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` (`4ede265ad0f1`), with the measured commits only. The ATOM in this repository does not start on it: running the commands from this checkout takes a locally built image and `--image release=atomrl:release` ([README, Run](../README.md#run)) |
| Code | the commits in [report.en.md](report.en.md) section 3.3, mounted with `--atom-src ..`. The commands below are written for the entries in this repository. At the measured commits three entries differ, and their commands also need: `Q32-ON`: `--override policy.generation.atom_cfg.tensor_parallel_size=1`; `Q235-ON8`: `--override policy.generation.atom_cfg.tensor_parallel_size=4 --override policy.generation.atom_cfg.gpu_memory_utilization=0.80 --env NCCL_CROSS_NIC=0`; `Q235-ON-SEP8-MX`: `--env NCCL_CROSS_NIC=0` |
| Models and data | `bash examples/run.sh prepare <alias> --site site.yaml`: the Qwen3 models at pinned revisions; OpenMathInstruct-2 with NeMo-RL's split and chain-of-thought prompt |
| Site file | per `atomrl/examples/site.example.yaml`, with the `rdma` section for multi-node rows |

### 4.2 Commands

From `atomrl/`. Every row also takes `--env ATOMRL_ATOM_PARALLEL_LAUNCH=1` and `--env AITER_JIT_DIR=<kernels pre-built on the node's disk>`. The Qwen3-30B-A3B rows need an expert-load file: run the row once for 1–2 steps with `--override policy.training.megatron_cfg.moe_expert_load_dump=<counts.json>`. A row takes 30–55 minutes; the Qwen3-235B-A22B rows take longer, the 32-GPU ones over 70 minutes.

The Table 4 commands for Qwen3-30B-A3B and Qwen3-8B switch the FP8 entries `F1`, `F2-12P4`, `F4` and `F3` to MXFP8 with an override. The harness clears ATOM's compile caches only when the entry changes to one with another cache key, so MXFP8 would start on graphs compiled for FP8 and fail during warmup. Before each of these four, and before an FP8 row that follows one, run `rm -rf /tmp/aiter_configs /tmp/atom_torch_compile_cache /tmp/torchinductor_root` in the example's container on every host.

Table 2's two Qwen3-30B-A3B rows (2,492 and 2,711 tokens/s/GPU) were measured with an earlier version of the quantizer that `ATOMRL_TE_GROUPED_FP8_QUANT=1` turns on. It took two launches, and the one in this repository takes three. Both write TransformerEngine's bytes for finite values; this one does for infinities and NaN too.

Eight commands of Tables 2 and 3, those of Qwen3-8B and Qwen3-32B with FP8 generation, point AITER at `qwen3_dense_fp8block_tuned_gemm.csv`. AITER's module for this GEMM holds only the kernels of the table it was built with, and stops with `is not present in the compiled registry` at any other. Give these rows an `AITER_JIT_DIR` of their own without that module; the first run then builds it from the table, in about 75 s. In the example's container on every host:

```bash
cp -a "$PREBUILT" "$TABLE_JIT"   # $PREBUILT: the kernels pre-built on the node's disk
rm -r "$TABLE_JIT"/module_gemm_a8w8_blockscale_bpreshuffle.so "$TABLE_JIT"/build/module_gemm_a8w8_blockscale_bpreshuffle
```

| Table (train / gen) | Case | GPUs | Command (from `atomrl/`) |
|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh B1 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh B2-12P4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | `bash examples/run.sh B4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh B3 --site site.yaml --atom-src .. --steps 10 --no-check --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON --site site.yaml --atom-src .. --steps 10` |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy (reference) | 32 | `bash examples/run.sh Q235-ON-SEP --site site.yaml --atom-src .. --steps 10` |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON8 --site site.yaml --atom-src .. --steps 10` |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --override policy.generation.atom_cfg.gpu_memory_utilization=0.52 --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --override policy.generation.atom_cfg.gpu_memory_utilization=0.60 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-MX --site site.yaml --atom-src .. --steps 10` |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy (reference) | 32 | `bash examples/run.sh Q235-ON-SEP-MX --site site.yaml --atom-src .. --steps 10` |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON-SEP8-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |

### 4.3 How to judge

`python3 examples/GRPOPerf/metrics.py <trainer log> --gpus <GPUs>` computes tokens/s/GPU over steps 3–8 and NeMo-RL's gate (median and last-step `token_mult_prob_error` below 1.1). Expect each row within about ±2% of §3 (the counted runs of a row differ by at most 1.75%). A run that fails the gate on a single-token outlier is re-run. A run that compiled a kernel during steps 3–8 (log line `start build [module_`) does not count: pre-build the kernels and re-run.

### 4.4 Pitfalls

- Pre-build the aiter kernels on the node's disk (`AITER_JIT_DIR`); a cold compile adds 35–40 s to a step.
- Eight nodes need `NCCL_CROSS_NIC=0`; the eight-node entries in this repository set it. On the rail-only network every data-parallel group must have the same number of GPUs on each node; uneven splits fail with `status=12`.
- The 400 Gb/s NICs work inside a container only with the host's matching `libionic` mounted.
- Separated rows: `PYTORCH_ALLOC_CONF=` and `PYTORCH_CUDA_ALLOC_CONF=` (`expandable_segments` off); colocated rows set `PYTORCH_CUDA_ALLOC_CONF` empty as well.
- One compile-cache directory per layout and quantization; after changing the tuned block-FP8 GEMM table, rebuild aiter's GEMM module (4.2); the MXFP8 one needs no rebuild.
- When a harness reuses containers, check their mounts: one run meant for 400 Gb/s once ran over 200 Gb/s.
- 235B colocated: generation at TP4; size the KV cache by the GPU with the least free memory.
