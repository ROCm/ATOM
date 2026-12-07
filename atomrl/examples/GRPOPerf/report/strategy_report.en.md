# Strategy search report: AtomRL GRPO on AMD Instinct MI355X against NeMo-RL v0.8 on GB200

> 2026-12-07. [中文](strategy_report.zh.md). Written with the strategy-search method (the agent skill [`atomrl/.claude/skills/atomrl-strategy-search/`](../../../.claude/skills/atomrl-strategy-search/SKILL.md)): lock the semantics, take a baseline on the same software, decompose each step into phases, keep only equivalent candidates (each with why it is equivalent and why it is faster), predict their effect, screen them with 2–4-step runs, validate the final configuration with 10-step runs under NeMo-RL's correctness gate, and report. Companion documents: [report.en.md](report.en.md) (the four tables and the limits) and [performance_journey.en.md](performance_journey.en.md) (the history).

## 1. Result

With NeMo-RL v0.8's GRPO recipes fixed (algorithm, samples per step, lengths, staleness, data), the search over Qwen3-8B, Qwen3-30B-A3B, Qwen3-32B and Qwen3-235B-A22B on 1 to 8 nodes reaches 1.02–1.10× NeMo-RL's published GB200 throughput per GPU on five 30B / 32B rows, 1.56× / 1.59× on 30B 1-step off, and 1.27× / 1.28× on 235B at NeMo-RL's 64 GPUs. Every counted run passes NeMo-RL's correctness gate; Qwen3-8B with MXFP8 generation on-policy has no passing run and is reported as measured.

| Case (GPUs, generation) | Final: tokens/s/GPU, step (s) | Starting point on the same recipe | Gain from the search | vs NeMo-RL GB200: start → final |
|---|---|---|---|---|
| Qwen3-30B-A3B on-policy (16, BF16) | 2,720, 154.3 | 2,543 | +7.0% | 0.96× → 1.02× |
| Qwen3-30B-A3B 1-step off (16, BF16) | 3,163, 132.8 | 2,800 | +13.0% | 1.38× → 1.56× |
| Qwen3-30B-A3B 1-step off (16, MXFP8) | 2,893, 144.9 | — | — | → 1.59× |
| Qwen3-8B on-policy / 1-step off (8, BF16) | 5,511, 156.3 / 6,349, 135.7 | — | +2.5% / +1.9% | no NeMo-RL figure |
| Qwen3-32B on-policy (16, BF16) | 1,673, 255.1 | 1,002 | +67% | 0.63× → 1.05× |
| Qwen3-32B 1-step off (32, BF16) | 1,652, 129.0 | 819 | +102% | 0.54× → 1.08× |
| Qwen3-32B on-policy (16, MXFP8) | 1,802, 236.1 | 938 | +92% | 0.56× → 1.07× |
| Qwen3-32B 1-step off (32, MXFP8) | 1,664, 128.0 | 819 | +103% | 0.54× → 1.10× |
| Qwen3-235B-A22B on-policy (64, BF16) | 179, 249.8 | 153 (separated, same 64 GPUs) | +17% | 1.09× → 1.27× |
| Qwen3-235B-A22B on-policy (64, MXFP8) | 156, 285.2 | — | — | → 1.28× |
| Qwen3-235B-A22B on-policy (32, BF16 / MXFP8), reference | 215 / 218 | 153 / 154 | +41% / +41% | not compared (half NeMo-RL's GPUs) |

- **Metric.** NeMo-RL v0.8's tokens/s/GPU (all tokens of a step / step time / all GPUs), steps 3–8 of 10-step runs, mean of the counted runs (two or more per row). The 30B starting point is the configuration right after the NeMo-RL alignment, on the same image, code base and seed; the 32B and 235B starting points are the first configurations that ran NeMo-RL's recipes (earlier code, 200 Gb/s networking), so their gains include the changes the search found in code. 8B had no faster equivalent configuration; its gains are the two settings in §2.
- **External reference.** NeMo-RL's published v0.8 GB200 figures at the same GPU counts; NeMo-RL's layouts are those of its recipes, ours were searched (§2).
- **Correctness.** Algorithm, samples per step, lengths, staleness and number formats are unchanged. The passing 8B / 30B / 32B runs have gate medians of 1.013–1.074; with equal weights the reference and training forwards agree to −2.4e-9 in step-1 reference KL. Level-B kernel changes are marked. FP8 training (Table 2) changes the training numerics and is reported, not counted.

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
| 235B colocated on 64 GPUs, colocated weight receive rewritten | A | `Q235-ON8` with generation at TP4 | layout and sync implementation only; every GPU receives the same bytes (test) | 8 replicas of 64 sequences decode faster than 2 of 256; each 4 GiB bucket relayed along the GPUs in 87 ms instead of 492 ms | 235B BF16 | engine side of the sync 130 → 31–36 s; 153 → 193 (+26%) at generation TP8, 179 (+17%) at TP4, which the gate needs |
| Generation replicas launched in parallel | A | `ATOMRL_ATOM_PARALLEL_LAUNCH=1` | start-up order only | replicas used to start one by one | all | 8B start-up 330 → 60 s; step unchanged |
| Triton RMSNorm backward | B | 32B rows | same formula, different reduction order | the untuned backward for hidden 5120 took 0.88 ms against 0.05 ms | 32B | training −6.1 s a step (+2.3% / +4.9%); gate unchanged (1.016) |
| Tuned MXFP8 GEMM table | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` | same GEMM, other tile configurations | the default tiles were slow for the 32B MLP shapes | 32B MXFP8 | generation 155.4 → 98.0 s (+22%) |
| Tuned block-FP8 GEMM table | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE` | same GEMM, other tiles; all 60 kernels with error ratio 0 | the image had no table for these shapes | 8B / 32B FP8 generation | 32B +4.3%, 8B +1.3% |

- **Where a method does not apply.** Permute fusion and expert placement are MoE-only. TP1 is for 32B, where recomputation and host memory make it fit. Colocating 235B needs 64 GPUs: on 32 it does not fit (about 118 GB a GPU for training plus about 59 GB of generation weights). 235B colocated at generation TP8 is about 8% faster than TP4 but passes the gate in only 1 of 5 runs (a generation-side numerical issue under investigation), so it is not used.
- **NeMo-RL's own defaults**, matched and not counted: BF16 gradient reduction, RoPE and SwiGLU fusion, overlapped DDP gradient reduction in 40M-element buckets.

## 3. Results (full validation)

Each row is the mean over steps 3–8 of its counted runs: the gate-passing runs (Table 2, FP8 training, is not held to the gate). The phases are means over the same runs; in 1-step off rows generation overlaps the trainers, so the phases do not add up to the step. "Runs" counts started runs, including one Qwen3-8B FP8-generation run that hung at start-up. \* = no passing run, reported from all runs.

| Table (train / gen) | Case | GPUs | Runs (pass / started) | tok/s/GPU | Step (s) | Generation | Old log-prob | Reference | Training | Weight sync | Gate medians of the counted runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 2,720 | 154.3 | 71.3 | — | 17.9 | 58.0 | 6.9 | 1.022 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 / 3 | 3,163 | 132.8 | 128.1 | — | 26.2 | 88.0 | 4.0 | 1.022 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 / 2 | 5,511 | 156.3 | 83.9 | — | 15.3 | 50.8 | 6.0 | 1.013 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 / 2 | 6,349 | 135.7 | 133.8 | — | 29.2 | 98.8 | 0.5 | 1.013 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 / 2 | 1,673 | 255.1 | 122.0 | — | 31.3 | 94.6 | 7.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1,652 | 129.0 | 122.7 | — | 31.3 | 94.7 | 2.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 / 2 | 215 | 415.7 | 208.6 | — | 34.6 | 151.8 | 20.6 | 1.060–1.061 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 / 2 | 179 | 249.8 | 157.0 | — | 11.7 | 41.3 | 39.7 | 1.065–1.066 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | — / 2 | 2,492 | 168.3 | 61.3 | 18.8 | 18.5 | 61.9 | 7.5 | 1.077–1.188 |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | — / 2 | 2,711 | 154.7 | 115.6 | 28.2 | 27.5 | 93.8 | 4.9 | 1.147–3.106 |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | — / 2 | 6,115 | 140.6 | 81.4 | — | 12.4 | 40.6 | 5.9 | 6.919–58.027 |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | — / 2 | 6,205 | 138.9 | 137.1 | — | 23.3 | 78.6 | 0.6 | 2.855–144.494 |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | — / 2 | 1,649 | 258.6 | 148.4 | — | 23.7 | 79.5 | 6.9 | 1.135–1.190 |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | — / 2 | 1,747 | 122.1 | 119.3 | — | 23.8 | 80.1 | 2.4 | 1.096–1.303 |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | | | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 3 | 2,566 | 163.4 | 61.1 | 18.1 | 17.8 | 58.5 | 7.7 | 1.037–1.042 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 4 | 2,889 | 145.1 | 114.1 | 26.4 | 26.1 | 87.7 | 4.8 | 1.033–1.035 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 / 4 | 5,583 | 153.9 | 81.7 | — | 15.3 | 50.7 | 6.0 | 1.034–1.074 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 / 3 | 6,205 | 138.8 | 137.0 | — | 29.2 | 98.9 | 0.6 | 1.033–1.071 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 / 3 | 1,692 | 252.2 | 119.2 | — | 31.2 | 94.4 | 7.2 | 1.039–1.043 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1,659 | 128.6 | 119.3 | — | 31.3 | 94.7 | 2.4 | 1.038–1.039 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | | | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 2,604 | 161.2 | 59.1 | 17.8 | 17.5 | 58.2 | 8.3 | 1.034–1.035 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 2 | 2,893 | 144.9 | 109.5 | 26.3 | 26.0 | 87.2 | 5.3 | 1.034–1.038 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | 0 / 4 | 5,458\* | 157.5 | 84.7 | — | 15.4 | 51.1 | 6.1 | 1.124–12.289 |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 / 3 | 6,249 | 137.7 | 136.0 | — | 29.1 | 98.6 | 0.6 | 1.052 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 / 3 | 1,802 | 236.1 | 103.2 | — | 31.1 | 94.1 | 7.5 | 1.043–1.050 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 / 3 | 1,664 | 128.0 | 108.4 | — | 31.3 | 94.3 | 2.2 | 1.038–1.070 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 / 2 | 218 | 409.0 | 201.2 | — | 34.5 | 151.2 | 22.1 | 1.079–1.080 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 / 3 | 156 | 285.2 | 198.1 | — | 14.1 | 49.8 | 23.2 | 1.080–1.086 |

## 4. How to reproduce

### 4.1 Environment

| Item | Value |
|---|---|
| Hardware | AMD Instinct MI355X, 8 GPUs per node, 1–8 nodes |
| Network | Qwen3-30B-A3B rows: one 200 Gb/s NIC per node; Qwen3-32B and Qwen3-235B-A22B rows: eight 400 Gb/s RoCE v2 NICs per node (rail-only: only same-index NICs reach each other); Qwen3-8B: one node |
| Image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` (`4ede265ad0f1`) |
| Code | [ROCm/ATOM pull request #3937](https://github.com/ROCm/ATOM/pull/3937), mounted with `--atom-src ..` |
| Models and data | `bash examples/run.sh prepare <alias> --site site.yaml`: the Qwen3 models at pinned revisions; OpenMathInstruct-2 with NeMo-RL's split and chain-of-thought prompt |
| Site file | per `atomrl/examples/site.example.yaml`, with the `rdma` section for multi-node rows |

### 4.2 Commands

From `atomrl/`. Every row also takes `--env ATOMRL_ATOM_PARALLEL_LAUNCH=1` and `--env AITER_JIT_DIR=<kernels pre-built on the node's disk>`. The Qwen3-30B-A3B rows need an expert-load file: run the row once for 1–2 steps with `--override policy.training.megatron_cfg.moe_expert_load_dump=<counts.json>`. A row takes 30–55 minutes; the 64-GPU rows longer. The `Q235-ON8` entry in the pull request still describes generation at TP8; the `tensor_parallel_size=4` override below is what Table 1 measures.

| Table (train / gen) | Case | GPUs | Command (from `atomrl/`) |
|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh B1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh B2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | `bash examples/run.sh B4 --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh B3 --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.tensor_parallel_size=1` |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON8 --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.gpu_memory_utilization=0.80 --override policy.generation.atom_cfg.tensor_parallel_size=4` |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --override policy.generation.atom_cfg.gpu_memory_utilization=0.52 --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --override policy.generation.atom_cfg.gpu_memory_utilization=0.60 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-MX --site site.yaml --atom-src .. --steps 10` |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON-SEP8-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |

### 4.3 How to judge

`python3 examples/GRPOPerf/metrics.py <trainer log> --gpus <GPUs>` computes tokens/s/GPU over steps 3–8 and NeMo-RL's gate (median and last-step `token_mult_prob_error` below 1.1). Expect each row within about ±2% of §3 (the counted runs of a row differ by at most 1.75%). A run that fails the gate on a single-token outlier is re-run; we allowed up to five runs per row. A run that compiled a kernel during steps 3–8 (log line `start build [module_`) does not count: pre-build the kernels and re-run.

### 4.4 Pitfalls

- Pre-build the aiter kernels on the node's disk (`AITER_JIT_DIR`); a cold compile adds 35–40 s to a step.
- Eight nodes need `NCCL_CROSS_NIC=0`. On the rail-only network every data-parallel group must have the same number of GPUs on each node; uneven splits fail with `status=12`.
- The 400 Gb/s NICs work inside a container only with the host's matching `libionic` mounted.
- Separated rows: `PYTORCH_ALLOC_CONF=` and `PYTORCH_CUDA_ALLOC_CONF=` (`expandable_segments` off); colocated rows set `PYTORCH_CUDA_ALLOC_CONF` empty as well.
- One compile-cache directory per layout and quantization; after changing a tuned GEMM table, rebuild aiter's GEMM module.
- When a harness reuses containers, check their mounts: one run meant for 400 Gb/s once ran over 200 Gb/s.
- 235B colocated: generation at TP4; size the KV cache by the GPU with the least free memory.

## 5. Tried and dropped

| Candidate | Result | Why |
|---|---|---|
| 8B: larger training micro-batches | out of memory at step 1 | 16k tokens already fill the memory |
| 8B: more reward workers; another attention kernel | 83.3 vs 83.2 s; 86.1 vs 83.2 s | scoring is off the critical path; decoding is bound by KV-cache reads |
| Collective-library tuning for the expert all-to-all (7 settings) | within 1% | a balanced all-to-all already runs near link bandwidth; the loss was load imbalance |
| Overlapping the expert all-to-all with compute | bit-identical, out of memory on the 30B rows | keeps two micro-batches' activations alive |
| A larger token budget for the log-prob forwards | +1–2% | below the 3% adoption threshold |
| 32B: RMSNorm forward in Triton too | reference forward 30.7 → 35.2 s | Python launch overhead at synchronization points |
| 32B: block recomputation of 40 layers | out of memory | each layer not recomputed costs about 1.9 GB |
| 32B 1-step off with uneven splits (14 + 18, 18 + 14) | `status=12` at the first training collective | a ring across rails on the rail-only network |
| 235B colocated on 32 GPUs | does not fit | about 118 GB a GPU for training plus about 59 GB of generation weights |
| Weight fan-out with one stream per destination GPU | 2.3× faster | all copies leave GPU 0's few copy engines; relaying is 5.7× |

## 6. Prediction against measurement

| Candidate | Predicted | Measured | Why they differ |
|---|---|---|---|
| 30B 1-step off, 12 + 4 split | +18% | +7.4% (screening) | generation was predicted right (126 against 126 s); training did not scale linearly with GPUs |
| 12 + 4 split with permute fusion | 132.6 s a step | 132.8 s (screening), 137.9 s (full validation) | — |
| 235B separated 48 + 16 on 64 GPUs | 326 s, 0.97× NeMo-RL | 290.8 s, 1.09× | reference + training took 64 s against about 95 s predicted |
| 235B colocated on 64 GPUs, sync at 30 s | 293 s, 1.08× | 233.7 s at TP8 (1.37×, not counted), 249.8 s at TP4 (1.27×) | generation 133 s at TP8 against about 188 s predicted: replica scaling was extrapolated from one 32-GPU step (+7%), while 8 replicas against 2 generate about 38% faster |
| 235B colocated with the old weight receive | about 393 s, 0.81× | sync measured at 129.7 s | consistent: the receive was the bottleneck, so it was rewritten before running the layout |
| Rewritten weight receive | 130 → 55–60 s (first design); about 20 s with the bucket relay | 31–36 s (engine side) | the relay brought each 4 GiB bucket to 87 ms; the rest of the gap to the 20 s estimate was not broken down |

## 7. Resources and next steps

- **Resources.** Round 1, before the alignment: about 107 GPU-hours. Rounds 2 and 3 (30B router cost, expert placement): about 140 GPU-hours each, plus a 200-step run each. 30B / 8B validation: about 130 GPU-hours. Round 4 (first 32B and 235B configurations): 4 nodes, about 500 GPU-hours. 32B / 235B / FP8-training validation: about 1,250 GPU-hours. Round 6 and the final measurement: 4 → 8 nodes, about 30 and 37 hours.
- **Next, by expected gain.**
  1. Fix the generation-side issue at TP8; 235B colocated at TP8 is about 8% faster than TP4.
  2. Re-measure 235B FP8 generation at TP4 (in progress): at TP4 its MoE shards are 384 wide, the width at which the same errors disappear on 30B (at TP2).
  3. Measure the 30B rows on the 400 Gb/s NICs (they ran on 200 Gb/s; a likely gain, not measured).
  4. A convergence comparison: a training learning rate, long enough for the reward to plateau, held-out evaluation, two BF16 runs. Convergence is not shown yet.
  5. Upstream the changes through the separate pull requests.
