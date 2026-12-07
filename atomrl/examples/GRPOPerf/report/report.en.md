# GRPO post-training throughput: AtomRL on AMD Instinct MI355X vs NVIDIA NeMo-RL v0.8 on GB200

> [中文](report.zh.md). AtomRL numbers come from the final measurement; NeMo-RL numbers are its published v0.8 GB200 figures. Ratios and differences are computed from them as stated.

## 1. Summary

On NVIDIA NeMo-RL v0.8's GRPO performance cases, AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X reaches 1.02–1.10× NeMo-RL's published GB200 throughput per GPU on five Qwen3-30B-A3B and Qwen3-32B rows, 1.56× and 1.59× on Qwen3-30B-A3B 1-step off, and 1.27× and 1.28× on Qwen3-235B-A22B at NeMo-RL's 64 GPUs. Recipes (samples per step, length limit, algorithm, data), the throughput definition and the correctness gate are NeMo-RL's own. Qwen3-8B, which NeMo-RL does not publish, is reported as well.

| Case (GPUs) | Generation | AtomRL MI355X tokens/s/GPU | NeMo-RL GB200 tokens/s/GPU | Ratio | Condition |
|---|---|---|---|---|---|
| Qwen3-30B-A3B on-policy (16) | BF16 | 2,720 | 2,656 | 1.02× | parity |
| Qwen3-30B-A3B 1-step off (16) | BF16 | 3,163 | 2,031 | 1.56× | mostly from the training / generation GPU split (analysis) |
| Qwen3-30B-A3B 1-step off (16) | MXFP8 | 2,893 | 1,819 | 1.59× | mostly from the training / generation GPU split (analysis) |
| Qwen3-32B on-policy (16) | BF16 | 1,673 | 1,589 | 1.05× | level-B kernel changes |
| Qwen3-32B 1-step off (32) | BF16 | 1,652 | 1,528 | 1.08× | level-B kernel changes |
| Qwen3-32B on-policy (16) | MXFP8 | 1,802 | 1,677 | 1.07× | level-B kernel changes, including a tuned MXFP8 GEMM table |
| Qwen3-32B 1-step off (32) | MXFP8 | 1,664 | 1,506 | 1.10× | level-B kernel changes |
| Qwen3-235B-A22B on-policy (64) | MXFP8 | 156 | 122 | 1.28× | training and generation on separate GPUs |
| Qwen3-235B-A22B on-policy (64) | BF16 | 179 | 141 | 1.27× | colocated, generation at tensor parallelism 4 |

- **Qwen3-30B-A3B and Qwen3-32B.** The four 32B rows reach 1.05–1.10× with level-B kernel changes (same objective, a different numerical path; section 3.4). 30B on-policy at 1.02× is treated as parity: the runs of that row differ by up to 1.75%.
- **Qwen3-30B-A3B 1-step off (1.56× / 1.59×).** NeMo-RL's published 1-step off figure sits 23.5% below its own on-policy figure (2,031 against 2,656), while AtomRL's 1-step off runs 16.3% above its on-policy (3,163 against 2,720). The difference comes mostly from how the 16 GPUs are divided between training and generation (an analysis, not a measurement of NeMo-RL). Against NeMo-RL's fastest 30B figure (2,656, BF16 on-policy) the two rows are 1.19× (BF16) and 1.09× (MXFP8).
- **Qwen3-235B-A22B on NeMo-RL's 64 GPUs.** 1.27× with BF16 generation (training and generation colocated, generation at tensor parallelism 4) and 1.28× with MXFP8 generation (separated). Tensor parallelism 8 is about 8% faster but has a numerical issue, so it is not used (section 5).
- **Correctness.** Every counted run passes NeMo-RL's own correctness gate, and the training was checked in actual training runs: NeMo-RL's Llama-3.1-8B-Instruct example on AtomRL tracks NeMo-RL's published validation curve over its first 300 steps, and the Qwen3-8B and Qwen3-30B-A3B configurations of the tables, trained for 200 steps at a training learning rate, gain +0.052 to +0.065 in MATH-500 accuracy with every generation precision ([correctness.en.md](correctness.en.md)).
- **Without a NeMo-RL figure:** Qwen3-8B in all four tables, Qwen3-30B-A3B on-policy with MXFP8 generation, and Table 3 are reported as measurements. † marks the rows where no run passes the gate (Table 2, FP8 training; Qwen3-8B on-policy in Table 4); they give the mean of all runs as a performance reference only. The 235B cells of Tables 2 and 3 read n/a (generation numerics not sound). Reasons in section 4.

![Tokens/s/GPU against NeMo-RL](charts/fig1_tok_per_gpu_vs_nv.png)

## 2. What was compared

**Recipes.** Each row uses NeMo-RL's recipe for the case:

| Model | Type | Samples per step (generation and training batch) | Max sequence length | GPUs |
|---|---|---|---|---|
| Qwen3-8B | dense | 2,048 | 4,096 | 8 |
| Qwen3-32B | dense | 2,048 | 4,096 | 16 on-policy, 32 1-step off |
| Qwen3-30B-A3B | MoE | 2,048 | 4,096 | 16 |
| Qwen3-235B-A22B | MoE | 512 | 8,192 | 64 (NeMo-RL's count); 32 as a reference row |

Data and prompt are NeMo-RL's: OpenMathInstruct-2 with NeMo-RL's chain-of-thought prompt. The algorithm follows NeMo-RL's GRPO recipes: a KL penalty with a reference-model forward every step, leave-one-out advantages, Math-Verify rewards, untruncated prompts, the MoE router frozen and computed in fp64, and `force_on_policy_ratio` and importance-sampling correction set per recipe. "On-policy" generates with the current weights; "1-step off" lets generation run one step ahead of training. A recipe cannot fix the length of the sampled responses: in the nine compared rows AtomRL's average generated length is 0.9–3.7% shorter than NeMo-RL's published value (avg gen len columns of Tables 1 and 4), and throughput is counted per token.

**AtomRL.** AMD Instinct MI355X, 8 GPUs per node, 1–8 nodes. Qwen3-30B-A3B rows use one 200 Gb/s NIC per node, Qwen3-32B and Qwen3-235B-A22B rows eight 400 Gb/s NICs per node; Qwen3-8B runs on one node.

**NeMo-RL.** NeMo-RL v0.8.0's published performance summary for GB200 ([NeMo-RL performance summary](https://docs.nvidia.com/nemo/rl/latest/about/performance-summary.html)), used as published, without re-running or tuning. "GPU" there means one Blackwell GPU (its GB200 recipes use 4 GPUs per node); here it means one MI355X.

## 3. Method and definitions

### 3.1 Throughput

Tokens/s/GPU follows NeMo-RL v0.8: all tokens of a step (prompt and response) divided by the step time and by every GPU of the run, generation GPUs included. As in NeMo-RL's performance table, each run has 10 steps, and a row is the mean over steps 3–8 of its counted runs.

### 3.2 Correctness gate

NeMo-RL's gate is on `token_mult_prob_error`, the mean over response tokens of exp(|log p_train − log p_generation|); 1.0 means training and generation agree exactly. A run passes when both the median over its 10 steps and the last step are below 1.1. The tables count passing runs only. A row without any passing run gives the mean of all its runs, marked † (gate not passed), as a performance reference only: every row of Table 2 (FP8 training) and Qwen3-8B on-policy in Table 4.

Because the gate looks at the median and at step 10, a passing run can still include a single step far above 1.1: one token among the millions of a step whose probability differs greatly between training and generation is enough (609.3 in one Qwen3-30B-A3B BF16 on-policy run). The gate checks that training and generation agree on token probabilities; that the training learns is shown by longer runs. The metric, the gate, the gate values of every counted run and the convergence results: [correctness.en.md](correctness.en.md).

### 3.3 Code and configurations

All rows except Qwen3-235B-A22B come from one frozen code version. The separated 64-GPU 235B rows run the same code with their own configurations; the colocated 64-GPU row (Table 1) also changes how the colocated weight sync is received. The 32-GPU 235B rows are earlier measurements, kept as references.

Each row's configuration (parallel layout, how many GPUs train and how many generate, expert placement, fused kernels) comes from an automated strategy search ([strategy_report.en.md](strategy_report.en.md)). NeMo-RL's layouts are those of its published recipes; for 235B on 64 GB200 they are generation TP4 × PP2 and training TP2 × CP2 × EP16 × PP4. AtomRL's for 235B (expert parallelism is formed inside the data-parallel groups, so the factors do not multiply to the GPU count):

- colocated (Table 1): all 64 GPUs train (Megatron PP4 × EP8 × DP16, optimizer on the GPU) and generate (ATOM TP4 × 16), weights synced through GPU IPC within each node;
- separated (Tables 2–4): 48 GPUs train (PP6 × EP8, optimizer on the GPU) and 16 generate (ATOM TP8 × 2), weights synced over RDMA.

The code is public in [ROCm/ATOM pull request #3937](https://github.com/ROCm/ATOM/pull/3937), with each case runnable from `atomrl/examples/GRPOPerf/`.

### 3.4 Which changes count

Only equivalent optimizations count: the algorithm, the work per step and the number formats (BF16, FP8, MXFP8) stay as in NeMo-RL's recipe, and only the system configuration changes. Changes are graded:

- **Level A, mathematically equivalent:** parallel layout, the training / generation GPU split, expert placement, fused kernels, the weight-sync implementation.
- **Level B, a different numerical path with the same objective (marked):** a Triton RMSNorm backward in every Qwen3-32B row, and tuned GEMM configuration tables for FP8 generation (Qwen3-8B and Qwen3-32B, 128 × 128 block scaling) and MXFP8 generation (Qwen3-32B). Checked with the gate and the train-generation agreement.
- **Level C, different training numerics:** FP8 training (Table 2, marked †: gate not passed).

## 4. Results: the four tables

Throughput in tokens/s/GPU and step time in seconds, steps 3–8 of 10-step runs. "Avg gen len" is the average number of generated tokens per sample (NeMo-RL's G-Average Seq len); Tables 1 and 4 also give NeMo-RL's published value. "Runs" is the number of counted (gate-passing) runs; † = gate not passed (section 3.2). Ratio = AtomRL / NeMo-RL tokens/s/GPU. (B) marks rows with level-B kernel changes.

### 4.1 Table 1: BF16 training, BF16 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | NeMo-RL avg gen len | NeMo-RL tok/s/GPU | NeMo-RL step (s) | Ratio | Runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,164 | 2,720 | 154.3 | 3,201 | 2,656 | 159 | 1.02 (parity) | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,167 | 3,163 | 132.8 | 3,200 | 2,031 | 208 | 1.56 (a) | 2 |
| Qwen3-8B | on-policy | 8 | 3,250 | 5,511 | 156.3 | — | — | — | | 2 |
| Qwen3-8B | 1-step off | 8 | 3,248 | 6,349 | 135.7 | — | — | — | | 2 |
| Qwen3-32B (B) | on-policy | 16 | 3,221 | 1,673 | 255.1 | 3,257 | 1,589 | 271 | 1.05 | 2 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,652 | 129.0 | 3,261 | 1,528 | 141 | 1.08 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,498 | 179 | 249.8 | 5,702 | 141 | 333 | 1.27 (c) | 2 |

(a) Mostly from the training / generation GPU split (analysis); 1.19× against NeMo-RL's fastest 30B figure (2,656). (c) Colocated layout, generation at tensor parallelism 4 (ATOM TP4 × 16). Tensor parallelism 8 is about 8% faster but has a numerical issue, so it is not used. Reference, not compared: Qwen3-235B-A22B on 32 GPUs, separated, 215 tokens/s/GPU and 415.7 s, an earlier measurement.

### 4.2 Table 2: FP8 training, FP8 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,162 | 2,492† | 168.3 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,164 | 2,711† | 154.7 |
| Qwen3-8B (B) | on-policy | 8 | 3,246 | 6,115† | 140.6 |
| Qwen3-8B (B) | 1-step off | 8 | 3,250 | 6,205† | 138.9 |
| Qwen3-32B (B) | on-policy | 16 | 3,218 | 1,649† | 258.6 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,747† | 122.1 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a |

FP8 training: E4M3 with per-tensor scaling, the first and last transformer layers in BF16; generation is Table 3's FP8. † Gate not passed: FP8 training changes the training numerics, and no run of this table passes NeMo-RL's correctness gate; each row is the mean of its two runs, a performance reference only. NeMo-RL publishes no figures for this table.

### 4.3 Table 3: BF16 training, FP8 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | Runs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,161 | 2,566 | 163.4 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,889 | 145.1 | 2 |
| Qwen3-8B (B) | on-policy | 8 | 3,243 | 5,583 | 153.9 | 2 |
| Qwen3-8B (B) | 1-step off | 8 | 3,248 | 6,205 | 138.8 | 3 |
| Qwen3-32B (B) | on-policy | 16 | 3,220 | 1,692 | 252.2 | 2 |
| Qwen3-32B (B) | 1-step off | 32 | 3,220 | 1,659 | 128.6 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a | |

FP8 generation is ATOM's online quantization: per-token activation and per-channel weight scales for Qwen3-30B-A3B, 128 × 128 blocks for Qwen3-8B and Qwen3-32B (with a tuned GEMM table, level B); attention, `lm_head` and the MoE router stay in BF16. NeMo-RL's published FP8-generation figures on GB200 use MXFP8 (Table 4); it has none for this table.

**Why the 235B cells of Tables 2 and 3 read n/a.** With generation at tensor parallelism 8, Qwen3-235B-A22B's per-token, per-channel FP8 generation is not numerically sound: the gate value is not finite on some steps, and the average generated length grows to 6,795 tokens in Table 3, against 5,485 with MXFP8 generation on the same separated layout; Table 2's two runs average 5,507 and 6,565. It is no longer the same workload. A 64-GPU re-measurement at tensor parallelism 4 is pending. NeMo-RL has no such cells either.

### 4.4 Table 4: BF16 training, MXFP8 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | NeMo-RL avg gen len | NeMo-RL tok/s/GPU | NeMo-RL step (s) | Ratio | Runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,166 | 2,604 | 161.2 | — | — | — | | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,893 | 144.9 | 3,197 | 1,819 | 232 | 1.59 (a) | 2 |
| Qwen3-8B | on-policy | 8 | 3,244 | 5,458† | 157.5 | — | — | — | | 0 |
| Qwen3-8B | 1-step off | 8 | 3,244 | 6,249 | 137.7 | — | — | — | | 1 |
| Qwen3-32B (B) | on-policy | 16 | 3,209 | 1,802 | 236.1 | 3,239 | 1,677 | 255 | 1.07 (f) | 3 |
| Qwen3-32B (B) | 1-step off | 32 | 3,214 | 1,664 | 128.0 | 3,244 | 1,506 | 142 | 1.10 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,485 | 156 | 285.2 | 5,695 | 122 | 393 | 1.28 (d) | 2 |

MXFP8 generation keeps attention, `lm_head` and the MoE router in BF16, as NeMo-RL's MXFP8 recipe does; Qwen3-32B 1-step off also keeps its first 3 and last 12 layers in BF16, Qwen3-235B-A22B its first 3 and last 18. † Gate not passed: none of the four Qwen3-8B on-policy runs passes (single-token outliers from MXFP8's W8A8 numerics); the row is their mean, a performance reference only. (a) Mostly from the training / generation GPU split (analysis); 1.09× against NeMo-RL's fastest 30B figure (2,656). (f) Level-B changes, including a tuned MXFP8 GEMM table. (d) Separated layout (48 + 16 GPUs). Reference, not compared: Qwen3-235B-A22B on 32 GPUs, 218 tokens/s/GPU and 409.0 s, an earlier measurement.

The Qwen3-30B-A3B rows of Tables 2–4 run slower than BF16 generation partly because they follow NeMo-RL's 30B MXFP8-generation recipes, which leave `force_on_policy_ratio` at its default (off) and compute the old log-probabilities in a separate forward pass, whereas its 30B BF16 recipes turn it on and take them from the training forward. NeMo-RL publishes no 30B recipe for block or per-channel FP8 generation, so AtomRL's FP8-generation rows use the MXFP8 recipes' settings. NeMo-RL's own figures go the same way (1,819 against 2,031).

![All measured configurations for 8B, 30B and 32B](charts/fig5_all_configs_8b_30b_32b.png)

## 5. Qwen3-235B-A22B on 64 GPUs

- **Throughput.** On NeMo-RL's GPU count, the counted colocated BF16 runs (generation at tensor parallelism 4) reach 178.4–179.5 tokens/s/GPU (249.8 s a step, against NeMo-RL's 333 s), and the separated MXFP8 runs 155.9–156.5 (NeMo-RL: 122). Table 1 counts tensor parallelism 4 (1.27×); tensor parallelism 8 is about 8% faster but has a numerical issue, so it is not used.
- **Why only 64 GPUs are compared.** With twice the GPUs, the 64-GPU step is 1.66 times faster than the 32-GPU reference (415.7 → 249.8 s; a different layout and earlier code), so per-GPU throughput goes from 215 to 179. NeMo-RL's figure is for 64 GPUs, which makes 64 the comparable count.

## 6. How AtomRL gets there (qualitative)

Each change and its measured gain: [performance_journey.en.md](performance_journey.en.md). The main levers:

- **Fewer collectives per layer on 8-GPU nodes.** Qwen3-32B trains at TP1 × DP16 and generates at TP1, with recomputation and host memory making room. Each pair of GPUs in an MI355X node shares one link, so tensor-parallel traffic costs more than on NVLink-connected GB200, and TP1 avoids it. MI355X's large per-GPU memory, together with recomputation and host memory, is what makes TP1 fit, so part of this gain comes from the hardware.
- **Balancing training and generation in 1-step off.** A step takes the slower of generation and training plus the sync, so the GPUs are split along the critical path; this is most of the 30B 1-step off gain.
- **MoE expert placement by measured load.** With the router frozen, expert load is skewed; placing experts by measured load shortens the all-to-all and grouped-GEMM waits without changing what any expert computes.
- **A faster colocated weight sync for 235B.** Receiving each weight bucket once and relaying it along the node's GPUs is what makes colocating 235B on 64 GPUs pay off.
- **Fused kernels and runtime settings**, and the level-B kernel changes of section 3.4.

## Charts

| File | Content |
|---|---|
| [fig1](charts/fig1_tok_per_gpu_vs_nv.png) | Tokens/s/GPU, AtomRL vs NeMo-RL, the nine comparable rows |
| [fig2](charts/fig2_ratio_vs_nv.png) | The same as ratios, with each row's condition |
| [fig3](charts/fig3_step_time_vs_nv.png) | Step time, the nine comparable rows |
| [fig5](charts/fig5_all_configs_8b_30b_32b.png) | All four precision setups for 8B, 30B and 32B († = gate not passed) |

SVG versions sit next to the PNGs.

![Throughput ratio against NeMo-RL](charts/fig2_ratio_vs_nv.png)
