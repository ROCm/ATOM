# GRPO post-training throughput: AtomRL on AMD Instinct MI355X vs NVIDIA NeMo-RL v0.8 on GB200

> 2026-12-07. [中文](report.zh.md)
> Every measured AtomRL number below comes from AtomRL's final measurement (December 2026); NeMo-RL numbers are NeMo-RL v0.8's published GB200 figures. Ratios and differences are computed from them as stated.

## 1. Summary

AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X runs the GRPO performance cases of NVIDIA NeMo-RL v0.8 with the same recipes (samples per step, length limit, algorithm, data), and is measured with NeMo-RL's own throughput definition and correctness gate. NeMo-RL publishes GB200 figures for Qwen3-30B-A3B, Qwen3-32B and Qwen3-235B-A22B; we also report Qwen3-8B. Against NeMo-RL's published GB200 figures, per GPU:

| Case (GPUs) | Generation | AtomRL MI355X tokens/s/GPU | NeMo-RL GB200 tokens/s/GPU | Ratio | How to read it |
|---|---|---|---|---|---|
| Qwen3-30B-A3B on-policy (16) | BF16 | 2,720 | 2,656 | 1.02× | parity |
| Qwen3-30B-A3B 1-step off (16) | BF16 | 3,163 | 2,031 | 1.56× | mostly from the training / generation GPU split (our analysis) |
| Qwen3-30B-A3B 1-step off (16) | MXFP8 | 2,893 | 1,819 | 1.59× | mostly from the training / generation GPU split (our analysis) |
| Qwen3-32B on-policy (16) | BF16 | 1,673 | 1,589 | 1.05× | level-B kernel changes |
| Qwen3-32B 1-step off (32) | BF16 | 1,652 | 1,528 | 1.08× | level-B kernel changes |
| Qwen3-32B on-policy (16) | MXFP8 | 1,802 | 1,677 | 1.07× | lead depends on a level-B change (tuned MXFP8 GEMM table) |
| Qwen3-32B 1-step off (32) | MXFP8 | 1,664 | 1,506 | 1.10× | level-B kernel changes |
| Qwen3-235B-A22B on-policy (64) | MXFP8 | 156 | 122 | 1.28× | 2 of 3 runs pass the gate; one of the two has a single-step spike |
| Qwen3-235B-A22B on-policy (64) | BF16 | 179 | 141 | 1.27× | generation at tensor parallelism 4; 2 of 2 runs pass the gate |

- **30B and 32B (seven rows, each with at least two gate-passing runs).** The 32B rows are 1.05–1.10× and use level-B kernel changes (same objective, a different numerical path; section 3.4). 30B on-policy at 1.02× is parity: a 2.4% lead over a published figure whose run-to-run spread is unknown, while our own runs of a row differ by up to 1.75% and our responses are slightly shorter (section 7).
- **30B 1-step off (1.56× / 1.59×).** The ratio is large mainly because NeMo-RL's published 1-step off figure is 23.5% below its own on-policy figure (2,031 against 2,656), while ours is 16.3% above our on-policy figure (3,163 against 2,720). We attribute this mainly to how the 16 GPUs are split between training and generation; that is our analysis, not a measurement of NeMo-RL. Against NeMo-RL's fastest 30B figure (2,656, BF16 on-policy), the 1-step off rows are 1.19× (BF16) and 1.09× (MXFP8).
- **235B on NeMo-RL's 64 GPUs.** 1.27× with BF16 generation (colocated layout, generation at tensor parallelism 4; 2 of 2 runs pass the gate) and 1.28× with MXFP8 generation (separated layout; 2 of 3 runs pass, one of them with a single-step spike). Generation at tensor parallelism 8 is faster, 193–196 tokens/s/GPU in five runs (1.37× for its one passing run), but passes the gate in only 1 of 5 runs because of a generation-side numerical issue at tensor parallelism 8 that is under investigation; it is not counted until that is fixed (section 5).
- **No NeMo-RL figure to compare with:** Qwen3-8B in all four tables, Qwen3-30B-A3B on-policy with MXFP8 generation, and every cell of Tables 2 and 3 (FP8 training; FP8 generation). These are reported as measurements only. The two 235B cells of Tables 2 and 3 read n/a: their generation numerics are not sound and the cause is under investigation (section 4.3).

![Tokens/s/GPU against NeMo-RL](charts/fig1_tok_per_gpu_vs_nv.png)

## 2. What was compared

**Recipes.** Each row uses NeMo-RL's recipe for the case:

| Model | Type | Samples per step (generation and training batch) | Max sequence length | GPUs |
|---|---|---|---|---|
| Qwen3-8B | dense | 2,048 | 4,096 | 8 |
| Qwen3-32B | dense | 2,048 | 4,096 | 16 on-policy, 32 1-step off |
| Qwen3-30B-A3B | MoE | 2,048 | 4,096 | 16 |
| Qwen3-235B-A22B | MoE | 512 | 8,192 | 64 (NeMo-RL's count); 32 as a reference row |

The data and prompt are NeMo-RL's: OpenMathInstruct-2 with NeMo-RL's chain-of-thought prompt. The algorithm follows NeMo-RL's GRPO recipes: a KL penalty with a reference-model forward every step, leave-one-out advantages, Math-Verify rewards, untruncated prompts, the MoE router frozen and computed in fp64, and `force_on_policy_ratio` and importance-sampling correction set per recipe. "On-policy" generates with the current weights; "1-step off" lets generation run one step ahead of training. What the recipe does not fix is how long the sampled responses are (section 7).

**Our side.** AtomRL on AMD Instinct MI355X, 8 GPUs per node, 1–8 nodes. Qwen3-30B-A3B rows use one 200 Gb/s NIC per node; Qwen3-32B and Qwen3-235B-A22B rows use eight 400 Gb/s NICs per node; Qwen3-8B runs on one node.

**NeMo-RL's side.** NeMo-RL v0.8.0's published performance summary for GB200 ([NeMo-RL performance summary](https://docs.nvidia.com/nemo/rl/latest/about/performance-summary.html), read on 2026-12-04). We did not re-run or tune NeMo-RL; its numbers are taken as published. "GPU" there means a Blackwell GPU (its GB200 recipes use 4 GPUs per node); here it means an MI355X GPU.

## 3. Method and definitions

### 3.1 Throughput

Tokens/s/GPU uses NeMo-RL v0.8's definition: all tokens of a step (prompt and response) divided by the step time and by all GPUs of the run, generation GPUs included. As in NeMo-RL's performance table, each run has 10 steps and a row is the mean over steps 3–8 of its counted runs.

### 3.2 Correctness gate

NeMo-RL's gate is on `token_mult_prob_error`, the mean over response tokens of exp(|log p_train − log p_generation|), so 1.0 means training and generation agree exactly. A run passes when both the median over its 10 steps and the last step are below 1.1. Tables 1, 3 and 4 count only passing runs. A row with fewer than two passing runs got repeat runs (up to five in total); a row with no passing run is reported from all its runs and starred. Table 2 (FP8 training) is not held to the gate.

The gate checks the median and step 10 only, so a passing run can still contain a single step far above 1.1: one token out of millions in a step whose probability differs greatly between training and generation is enough. In 7 of the 9 compared rows the counted runs include a single step above 10, BF16 generation included (609.3 in a Qwen3-30B-A3B on-policy run). When we say a row "passes", it means this gate, nothing stronger. It checks that training and generation agree on token probabilities, not that the model learns.

### 3.3 Code and configurations

All rows except Qwen3-235B-A22B come from one frozen code version. The separated 64-GPU 235B rows run the same code with their own configurations; the colocated 64-GPU row (Table 1) adds changes to how the colocated weight sync is received. The 32-GPU 235B rows are earlier measurements, kept as references.

The configuration of each row (parallel layout, how many GPUs train and how many generate, expert placement, fused kernels) was found by an automated search on our side, over several rounds. NeMo-RL's layouts are those of its published recipes; for 235B on 64 GB200 they are generation TP4 × PP2 and training TP2 × CP2 × EP16 × PP4. Ours for 235B (expert parallelism is formed inside the data-parallel groups, so the factors do not multiply to the GPU count):

- colocated (Table 1): all 64 GPUs train (Megatron PP4 × EP8 × DP16, optimizer on the GPU) and generate (ATOM TP4 × 16), weights synced through GPU IPC within each node;
- separated (Tables 2–4): 48 GPUs train (PP6 × EP8, optimizer on the GPU) and 16 generate (ATOM TP8 × 2), weights synced over RDMA.

### 3.4 Which changes count

Only equivalent optimizations count: the algorithm, the work per step and the number formats (BF16, FP8, MXFP8) stay as in NeMo-RL's recipe; only the system configuration changes. Changes are graded:

- **Level A, mathematically equivalent:** parallel layout, the training / generation GPU split, expert placement, fused kernels, weight-sync implementation.
- **Level B, the numerical path changes but not the objective (marked):** a Triton RMSNorm backward in every Qwen3-32B row, and tuned GEMM configuration tables for FP8 generation (Qwen3-8B and Qwen3-32B, 128 × 128 block scaling) and for MXFP8 generation (Qwen3-32B). Checked with the gate and the train-generation agreement.
- **Level C, changes the training numerics:** FP8 training. Reported separately (Table 2), never counted as a gain.

## 4. Results: the four tables

Throughput in tokens/s/GPU and step time in seconds, steps 3–8 of 10-step runs. "Avg gen len" is the average number of generated tokens per sample (NeMo-RL's G-Average Seq len); Tables 1 and 4 also give NeMo-RL's published value. "Runs" is passing / started runs. Ratio = AtomRL / NeMo-RL tokens/s/GPU. (B) marks rows with level-B kernel changes.

### 4.1 Table 1: BF16 training, BF16 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | NeMo-RL avg gen len | NeMo-RL tok/s/GPU | NeMo-RL step (s) | Ratio | Runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,164 | 2,720 | 154.3 | 3,201 | 2,656 | 159 | 1.02 (parity) | 2 / 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,167 | 3,163 | 132.8 | 3,200 | 2,031 | 208 | 1.56 (a) | 2 / 3 |
| Qwen3-8B | on-policy | 8 | 3,250 | 5,511 | 156.3 | — | — | — | | 2 / 2 |
| Qwen3-8B | 1-step off | 8 | 3,248 | 6,349 | 135.7 | — | — | — | | 2 / 2 |
| Qwen3-32B (B) | on-policy | 16 | 3,221 | 1,673 | 255.1 | 3,257 | 1,589 | 271 | 1.05 | 2 / 2 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,652 | 129.0 | 3,261 | 1,528 | 141 | 1.08 | 2 / 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,498 | 179 | 249.8 | 5,702 | 141 | 333 | 1.27 (c) | 2 / 2 |

(a) Mostly from the training / generation GPU split (our analysis); 1.19× against NeMo-RL's fastest 30B figure (2,656). (c) Colocated layout, generation at tensor parallelism 4 (ATOM TP4 × 16); both runs pass the gate (3 and 2 of their 10 steps at or above 1.1, the largest 62.8 and 1.19). With generation at tensor parallelism 8 the same layout is faster, 193–196 tokens/s/GPU in all five runs (1.37× for its one passing run), but passed the gate in only 1 of 5 runs (each run's largest step between 26 and 9.0e4), because of a generation-side numerical issue at tensor parallelism 8 that is under investigation; it is not counted. The separated layout (48 + 16 GPUs) measured 142 tokens/s/GPU at tensor parallelism 4 (2 of 2 runs passing) and 153 at tensor parallelism 8 (1 of 3). Reference, not compared: Qwen3-235B-A22B on 32 GPUs, separated, 215 tokens/s/GPU and 415.7 s, earlier measurement.

### 4.2 Table 2: FP8 training, FP8 generation (level C, reported separately)

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,162 | 2,492 | 168.3 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,164 | 2,711 | 154.7 |
| Qwen3-8B (B) | on-policy | 8 | 3,246 | 6,115 | 140.6 |
| Qwen3-8B (B) | 1-step off | 8 | 3,250 | 6,205 | 138.9 |
| Qwen3-32B (B) | on-policy | 16 | 3,218 | 1,649 | 258.6 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,747 | 122.1 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a |

FP8 training: E4M3 with per-tensor scaling, the first and last transformer layers in BF16; generation is the FP8 of Table 3. **No run in this table passes the gate** (each fails on its median or its last step), so every row is a performance reference only, not a like-for-like result. NeMo-RL publishes no figure for this table. The 235B cell is n/a for the same reason as in Table 3.

### 4.3 Table 3: BF16 training, FP8 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | Runs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,161 | 2,566 | 163.4 | 2 / 3 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,889 | 145.1 | 2 / 4 |
| Qwen3-8B (B) | on-policy | 8 | 3,243 | 5,583 | 153.9 | 2 / 4 (e) |
| Qwen3-8B (B) | 1-step off | 8 | 3,248 | 6,205 | 138.8 | 3 / 3 |
| Qwen3-32B (B) | on-policy | 16 | 3,220 | 1,692 | 252.2 | 2 / 3 |
| Qwen3-32B (B) | 1-step off | 32 | 3,220 | 1,659 | 128.6 | 2 / 2 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a | |

FP8 generation is ATOM's online quantization: per-token activation and per-channel weight scales for Qwen3-30B-A3B, 128 × 128 blocks for Qwen3-8B and Qwen3-32B (with a tuned GEMM table, level B); attention, `lm_head` and the MoE router stay in BF16. NeMo-RL's published FP8-generation figures on GB200 use MXFP8 (Table 4); it publishes none for this table. (e) One more run hung at start-up and produced no steps.

**Why the 235B cells of Tables 2 and 3 read n/a.** Qwen3-235B-A22B with per-token, per-channel FP8 generation is not numerically sound: its gate value is not finite on some steps, and the average generated length rises to 6,795 tokens in Table 3, against 5,485 with MXFP8 generation on the same separated layout (Table 4); Table 2's two runs average 5,507 and 6,565. So it is no longer the same workload. The cause is under investigation. NeMo-RL has no such cells either.

### 4.4 Table 4: BF16 training, MXFP8 generation

| Model | Policy | GPUs | AtomRL avg gen len | AtomRL tok/s/GPU | AtomRL step (s) | NeMo-RL avg gen len | NeMo-RL tok/s/GPU | NeMo-RL step (s) | Ratio | Runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,166 | 2,604 | 161.2 | — | — | — | | 2 / 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,893 | 144.9 | 3,197 | 1,819 | 232 | 1.59 (a) | 2 / 2 |
| Qwen3-8B | on-policy | 8 | 3,244 | 5,458\* | 157.5 | — | — | — | | 0 / 4 |
| Qwen3-8B | 1-step off | 8 | 3,244 | 6,249 | 137.7 | — | — | — | | 1 / 3 |
| Qwen3-32B (B) | on-policy | 16 | 3,209 | 1,802 | 236.1 | 3,239 | 1,677 | 255 | 1.07 (f) | 3 / 3 |
| Qwen3-32B (B) | 1-step off | 32 | 3,214 | 1,664 | 128.0 | 3,244 | 1,506 | 142 | 1.10 | 2 / 3 |
| Qwen3-235B-A22B | on-policy | 64 | 5,485 | 156 | 285.2 | 5,695 | 122 | 393 | 1.28 (d) | 2 / 3 |

MXFP8 generation keeps attention, `lm_head` and the MoE router in BF16, as NeMo-RL's MXFP8 recipe does; Qwen3-32B 1-step off also keeps its first 3 and last 12 layers in BF16, Qwen3-235B-A22B its first 3 and last 18. \* No run passed the gate (single-token outliers); reported from all four runs. The Qwen3-8B rows were reported after four and three runs. (a) Mostly from the training / generation GPU split (our analysis); 1.09× against NeMo-RL's fastest 30B figure (2,656). (f) The lead depends on a level-B change: without the tuned MXFP8 GEMM table this row would likely fall below NeMo-RL (an inference, not measured). (d) Separated layout (48 + 16 GPUs). 2 of 3 runs passed; one of the two has a single step of 1.07e9, the other stays at or below 1.276. Reference, not compared: Qwen3-235B-A22B on 32 GPUs, 218 tokens/s/GPU and 409.0 s, earlier measurement.

The Qwen3-30B-A3B rows of Tables 2–4 run slower than BF16 generation partly because they follow NeMo-RL's 30B MXFP8-generation recipes, which leave `force_on_policy_ratio` at its default (off) and so compute the old log-probabilities in a separate forward pass, while its 30B BF16 recipes turn it on and take them from the training forward. NeMo-RL publishes no 30B recipe for block or per-channel FP8 generation, so our FP8-generation rows use the MXFP8 recipes' settings. NeMo-RL's own figures show the same direction (1,819 against 2,031).

![All measured configurations for 8B, 30B and 32B](charts/fig5_all_configs_8b_30b_32b.png)

## 5. Qwen3-235B-A22B on 64 GPUs

![235B runs and gate](charts/fig4_235b_runs_and_gate.png)

- **Throughput.** On NeMo-RL's own GPU count, the counted colocated BF16 runs (generation at tensor parallelism 4) land at 178.4–179.5 tokens/s/GPU (249.8 s a step, against NeMo-RL's 333 s), and the separated MXFP8 runs at 155.9–156.5 (NeMo-RL: 122). With generation at tensor parallelism 8 the colocated layout is faster still, 193–196.
- **The gate at tensor parallelism 4 and 8.** At tensor parallelism 4 both colocated runs pass (3 and 2 of their 10 steps at or above 1.1, the largest 62.8 and 1.19). At tensor parallelism 8 the gate values run high overall: in the four completed colocated runs 21 of 40 steps are at or above 1.1, the three failing runs fail on the median (3.521, 1.100, 1.166), and each run's largest step is between 26 and 9.0e4; a step can jump to 18–90,000 while that step's train-generation KL stays near 0.007, the signature of a few tokens with very different probabilities in training and generation. The separated MXFP8 runs (generation at tensor parallelism 8) have 12 of 30 steps at or above 1.1; one passing run has a step of 1.07e9, the other stays at or below 1.276.
- **What we know of the cause.** A generation-side numerical issue that appears at tensor parallelism 8; at tensor parallelism 4 the same layout passes. Under investigation. Single steps above 10 alone are not specific to it: they also occur in counted runs of other rows (section 3.2).
- **What that means for the numbers.** Table 1 counts tensor parallelism 4 (1.27×). The faster tensor-parallelism-8 configuration (1.37× for its passing run) is not counted until the issue is fixed. 1.28× (MXFP8, generation at tensor parallelism 8) carries the condition "2 of 3 runs pass, and one of the two has a single-step spike".
- **Why not quote the 32-GPU number.** With twice the GPUs, the 64-GPU step is 1.66 times faster than the 32-GPU reference (415.7 → 249.8 s; a different layout and earlier code), short of the 2 times that would keep per-GPU throughput, which therefore drops from 215 to 179. NeMo-RL's figure is for 64 GPUs, so 64 is the comparable count.

## 6. How AtomRL gets there (qualitative)

Measured gains of individual changes are internal measurements and are not part of the tables; the main levers were:

- **Fewer collectives per layer on 8-GPU nodes.** Qwen3-32B trains at TP1 × DP16 and generates at TP1, with recomputation and host memory making room. On MI355X nodes each pair of GPUs shares one link, so tensor-parallel traffic costs more than on NVLink-connected GB200, and TP1 avoids it. MI355X's large per-GPU memory, together with recomputation and host memory, is what makes TP1 fit, so part of this gain is hardware.
- **Balancing training and generation in 1-step off.** The step time is the slower of generation and training plus the sync, so the GPUs are split where the critical path is; this is most of the 30B 1-step off gain.
- **MoE expert placement by measured load.** With the router frozen, expert load is skewed; placing experts by measured load shortens the all-to-all and grouped-GEMM waits without changing what any expert computes.
- **A faster colocated weight sync for 235B.** Receiving each weight bucket once and relaying it along the node's GPUs is what makes colocating 235B on 64 GPUs pay off.
- **Fused kernels and runtime settings**, and the level-B kernel changes listed in section 3.4.

## 7. Limitations and open items

- **Published, not re-measured, NeMo-RL numbers.** We compare against NeMo-RL v0.8's published GB200 figures; we did not tune or re-run NeMo-RL, while our configurations were searched on our side. The gate is applied to our runs; NeMo-RL's published figures do not come with per-run gate results.
- **Per-GPU, system-level comparison.** The ratios compare whole systems (hardware, software stack and configuration) per GPU on the same recipes. They are not per-node, per-watt or per-dollar comparisons, and not a chip-only comparison: GB200 and MI355X nodes differ in scale-up domain, memory per GPU and networking.
- **Response length.** Our average generated length is 0.9–3.7% shorter than NeMo-RL's published value in all nine compared rows (for example 3,164 against 3,201 for 30B on-policy, 5,498 against 5,702 for 235B BF16; see the avg gen len columns of Tables 1 and 4). Throughput counts every token, which accounts for most of the difference but not all: longer sequences cost more per token, while step time depends on the longest responses rather than the average. The direction and size of the remaining effect are not measured.
- **235B.** Table 1 counts generation at tensor parallelism 4 (2 of 2 runs pass); the faster tensor-parallelism-8 configuration passes the gate in only 1 of 5 runs because of a generation-side numerical issue under investigation (one of those runs also stopped at step 8 on a KV-cache wake-up timeout). 1.28× (MXFP8) passes 2 of 3, one of them with a single-step spike.
- **235B FP8 generation** (per-token, per-channel) is not numerically sound; those cells read n/a, cause under investigation.
- **Level-B changes.** The 32B rows depend on level-B kernel changes. Without the tuned MXFP8 GEMM table, the 32B MXFP8 on-policy row would likely fall below NeMo-RL's figure, and without the Triton RMSNorm backward the 32B BF16 rows' lead would shrink (inferences, not measured).
- **Networking.** The 30B rows ran on one 200 Gb/s NIC per node, not on the 400 Gb/s NICs the 32B and 235B rows use.
- **Short runs; convergence not shown.** Every row is measured over 10 steps; the gate checks agreement between training and generation, not learning. In 100-step runs under the same recipes, generation precision has no measurable effect: against the BF16 run of the same configuration, step-by-step paired differences stay within 0.005 in accuracy and 9 tokens in response length per 10-step window (Qwen3-8B on-policy with FP8 and MXFP8 generation; Qwen3-8B and Qwen3-30B-A3B 1-step off with MXFP8), even where MXFP8 fails the gate. The same comparison detects a tenfold learning-rate increase within 16 steps (+0.015 accuracy and −92 tokens in steps 11–16). But at the recipe's learning rate (3e-7) the policy barely moves in 100 steps, so this is not evidence that training converges to the same place; that needs a configuration that learns and has not been measured yet.
- **Qwen3-8B MXFP8 generation** fails the gate in all four on-policy runs (single-token outliers) and passes 1 of 3 in 1-step off. **FP8 training** (Table 2) passes in no run.
- **Code.** The changes are published for reference in [ROCm/ATOM pull request #3937](https://github.com/ROCm/ATOM/pull/3937), with the cases as runnable examples in `atomrl/examples/GRPOPerf/`, and are being upstreamed through separate pull requests.

**To be added when available:** the root cause of the 235B gate behavior on 64 GPUs and of the 235B FP8-generation numerics; a convergence comparison with a configuration that actually learns.

## Charts

| File | Content |
|---|---|
| [fig1](charts/fig1_tok_per_gpu_vs_nv.png) | Tokens/s/GPU, AtomRL vs NeMo-RL, the nine comparable rows |
| [fig2](charts/fig2_ratio_vs_nv.png) | The same as ratios, with each row's caveat |
| [fig3](charts/fig3_step_time_vs_nv.png) | Step time, the nine comparable rows |
| [fig4](charts/fig4_235b_runs_and_gate.png) | 235B on 64 GPUs: every run's throughput and gate values |
| [fig5](charts/fig5_all_configs_8b_30b_32b.png) | All four precision setups for 8B, 30B and 32B |
| [fig6](charts/fig6_convergence_paired_difference.png) | 100-step runs: accuracy and response length minus the BF16 run of the same configuration (5-step moving mean), with the learning-rate control |

Figures 1–5 also come as SVG next to the PNGs.

![Throughput ratio against NeMo-RL](charts/fig2_ratio_vs_nv.png)

![Long runs: paired difference to BF16](charts/fig6_convergence_paired_difference.png)
