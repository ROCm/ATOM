# GRPO post-training throughput: AtomRL on AMD Instinct MI355X

> [中文](report.zh.md). All numbers are AtomRL measurements on AMD Instinct MI355X from the final measurement.

## 1. Summary

On the GRPO performance cases defined by NeMo-RL v0.8 (Qwen3-30B-A3B, Qwen3-32B and Qwen3-235B-A22B), plus Qwen3-8B on NeMo-RL's Qwen3-32B recipe settings, AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X reaches 2,604–3,163 tokens/s/GPU on Qwen3-30B-A3B, 1,652–1,802 on Qwen3-32B, 5,511–6,349 on Qwen3-8B and 156–179 on Qwen3-235B-A22B on 64 GPUs, with BF16 and MXFP8 generation. Recipes (samples per step, length limit, algorithm, data), the throughput definition and the correctness gate are the cases' own.

| Case (GPUs) | Generation | Tokens/s/GPU | Step (s) | Configuration |
|---|---|---|---|---|
| Qwen3-30B-A3B on-policy (16) | BF16 | 2,720 | 154.3 | colocated, training EP8 × DP2 |
| Qwen3-30B-A3B on-policy (16) | MXFP8 | 2,604 | 161.2 | colocated, training EP8 × DP2 |
| Qwen3-30B-A3B 1-step off (16) | BF16 | 3,163 | 132.8 | 12 training + 4 generation GPUs |
| Qwen3-30B-A3B 1-step off (16) | MXFP8 | 2,893 | 144.9 | 12 training + 4 generation GPUs |
| Qwen3-8B on-policy (8) | BF16 | 5,511 | 156.3 | colocated, training TP1 × DP8 |
| Qwen3-8B 1-step off (8) | BF16 | 6,349 | 135.7 | 4 training + 4 generation GPUs |
| Qwen3-32B on-policy (16) | BF16 | 1,673 | 255.1 | colocated, training TP1 × DP16, generation TP1; level-B kernel changes |
| Qwen3-32B 1-step off (32) | BF16 | 1,652 | 129.0 | 16 training + 16 generation GPUs; level-B kernel changes |
| Qwen3-32B on-policy (16) | MXFP8 | 1,802 | 236.1 | as BF16; level-B kernel changes, including a tuned MXFP8 GEMM table |
| Qwen3-32B 1-step off (32) | MXFP8 | 1,664 | 128.0 | as BF16; level-B kernel changes |
| Qwen3-235B-A22B on-policy (64) | BF16 | 179 | 249.8 | colocated, generation at tensor parallelism 4 |
| Qwen3-235B-A22B on-policy (64) | MXFP8 | 156 | 285.2 | training and generation on separate GPUs (48 + 16) |

- **Qwen3-30B-A3B and Qwen3-32B.** The four 32B rows use level-B kernel changes (same objective, a different numerical path; section 3.4). The counted runs of a row differ by up to 1.75%.
- **1-step off.** Generation runs one step ahead of training on its own GPUs. On Qwen3-30B-A3B, with 12 training and 4 generation GPUs, 1-step off runs 16.3% above on-policy (3,163 against 2,720 tokens/s/GPU).
- **Qwen3-235B-A22B on 64 GPUs.** 179 tokens/s/GPU with BF16 generation (training and generation colocated, generation at tensor parallelism 4) and 156 with MXFP8 generation (separated, generation at tensor parallelism 8). Generation at tensor parallelism 8 has a numerical issue that makes some runs fail the gate. The colocated BF16 row generates at tensor parallelism 4, where both runs pass the gate, at a cost of about 8%; the separated rows have the issue (section 5).
- **Correctness.** Every counted run passes the cases' correctness gate, and the training was checked in actual training runs: NeMo-RL's Llama-3.1-8B-Instruct example on AtomRL raises validation accuracy from 0.418 to 0.529 over its first 300 steps, and the Qwen3-8B and Qwen3-30B-A3B configurations of the tables, trained for 200 steps at a training learning rate, gain +0.052 to +0.065 in MATH-500 accuracy with every generation precision ([correctness.en.md](correctness.en.md)).
- **Marked rows.** † marks the rows where no run passes the gate (Table 2, FP8 training; Qwen3-8B on-policy in Table 4); they give the mean of all runs as a performance reference only. The 235B cells of Tables 2 and 3 read n/a (generation numerics not sound). Reasons in section 4.

## 2. Cases and setup

**Recipes.** Each row uses NeMo-RL v0.8's recipe for the case (NeMo-RL defines no Qwen3-8B case; the Qwen3-8B rows use its Qwen3-32B recipe settings, but 50 learning-rate warmup steps where that recipe has 2):

| Model | Type | Samples per step (generation and training batch) | Max sequence length | GPUs |
|---|---|---|---|---|
| Qwen3-8B | dense | 2,048 | 4,096 | 8 |
| Qwen3-32B | dense | 2,048 | 4,096 | 16 on-policy, 32 1-step off |
| Qwen3-30B-A3B | MoE | 2,048 | 4,096 | 16 |
| Qwen3-235B-A22B | MoE | 512 | 8,192 | 64; 32 as a reference row |

Data and prompt are NeMo-RL's: OpenMathInstruct-2 with NeMo-RL's chain-of-thought prompt. The algorithm follows NeMo-RL's GRPO recipes: a KL penalty with a reference-model forward every step, leave-one-out advantages, Math-Verify rewards, untruncated prompts, the MoE router frozen and computed in fp64, and `force_on_policy_ratio` and importance-sampling correction set per recipe. "On-policy" generates with the current weights; "1-step off" lets generation run one step ahead of training. A recipe cannot fix the length of the sampled responses, so throughput is counted per token and every table gives the average generated length.

**Platform.** AMD Instinct MI355X, 8 GPUs per node, 1–8 nodes. Qwen3-30B-A3B rows use one 200 Gb/s NIC per node, Qwen3-32B and Qwen3-235B-A22B rows eight 400 Gb/s NICs per node; Qwen3-8B runs on one node.

## 3. Method and definitions

### 3.1 Throughput

Tokens/s/GPU follows NeMo-RL v0.8's definition: all tokens of a step (prompt and response) divided by the step time and by every GPU of the run, generation GPUs included. As the cases define, each run has 10 steps, and a row is the mean over steps 3–8 of its counted runs.

### 3.2 Correctness gate

NeMo-RL's gate is on `token_mult_prob_error`, the mean over response tokens of exp(|log p_train − log p_generation|); 1.0 means training and generation agree exactly. A run passes when both the median over its 10 steps and the last step are below 1.1. The tables count passing runs only. A row without any passing run gives the mean of all its runs, marked † (gate not passed), as a performance reference only: every row of Table 2 (FP8 training) and Qwen3-8B on-policy in Table 4.

Because the gate looks at the median and at step 10, a passing run can still include a single step far above 1.1: one token among the millions of a step whose probability differs greatly between training and generation is enough (609.3 in one Qwen3-30B-A3B BF16 on-policy run). The gate checks that training and generation agree on token probabilities; that the training learns is shown by longer runs. The metric, the gate, the gate values of every counted run and the convergence results: [correctness.en.md](correctness.en.md).

### 3.3 Code and configurations

| Rows | Commit |
|---|---|
| Qwen3-8B, Qwen3-30B-A3B, Qwen3-32B, all four tables | `6aa6c25eac4ce57882829ff94f5d1b78f853f640` (tag [`grpoperf-final-6aa6c25ea`](https://github.com/xysheng-AMD/ATOM/tree/grpoperf-final-6aa6c25ea)) |
| Qwen3-235B-A22B on 64 GPUs, separated (Tables 2–4) | `2504eeaf6760576d8287fec4e93c7e3be05c563b`: the same code with their configurations added |
| Qwen3-235B-A22B on 64 GPUs, colocated (Table 1) | one run at `7ea1685430198132a97a887a0a236c9cc6eb9ca4` (tag [`grpoperf-final-235b-7ea168543`](https://github.com/xysheng-AMD/ATOM/tree/grpoperf-final-235b-7ea168543)), which adds a fix to how a rank receives the colocated weight sync; the other at `2504eeaf6`, without that fix and with uncommitted diagnostic logging |
| Qwen3-235B-A22B on 32 GPUs, reference rows | `622080105266ed9d3fe497e6d100af73bfe9c19f`, an earlier version |

All of them are in the history of the second tag. Every run behind the tables, counted or not, is in [measured/report_runs.csv](../measured/report_runs.csv) with its commit, computed by `metrics.py` from the trainer log. One more, `fin-t3-8b-on-r3`, hung at start-up and logged no step.

Each row's configuration (parallel layout, how many GPUs train and how many generate, expert placement, fused kernels) comes from an automated strategy search ([strategy_report.en.md](strategy_report.en.md)). The layouts for 235B (expert parallelism is formed inside the data-parallel groups, so the factors do not multiply to the GPU count):

- colocated (Table 1): all 64 GPUs train (Megatron PP4 × EP8 × DP16, optimizer on the GPU) and generate (ATOM TP4 × 16), weights synced through GPU IPC within each node;
- separated (Tables 2–4): 48 GPUs train (PP6 × EP8, optimizer on the GPU) and 16 generate (ATOM TP8 × 2), weights synced over RDMA.

[ROCm/ATOM pull request #3937](https://github.com/ROCm/ATOM/pull/3937) has the same changes on a newer main, with later commits; it is not the code that was measured.

### 3.4 Which changes count

Only equivalent optimizations count: the algorithm, the work per step and the number formats (BF16, FP8, MXFP8) stay as in the case's recipe, and only the system configuration changes. Changes are graded:

- **Level A, mathematically equivalent:** parallel layout, the training / generation GPU split, expert placement, fused kernels, the weight-sync implementation.
- **Level B, a different numerical path with the same objective (marked):** a Triton RMSNorm backward in every Qwen3-32B row, and tuned GEMM configuration tables for FP8 generation (Qwen3-8B and Qwen3-32B, 128 × 128 block scaling) and MXFP8 generation (Qwen3-32B), and fp32 routing probabilities for the experts in Table 2's Qwen3-30B-A3B rows. Checked with the gate and the train-generation agreement.
- **Level C, different training numerics:** FP8 training (Table 2, marked †: gate not passed).

## 4. Results: the four tables

Throughput in tokens/s/GPU and step time in seconds, steps 3–8 of 10-step runs. "Avg gen len" is the average number of generated tokens per sample (G-Average Seq len in NeMo-RL's metrics). "Runs" is the number of counted (gate-passing) runs; † = gate not passed (section 3.2). (B) marks rows with level-B changes.

### 4.1 Table 1: BF16 training, BF16 generation

| Model | Policy | GPUs | Avg gen len | Tok/s/GPU | Step (s) | Runs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,164 | 2,720 | 154.3 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,167 | 3,163 | 132.8 | 2 |
| Qwen3-8B | on-policy | 8 | 3,250 | 5,511 | 156.3 | 2 |
| Qwen3-8B | 1-step off | 8 | 3,248 | 6,349 | 135.7 | 2 |
| Qwen3-32B (B) | on-policy | 16 | 3,221 | 1,673 | 255.1 | 2 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,652 | 129.0 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,498 | 179 | 249.8 | 2 |

Qwen3-30B-A3B 1-step off: 12 training and 4 generation GPUs. Qwen3-235B-A22B: colocated layout, generation at tensor parallelism 4 (ATOM TP4 × 16); tensor parallelism 8 is about 8% faster but has a numerical issue (section 5), so it is not used. Reference row: Qwen3-235B-A22B on 32 GPUs, separated, generation at tensor parallelism 8, where that issue is known, 215 tokens/s/GPU and 415.7 s, an earlier measurement; both of its runs passed the gate.

### 4.2 Table 2: FP8 training, FP8 generation

| Model | Policy | GPUs | Avg gen len | Tok/s/GPU | Step (s) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B (B) | on-policy | 16 | 3,162 | 2,492† | 168.3 |
| Qwen3-30B-A3B (B) | 1-step off | 16 | 3,164 | 2,711† | 154.7 |
| Qwen3-8B (B) | on-policy | 8 | 3,246 | 6,115† | 140.6 |
| Qwen3-8B (B) | 1-step off | 8 | 3,250 | 6,205† | 138.9 |
| Qwen3-32B (B) | on-policy | 16 | 3,218 | 1,649† | 258.6 |
| Qwen3-32B (B) | 1-step off | 32 | 3,217 | 1,747† | 122.1 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a |

FP8 training: E4M3 with per-tensor scaling, the first and last transformer layers in BF16; generation is Table 3's FP8. † Gate not passed: FP8 training changes the training numerics, and no run of this table passes the correctness gate; each row is the mean of its two runs, a performance reference only.

### 4.3 Table 3: BF16 training, FP8 generation

| Model | Policy | GPUs | Avg gen len | Tok/s/GPU | Step (s) | Runs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,161 | 2,566 | 163.4 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,889 | 145.1 | 2 |
| Qwen3-8B (B) | on-policy | 8 | 3,243 | 5,583 | 153.9 | 2 |
| Qwen3-8B (B) | 1-step off | 8 | 3,248 | 6,205 | 138.8 | 3 |
| Qwen3-32B (B) | on-policy | 16 | 3,220 | 1,692 | 252.2 | 2 |
| Qwen3-32B (B) | 1-step off | 32 | 3,220 | 1,659 | 128.6 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a | |

FP8 generation is ATOM's online quantization: per-token activation and per-channel weight scales for Qwen3-30B-A3B, 128 × 128 blocks for Qwen3-8B and Qwen3-32B (with a tuned GEMM table, level B); attention, `lm_head` and the MoE router stay in BF16.

**Why the 235B cells of Tables 2 and 3 read n/a.** With generation at tensor parallelism 8, Qwen3-235B-A22B's per-token, per-channel FP8 generation is not numerically sound: the gate value is not finite on some steps, and the average generated length grows to 6,795 tokens in Table 3, against 5,485 with MXFP8 generation on the same separated layout; Table 2's two runs average 5,507 and 6,565. It is no longer the same workload. `run.sh` has no entry for this case: by default ATOM does not sync per-channel FP8 experts at a tensor parallelism above 1.

### 4.4 Table 4: BF16 training, MXFP8 generation

| Model | Policy | GPUs | Avg gen len | Tok/s/GPU | Step (s) | Runs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,166 | 2,604 | 161.2 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,893 | 144.9 | 2 |
| Qwen3-8B | on-policy | 8 | 3,244 | 5,458† | 157.5 | 0 |
| Qwen3-8B | 1-step off | 8 | 3,244 | 6,249 | 137.7 | 1 |
| Qwen3-32B (B) | on-policy | 16 | 3,209 | 1,802 | 236.1 | 3 |
| Qwen3-32B (B) | 1-step off | 32 | 3,214 | 1,664 | 128.0 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,485 | 156 | 285.2 | 2 |

MXFP8 generation keeps attention, `lm_head` and the MoE router in BF16, as NeMo-RL's MXFP8 recipe does; Qwen3-32B 1-step off also keeps its first 3 and last 12 layers in BF16, Qwen3-235B-A22B its first 3 and last 18. † Gate not passed: none of the four Qwen3-8B on-policy runs passes (single-token outliers from MXFP8's W8A8 numerics); the row is their mean, a performance reference only. Qwen3-30B-A3B 1-step off: 12 training and 4 generation GPUs. Qwen3-32B on-policy: level-B changes, including a tuned MXFP8 GEMM table. Qwen3-235B-A22B: separated layout (48 + 16 GPUs), generation at tensor parallelism 8, where a numerical issue is known (section 5); 2 of its 3 runs passed the gate and are counted. Reference row: Qwen3-235B-A22B on 32 GPUs, separated, generation at tensor parallelism 8, 218 tokens/s/GPU and 409.0 s, an earlier measurement; both of its runs passed.

The Qwen3-30B-A3B rows of Tables 2–4 run slower than BF16 generation partly because they follow NeMo-RL's 30B MXFP8-generation recipes, which leave `force_on_policy_ratio` at its default (off) and compute the old log-probabilities in a separate forward pass, whereas its 30B BF16 recipes turn it on and take them from the training forward. NeMo-RL publishes no 30B recipe for block or per-channel FP8 generation, so AtomRL's FP8-generation rows use the MXFP8 recipes' settings.

![All measured configurations for 8B, 30B and 32B](charts/fig5_all_configs_8b_30b_32b.svg)

## 5. Qwen3-235B-A22B on 64 GPUs

- **Throughput.** The counted colocated BF16 runs (generation at tensor parallelism 4) reach 178.4–179.5 tokens/s/GPU (249.8 s a step), and the separated MXFP8 runs, which generate at tensor parallelism 8, 155.9–156.5 (285.2 s a step). Colocated with BF16 generation, tensor parallelism 8 is about 8% faster, but Table 1 counts tensor parallelism 4 because of the issue below.
- **Generation at tensor parallelism 8.** Now and then it samples a token that the training side finds very unlikely, and the run then fails the gate. The issue is on the generation side and does not depend on the layout: ATOM on its own shows it at tensor parallelism 8 and not at 4. Colocated with BF16 generation, 1 of 5 runs passed at 8 and 2 of 2 at 4. All separated runs generate at 8. On 64 GPUs, 1 of 3 passed with BF16 generation (not in the tables) and 2 of 3 with MXFP8 generation; on 32 GPUs, the two runs behind each reference row passed. A run of a separated case can fail the gate for this reason.
- **32 against 64 GPUs.** With twice the GPUs, the 64-GPU step is 1.66 times faster than the 32-GPU reference (415.7 → 249.8 s; a different layout and earlier code), so per-GPU throughput goes from 215 to 179. The tables count the cases' 64 GPUs; the 32-GPU rows are kept as references.

## 6. How AtomRL gets there (qualitative)

Each change and its measured gain: [performance_journey.en.md](performance_journey.en.md). The main levers:

- **Fewer collectives per layer on 8-GPU nodes.** Qwen3-32B trains at TP1 × DP16 and generates at TP1, with recomputation and host memory making room. Each pair of GPUs in an MI355X node shares one link, so tensor-parallel traffic is costly, and TP1 avoids it. MI355X's large per-GPU memory, together with recomputation and host memory, is what makes TP1 fit, so part of this gain comes from the hardware.
- **Balancing training and generation in 1-step off.** A step takes the slower of generation and training plus the sync, so the GPUs are split along the critical path; for 30B 1-step off, moving from 8 + 8 to 12 training + 4 generation GPUs gave +7.4% on its own.
- **MoE expert placement by measured load.** With the router frozen, expert load is skewed; placing experts by measured load shortens the all-to-all and grouped-GEMM waits without changing what any expert computes.
- **A faster colocated weight sync for 235B.** Receiving each weight bucket once and relaying it along the node's GPUs is what makes colocating 235B on 64 GPUs pay off.
- **Fused kernels and runtime settings**, and the level-B kernel changes of section 3.4.

## Charts

| File | Content |
|---|---|
| [fig5](charts/fig5_all_configs_8b_30b_32b.svg) | Tokens/s/GPU, all four precision setups for 8B, 30B and 32B († = gate not passed) |
| [fig8](charts/fig8_math500_accuracy.png) | MATH-500 accuracy over 200 training steps ([correctness.en.md](correctness.en.md)) |
| [fig9](charts/fig9_llama31_8b_validation.svg) | Llama-3.1-8B-Instruct validation accuracy and response length over 300 steps ([correctness.en.md](correctness.en.md)) |
