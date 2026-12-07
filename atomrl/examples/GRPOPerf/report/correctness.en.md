# Correctness: how the runs were checked

> 2026-12-07. [中文](correctness.zh.md). Companion to [report.en.md](report.en.md) (the four tables) and [performance_journey.en.md](performance_journey.en.md) (the optimizations). AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X, running NVIDIA NeMo-RL v0.8's GRPO performance cases.

## 1. Summary

- **Same training as NeMo-RL.** Algorithm, samples per step, prompt and response limits, staleness and number formats are those of NeMo-RL v0.8's recipes. Every optimization is mathematically equivalent (level A) or marked where its numerical path differs (level B, [performance_journey.en.md](performance_journey.en.md) §3). FP8 training (Table 2) changes the training numerics and is reported, not counted.
- **The check is NeMo-RL's own.** We use the metric and the pass condition of NeMo-RL v0.8's performance test suite: `token_mult_prob_error`, whose median over a 10-step run and whose value at step 10 must both be below 1.1. Every run behind a table number passes it, except in the rows marked as having no passing run; the gate medians of the passing runs are 1.013–1.074 on Qwen3-8B, Qwen3-30B-A3B and Qwen3-32B and 1.060–1.086 on Qwen3-235B-A22B.
- **Exceptions, reported as measured.** Qwen3-8B on-policy with MXFP8 generation has no passing run (0 of 4); FP8 training passes in no run; Qwen3-235B-A22B with FP8 generation (Tables 2 and 3) is n/a.
- **The gate checks agreement, not learning.** It compares the training and generation sides' probabilities of the same tokens on every step. Whether these configurations train to the same accuracy, FP8 or MXFP8 generation in particular, has not been measured (§5).

## 2. The metric: NeMo-RL's `token_mult_prob_error`

For every response token of a step (all 2,048 responses, prompts excluded):

$$
\text{token\_mult\_prob\_error} = \frac{1}{N}\sum_{t}\exp\left(\left|\log p_{\text{train}}(y_t) - \log p_{\text{gen}}(y_t)\right|\right)
$$

- $y_t$ is the token the generation engine sampled, and $\log p_{\text{gen}}(y_t)$ its log-probability in the generation engine at sampling time, with that engine's numerics (FP8 or MXFP8 weights, its tensor-parallel split).
- $\log p_{\text{train}}(y_t)$ is the training framework's log-probability of the same token with the same weights.
- $N$ is the number of response tokens in the whole step: a token-weighted mean over the step, not a mean of per-response means.

**Where it comes from.** NeMo-RL v0.8.0 computes it in its policy loss (`ClippedPGLossFn` in [`nemo_rl/algorithms/loss/loss_functions.py`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/nemo_rl/algorithms/loss/loss_functions.py)): `lp_error = abs(generation_logprobs - prev_logprobs)`, then the mean of `exp(lp_error)` over the valid tokens, normalized by the global token count. Its GRPO guide ([`docs/guides/grpo.md`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/docs/guides/grpo.md#multiplicative-token-probability-error)) describes it as the average multiplicative probability error of the sampled tokens, meant "to highlight any obvious sampling errors or discrepancies between the inference backend and training framework": a steep upward trend past about 1–2% usually means a problem with how the weights are updated, and strong spikes can mean a bug in the inference framework or in the weight refit.

**Which training-side log-probability.** NeMo-RL takes `prev_logprobs` from a separate forward pass before training, or, when a recipe sets `force_on_policy_ratio: true`, from the training forward itself (`prev_logprobs = curr_logprobs.detach()`). NeMo-RL's BF16 recipes set it; its MXFP8-generation recipes do not, so they run the separate forward. Every row here follows the corresponding NeMo-RL recipe, so the same pair of quantities is compared.

**AtomRL's implementation** is the same formula, logged per step as `rollout_corr/token_mult_prob_error`: with a separate old-log-prob forward in the trainer ([`atomrl/trainer/rl_trainer.py`](../../../atomrl/trainer/rl_trainer.py), `_token_mult_prob_error`), and with `force_on_policy_ratio` in the training forward, summed per row and divided by the step's token count ([`atomrl/engine/training/megatron_base_engine.py`](../../../atomrl/engine/training/megatron_base_engine.py), `_row_policy_loss`).

**How to read it.**

- 1.0 means the two sides agree exactly. For small differences $\exp|\Delta| \approx 1 + |\Delta|$, so 1.02 means the sampled tokens' probabilities differ by about 2% on average.
- The mean is dominated by its largest terms. A step of Qwen3-8B has about 6.7 million response tokens (2,048 responses of 3,250 tokens on average, Table 1); a single token at $|\Delta| = 20$ adds about 73 to that step's value, one at $|\Delta| = 28$ about 217,000. That is how a single step reaches tens or $10^9$: the generation side gives one token a log-probability near 0 that training puts near −20.

## 3. The gate, and which runs count

**The condition** is the one NeMo-RL's performance test suite asserts after a 10-step run ([`tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh), and the same two lines in `grpo-qwen3-32b-4n8g.sh`):

```
median(data["train/token_mult_prob_error"]) < 1.1
data["train/token_mult_prob_error"]["10"] < 1.1
```

The median is over all 10 steps (the throughput window is steps 3–8, the gate is not). The 32B script also asserts a step time below 400 s, a performance check we do not use. [`examples/GRPOPerf/metrics.py`](../metrics.py) applies both conditions to an AtomRL trainer log and adds one of ours: loss and gradient norm finite at every step (`python3 examples/GRPOPerf/metrics.py <trainer.log> --gpus <GPUs>`).

Our reading of the two conditions: the median ignores a single spiking step and asks whether most steps agree; the last step asks that the agreement has not drifted by the end of the run. So a passing run can have a single step far above 1.1 (last column below), while a configuration that fails is usually high on many steps.

**Counting.** Every row was run at least twice. Only passing runs count, and a row's number is the mean of its passing runs; a run that failed was repeated, up to five runs per row. Rows without a passing run are reported from all runs and marked.

Every started run of the final tables. Values in parentheses are runs that failed the gate and are not counted; "Steps ≥ 1.1" counts the 10 steps of each run. Qwen3-8B on-policy in Table 3 had one more run that hung at start-up and has no values.

| Table (train / gen) | Case | GPUs | Runs passing / started | Median per run | Step 10 per run | Steps ≥ 1.1 per run | Largest single step of a passing run |
|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 1.022, 1.022 | 1.034, 1.021 | 2, 2 | 609.3 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 / 3 | (1.022), 1.022, 1.022 | (2.907), 1.022, 1.021 | (1), 3, 1 | 10.4 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 / 2 | 1.013, 1.013 | 1.014, 1.013 | 0, 1 | 1.168 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 / 2 | 1.013, 1.013 | 1.013, 1.013 | 1, 1 | 83,136,000 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 / 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.027 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.017 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 / 2 | 1.061, 1.060 | 1.062, 1.074 | 2, 2 | 1.814 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 / 2 | 1.065, 1.066 | 1.067, 1.064 | 3, 2 | 62.8 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | 0 / 2 (not held to the gate) | (1.188), (1.077) | (1.417), (1.637) | (7), (4) | — |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 0 / 2 (not held to the gate) | (1.147), (3.106) | (1.137), (1.146) | (6), (10) | — |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | 0 / 2 (not held to the gate) | (58.0), (6.919) | (65.2), (9.902) | (9), (10) | — |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | 0 / 2 (not held to the gate) | (144.5), (2.855) | (2.382), (5.652) | (10), (10) | — |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | 0 / 2 (not held to the gate) | (1.190), (1.135) | (1.075), (1.089) | (6), (6) | — |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | 0 / 2 (not held to the gate) | (1.303), (1.096) | (1.260), (1.130) | (9), (4) | — |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 3 | (1.033), 1.037, 1.042 | (20.6), 1.030, 1.030 | (3), 3, 4 | 4,963 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 4 | 1.033, (1.293), (1.033), 1.035 | 1.030, (1.030), (22,766), 1.031 | 1, (5), (3), 2 | 7.722 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 / 4 | (1.030), 1.034, 1.074 | (1.439), 1.034, 1.060 | (1), 4, 4 | 11,809,800,000 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 / 3 | 1.033, 1.071, 1.065 | 1.030, 1.029, 1.092 | 1, 5, 2 | 55.2 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 / 3 | (1.038), 1.039, 1.043 | (3.597), 1.060, 1.094 | (3), 1, 1 | 1.331 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1.038, 1.039 | 1.038, 1.048 | 1, 1 | 73,488 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 1.035, 1.034 | 1.031, 1.031 | 0, 2 | 120.5 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 2 | 1.038, 1.034 | 1.038, 1.094 | 2, 2 | 172.3 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | 0 / 4 | (1.169), (12.3), (1.124), (1.626) | (1.061), (114,749,000), (1.188), (1.923) | (6), (6), (5), (7) | — |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 / 3 | (2.718), 1.052, (1.384) | (2.839), 1.038, (1.256) | (6), 3, (6) | 956,929,000,000 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 / 3 | 1.047, 1.050, 1.043 | 1.042, 1.041, 1.041 | 4, 3, 3 | 522.0 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 / 3 | 1.070, (1.037), 1.038 | 1.041, (1.172), 1.040 | 4, (4), 1 | 135.3 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy (reference) | 32 | 2 / 2 | 1.079, 1.080 | 1.078, 1.083 | 4, 4 | 140,422 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 / 3 | (1.098), 1.086, 1.080 | (4.237), 1.078, 1.080 | (5), 4, 3 | 1,066,070,000 |

**The cases behind the exceptions.**

- **Qwen3-235B-A22B colocated, generation at tensor parallelism 8.** 1 of 5 runs passed, and in the four completed colocated runs 21 of 40 steps were at or above 1.1: the failures were on the median, not on single spikes. Standalone generation on one node reproduces the outliers at tensor parallelism 8 and not at 4; it is a generation-side numerical issue under investigation. Tensor parallelism 4 reduces it rather than removing it: rarer generation-side outlier tokens remain, below what fails the gate. Table 1 therefore runs generation at tensor parallelism 4 (2 of 2 pass); tensor parallelism 8 is about 8% faster and is not counted.
- **Qwen3-235B-A22B with per-token, per-channel FP8 generation** (Tables 2 and 3). In the Table 3 run the gate and the gradient norm became non-finite together at step 5 and the non-finite gradient was applied, which broke the weights. The two rows' average response lengths, 6,036 and 6,795 tokens against 5,498 with BF16 generation, show that they no longer did the same work; their throughput is not usable and the cells read n/a.
- **Qwen3-8B on-policy with MXFP8 generation.** Single tokens, mostly digits, where MXFP8 puts a different token at high probability than BF16 training does; an offline check with fake-quantized weights and activations reproduces them, so they come from the W8A8 numerics, not from a kernel error.
- **FP8 training** (Table 2): the training side's numerics change, and no run passes.

## 4. Other checks

- **Finite loss and gradient norm** at every step of every counted run (`metrics.py`).
- **Reference KL at step 1.** At step 1 the policy is the reference model, so the KL between them measures only the difference between the two forward passes: −2.4e-9, zero within rounding, once the reference and log-prob forwards pack rows in the training order.
- **Same work per step.** 2,048 samples per step, every forward pass NeMo-RL's recipe runs, NeMo-RL's prompt and response limits. Our average generated length is 0.9–3.7% shorter than NeMo-RL's published value in all nine compared rows (Tables 1 and 4, avg gen len columns).
- **Equivalence of the optimizations.** The level-A changes that touch the computation come with a test that the result is unchanged (bit-identical logits, gradients or exported weights, or a unit test on loss and gradients); the others change only placement, networking or memory settings. The level-B kernels were checked against the gate and the train-generation mismatch ([performance_journey.en.md](performance_journey.en.md) §3).
- `rollout_corr/k3_kl`, the train-generation KL, is printed next to the gate by `metrics.py`.

## 5. What this does not show

- **Convergence is not shown.** The gate checks, on 10-step runs, that training and generation agree on every step, and the optimizations are equivalent where they touch the computation. Neither shows that training with these configurations reaches the same accuracy, or that FP8 or MXFP8 generation trains as BF16 generation does. That needs runs at a training learning rate, long enough for the reward to plateau, with held-out evaluation and repeated reference runs; they have not been run. NeMo-RL's performance recipes (learning rate 3e-7) are made for throughput measurement and barely move the policy in a hundred steps, so they cannot answer it.
- Our learning curves have not been compared with NeMo-RL's on the same setting.
- The gate is applied to 10-step runs, as in NeMo-RL's suite.
