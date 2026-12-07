# Correctness: NeMo-RL's gate and actual training

> [中文](correctness.zh.md). Companion to [report.en.md](report.en.md) (the four tables) and [performance_journey.en.md](performance_journey.en.md) (the optimizations). AtomRL (Megatron-LM training, ATOM generation) on AMD Instinct MI355X, running NVIDIA NeMo-RL v0.8's GRPO performance cases.

## 1. Summary

Correctness rests on two kinds of evidence: NeMo-RL's own gate checks every step for agreement between training and generation, and actual training runs show the expected improvement.

- **Actual training, with the expected improvement (§5).** NeMo-RL's own Llama-3.1-8B-Instruct example, trained on AtomRL, raises validation accuracy from 0.418 to 0.529 over its first 300 steps, in line with NeMo-RL's published curve (about 0.37 → 0.53). The tables' Qwen3-8B and Qwen3-30B-A3B configurations, trained for 200 steps at a training learning rate, gain +0.052 to +0.065 in held-out MATH-500 accuracy with BF16, FP8 and MXFP8 generation alike; the precisions differ from one another about as much as two runs of the same configuration do.
- **Agreement on every step: NeMo-RL's own gate (§2, §3).** Metric and pass condition come from NeMo-RL v0.8's performance test suite: over a 10-step run, both the median and the step-10 value of `token_mult_prob_error` must be below 1.1. Every counted run passes, with gate medians of 1.013–1.074 on Qwen3-8B, Qwen3-30B-A3B and Qwen3-32B and 1.060–1.086 on Qwen3-235B-A22B.
- **The same training as NeMo-RL.** Algorithm, samples per step, prompt and response limits, staleness and number formats follow NeMo-RL v0.8's recipes. Every optimization is mathematically equivalent (level A) or marked where its numerical path differs (level B, [performance_journey.en.md](performance_journey.en.md) §3).
- **Cells marked † did not pass the gate (§3).** No run of FP8 training (Table 2) or of Qwen3-8B on-policy with MXFP8 generation (Table 4) passes; these rows give the mean of all runs, marked †, as a performance reference only. Qwen3-235B-A22B with FP8 generation (Tables 2 and 3) is not numerically sound at generation tensor parallelism 8 and reads n/a.

## 2. The metric: NeMo-RL's `token_mult_prob_error`

Over every response token of a step (all 2,048 responses, prompts excluded):

$$
\text{token\_mult\_prob\_error} = \frac{1}{N}\sum_{t}\exp\left(\left|\log p_{\text{train}}(y_t) - \log p_{\text{gen}}(y_t)\right|\right)
$$

- $y_t$ is the token the generation engine sampled, and $\log p_{\text{gen}}(y_t)$ its log-probability in that engine at sampling time, with the engine's own numerics (FP8 or MXFP8 weights, its tensor-parallel split).
- $\log p_{\text{train}}(y_t)$ is the training framework's log-probability of the same token with the same weights.
- $N$ counts the response tokens of the whole step: a token-weighted mean over the step, not a mean of per-response means.

**Source.** NeMo-RL v0.8.0 computes it in its policy loss (`ClippedPGLossFn` in [`nemo_rl/algorithms/loss/loss_functions.py`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/nemo_rl/algorithms/loss/loss_functions.py)): `lp_error = abs(generation_logprobs - prev_logprobs)`, then the mean of `exp(lp_error)` over the valid tokens, normalized by the global token count. Its GRPO guide ([`docs/guides/grpo.md`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/docs/guides/grpo.md#multiplicative-token-probability-error)) calls it the average multiplicative probability error of the sampled tokens, meant "to highlight any obvious sampling errors or discrepancies between the inference backend and training framework": a steep rise past about 1–2% over training usually points to how the weights are updated, and strong spikes to a bug in the inference framework or in the weight refit.

**Which training-side forward.** NeMo-RL takes `prev_logprobs` from a separate forward pass before training or, when a recipe sets `force_on_policy_ratio: true`, from the training forward itself (`prev_logprobs = curr_logprobs.detach()`). Its BF16 recipes set it; its MXFP8-generation recipes do not and run the separate forward. Every row here follows the matching NeMo-RL recipe, so the same pair of quantities is compared.

**AtomRL's implementation** is the same formula, logged per step as `rollout_corr/token_mult_prob_error`: computed in the trainer when there is a separate old-log-prob forward ([`atomrl/trainer/rl_trainer.py`](../../../atomrl/trainer/rl_trainer.py), `_token_mult_prob_error`), and accumulated row by row in the training forward and divided by the step's token count under `force_on_policy_ratio` ([`atomrl/engine/training/megatron_base_engine.py`](../../../atomrl/engine/training/megatron_base_engine.py), `_row_policy_loss`).

**Reading the number.**

- 1.0 means exact agreement. For small differences $\exp|\Delta| \approx 1 + |\Delta|$, so 1.02 means the sampled tokens' probabilities differ by about 2% on average.
- The largest terms dominate the mean. A Qwen3-8B step has about 6.7 million response tokens (Table 1: 2,048 responses × 3,250 tokens on average); one token at $|\Delta| = 20$ adds about 73 to the step's value, one at $|\Delta| = 28$ about 217,000. This is how a single step reaches tens or $10^9$: the generation side gives a token a log-probability near 0 that training puts near −20.

## 3. The gate, and which runs count

**The condition** is the one NeMo-RL's performance test suite asserts after a 10-step run ([`tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh); `grpo-qwen3-32b-4n8g.sh` has the same two lines):

```
median(data["train/token_mult_prob_error"]) < 1.1
data["train/token_mult_prob_error"]["10"] < 1.1
```

The median covers all 10 steps (unlike the throughput window, steps 3–8). The 32B script also asserts a step time below 400 s, a performance check not used here. [`examples/GRPOPerf/metrics.py`](../metrics.py) applies both conditions to an AtomRL trainer log and adds one more: loss and gradient norm finite at every step (`python3 examples/GRPOPerf/metrics.py <trainer.log> --gpus <GPUs>`).

What the two conditions ask: the median ignores a single spiking step and asks whether most steps agree; the last step asks that agreement has not drifted by the end of the run. A passing run can therefore contain one step far above 1.1 (last column below).

**Counting.** Only passing runs count, and a row is the mean of its counted runs. A row without any passing run gives the mean of all its runs, marked † (gate not passed), as a performance reference only.

The counted runs of the four tables; rows marked † have no passing run and list all runs. "Steps ≥ 1.1" counts the 10 steps of each run.

| Table (train / gen) | Case | GPUs | Counted runs | Median per run | Step 10 per run | Steps ≥ 1.1 per run | Largest single step |
|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.022, 1.022 | 1.034, 1.021 | 2, 2 | 609.3 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.022, 1.022 | 1.022, 1.021 | 3, 1 | 10.4 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 | 1.013, 1.013 | 1.014, 1.013 | 0, 1 | 1.168 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 | 1.013, 1.013 | 1.013, 1.013 | 1, 1 | 83,136,000 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.027 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.017 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 | 1.065, 1.066 | 1.067, 1.064 | 3, 2 | 62.8 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy † | 16 | 0 (of 2) | 1.188, 1.077 | 1.417, 1.637 | 7, 4 | 148,821 |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off † | 16 | 0 (of 2) | 1.147, 3.106 | 1.137, 1.146 | 6, 10 | 7,068,460 |
| 2: FP8 / FP8 | Qwen3-8B on-policy † | 8 | 0 (of 2) | 58.0, 6.919 | 65.2, 9.902 | 9, 10 | 59,360 |
| 2: FP8 / FP8 | Qwen3-8B 1-step off † | 8 | 0 (of 2) | 144.5, 2.855 | 2.382, 5.652 | 10, 10 | 10,914 |
| 2: FP8 / FP8 | Qwen3-32B on-policy † | 16 | 0 (of 2) | 1.190, 1.135 | 1.075, 1.089 | 6, 6 | 47.0 |
| 2: FP8 / FP8 | Qwen3-32B 1-step off † | 32 | 0 (of 2) | 1.303, 1.096 | 1.260, 1.130 | 9, 4 | 73.6 |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.037, 1.042 | 1.030, 1.030 | 3, 4 | 4,963 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.033, 1.035 | 1.030, 1.031 | 1, 2 | 7.722 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 | 1.034, 1.074 | 1.034, 1.060 | 4, 4 | 11,809,800,000 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 | 1.033, 1.071, 1.065 | 1.030, 1.029, 1.092 | 1, 5, 2 | 55.2 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 | 1.039, 1.043 | 1.060, 1.094 | 1, 1 | 1.331 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 | 1.038, 1.039 | 1.038, 1.048 | 1, 1 | 73,488 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a (generation numerics not sound) | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.035, 1.034 | 1.031, 1.031 | 0, 2 | 120.5 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.038, 1.034 | 1.038, 1.094 | 2, 2 | 172.3 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy † | 8 | 0 (of 4) | 1.169, 12.3, 1.124, 1.626 | 1.061, 114,749,000, 1.188, 1.923 | 6, 6, 5, 7 | 60,410,900,000 |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 | 1.052 | 1.038 | 3 | 956,929,000,000 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 | 1.047, 1.050, 1.043 | 1.042, 1.041, 1.041 | 4, 3, 3 | 522.0 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 | 1.070, 1.038 | 1.041, 1.040 | 4, 1 | 135.3 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 | 1.086, 1.080 | 1.078, 1.080 | 4, 3 | 1,066,070,000 |

**Cells marked † or n/a, and 235B's generation tensor parallelism.**

- **Qwen3-235B-A22B colocated, generation tensor parallelism** (Table 1): tensor parallelism 4. Tensor parallelism 8 is about 8% faster but has a generation-side numerical issue, so it is not used.
- **Qwen3-235B-A22B with per-token, per-channel FP8 generation** (Tables 2 and 3): at generation tensor parallelism 8, both Table 3 runs had the gate and the gradient norm turn non-finite together at step 5 (Table 2's runs at steps 9 and 6), and the non-finite gradient was applied, which broke the weights. The two rows average 6,036 and 6,795 response tokens against 5,498 with BF16 generation, no longer the same work; they read n/a. A 64-GPU re-measurement at tensor parallelism 4 is pending.
- **Qwen3-8B on-policy with MXFP8 generation** (Table 4): on single tokens, mostly digits, MXFP8 puts a different token at high probability than BF16 training does. Fake-quantizing weights and activations offline reproduces them, so they come from the W8A8 numerics, not from a kernel error. None of the four runs passes; the row is listed and marked †.
- **FP8 training** (Table 2): the training side's numerics change, and no run passes; the rows are listed and marked †.

## 4. Other checks

- **Finite loss and gradient norm** at every step of every counted run (`metrics.py`).
- **Reference KL at step 1.** At step 1 the policy is the reference model, so the KL between them measures only the difference between two forward passes: −2.4e-9, zero within rounding, with the reference and log-prob forwards packing rows in the training order.
- **The same work per step.** 2,048 samples per step, every forward pass NeMo-RL's recipe runs, NeMo-RL's prompt and response limits. AtomRL's average generated length is 0.9–3.7% shorter than NeMo-RL's published value in the nine compared rows (avg gen len columns of Tables 1 and 4).
- **Equivalence of the optimizations.** Level-A changes that touch the computation come with a test showing the result unchanged (bit-identical logits, gradients or exported weights, or a unit test on loss and gradients); the rest change only placement, networking or memory settings. The level-B kernels were checked against the gate and the train-generation mismatch ([performance_journey.en.md](performance_journey.en.md) §3).
- `metrics.py` also prints the train-generation KL, `rollout_corr/k3_kl`, next to the gate.

## 5. Convergence

The gate shows that training and generation agree on every step; whether training learns is checked here in three ways, on runs of 200 to 1,200 steps. NeMo-RL's own example reproduces NeMo-RL's published curve on AtomRL; the tables' configurations learn on held-out problems at a training learning rate; and FP8 and MXFP8 generation learn as BF16 generation does.

### 5.1 NeMo-RL's own example on AtomRL

**Result.** Llama-3.1-8B-Instruct with NeMo-RL's `grpo_math_8B_megatron` recipe tracks NeMo-RL's published validation curve over its first 300 steps: 0.418 → 0.529 by range of steps, against about 0.37 → 0.53 in NeMo-RL's figure. The response length follows the same shape.

| NeMo-RL steps | Evaluations | AtomRL validation accuracy (mean) | NeMo-RL, read off its figure (approx.) | AtomRL validation length, tokens (mean) |
|---|---|---|---|---|
| 10–40 | 4 | 0.418 | 0.37 → 0.44 | 826 |
| 50–100 | 6 | 0.498 | 0.45 → 0.49 | 684 |
| 110–200 | 10 | 0.506 | 0.49 → 0.52 | 717 |
| 210–300 | 10 | 0.529 | 0.52 → 0.53 | 730 |

**Setting.** NeMo-RL v0.8's [`examples/configs/grpo_math_8B_megatron.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/examples/configs/grpo_math_8B_megatron.yaml): Llama-3.1-8B-Instruct; OpenMathInstruct-2 with NeMo-RL's `cot.txt` prompt; 64 prompts × 32 responses per step; sequences up to 4,096 tokens; learning rate 3e-7; reference KL penalty 0.01; validation every 10 steps on the first 256 problems of a 5% held-out split, one sample each. NeMo-RL publishes this curve only as a figure (the BF16 run in [`docs/fp8.md`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/docs/fp8.md#accuracy), "Accuracy"); its values above are read off the figure and are approximate.

**Matching the steps.** NeMo-RL splits each step's 2,048 samples into four optimizer updates of 512 (`train_global_batch_size: 512`). AtomRL makes one update per step, so this run takes 16 prompts × 32 = 512 samples per step for 1,200 steps and validates every 40: the number of updates, the samples per update and the total samples equal NeMo-RL's 300 steps, and NeMo-RL's 13-step learning-rate warm-up (its scheduler advances once per GRPO step) becomes 52 steps. Steps in this section are NeMo-RL's (AtomRL's step / 4). One difference remains: each AtomRL update trains on samples from the current policy, while NeMo-RL's four updates in a step share one generation.

**Reading it.** A single validation point (256 problems, one sample each) varies by about ±0.03, so ranges of steps are compared rather than points. AtomRL's validation length falls from 1,151 tokens at step 10 to 654–792 from step 20 on; NeMo-RL's falls from about 1,050 to about 600 by step 100 and is back near 750 by step 300. The gate's median over all 1,200 AtomRL steps is 1.011. Step times are not compared: the two runs differ in hardware and layout.

**Code.** Llama needed two additions to AtomRL's Megatron training engine, neither of which changes Qwen3: query/key layer norm only when the checkpoint has it (Llama has none), and Llama-3.1's RoPE scaling.

![Llama-3.1-8B-Instruct: AtomRL against NeMo-RL's published curve](charts/fig9_llama31_8b_vs_nemorl.png)

### 5.2 The tables' configurations at a training learning rate

**Result.** Held-out accuracy on MATH-500 rises by +0.052 to +0.065 in 200 steps, in both configurations and with every generation precision.

| Case | Generation | Run | Before training | Step 20 | Step 100 | Step 200 | Mean of steps 160–200 | Gain | Gate median, 200 steps |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B on-policy (Tables 1, 3, 4) | BF16 | 1 | 0.8005 | 0.8400 | 0.8565 | 0.8690 | 0.866 | +0.065 | 1.013 |
| Qwen3-8B on-policy (Tables 1, 3, 4) | BF16 | 2 | 0.8005 | 0.8370 | 0.8550 | 0.8590 | 0.857 | +0.056 | 1.013 |
| Qwen3-8B on-policy (Tables 1, 3, 4) | FP8 | 1 | 0.8065 | 0.8430 | 0.8495 | 0.8665 | 0.859 | +0.052 | 1.035 |
| Qwen3-8B on-policy (Tables 1, 3, 4) | FP8 | 2 | 0.8065 | 0.8455 | 0.8515 | 0.8560 | 0.862 | +0.055 | 1.036 |
| Qwen3-8B on-policy (Tables 1, 3, 4) | MXFP8 | 1 | 0.7980 | 0.8335 | 0.8515 | 0.8630 | 0.860 | +0.062 | 1.469 (fails) |
| Qwen3-8B on-policy (Tables 1, 3, 4) | MXFP8 | 2 | 0.7980 | 0.8360 | 0.8555 | 0.8555 | 0.858 | +0.060 | 2.808 (fails) |
| Qwen3-30B-A3B 1-step off (Tables 1, 4) | BF16 | 1 | 0.8205 | 0.8460 | 0.8675 | 0.8800 | 0.875 | +0.054 | 1.022 |
| Qwen3-30B-A3B 1-step off (Tables 1, 4) | BF16 | 2 | 0.8205 | 0.8475 | 0.8570 | 0.8735 | 0.877 | +0.057 | 1.022 |
| Qwen3-30B-A3B 1-step off (Tables 1, 4) | MXFP8 | 1 | 0.8245 | 0.8480 | 0.8655 | 0.8670 | 0.878 | +0.053 | 1.035 |

**Setting.** The tables' code and recipes for Qwen3-8B on-policy (the path of Tables 1, 3 and 4) and Qwen3-30B-A3B 1-step off (Tables 1 and 4), with one change: learning rate 3e-6 (5 warm-up steps) instead of the performance recipes' 3e-7, at which the policy hardly moves (over 100 steps the training accuracy goes from 0.505 in the first ten steps to 0.478 in the last ten on Qwen3-8B, and from 0.515 to 0.487 on Qwen3-30B-A3B 1-step off). Each run trains for 200 steps and is evaluated every 20 steps on MATH-500 (500 problems, 4 samples each at temperature 1.0, mean accuracy) with its own generation engine and precision. "Before training" is the same pipeline run for one step at learning rate 0. The gain is the mean of the last three evaluations (steps 160–200) minus the value before training, since single evaluations vary by about 0.01. Runs per configuration: Qwen3-8B BF16 2, FP8 2, MXFP8 2; Qwen3-30B-A3B BF16 2, MXFP8 1. The gate median is the median of `token_mult_prob_error` over the 200 steps.

Qwen3-8B with MXFP8 generation does not pass the gate (§3: single-token outliers) and still learns as BF16 generation does (§5.3): the outlier tokens the gate catches do not show in held-out accuracy.

![MATH-500 accuracy over 200 steps](charts/fig8_math500_accuracy.png)

### 5.3 Low-precision generation against BF16

**Result.** On MATH-500, FP8 and MXFP8 generation differ from BF16 generation by −0.0040 to +0.0008, about as much as two runs of the same configuration differ from each other (−0.0035 to +0.0013).

| Model | Comparison | Each pairing of runs | Mean |
|---|---|---|---|
| Qwen3-8B | BF16, two runs of the same configuration | −0.0035 (run 2 − run 1) | −0.0035 |
| Qwen3-8B | FP8, two runs of the same configuration | +0.0013 (run 2 − run 1) | +0.0013 |
| Qwen3-8B | MXFP8, two runs of the same configuration | +0.0007 (run 2 − run 1) | +0.0007 |
| Qwen3-8B | FP8 − BF16 | −0.0040 (FP8 run 1 − BF16 run 1), −0.0005 (FP8 run 1 − BF16 run 2), −0.0027 (FP8 run 2 − BF16 run 1), +0.0008 (FP8 run 2 − BF16 run 2) | −0.0016 |
| Qwen3-8B | MXFP8 − BF16 | −0.0035 (MXFP8 run 1 − BF16 run 1), 0.0000 (MXFP8 run 1 − BF16 run 2), −0.0028 (MXFP8 run 2 − BF16 run 1), +0.0007 (MXFP8 run 2 − BF16 run 2) | −0.0014 |
| Qwen3-30B-A3B | BF16, two runs of the same configuration | −0.0001 (run 2 − run 1) | −0.0001 |
| Qwen3-30B-A3B | MXFP8 − BF16 | −0.0004 (against BF16 run 1), −0.0004 (against BF16 run 2) | −0.0004 |

Two runs evaluated at the same step answer the same 500 problems, so each evaluation gives a paired difference; the table gives the mean over the 10 evaluations (steps 20–200). Single evaluations of two runs of one configuration differ by up to 0.019.
