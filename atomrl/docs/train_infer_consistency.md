# Train-inference consistency

With `ATOMRL_CONSISTENT=1` the trainer computes, for every sampled token, the same
logprob that the ATOM rollout recorded for it, bit for bit. The mismatch between
the two sides is then exactly zero instead of the usual `1e-2`-scale noise, so
importance-sampling or rollout-correction terms (see [rollout_corr.md](rollout_corr.md))
have nothing left to correct; the runs below use no rollout IS.

| | |
|---|---|
| Models | Qwen3-8B (dense), Qwen3-30B-A3B (MoE) |
| Precisions | ATOM BF16 rollout with BF16 trainer; ATOM `per_block_fp8` rollout with FP8 (`blockwise2d`) trainer |
| Hardware | 8× AMD Instinct MI350X (gfx950), ATOM TP1 rollout, FSDP2 trainer; server and software in [Measured environment](#measured-environment) |
| Switch | `ATOMRL_CONSISTENT=1` in [`examples/DAPO/run_dapo.sh`](../examples/DAPO/run_dapo.sh) |
| Reproduce | [`examples/DAPO/repro_consistency.sh`](../examples/DAPO/repro_consistency.sh) |

## Why logprobs differ by default

Rollout and training compute the same network with different kernels and different
batch shapes. A decode step runs one query row per sequence against a paged KV cache,
the training forward runs whole packed sequences, and many GPU kernels
(split-K GEMMs with atomics, MoE dispatch, attention reductions) give a row a result
that depends on how many other rows are in the call. The per-token difference is small
(`mismatch/abs_diff` around `0.01` on Qwen3-8B), but it is never zero and it has heavy
tails (`mismatch/k3_kl` spikes). Even full-sequence causal varlen attention and a q_len=1 call
disagree on some prompt lengths (0.06 to 0.18 on the first response token of a 354-token prompt).
For MoE models a router that picks a different expert for one token shifts that token's
logprob as a whole.

## What the switch does

Rollout and trainer are made to run the same arithmetic for each token, independent of
batch size, sequence packing or position in the batch.

| Part | Rollout (ATOM) | Trainer |
|---|---|---|
| Attention | Prefill and decode run aiter RoPE and the q_len=1 arithmetic of `flash_attn_varlen_func`, with split-KV blocks of `ATOMRL_ALIGN_SPLIT_KEYS` keys (1024 BF16, 512 FP8). Decode keeps each layer's K/V in a pool of per-sequence slots and attends every sequence in one launch; with `ATOMRL_ALIGN_STATIC_DECODE=1` it uses fixed index buffers so a CUDA graph can capture it. | The packed forward calls the same chunked kernel (`chunked_causal_attention`). Its backward differentiates standard causal varlen attention; see [Limits](#limits). |
| BF16 linear layers | `ATOMRL_ALIGN_GEMM=rowinv`: a Triton GEMM whose result for a row does not depend on M, plus a q/k RMSNorm that reads the qkv views in place (`ATOMRL_ALIGN_QK_NORM=1`). Where the aiter tuned table is still used, `stable_mm` pads M onto a row that does not reduce through split-K atomics. | The same kernels through `qwen3_atom.py` (`enable_atom_forward`). |
| FP8 linear layers | CK blockscale bpreshuffle kernels from one tuned table ([`qwen3_fp8_blockscale_bpreshuffle_gemm_gfx950.csv`](../atomrl/lumen/ops/configs/qwen3_fp8_blockscale_bpreshuffle_gemm_gfx950.csv)), `ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=1`, `ATOM_USE_TRITON_GEMM=0`. | The same table and kernels; weights are quantized to ATOM's 128x128 layout byte for byte. |
| RMSNorm, RoPE, activation | aiter `rmsnorm2d_fwd` (with the residual add fused as ATOM does), cached neox RoPE, `silu_and_mul`. | Same aiter calls. |
| MoE router | `router_gemm` for the gate logits (`ATOMRL_BI_ROUTER_GEMM=1`, router kept BF16 with `ATOMRL_FP32_MOE_ROUTER=0`), then one Triton `fused_route` for top-k, softmax weights and renormalization; ties go to the lower expert id. | Same two kernels. |
| MoE experts | Batch-invariant experts: every (token, slot) is computed as its own row and the slot outputs are summed in fp32 in a fixed order (BF16: `atomrl.moe.batch_invariant_experts`; FP8: per_1x128 `fused_moe`, `batch_invariant_fp8_experts`). | Same kernels in forward. Backward uses the transformers grouped-mm reference (BF16). |
| Scoring | Sampled-token logprob is `log_softmax` of float32 logits, with the padded vocabulary tail set to `-inf`. | Same, over the chunked float32 path instead of the fused cross-entropy; the mask size comes from `ATOMRL_TRAIN_VOCAB_MASK`. |
| Scheduler | Freed and preempted requests release their pool slots. | n/a |

`run_dapo.sh` exports all of these when `ATOMRL_CONSISTENT=1`, derives
`ATOMRL_TRAIN_VOCAB_MASK` from the tokenizer, and installs
`engine/alignment/startup/sitecustomize.py` in the ATOM actor and every `EngineCore` it
spawns, so the rollout side is patched only for consistency runs. Code:

- `atomrl/engine/alignment/`: `decode_align.py` (attention, slot pool, hook registration, scheduler),
  `logprobs.py` (installs the scorer and applies FP32 `log_softmax` across vocabulary shards),
  `qlen1_kernels.py` (Triton kernels), `align_moe.py` (MoE gates and experts on the rollout side)
- `atomrl/lumen/models/qwen3/qwen3_atom.py`: the trainer forward
- `atomrl/engine/training/packing.py`: packed attention and the float32 scoring path
- `atomrl/moe/batch_invariant_experts.py`, `atomrl/moe/batch_invariant_fp8_experts.py`

### Requirements

- `MODE=atombf16`, or `MODE=atomfp8` with `TRAIN_FP8=1` (`run_dapo.sh` exits otherwise).
  FP8 training needs `LUMEN_FP8_SCALING=blockwise2d`, which `run_dapo.sh` sets.
- A Qwen3 or Qwen3-MoE model with bias-free projections, default RoPE, no attention
  dropout, and no sink or sliding-window attention.
- Rollout routing replay (R3) off: consistency comes from both sides computing the
  same routing, not from replaying it.
- `ATOM_FORCE_ATTN_TRITON=1` (set by the DAPO examples). The ATOM asm paged-decode kernel
  returns a wrong value when the context fills exactly 16 pages with a partial last page;
  it shows up only in `mismatch/chi2_token`.
- On a MoE model `ATOMRL_FP32_MOE_ROUTER` must stay `0`.
- The aiter and ATOM of the `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119` image.
  Other versions, GEMM tables, models or dtypes need to be re-measured.

## Reproduce

```bash
# once: model and data for the examples you will run (8B = examples 4 and 5, 30B = 9)
bash examples/run.sh prepare 5 9

# Qwen3-8B BF16, 1 prompt x 8 responses, 20 steps, baseline then consistent, then the verdict
bash examples/DAPO/repro_consistency.sh

# Qwen3-30B-A3B FP8, 8 prompts x 16 responses, 100 steps
bash examples/DAPO/repro_consistency.sh --model 30b --precision fp8 --shape p8g16 --steps 100

# see the launcher commands without running anything
bash examples/DAPO/repro_consistency.sh --dry-run
```

The script runs the same example twice through `examples/run.sh`, with the same seed (1234), steps,
batch shape and sampling settings (no dynamic sampling, no group filtering, rollout IS off),
differing only in `ATOMRL_CONSISTENT`. It then runs
[`tools/summarize_consistency.py`](../examples/DAPO/tools/summarize_consistency.py) on the two training logs.
Run `repro_consistency.sh --help` for all options. The arms run one after the other and use all
8 GPUs of the host. Output goes to `output/consistency/<timestamp>/`.

It **passes** (exit 0) when the consistent arm logged every step and `mismatch/abs_diff`,
`mismatch/k3_kl`, `mismatch/chi2_token`, `mismatch/chi2_seq` and `mismatch/frac_abs_gt_0.1`
are exactly 0 on every one of them. A missing metric or a NaN is a failure. Example verdict:

```
[consistent] steps logged: 20, steps with a non-zero mismatch: 0
  mismatch/abs_diff            mean 0.000e+00
  ...
[baseline] steps logged: 20, steps with a non-zero mismatch: 20
  mismatch/abs_diff            mean 1.5e-02
  ...
PASS: consistent arm: all 20 steps are exactly 0
```

The baseline arm is expected to be non-zero on every step; the script says so if it is not
(usually a sign that it ran with the switch on). To rerun a verdict on existing logs:
`python3 examples/DAPO/tools/summarize_consistency.py --cons CONS.log --base BASE.log --seqs 8`.

To start a single arm by hand: `ATOMRL_CONSISTENT=1 MODE=atombf16 bash examples/DAPO/run_dapo.sh`
(see [examples/DAPO/README.md](../examples/DAPO/README.md) for the variables).

## Metrics

All are logged per step on the response tokens. The difference is trainer logprob minus
rollout logprob, compared in float32 `log_softmax`.

| Metric | Meaning |
|---|---|
| `mismatch/abs_diff` | mean of `abs(diff)`; 0 means every token's difference is 0 |
| `mismatch/k3_kl` | mean of `exp(diff) - diff - 1`; amplifies positive outliers exponentially |
| `mismatch/frac_abs_gt_0.1` | fraction of tokens with `abs(diff) > 0.1` |
| `mismatch/chi2_token`, `mismatch/chi2_seq` | token-level and sequence-level chi-square divergence |

Throughput is tok/GPU/s = sequences per step x mean response length / rollout time / 8 GPUs, averaged over steps.
Shapes are written prompts x responses per prompt: 1x8 is 8 sequences per step, 8x16 is 128, 8x32 is 256.
`mismatch/abs_max` and the count of differing tokens are not logged by atomrl.

## Results

How to read these tables:

- Every consistent run below, 100 steps each, has `mismatch/abs_diff` and `mismatch/k3_kl` exactly 0 on every
  step (for Qwen3-30B-A3B also `chi2_token`, `chi2_seq` and `frac_abs_gt_0.1`). Every baseline run is non-zero on
  every step. This is the result the feature is for, and it does not depend on the speed comparison.
- Speed is one run per cell with different sampled trajectories (so different response lengths).
  Differences of about 5% are within run-to-run variation and should not be read as a speed difference.
- The 100-step runs were made on earlier revisions of this branch, before it was squashed into its final commit,
  on the image above with aiter `2037a77`. They have **not** been re-measured on the final commit.
  Qwen3-30B-A3B runs: 2026-11-29 and 11-30. Qwen3-8B runs: 2026-11-27 to 11-29.
- The one run on the final code is the 20-step 8B BF16 check in the Qwen3-8B section below (2026-12-08).
  The server and software versions of every run are in [Measured environment](#measured-environment).

### Qwen3-30B-A3B, 100 steps

Max response 4096 (6144 total), seed 1234, `kl_coeff=0`. The baseline is `ATOMRL_CONSISTENT=0` with the
`run_dapo.sh` defaults (aiter built-in GEMM tables, CUDA graph level 3). The consistent arm captures a full decode
graph as well. Rollout throughput in tok/GPU/s; times are means over the 100 steps in s/step.

BF16 (`MODE=atombf16`):

| Shape | Baseline abs_diff (mean) | Baseline tokens with abs_diff > 0.1 | Baseline / consistent throughput | Baseline / consistent old-logprob + actor-update | Baseline / consistent step time |
|---|---|---|---|---|---|
| 1x8 | 0.0184 | 6.1% | 99.6 / 92.7 | 2.04 / 1.76 | 15.58 / 16.84 |
| 8x16 | 0.0126 | 4.1% | 536.9 / 540.1 | 8.68 / 7.29 | 40.88 / 39.54 |
| 8x32 | 0.0122 | 4.0% | 915.4 / 890.6 | 16.09 / 13.20 | 52.64 / 49.91 |

FP8 (`MODE=atomfp8 TRAIN_FP8=1`, rollout `per_block_fp8`):

| Shape | Baseline abs_diff (mean) | Baseline tokens with abs_diff > 0.1 | Baseline / consistent throughput | Baseline / consistent old-logprob + actor-update | Baseline / consistent step time |
|---|---|---|---|---|---|
| 1x8 | 0.0261 | 8.8% | 91.8 / 87.8 | 2.25 / 1.65 | 17.74 / 19.37 |
| 8x16 | 0.0188 | 6.3% | 547.8 / 517.6 | 9.08 / 6.86 | 41.06 / 39.80 |
| 8x32 | 0.0177 | 5.9% | 962.8 / 919.4 | 16.68 / 12.68 | 51.47 / 49.06 |

Rollout throughput is within 7% of the baseline for BF16 (-6.9%, +0.6%, -2.7%) and 4% to 6% lower for FP8.
The training-side recompute and update are 14% to 18% faster (BF16) and 24% to 27% faster (FP8) with the switch
on, possibly because the trainer's MoE experts are replaced by the ATOM kernels; this was not broken down.
The 1x8 step time is the noisiest (one prompt per step, and the consistent runs happened to sample longer responses).

### Qwen3-8B

Baselines with and without extra ATOM tuning differ, so each row says which it is. "Same day" means the two arms
ran back to back on one revision; "cross day" means the baseline is from an earlier day or revision, so the
throughput ratio is only indicative.

| Precision | Shape | Pairing | Baseline abs_diff (mean) | Baseline / consistent throughput (tok/GPU/s) | Baseline / consistent step time (s) |
|---|---|---|---|---|---|
| BF16 | 1x8, run 1 | same day | 1.46e-2 | 75.9 / 89.9 | 16.28 / 14.44 |
| BF16 | 1x8, run 2 | same day | 1.58e-2 | 72.2 / 92.9 | 18.63 / 13.81 |
| BF16 | 8x16 | cross day | 1.13e-2 | 417.2 / 452.5 | 45.77 / 45.25 |
| BF16 | 8x32 | cross day | 1.10e-2 | 744.1 / 801.4 | 55.24 / 53.05 |
| FP8 | 1x8 | same day | 3.07e-2 | 72.4 / 78.7 | 16.62 / 15.93 |
| FP8 | 8x16 | same day | 1.98e-2 | 366.2 / 405.4 | 54.74 / 48.37 |
| FP8 | 8x32 | same day | 1.95e-2 | 655.6 / 732.3 | 66.79 / 57.36 |

- Verified on 2026-12-08 (`repro_consistency.sh --model 8b --precision bf16 --shape p1g8 --steps 20`,
  the branch as it stood that day, both arms through `run_dapo.sh`): the consistent arm has all five mismatch
  metrics exactly 0 on all 20 steps; the baseline is non-zero on all 20 (`abs_diff` mean 1.67e-2). Timing excludes the
  first step, which took 233 s in the consistent arm (CUDA graph capture) against 54 s in the baseline. Over the other 19 steps:
  rollout 71.5 vs 74.8 tok/GPU/s (baseline / consistent, +4.6%), step 17.2 vs 16.0 s (-7%). This is one 20-step
  run at 1x8, the noisiest shape, so it does not establish a speed difference on its own.
- The BF16 1x8 rows use the `run_dapo.sh` defaults for the baseline, which is what `repro_consistency.sh` runs.
  The other rows ran the baseline with ATOM's fused q/k-norm + RoPE + cache-update kernel enabled
  (`ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1`, the consistent arm cannot use it): to reproduce those
  baselines pass `--base-env ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1`.
- The FP8 rows and the BF16 8x16 and 8x32 baselines were run on 2026-11-27 and 11-28; the BF16 consistent
  runs at 8x16 and 8x32 and the BF16 1x8 pairs are from 2026-11-29, which is why those two 8x16 and 8x32 rows are
  cross-day. An earlier BF16 consistent implementation, before the row-invariant GEMM, was about 2x slower than the
  baseline and is not shown.

A same-day, interleaved 30-step check at 8x16 (2026-12-01, baseline = `run_dapo.sh` defaults, steps 2 to 30,
rollout time per token of the longest response in the step, median) points the same way:

| Precision | Baseline ms/token | Consistent ms/token | Consistent mismatch |
|---|---|---|---|
| BF16, two repeats | 6.36, 6.37 | 5.58, 5.57 | 0 on every step |
| FP8, one run | 7.05 | 5.94 | 0 on every step |

The cause of the consistent arm being faster on Qwen3-8B was not established. The most likely candidate is the
CUDA graph level (baseline 3, consistent 0 with a full decode graph), which has not been tested separately.

### Reward

The two arms sample different trajectories once their logprobs agree, so reward curves do not coincide.
In the Qwen3-30B-A3B runs reward rises over the 100 steps in both arms. For BF16 the mean reward of
steps 1 to 20 and 81 to 100 is -0.863 to -0.475 (baseline) and -0.838 to -0.338 (consistent) at 1x8,
-0.719 to -0.155 and -0.735 to -0.180 at 8x16, -0.733 to -0.164 and -0.713 to -0.165 at 8x32.
With one run per arm this only shows that training does not degrade.

## Measured environment

All runs used one server and one container image.

| | |
|---|---|
| Server | Supermicro AS-8126GS-TNMR (board H14DSG-OD) |
| GPUs | 8× AMD Instinct MI350X (gfx950) |
| CPU | 2× AMD EPYC 9575F, 64 cores and 128 threads each (256 threads) |
| Host memory | 3 TB |
| Host software | Ubuntu 24.04, kernel 6.8.0-38, amdgpu driver 6.16.13 |
| Container image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119` (image ID `edd3b7a9deee`) |
| ROCm | 7.2.3 (PyTorch built against HIP 7.2.53211) |
| Python | 3.12.13 |
| PyTorch | 2.10.0+git8514f05 |
| Transformers | 5.12.0 |
| Triton | 3.8.0+amd.rocm7.2.0.git7cb7b059 |
| AITER | `2037a77` (`amd-aiter` 0.1.30.dev252) |

The versions are those inside the image, read with `importlib.metadata` and `torch.version.hip`.
AtomRL and Lumen are one tree here (`atomrl/lumen`). This branch is rebased as review
comments land, which rewrites its commits, so a hash written here would not survive
the merge. The runs are identified by the date they ran and by what the branch
contained then.

| Runs | Code that ran |
|---|---|
| 20-step Qwen3-8B BF16 check, 2026-12-08 | This branch as it stood on 2026-12-08: the Qwen3-8B and Qwen3-30B-A3B consistency work plus the review fixes made up to that day. The AITER import pinning, the fused cross-entropy log-prob path and the 30B release-image launch changes came after that run. |
| 100-step Qwen3-8B and Qwen3-30B-A3B runs, 2026-11-27 to 11-30 | An earlier revision of this branch, from before it was squashed. That revision was not recorded. |

## Limits

- **Forward logprobs only.** Bit-for-bit agreement covers the logprob of each sampled token. Gradients
  are not claimed to be bit-reproducible: they sum over the micro-batch, and the attention backward and
  the MoE expert backward are not replays of the forward kernels. A mismatch of 0 does not mean the
  actor update is the exact gradient of the rollout's forward.
- **Attention beyond `ATOMRL_ALIGN_SPLIT_KEYS`.** For sequences longer than that, the forward merges
  split-KV blocks as ATOM decode does; the backward differentiates ordinary causal attention
  (a warning is logged once). The trainer's attention backward reruns the forward to get the softmax statistics:
  forward plus backward cost about 1.1x (8 x 512 tokens) to 1.9x (2 x 8192) of plain `flash_attn_varlen_func`
  on gfx950.
- **Scope.** Qwen3 and Qwen3-MoE, the two precision pairs above, gfx950, TP1 rollout, response length up to 4096 (30B) and
  7168 (8B) in the measurements. Other shapes, GEMM tables, models or kernel versions need a new run.
- **FP8 backward shapes.** The 30B FP8 GEMM table only has the forward shapes. The backward (DGrad) shapes use the aiter defaults
  and have not been checked for row invariance; they do not affect forward logprobs.
- **Speed.** The baseline is the stock ATOM configuration, so the comparison is "default ATOM against the
  consistency implementation", not the same kernels with and without a flag. One run per cell, see above.

## Tests

- `tests/unit/test_rowinv_tile_table.py`: tile table of the row-invariant GEMM (no GPU)
- `tests/unit/test_aligned_logprobs.py`: installs the scoring hook on ATOM and checks `gather_token_logprobs` against FP32 `log_softmax` on CPU
- `tests/integration/test_train_infer_consistency.py`: patch wiring, `stable_mm`, scoring, FP8 weight quantization against ATOM
- `tests/integration/test_decode_kernels_gpu.py`, `test_moe_consistency.py`: decode kernels and MoE on GPU
- `tests/unit/test_consistency_repro.py`: the summarizer and `repro_consistency.sh` argument handling (CPU)
- End to end: `repro_consistency.sh`
