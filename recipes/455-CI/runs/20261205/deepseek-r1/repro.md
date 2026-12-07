# DeepSeek R1: c4 decode about 2% slower than on 2026-11-28, from the shared-expert unfusing of ROCm/ATOM#2616 (455-CI 2026-12-05)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261205` (digest `sha256:fe8e84f5c6919227a64b24c94e0bd0a685516e90546777fa1ad4f73543e4a36e`), ROCm 10.2
- ATOM `main@533f817ed`, aiter `main@e161aeea8`; previous session: 2026-11-28, ATOM `380aeb8a0`, aiter `9da592818`
- Machine: e15-06, 4 x MI455X; weights: `Deepseek-S3_sq_a05_v2_mlperf6_1` (a copy: e15-06's `/data` disk was replaced on 2026-12-01; all 84 files have the same sizes as e15-07's copy)

## Steps
1. Start the test container with the ROCm 10.2 base's venv on `PATH` (as in [../../20261128/deepseek-v4-pro/repro.md](../../20261128/deepseek-v4-pro/repro.md)).
2. Start the server with the 455-CI recipe's R1 command, as run: [server_cmd.sh](server_cmd.sh).
3. Run the MLPerf Endpoint bench at concurrency 4 and 64: [bench_cmd.sh](bench_cmd.sh).

## Expected vs actual
- The CI run reported c4 7.83 (−19.6%) and c64 85.83 (−6.3%) tok/s/GPU vs 2026-11-28 (9.74, 91.62).
- Most of that is how the client counts tokens (below). Counting every generated token, this image is slower at c4 only: decode about 2.3% per token, from ROCm/ATOM#2616. c64 does not change.
- This is the cost of a correctness fix, not a regression to undo: see "Cause".

## What the reported numbers count
The MLPerf Endpoints client counts output tokens by rendering each output through the model's chat template. R1's template drops `reasoning_content`, so the reported OSL, TPOT and tok/s count only the answer tokens. The reasoning is 55-73% of R1's generated tokens, and at temperature 1.0 the answer share changes from run to run, so one c4 run's reported tok/s can move by about ±25%. The prompts are the same in every run (fixed seeds; 1187 of 1187 shared prompts identical between two runs), only the sampled outputs differ. DeepSeek-V4.1-Flash and Kimi-K3 are not affected: their templates keep the reasoning.

## What we checked
All runs on e15-06 with the same server and bench commands. tok/s/GPU (E2E interactivity, tok/s/user; samples completed):

| Image | c4 | c64 |
|---|---|---|
| 2026-12-05 (CI run) | 7.83 (13.25; 154) | 85.83 (7.45; 1258) |
| 2026-12-05, rerun | 8.45 (14.00; 148) | 89.55 (7.98; 1226) |
| 2026-12-05, rerun | 12.47 (20.38; 137) | 86.38 (—; 1213) |
| 2026-11-28 (its CI run) | 9.74 (16.25; 154) | 91.62 (8.10; 1209) |
| 2026-11-28, rerun today | 11.85 (19.05; 150) | 98.74 (8.72; 1235) |
| 2026-11-28, rerun today | — | 88.80 (—; 1201) |
| 2026-11-28 with aiter at `e161aeea8` | 9.08 (14.93; 151) | — |
| the same, rerun | 12.14 (20.24; 154) | — |

The tok/s, OSL and TPOT above are the client's (answer tokens only). Recounted from each run's `events.jsonl` over all generated tokens (reasoning + answer, R1 tokenizer):

| Image | c4 tok/s/GPU | c4 TPOT p50, ms | c64 tok/s/GPU | c64 TPOT p50, ms |
|---|---|---|---|---|
| 2026-12-05 (CI, 2 reruns) | 29.7 / 30.2 / 29.7 | 20.0 / 20.0 / 20.1 | 278.5 / 281.4 / – | 41.8 / 40.3 / – |
| 2026-11-28 (CI, rerun) | 32.4 / 31.4 | 19.4 / 19.5 | 280.2 / 286.6 | 41.4 / 39.4 |
| 2026-11-28 with aiter `e161aeea8` (2 runs) | 30.2 / 31.4 | 19.5 / 19.5 | – | – |

## Fixed-load decode A/B (2026-12-07, e15-06)
The recipe's server, then `atom.benchmarks.benchmark_serving` with random ISL 32768 / OSL 1024, `--ignore-eos`, concurrency 4, 8 prompts, seed 0, twice on one server:

| Image | ITL median, ms | ITL p99, ms |
|---|---|---|
| 2026-12-05 (runs a / b) | 19.76 / 19.72 | 20.14 / 20.04 |
| 2026-11-28 (runs a / b) | 19.30 / 19.30 | 19.69 / 19.70 |

0.45 ms (2.3%) a token. TPOT is not used here: the second wave's 32K prefills interrupt decode, so it moves between runs (19.3 vs 21.9 ms on one image).

## Trace (2026-12-07, e15-06)
One profiled run per image (ISL 32768 / OSL 256, concurrency 4). On this image the server needs `ROCPROFILER_REGISTER_FORCE_LOAD=0`, or the trace has CPU events only. Per decode step, ranks 0 and 1:
- median step 20.89 → 21.58 ms; kernels 1565 → 1852 (about +5 a MoE layer); GPU kernel time +0.81 / +0.84 ms.
- MegaMoE: 65 experts (64 routed + the shared one) → 64; MoRI dispatch top-k 9 → 8. Its GEMMs take about the same time; `_remap_kernel` is gone (−110 µs).
- The shared expert now runs on its own: its gate_up GEMM (+245 µs a step), down GEMM (+221 µs), two FP4 quantizations (+224 µs), SiLU (+130 µs) and a bf16 add into the routed output (+189 µs).
- Everything else (MLA decode, attention GEMMs, RMSNorm) is within ±1%.

## Cause
ROCm/ATOM#2616 (merged 2026-12-04) keeps the shared expert out of MegaMoE on MoRI's dispatch, because that dispatch gives wrong output for a fused (`LOCAL_REPLICA`) shared expert (ROCm/aiter#8734, open). R1 is affected by #8734 too: in its thread, R1 with the same layout (TP4 + DP attention + EP4, MoRI, fp4 wire) scores 79.40 fused and 80.47 / 80.33 unfused on a 4388-prompt reasoning set. GSM8K is too coarse to show it (0.956 fused on 2026-11-28, 0.9545 unfused here). So this image's numbers are the correct baseline. The 2.3% comes back when #8734 is fixed and ATOM's `mori_v2_prepare_finalize.accepts_local_replica_shared_expert()` allows the fusion again.

Other checks: R1's tuned tables did not change between the images; Triton (3.9.0 `24d5394c`) and torch (2.14.0) are the same; aiter `9da592818..e161aeea8` alone keeps the 11-28 TPOT (the 11-28 image with the new aiter, above). The 12-05 ATOM cannot run with the 11-28 aiter (it imports `aiter.spec_verify_pick`, ROCm/aiter#8708). Tracked in wuhuikx/LLM-Booster#910.
