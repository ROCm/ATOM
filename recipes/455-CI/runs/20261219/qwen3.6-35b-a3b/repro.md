# Qwen3.6-35B-A3B: Endpoint c64 −4.1% vs 2026-12-12 does not reproduce at fixed load (455-CI 2026-12-19)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219` (ATOM `main@09f0f52cc`, aiter `main@1c7856f86`, FlyDSL 0.6.0); compared with `gfx1250-atom-ci455-20261216` (ATOM `cb55b491b`, aiter `a99c3807c`, FlyDSL 0.5.5), the newest image before it. The 2026-12-12 CI number came from the 20261212 image.
- Machine: e15-07 (4 GPUs, TP4 + DP attention + MTP 3), weights `Qwen3.6-35B-A3B-BF16-MXFP4` at the recipe path.

## Steps
1. The CI run: recipe server (`server_cmd.sh` in this directory's parent) and MLPerf Endpoint bench, c4 and c64.
2. Fixed-load A/B (guide §3.7): the same server command (`ab_8k1k/server_cmd.sh`, identical to the CI run's) on each image, the recipe's 8K/1K bench (`ab_8k1k/bench_cmd.sh`: random prompts, input 8192 × 0.8–1.0, output 1024, `--ignore-eos`, 10 × concurrency prompts), c4 and c64. Two rounds in the order 20261216, 20261219, 20261219, 20261216 (`ab_8k1k/ab_qwen36_1219.sh`, `ab_8k1k/ab2_qwen36_1219.sh`); results in `ab_8k1k/img<image>_r<round>/c<N>/result.json`. Both images served the same prompts and output lengths (c4: 294,350 in / 37,224 out tokens; c64: 4,740,472 / 589,993).

## Expected vs actual (CI, MLPerf Endpoint)
| c64 | 2026-12-12 | 2026-12-19 |
|---|---|---|
| tok/s/GPU (`tps` ÷ 4) | 1142.10 | 1094.91 (−4.1%) |
| `tps` = output tokens ÷ run time | 2,812,019 / 615.5 s | 2,768,992 / 632.2 s |
| Turns | 5,673 | 5,431 |
| TPOT p50 | 8.61 ms | 8.85 ms (+2.8%) |
| TTFT p50 | 330 ms | 343 ms (+4.1%) |

c4: 94.88 → 97.07 tok/s/GPU (+2.3%). The bench samples at T = 1.0 without a seed, so each run generates different outputs; Kimi-K3's agentic TPOT p50 moved 6.3% between two runs of one image (`runs/20261212/kimi-k3/repro.md`).

## Fixed-load A/B (e15-07, 2026-12-19 14:04–16:01 Beijing time)
Two runs per image, each value is run 1 / run 2; the change is of the means.

| Measure | 20261216 image | 20261219 image | Change |
|---|---|---|---|
| c64 total tok/s | 70,472 / 73,124 | 80,448 / 78,416 | +10.6% |
| c64 ITL p50 (ms) | 14.08 / 14.16 | 14.05 / 14.12 | −0.3% |
| c64 TTFT p50 (ms) | 611 / 608 | 551 / 561 | −8.7% |
| c64 TPOT p50 (ms) | 5.65 / 5.57 | 5.42 / 5.39 | −3.7% |
| c4 total tok/s | 4,230 / 4,106 | 3,940 / 3,907 | −5.9% |
| c4 ITL p50 (ms) | 13.16 / 13.12 | 13.04 / 13.27 | +0.1% |
| c4 TTFT p50 (ms) | 620 / 736 | 814 / 821 | +20.7% |
| c4 ITL mean (ms) | 18.24 / 19.07 | 21.40 / 21.62 | +15.3% |
| c4 E2E latency p50 (ms) | 6,839 / 6,624 | 6,836 / 6,809 | +1.3% |

## What we checked
- `tuned_tables.txt` (aiter `a99c3807c` → `1c7856f86`): no grouped-MoE pick changes; the changed GEMM rows are DeepSeek-V4 / V4.1 tables.
- c64: the 20261219 image is faster at fixed load (the two runs of each image do not overlap), with the same ITL p50, so the Endpoint c64 −4.1% is not a regression of the image.
- c4: decode steps are as fast (ITL p50 within the runs' range), but the new image's TTFT p50 is 20.7% higher and its mean ITL 15.3% higher in both runs, which costs 5.9% of c4 throughput at fixed load. The CI's agentic c4 does not show it (+2.3%). `raw.json` keeps no per-request lists, so the TTFT cannot be split into first-wave and later prefills from these runs.
- Next step if the c4 TTFT is to be chased: a c1 8K-prefill TTFT A/B of the two images on one tray, which tells a slower prefill from a scheduling change.
