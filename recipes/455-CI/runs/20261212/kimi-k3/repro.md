# Kimi-K3: c64 −2.3% vs 12-05 is agentic run-to-run variance, not a regression (455-CI 2026-12-12)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212` (ATOM `main@51ba0aa84`, aiter `main@6bc089a6b`); previous: 20261205 (ATOM `533f817ed`, aiter `e161aeea8`)
- Machines: e15-06 (node0) + e15-07 (node1), the same pair as 12-05, vPOD 16, both B0 (rocminfo ASIC Revision 1); no DSpark (see the recipe)

## Steps
The 455-CI recipe's Kimi-K3 server (TP8 + DCP8) and MLPerf Endpoint bench, c4 and c64 (`server_cmd_node0.sh`, `bench_cmd.sh` here).

## Expected vs actual (2026-12-12)
| c64 | 12-05 | 12-12 |
|---|---|---|
| tok/s/GPU (client, tps ÷ 8) | 46.25 | 45.17 (−2.3%) |
| generated tok/s/GPU, every token from `events.jsonl` | 41.54 | 40.35 (−2.9%) |
| TPOT p50 / p90, every generated token | 97.7 / 351.7 ms | 103.9 / 408.2 ms |
| mean TTFT | 27.5 s | 27.4 s |

c4: 15.87 → 15.26 tok/s/GPU (−3.8%), TPOT p50 18.6 → 18.9 ms, p90 52.4 → 67.9 ms; outputs 20% shorter.

## Fixed-load A/B (2026-12-13, e15-06 + e15-07)
Random-token prompts, input 24576, output 1024 (`--ignore-eos`), seed 0; two servers per image, two runs each, order old, new, new, old. The main runs sample at T = 1.0 like the agentic bench (ROCm/ATOM#4354, in the range, only changes all-greedy steps); greedy runs as a check. Mean over the runs (range):

| Measure | 20261205 image | 20261212 image | Change |
|---|---|---|---|
| c64 ITL p50, T = 1.0 (ms) | 17.24 (17.09–17.39) | 17.11 (17.02–17.19) | −0.75% |
| c4 ITL p50, T = 1.0 (ms) | 13.49 (13.42–13.59) | 13.51 (13.48–13.53) | +0.1% |
| c64 ITL p50, greedy (ms) | 17.80 | 17.79 | 0% |
| c4 ITL p50, greedy (ms) | 13.62 | 13.58 | −0.3% |
| c1 24K-token prefill TTFT (ms) | 714 | 720 | +0.8% |

Run-to-run range within one image: 1.0–1.7%. Decode trace, rank 0, annotation `decode[bs=32 tok=32 d=32]`, c32 / output 2048, 131 steps: the same 2861 main-stream kernels per step on both images, step wall p50 22965 and 22757 us (20261205, two servers) vs 22956 us (20261212), with the profiler on (ITL about 17.1 ms without it).

## Agentic c64 (recipe `bench_cmd.sh`)
| Run | Image | Turns | Output tokens per turn (client) | tok/s/GPU (turns × output / duration / 8) | Every generated token, mean / median |
|---|---|---|---|---|---|
| 12-05 CI | 20261205 | 652 | 389.2 | 46.25 | 367.4 / 155 |
| 12-12 CI | 20261212 | 652 | 369.7 | 45.17 | 349.5 / 138 |
| 12-13 | 20261212 | 653 | 357.1 | 44.80 | 336.3 / 138 |
| 12-13 | 20261205 | 643 | 390.8 | 46.05 | 369.9 / 165 |

The prompt work is the same in every run (engine prompt throughput 24838 vs 24856 tok/s on 12-05 / 12-12); the throughput follows the output length. On the same 20261212 image, decode TPOT p50 over every generated token is 103.9 ms on 12-12 and 110.4 ms on 12-13, as large as the 12-05 → 12-12 change (97.7 → 103.9 ms).

The bench samples at T = 1.0 with no seed, so output lengths differ run to run. 20261212 minus 20261205, every generated token: −25.8 tokens per turn (Welch p 0.23, Mann-Whitney p 0.12, bootstrap 95% CI −68 to +18; paired over the 658 shared prompts −25.7, standard error 14.2). Greedy outputs match across the images as often as within one image (42–47 of 64 vs 47 and 43 of 64), so the numerics did not change.

## What we checked
- `tuned_table_diff.py --model kimik3` 12-05 → 12-12 aiter: no changed picks.
- `kernel_ab.sh` 20261205 vs 20261212 image, kimik3 GEMM shapes (303 a8w8 blockscale): new/old geomean 1.019 vs old/old noise 1.017 → unchanged.
- aiter#9108 changes an A0-only path; both trays are B0. The images differ only in ATOM and aiter (`pip list` and environment identical).
- Conclusion: no decode or prefill slowdown in the 20261212 image; no fix needed. A smaller shift in output length cannot be ruled out with two agentic runs per image; that would take three or more runs per image or a fixed sampling seed.
