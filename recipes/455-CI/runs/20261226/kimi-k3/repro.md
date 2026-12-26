# Kimi-K3: c64 −9.0% vs 2026-12-19 is agentic output-length variance, not a regression (455-CI 2026-12-26)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261226` (digest `sha256:c80e3e1a532028b8cf114a63f78c1249c881eb951c9cca1dfb68e7cef6044cf4`, e15-07's build; e15-06 ran its own build of the same commits) (ATOM `main@9445c50cf`, aiter `main@d6c9f04be`); previous: `gfx1250-atom-ci455-20261219` (digest `sha256:89f82197e77ae2c6f40a94af53fa03ef36b935e236d16cb4cd13156083ad8aee`; ATOM `09f0f52cc`, aiter `1c7856f86`)
- Machines: e15-06 (node0) + e15-07 (node1), the same pair as 2026-12-19, one UALink vPOD; no DSpark (see the recipe)

## Steps
The 455-CI recipe's Kimi-K3 server (TP8 + DCP8) and MLPerf Endpoint bench, c4 and c64 (`server_cmd_node0.sh`, `bench_cmd.sh` here).

## Expected vs actual (2026-12-26)
From `c64/performance/result_summary.json` and `c64/report.txt` of each session:

| c64 | 2026-12-19 | 2026-12-26 |
|---|---|---|
| tok/s/GPU (client, tps ÷ 8) | 48.39 | 44.04 (−9.0%) |
| Turns completed | 652 | 661 (+1.4%) |
| OSL per turn (client) | 397.8 | 348.3 (−12.4%) |
| TPOT p50 (client) | 84.3 ms | 86.8 ms (+2.9%) |
| Mean TTFT | 27.4 s | 26.8 s (−2.1%) |

c4: 15.07 → 14.82 tok/s/GPU (−1.7%), OSL per turn 410.1 → 407.4, TPOT p50 16.78 → 16.97 ms.

## Fixed-load A/B (2026-12-26, e15-06 + e15-07)
Same method as `runs/20261212/kimi-k3/repro.md`, with the guide §3.7 warm pass: one server per image (20261219 from 15:10, 20261226 from 15:56), the CI server command (`k3_server_body_ab.sh`, identical to `server_cmd_node0.sh` below its first two lines); client `benchmark_serving` from the 20261226 image for both, sampling at T = 1.0 like the agentic bench (temperature patch in the client container only). Random-token prompts, input 24576, output 1024 (`--ignore-eos`, `--random-range-ratio 1.0`), 64 prompts at c64: a warm pass with seed 100 (not compared), then seeds 1 and 2; a c1 24K-token prefill probe (seed 3, greedy). Driver `ab_fixed_load/k3ab_1226.sh` (one server and its runs), queue `ab_fixed_load/k3ab_q_1226.sh` (both images), client patch `ab_fixed_load/k3ab_client_patch.py`; per image `ab_fixed_load/<old1219|new1226>/`: `driver.txt` (the driver's log), each run's result with scalar fields only (`w64.json`, `d64s1.json`, `d64s2.json`, `pf1.json`) and the agentic rerun's `agentic_c64/result_summary.json` and `report.txt`; `ab_fixed_load/k3_progress.txt` is the queue's log (`*.log` is git-ignored). Mean over the two runs (range):

| Measure | 20261219 image | 20261226 image | Change |
|---|---|---|---|
| c64 ITL p50 (ms) | 17.46 (17.44–17.48) | 17.26 (17.15–17.37) | −1.1% |
| c64 mean TTFT (s) | 29.11 (29.11–29.12) | 29.33 (29.31–29.34) | +0.7% |
| c64 output tok/s | 874.8 (872.5–877.0) | 876.4 (872.9–879.9) | +0.2% |
| c1 24K prefill mean TTFT (ms) | 680 | 683 | +0.4% |

Run-to-run range within one image: ITL p50 up to 1.3% (20261226: 17.15 / 17.37 ms); mean TTFT 0.02% (20261219: 29,117 / 29,112 ms) and 0.09% (20261226: 29,312 / 29,339 ms), so the +0.7% TTFT is above its run-to-run range: the new image may prefill up to about 1% slower (the c1 24K prefill probe: +0.4%), far from the −9.0% of the agentic c64. Warm passes: ITL p50 17.63 (20261219) and 17.15 ms (20261226).

## Agentic c64 (recipe `bench_cmd.sh`)
| Run | Image | Turns | OSL per turn (client) | tok/s/GPU (tps ÷ 8) | TPOT p50 |
|---|---|---|---|---|---|
| 12-19 CI | 20261219 | 652 | 397.8 | 48.39 | 84.3 ms |
| 12-26 CI | 20261226 | 661 | 348.3 | 44.04 | 86.8 ms |
| 12-26 A/B | 20261219 | 661 | 363.9 | 45.84 | 87.8 ms |
| 12-26 A/B | 20261226 | 661 | 353.2 | 44.22 | 88.3 ms |

The throughput follows the output length: the 20261219 image itself gives 45.84 on 12-26, 5.3% below its 12-19 CI run, with outputs 8.5% shorter and TPOT p50 above the 20261226 CI run. On 12-26 the two images are 3.5% apart in tok/s/GPU (45.84 vs 44.22) with outputs 2.9% apart (363.9 vs 353.2) and TPOT p50 0.6% apart. The bench samples at T = 1.0 with no seed (2026-12-13: TPOT p50 moved 6.3% between two runs of one image).

## What we checked
- `tuned_tables.txt` (aiter `1c7856f86` → `d6c9f04be`): no Kimi-K3 table changes.
- Conclusion: no decode or prefill slowdown in the 20261226 image; no fix needed.
