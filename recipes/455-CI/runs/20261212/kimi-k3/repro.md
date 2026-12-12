# Kimi-K3: decode about 6% slower at c64 than on 12-05 (455-CI 2026-12-12)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212` (ATOM `main@51ba0aa84`, aiter `main@6bc089a6b`); previous: 20261205 (ATOM `533f817ed`, aiter `e161aeea8`)
- Machines: e15-06 (node0) + e15-07 (node1), the same pair as 12-05, vPOD 16; no DSpark (see the recipe)

## Steps
The 455-CI recipe's Kimi-K3 server (TP8 + DCP8) and MLPerf Endpoint bench, c4 and c64 (`server_cmd_node0.sh`, `bench_cmd.sh` here).

## Expected vs actual
| c64 | 12-05 | 12-12 |
|---|---|---|
| tok/s/GPU (client, tps ÷ 8) | 46.25 | 45.17 (−2.3%) |
| generated tok/s/GPU, every token from `events.jsonl` | 41.54 | 40.35 (−2.9%) |
| TPOT p50 / p90, every generated token | 97.7 / 351.7 ms | 103.9 / 408.2 ms |
| mean TTFT | 27.5 s | 27.4 s |

c4: 15.87 → 15.26 tok/s/GPU (−3.8%), TPOT p50 18.6 → 18.9 ms, p90 52.4 → 67.9 ms; outputs 20% shorter.

## What we checked
- `tuned_table_diff.py --model kimik3` 12-05 → 12-12 aiter: no changed picks.
- `kernel_ab.sh` 20261205 vs 20261212 image, kimik3 GEMM shapes (303 a8w8 blockscale): new/old geomean 1.019 vs old/old noise 1.017 → unchanged; the bf16 family reported no latency.
- Next: decode traces of both images on the same trays, compared per kernel.
