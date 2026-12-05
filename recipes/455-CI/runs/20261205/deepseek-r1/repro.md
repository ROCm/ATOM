# DeepSeek R1: the drops vs 2026-11-28 are within run-to-run noise (455-CI 2026-12-05)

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
- Repeated on the same node, both images span overlapping ranges at c4 and c64, so neither drop is a confirmed regression. c64, three runs each: this image 85.83 / 89.55 / 86.38 (mean 87.3), the 11-28 image 91.62 / 98.74 / 88.80 (mean 93.1); the 11-28 image's own runs differ by 11%.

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

- One c4 run completes only 137-154 agentic samples, and the same image gives 7.83 to 12.47. A single c4 result cannot show a change smaller than about ±25%, and a single c64 result one smaller than about ±10%.
- Other checks: R1's tuned tables did not change between the images; Triton (3.9.0 `24d5394c`) and torch (2.14.0) are the same; the DeepSeek-V4.1 regression of this session (ROCm/aiter#8809) is in V4.1 sparse attention, which R1 does not use.
- `kernel_ab.sh` gave no data: aiter's BF16 tuner `--run_config` reported N/A latency for all 46 R1 BF16 shapes on both images ([kernel_ab_summary_bf16.txt](kernel_ab_summary_bf16.txt)). It covers no a4w4 or grouped-MoE shapes (52 and 72 R1 rows).
- An ATOM bisect was started and stopped: its single-run points could not be told apart. The 12-05 ATOM cannot run with the 11-28 aiter (it imports `aiter.spec_verify_pick`, ROCm/aiter#8708).
- Next: compare R1 between sessions as the mean of three runs per image. If a later session's c64 mean stays 5% or more below 93, bisect ATOM `380aeb8a0..533f817ed` on this image (the 11-28 ATOM runs with this aiter), two or three c64 runs per point.
