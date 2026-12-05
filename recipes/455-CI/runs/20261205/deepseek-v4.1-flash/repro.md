# DeepSeek-V4.1-Flash DEP4: A8W4 attention silently falls back after ROCm/aiter#8809, c64 −27% (455-CI 2026-12-05)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261205` (digest `sha256:fe8e84f5c6919227a64b24c94e0bd0a685516e90546777fa1ad4f73543e4a36e`), ROCm 10.2
- ATOM `main@533f817ed`, aiter `main@e161aeea8`; last good: the 2026-11-28 image (ATOM `380aeb8a0`, aiter `9da592818`) with the M=0 early return (now ROCm/aiter#8960)
- Machine: one MI455X node, 4 GPUs; weights: `deepseek-ai/DeepSeek-V4.1-Flash` @ `dba1be0a`

## Steps
1. Start the test container with the ROCm 10.2 base's venv on `PATH` (as in [../../20261128/deepseek-v4-pro/repro.md](../../20261128/deepseek-v4-pro/repro.md)).
2. Start the server with the 455-CI recipe's DEP4 command, as run: [server_cmd_dep4.sh](server_cmd_dep4.sh) (`--kv_cache_dtype fp4`, so V4.1 attention is eligible for A8W4).
3. Run the MLPerf Endpoint bench at c64: [bench_cmd.sh](bench_cmd.sh).

## Expected vs actual
- Expected: about 2270 tok/s/GPU, E2E interactivity about 295 tok/s/user.
- Actual: 1663.24 tok/s/GPU, 185.3 tok/s/user. MTP acceptance is unchanged (3.49 tokens per forward), so each step is slower. The server logs no error or warning.

## What we checked
All points are DEP4 c64 tok/s/GPU with the same server command; MLPerf Endpoint, 10 min.

| Image | ATOM | aiter | Node | c64 |
|---|---|---|---|---|
| 2026-11-28 + M=0 fix | `380aeb8a0` | `9da592818` | e15-07 (2026-11-28) | 2270.56 |
| 2026-11-28 + M=0 fix | `380aeb8a0` | `9da592818` | e15-06 | 2270.4 |
| 2026-12-02-r2 | `8ccfdb0ae` | `1eb4d689b` | e15-07 | 1564.22 |
| 2026-11-28, aiter only at `1eb4d689b` | `380aeb8a0` | `1eb4d689b` | e15-07 | 1594.65 |
| 2026-12-05 (this session) | `533f817ed` | `e161aeea8` | e15-06 | 1663.24 |

So the node and ATOM are not the cause. Bisect over aiter's 124 first-parent commits `9da592818..1eb4d689b` on the 2026-11-28 image (ROCm/aiter#8960 cherry-picked where missing):

| aiter commit (index) | c64 |
|---|---|
| #60 `bafa492a4` | 2268.37 |
| #74 `1dffa2089` | 2214.63 |
| #79 `1312ebbad` | 2317.87 |
| **#80 `6cce30764`** ROCm/aiter#8809 | **1651.26** |
| #81 `1f9636744` | 1555.65 |
| #122 `a7752f188` (2026-12-02 image) | 1584.76 |

Runs stopped early once their per-engine generation throughput was clear (#67 fast, #101 slow) are not listed.

- Cause: ROCm/aiter#8809 ("Fuse Q/O RoPE and quantization into gfx1250 MLA v4.1 A8W4", merged 2026-12-01) changes the gfx1250 ASM entry to take raw BF16 Q and return MXFP8 O. ATOM still asks `get_mla_sparse_prefill_v41_backend` for an FP8 Q (`atom/model_ops/attentions/deepseek_v41/a8w4_attention.py:20`). Under the new contract that query matches neither "asm" (BF16 Q only) nor "opus" (gfx950 only) and returns `None`, so `supports_a8w4_attention` is False and every step attends through the packed BF16 kernels, without a log line.
- Check: this session's image with only ROCm/aiter#8809 reverted (`git revert 6cce30764` on aiter `e161aeea8`, clean) gives 2336.48 tok/s/GPU, 304.4 tok/s/user, 11184/11184 (e15-07; verification only, not in perf.csv).
- Fix PRs (ROCm/ATOM, both open): https://github.com/ROCm/ATOM/pull/4190 and https://github.com/ROCm/ATOM/pull/4207 adopt the new contract.
