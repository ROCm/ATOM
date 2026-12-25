# DFlash2 fused KV write benchmark — gfx950

- ATOM: PR #4125 (DFlash2) on main `7e080a74f`, measured 2026-12-25; the
  kernel (`atom/model_ops/dflash2_kv_write.py`) and the benchmark script are
  unchanged since then
- AIter commit: `d311c9ab8c8c98567fb9cf798105f965ed7fd18f` (`rocm/atom-dev:latest`)
- GPU: AMD Instinct MI350X (`gfx950`)
- Command: `python benchmarks/dflash2_kv_write.py --warmup 50 --iterations 200`
- Matrix: 48 of 48 correctness-gated cells completed
- Runs: four back-to-back processes on one GPU of a shared host; the third is recorded

Each cell compares the fused DFlash2 kernel with the existing ATOM RMSNorm,
AIter RoPE and `reshape_and_cache_flash` path before either implementation is
timed. The matrix covers BF16 and FP8 caches, MHA dimensions 64 and 128, the
MLA 512 + 64 latent, 8 and 300 rows, one and five layers, and eager and HIP
graph replay.

## Measured speedup

- All cells: **2.18–22.59x**
- Eager: **2.18–13.59x**
- HIP graph replay: **2.52–22.59x**
- MHA: **2.49–22.59x**
- MLA: **2.18–13.16x**
- One layer: **2.18–4.81x**
- Five layers: **10.03–22.59x**

The runs did not all agree. The third and fourth agreed within 6% on every
cell. The first run's first HIP graph cell (MHA, BF16, dim 64, 8 rows, one
layer) measured 0.95x, and its other cells were 0.64–1.20x of the third's
speedup. The second run's eager cells were within 10% of the third's, but its
graph cells reached only 0.26–0.38x of the third's speedup, down to 0.80x;
the host was shared with other jobs during these runs. Two later runs on
another GPU of the same host, same commit and image, measured some one-layer
HIP graph cells below 1x (down to 0.64x) while their eager cells stayed at
2.23x or more. Read these ranges as one run on that host, not as a bound;
one-layer graph cells are not a reliable win there.

Raw per-cell timings are in `dflash2_kv_write_gfx950.jsonl`.
