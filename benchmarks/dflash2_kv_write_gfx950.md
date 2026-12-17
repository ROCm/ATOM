# DFlash2 fused KV write benchmark — gfx950

- ATOM commit: `a5a12919b`
- AIter commit: `c2f0c639c5b323a9ecf0304daa3692bf51aa4830`
- GPU: AMD Instinct MI350X (`gfx950`)
- Command: `python benchmarks/dflash2_kv_write.py --warmup 50 --iterations 200`
- Matrix: 48 of 48 correctness-gated cells completed

Each cell compares the fused DFlash2 kernel with the existing ATOM RMSNorm,
AIter RoPE and `reshape_and_cache_flash` path before either implementation is
timed. The matrix covers BF16 and FP8 caches, MHA dimensions 64 and 128, the
MLA 512 + 64 latent, 8 and 300 rows, one and five layers, and eager and HIP
graph replay.

## Measured speedup

- All cells: **1.95–15.58x**
- Eager: **2.32–15.58x**
- HIP graph replay: **1.95–13.91x**
- MHA: **2.30–15.58x**
- MLA: **1.95–12.63x**
- One layer: **1.95–3.38x**
- Five layers: **6.51–15.58x**

Raw per-cell timings are in `dflash2_kv_write_gfx950.jsonl`.
