# DFlash2 fused KV write benchmark — gfx950

- GPU: AMD Instinct MI350X (`gfx950`)
- Command: `python tools/dflash2/dflash2_kv_write.py --warmup 50 --iterations 200`
- Matrix: 48 of 48 correctness-gated cells completed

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

These ranges are one run. Reruns measured some one-layer HIP graph cells
below 1x while their eager cells stayed above 2x: one-layer graph cells are
not a reliable win.

Raw per-cell timings are in `dflash2_kv_write_gfx950.jsonl`.
