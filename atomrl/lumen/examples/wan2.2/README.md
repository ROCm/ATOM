# SimWAM Wan2.2 VAE at NAVSIM GRPO shapes: torch BF16, aiter Triton and aiter FlyDSL convolutions

SimWAM's Wan2.2-TI2V-5B VAE (`WanVideoVAE38`) in the case SimWAM's NAVSIM FlowGRPO runs. The rollout encodes each sample's current frame once and never decodes (`simwam_grpo.build_action_condition`). The navtest action-only eval encodes the same frame the same way.

| | shape |
|---|---|
| input frame | (1, 3, 1, 384, 672), BF16 |
| VAE latent | (1, 48, 1, 24, 42) |
| decode | none |
| convolutions per encode | 30 calls, 16 distinct (11 Conv3d, 5 Conv2d) |

Two ways to put the convolutions on aiter, both through Lumen's `aiter_conv` (`atomrl.lumen.ops.conv`):
- **Triton:** `LumenConfig(aiter_conv=True).enable(vae)`, aiter's Triton conv.
- **FlyDSL:** `flydsl_conv.patch_vae(vae)`. It patches the VAE with `LumenConfig(aiter_conv="flydsl")`, which binds all 62 `CausalConv3d` and 10 `Conv2d` to aiter's FlyDSL implicit-GEMM kernel (`aiter.ops.flydsl.conv_kernels.flydsl_conv_implicit`). What the example adds is specific to the VAE:
  - **T=1 rewrite.** An uncached `CausalConv3d` call prepends `kT - 1` zero frames, which happens on a 1-frame encode and on any encode's first chunk. Only the last time tap then sees data, so the call is exactly the 2-D convolution with `weight[:, :, -1]`, run by a Conv2d (kept off the module tree) that Lumen patches like any other. 60 of the 62 causal convolutions take this rewrite; the two stride-2 time downsamplers cannot.
  - **Other calls** keep the module's causal pad and cache; only the convolution under them moves.
  - **Fallback.** Lumen sends BF16 CUDA calls without grad to the kernel and any other call to its Triton / torch route. `conv_calls()` counts FlyDSL calls as `aiter`; `flydsl_conv.Trace` counts calls the kernel rejected.

Causal convolutions are found by their 6-tuple `_padding`, not by class name.

## Results (MI350X, from Lumen#32)

Measured on cv350 (MI350X, gfx950) with aiter main `78a14ae5d`, the Wan2.2 table of [ROCm/aiter#7372](https://github.com/ROCm/aiter/pull/7372) (`db4c8d83`) and flydsl 0.5.0, on 2026-11-17. The full report is in [Lumen#32](https://github.com/ZhangDanyang-AMD/Lumen/pull/32).

| | torch BF16 | aiter FlyDSL |
|---|---:|---:|
| 1-frame encode, `cudnn.deterministic=False` | 7.372 ms | **5.404 ms (1.36x)** |
| 1-frame encode, torch with `cudnn.deterministic=True` (SimWAM's eval setting) | 15.708 ms | **5.404 ms (2.91x)** |
| GPU kernel time per encode (torch.profiler) | 7.116 ms | 3.101 ms |
| of which convolution kernels | 3.816 ms | 1.234 ms (3.09x) |
| ternary bit-exact check of the 16 distinct convolutions | – | 16 / 16 |
| latent SNR against FP32 | 44.6 dB | 45.0 dB |
| full navtest PDMS, 12146 tokens | 90.27 | 90.30 (+0.025, p = 0.48) |

- **Host-bound:** the FlyDSL encode is host-bound (GPU kernels are 57% of its wall time), so its time follows host CPU load.
- **Share of a GRPO step:** the VAE is about 0.4% of a step, so FlyDSL saves about 0.07% of an optimizer step.
- **Triton path:** 30 / 30 calls on aiter. The ternary check is bit-exact on 15 / 16 convolutions; one Winograd route is reported, not asserted.
- **Correctness only:** the Triton backend is here for the correctness checks and is not tuned for these shapes; the table has no Triton timings. The ms that `verify_vae.py` prints come from 5 iterations and are indicative only.

## Correctness

Both checks run in BF16 on the GPU through the aiter path, with every call counted; a torch call fails the test.

1. **The 1-frame encode, patched against stock BF16, at rtol = atol = 1e-5.**
   - Each layer rounds its fp32 accumulator to BF16. A different summation order therefore moves an element by one BF16 ulp, and later layers carry it.
   - About 56% (FlyDSL) and 59% (Triton) of the latent elements end up outside 1e-5, with max|d| 0.031. The tests mark this comparison `xfail`, and `verify_vae.py` prints it without counting it in `RESULT`.
   - The acceptance is the full navtest PDMS above.
2. **Each of the 16 distinct convolutions on {-1, 0, 1} inputs, weights and bias, against a CPU fp32 reference.**
   - Every partial sum is an exact integer, so a direct, GEMM or implicit-GEMM kernel must match bit for bit.
   - Winograd routes (Triton path only) cannot be exact and are reported. `wan22_vae.aiter_route` names the route.

## Requirements

- **SimWAM.** A SimWAM checkout at `$SIMWAM_DIR`, pinned at `1433ee7`. Only `src/simwam/models/wan22/wan_video_vae.py` is loaded, on its own; it needs torch, einops and tqdm.
- **Weights.** `Wan2.2_VAE.pth` from `Wan-AI/Wan2.2-TI2V-5B` at `$WAN22_VAE`.
- **aiter Triton path:** aiter with `aiter/ops/triton/conv/conv3d.py` (aiter >= `c8325e00c`).
- **aiter FlyDSL path:** aiter main >= `78a14ae5d` and flydsl 0.5.0. For full speed it also needs [ROCm/aiter#7372](https://github.com/ROCm/aiter/pull/7372)'s `wan22_vae_bf16_tuned_conv3d.csv`; it holds the 11 keys the 1-frame encode looks up. Without it every lookup takes the heuristic tile: the result is still correct but slower, and aiter logs the lookups.

## Run

```bash
export SIMWAM_DIR=/path/to/SimWAM WAN22_VAE=/path/to/Wan2.2_VAE.pth
export PYTHONPATH=/path/to/ATOM/atomrl:$PYTHONPATH
cd atomrl/lumen/examples/wan2.2

python3 -m pytest -q test_wan22_vae.py           # 3 CPU tests; GPU tests skip without CUDA / aiter
python3 verify_vae.py --backend triton            # calls, 1e-5 comparison (informational), SNR, ms, ternary check
python3 verify_vae.py --backend flydsl
python3 bench_encode.py --order torch,torchdet,flydsl --out round1.json   # same-card timing, kernel split
```

## Files

| File | Role |
|---|---|
| `wan22_vae.py` | Loads SimWAM's VAE file and the weights (`strict=True`). Holds the GRPO shapes, `ConvCalls` (aiter / torch counts, from `atomrl.lumen.ops.conv.conv_calls()`) and the Triton per-convolution check. |
| `flydsl_conv.py` | `patch_vae`: `LumenConfig(aiter_conv="flydsl")` plus the T=1 rewrite; `Trace` and the FlyDSL ternary check. |
| `verify_vae.py` | One GPU, `--backend {triton,flydsl}`: calls, the comparison against stock (informational), SNR, timing and the ternary check. `RESULT` is PASS when no convolution fell back to torch, the latent is finite and the ternary check found no failure; a NaN or Inf counts as a failure in every comparison. |
| `bench_encode.py` | Same-card timing of torch BF16 (deterministic off and on) against FlyDSL, plus the torch.profiler kernel split. |
| `test_wan22_vae.py` | CPU and GPU tests for both backends. |

## Differences from Lumen#32

- **Lumen paths:** Lumen is the in-tree `atomrl.lumen`.
- **`ConvCalls`:** it reads `atomrl.lumen.ops.conv.conv_calls()` instead of wrapping Lumen's private conv loaders.
- **FlyDSL through Lumen:** the kernel is reached through `LumenConfig(aiter_conv="flydsl")` (`atomrl.lumen.ops.conv`), not imported by the example; only the VAE's T=1 rewrite stays here.
- **No AITER patching:** nothing wraps aiter's private `_lookup_tuned_tile` to count tuned-table lookups, and `lookup_stats()` / `warn_if_untuned()` are gone; aiter logs the lookups itself. The tests and `verify_vae.py` therefore no longer assert "25 / 25 exact lookups".
- **No import probing:** `wan22_vae.aiter_route` calls aiter's `_resolve_route` directly, without a try/except.
- **Known drift marked:** the two end-to-end 1e-5 comparisons, which fail by BF16 ulp drift, are marked `xfail`. They are separate from the assertions on call counts.
- **README:** the full Chinese and English reports stay in Lumen#32; this README summarizes them.
