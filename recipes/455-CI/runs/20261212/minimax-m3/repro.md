# MiniMax-M3: lower c4 EAGLE3 acceptance on the 8K/1K bench is seed 0 only, not a regression (455-CI 2026-12-12)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212` (ATOM `main@51ba0aa84`, aiter `main@6bc089a6b`)
- Machines: e15-06, e15-07, e15-09, 4 x MI455X; weights `amd/MiniMax-M3-MXFP4` + `Inferact/MiniMax-M3-EAGLE3-GQA`

## Steps
1. The 455-CI recipe's MiniMax-M3 server (`server_cmd.sh` here), a fresh server, no GSM8K before the bench.
2. The 8K/1K bench at c4 (recipe command, prompt seed 0); read `/debug/mtp_stats` before and after it; acceptance = accepted / draft tokens of the difference. Only the first pass is used: later passes with the same seed hit the prefix cache.
3. Repeat step 2 with prompt seeds 1 to 7, each seed's first pass, and pool: sum of accepted / sum of draft tokens over the eight seeds.

## Expected vs actual
- Seed 0 alone: about 70% up to the ATOM commit before ROCm/ATOM#3619, 54–56% from it on (12-12 image 54.4%, 12-12 CI run 55.4%, 12-09 image 54.2%).
- Pooled over seeds 0–7 (2026-12-13, e15-09, 12-12 image): 65.48% (234744 / 358473) as built, 66.00% (235335 / 356568) with #3619's change removed. Not a regression.

## Bisect, seed 0 only (2026-12-12; c4 first-pass acceptance)
| Image | Acceptance |
|---|---|
| 20261202 CI image (FlyDSL 0.5.3) | 70.2% |
| 20261202 image with FlyDSL 0.5.5 (+ aiter#9220 syntax) | 71.8%: FlyDSL ruled out |
| 20261205 CI image + aiter#9220 (needed to start M3) | 54.7% |
| 20261205 image with ATOM at the 12-02 commit (50a1bd278) | 74.8%: aiter ruled out |
| ATOM commits 23, 42, 54, 55 of the 61 (12-02..12-05) | 69.7%, 69.7%, 70.8%, 75.1% |
| ATOM commits 56 (226d6ca92) and 58 | 60.6%, 61.1% |
| 20261205 image with only [ROCm/ATOM#3619](https://github.com/ROCm/ATOM/pull/3619) (226d6ca92) reverted | 69.5% |

## What #3619 changes in this recipe (2026-12-13)
- The fused SwiGLU + MXFP8 down-projection path does not run: an init-time print in `MiniMaxM3MLP` gives `fuse=False` on all 3 dense layers x 4 ranks (the dense `down_proj` is BF16 in the checkpoint and quantized online to per-token FP8; the shared experts run inside the MoE).
- The only change that runs is the FP32 cast of `alpha` / `beta` / `limit` in `_swiglu_oai_kernel` (`atom/model_ops/swiglu_oai.py`, dense layers 0–2): the kernel computes in FP32 instead of FP64.
- Standalone, synthetic inputs: FP32 differs from an FP64 reference by 1 BF16 ulp in 2.3e-5 to 2.9e-5 of the outputs at M = 2048, none at M = 16. It is much faster: 1.41 / 1.76 / 20.35 us vs 3.61 / 15.86 / 470.65 us at M = 16 / 256 / 8192 (I = 3072, compiled, CUDA graph).

## Why seed 0 moves (2026-12-13, e15-09, 12-12 image; casts removed by a mounted `swiglu_oai.py`)
The bench decodes greedily (temperature 0) on synthetic token-run prompts with `--ignore-eos`. The 1-ulp change flips early argmax decisions: between the two builds, 0 of 40 seed-0 outputs are identical and most differ from the first token; between two fresh servers of the same build, 26 of 40 are byte-identical. Each request's acceptance moves both ways (-0.81 to +0.46), and the seed-0 total happens to fall.

c4 first-pass acceptance per prompt seed (accepted / draft tokens of the `/debug/mtp_stats` difference):

| Seed | As built | #3619 casts removed | Difference |
|---|---|---|---|
| 0 | 0.5621 | 0.7354 | +0.173 |
| 1 | 0.6551 | 0.6990 | +0.044 |
| 2 | 0.6243 | 0.6291 | +0.005 |
| 3 | 0.7295 | 0.6693 | -0.060 |
| 4 | 0.7303 | 0.7653 | +0.035 |
| 5 | 0.7400 | 0.7072 | -0.033 |
| 6 | 0.5334 | 0.5105 | -0.023 |
| 7 | 0.7121 | 0.6138 | -0.098 |
| Pooled 0–7 | 0.6548 | 0.6600 | paired mean +0.0054, sd 0.083, standard error 0.029 |

Nothing else moves (as built vs casts removed):

| Measure | As built | Casts removed |
|---|---|---|
| c64 acceptance, 640 prompts | 0.7025, 0.6798 (two servers) | 0.6794 |
| c64 total throughput (tok/s) | 56580, 55784 | 56213 |
| c4 total throughput, seeds 1–7 mean (tok/s) | 15229 | 15108 |
| GSM8K flexible / strict (1319 questions, 1 sd about 0.0065) | 0.9454 / 0.9325 | 0.9401 / 0.9257 |
| EAGLE3 acceptance during GSM8K | 0.8754 | 0.8784 |

No fix: reverting the casts would not change the mean and would make the kernel slower. For acceptance checks on this bench, pool c4 seeds 0–7 instead of reading seed 0 alone.

## Also
The c4 throughput −10.5% vs 11-28 is measurement variance: the 11-28 image re-measured on the same tray gives 11,743 total tok/s vs 13,980 on 11-28; new vs old image in the same protocol: c4 −3.2%, c64 +3.3%.
