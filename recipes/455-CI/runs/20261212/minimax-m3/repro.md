# MiniMax-M3: EAGLE3 acceptance on the 8K/1K bench dropped since ROCm/ATOM#3619 (455-CI 2026-12-12)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212` (ATOM `main@51ba0aa84`, aiter `main@6bc089a6b`)
- Machines: e15-06, e15-07, e15-09, 4 x MI455X; weights `amd/MiniMax-M3-MXFP4` + `Inferact/MiniMax-M3-EAGLE3-GQA`

## Steps
1. The 455-CI recipe's MiniMax-M3 server (`server_cmd.sh` here), a fresh server, no GSM8K before the bench.
2. The 8K/1K bench at c4 (recipe command); read `/debug/mtp_stats` before and after it; acceptance = accepted / draft tokens of the difference. Only the first pass is used: later passes with the same seed hit the prefix cache.

## Expected vs actual
- Expected: c4 acceptance about 70% (11-28 image 73.6%, 11-28 CI 67.2%).
- Actual: 54.4% (12-12 image), 55.4% (12-12 CI run), 54.2% (12-09 image). GSM8K acceptance (86–87%) and score are unchanged.

## Bisect (c4 first-pass acceptance)
| Image | Acceptance |
|---|---|
| 20261202 CI image (FlyDSL 0.5.3) | 70.2% |
| 20261202 image with FlyDSL 0.5.5 (+ aiter#9220 syntax) | 71.8%: FlyDSL ruled out |
| 20261205 CI image + aiter#9220 (needed to start M3) | 54.7% |
| 20261205 image with ATOM at the 12-02 commit (50a1bd278) | 74.8%: aiter ruled out |
| ATOM commits 23, 42, 54, 55 of the 61 (12-02..12-05) | 69.7%, 69.7%, 70.8%, 75.1% |
| ATOM commits 56 (226d6ca92) and 58 | 60.6%, 61.1% |
| 20261205 image with only [ROCm/ATOM#3619](https://github.com/ROCm/ATOM/pull/3619) (226d6ca92) reverted | 69.5% |

#3619 fuses SwiGLU-OAI with the down projection's MXFP8 quantization. Inference (not confirmed): the fused quantization rounds differently, the target's outputs shift slightly, and on long (8K) contexts the EAGLE3 draft agrees less often. It has no switch. Throughput impact is small (c64 within ±3%; c4 is prefill-bound).

## Also
The c4 throughput −10.5% vs 11-28 is measurement variance: the 11-28 image re-measured on the same tray gives 11,743 total tok/s vs 13,980 on 11-28; new vs old image in the same protocol: c4 −3.2%, c64 +3.3%.
