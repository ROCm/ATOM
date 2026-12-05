# DeepSeek-V4.1-Flash P/D on MI355X (ATOM): smaller-P ladder for InferenceX (SA) deployment

Status as of 2026-12-05 (Beijing). Every number is a 3600 s point
measured on MI355X between 2026-12-03 and 2026-12-05 (AgentX trace,
InferenceX scoring); c256, c768, c1280 and c2048 were re-measured on 12-05 on
the upstream stack (§0). Every flag, variable and mount below was checked on
12-05 against the docker commands the runs actually executed (not only their
specs); §3.6 lists every place where a command here differs from what ran.

This recipe replaces the layouts of the merged recipe
[ROCm/ATOM#4112](https://github.com/ROCm/ATOM/pull/4112)
(`recipes/DeepSeek-V4.1-Flash-PD.md`, "the old recipe") where the new points
are better per GPU.

Evidence labels: **[measured]** = 3600 s run, log or trace; **[source]** = read
from code; **[estimate]** = derived, not run. Anything not marked measured is
an estimate.

## 0. For the deployer: read this first

**The recipe is built on the upstream stack.** c256, c768, c1280 and c2048
were re-measured on 12-05 with nothing local except the patched Mooncake
(§3.4) [measured]:

| Component | Measured (c256-c2048) |
|---|---|
| ATOM | main `394e4e915` + #3877 (`21fcad08a`, merged into main since) + #4177 head `d6e93984c` + #4178 head `d520e6e9a`, cherry-picked; no other change |
| aiter | aiter main `ab1d4e690` (#9116 merged, includes #9148): its `aiter/ops/flydsl` and `aiter/aot/flydsl` directories mounted over the image; every other aiter op from the image |
| Image | `rocm/atom-dev:nightly_202612011644` |
| Not used | no local aiter overlay, no local ATOM switch, no capture/diagnostic code patch, no `ATOM_MEGA_SHARED_IN_ROUTES` (shared-expert fusion is main's default), no `AITER_MEGA_*` variable |
| Mooncake | patched `-800` fix v2 (`MC_RDMA_FLUSH_REKICK_MS=1000`), §3.4 |

All four points came out better than the earlier local-overlay runs (§2):
x +6.3% to +14.9% and y_SA +1.4% to +2.3% over the best earlier run of each
layout, TTFT mean within +4% (c768, c1280, c2048) or −17% (c256).

**What to wait for.**

| Item | What it brings | State (12-05) | Used by |
|---|---|---|---|
| ATOM [#4177](https://github.com/ROCm/ATOM/pull/4177) | `ATOM_MEGA_MOE_QUANT=a4w4` (MegaMoE dispatches MXFP4 activations; GEMM1 runs FP4 x FP4, GEMM2's input stays MXFP8 on aiter's fused routes) | open; measured head `d6e93984c`; the current head `67cb58517` adds one docs-only commit | P and D, c256-c2048 |
| ATOM [#4178](https://github.com/ROCm/ATOM/pull/4178) | D-side EPLB learned on decode load (`ATOM_EPLB_DECODE_*`) | open; measured head `d520e6e9a`; the current head `d471c537b` adds one code commit (a forward that raises commits no load; a DSpark draft layer whose shared expert is fused keeps its redundant slots; the decode-stats flags join the weight-cache key), not measured end to end | D, c1280 and c2048 |
| ATOM [#4226](https://github.com/ROCm/ATOM/pull/4226) (carries the fix for [#4087](https://github.com/ROCm/ATOM/pull/4087)) | see the warning below | open | DEP8 D (c64-c2048), single-node DEP |
| aiter [#9116](https://github.com/ROCm/aiter/pull/9116) (with [#9148](https://github.com/ROCm/aiter/pull/9148)) | MegaMoE EP optimizations, fused routes with EPLB redundant experts, `shared_in` | merged; measured on aiter main `ab1d4e690` | P and D MegaMoE |
| ATOM [#3877](https://github.com/ROCm/ATOM/pull/3877) | weight cache / EPLB placement | merged (`21fcad08a`) | in the measured tree |

**Warning: ATOM #4087 breaks D on current main.** #4087 (`b932633ee`, merged
after `394e4e915`) adds a DP decode warm-up. With it, every V4.1 DSpark server
with DP > 1 that is not a P/D producer (that is, every DEP8 D of this recipe,
c64-c2048, and single-node DEP) fails at start-up warm-up with `ValueError: Tentative
verification needs a prefix and sufficient window slack` [measured, main
`73442a394`]. The fix is in ATOM #4226 (open). **Until it merges, run D on a main that
does not contain #4087**: the measured tree (`394e4e915` + #3877 + #4177 +
#4178 cherry-picked), mounted over `/app/ATOM` (§5.1). Use the same tree for P
(P producers do not hit the error, but they were measured on it). After the
fix merges, use main with #4177, #4178 and the fix, and re-validate one point
(c1280 or c2048) before quoting numbers, because main then also carries the
commits of §3.2.

**Image.** As measured: `rocm/atom-dev:nightly_202612011644` with aiter main's
`aiter/ops/flydsl` and `aiter/aot/flydsl` (at or after `ab1d4e690`) mounted
over the image copy. Never use an image older than `nightly_202612011644`:
ATOM main does not import on the 11-24 image (aiter `spec_verify_pick` and
`q_nope_prestored_supported` are compiled ops, not overlayable) [measured]. A
later nightly that already ships aiter ≥ `ab1d4e690` can drop the flydsl
mounts; that also changes the non-FlyDSL aiter ops and was not measured.

**What is not upstream and stays a manual step:** the patched Mooncake
(`-800` fix v2, §3.4; being upstreamed to Mooncake, not merged yet). Without it the recipe still runs, but a single RDMA path
error can turn into minutes of `-800` load failures; §5.8 lists symptoms and
what to do.

**Low band and c512.** c1-c32 and c512 were not re-run on the upstream stack;
they keep their 12-03/04 numbers measured on older stacks: c1-c32 on the Mono
branch (`697a3bb`) with the 11-24 image, aiter overlays and Mooncake v1; c512 on
a local ATOM tree with aiter overlays, local switches and Mooncake v1 (§3.1,
§3.6). The upstream-stack c512 point is an **estimate, not a run**: about
258.5 / 291K (§2). c64 was measured on ATOM main (`394e4e915` + #4177 + #4178
at earlier heads, without #3877, 12-01 image) with #9116 overlays, a local
aiter tune switch and a local aiter GEMM snapshot (§5.4 L3).

**Where to start:** §1 (pick the layout for the concurrency), §5 (commands),
§5.6-5.8 (startup order, health checks, failures), §6 (accuracy gate).

**Naming.** `xPyD` counts instances: "P 2x DEP2 + D DEP8, 12 GPUs" is two
prefill instances of 2 GPUs each and one decode instance of 8 GPUs.

**Metrics** (same definitions as the old recipe, `run_interactivity.py` unchanged):

- x = 1000 / P90 ITL (tok/s/user).
- y_SA = Σ(ISL+OSL) of successful profiling records / their wall-clock span / all GPUs of the point (P included). InferenceX formula.
- P90 E2E = 1 / P90(request latency / OSL) (tok/s/user, higher is better; InferenceX `p90_e2e_norm_intvty`).
- Every point: AgentX scenario, 3600 s, 10 warm-up requests per lane, seed 42, forced acceptance `--spec-decode-acceptance-length 3.51` on P and D, 0 request errors, 0 Store `-800`. 0 FlyDSL/aiter compiles inside the window, except c256 (P 1) and c2048 (P0 21 / P1 9 / D 16, all in the first minutes of the window: first run of aiter main's FlyDSL kernels on a fresh cache).

## 1. Recommended configuration per concurrency

| Conc | P instances (GPUs) | D (GPUs) | Total GPUs | Store (size, placement) | EPLB | MoE | Measured on |
|---|---|---|---:|---|---|---|---|
| c1 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 1`, capture `[1]`, poll 4 | 10 | 256 GiB, 1 owner on the P node, master on the P node | off | P MegaMoE A8W4; D standard MoE | Mono branch `697a3bb`, 11-24 image + overlays (12-03); P early handoff **on** in this run |
| c2, c4, c8, c16 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 64`, Mono capture table, poll 16 | 10 | 256 GiB, 1 owner on the P node, master on the D node | off | P MegaMoE A8W4 (#9116); D standard | Mono `697a3bb` + P #9116 overlay, 11-24 image (12-04) |
| c32 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 64` | 10 | as c2 | off | P MegaMoE A8W4; D standard | Mono `697a3bb`, 11-24 image + overlays (12-03) |
| c64 | 1x DEP2 (2) | DEP8 Mono, MegaMoE, `--max-num-seqs 16`, capture 1-16 | 10 | as c2 | off | A8W4, #9116 on P and D | ATOM main `394e4e915` + #4177 + #4178, 12-01 image, #9116 overlays + local P tune switch (12-04) |
| c256 | 1x DEP2 (2) | DEP8, 1 API server | 10 | 256 GiB = 4 x 64 GiB on the P node | P learn-once R=32 (aiter-native 416-expert layout); D off | A4W4 | **upstream stack** (12-05) |
| c512 | 2x DEP2 (4) | DEP8, 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4, P #9116 | **older stack**: local tree + aiter overlays + local switches, 11-24 image, Mooncake v1 (12-04); upstream c512 not run (estimate in §2) |
| c768 | 2x DEP2 (4) | DEP8, 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4 | **upstream stack** (12-05) |
| c1280 | 3x DEP2 (6) | DEP8 with D-side EPLB (#4178 decode stats), 4 API servers | 14 | 2 TiB = 2 x 512 GiB on the P node + 2 x 512 GiB on the D node, master on D | P learn-once R=32; **D learn-once R=8** (arm 3000 forwards) | A4W4 | **upstream stack** (12-05) |
| c2048 | 2x DEP4 (8) | DEP8 with D-side EPLB, 4 API servers | 16 | 2 TiB split 1:1 as c1280 | P learn-once R=64 (aiter-native redundant layout); **D learn-once R=8** (arm 8000 forwards) | A4W4 | **upstream stack** (12-05) |

"Upstream stack" = §0 table (ATOM `394e4e915` + #3877 + #4177 + #4178, aiter
main `ab1d4e690` FlyDSL, 12-01 image, Mooncake v2).

Common to every point: DSpark 5, FP8 KV, FP4 index, block 16,
`--gpu-memory-utilization 0.9` (TP8 Mono D: 0.65), P
`--max-num-batched-tokens 16384` / chunk 16384 / long-prefill threshold 8192 /
`--dp-load-balance share_cache` / 1 API server, D
`--max-num-batched-tokens 1024` / `--dp-load-balance least_requests`, prefill
delayer off, base64 prompt ids, P/D early handoff **off**
(`ATOM_PD_EARLY_HANDOFF=0`; main's default is on; the c1 run had it on), P/D over Mooncake RDMA, KV
offload to the Mooncake Store on P only.

Router policy (every point): atomesh `--prefill-policy cache_aware
--decode-policy cache_aware --cache-threshold 1.0 --balance-abs-threshold 0
--balance-rel-threshold 1.0`, one `--prefill` per P instance (§5.5).

Shared-expert fusion (`shared_in`, ATOM #3894/#3940 + aiter #8878/#9116): on
main it turns itself on for every MegaMoE layer whose aiter accepts it, on P
and on D; there is no switch. The c256-c2048 upstream runs used exactly this
default. P redundant experts use aiter's native fused layouts
(`V41_FLASH_FUSED_REDUNDANT`: EP2 R=32 → 416 physical experts, EP4 R=64 → 448);
D-side EPLB uses the EP8 R=8 layout (392).

## 2. Results (MI355X, 3600 s, measured)

y_SA and P90 E2E use the same script as the old recipe. c2-c16 baselines are
the 11-26 stack (12 GPUs), so their x change includes the stack change.

| Conc | Layout (GPUs), stack | x (vs old) | y_SA tok/s/GPU (vs old) | P90 E2E (vs old) | TTFT mean ms (vs old) | TTFT P50 / P90 / P99 (ms) | Requests | D rows/rank, step (ms) |
|---|---|---|---|---|---|---|---:|---|
| c1 | 1xDEP2 + TP8 Mono (10), Mono branch | 1309.8 (+0.8%) | 3,402 (+20.0%) | 328.1 (−7.3%) | 315 (+2.9%) | 251 / 471 / 2,064 | 507 | 1.00, 2.58 |
| c2 | same, P #9116 | 1162.6 (+10.8%) | 3,599 (+14.0%) | 354.1 (−2.4%) | 521 (+100%, one ~70 s stall) | 239 / 474 / 1,221 | 551 | 1.02, 2.76 |
| c4 | same | 1109.3 (+6.3%) | 4,642 (+20.9%) | 376.8 (+0.2%) | 230 (+0.9%) | 181 / 414 / 845 | 888 | 1.06, 2.73 |
| c8 | same | 934.2 (+0.7%) | 7,495 (+21.1%) | 434.1 (−7.1%) | 312 (+59%, few stalled requests) | 163 / 402 / 887 | 1,537 | 1.23, 2.97 |
| c16 | same | 810.6 (+7.5%) | 12,763 (+18.7%) | 358.8 (−5.1%) | 340 (+72%, few stalled requests) | 174 / 402 / 1,155 | 2,843 | 1.39, 3.23 |
| c32 | 1xDEP2 + TP8 Mono (10), Mono branch | 593.1 (−1.6%) | 27,519 (+21.3%) | 250.0 (−1.0%) | 360 (−19%) | 211 / 546 / 1,504 | 5,243 | 2.15, 4.30 |
| c64 | 1xDEP2 + DEP8 Mono (10), ATOM main + overlays | **493.5** (+14.5%) | **53,777** (+23.0%) | 286.4 (+28.5%) | **278** (−62%) | 146 / 352 / 1,209 | 12,561 | 1.18, 6.18 |
| c256 | 1xDEP2 + DEP8 (10), **upstream** | **305.7** (+15.0%) | **186,648** (+22.1%) | 144.2 (−8.0%) | 414 (+32%) | 290 / 703 / 2,510 | 44,230 | 4.74, 10.7 |
| c512 | 2xDEP2 + DEP8 (12), **older stack** (local tree) | 227.3 (+1.2%) | 283,900 (+0.4%) | 122.9 (+10.8%) | 447 (−20%) | 332 / 711 / 2,541 | 83,930 | 12.73, 14.94 |
| c512 | 2xDEP2 + DEP8 (12), upstream, **estimate, not run** | ≈258.5 | ≈291,000 | – | – | – | – | – |
| c768 | 2xDEP2 + DEP8 (12), **upstream** | **214.1** (+10.2%) | **422,032** (+7.0%) | 92.0 (old: not computed) | **774** (−66%) | 501 / 1,191 / 7,407 | 125,115 | 19.3, 15.3 |
| c1280 | 3xDEP2 + DEP8 D-EPLB (14), **upstream** | **154.3** (+14.3%) | **561,769** (+7.2%) | 72.1 (+72.5%) | **925** (−50%) | 618 / 1,384 / 7,773 | 196,456 | 40.3, 20.7 |
| c2048 | 2xDEP4 + DEP8 D-EPLB (16), **upstream** | **101.3** (+21.0%) | **686,871** (+6.6%) | 40.2 (+6.6%) | 1,819 (+3.8%) | 1,274 / 2,911 / 13,208 | 283,742 | 84.4, 31.1 |

Old-recipe values used: c1 1300.0 / 2,835 / 353.8 / 306; c2 1049.4 / 3,156 /
362.7 / 261; c4 1043.8 / 3,839 / 376.1 / 228; c8 927.6 / 6,189 / 467.1 / 196;
c16 753.8 / 10,754 / 378.0 / 198; c32 602.7 / 22,691 / 252.6 / 445; c64 431.0 /
43,709 / 222.8 / 728; c256 265.8 / 152,884 / 156.7 / 314; c512 224.7 / 282,778 /
111.0 / 559; c768 194.2 / 394,524 / – / 2,251; c1280 135.0 / 524,189 / 41.8 /
1,855; c2048 83.7 / 644,264 / 37.7 / 1,753.

The c512 upstream estimate [estimate]: interpolating linearly in concurrency
between the upstream c256 (305.7 / 186.6K) and c768 (214.1 / 422.0K) points
gives 259.9 / 304.3K; scaling that by where the older-stack c512 sat against
the same interpolation of its older-stack neighbours (x 0.995, y 0.956) gives
258.5 / 291K. Applying the neighbours' upstream gains to the older c512 instead
gives 255-261 / 290-291K. No c512 run on the upstream stack exists.

The upstream stack against the earlier runs of the same layouts [measured]
(same pair of nodes, same client; "local" = local ATOM tree with local aiter
overlays):

| Point | Arm | x | y_SA | TTFT mean (ms) | D step (ms) | P busy (vs 46K tok/s/instance) |
|---|---|---|---|---|---|---|
| c256 | local tree, R16 P overlay (12-03) | 266.0 | 182.4K | 496 | 12.7 | 0.60 |
| c256 | **upstream** | **305.7** | **186.6K** | 414 | 10.7 | 0.61 |
| c768 | local tree, no shared_in (12-02) | 190.7 | 411.7K | 890 | 17.4 | 0.85 |
| c768 | local tree, D shared_in on the small route only (12-04) | 199.2 | 416.3K | 764 | 16.5 | 0.86 |
| c768 | **upstream** | **214.1** | **422.0K** | 774 | 15.3 | 0.87 |
| c1280 | local tree + D-side EPLB, no shared_in (12-04) | 137.0 | 541.7K | 946 | 24.1 | 0.88-0.90 |
| c1280 | local tree + D-side EPLB + D shared_in small (12-04) | 144.3 | 551.0K | 926 | 22.3 | 0.90-0.91 |
| c1280 | **upstream** | **154.3** | **561.8K** | 925 | 20.7 | 0.91-0.93 |
| c2048 | local tree + D-side EPLB (12-04) | 93.7 | 667.9K | 1,792 | 34.8 | – |
| c2048 | ATOM main + #4177 + #4178 with local aiter overlays (12-04) | 95.3 | 674.2K | 1,747 | 33.3 | 0.98-0.99 |
| c2048 | **upstream** | **101.3** | **686.9K** | 1,819 | 31.1 | 1.00-1.01 |

What the upstream stack changed: the D step is 7% shorter at c768, c1280 and
c2048 and 16% at c256, with 5-14% fewer rows per rank [measured]; this raises x
and y at every point. The likely source is aiter main's MegaMoE (in a
single-node D test its a8w4 decode was about 10% faster than the older overlay
[measured]; attribution of the end-to-end gain [estimate]). P on aiter's native redundant layouts instead of the
local overlay: TTFT equal at c1280 (925 vs 926 ms), +1% at c768, −17% at c256,
+4% at c2048 where P is now fully busy (1.00-1.01).

Public B300 Dynamo reference (same y formula): c768 214.1 / 420.2K, c1280
175.4 / 576.6K, c2048 120.5 / 738.1K. Here: c768 100% of B300 x / 100% of y,
c1280 88% / 97%, c2048 84% / 93%.

**Trade-offs to know before submitting.**

- c1-c64: shrinking P from DEP4 to one DEP2 buys about +20% y per GPU at the same x.
- c256 (one DEP2 P, 10 GPUs): +15% x and +22% y over the old c256, but TTFT mean +32% and P90 E2E −8% (P busy 0.61 instead of about 0.33 with the old P 2x DEP2). If SA's comparison weights E2E interactivity, the old c256 (P 2x DEP2, 12 GPUs) is the E2E-better point; both are on the ladder.
- c512 keeps the old shape and was not re-run on the upstream stack; its gain is TTFT (−20%) and P90 E2E (+11%) from P #9116 and the absence of Store `-800`. Since c256 and c768 gained 7-15% x on the upstream stack, c512 is expected to gain too: about 258.5 / 291K on the upstream stack [estimate, not run; see above].
- c768: D without EPLB. The D-side EPLB at 20-22 rows/rank cost x (186.1 with it vs 190.7 without, older stack).
- c1280/c2048: the D-side EPLB is part of the gain (c1280: +1.9% x on the older stack before shared_in; c2048: x +12% over the old recipe on the local tree).
- P is the limit from c1280 on (busy 0.91-0.93 at c1280, 1.00-1.01 at c2048); anything that slows P shows up in TTFT and y there first.

## 3. Software: versions and differences

### 3.1 Versions

| Component | Upstream target | Measured |
|---|---|---|
| Image | `rocm/atom-dev:nightly_202612011644` + aiter main FlyDSL mount (§0); later nightlies not measured | c256-c2048 and c64: `rocm/atom-dev:nightly_202612011644` (image id `5d435452f283`, aiter `3a124681d`, triton 3.9). c1-c32, c512: `rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab9398…` (aiter `7ecd46b07`, flydsl 0.5.3) |
| ATOM | until the #4087 fix: `394e4e915` + #3877 + #4177 + #4178 (as measured); after: main with #4177, #4178 and the fix | c256-c2048: `394e4e915` + #3877 `21fcad08a` + #4177 `d6e93984c` + #4178 `d520e6e9a` (cherry-picked, no other change). c64: `394e4e915` + #4177 `bca9b0501` + #4178 `87d5e466a` (earlier heads, merged; no #3877). c1-c32: Mono branch `697a3bb` (#4032, merged 12-04 at a later head); c2-c32 P also mounted a local `atom/utils/numa_utils.py` (UUID-based NUMA binding). c512: local tree (`de7d8ec1c` + local switches, local `mooncake_connector.py` and `numa_utils.py`) |
| aiter MegaMoE (FlyDSL) | aiter main ≥ `ab1d4e690` | c256-c2048: aiter main `ab1d4e690` `aiter/ops/flydsl` + `aiter/aot/flydsl`. c64: #9116 `1a354e242` overlays + local P tune switch. c2-c16: P #9116 `3815e37e5`; c1, c32: #8806; c512: P #9116 `1a354e242` + local redundancy/tuning patches, D aiter main `4122ef51` |
| aiter GEMM / mhc | image's aiter | c256-c2048: the image's (no snapshot). c1-c64, c512: a local 5-file snapshot (tuned GEMM CSVs, `bmm_a8w8_mxscale_gfx950.py`, `gemm_op_a8w8.py`, `mhc.py`) |
| Mooncake | patched build (§3.4) mounted over the image's `.so` | v2 (flush re-kick) at c64-c2048 except c512; v1 at c1-c32 and c512 |
| Router | atomesh (ATOM repo) | late-November main build (c256-c2048, c512); frozen 11-18 build (c1-c32) |

### 3.2 Main commits after the measured base

Main moved from `394e4e915` to `73442a394` (12-04 22:59 BJ). The measured
tree already carries #3877. The other commits that touch the measured path
were **not measured with this recipe**:

- #4087 (DP decode warm-up): **breaks D start-up**, see §0.
- #4119 (Mooncake block runs as one RDMA descriptor, default, no flag) and #4114 (D receive writes only owned pages, default). Measured together as open PRs on an older stack: c64 TTFT mean −16% with x/y flat; c2048 equal for the first 41 minutes, then three unexplained P-wide stalls (whole run y −2.1%, TTFT +47%; the stalls coincided with Store evictions and `-800` retires, not isolated) [measured, old stack].
- #4205 (DSpark draft window rows), #4001 and #4221 (Mono TP8 kernels and step begin), #3902 (Store state tier), #4140 (PP producer).
- #2616 (shared expert kept unfused on MegaMoE's MoRI dispatch) applies to the gfx1250 `ATOM_MORI_V2` path, not to gfx950 MegaMoEV2 [source]; with #4178 it passed a P DEP2 R=32 start-up and GSM8K check [measured].

### 3.3 Differences between the measured runs and an upstream deployment

| # | Item | Measured | Upstream | Effect |
|---|---|---|---|---|
| U1 | ATOM #4087 | not in the measured tree (`394e4e915` base) | on main since 12-04; D (and any non-producer DSpark DEP server) fails at start-up warm-up until the fix merges | Use the measured tree until then (§0). After the fix, main also brings the §3.2 commits: re-validate before quoting numbers |
| M1 | Mooncake `-800` fix v2 | mounted in every P, D, Store master and owner (`MC_RDMA_RETIRE_ON_FLUSH=1 MC_RDMA_QP_ERR_WATCHDOG_MS=1000 MC_RDMA_FLUSH_REKICK_MS=1000`) | not upstream (§3.4) | none while the fabric is clean (the four upstream runs: 0 re-kicks, 0 `-800`); otherwise see §3.4 and §5.8 |

The measured commands also set a few variables that the measured ATOM tree
does not read; they are dropped from §5 (§5.2). For c256-c2048 nothing else
differs; for the older points see §3.6.

### 3.4 Not upstream: patched Mooncake (`-800` fix)

- **Problem.** On the AMD Pensando (ionic) NICs, a P-side Store client's RC
  QP occasionally enters ERR after RDMA ACK timeouts. Stock Mooncake
  (image `206d6340`, same logic on Mooncake main of 12-02) treats the
  resulting `IBV_WC_WR_FLUSH_ERR` completions as normal and never retires the
  endpoint, so every later transfer on that client→owner path fails at once
  with `TRANSFER_FAIL` (`-800`) until the process restarts. Seen on the old
  recipe's c768 (P0 for the whole window: y −4.2%, TTFT 2.5x vs a clean run)
  and c1280 (24 minutes). [measured]
- **v1 patch** (`qp-err-recovery.diff`): retire the endpoint on an unexpected
  flush (`MC_RDMA_RETIRE_ON_FLUSH=1`) plus a QP-state watchdog
  (`MC_RDMA_QP_ERR_WATCHDOG_MS=1000`). Remaining defect: ionic can lose the
  flush completions of WRs already posted; on 12-04 (c1280, D-EPLB run) 192
  WRs never completed → `finishDestroy timed out`, a 60 s batch timeout, 33
  `-800`, 38 requests with 41-75 s TTFT, 33 load slots quarantined. [measured]
- **v2 patch** (`qp-err-recovery-v2.diff` = v1 + flush re-kick,
  `MC_RDMA_FLUSH_REKICK_MS=1000`): a retired endpoint with outstanding WRs is
  moved to ERR again every second, which makes ionic flush them. On the c2048
  main-stack run it fired once (20:22 BJ: 202 outstanding WRs, cleared after
  one kick in 1.7 s, 0 `-800`, TTFT mean of that minute 1.50 s). On the four
  12-05 upstream-stack runs it was mounted and never needed (clean retires
  only, no re-kick, 0 `-800`). [measured]
- Build: Mooncake `206d6340` (the images' version) + the v2 diff, production
  cmake options, built in a CPU-only container from the 11-24 image; unit
  tests flush-rekick 5/5, endpoint state 10/10, posted FIFO 9/9. The 11-24 and
  12-01 images ship the same stock Mooncake `.so`, so one build mounts on
  both. The patch and the built `engine` / `_store` modules are available on
  request. The fix is being upstreamed to Mooncake (not merged yet).
- Mount it in **every** P, D, Store master and Store owner container, with
  `MC_RDMA_RETIRE_ON_FLUSH=1 MC_RDMA_QP_ERR_WATCHDOG_MS=1000 MC_RDMA_FLUSH_REKICK_MS=1000`.
  Check after start that each process maps it (`/proc/<pid>/maps` dev:inode =
  the mounted file, or a checksum of the mapped path against the build).

### 3.5 Which point needs what

`✓` = needed as measured; `–` = not used.

| Conc | #4177 a4w4 | #4178 D EPLB | aiter main ≥ `ab1d4e690` FlyDSL (#9116, #9148) | Mono (main, #4032) | Tree without #4087 (until fixed) | Mooncake v2 (local) |
|---|---|---|---|---|---|---|
| c1 | – | – | – (measured with #8806 A8W4 overlay) | ✓ P and D | – (TP8 D has DP 1) | ✓ |
| c2-c16 | – | – | ✓ P (measured with #9116 overlay) | ✓ | – (TP8 D has DP 1) | ✓ |
| c32 | – | – | – (measured with #8806 overlay) | ✓ | – (TP8 D has DP 1) | ✓ |
| c64 | – | – | ✓ P and D (measured with #9116 overlay) | ✓ (D DEP8 Mono) | ✓ | ✓ |
| c256, c512, c768 | ✓ P and D | – | ✓ P (native R=32) and D | – | ✓ | ✓ |
| c1280 | ✓ | ✓ D | ✓ P (R=32) and D (R=8) | – | ✓ | ✓ |
| c2048 | ✓ | ✓ D | ✓ P (native R=64) and D (R=8) | – | ✓ | ✓ |

### 3.6 Commands in §5 against the commands that ran

Checked field by field on 12-05 (server flags, every `-e`, every mount, EPLB
JSON, Store size / owners / NICs / NUMA, P `rdma_devices`, ports, API servers,
image) against the docker commands each point executed. For c256, c768, c1280
and c2048 the §5 commands are the executed ones except for the three unread
variables and the unused profiler flag below. Everything else that differs:

| Point | Field | Ran | §5 | Why |
|---|---|---|---|---|
| all | `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20`, `ATOM_DSV41_MOE_FP8_ACTIVATIONS=0`, `ATOM_GPU_UUID_ORDER=<8 UUIDs>` | set | dropped | no reader in the measured trees or in main `73442a394` [source: grep] |
| c2-c2048 D | `--torch-profiler-dir` | set | dropped | the profiler was never triggered |
| c1 | P `ATOM_PD_EARLY_HANDOFF` | 1 | 1 (L1 overrides `p_env`) | as measured; every other point ran 0 |
| c1-c32 | Mooncake | v1 build, no `MC_RDMA_FLUSH_REKICK_MS` | v2 with it | recommendation; v2 was not run at these points |
| c1-c32 | ATOM / aiter / image | Mono branch `697a3bb`, 11-24 image, aiter overlays + GEMM snapshot; c2-c32 P a local `numa_utils.py` | `SRC_MNT` of §5.1 (upstream form) | older stack, not reproducible from upstream; re-validate (§7) |
| c1-c32 | ports | D on `BASE+500`, Store on `BASE+70..72` | D `BASE+100`, Store `BASE+570..572` | port numbers only |
| c64 | P `mooncake_store.owner_rdma_devices` | not set | not set | was `rdma7` in the previous revision of this recipe; corrected |
| c64 | Store containers `MC_RDMA_NOTIFY_ENABLED` | 0 | 0 | was unset in the previous revision; corrected |
| c64 | aiter | #9116 `1a354e242` overlays, P `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`, GEMM snapshot | aiter main FlyDSL mount, no switch | upstream form; c64 was not re-run on it |
| c512 | P env | `AITER_MEGA_EP2_REDUNDANT=1`, `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1` | not set | local aiter switches; upstream P uses aiter's native EP2 R=32 layout |
| c512 | D env | `ATOM_MEGA_CAPTURE_LARGE=1` | not set | local switch; no reader in main |
| c512 | ATOM / aiter / Mooncake / image | local tree (+ local `mooncake_connector.py`, `numa_utils.py`), aiter overlays, Mooncake v1, 11-24 image | upstream stack, the c768 command | c512 not run on the upstream stack [estimate, §2] |
| ingress | keep-alive / timeout flags | `--max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200` | listed in §5.5 | were missing from the previous revision |

## 4. InferenceX KV-offload rule

Rule: the KV DRAM pool may run only on servers that also run inference
workers; per server at most 3 TB x (GPUs used on that server / 8) on MI355X.
**On SA, put every Store owner on a P or D node of the deployment. Do not use
a dedicated Store host** (the old recipe's c512-c2048 did; that is not
compliant). The Store master holds no KV and may sit on either node.

| Conc | Server: GPUs used → allowance | Store on that server | OK |
|---|---|---|---|
| c1 | P node: 2 → 0.75 TB | 256 GiB (0.27 TB) | ✓ |
| c2-c64 | P node: 2 → 0.75 TB (master on the D node) | 256 GiB (0.27 TB) | ✓ |
| c256 | P node: 2 → 0.75 TB | 256 GiB (0.27 TB) | ✓ |
| c512, c768 | P node: 4 → 1.5 TB | 1 TiB (1.10 TB) | ✓ |
| c1280 | P node: 6 → 2.25 TB; D node: 8 → 3 TB | 1 TiB + 1 TiB | ✓ |
| c2048 | P node: 8 → 3 TB; D node: 8 → 3 TB | 1 TiB + 1 TiB | ✓ |

Do not raise c768 to 1.36 TiB on a 4-GPU P node: on 12-02 that failed to
allocate (THP, large page cache) and fell back to 1 TiB; at 1 TiB c768 starts
evicting after about 60 minutes with 96.8% prompt-cache hits.

## 5. Deployment

### 5.1 Assets and variables

```bash
IMAGE=rocm/atom-dev:nightly_202612011644   # as measured; see §0 before using a later nightly
MODEL=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
MODEL_VIEW=<checkpoint config/tokenizer dir; weights link into /model-weights>   MODEL_WEIGHTS=<safetensors dir>
CACHE=<persistent per-image cache dir: aiter-jit (seeded from the image), atom, mori>
P_HOST=<P node IP>  D_HOST=<D node IP>
MC_BUILD=<dir with the patched engine/_store .so (§3.4)>
# ATOM: until the #4087 fix merges, ATOM main 394e4e915 + #3877 (21fcad08a) + #4177 + #4178 cherry-picked
#       (the measured tree); afterwards main with #4177, #4178 and the fix (§0).
ATOM_SRC=<ATOM checkout>
AITER_SRC=<aiter main checkout at or after ab1d4e690>
SRC_MNT=(-v $ATOM_SRC:/app/ATOM
  -v $AITER_SRC/aiter/ops/flydsl:/app/aiter-test/aiter/ops/flydsl:ro
  -v $AITER_SRC/aiter/aot/flydsl:/app/aiter-test/aiter/aot/flydsl:ro)
# Physical GPU UUIDs of a node, in PCI order (run on that node); select GPUs by UUID, never by HIP index.
GPU_UUIDS=$(python3 -c "import subprocess,re; o=subprocess.check_output(['rocm-smi','--showuniqueid']).decode(); u={int(m.group(1)):'GPU-%016x'%int(m.group(2),16) for m in re.finditer(r'GPU\[(\d+)\]\s*:\s*Unique ID: 0x([0-9a-f]+)',o)}; print(','.join(u[i] for i in sorted(u)))")
uuids() { echo $GPU_UUIDS | cut -d, -f$1; }   # uuids 1-2 = physical GPUs 0-1
```

These are exactly the mounts of the measured c256-c2048 runs (FlyDSL kernels
are Python + JIT, so aiter main's FlyDSL directories run on the 12-01 image;
every other aiter op is the image's). Once an image ships ATOM with #4177,
#4178 and the #4087 fix plus aiter ≥ `ab1d4e690`, `SRC_MNT=()` [not measured].
Keep one `CACHE` per image + aiter: a JIT cache from another aiter build
recompiles inside the window.

The RDMA library mounts, `MC_GID_INDEX=1` and `MOONCAKE_DISABLE_HIP_DMABUF=1`
match our test cluster's AMD Pensando (ionic) NICs `rdma0`-`rdma7` (rail i next to GPU i);
adjust to SA's fabric.

### 5.2 Common pieces

```bash
RDMA_MNT=(--device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro)
MCSP=/opt/venv/lib/python3.12/site-packages/mooncake
MC_MNT=(-v $MC_BUILD/engine.cpython-312-x86_64-linux-gnu.so:$MCSP/engine.cpython-312-x86_64-linux-gnu.so:ro
        -v $MC_BUILD/_store.cpython-312-x86_64-linux-gnu.so:$MCSP/_store.cpython-312-x86_64-linux-gnu.so:ro)
MC_ENV=(-e MC_RDMA_RETIRE_ON_FLUSH=1 -e MC_RDMA_QP_ERR_WATCHDOG_MS=1000 -e MC_RDMA_FLUSH_REKICK_MS=1000)
COMMON_ENV=(-e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 -e ATOM_MOONCAKE_MATCHED_RAILS=auto
  -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0
  -e ATOM_FRONTEND_PREFIX_HASH=1 -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184
  -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN)
COMMON_ARGS=(--model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 --method dspark --num-speculative-tokens 5
  --state-checkpoint-interval-tokens 8192 --spec-decode-acceptance-length 3.51)
TAIL_ARGS=(--cudagraph-mode FULL --level 3 --disable-uvicorn-access-log --index-cache-dtype fp4
  --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}')
DEP_ARGS=(--enable-dp-attention --enable-expert-parallel --moe-backend mega --all2all-backend high-throughput)
P_ARGS=("${DEP_ARGS[@]}" --dp-load-balance share_cache --long-prefill-token-threshold 8192)
D_DEP_ARGS=("${DEP_ARGS[@]}" --dp-load-balance least_requests)
P_CG='[1,2,4,8,16,24,32,48,64,96,128]'
D_CG_MONO='[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]'
D_CG_81='[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,68,72,76,80,84,85,88,92,96,100,104,108,112,116,120,124,128]'

# run_atom NAME HOST PORT ROLE TP SEQS CG [extra server args...]; uses the arrays XENV (env) and SRC_MNT
run_atom() {
  local name=$1 host=$2 port=$3 role=$4 tp=$5 seqs=$6 cg=$7; shift 7
  local kvrole=kv_producer mbt=(); [ $role = D ] && { kvrole=kv_consumer; mbt=(--max-num-batched-tokens 1024); }
  docker run -d --name $name --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288 \
    --cap-add=IPC_LOCK --security-opt=seccomp=unconfined --device /dev/kfd --device /dev/dri \
    --group-add video --group-add render "${RDMA_MNT[@]}" \
    -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
    -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
    "${SRC_MNT[@]}" "${MC_MNT[@]}" "${COMMON_ENV[@]}" "${XENV[@]}" "${MC_ENV[@]}" \
    -e ATOM_HOST_IP=$host -e ATOM_DP_MASTER_PORT=$((port + 2)) -e ATOM_DP_BASE_PORT=$((port + 10)) \
    $IMAGE python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" \
    --server-port $port -tp $tp --data-parallel-master-ip $host \
    --data-parallel-master-port $((port + 2)) --data-parallel-base-port $((port + 10)) \
    --max-num-seqs $seqs "${mbt[@]}" \
    --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"$kvrole\", \"proxy_ip\": \"$host\", \"handshake_port\": $((port + 20)), \"protocol\": \"rdma\"}" \
    --cudagraph-capture-sizes "$cg" "${TAIL_ARGS[@]}" "$@"
}
# p_env STORE_MASTER_IP STORE_NICS [OWNER_NICS]: P env every point shares (sets XENV; P runs on $P_HOST)
p_env() {
  local kvx="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$1:$STORE_RPC\",\"mooncake_store.metadata\":\"http://$1:$STORE_HTTP/metadata\",\"mooncake_store.rdma_devices\":\"$2\"${3:+,\"mooncake_store.owner_rdma_devices\":\"$3\"}}"
  XENV=(-e OFFLOAD_LOAD_WORKERS=1 -e ATOM_PD_EARLY_HANDOFF=0
        -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store
        -e ATOM_KV_OFFLOAD_EXTRA_CONFIG=$kvx -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824
        -e MC_TCP_BIND_ADDRESS=$P_HOST -e ATOM_PROMPT_IDS_B64=1)
}
D_ENV0=(-e ATOM_ENABLE_PREFILL_DELAYER=0 -e MC_NUM_QP_PER_EP=1 -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
# c256-c2048 additions (A4W4 MegaMoE, Store transfer timeout, no RDMA notify)
HC_PENV=(-e MC_TRANSFER_TIMEOUT=300 -e ATOM_MEGA_MOE_QUANT=a4w4 -e ATOM_EPLB_MAX_REBALANCES=1 -e MC_RDMA_NOTIFY_ENABLED=0)
HC_DENV=(-e MC_TRANSFER_TIMEOUT=300 -e ATOM_MEGA_MOE_QUANT=a4w4 -e MC_RDMA_NOTIFY_ENABLED=0)
# D-side EPLB (#4178), c1280 and c2048 only; ARMF = 3000 (c1280) / 8000 (c2048)
d_eplb_env() { XENV+=(-e ATOM_EPLB_DECODE_STATS=1 -e ATOM_EPLB_DECODE_ARM_TOKENS=20000000 -e ATOM_EPLB_DECODE_ARM_FORWARDS=$1
                      -e ATOM_EPLB_MAX_REBALANCES=1 -e ATOM_EPLB_DECODER_LAYERS=1); }
D_EPLB_ARGS=(--enable-eplb --eplb-config '{"load_window_size": 1000, "rebalance_interval": 4000, "num_redundant_experts": 8}')
p_eplb() { echo "{\"load_window_size\":128,\"rebalance_interval\":4096,\"num_redundant_experts\":$1}"; }
wait_p() { until [ "$(docker logs atom-P$1 2>&1 | grep -c 'Mooncake KV registration complete')" -ge $2 ]; do sleep 5; done; }
```

Dropped from every measured command (c1-c2048) because neither the measured
ATOM trees nor main up to `73442a394` read them [source: grep of the measured
upstream tree and of main, 12-05]:
`ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20`, `ATOM_DSV41_MOE_FP8_ACTIVATIONS=0`,
`ATOM_GPU_UUID_ORDER=<all eight UUIDs>`; also D's `--torch-profiler-dir` (the
profiler was never triggered). The local switches of earlier runs
(`ATOM_MEGA_CAPTURE_LARGE`, `ATOM_MEGA_SHARED_IN_ROUTES`, `ATOM_EPLB_PLACEMENT_DUMP`,
`AITER_MEGA_EP2_REDUNDANT`, `AITER_MEGA_EP2_LARGE_TUNE`, `AITER_MEGA_EP4_A4W4_T8985`)
were not set in the c256, c768, c1280 and c2048 runs and are not needed. The
older c512 run set `AITER_MEGA_EP2_REDUNDANT`, `AITER_MEGA_EP2_LARGE_TUNE` (P)
and `ATOM_MEGA_CAPTURE_LARGE` (D), and c64 set `AITER_MEGA_EP2_LARGE_TUNE` (P)
(§3.6).

### 5.3 Mooncake Store

Templates (one directory per process, mounted at `/side`). `store_collapse.c`
and `boot.py` are the old recipe's (THP collapse preload, unchanged). The owner
retries a failed 1 GiB segment up to 120 times, 15 s apart.

```bash
mkdir -p $STORE_DIR/tpl
cat > $STORE_DIR/tpl/master.py <<'EOF'
import subprocess,signal,threading,pathlib
r=pathlib.Path('/side'); stop=threading.Event(); signal.signal(signal.SIGTERM,lambda *_:stop.set()); signal.signal(signal.SIGINT,lambda *_:stop.set())
f=(r/'master.log').open('w'); p=subprocess.Popen(['mooncake_master','--rpc_address=MASTER_IP','--rpc_port=MPORT','--enable_http_metadata_server=true','--http_metadata_server_host=MASTER_IP','--http_metadata_server_port=HPORT','--metrics_port=XPORT'],stdout=f,stderr=subprocess.STDOUT)
try:
 while not stop.wait(2):
  if p.poll() is not None: raise RuntimeError('master exited '+str(p.returncode))
finally:p.terminate();p.wait(timeout=20)
EOF
cat > $STORE_DIR/tpl/owner.py <<'EOF'
import json,pathlib,signal,threading,time,hashlib,os
from mooncake.store import MooncakeDistributedStore
r=pathlib.Path('/side');stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set());s=MooncakeDistributedStore(); allocated=0
try:
 assert s.setup('OWNER_IP','http://MASTER_IP:HPORT/metadata',0,16*1024**2,'rdma','OWNER_NIC','MASTER_IP:MPORT')==0
 for i in range(CAPACITY_GIB):
  if stop.is_set():raise RuntimeError('stopped allocation')
  for k in range(120):
   result=s.allocate_and_mount_segment(1024**3,'rdma','OWNER_NIC')
   if result['ret']==0 and result['allocated_size']==1024**3:break
   print('alloc retry',allocated,k,result,flush=True);time.sleep(15)
   if stop.is_set():raise RuntimeError('stopped allocation')
  assert result['ret']==0 and result['allocated_size']==1024**3,result
  allocated+=1;(r/'progress.json').write_text(json.dumps({'allocated_gib':allocated,'target_gib':CAPACITY_GIB,'owner':'OWNER_HOST','utc':time.time()}))
 payload=b'LC-STORE-'+b'OWNER_HOST'+bytes(range(256))*16384;key='native-readiness-OWNER_HOST-SPECNAME';assert s.put(key,payload)==0;got=s.get(key);assert got==payload
 (r/'ready.json').write_text(json.dumps({'allocated_gib':allocated,'cpu_roundtrip':True,'sha256':hashlib.sha256(got).hexdigest(),'pid':os.getpid(),'master':'MASTER_IP:MPORT','owner':'OWNER_HOST','device':'OWNER_NIC'}))
 while not stop.wait(10):assert s.get(key)==payload
finally:(r/'ready.json').unlink(missing_ok=True);s.close()
EOF
# + store_collapse.c and boot.py: copy verbatim from the old recipe (Setup section).

# store_run NAME SIDE_DIR SCRIPT [extra docker args...]
store_run() {
  local n=$1 side=$2 sc=$3; shift 3
  docker run -d --name $n --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288 \
    --cap-add=IPC_LOCK --security-opt=seccomp=unconfined "${RDMA_MNT[@]}" -v $side:/side \
    -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
    -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
    -e MOONCAKE_DISABLE_HIP_DMABUF=1 $STORE_NOTIFY_ENV "${MC_ENV[@]}" "${MC_MNT[@]}" "$@" \
    --entrypoint python3 $IMAGE -u /side/$sc
}
# store_owner HOST_IP NIC GIB [--cpuset-mems N]   (run on that host)
store_owner() {
  local ip=$1 nic=$2 gib=$3; shift 3; local d=$STORE_DIR/owner-$nic; mkdir -p $d
  for f in owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_IP/$ip/g; s/OWNER_HOST/$ip-$nic/g; s/OWNER_NIC/$nic/g; s/CAPACITY_GIB/$gib/g; s/SPECNAME/sa/g" \
        -e "s/MASTER_IP/$STORE_MASTER_IP/g; s/HPORT/$STORE_HTTP/g; s/MPORT/$STORE_RPC/g" $STORE_DIR/tpl/$f > $d/$f
  done
  store_run store-owner-$nic $d boot.py "$@"
}
store_master() {  # run on the master host
  local d=$STORE_DIR/master; mkdir -p $d
  sed -e "s/MASTER_IP/$STORE_MASTER_IP/g; s/MPORT/$STORE_RPC/g; s/HPORT/$STORE_HTTP/g; s/XPORT/$STORE_METRICS/g" $STORE_DIR/tpl/master.py > $d/master.py
  store_run store-master $d master.py
}
```

`STORE_NOTIFY_ENV` is empty at c1-c32 and `-e MC_RDMA_NOTIFY_ENABLED=0` at
c64-c2048 (as measured; at c64 only the Store containers had it, not P or D).
`STORE_RPC=$((BASE+570)) STORE_HTTP=$((BASE+571)) STORE_METRICS=$((BASE+572))`
(the c1-c32 runs used `BASE+70..72`; only the port numbers differ).

**NIC rule.** A P instance's `mooncake_store.rdma_devices` and the Store
owners' NICs on the same node are disjoint wherever the node has spare NICs
(c256-c1280 below). c2048 uses all eight P-node NICs for P, so its two P-node
owners share rdma3 and rdma7 with P (as measured).

**Before the Store**: drop the node's page cache for large files with
`posix_fadvise(POSIX_FADV_DONTNEED)` over the model weights and other large
files (privileged `drop_caches` was not available on our cluster), and check
`MemFree` per NUMA node covers the owners pinned there. **After it**: wait
until every owner wrote `ready.json` (all GiB mounted) and the host's memory
PSI (`/proc/pressure/memory` some and full avg10) read 0 twice; only then start
P.

### 5.4 Server configurations

Port layout: `BASE=26000` (every port below 32768, see §5.8). P instance `i`
on `BASE + 100*(i+1)`, D on `BASE + 100` of the D node; DP master +2, DP base
+10, P/D handshake +20; router `BASE+30` (Prometheus +31), ingress `BASE+40`,
Store `BASE+570..572`. Measured bases: 24000 (c1-c64), 26000 (c512-c2048),
27000 (c256); the c1-c32 runs put D on `BASE+500` (DP master +502, base +510,
handshake +520) and the Store on `BASE+70..72` (port numbers only).

L1-L3 are written for the upstream stack (`SRC_MNT` of §5.1, Mooncake v2). The
c1-c64 numbers of §2 were measured on the older stacks of §3.1 with the same
server flags and variables except as listed in §3.6; these commands themselves
were not run on the upstream stack [not measured].

**L1, c1 (Mono, TP8 D, one sequence).** P node also runs the Store master and owner.

```bash
STORE_NOTIFY_ENV=                                                              # c1-c32: no NOTIFY variable on the Store (as measured)
STORE_MASTER_IP=$P_HOST; store_master; store_owner $P_HOST rdma3 256          # P node
p_env $P_HOST rdma4,rdma5 rdma3
XENV=("${XENV[@]/ATOM_PD_EARLY_HANDOFF=0/ATOM_PD_EARLY_HANDOFF=1}")            # c1 ran with early handoff on (as measured)
XENV+=(-e ROCR_VISIBLE_DEVICES=$(uuids 5-6))                                   # physical GPUs 4-5 (as measured)
run_atom atom-P0 $P_HOST $((BASE+100)) P 2 128 "$P_CG" "${P_ARGS[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_DISABLE_MORI_EP=1 -e ATOM_MONO_POLL_SLEEP_UNITS=4)  # D node
run_atom atom-D $D_HOST $((BASE+100)) D 8 1 '[1]' --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
```

**L2, c2 / c4 / c8 / c16, and c32 (Mono, TP8 D).** Same commands for all five.

```bash
STORE_NOTIFY_ENV=
STORE_MASTER_IP=$D_HOST; store_master                      # D node
STORE_MASTER_IP=$D_HOST; store_owner $P_HOST rdma7 256     # P node
p_env $D_HOST rdma0,rdma1 rdma7                            # owner_rdma_devices=rdma7 (as measured at c2-c32)
XENV+=(-e ROCR_VISIBLE_DEVICES=$(uuids 1-2))               # physical GPUs 0-1
run_atom atom-P0 $P_HOST $((BASE+100)) P 2 128 "$P_CG" "${P_ARGS[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_DISABLE_MORI_EP=1 -e ATOM_MONO_POLL_SLEEP_UNITS=16)
run_atom atom-D $D_HOST $((BASE+100)) D 8 64 "$D_CG_MONO" --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
```

D log must show `V4.1 mono decode on` / `mono draft on` on all eight ranks.

**L3, c64 (Mono, DEP8 MegaMoE D).** Store placed as L2 (master on the D node,
one 256 GiB owner on P-node rdma7), but with `MC_RDMA_NOTIFY_ENABLED=0` on the
Store containers and without `owner_rdma_devices` in P's Store config (as
measured).

```bash
STORE_NOTIFY_ENV="-e MC_RDMA_NOTIFY_ENABLED=0"
STORE_MASTER_IP=$D_HOST; store_master                      # D node
STORE_MASTER_IP=$D_HOST; store_owner $P_HOST rdma7 256     # P node
p_env $D_HOST rdma0,rdma1
XENV+=(-e ROCR_VISIBLE_DEVICES=$(uuids 1-2))
run_atom atom-P0 $P_HOST $((BASE+100)) P 2 128 "$P_CG" "${P_ARGS[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_MONO_POLL_SLEEP_UNITS=16)
run_atom atom-D $D_HOST $((BASE+100)) D 8 16 '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]' "${D_DEP_ARGS[@]}"
```

No EPLB at c1-c64 (P and D). MegaMoE runs A8W4 here (no `ATOM_MEGA_MOE_QUANT`).
The c64 main-stack row of §2 ran exactly this shape on main (P GPUs 0-1, D
DEP8 Mono, `--max-num-seqs 16`, capture 1-16; P and D both logged `V4.1 mono
decode on`; shared_in on for P and D; 0 compiles in the window), still with
#9116 `1a354e242` overlays, the local P tune switch `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`
(not upstream; upstream aiter ignores the variable) and the aiter GEMM snapshot mounted
(§3.1). It was not re-run on the upstream stack, so the `SRC_MNT` form of this
command is not what ran [not measured].

**H, c256-c2048.**

```bash
# start_p I TP GPUS(cut -f form) STORE_NICS R
start_p() {
  local I=$1 TP=$2 G=$3 NICS=$4 R=$5
  p_env $STORE_MASTER_IP $NICS
  XENV+=("${HC_PENV[@]}" -e ROCR_VISIBLE_DEVICES=$(uuids $G))
  run_atom atom-P$I $P_HOST $((BASE + 100 * (I + 1))) P $TP 128 "$P_CG" "${P_ARGS[@]}" \
    --enable-eplb --eplb-config "$(p_eplb $R)"
}
# start_d API_SERVERS ARM_FORWARDS(0 = no D-side EPLB)
start_d() {
  local API=$1 ARMF=$2 extra=()
  [ $API -gt 1 ] && extra+=(--api-server-count $API)
  XENV=("${D_ENV0[@]}" "${HC_DENV[@]}")
  [ $ARMF -gt 0 ] && { d_eplb_env $ARMF; extra+=("${D_EPLB_ARGS[@]}"); }
  run_atom atom-D $D_HOST $((BASE + 100)) D 8 128 "$D_CG_81" "${D_DEP_ARGS[@]}" "${extra[@]}"
}
STORE_NOTIFY_ENV="-e MC_RDMA_NOTIFY_ENABLED=0"

# c256: Store 4 x 64 GiB on the P node (master there); 1 P; D 1 API server
STORE_MASTER_IP=$P_HOST; store_master; for n in rdma4 rdma5 rdma6 rdma7; do store_owner $P_HOST $n 64; done
start_p 0 2 1-2 rdma0,rdma1 32; wait_p 0 2
start_d 1 0                                                         # D node

# c768 (as measured) and c512 (same command; c512 was measured only on the older stack, §3.6):
# Store 4 x 256 GiB on the P node (master there); 2 P; D 4 API servers
STORE_MASTER_IP=$P_HOST; store_master; for n in rdma4 rdma5 rdma6 rdma7; do store_owner $P_HOST $n 256; done
start_p 0 2 1-2 rdma0,rdma1 32
start_p 1 2 3-4 rdma2,rdma3 32; wait_p 0 2; wait_p 1 2
start_d 4 0

# c1280: Store 2 TiB, master on the D node; P-node owners on the two NICs no P uses, D-node owners on rdma3/rdma7
STORE_MASTER_IP=$D_HOST; store_master                                                            # D node
store_owner $P_HOST rdma6 512 --cpuset-mems 1; store_owner $P_HOST rdma7 512 --cpuset-mems 1     # P node
store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1     # D node
start_p 0 2 1-2 rdma0,rdma1 32
start_p 1 2 3-4 rdma2,rdma3 32
start_p 2 2 5-6 rdma4,rdma5 32; wait_p 0 2; wait_p 1 2; wait_p 2 2
start_d 4 3000

# c2048: Store 2 TiB, master on the D node, owners rdma3 (NUMA 0) + rdma7 (NUMA 1) on both nodes; 2 x DEP4 P
STORE_MASTER_IP=$D_HOST; store_master
store_owner $P_HOST rdma3 512 --cpuset-mems 0; store_owner $P_HOST rdma7 512 --cpuset-mems 1
store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1
start_p 0 4 1-4 rdma0,rdma1,rdma2,rdma3 64
start_p 1 4 5-8 rdma4,rdma5,rdma6,rdma7 64; wait_p 0 4; wait_p 1 4
start_d 4 8000
```

As measured, the router, ingress and client ran on the D node.

**D-side EPLB (#4178) rules.** `ATOM_EPLB_DECODE_STATS=1` makes every real
forward commit expert load (decode included) and advances the rebalance
schedule once per forward in which the DP group ran tokens.
`ATOM_EPLB_DECODE_ARM_TOKENS` / `_ARM_FORWARDS` hold the schedule until that
many real tokens / real-token forwards (whichever first), then drop the window
and start; with `ATOM_EPLB_MAX_REBALANCES=1` D learns once from serving
traffic and freezes. `ATOM_EPLB_DECODER_LAYERS=1` places all 40 layers
(decode load runs every layer); it only takes effect together with
`ATOM_EPLB_DECODE_STATS=1`. Requirements [source, #4178]:

- DP attention + EP over the same ranks (DEP8).
- An all-to-all MoE backend: MoRI (`--all2all-backend high-throughput` or `low-latency`) or `--all2all-backend rccl`. On the DP gather path (`--all2all-backend none`, MoRI unavailable, or `ATOM_DISABLE_MORI_EP=1`) EPLB start-up refuses the flag with an error naming the supported backends. Do not set `ATOM_DISABLE_MORI_EP=1` on an EPLB D.
- Mono decode is switched off under decode stats (`V4.1 mono decode off: EPLB decode statistics …` on every rank). Expected.
- aiter main (≥ `ab1d4e690`, includes #9148): the 392-expert (384 + 8) EP8 layout must be a fused layout, otherwise the 128-row decode capacity stays off and D is slower.
- The DSpark draft MoE gets no redundant slots at the measured head `d520e6e9a` (a default-path change of #4178 for any `--enable-eplb`). #4178's current head `d471c537b` keeps them for a draft layer whose shared expert is fused [source, not measured].
- Use it at c1280 and c2048 only. At c256-c768 (5-22 rows/rank) the redundant layout's own cost cancels the balance gain (c768, both without shared_in: x 186.1 with it vs 190.7 without); below c256 the warm-up is shorter than the arm point and the rebalance (~1.5 s migration) lands in the window.

### 5.5 Router, ingress, client

```bash
# atomesh router (ran on the D node; one --prefill per P instance in instance order)
atomesh launch --host $D_HOST --pd-disaggregation --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 --atom-pd-rank-mapping-policy none \
  --backend atom --model-path $MODEL --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $((BASE+30)) --prometheus-port $((BASE+31)) --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 \
  --prepare-workers 4 --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$((BASE+100)) [--prefill http://$P_HOST:$((BASE+200)) ...] --decode http://$D_HOST:$((BASE+100))
```

Encoding ingress and the AgentX client are the old recipe's: ingress with
`ATOM_FRONT_IDS_B64=1 ATOM_FRONT_SPLICE_BODY=1`, `--backend
http://$D_HOST:$((BASE+30)) --port $((BASE+40)) --processes 4 --workers 16 --queued 8192
--max-connections 8192 --max-keepalive-connections 2048 --timeout-keep-alive 600
--request-timeout 7200` (as measured at every point); client `aiperf profile --scenario inferencex-agentx-mvp
... --concurrency N --benchmark-duration 3600` against the ingress, all other
client flags unchanged.

### 5.6 Startup order and gates

1. Page cache drop (fadvise) on every Store node; Store master, then owners; Store gate: every owner `ready.json`, memory PSI some/full avg10 = 0 twice.
2. P instances; wait for one `Mooncake KV registration complete` per rank (`wait_p`). Then D. Both `/health` 200.
3. Router and ingress; startup gate: 32 parallel + 8 serial requests through the ingress, all 200.
4. Pre-warm until two consecutive passes add 0 FlyDSL/aiter compiles on every P and D. On a new image the first passes compile for minutes; the c2048 upstream run (fresh cache, first run of aiter main's FlyDSL kernels) still compiled P0 21 / P1 9 / D 16 kernels in the first minutes of the window, so warm up longer on a fresh cache.
5. Rail warm-up (`max_tokens` 1 rounds) until each P instance logs one `PD_RAIL_READY` per P rank x D NIC (14 per DEP2, 28 per DEP4) and no `Failed to register`.
6. D-side EPLB points: before the client, D must have **no** `EPLB gate @interval` / `EPLB rebalance #` line. The client's warm-up then arms D, D rebalances once and logs `EPLB stopped after` on all eight ranks. This must happen **before** the profiling window (measured upstream: c1280 froze 4.4 min, c2048 4.7 min before the window).
7. P EPLB: one rebalance per P instance during the client warm-up, then frozen (`ATOM_EPLB_MAX_REBALANCES=1`).
8. Client, full 3600 s. Watch P/D/Store logs for `-800` / `TRANSFER_FAIL` / `finishDestroy timed out` (expected 0).

### 5.7 Health checks (expected log lines)

| Where | Line | Points |
|---|---|---|
| every P/D process | patched Mooncake mapped (`/proc/<pid>/maps`), `MC_RDMA_FLUSH_REKICK_MS` in its env | all |
| P | `NUMA bind … gpu=… -> node N` and `Auto-selecting RDMA devices rdmaX… for GPU <PCI bus>` matching the GPUs given by UUID | all |
| P | `EPLB runtime initialized: … num_physical=416 ep_size=2` (DEP2, R=32) / `num_physical=448 ep_size=4` (DEP4, R=64) | c256-c2048 |
| P and D | `MegaMoEV2 … large-input route` (with #9148 the EPLB layouts also list `small-input capacities (256, 512)`) | c64-c2048 |
| P and D | no `MegaMoE: this AITER has no shared_in` warning (shared_in on; main prints no positive line) | c64-c2048 |
| TP8 Mono D | `V4.1 mono decode on`, `mono draft on` x8 | c1-c32 |
| DEP8 Mono D | `V4.1 mono decode on` x8 | c64 |
| D-EPLB D | `EPLB runtime initialized: layers=40 (0..39) num_logical=384 num_physical=392 ep_size=8`, `V4.1 mono decode off: EPLB decode statistics` x8, then during warm-up `EPLB stopped after` x8 | c1280, c2048 |
| non-EPLB D | 48 experts per rank, no EPLB line | c256-c768 |
| a4w4 | no error at the first MegaMoEV2 build; an aiter without a4w4 fails there | c256-c2048 |

### 5.8 Common failures

| Symptom | Cause | What to do |
|---|---|---|
| `TRANSFER_FAIL` / `error: -800` on a P rank's Store loads; `Failed to complete transfers after 60000 ms`; `finishDestroy timed out … outstanding WRs`; `CQ completion timeout diagnostic outstanding=N`; ATOM `quarantined N transfer slot(s)`; one P rank stops admitting for ~60 s; TTFT spikes of 40-75 s | Mooncake QP error on the Store path not recovered (§3.4) | Use the patched v2 build in every container. Without it there is no equivalent setting: watch for the lines above; if a rank keeps failing, restart that P instance (or the whole point) before the measured window, or rerun. Keep owner NICs disjoint from P store NICs where possible; keep `MC_RDMA_NOTIFY_ENABLED=0` and `MC_TRANSFER_TIMEOUT=300` (as measured; they do not fix it). Loads fall back to prefill, so output stays correct. |
| A server fails to bind its port, or P/D handshake / DP master connections fail intermittently | port in the ephemeral range: Linux hands out 32768-60999 for outgoing connections, and Mooncake opens many | Keep every listening port (server, DP master/base, handshake, router, ingress, Store) below 32768; the layout in §5.4 does. |
| Owner stuck in `alloc retry`, or memory PSI > 0, or later QP errors under memory pressure | page cache / THP fragmentation on the Store node | fadvise DONTNEED large files first, size the Store per §4 (no 1.36 TiB at c768), pin owners with `--cpuset-mems` to the NIC's NUMA node, start P only after the Store gate |
| `ImportError` for aiter `spec_verify_pick` or `q_nope_prestored_supported` at start | image older than the 12-01 nightly | use a newer image (§3.1) |
| D start-up error that `ATOM_EPLB_DECODE_STATS` needs an all-to-all backend | D on the DP gather path | `--all2all-backend high-throughput` (MoRI) or `rccl`; remove `ATOM_DISABLE_MORI_EP=1` |
| D `EPLB rebalance` inside the window; one ~1.5-2 s stall | warm-up shorter than the arm point | keep ARM_FORWARDS 3000 (c1280) / 8000 (c2048); check `EPLB stopped after` x8 before the window; do not use D-side EPLB below c1280 |
| FlyDSL/aiter compiles inside the window, TTFT spike in the first minutes | cold or foreign JIT cache | one persistent `CACHE` per image; pre-warm until 0 new compiles twice |
| P rank bound to the wrong NUMA node / NIC | GPUs selected by HIP index, or NICs not next to the GPUs | select GPUs by UUID in `ROCR_VISIBLE_DEVICES`; check the `NUMA bind` / `Auto-selecting RDMA devices` lines and the PCI buses |
| TTFT much higher than §2 with no errors | early handoff on (main's default) or P slower than measured | `ATOM_PD_EARLY_HANDOFF=0` on P; compare the P busy fraction with §2 (c1280 0.91-0.93, c2048 1.00 against 46K tok/s per instance) |
| D (or a single-node DEP server) fails during start-up warm-up with `ValueError: Tentative verification needs a prefix and sufficient window slack` | ATOM main with #4087 and without its fix | use the measured tree (`394e4e915` + #3877 + #4177 + #4178) or a main that has the fix (§0) |
| One D node consistently slower | node issue (one node of our pool was slow as D on every run) | screen SA nodes with a D-only step test (same D command, fixed load) before assigning D |

## 6. Correctness gate (GSM8K)

Run once per deployment (and after any image change), on the deployed P/D
pair, with **natural acceptance** (remove `--spec-decode-acceptance-length`
on P and D), through the router/ingress, and for D-EPLB points **after** D has
logged `EPLB stopped after` (learned placement):

```bash
lm_eval --model local-completions \
  --model_args model=$MODEL,base_url=http://$D_HOST:$((BASE+40))/v1/completions,num_concurrent=64,max_retries=3,tokenized_requests=False,tokenizer=/model-weights,trust_remote_code=True \
  --tasks gsm8k --num_fewshot 5 --limit 200
```

Gate (our choice): flexible-extract ≥ 0.93 on the 200-question run (measured
baselines 0.945-0.950, one SE ≈ 0.016). Between 0.92 and 0.93, rerun on the
full 1,319 questions and require ≥ 0.925.

GSM8K on the upstream stack was measured single-node (DEP8 or DEP2, natural
acceptance, aiter main `ab1d4e690` FlyDSL on the 12-01 image); a P/D GSM8K run
on the upstream stack has not been done [measured]:

| Stack / arm | 200q 5-shot | full 1,319 |
|---|---|---|
| upstream, #4177, DEP8, a8w4 (default) | 0.950 ± 0.015 | 0.9295 ± 0.0071 |
| upstream, #4177, DEP8, **a4w4** | **0.915 ± 0.020** | **0.9204 ± 0.0075** |
| upstream, #4178 D DEP8 R=8 decode stats (a8w4): before arming / after the freeze | 0.945 / 0.940 | – |
| upstream, #4178 P DEP2 R=32 + DSpark (a8w4): after the freeze; full set during learning | 0.945 | 0.9265 / 0.9303 |
| older aiter overlay, #4177 a4w4, DEP8, initial placement | 0.935 ± 0.018 (another run 0.925 ± 0.019) | – |
| older aiter overlay, #4178 learned placement (8 ranks frozen) | 0.950 ± 0.015 | – |
| P/D through the router, D after its rebalance (11-24 stack) | 0.950 / 0.955 | – |
| #4177 PR, DEP4, a8w4 vs a4w4 | – | 93.10% vs 93.10% |

**a4w4 on aiter main is at the gate boundary.** Single-node DEP8 a4w4 scored
0.915 on 200 questions and 0.920 on the full set, against 0.950 / 0.930 for
a8w4: the full-set difference (0.009) is about one SE, but 0.920 is below the
0.925 full-set threshold above. Run the gate on the deployed P/D pair before
submitting. a4w4 raises the MoE output error about 3x vs a8w4 on real
activations (relL2 0.013-0.044 → 0.041-0.153); long-context and long-output
tasks were not run. If the gate fails or SA requires a stricter accuracy
check, run c256-c2048 without `ATOM_MEGA_MOE_QUANT` (a8w4); that costs P
prefill (a4w4 cut P MegaMoE time per layer by 8.5% / 9.3% at 16K / 8K tokens,
kernel test on the #9148 kernel files; c256-c2048 with a8w4 were not measured end to end).

## 7. Caveats

- **Forced acceptance 3.51** on every point: fixed workload for comparability, synthetic text.
- **TTFT tails at c2, c8, c16.** Rare stalls of about 70 s: at c2 one in minute 3 of the window hit 2 requests and is 48% of the TTFT sum (mean 521 ms vs P50 239 ms); c8 and c16 means are lifted by a few stalled requests while P50/P90 stay at the old level. Cause not isolated. c1, c4 and c32 had no such stall. The c64 main-stack run had one request at 67.5 s (TTFT mean 278 ms, P99 1.2 s).
- **c2048 TTFT spike in minute 5** (mean 13.5 s) is the workload: arrivals rise from about 27/s to 66/s; the local-tree run had 13.6 s in the same minute.
- **c256/c512 D-side EPLB not worth it** (older stack). c256 with it: 261.5 / 182.6K / TTFT 453 ms vs 266.0 / 182.4K without; D at 5.5-12.7 rows/rank gains nothing measurable.
- **c2048 4x DEP2 P is worse than 2x DEP4** (83.7 / 624.5K, about 4 minutes of global stall); keep 2x DEP4.
- **gpu-memory-utilization** stays at 0.9 (TP8 Mono D 0.65). Redundant experts cost KV: P with R=32 about 7.6 GB less per rank; D R=8 −1.8% KV blocks.
- **`--timeout-keep-alive 75`** on P/D (old recipe advice for the router's 50 s idle pool) was not set in these runs.
- **Low band (c1-c32) and c512 not re-run on the upstream stack.** The Mono branch merged (#4032) at a later head ("TP8 / DEP8 latency round") and main has #4001/#4221 since; c512 ran a local tree with aiter overlays. Re-validate c16 and c512 on the post-merge image before quoting them. The upstream c512 figure (≈258.5 / 291K) is an estimate, not a run.
- **c2048 P is at its limit** on the upstream stack (busy 1.00-1.01); TTFT mean is 4% above the overlay run there. A third P instance does not fit 16 GPUs; 4x DEP2 was worse (next item).
- **Slow nodes.** One node of our pool was consistently slow as a D node; the earlier "#9116 slows D" readings (c2048, c768 + #9116) were that node's effect and are void.

## 8. Packaging

The measured runs mounted the ATOM tree, aiter's FlyDSL directories (aiter
main on the upstream points, overlays on the older points) and the patched
Mooncake build from local copies. For SA, ship one image (or a tarball with checksum lists)
instead of per-node copies.
