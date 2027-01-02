# DeepSeek-V4.1-Flash P/D on MI355X (ATOM): smaller-P ladder for InferenceX (SA) deployment

Status as of 2026-12-05 (Beijing). Every number is a 3600 s point
measured on MI355X between 2026-12-03 and 2026-12-05 (AgentX trace,
InferenceX scoring); c256, c768, c1280 and c2048 were re-measured on 12-05 on
the upstream stack (§0). Every flag, variable and mount below was checked on
12-05 against the docker commands the runs actually executed (not only their
specs); §3.6 lists every place where a command here differs from what ran.

**Update 12-05 (later): every ATOM and aiter PR the recipe needs is merged**
and is in the nightly image `rocm/atom-dev:nightly_202612050750` (§0, §3.1),
which §5 now uses by default with no source mounts. The numbers of §2 were
measured on the code-equivalent stack of §0 (12-01 image + mounts), **not on
this image** [not measured on this image]; re-validate one point before quoting
them (§7). Mooncake is the image's stock build; see the known issue in §3.4.

**Update 12-06: the front end is atomesh over gRPC; no ingress kit.** P and D
serve ATOM's `atom.grpc.v1` service (`--grpc-port`, ATOM #3673) beside HTTP,
and the image's own atomesh (#3675, #3676) routes the P/D pairs over it: it
renders the V4.1 chat, tokenizes (fastokens) and sends token ids; aiperf talks
to atomesh directly (§5.5). Everything needed is merged and in
`nightly_202612050750`; nothing outside the public images is needed any more.
Limit: `--grpc-port` needs `--api-server-count 1` on that server, so every D
in §5.4 now runs one API server (c512-c2048 were measured with 4 over HTTP;
with 1 over gRPC they are [not measured]). c256 on `nightly_202612050750`
with this front end, 900 s window [measured, 12-06]: x 273.8, y_SA 159,234,
P90 E2E 133.4, TTFT mean 518 ms (P50 297 / P90 867 / P99 5,587), 11,217
requests, 0 errors, 0 `-800`; the first 900 s of the §2 c256 run (HTTP router
behind an encoding ingress): 277.9 / 156,042 / 130.0 / 531 ms (304 / 898 /
5,607). atomesh used 9-26% of one core and 0.9 ms of preparation per request.

This recipe replaces the layouts of the merged recipe
[ROCm/ATOM#4112](https://github.com/ROCm/ATOM/pull/4112)
(`recipes/DeepSeek-V4.1-Flash-PD.md`, "the old recipe") where the new points
are better per GPU.

Evidence labels: **[measured]** = 3600 s run, log or trace; **[source]** = read
from code; **[estimate]** = derived, not run. Anything not marked measured is
an estimate.

## 0. For the deployer: read this first

**The recipe is built on the upstream stack.** c256, c768, c1280 and c2048
were re-measured on 12-05 with upstream ATOM and aiter code and nothing local
in ATOM or aiter [measured]:

| Component | Measured (c256-c2048) |
|---|---|
| ATOM | main `394e4e915` + #3877 (`21fcad08a`, merged into main since) + #4177 head `d6e93984c` + #4178 head `d520e6e9a`, cherry-picked; no other change |
| aiter | aiter main `ab1d4e690` (#9116 merged, includes #9148): its `aiter/ops/flydsl` and `aiter/aot/flydsl` directories mounted over the image; every other aiter op from the image |
| Image | `rocm/atom-dev:nightly_202612011644` |
| Not used | no local aiter overlay, no local ATOM switch, no capture/diagnostic code patch, no `ATOM_MEGA_SHARED_IN_ROUTES` (shared-expert fusion is main's default), no `AITER_MEGA_*` variable |
| Mooncake | the image's `206d6340` plus a local fix for the §3.4 known issue that is not upstream yet (0 `-800` in these four runs); §5 uses the image's stock Mooncake |

All four points came out better than the earlier local-overlay runs (§2):
x +6.3% to +14.9% and y_SA +1.4% to +2.3% over the best earlier run of each
layout, TTFT mean within +4% (c768, c1280, c2048) or −17% (c256).

**Nothing to wait for in ATOM or aiter: every PR is merged.**

| Item | What it brings | Merged as | Used by |
|---|---|---|---|
| ATOM [#4177](https://github.com/ROCm/ATOM/pull/4177) | `ATOM_MEGA_MOE_QUANT=a4w4` (MegaMoE dispatches MXFP4 activations; GEMM1 runs FP4 x FP4, GEMM2's input stays MXFP8 on aiter's fused routes) | `a00322369` (12-05); final head `67cb58517` = the measured head `d6e93984c` + one docs-only commit | P and D, c256-c2048 |
| ATOM [#4178](https://github.com/ROCm/ATOM/pull/4178) | D-side EPLB learned on decode load (`ATOM_EPLB_DECODE_*`) | `55f811b4c` (12-05); final head `76bd56f99`. Measured head `d520e6e9a`; the later commits (a forward that raises commits no load; a DSpark draft layer whose shared expert is fused keeps its redundant slots; the decode-stats flags join the weight-cache key) were not measured end to end | D, c1280 and c2048 |
| ATOM [#4226](https://github.com/ROCm/ATOM/pull/4226) (fix for [#4087](https://github.com/ROCm/ATOM/pull/4087)) | DEP DSpark servers start again with #4087's DP decode warm-up (see below) | `533f817ed` (12-05) | DEP8 D (c64-c2048), single-node DEP |
| ATOM [#3877](https://github.com/ROCm/ATOM/pull/3877) | weight cache / EPLB placement | `21fcad08a` (12-04) | in the measured tree |
| aiter [#9116](https://github.com/ROCm/aiter/pull/9116) (with [#9148](https://github.com/ROCm/aiter/pull/9148)) | MegaMoE EP optimizations, fused routes with EPLB redundant experts, `shared_in` | #9116 `ab1d4e690` (12-04, includes #9148 `ee56cbd9a`) | P and D MegaMoE |

All of them are in `rocm/atom-dev:nightly_202612050750` (ATOM main
`55f811b4c`, aiter main `e161aeea8`, §3.1).

**#4087 only matters on older images.** #4087 (`b932633ee`, merged 12-04)
adds a DP decode warm-up; without #4226 every V4.1 DSpark server with DP > 1
that is not a P/D producer (every DEP8 D of this recipe, c64-c2048, and
single-node DEP) fails at start-up warm-up with `ValueError: Tentative
verification needs a prefix and sufficient window slack` [measured, main
`73442a394`]. Only an ATOM main between `b932633ee` and `533f817ed` (for
example a 12-04 nightly) hits it; `nightly_202612050750` contains both.

**Image.** Use `rocm/atom-dev:nightly_202612050750` (or a later nightly) with
no ATOM or aiter mounts (§5.1). It is code-equivalent to the measured stack
(#3877, #4177, #4178, #4226 in ATOM main; aiter ≥ `ab1d4e690`), but it also
carries the main commits of §3.2, a newer aiter (all ops, not only FlyDSL) and
a new base image, and **no 3600 s point of this recipe has run on it** [not
measured on this image]: re-validate one point (c1280 or c2048) before quoting
§2. To reproduce the measured stack exactly, use §5.1.1 B
(`nightly_202612011644` + the measured ATOM tree + aiter `ab1d4e690` FlyDSL
mounts). Never use an image older than `nightly_202612011644`: ATOM main does
not import on the 11-24 image (aiter `spec_verify_pick` and
`q_nope_prestored_supported` are compiled ops, not overlayable) [measured].

**Mooncake.** The recipe uses the image's stock Mooncake. Known issue: under long runs Mooncake RDMA transfers can occasionally fail with `-800` after a transient NIC error (an upstream Mooncake fix is in progress); loads fall back to prefill, so output stays correct. (§3.4, §5.8)

**Low band and c512.** c1-c32 and c512 were not re-run on the upstream stack;
they keep their 12-03/04 numbers measured on older stacks: c1-c32 on the Mono
branch (`697a3bb`) with the 11-24 image and aiter overlays; c512 on
a local ATOM tree with aiter overlays and local switches (§3.1,
§3.6). The upstream-stack c512 point is an **estimate, not a run**: about
258.5 / 291K (§2). c64 was measured on ATOM main (`394e4e915` + #4177 + #4178
at earlier heads, without #3877, 12-01 image) with #9116 overlays, a local
aiter tune switch and a local aiter GEMM snapshot (§5.4 L3).

**Where to start:** §1 (pick the layout for the concurrency), §5.1 (every
variable, image, source tree and file, in one place), §5.9 (one point from an
empty node pair to a result, c1280, step by step), §5.6-5.8 (gates, health
checks, failures), §6 (accuracy gate).

**Nothing outside this recipe and public repositories / images is needed.**
The router is the atomesh that `$ROUTER_IMAGE` (= `nightly_202612050750`) ships, over gRPC (§5.5); there is no
ingress and no separately provided binary.

**Naming.** `xPyD` counts instances: "P 2x DEP2 + D DEP8, 12 GPUs" is two
prefill instances of 2 GPUs each and one decode instance of 8 GPUs.

**Metrics** (same definitions as the old recipe, `run_interactivity.py` unchanged):

- x = 1000 / P90 ITL (tok/s/user).
- y_SA = Σ(ISL+OSL) of successful profiling records / their wall-clock span / all GPUs of the point (P included). InferenceX formula.
- P90 E2E = 1 / P90(ITL + TTFT / OSL) per request (tok/s/user, higher is better; InferenceX `p90_e2e_norm_intvty`, computed by ATOM's `.github/scripts/atomesh/interactivity.py`, §5.9 step 14). Earlier revisions of this recipe wrote the definition as 1 / P90(request latency / OSL); the §2 values were computed with the ITL + TTFT/OSL form (c1280: 72.07; the request-latency form gives 72.35).
- All three are computed from aiperf's `profile_export.jsonl` over the successful profiling-phase records (§5.9 step 14).
- Every point: AgentX scenario, 3600 s, 10 warm-up requests per lane, seed 42, forced acceptance `--spec-decode-acceptance-length 3.51` on P and D (InferenceX's golden AL for this model and draft length, §5.2), 0 request errors, 0 Store `-800` (§3.4). 0 FlyDSL/aiter compiles inside the window, except c256 (P 1) and c2048 (P0 21 / P1 9 / D 16, all in the first minutes of the window: first run of aiter main's FlyDSL kernels on a fresh cache).

## 1. Recommended configuration per concurrency

| Conc | P instances (GPUs) | D (GPUs) | Total GPUs | Store (size, placement) | EPLB | MoE | Measured on |
|---|---|---|---:|---|---|---|---|
| c1 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 1`, capture `[1]`, poll 4 | 10 | 256 GiB, 1 owner on the P node, master on the P node | off | P MegaMoE A8W4; D standard MoE | Mono branch `697a3bb`, 11-24 image + overlays (12-03); P early handoff **on** in this run |
| c2, c4, c8, c16 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 64`, Mono capture table, poll 16 | 10 | 256 GiB, 1 owner on the P node, master on the D node | off | P MegaMoE A8W4 (#9116); D standard | Mono `697a3bb` + P #9116 overlay, 11-24 image (12-04) |
| c32 | 1x DEP2 (2) | TP8 Mono, `--max-num-seqs 64` | 10 | as c2 | off | P MegaMoE A8W4; D standard | Mono `697a3bb`, 11-24 image + overlays (12-03) |
| c64 | 1x DEP2 (2) | DEP8 Mono, MegaMoE, `--max-num-seqs 16`, capture 1-16 | 10 | as c2 | off | A8W4, #9116 on P and D | ATOM main `394e4e915` + #4177 + #4178, 12-01 image, #9116 overlays + local P tune switch (12-04) |
| c256 | 1x DEP2 (2) | DEP8, 1 API server | 10 | 256 GiB = 4 x 64 GiB on the P node | P learn-once R=32 (aiter-native 416-expert layout); D off | A4W4 | **upstream stack** (12-05) |
| c512 | 2x DEP2 (4) | DEP8, 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4, P #9116 | **older stack**: local tree + aiter overlays + local switches, 11-24 image (12-04); upstream c512 not run (estimate in §2) |
| c768 | 2x DEP2 (4) | DEP8, 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4 | **upstream stack** (12-05) |
| c1280 | 3x DEP2 (6) | DEP8 with D-side EPLB (#4178 decode stats), 4 API servers | 14 | 2 TiB = 2 x 512 GiB on the P node + 2 x 512 GiB on the D node, master on D | P learn-once R=32; **D learn-once R=8** (arm 3000 forwards) | A4W4 | **upstream stack** (12-05) |
| c2048 | 2x DEP4 (8) | DEP8 with D-side EPLB, 4 API servers | 16 | 2 TiB split 1:1 as c1280 | P learn-once R=64 (aiter-native redundant layout); **D learn-once R=8** (arm 8000 forwards) | A4W4 | **upstream stack** (12-05) |

"Upstream stack" = §0 table (ATOM `394e4e915` + #3877 + #4177 + #4178, aiter
main `ab1d4e690` FlyDSL, 12-01 image). The same code is in `nightly_202612050750`, the image §5 uses [not measured on this image].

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

Front end: the §2 points were measured with atomesh routing P/D over HTTP
behind an encoding ingress (prompt ids sent as base64). §5 now uses atomesh
over gRPC (`--grpc-port` on P and D, `grpc://` workers, no ingress), which
needs one API server per server: the "4 API servers" of the D column above
become 1 under gRPC. Measured with gRPC: c256 only (900 s window, §0).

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
c16 753.8 / 10,754 / 378.0 / 198; c32 602.6 / 22,691 / 252.6 / 445; c64 431.0 /
43,709 / 222.8 / 728; c256 265.8 / 152,884 / 156.7 / 314; c512 224.7 / 282,778 /
111.0 / 559; c768 194.2 / 394,524 / – / 2,251; c1280 135.0 / 524,189 / 41.8 /
1,855; c2048 83.7 / 644,264 / 37.7 / 1,753. x, y, TTFT mean and the c2-c16 P90
E2E are the values the old recipe publishes (its "Points" table). The old
recipe shows "-" for P90 E2E at c1, c32, c64, c256, c512, c1280 and c2048; the
P90 E2E baselines above for those points were computed by us from the
`profile_export.jsonl` of the same old-recipe runs (same records, same window)
with the §5.9 step 14 script [measured, our recomputation, not published in
#4112]. c768 is left blank (not computed; that old run had Store `-800`
failures).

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
| Image | `rocm/atom-dev:nightly_202612050750` (or later), no ATOM/aiter mounts [not measured on this image]; to reproduce the measured stack: `nightly_202612011644` + mounts (§5.1.1 B) | c256-c2048 and c64: `rocm/atom-dev:nightly_202612011644` (image id `5d435452f283`, aiter `3a124681d`, triton 3.9). c1-c32, c512: `rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab9398…` (aiter `7ecd46b07`, flydsl 0.5.3) |
| ATOM | the image's main `55f811b4c` (#3877 `21fcad08a`, #4177 `a00322369`, #4226 `533f817ed`, #4178 `55f811b4c`) | c256-c2048: `394e4e915` + #3877 `21fcad08a` + #4177 `d6e93984c` + #4178 `d520e6e9a` (cherry-picked, no other change). c64: `394e4e915` + #4177 `bca9b0501` + #4178 `87d5e466a` (earlier heads, merged; no #3877). c1-c32: Mono branch `697a3bb` (#4032, merged 12-04 at a later head); c2-c32 P also mounted a local `atom/utils/numa_utils.py` (UUID-based NUMA binding). c512: local tree (`de7d8ec1c` + local switches, local `mooncake_connector.py` and `numa_utils.py`) |
| aiter MegaMoE (FlyDSL) | the image's aiter main `e161aeea8` (= `ab1d4e690` + 10 commits; `amd-aiter 0.1.31.dev390+ge161aeea8`, flydsl 0.5.5) | c256-c2048: aiter main `ab1d4e690` `aiter/ops/flydsl` + `aiter/aot/flydsl`. c64: #9116 `1a354e242` overlays + local P tune switch. c2-c16: P #9116 `3815e37e5`; c1, c32: #8806; c512: P #9116 `1a354e242` + local redundancy/tuning patches, D aiter main `4122ef51` |
| aiter GEMM / mhc | image's aiter | c256-c2048: the image's (no snapshot). c1-c64, c512: a local 5-file snapshot (tuned GEMM CSVs, `bmm_a8w8_mxscale_gfx950.py`, `gemm_op_a8w8.py`, `mhc.py`) |
| Mooncake | the image's stock `206d6340` (§3.4 known issue) | `206d6340` plus a local fix for the §3.4 issue (not upstream yet) at every point |
| Base, build | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`, `GPU_ARCH gfx942;gfx950`, triton 3.9.0; built 12-05 by ATOM's "Nightly Docker Release" workflow (rocm7 line, default inputs), also tagged `rocm/atom-dev:latest` that day | – |
| Router | atomesh (ATOM repo) | late-November main build (c256-c2048, c512); frozen 11-18 build (c1-c32) |

### 3.2 Main commits after the measured base

Main moved from `394e4e915` to `73442a394` (12-04 22:59 BJ) and to `55f811b4c` (the `nightly_202612050750` build). The measured
tree already carries #3877. The other commits that touch the measured path
were **not measured with this recipe**:

- #4087 (DP decode warm-up): broke D start-up; fixed by #4226 (`533f817ed`), both in `nightly_202612050750` (§0).
- #4119 (Mooncake block runs as one RDMA descriptor, default, no flag) and #4114 (D receive writes only owned pages, default). Measured together as open PRs on an older stack: c64 TTFT mean −16% with x/y flat; c2048 equal for the first 41 minutes, then three unexplained P-wide stalls (whole run y −2.1%, TTFT +47%; the stalls coincided with Store evictions and `-800` retires, not isolated) [measured, old stack].
- #4205 (DSpark draft window rows), #4001 and #4221 (Mono TP8 kernels and step begin), #3902 (Store state tier), #4140 (PP producer).
- #2616 (shared expert kept unfused on MegaMoE's MoRI dispatch) applies to the gfx1250 `ATOM_MORI_V2` path, not to gfx950 MegaMoEV2 [source]; with #4178 it passed a P DEP2 R=32 start-up and GSM8K check [measured].

### 3.3 Differences between the measured runs and an upstream deployment

| # | Item | Measured | Upstream | Effect |
|---|---|---|---|---|
| U1 | ATOM #4087 + its fix #4226 | neither in the measured tree (`394e4e915` base) | both in main and in `nightly_202612050750` | main also brings the §3.2 commits and a newer aiter: re-validate one point before quoting numbers [not measured on this image] |
| M1 | Mooncake | local fix for the §3.4 issue | image's stock Mooncake | none while the fabric is clean (the four upstream runs: 0 `-800`); otherwise §3.4 / §5.8 |

The measured commands also set a few variables that the measured ATOM tree
does not read; they are dropped from §5 (§5.2). For c256-c2048 nothing else
differs; for the older points see §3.6.

### 3.4 Known issue: Mooncake `-800`

Known issue: under long runs Mooncake RDMA transfers can occasionally fail with `-800` after a transient NIC error (an upstream Mooncake fix is in progress); loads fall back to prefill, so output stays correct.

### 3.5 Which point needs what

`✓` = needed as measured; `–` = not used.

| Conc | #4177 a4w4 | #4178 D EPLB | aiter main ≥ `ab1d4e690` FlyDSL (#9116, #9148) | Mono (main, #4032) | #4226 (fix for #4087; in the image) |
|---|---|---|---|---|---|
| c1 | – | – | – (measured with #8806 A8W4 overlay) | ✓ P and D | – (TP8 D has DP 1) |
| c2-c16 | – | – | ✓ P (measured with #9116 overlay) | ✓ | – (TP8 D has DP 1) |
| c32 | – | – | – (measured with #8806 overlay) | ✓ | – (TP8 D has DP 1) |
| c64 | – | – | ✓ P and D (measured with #9116 overlay) | ✓ (D DEP8 Mono) | ✓ |
| c256, c512, c768 | ✓ P and D | – | ✓ P (native R=32) and D | – | ✓ |
| c1280 | ✓ | ✓ D | ✓ P (R=32) and D (R=8) | – | ✓ |
| c2048 | ✓ | ✓ D | ✓ P (native R=64) and D (R=8) | – | ✓ |

### 3.6 Commands in §5 against the commands that ran

Checked field by field on 12-05 (server flags, every `-e`, every mount, EPLB
JSON, Store size / owners / NICs / NUMA, P `rdma_devices`, ports, API servers,
image) against the docker commands each point executed; on 12-05 the Store,
router, ingress and client commands of the HTTP runs, the Store side files and the warm-up /
gate scripts were also checked against what the c1280 run executed. For c256,
c768, c1280 and c2048 the P and D commands of §5 are the executed ones except
for the three unread variables and the unused profiler flag below. Everything
else that differs:

| Point | Field | Ran | §5 | Why |
|---|---|---|---|---|
| all | `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20`, `ATOM_DSV41_MOE_FP8_ACTIVATIONS=0`, `ATOM_GPU_UUID_ORDER=<8 UUIDs>` | set | dropped | no reader in the measured trees or in main `73442a394` [source: grep] |
| c2-c2048 D | `--torch-profiler-dir` | set | dropped | the profiler was never triggered |
| c1 | P `ATOM_PD_EARLY_HANDOFF` | 1 | 1 (L1 overrides `p_env`) | as measured; every other point ran 0 |
| c1-c32 | ATOM / aiter / image | Mono branch `697a3bb`, 11-24 image, aiter overlays + GEMM snapshot; c2-c32 P a local `numa_utils.py` | §5.1 default (`nightly_202612050750`, no mounts) | older stack, not reproducible from upstream; re-validate (§7) |
| c1-c32 | ports | D on `BASE+500`, Store on `BASE+70..72` | D `BASE+100`, Store `BASE+570..572` | port numbers only |
| c64 | P `mooncake_store.owner_rdma_devices` | not set | not set | was `rdma7` in the previous revision of this recipe; corrected |
| c64 | Store containers `MC_RDMA_NOTIFY_ENABLED` | 0 | 0 | was unset in the previous revision; corrected |
| c64 | aiter | #9116 `1a354e242` overlays, P `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`, GEMM snapshot | the image's aiter, no switch | upstream form; c64 was not re-run on it |
| c512 | P env | `AITER_MEGA_EP2_REDUNDANT=1`, `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1` | not set | local aiter switches; upstream P uses aiter's native EP2 R=32 layout |
| c512 | D env | `ATOM_MEGA_CAPTURE_LARGE=1` | not set | local switch; no reader in main |
| c512 | ATOM / aiter / Mooncake / image | local tree (+ local `mooncake_connector.py`, `numa_utils.py`), aiter overlays, 11-24 image | upstream stack, the c768 command | c512 not run on the upstream stack [estimate, §2] |
| all | host paths, IPs, container names | our cluster's paths and names | placeholders of §5.1 (`$WORK/...`, `192.0.2.x`), names `atom-P<i>`, `atom-D`, `store-*`, `atomesh-router`, `agentx-client` | names only |
| all | Mooncake | image + local fix for the §3.4 issue, mounted in every P, D and Store container, with its env | image's stock Mooncake | SA does not mount it; 0 `-800` in the four upstream runs |
| all | Store master / owner image, lm_eval image | `rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab…` (also at c64-c2048, whose P/D ran the 12-01 image) | `$STORE_IMAGE` = `$IMAGE`; lm_eval in `$IMAGE` | one image (§5.1); the 12-06 c256 gRPC run ran Store and lm_eval on `$IMAGE` [measured, 900 s]. To reproduce the §2 points exactly, set `STORE_IMAGE` to the 11-24 image (§5.1.1 B) |
| all | Store owner label and readiness key | `<node>r<NIC digit>`, key suffix = run name | `<owner IP>-<NIC>`, suffix `sa` | labels only (written to `progress.json` / `ready.json` and one test key) |
| c64-c2048 | front end | HTTP: an encoding ingress (chat render + tokenize, base64 prompt ids) in front of atomesh 0.2.0 built from late-November ATOM main (HTTP P/D), D with 4 API servers at c512-c2048 | gRPC: the atomesh of `$ROUTER_IMAGE` (12-05 nightly) routes P/D over `atom.grpc.v1`; P and D add `--grpc-port`; D runs 1 API server | gRPC measured at c256 only (900 s window, §0); c512-c2048 with gRPC [not measured] |
| all | router tokenizer view | a view whose `config.json` / tokenizer files are links into `/model-weights` | `$MODEL_VIEW` (copies of the same files) | same files |
| all | client wrapper | a wrapper ran exactly the §5.5 `aiperf profile` command and environment, plus a passive hook that saved warm-up request bodies (`ATOM_NATIVE_REPLAY_FIXED_BID`, `ATOM_NATIVE_REPLAY_ASSET_DIR`, `PYTHONPATH=<out>/reuse`) and a 10 s poller of every server's `/metrics` | `aiperf profile` directly | the hook and the poller send no requests and change none; dropped |
| all | gate, pre-warm, rail warm-up, Store gate, Mooncake check | our run driver (`gate`, `prewarm.py`, `railwarm.py <spec>`, Store/PSI loop, per-process maps check) | §5.6 scripts and functions: the same requests, counts, thresholds and timeouts; inputs as arguments instead of a run spec | interface only |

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

### 5.1 Variables, assets and sources

Every variable used anywhere in §5 is defined in the block below; the
per-point ones (`STORE_MASTER_IP`, `STORE_NOTIFY_ENV`, `XENV`, `CONC`) are set
by the §5.4 / §5.9 commands. Put this block and the code blocks of §5.2, §5.3,
§5.5 and the functions of §5.6 into one file, `$WORK/sa-env.sh`, identical on
both nodes, and `source` it in every shell before any command of §5. The
values are examples: change the IPs and directories, keep every path identical
on both nodes, and keep `CACHE` and `STORE_DIR` on local disk (each node writes
its own Store owner directories there).

```bash
# ---------- nodes and ports ----------
P_HOST=192.0.2.11      # P node IP (example): P instances, P-node Store owners; Store master at c1 and c256-c768
D_HOST=192.0.2.12      # D node IP (example): D, router (atomesh), client; Store master at c2-c64 and c1280/c2048
BASE=26000             # port base; every port below stays under 32768 (§5.8). Measured: 26000 (c512-c2048), 27000 (c256), 24000 (c1-c64)
ROUTER_PORT=$((BASE+30)) ROUTER_PROM_PORT=$((BASE+31))   # atomesh: the OpenAI endpoint the client uses, and its Prometheus port
STORE_RPC=$((BASE+570)) STORE_HTTP=$((BASE+571)) STORE_METRICS=$((BASE+572))
# Servers: P instance i on BASE+100*(i+1) (P node), D on BASE+100 (D node); each server also uses
# +2 (DP master), +10.. (DP base, one per rank), +20 (P/D handshake) and +50 (gRPC, atom.grpc.v1).

# ---------- images (all on Docker Hub) ----------
IMAGE=rocm/atom-dev:nightly_202612050750    # P and D: all PRs merged (§0); not measured on this image. As measured: nightly_202612011644 + §5.1.1 B
STORE_IMAGE=$IMAGE     # Store master/owners and lm_eval (§6): the same nightly as P/D. The 12-06 c256 gRPC run ran its Store and GSM8K this way [measured]
CLIENT_IMAGE=rocm/atom-dev@sha256:50b431e6a9eb364961c5b07808a700ce2f17f6ea46ae3dbdd72ff0e28908155b   # aiperf 0.12.0 (/opt/aiperf), inferencex-agentx-mvp scenario: only to reproduce our measurement; SA uses its own harness
ROUTER_IMAGE=rocm/atom-dev:nightly_202612050750   # atomesh (§5.5). Keep it at 12-05 or later even when §5.1.1 B sets IMAGE to the 12-01 nightly:
                                                  # atomesh's ATOM gRPC client and P/D discovery (#3675, #3676) are not in older images

# ---------- model ----------
MODEL=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017  # path inside every container AND the model name every request carries: keep it
MODEL_WEIGHTS=/data/models/DeepSeek-V4.1-Flash     # host dir with the checkpoint (48 model-000NN-of-00048.safetensors, model.safetensors.index.json, config, tokenizer)
MODEL_VIEW=/data/models/dsv41-view                  # host dir built once below: config + tokenizer files + links into /model-weights

# ---------- work dirs (same path on both nodes, local disk) ----------
WORK=/data/sa-pd
CACHE=$WORK/cache-n1205          # aiter-jit (seeded from $IMAGE), atom, mori; one per image + aiter build
STORE_DIR=$WORK/store            # Store side files: tpl/, master/, owner-<NIC>/
SCRIPTS=$WORK/scripts            # fadv.py, gate.py, prewarm.py, railwarm.py (§5.6)
OUT=$WORK/out                    # client output and saved logs: $OUT/c<conc>/
ATOM_SRC=$WORK/src/ATOM          # §5.1.1 (any ATOM checkout for the metrics script; the measured tree for B)
AITER_SRC=$WORK/src/aiter        # §5.1.1 B only
CLIENT_HF=$WORK/client-hf        # Hugging Face cache holding the AgentX dataset (§5.5)
CLIENT_CACHE=$WORK/client-cache  # aiperf cache (dataset mmap)

# ---------- ATOM / aiter source mounts into P and D (§5.1.1) ----------
SRC_MNT=()   # default: the image already has every PR. To reproduce the measured stack use §5.1.1 B

# ---------- GPU selection: physical GPU UUIDs of THIS node, in PCI order; select GPUs by UUID, never by HIP index ----------
GPU_UUIDS=$(python3 -c "import subprocess,re; o=subprocess.check_output(['rocm-smi','--showuniqueid']).decode(); u={int(m.group(1)):'GPU-%016x'%int(m.group(2),16) for m in re.finditer(r'GPU\[(\d+)\]\s*:\s*Unique ID: 0x([0-9a-f]+)',o)}; print(','.join(u[i] for i in sorted(u)))")
uuids() { echo $GPU_UUIDS | cut -d, -f$1; }   # uuids 1-2 = physical GPUs 0-1
```

**One image.** `nightly_202612050750` (or a later nightly) carries everything
the deployment runs: ATOM P and D, atomesh (`/usr/local/bin/atomesh`), the
Mooncake Store (`mooncake_master`, the `mooncake.store` Python module, gcc
13.3) and lm_eval 0.4.13 for §6. `STORE_IMAGE` and the image of §6 are
`$IMAGE`, with no source mounts; this is how the 12-06 c256 gRPC run (§0)
ran its Store master, owners and GSM8K (0.935). `ROUTER_IMAGE` is a separate
variable only so that §5.1.1 B can point `IMAGE` at an older nightly.
`CLIENT_IMAGE` (aiperf) is needed only to reproduce our measurement; SA
drives the deployment with its own harness.

One-time preparation, on both nodes:

```bash
mkdir -p $CACHE/atom $CACHE/mori $CACHE/aiter-jit $STORE_DIR/tpl $SCRIPTS $OUT $WORK/src $WORK/bin
for i in $IMAGE $ROUTER_IMAGE $STORE_IMAGE $CLIENT_IMAGE; do docker pull $i; done
# JIT cache seeded from the image, so its .so files match the image's aiter
docker run --rm --entrypoint bash -v $CACHE/aiter-jit:/seed $IMAGE -c "cp -a /app/aiter-test/aiter/jit/. /seed/"
# Model view: config.json, model.safetensors.index.json, tokenizer.json, tokenizer_config.json and the
# checkpoint's encoding/ directory (if it has one), plus one link per safetensors file pointing into /model-weights
mkdir -p $MODEL_VIEW && cp $MODEL_WEIGHTS/{config.json,model.safetensors.index.json,tokenizer.json,tokenizer_config.json} $MODEL_VIEW/
if [ -d $MODEL_WEIGHTS/encoding ]; then cp -r $MODEL_WEIGHTS/encoding $MODEL_VIEW/; fi
for f in $MODEL_WEIGHTS/model-*.safetensors; do ln -sfn /model-weights/$(basename $f) $MODEL_VIEW/$(basename $f); done
```

`model.safetensors.index.json` is required on `nightly_202612050750` (and on
the §5.1.1 B stack): V4.1's Engram initialization reads it from the mounted
model directory unconditionally, so P and D fail at start-up with
`FileNotFoundError` without it [source: `atom/models/deepseek_v41/weights.py`].
ATOM [#4246](https://github.com/ROCm/ATOM/pull/4246) (rebuilds the mapping
from the shard headers when the index is missing) is merged (12-06,
`a4e9d29`); later nightlies no longer need `model.safetensors.index.json`
copied (copying it stays harmless).

`encoding/` (V4.1's Python chat encoder) comes from the checkpoint directory;
some snapshots do not ship it. The §5 path does not need it: atomesh renders
the chat with its own V4.1 encoder (§5.5) and sends token ids, so P and D never
render a chat. It matters only for chat requests sent straight to a server's
HTTP port: without `encoding/` the server falls back to the tokenizer's
chat template [source: `atom/entrypoints/openai/chat_encoders.py`].

With a plain checkpoint directory you can instead mount it at `$MODEL` and drop
the `/model-weights` mounts [not measured]. Keep one `CACHE` per image + aiter
build: a JIT cache from another aiter build recompiles inside the window. The
measured caches were kept across points, so a point started with the kernels
earlier runs had compiled; on a fresh cache warm up longer (§5.6).

The RDMA library mounts (§5.2), `MC_GID_INDEX=1` and `MOONCAKE_DISABLE_HIP_DMABUF=1`
match our test cluster's AMD Pensando (ionic) NICs `rdma0`-`rdma7` (rail i next
to GPU i); adjust to SA's fabric and NIC names.

#### 5.1.1 ATOM and aiter sources (`SRC_MNT`)

**A. Default: the nightly image, no mounts.** `IMAGE=rocm/atom-dev:nightly_202612050750`
(or a later nightly) ships ATOM main `55f811b4c` with #3877, #4177, #4178 and
#4226, and aiter `e161aeea8` (≥ `ab1d4e690`, #9116 + #9148): `SRC_MNT=()`.
Re-validate one point (c1280 or c2048) before quoting §2 numbers [not measured
on this image; main also carries the commits of §3.2]. `ATOM_SRC` is still
needed on the client host for the metrics script of §5.9 step 14 (any ATOM
checkout, e.g. `git clone https://github.com/ROCm/ATOM.git $ATOM_SRC`).

**B. To reproduce the measured stack exactly: rebuild the measured trees**
(any host with git and network; copy `$WORK/src` to both nodes afterwards),
then set `IMAGE=rocm/atom-dev:nightly_202612011644` and
`SRC_MNT=(-v $ATOM_SRC:/app/ATOM -v $AITER_SRC/aiter/ops/flydsl:/app/aiter-test/aiter/ops/flydsl:ro -v $AITER_SRC/aiter/aot/flydsl:/app/aiter-test/aiter/aot/flydsl:ro)`
and use a separate `CACHE`. The §2 points ran the Store on the 11-24 image:
to reproduce that too, set
`STORE_IMAGE=rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37`
(the default is `$IMAGE`, §5.1). This reproduces the measured ATOM tree exactly
(checked 12-05: the same git tree id). B changes only the P and D servers:
keep `ROUTER_IMAGE` at `nightly_202612050750` (§5.1). The 12-01 image's
atomesh has neither the ATOM gRPC client (#3675) nor gRPC P/D discovery
(#3676) and cannot register the `grpc://` workers. The measured tree's server
side of `atom.grpc.v1` (#3673, in `394e4e915`) is what main serves: #3676 is
atomesh-only, and the one later commit to `atom/entrypoints/grpc` (#3877) is in
the measured tree [source]. The §2 numbers were measured with the HTTP router
behind an encoding ingress, which this recipe no longer documents; B with the
gRPC front end is [not measured] (front-end comparison: c256, §0).

```bash
cd $WORK/src && git clone https://github.com/ROCm/ATOM.git && cd ATOM
git fetch origin pull/4177/head pull/4178/head   # makes the measured PR commits available
git checkout -B sa-measured 394e4e915
G="git -c user.name=sa -c user.email=sa@localhost"
pick() {  # cherry-pick a commit range; the only conflict is one test file, kept at the base version (as measured)
  local c u
  for c in $(git rev-list --reverse $1); do
    $G cherry-pick $c >/dev/null 2>&1 && continue
    u=$(git diff --name-only --diff-filter=U)
    [ "$u" = tests/test_mixed_kv_reserve.py ] || { echo "unexpected conflict in $c: $u"; return 1; }
    git checkout --ours -- $u && git add $u && $G -c core.editor=true cherry-pick --continue >/dev/null
  done; }
$G cherry-pick 21fcad08a          # #3877 (weight cache / EPLB placement; merged into main later)
pick 73442a394..d520e6e9a         # #4178 at the measured head: 10 commits
pick 91d9b77e9..d6e93984c         # #4177 at the measured head: 5 commits
git rev-list --count 394e4e915..HEAD   # expect 16
git rev-parse 'HEAD^{tree}'            # expect fc6ba561bd0b798f7c63441a80792f5c31726bc2 (the measured tree)
git grep -q 'DP decode warmup' -- atom && echo "WRONG: #4087 is in the tree" || echo "ok: no #4087"
cd $WORK/src && git clone https://github.com/ROCm/aiter.git && git -C aiter checkout ab1d4e690
```

Only aiter's `aiter/ops/flydsl` and `aiter/aot/flydsl` are mounted (FlyDSL
kernels are Python + JIT, so aiter main's run on the 12-01 image); every
other aiter op is the image's. These are exactly the mounts of the measured
c256-c2048 runs.

### 5.2 Common pieces

```bash
RDMA_MNT=(--device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro)
COMMON_ENV=(-e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 -e ATOM_MOONCAKE_MATCHED_RAILS=auto
  -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0
  -e ATOM_FRONTEND_PREFIX_HASH=1 -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184
  -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN)
# --spec-decode-acceptance-length 3.51: forced acceptance at InferenceX's golden AL for DeepSeek-V4.1-Flash,
# DSpark, 5 draft tokens (see below). Benchmark runs only; remove it for accuracy runs (§6).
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

# run_atom NAME HOST PORT ROLE TP SEQS CG [extra server args...]; uses the arrays XENV (env) and SRC_MNT.
# Every server also serves atom.grpc.v1 on PORT+50 (--grpc-port; needs --api-server-count 1), which atomesh routes over (§5.5).
run_atom() {
  local name=$1 host=$2 port=$3 role=$4 tp=$5 seqs=$6 cg=$7; shift 7
  local kvrole=kv_producer mbt=(); [ $role = D ] && { kvrole=kv_consumer; mbt=(--max-num-batched-tokens 1024); }
  docker run -d --name $name --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288 \
    --cap-add=IPC_LOCK --security-opt=seccomp=unconfined --device /dev/kfd --device /dev/dri \
    --group-add video --group-add render "${RDMA_MNT[@]}" \
    -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
    -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
    "${SRC_MNT[@]}" "${COMMON_ENV[@]}" "${XENV[@]}" \
    -e ATOM_HOST_IP=$host -e ATOM_DP_MASTER_PORT=$((port + 2)) -e ATOM_DP_BASE_PORT=$((port + 10)) \
    $IMAGE python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" \
    --server-port $port -tp $tp --data-parallel-master-ip $host \
    --data-parallel-master-port $((port + 2)) --data-parallel-base-port $((port + 10)) \
    --max-num-seqs $seqs "${mbt[@]}" \
    --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"$kvrole\", \"proxy_ip\": \"$host\", \"handshake_port\": $((port + 20)), \"protocol\": \"rdma\"}" \
    --cudagraph-capture-sizes "$cg" "${TAIL_ARGS[@]}" "$@" --grpc-port $((port + 50))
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

**Forced acceptance (`--spec-decode-acceptance-length 3.51`).** With it,
ATOM's rejection sampler ignores the real draft/target agreement and accepts
draft tokens so that the mean acceptance length (AL, counting the target's own
token) converges to 3.51; token counts and timings are real, the generated
text is not [source: `atom/model_engine/arg_utils.py`, `atom/config.py`]. 3.51
is InferenceX's golden AL for DeepSeek-V4.1-Flash, DSpark,
`num_speculative_tokens` 5, thinking on
([`inferencex-e2e/infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml)).
InferenceX's AgentX guideline (`golden_al_distribution/README.md`): one golden
AL per model, thinking mode and draft length; a submission may choose the
draft length but not another AL. InferenceX's own MI355X ATOM entry
(`dsv41flash-fp4-mi355x-atom-agentic-dspark` in `inferencex-e2e/configs/amd-master.yaml`)
uses 3.51 for throughput and real acceptance for evals, and ATOM's flag takes
the golden value unchanged (no off-by-one). So the value and the
forced-for-throughput / natural-for-accuracy split here match the official
submissions. Conditions: `--num-speculative-tokens 5` (the 3.51 cell) and the
DSpark confidence scheduler off (`{"confidence_schedule":false}` in
`TAIL_ARGS`; ATOM refuses the combination). Check on a running D:
`atom:mtp_average_tokens_per_forward` reads 3.51 (c1280 measured 3.510).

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

Templates (written once per node into `$STORE_DIR/tpl`; `STORE_DIR` is set in
§5.1 and must exist, at the same path, on every node that runs the Store
master or an owner; each process gets its
own directory, mounted at `/side`, with the placeholders filled in by `sed`).
The four files below are the ones the measured runs used, unchanged except
for the placeholders. The owner mounts its capacity as 1 GiB segments on its
NIC, retries a failed segment up to 120 times, 15 s apart, checks a put/get
round trip, and only then writes `ready.json` (and removes it on exit).
`boot.py` compiles `store_collapse.c` into a preload library that backs every
1 GiB allocation with transparent huge pages (`MADV_HUGEPAGE`, then
`MADV_COLLAPSE`; our nodes have no reserved huge pages) and then runs
`owner.py`; the owner log shows `STORE_COLLAPSE bytes=… result=0` lines (a
non-zero `result` makes that allocation fail and the owner retry it).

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
cat > $STORE_DIR/tpl/store_collapse.c <<'EOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
void *aligned_alloc(size_t alignment, size_t size) {
    void *(*allocate)(size_t,size_t)=dlsym(RTLD_NEXT,"aligned_alloc");
    if (!allocate) abort();
    void *p=allocate(alignment,size);
    if (p && alignment>=2097152 && size>=1073741824 && size%2097152==0) {
        if (madvise(p,size,MADV_HUGEPAGE)) {free(p);return NULL;}
        memset(p,0,size);
        int rc=madvise(p,size,MADV_COLLAPSE);
        int saved_errno=errno;
        if (rc) {
            rc=0;
            for (size_t offset=0; offset<size; offset+=2097152) {
                int page_rc=-1;
                for (int attempt=0; attempt<5; ++attempt) {
                    page_rc=madvise((char*)p+offset,2097152,MADV_COLLAPSE);
                    if (!page_rc) break;
                    saved_errno=errno;
                    usleep(100000);
                }
                if (page_rc) {rc=-1;break;}
            }
        }
        fprintf(stderr,"STORE_COLLAPSE bytes=%zu result=%d errno=%d\n",size,rc,rc?saved_errno:0);
        if (rc) {free(p);return NULL;}
    }
    return p;
}
EOF
cat > $STORE_DIR/tpl/boot.py <<'EOF'
import subprocess,os
subprocess.run(['gcc','-shared','-fPIC','-O2','/side/store_collapse.c','-ldl','-o','/side/store_collapse.so'],check=True)
os.environ['LD_PRELOAD']='/side/store_collapse.so';os.execvp('python3',['python3','-u','/side/owner.py'])
EOF

# store_run NAME SIDE_DIR SCRIPT [extra docker args...]
store_run() {
  local n=$1 side=$2 sc=$3; shift 3
  docker run -d --name $n --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288 \
    --cap-add=IPC_LOCK --security-opt=seccomp=unconfined "${RDMA_MNT[@]}" -v $side:/side \
    -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
    -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
    -e MOONCAKE_DISABLE_HIP_DMABUF=1 $STORE_NOTIFY_ENV "$@" \
    --entrypoint python3 $STORE_IMAGE -u /side/$sc
}
# store_owner HOST_IP NIC GIB [--cpuset-mems N]   (run on that host)
store_owner() {
  local ip=$1 nic=$2 gib=$3; shift 3; local d=$STORE_DIR/owner-$nic; mkdir -p $d
  rm -f $d/ready.json $d/progress.json   # a SIGKILL / reboot leaves a stale ready.json that would pass the gate early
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
`STORE_MASTER_IP` is the IP of the node that runs the master; set it in the
shell of **every** node that starts an owner or a P instance (the owners and P
connect to it). The Store ports are `STORE_RPC` / `STORE_HTTP` /
`STORE_METRICS` of §5.1 (the c1-c32 runs used `BASE+70..72`; only the port
numbers differ). Start the master before the owners. Readiness checks:
§5.6 `store_gate`.

**NIC rule.** A P instance's `mooncake_store.rdma_devices` and the Store
owners' NICs on the same node are disjoint wherever the node has spare NICs
(c256-c1280 below). c2048 uses all eight P-node NICs for P, so its two P-node
owners share rdma3 and rdma7 with P (as measured).

**Before the Store**: drop the node's page cache for large files with
`posix_fadvise(POSIX_FADV_DONTNEED)` over the model weights and other large
files (`$SCRIPTS/fadv.py`, §5.6; privileged `drop_caches` was not available
on our cluster), and check `MemFree` per NUMA node covers the owners pinned
there. **After it**: wait until every owner wrote `ready.json` (all GiB
mounted), the master reports the full capacity and the host's memory PSI
(`/proc/pressure/memory` some and full avg10) read 0 twice, 30 s apart
(`store_gate`, §5.6); only then start P.

### 5.4 Server configurations

Port layout (variables in §5.1): `BASE=26000` (every port below 32768, see §5.8). P instance `i`
on `BASE + 100*(i+1)`, D on `BASE + 100` of the D node; DP master +2, DP base
+10, P/D handshake +20, gRPC +50; router `BASE+30` (Prometheus +31),
Store `BASE+570..572`. Measured bases: 24000 (c1-c64), 26000 (c512-c2048),
27000 (c256); the c1-c32 runs put D on `BASE+500` (DP master +502, base +510,
handshake +520) and the Store on `BASE+70..72` (port numbers only).

L1-L3 are written for the upstream stack (the §5.1 default image). The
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
(§3.1). It was not re-run on the upstream stack, so the §5.1 default form of this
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
# start_d API_SERVERS ARM_FORWARDS(0 = no D-side EPLB). API_SERVERS must be 1: --grpc-port refuses --api-server-count > 1.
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
# Store 4 x 256 GiB on the P node (master there); 2 P; D 1 API server (measured over HTTP with 4, see the note below)
STORE_MASTER_IP=$P_HOST; store_master; for n in rdma4 rdma5 rdma6 rdma7; do store_owner $P_HOST $n 256; done
start_p 0 2 1-2 rdma0,rdma1 32
start_p 1 2 3-4 rdma2,rdma3 32; wait_p 0 2; wait_p 1 2
start_d 1 0

# c1280: Store 2 TiB, master on the D node; P-node owners on the two NICs no P uses, D-node owners on rdma3/rdma7
STORE_MASTER_IP=$D_HOST; store_master                                                            # D node
store_owner $P_HOST rdma6 512 --cpuset-mems 1; store_owner $P_HOST rdma7 512 --cpuset-mems 1     # P node
store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1     # D node
start_p 0 2 1-2 rdma0,rdma1 32
start_p 1 2 3-4 rdma2,rdma3 32
start_p 2 2 5-6 rdma4,rdma5 32; wait_p 0 2; wait_p 1 2; wait_p 2 2
start_d 1 3000

# c2048: Store 2 TiB, master on the D node, owners rdma3 (NUMA 0) + rdma7 (NUMA 1) on both nodes; 2 x DEP4 P
STORE_MASTER_IP=$D_HOST; store_master
store_owner $P_HOST rdma3 512 --cpuset-mems 0; store_owner $P_HOST rdma7 512 --cpuset-mems 1
store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1
start_p 0 4 1-4 rdma0,rdma1,rdma2,rdma3 64
start_p 1 4 5-8 rdma4,rdma5,rdma6,rdma7 64; wait_p 0 4; wait_p 1 4
start_d 1 8000
```

The router (atomesh) and the client run on the D node.

**D API servers.** The §2 c512-c2048 points ran D with 4 API servers behind
the HTTP router; the gRPC front end needs one (`--grpc-port` refuses
`--api-server-count` > 1), so the commands above start D with one. With gRPC
the API process does no tokenizing or JSON work for the prompt (it gets token
ids), but c512-c2048 on one D API server over gRPC were [not measured]; c256
(1 API server in both forms) was (§0).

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
- For the current EP MegaMoE adapter, use AITER with [ROCm/aiter#10366](https://github.com/ROCm/aiter/pull/10366) (`6bcbb1498`), where `MegaMoEV2` accepts `None` for the SiTUv2 betas. The adapter uses the fused-only `MegaMoEV2` API, the `w1` and `w1_scale` setters to switch layers, `SharedExpertInput` without `dense=`, and `shared_in_limit_violation`. The earlier minimum `ab1d4e690` applied only to the 392-expert (384 + 8) EP8 layout.
- The DSpark draft MoE gets no redundant slots at the measured head `d520e6e9a` (a default-path change of #4178 for any `--enable-eplb`). #4178's current head `d471c537b` keeps them for a draft layer whose shared expert is fused [source, not measured].
- Use it at c1280 and c2048 only. At c256-c768 (5-22 rows/rank) the redundant layout's own cost cancels the balance gain (c768, both without shared_in: x 186.1 with it vs 190.7 without); below c256 the warm-up is shorter than the arm point and the rebalance (~1.5 s migration) lands in the window.

### 5.5 Router (atomesh over gRPC), client

Both run on the D node; requests flow client → atomesh (`$ROUTER_PORT`,
OpenAI API) → P, then D, over gRPC (`atom.grpc.v1`). atomesh renders the
chat with its port of V4.1's encoder (chosen from `model_type` in
`config.json`, token for token as ATOM's server renders it), tokenizes with
fastokens (probed against the HuggingFace tokenizer at registration; it falls
back to HuggingFace on any mismatch), and sends the prompt to P and D as token
ids; P and D answer token ids, which atomesh detokenizes and streams. It
reads each worker's model, tokenizer path, chat template, end-of-sequence ids
and P's KV-transfer info from the servers (`GetModelInfo` /
`GetServerInfo`), so `--prefill` / `--decode` take `grpc://` URLs and no
bootstrap port. Prefill policy, decode policy and DP placement are the
HTTP router's: no `--dp-aware`, so each server's own DP balancer
(`share_cache` on P, `least_requests` on D) places the request, and
`ATOM_FRONTEND_PREFIX_HASH=1` hashes the prompt blocks from the ids in the
server's API process as before. The client and atomesh need nothing outside
`$ROUTER_IMAGE` and `$CLIENT_IMAGE`.

```bash
# start_router "grpc://P_HOST:PORT ..." (D node): one URL per P instance, in instance order (P instance i: BASE+100*(i+1)+50)
start_router() {
  local pf=() u; for u in $1; do pf+=(--prefill $u); done
  docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
    -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
    --entrypoint /usr/local/bin/atomesh $ROUTER_IMAGE launch --host $D_HOST --pd-disaggregation \
    --prefill-policy cache_aware --decode-policy cache_aware \
    --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
    --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL --fastokens-models '*' \
    --disable-circuit-breaker --request-timeout-secs 1800 \
    --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
    --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 16 \
    --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
    "${pf[@]}" --decode grpc://$D_HOST:$((BASE+150))
}
# ready when every worker is listed with "connection_mode":"gRPC" and "is_healthy":true:
#   curl -s http://$D_HOST:$ROUTER_PORT/workers
```

The routing flags are the ones the §2 runs used with the HTTP router;
`--fastokens-models '*'` and `--prepare-workers 16` are the gRPC front end's
own (measured at c256: preparation 0.9 ms per request, 0.02 ms queued,
atomesh 9-26% of one core).

**Known difference: reasoning text.** For a V4.1 chat in thinking mode (the
default), the gRPC router returns the reasoning and the closing `</think>` in
`content` with an empty `reasoning_content`; ATOM's HTTP server splits them.
`--reasoning-parser deepseek-r1` on the router did not change this in our
check, and thinking off (`chat_template_kwargs: {"thinking_mode": "chat"}`)
answers the same on both. Prompts tokenize identically (same `prompt_tokens`
on every checked chat) [measured, 12-06]. The AgentX client counts the
server's token usage and does not replay responses
(`AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0`), so the benchmark is not
affected; a client that reads `reasoning_content` is.

**AgentX client.** aiperf 0.12.0 inside `$CLIENT_IMAGE` (the SemiAnalysis
fork's `inferencex-agentx-mvp` scenario). The dataset is public:
`semianalysis_cc_traces_weka_062126` is the Hugging Face dataset
[`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
(measured snapshot `23f152f6f0f9399a85901b89a6458def0ef16729`), read from
`$CLIENT_HF/hub`. Seed the cache once (or let aiperf download it on first use):

```bash
docker run --rm --network=host -v $CLIENT_HF:/client-hf -e HF_HUB_CACHE=/client-hf/hub $CLIENT_IMAGE \
  python3 -c "from huggingface_hub import snapshot_download as s; print(s('semianalysisai/cc-traces-weka-062126', repo_type='dataset', revision='23f152f6f0f9399a85901b89a6458def0ef16729'))"
```

```bash
# start_client CONC DURATION (D node); output in $OUT/c$CONC/aiperf, log in `docker logs agentx-client`
start_client() {
  mkdir -p $OUT/c$1 $CLIENT_CACHE
  docker run -d --name agentx-client --network=host --ulimit nofile=65536:524288 \
    -v $CLIENT_HF:/client-hf -v $CLIENT_CACHE:/client-cache -v $MODEL_VIEW:$MODEL:ro -v $OUT/c$1:/new \
    -e AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 -e AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
    -e AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 -e AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
    -e AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
    -e AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true -e AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
    -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4 \
    -e AIPERF_DATASET_MMAP_CACHE_DIR=/client-cache/dataset_mmap -e XDG_CACHE_HOME=/client-cache \
    -e HF_HUB_CACHE=/client-hf/hub -e HF_DATASETS_CACHE=/client-cache/datasets \
    $CLIENT_IMAGE aiperf profile --scenario inferencex-agentx-mvp --url http://$D_HOST:$ROUTER_PORT \
    --endpoint /v1/chat/completions --endpoint-type chat --streaming \
    --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
    --concurrency $1 --benchmark-duration $2 \
    --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
    --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
    --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
    --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
    --public-dataset semianalysis_cc_traces_weka_062126 \
    --output-artifact-dir /new/aiperf --no-server-metrics
}
```

Every flag and variable above is what every point ran (only `--concurrency`
changes; `--benchmark-duration 3600`). The client first runs a warm-up phase
(10 requests per lane; 14,174 requests and about 15 minutes at c1280), then
the 3600 s profiling phase, then about 6 minutes of result processing at
c1280; it writes `profile_export.jsonl` (one line per request) and
`profile_export_aiperf.json` (summary) into `$OUT/c<conc>/aiperf/`.

### 5.6 Startup order, warm-up scripts and gates

Order (§5.9 gives it as commands for c1280):

1. Page cache drop (fadvise) on every Store node; Store master, then owners; Store gate: every owner `ready.json`, master capacity = the full size, memory PSI some/full avg10 = 0 twice.
2. P instances; wait for one `Mooncake KV registration complete` per rank (`wait_p`). Then D. Every P and D `/health` 200.
3. Router (atomesh over gRPC); startup gate: `max(32, 8 x P instances)` parallel + 8 serial requests through atomesh, all 200.
4. Pre-warm until two consecutive passes add 0 FlyDSL/aiter compiles on every P and D. On a new image the first passes compile for minutes; the c2048 upstream run (fresh cache, first run of aiter main's FlyDSL kernels) still compiled P0 21 / P1 9 / D 16 kernels in the first minutes of the window, so warm up longer on a fresh cache.
5. Rail gate (`railwarm.py`): each P instance must have one `PD_RAIL_READY` per P rank x non-primary NIC (14 per DEP2, 28 per DEP4) in the log of its current container start, no rail init/registration failure, and one round of 64 `max_tokens` 1 probes all 200. On `55f811b4c` the rails are registered at P startup (`initialize_rails()`, before `Mooncake KV registration complete`), so these lines already exist when the gate starts and it passes in the first round.
6. D-side EPLB points: before the client, D must have **no** `EPLB gate @interval` / `EPLB rebalance #` line. The client's warm-up then arms D, D rebalances once and logs `EPLB stopped after` on all eight ranks. This must happen **before** the profiling window (measured upstream: c1280 froze 4.4 min, c2048 4.7 min before the window).
7. P EPLB: one rebalance per P instance during the client warm-up, then frozen (`ATOM_EPLB_MAX_REBALANCES=1`); also no rebalance line before the client.
8. Client, full 3600 s. Watch P/D/Store logs for `-800` / `TRANSFER_FAIL` / `finishDestroy timed out` (expected 0).

**Scripts** (write once into `$SCRIPTS` on both nodes). `gate.py`,
`prewarm.py` and `railwarm.py` send OpenAI chat requests through atomesh
with the model name `$MODEL`; they need only Python 3 on the host.

```bash
cat > $SCRIPTS/fadv.py <<'EOF'
# fadv.py DIR...: drop the clean page cache of every file >= 64 MiB under DIR (posix_fadvise DONTNEED; no root,
# nothing deleted), then print MemFree per NUMA node (GiB). Run on every Store node before the Store starts.
import os, sys, time
def free():
    out = []
    for n in (0, 1):
        for l in open('/sys/devices/system/node/node%d/meminfo' % n):
            if 'MemFree' in l: out.append(int(l.split()[3]) >> 20)
    return out
t = time.time(); f0 = free(); nf = 0; nb = 0
for r in sys.argv[1:]:
    for d, _, fs in os.walk(r):
        for x in fs:
            p = os.path.join(d, x)
            try:
                if os.path.islink(p) or os.path.getsize(p) < (64 << 20): continue
                fd = os.open(p, os.O_RDONLY)
                try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); nf += 1; nb += os.fstat(fd).st_size
                finally: os.close(fd)
            except Exception: pass
print('fadvise DONTNEED %d files %.0f GiB in %.0fs; NUMA MemFree GiB before %s after %s' % (nf, nb / 2**30, time.time() - t, f0, free()))
EOF
cat > $SCRIPTS/gate.py <<'EOF'
# gate.py FRONT_URL N_P: startup gate. max(32, 8 x N_P) parallel then 8 serial chat requests (~3K tokens, max_tokens 8).
import concurrent.futures, json, sys, time, urllib.request, uuid
F, NP = sys.argv[1], int(sys.argv[2]); M = '/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
def call(i):
    body = {'model': M, 'messages': [{'role': 'user', 'content': 'HC startup probe %d sa ' % i + ('cache probe sentence. ' * 512)}],
            'max_tokens': 8, 'ignore_eos': True, 'temperature': 1, 'stream': False}
    req = urllib.request.Request(F + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'X-Request-ID': 'hc-gate-%d-%s' % (i, uuid.uuid4().hex[:6])})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as q: s = q.status; json.loads(q.read())
    except Exception as e: s = repr(e)[:300]
    return s, round(time.monotonic() - t, 2)
n = max(32, 8 * NP)
with concurrent.futures.ThreadPoolExecutor(min(n, 128)) as p: b = list(p.map(call, range(8, 8 + n)))
with concurrent.futures.ThreadPoolExecutor(1) as p: a = list(p.map(call, range(8)))
ok = all(s == 200 for s, _ in a + b); print('gate', ok, [t for _, t in a], [s for s, _ in a + b if s != 200][:3]); sys.exit(0 if ok else 1)
EOF
cat > $SCRIPTS/prewarm.py <<'EOF'
# prewarm.py FRONT_URL: one pass = 38 fresh prefixes (19 lengths 300..250,000 tokens x 2) + 18 cached-prefix
# continuations, 8 at a time, max_tokens 8, so the prefill shapes compile before the window. Exit 1 on any error.
import json,sys,time,uuid,concurrent.futures,urllib.request
F=sys.argv[1]; M='/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'; S='cache probe sentence. '
def call(text,mt=8):
    body={'model':M,'messages':[{'role':'user','content':text}],'max_tokens':mt,'ignore_eos':True,'temperature':1,'stream':False}
    req=urllib.request.Request(F+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','X-Request-ID':'prewarm-'+uuid.uuid4().hex[:8]})
    t=time.time()
    try:
        with urllib.request.urlopen(req,timeout=900) as q: r=json.loads(q.read()); return r['usage']['prompt_tokens'],time.time()-t,None
    except Exception as e: return 0,time.time()-t,repr(e)[:120]
n0,_,e=call('prewarm calib %s '%uuid.uuid4().hex+S*200); tps=max(n0/200.0,1.0) if n0 else 4.0
print('tokens per sentence %.2f (err %s)'%(tps,e),flush=True)
targets=[300,700,1500,2500,4096,6000,8192,10000,12288,16384,20000,24576,32768,49152,65536,98304,131072,180000,250000]
base={}
def mk(t):
    salt='prewarm %s '%uuid.uuid4().hex; base[t]=salt+S*int(t/tps); return base[t]
jobs=[mk(t) for t in targets for _ in range(2)]
with concurrent.futures.ThreadPoolExecutor(8) as p: res=list(p.map(call,jobs))
print('round1 fresh prefixes: n=%d errors=%d max_s=%.1f'%(len(res),sum(1 for r in res if r[2]),max(r[1] for r in res)),flush=True)
cont=[base[t]+S*int(x/tps) for t in (2500,8192,16384,49152,131072,250000) for x in (300,1200,3000)]
with concurrent.futures.ThreadPoolExecutor(8) as p: res2=list(p.map(call,cont))
print('round2 continuations: n=%d errors=%d max_s=%.1f'%(len(res2),sum(1 for r in res2 if r[2]),max(r[1] for r in res2)),flush=True)
sys.exit(1 if any(r[2] for r in res+res2) else 0)
EOF
cat > $SCRIPTS/railwarm.py <<'EOF'
# railwarm.py FRONT_URL P_GPUS P_CONTAINER... (run on the P node after wait_p, before the client).
# Counts rail readiness of the CURRENT start of each P container only (docker logs --since its State.StartedAt),
# so lines of an earlier start of a container with the same name never count. Readiness = PD_RAIL_READY lines
# (one per P rank and non-primary rail; a rank's own rail is never logged). On the 55f811b4c stack every rank
# registers all its rails at startup (RailEnginePool.initialize_rails(): PD_RAIL_READY per rail, then
# PD_RAILS_INITIALIZED ... failed=none, all before "Mooncake KV registration complete"), so a healthy P already
# has them when this gate starts; on a stack that registers rails lazily they appear during the probes. The
# gate records that start-of-gate baseline, prints it and the lines added since, and judges the total for the
# current start. Every 20 s it sends 64 parallel requests (max_tokens 1, ~60 sentences, fresh prefix) through
# atomesh. Pass = in the same round all 64 returned 200 AND for each NIC rdmaN the PD_RAIL_READY lines summed
# over the P containers == (P ranks on this node) - (P ranks on GPU N) AND no rail failure line
# (PD_RAIL_INIT_FAILED, PD_RAILS_INITIALIZED with failed != none, "previously failed", "Failed to register")
# in the current start. Fails at once on any non-200 probe (D, atomesh or P down), on a failure line, or on
# more PD_RAIL_READY lines than expected. Re-runs: each line is logged once per container start and never
# again, so a re-run on the same P containers reads the same startup lines and passes again only if 64/64
# return 200; a restarted P is judged on its new start alone. Timeout 1800 s. P_GPUS: the physical GPU
# indices of all P ranks of this node, e.g. 0,1,2,3,4,5. Exit 0 = RAIL_GATE_PASS.
import json, sys, time, uuid, subprocess, concurrent.futures, urllib.request
F, gpus, conts = sys.argv[1], [int(g) for g in sys.argv[2].split(',')], sys.argv[3:]
M = '/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'; S = 'rail warm probe sentence. '; MX = 1800; ndev = 8
expect = {'rdma%d' % d: len(gpus) - gpus.count(d) for d in range(ndev)}
PAT = 'PD_RAIL_READY|PD_RAIL_INIT_FAILED|PD_RAILS_INITIALIZED|previously failed|Failed to register'
def call(i):
    body = {'model': M, 'messages': [{'role': 'user', 'content': 'railwarm %d %s ' % (i, uuid.uuid4().hex) + S * 60}], 'max_tokens': 1, 'ignore_eos': True, 'temperature': 1, 'stream': False}
    t = time.time()
    try:
        req = urllib.request.Request(F + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'X-Request-ID': 'rw-%d-%s' % (i, uuid.uuid4().hex[:6])})
        with urllib.request.urlopen(req, timeout=900) as q: return q.status, time.time() - t
    except Exception as e: return repr(e)[:80], time.time() - t
def started(n):
    q = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}} {{.State.StartedAt}}', n], capture_output=True, text=True)
    v = q.stdout.split()
    if q.returncode or len(v) != 2 or v[0] != 'true': print('RAIL_GATE_FAIL P container not running:', n, q.stderr.strip()[:200]); sys.exit(1)
    return v[1]
since = {n: started(n) for n in conts}
def counts():
    c = {'rdma%d' % d: 0 for d in range(ndev)}; bad = []; perp = []
    for n in conts:
        if started(n) != since[n]: print('RAIL_GATE_FAIL', n, 'restarted during the gate'); sys.exit(1)
        q = subprocess.run(['bash', '-c', "set -o pipefail; docker logs --since %s %s 2>&1 | { grep -a -E '%s' || true; }" % (since[n], n, PAT)], capture_output=True, text=True)
        if q.returncode: print('RAIL_GATE_FAIL cannot read the log of', n, q.stderr.strip()[:200]); sys.exit(1)
        k = 0
        for l in q.stdout.splitlines():
            if 'PD_RAIL_READY' in l:
                k += 1
                for tok in l.split():
                    if tok.startswith('device='): c[tok[7:]] = c.get(tok[7:], 0) + 1
            elif 'PD_RAILS_INITIALIZED' in l:
                if 'failed=none' not in l: bad.append(l.strip()[-160:])
            else: bad.append(l.strip()[-160:])
        perp.append(k)
    return c, bad, perp
c0, bad0, perp0 = counts()   # start-of-gate baseline (startup registration on 55f811b4c), current container start only
print('at gate start: rails %s perP %s' % ([c0['rdma%d' % d] for d in range(ndev)], perp0), flush=True)
if bad0: print('RAIL_GATE_FAIL rail init / register failure at startup:', bad0[:3]); sys.exit(1)
t0 = time.time(); k = 0; rnd = 0
while True:
    rnd += 1
    with concurrent.futures.ThreadPoolExecutor(64) as p: r = list(p.map(call, range(k, k + 64)))
    k += 64; c, bad, perp = counts(); n200 = sum(1 for a in r if a[0] == 200)
    tot = [c.get('rdma%d' % d, 0) for d in range(ndev)]; exp = [expect['rdma%d' % d] for d in range(ndev)]
    new = [tot[d] - c0.get('rdma%d' % d, 0) for d in range(ndev)]
    ok = n200 == 64 and tot == exp and not bad and sum(c.values()) == sum(tot)
    print('%s round %d ok=%d/64 rails %s (new in gate %s) expect %s perP %s bad %d' % (time.strftime('%H:%M:%S', time.gmtime()), rnd, n200,
          tot, new, exp, perp, len(bad)), flush=True)
    if ok: print('RAIL_GATE_PASS %ds perP %s' % (time.time() - t0, perp)); sys.exit(0)
    if n200 < 64: print('RAIL_GATE_FAIL %d/64 probes failed, e.g.' % (64 - n200), [a[0] for a in r if a[0] != 200][:3]); sys.exit(1)
    if bad: print('RAIL_GATE_FAIL rail init / register failure:', bad[:3]); sys.exit(1)
    if any(tot[d] > exp[d] for d in range(ndev)) or sum(c.values()) != sum(tot): print('RAIL_GATE_FAIL more or unexpected PD_RAIL_READY lines than expected', dict(c)); sys.exit(1)
    if time.time() - t0 > MX: print('RAIL_GATE_FAIL timeout'); sys.exit(1)
    time.sleep(20)
EOF
```

**Gate functions** (part of `sa-env.sh`). `store_gate` and `all_compiles`
run on the D node and read the P node over `ssh $P_HOST` (passwordless ssh
from the D node to the P node; without it, run the P-node half by hand).

```bash
# memory PSI of this node: prints "some=X full=Y " (avg10); the gate wants "some=0.00 full=0.00 "
psi_mem() { awk '{split($2,a,"="); printf "%s=%s ", $1, a[2]}' /proc/pressure/memory; }
# store_gate NEED_BYTES: master capacity >= NEED and PSI 0 on both nodes, twice 30 s apart (up to 2 h), as measured
store_gate() {
  local ok=0 i cap pp pd
  for i in $(seq 240); do
    cap=$(curl -s -m 5 http://$STORE_MASTER_IP:$STORE_METRICS/metrics | awk '/^master_total_capacity_bytes/{printf "%d",$2}')
    pp=$(ssh $P_HOST "awk '{split(\$2,a,\"=\"); printf \"%s=%s \", \$1, a[2]}' /proc/pressure/memory"); pd=$(psi_mem)
    echo "$(date -u +%T) cap=${cap:-0} need=$1 P[$pp] D[$pd]"
    if [ "${cap:-0}" -ge $1 ] && [ "$pp" = "some=0.00 full=0.00 " ] && [ "$pd" = "some=0.00 full=0.00 " ]; then
      ok=$((ok+1)); [ $ok -ge 2 ] && { echo STORE_GATE_PASS; return 0; }
    else ok=0; fi
    sleep 30
  done; echo STORE_GATE_FAIL; return 1; }
# owners of this node: every owner directory has ready.json with all GiB allocated
owners_ready() { local f; for f in $STORE_DIR/owner-*/; do cat $f/ready.json 2>/dev/null || { echo "NOT READY $f: $(cat $f/progress.json 2>/dev/null)"; return 1; }; echo; done; }
# health URL...: every URL answers /health with 200
health() { local u; for u in "$@"; do [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 $u/health)" = 200 ] || { echo "not healthy: $u"; return 1; }; done; echo all healthy; }
# compiles CONTAINER...: FlyDSL / aiter kernel builds logged so far (sum over the containers of THIS node)
# (fails, instead of counting 0, when a container does not exist or its log cannot be read)
compiles() {
  local t=0 n c
  for n in "$@"; do
    c=$(set -o pipefail; docker logs $n 2>&1 | { grep -a -c -E 'FlyDSL AOT\] built|finish build' || true; }) || { echo "compiles: cannot read the log of $n" >&2; return 1; }
    t=$((t + c))
  done; echo $t; }
# all_compiles "P_CONTAINERS": P-node containers over ssh + atom-D here; fails if the ssh or any log read fails
all_compiles() {
  local p d
  p=$(ssh $P_HOST "$(declare -f compiles); compiles $1") && [[ $p =~ ^[0-9]+$ ]] || { echo "all_compiles: P-node count failed over ssh" >&2; return 1; }
  d=$(compiles atom-D) || return 1
  echo $((p + d)); }
# prewarm_loop "P_CONTAINERS": up to 8 passes; stop after two consecutive passes with 0 new compiles (as measured).
# Stops with PREWARM_FAIL on any prewarm.py error (a failed request) or failed compile count.
prewarm_loop() {
  local b a z=0 pass rc; b=$(all_compiles "$1") || { echo PREWARM_FAIL; return 1; }
  for pass in 1 2 3 4 5 6 7 8; do
    python3 $SCRIPTS/prewarm.py http://$D_HOST:$ROUTER_PORT | tail -n 3; rc=${PIPESTATUS[0]}
    [ $rc = 0 ] || { echo "PREWARM_FAIL: prewarm.py exit $rc in pass $pass (request errors)"; return 1; }
    a=$(all_compiles "$1") || { echo "PREWARM_FAIL: compile count failed in pass $pass"; return 1; }
    echo "prewarm pass $pass: new compiles +$((a-b))"
    if [ $a = $b ]; then z=$((z+1)); [ $z -ge 2 ] && { echo PREWARM_DONE; return 0; }; else z=0; fi; b=$a
  done; echo "PREWARM_NOT_SETTLED (our driver still went on if at least one pass added 0)"; return 1; }
# eplb_lines CONTAINER: rebalance lines so far (must be 0 before the client) and "EPLB stopped after" lines (= ranks once frozen)
eplb_lines() { echo "$1 rebalance=$(docker logs $1 2>&1 | grep -a -c -E 'EPLB gate @interval|EPLB rebalance #') stopped=$(docker logs $1 2>&1 | grep -a -c 'EPLB stopped after')"; }
```

### 5.7 Health checks (expected log lines)

| Where | Line | Points |
|---|---|---|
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
| `TRANSFER_FAIL` / `error: -800` on a P rank's Store loads; `Failed to complete transfers after 60000 ms`; `finishDestroy timed out … outstanding WRs`; `CQ completion timeout diagnostic outstanding=N`; ATOM `quarantined N transfer slot(s)`; one P rank stops admitting for ~60 s; TTFT spikes of 40-75 s | Known issue: under long runs Mooncake RDMA transfers can occasionally fail with `-800` after a transient NIC error (an upstream Mooncake fix is in progress); loads fall back to prefill, so output stays correct. | If a rank keeps failing, restart that P instance (or the point) before the measured window, or rerun. If an ATOM log line names the taint marker (`atomkv/store-tainted`), a failed save may still write the owners' memory and no P loads from this Store again: restart the Store and every P instance, then rerun the point. |
| A server fails to bind its port, or P/D handshake / DP master connections fail intermittently | port in the ephemeral range: Linux hands out 32768-60999 for outgoing connections, and Mooncake opens many | Keep every listening port (server, DP master/base, handshake, gRPC, router, Store) below 32768; the layout in §5.4 does. |
| Owner stuck in `alloc retry`, or memory PSI > 0, or later QP errors under memory pressure | page cache / THP fragmentation on the Store node | fadvise DONTNEED large files first, size the Store per §4 (no 1.36 TiB at c768), pin owners with `--cpuset-mems` to the NIC's NUMA node, start P only after the Store gate |
| `ImportError` for aiter `spec_verify_pick` or `q_nope_prestored_supported` at start | image older than the 12-01 nightly | use a newer image (§3.1) |
| D start-up error that `ATOM_EPLB_DECODE_STATS` needs an all-to-all backend | D on the DP gather path | `--all2all-backend high-throughput` (MoRI) or `rccl`; remove `ATOM_DISABLE_MORI_EP=1` |
| D `EPLB rebalance` inside the window; one ~1.5-2 s stall | warm-up shorter than the arm point | keep ARM_FORWARDS 3000 (c1280) / 8000 (c2048); check `EPLB stopped after` x8 before the window; do not use D-side EPLB below c1280 |
| FlyDSL/aiter compiles inside the window, TTFT spike in the first minutes | cold or foreign JIT cache | one persistent `CACHE` per image; pre-warm until 0 new compiles twice |
| P rank bound to the wrong NUMA node / NIC | GPUs selected by HIP index, or NICs not next to the GPUs | select GPUs by UUID in `ROCR_VISIBLE_DEVICES`; check the `NUMA bind` / `Auto-selecting RDMA devices` lines and the PCI buses |
| TTFT much higher than §2 with no errors | early handoff on (main's default) or P slower than measured | `ATOM_PD_EARLY_HANDOFF=0` on P; compare the P busy fraction with §2 (c1280 0.91-0.93, c2048 1.00 against 46K tok/s per instance) |
| D (or a single-node DEP server) fails during start-up warm-up with `ValueError: Tentative verification needs a prefix and sufficient window slack` | only on an older image: ATOM main with #4087 but without #4226 (e.g. a 12-04 nightly) | use `nightly_202612050750` or later (§0) |
| One D node consistently slower | node issue (one node of our pool was slow as D on every run) | screen SA nodes with a D-only step test (same D command, fixed load) before assigning D |

### 5.9 Quick start: one point end-to-end (c1280)

c1280 = P 3x DEP2 on P-node GPUs 0-5 + D DEP8 on the D node, 14 GPUs; Store
2 TiB = 2 x 512 GiB on the P node (rdma6, rdma7, NUMA 1) + 2 x 512 GiB on the D
node (rdma3 NUMA 0, rdma7 NUMA 1), master on the D node; P EPLB R=32, D-side
EPLB R=8 armed at 3000 forwards; router (atomesh over gRPC) and client on the D node. The c1280 numbers below were measured with the HTTP router behind an encoding ingress and D with 4 API servers; this gRPC form with 1 D API server is [not measured] at c1280 (§5.4 note).
Measured result to compare against (§2; measured on the 12-01 image + mounts, not on `nightly_202612050750`): x 154.3, y_SA 561,769, P90 E2E 72.1,
TTFT mean 925 ms, 196,456 requests, 0 errors. Measured timing: Store full
about 2 min after fadvise (200 s), P and D up after about 16 min, gate +
pre-warm + rail warm-up under 1 min on a warm cache, client warm-up 15 min,
window 60 min, result processing 6 min.

**Before the first point** (once): §5.1 one-time preparation with
`IMAGE=rocm/atom-dev:nightly_202612050750` and `SRC_MNT=()` (§5.1.1 A; B only
to reproduce the measured stack), the §5.3 templates in
`$STORE_DIR/tpl`, the §5.6 scripts in `$SCRIPTS`, the dataset in `$CLIENT_HF`, all on both nodes; passwordless
ssh from the D node to the P node. In every shell below, first:

```bash
source $WORK/sa-env.sh          # §5.1 + §5.2 + §5.3 + §5.4 H functions (start_p, start_d) + §5.5 + §5.6 functions
CONC=1280; STORE_MASTER_IP=$D_HOST; STORE_NOTIFY_ENV="-e MC_RDMA_NOTIFY_ENABLED=0"
```

| # | Step | Node | Command | Success when |
|---|---|---|---|---|
| 1 | Prepare | both | `docker ps -a --format '{{.Names}}' \| grep -E '^(atom-\|store-\|atomesh-router\|agentx-client)'`; `ss -ltn \| grep -c ":2[67][0-9][0-9][0-9] "`; `rm -rf $STORE_DIR/master $STORE_DIR/owner-*`; `mkdir -p $OUT/c$CONC` | no leftover container of these names, no listener in the port range, GPUs idle (`rocm-smi --showuse`) |
| 2 | fadvise | both | `python3 $SCRIPTS/fadv.py $MODEL_WEIGHTS <other large-file dirs on the node>` | prints MemFree per NUMA node; P node NUMA 1 well above 1,024 GiB, D node NUMA 0 and 1 each well above 512 GiB (measured after fadvise: P [1411, 1480], D [1395, 1355] GiB) |
| 3 | Store master | D | `store_master` | `docker ps` shows `store-master` Up; `curl -s http://$D_HOST:$STORE_METRICS/metrics \| grep -c '^master_'` > 0 |
| 4 | Store owners | P, then D | P: `store_owner $P_HOST rdma6 512 --cpuset-mems 1; store_owner $P_HOST rdma7 512 --cpuset-mems 1`. D: `store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1` | `owners_ready` on each node prints two `ready.json` with `"allocated_gib": 512, "cpu_roundtrip": true`; owner logs (`docker logs store-owner-<NIC>`): `STORE_COLLAPSE … result=0`, no endless `alloc retry` |
| 5 | Store gate | D | `store_gate 2199023255552` | `STORE_GATE_PASS` (capacity 2 TiB, PSI some/full = 0.00 on both nodes twice) |
| 6 | P | P | `start_p 0 2 1-2 rdma0,rdma1 32; start_p 1 2 3-4 rdma2,rdma3 32; start_p 2 2 5-6 rdma4,rdma5 32; wait_p 0 2; wait_p 1 2; wait_p 2 2` | `wait_p` returns (2 x `Mooncake KV registration complete` per instance); each P log: `EPLB runtime initialized: layers=20 ... num_physical=416 ep_size=2` x2, `NUMA bind`/`Auto-selecting RDMA devices` matching GPUs 0-5, no `EPLB rebalance` |
| 7 | D | D | `start_d 1 3000`, then `health http://$P_HOST:$((BASE+100)) http://$P_HOST:$((BASE+200)) http://$P_HOST:$((BASE+300)) http://$D_HOST:$((BASE+100))` (repeat until it passes) | `all healthy`; D log: `EPLB runtime initialized: layers=40 (0..39) num_logical=384 num_physical=392 ep_size=8` x8, `V4.1 mono decode off: EPLB decode statistics` x8, `experts/rank=49`, `MegaMoEV2 ... experts=392 ...small-input capacities`, no `EPLB gate`/`EPLB rebalance` |
| 8 | Router | D | `start_router "grpc://$P_HOST:$((BASE+150)) grpc://$P_HOST:$((BASE+250)) grpc://$P_HOST:$((BASE+350))"`; `until curl -s http://$D_HOST:$ROUTER_PORT/workers \| grep -q decode; do sleep 5; done` | `/workers` lists 3 prefill and 1 decode worker, each `"connection_mode":"gRPC"`, `"runtime_type":"atom"`, `"is_healthy":true` |
| 9 | Startup gate | D | `python3 $SCRIPTS/gate.py http://$D_HOST:$ROUTER_PORT 3` | `gate True`, all 40 requests 200 (measured at c256 over gRPC: 8 serial at 0.07 s) |
| 10 | Pre-warm | D | `prewarm_loop "atom-P0 atom-P1 atom-P2"` | `PREWARM_DONE`: two consecutive passes with `new compiles +0`; each pass `errors=0` (38 + 18 requests) |
| 11 | Rail warm-up | P | `python3 $SCRIPTS/railwarm.py http://$D_HOST:$ROUTER_PORT 0,1,2,3,4,5 atom-P0 atom-P1 atom-P2` | `at gate start` already `perP [14, 14, 14]` (startup registration), then `RAIL_GATE_PASS`, rails `[5, 5, 5, 5, 5, 5, 6, 6]`, `bad 0` (measured: first round) |
| 12 | EPLB pre-check | P and D | P: `for c in atom-P0 atom-P1 atom-P2; do eplb_lines $c; done`; D: `eplb_lines atom-D` | every line `rebalance=0 stopped=0` (synthetic warm-up traffic must not have triggered a rebalance) |
| 13 | Client | D | `start_client $CONC 3600`; follow with `docker logs -f agentx-client`. During its warm-up re-run step 12 until P shows `stopped=2` per instance and D `stopped=8`; then compare `docker logs -t atom-D 2>&1 \| grep -a 'EPLB stopped after' \| tail -n 1` with `docker logs -t agentx-client 2>&1 \| grep -a -m1 'Phase profiling'` | P frozen about 4 min and D about 11 min after client start (D: `EPLB armed by real decode load` → one `EPLB rebalance #1` → `EPLB stopped after 1 rebalances` x8), **before** `Phase profiling (profiling) started` (measured margin 4.8 min); then `docker wait agentx-client` prints `0` (about 80 min after start) |
| 14 | Collect results | D | see below | 0 errors, 0 `-800`, 0 compiles inside the window; x, y_SA, P90 E2E, TTFT close to the measured values above |
| 15 | Clean up | both | see below | none of the containers left; `$CACHE` kept |

Step 14, metrics (InferenceX definitions, the script ATOM uses for its own
dashboards):

```bash
python3 - $OUT/c$CONC/aiperf/profile_export.jsonl 14 $ATOM_SRC <<'EOF'
import json, sys; sys.path.insert(0, sys.argv[3] + '/.github/scripts/atomesh')
from interactivity import agentic_interactivity, agentic_throughput
p, g = sys.argv[1], int(sys.argv[2]); a = agentic_interactivity(p); t = agentic_throughput(p)
print('requests %d  x = 1000/P90 ITL = %.1f  P90 E2E = %.1f  y_SA = %.0f tok/s/GPU (span %.0f s, %d GPUs)'
      % (a['n_requests'], a['itl_value'], a['value'], t['total_tput_tps'] / g, t['duration_s'], g))
EOF
python3 -c "import json,sys; a=json.load(open(sys.argv[1])); print({k: a.get(k) for k in ('error_request_count','request_count','time_to_first_token','was_cancelled')})" $OUT/c$CONC/aiperf/profile_export_aiperf.json
# profiling window start (UTC) and compiles inside the window, per server container
S=$(docker logs -t agentx-client 2>&1 | grep -a -m1 'Phase profiling' | cut -c1-19)
docker logs -t atom-D 2>&1 | grep -a -E 'FlyDSL AOT\] built|finish build' | awk -v s=$S 'substr($1,1,19) >= s' | wc -l          # 0
ssh $P_HOST "for c in atom-P0 atom-P1 atom-P2; do docker logs -t \$c 2>&1 | grep -a -E 'FlyDSL AOT\] built|finish build' | awk -v s=$S 'substr(\$1,1,19) >= s' | wc -l; done"   # 0 0 0
# Store transfer failures (expected 0 everywhere)
for c in atom-D store-owner-rdma3 store-owner-rdma7; do echo "$c $(docker logs $c 2>&1 | grep -a -c -E 'TRANSFER_FAIL|error: -800|finishDestroy timed out')"; done
ssh $P_HOST "for c in atom-P0 atom-P1 atom-P2 store-owner-rdma6 store-owner-rdma7; do echo \"\$c \$(docker logs \$c 2>&1 | grep -a -c -E 'TRANSFER_FAIL|error: -800|finishDestroy timed out')\"; done"
# D-side EPLB frozen and realized acceptance length
docker logs atom-D 2>&1 | grep -a -c 'EPLB stopped after'                                                    # 8
curl -s http://$D_HOST:$((BASE+100))/metrics | grep -a '^atom:mtp_average_tokens_per_forward'               # 3.51
# keep the logs
for c in agentx-client atomesh-router atom-D store-master store-owner-rdma3 store-owner-rdma7; do docker logs -t $c > $OUT/c$CONC/$c.log 2>&1; done
```

Step 15, clean up (stop only this point's containers; keep `$CACHE`, the
sources and the model):

```bash
# D node
for c in agentx-client atomesh-router atom-D store-owner-rdma3 store-owner-rdma7 store-master; do docker stop -t 20 $c; docker rm $c; done
# P node (save the P logs first)
for c in atom-P0 atom-P1 atom-P2 store-owner-rdma6 store-owner-rdma7; do docker logs -t $c > $OUT/c$CONC/$c.log 2>&1; docker stop -t 20 $c; docker rm $c; done
```

Other points: the same 15 steps with the §1 layout and the §5.4 command of
the point (Store sizes and NICs, `start_p` / `start_d` arguments, `store_gate`
need = the point's Store size in bytes, `gate.py` and `railwarm.py` with the
point's P instances and GPUs, the §2 GPU count in step 14). c256 and c768
put the Store master and all owners on the P node (`STORE_MASTER_IP=$P_HOST`
in both nodes' shells; `store_gate` unchanged); c256 has no D-side EPLB (`start_d 1 0`,
D must show `stopped=0` and no `EPLB runtime initialized`).

### 5.10 With #4253 / #4254 (nightly from main `2823a5a` or later)

Both PRs are merged (12-06). Two switches turn them on. **Neither has been
run on the P/D layouts of this recipe** [not measured on P/D]; the commands
of §5.1-5.9 do not use them.

| PR | State | Switch | Where |
|---|---|---|---|
| ATOM [#4253](https://github.com/ROCm/ATOM/pull/4253): atomesh reaches ATOM over the gRPC Session (one stream per instance, one message per engine step) | merged 12-06 (`2823a5a`) | `--atom-grpc-session` | atomesh |
| ATOM [#4254](https://github.com/ROCm/ATOM/pull/4254): a P's Store loads start while a forward runs | merged 12-06 (`752fc23`) | `ATOM_OFFLOAD_MIDFORWARD_LOAD=1` | P only |

The first nightly with both is **`rocm/atom-dev:nightly_202612061605`**
(digest `sha256:702931f2c40e…`), built from main `2823a5a` by
[Nightly Docker Release run 47656357975](https://github.com/ROCm/ATOM/actions/runs/47656357975).
`nightly_202612050750` does not contain either PR.

1. Set `IMAGE=rocm/atom-dev:nightly_202612061605` and
   `ROUTER_IMAGE=rocm/atom-dev:nightly_202612061605` (or a later nightly;
   `STORE_IMAGE` follows `$IMAGE`), with a fresh `CACHE`
   (e.g. `CACHE=$WORK/cache-n1206`).
2. atomesh: add `--atom-grpc-session` to `start_router` (§5.5), e.g. after
   `--backend atom`. Without it atomesh sends one Generate call per request,
   as today.
3. P: after `p_env`, `XENV+=(-e ATOM_OFFLOAD_MIDFORWARD_LOAD=1)`. It needs
   `ATOM_OFFLOAD_LOAD_EVENT_WAIT`, which is on by default and which this
   recipe does not set: leave it unset (with `=0` the switch stays off and P
   logs a warning at startup). It acts only on a P/D producer with a Mooncake
   Store tier, without pipeline parallelism and with all TP ranks on one node,
   which every P of §5.4 is; do not set it on D (it stays off there and
   warns). In use: P's `[LOAD-WAIT]` line shows `midfwd` > 0; `midfwd_late`
   counts passes that ended after the forward's reply.
4. Optional, #4253 engine side: `ATOM_GRPC_ROUTER_PREFIX_HASH=1` on P and D
   (default 0) lets atomesh hash each prompt's prefix-block chain and the
   engine adopt it instead of hashing in its API process (it also needs
   `ATOM_FRONTEND_PREFIX_HASH=1`, already in `COMMON_ENV`). The engine checks
   the chain's fingerprint and rehashes only three links, so set it only where
   the gRPC ports (`+50`, §5.1) are reachable by atomesh alone.
   `--atom-grpc-session` works without it; leave it off unless that holds.
   In use: atomesh logs `ATOM Session opened` per instance; with the hash
   switch, `GetServerInfo`'s `session_counts` shows chains shipped.

What the PRs measured: #4253, a functional 1P1D GSM8K run over the Session
(no performance yet); #4254, a stand-alone P A/B (TTFT of Store-loaded
requests −13% to −20%) and GSM8K with Store hits, no multi-node P/D. Before
quoting §2 with them, rerun one point (c256, then c1280) and the §6 gate
with and without each switch.

## 6. Correctness gate (GSM8K)

Run once per deployment (and after any image change), on the deployed P/D
pair, with **natural acceptance** (remove `--spec-decode-acceptance-length`
on P and D), through atomesh, and for D-EPLB points **after** D has
logged `EPLB stopped after` (learned placement):

```bash
# D node. lm_eval 0.4.13 runs inside $IMAGE (the 12-06 P/D GSM8K run below, 0.935, ran it there); $WORK/hf caches the gsm8k dataset.
# Entry: atomesh (it serves /v1/completions over gRPC too)
EP=http://$D_HOST:$ROUTER_PORT
mkdir -p $WORK/hf $OUT/gsm8k
# The tokenizer is read inside the container from $MODEL (the §5.1 model view); host paths are not used.
docker run --rm --network=host -v $WORK/hf:/hf -e HF_HOME=/hf -v $OUT/gsm8k:/out \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  --entrypoint bash $IMAGE -c "lm_eval --model local-completions \
  --model_args model=$MODEL,base_url=$EP/v1/completions,num_concurrent=64,max_retries=3,tokenized_requests=False,tokenizer=$MODEL,trust_remote_code=True \
  --tasks gsm8k --num_fewshot 5 --limit 200 --log_samples --output_path /out/gsm8k"
```

Gate (our choice): flexible-extract ≥ 0.93 on the 200-question run (measured
baselines 0.945-0.950, one SE ≈ 0.016). Between 0.92 and 0.93, rerun on the
full 1,319 questions and require ≥ 0.925.

GSM8K on the upstream stack was measured single-node (DEP8 or DEP2, natural
acceptance, aiter main `ab1d4e690` FlyDSL on the 12-01 image); a P/D GSM8K run
on the upstream stack had not been done before 12-06 [measured]. On 12-06,
P/D c256 layout on `nightly_202612050750` (a4w4, natural acceptance), 200
questions 5-shot: **0.935 ± 0.018 through atomesh over gRPC**, 0.915 ± 0.020
through the HTTP router on the same servers (both at the gate boundary; same
SE range as the single-node a4w4 row below):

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

- **Forced acceptance 3.51** on every point: InferenceX's golden AL for this model, DSpark and 5 draft tokens (§5.2), so every submission of the model decodes the same number of tokens per step; the generated text is synthetic. Real acceptance on this workload is lower (historical real D acceptance about 2.87-2.89 in our earlier natural-acceptance runs), so do not compare forced and natural runs as the same workload. InferenceX also has a report-only AL gate (`infx/bench/al_gate.py`) that replays the SPEED-Bench coding prompts on an eval server with real acceptance; we have not run it.
- **TTFT tails at c2, c8, c16.** Rare stalls of about 70 s: at c2 one in minute 3 of the window hit 2 requests and is 48% of the TTFT sum (mean 521 ms vs P50 239 ms); c8 and c16 means are lifted by a few stalled requests while P50/P90 stay at the old level. Cause not isolated. c1, c4 and c32 had no such stall. The c64 main-stack run had one request at 67.5 s (TTFT mean 278 ms, P99 1.2 s).
- **c2048 TTFT spike in minute 5** (mean 13.5 s) is the workload: arrivals rise from about 27/s to 66/s; the local-tree run had 13.6 s in the same minute.
- **c256/c512 D-side EPLB not worth it** (older stack). c256 with it: 261.5 / 182.6K / TTFT 453 ms vs 266.0 / 182.4K without; D at 5.5-12.7 rows/rank gains nothing measurable.
- **c2048 4x DEP2 P is worse than 2x DEP4** (83.7 / 624.5K, about 4 minutes of global stall); keep 2x DEP4.
- **gpu-memory-utilization** stays at 0.9 (TP8 Mono D 0.65). Redundant experts cost KV: P with R=32 about 7.6 GB less per rank; D R=8 −1.8% KV blocks.
- **`--timeout-keep-alive 75`** on P/D (old recipe advice for the router's 50 s idle pool) was not set in these runs.
- **Low band (c1-c32) and c512 not re-run on the upstream stack.** The Mono branch merged (#4032) at a later head ("TP8 / DEP8 latency round") and main has #4001/#4221 since; c512 ran a local tree with aiter overlays. Re-validate c16 and c512 on `nightly_202612050750` (or later) before quoting them.
- **`nightly_202612050750` not yet measured.** It is code-equivalent to the measured c256-c2048 stack for the merged PRs, but also brings the §3.2 main commits, aiter `e161aeea8` for every op (measured: `ab1d4e690` FlyDSL only, other ops from the 12-01 image), a new base image and the image's stock Mooncake. Re-validate one point (c1280 or c2048, full 3600 s) and the GSM8K gate before quoting §2 on it. The upstream c512 figure (≈258.5 / 291K) is an estimate, not a run.
- **c2048 P is at its limit** on the upstream stack (busy 1.00-1.01); TTFT mean is 4% above the overlay run there. A third P instance does not fit 16 GPUs; 4x DEP2 was worse (next item).
- **Slow nodes.** One node of our pool was consistently slow as a D node; the earlier "#9116 slows D" readings (c2048, c768 + #9116) were that node's effect and are void.

## 8. Packaging

The measured runs mounted the ATOM tree and aiter's FlyDSL directories (aiter
main on the upstream points, overlays on the older points) from local copies.
With every PR merged, `rocm/atom-dev:nightly_202612050750` replaces those
mounts: SA needs only that image (P, D, atomesh, Store and lm_eval all run
from it, §5.1; `CLIENT_IMAGE` only to reproduce our measurement) and no
per-node source copies.

