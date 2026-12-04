# DeepSeek-V4.1-Flash P/D on MI355X (ATOM): smaller-P ladder for InferenceX (SA) deployment

Status as of 2026-12-04. Source of every number: the 3600 s points measured
2026-12-03/04 on MI355X (AgentX trace, InferenceX scoring). Every flag,
variable and mount below is copied from the launch spec the run actually used.

This recipe replaces the layouts of the merged recipe
[ROCm/ATOM#4112](https://github.com/ROCm/ATOM/pull/4112)
(`recipes/DeepSeek-V4.1-Flash-PD.md`, called "the old recipe" below) where the
new points are better per GPU. It is **not upstream-clean**: most points need
open PRs or local changes (see [Dependencies not in upstream main](#dependencies-not-in-upstream-main)).

**Naming.** `xPyD` counts instances: "P 2x DEP2 + D DEP8, 12 GPUs" is two
prefill instances of 2 GPUs each and one decode instance of 8 GPUs.

**Metrics** (same definitions as the old recipe, `run_interactivity.py` unchanged):

- x = 1000 / P90 ITL (tok/s/user).
- y_SA = Σ(ISL+OSL) of successful profiling records / their wall-clock span / all GPUs of the point (P included). InferenceX formula.
- P90 E2E = 1 / P90(request latency / OSL) (tok/s/user, higher is better; InferenceX `p90_e2e_norm_intvty`).
- Every point: AgentX scenario, 3600 s, 10 warm-up requests per lane, seed 42, forced acceptance `--spec-decode-acceptance-length 3.51` on P and D, 0 request errors, 0 compiles inside the window, 0 Store `-800`.

## 1. Best configuration per concurrency

| Conc | P instances (GPUs) | D (GPUs) | Total GPUs | Store (size, placement) | EPLB | MoE backend / aiter build | ATOM tree | Router |
|---|---|---|---:|---|---|---|---|---|
| c1 | 1x DEP2 (2), GPUs 4-5 | TP8 Mono (8), `--max-num-seqs 1`, capture `[1]`, poll 4 | 10 | 256 GiB, 1 owner on the P node (NIC `rdma3`), master on the P node | off (P and D) | P MegaMoE A8W4, aiter #8806 (merged lineage); D standard MoE, 11-26 files | Mono `697a3bb` (P and D) | frozen atomesh build |
| c2, c4, c8, c16 | 1x DEP2 (2), GPUs 0-1 | TP8 Mono (8), `--max-num-seqs 64`, Mono capture table, poll 16 | 10 | 256 GiB, 1 owner on the P node (`rdma7`), master on the D node | off | P MegaMoE A8W4, aiter **#9116 @ 3815e37e5** (unmodified); D standard MoE | Mono `697a3bb` + UUID patch on P | frozen |
| c32 | 1x DEP2 (2) | TP8 Mono (8), `--max-num-seqs 64` | 10 | as c2 | off | P aiter #8806; D standard MoE | as c2 | frozen |
| c64 | 1x DEP2 (2) | DEP8 Mono (8), MegaMoE, `--max-num-seqs 16`, capture 1-16 | 10 | as c2 | off | P **#9116 @ 1a354e242 + local overlay**, `bnt0ep1`; D **#9116 @ 1a354e242** | as c2 | frozen |
| c256 | 1x DEP2 (2) | DEP8 (8), 81-size capture, 1 API server | 10 | 256 GiB = 4 x 64 GiB on the P node (`rdma4`-`rdma7`) | P learn-once R=32; D off | MegaMoE A4W4; P `r16g` overlay (#8946 + `bnt0ep1` + R16 + #8975); D aiter main `4122ef51` | `ATOM-L3B-fix` + UUID patch | atomesh-main |
| c512 | 2x DEP2 (2+2) | DEP8 (8), 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4; P **#9116 @ 1a354e242 + overlay** (`bnt0ep1`, R16, #8975 files); D main `4122ef51` | `ATOM-L3B-fix` | atomesh-main |
| c768 | **pending: kit run** (see [Pending](#9-pending-results-c768-kit-and-c1280-kit)). Fallback, measured: 2x DEP2 (2+2) | DEP8 (8), 4 API servers | 12 | 1 TiB = 4 x 256 GiB on the P node | P learn-once R=32; D off | A4W4; P `r16g` overlay; D main `4122ef51` | `ATOM-L3B-fix` | atomesh-main |
| c1280 | **pending: kit run**. Fallback, measured: 3x DEP2 (2+2+2) | DEP8 (8), 4 API servers | 14 | 2 TiB, split 1:1: 2 x 512 GiB on the P node + 2 x 512 GiB on the D node (`rdma3` NUMA0, `rdma7` NUMA1), master on the D node | P learn-once R=32; D off | A4W4; P #9116 overlay; D main `4122ef51` | `ATOM-L3B-fix` | atomesh-main |
| c2048 | 2x DEP4 (4+4) | DEP8 (8) **D-EPLB kit**, 4 API servers | 16 | 2 TiB split 1:1 as c1280 | P learn-once R=64; **D learn-once R=8** (arm after 8000 real forwards) | A4W4; P `best8985` overlay (#8985 + R16 EP4 + T8985 switch + #8975); D **#9148 @ 8567e84a7** (on #9116 f86bef0ba) | P `ATOM-L3B-fix`; D `ATOM-L3B-fix-mega` | atomesh-main |

Settings common to every point (as the old recipe): DSpark 5, FP8 KV, FP4
index, block 16, `--gpu-memory-utilization 0.9` (TP8 Mono D: 0.65), P
`--max-num-batched-tokens 16384` / chunk 16384 / long-prefill threshold
8192 / `--dp-load-balance share_cache` / 1 API server, D
`--max-num-batched-tokens 1024`, prefill delayer off, base64 prompt ids, early
handoff **off** (`ATOM_PD_EARLY_HANDOFF=0`; c1 passes `1`, which the Mono
branch ignores), patched Mooncake on P, D and Store.

Router policy (every point, as measured): atomesh `--prefill-policy cache_aware
--decode-policy cache_aware --cache-threshold 1.0 --balance-abs-threshold 0
--balance-rel-threshold 1.0`; one `--prefill` per P instance.

## 2. Results against the old recipe (#4112)

y_SA and P90 E2E use the same script on both sides. c2-c16 baselines are the
11-26 stack (12 GPUs), so their x change includes the stack change.

| Conc | New layout (GPUs) | x (vs old) | y_SA tok/s/GPU (vs old) | P90 E2E (vs old) | TTFT mean (vs old) | TTFT P50 / P90 / P99 (ms) | Requests | D rows/rank, step (ms) | P ρ |
|---|---|---|---|---|---|---|---:|---|---|
| c1 | 1xDEP2 + TP8 Mono (10) | 1309.8 (+0.8%) | 3,402 (+20.0%) | 328.1 (−7.3%) | 315 (+2.9%) | 251 / 471 / 2,064 | 507 | 1.00, 2.58 | 0.006 |
| c2 | same, P #9116 | 1162.6 (+10.8%) | 3,599 (+14.0%) | 354.1 (−2.4%) | 521 (+100%, one ~70 s stall) | 239 / 474 / 1,221 | 551 | 1.02, 2.76 | 0.006 |
| c4 | same | 1109.3 (+6.3%) | 4,642 (+20.9%) | 376.8 (+0.2%) | 230 (+0.9%) | 181 / 414 / 845 | 888 | 1.06, 2.73 | 0.009 |
| c8 | same | 934.2 (+0.7%) | 7,495 (+21.1%) | 434.1 (−7.1%) | 312 (+59%, few stalled requests) | 163 / 402 / 887 | 1,537 | 1.23, 2.97 | 0.014 |
| c16 | same | 810.6 (+7.5%) | 12,763 (+18.7%) | 358.8 (−5.1%) | 340 (+72%, few stalled requests) | 174 / 402 / 1,155 | 2,843 | 1.39, 3.23 | 0.027 |
| c32 | 1xDEP2 + TP8 Mono (10) | 593.1 (−1.6%) | 27,519 (+21.3%) | 250.0 (−1.0%) | 360 (−19%) | 211 / 546 / 1,504 | 5,243 | 2.15, 4.30 | 0.05 |
| c64 | 1xDEP2 + DEP8 Mono (10) | 446.8 (+3.7%) | 53,269 (+21.9%) | 238.2 (+6.9%) | 312 (−57%) | 195 / 477 / 1,331 | 12,495 | 1.22, 6.77 | 0.12 |
| c256 | 1xDEP2 + DEP8 (10) | 266.0 (+0.1%) | 182,400 (+19.3%) | 123.4 (**−21.3%**) | 496 (**+58%**) | 351 / 845 / 2,875 | 43,517 | 5.49, 12.69 | 0.45 |
| c512 | 2xDEP2 + DEP8 (12) | 227.3 (+1.2%) | 283,900 (+0.4%) | 122.9 (+10.8%) | 447 (−20%) | 332 / 711 / 2,541 | 83,930 | 12.73, 14.94 | 0.44 |
| c768 fallback | 2xDEP2 + DEP8 (12), clean-mc800 (12-02) | 190.7 (−1.8%) | 411,700 (+4.4%) | 80.1 (old: not computed) | 890 (−60%) | 590 / 1,396 / 8,066 | 122,891 | 21.26, 17.44 | 0.64 |
| c768 kit | 2xDEP2 + DEP8 kit (12) | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| c1280 fallback | 3xDEP2 + DEP8 (14) | 134.5 (−0.4%) | 540,500 (+3.1%) | 66.8 (+60%) | 924 (−50%) | 643 / 1,370 / 6,986 | 191,312 | 45.3, 24.4 | 0.67 |
| c1280 kit | 3xDEP2 + DEP8 kit (14) | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |
| c2048 | 2xDEP4 + DEP8 kit (16) | 93.7 (+12.0%) | 667,900 (+3.7%) | 39.0 (+3.5%) | 1,792 (+2.2%) | 1,289 / 2,877 / 13,119 | 277,090 | 91.2, 34.8 | 0.73-0.74 |

Old-recipe values used: c1 1300.0 / 2,835 / 353.8 / 306; c2 1049.4 / 3,156 /
362.7 / 261; c4 1043.8 / 3,839 / 376.1 / 228; c8 927.6 / 6,189 / 467.1 / 196;
c16 753.8 / 10,754 / 378.0 / 198; c32 602.7 / 22,691 / 252.6 / 445; c64 431.0 /
43,709 / 222.8 / 728; c256 265.8 / 152,884 / 156.7 / 314; c512 224.7 / 282,778 /
111.0 / 559; c768 194.2 / 394,524 / – / 2,251; c1280 135.0 / 524,189 / 41.8 /
1,855; c2048 83.7 / 644,264 / 37.7 / 1,753.

Public B300 Dynamo reference (same y formula): c768 214.1 / 420.2K, c1280
175.4 / 576.6K, c2048 120.5 / 738.1K. c2048 here: 78% of B300 x, 90% of y.

**Trade-offs to know before submitting.**

- c1-c64: shrinking P from DEP4 to one DEP2 buys about +20% y per GPU at the same x. c256 also gains +19% y with x flat, but **TTFT mean +58% and P90 E2E −21%** (P ρ 0.45 instead of about 0.25). If SA's comparison weights E2E interactivity, the old c256 (P 2x DEP2, 12 GPUs) is the E2E-better point; both are on the ladder.
- c512 and c1280 keep the old shapes; the gain is TTFT (−20% / −50%) and P90 E2E (+11% / +60%) from P #9116 and the absence of Store `-800`, with y +0.4% / +3.1%.
- c2048: the D-EPLB kit gives x +12.0%, y +3.7% at an unchanged TTFT.

## 3. Dependencies not in upstream main

State checked 2026-12-04 ~10:00 BJ with `gh` (ATOM main `d58d429dc`, aiter main `7a8a0a374`).

| ID | Dependency | Measured version | Upstream state today | Notes |
|---|---|---|---|---|
| A1 | aiter [#9116](https://github.com/ROCm/aiter/pull/9116) "[FlyDSL] optimizations2" (MegaMoE EP2 large tune etc.) | `3815e37e5` (c2-c16 P, unmodified); `1a354e242` (c64 P/D, c512/c1280 P, kit P, with A3 patches re-applied on P) | **open**, head now `47e8ebac8`; base main `ecfa616d8`, mergeable state *dirty* (conflicts with main) | Since `3815e37e5`: only `mega_moe_config.py` (+tests). Since `1a354e242`: also `mega_moe_large_m.py`, `mega_moe_small_m.py`, `v41_shared_expert.py`. The newer head was not measured. |
| A2 | aiter [#9148](https://github.com/ROCm/aiter/pull/9148) MegaMoEV2 fused routes with EPLB redundant experts (EP2/EP4/EP8) | `8567e84a7` (rebased on #9116 `f86bef0ba`), D of the kit only | **open**, head now `05ad12fab`, stacked on #9116 (`base = binding_mega_moe_ep_1203_opt` at `47e8ebac8`) | `8567e84a7`..`05ad12fab` diverged (5 ahead / 4 behind): `mega_moe_config.py`, `mega_moe_small_m.py`, `v41_shared_expert.py`, AOT, tests changed. Not measured. Can only merge after #9116. |
| A3 | aiter local overlays: `bnt0ep1` (`AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`), R16 redundant layout (`AITER_MEGA_EP2_REDUNDANT=1`, R=32 on DEP2 / R=64 on DEP4), A4W4 #8985 schedule switch (`AITER_MEGA_EP4_A4W4_T8985=1`) | `tune.diff`, `red-config.diff`, `red-v2.diff` (re-applied on #9116 `1a354e242` for `aiter-9116-p`); in `r16g` and `best8985` overlays | **local, no PR** | Required by every P that runs EPLB R>0 (c256-c2048). #9148's native redundant path works on P but prefill measured ~4% slower (KIT §4.3), so the kit keeps the overlay on P. |
| A4 | aiter [#8946](https://github.com/ROCm/aiter/pull/8946) (GEMM2 in GEMM1 completion order) | `1c18a6bec`, inside the `r16g` overlay | **open**, head `bfb75cf69` | c256 P and c768-fallback P only. |
| A5 | aiter [#8975](https://github.com/ROCm/aiter/pull/8975) 4-wave MXFP8 GEMMs; [#8985](https://github.com/ROCm/aiter/pull/8985) EP4 MegaMoE | `1b8a09253`; `f45e1fb3b` | **merged** 12-03 / 12-02 (heads `2f9b5c184` / `c2df02325`) | Measured as file overlays at the old commits; the merged heads were not measured. |
| A6 | aiter main `4122ef51` MegaMoE (D at c256-c1280 non-kit), #8806/#8623 (Mono P), #8547/#8636/#8171 (common files) | as listed | merged | #8633 (part of the 11-26 D files of the TP8 Mono D) is **closed, not merged**; TP8 Mono D runs `--moe-backend standard`, so its MegaMoE files are not on the hot path. |
| B1 | ATOM latest-stack tree `ATOM-L3B-fix` | `de7d8ec1c` (branch `lirzhang/agentx-v41-recipe-de7d8ec1c`, pushed) + #3952 (merged) + [#3741](https://github.com/ROCm/ATOM/pull/3741) commits `ffb5dcb9e`, `2b824978c` (**open, draft**) + MegaMoE quant switch `ATOM_MEGA_MOE_QUANT` (**local**) + L3 `ATOM_MEGA_CAPTURE_LARGE` (**local**, one line in `flydsl_mega_experts.py`) + [#4064](https://github.com/ROCm/ATOM/pull/4064) first commit (merged 12-02) | **not upstream as a tree**; only the base branch is pushed | Packaged tree (2,846 files, md5-listed) available on request. Neither `ATOM_MEGA_MOE_QUANT` nor `ATOM_MEGA_CAPTURE_LARGE` exists on main. |
| B2 | UUID GPU selection patch (`numa_utils.py`, and `mooncake_connector.py` with the #4064 fence) | `diag-fix/` (hc stack, P and D), `diagB/numa_utils.py` (Mono P, c2-c64) | **local, no PR** | Maps a `GPU-<uuid>` in `ROCR_VISIBLE_DEVICES` back to the physical index for NUMA binding and matched-rail NIC choice. Needed whenever a P instance does not start at GPU 0. |
| B3 | D-EPLB kit ATOM changes (`ATOM-L3B-fix-mega`, 5 files: `eplb.py` decode stats + real-token arm, `model_runner.py`, `envs.py`, `deepseek_v41/runtime.py`, `flydsl_mega_experts.py` fast-path condition, `dspark.py` draft without EPLB) | `mega-eplb-pd/atom-mega-vs-L3B-fix.diff` (411 lines) | **local, no PR** | D of the kit only (c2048; c768/c1280 if the pending kits win). `ATOM_EPLB_DECODE_*`, `ATOM_EPLB_DECODER_LAYERS`, `ATOM_EPLB_PLACEMENT_DUMP` do not exist on main. |
| B4 | Mono branch `697a3bb` ([#4032](https://github.com/ROCm/ATOM/pull/4032)) | `697a3bb` | **merged 2026-12-04** at head `dcaa0b95b` (commit `a11d19d10` on main) | The merged head ("TP8 / DEP8 latency round") is later than what was measured; not measured. |
| C1 | Mooncake `-800` patch build | `206d6340` + `qp-err-recovery.diff`, `engine.cpython-312-x86_64-linux-gnu.so` md5 `ed4b8c3bb487775b2480ccb45378ccda`, `_store.cpython-312-x86_64-linux-gnu.so` md5 `84e0d99507b6c0e802ee7e59586d08d4`; env `MC_RDMA_RETIRE_ON_FLUSH=1`, `MC_RDMA_QP_ERR_WATCHDOG_MS=1000` | **local, no upstream PR** | Mounted over the image's `.so` in P, D, Store master and owners at **every** point. The image originals are `a40be195…` / `fdb2f51b…`. |
| D1 | ATOM [#4114](https://github.com/ROCm/ATOM/pull/4114) (D delta receive), [#4119](https://github.com/ROCm/ATOM/pull/4119) (block coalescing) | — | **open** (heads `1932e6f68`, `93a34855a`) | **Not used by any point in this recipe.** Measured separately: c64 TTFT mean −16% with both on (x, y flat); c2048: x 84.1 / y −2.1% / TTFT +47%, so not recommended at c2048. |
| E1 | atomesh router (frozen build for c1-c64; late-November main build for c256-c2048; exact commit not recorded), base64 encoding ingress, aiperf client image | as old recipe | not part of ATOM | Same as the old recipe. |
| E2 | Image `rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37` (aiter `7ecd46b07`, flydsl 0.5.3) | — | published | Every aiter change above is a file overlay over `/app/aiter-test`; the image's prebuilt `.so` modules are kept. |

### 3.1 Which point needs what

`✓` = used as measured; `–` = not used.

| Conc | A1 #9116 | A2 #9148 | A3 overlays | A4 #8946 | B1 L3B-fix tree | B2 UUID patch | B3 D-EPLB kit | B4 Mono 697a3bb | C1 Mooncake patch |
|---|---|---|---|---|---|---|---|---|---|
| c1 | – | – | – | – | – | – (UUIDs set, patch not mounted) | – | ✓ | ✓ |
| c2-c16 | ✓ P `3815e37e5` | – | – | – | – | ✓ P | – | ✓ | ✓ |
| c32 | – | – | – | – | – | ✓ P | – | ✓ | ✓ |
| c64 | ✓ P+D `1a354e242` | – | ✓ P (`bnt0ep1` only, no R) | – | – | ✓ P | – | ✓ | ✓ |
| c256 | – | – | ✓ P (`bnt0ep1` + R16) | ✓ P | ✓ (A4W4) | ✓ | – | – | ✓ |
| c512 | ✓ P | – | ✓ P | – | ✓ (A4W4) | ✓ | – | – | ✓ |
| c768 fallback | – | – | ✓ P | ✓ P | ✓ (A4W4) | ✓ | – | – | ✓ |
| c768 kit (pending) | ✓ P (+ base of A2) | ✓ D | ✓ P | – | ✓ P; D `-mega` | ✓ | ✓ D | – | ✓ |
| c1280 fallback | ✓ P | – | ✓ P | – | ✓ (A4W4) | ✓ | – | – | ✓ |
| c1280 kit (pending) | ✓ P | ✓ D | ✓ P | – | ✓ P; D `-mega` | ✓ | ✓ D | – | ✓ |
| c2048 | (base of A2) | ✓ D | ✓ P (R64 EP4 + T8985) | – | ✓ P (A4W4 + **L3**); D `-mega` | ✓ | ✓ D | – | ✓ |

## 4. Upstream-only variants and their expected cost

"Upstream-only" = ATOM main + aiter main (FlyDSL files mounted the same way, or
an image built from main) + the image's stock Mooncake. None of these
variants was run as a whole; costs are anchored on measured A/Bs where one
exists and are otherwise marked **estimate** or **unknown**.

Things that change automatically on main and were **not** in any measured point:

- Early handoff (#3773/#3976) defaults to on. Set `ATOM_PD_EARLY_HANDOFF=0` on P to match the measurements (the Mono branch had no early handoff at all).
- Shared-expert fusion into MegaMoE (ATOM #3894 / #3940 with aiter #8878 `shared_in`, all merged) turns itself on for MegaMoE target layers at MoE TP 1 when the aiter has `shared_in`. It only applies on the small-input route; it was not in any point here. P (all points) and D at c64-c2048 would pick it up; impact not measured.
- `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS` is not read on main (event-driven load wait is default); `ATOM_DP_IDLE_WHEN_BLOCKED` and `ATOM_PROMPT_IDS_B64` default on.

| Conc | Upstream-only variant | Missing vs measured | Expected cost |
|---|---|---|---|
| c1 | P 1xDEP2 on **GPUs 0-1** (no UUID patch needed when P starts at GPU 0) + D TP8 Mono, ATOM main, P MegaMoE from aiter main, stock Mooncake | Mono head differs (B4); Mooncake patch (C1) | **Small / unknown.** c1 itself ran without the UUID patch. Before the Mooncake patch, the old recipe reported Store `-800` only at c768 and c1280 (none at c256, c512, c2048). Re-validate once (main's Mono head is later than `697a3bb`). |
| c2-c16 | As c1 upstream variant with `--max-num-seqs 64`, Mono table, poll 16 | #9116 on P (A1) | **Small (estimate):** P ρ ≤ 0.03, so a slower P MegaMoE mainly adds prefill time to the few uncached tokens. Evidence: c1 and c32 without #9116 got the same +20%/+21% y. |
| c32 | As c1 upstream variant with the c32 D flags | UUID patch (B2) only | **~0** if P is placed on GPUs 0-1. |
| c64 | P as c32, D DEP8 Mono with aiter main MegaMoE | #9116 on P and D, `bnt0ep1` | **x about −3% (estimate):** the 11-30 c64 D with aiter main `4122ef51` stepped 6.96 ms at 1.25 rows/rank vs 6.77 ms with #9116 at 1.22. |
| c256, c512 | ATOM main + P without R16/`bnt0ep1`/#8946/#9116 (P EPLB with `num_redundant_experts` 0, or off) + D aiter main; MegaMoE **A8W4** (main has no A4W4 switch) | A3, A4, A1, B1 (A4W4 switch, L3, #3741), B2 | **Unknown; TTFT up, y probably flat.** P MegaMoE prefill per layer at 16K: main 5.9-6.6 ms vs 3.9-4.1 ms with #9116 + R32 (aiter9148-eplb-pd-gap), so P capacity drops by that factor times the MoE share of the P step; P ρ is 0.44-0.45 here. L3 does not apply (D at 5.5-12.7 rows/rank, below the 85-row small-route limit). A8W4 vs A4W4 on D at these batches was not isolated. Two P instances on one node need the UUID patch (or one P per node). |
| c768, c1280 | as c512 | same as c512, plus C1 matters | **Material (estimate):** P is the limit here (ρ 0.64-0.67 with the fast P). A slower P pushes ρ toward 1 → TTFT and y degrade. Without the Mooncake patch, the old recipe's c768 had `-800` on P0 for the whole window (y −4.2% and TTFT 2.5x vs the clean point) and c1280 for 24 minutes. |
| c2048 | P 2xDEP4 with aiter main (#8985 merged, no R64 / T8985), D aiter main, no L3, no kit | L3 (B1), kit (A2+B3), A3, A1 | **Large: about 62 / 511K (estimate)**, i.e. x −34%, y −23% vs this point. Anchors: L3 alone was +22.5% x / +17.1% y at c2048 (61.8 / 511.1K → 75.7 / 598.7K, 12-01); the kit adds +12% x / +3.7% y on top of the old recipe point. |

## 5. InferenceX KV-offload rule

Rule: the KV DRAM pool runs only on servers that also run inference workers;
per server at most 3 TB x (GPUs used on that server / 8) on MI355X.

| Conc | Server: GPUs used → allowance | Store on that server | OK |
|---|---|---|---|
| c1 | P node: 2 → 0.75 TB | 256 GiB (0.27 TB) | ✓ |
| c2-c64 | P node: 2 → 0.75 TB (master on the D node holds no KV) | 256 GiB (0.27 TB) | ✓ |
| c256 | P node: 2 → 0.75 TB | 256 GiB (0.27 TB) | ✓ |
| c512, c768 | P node: 4 → 1.5 TB | 1 TiB (1.10 TB) | ✓ |
| c1280 | P node: 6 → 2.25 TB; D node: 8 → 3 TB | 1 TiB + 1 TiB | ✓ |
| c2048 | P node: 8 → 3 TB; D node: 8 → 3 TB | 1 TiB + 1 TiB | ✓ |

**No point violates the rule** (unlike the old recipe's c512-c2048, which used
a dedicated Store host). Do not raise c768 to 1.36 TiB on a 4-GPU P node: on
12-02 that attempt failed to allocate (THP, large page cache) and the run
fell back to 1 TiB; at 1 TiB c768 starts evicting after about 60 minutes with
96.8% prompt-cache hits.

## 6. Deployment

### 6.1 Assets (both nodes)

On SA, stage these once; every aiter variable points at an `aiter/` package
directory (so that `$X/ops/flydsl/kernels/mega_moe` exists).

```bash
ATOM_IMAGE=rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
MODEL=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
MODEL_VIEW=<checkpoint config/tokenizer dir; weights link into /model-weights>   MODEL_WEIGHTS=<safetensors dir>
CACHE=<persistent cache dir: aiter-jit (seeded from the image), atom, mori>
P_HOST=<P node IP>  D_HOST=<D node IP>
MC_BUILD=<dir with the patched engine/_store .so (C1)>
# ATOM trees
ATOM_TREE_MONO=<ATOM 697a3bb>                         # c1-c64, P and D
DIAG_MONO=<dir with the UUID numa_utils.py for 697a3bb> # c2-c64 P
ATOM_TREE_L3B=<ATOM-L3B-fix, B1>                       # c256-c2048 P; D of non-kit points
ATOM_TREE_KIT=<ATOM-L3B-fix-mega, B1 + B3>             # D of kit points
DIAG_FIX=<dir with mooncake_connector.py + numa_utils.py (B2, built on B1)>   # c256-c2048, P and D
# aiter overlays (aiter/ package roots)
AITER_COMMON=<"aiter-next": the five non-MoE files>
AITER_1126=<11-26 ladder files (#8547 #8636 #8171 #8633)>    # TP8 Mono D
AITER_P8806=<aiter #8806 on #8623: mega_moe/ + communication_ops_utils.py>   # c1, c32 P
AITER_9116H=<aiter #9116 @ 3815e37e5: mega_moe/ + comm utils>                 # c2-c16 P
AITER_9116P=<#9116 @ 1a354e242 + tune.diff + red-config.diff + red-v2.diff, + #8975 @ 1b8a09253 files>  # c64 P (MoE only), c512/c1280 P, kit P
AITER_9116D=<#9116 @ 1a354e242: mega_moe/ + comm utils>                        # c64 D
AITER_R16G=<main 4122ef51 + #8946 @ 1c18a6bec + bnt0ep1 + R16 + #8975 @ 1b8a09253>   # c256, c768-fallback P
AITER_BEST8985=<#8985 @ f45e1fb3b + R16 (EP4) + T8985 switch + #8975 @ 1b8a09253>   # c2048 P
AITER_MAIN=<aiter main 4122ef51: mega_moe/ + comm utils>                      # D, c256-c1280 non-kit
AITER_9148H=<#9148 @ 8567e84a7 (on #9116 f86bef0ba): mega_moe/ + comm utils>   # D, kit points
# Router, ingress, client: as the old recipe (ROUTER_IMAGE, ATOMESH_BIN, INGRESS_*, AIPERF_IMAGE, ...)
GPU_UUID_ORDER=$(python3 -c "import subprocess,re; o=subprocess.check_output(['rocm-smi','--showuniqueid']).decode(); u={int(m.group(1)):'GPU-%016x'%int(m.group(2),16) for m in re.finditer(r'GPU\[(\d+)\]\s*:\s*Unique ID: 0x([0-9a-f]+)',o)}; print(','.join(u[i] for i in sorted(u)))")   # on the P node
uuids() { echo $GPU_UUID_ORDER | cut -d, -f$1; }   # uuids 1-2 = physical GPUs 0-1
```

The RDMA library mounts, `MC_GID_INDEX=1` and `MOONCAKE_DISABLE_HIP_DMABUF=1`
match our test cluster's AMD Pensando (ionic) NICs `rdma0`-`rdma7`; adjust to SA's
fabric. Verify after start that each P process maps the patched Mooncake
`.so` (`/proc/<pid>/maps` dev:inode = the mounted file) and that the ranks sit
on the intended PCI buses.

### 6.2 Common pieces (exact measured values)

```bash
RDMA_MNT=(--device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro)
MCSP=/opt/venv/lib/python3.12/site-packages/mooncake
MC_MNT=(-v $MC_BUILD/engine.cpython-312-x86_64-linux-gnu.so:$MCSP/engine.cpython-312-x86_64-linux-gnu.so:ro
        -v $MC_BUILD/_store.cpython-312-x86_64-linux-gnu.so:$MCSP/_store.cpython-312-x86_64-linux-gnu.so:ro)
MC_ENV=(-e MC_RDMA_RETIRE_ON_FLUSH=1 -e MC_RDMA_QP_ERR_WATCHDOG_MS=1000)
COMMON_ENV=(-e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 -e ATOM_MOONCAKE_MATCHED_RAILS=auto
  -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1
  -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0
  -e ATOM_FRONTEND_PREFIX_HASH=1 -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184
  -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN)
COMMON_ARGS=(--model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 --method dspark --num-speculative-tokens 5
  --state-checkpoint-interval-tokens 8192 --spec-decode-acceptance-length 3.51)
TAIL_ARGS=(--cudagraph-mode FULL --level 3 --disable-uvicorn-access-log --index-cache-dtype fp4
  --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 --dspark-config '{"confidence_schedule":false}')
DEP_ARGS=(--enable-dp-attention --enable-expert-parallel --moe-backend mega --all2all-backend high-throughput)
P_ARGS=("${DEP_ARGS[@]}" --dp-load-balance share_cache --long-prefill-token-threshold 8192)
P_CG='[1,2,4,8,16,24,32,48,64,96,128]'
D_CG_MONO='[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]'
D_CG_81='[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,68,72,76,80,84,85,88,92,96,100,104,108,112,116,120,124,128]'

# aiter overlay file lists
F_COMMON5=(configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv configs/model_configs/dsv41_bf16_tuned_gemm.csv
  ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py ops/gemm_op_a8w8.py ops/mhc.py)
F_COMMON4=("${F_COMMON5[@]:1}")       # without the dsv41 a8w8 CSV (the P overlay carries its own)
F_MOE=(ops/flydsl/kernels/mega_moe ops/flydsl/kernels/communication_ops_utils.py)
F_P12=(configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv
  configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv ops/batched_gemm_op_a8w8.py
  ops/flydsl/batched_gemm_a8w8_gfx950.py ops/flydsl/gemm_a8w8_mxfp8_4wave.py ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py
  ops/flydsl/kernels/communication_ops_utils.py ops/flydsl/kernels/gemm/mxscale_preshuffle.py ops/flydsl/kernels/mega_moe
  ops/flydsl/kernels/mxfp8_gemm_4wave.py ops/flydsl/kernels/mxfp8_scale_shuffle_triton.py ops/flydsl/mxscale_preshuffle_kernels.py)
F_1126=(configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py
  ops/flydsl/kernels/communication_ops_utils.py ops/flydsl/kernels/mega_moe/gemm1.py ops/flydsl/kernels/mega_moe/gemm_util.py
  ops/flydsl/kernels/mega_moe/mega_moe_config.py ops/flydsl/kernels/mega_moe/mega_moe_large_m.py
  ops/flydsl/kernels/mega_moe/mega_moe_small_m.py ops/gemm_op_a8w8.py ops/mhc.py)
ov() { local r=$1 f; shift; for f in "$@"; do OV+=(-v "$r/$f:/app/aiter-test/aiter/$f:ro"); done; }
diag() { OV+=(-v $1/numa_utils.py:/app/ATOM/atom/utils/numa_utils.py:ro)
         [ -f $1/mooncake_connector.py ] && OV+=(-v $1/mooncake_connector.py:/app/ATOM/atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py:ro); }

# run_atom NAME HOST PORT TREE ROLE TP SEQS CG [extra server args...]; uses arrays OV (mounts) and XENV (env)
run_atom() {
  local name=$1 host=$2 port=$3 tree=$4 role=$5 tp=$6 seqs=$7 cg=$8; shift 8
  local kvrole=kv_producer mbt=(); [ $role = D ] && { kvrole=kv_consumer; mbt=(--max-num-batched-tokens 1024); }
  docker run -d --name $name --network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288 \
    --cap-add=IPC_LOCK --security-opt=seccomp=unconfined --device /dev/kfd --device /dev/dri \
    --group-add video --group-add render "${RDMA_MNT[@]}" \
    -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro -v $tree:/app/ATOM \
    -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
    "${OV[@]}" "${MC_MNT[@]}" "${COMMON_ENV[@]}" "${XENV[@]}" "${MC_ENV[@]}" \
    -e ATOM_HOST_IP=$host -e ATOM_DP_MASTER_PORT=$((port + 2)) -e ATOM_DP_BASE_PORT=$((port + 10)) \
    $ATOM_IMAGE python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" \
    --server-port $port -tp $tp --data-parallel-master-ip $host \
    --data-parallel-master-port $((port + 2)) --data-parallel-base-port $((port + 10)) \
    --max-num-seqs $seqs "${mbt[@]}" \
    --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"$kvrole\", \"proxy_ip\": \"$host\", \"handshake_port\": $((port + 20)), \"protocol\": \"rdma\"}" \
    --cudagraph-capture-sizes "$cg" "${TAIL_ARGS[@]}" "$@"
}
# p_env HOST EH STORE_MASTER_IP STORE_NICS [OWNER_NICS]: the P env every point shares (sets XENV)
p_env() {
  local kvx="{\"mooncake_store.local_hostname\":\"$1\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$3:$STORE_RPC\",\"mooncake_store.metadata\":\"http://$3:$STORE_HTTP/metadata\",\"mooncake_store.rdma_devices\":\"$4\"${5:+,\"mooncake_store.owner_rdma_devices\":\"$5\"}}"
  XENV=(-e OFFLOAD_LOAD_WORKERS=1 -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=$2
        -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store
        -e ATOM_KV_OFFLOAD_EXTRA_CONFIG=$kvx -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824
        -e MC_TCP_BIND_ADDRESS=$1 -e ATOM_PROMPT_IDS_B64=1)
}
D_ENV0=(-e ATOM_ENABLE_PREFILL_DELAYER=0 -e MC_NUM_QP_PER_EP=1 -e ATOM_PROMPT_IDS_B64=1)
D_GPUS=(-e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
# hc-stack (c256-c2048) additions
HC_PENV=(-e MC_TRANSFER_TIMEOUT=300 -e ATOM_EPLB_MAX_REBALANCES=1 -e ATOM_MEGA_MOE_QUANT=a4w4 -e AITER_MEGA_EP2_REDUNDANT=1 -e MC_RDMA_NOTIFY_ENABLED=0)
HC_DENV=(-e MC_TRANSFER_TIMEOUT=300 -e ATOM_MEGA_MOE_QUANT=a4w4 -e ATOM_MEGA_CAPTURE_LARGE=1 -e MC_RDMA_NOTIFY_ENABLED=0)
p_eplb() { echo "{\"load_window_size\":128,\"rebalance_interval\":4096,\"num_redundant_experts\":$1}"; }
```

### 6.3 Mooncake Store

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
    --entrypoint python3 $ATOM_IMAGE -u /side/$sc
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

`STORE_NOTIFY_ENV` is empty at c1-c64 and `-e MC_RDMA_NOTIFY_ENABLED=0` at
c256-c2048 (as measured). Ports as measured: Mono points `STORE_RPC=24070
STORE_HTTP=24071 STORE_METRICS=24072`; hc points `26570/26571/26572`.

Before the Store: drop the node's page cache for large files with
`posix_fadvise(DONTNEED)` (privileged `drop_caches` was not available).
After it: wait until every owner wrote `ready.json` and the host's memory PSI
(some and full avg10) read 0 twice; only then start P.

### 6.4 Server configurations

Port layout (as measured): P instance `i` on `BASE + 100*(i+1)`, D on
`BASE + 100` of its node; DP master +2, DP base +10, handshake +20; router
`BASE+30`, ingress `BASE+40`. Mono points used `BASE=24000` (D 24500), hc
points 26000 (c256: 27000).

**M1, c1 (Mono, TP8 D, one sequence).**

```bash
# P node (also Store master + owner, router, ingress, client)
STORE_MASTER_IP=$P_HOST; store_master; store_owner $P_HOST rdma3 256
OV=(); ov $AITER_COMMON "${F_COMMON5[@]}"; ov $AITER_P8806 "${F_MOE[@]}"
p_env $P_HOST 1 $P_HOST rdma4,rdma5 rdma3
XENV+=(-e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$(uuids 5-6))   # GPUs 4-5, no UUID patch mounted
run_atom atom-P0 $P_HOST 24100 $ATOM_TREE_MONO P 2 128 "$P_CG" "${P_ARGS[@]}"
# D node
OV=(); ov $AITER_1126 "${F_1126[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_DISABLE_MORI_EP=1 -e ATOM_MONO_POLL_SLEEP_UNITS=4 "${D_GPUS[@]}")
run_atom atom-D $D_HOST 24500 $ATOM_TREE_MONO D 8 1 '[1]' --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
```

D log must show `V4.1 mono decode on` / `mono draft on` on all eight ranks.

**M2, c2 / c4 / c8 / c16 (Mono, P #9116).** M3 (c32) is identical except the
P MegaMoE overlay (`$AITER_P8806`).

```bash
# D node: Store master.  P node: one 256 GiB owner on rdma7.
STORE_MASTER_IP=$D_HOST; store_master                      # on the D node
STORE_MASTER_IP=$D_HOST; store_owner $P_HOST rdma7 256     # on the P node
OV=(); diag $DIAG_MONO; ov $AITER_COMMON "${F_COMMON5[@]}"; ov $AITER_9116H "${F_MOE[@]}"   # c32: $AITER_P8806
p_env $P_HOST 0 $D_HOST rdma0,rdma1 rdma7
XENV+=(-e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$(uuids 1-2))   # GPUs 0-1
run_atom atom-P0 $P_HOST 24100 $ATOM_TREE_MONO P 2 128 "$P_CG" "${P_ARGS[@]}"
OV=(); ov $AITER_1126 "${F_1126[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_DISABLE_MORI_EP=1 -e ATOM_MONO_POLL_SLEEP_UNITS=16 "${D_GPUS[@]}")
run_atom atom-D $D_HOST 24500 $ATOM_TREE_MONO D 8 64 "$D_CG_MONO" --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
```

**M4, c64 (Mono, DEP8 D, #9116 on P and D).**

```bash
# Store as M2.
OV=(); diag $DIAG_MONO; ov $AITER_COMMON "${F_COMMON5[@]}"; ov $AITER_9116P "${F_MOE[@]}"
p_env $P_HOST 0 $D_HOST rdma0,rdma1 rdma7
XENV+=(-e AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1 -e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$(uuids 1-2))
run_atom atom-P0 $P_HOST 24100 $ATOM_TREE_MONO P 2 128 "$P_CG" "${P_ARGS[@]}"
OV=(); ov $AITER_COMMON "${F_COMMON5[@]}"; ov $AITER_9116D "${F_MOE[@]}"
XENV=("${D_ENV0[@]}" -e ATOM_MONO_POLL_SLEEP_UNITS=16 "${D_GPUS[@]}")
run_atom atom-D $D_HOST 24500 $ATOM_TREE_MONO D 8 16 '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]' "${DEP_ARGS[@]}" --dp-load-balance least_requests
```

No EPLB on P or D at c1-c64 (the Mono branch P runs without EPLB).

**H, c256-c2048 (latest stack).** One function for P, one for D.

```bash
# start_p I TP GPUS(cut -f form) NICS R AITER_P TUNE_ENV(or "")
start_p() {
  local I=$1 TP=$2 G=$3 NICS=$4 R=$5 AP=$6 TUNE=$7
  OV=(); diag $DIAG_FIX; ov $AITER_COMMON "${F_COMMON4[@]}"; ov $AP "${F_P12[@]}"
  p_env $P_HOST 0 $STORE_MASTER_IP $NICS
  XENV+=("${HC_PENV[@]}" ${TUNE:+-e $TUNE} -e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$(uuids $G))
  run_atom atom-P$I $P_HOST $((BASE + 100 * (I + 1))) $ATOM_TREE_L3B P $TP 128 "$P_CG" "${P_ARGS[@]}" \
    --enable-eplb --eplb-config "$(p_eplb $R)"
}
# start_d API_SERVERS KIT(0|1) ARM_FORWARDS
start_d() {
  local API=$1 KIT=$2 ARMF=$3 tree=$ATOM_TREE_L3B moe=$AITER_MAIN extra=()
  [ $API -gt 1 ] && extra+=(--api-server-count $API)
  XENV=("${D_ENV0[@]}" "${HC_DENV[@]}")
  if [ $KIT = 1 ]; then
    tree=$ATOM_TREE_KIT moe=$AITER_9148H
    XENV+=(-e ATOM_EPLB_DECODE_STATS=1 -e ATOM_EPLB_DECODE_ARM_TOKENS=20000000 -e ATOM_EPLB_DECODE_ARM_FORWARDS=$ARMF
           -e ATOM_EPLB_MAX_REBALANCES=1 -e ATOM_EPLB_DECODER_LAYERS=1 -e ATOM_EPLB_PLACEMENT_DUMP=/root/.cache/atom/placement-sa.json)
    extra+=(--enable-eplb --eplb-config '{"load_window_size": 1000, "rebalance_interval": 4000, "num_redundant_experts": 8}')
  fi
  XENV+=("${D_GPUS[@]}")
  OV=(); diag $DIAG_FIX; ov $AITER_COMMON "${F_COMMON5[@]}"; ov $moe "${F_MOE[@]}"
  run_atom atom-D $D_HOST $((BASE + 100)) $tree D 8 128 "$D_CG_81" "${DEP_ARGS[@]}" --dp-load-balance least_requests "${extra[@]}"
}
wait_p() { until [ "$(docker logs atom-P$1 2>&1 | grep -c 'Mooncake KV registration complete')" -ge $2 ]; do sleep 5; done; }
```

Expected startup lines: P `EPLB runtime initialized: ... num_physical=416 ep_size=2`
(DEP2; DEP4 with R=64 likewise) and `MegaMoEV2 ... large-input route`; non-kit D
`[MEGA-CAPACITY] built capacity=1024, ep=8, experts/rank=48`, no EPLB; kit D
`experts/rank=49`, `EPLB runtime initialized: layers=40 (0..39) num_logical=384 num_physical=392 ep_size=8`,
`MegaMoEV2 mtpr=1024 experts=392 ... small-input capacities (256, 512), large-input route`,
`[MEGA-FASTPATH] experts=392 (49/rank) fused_layout=True`.

### 6.5 Per-point calls (latest stack)

`BASE=26000` (c256 measured 27000), Store master port base `BASE+570`
(`STORE_RPC=$((BASE+570)) STORE_HTTP=$((BASE+571)) STORE_METRICS=$((BASE+572))`),
`STORE_NOTIFY_ENV="-e MC_RDMA_NOTIFY_ENABLED=0"`.

```bash
# c256: Store 4 x 64 GiB on the P node; 1 P; D 1 API server; router/ingress/client ran on the D node
STORE_MASTER_IP=$P_HOST; store_master; for n in rdma4 rdma5 rdma6 rdma7; do store_owner $P_HOST $n 64; done
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_R16G AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1; wait_p 0 2
start_d 1 0                                  # on the D node

# c512: Store 4 x 256 GiB on the P node; 2 P (#9116 overlay)
STORE_MASTER_IP=$P_HOST; store_master; for n in rdma4 rdma5 rdma6 rdma7; do store_owner $P_HOST $n 256; done
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_9116P AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_9116P AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1; wait_p 0 2; wait_p 1 2
start_d 4 0

# c768 fallback (clean-mc800, 12-02): as c512 but P overlay $AITER_R16G
# c768 kit (pending): as c512 (P $AITER_9116P) and   start_d 4 1 3000

# c1280 fallback: Store 2 TiB split 1:1, master on the D node, owners pinned to the NIC's NUMA node
STORE_MASTER_IP=$D_HOST; store_master                                                      # D node
store_owner $P_HOST rdma3 512 --cpuset-mems 0; store_owner $P_HOST rdma7 512 --cpuset-mems 1   # P node
store_owner $D_HOST rdma3 512 --cpuset-mems 0; store_owner $D_HOST rdma7 512 --cpuset-mems 1   # D node
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_9116P AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_9116P AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 2 2 5-6 rdma4,rdma5 32 $AITER_9116P AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1; wait_p 0 2; wait_p 1 2; wait_p 2 2
start_d 4 0
# c1280 kit (pending): same, with   start_d 4 1 3000

# c2048 (kit): Store as c1280; 2 x DEP4 P on the whole P node
start_p 0 4 1-4 rdma0,rdma1,rdma2,rdma3 64 $AITER_BEST8985 AITER_MEGA_EP4_A4W4_T8985=1
start_p 1 4 5-8 rdma4,rdma5,rdma6,rdma7 64 $AITER_BEST8985 AITER_MEGA_EP4_A4W4_T8985=1; wait_p 0 4; wait_p 1 4
start_d 4 1 8000
```

As measured, D also carried `--torch-profiler-dir /root/.cache/atom/prof-<point>`
(never triggered) and the kit D dumped its learned placement to
`/root/.cache/atom/placement-<point>.json`.

### 6.6 Router, ingress, client, warm-up

Router, encoding ingress and AgentX client commands are the old recipe's
(`--prefill` once per P instance in instance order, `--decode` once; ingress
with `ATOM_FRONT_IDS_B64=1 ATOM_FRONT_SPLICE_BODY=1`, `--processes 4 --workers 16
--queued 8192 --max-connections 8192`; client `aiperf profile --scenario
inferencex-agentx-mvp ... --concurrency N --benchmark-duration 3600`, all other
client flags unchanged). Order and gates, as measured:

1. Page cache drop (fadvise), Store up, Store gate (all owners `ready.json`, memory PSI some/full 0 twice).
2. P up (one `Mooncake KV registration complete` per rank), then D up, both `/health`.
3. Router and ingress; startup gate `gate.py` (32 parallel + 8 serial, all 200).
4. Pre-warm `prewarm.py` until two consecutive passes add 0 FlyDSL/aiter compiles on every P and D.
5. Rail warm-up (`max_tokens` 1 rounds) until each P instance logs one `PD_RAIL_READY` per P-rank x D-NIC (14 per DEP2, 28 per DEP4) and no `Failed to register`.
6. Kit only: before the client, D must have **no** `EPLB gate @interval` / `EPLB rebalance #` line. The client's warm-up then arms D (20M real tokens or `ARM_FORWARDS` real forwards), D rebalances once (~1.5 s migration) and logs `EPLB stopped after` on all eight ranks. This must happen before the profiling window starts (c2048: D froze 15 minutes after client start, inside warm-up).
7. P EPLB: one `EPLB_FROZEN` per P instance during the client warm-up (no arm file, `ATOM_EPLB_MAX_REBALANCES=1`).
8. Client, full 3600 s. Watch P/D/Store logs for `error: -800` / `TRANSFER_FAIL` (expected 0).

## 7. Caveats

- **Forced acceptance 3.51 and A4W4** (c256-c2048, `ATOM_MEGA_MOE_QUANT=a4w4`): fixed workload for comparability, synthetic text. For a real-acceptance or accuracy check, remove `--spec-decode-acceptance-length` on P and D. Kit P/D GSM8K (natural acceptance on D) was 0.950 / 0.955 after the D rebalance vs 0.945 base.
- **TTFT tails at c2, c8, c16.** Rare stalls of about 70 s: at c2 one in minute 3 of the window hit 2 requests and is 48% of the TTFT sum (mean 521 ms vs P50 239 ms); c8 and c16 means are lifted by a few stalled requests while P50/P90 stay at the old level. Cause not isolated. The same layouts at c1, c4 and c32 had no such stall.
- **c256/c512 kit not worth it.** c256 kit: 261.5 / 182.6K / 129.3 / TTFT 453 ms (D migration in the first window minute) vs non-kit 266.0 / 182.4K; D at 5.5-12.7 rows/rank gains nothing measurable (D-only: −1.2% at 32 rows, −12.7% at 128). The c512 kit was stopped by the user. The kit is for c2048 (and c768/c1280 if the pending runs show a gain).
- **Kit below c256 is out of scope**: warm-up (~2.6 min at c64) is shorter than the arm point, so the rebalance lands in the window (seen at c64: one ~2 s stall, ITL P99 17 ms in that minute).
- **Slow nodes.** One node in our pool was consistently slow as a D node; earlier "#9116 slows D" readings (c2048, c768 + #9116) were that node's effect and are void. Screen SA nodes with a D-only step test (same D command, fixed load) before assigning D.
- **c2048 4x DEP2 P is worse than 2x DEP4** (A arm 83.7 / 624.5K, about 4 minutes of global stall); keep 2x DEP4.
- **Shared-expert fusion** (ATOM #3894/#3940 + aiter #8878) helps only the MegaMoE small-input route and is not in any of these points; on an upstream-main build it turns on by itself.
- **gpu-memory-utilization** stays at the command's value (0.9; TP8 Mono D 0.65). Redundant experts cost KV: P with R=32 about 7.6 GB less per rank; kit D R=8 −1.8% KV blocks.
- **Early handoff off.** All points ran with `ATOM_PD_EARLY_HANDOFF=0` (or on the Mono branch, which lacks it). On main the default is on; set 0 to reproduce.
- **`--timeout-keep-alive 75`** on P/D (old recipe advice for the router's 50 s idle pool) was not set in these runs.

## 8. Software packaging

The measured runs mounted the ATOM trees, aiter overlays and the patched Mooncake build listed in
[Dependencies not in upstream main](#dependencies-not-in-upstream-main) from local copies. For SA, package
them into one image (or a tarball with md5 lists) instead of per-node copies.

## 9. Pending results: c768 kit and c1280 kit

Both are running (all EPLB frozen before the window: c768 P 01:12-01:13 /
D 01:20 UTC; c1280 P 01:57 / D 02:03 UTC). Expected results about 10:40
(c768) and 11:20 (c1280) Beijing time.

| Point | Layout | x | y_SA | P90 E2E | TTFT mean / P50 / P90 / P99 | Requests / errors / -800 | D rows, step | vs fallback | Adopt? |
|---|---|---|---|---|---|---|---|---|---|
| c768 kit | P 2xDEP2 #9116 + D DEP8 kit, Store 1 TiB on P | `<x>` | `<y>` | `<e2e>` | `<ttft>` | `<req>` | `<rows, ms>` | vs 190.7 / 411.7K / 80.1 / 890 | `<yes/no>` |
| c1280 kit | P 3xDEP2 #9116 + D DEP8 kit, Store 2 TiB 1:1 | `<x>` | `<y>` | `<e2e>` | `<ttft>` | `<req>` | `<rows, ms>` | vs 134.5 / 540.5K / 66.8 / 924 | `<yes/no>` |

Suggested rule: adopt the kit row only if y_SA and x are both not lower than
the fallback and the 0-error / 0 `-800` / D-frozen-before-window checks hold;
then update Section 1, 2 and 3.1 for that point (dependencies A2 + B3 added).