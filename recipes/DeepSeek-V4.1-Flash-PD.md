# DeepSeek V4.1-Flash P/D disaggregation on MI355X

**Naming.** `xPyD` counts instances, not GPUs: x prefill (P) instances and y
decode (D) instances. Each instance's shape and GPU count are written next to
it, for example "1P1D: P DEP4 (4 GPUs) + D DEP8 (8 GPUs), 12 GPUs" or
"2P2D: 2x P DEP4 + 2x D DEP8". Run labels inside the commands (such as
`4p8d_dep8`) and the chart's file name keep their original GPU-count names;
they are only labels.

This recipe covers these P/D deployments of DeepSeek-V4.1-Flash on MI355X:

- **The AgentX ladder c1-c2048 on two or three nodes, 12-16 GPUs.** For every concurrency the best measured configuration, with a complete, copyable launch configuration:
  - c1, c32: P DEP4 (4 GPUs) + D TP8 Mono (8 GPUs), 12 GPUs, on the Mono review branch ([c1](#c1), [c32](#c32));
  - c64: P DEP4 + D DEP8 Mono, 12 GPUs ([c64](#c64));
  - c2, c4, c8, c16: P DEP4 + D TP8 Mono on the 11-26 stack ([c2](#c2), [c4](#c4), [c8](#c8), [c16](#c16));
  - c256, c512, c768: P 2x DEP2 (EPLB) + D DEP8, 12 GPUs, latest stack ([c256](#c256), [c512](#c512), [c768](#c768));
  - c1280: P 3x DEP2 (EPLB) + D DEP8, 14 GPUs, latest stack ([c1280](#c1280));
  - c2048: P 2x DEP4 (EPLB) + D DEP8, 16 GPUs, latest stack ([c2048](#c2048)).
- **Earlier multi-P layouts at c1280 and c2048** (11-28/11-29), superseded by the points above but kept for what they showed, in [Earlier multi-P measurements](#earlier-multi-p-measurements-at-c1280-and-c2048-superseded).
- **1P1D on one node, 8 GPUs** (P DEP4 (4 GPUs) + D DEP4 (4 GPUs), TTFT-optimized for AgentX C256), in the appendix [Single-node 1P1D](#appendix-single-node-1p1d-ttft-optimized-agentx-c256).

## AgentX ladder (c1-c2048, 3600 s)

![DeepSeek-V4.1-Flash P/D on MI355X: token throughput per GPU vs P90 interactivity (AgentX, 3600 s)](DeepSeek-V4.1-Flash-PD-4P8D-AgentX-curve.png)

The chart shows the 11-26 ladder (c1-c768, 12 GPUs, red solid line) against
public InferenceX reference curves (B300 Dynamo vLLM FP4, B200 and MI355X
vLLM); the faint red dashed line is the same points on the earlier aiperf
basis. It has not been redrawn with the 2026-12-02 points; the tables below
are the current numbers.

Every point ran DeepSeek-V4.1-Flash-1017 with the same image, the AgentX
scenario, a 3600 s benchmark duration, 10 warm-up requests per lane, seed 42
and forced acceptance (`--spec-decode-acceptance-length 3.51` on P and D).
The ATOM tree, aiter files and layout depend on the point; see
[Best configuration per concurrency](#best-configuration-per-concurrency).

- **x = 1000 / P90 ITL** (tokens/s per user, from aiperf's per-request ITL).
- **y = total tok/s / GPUs**: sum of input + output tokens (server token
  counts) over the successful profiling records, divided by the wall-clock
  span of those records (earliest request start to latest request end), divided
  by every GPU of the point (12, 14 or 16), P included.
- **P90 E2E interactivity = 1 / P90(request latency / OSL)** (tokens/s per
  user including TTFT; per request, aiperf `request_latency` divided by its
  output tokens, P90 across the same records as y, then inverted). This is
  InferenceX's `p90_e2e_norm_intvty` (`infx/results/agentic/request_metrics.py`).
  It was computed for the 11-26 points only.

**y definition.** y = Σ(ISL+OSL) of successful profiling records ÷ their
wall-clock span ÷ GPUs (SemiAnalysis InferenceX formula,
`infx/results/agentic/request_metrics.py`). Earlier revisions used aiperf's
`total_token_throughput`, whose denominator includes the grace and
cancel-drain period, understating y by about 8% (3,930 s against a record span
of about 3,625 s at c256-c768; about 0.8% at c1-c32, whose aiperf window was
3,630 s). The span equals aiperf's own `benchmark_duration` on every point.
The same formula reproduces SemiAnalysis's published B300 c256 value:
(6,655,596,341 + 44,759,287) tokens ÷ 3,625.23 s ÷ 12 = 154,021 tok/s/GPU.
x is unchanged.

### Best configuration per concurrency

Status as of 2026-12-02. "Latest stack" is described in
[Latest stack (c512-c2048)](#latest-stack-c512-c2048); "Mono branch" and
"11-26 stack" in [Software stack](#software-stack).

| Concurrency | Layout (GPUs) | Stack | x | y | TTFT mean (ms) | Measured | Status |
|---|---|---|---:|---:|---:|---|---|
| [c1](#c1) | 1P1D: P DEP4 (4) + D TP8 Mono (8), 12 | Mono branch | 1300.0 | 2,835 | 306 | 2026-11-30 | measured |
| [c2](#c2), [c4](#c4), [c8](#c8), [c16](#c16) | 1P1D: P DEP4 (4) + D TP8 Mono (8), 12 | 11-26 stack | see [Points](#points) | | | 2026-11-25 | measured; not rerun on the Mono branch |
| [c32](#c32) | 1P1D: P DEP4 (4) + D TP8 Mono (8), 12 | Mono branch | 602.6 | 22,691 | 445 | 2026-11-30 | measured |
| [c64](#c64) | 1P1D: P DEP4 (4) + D DEP8 Mono (8), 12 | Mono branch | 431.0 | 43,709 | 728 | 2026-11-30 | measured |
| [c256](#c256) | 2P1D: P 2x DEP2 (2+2) + D DEP8 (8), 12 | latest stack | 265.8 | 152,884 | 314 | 2026-12-02 | measured (Store on the P node) |
| [c512](#c512) | 2P1D: P 2x DEP2 (2+2) + D DEP8 (8), 12 | latest stack | 224.7 | 282,778 | 559 | 2026-12-02 | measured |
| [c768](#c768) | 2P1D: P 2x DEP2 (2+2) + D DEP8 (8), 12 | latest stack | 194.2 | 394,524 | 2,251 | 2026-12-02 | measured, conservative (Store `-800` on P0) |
| [c1280](#c1280) | 3P1D: P 3x DEP2 (2+2+2) + D DEP8 (8), 14 | latest stack | 135.0 | 524,189 | 1,855 | 2026-12-02 | measured |
| [c2048](#c2048) | 2P1D: P 2x DEP4 (4+4) + D DEP8 (8), 16 | latest stack | 83.7 | 644,264 | 1,753 | 2026-12-02 | measured |

Reference, public InferenceX B300 (Dynamo vLLM FP4, disaggregated, same y
formula): c768 P 2x DEP2 + D DEP8, 12 GPUs, x 214.1 / y 420.2K; c1280
P 3x DEP2 + D DEP8, 14 GPUs, x 175.4 / y 576.6K; c2048 P 4x DEP2 + D DEP8,
16 GPUs, x 120.5 / y 738.1K. The latest points reach 91% / 94% (c768), 77% /
91% (c1280) and 69% / 87% (c2048) of B300's x / y.

### Points

| Point | Topology (GPUs) | D shape | x | y | P90 E2E interactivity (tok/s/user) | TTFT mean / P50 / P90 / P99 (ms) | ITL mean / P50 / P90 / P99 (ms) | Requests |
|---|---|---|---:|---:|---:|---|---|---:|
| [c1](#c1) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 1`, capture `[1]`, poll 4 | 1300.0 | 2,835 | - | 306 / 247 / 448 / 2,126 | - / 0.729 / 0.769 / 1.239 | 507 |
| [c2](#c2) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 64`, Mono capture table, poll 16 | 1049.4 | 3,156 | 362.7 | 261 / 228 / 427 / 1,073 | 0.852 / 0.813 / 0.953 / 1.567 | 568 |
| [c4](#c4) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 64`, Mono capture table, poll 16 | 1043.8 | 3,839 | 376.1 | 228 / 180 / 402 / 1,053 | 0.838 / 0.811 / 0.958 / 1.449 | 878 |
| [c8](#c8) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 64`, Mono capture table, poll 16 | 927.6 | 6,189 | 467.1 | 196 / 159 / 341 / 684 | 0.888 / 0.827 / 1.078 / 1.371 | 1,516 |
| [c16](#c16) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 64`, Mono capture table, poll 16 | 753.8 | 10,754 | 378.0 | 198 / 154 / 356 / 971 | 1.002 / 0.946 / 1.327 / 1.817 | 2,856 |
| [c32](#c32) | P DEP4 + D TP8 Mono (12) | `--max-num-seqs 64`, Mono capture table, poll 16 | 602.6 | 22,691 | - | 445 / 192 / 501 / 5,005 | - / 1.120 / 1.660 / 3.174 | 5,215 |
| [c64](#c64) | P DEP4 + D DEP8 Mono (12) | DEP8 MegaMoE, `--max-num-seqs 16`, capture 1-16, poll 16 | 431.0 | 43,709 | - | 728 / 191 / 530 / 18,564 | - / 1.976 / 2.320 / 2.847 | 12,350 |
| [c256](#c256) | P 2x DEP2 + D DEP8 (12) | as c512, but 1 API server | 265.8 | 152,884 | - | 314 / 237 / 504 / 1,536 | 3.573 / 3.592 / 3.763 / 4.226 | 43,654 |
| [c512](#c512) | P 2x DEP2 + D DEP8 (12) | MegaMoE large route in graphs, 81-size capture table, 4 API servers | 224.7 | 282,778 | - | 559 / 374 / 880 / 4,002 | 4.259 / 4.248 / 4.451 / 5.215 | 83,568 |
| [c768](#c768) | P 2x DEP2 + D DEP8 (12) | as c512 | 194.2 | 394,524 | - | 2,251 / 1,342 / 4,630 / 14,157 | 4.797 / 4.876 / 5.150 / 5.377 | 118,626 |
| [c1280](#c1280) | P 3x DEP2 + D DEP8 (14) | as c512 | 135.0 | 524,189 | - | 1,855 / 1,085 / 4,029 / 11,194 | 6.710 / 6.899 / 7.408 / 8.173 | 186,894 |
| [c2048](#c2048) | P 2x DEP4 + D DEP8 (16) | as c512 | 83.7 | 644,264 | - | 1,753 / 1,239 / 2,822 / 13,147 | 10.913 / 11.275 / 11.948 / 13.572 | 269,014 |

Every point had 0 request errors and was not cancelled. "-": not computed
for that point (mean ITL was not kept for the Mono-branch points; P90 E2E
interactivity was computed for the 11-26 points only). Compiles inside the
measurement window (FlyDSL AOT / aiter JIT): 0 on P and D for c2, c8, c256,
c768 and c1280; c512 P 0 and D 1; D 0 for c32 and c64 (P not counted); P 3 (c4), P 8 (c16);
c2048 P0 44 + P1 13 and D 0, all but one in the first minute of the window.
For c1 the pre-warm's last pass added 0 compiles; compiles inside the window
were not counted.

| Point | Total tok/s | Output tok/s | D batch / rank | D step (ms) | Mean ISL | Mean OSL | Prefix-cache read |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | 34,020 | - | 1.00 | 2.66 | - | - | 97.9% |
| c2 | 37,877 | 244 | 1.03 | - | 238.7K | 1,549 | 98.1% |
| c4 | 46,067 | 312 | 1.06 | - | 187.8K | 1,284 | 97.7% |
| c8 | 74,269 | 493 | 1.22 | - | 175.1K | 1,171 | 98.2% |
| c16 | 129,047 | 819 | 1.42 | - | 161.6K | 1,032 | 98.1% |
| c32 | 272,292 | 1,572 | 2.12 (TP8: whole D) | 4.27 | - | - | - |
| c64 | 524,508 | 3,558 | 1.25 | 6.96 | - | - | - |
| c256 | 1,834,607 | 11,313 | 5.53 | 12.7 | 151.3K | 1,018 | 97.0% |
| c512 | 3,393,334 | 22,174 | 12.8 | 15.1 | 146.1K | 1,043 | 96.5% |
| c768 | 4,734,289 | 31,041 | 20.2 | 17.1 | 143.8K | 1,028 | 96.2% |
| c1280 | 7,338,642 | 48,740 | 43.2 | 23.9 | 141.5K | 1,025 | 96.4% |
| c2048 | 10,308,219 | 68,813 | 96.6 | 39.0 | 138.1K | 1,005 | 96.6% |

D step is derived: server-side ITL mean x 3.51 tokens per forward. At c2048
the window average includes the ramp; in the steady part (minutes 6-52) D
held 113.3 requests per rank at 40.4 ms per step. "-": not recorded.

Superseded 11-26 points (same layout as the c1, c32, c256, c512 and c768 rows
of the 11-26 ladder, P DEP4 + D TP8 Mono or D DEP8, 12 GPUs; their full
commands are in the previous revision of this recipe, ROCm/ATOM #3984; the
11-26 c256 commands are also kept in [c256](#c256)):

| Point | x | y | TTFT mean (ms) | Replaced by |
|---|---:|---:|---:|---|
| c1 (P DEP4 + D TP8 Mono, 11-26 stack) | 1244.6 | 2,830 | 271 | c1 on the Mono branch: x +4.5%, same y |
| c32 (P DEP4 + D TP8 Mono, 11-26 stack) | 469.6 | 22,831 | 291 | c32 on the Mono branch: x +28%, same y, TTFT tail worse (see [c32](#c32)) |
| c256 (P DEP4 + D DEP8, 11-26 stack) | 257.7 | 151,919 | 407 | c256 on the latest stack: x +3.1%, y +0.6%, TTFT mean -23% |
| c512 (P DEP4 + D DEP8, 11-26 stack) | 203.6 | 273,135 | 1,170 | c512 on the latest stack: x +10.4%, y +3.5%, TTFT mean -52% |
| c768 (P DEP4 + D DEP8, 1 TiB Store, 11-26 stack) | 160.7 | 375,861 | 2,707 | c768 on the latest stack: x +21%, y +5% |

### Per-point configuration summary

| Point | Stack | P | D | D `--max-num-seqs` | D capture sizes | D API servers | Store | Early handoff |
|---|---|---|---|---:|---|---:|---|---|
| c1 | Mono branch | DEP4, MegaMoE, no EPLB | TP8 Mono, `--moe-backend standard`, poll 4, `--gpu-memory-utilization 0.65` | 1 | `[1]` | 1 | 256 GiB on the P node | variable set to 1, no effect (the branch has no early handoff) |
| c2-c16 | 11-26 stack | DEP4, MegaMoE, no EPLB | TP8 Mono, standard MoE, poll 16, 0.65 | 64 | Mono table (1-64) | 1 | 256 GiB on the P node | on (old #3773 revision) |
| c32 | Mono branch | DEP4, MegaMoE, no EPLB | TP8 Mono, standard MoE, poll 16, 0.65 | 64 | Mono table (1-64) | 1 | 256 GiB on the P node | off |
| c64 | Mono branch | DEP4, MegaMoE, no EPLB | DEP8 Mono, MegaMoE, poll 16, 0.9 | 16 | 1-16 | 1 | 256 GiB on the P node | off |
| c256 | latest stack | as c512 | as c512 | 128 | 81 sizes | 1 | 256 GiB (4 x 64 GiB) on the P node | off |
| c512 | latest stack | 2x DEP2, MegaMoE A4W4, EPLB (32 redundant experts) | DEP8 MegaMoE A4W4, large route in graphs, 0.9 | 128 | 81 sizes | 4 | 256 GiB (4 x 64 GiB) on a dedicated host | off |
| c768 | latest stack | as c512 | as c512 | 128 | 81 sizes | 4 | 2 TiB (4 x 512 GiB) on a dedicated host | off |
| c1280 | latest stack | 3x DEP2, as c512 | as c512 | 128 | 81 sizes | 4 | 2 TiB on a dedicated host | off |
| c2048 | latest stack | 2x DEP4, MegaMoE A4W4 with #8985, EPLB (64 redundant experts) | as c512 | 128 | 81 sizes | 4 | 2 TiB on a dedicated host | off |

Settings common to all points: D EPLB off; DSpark 5 with forced acceptance
`--spec-decode-acceptance-length 3.51` on P and D; FP8 KV, FP4 index, block
size 16; P with MegaMoE, `--max-num-batched-tokens 16384`, chunk 16384,
long-prefill threshold 8192, `--dp-load-balance share_cache`, a single API
server; D `--max-num-batched-tokens 1024`; prefill delayer off on P and D;
base64 prompt token ids (`ATOM_PROMPT_IDS_B64=1` on P and D; ingress with
`ATOM_FRONT_IDS_B64=1`). Prefix caching is on by default (no flag passed).
On the 11-26 and latest stacks P also sets
`ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20` and `ATOM_DP_IDLE_WHEN_BLOCKED=1`
(the measured trees had them off by default; see
[PRs used and how to configure them](#prs-used-and-how-to-configure-them)).
`--gpu-memory-utilization` is the value in each point's command; do not raise
it (P runs 0.9; with redundant experts P already has about 7.6 GB less KV
per rank).

### Latest stack (c512-c2048)

The c256, c512, c768, c1280 and c2048 points (2026-12-02) share one software
stack (the section title keeps its original range).
P and D run the same image and ATOM tree; they differ in the aiter files.
PR states are as of 2026-12-02; #4177 is the PR that adds this switch. Rows
marked "local change" are not in a PR; they are listed so that the tree can
be rebuilt.

**ATOM tree** (`$ATOM_TREE_LATEST`, P and D), in order of application:

| Part | Ref | State | What it does | Setting |
|---|---|---|---|---|
| base | [`lirzhang/agentx-v41-recipe-de7d8ec1c`](https://github.com/ROCm/ATOM/tree/lirzhang/agentx-v41-recipe-de7d8ec1c) (`de7d8ec1c`) | branch | the 11-26 ladder tree (see [Software stack](#software-stack)): MegaMoE #3187 T1, old revisions of #3772, #3773 and #3777, #3854 | as in the ladder |
| EPLB empty-window fix | [#3952](https://github.com/ROCm/ATOM/pull/3952) (cherry-pick) | merged 2026-11-30 | lets a P/D prefill instance use EPLB | `--enable-eplb` on P |
| DP sync packing | [#3741](https://github.com/ROCm/ATOM/pull/3741) commits `ffb5dcb9e`, `2b824978c` | open (draft); requires PR #3741 (not yet merged) | per-step DP sync packs and reads its rows in one call; host only | none |
| MegaMoE quantization switch | [#4177](https://github.com/ROCm/ATOM/pull/4177) | in main (#4177) | `ATOM_MEGA_MOE_QUANT` = `auto` (default, = `a8w4`), `a8w4` or `a4w4`, read at model build (these runs used an earlier local form of the same switch); `a4w4` quantizes the MegaMoE activations to MXFP4 for the target layers (these runs' local form also did so for the draft layers; in main the draft's MoE keeps the checkpoint's a8w4) | `ATOM_MEGA_MOE_QUANT=a4w4` on P and D |
| MegaMoE large route in decode graphs ("L3") | local change (no PR), one line in `flydsl_mega_experts.py` (`_max_tokens_hint`) | not upstream | lets a captured decode graph above the small-input capacity take MegaMoE's fused large-input route instead of the staged route | `ATOM_MEGA_CAPTURE_LARGE=1` on D |
| D write-event fence | [#4064](https://github.com/ROCm/ATOM/pull/4064), first commit `1d2b21ec0` | open; requires PR #4064 (not yet merged) | D's Mooncake write thread waits on a CUDA event recorded at `start_load_kv` instead of `torch.cuda.synchronize()`, which had stalled all eight DP ranks for 8-21 ms several times a second | `ATOM_PD_WRITE_EVENT_FENCE=1` (the default in the PR) |
| UUID GPU selection | local two-file patch (no PR), mounted from `$DIAG_PATCH_LATEST` | not upstream | maps a `GPU-<uuid>` entry of `ROCR_VISIBLE_DEVICES` back to its physical index for NUMA binding and the matched-rail NIC choice (`atom/utils/numa_utils.py`, `atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py`, the latter built on the tree's connector, #4064 included) | `ROCR_VISIBLE_DEVICES=<UUIDs>`, `ATOM_GPU_UUID_ORDER=<UUIDs of GPUs 0-7>` on P |

`#4064`'s second commit (`b7068b771`, records the fence per request after
its staging row is taken) came after these runs and was not measured.

**Not in the measured tree:**

- Early handoff. The tree has the old #3773 revision, and every P sets
  `ATOM_PD_EARLY_HANDOFF=0`, so early handoff was **off** (EH=0) at c256 and
  c512-c2048.
  #3773 (merged 2026-11-30) and its follow-up
  [#3976](https://github.com/ROCm/ATOM/pull/3976) (merged 2026-12-02; answer at
  the first prefill commit, default `1`) are on main; #3976 was not used here.
- Eager rail registration, [#4044](https://github.com/ROCm/ATOM/pull/4044)
  (merged 2026-12-02): every matched Mooncake rail registered at startup in
  parallel, and a ready rail no longer waits on another rail's lock. The
  measured tree registers rails lazily; the runs warmed every rail before
  the window instead (see [Latest-stack setup](#latest-stack-setup-c512-c2048)).
  On current main #4044 is in place and needs no setting.

**aiter.** The image's aiter, with these files bind-mounted over
`/app/aiter-test` (the image's prebuilt `.so` modules are kept):

| Overlay | Used by | Files | Source |
|---|---|---|---|
| `$AITER_COMMON` | P and D | `configs/model_configs/dsv41_bf16_tuned_gemm.csv`, `ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py`, `ops/gemm_op_a8w8.py`, `ops/mhc.py`; on D also `configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv` | the ladder's aiter files (#8547, #8636, #8171, #8633), with 11 extra bf16 GEMM rows (N=32320) that this layout does not use |
| `$AITER_D_MOE` | D | `ops/flydsl/kernels/mega_moe/` (directory), `ops/flydsl/kernels/communication_ops_utils.py` | aiter main [`4122ef51`](https://github.com/ROCm/aiter/commit/4122ef5186e2a6e14f6dc383e62ca4b92dba9793) |
| `$AITER_P_DEP2` | P DEP2 (c256, c512, c768, c1280) | `mega_moe/`, `communication_ops_utils.py`, and the ten #8975 files (below) | aiter main `4122ef51` + [#8946](https://github.com/ROCm/aiter/pull/8946) at `1c18a6bec` (MegaMoEV2 large_m: GEMM2 in GEMM1 completion order) + local EP2 tuning `bnt0ep1` (`AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`) + local redundant-expert layout (`AITER_MEGA_EP2_REDUNDANT=1`) + [#8975](https://github.com/ROCm/aiter/pull/8975) at `1b8a09253` |
| `$AITER_P_DEP4` | P DEP4 (c2048) | as `$AITER_P_DEP2` | [#8985](https://github.com/ROCm/aiter/pull/8985) at `f45e1fb3b` (EP4 MegaMoE scheduling) + local redundant-expert layout for EP4 (`AITER_MEGA_EP2_REDUNDANT=1`) + local switch that gives A4W4 #8985's 16K schedule (`AITER_MEGA_EP4_A4W4_T8985=1`, bit-identical output) + #8975 at `1b8a09253` |

The ten #8975 files (4-wave MXFP8 GEMMs for DSv4.1 dense and batched
`wo_a`): `configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`,
`configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv`,
`ops/batched_gemm_op_a8w8.py`, `ops/flydsl/batched_gemm_a8w8_gfx950.py`,
`ops/flydsl/gemm_a8w8_mxfp8_4wave.py`,
`ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py`,
`ops/flydsl/kernels/gemm/mxscale_preshuffle.py`,
`ops/flydsl/kernels/mxfp8_gemm_4wave.py`,
`ops/flydsl/kernels/mxfp8_scale_shuffle_triton.py`,
`ops/flydsl/mxscale_preshuffle_kernels.py`.

aiter PR states (2026-12-02): #8946, #8975 and #8985 are open, so each
**requires PR #8946 / #8975 / #8985 (not yet merged)**; all three have been
revised since the measured commits (heads `bfb75cf69`, `eb7f3880e`,
`c2df02325`), and the newer heads were not measured. The redundant-expert
layout, `bnt0ep1` and the A4W4 #8985 switch are local and in no PR.

Per point, which aiter build and which switches turn each optimization on
(all measured; nothing else was set):

| Point | P aiter | P MegaMoE / EPLB switches | D aiter | D switches |
|---|---|---|---|---|
| c256, c512, c768 (P 2x DEP2), c1280 (P 3x DEP2) | `$AITER_COMMON` (4 files) + `$AITER_P_DEP2`: #8946 done order + `bnt0ep1` + R16 + #8975 | `ATOM_MEGA_MOE_QUANT=a4w4`, `AITER_MEGA_EP2_REDUNDANT=1`, `AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1`, `--enable-eplb` with `num_redundant_experts` 32, `ATOM_EPLB_MAX_REBALANCES=1` | `$AITER_COMMON` (5 files) + `$AITER_D_MOE` (main `4122ef51`) | `ATOM_MEGA_MOE_QUANT=a4w4`, `ATOM_MEGA_CAPTURE_LARGE=1` (L3), no EPLB |
| c2048 (P 2x DEP4) | `$AITER_COMMON` (4 files) + `$AITER_P_DEP4`: #8985 EP4 scheduling + R16 + #8975 (no #8946, no `bnt0ep1`) | `ATOM_MEGA_MOE_QUANT=a4w4`, `AITER_MEGA_EP2_REDUNDANT=1` (also gates the EP4 redundant layout), `AITER_MEGA_EP4_A4W4_T8985=1`, `--enable-eplb` with `num_redundant_experts` 64, `ATOM_EPLB_MAX_REBALANCES=1` | as above | as above |

Why A4W4 with #8985 on DEP4 P needs the extra switch: #8985's EP4 tuning
(ordered rows, XCD split, 16K schedule) is selected for A8W4; without
`AITER_MEGA_EP4_A4W4_T8985=1` an A4W4 P keeps the base tune, and then the
redundant layout is what removes the hot-expert cost (20-layer MegaMoE
microbenchmark at 16K tokens, EP4 A4W4: 120.2 ms base, 75.0 ms with R16,
73.1-74.3 ms with R16 + the switch).

**Router and ingress.** The atomesh router is a build of atomesh main from
late November 2026 (the c1280 and c2048 commands list one `--prefill` per
P instance); the exact source commit of that build was not recorded. The
encoding ingress is the ladder's base64 build. The Mono-branch points (c1,
c32, c64) used the ladder's frozen router build.

**Rules these points follow.**

- **D EPLB off; P EPLB on, learned once.** Every P instance runs
  `--enable-eplb --eplb-config '{"load_window_size":128,"rebalance_interval":4096,"num_redundant_experts":R}'`
  with `ATOM_EPLB_MAX_REBALANCES=1` and no arm file: the first rebalance
  lands on the client's warm-up traffic (after 1024 prefill steps per rank),
  then the placement stays frozen. R = 32 on DEP2 and 64 on DEP4, i.e. 16
  redundant experts per rank ("R16"; 416 physical experts on DEP2). The P
  log shows `EPLB runtime initialized: ... num_physical=416 ep_size=2` (DEP2)
  and one `EPLB_FROZEN` per instance before the window.
- **P is built from identical instances**: N x DEP2, or 2 x DEP4 with #8985.
  The router balances P instances by in-flight request count, not capacity,
  so mixed instances (for example DEP4 + DEP2) load the smaller one harder
  per rank.
- **`--gpu-memory-utilization` stays at the command's value** (0.9 on P and
  D). Do not raise it.
- **API servers:** D `--api-server-count 4` at c512 and above, one at c256;
  P one.
- **Mooncake Store:** a fresh Store, master + four owners, one per NIC
  `rdma4`-`rdma7`. At c512-c2048 it ran on a dedicated host that runs no P
  or D; at c256 it ran on the P node (P on GPUs 0-3 and NICs `rdma0`-`rdma3`).
  See [Mooncake Store placement](#mooncake-store-placement) for the
  InferenceX rule. Size it to the concurrency: 4 x 64 GiB = 256 GiB at c256
  and c512, 4 x 512 GiB = 2 TiB at c768, c1280 and c2048. `MC_RDMA_NOTIFY_ENABLED=0` on P, D, master and
  owners (ATOM does not use Mooncake's native RDMA notify, which adds a QP and
  two 16 MiB registrations per endpoint). Wait until every owner has mounted
  all of its segments before starting the client.
- **`MC_TRANSFER_TIMEOUT=300`** on P and D.
- **Full 3600 s.** Every point measures the full 3600 s window; a run that
  cannot finish it is moved, not shortened.

**Known issue: Mooncake Store `-800`.** At c768 (P0, the whole window) and
c1280 (P1 and P2, 24 minutes) one P instance's Store reads failed with
`Transfer failed for key ... error: -800` (`BatchGet ... TRANSFER_FAIL`).
The client saw no errors (the failed reads were recomputed), but the
affected P did more prefill, so TTFT and y of those points are conservative.
At c768 the cause was traced to Mooncake's classic transfer engine: two RC
QPs of one Store client went to the ERR state while their peers stayed in
RTS, and the client retried on the same endpoint instead of rebuilding the
connection, so that path stayed broken until the process restarted. There is
no upstream fix yet. Watch the P logs for `error: -800` during the run.
c256, c512 and c2048 had none.

### PRs used and how to configure them

The 11-26 points were measured on a frozen ATOM tree, `de7d8ec1c` (see
[Software stack](#software-stack)); the latest stack is built on the same
tree, so the "As measured" column applies to c512-c2048 too, except that
those points set `ATOM_PD_EARLY_HANDOFF=0`. Several of the PRs in it have
been merged or revised since. For each P/D PR the table gives two settings:
the one used when the points were measured, and the one to use on main
today. "Side" says where the setting goes: P (the prefill server), D (the
decode server), router (atomesh) or ingress (the encoding ingress in front
of the router). PR states are as of 2026-11-30, except #3773 (merged
2026-11-30) and #3976 (merged 2026-12-02). The latest stack's own PRs (#3741, #4064, #4044 and the aiter
PRs) are in [Latest stack](#latest-stack-c512-c2048).

| PR | What it does | State | Side | As measured (tree `de7d8ec1c`) | How to configure now | Points that used it | Notes |
|---|---|---|---|---|---|---|---|
| [#3772](https://github.com/ROCm/ATOM/pull/3772) | Store load wait: the first forward waits for a Mooncake Store load that is already in flight, instead of recomputing the prefix | merged 2026-11-30 | P | Old fixed-wait version: `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20`. Its default was 0 (off), so the variable was set explicitly. | Set nothing. On main, `ATOM_OFFLOAD_LOAD_EVENT_WAIT` is on by default (`0` turns it off) and reads a landed load before `schedule()`; the wait for one in flight is `ATOM_OFFLOAD_LOAD_WAIT_HOLD`, also on by default (`0` turns it off). Main no longer has `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS`, so drop that variable. | all points (the 11-26 and latest stacks set it as measured; the Mono branch, c1/c32/c64, has the merged version) | The wait is now event-driven: the load-completion doorbell wakes it, and the measured forward time bounds it. There is no fixed timeout. It does nothing without a Store tier. Measured at 1P1D c256: TTFT mean -20.2%, throughput +0.55%. |
| [#3773](https://github.com/ROCm/ATOM/pull/3773) | Negotiated early handoff: D allocates and pulls KV while P computes; the router keeps P charged until prefill ends | merged 2026-11-30 | P, router | `ATOM_PD_EARLY_HANDOFF=1` was explicit in the frozen measured tree. | Main now has #3773 and its follow-up #3976 (next row): `ATOM_PD_EARLY_HANDOFF` defaults to `1` and P answers at the first positive prefill commit after source allocation; `ATOM_PD_EARLY_HANDOFF=0` on P disables it. On atomesh, `ATOMESH_ATOM_PD_EARLY_HANDOFF=0` disables negotiation; otherwise the router asks per request. | 11-26 points (c2-c16, c256; set but without effect on the Mono branch at c1); c32, c64 and the latest stack (c512-c2048) used `0` | The measured revision had a retired-source leak and released P's router load charge too early. Merged #3773 aborts retired sources and releases worker resources, and keeps the prefill load guard until line 2 of P's answer. Unsupported pairs (an old or non-ATOM D, a DCP decode, D PP > 1, D TP not a multiple of P TP) keep the legacy relay. These lifecycle fixes do not retroactively change the historical measurements. |
| [#3976](https://github.com/ROCm/ATOM/pull/3976) | Answer early handoff when P commits the first prefill batch after source allocation | merged 2026-12-02 | P | Not in the measured trees and not used. | Set nothing: `ATOM_PD_EARLY_HANDOFF` defaults to `1`; `0` on P disables it. An unallocated, not-yet-answered request that queues or is refused admission is not answered, reserves nothing on D and starts neither deadline. Relies on [#4044](https://github.com/ROCm/ATOM/pull/4044) (startup rail registration). The diagnostic `ATOM_PD_EARLY_HANDOFF_SPECULATIVE` switch is removed. A producer with `ATOM_PD_SEND_PROCESS=1` ([#3866](https://github.com/ROCm/ATOM/pull/3866), MiniMax PP) must set `ATOM_PD_EARLY_HANDOFF=0`: the send process serves no chunked transfer and refuses an early-handoff producer at startup. | none | Fixes the dispatch-time long-queue failure (3,196 empty responses in an earlier 11,339-request c1024 warmup); see [the C1024 validation](#early-handoff-c1024-functional-lifecycle-validation-2026-12-01). No ladder performance point is claimed for it. |
| [#3777](https://github.com/ROCm/ATOM/pull/3777) | Idle when blocked: a DP rank whose only work is blocked (Store lookup or load, KV send) idles instead of forcing dummy forwards | merged 2026-11-27 | P | `ATOM_DP_IDLE_WHEN_BLOCKED=1`. The pre-merge default was 0, so the variable was set explicitly. | Set nothing. On main, leaving it unset turns it on for a P/D prefill (`kv_producer`) and off elsewhere. An explicit `0` or `1` applies to any role. | all points (the 11-26 and latest stacks set it as measured; the Mono branch, c1/c32/c64, has the merged version) | Needs `ATOM_ENABLE_PREFILL_DELAYER=0`, because the prefill delayer turns this setting off. |
| [#3854](https://github.com/ROCm/ATOM/pull/3854) | Base64 prompt ids: the prompt token ids are sent as base64-packed uint32, which cuts D's ingest cost | merged 2026-11-26 | P, D, ingress | `ATOM_PROMPT_IDS_B64=1` on P and D (pre-merge default 0; merged into the tree by hand with two conflicts). Ingress: `ATOM_FRONT_IDS_B64=1 ATOM_FRONT_SPLICE_BODY=1`. | P and D: set nothing, since `ATOM_PROMPT_IDS_B64` is on (`1`) by default on main. Ingress: keep `ATOM_FRONT_IDS_B64=1 ATOM_FRONT_SPLICE_BODY=1`. | all points (the 11-26 and latest stacks set it as measured; the Mono branch, c1/c32/c64, has the merged version) | The two `ATOM_FRONT_*` variables belong to the external ingress, not to ATOM. Without them the ingress sends JSON ids, which still work. |
| [#3873](https://github.com/ROCm/ATOM/pull/3873) | Late KV params on D: D accepts the chat request first and P's `kv_transfer_params` afterwards, on `/v1/pd/late_kv/chat/completions` | merged 2026-11-26 | D | Not in the tree and not used. | `ATOM_PD_LATE_KV=1` on D. The default is `0`, under which the route answers 404. | none | Use together with #3874. |
| [#3874](https://github.com/ROCm/ATOM/pull/3874) | Concurrent dispatch: atomesh sends the decode leg while prefill runs, instead of after it | merged 2026-11-26 | router | Not used: the ladder's frozen router relays serially. | `--atom-pd-concurrent` on the atomesh router, with `--backend atom`. Off by default. | none | Needs D with `ATOM_PD_LATE_KV=1`. A D that answers 404 gets the serial relay's request instead, and the router logs this once. Measured: D receives the request 4-11 ms earlier, with no end-to-end change. |

Our other PRs that the ladder configures were merged before the measurement
and are part of the tree's base:

| PR | What it does | Side | As measured | How to configure now |
|---|---|---|---|---|
| [#3097](https://github.com/ROCm/ATOM/pull/3097) (merged) | Shared Mooncake Store: `share_cache` DP routing and early tier load | P | `--dp-load-balance share_cache`, Store as `ATOM_KV_OFFLOAD=mooncake_store` | Unchanged. The default DP routing is `least_requests`, so pass `share_cache` explicitly. |
| [#3350](https://github.com/ROCm/ATOM/pull/3350) (merged) | Mono mailbox polling backoff | D (Mono, c1-c32) | `ATOM_MONO_POLL_SLEEP_UNITS=4` at c1, `16` at c2-c32 | Unchanged. When unset, the value is 4, or 16 next to a KV transfer or offload connector. c1 sets 4 explicitly. |

Also in the tree, with nothing to configure: P/D support for V4.1 (#2666),
prefix-spread routing (#2755), delayed P/D completion reporting (#3105), and
the Store restore fixes (#3217, #3323, #3324), all merged. The Store opt-ins
#3475 (`ATOM_STORE_SAVE_BATCH_CHUNKS`) and #3533 (`ATOM_STORE_ASYNC_RENEW`) are
merged but were not set. The tree's top commit is a P/D endpoint-recovery
patch that was not enabled (`ATOM_PD_ENDPOINT_RECOVERY` unset); it has no PR.
#3781 (open) is not in the tree.

Other authors' PRs in the measured tree need no P/D-specific setting beyond
the commands in each point's section:
- MegaMoE route selection [#3187](https://github.com/ROCm/ATOM/pull/3187): T1 version, merged 2026-11-25, enabled with `--moe-backend mega`.
- Merged: #3738, #3842 (net diff), #3186 (EPLB is off in the ladder), #3437 and #2877.
- Open: #3838, #3839, #3840, #3647, #2903, #3639 and #3748.

The combination that was measured is the reproduction branch
`lirzhang/agentx-v41-recipe-de7d8ec1c`. PRs merged since then may differ
from their versions in that branch.

### High-concurrency notes (c512 and above)

- **`MC_TRANSFER_TIMEOUT=300` on P and D.** Mooncake's sync-write timeout is
  30 s when unset; the latest-stack points set 300.
- **Store placement and size.** The c512-c2048 points put the Store on a
  host that runs no P or D, which InferenceX submissions do not allow (see
  [Mooncake Store placement](#mooncake-store-placement)). Split it into
  owners of at most 512 GiB, one per NIC. On one NIC, the
  Store's registration plus the KV registrations of several ranks above about
  2 TiB fails with `EINVAL`, which surfaces as failed receives: HTTP 503, or
  an error with `"kv_lost": true` in a stream (empty responses in the measured
  trees); a 1 TiB owner on a host with a large page cache failed to allocate
  (ENOMEM). The
  latest-stack points used 256 GiB (4 x 64 GiB) at c512 and 2 TiB
  (4 x 512 GiB) at c768 and above; at c2048 the 2 TiB filled after
  about 40 minutes and then evicted normally (1.8M keys, no `OBJECT_NOT_FOUND`).
  With 256 GiB at c768, LRU eviction after AgentX's 300 s idle gaps raised
  the uncached prompt tokens per request from about 3.3K to 10-11K and P
  saturated.
- **Pre-warm every rail before the window.** In the measured trees a rail
  registers its memory at first use, which takes 35-86 s, while P's lookup
  times out at 60 s (`PREFILL_LOOKUP_TIMEOUT`). Before timing, drive enough
  traffic that every P rank has transferred to every D rank (see
  [Latest-stack setup](#latest-stack-setup-c512-c2048)). On main, #4044
  registers every matched rail at startup.
- **P is the limit at c768 and c1280.** With D's write-event fence and the
  large MegaMoE route, D runs 17.1 ms per step at 20 rows per rank (c768),
  23.9 ms at 43 (c1280) and about 40 ms at 113 (c2048 steady). P instances
  were busy 97-99% of the time with 18-27 requests waiting on average, so
  TTFT tails come from P queueing; more P capacity, not D, raises y there.
- **Early handoff.** The latest-stack points ran with early handoff off
  (`ATOM_PD_EARLY_HANDOFF=0`), as did c32 and c64; the 11-26 points ran an
  older revision of #3773 with it on. Main now has #3773 and #3976: the
  default is `1`, and P answers only at the first positive prefill commit
  after source allocation, so a request still queued on P reserves nothing
  on D and starts neither P's 300 s admission nor its 60 s lookup deadline
  (the dispatch-time answer of #3773 alone returned 3,196 empty responses
  of 11,339 in a cold-start c1024 warmup with one P). It relies on #4044's
  startup rail registration; on a build without it, set
  `ATOM_PD_EARLY_HANDOFF=0` or warm every rail first. It has not been run
  with the latest-stack layouts. `ATOM_PD_EARLY_HANDOFF=0` remains the
  opt-out, and is required with `ATOM_PD_SEND_PROCESS=1` (#3866).
- **`--timeout-keep-alive 75` on P and D.** Pass it to every P and D
  `openai_server`: it must be longer than the router's 50 s
  `pool_idle_timeout`. With uvicorn's 5 s default, the router retries sends
  on connections the server has just closed (see the
  [C1024 validation](#early-handoff-c1024-functional-lifecycle-validation-2026-12-01)).
  The measured P/D commands in this recipe predate this setting and are left
  as they were run; the `--timeout-keep-alive 600` in them belongs to
  the external ingress, not to P or D.
- **Known issue: Store `-800`.** See
  [Latest stack](#latest-stack-c512-c2048).

### Mooncake Store placement

For InferenceX submissions the KV DRAM pool (here the Mooncake Store) must
run on a server that also runs inference workers (P or D). The per-server
allowance on MI355X is 3 TB x (GPUs used on that server / 8); a dedicated
Store node is not allowed (InferenceX `MODELS.md`, InferenceX PR #5207).

- The c512, c768, c1280 and c2048 points used a dedicated Store host, so
  they do not follow this rule as measured.
- The c256 point ran its Store (256 GiB) on the P node, which used 4 GPUs
  (allowance 1.5 TB). The 11-26 and Mono-branch points (c1-c64) also ran
  a 256 GiB Store on the P node.
- To conform at c768 and above, put the Store on the P or D node within that
  node's allowance; a 2 TiB Store does not fit a P node that uses only 4
  GPUs (1.5 TB), but fits an 8-GPU D node (3 TB). A co-located Store at
  these concurrencies has not been measured in this recipe.

### Software stack

Three stacks are in use; every point's section names its own. All use the
same image, `rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37`.

**11-26 stack (c2, c4, c8, c16, and the superseded 11-26 c256; P and D identical).**

- **ATOM**: bind-mounted at `/app/ATOM` on P and D (`$ATOM_TREE` below). The
  tree is `lirzhang/agentx-v41-curves-20261124` @ `5fcdbb6ee` (MegaMoE #3187
  T1 version, #3772 prestart load wait, #3773 early handoff, T1
  idle-when-blocked) with 22 commits stacked on top (local tree
  `de7d8ec1c`): ATOM #3738, #3842 (net diff), #3838, #3839, #3840, #3647,
  #3186, #2903, #3437, #3639, #3748, #2877, #3854 (base64 prompt ids, two
  conflicts resolved by hand), and the P/D endpoint-recovery patch (not
  enabled: `ATOM_PD_ENDPOINT_RECOVERY` unset). #3164 and #3645 were not
  included. **To reproduce**, check out the ROCm/ATOM branch
  [`lirzhang/agentx-v41-recipe-de7d8ec1c`](https://github.com/ROCm/ATOM/tree/lirzhang/agentx-v41-recipe-de7d8ec1c)
  (head `de7d8ec1c`), which is exactly this tree, and use it as
  `$ATOM_TREE`. How each P/D PR is configured, then and on current main, is
  in [PRs used and how to configure them](#prs-used-and-how-to-configure-them).
- **aiter**: the image's aiter `7ecd46b07` plus ROCm/aiter #8547, #8636,
  #8171 and #8633, bind-mounted file by file over `/app/aiter-test` (the
  image's prebuilt `.so` modules are kept). The ten files are listed in every
  P and D command (`$AITER_FILES/...`).

**Mono branch (c1, c32, c64; P and D on the same ATOM tree).**

- **ATOM** (`$ATOM_TREE_MONO`): `697a3bb` ("refactor(mono): one build plan,
  fail-closed checks, shared device primitives", 2026-11-30) on the ROCm/ATOM
  branch `dsv41-mono-review-fixes`, which is
  [#4032](https://github.com/ROCm/ATOM/pull/4032) (open; requires PR #4032
  (not yet merged); its head has moved on to `3730c7361`, which was not
  measured). The branch is based on main `eeadcef542`, so it contains #3772
  (event-driven Store load wait), #3777, #3854 and #3952, but not #3773:
  early handoff does not exist on it. The variable `ATOM_PD_EARLY_HANDOFF`
  is set in the c1 P command (as measured) and has no effect there.
- **aiter, D at c1 and c32 (TP8 Mono)**: the 11-26 stack's ten files
  (`$AITER_FILES`).
- **aiter, D at c64 (DEP8 Mono)**: `$AITER_COMMON` (five non-MoE files, see
  [Latest stack](#latest-stack-c512-c2048)) + `$AITER_D_MOE` (aiter main
  `4122ef51` `mega_moe/` and `communication_ops_utils.py`).
- **aiter, P (DEP4)**: `$AITER_COMMON` + `$AITER_P_MONO`, the `mega_moe/`
  directory and `communication_ops_utils.py` of aiter
  [#8806](https://github.com/ROCm/aiter/pull/8806) (MegaMoEV2 fused
  large-input route, stacked on #8623; merged into #8623's branch
  2026-11-27, and #8623 into aiter main 2026-11-29). The branch's MegaMoE calls `fused_layout_supported(quant=)`
  and `MegaMoEV2(large_m_state_slots=)`, which the 11-26 aiter files do not
  have.
- **MegaMoE quantization**: A8W4 (the default; `ATOM_MEGA_MOE_QUANT` does not
  exist on this branch).

**Latest stack (c256, c512, c768, c1280, c2048).** See
[Latest stack (c512-c2048)](#latest-stack-c512-c2048).

**Router, encoding ingress and AgentX client** (every point): an atomesh
router binary, an exact-tokenizer encoding ingress and an aiperf client
image. None of them ships with ATOM. The ingress applies the exact V4.1
tokenizer and chat encoding, preserves streaming, tool payloads, request IDs
and cancellation, and forwards base64 token ids. If you substitute your own,
validate that its encoding is equivalent. The aiperf version inside the
client image was not recorded. The 11-26 and Mono-branch points used the
ladder's frozen router build; the latest-stack points used a later build of
atomesh main.

### Setup (once per node pair)

Variables and port constants used by every command below. Every service on a
node listens on a port below 32768 (ephemeral ports start at 32768 and
Mooncake opens random local ports there). The 11-26 c512 and c768 points were
measured with every port 1000 higher (base 31400). The Mono-branch and
latest-stack points used other bases; the commands use the constants below,
and the latest-stack points define their own in
[Latest-stack setup](#latest-stack-setup-c512-c2048).

```bash
# Hosts (IP addresses the services bind to)
P_HOST=<P node IP>     # P, Mooncake Store, router, ingress and AgentX client
D_HOST=<D node IP>     # D
# Images
ATOM_IMAGE=rocm/atom-dev:agentx-v41-mega-p2-t1-20261124@sha256:dfab939840610124989d4864fbf7e3e0c5a786ab16c25acfa41c74e939d25d37
ROUTER_IMAGE=<atomesh router image>
INGRESS_IMAGE=<encoding ingress image>
AIPERF_IMAGE=<AgentX aiperf client image>
# Model: path inside every container, and the host directories mounted there.
MODEL=/models/deepseek-ai/DeepSeek-V4.1-Flash-1017
MODEL_VIEW=<host dir with the checkpoint's config and tokenizer files; its weight files link into /model-weights>
MODEL_WEIGHTS=<host dir with the DeepSeek-V4.1-Flash-1017 safetensors>
TOKENIZER_VIEW=<host dir with the same checkpoint's config and tokenizer files, for router and ingress>
# Source trees and caches (same paths on both nodes)
ATOM_TREE=<ATOM checkout of branch lirzhang/agentx-v41-recipe-de7d8ec1c (de7d8ec1c), see Software stack>
AITER_FILES=<aiter checkout at 7ecd46b07 + aiter #8547 #8636 #8171 #8633>
DIAG_PATCH=<dir with the two diagnostic files, c768 only>
CACHE=<persistent cache dir: aiter-jit, atom, mori>
STORE_DIR=<P node dir for the Mooncake Store side files>
SCRIPTS=<P node dir with gate.py and prewarm.py>
ATOMESH_BIN=<atomesh binary>
INGRESS_SRC=<ingress source dir with the base64 prompt-id build>
INGRESS_WORKSPACE=<tokenizer source dir>
INGRESS_DEPS=<ingress python deps>
INGRESS_INDUCTOR=<ingress inductor cache>
FASTOKENS_DEPS=<fast tokenizer deps>
CLIENT_CACHE=<aiperf cache dir>
CLIENT_HF=<Hugging Face cache with the AgentX dataset>
OUT=<aiperf output dir>
# Ports (base 30400)
P_PORT=30400 P_DP_MASTER_PORT=30402 P_DP_BASE_PORT=30410 P_HS_PORT=30420
D_PORT=30500 D_DP_MASTER_PORT=30502 D_DP_BASE_PORT=30510 D_HS_PORT=30520
ROUTER_PORT=30430 ROUTER_PROM_PORT=30431 INGRESS_PORT=30440
STORE_MASTER_PORT=30470 STORE_META_PORT=30471 STORE_METRICS_PORT=30472
```

In the measured runs `$MODEL_VIEW` was a metadata directory whose weight
files point into `/model-weights`. With a plain checkpoint directory, mount
it at `$MODEL` and drop the `/model-weights` mount. The RDMA library mounts
(`libibverbs`, `libionic`), `MC_GID_INDEX=1` and
`MOONCAKE_DISABLE_HIP_DMABUF=1` match the measured AMD Pensando (ionic)
fabric; adjust them to your NIC and driver.

Seed the persistent caches on both nodes once. The aiter JIT directory starts
as a copy of the image's, so its `.so` files match:

```bash
mkdir -p $CACHE/atom $CACHE/mori $CACHE/aiter-jit
docker run --rm --entrypoint bash -v $CACHE/aiter-jit:/seed $ATOM_IMAGE \
  -c "cp -a /app/aiter-test/aiter/jit/. /seed/"
```

The caches were kept across points, so every point started with the kernels
earlier runs on that node had compiled.

Mooncake Store side files (P node). The owner mounts the capacity as 1 GiB
segments on NIC `rdma7` (a NIC P's requesters do not use), backed by
transparent huge pages collapsed by a small preload library, and checks a
put/get round-trip before it writes `ready.json`. Each point fills in the
placeholders (IP, ports, NIC, capacity) with `sed`.

```bash
mkdir -p $STORE_DIR/tpl
cat > $STORE_DIR/tpl/master.py <<'EOF'
import subprocess,signal,threading,pathlib
r=pathlib.Path('/side'); stop=threading.Event(); signal.signal(signal.SIGTERM,lambda *_:stop.set()); signal.signal(signal.SIGINT,lambda *_:stop.set())
f=(r/'master.log').open('w'); p=subprocess.Popen(['mooncake_master','--rpc_address=OWNER_IP','--rpc_port=MPORT','--enable_http_metadata_server=true','--http_metadata_server_host=OWNER_IP','--http_metadata_server_port=HPORT','--metrics_port=XPORT'],stdout=f,stderr=subprocess.STDOUT)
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
 assert s.setup('OWNER_IP','http://OWNER_IP:HPORT/metadata',0,16*1024**2,'PROTO','OWNER_NIC','OWNER_IP:MPORT')==0
 for i in range(CAPACITY_GIB):
  if stop.is_set():raise RuntimeError('stopped allocation')
  result=s.allocate_and_mount_segment(1024**3,'PROTO','OWNER_NIC');assert result['ret']==0 and result['allocated_size']==1024**3,result
  allocated+=1;(r/'progress.json').write_text(json.dumps({'allocated_gib':allocated,'target_gib':CAPACITY_GIB,'owner':'OWNER_HOST','utc':time.time()}))
 payload=b'LC-STORE-'+b'OWNER_HOST'+bytes(range(256))*16384;key='native-readiness-OWNER_HOST-lc';assert s.put(key,payload)==0;got=s.get(key);assert got==payload
 (r/'ready.json').write_text(json.dumps({'allocated_gib':allocated,'cpu_roundtrip':True,'sha256':hashlib.sha256(got).hexdigest(),'pid':os.getpid(),'master':'OWNER_IP:MPORT','owner':'OWNER_HOST','device':'OWNER_NIC'}))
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
```

Warm-up scripts (P node). `gate.py` is the startup gate: 32 parallel then 8
serial chat requests through the ingress (about 3K tokens, `max_tokens` 8),
which also registers every P->D rail. `prewarm.py` drives fresh prefixes of
300 to 250,000 tokens and cached-prefix continuations through the ingress so
that P compiles its prefill shapes before the window.

```bash
mkdir -p $SCRIPTS
cat > $SCRIPTS/gate.py <<'EOF'
# usage: gate.py INGRESS_URL SEG
import concurrent.futures, json, sys, time, urllib.request, uuid
F, SEG = sys.argv[1], sys.argv[2]; M = '/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
def call(i):
    body = {'model': M, 'messages': [{'role': 'user', 'content': 'LC startup probe %d %s ' % (i, SEG) + ('cache probe sentence. ' * 512)}],
            'max_tokens': 8, 'ignore_eos': True, 'temperature': 1, 'stream': False}
    req = urllib.request.Request(F + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'X-Request-ID': 'lc-gate-%s-%d-%s' % (SEG, i, uuid.uuid4().hex[:6])})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as q: return q.status, round(time.monotonic() - t, 2)
    except Exception as e: return repr(e)[:300], round(time.monotonic() - t, 2)
with concurrent.futures.ThreadPoolExecutor(32) as p: b = list(p.map(call, range(8, 40)))
with concurrent.futures.ThreadPoolExecutor(1) as p: a = list(p.map(call, range(8)))
ok = all(s == 200 for s, _ in a + b); print('gate', ok, [t for _, t in a]); sys.exit(0 if ok else 1)
EOF
cat > $SCRIPTS/prewarm.py <<'EOF'
# usage: prewarm.py INGRESS_URL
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
```

The AgentX client ran in `$AIPERF_IMAGE` with `--network=host` on the P
node. Its wrapper also loaded an internal replay-asset hook
(`ATOM_NATIVE_REPLAY_FIXED_BID=0e58de821439`,
`ATOM_NATIVE_REPLAY_ASSET_DIR=<output dir>/replay-assets`) and polled each
server's `/metrics` every 10 s. The hook's source is not part of this recipe;
the aiperf command and its environment are given in full for every point.

Per point, the order is: Store, then P (wait for its four
`Mooncake KV registration complete` lines), then D (wait for both
`/health`), then router and ingress, then the warm-up, then the client.

### c1

**Result.** x = 1300.0 tok/s/user, y = 2,835 tok/s/GPU (12 GPUs; aiperf `total_token_throughput` / 12 = 2,806.7). TTFT mean / P50 / P90 / P99 = 306 / 247 / 448 / 2,126 ms. ITL P50 / P90 / P99 = 0.729 / 0.769 / 1.239 ms. 507 requests, 0 errors. Window 2026-11-30 16:06:37 - 17:07:07 UTC (aiperf `benchmark_duration` 3,594.0 s). D step 2.662 ms (server ITL x 3.51), D batch per rank 1.00, prefix-cache read 97.9%. Against the 11-26 c1 point (1244.6 / 2,830): x +4.5%, y unchanged.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 4-7, selected by UUID, plus the Mooncake Store (256 GiB, owner NIC `rdma3`), router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 1`, poll 4, 1 API server) on GPUs 0-7. 12 GPUs. Stack: [Mono branch](#software-stack).

**Mono-branch variables** (c1, c32 and c64), in addition to [Setup](#setup-once-per-node-pair):

```bash
ATOM_TREE_MONO=<ATOM checkout at 697a3bb (branch dsv41-mono-review-fixes, PR #4032)>
AITER_COMMON=<aiter overlay with the five non-MoE files, see Latest stack>
AITER_P_MONO=<aiter #8806 checkout (on #8623): mega_moe/ and communication_ops_utils.py>
AITER_D_MOE=<aiter checkout at main 4122ef51 (c64 D only)>
DIAG_PATCH_MONO=<dir with the UUID-selection numa_utils.py built on $ATOM_TREE_MONO (c32, c64)>
# On the P node: GPU UUIDs in index order, as the driver computed them.
GPU_UUID_ORDER=$(python3 -c "import subprocess,re; o=subprocess.check_output(['rocm-smi','--showuniqueid']).decode(); u={int(m.group(1)):'GPU-%016x'%int(m.group(2),16) for m in re.finditer(r'GPU\[(\d+)\]\s*:\s*Unique ID: 0x([0-9a-f]+)',o)}; print(','.join(u[i] for i in sorted(u)))")
```

**Mooncake Store.** As in [c2](#c2) (256 GiB on the P node), with owner NIC
`rdma3` instead of `rdma7` (c1's P uses `rdma4`-`rdma7` for Store traffic):
in the `sed` line use `s/OWNER_NIC/rdma3/g`.

**P (P node).** Start after the Store is ready, then wait for the four KV
registrations. As measured, `ATOM_PD_EARLY_HANDOFF=1` was passed; the branch
has no early handoff, so it has no effect. `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS`
is not read by this branch either (its event-driven Store load wait, #3772,
is on by default). No UUID patch was mounted on P at c1.

```bash
P_GPU_UUIDS=$(echo $GPU_UUID_ORDER | cut -d, -f5-8)   # GPUs 4-7
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE_MONO:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_COMMON/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_COMMON/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -v $AITER_P_MONO/aiter/ops/flydsl/kernels/mega_moe:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe:ro \
  -v $AITER_P_MONO/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.rdma_devices\":\"rdma4,rdma5,rdma6,rdma7\",\"mooncake_store.owner_rdma_devices\":\"rdma3\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$P_GPU_UUIDS \
  -e ATOM_HOST_IP=$P_HOST -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
  --spec-decode-acceptance-length 3.51 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Check that the D log has `V4.1 mono decode on` and
`V4.1 mono draft on` on all eight ranks and no `mono decode off`. The second
`--gpu-memory-utilization 0.65` wins over the shared 0.9.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE_MONO:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e MC_NUM_QP_PER_EP=1 -e ATOM_PROMPT_IDS_B64=1 -e ATOM_DISABLE_MORI_EP=1 -e ATOM_MONO_POLL_SLEEP_UNITS=4 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
  --spec-decode-acceptance-length 3.51 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 1 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** The router and ingress commands of
[c2](#c2) (the ladder's frozen router build).

**Warm-up.** Rail warm-up first: send `max_tokens` 1 requests through the
ingress until P's log has a `PD_RAIL_READY` line for every P-rank x D-rail
pair (28 for one DEP4 P against D's eight NICs) and no `Failed to register`
(as measured: three rounds, 2,171 s, because each rail registers its memory
at first use). Then the startup gate and one pre-warm pass with 0 new
compiles:

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT c1-mono   # startup gate: 32 parallel + 8 serial
cnt() { docker logs $1 2>&1 | grep -a -c -E 'FlyDSL AOT\] built|finish build'; }
python3 $SCRIPTS/prewarm.py http://$P_HOST:$INGRESS_PORT; cnt atom-P   # (and cnt atom-D on the D node)
```

**AgentX client.** The [c2](#c2) client command with `--concurrency 1` and
`--output-artifact-dir $OUT/c1`.

**Note.** D slows down for about 0.3 s once every 10.24 s (59 stream gaps of
270-690 ms in the window, all on the 10.24 s grid, none of 1 s or more). It
appeared with this P DEP4 (28 rails) + 256 GiB Store layout and not in a
900 s P DEP2 A/B; the cause has not been isolated. It raises ITL P99, not
P90.

### c2

**Result.** x = 1049.4 tok/s/user, y = 3,156 tok/s/GPU (total 37,877 tok/s over 12 GPUs, output 244 tok/s; span of the records 3,603.4 s). TTFT mean / P50 / P90 / P99 = 261 / 228 / 427 / 1,073 ms. ITL mean / P50 / P90 / P99 = 0.852 / 0.813 / 0.953 / 1.567 ms. 568 requests, 0 errors. Window 2026-11-25 20:22:31 - 21:23:01 UTC (3,630 s). Compiles inside the window: P 0, D 0. D batch per rank 1.03.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 0-3, plus the Mooncake Store, router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 64`, poll 16, 1 API server) on GPUs 0-7. Mooncake Store 256 GiB. 12 GPUs. Ports as defined above (base 30400). Driver segment name: `4p8d_tp8s1-poll4`.

**Mooncake Store.**

```bash
# On the P node. Owner NIC rdma7, capacity 256 GiB.
for m in master owner; do
  mkdir -p $STORE_DIR/$m
  for f in master.py owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/rdma7/g; s/OWNER_IP/$P_HOST/g; s/OWNER_HOST/p-node/g; s/CAPACITY_GIB/256/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/$m/$f
  done
done

docker run -d --name store-master --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/master:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/master.py
sleep 6
docker run -d --name store-owner --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/owner:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/boot.py
# Wait until all 256 x 1 GiB segments are mounted and the put/get check passed.
until [ -f $STORE_DIR/owner/ready.json ]; do sleep 5; done; cat $STORE_DIR/owner/ready.json
```

**P (P node).** Start after the Store is ready, then wait for the four KV registrations.

```bash
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e ATOM_HOST_IP=$P_HOST \
  -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Check that the D log has no `declined the` lines (every Mono width built). `--max-num-batched-tokens 1024` and `--gpu-memory-utilization 0.65` come after the shared 16384 and 0.9 and win.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_DISABLE_MORI_EP=1 \
  -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_MONO_POLL_SLEEP_UNITS=16 -e ATOM_PROMPT_IDS_B64=1 \
  -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 64 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** As measured, the ingress was first started without the two `ATOM_FRONT_*` variables, the gate below ran through it, and it was then replaced by the command below, which served the pre-warm and the window.

```bash
docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
  $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
  --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$P_PORT --decode http://$D_HOST:$D_PORT

docker run -d --name ingress --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $INGRESS_SRC:/recipe:ro -v $INGRESS_SRC:/front:ro -v $INGRESS_WORKSPACE:/workspace:ro \
  -v $INGRESS_DEPS:/deps:ro -v $INGRESS_INDUCTOR:/inductor:ro -v $TOKENIZER_VIEW:$MODEL:ro \
  -v $FASTOKENS_DEPS:/fastokensdeps:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e PYTHONPATH=/fastokensdeps:/deps:/inductor:/workspace:/recipe:/front -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e PATH=/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e ATOM_FRONT_IDS_B64=1 -e ATOM_FRONT_SPLICE_BODY=1 \
  $INGRESS_IMAGE python /front/exact_tokenizer_ingress_multiprocess_candidate.py \
  --model $MODEL --backend http://$P_HOST:$ROUTER_PORT --host $P_HOST --port $INGRESS_PORT \
  --processes 4 --workers 16 --queued 8192 --max-connections 8192 \
  --max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200
until curl -sf http://$P_HOST:$INGRESS_PORT/health; do sleep 5; done
```

**Warm-up.**

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT 4p8d_tp8s1-poll4   # startup gate: 32 parallel + 8 serial
```

As measured, c2 ran on the stack brought up for c16 (2026-11-25 17:43 UTC),
directly after the c16 and c8 windows, without restarting anything and
without another pre-warm.

**AgentX client.**

```bash
# Inside the AgentX client container ($AIPERF_IMAGE, --network=host, ulimit nofile 65536:524288,
# the tokenizer view mounted read-only at $MODEL), started on the P node.
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
  AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
  AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
  AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  AIPERF_DATASET_MMAP_CACHE_DIR=$CLIENT_CACHE/dataset_mmap XDG_CACHE_HOME=$CLIENT_CACHE \
  HF_HUB_CACHE=$CLIENT_HF/hub HF_DATASETS_CACHE=$CLIENT_CACHE/datasets
aiperf profile --scenario inferencex-agentx-mvp --url http://$P_HOST:$INGRESS_PORT \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 2 --benchmark-duration 3600 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir $OUT/c2 --no-server-metrics
```

### c4

**Result.** x = 1043.8 tok/s/user, y = 3,839 tok/s/GPU (total 46,067 tok/s over 12 GPUs, output 312 tok/s; span of the records 3,603.2 s). TTFT mean / P50 / P90 / P99 = 228 / 180 / 402 / 1,053 ms. ITL mean / P50 / P90 / P99 = 0.838 / 0.811 / 0.958 / 1.449 ms. 878 requests, 0 errors. Window 2026-11-25 16:05:02 - 17:05:32 UTC (3,630 s). Compiles inside the window: P 3, D 0. D batch per rank 1.06.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 0-3, plus the Mooncake Store, router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 64`, poll 16, 1 API server) on GPUs 0-7. Mooncake Store 256 GiB. 12 GPUs. Ports as defined above (base 30400). Driver segment name: `4p8d_tp8s1-poll4`.

**Mooncake Store.**

```bash
# On the P node. Owner NIC rdma7, capacity 256 GiB.
for m in master owner; do
  mkdir -p $STORE_DIR/$m
  for f in master.py owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/rdma7/g; s/OWNER_IP/$P_HOST/g; s/OWNER_HOST/p-node/g; s/CAPACITY_GIB/256/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/$m/$f
  done
done

docker run -d --name store-master --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/master:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/master.py
sleep 6
docker run -d --name store-owner --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/owner:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/boot.py
# Wait until all 256 x 1 GiB segments are mounted and the put/get check passed.
until [ -f $STORE_DIR/owner/ready.json ]; do sleep 5; done; cat $STORE_DIR/owner/ready.json
```

**P (P node).** Start after the Store is ready, then wait for the four KV registrations.

```bash
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e ATOM_HOST_IP=$P_HOST \
  -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Check that the D log has no `declined the` lines (every Mono width built). `--max-num-batched-tokens 1024` and `--gpu-memory-utilization 0.65` come after the shared 16384 and 0.9 and win.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_DISABLE_MORI_EP=1 \
  -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_MONO_POLL_SLEEP_UNITS=16 -e ATOM_PROMPT_IDS_B64=1 \
  -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 64 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** As measured, the ingress was first started without the two `ATOM_FRONT_*` variables, the gate below ran through it, and it was then replaced by the command below, which served the pre-warm and the window.

```bash
docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
  $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
  --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$P_PORT --decode http://$D_HOST:$D_PORT

docker run -d --name ingress --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $INGRESS_SRC:/recipe:ro -v $INGRESS_SRC:/front:ro -v $INGRESS_WORKSPACE:/workspace:ro \
  -v $INGRESS_DEPS:/deps:ro -v $INGRESS_INDUCTOR:/inductor:ro -v $TOKENIZER_VIEW:$MODEL:ro \
  -v $FASTOKENS_DEPS:/fastokensdeps:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e PYTHONPATH=/fastokensdeps:/deps:/inductor:/workspace:/recipe:/front -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e PATH=/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e ATOM_FRONT_IDS_B64=1 -e ATOM_FRONT_SPLICE_BODY=1 \
  $INGRESS_IMAGE python /front/exact_tokenizer_ingress_multiprocess_candidate.py \
  --model $MODEL --backend http://$P_HOST:$ROUTER_PORT --host $P_HOST --port $INGRESS_PORT \
  --processes 4 --workers 16 --queued 8192 --max-connections 8192 \
  --max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200
until curl -sf http://$P_HOST:$INGRESS_PORT/health; do sleep 5; done
```

**Warm-up.**

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT 4p8d_tp8s1-poll4   # startup gate: 32 parallel + 8 serial
```

As measured, c4 ran on a stack brought up at 2026-11-25 14:32 UTC. That stack
first ran the startup gate with a D of `--max-num-seqs 64` (to register the
P->D rails), then swapped D to the c1 shape (`--max-num-seqs 1`, capture
`[1]`, poll 4) for the first 3600 s c1 window. D was then swapped back to the
command above (P and Store kept), the router and ingress were restarted, the
gate was run, and the c4 window started. There was no AgentX pre-warm; P
compiled 3 new prefill shapes inside the window.

**AgentX client.**

```bash
# Inside the AgentX client container ($AIPERF_IMAGE, --network=host, ulimit nofile 65536:524288,
# the tokenizer view mounted read-only at $MODEL), started on the P node.
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
  AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
  AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
  AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  AIPERF_DATASET_MMAP_CACHE_DIR=$CLIENT_CACHE/dataset_mmap XDG_CACHE_HOME=$CLIENT_CACHE \
  HF_HUB_CACHE=$CLIENT_HF/hub HF_DATASETS_CACHE=$CLIENT_CACHE/datasets
aiperf profile --scenario inferencex-agentx-mvp --url http://$P_HOST:$INGRESS_PORT \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 4 --benchmark-duration 3600 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir $OUT/c4 --no-server-metrics
```

### c8

**Result.** x = 927.6 tok/s/user, y = 6,189 tok/s/GPU (total 74,269 tok/s over 12 GPUs, output 493 tok/s; span of the records 3,598.4 s). TTFT mean / P50 / P90 / P99 = 196 / 159 / 341 / 684 ms. ITL mean / P50 / P90 / P99 = 0.888 / 0.827 / 1.078 / 1.371 ms. 1,516 requests, 0 errors. Window 2026-11-25 19:21:35 - 20:22:05 UTC (3,630 s). Compiles inside the window: P 0, D 0. D batch per rank 1.22.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 0-3, plus the Mooncake Store, router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 64`, poll 16, 1 API server) on GPUs 0-7. Mooncake Store 256 GiB. 12 GPUs. Ports as defined above (base 30400). Driver segment name: `4p8d_tp8s1-poll4`.

**Mooncake Store.**

```bash
# On the P node. Owner NIC rdma7, capacity 256 GiB.
for m in master owner; do
  mkdir -p $STORE_DIR/$m
  for f in master.py owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/rdma7/g; s/OWNER_IP/$P_HOST/g; s/OWNER_HOST/p-node/g; s/CAPACITY_GIB/256/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/$m/$f
  done
done

docker run -d --name store-master --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/master:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/master.py
sleep 6
docker run -d --name store-owner --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/owner:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/boot.py
# Wait until all 256 x 1 GiB segments are mounted and the put/get check passed.
until [ -f $STORE_DIR/owner/ready.json ]; do sleep 5; done; cat $STORE_DIR/owner/ready.json
```

**P (P node).** Start after the Store is ready, then wait for the four KV registrations.

```bash
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e ATOM_HOST_IP=$P_HOST \
  -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Check that the D log has no `declined the` lines (every Mono width built). `--max-num-batched-tokens 1024` and `--gpu-memory-utilization 0.65` come after the shared 16384 and 0.9 and win.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_DISABLE_MORI_EP=1 \
  -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_MONO_POLL_SLEEP_UNITS=16 -e ATOM_PROMPT_IDS_B64=1 \
  -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 64 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** As measured, the ingress was first started without the two `ATOM_FRONT_*` variables, the gate below ran through it, and it was then replaced by the command below, which served the pre-warm and the window.

```bash
docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
  $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
  --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$P_PORT --decode http://$D_HOST:$D_PORT

docker run -d --name ingress --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $INGRESS_SRC:/recipe:ro -v $INGRESS_SRC:/front:ro -v $INGRESS_WORKSPACE:/workspace:ro \
  -v $INGRESS_DEPS:/deps:ro -v $INGRESS_INDUCTOR:/inductor:ro -v $TOKENIZER_VIEW:$MODEL:ro \
  -v $FASTOKENS_DEPS:/fastokensdeps:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e PYTHONPATH=/fastokensdeps:/deps:/inductor:/workspace:/recipe:/front -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e PATH=/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e ATOM_FRONT_IDS_B64=1 -e ATOM_FRONT_SPLICE_BODY=1 \
  $INGRESS_IMAGE python /front/exact_tokenizer_ingress_multiprocess_candidate.py \
  --model $MODEL --backend http://$P_HOST:$ROUTER_PORT --host $P_HOST --port $INGRESS_PORT \
  --processes 4 --workers 16 --queued 8192 --max-connections 8192 \
  --max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200
until curl -sf http://$P_HOST:$INGRESS_PORT/health; do sleep 5; done
```

**Warm-up.**

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT 4p8d_tp8s1-poll4   # startup gate: 32 parallel + 8 serial
```

As measured, c8 ran on the stack brought up for c16, directly after the c16
window, without restarting anything and without another pre-warm.

**AgentX client.**

```bash
# Inside the AgentX client container ($AIPERF_IMAGE, --network=host, ulimit nofile 65536:524288,
# the tokenizer view mounted read-only at $MODEL), started on the P node.
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
  AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
  AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
  AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  AIPERF_DATASET_MMAP_CACHE_DIR=$CLIENT_CACHE/dataset_mmap XDG_CACHE_HOME=$CLIENT_CACHE \
  HF_HUB_CACHE=$CLIENT_HF/hub HF_DATASETS_CACHE=$CLIENT_CACHE/datasets
aiperf profile --scenario inferencex-agentx-mvp --url http://$P_HOST:$INGRESS_PORT \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 8 --benchmark-duration 3600 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir $OUT/c8 --no-server-metrics
```

### c16

**Result.** x = 753.8 tok/s/user, y = 10,754 tok/s/GPU (total 129,047 tok/s over 12 GPUs, output 819 tok/s; span of the records 3,598.7 s). TTFT mean / P50 / P90 / P99 = 198 / 154 / 356 / 971 ms. ITL mean / P50 / P90 / P99 = 1.002 / 0.946 / 1.327 / 1.817 ms. 2,856 requests, 0 errors. Window 2026-11-25 18:20:38 - 19:21:08 UTC (3,630 s). Compiles inside the window: P 8, D 0. D batch per rank 1.42.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 0-3, plus the Mooncake Store, router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 64`, poll 16, 1 API server) on GPUs 0-7. Mooncake Store 256 GiB. 12 GPUs. Ports as defined above (base 30400). Driver segment name: `4p8d_tp8s1-poll4`.

**Mooncake Store.**

```bash
# On the P node. Owner NIC rdma7, capacity 256 GiB.
for m in master owner; do
  mkdir -p $STORE_DIR/$m
  for f in master.py owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/rdma7/g; s/OWNER_IP/$P_HOST/g; s/OWNER_HOST/p-node/g; s/CAPACITY_GIB/256/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/$m/$f
  done
done

docker run -d --name store-master --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/master:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/master.py
sleep 6
docker run -d --name store-owner --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/owner:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/boot.py
# Wait until all 256 x 1 GiB segments are mounted and the put/get check passed.
until [ -f $STORE_DIR/owner/ready.json ]; do sleep 5; done; cat $STORE_DIR/owner/ready.json
```

**P (P node).** Start after the Store is ready, then wait for the four KV registrations.

```bash
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e ATOM_HOST_IP=$P_HOST \
  -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Check that the D log has no `declined the` lines (every Mono width built). `--max-num-batched-tokens 1024` and `--gpu-memory-utilization 0.65` come after the shared 16384 and 0.9 and win.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_DISABLE_MORI_EP=1 \
  -e ATOM_ENABLE_PREFILL_DELAYER=0 -e ATOM_MONO_POLL_SLEEP_UNITS=16 -e ATOM_PROMPT_IDS_B64=1 \
  -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 64 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --moe-backend standard --all2all-backend none --gpu-memory-utilization 0.65
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** As measured, the ingress was first started without the two `ATOM_FRONT_*` variables, the gate below ran through it, and it was then replaced by the command below, which served the pre-warm and the window.

```bash
docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
  $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
  --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$P_PORT --decode http://$D_HOST:$D_PORT

docker run -d --name ingress --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $INGRESS_SRC:/recipe:ro -v $INGRESS_SRC:/front:ro -v $INGRESS_WORKSPACE:/workspace:ro \
  -v $INGRESS_DEPS:/deps:ro -v $INGRESS_INDUCTOR:/inductor:ro -v $TOKENIZER_VIEW:$MODEL:ro \
  -v $FASTOKENS_DEPS:/fastokensdeps:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e PYTHONPATH=/fastokensdeps:/deps:/inductor:/workspace:/recipe:/front -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e PATH=/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e ATOM_FRONT_IDS_B64=1 -e ATOM_FRONT_SPLICE_BODY=1 \
  $INGRESS_IMAGE python /front/exact_tokenizer_ingress_multiprocess_candidate.py \
  --model $MODEL --backend http://$P_HOST:$ROUTER_PORT --host $P_HOST --port $INGRESS_PORT \
  --processes 4 --workers 16 --queued 8192 --max-connections 8192 \
  --max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200
until curl -sf http://$P_HOST:$INGRESS_PORT/health; do sleep 5; done
```

**Warm-up.**

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT 4p8d_tp8s1-poll4   # startup gate: 32 parallel + 8 serial
# 900 s AgentX pre-warm with the same trace and seed (output discarded):
# run the client command below with --concurrency 16 --benchmark-duration 900
# and --output-artifact-dir $OUT/c16-prewarm
```

As measured, the stack was brought up at 2026-11-25 17:43 UTC and gated. A
first pre-warm attempt of 720 s failed at once (the AgentX scenario needs at
least 900 s) and a c16 client that started without pre-warm was stopped after
about 3 minutes and discarded. The 900 s c16 pre-warm below then ran (P
compiled 23 shapes during it), and the c16 window followed. P still compiled
8 prefill shapes inside the window. The same stack then served c8, c2, c32
and (with D replaced) c1.

**AgentX client.**

```bash
# Inside the AgentX client container ($AIPERF_IMAGE, --network=host, ulimit nofile 65536:524288,
# the tokenizer view mounted read-only at $MODEL), started on the P node.
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
  AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
  AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
  AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  AIPERF_DATASET_MMAP_CACHE_DIR=$CLIENT_CACHE/dataset_mmap XDG_CACHE_HOME=$CLIENT_CACHE \
  HF_HUB_CACHE=$CLIENT_HF/hub HF_DATASETS_CACHE=$CLIENT_CACHE/datasets
aiperf profile --scenario inferencex-agentx-mvp --url http://$P_HOST:$INGRESS_PORT \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 16 --benchmark-duration 3600 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir $OUT/c16 --no-server-metrics
```

### c32

**Result.** x = 602.6 tok/s/user (P90 ITL 1.660 ms), y = 22,691 tok/s/GPU (12 GPUs; aiperf `total_token_throughput` / 12 = 22,526). TTFT mean / P50 / P90 / P99 = 445 / 192 / 501 / 5,005 ms. ITL P50 / P90 / P99 = 1.120 / 1.660 / 3.174 ms. 5,215 requests, 0 errors. Window 2026-11-30 11:58:00 - 12:58:30 UTC (3,630 s). D step 4.27 ms (server ITL 1.216 ms x 3.51; 11-26: 4.97 ms) at 2.12 requests per step. Compiles inside the window: D 0. Against the 11-26 c32 point (469.6 / 22,831): x +28%, y -0.6% (same workload, within noise); TTFT mean +53% and P99 3.9x, see the note below.

**Nodes and GPUs.** P node: P (DEP4) on GPUs 0-3, selected by UUID, plus the Mooncake Store owner (256 GiB, NIC `rdma7`), router, ingress and AgentX client. D node: D (TP8 Mono, `--max-num-seqs 64`, poll 16, 1 API server) on GPUs 0-7. 12 GPUs. Stack: [Mono branch](#software-stack); variables as in [c1](#c1).

**Mooncake Store.** As in [c2](#c2) (256 GiB, owner NIC `rdma7`). As
measured, the Store master ran on the D node and the owner on the P node;
the master carries only control traffic.

**P (P node).** As c1, with GPUs 0-3, Store NICs `rdma0`-`rdma3`, owner NIC
`rdma7`, `ATOM_PD_EARLY_HANDOFF=0` and the UUID patch's `numa_utils.py`
mounted:

```bash
P_GPU_UUIDS=$(echo $GPU_UUID_ORDER | cut -d, -f1-4)   # GPUs 0-3
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE_MONO:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_COMMON/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_COMMON/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -v $AITER_P_MONO/aiter/ops/flydsl/kernels/mega_moe:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe:ro \
  -v $AITER_P_MONO/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $DIAG_PATCH_MONO/numa_utils.py:/app/ATOM/atom/utils/numa_utils.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=0 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.rdma_devices\":\"rdma0,rdma1,rdma2,rdma3\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$P_GPU_UUIDS \
  -e ATOM_HOST_IP=$P_HOST -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
  --spec-decode-acceptance-length 3.51 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** The [c1](#c1) D command with these three changes:
`-e ATOM_MONO_POLL_SLEEP_UNITS=16` instead of 4, `--max-num-seqs 64` instead
of 1, and
`--cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64]'`
instead of `'[1]'`. As measured, D also had `--torch-profiler-dir` set (the
profiler endpoint was never triggered).

**Router, ingress, warm-up and client.** As [c1](#c1), with
`--concurrency 32` and `--output-artifact-dir $OUT/c32`. With 28 rails each
registering 164 x 2 GiB KV chunks on first use (70-86 s per rail), the rail
warm-up must finish before the gate; once all 28 rails were ready it passed
in 18 s.

**Note on TTFT.** TTFT P50 is the same as on the 11-26 stack (192 against
195 ms), but the tail is longer (P99 5.0 s against 1.3 s). The P side
changed: no early handoff on this branch (D cannot pull KV while P computes)
and the #8806 MegaMoE. The tail was not isolated further; at c64 (below)
the same kind of tail came from a few P stalls.

### c64

**Result.** x = 431.0 tok/s/user (P90 ITL 2.320 ms), y = 43,709 tok/s/GPU (12 GPUs; aiperf / 12 = 43,441). TTFT mean / P50 / P90 / P99 = 728 / 191 / 530 / 18,564 ms. ITL P50 / P90 / P99 = 1.976 / 2.320 / 2.847 ms. 12,350 requests, 0 errors. Window 2026-11-30 14:16:03 - 15:16:33 UTC (3,630 s). D batch per rank 1.25, D step 6.96 ms. Compiles inside the window: D 0. No earlier c64 point exists on this ladder.

**Nodes and GPUs.** As [c32](#c32), but D is DEP8 Mono (MegaMoE, `--max-num-seqs 16` per rank, poll 16, 1 API server) on GPUs 0-7. 12 GPUs.

**Why D DEP8 and not TP8.** A D TP8 Mono run at c64 was stopped after
8 minutes: 19% of its steps had more than 8 requests (48 rows), the Mono
limit, and fell back to the standard path; x was about 252. With DEP8 every
rank holds 1-2 requests, 0% of steps exceed the limit (`V4.1 mono decode on`
and `mono draft on` on all ranks), and x is 431.

**Mooncake Store, P, router, ingress, warm-up and client.** As [c32](#c32),
with `--concurrency 64` and `--output-artifact-dir $OUT/c64`.

**D (D node).**

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE_MONO:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_COMMON/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_COMMON/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -v $AITER_D_MOE/aiter/ops/flydsl/kernels/mega_moe:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe:ro \
  -v $AITER_D_MOE/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e MC_NUM_QP_PER_EP=1 -e ATOM_PROMPT_IDS_B64=1 -e ATOM_MONO_POLL_SLEEP_UNITS=16 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
  --spec-decode-acceptance-length 3.51 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 16 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance least_requests
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

As measured, D also had `--torch-profiler-dir` set (never triggered).

**Note on TTFT.** 133 requests (1.1%) had TTFT above 10 s, in four bursts;
in each, all four P ranks stopped scheduling prefills for up to about 50 s
while one rank finished a step, and D idled. Without those requests the TTFT
mean is 281 ms. The stall is on P and was not fixed in this tree.

### c256

**Result (latest stack).** x = 265.8 tok/s/user (P90 ITL 3.763 ms), y = 152,884 tok/s/GPU (total 1,834,607 tok/s over 12 GPUs, record span 3,624 s; aiperf `total_token_throughput` / 12 = 140,984). TTFT mean / P50 / P90 / P99 = 314 / 237 / 504 / 1,536 ms. ITL mean / P50 / P90 / P99 = 3.573 / 3.592 / 3.763 / 4.226 ms. 43,654 requests, 0 errors. aiperf window 2026-12-02 10:12:41 - 11:18:11 UTC (3,930 s including the cancel-drain). Compiles inside the window: P0, P1, D 0. D batch per rank 5.5, D step 12.72 ms. No Store `-800`. Against the 11-26 c256 point (257.7 / 151,919, below): x +3.1%, y +0.6%, TTFT mean 314 ms against 407 ms (-23%).

At 5.5 requests per D rank the latest stack's D changes (large MegaMoE route
in graphs, #4064) have little to work on: D's step went from about 12.9 ms to
12.72 ms. Both P instances were nearly idle (about 0.23 of measured prefill
capacity, 0.2 requests waiting on average). Which change accounts for the
lower TTFT was not separated.

**Layout.** 2P1D: P0 DEP2 (GPUs 0-1, Store NICs `rdma0,rdma1`) + P1 DEP2
(GPUs 2-3, `rdma2,rdma3`) on the P node, D DEP8 on the D node, 12 GPUs. Store
256 GiB (four 64 GiB owners on `rdma4`-`rdma7`, `OWNER_GIB=64`) on the **P
node**, not on a dedicated host: run the
[Latest-stack setup](#latest-stack-setup-c512-c2048) Store commands on the P
node with `STORE_HOST=$P_HOST`. The router, ingress and AgentX client ran on
the D node (bind them to `$D_HOST`; the router's `--prefill` URLs still point
at the P node). D is the latest-stack D command **without**
`--api-server-count 4` (one API server). Everything else is as
[c512](#c512).

```bash
STORE_HOST=$P_HOST   # then the Store commands of Latest-stack setup on the P node, with OWNER_GIB=64
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
wait_p 0 2; wait_p 1 2
# then D (D node, one API server), start_router 2, the ingress, the warm-up and the client with --concurrency 256
```

**11-26 c256 point (superseded).** The commands below are the 11-26 stack's
c256 point (P DEP4 + D DEP8). They are kept because other sections reuse its
ingress and client commands. Result: x = 257.7 tok/s/user, y = 151,919 tok/s/GPU (total 1,823,027 tok/s over 12 GPUs, output 12,199 tok/s; span of the records 3,623.7 s). TTFT mean / P50 / P90 / P99 = 407 / 323 / 666 / 1,942 ms. ITL mean / P50 / P90 / P99 = 3.696 / 3.713 / 3.880 / 4.443 ms. P90 E2E interactivity 133.3. 43,463 requests, 0 errors. Window 2026-11-25 20:01:55 - 21:07:25 UTC (3,930 s). Compiles inside the window: P 0, D 0. D batch per rank 5.67.

**Nodes and GPUs (11-26 point).** P node: P (DEP4) on GPUs 0-3, plus the Mooncake Store, router, ingress and AgentX client. D node: D (DEP8 MegaMoE, `--max-num-seqs 128`, 1 API server) on GPUs 0-7. Mooncake Store 256 GiB. 12 GPUs. Ports as defined above (base 30400). Driver segment name: `4p8d_dep8`.

**Mooncake Store.**

```bash
# On the P node. Owner NIC rdma7, capacity 256 GiB.
for m in master owner; do
  mkdir -p $STORE_DIR/$m
  for f in master.py owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/rdma7/g; s/OWNER_IP/$P_HOST/g; s/OWNER_HOST/p-node/g; s/CAPACITY_GIB/256/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/$m/$f
  done
done

docker run -d --name store-master --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/master:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/master.py
sleep 6
docker run -d --name store-owner --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $STORE_DIR/owner:/side \
  -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
  -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  --entrypoint python3 $ATOM_IMAGE -u /side/boot.py
# Wait until all 256 x 1 GiB segments are mounted and the put/get check passed.
until [ -f $STORE_DIR/owner/ready.json ]; do sleep 5; done; cat $STORE_DIR/owner/ready.json
```

**P (P node).** Start after the Store is ready, then wait for the four KV registrations.

```bash
docker run -d --name atom-P --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=1 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
  -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$P_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$P_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.owner_rdma_devices\":\"rdma7\"}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
  -e ATOM_PROMPT_IDS_B64=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e ATOM_HOST_IP=$P_HOST \
  -e ATOM_DP_MASTER_PORT=$P_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$P_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $P_PORT -tp 4 --data-parallel-master-ip $P_HOST \
  --data-parallel-master-port $P_DP_MASTER_PORT --data-parallel-base-port $P_DP_BASE_PORT \
  --max-num-seqs 128 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $P_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance share_cache \
  --long-prefill-token-threshold 8192
until [ "$(docker logs atom-P 2>&1 | grep -c 'Mooncake KV registration complete')" -ge 4 ]; do sleep 5; done
```

**D (D node).** Expected D startup lines: `[MEGA-CAPACITY] built capacity=1024, ep=8, experts/rank=48` and no `Shared expert fusion: mode=LOCAL_REPLICA`. `--max-num-batched-tokens 1024` comes after the shared 16384 and wins.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_FILES/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm1.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py:ro \
  -v $AITER_FILES/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py:ro \
  -v $AITER_FILES/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_FILES/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e ATOM_PROMPT_IDS_B64=1 -e MC_NUM_QP_PER_EP=1 -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ATOM_HOST_IP=$D_HOST -e ATOM_DP_MASTER_PORT=$D_DP_MASTER_PORT -e ATOM_DP_BASE_PORT=$D_DP_BASE_PORT \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --spec-decode-acceptance-length 3.51 \
  --state-checkpoint-interval-tokens 8192 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $D_DP_MASTER_PORT --data-parallel-base-port $D_DP_BASE_PORT \
  --max-num-seqs 128 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $D_HS_PORT, \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64,96,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance least_requests
# On the P node: wait for both servers.
until curl -sf http://$P_HOST:$P_PORT/health && curl -sf http://$D_HOST:$D_PORT/health; do sleep 5; done
```

**Router and encoding ingress (P node).** As measured, the ingress was first started without the two `ATOM_FRONT_*` variables, the gate below ran through it, and it was then replaced by the command below, which served the pre-warm and the window.

```bash
docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
  $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
  --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
  --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$P_HOST:$P_PORT --decode http://$D_HOST:$D_PORT

docker run -d --name ingress --network=host --ipc=host --ulimit nofile=65536:524288 \
  -v $INGRESS_SRC:/recipe:ro -v $INGRESS_SRC:/front:ro -v $INGRESS_WORKSPACE:/workspace:ro \
  -v $INGRESS_DEPS:/deps:ro -v $INGRESS_INDUCTOR:/inductor:ro -v $TOKENIZER_VIEW:$MODEL:ro \
  -v $FASTOKENS_DEPS:/fastokensdeps:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -e PYTHONPATH=/fastokensdeps:/deps:/inductor:/workspace:/recipe:/front -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e PATH=/root/.cargo/bin:/usr/local/go/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -e ATOM_FRONT_IDS_B64=1 -e ATOM_FRONT_SPLICE_BODY=1 \
  $INGRESS_IMAGE python /front/exact_tokenizer_ingress_multiprocess_candidate.py \
  --model $MODEL --backend http://$P_HOST:$ROUTER_PORT --host $P_HOST --port $INGRESS_PORT \
  --processes 4 --workers 16 --queued 8192 --max-connections 8192 \
  --max-keepalive-connections 2048 --timeout-keep-alive 600 --request-timeout 7200
until curl -sf http://$P_HOST:$INGRESS_PORT/health; do sleep 5; done
```

**Warm-up.**

```bash
python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT 4p8d_dep8   # startup gate: 32 parallel + 8 serial
# P prefill pre-warm, repeated until a pass adds no FlyDSL / aiter compiles on P and D
cnt() { docker logs $1 2>&1 | grep -a -c -E 'FlyDSL AOT\] built|finish build'; }
python3 $SCRIPTS/prewarm.py http://$P_HOST:$INGRESS_PORT; cnt atom-P   # (and cnt atom-D on the D node)
```

As measured, the whole stack was started fresh for this point
(2026-11-25 19:28 UTC) on nodes whose persistent cache directories already
held the kernels from earlier runs; one pre-warm pass gave 0 new compiles on P
and D. D used the default single API server; the capture table above is the
one D reported in its `Engine kwargs` line.

**AgentX client.**

```bash
# Inside the AgentX client container ($AIPERF_IMAGE, --network=host, ulimit nofile 65536:524288,
# the tokenizer view mounted read-only at $MODEL), started on the P node.
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
  AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
  AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
  AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
  AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
  AIPERF_DATASET_MMAP_CACHE_DIR=$CLIENT_CACHE/dataset_mmap XDG_CACHE_HOME=$CLIENT_CACHE \
  HF_HUB_CACHE=$CLIENT_HF/hub HF_DATASETS_CACHE=$CLIENT_CACHE/datasets
aiperf profile --scenario inferencex-agentx-mvp --url http://$P_HOST:$INGRESS_PORT \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 256 --benchmark-duration 3600 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' --stats-interval 30 --random-seed 42 \
  --failed-request-threshold 0.1 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --agentic-warmup-grace-period 1800 \
  --use-server-token-count --no-gpu-telemetry --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir $OUT/c256 --no-server-metrics
```

### Latest-stack setup (c512-c2048)

These four points share the commands below; each point's section gives only
its layout, Store size and the calls. The stack is described in
[Latest stack (c512-c2048)](#latest-stack-c512-c2048). Every P instance of a
point runs on one P node (which also runs the router, ingress and AgentX
client), D DEP8 on a D node, and the Store on a third, dedicated host. The
c256 point differs in placement (Store on the P node; router, ingress and
client on the D node; see [c256](#c256)).

Variables, in addition to [Setup](#setup-once-per-node-pair) (the Setup port
constants are not used here; these points use a port base per node):

```bash
STORE_HOST=<IP of the dedicated Store host>
ATOM_TREE_LATEST=<ATOM tree, see Latest stack: de7d8ec1c + #3952 + #3741 + MegaMoE quant switch + L3 + #4064>
DIAG_PATCH_LATEST=<dir with numa_utils.py and mooncake_connector.py: the UUID-selection patch built on $ATOM_TREE_LATEST>
AITER_COMMON=<aiter overlay with the five non-MoE files>
AITER_D_MOE=<aiter checkout at main 4122ef51>
AITER_P_DEP2=<aiter overlay: 4122ef51 + #8946@1c18a6bec + bnt0ep1 + R16 + #8975@1b8a09253>
AITER_P_DEP4=<aiter overlay: #8985@f45e1fb3b + R16 (EP4) + A4W4 T8985 switch + #8975@1b8a09253>
BASE=26000                       # P instance i: server BASE+100*(i+1), DP master +2, DP base +10, handshake +20
D_PORT=26100 ROUTER_PORT=26030 ROUTER_PROM_PORT=26031 INGRESS_PORT=26040
STORE_MASTER_PORT=20070 STORE_META_PORT=20071 STORE_METRICS_PORT=20072   # on $STORE_HOST
# On the P node: GPU UUIDs in index order, as the driver computed them.
GPU_UUID_ORDER=$(python3 -c "import subprocess,re; o=subprocess.check_output(['rocm-smi','--showuniqueid']).decode(); u={int(m.group(1)):'GPU-%016x'%int(m.group(2),16) for m in re.finditer(r'GPU\[(\d+)\]\s*:\s*Unique ID: 0x([0-9a-f]+)',o)}; print(','.join(u[i] for i in sorted(u)))")
```

**Mooncake Store (Store host).** A master and four owners, one per NIC
`rdma4`-`rdma7`, all with `MC_RDMA_NOTIFY_ENABLED=0`, using the templates of
[Setup](#setup-once-per-node-pair). `OWNER_GIB` is 64 at c256 and c512 and
512 at c768, c1280 and c2048.

```bash
OWNER_GIB=512
mkdir -p $STORE_DIR/master
for f in master.py; do
  sed -e "s/OWNER_IP/$STORE_HOST/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
      $STORE_DIR/tpl/$f > $STORE_DIR/master/$f
done
for nic in rdma4 rdma5 rdma6 rdma7; do
  mkdir -p $STORE_DIR/owner-$nic
  for f in owner.py store_collapse.c boot.py; do
    sed -e "s/OWNER_NIC/$nic/g; s/OWNER_IP/$STORE_HOST/g; s/OWNER_HOST/store-$nic/g; s/CAPACITY_GIB/$OWNER_GIB/g" \
        -e "s/PROTO/rdma/g; s/HPORT/$STORE_META_PORT/g; s/MPORT/$STORE_MASTER_PORT/g; s/XPORT/$STORE_METRICS_PORT/g" \
        $STORE_DIR/tpl/$f > $STORE_DIR/owner-$nic/$f
  done
done
store_run() {  # store_run NAME SIDE_DIR SCRIPT
  docker run -d --name $1 --network=host --ipc=host --ulimit memlock=-1 \
    --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
    --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
    -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
    -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
    -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
    -v $2:/side \
    -e PYTHONUNBUFFERED=1 -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MC_NUM_QP_PER_EP=1 \
    -e MC_MAX_MR_SIZE=1073741824 -e MC_ENABLE_PARALLEL_REG_MR=0 -e MC_MAX_CONCURRENT_REG_MR=1 \
    -e MOONCAKE_DISABLE_HIP_DMABUF=1 -e MC_RDMA_NOTIFY_ENABLED=0 \
    --entrypoint python3 $ATOM_IMAGE -u /side/$3
}
store_run store-master $STORE_DIR/master master.py; sleep 6
for nic in rdma4 rdma5 rdma6 rdma7; do store_run store-owner-$nic $STORE_DIR/owner-$nic boot.py; sleep 3; done
# Wait until every owner has mounted all of its segments and passed the put/get check.
for nic in rdma4 rdma5 rdma6 rdma7; do until [ -f $STORE_DIR/owner-$nic/ready.json ]; do sleep 10; done; done
```

On a host with a large page cache the THP collapse of a 1 GiB segment can
fail with `errno=12`; the measured owners retried a failed segment (up to
120 times, 15 s apart) instead of exiting. Do not start the client before
every owner is ready: at c768 the owners were still mounting memory when the
client started, and that run is the one with the Store `-800` errors.

**P instance (P node).** `start_p I TP GPUS NICS R AITER_P TUNE_ENV`: instance
index `I` (0-based), `-tp TP`, physical GPU indices `GPUS` (for example
`1-2` for GPUs 0-1, in `cut -f` form), Store NICs `NICS`,
`num_redundant_experts` `R`, the P aiter overlay and its tuning variable.
Start every instance, then wait for each one's KV registrations.

```bash
start_p() {
  local I=$1 TP=$2 GPUS=$3 NICS=$4 R=$5 AP=$6 TUNE=$7
  local PORT=$((BASE + 100 * (I + 1)))
  docker run -d --name atom-P$I --network=host --ipc=host --ulimit memlock=-1 \
    --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
    --device /dev/kfd --device /dev/dri --group-add video --group-add render \
    --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
    -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
    -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
    -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
    -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
    -v $ATOM_TREE_LATEST:/app/ATOM \
    -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
    -v $AITER_COMMON/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:ro \
    -v $AITER_COMMON/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
    -v $AITER_COMMON/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
    -v $AITER_COMMON/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
    -v $AP/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
    -v $AP/aiter/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:/app/aiter-test/aiter/configs/model_configs/dsv4_batched_gemm_a8w8_blockscale_mxscale_bpreshuffle_tuned.csv:ro \
    -v $AP/aiter/ops/batched_gemm_op_a8w8.py:/app/aiter-test/aiter/ops/batched_gemm_op_a8w8.py:ro \
    -v $AP/aiter/ops/flydsl/batched_gemm_a8w8_gfx950.py:/app/aiter-test/aiter/ops/flydsl/batched_gemm_a8w8_gfx950.py:ro \
    -v $AP/aiter/ops/flydsl/gemm_a8w8_mxfp8_4wave.py:/app/aiter-test/aiter/ops/flydsl/gemm_a8w8_mxfp8_4wave.py:ro \
    -v $AP/aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py:/app/aiter-test/aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py:ro \
    -v $AP/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
    -v $AP/aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py:/app/aiter-test/aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py:ro \
    -v $AP/aiter/ops/flydsl/kernels/mega_moe:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe:ro \
    -v $AP/aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py:/app/aiter-test/aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py:ro \
    -v $AP/aiter/ops/flydsl/kernels/mxfp8_scale_shuffle_triton.py:/app/aiter-test/aiter/ops/flydsl/kernels/mxfp8_scale_shuffle_triton.py:ro \
    -v $AP/aiter/ops/flydsl/mxscale_preshuffle_kernels.py:/app/aiter-test/aiter/ops/flydsl/mxscale_preshuffle_kernels.py:ro \
    -v $DIAG_PATCH_LATEST/mooncake_connector.py:/app/ATOM/atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py:ro \
    -v $DIAG_PATCH_LATEST/numa_utils.py:/app/ATOM/atom/utils/numa_utils.py:ro \
    -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
    -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
    -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
    -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
    -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
    -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e OFFLOAD_LOAD_WORKERS=1 \
    -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 -e ATOM_PD_EARLY_HANDOFF=0 -e ATOM_ENABLE_PREFILL_DELAYER=0 \
    -e ATOM_DP_IDLE_WHEN_BLOCKED=1 -e ATOM_KV_OFFLOAD=mooncake_store \
    -e ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.local_hostname\":\"$P_HOST\",\"mooncake_store.protocol\":\"rdma\",\"mooncake_store.master\":\"$STORE_HOST:$STORE_MASTER_PORT\",\"mooncake_store.metadata\":\"http://$STORE_HOST:$STORE_META_PORT/metadata\",\"mooncake_store.rdma_devices\":\"$NICS\"}" \
    -e MC_NUM_QP_PER_EP=1 -e MC_MAX_MR_SIZE=1073741824 -e MC_TCP_BIND_ADDRESS=$P_HOST \
    -e ATOM_PROMPT_IDS_B64=1 -e MC_TRANSFER_TIMEOUT=300 -e ATOM_EPLB_MAX_REBALANCES=1 \
    -e ATOM_MEGA_MOE_QUANT=a4w4 -e AITER_MEGA_EP2_REDUNDANT=1 -e $TUNE -e MC_RDMA_NOTIFY_ENABLED=0 \
    -e ATOM_GPU_UUID_ORDER=$GPU_UUID_ORDER -e ROCR_VISIBLE_DEVICES=$(echo $GPU_UUID_ORDER | cut -d, -f$GPUS) \
    -e ATOM_HOST_IP=$P_HOST -e ATOM_DP_MASTER_PORT=$((PORT + 2)) -e ATOM_DP_BASE_PORT=$((PORT + 10)) \
    $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
    --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
    --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
    --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
    --spec-decode-acceptance-length 3.51 \
    --server-port $PORT -tp $TP --data-parallel-master-ip $P_HOST \
    --data-parallel-master-port $((PORT + 2)) --data-parallel-base-port $((PORT + 10)) \
    --max-num-seqs 128 \
    --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_producer\", \"proxy_ip\": \"$P_HOST\", \"handshake_port\": $((PORT + 20)), \"protocol\": \"rdma\"}" \
    --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
    --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
    --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
    --dspark-config '{"confidence_schedule":false}' \
    --enable-dp-attention --enable-expert-parallel --moe-backend mega \
    --all2all-backend high-throughput --dp-load-balance share_cache \
    --long-prefill-token-threshold 8192 \
    --enable-eplb --eplb-config "{\"load_window_size\":128,\"rebalance_interval\":4096,\"num_redundant_experts\":$R}"
}
wait_p() {  # wait_p I TP: one 'Mooncake KV registration complete' line per rank
  until [ "$(docker logs atom-P$1 2>&1 | grep -c 'Mooncake KV registration complete')" -ge $2 ]; do sleep 5; done
}
```

Expected P startup lines: `EPLB runtime initialized: ... num_physical=416 ep_size=2`
(DEP2) and `MegaMoEV2 ... large-input route`.

**D (D node).** Identical at every latest-stack point. Expected D startup
lines: `[MEGA-CAPACITY] built capacity=1024, ep=8, experts/rank=48`, all 81
graphs captured, and no EPLB.

```bash
docker run -d --name atom-D --network=host --ipc=host --ulimit memlock=-1 \
  --ulimit nofile=65536:524288 --cap-add=IPC_LOCK --security-opt=seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --device /dev/infiniband -v /etc/libibverbs.d:/etc/libibverbs.d:ro \
  -v /usr/lib/x86_64-linux-gnu/libibverbs.so.1.14.39.0:/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so:ro \
  -v /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:/usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187:ro \
  -v $MODEL_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
  -v $ATOM_TREE_LATEST:/app/ATOM \
  -v $CACHE/aiter-jit:/app/aiter-test/aiter/jit -v $CACHE/atom:/root/.cache/atom -v $CACHE/mori:/root/.mori \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv:ro \
  -v $AITER_COMMON/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:/app/aiter-test/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py:ro \
  -v $AITER_COMMON/aiter/ops/gemm_op_a8w8.py:/app/aiter-test/aiter/ops/gemm_op_a8w8.py:ro \
  -v $AITER_COMMON/aiter/ops/mhc.py:/app/aiter-test/aiter/ops/mhc.py:ro \
  -v $AITER_D_MOE/aiter/ops/flydsl/kernels/mega_moe:/app/aiter-test/aiter/ops/flydsl/kernels/mega_moe:ro \
  -v $AITER_D_MOE/aiter/ops/flydsl/kernels/communication_ops_utils.py:/app/aiter-test/aiter/ops/flydsl/kernels/communication_ops_utils.py:ro \
  -v $DIAG_PATCH_LATEST/mooncake_connector.py:/app/ATOM/atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py:ro \
  -v $DIAG_PATCH_LATEST/numa_utils.py:/app/ATOM/atom/utils/numa_utils.py:ro \
  -e MC_GID_INDEX=1 -e MC_DISABLE_HIP=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1 \
  -e ATOM_MOONCAKE_MATCHED_RAILS=auto -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e NCCL_IB_DISABLE=0 \
  -e ATOM_DISABLE_MMAP=true -e ATOM_MONO_ENABLE=1 -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 \
  -e ATOM_DSPARK_DISABLE_COMPILE=1 -e ATOM_USE_CUSTOM_ALL_GATHER=0 -e ATOM_FRONTEND_PREFIX_HASH=1 \
  -e ATOM_DP_SESSION_AFFINITY=0 -e MORI_SHMEM_HEAP_SIZE=17179869184 -e PYTHONUNBUFFERED=1 \
  -e TRITON_CACHE_DIR=/root/.cache/atom/triton -e NCCL_DEBUG=WARN -e ATOM_ENABLE_PREFILL_DELAYER=0 \
  -e MC_NUM_QP_PER_EP=1 -e ATOM_PROMPT_IDS_B64=1 -e MC_TRANSFER_TIMEOUT=300 \
  -e ATOM_MEGA_MOE_QUANT=a4w4 -e ATOM_MEGA_CAPTURE_LARGE=1 -e MC_RDMA_NOTIFY_ENABLED=0 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ATOM_HOST_IP=$D_HOST \
  -e ATOM_DP_MASTER_PORT=$((D_PORT + 2)) -e ATOM_DP_BASE_PORT=$((D_PORT + 10)) \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL --host 0.0.0.0 --trust-remote-code --kv_cache_dtype fp8 --block-size 16 \
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 \
  --method dspark --num-speculative-tokens 5 --state-checkpoint-interval-tokens 8192 \
  --spec-decode-acceptance-length 3.51 \
  --server-port $D_PORT -tp 8 --data-parallel-master-ip $D_HOST \
  --data-parallel-master-port $((D_PORT + 2)) --data-parallel-base-port $((D_PORT + 10)) \
  --max-num-seqs 128 --max-num-batched-tokens 1024 \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$D_HOST\", \"handshake_port\": $((D_PORT + 20)), \"protocol\": \"rdma\"}" \
  --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,68,72,76,80,84,85,88,92,96,100,104,108,112,116,120,124,128]' \
  --cudagraph-mode FULL --level 3 --disable-uvicorn-access-log \
  --index-cache-dtype fp4 --attn-prefill-chunk-size 16384 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --enable-dp-attention --enable-expert-parallel --moe-backend mega \
  --all2all-backend high-throughput --dp-load-balance least_requests \
  --api-server-count 4
```

The capture table is every size from 1 to 64, then every 4 to 128, plus 85:
85 x 6 rows (5 speculative tokens + 1) = 510 is the largest graph within
MegaMoE's small-input capacity of 512; with `ATOM_MEGA_CAPTURE_LARGE=1` the
graphs above it take the fused large-input route. As measured, D also had
`--torch-profiler-dir` set (never triggered in the window).

**Router (P node).** One `--prefill` per P instance, in instance order.
`$ATOMESH_BIN` is the atomesh main build (see [Latest stack](#latest-stack-c512-c2048)).

```bash
start_router() {  # start_router NUM_P
  local PREFILLS="" i
  for i in $(seq 0 $(($1 - 1))); do PREFILLS="$PREFILLS --prefill http://$P_HOST:$((BASE + 100 * (i + 1)))"; done
  docker run -d --name atomesh-router --network=host --ipc=host --ulimit nofile=65536:524288 \
    -v $ATOMESH_BIN:/router/atomesh:ro -v $TOKENIZER_VIEW:$MODEL:ro -v $MODEL_WEIGHTS:/model-weights:ro \
    -e LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib \
    $ROUTER_IMAGE /router/atomesh launch --host $P_HOST --pd-disaggregation \
    --prefill-policy cache_aware --decode-policy cache_aware \
    --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
    --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL \
    --disable-circuit-breaker --request-timeout-secs 1800 \
    --port $ROUTER_PORT --prometheus-port $ROUTER_PROM_PORT \
    --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 --prepare-workers 4 \
    --prepare-queue-capacity 16384 --health-check-timeout-secs 30 --queue-size 16384 \
    $PREFILLS --decode http://$D_HOST:$D_PORT
}
```

**Encoding ingress (P node).** The ingress command of [c256](#c256) (with
`ATOM_FRONT_IDS_B64=1 ATOM_FRONT_SPLICE_BODY=1`, `--queued 8192
--max-connections 8192`), using the port constants above.

**Warm-up, in this order.**

1. Startup gate: `python3 $SCRIPTS/gate.py http://$P_HOST:$INGRESS_PORT <label>`.
2. Pre-warm, repeated until two consecutive passes add no FlyDSL / aiter
   compiles on any P instance or D:
   ```bash
   cnt() { docker logs $1 2>&1 | grep -a -c -E 'FlyDSL AOT\] built|finish build'; }
   python3 $SCRIPTS/prewarm.py http://$P_HOST:$INGRESS_PORT; for c in $(docker ps --format '{{.Names}}' | grep atom-P); do cnt $c; done
   ```
3. Rail warm-up: send rounds of 64 short requests (a few hundred tokens,
   `max_tokens` 1) through the ingress until every P instance's log has one
   `PD_RAIL_READY` line per P-rank x remote-D-NIC rail (14 per DEP2 instance,
   28 per DEP4 instance) and no `previously failed` or `Failed to register`
   line. As measured this took 54 s at c1280.
4. AgentX client: the [c256](#c256) client command with the point's
   `--concurrency` and `--output-artifact-dir`; the client ran on the P node.

### c512

**Result.** x = 224.7 tok/s/user (P90 ITL 4.451 ms), y = 282,778 tok/s/GPU (total 3,393,334 tok/s over 12 GPUs, record span 3,625 s; aiperf `total_token_throughput` / 12 = 260,811). TTFT mean / P50 / P90 / P99 = 559 / 374 / 880 / 4,002 ms. ITL mean / P50 / P90 / P99 = 4.259 / 4.248 / 4.451 / 5.215 ms. 83,568 requests, 0 errors. aiperf window 2026-12-02 08:07:31 - 09:13:01 UTC (3,930 s including the cancel-drain). Compiles inside the window: P0 0, P1 0, D 1. D batch per rank 12.8, D step 15.11 ms. No Store `-800` on any P. Against the 11-26 c512 point (P DEP4 + D DEP8, 203.6 / 273,135, TTFT mean 1.17 s; in the superseded table under [Points](#points)): x +10.4%, y +3.5%, TTFT mean -52%.

P load: both P instances at about 0.47 of their measured prefill capacity
(0.48 / 0.46), busy 99% of the time with 1.4 requests waiting on average; D
is far from full at 12.8 rows per rank. At this fixed concurrency the gain
shows in x and TTFT rather than in y.

**Layout.** 2P1D: P0 DEP2 (GPUs 0-1, Store NICs `rdma0,rdma1`) + P1 DEP2
(GPUs 2-3, `rdma2,rdma3`) on the P node, D DEP8 on the D node, 12 GPUs.
Store 256 GiB: four 64 GiB owners on the dedicated Store host
(`OWNER_GIB=64`). The client started only after the Store master reported
the full 256 GiB with all four owners ready. The run's launch spec still
carried a stale template note describing a 2 TiB Store; the Store that ran
was 256 GiB (at the end 237.6 GB of 274.9 GB in use, with normal LRU
eviction).

```bash
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
wait_p 0 2; wait_p 1 2
# then D (D node), start_router 2, the ingress, the warm-up and the client with --concurrency 512
```

### c768

**Result.** x = 194.2 tok/s/user (P90 ITL 5.150 ms), y = 394,524 tok/s/GPU (total 4,734,289 tok/s over 12 GPUs, record span 3,629 s; aiperf `total_token_throughput` / 12 = 364,274). TTFT mean / P50 / P90 / P99 = 2,251 / 1,342 / 4,630 / 14,157 ms. ITL mean / P50 / P90 / P99 = 4.797 / 4.876 / 5.150 / 5.377 ms. 118,626 requests, 0 errors. aiperf window 2026-12-02 06:17:37 - 07:23:07 UTC (3,930 s including the cancel-drain). Compiles inside the window: P0, P1, D 0. D batch per rank 20.2, D step 17.06 ms. Against the 11-26 c768 point (160.7 / 375,861): x +21%, y +5%, TTFT mean 2.25 s against 2.71 s.

**Conservative.** P0's Store reads failed with `-800` from about 10 minutes
after the client started until the end of the window (about 43% of its Store
reads fell back to recompute; P1 and D had none). The client saw no errors,
but P0 did more prefill (twice P1's new tokens per arrival, so the router sent
more requests to P1). TTFT and y are therefore conservative; x (a D-side
number) is not affected. See the known issue in
[Latest stack](#latest-stack-c512-c2048).

**Layout.** As [c512](#c512), with the 2 TiB Store (`OWNER_GIB=512`).

```bash
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
wait_p 0 2; wait_p 1 2
# then D, start_router 2, the ingress, the warm-up and the client with --concurrency 768
```

P load in the window: P0 / P1 at 0.92 / 0.83 of their measured prefill
capacity (61.2K / 59.9K new tokens/s per rank on full 16K-token steps), busy
97% / 99% of the time, 27 / 23 requests waiting on average. P, not D, limits
this point.

### c1280

**Result.** x = 135.0 tok/s/user (P90 ITL 7.408 ms), y = 524,189 tok/s/GPU (total 7,338,642 tok/s over 14 GPUs, record span 3,629.6 s; aiperf / 14 = 484,127). TTFT mean / P50 / P90 / P99 = 1,855 / 1,085 / 4,029 / 11,194 ms. ITL mean / P50 / P90 / P99 = 6.710 / 6.899 / 7.408 / 8.173 ms. 186,894 requests, 0 errors. aiperf window 2026-12-02 04:16:38 - 05:22:08 UTC (3,930 s including the cancel-drain). Compiles inside the window: 0 on every P and D. D batch per rank 43.2, D step 23.9 ms. Against the best earlier c1280 point (C below, 123.6 / 500,417): x +9.2%, y +4.8%, TTFT mean -29%.

**Layout.** 3P1D: P0 / P1 / P2 DEP2 on GPUs 0-1 / 2-3 / 4-5 of the P node
(Store NICs `rdma0,rdma1` / `rdma2,rdma3` / `rdma4,rdma5`; GPUs 6-7 idle), D
DEP8 on the D node, 14 GPUs. Store 2 TiB (`OWNER_GIB=512`).

```bash
start_p 0 2 1-2 rdma0,rdma1 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 1 2 3-4 rdma2,rdma3 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
start_p 2 2 5-6 rdma4,rdma5 32 $AITER_P_DEP2 AITER_MEGA_EP2_LARGE_TUNE=bnt0ep1
wait_p 0 2; wait_p 1 2; wait_p 2 2
# then D, start_router 3, the ingress, the warm-up and the client with --concurrency 1280
```

P load: 0.81-0.82 of measured capacity (58-60K new tokens/s per rank), busy
98-99%, 18-20 requests waiting on average; TTFT tails come from P queueing.
Known issue in this run: P1 and P2 logged Store `-800` errors for 24 minutes
(about 04:52-05:16 UTC); the client saw no
errors and no minute had a mean TTFT above 15 s, but the effect on TTFT and
y was not separated.

### c2048

**Result.** x = 83.7 tok/s/user (P90 ITL 11.948 ms), y = 644,264 tok/s/GPU (total 10,308,219 tok/s over 16 GPUs; aiperf / 16 = 595,073). TTFT mean / P50 / P90 / P99 = 1,753 / 1,239 / 2,822 / 13,147 ms. ITL mean / P50 / P90 / P99 = 10.913 / 11.275 / 11.948 / 13.572 ms. 269,014 requests, 0 errors. Window 2026-12-02 02:07:23 - 03:07:53 UTC (3,630 s). In the steady part (minutes 6-52): y 676.8K, D 113.3 requests per rank at 40.4 ms per step. Compiles inside the window: P0 44, P1 13 (GEMM shapes the pre-warm missed, all but one in the first minute), D 0. No Store `-800`, no transfer timeouts. Against the 11-29 three-P reference (61.9 / 456,024, 18 GPUs): x +35%, y +41% with two fewer GPUs.

**Layout.** 2P1D: P0 DEP4 (GPUs 0-3, Store NICs `rdma0`-`rdma3`) + P1 DEP4
(GPUs 4-7, `rdma4`-`rdma7`) on the P node, D DEP8 on the D node, 16 GPUs.
Store 2 TiB (`OWNER_GIB=512`).

```bash
start_p 0 4 1-4 rdma0,rdma1,rdma2,rdma3 64 $AITER_P_DEP4 AITER_MEGA_EP4_A4W4_T8985=1
start_p 1 4 5-8 rdma4,rdma5,rdma6,rdma7 64 $AITER_P_DEP4 AITER_MEGA_EP4_A4W4_T8985=1
wait_p 0 4; wait_p 1 4
# then D, start_router 2, the ingress, the warm-up and the client with --concurrency 2048
```

P load: on token count 0.71 of measured capacity (61K new tokens/s per rank),
but busy 98-99% of the time with requests waiting in 92-95% of samples: the
four DP ranks step together and the busiest rank sets the step, so 26% of
the token slots are lost to imbalance between ranks. D is at 113 requests per
rank of 128.

### Ladder caveats

- Forced acceptance 3.51 on every point, on P and D. It fixes the
  acceptance length so the workload is comparable, but it is not real
  acceptance, and the generated text is synthetic. For production, remove
  `--spec-decode-acceptance-length` on both P and D and report the measured
  acceptance and output quality. The latest stack also runs MegaMoE in A4W4
  (`ATOM_MEGA_MOE_QUANT=a4w4`), which changes numerics against the default
  A8W4; check accuracy before using it in production.
- The points use three different stacks (11-26, Mono branch, latest); each
  section names its stack. The latest stack and the Mono branch depend on
  open PRs and local changes listed in [Software stack](#software-stack) and
  [Latest stack](#latest-stack-c512-c2048).
- c512-c2048 used a dedicated Store host, which InferenceX submissions do
  not allow (see [Mooncake Store placement](#mooncake-store-placement));
  c256 ran its Store on the P node. c768 and c1280 carry the Store `-800`
  issue described in
  [Latest stack](#latest-stack-c512-c2048); their TTFT and y are
  conservative.
- The 11-26 low-concurrency points did not each run on a fresh stack. c16,
  c8, c2, the old c32 and then the old c1 (with D replaced) ran in that order
  on one P / Store stack; c4 ran on an earlier stack after a c1 window. All
  other points ran on freshly started stacks.
- Points ran on several MI355X node pairs of the same type.
- P selects its GPUs by UUID (`ROCR_VISIBLE_DEVICES`) at c1, c32, c64 and
  c256-c2048, with the local UUID patch everywhere except c1; the 11-26
  points used `HIP_VISIBLE_DEVICES`.

## Earlier multi-P measurements at c1280 and c2048 (superseded)

Superseded by [c1280](#c1280) and [c2048](#c2048) above; kept for what they
showed about mixed P instances and the D limit. They ran on the 11-26 tree
(or stack-next, below), so "the c768 commands" in this section are the 11-26
c768 commands (P DEP4 + D DEP8, 1 TiB Store), which are in the previous
revision of this recipe (ROCm/ATOM #3984), not the latest-stack c768 above.

Three runs at concurrency 1280, each with several P instances and one D DEP8.
They use the ladder's AgentX scenario, client command (with
`--concurrency 1280`), 3600 s duration, warm-up and seed, and the same x, y
and P90 E2E interactivity definitions; y divides by every GPU of the run, P
included. Each is a single run, not repeated, and none is on the chart.
Every run had 0 request errors and 0 empty responses.

| Point | Layout (GPUs) | Stack | x | y | P90 E2E interactivity (tok/s/user) | TTFT mean / P50 / P90 / P99 (ms) | ITL mean / P90 (ms) | Requests | D batch / rank | D step (ms) |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|
| c1280 A | 2P1D: P0 DEP4 (4) + P1 DEP4 (4) + D DEP8 (8), 16 GPUs | measured stack | 105.3 | 439,163 | 52.7 | 1,086 / 843 / 1,613 / 6,570 | 8.68 / 9.50 | 181,235 | 52.8 | 30.8 |
| c1280 B | 2P1D: P0 DEP4 (4) + P1 DEP2 (2) + D DEP8 (8), 14 GPUs | measured stack | 108.8 | 489,488 | 33.9 | 2,297 / 1,547 / 4,492 / 13,714 | 8.30 / 9.19 | 177,199 | 50.4 | 29.6 |
| c1280 C | as B, 14 GPUs | stack-next | 123.6 | 500,417 | 31.7 | 2,599 / 1,751 / 5,151 / 14,143 | 7.42 / 8.09 | 180,323 | 46.0 | 26.5 |

All columns are measured except D step, which is derived: ITL mean x 3.51
tokens per forward. y totals: 7,026,608 (A), 6,852,826 (B) and 7,005,842 (C)
tok/s.

| Point | Store (effective) | P load: new prefill tokens/s per rank / 46K (P0, P1) | Compiles inside the window |
|---|---|---|---|
| c1280 A | 1024 GiB (704 + 320 GiB owners) | 0.62, 0.61 | D 1 |
| c1280 B | **1728 GiB**: configured as A, but a third 704 GiB owner left over from an aborted start stayed attached through the window | 0.80, 0.89 | D 1 |
| c1280 C | 1024 GiB (704 + 320 GiB owners) | 0.83, 0.90 | 0 |

46K new tokens/s per rank is the per-rank prefill ceiling of a DEP4 P
instance used for this ratio; for the DEP2 instance it is only an
approximation.

Reference: public InferenceX data for B300 (Dynamo vLLM FP4, disaggregated,
c1280) uses P 3x DEP2 + D DEP8, 14 GPUs: x 175.4 / y 576.6K / P90 E2E
interactivity 66.8 / TTFT P50 751 ms, P90 1,988 ms. Against it, C reaches
x 70%, y 87% and E2E 47%; A reaches x 60%, y 76% and E2E 79% (with 16 GPUs).

What the points show:

- **A to B (P0 DEP4 + P1 DEP2 instead of 2x DEP4):** two fewer GPUs, y
  +11.5% and x +3.3%, but P becomes tight (P load 0.80 / 0.89), TTFT mean
  doubles and E2E falls from 52.7 to 33.9. Because P90 E2E interactivity
  includes TTFT, P headroom shows up directly in it. B also had a larger
  effective Store than A (see the Store table), which favours B.
- **B to C (stack-next):** D's step falls from 29.6 to 26.5 ms (-10.5%) and
  x rises 13.6%. y rises only 2.2% because P is tight, and TTFT is worse.
  C ran with the intended 1 TiB Store while B effectively had 1.69 TiB
  (C evicted 2.08M keys in the window against 0.22M in B), so the B-to-C
  comparison of TTFT, E2E and y is confounded; x and D step are not affected
  by the Store.
- **P instances should be identical.** The router balances P instances by
  their in-flight request count, not by their capacity. In B and C the two
  P instances held about the same number of in-flight requests (47-49 each),
  P0 (DEP4) received about 64% of the arrivals, and the DEP2 instance ran
  hotter per rank. Future layouts should use N identical DEP2 P instances,
  as the B300 reference does (c1280: 3x DEP2 + D DEP8), so that equal
  in-flight counts mean equal load per rank. The latest [c1280](#c1280)
  point does this (3x DEP2).
- **D is the remaining gap to B300 at c1280:** C's D step of 26.5 ms at 46
  rows per rank gives ITL P90 8.09 ms; B300's x of 175.4 corresponds to an
  ITL P90 of about 5.7 ms.

### Settings that differ from the 11-26 ladder

The c1280 servers use the 11-26 c768 commands with these differences;
everything not listed is as at c768 (including `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20`,
`ATOM_DP_IDLE_WHEN_BLOCKED=1`, `ATOM_PROMPT_IDS_B64=1`, `share_cache`, D
MegaMoE and 4 D API servers).

- **Layout.** All P instances of a run on one P node (in B and C, two of its
  eight GPUs idle), D DEP8 on a D node, Store owners on two further hosts.
  Each P instance has its own server, DP and handshake ports, selects its
  GPUs with `ROCR_VISIBLE_DEVICES` set to their GPU UUIDs (the two-file
  UUID patch described in [Latest stack](#latest-stack-c512-c2048), built on this tree), and uses its own NICs for Store traffic
  (`mooncake_store.rdma_devices`; in A, `rdma0,rdma1,rdma2,rdma3` for P0 and
  `rdma4,rdma5,rdma6,rdma7` for P1). D uses `HIP_VISIBLE_DEVICES=0,...,7`.
- **P EPLB (every P instance; D keeps EPLB off).**
  `--enable-eplb --eplb-config '{"load_window_size":128,"rebalance_interval":4096}'`
  and `ATOM_EPLB_MAX_REBALANCES=1`, no arm file. It needs the empty-window
  fix ([#3952](https://github.com/ROCm/ATOM/pull/3952), merged 2026-11-30;
  the runs used a cherry-pick of it). The first rebalance comes after 1024
  prefill steps per rank, so it lands on the client's real warm-up traffic,
  not on the synthetic gate and pre-warm requests: in every run each P
  instance rebalanced once about 5 minutes after the client started
  (balancedness about 0.60 on DEP4 and 0.75 on DEP2; the move took about
  1.3 s on DEP4 and 1.7 s on DEP2, no replicated experts), then kept that
  placement for the rest of the run, 10-22 minutes before the window.
- **`ATOM_PD_EARLY_HANDOFF=0`** on every P instance: the measured revision of
  #3773 did not retain in-flight prefill load for several P instances (see
  [PRs used and how to configure them](#prs-used-and-how-to-configure-them)).
- **`MC_TRANSFER_TIMEOUT=300`** on P and D.
- **D capture sizes.** A and B: the c768 fine table (54 sizes). C: 81 sizes,
  every size from 1 to 64, then every 4 to 128, plus 85:
  `--cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,68,72,76,80,84,85,88,92,96,100,104,108,112,116,120,124,128]'`.
  85 x 6 rows (5 speculative tokens + 1) = 510 is the largest graph that
  still fits MegaMoE's small-input capacity of 512.
- **Store.** 1024 GiB split across two owner hosts, 704 GiB and 320 GiB, each
  on NIC `rdma7`, neither on a P or D node; the master runs on the P node.
  A single 1 TiB owner failed to allocate (ENOMEM at 786 GiB on one host and
  330 GiB on another, both with a large page cache), hence the split. P, D,
  router and ingress were started first; the gate, pre-warm and a rail
  warm-up (every P rank to every D rank) ran only after both owners were
  ready.
- **Router.** One atomesh router with every P instance listed
  (`--prefill` once per P instance), `--prefill-policy cache_aware
  --decode-policy cache_aware`, built from atomesh main at the time of the
  runs (the ladder used an older, frozen build).

### Software stack of the c1280 points

- **Measured stack (A, B).** The ladder's image and ten aiter files. D runs
  the ladder's ATOM tree `de7d8ec1c`; P runs the same tree with the EPLB
  empty-window fix cherry-picked (`eplb.py`, `envs.py`; merged on main as
  #3952).
- **stack-next (C).** P and D both run `de7d8ec1c` + the EPLB empty-window
  fix (#3952, merged) + ATOM [#3741](https://github.com/ROCm/ATOM/pull/3741)
  (open, draft: the per-step DP sync packs and reads its rows in one call;
  host only, no setting). aiter: the ladder's files with the MegaMoE files
  taken from aiter [#8758](https://github.com/ROCm/aiter/pull/8758) +
  [#8759](https://github.com/ROCm/aiter/pull/8759) (EP8 small-input knobs,
  and the DSpark draft MoE on the small-input route), plus the new
  `mega_moe_v2.py`, and a bf16 GEMM tuning CSV with 11 extra rows for a DEP4
  head shape that this DEP8 D does not use; 12 files in all. #8758 and #8759
  were merged into the branch of aiter
  [#8633](https://github.com/ROCm/aiter/pull/8633), which was closed without
  being merged, so **none of these aiter changes is on aiter main, and #3741
  is not on ATOM main**. The D log confirms the draft MoE builds its
  small-input route (`small-input capacities (256, 512)`) and all 81 graphs.
  The gain of #8758 + #8759 cannot be separated from the capture table and
  #3741 in this run.

### c2048 limit reference (not a recommendation)

One c2048 run on stack-next with 3P1D: P0 DEP4 (4) + P1 DEP4 (4) on one node,
P2 DEP2 (2) on another, D DEP8 (8), 18 GPUs, early handoff off. It is
listed only to show where one D DEP8 stopped on that stack; with the large
MegaMoE route in graphs and #4064, D later ran about 40 ms per step at 113
rows per rank ([c2048](#c2048)).

| Point | Layout (GPUs) | x | y | P90 E2E interactivity (tok/s/user) | TTFT mean / P50 / P90 / P99 (ms) | ITL mean / P90 (ms) | Requests | D batch / rank | D step (ms) |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| c2048 (reference) | 3P1D: P DEP4 + P DEP4 + P DEP2 + D DEP8, 18 GPUs | 61.9 | 456,024 | 14.0 | 5,853 / 5,546 / 9,004 / 13,826 | 14.93 / 16.17 | 223,280 | 126.5 | 52.4 |

D is the bottleneck: 126.5 rows per rank and about 52 ms per step, while P
was nearly idle (0-12 waiting requests); more P would not help, a second D
would (not measured). The client was stopped during its post-processing, so
it wrote no aggregate result; the numbers are computed from its per-request
export with the same rules (3,629.9 s span, 0 errors). Public InferenceX
B300 c2048 (P 4x DEP2 + D DEP8, 16 GPUs) is x 120.5 / y 738.1K / P90 E2E
interactivity 49.8.

## Appendix: Single-node 1P1D (TTFT-optimized, AgentX C256)

This appendix describes a single-node prefill/decode (P/D) split for
DeepSeek-V4.1-Flash-1017 on 8x MI355X running the AgentX C256 workload. The
prefill instance (P) uses GPUs 0-3 and the decode instance (D) uses GPUs 4-7.
Both run TP4 with DP attention and EP4 (DEP4). The workload uses FP8 KV, an
FP4 index plane, DSpark with five speculative tokens, prefix caching, and a
Mooncake Store as the P-side KV offload tier.

Compared with the earlier single-node 1P1D configuration, the base of this recipe (E14a)
cuts mean TTFT from 3.74 s to 1.07-1.24 s (-67 to -71%). ITL improves from
6.91 to 6.37 ms, and output throughput rises from 6,644 to about 7,390 tok/s
(+11%).

The best configuration adds five opt-in settings on top of E14a:

- MegaMoE on D (`--moe-backend mega`).
- `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20` on P.
- `ATOM_PD_EARLY_HANDOFF=1` on P.
- `ATOM_DP_IDLE_WHEN_BLOCKED=1` on P.
- Denser decode cudagraph capture sizes on D.

With these on the slower host, mean TTFT is 0.916 s (P50 0.522 s), down from
1.198 s for E14a on that host. Outside the arrival burst the mean is 0.563 s.
ITL and throughput stay flat. See [Best configuration](#best-configuration)
and [Results](#results).

The commands change only configuration, but several of the settings depend on
upstream PRs that are still open (see [Dependencies](#dependencies)).

The comparison with a single 8-GPU DEP8 instance is mixed. A fair version of
that single instance also uses MegaMoE with 16K chunks and a warm JIT cache,
and runs on the same host. Against it, this P/D config is better on TTFT mean,
P50 and P90. The single instance is still slightly better on P99 TTFT, ITL and
output throughput per GPU. See [Results](#results).

The two- and three-node AgentX ladder (c1-c2048, 12-16 GPUs) is the main part
of this recipe; see [AgentX ladder](#agentx-ladder-c1-c2048-3600-s).

### What changed relative to the earlier 1P1D config

| # | Role | Change | Effect measured on AgentX C256 |
|---|---|---|---|
| 1 | P | `--moe-backend mega` (MegaMoE; needs ATOM #3187 and aiter #7788) | Mean P forward time per step fell from 761 to 463 ms, and mean TTFT fell 36%. With `standard` MoE, 87% of a P forward went to the EP dispatch kernel. |
| 2 | P | `--max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384` (was 32768) | 16K lands on MegaMoE's fused large-input route, which covers `mtpr` 8192 and 16384 only. At 32K, mega falls back to the staged route and gives no gain. |
| 3 | P | `--long-prefill-token-threshold 8192` | A long prompt takes at most 8K tokens per step and no longer blocks short prompts behind it. Time from P receiving a request to its first forward fell to 0.42-0.59 s, and P90 TTFT fell from 3.2 to 1.5 s. |
| 4 | P, D | `ATOM_ENABLE_PREFILL_DELAYER=0` | Combined with item 2 at 16K, TTFT fell from 3.74 to 2.84 s. |
| 5 | Store | Mooncake Store on the same host as P/D (optional) | About -2%, within noise. A remote Store works the same way. |
| 6 | D | `--moe-backend mega` (E19 = E14a + items 6 and 7) | ITL fell from 6.37 to 5.88 ms on Host A, and throughput rose to 7,572 tok/s. |
| 7 | P | `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20` (needs ATOM #3772) | The first forward waits up to 20 ms for a Store load already in flight, instead of recomputing the prefix. |
| 8 | P | `ATOM_PD_EARLY_HANDOFF=1` (needs ATOM #3773) | The measured revision answered at dispatch; merged #3773 preserves P's load guard until prefill ends, and #3976 moves the answer to the first positive prefill commit after source allocation. D then allocates and pulls KV while P computes. Time from P finish to first token fell from 0.309 to 0.136 s. Measured with a single P instance. On main the router keeps P charged until P's prefill ends, so several P instances are balanced by their in-flight prefills (covered by router tests, not measured here; see [Caveats](#caveats)). |
| 9 | P | `ATOM_DP_IDLE_WHEN_BLOCKED=1` (ATOM #3777, merged; on by default on a P/D prefill on main) | A DP rank whose only work is waiting on a Store lookup or load, or on a KV send, no longer forces the group into dummy forwards. Outside the arrival burst, P queueing fell from about 0.22 s to 0.083 s. Ignored while the prefill delayer is on. |
| 10 | D | `--cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64,96,128]'` | D runs batch 15-20 per rank at C256. The old 16→24 step padded those batches. In a same-host A/B, a step at batch 17 was 2.67 ms faster and at batch 19 2.49 ms faster. Batches 16 and 24 changed by ±0.15 ms. Startup time and cudagraph memory (1.53 GB) were unchanged. |

Several other changes were tried and are **not** part of this recipe. Each
gave no gain or traded one metric for another:

- P chunk 8K
- long-prefill threshold 12K
- a short-request bypass in the scheduler
- asynchronous Store unpack
- early-load tuning
- a 6:2 P:D GPU split, which MoRI's power-of-two rule blocks inside one node

### Dependencies

All measurements were taken on ATOM `cccc96a039c0936a0dfe2516245fea5e3305c346`
(an ancestor of current main) with the image's Mooncake and MoRI builds.
Base image: `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`.

**P only**, until these PRs are merged:

1. **ATOM [#3187](https://github.com/ROCm/ATOM/pull/3187)**: MegaMoE picks
   small, large or staged routes from the DP-group max rows. Apply only the
   PR's own commits (`457e7b8c3..c5bfc81c2`). Do not merge the branch, because
   that brings in unrelated main commits. The diff applies cleanly with `git
   apply` to both `cccc96a03` and current main.

   ```bash
   cd <ATOM_SRC>                       # checkout used by P
   git fetch origin pull/3187/head:pr3187
   git diff 457e7b8c3 c5bfc81c2 > /tmp/pr3187.diff
   git apply -3 /tmp/pr3187.diff
   ```

2. **aiter [#7788](https://github.com/ROCm/aiter/pull/7788)**, tested at
   `454435a63e2b773ee5e175114f0ea09575e95508`. This PR is required. Without
   it, aiter has no `fused_layout_supported`, `MegaMoEV2` does not accept
   `routed=`, and #3187 fails at startup. Later heads of the PR have not been
   tested with this recipe.

   ```bash
   # On the host: copy the image's aiter checkout, then move it to the tested commit.
   docker run --rm -v <WORK>:/o --entrypoint bash <ATOM_IMAGE> -c '
     cp -a /app/aiter-test /o/aiter-P && cd /o/aiter-P &&
     git config --global --add safe.directory "*" &&
     git fetch origin pull/7788/head:pr7788 && git checkout 454435a63'
   ```

   The copy keeps the image's prebuilt `.so` modules. Bind-mount `<WORK>/aiter-P`
   at `/app/aiter-test` in the P container. D keeps the image's aiter.

**Best configuration only.** Items 7-9 are environment variables added by
these ATOM PRs (they were off by default in the measured trees, so the
commands set them; see
[PRs used and how to configure them](#prs-used-and-how-to-configure-them)
for their current defaults):

3. **ATOM [#3772](https://github.com/ROCm/ATOM/pull/3772)** (merged):
   `ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS` as measured. Main replaces it with `ATOM_OFFLOAD_LOAD_EVENT_WAIT` (on by default) plus the
   wait itself, `ATOM_OFFLOAD_LOAD_WAIT_HOLD` (on by default).
4. **ATOM [#3773](https://github.com/ROCm/ATOM/pull/3773)** (merged):
   `ATOM_PD_EARLY_HANDOFF`. The follow-up
   [#3976](https://github.com/ROCm/ATOM/pull/3976) (merged 2026-12-02) defaults it to `1`
   on main and answers only when P commits the first positive prefill work after
   source allocation. Set `ATOM_PD_EARLY_HANDOFF=0` to opt out. It is negotiated per (P, D) pair: P offers it only
   with single-node DP and without router-chunked mode, the router asks for
   it only when D can take the chunked receive, and every other pair keeps
   the legacy relay.
5. **ATOM [#3777](https://github.com/ROCm/ATOM/pull/3777)** (merged):
   `ATOM_DP_IDLE_WHEN_BLOCKED`, which includes the `BLOCKED_IDLE_SLEEP_S`
   GIL yield. On main it is on by default on a P/D prefill.

With a variable unset, or its PR missing, that item falls back to the E14a
behaviour. **D with MegaMoE (item 6)** needs the same #3187 tree and aiter as
P.

When P starts, its log should contain a line like:
`MegaMoEV2 mtpr=16384 experts=384 topk=6: staged route (compact), small-input capacities (256, 512), large-input route`.
Note that #3187 refuses `mega` with `-tp > 1` unless `--enable-dp-attention`
is set.

**Accuracy.** P with mega and these PRs scored 95.5% (191/200) on GSM8K-200,
against 96.0% (192/200) for `standard`. The paired difference is -0.5 pp,
with a 95% CI of [-2.2, +1.2].

### Ports and topology

| Service | Host GPUs | Ports (all < 32768) |
|---|---|---|
| Mooncake master + metadata | - | 31961 RPC, 31962 HTTP metadata, 31963 metrics |
| Mooncake Store owner (256 GiB) | - | uses an RDMA NIC that P's requesters do not use |
| P (DEP4, producer) | 0-3 | 31500 HTTP, 31502 DP master, 31510+ DP base, 31520 handshake |
| D (DEP4, consumer) | 4-7 | 31600 HTTP, 31602 DP master, 31610+ DP base, 31620 handshake |
| atomesh router | - | 31530 HTTP, 31531 Prometheus |
| Encoding ingress (AgentX entry) | - | 31540 |

**Keep every listening and handshake port below 32768.** Linux hands out
ephemeral ports from 32768 to 60999. Mooncake's transfer engine opens random
local ports in that range. During the study, handshake ports in the 5xxxx
range collided with them five times, and each time a service failed or
stopped sending requests. Use disjoint port ranges for every instance on a
host.

### Common container settings

The settings below match what was measured. `MC_GID_INDEX`, the libibverbs and
provider mounts, and `MOONCAKE_DISABLE_HIP_DMABUF` depend on your NIC and
driver; adjust them to your fabric.

```bash
export HOST_IP=<HOST_IP>                 # address P, D, router and Store bind to
export MODEL_PATH=<MODEL_PATH>           # DeepSeek-V4.1-Flash-1017 checkpoint
export ATOM_IMAGE=<ATOM_IMAGE>
export WORK=<WORK>                       # persistent host dir (caches, logs)
mkdir -p $WORK/{cache-P,cache-D}/{atom,mori} $WORK/store

DOCKER_COMMON=(--network=host --ipc=host --ulimit memlock=-1 --ulimit nofile=65536:524288
  --cap-add=IPC_LOCK --security-opt seccomp=unconfined
  --device /dev/infiniband --device /dev/kfd --device /dev/dri
  --group-add video --group-add render
  -v /etc/libibverbs.d:/etc/libibverbs.d:ro
  -v $MODEL_PATH:$MODEL_PATH:ro)

ENV_COMMON=(-e ATOM_HOST_IP=$HOST_IP -e MORI_SHMEM_HEAP_SIZE=17179869184
  -e ATOM_MONO_ENABLE=1 -e ATOM_MOONCAKE_MATCHED_RAILS=auto
  -e ATOM_DSV41_MOE_FP8_ACTIVATIONS=0 -e ATOM_DSPARK_DISABLE_COMPILE=1
  -e ATOM_DISABLE_MMAP=true -e ATOM_USE_CUSTOM_ALL_GATHER=0
  -e ATOM_FRONTEND_PREFIX_HASH=1 -e ATOM_DP_SESSION_AFFINITY=0
  -e ATOM_ENABLE_PREFILL_DELAYER=0
  -e HSA_ENABLE_IPC_MODE_LEGACY=1 -e MOONCAKE_DISABLE_HIP_DMABUF=1
  -e MC_NUM_QP_PER_EP=1 -e MC_GID_INDEX=1 -e MC_LOG_LEVEL=INFO
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=0 -e PYTHONUNBUFFERED=1)
```

### 1. Mooncake Store (master + owner)

Start the Store before P. The owner must use an RDMA NIC that P's requesters
do not use. In the measured runs, P requesters used `rdma0-3` and the owner
used `rdma7`.

```bash
docker run -d --name store-master "${DOCKER_COMMON[@]}" -e MC_NUM_QP_PER_EP=1 \
  $ATOM_IMAGE mooncake_master --rpc_address=$HOST_IP --rpc_port=31961 \
  --enable_http_metadata_server=true --http_metadata_server_host=$HOST_IP \
  --http_metadata_server_port=31962 --metrics_port=31963

docker run -d --name store-owner "${DOCKER_COMMON[@]}" \
  -e MC_NUM_QP_PER_EP=1 -e MC_GID_INDEX=1 -e MC_MAX_MR_SIZE=1073741824 \
  -e MOONCAKE_DISABLE_HIP_DMABUF=1 -e GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
  $ATOM_IMAGE mooncake_client --master_server_address=$HOST_IP:31961 \
  --metadata_server=http://$HOST_IP:31962/metadata --protocol=rdma \
  --device_names=<OWNER_RDMA> --global_segment_size=256GB
```

In the measured runs, the owner was a small Python process instead of
`mooncake_client`. It called
`MooncakeDistributedStore.setup(...)` and then
`allocate_and_mount_segment(1 GiB, 'rdma', <OWNER_RDMA>)` 256 times, using
transparent huge pages and `MC_ENABLE_PARALLEL_REG_MR=0
MC_MAX_CONCURRENT_REG_MR=1`. Either form works if the total mounted capacity
is 256 GiB and a put/get round-trip succeeds before P starts. For the Store's
other deployment requirements, see the
[Mooncake Store notes](../atom/kv_transfer/offload/README.md#deployment-notes).

### 2. Prefill (P): GPUs 0-3, MegaMoE

P must use a source tree with #3187 applied and aiter #7788 mounted. Mount
persistent JIT, compile and MoRI caches so that warm-up survives restarts (see
[Warm-up](#5-warm-up-required-before-measuring)).

```bash
KV_P=$(cat <<EOF
{"kv_connector": "multi", "connectors": [
  {"kv_connector": "mooncake", "kv_role": "kv_producer", "proxy_ip": "$HOST_IP",
   "http_port": 31500, "handshake_port": 31520, "protocol": "rdma"},
  {"kv_connector": "mooncake_store", "kv_role": "offload", "kv_connector_extra_config": {
   "mooncake_store.master": "$HOST_IP:31961",
   "mooncake_store.metadata": "http://$HOST_IP:31962/metadata",
   "mooncake_store.protocol": "rdma", "mooncake_store.local_hostname": "$HOST_IP",
   "mooncake_store.rdma_devices": "rdma0,rdma1,rdma2,rdma3",
   "mooncake_store.owner_rdma_devices": "<OWNER_RDMA>",
   "mooncake_store.load_pool_mib": 1024, "mooncake_store.save_pool_mib": 1024}}]}
EOF
)

docker run -d --name atom-P "${DOCKER_COMMON[@]}" "${ENV_COMMON[@]}" \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e OFFLOAD_LOAD_WORKERS=1 \
  -v <ATOM_SRC_WITH_PR3187>:/app/ATOM \
  -v $WORK/aiter-P:/app/aiter-test \
  -v $WORK/cache-P/aiter-jit:/app/aiter-test/aiter/jit \
  -v $WORK/cache-P/atom:/root/.cache/atom \
  -v $WORK/cache-P/mori:/root/.mori \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL_PATH --trust-remote-code \
  -tp 4 --enable-dp-attention --enable-expert-parallel \
  --data-parallel-master-ip $HOST_IP --data-parallel-master-port 31502 \
  --data-parallel-base-port 31510 --server-port 31500 \
  --moe-backend mega --all2all-backend high-throughput --dp-load-balance share_cache \
  --kv_cache_dtype fp8 --index-cache-dtype fp4 \
  --gpu-memory-utilization 0.9 --max-num-seqs 128 \
  --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 \
  --long-prefill-token-threshold 8192 \
  --enable_prefix_caching --block-size 16 --state-checkpoint-interval-tokens 8192 \
  --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --kv-transfer-config "$KV_P" --disable-uvicorn-access-log \
  --spec-decode-acceptance-length 3.51
```

Seed `$WORK/cache-P/aiter-jit` once from the copied aiter checkout
(`cp -a $WORK/aiter-P/aiter/jit $WORK/cache-P/aiter-jit`). The `.so` files in
it match the image's.

### 3. Decode (D): GPUs 4-7

Start D only after P reports `/health` 200. The measured D used
`--moe-backend standard` with the image's aiter. `<ATOM_SRC_BASE>` is the
same base commit as P without #3187; D does not need the PR.

```bash
docker run -d --name atom-D "${DOCKER_COMMON[@]}" "${ENV_COMMON[@]}" \
  -e HIP_VISIBLE_DEVICES=4,5,6,7 \
  -v <ATOM_SRC_BASE>:/app/ATOM \
  -v $WORK/cache-D/aiter-jit:/app/aiter-test/aiter/jit \
  -v $WORK/cache-D/atom:/root/.cache/atom \
  $ATOM_IMAGE python3 -m atom.entrypoints.openai_server \
  --model $MODEL_PATH --trust-remote-code \
  -tp 4 --enable-dp-attention --enable-expert-parallel \
  --data-parallel-master-ip $HOST_IP --data-parallel-master-port 31602 \
  --data-parallel-base-port 31610 --server-port 31600 \
  --moe-backend standard --all2all-backend high-throughput --dp-load-balance least_requests \
  --kv_cache_dtype fp8 --index-cache-dtype fp4 \
  --gpu-memory-utilization 0.9 --max-num-seqs 128 \
  --max-num-batched-tokens 1024 --attn-prefill-chunk-size 32768 \
  --enable_prefix_caching --block-size 16 --state-checkpoint-interval-tokens 8192 \
  --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,4,8,16,24,32,48,64,96,128]' \
  --method dspark --num-speculative-tokens 5 --tool-call-parser dsml_v41 \
  --dspark-config '{"confidence_schedule":false}' \
  --kv-transfer-config "{\"kv_connector\": \"mooncake\", \"kv_role\": \"kv_consumer\", \"proxy_ip\": \"$HOST_IP\", \"http_port\": 31600, \"handshake_port\": 31620, \"protocol\": \"rdma\"}" \
  --disable-uvicorn-access-log --spec-decode-acceptance-length 3.51
```

Seed `$WORK/cache-D/aiter-jit` from the image (`docker run --rm -v
$WORK/cache-D:/c --entrypoint cp $ATOM_IMAGE -a /app/aiter-test/aiter/jit
/c/aiter-jit`).

**Optional: MegaMoE on D.** D can also run with `--moe-backend mega` (same
source tree and aiter as P). In a measurement on a second host, this cut ITL
by 4.5% and output throughput rose 1.2%, with TTFT unchanged. **The D-side
mega path has not been accuracy-validated.** Every load run used
`--spec-decode-acceptance-length 3.51`, which forces acceptance and replaces
the generated text with synthetic output, so a non-empty response does not
show that the content is correct. Before using mega on D, restart P and D
without `--spec-decode-acceptance-length` and run GSM8K through the router.

#### Best configuration

This is E14a above plus items 6-10 of the table. Every addition is a flag or
environment variable. Items 7-9 need the open PRs listed under
[Dependencies](#dependencies).

**P**: add three environment variables to the P command in section 2. Keep
`ATOM_ENABLE_PREFILL_DELAYER=0`: `ATOM_DP_IDLE_WHEN_BLOCKED` is ignored while
the delayer is on.

```bash
  -e ATOM_OFFLOAD_PRESTART_LOAD_WAIT_MS=20 \
  -e ATOM_PD_EARLY_HANDOFF=1 \
  -e ATOM_DP_IDLE_WHEN_BLOCKED=1 \
```

**D**: mount the same #3187 source tree and aiter as P, and change two flags
in the D command above.

```bash
  --moe-backend mega \
  --cudagraph-capture-sizes '[1,2,4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,44,48,64,96,128]' \
```

`ATOM_PD_EARLY_HANDOFF` was measured with one P instance. In the measured
revision, P's answer at dispatch also ended the router's load charge for P,
so with several P instances atomesh's least-loaded choice no longer saw each
P's queue depth. Merged #3773 keeps P's load, prefill tokens
included, until P reports the prefill's end (line 2 of its answer), so the
choice between several P instances sees the prefills still running. Router
tests cover this; no multi-P run with early handoff on has been made with
this recipe. On main (#3773 plus #3976, merged 2026-12-02) it is on by default,
answering only at the first positive prefill commit
after source allocation. The frozen measurements retain their original settings. `ATOM_PD_EARLY_HANDOFF=0`
on P turns it off.

### 4. Router and encoding ingress

```bash
atomesh launch --host $HOST_IP --port 31530 --prometheus-port 31531 \
  --pd-disaggregation --prefill-policy cache_aware --decode-policy cache_aware \
  --cache-threshold 1.0 --balance-abs-threshold 0 --balance-rel-threshold 1.0 \
  --atom-pd-rank-mapping-policy none --backend atom --model-path $MODEL_PATH \
  --disable-circuit-breaker --request-timeout-secs 1800 \
  --prepare-queue-timeout-ms 1200000 --prepare-timeout-ms 1800000 \
  --prepare-workers 4 --prepare-queue-capacity 16384 \
  --health-check-timeout-secs 30 --queue-size 16384 \
  --prefill http://$HOST_IP:31500 --decode http://$HOST_IP:31600
```

As in the [4P4D shared-Store recipe (4x P EP2 + 4x D TP4, 24 GPUs)](DeepSeek-V4.1-6P16D-C1228-Share-Cache.md#router-and-encoding-ingress),
the measured AgentX runs sent chat requests through an encoding ingress in
front of atomesh. The ingress applies the exact V4.1 tokenizer and chat
encoding, preserves streaming, tool payloads, request IDs and cancellation,
and forwards token IDs. Its measured settings were 4 processes, 16 workers,
8192 queued requests, 8192 connections, 2048 keep-alive connections, a 600 s
keep-alive timeout and a 7200 s request timeout. That ingress is not shipped
with ATOM. If you substitute your own, validate that its encoding is
equivalent.

### 5. Warm-up (required before measuring)

**A cold FlyDSL AOT / aiter-JIT cache makes TTFT more than 30% worse.** The
MegaMoE kernels for each new shape compile at runtime, and each compile stalls
the DP4 forward for 3-10 s. In one cold run, 122 compiles inside the
measurement window raised mean TTFT from 1.198 to 1.616 s and P99 from 8.9 to
14.3 s.

1. Mount persistent cache dirs for P and D, as in the commands above.
2. Bring up Store → P → D → router → ingress, and wait for `/health` 200 on
   each.
3. Send a smoke test: 16 serial chat requests through the ingress (about 3K
   tokens each, `max_tokens` 8). Then warm every P→D rank pair directly. For
   each P rank `p` in 0..3 and D rank `d` in 0..3, post to P with
   `"data_parallel_rank": p, "max_tokens": 1,
   "kv_transfer_params": {"do_remote_decode": true}`. Then post the returned
   `kv_transfer_params` to D with `do_remote_prefill: true`,
   `remote_dp_size: 4` and `"data_parallel_rank": d`, and check that 8 tokens
   come back.
4. Run a warm-up load: the same AgentX command for at least 5 minutes of
   steady state. Repeat it until new compiles stop appearing in the P and D
   logs:
   `docker logs atom-P 2>&1 | grep -c '\[FlyDSL AOT\] built'`.
5. For a clean measurement, restart Store, P and D, keeping the cache dirs.
   Repeat step 3, then run the formal load. Check that the compile count
   inside the window is 0.

### 6. AgentX benchmark (C256, 900 s)

```bash
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true
export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
export AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
aiperf profile --scenario inferencex-agentx-mvp --url http://$HOST_IP:31540 \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model $MODEL_PATH --tokenizer $MODEL_PATH --tokenizer-trust-remote-code \
  --concurrency 256 --benchmark-duration 900 \
  --extra-inputs '{"temperature":1,"ignore_eos":true}' \
  --stats-interval 30 --random-seed 42 --failed-request-threshold 0.1 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 1 --trace-idle-gap-cap-seconds 300 \
  --agentic-warmup-grace-period 1800 --use-server-token-count --no-gpu-telemetry \
  --num-dataset-entries 393 --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir <OUTPUT_DIR> --no-server-metrics
```

### Results

Setup: AgentX C256, 900 s, 8x MI355X, FP8 KV, FP4 index, DSpark 5 with
forced acceptance 3.51, and a warm JIT cache unless noted. Every run had 0
request errors except one transient ingress 502 in a single-instance run. TTFT
is in seconds and ITL is the mean in ms. Throughput is aiperf output tok/s.

**Host A** (same host for every row):

| Config | GPUs | TTFT mean | P50 | P90 | P99 | ITL | tok/s | tok/s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier 1P1D, P DEP4 + D DEP4 (standard MoE, chunk 32K, delayer on) | 8 | 3.742 | 2.941 | 6.151 | 18.80 | 6.91 | 6,644 | 830 |
| Single DEP8, standard MoE | 8 | 1.875 | 1.347 | 3.021 | 10.68 | 7.81 | 7,067 | 883 |
| Single DEP8, mega, chunk 16K | 8 | 1.268 | 0.927 | 1.963 | **8.03** | **5.97** | **7,618** | **952** |
| **E14a (items 1-5), run 1** | 8 | 1.072 | 0.818 | 1.476 | **7.44** | 6.37 | 7,393 | 924 |
| **E14a (items 1-5), run 2** | 8 | 1.243 | 0.812 | 1.478 | 11.87 | 6.36 | 7,342 | 918 |
| E14a + persistent D JIT cache | 8 | 1.199 | 0.815 | 1.419 | 14.23 | 6.26 | 7,385 | 923 |
| **E19 = E14a + D mega (6) + prestart wait (7)** | 8 | **1.037** | **0.653** | **1.370** | 12.35 | **5.88** | 7,572 | 947 |

**Host B** (a slower host; same-host pair, both with a warm cache):

| Config | GPUs | TTFT mean | P50 | P90 | P99 | ITL | tok/s | tok/s/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single DEP8, mega, chunk 16K | 8 | 1.454 | 1.103 | 2.318 | **7.61** | **7.32** | **7,106** | **888** |
| **E14a (items 1-5)** | 8 | 1.198 | 0.874 | 1.575 | 8.87 | 8.28 | 6,816 | 852 |
| E14a + mega on D | 8 | 1.244 | 0.899 | 1.585 | 9.78 | 7.91 | 6,896 | 862 |
| **Full stack = E19 + early handoff (8) + idle when blocked (9)** | 8 | **0.916** | **0.522** | **1.118** | 12.02 | 8.01 | 6,941 | 868 |

The full-stack and E19 runs used the earlier decode capture sizes; item 10 was
measured separately (see the table at the top). The Host A and Host B rows
cannot be compared with each other.

**Outside the arrival burst.** These are the same runs with the requests that
arrived 280-420 s into the window removed. That window holds the burst
described below.

| Config (host) | TTFT mean | P50 | P90 | P99 |
|---|---:|---:|---:|---:|
| E14a (Host A, a separate run) | 0.828 | 0.782 | 1.265 | 2.04 |
| E19 (Host A) | 0.704 | 0.617 | 1.094 | 1.99 |
| E14a + early handoff only (Host A) | 0.695 | 0.652 | 1.075 | 1.81 |
| **Full stack (Host B)** | **0.563** | **0.496** | **0.877** | **1.72** |

In the full stack, each setting has a measurable effect:

- **Early handoff (8):** time from P finish to first token was 0.18 s on
  Host B. In a same-host A/B on Host A it fell from 0.309 s to 0.136 s.
- **Idle when blocked (9):** P queueing outside the burst fell from about
  0.22 s to 0.083 s.
- ITL and throughput matched Host B's own baselines: 8.01 ms against
  7.91-8.28 ms.

The same campaign also measured a single 4-GPU DEP4 instance (standard MoE)
at C256 as a reference. It reached 2.277 / 1.476 / 3.448 / 22.94 s TTFT,
16.64 ms ITL and 5,485 tok/s (1,371 tok/s/GPU). That instance carries twice
the load per GPU, so its higher per-GPU throughput comes with 2.6x the ITL.
It is not an iso-latency comparison.

What the tables show:

- **TTFT.** Against the same-host fair single DEP8 instance, P/D is better on
  mean (-2% to -15% on Host A across two runs, -18% on Host B), P50 (-12% /
  -21%) and P90 (-25% / -32%). Prompts with more than 32K uncached tokens gain the most: 3.3-3.5 s
  versus 7.4-8.1 s.
- **P99 TTFT.** Across runs, P/D's P99 ranges from 7.4 to 14.2 s, against
  7.6-8.0 s for the single instance. The slow short requests almost all
  arrive in the 30 s after +300 s into the window. AgentX's
  `--trace-idle-gap-cap-seconds 300` makes many sessions resume at once, and
  a 4-GPU P absorbs that burst less well than 8 GPUs doing prefill. D and the
  KV transfer were not the bottleneck.
- **ITL and per-GPU throughput.** The single instance is slightly better:
  ITL is 6% better on Host A and 12% better on Host B, and tok/s per GPU is
  3-4% higher. D's 4 GPUs run batch 15-18 per rank, against 7-8 per rank for
  the single instance. Running mega on D closes about 40% of the ITL gap.
- **Very long prompts** (>256K uncached tokens) take 21-25 s on P/D, against
  about 38 s on the single instance. That time is mostly P computing chunk
  after chunk, because MegaMoE handles at most 16K tokens per forward.

### Caveats

- ATOM #3187 and aiter #7788 were open when this was measured; both have
  since been merged. The commits listed above are the ones measured; the
  merged versions have not been measured with this appendix. The best
  configuration also used earlier revisions of ATOM #3772, #3773 and #3777
  (all now merged); their defaults have changed since, see
  [PRs used and how to configure them](#prs-used-and-how-to-configure-them).
- **P99 TTFT is bound by the arrival burst.** P99 is 12.0-12.4 s with or
  without items 6-9, because the burst about 300 s into the window queues
  every request behind a 4-GPU P. Items 6-10 improve the mean, P50, P90 and
  the non-burst tail, but not this.
- **Early handoff (8) was measured with a single P instance.** In the measured
  revision, the router stopped seeing P load once P answered early, so
  several P instances were not balanced; merged #3773 keeps P
  charged until its prefill ends, see
  [Best configuration](#best-configuration). Under a burst, D also reserves
  pages for requests still queued on P. In the A/B, D's mean waiting
  requests rose from 1.1 to 7.5, with no preemption and no errors.
- **The full stack was measured once, on Host B only.** A same-host E19 run
  on Host B was not made, so the gain of items 8 and 9 over E19 is a
  cross-host estimate.
- **MegaMoE on D (6) is not accuracy-validated.** See the note in section 3.
- Every throughput run used `--spec-decode-acceptance-length 3.51`. This fixes
  the acceptance length so the workload is comparable, but it is not real
  acceptance. For production, remove the flag on both P and D, then report
  the measured acceptance and output quality.
- The P trees that were measured also carried two experimental patches that
  are off by default and were disabled in these runs
  (`OFFLOAD_ASYNC_UNPACK=0`, `ATOM_PREFILL_SHORT_BYPASS_TOKENS=0`). They are
  not needed and are not part of this recipe.
- Hosts differ. The same configuration ran about 12% slower on Host B than
  on Host A, so compare only runs from the same host.
- P:D GPU splits other than 4:4 inside one node are limited. MoRI's EP needs a
  power-of-two GPU count per instance, and atomesh has neither weighted
  routing nor P-instance affinity. A 6:2 GPU split, 2P1D (P DEP4 + P DEP2 +
  D DEP2, 8 GPUs), was measured and lost: ITL rose to 12 ms and TTFT to 2.9 s.

### Early handoff C1024 functional lifecycle validation (2026-12-01)

**PASS_WITH_NOTES**, independently audited. Tested production code:
`ba3c7f0bda5987e6a9705b9a67d22f32e8699aa6`. This is a functional load/lifecycle
check, not a new AgentX/SA performance point, an A/B comparison or output-quality
validation. The historical measurements above remain unchanged.

- Cold-started one P DEP2 and one D DEP4 on six MI355X GPUs, with a fresh
  128 GiB Mooncake Store, FP8 KV, FP4 index and DSpark 5 using real rejection
  sampling (no fixed acceptance length). Four separate warmup requests passed.
  C1024 used fixed seed 42 and mixed real-code 2K/16K/30K inputs; workload SHA256
  `5131ce91102118d24520597af5c6b18d04b34dfb6e16b6c38bd49036f10f931a`.
- The 900-second admission window admitted **66,075** normal requests
  (899.988815 s admission span). All eventually completed HTTP 200 with actual
  text and completion markers after natural client drain: **0 failures, empty
  responses or unexpected cancellations**. This does not mean all completed
  before the 900-second cutoff. Maximum normal E2E was 153.364 s; GPU residence
  beyond the 301-second queue boundary was not exercised. That boundary is
  covered separately by the real CPU Scheduler/Store refusal regression.
- P's two owners simultaneously reached **128/128 actual state slots** in
  repeated samples, with real queued requests (693 at the observed boundary).
  All six P/D owner samples remained fresh and the metrics error counter stayed
  zero. Store completed 1,664 batch puts / 52,247 items, with failure counters zero.
- **32 deliberate cold >30K nonce disconnects** were checked separately:
  16 before output and 16 after output, all expected. Before-output alone does
  not prove cancellation while still queued on P. Sixteen P resources initially
  remained pinned after cancellation. Within **65.59 s**, three successive fresh,
  advancing per-owner samples showed actual state/transfer slots, queues,
  deferred frees, sources, pins, claims and orphan loads all zero. The cleanup
  delay's per-request cause has not been established; cleanup was not immediate.
- P/D worker logs had no ERROR/Traceback or actual timeout; workers remained
  alive after drain. **Router logs contained 103 P HTTP send ERRORs**, one for
  each of 103 different measured requests; every one ultimately completed
  HTTP 200 with text and its completion marker through internal recovery.
  They are not caused by early handoff: the same workload on the same commit
  with `ATOM_PD_EARLY_HANDOFF=0` had 53 errors from the same call site, also all
  recovered. The cause is a keep-alive mismatch. The API server's uvicorn closes
  idle connections after 5 s (its default `--timeout-keep-alive`), while the
  router's connection pool keeps them 50 s (`pool_idle_timeout` in
  `atom/mesh/src/app_context.rs`). A request sent on a connection the server has
  just closed fails on its first write, and the router's RetryExecutor resends
  it on a fresh connection.
- Rerun on `ea33b12de5` with the flag at `1` and `--timeout-keep-alive 75` on P
  and D (longer than the router's 50 s), same topology and workload: **0 router
  P send errors** and 0 failed, empty or unexpected-cancel responses over 72,108
  measured requests; 32/32 deliberate cancels behaved as expected and the
  server drained. All rails were initialized before measurement; see the
  #4044 dependency above for the cold-rail case.
- Tracked production sources were verified unchanged before/after the run;
  the deployment mount was writable, not an immutable/read-only mount. Models
  and Store were stopped after validation.
