# Kimi-K3 1P1D on MI455X (gfx1250): P = PP8 × TP1, D = DP8 EP8 or DP16 EP16

> [!NOTE]
> **12-11: the wide D, DP16 EP16 on four trays (24 GPUs).** P is unchanged (PP8 on two trays). D is DP16 EP16 +
> MegaMoE S1F over four trays: `D_DP=16 D_MBT=2048 D_GMU=0.86`, with P on FlyDSL prefill attention. See
> [Launch](#launch) and [Per-point settings](#the-wide-d-dp16-ep16-24-gpus).
> - **Trays:** C-rack vPOD 10. P on CT2 + CT3; D on CT7 / CT10 / CT4 / CT6.
> - **Code:**
>   - image `rocm/fw-bringup:gfx1250-atom-k3-20261203`;
>   - ATOM `k3-455-dev` @ `b8c1d8886` plus the MoRIIO fabric transfer-slot fix of this recipe's commit. The fix matters
>     only where P stages through transfer slots: c1024.
>   - aiter `k3-455-dev` @ `84d82c1d0`;
>   - `module_mla_*` and `module_deepgemm_opus` were rebuilt ([Software](#software));
>   - c64 (12-12) also ran ROCm/ATOM#4452 (D sends its push asks as soon as their step's forwards are done) and a router
>     built from this ATOM's `atom/mesh` with `--atom-pd-concurrent` ([Router](#router)).
> - **Method:** MLPerf Endpoints `4b385eb`, iteration budgets (c1024 6×613, c192 2×613, c96 / c32 1×613), false mode,
>   with the client stopped once every window turn is done.
> - **VR** is NVIDIA's Vera Rubin NVL72 (TRT-LLM + Dynamo) provisional submission of 11-22 (published 11-23 on
>   results.mlcommons.org, 32 GPUs). Its official 11-04 submission (endpoints_results `2026-11-C0`, 32 / 48 GPUs) is
>   slower: c1024 27.10 / 727, c192 66.57 / 207, c96 76.56 / 174.
>
> | point | run | interactivity | tok/s/GPU (24 GPUs) | TPOT p50 / p90 | TTFT p50 / p90 | window | VR 11-23: interactivity / tok/s/GPU (32 GPUs) |
> |---|---|---|---|---|---|---|---|
> | c1024 | `CT-D16-c1024c` | 33.2 | 1,034 | 14.6 / 18.8 ms | 6.05 / 8.74 s | 943 s (6×613) | **51.12 / 1,318** |
> | c192 | `CT-D16b-flydsl` (W2) | **92.33** | **501** | 8.91 / 11.09 ms | 0.76 / 1.13 s | 1,179 s (2×613) | 73.57 / 338 |
> | c112 | `CT-D16r-c112` | **111.7** | **311** | 7.58 / 9.27 ms | 0.55 / 0.81 s | 915 s (1×613) | 101.81 / 258 |
> | c96 | `CT-D16p-c96` | 114.4 | **296** | 7.41 / 9.06 ms | 0.55 / 0.79 s | 1,023 s (1×613) | no c96; ~113 / ~233 between c64 and c112 |
> | c64 | `CT-D16t-c64` (k=6, #4452 + rebuilt router) | 125.3 | **219** | 6.49 / 8.4 ms | 0.49 / 0.73 s | 1,498 s (1×613) | **135.78** / 182 |
> | c32 | `CT-D16s-c32` (k=6) | 140.5 | **124** | 5.81 / 7.5 ms | 0.44 / 0.66 s | 2,964 s (1×613) | **195.96** / 118 |
>
> - Every run: 0 failed turns, GSM8K 0.9636-0.9666, multi-turn check 8/8.
> - **Against VR:**
>   - VR's windows are official-length (≥ 2,400 s); ours are iteration windows, whose contexts are shorter.
>   - Ahead at c192 and c112; level at c96; behind at c1024 (P is the bound with 8 prefill GPUs, against VR's 16)
>     and on c64 / c32's interactivity.
>   - **c64:** our decode time per turn is about VR's (3.16 s for 464 tokens); the gap is TTFT, 0.545 s mean
>     against VR's ~0.3 s.
>     - P prefills a typical turn (128 new tokens p50) through 8 stages at ~10 ms each, its weights read once a stage:
>       ~100 ms before any queueing (P's own TTFT: 222 ms mean at c64).
>     - The PD path (router, hand-off, D's first step) adds ~90 ms at idle.
>     - VR's low-concurrency points prefill on TP8.
>   - **c32:** VR decodes ~30% faster at 1-2 requests a D rank (2.26 against 2.94 s a turn), and its TTFT is 0.29 s
>     lower. Even at zero TTFT ours would be ~162.
> - **Against DP8 on the same rack** (R1b, 16 GPUs, c192): 65.17 / 571. The wide D gives up 12% of tok/s/GPU for +42%
>   interactivity.
> - **c192 at DSpark k=5** gave 91.7 / 503, the same as k=4.
> - **What bounds each point** (#578):
>   - P bounds TTFT at c192 and c1024: its stages run at 95-100%.
>   - Sticky sessions put 1.48× the mean in-flight context on the busiest rank (p50, c192).
>   - At low concurrency D's step is mostly fixed cost: 20-24 ms at c96 with 2-4 requests a rank, against 22-30 ms at
>     c192 with ~8. Glue kernels and gaps alone are ≈ 5 ms a step (#954).
>   - At c64 (12-12 trace of dp0): 21.1 ms a step, 18.7 ms at no request a rank and 19.7 ms at four. MoE is 9.4 ms of
>     it (stage 1, GEMM2, plan with the cross-rank wait, combine): latency across 16 ranks on 4 trays.
>
> **12-10: c192 decode work on `k3-455-dev`** (this recipe's code + ROCm/aiter#9556). New c192 defaults in the script:
> - **Decode fusions** (`K3_DECODE_FUSIONS`, default 1 at c192). AttnRes writes the attention input's FP8 + E8M0 scales
>   itself; KDA's gated output norm and o_proj's quant run in the epilogue of the fused conv + ReplaySSM verify kernel;
>   MLA's `fused_qkv_a_proj` and `g_proj` run as one FP8 GEMM; MegaMoE S1F takes its Kimi-K3 decode dispatch table.
> - **K2-DP covers 81-128-row steps in one weight pass** (`D_MONO_DP`): one 96-, 112- or 128-row group instead of two
>   64-row passes, with half-width TDM slabs where a group needs them to fit LDS.
> - **aiter:** the MLA v1_2 planner cuts the packed qlen-5 verify into 4 + 1 rows with one reduce tile a row, and the
>   reduce runs 20 workgroups a CU. FP8 rows for the decode step's M 96 / 112 buckets, BF16 rows for the DSpark draft's
>   GEMMs and the LM head at M 65-128, and TDM HGEMM tiles that end past M store whole vectors.
> - **After installing the aiter change, rebuild the MLA JIT modules:** the planner and reduce sources changed. See
>   [Software](#software).
>
> Estimated from single-GPU kernel timings and the 12-06 D trace: -1.6..-2.4 ms on D's ~45 ms step, +3.6..+5.3%.
>
> Checked end to end on 16 MI455X of another rack (G13): a full 2x613 c192 window, 30,504 turns, 0 failed;
> GSM8K 0.9697; DSpark acceptance 0.443 (64-way probe).
> - Interactivity there was 62.99. That rack is slower than E17: its D GPUs sustain 116 vs 124 TFLOP/s on average at
>   the power cap (BF16 GEMM, `gpu_sustain.py`; slowest 107 vs 116), and D's TPOT was 6.6% higher while TTFT was lower.
> - A same-rack A/B against the 12-06 code is still to run.
>
> **12-06 (E17-05..08), c192: interactivity 66.77, 585 tok/s/GPU** (full 2x613 window, MLPerf Endpoints v1.0 method,
> 30,626 turns, 0 failed; TPOT p50 / p90 13.1 / 16.3 ms, TTFT p50 / p90 0.70 / 1.03 s). It is compliant: the
> approved RadixArk draft, with no draft window. These are now the script's c192 defaults:
> - **RadixArk draft at k=4** (`DSPARK_DRAFT`, `DSPARK_K`). Leave `AITER_MLA_PS1_PACK_ROWS` unset: the target MLA
>   then row-packs the k=4 verify (qlen 5), -2..-13% at 96K-192K.
> - **P's `--max-num-batched-tokens` 4096** (`P_MBT`), down from 16384.
> - **D's partial mono** (`D_MONO_DP`, LLM-Booster #879).
> - **P on prefill token graphs** (`P_GRAPH`, LLM-Booster #856). This needs aiter with ROCm/aiter#9330.
>
> The progression on the 12-03 stack, each a full window:
>
> | step | interactivity | tok/s/GPU |
> |---|---|---|
> | RadixArk, k=7 | 50.46 | 459 |
> | k=6 / k=5 | 53.36 / 56.70 | 475 / 515 |
> | k=4 + MLA row packing | 59.90 | 522 |
> | P_MBT 8192 | 60.69 | 535 |
> | D_MONO_DP=1 | 61.50 | 547 |
> | D on the fastest GPUs (see [Host preparation](#host-preparation-all-four-trays)) | 63.87 | 569 |
> | P_MBT 4096 | 64.68 | 562 |
> | P prefill token graphs | 66.77 | 585 |
>
> For reference, 12-02's R11d (Inferact + 96K window on the 11-26 stack, not compliant) gave 58.5 / 530.
>
> Code:
> - Image `rocm/fw-bringup:gfx1250-atom-k3-20261203`, ID `2bf2650ce299`. Compare image IDs across the trays: one tray
>   once held an older build under the same tag.
> - ATOM `k3-455-dev` with this recipe.
> - aiter `k3-455-dev` (`9a4efc793`) + ROCm/aiter#9330.
>
> **12-01: run as a 1P1D on four Helios trays (e15-05 / 06 / 07 / 09).**
> - Image `rocm/fw-bringup:gfx1250-atom-k3-20261126`. Code: ATOM / aiter `k3-455-dev`; the PRs listed under
>   [Software](#software) have since landed there. The runs used the branches `zejun/k3-455-dev` of both repos, which
>   held the same code.
> - **P's FP8 prefill attention is ASM in this version** (`P_PREFILL_ATTN=asm`, the default below). The FlyDSL path is
>   faster, but on `k3-455-dev` as of 12-01 a prefill that hits a cached prefix comes out wrong (LLM-Booster #273). The
>   agentic benchmark hits one on almost every turn, so DSpark acceptance fell to 5% and c1024 to 521 tok/s/GPU.
> - Bring the four trays up together: one power-cycle batch, `amdgpu` loaded on all four at the same moment, and loaded
>   only once per boot ([Host preparation](#host-preparation-all-four-trays)). The runs that broke that rule took trays
>   down with fatal errors.
>
> **12-02 (E17-05..08), c192:**
> - R11b (full 2x613 window) gave interactivity 52.6 and 443 tok/s/GPU (12-01's R5b: 48.2 / 424).
> - Two c192 defaults were added after it: `P_TRANSFER_SLOTS=0` (#883; D's KV wait 0.43 -> 0.16 s) and a 96K
>   DSpark draft window (#878).
> - **With both, the full 2x613 window (R11d): interactivity 58.5 and 530 tok/s/GPU** (+11.2% / +19.6% vs R11b).
>   - TTFT p50 1.30 -> 1.02 s; TPOT p90 23.5 -> 19.4 ms; D's KV wait p50 ~430 -> ~171 ms.
>   - Draft acceptance past 128K 0.05-0.19 -> 0.33-0.41; late-window D ITL 20.3 -> 14.0 ms.
>   - Compare full windows only: a 1x613 run covers only the early window and overstates c192.
> - Code: ATOM `zejun/k3-455-dev-1201` @ `1785cd1` (this recipe's code plus an inert IOD hook).
> - aiter `zejun/k3-455-dev-1201-heads-mla` @ `e5ea5d2af`: `k3-455-dev` 82eec1930 + ROCm/aiter#7345 (megakernel,
>   off) + #8880 + LM / DSpark draft head BF16 tuning rows + an empty-row GEMM fix + q7/q8 MLA objects (off:
>   `AITER_MLA_PS1_PACK_ROWS=0`). None of these is on aiter `k3-455-dev` yet.
> - P ran `ATOM_MORIIO_WRITE_THREAD=1`, now the c192 default (`P_WRITE_THREAD`).
>
> **12-01 (E17-05..08): first numbers with the MLPerf Endpoints v1.0 method** ([What it reproduces](#what-it-reproduces)).
> Three settings, all already in `k3-455-dev`, are now in the script:
> - P: `"state_transfer_slots": 128` (#632). A finished prefill parks its KDA state in a transfer slot, so P's 256 live
>   slots no longer fill with requests waiting for D.
> - D: `--api-server-count 4` on D0, which takes the load off D's single front-end process.
> - D: `--gpu-memory-utilization 0.93`, and `--max-num-seqs 80` at c1024, so D does not run out of KV and preempt
>   (LLM-Booster #864).

## What it reproduces

16 MI455X GPUs on four Helios trays. Prefill (P) is one Kimi-K3 instance pipelined over 8 GPUs, PP8 × TP1, on two trays.
Decode (D) is one instance with DP attention and expert-parallel MoE over 8 GPUs, DP8 EP8 + MegaMoE, on the two other
trays. The MoRIIO connector writes KV and KDA state from P to D over the UALink fabric (`moriio_backend: fabric`, write
mode). The router is atomesh in PD mode.

**The wide D (12-11):** the same P, and D as DP16 EP16 over 16 GPUs on four trays (`D_DP=16`): 24 GPUs on six trays,
all in one vPOD.

Measured results, **MLPerf Endpoints v1.0 method** (12-01, E17-05..08). See [Benchmark](#benchmark-mlperf-endpoints-agentic).
- Iteration budgets: c1024 6×613, c192 2×613.
- tok/s/GPU = `system_tps` / 16. kW is the measured GPU package power, not provisioned power.
- Code (all four trays alike):
  - ATOM `6d7b14c2a`, on `k3-455-dev`. R9c also had `lossless_block_verify` on the K3 draft through a local env gate;
    it is now on `k3-455-dev` as a class flag (#4046).
  - aiter `17ee18a80`, on `k3-455-dev`, with ROCm/aiter#8778 @ `ea7a5d83` cherry-picked on top: the local commit
    `d03870f19`, which is not on GitHub. `k3-455-dev` has since gained ROCm/aiter#8978 (a later revision of the same
    TP1 a8w8 GEMM work, with c997's GEMM and exact-M tuning) and #8993 (FlyDSL FP8 prefill FMHA, not on the ASM path).
    These numbers were not rerun on it.
  - ASM prefill.
- DSpark k=4 at c1024. At c192: k=6 in R5b, then k=7 with lossless sampling on D in R9c. R5b and R9c ran D at gpu-mem
  0.92, against the script's 0.93.
- The **false** rows ran `stop_issuing_on_first_user_complete: false` and stopped the client once every turn of the
  performance window had completed. Their performance numbers are those of an official false run, but they have no
  inline-accuracy tail. The **true** rows read a few percent high (see the Benchmark notes).

| point | run | settings | window | tok/s/GPU | tok/s/kW | e2e_avg_interactivity | tps_per_user | TTFT p50 / p90 | TPOT p50 / p90 | stop flag |
|---|---|---|---|---|---|---|---|---|---|---|
| c1024 | **R7** | R6 + D `--max-num-seqs 80`, gpu-mem 0.93 | 1,361 s | **1,050** | 530 | **22.8** | 26.5 | 5.64 / 9.43 s | 28.6 / 37.7 ms | false |
| c1024 | R6 | P transfer slots 128, D `--api-server-count 4`, D gpu-mem 0.92, D 96 seqs | 1,312 s | 1,080 | 611 | 21.3 | 22.3 | 3.89 / 8.80 s | 30.7 / 44.9 ms | true |
| c1024 | R4 | the script before this update | 1,354 s | 1,008 | 534 | 19.4 | 31.4 | 11.14 / 14.66 s | 24.1 / 31.8 ms | true |
| c192 | R5b | DSpark k=6, P transfer slots 128, D `--api-server-count 4`, D gpu-mem 0.92 | 2,030 s | 424 | 230 | 48.2 | 38.7 | 1.14 / 1.82 s | 16.9 / 25.9 ms | false |
| c192 | R9c | R5b + DSpark k=7 + D lossless sampling + block verify (short run, 1×613) | 593 s | 438 | 218 | 64.7 | 61.8 | 1.14 / 1.80 s | 11.8 / 16.2 ms | false |

- All runs passed GSM8K (0.961-0.969), the multi-turn check and the 64-way acceptance probe, with 0 failed turns. R4 / R6 inline accuracy: 66.1% / 65.2%.
- **R4 → R6 (c1024).** R4 was bound by P's admission, not P's compute:
  - D's single front-end process was saturated, so D's `/health` took 3.8 s.
  - Each finished prefill held its KDA slot ~5 s until D took it.
  - P's 256 slots were ≥ 90% full in 97% of samples, P ran ~51 requests in tiny micro-batches, and P's GPUs were 64% busy.
  - The transfer slots and four front ends unblock P: P waiting 201 → 3, TTFT p50 11.1 → 3.9 s, P GPUs 51% busy.
  - Then D runs out of KV ~15 min into the window: at 96 sequences per rank the contexts grow 26K → 46K tokens.
    D preempts, and every preemption re-prefills on D and stalls all EP ranks (LLM-Booster #864).
  - The last ~5 min of R6's window ran at about half rate.
- **R6 → R7 (c1024).** D is capped at 80 sequences per rank with gpu-mem 0.93: 4.78M KV tokens per rank instead of
  ~4.2M, partly because fewer per-sequence KDA state slots are reserved.
  - D's KV peaks at 78%, with 0 preemptions.
  - Steady state ~1,240 tok/s/GPU (R6: 1,149), TPOT p90 44.9 → 37.7 ms, interactivity 21.3 → 22.8.
  - TTFT p50 rises to 5.6 s, because the requests D cannot take wait in D's queue.
  - R7's window number (1,050, false) is below R6's (1,080, true) only because of the stop flag. R7's last window turn
    finished 249 s after the stop under full load (an 8K-token output at ~78 ms per step). R6's drained on an emptying
    system; R7 in true mode would read ~1,160.
- **c192.** Steady state is ~490 tok/s/GPU at ITL 15-21 ms (it rises with the context), and P is mostly idle.
  - The false-mode tail weighs on the window number: the last window turn finished 255 s after the stop.
  - DSpark k=6 gives 2.9-3.0 tokens per forward (acceptance 0.31-0.33).
- **R5b → R9c (c192): lossless speculative sampling.**
  - R9c adds DSpark k=7, D `ATOM_SPEC_LOSSLESS_SAMPLING=1`, and block verify for the K3 draft (Sun et al. 2024;
    `KimiK3DSpark.lossless_block_verify`, set on this branch; it applies only once lossless sampling arms).
  - At the same load and the same minutes of the run: tokens per forward 2.94 → 3.52 (+20%), D step +4%, ITL 14.2 →
    12.3 ms (−13%), D tok/s/GPU +10.5%. P(accepted ≥ 1) went from 0.683 to 0.777.
  - ~85% of the gain is the lossless rule at positions 1-6; the 7th position adds the rest.
  - R9c's window (593 s) is too short to compare with R5b's window numbers. A full-length c192 run is still to do.

Older numbers, **old debug method** (the whole window of a 1226 / 613-trajectory run, 270 s at c1024, 194 s at c512;
not comparable with the table above):

| point | tok/s/GPU | tok/s/user | TTFT p50 / p90 | TPOT p50 | DSpark acceptance | run |
|---|---|---|---|---|---|---|
| c1024 | 747 | 22.4 | 6.23 / 11.68 s | 25.0 ms | 0.39 | 12-01, this file, ASM prefill |
| c512 | 590 | 40.8 | 1.54 / 2.53 s | 19.3 ms | 0.40 | 12-01, this file, ASM prefill |
| c192 | 439 | 56.9 | 0.97 / 1.53 s | 14.3 ms | 0.32 | 12-01, this file, ASM prefill, DSpark k=6 |
| c192, k=4 | 383 | 47.0 | 0.99 / 1.54 s | 13.8 ms | 0.43 | 12-01, ASM prefill, DSpark k=4 |

GSM8K 5-shot through the router: 0.9621 (11-28, same code with the FlyDSL prefill). GSM8K is single-turn, so it does not catch the
cached-prefix bug above; also run the multi-turn check under [Check](#check).

The 11-22 runs on the G13 trays (the 1119 image, S1F off, NCCL hops, P split 7,13,13,13,13,13,13,8), for reference:

| point | tok/s/GPU | tok/s/user | TTFT p50 / p90 | TPOT p50 | run |
|---|---|---|---|---|---|
| c1024 | 737 | 20.5 | 7.47 / 9.49 s | 27.4 ms | PD36 |
| c512 | 603 | 38.6 | 1.99 / 2.97 s | 19.8 ms | PD29 |
| c192 | 411 | 53.1 | 1.72 / 2.77 s | 14.4 ms | PD18b (PD29: 410) |

GSM8K 5-shot through the router: 0.966–0.968.

## Software

- **Image:** `rocm/fw-bringup:gfx1250-atom-k3-20261126` (aiter and ATOM at ROCm `k3-455-dev`: aiter 8dc36011 with the
  MegaMoE S1F fix #8189 + #8483 and the MLA PS1 work #8736; ATOM 9b6bb9d2 with the PD code; mori 695d4c03; FlyDSL 0.5.3).
- **Code: `k3-455-dev` of ATOM and aiter.** `k3-455-dev` has gyu's P prefill stack since 11-30
  (ATOM#3972 / #3973 / #3974, aiter#8902 / #8903 / #8904). The e15 runs added three PRs that were open then; all three
  landed on `k3-455-dev` on 12-01:
  - ROCm/ATOM#3948: the PP mailbox, in the tray over HIP IPC and across the trays over the UALink fabric (`P_MAILBOX`).
    Without it the `ATOM_PP_MAILBOX*` variables are ignored and every PP hop runs on NCCL (#813: P bubble 37.6% ->
    15.3% with it).
  - ROCm/aiter#8978: ROCm/aiter#8778 @ ea7a5d83 on `k3-455-dev` (K3 TP1 a8w8 GEMM: N tail, underfilled tiles, aligned
    A-scale loads, retuned rows). It landed as a later revision, with c997's GEMM and exact-M tuning; the E17 runs
    carried ea7a5d83.
  - ROCm/ATOM#4021: test only (the attn_res compat test's `gluon.jit` stub).
  - The runs used `zejun/k3-455-dev` of both repos (ATOM `f278335e3`, aiter `627e1ebd7`): the image's `k3-455-dev`
    plus the same commits, before they landed upstream.
- **12-06, c192:** ATOM `k3-455-dev` with the RadixArk GQA draft, D's partial mono (#879) and P's prefill token graphs
  (#856). aiter `k3-455-dev` needs ROCm/aiter#9330 for P's graphs. Without it, the split-KV FP8 attention looks up a
  padded row's sequence past the end of `cu_seqlens` and faults on P's first long prompts.
  - ROCm/aiter#9192 (RoPE of a lone tensor) is optional: the RadixArk draft ropes its context keys without it.
- **12-10, c192:** ATOM `k3-455-dev` with this recipe's code; aiter `k3-455-dev` with ROCm/aiter#9556. The merged
  router + latent down GEMM of ROCm/ATOM#4209 / ROCm/aiter#9236 serves the widths K2-DP leaves (over 160 rows a rank,
  and points without `D_MONO_DP`); c192's decode steps stay on K2-DP.
- **Install over the image's editable `/app/ATOM` and `/app/aiter`, then rebuild the MLA modules.** Most changes are
  Python and keep aiter's prebuilt JIT modules valid. ROCm/aiter#9556 changes the MLA v1_2 planner and the reduce
  (C++), and deleting the `.so` alone is not enough: the JIT relinks the stale objects under `build/`. Clear both,
  then run the MLA op test once to rebuild them (or let the first server start do it, slowly):
  ```bash
  docker exec k3pd bash -c 'cd /app/aiter/aiter/jit && rm -f module_mla_asm.so module_mla_metadata.so module_mla_reduce.so &&
    rm -rf build/module_mla_asm build/module_mla_metadata build/module_mla_reduce && cd /app/aiter &&
    python3 op_tests/test_mla_flydsl.py --mode ps1-asm --num-heads 96 --q-seq-len 5 -b 16 -c 4097 --num-iters 2 --num-warmup 1'
  ```
  Clear `/root/.cache/atom` afterwards.
- **Rebuild the OPUS GEMM module too (12-11).**
  - aiter builds `module_deepgemm_opus` once, with the kernel ids that the BF16 tuned CSVs named at build time. It does
    not rebuild it when a CSV changes.
  - The 1203 image's module predates `k3-455-dev`'s new BF16 rows (ROCm/aiter#9236 / #9556). On a fresh container, P
    died capturing its prefill graphs: `opus_gemm_a16w16_launch: kid 454 is not compiled` (M 256, N 4480, K 7168: the
    merged router + latent down GEMM of ROCm/ATOM#4209).
  - Clear the module and launch that shape once, which rebuilds the module (~20 s):
  ```bash
  docker exec k3pd bash -c 'J=/app/aiter/aiter/jit && rm -f $J/module_deepgemm_opus.so $J/build/compiled_kids_opus.json \
      $J/build/compiled_kids_opus.json.receipt && rm -rf $J/build/module_deepgemm_opus && cd /tmp && python3 -c "
  import torch; from aiter.tuned_gemm import tgemm
  x = torch.randn(256, 7168, dtype=torch.bfloat16, device=\"cuda\"); w = torch.randn(4480, 7168, dtype=torch.bfloat16, device=\"cuda\")
  tgemm.mm(x, w); torch.cuda.synchronize(); print(\"OPUS OK\")"'
  ```
- **Model.** `Kimi-K3` and the DSpark draft `Kimi-K3-DSpark` (Inferact), mounted at `/models/Kimi-K3` and
  `/models/Kimi-K3-DSpark` (on the e15 trays: `/mnt/data/k3/Kimi-K3`, `/mnt/data/gyu/Kimi-K3-DSpark`).
  c192 (and `DSPARK_DRAFT=radixark` at any point) takes `RadixArk/Kimi-K3-DSpark` at the approved revision instead,
  from `/models/Kimi-K3-DSpark-RadixArk`:
  `hf download RadixArk/Kimi-K3-DSpark --revision 3c5bac301d9cf392706189d82ed947feca6c2f0f --local-dir <dir>/Kimi-K3-DSpark-RadixArk`
- **When the image or the code changes** (LLM-Booster #877), before measuring:
  - `recipes/455-k3/pins.sh <container>`: the ATOM / aiter / mori commits the container imports, local changes, and
    whether ATOM and aiter are on `k3-455-dev` and mori on `main` (a commit from a git bundle or a PR head is not).
  - `tuned_table_diff.py <aiter repo> <old aiter> <new aiter> --model kimik3` and
    `kernel_ab.sh <old image> <new image> kimik3`, from the 455-CI tools (`recipes/455-CI/tools` on the `455-CI`
    branch, ROCm/ATOM#4129): K3's tuned rows removed or changed, and K3's a8w8 / BF16 GEMMs on both images on one GPU.
- **When D's decode slows down and a D profiler trace is at hand** (none is captured for this):
  `recipes/455-k3/stream_order_check.py` on it checks that the router and the routed chain stay on the main stream and
  the shared experts on a side stream.

## Host preparation (all four trays)

The wide D has six trays; everything below applies to all six.

- **Same vPOD.** All four trays must be in the same UALink vPOD, with the fabric ACTIVE.
- **One boot batch, one driver load.** Power-cycle the four trays in one batch, then load the driver on all four at
  the same moment, before anyone starts a GPU job:
  `sudo modprobe amdgpu gpu_recovery=0 halt_if_hws_hang=1` (some trays blacklist `amdgpu` on the kernel command line).
  Every 1P1D path crosses trays over the fabric (P's PP hop, P -> D KV writes, D's MegaMoE), and on 11-28..12-01 every
  run with mixed boot or load times failed this way:
  - D's start took 05, 06 and 07 down at once (BERT fatal, Bank 62) when 05 + 07 had rebooted together but 06 had not;
  - P on 07 + 09 (rebooted together) answered fine, then both went down at the first P -> D write to 05 / 06 (older
    boots), twice;
  - with all four rebooted together and loaded at the same moment, every run worked.
  - One exception so far (12-11, C-rack vPOD 10, the wide D): one of the six trays had loaded `amdgpu` a second time,
    3.5 h after the others. Its owner accepted the risk; the UALink write tests on all 15 pairs passed, and the day's
    wide-D deployments ran without a tray fault. That is one data point, not a reason to drop the rule.
- **Check the trays before every run:** `bootbatch.sh <the trays>` (455-CI tools) fails if their boots are more than
  30 min or their `amdgpu` loads more than 60 min apart, a tray loaded `amdgpu` more than once, or the trays differ in
  vPOD or driver mode. K3 runs at native GPU voltage; a different voltage offset is only noted, and runs compare only at
  one voltage.
- **Load `amdgpu` only once per boot.** `rmmod amdgpu` + `modprobe` hung on e15-09 and failed (`hw_init of IP block
  <smu> failed -62`); the tray needed a reboot. A tray whose driver someone else loaded stays as it is.
- **`sudo sysctl -w net.ipv4.tcp_mtu_probing=1` on all four.** The gloo groups of D's DP8 cross the trays over TCP.
  On 11-28 the frontend path e15-05 -> e15-06 dropped one particular packet on every retransmit (content-dependent);
  D's per-step `sync_dp_metadata` all_gather then hung and D died ~15 min later (`gloo ... Read error: Connection
  timed out`). With MTU probing, Linux re-segments the retransmit after a few RTOs, so the bytes change and the flow
  recovers. Report such a tray to the admins.
- **After every boot:** `echo 0 | sudo tee /proc/sys/kernel/numa_balancing`.
- **Before every run:**
  - Run `sync; echo 1 | sudo tee /proc/sys/vm/drop_caches`.
  - On 1 TB trays, start a memory guard: drop caches when free memory falls below 64 GB, and stop the local server on
    a KFD eviction storm.
  - The TP8 + DCP8-era kit has the helpers this setup still needs (`memguard.sh`, `fabric_pairs.sh`, `preflight.sh`).
    It is in `zejunchen-zejun/ATOM`, branch `zejun/k3-455-1p1d-ualink`, directory `recipes/k3-455-pd/`.
- **Keep the JIT caches per tray** (`/root/.flydsl` and `/root/.triton`, mounted below). A cold FlyDSL / Triton cache
  stalls a P stage for ~1 s per first-use kernel, and the PP coupling spreads each stall over the pipeline: #813's
  cold runs overstated P's slow stretches. Warm a new tray (or a code change) with one round of other prompts (not the performance dataset) before measuring.
- **Put D on the trays whose GPUs hold the highest clock at the power cap.** D's DP8 ranks meet at every MoE
  dispatch and combine, so each decode step runs at its slowest GPU's pace. P's PP stages are less sensitive.
  - Sustained BF16 GEMM throughput spread ~15% between GPUs of the same SKU on E17 (109 vs 127 TFLOP/s), and the
    ranking held across a reboot.
  - At c192, moving D from the trays with the three slowest GPUs to the two fastest trays gave +3.9% (61.50 -> 63.87).
  - Rank the trays before you assign roles. With nothing else on the GPUs, inside the container:
    `python3 recipes/455-k3/gpu_sustain.py 60`.

## Container (all four trays)

```bash
IMAGE=rocm/fw-bringup:gfx1250-atom-k3-20261203   # ID 2bf2650ce299 (12-06); compare IDs across the trays
docker run -d --name k3pd -w /tmp --init \
  --device=/dev/kfd --device=/dev/dri --network=host --ipc=host --pid=host \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  --cap-add=SYS_PTRACE --cap-add=SYS_ADMIN --security-opt seccomp=unconfined --shm-size=128g --ulimit memlock=-1:-1 \
  -v <dir with Kimi-K3/, Kimi-K3-DSpark/ and Kimi-K3-DSpark-RadixArk/>:/models:ro \
  -v <work>/cache:/root/.cache -v <work>/triton:/root/.triton -v <work>/flydsl:/root/.flydsl \
  -v <kit>:/kit:ro \
  --entrypoint sleep "$IMAGE" infinity
docker exec k3pd mkdir -p /root/.cache/logs
# /app/ATOM and /app/aiter: k3-455-dev with the PRs above, or the zejun/k3-455-dev branches the runs used (no GitHub
# access in the container: make a git bundle on a host that has it and fetch from the bundle instead)
docker exec k3pd bash -c 'cd /app/ATOM && git fetch -q origin zejun/k3-455-dev && git checkout -q FETCH_HEAD &&
  cd /app/aiter && git fetch -q origin zejun/k3-455-dev && git checkout -q FETCH_HEAD && rm -rf /root/.cache/atom'
```

- Pass the group IDs as numbers: passing `render` by name fails.
- The KV goes over UALink, so `/dev/infiniband` is not needed.
- `--pid=host` means a plain `pkill` inside the container can reach other users' processes. Stop by PID (see
  [Stop](#stop)).

## Server script (all four trays)

Save this as `/root/.cache/k3pd_server.sh` in each container. It starts one tray's half of an instance and is
mostly the image's `k3_455_tp8dcp8_server.sh` environment. The P and D parts come from the runs.

- **P parts:** PQ4, the 11-22 P settings and #813's config F (split, checkpoint slots, PP mailbox with the fabric
  hop), with the c1024 P kernel switches at every point.
- **D parts:** the #712 / #722 DP8 EP8 launch plus the PD settings; S1F on (the image has the fix).

```bash
#!/bin/bash
# k3pd_server.sh <P|D> <0|4|8|12>
#   P 0 | P 4: PP stages 0-3 | 4-7 of the prefill instance. P0 serves the API on :8000.
#   D 0 | D 4: DP ranks 0-3 | 4-7 of the decode instance. D0 serves the API on :8000.
#   D 8 | D 12: DP ranks 8-11 | 12-15, the wide D only (D_DP=16 on four trays)
# Environment knobs:
#   POINT   c1024 | c512 | c192 (default c512): picks the per-point settings below
#   D_DP    D's DP (and EP) size: 8 (default, two trays) | 16 (the wide D, four trays, first ranks 0 / 4 / 8 / 12)
#   D_SEQS  max-num-seqs per D DP rank (default 80 at c1024, else 64; 96 ran D out of KV at c1024, LLM-Booster #864)
#   D_GMU   D's --gpu-memory-utilization (default 0.93). With D_MBT=2048 take 0.86: the budget does not count the
#              CUDA-graph pool (#893), and DP8 at 0.92 with 64 graphs ran out of memory in graph capture (#578, 12-11)
#   D_MBT   D's --max-num-batched-tokens (default 16384; 2048 on the wide D). MegaMoE sizes its arena by it (#893);
#              a decode step runs at most max-num-seqs x (k+1) rows a rank (400 at c1024), well below 2048
#   P_GMU   P's --gpu-memory-utilization (default 0.88). Every PP stage takes the scheduler's block count, and the
#              stage holding the draft charges the most per block. The RadixArk draft adds 1.31 MB a block on P's
#              last stage (590 KB -> 1.53 MB), so P keeps ~2.5x fewer blocks for its prefix cache (LLM-Booster #888)
#   D_API_SERVERS  front-end processes on D0 (--api-server-count, default 4; one process saturates at c1024)
#   P_TRANSFER_SLOTS  P's moriio "state_transfer_slots" (default 0 at c192, else 128, #632; 0 = off). At c192 the
#              staging cost ~0.3 s of TTFT (LLM-Booster #883): a finished prefill's KDA state is copied into its
#              transfer slot at the next step of each PP stage, and the push waits for the last stage
#   P_WRITE_THREAD  ATOM_MORIIO_WRITE_THREAD on P (default 1 at c192, else 0): serve each push from its own thread
#              as soon as it is asked for, not at the stage's next step. Every 12-02 c192 run had it; the 64-way
#              probe showed no draft-KV race on K3 (KV-ready is recorded after the draft's context rows)
#   P_MBT      P's --max-num-batched-tokens (default 4096 at c192, else 16384). In the PP8 pipeline a chunk holds every
#              stage for as long as it runs, so a short later-turn prefill waits behind a long prompt's chunk at each
#              of the 8 stages; smaller chunks shorten that wait (c192 TTFT p90 1.77 -> 1.26 s at 8192, 1.45 -> 1.17
#              s at 4096) at a cost in P throughput that c192 does not feel
#   P_GRAPH    1: P replays prefill token graphs, one set per forward_vars slot (ATOM_PP_CUDAGRAPH=1, without
#              --enforce-eager; LLM-Booster #856). Needs an aiter with ROCm/aiter#9330 (split-KV FP8 attention over a
#              padded q). Default 1 at c192 (TTFT p50 0.90 -> 0.70 s, +3.2%), else 0
#   P_GRAPH_SIZES  the prefill buckets P records (ATOM_TOKEN_GRAPH_SIZES; default 256,512,1024,2048,3072,4096, so a
#              full 4096-token chunk has one; buckets above P's --max-num-batched-tokens are not recorded)
#   D_LOSSLESS  ATOM_SPEC_LOSSLESS_SAMPLING on D: sampled drafts and the probability-ratio verify instead of a greedy
#              draft with exact-match acceptance (default 1 at c192, else 0; c512 / c1024 are LLM-Booster #874;
#              P, a producer, ignores it)
#   D_MEGAKERNEL  1: aiter's decode megakernel on D (AITER_MEGAKERNEL=1, ROCm/aiter#7345; LLM-Booster #865). Steps
#              with a receive bound up to 2048 tokens (256 per rank at EP8) run dispatch, both GEMMs and combine in
#              one launch. Default 0. Needs an aiter with #7345, and no kernel running beside it: A/B it with
#              ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=0, which moves the shared expert off its side stream
#   D_DRAFT_WINDOW  ATOM_DSPARK_DRAFT_WINDOW on D: the DSpark draft attends the newest N context tokens (default
#              98304 at c192, else 0 = all). Past ~120K the draft's acceptance collapses (0.19 at 128-136K, 0.05 past
#              176K; LLM-Booster #878); 96K keeps it at ~0.41
#   D_REQ_LOG   a path prefix on D: ATOM_REQUEST_LOG, one JSON line per finished request: context length,
#              speculative acceptance (LLM-Booster #878) and its timeline, including the wait for its KV
#              (#883). With ATOM_MORIIO_TRANSFER_STATS=1 on both ends, the connectors log each push's
#              queue / wait / write time (P) and each receive's gate / report / pickup time (D). Default off
#   AITER_MEGA_S1F  1 (default; the 1126 image has aiter #8189 + #8483) | 0 (fallback)
#   D_MONO_DP  1: D's partial mono (LLM-Booster #879): the MoE layers' router + latent projections as fused
#              launches (K2-DP, at the step widths it beats production: c192's 81-160 rows among them, one weight
#              pass up to 128 rows) and the KDA verify's f_b_proj inside its fused conv kernel (default 1 at c192:
#              +1.3%; else 0)
#   D_MONO_DP_PARTS  which of them: k2,gate (default both)
#   K3_DECODE_FUSIONS  1: the decode fusions, set on both ends (default 1 at c192, else 0). Needs aiter with
#              ROCm/aiter#9556:
#              - ATOM_KIMI_ATTN_RES_GROUP_QUANT: AttnRes writes the attention input's FP8 + E8M0 scales itself (one
#                launch less per layer);
#              - ATOM_KIMI_KDA_ONORM_FUSION: KDA's gated output norm + o_proj quant in the epilogue of the fused conv +
#                ReplaySSM verify kernel;
#              - ATOM_KIMI_MLA_GPROJ_MERGE: MLA's fused_qkv_a_proj and g_proj as one FP8 GEMM;
#              - AITER_S1F_DECODE_DISPATCH: MegaMoE S1F's Kimi-K3 decode dispatch table
#   P_MAILBOX  fabric (default: the in-tray mailbox plus the fabric hop, #813 F) | tray (the cross-tray hop on NCCL)
#              | off (every hop on NCCL, as before #3948)
#   P_SPLIT    PP layer split (default 12,13,13,13,12,11,11,8, #813)
#   P_PREFILL_ATTN  asm (default: the ASM FP8 prefill attention) | flydsl (gyu's FlyDSL FP8 path, faster). A prefill
#              that hits a cached prefix came out wrong on k3-455-dev as of 12-01 (LLM-Booster #273); aiter k3-455-dev
#              has the fixes since (ROCm/aiter#8982 + #8993, in 84d82c1d0), and the 12-11 wide-D runs use flydsl
#   DSPARK_K   draft tokens on both ends (default 4; at c192 k=4 with MLA row packing beat k=5 / 6 / 7: 59.9 vs 56.7 /
#              53.4 / 50.5, LLM-Booster #888); DSPARK_CONFIG: JSON for --dspark-config (default none)
#   DSPARK_DRAFT  radixark (default at c192: RadixArk/Kimi-K3-DSpark @ 3c5bac30, GQA with a KV pool of its own, trained
#              at 64K and evaluated to 1M; LLM-Booster #888) | inferact (default elsewhere: Inferact/Kimi-K3-DSpark @
#              cf6b8244, MLA, trained on <= 32K-token sequences: past ~112K its acceptance collapses unless
#              D_DRAFT_WINDOW cuts its context, which MLPerf Endpoints does not allow, endpoints_rules §2.9.6.5).
#              Both are on MLPerf Endpoints' approved drafter list for Kimi-K3, mounted at
#              /models/Kimi-K3-DSpark and /models/Kimi-K3-DSpark-RadixArk. On gfx1250 the radixark pool is SHUFFLE
#              (ATOM_DSPARK_GQA_SHUFFLED_KV=auto), read by the Gluon kernel: its FLASH read does not compile there.
#              ATOM_DSPARK_GQA_FP8_Q=1 also casts its q to fp8. Set both alike on P and D: the first P/D transfer refuses a mix
#   IFNAME  data-plane NIC that reaches the other trays (enp4s0np0 on the G13 / E15 trays)
set -euo pipefail
ROLE=${1:?usage: k3pd_server.sh <P|D> <0|4|8|12>} FIRST=${2:?usage: k3pd_server.sh <P|D> <0|4|8|12>}
P0=<P0_IP> P1=<P1_IP> D0=<D0_IP>     # data-plane IPs: P's two trays and D's first tray
POINT=${POINT:-c512}
IF=${IFNAME:-enp4s0np0}

# --- architecture (B0 runs the image's code objects)
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 GPU_ARCH_LIST=gfx1250 MORI_GPU_ARCHS=gfx1250 GPU_TARGETS=gfx1250
export HSA_OVERRIDE_GFX_VERSION=12.5.0 ENABLE_CK=0
export MORI_AMD_SMI_PATH=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib/libamd_smi.so.27
# --- attention: MLA decode on aiter's persistent PS1 FP8 kernel, FP8 prefill attention on the ASM kernel
export ATOM_USE_TRITON_MLA=0 AITER_MLA_DECODE_PS1_FLYDSL=1 ATOM_USE_TRITON_MLA_SHUFFLE_KV=0 ATOM_USE_UNIFIED_ATTN=1
export ATOM_USE_ASM_FP8_PREFILL_ATTN=1
# --- MoE, GEMM, quantization
export ATOM_MOE_GU_ITLV=1 ATOM_USE_TRITON_MOE_DECODE=0 AITER_USE_GROUPED_GEMM=1 AITER_FLYDSL_USE_HERD=1
export ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=1 ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE=1 ATOM_FP4_MXSCALE_USE_32X4_SCALE_SHUFFLE=1
export AITER_ROPE_TRITON_BACKEND=1 AITER_USE_SYSTEM_TRITON=1
# --- communication: RCCL over UALink (without NCCL_MNNVL_ENABLE it falls back to TCP). Neither instance has a TP group
# across trays, so aiter's cross-tray custom all-reduce stays off.
export NCCL_MNNVL_ENABLE=1 NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=1
export MORI_SOCKET_IFNAME=$IF NCCL_SOCKET_IFNAME=$IF GLOO_SOCKET_IFNAME=$IF
export AITER_CUSTOM_AR_USE_SYMM_MEM=0 ATOM_USE_CUSTOM_ALL_GATHER=0 ATOM_DP_LM_HEAD_MODE=default
export NCCL_GRAPH_REGISTER=0     # DSpark: capturing the q_len k+1 graphs fails in RCCL without it
# --- runtime and loading. Mmap and prefetch off: a full page cache set off KFD eviction storms on the 1 TB trays.
export HSA_USE_SVM=1 HSA_ENABLE_SDMA=1
export HSA_XNACK=$([ "$(cat /sys/module/amdgpu/parameters/noretry 2>/dev/null)" = 1 ] && echo 0 || echo 1)
export ATOM_LOADER_PREFETCH=false ATOM_DISABLE_MMAP=true
export TRITON_CACHE_DIR=/root/.triton/cache HSA_COREDUMP_PATTERN=/root/.cache/gpucore.%p
export ATOM_MONO_ENABLE=0 ATOM_PROFILER_TIMEOUT=3600 ROCPROFILER_REGISTER_FORCE_LOAD=0 AITER_LOG_LEVEL=WARNING
# tiktoken caches even local vocab files under /tmp/data-gym-cache; a tray crash in the middle of that write left a
# 0-byte entry and every later start died in the tokenizer ("max() iterable argument is empty"). No cache.
export TIKTOKEN_CACHE_DIR=
# --- both ends: DSpark k=4 with ReplaySSM (one KDA state slot per request), KDA state in fp16
export ATOM_ENABLE_REPLAYSSM=1 ATOM_GDN_SSM_DTYPE=fp16
DSPARK_K=${DSPARK_K:-4}
DSPARK_DRAFT=${DSPARK_DRAFT:-$([ "$POINT" = c192 ] && echo radixark || echo inferact)}
case $DSPARK_DRAFT in
  inferact) DRAFT_DIR=/models/Kimi-K3-DSpark ;;
  radixark) DRAFT_DIR=/models/Kimi-K3-DSpark-RadixArk ;;   # its own GQA KV pool: ~43% more KV bytes per token on D
  *) echo "DSPARK_DRAFT: inferact or radixark, got $DSPARK_DRAFT" >&2; exit 2 ;;
esac
SPEC=(--method dspark --draft-model "$DRAFT_DIR" --num-speculative-tokens "$DSPARK_K")
[ -n "${DSPARK_CONFIG:-}" ] && SPEC+=(--dspark-config "$DSPARK_CONFIG")   # e.g. '{"confidence_schedule": true}'
# 12-10: the decode fusions (K3_DECODE_FUSIONS above); opt-in flags in ATOM / aiter, the c192 default here
if [ "${K3_DECODE_FUSIONS:-$([ "$POINT" = c192 ] && echo 1 || echo 0)}" = 1 ]; then
  export ATOM_KIMI_ATTN_RES_GROUP_QUANT=1 ATOM_KIMI_KDA_ONORM_FUSION=1 ATOM_KIMI_MLA_GPROJ_MERGE=1 AITER_S1F_DECODE_DISPATCH=1
fi
ONLINE_QUANT='{"global_quant_config": "per_block_fp8", "layer_quant_config": {"*self_attn.kv_b_proj": "ptpc_fp8"}, "exclude_layer": ["*self_attn.[qkv]_conv1d*", "*block_sparse_moe.experts*", "*block_sparse_moe.routed_expert_*"]}'
COMMON=(--model /models/Kimi-K3 --served-model-name moonshotai/Kimi-K3 --trust-remote-code --server-port 8000
  --kv_cache_dtype fp8 --block-size 128
  --enable_prefix_caching --state-checkpoint-interval-tokens -1
  --online_quant_config "$ONLINE_QUANT" --torch-profiler-dir /root/.cache/torch_profile --disable-uvicorn-access-log)

case $ROLE in
P)
  # PQ4 (#635): 256 sequences, 16 micro-batches in flight. Utilization 0.88, the 32K prefix-attention chunk and
  # HSA_NO_SCRATCH_RECLAIM avoid the TP1 long-prefix OOM. One loader thread: a TP1 stage pins 160-176 GiB of host
  # memory while it loads its experts.
  export ATOM_PP_MAX_INFLIGHT=16 HSA_NO_SCRATCH_RECLAIM=1 ATOM_LOADER_NUM_THREADS=1
  # KDA state images: a fixed 1600 per stage (#813: with the split below the KV pool grows 11.7M -> 38.8M tokens
  # against the 0.75 share); a session's spent anchor goes first
  export ATOM_PP_STATE_CHECKPOINT_SLOTS=1600 ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE=0 \
    ATOM_STATE_CHECKPOINT_DEMAND=0 ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE=1
  # #813 split: 3 MLA layers per stage; pp7 keeps 8 layers for the drafter's KV and the head
  export VLLM_PP_LAYER_PARTITION=${P_SPLIT:-12,13,13,13,12,11,11,8}
  # P kernel switches (PD36), now at every point: gyu's prefill stack (carry_state FMHA, gather to FP8) is on the
  # FlyDSL FP8 prefill attention
  export AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1
  # FP8 prefill attention: ASM until LLM-Booster #273 is fixed. On the FlyDSL path (gyu's carry_state / split-KV FMHA,
  # aiter#8902 + ATOM#3972) a prefill that hits a cached prefix is wrong: on 12-01 a second turn that reused the first
  # turn's cache gave garbage under greedy, and DSpark acceptance in the agentic benchmark fell to 5%.
  case ${P_PREFILL_ATTN:-asm} in
    asm) export ATOM_USE_ASM_FP8_PREFILL_ATTN=1 ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=0 ;;
    flydsl) export ATOM_USE_ASM_FP8_PREFILL_ATTN=0 ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1 ;;
  esac
  # PP hand-off without NCCL send / recv (#3948, #813 F): in the tray a ring in the next stage's memory (HIP IPC,
  # copy engine, no CU-holding spin); pp3 -> pp4 across the trays over the UALink fabric (torch.symm_mem on mori),
  # pulled by the receiver, waited on with hipStreamWaitValue64. TRIM_BANK sends only the AttnRes bank blocks the next
  # stage reads. #813 (c1024, P alone): bubble 37.6% -> 15.3%, same work 95 -> 68 s.
  case ${P_MAILBOX:-fabric} in
    fabric) export ATOM_PP_MAILBOX=1 ATOM_PP_TRIM_BANK=1 ATOM_PP_MAILBOX_FABRIC=1 ATOM_PP_MAILBOX_FABRIC_MODE=pull \
              ATOM_PP_MAILBOX_FABRIC_WAIT=stream ;;
    tray) export ATOM_PP_MAILBOX=1 ATOM_PP_TRIM_BANK=1 ;;
    off) ;;
  esac
  # A finished prefill parks its KDA state in one of these transfer slots until D takes it (#632, ROCm/ATOM#3571),
  # instead of holding one of the 256 live slots: at c1024 the live slots were >= 90% full of requests waiting for D.
  # Each slot costs ~50 MB per stage; 128 took 3% of P's KV blocks.
  # c192: off. The staging copy rides the next step through each PP stage, ~0.35 s before the last stage can push
  # (#883), and at c192 P's live slots stay far from full (9 running + 5 awaiting hand-off on average).
  XSLOTS=${P_TRANSFER_SLOTS:-$([ "$POINT" = c192 ] && echo 0 || echo 128)}
  XS=""; [ "$XSLOTS" -gt 0 ] && XS=', "state_transfer_slots": '$XSLOTS
  # c192: pushes go out from their own thread once asked for and ready, not at each PP stage's next step (#883).
  [ "${P_WRITE_THREAD:-$([ "$POINT" = c192 ] && echo 1 || echo 0)}" = 1 ] && export ATOM_MORIIO_WRITE_THREAD=1
  KV='{"kv_role": "kv_producer", "kv_connector": "moriio", "moriio_backend": "fabric", "backend": "fabric", "moriio_mode": "write", "handshake_port": 6301'$XS'}'
  # c192: 4096-token chunks; a short prefill waits behind at most one at each PP stage
  MBT=${P_MBT:-$([ "$POINT" = c192 ] && echo 4096 || echo 16384)}
  # c192: prefill token graphs, one set per forward_vars slot (#856); KDA and the attention stay eager regions.
  # Off, PP runs eager.
  PEAGER=(--enforce-eager)
  if [ "${P_GRAPH:-$([ "$POINT" = c192 ] && echo 1 || echo 0)}" = 1 ]; then
    export ATOM_PP_CUDAGRAPH=1 ATOM_TOKEN_GRAPH_SIZES=${P_GRAPH_SIZES:-256,512,1024,2048,3072,4096}
    PEAGER=()
  fi
  cd /tmp   # from /app, the image's aiter checkout would shadow the aiter package
  exec python3 -m atom.entrypoints.openai_server "${COMMON[@]}" \
    -tp 1 -pp 8 --pipeline-parallel-size-local 4 --pipeline-parallel-rank "$FIRST" \
    --pipeline-parallel-node-ips "$P0,$P1" \
    --data-parallel-master-ip "$P0" --data-parallel-master-port 29500 --data-parallel-base-port 29700 \
    "${PEAGER[@]}" --max-num-seqs 256 --gpu-memory-utilization "${P_GMU:-0.88}" --attn-prefill-chunk-size 32768 \
    --max-num-batched-tokens "$MBT" "${SPEC[@]}" --kv-transfer-config "$KV" ;;
D)
  DP=${D_DP:-8}
  [ "$FIRST" -lt "$DP" ] || { echo "D first rank $FIRST >= D_DP $DP" >&2; exit 2; }
  SEQS=${D_SEQS:-$([ "$POINT" = c1024 ] && echo 80 || echo 64)}
  # MegaMoE over mori v2, FP4 dispatch and combine wire (the #712 DP8 EP8 launch)
  export ATOM_MORI_V2=1 ATOM_MORI_V2_FUSED=1 MEGA_DISPATCH=flydsl ATOM_MEGA_STAGE1_FUSED=1 ATOM_MEGA_STAGE2_FUSED=1 \
    MEGA_DISPATCH_WIRE=fp4 ATOM_MEGA_COMBINE_WIRE=fp4 ATOM_MEGA_DECODE_FAST_PATH=0 \
    MORI_EP_TOKOFF_EXT=0 ATOM_UNFUSED_GATHER_KV_B_PROJ=1 ATOM_MLA_QH128_ASM_PAGE_SIZE=0
  export AITER_MEGA_S1F=${AITER_MEGA_S1F:-1}
  # The default-on PrefillDelayer deadlocks DP8 EP8 on main-based ATOM (#722): ranks block in different collectives
  export ATOM_ENABLE_PREFILL_DELAYER=0
  export ATOM_DP_SESSION_AFFINITY=1 ATOM_LOADER_NUM_THREADS=2
  # At temperature 1.0 a greedy draft is accepted only when the target samples its argmax; lossless sampling draws the
  # draft from q and accepts by min(1, p/q) (output law unchanged). c192, 12-01: +20% tokens per forward, -13% ITL.
  [ "${D_LOSSLESS:-$([ "$POINT" = c192 ] && echo 1 || echo 0)}" = 1 ] && export ATOM_SPEC_LOSSLESS_SAMPLING=1
  [ "${D_MEGAKERNEL:-0}" = 1 ] && export AITER_MEGAKERNEL=1
  [ -n "${D_REQ_LOG:-}" ] && export ATOM_REQUEST_LOG=$D_REQ_LOG
  # The draft was verified only up to ~115K of context; past ~120K its acceptance collapses (#878).
  # The RadixArk draft (GQA, trained at 64K) does not need it, and the window applies to an MLA draft only.
  export ATOM_DSPARK_DRAFT_WINDOW=${D_DRAFT_WINDOW:-$([ "$POINT" = c192 ] && [ "$DSPARK_DRAFT" = inferact ] && echo 98304 || echo 0)}
  [ "${D_MONO_DP:-$([ "$POINT" = c192 ] && echo 1 || echo 0)}" = 1 ] && export ATOM_KIMI_MONO_DP=1 \
    ATOM_KIMI_MONO_DP_PARTS=${D_MONO_DP_PARTS:-k2,gate}
  KV='{"kv_role": "kv_consumer", "kv_connector": "moriio", "moriio_backend": "fabric", "backend": "fabric", "moriio_mode": "write", "handshake_port": 6301}'
  # D0 serves the API: one process cannot read, tokenize and stream c1024's long agentic requests fast enough
  # (/health took 3.8 s, and each hand-off waited for it). Four front-end processes share :8000 (frontend_workers.py).
  DX=(); [ "$FIRST" = 0 ] && [ "${D_API_SERVERS:-4}" -gt 1 ] && DX=(--api-server-count "${D_API_SERVERS:-4}")
  cd /tmp
  # DP must not run eager: an idle rank's dummy step runs an M=0 GEMM. --enable-dp-attention is required,
  # or the MoE runs with EP=1.
  exec python3 -m atom.entrypoints.openai_server "${COMMON[@]}" \
    -tp 1 --data-parallel-size "$DP" --data-parallel-size-local 4 --data-parallel-rank "$FIRST" \
    --data-parallel-master-ip "$D0" --data-parallel-master-port 29500 --data-parallel-base-port 29700 \
    --enable-expert-parallel --enable-dp-attention \
    --cudagraph-mode FULL --max-num-seqs "$SEQS" --cudagraph-capture-sizes "[$(seq -s, 1 "$SEQS")]" \
    --gpu-memory-utilization "${D_GMU:-0.93}" --max-num-batched-tokens "${D_MBT:-16384}" "${SPEC[@]}" "${DX[@]}" \
    --kv-transfer-config "$KV" ;;
*) echo "usage: k3pd_server.sh <P|D> <0|4|8|12>" >&2; exit 2 ;;
esac
```

## Launch

Start one command per tray. Each instance's second tray waits for its first, so the order does not matter. The usual
order is D, then P.

```bash
PT=c1024   # or c512 / c192
ssh <D0> "docker exec -d -e POINT=$PT k3pd bash -c 'bash /root/.cache/k3pd_server.sh D 0 > /root/.cache/logs/D.log 2>&1'"
ssh <D1> "docker exec -d -e POINT=$PT k3pd bash -c 'bash /root/.cache/k3pd_server.sh D 4 > /root/.cache/logs/D.log 2>&1'"
ssh <P0> "docker exec -d -e POINT=$PT k3pd bash -c 'bash /root/.cache/k3pd_server.sh P 0 > /root/.cache/logs/P.log 2>&1'"
ssh <P1> "docker exec -d -e POINT=$PT k3pd bash -c 'bash /root/.cache/k3pd_server.sh P 4 > /root/.cache/logs/P.log 2>&1'"
until curl -sf -m 5 http://<P0_IP>:8000/health && curl -sf -m 5 http://<D0_IP>:8000/health; do sleep 30; done
```

**The wide D (DP16 EP16, 24 GPUs).** P is the same; D takes four trays, ranks 0 / 4 / 8 / 12. Every tray gets the same
environment (P ignores the D knobs and D the P ones). [Per-point settings](#the-wide-d-dp16-ep16-24-gpus) explains
the values:

```bash
PT=c192   # c1024 | c192 | c112 | c96 | c64 | c32 (any lower concurrency runs c192's settings)
WD="-e D_DP=16 -e D_MBT=2048 -e D_GMU=0.86 -e P_PREFILL_ATTN=flydsl"
case $PT in
  c1024)   WD="$WD -e POINT=c1024 -e D_LOSSLESS=1 -e K3_DECODE_FUSIONS=1" ;;   # P transfer slots 128: needs the fabric fix below
  c64|c32) WD="$WD -e POINT=c192 -e D_SEQS=32 -e DSPARK_K=6" ;;   # c64 also ran ATOM_PD_LATE_KV=1 with the rebuilt router
  *)       WD="$WD -e POINT=c192 -e D_SEQS=32" ;;
esac
i=0; for t in <D0> <D1> <D2> <D3>; do
  ssh $t "docker exec -d $WD k3pd bash -c 'bash /root/.cache/k3pd_server.sh D $((4 * i)) > /root/.cache/logs/D.log 2>&1'"
  i=$((i + 1))
done
ssh <P0> "docker exec -d $WD k3pd bash -c 'bash /root/.cache/k3pd_server.sh P 0 > /root/.cache/logs/P.log 2>&1'"
ssh <P1> "docker exec -d $WD k3pd bash -c 'bash /root/.cache/k3pd_server.sh P 4 > /root/.cache/logs/P.log 2>&1'"
```

- D2 and D3 need only `<D0_IP>` (the DP master); the script's `D0=` line is the same on every tray.
- **Startup time.** ~11 min at c1024: the Inferact draft's 80 graphs are captured in 79 s. ~14 min at c192: the
  RadixArk draft's 32 graphs take 287 s. Trays with a cold JIT cache take a few minutes more.

- **Startup time.** Expect about 7–12 minutes to `/health` 200: weight load, then warmup and KV allocation, then
  graph capture on D. It takes longer after a cache wipe.
- **Check the GPUs too.** `/health` can answer 200 before the model is loaded, so on every tray check that
  `rocm-smi --showmemuse` shows VRAM in use on all four GPUs.
- **What to look for in the P log:**
  - `MoRIIO backend FABRIC (UALink), transfer_mode=write`
  - `KV pool and per-request state come from a fabric MemPool (UALink)`
  - The `PP state checkpoint store:` line (images per stage, KV blocks with and without the store).
  - One `PP mailbox: stage N layers [a, b): ...` line per stage: in-tray hops say `mailbox`, and with
    `P_MAILBOX=fabric` stage 3 says `send mailbox over the fabric (pull, wait stream)` and stage 4
    `recv mailbox over the fabric (pull, wait stream)`. A hop still on NCCL says `nccl`.

## Router

Run the router on any host that reaches both API servers, for example D's second tray.

- **The image's router is old.** `/usr/local/bin/atomesh` in image 1203 is an Aug-20 build (0.1.0).
  - It does not ask P to echo the prompt ids, so D renders and tokenizes every ~60K-token prompt again.
  - It has no `--atom-pd-concurrent`.
- **c64 (12-12) ran a build of this ATOM's `atom/mesh`** (atomesh 0.2.0):
  - P echoes the prompt ids and D uses them.
  - `--atom-pd-concurrent` opens D's leg while P prefills (D needs `ATOM_PD_LATE_KV=1`; a D without it answers 404,
    and the router falls back to the serial relay).
  - The new router rejects a message with empty `content` (400). The benchmark client's requests passed it (0 failed
    turns).
- **Building it** takes ~4 min in the serving container (cargo is in the image):

```bash
docker exec k3pd bash -c 'ulimit -n 524288; cd /app/ATOM/atom/mesh && CARGO_TARGET_DIR=/root/atomesh-target cargo build --release'
docker cp k3pd:/root/atomesh-target/release/atomesh ./atomesh-$(docker exec k3pd git -c safe.directory='*' -C /app/ATOM rev-parse --short HEAD)
# then, in the docker run below: -v $PWD/atomesh-<sha>:/zj/atomesh:ro --entrypoint /zj/atomesh instead of
# --entrypoint atomesh, and --atom-pd-concurrent after --prometheus-port 29100;
# and in the launch: WD="$WD -e ATOM_PD_LATE_KV=1" (D reads it; P ignores it)
```

- Without `ulimit -n`, cargo stops on "Too many open files".

The image's router:

```bash
docker run -d --name k3pd_router --network=host --ulimit nofile=1048576:1048576 \
  --entrypoint atomesh "$IMAGE" launch --host 0.0.0.0 --port 8100 --backend atom --pd-disaggregation \
  --prefill http://<P0_IP>:8000 --decode http://<D0_IP>:8000 \
  --prefill-policy dp_sticky --decode-policy round_robin \
  --request-timeout-secs 7200 --disable-circuit-breaker --log-level info --prometheus-port 29100
curl -s http://<ROUTER_IP>:8100/health
```

## Check

```bash
# smoke: P prefill -> UALink -> D decode
curl -s http://<ROUTER_IP>:8100/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "moonshotai/Kimi-K3", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
# the image's accuracy gate: the last line must be GATE PASS
docker exec k3pd python3 /opt/k3/gate.py http://<ROUTER_IP>:8100
# GSM8K 5-shot through the router; the runs got 0.966-0.968
docker exec k3pd bash /opt/k3/gsm8k.sh http://<ROUTER_IP>:8100 /root/.cache/logs/gsm8k
```

- **Multi-turn check (do not skip it).** GSM8K and the gate are single-turn, so they miss bugs on prefills that hit a
  cached prefix, which the agentic benchmark has on almost every turn. Send a second turn that reuses the first
  turn's prefix and compare it with the same second turn under a fresh prefix, greedy: both must read sensibly (they
  need not be identical). Also read DSpark's acceptance off D: `curl -s http://<D0>:8000/debug/mtp_stats`; the
  12-01 runs had 0.39-0.43 at k=4 (0.32 at k=6, where later draft positions accept less); a broken prefill path
  gave 0.05-0.21.
  - The 64-way probe (64 Workato conversations at once): a turn that hits the cached prefix must accept at least
    0.75× the same turn under a fresh salt.
  - Its absolute floor depends on k: 0.30 at k=4, but ~0.18 at k=6. Healthy k=6 runs read 0.26-0.28 on the cached turn
    and would fail a 0.30 floor.
- To debug a transfer, `ATOM_MORIIO_VERIFY=1` on both ends checks every received PAGE region and state slot against
  the producer's digests, stage by stage.
- Leave it off for performance runs.

## Benchmark (MLPerf Endpoints, agentic)

Set up the client once:

```bash
git clone https://github.com/mlcommons/endpoints.git <client>/endpoints && cd <client>/endpoints
git checkout -q --detach 4b385eb && UV_FROZEN=1 uv sync --frozen
# dataset: <client>/data/mlperf_agentic_inference_dataset.jsonl
```

**Measure the MLPerf Endpoints v1.0 way** (`endpoints_policies` §4.1 / §6, `examples/10_Agentic_Inference`; LLM-Booster
#578 issuecomment-7303065634). The 11-22 runs and the first 12-01 numbers used an older debug method, with 1226 / 613
trajectories, a 270 s / 194 s window, a 10-min cap and a warmup that leaked prefixes. Those numbers are not comparable
to official ones.
- **Performance window:** from the start to the moment the first user finishes its last trajectory after the
  trajectory budget is used up (`STOP_PERFORMANCE_TRACKING`). Turns issued before it count; the trajectory tail never
  does.
- **Trajectory budget:** k × 613, sized so the window meets the duration.
  - Official: ≥ 2400 s for C > 32, so c1024 9×613, c512 7×613, c192 4×613. Set
    `stop_issuing_on_first_user_complete: false`; after the window, the client finishes the trajectories for inline
    accuracy.
  - Iteration runs (~20-min window, same method and metrics): c1024 6×613, c512 4×613, c192 2×613, with the stop flag
    `true` (official optimization mode: same window and metrics, no accuracy tail; not a valid submission).
  - Budgets are estimates from 12-01's per-turn latencies; check the window length on the first run.
- **No issue cap:** the budget ends the window. `max_issue_duration_ms` is only a safety cap.
- **Warmup:** no performance-dataset samples. The salt is `blake2b(repeat_id)` + `blake2b(conversation_id)`,
  independent of seeds, so a dataset warmup replays the measured prompts and leaves their prefixes in P's cache.
  Warm the servers with other prompts, or not at all.
- **Report per point:** `system_tps` (÷ 16 for tok/s/GPU, ÷ 24 with the wide D), `e2e_avg_interactivity`, `tps_per_user` (1000 / TPOT p90),
  TTFT p90, the window length, and the inline accuracy score.
- **The stop flag changes the number a little.**
  - In the client (`4b385eb`, `metrics_table.TrackedBlock`), the window's duration runs to the completion of the last
    turn issued before `STOP_PERFORMANCE_TRACKING`, not to the stop.
  - `true` cancels the pending turns at the stop, so those last window turns finish on an emptying system.
  - `false` keeps replaying trajectories outside the window, so they finish under full load. `true` therefore reads high.
  - Example: c192 R5b (false) had its last window turn finish 255 s after the stop. Its window number is 424 tok/s/GPU,
    against a ~490 steady state.
- **The official-equivalent number without the up-to-1 h accuracy tail:**
  - Run `false` and send SIGINT to the client once every window turn has completed. The live event log is
    `/dev/shm/benchmark_cli_benchmark_*/events/events.jsonl`; the window opens at `session.start_performance_tracking`
    and closes at `session.stop_performance_tracking`.
  - The client then writes an `interrupted` report with the full performance metrics and no inline accuracy.
  - Add `settings.timeouts.interrupted_teardown_grace_s: 3600`, or the interrupt cuts the metrics aggregator's
    tokenization drain at 30 s and undercounts the output tokens.
- **The client tokenizes every output in one process after the run** (Kimi-K3 has no fast tokenizer backend): ~7 min at
  c1024, ~10 min for c192's longer window. Budget it.

The YAML below is c1024 in iteration mode.

```yaml
name: "k3pd-c1024"
version: "1.0"
type: "online"
submission_ref:
  model: moonshotai/Kimi-K3
  ruleset: mlperf-endpoints-v1.0-2026-10-C1-A
model_params:
  name: "moonshotai/Kimi-K3"
  tokenizer_name: "<model dir>/Kimi-K3"
  temperature: 1.0
  top_p: 1.0
  max_new_tokens: 8192
  streaming: "on"
datasets:
  - name: agentic_combined
    type: performance
    path: <client>/data/mlperf_agentic_inference_dataset.jsonl
    accuracy_config:
      eval_method: agentic_inference_inline
      num_repeats: 1
    agentic_inference:
      turn_timeout_s: 86400.0
      enable_salt: true
      inject_tool_delay: true
      num_trajectories_to_issue: 3678   # 6 x 613 (iteration); official: 5517 (9 x 613)
      stop_issuing_on_first_user_complete: true   # official: false
settings:
  runtime:
    max_issue_duration_ms: 120m   # safety cap only; the budget ends the window
  load_pattern:
    type: agentic_inference
    target_concurrency: 1024
  client:
    warmup_connections: 0
    max_idle_time: 0.5
endpoint_config:
  endpoints: ["http://<ROUTER_IP>:8100"]
  api_type: openai
report_dir: <results>/k3pd-c1024
```

```bash
cd <client>/endpoints && ulimit -n 524288
UV_FROZEN=1 uv run inference-endpoint benchmark from-config --config <results>/k3pd-c1024.yaml --mode perf
cat <results>/k3pd-c1024/report.txt   # divide system tok/s by 16 for tok/s/GPU (24 with the wide D)
```

## Per-point settings

`POINT` selects these in the script.

| | c1024 | c512 | c192 |
|---|---|---|---|
| D max-num-seqs per DP rank | 80 | 64 | 64 |
| D `--gpu-memory-utilization` | 0.93 | 0.93 | 0.93 |
| D front-end processes (`--api-server-count` on D0) | 4 | 4 | 4 |
| P KDA transfer slots (`state_transfer_slots`, `P_TRANSFER_SLOTS`) | 128 | 128 | 0 (#883) |
| P MoRIIO write thread (`ATOM_MORIIO_WRITE_THREAD`, `P_WRITE_THREAD`) | off | off | on (#883) |
| DSpark draft (`DSPARK_DRAFT`, both ends) | inferact | inferact | radixark (#888) |
| D DSpark draft window (`ATOM_DSPARK_DRAFT_WINDOW`, `D_DRAFT_WINDOW`) | 0 (all) | 0 (all) | 0 (all; 98304 only with inferact, #878) |
| DSpark draft tokens (`DSPARK_K`, both ends) | 4 | 4 | 4 |
| P `--max-num-batched-tokens` (`P_MBT`) | 16384 | 16384 | 4096 |
| P prefill token graphs (`P_GRAPH`, buckets `P_GRAPH_SIZES`) | off (eager) | off (eager) | on, 256-4096 (#856) |
| D partial mono (`D_MONO_DP`: K2-DP + K1-DP gate) | off | off | on (#879) |
| D lossless speculative sampling (`ATOM_SPEC_LOSSLESS_SAMPLING`, `D_LOSSLESS`) | off (#874) | off (#874) | on |
| D decode megakernel (`AITER_MEGAKERNEL`, `D_MEGAKERNEL`; needs aiter#7345) | off | off | off (A/B) |
| P layer split | 12,13,13,13,12,11,11,8 | same | same |
| P checkpoint store | 1600 images per stage | same | same |
| P kernel switches (`AITER_SITUV2_A4W4`, `AITER_FLYDSL_STAGE2_FP8`) | on | on | on |
| P FP8 prefill attention (`P_PREFILL_ATTN`) | asm | asm | asm |
| P hand-off (`P_MAILBOX`) | fabric | fabric | fabric |
| Everything else | same | same | same |

**Why P is the same at every point now.** The 11-22 runs kept the split and the P switches for c1024 because P only
queued there. Since then the P-side work is all about how fast one prefill gets through the pipeline: the mailbox
removes most of the bubble, and gyu's prefill stack on the FlyDSL path measured +18% prompt throughput and TTFT p50
−29% at c1024 (P alone) — but wrong outputs on cached-prefix prefills (#273), so the attention is on ASM until that is
fixed. TTFT p50 at c192 / c512 came down from 1.7–2.0 s to 0.99 / 1.54 s. The store with 1600 images keeps
the prefix hit up over a long run instead of trading KV for images.

### The wide D (DP16 EP16, 24 GPUs)

The 12-11 runs set these on top of `POINT`'s settings above. c96 and c32 run `POINT=c192`.

| | c1024 | c192 and below (c192, c96, c32) |
|---|---|---|
| `POINT` | c1024 | c192 |
| D DP / EP size (`D_DP`) | 16 | 16 |
| D `--max-num-batched-tokens` (`D_MBT`) | 2048 | 2048 |
| D `--gpu-memory-utilization` (`D_GMU`) | 0.86 | 0.86 |
| D max-num-seqs per DP rank (`D_SEQS`) | 80 (default) | 32 |
| D lossless speculative sampling (`D_LOSSLESS`) | on (#893: +13% at c1024 on DP8) | on (default) |
| P KDA transfer slots / write thread (`P_TRANSFER_SLOTS`, `P_WRITE_THREAD`) | 128 / off (default; needs the fabric fix below) | 0 / on (default) |
| P FP8 prefill attention (`P_PREFILL_ATTN`) | flydsl | flydsl |
| decode fusions (`K3_DECODE_FUSIONS`) | on | on (default) |
| DSpark draft (`DSPARK_DRAFT`) | inferact (default) | radixark (default) |
| DSpark draft tokens (`DSPARK_K`) | 4 | 4 at c192 / c112 / c96 (k=5 at c192: the same, #578); 6 at c64 and c32 (3.37 tokens a forward against 3.10 at k=4: at 1-4 requests a rank D's step is mostly fixed cost). k=7, RadixArk's trained block size, gave 124.3 against 125.3 at c64: +1.6% tokens a forward, +3.7% step |
| router | the image's atomesh | c64: atomesh built from this ATOM's `atom/mesh`, `--atom-pd-concurrent`, D `ATOM_PD_LATE_KV=1` ([Router](#router)) |

- `K3_DECODE_FUSIONS` defaults to on only at c192, so set `K3_DECODE_FUSIONS=1` at c1024. Of its four switches,
  `AITER_S1F_DECODE_DISPATCH` does nothing at EP16: its table (`s1f_ctl._S1F_DECODE_DISPATCH`) has one key, Kimi-K3 at
  EP8 (top-k 16, hidden 3584, 112 experts a rank); an EP16 rank has 56.
- `D_SEQS=32` at c192 and below: c192 spreads ~12 users over a rank, and fewer graphs start D faster (with the
  RadixArk draft, graph capture takes ~9 s a graph).
- **c64 ran ROCm/ATOM#4452.** D's push asks go out as soon as their step's forwards are done instead of at the next
  engine step: D's gate 20.8 → 15.9 ms mean, the whole hand-off 100 → 81 ms with the rebuilt router (#578).
  - P's push write time still grows with the PP stage (stage 0 → 7: 3.3 → 42.3 ms mean at c64, for ~0.9 MB each);
    the cause is open.
  - k=7 at c64 is above; k=8 drafts past the draft's trained block (RoPE-extrapolated) and was not run.
- **P's transfer slots need the MoRIIO fabric fix** (`atom/kv_transfer/disaggregation/moriio/moriio_connector.py`,
  in this recipe's code since 12-11). On `k3-455-dev` @ `b8c1d8886`, the fabric registration did not set
  `_has_transfer_slots`.
  - So a push from a transfer slot did not wait for the copy that fills it, and D received the KDA state of the
    slot's previous request.
  - With c1024's 128 slots, GSM8K was 0.1403: replies solved a few-shot example, or continued another conversation.
    The one-request checks passed, and the 64-way probe's turn-1 acceptance was 0.270.
  - With the fix, the same settings give 0.9666 (turn 1: 0.480). Points that run `P_TRANSFER_SLOTS=0` (c192 and below)
    never staged through the slots.
- **The slots cost c1024 ~1.9 s of TTFT on the wide D.**
  - A transfer slot is filled by a copy that rides the next micro-batch down the pipeline, and each stage pushes only
    once its own copy has landed.
  - At c1024 a P stage takes ~0.2 s per 16K-token chunk, so the copy reaches stage 7 ~1.6 s after the prefill ends.
    P's push wait, p50 per stage: 4, 372, 721, 965, 1,159, 1,319, 1,450, 1,642 ms.
  - D's wait for the push was 1.94 s p50 (`ATOM_REQUEST_LOG`, D0's ranks), against 132 ms at c192 without slots.
  - The slots exist for DP8, whose D is full at c1024: 640 seats for 1,024 users (#632). The wide D peaked at 538 of
    1,280 seats, so `P_TRANSFER_SLOTS=0 P_WRITE_THREAD=1` may serve c1024 better there. That A/B is still to run.

## Ports

| what | where |
|---|---|
| P API / D API / router | `<P0>:8000` / `<D0>:8000` / router host `:8100` |
| P sockets (multi-node PP, from master port 29500) | 29600–29633: engine sockets on `<P0>`, stage channels on each stage's tray; TCPStore 29700 on `<P0>` |
| D sockets (multi-node DP, from master port 29500) | 29600–29623 on `<D0>` (29600–29647 with the wide D: 3 a rank); TCPStore 29700 on `<D0>` |
| MoRIIO side channels | P stage s: `6301 + s` on its own tray; D DP rank r: `6301 + r` on its own tray (up to 6316 with the wide D) |

- P and D sit on different trays, so equal port numbers do not collide.
- If they ever share a tray, move one instance's ports and its `handshake_port` out of the other's range.

## Stop

```bash
# each tray: SIGTERM only this container's server processes (--pid=host), SIGKILL after 45 s if needed
P=$(docker top k3pd -eo pid,args | awk '/openai_server|ATOM::/ {print $1}' | paste -sd' ')
[ -z "$P" ] || docker exec k3pd kill -TERM $P
docker rm -f k3pd_router
# after a crash or kill -9, clear half-written caches before the next start
docker exec k3pd sh -c 'rm -rf /root/.triton/cache /root/.cache/atom /root/.cache/comgr /tmp/torchinductor_root /tmp/aiter_configs'
```

After a code change, clear at least `/root/.cache/atom` before the restart: a stale compile cache fails silently.

## Tools

[`recipes/455-k3/`](455-k3/README.md) has the stdlib-only scripts used with this recipe.
- `accept_probe.py`: the 64-way DSpark acceptance probe.
- `multiturn_check.py`: the multi-turn check.
- `warmup_synth.py`: a synthetic warmup with no dataset samples.
- `window_watch.py`: the official-equivalent false-mode number without the accuracy tail.
- `pd_sampler.py` / `pd_sampler_report.py`: a read-only time series of P's and D's queues, P's hand-off backlog, D's KV,
  preemptions, step time, DSpark and power.
- `p_log_report.py`: P's micro-batches and KDA state-slot occupancy from its log.

## Where this differs from the runs, and what to watch

- **`AITER_MEGA_S1F`.** The 11-22 runs had S1F off: the 1119 aiter crashed with `hipErrorInvalidValue` (#722).
  - The 1126 image carries the fix (#8189 + #8483, the newer #8189 with tile_m 128 on 5..8 ranks). Aggregated DP8 EP8 on
    the 1126 image against 1120 (S1F off): decode forward per step −2.0% (24 sequences a rank, 8K context), −3.5%
    (24, 32K), −7.9% (8, 32K), with the MLA PS1 work (#8736) included. Not yet behind P.
  - If D fails at startup with `hipErrorInvalidValue` or `compact plan needs ... LDS`, set `AITER_MEGA_S1F=0`.
- **P with both the fabric mailbox and the MoRIIO producer** ran together on 12-01 (all three points). Both use mori in
  the same processes. If P fails to start or a fabric hop never completes, run `P_MAILBOX=tray` (the pp3 -> pp4 hop
  back on NCCL, the in-tray hops stay on the mailbox), then `off`. The fabric hop needs the PP group to be the whole
  world, which P's instance is.
- **Boot batches.** See [Host preparation](#host-preparation-all-four-trays): every fault on 11-28..12-01 came from
  trays booted or loaded at different times; `tools/pp_fabric_probe.py` checks P's pair before a run.
- **First-use JIT stalls.** Even with warm disk caches, each P stage still loads 4-6 kernel specializations for the
  first time per run (~0.35 s each). Measure after a warmup round of other prompts, never on the first minutes of a fresh server.
- **gyu's prefill stack switches** (both default on): `ATOM_MLA_CHUNK_CARRY` (0 = merge chunks with
  `merge_attn_states` again) and the causal FMHA grid launch. Use them to bisect a P accuracy problem. On 12-01 the
  FlyDSL FP8 prefill path gave wrong outputs on cached-prefix prefills and ASM fixed it (#273); try
  `P_PREFILL_ATTN=flydsl` with `ATOM_MLA_CHUNK_CARRY=0` next to see whether carry_state alone is the cause.
- **A tray crash can leave half-written caches** in the container. One left a 0-byte tiktoken cache entry and every
  later start died in the tokenizer; the script now turns that cache off (`TIKTOKEN_CACHE_DIR=`). After a crash, also
  clear the caches listed under [Stop](#stop).
- **`ATOM_ENABLE_PREFILL_DELAYER=0` on D** is new. On main-based ATOM, the default-on delayer deadlocks aggregated
  DP8 EP8. The runs' tree may not have had it.
- **`ATOM_MEGA_MASK_PAD_ROWS=1`** was set on D in the runs. Nothing on this branch reads it, so the script leaves it
  out.
- **The PP checkpoint store** is on by default here under PP, with a share of 0.5. The script sets 0.75, as the runs
  did. ROCm/ATOM#3694's head makes the store opt-in, so keep setting the share explicitly.
- **D at c1024 runs out of KV once P is unblocked** (LLM-Booster #864).
  - D's KV is 16.7 KB per token (MLA 13.8 KB + the DSpark draft 2.9 KB), ~4.2M tokens per rank at 0.92.
  - The agentic contexts grow during a run (26K → 46K tokens in R6), so a rank fits ~160 sequences at the start but
    ~89 at the end of a 22-min window, and ~56 at the ~75K of a 40-min window.
  - At 96, D's KV reached 92% after ~15 min and D started preempting. A preempted PD request is re-prefilled on D in
    full (no KDA checkpoint on D), and EP stalls the other ranks: step 90 → 160-210 ms, throughput halved.
  - Keep `--max-num-seqs` below the KV wall (80 with gpu-mem 0.93 at c1024). The real fix, KV-aware admission and
    re-pulling from P instead of re-prefilling, is #864.
- **Lossless speculative sampling is off by default** (`ATOM_SPEC_LOSSLESS_SAMPLING`).
  - Without it, DSpark at temperature 1.0 drafts the argmax and accepts only when the target samples the same token, so
    a position is accepted with probability p(argmax).
  - With it, the draft samples from q and the verify accepts by min(1, p/q), resampling from max(0, p − q). The output is
    the same distribution and the acceptance is 1 − TV(p, q). The Inferact draft is distribution-distilled, so q ≈ p.
  - The K3 draft verifies its sampled drafts as one block (`lossless_block_verify`), as the DeepSeek-V4.1 draft does.
  - On at c192 here. At c1024 it is untested: check D's KV and step time at 80 seqs.
- **D's single API process saturates at c1024.** It reads, templates, tokenizes and streams every request: `/health`
  took 3.8 s, and every hand-off waited for it, which held P's KDA slots. `--api-server-count 4` cut `/health` to 1-2 ms.
- **P's KV pool (~40M tokens) is enough for ~20-30-min windows** (P's prefix hit stayed 96-97% to the end), but not
  for an official ≥ 40-min c1024 window. The live contexts reach 75-80M tokens and LRU collapses (#813).
  - Fix it with an eviction policy that keeps a stable subset of sessions, and a host-DRAM tier (#855).
  - Lending D's HBM (#863) helps less: D's own KV fills up at the same time.
- **The torch profiler on P** crashed the process after a few minutes (glibc heap corruption or SIGSEGV). Profile D
  only.
- **A cross-tray 4-rank group** (TP, DP or EP of 4 split over two trays) needs `ATOM_ENABLE_GLUON_FUSED_AR=0`.
  aiter otherwise builds a Gluon all-reduce whose IPC cannot cross trays. DP8 EP8 and PP8 × TP1 do not hit this.
- **The old warmup leaked prefixes.** A dataset warmup replays the measured prompts whatever its seeds (the salt does
  not depend on them), so warm with other prompts ([Benchmark](#benchmark-mlperf-endpoints-agentic)).
- **24 GPUs, the wide D** (1P1D, D = DP16 EP16 on four trays) is covered since 12-11 (`D_DP=16`). **32 GPUs** (2P1D,
  D = DP16 EP16) is not.
