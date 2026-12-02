# Kimi-K3 D: IOD-local MoE weights, A/B

LLM-Booster #875. On gfx1250 (SPX + NPS1) every 16 KiB granule is homed on one of two IODs. `AITER_MOE_LOC=1` re-lays
the MXFP4 MoE weights and their scales in their own storage at load time, so that each workgroup streams from its own
IOD. It adds no memory (a placement holds one weight's copy while it runs, then frees it). On DSv4.1 DEP4 it gave
TPOT −4.0% at c128 and −6.9% at c512 (ROCm/aiter#8728).

## Code

- **aiter:** `k3-455-dev` plus ROCm/aiter#8728 (placement, placed TDM loads, the S1F stage-1 per-domain queues),
  #8997 (S1F per-XCC GEMM1 queues on placed W1 at decode tiles), #8880 (the compact-plan hist tag race behind the S1F
  spin trap 0x1016), and the bench's `--act situv2` / `--max_tpr` / `--recv_bound` / `--sim_ep`.
- **ATOM:** `k3-455-dev` plus the ROCm/ATOM#3144 hook. `Mxfp4MoEMethod` places W13 / W2 after it shuffles them. This
  is the method D's `ATOM_MORI_V2=1` MegaMoE path reads from (`MoriV2ModularKernel` hands `layer.w13_weight` etc. to
  `MegaMoEGfx1250`). It skips placement under `ATOM_USE_TRITON_MOE_DECODE` and EPLB, which read the weights another
  way. `--moe-backend mega` (`MegaMxfp4MoEMethod`) builds its own `_mega_*` copies and is not placed.
- **Branches:** aiter `zejun/k3-455-dev-1201-iod` (the above) and ATOM `zejun/k3-455-dev-1201`.
  - aiter `zejun/k3-455-dev-1201` carries the decode megakernel (ROCm/aiter#7345, LLM-Booster #865) instead.
  - The two do not combine yet: #7345 and #8728 conflict in 21 hunks of the S1F / GEMM builder (each adds its own
    builder arguments and placed-weight plumbing). A/B them on separate builds, and combine them once both pay.
- **Install:** `install_branches.sh` in the K3 container. It fetches aiter `zejun/k3-455-dev-1201-iod` and ATOM
  `zejun/k3-455-dev-1201` (or `AITER_REF` / `ATOM_REF`, or `AITER_SRC` / `ATOM_SRC` from a git bundle), and clears
  `/root/.cache/atom`.

## What it covers on K3, and what it does not

- **gate_up (W13, N 6144, K 3584): placed.** The S1F stage 1 reads it placed (`_xq_loc` below tile_m 128, `_loc` at
  128), and so does an unfused GEMM1 (`_bp1g2`, plus the domain schedule `_ls1`).
- **down (W2, N 3584, K 3072): not placed.** aiter lays W2 out for 512×128 tiles, which needs N % 1024 = 0. K3's hidden
  3584 is not, so aiter warns `weight (112, 3584, 1536) stays unplaced` on every layer, and the fused-scatter GEMM2
  runs as today. A 256×256 W2 layout would fit K3; that is follow-up work in aiter.
- **Compact dispatch, plan and combine** read no weights. #8880 fixes the plan's tag race; it has no switch.
- **An unfused GEMM1 on placed W13 runs the placed tiling** (256×256 or 128×512), not its CSV tile. That GEMM1 is a
  step S1F does not take: prefill, or a receive bound over 4096. Retune it with placement on (issue scope 1).

## Switches (D only; P stays as it is)

| variable | values | what |
|---|---|---|
| `AITER_MOE_LOC` | `0` (default) | Nothing is placed. |
| | `1` | Place W13 / W2 at load. The grouped GEMMs run the domain-parity schedule. |
| | `2` | Placed, with the remote-only control schedule. |
| | `3` | Placed, with the stock schedule. |
| `AITER_MEGA_S1F_XCC_QUEUE` | `auto` / `0` / `1` | S1F per-XCC GEMM1 queues. In auto (#8997) they are on for placed W1 below tile_m 128. |
| `AITER_MEGA_S1F_LOC_QUEUE` | `auto` / `0` / `1` | Keeps the queues on placed W1 domain-aware. |
| `AITER_MOE_LOC_PW` | default 4 × CUs | Workgroups of the placed grouped GEMM's schedule. |

- **Pass them to D's trays only:** `docker exec -d -e POINT=$PT -e AITER_MOE_LOC=1 k3pd bash -c '...k3pd_server.sh D 0...'`.
- **Keep the rest as the recipe has it:** `ATOM_MONO_ENABLE=0`, `ATOM_USE_TRITON_MOE_DECODE=0`, no EPLB. K3's mono K2
  and the Triton decode views read the expert weights in the stock layout.
- **Check it is on.** D's log must say `MoE IOD placement (AITER_MOE_LOC=1), first layer: W13 placed, W2 unplaced`.
  aiter must print no `stays unplaced` warning for `(112, 6144, 1792)`. Such a warning means a W13 was not placed:
  its storage was not 64 KiB aligned, or the probe refused it.

## Plan

1. **Kernel A/B** (`bench_k3_moe_iod.sh`, idle GPUs):
   - Arms `loc0` / `loc1`, at 64 / 128 / 192 / 256 / 400 tokens a rank.
   - `MODE=ep4sim` runs one tray: `-e 448 --sim_ep 8`, which gives EP8's 112 experts a rank and EP8's bound, tiles
     and S1F verdict.
   - `MODE=ep8` runs real EP8 over two trays.
   - Optional arms: `loc1g` (#8728 without #8997) and `loc1xq` (per-XCC queues also at 400 tokens).
   - Report: us / layer, S1F stage 1, gate_up and down per layer, power, clock, MEGA-CHECK and the logits against
     loc0 (`report.md`).
2. **D trace, LOC 0 vs 1, c192 and c1024 steady state.**
   - Capture it with `curl -X POST http://<D0>:8000/start_profile`, ~20 s, then `/stop_profile`. The traces land in
     `/root/.cache/torch_profile` on both D trays.
   - Read only graph-replayed decode steps (#738).
   - Per layer, take: `s1f_stage1_*` (stage 1), `mxfp4_tdm_*_K3584*` (gate_up, unfused steps), and
     `mxfp4_tdm_*_K3072*_ep*` (down).
   - Post four states: placement off / on, each before and after a K3 retune with placement on.
3. **1P1D at c192 and c1024, v1.0 method** (`../../455-k3-recipe.md`, LLM-Booster #578).
   - Use the same build and the same day for both settings, and alternate the order (off, on, on, off).
   - Restart D between settings, and clear `/root/.cache/atom`.
   - Report `system_tps` / 16, interactivity, TPOT p50 / p90 and TTFT p90.

## Pass criteria

- **Gate:** `GATE PASS`.
- **GSM8K:** 5-shot through the router, on par with 0.966–0.968.
- **Bench accuracy:** `MEGA-CHECK ... PASS` for every arm and token count. The default tolerance was calibrated on
  SiLU. If loc0 and loc1 both miss it with the same `logits_diff`, the cause is SiTUv2, not placement. Then set
  `BENCH_ARGS="--logits_tol <x>"` for both arms.
- **Logits equal with LOC off and on.**
  - In the bench, the report must read `bitwise` against loc0. Decode runs S1F on fixed 256×256 GEMM1 tiles, and W2 is
    not placed, so placement changes where the bytes sit but not the math.
  - On D, greedy completions of a fixed prompt set must be identical between LOC 0 and 1. A step off S1F (prefill,
    or a receive bound over 4096) runs GEMM1 on another tile and may differ in the last bits.

## Log

- **GPU power and GFX clock, every run.** D sits at its ~2.5 kW cap (R7 / R5b: p50 2,491–2,497 W). Fewer cross-IOD
  reads may show up as a higher clock at the same power, not as a faster kernel.
  - The bench records them (`AITER_SMI_MONITOR`, `SMI_S` seconds a run).
  - In 1P1D, use `../pd_sampler.py` with the D exporters, or `amd-smi metric -p -c` at 1 s on each D tray.
- **Placement cost at load:** the time from load start to `/health`, LOC 0 vs 1. It is paid once, at startup.
- **The kernel names in the trace.** They show which path ran: `_xq_loc` / `_loc` / `_locg` on S1F, and `_bp1g2` /
  `_ls1` on the grouped GEMMs.
