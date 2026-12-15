---
name: analyze-decode-overlap
description: Compare RapidServe decode kernels that ran alongside a prefill forward against those that ran solo, grouped by batch size. Use when the question is "why is decode slower under rapidserve", "what does prefill cost decode", "which kernels degrade when prefill overlaps", or when A/B-ing an MoE transport (MoRI / RCCL / DP fallback) or `--disagg-constrained` under rapidserve. Produces a per-regime, per-batch-size kernel table. Do NOT use for whole-cluster perf triage (use capture-trace), crashes (debug-agent-locate-kernel) or wrong outputs (dump-bisect-debug).
version: 1.0.0
scope: ATOM RapidServe (`--enable-rapidserve`) decode traces on AMD ROCm
last_updated: 2026-12-15
---

## What this answers

A rapidserve decode step runs either **solo** (no rank in the decode group is
mid-prefill) or **overlapped** (a prefill forward is running on the same GPUs).
They can differ by 3-5x. This skill splits a trace by that bit and tells you
*which kernels* carry the difference.

Do NOT use it to compare two different runs' absolute numbers — see
[Comparability rules](#comparability-rules). The regime split is a *within-run*
comparison and that is where its value is.

## Prerequisites

The build must stamp the regime on each decode step. `DecodeEngineCore`
`_process_engine_step` sets `scheduled_batch.prefill_overlap = group_busy`, and
`build_run_label` emits it as `ov=1` / `ov=0`:

```
decode[bs=117/128 tok=819 d=117 spec=6 sqsq=4683 sqsk=28000000000 sk=4000000 ov=1]
```

- `ov=1` overlapped, `ov=0` solo, **field absent** = nobody stamped it (not the
  same claim as `ov=0` — a trace with no `ov=` is not a trace of solo steps).
- `sk=` (sum of KV lengths) requires `ATOM_ENABLE_DETAILED_ANNOTATION=1`.
  **Always set it.** Without `sk` you cannot tell contention from context drift
  and the comparison is not interpretable.

Quick check that a trace is usable:

```bash
zcat <trace>.gz | head -c 2000000 | grep -o 'decode\[[^]]*\]' | head -3
```

## Capture

Two paths. **They need different flags and mixing them yields an empty trace
directory** — dirs created, zero `.gz` files. That failure is silent.

### A. Whole run (every iteration)

```bash
ATOM_ENABLE_DETAILED_ANNOTATION=1 \
  bash scripts/start_atom_server.sh "$MODEL" 8 8000 \
    --enable-rapidserve --torch-profiler-dir profiler_traces/<run> $EXTRA_ARGS

bash scripts/run_benchmark.sh "$MODEL" 8000 $ISL $OSL $CONC 1 1
#                                                            ^ ^
#                                            PROMPT_MULTIPLIER PROFILE=1 (required)
```

Leave `ATOM_RS_PROFILE_REGIME` **unset**. Large trace (~125 MB gz, ~11M events
per rank at `CONC*1`); keep `ATOM_PROFILER_MORE=0`.

### B. Bounded window (gate-driven)

```bash
ATOM_RS_PROFILE_REGIME=any ATOM_RS_PROFILE_ITERS=80 \
ATOM_ENABLE_DETAILED_ANNOTATION=1 \
  bash scripts/start_atom_server.sh "$MODEL" 8 8000 \
    --enable-rapidserve --torch-profiler-dir profiler_traces/<run> $EXTRA_ARGS

bash scripts/run_benchmark.sh "$MODEL" 8000 $ISL $OSL $CONC 1 0
#                                                            ^ PROFILE=0 — the gate drives it
```

`any` captures consecutive steps spanning both regimes — prefer it. `solo` /
`overlap` filter and close the window on a regime flip. Watch the log:

```
[rs-prof] armed: mode=any iters=80 skip=5 windows=1 dir=...
[rs-prof] window OPEN mode=any first_step=solo iters=80 trace=rs_any_dp0
[rs-prof] window CLOSE mode=any captured=80/80 (solo=53 overlap=27) reason=budget
```

`(solo=N overlap=M)` tells you whether you sampled both — `overlap=0` means
raise `ITERS`. If you see `armed ... but no window yet: no decode rank has
decode work`, decode is idle during the regime you asked for; use `any`.

### Where traces land

Two rewrites stack: `DisaggCoreManager` adds the role/pair dir, `ModelRunner`
adds the rank dir.

| topology | decode trace path |
|---|---|
| paired (`--enable-dp-attention`) | `<dir>/decode<k>/dp<k>_tp0/*.gz` |
| symmetric | `<dir>/decode/rank_<r>/*.gz` |

**Not** `rank_0` under the paired topology — paired sets `data_parallel_size =
n_pairs`, which selects the `dp<N>_tp<R>` naming.

## Analysis

```bash
python3 tools/split_trace_by_regime.py <decode-trace>.pt.trace.json.gz --top 10
```

~25-30 s per 125 MB trace. Pass several ranks at once to pool them; the glob
`decode*/dp*/*.gz` deliberately excludes the `capture_traces/` subdir.

Output: one row per `(regime, graph_bs)` with step count, GPU busy time, kernel
sum, kernel count and mean `sk`; `--top N` adds the costliest kernels per group.

## Comparability rules

Apply these before believing any number.

1. **Group by CUDAGraph batch size, not scheduled.** `bs=117/128` replays the
   128-wide graph; 117 and 124 run identical kernels. The tool does this. Note
   `tools/parse_trace.py`'s `bs=(\d+)` extracts the *real* batch (117) — not
   the number that predicts cost.
2. **Require matched `sk`.** Compare rows only where mean `sk` is within ~5%.
   A bs row whose solo/overlap `sk` differ by 15% is measuring context, not
   overlap.
3. **Require sample counts.** Prefer batch sizes with 100+ steps on both sides.
4. **Check the exclusion note.** The tool drops steps with no GPU annotation
   and reports them. 13-20% is normal, concentrated in solo at low `bs`.
   If one group is mostly excluded, that row is noise.
5. **Drop the first captured step** of a gate window (kineto start + the
   blocking RPC are inside it).
6. **Drop the last `ov=0` step before each `ov=1` run.** The tick that
   *dispatches* a prefill batch still reduces `busy=False`, so it is stamped
   solo while prefill spins up. Under `any` there is one per transition.

## Reading the result

The diagnostic signature is the **gradient across kernel classes**, not any one
number:

| class | typical overlap/solo | meaning |
|---|---|---|
| MoE dispatch/combine (or AG/RS) | 4-9x | blocking at a cross-rank barrier |
| small bandwidth/occupancy-bound | 2.5-5x | starved of CUs |
| large MFMA GEMMs | 1.6-2.1x | just losing CUs proportionally |

Collectives far above the GEMMs means **waiting**, not transport cost — the
kernel count and `sk` are identical, so no extra work is being done. That
diagnosis predicts the fixes: reducing bytes (transport swap) helps little;
reducing skew (CU masking, barrier removal) helps.

If every class degrades roughly equally, it is plain contention and the CU
split is the lever.

### Identifying the transport from kernel names

| transport | kernels | kernels/step |
|---|---|---|
| DP fallback ("mode 3") | `aiter::allgather_vec<bfloat16,8>`, `aiter::reduce_scatter_split_first_dim` | ~2450 |
| MoRI v1 | `EpDispatchIntraNodeKernel_bf16`, `EpCombineIntraNodeKernel_bf16_nop2p` | ~2390 |
| RCCL | `ncclDevKernel_Generic_1` (122/step) + `at::native::elementwise_kernel_manual_unroll` (366/step) | ~3060 |

CU masking is **not** visible in the label. Infer it by comparing absolute
dispatch/combine time against a known unmasked run, or track it out of band.
Adding a `cu=` field to `build_run_label` would fix this.

## Calibration (DeepSeek-V4-Pro, 8x gfx950, paired rapidserve, bs=13)

Measured with this method; use as a sanity range, not as targets.

| config | solo | overlap | penalty | overlap seq/ms |
|---|---|---|---|---|
| DP fallback | 79.8 ms | 250.2 ms | 3.14x | 0.05 |
| MoRI | 73.7 ms | 203.6 ms | 2.76x | 0.06 |
| MoRI + `--disagg-constrained` | 63.2 ms | 199.0 ms | 3.15x | **0.07** |
| MoRI, no prefix caching | 71.7 ms | 211.6 ms | 2.95x | 0.06 |
| RCCL | 92.4 ms | 301.4 ms | 3.26x | 0.04 |

Solo is ~60 ms/step across all configs — if yours differs wildly, suspect the
capture, not the config. Prefix caching + session affinity made no measurable
difference to decode.

## Pitfalls

- **Do not point this at a prefill trace.** Prefill runs eager under
  rapidserve, and kineto emits only a ~1 ms stub `gpu_user_annotation` against
  a ~199 ms CPU span. Any GPU time derived this way is wrong by two orders of
  magnitude. Decode is fine — CUDAGraph replays project properly.
- **Attribute kernels through the GPU annotation window, not the CPU span.**
  A `record_function` range closes when the *launches* are done; the kernels
  run after it. Timestamp-containment on the CPU span returns ~0.
- **`sk=` is a suffix of `sqsk=`.** A bare `sk=(\d+)` regex matches inside
  `sqsk=28000000000` and silently reports the attention product as the KV sum —
  plausible-looking and four orders of magnitude wrong. Anchor with `\b`.
  (The shipped tool does; a hand-rolled parser is the risk.)
- **`dummy_decode[` is not `decode[`.** Rapidserve emits many DP-sync dummies.
  Anchor on `^decode\[`.
- **The GPU projection shares the CPU annotation's `name`.** A step list that
  does not exclude `cat == "gpu_user_annotation"` counts every step twice.
- **Closing a gate window exports synchronously** — seconds of engine stall,
  visible as a latency spike in the run being profiled.
- **A window open at shutdown is flushed** (`_flush_profile_window_at_exit`),
  but only on a clean exit. `kill -9` loses it.

## Source files

| file | role |
|---|---|
| `tools/split_trace_by_regime.py` | the analysis tool |
| `tests/test_split_trace_by_regime.py` | its tests (kineto-shaped fixtures) |
| `atom/model_engine/run_labels.py` | `ov=` field in the label taxonomy |
| `atom/model_engine/engine_core.py` | `_maybe_profile_window`, the `ov=` stamp |
| `atom/utils/envs.py` | `ATOM_RS_PROFILE_*`, `ATOM_ENABLE_DETAILED_ANNOTATION` |
| `docs/environment_variables.md` | "RapidServe regime-gated profiler window" |

## Cross-references

- [[capture-trace]] — general trace capture; this skill is the rapidserve
  regime-aware specialisation
- [[run-atom-workload]] — driving the workload under the trace
- [[atom-patterns]] — rapidserve topology and the decode/prefill split
