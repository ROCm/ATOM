---
name: run-agentic-benchmark
description: Run the agentic workload on ATOM — either the official InferenceX AgentX replay via AIPerf (real multi-turn traces, ~135k prefix-cacheable prompts) or the agentic-SHAPED synthetic approximation via run_benchmark.sh (long ISL, short OSL, high concurrency). Use when asked to "run the agentic benchmark", "跑 agentic", reproduce InferenceX numbers, or measure a change under agentic traffic. Covers the DP-attention and rapidserve variants the recipes omit, and what to collect for later analysis. Delegates start/stop/drain orchestration to run-atom-workload; use that directly for GSM8K, plain ISL/OSL benchmarks or simple_inference.
version: 1.0.0
scope: ATOM on AMD ROCm, DeepSeek-V4-Pro class models, 8×MI355X
last_updated: 2026-12-21
---

## Two different things are called "agentic"

Pick deliberately — they answer different questions and are not comparable.

| | A. InferenceX AgentX (AIPerf) | B. Agentic-shaped synthetic |
|---|---|---|
| client | `aiperf profile --scenario inferencex-agentx-mvp` | `scripts/run_benchmark.sh` |
| data | real traces, `semianalysis_cc_traces_weka_062126` | random tokens |
| prompts | ~135k tokens, highly prefix-cacheable, multi-turn | ~7k, no reuse between requests |
| exercises | prefix-cache retention, session routing, long-context prefill | batching, decode throughput, overlap |
| comparable to | the public InferenceX dashboard | only your own prior runs |
| duration | 3600 s per cell | minutes |

**B is not a substitute for A.** With random prompts there is no prefix reuse,
so prefix caching and session affinity do nothing — a measured run showed
disabling both changed decode by <3%. If the question is about caching or
routing, you need A.

Use B for iterating on kernels, transports or scheduling, where you want a
long-ISL / high-concurrency load quickly and only compare against your own
baseline.

## Path B — agentic-shaped synthetic (fast iteration)

Orchestration is [[run-atom-workload]]'s 5-step flow; this skill only supplies
the shape.

```bash
bash scripts/run_benchmark.sh "$MODEL" 8000 7392 923 128 10 0
#                                           ISL  OSL  CONC MULT PROFILE
```

`NUM_PROMPTS = CONC * MULT`. Results land in `/app/logs_claude/` as
`vllm-infqps-concurrency<CONC>-<model>-<date>.json` plus `benchmark.log`
(overwritten each run — copy it if you care).

Reference shape, measured on V4-Pro + rapidserve + DPA8:

```
ISL≈7392  OSL≈923  CONC=128  NUM_PROMPTS=1280
duration 291 s   output_throughput 4058 tok/s
mean_ttft 8531 ms   median_itl 51.2 ms   accept_length 6.33
```

Sweep several concurrencies with
`bash scripts/run_benchmark_sweep.sh MODEL PORT ISL OSL "48 128 256"`; per-step
logs go to `$SWEEP_DIR/c<CONC>.log`, summary to `$SWEEP_DIR/summary.txt`.

## Path A — InferenceX AgentX replay (the real thing)

Commands are maintained in `recipes/DeepSeek-V4-Agentic-InferenceX.md` — copied
from a CI run, not written by hand. **Read that file rather than this one for
the server/client args**; what follows is only what is easy to get wrong.

- `recipes/DeepSeek-V4-Agentic-Benchmark.md` is explicitly **outdated** (its own
  header says so: predates MTP, FP4 index cache, `--cudagraph-mode FULL`). Its
  cross-engine comparison still stands; its commands do not.
- Concurrency bands are contiguous, not overlapping: **TP for 1/2/8/16, DP
  attention for 48+**. They differ by `--enable-dp-attention --enable-tbo` plus
  four `ATOM_DP_*` vars and nothing else.
- AIPerf is pinned to the SemiAnalysis fork 0.12.0 at `754356e9`. Do not track
  upstream master.

### `ATOM_DP_SESSION_AFFINITY=1` is mandatory under DP attention

Not a tuning knob. Without it a conversation's turns land on different DP ranks,
so the prefix KV one turn wrote sits on a rank the next turn never reaches, and
the entire workload degrades to cold prefill. An agentic trace is nothing but
multi-turn sessions. The client must also send the id:

```bash
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
```

### Use `--agentic-warmup-grace-period`, not `--warmup-grace-period`

The plain flag is inert for agentic scenarios (it requires `--warmup-duration`,
which an agentic run never sets), so the barrier waits indefinitely. The
reference scripts pass the plain one; the recipe documents the divergence.

### Timeouts are load-bearing

`AIPERF_HTTP_TCP_USER_TIMEOUT=900000` and
`AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300` are what let a long replay finish at
all. At concurrency 512, `--warmup-requests-per-lane 10` takes hours.

## RapidServe variant (not in any recipe)

Neither recipe covers `--enable-rapidserve`; the CI configs are plain TP/DPA.
Add to the DP-attention server command:

```bash
--enable-rapidserve --enable-expert-parallel --all2all-backend high-throughput
--disagg-constrained          # best measured config; see the calibration below
```

Known-good additions, all measured on this workload:

| flag | effect |
|---|---|
| `--all2all-backend high-throughput` (MoRI) | +23% overlapped decode vs the DP fallback |
| `--disagg-constrained` | +35% overlapped decode; the only lever that moves the collectives |
| `--all2all-backend rccl` | **−16%** — worst of five configs, do not use |
| `ATOM_MORI_INTRANODE_LL=1` | best solo step time, slightly worse overlapped |
| `ATOM_MORI_EP_BLOCK_NUM=16` | −8.7% solo, +3.1% overlapped — leave unset |

RapidServe is **not in CI at all**, so treat any rapidserve run as unvalidated
against the reference numbers.

## Collect this, or the run is not reusable

Three artifacts. The benchmark JSON alone cannot explain a regression.

**1. The server log.** Contains the two things that explain scheduling
behaviour:

```bash
grep "PrefillDelayer stats" server.log | tail -1
```

```
total=7000 fire_fill=99 fire_stall=198 fire_ttft=0 fire_kv=0 fire_partial=15
fire_nodecode=257 fire_queue_ms=0 fire_vacuous=10 hold=6421 (hold_rate=91.73%)
```

`fire_fill` is the *designed* release (the batch reached `target_fill`).
Everything else is a give-up path. On a healthy run `fill` should dominate; the
reference run above had it at **17%**, with `nodecode` (44%) and `stall` (34%)
carrying the rest — i.e. the coalescer was being driven by an empty decode
pipeline, not by batch assembly.

**2. Cross-rank raggedness**, from the same log. Batch ids repeat once per DP
rank, so group by id:

```bash
grep -oE "prefill batch [0-9]+ dispatched \([0-9]+ chunk\(s\), [0-9]+ tokens\)" server.log
```

Reference run, 504 fully-reported steps: **median 12.3× token spread across the
8 ranks** (median max−min = 14,208 tokens; range 1 → 16,384), but only **2.2×
time spread**, because prefill time is sublinear in tokens (~1.2 s floor;
<1k tok → 1263 ms median, 16k+ → 2702 ms). **24% of prefill rank-time is spent
idle at the step barrier.**

Decode `iter` lines carry **no rank id**, so cross-rank decode spread cannot be
attributed from the log — bucket by second as an upper bound and say so.

**3. Traces**, if the question is about kernels. See
[[analyze-decode-overlap]] — capture with `ATOM_RS_PROFILE_REGIME=any` and
`ATOM_ENABLE_DETAILED_ANNOTATION=1`.

## Pitfalls

- **`PROFILE=1` and the gate are mutually exclusive.** `run_benchmark.sh`
  position 7 drives `/start_profile`; the rapidserve gate drives itself. Setting
  both, or neither when you wanted a trace, yields an empty trace directory —
  silently. See [[analyze-decode-overlap]].
- **Don't compare B against the InferenceX dashboard.** Different data,
  different prompt lengths, no prefix reuse. Only A is comparable.
- **`--max-num-seqs` is `CONC * 2`** in the reference server commands. Carrying
  over a value from a different concurrency silently changes admission.
- **`benchmark.log` is overwritten every run.** Copy it before the next one.
- **Prefix caching and session affinity are measurable only on path A.** A
  measured A/B on path B found no decode-side difference; do not conclude they
  are useless from a synthetic run.

## Source files

| file | role |
|---|---|
| `recipes/DeepSeek-V4-Agentic-InferenceX.md` | **authoritative** server + AIPerf commands |
| `recipes/DeepSeek-V4-Agentic-Benchmark.md` | outdated commands, valid cross-engine comparison |
| `scripts/run_benchmark.sh` | synthetic client (`atom.benchmarks.benchmark_serving`) |
| `scripts/run_benchmark_sweep.sh` | concurrency sweep + summary table |
| `.github/benchmark/models.json` | CI source of truth for server args |
| `atom/model_engine/prefill_delayer.py` | the stats line and its fire reasons |

## Cross-references

- [[run-atom-workload]] — the start/drain/stop orchestration this skill assumes
- [[analyze-decode-overlap]] — kernel-level solo vs overlapped analysis
- [[capture-trace]] — general trace capture
- [[benchmark-guide]] / [[inferencex-sync]] — parameter reference and dashboard comparison
