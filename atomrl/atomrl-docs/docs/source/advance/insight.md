# Offline Insight

Insight reads an existing attempt without loading models, Torch, Ray, or an inference
engine. Run these commands from an installed AtomRL environment, or set
`PYTHONPATH` to the repository's `atomrl/` directory.

```bash
python -m atomrl.insight report /results/run --steps 2:10
python -m atomrl.insight report /results/run --attempt 0 --out-dir /reports/run
python -m atomrl.insight report /results/run --format json,markdown,html
python -m atomrl.insight timeline /results/run -o /reports/timeline.json
python -m atomrl.insight timeline /results/run --kernels 2:4 -o /reports/kernels.json
python -m atomrl.insight compare /results/a /results/b --common-steps
python -m atomrl.insight compare /results/a /results/b --mode wall --budget 600
python -m atomrl.insight compare /results/a /results/b --mode quality \
    --metric reward/accuracy --target 0.4 --smoothing 3 --direction max
python -m atomrl.insight status /results/run
```

A run directory selects its latest numeric attempt. An attempt directory can be
passed directly. Attempts are never combined. Step bounds are inclusive **native
event indices**; training log labels may be one-based. Without `--steps`, the
observed attempt window includes initialization and shutdown, which can materially
reduce throughput relative to a steady-state window. Step timer means and elapsed
window time are distinct: `timing_s/step` excludes subsequent callbacks and GC.

## Output and missing data

By default `report` writes into the attempt's own `report/` directory
(`<run>/attempts/<n>/report/`): `summary.json`, `report.md`, `report.html`,
`timeline.json` (Perfetto), `incidents.json`, and `kernels.csv` when kernel traces
exist. Inside an attempt only that `report/` directory is written; `--out-dir`
writes elsewhere. `--format json,markdown,html,perfetto` selects reporters (the
default); `compare` defaults to `json,markdown,html` under the first run's
`report/compare/`. `comparison` isn't a report analyzer; use `compare`.
`--analyzers stage_timing,goodput` selects analysis with dependencies.
`--rollout-capacity RATE` supplies sustainable response tokens/s **per replica** on
a comparable workload. It is user-supplied calibration, not a measurement made by Insight.

The optional HTML reporter writes a self-contained `report.html`. Open it directly
from disk; it makes no network requests. It includes four headline metrics, stage
composition, findings, coverage, L1–L4 sections, conditional estimates, and NOT RUN.
Step selection displays precomputed rows; table headers sort those rows. No browser
interaction recalculates domain metrics. Every bound value points to the exact
versioned summary value. TOP KERNELS shows the ten longest kernels; complete kernel
aggregation is in the spreadsheet-safe `kernels.csv` when trace results exist. Every
other table shows all its rows.

The version-one summary contains `metrics`, `series`, `tables`, analysis details,
the window, provenance, and coverage. Each available metric has a unit, aggregation
and sample count. `ok`, `partial`, and `unavailable` are the only statuses.
Missing values are JSON null with a reason. Unknown completeness is explicit.
Do not turn null into zero or interpret a nonempty report as full instrumentation.

Normal reporting succeeds with partial data. `--strict` returns 1 for any incomplete
analysis, including expected unavailable optional profiling. Invalid inputs/options
return 2. A failed analyzer is isolated with `analyzer_error`; inspect this reason
before using a report in CI. Malformed or unsupported artifacts are diagnosed;
newer event schema versions and conflicting event identities fail explicitly.

SQLite databases and their listed WAL/journal sidecars are copied into a private
temporary directory and validated before recovery. Source artifacts are never
checkpointed. A nonfinalized trace may be readable while having incomplete end coverage.
A finalized database does not establish complete GPU capture.

## Reading the step time

The stage that holds rollout time depends on the run's mode:

| Mode | Stage | Meaning |
|---|---|---|
| synchronous | `gen` | generation, which happens inside the step |
| one-step off-policy, fully async | `wait_rollout` | the learner's wait for rollout; generation overlaps training, so its own duration isn't part of the step |

Don't compare `gen` of one run with `wait_rollout` of another as if both measured
generation. The mode comes from the recorded configuration, or from the kinds of
recorded events when the configuration isn't there.

A span counts toward a step only where it lies inside that step's timer. Stage
time outside every step, such as a final sync after the last one, is
`rl.stage.unowned` and is part of no share.

The primary and secondary findings are the two largest measured stages. Weight
sync, validation and the staleness budget are evidence beside them. Untracked
time above 3% of the step, or stages that add up to more than the step, is a
`data quality` finding: it says how far to trust the attribution, and it is never
the bottleneck itself. A large `update_actor` says where the time goes, not that
the learner is compute-bound.

## Metric conventions

| Family | Source and population | Aggregation / denominator | Samples |
|---|---|---|---|
| `rl.step.duration*` | full `timing_s/step` | mean / nearest-rank P95 | observed steps |
| `rl.stage.*.duration` | controller wall stage spans, clipped to window | interval union divided by observed steps | steps |
| `rl.stage.unowned` | controller stage spans outside every step's timer | union, window sum | spans |
| `rl.step.untracked` | step timers minus stage attribution | mean; negative residual remains visible | steps |
| `rl.token.generated/retained` | async group completions OR synchronous generation rounds | window sums; never add both | input observations |
| `rl.token.consumed/admitted/masked` | batch response-mask positions | count each consumed batch once, independent of optimizer epochs | batches |
| `rl.token.committed/published` | completed update / first successful activating sync | transition-time sums | completed updates |
| `rl.token.*_goodput` | corresponding lifecycle token population | tokens / elapsed window seconds | lifecycle observations |
| `rl.token.cohort_yield` | resolved generation cohorts started in the window | admitted / generated for that cohort | resolved cohorts |
| `rl.staleness.*` | group start/finish versions joined to consuming batch | group distribution or consumed-response-token-weighted bounds | groups |
| `rl.rollout.*` | scheduler transitions / engine snapshots | observed interval integration; long gaps and resets excluded | snapshots |
| `rl.sync.*` | completed sync metrics | means of actual reported backend phases | completed syncs |
| `rl.sync.unfinished/failed` | sync attempts that never completed | counts; a sync that raised is `unfinished`, since no `failed` event is recorded yet | attempts |
| `rl.learning.*` | recorded step metrics | descriptive step means, not run-level uncertainty | valid observations |
| `rl.quality.*_to_target` | requested metric, trailing k valid evaluation points | first target crossing, visible-time attribution | evaluation points |
| `rl.allocated.*` | source manifest physical device identities | deduplicated allocation × elapsed time | manifest allocation |
| `rl.gpu.observed_busy` | aligned profiler intervals | union per trace device | aligned kernels |

Generation, consumption and admission during a time window can describe different
cohorts in asynchronous training. Dividing current consumption by current generation
does not produce a yield. A group partially consumed is unresolved until its full
response population is accounted for.

A completed learner update stays committed when synchronization fails. Activating
v3 can publish the previously unpublished v1, v2 and v3 updates when their ancestry
is proven by started/completed records. Retries do not publish them twice; numeric
version ordering alone is insufficient.

Rollout activity is not calibrated capacity utilization. Profiler busy intervals are
not engine activity. Kernel names provide versioned category heuristics, not FLOPs.
Unobserved GPU time remains unknown when capture completeness or physical GPU
mapping is unverified. No MFU, power, critical-path, or allocation recommendation
is inferred from these records.

Sync phase timers can overlap across sender/receiver and must not be summed as a
critical path. Validation with mixed policy versions retains attribution caveats.
An unreached quality target is censored, with observation duration and a null target time.

## Comparisons and status

Comparison preserves input windows by default and warns about differences.
`--common-steps` selects a common contiguous native step range. Equal wall,
GPU-hour, or token modes accept an explicit `--budget`; no minimum budget is
silently chosen. Token budgets include only whole batch admissions and report
remaining budget; the window ends when the step that trained the last batch does
(or at the next admission, if that comes first or the step never finished). Quality mode requires `--metric` and `--target`; report accepts
the same quality options. These are descriptive comparisons, not evidence of
causal performance improvements. Steps are not independent random seeds.

Stale remote health gives `unknown`, not `failed`. Fresh health with an ongoing
stage longer than `max(3 × matching-stage P95, 300 s)` gives `suspected_stalled`.
Fewer than twenty matching observations uses the explicit 300-second fallback.
`status --stale-seconds S` sets how old the health record may be (30 by default),
and `--stall-seconds S` replaces the stall rule with a fixed limit. `status`
describes the whole attempt and takes no `--steps`.
The tool does not stop workers or infer remote process death from local PIDs.

## Timeline

Open the generated Chrome trace JSON in Perfetto. Tracks are grouped into
processes, top to bottom: RL controller (steps, stages, batches), learner
(updates and stage annotations), rollout groups (groups, scheduler queue gauges
and engine running/waiting/KV counters per replica), weight sync (with the rollout's
drain or pause), active policy
(learner and rollout versions), and GPU (observed busy intervals, or raw kernels
with `--kernels`; only when RTL traces were captured). Work that overlaps, such as
a replica's concurrent groups, gets a numbered track each (`rollout/0/groups/3`), so
every arrow starts and ends on the slice it links. Engine counters are named by
replica (`engine/replica-0`) and drawn when the server read them; metadata
`engine_snapshots_at_recording_time` counts those drawn when the controller recorded
them instead, because the read time is missing or unaligned. Non-finite metric values (NaN/Inf) appear as strings in event
arguments. Timestamps are microseconds
relative to the recorded controller origin; original integer nanoseconds are in
metadata/arguments. Semantic records and deterministic lifecycle links are exported.
Raw kernels require `--kernels A:B`; otherwise only analyzed busy intervals are used.
Unalignable annotations and requested kernels use separate `UNALIGNED` processes
with independent local origins. A host whose clock calibration steps backwards is
unaligned as a whole; the diagnostic `nonmonotonic_clock_calibration` names it. These tracks cannot be compared with controller
time or filtered by controller step. They never create cross-host arrows.
Kernel stage attribution prefers aligned source-local annotations and falls back
to controller stages outside annotated regions. Unattributed busy time remains
explicit; overlapping or nested stage rows must not be summed as exclusive time.

The engine token reconciliation table displays observed engine tokens, training
generation, and their raw difference. Validation, aborted-request and boundary
counts remain null when P1 does not provide them. The raw difference is not an
execution loss. Terminal cohort uncommitted/unpublished totals require lifecycle
instrumentation; a missing event family does not prove failed work.

IS maxima use the maximum of observed step maxima. Other learning diagnostics
retain descriptive step means; histogram response-length quantiles are bucket
bounds, including an unknown upper bound for overflow.

## Validation

CPU tests under `tests/unit/insight/test_offline_*.py` contain hand-calculated
fixtures for 45/40/30 admitted/committed/published tokens/s, cross-window cohorts,
staleness weighting, overlapped kernels, WAL recovery and source immutability,
censored quality, comparison budgets, DAG execution, and CLI output.

`atomrl/tests/integration/check_insight_p2_exit.py <run_dir>` checks a real run: it
recomputes stage totals, staleness, the trainer's wait and generated tokens from
the recorded events and compares them with the analyzers. Each check is `PASS`,
`FAIL` (missing observations included) or `NOT_APPLICABLE` to the run's mode. With
`--timeline` it also imports the exported timeline into Perfetto (`pip install
perfetto`) and compares every arrow and counter with the events.

The RFC GPU exit matrix is a separate acceptance gate: Qwen3-30B-A3B fully async
4+4 partial/nonpartial, one-step off-policy, and two-node fully async. Synthetic
fixtures and archived synchronous runs do not substitute for those runs.

