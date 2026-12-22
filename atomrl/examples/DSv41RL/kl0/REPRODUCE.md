# Reproducing the numbers of the KL=0 report

Every number in [`../report/lora-kl0.zh.md`](../report/lora-kl0.zh.md) comes from runs of `run_kl0.sh` (KL=0) or
`run_kl0.sh` with `STANDARD=1` (the standard configuration on the same code), audited by the scripts in `repro/`
below. The full training logs and traces are large and stay out of the repository; `repro/data/` holds the small summary
records those scripts wrote for the reported runs (run names anonymized) and, under `data/collapse/`, the callback and
eval lines extracted from the collapse-study logs, so every table can be recomputed without a
GPU:

```bash
cd atomrl/examples/DSv41RL/kl0/repro
python3 -I perf/perf_rounds.py            # section 3 table, 4-step parity verdicts
python3 -I long/cmp25.py data/run25 --k k25-1,k25-2,k25-3 --s s25-1,s25-2,s25-3
python3 -I long/run25_groups.py           # section 4, 25-step runs
python3 -I long/cmp100.py data/run100 --k k100-1,k100-2 --s s100-1,s100-2
python3 -I long/run100_table.py           # section 4, 100-step table
python3 -I collapse/summn2.py             # section 5, collapse study
python3 -I collapse/cmpc.py selftest data/collapse
python3 -I collapse/f_delay.py            # section 5, F arm: F2 vs F1 onset
python3 -I collapse/cal_f2.py data/collapse/F2-cont2.log data/collapse/F2-cal.log   # section 5, F2 calibration
python3 -I collapse/rep_tf.py judge data/collapse/TF1.log data/collapse/TF2.log p2   # section 5, T+F arm
python3 -I collapse/rep_tf3.py side data/collapse/TF1.log data/collapse/TF2.log data/collapse/TF3.log p2
python3 -I collapse/rep_tf.py selftest
python3 -I collapse/rep_tf3.py selftest
python3 -I collapse/rep_tm.py report data/collapse/FPLAIN1.log fplain FPLAIN1   # section 5, uninterrupted controls
python3 -I collapse/rep_tm.py report data/collapse/FPLAIN2.log fplain FPLAIN2
python3 -I collapse/rep_tm.py report data/collapse/TPLAIN1.log tplain TPLAIN1
python3 -I collapse/rep_tm.py report data/collapse/TPLAIN2.log tplain TPLAIN2
python3 -I collapse/cal_fplain.py data/collapse/FPLAIN1.log data/collapse/FPLAIN1-cal.log
python3 -I collapse/rep_tm.py report data/collapse/TC10-1.log c10 TC10-1      # section 5, mechanism arms
python3 -I collapse/rep_tm.py report data/collapse/TC10-2.log c10 TC10-2
python3 -I collapse/rep_tm.py report data/collapse/TSYM1.log sym TSYM1
python3 -I collapse/rep_tm.py report data/collapse/TSYM2.log sym TSYM2
python3 -I collapse/rep_tm.py report data/collapse/TLR1.log lr TLR1
python3 -I collapse/rep_tm.py report data/collapse/TLOW1.log low TLOW1
python3 -I collapse/rep_tm.py report data/collapse/TNOCLIP1.log noclip TNOCLIP1
python3 -I collapse/rep_tm.py judge YES_LIKE_K100 c10=data/collapse/TC10-1.log@m1 low=data/collapse/TLOW1.log@m1 \
    noclip=data/collapse/TNOCLIP1.log@m3 lr=data/collapse/TLR1.log@m2 sym=data/collapse/TSYM1.log@m1
python3 -I collapse/ref_bands.py
```

## Scripts

| Script | Role |
|---|---|
| `repro/parity/audit.sh <run> [<standard run>] [steps]` | wrapper: `tally.py` then `split_check.py` |
| `repro/parity/tally.py`, `review.py`, `summary64.py` | per step: reads `trace/` and compares the rollout, old-policy and training FP32 log-probs of every response token as int32 bit patterns, pairwise, no tolerance; checks the callbacks line, weight sync, packing and the 128 x 8 batch; with a standard run of the same prompts, steps 2-4 timing against it (`paired.json`) |
| `repro/parity/split_check.py` | counts prompts split across two prefill batches and the rows they affect |
| `repro/parity/parity_check.py` | the official gate the 4-step performance runs passed (re-checks the records against the original standard run; needs the original record directories `packref1` / `packzero<N>`, not committed) |
| `repro/long/j25.py`, `j100.py` | per-run judge of a 25- / 100-step run after `tally.py --steps N`: timing (`mean_excl_eval_s`: step time minus evaluation time), tokens, validation, reward, entropy, and for KL=0 runs the zero-KL gate at every step plus the evidence records (`EVID=1`) |
| `repro/long/cmp25.py`, `cmp100.py` | cross-run comparisons, pre-registered before the runs (gates and report-only lines as in their headers) |
| `repro/long/run25_groups.py`, `run100_table.py`, `repro/perf/perf_rounds.py` | the report's tables from the records above |
| `repro/collapse/cmpc.py`, `summn2.py` | judge and 100-step summary of the standard-configuration collapse study (T and F arms) |
| `repro/collapse/cal_f2.py` | F2's measured-entropy calibration: proxy bias from the two-step standard resume after step 100, `E_cal` against the collapse line |
| `repro/collapse/rep_tf.py`, `rep_tf3.py` | T+F arm: per-run class, merge and answer of the two judged runs (`judge`), the third report-only run (`side`); `selftest` re-derives the T / F / k100 / s100 classes from `data/collapse` |
| `repro/collapse/rep_tm.py` | mechanism arms of the T arm (TC10, TLOW, TNOCLIP, TSYM, TLR: each the T arm with one change) and the uninterrupted controls of the T and F arms (TPLAIN / FPLAIN, 0 -> 100 without a resume): gates, windows, class (controls: by `rep_tf.py`'s rules, with the resumed runs' windows next to it, `VS_RESUMED`), the pre-registered sentence (`SAY`); `judge` reads the arms jointly given the T+F answer |
| `repro/collapse/ref_bands.py` | the arms' reference bands: entropy at steps 61-70 of T1 / T2 and of the five KL=0 100-step runs, and the step-70 validation means |
| `repro/collapse/cal_fplain.py` | FPLAIN1's measured-entropy calibration, as `cal_f2.py` (plus a check that the proxy equals `rep_tm.py`'s) |
| `repro/collapse/f_delay.py` | F arm: onset step of F1 and F2 by three readings (proxy, k3, grad norm) |
| `repro/collapse/extract_lines.py` | reduces a `train.log` to the lines the collapse scripts read (how `data/collapse/*.log` were made) |
| `repro/collapse/headlogits_detach.patch` | needed to run the T+F arm (`git apply` it first): DeepSeek-V4.1's head returns `HeadLogits`, which `force_on_policy_ratio` must detach |
| `repro/evid/sitecustomize.py` | evidence hook loaded with `EVID=1` (module origins, bindings, switches, per-step parameter checksums) |

`tally.py`, `review.py`, `summary64.py`, `split_check.py`, `parity_check.py`, `j25.py`, `j100.py`, `cmp25.py`,
`cmp100.py`, `cmpc.py`, `cal_f2.py`, `cal_fplain.py`, `rep_tf.py`, `rep_tf3.py` and `rep_tm.py` are the scripts the
reported runs were judged with, pinned before the runs. Their logic is unchanged; only paths, run names, the self-tests'
synthetic run names and comments / docstrings (references to internal notes removed) changed, and one report-only label in
`cmp25.py`; the report-only comparison with an external reference run was later removed from `j25.py`, `j100.py`,
`cmp25.py` and `cmp100.py`, and their summary field for the step time without evaluation renamed `mean_excl_eval_s`
(also in the committed `j25.json` / `j100.json`, which lost the two fields derived from that reference); for the repository's lint gate they were then formatted with black and given ruff's behaviour-preserving
fixes (`dict()` calls as literals, imports sorted, unused imports dropped) and `# noqa` notes, with every number
below unchanged (only the printed `cmpc.py` SHA-256 is new). `rep_tm.py` leaves out the pinned judge's first-3-steps switch gate (a launch-time check) and its self-test
(which needs reference runs and per-step keys not committed); its config-load gate reads `data/collapse/cfgcheck-tm.out`,
an excerpt of the check's output, and `judge` takes any machine label after `@` (used only to say whether two arms ran on
the same machine).
`cal_f2.py` and `cal_fplain.py` check the SHA-256 of the committed `cmpc.py` they import. The four summary scripts, `f_delay.py` and
`extract_lines.py` are new and read only the records in `repro/data/`.

## Runs

| Name in `repro/data` | Command | Records |
|---|---|---|
| `perf/rounds.json`: `standard`, `first`, `round1`, `round2-partial`, `round2`, `round3`(+`-rerun`), `round4`(+`-rerun`) | 4 steps: `STANDARD=1 bash run_kl0.sh` for `standard`; the KL=0 runs at each round's code (the final code is `round4`) | `tally.py` checked / validated records |
| `run25/k25-1..4`, `run25/s25-1..5` | `LONG=1 STEPS=25 VAL_EVERY=25 CKPT=0 EVID=1 bash run_kl0.sh` (k), the same with `STANDARD=1` (s) | `j25.json` |
| `run100/k100-1..2`, `run100/s100-1..2` | `LONG=1 STEPS=100 EVID=1 bash run_kl0.sh` (k), the same with `STANDARD=1` (s) | `j100.json` |
| `collapse/T1`, `T2` (+ `-cont`) | `STANDARD=1 LONG=1 STEPS=100` with `EXTRA_OVERRIDE='quantization.rollout_correction.rollout_is=token'` (token-level IS, cap `rollout_is_threshold: 2.0`); steps 71-100 resumed from the step-70 checkpoint | callbacks / eval lines |
| `collapse/F1`, `F2` (+ `-cont`; F2's steps 71-100 are `-cont2`) | `STANDARD=1 NO_TRACE=1 LONG=1 STEPS=100` with `EXTRA_OVERRIDE='algorithm.old_log_prob_from_update=true'` (PPO ratio pinned to 1); steps 71-100 resumed from the step-70 checkpoint | callbacks / eval lines |
| `collapse/F1-cal`, `F2-cal` | F1's step-70 / F2's step-100 checkpoint resumed for a few steps with the standard configuration (`STANDARD=1`, no override), which logs entropy: F1-cal steps 71-74, F2-cal steps 101-102 | callbacks lines |
| `collapse/TPLAIN1`, `TPLAIN2` | as T, from step 0 to 100 without a resume (two machines) | callbacks (+ `timing_s/gen`) / eval / trace-count lines (`extract_lines.py --key timing_s/gen --trace`) |
| `collapse/FPLAIN1`, `FPLAIN2` | as F, from step 0 to 100 without a resume | as TPLAIN1 |
| `collapse/FPLAIN1-cal` | FPLAIN1's step-100 checkpoint resumed for steps 101-102 with the standard configuration | callbacks lines |
| `collapse/TC10-1`, `TC10-2`, `TLOW1`, `TNOCLIP1`, `TSYM1`, `TSYM2`, `TLR1` | the T arm's 70-step run (`STANDARD=1 LONG=1 STEPS=70`, `EXTRA_OVERRIDE='quantization.rollout_correction.rollout_is=token'`, trace on) plus one change, from step 0 without a resume: TC10 `quantization.rollout_correction.rollout_is_threshold=10.0`; TLOW `...rollout_is_threshold=0.5_10.0`; TNOCLIP `algorithm.dapo.clip_ratio_low=1.0 algorithm.dapo.clip_ratio_high=1000.0`; TSYM `algorithm.dapo.clip_ratio_high=0.2`; TLR `policy.learning_rate=1.5e-5` and `STEPS=100`. TC10-1, TLOW1 and TSYM1 ran on one machine, TC10-2, TSYM2 and TLR1 on a second, TNOCLIP1 on a third | callbacks lines with the IS / length / perplexity / timing keys `rep_tm.py` reads (`extract_lines.py --key ... --trace`), eval and trace-count lines |
| `collapse/k100-3`, `k100-4`, `k100-5` | three more KL=0 100-step runs as `run100/k100-*` (only references for the mechanism arms: entropy band and step-70 validation mean) | callbacks / eval lines (like `k100-1`, `-2`, `s100-*`: `extract_lines.py` output without the added segment header) |
| `collapse/TF1`, `TF2`, `TF3` | `git apply repro/collapse/headlogits_detach.patch`, then `STANDARD=1 NO_TRACE=1 LONG=1 STEPS=100` with `EXTRA_OVERRIDE='algorithm.force_on_policy_ratio=true quantization.rollout_correction.rollout_is=token'`; uninterrupted to step 100; TF1 / TF2 judged, TF3 report only | callbacks / eval lines |

For a new run: `bash repro/parity/audit.sh <run> [<standard run>] [steps]`, then for 25 / 100 steps
`python3 -B repro/long/j25.py <run> k25` (or `j100.py <run> k100`), and put the `j25.json` / `j100.json` files
under `<dir>/<name>/` for `cmp25.py` / `cmp100.py`. Expect the timings to move with the node and the sampled
responses; the bitwise verdicts must not.

## Report number -> source

Expected values are what the scripts print on `repro/data`.

**Conclusions (结论)** summarize sections 2-4; each number is below.

**Section 1 (configuration)**: LoRA rank / alpha 32 on layers 20-39, 128 prompts x 8, temperature 1, response limit
2048, learning rate 3e-5, one update a step, old policy recomputed each step, packing on:
`configs/dapo_dsv41_flash_lora_routed_1node_kl0.yaml` with the overrides `run_kl0.sh` adds (the standard
configuration: `../configs/dapo_dsv41_flash_lora_routed_1node.yaml`). Training EP8, rollout 2 x TP4+EP4: the same
config.

**Section 2 (what was fixed)**

| Number | Script / source | Expected |
|---|---|---|
| ~14% of response tokens with train-rollout log-prob difference > 0.1 in the standard configuration | `run100_table.py` (AtomRL's `mismatch/frac_abs_gt_0.1`, standard runs, steps 1-4) | 14.5% / 14.6% |
| 4 steps, 4096 responses, ~6.5 M positions, three pairs bitwise identical | `perf_rounds.py` (`round4` row; `audit.sh` on a new run) | rows 4096, positions 6,493,952, mismatches [0, 0, 0] |
| prompt split across prefill batches: 4-12 responses a step | `split_check.py` on a run with chunked prefill on (`affected_rows`) | diagnostic, records not committed |
| one kernel configuration and accumulation order for every row count: shared expert and merged Q/KV projection (one kernel table), attention output projection (the M=128 configuration) | value in code: the projections go through `atom/model_ops/blockscale.py` (constant-M branch, `KL_EXACT=1`) -> `runtime/kl_canonical.py` -> `runtime/wide_mx.py` (one kernel table for every row count, `decode_map.py`; the 256 itself is not a named constant there); the output projection is `KL_WOA_ROWS=128` in `run_kl0.sh` -> `atom/models/deepseek_v41/attention.py` -> `runtime/fixed_wo.py` (the M=128 dispatch applied to every row count) | — |
| all-reduce limit raised to 96 MiB | value in code: `run_kl0.sh` `AITER_CUSTOM_AR_MAX_SIZE=100663296` (96 x 2^20) | 100663296 |
| 1-byte GEMM differences by row count; 125 residual elements at layer-1 Engram; ~8100-row, 80 MiB prefill over the 64 MiB all-reduce limit; >10,000 unequal shared-expert components after one step | diagnostic measurements made while locating each difference (tensor dumps); the fix for each is in the code (see README) | not reproduced by a script here |

**Section 3 (performance)**

| Number | Script | Expected |
|---|---|---|
| standard 217 s; first 1047 s, 20.7%; round 1 287 s, 75.3%; round 2 255 s, 85.1% (79.8% midway); round 3 247 s, 87.3%; round 4 242 s, 89.7% (rerun 89.6%) | `perf_rounds.py` (median of steps 2-4; tokens/s/card over the standard run's) | 216.657 / 1047.490 20.71% / 286.859 75.31% / 254.729 85.10% (`round2-partial` 79.82%) / 247.169 87.34% / 241.540 89.72% (240.009 89.60%) |
| 320-row decode graph (round 2) | value in config: `configs/dapo_dsv41_flash_lora_routed_1node_kl0.yaml` `cudagraph_capture_sizes` (adds 320 to the standard list) | 320 |
| 1047 -> 242 s, 4.3x | `perf_rounds.py` last line | 4.34x |
| 33.6 GiB a card for the frozen-expert cache | `KL_FROZEN_RELEASE ... cached_bytes` line that `runtime/expert_cache.py` prints at every step end in `train.log` | needs a new run; `train.log` not committed (the measured runs printed 33.62 GiB) |
| 42-47% of recompute / update time reloading frozen experts (first version); normalizer 30.3 -> 0.46 ms, expert backward 28.4 -> 17.5 ms; round-3 ~23 s less generation; round-4 6-7 s less update; ~25 s (13 + 12) gap to the standard config; isolating the GEMM +0.3% GPU time | profiler / micro-benchmark and same-input replay measurements of the tuning rounds | not reproduced by a script here |

**Section 4 (correctness)**

| Number | Script | Expected |
|---|---|---|
| KL 0 at every step: 25 steps x 4 runs, 100 steps x 2 runs | `run25_groups.py` ("bitwise / KL 0 at every step: True"), `run100_table.py` / `cmp100.py` (`verdict OK`, `KL0=OK`) | True / OK |
| 100-step validation table | `run100_table.py` (and `cmp100.py` `VAL` lines for the means) | the table as printed |
| KL=0 steps 50-100: 79%-81%, mean 79.9%; standard 74.3%; +5.6 points | `run100_table.py` | 79.0-81.3%, 79.9%, 74.3%, +5.6 |
| ~10 points at step 100 | `cmp100.py` (`VAL  100` line, KL=0 mean 0.8120 minus standard mean 0.7114) | +0.1006 |
| standard peaks at step 40 (~77%); entropy 0.45 -> 0.03; k3 ~0.008 -> ~3; KL=0 entropy 0.35-0.40 late | `run100_table.py` (entropy / native k3 windows), `cmp100.py` | 0.461 -> 0.029 / 0.028; 0.0088 / 0.0079 -> 2.98 / 3.26; KL=0 0.378 / 0.363 |
| 25 steps (4 vs 5 runs): reward -0.8 points; step-25 validation 65.9% vs 68.4% | `run25_groups.py` | -0.84; 65.9% vs 68.4% |
| 100-step pair, first 25 steps: reward -0.3 points; validation at steps 20 / 30 ~1.7 points lower | `run100_table.py`, `cmp100.py` | -0.33; -1.7 / -1.7 |
| improvement over 25 steps: KL=0 +15.5 (4 runs), standard +17.7 (5 runs) | `run25_groups.py` | +15.5, +17.7 |

**Section 5 (issues and limits)**

| Number | Script | Expected |
|---|---|---|
| ratio pinned to 1 (F): collapse delayed ~15-20 steps | `collapse/summn2.py`. F logs no entropy; its series is the proxy `cmpc.PA + cmpc.PB * mismatch/frac_abs_gt_0.1` (fit on the standard runs). F1's two-step calibration resume measured entropy 0.267 at steps 71-74 (`RUN F1cal ENT`), a level the standard runs' entropy reaches at steps 55-58 (`data/collapse/s100-*.log`), so ~15-20 steps | F1cal ENT 0.2669; s100 `D30` 50 / 53 |
| the other run another 4-6 steps later (inferred) | `collapse/f_delay.py`: F2 - F1 onset by three readings, proxy trailing-5 mean < 0.30 (= `summn2.py` `D30`, 95 vs 89), k3 trailing-5 median >= 0.1 (96 vs 92) and grad-norm trailing-5 mean >= 0.007 (95 vs 89); 4 is the k3 reading, 6 the other two | `F2 - F1 proxy=+6 k3=+4 gn=+6 -> 4-6 steps later` |
| both runs collapsed by step 100; the second, on the line (proxy), calibrated by two measured steps to ~0.18 (low side), line 0.26 | `summn2.py` (F1+x proxy 91-100 0.1903; F2+y 0.2622, the line `cmpc.P_COL` 0.26); `collapse/cal_f2.py` on F2-cont2 + F2-cal (bias B of the proxy at steps 101-102, `E_cal = P_y + B`; `E_trend` report only) | `F2Y P_proxy91-100=0.2622`; `E_cal=0.1830`; `VERDICT COLLAPSE_100 (calibrated) E_cal=0.1830 line=0.26 margin=-0.0770` |
| token-level IS (T), cap 2: no collapse, entropy rises, validation below KL=0 | `summn2.py` `ENT` and `VAL` of T1+x / T2+x (cap: `rollout_is_threshold: 2.0` in the config); KL=0 validation from `k100-*` | T 91-100 entropy 1.7855 / 1.1363; VAL 80/90/100 0.7500/0.7012/0.6943 and 0.7471/0.7334/0.7354 vs k100 ~0.80-0.81 |
| both together (T+F), three uninterrupted runs, all stable at step 100: entropy 91-100 0.37-0.39 (KL=0 0.36-0.38), reward 0.73-0.75 (KL=0 0.744), validation comparable | `collapse/rep_tf.py judge` on TF1 / TF2 (pre-registered answer), `collapse/rep_tf3.py side` adds TF3; `ENT` / `ACC` 91-100 and `VAL` lines (`VAL` marks each of 80/90/100 against the k100 mean: `vs k100 ~`; `VALCAVEAT` 0 below it by > 2se); KL=0 reward 0.744 is printed in the `ACC` line, KL=0 entropy is `summn2.py`'s k100-1 / k100-2 `ENT` 91-100 | TF1 ENT 0.3868, ACC 0.7385, VAL 80/90/100 0.8027/0.8184/0.8145; TF2 0.3881, 0.7470, 0.7949/0.8213/0.8115; TF3 0.3746, 0.7343, 0.8047/0.8145/0.7949; each `NO_COLLAPSE_100` `STABLE`; `MERGE STABLE n=2`, `ANSWER YES_LIKE_K100`, `THIRD TF3 key=STABLE consistent (n=3 same key)`; k100 ENT 91-100 0.3782 / 0.3631 |
| uninterrupted controls: ratio pinned to 1 collapses in both runs (one ~0.17 after calibration, the other proxy ~0.08); token-level IS alone does not collapse but its entropy rises in both runs on two machines (steps 91-100 1.28 / 1.22); same class as the resumed runs | `collapse/rep_tm.py report` on FPLAIN1 / FPLAIN2 / TPLAIN1 / TPLAIN2 (each `GATE ok`, `VALID`, one segment; `VS_RESUMED` puts F1+x / F2+y and T1+x / T2+x beside it); `collapse/cal_fplain.py` on FPLAIN1 + FPLAIN1-cal (the proxy of FPLAIN1 is on the line: `PARTIAL_100` before calibration) | FPLAIN1 `CLASS PARTIAL_100 proxyE91-100=0.271817`, then `E_cal=P_fp+B=0.1716` (B -0.1002, n=2), `VERDICT COLLAPSE_100 (calibrated) E_cal=0.1716 line=0.26 margin=-0.0884`; FPLAIN2 `CLASS COLLAPSE_100 proxyE91-100=0.078760` (uncalibrated); TPLAIN1 `CLASS NO_COLLAPSE_100 RISING_S RISING E91-100=1.281343 S81-100=+0.031529`; TPLAIN2 `CLASS NO_COLLAPSE_100 RISING_S RISING E91-100=1.221172 S81-100=+0.016477` |
| mechanism arms (all inferred, n=1 unless noted): IS cap 2 -> 10 on two machines, entropy rises as in T; PPO clip upper bound 0.28 -> 0.2 (symmetric): no rise in two runs on two machines (steps 61-70 0.375 / 0.363; KL=0 0.34-0.40), validation 0.80 / 0.81 at step 70; learning rate halved: rises in proportion, leaning to gradual accumulation; clip removed: invalid by its pre-set gate | `collapse/rep_tm.py report` per arm (`CLASS`, `VAL`, `SAY`), `judge` for the joint reading; references (T 0.70-0.73, KL=0 0.34-0.40 at steps 61-70) from `collapse/ref_bands.py` | TC10-1 `CLASS T_LIKE group=没变 E61-70=0.751500 S51-70=+0.010561`; TC10-2 `CLASS T_LIKE ... E61-70=0.609368 S51-70=+0.006162 NEAR[E~0.6 S~+0.0060]`; TSYM1 `CLASS K_LIKE group=减弱 E61-70=0.375319 S51-70=-0.001562`, `R 0.971`, `VAL ... 70:0.8027`; TSYM2 `CLASS K_LIKE group=减弱 E61-70=0.363041 S51-70=-0.000997`, `VAL ... 70:0.8096`; TLR1 `CLASS LINEAR group=- E91-100=0.532648 S81-100=+0.002949 DISCORDANT`; TLOW1 `CLASS RISE_FASTER group=更快 E61-70=0.886479` (judge: `JOINT_41 TLOW-TC10 ΔE=+0.134979 ΔS=+0.008986 -> 更快`); TNOCLIP1 `GATE TNOCLIP1 G5 pg_clipfrac = 0 fails at [37, 68]`, `VALID TNOCLIP1 INVALID`; ref_bands `BAND T E61-70 0.6985-0.7318`, `BAND k100 E61-70 0.3416-0.4020 mean=0.3654 n=5`, `VAL70 k100 mean=0.7961 T mean=0.7344` |
| hipBLASLt: wrong results under concurrency, 8%-87% in the single-card minimal reproducer; +0.3% GPU time for isolating it | minimal reproducer and its report to hipBLASLt (not in this repository); the isolation and its self-check are `runtime/slot_vjp.py` and `selfcheck/` | — |
| periodic spot checks passed once on each of two nodes | spot-check replay of a recorded input (not committed) | — |
| 33.6 GiB a card | as in section 3 | needs a new run; `train.log` not committed |
