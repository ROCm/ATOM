# Verified RL draft co-training results

These are the verified figures supplied with this reproducibility package. They
are measurements, not values regenerated during documentation work.

## Paper-aligned 10-update run

The matched experiment used Qwen3-8B (non-Base), BF16, GRPO, a 4,096-token
input budget, 16,384-token output budget (20,480 total), 512 responses per
update (32 prompts × 16), eight actor workers, and eight colocated TP1 ATOM
replicas on 8× AMD Instinct MI350X. DSpark used LR 3e-5, weight decay 0.01,
64 anchors, and loss weight 1. Both arms used level-2 sleep.

| Scope | Metric | AR | DSpark | Speedup / delta |
|---|---|---:|---:|---:|
| all 10, AIME at 5/10 | total wall | 6435.605 s | 4279.938 s | 1.5037× |
| all 10, AIME at 5/10 | pooled E2E ms/token | — | — | 1.4929× |
| all 10, AIME at 5/10 | rollout wall | 3718.543 s | 2278.468 s | 1.6320× |
| all 10, AIME at 5/10 | pooled rollout ms/token | — | — | 1.6203× |
| all 10 | update | 903.003 s | 945.8882 s | DSpark +4.75% |
| all 10 | refit | 12.3273 s | 22.73552 s | — |
| core, validation removed | E2E wall | — | — | 1.3823× |
| core, validation removed | pooled E2E ms/token | — | — | 1.3733× |
| core, validation removed | rollout wall | — | — | 1.6246× |
| core, validation removed | pooled rollout ms/token | — | — | 1.6141× |

DSpark acceptance length averaged **3.415**, ranging **3.299–3.638**. For
context, the paper reports 3.63 acceptance / 2.18× rollout / 1.83× E2E in its
main table and 3.66 / 2.39× / 2.02× in Table 6.

AIME at step 10 was 0.567708 for AR and 0.551042 for DSpark. Ten updates are
far too few to claim a quality difference. Mean KL was approximately
6.859e-4 (AR) and 6.898e-4 (DSpark), consistent with matched optimization.

## Earlier release-4K and fixed-prompts32 checks

For release-4K steady steps 2–6, pooled E2E token speedup was **1.466×**,
pooled rollout token speedup was **1.494×**, and median matched-step speedup
was **1.539×**. The corresponding configs are explicitly labeled
`exploratory_release_4k_*`; they are not the paper-aligned experiment.

In the fixed-prompts32 run, acceptance rose from **3.46513** to
**3.65069** (+5.36%), acceptance rate rose 2.6508 percentage points, and draft
loss fell from **0.0219817** to **0.0200653** (−8.72%).

## Methodology and comparison limits

Wall speedup is `sum(AR seconds) / sum(DSpark seconds)`. Pooled token speedup
first computes `sum(seconds) × 1000 / sum(tokens)` for each arm, then divides
AR ms/token by DSpark ms/token. Pooling before division normalizes stochastic
response-length differences. “Core no validation” subtracts callback
`timing_s/testing`; “steady” means completed steps 2–6 inclusive.

The local experiment used 8× MI350X and AtomRL/ATOM, while the paper used
32× H100 and its own software backend. GPU count, architecture, kernels,
scheduler, refit, sleep implementation, and validation execution differ.
Consequently, compare trends and normalized ms/token ratios; do not present
the local speedups as a hardware-neutral reproduction of the paper numbers.
