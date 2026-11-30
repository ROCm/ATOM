# Qwen4Exp PD prefix shape control

This test compares the 5,025-token code prompt from
`check_qwen4_exp_pd_prefix_reuse.py` with three execution paths:

| Arm | P radix | P chunk size | Code prompt execution |
| --- | --- | --- | --- |
| `full_cold` | Either, with an empty cache and unique cache salt | 16384 | 5025 |
| `split_cold` | Disabled | 4992 | 4992, then 33 in the same request |
| `warm` | Enabled | 16384 | Prime 5000 separately, restore 4992, then run 33 |

The split arm continues the same request's live state. It does not restore a
radix checkpoint. The warm arm keeps the original 16k chunk configuration so
its 4992-token checkpoint still comes from an intermediate GDN snapshot.
The client verifies zero cache hits in both cold arms and 4992 in the warm arm.
Each cold request uses a unique `cache_salt`, so concurrent controls cannot
warm each other's prefixes.

## Server setup

Use dedicated TP2/EP1 P/D workers with the settings in
[`recipes/atom_sglang/Qwen3.8-Flash-Next.md`](../../../recipes/atom_sglang/Qwen3.8-Flash-Next.md),
including page size 64, FP32 SSM, and EAGLE 3 steps / 4 draft tokens.
The commands below assume router/P/D HTTP ports 7180/7181/7182; the client
accepts `--router-port`, `--prefill-port`, and `--decode-port` overrides.

In the **P worker environment only**, before starting Python:

```bash
export PYTHONPATH="/app/ATOM/tests/plugin/qwen4_exp_prefix_probe:/app/sglang/python:/app/ATOM${PYTHONPATH:+:${PYTHONPATH}}"
export ATOM_PREFIX_PROBE_BOUNDARY=4992
export ATOM_PREFIX_PROBE_DIR=/tmp/shape-split/probe
```

For the split arm, add these P worker arguments:

```text
--disable-radix-cache --chunked-prefill-size 4992 --prefill-max-requests 1
```

Then run:

```bash
python /app/ATOM/tests/plugin/check_qwen4_exp_pd_prefix_shape.py \
  --arm split_cold --mixed --repeats 3 \
  --probe-dir /tmp/shape-split/probe --output /tmp/shape-split/control.json
```

Restart the dedicated workers for the warm arm. Set
`ATOM_PREFIX_PROBE_DIR=/tmp/shape-warm/probe` on P, enable its radix cache, and use:

```text
--chunked-prefill-size 16384 --prefill-max-requests 1
```

```bash
python /app/ATOM/tests/plugin/check_qwen4_exp_pd_prefix_shape.py \
  --arm warm --mixed --repeats 3 \
  --probe-dir /tmp/shape-warm/probe --output /tmp/shape-warm/control.json

# The full-cold arm can use the same worker configuration. Every request is
# flushed/isolated and must report zero cached tokens.
python /app/ATOM/tests/plugin/check_qwen4_exp_pd_prefix_shape.py \
  --arm full_cold --mixed --repeats 3 \
  --probe-dir /tmp/shape-warm/probe --output /tmp/shape-warm/full_cold.json

python /app/ATOM/tests/plugin/compare_qwen4_exp_pd_prefix_shape.py \
  --split-cold /tmp/shape-split/control.json \
  --warm /tmp/shape-warm/control.json \
  --full-cold /tmp/shape-warm/full_cold.json \
  --output /tmp/shape-comparison.json
```

The observer is loaded only through this test directory's `sitecustomize.py`.
It wraps the ATOM SGLang model wrapper and metadata seam, outside Native traced
model code. It observes target P prefills only, skipping the MTP drafter.
It never replaces input state, modifies the scheduler, or replays a forward.
It copies tensors to CPU and synchronizes the GPU; do not use it for performance
measurements. A run with all three arms can produce several GB of tensor files.

## What is checked

- Both TP ranks must report the same ordered query content, prefix lengths,
  extend lengths, input tensor shape, and query offsets across compared arms.
  A missing, ambiguous, or unmatched trace cannot pass.
- The full input token sequence must match, not just the 33-token suffix.
- The split arm's state immediately after 4992 tokens must exactly equal its
  state immediately before continuing the same request.
- The warm arm's saved 4992-token checkpoint must exactly equal the restored
  state before the suffix. Physical page and slot IDs may differ; tensors are
  gathered into logical prefix order for comparison.
- Target K/V, QSA raw/compressed keys, GDN conv/SSM, and PLE histories are
  recorded. Per-buffer cold-versus-warm numerical differences are retained.
- P's first output logprob is compared with a **fixed 0.06 bound**. Captured
  logits must reproduce the API's first-token logprob within 1e-4.
- Token IDs and text must match. Later output logprobs are also reported against
  the existing `max(0.06, 2 * cold spread)` criterion; D forward shapes are not
  controlled by this probe.

`--mixed` sends math, capital, code, and a 24k-input request concurrently. With
`--prefill-max-requests 1`, each P forward still contains one request. This
controls the P shape while exercising concurrent request lifetimes; it does
**not** recreate an arbitrary multi-request packed P batch. The comparer will
reject unmatched shapes if the admission settings are changed.

## Recorded TP2/EP1 result

Three serial repeats and three concurrent-arrival repeats produced six warm
code samples, each compared against three split-cold controls. Both TP ranks
observed input shape `[33]`, query offsets `[0, 33]`, and prefix length 4992.

- Maximum first-token logprob gap: **0.03895**, below the fixed **0.06** bound.
- All code outputs had identical token IDs and text.
- All 124 recorded target state buffers per rank passed both exact-copy checks.
- Native PLE conv and n-gram state also matched exactly between normal and cached
  continuation. GDN/KV/QSA cross-arm values were not all bitwise identical.
- The full-output gap reached **0.11013** in one serial sample; the corresponding
  cold-repeat spread was **0.08813**, giving the secondary bound **0.17626**.
  This is separate from the fixed-bound first-token check.

These controls add evidence for correct checkpoint restoration. They do not
identify the exact cause of the previously recorded **0.11119** outlier from an
unconstrained mixed P batch. That failure remains recorded in the recipe.
