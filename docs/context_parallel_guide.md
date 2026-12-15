# Context Parallel Guide (PCP & DCP)

ATOM has two independent context-parallel dimensions that shard the **token
sequence** instead of weights/heads:

- **[Prefill Context Parallel (PCP)](#prefill-context-parallel-pcp-guide)** —
  shards the **prefill** token sequence to lower long-prefill TTFT. Adds GPUs
  (`world = tp × pcp`). Decode is untouched.
- **[Decode Context Parallel (DCP)](#decode-context-parallel-dcp-guide)** —
  shards the **KV cache** (and decode attention) along the sequence across
  existing TP GPUs (`world = tp`, `tp % dcp == 0`) to cut per-GPU KV memory and
  decode attention cost. Prefill KV writes are sharded too.

They target opposite phases and can be used independently.

---

# Prefill Context Parallel (PCP) Guide

For long-context serving, prefill is bottlenecked on the **sequence dimension**:
the DSA indexer scores every query against all history, and that cost grows with
sequence length and is replicated across Tensor-Parallel (TP) ranks. Plain TP
shards weights/heads/experts, not tokens, so it cannot reduce this cost.

**Prefill Context Parallel (PCP)** is an independent parallelism dimension that
splits the **prefill token sequence** across the PCP process group, so each GPU
processes only `1/pcp` of the tokens during prefill. This cuts the per-GPU
prefill work (and the indexer's sequence-length cost) to `1/pcp`, lowering TTFT
and raising long-prefill throughput. Decode is left unchanged. PCP composes with
TP and Expert Parallelism (EP): the total world size is `world = tp × pcp`.

```
  pcp = 2, prefill tokens: 0 1 2 3 4 5
    GPU (pcp rank 0):  0   2   4      ← each GPU processes 1/pcp of the tokens
    GPU (pcp rank 1):    1   3   5
  Full KV is kept on every rank; the 1/pcp outputs are all-gathered back to the
  full sequence before the LM head. Decode runs as usual (no split).
```

> **Model support.** PCP currently supports **DeepSeek-V4** only. Support for
> more models will be added incrementally.

## When to use PCP

- **Best fit**: long-context / large-prompt prefill on DeepSeek-V4, where prefill
  TTFT dominates.
- **Combine with**: `--enable-tbo` (prefill) to overlap the MoE communication PCP
  introduces (see [Overlapping communication with TBO](#overlapping-communication-with-tbo)).
  TBO is only usable with `ATOM_PCP_MOE_MERGE=1` **and `-tp 1`** (see
  [Constraints & Compatibility](#constraints--compatibility)).
- **Requires**: `world = tp × pcp` GPUs, e.g. `-tp 4 -pcp 2` on 8 GPUs.
- **Little benefit / avoid**: decode-heavy or short-prompt workloads. PCP only
  shards **prefill** tokens to lower TTFT on long sequences; decode is left
  unsharded and runs redundantly across the PCP ranks. For long-decode
  (large `output_len`) workloads PCP can **hurt TPOT** — do not enable it there;
  use TP/EP as usual.

## Quick Reference

| Flag / Variable | Default | Purpose |
|-----------------|---------|---------|
| `-pcp N` / `--prefill-context-parallel-size N` | `1` | Enable PCP with size `N` (`world = tp × pcp`) |
| `ATOM_PCP_MOE_MERGE` | `1` | Whether to shard MoE across the PCP ranks too |
| `--enable-tbo [prefill\|all]` | off | Overlap compute with PCP communication. With PCP, only prefill TBO is supported, and only when `ATOM_PCP_MOE_MERGE=1` and `-tp 1` |
| `--no-enable_chunked_prefill` | chunked on | Disable chunked prefill. Recommended with PCP (see [Tuning for long sequences](#tuning-for-long-sequences)) |
| `--max-num-batched-tokens N` | `16384` | Max tokens scheduled per step. Raise (e.g. `131072`) for long-sequence PCP so a full long prompt is prefilled in one step |

| Goal (8 GPUs) | Command |
|------|---------|
| Long-context prefill | `-tp 4 -pcp 2` |
| Long-context prefill + overlap | `-tp 1 -pcp 8 --enable-tbo` |
| Disable PCP (baseline) | `-tp 8 -pcp 1` |

> **TBO requires `-tp 1`.** Two-batch overlap is only supported with
> `ATOM_PCP_MOE_MERGE=1` **and TP=1** (all GPUs go to PCP, e.g. `-tp 1 -pcp 8`).

## CLI usage

```bash
-pcp N                          # or --prefill-context-parallel-size N; world = tp × pcp
--enable-tbo                    # prefill-only TBO overlap; requires ATOM_PCP_MOE_MERGE=1 and -tp 1 (prefill only supported with PCP)
```

```bash
ATOM_PCP_MOE_MERGE=1            # default: shard MoE across PCP ranks (gather/scatter)
ATOM_PCP_MOE_MERGE=0            # run MoE per-rank on its 1/pcp shard, no extra MoE comm
```

`ATOM_PCP_MOE_MERGE` only has an effect when PCP is enabled (`pcp > 1`):

| Value | MoE behaviour | When to use |
|---|---|---|
| `1` (default, recommended) | PCP is folded into the MoE tensor/expert sharding, so MoE weights are also sharded across PCP ranks. Lowers per-GPU MoE weight memory, at the cost of one routed-rows gather (hidden states with their top-k weights and ids) and one reduce-scatter per MoE layer (which TBO overlaps). | Most deployments |
| `0` | Each GPU runs MoE independently on its `1/pcp` shard with no extra MoE communication; MoE weights are replicated across PCP ranks. | Avoid extra MoE comm and have memory headroom for replicated MoE weights |

## Launching server

### DeepSeek-V4: TP4 + PCP2 (8 GPUs)

```bash
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-V4 \
    -tp 4 -pcp 2 \
    --kv_cache_dtype fp8
```

### DeepSeek-V4: TP1 + PCP8 + prefill TBO overlap (8 GPUs)

TBO requires `ATOM_PCP_MOE_MERGE=1` (the default) **and `-tp 1`** — put every GPU
into PCP.

```bash
ATOM_PCP_MOE_MERGE=1 \
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-V4 \
    -tp 1 -pcp 8 \
    --enable-tbo \
    --kv_cache_dtype fp8
```

Tips:
- `-tp 8 -pcp 1` (or omitting `-pcp`) disables PCP and serves as the baseline.
- `--enable-tbo` overlaps the MoE communication introduced by
  `ATOM_PCP_MOE_MERGE=1`. It only helps in that mode: with `ATOM_PCP_MOE_MERGE=0`
  there is no MoE communication to overlap, so TBO is auto-disabled (a warning is
  logged).
- `--enable-tbo` additionally requires `-tp 1`; with `tp > 1` it **may hang** under
  long-sequence / high-concurrency workloads (not yet supported). Give all GPUs to
  PCP instead, e.g. `-tp 1 -pcp 8`.
- Under PCP, TBO uses a **request-boundary split** (each micro-batch is a whole
  subset of requests) instead of the token-midpoint split used without PCP.
- `--torch-profiler-dir ./log` can be added to collect traces for performance
  analysis.

## Tuning for long sequences

PCP targets long-prefill TTFT, but the default scheduler settings work against it. When serving long prompts:

- **Disable chunked prefill** (`--no-enable_chunked_prefill`), or enlarge the chunk (`--attn_prefill_chunk_size`). It is on by default and splits a long prompt across steps, so PCP gets fewer tokens to shard per step and TBO's request-boundary split (needs ≥2 whole sequences per step) falls back to the non-overlapped path.
- **Raise `--max-num-batched-tokens`** to `131072` (≥ `input_len`; ≥ `2 × input_len` for TBO's balanced split). The default `16384` forces a long prompt across multiple steps instead of prefilling it in one.
- **Avoid PCP for long-decode workloads.** PCP shards only prefill; decode runs unsharded. A large `output_len` is decode-dominated, where PCP adds no benefit and can raise TPOT — use plain TP/EP.

Example (long-context prefill, chunked off, larger batch budget):

```bash
ATOM_PCP_MOE_MERGE=1 \
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-V4 \
    -tp 1 -pcp 8 --enable-tbo \
    --no-enable_chunked_prefill \
    --max-num-batched-tokens 131072 \
    --kv_cache_dtype fp8
```

## Performance baseline

Benchmark against a running server with a long input length (PCP targets prefill):

```bash
python -m atom.benchmarks.benchmark_serving \
  --model=deepseek-ai/DeepSeek-V4 --backend=vllm --base-url=http://localhost:7777 \
  --dataset-name=random \
  --random-input-len=32768 --random-output-len=512 \
  --num-prompts=128 --max-concurrency=64 \
  --request-rate=inf --ignore-eos
```

Compare `-tp 4 -pcp 2` against the `-tp 8` baseline and watch **Mean TTFT** and
output throughput; the gap widens as `--random-input-len` grows.

> PCP was introduced in [ROCm/ATOM#1220](https://github.com/ROCm/ATOM/pull/1220),
> which reported, on 8×MI300X/MI300A/MI325X (gfx942) for `-tp 4 -pcp 2` vs `-tp 8`, a **35–43%** Mean-TTFT
> reduction and up to **~49%** higher throughput on long prefill. Actual gains
> depend on model, sequence length, and hardware.

### PCP + TBO (prefill overlap)

TBO's benefit is **hardware-dependent**:

- **MI300X/MI300A/MI325X** (gfx942): current testing shows PCP + TBO gives **almost no gain** over PCP
  alone — the overlap does not meaningfully hide the MoE communication on this
  hardware. Prefer plain PCP (`-tp 4 -pcp 2`) here.
- **MI355X/MI350X** (gfx950): PCP + TBO **does** deliver a speedup. Enable it with
  `ATOM_PCP_MOE_MERGE=1 -tp 1 -pcp 8 --enable-tbo`.

Because TBO requires `-tp 1`, compare TBO configs against the matching `-tp 1`
PCP baseline (not the `-tp 4 -pcp 2` numbers above).

## Constraints & Compatibility

| Constraint | Notes |
|-----------|-------|
| Models | DeepSeek-V4 only (more coming) |
| World size | `tp × pcp ≤ 8`; multi-node not yet validated |
| PCP + DP-attention | Not supported (raises at startup) |
| PCP + TBO decode (`--enable-tbo all`) | Not supported (raises at startup); use `--enable-tbo` prefill-only |
| `ATOM_PCP_MOE_MERGE=0` + `--enable-tbo` | TBO auto-disabled (warning logged) |
| PCP + TBO with `tp > 1` | **Not supported.** May hang under long-sequence / high-concurrency workloads. TBO requires `-tp 1` (all GPUs in PCP, e.g. `-tp 1 -pcp 8`) |
| PCP + Ulysses SP (`-sp`) | `-sp N` runs on the PCP rank dimension, so it does not combine with `-pcp` (refused at startup). Its MoE is TP-sharded across the SP ranks, and `ATOM_PCP_MOE_MERGE` is ignored. See `docs/distributed_guide.md` |

PCP + TBO **prefill** is supported only with `ATOM_PCP_MOE_MERGE=1` **and
`-tp 1`**. Decode is unchanged by PCP in all configurations.

## How it works

1. At the start of the prefill forward, the token sequence is split round-robin
   across the PCP ranks (token `i` → rank `i % pcp`), padded so the count divides
   evenly.
2. Each rank runs attention / indexer / compressor on its `1/pcp` token shard.
   The full KV is kept on every rank (all-gathered as needed), so the attention
   kernels are unchanged.
3. MoE either runs on the local `1/pcp` shard (`ATOM_PCP_MOE_MERGE=0`) or
   (`=1`, default) routes the local shard, gathers the routed rows -- hidden
   states with their top-k weights and ids, in the format the experts take
   (MXFP8 where they take it) -- to the full sequence inside `FusedMoE`, and
   reduce-scatters the routed experts' output back. The shared expert runs on
   the local shard only.
4. After the final layer, the `1/pcp` hidden states are all-gathered back to the
   full sequence, the original token order is restored, and the LM head runs.
5. Decode is untouched: every rank keeps the full KV and runs normally, so PCP
   adds no decode-time cost.

## Source Files

| File | Description |
|------|-------------|
| `atom/model_engine/arg_utils.py` | `--prefill-context-parallel-size`, `--enable-tbo` CLI |
| `atom/utils/envs.py` | `ATOM_PCP_MOE_MERGE` |
| `atom/distributed/pcp_utils.py` | PCP communication and helper primitives |
| `atom/models/deepseek_v4.py` | DeepSeek-V4 PCP forward path and MoE handling |
| `atom/model_ops/attentions/deepseek_v4_attn.py` | PCP attention metadata (incl. PCP + TBO prefill) |
| `atom/model_engine/model_runner.py` | PCP token split and PCP + TBO grouping |
| `atom/model_engine/llm_engine.py` | PCP / TBO / DP-attention validation |

---

# Decode Context Parallel (DCP) Guide

For long-context / large-batch decode, the bottleneck is the **KV cache**. With
**MLA** (Multi-head Latent Attention, e.g. DeepSeek) the KV is a single latent
head, so Tensor Parallel (TP) cannot shard it — every TP rank holds the **full**
KV cache and repeats the full decode attention. KV memory therefore does not
shrink with TP, capping context length and batch size.

**Decode Context Parallel (DCP)** shards the KV cache along the **sequence
dimension** across a DCP process group: token `i` lives on rank `i % dcp`, so
each GPU stores only `1/dcp` of the KV and does `1/dcp` of the decode attention
work. This lowers per-GPU KV memory (longer context / larger batch) and decode
attention cost. Unlike PCP, **DCP does not add GPUs** — it sub-partitions the
existing TP ranks, so `world = tp` and `tp` must be divisible by `dcp`.

```
  dcp = 2, KV tokens: 0 1 2 3 4 5
    GPU (dcp rank 0):  0   2   4      ← each GPU keeps 1/dcp of the KV cache
    GPU (dcp rank 1):    1   3   5
  Decode: all-gather Q (all heads) → each rank runs attention over its local
  1/dcp KV (returns LSE) → LSE-correct + reduce-scatter combines the partial
  outputs back to each rank's head slice.
```

> **Model support.** DCP supports **dense MLA** models (e.g. DeepSeek-V3 / R1),
> **DeepSeek Sparse Attention (DSA / sparse MLA)** models (e.g.
> DeepSeek-V3.2-Exp), and **hybrid KDA + MLA** models (**Kimi-K3**), covering
> both prefill and decode. For **dense MLA**, both the ATOM server and the
> vllm-atom plugin paths are validated. For **sparse MLA (DSA)** and **Kimi-K3**,
> the ATOM server path is validated; the **vllm-atom plugin path is not yet
> verified**.
>
> **DSA + DCP + MTP.** Speculative decode (MTP, `q > 1`) works with sparse
> attention under DCP as well as dense MLA (gfx950) — see the DCP Constraints &
> Compatibility table below. Validated on GLM-5.2-FP8, fp8 KV,
> `num_speculative_tokens=3`, dcp8; other `num_speculative_tokens` values, KV
> dtypes, and DCP sizes follow the same dense-MLA support matrix but have not
> been independently re-checked on sparse.

## When to use DCP

- **Best fit**: long-context / large-batch **decode** on MLA models — dense MLA
  (V3 / R1), sparse MLA / DSA (V3.2-Exp), and hybrid KDA + MLA (Kimi-K3) — where
  the full-replicated KV cache limits context length or batch size.
- **Requires**: `tp % dcp == 0`; `world = tp` (DCP reuses TP GPUs, it does *not*
  add any). E.g. `-tp 8 -dcp 8` or `-tp 8 -dcp 2` on 8 GPUs.
- **Composes with**: prefix caching and chunked prefill (both supported under
  DCP); `--kv-cache-dtype fp8` (per-tensor scale); **speculative decode** —
  **MTP** (`--method mtp`, `num_speculative_tokens` 1–3) on both dense MLA
  and sparse / DSA, and **DSpark** (`--method dspark`) on Kimi-K3. Dense MLA
  and DSpark need a persistent decode aiter serves at every query length the
  layer runs (gfx950, or gfx1250 with `AITER_MLA_DECODE_PS1_FLYDSL=1`, where
  128 gathered heads is refused); sparse / DSA needs, off gfx950, the
  persistent sparse DCP decode (see the support matrix below).
- **Little benefit / avoid**: short-context, KV-memory-plentiful workloads —
  DCP adds per-step decode communication (Q all-gather + output reduce-scatter)
  that isn't worth it when KV memory isn't the constraint.

## Quick Reference

| Flag / Variable | Default | Purpose |
|-----------------|---------|---------|
| `-dcp N` / `--decode-context-parallel-size N` | `1` | Enable DCP with size `N`. `world = tp`; requires `tp % N == 0` |
| `--dcp-config '{...}'` | see below | JSON dict of the four DCP knobs (`interleave_size`, `enable_query_replication`, `enable_project_before_merge`, `comm_backend`). Unknown keys raise. See [`--dcp-config`](#--dcp-config-the-four-dcp-knobs) |
| `--kv-cache-dtype fp8` | `auto` | Supported with DCP (per-tensor scale). `auto`/`bf16` also fine |
| `--enable_prefix_caching` | on; `--no-enable_prefix_caching` disables it | Supported with DCP |
| `--enable_chunked_prefill` / `--no-enable_chunked_prefill` | on | Chunked prefill is supported with DCP; on by default |

| Goal (8 GPUs) | Command |
|------|---------|
| Max KV capacity (all ranks in one DCP group) | `-tp 8 -dcp 8` |
| Partial DCP | `-tp 8 -dcp 2` (four DCP groups of 2) |
| Disable DCP (baseline) | `-tp 8 -dcp 1` (or omit `-dcp`) |

## CLI usage

```bash
-dcp N                          # or --decode-context-parallel-size N; world = tp, tp % N == 0
--dcp-config '{"..."}'          # JSON dict of DCP tuning knobs; see below
```

## `--dcp-config`: the four DCP knobs

Everything DCP-specific beyond `-dcp N` lives in one JSON dict rather than four
top-level flags. It is parsed straight into `DCPConfig` (`atom/config.py`), and
**unknown keys raise** so a typo fails at startup instead of silently doing
nothing.

```bash
--dcp-config '{"interleave_size": 16, "enable_query_replication": true}'
```

| Key | Type | Default | What it does |
|-----|------|---------|--------------|
| `interleave_size` | int | `1` | KV-cache interleave granularity `S`: token `i` lives on DCP rank `(i // S) % W`. `1` = token-level round-robin |
| `enable_query_replication` | bool | `true` | Replicate the MLA query projection across the DCP group at load time, so each rank produces the whole group's head set locally and the per-step decode AllGather Q disappears |
| `enable_project_before_merge` | bool | `true` | Apply the V up-projection *before* the DCP output merge, so the merge exchanges `v_head_dim` per head instead of `kv_lora_rank` |
| `comm_backend` | str | `"auto"` | Which collective pattern merges the per-rank partial attention: `"auto"`, `"a2a"`, `"ag_rs"` or `"mailbox"` |

> **Three of the four default to the new behaviour.** A control run that wants
> the old path must say so **explicitly** — passing nothing re-runs the new
> configuration, which silently turns an A/B into a no-op:
>
> ```bash
> --dcp-config '{"enable_query_replication": false, "enable_project_before_merge": false, "comm_backend": "ag_rs"}'
> ```

### `interleave_size`

Block-level interleave (`S > 1`) keeps `S` consecutive tokens on one rank
instead of striping every token. Constraints, all asserted at startup:

- `1 <= interleave_size <= kv_cache_block_size`
- `kv_cache_block_size % interleave_size == 0` when `S > 1` — the local-index
  math `(i // (S*W)) * S + i % S` depends on it
- `S > 1` requires `-dcp > 1`, and is **incompatible with speculative decode**
  (the `qlen>1` verify cprr MLA kernel assumes token-level interleave)

### `enable_query_replication` (QREP)

Removes one collective per decode step by paying for it once at load time. It is
**auto-disabled with a warning** (not an error) when the combination is not
wired, so it can default on without breaking mixed runs:

| Condition | Reason logged |
|-----------|---------------|
| `-dcp 1` | `decode_context_parallel_size <= 1 (no DCP group)` — no AllGather Q to remove |
| fp4 (`ATOM_USE_TRITON_MXFP4_BMM=1`) | `fp4 (mxfp4) BMM weights` — different scale structure |

QREP composes with **MTP** (dense MLA and sparse / DSA): it only changes how
`q_out` is produced, and the verify path's mask keys off the KV side, not
`q_out`'s provenance — the two are independent. Validated both ways: GLM-5.2-FP8
sparse, dcp8, MTP=3 (gsm8k, QREP on/off agree within stderr) covers the sparse
indexer's verify path; Kimi-K3 + DSpark, dcp8 (gsm8k 0.98/200, nshot=5) covers
dense MLA's `cprr` kernel running on a QREP-produced `q_out` — the combination
the removed `speculative_config` gate used to block.

**Sparse (DSA) prefill** can use QREP too, opt-in via `ATOM_DCP_PREFILL_QREP=1`.
It applies to the `q` transport only: a step that takes the `kv` transport
(`ATOM_DCP_SPARSE_PREFILL`, `auto` by default) all-gathers KV rows instead and
attends this rank's own heads, so it neither gathers nor replicates q.
Past `index_topk` context (2048 for GLM-5.2) prefill runs the absorbed MLA
kernel and, like decode, AllGathers Q over the DCP group; through pynccl that
gather lands rank-major, so `all_gather(dim=1)` also copies the whole gathered q
back to token-major. With the env set, each rank projects the group's heads
itself and both disappear, at the cost of a group-wide q GEMM + `W_K` bmm per
prefill token. Dense prefill (context ≤ `index_topk`) never gathers q and is
unaffected. Numerics: prefill then uses `W_K_qrep`, which is quantized with one
scale across the group's heads rather than per rank -- the same weight decode
already uses.

A layer falls back to AllGather automatically, instead of enabling QREP
incorrectly, for either of two reasons: `q_proj` was never built with the QREP
override (target models, MTP, eagle3, and DSpark are all wired today, so this
is a safety net for a future model that isn't), or it was, but its on-disk
quant type is one `_local_q_proj`'s row view cannot narrow (e.g. mxfp4).

To confirm QREP actually took effect (the config flag being `true` is not the
same as it running): a wired layer logs `enable_query_replication is on and
active ...` once per process; an unwired one logs `... layer N's <reason> --
falling back to AllGather Q for it` once per layer, naming whichever of the
two reasons above applies. The positive line only says QREP is on
*somewhere* — on a fully wired model, check for the **absence of any
fallback line** to confirm every layer got it.

Costs KV budget: replicating the query heads shrinks the KV pool by roughly
5% (measured on DeepSeek-R1 tp8/dcp8: 235 016 → 221 020 blocks). Before this
change, `speculative_config` unconditionally disabled QREP, so upgrading an
existing MTP/eagle3/DSpark + DCP deployment now applies this cost where it
didn't before, with no config change on your part — check KV capacity at
startup if tuned tightly, or pass
`--dcp-config '{"enable_query_replication": false}'` to opt back out.

**No effect under the vLLM plugin** (confirmed harmless, not just
unverified): ATOM's global config always reports `decode_context_parallel_size
= 1` in vLLM-plugin mode, deliberately, so QREP never activates there and
`q_proj` stays plain per-rank width. This can't surface as a bug — the
plugin's `AttentionForVllmMLA` has its own, separately-named forward
implementation that never touches any QREP-aware code path in `MLAAttention`
— just a missed optimization, not a correctness risk.

### `enable_project_before_merge` (PBM)

The merge is a per-(token, head) scalar weighting plus a cross-rank sum, and
`W_V` is a per-head linear map, so the two commute — the merged output is the
same either way, but merging *after* the projection moves `v_head_dim` per head
instead of `kv_lora_rank`. The payload ratio is `kv_lora_rank / v_head_dim`:

| Model | Ratio |
|-------|-------|
| DeepSeek-R1 / V3.2 | 4x |
| GLM-5.2 (`v_head_dim=256`) | 2x |

Covers decode and the `q` transport of sparse prefill; a `kv` sparse prefill
step (`ATOM_DCP_SPARSE_PREFILL`) has no merge, so PBM does not apply to it.
Costs a DCP-group-wide copy of `W_V` (gathered at load time). Auto-disabled
for fp4 and for `-dcp 1`.

### `comm_backend`

The backends implement the same LSE-weighted sum, with floating-point
differences from accumulation order. Packed `a2a`
bit-preserves fp32 LSE in two 16-bit slots when its buffer is bf16/fp16.
Head-major prefill instead sends LSE as plain fp32 in a separate all-to-all.
It requires PBM, `ATOM_MLA_ABSORB_BF16=1`, an `a2a` or `mailbox` backend,
and more than 32 prefill rows (mailbox uses A2A for prefill). Eligible BF16
prefills of at most 32 rows retain the packed tail and its single collective.
This keeps the measured small-prefill range off the extra LSE collective.
The default FP8 `W_V_dcp`, FP4 and fused output quantization keep the packed
layout at every row count.

| Value | Pattern | Collectives |
|-------|---------|-------------|
| `auto` (default) | `mailbox` on gfx950 with DCP > 1 when decode TBO and plugin mode are off, `a2a` otherwise; the choice is logged at startup | |
| `a2a` | packed output and LSE share one all-to-all, including eligible BF16 prefills of at most 32 rows; head-major prefill above 32 rows exchanges output and LSE separately, then combines locally | 1 packed / 2 head-major |
| `ag_rs` | AllGather LSE + local correct + ReduceScatter output | 2 |
| `mailbox` | decode only: aiter's FlyDSL `dcp_lse_combine`, one launch that stores each owner's rows and LSEs into its IPC-mapped mailbox and combines them there | **0** (no collective launch) |

Packed `a2a` saves one collective launch and synchronization compared with
`ag_rs`. Head-major prefill instead avoids packing the output and sends its
LSE separately.

`mailbox` needs aiter `78a14ae5d` or later (aiter PR #6972 and #7943) and
FlyDSL >= 0.5.0. That is required, not detected: an aiter without
`aiter.ops.flydsl.dcp_mailbox` or a FlyDSL older than 0.5.0 fails at startup
(set `comm_backend` to `a2a`), and an aiter from `d223b16cf` up to `78a14ae5d`
runs the earlier tagged mailbox, without the agreed allocation fallback. When
the peer memory cannot be allocated
or mapped (e.g. a DCP group spanning nodes), it logs a warning once and merges
with `a2a` on every rank. Plugin mode takes `a2a` at startup, for `auto` and an
explicit `mailbox` alike. Only graph-captured decode steps take it: an eager
call re-traces the FlyDSL kernel on the host every time (about 77 ms a call on
Kimi-K3 at DCP8), which a capture pays once, so eager steps and prefill merge
with `a2a`. An explicit `mailbox` is refused together with decode TBO
(`--enable-tbo all`); `auto` takes `a2a` there. After graph capture the ranks
check that they captured the same number of mailbox merges and refuse to serve
otherwise, since a rank one launch ahead would pair every later merge with the
wrong peer call. The first startup builds a few kernels (one per token tile and
row-mask variant); set `comm_backend` to `a2a` to opt out.
A merge larger than `2^21` elements (tokens x all heads x head dim: 128 tokens
on GLM-5.2 at DCP4, 170 on Kimi-K3 at DCP8) takes `a2a`. Measured on MI355X in
a CUDA graph, the mailbox leads RCCL on GLM-5.2 up to 512 tokens and on
Kimi-K3 through 160 tokens; at 192 tokens, where the combine's token tile
steps from 4 to 8, Kimi-K3 falls behind. Its peer buffer, `2 x ranks x tokens
x local heads x (2 x head dim + 4)` bytes with `tokens = min(max_num_seqs x (1
+ num_speculative_tokens), 2^21 / (ranks x local heads x head dim))`, at most
about 8 MiB on both models, is mapped at model build, so it comes out of the
KV budget. The combine does not quantize: with a per-token FP8 `o_proj` its
output is quantized by `o_proj` itself.

## Launching server

### ATOM server — DeepSeek-R1: TP8 + DCP8 (8 GPUs)

```bash
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-R1 \
    -tp 8 -dcp 8 \
    --kv_cache_dtype fp8        # or bf16; fp8 uses a per-tensor scale
```

### vllm-atom plugin — DeepSeek-R1: TP8 + DCP8 (8 GPUs)

```bash
vllm serve deepseek-ai/DeepSeek-R1 \
    --tensor-parallel-size 8 \
    --decode-context-parallel-size 8 \
    --kv-cache-dtype bfloat16 \
    --async-scheduling \
    --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
```

### ATOM server — DeepSeek-R1: TP8 + DCP8 + MTP (8 GPUs, gfx950)

```bash
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-R1 \
    -tp 8 -dcp 8 \
    --kv_cache_dtype fp8 \       # bf16 or fp8; both support MTP under DCP
    --method mtp --num-speculative-tokens 3
```

### ATOM server — Kimi-K3: TP8 + DCP8 (8 GPUs, gfx950)

`-dcp 8` is the only addition to the [Kimi-K3 recipe](../recipes/Kimi-K3.md)
launch; every other flag keeps its recipe value. See
[DCP on Kimi-K3](#dcp-on-kimi-k3-hybrid-kda--mla) for what DCP does and does not
shard on a hybrid model.

```bash
python -m atom.entrypoints.openai_server \
    --model moonshotai/Kimi-K3 \
    --kv_cache_dtype fp8 -tp 8 -dcp 8 \
    --trust-remote-code \
    --max-model-len 16384 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.93 \
    --block-size 128 \
    --no-enable_prefix_caching \
    --online_quant_config '{"global_quant_config": "ptpc_fp8", "exclude_layer": ["lm_head", "model.embed_tokens", "*self_attn.[qkv]_conv1d*", "*block_sparse_moe.experts*", "*block_sparse_moe.routed_expert_*", "*vision_tower*", "*mm_projector*"]}'
```

### ATOM server — Kimi-K3: TP8 + DCP8 + DSpark (8 GPUs, gfx950)

Add the [DSpark](../recipes/DSpark.md) flags to the command above; the draft is
a separate checkpoint. See
[DCP + Speculative Decode](#dcp--speculative-decode-mtp--dspark).

```bash
python -m atom.entrypoints.openai_server \
    --model moonshotai/Kimi-K3 \
    --draft-model Inferact/Kimi-K3-DSpark \
    --kv_cache_dtype fp8 -tp 8 -dcp 8 \
    --method dspark --num-speculative-tokens 2 \
    --trust-remote-code \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.93 \
    --block-size 128 \
    --no-enable_prefix_caching
```

Tips:
- `-tp 8 -dcp 1` (or omitting `-dcp`) disables DCP and serves as the baseline.
- `--kv_cache_dtype fp8` further lowers KV memory; DCP uses a per-tensor scale
  (per-token / per-group fp8 layouts are not yet supported).
- **MTP under DCP needs a persistent decode aiter serves at every query length
  the layer runs** (the verify's k + 1 and the one-row draft steps; every length
  from 1 to k + 1 under the vLLM plugin or DSpark's `confidence_schedule`): gfx950, or
  gfx1250 with `AITER_MLA_DECODE_PS1_FLYDSL=1` below 128 gathered heads (PS1
  takes 128 heads at one query row only, so e.g. DeepSeek-R1 at `-tp 8 -dcp 8`
  is refused there). Sparse / DSA layers with MTP under DCP run on gfx950 in
  either decode mode and elsewhere only on the persistent sparse DCP decode
  (aiter's persistent decode with LSE at the gathered width, page size 1).
  Dense MLA works with both bf16 and fp8 KV cache for `num_speculative_tokens`
  1–3 — see [DCP + Speculative Decode](#dcp--speculative-decode-mtp--dspark).

## How it works

1. **KV cache layout.** The cache is interleaved across the DCP group: token `i`
   lives on rank `i % dcp`, so each rank holds only `1/dcp` of the KV. Blocks are
   allocated in *virtual blocks* of `block_size × dcp` global tokens: a single
   block id — shared by all ranks — maps, on each rank, to that rank's own
   physical block of `block_size` interleaved (every-`dcp`-th) tokens. Since one
   block-table entry now spans `dcp×` more tokens, a sequence of a given length
   needs `dcp×` fewer block-table entries than the same `block_size` without DCP.
2. **Prefill KV write.** New-token KV is written interleaved via `slot_mapping`
   (`-1` for tokens this rank does not own). The cached prefix (prefix-cache /
   chunked-prefill) **context** is read by gathering the local compressed KV,
   **AllGather** across the DCP group, reorganizing to per-sequence layout
   (`reorg_kvcache`), then `kv_b_proj` + attention — producing the context
   `(out, LSE)` (LSE-merged across chunks when there is more than one). That
   context output is then LSE-merged with the new-token (suffix) self-attention
   to form the final output (standard chunked-prefill prefix+suffix merge).
   (This is the *compressed-KV AllGather* scheme.)
3. **Decode.** All-gather Q (all heads) → each rank runs attention over its local
   `1/dcp` KV and returns per-token LSE → all-gather LSE, correct each rank's
   partial output, and reduce-scatter so every rank ends with its head slice.
4. **fp8 KV cache.** Per-tensor scale. Decode all-gathers the *quantized* fp8 Q
   (a copy-only collective — safe); the prefill context path dequantizes the
   AllGathered compressed KV before `kv_b_proj`.

## DCP on Kimi-K3 (hybrid KDA + MLA)

Kimi-K3 is not a pure MLA model: of its 93 decoder layers, **24 are MLA
full-attention** and **69 are KDA linear-attention**. DCP shards the paged latent
KV of the 24 MLA layers exactly as it does on a dense MLA model. The KDA layers
hold a **per-request recurrent state** rather than a paged cache, so there is
nothing for DCP to shard there and that state stays replicated — the per-GPU
memory DCP frees on K3 is the MLA share only, not the whole attention footprint.

**Query-head width depends on the dispatch path.** K3 has 96 query heads, so
at `-tp 8` each rank owns 12 and DCP uses `12 × dcp` group-wide heads: 24 at
dcp2, 48 at dcp4 and 96 at dcp8. A one-row persistent decode rounds to a
multiple of 16 up to 128: 24 becomes 32, while 48 and 96 are retained. AITER
selects a native kernel or a head fold based on the architecture and dtypes. A
fold rebuilds query/KV indptrs to preserve the round-robin position mapping.
Non-persistent decode uses its dtype-specific table (16/32/128 for bf16,
16/128 for fp8), so its gathered 96 is padded to 128. A persistent decode of
more than one query row (speculative decode) pads to one width that runs at
every query length the layer decodes (see
[DCP + Speculative Decode](#dcp--speculative-decode-mtp--dspark)): the widest
AITER names for those calls (`get_mla_decode_num_heads`, 96 included), or else
the next kernel head count that runs at every length. Where there is none,
speculative decode + DCP refuses at model construction.

Sparse prefill selects its width separately. The eligible persistent path
queries AITER for native support at candidate multiples of 16. BF16 keeps the
established 16/32/64/128 buckets, so 48 pads to 64 and 96 pads to 128.
Only the 128-head BF16 width binds the small-prefill head-group path.
Folded or unknown persistent support uses those
same buckets and rebuilds each layer's plan; non-persistent prefill keeps its
16/128 table unless the eligible FP8 gqa64 route applies. Beyond 128,
DCP decode warns and passes the rounded width to aiter; sparse prefill also
warns and returns a rounded, unverified width. These widths are outside the
range validated for these ATOM DCP paths. Subsequent dispatch depends on the
aiter version and configuration; support is not guaranteed. Lower `-dcp` or
raise `-tp` rather than relying on a fallback.

DeepSeek-R1 never needed this: 128 heads at `-tp 8` is 16 per rank, and the dcp8
gather lands on 128 exactly.

At dcp1 nothing is gathered, and K3's 12 heads a rank can dispatch as 12
instead of 16; "Decode query-head width" in the model ops guide lists when.
Under DCP the per-rank floor stays 16; only the gathered width matters.

### Sparse DCP persistent attention and gqa=64

This section is about DCP decode and the `q` transport of sparse prefill, which
attend the group's gathered query heads. With fp8 KV the default
`ATOM_DCP_SPARSE_PREFILL=auto` sends most sparse prefill steps to the `kv`
transport instead: it all-gathers the step's KV and attends this rank's own
heads, padded as without DCP, on the dcp=1 work plan with no merge, so none of
the gathered-width handling below applies to those steps.

With an **fp8 Q and an fp8 KV cache**, aiter serves gqa=64 only from the
**persistent** decode kernel and aborts the process otherwise (`asm_mla.cu`:
*"fp8/fp8 with gqa_ratio=64 only supports persistent mode"*).

Native sparse MLA / DSA **decode** and sparse MTP verify under DCP build one
whole-row template per step on gfx950 when AITER confirms native support at 96
or 128 gathered heads with BF16 or FP8 Q and KV, and the step has at least 32
BF16 or 16 FP8 rows (`sparse_dcp_decode_template_min_rows`; a sparse verify
counts the width its CUDA graph captured, so replay keeps the captured plan
kind). From those rows an indexer-owner layer measured faster per layer and a
shared IndexShare layer at most 0.8 us slower
([#3622](https://github.com/ROCm/ATOM/pull/3622)). Fewer rows, other widths (64
included), dtypes and arches keep the rebuild. The template uses nonempty
placeholders and one item per workgroup, then each layer patches its current
rank-local KV ranges. Shared IndexShare layers read the preceding owner's
selection. Unqualified steps keep the existing rebuild path.

Reuse is limited to 256 query rows and the exact geometry's workgroup capacity;
the backing buffers cover the configured query-width range, including
intermediate capture buckets. Every sparse DCP plan publishes only its active
work-indptr prefix, whether it qualifies for reuse or not: AITER launches from
that tensor's length, and its final GPU-written entry counts work items. This
preserves the known [empty-item
boundary](https://github.com/wuhuikx/LLM-Booster/issues/570) above 256 rows.
Rebuilding is not an unconditional numerical reference for empty rows.

A consumer with fewer query rows than the template (an unpadded drafter)
rebuilds into one fallback set the builder preallocates at init, leaving the
template for later layers. Every sparse consumer runs at the builder's gathered
width and dtype; a mismatch is a bug and asserts. Steps whose builder cannot
qualify a template rebuild in their preallocated buffers.

Persistent **sparse prefill** builds a work plan at the selected prefill head
width. An owning layer patches its KV ranges only when AITER confirms native,
unfolded support for the actual query and KV dtypes at that width. Folded or
unknown plans are rebuilt from that layer's compacted indices; shared layers
reuse the preceding owner's plan. The eligible gfx950 FP8 gqa64
non-persistent prefill path needs neither a work plan nor per-layer patches.

The decode configuration described here is native, non-speculative serving
with page size 1 and q_len=1. Sparse prefill uses per-token virtual q_len=1 rows.
Paths without persistent LSE support or the required per-layer rebuild remain
non-persistent and round a gathered 64 up to **128**.

**Sparse prefill's persistent path is not fp8-only.** Unlike the fp8-and-fp8
requirement above (which is specifically about decode's gqa=64 kernel), sparse
*prefill*'s persistent mode has no KV-dtype gate at all:
`mla_dcp_sparse_prefill_is_persistent()` checks backend support, DCP world size,
per-layer metadata rebuild, and page size. Width selection additionally queries
AITER with the query/KV dtypes: gfx942 BF16 can run persistently while folding
its heads into 16-head pseudo-batches. Those plans require per-layer rebuilds.
The native-plan decision is cached with the layer's configured width and dtypes
at initialization; small-prefill head groups rebuild their own descriptors.

GLM-5.2 has 64 query heads: on the `q` transport, `-tp 8 -dcp 8` and `-tp 4 -dcp 4` both gather
64. On gfx950, decode uses the persistent gqa64 path and eligible FP8 sparse
prefill uses the native non-persistent gqa64 kernel by default. On gfx942,
BF16 persistent prefill retains 64 heads and rebuilds folded plans per owner;
FP8 may select a wider native width. This does not claim gfx942 model qualification.

**Validated** (native ATOM, MI355 gfx950, GLM-5.2-MXFP4, fp8 KV, no
speculative decode): both `-tp 8 -dcp 8` and `-tp 4 -dcp 4` complete CUDA graph
capture, short decode, 7.7k-token sparse prefill/decode, and the full 1319
GSM8K 5-shot set. Both topologies score **flexible-extract 0.9689 /
strict-match 0.9666**. The TP8/DCP8 run also completes a 32-concurrent graph
smoke with no traceback, HIP error, or engine failure.

**Kimi-K3 validated** (ATOM server, 8×MI355 gfx950, `-tp 8 -dcp 8`, fp8 KV, full 1319
GSM8K 5-shot at 64 concurrency): **flexible-extract 0.9553 / strict-match
0.9553**, inside the [Kimi-K3 recipe](../recipes/Kimi-K3.md)'s
0.9538–0.9591 band. Prefix caching was **off** for that run, matching the
recipe — K3's KDA recurrent state cannot be reconstructed from the paged MLA
cache alone, and prefix caching combined with DCP on K3 is not part of the
validated configuration.

## DCP + Speculative Decode (MTP / DSpark)

DCP composes with two drafters: **MTP** (`--method mtp`) on both dense MLA and
sparse / DSA, and **DSpark** (`--method dspark`) on Kimi-K3. Both verify several draft tokens per
step, so decode runs with query length `q > 1`. That is where DCP's round-robin
sharding starts to matter: whenever such a decode is **causal**, its mask has to
be expressed on **global** token positions rather than the rank-local ones the
kernel sees. MTP is causal and needs that treatment; DSpark's draft block is
bidirectional and skips it.

### MTP (dense MLA and sparse / DSA)

MTP verifies `q = num_speculative_tokens + 1` tokens per step under a causal
mask, so the intra-block mask has to be applied on global positions. This is
handled by a dedicated **round-robin CP (`cprr`) MLA kernel**, selected
automatically when DCP is on, `q > 1`, and the decode is causal — that is the
**dense MLA** (V3 / R1) path. **Sparse / DSA** (V3.2-Exp, GLM's sparse
attention) reaches the same result by a different route and never selects
`cprr`: MTP verify is flattened to a per-token `q_len = 1` layout over the
sharded index cache, so there is no intra-block mask to place.

**Support matrix:**

| | Supported |
|---|---|
| GPU arch | Dense MLA: gfx950 (`cprr` kernel), or gfx1250 with `AITER_MLA_DECODE_PS1_FLYDSL=1` (PS1 kernel, which takes `g_kv_indptr`); both persistent-only, and gfx942 has no such kernel. The width must run at every query length the layer decodes (the verify's k + 1 and the one-row draft steps; every length from 1 to k + 1 under the vLLM plugin or DSpark's `confidence_schedule`), so on gfx1250, where PS1 takes 128 heads at one row only, 128 gathered heads (e.g. DeepSeek-R1 at `-tp 8 -dcp 8`) is refused. On gfx950, `AITER_MLA_USE_OPUS=1` refuses it too: the one-row decode then routes to opus, which ATOM does not count as a persistent decode with the merge's LSE. Needs `ATOM_MLA_PAGE_SIZE <= 1`. Sparse / DSA: gfx950 only |
| Method | `--method mtp` (dense MLA: `num_speculative_tokens` 1, 2, or 3 validated above; sparse / DSA has no runtime bound and the [GLM-5.2 recipe](../recipes/Agentic-GLM-5.2.md) runs it at 4 and 5 — see the Model row) |
| KV cache dtype | **bf16 and fp8** both work for all of `num_speculative_tokens` 1/2/3 (dense MLA) |
| DCP size | dcp2 / dcp4 / dcp8 all validated (`tp8`, dense MLA) |
| Model | Dense MLA (V3 / R1): full matrix above (exercises the `cprr` kernel). Sparse / DSA (GLM-5.2-FP8): validated at fp8 KV, `num_speculative_tokens=3`, dcp8 — QREP-on and QREP-off agree within combined stderr on gsm8k nshot=20 (0.9469/0.9477 vs. 0.9492/0.9492). The mechanism this section argues (sparse never selects `cprr`, so QREP's provenance is irrelevant to it) does not itself depend on the draft depth, KV dtype, or DCP size, but only `num_speculative_tokens=3`/fp8/dcp8 got this A/B; the recipe's `num_speculative_tokens=4`/`5` points run on the same mechanism without their own accuracy re-check |

**Usage** (add MTP flags to any DCP command):

```bash
python -m atom.entrypoints.openai_server \
    --model deepseek-ai/DeepSeek-R1 \
    -tp 8 -dcp 8 --kv_cache_dtype fp8 \
    --method mtp --num-speculative-tokens 3
```

Plugin path (`vllm serve`): add `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.

> **Not on gfx942.** Speculative decode + DCP raises at model construction
> wherever aiter has no persistent decode for the layer's gathered head width at
> every query length it runs — the verify's k + 1 and the one-row draft steps
> (`MLAAttention._configure_dcp_decode_head_padding`). On gfx942 the
> non-persistent decode fallback ignores the `cprr` masking and would silently
> produce wrong output, so it is rejected rather than run; on gfx1250 the same
> refusal covers 128 gathered heads, and on gfx950 it covers
> `AITER_MLA_USE_OPUS=1` (the one-row decode routes to opus, which ATOM does not
> count as persistent). Sparse / DSA layers never take `cprr` and
> are refused off gfx950, where this path is not validated. Disable either DCP
> or speculative decode there.

Accuracy: gsm8k (DeepSeek-R1, tp8, 5-shot) matches the non-speculative DCP
baseline (≈0.95) across bf16/fp8 and `num_speculative_tokens` 1/2/3.

### DSpark (Kimi-K3)

[DSpark](../recipes/DSpark.md) drafts a whole block in one parallel backbone
pass instead of `k` serial passes. Two properties decide how it meets DCP:

- **The draft shares the target's paged pool and block tables**, so it inherits
  the round-robin sharding rather than choosing its own. The draft block pass
  therefore addresses and sizes itself in **local** terms: for a global position
  `p`, the owning rank is `p % dcp` and the slot on that rank is
  `block_table[p // (block_size × dcp)] × block_size + (p % (block_size × dcp)) // dcp`;
  positions this rank does not own are written as `-1` and dropped. A sequence of
  `L` global tokens contributes `ceil((L − rank) / dcp)` local rows.
- **The draft block is bidirectional**, not causal: every one of the `T` draft
  positions attends the whole block. So even though `q > 1`, there is no mask to
  place on global positions and the `cprr` kernel is not used — the plain decode
  path is correct. (The target's own verify pass rebuilds its metadata with
  `causal` back to its default, so this never leaks.)

**Support matrix:**

| | Supported |
|---|---|
| Target model | **Kimi-K3** (`--draft-model Inferact/Kimi-K3-DSpark` or `RadixArk/Kimi-K3-DSpark`) |
| GPU arch | gfx950; gfx1250 with `AITER_MLA_DECODE_PS1_FLYDSL=1` (with ROCm/aiter#7913 the 64-head draft runs unpadded). Every arch needs ROCm/aiter#8181, whose `get_mla_decode_num_heads` ATOM imports |
| DCP size | dcp8 validated (`tp8`) |
| KV cache dtype | fp8 (per-tensor scale) |

**Validated** (8×MI355, `-tp 8 -dcp 8`, fp8 KV, `--num-speculative-tokens 2`,
full 1319 GSM8K 5-shot): **flexible-extract 0.9522 / strict-match 0.9522**, with
an **87.1% acceptance rate** (1.74 of 2 draft tokens accepted per step). The
per-step accepted-count distribution is `{0: 6.1%, 1: 13.7%, 2: 80.3%}` — 80% of
steps take the whole draft and only 6% take none, so the draft is genuinely
contributing under DCP rather than collapsing back to single-token decode.

**The RadixArk DSpark GQA draft** (`--draft-model RadixArk/Kimi-K3-DSpark`, a
SpecForge DFlash checkpoint) is the exception to the first point. It owns its
pool and stays out of the DCP group, as SGLang runs it, so every rank caches the
draft KV of every token in entries of `block_size × dcp` tokens. At `tp8 -dcp 8` with fp8 KV the draft
entry is 43% of each paged block, draft included (74% on top of the target's
MLA rows; see the [recipe](../recipes/DSpark.md)).

## Constraints & Compatibility

| Constraint | Notes |
|-----------|-------|
| Models | MLA-bearing only: **dense** (DeepSeek-V3 / R1, …), **sparse / DSA** (DeepSeek-V3.2-Exp), and **hybrid KDA + MLA** (Kimi-K3), all prefill + decode |
| World size | `world = tp`, `tp % dcp == 0` (DCP does not add GPUs) |
| fp8 KV cache | Supported, **per-tensor scale only** (per-token / per-group not supported) |
| prefix caching / chunked prefill | Supported (dense and sparse / DSA). On **Kimi-K3** the validated configuration has prefix caching **off**, per its recipe |
| Kimi-K3 KDA layers | Not sharded — the KDA recurrent state is per-request, not paged, so DCP frees only the MLA share of attention memory |
| Kimi-K3 gathered head width | On the `q` transport, TP8/DCP8 gathers 96 real heads. Native FP8 prefill may retain 96; BF16 prefill pads to 128. Decode and folded routes follow their own tables and AITER support. Widths above 128 are unverified. The `kv` transport attends only local heads. Speculative decode: one width that runs at every query length the layer decodes (the target's verify and one-row draft steps, plus every shorter verify with DSpark's `confidence_schedule`; the DSpark draft block its width T): the widest aiter names (96 included), or else the next kernel head count that runs at all of them; where there is none, speculative decode + DCP refuses at model construction. |
| gathered head width 64 | Eligible decode rebuilds persistent metadata per full IndexShare layer. Native persistent `q` prefill patches whole-row plans; folded plans and small BF16 head groups rebuild. Eligible FP8 non-persistent `q` prefill needs no plan. The `kv` transport uses the dcp=1 plan. See [Sparse DCP persistent attention and gqa=64](#sparse-dcp-persistent-attention-and-gqa64). |
| speculative decode (MTP), dense MLA | Supported on gfx950 (bf16/fp8, `num_speculative_tokens` 1–3); gfx1250 takes the same persistent PS1 path with `AITER_MLA_DECODE_PS1_FLYDSL=1` but is not validated; raises at model construction where aiter has no persistent kernel at every query length the layer runs (gfx942; gfx1250 at 128 gathered heads, e.g. DeepSeek-R1 `-tp 8 -dcp 8`) |
| speculative decode (DSpark), Kimi-K3 | Supported on gfx950, and on gfx1250 with `AITER_MLA_DECODE_PS1_FLYDSL=1` (TP8 + DCP8 on two MI455X nodes; with ROCm/aiter#7913 the 64-head draft runs unpadded); needs ROCm/aiter#8181 on every arch; validated at `tp8 -dcp 8` with `num_speculative_tokens 2` (Inferact MLA draft) and 5 (RadixArk DSpark GQA draft, which runs outside the DCP group); on gfx1250 validated at `tp8 -dcp 8` with `num_speculative_tokens 4` |
| speculative decode (MTP / DSpark), sparse / DSA | gfx950: validated on GLM-5.2-FP8 at fp8 KV, `num_speculative_tokens=3`, dcp8. Other archs: only on the persistent sparse DCP decode (aiter's persistent decode with LSE at the gathered width, the work plan rebuilt per layer, `ATOM_MLA_PAGE_SIZE=1`), else refused at model construction; on gfx1250 the decode chain (indexer exchange, PS1 FP8 decode at 96 gathered heads, LSE merge) is unit-tested against an fp32 reference at dcp 2/4/8 and verify widths 1–8, no end-to-end run yet |
| vllm-atom plugin | Validated for dense MLA only; the sparse / DSA and Kimi-K3 plugin paths are not yet verified |
| DCP + PCP | Independent dimensions (different phases); combined use not validated here |

## Source Files

| File | Description |
|------|-------------|
| `atom/model_engine/arg_utils.py` | `--decode-context-parallel-size` / `-dcp` CLI |
| `atom/config.py` | `DCPConfig` (the four `--dcp-config` knobs) + their validation; `qrep_unsupported_reason` auto-gating; DCP validation (`tp % dcp == 0`); per-layer QREP eligibility -- `q_proj_is_qrep_widened`, `q_proj_has_row_sliceable_scale`, `qrep_enabled_for_layer` |
| `atom/model_engine/block_manager.py` | Interleaved block allocation; prefix-cache virtual-block accounting |
| `atom/distributed/dcp_utils.py` | DCP distributed-access layer: `get_dcp_world_size` / `dcp_is_enabled` / `get_dcp_group` / `get_dcp_rank`; `dcp_persistent_supported` (asks aiter whether a persistent decode runs at a head width) / `dcp_prefill_merge_bf16_ok`; `mla_dcp_decode_is_persistent` / `mla_dcp_sparse_prefill_is_persistent` |
| `atom/model_ops/dcp_ops.py` | Both merge backends -- `cp_lse_ag_out_rs` (AG+RS LSE-combine) and `cp_lse_a2a` (all-to-all pack / unpack-combine kernels); `reorg_kvcache`, local compressed-KV gather, `dcp_all_gather` / `dcp_all_gather_query_heads` (custom-collective AllGather) |
| `atom/model_ops/attention_mla.py` | Server-mode DCP decode + prefix-cache / chunked-prefill context; `mla_dcp_kernel_num_heads` gathered-head-width padding; the speculative decode + DCP refusal (`_configure_dcp_decode_head_padding`); `qrep_tp_override`; the per-layer QREP decision at `MLAAttention.__init__` |
| `atom/model_ops/attentions/aiter_mla.py`, `attentions/backends.py` | DCP decode / prefill metadata (interleaved slot_mapping, local seq lens) |
| `atom/plugin/vllm/attention/layer_mla.py`, `attention/metadata.py` | vllm-atom plugin DCP decode + prefill context; persistent-metadata head sizing |
| `atom/models/kimi_k3.py` | Kimi-K3 hybrid backbone (KDA + MLA) served under DCP |
| `atom/spec_decode/eagle_proposer.py` | MTP draft loop: DCP round-robin slot for draft KV writes |
| `atom/spec_decode/dspark_proposer.py` | DSpark block draft: DCP-local slot mapping / context lengths, gathered-width work descriptors |
| `atom/model_ops/attentions/aiter_mla.py` (`prepare_mtp_decode`) | Per-draft-step DCP-local metadata rebuild; `cprr` decode selects the round-robin MLA kernel via `g_kv_indptr` |
