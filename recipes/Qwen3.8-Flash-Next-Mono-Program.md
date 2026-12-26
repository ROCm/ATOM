# Qwen3.8-Flash-Next Mono decode

Mono runs every target decoder layer of an MTP3 verify step, and the MTP drafter's layer, as one whole-layer
program per layer (FlyDSL, gfx950). The service entry is `atom/models/qwen38/mono/dispatch.py`
(`models.registry.mono_decode_installers`); the layer programs, their recipes and schedules are in
`atom/models/qwen38/mono/kernels/`.

## Deployment contract

`atom/models/qwen38/mono/config.py:config_refusal` checks it at the PLE table's construction and at install; any
other deployment runs Native for the whole model (target, drafter and the PLE table placement), decided before any
state is written.

| Item | Served configuration |
| --- | --- |
| Model | Full 48-layer Qwen3.8-Flash-Next: the Quark MXFP4 checkpoint, or the block-FP8 checkpoint (`Qwen/Qwen3.8-Flash-Next-FP8`) run with ATOM's `--online_quant_config` PTPC FP8 on the attention and GDN projections (geometry read from its `config.json`) |
| GPU / parallelism | MI355X / gfx950 with all 256 CUs (not a compute partition), TP1, no EP / DP / PP / CP / TBO, not a plugin, no KV connector but LMCache CPU offload (`lmcache_offload`) |
| Speculative decode | MTP, 3 draft tokens; either GDN verify: ReplaySSM (ATOM's default under MTP, up to 64 records) or classic (`ATOM_ENABLE_REPLAYSSM=0`) |
| Caches | `--kv_cache_dtype fp8 --index-cache-dtype bf16 --block-size 64`; the checkpoint's FP32 GDN state, or a BF16 one (`--hf-overrides '{"mamba_ssm_dtype": "bfloat16"}'`); BF16 draft caches |
| Weight cache | Block-FP8 checkpoint: `ATOM_PRELOAD` off (its experts are extended in place by the shared expert's slot, and the weight-cache daemon would keep every mapped original as well); the Quark checkpoint is served under any `ATOM_PRELOAD` |

| Step | Route |
| --- | --- |
| Target verify, 1-4 requests x 4 rows | Mono: 36 GDN + 12 QSA layer programs; the PLE layer runs Native PLE first |
| Draft first step (4 rows a request) / later steps (1 row), 1-4 requests | Mono BF16 draft program |
| Draft head | 1 row: W4 global-certificate screen; 2 / 4 rows: batched W4 screen; 3 rows and others: Native argmax (all return the BF16 head's argmax) |
| More than 4 requests, prefill, mixed steps | Native target; fallback draft (fused QSA attention; Native BF16 MLP (MXFP4 routed experts with `ATOM_QWEN38_MTP_EXPERTS_MXFP4=1`), or ATOM's FP8 MoE on the block-FP8 checkpoint) |

On the Quark checkpoint Mono reads ATOM's own MXFP4 expert tensors in place (`weights.native_experts`, aiter's
`GateMode.SEPARATED`). It keeps its own padded A8W4 copy (`GateMode.INTERLEAVE`) of every target layer's experts
(~1.6 GB a layer) only when layer 0's tensors are not in that layout (the startup log says why);
when a later layer's are not, Mono is turned off for the deployment (`MonoUnsupported`; it serves Native). On
the block-FP8 checkpoint it reads ATOM's own shuffled block-FP8 expert tensors in place (aiter's `(16, 16)` shuffle
is the MXFP8 unit layout the programs read), extended by one slot for the BF16 shared expert quantized to 128 x 128
block FP8 (~5 MB a layer). It keeps the BF16 PLE n-gram table in page-locked host memory, read over UVA (`ple.py`;
the same
mechanism as #2771, which replaces it once merged): without it the table's ~95 GB of HBM leaves no room for the
per-request state at `--max-num-seqs 160`.
`tools/qwen38_ple_fp8/merge_ple_fp8.py` builds a Quark MXFP4 checkpoint whose table is FP8 (47.7 GiB of host memory
instead of 95.4 GiB, `ple_embedding_dtype` set in its `config.json`); ATOM's Native host table then holds it.

## Enable

Mono is on by default for this deployment; `ATOM_MONO_ENABLE=0` turns it off. No other setting is needed: the GDN
programs run whichever MTP verify ATOM picks (ReplaySSM by default; the classic verify with `ATOM_ENABLE_REPLAYSSM=0`)
and read and write ATOM's checkpoint, records and pools in place, so a request moves between Mono and Native steps.

```bash
export AITER_LOG_LEVEL=WARNING
python -m atom.entrypoints.openai_server \
  --model /models/Qwen3.8-Flash-Next-Quark-MXFP4 --trust-remote-code -tp 1 \
  --gpu-memory-utilization 0.95 --max-num-seqs 160 \
  --max-num-batched-tokens 16384 --max-model-len 262144 \
  --block-size 64 --kv_cache_dtype fp8 --index-cache-dtype bf16 \
  --enable-prefix-caching --method mtp --num-speculative-tokens 3 \
  --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","*mlp.gate","*shared_expert_gate","*mlp.experts*","*mlp.shared_expert*","*hyper_connection*","*indexer*","*.ple.*","model.visual.*","mtp.*"]}'
```

The server log names the outcome: `Qwen mono off: <reason>` for a refused deployment (a warning when only an engine
switch is off: non-BF16 draft caches, more than 64 ReplaySSM records); otherwise
`Qwen mono: GDN verify ReplaySSM (16 records); checkpoint family <family>` (`classic` for the classic verify;
`<family>` is `quark_attnfp8` or `qwen_fp8block`), `Qwen mono draft: layer 48 (bf16) hooked ...
served [...]` and `Qwen mono: 48 layers ... served [...]`. Every served shape is built at startup; one that does not
build stops the server (`ATOM_MONO_ENABLE=0` then serves the deployment Native). A Native control run sets
`ATOM_MONO_ENABLE=0`.

`--model` may be a local directory or a hub id already in the hub cache (Mono reads the checkpoint's files).

## Validate

- Unit tests: `tests/test_qwen38_mono.py` in the CPU suite (deployment refusals, served steps, metadata puts,
  pool and expert layout checks, the fallback draft's attention path) and `tests/gpu/test_qwen38_mono.py` in the
  GPU suite (the verify prep and draft metadata launches, the PLE table lookup). The block-FP8 family:
  `tests/test_qwen38_mono_fp8.py` in the CPU suite (which quantization configurations are that family, the block
  quantization helpers, the shared expert's slot, the expert layout checks) and
  `tests/compile_only/models/test_qwen38_mono_fp8_build.py` in the compile-only suite (its layer programs through the
  startup resource gate, `TargetRunner`'s weight wiring for each family, the drafter's fallback to ATOM's MoE).
- Kernels: compile the 16 programs (target `delta` / `qsa` and draft `mtp` S4 / S1, batches 1-4) on MI355X SPX and
  compare normalized ISA, resources and stage lists with the accepted build.
- Service: same-card Native -> Mono -> Native with fixed prompts; the GPU trace must contain the `flash_delta` and
  `flash_qsa` program symbols (the draft program is a `flash_qsa` build). Accuracy: the full 1319-question GSM8K
  under real MTP (no forced acceptance). Compare scores, not text: under real MTP the greedy text of a build
  differs run to run, and under a forced acceptance length the output does not depend on the prompt.
