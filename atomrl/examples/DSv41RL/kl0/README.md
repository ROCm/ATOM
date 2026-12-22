# DeepSeek-V4.1-Flash LoRA RL with bitwise train-rollout parity (KL=0)

Routed-expert LoRA DAPO on one node of 8 MI355X in which the rollout's log-probabilities (ATOM), the recomputed
old-policy log-probabilities and the training forward's (AtomRL / Megatron) are **bitwise identical** for every
response token, so the train-rollout KL is exactly 0 at every step. The report, in Chinese, with the measurements:
[`../report/lora-kl0.zh.md`](../report/lora-kl0.zh.md). How to reproduce each of its
numbers: [`REPRODUCE.md`](REPRODUCE.md).

Status: an experimental configuration, not the AtomRL default. Validated for LoRA (rank 32 on layers 20-39:
attention, shared expert, routed experts) on one node of 8 MI355X with the image
`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`; full-parameter training is not covered.

The measured runs loaded this code as layered overlays on the tree; here the overlays are folded into direct edits of
the repository files and compared with the run's files by AST (the intended differences are listed under
[Differences from the measured runs' files](#differences-from-the-measured-runs-files)). This committed form has not
yet been run end to end on GPUs: run the 4-step check and `repro/parity/audit.sh` below before relying on it.

## Running

Inside the image, with this checkout mounted, the data root prepared as in [`../README.md`](../README.md)
("Preparing the data root": the DAPO-Math split, the DeepSeek-V4-patched Megatron-Core and the **release**
checkpoint at `<data_root>/models/DeepSeek-V4.1-Flash`; the KL=0 path reads the released FP8 / FP4 weights, not the
BF16-expert conversion):

```bash
export DATA_ROOT=/data RL_ROOT=/opt/atomrl ATOM_DIR=/src/ATOM ATOMRL_DIR=/src/ATOM/atomrl
bash /src/ATOM/atomrl/examples/DSv41RL/kl0/run_kl0.sh                              # 4 steps, KL=0
LONG=1 STEPS=100 EVID=1 bash /src/ATOM/atomrl/examples/DSv41RL/kl0/run_kl0.sh      # 100 steps, eval every 10
STANDARD=1 bash /src/ATOM/atomrl/examples/DSv41RL/kl0/run_kl0.sh                   # the standard config, same code
bash /src/ATOM/atomrl/examples/DSv41RL/kl0/repro/parity/audit.sh <run dir>         # the bitwise verdict
```

`run_kl0.sh` builds the two native libraries once (`runtime/native/build_native.sh`, CPU only), runs the startup
self-check (`selfcheck/selfcheck.sh`, about 16 s, GPUs idle), sets the switches below, puts `runtime/` on
`PYTHONPATH` and calls `../run_dsv41.sh`. Every switch is opt-in: with none of them set, ATOM and the trainer run the
standard code paths (`STANDARD=1` is that configuration, with the log-prob trace still on for the comparisons).

| Switch (set by `run_kl0.sh`) | What it does |
|---|---|
| `KL_EXACT=1` | ATOM: fixed-row-tiling BF16 GEMMs for the vocab head, compressor gate, indexer key / weights (`kl_fixed_bf`), a constant-M MXFP8 group-32 projection and fused `wo_a` quantization (`kl_canonical`, `wide_mx`, `fixed_wo`), a fixed-order router GEMM (`kl_gate`, `router_tiles`), one FP32 logsumexp for the vocab normalizer (`kl_normalizer`), a deterministic routed-expert MoE with the LoRA adapters (`frozen/`). Trainer: the stage forward / backward goes through `stage_packed` on ATOM's FP8 / FP4 kernels with the same tiling, expert grouping and reduction order |
| `KL_WOA_ROWS=128` | attention output projection in 128-row blocks, both sides |
| `KL_CSA_SPLITS=1` | one fixed split for the CSA sparse-attention kernel |
| `KL_MHC_SPLIT=8` | one fixed mHC (multi-stream residual mix) split for decode and training |
| `KL_L0_MODEL` | the release checkpoint, read by the trainer's frozen layer-0 / layer-1 modules |
| `AITER_CUSTOM_AR_MAX_SIZE=100663296` | the ~80 MiB prefill all-reduce keeps the custom all-reduce's algorithm (default limit 64 MiB) |
| `KL_CSA_PF=1`, `KL_MHC_K12=1` | byte-equal faster decode kernels: CSA with slot-list prefetch inside the decode graphs (`split_csa`, `pf29hook`), a two-kernel mHC for <= 512 rows (`k12`, `native/mhc_k12.cu`) |
| `KL_C1=1 KL_C1_DEFER=1 KL_C36=c3,c4,c5` | recompute computes the training kernel's forward on a side stream and flushes it at the FFN's expert exchange (`kl_dual`, `ep_packed`); duplicate work removed in the adapter / window / inverse-RoPE backward (`kl_adapter`, `atomrl/kl_window.py`, `kernels_packed`) |
| `KL_SLOT34_STREAMS=8 KL_SLOT34C_*` | routed-expert backward over 8 side streams issued from native threads (`slot_vjp`, `slot34c_v4`, `native/slot34c_v2.cpp`) |
| `KL_TRACE=<dir>` | per-rank record of the three log-probs of every response token (`atomrl/kl_trace.py`), read by the parity audit; also the point where the per-step cache of frozen experts is released |

The config `configs/dapo_dsv41_flash_lora_routed_1node_kl0.yaml` is the 1-node routed LoRA config with chunked
prefill off (a prompt is never split across two prefill batches), SWA bounded replay off and a 320-row decode graph.

**Startup self-check.** On every card, `selfcheck/` maps which hipBLASLt solution the expert-backward BF16 GEMMs
select for every row count 1..32768 and requires the map to equal `runtime/slot_vjp.py`'s table; the expert
backward refuses to import without a passing result whose fingerprint (hipBLASLt library files, BLAS environment)
matches the process. Reason: under concurrent kernels on other streams, one hipBLASLt BF16 GEMM solution (438570)
can return wrong results, so every GEMM whose row count selects it runs alone among the side streams (report,
section 5). A different image, library or node needs a new self-check, which `run_kl0.sh` runs every time.

## What changed, by report section

Section 2 of the report (sources of train-rollout difference, each fixed on both sides):

| Difference | Where |
|---|---|
| GEMM result depends on the row count | fixed row tiling, tail padded and cut: `runtime/wide_mx.py`, `kl_canonical.py`, `fixed_wo.py`, `kl_fixed_bf.py`, `atom/model_ops/blockscale.py`, `atom/models/deepseek_v41/attention.py`, `atom/model_ops/kl_grouped.py` |
| Shared-expert LoRA input precision | the trainer feeds the BF16 input as ATOM does: `runtime/kl_shared.py`, `stage_packed.py` |
| MoE expert reduction order (EP8 vs TP4+EP4) | experts returned per slot and summed in ATOM's grouping and order: `runtime/ep_packed.py`, `slot_return.py`, `direct_send.py`, `intwire.py`, `ordered_sum.py`, `frozen/`; fixed routing order: `kl_gate.py`, `router_tiles.py`, `atom/models/deepseek_v41/moe.py`, `atom/model_ops/moe.py` |
| Vocab normalizer | one FP32 logsumexp: `runtime/kl_normalizer.py`, `atom/model_engine/token_logprobs.py`, `atomrl/atomrl/engine/training/megatron_base_engine.py` |
| Attention, compressor, indexer | same kernel and split: `atom/model_ops/v4_kernels/paged_2src.py`, `atom/model_ops/deepseek_v41/compressor.py`, `runtime/kl_compress.py`, `kl_projection.py`, `kl_output_c.py`, `atomrl/atomrl/kl_window.py`, `kl_projection.py`, `kl_output.py` |
| Cross-layer residual settlement | Engram settles before it reads the residual, other layers at the next mHC: `atomrl/atomrl/kl_mhc.py`, `kl_engram.py`, `models/deepseek_v41/model.py`, `engram.py`; one mHC split: `atom/model_ops/deepseek_v41/mhc_pre_delayed.py` |
| Large prefill all-reduce | `AITER_CUSTOM_AR_MAX_SIZE` (96 MiB) |
| Prompt split across two prefill batches | chunked prefill off in the kl0 config |

Section 3 (performance rounds; every round re-validated bitwise on 4 steps):

| Round | Changes |
|---|---|
| 1 | frozen FP4 experts cached in GPU memory once a step (`runtime/expert_cache.py`, about 33.6 GiB a card); gate, normalizer, projections and expert backward batched with unchanged results |
| 2 | same-order batched expert backward; expert exchange of BF16 bits as integers (`intwire.py`, `slot_wire3.py`); pinned host gathers (`host_gather.py`); short-row projection kernels (`decode_map.py`); EP reply / direct send (`slot_return.py`, `direct_send.py`); 320-row decode graph; fused expert activation backward (`activation15.py`) |
| 3 | CSA slot-list prefetch in the decode graphs; byte-equal faster mHC kernel (`KL_CSA_PF`, `KL_MHC_K12`) |
| 4 | expert backward on 8 side streams from C++ threads; training-kernel forward on a side stream during recompute; duplicate work removed (`KL_C1*`, `KL_C36`, `KL_SLOT34*`); the hipBLASLt solution isolated, with the startup self-check |

## Differences from the measured runs' files

Compared by AST with the files the validated runs loaded (docstrings ignored); everything else is identical.

- Default paths are relative to `runtime/` (`slot_vjp.py`, `slot34c_v4.py` and `k12.py` find their companion
  files and built libraries beside them); the runs used absolute paths.
- The CSA prefetch hook (`runtime/pf29hook.py`) writes its log only when `KL_CSA_PF_LOG` is set; the runs always logged.
- The run's import hooks are direct code here: the CSA prefetch hook is installed from the end of
  `atom/model_ops/v4_kernels/paged_2src.py`, and the `KL_C1_DEFER=1` wrapper of `route8` is at the end of
  `runtime/ep_packed.py`.
- `slot_vjp.flush()` (resolves the expert backward's timing events) is called once a step from
  `megatron_native_engine.py`; in the runs the evidence hook (`repro/evid`) called it.
- `KL_EXACT=1` gating added where the run's tree changed the default path unconditionally: the fused `wo_a`
  quantization in `atom/models/deepseek_v41/attention.py`, the constant-M projection branch in
  `atom/model_ops/blockscale.py` and the host Engram gather in `atomrl/atomrl/models/deepseek_v41/engram.py`. The
  runs set `KL_EXACT=1` everywhere, so their path is unchanged; without it the standard configuration runs as before.
- Two error messages no longer name internal labels.
- SPDX headers on every file, and the runtime's Python files are formatted with black; comments and docstrings
  describe the code instead of the development history.

## Layout

- `run_kl0.sh`, `configs/`: launcher and config.
- `runtime/`: the modules ATOM and the trainer import with `KL_EXACT=1` (top-level modules on `PYTHONPATH`), the two
  native sources and their build (`native/`; built files go to `runtime/build/` and `runtime/native/*.so`, git-ignored).
- `selfcheck/`: the startup self-check.
- `repro/`: the audit, judge and comparison scripts behind the report's numbers and the small summary data they
  read (`repro/data/`); see [`REPRODUCE.md`](REPRODUCE.md).

The ATOM-side edits (`atom/`) and trainer-side edits (`atomrl/atomrl/`) are in the repository's own files, behind the
switches above. The routed-expert LoRA MoE uses the aiter FlyDSL MoE copy already in `../aiter_patch/`
(`ATOM_AITER_FLYDSL_MOE_KERNELS`), unchanged; no aiter source is patched.

## Known limits

- Bitwise stability over long runs is checked only by periodic spot checks; a byte error in the concurrent expert
  backward on real inputs would not be caught by the per-step KL (it compares forwards only).
- The frozen-expert cache costs about 33.6 GiB of GPU memory a card.
- Early in training (first 25 steps) the KL=0 configuration's training reward is slightly lower than the standard
  configuration's; the cause is not known (report, section 4).
