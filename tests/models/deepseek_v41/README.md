# DeepSeek-V4.1 numerical reference

The test reference is pinned to `deepseek-ai/DeepSeek-V4.1-Flash` revision
`dba1be0a40aa45a94ad051997016db3960a90277`. `fixtures/reference_manifest.json`
records source SHA256 values; the configuration and token fixtures come from
that snapshot. No model weights or tokenizer payloads are vendored.

`reference.load_reference` executes the unmodified official model math in a
private module namespace. Only its local imports are redirected, replacing
TileLang kernels with the small PyTorch definitions in `oracle_kernels.py`.
This allows module comparisons on the existing ROCm PyTorch environment.
It does not establish TileLang/GPU bitwise parity or model-level accuracy.

The oracles preserve FP8 activation QAT, E2M1 packing and tie-to-even rounding,
E4M3 versus E8M0 scale rules, 20-iteration Sinkhorn, and the attention kernel's
64-row online softmax with BF16 probability rounding. They deliberately
materialize/dequantize small tensors and must not enter a serving path.

## Running

The V4.1 tests are split over three suites. This directory is the CPU suite's
share (no GPU, no AITER); `tests/gpu/models/deepseek_v41/` holds the tests that
need a GPU, and `tests/compile_only/models/deepseek_v41/` the ones that need
the AITER / Triton stack but no GPU. Both reuse this directory's fixtures
(`conftest.py`), reference loader and oracles.

```bash
# CPU suite
python -m pytest -q tests/models/deepseek_v41
ATOM_DSV41_REFERENCE=/path/to/DeepSeek-V4.1-Flash \
  python -m pytest -q tests/models/deepseek_v41

# compile-only suite (the AITER stack, no GPU visible; the arch env as
# .github/scripts/run_compile_only_unit_tests.sh sets it)
HIP_VISIBLE_DEVICES= ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950 GPU_ARCHS=gfx950 \
  AITER_AOT_REPLAY=1 CU_NUM=256 \
  python -m pytest -q tests/compile_only/models/deepseek_v41

# GPU suite (on a GPU host)
python -m pytest -q tests/gpu/models/deepseek_v41
ATOM_DSV41_REFERENCE=/path/to/DeepSeek-V4.1-Flash \
  python -m pytest -q tests/gpu/models/deepseek_v41
```

Most of the tests that read `ATOM_DSV41_REFERENCE` are in the GPU suite:
`test_math.py`, `test_attention.py`, `test_normalization.py`, `test_quant.py`,
`test_ffn_seam_mxfp8.py` and the vision tower half of `test_vision.py`. In the
CPU suite it is read by `test_checkpoint.py`, the official-model test of
`test_oracle.py`, the preprocessing half of `test_vision.py`, and
`test_weights.py` (the published headers against the generated schema, beside
`ATOM_DSV41_FP4PTPC_REFERENCE`, and the real Engram table probes).

Without a reference path, the local-checkpoint and official-model tests skip.
The checkpoint check validates all 48 headers, the complete 96,085-tensor index,
contiguous offsets, exact file sizes, readable final pages, and available
download revision metadata; it does not checksum the 475 GiB tensor payload.

## What is covered here

Where a file name appears in more than one suite's directory the file was
split: the host side stays here, the half that needs the AITER / Triton stack
but no GPU is the file of the same name under
`tests/compile_only/models/deepseek_v41/`, the half that needs a GPU the one
under `tests/gpu/models/deepseek_v41/`, and each half's docstring names the
others.

| File | CPU suite (`tests/models/deepseek_v41/`) | compile-only suite (`tests/compile_only/models/deepseek_v41/`) | GPU suite (`tests/gpu/models/deepseek_v41/`) |
|------|:---:|:---:|:---:|
| `test_bounded_replay.py` | host layout, DP tables | -- | Triton window lists and tails, runtime pieces |
| `test_config.py` | HF config, formats, topology, shards | the published block's group32 spec | quantization parsers (AITER quant types) |
| `test_dspark.py` | draft masks, draft heads on the CPU lane | -- | noise row, checkpoint names, taps, block heads, RoPE positions |
| `test_indexer.py` | score workspace, projection gate | -- | writer, paged scorer and selector, candidate tables |
| `test_paged_scoring.py` | band sizing | -- | paged scorer, unit tiles |
| `test_projections.py` | -- | the CPU projections' native arithmetic | the projections on a GPU |
| `test_vision.py` | preprocessing, span arithmetic | -- | vision tower |
| `test_weights.py` | checkpoint schema, reader, shard maps | -- | packed-module rules |
| `test_checkpoint.py`, `test_oracle.py`, `test_dspark_admission.py` | yes | -- | -- |
| `test_decoder_graph.py` | -- | yes (moved whole) | -- |
| `test_accumulation.py`, `test_attention.py`, `test_attention_streams.py`, `test_compilation.py`, `test_draft_attention.py`, `test_draft_tail.py`, `test_dspark_context_norm_quant.py`, `test_dspark_integration.py`, `test_ffn_seam_mxfp8.py`, `test_fused_fp8_attention.py`, `test_image_routing.py`, `test_index_fp4.py`, `test_linear.py`, `test_math.py`, `test_mhc_embed_state.py`, `test_mhc_post_collapse.py`, `test_moe_quant_config.py`, `test_moe_streams.py`, `test_mono_build_plan.py`, `test_normalization.py`, `test_quant.py`, `test_rotary.py`, `test_sparse_attention.py`, `test_speculative_state.py` | -- | -- | yes (moved whole) |

The helpers `reference.py`, `oracle_kernels.py`, `reference_moe.py`,
`reference_unit_table.py`, `conftest.py` and
`fixtures/` stay here; the GPU suite reads them from this directory.

`test_math.py` (GPU suite) compares Single-Pass mHC, the router, weighted SwiGLU and the
Engram residual against the pinned upstream methods, including native GPU W4A8
experts, FP8 Engram projection, and actual layer-1 table rows and projection
weights. Official tokenizer hashes are checked across chunks, image boundaries
and accepted prefix lengths, and prefetch and fallback row IDs both match that
history oracle. Request snapshot identity, ragged staging, padding and
cancellation live in `tests/model_ops/engram/test_host_path.py`. This is module-level
validation, not model accuracy.

`test_indexer.py` is split. The CPU half sizes the score workspace (its views,
int32 reach and packed bands) and checks `Indexer.project`'s fusion gate with
both launches patched. The GPU half covers compact candidate blocks,
candidate-only Reindex, causal visibility, short and empty prefixes, and the
smaller-position score-tie rule, comparing the device selector with a CPU
reference. Selection is stable across key tile boundaries,
higher scores always win, the newest visible block is retained, and returned
position IDs stay ascending. NaN scores are ignored for candidate ranking and
positive infinity is capped below the newest block's exclusive infinity pin;
the compacted context must remain inside its allocation even for nonfinite
scores. Candidate-table tests also bypass selection to cover a missing newest
block, partially filled candidate lists, empty rows, and changed visibility
during graph replay. The last kept block contributes at most one block of
visible rows. Because the pinned upstream top-k defines no
deterministic position tie rule, exact ties are asserted against explicit
position-based expectations in addition to dense reference checks on untied
scores. Indexer checks alone establish neither model accuracy nor throughput.

## Manual GPU gates

`validate_dspark_lifecycle.py` here, and `validate_runtime.py` under
`tests/attentions/deepseek_v41/`, are `torchrun` entry points rather than pytest
modules — they need four GPUs and the real checkpoint, so pytest never collects
them. Their invocations are in
[the DSpark guide](../../../docs/deepseek_v41_dspark.md#validation) and
[the runtime guide](../../../docs/deepseek_v41_runtime.md#scheduler-acceptance).
