# AtomRL Tests

This directory holds the AtomRL test suites. Most tests need a ROCm GPU
image; a few need several GPUs, a local model checkpoint, or AITER kernels
that the image does not ship.

## Layout

| Directory | What it covers | Typical runtime |
|-----------|----------------|-----------------|
| `unit/` | Config, controller, workers, weight bridges, weight sync, packaging, release metadata. Most tests run on CPU; GPU and multi-GPU cases skip when no GPU is visible. | minutes |
| `integration/` | Short end-to-end paths on one or two GPUs: GRPO loop, MoE weight sync, attention, Ray server pins, train/infer consistency. | 10–30 min |
| `lumen/` | Lumen-side code that AtomRL vendors or patches: Qwen3-30B-A3B FSDP and Megatron models, SonicMoE, FlyDSL grouped GEMM, dispatch overlap, fused RoPE, patch registry. | minutes |
| `e2e/` | Convergence runs (`test_grpo_dense_bf16.py`, `test_grpo_dense_fp8.py`, `test_multinode.py`). Not part of the routine run; they need long jobs and, for multinode, a cluster. | hours |

`conftest.py` registers the `gpu` and `multigpu` markers. Individual tests
call `pytest.skip` / `skipif` themselves, so a marker alone does not skip
anything.

## Environment

Run tests in a ROCm gfx950 image with 8 MI350X or MI355X GPUs visible, from the ATOM
repository root.

- **Image.** Use a release image: the one the 2026-12-09 run used is
  `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` (image ID `4ede265ad0f1`;
  ROCm 7.2.4, torch 2.10.0, AITER `c813348ad`,
  Transformer Engine 2.15.0.dev0, `megatron-core` 0.18.2, FlyDSL 0.5.0, apex
  1.10.0, vLLM 0.31.1.dev0). It has Transformer Engine, which the Megatron
  tests in `unit/engine/` need. Without TE, `megatron_lm/.../gpt_layer_specs.py`
  sets `HAVE_TE=False` and tests fail with `NameError: TENorm`. The
  `rocm7.2.3-261119` image has the older AITER
  `2037a77` and was not rerun on this tree.
  Two tests need the examples image instead (`atomrl:lumen-latest`, built as in
  `lumen/examples/README.md`; the 2026-12-09 run used image ID `15ce2240f09e`,
  AITER `e62e1a7e3`, no TE):
  - The full `tests/lumen/` tree: the release image has no `torchao` and no
    ROCm Megatron-LM training package (`megatron.training`). Core 0.18.2
    provides `get_batch_on_this_cp_rank` in `megatron.core.utils`, but the
    full suite still needs the training package. In the
    examples image add `/workspace/megatron_lm` to `PYTHONPATH`, e.g.
    `PYTHONPATH=/workspace/ATOM/atomrl:/workspace/ATOM:/workspace/megatron_lm`;
    without it collection fails with `No module named 'megatron.training'`.
  - `integration/test_single_gpu_grpo.py`: the repo's ATOM sampler needs
    `spec_verify_pick` from AITER, which the release image's AITER does not
    have. There the engine core dies while loading the model and the test hangs
    waiting for it. It needs network access (it downloads about 38 GB of
    `nvidia/OpenMathInstruct-2`), a writable Hugging Face cache (`HF_HOME`; a
    read-only mount fails), and takes about 18 minutes.

  On a GPU, `unit/models/deepseek_v41/` needs more than either image has:
  - `test_sparse_attention_kernel.py`, `test_mhc_kernel.py` and three cases of
    `test_model_gpu.py` call `sparse_mla_dsv4_train(query_chunk=)` and
    `mhc_pre_dsv4(pre_mix=)`, which come with ROCm/aiter#10302 and
    ROCm/aiter#10303. With an older AITER they fail with a `TypeError`; the
    `unit-tests` example leaves them out.
  - `test_atom_kernels_gpu.py` runs ATOM's own kernels and needs this checkout's
    `atom`; the images' is older. The `unit-tests` example leaves it out.
  - `test_megatron_moe_gpu.py` needs ROCm/Megatron-LM with the DeepSeek-V4 source
    patches (`lumen/examples/dsv4/PATCHES.md`), as
    `lumen/examples/dsv4/prepare_rocm_megatron.sh` clones and patches it, and skips
    itself without them. The patches do not fit the image's `megatron-core` wheel.
    `bash examples/run.sh unit-tests-dsv41-moe` prepares the tree and runs it.

  The SonicMoE, grouped-GEMM and dispatch-overlap files listed under
  "Running" work on the release image.
- **Import path.** The image also ships its own copy of `atom` and `atomrl`
  under `/opt/atomrl`. Put the checkout first on `PYTHONPATH`, otherwise
  tests import the stale copy:
  `PYTHONPATH=/workspace/ATOM/atomrl:/workspace/ATOM`.
- **Offline mode.** The GRPO test resolves the `Qwen/Qwen3-0.6B` config from
  the Hugging Face cache, or downloads it. Either have it cached, or allow
  network access and leave `HF_HUB_OFFLINE` unset for that test.
- **Local model.** `integration/test_lumen_attn_e2e.py` needs a Qwen3
  checkpoint at `/dev/shm/atomrl_weight_sync` (written by the GRPO test) or
  at `$MODEL_PATH`. Without either, it fails with `no model at ...`.
- **Tokenizer caches.** `unit/test_third_party_notices.py` asserts that
  `lumen/examples/*/tokenizer/` is empty. `lumen/examples/scripts/ensure_tokenizer.sh`
  fills those directories when an example runs, so run the notice test on a
  checkout where the examples have not been used, or move the caches out.
- **AITER.** SonicMoE kernels are resolved by
  `atomrl/lumen/ops/moe/sonic_aiter.py`: mainline `aiter.ops.triton.moe.sonicmoe`
  only; the older `lumen/moe` branch layout is no longer supported. Both
  images above (AITER `c813348ad` and `e62e1a7e3`) have the mainline module, so
  no overlay is needed. Mainline needs FlyDSL >= 0.5.0 to import (0.5.0 in the
  release image, 0.5.5 in the examples image). An AITER without the module
  fails the SonicMoE tests with `ImportError`.
- **JIT cache.** The first attention test in a fresh container compiles
  AITER `mha_fwd_*` modules with hipcc, which takes many minutes. Mount a
  persistent cache and point AITER at it so later containers reuse it:
  `-v /path/to/aiter-jit:/host_jit -e AITER_JIT_DIR=/host_jit`. Seed it from
  the image's prebuilt modules (copy `<aiter package dir>/jit/.` into it when
  it is empty; the examples image ships about 150 `.so` files, but no
  `mha_fwd_*`). Use a separate cache directory per image. Do not let several
  processes build the same module at once.
- **Blockscale backend.** On gfx950 the blockscale GEMM defaults to the Gluon
  kernel. If the Gluon kernel cannot compile a shape (an older examples-image
  AITER, `e161aee`, failed a `static_assert` for the `comm_overlap` test
  shape), `gemm_blockscale` logs a
  warning once and uses the Triton kernel. `LUMEN_BLOCKSCALE_BACKEND=triton`
  skips the Gluon attempt.

Example container command:

```bash
docker run --rm --init \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --network=host --security-opt=seccomp=unconfined \
  --cap-add=SYS_PTRACE --shm-size 16G \
  -v "$PWD":/workspace/ATOM \
  -v /path/to/Qwen3-8B-Base:/models/Qwen3-8B-Base:ro \
  -e MODEL_PATH=/models/Qwen3-8B-Base \
  -e PYTHONPATH=/workspace/ATOM/atomrl:/workspace/ATOM \
  -e TOKENIZERS_PARALLELISM=false -e PYTORCH_TUNABLEOP_ENABLED=0 \
  rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119 \
  bash -c 'cd /workspace/ATOM/atomrl && python -m pytest -q -p no:cacheprovider -rfE tests/unit'
```

On this image, `unit/models/deepseek_v41/` also needs the options that the
`unit-tests` example passes (see "Environment"). Replace `tests/unit` with another
path to run a subset. The command above does
not set `HF_HUB_OFFLINE`, so the GRPO test can download its config when the
container has network access (`--network=host`). Set `-e HF_HUB_OFFLINE=1` to
force cache-only behaviour.

## Running

```bash
# All unit and integration tests. On a GPU whose AITER lacks ROCm/aiter#10302 or
# #10303, add the --rootdir, --ignore and --deselect options of the unit-tests
# example (examples/examples.yaml).
cd atomrl && python3 -m pytest tests/unit tests/integration -q -p no:cacheprovider -rfE

# One file
python -m pytest tests/unit/test_hf_metadata_dir.py -v

# One test
python -m pytest tests/integration/test_single_gpu_grpo.py::test_single_gpu_grpo_loop -v

# Ported Qwen3-30B-A3B tests (mainline AITER SonicMoE; run on either image)
python -m pytest tests/lumen/models/test_qwen3_30b_a3b_fsdp.py \
  tests/lumen/models/test_expert_balance.py \
  tests/lumen/modules/test_sonic_moe.py \
  tests/lumen/ops/test_sonic_aiter.py \
  tests/lumen/ops/test_grouped_gemm.py \
  tests/lumen/ops/test_flydsl_grouped.py \
  tests/lumen/ops/test_moe_dispatch_overlap.py -v

# Whole Lumen tree (examples image; mount the JIT cache, see "Environment")
python -m pytest tests/lumen -q -p no:cacheprovider -rfE

# CPU-only subset used by CI for the Lumen patch and launcher code
python -m pytest \
  tests/lumen/patches/test_registry.py \
  tests/lumen/patches/test_cli.py \
  tests/lumen/models/test_launcher_parity.py \
  tests/lumen/models/test_training_stack_policy.py -v
```

Multi-GPU tests spawn `torch.distributed.run` on their own ports (for
example 29701, 29702). Do not run two multi-GPU test sessions at once on the
same node.

## Which tests to run after a change

Run the listed tests after changing the matching source. When unsure, run
`tests/unit` and `tests/integration`.

| Changed code | Run |
|--------------|-----|
| `atomrl/trainer/rl_trainer.py` (weight sync, metadata copy) | `unit/test_hf_metadata_dir.py`, `unit/test_rl_trainer_ipc_arity.py`, `integration/test_single_gpu_grpo.py` |
| `atomrl/engine/training/bridges/dsv3.py`, `gpt.py`, `core.py` | `unit/engine/test_dsv3_weight_bridge.py`, `unit/engine/test_dsv3_gpu.py` |
| Native Megatron export (`engine/training/megatron_*`) | `unit/engine/test_native_export_streaming.py` (2–8 GPUs) |
| `atomrl/core/config.py` or `configs/*.yaml` | `unit/test_config.py`, `unit/test_examples_harness.py` |
| RDMA / weight transfer | `unit/test_rdma_weight_transfer.py`, `integration/test_moe_weight_sync.py` |
| Attention (`atomrl/lumen/modules/attention*.py`, `ops/attention`) | `integration/test_lumen_attn_e2e.py` (needs a model, see above) |
| MoE train/infer consistency, router replay | `integration/test_train_infer_consistency.py`, `integration/test_mismatch_metrics.py`, `integration/test_moe_consistency.py` |
| ATOM Ray server or its pins | `integration/test_atom_ray_server_pins.py` |
| `atomrl/lumen/models/qwen3_30b_a3b/` | `lumen/models/test_qwen3_30b_a3b_fsdp.py`, `lumen/models/test_expert_balance.py` |
| `atomrl/lumen/modules/sonic_moe.py` | `lumen/modules/test_sonic_moe.py` (skips without SonicMoE AITER) |
| `atomrl/lumen/ops/moe/sonic_aiter.py` (AITER SonicMoE compat layer) | `lumen/ops/test_sonic_aiter.py` (CPU), `lumen/modules/test_sonic_moe.py`, `lumen/models/test_qwen3_30b_a3b_fsdp.py` |
| `atomrl/lumen/ops/gemm/grouped_gemm*.py` (incl. wgrad), FlyDSL | `lumen/ops/test_grouped_gemm.py`, `lumen/ops/test_flydsl_grouped.py` |
| `atomrl/lumen/ops/quantize/linear.py` (blockscale GEMM, backend choice) | `lumen/ops/test_blockscale_fallback.py` (CPU), `lumen/ops/test_linear.py`, `lumen/modules/test_comm_overlap.py` |
| MoE dispatch / overlap | `lumen/ops/test_moe_dispatch_overlap.py` |
| Fused RoPE, `atomrl/lumen/config.py` | `lumen/core/test_lumen_config_fused_rope.py` |
| Patch registry / launcher | `lumen/patches/`, `lumen/models/test_launcher_parity.py` |
| Packaging, third-party notices, release files | `unit/test_packaging.py`, `unit/test_third_party_notices.py` |
| `examples/examples.yaml`, `examples/harness/` | `unit/test_examples_harness.py` |

## Known failures and open items

All rows except the SDMA one are environment problems. The SDMA row is an open item: the
root cause is not known.

| Test | Symptom | Cause |
|------|---------|-------|
| `unit/test_third_party_notices.py::test_example_tokenizers_are_not_distributed` | tokenizer files listed | `ensure_tokenizer.sh` caches exist in `lumen/examples/*/tokenizer/`; move them out |
| `integration/test_lumen_attn_e2e.py` | `no model at /dev/shm/atomrl_weight_sync` | no local Qwen3 checkpoint; set `MODEL_PATH` |
| `integration/test_single_gpu_grpo.py` | `LocalEntryNotFoundError` for `Qwen/Qwen3-0.6B` | no HF cache and offline mode; allow download or pre-cache |
| `lumen/ops/test_sdma.py::TestSdmaVsNcclGolden::test_allreduce_vs_nccl[1048576]` | SDMA spawn timed out after 120 s (once, in the full `tests/lumen` run) | not reproduced: passes alone, in the whole-file run, and after replaying the preceding multi-process files in one session. Root cause not found. On timeout the helper now dumps each worker's stack to stderr before killing them |
| `tests/lumen` collection on the release image | `No module named 'torchao'`, `No module named 'megatron.training'` | the release image lacks them; run `tests/lumen` on the examples image |

Results on the current tree (2026-12-09, 8×MI355X, `Qwen3-8B` snapshot as
`MODEL_PATH`, JIT cache seeded as above):

- Release image `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125`,
  `tests/unit tests/integration` with the GRPO test deselected: 1177 passed,
  10 skipped (about 4 minutes).
- `atomrl:lumen-latest`, `integration/test_single_gpu_grpo.py` alone: 1 passed
  (about 18 minutes).
- `atomrl:lumen-latest`, full `tests/lumen`: 1789 passed, 38 skipped (48:29).

Earlier results on the previous tree (`tests/lumen`):

- `atomrl:lumen-latest`, full `tests/lumen` before the last fixes: 1769 passed,
  3 failed, 38 skipped (48:28). The two `TestApplyLora` failures were offline
  HF config downloads; `test_fsdp.py` now passes (89 passed) with a local
  `GPT2Config`. The third, `test_sdma.py::TestSdmaVsNcclGolden::test_allreduce_vs_nccl[1048576]`,
  is listed below.
- `atomrl:lumen-latest`, after the fixes: `test_comm_overlap.py`,
  `test_sdma.py`, `test_blockscale_fallback.py`, `test_grouped_gemm.py` and
  `test_linear.py` together: 196 passed, 3 skipped (23:08).
- `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119` (release image, no
  overlay), SonicMoE-related files: 84 passed, 5 skipped. The skips are the
  FlyDSL grouped-kernel tests, because FlyDSL is not importable there.

## Not covered here

- `e2e/` convergence runs and `e2e/test_multinode.py` need long jobs or a
  cluster. Run them by hand before a release.
- Qwen3-30B-A3B training runs are reproduced through
  `lumen/examples/qwen3-30b-a3b/`, not through these tests.
