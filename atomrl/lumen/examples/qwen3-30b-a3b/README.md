# Qwen3-30B-A3B: Megatron and FSDP with SonicMoE

Pretraining Qwen3-30B-A3B (128 experts, top-8) on one 8×MI350X node with
TP=PP=CP=1, EP=8. The four runs below cover Megatron and FSDP2, each in BF16
and in FP8 blockwise2d. All four run 20 steps at seq 4096, MBS 2, GBS 256 from
the real Qwen3-30B-A3B weights on a FineWeb sample.

> The original runbook these runs come from is
> [docs/qwen3-30b-a3b-reproduce.en.md](docs/qwen3-30b-a3b-reproduce.en.md)
> ([中文](docs/qwen3-30b-a3b-reproduce.md)).

## Results

The median is over steps 11–20 (average of the 5th and 6th sorted values).
samples/s = 256 / median. The first three steps include load and autotune.

| Run | Step 1 lm loss / grad norm | Step 20 lm loss / grad norm | Median step | samples/s |
|---|---|---|---:|---:|
| Megatron BF16 | 2.594373 / 6.609 | 2.387932 / 0.566 | 8.562 s | 29.90 |
| Megatron FP8 | 2.594404 / 6.491 | 2.390064 / 0.553 | 8.292 s | 30.87 |
| FSDP BF16 | 2.561523 / 6.727 | 2.384644 / 0.420 | 10.251 s | 24.97 |
| FSDP FP8 | 2.562195 / 6.563 | 2.412720 / 0.554 | 9.561 s | 26.77 |

These are the reference numbers from the original runbook. The step-1 loss is
the reproduction check: a different tokenizer, checkpoint, or data order moves
it. Step-time noise is about 50–100 ms.

Reproduced from this tree (8x MI350X, same image, same settings, 20 steps):

| Run | Step 1 lm loss / grad norm | Median step |
|---|---|---:|
| Megatron BF16 | 2.594373 / 6.609 | 8.486 s |
| Megatron FP8 | 2.594404 / 6.498 | 8.212 s |
| FSDP BF16 | 2.561523 / 6.727 | 10.143 s |
| FSDP FP8 | 2.562195 / 6.563 | 9.462 s |

Do not call the HuggingFace RoPE patch on the Megatron path.
`LumenConfig.enable()` skips it for Megatron models because it imports
`transformers` into the training process, and that alone costs about 5% of the
step (the MoE all-to-all stops overlapping with expert compute).

## What the runs use

The four runs below were reproduced end to end on 2026-12-09, 20 steps each, on
one 8×MI355X (gfx950) node with this stack:

| Piece | Version |
|---|---|
| Image | `zhangdanyangamd/lumen:qwen3-30b-a3b-350x-pretrain260829-multistream` (image ID `sha256:d6f91f8ba5ee967055dc8d1eba45b457afcacd9b251a2253c09d02d1560a757d`): ROCm 7.2.0, PyTorch 2.9.1, Megatron-LM core_r0.17.0rc0 (`/workspace/Megatron-LM`), Transformer Engine 2.10.0, apex 1.9.0, Triton 3.7.0. This is the default `IMAGE_NAME` in `run_docker.sh`. Its own AITER and its FlyDSL 0.3.2 are too old for this code; both are replaced as described in [Reproduction setup](#reproduction-setup). |
| AITER | Mainline [`ROCm/aiter`](https://github.com/ROCm/aiter) at `c813348adc360f077c9bd040ee8de68bb7ade0f7` (the revision used for these runs), mounted through `AITER_ROOT`. Module `aiter.ops.triton.moe.sonicmoe` (SonicMoE grouped GEMM with FP8 scales). |
| FlyDSL Python package | `flydsl` >= 0.5.0, which mainline AITER needs to import `sonicmoe`; the image's 0.3.2 is rejected with `ImportError: Unsupported flydsl version`. The runs used 0.5.5. 0.5.0 (the version AITER's `requirements.txt` pins) was checked to import `sonicmoe` in this image but was not run end to end. |
| FlyDSL kernels | [`jayzlee147/FlyDSL`](https://github.com/jayzlee147/FlyDSL) branch `sonic-moe-gfx950`, commit `498f2f2`, which provides `kernels/moe/sonic.py` for the Megatron BF16 expert GEMM. It is mounted from `FLYDSL_ROOT` only when `SONIC_MOE_GEMM_BACKEND=flydsl`. Only its `kernels/` are used; the `flydsl` Python package comes from the row above (the checkout itself is version 0.3.1). |
| Lumen | `atomrl.lumen` from this checkout |

`run_docker.sh` mounts this checkout's `atomrl` directory at
`/workspace/atomrl` and puts it first on `PYTHONPATH`, so the image's own
Lumen tree is not imported. `AITER_ROOT` is mounted at
`/workspace/Lumen/third_party/aiter`, which is on `PYTHONPATH` ahead of the
image's AITER. With the default image it is required, because the image's AITER
has no `_compute_scale_and_quant` and no mainline SonicMoE. Set `IMAGE_NAME` to
change the image.

### Reproduction setup

Everything below is on the host, outside the repository. These are the steps
that produced the verified runs.

```bash
# 1. Mainline AITER at the pinned commit. The directory must be writable: AITER
#    builds its JIT modules (module_aiter_core, module_fmha_v3_bwd,
#    module_fmha_fwd_bf16_opus) into aiter/jit on first use, so the first run
#    is slower and later runs reuse them. The composable_kernel submodule was
#    not initialised; these runs did not need it.
git clone https://github.com/ROCm/aiter.git aiter-mainline
git -C aiter-mainline checkout c813348adc360f077c9bd040ee8de68bb7ade0f7

# 2. The flydsl package, next to AITER. It lands in the same directory, which
#    is on PYTHONPATH in the container. The image runs Python 3.12, so pip must
#    pick the cp312 wheel.
python3 -m pip install --no-deps --target aiter-mainline flydsl==0.5.5

# 3. FlyDSL kernels (Megatron BF16 only).
git clone https://github.com/jayzlee147/FlyDSL.git
git -C FlyDSL checkout 498f2f2

export AITER_ROOT=$PWD/aiter-mainline FLYDSL_ROOT=$PWD/FlyDSL
```

Check the setup before a long run. This must print the FlyDSL version and
`sonicmoe import ok`:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  -v "$AITER_ROOT":/workspace/Lumen/third_party/aiter --entrypoint bash \
  zhangdanyangamd/lumen:qwen3-30b-a3b-350x-pretrain260829-multistream -c '
    export PYTHONPATH=/workspace/Lumen/third_party/aiter
    python -c "import flydsl, importlib.metadata as m; print(\"flydsl\", m.version(\"flydsl\"));
import aiter.ops.triton.moe.sonicmoe; print(\"sonicmoe import ok\")"'
```

### Release image

The same four runs also finished 20 steps on 2026-12-09 in
`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` (image ID `4ede265ad0f1`):
ROCm 7.2.4, PyTorch 2.10.0, Transformer Engine 2.15.0.dev0, apex 1.10.0,
FlyDSL 0.5.0, AITER `c813348ad` at `/app/aiter-test`. The 261125 image already
contains the AITER revision used above, so `AITER_ROOT` stays empty and the
FlyDSL 0.5.5 overlay is not used. Megatron BF16
still needs `FLYDSL_ROOT` (the kernels checkout above).

Two things in this image are not usable as they stand:

- Its entrypoint puts the baked checkout (`/opt/atomrl/ATOM/atomrl`, an older
  tree) ahead of the mounted one. `run_docker.sh` puts `/workspace/atomrl`
  first again after the entrypoint. Without that, the run fails with
  `No module named 'atomrl.lumen.models.qwen3_30b_a3b'`.
- The `megatron-core` 0.18.2 wheel provides `get_batch_on_this_cp_rank`
  in `megatron.core.utils`. Lumen also supports the older
  `megatron.training.utils` location. The wheel omits `megatron.training`
  and `tools/checkpoint/convert.py`, so set `MEGATRON_ROOT` to a ROCm
  Megatron-LM tree. The runs used the tree baked into
  the default image, commit `a1b00d4259e9`, copied out and mounted at
  `/workspace/Megatron-LM`. The checkpoint loaded was the one converted earlier
  in the default image. It was not converted again here.

```bash
export IMAGE_NAME=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125
export AITER_ROOT=
export MEGATRON_ROOT=/path/to/Megatron-LM   # a1b00d4259e9, with megatron/training/utils.py
export FLYDSL_ROOT=/path/to/FlyDSL          # 498f2f2
```

Step-1 losses agree with the table under
[Mainline AITER status](#mainline-aiter-status). The Megatron rows match to
five or six digits. The FSDP rows differ by about 0.0004. Step 20:

| Run | Step 1 lm loss / grad norm | Step 20 lm loss / grad norm |
|---|---|---|
| Megatron BF16 | 2.594373 / 6.609 | 2.387918 / 0.566 |
| Megatron FP8 | 2.594309 / 6.491 | 2.389980 / 0.554 |
| FSDP BF16 | 2.561890 / 6.725 | 2.384827 / 0.420 |
| FSDP FP8 | 2.562012 / 6.518 | 2.412476 / 0.559 |

### Other images

- `atomrl:lumen-latest` (built from `atomrl/docker/Dockerfile.lumen`) has no
  Transformer Engine (`import transformer_engine` fails), which the converter
  (`--saver-transformer-impl transformer_engine`) and the Megatron runs need.
  Its FSDP runs do start but failed here, both BF16 and FP8, with
  `TypeError: new_empty(): argument 'size' failed to unpack the object ... Overflow when unpacking long long`
  on most ranks (and `RuntimeError: Split sizes doesn't match total dim 0 size`
  on one rank of the BF16 run), in `_exchange_tensor` under
  `_probe_expert_counts` (the global expert layout dispatch, so the split sizes
  it receives are wrong). The BF16 run fails the same way at commit `4a778ebe`,
  before the review fixes, and neither error appears in the image above. The
  cause is not found. Use the image above.
- The older `lumen/moe` AITER branch is not supported any more (see below).

### Mainline AITER status

`atomrl.lumen.ops.moe.sonic_aiter` calls `aiter.ops.triton.moe.sonicmoe` and
has no fallback: an AITER without that module fails with `ImportError`. Mainline
has no `scores_are_one` and no `accumulate` on `grouped_gemm`; callers pass a
tensor of ones for the router scores and the shim adds the product into `out`.
The older `lumen/moe` branch layout (`aiter.ops.triton.sonicmoe`,
[`WuLei-AMD/aiter`](https://github.com/WuLei-AMD/aiter) commit `79c1a41`) is no
longer supported. The two layouts differ in this way, measured on one GPU with a
grouped expert MLP forward and backward (16 experts, hidden 2048, intermediate
768, 8192 routed tokens):

- Forward outputs are bit-identical. Gradients differ in under 0.03% of the
  elements, and the largest difference in each tensor is at most one bf16 ulp of
  that tensor's largest value (under 0.45% of it).
- Mainline is 6-9% slower for BF16 and about 23% slower for FP8, because the
  branch's fused kernels are not on mainline.

The step times in this README were measured on the `lumen/moe` branch. The four
runs below were repeated on mainline AITER on 2026-12-09 (stack above). All four
finish 20 steps. Step-1 losses agree with the tables above to about 1e-4
(the two BF16 runs to six digits):

| Run | Step 1 lm loss / grad norm | Step 20 lm loss / grad norm |
|---|---|---|
| Megatron BF16 | 2.594373 / 6.609 | 2.387909 / 0.567 |
| Megatron FP8 | 2.594287 / 6.492 | 2.390051 / 0.553 |
| FSDP BF16 | 2.561523 / 6.727 | 2.384460 / 0.419 |
| FSDP FP8 | 2.562256 / 6.507 | 2.412537 / 0.557 |

Step times from the mainline repeat are not listed: it ran on a different
machine, so they are not comparable with the tables above.

`run_docker.sh` forwards only the environment variables it lists. Anything
else the Python job must see goes inside `COMMAND`.

## 1. Assets

The host directory `HOST_ASSET_ROOT` (default `/dev/shm/qwen3-30b-a3b`) is
mounted at `/nobackup`:

- `model/Qwen3-30B-A3B`: Hugging Face weights and tokenizer
- `data/fineweb-sample-10BT-26624.jsonl`: the first 26,624 FineWeb
  `sample-10BT` documents
- `checkpoints/Qwen3-30B-A3B-tp1-pp1-ep8`: Megatron checkpoint, Megatron runs
  only

```bash
cd atomrl/lumen/examples/qwen3-30b-a3b
export HOST_ASSET_ROOT=/dev/shm/qwen3-30b-a3b
export AITER_ROOT=/path/to/aiter-mainline  # required with the default image; see "Reproduction setup"
export FLYDSL_ROOT=/path/to/FlyDSL         # sonic-moe-gfx950 @ 498f2f2

COMMAND='python3 scripts/download_model.py --output_dir /nobackup/model/Qwen3-30B-A3B
python3 scripts/download_fineweb_sample.py \
  --output /nobackup/data/fineweb-sample-10BT-26624.jsonl
bash checkpoint/convert_hf_to_megatron.sh' \
bash run_docker.sh
```

The converter writes TE-layout keys (the input norm lives in
`linear_qkv.layer_norm_weight`). The Megatron run loads them into the local
spec through the `legacy_input_norm_ckpt` patch. See
[checkpoint/README.md](checkpoint/README.md).

What the 2026-12-09 reproduction did for the assets, so the steps above are not
all equally tested:

- Model: copied from an existing Hugging Face cache (`Qwen/Qwen3-30B-A3B`, 16
  safetensors shards, 57 GB). `scripts/download_model.py` was not run.
- Data: `scripts/download_fineweb_sample.py` was run and wrote 26,624 documents
  (84 MB).
- Checkpoint: `COMMAND='bash checkpoint/convert_hf_to_megatron.sh' bash run_docker.sh`
  in the image above, with `HOST_ASSET_ROOT` on a persistent disk. It finished
  with exit code 0 in about 2 minutes. `/dev/shm` is not needed; any host
  directory works, but it must hold the model, the data and the converted
  checkpoint.
- The four runs used the commands in §2–§5 as written, with `IMAGE_NAME` unset
  (the default image) and `AITER_ROOT` / `FLYDSL_ROOT` exported as in
  [Reproduction setup](#reproduction-setup).

## 2. Megatron BF16

FlyDSL expert GEMM, OPUS attention forward, dQ atomic16, Q/K RMSNorm, bf16
router backward, native apex RoPE, manual GC, expert placement from the first
batch, attention CUDA graph, and EP all-to-all overlap.

```bash
MODEL_PATH=/nobackup/model/Qwen3-30B-A3B \
MEGATRON_LOAD_PATH=/nobackup/checkpoints/Qwen3-30B-A3B-tp1-pp1-ep8 \
DATA_PATH=/nobackup/data/fineweb-sample-10BT-26624.jsonl \
FP8_MODE=bf16 MOE_IMPL=sonic SONIC_MOE_GEMM_BACKEND=flydsl \
LUMEN_ATTN_BACKEND=opus LUMEN_ATTN_BWD_ATOMIC_FP32=0 \
LUMEN_QK_RMSNORM=1 LUMEN_ROUTER_BWD_BF16=1 LUMEN_EXPERT_REMAP=1 \
MASTER_PORT=30240 TRAIN_STEPS=20 SEQ_LEN=4096 MBS=2 GBS=256 \
RUN_SUFFIX=place20-bf16 \
COMMAND='export TOKENIZER_PATH=/nobackup/model/Qwen3-30B-A3B; bash run_qwen3_30b_a3b_megatron.sh' \
bash run_docker.sh
```

The log should contain `Lumen fused RoPE enabled` and
`packed a placement from the first batch`.

## 3. Megatron FP8

Same stack with blockwise2d compute (E4M3 128×128 weights, dynamic 1×128
activations on QKV, proj, and expert w1/w2). The expert GEMM is Triton.

```bash
MODEL_PATH=/nobackup/model/Qwen3-30B-A3B \
MEGATRON_LOAD_PATH=/nobackup/checkpoints/Qwen3-30B-A3B-tp1-pp1-ep8 \
DATA_PATH=/nobackup/data/fineweb-sample-10BT-26624.jsonl \
FP8_MODE=blockwise2d MOE_IMPL=sonic SONIC_MOE_GEMM_BACKEND=triton \
LUMEN_ATTN_BACKEND=opus LUMEN_ATTN_BWD_ATOMIC_FP32=0 \
LUMEN_QK_RMSNORM=1 LUMEN_ROUTER_BWD_BF16=1 LUMEN_EXPERT_REMAP=1 \
MASTER_PORT=30241 TRAIN_STEPS=20 SEQ_LEN=4096 MBS=2 GBS=256 \
RUN_SUFFIX=place20-fp8 \
COMMAND='export TOKENIZER_PATH=/nobackup/model/Qwen3-30B-A3B; bash run_qwen3_30b_a3b_megatron.sh' \
bash run_docker.sh
```

## 4. FSDP BF16

Hugging Face `Qwen3MoeForCausalLM` with FSDP2 over dense DP=8 and EP=8
expert sharding. `AITER_ATTN`, `SHARDING`, `LUMEN_APEX_ROPE`, and
`USE_ROCM_AITER_ROPE_BACKEND` are not forwarded by `run_docker.sh`, so they
go inside `COMMAND`. `LUMEN_APEX_ROPE=1` needs apex's native RoPE kernel and
stops if apex was already imported with its AITER backend;
`USE_ROCM_AITER_ROPE_BACKEND=0` keeps apex off that backend from the start.

```bash
MODEL_PATH=/nobackup/model/Qwen3-30B-A3B \
DATA_PATH=/nobackup/data/fineweb-sample-10BT-26624.jsonl \
FP8_MODE=bf16 EXPERT_BACKEND=sonic MOE_GLOBAL_EXPERT_LAYOUT=1 \
LUMEN_ATTN_BACKEND=opus LUMEN_ATTN_BWD_ATOMIC_FP32=0 \
MASTER_PORT=30242 TRAIN_STEPS=20 SEQ_LEN=4096 MBS=2 GBS=256 \
RUN_SUFFIX=place20-bf16 \
COMMAND='export TOKENIZER_PATH=/nobackup/model/Qwen3-30B-A3B \
LUMEN_EXPERT_REMAP=1 AITER_ATTN=1 SHARDING=shard_grad_op \
LUMEN_APEX_ROPE=1 USE_ROCM_AITER_ROPE_BACKEND=0; bash run_fsdp.sh' \
bash run_docker.sh
```

The log should contain `Enabled apex native fused rotary embedding`,
`Manual GC`, and `packed a placement from the first batch`.

## 5. FSDP FP8

The FSDP BF16 recipe with blockwise2d, Lumen norms, the fused expert SwiGLU,
and dense QKV/proj FP8 weights quantized once per optimizer step. The expert
GEMM is Triton.

```bash
MODEL_PATH=/nobackup/model/Qwen3-30B-A3B \
DATA_PATH=/nobackup/data/fineweb-sample-10BT-26624.jsonl \
FP8_MODE=blockwise2d EXPERT_BACKEND=sonic MOE_GLOBAL_EXPERT_LAYOUT=1 \
LUMEN_ATTN_BACKEND=opus LUMEN_ATTN_BWD_ATOMIC_FP32=0 \
LUMEN_NORM=1 LUMEN_EXPERT_FUSED_SWIGLU=1 SONIC_MOE_GEMM_BACKEND=triton \
MASTER_PORT=30243 TRAIN_STEPS=20 SEQ_LEN=4096 MBS=2 GBS=256 \
RUN_SUFFIX=place20-fp8 \
COMMAND='export TOKENIZER_PATH=/nobackup/model/Qwen3-30B-A3B \
LUMEN_EXPERT_REMAP=1 AITER_ATTN=1 SHARDING=shard_grad_op \
LUMEN_APEX_ROPE=1 USE_ROCM_AITER_ROPE_BACKEND=0 \
LUMEN_DENSE_WEIGHT_QUANT_ONCE=1; bash run_fsdp.sh' \
bash run_docker.sh
```

Logs are written to `results/` with the suffix `-seq4096-mbs2-gbs256.log`.

## Megatron launcher knobs

`run_qwen3_30b_a3b_megatron.sh` reads these from the environment
(`run_docker.sh` forwards them):

| Knob | Default | What it does |
|---|---|---|
| `MOE_IMPL` | `sequential` | `sequential`, `te_grouped`, or `sonic` (`--lumen-sonic-moe`) |
| `FP8_MODE` | `bf16` | `blockwise2d` adds `--linear-fp8 --linear-fp8-scaling blockwise2d` |
| `SONIC_MOE_GEMM_BACKEND` | `triton` | `flydsl` uses FlyDSL gemm1/gemm2; BF16 only |
| `LUMEN_ATTN_BACKEND` | `csrc` | `opus` is the recipe above |
| `LUMEN_FUSED_ROPE` | `1` | `--lumen-fused-rope` and `USE_ROCM_AITER_ROPE_BACKEND=0` |
| `MANUAL_GC` | `1` | `--manual-gc --manual-gc-interval 0` |
| `OVERLAP_MOE_EP_COMM` | `1` | `--overlap-moe-expert-parallel-comm` |
| `CUDA_GRAPH_SCOPE` | `attn` | `none` disables graphs |
| `LUMEN_MOE_ASYNC_SPLITS` | `1` | Pinned side-stream D2H of all-to-all split sizes |
| `LUMEN_MOE_DEVICE_A2A` | `1` | All-to-all without a blocking D2H |
| `LUMEN_EXPERT_REMAP` | `1` | Pack the expert placement from the first batch |
| `LUMEN_ROUTER_BWD_BF16` | `0` | fp32 router backward GEMMs on bf16 inputs |
| `LUMEN_QK_RMSNORM` | `0` | Lumen RMSNorm on Q/K norms |

The Megatron launcher passes `--lumen-repeat-corpus`: the 26,624 documents
pack into 4,513 sequences, and 20 steps at GBS 256 need 5,120, so the
training set wraps.

## Other scripts

- `run_sonicmoe.sh`: `run_qwen3_30b_a3b_megatron.sh` with `MOE_IMPL=sonic`.
- `tune_sonic_grouped_gemm.py`: offline tuning of the SonicMoE grouped GEMMs
  at the Qwen3 shapes; `sonic_grouped_gemm_qwen3_tuned.json` is its output.
  The configs used at run time live in AITER and are selected by
  `SONIC_MOE_USE_QWEN3_TUNED_GEMM=1`.
- `checkpoint/export_megatron_blockwise_fp8.py`: exports a BF16 Megatron
  checkpoint to 128×128 E4M3 weights plus `weight_scale_inv`.
- `run_qwen3_30b_a3b_fsdp_mi308.sh` and `train_qwen3_30b_a3b_fsdp_ep8.py`:
  the two-node MI308X FSDP2 + EP=8 Alpaca SFT run.
