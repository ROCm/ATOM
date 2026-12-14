# Lumen Examples Runbook

Small, single-node training recipes used to check a new feature. Each row is one
command, and every command runs 20 steps. Rows are ordered by model, then by
precision: BF16, FP8 delayed, FP8 blockwise, MXFP4.

> 中文：[README_cn.md](README_cn.md)

The step times in the last table come from one 20-step run on one image, done
for this page. The per-example READMEs have their own numbers, measured under
different settings and not comparable to this table.

MXFP4 runs on gfx950 (MI350 / MI355). `run_qwen3_fsdp.sh` refuses `MODE=mxfp4`.

Runs above 10B are not listed here, except the one-node Qwen3-30B-A3B runs in
the last section. The two-node Qwen3-30B-A3B run is not listed. The
Llama3.1 real-data pretrain is `examples/llama31/run_pretrain.sh`. Details are
in [llama2](llama2/README.md), [llama31](llama31/README.md),
[qwen3](qwen3/README.md), and [dsv4](dsv4/README.md). The one-node
Qwen3-30B-A3B SonicMoE runs (Megatron and FSDP, BF16 and FP8) are in the
[Qwen3-30B-A3B section](#qwen3-30b-a3b-one-node-sonicmoe) below. Full launch
commands and logs are in [qwen3-30b-a3b](qwen3-30b-a3b/README.md).

## Container setup

The examples support two dependency strategies:

- **Latest source**: build `atomrl/docker/Dockerfile.lumen`. It fetches the
  current AITER revision from the upstream repository.
- **Fixed source**: build `atomrl/docker/Dockerfile.lumenrelease`. It uses the
  fixed AITER revision recorded in that Dockerfile.

Both images install the current `atom` and `atomrl` checkouts, plus the
`peft` and `accelerate` versions required by the examples. From the repository
root, run one of:

```bash
docker build --pull --no-cache \
  --build-arg AITER_REF=main \
  -f atomrl/docker/Dockerfile.lumen \
  -t atomrl:lumen-latest .

docker build --pull --no-cache \
  -f atomrl/docker/Dockerfile.lumenrelease \
  -t atomrl:lumen-release .
```

If you do not need to rebuild the image, pull the fixed Lumen examples image:

```bash
docker pull rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107
```

The CI README-case shard uses the latest-source `Dockerfile.lumen` build.

## Required rows

Run rows **1, 6, 10, 12, and 13**. Together they cover BF16, FP8 delayed, FP8
blockwise, MXFP4, and the FSDP path. The other rows run only when that path
changes.

| # | What it covers | Launch |
|---|---|---|
| 1 | Llama2-7B, BF16, Megatron | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 6 | Llama3.1-8B, FP8 delayed, Megatron | `TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 10 | Qwen3-8B, FP8 blockwise, Megatron | `MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 12 | Qwen3-8B, MXFP4, Megatron | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh` |
| 13 | Qwen3-8B, MXFP4, FSDP2 LoRA | `TRAIN_STEPS=20 WARMUP_STEPS=2 bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh` |

---

## Llama2-7B

| # | Run | Precision | Backend | Case | GPU | Launch |
|---|---|---|---|---|---|---|
| 1 | required | BF16 | Megatron | Pretrain, mock data | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 2 | if changed | FP8 delayed | Megatron | Pretrain, mock data | 8× MI350X | `TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 3 | if changed | FP8 blockwise | Megatron | 20-step smoke, mock data | 8× MI350X | `MODEL=llama2 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 4 | if changed | FP8 blockwise | FSDP | LoRA SFT | 8× MI350X | `MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh` |

Row 2 is hybrid FP8 with delayed scaling. Row 4's launcher also accepts
`fp8_delayed` and `fp8_blockwise2d`; the row is the blockwise run. It needs
`HOST_MODEL` (HuggingFace Llama-2-7b) and `HOST_DATA` (a directory with
`train.npy` and `validation.npy`). Logs go to `examples/llama2/results/`.

---

## Llama3.1-8B

| # | Run | Precision | Backend | Case | GPU | Launch |
|---|---|---|---|---|---|---|
| 5 | if changed | BF16 | Megatron | Pretrain, mock data | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 6 | required | FP8 delayed | Megatron | Pretrain, mock data | 8× MI350X | `TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 7 | if changed | FP8 blockwise | Megatron | 20-step smoke, mock data | 8× MI350X | `MODEL=llama31 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |

Row 6 is hybrid FP8 with delayed scaling.

---

## Qwen3-8B

| # | Run | Precision | Backend | Case | GPU | Launch |
|---|---|---|---|---|---|---|
| 8 | if changed | BF16 | Megatron | Pretrain, mock data | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 9 | if changed | FP8 delayed | Megatron | Pretrain, mock data | 8× MI350X | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 10 | required | FP8 blockwise | Megatron | 20-step smoke, mock data | 8× MI350X | `MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 11 | if changed | FP8 blockwise | FSDP / FSDP2 | LoRA SFT, e4m3 blockwise2d | 8× MI350X | `MAX_STEPS=20 EVAL_INTERVAL=20 bash examples/qwen3/run_qwen3_fsdp.sh` |
| 12 | required | MXFP4 | Megatron | Pretrain, mock data | 8× MI350X | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh` |
| 13 | required | MXFP4 | FSDP2 | LoRA SFT | 8× MI350X | `TRAIN_STEPS=20 WARMUP_STEPS=2 bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh` |

Row 8 is the BF16 baseline for both row 9 and row 12. Row 9 is hybrid FP8 with
delayed scaling. The Megatron MXFP4 recipe keeps the last 5 layers in BF16.

Row 12 also takes `LAUNCH=native` (no Docker). Its image is `lumen:dev`;
`examples/qwen3/build_mxfp4_lumen_image.sh` builds `lumen/mxfp4-lumen:gfx950`
with the Lumen tree baked in.

Row 13 uses `run_qwen3_fsdp_mxfp4_sft.sh`. It needs `MODEL_PATH` and an
alpaca-style `TRAIN_DATA_PATH`. Row 11's `run_qwen3_fsdp.sh` needs
`HOST_MODEL` and `HOST_DATA` and exits on `MODE=mxfp4`. `MXFP4_COMM=1` opts
into packed-FP4 all-gather. The flags and
the shapes that stay BF16 are in [qwen3/README.md](qwen3/README.md).

`run_qwen3_fsdp_mxfp4_pretrain.sh` is the full-parameter FSDP2 pretrain and is
not a numbered row. On 8× MI350X, GBS 16, seq 8192, its median over steps
21–250 is 1,310 ms with `--aiter-attn --lumen-norm --fuse-rope`, against
1,844 ms for MXFP4 alone and 1,951 ms for BF16.

`examples/scripts/train_pretrain.sh` is the body behind row 12 and accepts
`MODEL=llama2_7b|llama31_8b|qwen3_8b` with `PRECISION=bf16|fp8|mxfp4`. Only
Qwen3-8B has a Docker wrapper for the MXFP4 arm; the other two models run by
exporting `LUMEN_ROOT`, `MEGATRON_ROOT`, `RESULTS_ROOT`, and `TOKENIZER_PATH`
and calling that script directly. `DRY_RUN=1` prints the `torchrun` line.

---

## 20 steps, 8× MI350X

The benchmark table below was measured with the historical runbook image and
is kept for comparison. Micro-batch 1, global batch 8, seq 2048, seed 1234.
Step time is the median of steps 2–20.

| # | Step time | Loss at step 20 | Val loss |
|---|---|---|---|
| 1 Llama2-7B BF16 | 268 ms | 2.53 | 2.49 |
| 2 Llama2-7B FP8 delayed | 310 ms | 2.64 | 2.59 |
| 3 Llama2-7B FP8 blockwise | 354 ms | 2.36 | 2.34 |
| 4 Llama2-7B FP8 blockwise FSDP LoRA | 610 ms | 1.84 | 1.84 |
| 5 Llama3.1-8B BF16 | 305 ms | 6.42 | 6.39 |
| 6 Llama3.1-8B FP8 delayed | 331 ms | 6.73 | 6.68 |
| 7 Llama3.1-8B FP8 blockwise | 370 ms | 6.80 | 6.75 |
| 8 Qwen3-8B BF16 | 312 ms | 2.70 | 2.67 |
| 9 Qwen3-8B FP8 delayed | 355 ms | 2.52 | 2.52 |
| 10 Qwen3-8B FP8 blockwise | 378 ms | 2.51 | 2.49 |
| 11 Qwen3-8B e4m3 blockwise2d FSDP LoRA | 720 ms | 1.90 | 1.91 |
| 12 Qwen3-8B MXFP4 | 294 ms | 2.93 | 2.91 |
| 13 Qwen3-8B MXFP4 FSDP2 LoRA | 570 ms | 1.90 | 1.91 |

---

## Qwen3-30B-A3B, one node, SonicMoE

Qwen3-30B-A3B (128 experts, top-8) on 8× MI350X, TP=PP=CP=1, EP=8. Seq 4096,
MBS 2, GBS 256, 20 steps, real weights on a FineWeb sample. These numbers are
for a different model, sequence length, and batch than the table above, so do
not compare them directly.

| Run | Precision | Backend | Median step (steps 11–20) | samples/s | Step 1 lm loss / grad norm | Launch |
|---|---|---|---:|---:|---|---|
| Megatron BF16 | BF16 | Megatron, SonicMoE FlyDSL | 8.486 s | 30.17 | 2.594373 / 6.609 | [§2](qwen3-30b-a3b/README.md#2-megatron-bf16) |
| Megatron FP8 | blockwise2d | Megatron, SonicMoE Triton | 8.212 s | 31.17 | 2.594404 / 6.498 | [§3](qwen3-30b-a3b/README.md#3-megatron-fp8) |
| FSDP BF16 | BF16 | FSDP2, SonicMoE | 10.143 s | 25.24 | 2.561523 / 6.727 | [§4](qwen3-30b-a3b/README.md#4-fsdp-bf16) |
| FSDP FP8 | blockwise2d | FSDP2, SonicMoE Triton | 9.462 s | 27.06 | 2.562195 / 6.563 | [§5](qwen3-30b-a3b/README.md#5-fsdp-fp8) |

Reference step times from the original runbook: 8.562 s, 8.292 s, 10.251 s,
and 9.561 s. Measured on this tree, the step-1 loss matches the runbook to six
digits. Step-time noise is about 50–100 ms.

These step times were measured with the older `lumen/moe` AITER branch
(`79c1a41`). The code now requires mainline AITER. In a
kernel benchmark mainline is 6–9% slower for BF16 and about 23% slower for FP8.
The four runs were repeated on mainline AITER on 2026-12-09: all finish 20
steps and the step-1 losses agree with the table to about 1e-4 (step times are
not comparable, the repeat ran on another machine). See
[Mainline AITER status](qwen3-30b-a3b/README.md#mainline-aiter-status).

The Megatron runs need the converted checkpoint at
`/nobackup/checkpoints/Qwen3-30B-A3B-tp1-pp1-ep8`. The BF16 Megatron run also
needs the FlyDSL checkout (`FLYDSL_ROOT`). The asset download and conversion
steps are in [qwen3-30b-a3b §1](qwen3-30b-a3b/README.md#1-assets).

These four runs need the `zhangdanyangamd/lumen:qwen3-30b-a3b-350x-pretrain260829-multistream`
image (Transformer Engine, Megatron-LM core_r0.17) with a mainline AITER and
FlyDSL >= 0.5.0 mounted over it. `atomrl:lumen-latest` does not work for them.
They also finished in `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125`, which
already has the pinned AITER and FlyDSL 0.5.0 but needs `MEGATRON_ROOT`. The
exact setup is in
[qwen3-30b-a3b, What the runs use](qwen3-30b-a3b/README.md#what-the-runs-use).

---

## Reproduction environment for rows 1–13

All 13 rows above ran to step 20 with exit code 0 on 2026-12-09, one at a time on
one 8×MI355X (gfx950) node, in `atomrl:lumen-latest` built from
`atomrl/docker/Dockerfile.lumen` (default `AITER_REF=main`, so the AITER commit
moves; this build, image ID `15ce2240f09e`, is from 2026-12-07):

| Piece | Version |
|---|---|
| AITER | `e62e1a7e3` (`/app/aiter-test`) |
| ROCm / PyTorch | 7.2.4 / 2.10.0+rocm7.2.4 |
| Megatron-LM | ROCm Megatron-LM `8dd45f5` at `/workspace/megatron_lm` (a source tree, not pip-installed) |
| FlyDSL | 0.5.5 |
| Others | `transformers` 5.16.1, `peft` 0.21.2, `accelerate` 1.15.0, `torchao` 0.18.0, `ray` 2.61.0, apex 1.10.0; no Transformer Engine |

The launchers run `docker run` themselves, so run them on the host with
`IMAGE=atomrl:lumen-latest`, from `atomrl/lumen`. Every Megatron row used
`MBS=1 GBS=8 SEQ_LEN=2048 TRAIN_STEPS=20` (rows 3, 7 and 10 get the first three
as defaults from `run_fp8_blockwise_pretrain.sh`) and `RESULTS_DIR` / `LOG_DIR` /
`HOST_RESULTS` pointed outside the checkout, so the run leaves no `results/`
directories in the repository. Rows 1–3, 5–10 and 12 need no assets: the
launchers fetch the tokenizer (network access to Hugging Face) and generate
mock data. Rows 4, 11 and 13 need the assets below.

| Row | Extra assets | Command as run |
|---|---|---|
| 4 | `HOST_MODEL` = `NousResearch/Llama-2-7b-hf` (config, tokenizer, safetensors); `HOST_DATA` = a directory with `train.npy` and `validation.npy` | `IMAGE=atomrl:lumen-latest HOST_MODEL=... HOST_DATA=... MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh` |
| 11 | `HOST_MODEL` = `Qwen/Qwen3-8B`; `HOST_DATA` = a directory with `train.jsonl` and `validation.jsonl` (alpaca schema) | `IMAGE=atomrl:lumen-latest HOST_MODEL=... HOST_DATA=... TRAIN_FILE=train.jsonl VAL_FILE=validation.jsonl MAX_STEPS=20 EVAL_INTERVAL=20 bash examples/qwen3/run_qwen3_fsdp.sh` |
| 13 | `MODEL_PATH` = `Qwen/Qwen3-8B`; `TRAIN_DATA_PATH` = the same `train.jsonl` | the launcher runs `torchrun` on the host it is started on, so start it inside the image, see below |

Row 13 as run (the repository mounted at `/workspace/ATOM`, assets at `/assets`):

```bash
docker run --rm --init --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render --ipc=host --network=host \
  --security-opt=seccomp=unconfined --cap-add=SYS_PTRACE --shm-size 16G \
  -v "$PWD/../..":/workspace/ATOM -v /path/to/assets:/assets -v /path/to/results:/results \
  -e PYTHONPATH=/workspace/ATOM/atomrl:/workspace/megatron_lm \
  -e RESULTS_DIR=/results -e MODEL_PATH=/assets/Qwen3-8B \
  -e TRAIN_DATA_PATH=/assets/alpaca/train.jsonl -e TRAIN_STEPS=20 -e WARMUP_STEPS=2 \
  --entrypoint bash atomrl:lumen-latest \
  -c 'cd /workspace/ATOM/atomrl/lumen && bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh'
```

The data for rows 4, 11 and 13 was built from `tatsu-lab/alpaca` as below.
`llama2/scripts/convert_dataset.py` writes jsonl, not the `train.npy` that the
Llama2 7B launcher reads, and `qwen3/scripts/download_dataset.py` only writes the
splits the dataset has (alpaca has `train` only), so these two steps are manual:

```python
import json, random
from datasets import load_dataset
rows = [dict(instruction=r["instruction"], input=r["input"], output=r["output"])
        for r in load_dataset("tatsu-lab/alpaca", split="train")]
random.Random(1234).shuffle(rows)
for name, part in (("train", rows[:-1000]), ("validation", rows[-1000:])):
    with open(f"alpaca/{name}.jsonl", "w") as f:
        for r in part:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")   # rows 11 and 13

# Row 4: the Llama2 tokenizer, packed into rows of 2049 tokens (SEQ_LEN + 1).
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/path/to/Llama-2-7b-hf")
def pack(path, n_rows, L=2049):
    buf, out = [], []
    for line in open(path):
        r = json.loads(line)
        buf += tok(r["instruction"] + "\n" + r["input"] + "\n" + r["output"])["input_ids"]
        buf.append(tok.eos_token_id)
        while len(buf) >= L:
            out.append(buf[:L]); buf = buf[L:]
        if len(out) >= n_rows:
            break
    return np.array(out[:n_rows], dtype=np.int64)
np.save("llama2_npy/train.npy", pack("alpaca/train.jsonl", 2000))
np.save("llama2_npy/validation.npy", pack("alpaca/validation.jsonl", 128))  # 43 rows came out
```

The step times were measured on a different machine and are not compared. The
step-20 losses of this run (Megatron rows, `lm loss` and validation loss) are:

| Row | Step 20 lm loss | Val loss | Row | Step 20 lm loss | Val loss |
|---|---:|---:|---|---:|---:|
| 1 | 2.554 | 2.534 | 7 | 6.830 | 6.762 |
| 2 | 2.991 | 2.963 | 8 | 2.708 | 2.675 |
| 3 | 3.051 | 3.008 | 9 | 2.711 | 2.692 |
| 5 | 6.549 | 6.502 | 10 | 2.427 | 2.422 |
| 6 | 6.228 | 6.197 | 12 | 2.821 | 2.789 |

The FSDP LoRA rows finished 20 steps with exit code 0: row 4 printed its
`RESULT` line (no loss value), row 11 ended at train loss 1.574 and val loss
0.980, and row 13 at train loss 1.788 (no validation line in its log).

Some of these differ from the table above, and that is run-to-run noise, not a
code change: the Megatron rows train on random mock data and their step-20 loss
is not reproducible. Row 3 gave 3.05 and then 2.65 on this code, and rows 2 and
3 on the previous commit (`207f2231`) in the same image gave 2.87 and 2.93. The
step-1 loss was identical in every run (row 2 11.210, row 3 11.600). Use step 1
and a finished run as the check, not the step-20 loss.
