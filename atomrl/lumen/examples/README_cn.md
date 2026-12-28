# Lumen Examples Runbook

用来检查新功能的小模型、单机训练。一行一个命令，每条都跑 20 step。先按模型排，再按精度排：BF16、FP8 delayed、FP8 blockwise、MXFP4。

> English: [README.md](README.md)

文末的 step time 是这页单独跑的一组 20 step 结果，同一镜像。各例子自己的 README 里是另外的数字，测量设置不同，和文末的表不可直接比较。

MXFP4 跑在 gfx950（MI350 / MI355）。`run_qwen3_fsdp.sh` 遇到 `MODE=mxfp4` 会直接退出。

超过 10B 的跑法，以及两机的 Qwen3-30B-A3B，不列在这里。Llama3.1 的真实数据预训练是 `examples/llama31/run_pretrain.sh`。细节见 [llama2](llama2/README.md)、[llama31](llama31/README.md)、[qwen3](qwen3/README.md)、[dsv4](dsv4/README.md)。单机 Qwen3-30B-A3B SonicMoE 的四个实验（Megatron 和 FSDP，BF16 和 FP8）见 [qwen3-30b-a3b](qwen3-30b-a3b/README.md)。

## Docker 环境

这些例子支持两种依赖策略：

- **最新源码**：使用 `atomrl/docker/Dockerfile.lumen`，从上游仓库拉取最新
  AITER。
- **固定版本**：使用 `atomrl/docker/Dockerfile.lumenrelease`，使用该文件中
  记录的固定 AITER 版本。

两个镜像都会安装当前 checkout 中的 `atom`、`atomrl`，以及例子需要的
`peft` 和 `accelerate` 版本。在仓库根目录执行下面任意一种构建：

```bash
docker build --pull --no-cache \
  --build-arg AITER_REF=main \
  -f atomrl/docker/Dockerfile.lumen \
  -t atomrl:lumen-latest .

docker build --pull --no-cache \
  -f atomrl/docker/Dockerfile.lumenrelease \
  -t atomrl:lumen-release .
```

如果不需要重新构建，也可以直接拉取固定的 Lumen examples 镜像：

```bash
docker pull rocm/atom-dev:lumen-examples-runbook-gfx950-rocm7.14.0-261107
```

CI 的 README case 使用最新源码版 `Dockerfile.lumen`。

## 必跑的行

跑第 **1、6、10、12、13** 行。这五行合在一起覆盖 BF16、FP8 delayed、FP8 blockwise、MXFP4 和 FSDP。其余行只有改到对应路径时再跑。

| # | 覆盖 | 启动 |
|---|---|---|
| 1 | Llama2-7B，BF16，Megatron | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 6 | Llama3.1-8B，FP8 delayed，Megatron | `TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 10 | Qwen3-8B，FP8 blockwise，Megatron | `MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 12 | Qwen3-8B，MXFP4，Megatron | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh` |
| 13 | Qwen3-8B，MXFP4，FSDP2 LoRA | `TRAIN_STEPS=20 WARMUP_STEPS=2 bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh` |

---

## Llama2-7B

| # | 何时跑 | 精度 | 后端 | 例子 | GPU | 启动 |
|---|---|---|---|---|---|---|
| 1 | 每次必跑 | BF16 | Megatron | 预训练，mock 数据 | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 2 | 按需 | FP8 delayed | Megatron | 预训练，mock 数据 | 8× MI350X | `TRAIN_STEPS=20 bash examples/llama2/run_pretrain_llama2_7b.sh` |
| 3 | 按需 | FP8 blockwise | Megatron | 20 step smoke，mock 数据 | 8× MI350X | `MODEL=llama2 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 4 | 按需 | FP8 blockwise | FSDP | LoRA SFT | 8× MI350X | `MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh` |

第 2 行是 hybrid FP8、delayed scaling。第 4 行的启动脚本也接受 `fp8_delayed` 和 `fp8_blockwise2d`，这一行是 blockwise。它需要 `HOST_MODEL`（HuggingFace Llama-2-7b）和 `HOST_DATA`（里面有 `train.npy` 和 `validation.npy`）。日志写到 `examples/llama2/results/`。

---

## Llama3.1-8B

| # | 何时跑 | 精度 | 后端 | 例子 | GPU | 启动 |
|---|---|---|---|---|---|---|
| 5 | 按需 | BF16 | Megatron | 预训练，mock 数据 | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 6 | 每次必跑 | FP8 delayed | Megatron | 预训练，mock 数据 | 8× MI350X | `TRAIN_STEPS=20 bash examples/llama31/run_pretrain_llama31_8b.sh` |
| 7 | 按需 | FP8 blockwise | Megatron | 20 step smoke，mock 数据 | 8× MI350X | `MODEL=llama31 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |

第 6 行是 hybrid FP8、delayed scaling。

---

## Qwen3-8B

| # | 何时跑 | 精度 | 后端 | 例子 | GPU | 启动 |
|---|---|---|---|---|---|---|
| 8 | 按需 | BF16 | Megatron | 预训练，mock 数据 | 8× MI350X | `PRECISION=bf16 TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 9 | 按需 | FP8 delayed | Megatron | 预训练，mock 数据 | 8× MI350X | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b.sh` |
| 10 | 每次必跑 | FP8 blockwise | Megatron | 20 step smoke，mock 数据 | 8× MI350X | `MODEL=qwen3 TRAIN_STEPS=20 bash examples/run_fp8_blockwise_pretrain.sh` |
| 11 | 按需 | FP8 blockwise | FSDP / FSDP2 | LoRA SFT，e4m3 blockwise2d | 8× MI350X | `MAX_STEPS=20 EVAL_INTERVAL=20 bash examples/qwen3/run_qwen3_fsdp.sh` |
| 12 | 每次必跑 | MXFP4 | Megatron | 预训练，mock 数据 | 8× MI350X | `TRAIN_STEPS=20 bash examples/qwen3/run_pretrain_qwen3_8b_mxfp4.sh` |
| 13 | 每次必跑 | MXFP4 | FSDP2 | LoRA SFT | 8× MI350X | `TRAIN_STEPS=20 WARMUP_STEPS=2 bash examples/qwen3/run_qwen3_fsdp_mxfp4_sft.sh` |

第 8 行同时是第 9 行和第 12 行的 BF16 基线。第 9 行是 hybrid FP8、delayed scaling。Megatron 的 MXFP4 配方最后 5 层保持 BF16。

第 12 行还可以 `LAUNCH=native`（不进 Docker）。镜像是 `lumen:dev`；`examples/qwen3/build_mxfp4_lumen_image.sh` 会打出带 Lumen 源码的 `lumen/mxfp4-lumen:gfx950`。

第 13 行走 `run_qwen3_fsdp_mxfp4_sft.sh`，需要 `MODEL_PATH` 和 alpaca 格式的 `TRAIN_DATA_PATH`。第 11 行的 `run_qwen3_fsdp.sh` 需要 `HOST_MODEL` 和 `HOST_DATA`，遇到 `MODE=mxfp4` 会退出。`MXFP4_COMM=1` 才打开 packed-FP4 all-gather。参数和哪些层留在 BF16 写在 [qwen3/README.md](qwen3/README.md)。

`run_qwen3_fsdp_mxfp4_pretrain.sh` 是 FSDP2 全参预训练，不在编号里。8×MI350X、GBS 16、seq 8192、step 21–250 的中位数：加上 `--aiter-attn --lumen-norm --fuse-rope` 是 1,310 ms，只开 MXFP4 是 1,844 ms，BF16 是 1,951 ms。

`examples/scripts/train_pretrain.sh` 是第 12 行的训练本体，接受 `MODEL=llama2_7b|llama31_8b|qwen3_8b` 和 `PRECISION=bf16|fp8|mxfp4`。MXFP4 只有 Qwen3-8B 有 Docker 包装；另外两个模型要自己 export `LUMEN_ROOT`、`MEGATRON_ROOT`、`RESULTS_ROOT`、`TOKENIZER_PATH` 再直接调这个脚本。`DRY_RUN=1` 只打印 `torchrun` 命令。

## CI 映射

Lumen GPU shard 会使用 `atomrl/docker/Dockerfile.lumen` 和 AITER `main` 构建镜像。
第 1–12 行直接在 runner 上调用原有 launcher，让内层容器拿到真实 host 路径；
第 13 行直接在同一个容器里执行。CI 会从共享模型目录查找 Llama-2-7b-hf（第 4 行）和
Qwen3-8B（第 11、13 行），找不到就报错且不会下载大模型；NumPy 和 Alpaca
JSONL smoke 数据由 CI 确定性生成。每个容器都把当前 checkout 挂到
`/workspace/ATOM`，并只用 `--no-deps` 刷新根目录 editable 安装。

---

## 20 step，8×MI350X

下面的表格来自历史 runbook 镜像，仅用于对比。micro-batch 1，global batch 8，
序列 2048，seed 1234。步时是第 2–20 step 的中位数。

| # | 步时 | 第 20 step loss | val loss |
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

## Qwen3-30B-A3B，单机，SonicMoE

Qwen3-30B-A3B（128 experts，top-8），8×MI350X，TP=PP=CP=1，EP=8。Seq 4096，MBS 2，GBS 256，20 step，真实权重，FineWeb 样本。模型、序列长度和 batch 都和上表不同，不可直接比较。

| 运行 | 精度 | 后端 | 步时中位数（step 11–20） | samples/s | 第 1 step lm loss / grad norm | 启动方式 |
|---|---|---|---:|---:|---|---|
| Megatron BF16 | BF16 | Megatron，SonicMoE FlyDSL | 8.486 s | 30.17 | 2.594373 / 6.609 | [§2](qwen3-30b-a3b/README.md#2-megatron-bf16) |
| Megatron FP8 | blockwise2d | Megatron，SonicMoE Triton | 8.212 s | 31.17 | 2.594404 / 6.498 | [§3](qwen3-30b-a3b/README.md#3-megatron-fp8) |
| FSDP BF16 | BF16 | FSDP2，SonicMoE | 10.143 s | 25.24 | 2.561523 / 6.727 | [§4](qwen3-30b-a3b/README.md#4-fsdp-bf16) |
| FSDP FP8 | blockwise2d | FSDP2，SonicMoE Triton | 9.462 s | 27.06 | 2.562195 / 6.563 | [§5](qwen3-30b-a3b/README.md#5-fsdp-fp8) |

原 runbook 的步时是 8.562 s、8.292 s、10.251 s、9.561 s。在这棵树上测得的第 1 step loss 与 runbook 一致到六位数字。步时噪声约 50–100 ms。

这些步时是用旧的 `lumen/moe` AITER 分支（`79c1a41`）测的。现在代码要求主线 AITER；kernel benchmark 里主线在 BF16 上慢 6–9%，FP8 上慢约 23%。这四个运行已在 2026-12-09 用主线 AITER 重跑，都跑完了 20 step，第 1 step loss 与上表一致到约 1e-4（步时不可比，重跑用的是另一台机器）。见 [Mainline AITER status](qwen3-30b-a3b/README.md#mainline-aiter-status)。

这四个运行要用 `zhangdanyangamd/lumen:qwen3-30b-a3b-350x-pretrain260829-multistream` 镜像（带 Transformer Engine 和 Megatron-LM core_r0.17），再把主线 AITER 和 FlyDSL >= 0.5.0 挂到它上面；`atomrl:lumen-latest` 跑不了。它们也在 `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` 里跑完了：这个镜像自带固定的 AITER 和 FlyDSL 0.5.0，但要设 `MEGATRON_ROOT`。具体步骤见 [qwen3-30b-a3b, What the runs use](qwen3-30b-a3b/README.md#what-the-runs-use)。

Megatron 运行需要转换好的 checkpoint：`/nobackup/checkpoints/Qwen3-30B-A3B-tp1-pp1-ep8`。BF16 的 Megatron 运行还需要 FlyDSL checkout（`FLYDSL_ROOT`）。下载和转换步骤见 [qwen3-30b-a3b §1](qwen3-30b-a3b/README.md#1-assets)。

---

## 第 1–13 行的复现环境

上面 13 行在 2026-12-09 都跑到了第 20 step，退出码 0。在一台 8×MI355X（gfx950）节点上逐个运行，镜像是用 `atomrl/docker/Dockerfile.lumen` 构建的 `atomrl:lumen-latest`（默认 `AITER_REF=main`，所以 AITER 的 commit 会变；这次的镜像 ID 是 `15ce2240f09e`，构建于 2026-12-07）：

| 组件 | 版本 |
|---|---|
| AITER | `e62e1a7e3`（`/app/aiter-test`） |
| ROCm / PyTorch | 7.2.4 / 2.10.0+rocm7.2.4 |
| Megatron-LM | ROCm Megatron-LM `8dd45f5`，在 `/workspace/megatron_lm`（源码目录，不是 pip 安装） |
| FlyDSL | 0.5.5 |
| 其他 | `transformers` 5.16.1、`peft` 0.21.2、`accelerate` 1.15.0、`torchao` 0.18.0、`ray` 2.61.0、apex 1.10.0；没有 Transformer Engine |

launcher 自己会调用 `docker run`，所以在宿主机上、`atomrl/lumen` 目录下用 `IMAGE=atomrl:lumen-latest` 运行。每个 Megatron 行都用 `MBS=1 GBS=8 SEQ_LEN=2048 TRAIN_STEPS=20`（第 3、7、10 行的前三项是 `run_fp8_blockwise_pretrain.sh` 的默认值），并把 `RESULTS_DIR` / `LOG_DIR` / `HOST_RESULTS` 指到 checkout 之外，这样运行不会在仓库里留下 `results/` 目录。第 1–3、5–10、12 行不需要额外资源：launcher 会下载 tokenizer（需要能访问 Hugging Face）并生成 mock 数据。第 4、11、13 行需要下面的资源。

| 行 | 额外资源 | 实际命令 |
|---|---|---|
| 4 | `HOST_MODEL` = `NousResearch/Llama-2-7b-hf`（config、tokenizer、safetensors）；`HOST_DATA` = 含 `train.npy` 和 `validation.npy` 的目录 | `IMAGE=atomrl:lumen-latest HOST_MODEL=... HOST_DATA=... MODE=fp8_blockwise SEQ_LEN=2048 TRAIN_STEPS=20 bash examples/llama2/run_fsdp_lora_7b.sh` |
| 11 | `HOST_MODEL` = `Qwen/Qwen3-8B`；`HOST_DATA` = 含 `train.jsonl` 和 `validation.jsonl`（alpaca 格式）的目录 | `IMAGE=atomrl:lumen-latest HOST_MODEL=... HOST_DATA=... TRAIN_FILE=train.jsonl VAL_FILE=validation.jsonl MAX_STEPS=20 EVAL_INTERVAL=20 bash examples/qwen3/run_qwen3_fsdp.sh` |
| 13 | `MODEL_PATH` = `Qwen/Qwen3-8B`；`TRAIN_DATA_PATH` = 同一个 `train.jsonl` | 这个 launcher 直接在启动它的机器上跑 `torchrun`，所以要在镜像里启动，见下 |

第 13 行的实际运行方式（仓库挂到 `/workspace/ATOM`，资源在 `/assets`）：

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

第 4、11、13 行的数据是用 `tatsu-lab/alpaca` 生成的，脚本见英文版 [Reproduction environment for rows 1–13](README.md#reproduction-environment-for-rows-113)。原因是 `llama2/scripts/convert_dataset.py` 写的是 jsonl，不是 Llama2 7B launcher 读的 `train.npy`；`qwen3/scripts/download_dataset.py` 只写数据集里有的 split（alpaca 只有 `train`），所以这两步要手动做：alpaca 打乱后（seed 1234）最后 1000 行作 `validation.jsonl`，其余作 `train.jsonl`（第 11、13 行用）；第 4 行用 Llama-2 tokenizer 把文本拼成每行 2049 个 token（SEQ_LEN + 1）的 int64 二维数组，`train.npy` 2000 行，`validation.npy` 43 行。

步时是在另一台机器上测的，不做比较。本次运行第 20 step 的 loss（Megatron 行，`lm loss` 和 val loss）：

| 行 | 第 20 step lm loss | val loss | 行 | 第 20 step lm loss | val loss |
|---|---:|---:|---|---:|---:|
| 1 | 2.554 | 2.534 | 7 | 6.830 | 6.762 |
| 2 | 2.991 | 2.963 | 8 | 2.708 | 2.675 |
| 3 | 3.051 | 3.008 | 9 | 2.711 | 2.692 |
| 5 | 6.549 | 6.502 | 10 | 2.427 | 2.422 |
| 6 | 6.228 | 6.197 | 12 | 2.821 | 2.789 |

FSDP LoRA 行都跑完了 20 step，退出码 0：第 4 行打印了 `RESULT` 行（没有 loss 值），第 11 行结束时 train loss 1.574、val loss 0.980，第 13 行 train loss 1.788（日志里没有验证行）。

其中有些与上面的表不同，这是运行间的噪声，不是代码改动造成的：Megatron 行用随机 mock 数据，第 20 step 的 loss 不可复现。第 3 行在同一份代码上先后得到 3.05 和 2.65；上一个 commit（`207f2231`）在同一镜像里跑第 2、3 行得到 2.87 和 2.93。每次运行的第 1 step loss 都相同（第 2 行 11.210，第 3 行 11.600）。检查时看第 1 step 和是否跑完，不要看第 20 step 的 loss。
