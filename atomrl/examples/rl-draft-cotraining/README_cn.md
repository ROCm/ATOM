# Qwen3 RL 草稿模型联合训练

> English version: [README.md](README.md)

本例提供可复现的 Qwen3-8B 自回归（AR）和在线 DSpark 联合训练输入。目录中不包含测量结果、
日志、checkpoint、模型或已准备的数据。

## 配置

- `configs/sync_ar_bf16.yaml`：8 张同卡 actor/rollout GPU 的同步 AR 基线。
- `configs/sync_dspark_bf16.yaml`：严格配对的同步 DSpark 联合训练配置。
- `configs/async_4plus4_ar_bf16.yaml`：4 actor + 4 rollout GPU 的单步离策略 AR 基线。
- `configs/async_4plus4_dspark_bf16.yaml`：严格配对的异步 DSpark 配置。

每一对 AR 和 DSpark 配置仅在草稿模型训练和投机生成设置上有差异。

## 复现

在 `atomrl/` 下运行：

```bash
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh

bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-ar smoke
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh sync-dspark smoke
```

把 `smoke` 改成 `full` 可运行完整配置。异步配对配置的运行方式：

```bash
export ATOMRL_WEIGHT_SYNC_DIR=/dev/shm/atomrl-joint-sync
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh async-ar smoke
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh async-dspark smoke
```

`prepare_data.sh` 下载固定 revision 的 Qwen3-8B 和 DSpark checkpoint，并准备固定 revision
的 DAPO-Math-17k 和 AIME-2024 parquet 文件，将 prompt 限制为 4,096 token。

每次 benchmark 都创建唯一的 UTC 运行目录。日志和运行时 metadata 会被 Git 忽略。认证信息
只由底层工具从环境变量读取；脚本不接受凭据参数。
