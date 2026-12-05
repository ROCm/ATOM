# RL 草稿模型联合训练复现包

> English version: [README.md](README.md)

本复现包用于复现 Qwen3-8B 的自回归（AR）与在线 DSpark 联合训练配对实验，包含固定的运行输入、
来源记录、离线日志分析、W&B 历史补传和已验证结果。原始日志、checkpoint、模型和数据不纳入 Git。

## 实验设置

paper-aligned 两组均使用 BF16 Qwen3-8B（非 Base）、GRPO、4K 输入 / 16K 输出（总计 20K）、
32 个 prompt × 16 次生成 = 512 条 response、8 个 FSDP2 actor worker，以及 8 个同卡部署的
ATOM TP1 replica。策略模型 LR 为 1e-6，warmup 5 步，weight decay 0.1；采样 temperature=1、
top-p=1。AIME 在完成第 5、10 步时评测现有全部 960 行。

DSpark 组增加官方 `deepseek-ai/dspark_qwen3_8b_block7` 草稿模型，LR 3e-5、64 个 anchor、
weight decay 0.01、loss weight 1。除草稿/投机设置外，AR 和 DSpark 的 paper 配置保持一致；
两组都使用 level-2 sleep。fixed-prompts32 运行每一步重复同一组 32 个唯一的已准备
prompt，用于隔离 acceptance 的变化。

## 文件

- `configs/paper_aligned_{ar,dspark}_bf16.yaml`：严格配对的正式实验。
- `configs/fixed_prompts32_acceptance_bf16.yaml`：固定同一组 32 个唯一 prompt 的检查。
- `configs/exploratory_release_4k_*.yaml`：早期 4K 结果的探索性重建，不能与 paper-aligned
  实验混用。
- `scripts/prepare_data.sh`：固定版本 Qwen3-8B、官方 DSpark、DAPO-Math-17k、
  AIME-2024，以及可重复执行的 4096-token 过滤。
- `scripts/run_benchmark.sh`：smoke/full 启动，并保留日志、配置、commit、环境和哈希。
- `scripts/summarize.py`：解析 callback scalar，输出 JSON/Markdown。
- `scripts/upload_wandb.py`：历史 scalar 回放和原始日志 artifact 上传。
- `results/verified_summary.{md,json}`：纳入版本控制的已验证测量结果。
- `results/provenance.json`：完整哈希、字节数、源路径、commit、执行环境、W&B run ID
  和汇总命令。

## 复现

在 `atomrl/` 下运行：

```bash
export DATA_ROOT=/data/atomrl-draft
bash examples/rl-draft-cotraining/scripts/prepare_data.sh

bash examples/rl-draft-cotraining/scripts/run_benchmark.sh ar full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh dspark full
bash examples/rl-draft-cotraining/scripts/run_benchmark.sh fixed-prompts32 full
```

把 `full` 换成 `smoke` 可只运行一步并关闭验证。每次运行都会创建唯一的 UTC 目录，不覆盖已有
日志或结果。任何脚本都不接受凭据参数。

汇总一对配对日志：

```bash
python examples/rl-draft-cotraining/scripts/summarize.py \
  --ar-log examples/rl-draft-cotraining/logs/<ar-run>/trainer.log \
  --dspark-log examples/rl-draft-cotraining/logs/<ds-run>/trainer.log \
  --expected-steps 10 --validation-steps 5,10 \
  --output-json examples/rl-draft-cotraining/results/runs/summary.json \
  --output-md examples/rl-draft-cotraining/results/runs/summary.md
```

解析器会保留每一步 callback 中所有有限的 `key=value` scalar，并报告全步、稳态第 2–6 步、
去除验证的 core wall ratio、汇总 E2E/rollout ms/token ratio、acceptance、AIME、显存、
KL，以及全部原始 scalar 序列。

上传 W&B 时，只在环境变量中设置 `WANDB_API_KEY`：

```bash
python examples/rl-draft-cotraining/scripts/upload_wandb.py \
  --project <project> --group <group> --name <name> \
  --log <trainer.log> --config <config.yaml> --summary <summary.json> \
  --metadata <training-metadata.json> [--run-id <existing-run-id>]
```

脚本按原始 step 上传每一个 callback scalar。提供 `--metadata` 时，脚本会校验训练时的
config/log 哈希，并把 config、log、summary 和 metadata 一并放入 artifact；未提供时，
训练来源明确标为未知，当前 checkout 只标记为上传环境。来源信息见
[logs/README.md](logs/README.md)。

已验证的 BF16 runs 位于
[`danyzhan-amd/ATOMRL`](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL)，
group 为 `qwen3-8b-dspark-cotrain-mi350x`。

## 已验证结果与解读

paper-aligned 10 次更新（含第 5、10 步 AIME）总 wall time 为 AR 6435.605 s、DSpark
4279.938 s（1.5037×），汇总 E2E token speedup 为 1.4929×。rollout 为 3718.543 s
对 2278.468 s（1.6320×），汇总 rollout token speedup 为 1.6203×。DSpark acceptance
均值 3.415，范围 3.299–3.638。完整数字、fixed-prompts32 变化、KL 和计算方法见
[results/verified_summary.md](results/verified_summary.md)。

本地测量使用 8× MI350X 和 AtomRL/ATOM；论文使用 32× H100 和不同后端。GPU 数量、架构、
kernel、调度、sleep 和 refit 都不同。汇总 ms/token 可以归一化随机输出长度，但不能消除
硬件/后端差异。第 10 步 AIME（AR 0.567708、DSpark 0.551042）不足以在仅 10 次更新后
声称存在质量差异。
