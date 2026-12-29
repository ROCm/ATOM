# GRPOPerf：在 MI355X 上跑 NeMo-RL v0.8 的 GRPO 性能场景

用 AtomRL（Megatron native 训练 + ATOM 生成）在 2 x 8 MI355X 上跑
按 NeMo-RL v0.8 配方的 8 个 GRPO 性能场景（Qwen3-30B-A3B 用 NeMo-RL 定义的场景，Qwen3-8B 用它 Qwen3-32B 配方的设置），
指标按 NeMo-RL 的公式重算；Qwen3-32B 和 Qwen3-235B-A22B 的更大场景（2 到 8 台主机）在 [examples.yaml](examples.yaml) 里。[English](README.md)

**报告。** MI355X 上的最终测量（四种精度的完整四张表，Qwen3-8B 到 Qwen3-235B-A22B、8 到 64 卡）、
方法和图，见 [report/report.zh.md](report/report.zh.md)（[English](report/report.en.md)）。
从跑通到这次测量的每项优化和修掉的问题，带数据证据：[report/performance_journey.zh.md](report/performance_journey.zh.md)
（[English](report/performance_journey.en.md)）；按训练策略搜索技能
（[`.claude/skills/atomrl-strategy-search/`](../../.claude/skills/atomrl-strategy-search/SKILL.md)）的报告格式（第 1–4 节）写的本次搜索，
每行都有复现命令：[report/strategy_report.zh.md](report/strategy_report.zh.md)（[English](report/strategy_report.en.md)）。
每次运行怎么检查（NeMo-RL 的 `token_mult_prob_error` 门槛）和收敛结果：[report/correctness.zh.md](report/correctness.zh.md)（[English](report/correctness.en.md)）。
下面的结果是这个例子的第一次测量，早于报告里包含的那些加速。

## 例子

| 别名 | `run.sh` id | 模型 | 模式 | 训练 | 生成 | 机器 |
|---|---|---|---|---|---|---|
| B1 | `grpoperf-qwen3moe-onpolicy-2node` | Qwen3-30B-A3B | on-policy | Megatron EP8 x DP2 | ATOM BF16 TP1 x 16，共置 | 2x8 |
| B2 | `grpoperf-qwen3moe-1stepoff-2node` | Qwen3-30B-A3B | 1-step off | Megatron EP8，第 1 台 | ATOM BF16 TP1 x 8，第 2 台 | 2x8 |
| B3 | `grpoperf-qwen3-8b-1stepoff` | Qwen3-8B | 1-step off | Megatron TP1 x DP4，4 卡 | ATOM BF16 TP1 x 4，4 卡 | 1x8 |
| B4 | `grpoperf-qwen3-8b-onpolicy` | Qwen3-8B | on-policy | Megatron TP1 x DP8 | ATOM BF16 TP1 x 8，共置 | 1x8 |
| F1 | `grpoperf-qwen3moe-onpolicy-fp8gen-2node` | Qwen3-30B-A3B | on-policy | 同 B1 | ATOM `ptpc_fp8` | 2x8 |
| F2 | `grpoperf-qwen3moe-1stepoff-fp8gen-2node` | Qwen3-30B-A3B | 1-step off | 同 B2 | ATOM `ptpc_fp8` | 2x8 |
| F3 | `grpoperf-qwen3-8b-1stepoff-fp8gen` | Qwen3-8B | 1-step off | 同 B3 | ATOM `per_block_fp8` | 1x8 |
| F4 | `grpoperf-qwen3-8b-onpolicy-fp8gen` | Qwen3-8B | on-policy | 同 B4 | ATOM `per_block_fp8` | 1x8 |

上表每个场景按 NeMo-RL 的工作量和 GRPO 算法跑 10 步：每步 64 个 prompt x 32 条 = 2048 条，prompt + 回复 ≤ 4096，数据 OpenMathInstruct-2，
每批一次优化器步，Adam lr 3e-7、warmup 50 步、从 3e-8 起，对初始模型的 KL 0.01（k3），留一法优势，Math-Verify 奖励；MoE 的 router 冻结、用 fp64，专家重排用融合 kernel（都是 NeMo-RL 的默认设置）。
训练 BF16；FP8 行只量化生成（注意力、路由、`lm_head` 保持 BF16）。F1、F2 依赖 ATOM 在权重同步时重新量化 FP8 专家。
检查项要求第 8 步的 `perf/throughput` 在该场景默认配置结果（`examples.yaml`）的 10% 以内；B2、`B2-12P4`、F1、F2 和 `F2-12P4` 只记录，不判定。

[examples.yaml](examples.yaml) 里更大的场景工作量不同。Qwen3-32B（`Q32-*`）和它的 NeMo-RL 配方一样 warmup 2 步；上面的 Qwen3-8B 场景用同一个配方，但跑的是 30B 配方的 50 步：前几步的学习率不同，每步的工作量相同。Qwen3-235B-A22B（`Q235-*`）每步 16 个 prompt x 32 条 = 512 条，prompt + 回复 ≤ 8192，lr 5e-7、warmup 2 步、从 5e-8 起。

有两项设置会改变每步的工作量，每个场景都照表里的 NeMo-RL 配置：old log-prob 是否取自训练前向（`force_on_policy_ratio`），loss 是否带对 rollout 的重要性采样（IS）修正。
NeMo-RL 没有 Qwen3-8B 的配方，B3、B4、F3、F4 照它的 Qwen3-32B 配方。

| # | NeMo-RL 配置 | old log-prob | IS 修正 | 训练之外的前向 |
|---|---|---|---|---|
| B1 | `grpo-qwen3-30ba3b-4n4g` | 取自训练前向 | - | 参考模型 |
| B2 | `grpo-qwen3-30ba3b-4n4g-async-1off` | 取自训练前向 | token | 参考模型 |
| F1 | `grpo-qwen3-30ba3b-4n4g-mxfp8-rollout` | 单独前向 | token | old、参考模型 |
| F2 | `grpo-qwen3-30ba3b-4n4g-async-1off-mxfp8-rollout` | 单独前向 | token | old、参考模型 |
| B3 | `grpo-qwen3-32b-8n4g-async-1off` | 取自训练前向 | token | 参考模型 |
| B4 | `grpo-qwen3-32b-4n4g` | 取自训练前向 | - | 参考模型 |
| F3 | `grpo-qwen3-32b-8n4g-async-1off-mxfp8-rollout` | 取自训练前向 | token | 参考模型 |
| F4 | `grpo-qwen3-32b-4n4g-mxfp8-rollout` | 取自训练前向 | token | 参考模型 |

参考模型前向用 actor 自己的模型、临时换入初始权重（`controller.ray.ref_in_actor`），计算量和一次策略前向相同。

## 结果

`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` 上第 3–8 步，每个场景用最快的并行配置（用 `atomrl/.claude/skills/` 里的 `atomrl-strategy-search` skill 搜出来），各计入一次运行；计入的运行都通过 NeMo-RL 的正确性门槛。
运行见 [measured/runs.csv](measured/runs.csv)。每行每步的工作量和 NeMo-RL 相同：生成、上表里的前向、训练。

| # | 卡数 | 配置 | 生成 [TP,PP] | 训练 [TP,CP,EP,PP] | 平均生成长度 | Tokens/s/GPU | 步时 (s) |
|---|---|---|---|---|---|---|---|
| B1 | 16 | 共置 | [1,1] | [1,1,8,1] | 3,164 | 2,543 | 165.0 |
| B2 | 12+4 | `B2-12P4`：EP4 x DP3、4 个 ATOM 副本 | [1,1] | [1,1,4,1] | 3,169 | 2,800 | 150.1 |
| B3 | 4+4 | 同「例子」 | [1,1] | [1,1,1,1] | 3,251 | 6,189 | 139.2 |
| B4 | 8 | 同「例子」 | [1,1] | [1,1,1,1] | 3,251 | 5,412 | 159.3 |
| F1 | 16 | 共置 | [1,1] | [1,1,8,1] | 3,163 | 2,335 | 179.6 |
| F2 | 12+4 | `F2-12P4`：EP4 x DP3、4 个 ATOM 副本 | [1,1] | [1,1,4,1] | 3,165 | 2,296 | 182.8 |
| F3 | 4+4 | 同「例子」 | [1,1] | [1,1,1,1] | 3,248 | 6,155 | 139.9 |
| F4 | 8 | 同「例子」 | [1,1] | [1,1,1,1] | 3,247 | 5,452 | 157.9 |

- B1 每步：生成 71.1 s、参考模型前向 22.9 s、训练 64.9 s、权重同步 5.8 s；F1：生成 61.0 s、old log-prob 前向 23.3 s、参考模型前向 23.0 s、训练 65.6 s、权重同步 6.5 s。F2 的关键路径在训练端：old log-prob 前向 32.7 s、参考模型前向 32.2 s、训练 110.8 s、权重同步 6.9 s，生成（114.1 s）和它们重叠。B2 也是：参考模型前向 32.4 s、训练 111.2 s、权重同步 6.3 s，生成 128.4 s。
- B3 两端差不多：生成 133.9 s，对参考模型前向 31.4 s、训练 101.2 s、权重同步 2.4 s。计入的运行取自同一配置 200 步运行的第 1–10 步（warmup 之后学习率不变，也不做验证、不存 checkpoint），这 10 步和单独跑 10 步相同。F3（B3 加 FP8 生成）两端同样差不多：生成 134.6 s，对参考模型前向 31.5 s、训练 100.8 s、权重同步 2.5 s，所以 FP8 生成缩短不了它的步时。
- F4 每步：生成 86.1 s、参考模型前向 17.3 s、训练 51.0 s、权重同步 3.3 s。FP8 生成对 Qwen3-8B 只比 B4（87.4 s）快约 1 秒。
- NeMo-RL 的 fp64 router 在这里让 Qwen3-30B-A3B 的训练多花约 11%：B1 的布局放到一台机器上（`B1-1N`，第 2–4 步），用它每步训练 106.4 s，换成 fp32 router 是 95.2 s，参考模型前向 40 s 对 36 s。
  KL 项约多 2%（去掉后 104 s）；冻结 router 对耗时没有可测出的影响。两者都按 NeMo-RL 的设置保留。
- 有两处改动能把这部分开销大部分省回来。冻结的 router 不再计算 fp64 的权重梯度（autograd 本来就会把它丢掉），训练逐位不变，开 `freeze_moe_router` 时自动生效；上面的表是在它之前测的，它让 `B1-1N` 的训练快 3.2%。`policy.training.megatron_cfg.moe_expert_probs_dtype: fp32`（默认关）再让专家拿到 fp32 的路由概率，概率加权的 SwiGLU 和它的 backward 就不再在 fp64 里算；router 的 logits、softmax、top-k 仍是 fp64，和 NeMo-RL 的 fp64 加权相比，约 4e-6 的 bf16 激活差一个最低位。两项都开、每行跑两次 10 步：B1 2,640（+3.8%）、B2 2,976（+6.3%）、F1 2,437（+4.4%）、F2 2,421（+5.5%）tokens/s/GPU，每次都过门槛。
- router 冻结、不做负载均衡时，专家用得很不均：每层最热的专家是平均的 6.6 倍，8 个 EP rank 里最忙的是平均的 1.55 倍，每次 all-to-all 都要等它。`moe_expert_placement: <计数文件>`（默认关）按路由 token 计数把专家分到各 EP rank，而不是按编号连续放（降到 1.26 倍）。改变的只是专家在哪张卡上算：路由、每个专家收到的 token、一个 token 的各专家输出的求和顺序都不变，权重按 HF 编号同步给 ATOM。计数文件用同一行配置加 `moe_expert_load_dump: <计数文件>` 跑 1–2 步生成。在上面两项之上、每行跑两次 10 步：B1 2,756（+4.4%）、B2 3,064（+3.0%）、F1 2,566（+5.3%）、F2 2,539（+4.9%）tokens/s/GPU，计入的运行都过门槛。开它和下一条的 `B2-12P4` 200 步长跑，与只开上面两项的 200 步长跑逐窗口吻合：准确率差 ≤ 0.002，训推 KL 1.84–1.90e-3、训推差异中位数 1.022 始终不变，每步快 3%。
- `moe_router_sorted_topk: true`（默认关）让 log-prob 和参考前向可以逐位复现。megatron-core 只在开梯度时对 router 的 top-k 排序；不排序时 ROCm 每次返回的顺序不同，其上的 softmax、再经路由到后面每一层，最低几位都会变（两遍相同的参考前向 85% 的 token logprob 不同，平均差 0.03）。

## 长跑

用这版代码把 B4 和 B3 各跑 200 步（`B4-200`、`B3-200`；B3 在结果表里的那一行就是它的第 1–10 步）。每 20 步的汇总在 [measured/longrun.csv](measured/longrun.csv)。

| 200 步 | B4（on-policy，9.1 h） | B3（1-step off，7.9 h） |
|---|---|---|
| `token_mult_prob_error`，每 20 步的中位数 | 1.013 | 1.013 |
| 训推 KL（`rollout_corr/kl`） | 一直 7.7e-4 | 一直 7.6e-4 |
| `ref_kl`，第 1–20 / 181–200 步 | 7.3e-4 / 1.21e-3 | 7.3e-4 / 1.26e-3 |
| entropy | 0.25 | 0.25 |
| 回复长度，第 1–20 / 181–200 步（没有截断） | 3,311 / 3,207 | 3,312 / 3,203 |
| 显存峰值 | 222 GB，不增长 | 237 GB，不增长 |
| 超过 1.1 的步（单个 token）/ 最后一步 | 200 步里 8 步 / 1.013 | 200 步里 9 步 / 1.013 |

- 训推 KL 一直不变，说明 200 次权重同步都对。
- `ref_kl` 到第 80 步前一直在 7.5e-4 左右，之后平滑上升。这个底是数值上的：权重只差几个最低位时，参考前向和训练前向就不再逐位一致，BF16 的舍入差异逐层累积到约 7.5e-4（学习率接近 0 的对照一直低于 1e-4）。只有超过这个底的部分才是策略离开初始模型的量。
- 在 NeMo-RL 的学习率（3e-7）下，200 步里准确率还没有变化（0.48–0.51）；B3 的重要性采样权重均值是 1.0000。这两个长跑说明的是不发散、不漂移、权重同步不出错。

## 运行

在 `atomrl/` 下，配一个站点文件（site file：写明在哪些机器上跑、怎么连过去、数据放在哪，见 [site.example.yaml](../site.example.yaml)；2x8 的场景要两台主机和 `rdma` 一节）：

```bash
bash examples/run.sh prepare B4 --site site.yaml   # 一次：Qwen3-8B、Qwen3-30B-A3B 和数据
bash examples/run.sh B4 --site site.yaml --atom-src ..
python3 examples/GRPOPerf/metrics.py <训练日志> --gpus 8   # B1、B2、F1、F2 用 16

# 8 个场景依次跑完，约 5 小时
bash examples/run.sh suite --tier long --only B1,B2,B3,B4,F1,F2,F3,F4 --site site.yaml --atom-src ..
```

用 `--atom-src ..` 时，镜像里的 AITER 要有 `spec_verify_pick`：从 #3863 起 ATOM 的采样器会导入它。默认的 261125 镜像里没有，ATOM 启动时就会报 `ImportError` 退出。请在本地构建镜像（[发布镜像 8.4.2](../docs/08-release_cn.md)），并给本页的命令加上 `--image release=atomrl:release`。

B2、F2 两行用条目 `B2-12P4`、`F2-12P4` 跑：12 张训练卡（8 + 4），第二台剩下的卡上跑 4 个 ATOM 副本；其余各行就是场景本身。
`B1-1N` 在一台机器上跑 B1 的共置布局，用来做训练端的实验。

```bash
bash examples/run.sh B2-12P4 --site site.yaml --atom-src .. --no-check
```

`prepare` 只在第一台主机上跑。两台及以上的场景，要在其余每台主机的相同路径上放同一份数据目录（模型和数据）。

站点文件的 `rdma` 一节填哪种网卡，取决于训练卡怎么分到各主机：

- `B2-12P4`、`F2-12P4` 一台放 8 张训练卡、另一台放 4 张，要用一张能连到对面所有 GPU 的网卡：这里是每台一张 200 Gb/s（`hca: mlx5_0`，`gid_index: 3`），30B 各行也是在它上面测的。
- 每台训练卡数相同的场景可以用 8 张 400 Gb/s（`hca: ionic`，`gid_index: 1`）。这些网卡只和对面同编号的互通，所以不均分的布局在第一次训练集合通信时就会失败。容器里还要把主机自己的 `libionic` 挂到镜像的那一份上（站点文件里该镜像的 `run_args`）。8 台主机时 RCCL 还要设 `NCCL_CROSS_NIC=0`，否则集合通信可能把不同编号的网卡连在一起；8 台主机的场景已经设好。

在主机之间用 RDMA 同步权重的场景都设了 `HSA_USERPTR_FOR_PAGED_MEM=1`：ATOM 给模型进程的默认值是 0，RCCL 就不能向网卡注册缓冲，第一次权重同步会失败。

2 到 8 台主机的 Qwen3-32B（`Q32-*`）和 Qwen3-235B-A22B（`Q235-*`）场景是为报告在较早的代码上测的，列在 [examples.yaml](examples.yaml) 里；它们的检查只记录吞吐，不判定。

`prepare` 按 `DAPO/tools/prepare_data.py` 固定的 revision 下载该场景要用的模型（就是测量用的版本；Qwen3-235B-A22B 有 470 GB），再用 [prepare_data.py](prepare_data.py)
生成 NeMo-RL 的数据：OpenMathInstruct-2 `train_1M`（固定 revision），95/5 切分（seed 42）和 `cot.txt` 提示，95 万 / 5 万条。
每个场景约 30–55 分钟，四机的 Qwen3-235B-A22B 场景要 70 分钟以上。每次运行和其他例子一样判定（退出码、跑到最后一步、权重同步、吞吐检查），结果在 `atomrl/output/regression/<时间>-<label>/`（`summary.md` 和日志）；`metrics.py` 从训练日志算出表里各列和 NeMo-RL 的门槛。
要用 NeMo-RL 的布局，例如给 B1 加 `--override policy.training.megatron_cfg.expert_model_parallel_size=16`。

数据是用 `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125`（`4ede265ad0f1`）、用 `--atom-src ..` 挂上当时的 checkout（在 #3863 之前）测的：F1、F2 要用它的 FP8 专家重新量化，镜像里的 ATOM 还没有。
共置的场景（B1、F1、B4、F4）把 `PYTORCH_CUDA_ALLOC_CONF` 设为空：这个镜像的 torch 上 `expandable_segments` 会生效，sleep 的共置 ATOM 就不再归还显存。

## FP8 训练

4 个 FP8 场景把训练也换成 FP8：TransformerEngine tensorwise current scaling、E4M3、首尾各一层保持 BF16，rollout 不变，配置同「例子」；
261125 上每个场景一次运行（[measured/runs.csv](measured/runs.csv)）。NeMo-RL 的 FP8 配方训练用 BF16，它的门槛是针对 BF16 训练定的，这里不适用，改为列出偏差数值。
这组数据是在上面的 NeMo-RL GRPO 对齐之前测的（KL 为 0、组内均值 / std 优势、字符串匹配奖励）。对齐后的同样场景见[报告](report/report.zh.md)的表 2。

| # | Tokens/s/GPU | 步时 (s) | 训练 (s) | 对 BF16 训练 | `k3_kl` | `token_mult_prob_error` 中位数 / 最后一步 |
|---|---|---|---|---|---|---|
| F1 | 2,370 | 176.8 | 78.8 | -12.9% | 0.0069 | 1.20 / 2.74 |
| F2 | 2,076 | 202.0 | 138.8 | -22.8% | 0.0069 | 1.70 / 1.06 |
| F3 | 6,315 | 136.1 | 75.7 | +0.6% | 0.0074 | 1.95 / 1.96 |
| F4 | 5,968 | 144.3 | 39.2 | +6.0% | 0.0074 | 3.15 / 30.2 |

- “对 BF16 训练”指同一配置、训练用 BF16（2,719、2,688、6,278、5,631 tokens/s/GPU）。
- Qwen3-8B 训练快 18–19%；Qwen3-30B-A3B 的分组专家 GEMM 用 FP8 反而比 BF16 慢（hipBLASLt 报告没有调优过的 kernel）。F3 的步时受生成限制。
- BF16 训练时 `k3_kl` 为 0.0028–0.0034：FP8 训练按张量量化，rollout 按 block（8B）或按 token 和通道（30B）量化。
- 这个镜像上 TE 不支持 blockwise（`Float8BlockScaling`）和 MXFP8。DAPO 例子 3、4 的 FP8 训练用的是 FSDP2 上 Lumen 的 blockwise kernel，Megatron native 用不到。

```bash
bash examples/run.sh F4 --site site.yaml --atom-src .. --no-check \
  --override quantization.training.fp8=e4m3 \
  --override quantization.training.fp8_recipe=tensorwise \
  --override quantization.training.num_first_layers_in_bf16=1 \
  --override quantization.training.num_last_layers_in_bf16=1
# F1 另加：--override policy.generation.atom_cfg.gpu_memory_utilization=0.52
#（FP8 训练多占显存，0.60 时 ATOM 唤醒会 OOM）
```

## 指标

- Tokens/s/GPU = 一步的 token 数（prompt + 回复，样本全算）÷ 步时 ÷ 全部 GPU（含生成卡），AtomRL 日志里就是 `perf/throughput`。
  平均生成长度 = 平均回复 token 数。
- 门槛：`token_mult_prob_error`（exp|生成 logprob − 训练 logprob| 的平均）10 步的中位数 < 1.1，且最后一步 < 1.1。

## 和 NeMo-RL 的差异

算法相同，每步的工作量也相同；不同的只是东西放在哪里、怎么跑。第一条和第四条说的是 30B 和 8B，更大的场景写在括号里。

- 参考模型的权重一直放在 GPU 上，参考前向时原地交换进去；NeMo-RL 把它放在主机内存里，每步拷进拷出。优化器也不 offload：MI355X 的显存放得下。（Qwen3-32B 和 NeMo-RL 一样把参考权重放在主机内存；四台主机的 Qwen3-235B-A22B 把优化器放在主机内存。）
- 1-step off 在更新权重前等正在生成的那一批结束；NeMo-RL 在生成中途更新权重（`in_flight_weight_updates`），它有一部分轨迹混合了两个策略。
- FP8 生成用 ATOM 的 `ptpc_fp8`（30B）和 `per_block_fp8`（8B），NeMo-RL 用 MXFP8，保持 BF16 的层相同。报告的表 4 是同样的场景换成 MXFP8 生成，ATOM 的权重同步同样能重新量化。
- 梯度规约用 FP32（NeMo-RL 用 BF16）。（Qwen3-32B 用 BF16。）
- 每行用最快的并行配置（写在表里），不是 NeMo-RL 的布局。
- NeMo-RL 每 10 步验证一次；这里不验证，不影响训练。
- prompt 来自同一份数据、同样的切分和 seed，打乱的顺序不同。
