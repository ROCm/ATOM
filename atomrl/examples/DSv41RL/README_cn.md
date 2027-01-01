# DSv41RL：在 MI355X 上做 DeepSeek-V4.1-Flash 的 LoRA 与全参强化学习

用 AtomRL（Megatron-Core 训练，ATOM 生成）在 AMD Instinct MI355X 上训练 DeepSeek-V4.1-Flash：LoRA 例子用 verl #8403 的 DAPO 配方，全参例子用 Miles 的 DeepSeek-V4.1-Flash 配方。[English](README.md)

- **LoRA**：8 × MI355X（含路由专家 LoRA）每步 **203.0 s**（25 步全程均值 206.4 s）。25 步里验证集准确率 50.5% → 67.6%。
- **全参**：16 × MI355X 每步 **140.6 s**。80 步里验证集准确率 0.49 → 0.80。全参这个工作量受每步数 TB 的数据搬运和软件开销限制，GPU 算力只占很小一部分（见“全参每步的时间花在哪里”）。
- 报告：[Miles 移植到同一套 16 × MI355X 上的对比](report/miles-mi355x.zh.md)（同工作量下 AtomRL 比调优后的 Miles 快约 2.0 倍）、[LoRA 训推逐位一致](report/lora-kl0.zh.md)（KL=0，`kl0/`）。
- [`fde_triage/`](fde_triage/README_cn.md)：训练模型给缺陷工单分派团队的完整例子，LoRA 和全参各一份。

## 例子

| 例子（`run.sh` id 和配置） | 训练方式 | 训练端布局 | 生成端布局 | 节点 |
|---|---|---|---|---|
| L1：`dsv41-flash-lora-routed-1node`（`configs/dapo_dsv41_flash_lora_routed_1node.yaml`） | LoRA rank 32，第 20–39 层的注意力、共享专家、路由专家 | Megatron EP8，整层重算，打包 | ATOM 2 个 TP4 副本，带专家并行，共置 | 1 × 8 |
| L2：`dsv41-flash-lora-routed-zeroadv-1node`（`configs/dapo_dsv41_flash_lora_routed_zeroadv_1node.yaml`） | 同 L1，只训练有梯度的样本 | 同 L1 | 同 L1 | 1 × 8 |
| F1：`dsv41-flash-fullparam-2node`（`configs/grpo_dsv41_flash_fullparam_2node.yaml`） | 全参（router 和专家偏置冻结） | Megatron PP2 × EP8，整层重算，专家优化器按步流式 | ATOM 每节点一个 TP8 × EP8 引擎，BF16 专家和 dense，R3 | 2 × 8 |
| F2：`dsv41-flash-fullparam-zeroadv-2node`（F1 加 `algorithm.skip_zero_advantage=true`） | 同 F1，只训练有梯度的样本 | 同 F1 | 同 F1 | 2 × 8 |

模型是 DeepSeek-V4.1-Flash 发布版（40 层，384 个路由专家，每 token 选 6 个，加 1 个共享专家；dense FP8，路由专家 FP4）。

## 工作量

| | LoRA（L1、L2） | 全参（F1、F2） |
|---|---|---|
| 配方 | verl #8403 的 DeepSeek-V4.1 LoRA DAPO | Miles 的 DeepSeek-V4.1-Flash GRPO |
| 数据和每步样本 | DAPO-Math-17k，128 题 × 8 = 1,024 条 | DAPO-Math-17k，16 题 × 8 = 128 条 |
| 长度和采样 | 回复上限 2,048，thinking 模板，温度 1.0 | 回复上限 2,048，thinking 模板，温度 0.8 |
| 损失 | DAPO：clip 0.2 / 0.28，按 token 平均，优势不除标准差，无 KL、无熵项；每步单独重算 old-policy | GRPO：clip 0.2 / 0.28，先按 token、再按条平均，无 KL；R3 路由回放 |
| 优化器 | Adam，lr 3e-5，β 0.9 / 0.95，每步一次更新 | Adam，lr 1e-6，β 0.9 / 0.98，weight decay 0.1，每步一次更新 |
| 可训参数 | rank 32 / alpha 32 的 LoRA，第 20–39 层的注意力、共享专家和路由专家；路由专家的 adapter 在 hidden 一侧所有专家共用、中间维一侧每个专家一份 | 全部参数，router 和专家偏置冻结 |
| 精度 | 生成用发布版 FP8 dense + FP4 专家，训练 BF16 | 训练和生成都是 BF16 |

## 结果

各次运行都在 `measured/`（`comparison_runs.csv`、`lora_runs.csv`、`lora_steps.csv`），图由 `report/plot_charts.py` 从 `report/data/` 画出。

### LoRA：8 × MI355X

| | L1（MI355X） |
|---|---|
| 整步，三次运行各取第 2–24 步中位数 | **203.0 s**（201.9–204.5） |
| 整步，25 步全程均值 | 206.4 s（205.7–207.9） |
| 整步，25 步中位数 | 203.0 s |
| 生成 / old-policy / 训练更新 / adapter 同步 | 62.7 / 39.8 / 90.5 / 9.4 s |
| 25 步平均回复长度 | 1,475–1,485 token |
| 每步同步的 adapter | 3.53 GB |

- 三次运行各 25 步，表里的数都取三次的中位数，括号里是三次的范围。25 步数据含第 1 步（约 340 s 的一次性开销），不含第 25 步里的验证集评测。
- 在早一版代码上，路由专家 LoRA 让每步多约 13 s：生成 +4.6、old-policy +0.9、训练更新 +4.5、同步 +3.3 s。不含路由专家 LoRA 时是 198.8 s。

**只训练有梯度的样本（L2）**

| | L2（MI355X） |
|---|---|
| 整步，三次运行各取第 2–24 步中位数 | 118.6 s（118.0–120.0） |
| 整步，25 步全程均值 | 124.4 s（121.2–124.6） |
| 生成 / old-policy / 训练更新 / 同步 | 63.0 / 13.5 / 32.6 / 10.0 s |

- GRPO 里一组 8 条回复全对或全错时优势为 0，这些行没有梯度；这个工作量里每步约 73% 的行是这样（截断的回复都判错）。L2 里它们不进训练更新，也不算 old-policy；loss 的分母仍按整批算。
- 跳过零优势不改损失和梯度：全参实测一致到 bf16 规约顺序。LoRA 配置开了动态打包，跳过会改变剩下的行怎么打包，带来的数值差和改 `max_tokens_per_gpu` 一样大，不是跳过本身造成的。
- L2 衡量的是这项优化，L1 训练全部样本。

![步时](report/charts/fig1_step_time.png)

### 全参：16 × MI355X

| | F1（MI355X） |
|---|---|
| 整步 | **140.6 s** |
| log-prob + 训练 | 74.4 s |
| 生成 + 权重同步 | 66.2 s |
| 整步：优化器状态全部落 NVMe、生成不开 CUDA graph（早先的配置） | 420.0 s |

- 140.6 s 是一次 80 步运行第 2–79 步的中位数（去掉含验证集评测的第 40 步，共 77 步）；均值 142.5 s。各阶段中位：生成 32.4、log-prob 5.4、训练更新 69.0、权重同步 33.7 s。四段之和与整步只差 0.02 s，第 43–79 步的墙钟时间也和各步计时加评测相符（5,140 s 对 5,131 s）。第 1 步是一次性开销，不计入。
- “生成 + 权重同步”的 66.2 s 里，推理本身约 29 s，其余约 37 s 是训练和推理之间的交接：零拷贝传权重 28.6 s（两个引擎共收 2.46 TB，分 145 轮，含推理侧边收边分配权重显存）、训练参数卸回主机 2 s、唤醒 KV 并重抓 CUDA graph 3 s，以及推理引擎睡下、训练参数从主机装回约 3 s（计在生成段里）。
- F2（只训练有梯度的样本）：每步 125.8 s（同样是 80 步运行第 2–79 步的中位数，去掉第 40 步）；各阶段中位：生成 32.1、log-prob 3.2、训练更新 58.4、权重同步 31.1 s。

### 全参每步的时间花在哪里

这个工作量每步的时间几乎都花在数据搬运和软件开销上，由 GPU 算力、HBM 带宽决定的部分只占一小部分。

- **算力只占一小部分（估算）**：每 token 激活约 13.5B 参数，前向约 30 GFLOP / token；每步约 21.5 万 token，log-prob、更新前向、重算、反向合计 5 遍前向的量，约 33 PFLOP，每卡约 2 PFLOP。按 BF16 稠密峰值（下表）不到 1 s。实测的训练计算只有几十秒，其余时间都在搬数据。
- **每步要搬几 TB**：每卡约 34B 参数，优化器状态（fp32 主权重 + BF16 一二阶矩）每卡约 272 GB，显存和主机内存都放不下，要按步流到 NVMe。
- **主机内存和 CUDA graph 在 MI355X 上各值多少（单因素实测；前两项 Miles 的配方是另一种选择）**：

| 改的一项 | 实测代价 |
|---|---|
| 专家 fp32 主权重落 NVMe（不放主机内存） | 训练更新每步 +48 s（全是盘读写） |
| 生成期间训练权重卸到 NVMe（不放主机锁页内存） | 每步约 +25 s（每节点 614 GB 写出再读回 27.8–29.1 s，对主机内存的 2–3 s） |
| 生成不开 CUDA graph（Miles 开着 decode CUDA graph，这一项只用来说明它的分量） | 生成每步 +120 s |

  前两项正是主机内存大小带来的差别，合计约 73 s。这三个实验是在早先每步 204 s 的配置上做的。
- **推理约为带宽下限的 1.5 倍**：生成用 BF16 专家，每个 decode 步要从 HBM 读一遍被选中的专家权重，HBM 带宽约 8 TB/s，按带宽估算 2,048 个 decode 步的下限约 20 s（估算）。F1 纯生成约 29 s，约 14 ms / decode 步。
- **同机对 Miles**：Miles 移植到同一套 16 × MI355X 并调优后，同工作量每步 291.9 s，AtomRL 145.0 s（均为第 4–24 步中位）；分阶段差距和成因见 [Miles 对比报告](report/miles-mi355x.zh.md)。

![全参单因素](report/charts/fig4_full_single_factor.png)

### 训练效果

**LoRA 验证集准确率**（128 题 × 每题 8 个样本，回复上限 2,048，温度 1.0；单个种子）

| 训练步 | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| L1（三次中位） | 50.49 | | | | | 67.58 |
| L2（只训练有梯度的样本，三次中位） | 50.59 | | | | | 67.87 |
| 不含路由专家 LoRA、每 5 步评测的一次（早一版代码） | 49.71 | 50.39 | 53.61 | 57.32 | 61.52 | 67.77 |

- 评测用 DAPO-Math-17k 里不参与训练的 128 题。三次 L1 第 25 步是 67.29–69.04%，L2 是 66.70–68.36%；同一个底座模型在第 0 步的评测就有 49.7–52.5% 的差，单次评测的噪声约 1–2 个百分点。
- 各次运行每一步训练的是同一批题。25 步训练准确率均值，L1 三次是 0.527 / 0.519 / 0.517，L2 三次是 0.520 / 0.521 / 0.519，差 0.001 ± 0.003（按运行算标准误）。

![LoRA 验证集](report/charts/fig2_lora_validation.png)

**全参**

| | F1（MI355X） |
|---|---|
| 验证集准确率（256 题 × 4，前后同一批题） | 0.492 → 0.694 → 0.804（第 0 / 40 / 80 步） |
| 训练 reward（5 步均值） | 0.512 → 0.704（最后 10 步） |
| 训推逐 token \|Δ\| 均值 | 0.017–0.027 nats |
| 训推 KL（k1） | 0.0012–0.0020 |

- 按 Miles 自己的收敛例子（它的题目、顺序和判分），AtomRL 和移植到同一套 16 × MI355X 的 Miles 训练答对率涨幅相差不到 3 个百分点（`dsv41-flash-fullparam-milesd22-2node`；[Miles 对比报告](report/miles-mi355x.zh.md)第三节）。
- 同一配置跑两次，40 步训练准确率均值能差 0.03–0.05（各次每步训练同一批题，逐步准确率两两相关 0.93–0.98），比较训练效果要看多次运行。跳过零优势和不跳过比：前 40 步四次对四次（含早一版代码的三次），训练准确率差 −0.005 ± 0.013，第 40 步验证集差 −0.018 ± 0.022（按运行算标准误），都在运行间的波动之内。F2 的 80 步验证集 0.494 → 0.709 → 0.782。

![全参收敛](report/charts/fig3_full_convergence.png)

### LoRA 各项优化的单因素证据

在不含路由专家 LoRA 的 198.8 s 配置上每次只关一项（7 步，取第 2–6 步均值）：

| 关掉的一项 | 整步 | 生成 | old-policy | 训练更新 |
|---|---|---|---|---|
| 都不关（三次） | 198.8 s | 58.7 | 44.3 | 89.1 |
| 生成端 CUDA graph | 353.7 s（+155） | 218.8 | 44.2 | 88.6 |
| 训练端打包（改回每个微批 1 条序列） | 264.1 s（+65） | 58.5 | 68.6 | 130.3 |
| 每卡硬件队列数 4 → 8 | 267.8 s（+69） | 60.9 | 63.1 | 137.1 |

- 这几次运行的训推 k1、`ppo_kl`、PPO clip 比例都和不关时一样，这几项只影响速度。
- 稀疏注意力 Triton kernel 不能在这个配置上单独关：参考实现显存放不下（打包 10,240 token 和不嵌套分段重算都靠它省出的显存）；它自己的收益在优化过程中同一台节点前后对比是整步 −103 s。
- 硬件队列数是 ROCm 上训练和推理进程同卡共置时特有的问题：设为 8 时每卡 27–28 个硬件队列，超过调度器能同时映射的数量，训练 kernel 约 30% 的时间被挂起。

### 训推差

三个量都在回复 token 上算，r = 生成端的 log-prob − 训练端 old-policy 的 log-prob：k1 = mean(r)，k3 = mean(eʳ − r − 1)，|Δ| = mean|r|。k1 正负会抵消，k3 和 |Δ| 不会。

| | L1（MI355X） |
|---|---|
| k3 | 6.7e-3 |
| \|Δ\| 均值 | 0.0445 |
| \|Δ\| > 0.1 的 token | 约 14% |

- 训练端用 Megatron 的 BF16 实现，生成端用 ATOM 的 FP8 / FP4 kernel，训推之间不逐位一致；25 步里这几项都没有漂移，训练效果见上。
- 两端都改成批次不变以后，|Δ| 仍是 0.045；把训练端换成 ATOM 同款的 FP4 MoE、补齐线性层和滑窗 KV 的 FP8 后，前几层误差减半，最终仍在 0.043–0.045。只要还有一处算子不同，差别就会经过专家选择的翻转（深层 35–40% 的位置）放大回这一档。要做到 0，注意力、mHC、索引器、压缩器、RoPE 都得和生成端同算法实现，`kl0/` 的训推一致配置就是这样做的。

## 节点要求（全参）

每个节点除了 8 张 GPU，还要：

- 约 2.3 TB 的主机内存（同步时实测，节点共约 2.9 TB）：路由专家的 fp32 主权重锁页放在这里（每节点 1.09 TB，每卡 33.97B 参数），生成期间训练端的 BF16 参数也卸到这里（每节点 0.61 TB）。
- `OPTSTATE_DIR` 下约 1.1 TB 的本地 NVMe，放路由专家的 BF16 一二阶矩，每步整读整写一遍（每卡每个方向 135.9 GB）。网络文件系统跟不上。
- 节点之间 NCCL 用的 RDMA 网卡；权重同步只在节点内部。

刚转换或拷完检查点就起跑时，`run_dsv41.sh` 会先把它的页写回并从页缓存里清掉；节点上别的大文件留在页缓存里，也一样会拖慢第 1 步。

`site.2node.example.yaml` 是两台这样的节点的 site 文件。LoRA 的例子只要一个节点。

## 准备数据目录

所有东西都放在 site 的数据根目录下，每个节点路径相同。

1. DAPO-Math 的切分（训练集和验证集，在 `data/dsv41rl/` 下）：`bash examples/run.sh prepare dsv41-flash-fullparam-2node`，它先跑 `../DAPO/tools/prepare_data.py`，再跑 `prepare_data.py`。
2. 路由专家转成 BF16 的检查点（发布版是 MXFP4 专家），在例子镜像里用一张 GPU：`python3 tools/convert_bf16_experts.py <release> <data_root>/models/DeepSeek-V4.1-Flash-bf16experts`。
3. 打了 DeepSeek-V4 补丁的 Megatron-Core，在有 docker 的主机上：`bash ../DAPO/dsv41/megatron/build_megatron_dsv4.sh <data_root>/megatron_dsv4`。
4. LoRA 的例子直接用发布版检查点，放在 `<data_root>/models/DeepSeek-V4.1-Flash`。

## 运行

镜像是 `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`。在检出目录的根上运行，挂上检出目录里的 ATOM（生成端要用它的 DeepSeek-V4.1 改动）：

```bash
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD"          # 10 步，判定
bash atomrl/examples/run.sh dsv41-flash-fullparam-2node --site site.yaml --atom-src "$PWD" --full   # 80 步
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD"          # 7 步，第 6 步判定
bash atomrl/examples/run.sh L1 --site site.1node.yaml --atom-src "$PWD" --full   # 25 步，带验证集评测
```

不带 `--site` 时，`run.sh` 在本机跑 LoRA 例子，数据根目录取 `$DATA_ROOT`；`site.1node.example.yaml` 是经 ssh 或调度器访问的单节点的 site 文件。

`run_dsv41.sh` 是 `run.sh` 调用的启动脚本，也可以单独运行（`CONFIG=... bash run_dsv41.sh`，两机时加 `RAY_ROLE=head|worker|driver`）。它设置了测这些数时用的环境：`GPU_MAX_HW_QUEUES=4`、不录 prefill token 图、ATOM 的唤醒和同步调用 15 分钟超时。全参的例子另设 `ATOM_NATIVE_GROUP32_BF16=1`（ATOM 的 dense 层用 BF16，和 Miles 一样是 BF16 生成），单独跑 `run_dsv41.sh` 时要自己设。

镜像里 aiter 的 FlyDSL MoE 第一段还不支持路由专家 LoRA 要的 `pre_act_hook`，所以 ATOM 从 `aiter_patch/` 加载补过的版本（由 `ATOM_AITER_FLYDSL_MOE_KERNELS` 指定，例子已设好），aiter 上游支持后可删。镜像里的 aiter 早于 ROCm/aiter#7499，启动脚本还会把 `aiter_shim/` 放进 `PYTHONPATH`，补上 ATOM 的 DeepSeek-V4.1 MoE 要调用的 `tensor_model_parallel_all_reduce_add`。

skill `atomrl-dsv41-rl`（`atomrl/.claude/skills/atomrl-dsv41-rl/`）讲这些运行的显存和主机内存账、开关、正确性检查和已知故障。

## 指标

- 整步：每步的墙钟时间，含生成、old-policy、训练更新、权重同步；不含验证集评测。
- 回复 token / s / GPU：每步全部回复 token ÷ 整步时间 ÷ GPU 数（只训练有梯度的样本时，也按全部回复 token 算）。
- 验证集准确率：每步训练前在固定题集上采样评测，每题多个样本取平均。
- 训推差：k1、k3、|Δ| 的定义见上；只训练有梯度的样本、old-policy 也跳过时，只统计被训练的行。
- 熵（`actor/entropy`）：只训练有梯度的样本时也只统计被训练的行，不跳过时统计所有行，两种运行的熵不能直接比。

## 故障与对策

- **运行停在第一步的 old-policy log-prob 前向。** 在 ROCm 7.2.4 / Transformer Engine 2.15 的镜像上，DeepSeek-V4.1 训练端 MoE
  专家的 grouped GEMM 默认由 hipBLASLt 的 Stream-K kernel 执行，偶尔会在这里死锁：一个 rank 上该 kernel 的少数工作组停在 Stream-K
  的 fixup 等待里不再退出，其余 rank 在 MoE all-to-all 里等它，作业不报错地停住（单机 LoRA 69 次运行中 8 次）。因此
  `run_dsv41.sh` 默认设 `NVTE_USE_GROUPED_GEMM_TRITON=1`，grouped GEMM 改由 Transformer Engine 的 Triton kernel 执行，不再调用
  Stream-K kernel；此后 34 次运行没有停住，profile 里也不再出现这个 kernel，两个 LoRA 配置的每步耗时变化约 1%。全参配置走同一条
  GEMM 路径，默认值相同。这个设置只在 BF16 训练且关闭 `gradient_accumulation_fusion` 时生效，DeepSeek-V4.1 正是如此。

## 硬件规格（官方数据，每 GPU）

| | MI355X |
|---|---|
| HBM 容量 | 288 GB |
| HBM 带宽 | 8 TB/s |
| BF16 稠密峰值 | 2.5 PFLOPS |
| FP8 稠密峰值 | 5 PFLOPS |
| FP4 稠密峰值 | 10.1 PFLOPS（MXFP4） |
| 卡间互联 | 每节点 8 卡，7 条 Infinity Fabric 链路 × 144 GB/s |

- 出处：[AMD Instinct MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)。

## 数据来源

- LoRA 配方：[verl #8403](https://github.com/verl-project/verl/pull/8403)。
- 全参配方：Miles 的 [DeepSeek-V4.1-Flash 文档](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash)。
- MI355X：[measured/comparison_runs.csv](measured/comparison_runs.csv) 的各次运行；图的数据在 `report/data/`，每个数都标了运行标签。
