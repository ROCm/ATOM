# 训练策略搜索报告：AtomRL GRPO 在 AMD Instinct MI355X 上

> [English](strategy_report.en.md)。按训练策略搜索的方法写（智能体技能 [`atomrl/.claude/skills/atomrl-strategy-search/`](../../../.claude/skills/atomrl-strategy-search/SKILL.md)）：锁定语义，在同一软件上取基线，把每步拆成各阶段，只保留等价的候选（每个都写为什么等价、为什么更快），预测收益，用 2–4 步短跑筛选，最终配置用 10 步运行在 NeMo-RL 的正确性门槛下验证，最后出报告。配套文档：[report.zh.md](report.zh.md)（四张表）、[correctness.zh.md](correctness.zh.md)（门槛和收敛运行）、[performance_journey.zh.md](performance_journey.zh.md)（过程）。本报告是该技能报告格式的第 1–4 节；试过但没采用的在技能的 [reference.md](../../../.claude/skills/atomrl-strategy-search/reference.md)「Dead Ends」一节。

## 1. 结论

固定 NeMo-RL v0.8 的 GRPO 配方（算法、每步样本数、长度、滞后步数、数据），在 1 到 8 台机器上对 Qwen3-8B、Qwen3-30B-A3B、Qwen3-32B、Qwen3-235B-A22B 做搜索，和同配方下的起点相比，每卡吞吐 30B 提升 +7.0% 和 +13.0%，32B 提升 +67% 到 +103%，235B 在 64 卡上提升 +17%；最终配置 30B 为 2,604–3,163 tokens/s/GPU，32B 为 1,652–1,802，8B 为 5,511–6,349，235B 在 64 卡上为 156–179。所有计入的运行都过了 NeMo-RL 的正确性门槛（[correctness.zh.md](correctness.zh.md)）。

| 用例（卡数，生成精度） | 最终：tokens/s/GPU，步时（s） | 同配方下的起点 | 搜索带来的提升 |
|---|---|---|---|
| Qwen3-30B-A3B on-policy（16，BF16） | 2,720，154.3 | 2,543 | +7.0% |
| Qwen3-30B-A3B 1-step off（16，BF16） | 3,163，132.8 | 2,800 | +13.0% |
| Qwen3-30B-A3B 1-step off（16，MXFP8） | 2,893，144.9 | — | — |
| Qwen3-8B on-policy / 1-step off（8，BF16） | 5,511，156.3 / 6,349，135.7 | 5,376 / 6,252 | +2.5% / +1.6% |
| Qwen3-32B on-policy（16，BF16） | 1,673，255.1 | 1,002 | +67% |
| Qwen3-32B 1-step off（32，BF16） | 1,652，129.0 | 819 | +102% |
| Qwen3-32B on-policy（16，MXFP8） | 1,802，236.1 | 938 | +92% |
| Qwen3-32B 1-step off（32，MXFP8） | 1,664，128.0 | 819 | +103% |
| Qwen3-235B-A22B on-policy（64，BF16） | 179，249.8 | 153（分离，同样 64 卡） | +17% |
| Qwen3-235B-A22B on-policy（64，MXFP8） | 156，285.2 | — | — |
| Qwen3-235B-A22B on-policy（32，BF16 / MXFP8），参考 | 215 / 218 | 153 / 154 | +41% / +41% |

- **口径。** NeMo-RL v0.8 的 tokens/s/GPU（一步的全部 token ÷ 步时 ÷ 全部卡数），10 步运行取第 3–8 步，计入运行的平均（每行两次以上，只有 Qwen3-8B 1-step off 的 MXFP8 生成是一次）。30B 的起点是刚和 NeMo-RL 对齐时的配置，同镜像、同代码基线、同种子；32B 和 235B 的起点是第一次按 NeMo-RL 配方跑通的配置（更早的代码、200 Gb/s 网络），所以它们的提升里包含了搜索中改的代码。8B 的起点是 2026 年 11 月 30 日的运行（各两次）；235B 在 64 卡上分离的起点是三次里过门槛的那一次，在 32 卡上的两个起点是 6 步运行的第 3–6 步。30B 的起点运行是 [measured/runs.csv](../measured/runs.csv) 里的 `b1-aligned` 和 `b2-aligned`，其余起点运行都在 [measured/start_runs.csv](../measured/start_runs.csv) 里，带提交号；其中 `Q235-ON-SEP-MX` 的起点（154）没过门槛。8B 没有找到更快的等价配置，提升来自第 2 节的两项设置。
- **布局。** 配方固定的是每步的工作量；每行的并行布局和训推分卡是搜出来的（第 2 节）。
- **正确性。** 算法、每步样本数、长度、滞后步数和数值格式都没变。过门槛的 8B / 30B / 32B 运行门槛中位数在 1.013–1.074；权重相同时参考前向和训练前向第 1 步的参考 KL 是 −2.4e-9。B 级 kernel 改动单独标出。FP8 训练（表 2）和 Qwen3-8B 的 MXFP8 生成 on-policy 没有运行通过门槛，数字照列并标 †（没过门槛），只作性能参考。用训练用的学习率跑 200 步，表里的 Qwen3-8B、Qwen3-30B-A3B 配置 MATH-500 准确率提升 +0.052 到 +0.065，各生成精度一致。

## 2. 用了什么方法

| 方法 | 级别 | 改了什么 | 为什么等价 | 为什么更快 | 用在哪些行 | 实测 |
|---|---|---|---|---|---|---|
| MoE 算子融合 | A | `moe_permute_fusion`（NeMo-RL 也默认开） | 重排是精确的 gather / scatter，一个 kernel 做同样的运算 | 30B MoE 训练计算利用率只有约 5%，大量时间花在小算子的启动和显存往返上 | 30B | 训练端快 9%（单机：训练 102.4 → 92.9 s） |
| 按关键路径分配训练和生成的卡 | A | 30B 1-step off：12 张训练 + 4 张生成（`B2-12P4`、`F2-12P4`） | 只改分卡，样本、算法、滞后步数不变 | 每步 = max(生成, 训练端) + 同步；原来训练端是瓶颈（147.5 s 对 89 s），受权重读取限制的生成在更少副本上照样高效 | 30B 1-step off | 只做分卡 +7.4%，加算子融合 +12.8% |
| 冻结的 router 不算权重梯度 | A | router 冻结时就开 | 本来就被 autograd 丢掉；loss、梯度、更新逐位相同（单测） | 对 token 维归约的 fp64 GEMM 只有 4.6 TFLOP/s，占 fp64 router 多出耗时的 73% | 30B | 训练 −3.2% |
| 按实测负载摆放专家 | A | `moe_expert_placement: <counts.json>` | 路由、每个专家的 token、求和顺序都不变；随机摆放下逐位相同（GPU 测试） | 8 个 rank 里最重的从平均的 1.55 倍降到 1.26 倍，所有 all-to-all 和分组 GEMM 都在等它 | 30B | 单机：训练 −7.7%、参考 −10%；两机 +3.0% 到 +5.3% |
| logprob 前向按训练的行顺序；top-k 排序 | A | 内置；`moe_router_sorted_topk: true` | 一行的 logprob 和在哪个 worker 上算无关；像训练前向一样排序 | 分片按长度均衡 | 30B、8B | 30B 参考前向 19.7 → 16.7 s（+2.1%）；前向逐位一致 |
| 32B 训练改成 TP1 × DP16 | A | TP1；64 层里重计算 16 层；参考权重放主机内存 | 只改并行布局和显存放在哪 | TP2 / TP4 下集合通信占参考前向和训练的 35–51%（每对卡之间只有一条链路） | 32B | 短跑：on-policy +35%，1-step off +55% |
| 32B on-policy 生成改用 TP1 × 16 | A | `policy.generation.atom_cfg.tensor_parallel_size=1` | 只改生成的并行方式 | TP2 下每层两次 all-reduce 挤一条链路 | 32B on-policy | 生成 136 → 122 s，+5.6% |
| 权重同步和驱动清零重叠 | A | 设备放得下就唤醒，KV cache 等清零完 | 每次分配都落在已空闲的显存 | 原来要等约 164 GiB 清零 5.1 s | 共置的行 | 32B 同步 11.3 → 7.5 s，+1.7% |
| 权重导出只给发送端拼完整模型 | A | 235B 的 PP 导出 | 导出的张量逐字节相同（8 卡测试） | 原来每个 rank 都收一份完整模型，抢网卡 | 235B | 同步 197 → 50 s（200 Gb/s），每步 −23% |
| 每台用上 8 张 400 Gb/s 网卡 | A | 站点文件里配上全部网卡 | 只换网络 | 32B 一次梯度 reduce-scatter + all-gather 8.1 → 2.1 s | 32B、235B | 32B +2.4% / +6.1%；235B 同步 50 → 21 s |
| 8B on-policy 加大 KV cache | A | `gpu_memory_utilization=0.68`，先清掉钉住显存的 RoPE 表缓存 | 只改 KV cache 预留多少 | 0.60 时生成会抢占、重算前缀 | 8B on-policy | 同节点 +1.6%；最终表 +2.5% |
| 训推分离的行关掉 `expandable_segments` | A | `PYTORCH_ALLOC_CONF=` | 只改分配器的工作方式 | 训练端释放的显存回到空闲池，同步和训练都短一点 | 1-step off 各行 | 8B、30B +1.9% |
| 235B 在 64 卡上共置，重写共置的权重接收 | A | `Q235-ON8`，生成用 TP4 | 只改布局和同步实现；每张卡收到的字节不变（测试） | 8 个副本各 64 条比 2 个副本各 256 条解码快；每个 4 GiB 桶在卡间接力，87 ms 而不是 492 ms | 235B BF16 | 生成引擎端同步 130 → 31–36 s；153 → 179（+17%，生成 TP4） |
| 生成副本并行启动 | A | `ATOMRL_ATOM_PARALLEL_LAUNCH=1` | 只改启动顺序 | 原来逐个启动 | 全部 | 8B 启动 330 → 60 s；每步时间不变 |
| 分组 FP8 量化 | A | `ATOMRL_TE_GROUPED_FP8_QUANT=1` | 结果和 TransformerEngine 的逐字节相同（GPU 测试） | 三次启动量化一次分组 GEMM 的所有专家的输入，原来每个分到 token 的专家五次 | 30B 的 FP8 训练（表 2，不计入） | 32 个专家、65,536 行：0.80–0.94 → 0.32 ms；这两行用的是较早的两次启动版本（见 4.2） |
| Triton RMSNorm 反向 | B | 32B 各行 | 同一公式，归约顺序不同 | hidden 5120 没调过的反向要 0.88 ms，Triton 0.05 ms | 32B | 训练每步 −6.1 s（+2.3% / +4.9%）；门槛不变（1.016） |
| 调优的 MXFP8 GEMM 表 | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE` | 同一个 GEMM 换分块配置 | 默认分块对 32B 的 MLP 形状很慢 | 32B MXFP8 | 生成 155.4 → 98.0 s（+22%） |
| 调优的按块 FP8 GEMM 表 | B | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE` | 同一个 GEMM 换分块；表里 60 个 kernel 误差比例都是 0 | 镜像里没有这些形状的表 | 8B / 32B FP8 生成 | 32B +4.3%，8B +1.3% |

- **哪些行用不上。** 算子融合和专家摆放只对 MoE。TP1 只用在 32B，靠重计算和主机内存放得下。235B 共置要 64 卡：32 卡放不下（训练每卡约 118 GB，再加生成权重约 59 GB）。235B 共置生成用 TP8 比 TP4 快约 8%，但有一个数值问题，没有使用。
- **NeMo-RL 自己的默认设置**，照用、不算优化：BF16 梯度归约、RoPE 和 SwiGLU 融合、DDP 梯度规约重叠并分 4000 万元素的桶。

## 3. 结果明细（完整验证）

每行是计入运行第 3–8 步的平均：计入的是过门槛的运行；一行没有运行通过门槛时，照列全部运行的平均并标 †（没过门槛）。各阶段耗时取同样那几次运行的平均；1-step off 的行里生成和训练端重叠，各阶段加起来不等于步时。“计入的运行”一列是过门槛的次数。

| 表（训练 / 生成） | 用例 | 卡数 | 计入的运行 | tok/s/GPU | 步时（s） | 生成 | old logprob | 参考前向 | 训练 | 权重同步 | 计入运行的门槛中位数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,720 | 154.3 | 71.3 | — | 17.9 | 58.0 | 6.9 | 1.022 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 | 3,163 | 132.8 | 128.1 | — | 26.2 | 88.0 | 4.0 | 1.022 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 | 5,511 | 156.3 | 83.9 | — | 15.3 | 50.8 | 6.0 | 1.013 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 | 6,349 | 135.7 | 133.8 | — | 29.2 | 98.8 | 0.5 | 1.013 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 | 1,673 | 255.1 | 122.0 | — | 31.3 | 94.6 | 7.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 | 1,652 | 129.0 | 122.7 | — | 31.3 | 94.7 | 2.1 | 1.016 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy（参考） | 32 | 2 | 215 | 415.7 | 208.6 | — | 34.6 | 151.8 | 20.6 | 1.060–1.061 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 | 179 | 249.8 | 157.0 | — | 11.7 | 41.3 | 39.7 | 1.065–1.066 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | 0 | 2,492† | 168.3 | 61.3 | 18.8 | 18.5 | 61.9 | 7.5 | 1.077–1.188 |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 0 | 2,711† | 154.7 | 115.6 | 28.2 | 27.5 | 93.8 | 4.9 | 1.147–3.106 |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | 0 | 6,115† | 140.6 | 81.4 | — | 12.4 | 40.6 | 5.9 | 6.919–58.027 |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | 0 | 6,205† | 138.9 | 137.1 | — | 23.3 | 78.6 | 0.6 | 2.855–144.494 |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | 0 | 1,649† | 258.6 | 148.4 | — | 23.7 | 79.5 | 6.9 | 1.135–1.190 |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | 0 | 1,747† | 122.1 | 119.3 | — | 23.8 | 80.1 | 2.4 | 1.096–1.303 |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | | | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,566 | 163.4 | 61.1 | 18.1 | 17.8 | 58.5 | 7.7 | 1.037–1.042 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 2,889 | 145.1 | 114.1 | 26.4 | 26.1 | 87.7 | 4.8 | 1.033–1.035 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 | 5,583 | 153.9 | 81.7 | — | 15.3 | 50.7 | 6.0 | 1.034–1.074 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 | 6,205 | 138.8 | 137.0 | — | 29.2 | 98.9 | 0.6 | 1.033–1.071 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 | 1,692 | 252.2 | 119.2 | — | 31.2 | 94.4 | 7.2 | 1.039–1.043 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 | 1,659 | 128.6 | 119.3 | — | 31.3 | 94.7 | 2.4 | 1.038–1.039 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | | | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 2,604 | 161.2 | 59.1 | 17.8 | 17.5 | 58.2 | 8.3 | 1.034–1.035 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 2,893 | 144.9 | 109.5 | 26.3 | 26.0 | 87.2 | 5.3 | 1.034–1.038 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | 0 | 5,458† | 157.5 | 84.7 | — | 15.4 | 51.1 | 6.1 | 1.124–12.289 |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 | 6,249 | 137.7 | 136.0 | — | 29.1 | 98.6 | 0.6 | 1.052 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 | 1,802 | 236.1 | 103.2 | — | 31.1 | 94.1 | 7.5 | 1.043–1.050 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 | 1,664 | 128.0 | 108.4 | — | 31.3 | 94.3 | 2.2 | 1.038–1.070 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy（参考） | 32 | 2 | 218 | 409.0 | 201.2 | — | 34.5 | 151.2 | 22.1 | 1.079–1.080 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 | 156 | 285.2 | 198.1 | — | 14.1 | 49.8 | 23.2 | 1.080–1.086 |

## 4. 怎么复现

### 4.1 环境

| 项 | 值 |
|---|---|
| 硬件 | AMD Instinct MI355X，每台 8 卡，1–8 台 |
| 网络 | Qwen3-30B-A3B 各行每台一张 200 Gb/s 网卡；Qwen3-32B 和 Qwen3-235B-A22B 各行每台 8 张 400 Gb/s RoCE v2 网卡（轨道式：只有同号卡的网卡互通）；Qwen3-8B 单机 |
| 镜像 | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125`（`4ede265ad0f1`），只配测量用的提交。本仓库现在的 ATOM 在它上面起不来：用本仓库的代码跑这些命令，要用本地构建的镜像，并加 `--image release=atomrl:release`（[README「运行」一节](../README_cn.md#运行)） |
| 代码 | [report.zh.md](report.zh.md) 3.3 节的提交，用 `--atom-src ..` 挂进去。下面的命令按本仓库里的条目写；测量用的提交里有三个条目不同，命令还要加：`Q32-ON`：`--override policy.generation.atom_cfg.tensor_parallel_size=1`；`Q235-ON8`：`--override policy.generation.atom_cfg.tensor_parallel_size=4 --override policy.generation.atom_cfg.gpu_memory_utilization=0.80 --env NCCL_CROSS_NIC=0`；`Q235-ON-SEP8-MX`：`--env NCCL_CROSS_NIC=0` |
| 模型和数据 | `bash examples/run.sh prepare <别名> --site site.yaml`：固定版本的 Qwen3 模型；OpenMathInstruct-2，按 NeMo-RL 的切分和思维链 prompt |
| 站点文件 | 照 `atomrl/examples/site.example.yaml` 写，多机的行要有 `rdma` 一节 |

### 4.2 命令

在 `atomrl/` 下运行。每行还要加 `--env ATOMRL_ATOM_PARALLEL_LAUNCH=1` 和 `--env AITER_JIT_DIR=<预编译在节点盘上的 kernel>`。Qwen3-30B-A3B 各行要一个专家负载文件：先把这一行跑 1–2 步，加 `--override policy.training.megatron_cfg.moe_expert_load_dump=<counts.json>`。一行要 30–55 分钟；Qwen3-235B-A22B 的行更久，32 卡的要 70 分钟以上。

表 4 里 Qwen3-30B-A3B 和 Qwen3-8B 的命令是用覆盖参数把 FP8 条目 `F1`、`F2-12P4`、`F4`、`F3` 换成 MXFP8。只有换到缓存键不同的条目时，`run.sh` 才会清 ATOM 的编译缓存，所以 MXFP8 会用到为 FP8 编译的图，在预热时失败。跑这四条之前，以及之后再跑 FP8 的行之前，先在每台主机的例子容器里执行 `rm -rf /tmp/aiter_configs /tmp/atom_torch_compile_cache /tmp/torchinductor_root`。

表 2 里 Qwen3-30B-A3B 的两行（2,492 和 2,711 tokens/s/GPU）是用 `ATOMRL_TE_GROUPED_FP8_QUANT=1` 打开的量化的较早版本测的。那一版用两次启动，本仓库里的用三次。对有限值，两版写出的字节都和 TransformerEngine 相同；无穷和 NaN 也相同的只有现在这版。

表 2、表 3 里 Qwen3-8B 和 Qwen3-32B 用 FP8 生成的八条命令，让 AITER 用 `qwen3_dense_fp8block_tuned_gemm.csv`。AITER 这个 GEMM 的模块里只有编译时那张表用到的 kernel，遇到别的就报 `is not present in the compiled registry` 停下。给这几行单独一个不含该模块的 `AITER_JIT_DIR`，第一次运行会按这张表编译它，约 75 s。在每台主机的例子容器里执行：

```bash
cp -a "$PREBUILT" "$TABLE_JIT"   # $PREBUILT：预编译在节点盘上的 kernel
rm -r "$TABLE_JIT"/module_gemm_a8w8_blockscale_bpreshuffle.so "$TABLE_JIT"/build/module_gemm_a8w8_blockscale_bpreshuffle
```

| 表（训练 / 生成） | 用例 | 卡数 | 命令（在 `atomrl/` 下） |
|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh B1 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh B2-12P4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | `bash examples/run.sh B4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh B3 --site site.yaml --atom-src .. --steps 10 --no-check --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON --site site.yaml --atom-src .. --steps 10` |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy（参考） | 32 | `bash examples/run.sh Q235-ON-SEP --site site.yaml --atom-src .. --steps 10` |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON8 --site site.yaml --atom-src .. --steps 10` |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --override policy.generation.atom_cfg.gpu_memory_utilization=0.52 --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.moe_expert_probs_dtype=fp32 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env ATOMRL_TE_GROUPED_FP8_QUANT=1` |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --override policy.generation.atom_cfg.gpu_memory_utilization=0.60 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --override quantization.training.fp8=e4m3 --override quantization.training.fp8_recipe=tensorwise --override quantization.training.num_first_layers_in_bf16=1 --override quantization.training.num_last_layers_in_bf16=1 --override policy.training.megatron_cfg.recompute_num_layers=64 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true` |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.gpu_memory_utilization=0.68 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-F8 --site site.yaml --atom-src .. --steps 10 --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-F8 --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF= --env AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE=/opt/atomrl/ATOM/atomrl/examples/GRPOPerf/aiter/qwen3_dense_fp8block_tuned_gemm.csv` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | `bash examples/run.sh F1 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8` |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | `bash examples/run.sh F2-12P4 --site site.yaml --atom-src .. --steps 10 --override policy.training.megatron_cfg.moe_expert_placement=<counts.json> --override policy.training.megatron_cfg.moe_router_sorted_topk=true --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | `bash examples/run.sh F4 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --override policy.generation.atom_cfg.gpu_memory_utilization=0.68` |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | `bash examples/run.sh F3 --site site.yaml --atom-src .. --steps 10 --no-check --override policy.generation.atom_cfg.online_quant_config.global_quant_config=mxfp8 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | `bash examples/run.sh Q32-ON-MX --site site.yaml --atom-src .. --steps 10` |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | `bash examples/run.sh Q32-OFF-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy（参考） | 32 | `bash examples/run.sh Q235-ON-SEP-MX --site site.yaml --atom-src .. --steps 10` |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | `bash examples/run.sh Q235-ON-SEP8-MX --site site.yaml --atom-src .. --steps 10 --env PYTORCH_ALLOC_CONF= --env PYTORCH_CUDA_ALLOC_CONF=` |

### 4.3 怎么判定

`python3 examples/GRPOPerf/metrics.py <训练日志> --gpus <卡数>` 算出第 3–8 步的 tokens/s/GPU 和 NeMo-RL 的门槛（`token_mult_prob_error` 中位数和最后一步都小于 1.1）。每行应在第 3 节数字的约 ±2% 以内（同一行计入的各次运行最多差 1.75%）。门槛因为单 token 离群没过的，补跑。第 3–8 步里现场编译过 kernel 的运行（日志里有 `start build [module_`）不算：先预编译再重跑。

### 4.4 复现时的坑

- aiter 的 kernel 要预编译到节点盘（`AITER_JIT_DIR`）；冷启动现场编译会让一步多 35–40 s。
- 8 台要设 `NCCL_CROSS_NIC=0`，本仓库里 8 台的条目已经设好。轨道式网络上，每个数据并行组在每台上的卡数必须相同；不对称分卡会报 `status=12`。
- 400 Gb/s 网卡在容器里要挂宿主机配套版本的 `libionic` 才能用。
- 训推分离的行：`PYTORCH_ALLOC_CONF=` 和 `PYTORCH_CUDA_ALLOC_CONF=`（关掉 `expandable_segments`）；共置的行也把 `PYTORCH_CUDA_ALLOC_CONF` 设空。
- 每种布局 / 量化各用一个编译缓存目录；改了调优的 block-FP8 GEMM 表，要重编 aiter 的 GEMM 模块（见 4.2）；MXFP8 那张不用。
- 测试框架复用容器时要核对挂载：有一次本该走 400 Gb/s 的运行实际走了 200 Gb/s。
- 235B 共置：生成用 TP4；KV cache 按空闲显存最少的那张卡定。
