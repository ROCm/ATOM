# GRPO 后训练吞吐：AtomRL（AMD Instinct MI355X）对 NVIDIA NeMo-RL v0.8（GB200）

> [English](report.en.md)。AtomRL 的数字来自最终测量；NeMo-RL 的数字是它公布的 v0.8 GB200 数字。比值和差值按文中写明的方法算出。

## 1. 结论

AtomRL（Megatron-LM 训练、ATOM 生成）在 AMD Instinct MI355X 上跑 NVIDIA NeMo-RL v0.8 的 GRPO 性能用例，配方相同（每步样本数、长度上限、算法、数据），并用 NeMo-RL 自己的吞吐口径和正确性门槛计量。NeMo-RL 公布了 Qwen3-30B-A3B、Qwen3-32B、Qwen3-235B-A22B 的 GB200 数字；另报 Qwen3-8B。和 NeMo-RL 公布的 GB200 数字按每卡比：

| 用例（卡数） | 生成精度 | AtomRL MI355X tokens/s/GPU | NeMo-RL GB200 tokens/s/GPU | 比值 | 怎么理解 |
|---|---|---|---|---|---|
| Qwen3-30B-A3B on-policy（16） | BF16 | 2,720 | 2,656 | 1.02 倍 | 持平 |
| Qwen3-30B-A3B 1-step off（16） | BF16 | 3,163 | 2,031 | 1.56 倍 | 主要来自训推分卡（分析） |
| Qwen3-30B-A3B 1-step off（16） | MXFP8 | 2,893 | 1,819 | 1.59 倍 | 主要来自训推分卡（分析） |
| Qwen3-32B on-policy（16） | BF16 | 1,673 | 1,589 | 1.05 倍 | 含 B 级 kernel 改动 |
| Qwen3-32B 1-step off（32） | BF16 | 1,652 | 1,528 | 1.08 倍 | 含 B 级 kernel 改动 |
| Qwen3-32B on-policy（16） | MXFP8 | 1,802 | 1,677 | 1.07 倍 | 含 B 级改动（调优的 MXFP8 GEMM 表） |
| Qwen3-32B 1-step off（32） | MXFP8 | 1,664 | 1,506 | 1.10 倍 | 含 B 级 kernel 改动 |
| Qwen3-235B-A22B on-policy（64） | MXFP8 | 156 | 122 | 1.28 倍 | 训推分离 |
| Qwen3-235B-A22B on-policy（64） | BF16 | 179 | 141 | 1.27 倍 | 训推共置，生成用张量并行 4 |

- **30B 和 32B（7 行）**：32B 各行 1.05–1.10 倍，用了 B 级 kernel 改动（目标函数不变、数值路径不同，见 3.4 节）。30B on-policy 的 1.02 倍按持平看待（同一行各次运行最多差 1.75%）。
- **30B 1-step off（1.56 / 1.59 倍）**：NeMo-RL 公布的 1-step off 比它自己的 on-policy 低 23.5%（2,031 对 2,656），AtomRL 的 1-step off 比 on-policy 高 16.3%（3,163 对 2,720），差别主要来自 16 张卡在训练和生成之间的分法（分析，不是对 NeMo-RL 的测量）。和 NeMo-RL 30B 最快的数（2,656，BF16 on-policy）比，1-step off 两行是 1.19 倍（BF16）和 1.09 倍（MXFP8）。
- **235B 在 NeMo-RL 同样的 64 卡上**：BF16 生成 1.27 倍（训推共置，生成用张量并行 4），MXFP8 生成 1.28 倍（训推分离）。张量并行 8 快约 8%，但有一个数值问题，没有使用（见第 5 节）。
- **正确性**：表里每个数背后的运行都过了 NeMo-RL 自己的正确性门槛。NeMo-RL 自带的 Llama-3.1-8B-Instruct 例子在 AtomRL 上前 300 步的验证曲线和 NeMo-RL 公开的一致；表里的 Qwen3-8B、Qwen3-30B-A3B 配置用训练用的学习率跑 200 步，MATH-500 准确率提升 +0.052 到 +0.065，各生成精度一致（[correctness.zh.md](correctness.zh.md)）。
- **没有 NeMo-RL 数字可比的**：四张表里的 Qwen3-8B、MXFP8 生成的 Qwen3-30B-A3B on-policy 和表 3，只作为实测数据报告。标 † 的格子没过门槛、只作性能参考：表 2（FP8 训练）和表 4 的 Qwen3-8B on-policy。表 2 和表 3 的 235B 写 n/a（生成数值不可信）。原因见第 4 节。

![每卡 tokens/s 对 NeMo-RL](charts/fig1_tok_per_gpu_vs_nv.png)

## 2. 比的是什么

**配方**。每一行用 NeMo-RL 对应用例的配方：

| 模型 | 类型 | 每步样本数（生成和训练的批） | 最大序列长度 | 卡数 |
|---|---|---|---|---|
| Qwen3-8B | 稠密 | 2,048 | 4,096 | 8 |
| Qwen3-32B | 稠密 | 2,048 | 4,096 | on-policy 16，1-step off 32 |
| Qwen3-30B-A3B | MoE | 2,048 | 4,096 | 16 |
| Qwen3-235B-A22B | MoE | 512 | 8,192 | 64（NeMo-RL 的卡数）；32 卡一行作参考 |

数据和 prompt 用 NeMo-RL 的：OpenMathInstruct-2 加 NeMo-RL 的思维链 prompt。算法按 NeMo-RL 的 GRPO 配方：KL 惩罚和每步一次参考模型前向、留一法优势、Math-Verify 奖励、prompt 不截断、MoE 的 router 冻结并用 fp64 计算，`force_on_policy_ratio` 和重要性采样修正按各配方设置。“on-policy”用当前权重生成；“1-step off”允许生成比训练提前一步。配方定不了的是采样出来的回复长度：9 个可比行里，AtomRL 的平均生成长度比 NeMo-RL 公布的短 0.9–3.7%（表 1、表 4 的平均生成长度两列）；吞吐按每个 token 计。

**AtomRL 这边**。AtomRL 跑在 AMD Instinct MI355X 上，每台 8 卡，1–8 台。Qwen3-30B-A3B 各行每台用一张 200 Gb/s 网卡；Qwen3-32B 和 Qwen3-235B-A22B 各行每台用 8 张 400 Gb/s 网卡；Qwen3-8B 单机。

**NeMo-RL 那边**。NeMo-RL v0.8.0 公布的 GB200 性能数字（[NeMo-RL performance summary](https://docs.nvidia.com/nemo/rl/latest/about/performance-summary.html)）。数字照公布值用，没有重跑或调优。那里的“GPU”指一颗 Blackwell GPU（它的 GB200 配方每台 4 卡）；这里指一张 MI355X。

## 3. 方法和口径

### 3.1 吞吐

tokens/s/GPU 用 NeMo-RL v0.8 的定义：一步的全部 token（prompt 加回复）除以每步时间、再除以这次运行的全部卡数（含生成卡）。和 NeMo-RL 的性能表一样，每次运行 10 步，一行的数取计入的各次运行第 3–8 步的平均。

### 3.2 正确性门槛

NeMo-RL 的门槛看 `token_mult_prob_error`：所有回复 token 上 exp(|log p_训练 − log p_生成|) 的平均，1.0 就是训练端和生成端完全一致。一次运行 10 步的中位数和最后一步都小于 1.1 才算过。表里只计过门槛的运行。一行没有运行通过门槛时，照列全部运行的平均，并标 †（没过门槛），只作性能参考：表 2（FP8 训练）各行和表 4 的 Qwen3-8B on-policy。

门槛只看中位数和第 10 步，所以过了门槛的运行里也可能有单步远超 1.1：一步几百万个 token 里，只要有一个 token 在训练端和生成端概率差得很远就够了（Qwen3-30B-A3B BF16 on-policy 的一次运行有 609.3）。门槛检查的是训练端和生成端对 token 概率是否一致；训练在学，由更长的运行另外说明。指标、门槛、每次运行的门槛值和收敛的细节见 [correctness.zh.md](correctness.zh.md)。

### 3.3 代码和配置

除 Qwen3-235B-A22B 以外的各行都来自同一个冻结的代码版本。64 卡 235B 的分离布局各行用同一份代码加各自的配置；64 卡共置那行（表 1）另外改了共置权重同步的接收方式。32 卡的 235B 各行是更早的测量，作参考保留。

每行的配置（并行布局、多少卡训练多少卡生成、专家摆放、融合算子）由自动策略搜索得到（[strategy_report.zh.md](strategy_report.zh.md)）。NeMo-RL 的布局用它公布的配方；235B 在 64 张 GB200 上是生成 TP4 × PP2、训练 TP2 × CP2 × EP16 × PP4。AtomRL 的 235B（专家并行是在数据并行组内部划分的，所以各因子乘起来不等于卡数）：

- 共置（表 1）：64 卡都训练（Megatron PP4 × EP8 × DP16，优化器在 GPU 上），也都生成（ATOM TP4 × 16），权重在节点内走 GPU IPC 同步；
- 分离（表 2–4）：48 卡训练（PP6 × EP8，优化器在 GPU 上），16 卡生成（ATOM TP8 × 2），权重走 RDMA 同步。

代码在 [ROCm/ATOM PR #3937](https://github.com/ROCm/ATOM/pull/3937) 公开，用例在 `atomrl/examples/GRPOPerf/` 里可以直接运行。

### 3.4 哪些改动计入

只算等价优化：算法、每步工作量和数值格式（BF16、FP8、MXFP8）都保持 NeMo-RL 配方的样子，只改系统配置。改动分级：

- **A 级，数学上等价**：并行布局、训推分卡、专家摆放、融合算子、权重同步的实现。
- **B 级，数值路径变了、目标函数不变（单独标出）**：所有 Qwen3-32B 行的 Triton RMSNorm 反向；FP8 生成（Qwen3-8B 和 Qwen3-32B，128 × 128 按块缩放）和 MXFP8 生成（Qwen3-32B）用的调优 GEMM 配置表。用门槛和训推一致性检查过。
- **C 级，改变训练数值**：FP8 训练（表 2，标 †，没过门槛）。

## 4. 结果：四张表

吞吐单位 tokens/s/GPU，步时单位秒，10 步运行的第 3–8 步。“平均生成长度”是每条样本平均生成的 token 数（NeMo-RL 表里的 G-Average Seq len）；表 1、表 4 同时列出 NeMo-RL 的公布值。“运行”一列是计入的（过门槛的）运行次数；† = 没过门槛（见 3.2 节）。比值 = AtomRL / NeMo-RL 的 tokens/s/GPU。（B）标出含 B 级 kernel 改动的行。

### 4.1 表 1：BF16 训练，BF16 生成

| 模型 | 策略 | 卡数 | AtomRL 平均生成长度 | AtomRL tok/s/GPU | AtomRL 步时（s） | NeMo-RL 平均生成长度 | NeMo-RL tok/s/GPU | NeMo-RL 步时（s） | 比值 | 运行 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,164 | 2,720 | 154.3 | 3,201 | 2,656 | 159 | 1.02（持平） | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,167 | 3,163 | 132.8 | 3,200 | 2,031 | 208 | 1.56（a） | 2 |
| Qwen3-8B | on-policy | 8 | 3,250 | 5,511 | 156.3 | — | — | — | | 2 |
| Qwen3-8B | 1-step off | 8 | 3,248 | 6,349 | 135.7 | — | — | — | | 2 |
| Qwen3-32B（B） | on-policy | 16 | 3,221 | 1,673 | 255.1 | 3,257 | 1,589 | 271 | 1.05 | 2 |
| Qwen3-32B（B） | 1-step off | 32 | 3,217 | 1,652 | 129.0 | 3,261 | 1,528 | 141 | 1.08 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,498 | 179 | 249.8 | 5,702 | 141 | 333 | 1.27（c） | 2 |

（a）主要来自训推分卡（分析）；和 NeMo-RL 30B 最快的数（2,656）比是 1.19 倍。（c）共置布局，生成用张量并行 4（ATOM TP4 × 16）。张量并行 8 快约 8%，但有一个数值问题，没有使用。参考、不参与比较：Qwen3-235B-A22B 32 卡分离，215 tokens/s/GPU、415.7 s，更早的测量。

### 4.2 表 2：FP8 训练，FP8 生成

| 模型 | 策略 | 卡数 | AtomRL 平均生成长度 | AtomRL tok/s/GPU | AtomRL 步时（s） |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,162 | 2,492† | 168.3 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,164 | 2,711† | 154.7 |
| Qwen3-8B（B） | on-policy | 8 | 3,246 | 6,115† | 140.6 |
| Qwen3-8B（B） | 1-step off | 8 | 3,250 | 6,205† | 138.9 |
| Qwen3-32B（B） | on-policy | 16 | 3,218 | 1,649† | 258.6 |
| Qwen3-32B（B） | 1-step off | 32 | 3,217 | 1,747† | 122.1 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a |

FP8 训练：E4M3 按张量缩放，首尾各一层 transformer 留 BF16；生成用表 3 的 FP8。† 没过门槛：FP8 训练改变训练数值，各行都没有运行通过 NeMo-RL 的正确性门槛；数字是每行全部 2 次运行的平均，只作性能参考。NeMo-RL 这张表也没有数字。

### 4.3 表 3：BF16 训练，FP8 生成

| 模型 | 策略 | 卡数 | AtomRL 平均生成长度 | AtomRL tok/s/GPU | AtomRL 步时（s） | 运行 |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,161 | 2,566 | 163.4 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,889 | 145.1 | 2 |
| Qwen3-8B（B） | on-policy | 8 | 3,243 | 5,583 | 153.9 | 2 |
| Qwen3-8B（B） | 1-step off | 8 | 3,248 | 6,205 | 138.8 | 3 |
| Qwen3-32B（B） | on-policy | 16 | 3,220 | 1,692 | 252.2 | 2 |
| Qwen3-32B（B） | 1-step off | 32 | 3,220 | 1,659 | 128.6 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a | |

FP8 生成是 ATOM 的在线量化：Qwen3-30B-A3B 激活按 token、权重按通道缩放，Qwen3-8B 和 Qwen3-32B 按 128 × 128 的块（用调优过的 GEMM 表，B 级）；attention、`lm_head` 和 MoE router 留 BF16。NeMo-RL 在 GB200 上公布的 FP8 生成数字用的是 MXFP8（表 4），这张表它没有数字。

**表 2、表 3 的 235B 为什么写 n/a**。生成用张量并行 8 时，Qwen3-235B-A22B 激活按 token、权重按通道的 FP8 生成数值不可信：门槛值在一些步上不是有限数，平均生成长度在表 3 涨到 6,795（同样分离布局的 MXFP8 生成是 5,485），表 2 的两次运行是 5,507 和 6,565，已经不是同一工作量。用张量并行 4 重测 64 卡待确认。NeMo-RL 也没有这两格。

### 4.4 表 4：BF16 训练，MXFP8 生成

| 模型 | 策略 | 卡数 | AtomRL 平均生成长度 | AtomRL tok/s/GPU | AtomRL 步时（s） | NeMo-RL 平均生成长度 | NeMo-RL tok/s/GPU | NeMo-RL 步时（s） | 比值 | 运行 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,166 | 2,604 | 161.2 | — | — | — | | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,893 | 144.9 | 3,197 | 1,819 | 232 | 1.59（a） | 2 |
| Qwen3-8B | on-policy | 8 | 3,244 | 5,458† | 157.5 | — | — | — | | 0 |
| Qwen3-8B | 1-step off | 8 | 3,244 | 6,249 | 137.7 | — | — | — | | 1 |
| Qwen3-32B（B） | on-policy | 16 | 3,209 | 1,802 | 236.1 | 3,239 | 1,677 | 255 | 1.07（f） | 3 |
| Qwen3-32B（B） | 1-step off | 32 | 3,214 | 1,664 | 128.0 | 3,244 | 1,506 | 142 | 1.10 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,485 | 156 | 285.2 | 5,695 | 122 | 393 | 1.28（d） | 2 |

MXFP8 生成和 NeMo-RL 的 MXFP8 配方一样，attention、`lm_head` 和 MoE router 留 BF16；Qwen3-32B 1-step off 另留前 3 层和后 12 层，Qwen3-235B-A22B 另留前 3 层和后 18 层。† 没过门槛：Qwen3-8B on-policy 的 4 次运行都没有通过门槛（个别 token 离群，来自 MXFP8 的 W8A8 数值本身）；数字是 4 次运行的平均，只作性能参考。（a）主要来自训推分卡（分析）；和 NeMo-RL 30B 最快的数（2,656）比是 1.09 倍。（f）含 B 级改动（调优的 MXFP8 GEMM 表）。（d）分离布局（48 + 16 卡）。参考、不参与比较：Qwen3-235B-A22B 32 卡，218 tokens/s/GPU、409.0 s，更早的测量。

表 2–4 的 Qwen3-30B-A3B 各行比 BF16 生成慢，一部分是因为它们按 NeMo-RL 的 30B MXFP8 生成配方设置：这些配方没有打开 `force_on_policy_ratio`（用默认的关），所以单独算一遍 old log-prob 前向；而它的 30B BF16 配方打开了这一项，old log-prob 直接取自训练前向。NeMo-RL 没有 30B 按块或按通道 FP8 生成的配方，AtomRL 的 FP8 生成行沿用 MXFP8 配方的设置。NeMo-RL 自己的数也是同一方向（1,819 对 2,031）。

![8B、30B、32B 的全部配置](charts/fig5_all_configs_8b_30b_32b.png)

## 5. Qwen3-235B-A22B 在 64 卡上

- **吞吐。** 在 NeMo-RL 同样的卡数上，计入的共置 BF16 运行（生成用张量并行 4）是 178.4–179.5 tokens/s/GPU（每步 249.8 s，NeMo-RL 是 333 s）；分离 MXFP8 各次 155.9–156.5（NeMo-RL 122）。表 1 计入张量并行 4（1.27 倍）；张量并行 8 快约 8%，但有一个数值问题，没有使用。
- **为什么只比 64 卡。** 卡数翻倍后，64 卡的步时比 32 卡参考行快 1.66 倍（415.7 → 249.8 s；布局不同、代码更早），所以每卡吞吐从 215 变成 179。NeMo-RL 的数是 64 卡的，可比的卡数就是 64。

## 6. AtomRL 靠什么做到（定性）

各项改动和实测收益见 [performance_journey.zh.md](performance_journey.zh.md)；主要的手段是：

- **在 8 卡节点上减少每层的集合通信。** Qwen3-32B 训练用 TP1 × DP16、生成用 TP1，靠重计算和主机内存腾出显存。MI355X 节点里每对卡之间只有一条链路，张量并行的通信比 NVLink 连接的 GB200 贵，TP1 就省掉了它。TP1 放得下，靠的是 MI355X 单卡显存大，加上重计算和主机内存，所以这部分收益里有硬件的因素。
- **1-step off 下平衡训练和生成。** 每步时间是生成和训练里较慢的那个加同步，所以按关键路径分卡；30B 1-step off 的收益大部分来自这里。
- **按实测负载摆放 MoE 专家。** router 冻结时专家负载很偏；按实测负载摆放能缩短 all-to-all 和分组 GEMM 的等待，每个专家算的东西不变。
- **235B 更快的共置权重同步。** 每个权重桶只接收一次、在节点内各卡之间接力传，这是 235B 在 64 卡上共置能划算的关键。
- **融合算子和运行时设置**，以及 3.4 节列出的 B 级 kernel 改动。

## 图

| 文件 | 内容 |
|---|---|
| [fig1](charts/fig1_tok_per_gpu_vs_nv.png) | 9 个可比行的每卡 tokens/s，AtomRL 对 NeMo-RL |
| [fig2](charts/fig2_ratio_vs_nv.png) | 同样 9 行的比值，带每行的前提 |
| [fig3](charts/fig3_step_time_vs_nv.png) | 9 个可比行的步时 |
| [fig5](charts/fig5_all_configs_8b_30b_32b.png) | 8B、30B、32B 的四种精度配置（† = 没过门槛） |

图上文字是英文；另有 SVG 版，和 PNG 放在一起。

![对 NeMo-RL 的比值](charts/fig2_ratio_vs_nv.png)
