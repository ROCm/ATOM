# GRPO 后训练吞吐：AtomRL 在 AMD Instinct MI355X 上

> [English](report.en.md)。文中数字都是 AtomRL 在 AMD Instinct MI355X 上最终测量的结果。

## 1. 结论

在 NeMo-RL v0.8 定义的 GRPO 性能用例上（Qwen3-30B-A3B、Qwen3-32B、Qwen3-235B-A22B），加上按 NeMo-RL Qwen3-32B 配方设置跑的 Qwen3-8B，AtomRL（Megatron-LM 训练、ATOM 生成）在 AMD Instinct MI355X 上的每卡吞吐是：Qwen3-30B-A3B 2,604–3,163 tokens/s/GPU，Qwen3-32B 1,652–1,802，Qwen3-8B 5,511–6,349，Qwen3-235B-A22B 在 64 卡上 156–179，生成用 BF16 和 MXFP8。配方（每步样本数、长度上限、算法、数据）、吞吐口径和正确性门槛都用这些用例自己的定义。

| 用例（卡数） | 生成精度 | tokens/s/GPU | 步时（s） | 配置 |
|---|---|---|---|---|
| Qwen3-30B-A3B on-policy（16） | BF16 | 2,720 | 154.3 | 训推共置，训练 EP8 × DP2 |
| Qwen3-30B-A3B on-policy（16） | MXFP8 | 2,604 | 161.2 | 训推共置，训练 EP8 × DP2 |
| Qwen3-30B-A3B 1-step off（16） | BF16 | 3,163 | 132.8 | 12 卡训练 + 4 卡生成 |
| Qwen3-30B-A3B 1-step off（16） | MXFP8 | 2,893 | 144.9 | 12 卡训练 + 4 卡生成 |
| Qwen3-8B on-policy（8） | BF16 | 5,511 | 156.3 | 训推共置，训练 TP1 × DP8 |
| Qwen3-8B 1-step off（8） | BF16 | 6,349 | 135.7 | 4 卡训练 + 4 卡生成 |
| Qwen3-32B on-policy（16） | BF16 | 1,673 | 255.1 | 训推共置，训练 TP1 × DP16、生成 TP1；含 B 级 kernel 改动 |
| Qwen3-32B 1-step off（32） | BF16 | 1,652 | 129.0 | 16 卡训练 + 16 卡生成；含 B 级 kernel 改动 |
| Qwen3-32B on-policy（16） | MXFP8 | 1,802 | 236.1 | 同 BF16；含 B 级改动（调优的 MXFP8 GEMM 表） |
| Qwen3-32B 1-step off（32） | MXFP8 | 1,664 | 128.0 | 同 BF16；含 B 级 kernel 改动 |
| Qwen3-235B-A22B on-policy（64） | BF16 | 179 | 249.8 | 训推共置，生成用张量并行 4 |
| Qwen3-235B-A22B on-policy（64） | MXFP8 | 156 | 285.2 | 训推分离（48 + 16 卡） |

- **30B 和 32B**：32B 的四行用了 B 级 kernel 改动（目标函数不变、数值路径不同，见 3.4 节）。同一行计入的各次运行最多差 1.75%。
- **1-step off**：生成在自己的卡上比训练提前一步。Qwen3-30B-A3B 用 12 卡训练、4 卡生成，1-step off 比 on-policy 高 16.3%（3,163 对 2,720 tokens/s/GPU）。
- **235B 在 64 卡上**：BF16 生成 179 tokens/s/GPU（训推共置，生成用张量并行 4），MXFP8 生成 156（训推分离，生成用张量并行 8）。生成用张量并行 8 有一个数值问题，会让部分运行过不了门槛：共置的 BF16 这一行用张量并行 4 生成，两次运行都过了门槛，代价约 8%；分离的各行都有这个问题（见第 5 节）。
- **正确性**：表里计入的运行都过了这些用例的正确性门槛，训练也在实际训练里验证过：NeMo-RL 自带的 Llama-3.1-8B-Instruct 例子在 AtomRL 上前 300 步的验证准确率从 0.418 升到 0.529；表里的 Qwen3-8B、Qwen3-30B-A3B 配置用训练用的学习率跑 200 步，MATH-500 准确率提升 +0.052 到 +0.065，各生成精度一致（[correctness.zh.md](correctness.zh.md)）。
- **标注的行**：标 † 的格子没过门槛、只作性能参考：表 2（FP8 训练）和表 4 的 Qwen3-8B on-policy，数字是全部运行的平均。表 2 和表 3 的 235B 写 n/a（生成数值不可信）。原因见第 4 节。

## 2. 用例和环境

**配方**。每一行用 NeMo-RL v0.8 对应用例的配方（NeMo-RL 没有定义 Qwen3-8B 用例，Qwen3-8B 的行用它 Qwen3-32B 配方的设置，只有学习率 warmup 是 50 步，配方是 2 步）：

| 模型 | 类型 | 每步样本数（生成和训练的批） | 最大序列长度 | 卡数 |
|---|---|---|---|---|
| Qwen3-8B | 稠密 | 2,048 | 4,096 | 8 |
| Qwen3-32B | 稠密 | 2,048 | 4,096 | on-policy 16，1-step off 32 |
| Qwen3-30B-A3B | MoE | 2,048 | 4,096 | 16 |
| Qwen3-235B-A22B | MoE | 512 | 8,192 | 64；32 卡一行作参考 |

数据和 prompt 用 NeMo-RL 的：OpenMathInstruct-2 加 NeMo-RL 的思维链 prompt。算法按 NeMo-RL 的 GRPO 配方：KL 惩罚和每步一次参考模型前向、留一法优势、Math-Verify 奖励、prompt 不截断、MoE 的 router 冻结并用 fp64 计算，`force_on_policy_ratio` 和重要性采样修正按各配方设置。“on-policy”用当前权重生成；“1-step off”允许生成比训练提前一步。配方定不了的是采样出来的回复长度，所以吞吐按每个 token 计，每张表都列出平均生成长度。

**平台**。AMD Instinct MI355X，每台 8 卡，1–8 台。Qwen3-30B-A3B 各行每台用一张 200 Gb/s 网卡；Qwen3-32B 和 Qwen3-235B-A22B 各行每台用 8 张 400 Gb/s 网卡；Qwen3-8B 单机。

## 3. 方法和口径

### 3.1 吞吐

tokens/s/GPU 用 NeMo-RL v0.8 的定义：一步的全部 token（prompt 加回复）除以每步时间、再除以这次运行的全部卡数（含生成卡）。按用例的定义，每次运行 10 步，一行的数取计入的各次运行第 3–8 步的平均。

### 3.2 正确性门槛

NeMo-RL 的门槛看 `token_mult_prob_error`：所有回复 token 上 exp(|log p_训练 − log p_生成|) 的平均，1.0 就是训练端和生成端完全一致。一次运行 10 步的中位数和最后一步都小于 1.1 才算过。表里只计过门槛的运行。一行没有运行通过门槛时，照列全部运行的平均，并标 †（没过门槛），只作性能参考：表 2（FP8 训练）各行和表 4 的 Qwen3-8B on-policy。

门槛只看中位数和第 10 步，所以过了门槛的运行里也可能有单步远超 1.1：一步几百万个 token 里，只要有一个 token 在训练端和生成端概率差得很远就够了（Qwen3-30B-A3B BF16 on-policy 的一次运行有 609.3）。门槛检查的是训练端和生成端对 token 概率是否一致；训练在学，由更长的运行另外说明。指标、门槛、每次运行的门槛值和收敛的细节见 [correctness.zh.md](correctness.zh.md)。

### 3.3 代码和配置

| 行 | 提交 |
|---|---|
| Qwen3-8B、Qwen3-30B-A3B、Qwen3-32B，四张表全部 | `6aa6c25eac4ce57882829ff94f5d1b78f853f640`（tag [`grpoperf-final-6aa6c25ea`](https://github.com/xysheng-AMD/ATOM/tree/grpoperf-final-6aa6c25ea)） |
| Qwen3-235B-A22B 64 卡分离（表 2–4） | `2504eeaf6760576d8287fec4e93c7e3be05c563b`：同一份代码，加上它们的配置 |
| Qwen3-235B-A22B 64 卡共置（表 1） | 一次在 `7ea1685430198132a97a887a0a236c9cc6eb9ca4`（tag [`grpoperf-final-235b-7ea168543`](https://github.com/xysheng-AMD/ATOM/tree/grpoperf-final-235b-7ea168543)），多一处修复，改的是共置同步时 rank 怎么接收权重；另一次在 `2504eeaf6`，没有这处修复，带未提交的诊断日志 |
| Qwen3-235B-A22B 32 卡参考行 | `622080105266ed9d3fe497e6d100af73bfe9c19f`，更早的版本 |

这几个提交都在第二个 tag 的历史里。四张表用到的每次运行（包括没有计入的）都在 [measured/report_runs.csv](../measured/report_runs.csv) 里，带提交号，由 `metrics.py` 从训练日志算出。另有一次 `fin-t3-8b-on-r3` 在启动时卡住，没有跑出任何一步。

每行的配置（并行布局、多少卡训练多少卡生成、专家摆放、融合算子）由自动策略搜索得到（[strategy_report.zh.md](strategy_report.zh.md)）。235B 的布局（专家并行是在数据并行组内部划分的，所以各因子乘起来不等于卡数）：

- 共置（表 1）：64 卡都训练（Megatron PP4 × EP8 × DP16，优化器在 GPU 上），也都生成（ATOM TP4 × 16），权重在节点内走 GPU IPC 同步；
- 分离（表 2–4）：48 卡训练（PP6 × EP8，优化器在 GPU 上），16 卡生成（ATOM TP8 × 2），权重走 RDMA 同步。

[ROCm/ATOM PR #3937](https://github.com/ROCm/ATOM/pull/3937) 是同样的改动放到更新的 main 上，另有后续提交，不是测量用的那份代码。

### 3.4 哪些改动计入

只算等价优化：算法、每步工作量和数值格式（BF16、FP8、MXFP8）都保持用例配方的样子，只改系统配置。改动分级：

- **A 级，数学上等价**：并行布局、训推分卡、专家摆放、融合算子、权重同步的实现。
- **B 级，数值路径变了、目标函数不变（单独标出）**：所有 Qwen3-32B 行的 Triton RMSNorm 反向；FP8 生成（Qwen3-8B 和 Qwen3-32B，128 × 128 按块缩放）和 MXFP8 生成（Qwen3-32B）用的调优 GEMM 配置表；表 2 两行 Qwen3-30B-A3B 的专家用 fp32 路由概率。用门槛和训推一致性检查过。
- **C 级，改变训练数值**：FP8 训练（表 2，标 †，没过门槛）。

## 4. 结果：四张表

吞吐单位 tokens/s/GPU，步时单位秒，10 步运行的第 3–8 步。“平均生成长度”是每条样本平均生成的 token 数（NeMo-RL 指标里的 G-Average Seq len）。“运行”一列是计入的（过门槛的）运行次数；† = 没过门槛（见 3.2 节）。（B）标出含 B 级改动的行。

### 4.1 表 1：BF16 训练，BF16 生成

| 模型 | 策略 | 卡数 | 平均生成长度 | tok/s/GPU | 步时（s） | 运行 |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,164 | 2,720 | 154.3 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,167 | 3,163 | 132.8 | 2 |
| Qwen3-8B | on-policy | 8 | 3,250 | 5,511 | 156.3 | 2 |
| Qwen3-8B | 1-step off | 8 | 3,248 | 6,349 | 135.7 | 2 |
| Qwen3-32B（B） | on-policy | 16 | 3,221 | 1,673 | 255.1 | 2 |
| Qwen3-32B（B） | 1-step off | 32 | 3,217 | 1,652 | 129.0 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,498 | 179 | 249.8 | 2 |

Qwen3-30B-A3B 1-step off：12 卡训练、4 卡生成。Qwen3-235B-A22B：共置布局，生成用张量并行 4（ATOM TP4 × 16）；张量并行 8 快约 8%，但有一个数值问题（第 5 节），没有使用。参考行：Qwen3-235B-A22B 32 卡分离，生成用张量并行 8（已知有上述问题），215 tokens/s/GPU、415.7 s，更早的测量，两次运行都过了门槛。

### 4.2 表 2：FP8 训练，FP8 生成

| 模型 | 策略 | 卡数 | 平均生成长度 | tok/s/GPU | 步时（s） |
|---|---|---|---|---|---|
| Qwen3-30B-A3B（B） | on-policy | 16 | 3,162 | 2,492† | 168.3 |
| Qwen3-30B-A3B（B） | 1-step off | 16 | 3,164 | 2,711† | 154.7 |
| Qwen3-8B（B） | on-policy | 8 | 3,246 | 6,115† | 140.6 |
| Qwen3-8B（B） | 1-step off | 8 | 3,250 | 6,205† | 138.9 |
| Qwen3-32B（B） | on-policy | 16 | 3,218 | 1,649† | 258.6 |
| Qwen3-32B（B） | 1-step off | 32 | 3,217 | 1,747† | 122.1 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a |

FP8 训练：E4M3 按张量缩放，首尾各一层 transformer 留 BF16；生成用表 3 的 FP8。† 没过门槛：FP8 训练改变训练数值，各行都没有运行通过正确性门槛；数字是每行全部 2 次运行的平均，只作性能参考。

### 4.3 表 3：BF16 训练，FP8 生成

| 模型 | 策略 | 卡数 | 平均生成长度 | tok/s/GPU | 步时（s） | 运行 |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,161 | 2,566 | 163.4 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,889 | 145.1 | 2 |
| Qwen3-8B（B） | on-policy | 8 | 3,243 | 5,583 | 153.9 | 2 |
| Qwen3-8B（B） | 1-step off | 8 | 3,248 | 6,205 | 138.8 | 3 |
| Qwen3-32B（B） | on-policy | 16 | 3,220 | 1,692 | 252.2 | 2 |
| Qwen3-32B（B） | 1-step off | 32 | 3,220 | 1,659 | 128.6 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | n/a | n/a | n/a | |

FP8 生成是 ATOM 的在线量化：Qwen3-30B-A3B 激活按 token、权重按通道缩放，Qwen3-8B 和 Qwen3-32B 按 128 × 128 的块（用调优过的 GEMM 表，B 级）；attention、`lm_head` 和 MoE router 留 BF16。

**表 2、表 3 的 235B 为什么写 n/a**。生成用张量并行 8 时，Qwen3-235B-A22B 激活按 token、权重按通道的 FP8 生成数值不可信：门槛值在一些步上不是有限数，平均生成长度在表 3 涨到 6,795（同样分离布局的 MXFP8 生成是 5,485），表 2 的两次运行是 5,507 和 6,565，已经不是同一工作量。`run.sh` 没有这个场景：张量并行大于 1 时，ATOM 默认不同步按通道量化的 FP8 专家。

### 4.4 表 4：BF16 训练，MXFP8 生成

| 模型 | 策略 | 卡数 | 平均生成长度 | tok/s/GPU | 步时（s） | 运行 |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | on-policy | 16 | 3,166 | 2,604 | 161.2 | 2 |
| Qwen3-30B-A3B | 1-step off | 16 | 3,162 | 2,893 | 144.9 | 2 |
| Qwen3-8B | on-policy | 8 | 3,244 | 5,458† | 157.5 | 0 |
| Qwen3-8B | 1-step off | 8 | 3,244 | 6,249 | 137.7 | 1 |
| Qwen3-32B（B） | on-policy | 16 | 3,209 | 1,802 | 236.1 | 3 |
| Qwen3-32B（B） | 1-step off | 32 | 3,214 | 1,664 | 128.0 | 2 |
| Qwen3-235B-A22B | on-policy | 64 | 5,485 | 156 | 285.2 | 2 |

MXFP8 生成和 NeMo-RL 的 MXFP8 配方一样，attention、`lm_head` 和 MoE router 留 BF16；Qwen3-32B 1-step off 另留前 3 层和后 12 层，Qwen3-235B-A22B 另留前 3 层和后 18 层。† 没过门槛：Qwen3-8B on-policy 的 4 次运行都没有通过门槛（个别 token 离群，来自 MXFP8 的 W8A8 数值本身）；数字是 4 次运行的平均，只作性能参考。Qwen3-30B-A3B 1-step off：12 卡训练、4 卡生成。Qwen3-32B on-policy：含 B 级改动（调优的 MXFP8 GEMM 表）。Qwen3-235B-A22B：分离布局（48 + 16 卡），生成用张量并行 8，已知有一个数值问题（第 5 节）；3 次运行有 2 次过了门槛，计入的是这 2 次。参考行（同样分离、生成用张量并行 8）：Qwen3-235B-A22B 32 卡，218 tokens/s/GPU、409.0 s，更早的测量，两次运行都过了门槛。

表 2–4 的 Qwen3-30B-A3B 各行比 BF16 生成慢，一部分是因为它们按 NeMo-RL 的 30B MXFP8 生成配方设置：这些配方没有打开 `force_on_policy_ratio`（用默认的关），所以单独算一遍 old log-prob 前向；而它的 30B BF16 配方打开了这一项，old log-prob 直接取自训练前向。NeMo-RL 没有 30B 按块或按通道 FP8 生成的配方，AtomRL 的 FP8 生成行沿用 MXFP8 配方的设置。

![8B、30B、32B 的全部配置](charts/fig5_all_configs_8b_30b_32b.svg)

## 5. Qwen3-235B-A22B 在 64 卡上

- **吞吐。** 计入的共置 BF16 运行（生成用张量并行 4）是 178.4–179.5 tokens/s/GPU（每步 249.8 s）；分离 MXFP8 各次（生成用张量并行 8）155.9–156.5（每步 285.2 s）。BF16 生成的共置布局用张量并行 8 快约 8%，但因为下面的问题，表 1 计入张量并行 4。
- **生成用张量并行 8。** 它偶尔会采样出训练侧认为几乎不可能的 token，这次运行就过不了门槛。问题在生成侧，和布局无关：单独运行 ATOM，张量并行 8 能复现，4 不能。BF16 生成的共置布局，用 8 时 5 次过 1 次，用 4 时 2 次都过。分离的各次运行生成都用 8：64 卡上，BF16 生成 3 次过 1 次（没有列入表格），MXFP8 生成 3 次过 2 次；32 卡两个参考行各自的 2 次都过。所以分离场景的运行可能因此过不了门槛。
- **32 卡和 64 卡。** 卡数翻倍后，64 卡的步时比 32 卡参考行快 1.66 倍（415.7 → 249.8 s；布局不同、代码更早），所以每卡吞吐从 215 变成 179。表里计的是用例规定的 64 卡，32 卡各行作参考保留。

## 6. AtomRL 靠什么做到（定性）

各项改动和实测收益见 [performance_journey.zh.md](performance_journey.zh.md)；主要的手段是：

- **在 8 卡节点上减少每层的集合通信。** Qwen3-32B 训练用 TP1 × DP16、生成用 TP1，靠重计算和主机内存腾出显存。MI355X 节点里每对卡之间只有一条链路，张量并行的通信代价高，TP1 就省掉了它。TP1 放得下，靠的是 MI355X 单卡显存大，加上重计算和主机内存，所以这部分收益里有硬件的因素。
- **1-step off 下平衡训练和生成。** 每步时间是生成和训练里较慢的那个加同步，所以按关键路径分卡；30B 1-step off 从 8 + 8 改成 12 卡训练 + 4 卡生成，单这一项就是 +7.4%。
- **按实测负载摆放 MoE 专家。** router 冻结时专家负载很偏；按实测负载摆放能缩短 all-to-all 和分组 GEMM 的等待，每个专家算的东西不变。
- **235B 更快的共置权重同步。** 每个权重桶只接收一次、在节点内各卡之间接力传，这是 235B 在 64 卡上共置能划算的关键。
- **融合算子和运行时设置**，以及 3.4 节列出的 B 级 kernel 改动。

## 图

| 文件 | 内容 |
|---|---|
| [fig5](charts/fig5_all_configs_8b_30b_32b.svg) | 8B、30B、32B 四种精度配置的每卡 tokens/s（† = 没过门槛） |
| [fig8](charts/fig8_math500_accuracy.png) | 200 步训练中的 MATH-500 准确率（[correctness.zh.md](correctness.zh.md)） |
| [fig9](charts/fig9_llama31_8b_validation.svg) | Llama-3.1-8B-Instruct 前 300 步的验证准确率和回复长度（[correctness.zh.md](correctness.zh.md)） |

图上文字是英文。
