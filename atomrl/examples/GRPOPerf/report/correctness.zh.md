# 正确性：NeMo-RL 的门槛和实际训练

> [English](correctness.en.md)。配合 [report.zh.md](report.zh.md)（四张表）和 [performance_journey.zh.md](performance_journey.zh.md)（优化过程）阅读。AtomRL（Megatron-LM 训练、ATOM 生成）在 AMD Instinct MI355X 上跑 NVIDIA NeMo-RL v0.8 的 GRPO 性能用例。

## 1. 结论

正确性有两层证据：每一步用 NeMo-RL 自己的门槛检查训推一致；此外做了实际训练，提升符合预期。

- **实际训练过，提升符合预期（第 5 节）。** NeMo-RL 自带的 Llama-3.1-8B-Instruct 例子在 AtomRL 上训练，前 300 步的验证准确率从 0.418 升到 0.529，和 NeMo-RL 公开的曲线一致（约 0.37 → 0.53）。表里的 Qwen3-8B 和 Qwen3-30B-A3B 配置用训练用的学习率训练 200 步，留出集 MATH-500 准确率提升 +0.052 到 +0.065，BF16、FP8、MXFP8 生成都是；不同生成精度之间的差别，和同一配置跑两次的差别差不多大。
- **每一步训推一致：NeMo-RL 自己的门槛（第 2、3 节）。** 指标和通过条件取自 NeMo-RL v0.8 的性能测试套件：`token_mult_prob_error` 在一次 10 步运行里的中位数和第 10 步的值都要低于 1.1。表里计入的运行都过了它，门槛中位数在 Qwen3-8B、Qwen3-30B-A3B、Qwen3-32B 上是 1.013–1.074，在 Qwen3-235B-A22B 上是 1.060–1.086。
- **训练和 NeMo-RL 相同。** 算法、每步样本数、prompt 和回复长度上限、滞后步数、数值格式都按 NeMo-RL v0.8 的配方。每项优化都是数学上等价的（A 级），数值路径有变化的标出（B 级，见 [performance_journey.zh.md](performance_journey.zh.md) 第 3 节）。
- **标 † 的格子没过门槛（第 3 节）。** FP8 训练（表 2）和 Qwen3-8B on-policy 的 MXFP8 生成（表 4）没有运行通过门槛，数字照列全部运行的平均并标 †，只作性能参考。Qwen3-235B-A22B 的 FP8 生成（表 2、表 3）在生成张量并行 8 下数值不可信，写 n/a。

## 2. 指标：NeMo-RL 的 `token_mult_prob_error`

对一步里的每个回复 token（全部 2,048 条回复，不含 prompt）：

$$
\text{token\_mult\_prob\_error} = \frac{1}{N}\sum_{t}\exp\left(\left|\log p_{\text{train}}(y_t) - \log p_{\text{gen}}(y_t)\right|\right)
$$

- $y_t$ 是生成引擎采样出的 token，$\log p_{\text{gen}}(y_t)$ 是采样时生成引擎给它的 log 概率，带着生成引擎自己的数值路径（FP8 或 MXFP8 权重、张量并行的切分）。
- $\log p_{\text{train}}(y_t)$ 是训练框架用同一份权重对同一个 token 算出的 log 概率。
- $N$ 是这一步全部回复 token 的个数：按 token 加权的全步平均，不是先对每条回复求平均再平均。

**出处。** NeMo-RL v0.8.0 在策略损失里计算它（[`nemo_rl/algorithms/loss/loss_functions.py`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/nemo_rl/algorithms/loss/loss_functions.py) 的 `ClippedPGLossFn`）：`lp_error = abs(generation_logprobs - prev_logprobs)`，再对有效 token 取 `exp(lp_error)` 的平均，按全局 token 数归一化。它的 GRPO 指南（[`docs/guides/grpo.md`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/docs/guides/grpo.md#multiplicative-token-probability-error)）把它解释为采样 token 的平均乘性概率误差，用来“暴露推理后端和训练框架之间明显的采样错误或不一致”：训练中陡升到超过约 1–2%，通常是权重更新出了问题；尖峰很多，可能是推理框架或权重同步有 bug。

**训练端取哪一遍前向。** NeMo-RL 的 `prev_logprobs` 来自训练前单独的一遍前向；配方设了 `force_on_policy_ratio: true` 时，改取训练前向本身（`prev_logprobs = curr_logprobs.detach()`）。NeMo-RL 的 BF16 配方设了它，MXFP8 生成的配方没设，所以要单独跑那一遍前向。这里每一行都按对应的 NeMo-RL 配方设置，比的是同一对量。

**AtomRL 的实现**是同一个公式，每步记为 `rollout_corr/token_mult_prob_error`：有单独的 old log-prob 前向时在 trainer 里算（[`atomrl/trainer/rl_trainer.py`](../../../atomrl/trainer/rl_trainer.py) 的 `_token_mult_prob_error`）；开 `force_on_policy_ratio` 时在训练前向里逐行累加，再除以全步 token 数（[`atomrl/engine/training/megatron_base_engine.py`](../../../atomrl/engine/training/megatron_base_engine.py) 的 `_row_policy_loss`）。

**怎么读这个数。**

- 1.0 表示两边完全一致。差别小时 $\exp|\Delta| \approx 1 + |\Delta|$，所以 1.02 表示采样 token 的概率平均差约 2%。
- 平均值由最大的几项主导。Qwen3-8B 一步约有 670 万个回复 token（表 1：2,048 条回复 × 平均 3,250 个 token）；一个 $|\Delta| = 20$ 的 token 就让这一步的值增加约 73，$|\Delta| = 28$ 的增加约 217,000。单步冲到几十甚至 $10^9$ 就是这么来的：生成端给某个 token 的 log 概率接近 0，训练端算出来约 −20。

## 3. 门槛，以及哪些运行计入

**条件**就是 NeMo-RL 性能测试套件在 10 步运行之后断言的那两条（[`tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/tests/test_suites/llm/performance/grpo-qwen3-30ba3b-4n8g.sh)，`grpo-qwen3-32b-4n8g.sh` 里也是这两行）：

```
median(data["train/token_mult_prob_error"]) < 1.1
data["train/token_mult_prob_error"]["10"] < 1.1
```

中位数取全部 10 步（吞吐窗口是第 3–8 步，门槛不是）。32B 的脚本还断言步时低于 400 s，那是性能检查，这里不用。[`examples/GRPOPerf/metrics.py`](../metrics.py) 对 AtomRL 的训练日志判这两条，另加一条：每步 loss 和梯度范数都有限（`python3 examples/GRPOPerf/metrics.py <trainer.log> --gpus <卡数>`）。

这两条的含义：中位数不受个别尖峰步影响，问的是大多数步是否一致；最后一步问的是到运行结束时一致性没有漂走。所以通过的运行里也可能有一步远高于 1.1（下表最后一列）。

**计入规则。** 只计入通过门槛的运行，表里的数是计入运行的平均。一行没有运行通过门槛时，照列全部运行的平均并标 †（没过门槛），只作性能参考。

下表是四张表计入的运行；标 † 的行没有运行通过门槛，列的是全部运行。“≥ 1.1 的步数”数的是每次运行的 10 步。

| 表（训练 / 生成） | 用例 | 卡数 | 计入的运行 | 各次中位数 | 各次第 10 步 | 各次 ≥ 1.1 的步数 | 最大的单步 |
|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.022, 1.022 | 1.034, 1.021 | 2, 2 | 609.3 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.022, 1.022 | 1.022, 1.021 | 3, 1 | 10.4 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 | 1.013, 1.013 | 1.014, 1.013 | 0, 1 | 1.168 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 | 1.013, 1.013 | 1.013, 1.013 | 1, 1 | 83,136,000 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.027 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.017 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 | 1.065, 1.066 | 1.067, 1.064 | 3, 2 | 62.8 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy † | 16 | 0（共 2 次） | 1.188, 1.077 | 1.417, 1.637 | 7, 4 | 148,821 |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off † | 16 | 0（共 2 次） | 1.147, 3.106 | 1.137, 1.146 | 6, 10 | 7,068,460 |
| 2: FP8 / FP8 | Qwen3-8B on-policy † | 8 | 0（共 2 次） | 58.0, 6.919 | 65.2, 9.902 | 9, 10 | 59,360 |
| 2: FP8 / FP8 | Qwen3-8B 1-step off † | 8 | 0（共 2 次） | 144.5, 2.855 | 2.382, 5.652 | 10, 10 | 10,914 |
| 2: FP8 / FP8 | Qwen3-32B on-policy † | 16 | 0（共 2 次） | 1.190, 1.135 | 1.075, 1.089 | 6, 6 | 47.0 |
| 2: FP8 / FP8 | Qwen3-32B 1-step off † | 32 | 0（共 2 次） | 1.303, 1.096 | 1.260, 1.130 | 9, 4 | 73.6 |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.037, 1.042 | 1.030, 1.030 | 3, 4 | 4,963 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.033, 1.035 | 1.030, 1.031 | 1, 2 | 7.722 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 | 1.034, 1.074 | 1.034, 1.060 | 4, 4 | 11,809,800,000 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 | 1.033, 1.071, 1.065 | 1.030, 1.029, 1.092 | 1, 5, 2 | 55.2 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 | 1.039, 1.043 | 1.060, 1.094 | 1, 1 | 1.331 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 | 1.038, 1.039 | 1.038, 1.048 | 1, 1 | 73,488 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 | 1.035, 1.034 | 1.031, 1.031 | 0, 2 | 120.5 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 | 1.038, 1.034 | 1.038, 1.094 | 2, 2 | 172.3 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy † | 8 | 0（共 4 次） | 1.169, 12.3, 1.124, 1.626 | 1.061, 114,749,000, 1.188, 1.923 | 6, 6, 5, 7 | 60,410,900,000 |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 | 1.052 | 1.038 | 3 | 956,929,000,000 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 | 1.047, 1.050, 1.043 | 1.042, 1.041, 1.041 | 4, 3, 3 | 522.0 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 | 1.070, 1.038 | 1.041, 1.040 | 4, 1 | 135.3 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 | 1.086, 1.080 | 1.078, 1.080 | 4, 3 | 1,066,070,000 |

**没过门槛（†）和写 n/a 的格子，以及 235B 的生成张量并行。**

- **Qwen3-235B-A22B 共置的生成张量并行**（表 1）：用张量并行 4。张量并行 8 快约 8%，但有一个生成端的数值问题，没有使用。
- **Qwen3-235B-A22B 激活按 token、权重按通道的 FP8 生成**（表 2、表 3）：生成用张量并行 8 时，表 3 的两次运行都在第 5 步门槛和梯度范数同时变成非有限值（表 2 的两次在第 9、6 步），非有限的梯度照样被应用，权重坏掉。两行的平均回复长度 6,036 和 6,795 个 token（BF16 生成是 5,498），已经不是同样的工作量，写 n/a。用张量并行 4 重测 64 卡待确认。
- **Qwen3-8B on-policy 用 MXFP8 生成**（表 4）：个别 token（大多是数字）上，MXFP8 把另一个 token 给到了高概率，和 BF16 训练端不一致；离线把权重和激活都假量化后能复现，来自 W8A8 数值本身，不是 kernel 算错。4 次运行都没有通过门槛，数字照列并标 †。
- **FP8 训练**（表 2）：训练端的数值变了，没有运行通过门槛，数字照列并标 †。

## 4. 其他检查

- **loss 和梯度范数有限**：每次计入运行的每一步（`metrics.py`）。
- **第 1 步的参考 KL。** 第 1 步时策略就是参考模型，两者的 KL 只反映两遍前向的差别：参考前向和 log-prob 前向按训练的行顺序打包之后是 −2.4e-9，舍入误差内为 0。
- **每步工作量相同。** 每步 2,048 条样本，NeMo-RL 配方跑的每一遍前向都跑，prompt 和回复长度上限相同。AtomRL 的平均生成长度在九个可比行里比 NeMo-RL 公布的值短 0.9–3.7%（表 1、表 4 的平均生成长度列）。
- **优化的等价性。** 动到计算的 A 级改动都有测试证明结果不变（logits、梯度或导出的权重逐位相同，或对 loss 和梯度的单测）；其余只改放置、网络或显存设置。B 级 kernel 按门槛和训推差异检查过（[performance_journey.zh.md](performance_journey.zh.md) 第 3 节）。
- `metrics.py` 在门槛旁边还输出训推之间的 KL `rollout_corr/k3_kl`。

## 5. 收敛

门槛说明每一步训推一致，说明不了训练在学。这里用三种方式检查，运行长 200 到 1,200 步：NeMo-RL 自带的例子在 AtomRL 上复现出 NeMo-RL 公开的曲线；表里的配置用训练用的学习率，在留出集上学到了东西；FP8 和 MXFP8 生成和 BF16 生成学得一样。

### 5.1 NeMo-RL 自带的例子在 AtomRL 上

**结果。** Llama-3.1-8B-Instruct 用 NeMo-RL 的 `grpo_math_8B_megatron` 配方，前 300 步的验证准确率跟 NeMo-RL 公开的曲线一致：按步数区间从 0.418 到 0.529，NeMo-RL 的图上约 0.37 → 0.53。回答长度的走势也一样。

| NeMo-RL 步数 | 评测次数 | AtomRL 验证准确率（平均） | NeMo-RL（读图，近似） | AtomRL 验证回答长度，token（平均） |
|---|---|---|---|---|
| 10–40 | 4 | 0.418 | 0.37 → 0.44 | 826 |
| 50–100 | 6 | 0.498 | 0.45 → 0.49 | 684 |
| 110–200 | 10 | 0.506 | 0.49 → 0.52 | 717 |
| 210–300 | 10 | 0.529 | 0.52 → 0.53 | 730 |

**设置。** NeMo-RL v0.8 的 [`examples/configs/grpo_math_8B_megatron.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/examples/configs/grpo_math_8B_megatron.yaml)：Llama-3.1-8B-Instruct；OpenMathInstruct-2，用 NeMo-RL 的 `cot.txt` 提示；每步 64 题 × 32 条回复；序列最长 4,096 个 token；学习率 3e-7；参考 KL 系数 0.01；每 10 步在 5% 留出集的前 256 题上验证，每题一个样本。NeMo-RL 只以图的形式公开这条曲线（[`docs/fp8.md`](https://github.com/NVIDIA-NeMo/RL/blob/v0.8.0/docs/fp8.md#accuracy) “Accuracy” 一节的 BF16 运行），上表里它的数是读图得到的近似值。

**步数怎么对齐。** NeMo-RL 每步的 2,048 条样本分成 4 次优化器更新、每次 512 条（`train_global_batch_size: 512`）。AtomRL 每步只做 1 次更新，所以这次运行每步 16 题 × 32 = 512 条，跑 1,200 步，每 40 步验证一次：更新次数、每次更新的样本数和总样本数都和 NeMo-RL 的 300 步相同；NeMo-RL 13 步的学习率预热（它的调度器每个 GRPO 步走一次）换算成 52 步。本节的步数都是 NeMo-RL 的步数（AtomRL 的步数 / 4）。剩下一处不同：AtomRL 每次更新用的都是当前策略新生成的样本，NeMo-RL 一步里的 4 次更新共用一次生成。

**怎么读。** 单个验证点（256 题、每题一个样本）上下浮动约 ±0.03，所以比的是步数区间的平均，不比单点。AtomRL 的验证回答长度从第 10 步的 1,151 个 token 降到第 20 步以后的 654–792；NeMo-RL 的从约 1,050 降到第 100 步前后的约 600，到第 300 步回到约 750。AtomRL 全部 1,200 步的门槛中位数是 1.011。步时不比：两边的硬件和布局都不同。

**代码。** 为跑 Llama，AtomRL 的 Megatron 训练引擎加了两处，都不影响 Qwen3：query/key 的 layer norm 只在检查点里有这组权重时才开（Llama 没有）；加上 Llama-3.1 的 RoPE 缩放。

![Llama-3.1-8B-Instruct：AtomRL 对 NeMo-RL 公开的曲线](charts/fig9_llama31_8b_vs_nemorl.png)

### 5.2 表里的配置用训练用的学习率

**结果。** 200 步里 MATH-500 留出集准确率提升 +0.052 到 +0.065，两个配置、每种生成精度都是。

| 用例 | 生成 | 第几次 | 训练前 | 第 20 步 | 第 100 步 | 第 200 步 | 第 160–200 步平均 | 提升 | 200 步的门槛中位数 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B on-policy（表 1、3、4） | BF16 | 1 | 0.8005 | 0.8400 | 0.8565 | 0.8690 | 0.866 | +0.065 | 1.013 |
| Qwen3-8B on-policy（表 1、3、4） | BF16 | 2 | 0.8005 | 0.8370 | 0.8550 | 0.8590 | 0.857 | +0.056 | 1.013 |
| Qwen3-8B on-policy（表 1、3、4） | FP8 | 1 | 0.8065 | 0.8430 | 0.8495 | 0.8665 | 0.859 | +0.052 | 1.035 |
| Qwen3-8B on-policy（表 1、3、4） | FP8 | 2 | 0.8065 | 0.8455 | 0.8515 | 0.8560 | 0.862 | +0.055 | 1.036 |
| Qwen3-8B on-policy（表 1、3、4） | MXFP8 | 1 | 0.7980 | 0.8335 | 0.8515 | 0.8630 | 0.860 | +0.062 | 1.469（不过） |
| Qwen3-8B on-policy（表 1、3、4） | MXFP8 | 2 | 0.7980 | 0.8360 | 0.8555 | 0.8555 | 0.858 | +0.060 | 2.808（不过） |
| Qwen3-30B-A3B 1-step off（表 1、4） | BF16 | 1 | 0.8205 | 0.8460 | 0.8675 | 0.8800 | 0.875 | +0.054 | 1.022 |
| Qwen3-30B-A3B 1-step off（表 1、4） | BF16 | 2 | 0.8205 | 0.8475 | 0.8570 | 0.8735 | 0.877 | +0.057 | 1.022 |
| Qwen3-30B-A3B 1-step off（表 1、4） | MXFP8 | 1 | 0.8245 | 0.8480 | 0.8655 | 0.8670 | 0.878 | +0.053 | 1.035 |

**设置。** 用表里的代码和配方：Qwen3-8B on-policy（表 1、表 3、表 4 的路径）和 Qwen3-30B-A3B 1-step off（表 1、表 4），只改一处：学习率从性能配方的 3e-7 改成 3e-6（预热 5 步）。3e-7 下策略几乎不动：100 步里训练准确率在 Qwen3-8B 上从前 10 步的 0.505 到最后 10 步的 0.478，在 Qwen3-30B-A3B 1-step off 上从 0.515 到 0.487。每次运行训练 200 步，每 20 步在 MATH-500 上评测（500 题，每题 4 个样本、温度 1.0，取平均准确率），用的是这次运行自己的生成引擎和精度。“训练前”是同一套流程用学习率 0 跑 1 步测的。提升 = 最后三次评测（第 160–200 步）的平均减去训练前的值，因为单次评测会浮动约 0.01。每个配置的运行次数：Qwen3-8B BF16 2 次、FP8 2 次、MXFP8 2 次；Qwen3-30B-A3B BF16 2 次、MXFP8 1 次。门槛中位数是 200 步里 `token_mult_prob_error` 的中位数。

Qwen3-8B 用 MXFP8 生成过不了门槛（第 3 节：个别 token 离群），但学得和 BF16 生成一样（5.3 节）：门槛抓到的离群 token 在留出集准确率上看不出来。

![MATH-500 准确率随训练步数](charts/fig8_math500_accuracy.png)

### 5.3 低精度生成对 BF16

**结果。** 在 MATH-500 上，FP8 和 MXFP8 生成与 BF16 生成相差 −0.0040 到 +0.0008，和同一配置的两次运行之间的差别（−0.0035 到 +0.0013）差不多大。

| 模型 | 比较 | 每一对运行 | 平均 |
|---|---|---|---|
| Qwen3-8B | BF16 同一配置的两次 | −0.0035（第 2 次 − 第 1 次） | −0.0035 |
| Qwen3-8B | FP8 同一配置的两次 | +0.0013（第 2 次 − 第 1 次） | +0.0013 |
| Qwen3-8B | MXFP8 同一配置的两次 | +0.0007（第 2 次 − 第 1 次） | +0.0007 |
| Qwen3-8B | FP8 − BF16 | −0.0040（FP8 第 1 次 − BF16 第 1 次）；−0.0005（FP8 第 1 次 − BF16 第 2 次）；−0.0027（FP8 第 2 次 − BF16 第 1 次）；+0.0008（FP8 第 2 次 − BF16 第 2 次） | −0.0016 |
| Qwen3-8B | MXFP8 − BF16 | −0.0035（MXFP8 第 1 次 − BF16 第 1 次）；0.0000（MXFP8 第 1 次 − BF16 第 2 次）；−0.0028（MXFP8 第 2 次 − BF16 第 1 次）；+0.0007（MXFP8 第 2 次 − BF16 第 2 次） | −0.0014 |
| Qwen3-30B-A3B | BF16 同一配置的两次 | −0.0001（第 2 次 − 第 1 次） | −0.0001 |
| Qwen3-30B-A3B | MXFP8 − BF16 | −0.0004（对 BF16 第 1 次）；−0.0004（对 BF16 第 2 次） | −0.0004 |

两次运行在同一步评测的是同样的 500 题，所以每次评测都能做配对差；表里是 10 次评测（第 20–200 步）的平均。同一配置的两次运行，单次评测最多相差 0.019。
