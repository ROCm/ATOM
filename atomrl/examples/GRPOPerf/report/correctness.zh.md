# 正确性：怎么检查的

> 2026-12-07。[English](correctness.en.md) 为准，本文逐节对应。配合 [report.zh.md](report.zh.md)（四张表）和 [performance_journey.zh.md](performance_journey.zh.md)（优化过程）阅读。AtomRL（Megatron-LM 训练、ATOM 生成）在 AMD Instinct MI355X 上跑 NVIDIA NeMo-RL v0.8 的 GRPO 性能用例。

## 1. 结论

- **训练和 NeMo-RL 相同。** 算法、每步样本数、prompt 和回复长度上限、滞后步数、数值格式都按 NeMo-RL v0.8 的配方。每项优化都是数学上等价的（A 级），数值路径有变化的标出（B 级，见 [performance_journey.zh.md](performance_journey.zh.md) 第 3 节）。FP8 训练（表 2）改变了训练数值，只报告、不计入。
- **检查用的是 NeMo-RL 自己的。** 指标和通过条件都取自 NeMo-RL v0.8 的性能测试套件：`token_mult_prob_error` 在一次 10 步运行里的中位数和第 10 步的值都要低于 1.1。表里每个数背后的运行都过了它，标明“没有一次通过”的行除外；通过的运行门槛中位数在 Qwen3-8B、Qwen3-30B-A3B、Qwen3-32B 上是 1.013–1.074，在 Qwen3-235B-A22B 上是 1.060–1.086。
- **例外如实报告。** Qwen3-8B on-policy 用 MXFP8 生成没有一次通过（4 次里 0 次）；FP8 训练没有一次通过；Qwen3-235B-A22B 用 FP8 生成（表 2、表 3）写 n/a。
- **门槛查的是一致，不是学得好不好。** 它比较的是每一步训练端和生成端对同一批 token 给出的概率。这些配置，特别是 FP8 或 MXFP8 生成，能否训练到同样的准确率，还没有测过（第 5 节）。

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

中位数取全部 10 步（吞吐窗口是第 3–8 步，门槛不是）。32B 的脚本还断言步时低于 400 s，那是性能检查，我们没有采用。[`examples/GRPOPerf/metrics.py`](../metrics.py) 对 AtomRL 的训练日志判这两条，另加我们的一条：每步 loss 和梯度范数都有限（`python3 examples/GRPOPerf/metrics.py <trainer.log> --gpus <卡数>`）。

我们对这两条的理解：中位数不受个别尖峰步影响，问的是大多数步是否一致；最后一步问的是到运行结束时一致性没有漂走。所以通过的运行里也可能有一步远高于 1.1（下表最后一列），而不过的配置通常是很多步都偏高。

**计入规则。** 每行至少跑两次。只计入通过的运行，表里的数是通过运行的平均；不过的运行重跑，每行最多五次。没有一次通过的行按全部运行报告，并标出。

下表是最终四张表的全部已启动运行。括号里的是没过门槛、不计入的运行；“≥ 1.1 的步数”数的是每次运行的 10 步。表 3 的 Qwen3-8B on-policy 另有一次运行启动时卡住，没有数值。

| 表（训练 / 生成） | 用例 | 卡数 | 运行（过 / 启动） | 各次中位数 | 各次第 10 步 | 各次 ≥ 1.1 的步数 | 过门槛运行里最大的单步 |
|---|---|---|---|---|---|---|---|
| 1: BF16 / BF16 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 1.022, 1.022 | 1.034, 1.021 | 2, 2 | 609.3 |
| 1: BF16 / BF16 | Qwen3-30B-A3B 1-step off | 16 | 2 / 3 | (1.022), 1.022, 1.022 | (2.907), 1.022, 1.021 | (1), 3, 1 | 10.4 |
| 1: BF16 / BF16 | Qwen3-8B on-policy | 8 | 2 / 2 | 1.013, 1.013 | 1.014, 1.013 | 0, 1 | 1.168 |
| 1: BF16 / BF16 | Qwen3-8B 1-step off | 8 | 2 / 2 | 1.013, 1.013 | 1.013, 1.013 | 1, 1 | 83,136,000 |
| 1: BF16 / BF16 | Qwen3-32B on-policy | 16 | 2 / 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.027 |
| 1: BF16 / BF16 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1.016, 1.016 | 1.016, 1.016 | 0, 0 | 1.017 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy（参考） | 32 | 2 / 2 | 1.061, 1.060 | 1.062, 1.074 | 2, 2 | 1.814 |
| 1: BF16 / BF16 | Qwen3-235B-A22B on-policy | 64 | 2 / 2 | 1.065, 1.066 | 1.067, 1.064 | 3, 2 | 62.8 |
| 2: FP8 / FP8 | Qwen3-30B-A3B on-policy | 16 | 0 / 2（不按门槛计入） | (1.188), (1.077) | (1.417), (1.637) | (7), (4) | — |
| 2: FP8 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 0 / 2（不按门槛计入） | (1.147), (3.106) | (1.137), (1.146) | (6), (10) | — |
| 2: FP8 / FP8 | Qwen3-8B on-policy | 8 | 0 / 2（不按门槛计入） | (58.0), (6.919) | (65.2), (9.902) | (9), (10) | — |
| 2: FP8 / FP8 | Qwen3-8B 1-step off | 8 | 0 / 2（不按门槛计入） | (144.5), (2.855) | (2.382), (5.652) | (10), (10) | — |
| 2: FP8 / FP8 | Qwen3-32B on-policy | 16 | 0 / 2（不按门槛计入） | (1.190), (1.135) | (1.075), (1.089) | (6), (6) | — |
| 2: FP8 / FP8 | Qwen3-32B 1-step off | 32 | 0 / 2（不按门槛计入） | (1.303), (1.096) | (1.260), (1.130) | (9), (4) | — |
| 2: FP8 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | |
| 3: BF16 / FP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 3 | (1.033), 1.037, 1.042 | (20.6), 1.030, 1.030 | (3), 3, 4 | 4,963 |
| 3: BF16 / FP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 4 | 1.033, (1.293), (1.033), 1.035 | 1.030, (1.030), (22,766), 1.031 | 1, (5), (3), 2 | 7.722 |
| 3: BF16 / FP8 | Qwen3-8B on-policy | 8 | 2 / 4 | (1.030), 1.034, 1.074 | (1.439), 1.034, 1.060 | (1), 4, 4 | 11,809,800,000 |
| 3: BF16 / FP8 | Qwen3-8B 1-step off | 8 | 3 / 3 | 1.033, 1.071, 1.065 | 1.030, 1.029, 1.092 | 1, 5, 2 | 55.2 |
| 3: BF16 / FP8 | Qwen3-32B on-policy | 16 | 2 / 3 | (1.038), 1.039, 1.043 | (3.597), 1.060, 1.094 | (3), 1, 1 | 1.331 |
| 3: BF16 / FP8 | Qwen3-32B 1-step off | 32 | 2 / 2 | 1.038, 1.039 | 1.038, 1.048 | 1, 1 | 73,488 |
| 3: BF16 / FP8 | Qwen3-235B-A22B on-policy | 64 | — | n/a（生成数值不可信） | | | |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B on-policy | 16 | 2 / 2 | 1.035, 1.034 | 1.031, 1.031 | 0, 2 | 120.5 |
| 4: BF16 / MXFP8 | Qwen3-30B-A3B 1-step off | 16 | 2 / 2 | 1.038, 1.034 | 1.038, 1.094 | 2, 2 | 172.3 |
| 4: BF16 / MXFP8 | Qwen3-8B on-policy | 8 | 0 / 4 | (1.169), (12.3), (1.124), (1.626) | (1.061), (114,749,000), (1.188), (1.923) | (6), (6), (5), (7) | — |
| 4: BF16 / MXFP8 | Qwen3-8B 1-step off | 8 | 1 / 3 | (2.718), 1.052, (1.384) | (2.839), 1.038, (1.256) | (6), 3, (6) | 956,929,000,000 |
| 4: BF16 / MXFP8 | Qwen3-32B on-policy | 16 | 3 / 3 | 1.047, 1.050, 1.043 | 1.042, 1.041, 1.041 | 4, 3, 3 | 522.0 |
| 4: BF16 / MXFP8 | Qwen3-32B 1-step off | 32 | 2 / 3 | 1.070, (1.037), 1.038 | 1.041, (1.172), 1.040 | 4, (4), 1 | 135.3 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy（参考） | 32 | 2 / 2 | 1.079, 1.080 | 1.078, 1.083 | 4, 4 | 140,422 |
| 4: BF16 / MXFP8 | Qwen3-235B-A22B on-policy | 64 | 2 / 3 | (1.098), 1.086, 1.080 | (4.237), 1.078, 1.080 | (5), 4, 3 | 1,066,070,000 |

**例外背后的情况。**

- **Qwen3-235B-A22B 共置、生成张量并行 8。** 5 次只过 1 次；四次跑完的共置运行里 40 步有 21 步 ≥ 1.1：败在中位数上，不是个别尖峰。单机单独跑生成就能在张量并行 8 下复现这些离群，张量并行 4 下不出现；这是生成端的一个数值问题，在查。张量并行 4 只是减轻、没有消除：仍有更少的生成端离群 token，但不到让门槛不过的程度。所以表 1 的生成用张量并行 4（2 次都过）；张量并行 8 快约 8%，不计入。
- **Qwen3-235B-A22B 激活按 token、权重按通道的 FP8 生成**（表 2、表 3）。表 3 那次运行第 5 步门槛和梯度范数同时变成非有限值，非有限的梯度照样被应用，权重坏掉。两行的平均回复长度 6,036 和 6,795 个 token，BF16 生成是 5,498，说明已经不是同样的工作量；吞吐不能用，写 n/a。
- **Qwen3-8B on-policy 用 MXFP8 生成。** 个别 token（大多是数字）上，MXFP8 把另一个 token 给到了高概率，和 BF16 训练端不一致；离线把权重和激活都假量化后能复现，所以来自 W8A8 数值本身，不是 kernel 算错。
- **FP8 训练**（表 2）：训练端的数值变了，没有一次通过。

## 4. 其他检查

- **loss 和梯度范数有限**：每次计入运行的每一步（`metrics.py`）。
- **第 1 步的参考 KL。** 第 1 步时策略就是参考模型，两者的 KL 只反映两遍前向的差别：参考前向和 log-prob 前向按训练的行顺序打包之后是 −2.4e-9，舍入误差内为 0。
- **每步工作量相同。** 每步 2,048 条样本，NeMo-RL 配方跑的每一遍前向都跑，prompt 和回复长度上限相同。我们的平均生成长度在九个可比行里都比 NeMo-RL 公布的值短 0.9–3.7%（表 1、表 4 的 avg gen len 列）。
- **优化的等价性。** 动到计算的 A 级改动都有测试证明结果不变（logits、梯度或导出的权重逐位相同，或对 loss 和梯度的单测）；其余只改放置、网络或显存设置。B 级 kernel 按门槛和训推差异检查过（[performance_journey.zh.md](performance_journey.zh.md) 第 3 节）。
- `metrics.py` 在门槛旁边还输出训推之间的 KL `rollout_corr/k3_kl`。

## 5. 这些结果说明不了什么

- **收敛没有证明。** 门槛在 10 步的运行上检查每一步训推是否一致，各项优化凡动到计算的都是等价的。这两点都说明不了用这些配置训练能达到同样的准确率，也说明不了 FP8 或 MXFP8 生成和 BF16 生成训练效果一样。那需要用训练用的学习率、跑到奖励进入平台期、带留出集评测、参照运行跑两次以上；这些还没有跑。NeMo-RL 的性能配方（学习率 3e-7）是为测吞吐设的，一百步里策略几乎不动，回答不了这个问题。
- 我们的学习曲线没有在同一设置下和 NeMo-RL 的对比过。
- 门槛判的是 10 步的运行，和 NeMo-RL 的测试套件一样。
