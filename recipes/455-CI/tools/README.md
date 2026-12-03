# 455-CI 图和报告的生成脚本

按 [`455-CI-guide.md`](../../455-CI-guide.md) §5，从 `perf.csv` 和 `accuracy.csv` 生成一场测试的趋势图和结果。结果是一个英文 md，`recipes/result/<YYYYMMDD>-result.md`，标题是 `<YYYY-MM-DD> MI455 Workload Weekly Status Report`：Lowlights、Highlights（没有就不写）、总表、测试环境、发现、Details。每周两场：周六 8 个模型测精度和性能，周三 8 个模型只测精度（结果里只有 GSM8K），每场都用当天构建的镜像；一场一份报告，以场次日期命名。

| 文件 | 作用 |
|---|---|
| `make_charts.py` | 入口：画一场的趋势图（一张性能、一张精度） |
| `make_report.py` | 入口：写本场的结果 `../../result/<YYYYMMDD>-result.md`，打印 Lowlights 草稿，最后一行是它的路径 |
| `ci455_data.py` | 从两个 CSV 里按场次取数据、和上一场成功的结果比较：重跑以最后一行为准，跑挂的点不算 |
| `ci455_report.py` | Lowlights 规则（门槛见 guide §5.1）和结果的 markdown |
| `ci455_charts.py` | 趋势图，照 ATOM benchmark dashboard 的样式 |
| `endpoint_chart.py`、`fetch_fonts.py` | 原样取自 [LLM-Booster#246](https://github.com/wuhuikx/LLM-Booster/issues/246#issuecomment-6678717093)，提供字体和页面配色，不要改 |
| `make_examples.py` | 用编出来的数据生成 `examples/` 和 `../../result/example.md` |
| `pins.sh` | 镜像检查（guide §2.6）：镜像或容器实际 import 的 ATOM、aiter、mori 的 commit 和本地改动，用 GitHub compare 核对是否在 `main`（或指定分支）上 |
| `tuned_table_diff.py` | 镜像检查（guide §2.6）：按 aiter 合并和查表的规则重建两个 aiter commit 的调优表，按文件列出调优行的增删改、重复 key 和 grouped MoE 的查表结果；不用 GPU |
| `bootbatch.sh` | 节点核对（guide §2.5）：各节点的开机、amdgpu 加载次数和时间、驱动模式、UALink vPOD、perf setup 报告里的 GPU 电压，不一致就 FAIL |
| `kernel_ab.sh`、`kernel_ab.py` | 回退定位（guide §3.7）：一个模型的 GEMM 形状在两个镜像上用生产算子各跑一遍（一张卡），再跑一遍旧镜像当噪声，输出每个形状的新/旧比 |
| `stream_order_check.py` | Kimi-K3 D 的 trace 检查（LLM-Booster #877，不在 CI 流程里）：每个 MoE 层的 router GEMM 和 routed 链在主流上、shared experts 在 side stream 上、eager step 先下发 router |
| `test_*.py` | 测试 |

## 用法

```bash
cd recipes/455-CI/tools
python3 fetch_fonts.py                       # 第一次用时下载 Instrument Sans 到 fonts/（不提交）
python3 make_charts.py --date 2026-11-18     # 场次日期；写 ../runs/20261118/charts/
python3 make_report.py --date 2026-11-18     # 写 ../../result/20261118-result.md，最后打印它的路径
python3 -m pytest -q                         # 改了脚本先跑测试
```

镜像检查和回退定位（guide §2.5、§2.6、§3.7）：

```bash
./pins.sh <镜像或容器> main                                        # 退出码 1：commit 不在 main 上，或有本地改动
python3 tuned_table_diff.py <aiter 仓库> <旧 commit> <新 commit> [--model kimik3]   # 退出码 1：选中的文件有变化，要看
./bootbatch.sh $(hostname) <另一个节点>                            # 退出码 1：开机、加载、驱动模式或电压不一致
GPU=0 ./kernel_ab.sh <旧镜像> <新镜像> <模型文件名正则> <输出目录>   # 节点必须空闲；REPEAT=0 不跑噪声
python3 stream_order_check.py <D 的 trace>.pt.trace.json.gz ...      # 退出码 1：顺序不对；kernel 改名时用 ROUTER_RX 等覆盖
```

- `--date` 是场次日期：周六那场或周三那场。每场测完跑一次，连同历史数据重新生成。那天跑的是哪个场景，脚本从数据里看出来。
- 结果里不 @ 任何人：负责人在 Teams 里汇报时再加。
- 每个问题（❌ 🔴 ⚠️）的说法取自 `../followups.csv`（guide §3.7）：Lowlights 是一张表（Model、What happened、Cause、Fix、Owner，Owner 始终留空），好消息另有一张 Highlights 表（Model、What happened，没有 Owner 列），哪张没有内容就不写，`problem` 填 Cause 列，`action`（`open_pr` / `merged_pr` / `our_pr` / `repro`）和 `link` 填 Fix 列，Details 里还有 Follow-ups 表。还有问题没写说法时，`make_report.py` 会打 `no follow-up` 的警告。
- 结果开头写全镜像名，以及 ATOM、aiter 的 branch、commit 的前 6 位（链接到完整 commit）和日期；跑挂的模型在 Failures 里附复现命令，取自 `../runs/<YYYYMMDD>/<slug>/*_cmd*.sh`。
- `../pending_fixes.csv` 登记某个模型在 main 上还在等的 PR。这个模型出了问题又没写说法时，`make_report.py` 会在警告下面列出这些 PR，并给出一行可以直接贴进 `followups.csv` 的说法。
- `../perf_target.csv` 登记每个模型每个场景、每个并发的目标每卡吞吐（guide §4.2）。Results 和 Details 的性能表里 `% of target` 一列写本场每卡吞吐占目标的百分比和目标值，例如 `16.0% of 250`；没设目标的写 —，跑挂的写 N/A。
- `../pending_optimizations.csv` 登记每个模型还没合入 main 的优化，一项一行；还没开 PR 的写分支链接，并在 `label` 填显示名（guide §4.2）。Results 里 `% of target` 后面一列把 PR 写成 `ATOM-2942`、`aiter-7876` 这样的链接，分支用 `label`；PR 合入后删掉那一行。
- 依赖：Python 3.10 以上、matplotlib；跑测试还要 pytest。没有字体文件也能画，会退回 DejaVu Sans。

## 样例

`examples/` 是 **EXAMPLE（示例）**：一份编出来的数据目录，结构和 `recipes/455-CI/` 一样，数字都不是真实测试数据，结果和图上都标了 EXAMPLE。用它生成的样例结果是 [`recipes/result/example.md`](../../result/example.md)：周六 11-14 那场，8 个模型都测了精度和性能，各种情况都有一个。Qwen-35B-A3B 的 c64 跑挂（说法是复现文档）；DeepSeek R1 回退 5%（说法是我们修好并验证的 PR）；DeepSeek-V4.1-Flash 快了 6%、GSM8K 掉了 5 个点（说法是别人正在修的 PR）；Kimi-K3 上一场跑挂、这场恢复。Kimi-K3、Qwen-35B-A3B 和 GLM-5.2 的 c64 设了编的目标性能，`% of target` 一列里百分比、N/A（跑挂）和 —（没设目标）都有；Kimi-K3 和 GLM-5.2 还列了编的未合入优化 PR。PR 链接是编的，指不到真实的 PR。周三 11-18 那场只测精度，只用来画精度图（MiniMax-M3 掉了 4.7 个点）。

![MLPerf Endpoint 每卡吞吐趋势（EXAMPLE）](examples/runs/20261114/charts/perf-endpoint.png)

![8K/1K GSM8K 趋势（EXAMPLE）](examples/runs/20261118/charts/accuracy-8k1k.png)
