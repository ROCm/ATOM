# SDPA 路由

> English version: [sdpa_route.md](sdpa_route.md)

在 Lumen 下，一次 `F.scaled_dot_product_attention` 调用走哪些 kernel，由 `sdpa_route`
开关决定，或者由它之前就有的旧开关决定。一次运行只能用其中一套。

| | |
|---|---|
| 新开关 | `LumenConfig(sdpa_route=...)`、`args.lumen_sdpa_route`、`LUMEN_SDPA_ROUTE`、perf-veomni 的 `LUMEN_PATCH=...,sdpa_route=<路由>` |
| 旧开关 | `hf_attn_patch` 及基于它的各个参数、RL 引擎的 `LUMEN_DISABLE_HF_ATTN_PATCH` |
| 代码 | [`atomrl/lumen/sdpa_switches.py`](../atomrl/lumen/sdpa_switches.py)、[`atomrl/lumen/config.py`](../atomrl/lumen/config.py) |
| 测试 | [`tests/unit/test_lumen_sdpa_switches.py`](../tests/unit/test_lumen_sdpa_switches.py) |

## 路由对照

| 路由 | 等价的旧开关写法 | 实际走的 kernel |
|---|---|---|
| `torch` | `hf_attn_patch=False`；DeepSpeed `--no-hf-attn-patch`（或默认关）；qwen3 不加 `--aiter-attn`；SDDD `hf_attn_patch: false`；RL `LUMEN_DISABLE_HF_ATTN_PATCH=1` | PyTorch SDPA，flash / mem-efficient / math 由 PyTorch 选 |
| `lumen` | `hf_attn_patch=True`；DeepSpeed `--hf-attn-patch`；qwen3 `--aiter-attn`；SDDD `hf_attn_patch: true`；RL 不设 `LUMEN_DISABLE_HF_ATTN_PATCH`（或设为 `1` 以外的值） | Lumen attention 的前向和反向；kernel 族由 `LUMEN_ATTN_BACKEND` 选，探测顺序见 [Kernel 开关](#kernel-开关) |
| `torch_efficient` | 无旧开关写法（原 `dit_sdpa_efficient` 已删除） | PyTorch SDPA，关闭 flash（mem-efficient 或 math） |
| `triton_fwd` | 无旧开关写法（原 `dit_sdpa_efficient` + `dit_sdpa_triton_forward` 已删除） | 满足条件的调用走 AITER Triton 前向 + PyTorch efficient 反向，其余同 `torch_efficient`（条件见[新开关](#新开关)） |

这是按路由对齐的对照，不是混用许可：一次运行只能用其中一套，新旧开关同时出现会报 `ValueError`。
不写 `hf_attn_patch`（`None`）不算旧开关；什么都不设时默认走 `torch`。RL 引擎里 `LUMEN_SDPA_ROUTE`
只接受 `torch` 和 `lumen`。

## 两套开关二选一

- 设置了 `sdpa_route`（构造参数或 `args.lumen_sdpa_route`）或 `LUMEN_SDPA_ROUTE`，就由新开关决定。
- 否则由旧开关决定。
- 新开关和任何旧开关同时出现都会报 `ValueError`，即使两者指向同一条路由。旧开关指：
  明确写成 `True` 或 `False` 的 `hf_attn_patch`（不写时为 `None`），以及 RL 引擎的
  `LUMEN_DISABLE_HF_ATTN_PATCH=1`。

`LumenConfig.sdpa_route_source` 表示由谁决定：`sdpa_route`、`env`、`legacy`（旧开关）
或 `default`（什么都没设，即 `torch`）。

报错原文：

```text
LUMEN_SDPA_ROUTE=lumen and hf_attn_patch=False: use either the sdpa_route switch or the old switches, not both; unset LUMEN_SDPA_ROUTE, or stop passing hf_attn_patch (DeepSpeed --hf-attn-patch / --no-hf-attn-patch, qwen3 --aiter-attn and SDDD quantization.training.hf_attn_patch always pass it)
sdpa_route='lumen' and hf_attn_patch=True: use either the sdpa_route switch or the old switches, not both; pass only one of sdpa_route and hf_attn_patch
LUMEN_SDPA_ROUTE=torch and LUMEN_DISABLE_HF_ATTN_PATCH=1: use either the sdpa_route switch or the old switches, not both; unset LUMEN_DISABLE_HF_ATTN_PATCH (the GRPO / DAPO images set it with ENV, and run_grpo.sh / run_grpo_dsv4.sh / run_dapo.sh export it), or unset LUMEN_SDPA_ROUTE
```

因此，在下面这些入口设置 `LUMEN_SDPA_ROUTE` 会报错（前提是它们构造了 `LumenConfig`：
SDDD 只在 `lumen_norm`、`lumen_linear` 或 `hf_attn_patch` 打开时才构造，qwen3-30b 预训练
只在打开了某个 Lumen 功能时才构造；否则这个变量在那里不起作用）：

| 入口 | 原因 | 处理 |
|---|---|---|
| DeepSpeed llama2 / llama31 预训练 | parser 总会设置 `hf_attn_patch`（`--hf-attn-patch` / `--no-hf-attn-patch`） | 去掉 `LUMEN_SDPA_ROUTE` |
| qwen3 / qwen3-30b FSDP 示例 | 总会传 `hf_attn_patch=args.aiter_attn` | 去掉 `LUMEN_SDPA_ROUTE` |
| SDDD（spec-distill） | `quantization.training.hf_attn_patch` 以布尔值传入 | 去掉 `LUMEN_SDPA_ROUTE` |
| GRPO / DAPO 镜像和脚本里的 RL 引擎 | 镜像里有 `ENV LUMEN_DISABLE_HF_ATTN_PATCH=1`，`run_grpo.sh`、`run_grpo_dsv4.sh`、`run_dapo.sh` 也会 export 它 | 两个变量去掉一个（第二种要改脚本） |

## 新开关

| 写法 | 取值 | 不设时 |
|---|---|---|
| `LumenConfig(sdpa_route=...)` | `torch`、`torch_efficient`、`triton_fwd`、`lumen`（不区分大小写，空值视为未设） | `None` |
| `args.lumen_sdpa_route`，由 `LumenConfig.from_args` 读取（目前没有 parser 定义这个参数） | 同上 | — |
| `LUMEN_SDPA_ROUTE` | 同上；其他值报 `ValueError` | — |
| perf-veomni `LUMEN_PATCH=...,sdpa_route=<路由>`（[`ladder.sh`](../lumen/examples/perf-veomni/ladder.sh)：L4 用 `torch_efficient`，L5 及以上用 `triton_fwd`） | 同上；以 `LumenConfig(sdpa_route=...)` 传入 | — |

显式的 `sdpa_route` 优先于 `LUMEN_SDPA_ROUTE`；但只要设置了 `LUMEN_SDPA_ROUTE`，仍会校验它，
非法值报错。在 RL 引擎里，`LUMEN_SDPA_ROUTE` 只接受 `torch` 或 `lumen`，并同时决定模型加载时
安装的补丁和 `LumenConfig`。

`LUMEN_SDPA_ROUTE` 只对实际构造出来的 `LumenConfig` 起作用。perf-veomni
（[`train_dit_lumen.py`](../lumen/examples/perf-veomni/train_dit_lumen.py)）只有在 `LUMEN_PATCH`
里有 `sdpa_route=` 条目或 Lumen 功能条目（`linear`、`rmsnorm_fuse`、`local_adamw`）时才构造。
所以在 perf-veomni 里：

| `LUMEN_PATCH` | `LUMEN_SDPA_ROUTE` |
|---|---|
| 有 `sdpa_route=<路由>` | 被忽略，以条目为准 |
| 有 Lumen 功能条目，没有 `sdpa_route=` | 生效 |
| 为空，或只有非 Lumen 功能条目（`vae_bf16`、`vae_conv`、`vae_conv_video`、`conv_pad_in_kernel`、`qwen_offline_fix`） | 不起作用：不构造 `LumenConfig` |

| 路由 | 实际走的 kernel | 全局副作用 |
|---|---|---|
| `torch` | PyTorch SDPA；flash、mem-efficient 或 math 由 PyTorch 选 | 无 |
| `torch_efficient` | PyTorch SDPA，关闭 flash（mem-efficient 或 math） | `enable_flash_sdp(False)`、`enable_mem_efficient_sdp(True)`、`enable_math_sdp(True)` |
| `triton_fwd` | 满足条件的调用：AITER Triton 前向，加 PyTorch mem-efficient 反向。其余调用：同 `torch_efficient` | 同 `torch_efficient` |
| `lumen` | 每个调用都走 Lumen attention 的前向和反向 | 无 |

`enable()` 会打印路由的来源，例如
`> Lumen SDPA route: sdpa_route=lumen (env LUMEN_SDPA_ROUTE)` 或
`> Lumen SDPA route: sdpa_route=triton_fwd (explicit)`。

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false}}}%%
flowchart TD
    N["sdpa_route /<br/>LUMEN_SDPA_<br/>ROUTE"] --> A{"设了？"}
    A -->|否| OLD["走旧开关<br/>（见下图）"]
    A -->|是| M{"也写了<br/>旧开关？"}
    M -->|是| ERR["ValueError"]
    M -->|否| V["优先显式<br/>sdpa_route，<br/>其次<br/>LUMEN_SDPA_<br/>ROUTE"]
    V --> R{"路由"}
    R -->|torch| T["PyTorch<br/>SDPA"]
    R -->|torch_<br/>efficient| TE["PyTorch<br/>SDPA，<br/>关闭 flash"]
    R -->|triton_fwd| Q{"满足<br/>Triton<br/>条件？"}
    Q -->|是| TR["AITER<br/>Triton 前向<br/>+ PyTorch<br/>efficient<br/>反向"]
    Q -->|否| TE
    R -->|lumen| LB{"LUMEN_ATTN_<br/>BACKEND"}
    LB -->|auto / csrc| K1["AITER<br/>csrc"]
    LB -->|triton| K2["Attention<br/>Triton<br/>Function"]
    LB -->|opus| K3["OPUS 前向<br/>+ csrc 反向"]
```

Triton 条件：无 mask、无 dropout、非 causal、无 GQA、4 维 BF16、head_dim 128、head 数相同、
序列长度至少 1024、在 CUDA 上。在 `lumen` 路由内部，`LUMEN_ATTN_KERNEL_BACKEND` 决定 kernel
的探测顺序（见 [Kernel 开关](#kernel-开关)）。

## 旧开关

行为和以前完全一样。

| 写法 | 取值 | 路由 |
|---|---|---|
| `LumenConfig(hf_attn_patch=...)` | `True` | `lumen` |
| | `False` | `torch` |
| | 不写（`None`，默认值） | 不算旧开关 |
| DeepSpeed `--hf-attn-patch` / `--no-hf-attn-patch`（默认关闭；llama2 预训练打开，llama31 关闭） | 开 / 关 | `lumen` / `torch` |
| qwen3 和 qwen3-30b FSDP `--aiter-attn` | 开 / 关 | `lumen` / `torch` |
| SDDD `quantization.training.hf_attn_patch`（spec-distill 只在 `lumen_norm`、`lumen_linear` 或 `hf_attn_patch` 打开时才构造 `LumenConfig`） | `true` / `false` | `lumen` / `torch` |
| RL 引擎 `LUMEN_DISABLE_HF_ATTN_PATCH` | `1` | `torch` |
| | 其他值或不设 | `lumen` |

只用旧开关时，`enable()` 不打印路由来源行。

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false}}}%%
flowchart TD
    S["没设<br/>新开关"] --> H & DS & QW & SD & RL
    H["hf_attn_<br/>patch"] -->|True| L1["lumen"]
    H -->|False| T1["torch"]
    DS["DeepSpeed<br/>--hf-attn-<br/>patch"] -->|开| L2["lumen"]
    DS -->|关| T2["torch"]
    QW["qwen3<br/>--aiter-attn"] -->|开| L3["lumen"]
    QW -->|关| T3["torch"]
    SD["SDDD YAML<br/>hf_attn_<br/>patch"] -->|true| L4["lumen"]
    SD -->|false| T4["torch"]
    RL["RL<br/>LUMEN_<br/>DISABLE_HF_<br/>ATTN_PATCH"] -->|其他| L5["lumen"]
    RL -->|"=1"| T5["torch"]
```

各路由的含义见[新开关](#新开关)一节的表格。

## 从 dit 开关迁移

`LumenConfig.dit_sdpa_efficient` 和 `LumenConfig.dit_sdpa_triton_forward`、`from_args` 读取的
`args.lumen_dit_sdpa_efficient` / `args.lumen_dit_sdpa_triton_forward`，以及 perf-veomni 的
`sdpa_efficient` / `attn_triton_fwd` 条目都已删除：

| 以前 | 现在 |
|---|---|
| `LumenConfig(dit_sdpa_efficient=True)` | `LumenConfig(sdpa_route="torch_efficient")` |
| `LumenConfig(dit_sdpa_efficient=True, dit_sdpa_triton_forward=True)` | `LumenConfig(sdpa_route="triton_fwd")` |
| `args.lumen_dit_sdpa_efficient` / `args.lumen_dit_sdpa_triton_forward` | `args.lumen_sdpa_route` |
| perf-veomni `LUMEN_PATCH=...,sdpa_efficient` | `LUMEN_PATCH=...,sdpa_route=torch_efficient` |
| perf-veomni `LUMEN_PATCH=...,sdpa_efficient,attn_triton_fwd` | `LUMEN_PATCH=...,sdpa_route=triton_fwd` |

迁移时，同一处调用里显式写的 `hf_attn_patch` 也要一起去掉：
`LumenConfig(hf_attn_patch=False, dit_sdpa_efficient=True)` 应改为
`LumenConfig(sdpa_route="torch_efficient")`。如果保留 `hf_attn_patch=False` 再加 `sdpa_route`，
就混用了两套开关，会报 `ValueError`。

传入已删除的名字会报错，并给出应改用的 `sdpa_route`：构造时报 `TypeError`，
`LumenConfig.from_dict` 和 `from_args`（属性不为 `None` 时）报 `ValueError`。例如：

```text
dit_sdpa_efficient: removed, use sdpa_route="torch_efficient" instead (dit_sdpa_efficient is sdpa_route="torch_efficient"; with dit_sdpa_triton_forward, sdpa_route="triton_fwd")
```

perf-veomni 遇到旧条目会停止，并给出同样的提示，例如：

```text
[lumen] LUMEN_PATCH entries ['sdpa_efficient', 'attn_triton_fwd'] were removed; use sdpa_route=triton_fwd (sdpa_efficient is sdpa_route=torch_efficient; with attn_triton_fwd, sdpa_route=triton_fwd)
```

分派和以前相同：`sdpa_route=torch_efficient` 和 `sdpa_route=triton_fwd` 调用的函数和 kernel
与它们替代的条目完全一样，只是 `enable()` 会多打一行路由来源。`hf_attn_patch=True` 加
`dit_sdpa_efficient=True` 没有替代写法：没有调用方用过它，而且它混用了两套开关。

## Kernel 开关

这些开关在路由内部选择 kernel，不属于 `sdpa_route`，也不改变走哪条路由。

| 开关 | 读取方 | 对 SDPA 路径的作用 |
|---|---|---|
| `LUMEN_ATTN_BACKEND` | `lumen` 路由（安装时读取） | kernel 族：`auto` / `csrc` / `aiter_csrc`（AITER csrc）、`triton` / `aiter_triton`（`AttentionTritonFunction`）、`opus` / `aiter_opus`（OPUS 前向，csrc 反向）；安装路由时其他值会被拒绝 |
| `LUMEN_ATTN_KERNEL_BACKEND` | Lumen attention，import 时读取 | Triton 函数内部优先探测哪些 kernel；取值为 `auto`（默认）、`csrc`、`opus`、`triton`。取 `auto` 时，`LUMEN_ATTN_BACKEND=triton` 仍会先尝试 csrc kernel |
| `LumenConfig.attn_backend` / `--lumen-attn-backend` | Lumen 的 Megatron 和 MLA attention 模块，它们不调用 `F.scaled_dot_product_attention` | 无 |
| PyTorch `torch.backends.cuda.enable_*_sdp` | PyTorch SDPA | `torch_efficient` 和 `triton_fwd` 会在整个进程里关闭 flash |

这两个环境变量是有意分开的：有些启动脚本把它们设成不同的值（例如 `LUMEN_ATTN_BACKEND=csrc`
配 `LUMEN_ATTN_KERNEL_BACKEND=triton`）。
