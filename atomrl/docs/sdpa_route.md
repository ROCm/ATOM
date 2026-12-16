# SDPA route

Which kernels a `F.scaled_dot_product_attention` call runs on under Lumen is set
either by the `sdpa_route` switch or by the older switches that predate it. A run
uses one system or the other.

| | |
|---|---|
| New switch | `LumenConfig(sdpa_route=...)`, `args.lumen_sdpa_route`, `LUMEN_SDPA_ROUTE` |
| Old switches | `hf_attn_patch` and the options built on it, the RL engine's `LUMEN_DISABLE_HF_ATTN_PATCH`, perf-veomni's `sdpa_efficient` / `attn_triton_fwd` entries |
| Code | [`atomrl/lumen/sdpa_switches.py`](../atomrl/lumen/sdpa_switches.py), [`atomrl/lumen/config.py`](../atomrl/lumen/config.py) |
| Tests | [`tests/unit/test_lumen_sdpa_switches.py`](../tests/unit/test_lumen_sdpa_switches.py) |

## One system or the other

- If `sdpa_route` (constructor or `args.lumen_sdpa_route`) or `LUMEN_SDPA_ROUTE` is set,
  the new switch decides.
- Otherwise the old switches decide.
- An old switch set together with the new switch is a `ValueError`, even when both
  name the same route. Old switches are: `hf_attn_patch` given as `True` or `False`
  (not given is `None`), perf-veomni's `sdpa_efficient` / `attn_triton_fwd` entries, and
  the RL engine's `LUMEN_DISABLE_HF_ATTN_PATCH=1`.

`LumenConfig.sdpa_route_source` tells which decided: `sdpa_route`, `env`, `legacy`
(old switches) or `default` (nothing set; `torch`).

The errors:

```text
LUMEN_SDPA_ROUTE=lumen and hf_attn_patch=False: use either the sdpa_route switch or the old switches, not both; unset LUMEN_SDPA_ROUTE, or stop passing hf_attn_patch (DeepSpeed --hf-attn-patch / --no-hf-attn-patch, qwen3 --aiter-attn and SDDD quantization.training.hf_attn_patch always pass it)
sdpa_route='lumen' and hf_attn_patch=True: use either the sdpa_route switch or the old switches, not both; pass only one of sdpa_route and hf_attn_patch
LUMEN_SDPA_ROUTE=lumen and perf-veomni LUMEN_PATCH entries (torch_efficient): use either the sdpa_route switch or the old switches, not both; unset LUMEN_SDPA_ROUTE, or drop sdpa_efficient / attn_triton_fwd from LUMEN_PATCH
LUMEN_SDPA_ROUTE=torch and LUMEN_DISABLE_HF_ATTN_PATCH=1: use either the sdpa_route switch or the old switches, not both; unset LUMEN_DISABLE_HF_ATTN_PATCH (the GRPO / DAPO images set it with ENV), or unset LUMEN_SDPA_ROUTE
```

Entry points where setting `LUMEN_SDPA_ROUTE` is therefore an error:

| Entry point | Why | Fix |
|---|---|---|
| DeepSpeed llama2 / llama31 pretraining | the parser always sets `hf_attn_patch` (`--hf-attn-patch` / `--no-hf-attn-patch`) | unset `LUMEN_SDPA_ROUTE` |
| qwen3 / qwen3-30b FSDP examples | `hf_attn_patch=args.aiter_attn` is always passed | unset `LUMEN_SDPA_ROUTE` |
| SDDD (spec-distill) | `quantization.training.hf_attn_patch` is passed as a bool | unset `LUMEN_SDPA_ROUTE` |
| RL engine in the GRPO / DAPO images | `ENV LUMEN_DISABLE_HF_ATTN_PATCH=1` | unset one of the two variables |
| perf-veomni with `sdpa_efficient` / `attn_triton_fwd` | the entries are old switches | unset `LUMEN_SDPA_ROUTE` or drop the entries |

## The new switch

| Spelling | Values | Not set |
|---|---|---|
| `LumenConfig(sdpa_route=...)` | `torch`, `torch_efficient`, `triton_fwd`, `lumen` (case-insensitive; blank is not set) | `None` |
| `args.lumen_sdpa_route`, read by `LumenConfig.from_args` (no parser defines a flag for it yet) | same | — |
| `LUMEN_SDPA_ROUTE` | same; any other value is a `ValueError` | — |

An explicit `sdpa_route` wins over `LUMEN_SDPA_ROUTE`. In the RL engine
`LUMEN_SDPA_ROUTE` takes only `torch` or `lumen` and decides both the patch installed
when the model loads and `LumenConfig`.

| Route | Kernels | Process-wide side effect |
|---|---|---|
| `torch` | PyTorch SDPA; PyTorch picks flash, mem-efficient or math | none |
| `torch_efficient` | PyTorch SDPA with flash off (mem-efficient or math) | `enable_flash_sdp(False)` |
| `triton_fwd` | Qualifying calls: AITER's Triton forward with PyTorch's mem-efficient backward. Other calls: as `torch_efficient` | as `torch_efficient` |
| `lumen` | Every call on Lumen attention, forward and backward | none |

`enable()` logs where the route came from, for example
`> Lumen SDPA route: sdpa_route=lumen (env LUMEN_SDPA_ROUTE)` or
`> Lumen SDPA route: sdpa_route=triton_fwd (explicit)`.

```mermaid
flowchart TD
    S{"sdpa_route given?"} -->|yes| V["sdpa_route"]
    S -->|no| E["LUMEN_SDPA_ROUTE"]
    V --> R{"route"}
    E --> R
    R -->|torch| T["PyTorch SDPA"]
    R -->|torch_efficient| TE["PyTorch SDPA, flash off"]
    R -->|triton_fwd| Q{"no mask, no dropout, not causal, no GQA,<br/>4-D BF16, head dim 128, equal heads,<br/>at least 1024 tokens, CUDA?"}
    Q -->|yes| TR["AITER Triton forward<br/>+ PyTorch efficient backward"]
    Q -->|no| TE
    R -->|lumen| LB{"LUMEN_ATTN_BACKEND"}
    LB -->|"auto / csrc / aiter_csrc"| K1["AITER csrc path"]
    LB -->|"triton / aiter_triton"| K2["AttentionTritonFunction"]
    LB -->|"opus / aiter_opus"| K3["OPUS forward + csrc backward"]
    K1 --> P["LUMEN_ATTN_KERNEL_BACKEND:<br/>kernel probe order"]
    K2 --> P
```

## The old switches

They behave as they always did; nothing about them changed except the refusal of
`hf_attn_patch` with `sdpa_efficient` (below) and the dit fields being gone.

| Spelling | Value | Route |
|---|---|---|
| `LumenConfig(hf_attn_patch=...)` | `True` | `lumen` |
| | `False` | `torch` |
| | not given (`None`, the default) | not an old switch |
| DeepSpeed `--hf-attn-patch` / `--no-hf-attn-patch` (default off; the llama2 pretraining turns it on, llama31 off) | on / off | `lumen` / `torch` |
| qwen3 and qwen3-30b FSDP `--aiter-attn` | on / off | `lumen` / `torch` |
| SDDD `quantization.training.hf_attn_patch` (spec-distill builds a `LumenConfig` only when `lumen_norm`, `lumen_linear` or `hf_attn_patch` is on) | `true` / `false` | `lumen` / `torch` |
| RL engine `LUMEN_DISABLE_HF_ATTN_PATCH` | `1` | `torch` |
| | anything else, or not set | `lumen` |
| perf-veomni `LUMEN_PATCH` | neither entry | `torch` (not an old switch) |
| | `sdpa_efficient` | `torch_efficient` |
| | `sdpa_efficient,attn_triton_fwd` | `triton_fwd` |
| | `attn_triton_fwd` alone | refused: `attn_triton_fwd` keeps the efficient backward |

`hf_attn_patch=True` together with `sdpa_efficient` (Lumen attention with flash off) is
refused. With only old switches, `enable()` logs no route line.

```mermaid
flowchart TD
    H["LumenConfig(hf_attn_patch=...)"] -->|True| L["lumen"]
    H -->|False| T["torch"]
    DS["DeepSpeed --hf-attn-patch / --no-hf-attn-patch"] -->|on| L
    DS -->|off| T
    QW["qwen3 --aiter-attn"] -->|on| L
    QW -->|off| T
    SD["SDDD quantization.training.hf_attn_patch"] -->|true| L
    SD -->|false| T
    RL["RL LUMEN_DISABLE_HF_ATTN_PATCH"] -->|"=1"| T
    RL -->|"otherwise"| L
    PV["perf-veomni LUMEN_PATCH"] -->|"sdpa_efficient"| TE["torch_efficient"]
    PV -->|"sdpa_efficient,attn_triton_fwd"| TR["triton_fwd"]
    PV -->|"neither"| T
```

The routes are the ones in the table under [The new switch](#the-new-switch).

## Migrating from the dit switches

`LumenConfig.dit_sdpa_efficient` and `LumenConfig.dit_sdpa_triton_forward`, and the
`from_args` attributes `args.lumen_dit_sdpa_efficient` /
`args.lumen_dit_sdpa_triton_forward`, are gone:

| Before | Now |
|---|---|
| `LumenConfig(dit_sdpa_efficient=True)` | `LumenConfig(sdpa_route="torch_efficient")` |
| `LumenConfig(dit_sdpa_efficient=True, dit_sdpa_triton_forward=True)` | `LumenConfig(sdpa_route="triton_fwd")` |
| `args.lumen_dit_sdpa_efficient` / `args.lumen_dit_sdpa_triton_forward` | `args.lumen_sdpa_route` |
| perf-veomni `LUMEN_PATCH=...,sdpa_efficient[,attn_triton_fwd]` | unchanged |

Passing the removed names is an error that names the `sdpa_route` to use: `TypeError`
from the constructor, `ValueError` from `LumenConfig.from_dict` and from `from_args`
(when an attribute is not `None`). For example:

```text
dit_sdpa_efficient: removed, use sdpa_route="torch_efficient" instead (dit_sdpa_efficient is sdpa_route="torch_efficient"; with dit_sdpa_triton_forward, sdpa_route="triton_fwd")
```

`hf_attn_patch=True` with `dit_sdpa_efficient=True` has no replacement: no caller used it.

## Kernel switches

These choose kernels inside a route. They are not part of `sdpa_route` and do not
change which route is taken.

| Switch | Read by | Effect on the SDPA path |
|---|---|---|
| `LUMEN_ATTN_BACKEND` | the `lumen` route, when it is installed | kernel family: `auto` / `csrc` / `aiter_csrc` (AITER csrc), `triton` / `aiter_triton` (`AttentionTritonFunction`), `opus` / `aiter_opus` (OPUS forward, csrc backward); other values are refused when the route is installed |
| `LUMEN_ATTN_KERNEL_BACKEND` | Lumen attention, at import | probe order inside the Triton function: `auto` (default), `csrc`, `opus`, `triton`. With the default, `LUMEN_ATTN_BACKEND=triton` still tries the csrc kernel first |
| `LumenConfig.attn_backend` / `--lumen-attn-backend` | Lumen's Megatron and MLA attention modules, which do not call `F.scaled_dot_product_attention` | none |
| PyTorch `torch.backends.cuda.enable_*_sdp` | PyTorch SDPA | `torch_efficient` and `triton_fwd` turn flash off for the whole process |

The two environment variables are separate on purpose: some launch scripts set them to
different values (for example `LUMEN_ATTN_BACKEND=csrc` with
`LUMEN_ATTN_KERNEL_BACKEND=triton`).
