# SDPA route

Which kernels a `F.scaled_dot_product_attention` call runs on under Lumen is set by
one switch, `sdpa_route`, or by the older switches that predate it. The two are
alternatives: a run uses one or the other, and mixing them is an error.

| | |
|---|---|
| New switch | `LumenConfig(sdpa_route=...)`, `args.lumen_sdpa_route`, `LUMEN_SDPA_ROUTE` |
| Old switches | `hf_attn_patch` and the spellings built on it, the RL engine's `LUMEN_DISABLE_HF_ATTN_PATCH`, perf-veomni's `sdpa_efficient` / `attn_triton_fwd` entries |
| Code | [`atomrl/lumen/sdpa_switches.py`](../atomrl/lumen/sdpa_switches.py), [`atomrl/lumen/config.py`](../atomrl/lumen/config.py) |
| Tests | [`tests/unit/test_lumen_sdpa_switches.py`](../tests/unit/test_lumen_sdpa_switches.py) |

## Routes

| Route | Kernels | Process-wide side effect |
|---|---|---|
| `torch` (default) | PyTorch SDPA; PyTorch picks flash, mem-efficient or math | none |
| `torch_efficient` | PyTorch SDPA with flash off (mem-efficient or math) | `enable_flash_sdp(False)` |
| `triton_fwd` | Qualifying calls: AITER's Triton forward with PyTorch's mem-efficient backward. Other calls: as `torch_efficient` | as `torch_efficient` |
| `lumen` | Every call on Lumen attention, forward and backward; the kernels are chosen by `LUMEN_ATTN_BACKEND` and `LUMEN_ATTN_KERNEL_BACKEND` ([below](#kernel-switches)) | none |

A call qualifies for the Triton forward when it has no mask, no dropout, is not causal,
has no GQA, is 4-D BF16 with head dim 128 and equal head counts, is at least 1024
tokens long, and runs on CUDA.

## The new switch

| Spelling | Values | When not set |
|---|---|---|
| `LumenConfig(sdpa_route=...)` | `torch`, `torch_efficient`, `triton_fwd`, `lumen` (case-insensitive; blank is not set) | `None` |
| `args.lumen_sdpa_route`, read by `LumenConfig.from_args` (no parser defines a flag for it yet) | same | — |
| `LUMEN_SDPA_ROUTE` | same; any other value is a `ValueError` | — |

An explicit `sdpa_route` wins over `LUMEN_SDPA_ROUTE`.

## The old switches

| Spelling | Value | Route |
|---|---|---|
| `LumenConfig(hf_attn_patch=...)` | `True` | `lumen` |
| | `False` | `torch` |
| | not given (`None`, the default) | not an old switch |
| DeepSpeed `--hf-attn-patch` / `--no-hf-attn-patch` (default off; the llama2 pretrain turns it on, llama31 off) | on / off | `lumen` / `torch` |
| qwen3 and qwen3-30b FSDP `--aiter-attn` | on / off | `lumen` / `torch` |
| SDDD `quantization.training.hf_attn_patch` | `true` / `false` | `lumen` / `torch` |
| RL engine `LUMEN_DISABLE_HF_ATTN_PATCH` | `1` | `torch` |
| | anything else, or not set | `lumen` |
| perf-veomni `LUMEN_PATCH` | neither entry | `torch` (not an old switch) |
| | `sdpa_efficient` | `torch_efficient` |
| | `sdpa_efficient,attn_triton_fwd` | `triton_fwd` |
| | `attn_triton_fwd` alone | refused (`attn_triton_fwd` keeps the efficient backward) |

DeepSpeed, the qwen3 examples and SDDD always pass `hf_attn_patch` as `True` or `False`,
so they always use the old switches. So does the RL engine unless `LUMEN_SDPA_ROUTE`
is set.

`hf_attn_patch=True` together with `sdpa_efficient` (Lumen attention with flash off)
is refused.

## Which switch decides

| Set | Route | `LumenConfig.sdpa_route_source` |
|---|---|---|
| `sdpa_route` or `LUMEN_SDPA_ROUTE`, and no old switch | `sdpa_route` if given, else `LUMEN_SDPA_ROUTE` | `sdpa_route` / `env` |
| `sdpa_route` or `LUMEN_SDPA_ROUTE`, and any old switch (`hf_attn_patch` `True` or `False`, perf-veomni's entries, RL `LUMEN_DISABLE_HF_ATTN_PATCH=1`), even one naming the same route | `ValueError` that names what to remove | — |
| Only old switches | the old switches' route (table above) | `legacy` |
| Nothing | `torch` | `default` |

- **RL engine.** Without `LUMEN_SDPA_ROUTE`, the Lumen route is on unless
  `LUMEN_DISABLE_HF_ATTN_PATCH=1`, both for the patch installed when the model loads and
  for `LumenConfig`. With `LUMEN_SDPA_ROUTE` set, it decides both, and takes only
  `torch` or `lumen`. The GRPO and DAPO images set `ENV LUMEN_DISABLE_HF_ATTN_PATCH=1`;
  unset it there before setting `LUMEN_SDPA_ROUTE`.
- **Entry points that always pass `hf_attn_patch`** (DeepSpeed, the qwen3 examples, SDDD)
  refuse `LUMEN_SDPA_ROUTE`; unset the variable for them.
- **When it is read.** `LumenConfig.enable()` resolves the route from the fields as they
  are when it runs; construction already checks them.
- **Logs.** With the new switch, `enable()` logs where the route came from:
  `> Lumen SDPA route: sdpa_route=lumen (explicit)` or
  `> Lumen SDPA route: sdpa_route=lumen (env LUMEN_SDPA_ROUTE)`. The old switches log no
  such line. The `> LumenConfig enabled (...)` summary names the route as the old
  switches did (`hf_attn_patch`, `dit_sdpa_efficient`, `dit_sdpa_triton_forward`).

```mermaid
flowchart TD
    A["LumenConfig.enable()"] --> N{"sdpa_route or LUMEN_SDPA_ROUTE set?"}
    N -->|"yes"| M{"any old switch set too?"}
    M -->|"yes"| ERR["ValueError: use one or the other"]
    M -->|"no"| NR["sdpa_route, else LUMEN_SDPA_ROUTE"]
    N -->|"no"| O{"old switches"}
    O -->|"hf_attn_patch=True"| OL["lumen"]
    O -->|"hf_attn_patch=False"| OT["torch"]
    O -->|"perf-veomni entries"| OP["sdpa_efficient: torch_efficient<br/>+ attn_triton_fwd: triton_fwd"]
    O -->|"RL LUMEN_DISABLE_HF_ATTN_PATCH"| OR["=1: torch<br/>otherwise: lumen"]
    O -->|"none"| OD["torch (default)"]
    NR --> R{"route"}
    OL --> R
    OT --> R
    OP --> R
    OR --> R
    OD --> R
    R -->|torch| T["PyTorch SDPA"]
    R -->|torch_efficient| TE["PyTorch SDPA, flash off"]
    R -->|triton_fwd| Q{"call qualifies?"}
    Q -->|yes| TR["AITER Triton forward<br/>+ PyTorch efficient backward"]
    Q -->|no| TE
    R -->|lumen| LB{"LUMEN_ATTN_BACKEND"}
    LB -->|"auto / csrc / aiter_csrc"| K1["AITER csrc path"]
    LB -->|"triton / aiter_triton"| K2["AttentionTritonFunction"]
    LB -->|"opus / aiter_opus"| K3["OPUS forward + csrc backward"]
    K1 --> P["LUMEN_ATTN_KERNEL_BACKEND:<br/>kernel probe order"]
    K2 --> P
```

## Migrating from the dit switches

`LumenConfig.dit_sdpa_efficient` and `LumenConfig.dit_sdpa_triton_forward`, and the
`from_args` attributes `args.lumen_dit_sdpa_efficient` / `args.lumen_dit_sdpa_triton_forward`,
are gone:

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

`hf_attn_patch=True` with `dit_sdpa_efficient=True` has no replacement: no caller used
it.

## Kernel switches

These choose kernels inside a route; they are not part of `sdpa_route` and do not
change which route is taken.

| Switch | Reads | Effect on the SDPA path |
|---|---|---|
| `LUMEN_ATTN_BACKEND` | the `lumen` route, when it is installed | kernel family: `auto` / `csrc` / `aiter_csrc` (AITER csrc), `triton` / `aiter_triton` (`AttentionTritonFunction`), `opus` / `aiter_opus` (OPUS forward, csrc backward); other values are refused when the route is installed |
| `LUMEN_ATTN_KERNEL_BACKEND` | Lumen attention, at import | probe order inside the Triton function: `auto` (default), `csrc`, `opus`, `triton`. With the default, `LUMEN_ATTN_BACKEND=triton` still tries the csrc kernel first |
| `LumenConfig.attn_backend` / `--lumen-attn-backend` | Lumen's Megatron and MLA attention modules, which do not call `F.scaled_dot_product_attention` | none |
| PyTorch `torch.backends.cuda.enable_*_sdp` | PyTorch SDPA | `torch_efficient` and `triton_fwd` turn flash off for the whole process |

The two environment variables are separate on purpose: some launch scripts set them
to different values (for example `LUMEN_ATTN_BACKEND=csrc` with
`LUMEN_ATTN_KERNEL_BACKEND=triton`).
