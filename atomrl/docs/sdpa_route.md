# SDPA route

> 中文版：[sdpa_route_cn.md](sdpa_route_cn.md)

Which kernels a `F.scaled_dot_product_attention` call runs on under Lumen is set
either by the `sdpa_route` switch or by the older switches that predate it. A run
uses one system or the other.

| | |
|---|---|
| New switch | `LumenConfig(sdpa_route=...)`, `args.lumen_sdpa_route`, `LUMEN_SDPA_ROUTE`, perf-veomni's `LUMEN_PATCH=...,sdpa_route=<route>` |
| Old switches | `hf_attn_patch` and the options built on it, the RL engine's `LUMEN_DISABLE_HF_ATTN_PATCH` |
| Code | [`atomrl/lumen/sdpa_switches.py`](../atomrl/lumen/sdpa_switches.py), [`atomrl/lumen/config.py`](../atomrl/lumen/config.py) |
| Tests | [`tests/unit/test_lumen_sdpa_switches.py`](../tests/unit/test_lumen_sdpa_switches.py) |

## Routes at a glance

| Route | Old-switch spelling of the same route | Kernels |
|---|---|---|
| `torch` | `hf_attn_patch=False`; DeepSpeed `--no-hf-attn-patch` (or the default, off); qwen3 without `--aiter-attn`; SDDD `hf_attn_patch: false`; RL `LUMEN_DISABLE_HF_ATTN_PATCH=1` | PyTorch SDPA; PyTorch picks flash, mem-efficient or math |
| `lumen` | `hf_attn_patch=True`; DeepSpeed `--hf-attn-patch`; qwen3 `--aiter-attn`; SDDD `hf_attn_patch: true`; RL with `LUMEN_DISABLE_HF_ATTN_PATCH` not set (or set to anything but `1`) | Lumen attention, forward and backward; `LUMEN_ATTN_BACKEND` picks the kernel family, see [Kernel switches](#kernel-switches) for the probe order |
| `torch_efficient` | none (it was `dit_sdpa_efficient`, now removed) | PyTorch SDPA with flash off (mem-efficient or math) |
| `triton_fwd` | none (it was `dit_sdpa_efficient` + `dit_sdpa_triton_forward`, now removed) | Qualifying calls: AITER's Triton forward with PyTorch's efficient backward; others as `torch_efficient` (conditions under [The new switch](#the-new-switch)) |

This lines the two systems up by route; it does not let you mix them: a run uses one
system, and old and new switches together raise `ValueError`. `hf_attn_patch` not given
(`None`) is not an old switch; with nothing set the route is `torch`. In the RL engine
`LUMEN_SDPA_ROUTE` takes only `torch` and `lumen`.

## One system or the other

- If `sdpa_route` (constructor or `args.lumen_sdpa_route`) or `LUMEN_SDPA_ROUTE` is set,
  the new switch decides.
- Otherwise the old switches decide.
- An old switch set together with the new switch is a `ValueError`, even when both
  name the same route. Old switches are: `hf_attn_patch` given as `True` or `False`
  (not given is `None`) and the RL engine's `LUMEN_DISABLE_HF_ATTN_PATCH=1`.

`LumenConfig.sdpa_route_source` tells which decided: `sdpa_route`, `env`, `legacy`
(old switches) or `default` (nothing set; `torch`).

The errors:

```text
LUMEN_SDPA_ROUTE=lumen and hf_attn_patch=False: use either the sdpa_route switch or the old switches, not both; unset LUMEN_SDPA_ROUTE, or stop passing hf_attn_patch (DeepSpeed --hf-attn-patch / --no-hf-attn-patch, qwen3 --aiter-attn and SDDD quantization.training.hf_attn_patch always pass it)
sdpa_route='lumen' and hf_attn_patch=True: use either the sdpa_route switch or the old switches, not both; pass only one of sdpa_route and hf_attn_patch
LUMEN_SDPA_ROUTE=torch and LUMEN_DISABLE_HF_ATTN_PATCH=1: use either the sdpa_route switch or the old switches, not both; unset LUMEN_DISABLE_HF_ATTN_PATCH (the GRPO / DAPO images set it with ENV, and run_grpo.sh / run_grpo_dsv4.sh / run_dapo.sh export it), or unset LUMEN_SDPA_ROUTE
```

Entry points where setting `LUMEN_SDPA_ROUTE` is therefore an error (when they build a
`LumenConfig` at all: SDDD only with `lumen_norm`, `lumen_linear` or `hf_attn_patch` on,
the qwen3-30b pretraining only with some Lumen feature on; otherwise the variable has
no effect there):

| Entry point | Why | Fix |
|---|---|---|
| DeepSpeed llama2 / llama31 pretraining | the parser always sets `hf_attn_patch` (`--hf-attn-patch` / `--no-hf-attn-patch`) | unset `LUMEN_SDPA_ROUTE` |
| qwen3 / qwen3-30b FSDP examples | `hf_attn_patch=args.aiter_attn` is always passed | unset `LUMEN_SDPA_ROUTE` |
| SDDD (spec-distill) | `quantization.training.hf_attn_patch` is passed as a bool | unset `LUMEN_SDPA_ROUTE` |
| RL engine in the GRPO / DAPO images and scripts | `ENV LUMEN_DISABLE_HF_ATTN_PATCH=1` in the images; `run_grpo.sh`, `run_grpo_dsv4.sh` and `run_dapo.sh` export it too | unset one of the two variables (edit the script for the second) |

## The new switch

| Spelling | Values | Not set |
|---|---|---|
| `LumenConfig(sdpa_route=...)` | `torch`, `torch_efficient`, `triton_fwd`, `lumen` (case-insensitive; blank is not set) | `None` |
| `args.lumen_sdpa_route`, read by `LumenConfig.from_args` (no parser defines a flag for it yet) | same | — |
| `LUMEN_SDPA_ROUTE` | same; any other value is a `ValueError` | — |
| perf-veomni `LUMEN_PATCH=...,sdpa_route=<route>` ([`ladder.sh`](../lumen/examples/perf-veomni/ladder.sh): L4 `torch_efficient`, L5 and up `triton_fwd`) | same; passed as `LumenConfig(sdpa_route=...)` | — |

An explicit `sdpa_route` wins over `LUMEN_SDPA_ROUTE`; a set `LUMEN_SDPA_ROUTE` is
still checked and an invalid value is an error. In the RL engine
`LUMEN_SDPA_ROUTE` takes only `torch` or `lumen` and decides both the patch installed
when the model loads and `LumenConfig`.

`LUMEN_SDPA_ROUTE` only reaches a `LumenConfig` that is built. perf-veomni
([`train_dit_lumen.py`](../lumen/examples/perf-veomni/train_dit_lumen.py)) builds one
only when `LUMEN_PATCH` has a `sdpa_route=` entry or a Lumen feature entry (`linear`,
`rmsnorm_fuse`, `local_adamw`). So in perf-veomni:

| `LUMEN_PATCH` | `LUMEN_SDPA_ROUTE` |
|---|---|
| has `sdpa_route=<route>` | ignored; the entry wins |
| has a Lumen feature entry, no `sdpa_route=` | applies |
| empty, or only entries that are not Lumen features (`vae_bf16`, `vae_conv`, `vae_conv_video`, `conv_pad_in_kernel`, `qwen_offline_fix`) | no effect: no `LumenConfig` is built |

| Route | Kernels | Process-wide side effect |
|---|---|---|
| `torch` | PyTorch SDPA; PyTorch picks flash, mem-efficient or math | none |
| `torch_efficient` | PyTorch SDPA with flash off (mem-efficient or math) | `enable_flash_sdp(False)`, `enable_mem_efficient_sdp(True)`, `enable_math_sdp(True)` |
| `triton_fwd` | Qualifying calls: AITER's Triton forward with PyTorch's mem-efficient backward. Other calls: as `torch_efficient` | as `torch_efficient` |
| `lumen` | Every call on Lumen attention, forward and backward | none |

`enable()` logs where the route came from, for example
`> Lumen SDPA route: sdpa_route=lumen (env LUMEN_SDPA_ROUTE)` or
`> Lumen SDPA route: sdpa_route=triton_fwd (explicit)`.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false}}}%%
flowchart TD
    N["sdpa_route /<br/>LUMEN_SDPA_<br/>ROUTE"] --> A{"set?"}
    A -->|no| OLD["old switches<br/>(next chart)"]
    A -->|yes| M{"old switch<br/>too?"}
    M -->|yes| ERR["ValueError"]
    M -->|no| V["sdpa_route<br/>if given,<br/>else<br/>LUMEN_SDPA_<br/>ROUTE"]
    V --> R{"route"}
    R -->|torch| T["PyTorch<br/>SDPA"]
    R -->|torch_<br/>efficient| TE["PyTorch<br/>SDPA,<br/>flash off"]
    R -->|triton_fwd| Q{"Triton<br/>case?"}
    Q -->|yes| TR["AITER<br/>Triton fwd<br/>+ PyTorch<br/>eff. bwd"]
    Q -->|no| TE
    R -->|lumen| LB{"LUMEN_ATTN_<br/>BACKEND"}
    LB -->|auto / csrc| K1["AITER<br/>csrc"]
    LB -->|triton| K2["Attention<br/>Triton<br/>Function"]
    LB -->|opus| K3["OPUS fwd<br/>+ csrc bwd"]
```

The Triton case: no mask, no dropout, not causal, no GQA, 4-D BF16, head dim 128, equal head counts, at least 1024 tokens, CUDA. Inside `lumen`, `LUMEN_ATTN_KERNEL_BACKEND` sets the kernel probe order ([Kernel switches](#kernel-switches)).

## The old switches

They behave exactly as before.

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

With only old switches, `enable()` logs no route line.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false}}}%%
flowchart TD
    S["no new<br/>switch set"] --> H & DS & QW & SD & RL
    H["hf_attn_<br/>patch"] -->|True| L1["lumen"]
    H -->|False| T1["torch"]
    DS["DeepSpeed<br/>--hf-attn-<br/>patch"] -->|on| L2["lumen"]
    DS -->|off| T2["torch"]
    QW["qwen3<br/>--aiter-attn"] -->|on| L3["lumen"]
    QW -->|off| T3["torch"]
    SD["SDDD YAML<br/>hf_attn_<br/>patch"] -->|true| L4["lumen"]
    SD -->|false| T4["torch"]
    RL["RL<br/>LUMEN_<br/>DISABLE_HF_<br/>ATTN_PATCH"] -->|other| L5["lumen"]
    RL -->|"=1"| T5["torch"]
```

The routes are the ones in the table under [The new switch](#the-new-switch).

## Migrating from the dit switches

`LumenConfig.dit_sdpa_efficient` and `LumenConfig.dit_sdpa_triton_forward`, the
`from_args` attributes `args.lumen_dit_sdpa_efficient` /
`args.lumen_dit_sdpa_triton_forward`, and perf-veomni's `sdpa_efficient` /
`attn_triton_fwd` entries are gone:

| Before | Now |
|---|---|
| `LumenConfig(dit_sdpa_efficient=True)` | `LumenConfig(sdpa_route="torch_efficient")` |
| `LumenConfig(dit_sdpa_efficient=True, dit_sdpa_triton_forward=True)` | `LumenConfig(sdpa_route="triton_fwd")` |
| `args.lumen_dit_sdpa_efficient` / `args.lumen_dit_sdpa_triton_forward` | `args.lumen_sdpa_route` |
| perf-veomni `LUMEN_PATCH=...,sdpa_efficient` | `LUMEN_PATCH=...,sdpa_route=torch_efficient` |
| perf-veomni `LUMEN_PATCH=...,sdpa_efficient,attn_triton_fwd` | `LUMEN_PATCH=...,sdpa_route=triton_fwd` |

When migrating, also drop an explicit `hf_attn_patch` from the same call:
`LumenConfig(hf_attn_patch=False, dit_sdpa_efficient=True)` becomes
`LumenConfig(sdpa_route="torch_efficient")`. Keeping `hf_attn_patch=False` next to
`sdpa_route` mixes the two switch systems and raises `ValueError`.

Passing the removed names is an error that names the `sdpa_route` to use: `TypeError`
from the constructor, `ValueError` from `LumenConfig.from_dict` and from `from_args`
(when an attribute is not `None`). For example:

```text
dit_sdpa_efficient: removed, use sdpa_route="torch_efficient" instead (dit_sdpa_efficient is sdpa_route="torch_efficient"; with dit_sdpa_triton_forward, sdpa_route="triton_fwd")
```

perf-veomni stops on the old entries with the same advice, for example:

```text
[lumen] LUMEN_PATCH entries ['sdpa_efficient', 'attn_triton_fwd'] were removed; use sdpa_route=triton_fwd (sdpa_efficient is sdpa_route=torch_efficient; with attn_triton_fwd, sdpa_route=triton_fwd)
```

Dispatch is the same as before: `sdpa_route=torch_efficient` and `sdpa_route=triton_fwd`
call the same functions and kernels as the entries they replace, and `enable()` adds the
route line. `hf_attn_patch=True` with `dit_sdpa_efficient=True` has no replacement: no
caller used it, and it is a mix of the two systems.

## Kernel switches

These choose kernels inside a route. They are not part of `sdpa_route` and do not
change which route is taken.

| Switch | Read by | Effect on the SDPA path |
|---|---|---|
| `LUMEN_ATTN_BACKEND` | the `lumen` route, when it is installed | kernel family: `auto` / `csrc` / `aiter_csrc` (AITER csrc), `triton` / `aiter_triton` (`AttentionTritonFunction`), `opus` / `aiter_opus` (OPUS forward, csrc backward); other values are refused when the route is installed |
| `LUMEN_ATTN_KERNEL_BACKEND` | Lumen attention, at import | which kernels the Triton function probes first; values `auto` (default), `csrc`, `opus`, `triton`. With `auto`, `LUMEN_ATTN_BACKEND=triton` still tries the csrc kernel first |
| `LumenConfig.attn_backend` / `--lumen-attn-backend` | Lumen's Megatron and MLA attention modules, which do not call `F.scaled_dot_product_attention` | none |
| PyTorch `torch.backends.cuda.enable_*_sdp` | PyTorch SDPA | `torch_efficient` and `triton_fwd` turn flash off for the whole process |

The two environment variables are separate on purpose: some launch scripts set them to
different values (for example `LUMEN_ATTN_BACKEND=csrc` with
`LUMEN_ATTN_KERNEL_BACKEND=triton`).
