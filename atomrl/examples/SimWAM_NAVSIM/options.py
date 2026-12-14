# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The optimization switches of this example: the ``LUMEN_PATCH`` list, as in FlowGRPO.

``LUMEN_PATCH`` names patches, ``,`` or ``:`` separated. ``default`` (also when it is unset),
``bitexact`` and ``none`` stand for the lists in ``PRESETS``, and ``-name`` removes a patch named
before it: ``LUMEN_PATCH=default:-cuda_graph`` is the default without CUDA graphs. Lumen entries
become ``LumenConfig`` arguments (``lumen_kwargs``, applied by ``plugin.enable_lumen``); the others
are the patches of this directory (``on``).
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

_OFF = {"", "0", "false", "none", "off"}

# Lumen entries besides LumenConfig's off-by-default switches, which are accepted by name
LUMEN_ATTN = "hf_attn_patch"
# dit_sdpa_efficient="aiter_backward"; with it, this example's attention entry (attention.py) drops
# the masks it declares all True, so the DiT route takes those calls
ENTRY_ATTN = ("aiter_backward",)
# entries that are gone, with what replaces them
RETIRED = {
    "drop_true_masks": "it is part of aiter_backward now (dit_sdpa_efficient='aiter_backward'): "
    "list aiter_backward instead",
}
LUMEN_NORM_CLASS = "layernorm_class"

# bit-identical to the same run without them
EXACT = (
    "lora_seed",  # seeds every RNG (plus rank) with the config's seed before LoRA A is drawn
    "ref_cache",
    "lean_attn",
    "cuda_graph",
    "kv_slot",
    "batched_logp",
    "shared_kv",
    "kv_slot_train",
    "xattn_grouped",
    "pdm_workers",  # PDM_WORKERS workers; without it, serial scoring
    "pdm_prefetch",
    "overlap_reward",
    "fused_lora",
    "manual_dp",  # without it, DeepSpeed ZeRO-1
    "train_graph",
    "train_grad_flat",
)
# faster, not bit-identical
INEXACT = (
    "batched_gemm",
    "batched_logp_nograd",
    "prefill_graph",
    "xattn_kv",
    "aiter_rmsnorm",
)
# checks the lean attention, the no-grad graphs and the training graphs against eager on every call
DEBUG = ("verify",)
PATCHES = EXACT + INEXACT + DEBUG

PDM_WORKERS = 8

PRESETS = {
    "none": (),
    # bit-identical to LUMEN_PATCH=none:hf_attn_patch
    "bitexact": (LUMEN_ATTN, *EXACT),
    "default": (
        LUMEN_ATTN,
        "aiter_backward",
        LUMEN_NORM_CLASS,
        "aiter_conv",
        *EXACT,
        *INEXACT,
    ),
}

# switches that need batched_logp: the training graphs capture one forward per backward, and without the
# batched call each backward follows several forwards that overwrite the activations it reads (wrong
# gradients, then NaN log-probs); the other two only act inside the batched call
NEEDS_BATCHED_LOGP = ("train_graph", "batched_gemm", "batched_logp_nograd")

_RESOLVED = {}


def lumen_fields() -> set[str]:
    """The ``LumenConfig`` switches that default to off, accepted by name (``True``)."""
    import dataclasses

    from atomrl.lumen.config import LumenConfig

    return {f.name for f in dataclasses.fields(LumenConfig) if f.default is False}


def _check_dependencies(on) -> None:
    """Refuse switch combinations that run but train wrongly, instead of changing them silently."""
    if not on("batched_logp"):
        bad = [k for k in NEEDS_BATCHED_LOGP if on(k)]
        if bad:
            drop = ":".join(f"-{k}" for k in bad)
            raise ValueError(
                f"batched_logp is off, so {', '.join(bad)} must be off too (LUMEN_PATCH ...:{drop})"
            )
    if on("batched_gemm") != on("batched_logp_nograd"):
        # one GEMM over the steps only in training makes the rollout's log-probs differ from the update's
        raise ValueError(
            "batched_gemm and batched_logp_nograd must be listed together or not at all"
        )


def resolve(spec: str | None) -> dict:
    """The patches a ``LUMEN_PATCH`` value names, and the ``LumenConfig`` arguments of its Lumen entries.

    Returns ``{"entries": [every listed name], "patches": [the patches of this directory],
    "lumen": {LumenConfig argument: value}}``, in the order listed.
    """
    lumen = lumen_fields() | {LUMEN_NORM_CLASS, *ENTRY_ATTN}
    names: list[str] = []
    for token in re.split(r"[,:]", "default" if spec is None else spec):
        token = token.strip()
        if not token:
            continue
        if token in PRESETS:
            names += [n for n in PRESETS[token] if n not in names]
            continue
        name = token.removeprefix("-")
        if name in RETIRED:
            raise ValueError(
                f"LUMEN_PATCH: {name} is no longer an entry; {RETIRED[name]}"
            )
        if name not in PATCHES and name not in lumen:
            raise ValueError(
                f"LUMEN_PATCH: unknown entry {name!r}; presets {sorted(PRESETS)}, "
                f"patches {list(PATCHES)}, Lumen {sorted(lumen)}"
            )
        if token.startswith("-"):
            names = [n for n in names if n != name]
        elif name not in names:
            names.append(name)
    listed = set(names)
    _check_dependencies(lambda key: key in listed)
    kwargs = {}
    needs_attn = [m for m in ENTRY_ATTN if m in listed]
    if needs_attn and LUMEN_ATTN not in listed:
        raise ValueError(f"LUMEN_PATCH: {', '.join(needs_attn)} need {LUMEN_ATTN}")
    if "aiter_backward" in listed and "dit_sdpa_efficient" in listed:
        raise ValueError(
            "LUMEN_PATCH: aiter_backward is dit_sdpa_efficient='aiter_backward'; "
            "list one of them"
        )
    if LUMEN_NORM_CLASS in listed and "lumen_norm" in listed:
        raise ValueError(
            f"LUMEN_PATCH: {LUMEN_NORM_CLASS} and lumen_norm are exclusive"
        )
    for name in names:
        if name == LUMEN_NORM_CLASS:
            kwargs["lumen_norm"] = "class"
        elif name == "aiter_backward":
            kwargs["dit_sdpa_efficient"] = "aiter_backward"
        elif name in lumen and name not in ENTRY_ATTN:
            kwargs[name] = True
    return {
        "entries": names,
        "patches": [n for n in names if n in PATCHES],
        "lumen": kwargs,
    }


def load(environ=None) -> dict:
    """Resolve ``LUMEN_PATCH`` once per process (``default`` when it is unset)."""
    environ = os.environ if environ is None else environ
    spec = environ.get("LUMEN_PATCH")
    cached = _RESOLVED.get(spec)
    if cached is not None:
        return cached
    out = resolve(spec)
    _RESOLVED[spec] = out
    logger.info(
        "SimWAM optimizations (LUMEN_PATCH=%s): lumen=%s, patches=%s",
        "default" if spec is None else spec,
        out["lumen"],
        out["patches"],
    )
    return out


def on(name: str) -> bool:
    """Whether the patch ``name`` of this directory is listed."""
    if name not in PATCHES:
        raise KeyError(f"not a patch of this example: {name!r}")
    return name in load()["patches"]


def listed(name: str) -> bool:
    """Whether ``name`` (a patch or a Lumen entry such as ``aiter_backward``) is listed."""
    return name in load()["entries"]


def lumen_kwargs() -> dict:
    """The ``LumenConfig`` arguments of the listed Lumen entries (``plugin.enable_lumen``)."""
    return dict(load()["lumen"])
