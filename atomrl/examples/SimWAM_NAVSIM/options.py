# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The optimization switches of this example: the ``LUMEN_PATCH`` list, as in FlowGRPO.

``LUMEN_PATCH`` names patches, ``,`` or ``:`` separated. ``default`` (also when it is unset),
``bitexact`` and ``none`` stand for the lists in ``PRESETS``, and ``-name`` removes an entry named
before it: ``LUMEN_PATCH=default:-cuda_graph`` is the default without CUDA graphs. Lumen entries are
``LumenConfig`` fields, by name (``True``) or as ``field=value`` (``lumen_norm=class``); they become
``LumenConfig`` arguments (``lumen_kwargs``, applied by ``plugin.enable_lumen``). The others are the
patches of this directory (``on``).
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

_OFF = {"", "0", "false", "none", "off"}

LUMEN_ATTN = "hf_attn_patch"
# the DiT SDPA route with AITER's backward; with it, this example's attention entry (attention.py)
# drops the masks it declares all True, so the route takes those calls
AITER_BACKWARD = "dit_sdpa_efficient=aiter_backward"
# the string values of LumenConfig fields this example accepts as field=value
FIELD_VALUES = {"lumen_norm": ("class",), "dit_sdpa_efficient": ("aiter_backward",)}
_ON = {"1", "true", "on", "yes"}
# entries that are gone, with what replaces them
RETIRED = {
    "aiter_backward": f"write {AITER_BACKWARD}",
    "layernorm_class": "write lumen_norm=class",
    "drop_true_masks": f"it is part of {AITER_BACKWARD}",
    "mask_fallback": "it is how hf_attn_patch handles bool masks now",
}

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
# AITER Triton kernels, in no preset until their GPU checks are done
KERNELS = (
    "exact_gate",  # bit-identical
    "triton_rope",
    "triton_rmsnorm_bwd",  # needs aiter#8979
    "fused_ln_modulate",  # needs aiter#8980
)
# checks the lean attention, the no-grad graphs and the training graphs against eager on every call
DEBUG = ("verify",)
PATCHES = EXACT + INEXACT + KERNELS + DEBUG

PDM_WORKERS = 8

PRESETS = {
    "none": (),
    # bit-identical to LUMEN_PATCH=none:hf_attn_patch
    "bitexact": (LUMEN_ATTN, *EXACT),
    "default": (
        LUMEN_ATTN,
        AITER_BACKWARD,
        "lumen_norm=class",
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


def _entry(token: str, lumen: set[str]) -> tuple[str, str]:
    """``(field or patch name, canonical entry)`` for one ``LUMEN_PATCH`` token."""
    name, eq, value = token.partition("=")
    name, value = name.strip(), value.strip()
    if name in RETIRED:
        raise ValueError(f"LUMEN_PATCH: {name} is no longer an entry; {RETIRED[name]}")
    if name in PATCHES and not eq:
        return name, name
    if name not in lumen:
        raise ValueError(
            f"LUMEN_PATCH: unknown entry {token!r}; presets {sorted(PRESETS)}, "
            f"patches {list(PATCHES)}, LumenConfig fields {sorted(lumen)}"
        )
    if not eq or value.lower() in _ON:
        return name, name
    if value not in FIELD_VALUES.get(name, ()):
        allowed = ", ".join(f"{name}={v}" for v in FIELD_VALUES.get(name, ())) or "none"
        raise ValueError(
            f"LUMEN_PATCH: {token!r}: {name} takes no value {value!r} here (by name it is True; "
            f"values: {allowed}; -{name} removes it)"
        )
    return name, f"{name}={value}"


def resolve(spec: str | None) -> dict:
    """The patches a ``LUMEN_PATCH`` value names, and the ``LumenConfig`` arguments of its Lumen entries.

    Returns ``{"entries": [every listed entry], "patches": [the patches of this directory],
    "lumen": {LumenConfig argument: value}}``, in the order listed. An entry is a patch name, a
    field name, or ``field=value``; a field is listed at most once.
    """
    lumen = lumen_fields()
    entries: dict[str, str] = {}
    for token in re.split(r"[,:]", "default" if spec is None else spec):
        token = token.strip()
        if not token:
            continue
        if token in PRESETS:
            for preset_token in PRESETS[token]:
                name, entry = _entry(preset_token, lumen)
                entries.setdefault(name, entry)
            continue
        if token.startswith("-"):
            name, _ = _entry(token[1:], lumen)
            entries.pop(name, None)
            continue
        name, entry = _entry(token, lumen)
        if entries.get(name, entry) != entry:
            raise ValueError(
                f"LUMEN_PATCH: {entries[name]} and {entry} both set {name}; "
                f"remove one (-{name} removes it)"
            )
        entries[name] = entry
    names = list(entries.values())
    listed = set(names)
    _check_dependencies(lambda key: key in listed)
    if AITER_BACKWARD in listed and LUMEN_ATTN not in listed:
        raise ValueError(f"LUMEN_PATCH: {AITER_BACKWARD} needs {LUMEN_ATTN}")
    kwargs = {}
    for name, entry in entries.items():
        if name in PATCHES:
            continue
        kwargs[name] = entry.partition("=")[2] or True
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
    """Whether ``name`` (a patch or a Lumen entry such as ``lumen_norm=class``) is listed."""
    return name in load()["entries"]


def lumen_kwargs() -> dict:
    """The ``LumenConfig`` arguments of the listed Lumen entries (``plugin.enable_lumen``)."""
    return dict(load()["lumen"])
