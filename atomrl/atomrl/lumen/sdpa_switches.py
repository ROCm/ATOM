# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``sdpa`` switch: which route ``F.scaled_dot_product_attention`` takes.

* ``torch``: PyTorch SDPA (the default).
* ``torch_efficient``: PyTorch SDPA with the flash backend off.
* ``triton_fwd``: qualifying calls on AITER's Triton forward with PyTorch's
  efficient backward, the rest on PyTorch SDPA with flash off.
* ``lumen``: every call on Lumen attention.

``hf_attn_patch=True`` (and the spellings built on it) means ``lumen``. An explicit
``sdpa`` wins; ``sdpa`` together with ``hf_attn_patch=True`` meaning another value
is an error. ``LUMEN_SDPA`` applies only when neither is set.

The former ``LumenConfig`` fields ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward``
(and ``args.lumen_dit_sdpa_*``) are refused with the equivalent ``sdpa`` value.

Pure Python, so the RL engine can import it without AITER.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

SDPA_VALUES = ("torch", "torch_efficient", "triton_fwd", "lumen")
# AtomRL's FSDP engine installs only the Lumen route (or nothing).
RL_SDPA_VALUES = ("torch", "lumen")

ENV_SDPA = "LUMEN_SDPA"
ENV_DISABLE_HF_ATTN_PATCH = "LUMEN_DISABLE_HF_ATTN_PATCH"

SOURCE_EXPLICIT = "explicit"
SOURCE_ENV = f"env {ENV_SDPA}"

DIT_EFFICIENT = "dit_sdpa_efficient"
DIT_TRITON_FORWARD = "dit_sdpa_triton_forward"
REMOVED_FIELDS = (DIT_EFFICIENT, DIT_TRITON_FORWARD)
# from_args attribute -> removed field
REMOVED_ARGS = {
    "lumen_dit_sdpa_efficient": DIT_EFFICIENT,
    "lumen_dit_sdpa_triton_forward": DIT_TRITON_FORWARD,
}

# The names LumenConfig's enable() summary prints for each value; these are the
# former field names, so the summary reads as it always did.
SUMMARY_NAMES = {
    "torch": (),
    "torch_efficient": (DIT_EFFICIENT,),
    "triton_fwd": (DIT_EFFICIENT, DIT_TRITON_FORWARD),
    "lumen": (),
}

TRITON_FORWARD_NEEDS_EFFICIENT = (
    "dit_sdpa_triton_forward requires dit_sdpa_efficient so its "
    "forward uses the matching efficient backward"
)


def normalize(
    value: str | None, choices: tuple[str, ...] = SDPA_VALUES, name: str = "sdpa"
) -> str | None:
    """``value`` stripped and lower-cased; ``None`` or blank is unset."""
    if value is None or not str(value).strip():
        return None
    out = str(value).strip().lower()
    if out not in choices:
        raise ValueError(f"{name}={value!r} is not one of {', '.join(choices)}")
    return out


def env_sdpa(
    choices: tuple[str, ...] = SDPA_VALUES,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """``LUMEN_SDPA`` if set and not blank, checked against ``choices``."""
    raw = (os.environ if environ is None else environ).get(ENV_SDPA)
    return normalize(raw, choices, ENV_SDPA)


def resolve(
    sdpa: str | None,
    hf_attn_patch: bool,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """``(value, source)`` for ``LumenConfig``.

    ``source`` starts with ``SOURCE_EXPLICIT`` for an explicit value, is ``""`` when
    ``hf_attn_patch`` or the default decides, and names ``LUMEN_SDPA`` whenever
    that is set; it is logged only then.
    """
    sdpa = normalize(sdpa)
    env = env_sdpa(environ=environ)
    if sdpa is not None:
        if hf_attn_patch and sdpa != "lumen":
            raise ValueError(f"sdpa={sdpa!r} conflicts with hf_attn_patch=True")
        if env is None or env == sdpa:
            return sdpa, SOURCE_EXPLICIT
        return sdpa, f"{SOURCE_EXPLICIT}; {ENV_SDPA}={env} ignored"
    if hf_attn_patch:
        if env is None:
            return "lumen", ""
        if env == "lumen":
            return "lumen", SOURCE_ENV
        return "lumen", f"hf_attn_patch; {ENV_SDPA}={env} ignored"
    if env is not None:
        return env, SOURCE_ENV
    return "torch", ""


def from_dit_switches(efficient: bool, triton_forward: bool) -> str | None:
    """The ``sdpa`` value for the former ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward`` pair.

    ``None`` (sdpa unset) when both are off, as the pair never overrode anything then.
    """
    if triton_forward and not efficient:
        raise ValueError(TRITON_FORWARD_NEEDS_EFFICIENT)
    if triton_forward:
        return "triton_fwd"
    return "torch_efficient" if efficient else None


def removed_message(given: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """Why the former dit switches in ``given`` are refused, with the ``sdpa`` to use.

    ``names`` maps each spelling found in ``given`` to the field it stood for.
    """
    values = {names[k]: bool(v) for k, v in given.items() if k in names}
    if values.get(DIT_TRITON_FORWARD):
        use = 'sdpa="triton_fwd"'
    elif values.get(DIT_EFFICIENT):
        use = 'sdpa="torch_efficient"'
    else:
        use = 'sdpa="torch" (the default)'
    spelled = ", ".join(sorted(k for k in given if k in names))
    return (
        f"{spelled}: removed, use {use} instead "
        '(dit_sdpa_efficient is sdpa="torch_efficient"; with '
        'dit_sdpa_triton_forward, sdpa="triton_fwd")'
    )


def rl_lumen_route(environ: Mapping[str, str] | None = None) -> bool:
    """Whether AtomRL's FSDP engine installs the Lumen route.

    Without ``LUMEN_SDPA`` this is exactly the existing rule: on unless
    ``LUMEN_DISABLE_HF_ATTN_PATCH=1``. ``LUMEN_SDPA`` takes ``torch`` or ``lumen``;
    ``LUMEN_SDPA=lumen`` together with ``LUMEN_DISABLE_HF_ATTN_PATCH=1`` is an error.
    """
    env = os.environ if environ is None else environ
    disabled = env.get(ENV_DISABLE_HF_ATTN_PATCH, "0") == "1"
    value = env_sdpa(RL_SDPA_VALUES, env)
    if value is None:
        return not disabled
    if value == "lumen" and disabled:
        raise ValueError(
            f"{ENV_SDPA}=lumen conflicts with {ENV_DISABLE_HF_ATTN_PATCH}=1"
        )
    return value == "lumen"
