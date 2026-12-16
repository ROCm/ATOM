# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``sdpa_route`` switch: which route ``F.scaled_dot_product_attention`` takes.

* ``torch``: PyTorch SDPA (the default).
* ``torch_efficient``: PyTorch SDPA with the flash backend off.
* ``triton_fwd``: qualifying calls on AITER's Triton forward with PyTorch's
  efficient backward, the rest on PyTorch SDPA with flash off.
* ``lumen``: every call on Lumen attention.

The new switch and the old ones are alternatives (``LumenConfig.sdpa_route_source``):

* ``sdpa_route`` / ``env``: an explicit ``sdpa_route`` (which wins) or
  ``LUMEN_SDPA_ROUTE`` is set. Any old switch given as well is a ``ValueError``,
  even one meaning the same route.
* ``legacy``: otherwise ``hf_attn_patch`` decides when given (``True`` is ``lumen``,
  ``False`` is ``torch``; ``None`` is not given).
* ``default``: ``torch``.

The former ``LumenConfig`` fields ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward``
(and ``args.lumen_dit_sdpa_*``) are refused with the equivalent ``sdpa_route``.

Pure Python, so the RL engine can import it without AITER.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

ROUTES = ("torch", "torch_efficient", "triton_fwd", "lumen")
# AtomRL's FSDP engine installs only the Lumen route (or nothing).
RL_ROUTES = ("torch", "lumen")

ENV_ROUTE = "LUMEN_SDPA_ROUTE"
ENV_DISABLE_HF_ATTN_PATCH = "LUMEN_DISABLE_HF_ATTN_PATCH"

SOURCE_SDPA_ROUTE = "sdpa_route"
SOURCE_LEGACY = "legacy"
SOURCE_ENV = "env"
SOURCE_DEFAULT = "default"

DIT_EFFICIENT = "dit_sdpa_efficient"
DIT_TRITON_FORWARD = "dit_sdpa_triton_forward"
REMOVED_FIELDS = (DIT_EFFICIENT, DIT_TRITON_FORWARD)
# constructor / from_dict key -> removed field
REMOVED_KEYS = {name: name for name in REMOVED_FIELDS}
# from_args attribute -> removed field
REMOVED_ARGS = {
    "lumen_dit_sdpa_efficient": DIT_EFFICIENT,
    "lumen_dit_sdpa_triton_forward": DIT_TRITON_FORWARD,
}

# The dit names LumenConfig's enable() summary prints for each route (it prints
# hf_attn_patch for lumen at its own place), so the summary keeps the switch names.
SUMMARY_NAMES = {
    "torch": (),
    "torch_efficient": (DIT_EFFICIENT,),
    "triton_fwd": (DIT_EFFICIENT, DIT_TRITON_FORWARD),
    "lumen": (),
}


class Resolved(NamedTuple):
    route: str
    source: str


def normalize(
    value: str | None, choices: tuple[str, ...] = ROUTES, name: str = "sdpa_route"
) -> str | None:
    """``value`` stripped and lower-cased; ``None`` or blank is unset."""
    if value is None or not str(value).strip():
        return None
    out = str(value).strip().lower()
    if out not in choices:
        raise ValueError(f"{name}={value!r} is not one of {', '.join(choices)}")
    return out


def env_route(
    choices: tuple[str, ...] = ROUTES,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """``LUMEN_SDPA_ROUTE`` if set and not blank, checked against ``choices``."""
    raw = (os.environ if environ is None else environ).get(ENV_ROUTE)
    return normalize(raw, choices, ENV_ROUTE)


def resolve(
    sdpa_route: str | None,
    hf_attn_patch: bool | None,
    environ: Mapping[str, str] | None = None,
) -> Resolved:
    """The route for ``sdpa_route`` / ``hf_attn_patch`` as given (``None``: not given)."""
    explicit = normalize(sdpa_route)
    env = env_route(environ=environ)
    if explicit is not None or env is not None:
        if hf_attn_patch is not None:
            raise ValueError(_mixed(explicit, env, hf_attn_patch))
        if explicit is not None:
            return Resolved(explicit, SOURCE_SDPA_ROUTE)
        return Resolved(env, SOURCE_ENV)
    if hf_attn_patch is not None:
        return Resolved("lumen" if hf_attn_patch else "torch", SOURCE_LEGACY)
    return Resolved("torch", SOURCE_DEFAULT)


def _mixed(explicit: str | None, env: str | None, hf_attn_patch: bool) -> str:
    if explicit is not None:
        new = f"sdpa_route={explicit!r}"
        fix = "pass only one of sdpa_route and hf_attn_patch"
    else:
        new = f"{ENV_ROUTE}={env}"
        fix = (
            f"unset {ENV_ROUTE}, or stop passing hf_attn_patch (DeepSpeed "
            "--hf-attn-patch / --no-hf-attn-patch, qwen3 --aiter-attn and SDDD "
            "quantization.training.hf_attn_patch always pass it)"
        )
    return (
        f"{new} and hf_attn_patch={hf_attn_patch!r}: use either the sdpa_route "
        f"switch or the old switches, not both; {fix}"
    )


def log_line(resolved: Resolved) -> str | None:
    """``LumenConfig.enable()``'s source line; ``None`` for the old switches and the default."""
    route, source = resolved
    if source == SOURCE_SDPA_ROUTE:
        return f"> Lumen SDPA route: sdpa_route={route} (explicit)"
    if source == SOURCE_ENV:
        return f"> Lumen SDPA route: sdpa_route={route} (env {ENV_ROUTE})"
    return None


def removed_message(given: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """Why the former dit switches in ``given`` are refused, with the ``sdpa_route`` to use.

    ``names`` maps each spelling found in ``given`` to the field it stood for.
    """
    values = {names[k]: bool(v) for k, v in given.items() if k in names}
    if values.get(DIT_TRITON_FORWARD):
        use = 'sdpa_route="triton_fwd"'
    elif values.get(DIT_EFFICIENT):
        use = 'sdpa_route="torch_efficient"'
    else:
        use = 'sdpa_route="torch" (the default)'
    spelled = ", ".join(sorted(k for k in given if k in names))
    return (
        f"{spelled}: removed, use {use} instead "
        '(dit_sdpa_efficient is sdpa_route="torch_efficient"; with '
        'dit_sdpa_triton_forward, sdpa_route="triton_fwd")'
    )


def rl_lumen_route(environ: Mapping[str, str] | None = None) -> bool:
    """Whether AtomRL's FSDP engine installs the Lumen route.

    Without ``LUMEN_SDPA_ROUTE`` this is exactly the existing rule: on unless
    ``LUMEN_DISABLE_HF_ATTN_PATCH=1``. ``LUMEN_SDPA_ROUTE`` takes ``torch`` or
    ``lumen``, and is refused together with ``LUMEN_DISABLE_HF_ATTN_PATCH=1``.
    """
    env = os.environ if environ is None else environ
    disabled = env.get(ENV_DISABLE_HF_ATTN_PATCH, "0") == "1"
    value = env_route(RL_ROUTES, env)
    if value is None:
        return not disabled
    if disabled:
        raise ValueError(
            f"{ENV_ROUTE}={value} and {ENV_DISABLE_HF_ATTN_PATCH}=1: use either the "
            "sdpa_route switch or the old switches, not both; unset "
            f"{ENV_DISABLE_HF_ATTN_PATCH} (the GRPO / DAPO images set it with ENV, "
            "and run_grpo.sh / run_grpo_dsv4.sh / run_dapo.sh export it), "
            f"or unset {ENV_ROUTE}"
        )
    return value == "lumen"
