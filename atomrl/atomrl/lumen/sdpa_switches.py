# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``sdpa_route`` switch: which route ``F.scaled_dot_product_attention`` takes.

* ``torch``: PyTorch SDPA (the default).
* ``torch_efficient``: PyTorch SDPA with the flash backend off.
* ``triton_fwd``: qualifying calls on AITER's Triton forward with PyTorch's
  efficient backward, the rest on PyTorch SDPA with flash off.
* ``lumen``: every call on Lumen attention.

Where the route comes from (``LumenConfig.sdpa_route_source``):

* ``sdpa``: an explicit ``sdpa_route``. Together with an explicit ``hf_attn_patch``
  it must agree (``True`` is ``lumen``; ``False`` is anything else).
* ``legacy``: an explicit ``hf_attn_patch`` (``True`` or ``False``), or a route
  from the former dit switches (``from_dit_switches``). ``hf_attn_patch=True`` is
  ``lumen``, otherwise the dit route (``torch`` if none); ``LUMEN_SDPA_ROUTE`` is
  neither applied nor validated.
* ``env``: ``LUMEN_SDPA_ROUTE``, when neither is set (validated only then).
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

SOURCE_SDPA = "sdpa"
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

TRITON_FORWARD_NEEDS_EFFICIENT = (
    "dit_sdpa_triton_forward requires dit_sdpa_efficient so its "
    "forward uses the matching efficient backward"
)


class LegacyRoute(str):
    """A route spelled with the former dit switches (see ``from_dit_switches``).

    Resolved like ``hf_attn_patch``: source ``legacy``, no source line, and
    ``LUMEN_SDPA_ROUTE`` does not apply. The marker does not survive a text round
    trip (``str()``, JSON, YAML); the value then reads as an explicit route.
    """

    def __new__(cls, value: str):
        if value not in ROUTES:
            raise ValueError(f"sdpa_route={value!r} is not one of {', '.join(ROUTES)}")
        return super().__new__(cls, value)


class Resolved(NamedTuple):
    route: str
    source: str
    # LUMEN_SDPA_ROUTE when set but not what decided
    ignored_env: str | None = None


def normalize(
    value: str | None, choices: tuple[str, ...] = ROUTES, name: str = "sdpa_route"
) -> str | None:
    """``value`` stripped and lower-cased; ``None`` or blank is unset."""
    if isinstance(value, LegacyRoute):
        return value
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
    """The route for an explicit ``sdpa_route`` / ``hf_attn_patch`` (``None``: not given)."""
    route = normalize(sdpa_route)
    environ = os.environ if environ is None else environ
    if isinstance(route, LegacyRoute):
        # hf_attn_patch together with the flash-off routes is refused.
        if hf_attn_patch and route != "torch":
            raise ValueError(
                f"hf_attn_patch={hf_attn_patch!r} conflicts with "
                f"sdpa_route={str(route)!r}"
            )
        resolved = "lumen" if hf_attn_patch else str(route)
        return Resolved(resolved, SOURCE_LEGACY, _ignored(environ, resolved))
    if route is not None:
        if hf_attn_patch is not None and bool(hf_attn_patch) != (route == "lumen"):
            raise ValueError(
                f"sdpa_route={route!r} conflicts with hf_attn_patch={hf_attn_patch!r}"
            )
        return Resolved(route, SOURCE_SDPA, _ignored(environ, route))
    if hf_attn_patch is not None:
        resolved = "lumen" if hf_attn_patch else "torch"
        return Resolved(resolved, SOURCE_LEGACY, _ignored(environ, resolved))
    env = env_route(environ=environ)
    if env is not None:
        return Resolved(env, SOURCE_ENV)
    return Resolved("torch", SOURCE_DEFAULT)


def _ignored(environ: Mapping[str, str], route: str) -> str | None:
    """``LUMEN_SDPA_ROUTE`` as set, when it differs from ``route``; not validated."""
    raw = (environ.get(ENV_ROUTE) or "").strip()
    return raw if raw and raw.lower() != route else None


def log_line(
    resolved: Resolved, sdpa_route: str | None, hf_attn_patch: bool | None
) -> str | None:
    """``LumenConfig.enable()``'s source line; ``None`` for ``hf_attn_patch`` or the
    dit switches alone, and for the default."""
    route, source, ignored = resolved
    if source == SOURCE_SDPA:
        tail = f"; {ENV_ROUTE}={ignored} ignored" if ignored else ""
        return f"> Lumen SDPA route: sdpa_route={route} (explicit{tail})"
    if source == SOURCE_ENV:
        return f"> Lumen SDPA route: sdpa_route={route} (env {ENV_ROUTE})"
    if source == SOURCE_LEGACY and ignored:
        legacy = []
        if hf_attn_patch is not None:
            legacy.append(f"hf_attn_patch={hf_attn_patch!r}")
        if isinstance(sdpa_route, LegacyRoute):
            legacy.append(f"dit switches={sdpa_route!s}")
        return (
            f"> Lumen SDPA route: {ENV_ROUTE}={ignored} ignored "
            f"(legacy {', '.join(legacy)})"
        )
    return None


def from_dit_switches(efficient: bool, triton_forward: bool) -> LegacyRoute:
    """The ``sdpa_route`` for the former ``dit_sdpa_efficient`` / ``dit_sdpa_triton_forward`` pair.

    Marked as ``LegacyRoute``: the pair counts as given, even when both are False.
    """
    if triton_forward and not efficient:
        raise ValueError(TRITON_FORWARD_NEEDS_EFFICIENT)
    if triton_forward:
        return LegacyRoute("triton_fwd")
    return LegacyRoute("torch_efficient" if efficient else "torch")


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
    ``lumen``; ``lumen`` together with ``LUMEN_DISABLE_HF_ATTN_PATCH=1`` is an error.
    """
    env = os.environ if environ is None else environ
    disabled = env.get(ENV_DISABLE_HF_ATTN_PATCH, "0") == "1"
    value = env_route(RL_ROUTES, env)
    if value is None:
        return not disabled
    if value == "lumen" and disabled:
        raise ValueError(
            f"{ENV_ROUTE}=lumen conflicts with {ENV_DISABLE_HF_ATTN_PATCH}=1"
        )
    return value == "lumen"
