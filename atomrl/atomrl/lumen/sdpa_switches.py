# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Names, values and precedence of Lumen's SDPA backend switches.

Three switches decide where an attention call runs:

* ``sdpa_route``: which process-wide route replaces ``F.scaled_dot_product_attention``:
  ``none``, ``lumen`` (``hf_patch.patch_sdpa``, Lumen attention) or ``dit``
  (``hf_patch.install_triton_forward``, AITER Triton forward for long unmasked calls).
* ``sdpa_backward``: PyTorch's SDPA backward, ``default`` or ``efficient`` (flash off,
  so the mem-efficient backward runs).
* ``attn_backend``: the AITER attention kernel family (``--lumen-attn-backend`` /
  ``LUMEN_ATTN_BACKEND``). ``LUMEN_ATTN_KERNEL_BACKEND`` only sets the kernel probe
  order inside ``attention_impl`` and is read here too, unchanged.

A value set explicitly (constructor or command line) wins over the environment, which
wins over the default. The former spellings ``hf_attn_patch``,
``dit_sdpa_triton_forward``, ``dit_sdpa_efficient`` and ``LUMEN_DISABLE_HF_ATTN_PATCH``
still work, map onto these, and raise a :class:`DeprecationWarning`.

Pure Python, so ``hf_patch``, ``attention_impl``, ``LumenConfig`` and the RL engine can
all import it without AITER.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping

SDPA_ROUTES = ("none", "lumen", "dit")
SDPA_BACKWARDS = ("default", "efficient")

ENV_SDPA_ROUTE = "LUMEN_SDPA_ROUTE"
ENV_SDPA_BACKWARD = "LUMEN_SDPA_BACKWARD"
ENV_ATTN_BACKEND = "LUMEN_ATTN_BACKEND"
ENV_ATTN_KERNEL_BACKEND = "LUMEN_ATTN_KERNEL_BACKEND"
# Read by AtomRL's FSDP engine only, where the Lumen route is on by default.
ENV_DISABLE_HF_ATTN_PATCH = "LUMEN_DISABLE_HF_ATTN_PATCH"

# ``--lumen-attn-backend`` names -> (BF16 kernel, FP8 kernel) of Lumen's attention modules.
ATTN_BACKEND_KERNELS: dict[str, tuple[str, str]] = {
    "auto": ("aiter_csrc", "aiter_triton_fp8"),
    "triton": ("aiter_triton", "aiter_triton_fp8"),
    "csrc": ("aiter_csrc", "aiter_csrc_fp8"),
    "asm": ("aiter_csrc", "aiter_asm_fp8"),
    "opus": ("aiter_opus", "aiter_triton_fp8"),
}

# LUMEN_ATTN_BACKEND spellings the Lumen SDPA route accepts -> its ``backend_type``.
SDPA_ROUTE_BACKENDS: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "csrc": "aiter_csrc",
    "aiter_csrc": "aiter_csrc",
    "opus": "aiter_opus",
    "aiter_opus": "aiter_opus",
    "triton": "aiter_triton",
    "aiter_triton": "aiter_triton",
}

# Every attention backend spelling in use: the ``--lumen-attn-backend`` names, the
# concrete kernels they resolve to (launch scripts export those, e.g.
# ``LUMEN_ATTN_BACKEND=aiter_asm_fp8``) and the SDPA route's spellings.
ATTN_BACKEND_NAMES = frozenset(
    set(ATTN_BACKEND_KERNELS)
    | {kernel for pair in ATTN_BACKEND_KERNELS.values() for kernel in pair}
    | set(SDPA_ROUTE_BACKENDS)
)


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def env_choice(
    name: str, choices, environ: Mapping[str, str] | None = None
) -> str | None:
    """The value of ``name`` if set and not empty, checked against ``choices``."""
    raw = _environ(environ).get(name)
    if raw is None or not raw.strip():
        return None
    value = raw.strip().lower()
    if value not in choices:
        raise ValueError(f"{name}={raw!r} is not one of {', '.join(sorted(choices))}")
    return value


def _deprecated(old: str, new: str, stacklevel: int) -> None:
    warnings.warn(
        f"{old} is deprecated; use {new}", DeprecationWarning, stacklevel=stacklevel
    )


def legacy_route(hf_attn_patch, dit_sdpa_triton_forward) -> str | None:
    """``sdpa_route`` from the former booleans, or None if neither was given."""
    if hf_attn_patch and dit_sdpa_triton_forward:
        raise ValueError(
            "hf_attn_patch and dit_sdpa_triton_forward each claim the process-wide "
            "SDPA route; pick one (sdpa_route='lumen' or sdpa_route='dit')"
        )
    if dit_sdpa_triton_forward:
        return "dit"
    if hf_attn_patch:
        return "lumen"
    if hf_attn_patch is None and dit_sdpa_triton_forward is None:
        return None
    return "none"


def check_legacy_route(route: str, hf_attn_patch, dit_sdpa_triton_forward) -> None:
    """Refuse former booleans that disagree with an explicit ``sdpa_route``."""
    for name, value, implied in (
        ("hf_attn_patch", hf_attn_patch, route == "lumen"),
        ("dit_sdpa_triton_forward", dit_sdpa_triton_forward, route == "dit"),
    ):
        if value is not None and bool(value) != implied:
            raise ValueError(f"sdpa_route={route!r} conflicts with {name}={value!r}")


def resolve(
    field: str,
    explicit: str | None,
    legacy: str | None,
    legacy_name: str,
    env_name: str,
    choices,
    default: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """``(value, source)`` of a switch: explicit, then former spelling, then env, then default.

    ``legacy`` is the value the former spelling implies; it only counts when ``explicit``
    is None (a config passed back through ``dataclasses.replace`` carries both, equal).
    """
    if explicit is not None:
        if explicit not in choices:
            raise ValueError(
                f"{field} must be one of {', '.join(choices)}, not {explicit!r}"
            )
        return explicit, "explicit"
    if legacy is not None:
        _deprecated(legacy_name, f"{field}={legacy!r}", stacklevel=5)
        return legacy, legacy_name
    value = env_choice(env_name, choices, environ)
    if value is not None:
        return value, f"env {env_name}"
    return default, "default"


def resolve_attn_backend_name(
    explicit: str | None, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """``(attn_backend, source)``: explicit, then ``LUMEN_ATTN_BACKEND``, then ``auto``."""
    if explicit is not None:
        if explicit not in ATTN_BACKEND_NAMES:
            raise ValueError(
                f"attn_backend={explicit!r} is not one of "
                f"{', '.join(sorted(ATTN_BACKEND_NAMES - {''}))}"
            )
        return explicit, "explicit"
    value = env_choice(ENV_ATTN_BACKEND, ATTN_BACKEND_NAMES, environ)
    if value is not None:
        return value, f"env {ENV_ATTN_BACKEND}"
    return "auto", "default"


def attn_kernel_backend(environ: Mapping[str, str] | None = None) -> str:
    """``LUMEN_ATTN_KERNEL_BACKEND``, the probe order of ``attention_impl`` (default ``auto``)."""
    return _environ(environ).get(ENV_ATTN_KERNEL_BACKEND, "auto")


def rl_sdpa_route(environ: Mapping[str, str] | None = None) -> str:
    """The SDPA route of AtomRL's FSDP engine: ``lumen`` unless the environment says ``none``.

    ``LUMEN_SDPA_ROUTE`` takes ``none`` or ``lumen``; the former
    ``LUMEN_DISABLE_HF_ATTN_PATCH=1`` means ``none`` and any other value ``lumen``, as
    before. Both set and disagreeing is an error.
    """
    env = _environ(environ)
    new = env_choice(ENV_SDPA_ROUTE, ("none", "lumen"), env)
    raw = env.get(ENV_DISABLE_HF_ATTN_PATCH)
    old = None if raw is None else ("none" if raw == "1" else "lumen")
    if old is not None:
        if new is not None and new != old:
            raise ValueError(
                f"{ENV_SDPA_ROUTE}={new} conflicts with "
                f"{ENV_DISABLE_HF_ATTN_PATCH}={raw!r}"
            )
        if new is None:
            _deprecated(
                f"{ENV_DISABLE_HF_ATTN_PATCH}={raw!r}",
                f"{ENV_SDPA_ROUTE}={old}",
                stacklevel=3,
            )
    return new or old or "lumen"


def describe(
    route: tuple[str, str], backward: tuple[str, str], backend: tuple[str, str]
) -> str:
    """One line with the SDPA switches in effect and where each came from."""
    return (
        f"Lumen SDPA: sdpa_route={route[0]} ({route[1]}), "
        f"sdpa_backward={backward[0]} ({backward[1]}), "
        f"attn_backend={backend[0]} ({backend[1]}), "
        f"{ENV_ATTN_KERNEL_BACKEND}={attn_kernel_backend()}"
    )
