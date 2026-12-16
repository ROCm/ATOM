# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``sdpa`` switch: one name for the existing SDPA routes.

``sdpa`` takes one of four values, each equal to a combination of the existing
switches, which keep working unchanged:

* ``torch``: PyTorch SDPA (no switch on).
* ``torch_efficient``: PyTorch SDPA with the flash backend off
  (``dit_sdpa_efficient=True``).
* ``triton_fwd``: qualifying calls on AITER's Triton forward with PyTorch's
  efficient backward, the rest on PyTorch SDPA with flash off
  (``dit_sdpa_efficient=True`` and ``dit_sdpa_triton_forward=True``).
* ``lumen``: every call on Lumen attention (``hf_attn_patch=True``).

``LumenConfig`` turns a value into those switches and then runs exactly the code
path they always ran. An explicit value wins over ``LUMEN_SDPA``; setting ``sdpa``
together with an existing switch that implies another value is an error.

Pure Python, so the RL engine can import it without AITER.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

SDPA_VALUES = ("torch", "torch_efficient", "triton_fwd", "lumen")
# AtomRL's FSDP engine installs only the Lumen route (or nothing).
RL_SDPA_VALUES = ("torch", "lumen")

ENV_SDPA = "LUMEN_SDPA"
ENV_DISABLE_HF_ATTN_PATCH = "LUMEN_DISABLE_HF_ATTN_PATCH"

# sdpa value -> (hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward)
SWITCHES = {
    "torch": (False, False, False),
    "torch_efficient": (False, True, False),
    "triton_fwd": (False, True, True),
    "lumen": (True, False, False),
}


def env_sdpa(
    choices=SDPA_VALUES, environ: Mapping[str, str] | None = None
) -> str | None:
    """``LUMEN_SDPA`` if set and not empty, checked against ``choices``."""
    raw = (os.environ if environ is None else environ).get(ENV_SDPA)
    if raw is None or not raw.strip():
        return None
    value = raw.strip().lower()
    if value not in choices:
        raise ValueError(f"{ENV_SDPA}={raw!r} is not one of {', '.join(choices)}")
    return value


def implied(hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward):
    """The ``sdpa`` value the existing switches spell, ``None`` when none is on.

    Returns ``""`` for combinations no single value spells (for instance
    ``hf_attn_patch`` together with ``dit_sdpa_efficient``).
    """
    on = (bool(hf_attn_patch), bool(dit_sdpa_efficient), bool(dit_sdpa_triton_forward))
    if not any(on):
        return None
    for value, switches in SWITCHES.items():
        if switches == on:
            return value
    return ""


def resolve(
    sdpa: str | None,
    hf_attn_patch,
    dit_sdpa_efficient,
    dit_sdpa_triton_forward,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """``(sdpa, source)``; ``(None, "")`` when only the existing switches decide.

    An explicit ``sdpa`` wins. Otherwise an existing switch that is on decides (the
    environment does not override it); otherwise ``LUMEN_SDPA``.
    """
    current = implied(hf_attn_patch, dit_sdpa_efficient, dit_sdpa_triton_forward)
    if sdpa is not None:
        if sdpa not in SDPA_VALUES:
            raise ValueError(
                f"sdpa must be one of {', '.join(SDPA_VALUES)}, not {sdpa!r}"
            )
        if current is not None and current != sdpa:
            raise ValueError(
                f"sdpa={sdpa!r} conflicts with hf_attn_patch={hf_attn_patch!r}, "
                f"dit_sdpa_efficient={dit_sdpa_efficient!r}, "
                f"dit_sdpa_triton_forward={dit_sdpa_triton_forward!r}"
            )
        return sdpa, "explicit"
    if current is not None:
        return None, ""
    value = env_sdpa(environ=environ)
    if value is not None:
        return value, f"env {ENV_SDPA}"
    return None, ""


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
