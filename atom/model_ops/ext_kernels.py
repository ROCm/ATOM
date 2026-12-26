# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kernel modules an extension provides (``docs/extensions.md``).

The host hooks of some fused launches are ATOM's while the FlyDSL kernels and the
launch wrappers they call are an out-of-tree package's. That package names each of
its modules here from its ``load()`` (``register``); a hook imports one through
``load`` and declines on ``ImportError``, as it does for an aiter file that is not
there. An ATOM without such an extension runs production's path everywhere.

The names the hooks ask for:

* ``minimax_m3.launch_a.mf``: a launch-A kernel module (``launch_a.kernel``);
* ``minimax_m3.gfx1250.aq``: the QKV chain + indexer-CP scores launch's wrapper
  (``attention_mha``);
* ``minimax_m3.gfx1250.qkv_score``: the same launch for a step of 1-16 requests, the
  scores alone (``indexer_cp_qkv_score``, which raises without it:
  ATOM_M3_QKV_SCORE=1 asks for it);
* ``minimax_m3.gfx1250.pa_exchange``: the NVFP4 sparse attention that runs the
  indexer-CP exchange in its prologue (``indexer_cp_attention``, which raises without
  it: ATOM_M3_CP_PA_EXCHANGE=1 asks for it);
* ``minimax_m3.gfx1250.sparse_pa``: optional ``pa_decode_m31`` for plan-free
  NVFP4 decode, using the same buffers and launch arguments as aiter;
* ``minimax_m3.gfx1250.dmf`` / ``minimax_m3.gfx1250.kernels.dmf``: a dense layer's
  post-attention launch, wrapper and kernel (``dense_mf``);
* ``minimax_m3.gfx1250.moe_tail_ar`` / ``minimax_m3.gfx1250.kernels.moe_tail_ar``:
  the MoE tail launch, wrapper and kernel (``MiniMaxM3MoE``);
* ``minimax_m3.gfx1250.wide_ar_rms``: the wide-row all-reduce + RMSNorm (+ MXFP8) of 129 to
  ``ATOM_M3_WIDE_AR_MAX_ROWS`` rows (``wide_ar_rms``);
* ``minimax_m3.gfx1250.moe_router``: the fused router GEMM + top-k, a module with
  aiter's ``flydsl_moe_router_topk`` (``moe``, ATOM_M3_EXT_ROUTER);
* ``dspark_draft.pre`` / ``dspark_draft.post`` / ``dspark_draft.pa``: the DSpark draft
  layer's launches (``dspark_draft_mono``);
* ``dspark_draft.layer`` / ``dspark_draft.prepa`` / ``dspark_draft.block``: optional
  larger draft launches: a layer after its attention, a layer's attention, all five
  layers of a block (``dspark_draft_mono``, ATOM_DSPARK_DRAFT_LAYER / _PREPA / _BLOCK).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

_MODULES: dict[str, str] = {}  # the name a hook asks for -> the importable module


def register(name: str, module: str) -> None:
    """``module`` (an importable module name) serves the hook that asks for ``name``."""
    _MODULES[name] = module


def registered(*names: str) -> bool:
    """Whether an extension registered every one of ``names``."""
    for name in names:
        if name not in _MODULES:
            return False
    return True


def load(name: str) -> ModuleType:
    """The module registered as ``name``. ImportError when no extension registered
    one, or when it does not import (a kernel written for another aiter)."""
    module = _MODULES.get(name)
    if module is None:
        raise ImportError(f"no extension provides {name!r} (docs/extensions.md)")
    return importlib.import_module(module)


def resolve(name: str, entry: str, fallback: Callable) -> Callable:
    """Select an optional launch before dispatch. Never retry a failed launch."""
    if not registered(name):
        return fallback
    try:
        module = load(name)
    except ImportError:
        return fallback
    return getattr(module, entry)
