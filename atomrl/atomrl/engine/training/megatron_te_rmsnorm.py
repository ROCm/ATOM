# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TransformerEngine's Triton RMSNorm in the backward only.

ROCm TE's general RMSNorm kernel has no tuned variant for Qwen3-32B's hidden
5120: 0.88 ms per 8192 x 5120 backward on MI355X against Triton's 0.05 ms.
Swapping both directions made the 32B reference forward slower (31 -> 35 s)
although each forward kernel saves only 0.03 ms, so the forward stays on TE's
kernel; the fused norm + linear layers read TE's variable again in backward.
TE keys the Triton autotune on (n_rows, n_cols), and dynamic micro batches
give nearly every call a new n_rows, each re-running the config sweep (the
reference forward took 58 s); the kernels loop over the rows, so the width
picks the config and is the key here.

It is done here and not in TE so that it runs on the TE the release image
already holds, and a TE that has moved on is left alone. After a change of the TE
commit in ``release/versions.env``, run ``test_megatron_native_triton_rmsnorm.py``
on a GPU: one test fails when the new TE no longer takes the patch.

Opt-in with ``ATOMRL_TE_TRITON_RMSNORM_BACKWARD_ONLY=1`` next to TE's own
``NVTE_USE_RMSNORM_TRITON=1``, which alone keeps TE's meaning, both directions.
The native engine calls ``install`` before it builds the model and
``keep_te_modules`` on the built one.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

ENV = "ATOMRL_TE_TRITON_RMSNORM_BACKWARD_ONLY"
_TE_ENV = "NVTE_USE_RMSNORM_TRITON"
_PATCHED_FLAG = "_atomrl_te_forward"


def _asked_for() -> bool:
    return os.environ.get(ENV, "0") == "1" and os.environ.get(_TE_ENV, "0") == "1"


def install() -> bool:
    """Patch TE's kernel selector and backward autotunes, where both variables ask for it.

    Returns True when the patch was applied (or was already in place). The
    selector and the two autotunes are checked before anything of TE's is
    changed.
    """
    if not _asked_for():
        if os.environ.get(ENV, "0") == "1":
            logger.warning(
                "%s=1 has no effect without %s=1, which selects "
                "TransformerEngine's Triton RMSNorm",
                ENV,
                _TE_ENV,
            )
        return False
    try:
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.module import _common
        from transformer_engine.pytorch.triton_kernels import rmsnorm

        te_forward_kernel = tex.rmsnorm_fwd
        choose = _common._get_normalization_func
        if getattr(choose, _PATCHED_FLAG, False):
            return True
        parameters = list(inspect.signature(choose).parameters)
        if parameters != ["normalization", "forward"]:
            raise TypeError(f"_get_normalization_func takes {parameters}")
        backward = (rmsnorm._rmsnorm_bwd_triton, rmsnorm._rmsnorm_bwd_dg_reduce_triton)
        for tuner in backward:
            if "n_cols" not in tuner.keys:
                raise ValueError(f"a Triton RMSNorm autotuned on {tuner.keys}")
    except (ImportError, AttributeError, TypeError, ValueError) as e:
        logger.warning(
            "%s=1, but the installed TransformerEngine does not support it and is left "
            "as it is: %s",
            ENV,
            e,
        )
        return False

    def te_forward(normalization, forward):
        if forward and normalization == "RMSNorm":
            return te_forward_kernel
        return choose(normalization, forward)

    setattr(te_forward, _PATCHED_FLAG, True)
    for tuner in backward:
        tuner.keys = ["n_cols"]
    _common._get_normalization_func = te_forward
    return True


def _installed() -> bool:
    common = sys.modules.get("transformer_engine.pytorch.module._common")
    choose = getattr(common, "_get_normalization_func", None)
    return _asked_for() and getattr(choose, _PATCHED_FLAG, False)


def keep_te_modules(model: torch.nn.Module) -> None:
    """Leave the built model's standalone TE RMSNorm modules on TE in both directions.

    Does nothing unless ``install`` took. Under ``NVTE_USE_RMSNORM_TRITON=1``
    these modules pick Triton for both directions at construction, so they can
    only be reset once the model is there. They are Qwen3's per-head q / k norms,
    whose width TE has tuned kernels for, and the final norm. The final norm has
    the hidden size, so on Qwen3-32B it keeps TE's slow backward, once per micro
    batch.
    """
    if not _installed():
        return
    from transformer_engine.pytorch.ops import RMSNorm

    norms = [m for m in model.modules() if isinstance(m, RMSNorm)]
    for m in norms:
        if hasattr(m, "use_rmsnorm_triton"):
            m.use_rmsnorm_triton = False
    if not all(hasattr(m, "use_rmsnorm_triton") for m in norms):
        logger.warning(
            "%s=1: the installed TransformerEngine's RMSNorm modules have no "
            "use_rmsnorm_triton, so the standalone norms may run Triton in forward too",
            ENV,
        )
