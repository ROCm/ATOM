# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Class-level norm routes: patch a norm class's ``forward`` instead of replacing modules.

Only torch is imported here; the AITER kernels are imported on the first eligible call.
"""

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def _is_cuda(x) -> bool:
    # the AITER kernels run on the GPU only; a separate function so CPU tests can stand in for the device
    return x.is_cuda


# ---------------------------------------------------------------------------
# torch.nn.LayerNorm class-level route
# ---------------------------------------------------------------------------

_torch_ln_original_forward = None
_torch_ln_stats = {"aiter": 0, "torch": 0}


def patch_torch_layernorm() -> None:
    """Route affine ``nn.LayerNorm`` calls (bf16, CUDA, last dim) to AITER's Triton ``layer_norm``.

    Patches the class method, so every instance in the process is covered and no module is
    replaced; affine-free norms and other dtypes keep PyTorch's forward. AITER's kernel has its
    own backward. Not bit-identical to PyTorch's LayerNorm.
    """
    global _torch_ln_original_forward
    if _torch_ln_original_forward is not None:
        return
    _torch_ln_original_forward = nn.LayerNorm.forward
    previous = _torch_ln_original_forward
    state = {"fn": None}

    def forward(self, x):
        w, b = self.weight, self.bias
        if (
            w is not None
            and b is not None
            and _is_cuda(x)
            and x.dtype == torch.bfloat16
            and w.dtype == x.dtype
            and b.dtype == x.dtype
            and len(self.normalized_shape) == 1
            and x.shape[-1] == w.shape[0]
        ):
            if state["fn"] is None:
                # imported on first use, after the trainer has set the device
                from atomrl.lumen.ops.normalization.layernorm import (
                    _get_triton_layer_norm,
                )

                state["fn"] = _get_triton_layer_norm()
            _torch_ln_stats["aiter"] += 1
            n = x.shape[-1]
            return state["fn"](x.reshape(-1, n), w, b, self.eps).view(x.shape)
        _torch_ln_stats["torch"] += 1
        return previous(self, x)

    nn.LayerNorm.forward = forward
    logger.info("nn.LayerNorm with weights runs AITER's Triton layer_norm")


def unpatch_torch_layernorm() -> None:
    """Restore ``nn.LayerNorm.forward``."""
    global _torch_ln_original_forward
    if _torch_ln_original_forward is not None:
        nn.LayerNorm.forward = _torch_ln_original_forward
        _torch_ln_original_forward = None


def torch_layernorm_stats() -> dict[str, int]:
    """Return AITER and PyTorch call counts of the ``nn.LayerNorm`` route."""
    return dict(_torch_ln_stats)
