# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared Qwen3.8 target hidden-state materialization for DFlash2."""

import torch
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from torch import nn


def qwen38_target_post_layer_hidden(output, block: nn.Module) -> torch.Tensor:
    """Materialize HF ``hidden_states[layer_id + 1]`` for Qwen3.5 layers."""
    if (
        hasattr(block, "mlp_hyper_connection")
        or getattr(block, "ple", None) is not None
    ):
        raise TypeError(
            "DFlash2 does not guess Qwen3.8 Flash-Next PLE/hyper-connection "
            "state; its exact target is the production Qwen3.5 ABI"
        )
    if not isinstance(output, tuple) or len(output) != 2:
        raise TypeError(
            f"Qwen3.5 target layer must return (mlp_output, residual), got {type(output)}"
        )
    mlp_output, residual = output
    if getattr(block, "fuse_allreduce_norm", False):
        mlp_output = tensor_model_parallel_all_reduce(mlp_output)
    return residual + mlp_output
