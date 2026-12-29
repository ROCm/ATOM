# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Modified by Advanced Micro Devices, Inc.
# Source: https://github.com/verl-project/verl/blob/8357f1e0a7ce4c06dc970c2c637d49b33815f5cc/verl/utils/fsdp_utils.py

#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file contains code adapted from the verl project
# (https://github.com/verl-project/verl).
# Original: verl/utils/fsdp_utils.py

"""FSDP model/optimizer offload utilities."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard


# Adapted from verl (https://github.com/verl-project/verl)
# Original: verl/utils/fsdp_utils.py::offload_fsdp2_model_to_cpu
@torch.no_grad()
def offload_fsdp_model_to_cpu(model: nn.Module, empty_cache: bool = True) -> None:
    """Move an FSDP2-wrapped model to CPU."""
    model.cpu()
    if empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()


# Adapted from verl (https://github.com/verl-project/verl)
# Original: verl/utils/fsdp_utils.py::load_fsdp2_model_to_gpu
@torch.no_grad()
def load_fsdp_model_to_gpu(model: nn.Module) -> None:
    """Move an FSDP2-wrapped model back to GPU."""
    model.to(torch.device("cuda", torch.cuda.current_device()))


# Adapted from verl (https://github.com/verl-project/verl)
# Original: verl/utils/fsdp_utils.py::offload_fsdp_optimizer
@torch.no_grad()
def offload_fsdp_optimizer(optimizer: torch.optim.Optimizer) -> None:
    """Move all optimizer state tensors to CPU."""
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)


# Adapted from verl (https://github.com/verl-project/verl)
# Original: verl/utils/fsdp_utils.py::load_fsdp_optimizer
@torch.no_grad()
def load_fsdp_optimizer(optimizer: torch.optim.Optimizer, device: Any) -> None:
    """Move all optimizer state tensors back onto the compute device.

    Moves each parameter's state to that parameter's own device rather than a
    generic ``"cuda"`` string. This is important for FSDP2: params are DTensors
    living on ``cuda:{local_rank}`` and the Adam state must land on the exact
    same device, otherwise ``optimizer.step()`` raises a cuda-vs-cpu (or
    cuda:i-vs-cuda:j) device mismatch. Using the param device also makes
    CPU<->GPU offload reload symmetric and robust.
    """
    if not optimizer.state:
        return
    want_gpu = (isinstance(device, str) and device in ("cuda", "gpu")) or isinstance(
        device, (int, torch.device)
    )
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state.get(param)
            if not state:
                continue
            target = param.device if want_gpu else torch.device("cpu")
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device != target:
                    state[key] = value.to(target, non_blocking=True)


# Adapted from verl (https://github.com/verl-project/verl)
# Original: verl/utils/fsdp_utils.py::fsdp2_clip_grad_norm_
def fsdp2_clip_grad_norm_(
    parameters,
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach=None,
) -> torch.Tensor:
    """``clip_grad_norm_`` that works with FSDP2 DTensor parameters on CPU."""
    from torch.nn.utils.clip_grad import _clip_grads_with_norm_, _get_total_norm

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        parameters = list(parameters)
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)
    device = torch.device("cuda", torch.cuda.current_device())
    total_norm = total_norm.to(device, non_blocking=True)
    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm


def _row_slice(rows: int, rank: int, world_size: int) -> slice:
    rows_per_rank = (rows + world_size - 1) // world_size
    return slice(min(rank * rows_per_rank, rows), min((rank + 1) * rows_per_rank, rows))


def _local_parameter_rows(key: str, target: DTensor) -> slice:
    if (
        not isinstance(target, DTensor)
        or target.device_mesh.ndim != 1
        or target.placements != (Shard(0),)
    ):
        raise ValueError(f"Expected an FSDP2 parameter with one Shard(0): {key}")
    mesh = target.device_mesh
    return _row_slice(target.size(0), mesh.get_local_rank(), mesh.size())


@torch.no_grad()
def _materialize_local_parameter(
    key: str, target: DTensor, local: torch.Tensor, device: torch.device
) -> nn.Parameter:
    local_shape = target.to_local().shape
    if local.shape != local_shape:
        raise ValueError(
            f"Local shard shape mismatch for {key}: {local.shape} != {local_shape}"
        )
    # Use the existing DTensor layout. Unlike from_local(), empty_like() keeps
    # CPU storage on a GPU mesh when FSDP2 manages parameter offload.
    sharded = torch.empty_like(target, device=device)
    sharded.to_local().copy_(local)
    return nn.Parameter(sharded, requires_grad=target.requires_grad)


def restore_offloaded_model_weights(
    model: nn.Module, full_state: dict[str, torch.Tensor]
) -> None:
    """Restore a full CPU checkpoint into CPU shards and the existing GPU buffers."""
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        set_model_state_dict,
    )

    sharded_state = full_state.copy()
    for name, target in get_model_state_dict(model).items():
        if not isinstance(target, DTensor) or name not in full_state:
            continue
        source = full_state[name]
        if source.shape != target.shape:
            raise ValueError(
                f"Checkpoint shape mismatch for {name}: {source.shape} != {target.shape}"
            )
        rows = _local_parameter_rows(name, target)
        sharded_state[name] = _materialize_local_parameter(
            name, target, source[rows], target.device
        )
    # Copy into the existing parameters so the optimizer keeps the same references.
    set_model_state_dict(model, sharded_state)


@torch.no_grad()
def _clip_cpu_sharded_grad_norm_(
    model: nn.Module, max_norm: float, device: torch.device, group: dist.ProcessGroup
) -> torch.Tensor:
    grads = [
        param.grad.to_local() for param in model.parameters() if param.grad is not None
    ]
    # Use the same scalar dtype even when one rank has no gradients (or only
    # BF16 gradients). Otherwise NCCL would receive mismatched tensor dtypes.
    norms = [torch.linalg.vector_norm(grad, dtype=torch.float32) for grad in grads]
    local_norm = (
        torch.linalg.vector_norm(torch.stack(norms))
        if norms
        else torch.tensor(0.0, dtype=torch.float32)
    )
    # The gradients live on CPU, but their mesh's process group uses the GPU.
    total_norm = local_norm.to(device).square_()
    dist.all_reduce(total_norm, group=group)
    total_norm.sqrt_()
    if grads:
        clip_coef = (max_norm / (total_norm.cpu() + 1e-6)).clamp_(max=1.0)
        for grad in grads:
            grad.mul_(clip_coef)
    return total_norm


def clip_fsdp_model_grad_norm_(model: nn.Module, max_norm: float) -> torch.Tensor:
    """Clip a model, including CPU shards owned by a GPU FSDP2 mesh."""
    if getattr(model, "_atomrl_cpu_offload_policy", False):
        return _clip_cpu_sharded_grad_norm_(
            model,
            max_norm,
            torch.device("cuda", torch.cuda.current_device()),
            model._atomrl_fsdp_group,
        )
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return norm.full_tensor() if isinstance(norm, DTensor) else norm
