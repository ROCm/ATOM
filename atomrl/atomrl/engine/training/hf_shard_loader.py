# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Load FSDP2 local parameter shards from weights initialized on CPU."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.tensor import DTensor, Shard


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


def move_cpu_parameters_to_meta(model: nn.Module) -> dict[str, nn.Parameter]:
    """Retain initialized CPU weights while replacing parameters with shared meta placeholders."""
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise ValueError(
                f"load_hf_shards_from_cpu requires initialized buffers: {name}"
            )
    sources = dict(model.named_parameters(remove_duplicate=False))
    placeholders = {}
    for name, source in sources.items():
        if id(source) in placeholders:
            continue
        if (
            type(source) is not nn.Parameter
            or source.device.type != "cpu"
            or not source.is_contiguous()
            or not source.is_floating_point()
            or source.ndim == 0
        ):
            raise ValueError(
                f"load_hf_shards_from_cpu requires ordinary contiguous floating-point CPU parameters: {name}"
            )
        placeholders[id(source)] = nn.Parameter(
            torch.empty_like(source, device="meta"), requires_grad=source.requires_grad
        )
    for name, source in sources.items():
        parent, _, attr = name.rpartition(".")
        model.get_submodule(parent).register_parameter(attr, placeholders[id(source)])
    return sources


def load_cpu_parameter_shards(
    model: nn.Module, sources: dict[str, nn.Parameter], device: torch.device
) -> None:
    """Copy CPU weight slices into the local storage selected by FSDP2."""
    # Include persistent buffers and extra state from the wrapped model. FSDP2
    # has already moved the initialized buffers, including non-persistent ones.
    state = model.state_dict()
    materialized = {}
    for name, target in model.named_parameters(remove_duplicate=False):
        source = sources[name]
        if id(source) not in materialized:
            if not target.is_meta:
                raise ValueError(
                    f"Expected a meta parameter before shard loading: {name}"
                )
            rows = _local_parameter_rows(name, target)
            materialized[id(source)] = _materialize_local_parameter(
                name, target, source.detach()[rows], device
            )
        state[name] = materialized[id(source)]
    model.load_state_dict(state, strict=True, assign=True)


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
