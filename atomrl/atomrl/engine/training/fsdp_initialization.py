# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Modified by Advanced Micro Devices, Inc.
# Source: https://github.com/verl-project/verl/blob/8357f1e0a7ce4c06dc970c2c637d49b33815f5cc/verl/utils/fsdp_utils.py
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU/meta construction and full-state distribution for FSDP2.

Uses the initialization approach of verl/miles: keep the source HF model on
CPU, shard before materializing, then use PyTorch's full-state broadcast API.
This module handles initialization only, not runtime parameter offload.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


def uses_full_shard(config: dict[str, Any] | None) -> bool:
    return bool(
        config
        and config.get("enabled", True)
        and config.get("strategy", "full_shard").lower() == "full_shard"
        and dist.is_initialized()
    )


def check_state_dict_api() -> None:
    from packaging.version import Version

    # verl also avoids the native 2.6 full-state loader: its broadcast path can
    # materialize the full state on GPU. Do not silently reintroduce that peak.
    if Version(torch.__version__.split("+")[0]) < Version("2.7"):
        raise RuntimeError("FSDP2 broadcast initialization requires PyTorch >= 2.7")


def hf_init_context(
    model_name: str, model_config: dict[str, Any], fsdp_config: dict[str, Any] | None
) -> AbstractContextManager:
    """Only consumers that will complete FSDP initialization may request meta."""
    if not uses_full_shard(fsdp_config):
        return torch.device("cpu")
    check_state_dict_api()
    if not model_name or model_config.get("use_tiny_lm", False):
        return torch.device("cpu")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    # Match verl/miles' conservative tied-embedding construction. Both model
    # construction and later wrapping must preserve shared Parameter identity.
    if dist.get_rank() == 0 or getattr(config, "tie_word_embeddings", False):
        return torch.device("cpu")
    from accelerate import init_empty_weights

    # Keep non-persistent buffers initialized; many rotary implementations
    # create them outside the serialized state dict.
    return init_empty_weights(include_buffers=False)


def validate_model_layout(model: nn.Module, *, require_source: bool = True) -> None:
    """Check structure and aliases before entering tensor collectives."""
    aliases: dict[int, str] = {}
    params = []
    for name, param in model.named_parameters(remove_duplicate=False):
        canonical = aliases.setdefault(id(param), name)
        params.append((name, tuple(param.shape), str(param.dtype), canonical))
    buffers = [
        (name, tuple(buf.shape), str(buf.dtype))
        for name, buf in sorted(model.named_buffers())
    ]
    layout = (params, buffers)
    invalid_source = []
    if require_source and dist.get_rank() == 0:
        invalid_source = [
            name
            for name, value in list(model.named_parameters())
            + list(model.named_buffers())
            if value.is_meta
        ]
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (layout, invalid_source))
    if any(other != reports[0][0] for other, _ in reports[1:]):
        raise ValueError(
            "FSDP2 model parameter/buffer layouts or aliases differ across ranks"
        )
    if reports[0][1]:
        raise ValueError(f"Source rank has uninitialized meta tensors: {reports[0][1]}")


@torch.no_grad()
def load_full_state(
    model: nn.Module, state: dict[str, Any], *, cpu_offload: bool
) -> None:
    """Fill an already sharded model from rank zero without replacing its layout."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    if dist.get_rank() == 0:
        model.to(device)
    else:
        model.to_empty(device=device)
    set_model_state_dict(
        model,
        state,
        options=StateDictOptions(
            full_state_dict=True, broadcast_from_rank0=True, cpu_offload=cpu_offload
        ),
    )
    # Includes non-persistent buffers (e.g. RoPE). Sort to guarantee matching
    # collective order, including models with heterogeneous buffer shapes.
    for _, buffer in sorted(model.named_buffers()):
        dist.broadcast(buffer, src=0)
    if cpu_offload:
        # Go through FSDPModule._apply so FSDP refreshes its sharded parameter
        # references. Keep both persistent and non-persistent buffers on device.
        buffer_ids = {id(buffer) for buffer in model.buffers()}
        model._apply(
            lambda tensor: tensor if id(tensor) in buffer_ids else tensor.cpu()
        )
    if any(param.is_meta for param in model.parameters()):
        raise RuntimeError("FSDP2 initialization left parameters on meta")
