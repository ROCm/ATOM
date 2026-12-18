# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""A weight updater over a layer holding the fused expert buffers under ATOM's
own names: shared by `test_weight_sync_expert_routing` and
`gpu.test_weight_sync_expert_routing`."""

import torch
from conftest import atom_config_double
from torch import nn

from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

HIDDEN = 8
INTERMEDIATE = 4
EXPERTS = 2


def updater_of(model):
    class _Updater(WeightUpdaterMixin):
        device = torch.device("cpu")
        label = "test"
        rank = 0
        world_size = 1
        config = atom_config_double()
        attn_family = Family.MHA

        def clear_kv_cache(self):
            pass

    updater = _Updater()
    updater._init_weight_updater()
    updater.model = model
    return updater


def moe_model(dtype=torch.bfloat16, **module_attrs):
    """A layer holding the fused expert buffers under ATOM's own names."""
    experts = nn.Module()
    experts.w13_weight = nn.Parameter(
        torch.zeros(EXPERTS, 2 * INTERMEDIATE, HIDDEN, dtype=dtype),
        requires_grad=False,
    )
    experts.w2_weight = nn.Parameter(
        torch.zeros(EXPERTS, HIDDEN, INTERMEDIATE, dtype=dtype),
        requires_grad=False,
    )
    experts.weight_loader = lambda *a, **k: None

    def relayout(param_name, expert_ids):
        from atom.model_ops import utils

        utils.shuffle_expert_slices(getattr(experts, param_name), expert_ids)

    experts.relayout_synced_experts = relayout
    experts.intermediate_size_per_partition = INTERMEDIATE
    experts.expert_map = None
    experts.num_redundant_experts = 0
    for name, value in module_attrs.items():
        setattr(experts, name, value)
    mlp = nn.Module()
    mlp.experts = experts
    model = nn.Module()
    model.mlp = mlp
    return model, experts
