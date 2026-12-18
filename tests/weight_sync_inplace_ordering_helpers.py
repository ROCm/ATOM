# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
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

"""A weight updater whose fences are recorded with the bytes they saw, and a
layer holding the fused expert buffers: shared by
`test_weight_sync_inplace_ordering`, `compile_only.test_weight_sync_inplace_ordering`
and `gpu.test_weight_sync_inplace_ordering`."""

import torch
from conftest import atom_config_double
from torch import nn

import atom.rollout.weight_updater as wu
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

HIDDEN = 8
INTERMEDIATE = 4
EXPERTS = 2


def updater_of(model=None, world_size=1):
    class _Updater(WeightUpdaterMixin):
        device = torch.device("cpu")
        label = "test"
        rank = 0
        config = atom_config_double()
        attn_family = Family.MHA

        def clear_kv_cache(self):
            pass

    updater = _Updater()
    updater._init_weight_updater()
    updater.world_size = world_size
    updater.model = model if model is not None else nn.Module()
    return updater


def record_fences(monkeypatch):
    """Capture each fenced buffer's contents at the moment its fence fired.

    A fence that runs after its write sees the new bytes; one that runs before
    sees the old ones. That difference is the bug, so it is what gets asserted.
    """
    seen = []
    monkeypatch.setattr(
        wu.WeightUpdaterMixin,
        "_await_readers_of",
        lambda self, param: seen.append((param, param.data.clone())),
        raising=True,
    )
    return seen


def moe_model(dtype=torch.bfloat16, fused_leaves=False):
    """A layer holding the fused expert buffers, plus a recording loader.

    `FusedMoE`'s real loader needs a device; what is under test here is the
    fence in front of whatever loader is reached, so a stub that writes the
    slice it is given is the right stand-in.
    """
    written = []

    def weight_loader(param, tensor, weight_name=None, shard_id=None, expert_id=0):
        written.append((shard_id, expert_id))
        lo = 0 if shard_id == "w1" else INTERMEDIATE
        rows = slice(lo, lo + INTERMEDIATE)
        if tensor.dim() == 3:
            # A fused tensor covers every expert; the loader is handed one
            # half of the intermediate dim at a time, (E, I, H).
            param.data[:, rows].copy_(tensor)
        else:
            param.data[expert_id, rows].copy_(tensor)

    experts = nn.Module()
    experts.w13_weight = nn.Parameter(
        torch.zeros(EXPERTS, 2 * INTERMEDIATE, HIDDEN, dtype=dtype),
        requires_grad=False,
    )
    experts.weight_loader = weight_loader

    def relayout(param_name, expert_ids):
        from atom.model_ops import utils

        utils.shuffle_expert_slices(getattr(experts, param_name), expert_ids)

    experts.relayout_synced_experts = relayout
    experts.expert_map = None
    experts.num_redundant_experts = 0
    mlp = nn.Module()
    mlp.experts = experts
    model = nn.Module()
    model.mlp = mlp
    if not fused_leaves:
        model.get_expert_mapping = lambda: [
            ("experts.w13_weight", "experts.0.gate_proj.weight", 0, "w1"),
        ]
    return model, experts.w13_weight, written
