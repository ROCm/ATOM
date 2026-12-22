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

"""A weight is not overwritten before its readers are done: the write paths
that reach aiter's quant_type dispatch or `atom.model_ops.utils` (aiter reads
the chip architecture out of rocminfo). The FP8 requantize, which needs no
GPU, is tests/compile_only/test_weight_sync_inplace_ordering.py; why, and the
rest of the paths: tests/test_weight_sync_inplace_ordering.py.
"""

from types import SimpleNamespace

import torch
from torch import nn
from weight_sync_inplace_ordering_helpers import moe_model, record_fences, updater_of

import atom.rollout.weight_updater as wu

# ── the MoE expert path ───────────────────────────────────────────────────


def test_expert_relayout_waits_first(monkeypatch):
    """The relayout is the second in-place write to these slices, and the one
    a graph is most likely to catch half-done: a half-permuted expert reads as
    plausible garbage rather than as an error."""
    import atom.model_ops.utils as utils_mod

    model, param, _ = moe_model()
    updater = updater_of(model)
    seen = record_fences(monkeypatch)
    order = []
    monkeypatch.setattr(
        wu.WeightUpdaterMixin,
        "_await_readers_of",
        lambda self, p: (order.append("wait"), seen.append((p, p.data.clone())))[0],
        raising=True,
    )
    monkeypatch.setattr(
        utils_mod,
        "shuffle_expert_slices",
        lambda *a, **k: order.append("shuffle"),
        raising=True,
    )
    updater._expert_relayout_pending[(model.mlp.experts, "w13_weight")] = {
        0: {"w1", "w3"}
    }

    updater._finalize_expert_weight_sync()

    assert order == ["wait", "shuffle"]
    assert [p for p, _ in seen] == [param]


# ── the FP8 post-process ──────────────────────────────────────────────────


def test_post_process_waits_before_the_shuffle(monkeypatch):
    from aiter import QuantType, dtypes

    import atom.model_ops.utils as utils_mod

    order = []
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1")
    monkeypatch.setattr(
        utils_mod, "shuffle_weights", lambda *a, **k: order.append("shuffle")
    )
    monkeypatch.setattr(
        wu.WeightUpdaterMixin,
        "_await_readers_of",
        lambda self, p: order.append("wait"),
        raising=True,
    )
    param = nn.Parameter(torch.zeros(32, 64, dtype=torch.uint8), requires_grad=False)
    module = SimpleNamespace(
        weight_scale=None,
        quant_type=QuantType.per_1x128,
        params_dtype=dtypes.fp8,
        needs_preshuffled_weight=False,
        need_normalize_e4m3fn_to_e4m3fnuz=False,
    )

    updater_of()._post_process_fp8_weight(module, param)

    assert order == ["wait", "shuffle"]


# ── the e4m3fnuz conversion ───────────────────────────────────────────────


def test_converting_an_e4m3fn_weight_keeps_both_addresses():
    """When the conversion does have work to do, it writes the scale in place.

    The weight's own rebind stays: `normalize_e4m3fn_to_e4m3fnuz` fixes its
    bytes through an int8 view of the same storage and hands back that storage
    with a reinterpreted dtype, so the address a captured graph holds does not
    move. The scale is a new tensor, and that one does.
    """
    param = nn.Parameter(
        torch.zeros(4, 4, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    weight_scale = nn.Parameter(torch.full((4, 1), 3.0), requires_grad=False)
    module = SimpleNamespace(
        weight_scale=weight_scale,
        quant_type=None,
        need_normalize_e4m3fn_to_e4m3fnuz=True,
    )
    scale_ptr = weight_scale.data_ptr()
    param_ptr = param.data_ptr()

    updater_of()._post_process_fp8_weight(module, param)

    assert weight_scale.data.flatten()[0].item() == 6.0, "converted exactly once"
    assert weight_scale.data_ptr() == scale_ptr
    assert param.data_ptr() == param_ptr
    assert param.dtype == torch.float8_e4m3fnuz
