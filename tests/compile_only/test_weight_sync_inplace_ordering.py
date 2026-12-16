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

"""A weight is not overwritten before its readers are done: the FP8 requantize,
which reaches aiter's quant_type dispatch but no GPU. The other paths that
reach aiter or `atom.model_ops.utils` are tests/gpu/test_weight_sync_inplace_ordering.py;
why, and the rest of the paths: tests/test_weight_sync_inplace_ordering.py.
"""

from types import SimpleNamespace

import torch
from torch import nn
from weight_sync_inplace_ordering_helpers import updater_of

import atom.rollout.weight_updater as wu

# ── the FP8 requantize ────────────────────────────────────────────────────


def test_requantize_waits_before_the_first_write(monkeypatch):
    from aiter import QuantType

    order = []
    monkeypatch.setattr(
        wu.WeightUpdaterMixin,
        "_await_readers_of",
        lambda self, p: order.append("wait"),
        raising=True,
    )
    monkeypatch.setattr(
        wu.WeightUpdaterMixin,
        "_post_process_fp8_weight",
        lambda self, m, p: order.append("post"),
        raising=True,
    )
    param = nn.Parameter(
        torch.zeros(4, 4, dtype=torch.float8_e4m3fnuz), requires_grad=False
    )
    module = SimpleNamespace(
        weight_scale=nn.Parameter(torch.ones(4, 1), requires_grad=False),
        quant_type=QuantType.per_Token,
    )

    updater_of()._requantize_fp8_weight(
        module, "weight", param, torch.ones(4, 4, dtype=torch.float32)
    )

    assert order == ["wait", "post"], "the requantize must fence before it writes"
