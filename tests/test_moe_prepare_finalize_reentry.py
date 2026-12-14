# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A parallel switch reruns init_prepare_finalize after it adopts the weights:
the second call keeps the expert-parallel transport and takes the new quant
config, instead of building a second transport."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def moe_mod():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.moe")


def _method_cls(moe_mod):
    return type("_Method", (_MethodMixin, moe_mod.FusedMoEMethodBase), {})


class _MethodMixin:
    def __init__(self):
        self.moe = object()
        self.fused_experts = None
        self.topk_indices_dtype = None
        self.calls = 0

    def get_fused_moe_quant_config(self, layer):
        self.calls += 1
        return f"qc{self.calls}"

    def maybe_make_prepare_finalize(self):
        raise AssertionError("the transport must not be built again")

    def create_weights(self, *args, **kwargs):
        pass

    def apply(self, *args, **kwargs):
        pass


def test_reentry_keeps_the_transport_and_takes_the_new_quant_config(moe_mod):
    m = _method_cls(moe_mod)()
    pf = SimpleNamespace(bound=0)
    pf.bind_mega_transport = lambda layer, method: setattr(pf, "bound", pf.bound + 1)
    m.fused_experts = SimpleNamespace(prepare_finalize=pf, quant_config="qc0")
    inits = []
    layer = SimpleNamespace(_comm_fused_moe=SimpleNamespace(initialize=inits.append))
    m.init_prepare_finalize(layer)
    assert m.fused_experts.quant_config == "qc1"
    assert pf.bound == 1
    assert inits == [layer]
