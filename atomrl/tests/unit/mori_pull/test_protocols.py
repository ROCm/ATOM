# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every adapter and live-rank side implements the protocol it is used through."""

import importlib

import pytest
from atomrl.mori_pull.adapters import protocols

SIDES = [
    ("trainers.megatron.runtime", "MegatronRuntimeSide", protocols.Side),
    ("trainers.megatron.runtime", "MegatronChunksSide", protocols.Side),
    ("rollouts.vllm.runtime", "VllmRuntimeSide", protocols.RolloutSide),
    ("trainers.megatron.adapter", "MegatronAdapter", protocols.TrainerPlanner),
    ("trainers.factory.adapter", "FactoryTrainerAdapter", protocols.TrainerPlanner),
    ("rollouts.vllm.adapter", "VllmAdapter", protocols.RolloutPlanner),
    ("trainers.megatron.model", "MegatronFactory", protocols.TrainerModelFactory),
]


def _members(proto) -> set[str]:
    return {
        n
        for c in proto.__mro__
        if c is not object and c.__name__ not in ("Protocol", "Generic")
        for n, v in vars(c).items()
        if callable(v) and not n.startswith("_")
    } | {n for n in getattr(proto, "__annotations__", {}) if not n.startswith("_")}


@pytest.mark.parametrize("module,name,proto", SIDES)
def test_implements_protocol(module, name, proto):
    cls = getattr(importlib.import_module(f"atomrl.mori_pull.adapters.{module}"), name)
    assert proto in cls.__mro__
    # ``hasattr`` also finds the protocol's own empty stubs, so look only at what the
    # class and its non-protocol bases define.
    own = [c for c in cls.__mro__ if c is not object and c not in proto.__mro__]
    missing = [
        m
        for m in _members(proto)
        if not any(m in vars(c) or m in getattr(c, "__annotations__", {}) for c in own)
    ]
    assert not missing, f"{name} lacks {missing} of {proto.__name__}"
