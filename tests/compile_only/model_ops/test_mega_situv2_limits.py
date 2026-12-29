# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER's own MegaMoE limits on Kimi-K3's SiTUv2 experts at EP8. The CPU suite
(tests/model_ops/test_comm_fused_moe.py) replaces AITER's answer."""

from types import SimpleNamespace

import pytest
from aiter import ActivationType
from aiter.jit.utils import chip_info

from atom.model_ops.fused_moe.flydsl_mega_experts import refuse_unsupported_situv2


@pytest.fixture(autouse=True)
def aiter_quant_arch(monkeypatch):
    # AITER's quant module probes the driver at import, ignoring ARCH.
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx950")


def _kimi_k3_experts(ep_size=8, max_num_tokens=16384):
    return SimpleNamespace(
        prefix="model.layers.1.block_sparse_moe.experts",
        activation=ActivationType.Situv2,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        hidden_size=3584,
        intermediate_size_per_partition=3072,
        moe_config=SimpleNamespace(
            ep_size=ep_size,
            num_experts=896,
            experts_per_token=16,
            max_num_tokens=max_num_tokens,
        ),
    )


@pytest.mark.parametrize("quant", ["a8w4", "a4w4"])
def test_kimi_k3_at_ep8_is_within_aiters_limits(monkeypatch, quant):
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", quant)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    refuse_unsupported_situv2(_kimi_k3_experts())


@pytest.mark.parametrize(
    ("arch", "layout", "limit"),
    [
        ("gfx950", {"max_num_tokens": 10240}, "max_tok_per_rank=10240"),
        ("gfx950", {"ep_size": 16}, "world_size=16"),
        ("gfx942", {}, "gfx942"),
    ],
)
def test_kimi_k3_past_aiters_limits_is_refused(monkeypatch, arch, layout, limit):
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    with pytest.raises(ValueError, match=limit):
        refuse_unsupported_situv2(_kimi_k3_experts(**layout))
