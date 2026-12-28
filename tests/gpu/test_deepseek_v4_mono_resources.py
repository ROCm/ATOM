# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The V4-Pro whole-layer kernels of a 1M-token context build without a register spill.

``V4MonoDecodeRunner`` refuses a kernel whose ``scratch`` is not zero, and one refusal
turns mono off for the whole session. The 1-row ``one`` kernel and the 2-row attention
kernel of a c4 (CSA) layer sit at the VGPR edge, and a 1M context lengthens the index
top-k's key list; the build is compile-only (no GPU run).
"""

import dataclasses

import pytest

from atom.models.deepseek_v4.mono.build import (
    _build_launches,
    kernel_kwargs,
    launch_plan,
)
from atom.models.deepseek_v4.mono.config import MoeMode, V4Config
from atom.mono.runtime.abi import python_signature
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_only

MAX_SEQ = 1 << 20


@pytest.fixture(autouse=True)
def _build_for_gfx950(monkeypatch):
    # the kernels are V4-Pro's MI355X builds, whatever GPU runs the suite
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")


def _config():
    from atom.model_ops.attentions.pool_layout.v4_pool_fields import FP4_GFX950_OPUS

    fields = {f.name for f in dataclasses.fields(V4Config)}
    wanted = {
        "compress_ratio": 4,
        "kv_fp8": True,
        "max_seq": MAX_SEQ,
        "compressor_ring_rows": 8,
        "bf16_kv_roundtrip": False,
        "shared_bf16_block128": True,
        "routed_down_bf16": True,
        "compressor_projection_bf16": True,
        "attention_fp8_bf16": True,
        "indexer_hadamard": False,
        "indexer_layout": FP4_GFX950_OPUS,
        "index_topk_refresh": True,
        "index_topk_source_layer": -1,
    }
    cfg = V4Config(**{k: v for k, v in wanted.items() if k in fields})
    cfg.validate()
    return cfg


def _resources(rows):
    """Resource records of every launch of the ``rows``-row c4 refresh build."""
    cfg = _config()
    plan = launch_plan(rows, tokens_per_seq=1, attention_mode="causal")
    kwargs = kernel_kwargs(
        cfg,
        tokens_per_seq=1,
        timeline=False,
        moe_mode=MoeMode.A8W4,
        index_topk_refresh=True,
        attention_mode="causal",
        **{k: v for k, v in plan.items() if k != "launch_shape"},
    )
    out = []
    for launch in _build_launches(
        cfg, rows, 8, launch_shape=plan["launch_shape"], **kwargs
    ):
        n = sum(name != "stream" for name in python_signature(launch).parameters)
        with compile_only():
            launch(*([0] * n))
        out += list(launcher_resources(launch))
    return out


@pytest.mark.parametrize("rows", [1, 2])
def test_one_million_context_has_no_spill(rows):
    resources = _resources(rows)
    assert resources
    for r in resources:
        assert r["scratch"] == 0, r
        assert r["vgpr_spill"] == 0, r
        assert r["vgpr"] <= 256, r
