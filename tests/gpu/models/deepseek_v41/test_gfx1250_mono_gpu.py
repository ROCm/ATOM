# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step's host side where its modules need a GPU: aiter's blockscale
GEMM, the mono dispatch and the step's sampling columns."""

from types import SimpleNamespace

import pytest


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "compilation_config": SimpleNamespace(level=0),
        "kv_cache_dtype": "fp4",
        "index_cache_dtype": "fp4",
        "index_cache_layout": "natural",
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def make_host(monkeypatch):
    """The gfx1250 host modules with the deployment probes pinned (the real aiter stack)."""
    import torch
    from torch import nn

    from atom.models.deepseek_v41.mono import gfx1250
    from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
    from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
    from atom.models.deepseek_v41.mono.kernels.dims import Dims
    from atom.mono.runtime import deployment, prebuilt_co

    # these tests read the shipped manifest's constants whatever FlyDSL the image carries: the loader's own
    # toolchain refusal is tested in tests/mono (a fake FlyDSL), not here
    monkeypatch.setattr(prebuilt_co, "_check_toolchain", lambda path, data: None)
    real_device_refusal = config.device_refusal
    # the deployment tests must not depend on the GPU they run on: the device gate stands down
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)
    return SimpleNamespace(
        torch=torch,
        nn=nn,
        gfx1250=gfx1250,
        config=config,
        dispatch=dispatch,
        gate_query=gate_query,
        Dims=Dims,
        real_device_refusal=real_device_refusal,
    )


@pytest.fixture
def host(monkeypatch):
    return make_host(monkeypatch)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(host, monkeypatch):
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch

    monkeypatch.setattr(host.gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter, metadata_builder=None):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(host.dispatch, "install_single_step", install)
    cfg = atom_config()
    assert (
        mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None)
        == "single"
    )
    assert seen["args"] == ("m", cfg, "d")


def test_sampling_columns_take_the_runners_greedy_test_and_clamp(host):
    """A request's greedy flag is ``is_greedy``, a sampled one's inverse temperature the fp32 reciprocal of ModelRunner's clamp on
    both sides of ``SAMPLER_EPS``; greedy requests and rows past the batch read 1."""
    import numpy as np

    from atom.models.deepseek_v41.mono.gfx1250 import inputs
    from atom.sampling_params import SAMPLER_EPS, is_greedy

    eps = np.float32(SAMPLER_EPS)
    temps = np.array(
        [0.0, 1e-12, eps, np.nextafter(eps, np.float32(1)), 1e-7, 0.7], np.float32
    )
    top_ps = np.full(len(temps), 0.9, np.float32)
    sp = inputs.static_sampling_columns(temps, top_ps)
    rows = len(temps) * host.config.ROWS_PER_REQ
    clamped = np.maximum(temps, eps).astype(np.float32)
    greedy = is_greedy(temps)
    assert greedy.tolist() == [True, True, True, False, False, False]
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    per_row = np.repeat(np.arange(len(temps)), host.config.ROWS_PER_REQ)
    assert np.array_equal(sp[:rows, 0], inv_t[per_row])
    assert np.array_equal(sp[:rows, 4], inv_t[per_row])
    assert np.array_equal(sp[:rows, 1], np.where(greedy, 1.0, top_ps)[per_row])
    assert np.array_equal(sp.view(np.int32)[:rows, 3], greedy[per_row])
    assert (sp[rows:, [0, 1, 4]] == 1).all() and (
        sp.view(np.int32)[rows:, 3] == 1
    ).all()
