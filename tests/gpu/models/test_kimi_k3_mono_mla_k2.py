# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2 on Kimi-K3's full-attention (MLA) layers: the K3 mono runner's step and
builds, and the model's ``forward_pre_o``. The runner imports FlyDSL and
AITER's kernels and the model module imports the GPU stack; which layers bind
is checked in tests/models/test_kimi_k3_mono_mla_k2.py. Whether K2 is right on
those layers (per-layer error, step time, GSM8K) needs a running deployment.
"""

from types import SimpleNamespace

import pytest
import torch

from atom.models.kimi_k3.mono.config import Dims
from atom.mono.runtime.consensus import MonoUnsupported

LAYERS = 93  # Kimi-K3


def test_k2_tags_stay_clear_of_k1_s():
    from atom.models.kimi_k3.mono.runner import K2_TAG0

    k1_tags = {i + 1 for i in range(LAYERS)}  # ``Mailbox``: tag = layer + 1
    k2_tags = {K2_TAG0 + i for i in range(LAYERS)}
    assert not k1_tags & k2_tags
    assert max(k2_tags) < 2**31  # a mailbox word is an Int32


# ------------------------------------------------------------------- runner
@pytest.fixture
def runner_module():
    from atom.models.kimi_k3.mono import runner

    return runner


ROWS, HIDDEN = 4, 8


def _k2_layer(calls, core):
    def seam(prefix, blocks, add, add2):
        calls["seam"] = (prefix, blocks, add, add2)
        return "normed", calls["new_prefix"]

    def forward_pre_o(positions, normed):
        calls["attn"] = (positions, normed)
        return core

    return SimpleNamespace(
        self_attention_attn_res=seam,
        self_attn=SimpleNamespace(forward_pre_o=forward_pre_o),
    )


def _ffn_only_runner(runner_module, calls, core):
    from atom.mono.runtime.aux_taps import AuxTaps

    runner = object.__new__(runner_module.K3MonoDecodeRunner)
    runner.dims = Dims(8)
    runner.aux = AuxTaps((), ())
    runner.inner = SimpleNamespace(layers={3: _k2_layer(calls, core)})
    runner._k1 = runner._fallback = lambda *a, **k: pytest.fail("not this layer's path")

    def k2(launchers, step, plan, core_in, prefix, blocks, post=None):
        assert post is None, "no MLA post fold on this layer"
        calls["k2"] = (launchers, plan, core_in, prefix, blocks)
        return "k2 out"

    runner._k2 = k2
    return runner


def _step(runner_module, core):
    from atom.models.kimi_k3.mono.weights import LayerPlan

    calls = {"new_prefix": torch.zeros(ROWS, HIDDEN)}
    runner = _ffn_only_runner(runner_module, calls, core)
    plan = LayerPlan(3, None, object())
    prefix, blocks = torch.ones(ROWS, HIDDEN), torch.zeros(ROWS, 4, HIDDEN)
    add, add2 = torch.full((ROWS, HIDDEN), 2.0), None
    args = ("launchers", (ROWS, 1), plan, "positions", prefix, blocks, add, add2, None)
    return runner, calls, args


def test_a_full_attention_layer_runs_its_attention_then_k2(runner_module):
    core = torch.zeros(ROWS, Dims(8).proj, dtype=torch.bfloat16)
    runner, calls, args = _step(runner_module, core)
    out = runner._layer(*args)

    _, _, plan, _, prefix, blocks, add, add2, _ = args
    seam_prefix, seam_blocks, seam_add, seam_add2 = calls["seam"]
    assert seam_prefix is prefix and seam_add is add and seam_add2 is add2
    # The whole fixed-size bank: the seam reads the layer's `before` slots itself.
    assert seam_blocks is blocks
    assert calls["attn"] == ("positions", "normed")
    # K2 gets the seam's prefix (it updates it in place), not the one it was handed
    assert calls["k2"][0] == "launchers" and calls["k2"][1] is plan
    assert calls["k2"][2] is core
    assert calls["k2"][3] is calls["new_prefix"]
    assert calls["k2"][4] is blocks
    assert out == (calls["new_prefix"], "k2 out", None)


def test_the_next_layer_is_handed_the_same_triple_a_kda_layer_returns(runner_module):
    core = torch.zeros(ROWS, Dims(8).proj, dtype=torch.bfloat16)
    runner, calls, args = _step(runner_module, core)
    prefix, ffn, shared = runner._layer(*args)
    assert prefix is calls["new_prefix"] and ffn == "k2 out" and shared is None


@pytest.mark.parametrize(
    "core",
    [
        torch.zeros(ROWS, Dims(8).proj, dtype=torch.float16),
        torch.zeros(ROWS, Dims(8).proj + 8, dtype=torch.bfloat16),
        torch.zeros(ROWS - 1, Dims(8).proj, dtype=torch.bfloat16),
        torch.zeros(Dims(8).proj, ROWS, dtype=torch.bfloat16).t(),
    ],
)
def test_a_core_k2_cannot_read_is_refused(runner_module, core):
    runner, _, args = _step(runner_module, core)
    with pytest.raises(MonoUnsupported, match="attention core"):
        runner._layer(*args)


def test_a_tile_padded_core_is_read_for_its_first_rows(runner_module):
    core = torch.zeros(ROWS + 4, Dims(8).proj, dtype=torch.bfloat16)
    runner, calls, args = _step(runner_module, core)
    runner._layer(*args)
    assert calls["k2"][2] is core


def _plan(layer_id, *, kda, moe):
    return SimpleNamespace(layer_id=layer_id, kda=kda, moe=moe, mono=kda and moe)


def _stub_moe(blocks=1):
    seam = SimpleNamespace(eps=1e-6, out_eps=1e-6)
    return SimpleNamespace(
        blocks=blocks, write_idx=-1, seam=seam, ln_eps=1e-6, w_o_s=None
    )


def _stub_kda(blocks=1):
    seam = SimpleNamespace(eps=1e-6, out_eps=1e-6)
    return SimpleNamespace(
        blocks=blocks,
        write_idx=-1,
        seam=seam,
        onorm_eps=1e-6,
        lower_bound=-5.0,
        w_in_s=None,
    )


@pytest.mark.parametrize("state16", [False, True])
def test_k2_builds_cover_full_attention_layers_and_k1_builds_do_not(
    runner_module, state16
):
    plans = [
        _plan(1, kda=_stub_kda(), moe=_stub_moe()),
        _plan(3, kda=None, moe=_stub_moe()),
        _plan(5, kda=None, moe=None),
    ]
    plan = runner_module.K3Plan(
        k1_layers=runner_module.k1_constants(plans),
        k2_layers=runner_module.k2_constants(plans),
        state_len=3,
        state16=state16,
        replay_cap=0,  # no ReplaySSM record buffers
        replay_window=0,
        diag=False,
    )
    assert sorted(plan.k2_keys(8)) == [1, 3]
    assert sorted(plan.k1_keys(8, 8)) == [1]
    assert all(k.state16 is state16 for k in plan.k1_keys(8, 8).values())
    # same blocks, same eps: the full-attention layer reuses the KDA layer's build
    keys = plan.k2_keys(8)
    assert keys[1] == keys[3]
    # one K1 and one K2 build name the step, no indexer
    assert len(plan.kernels((8, 8))) == 2


# ----------------------------------------------------------- forward_pre_o
def test_forward_pre_o_is_forward_without_o_proj():
    # The model module imports the GPU stack.
    from atom.models.kimi_k3 import model

    KimiFullAttention = model.KimiFullAttention

    core = torch.ones(2, 4)
    fused = []

    def gated_core(positions, hidden, fuse_o_quant=True):
        fused.append(fuse_o_quant)
        return core, None

    fake = SimpleNamespace(_gated_core=gated_core)
    assert KimiFullAttention.forward_pre_o(fake, None, None) is core
    # K2 takes the bf16 core, FP8 o_proj or not: never the gate's fused o_proj quant
    assert fused == [False]
