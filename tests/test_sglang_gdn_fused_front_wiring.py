# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused GDN verify front's host wiring, on CPU.

Which conv kernel causal_conv1d_update launches with and without `gating`, and with
what; that the gating kernel takes and passes on every argument of the conv kernel;
which launches the SGLang plugin's verify front asks for; and where a layer's choice
comes from. The kernels themselves run in the GPU tests
(tests/plugin/test_sglang_gdn_replayssm_fused_front.py and
tests/gpu/model_ops/test_causal_conv1d_gating_gpu.py).
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

GATE_POINTERS = ("A_log_ptr", "a_ptr", "b_ptr", "dt_bias_ptr", "g_ptr", "beta_ptr")
GATE_ARGS = set(GATE_POINTERS) | {
    "stride_a_token",
    "stride_b_token",
    "NUM_GATE_HEADS",
    "BLOCK_GATE_HEADS",
    "GATE_BETA",
    "GATE_THRESHOLD",
}
# The keyword arguments of the conv launch every other caller makes.
CONV_META = {
    "HAS_BIAS",
    "KERNEL_WIDTH",
    "SILU_ACTIVATION",
    "IS_VARLEN",
    "IS_APC_ENABLED",
    "IS_SPEC_DECODING",
    "NP2_STATELEN",
    "USE_PAD_SLOT",
    "BLOCK_N",
}
# One TP2 rank of 2 key and 6 value heads of dim 128, a width-4 conv, 3 draft tokens.
K_DIM, V_DIM, HEADS, WIDTH, DRAFT, BATCH = 256, 768, 6, 4, 3, 4
CONV_DIM = 2 * K_DIM + V_DIM
TOKENS = BATCH * DRAFT


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            conv=load("atom.model_ops.mamba_ops.causal_conv1d"),
            plugin=load("atom.plugin.sglang.attention_backend.attention_gdn"),
        )


class _Launches:
    """Stands in for a kernel's `[grid](...)` launches: records each one's keywords."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append(kwargs)


class _Recorder:
    def __init__(self, result):
        self.calls, self.result = [], result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.fixture
def launches(mods, monkeypatch):
    recorded = SimpleNamespace(conv=_Launches(), gating=_Launches())
    monkeypatch.setattr(mods.conv, "_causal_conv1d_update_kernel", recorded.conv)
    monkeypatch.setattr(
        mods.conv, "_causal_conv1d_update_gating_kernel", recorded.gating
    )
    # The CPU job's Triton stand-in has no next_power_of_2.
    monkeypatch.setattr(
        mods.conv.triton, "next_power_of_2", lambda n: 1 << (int(n) - 1).bit_length()
    )
    return recorded


def _update(conv, gating=None):
    """A speculative varlen call, shaped like the plugin's verify front."""
    x = torch.randn(TOKENS, CONV_DIM + 16)[:, :CONV_DIM]
    return conv.causal_conv1d_update(
        x,
        torch.randn(BATCH + 2, CONV_DIM, WIDTH + DRAFT - 2),
        torch.randn(CONV_DIM, WIDTH),
        K_DIM,
        V_DIM,
        None,
        "silu",
        conv_state_indices=torch.arange(1, BATCH + 1, dtype=torch.int32),
        num_accepted_tokens=torch.ones(BATCH, dtype=torch.int32),
        query_start_loc=torch.arange(0, (BATCH + 1) * DRAFT, DRAFT, dtype=torch.int32),
        max_query_len=DRAFT,
        validate_data=True,
        gating=gating,
    )


def test_conv_without_gating_launches_the_conv_kernel_as_before(mods, launches):
    assert len(_update(mods.conv)) == 3
    assert not launches.gating.calls
    (kw,) = launches.conv.calls
    # No gate argument reaches Triton's launcher, which handles every argument
    # on every launch.
    assert set(kw) == CONV_META


def test_conv_with_gating_launches_the_gating_kernel(mods, launches):
    ab = torch.randn(TOKENS, 2 * HEADS + 4, dtype=torch.bfloat16)
    a, b = ab[:, :HEADS], ab[:, HEADS : 2 * HEADS]
    A_log, dt_bias = torch.randn(HEADS), torch.randn(HEADS)
    q, k, v, g, beta = _update(mods.conv, mods.conv.GDNGating(A_log, a, b, dt_bias))
    assert not launches.conv.calls
    (kw,) = launches.gating.calls
    assert set(kw) == CONV_META | GATE_ARGS
    for name, tensor in zip(GATE_POINTERS, (A_log, a, b, dt_bias, g, beta)):
        assert kw[name] is tensor, name
    assert (kw["stride_a_token"], kw["stride_b_token"]) == (ab.stride(0), ab.stride(0))
    assert (kw["NUM_GATE_HEADS"], kw["BLOCK_GATE_HEADS"]) == (HEADS, 8)
    assert (kw["GATE_BETA"], kw["GATE_THRESHOLD"]) == (1.0, 20.0)
    # As fused_gdn_gating returns them: g in fp32, beta in b's dtype.
    assert g.shape == beta.shape == (1, TOKENS, HEADS)
    assert (g.dtype, beta.dtype) == (torch.float32, torch.bfloat16)
    assert q.shape == k.shape == (TOKENS, K_DIM) and v.shape == (TOKENS, V_DIM)


CONV_SOURCE = (
    Path(__file__).resolve().parents[1] / "atom/model_ops/mamba_ops/causal_conv1d.py"
)


def _parameters(kernel):
    """(name, annotation) of each of a kernel's parameters, in order."""
    args = kernel.args
    return [
        (a.arg, a.annotation and ast.unparse(a.annotation))
        for a in args.posonlyargs + args.args + args.kwonlyargs
    ]


def test_gating_kernel_takes_and_passes_on_every_conv_argument():
    # The CPU suite never compiles the gating kernel (its GPU tests run in
    # tests/gpu), so this is what catches, without a GPU, a change to the conv
    # kernel's parameters that the gating kernel does not follow.
    kernels = {
        node.name: node
        for node in ast.parse(CONV_SOURCE.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
    }
    conv = _parameters(kernels["_causal_conv1d_update_kernel"])
    gating = kernels["_causal_conv1d_update_gating_kernel"]
    # causal_conv1d_update launches both kernels with the same leading arguments.
    assert _parameters(gating)[: len(conv)] == conv
    (call,) = [
        node
        for node in ast.walk(gating)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_causal_conv1d_update_kernel"
    ]
    assert not call.args
    passed = {kw.arg: getattr(kw.value, "id", None) for kw in call.keywords}
    assert passed == {name: name for name, _ in conv}


def _layer(plugin, monkeypatch, flag):
    """An SGLangGatedDeltaNet built through its own __init__ (the base class's left
    out) with ATOM_SGLANG_REPLAYSSM_FUSED_FRONT set to `flag` (None: unset)."""
    monkeypatch.setattr(
        plugin.GatedDeltaNet,
        "__init__",
        lambda self, *args, **kwargs: torch.nn.Module.__init__(self),
    )
    if flag is None:
        monkeypatch.delenv("ATOM_SGLANG_REPLAYSSM_FUSED_FRONT", raising=False)
    else:
        monkeypatch.setenv("ATOM_SGLANG_REPLAYSSM_FUSED_FRONT", flag)
    layer = plugin.SGLangGatedDeltaNet()
    layer.layer_num, layer.tp_size = 3, 2
    layer.num_k_heads, layer.num_v_heads = 2 * K_DIM // 128, 2 * HEADS
    layer.head_k_dim = layer.head_v_dim = 128
    layer.activation = "silu"
    layer.A_log, layer.dt_bias = torch.randn(HEADS), torch.randn(HEADS)
    layer.conv1d = SimpleNamespace(weight=torch.randn(CONV_DIM, 1, WIDTH), bias=None)
    return layer


def _front_inputs(layer):
    slots = BATCH + 3
    # SGLang's deduplicated sliding window: a [slot, DRAFT, dim, width - 1] view of
    # one [slot, dim, DRAFT + width - 2] row per slot.
    phys = torch.zeros(slots, CONV_DIM, DRAFT + WIDTH - 2)
    window = phys.as_strided(
        (slots, DRAFT, CONV_DIM, WIDTH - 1),
        (phys.stride(0), phys.stride(2), phys.stride(1), phys.stride(2)),
    )
    mixed = torch.randn(TOKENS, CONV_DIM + 16)[:, :CONV_DIM]
    ab = torch.randn(TOKENS, 2 * HEADS)
    return {
        "layer_cache": SimpleNamespace(
            intermediate_conv_window=[window],
            temporal=torch.zeros(slots, HEADS, 128, 128),
        ),
        "conv_states": torch.randn(slots, CONV_DIM, WIDTH - 1),
        "cache_indices": torch.arange(1, BATCH + 1, dtype=torch.int32),
        "mixed_blocks": mixed.view(BATCH, DRAFT, CONV_DIM),
        "a_blocks": ab[:, :HEADS].view(BATCH, DRAFT, HEADS),
        "b_blocks": ab[:, HEADS:].view(BATCH, DRAFT, HEADS),
        "conv_weights": layer.conv1d.weight.view(CONV_DIM, WIDTH),
        "bs": BATCH,
        "draft_token_num": DRAFT,
    }


@pytest.mark.parametrize("flag,expected", [("1", True), ("0", False), (None, False)])
def test_layer_reads_the_flag_when_built(mods, monkeypatch, flag, expected):
    assert _layer(mods.plugin, monkeypatch, flag).replayssm_fused_front is expected


@pytest.mark.parametrize("fuse", [True, False])
def test_spec_front_asks_for_one_launch_or_two(mods, monkeypatch, fuse):
    plugin = mods.plugin
    layer = _layer(plugin, monkeypatch, None)
    inputs = _front_inputs(layer)
    qkv = (
        torch.zeros(TOKENS, K_DIM),
        torch.zeros(TOKENS, K_DIM),
        torch.zeros(TOKENS, V_DIM),
    )
    g, beta = torch.zeros(1, TOKENS, HEADS), torch.zeros(1, TOKENS, HEADS)
    conv = _Recorder(qkv + (g, beta) if fuse else qkv)
    gating = _Recorder((g, beta))
    monkeypatch.setattr(plugin, "causal_conv1d_update", conv)
    monkeypatch.setattr(plugin, "fused_gdn_gating", gating)
    out = layer._spec_conv_qkv(**inputs, fuse_gating=fuse)
    assert out[3] is g and out[4] is beta
    ((_, kwargs),) = conv.calls
    a = inputs["a_blocks"].reshape(TOKENS, -1)
    b = inputs["b_blocks"].reshape(TOKENS, -1)
    if fuse:
        assert not gating.calls
        passed = kwargs["gating"]
        assert passed.A_log is layer.A_log and passed.dt_bias is layer.dt_bias
        assert passed.a.data_ptr() == a.data_ptr() and torch.equal(passed.a, a)
        assert passed.b.data_ptr() == b.data_ptr() and torch.equal(passed.b, b)
    else:
        assert kwargs["gating"] is None
        ((args, _),) = gating.calls
        assert args[0] is layer.A_log and args[3] is layer.dt_bias
        assert torch.equal(args[1], a) and torch.equal(args[2], b)


@pytest.mark.parametrize("flag", ["1", "0"])
def test_replayssm_verify_passes_the_layer_choice(mods, monkeypatch, flag):
    plugin = mods.plugin
    layer = _layer(plugin, monkeypatch, flag)
    front = (
        torch.zeros(1, TOKENS, 2, 128),
        torch.zeros(1, TOKENS, 2, 128),
        torch.zeros(1, TOKENS, HEADS, 128),
        torch.zeros(1, TOKENS, HEADS),
        torch.zeros(1, TOKENS, HEADS),
    )
    seen = []

    def spec_conv_qkv(**kwargs):
        seen.append(kwargs["fuse_gating"])
        return front

    monkeypatch.setattr(layer, "_spec_conv_qkv", spec_conv_qkv)
    monkeypatch.setattr(plugin, "prepare_layer", lambda *args, **kwargs: (None,) * 6)
    # The verify route is the one the ring resolved when it was allocated.
    routes = []
    monkeypatch.setattr(plugin, "replay_runtime", lambda: SimpleNamespace(route="mm"))
    monkeypatch.setattr(
        plugin,
        "replayssm_gated_delta_rule",
        lambda **kwargs: routes.append(kwargs["route"]),
    )
    layer._verify_replayssm(
        req_to_token_pool=None,
        ssm_states=None,
        output_blocks=torch.zeros(BATCH, DRAFT, HEADS, 128),
        **_front_inputs(layer),
    )
    assert seen == [flag == "1"]
    assert routes == ["mm"]


@pytest.mark.parametrize("flag, fused", [(None, True), ("1", True), ("0", False)])
def test_native_layer_reads_the_fused_gate_switch_when_built(
    mods, monkeypatch, flag, fused
):
    # Native ATOM's GatedDeltaNet, through its real __init__: ATOM_GDN_FUSED_GATE
    # (default on, `0` rolls back to the separate gating launch) is read once,
    # when the layer is built.
    native = mods.plugin.GatedDeltaNet
    monkeypatch.setitem(
        native.__init__.__globals__,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    if flag is None:
        monkeypatch.delenv("ATOM_GDN_FUSED_GATE", raising=False)
    else:
        monkeypatch.setenv("ATOM_GDN_FUSED_GATE", flag)
    layer = native(
        hidden_size=64,
        num_k_heads=2,
        num_v_heads=HEADS,
        head_k_dim=128,
        head_v_dim=128,
        key_dim=K_DIM,
        value_dim=V_DIM,
        dt_bias=torch.zeros(HEADS),
        A_log=torch.zeros(HEADS),
        conv1d=None,
        activation="silu",
    )
    assert layer.gdn_fused_gate is fused
    # Read when built, not per forward.
    monkeypatch.setenv("ATOM_GDN_FUSED_GATE", "0" if fused else "1")
    assert layer.gdn_fused_gate is fused
