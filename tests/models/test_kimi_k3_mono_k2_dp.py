# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP's host side without a GPU: which deployments and layers it binds, which
steps it serves, and what it hands the production MoE path."""

from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import

from atom.models.kimi_k3.mono import k2_dp
from atom.utils import envs


def _config(tp=1, pp=1):
    return SimpleNamespace(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def _linear(shape, dtype=torch.bfloat16, **flags):
    weight = torch.zeros(shape, dtype=dtype)
    for name, value in flags.items():
        setattr(weight, name, value)
    return SimpleNamespace(weight=weight)


def _moe(**overrides):
    moe = SimpleNamespace(
        use_latent_moe=True,
        tp_size=1,
        gate=_linear((k2_dp.EXPERTS, k2_dp.HIDDEN)),
        routed_expert_down_proj=_linear((k2_dp.LATENT, k2_dp.HIDDEN)),
        routed_expert_up_proj=_linear((k2_dp.HIDDEN, k2_dp.LATENT)),
        routed_expert_norm=lambda x: x,
        fuse_routed_norm_quant=False,
        fuse_routed_triton_mxfp4_quant=False,
        k2_dp=None,
        prefix="language_model.model.layers.4.block_sparse_moe",
    )
    for name, value in overrides.items():
        setattr(moe, name, value)
    return moe


class _Kernels:
    """``K2DpKernels``' interface without its builds: the policy's group rows
    stand in for the launches."""

    forced = None

    def serves_step(self, rows):
        return True

    def front_for(self, rows):
        return k2_dp.width_plan(rows)[0]

    def up_for(self, rows):
        return k2_dp.width_plan(rows)[1]

    def describe(self):
        return "stub"


_KERNELS = _Kernels()


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setenv("ATOM_KIMI_MONO_DP", "1")


def test_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_KIMI_MONO_DP", raising=False)
    assert envs.ATOM_KIMI_MONO_DP is False
    assert "switched off" in k2_dp.deployment_refusal(_config())


@pytest.mark.parametrize(
    "config, why",
    [(_config(tp=8), "TP 8"), (_config(pp=8), "PP > 1")],
)
def test_deployment_refusals(switched_on, config, why):
    assert why in k2_dp.deployment_refusal(config)


def test_other_arch_is_refused(switched_on, monkeypatch):
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx950")
    assert "gfx950" in k2_dp.deployment_refusal(_config())


def test_layer_binds_plain_bf16_weights():
    moe = _moe()
    layer = k2_dp.K2DpLayer(moe, "layer 4", _KERNELS)
    assert layer.w_router.data_ptr() == moe.gate.weight.data_ptr()
    assert layer.w_down.data_ptr() == moe.routed_expert_down_proj.weight.data_ptr()
    assert layer.w_up.data_ptr() == moe.routed_expert_up_proj.weight.data_ptr()


@pytest.mark.parametrize(
    "overrides, why",
    [
        ({"use_latent_moe": False}, "not a latent MoE"),
        ({"tp_size": 2}, "TP 2"),
        (
            {"gate": _linear((k2_dp.EXPERTS, k2_dp.HIDDEN), torch.float8_e4m3fn)},
            "kernels read bf16",
        ),
        (
            {
                "routed_expert_down_proj": _linear(
                    (k2_dp.LATENT, k2_dp.HIDDEN), is_shuffled=True
                )
            },
            "preshuffled",
        ),
        (
            {"routed_expert_up_proj": _linear((k2_dp.HIDDEN, k2_dp.LATENT + 128))},
            r"not \(7168, 3584\)",
        ),
        ({"routed_expert_norm": None}, "no routed expert norm"),
        ({"fuse_routed_norm_quant": True}, "folds a quant"),
    ],
)
def test_layer_refusals(overrides, why):
    with pytest.raises(k2_dp.K2DpUnsupported, match=why):
        k2_dp.K2DpLayer(_moe(**overrides), "layer 4", _KERNELS)


def test_steps_served():
    layer = k2_dp.K2DpLayer(_moe(), "layer 4", _KERNELS)
    rows = torch.zeros(160, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert layer.serves(rows)
    assert layer.serves(rows[:1])
    assert layer.serves(rows[:100])
    # past the policy's widest step, production serves
    assert not layer.serves(torch.zeros(161, k2_dp.HIDDEN, dtype=torch.bfloat16))
    assert not layer.serves(rows[:0])
    assert not layer.serves(rows.float())
    assert not layer.serves(rows[:, ::2])
    assert not layer.serves(torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16))
    normed = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    assert layer.serves_up(normed)
    assert layer.serves_up(normed[:100])  # one 112-row group
    assert not layer.serves_up(normed[:120])  # production's M = 128 kernel wins
    assert not layer.serves_up((normed, normed[:, :1]))  # a quant-folding norm's pair
    assert not layer.serves_up(rows)
    assert layer.serves_up_rows(160) and layer.serves_up_rows(64)
    assert not layer.serves_up_rows(0) and not layer.serves_up_rows(120)
    assert layer.serves_up_rows(100)
    assert not layer.serves_up_rows(1)
    assert not layer.serves_up_rows(161)


def test_width_policy():
    widest = [entry[0] for entry in k2_dp.WIDTH_POLICY]
    assert widest == sorted(widest) and widest[-1] <= k2_dp.MAX_ROWS
    for _, front, up in k2_dp.WIDTH_POLICY:
        for size in (front, up):
            assert size is None or size in k2_dp.GROUP_ROWS_CHOICES
    plan = k2_dp.width_plan
    assert plan(0) == (None, None) and plan(-8) == (None, None)
    # c64 (7-35 rows a rank): 32-row groups, production's up; 48 past 32
    assert plan(1) == plan(32) == (32, None)
    assert plan(33) == plan(48) == (48, 48)
    assert plan(49) == plan(64) == (64, 64)
    assert plan(65) == plan(80) == (80, 80)
    # c192 at k=4: one 96-, 112- or 128-row group reads the weights once
    assert plan(81) == plan(96) == (96, 96)
    assert plan(97) == plan(112) == (112, 112)
    assert plan(113) == plan(128) == (128, None)
    # two 80-row groups
    assert plan(129) == plan(144) == plan(160) == (80, 80)
    assert plan(161) == plan(512) == (None, None)
    # a forced build serves every step the buffers take
    assert plan(1, 64) == plan(512, 64) == (64, 64)
    assert plan(160, 80) == (80, 80) and plan(513, 80) == (None, None)


def test_install_binds_every_moe_layer(switched_on, monkeypatch):
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda **_: _KERNELS)
    dense = SimpleNamespace()
    served = _moe(prefix="layers.1.block_sparse_moe")
    refused = _moe(tp_size=2, prefix="layers.2.block_sparse_moe")
    layers = [
        dense,
        SimpleNamespace(block_sparse_moe=served),
        SimpleNamespace(block_sparse_moe=refused),
    ]
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers))
    )
    config = _config()
    assert k2_dp.install_k2_dp(model, config) == 1
    assert isinstance(served.k2_dp, k2_dp.K2DpLayer)
    assert refused.k2_dp is None
    # the K2-DP ops find the bound block by its prefix
    blocks = config.compilation_config.static_forward_context
    assert blocks == {"layers.1.block_sparse_moe": served}


def test_install_keeps_a_block_another_module_holds_the_prefix_of(
    switched_on, monkeypatch
):
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda **_: _KERNELS)
    moe = _moe(prefix="layers.1.block_sparse_moe")
    model = SimpleNamespace(
        language_model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)])
        )
    )
    config = _config()
    config.compilation_config.static_forward_context[moe.prefix] = object()
    assert k2_dp.install_k2_dp(model, config) == 0
    assert moe.k2_dp is None


def _block_methods():
    return gpu_stack_import("atom.models.kimi_k3.model").KimiSparseMoeBlock


class _Recorder:
    """A stand-in launch or module: records its inputs, returns a marker."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def _block(k2_dp_layer, norm_out=None):
    rows = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    block = SimpleNamespace(
        k2_dp=k2_dp_layer,
        gate=_Recorder("gate"),
        routed_expert_down_proj=_Recorder("down"),
        gate_down_proj=None,
        routed_expert_norm=_Recorder(rows if norm_out is None else norm_out),
        routed_expert_up_proj=_Recorder("prod_up"),
        _apply_routed_norm_and_up_proj=_Recorder("prod_norm_up"),
    )
    block._gate_and_down_proj = lambda x: _block_methods()._gate_and_down_proj(block, x)
    return block


def test_block_front_takes_k2_dp_where_it_serves():
    block_cls = _block_methods()
    layer = SimpleNamespace(
        serves=lambda x: x.shape[0] <= 512, front=_Recorder(("logits", "latent"))
    )
    block = _block(layer)
    x = torch.zeros(160, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert block_cls.k2_dp_front(block, x) == ("logits", "latent")
    assert not block.gate.calls and not block.routed_expert_down_proj.calls
    wide = torch.zeros(600, k2_dp.HIDDEN, dtype=torch.bfloat16)
    assert block_cls.k2_dp_front(block, wide) == ("gate", "down")
    assert block_cls.k2_dp_front(_block(None), x) == ("gate", "down")


def test_block_norm_up_falls_back_per_call():
    block_cls = _block_methods()
    layer = SimpleNamespace(
        serves_up_rows=lambda rows: rows <= 512,
        serves_up=lambda normed: isinstance(normed, torch.Tensor),
        up=_Recorder("k2dp_up"),
    )
    routed = torch.zeros(160, k2_dp.LATENT, dtype=torch.bfloat16)
    block = _block(layer)
    assert block_cls.k2_dp_norm_up(block, routed) == "k2dp_up"
    assert block.routed_expert_norm.calls and not block.routed_expert_up_proj.calls
    # a step wider than the buffers: the production norm + up as one
    assert block_cls.k2_dp_norm_up(block, torch.zeros(600, 1)) == "prod_norm_up"
    # a norm the launch does not read: its output to the production up-projection
    pair = _block(layer, norm_out=("q", "scale"))
    assert block_cls.k2_dp_norm_up(pair, routed) == "prod_up"
    assert pair.routed_expert_up_proj.calls == [(("q",), {"x_scale": "scale"})]
    assert block_cls.k2_dp_norm_up(_block(None), routed) == "prod_norm_up"


def test_install_is_a_no_op_when_switched_off(monkeypatch):
    monkeypatch.delenv("ATOM_KIMI_MONO_DP", raising=False)
    model = SimpleNamespace()
    assert k2_dp.install_k2_dp(model, _config()) == 0


def test_kernel_layout_covers_every_weight_row():
    stages = pytest.importorskip(
        "atom.models.kimi_k3.mono.kernels.stages.k2_dp_gfx1250",
        reason="needs FlyDSL",
    )
    pair_rows = stages.TASKS * stages.ROWS
    assert stages.ROUTER_PAIRS * pair_rows == k2_dp.EXPERTS
    assert stages.LATENT_PAIRS * pair_rows == k2_dp.LATENT
    assert stages.UP_CTAS * pair_rows == k2_dp.HIDDEN
    assert stages.FRONT_CTAS <= 256 and stages.UP_CTAS <= 256
    assert stages.MAX_ROWS == k2_dp.MAX_ROWS == 512
    assert stages.GROUP_ROWS_CHOICES == k2_dp.GROUP_ROWS_CHOICES


# --------------------------------------------------------------- K1-DP gate


def _shuffle_16x16(w):
    """AITER's 2-D ``shuffle_weight(w, (16, 16))`` for one-byte elements."""
    n, k = w.shape
    return (
        w.view(torch.uint8)
        .view(n // 16, 16, k // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
        .view(w.dtype)
    )


def _fp8_f_b(seed=0):
    generator = torch.Generator().manual_seed(seed)
    rows, cols = k2_dp.KDA_HEADS * k2_dp.HEAD_DIM, k2_dp.HEAD_DIM
    plain = (torch.randn(rows, cols, generator=generator) * 4).to(torch.float8_e4m3fn)
    exponents = torch.randint(110, 135, (rows // 128, cols // 128), generator=generator)
    scale = exponents.to(torch.uint8).view(torch.float8_e8m0fnu)
    weight = _shuffle_16x16(plain)
    weight.is_shuffled = True
    module = SimpleNamespace(weight=weight, weight_scale=scale)
    want = (
        plain.float() * torch.exp2(exponents.float() - 127).repeat_interleave(128, 0)
    ).to(torch.bfloat16)
    return module, want


def test_f_b_dequant_is_exact():
    module, want = _fp8_f_b()
    got = k2_dp._f_b_bf16(module, "layer 3 f_b_proj")
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, want)
    # every value survives the round trip back to FP8 at its block's scale
    assert torch.equal(got.float(), want.float())


def test_f_b_kept_where_it_is_bf16():
    weight = torch.zeros(
        k2_dp.KDA_HEADS * k2_dp.HEAD_DIM, k2_dp.HEAD_DIM, dtype=torch.bfloat16
    )
    got = k2_dp._f_b_bf16(SimpleNamespace(weight=weight), "layer 3 f_b_proj")
    assert got.data_ptr() == weight.data_ptr()


def test_f_b_refusals():
    module, _ = _fp8_f_b()
    module.weight_scale = module.weight_scale.view(torch.uint8)
    with pytest.raises(k2_dp.K2DpUnsupported, match="E8M0"):
        k2_dp._f_b_bf16(module, "layer 3 f_b_proj")
    shard = SimpleNamespace(weight=torch.zeros(1536, 128, dtype=torch.bfloat16))
    with pytest.raises(k2_dp.K2DpUnsupported, match="not"):
        k2_dp._f_b_bf16(shard, "layer 3 f_b_proj")


def _attn(heads=96, f_b=None):
    module = f_b if f_b is not None else _fp8_f_b()[0]
    return SimpleNamespace(
        num_local_heads=heads, head_dim=128, f_b_proj=module, k1_dp_f_b=None
    )


def test_gate_binds_every_kda_layer(monkeypatch):
    monkeypatch.setattr(k2_dp, "_gate_kernel_takes_f_b", lambda: True)
    kda, shard = _attn(), _attn(heads=12)
    layers = [
        SimpleNamespace(self_attn=kda),
        SimpleNamespace(self_attn=SimpleNamespace()),  # an MLA layer
        SimpleNamespace(self_attn=shard),
    ]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    assert k2_dp.install_k1_dp_gate(model) == 1
    assert kda.k1_dp_f_b.shape == (k2_dp.KDA_HEADS * k2_dp.HEAD_DIM, k2_dp.HEAD_DIM)
    assert kda.k1_dp_gate_stub.shape == (1, 1, k2_dp.KDA_HEADS, k2_dp.HEAD_DIM)
    assert shard.k1_dp_f_b is None


def test_gate_off_without_the_kernel_option(monkeypatch):
    monkeypatch.setattr(k2_dp, "_gate_kernel_takes_f_b", lambda: False)
    kda = _attn()
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=kda)])
    )
    assert k2_dp.install_k1_dp_gate(model) == 0
    assert kda.k1_dp_f_b is None


@pytest.mark.parametrize(
    "parts, gate, k2",
    [("k2,gate", True, True), ("k2", False, True), ("gate", True, False)],
)
def test_parts_switch(switched_on, monkeypatch, parts, gate, k2):
    monkeypatch.setenv("ATOM_KIMI_MONO_DP_PARTS", parts)
    monkeypatch.setattr(k2_dp, "deployment_refusal", lambda config: None)
    monkeypatch.setattr(k2_dp, "K2DpKernels", lambda **_: _KERNELS)
    monkeypatch.setattr(k2_dp, "_gate_kernel_takes_f_b", lambda: True)
    kda, moe = _attn(), _moe(prefix="layers.1.block_sparse_moe")
    layer = SimpleNamespace(self_attn=kda, block_sparse_moe=moe)
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    k2_dp.install_k2_dp(model, _config())
    assert (kda.k1_dp_f_b is not None) == gate
    assert (moe.k2_dp is not None) == k2


def test_fused_gate_reaches_the_gluon_kernel_or_nothing(monkeypatch):
    """``replayssm_kda_conv_hip`` hands f_a and the bf16 f_b_proj weight to the
    Gluon kernel; one it refuses is False (the caller makes the gate), never the
    HIP kernel, which has no gate of its own."""
    rs = gpu_stack_import("atom.model_ops.fla_ops.replayssm")
    calls = []
    op = SimpleNamespace(
        replayssm_kda_conv_gluon_supported=lambda *args: True,
        replayssm_kda_conv_gluon=lambda *args, **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(rs, "_kda_gluonconv_op", lambda: op)
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "1")
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_HIP", "1")
    names = [
        "mixed_qkv",
        "conv_state",
        "conv_weight",
        "conv_state_indices",
        "conv_state_indices_in",
        "num_accepted_tokens",
        "a",
        "b",
        "A_log",
        "dt_bias",
        "ckpt",
        "buf_k",
        "buf_u",
        "buf_g",
        "write_pos",
        "slot_idx",
        "cu_seqlens",
    ]
    call = {name: object() for name in names}
    call.update(max_query_len=8, o=SimpleNamespace(shape=(160, 96, 128)))
    assert rs.replayssm_kda_conv_hip(**call, f_a="f_a", f_b_weight="f_b") is True
    assert (calls[-1]["f_a"], calls[-1]["f_b_weight"]) == ("f_a", "f_b")
    assert rs.replayssm_kda_conv_hip(**call) is True
    assert calls[-1]["f_b_weight"] is None

    def no_hip():
        raise AssertionError("the HIP kernel took a fused gate")

    op.replayssm_kda_conv_gluon_supported = lambda *args: False
    monkeypatch.setattr(rs, "_kda_hip_op", no_hip)
    assert rs.replayssm_kda_conv_hip(**call, f_a="f_a", f_b_weight="f_b") is False


def test_serves_only_uniform_captured_widths(monkeypatch):
    """With the decode graphs' widths given, a step is K2-DP's only when it is
    DP-uniform at one of them: an eager prefill or mixed step stays on
    production (each eager FlyDSL launch traces its kernel again on the host)."""
    kernels = object.__new__(k2_dp.K2DpKernels)
    kernels.capture_rows = frozenset({7, 14, 21, 28})
    step = SimpleNamespace(running_tokens_are_unified=True, running_tokens=28)
    monkeypatch.setattr(k2_dp, "_step_context", lambda: step)
    assert kernels.serves_step(28)
    assert not kernels.serves_step(35)  # not captured
    step.running_tokens = 21
    assert not kernels.serves_step(28)  # this rank's rows are not the step's
    step.running_tokens_are_unified = False
    assert not kernels.serves_step(21)  # a mixed step
    kernels.capture_rows = None
    assert kernels.serves_step(35)  # the benches: every width
