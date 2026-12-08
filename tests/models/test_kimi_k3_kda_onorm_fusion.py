# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_KDA_ONORM_FUSION: the KDA speculative verify's Gluon conv +
ReplaySSM kernel applies o_norm and o_proj's per-1x128 E8M0 quant to its own
output rows.

On the CPU: only that kernel takes the fused norm (False, nothing launched,
anywhere else), and the layer hands it o_norm's operands and returns what
o_norm would. On a gfx1250 GPU: the fused kernel's FP8 rows and E8M0 scales
against the unfused kernel's bf16 output through ATOM's o_norm kernel, byte for
byte, padded requests included."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    from torch._dynamo.backends.registry import lookup_backend

    lookup_backend("eager")
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            rs=load("atom.model_ops.fla_ops.replayssm"),
            kimi=load("atom.models.kimi_k3.model"),
        )


_CALL_NAMES = [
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


def _call():
    call = {name: object() for name in _CALL_NAMES}
    call.update(max_query_len=8, o=SimpleNamespace(shape=(160, 96, 128)))
    return call


def test_only_the_gluon_kernel_takes_the_fused_norm(modules, monkeypatch):
    rs = modules.rs
    calls = []
    supported = []
    op = SimpleNamespace(
        replayssm_kda_conv_gluon_supported=lambda *args: True,
        replayssm_kda_conv_gluon=lambda *args, **kwargs: calls.append(kwargs),
        onorm_supported=lambda *args: supported.append(args) or True,
    )

    def no_hip():
        raise AssertionError("the HIP kernel took the fused norm")

    monkeypatch.setattr(rs, "_kda_gluonconv_op", lambda: op)
    monkeypatch.setattr(rs, "_kda_hip_op", no_hip)
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "1")
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_HIP", "1")
    onorm = ("w", "gate", 1e-5, "out", "scale", True)
    call = _call()

    assert rs.replayssm_kda_conv_hip(**call, onorm=onorm) is True
    assert calls[-1]["onorm"] == onorm
    assert supported[-1] == (call["o"], "w", "gate", "out", "scale", True)
    # without it, the kernel's call is the one it always was
    assert rs.replayssm_kda_conv_hip(**call) is True
    assert "onorm" not in calls[-1]

    launched = len(calls)
    op.onorm_supported = lambda *args: False
    assert rs.replayssm_kda_conv_hip(**call, onorm=onorm) is False
    del op.onorm_supported  # an aiter without the fused norm
    assert rs.replayssm_kda_conv_hip(**call, onorm=onorm) is False
    op.onorm_supported = lambda *args: True
    op.replayssm_kda_conv_gluon_supported = lambda *args: False
    assert rs.replayssm_kda_conv_hip(**call, onorm=onorm) is False
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "0")
    op.replayssm_kda_conv_gluon_supported = lambda *args: True
    assert rs.replayssm_kda_conv_hip(**call, onorm=onorm) is False
    assert len(calls) == launched


def _kda(modules, fusion=True):
    kda = modules.kimi.KimiKDAAttention.__new__(modules.kimi.KimiKDAAttention)
    torch.nn.Module.__init__(kda)
    kda.onorm_fusion = fusion
    kda.o_norm = SimpleNamespace(
        weight=torch.ones(128),
        variance_epsilon=1e-5,
        quant_dtype=torch.float8_e4m3fn,
    )
    return kda


@pytest.mark.parametrize("col_major", [True, False])
@pytest.mark.parametrize("ran", [True, False])
def test_layer_hands_the_kernel_o_norm(modules, monkeypatch, col_major, ran):
    monkeypatch.setenv(
        "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1" if col_major else "0"
    )
    kda = _kda(modules)
    seen = []

    def spec(*args, onorm=None):
        seen.append((args, onorm))
        return ran

    kda._spec_conv_replayssm_hip = spec
    meta = SimpleNamespace(replayssm=True)
    out = torch.empty(10, 6, 128, dtype=torch.bfloat16)
    out_gate = torch.empty(10, 2 * 6 * 128, dtype=torch.bfloat16)[:, : 6 * 128]
    args = (meta, "qkv", "cs", "gate", "beta", "ssm", "cache", out, "f_a")
    got = kda._spec_conv_replayssm_onorm(*args, out_gate)
    ((call_args, onorm),) = seen
    assert call_args == args
    weight, gate, eps, o_fp8, o_scale, cm = onorm
    assert weight is kda.o_norm.weight and gate is out_gate and eps == 1e-5
    assert cm is col_major
    assert (o_fp8.dtype, o_fp8.shape) == (torch.float8_e4m3fn, (10, 6 * 128))
    assert o_scale.dtype == torch.uint8
    assert o_scale.shape == ((6, 10) if col_major else (10, 6))
    if not ran:
        assert got is None
        return
    q, s = got
    assert q is o_fp8
    assert s.shape == (10, 6) and s.data_ptr() == o_scale.data_ptr()


def test_layer_keeps_o_norm_where_off(modules):
    def spec(*args, **kwargs):
        raise AssertionError("no fused norm asked for")

    kda = _kda(modules, fusion=False)
    kda._spec_conv_replayssm_hip = spec
    out = torch.empty(4, 2, 128, dtype=torch.bfloat16)
    args = (SimpleNamespace(replayssm=True), 0, 0, 0, 0, 0, 0, out, None, None)
    assert kda._spec_conv_replayssm_onorm(*args) is None
    kda.onorm_fusion = True
    args = (SimpleNamespace(replayssm=False),) + args[1:]
    assert kda._spec_conv_replayssm_onorm(*args) is None


def test_forward_skips_o_norm_after_the_fused_kernel(modules):
    """_forward_impl's verify branch asks for the fused norm first and takes
    o_norm's place with what it returns (the source, as the method runs it)."""
    src = inspect.getsource(modules.kimi.KimiKDAAttention._forward_impl)
    fused = src.index("onormed := self._spec_conv_replayssm_onorm(")
    unfused = src.index("self._spec_conv_replayssm_hip(")
    assert fused < unfused
    assert "onormed = None" in src[: src.index("if kda_metadata.num_prefills > 0:")]
    assert "normed = onormed" in src


# --------------------------------------------------------------------------
# gfx1250: the fused kernel against the unfused one + ATOM's o_norm kernel.
# --------------------------------------------------------------------------

HEADS, DIM, CAP = 96, 128, 16


@pytest.fixture(scope="module")
def conv_op():
    if not torch.cuda.is_available():
        pytest.skip("needs a gfx1250 GPU")
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    if chip_info.get_gfx() != "gfx1250":
        pytest.skip("the fused verify kernel is gfx1250's")
    module = pytest.importorskip("aiter.ops.triton.attention.kda_replayssm_conv")
    if not hasattr(module, "onorm_supported"):
        pytest.skip("this aiter's verify kernel has no fused output norm")
    return module


def _step(requests, window, padded, fb, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

    rows, width, slots = requests * window, 3 * HEADS * DIM, requests + 5
    perm = torch.randperm(slots, device="cuda", generator=g)
    slot_idx = perm[:requests].to(torch.int32)
    slot_idx[:padded] = -1  # padded requests: no state slot
    proj = randn(rows, 4 * width // 3 + 2 * DIM, dtype=torch.bfloat16)
    step = {
        "x": proj[:, :width],
        "conv_state": randn(slots, 2 + window, width, dtype=torch.bfloat16).transpose(
            1, 2
        ),
        "conv_weight": randn(width, 4, scale=0.5),
        "slots": perm[:requests].to(torch.int32),
        "accepted": torch.randint(
            1, window + 1, (requests,), device="cuda", generator=g, dtype=torch.int32
        ),
        "a": randn(rows, HEADS, DIM, dtype=torch.bfloat16, scale=0.5).unsqueeze(0),
        "beta": randn(rows, 2 * HEADS, dtype=torch.bfloat16)[:, :HEADS].unsqueeze(0),
        "A_log": randn(HEADS, scale=0.5),
        "dt_bias": randn(HEADS * DIM, scale=0.1),
        "ckpt": randn(slots, HEADS, DIM, DIM, dtype=torch.float16, scale=0.1),
        "buf_k": randn(slots, HEADS, CAP, DIM, dtype=torch.bfloat16, scale=0.1),
        "buf_u": randn(slots, HEADS, CAP, DIM, dtype=torch.bfloat16, scale=0.1),
        "buf_g": -randn(slots, HEADS, CAP, DIM, scale=0.05).abs(),
        "write_pos": torch.randint(
            -1, window + 1, (slots,), device="cuda", generator=g, dtype=torch.int32
        ),
        "slot_idx": slot_idx,
        "cu_seqlens": torch.arange(
            0, rows + 1, window, device="cuda", dtype=torch.int32
        ),
        # the out_gate: the projection's [3 * HD, 4 * HD) columns, row stride N
        "out_gate": proj[:, width : width + HEADS * DIM],
        "onorm_w": randn(DIM, scale=0.5) + 1.0,
        "f_a": proj[:, -DIM:] if fb else None,
        "f_b": (
            randn(HEADS * DIM, DIM, dtype=torch.bfloat16, scale=DIM**-0.5)
            if fb
            else None
        ),
        "rows": rows,
        "window": window,
    }
    return step


def _run(conv_op, step, onorm=None):
    state = {
        k: step[k].clone()
        for k in ("conv_state", "ckpt", "buf_k", "buf_u", "buf_g", "write_pos")
    }
    out = torch.empty(step["rows"], HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    conv_op.replayssm_kda_conv_gluon(
        step["x"],
        state["conv_state"],
        step["conv_weight"],
        step["slots"],
        step["accepted"],
        step["a"],
        step["beta"],
        step["A_log"],
        step["dt_bias"],
        state["ckpt"],
        state["buf_k"],
        state["buf_u"],
        state["buf_g"],
        state["write_pos"],
        step["slot_idx"],
        step["cu_seqlens"],
        step["window"],
        HEADS,
        o=out,
        use_qk_l2norm_in_kernel=True,
        lower_bound=-5.0,
        f_a=step["f_a"],
        f_b_weight=step["f_b"],
        onorm=onorm,
    )
    return out, state


@pytest.mark.parametrize("window", [5, 8])
@pytest.mark.parametrize("padded", [0, 3])
@pytest.mark.parametrize("fb", [False, True])
@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_fused_norm_matches_the_o_norm_kernel(conv_op, window, padded, fb, col_major):
    from atom.model_ops.kimi_k3 import rmsnorm_gated_gluon

    step = _step(18, window, padded, fb, 20261208 + window + 10 * padded + 100 * fb)
    rows = step["rows"]
    out, state = _run(conv_op, step)
    want_q, want_s = rmsnorm_gated_gluon.rmsnorm_gated_e8m0(
        out,
        step["onorm_w"],
        step["out_gate"].view(rows, HEADS, DIM),
        1e-5,
        torch.float8_e4m3fn,
        col_major,
    )
    q = torch.empty(rows, HEADS * DIM, device="cuda", dtype=torch.float8_e4m3fn)
    s = torch.empty(
        (HEADS, rows) if col_major else (rows, HEADS),
        device="cuda",
        dtype=torch.uint8,
    )
    onorm = (step["onorm_w"], step["out_gate"], 1e-5, q, s, col_major)
    _, fused_state = _run(conv_op, step, onorm)
    live = torch.repeat_interleave(step["slot_idx"] >= 0, window)
    got_q, want_q = q.view(torch.uint8), want_q.view(torch.uint8)
    got_s = s.view(rows, HEADS)
    want_s = want_s.view(torch.uint8)
    if col_major:  # compare per token: the buffers are [HEADS, rows]
        got_s, want_s = got_s.view(HEADS, rows).t(), want_s.view(HEADS, rows).t()
    assert torch.equal(got_q[live], want_q[live])
    assert torch.equal(got_s[live], want_s[live])
    # padded requests: zero rows with a unit scale
    assert not got_q[~live].any()
    assert bool((got_s[~live] == 127).all())
    for name, tensor in state.items():  # the recurrence's state is unchanged
        assert torch.equal(fused_state[name], tensor), name
