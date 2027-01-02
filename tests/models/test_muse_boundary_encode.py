# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU acceptance for the fused gate-boundary + E4M3 encode path."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC = ROOT / "atom" / "models" / "muse_spark" / "model.py"
H = 8192


@pytest.fixture(scope="module")
def stack():
    with atom_without_aiter() as load:
        yield {
            "fixed_fp8": load("atom.models.muse_spark.fixed_fp8"),
            "k1_flydsl": load("atom.models.muse_spark.k1_flydsl"),
            "model": load("atom.models.muse_spark.model"),
        }


@pytest.mark.parametrize("rows", [0, 64, 512])
def test_boundary_encode_writes_codes_and_scales_for_every_call(
    stack, monkeypatch, rows
):
    k1 = stack["k1_flydsl"]
    launched = []

    def fake_run(fn, *args):
        launched.append((fn, args))

    fx_stub = SimpleNamespace(Stream=lambda stream: stream)
    monkeypatch.setattr(k1, "_ensure_flydsl", lambda: (fake_run, fx_stub))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(k1, "build_boundary", lambda *a, **kw: ("kernel", a, kw))
    alpha = torch.empty(H, dtype=torch.float32)
    beta = torch.empty(H, dtype=torch.float32)
    w2 = torch.empty(H, dtype=torch.bfloat16)
    x = torch.empty((rows, H), dtype=torch.bfloat16)
    stream = torch.empty((rows, H), dtype=torch.float32)
    aux = torch.empty((rows + 3, H), dtype=torch.bfloat16) if rows else None
    s_out, out2, codes, scales = k1.boundary_encode_flydsl(
        x, stream, alpha, beta, 1e-5, w2=w2, eps2=0.0, aux=aux
    )
    assert s_out.shape == out2.shape == (rows, H)
    assert codes.shape == (rows, H) and scales.shape == (rows, 1)
    assert codes.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    assert codes.stride() == (H, 1) and scales.stride() == (1, 1)
    if rows == 0:
        assert launched == []
        return
    fn, args = launched[-1]
    assert fn[0] == "kernel" and fn[2] == {"encode": True}
    # the kernel receives the pre-allocated output buffers themselves
    assert args[9] == codes.data_ptr() and args[10] == scales.data_ptr()
    assert args[8] == aux.data_ptr()


def test_boundary_encode_requires_the_norm_weight_and_muse_width(stack):
    k1 = stack["k1_flydsl"]
    alpha = torch.empty(H, dtype=torch.float32)
    beta = torch.empty(H, dtype=torch.float32)
    x = torch.empty((4, H), dtype=torch.bfloat16)
    stream = torch.empty((4, H), dtype=torch.float32)
    w2 = torch.empty(H, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        k1.boundary_encode_flydsl(x, stream, alpha, beta, 1e-5)
    small = torch.empty((4, 4096), dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        k1.boundary_encode_flydsl(
            small, torch.empty((4, 4096)), alpha, beta, 1e-5, w2=w2
        )


def test_gate_boundary_encode_op_decides_inside_opaque_op(stack, monkeypatch):
    """Evaluating `fp8_projection_applies` inside the opaque custom op ensures
    prefill warm-up does not statically fold the phase for captured decode graphs,
    and writes into the reusable buffers only inside the FP8 window."""
    from atom.models.muse_spark import k1_flydsl as k1
    from atom.models.muse_spark import k1_ops
    from atom.utils import forward_context

    enc_calls, stock_calls = [], []

    def fake_enc(
        x,
        stream,
        alpha,
        beta,
        eps1,
        w_pre,
        w2,
        eps2,
        aux=None,
        codes_out=None,
        scales_out=None,
    ):
        enc_calls.append((x.shape[0], codes_out, scales_out))
        return (
            torch.empty_like(stream),
            torch.empty_like(x),
            codes_out[: x.shape[0]],
            scales_out[: x.shape[0]],
        )

    def fake_stock(x, stream, alpha, beta, eps1, w_pre, w2, eps2, aux=None):
        stock_calls.append(x.shape[0])
        return torch.empty_like(stream), torch.empty_like(x)

    monkeypatch.setattr(k1, "boundary_encode_flydsl", fake_enc)
    monkeypatch.setattr(k1, "boundary_flydsl", fake_stock)
    codes_buf = torch.empty((512, 8192), dtype=torch.float8_e4m3fn)
    scales_buf = torch.empty((512, 1), dtype=torch.float32)
    z = torch.zeros(8192, dtype=torch.float32)
    w = torch.zeros(8192, dtype=torch.bfloat16)
    for is_prefill, rows, want_enc in (
        (True, 64, False),
        (False, 32, False),
        (False, 33, True),
        (False, 512, True),
        (False, 513, False),
    ):
        enc_calls.clear()
        stock_calls.clear()
        monkeypatch.setattr(
            forward_context,
            "_forward_context",
            SimpleNamespace(context=SimpleNamespace(is_prefill=is_prefill)),
        )
        x = torch.zeros((rows, 8192), dtype=torch.bfloat16)
        s = torch.zeros((rows, 8192), dtype=torch.float32)
        k1_ops.gate_boundary_encode(
            x, s, z, z, w, w, None, codes_buf, scales_buf, 1e-5, 1e-5
        )
        if want_enc:
            assert enc_calls == [(rows, codes_buf, scales_buf)] and stock_calls == []
        else:
            assert enc_calls == [] and stock_calls == [rows]


def _k1_forward_sim(tmp_path):
    tree = ast.parse(MODEL_SRC.read_text(), filename=str(MODEL_SRC))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MuseSparkTextModel"
    )
    fwd = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    fsrc = ast.unparse(fwd)
    assert fsrc.count("torch.ops.muse_k1.gate_boundary_encode(") == 1
    assert fsrc.count("torch.ops.muse_k1.gate_boundary(") == 1
    assert "_boundary_encode_rows(" not in fsrc
    k1_if = next(
        n
        for n in fwd.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "self.k1"
    )
    body = "\n".join("    " + l for l in ast.unparse(k1_if).splitlines()[1:])
    sim = tmp_path / "k1_loop_sim.py"
    sim.write_text(
        "def run(self, positions, stream, aux, torch):\n" + body,
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("k1_loop_sim", sim)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_forward_wires_61_of_62_boundary_encode_with_reusable_buffers(tmp_path):
    obj = lambda: SimpleNamespace(to=lambda dt: None)

    class Norm:
        def __init__(self, tag):
            self.effective_weight, self.eps = f"w_{tag}", 1e-5

        def __call__(self, stream):
            return obj()

    enc, stock, consumed = [], [], []

    def encode_op(x, stream, alpha, beta, w_pre, w2, aux_buf, c_buf, s_buf, eps1, eps2):
        enc.append((alpha, w_pre, w2, aux_buf, c_buf, s_buf, eps1))
        return obj(), obj()

    def stock_op(x, stream, alpha, beta, w_pre, w2, aux_buf, eps1, eps2):
        stock.append((alpha, w_pre, aux_buf))
        return obj(), obj()

    aux = {2: "aux2", 17: "aux17", 33: "aux33", 48: "aux48", 60: "aux60"}
    layers = [
        SimpleNamespace(
            input_layernorm=Norm(f"in{i}"),
            post_feedforward_layernorm=Norm(f"pf{i}"),
            post_feedforward_residual_gate=SimpleNamespace(alpha=f"a{i}", beta=f"b{i}"),
            forward_k1=lambda p, s, a, encoded=None, i=i: (
                consumed.append((i, encoded)),
                (obj(), obj()),
            )[1],
        )
        for i in range(62)
    ]
    self_ns = SimpleNamespace(
        k1=True,
        layers=layers,
        start_layer=0,
        end_layer=62,
        norm=Norm("model.norm"),
        _enc_codes="codes_buf",
        _enc_scales="scales_buf",
    )
    stream = SimpleNamespace(shape=(64, 8192))
    torch_ns = SimpleNamespace(
        bfloat16="bf16",
        ops=SimpleNamespace(
            muse_k1=SimpleNamespace(
                gate_boundary_encode=encode_op, gate_boundary=stock_op
            )
        ),
    )
    mod = _k1_forward_sim(tmp_path)
    mod.run(self_ns, "pos", stream, aux, torch_ns)
    assert [int(a[1:]) for a, *_ in enc] == list(range(61))
    assert len(stock) == 1 and stock[0][0] == "a61"
    assert consumed[0] == (0, None)
    assert all(consumed[i] == (i, ("codes_buf", "scales_buf")) for i in range(1, 62))
    assert all(
        wp == f"w_pf{i}"
        and w2 == f"w_in{i+1}"
        and cb == "codes_buf"
        and sb == "scales_buf"
        and eps == 1e-5
        for i, (_, wp, w2, _, cb, sb, eps) in enumerate(enc)
    )
    assert {int(a[1:]): b for a, _, _, b, *_ in enc if b is not None} == aux
    assert stock[0][2] is None


def test_attention_forward_heads_calls_muse_qkvg_project_encoded(stack, monkeypatch):
    """Exercise the real `MuseSparkAttention.forward_heads(..., encoded=...)` call
    into `muse_qkvg_project_encoded` so signature mismatches are caught on CPU."""
    from atom.models.muse_spark import qkvg as qkvg_mod
    from atom.utils import forward_context

    model_mod = stack["model"]
    seen = []

    def fake_fp8(codes, weight_fp8, scales, weight_scale):
        seen.append(("fp8", tuple(codes.shape), tuple(scales.shape)))
        return torch.zeros((codes.shape[0], 48), dtype=torch.bfloat16)

    def fake_mm(x, weight, otype=None):
        seen.append(("bf16", tuple(x.shape)))
        return torch.zeros((x.shape[0], 48), dtype=torch.bfloat16)

    monkeypatch.setattr(qkvg_mod, "muse_qkvg_gemm", fake_fp8)
    monkeypatch.setattr(qkvg_mod.tgemm, "mm", fake_mm)
    monkeypatch.setattr(
        forward_context,
        "_forward_context",
        SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
    )

    attn = object.__new__(model_mod.MuseSparkAttention)
    attn.q_size, attn.kv_size = 16, 8
    attn.norm_eps, attn.head_dim = 1e-5, 8
    attn.qkvg_fp8 = torch.zeros((48, 64), dtype=torch.float8_e4m3fn)
    attn.qkvg_weight = torch.zeros((48, 64), dtype=torch.bfloat16)
    attn.qkvg_channels = torch.ones((48, 1), dtype=torch.float32)
    attn.qkvg_fp8_shuffled = None
    attn.use_fused_rope_cache = True
    attn.k1 = False
    attn.o_norm = lambda y: y
    attn.attn = lambda q, k, v, positions, qkv=None: torch.zeros_like(q)
    attn.o_proj = lambda y: y

    x = torch.zeros((40, 64), dtype=torch.bfloat16)
    codes_buf = torch.zeros((512, 64), dtype=torch.float8_e4m3fn)
    scales_buf = torch.ones((512, 1), dtype=torch.float32)
    out = attn.forward_heads(torch.arange(40), x, encoded=(codes_buf, scales_buf))
    assert out.shape == (40, 16)
    assert seen == [("fp8", (40, 64), (40, 1))]
    # ``encoded`` must also survive MuseSparkAttention.forward.
    seen.clear()
    assert attn.forward(torch.arange(40), x, encoded=(codes_buf, scales_buf)).shape == (
        40,
        16,
    )
    assert seen == [("fp8", (40, 64), (40, 1))]

    # Prefill warm-up uses BF16 through the same encoded path without allocating.
    seen.clear()
    monkeypatch.setattr(
        forward_context,
        "_forward_context",
        SimpleNamespace(context=SimpleNamespace(is_prefill=True)),
    )
    out = attn.forward_heads(torch.arange(40), x, encoded=(codes_buf, scales_buf))
    assert out.shape == (40, 16)
    assert seen == [("bf16", (40, 64))]

    # ``encoded`` must survive MuseSparkDecoderLayer.forward_k1 into its attention.
    layer, layer_calls = object.__new__(model_mod.MuseSparkDecoderLayer), []
    layer.__dict__.update(
        self_attn=lambda p, a, encoded=None: layer_calls.append(encoded)
        or torch.zeros_like(a),
        post_attention_residual_gate=SimpleNamespace(alpha=1.0, beta=1.0),
        pre_feedforward_layernorm=SimpleNamespace(effective_weight=None, eps=1e-5),
        post_attn_eps=1e-5,
        mlp=lambda f: f,
    )
    monkeypatch.setattr(
        torch.ops,
        "muse_k1",
        SimpleNamespace(
            gate_boundary=lambda ao, s, *a: (
                torch.zeros_like(s),
                torch.zeros_like(ao),
            )
        ),
        raising=False,
    )
    stream = torch.zeros((40, H), dtype=torch.float32)
    attn_in = torch.zeros((40, H), dtype=torch.bfloat16)
    ffn_out, stream_out = layer.forward_k1(
        torch.arange(40), stream, attn_in, encoded=(codes_buf, scales_buf)
    )
    assert layer_calls == [(codes_buf, scales_buf)]
    assert ffn_out.shape == attn_in.shape and stream_out.shape == stream.shape
