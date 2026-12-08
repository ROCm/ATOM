# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_MLA_GPROJ_MERGE: an MLA layer's fused_qkv_a_proj and g_proj run as
one per-1x128 FP8 GEMM over their weights concatenated by rows
(``MergedFP8BlockscaleLinears``).

- the post-load hook points both linears at rows of the merged weight and scale
  (memory unchanged) and leaves layouts it cannot merge alone;
- the merged outputs (q_a / kv_a unpadded, the gate a strided view) match the
  separate GEMMs to bf16 rounding, and the gate's strided view feeds the
  E8M0 sigmoid-mul quant as the contiguous one does;
- compiled (Inductor, and ATOM's piecewise backend), the merged projection +
  gate quant gives the eager bytes.

gfx1250 GPU only (the FP8 E8M0 preshuffle GEMM)."""

import itertools
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("ROCm GPU required", allow_module_level=True)

from aiter import QuantType, dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.utils._triton.arch_info import get_arch

if get_arch() != "gfx1250":
    pytest.skip("the E8M0 preshuffle GEMM path is gfx1250's", allow_module_level=True)

from atom.model_ops.linear import (
    gemm_a8w8_blockscale_preshuffle_impl,
    per_1x128_e8m0_quant,
)
from atom.model_ops.triton_fused_sigmoid_mul_quant import (
    sigmoid_mul_fp8_e8m0_group_quant,
)
from atom.models.kimi_k3.model import MergedFP8BlockscaleLinears
from atom.utils import envs

HIDDEN = 7168
QKV_A = 1536 + 512 + 64  # q_lora + kv_lora + rope = 2112, padded to 2176 at load
GATE = 96 * 128  # num_heads * v_head_dim at TP1


class _Linear:
    """The attributes MergedFP8BlockscaleLinears reads off a per-1x128 E8M0
    Linear after load: a (16, 16)-preshuffled FP8 weight padded to 128 rows."""

    def __init__(self, n, k, gen):
        padded = -(-n // 128) * 128
        w = torch.zeros((padded, k), device="cuda", dtype=dtypes.fp8)
        w[:n] = (torch.randn((n, k), device="cuda", generator=gen) * 0.05).to(
            dtypes.fp8
        )
        s = torch.randint(
            118,
            124,
            (padded // 128, k // 128),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        self.weight = torch.nn.Parameter(
            shuffle_weight(w, layout=(16, 16)), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            s.view(dtypes.fp8_e8m0), requires_grad=False
        )
        self.quant_type = QuantType.per_1x128
        self.native_a8_group_rows = None
        self.bias = None
        self.is_output_padded = padded != n
        self._output_size_before_padding = n

    def __call__(self, x, x_scale):
        y = gemm_a8w8_blockscale_preshuffle_impl(
            x, self.weight, x_scale, self.weight_scale, dtype=dtypes.bf16
        )
        return y[..., : self._output_size_before_padding]


@pytest.fixture(autouse=True)
def _preshuffle(monkeypatch):
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1")
    assert envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE


def _merged(seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    qa, g = _Linear(QKV_A, HIDDEN, gen), _Linear(GATE, HIDDEN, gen)
    merged = MergedFP8BlockscaleLinears(lambda: (qa, g), prefix="test.qkv_a_g_proj")
    return qa, g, merged


def _input(m, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, HIDDEN), device="cuda", dtype=dtypes.bf16, generator=gen)
    return per_1x128_e8m0_quant(x, dtypes.fp8, True)


def test_hook_merges_in_place():
    qa, g, merged = _merged()
    w_qa, w_g = qa.weight.data.clone(), g.weight.data.clone()
    s_qa, s_g = qa.weight_scale.data.clone(), g.weight_scale.data.clone()
    merged.process_weights_after_loading()
    assert merged.merged_weight is not None
    assert merged.rows == [2176, GATE] and merged.sizes == [QKV_A, GATE]
    base = merged.merged_weight.data_ptr()
    assert qa.weight.data_ptr() == base
    assert g.weight.data_ptr() == base + 2176 * HIDDEN
    assert torch.equal(qa.weight.view(torch.uint8), w_qa.view(torch.uint8))
    assert torch.equal(g.weight.view(torch.uint8), w_g.view(torch.uint8))
    assert torch.equal(qa.weight_scale.view(torch.uint8), s_qa.view(torch.uint8))
    assert torch.equal(g.weight_scale.view(torch.uint8), s_g.view(torch.uint8))
    # a second hook call is a no-op
    merged.process_weights_after_loading()
    assert merged.merged_weight.data_ptr() == base


def test_hook_leaves_unmergeable_layouts():
    _, g, merged = _merged()
    g.quant_type = QuantType.per_Token
    merged.process_weights_after_loading()
    assert merged.merged_weight is None


@pytest.mark.parametrize("m", [1, 90, 96, 105, 112, 160])
def test_merged_matches_separate(m):
    qa, g, merged = _merged(seed=m)
    x, xs = _input(m, seed=100 + m)
    want_qa, want_g = qa(x, xs), g(x, xs)
    merged.process_weights_after_loading()
    got_qa, got_g = merged(x, xs)
    assert got_qa.shape == (m, QKV_A) and got_g.shape == (m, GATE)
    assert got_g.stride() == (2176 + GATE, 1)
    # Same products; a different split of K may round the bf16 last bit apart.
    for got, want in ((got_qa, want_qa), (got_g, want_g)):
        err = (got.float() - want.float()).abs()
        assert float(err.max()) <= 2**-6 * float(want.float().abs().max())
    # The strided gate feeds the E8M0 sigmoid-mul quant as a contiguous copy does.
    attn = torch.randn((m, GATE), device="cuda", dtype=dtypes.bf16)
    q1, s1 = sigmoid_mul_fp8_e8m0_group_quant(attn, got_g, True)
    q2, s2 = sigmoid_mul_fp8_e8m0_group_quant(attn, got_g.contiguous(), True)
    assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))


class _Front(torch.nn.Module):
    """The merged projection and the gate quant, as KimiFullAttention runs them."""

    def __init__(self):
        super().__init__()
        self.qa, self.g, self.merged = _merged(seed=3)
        self.merged.process_weights_after_loading()

    def forward(self, x, attn):
        xq, xs = per_1x128_e8m0_quant(x, dtypes.fp8, True)
        qkv_a, gate = self.merged(xq, xs)
        q_c, kv_c, k_rope = torch.split(qkv_a, [1536, 512, 64], dim=-1)
        o, o_scale = sigmoid_mul_fp8_e8m0_group_quant(attn, gate, True)
        # No arithmetic of its own: Inductor may reorder a reduction's sum.
        return q_c, kv_c, k_rope, o, o_scale


@pytest.fixture
def atom_compile(tmp_path):
    from atom.config import CompilationConfig, CompilationLevel
    from atom.utils.backends import VllmBackend

    count = itertools.count()

    def compile_(fn):
        config = CompilationConfig(
            level=CompilationLevel.PIECEWISE,
            cache_dir=str(tmp_path / f"compile_{next(count)}"),
        )
        config.compile_sizes = []
        torch._dynamo.reset()
        backend = VllmBackend(SimpleNamespace(compilation_config=config))
        return torch.compile(fn, backend=backend, fullgraph=True)

    yield compile_
    torch._dynamo.reset()


@pytest.mark.parametrize("backend", ["inductor", "atom"])
def test_compiled_matches_eager(backend, atom_compile):
    mod = _Front()
    gen = torch.Generator(device="cuda").manual_seed(5)
    cases = []
    for m in (96, 105, 40):
        x = torch.randn((m, HIDDEN), device="cuda", dtype=dtypes.bf16, generator=gen)
        attn = torch.randn((m, GATE), device="cuda", dtype=dtypes.bf16, generator=gen)
        cases.append((x, attn))
    torch._dynamo.mark_dynamic(cases[0][0], 0)
    torch._dynamo.mark_dynamic(cases[0][1], 0)
    if backend == "inductor":
        torch._dynamo.reset()
        fn = torch.compile(mod, backend="inductor", fullgraph=True)
    else:
        fn = atom_compile(mod)
    for x, attn in cases:
        want = mod(x, attn)
        got = fn(x, attn)
        torch.cuda.synchronize()
        for a, b in zip(got, want):
            assert a.shape == b.shape and a.dtype == b.dtype
            if a.element_size() == 1:
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            else:
                assert torch.equal(a, b)
