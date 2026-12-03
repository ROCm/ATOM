# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``mxfp4_gemm_backend="static"``: AITER's A4W4 ASM GEMM where it is tuned.

ASM is chosen per shape, only where AITER's tuned table has a CK or ASM row
and the weight is large enough. It must agree with the Triton GEMM, give way
to it when it raises, and leave the default backend's chain untouched.
"""

import math

import aiter
import aiter.ops.shuffle as aiter_shuffle
import atomrl.lumen.ops.quantize.linear as lin
import pytest
import torch
from atomrl.lumen.ops import dispatch
from atomrl.lumen.ops.quantize.ops import convert_from_mxfp4, convert_to_mxfp4

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP4 needs a GPU"),
]

BLOCK = 32
# (M, N, K) of the draft's o_proj forward and its DGrad.
DRAFT_ASM_SHAPES = [(4096, 7168, 8192), (4096, 8192, 7168)]


def _operands(m, n, k, seed=0):
    torch.manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    a_fp4, sa = convert_to_mxfp4(a, block_size=BLOCK, axis=-1, use_sr=False)
    w_fp4, sw = convert_to_mxfp4(w, block_size=BLOCK, axis=-1, use_sr=False)
    return a_fp4, w_fp4, sa, sw


def _dequant_reference(a_fp4, w_fp4, sa, sw):
    a = convert_from_mxfp4(a_fp4, sa, output_dtype=torch.float32, block_size=BLOCK)
    w = convert_from_mxfp4(w_fp4, sw, output_dtype=torch.float32, block_size=BLOCK)
    return (a @ w.t()).to(torch.bfloat16)


def _snr_db(ref, got):
    err = (ref.float() - got.float()).pow(2).sum().item()
    if err == 0:
        return math.inf
    return 10 * math.log10(ref.float().pow(2).sum().item() / err)


def _record_chains(monkeypatch):
    chains = []
    real = lin.try_backends

    def record(backends, *args, op_name="op", **kwargs):
        chains.append((op_name, [entry[2] for entry in backends]))
        return real(backends, *args, op_name=op_name, **kwargs)

    monkeypatch.setattr(lin, "try_backends", record)
    monkeypatch.setattr(dispatch, "_backend_cache", {})
    return chains


@pytest.mark.parametrize("m,n,k", DRAFT_ASM_SHAPES, ids=["o_proj", "o_proj_dgrad"])
def test_asm_matches_triton_on_the_draft_shapes(monkeypatch, m, n, k):
    monkeypatch.setattr(lin, "_mxfp4_static_choices", {})
    a_fp4, w_fp4, sa, sw = _operands(m, n, k)
    if lin._mxfp4_static_choice(m, n, k, w_fp4.numel()) != "asm":
        pytest.skip(f"this AITER has no tuned CK/ASM A4W4 row for {(m, n, k)}")

    asm = lin._gemm_mxfp4_aiter_asm(a_fp4, w_fp4, sa, sw)
    triton = lin._gemm_mxfp4_aiter(a_fp4, w_fp4, sa, sw)
    ref = _dequant_reference(a_fp4, w_fp4, sa, sw)

    assert asm.shape == (m, n)
    assert _snr_db(triton, asm) >= 40
    assert torch.equal(asm, ref) or _snr_db(ref, asm) >= 40


def test_static_choice_uses_triton_without_a_ck_or_asm_row(monkeypatch):
    monkeypatch.setattr(lin, "_mxfp4_static_choices", {})
    # The draft's gate_proj: no tuned A4W4 row in either AITER table.
    m, n, k = 4096, 14336, 7168

    assert lin._mxfp4_static_choice(m, n, k, n * k // 2) == "triton"


def test_asm_failure_falls_back_to_triton(monkeypatch):
    m, n, k = 256, 512, 1024
    a_fp4, w_fp4, sa, sw = _operands(m, n, k, seed=1)

    def reject(*args, **kwargs):
        raise RuntimeError("rejected")

    monkeypatch.setattr(aiter, "gemm_a4w4", reject)
    monkeypatch.setattr(lin, "_mxfp4_static_choice", lambda *args: "asm")
    chains = _record_chains(monkeypatch)

    got = lin.gemm_mxfp4_dispatch(a_fp4, w_fp4, sa, sw, backend="static")

    assert chains == [
        (f"gemm_mxfp4:{m}x{n}x{k}:rowmajor:asm", ["asm", "aiter_plain", "dequant_bf16"])
    ]
    torch.testing.assert_close(
        got, lin._gemm_mxfp4_aiter(a_fp4, w_fp4, sa, sw), rtol=0, atol=0
    )


def test_triton_backend_is_unchanged(monkeypatch):
    m, n, k = 256, 512, 1024
    a_fp4, w_fp4, sa, sw = _operands(m, n, k, seed=2)

    def never(*args):
        raise AssertionError("the triton backend must not consult the static policy")

    monkeypatch.setattr(lin, "_mxfp4_static_choice", never)
    chains = _record_chains(monkeypatch)

    lin.gemm_mxfp4_dispatch(a_fp4, w_fp4, sa, sw)
    lin.gemm_mxfp4_dispatch(a_fp4, w_fp4, sa, sw, backend="triton")

    assert (
        chains
        == [(f"gemm_mxfp4:{m}x{n}x{k}:rowmajor", ["aiter_plain", "dequant_bf16"])] * 2
    )


def test_wgrad_fallback_warns_once_across_token_counts(monkeypatch, caplog):
    from atomrl.lumen import mxfp4_policy

    def reject(*args, **kwargs):
        raise RuntimeError("rejected")

    monkeypatch.setattr(mxfp4_policy, "_FALLBACK_WARNED", set())
    monkeypatch.setattr(lin, "_gemm_mxfp4_aiter", reject)
    monkeypatch.setattr(dispatch, "_backend_cache", {})

    for tokens in (128, 256):
        operands = _operands(64, 32, tokens)
        lin.gemm_mxfp4_dispatch(*operands, direction="wgrad")

    warnings = [
        record.message
        for record in caplog.records
        if record.message.startswith("MXFP4 BF16 fallback:")
    ]
    assert len(warnings) == 1
    assert "wgrad GEMM (M=128, N=64, K=32)" in warnings[0]


def test_static_backend_keeps_triton_for_a_shape_it_does_not_choose(monkeypatch):
    m, n, k = 256, 512, 1024
    a_fp4, w_fp4, sa, sw = _operands(m, n, k, seed=3)
    monkeypatch.setattr(lin, "_mxfp4_static_choice", lambda *args: "triton")
    chains = _record_chains(monkeypatch)

    lin.gemm_mxfp4_dispatch(a_fp4, w_fp4, sa, sw, backend="static")

    assert chains == [
        (f"gemm_mxfp4:{m}x{n}x{k}:rowmajor", ["aiter_plain", "dequant_bf16"])
    ]


def test_asm_weight_operands_are_built_once_per_weight_and_scale(monkeypatch):
    m, n, k = 256, 512, 1024
    a_fp4, w_fp4, sa, sw = _operands(m, n, k, seed=4)
    shuffles = []
    real_shuffle = aiter_shuffle.shuffle_weight

    def count(*args, **kwargs):
        shuffles.append(1)
        return real_shuffle(*args, **kwargs)

    monkeypatch.setattr(aiter_shuffle, "shuffle_weight", count)
    monkeypatch.setattr(
        aiter,
        "gemm_a4w4",
        lambda a, *args, **kwargs: torch.zeros(
            (a.shape[0], n), device=a.device, dtype=torch.bfloat16
        ),
    )

    lin._gemm_mxfp4_aiter_asm(a_fp4, w_fp4, sa, sw)
    lin._gemm_mxfp4_aiter_asm(a_fp4, w_fp4, sa, sw)
    assert len(shuffles) == 1

    sw.add_(0)
    lin._gemm_mxfp4_aiter_asm(a_fp4, w_fp4, sa, sw)
    assert len(shuffles) == 2

    lin._gemm_mxfp4_aiter_asm(a_fp4, w_fp4, sa, sw.clone())
    assert len(shuffles) == 3
