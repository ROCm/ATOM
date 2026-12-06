# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The attention -> o_proj MXFP8 hand-off on the GPU: the MXFP8 codes and scales the NVFP4 sparse decode
attention writes for o_proj (``sparse_pa_nvfp4_decode(quant_out=)``) against the
unfused path, the bf16 attention output quantized by ``quantize_fp8`` (what
``native_quant_linear`` does), and the hand-off through the layer's impl:

* eligible rows (8..128): codes and scales byte-identical to ``quantize_fp8`` of
  the bf16 output, so o_proj (an MXFP8 GEMM fed ``x``, ``x_scale``) gets the same
  input either way;
* ``_qout_buffers`` -> attention -> ``attn_qout.oproj_input`` returns those parked
  codes once; the next, ineligible step (rows outside 8..128) falls back to
  ``quantize_fp8`` of its own bf16 output, with nothing stale handed over;
* a CUDA graph of the quant_out call, replayed with changed queries, writes the
  codes of the new inputs (not the captured ones).

Pages, queries and the selection come from ``test_minimax_m3_nvfp4_read``'s ``Case``.
Needs gfx950 and an aiter whose ``sparse_pa_nvfp4_decode`` takes ``quant_out``.
"""

from types import SimpleNamespace

import pytest
import torch

aiter = pytest.importorskip("aiter")


def _kernel_served() -> bool:
    """gfx950 with an aiter whose NVFP4 sparse decode takes ``quant_out`` (``attn_qout.kernel_served``)."""
    if not torch.cuda.is_available():
        return False
    from atom.model_ops.minimax_m3 import attn_qout

    return attn_qout.kernel_served()


# An older aiter without ``quant_out`` keeps the bf16 hand-off in production; skip, not fail.
pytestmark = pytest.mark.skipif(
    not _kernel_served(),
    reason="needs gfx950 and an aiter whose sparse_pa_nvfp4_decode takes quant_out",
)

LAYER = "model.layers.0.self_attn.attn"


def _setup(lens, S, seed):
    from aiter.ops.flydsl import (
        minimax_m3_index_score_work_map,
        minimax_m3_index_score_work_map_capacity,
    )
    from test_minimax_m3_nvfp4_read import DIM, TOPK, Case

    from atom.model_ops.minimax_m3.index_buffers import IndexScoreBuffers
    from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk_decode
    from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

    heads = 1
    case = Case(lens, heads=heads, seed=seed)
    seq = torch.tensor(lens, dtype=torch.int32, device="cuda")
    rows = len(lens) * S
    q, iq = case.queries(rows)
    sm = DIM**-0.5
    bound = case.table.shape[1]
    wm = torch.empty(
        (minimax_m3_index_score_work_map_capacity(len(lens), bound, S, heads), 2),
        dtype=torch.int32,
        device="cuda",
    )
    wm = minimax_m3_index_score_work_map(seq, bound, S, heads, out=wm)
    scorer = IndexScoreBuffers(
        LogitsWorkspace(heads * rows * bound, "cuda"), wm, bound, nvfp4=True
    )
    topk = minimax_m3_index_topk_decode(
        iq, case.idx, case.table, seq, bound * 128, TOPK, 0, 1, heads, sm,
        emit_sparse_block_table=False, max_query_len=S, index_scorer=scorer,
    )  # fmt: skip
    return SimpleNamespace(case=case, seq=seq, q=q, topk=topk, sm=sm, S=S, rows=rows)


def _attend(s, q, out=None, quant_out=None):
    from aiter.ops.flydsl import sparse_pa_nvfp4_decode

    kw = {} if quant_out is None else {"quant_out": quant_out}
    return sparse_pa_nvfp4_decode(
        q, s.case.kv, s.topk, s.case.table, s.seq, s.sm,
        out=out, k_scale=s.case.ks, v_scale=s.case.vs, query_len=s.S, **kw,
    )  # fmt: skip


def _reference(s, q):
    """The unfused path: bf16 attention output, then ``quantize_fp8`` (codes, scales)."""
    from atom.model_ops.blockscale import quantize_fp8

    out = torch.empty_like(q)
    _attend(s, q, out=out)
    codes, scales = quantize_fp8(out.reshape(q.shape[0], -1))
    return out, codes, scales


def _bytes(t):
    return t.contiguous().view(torch.uint8)


# rows = len(lens) * S: 8, 56 and 128 (the eligible range's ends and a middle)
CASES = [
    ([128 * 9 + 5, 300, 129, 128 * 4, 777, 128 * 12 + 1, 640, 1000], 1),
    ([128 * 40 + 17, 128 * 9 + 5, 129, 700, 128 * 3, 2049, 1500] * 2, 4),
    ([128 * 25, 128 * 17 + 3, 700, 129] * 8, 4),
]


@pytest.mark.parametrize("lens,S", CASES)
def test_quant_out_is_byte_identical_to_quantize_fp8(lens, S):
    s = _setup(lens, S, seed=len(lens) + S)
    assert 8 <= s.rows <= 128
    _, ref_codes, ref_scales = _reference(s, s.q)
    k = s.q.shape[1] * s.q.shape[2]
    codes = torch.empty((s.rows, k), dtype=torch.uint8, device="cuda")
    scales = torch.empty((s.rows, k // 32), dtype=torch.uint8, device="cuda")
    _attend(s, s.q, quant_out=(codes, scales))
    torch.cuda.synchronize()
    assert torch.equal(codes, _bytes(ref_codes))
    assert torch.equal(scales, _bytes(ref_scales))


def test_impl_handoff_then_an_ineligible_step_falls_back(monkeypatch):
    """``_qout_buffers`` parks the buffers the attention writes; ``oproj_input`` hands
    them over once and clears them. A following 4-row step (outside 8..128) parks
    nothing, and ``oproj_input`` quantizes that step's own bf16 output."""
    from atom.model_ops.minimax_m3 import attention_impl
    from atom.model_ops.minimax_m3 import attn_qout

    impl = SimpleNamespace(writes_oproj_input=True, oproj_input_result=None)
    layer = SimpleNamespace(impl=impl)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={LAYER: layer})
    )
    monkeypatch.setattr(attn_qout, "get_current_atom_config", lambda: config)
    buffers = attention_impl.SparseMHAPagedAttentionImpl._qout_buffers

    # eligible step: 14 requests x 4 = 56 rows
    s = _setup(CASES[1][0], CASES[1][1], seed=3)
    _, ref_codes, ref_scales = _reference(s, s.q)
    qout = buffers(impl, s.q, s.rows)
    assert qout is not None
    _attend(s, s.q, quant_out=qout)
    dummy = torch.zeros_like(s.q)  # what the layer passes; unused on this path
    x, x_scale = attn_qout.oproj_input(dummy, LAYER)
    assert torch.equal(_bytes(x), _bytes(ref_codes))
    assert torch.equal(_bytes(x_scale), _bytes(ref_scales))
    assert impl.oproj_input_result is None

    # ineligible step: 4 rows, bf16 output, nothing parked
    t = _setup([128 * 6 + 3, 500, 129, 1100], 1, seed=11)
    assert buffers(impl, t.q, t.rows) is None and impl.oproj_input_result is None
    out, ref_codes, ref_scales = _reference(t, t.q)
    x, x_scale = attn_qout.oproj_input(out, LAYER)
    assert torch.equal(_bytes(x), _bytes(ref_codes))
    assert torch.equal(_bytes(x_scale), _bytes(ref_scales))


def test_graph_replay_with_changed_inputs():
    """Captured once, replayed on new queries: the codes follow the new inputs."""
    lens, S = CASES[1]
    s = _setup(lens, S, seed=5)
    k = s.q.shape[1] * s.q.shape[2]
    q_static = s.q.clone()
    codes = torch.empty((s.rows, k), dtype=torch.uint8, device="cuda")
    scales = torch.empty((s.rows, k // 32), dtype=torch.uint8, device="cuda")
    _attend(s, q_static, quant_out=(codes, scales))  # warm-up / compile
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _attend(s, q_static, quant_out=(codes, scales))
    for seed in (101, 202, 303):
        g = torch.Generator(device="cuda").manual_seed(seed)
        q_new = (torch.randn(q_static.shape, device="cuda", generator=g) * 0.7).to(
            torch.bfloat16
        )
        q_static.copy_(q_new)
        graph.replay()
        torch.cuda.synchronize()
        _, ref_codes, ref_scales = _reference(s, q_new)
        assert torch.equal(codes, _bytes(ref_codes)), seed
        assert torch.equal(scales, _bytes(ref_scales)), seed
