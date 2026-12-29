# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM (CPU): a MoE layer's gather-reduce left to the next layer's input norm.

* the norm op runs a gather-reduce that was deferred on its input as one launch, or on its own first where that
  launch does not take it;
* a MoE layer defers only when the next layer's norm is the output's only reader;
* the model pairs a MoE layer on one rank with a next layer whose input norm is the one-launch MXFP8 norm.

The launches are stubbed; the bytes are ``test_minimax_m3_moe_tail_norm_gpu.py``'s.
"""

import sys
import types

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    mm = _load("atom.models.minimax_m3.model")
G = mm.gemma_norm


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("taken", [False, True])
def test_the_norm_runs_a_deferred_gather_reduce(monkeypatch, deferred, taken):
    log = []
    tail = types.SimpleNamespace(materialize=lambda: log.append("gather-reduce"))
    name = "aiter.ops.flydsl.moe_deferred_tail"
    stub = types.SimpleNamespace(
        take_deferred_moe_tail=lambda x: tail if deferred else None
    )
    monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(G, "_launch", lambda *args: log.append("norm"))
    monkeypatch.setattr(
        G, "_launch_with_tail", lambda t, *args: log.append("both") or taken
    )
    x = torch.zeros(3, G.HIDDEN, dtype=torch.bfloat16)
    q, qs, res = G.minimax_m3_norm_mxfp8(x, x, x[0], 1e-6)
    assert [t.shape[1] for t in (q, qs, res)] == [G.HIDDEN, G.HIDDEN // 32, G.HIDDEN]
    if not deferred:
        assert log == ["norm"]
    else:
        assert log == (["both"] if taken else ["both", "gather-reduce", "norm"])


def test_a_launch_that_lacks_an_operand_is_declined():
    def tail(operands):
        return types.SimpleNamespace(k5_operands=lambda: operands, scale=1.0)

    def res(rows, columns=G.HIDDEN):
        return torch.empty(rows, columns, dtype=torch.bfloat16, device="meta")

    rows = ("grouped", "rows", "weights")
    for operands, residual in (
        (None, res(8)),
        ((*rows, None), res(8)),  # no shared expert's output to add
        ((*rows, "addend"), res(G.MAX_ROWS + 1)),
        ((*rows, "addend"), res(8, 4096)),
    ):
        assert not G._launch_with_tail(tail(operands), residual, *[None] * 5)


class _Layer(torch.nn.Module):
    def __init__(self, nxt=None):
        super().__init__()
        self._next_layer = (lambda: nxt) if nxt is not None else None


def test_a_moe_layer_defers_only_to_the_outputs_only_reader():
    def defers(owner, rows=96):
        moe = types.SimpleNamespace(_owner_layer=lambda: owner)
        x = torch.empty(rows, 8, device="meta")
        return mm.MiniMaxM3MoE._defer_norm_tail_now(moe, x)

    nxt = _Layer()
    assert defers(_Layer(nxt)) and defers(_Layer(nxt), G.MAX_ROWS)
    assert not defers(_Layer(nxt), G.MAX_ROWS + 1)
    assert not defers(_Layer(None))  # the last layer: the final norm reads it
    tapped = _Layer(nxt)
    tapped.register_forward_hook(lambda *a: None)  # a DSpark tap reads this output
    assert not defers(tapped)
    hooked = _Layer()
    hooked.register_forward_pre_hook(lambda *a: None)
    assert not defers(_Layer(hooked))
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *a: None)
    try:
        assert not defers(_Layer(nxt))
    finally:
        handle.remove()


def _decoder_layer(moe=None, fly_norm=True, quant=True):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer, layer.fly_norm = moe is not None, fly_norm
    layer.tp1, layer.prev_tp_small_block, layer.input_ar_mxfp8 = False, None, quant
    layer.self_attn = types.SimpleNamespace(qkv_proj=None)
    layer.block_sparse_moe = moe
    return layer


def _moe(ep=False, glue=True):
    return types.SimpleNamespace(
        _glue_epilogue=object() if glue else None,
        experts=types.SimpleNamespace(use_ep=ep),
        _norm_tail_next=False,
    )


@pytest.mark.parametrize(
    "switch, tp, want", [(True, 1, True), (False, 1, False), (True, 4, False)]
)
def test_the_model_pairs_moe_layers_with_the_next_norm(monkeypatch, switch, tp, want):
    monkeypatch.setattr(
        mm.envs, "ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM", switch, raising=False
    )
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        mm, "_fused_ar_rms_quant", lambda linear, on: mm._MXFP8_QUANT if on else None
    )
    moes = [_moe() for _ in range(4)] + [_moe(ep=True), _moe(glue=False), _moe()]
    layers = [
        _decoder_layer(),
        _decoder_layer(moes[0]),
        _decoder_layer(moes[1]),  # the next norm is not the one-launch one
        _decoder_layer(moes[2], fly_norm=False),  # nor does the next one write MXFP8
        _decoder_layer(moes[3], quant=False),
        *(_decoder_layer(m) for m in moes[4:]),
    ]
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    mm.MiniMaxM3Model._bind_moe_tail_norm(model)
    # the last three: experts on several ranks, no gather-reduce to take, the last layer
    paired = [want, False, False, want, False, False, False]
    assert [m._norm_tail_next for m in moes] == paired
