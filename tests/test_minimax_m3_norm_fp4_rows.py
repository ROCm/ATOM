# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MINIMAX_M3_NORM_FP4_ROWS (CPU): the MXFP4 rows a MoE layer's norm writes for the routed experts behind it.

* the norm writes them on a step long enough, and the MoE call that reads its row gets them (aiter
  ``moe_quantized_input``); a call on another tensor does not;
* where a MoE call did not take them, the next step of as many rows does not write them;
* the model turns this on for MoE layers with the one-launch norm and MXFP4 experts on one rank.

The launches are stubbed; the bytes are ``test_minimax_m3_gemma_norm_gpu.py``'s.
"""

import contextlib
import sys
import types

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    mm = _load("atom.models.minimax_m3.model")
G = mm.gemma_norm
H, MIN = G.HIDDEN, 4


@pytest.fixture
def norm(monkeypatch):
    """``norm(rows)`` runs the MoE layer's norm op, its launch recorded: (the bf16 row, the MXFP4 outputs or None)."""
    launches = []
    monkeypatch.setattr(G, "_launch", lambda *args: launches.append(args))
    monkeypatch.setattr(G, "FP4_MIN_ROWS", MIN)
    monkeypatch.setattr(G, "_FP4_TAKEN", {})
    monkeypatch.setattr(G, "_FP4_ROWS", [None])
    monkeypatch.setattr(G, "_FP4", {"on": True})

    def run(rows):
        x = torch.zeros(rows, H, dtype=torch.bfloat16)
        row = G.minimax_m3_norm_bf16_mxfp8(x, x, x[0], 1e-6)[2]
        return row, launches.pop()[8]

    return run


@pytest.fixture
def handed(monkeypatch):
    """What aiter was handed, and whether its call takes it."""
    seen = types.SimpleNamespace(rows=[], take=True)

    @contextlib.contextmanager
    def moe_quantized_input(*rows):
        seen.rows.append(rows)
        yield types.SimpleNamespace(consumed=seen.take)

    name = "aiter.ops.flydsl.grouped_moe_gfx1250"
    stub = types.SimpleNamespace(moe_quantized_input=moe_quantized_input)
    monkeypatch.setitem(sys.modules, name, stub)
    return seen


def test_the_moe_call_gets_the_rows_its_norm_wrote(norm, handed):
    row, fp4 = norm(MIN)
    assert [tuple(t.shape) for t in fp4] == [(MIN, H // 2), (MIN, H // 32)]
    with G.fp4_rows_for(row):
        pass
    ((hidden, *rows),) = handed.rows
    assert hidden is row and rows[0] is fp4[0] and rows[1] is fp4[1]
    with G.fp4_rows_for(row):  # one call takes them
        pass
    assert len(handed.rows) == 1


def test_a_call_on_another_tensor_does_not(norm, handed):
    norm(MIN)
    with G.fp4_rows_for(torch.zeros(MIN, H, dtype=torch.bfloat16)):
        pass
    assert handed.rows == [] and G._FP4_ROWS == [None]


def test_rows_nobody_takes_are_written_once(norm, handed):
    handed.take = False
    row, fp4 = norm(MIN)
    with G.fp4_rows_for(row):
        pass
    assert fp4 is not None and norm(MIN)[1] is None
    assert norm(MIN + 1)[1] is not None


def test_a_short_step_and_a_model_without_the_switch_write_none(norm, monkeypatch):
    assert norm(MIN - 1)[1] is None
    G.enable_fp4_rows(False)
    assert norm(MIN)[1] is None


@pytest.mark.parametrize("on", [False, True])
def test_the_routed_call_runs_with_the_rows_at_hand(monkeypatch, on):
    log = []

    @contextlib.contextmanager
    def rows_for(hidden):
        log.append(("rows", hidden))
        yield
        log.append("done")

    monkeypatch.setattr(G, "fp4_rows_for", rows_for)

    def experts(hidden, weight):
        log.append(("experts", hidden))
        return "out"

    moe = types.SimpleNamespace(_norm_fp4_rows=on, _front_fusion=True)
    moe.gate = types.SimpleNamespace(weight="w")
    moe.experts = types.SimpleNamespace(forward_fused_router=experts)
    assert mm.MiniMaxM3MoE._route_and_experts(moe, "x") == "out"
    call = ("experts", "x")
    assert log == ([("rows", "x"), call, "done"] if on else [call])


def _layer(moe, fly_norm=True):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer, layer.fly_norm = moe is not None, fly_norm
    layer.block_sparse_moe = moe
    return layer


def _moe(ep=False, glue=True):
    return types.SimpleNamespace(
        _glue_epilogue=object() if glue else None,
        experts=types.SimpleNamespace(use_ep=ep),
        _norm_fp4_rows=False,
    )


@pytest.mark.parametrize(
    "switch, tp, want", [(True, 1, True), (False, 1, False), (True, 4, False)]
)
def test_the_model_turns_it_on_where_both_sides_are_there(
    monkeypatch, switch, tp, want
):
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_NORM_FP4_ROWS", switch, raising=False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(G, "_FP4", {"on": not want})
    moes = [_moe(), _moe(ep=True), _moe(glue=False), _moe()]
    layers = [_layer(None), *(_layer(m) for m in moes[:3]), _layer(moes[3], False)]
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    mm.MiniMaxM3Model._bind_norm_fp4_rows(model)
    assert [m._norm_fp4_rows for m in moes] == [want, False, False, False]
    assert G._FP4["on"] is want
