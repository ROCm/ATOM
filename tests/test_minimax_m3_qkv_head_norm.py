# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_QKV_HEAD_NORM: where MiniMax-M3's QKV GEMM does the norms, RoPE and inserts of its projection
itself, and that the GEMM and the insert stay two launches everywhere else: without the switch, on an aiter that has no
such GEMM, for a layer, a layout or a step it does not take. CPU only, aiter is a stand-in; the bytes are
``test_minimax_m3_qkv_head_norm_gpu.py``'s and the way through `rope_cache` ``test_minimax_m3_fly_qk_norm.py``'s.
"""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins: nothing is launched here
with atom_under_stubs() as _load:
    mha = _load("atom.model_ops.attention_mha")
    mm = _load("atom.models.minimax_m3.model")
    host = _load("atom.models.minimax_m3.mono.gfx1250.qkv_head_norm")
    _sp = _load("atom.distributed.ulysses_sp")
    _plugin = _load("atom.plugin.prepare")

AITER_OP = "aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250"
SWITCH, FORMER = "ATOM_MINIMAX_M3_QKV_HEAD_NORM", "M3F_QKV_HEAD_NORM"
M, N, K, HEADS = 6, 8, 64, 2


@pytest.fixture
def aiter_op(monkeypatch):
    """aiter's GEMM module, recording its launches; the switch is on, on a gfx1250."""
    op = SimpleNamespace(launches=[], gathered=[], asked=[], takes=True)
    op.run_gemm_a8w8_mxfp8_32_qkv_insert_gfx1250 = lambda *a: op.launches.append(a)
    op.head_norm_rope_rows = lambda *a: op.gathered.append(a) or object()
    op.mxfp8_32_head_norm_supported = lambda *a: op.asked.append(a) or op.takes
    monkeypatch.setitem(sys.modules, AITER_OP, op)
    for module in (mha, mm, host, _sp, _plugin):  # what the code imports as it runs
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(host, "_arch_served", lambda: True)
    monkeypatch.setattr(_sp, "get_sp_world_size", lambda: 1)
    monkeypatch.setattr(_plugin, "is_plugin_mode", lambda: False)
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_QK_NORM", "1")
    monkeypatch.delenv(FORMER, raising=False)
    monkeypatch.delenv("ATOM_M3_FUSED_QKV_CHAIN", raising=False)
    asked_once = mha.qkv_gemm_with_insert, host._aiter, host._log_plain
    for choice in asked_once:
        choice.cache_clear()
    yield op
    for choice in asked_once:
        choice.cache_clear()


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO, logger="atom")
    return lambda: [r.message for r in caplog.records if "QKV GEMM" in r.message]


def attention(**changes):
    """What the gate reads of a sparse attention layer."""
    impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
    fields = {
        "skip_index_topk": False,
        "idx_head_dim": 128,
        "head_dim": 128,
        "attn": SimpleNamespace(impl=impl, per_token_fp8_out=False),
    }
    return SimpleNamespace(**{**fields, **changes})


@pytest.mark.parametrize(
    "env, on",
    [
        ({}, False),
        ({SWITCH: "1"}, True),
        ({FORMER: "1"}, True),
        ({FORMER: "0"}, False),
        ({SWITCH: "0", FORMER: "1"}, False),  # the present name decides
        ({SWITCH: "1", FORMER: "0"}, True),
    ],
)
def test_the_switch_and_its_former_name(aiter_op, monkeypatch, log, env, on):
    monkeypatch.delenv(SWITCH)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert (mha.qkv_gemm_with_insert() is host.qkv_head_norm) is on
    assert mm._qkv_gemm_inserts(attention()) is on
    (line,) = log() or [None]  # and off it says nothing
    assert (line is not None) is on and (not on or "armed" in line)


@pytest.mark.parametrize("case", ["no such GEMM", "no such module", "gfx950", "alone"])
def test_two_launches_stay_and_the_log_says_why(aiter_op, monkeypatch, log, case):
    """Then no layer hands its projection over: it runs its GEMM where it does without the switch."""
    if case == "no such GEMM":
        del aiter_op.run_gemm_a8w8_mxfp8_32_qkv_insert_gfx1250
    elif case == "no such module":
        monkeypatch.setitem(sys.modules, AITER_OP, None)
    elif case == "gfx950":
        monkeypatch.setattr(host, "_arch_served", lambda: False)
    else:  # without the insert kernel whose host side launches it
        monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_QK_NORM", "0")
    why = {"gfx950": "is gfx1250's", "alone": "ATOM_MINIMAX_M3_FLY_QK_NORM is off"}
    assert mm._qkv_gemm_inserts(attention()) is False
    assert mm._qkv_gemm_inserts(attention()) is False
    assert mha.qkv_gemm_with_insert() is None
    (line,) = log()  # once, not a layer
    assert line.startswith(f"{SWITCH} declined")
    assert why.get(case, "this aiter has no QKV GEMM with the insert") in line


def test_an_extensions_gemm_serves_an_aiter_without_it(aiter_op, monkeypatch, log):
    for state in ("_MODULES", "_AITER", "_INSTALLED", "_AITER_SOURCE"):
        monkeypatch.setattr(host.ext_kernels, state, {})
    monkeypatch.setitem(sys.modules, "ext_gemm", aiter_op)
    monkeypatch.setitem(sys.modules, AITER_OP, SimpleNamespace())
    host.ext_kernels.register(AITER_OP, "ext_gemm")
    assert mm._qkv_gemm_inserts(attention()) is True
    assert host._aiter().rope_rows is aiter_op.head_norm_rope_rows
    (line,) = log()
    assert line.startswith(f"{SWITCH} armed")


@pytest.mark.parametrize("change", ["reuses blocks", "Ulysses", "plugin", "FP8 out"])
def test_a_layer_that_keeps_its_projection(aiter_op, monkeypatch, change):
    layer = attention()
    if change == "reuses blocks":
        layer.skip_index_topk = True
    elif change == "Ulysses":
        monkeypatch.setattr(_sp, "get_sp_world_size", lambda: 2)
    elif change == "plugin":
        monkeypatch.setattr(_plugin, "is_plugin_mode", lambda: True)
    else:
        layer.attn.per_token_fp8_out = True
    assert not mm._qkv_gemm_inserts(layer)


@pytest.mark.parametrize("on", [True, False])
def test_the_layer_gives_the_cache_write_its_projection(aiter_op, monkeypatch, on):
    """The layer as its constructor leaves it, over stand-ins of its parts: whose GEMM the attention runs, and which
    calls hand it that GEMM's input."""
    monkeypatch.setenv(SWITCH, str(int(on)))
    impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.fused_qkv_linear = None
    parts = {
        "MinimaxM3QKVParallelLinearWithIndexer": lambda *a, **kw: print,
        "RowParallelLinear": lambda *a, **kw: None,
        "GemmaRMSNorm": lambda *a, **kw: SimpleNamespace(weight=None),
        "get_rope": lambda *a, **kw: None,
        "Attention": lambda *a, **kw: SimpleNamespace(
            impl=impl, per_token_fp8_out=False
        ),
        "_minimax_m3_cos_sin_cache": lambda *a: None,
        "_should_skip_minimax_m3_index_topk": lambda *a: (False, 0),
        "_defer_splitk_reduce": lambda *a: None,
        "_sparse_pa_mxfp8_conditions": lambda *a: {"no": False},
        "_linear_consumes_mxfp8": lambda linear: linear is print,
        "effective_layer_quant": lambda *a: None,
        "get_tensor_model_parallel_world_size": lambda: 1,
        "indexer_cp_enabled": lambda: False,
        "_rope_theta": lambda config: 1e4,
    }
    for name, part in parts.items():
        monkeypatch.setattr(mm, name, part)
    indexer = {"sparse_block_size": 128, "sparse_num_index_heads": 1}
    indexer |= {"sparse_index_dim": 128, "sparse_topk_blocks": 16}
    config = SimpleNamespace(
        hidden_size=K,
        num_attention_heads=HEADS,
        num_key_value_heads=1,
        head_dim=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=9,
        sparse_attention_config=indexer,
    )
    layer = mm.MiniMaxM3SparseAttention(config, 0)
    assert impl.fused_qkv_linear == ((layer.qkv_proj,) if on else None)
    codes, scales = (operands()[name] for name in ("codes", "scales"))
    assert layer._chain_takes(codes, scales) is on
    assert not layer._chain_takes(codes.bfloat16(), None)  # as another norm leaves them


def operands(**changes):
    """The GEMM's: a native MXFP8 projection and the rows of its input norm."""
    weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
    weight.is_shuffled = True
    linear = {
        "weight": weight,
        "weight_scale": torch.zeros(N, K // 32, dtype=torch.uint8),
        "native_a8_group_rows": 1,
        "bias": None,
    }
    call = {
        "codes": torch.zeros(M, K, dtype=torch.float8_e4m3fn),
        "scales": torch.zeros(M, K // 32, dtype=torch.uint8),
        "cos_sin_cache": torch.zeros(9, 64, dtype=torch.bfloat16),
        "positions": torch.arange(M),
    }
    for name, value in changes.items():
        (linear if name in linear else call)[name] = value
    return {**call, "linear": SimpleNamespace(**linear)}


def ask(step, layer=0, **changes):
    return host.qkv_head_norm(
        **operands(**changes), num_heads=HEADS, step=step, layer=layer
    )


def test_a_launch_gets_the_calls_operands(aiter_op):
    given = operands()
    step = SimpleNamespace()
    launch = host.qkv_head_norm(**given, num_heads=HEADS, step=step, layer=0)
    assert aiter_op.asked == [(M, N, K, HEADS * 128, 64)]
    assert launch.qkv.shape == (M, N) and launch.qkv.dtype == torch.bfloat16
    assert not aiter_op.launches  # the insert's host side runs it
    q, index_q = torch.zeros(M, HEADS, 3), torch.zeros(M, 1, 5)
    slots, index_slots = torch.arange(M + 2), torch.arange(M + 3)
    launch(q, index_q, "weights", slots, index_slots, ("k", "v"), 1e-6)
    ((codes, weight, scales, weight_scale, qkv, q, index_q, rows, *rest),) = (
        aiter_op.launches
    )
    assert codes is given["codes"] and weight is given["linear"].weight
    assert scales.dtype == torch.float8_e8m0fnu and scales.shape == (M, K // 32)
    assert weight_scale is given["linear"].weight_scale and qkv is launch.qkv
    assert q.shape == (M, 3 * HEADS) and index_q.shape == (M, 5)
    assert rows is step._qkv_head_norm_rope[2]
    weights, slots, index_slots, *rest = rest
    assert weights == "weights" and slots.shape == index_slots.shape == (M,)
    assert rest == ["k", "v", 1e-6]


@pytest.mark.parametrize(
    "change",
    [
        {"weight": torch.zeros(N, K, dtype=torch.float8_e4m3fn)},  # not shuffled
        {"weight": torch.zeros(N, K)},
        {"native_a8_group_rows": 128},
        {"bias": torch.zeros(N)},
        {"weight_scale": torch.zeros(N, K // 128, dtype=torch.uint8)},
        {"weight_scale": torch.zeros(K // 32, N, dtype=torch.uint8).T},
        {"codes": torch.zeros(K, M, dtype=torch.float8_e4m3fn).T},
        {"scales": torch.zeros(M, 1, dtype=torch.uint8)},
        {"scales": torch.zeros(K // 32, M, dtype=torch.uint8).T},
        {"scales": torch.zeros(M, K // 32)},
        {"cos_sin_cache": torch.zeros(9, 64)},
        {"positions": torch.arange(M, dtype=torch.int32)},
        {"positions": torch.arange(M + 1)},
    ],
)
def test_other_operands_take_the_plain_gemm(aiter_op, log, change):
    assert ask(SimpleNamespace(), **change) is None
    assert ask(SimpleNamespace(), **change) is None
    assert len([line for line in log() if "launch of its own" in line]) == 1
    assert not aiter_op.asked and not aiter_op.gathered


def test_a_step_aiter_does_not_take_has_the_plain_gemm(aiter_op, log):
    """A short one, say. Usual, so not a line in the log."""
    aiter_op.takes = False
    assert ask(SimpleNamespace()) is None
    assert not aiter_op.gathered and [line for line in log() if "own" in line] == []


def test_the_layers_of_a_step_share_its_rope_rows(aiter_op):
    step, table = SimpleNamespace(), torch.zeros(9, 64, dtype=torch.bfloat16)
    tokens = torch.arange(M)

    def rows(layer, positions=tokens, cos_sin=table):
        launch = ask(step, layer, positions=positions, cos_sin_cache=cos_sin)
        return launch.rope_rows

    first = rows(3)
    assert rows(4) is first and rows(9) is first and len(aiter_op.gathered) == 1
    again = rows(3)  # another pass over the layers, on the same metadata
    assert again is not first and rows(4) is again
    assert rows(5, positions=tokens.clone()) is not again
    assert rows(6, cos_sin=table.clone()) is not rows(7)
    assert len(aiter_op.gathered) == 5


@pytest.mark.parametrize("change", [{"kv_nvfp4": False}, {"index_scale": None}])
def test_a_cache_in_another_layout_takes_the_plain_gemm(aiter_op, monkeypatch, change):
    """And with both in NVFP4 rows the layer hands over what is its own."""
    monkeypatch.setattr(
        mm, "_minimax_m3_cos_sin_cache", lambda rotary, like: (rotary, like)
    )
    seen = []
    monkeypatch.setattr(
        mha, "qkv_gemm_with_insert", lambda: lambda *a, **kw: seen.append((a, kw))
    )
    fields = {"kv_nvfp4": True, "index_scale": "index_scale", "num_heads": HEADS}
    fields |= {"fused_qkv_linear": ("linear",), "rotary_emb": "rotary"}
    fields |= {"q_norm": SimpleNamespace(weight="q weight"), "layer_num": 7}
    build = mha.SparseMHAPagedAttentionImpl._qkv_head_norm
    args = "codes", "scales", "positions", "metadata"
    build(SimpleNamespace(**fields), *args)
    want = ("codes", "scales", "linear", ("rotary", "q weight"), "positions")
    assert seen.pop() == (want, {"num_heads": HEADS, "step": "metadata", "layer": 7})
    assert build(SimpleNamespace(**{**fields, **change}), *args) is None and not seen
