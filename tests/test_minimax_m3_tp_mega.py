# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 under TP MegaMoE: a MoE layer's output is all-reduced exactly
once a step. Real constructors and norms at TP 4, collectives counted."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

TP = 4


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            m3=load("atom.models.minimax_m3.model"),
            ln=load("atom.model_ops.layernorm"),
            check=load("atom.models.minimax_m3.mono.check"),
            drafter=load("atom.spec_decode.drafter"),
            proposer=load("atom.spec_decode.dspark_proposer"),
            runner=load("atom.rollout.model_runner_ext"),
        )


@pytest.fixture(autouse=True)
def _bf16_stub_linears(mods, monkeypatch):
    # the stub linears below are strings: no folded norm writes MXFP8 for them
    monkeypatch.setattr(
        mods.m3, "fused_allreduce_gemma_rms_norm_mxfp8_supported", lambda linear: False
    )


@pytest.fixture
def m3(mods):
    return mods.m3


class _Norm(nn.Module):
    """Add, no math: the counts are the point."""

    def __init__(self):
        super().__init__()
        self.weight = torch.ones(8)
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        if residual is None:
            return x
        return x + residual, x + residual


class _Attention(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.qkv_proj = "qkv"

    def forward(self, positions, hidden_states, hidden_states_scale=None):
        return hidden_states


class _Block(nn.Module):
    def __init__(self, config=None, layer_id=-1, **kwargs):
        super().__init__()
        self.gate_up_proj = "gate_up"
        self.tp_mega = False
        self.tp_small_layers = None

    def forward(self, hidden_states, x_scale=None):
        return hidden_states

    def tp_small_rows(self, rows):
        return False  # (unpaired: MegaMoE on every step)


@pytest.fixture
def world(monkeypatch, mods):
    """TP 4, every collective a counter; returns the log and backend switch."""
    m3, ln = mods.m3, mods.ln
    log = []
    backend = {"name": "mega"}

    def fused(hidden, residual, weight, eps, gemma_norm):
        log.append("fused_allreduce_rmsnorm")
        return hidden + residual, hidden + residual

    def fused_quant(
        hidden, residual, weight, eps, quant_type, gemma_norm, quant_dtype=None
    ):
        log.append("fused_allreduce_rmsnorm_quant")
        return hidden + residual, hidden + residual, None

    def all_reduce(hidden):
        log.append("all_reduce")
        return hidden

    import aiter

    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: TP)
    monkeypatch.setattr(ln, "tensor_model_parallel_fused_allreduce_rmsnorm", fused)
    monkeypatch.setattr(
        ln, "tensor_model_parallel_fused_allreduce_rmsnorm_quant", fused_quant
    )
    monkeypatch.setattr(
        aiter,
        "get_hip_quant",
        lambda quant_type: lambda x, quant_dtype: (x, None),
        raising=False,
    )
    monkeypatch.setattr(m3, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: TP)
    monkeypatch.setattr(
        m3,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            moe_backend=backend["name"],
            sequence_parallel_size=1,
            enable_expert_parallel=False,
        ),
    )
    monkeypatch.setattr(m3, "MiniMaxM3Attention", _Attention)
    monkeypatch.setattr(m3, "MiniMaxM3SparseAttention", _Attention)
    monkeypatch.setattr(m3, "MiniMaxM3MLP", _Block)

    def moe(config, layer_id, **kwargs):
        block = _Block()
        block.tp_mega = m3._tp_mega_layer(config, layer_id)
        return block

    real_moe = m3.MiniMaxM3MoE
    monkeypatch.setattr(m3, "MiniMaxM3MoE", moe)
    return SimpleNamespace(log=log, backend=backend, real_moe=real_moe)


def _config(moe_layers):
    return SimpleNamespace(
        hidden_size=8,
        rms_norm_eps=1e-6,
        dense_intermediate_size=16,
        num_hidden_layers=len(moe_layers),
        moe_layer_freq=[int(moe) for moe in moe_layers],
    )


def _layer(m3, config, layer_num):
    """The real constructor's layer, norms swapped for the stand-in."""
    layer = m3.MiniMaxM3DecoderLayer(
        config, f"model.layers.{layer_num}", layer_num=layer_num
    )
    layer.input_layernorm = _Norm()
    layer.post_attention_layernorm = _Norm()
    return layer


# -- the real fused norms ------------------------------------------------------


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("reduced", [False, True])
def test_the_real_fused_norm_skips_its_all_reduce_only_when_reduced(
    mods, world, quant, reduced
):
    ln = mods.ln
    fn = (
        ln.fused_allreduce_gemma_rms_norm_quant
        if quant
        else ln.fused_allreduce_gemma_rms_norm
    )
    hidden, residual = torch.ones(3, 8), torch.ones(3, 8)
    fn(hidden, residual, _Norm(), reduced=reduced)
    want = "fused_allreduce_rmsnorm_quant" if quant else "fused_allreduce_rmsnorm"
    assert world.log == ([] if reduced else [want])


# -- the decoder layer, built from the config ---------------------------------


@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_the_constructor_sets_input_reduced_after_a_tp_mega_layer(m3, world, backend):
    world.backend["name"] = backend
    config = _config([False, True, True, False])
    flags = [_layer(m3, config, i).input_reduced for i in range(4)]
    mega = backend == "mega"
    assert flags == [False, False, mega, mega]


@pytest.mark.parametrize("fp8_qkv", [False, True])
@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_a_layer_after_a_tp_mega_layer_reduces_only_its_attention_output(
    m3, monkeypatch, world, backend, fp8_qkv
):
    """After MoE layer 1, layer 2's input norm (plain or FP8 quant) reduces
    only without TP MegaMoE; the post-attention norm always does."""
    world.backend["name"] = backend
    monkeypatch.setattr(
        m3, "_linear_consumes_per_token_fp8", lambda linear: fp8_qkv and linear == "qkv"
    )
    layer = _layer(m3, _config([False, True, True, False]), 2)
    x = torch.ones(5, 8)
    layer.forward(None, x, torch.zeros_like(x))
    input_norm = (
        ["fused_allreduce_rmsnorm_quant"] if fp8_qkv else ["fused_allreduce_rmsnorm"]
    )
    expected = [] if backend == "mega" else input_norm
    assert world.log == [*expected, "fused_allreduce_rmsnorm"]


@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_the_dspark_tap_reduces_only_a_partial_output(m3, world, backend):
    world.backend["name"] = backend
    layer = _layer(m3, _config([False, True]), 1)
    out = layer.aux_hidden_state((torch.ones(4, 8), torch.ones(4, 8)))
    torch.testing.assert_close(out, torch.full((4, 8), 2.0))
    assert world.log == ([] if backend == "mega" else ["all_reduce"])


def test_a_tap_on_a_paired_block_waits_for_the_next_norm(m3, world):
    """A TP MegaMoE block paired with the next norm: its layer's tap records
    nothing (that norm's residual out is the sum, `_fire_paired_tap`); an SP
    step's gathered output is taken as is."""
    world.backend["name"] = "mega"
    layer = _layer(m3, _config([False, True]), 1)
    layer.block_sparse_moe.tp_small_layers = (layer, None, _Norm())
    assert layer.aux_hidden_state((torch.ones(4, 8), torch.ones(4, 8))) is None
    full = torch.ones(4, 8)
    gathered = m3.sp_prefill.GatheredLayerOutput((full, None))
    assert layer.aux_hidden_state(gathered) is full
    assert world.log == []


# -- the model's final norm ----------------------------------------------------


class _Layer(nn.Module):
    def __init__(self, config, prefix, **kwargs):
        super().__init__()
        self.is_moe_layer = False

    def forward(self, positions, hidden_states, residual):
        return hidden_states, residual


@pytest.mark.parametrize("last_moe", [True, False])
@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_the_final_norm_after_a_tp_mega_last_layer_does_not_reduce(
    m3, monkeypatch, world, backend, last_moe
):
    """The real model's final norm reduces unless the last layer is TP MegaMoE."""
    from atom.config import CompilationLevel

    world.backend["name"] = backend
    monkeypatch.setattr(m3, "pp_holds_embedding", lambda atom_config: False)
    monkeypatch.setattr(
        m3,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )

    def make_layers(num, layer_fn, prefix, layer_num_offset=0):
        layers = [layer_fn(prefix=f"{prefix}.{i}", layer_num=i) for i in range(num)]
        return 0, num, nn.ModuleList(layers)

    monkeypatch.setattr(m3, "make_layers", make_layers)
    config = _config([True, last_moe])
    atom_config = SimpleNamespace(
        hf_config=config,
        tensor_parallel_size=TP,  # read by the TP1 prefill switch
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        quant_config=None,
        torch_dtype=torch.bfloat16,
        max_num_batched_tokens=64,
        compilation_config=SimpleNamespace(level=CompilationLevel.NO_COMPILATION),
    )
    model = m3.MiniMaxM3Model(atom_config, prefix="model", layer_type=_Layer)
    model.norm = _Norm()
    reduced = backend == "mega" and last_moe
    assert model.norm_input_reduced is reduced
    x = torch.ones(3, 8)
    out = model.forward(
        None, None, intermediate_tensors={"hidden_states": x, "residual": x}
    )
    torch.testing.assert_close(out, x * 2)
    assert world.log == ([] if reduced else ["fused_allreduce_rmsnorm"])


# -- the block -----------------------------------------------------------------


def _moe(cls, backend):
    moe = object.__new__(cls)
    nn.Module.__init__(moe)
    moe.tp_mega = True
    moe.tp_mega_shared = {"w1_shared": torch.ones(1)}
    moe.gate = lambda hidden: hidden[:, :2]
    moe.experts = SimpleNamespace()
    moe.tp_mega_backend = backend
    moe.tp_small = None
    moe.tp_small_layers = None
    moe.layer_name = "model.layers.1.block_sparse_moe"
    return moe


def _op_context(monkeypatch, m3, context):
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )
    # The op's Python implementation runs directly on eager CPU tensors.
    op_globals = m3.tp_mega_moe_forward_op.__wrapped__.__globals__
    monkeypatch.setitem(op_globals, "get_current_atom_config", lambda: config)
    return config


@pytest.mark.parametrize("rows", [1, 6145, 32768])
@pytest.mark.parametrize("tp_mega", [True, False])
def test_every_step_runs_the_kernel_and_is_reduced_once(
    m3, world, monkeypatch, tp_mega, rows
):
    """`MiniMaxM3MoE.forward` under TP MegaMoE: every step, through the op, on
    the kernel (handed the block's shared expert), reduced there only;
    otherwise the standard TP-partial path."""
    calls = []

    def forward(experts, hidden, logits, shared):
        calls.append((hidden.shape[0], shared))
        return hidden * 3

    moe = _moe(world.real_moe, SimpleNamespace(forward=forward))
    moe.tp_mega = tp_mega
    moe.layer_name = "model.layers.0.block_sparse_moe"
    moe._forward = lambda hidden: hidden * 5
    _op_context(monkeypatch, m3, {moe.layer_name: moe})
    hidden = torch.ones(1, rows, 4)
    out = moe.forward(hidden)
    torch.testing.assert_close(out, hidden * (3 if tp_mega else 5))
    assert calls == ([(rows, moe.tp_mega_shared)] if tp_mega else [])
    assert world.log == []


def test_a_tp_mega_block_registers_under_its_prefix_once(m3, world, monkeypatch):
    """Registered for the op under its prefix, once; the op names a missing one."""
    context = {}
    config = _op_context(monkeypatch, m3, context)
    monkeypatch.setattr(m3, "get_current_atom_config", lambda: config)
    moe = _moe(world.real_moe, SimpleNamespace(forward=lambda e, h, lg, s: h * 3))
    m3._register_tp_mega_block(moe, "model.layers.1.block_sparse_moe")
    assert context == {"model.layers.1.block_sparse_moe": moe}
    assert moe.layer_name == "model.layers.1.block_sparse_moe"
    with pytest.raises(ValueError, match="Duplicate layer name"):
        m3._register_tp_mega_block(moe, moe.layer_name)
    op = m3.tp_mega_moe_forward_op.__wrapped__
    hidden = torch.ones(2, 4)
    torch.testing.assert_close(op(hidden, moe.layer_name), hidden * 3)
    with pytest.raises(RuntimeError, match="no MoE block registered as 'other'"):
        op(hidden, "other")


@pytest.mark.parametrize("missing", ["shared", "backend"])
def test_tp_mega_forward_before_setup_names_the_missing_step(m3, world, missing):
    moe = _moe(world.real_moe, SimpleNamespace(forward=lambda *a: None))
    moe.layer_name = "model.layers.1.block_sparse_moe"
    if missing == "shared":
        moe.tp_mega_shared = None
    else:
        moe.tp_mega_backend = None
    with pytest.raises(RuntimeError, match="ran before its setup"):
        moe.tp_mega_forward(torch.ones(2, 4))


@pytest.mark.parametrize("selected", [True, False])
def test_tp_mega_layer_is_the_moe_layers_under_the_mega_backend(
    m3, monkeypatch, selected
):
    monkeypatch.setattr(m3, "tp_mega_moe_selected", lambda config: selected)
    monkeypatch.setattr(m3, "get_current_atom_config", lambda: None)
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 4)
    config = _config([True, False, True])
    assert [m3._tp_mega_layer(config, i) for i in (-1, 0, 1, 2)] == [
        False,
        selected,
        False,
        selected,
    ]
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 1)
    assert not m3._tp_mega_layer(config, 0)


@pytest.mark.parametrize(
    "override, refused",
    [({}, False), ({"swiglu_alpha": 1.702, "swiglu_beta": 1.0}, False),
     ({"swiglu_beta": 0.0}, True), ({"swiglu_alpha": 1.5}, True)],
)  # fmt: skip
def test_tp_mega_refuses_a_swiglu_its_kernels_do_not_apply(m3, override, refused):
    # The shared MLP honours swiglu_alpha / beta; AITER's MegaMoeTP does not.
    config = SimpleNamespace(**override)
    if refused:
        with pytest.raises(ValueError, match="moe-backend standard"):
            m3._check_tp_mega_activation(config)
    else:
        m3._check_tp_mega_activation(config)


# -- the mono decode checker (ATOM_MONO_CHECK) ---------------------------------


@pytest.mark.parametrize("backend", ["mega", "standard"])
@pytest.mark.parametrize("rank", [0, 1])
def test_the_mono_checker_feeds_and_reduces_the_original_layer_once(
    mods, monkeypatch, world, backend, rank
):
    """After a TP MegaMoE layer every rank is fed ``ar`` (its norm adds no
    all-reduce), and a TP MegaMoE block's output is not reduced again."""
    m3, check = mods.m3, mods.check
    world.backend["name"] = backend
    reduced = []
    monkeypatch.setattr(
        check, "tensor_model_parallel_all_reduce", lambda t: reduced.append(t) or t
    )
    config = _config([False, True, True])
    layer = _layer(m3, config, 2)  # after the MoE layer 1, itself MoE
    ar, zeros = torch.ones(3, 8), torch.zeros(3, 8)
    fed = check._reference_input(layer, ar, zeros, rank)
    mega = backend == "mega"
    assert fed is (ar if mega or rank == 0 else zeros)
    out = torch.full((3, 8), 2.0)
    assert check._reference_reduced(layer, out) is out
    assert len(reduced) == (0 if mega else 1)


# -- decode-size steps on MegaMoeTP's small-M chain ------------------------------


def _small_moe(m3, world, monkeypatch, calls, tapped=False, pre_hooked=False):
    """A TP MegaMoE block paired with the next layer; aiter's small-M entry
    (8-128 rows, x5) and its kernel (x3) replaced by stand-ins."""

    def forward(experts, hidden, logits, shared):
        calls.append(hidden.shape[0])
        return hidden * 3

    def forward_small(x, w1, w1_scale, w2, w2_scale, small, scale, num_valid_rows):
        calls.append(("small", x.shape[0], small, scale, num_valid_rows))
        return x * 5

    def small_ok(rows):
        return 8 <= rows <= 128

    aiter = SimpleNamespace(small_ok=small_ok, forward_small=forward_small)
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: aiter)
    monkeypatch.setattr(m3, "_tp_group_any", lambda flag: flag)  # the ranks agree
    backend = SimpleNamespace(forward=forward)
    moe = _moe(world.real_moe, backend)
    moe.experts = SimpleNamespace(
        w13_weight=1, w13_weight_scale=2, w2_weight=3, w2_weight_scale=4
    )
    moe.routed_scaling_factor = 2
    moe.gate = SimpleNamespace(weight=torch.ones(2, 4))
    layer = nn.Identity()
    if tapped:
        layer.register_forward_hook(lambda *args: None)
    moe.tp_small = {"gate": torch.ones(1)}
    moe.register_buffer("tp_small_gate", moe.tp_small["gate"])
    nxt = nn.Identity()
    nxt.input_layernorm = _Norm()
    nxt.self_attn = SimpleNamespace(qkv_proj="bf16 qkv")
    nxt.input_ar_mxfp8 = False
    if pre_hooked:
        nxt.register_forward_pre_hook(lambda *args: None)
    moe.tp_small_layers = (layer, nxt, nxt.input_layernorm)
    return moe


@pytest.mark.parametrize(
    "rows, small",
    [(1, False), (7, False), (8, True), (64, True), (128, True)]
    + [(129, False), (256, False), (8192, False)],
)
def test_only_a_step_aiter_serves_runs_the_small_chain(
    m3, world, monkeypatch, rows, small
):
    """A row count the chain serves (`MegaMoeTP.small_ok`):
    `forward_small` with the block's weights and the pass's real row count, no
    kernel launch; any other step: the MegaMoE kernel, all-reduced there."""
    from atom.utils import forward_context

    valid = torch.tensor(5)
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda n: valid)
    calls = []
    moe = _small_moe(m3, world, monkeypatch, calls)
    moe.gate = lambda hidden: hidden[:, :2]
    hidden = torch.ones(rows, 4)
    out = moe.tp_mega_forward(hidden)
    assert moe.tp_small_rows(rows) is small
    torch.testing.assert_close(out, hidden * (5 if small else 3))
    assert calls == ([("small", rows, moe.tp_small, 2.0, valid)] if small else [rows])
    assert world.log == []


@pytest.mark.parametrize("why", ["tbo", "no chain"])
def test_a_decode_size_step_stays_on_the_kernel_where_partial_is_unsafe(
    m3, world, monkeypatch, why
):
    """A TBO micro-batch, a block without the chain's weights: MegaMoE as on
    every other step."""
    calls = []
    moe = _small_moe(m3, world, monkeypatch, calls)
    moe.gate = lambda hidden: hidden[:, :2]
    if why == "tbo":
        monkeypatch.setattr(m3.ubatching, "tbo_active", lambda: True)
    if why == "no chain":
        moe.tp_small = None
    hidden = torch.ones(64, 4)
    torch.testing.assert_close(moe.tp_mega_forward(hidden), hidden * 3)
    assert calls == [64]


@pytest.mark.parametrize("hook", ["tap", "next pre-hook"])
def test_a_hooked_layer_still_runs_the_small_chain(m3, world, monkeypatch, hook):
    """Only the row count picks the path: a DSpark tap on the block's layer
    (served by the next norm) or a pre-hook on the next layer does not. (Such
    a pre-hook reads the TP-partial output and is unsupported:
    `MiniMaxM3MoE.tp_small_rows`.)"""
    from atom.utils import forward_context

    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda n: n)
    calls = []
    moe = _small_moe(
        m3, world, monkeypatch, calls, tapped=hook == "tap", pre_hooked=hook != "tap"
    )
    hidden = torch.ones(64, 4)
    torch.testing.assert_close(moe.tp_mega_forward(hidden), hidden * 5)
    assert [c[0] for c in calls] == ["small"]


@pytest.mark.parametrize("rows, small", [(64, True), (256, False)])
def test_the_next_input_norm_reduces_only_a_partial_step(
    m3, world, monkeypatch, rows, small
):
    """`tp_mega_next_norm` decides as `tp_mega_forward` did, from the row
    count alone: fused all-reduce + norm after the small chain, the plain
    norm after the kernel."""
    moe = _small_moe(m3, world, monkeypatch, [])
    hidden, residual = torch.ones(rows, 8), torch.ones(rows, 8)
    out, res = moe.tp_mega_next_norm(hidden, residual)
    torch.testing.assert_close(out, hidden + residual)
    torch.testing.assert_close(res, hidden + residual)
    assert world.log == (["fused_allreduce_rmsnorm"] if small else [])


@pytest.mark.parametrize("has_entry", [True, False])
@pytest.mark.parametrize("fp8_qkv", [False, True])
@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_the_model_pairs_tp_mega_blocks_with_a_bf16_input_norm(
    m3, monkeypatch, world, backend, fp8_qkv, has_entry
):
    """Layers 1-3 are MoE. Under TP MegaMoE the blocks of 1 and 2 pair with
    layers 2 and 3 (whose input norm then asks the block per step), the last
    block with the final norm; a quantizing input norm takes no pair. The
    pairing does not depend on the installed aiter (the traced graph stays
    the same): without its entries every step is reduced."""
    world.backend["name"] = backend
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: object() if has_entry else None)
    monkeypatch.setattr(
        m3, "_linear_consumes_per_token_fp8", lambda linear: fp8_qkv and linear == "qkv"
    )
    config = _config([False, True, True, True])
    layers = [_layer(m3, config, i) for i in range(4)]
    for layer in layers:
        layer.block_sparse_moe = layer.block_sparse_moe if layer.is_moe_layer else None
    model = _wired_model(m3, monkeypatch, layers)
    paired = backend == "mega" and not fp8_qkv
    for i, layer in enumerate(layers):
        prev = layers[i - 1] if i else None
        expect = paired and i in (2, 3)
        assert (layer.prev_tp_small_block is not None) is expect
        if expect:
            assert layer.prev_tp_small_block[0] is prev.block_sparse_moe
            pair = (prev, layer, layer.input_layernorm)
            assert prev.block_sparse_moe.tp_small_layers == pair
    # (the final norm takes any TP-partial output: bf16 add + norm)
    last = layers[3].block_sparse_moe
    final = backend == "mega"
    assert (model.norm_tp_small_block == (last,)) is final
    if final:
        assert last.tp_small_layers == (layers[3], None, model.norm)


def _wired_model(m3, monkeypatch, layers, last_rank=True):
    """`MiniMaxM3Model._wire_tp_small_moe` on these layers (one PP stage)."""
    monkeypatch.setattr(
        m3, "get_pp_group", lambda: SimpleNamespace(is_last_rank=last_rank)
    )
    model = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        norm=_Norm(),
        norm_tp_small_block=None,
    )
    m3.MiniMaxM3Model._wire_tp_small_moe(model)
    return model


def test_the_last_block_of_an_earlier_pp_stage_stays_unpaired(m3, monkeypatch, world):
    """No final norm on this stage: the last block keeps MegaMoE every step."""
    world.backend["name"] = "mega"
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: object())
    config = _config([False, True])
    layers = [_layer(m3, config, i) for i in range(2)]
    model = _wired_model(m3, monkeypatch, layers, last_rank=False)
    assert layers[1].block_sparse_moe.tp_small_layers is None
    assert model.norm_tp_small_block is None


def test_a_paired_layer_runs_its_input_norm_through_the_block_op(
    m3, monkeypatch, world
):
    """The paired layer hands (hidden, residual) and the previous block's name
    to `tp_mega_next_norm_op` instead of the static reduced norm."""
    world.backend["name"] = "mega"
    layer = _layer(m3, _config([False, True, True]), 2)
    prev = nn.Identity()
    taps, other = [], []
    prev.register_forward_hook(_summed_hook(taps))
    prev.register_forward_hook(lambda module, inputs, out: other.append(out))
    layer.prev_tp_small_block = (
        SimpleNamespace(layer_name="model.layers.1.moe", tp_small_layers=(prev,)),
    )
    seen = []

    def op(hidden, residual, layer_name):
        seen.append(layer_name)
        return hidden + residual, (hidden + residual) * 7  # (normed, residual out)

    monkeypatch.setattr(m3, "tp_mega_next_norm_op", op)
    x = torch.ones(5, 8)
    layer.forward(None, x, torch.zeros_like(x))
    assert seen == ["model.layers.1.moe"]
    assert world.log == ["fused_allreduce_rmsnorm"]  # the post-attention norm
    # the previous layer's tap: this norm's residual out, nothing left to add
    assert len(taps) == 1 and taps[0][1] is None
    torch.testing.assert_close(taps[0][0], x * 7)
    assert other == []  # an unmarked hook only runs on the layer's own call


def _summed_hook(taps):
    """A forward hook marked as reading a layer's summed output (as
    `install_aux_taps` marks a DSpark tap)."""

    def hook(module, inputs, out):
        taps.append(out)

    hook.takes_summed_output = True
    return hook


def test_the_final_norm_reduces_a_paired_last_block_and_serves_its_tap(
    m3, monkeypatch, world
):
    """A last TP MegaMoE block paired with the final norm: the model runs that
    norm through `tp_mega_next_norm_op` and hands its residual out to the last
    layer's tap."""
    from atom.config import CompilationLevel

    world.backend["name"] = "mega"
    monkeypatch.setattr(m3, "pp_holds_embedding", lambda atom_config: False)
    monkeypatch.setattr(
        m3,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: object())

    def make_layers(num, layer_fn, prefix, layer_num_offset=0):
        layers = [layer_fn(prefix=f"{prefix}.{i}", layer_num=i) for i in range(num)]
        return 0, num, nn.ModuleList(layers)

    monkeypatch.setattr(m3, "make_layers", make_layers)
    config = _config([False, True])

    def layer_type(config, prefix, layer_num, **kwargs):
        layer = _layer(m3, config, layer_num)
        layer.forward = lambda positions, hidden, residual: (hidden, residual)
        return layer

    atom_config = SimpleNamespace(
        hf_config=config,
        tensor_parallel_size=TP,
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        quant_config=None,
        torch_dtype=torch.bfloat16,
        max_num_batched_tokens=64,
        compilation_config=SimpleNamespace(level=CompilationLevel.NO_COMPILATION),
    )
    model = m3.MiniMaxM3Model(atom_config, prefix="model", layer_type=layer_type)
    block = model.layers[1].block_sparse_moe
    assert model.norm_tp_small_block == (block,)
    block.layer_name = "model.layers.1.moe"
    taps, seen, calls = [], [], []
    model.layers[1].register_forward_hook(_summed_hook(taps))
    model.layers[1].register_forward_hook(lambda *args: calls.append(1))

    def op(hidden, residual, layer_name):
        seen.append(layer_name)
        return hidden + residual, (hidden + residual) * 7  # (normed, residual out)

    monkeypatch.setattr(m3, "tp_mega_next_norm_op", op)
    x = torch.ones(3, 8)
    out = model.forward(
        None, None, intermediate_tensors={"hidden_states": x, "residual": x}
    )
    torch.testing.assert_close(out, x * 2)
    assert seen == ["model.layers.1.moe"] and world.log == []
    # the marked hook ran on the layer's own call (raw output) and on the final
    # norm's residual out; an unmarked one (the debug dump) once per step
    assert len(taps) == 2 and taps[1][1] is None
    torch.testing.assert_close(taps[1][0], x * 14)
    assert calls == [1]


def test_a_block_paired_with_the_final_norm_reduces_only_a_partial_step(
    m3, world, monkeypatch
):
    """`tp_mega_next_norm` of the last block (no next layer): the final norm,
    with the all-reduce fused in only after the small chain."""
    moe = _small_moe(m3, world, monkeypatch, [])
    final = _Norm()
    moe.tp_small_layers = (moe.tp_small_layers[0], None, final)
    for rows, small in [(64, True), (256, False)]:
        world.log.clear()
        hidden, residual = torch.ones(rows, 8), torch.ones(rows, 8)
        out, res = moe.tp_mega_next_norm(hidden, residual)
        torch.testing.assert_close(out, hidden + residual)
        torch.testing.assert_close(res, hidden + residual)
        assert world.log == (["fused_allreduce_rmsnorm"] if small else [])


@pytest.mark.parametrize(
    "why", ["kept", "refused", "build failed", "another rank failed", "old aiter"]
)
def test_the_load_probe_keeps_the_chain_only_where_aiter_takes_it(
    m3, world, monkeypatch, why
):
    """`post_load` runs one eager step; an error from aiter (operands it does
    not take, a kernel that does not build) leaves the block on MegaMoE on
    every step. Chain weights restored from the weight cache on an aiter
    without the chain are dropped the same way, without a group vote."""
    calls = []
    moe = _small_moe(m3, world, monkeypatch, calls)
    if why == "old aiter":
        monkeypatch.setattr(m3, "_mega_moe_tp", lambda: None)
    if why == "refused":

        def refuse(*args, **kwargs):
            raise ValueError("w1 must be preshuffled")

        m3._mega_moe_tp().forward_small = refuse
    if why == "build failed":

        def fail(*args, **kwargs):
            raise RuntimeError("kernel compile failed")

        m3._mega_moe_tp().forward_small = fail
    asked = []
    monkeypatch.setattr(m3, "_tp_group_any", lambda flag: asked.append(flag) or flag)
    if why == "another rank failed":
        # this rank's probe passes; a peer's did not: all ranks drop the chain
        monkeypatch.setattr(
            m3, "_tp_group_any", lambda flag: asked.append(flag) or True
        )
    moe.post_load()
    if why == "another rank failed":
        assert asked == [False]
    if why == "old aiter":
        assert asked == [] and calls == []  # no vote, no probe
    if why == "kept":
        assert [c[1] for c in calls] == [m3.TP_SMALL_PROBE_ROWS]
        assert moe.tp_small_rows(64)
    else:
        assert moe.tp_small is None and not moe.tp_small_rows(64)
        assert not hasattr(moe, "tp_small_gate")  # the buffers are freed


@pytest.mark.parametrize(
    "why",
    ["built", "unpaired", "old aiter", "other swiglu limit",
     "other top-k", "other expert count", "softmax scores"],
)  # fmt: skip
def test_the_chain_weights_come_from_aiter_only_where_a_step_would_use_them(
    m3, world, monkeypatch, why
):
    """`MegaMoeTP.small_weights` gets the shared expert's checkpoint tensors
    and the router's; its dict is kept as buffers. Nothing is built for an
    unpaired block (the last layer's, or before a quantizing input norm) or on
    an aiter without the entries."""
    seen = []

    def small_weights(*tensors):
        seen.append(tensors)
        return {"gate": torch.ones(1)}

    aiter = None if why == "old aiter" else SimpleNamespace(small_weights=small_weights)
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: aiter)
    moe = _moe(world.real_moe, None)
    moe.e_score_correction_bias = torch.zeros(2)
    moe.gate = SimpleNamespace(weight=torch.ones(2, 4))
    # (the chain's kernels clamp SwiGLU at 7: an overridden limit keeps MegaMoE)
    moe.experts.swiglu_limit = 5.0 if why == "other swiglu limit" else 7.0
    # (and its router is top-4 of 128 by sigmoid: an override keeps MegaMoE)
    moe.experts.top_k = 2 if why == "other top-k" else 4
    moe.experts.global_num_experts = 64 if why == "other expert count" else 128
    moe.experts.scoring_func = "softmax" if why == "softmax scores" else "sigmoid"
    if why != "unpaired":
        moe.tp_small_layers = (nn.Identity(), nn.Identity())
    proj = lambda v: SimpleNamespace(
        weight=SimpleNamespace(data=v), weight_scale=SimpleNamespace(data=v + 1)
    )
    small = moe._tp_small_weights(proj(1), proj(3))
    if why == "built":
        assert seen[0][:4] == (1, 2, 3, 4)
        assert torch.equal(seen[0][4], moe.gate.weight) and small is not None
        assert moe.tp_small_gate is small["gate"]
    else:
        assert small is None and seen == []


def test_a_next_layer_that_quantizes_after_the_pairing_keeps_megamoe(
    m3, monkeypatch, world
):
    """The model pairs at construction; an online quant recipe makes the next
    layer's qkv_proj a per-token FP8 consumer at load. Its input norm then
    takes the quantizing branch (which reads an all-reduced output), so
    `post_load` drops the chain and every step stays on MegaMoE."""
    world.backend["name"] = "mega"
    config = _config([False, True, True])
    layers = [_layer(m3, config, i) for i in range(3)]
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: object())
    _wired_model(m3, monkeypatch, layers)
    assert layers[2].prev_tp_small_block is not None  # paired while bf16
    moe = _small_moe(m3, world, monkeypatch, [])
    moe.tp_small_layers = (layers[1], layers[2], layers[2].input_layernorm)
    monkeypatch.setattr(
        m3, "_linear_consumes_per_token_fp8", lambda linear: linear == "qkv"
    )
    moe.post_load()
    assert moe.tp_small is None and not moe.tp_small_rows(64)
    x = torch.ones(5, 8)
    monkeypatch.setattr(m3, "tp_mega_next_norm_op", None)  # must not be reached
    layers[2].forward(None, x, torch.zeros_like(x))
    assert world.log == ["fused_allreduce_rmsnorm"]  # the post-attention norm only


@pytest.mark.parametrize("aiter", ["with entries", "without entries", "no module"])
def test_the_small_m_entries_are_feature_detected(m3, monkeypatch, aiter):
    """`_mega_moe_tp` is aiter's MegaMoeTP only where it has the entries that
    run its decode-size chain; an older aiter (or none) gives None:
    every step on the kernel."""
    import sys
    from types import ModuleType

    names = ("small_weights", "small_ok", "forward_small")
    have = names if aiter == "with entries" else names[:2]
    cls = type("MegaMoeTP", (), dict.fromkeys(have))
    module = ModuleType("aiter.ops.flydsl.mega_moe_tp")
    if aiter != "no module":
        module.MegaMoeTP = cls
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.mega_moe_tp", module)
    m3._mega_moe_tp.cache_clear()
    try:
        assert m3._mega_moe_tp() is (cls if aiter == "with entries" else None)
    finally:
        m3._mega_moe_tp.cache_clear()


# -- ... before a layer whose input norm also quantizes to MXFP8 -----------------


@pytest.mark.parametrize("rows, small", [(64, True), (256, False)])
def test_the_mxfp8_input_norm_reduces_only_a_partial_step(
    m3, world, monkeypatch, rows, small
):
    """The next layer's fused AR + norm + MXFP8 takes a TP-partial output as
    the bf16 one does: all-reduce fused in after the small chain; norm, then
    quant, after the kernel."""
    monkeypatch.setattr(
        m3,
        "fused_allreduce_gemma_rms_norm_quant",
        lambda hidden, residual, norm, quant_type, quant_dtype, *, reduced: (
            world.log.append((quant_type, quant_dtype, reduced)),
            "scales",
            hidden + residual,
        ),
    )
    moe = _small_moe(m3, world, monkeypatch, [])
    hidden, residual = torch.ones(rows, 8), torch.ones(rows, 8)
    _, scales, res = moe.tp_mega_next_norm(hidden, residual, mxfp8=True)
    assert scales == "scales"
    torch.testing.assert_close(res, hidden + residual)
    assert world.log == [("per_1x32", torch.float8_e4m3fn, not small)]


@pytest.mark.parametrize("input_norm", ["bf16", "mxfp8", "per-token fp8"])
def test_a_block_pairs_with_a_bf16_or_mxfp8_input_norm_and_the_layer_asks_it(
    m3, monkeypatch, world, input_norm
):
    """A TP MegaMoE block pairs with a next layer whose input norm is bf16 or
    fused AR + norm + MXFP8 (that layer then asks the block per step through
    the matching op), not with a per-token FP8 one (static, reduced)."""
    world.backend["name"] = "mega"
    monkeypatch.setattr(m3, "_mega_moe_tp", lambda: object())
    monkeypatch.setattr(
        m3,
        "_linear_consumes_per_token_fp8",
        lambda linear: input_norm == "per-token fp8" and linear == "qkv",
    )
    config = _config([False, True, True])
    layers = [_layer(m3, config, i) for i in range(3)]
    layers[2].input_ar_mxfp8 = input_norm == "mxfp8"
    layers[1].block_sparse_moe.layer_name = "model.layers.1.moe"
    _wired_model(m3, monkeypatch, layers)
    assert (layers[2].prev_tp_small_block is not None) is (
        input_norm != "per-token fp8"
    )
    seen = []

    def op(kind):
        def run(hidden, residual, layer_name):
            seen.append(kind)
            out = hidden + residual
            return (out, out) if kind == "bf16" else (out, None, out)

        return run

    monkeypatch.setattr(m3, "tp_mega_next_norm_op", op("bf16"))
    monkeypatch.setattr(m3, "tp_mega_next_norm_mxfp8_op", op("mxfp8"))
    x = torch.ones(5, 8)
    layers[2].forward(None, x, torch.zeros_like(x))
    assert seen == ([] if input_norm == "per-token fp8" else [input_norm])


def test_a_rank_without_chain_weights_still_votes_for_its_paired_block(
    m3, world, monkeypatch
):
    """Every rank of a paired block joins the group verdict, also the one whose
    aiter built no weights (it reports a failure); an unpaired block asks
    nothing."""
    moe = _small_moe(m3, world, monkeypatch, [])
    asked = []
    monkeypatch.setattr(m3, "_tp_group_any", lambda flag: asked.append(flag) or flag)
    moe.tp_small = None
    moe.post_load()
    assert asked == [True] and moe.tp_small is None
    moe.tp_small_layers = None
    moe.post_load()
    assert asked == [True]


# -- the real producers of a summed-output hook ---------------------------------


def _paired_last_layer(m3, world):
    """Layer 1 (TP MegaMoE) paired with the final norm, its forward a stand-in
    returning a TP-partial ``(hidden, residual)``."""
    world.backend["name"] = "mega"
    layer = _layer(m3, _config([False, True]), 1)
    layer.forward = lambda positions, hidden, residual: (hidden, residual)
    block = layer.block_sparse_moe
    block.tp_small_layers = (layer, None, _Norm())
    return layer, block


def test_install_aux_taps_serves_a_dspark_tap_the_paired_norms_residual(
    mods, world, monkeypatch
):
    """A DSpark tap armed by `install_aux_taps` (the drafter's buffer write,
    DSpark's extractor) on a paired TP MegaMoE layer: the layer's own call
    writes nothing, the paired norm's residual out fills the buffer rows."""
    m3, drafter = mods.m3, mods.drafter
    layer, block = _paired_last_layer(m3, world)
    ctx = SimpleNamespace(
        is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
    )
    monkeypatch.setattr(
        drafter, "get_forward_context", lambda: SimpleNamespace(context=ctx)
    )
    spec = drafter.AuxCaptureSpec(
        layer_ids=(1,),
        hidden_size=8,
        extract=mods.proposer.DSparkProposer._extract_layer_hidden,
    )
    owner = SimpleNamespace(_aux_buffers=[torch.zeros(6, 8)])
    target = SimpleNamespace(layers=[nn.Identity(), layer])
    drafter.install_aux_taps(
        target, spec, (1,), lambda i, e: drafter.Drafter._make_aux_hook(owner, 0, e)
    )
    x = torch.ones(5, 8)
    layer(None, x, x)  # the layer's own call: TP-partial, nothing recorded
    torch.testing.assert_close(owner._aux_buffers[0], torch.zeros(6, 8))
    residual = torch.arange(40.0).view(5, 8)
    m3._fire_paired_tap(block, None, residual)
    torch.testing.assert_close(owner._aux_buffers[0][:5], residual)


def test_torchspecs_hook_reads_the_paired_norms_residual(mods, world):
    """TorchSpec's hidden-state export (`_register_hidden_state_hooks`) on a
    paired TP MegaMoE layer keeps the paired norm's residual out, not the
    layer's own TP-partial sum."""
    m3, runner_class = mods.m3, mods.runner.RLHFModelRunner
    layer, block = _paired_last_layer(m3, world)
    runner = SimpleNamespace(
        label="rollout",
        model=SimpleNamespace(
            forward=lambda input_ids, positions: None,
            language_model=SimpleNamespace(
                model=SimpleNamespace(layers=[nn.Identity(), layer])
            ),
        ),
        _aux_layer_ids={1},
        _hook_capture_enabled=True,
        _hook_captured_hidden_states={},
    )
    for name in (
        "_model_forward_accepts_capture_arg",
        "_find_decoder_layers_for_capture",
    ):
        setattr(runner, name, getattr(runner_class, name).__get__(runner))
    assert runner_class._register_hidden_state_hooks(runner)
    x = torch.ones(5, 8)
    layer(None, x, x)
    residual = torch.arange(40.0).view(5, 8)
    m3._fire_paired_tap(block, None, residual)
    torch.testing.assert_close(runner._hook_captured_hidden_states[1], residual)
