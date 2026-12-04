# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 under TP MegaMoE: a MoE layer's output is all-reduced exactly
once a step.

Every step runs the kernel, which all-reduces in the same launch, so
whatever reads the output next -- the next layer's input norm, the final
norm, the DSpark tap -- skips its own all-reduce, by a flag the real
constructors set from the config. The layers and the model are built through
their real `__init__` (attention / MoE / MLP stand-ins inside), and the norms
run the real `fused_allreduce_gemma_rms_norm[_quant]` at TP 4 with only the
collective ops replaced, so each all-reduce is counted where it happens.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

TP = 4


@pytest.fixture(scope="module")
def mods():
    """The model and layernorm modules; on a host without a usable AITER (the
    CPU job) against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            m3=load("atom.models.minimax_m3.model"),
            ln=load("atom.model_ops.layernorm"),
            check=load("atom.models.minimax_m3.mono.check"),
        )


@pytest.fixture
def m3(mods):
    return mods.m3


class _Norm(nn.Module):
    """A Gemma RMSNorm stand-in: add, no math (the counts are the point)."""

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
    """The MoE block / dense MLP stand-in: its output as is."""

    def __init__(self, config=None, layer_id=-1, **kwargs):
        super().__init__()
        self.gate_up_proj = "gate_up"
        self.tp_mega = False

    def forward(self, hidden_states, x_scale=None):
        return hidden_states

    def tp_small_rows(self, rows):
        return False  # (unpaired: MegaMoE on every step)


@pytest.fixture
def world(monkeypatch, mods):
    """TP 4 with every collective replaced by a counter: the fused all-reduce
    norms (plain and FP8 quant) and the plain all-reduce (the DSpark tap).
    Returns the log and a switch for `--moe-backend mega`."""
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
    # (the reduced quant path quantizes after the norm)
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
        # the real block's flag, from the same predicate its __init__ uses
        block = _Block()
        block.tp_mega = m3._tp_mega_layer(config, layer_id)
        return block

    real_moe = m3.MiniMaxM3MoE
    monkeypatch.setattr(m3, "MiniMaxM3MoE", moe)
    return SimpleNamespace(log=log, backend=backend, real_moe=real_moe)


def _config(moe_layers):
    """A text config whose layer `i` is MoE where `moe_layers[i]`."""
    return SimpleNamespace(
        hidden_size=8,
        rms_norm_eps=1e-6,
        dense_intermediate_size=16,
        num_hidden_layers=len(moe_layers),
        moe_layer_freq=[int(moe) for moe in moe_layers],
    )


def _layer(m3, config, layer_num):
    """A decoder layer from the real constructor, its norms swapped for the
    stand-in after construction (the flags stay the constructor's)."""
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
    """At TP 4, `reduced=True` runs add + norm (+ quant) with no collective;
    `reduced=False` runs the fused all-reduce norm."""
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
    """Layers: dense, MoE, MoE, dense. Under TP MegaMoE the layer after each
    MoE layer takes its input reduced; nothing else does."""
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
    """Layer 2 follows the MoE layer 1. Its input norm (plain, or with the FP8
    quant its qkv_proj takes) all-reduces only without TP MegaMoE; the
    post-attention norm always does (the attention output is TP-partial)."""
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
    """`MiniMaxM3Model` built by its real constructor, its forward run
    through the final norm (a last PP stage, layers as stand-ins): the final
    norm all-reduces unless the last layer is a TP MegaMoE layer."""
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
    moe._tp_small_row_ids = {}
    moe.tp_small_windows = tuple(sys.modules[cls.__module__].TP_SMALL_WINDOWS)
    moe.layer_name = "model.layers.1.block_sparse_moe"
    return moe


@pytest.mark.parametrize("rows", [1, 897, 1024, 6145, 8192, 32768])
def test_every_step_runs_the_kernel_and_is_reduced_once(m3, world, rows):
    """No fallback to the standard MoE: whatever the row count, the block's
    output comes from the kernel, all-reduced there and nowhere else."""
    calls = []

    def forward(experts, hidden, logits, shared):
        calls.append((hidden.shape[0], shared))
        return hidden * 3

    moe = _moe(world.real_moe, SimpleNamespace(forward=forward))
    moe._forward = None  # the standard path must not run (None: TypeError)
    hidden = torch.ones(rows, 4)
    out = moe.tp_mega_forward(hidden)
    torch.testing.assert_close(out, hidden * 3)
    assert world.log == []
    # The block hands the backend its own shared expert, explicitly.
    assert calls == [(rows, moe.tp_mega_shared)]


@pytest.mark.parametrize("tp_mega", [True, False])
def test_the_block_forward_dispatches_to_the_kernel_op(m3, world, monkeypatch, tp_mega):
    """`MiniMaxM3MoE.forward` is the production entry: under TP MegaMoE it runs
    the block through `tp_mega_moe_forward_op` (looked up by `layer_name` in
    the static forward context), whose output is already reduced; otherwise
    it runs the standard (TP-partial) path."""
    calls = []

    def forward(experts, hidden, logits, shared):
        calls.append(hidden.shape[0])
        return hidden * 3

    moe = _moe(world.real_moe, SimpleNamespace(forward=forward))
    moe.tp_mega = tp_mega
    moe.layer_name = "model.layers.0.block_sparse_moe"
    moe._forward = lambda hidden: hidden * 5
    context = {moe.layer_name: moe}
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )
    # The op's Python implementation runs directly on eager CPU tensors.
    op_globals = m3.tp_mega_moe_forward_op.__wrapped__.__globals__
    monkeypatch.setitem(op_globals, "get_current_atom_config", lambda: config)
    hidden = torch.ones(2, 3, 4)
    out = moe.forward(hidden)
    assert out.shape == hidden.shape
    torch.testing.assert_close(out, hidden * (3 if tp_mega else 5))
    assert calls == ([6] if tp_mega else [])
    assert world.log == []


def test_a_tp_mega_block_registers_under_its_prefix_once(m3, world, monkeypatch):
    """The block registers itself in the static forward context under its
    prefix (its `layer_name`), where the kernel op finds it; a second block of
    the same name is refused, and the op names a missing one."""
    context = {}
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )
    monkeypatch.setattr(m3, "get_current_atom_config", lambda: config)
    moe = _moe(world.real_moe, SimpleNamespace(forward=lambda e, h, lg, s: h * 3))
    m3._register_tp_mega_block(moe, "model.layers.1.block_sparse_moe")
    assert moe.layer_name == "model.layers.1.block_sparse_moe"
    assert context == {moe.layer_name: moe}
    with pytest.raises(ValueError, match="Duplicate layer name"):
        m3._register_tp_mega_block(moe, moe.layer_name)
    op_globals = m3.tp_mega_moe_forward_op.__wrapped__.__globals__
    monkeypatch.setitem(op_globals, "get_current_atom_config", lambda: config)
    hidden = torch.ones(2, 4)
    torch.testing.assert_close(
        m3.tp_mega_moe_forward_op.__wrapped__(hidden, moe.layer_name), hidden * 3
    )
    with pytest.raises(RuntimeError, match="no MoE block registered as 'other'"):
        m3.tp_mega_moe_forward_op.__wrapped__(hidden, "other")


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


# -- the mono decode checker (ATOM_MONO_CHECK) ---------------------------------


@pytest.mark.parametrize("backend", ["mega", "standard"])
@pytest.mark.parametrize("rank", [0, 1])
def test_the_mono_checker_feeds_and_reduces_the_original_layer_once(
    mods, monkeypatch, world, backend, rank
):
    """The checker runs the original decoder layer on mono's (ar, res) and
    compares its reduced output. After a TP MegaMoE layer the input norm adds
    no all-reduce, so every rank is fed ``ar`` (zeros on a peer would be
    normed as they are); a TP MegaMoE block's output is reduced already, so it
    is not all-reduced again."""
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


# -- decode-size steps on aiter's decode MoE chain ------------------------------


def _small_moe(world, calls, tapped=False, pre_hooked=False):
    """A TP MegaMoE block paired with the next layer, its decode chain and
    its kernel replaced by stand-ins (x5 and x3)."""

    def forward(experts, hidden, logits, shared):
        calls.append(hidden.shape[0])
        return hidden * 3

    moe = _moe(world.real_moe, SimpleNamespace(forward=forward))
    layer = nn.Identity()
    if tapped:
        layer.register_forward_hook(lambda *args: None)
    moe.tp_small = {"router_weight": torch.ones(1)}
    nxt = nn.Identity()
    nxt.input_layernorm = _Norm()
    if pre_hooked:
        nxt.register_forward_pre_hook(lambda *args: None)
    moe.tp_small_layers = (layer, nxt)
    moe._tp_small_forward = lambda hidden: hidden * 5
    return moe


@pytest.mark.parametrize(
    "rows, small",
    [(1, False), (7, False), (8, True), (64, True), (128, True)]
    + [(129, False), (256, False), (448, False), (449, True), (512, True)]
    + [(513, False), (8192, False)],
)
def test_only_a_decode_size_step_runs_the_decode_chain(m3, world, rows, small):
    """8-128 and 449-512 rows: aiter's MoE chain, TP-partial, and no kernel
    launch; any other step: the MegaMoE kernel, all-reduced there."""
    calls = []
    moe = _small_moe(world, calls)
    hidden = torch.ones(rows, 4)
    out = moe.tp_mega_forward(hidden)
    assert moe.tp_small_rows(rows) is small
    torch.testing.assert_close(out, hidden * (5 if small else 3))
    assert calls == ([] if small else [rows])
    assert world.log == []


@pytest.mark.parametrize("why", ["tapped", "pre-hook", "tbo", "unpaired", "no chain"])
def test_a_decode_size_step_stays_on_the_kernel_where_partial_is_unsafe(
    m3, world, monkeypatch, why
):
    """A DSpark-tapped layer or a pre-hook on the next layer (either reads
    the output as all-reduced), a TBO
    micro-batch, a block no next layer was paired with, an aiter without the
    chain: MegaMoE as on every other step."""
    calls = []
    moe = _small_moe(world, calls, tapped=why == "tapped", pre_hooked=why == "pre-hook")
    if why == "tbo":
        monkeypatch.setattr(m3.ubatching, "tbo_active", lambda: True)
    if why == "unpaired":
        moe.tp_small_layers = None
    if why == "no chain":
        moe.tp_small = None
    hidden = torch.ones(64, 4)
    torch.testing.assert_close(moe.tp_mega_forward(hidden), hidden * 3)
    assert calls == [64]


@pytest.mark.parametrize("rows, small", [(64, True), (256, False)])
def test_the_next_input_norm_reduces_only_a_partial_step(m3, world, rows, small):
    """`tp_mega_next_norm` decides as `tp_mega_forward` did, from the row
    count alone: fused all-reduce + norm after the decode chain, the plain
    norm after the kernel."""
    moe = _small_moe(world, [])
    hidden, residual = torch.ones(rows, 8), torch.ones(rows, 8)
    out, res = moe.tp_mega_next_norm(hidden, residual)
    torch.testing.assert_close(out, hidden + residual)
    torch.testing.assert_close(res, hidden + residual)
    assert world.log == (["fused_allreduce_rmsnorm"] if small else [])


@pytest.mark.parametrize("fp8_qkv", [False, True])
@pytest.mark.parametrize("backend", ["mega", "standard"])
def test_the_model_pairs_tp_mega_blocks_with_a_bf16_input_norm(
    m3, monkeypatch, world, backend, fp8_qkv
):
    """Layers 1-3 are MoE. Under TP MegaMoE the blocks of 1 and 2 pair with
    layers 2 and 3 (whose input norm then asks the block per step); the last
    block has no next layer, and a quantizing input norm takes no pair."""
    world.backend["name"] = backend
    monkeypatch.setattr(
        m3, "_linear_consumes_per_token_fp8", lambda linear: fp8_qkv and linear == "qkv"
    )
    config = _config([False, True, True, True])
    layers = [_layer(m3, config, i) for i in range(4)]
    for layer in layers:
        layer.block_sparse_moe = layer.block_sparse_moe if layer.is_moe_layer else None
    model = SimpleNamespace(layers=layers, start_layer=0, end_layer=4)
    m3.MiniMaxM3Model._wire_tp_small_moe(model)
    paired = backend == "mega" and not fp8_qkv
    for i, layer in enumerate(layers):
        prev = layers[i - 1] if i else None
        expect = paired and i in (2, 3)
        assert (layer.prev_tp_small_block is not None) is expect
        if expect:
            assert layer.prev_tp_small_block[0] is prev.block_sparse_moe
            assert prev.block_sparse_moe.tp_small_layers == (prev, layer)


def test_a_paired_layer_runs_its_input_norm_through_the_block_op(
    m3, monkeypatch, world
):
    """The paired layer hands (hidden, residual) and the previous block's name
    to `tp_mega_next_norm_op` instead of the static reduced norm."""
    world.backend["name"] = "mega"
    layer = _layer(m3, _config([False, True, True]), 2)
    layer.prev_tp_small_block = (SimpleNamespace(layer_name="model.layers.1.moe"),)
    seen = []

    def op(hidden, residual, layer_name):
        seen.append(layer_name)
        return hidden + residual, hidden + residual

    monkeypatch.setattr(m3, "tp_mega_next_norm_op", op)
    x = torch.ones(5, 8)
    layer.forward(None, x, torch.zeros_like(x))
    assert seen == ["model.layers.1.moe"]
    assert world.log == ["fused_allreduce_rmsnorm"]  # the post-attention norm


def _refuse(hidden, valid=None):
    raise NotImplementedError("no tuned row")


@pytest.mark.parametrize("chain", ["serves", "declines", "refuses"])
def test_a_step_the_chain_does_not_serve_takes_the_standard_path(m3, world, chain):
    """Inside the window the output is TP-partial either way: the chain's, or
    the standard path's where aiter declines (None) or refuses the step."""
    moe = _moe(world.real_moe, None)
    moe._forward = lambda hidden: hidden * 7
    moe._tp_small_chain = {
        "serves": lambda hidden, valid=None: hidden * 5,
        "declines": lambda hidden, valid=None: None,
        "refuses": _refuse,
    }[chain]
    hidden = torch.ones(40, 4)
    out = moe._tp_small_forward(hidden)
    torch.testing.assert_close(out, hidden * (5 if chain == "serves" else 7))


@pytest.mark.parametrize("chain", ["serves", "declines", "refuses"])
def test_the_load_probe_keeps_the_chain_only_where_aiter_serves_it(
    m3, world, monkeypatch, chain
):
    """`post_load` runs the chain at the probe row counts; a decline or a
    refusal leaves the block on MegaMoE on every step. (An aiter router
    without ``num_valid_rows``: one probe per row count; the masked variant's
    probe has its own test.)"""
    monkeypatch.setattr(m3, "_route_takes_valid_rows", lambda: False)
    seen = []

    def serves(hidden, valid=None):
        seen.append(tuple(hidden.shape))
        return hidden

    moe = _small_moe(world, [])
    moe.tp_small = {"router_weight": torch.ones(2, 8)}
    moe.register_buffer("tp_small_router_weight", moe.tp_small["router_weight"])
    moe._tp_small_chain = {
        "serves": serves,
        "declines": lambda hidden, valid=None: None,
        "refuses": _refuse,
    }[chain]
    moe.post_load()
    if chain == "serves":
        probes = [rows for window in m3.TP_SMALL_WINDOWS.values() for rows in window]
        assert seen == [(rows, 8) for rows in probes]
        assert moe.tp_small_rows(64) and moe.tp_small_rows(512)
    else:
        assert moe.tp_small is None
        assert not moe.tp_small_rows(64)
        assert not hasattr(moe, "tp_small_router_weight")  # the buffers are freed


def test_the_load_probe_drops_only_the_window_aiter_does_not_serve(
    m3, world, monkeypatch
):
    """An aiter with the 8-128 row chain but not the 449-512 one (declined or
    refused there): the small window stays, 449-512 row steps run MegaMoE."""
    monkeypatch.setattr(m3, "_route_takes_valid_rows", lambda: False)
    for decline in (lambda hidden: None, _refuse):

        def chain(hidden, valid=None, decline=decline):
            return decline(hidden) if hidden.shape[0] > 128 else hidden

        moe = _small_moe(world, [])
        moe.tp_small = {"router_weight": torch.ones(2, 8)}
        moe._tp_small_chain = chain
        moe.post_load()
        assert moe.tp_small is not None
        assert moe.tp_small_windows == ((8, 128),)
        assert moe.tp_small_rows(64) and not moe.tp_small_rows(512)


def test_the_chain_is_off_by_its_switch(m3, world, monkeypatch):
    """ATOM_M3_TP_SMALL_MOE=0: no chain weights are built, so every step
    stays on MegaMoE."""
    monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", "0")
    moe = _moe(world.real_moe, None)
    moe.e_score_correction_bias = torch.zeros(2)
    assert moe._tp_small_weights(None, None) is None

    # ... and a weight-cache hit that restored another process's buffers
    # (no `process_weights_after_loading` there) drops them at `post_load`.
    moe = _small_moe(world, [])
    moe.tp_small = {"router_weight": torch.ones(2, 8)}
    moe.register_buffer("tp_small_router_weight", moe.tp_small["router_weight"])
    moe._tp_small_chain = lambda hidden, valid=None: hidden
    moe.post_load()
    assert moe.tp_small is None and not hasattr(moe, "tp_small_router_weight")


def test_an_unpaired_block_builds_no_chain_buffers(m3, world):
    """No next layer takes a TP-partial output (the last layer's block, a
    quantizing input norm): nothing is built for a chain no step would run."""
    moe = _moe(world.real_moe, None)
    moe.e_score_correction_bias = torch.zeros(2)
    assert moe.tp_small_layers is None
    assert moe._tp_small_weights(None, None) is None


@pytest.mark.parametrize("masks", [False, True])
def test_a_graph_buckets_pad_rows_reach_the_chain_as_zeros(
    m3, world, monkeypatch, masks
):
    """The step's real row count (`pass_scheduled_tokens_gpu`) is below the
    bucket's rows: an aiter router that takes it (``num_valid_rows``) gets the
    rows as they are plus the count; otherwise the chain sees zeros past it."""
    from atom.utils import forward_context

    monkeypatch.setattr(
        forward_context, "pass_scheduled_tokens_gpu", lambda rows: torch.tensor(5)
    )
    monkeypatch.setattr(m3, "_route_takes_valid_rows", lambda: masks)
    seen = []
    moe = _moe(world.real_moe, None)
    moe._tp_small_chain = (
        lambda hidden, valid=None: seen.append((hidden, valid)) or hidden
    )
    hidden = torch.full((8, 4), 3.0)
    out = moe._tp_small_forward(hidden)
    torch.testing.assert_close(out[:5], hidden[:5])
    if masks:
        assert seen[0][0] is hidden and int(seen[0][1]) == 5
    else:
        assert out[5:].abs().sum() == 0 and seen[0][1] is None
        assert seen[0][0] is out
    torch.testing.assert_close(hidden, torch.full((8, 4), 3.0))  # input untouched


def test_the_standard_path_fallback_sees_zero_pad_rows(m3, world, monkeypatch):
    """With the count passed to aiter, a step aiter declines still reaches the
    standard path with its pad rows zeroed."""
    from atom.utils import forward_context

    monkeypatch.setattr(
        forward_context, "pass_scheduled_tokens_gpu", lambda rows: torch.tensor(5)
    )
    monkeypatch.setattr(m3, "_route_takes_valid_rows", lambda: True)
    moe = _moe(world.real_moe, None)
    moe._tp_small_chain = lambda hidden, valid=None: None
    moe._forward = lambda hidden: hidden * 7
    out = moe._tp_small_forward(torch.full((8, 4), 3.0))
    torch.testing.assert_close(out[:5], torch.full((5, 4), 21.0))
    assert out[5:].abs().sum() == 0


def test_the_load_probe_builds_the_masked_router_too(m3, world, monkeypatch):
    """Where aiter masks pad rows itself, `post_load` also runs every probe row
    count with a row-count tensor, so graph capture builds nothing new."""
    monkeypatch.setattr(m3, "_route_takes_valid_rows", lambda: True)
    seen = []

    def serves(hidden, valid=None):
        seen.append((hidden.shape[0], None if valid is None else int(valid)))
        return hidden

    moe = _small_moe(world, [])
    moe.tp_small = {"router_weight": torch.ones(2, 8)}
    moe._tp_small_chain = serves
    moe.post_load()
    probes = [rows for window in m3.TP_SMALL_WINDOWS.values() for rows in window]
    assert seen == [(rows, v) for rows in probes for v in (None, rows)]
