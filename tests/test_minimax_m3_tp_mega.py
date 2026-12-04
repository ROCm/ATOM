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
