# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kimi-K3 prefill token graphs: when the model records them, when the dense
MLA split is taken, and that a padded bucket's MLA and KDA splits, which run
every row of the bucket, make the kernel calls the eager forward makes and give
its rows, KV cache and state, whatever the pad rows hold. Kernels are replaced
by references."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import sys
from itertools import pairwise
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch._dynamo  # before Triton may be faked below
from aiter_stub import atom_without_aiter
from torch import nn

# Imported for real, so every module the stand-ins load below, the Kimi model's
# included, reads the forward context a test sets.
from atom.utils import forward_context

# Without AITER (the CPU runner) attention_mla's AITER and Triton imports are
# stand-ins; the kernels these tests reach are references here.
with atom_without_aiter() as _load:
    mla = _load("atom.model_ops.attention_mla")
    base = _load("atom.model_ops.base_attention")

HEADS, NOPE, ROPE, V_DIM, LORA = 2, 8, 4, 8, 6


def _mla_impl(cls=None, **over):
    """An `MLAAttention` (``cls``, default this module's) with the fields the
    split's predicates read."""
    impl = object.__new__(cls or mla.MLAAttention)
    fields = {
        "split_prefill_recording": True,
        "is_sparse_mla": False,
        "o_proj": nn.Identity(),
    }
    impl.__dict__.update({**fields, **over})
    return impl


@pytest.fixture
def step(monkeypatch):
    """The forward context a test runs under; no PCP."""
    ctx = SimpleNamespace(
        context=None, tr_graph=None, in_hipgraph=False, main_stream=None
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)
    monkeypatch.setattr(mla, "pcp_is_enabled", lambda: False)
    return ctx


@contextlib.contextmanager
def _einops():
    """The Kimi model and builder import einops, which the CPU runner does not
    have; only the KDA layer's reshapes are called here (`_rearrange`)."""
    if importlib.util.find_spec("einops") is not None:
        yield
        return
    einops = ModuleType("einops")
    einops.__getattr__ = lambda name: MagicMock(name=f"einops.{name}")
    sys.modules["einops"] = einops
    try:
        yield
    finally:
        sys.modules.pop("einops", None)


def _kimi_model():
    """`atom.models.kimi_k3.model`, against AITER stand-ins on the CPU runner."""
    with _einops(), atom_without_aiter() as load:
        return load("atom.models.kimi_k3.model")


def test_kimi_records_prefill_token_graphs_without_dp_while_its_layers_split(
    monkeypatch,
):
    with _einops(), atom_without_aiter() as load:
        kimi = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
        # The builder's attention_mla: without AITER, a stand-in import of its
        # own, not this module's `mla`.
        attn = load(kimi.MLAAttention.__module__)
    monkeypatch.setattr(attn, "pcp_is_enabled", lambda: False)
    target_layers = 4

    def supports(dp, *layers, pcp=1, dcp=1, kv="fp8", index="fp4"):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=dp),
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            kv_cache_dtype=kv,
            index_cache_dtype=index,
            hf_config=SimpleNamespace(num_hidden_layers=target_layers),
            compilation_config=SimpleNamespace(
                static_forward_context={f"l{i}": m for i, m in enumerate(layers)}
            ),
        )
        builder = SimpleNamespace(model_runner=SimpleNamespace(config=config))
        return kimi._KimiMLAGDNCommon.supports_token_graph.fget(builder)

    def mla_layer(layer_num=0, **over):
        impl = _mla_impl(kimi.MLAAttention, layer_num=layer_num, **over)
        return SimpleNamespace(impl=impl)

    kda_layer = SimpleNamespace()
    assert supports(1, mla_layer(), kda_layer)
    assert not supports(2, mla_layer(), kda_layer)
    assert not supports(8, mla_layer(), kda_layer)
    # Kimi-K3.1: every MLA layer is sparse, and opts in while its query is
    # unscaled; a sparse layer runs its attention on the live rows.
    sparse = mla_layer(is_sparse_mla=True)
    assert supports(1, sparse, kda_layer)
    assert supports(1, mla_layer(), sparse)
    # Under DCP with any cache dtypes: the recipe's BF16 KV + FP8 index cache too.
    assert supports(1, sparse, kda_layer, dcp=8, kv="bf16", index="fp8")
    assert not supports(1, sparse, mla_layer(split_prefill_recording=False))
    # GLM-5.3-Flash shares this builder and opts no layer in: its MLA layers
    # are all sparse and never set `split_prefill_recording`; its linear
    # attention and its MTP layer (numbered past the target's) beside them.
    glm_mla = mla_layer(split_prefill_recording=False, is_sparse_mla=True)
    glm_mtp = mla_layer(
        target_layers, split_prefill_recording=False, is_sparse_mla=True
    )
    assert not supports(1, glm_mla, kda_layer, glm_mtp)
    # A target layer the model did not opt in counts too.
    assert not supports(1, mla_layer(), mla_layer(split_prefill_recording=False))
    # A drafter's layer, numbered past the target's, does not: the recording
    # does not run it.
    drafter = mla_layer(
        target_layers, split_prefill_recording=False, o_proj=nn.Linear(2, 2)
    )
    assert supports(1, mla_layer(), drafter)
    # Nothing opted in, nothing recorded: a drafter alone, or no MLA layer.
    assert not supports(1, drafter, kda_layer)
    assert not supports(1, kda_layer)
    # No layer records under PCP, which the builder alone refuses.
    assert not supports(1, mla_layer(), kda_layer, pcp=2)
    monkeypatch.setattr(attn, "use_triton_gemm", lambda: True)
    assert not supports(1, mla_layer(), kda_layer)
    # A sparse layer takes no split, so the dense split's limits leave it be.
    assert supports(1, sparse, kda_layer)
    assert not supports(1, sparse, kda_layer, pcp=2)


@pytest.mark.parametrize("sparse", [True, False])
def test_a_sparse_kimi_records_its_own_prefill_buckets(sparse):
    with _einops(), atom_without_aiter() as load:
        kimi = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
    sizes = kimi._KimiMLAGDNCommon.prefill_token_graph_sizes.fget(
        SimpleNamespace(is_sparse=sparse)
    )
    # Kimi-K3.1: 256, 512, then every 256 from 1024 to 1536.
    expected = (256, 512, 1024, 1280, 1536)
    assert sizes == (expected if sparse else None)


def _replay(step, scheduled, prefill=True, token_graph=True, running=5):
    """A live prefill step of ``scheduled`` rows; ``token_graph``: one padded
    to a recorded bucket of ``running`` rows. Its metadata's KV slots are the
    bucket's."""
    step.context = SimpleNamespace(
        is_prefill=prefill,
        is_dummy_run=False,
        scheduled_tokens=scheduled,
        running_tokens=running,
        forward_mode=(
            None
            if token_graph is None
            else SimpleNamespace(prefill_token_graph=token_graph)
        ),
    )
    step.attn_metadata = SimpleNamespace(slot_mapping=torch.tensor([4, 9, 7, -1, -1]))
    return step.attn_metadata


def test_a_padded_replay_attends_a_sparse_layers_live_rows(monkeypatch, step):
    # The region a sparse layer's prefill recording breaks at.
    assert base._attention_live_region.__wrapped__ is base._attention_live_rows
    metadata = _replay(step, 3)
    calls = []

    def attention(q, q_scale, k, v, positions, layer_name, use_mla, qkv):
        calls.append((q, q_scale, k, v, positions, metadata.slot_mapping.tolist()))
        return q * 2

    monkeypatch.setattr(base, "_attention", attention)
    q, k, v = (torch.arange(10.0).view(5, 2) + i for i in range(3))
    out = base._attention_live_rows(q, None, k, v, torch.arange(5), "l", True, None)
    ((q_, scale, k_, v_, positions, slots),) = calls
    assert torch.equal(q_, q[:3]) and torch.equal(k_, k[:3]) and torch.equal(v_, v[:3])
    assert scale is None and positions.tolist() == [0, 1, 2] and slots == [4, 9, 7]
    # The bucket's slots are back for later readers; the pad rows come back zero.
    assert metadata.slot_mapping.tolist() == [4, 9, 7, -1, -1]
    assert out.shape == q.shape
    assert torch.equal(out[:3], q[:3] * 2) and not out[3:].any()
    # The metadata is restored when the attention raises too.
    monkeypatch.setattr(base, "_attention", MagicMock(side_effect=RuntimeError))
    with pytest.raises(RuntimeError):
        base._attention_live_rows(q, None, k, v, None, "l", True, None)
    assert metadata.slot_mapping.shape == (5,)
    # Its query is cut by rows, so a scaled one is refused.
    with pytest.raises(AssertionError, match="unscaled"):
        base._attention_live_rows(q, torch.ones(5, 1), k, v, None, "l", True, None)


@pytest.mark.parametrize(
    "scheduled, prefill, token_graph",
    [
        (5, True, True),  # a bucket the step fills
        (3, False, True),  # a decode
        (3, True, False),  # an eager prefill under a whole capture
        (3, True, None),  # a recording's capture step: no forward mode
    ],
)
def test_any_other_step_attends_every_row(
    monkeypatch, step, scheduled, prefill, token_graph
):
    metadata = _replay(step, scheduled, prefill, token_graph)
    slots = metadata.slot_mapping
    monkeypatch.setattr(base, "_attention", lambda *args: args)
    args = (*(torch.zeros(5, 2) for _ in range(5)), "l", True, None)
    assert base._attention_live_rows(*args) == args
    assert metadata.slot_mapping is slots


def _indexer_args():
    """`sparse_attn_indexer`'s arguments for a bucket of 5 rows, its index
    cache 2 blocks of 4 keys."""
    rows, empty = torch.arange(5.0)[:, None], torch.empty(0)
    return {
        "hidden_states": rows.expand(5, 8),
        "k_cache_prefix": "l.k_cache",
        "kv_cache": torch.zeros(8, 3),
        "q_input": rows[..., None].expand(5, 2, 4),
        "k": rows.expand(5, 4),
        "weights": rows.expand(5, 2),
        "quant_block_size": 128,
        "scale_fmt": None,
        "topk_tokens": 4,
        "head_dim": 4,
        "max_model_len": 64,
        "total_seq_lens": 64,
        "sparse_kv_indices_buffer": empty,
        "dcp_sparse_kv_indptr_buffer": empty,
        "dcp_owned_counts_buffer": empty,
        "k_norm_weight": empty,
        "k_norm_bias": empty,
        "k_norm_eps": 1e-6,
        "positions": torch.arange(5),
        "cos_cache": empty,
        "sin_cache": empty,
        "weights_scale": 1.0,
        "is_neox_style": False,
        "use_qk_rope_cache_fusion": False,
        "stable_topk": False,
    }


@pytest.mark.parametrize(
    "token_graph, scheduled, running, rows",
    [
        (True, 3, 5, 3),  # a padded replay: the bucket's 5 rows cut to 3
        (False, 5, 5, 5),  # an eager prefill
        (True, 3, 8, 5),  # rows that are not the bucket's: another forward's
    ],
)
def test_the_indexer_writes_a_padded_replays_live_rows(
    monkeypatch, step, token_graph, scheduled, running, rows
):
    with atom_without_aiter() as load:
        ix = load("atom.model_ops.indexer.indexer_forward")
    # A dense prefill (keys within the top-k): the cache write, no selection.
    metadata = _replay(step, scheduled, token_graph=token_graph, running=running)
    metadata.run_sparse = False
    owner = SimpleNamespace(_indexer_fp4=False, use_nope_cache_fusion=True)
    config = SimpleNamespace(
        kv_cache_block_size=4,
        dcp_config=SimpleNamespace(interleave_size=1),
        compilation_config=SimpleNamespace(static_forward_context={"l": owner}),
    )
    monkeypatch.setattr(ix, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(ix, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(ix, "pcp_is_enabled", lambda: False)
    writes = []

    def write(q, k, weights, cache, slots, *norm):
        writes.append((q[:, 0, 0].tolist(), k[:, 0].tolist(), slots.tolist()))
        assert weights.shape[0] == q.shape[0]
        return q, weights

    monkeypatch.setattr(ix, "indexer_nope_quant_and_cache", write)
    step.tr_graph = "replay" if token_graph else None
    ix.sparse_attn_indexer(**_indexer_args())
    live = [float(i) for i in range(rows)]
    assert writes == [(live, live, [4, 9, 7, -1, -1][:rows])]
    # Later readers keep the bucket's slots.
    assert metadata.slot_mapping.tolist() == [4, 9, 7, -1, -1]


@pytest.mark.parametrize(
    "prefill, dummy, token_graph, scheduled, running, rows, live",
    [
        (True, False, True, 3, 5, 5, 3),  # a padded replay: the bucket cut to 3
        (True, False, True, 5, 5, 5, None),  # a bucket the step fills
        (True, False, True, 3, 8, 5, None),  # another forward's rows (a drafter's)
        (True, True, True, 3, 5, 5, None),  # a dummy run
        (False, False, True, 3, 5, 5, None),  # a decode
        (True, False, False, 3, 5, 5, None),  # a prefill not padded to a bucket
        (True, False, None, 3, 5, 5, None),  # no forward mode (a capture step)
        (True, False, True, 0, 5, 5, None),  # none scheduled: `scheduled_rows`
    ],
)
def test_one_test_decides_a_regions_live_rows(
    step, prefill, dummy, token_graph, scheduled, running, rows, live
):
    # `sparse_attn_indexer` and `_attention_live_rows` both ask it.
    from atom.utils.region_graph import live_prefill_rows

    step.context = SimpleNamespace(
        is_prefill=prefill,
        is_dummy_run=dummy,
        scheduled_tokens=scheduled,
        running_tokens=running,
        forward_mode=(
            None
            if token_graph is None
            else SimpleNamespace(prefill_token_graph=token_graph)
        ),
    )
    assert live_prefill_rows(rows) == live


def test_an_eager_indexer_call_runs_the_body_directly(monkeypatch, step):
    """An eager call runs `_sparse_attn_indexer_body` straight from the op:
    no region wrapper and no re-entry into the op."""
    import sys

    with atom_without_aiter() as load:
        ix = load("atom.model_ops.indexer.indexer_forward")
    metadata = _replay(step, 5, token_graph=False)
    metadata.run_sparse = False
    owner = SimpleNamespace(_indexer_fp4=False, use_nope_cache_fusion=True)
    config = SimpleNamespace(
        kv_cache_block_size=4,
        dcp_config=SimpleNamespace(interleave_size=1),
        compilation_config=SimpleNamespace(static_forward_context={"l": owner}),
    )
    monkeypatch.setattr(ix, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(ix, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(ix, "pcp_is_enabled", lambda: False)
    callers = []

    def write(q, k, weights, cache, slots, *norm):
        callers.append(
            (sys._getframe(1).f_code.co_name, sys._getframe(2).f_code.co_name)
        )
        return q, weights

    monkeypatch.setattr(ix, "indexer_nope_quant_and_cache", write)
    step.tr_graph = None
    ix.sparse_attn_indexer(**_indexer_args())
    assert callers == [("_sparse_attn_indexer_body", "sparse_attn_indexer")]


@pytest.mark.parametrize(
    "prefill, recorder, broken",
    [
        (True, True, True),  # a prefill recording
        (False, True, False),  # a decode recording (TR_HYBRID) keeps it inline
        (True, False, False),  # no recorder: the body runs inline
    ],
)
def test_the_indexer_breaks_a_prefill_recording_alone(
    monkeypatch, step, prefill, recorder, broken
):
    with atom_without_aiter() as load:
        ix = load("atom.model_ops.indexer.indexer_forward")
    breaks = []
    fake = SimpleNamespace(eager=lambda fn, *a: breaks.append(fn.__name__))
    local = ix.eager_region.__globals__["_local"]
    monkeypatch.setattr(local, "recorder", fake if recorder else None, raising=False)
    monkeypatch.setattr(ix, "get_dcp_world_size", lambda: 1)
    # The recording's dummy step: run inline, the indexer returns at once.
    step.tr_graph = "record"
    step.context = SimpleNamespace(
        is_prefill=prefill,
        is_dummy_run=True,
        scheduled_tokens=5,
        running_tokens=5,
        forward_mode=None,
    )
    step.attn_metadata = SimpleNamespace(slot_mapping=None)
    assert ix.sparse_attn_indexer(**_indexer_args()) is None
    # The region runs the body, which has no way back into the break, and the
    # op's schema carries no flag for it.
    assert breaks == (["_sparse_attn_indexer_body"] if broken else [])
    assert "breaks" not in inspect.signature(ix.sparse_attn_indexer).parameters


def test_the_capture_step_is_a_request_less_dummy_prefill_of_the_bucket():
    with _einops(), atom_without_aiter() as load:
        kimi = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
    positions = torch.full((16,), 7)
    runner = SimpleNamespace(
        config=SimpleNamespace(max_num_batched_tokens=8),
        forward_vars={"positions": SimpleNamespace(gpu=positions)},
    )
    build = kimi.KimiAiterMLAGDNMetadataBuilder.build_for_token_graph_capture
    builder = SimpleNamespace(model_runner=runner)

    attn_metadata, context = build(builder, 8)
    assert context.is_prefill and context.is_dummy_run
    assert (context.scheduled_bs, context.scheduled_tokens) == (1, 8)
    assert (context.running_bs, context.running_tokens) == (1, 8)
    assert attn_metadata.max_seqlen_q == attn_metadata.max_seqlen_k == 8
    # The runner's own positions, zeroed over the bucket and left alone past it.
    assert context.positions.data_ptr() == positions.data_ptr()
    assert torch.count_nonzero(positions[:8]) == 0
    assert bool((positions[8:] == 7).all())
    for tokens in (0, 9):
        message = f"bucket {tokens} is outside \\(0, max_num_batched_tokens=8]"
        with pytest.raises(ValueError, match=message):
            build(builder, tokens)


@pytest.mark.parametrize(
    "use_mla, tr_graph, in_hipgraph, taken",
    [
        (True, "record", True, "split"),
        # A sparse layer, which takes no split: the live-row region.
        ("sparse", "record", True, "live"),
        ("sparse", None, True, "live"),  # the warmup forward before it
        ("sparse", "record", False, "region"),  # a decode recording
        (False, "record", True, "region"),
        (True, "record", False, "region"),  # a decode recording
        (False, None, True, "region"),  # a whole-forward capture
        # Nothing records: an eager prefill, and a drafter's eager step under
        # a replay, which has no recorder for the region to break.
        (True, "replay", False, "call"),
        (True, None, False, "call"),
        (False, None, False, "call"),
    ],
)
def test_the_attention_op_takes_the_split_its_impl_asks_for(
    monkeypatch, step, use_mla, tr_graph, in_hipgraph, taken
):
    step.tr_graph, step.in_hipgraph = tr_graph, in_hipgraph
    # A decode recording is the one that does not split.
    prefill = (tr_graph, in_hipgraph) != ("record", False)
    step.context = SimpleNamespace(is_prefill=prefill, is_dummy_run=prefill)
    monkeypatch.setattr(
        mla.MLAAttention, "forward_prefill_split", lambda self, *a: ("split", a)
    )
    impl = _mla_impl(is_sparse_mla=use_mla == "sparse")
    use_mla = bool(use_mla)
    layers = {"layer": SimpleNamespace(impl=impl)}
    compilation = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(
        base,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )
    monkeypatch.setattr(base, "_attention_region", lambda *args: ("region", args))
    monkeypatch.setattr(base, "_attention_live_region", lambda *args: ("live", args))
    monkeypatch.setattr(base, "_attention", lambda *args: ("call", args))
    q, k, v, positions = (torch.zeros(4, 2) for _ in range(4))
    q_scale = torch.ones(4, 1)  # q_b_proj's ptpc FP8 output scale
    kind, args = base.unified_attention_with_output_base(
        q, q_scale, k, v, positions, "layer", use_mla, None
    )
    assert kind == taken
    expected = (q, q_scale, k, v, positions, "layer")
    if taken != "split":
        expected += (use_mla, None)
    assert len(args) == len(expected)
    assert all(a is e for a, e in zip(args, expected))


# (tr_graph, in_hipgraph, prefill, dummy, split): a forward, and whether a
# layer that records a prefill split takes it there.
_FORWARDS = [
    ("record", True, True, True, True),  # the recording
    (None, True, True, True, True),  # the warmup forward before it
    ("replay", False, True, False, False),  # a replayed step
    (None, False, True, False, False),  # an eager prefill
    (None, False, True, True, False),  # a dummy prefill outside capture
    ("record", True, False, True, False),  # a decode recording
    (None, True, False, False, False),  # decode graph capture
]


@pytest.mark.parametrize("tr_graph, in_hipgraph, prefill, dummy, split", _FORWARDS)
def test_the_split_runs_on_a_prefill_token_graph_capture_alone(
    step, tr_graph, in_hipgraph, prefill, dummy, split
):
    step.tr_graph, step.in_hipgraph = tr_graph, in_hipgraph
    step.context = SimpleNamespace(is_prefill=prefill, is_dummy_run=dummy)
    assert _mla_impl().records_prefill_split() is split


@pytest.mark.parametrize("tr_graph, in_hipgraph, prefill, dummy, split", _FORWARDS)
def test_a_kda_layer_splits_on_the_forwards_an_mla_layer_does(
    monkeypatch, step, tr_graph, in_hipgraph, prefill, dummy, split
):
    """Its warmup forward included, so the projections first run at the
    bucket's shape outside the capture. Any other forward a graph records
    runs the mixer as one region; one that none records calls it."""
    model = _kimi_model()
    layer = SimpleNamespace(_forward_prefill_split=lambda *args: ("split", args))
    compilation = SimpleNamespace(static_forward_context={"kda": layer})
    monkeypatch.setattr(
        model,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )
    monkeypatch.setattr(model, "_kda", lambda *args: ("call", args[:2]))
    monkeypatch.setattr(model, "_kda_mixer", lambda *args: ("region", args[:2]))
    step.tr_graph, step.in_hipgraph = tr_graph, in_hipgraph
    step.context = SimpleNamespace(is_prefill=prefill, is_dummy_run=dummy)
    eager = tr_graph != "record" and not in_hipgraph
    taken = "split" if split else "call" if eager else "region"
    # in_proj's per-token FP8 input scale, from the fused input norm.
    hidden, scale = torch.zeros(2, 4), torch.ones(2, 1)
    kind, args = model.kda_attention_with_output(hidden, scale, "kda")
    assert kind == taken
    assert args[0] is hidden and args[1] is scale


def test_kimi_records_its_prefill_buckets_apart_from_its_decode_ones(monkeypatch):
    """Under TR_HYBRID a decode bucket is recorded first, at the shapes a
    prefill bucket of its rows has. Shared, the prefill pass would count that
    recording, and a padded prefill would replay a decode forward, whose
    whole-mixer KDA region returns the step's rows rather than the bucket's
    (`token_graph(per_phase=True)`)."""
    model = _kimi_model()
    per_phase = []

    def run(owner, forward, args, kwargs, phased=False):
        per_phase.append(phased)

    monkeypatch.setitem(model.token_graph.__globals__, "_run_token_graph", run)
    rows = torch.zeros(4, dtype=torch.long)
    object.__new__(model.KimiLinearModel)(rows, rows)
    assert per_phase == [True]


@pytest.mark.parametrize(
    "over",
    [
        {"split_prefill_recording": False},  # the model did not opt in
        {"is_sparse_mla": True},  # prefill is the MLA kernel over the cache
        {"o_proj": nn.Linear(2, 2)},  # the impl projects its own output
    ],
)
def test_the_split_needs_the_opt_in_and_a_dense_layer_without_o_proj(step, over):
    step.tr_graph = "record"
    step.context = SimpleNamespace(is_prefill=True, is_dummy_run=True)
    assert _mla_impl().records_prefill_split()
    assert not _mla_impl(**over).records_prefill_split()


def test_the_split_is_off_under_triton_gemm(step, monkeypatch):
    # The eager prefill then takes the fused GEMM + split + cat for kv_b_proj.
    step.tr_graph = "record"
    step.context = SimpleNamespace(is_prefill=True, is_dummy_run=True)
    monkeypatch.setattr(mla, "use_triton_gemm", lambda: True)
    assert not _mla_impl().records_prefill_split()


# ---- the split against forward_impl, with reference kernels ----------------


def _varlen(*, q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, causal, **kw):
    """Varlen attention, bottom-right causal, LSE ``[heads, tokens]``. A
    request without keys gets zeros and an LSE of -inf; a row past every
    request is left as the kernel found it, NaN here."""
    out = q.new_full((q.shape[0], q.shape[1], v.shape[-1]), float("nan"))
    lse = torch.full((q.shape[1], q.shape[0]), float("nan"))
    cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for (q0, q1), (k0, k1) in zip(pairwise(cu_q), pairwise(cu_k)):
        out[q0:q1], lse[:, q0:q1] = 0, float("-inf")
        if q1 == q0 or k1 == k0:
            continue
        s = torch.einsum("qhd,khd->hqk", q[q0:q1], k[k0:k1]) * softmax_scale
        if causal:
            # Query i of the last q1 - q0 positions sees keys up to its own.
            shift = (k1 - k0) - (q1 - q0)
            late = torch.arange(k1 - k0)[None] > torch.arange(q1 - q0)[:, None] + shift
            s = s.masked_fill(late, float("-inf"))
        lse[:, q0:q1] = torch.logsumexp(s, -1)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v[k0:k1])
    return (out, lse) if kw.get("return_lse") else out


def _merge(*, output, prefix_output, prefix_lse, suffix_output, suffix_lse, **kw):
    p, s = prefix_lse.T.unsqueeze(-1), suffix_lse.T.unsqueeze(-1)
    top = torch.maximum(p, s)
    wp, ws = (p - top).exp(), (s - top).exp()
    output.copy_((prefix_output * wp + suffix_output * ws) / (wp + ws))
    if kw.get("output_lse") is not None:
        kw["output_lse"].copy_((top + (wp + ws).log()).squeeze(-1).T)


def _cache_write(k_nope, k_rope, kv_cache, slot_mapping, **_):
    """Skips slot -1, as the kernels do: a pad row, or a token another rank
    holds."""
    rows = slot_mapping >= 0
    kv_cache[slot_mapping[rows].long(), 0] = torch.cat((k_nope, k_rope), dim=-1)[rows]


@pytest.fixture
def kernels(monkeypatch):
    # The chunked path imports merge_attn_states from its module at call time.
    merge = SimpleNamespace(merge_attn_states=_merge)
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.attentions.triton_merge_attn_states", merge
    )
    monkeypatch.setattr(mla, "flash_attn_varlen_func", _varlen)
    monkeypatch.setattr(mla, "concat_and_cache_mla", _cache_write)
    monkeypatch.setattr(mla, "use_triton_gemm", lambda: False)
    monkeypatch.setattr(mla, "pcp_is_enabled", lambda: False)


def _bind(impl, *names):
    for name in names:
        setattr(impl, name, MethodType(getattr(mla.MLAAttention, name), impl))
    return impl


def _rope(positions, q_pe, k_pe):
    """RoPE as the layer applies it: in place on Q's and K's RoPE columns, by
    position."""
    turn = positions.to(q_pe.dtype) * 0.25
    q_pe.add_(turn.view(-1, *[1] * (q_pe.dim() - 1)))
    k_pe.add_(turn.view(-1, *[1] * (k_pe.dim() - 1)))


def _scaled(weight):
    """A linear layer that applies its per-token input scale, as a ptpc FP8
    GEMM does."""
    return lambda x, x_scale=None: nn.functional.linear(
        x if x_scale is None else x * x_scale, weight
    )


def _dense_impl(prefix_k, prefix_v):
    torch.manual_seed(1)
    weight = torch.randn(HEADS * (NOPE + V_DIM), LORA)

    def gather(cache, indptr, indices, cu_seqlens_k, k_out, v_out, *a, **kw):
        k_out.copy_(prefix_k[: k_out.shape[0]])
        v_out.copy_(prefix_v[: v_out.shape[0]])

    impl = SimpleNamespace(
        num_heads=HEADS,
        num_kv_heads=1,
        qk_nope_head_dim=NOPE,
        qk_rope_head_dim=ROPE,
        qk_head_dim=NOPE + ROPE,
        v_head_dim=V_DIM,
        kv_lora_rank=LORA,
        scale=(NOPE + ROPE) ** -0.5,
        dtype=torch.float32,
        layer_num=0,
        qrep_enabled=False,
        q_proj=_scaled(torch.eye(HEADS * (NOPE + ROPE))),
        rotary_emb=_rope,
        kv_b_proj=lambda x: nn.functional.linear(x, weight),
        o_proj=nn.Identity(),
        _k_scale=None,
        kv_cache_dtype="auto",
        kv_shuffled=False,
        use_seg_mla=False,
        is_sparse_mla=False,
        rope_is_zero_pad=False,
        use_flydsl_fp8_prefill_attn=False,
        _flydsl_fp8_mha_ok=None,
        kv_format=None,
        _prefill_k_cat_arch=False,
        split_prefill_recording=True,
        _gather_cached_kv_b_proj=gather,
    )
    return _bind(
        impl,
        "forward_impl",
        "forward_prefill_split",
        "_prefill_attend",
        "_prefill_q",
        "_write_kv",
        "_new_token_kv",
        "_quantize_new_tokens",
        "_chunked_prefill_attention",
        "_forward_prefill_cached_chunked",
        "_forward_prefill_cached_single_pass",
        "_forward_prefill_mha",
        "_check_flydsl_fp8_mha",
        "_prepare_prefill_k",
        "_drop_rope_pad",
        "_flash_attn_prefill",
    )


def _metadata(path, bucket=5):
    """Prompts of 3 and 2 new tokens behind 4 and 1 cached ones, over
    ``bucket`` rows as the base builder lays out a padded step: KV slot -1
    past the 5 scheduled rows, and a padding request of no rows. A chunk's own
    `cu_seqlens_k` is unpadded (`_chunked_prefill_attention`)."""
    padding = int(bucket > 5)

    def cu(*offsets):
        return torch.tensor([*offsets, *offsets[-1:] * padding], dtype=torch.int32)

    cu_new, cu_full = cu(0, 3, 5), cu(0, 7, 10)
    cu_cached = torch.tensor([0, 4, 5], dtype=torch.int32)
    slots = torch.full((bucket,), -1)
    slots[:5] = torch.tensor([20, 21, 22, 30, 31])
    has_cached = path != "new_only"
    chunks = SimpleNamespace(
        num_chunks=1,
        is_dcp=False,
        k_workspace=torch.empty(5, HEADS, NOPE + ROPE),
        v_workspace=torch.empty(5, HEADS, V_DIM),
        total_tokens=[5],
        kv_indptr=[cu_cached],
        kv_indices=[None],
        cu_seqlens_k=[cu_cached],
        max_seqlen_k=[4],
        shuffle_kv_block_indptr=None,
        shuffle_kv_block_indices=None,
    )
    return SimpleNamespace(
        has_cached=has_cached,
        mla_chunk_meta=chunks if path == "chunked" else None,
        run_sparse=False,
        slot_mapping=slots,
        cu_seqlens_q=cu_new,
        cu_seqlens_k=cu_full if has_cached else cu_new,
        max_seqlen_q=3,
        max_seqlen_k=7 if has_cached else 3,
        min_seqlen_q=2,
        dropout_p=0.0,
        total_kv=10,
        kv_indptr=cu_full,
        kv_indices=None,
    )


def _run(monkeypatch, impl, metadata, rows, *, bucket=None, dummy=False, live=None):
    """A step of ``rows`` real tokens run at ``bucket`` rows (default: no
    padding), ``live`` its row count on the device; returns its KV cache."""
    kv_cache = torch.zeros(40, 1, LORA + ROPE)
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            is_prefill=True,
            is_dummy_run=dummy,
            scheduled_tokens=rows,
            running_tokens=bucket or rows,
            scheduled_tokens_gpu=live,
        ),
        attn_metadata=metadata,
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=kv_cache)},
        tr_graph=None,
        in_hipgraph=False,
        main_stream=None,
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)
    layers = {"layer": SimpleNamespace(impl=impl)}
    compilation = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(
        mla,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )
    return kv_cache


def _split_inputs(bucket):
    """``(q, q_scale, k_nope, k_rope, positions, layer_name)`` of a bucket."""
    return (
        torch.randn(bucket, HEADS * (NOPE + ROPE)),
        None,
        torch.randn(bucket, LORA),
        torch.randn(bucket, 1, ROPE),
        torch.arange(bucket),
        "layer",
    )


@pytest.mark.parametrize("path", ["new_only", "chunked", "single_pass"])
@pytest.mark.parametrize("bucket", [5, 8])
def test_a_padded_split_attends_the_bucket_and_gives_forward_impls_rows(
    monkeypatch, kernels, path, bucket
):
    rows = 5
    torch.manual_seed(2)
    q, _, k_nope, k_rope, positions, _ = _split_inputs(bucket)
    q_scale = torch.rand(bucket, 1) + 0.5  # q_b_proj's ptpc FP8 output scale
    prefix_k = torch.randn(10, HEADS, NOPE + ROPE)
    prefix_v = torch.randn(10, HEADS, V_DIM)

    impl = _dense_impl(prefix_k, prefix_v)
    eager_cache = _run(monkeypatch, impl, _metadata(path), rows)
    # RoPE writes K's RoPE columns in place: each forward gets its own copy.
    eager = impl.forward_impl(
        q[:rows], k_nope[:rows], k_rope[:rows].clone(), positions[:rows], q_scale[:rows]
    )

    impl = _dense_impl(prefix_k, prefix_v)
    split_cache = _run(monkeypatch, impl, _metadata(path, bucket), rows, bucket=bucket)
    attended = []

    def varlen(**kw):
        attended.append(kw["q"].shape[0])
        return _varlen(**kw)

    monkeypatch.setattr(mla, "flash_attn_varlen_func", varlen)
    # Whatever the pad rows hold reaches no real row.
    q[rows:], k_nope[rows:], k_rope[rows:] = (float("nan"),) * 3
    split = impl.forward_prefill_split(
        q, q_scale, k_nope, k_rope.clone(), positions, "layer"
    )

    assert split.shape == (bucket, HEADS * V_DIM)
    assert eager.abs().sum() > 0
    torch.testing.assert_close(split[:rows], eager, rtol=1e-5, atol=1e-5)
    # Every attention ran the whole bucket; the KV write skipped its pad rows.
    assert attended and set(attended) == {bucket}
    torch.testing.assert_close(split_cache, eager_cache, rtol=0, atol=0)


def test_the_recordings_dummy_step_attends_nothing_and_writes_no_kv(
    monkeypatch, kernels
):
    impl = _dense_impl(
        torch.zeros(10, HEADS, NOPE + ROPE), torch.zeros(10, HEADS, V_DIM)
    )
    kv_cache = _run(monkeypatch, impl, _metadata("chunked", 8), 8, dummy=True)
    attended = []
    monkeypatch.setattr(mla, "flash_attn_varlen_func", attended.append)
    split = impl.forward_prefill_split(*_split_inputs(8))
    assert split.shape == (8, HEADS * V_DIM)
    # Zeros: the warmup forward runs the rest of the layer on them.
    assert torch.count_nonzero(split) == 0
    assert not attended
    assert torch.count_nonzero(kv_cache) == 0


def test_an_fp8_split_needs_the_steps_row_count(monkeypatch, kernels):
    impl = _dense_impl(
        torch.zeros(10, HEADS, NOPE + ROPE), torch.zeros(10, HEADS, V_DIM)
    )
    impl._flydsl_fp8_mha_ok = True
    _run(monkeypatch, impl, _metadata("new_only", 8), 5, bucket=8)  # no live count
    with pytest.raises(AssertionError, match="row count"):
        impl.forward_prefill_split(*_split_inputs(8))


@pytest.mark.parametrize("path", ["new_only", "chunked", "single_pass"])
def test_an_fp8_split_quantizes_the_steps_rows_and_attends_on_them(
    monkeypatch, kernels, path
):
    """The recorded head quantizes once, over the live row count: the pad rows
    are not zeros. Every FP8 attention of the step runs on that Q -- the new
    tokens', a cached chunk's, the single pass over the whole context -- and a
    chunk's gather takes the head's output descales, K's first."""
    impl = _dense_impl(
        torch.randn(10, HEADS, NOPE + ROPE), torch.randn(10, HEADS, V_DIM)
    )
    impl._flydsl_fp8_mha_ok = True
    live = torch.tensor([5], dtype=torch.int32)
    _run(monkeypatch, impl, _metadata(path, 8), 5, bucket=8, live=live)
    # q, k, v, then a cached chunk's gathered K and V.
    scales = [torch.tensor([float(i + 1)]) for i in range(5)]
    quantized, attended, gathered = [], [], []

    def quantize(q, k, v, *, k_rope=None, num_rows=None):
        out = (q.clone(), k.clone(), v.clone(), *scales)
        quantized.append({"in": (q, k, v), "k_rope": k_rope, "rows": num_rows})
        quantized[-1]["out"] = out
        return out

    def quantize_kv(k, v):  # the cached context's own descales
        return k.clone(), v.clone(), torch.tensor([6.0]), torch.tensor([7.0])

    def attend(q8, k8, v8, **kw):
        attended.append({"q8": q8, **kw})
        out = q8.new_zeros(q8.shape[0], HEADS, V_DIM)
        if kw.get("return_lse"):
            return out, torch.zeros(HEADS, q8.shape[0])
        return out

    def gather(
        cache, indptr, indices, cu_k, k_out, v_out, *a, kv_out_scales=None, **kw
    ):
        gathered.append(kv_out_scales)
        if kv_out_scales is not None:  # the FP8 gather: its output and descales
            return k_out, v_out, *kv_out_scales

    monkeypatch.setattr(mla, "fused_qkv_per_tensor_quant", quantize)
    monkeypatch.setattr(mla, "fused_kv_per_tensor_quant", quantize_kv)
    monkeypatch.setattr(mla, "flydsl_flash_attn_fp8_func", attend)
    impl._gather_cached_kv_b_proj = gather
    q, q_scale, k_nope, k_rope, positions, name = _split_inputs(8)
    q[5:], k_nope[5:], k_rope[5:] = 1e4, 1e4, 1e4  # not zeros
    split = impl.forward_prefill_split(q, q_scale, k_nope, k_rope, positions, name)

    assert split.shape == (8, HEADS * V_DIM)
    (head,) = quantized
    assert head["rows"] is live
    assert all(x.shape[0] == 8 for x in head["in"])
    # K's RoPE columns join it, roped: K's amax covers both parts.
    assert head["k_rope"] is not None and head["k_rope"].shape[-1] == ROPE
    q8, _, _, q_descale = head["out"][:4]
    assert len(attended) == (2 if path == "chunked" else 1)
    for call in attended:
        assert call["q8"] is q8 and call["q_descale"] is q_descale
    first = attended[0]
    if path == "single_pass":
        # The whole context's K and V, quantized on their own.
        assert gathered == [None]
        assert (first["k_descale"].item(), first["v_descale"].item()) == (6, 7)
        return
    assert first["k_descale"] is scales[1] and first["v_descale"] is scales[2]
    if path == "chunked":
        ((gather_k, gather_v),) = gathered
        assert gather_k is scales[3] and gather_v is scales[4]
        chunk = attended[1]
        assert chunk["k_descale"] is scales[3] and chunk["v_descale"] is scales[4]


# ---- the KDA split against _forward_impl, with a reference recurrence -------

KDA_HEADS, KDA_DIM, HIDDEN = 2, 4, 16


def _rearrange(x, pattern, **sizes):
    """The einops reshapes the KDA layer makes, where einops is missing."""
    if pattern == "t (h d) -> 1 t h d":
        return x.unflatten(-1, (-1, sizes["d"]))[None]
    if pattern == "t (h d) -> t h d":
        return x.unflatten(-1, (-1, sizes["d"]))
    if pattern == "t h d -> t (h d)":
        return x.flatten(-2)
    raise NotImplementedError(pattern)


def _logged(**arguments):
    """A kernel call's arguments as its stand-in saw them."""
    return {
        name: value.clone() if isinstance(value, torch.Tensor) else value
        for name, value in arguments.items()
    }


def _kda_layer(model, calls, fused=False):
    """A KDA layer of linear projections whose recurrence kernel (`_run_kda`)
    is a causal reference logging every input into ``calls``. ``fused``: the
    per-token FP8 path, f_a quantized with f_b_proj's input and o_norm with
    o_proj's, each projection applying its scale."""
    torch.manual_seed(3)
    width = KDA_HEADS * KDA_DIM
    w_in = torch.randn(4 * width + KDA_HEADS + KDA_DIM, HIDDEN)
    w_f, w_o = torch.randn(width, KDA_DIM), torch.randn(HIDDEN, width)

    def run_kda(
        q, k, v, gate, beta, initial, cu_seqlens, final_state, cu_seqlens_cpu=None
    ):
        arguments = _logged(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            initial=initial,
            cu_seqlens=cu_seqlens,
            final_state=final_state,
        )
        calls.append(("kda", arguments))
        out = torch.cumsum((q + k) * v * gate.sigmoid() * beta[..., None], dim=1)
        return out, initial + 1

    layer = object.__new__(model.KimiKDAAttention)
    layer.__dict__.update(
        layer_name="kda",
        layer_num=0,
        head_dim=KDA_DIM,
        num_local_heads=KDA_HEADS,
        local_proj_size=width,
        fuse_f_a_quant=fused,
        conv_weight=None,
        in_proj=_scaled(w_in),
        f_b_proj=_scaled(w_f),
        o_norm=_gated_norm(fused),
        o_proj=_scaled(w_o),
        activation="silu",
        _run_kda=run_kda,
    )
    return layer


def _gated_norm(fused):
    """o_norm's stand-in: ``out`` gated, quantized per token with its scale
    when ``fused`` (o_proj then takes the pair), plain otherwise."""

    def norm(out, gate, is_prefill):
        normed = out * gate.sigmoid()
        if not fused:
            return normed
        rows = normed.flatten(-2)
        scale = rows.abs().amax(-1, keepdim=True) + 1
        return rows / scale, scale

    return norm


def _per_token_quant(x, dtype):
    """`strided_per_token_quant`'s stand-in: rows over their scale."""
    scale = x.abs().amax(-1, keepdim=True) + 1
    return x / scale, scale


def _causal_conv(calls):
    """The causal conv as the identity -- q, k and v are the projection's --
    logging every input into ``calls``."""

    def conv(x, weight, bias, **kw):
        calls.append(("conv", _logged(x=x, weight=weight, bias=bias, **kw)))
        return x.transpose(0, 1).split(kw["k_dim_size"], dim=-1)

    return conv


def _kda_cache():
    """A KDA layer's cache entry: a random conv and SSM state, the same every
    call. The conv state as the pool lays it out, ``(width - 1, conv_dim)``
    a slot (`gdn_attn`), which the layer turns channel-major."""
    random = torch.Generator().manual_seed(5)
    return SimpleNamespace(
        k_cache=torch.randn(4, 3, 3 * KDA_HEADS * KDA_DIM, generator=random),
        v_cache=torch.randn(4, KDA_HEADS, KDA_DIM, KDA_DIM, generator=random),
    )


def _kda_step(monkeypatch, model, layer, metadata, calls, *, rows=5, dummy=False):
    """A prefill step of ``rows`` real tokens with KDA ``metadata`` (None:
    none); ``dummy`` is the recording's dummy step, which has none. Returns the
    layer's cache entry (`_kda_cache`)."""
    cache = _kda_cache()
    attn_metadata = SimpleNamespace()
    if metadata is not None:
        attn_metadata.kda_metadata = metadata
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            is_prefill=True, scheduled_tokens=rows, is_dummy_run=dummy
        ),
        attn_metadata=attn_metadata,
        kv_cache_data={"layer_0": cache},
        tr_graph=None,
        in_hipgraph=False,
        main_stream=None,
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)
    compilation = SimpleNamespace(static_forward_context={"kda": layer})
    monkeypatch.setattr(
        model,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )
    if importlib.util.find_spec("einops") is None:
        monkeypatch.setattr(model, "rearrange", _rearrange)
    monkeypatch.setattr(model, "causal_conv1d_fn", _causal_conv(calls))
    # Imported where it is called: a fresh request's state reads as zeros.
    kernels = ModuleType("atom.model_ops.kimi_k3")
    kernels.gather_kda_initial_state = lambda state, slots, has_initial: (
        state[slots] * has_initial[:, None, None, None]
    )
    kernels.strided_per_token_quant = _per_token_quant
    monkeypatch.setitem(sys.modules, "atom.model_ops.kimi_k3", kernels)
    return cache


def _kda_metadata():
    """Prompts of 3 and 2 tokens. The first resumes the state it reads from
    slot 1 into slot 2, as a prefix-cache fork does; the second starts afresh
    in slot 0."""
    return SimpleNamespace(
        num_actual_tokens=5,
        num_prefills=2,
        num_decodes=0,
        non_spec_state_indices_tensor=torch.tensor([2, 0]),
        non_spec_state_indices_in_tensor=torch.tensor([1, 3]),
        non_spec_query_start_loc=torch.tensor([0, 3, 5]),
        has_initial_state=torch.tensor([True, False]),
        kda_route="main",  # a forked step keeps main's path
    )


def _assert_same_call(got, want, rows, bucket):
    """A split's kernel call against the eager forward's: the same arguments,
    a token-major one (tokens on dim 1) the whole bucket tall, the eager step's
    rows first."""
    assert got.keys() == want.keys()
    for name, value in want.items():
        other = got[name]
        if not isinstance(value, torch.Tensor):
            assert other is value or other == value, name
            continue
        assert isinstance(other, torch.Tensor), name
        if other.shape != value.shape:
            assert (other.shape[1], value.shape[1]) == (bucket, rows), name
            other = other[:, :rows]
        torch.testing.assert_close(other, value, rtol=1e-6, atol=1e-6, msg=name)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("bucket", [5, 8])
def test_a_padded_kda_split_makes_the_kernel_calls_forward_impl_makes(
    monkeypatch, bucket, fused
):
    """Every input of the causal conv and the recurrence -- the conv state as
    the conv reads it, the slot the state is read from and the one it is
    written to -- and every per-token scale the projections take: in_proj's
    from the input norm, and under ``fused`` f_b_proj's and o_proj's."""
    model = _kimi_model()
    rows = 5
    torch.manual_seed(4)
    hidden = torch.randn(bucket, HIDDEN)
    scale = torch.rand(bucket, 1) + 0.5
    metadata = _kda_metadata()

    eager_calls, split_calls = [], []
    layer = _kda_layer(model, eager_calls, fused)
    eager_cache = _kda_step(monkeypatch, model, layer, metadata, eager_calls)
    eager = layer._forward_impl(hidden[:rows].clone(), scale[:rows])

    layer = _kda_layer(model, split_calls, fused)
    split_cache = _kda_step(monkeypatch, model, layer, metadata, split_calls)
    recurrences = []
    project_out = layer._project_out
    layer._project_out = lambda out, g: recurrences.append(out) or project_out(out, g)
    # Whatever the pad rows hold reaches no real row.
    hidden[rows:] = float("nan")
    split = layer._forward_prefill_split(hidden, scale)
    # The recurrence's pad rows are zeros, whatever the kernel left there.
    assert recurrences[0].shape[0] == bucket
    assert not recurrences[0][rows:].any()

    assert split.shape == (bucket, HIDDEN)
    assert eager.abs().sum() > 0
    torch.testing.assert_close(split[:rows], eager, rtol=1e-5, atol=1e-5)
    names = [[n for n, _ in calls] for calls in (split_calls, eager_calls)]
    assert names == [["conv", "kda"]] * 2
    for (_, got), (_, want) in zip(split_calls, eager_calls):
        _assert_same_call(got, want, rows, bucket)
    # The state written where the eager step writes it, from what it read.
    assert not torch.equal(eager_cache.v_cache, _kda_cache().v_cache)
    torch.testing.assert_close(split_cache.v_cache, eager_cache.v_cache)


def test_a_padded_kda_split_writes_the_steps_checkpoints_as_forward_impl_does(
    monkeypatch,
):
    """A replayed prefill settles the step's state checkpoints as the eager
    forward does (`_settle_prefill`): one `write_state_checkpoints` call, from
    the same final states, into the same slots, from the step's own rows. A
    replay that skipped it would publish checkpoints nothing wrote."""
    model = _kimi_model()
    rows, bucket = 5, 8
    torch.manual_seed(4)
    hidden = torch.randn(bucket, HIDDEN)
    metadata = _kda_metadata()
    metadata.ssm_conv_state_len = 3
    metadata.ssm_checkpoints = {
        "rows": torch.tensor([0]),
        "slots": torch.tensor([3]),
        "offs": torch.tensor([3]),
        "is_end": torch.tensor([True]),
        "runtime": None,
        "h_rows": torch.tensor([0]),
    }
    writes = []

    def write(head_states, ssm_state, mixed_qkv, conv_state, *args, **kwargs):
        writes.append((head_states.clone(), mixed_qkv.clone(), args, kwargs, ssm_state))

    monkeypatch.setattr(model, "write_state_checkpoints", write)
    calls = []
    layer = _kda_layer(model, calls)
    _kda_step(monkeypatch, model, layer, metadata, calls)
    layer._forward_impl(hidden[:rows].clone(), None)
    layer = _kda_layer(model, calls)
    _kda_step(monkeypatch, model, layer, metadata, calls)
    # Whatever the pad rows hold reaches no checkpoint.
    hidden[rows:] = float("nan")
    layer._forward_prefill_split(hidden, None)

    assert len(writes) == 2, "the replay wrote no checkpoints"
    (eager_h, eager_qkv, eager_args, eager_kw, _), (h, qkv, args, kw, _) = writes
    torch.testing.assert_close(h, eager_h)
    assert qkv.shape[0] == bucket
    torch.testing.assert_close(qkv[:rows], eager_qkv)
    assert kw == eager_kw
    for got, want in zip(args, eager_args):
        assert got is want or torch.equal(got, want)


def test_a_padded_kda_split_pads_the_checkpoint_head_paths_rows(monkeypatch):
    """The checkpoint-head path (`_prefill_kda`, a step with `kda_tokens`)
    returns the step's rows and then its heads', which may be fewer than the
    bucket's (here, with no heads, the step's alone): a replay pads them back
    to the bucket's, its real rows the eager forward's, and writes the same
    checkpoints."""
    model = _kimi_model()
    rows, bucket = 5, 8
    torch.manual_seed(4)
    hidden = torch.randn(bucket, HIDDEN)
    metadata = _kda_metadata()
    metadata.ssm_conv_state_len = 3
    metadata.ssm_checkpoints = {
        "kda_tokens": torch.arange(rows),
        "rows": torch.tensor([0]),
        "slots": torch.tensor([3]),
        "offs": torch.tensor([3]),
        "is_end": torch.tensor([True]),
        "runtime": None,
        "h_rows": torch.tensor([0]),
    }
    writes = []
    monkeypatch.setattr(
        model, "write_state_checkpoints", lambda h, *a, **kw: writes.append(h.clone())
    )

    def head_path(layer):
        def prefill_kda(q, k, v, gate, beta, initial, ckpt):
            n = ckpt["kda_tokens"].numel()
            cut = (t[:, :n] for t in (q, k, v, gate, beta))
            out, last = layer._run_kda(*cut, initial, None, True)
            # The heads' states, apart from the final ones: what the
            # checkpoints must be written from.
            return out, last, last * 3

        layer._prefill_kda = prefill_kda
        return layer

    calls = []
    layer = head_path(_kda_layer(model, calls))
    _kda_step(monkeypatch, model, layer, metadata, calls)
    eager = layer._forward_impl(hidden[:rows].clone(), None)
    layer = head_path(_kda_layer(model, calls))
    _kda_step(monkeypatch, model, layer, metadata, calls)
    hidden[rows:] = float("nan")
    split = layer._forward_prefill_split(hidden, None)

    assert split.shape == (bucket, HIDDEN)
    torch.testing.assert_close(split[:rows], eager, rtol=1e-5, atol=1e-5)
    assert len(writes) == 2
    # From the heads' states (the stand-in's `last * 3`), as the eager forward.
    torch.testing.assert_close(writes[1], writes[0])


def _on_k31_kernel(layer, model, monkeypatch, calls):
    """``layer`` on the K3.1 P kernel (`_k31_prefill`), a stand-in that norms
    the step's rows (``qsl_cpu``) and leaves NaN past them, as `kda_prefill`'s
    empty output; it bumps each request's state slot."""
    width = KDA_HEADS * KDA_DIM

    def kda(
        mixed_qkv,
        gate,
        beta,
        out_gate,
        conv_weight,
        conv_rows,
        ssm,
        qsl,
        qsl_cpu,
        state_idx,
        state_idx_in,
        has_init,
        *rest,
    ):
        n = int(qsl_cpu[-1])
        calls.append(
            (
                "k31",
                _logged(
                    x=mixed_qkv[:n],
                    g=gate[:, :n],
                    b=beta[:, :n],
                    og=out_gate[:n],
                    qsl=qsl,
                    slots=state_idx,
                ),
            )
        )
        o = torch.full((mixed_qkv.shape[0], KDA_HEADS, KDA_DIM), float("nan"))
        mixed = (
            mixed_qkv[:n, :width]
            * gate[0, :n].flatten(-2)
            * beta[0, :n].repeat_interleave(KDA_DIM, -1)
        )
        o[:n] = (mixed * out_gate[:n].sigmoid()).unflatten(-1, (KDA_HEADS, KDA_DIM))
        ssm[state_idx] += 1
        return o

    monkeypatch.setattr(model._k31_kern, "kda", kda)
    # A pipeline stage's recordings break at the kernel (ATOM_PP_PREFILL_GRAPHS).
    monkeypatch.setenv("ATOM_PP_PREFILL_GRAPHS", "1")
    layer.o_norm.quant_type = None
    layer.o_norm.weight, layer.o_norm.variance_epsilon = None, 1e-6
    layer.__dict__.update(
        conv_weight=torch.randn(3 * width, 4),
        _kda_gate_lower_bound=-5.0,
        A_log=None,
        dt_bias=None,
    )
    return layer


def test_a_padded_kda_split_on_the_k31_kernel_gives_forward_impls_rows(monkeypatch):
    """A layer on the K3.1 P kernel, which norms in its call, breaks at the
    kernel (`_kda_k31_recurrence`): it gets the step's rows as the eager
    forward hands them, the state it writes is the eager one, o_proj gets zeros
    on the pad rows, and the step's rows come out as the eager forward's."""
    model = _kimi_model()
    rows, bucket = 5, 8
    torch.manual_seed(4)
    hidden = torch.randn(bucket, HIDDEN)
    metadata = _kda_metadata()
    eager_calls, split_calls = [], []

    layer = _on_k31_kernel(
        _kda_layer(model, eager_calls), model, monkeypatch, eager_calls
    )
    eager_cache = _kda_step(monkeypatch, model, layer, metadata, eager_calls)
    eager = layer._forward_impl(hidden[:rows].clone(), None)

    layer = _on_k31_kernel(
        _kda_layer(model, split_calls), model, monkeypatch, split_calls
    )
    split_cache = _kda_step(monkeypatch, model, layer, _kda_metadata(), split_calls)
    o_proj, seen = layer.o_proj, []
    layer.o_proj = lambda x: seen.append(x) or o_proj(x)
    hidden[rows:] = float("nan")
    split = layer._forward_prefill_split(hidden, None)

    assert [n for n, _ in split_calls] == [n for n, _ in eager_calls] == ["k31"]
    _assert_same_call(split_calls[0][1], eager_calls[0][1], rows, bucket)
    assert seen[0].shape[0] == bucket and not seen[0][rows:].any()
    torch.testing.assert_close(split[:rows], eager, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(split_cache.v_cache, eager_cache.v_cache)


def test_a_k31_split_runs_the_recurrence_where_the_kernel_does_not_serve(monkeypatch):
    """A step with a checkpoint inside its prompt (`kda_tokens`) is no step for
    the K3.1 kernel: the eager forward runs the recurrence and o_norm, and so
    does the split's break, with the same rows and checkpoints."""
    model = _kimi_model()
    rows, bucket = 5, 8
    torch.manual_seed(4)
    hidden = torch.randn(bucket, HIDDEN)

    def metadata():
        md = _kda_metadata()
        md.ssm_conv_state_len = 3
        md.ssm_checkpoints = {
            "kda_tokens": torch.arange(rows),
            "rows": torch.tensor([0]),
            "slots": torch.tensor([3]),
            "offs": torch.tensor([3]),
            "is_end": torch.tensor([True]),
            "runtime": None,
            "h_rows": torch.tensor([0]),
        }
        return md

    writes = []
    monkeypatch.setattr(
        model, "write_state_checkpoints", lambda h, *a, **kw: writes.append(h.clone())
    )

    def layer_of(calls):
        layer = _on_k31_kernel(_kda_layer(model, calls), model, monkeypatch, calls)

        def prefill_kda(q, k, v, gate, beta, initial, ckpt):
            n = ckpt["kda_tokens"].numel()
            cut = (t[:, :n] for t in (q, k, v, gate, beta))
            out, last = layer._run_kda(*cut, initial, None, True)
            return out, last, last * 3

        layer._prefill_kda = prefill_kda
        return layer

    eager_calls, split_calls = [], []
    layer = layer_of(eager_calls)
    _kda_step(monkeypatch, model, layer, metadata(), eager_calls)
    eager = layer._forward_impl(hidden[:rows].clone(), None)
    layer = layer_of(split_calls)
    _kda_step(monkeypatch, model, layer, metadata(), split_calls)
    hidden[rows:] = float("nan")
    split = layer._forward_prefill_split(hidden, None)

    assert "k31" not in [n for n, _ in eager_calls + split_calls]
    assert split.shape == (bucket, HIDDEN)
    torch.testing.assert_close(split[:rows], eager, rtol=1e-5, atol=1e-5)
    assert len(writes) == 2
    torch.testing.assert_close(writes[1], writes[0])


def test_only_a_pipeline_stages_recording_breaks_at_the_k31_kernel(monkeypatch):
    """Without ATOM_PP_PREFILL_GRAPHS a recording keeps the break it had: the
    recurrence (`_kda_recurrence`), o_norm in the graph."""
    model = _kimi_model()
    calls = []
    layer = _on_k31_kernel(_kda_layer(model, calls), model, monkeypatch, calls)
    _kda_step(monkeypatch, model, layer, _kda_metadata(), calls)
    monkeypatch.setenv("ATOM_PP_PREFILL_GRAPHS", "0")
    hidden = torch.randn(8, HIDDEN)
    layer._forward_prefill_split(hidden, None)
    assert [n for n, _ in calls] == ["conv", "kda"]


def test_the_k31_recordings_dummy_step_touches_no_state(monkeypatch):
    """The K3.1 break (`_kda_k31_recurrence`) on the recording's dummy step:
    zeros into o_proj, no kernel call, no state written."""
    model = _kimi_model()
    calls = []
    layer = _on_k31_kernel(_kda_layer(model, calls), model, monkeypatch, calls)
    cache = _kda_step(monkeypatch, model, layer, None, calls, rows=8, dummy=True)
    before = (cache.k_cache.clone(), cache.v_cache.clone())
    o_proj, seen = layer.o_proj, []
    layer.o_proj = lambda x: seen.append(x) or o_proj(x)
    split = layer._forward_prefill_split(torch.randn(8, HIDDEN), None)
    assert split.shape == (8, HIDDEN)
    assert seen[0].shape[0] == 8 and torch.count_nonzero(seen[0]) == 0
    assert not calls
    assert torch.equal(cache.k_cache, before[0])
    assert torch.equal(cache.v_cache, before[1])


def test_a_live_k31_replay_without_metadata_fails_loudly(monkeypatch):
    """At the K3.1 break too, only the recording's dummy step may skip the
    kernel; a live step with no KDA metadata must not hand back zeros."""
    model = _kimi_model()
    calls = []
    layer = _on_k31_kernel(_kda_layer(model, calls), model, monkeypatch, calls)
    _kda_step(monkeypatch, model, layer, None, calls)
    with pytest.raises(AssertionError, match="no KDA metadata"):
        layer._forward_prefill_split(torch.randn(8, HIDDEN), None)
    assert not calls


def test_the_kda_recordings_dummy_step_touches_no_state(monkeypatch):
    model = _kimi_model()
    calls = []
    layer = _kda_layer(model, calls)
    cache = _kda_step(monkeypatch, model, layer, None, calls, rows=8, dummy=True)
    before = (cache.k_cache.clone(), cache.v_cache.clone())
    split = layer._forward_prefill_split(torch.randn(8, HIDDEN), None)
    assert split.shape == (8, HIDDEN)
    # Zeros through the gated norm and o_proj: the warmup forward runs on them.
    assert torch.count_nonzero(split) == 0
    assert not calls
    assert torch.equal(cache.k_cache, before[0])
    assert torch.equal(cache.v_cache, before[1])


def test_a_live_kda_replay_without_metadata_fails_loudly(monkeypatch):
    """Only the recording's dummy step may skip the recurrence; a live step
    with no KDA metadata must not hand back an unwritten output."""
    model = _kimi_model()
    calls = []
    layer = _kda_layer(model, calls)
    _kda_step(monkeypatch, model, layer, None, calls)
    with pytest.raises(AssertionError, match="no KDA metadata"):
        layer._forward_prefill_split(torch.randn(8, HIDDEN), None)
    assert not calls


def test_a_prefills_conv_map_spans_the_rows_the_step_runs(monkeypatch):
    """A split KDA layer hands the causal conv the whole bucket
    (`_kda_recurrence`); `causal_conv1d_fn` would rebuild a map sized for fewer
    rows in every layer. Through `finish_prefill`, which has the step's
    width."""
    with _einops(), atom_without_aiter() as load:
        gdn = load("atom.model_ops.attentions.gdn_attn")
    sized = []

    def conv_map(query_start_loc, num_tokens):
        sized.append(num_tokens)
        return {8: {"num_tokens": num_tokens}}, None, None

    monkeypatch.setattr(gdn, "compute_causal_conv1d_metadata", conv_map)

    class Backend:
        def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
            """The attention metadata's own finish: nothing to add here."""

    builder = object.__new__(type("Builder", (gdn.GDNStateMixin, Backend), {}))
    slots = SimpleNamespace(gpu=torch.arange(4))
    builder.__dict__.update(
        model_runner=SimpleNamespace(
            forward_vars={
                "non_spec_state_indices": slots,
                "non_spec_state_indices_in": slots,
            }
        ),
        use_spec_decode=False,
        device="cpu",
        _has_state_fork=False,
        replayssm=False,
        _checkpoint_targets=lambda batch: None,
        _conv_state_len=lambda: 3,
    )
    batch = SimpleNamespace(
        block_tables=[[0], [1]],
        total_seqs_num=2,
        total_seqs_num_decode=0,
        total_seqs_num_prefill=2,
        total_tokens_num=5,
        total_tokens_num_decode=0,
        total_tokens_num_prefill=5,
        num_scheduled_tokens=[3, 2],
    )
    # Published out to a padding request (`stage_prefill`).
    attn_metadata = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 3, 5, 5]), num_cached_tokens=None
    )
    for running_tokens in (8, 5):  # a bucket; unpadded
        builder.finish_prefill(batch, attn_metadata, 3, running_tokens)
        built = attn_metadata.gdn_metadata
        assert built.non_spec_query_start_loc.tolist() == [0, 3, 5]
        assert built.nums_dict[8]["num_tokens"] == running_tokens
    # A caller that names no width sizes it by the scheduled rows.
    builder.prepare_gdn_metadata(
        batch, attn_metadata, is_prefill=True, prepare_block_tables=False
    )
    assert sized == [8, 5, 5]
