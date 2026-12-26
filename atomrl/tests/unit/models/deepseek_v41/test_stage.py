# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pipeline stages and per-layer recomputation of the V4.1 backbone, on the tiny 8-layer config.

Layers 0-3 are the encoder part (window-only, then a KV/index source at 2 and a reuse layer),
4-7 the decoder part (the candidate source at 4, a reindex layer at 6), so [0, 4) + [4, 8) is
the split the real model gets at layer 20.
"""

import pytest
import torch
from atomrl.models.deepseek_v41 import model as model_module
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.engram import EngramLayout, EngramTable
from atomrl.models.deepseek_v41.model import (
    DSV41Model,
    DSV41Stage,
    pack_stream,
    unpack_stream,
)

from tests.unit.models.deepseek_v41.test_model_vs_reference import (
    SEQLEN,
    TINY,
    _config,
    _init,
    _token_map,
)


def _rows():
    layout = EngramLayout.from_config(_config((1,)))
    return (sum(p for per_ngram in layout.primes[0] for p in per_ngram),)


@pytest.fixture
def model():
    m = DSV41Model(_config(_rows()), token_map=torch.tensor(_token_map()))
    with torch.no_grad():
        _init(m, 0)
    return m


def _ids(seed):
    return torch.randint(
        0,
        TINY["vocab_size"],
        (2, SEQLEN),
        generator=torch.Generator().manual_seed(seed),
    )


def test_a_token_map_of_another_vocabulary_is_refused():
    """One id fewer shifts every id after it, and their hashes read other table rows."""
    size = TINY["engram_compressed_vocab_size"]
    for ids in (size - 1, size + 1):
        with pytest.raises(ValueError, match=f"has {ids} compressed ids"):
            DSV41Model(_config(_rows()), token_map=torch.arange(200) % ids)


def _grads(module):
    return {
        n: p.grad.clone() for n, p in module.named_parameters() if p.grad is not None
    }


def _backward(logits, seed):
    w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(seed))
    (logits * w).sum().backward()


def test_pack_round_trips_bit_for_bit_and_so_does_its_gradient():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 5, 4, 8, generator=g).to(torch.bfloat16).requires_grad_()
    pre = (
        torch.rand(2, 5, 4, generator=g) * 1e-3
    ).requires_grad_()  # far below bf16 resolution of 1
    a = torch.randn(h.shape, generator=g)
    b = torch.randn(pre.shape, generator=g)

    packed = pack_stream(h, pre)
    h2, pre2 = unpack_stream(packed.detach().requires_grad_())
    assert packed.shape == (2, 5, 4, 10) and packed.dtype == torch.bfloat16
    assert torch.equal(h2, h) and torch.equal(pre2, pre)

    h3, pre3 = unpack_stream(pack_stream(h, pre))
    ((h3.float() * a).sum() + (pre3 * b).sum()).backward()
    want_h, want_pre = (a.to(torch.bfloat16), b)
    assert torch.equal(h.grad, want_h) and torch.equal(pre.grad, want_pre)


def test_two_stages_compute_what_the_whole_model_does(model):
    cfg, ids = model.cfg, _ids(1)
    first = DSV41Stage(cfg, 0, 4, token_map=model.hasher.token_map)
    last = DSV41Stage(cfg, 4, 8)
    first.load_state_dict(
        {k: v for k, v in model.state_dict().items() if k in first.state_dict()}
    )
    last.load_state_dict(
        {k: v for k, v in model.state_dict().items() if k in last.state_dict()}
    )

    want = model(ids)
    _backward(want, 2)
    stream = first(ids)
    received = stream.detach().requires_grad_()
    got = last(ids, received)
    _backward(got, 2)
    stream.backward(received.grad)

    assert torch.equal(got, want)
    whole, split = _grads(model), {**_grads(first), **_grads(last)}
    assert whole.keys() == split.keys()
    for name, grad in whole.items():
        assert torch.equal(split[name], grad), name


def test_recomputing_each_layer_gives_the_same_gradients(model):
    ids = _ids(3)
    again = DSV41Model(model.cfg, token_map=model.hasher.token_map, recompute=True)
    again.load_state_dict(model.state_dict())

    _backward(model(ids), 4)
    _backward(again(ids), 4)

    plain, recomputed = _grads(model), _grads(again)
    assert plain.keys() == recomputed.keys()
    for name, grad in plain.items():
        assert torch.equal(recomputed[name], grad), name


def test_in_a_layers_backward_each_part_is_recomputed_on_its_own(model, monkeypatch):
    """What keeps one part's activations alive in the backward rather than the layer's: in the
    layer's recompute, Engram, the attention half and the FFN half each run under a checkpoint.
    """
    again = DSV41Model(model.cfg, token_map=model.hasher.token_map, recompute=True)
    again.load_state_dict(model.state_dict())
    real, outer, inner = (
        model_module.checkpoint,
        getattr(model_module, "_recompute_layer", None),
        [],
    )

    def spy(fn, *args, **kwargs):
        if torch.is_grad_enabled() and fn is not outer:
            inner.append(getattr(fn, "__name__", repr(fn)))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(model_module, "checkpoint", spy)
    _backward(again(_ids(5)), 6)

    engram = sum(b.engram is not None for b in again.layers.values())
    assert engram > 0
    assert inner.count("_run_attn") == inner.count("ffn_part") == len(again.layers)
    assert inner.count("_run_engram") == engram


def test_recomputing_each_layer_whole_gives_the_same_gradients(model, monkeypatch):
    """Without the part checkpoints a layer's recompute is one plain forward, the second of each
    part rather than the third, and nothing else changes."""
    ids = _ids(8)
    again = DSV41Model(
        model.cfg,
        token_map=model.hasher.token_map,
        recompute=True,
        recompute_parts=False,
    )
    again.load_state_dict(model.state_dict())
    real, ran = model_module.checkpoint, []

    def spy(fn, *args, **kwargs):
        ran.append((getattr(fn, "__name__", repr(fn)), torch.is_grad_enabled()))
        return real(fn, *args, **kwargs)

    _backward(model(ids), 9)
    monkeypatch.setattr(model_module, "checkpoint", spy)
    _backward(again(ids), 9)

    assert {name for name, _ in ran} == {"_run_layer"} and len(ran) == len(again.layers)
    plain, recomputed = _grads(model), _grads(again)
    assert plain.keys() == recomputed.keys()
    for name, grad in plain.items():
        assert torch.equal(recomputed[name], grad), name


def test_the_routing_and_the_sparse_attention_select_through_ops_topk(
    model, monkeypatch
):
    calls = []
    real = ops.topk
    monkeypatch.setattr(
        ops, "topk", lambda x, k, **kw: calls.append(k) or real(x, k, **kw)
    )

    with torch.no_grad():
        model(_ids(3))

    gates = [TINY["n_activated_experts"]] * TINY["n_layers"]
    indexers = [TINY["index_topk"]] * len(TINY["index_source_layers"])
    candidates = [TINY["candidate_topk_blocks"]]
    assert sorted(calls) == sorted(gates + indexers + candidates)


def test_chunking_the_queries_changes_no_logit(model, monkeypatch):
    """Gradients only in fp32 summation order: the kv gradient sums over the chunks one at a
    time (rounded to bf16 per chunk instead, layers.4.hc_attn_base was 19% off here)."""
    # Ties as torch.topk breaks them: the bound below was measured with its selection.
    monkeypatch.setattr(ops, "STABLE_TOPK", False)
    ids = _ids(6)
    again = DSV41Model(model.cfg, token_map=model.hasher.token_map, recompute=True)
    again.load_state_dict(model.state_dict())

    want = model(ids)
    _backward(want, 7)
    monkeypatch.setattr(model_module, "INDEXER_QUERY_CHUNK", 5)
    monkeypatch.setattr(ops, "SPARSE_ATTENTION_QUERY_CHUNK", 5)
    got = again(ids)
    _backward(got, 7)

    assert SEQLEN > 5 and torch.equal(got, want)
    whole, chunked = _grads(model), _grads(again)
    assert whole.keys() == chunked.keys()
    for name, grad in whole.items():
        err = (
            chunked[name].float() - grad.float()
        ).norm() / grad.float().norm().clamp_min(1e-12)
        assert err < 1e-3, (name, float(err))


def test_mixing_the_copies_in_chunks_changes_no_logit_and_no_gradient(
    model, monkeypatch
):
    ids = _ids(10)
    again = DSV41Model(model.cfg, token_map=model.hasher.token_map)
    again.load_state_dict(model.state_dict())

    want = model(ids)
    _backward(want, 11)
    monkeypatch.setattr(model_module, "HC_POST_CHUNK", 5)
    got = again(ids)
    _backward(got, 11)

    assert SEQLEN > 5 and torch.equal(got, want)
    whole, chunked = _grads(model), _grads(again)
    assert whole.keys() == chunked.keys()
    for name, grad in whole.items():
        assert torch.equal(chunked[name], grad), name


def test_autograd_keeps_nothing_of_the_indexer_scores(model):
    """Its top-k is discrete, so nothing it computes can get a gradient; at a ratio-1 layer the
    score of a whole sequence is [s, heads, s]."""
    shapes = []
    cfg = model.cfg
    # the indexer's q [b, s, heads, head_dim] and score [b, s, heads, positions]
    last = {cfg.index_head_dim, SEQLEN, SEQLEN // 2}
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: shapes.append(tuple(t.shape)) or t, lambda t: t
    ):
        model(_ids(8))

    indexer = [
        s
        for s in shapes
        if len(s) == 4 and s[1] == SEQLEN and s[2] == cfg.index_n_heads and s[3] in last
    ]
    assert shapes and not indexer


class _RecordingFFN(torch.nn.Module):
    """An FFN that keeps the routes each of its calls was given."""

    def __init__(self, dim, calls):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(dim))
        self.calls = calls

    def forward(self, x, routes=None):
        self.calls.append(routes)
        return x * self.scale


@pytest.mark.parametrize("parts", [True, False])
def test_every_forward_of_a_layers_ffn_replays_that_layers_routes(model, parts):
    """R3 under per-layer recompute: the routes travel as a checkpoint input, so the forward and
    each recompute in the backward (two with part checkpoints) see the same ones, whatever ran
    in between."""
    calls = {}
    cfg = model.cfg
    stage = DSV41Model(
        cfg,
        token_map=model.hasher.token_map,
        recompute=True,
        recompute_parts=parts,
        ffn=lambda spec: _RecordingFFN(cfg.dim, calls.setdefault(spec.layer, [])),
    )
    with torch.no_grad():
        _init(stage, 0)
    routes = torch.randint(
        0,
        8,
        (2, SEQLEN, len(stage.layers), 6),
        generator=torch.Generator().manual_seed(3),
    )

    _backward(stage(_ids(4), routes=routes), 5)

    assert sorted(calls) == list(range(len(stage.layers)))
    for i, layer_calls in calls.items():
        assert len(layer_calls) == (3 if parts else 2)
        assert all(torch.equal(r, routes[:, :, i]) for r in layer_calls), i


def test_routes_must_cover_the_stages_layers(model):
    with pytest.raises(ValueError, match="routes for 3 layers given to a stage of 8"):
        model(_ids(1), routes=torch.zeros(2, SEQLEN, 3, 6, dtype=torch.long))


def test_a_stage_holds_only_its_layers_under_their_model_numbers(model):
    last = DSV41Stage(model.cfg, 4, 8)
    names = set(last.state_dict())

    assert {n.split(".")[1] for n in names if n.startswith("layers.")} == {
        "4",
        "5",
        "6",
        "7",
    }
    assert (
        "head.weight" in names and "embed.weight" not in names and last.hasher is None
    )


def test_a_split_inside_a_sharing_group_is_refused(model):
    with pytest.raises(ValueError, match="layer 3 takes its kv_source from layer 2"):
        DSV41Stage(model.cfg, 3, 8)


def test_a_stage_outside_the_model_or_without_its_token_map_is_refused(model):
    for start, end in ((-1, 4), (4, 4), (0, 9)):
        with pytest.raises(ValueError, match="is not inside 8 layers"):
            DSV41Stage(model.cfg, start, end)
    with pytest.raises(ValueError, match="needs the compressed token map"):
        DSV41Stage(model.cfg, 0, 4)


def test_a_host_engram_table_is_attached_once_with_the_released_dtypes():
    table = EngramTable(4, 32, on_host=True)
    weight = torch.zeros(4, 32, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(4, 1, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(RuntimeError, match="never attached"):
        table(torch.tensor([0]))
    for bad in ((weight[:3], scale), (weight.float(), scale), (weight, scale[:3])):
        with pytest.raises(ValueError, match="engram table wants"):
            table.attach(*bad)
    table.attach(weight, scale)
    assert table(torch.tensor([1])).shape == (1, 32)
    with pytest.raises(RuntimeError, match="loads through the state dict"):
        EngramTable(4, 32).attach(weight, scale)


def test_a_stream_dtype_that_cannot_carry_the_pre_mix_is_refused():
    with pytest.raises(TypeError, match="cannot carry an fp32 pre_mix"):
        unpack_stream(torch.zeros(1, 2, 4, 9, dtype=torch.float64))


def test_a_later_stage_needs_the_stream(model):
    with pytest.raises(ValueError, match="needs the previous stage's stream"):
        DSV41Stage(model.cfg, 4, 8)(_ids(5))


def test_release_quantization_takes_fp8_inputs_exactly_where_the_release_stores_fp8_or_fp4(
    model,
):
    # what the release stores in FP8 / FP4, but wo_a, whose input attn_out_fp8 quantizes
    quantized = (
        "attn.wq_a",
        "attn.wq_b",
        "attn.wkv",
        "attn.wo_b",
        "indexer.wq_b",
        "experts.",
        "engram.wkv",
    )
    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    act = {n for n, m in linears.items() if getattr(m, "act_fp8", False)}

    assert act == {
        n for n in linears if any(k in n for k in quantized) and "compressor" not in n
    }
    assert any("shared_experts" in n for n in act) and any(
        ".experts.0.w2" in n for n in act
    )


def test_a_forward_in_inference_mode_does_not_break_the_training_after_it(model):
    """The rotary table and the E2M1 grid outlive the forward that made them, and autograd refuses
    an inference tensor."""
    model_module._freqs_cis_on.cache_clear()
    ops._e2m1_grid.cache_clear()
    ids = _ids(5)
    with torch.inference_mode():
        model(ids)
    attn = next(iter(model.layers.values())).attn
    kept = attn.freqs(SEQLEN, ids.device)

    _backward(model(ids), 6)

    assert attn.freqs(SEQLEN, ids.device) is kept
    assert not kept.is_inference()
    assert not any(t.is_inference() for t in ops._e2m1_grid(ids.device))
