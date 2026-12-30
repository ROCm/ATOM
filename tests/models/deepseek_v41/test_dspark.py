# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Independent draft masks and the V4.1 draft heads on the CPU lane.

The draft model's own layers and the cached RoPE reach AITER: their tests
(noise row, checkpoint names, taps, block heads, ragged RoPE positions) are in
tests/gpu/models/deepseek_v41/test_dspark.py. The one case that needed a
Triton kernel is `tests/gpu/models/deepseek_v41/test_draft_attention.py`.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.model_ops.deepseek_v41.draft_block import draft_step
from atom.models.deepseek_v4_dspark import DSparkMarkovHead


def _sharded_embedding(fill, dtype, VocabParallelEmbedding=None):
    """A rank's `VocabParallelEmbedding` (rows 2 and 3 of 4 over TP 2) whose
    module forward -- the custom all-reduce -- must never run."""
    if VocabParallelEmbedding is None:
        from atom.model_ops.embed_head import VocabParallelEmbedding

    embed = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(embed)
    embed.tp_rank, embed.tp_size = 1, 2
    embed.vocab_start_idx, embed.vocab_end_idx = 2, 4
    embed.weight = torch.nn.Parameter(
        torch.full((2, 8), fill, dtype=dtype), requires_grad=False
    )
    embed.forward = Mock(side_effect=AssertionError("custom all-reduce"))
    return embed


def test_block_mask_keeps_all_draft_rows_and_only_the_visible_window():
    positions = torch.tensor([[-1, 0, 1, 2, 3, 4], [125, 126, 127, 128, 129, 130]])
    step = draft_step(positions, torch.tensor([2, 129]), 5, 4)
    expected = torch.tensor(
        [
            [-1, 1, 2, 3, -1, -1, 6, 7, 8, 9, 10],
            [-1, 1, 2, 3, 4, -1, 6, 7, 8, 9, 10],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(step.indices, expected[:, None].expand(-1, 5, -1))
    assert torch.equal(
        step.positions, torch.tensor([[3, 4, 5, 6, 7], [130, 131, 132, 133, 134]])
    )


@pytest.fixture(scope="module")
def cpu_draft():
    """The V4.1 draft module and the LM head's, importable on the CPU lane
    (AITER stand-ins where AITER cannot run, as in `test_dp_main_argmax`)."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        yield SimpleNamespace(
            dspark=load("atom.models.deepseek_v41.dspark"),
            embed_head=load("atom.model_ops.embed_head"),
            forward_context=load("atom.utils.forward_context"),
            weight_refresh=load("atom.models.deepseek_v41.mono.weight_refresh"),
            export=load("atom.model_loader.weight_cache.export"),
        )


@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("pad", [None, 0, 8])
def test_the_greedy_block_takes_the_dp_shard_where_a_pad_is_measured(
    cpu_draft, pad, lean
):
    """TP sharding first; else the DP shard when its gate hands back a pad;
    else the replicated head, lean where the fused Markov op runs on a
    bias-free head. Never the DP shard for the sampled block."""
    cls = cpu_draft.dspark.DeepseekV41DSpark
    model = SimpleNamespace(
        draft_sampling=None,
        _sharded_markov_sample=lambda: False,
        _dp_markov_sample_pad=lambda *a: pad,
        _head_and_sample_dp=lambda *a: ("greedy-dp", a[-1]),
        _lean_head_ok=lambda: lean,
        _head_and_sample_lean=lambda *a: "greedy-lean",
        _head_and_sample=lambda *a: "greedy",
    )
    got = cls.head_and_sample(model, ("normed", "hc"), "anchors", 5)
    replicated = "greedy-lean" if lean else "greedy"
    assert got == (replicated if pad is None else ("greedy-dp", pad))
    model.draft_sampling = "bound"
    model._head_and_sample_q = lambda *a: "sampled"
    assert cls.head_and_sample(model, ("normed", "hc"), "anchors", 5) == "sampled"


_GATE_OK = {
    "head": True,
    "bias": False,
    "fused": True,
    "supported": True,
    "head_gate": True,
    "anchors": 2,
}


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"head": False},
        {"bias": True},
        {"fused": False},
        {"supported": False},
        {"head_gate": False},
        # 4 bf16 columns hold 8 bytes: two int32 anchors fit, three do not.
        {"anchors": 3},
    ],
    ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "all-pass",
)
def test_the_dp_gate_measures_only_where_the_block_may_shard(
    cpu_draft, monkeypatch, case
):
    """`_dp_markov_sample_pad` itself: no head, a biased head, an unfused or
    kernel-unsupported Markov pick, the head's own DP-argmax gate saying no,
    or anchors too wide for the gather's extra row -> None, with no pad
    measured; otherwise `shard_gemm_pad(head, rows, rank, world, cpu_group)`."""
    dspark, eh = cpu_draft.dspark, cpu_draft.embed_head
    cls = dspark.DeepseekV41DSpark
    c = {**_GATE_OK, **case}
    rows, dim = 6, 4
    context = SimpleNamespace(name="draft-context")
    gate_saw, measured = [], []

    head = SimpleNamespace(
        bias=torch.zeros(1) if c["bias"] else None,
        payload_fits_row=eh.ParallelLMHead.payload_fits_row,
        _can_use_dp_sharded_argmax=lambda ctx: gate_saw.append(ctx) or c["head_gate"],
    )
    markov = SimpleNamespace(
        fused_sample=c["fused"],
        markov_w1=SimpleNamespace(weight="w1"),
        markov_w2=SimpleNamespace(weight="w2"),
    )
    model = SimpleNamespace(
        head=head if c["head"] else None,
        mtp=[SimpleNamespace(markov_head=markov)],
    )
    model._fused_markov = lambda: cls._fused_markov(model)
    monkeypatch.setattr(
        dspark,
        "markov_weights_unsupported",
        lambda w1, w2: None if c["supported"] else "unsupported",
    )
    monkeypatch.setattr(
        cpu_draft.forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(context=context),
    )
    group = SimpleNamespace(world_size=4, rank_in_group=3, cpu_group="cpu-group")
    monkeypatch.setattr(dspark, "get_dp_group", lambda: group)

    def shard_gemm_pad(*args):
        measured.append(args)
        return 24

    monkeypatch.setattr(dspark, "shard_gemm_pad", shard_gemm_pad)
    normed = torch.zeros(rows, dim, dtype=torch.bfloat16)
    anchors = torch.zeros(c["anchors"], dtype=torch.int32)
    got = cls._dp_markov_sample_pad(model, normed, None, anchors)
    if not case:
        assert got == 24
        assert measured == [(head, rows, 3, 4, "cpu-group")]
        assert gate_saw == [context]
    else:
        assert got is None and not measured


def _markov_argmax_shard(base, prev, w1, w2, out, start, group, **kwargs):
    """`dspark_markov_argmax_tp` in torch: this shard's (max, id), the lowest
    rank among equal maxima."""
    embed = w1[prev.long()]
    logits = (
        base.float() + embed.float() @ w2[start : start + base.shape[1]].float().t()
    )
    idx = logits.argmax(-1)
    val = logits.gather(1, idx[:, None])[:, 0]
    packed = torch.stack([val, (idx + start).float()], -1)
    pairs = group.all_gather(packed, dim=0).view(group.world_size, -1, 2)
    winner = pairs[:, :, 0].argmax(0)
    out.copy_(pairs[:, :, 1].gather(0, winner[None])[0].to(out.dtype))
    kwargs["embed_out"].copy_(embed)


@pytest.mark.parametrize("reads_confidence", [True, False])
@pytest.mark.parametrize("pad", [0, 8])
def test_the_dp_sharded_block_drafts_what_the_replicated_head_does(
    cpu_draft, monkeypatch, pad, reads_confidence
):
    """Two DP ranks with their own rows: each one's DP-sharded block (one
    gather of rows + anchors through the head's `_dp_gathered_shard_logits`,
    its vocab slice, the pick over both ranks) gives the ids and confidences
    its replicated head gives. Integer weights keep every sum exact, and the
    narrow value range makes ties common. With no confidence schedule the
    confidence head does not run and the second value is None."""
    import functools
    import threading

    from thread_all_gather import run_ranks

    dspark, eh = cpu_draft.dspark, cpu_draft.embed_head
    cls = dspark.DeepseekV41DSpark
    world, B, T, V, r, dim = 2, 3, 4, 16, 4, 8
    gen = torch.Generator().manual_seed(0)

    def ints(*shape):
        return torch.randint(-2, 3, shape, generator=gen).float()

    markov = DSparkMarkovHead(V, r)
    markov.fused_sample = False  # the replicated reference picks in torch
    markov.markov_w1.weight.data = ints(V, r)
    markov.markov_w2.weight.data = ints(V, r)
    weight = ints(V, dim)
    head = SimpleNamespace(
        num_embeddings=V,
        weight=weight,
        get_logits=lambda x: x @ weight.t(),
        _vocab_shard_logits=lambda x, rank, n: x
        @ weight[rank * V // n : (rank + 1) * V // n].t(),
    )
    head._dp_gathered_shard_logits = functools.partial(
        eh.ParallelLMHead._dp_gathered_shard_logits, head
    )

    def confidence(hidden, embeds):
        return hidden.sum(-1) + embeds.sum(-1)

    model = SimpleNamespace(
        head=head,
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=confidence)],
        reads_confidence=reads_confidence,
    )
    model.forward_head = functools.partial(cls.forward_head, model)

    inputs = [
        (
            ints(B * T, dim),
            ints(B, T, dim),
            torch.randint(0, V, (B,), generator=gen).int(),
        )
        for _ in range(world)
    ]
    local = threading.local()
    monkeypatch.setattr(dspark, "get_dp_group", lambda: local.group)
    monkeypatch.setattr(dspark, "dspark_markov_argmax_tp", _markov_argmax_shard)

    def rank_main(rank, group):
        local.group = group
        return cls._head_and_sample_dp(model, *inputs[rank], pad)

    got = run_ranks(world, rank_main)
    for rank in range(world):
        ref_ids, ref_conf = cls._head_and_sample(model, *inputs[rank])
        ids, conf = got[rank]
        assert torch.equal(ids, ref_ids.to(ids.dtype))
        if reads_confidence:
            assert torch.equal(conf, ref_conf)
        else:
            assert conf is None


@pytest.mark.parametrize("reads_confidence", [True, False])
def test_the_lean_block_drafts_what_the_v4_head_does(cpu_draft, reads_confidence):
    """`_head_and_sample_lean` against the V4 head it replaces
    (`_DSparkInner.forward_head`): the same ids, and the same confidences
    where a confidence schedule reads them (None otherwise). On the CPU lane
    the Markov pick is its torch reference, the one the fused op is held to;
    integer weights keep every sum exact and make ties common."""
    import functools

    cls = cpu_draft.dspark.DeepseekV41DSpark
    B, T, V, r, dim = 3, 5, 16, 4, 8
    gen = torch.Generator().manual_seed(1)

    def ints(*shape):
        return torch.randint(-2, 3, shape, generator=gen).float()

    markov = DSparkMarkovHead(V, r)
    markov.fused_sample = False
    markov.markov_w1.weight.data = ints(V, r)
    markov.markov_w2.weight.data = ints(V, r)
    weight = ints(V, dim)
    head = SimpleNamespace(bias=None, get_logits=lambda x: x @ weight.t())

    def confidence(hidden, embeds):
        return hidden.sum(-1) + embeds.sum(-1)

    model = SimpleNamespace(
        head=head,
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=confidence)],
        reads_confidence=reads_confidence,
    )
    model.forward_head = functools.partial(cls.forward_head, model)
    normed, hidden = ints(B * T, dim), ints(B, T, dim)
    anchors = torch.randint(0, V, (B,), generator=gen).int()
    ref_ids, ref_conf = cls._head_and_sample(model, normed, hidden, anchors)
    ids, conf = cls._head_and_sample_lean(model, normed, hidden, anchors)
    assert ids.dtype == anchors.dtype and torch.equal(ids, ref_ids.to(ids.dtype))
    if reads_confidence:
        assert torch.equal(conf, ref_conf)
    else:
        assert conf is None


def _prologue_model(*, tp_size=1, cuda=True, stride=1, head=True, peer=None):
    weight = SimpleNamespace(is_cuda=cuda, dim=lambda: 2, stride=lambda _: stride)
    model = SimpleNamespace(
        embed=SimpleNamespace(weight=weight, tp_size=tp_size),
        head=object() if head else None,
        _embed_peer=peer,
        bound=[],
    )
    model._bind_embedding = lambda: model.bound.append(True)
    return model


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"tp_size": 2},
        {"tp_size": 0},
        {"cuda": False},
        {"stride": 2},
        {"head": False},
        {"peer": "peer-embedding"},
    ],
    ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "local-table",
)
def test_the_fused_prologue_reads_a_local_table_only(cpu_draft, case):
    """`fused_draft_prologue` gathers anchor rows straight out of the table:
    a local (TP 1), CUDA, row-contiguous table with no peer read. Anything
    else keeps `draft_step_indices` + `build_block_state`."""
    cls = cpu_draft.dspark.DeepseekV41DSpark
    model = _prologue_model(**case)
    assert cls._fused_prologue_ok(model) == (not case)
    assert not cls._fused_prologue_ok(SimpleNamespace(embed=None, head=object()))


def _draft_of_two_stages(dspark, embed):
    """A draft as far as its first-use copies read it: two stages' KV shards
    and norms, and the target's embedding."""
    draft = dspark.DeepseekV41DSpark.__new__(dspark.DeepseekV41DSpark)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(dspark_noise_token_id=2)
    draft.rope = SimpleNamespace(rope_dim=8)
    draft.mtp = []
    for _ in range(2):
        norm = dspark.RMSNorm.__new__(dspark.RMSNorm)
        torch.nn.Module.__init__(norm)
        norm.weight = torch.nn.Parameter(torch.ones(32), requires_grad=False)
        norm.eps = 1e-6
        shard = SimpleNamespace(
            native_a8_group_rows=1,
            input_size=4,
            output_size=32,
            runs_bf16=False,
            bias=None,
            weight=torch.ones(32, 4),
            weight_scale=torch.ones(32, 1),
        )
        attn = SimpleNamespace(wkv_shard=shard, kv_norm=norm)
        draft.mtp.append(SimpleNamespace(attn=attn))
    draft.share_with_target(SimpleNamespace(embed=embed, head=torch.nn.Identity()))
    return draft


def test_post_load_makes_the_first_use_copies_again_where_they_are(
    cpu_draft, monkeypatch
):
    """The fused context KV, the stacked KV-tail norms and the noise row stay
    the same tensors with the new values; before first use the hook does nothing."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed = torch.nn.Embedding.from_pretrained(torch.ones(4, 8))
    lookup = Mock(wraps=embed.forward)
    monkeypatch.setattr(embed, "forward", lookup)
    draft = _draft_of_two_stages(cpu_draft.dspark, embed)

    draft.post_load()
    assert not {"_context_kv_fused", "_draft_kv_tail"} & set(draft.__dict__)
    assert draft._noise_row is None and not draft._embedding_bound
    lookup.assert_not_called()

    with torch.inference_mode():  # first use is inside a forward
        fused = draft._context_kv_fusion()
        tail = draft._draft_kv_tail_fusion()
        row = draft._noise_embedding()
    copies = (fused.weight, fused.weight_scale, tail[0], row)
    for value in (3.0, 5.0):  # written in place, as a daemon's load writes
        embed.weight.data.fill_(value)
        for attn in draft.context_layers:
            attn.wkv_shard.weight.fill_(value)
            attn.wkv_shard.weight_scale.fill_(value + 1)
            attn.kv_norm.weight.data.fill_(value + 2)
        draft.post_load()
        assert draft._context_kv_fusion() is fused
        assert draft._draft_kv_tail_fusion() is tail
        assert draft._noise_embedding() is row
        for copy, new in zip(copies, (value, value + 1, value + 2, value)):
            assert torch.equal(copy, torch.full_like(copy, new))


def test_the_draft_says_its_post_load_runs_again_in_place(cpu_draft):
    """What lets a launch with this draft take a weight cache `load`
    (`post_load_refusal`): the hook above rewrites the copies where they are."""
    embed = torch.nn.Embedding.from_pretrained(torch.ones(4, 8))
    draft = _draft_of_two_stages(cpu_draft.dspark, embed)
    assert cpu_draft.export.post_load_refusal(draft) is None


def test_post_load_refuses_a_copy_it_would_leave_as_it_was(cpu_draft, monkeypatch):
    """A fused context KV whose shards fuse no more, or a copy of another type
    than first use builds, would stay the old weights': an error, no skip."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed = torch.nn.Embedding.from_pretrained(torch.ones(4, 8))
    draft = _draft_of_two_stages(cpu_draft.dspark, embed)
    with torch.inference_mode():
        fused = draft._context_kv_fusion()
    shard = draft.context_layers[0].wkv_shard
    shard.runs_bf16 = True
    with pytest.raises(RuntimeError, match="fuses nothing now"):
        draft.post_load()
    shard.runs_bf16 = False
    draft._context_kv_fused = tuple(fused)
    with pytest.raises(
        TypeError, match="_context_kv_fused: tuple, not the ConcatenatedLinears"
    ):
        draft.post_load()


def test_monos_weight_update_makes_the_copies_again_through_the_draft(
    cpu_draft, monkeypatch
):
    """Mono's in-place weight update makes a built draft's copies again through
    the draft's own rebuild; the noise row waits for the next step."""
    refresh = cpu_draft.weight_refresh
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed = torch.nn.Embedding.from_pretrained(torch.ones(4, 8))
    draft = _draft_of_two_stages(cpu_draft.dspark, embed)
    # Before first use: nothing is built, so nothing is made again or marked.
    assert refresh.refresh_model_copies(None, draft) == ()
    assert refresh.refresh_pending_noise_rows() == 0

    with torch.inference_mode():  # first use is inside a forward
        fused = draft._context_kv_fusion()
        tail = draft._draft_kv_tail_fusion()
        row = draft._noise_embedding()
    embed.weight.data.fill_(3.0)
    for attn in draft.context_layers:
        attn.wkv_shard.weight.fill_(3.0)
        attn.wkv_shard.weight_scale.fill_(4.0)
        attn.kv_norm.weight.data.fill_(5.0)
    assert refresh.refresh_model_copies(None, draft) == (
        "draft._context_kv_fused",
        "draft._draft_kv_tail",
        "draft._noise_row (next step)",
    )
    assert draft._context_kv_fusion() is fused
    assert draft._draft_kv_tail_fusion() is tail
    for copy, new in ((fused.weight, 3.0), (fused.weight_scale, 4.0), (tail[0], 5.0)):
        assert torch.equal(copy, torch.full_like(copy, new))
    # The row's source may lie in another rank's shard: the update only marks
    # it, and the next step's host side reads it again.
    assert torch.equal(row, torch.ones_like(row))
    assert refresh.refresh_pending_noise_rows() == 1
    assert draft._noise_embedding() is row
    assert torch.equal(row, torch.full_like(row, 3.0))
    assert refresh.refresh_pending_noise_rows() == 0

    shard = draft.context_layers[0].wkv_shard
    shard.runs_bf16 = True
    with pytest.raises(RuntimeError, match="fuses nothing now"):
        refresh.refresh_model_copies(None, draft)
    shard.runs_bf16 = False
    draft._context_kv_fused = tuple(fused)
    with pytest.raises(
        TypeError, match="_context_kv_fused: tuple, not the ConcatenatedLinears"
    ):
        refresh.refresh_model_copies(None, draft)


@pytest.mark.parametrize("peer", [True, False])
def test_post_load_reads_a_sharded_noise_row_again_the_way_it_was_bound(
    cpu_draft, monkeypatch, peer
):
    """Through the peer embedding where one was bound, else the masked lookup
    summed over the TP group; never the module's forward."""
    dspark = cpu_draft.dspark
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(cpu_group=object(), device_group=object())
    monkeypatch.setattr(dspark, "get_tp_group", lambda: tp)
    embed = _sharded_embedding(
        4.0, torch.bfloat16, cpu_draft.embed_head.VocabParallelEmbedding
    )
    reads = []

    def read(ids, out):
        reads.append("peer")
        return out.copy_(embed.weight[ids - 2])

    bind = Mock(return_value=read)
    if not peer:
        bind = Mock(side_effect=dspark.MonoUnsupported("no IPC"))
    monkeypatch.setattr(dspark, "shared_peer_embedding", bind)
    monkeypatch.setattr(
        dspark, "masked_embedding", lambda ids, w, start, end: w[ids - start].clone()
    )
    monkeypatch.setattr(dspark.dist, "all_reduce", lambda t, group: reads.append(group))
    draft = _draft_of_two_stages(dspark, embed)
    with torch.inference_mode():
        row = draft._noise_embedding()
    embed.weight.data.fill_(9.0)
    draft.post_load()
    assert draft._noise_embedding() is row
    assert torch.equal(row, torch.full_like(row, 9.0))
    assert reads == (["peer"] * 2 if peer else [tp.device_group] * 2)
