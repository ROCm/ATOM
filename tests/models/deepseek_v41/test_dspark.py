# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Independent draft masks, ragged positions and the draft heads' checkpoint names.

The module-level imports are plain torch, so a CPU-only runner checks the
masks; the draft model and the cached RoPE reach AITER, and their tests skip
where the GPU stack cannot run. The one case that needed a Triton kernel is
`test_draft_attention.py`.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import require_gpu_stack

from atom.model_ops.deepseek_v41.draft_block import draft_step, rotate_rows
from atom.models.deepseek_v4_dspark import DSparkConfidenceHead, DSparkMarkovHead


def _rope():
    """The cached RoPE is an AITER kernel; the block mask above is not."""
    require_gpu_stack("aiter", reason="the cached RoPE is an AITER kernel")
    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding

    return RotaryEmbedding


def _draft_module():
    """The draft model builds ATOM layers, which reach AITER."""
    require_gpu_stack("aiter", reason="the draft model builds AITER-backed layers")
    from atom.models.deepseek_v41 import dspark

    return dspark


def _draft_model():
    return _draft_module().DeepseekV41DSpark


def _draft_sharing(embed, noise_token_id=2):
    model = _draft_model()
    draft = model.__new__(model)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(dspark_noise_token_id=noise_token_id)
    draft.share_with_target(SimpleNamespace(embed=embed, head=torch.nn.Identity()))
    return draft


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


def test_noise_row_binds_once_and_rebinds_with_a_new_target(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed = torch.nn.Embedding.from_pretrained(torch.full((4, 8), 3.0))
    forward = Mock(wraps=embed.forward)
    monkeypatch.setattr(embed, "forward", forward)
    draft = _draft_sharing(embed)

    row = draft._noise_embedding()
    torch.testing.assert_close(row, torch.full((8,), 3.0))
    assert not row.requires_grad
    assert draft._noise_embedding() is row
    forward.assert_called_once()
    assert draft._embed_peer is None

    draft.share_with_target(
        SimpleNamespace(
            embed=torch.nn.Embedding.from_pretrained(torch.full((4, 8), 5.0)),
            head=torch.nn.Identity(),
        )
    )
    torch.testing.assert_close(draft._noise_embedding(), torch.full((8,), 5.0))


def test_noise_row_is_not_bound_under_graph_capture(monkeypatch):
    capturing = [True]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    draft = _draft_sharing(torch.nn.Embedding.from_pretrained(torch.ones(4, 8)))
    with pytest.raises(RuntimeError, match="not under graph capture"):
        draft._noise_embedding()
    capturing[0] = False
    torch.testing.assert_close(draft._noise_embedding(), torch.ones(8))


def test_sharded_noise_row_reads_the_owner_shard(monkeypatch):
    dspark = _draft_module()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(cpu_group=object(), device_group=object())
    monkeypatch.setattr(dspark, "get_tp_group", lambda: tp)
    embed = _sharded_embedding(4.0, torch.bfloat16)

    def read(ids, out):
        assert ids.tolist() == [3]
        return out.fill_(7.0)

    peer = Mock(side_effect=read)
    bind = Mock(return_value=peer)
    monkeypatch.setattr(dspark, "shared_peer_embedding", bind)
    draft = _draft_sharing(embed, noise_token_id=3)

    torch.testing.assert_close(
        draft._noise_embedding(), torch.full((8,), 7.0, dtype=torch.bfloat16)
    )
    bind.assert_called_once_with(embed, tp.cpu_group)
    assert draft._embed_peer is peer


@pytest.mark.parametrize("refusal", ["unmapped", "fp32"])
def test_sharded_noise_row_falls_back_to_nccl(monkeypatch, refusal):
    dspark = _draft_module()
    MonoUnsupported = dspark.MonoUnsupported

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(cpu_group=object(), device_group=object())
    monkeypatch.setattr(dspark, "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        dspark,
        "shared_peer_embedding",
        Mock(side_effect=MonoUnsupported("no IPC")),
    )
    dtype = torch.float32 if refusal == "fp32" else torch.bfloat16
    embed = _sharded_embedding(4.0, dtype)

    def lookup(ids, weight, start, end):
        assert (start, end) == (2, 4)
        return weight[ids - start].clone()

    reduced = []
    monkeypatch.setattr(dspark, "masked_embedding", lookup)
    monkeypatch.setattr(
        dspark.dist, "all_reduce", lambda t, group: reduced.append(group)
    )
    draft = _draft_sharing(embed, noise_token_id=3)

    torch.testing.assert_close(
        draft._noise_embedding(), torch.full((8,), 4.0, dtype=dtype)
    )
    assert reduced == [tp.device_group]
    assert draft._embed_peer is None
    if refusal == "fp32":
        dspark.shared_peer_embedding.assert_not_called()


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


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rope_ragged_request_positions(device, inverse):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("ROCm GPU required")
    torch.manual_seed(711)
    rope = _rope()(64, 256, base=10000).to(device)
    positions = torch.tensor(
        [[2, 3, 4, 5, 6], [126, 127, 128, 129, 130]], device=device
    )
    hidden = torch.randn(2, 5, 8, 512, dtype=torch.bfloat16, device=device)
    expected = torch.cat(
        [
            rope(hidden[i : i + 1].clone(), positions[i], inverse=inverse)
            for i in range(2)
        ]
    )
    actual = rotate_rows(rope, hidden.clone(), positions, inverse=inverse)
    assert torch.equal(actual, expected)


def test_draft_head_names_and_width_match_the_v41_checkpoint():
    """What belongs to V4.1 here is the naming, not the arithmetic.

    The Markov tables ship under this checkpoint's own names while the shared
    V4 head calls them `markov_w1` / `markov_w2`, so the rename is checked
    against the destination's real parameters rather than against a copy of
    itself. The confidence projection consumes the concatenation, which is what
    makes the checkpoint's row `[1, hidden + rank]` wide. Both heads' math is
    V4's and is covered by `tests/test_dspark.py`.
    """
    hidden, rank, vocab = 64, 32, 128
    renamed = _draft_model().weights_mapper.apply_list(
        [f"mtp.2.markov_head.{name}.weight" for name in ("embed", "head")]
    )
    assert renamed == [
        "mtp.2.markov_head.markov_w1.weight",
        "mtp.2.markov_head.markov_w2.weight",
    ]
    markov = DSparkMarkovHead(vocab, rank)
    assert {f"mtp.2.markov_head.{name}" for name in markov.state_dict()} == set(renamed)
    assert DSparkConfidenceHead(hidden, rank).proj.weight.shape == (1, hidden + rank)


def test_the_input_tap_pays_the_post_the_block_ahead_of_it_still_owes():
    """A tap is a pre-hook, so it sees the state before the block folds.

    Since the FFN post became owed rather than applied, `residual` at a block
    boundary is by definition the value before it -- one whole sublayer behind
    what the draft is meant to condition on. Nothing about the shape gives that
    away, so the feature would just be quietly wrong and cost acceptance.

    The owed post here is the identity combination over four streams of ones
    with an output of twos, which settles to threes: a tap reading raw sees
    ones, and no tolerance hides the difference. The second state is the
    control -- with nothing owed, settling must not move the value, or this is
    testing `settle` rather than the tap.
    """
    draft = _draft_model()
    from atom.model_ops.deepseek_v41.mhc import SinglePassHCState

    tokens, hc, hidden = 2, 4, 8
    pre_mix = torch.zeros(tokens, hc, dtype=torch.float32)
    pre_mix[..., 0] = 1
    owed = SinglePassHCState(
        torch.ones(tokens, hc, hidden),
        pre_mix,
        torch.full((tokens, hidden), 2.0),
        torch.ones(tokens, hc, dtype=torch.float32),
        torch.eye(hc, dtype=torch.float32).expand(tokens, hc, hc).contiguous(),
    )
    settled = SinglePassHCState(torch.ones(tokens, hc, hidden), pre_mix)

    assert torch.equal(
        draft._target_layer_input((owed,), None), torch.full((tokens, hidden), 3.0)
    )
    assert torch.equal(
        draft._target_layer_input((settled,), None), torch.ones(tokens, hidden)
    )


@pytest.mark.parametrize("runs_bf16", [True, False])
def test_project_context_projects_only_the_kv_rows_of_a_bf16_wqkv_a(runs_bf16):
    """A BF16 `wqkv_a` projects only its KV rows; an FP8 one projects both
    halves and drops the query."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    require_gpu_stack("aiter", reason="the draft attention builds AITER layers")
    from atom.models.deepseek_v41.dspark import DraftAttention

    attention = object.__new__(DraftAttention)
    torch.nn.Module.__init__(attention)
    hidden, kv = torch.randn(3, 8), torch.randn(3, 4)
    attention.wqkv_a = SimpleNamespace(runs_bf16=runs_bf16)
    attention._wkv_shard = Mock(return_value=kv)
    attention.project_qkv = Mock(return_value=(torch.randn(3, 2), kv))
    attention.kv_norm = lambda x: 2 * x
    attention.context_keys = Mock(return_value="keys")
    assert attention.project_context(hidden, "positions", "rope") == "keys"
    assert attention._wkv_shard.call_count == int(runs_bf16)
    assert attention.project_qkv.call_count == int(not runs_bf16)
    assert torch.equal(attention.context_keys.call_args.args[0], 2 * kv)


def test_a_bf16_main_proj_takes_the_joined_taps_unquantized():
    """Where `main_proj` runs in BF16 (no group32 FP8 GEMM), the taps reach it
    joined and unquantized."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    model_cls = _draft_model()
    model = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    main_proj = Mock(runs_bf16=True, return_value="projected")
    model.mtp = [SimpleNamespace(main_proj=main_proj)]
    taps = [torch.randn(3, 4, dtype=torch.bfloat16) for _ in range(3)]
    assert model._project_taps(taps) == "projected"
    (x,), kwargs = main_proj.call_args
    assert torch.equal(x, torch.cat(taps, dim=-1)[None]) and not kwargs


def test_lossless_sampling_arms_with_block_verification():
    """V4.1 samples its block through the bound `draft_sampling`, so lossless
    sampling may arm, and verifies a sampled request's drafts as one block."""
    cls = _draft_model()
    assert cls.supports_lossless_draft and cls.lossless_block_verify


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("bound", [False, True])
def test_the_block_head_takes_the_sampled_block_only_when_bound(bound, greedy, sharded):
    """The sampled block where `draft_sampling` is bound and the pass is not
    the greedy capture; otherwise the greedy block, sharded or not."""
    cls = _draft_model()
    model = SimpleNamespace(
        draft_sampling="bound" if bound else None,
        _sharded_markov_sample=lambda: sharded,
        _dp_markov_sample_pad=lambda *a: None,
        _head_and_sample_q=lambda *a: "sampled",
        _head_and_sample_sharded=lambda *a: "greedy-sharded",
        _lean_head_ok=lambda: False,
        _head_and_sample=lambda *a: "greedy",
    )
    got = cls.head_and_sample(model, ("normed", "hc"), "anchors", 5, greedy=greedy)
    if bound and not greedy:
        assert got == "sampled"
    else:
        assert got == ("greedy-sharded" if sharded else "greedy")


@pytest.mark.parametrize("sharded", [False, True])
def test_the_sampled_block_feeds_the_confidence_head_its_w1_rows(monkeypatch, sharded):
    """The sampled op hands back ids only; the confidence head still reads
    W1[x_{k-1}] of the anchor and the drafts before each position. Sharded,
    the block keeps this rank's slice of the head and names its shard."""
    cls = _draft_model()
    from atom.models.deepseek_v41 import dspark as v41_dspark

    B, T, V, r, dim = 2, 3, 16, 4, 8
    markov = DSparkMarkovHead(V, r)
    seen = {}

    def sample_block(base_logits, anchors, sampling, shard=None):
        seen["block"] = (tuple(base_logits.shape), sampling, shard)
        return torch.tensor([[1, 2, 3], [4, 5, 6]])

    def confidence(hidden, embeds):
        seen["embeds"] = embeds
        return torch.zeros(B, T)

    monkeypatch.setattr(markov, "sample_block", sample_block)
    group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(v41_dspark, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        v41_dspark.tgemm, "mm", lambda x, w: torch.zeros(x.shape[0], w.shape[0])
    )
    head = SimpleNamespace(
        get_logits=lambda x: torch.zeros(x.shape[0], V),
        weight=torch.zeros(V // 2, dim),
        vocab_start_idx=V // 2,
    )
    model = SimpleNamespace(
        head=head,
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=confidence)],
        draft_sampling="bound",
        _sharded_markov_sample=lambda: sharded,
    )
    ids, _ = cls._head_and_sample_q(
        model, torch.zeros(B * T, dim), torch.zeros(B, T, dim), torch.tensor([7, 8])
    )
    assert torch.equal(ids, torch.tensor([[1, 2, 3], [4, 5, 6]]))
    shape, sampling, shard = seen["block"]
    assert sampling == "bound"
    if sharded:
        assert shape == (B, T, V // 2)
        assert (shard.start, shard.group) == (V // 2, group)
    else:
        assert shape == (B, T, V) and shard is None
    prev = torch.tensor([[7, 1, 2], [8, 4, 5]])
    assert torch.equal(seen["embeds"], markov.markov_w1(prev))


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
    """After a weight cache daemon's write (`run_post_load_hooks`): the fused
    context KV, the stacked KV-tail norms and the noise row are the same
    tensors, which captured graphs read, with the weights' new values. At a
    load, before first use, the hook builds and reads nothing."""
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
    with pytest.raises(TypeError, match="_context_kv_fused: tuple, not the ConcatRows"):
        draft.post_load()


def test_monos_weight_update_makes_the_copies_again_through_the_draft(
    cpu_draft, monkeypatch
):
    """Mono's in-place weight update (`weight_refresh.refresh_model_copies`,
    then `refresh_pending_noise_rows` on the next step's host side) makes a
    built draft's copies again by the draft's own rebuild: the same tensors
    hold the new values and the report names them; the noise row waits for
    the next step. What the rebuild would leave as it was is an error there
    too."""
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
    with pytest.raises(TypeError, match="_context_kv_fused: tuple, not the ConcatRows"):
        refresh.refresh_model_copies(None, draft)


@pytest.mark.parametrize("peer", [True, False])
def test_post_load_reads_a_sharded_noise_row_again_the_way_it_was_bound(
    cpu_draft, monkeypatch, peer
):
    """Through the peer embedding where one was bound, else the masked lookup
    summed over the TP group; never the module's forward (its custom
    all-reduce)."""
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
