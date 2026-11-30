# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Complete indexer integration against raw-history Torch references."""

import math
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpQSAMetadata
from atom.model_ops.qwen4_exp.ops import aiter_indexer as ai
from atom.model_ops.qwen4_exp.qsa_attention import build_qwen4_exp_rope


class Projection(torch.nn.Module):
    def forward(self, x, otype=None):
        return x.to(dtype=otype or x.dtype)


def make_indexer(device, yarn=False):
    config = SimpleNamespace(
        head_dim=256,
        max_position_embeddings=8192,
        rope_parameters={
            "rope_type": "yarn" if yarn else "default",
            "factor": 4.0,
            "original_max_position_embeddings": 2048,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    with torch.device(device):
        rope = build_qwen4_exp_rope(config, 128).to(dtype=torch.bfloat16)
    return SimpleNamespace(
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        compress_ratio=4,
        token_topk=2048,
        index_qk_proj=Projection(),
        q_layernorm=SimpleNamespace(
            weight=torch.randn(128, device=device, dtype=torch.bfloat16) * 0.1,
            variance_epsilon=1e-6,
        ),
        k_layernorm=SimpleNamespace(
            weight=torch.randn(128, device=device, dtype=torch.bfloat16) * 0.1,
            variance_epsilon=1e-6,
        ),
        rotary_emb=rope,
    )


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    device = torch.device("cuda", torch.cuda.current_device())
    ai.check_device(device)
    return device


def positions(logical):
    # Independent MRoPE axes, including the drafter's one-position offset.
    return torch.stack((logical + 1, logical + 7, logical + 13))


def norm(x, weight):
    value = x.float()
    return (
        value
        * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        * (1 + weight.float())
    ).to(torch.bfloat16)


def rope(x, coords, rotary):
    pair = torch.arange(32, device=x.device)
    axes = torch.where(
        (pair % 3 == 2) & (pair < 30), 2, torch.where(pair % 3 == 1, 1, 0)
    )
    coords = coords.T[:, axes]
    cos = rotary.cos_cache.reshape(-1, 32)[coords, pair].to(torch.bfloat16)[:, None]
    sin = rotary.sin_cache.reshape(-1, 32)[coords, pair].to(torch.bfloat16)[:, None]
    left, right = x[..., :32], x[..., 32:64]
    return torch.cat(
        (
            (left * cos - right * sin).to(torch.bfloat16),
            (right * cos + left * sin).to(torch.bfloat16),
            x[..., 64:],
        ),
        dim=-1,
    )


class History:
    def __init__(self, device, *, yarn=False, capacity=4096):
        self.device = device
        self.indexer = make_indexer(device, yarn)
        self.capacity = capacity
        self.request_id = 2
        self.requests = torch.tensor([2], dtype=torch.int32, device=device)
        pages = capacity // 64
        # Nonmonotonic physical pages exercise full-slot -> compressed-slot mapping.
        physical = torch.arange(1, pages + 1, device=device).flip(0)
        slots = (physical[:, None] * 64 + torch.arange(64, device=device)).flatten()
        self.table = torch.zeros((6, capacity), dtype=torch.int32, device=device)
        self.table[2].copy_(slots)
        self.pages = physical[None].to(torch.int32)
        self.state = ai.bind_state(
            self.indexer,
            torch.zeros((6 * 8, 1, 128), dtype=torch.bfloat16, device=device),
            torch.zeros((6 * 8, 3), dtype=torch.int64, device=device),
            torch.zeros(
                ((pages + 1) * 16, 1, 128), dtype=torch.bfloat16, device=device
            ),
        )
        self.accepted = torch.empty((0, 640), dtype=torch.bfloat16, device=device)

    def qsa(self, prefix, count, padding=0):
        logical = torch.arange(prefix, prefix + count, device=self.device)
        return Qwen4ExpQSAMetadata(
            block_tables=self.pages,
            slot_mapping=torch.cat(
                (
                    self.table[self.request_id, logical].long(),
                    torch.full((padding,), -1, dtype=torch.int64, device=self.device),
                )
            ),
            compressed_slot_mapping=torch.empty(
                count + padding, dtype=torch.int64, device=self.device
            ),
            token_to_req=torch.cat(
                (
                    torch.zeros(count, dtype=torch.int32, device=self.device),
                    torch.full((padding,), -1, dtype=torch.int32, device=self.device),
                )
            ),
            logical_positions=torch.cat(
                (
                    logical,
                    torch.full((padding,), -1, dtype=torch.int64, device=self.device),
                )
            ),
            seq_lens=torch.tensor(
                [prefix + count], dtype=torch.int32, device=self.device
            ),
            max_seq_len=self.capacity,
        )

    def random(self, rows):
        return torch.randn((rows, 640), dtype=torch.bfloat16, device=self.device)

    def prefill(self, count):
        prefix = len(self.accepted)
        qsa = self.qsa(prefix, count)
        qsa.aiter_indexer = ai.prefill_metadata(
            qsa, self.requests, self.table, (count,), (prefix,)
        )
        current = self.random(count)
        out = ai.select(
            self.indexer,
            self.state,
            qsa.aiter_indexer,
            current,
            positions(qsa.logical_positions),
        )
        history = torch.cat((self.accepted, current))
        self.check(out, history, prefix, count)
        self.accepted = history
        return current, qsa, out

    def check(self, output, history, prefix, count, padding=0):
        n = len(history)
        group_count = n // 4
        raw = history[: group_count * 4, 512:].float().reshape(group_count, 4, 128)
        pooled = raw.mean(1).to(torch.bfloat16)
        starts = torch.arange(0, group_count * 4, 4, device=self.device)
        keys = rope(
            norm(pooled, self.indexer.k_layernorm.weight)[:, None],
            positions(starts),
            self.indexer.rotary_emb,
        )[:, 0]
        actual_keys = self.state.compressed[
            (self.table[self.request_id, starts] // 4).long(), 0
        ]
        torch.testing.assert_close(actual_keys, keys, atol=0.015625, rtol=0.008)
        query = norm(
            history[prefix : prefix + count, :512].reshape(count, 4, 128),
            self.indexer.q_layernorm.weight,
        )
        query = rope(
            query,
            positions(torch.arange(prefix, prefix + count, device=self.device)),
            self.indexer.rotary_emb,
        )
        for row in range(count):
            visible = prefix + row + 1
            groups = visible // 4
            chosen = min(512, groups)
            ids = output[row, : chosen * 4 : 4].long() // 4
            assert ids.unique().numel() == chosen
            assert bool(((ids >= 0) & (ids < groups)).all())
            expanded = (
                ids[:, None] * 4 + torch.arange(4, device=self.device)
            ).flatten()
            assert torch.equal(output[row, : chosen * 4], expanded)
            tail = torch.arange(groups * 4, visible, device=self.device)
            assert torch.equal(
                output[row, chosen * 4 : chosen * 4 + tail.numel()], tail
            )
            assert bool((output[row, chosen * 4 + tail.numel() :] == -1).all())
            if groups > 512:
                scores = (query[row].double() @ keys[:groups].double().T).relu().sum(
                    0
                ) / math.sqrt(128)
                selected = torch.zeros(groups, dtype=torch.bool, device=self.device)
                selected[ids] = True
                gap = scores[~selected].max() - scores[selected].min()
                assert float(gap / scores.abs().max().clamp_min(1e-30)) < 0.002
        if padding:
            assert bool((output[count:] == -1).all())


@pytest.mark.parametrize("yarn", (False, True))
def test_prefill_chunk_and_decode_reference(device, yarn):
    torch.manual_seed(11)
    h = History(device, yarn=yarn)
    h.prefill(2048)
    h.prefill(7)
    for _ in range(5):
        prefix = len(h.accepted)
        qsa = h.qsa(prefix, 1)
        md = ai.decode_metadata(qsa, h.requests, verify=False)
        current = h.random(1)
        out = ai.select(
            h.indexer, h.state, md, current, positions(qsa.logical_positions)
        )
        h.accepted = torch.cat((h.accepted, current))
        h.check(out, h.accepted, prefix, 1)


@pytest.mark.parametrize("prefix", (5, 6, 7, 8))
@pytest.mark.parametrize("accepted", (1, 2, 3, 4))
def test_verify_partial_acceptance_preserves_pending_keys(device, prefix, accepted):
    torch.manual_seed(prefix * 10 + accepted)
    h = History(device)
    h.prefill(prefix)
    for width, take in ((4, accepted), (4, 2), (1, 1)):
        prefix = len(h.accepted)
        qsa = h.qsa(prefix, width)
        md = ai.decode_metadata(qsa, h.requests, verify=width > 1)
        current = h.random(width)
        out = ai.select(
            h.indexer, h.state, md, current, positions(qsa.logical_positions)
        )
        history = torch.cat((h.accepted, current))
        h.check(out, history, prefix, width)
        h.accepted = history[: prefix + take]


def test_verify_graph_replay_updates_metadata_and_padding(device):
    h = History(device)
    h.prefill(7)
    qsa = h.qsa(7, 4, padding=1)
    md = ai.DecodeMetadata.allocate(5, h.pages.shape[1], device)
    ai.decode_metadata(qsa, h.requests, verify=True, out=md)
    md.verify = True
    current = h.random(5)
    coords = positions(torch.tensor([7, 8, 9, 10, 0], device=device))
    warm = ai.select(h.indexer, h.state, md, current, coords)
    h.check(warm, torch.cat((h.accepted, current[:4])), 7, 4, padding=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ai.select(h.indexer, h.state, md, current, coords)
    h.accepted = torch.cat((h.accepted, current[:2].clone()))
    addresses = (md.state_slots.data_ptr(), md.page_table.data_ptr())
    qsa = h.qsa(9, 4, padding=1)
    ai.decode_metadata(qsa, h.requests, verify=True, out=md)
    current.copy_(h.random(5))
    coords.copy_(positions(torch.tensor([9, 10, 11, 12, 0], device=device)))
    graph.replay()
    h.check(out, torch.cat((h.accepted, current[:4])), 9, 4, padding=1)
    assert addresses == (md.state_slots.data_ptr(), md.page_table.data_ptr())


def test_request_slot_reuse_and_aligned_prefix_hit(device):
    h = History(device)
    h.prefill(71)
    # A different request reuses the completed first page and its compressed keys.
    h.table[3].copy_(h.table[2])
    h.requests.fill_(3)
    h.request_id = 3
    h.table[2].zero_()
    h.accepted = h.accepted[:64]
    current = h.random(5)
    qsa = h.qsa(64, 5)
    md = ai.prefill_metadata(qsa, h.requests, h.table, (5,), (64,))
    out = ai.select(h.indexer, h.state, md, current, positions(qsa.logical_positions))
    h.accepted = torch.cat((h.accepted, current))
    h.check(out, h.accepted, 64, 5)
    # Reuse the request slot again without a prefix; stale ring entries are inert.
    h.accepted = h.accepted[:0]
    h.prefill(3)
    current = h.random(1)
    qsa = h.qsa(3, 1)
    out = ai.select(
        h.indexer,
        h.state,
        ai.decode_metadata(qsa, h.requests, verify=False),
        current,
        positions(qsa.logical_positions),
    )
    h.check(out, torch.cat((h.accepted, current)), 3, 1)


@pytest.mark.parametrize("tp", (2, 4))
@pytest.mark.parametrize("width", (2051, 4099))
def test_hc_sp_keeps_complete_indexer_replicated(device, monkeypatch, tp, width):
    monkeypatch.setenv("ATOM_QSA_AITER_SPLIT_INDEXER", "0")
    h = History(device)
    count = 2055
    qsa = h.qsa(0, count)
    qsa.aiter_indexer = ai.prefill_metadata(qsa, h.requests, h.table, (count,), (0,))
    layer = SimpleNamespace(indexer=h.indexer, aiter_indexer_state=h.state)
    current = h.random(count)
    coords = positions(qsa.logical_positions)
    buffer = torch.full((count, width), -99, dtype=torch.int32, device=device)

    def unexpected(*args, **kwargs):
        raise AssertionError("HC SP must not introduce indexer communication")

    monkeypatch.setattr(ai, "_indexer_tp_group", unexpected)
    rows = SimpleNamespace(
        start=math.ceil(count / tp),
        chunk=math.ceil(count / tp),
        num_tokens=count,
        gather=unexpected,
    )
    prefill, decode = ai._apis()
    ranges = []

    def checked_prefill(*args, **kwargs):
        ranges.append(kwargs["row_range"])
        if width == 2051:
            assert kwargs["out"].data_ptr() == buffer.data_ptr()
        return prefill(*args, **kwargs)

    monkeypatch.setattr(ai, "_apis", lambda: (checked_prefill, decode))
    out = ai.select_tokens(layer, qsa, current, coords, rows=rows, out=buffer)
    assert ranges == [(0, count)]
    h.check(out, current, 0, count)
    assert out.data_ptr() == buffer.data_ptr()
    assert bool((buffer[:, 2051:] == -99).all())


@pytest.mark.parametrize(
    "seq,extend,expected",
    (
        (12000, 12000, False),
        (1048576, 1024, False),
        (132092, 2048, False),
        (132096, 2048, True),
        (262140, 262140, False),
        (262144, 262144, True),
    ),
)
def test_indexer_split_cost_gate(seq, extend, expected):
    assert ai._worth_splitting((seq,), (extend,)) is expected


def test_indexer_split_policy_is_independent_and_eager_only(monkeypatch):
    metadata = object.__new__(ai.PrefillMetadata)
    metadata.seq_lens = (132096,)
    metadata.extend_lens = (2048,)
    group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(ai, "_indexer_tp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("ATOM_QSA_AITER_SPLIT_INDEXER", "0")
    assert ai._prefill_split_group(metadata) is None
    monkeypatch.setenv("ATOM_QSA_AITER_SPLIT_INDEXER", "1")
    assert ai._prefill_split_group(metadata) is group
    metadata.seq_lens = metadata.extend_lens = (12000,)
    assert ai._prefill_split_group(metadata) is None
    metadata.seq_lens, metadata.extend_lens = (132096,), (2048,)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert ai._prefill_split_group(metadata) is None
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ai._prefill_split_group(metadata) is None


@pytest.mark.parametrize("tp", (2, 4))
@pytest.mark.parametrize("count", (2055, 2056))
def test_opt_in_indexer_split_gathers_expanded_tokens(device, monkeypatch, tp, count):
    monkeypatch.setenv("ATOM_QSA_AITER_SPLIT_INDEXER", "1")
    # Exercise the split on small tensors; the production threshold is checked above.
    monkeypatch.setattr(ai, "_worth_splitting", lambda *args: True)
    h = History(device)
    qsa = h.qsa(0, count)
    qsa.aiter_indexer = ai.prefill_metadata(qsa, h.requests, h.table, (count,), (0,))
    current = h.random(count)
    coords = positions(qsa.logical_positions)
    expected = ai.select(h.indexer, h.state, qsa.aiter_indexer, current, coords)
    layer = SimpleNamespace(indexer=h.indexer, aiter_indexer_state=h.state)
    share = math.ceil(count / tp)
    buffer = torch.full((count, 2051), -99, dtype=torch.int32, device=device)
    calls = []
    for rank in range(tp):

        def gather(output, local, rank=rank):
            first, end = rank * share, min((rank + 1) * share, count)
            assert local.shape == (share, 2051) and local.dtype == torch.int32
            assert local.data_ptr() == output.data_ptr() + first * 2051 * 4
            assert torch.equal(local[: end - first], expected[first:end])
            output[:count].copy_(expected)
            calls.append(rank)

        group = SimpleNamespace(
            world_size=tp,
            rank_in_group=rank,
            _pynccl_comm=lambda dtype, gather=gather: SimpleNamespace(
                all_gather=gather
            ),
        )
        monkeypatch.setattr(ai, "_indexer_tp_group", lambda group=group: group)
        # No HC rows are supplied: the indexer policy can split independently.
        out = ai.select_tokens(layer, qsa, current, coords, out=buffer)
        assert out.data_ptr() == buffer.data_ptr()
        assert torch.equal(out, expected)
    assert calls == list(range(tp))


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.int32))
def test_hc_custom_collective_gate(device, monkeypatch, enabled, dtype):
    from atom.models.qwen4_exp import _SequenceParallel

    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_CUSTOM_COMM", str(int(enabled)))
    custom = SimpleNamespace(
        disabled=False,
        should_custom_ag=lambda x: True,
        should_custom_rs=lambda x, dim: True,
    )
    calls = []
    sp = object.__new__(_SequenceParallel)
    sp.num_tokens, sp.chunk, sp.pad, sp.sdma = 8, 4, 0, None
    sp.group = SimpleNamespace(
        device_communicator=SimpleNamespace(ca_comm=custom),
        all_gather=lambda x, use_custom, dim: calls.append(("ag", use_custom)) or x,
        reduce_scatter_tensor=lambda x, use_custom, dim: calls.append(
            ("rs", use_custom)
        )
        or x,
    )
    x = torch.zeros((4, 2560), device=device, dtype=dtype)
    sp.gather(x)
    sp.scatter(torch.cat((x, x)))
    expected = enabled and dtype == torch.bfloat16
    assert calls == [("ag", expected), ("rs", expected)]
    custom.disabled = True
    assert not sp._custom_comm(x, gather=True)
    custom.disabled = False
    custom.should_custom_ag = lambda x: False
    custom.should_custom_rs = lambda x, dim: False
    assert not sp._custom_comm(x, gather=True)
    assert not sp._custom_comm(x, gather=False)


@pytest.mark.parametrize(
    "count,padding,width",
    ((2055, 0, 2051), (5, 3, 2051), (0, 8, 2051), (1, 0, 4099), (7, 0, 4099)),
)
def test_prefill_uses_attention_output_storage(
    device, monkeypatch, count, padding, width
):
    h = History(device)
    total = count + padding
    qsa = h.qsa(0, count, padding=padding)
    qsa.aiter_indexer = ai.prefill_metadata(qsa, h.requests, h.table, (count,), (0,))
    layer = SimpleNamespace(indexer=h.indexer, aiter_indexer_state=h.state)
    current = h.random(total)
    coords = positions(torch.tensor([*range(count), *([0] * padding)], device=device))
    buffer = torch.full((total, width), -99, dtype=torch.int32, device=device)
    direct = buffer[:, :2051].is_contiguous()
    prefill, decode = ai._apis()
    destinations = []

    def checked_prefill(*args, **kwargs):
        destinations.append(kwargs["out"].data_ptr())
        return prefill(*args, **kwargs)

    monkeypatch.setattr(ai, "_apis", lambda: (checked_prefill, decode))
    original_copy = torch.Tensor.copy_

    def copy_(dst, src, *args, **kwargs):
        if direct and dst.data_ptr() == buffer.data_ptr():
            raise AssertionError(
                "Contiguous attention output must be written by AITER directly"
            )
        return original_copy(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    out = ai.select_tokens(layer, qsa, current, coords, out=buffer)
    h.check(out, current[:count], 0, count, padding=padding)
    assert out.data_ptr() == buffer.data_ptr()
    assert bool((buffer[:, 2051:] == -99).all())
    if count:
        assert len(destinations) == 1
        assert (destinations[0] == buffer.data_ptr()) == direct
    else:
        assert not destinations


def test_prefill_output_mutation_survives_inductor(device):
    h = History(device)
    qsa = h.qsa(0, 5, padding=3)
    qsa.aiter_indexer = ai.prefill_metadata(qsa, h.requests, h.table, (5,), (0,))
    layer = SimpleNamespace(indexer=h.indexer, aiter_indexer_state=h.state)
    coords = positions(torch.tensor([0, 1, 2, 3, 4, 0, 0, 0], device=device))
    current = h.random(8)
    buffer = torch.full((8, 2051), -99, dtype=torch.int32, device=device)
    compiled = torch.compile(
        lambda qk, out: ai.select_tokens(layer, qsa, qk, coords, out=out),
        backend="inductor",
        fullgraph=True,
        options={"triton.cudagraphs": False},
    )
    for _ in range(2):
        buffer.fill_(-99)
        out = compiled(current, buffer)
        assert out.data_ptr() == buffer.data_ptr()
        h.check(out, current[:5], 0, 5, padding=3)
        current.neg_()
    schema = str(torch.ops.aiter.atom_qsa_prefill_indexer.default._schema)
    assert "!) out" in schema
    assert schema.endswith("-> ()")


def test_prefill_output_buffer_graph_replay(device):
    h = History(device)
    qsa = h.qsa(0, 7, padding=1)
    qsa.aiter_indexer = ai.prefill_metadata(qsa, h.requests, h.table, (7,), (0,))
    layer = SimpleNamespace(indexer=h.indexer, aiter_indexer_state=h.state)
    coords = positions(torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], device=device))
    current = h.random(8)
    buffer = torch.full((8, 2051), -99, dtype=torch.int32, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ai.select_tokens(layer, qsa, current, coords, out=buffer)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = ai.select_tokens(layer, qsa, current, coords, out=buffer)
    torch.cuda.current_stream().wait_stream(stream)
    buffer.fill_(-99)
    current.neg_()
    graph.replay()
    assert out.data_ptr() == buffer.data_ptr()
    h.check(out, current[:7], 0, 7, padding=1)


def test_compile_keeps_complete_indexer_as_mutating_operator(device):
    h = History(device)
    h.prefill(7)
    qsa = h.qsa(7, 4)
    md = ai.decode_metadata(qsa, h.requests, verify=True)
    coords = positions(qsa.logical_positions)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(
        lambda qk: ai.select(h.indexer, h.state, md, qk, coords),
        backend=backend,
        fullgraph=True,
    )
    current = h.random(4)
    out = compiled(current)
    h.check(out, torch.cat((h.accepted, current)), 7, 4)
    assert any(
        "atom_qsa_decode_indexer" in str(node.target)
        for graph in graphs
        for node in graph.graph.nodes
    )
    schema = str(torch.ops.aiter.atom_qsa_decode_indexer.default._schema)
    assert (
        "!) key_state" in schema
        and "!) rope_state" in schema
        and "!) compressed" in schema
    )


@pytest.mark.parametrize("count", (0, 5))
def test_prefill_padding_is_inert(device, count):
    h = History(device)
    qsa = h.qsa(0, count, padding=8 - count)
    md = ai.prefill_metadata(qsa, h.requests, h.table, (count,), (0,))
    current = h.random(8)
    coords = positions(
        torch.tensor([*range(count), *([0] * (8 - count))], device=device)
    )
    out = ai.select(h.indexer, h.state, md, current, coords)
    h.check(out, current[:count], 0, count, padding=8 - count)


def test_prefill_layout_reuse_refreshes_request_addresses(device):
    """Reusing a length layout must never reuse another request's cache slots."""
    queries, prefixes = (5, 0, 8), (0, 64, 16)
    logical = torch.tensor([0, 1, 2, 3, 4, *range(16, 24)], device=device)
    owners = torch.tensor([0] * 5 + [2] * 8, dtype=torch.int32, device=device)
    table = torch.arange(64, 64 + 8 * 256, dtype=torch.int32, device=device).view(
        8, 256
    )

    def build(requests, table):
        ids = torch.tensor(requests, dtype=torch.int32, device=device)
        slots = table[ids[owners.long()].long(), logical].long()
        qsa = SimpleNamespace(
            slot_mapping=slots, logical_positions=logical, token_to_req=owners
        )
        return ai.prefill_metadata(qsa, ids, table, queries, prefixes), slots

    first, slots0 = build([2, 0, 5], table)
    second, slots1 = build([4, 0, 1], table + 2048)
    for md, slots, request in ((first, slots0, 2), (second, slots1, 4)):
        assert md.member_rows.tolist() == [0, 5, 9]
        assert md.group_sequences.tolist() == [0, 2, 2]
        assert md.group_ends.tolist() == [3, 19, 23]
        torch.testing.assert_close(md.write_locs, (slots[[3, 8, 12]] // 4).int())
        assert md.state_slots.tolist() == [0, 1, 2, 3, request * 8 + 4, *range(8)]
    assert first.member_rows.data_ptr() == second.member_rows.data_ptr()
    assert not torch.equal(first.token_slot_table, second.token_slot_table)
    assert not torch.equal(first.write_locs, second.write_locs)
    # Eviction may release the cache's reference, not a live forward's views.
    for n in range(20, 32):
        ai._prefill_group_layout(
            (n,), (0,), device, torch.cuda.current_stream().cuda_stream
        )
    assert ai._prefill_group_layout.cache_info().currsize <= 8
    assert first.member_rows.tolist() == [0, 5, 9]
    assert first.group_ends.tolist() == [3, 19, 23]


def test_prefill_layout_upload_is_private_to_its_stream(device):
    current = torch.cuda.current_stream(device)
    a = ai._prefill_group_layout((7,), (64,), device, current.cuda_stream)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        b = ai._prefill_group_layout((7,), (64,), device, stream.cuda_stream)
    current.wait_stream(stream)
    assert a[1].data_ptr() != b[1].data_ptr()
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize(
    "prefix,count,padding", [(0, 7, 1), (64, 257, 3), (64, 2053, 3)]
)
def test_complete_indexer_feeds_padded_flydsl_attention(
    device, monkeypatch, prefix, count, padding
):
    from atom.model_ops.qwen4_exp import qsa_attention as qa
    from atom.model_ops.qwen4_exp.ops.qsa import qsa_sparse_paged_gqa
    from atom.plugin.sglang.qwen4_exp_bridge import _flydsl_prefill_layout

    monkeypatch.setenv("ATOM_QSA_FLYDSL_ATTN", "1")
    monkeypatch.setenv("ATOM_QSA_AITER_SPLIT_INDEXER", "0")
    h = History(device)
    if prefix:
        h.prefill(prefix)
    total = count + padding
    qsa = h.qsa(prefix, count, padding)
    qsa.aiter_indexer = ai.prefill_metadata(
        qsa, h.requests, h.table, (count,), (prefix,)
    )
    batch = SimpleNamespace(
        extend_seq_lens_cpu=(count,), seq_lens_cpu=(prefix + count,)
    )
    qsa.host_lens, qsa.context_slots = _flydsl_prefill_layout(
        batch, 1, total, h.pages, 64
    )
    pages = h.capacity // 64 + 1
    k = torch.randn(pages, 64, 1, 256, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    layer = SimpleNamespace(
        indexer=h.indexer,
        aiter_indexer_state=h.state,
        k_cache=k,
        v_cache=v,
        compressed_key_cache=h.state.compressed.view(pages, 16, 1, 128),
        k_scale_cache=None,
        num_heads=12,
        num_kv_heads=1,
        head_dim=256,
        scaling=1 / 16,
    )
    query = torch.randn(total, 12, 256, dtype=torch.bfloat16, device=device)
    query[count:].fill_(float("nan"))
    plan = qa._FlyDSLPrefill.of(layer, query, qsa)
    assert plan.ready and plan.live_rows == count
    buffer = plan.selection_out(device)
    coords = positions(qsa.logical_positions.clamp_min(0))
    selected = ai.select_tokens(layer, qsa, h.random(total), coords, out=buffer)
    assert selected.data_ptr() == buffer.data_ptr()
    assert bool((selected[count:] == -1).all())
    slots = qsa.slot_mapping[:count]
    result = qa.Qwen4ExpAttention._flydsl_attention(
        layer, query, k.flatten(0, 1)[slots], v.flatten(0, 1)[slots], plan, qsa
    )
    expected = qsa_sparse_paged_gqa(
        query[:count],
        k,
        v,
        selected[:count],
        h.pages,
        qsa.token_to_req[:count],
        softmax_scale=layer.scaling,
        num_decode_requests=None,
    )
    torch.testing.assert_close(result[:count], expected, atol=1.6e-2, rtol=1.6e-2)
    assert result.shape == query.shape and bool((result[count:] == 0).all())


def test_bridge_refreshes_complete_indexer_graph_metadata(device, monkeypatch):
    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    monkeypatch.setenv("ATOM_QSA_AITER_INDEXER", "1")
    h = History(device)
    h.prefill(7)
    graph = bridge._Qwen4ExpDecodeGraphBuffers()
    graph.allocate_once(
        max_bs=2, max_tokens=8, max_pages=h.pages.shape[1], device=device
    )
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([2, 0], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([7, 0], dtype=torch.int32, device=device),
        out_cache_loc=h.table[2, 7:11].long(),
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
        spec_info=SimpleNamespace(draft_token_num=4),
    )
    logical = torch.tensor([7, 8, 9, 10, 0, 0, 0, 0], device=device)
    qsa = bridge._fill_qsa_like_native(
        forward_batch=batch,
        positions=logical,
        pool=SimpleNamespace(req_to_token=h.table),
        block_size=64,
        compress_ratio=4,
        live_bs=1,
        bs=2,
        num_tokens=8,
        indexer_budget=2048,
        ctx_len=h.capacity,
        buffers=graph,
    )
    md = qsa.aiter_indexer
    assert md.verify
    assert md.page_table.data_ptr() == graph.aiter_indexer.page_table.data_ptr()
    assert md.state_slots.tolist() == [23, 16, 17, 18, 0, 0, 0, 0]
    assert md.seq_lens.tolist() == [8, 9, 10, 11, 0, 0, 0, 0]
    current = h.random(8)
    out = ai.select(h.indexer, h.state, md, current, positions(logical))
    h.check(out, torch.cat((h.accepted, current[:4])), 7, 4, padding=4)


def test_mixed_requests_keep_distinct_rings_and_compressed_pages(device):
    h = History(device)
    h.table[5].copy_(torch.arange(64, 64 + h.capacity, device=device))
    requests = torch.tensor([2, 1, 5], dtype=torch.int32, device=device)
    current = h.random(17)
    logical = torch.cat(
        (torch.arange(7, device=device), torch.arange(10, device=device))
    )
    qsa = Qwen4ExpQSAMetadata(
        block_tables=h.table[requests.long(), ::64] // 64,
        slot_mapping=torch.cat((h.table[2, :7], h.table[5, :10])).long(),
        compressed_slot_mapping=torch.empty(17, dtype=torch.int64, device=device),
        token_to_req=torch.tensor([0] * 7 + [2] * 10, dtype=torch.int32, device=device),
        logical_positions=logical,
        seq_lens=torch.tensor([7, 0, 10], dtype=torch.int32, device=device),
        max_seq_len=h.capacity,
    )
    md = ai.prefill_metadata(qsa, requests, h.table, (7, 0, 10), (0, 0, 0))
    out = ai.select(h.indexer, h.state, md, current, positions(logical))
    h.check(out[:7], current[:7], 0, 7)
    h.request_id = 5
    h.check(out[7:], current[7:], 0, 10)
    requests = requests[[0, 2]]
    next_qk = h.random(8)
    logical = torch.cat(
        (torch.arange(7, 11, device=device), torch.arange(10, 14, device=device))
    )
    qsa = Qwen4ExpQSAMetadata(
        block_tables=h.table[requests.long(), ::64] // 64,
        slot_mapping=torch.cat((h.table[2, 7:11], h.table[5, 10:14])).long(),
        compressed_slot_mapping=torch.empty(8, dtype=torch.int64, device=device),
        token_to_req=torch.tensor([0] * 4 + [1] * 4, dtype=torch.int32, device=device),
        logical_positions=logical,
        seq_lens=torch.tensor([11, 14], dtype=torch.int32, device=device),
        max_seq_len=h.capacity,
    )
    md = ai.decode_metadata(qsa, requests, verify=True)
    out = ai.select(h.indexer, h.state, md, next_qk, positions(logical))
    h.request_id = 2
    h.check(out[:4], torch.cat((current[:7], next_qk[:4])), 7, 4)
    h.request_id = 5
    h.check(out[4:], torch.cat((current[7:], next_qk[4:])), 10, 4)
