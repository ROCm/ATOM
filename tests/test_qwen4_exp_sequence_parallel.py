# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next sequence-parallel HC streams, on CPU with simulated TP ranks.

The real QSA token selection, row-sharded on the GPU, is
tests/gpu/test_qwen4_exp_sequence_parallel.py."""

import itertools
from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from qwen4_exp_sequence_parallel_helpers import simulated_ranks

qwen4_exp = qwen4_exp_mtp = tp_rows = None


@pytest.fixture(scope="module", autouse=True)
def _qwen_models():
    """Use real model code on the CPU lane, stubbing only AITER / Triton."""
    global qwen4_exp, qwen4_exp_mtp, tp_rows
    with atom_without_aiter() as load:
        qwen4_exp = load("atom.models.qwen4_exp")
        qwen4_exp_mtp = load("atom.models.qwen4_exp_mtp")
        tp_rows = load("atom.distributed.tp_rows")
        yield


@pytest.fixture
def ranks(monkeypatch):
    """`ranks(world, fn)` runs `fn(rank)` on `world` simulated TP ranks; outside
    `ranks` the TP world size is 1."""
    return simulated_ranks(monkeypatch, qwen4_exp, tp_rows)


@pytest.mark.parametrize("trailing", [(6,), (3, 4)], ids=["2d", "3d"])
@pytest.mark.parametrize("world,tokens", [(2, 8), (4, 8), (4, 10), (4, 1027)])
def test_shard_gather_round_trip_drops_padding(ranks, world, tokens, trailing):
    full = torch.randn(tokens, *trailing)

    def on_rank(rank):
        sp = qwen4_exp._SequenceParallel(tokens, world, rank)
        local = sp.shard(full)
        assert local.shape[0] == -(-tokens // world)
        start = rank * local.shape[0]
        real = max(0, min(local.shape[0], tokens - start))
        assert torch.equal(local[:real], full[start : start + real])
        if real < local.shape[0]:
            # Only the local rows are copied, not the whole padded tensor.
            nbytes = local.untyped_storage().nbytes()
            assert nbytes == local.numel() * local.element_size()
        assert not local[real:].any(), "padded rows must be zero"
        return sp.gather(local)

    for gathered in ranks(world, on_rank):
        assert torch.equal(gathered, full)


@pytest.mark.parametrize("trailing", [(5,), (2, 3)], ids=["2d", "3d"])
@pytest.mark.parametrize("world,tokens", [(2, 8), (4, 10), (4, 1027)])
def test_scatter_sums_partials_into_local_rows(ranks, world, tokens, trailing):
    partials = torch.randn(world, tokens, *trailing, dtype=torch.float64)
    total = partials.sum(0)

    def on_rank(rank):
        sp = qwen4_exp._SequenceParallel(tokens, world, rank)
        summed = sp.scatter(partials[rank])
        start = rank * sp.chunk
        real = max(0, min(sp.chunk, tokens - start))
        torch.testing.assert_close(summed[:real], total[start : start + real])
        assert not summed[real:].any()
        return sp.gather(summed)

    for gathered in ranks(world, on_rank):
        torch.testing.assert_close(gathered, total)


class _RecordingCustomCommunicator:
    """Shape-only eligibility stand-in; records the exact dispatched tensor."""

    def __init__(self, ag_max_size=256 * 1024**2, rs_max_size=64 * 1024**2):
        self.disabled = False
        self.ag_max_size = ag_max_size
        self.rs_max_size = rs_max_size
        self.queries = []

    def should_custom_ag(self, x):
        assert not self.disabled and x.is_contiguous()
        self.queries.append(("all_gather", x, 0))
        return 0 < x.numel() * x.element_size() <= self.ag_max_size

    def should_custom_rs(self, x, dim):
        assert not self.disabled and x.is_contiguous() and dim == 0
        assert x.shape[0] % 2 == 0
        self.queries.append(("reduce_scatter", x, dim))
        return 0 < x.numel() * x.element_size() <= self.rs_max_size


class _RecordingGroup:
    """One TP rank of two whose peer holds the same rows; records each
    collective it is asked for."""

    def __init__(self):
        self.calls = []
        self.inputs = []
        self.device_communicator = SimpleNamespace(
            ca_comm=_RecordingCustomCommunicator()
        )

    def all_gather(self, x, use_custom=False, dim=0):
        self.calls.append(("all_gather", x.dtype, use_custom, dim))
        self.inputs.append(x)
        return torch.cat([x, x])

    def reduce_scatter_tensor(self, x, use_custom=True, dim=0):
        self.calls.append(("reduce_scatter", x.dtype, use_custom, dim))
        self.inputs.append(x)
        return 2 * x[: x.shape[0] // 2]


@pytest.mark.parametrize(
    "enabled,communicator,use_custom",
    [
        (True, "enabled", True),
        (False, "enabled", False),
        (True, "no_device", False),
        (True, "no_custom", False),
        (True, "disabled", False),
    ],
)
def test_collectives_honor_custom_availability(
    monkeypatch, enabled, communicator, use_custom
):
    """BF16 streams, int32 QSA groups and BF16 partial sums share one gate,
    including the operator's opt-out and unavailable custom communicators."""
    group = _RecordingGroup()
    if communicator == "no_device":
        group.device_communicator = None
    elif communicator == "no_custom":
        group.device_communicator.ca_comm = None
    elif communicator == "disabled":
        group.device_communicator.ca_comm.disabled = True
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", str(int(enabled)))
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    sp = qwen4_exp._SequenceParallel(7, 2, 0)
    # The per-forward object binds availability once, before tensor queries.
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", str(int(not enabled)))
    mixed = torch.randn(4, 3, dtype=torch.bfloat16)
    assert torch.equal(sp.gather(mixed), torch.cat([mixed, mixed])[:7])
    groups = torch.arange(4, dtype=torch.int32)
    assert torch.equal(sp.gather(groups), torch.cat([groups, groups])[:7])
    partial = torch.ones(7, 2, dtype=torch.bfloat16)
    assert torch.equal(sp.scatter(partial), torch.full_like(partial[:4], 2.0))
    assert group.calls == [
        ("all_gather", torch.bfloat16, use_custom, 0),
        ("all_gather", torch.int32, use_custom, 0),
        ("reduce_scatter", torch.bfloat16, use_custom, 0),
    ]


def test_collectives_query_each_contiguous_tensor(monkeypatch):
    group = _RecordingGroup()
    ca = group.device_communicator.ca_comm
    ca.ag_max_size = ca.rs_max_size = 32
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "1")
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    sp = qwen4_exp._SequenceParallel(7, 2, 0)
    for dtype in (torch.bfloat16, torch.int32):
        local = torch.arange(32, dtype=dtype).view(4, 8)[:, ::2]
        assert not local.is_contiguous()
        assert torch.equal(sp.gather(local), torch.cat([local, local])[:7])
    for width in (2, 3):
        partial = torch.ones(7, width * 2, dtype=torch.bfloat16)[:, ::2]
        assert torch.equal(sp.scatter(partial), 2 * partial[:4])
    assert [call[2] for call in group.calls] == [True, False, True, False]
    assert len(ca.queries) == 4
    for (name, queried, dim), dispatched, call in zip(
        ca.queries, group.inputs, group.calls, strict=True
    ):
        assert queried is dispatched and queried.is_contiguous()
        assert name == call[0] and dim == 0
    assert all(x.shape[0] == 8 and not x[-1].any() for x in group.inputs[2:])


@pytest.mark.parametrize(
    "rows,max_size,use_custom",
    [(13107, 256 * 1024**2, True), (13108, 256 * 1024**2, False), (1, 0, False)],
)
def test_all_gather_size_cutoff(monkeypatch, rows, max_size, use_custom):
    """HC-width shapes around a 256 MiB per-rank cap, including AG disabled.

    Meta tensors test routing without allocating a large registered buffer.
    """
    group = _RecordingGroup()
    ca = group.device_communicator.ca_comm
    ca.ag_max_size = max_size
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "1")
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    sp = qwen4_exp._SequenceParallel(2 * rows, 2, 0)
    local = torch.empty(rows, 10240, dtype=torch.bfloat16, device="meta")
    assert sp.gather(local).shape == (2 * rows, 10240)
    assert group.calls == [("all_gather", torch.bfloat16, use_custom, 0)]
    assert ca.queries == [("all_gather", local, 0)]


@pytest.mark.parametrize(
    "tokens,use_custom", [(13106, True), (13107, False), (13108, False)]
)
def test_reduce_scatter_size_cutoff_includes_padding(monkeypatch, tokens, use_custom):
    """At width 2560, raw T=13107 fits 64 MiB but padded T=13108 does not."""
    group = _RecordingGroup()
    ca = group.device_communicator.ca_comm
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "1")
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    sp = qwen4_exp._SequenceParallel(tokens, 2, 0)
    partial = torch.empty(tokens, 2560, dtype=torch.bfloat16, device="meta")
    assert sp.scatter(partial).shape == (sp.chunk, 2560)
    assert group.calls == [("reduce_scatter", torch.bfloat16, use_custom, 0)]
    assert len(ca.queries) == 1
    name, queried, dim = ca.queries[0]
    assert name == "reduce_scatter" and dim == 0
    assert queried is group.inputs[0] and queried.shape == (2 * sp.chunk, 2560)


def test_collectives_keep_simulated_tp_shims(monkeypatch):
    """A single physical rank has no communicator; the real simulated-TP
    methods must still zero-fill absent ranks and return the local sum."""
    from atom.distributed.simulated_tp import _patch_group

    group = _RecordingGroup()
    group.device_communicator = None
    group.device_group = None
    group.rank_in_group = 0
    _patch_group(group, logical=4, physical=1)
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "1")
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    sp = qwen4_exp._SequenceParallel(7, 4, 0)
    local = torch.arange(6, dtype=torch.int32).view(2, 3)
    expected = torch.cat([local, torch.zeros(5, 3, dtype=torch.int32)])
    assert torch.equal(sp.gather(local), expected)
    partial = torch.arange(21, dtype=torch.float32).view(7, 3)
    assert torch.equal(sp.scatter(partial), partial[:2])
    assert group.calls == []


def _fake_pending_reduce_scatter(summed, bounds):
    """Build the real subtype after the CPU fixture has imported the models."""

    class _FakePendingReduceScatter(qwen4_exp.PendingReduceScatter):
        def __init__(self, summed, bounds):
            self.bounds, self._summed = bounds, summed

        def chunks(self):
            for r0, r1 in itertools.pairwise(self.bounds):
                yield r0, r1, self._summed[r0:r1]

    return _FakePendingReduceScatter(summed, bounds)


class _FakeAllGatherWriter:
    """Checks that the pushed ranges tile this rank's rows as announced. Before
    `wait()` the peers' rows of a `finish(wait=False)` result are NaN."""

    def __init__(self, local_rows, num_tokens, pushes, hidden, events=None):
        self.buf = torch.full((local_rows, hidden), float("nan"), dtype=torch.float64)
        self.num_tokens, self.pushes, self.pushed = num_tokens, pushes, []
        self.events = events if events is not None else []
        self._full = self._out = None

    def rows(self, r0, r1):
        return self.buf[r0:r1]

    def push(self, r0, r1):
        self.pushed.append((r0, r1))

    def finish(self, *, wait=True):
        assert len(self.pushed) == self.pushes
        assert all(a < b for a, b in self.pushed)
        assert all(b0 == a1 for (_, b0), (a1, _) in itertools.pairwise(self.pushed))
        assert self.pushed[0][0] == 0 and self.pushed[-1][1] == self.buf.shape[0]
        # The fake SDMA writer reuses the CPU collective transport.
        group = tp_rows.get_tp_group()
        self._full = group.all_gather(self.buf, use_custom=True)[: self.num_tokens]
        rank, local = qwen4_exp.get_tensor_model_parallel_rank(), self.buf.shape[0]
        self._out = torch.full_like(self._full, float("nan"))
        own = slice(rank * local, (rank + 1) * local)
        self._out[own] = self._full[own]
        if wait:
            self.wait()
        return self._out

    def wait(self):
        self.events.append(("wait",))
        self._out.copy_(self._full)


class _FakeSdma:
    """`SdmaCollectives` over the simulated TP group."""

    def __init__(self, world, hidden, events=None):
        self.world, self.hidden = world, hidden
        self.events = events if events is not None else []

    def fits(self, local_rows):
        return True

    def reduce_scatter(self, x, local_rows, chunks, num_tokens=None):
        if callable(x):
            # The real call order: every peer's chunks, then this rank's rows.
            rank = qwen4_exp.get_tensor_model_parallel_rank()
            bounds = [local_rows * j // chunks for j in range(chunks + 1)]
            ranges = [
                (owner * local_rows + a, owner * local_rows + b)
                for i in range(1, self.world)
                for owner in [(rank + i) % self.world]
                for a, b in itertools.pairwise(bounds)
            ] + [(rank * local_rows, (rank + 1) * local_rows)]
            parts = {}
            for r0, r1 in ranges:
                r1 = min(r1, num_tokens)
                if r1 > r0:
                    self.events.append(("produce", r0, r1))
                    parts[r0] = x(r0, r1)
            x = torch.cat([parts[r0] for r0 in sorted(parts)])
            assert x.shape[0] == num_tokens
        padding = x.new_zeros(self.world * local_rows - x.shape[0], *x.shape[1:])
        padded = torch.cat((x, padding), dim=0)
        summed = tp_rows.get_tp_group().reduce_scatter_tensor(padded)
        bounds = [local_rows * j // chunks for j in range(chunks + 1)]
        return _fake_pending_reduce_scatter(summed, bounds)

    def all_gather(self, local_rows, num_tokens, pushes):
        return _FakeAllGatherWriter(
            local_rows, num_tokens, pushes, self.hidden, self.events
        )


class _FakeHyperConnection:
    """Per-row stand-in for `Qwen4ExpHyperConnection.mix_fused(_rows)`."""

    hc_count = 2
    block_inject_weight = object()

    def mix_fused(self, streams, pending):
        if pending is not None:
            block, raw = pending
            streams = streams + torch.cat([block * raw[:, :1], block * raw[:, 1:]], 1)
        mixed = streams.view(streams.shape[0], 2, -1).mean(1)
        return mixed, (streams, torch.tanh(streams[:, :2]))

    def mix_fused_rows(self, streams, pending, rows, *, mixed_out, h_out, raw_out):
        if pending is not None:
            pending = (pending[0], pending[1][rows])
        mixed, (h, raw) = self.mix_fused(streams[rows], pending)
        mixed_out.copy_(mixed)
        if pending is not None:
            h_out[rows] = h
        raw_out[rows] = raw


# Per-rank rows 514 / 257 / 1025 (one chunk), 3001 (two) and 4501 (three);
# 2, with a padding-only rank.
@pytest.mark.parametrize("router", [None, "plain", "reusing"])
@pytest.mark.parametrize(
    "world,tokens", [(2, 1027), (4, 1027), (4, 5), (4, 4099), (2, 6001), (2, 9001)]
)
def test_sdma_mix_gather_matches_rccl(ranks, world, tokens, router):
    """Over SDMA, `mix_gather` mixes the reduce-scatter chunk by chunk and
    all-gathers the mixed rows range by range; the result must equal the
    one-shot RCCL path, padded rows included. With a `route`r each rank
    routes only its own mixed rows and gathers the routes with them: they
    must equal routing the gathered rows, bit for bit, also from a router
    that reuses its output buffer (`_ReusingRouter`)."""
    hidden = 6
    torch.manual_seed(0)
    partials = torch.randn(world, tokens, hidden, dtype=torch.float64)
    streams = torch.randn(tokens, 2 * hidden, dtype=torch.float64)
    raw = torch.randn(tokens, 2, dtype=torch.float64)

    def on_rank(rank):
        results = []
        for sdma in (False, True):
            sp = qwen4_exp._SequenceParallel(
                tokens, world, rank, _FakeSdma(world, hidden) if sdma else None
            )
            pending = (sp.scatter(partials[rank]), sp.shard(raw))
            route = None
            if sdma and router is not None:
                route = _ReusingRouter() if router == "reusing" else _route_rows
            mixed, (h, r), *routes = sp.mix_gather(
                _FakeHyperConnection(), sp.shard(streams), pending, route=route
            )
            results.append((mixed, h, r, *routes))
        return results

    for rccl, sdma in ranks(world, on_rank):
        for a, b in zip(rccl, sdma[:3]):
            assert torch.equal(a, b)
        if router is not None:
            (weights, ids), (want_w, want_ids) = sdma[3], _route_rows(rccl[0])
            assert ids.dtype == torch.int32
            assert torch.equal(weights, want_w) and torch.equal(ids, want_ids)


class _FakeProj:
    """A row-wise projection; with `rows_out` it writes `out=` in place, as
    `supports_rows_out` layers do. Reading a row that has not landed fails."""

    def __init__(self, weight, events, rows_out=False):
        self.weight, self.events, self.rows_out = weight, events, rows_out

    def supports_rows_out(self):
        return self.rows_out

    def __call__(self, x, x_scale=None, out=None):
        assert not torch.isnan(x).any(), "read a peer's row before it landed"
        self.events.append(("proj", x.shape[0], out is not None))
        # Row by row, so the result does not depend on how many rows a call has.
        y = (x[:, None, :] * self.weight[None]).sum(-1)
        if x_scale is not None:
            y = y * x_scale
        if out is None:
            return y
        out.copy_(y)
        return out


# Per-rank rows: 514, 257, 2 and 1791 below the projection overlap; 1792 and
# 3001 at TP2 from it; 7500 at TP4, where it is not measured.
@pytest.mark.parametrize("rows_out", [False, True])
@pytest.mark.parametrize(
    "world,tokens",
    [(2, 1027), (4, 1027), (4, 5), (2, 3582), (2, 3584), (2, 6001), (4, 30000)],
)
def test_sdma_sub_layer_projections_match_rccl(ranks, world, tokens, rows_out):
    """Over SDMA the sub-layer's input projection runs on this rank's rows
    before waiting for the peers' (`project_input`), and its output projection
    is produced chunk by chunk, the peers' rows first (`project_scatter`),
    from 1792 rows a rank at TP2; otherwise the output projection runs whole
    before its reduce-scatter. Both must equal the RCCL path, padding-only
    ranks included."""
    # A multiple of 8 wide: `project_input` writes in place only where each
    # row range of the output starts 16-byte aligned.
    hidden, width = 6, 8
    torch.manual_seed(0)
    streams = torch.randn(tokens, 2 * hidden, dtype=torch.float64)
    weight = torch.randn(width, hidden, dtype=torch.float64)
    w_out = torch.randn(world, hidden, width, dtype=torch.float64)
    scale = torch.rand(tokens, 1, dtype=torch.float64)

    def on_rank(rank):
        results = []
        for sdma in (False, True):
            events = []
            sp = qwen4_exp._SequenceParallel(
                tokens, world, rank, _FakeSdma(world, hidden, events) if sdma else None
            )
            mixed, _ = sp.mix_gather(
                _FakeHyperConnection(), sp.shard(streams), None, defer_wait=True
            )
            y = sp.project_input(_FakeProj(weight, events, rows_out), mixed)
            # Later readers of the sub-layer input see every row.
            assert not torch.isnan(mixed).any()
            out = sp.project_scatter(_FakeProj(w_out[rank], events), y, scale)
            if isinstance(out, qwen4_exp.PendingReduceScatter):
                out = out.result()
            results.append((y, out, events))
        return results

    for rank, ((y0, o0, _), (y1, o1, events)) in enumerate(ranks(world, on_rank)):
        assert torch.equal(y0, y1) and torch.equal(o0, o1)
        chunk = -(-tokens // world)
        own = max(0, min(chunk, tokens - rank * chunk))
        wait = events.index(("wait",))
        # This rank's rows before the wait, the peers' after it; in place
        # into the gathered output where the layer can.
        assert [e[1] for e in events[:wait] if e[0] == "proj"] == ([own] if own else [])
        produced = [i for i, e in enumerate(events) if e[0] == "produce"]
        overlap = world == 2 and chunk >= 1792
        assert bool(produced) == overlap
        if overlap:
            inputs = [e for e in events[: produced[0]] if e[0] == "proj"]
            assert inputs and all(e[2] == rows_out for e in inputs)


class _ReusingRouter:
    """`_route_rows` into one buffer reused from row 0 by every call, as
    AITER's fused shared-expert top-k (`topk_meta_rows`) does."""

    def __init__(self):
        self.w = torch.empty(16384, 3)
        self.ids = torch.empty(16384, 2, dtype=torch.int32)

    def __call__(self, rows):
        w, ids = _route_rows(rows)
        n = rows.shape[0]
        self.w[:n], self.ids[:n] = w, ids
        return self.w[:n], self.ids[:n]


def _route_rows(rows):
    """A row-wise stand-in router; one id column has the bits of an f32 NaN."""
    weights = torch.softmax(rows[:, :3].float(), dim=-1)
    ids = torch.stack(
        [
            (rows[:, 0] * 1e4).to(torch.int32),
            torch.full((rows.shape[0],), 0x7FC00123, dtype=torch.int32),
        ],
        dim=1,
    )
    return weights, ids


class _FakeMlp:
    """A routed MoE block whose experts scale each row by its first route
    weight; `routed` records the rows `forward_routed` received."""

    def __init__(self):
        self.routed = []

    def sp_router(self):
        return _route_rows

    def forward_routed(self, hidden_states, weights, ids):
        self.routed.append(hidden_states.shape[0])
        return hidden_states * weights[:, :1].double()

    def __call__(self, hidden_states, reduce_results=True):
        weights, _ = _route_rows(hidden_states)
        return hidden_states * weights[:, :1].double()


# Per-rank rows at TP2: 514 (neither overlap), 1792 (projections only), 2048
# and 3001 (both); 7500 at TP4, where neither is measured.
@pytest.mark.parametrize(
    "world,tokens", [(2, 1027), (2, 3584), (2, 4096), (2, 6001), (4, 30000)]
)
def test_decoder_layer_takes_each_sdma_overlap_from_its_gate(ranks, world, tokens):
    """A fused decoder layer over SDMA defers the attention input's
    all-gather wait to its first projection with the projection overlap, and
    routes each rank's MoE rows under their all-gather with local routing,
    each from its row count at TP2; the result equals the RCCL layer's."""
    hidden = 6
    torch.manual_seed(0)
    streams = torch.randn(tokens, 2 * hidden, dtype=torch.float64)
    w_in = torch.randn(hidden, hidden, dtype=torch.float64)
    w_out = torch.randn(world, hidden, hidden, dtype=torch.float64)

    def on_rank(rank):
        results = []
        for sdma in (False, True):
            events, mlp = [], _FakeMlp()
            sp = qwen4_exp._SequenceParallel(
                tokens, world, rank, _FakeSdma(world, hidden, events) if sdma else None
            )

            def attn(mixed, quantized, rows, events=events):
                y = rows.project_input(_FakeProj(w_in, events), mixed)
                return rows.project_scatter(_FakeProj(w_out[rank], events), y)

            layer = SimpleNamespace(
                fused_hc=True,
                ple=None,
                layer_type="linear_attention",
                linear_attn=attn,
                mlp=mlp,
                tp_size=world,
                attn_hyper_connection=_FakeHyperConnection(),
                mlp_hyper_connection=_FakeHyperConnection(),
            )
            h, (moe, raw) = qwen4_exp.Qwen4ExpDecoderLayer.forward(
                layer, None, sp.shard(streams), None, None, sp
            )
            if isinstance(moe, qwen4_exp.PendingReduceScatter):
                moe = moe.result()
            results.append((h, moe, raw, events, mlp.routed))
        return results

    chunk = -(-tokens // world)
    for (*rccl, _, _), (*sdma, events, routed) in ranks(world, on_rank):
        for a, b in zip(rccl, sdma):
            assert torch.equal(a, b)
        first_proj = next(i for i, e in enumerate(events) if e[0] == "proj")
        deferred = events.index(("wait",)) > first_proj
        assert deferred == (world == 2 and chunk >= 1792)
        assert bool(routed) == (world == 2 and chunk >= 2048)


_ROW_LOCAL_MOE = {
    "use_ep": False,
    "dp_size": 1,
    "pcp_merge": False,
    "dp_logical_ratio": 1,
    "sp_mega_moe": None,
    "_comm_fused_moe": None,
    "balance_router_logits": None,
    "reduce_results": False,
}


@pytest.mark.parametrize(
    "field,value",
    [
        (None, None),
        ("fuse_shared", False),
        ("use_ep", True),
        ("dp_size", 2),
        ("pcp_merge", True),
        ("dp_logical_ratio", 2),
        ("sp_mega_moe", object()),
        ("_comm_fused_moe", object()),
        ("balance_router_logits", torch.zeros(1)),
        ("reduce_results", True),
    ],
)
def test_sp_router_only_where_the_forward_routes_rows(field, value):
    """`sp_router` routes a rank's own rows only where the MoE forward is that
    routing plus the experts. Anything that gathers or reduces around them, or
    replaces the routing, keeps the forward on the gathered rows. The routes
    stay logical (`may_place=False`): `forward_routed` places them."""
    fields = dict(_ROW_LOCAL_MOE, **({} if field is None else {field: value}))
    calls = []

    def route(rows, logits, may_place):
        calls.append(may_place)
        return logits.softmax(-1), logits.argmax(-1, keepdim=True), False

    experts = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            pcp_merge=fields.pop("pcp_merge"),
            dp_logical_ratio=fields.pop("dp_logical_ratio"),
        ),
        _route=route,
        **{k: v for k, v in fields.items() if k != "fuse_shared"},
    )
    block = SimpleNamespace(
        experts=experts,
        fuse_shared=fields.get("fuse_shared", True),
        gate=lambda rows: rows[:, :4] * 2,
    )
    router = qwen4_exp.Qwen4ExpSparseMoeBlock.sp_router(block)
    if field is not None:
        assert router is None
        return
    rows = torch.randn(5, 6)
    weights, ids = router(rows)
    assert calls == [False]
    assert torch.equal(ids, (rows[:, :4] * 2).argmax(-1, keepdim=True))
    assert torch.equal(weights, (rows[:, :4] * 2).softmax(-1))


class _Layer:
    """Per-token stand-in for a fused decoder layer; the PLE layer needs every
    token of the request (its causal convolution is a prefix sum here)."""

    def __init__(self, idx: int, ple: bool, calls: list) -> None:
        self.idx, self.ple, self.calls = idx, (object() if ple else None), calls

    def __call__(self, positions, hidden, input_ids, pending, sp=None):
        self.calls.append((self.idx, hidden.shape[0], sp is not None))
        if pending is not None:
            hidden = hidden + pending[0] * pending[1]
        if self.ple is not None:
            assert sp is None and hidden.shape[0] == input_ids.shape[0]
            hidden = hidden + input_ids.double().cumsum(0)[:, None]
        hidden = torch.tanh(hidden * (self.idx + 1.5))
        return hidden, (hidden.sum(1, keepdim=True), hidden[:, :1])


def _model(num_layers, ple_layer, return_hc_state, embed, hc=4):
    calls = []
    layers = [_Layer(i, i == ple_layer, calls) for i in range(num_layers)]
    hidden = embed.shape[1]

    def apply_pending(h, pending):
        return h + pending[0] * pending[1]

    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=hidden),
        hc_count=hc,
        return_hc_state=return_hc_state,
        get_input_embeddings=lambda ids: embed[ids],
        start_layer=0,
        end_layer=num_layers,
        layers=layers,
        # As `Qwen4ExpModel.__init__`: the layer after the last PLE layer.
        sp_start_layer=ple_layer + 1,
        sp_sdma=None,
        hyper_connection_mixer=SimpleNamespace(
            apply_pending=apply_pending,
            mix_fused=lambda h, p: (apply_pending(h, p)[:, :hidden] * 0.5, None),
        ),
    )
    model._sequence_parallel = MethodType(
        qwen4_exp.Qwen4ExpModel._sequence_parallel, model
    )
    return model, calls


@pytest.mark.parametrize("return_hc_state", [False, True])
@pytest.mark.parametrize(
    "world,tokens,ple_layer",
    # Above HC_QUANT_ROWS_MAX (1024), the smallest forwards that shard.
    [
        (2, 1026, 1),
        (4, 1027, 1),
        # PLE in the last layer: nothing is left to shard, SP must stay off.
        (4, 1032, 3),
    ],
)
def test_model_forward_matches_unsharded(
    ranks, monkeypatch, world, tokens, ple_layer, return_hc_state
):
    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_MIN_TOKENS", "4")
    num_layers = 4
    torch.manual_seed(0)
    input_ids = torch.randint(0, 64, (tokens,))
    positions = torch.arange(tokens)
    embed = torch.randn(64, 3, dtype=torch.float64)

    reference, _ = _model(num_layers, ple_layer, return_hc_state, embed)
    expected = qwen4_exp.Qwen4ExpModel.forward(reference, input_ids, positions)

    def on_rank(rank):
        model, calls = _model(num_layers, ple_layer, return_hc_state, embed)
        out = qwen4_exp.Qwen4ExpModel.forward(model, input_ids, positions)
        return out, calls

    chunk = -(-tokens // world)
    for out, calls in ranks(world, on_rank):
        torch.testing.assert_close(out, expected)
        for idx, rows, sharded in calls:
            assert sharded == (idx > ple_layer)
            assert rows == (chunk if sharded else tokens)


@pytest.mark.parametrize(
    "env,tokens,target_shards,drafter_shards",
    [
        # The target's fused-HC-quant boundary: only the drafter shards.
        ("1024", 1024, False, True),
        ("1024", 1025, True, True),
        # A lower threshold cannot take the target below the boundary.
        ("512", 1024, False, True),
        ("512", 700, False, True),
        ("512", 511, False, False),
        # A higher one applies to both.
        ("2048", 1025, False, False),
        ("2048", 2048, True, True),
        ("0", 4096, False, False),  # disabled
        # Malformed or negative values warn and keep the default (1024).
        ("1k", 1025, True, True),
        ("-1", 1024, False, True),
    ],
)
def test_sp_gates(ranks, monkeypatch, env, tokens, target_shards, drafter_shards):
    """The target model shards only above HC_QUANT_ROWS_MAX (its attention HC
    fuses the FP8 quant up to there); the drafter's unfused HC never
    quantizes, so it follows the env threshold alone."""
    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_MIN_TOKENS", env)
    assert qwen4_exp.HC_QUANT_ROWS_MAX == 1024
    target = SimpleNamespace(sp_start_layer=2, end_layer=48, sp_sdma=None)
    target_gate = MethodType(qwen4_exp.Qwen4ExpModel._sequence_parallel, target)
    drafter_gate = qwen4_exp._SequenceParallel.maybe
    results = ranks(2, lambda rank: (target_gate(tokens), drafter_gate(tokens)))
    expected = (target_shards, drafter_shards)
    assert [(t is not None, d is not None) for t, d in results] == [expected] * 2
    # TP=1 never shards.
    assert target_gate(tokens) is None and drafter_gate(tokens) is None


class _DraftLayer:
    """The drafter's QSA layer around stand-in sub-layers; `__call__` runs the
    real `Qwen4ExpDecoderLayer._forward_unfused`. Attention mixes tokens (a
    causal prefix sum) and MoE is per-token; under TP each returns this
    rank's share of the sum, as the real ones do before the all-reduce or
    reduce-scatter."""

    layer_type = "full_attention"
    ple = None

    def __init__(self, weights, rank, world, tokens, seen):
        self.tp_size = world
        share = (rank + 1) / (world * (world + 1) / 2)
        hidden = weights["mlp"].shape[0]
        hc = weights["mix"].shape[0]

        def mix(streams):
            gated = streams.view(-1, hc, hidden) * weights["mix"][None, :, None]
            # The residual is a tuple of per-token tensors, as the real HC's.
            return gated.sum(1), (streams,)

        def combine(out, residual):
            return residual[0] + (
                out[:, None, :] * weights["inject"][None, :, None]
            ).flatten(1)

        def attention(positions, mixed, rows=None, selected_rows=None):
            # Token mixing: every rank must see all rows. With `selected_rows`
            # every row still enters (its K/V is written); the selected rows
            # come out.
            selected = None if selected_rows is None else selected_rows.tolist()
            seen.append(("attn", mixed.shape[0], rows is not None, selected))
            assert mixed.shape[0] == tokens
            out = (
                share
                * torch.cumsum(mixed, 0)
                / torch.arange(1, tokens + 1, dtype=mixed.dtype)[:, None]
            )
            if selected_rows is not None:
                return out.index_select(0, selected_rows)
            # As the real attention: its output projection reduce-scatters.
            if rows is None:
                return out
            return rows.project_scatter(lambda x, x_scale=None: x, out)

        def mlp(mixed, reduce_results=True):
            seen.append(("mlp", mixed.shape[0], not reduce_results, None))
            return share * torch.tanh(mixed @ weights["mlp"])

        self.attn_hyper_connection = SimpleNamespace(mix=mix, combine=combine)
        self.mlp_hyper_connection = SimpleNamespace(mix=mix, combine=combine)
        self.self_attn = attention
        self.mlp = mlp

    def __call__(
        self, positions, hidden_states, input_ids, sp=None, selected_rows=None
    ):
        return qwen4_exp.Qwen4ExpDecoderLayer._forward_unfused(
            self, positions, hidden_states, input_ids, sp, selected_rows=selected_rows
        )


def _drafter(weights, rank, world, tokens, seen):
    def per_token_norm(x):
        # RMS norm with eps, so padded (zero) rows stay zero as in the model.
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    return SimpleNamespace(
        hidden_size=weights["mlp"].shape[0],
        hc_count=weights["mix"].shape[0],
        embed_tokens=lambda ids: weights["embed"][ids],
        pre_fc_norm_embedding=per_token_norm,
        pre_fc_norm_hidden=per_token_norm,
        fc_embedding=lambda x: x @ weights["fc_embedding"],
        fc_hidden=lambda x: x @ weights["fc_hidden"],
        layers=[_DraftLayer(weights, rank, world, tokens, seen)],
    )


@pytest.mark.parametrize("world,tokens", [(2, 1024), (2, 1027), (4, 1026), (4, 1027)])
def test_drafter_forward_matches_unsharded(ranks, monkeypatch, world, tokens):
    """The drafter's prefill extend shards the embeddings and the target HC
    state, runs the pre-fc norms, fc projections and its unfused HC on the
    shard, and gathers the streams at the end: the result must equal the
    replicated forward, from the threshold itself (1024 tokens) and for
    uneven splits."""
    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_MIN_TOKENS", "1024")
    hidden, hc = 3, 4
    gen = torch.Generator().manual_seed(5)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    weights = {
        "embed": rand(64, hidden),
        "fc_embedding": rand(hidden, hidden),
        "fc_hidden": rand(hidden, hidden),
        "mix": rand(hc),
        "inject": rand(hc),
        "mlp": rand(hidden, hidden),
    }
    input_ids = torch.randint(0, 64, (tokens,), generator=gen)
    positions = torch.arange(tokens)
    target_state = rand(tokens, hc, hidden)
    forward = qwen4_exp_mtp.Qwen4ExpMultiTokenPredictor.forward

    reference_seen = []
    reference = _drafter(weights, 0, 1, tokens, reference_seen)
    expected = forward(reference, input_ids, positions, target_state)
    assert all(not sharded for _, _, sharded, _ in reference_seen)

    def on_rank(rank):
        seen = []
        model = _drafter(weights, rank, world, tokens, seen)
        return forward(model, input_ids, positions, target_state), seen

    for out, seen in ranks(world, on_rank):
        assert out.shape == (tokens, hc, hidden)
        torch.testing.assert_close(out, expected)
        # Both sub-layers ran on all rows and took the sharded path.
        assert seen == [("attn", tokens, True, None), ("mlp", tokens, True, None)]


def test_drafter_selected_rows_match_the_full_forward(monkeypatch):
    """The non-mono drafter's first draft step of a prefill
    (`Qwen4ExpMTP.forward_with_head` with `selected_rows` and the claim):
    every row enters the attention (its K/V and index keys are written), the
    attention itself is handed the selected rows, the rest of the layer runs
    on them only, and their streams equal the full forward's at those rows.
    `compute_draft_ids_from_head` takes the head input it returns, so the
    proposer's step 0 works without the mono drafter."""
    monkeypatch.setenv("ATOM_QWEN4_EXP_SP_MIN_TOKENS", "1024")
    hidden, hc, tokens = 3, 4, 40
    gen = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    weights = {
        "embed": rand(64, hidden),
        "fc_embedding": rand(hidden, hidden),
        "fc_hidden": rand(hidden, hidden),
        "mix": rand(hc),
        "inject": rand(hc),
        "mlp": rand(hidden, hidden),
    }
    input_ids = torch.randint(0, 64, (tokens,), generator=gen)
    positions = torch.arange(tokens)
    target_state = rand(tokens, hc, hidden)
    selected = torch.tensor([9, 25, 39])  # each sequence's last row
    forward = qwen4_exp_mtp.Qwen4ExpMultiTokenPredictor.forward
    monkeypatch.setattr(
        qwen4_exp_mtp,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=True)),
    )
    expected = forward(
        _drafter(weights, 0, 1, tokens, []), input_ids, positions, target_state
    )

    seen = []
    predictor = _drafter(weights, 0, 1, tokens, seen)
    head_rows = []

    def argmax(head_input, out):
        head_rows.append(head_input.shape[0])
        return out.copy_(head_input.argmax(-1))

    mtp = SimpleNamespace(
        model=lambda *args, **kw: forward(predictor, *args, **kw),
        draft_prefill_attends_selected_rows_only=True,
        _head_input=lambda state: state.sum(1),
        lm_head=SimpleNamespace(compute_argmax_token=argmax),
    )
    mtp._attends_selected_rows_only = (
        lambda: qwen4_exp_mtp.Qwen4ExpMTP._attends_selected_rows_only(mtp)
    )
    state, head_input = qwen4_exp_mtp.Qwen4ExpMTP.forward_with_head(
        mtp, input_ids, positions, target_state, selected_rows=selected
    )
    torch.testing.assert_close(state, expected[selected])
    torch.testing.assert_close(head_input, expected[selected].sum(1))
    # The attention runs on the selected rows only: it is handed them.
    assert seen == [
        ("attn", tokens, False, selected.tolist()),
        ("mlp", len(selected), False, None),
    ]
    ids = torch.empty(len(selected), dtype=torch.long)
    got = qwen4_exp_mtp.Qwen4ExpMTP.compute_draft_ids_from_head(
        mtp, head_input, out=ids
    )
    assert got is ids and torch.equal(ids, head_input.argmax(-1))
    assert head_rows == [len(selected)]
