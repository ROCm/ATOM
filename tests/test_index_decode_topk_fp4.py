# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_INDEX_SCORE_TOPK_DECODE on an FP4 index without a GPU: which decode steps go to
the launches of index_stream.decode_topk_fp4, what those are handed, who scores the
others, and that a layer selects the cache slots it selected before. The indexer's own
body runs over a torch reference of the launches that checks every call, and over numpy
ones of AITER's scorer, its top-k and the slot launch (`index_topk_fp4_reference`)."""

import contextlib
import functools
import sys
from itertools import pairwise
from types import SimpleNamespace

import index_topk_fp4_reference as reference
import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

TOPK, GROUP, MODEL_LEN = 2048, 7, 4096
OPUS = "aiter.ops.opus.pa_mqa_logits_mxfp4"
SWITCH = "ATOM_INDEX_SCORE_TOPK_DECODE"
# Requests of more keys than are asked for, of as many, of fewer; one whose first rows
# see all of their keys and whose last do not; one of the step's own tokens alone.
CONTEXTS = (3000, TOPK, 700, TOPK + 3, GROUP)
# Lengths at which the launches choose a row's keys in another way: one more than are
# asked for, the last with no sample and the first with one, for a request's last row
# and for its first.
SAMPLED = reference.SAMPLED
EDGES = (TOPK + 1, SAMPLED - 1, SAMPLED, SAMPLED + GROUP - 2, SAMPLED + GROUP - 1)


@pytest.fixture(scope="module")
def mods():
    """The modules under test, imported against the suite's AITER stand-ins."""
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            aiter_mla=load("atom.model_ops.attentions.aiter_mla"),
            backends=load("atom.model_ops.attentions.backends"),
            chunk=load("atom.model_ops.sparse_indexer_chunk"),
            forward=load("atom.model_ops.indexer.indexer_forward"),
            kernels=load("atom.model_ops.index_stream.decode_topk_fp4"),
            kimi=load("atom.model_ops.attentions.kimi_mla_gdn_attn"),
            layout=load("atom.model_ops.indexer.layout"),
            opus=load(OPUS),
            region_graph=load("atom.utils.region_graph"),
            score=load("atom.model_ops.indexer.score"),
            stream=load("atom.model_ops.index_stream"),
        )


class OnGpu(torch.Tensor):
    """A CPU tensor that says it is on the GPU: nothing is launched here."""

    is_cuda = True


@pytest.fixture
def server(mods, monkeypatch):
    """A decode server's metadata builder as far as its FP4 index rows go, and a layer's
    indexer over a step's metadata: `calls` has the launches it made and their rows."""
    calls, handed, installed = [], [], []
    score, forward, kernels = mods.score, mods.forward, mods.kernels
    # The builder and `score` import the package's submodules by name.
    for module in (mods.stream, kernels, mods.opus):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(mods.stream, "decode_topk_fp4", kernels, raising=False)
    monkeypatch.setattr(mods.aiter_mla, "get_pcp_world_size", lambda: 1)
    refusal, refuses = {"config": None, "call": None}, kernels.topk_refusal

    def ask(q, *args, **host):
        # The kernels' own answer to what the engine really hands them.
        assert refuses(q.as_subclass(OnGpu), *args, **host) is None
        return refusal["call"]

    def new(*args, **host):
        reference.check_decode_call(kernels.workspace_elements, *args, **host)
        calls.append(("new", len(args[0])))
        handed.append((args, host))
        return reference.topk_decode_fp4(*args, **host)

    def slots_launch(place, request, ids, slots, first, *, NUM_TOPK_TOKENS, out):
        calls.append(("slots", len(ids)))
        reference.gather_slots(place, request, ids, slots, first, out)

    def slots_launch_one_row(_, first, place, slots, ids, *, NUM_TOPK_TOKENS, out):
        calls.append(("slots", len(ids)))
        reference.gather_slots(place, torch.arange(len(ids)), ids, slots, first, out)

    monkeypatch.setattr(kernels, "topk_decode_fp4", new)
    monkeypatch.setattr(kernels, "topk_refusal", ask)
    monkeypatch.setattr(kernels, "config_refusal", lambda *a: refusal["config"])
    monkeypatch.setattr(
        kernels, "install", lambda device, group: installed.append(group)
    )
    # Small, so that a plane of logits decides how large the workspace is.
    monkeypatch.setattr(kernels, "workspace_elements", lambda rows: 1000 * rows)
    config = lambda device, **bounds: reference.aiter_config(calls, device, **bounds)
    monkeypatch.setattr(mods.opus, "mqa_logits_mxfp4_config", config)
    logits = lambda *a, **k: reference.aiter_logits(mods.layout, calls, *a, **k)
    monkeypatch.setattr(mods.opus, "mqa_logits_mxfp4", logits)
    monkeypatch.setattr(score, "top_k_per_row_decode", reference.aiter_topk)
    monkeypatch.setattr(forward, "triton_gather_kv_indices_sparse", slots_launch)
    monkeypatch.setattr(
        forward, "triton_convert_req_index_to_global_index", slots_launch_one_row
    )
    score._say_refused.cache_clear()

    def switch(on, budget_mb=2048, mono=False):
        env = SimpleNamespace(
            ATOM_INDEX_SCORE_TOPK_DECODE=on,
            ATOM_INDEX_SCORE_TOPK_PREFILL=False,
            ATOM_INDEX_TOPK_BYLEN=False,
            ATOM_INDEX_TOPK_SAMPLED=False,
            ATOM_MONO_ENABLE=mono,
            ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=budget_mb,
        )
        for module in (score, forward, mods.aiter_mla, mods.chunk):
            monkeypatch.setattr(module, "envs", env)
        installed.clear()

    def build(
        on=True, *, block=128, next_n=GROUP, budget_mb=2048, mono=False, **change
    ):
        switch(on, budget_mb, mono)
        return reference.decode_builder(
            mods.aiter_mla,
            mods.chunk,
            topk=TOPK,
            block_rows=block,
            next_n=next_n,
            device="cpu",
            **{"max_model_len": MODEL_LEN, **change},
        )

    def step(
        builder,
        contexts=CONTEXTS,
        *,
        next_n=GROUP,
        running_bs=None,
        layers=1,
        shared=(),
    ):
        """The cache slots each of `layers` layers selects for a step's rows, a row of
        them each, and the step's metadata."""
        generator = torch.Generator().manual_seed(5)
        block = builder.model_runner.block_size
        *pages, tables = reference.key_pages(contexts, block, generator, shared=shared)
        calls.clear(), handed.clear()
        metadata = reference.decode_metadata(
            mods.aiter_mla, builder, contexts, tables, next_n, running_bs=running_bs
        )
        rows, selected = len(metadata.slot_mapping), []
        for _ in range(layers):
            query = reference.query_rows(rows, generator)
            reference.indexer_layer(
                forward, monkeypatch, builder, metadata, query, pages
            )()
            place = metadata.sparse_kv_indptr.tolist()
            slots = metadata.sparse_kv_indices.clone()
            assert (slots[place[-1] :] == -9).all()  # a row's room and no more
            selected.append([set(slots[a:b].tolist()) for a, b in pairwise(place)])
        return SimpleNamespace(slots=selected, calls=list(calls), metadata=metadata)

    def hold(on, max_bs, max_model_len=MODEL_LEN):
        """The buffers of a server of `max_bs` requests, and a layer over them."""
        switch(on)
        return reference.DecodeServer(
            (mods.aiter_mla, mods.chunk, forward),
            monkeypatch,
            max_bs=max_bs,
            block_rows=128,
            next_n=GROUP,
            max_model_len=max_model_len,
            device="cpu",
        )

    return SimpleNamespace(
        build=build,
        step=step,
        hold=hold,
        refusal=refusal,
        calls=calls,
        handed=handed,
        installed=installed,
    )


def rows_of(contexts, next_n=GROUP):
    return len(contexts) * next_n


# ---- a layer selects what it selected before
@pytest.mark.parametrize("contexts", [CONTEXTS, EDGES], ids=["any", "edges"])
@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("running_bs", [None, 8], ids=["full", "padded"])
def test_a_layer_selects_the_slots_it_selected_before(
    server, block, running_bs, contexts
):
    rows, room = rows_of(contexts), {"block": block, "max_model_len": 2 * MODEL_LEN}
    step = {"running_bs": running_bs, "layers": 2}
    new = server.step(server.build(**room), contexts, **step)
    # One call a layer and no launch for the slots. The bands are planned beside it.
    assert new.calls == [("config", rows), ("new", rows), ("new", rows)]
    old = server.step(server.build(False, **room), contexts, **step)
    assert old.calls == [("config", rows)] + [("aiter", rows), ("slots", rows)] * 2
    assert new.slots == old.slots
    # A row holds as many different slots as it sees keys, up to K.
    seen = [min(c - GROUP + 1 + i, TOPK) for c in contexts for i in range(GROUP)]
    for layer in new.slots:
        assert [len(row) for row in layer[:rows]] == seen
        assert not any(layer[rows:])  # padding has room for none


def test_requests_that_start_alike_select_from_the_same_blocks(server):
    """The first one ends inside a block of the second, whose further keys it may not
    see. The two have those slots in common that both select."""
    contexts, shared = (3000, 3500), ((0, 1),)
    new = server.step(server.build(), contexts, shared=shared)
    old = server.step(server.build(False), contexts, shared=shared)
    assert new.slots == old.slots
    first, second = (new.metadata.block_tables[b].tolist() for b in range(2))
    blocks = -(-contexts[0] // 128)
    assert first[:blocks] == second[:blocks]
    behind = first[blocks - 1] * 128 + torch.arange(contexts[0] % 128, 128)
    (rows,) = new.slots
    assert not set().union(*rows[:GROUP]) & set(behind.tolist())
    assert set().union(*rows[GROUP:]) & set(behind.tolist())


def test_plain_decode_goes_there_too_and_keeps_its_slot_launch(server):
    contexts = (3000, 1, TOPK + 1)
    new = server.step(server.build(next_n=1), contexts, next_n=1)
    assert new.calls == [("config", 3), ("new", 3), ("slots", 3)]
    assert server.installed == [1]
    old = server.step(server.build(False, next_n=1), contexts, next_n=1)
    assert new.slots == old.slots


def test_the_launches_are_handed_what_every_step_writes(server):
    """A recorded step reads the bounds, the tables and the slots' maps where the next
    one puts them, and works at the front of the plane the logits would fill."""
    builder = server.build()
    metadata = server.step(builder, running_bs=8).metadata
    (((q, *_, table, ends, ids, work), host),) = server.handed
    rows = rows_of(CONTEXTS)
    held = builder.model_runner.forward_vars["index_row_ends"].gpu
    assert ends.data_ptr() == held.data_ptr() and ends.shape == (rows,)
    assert table.data_ptr() == metadata.block_tables.data_ptr()
    assert table.shape == (len(CONTEXTS), metadata.block_tables.shape[1])
    # The padded rows of the running ones are not scored.
    assert q.shape[0] == ids.shape[0] == rows < len(metadata.slot_mapping)
    plane = builder.index_logits_workspace.packed_logits()
    assert work.data_ptr() == plane.data_ptr() and work.numel() == 1000 * 16 * GROUP
    assert host["group"] == GROUP and host["block_rows"] == 128
    names = ("kv_indices", "kv_indptr", "batch_id_per_q_token", "sparse_kv_indptr")
    names += ("sparse_kv_indices",)
    for tensor, name in zip(host["slots"], names, strict=True):
        assert tensor.data_ptr() == getattr(metadata, name).data_ptr()


@pytest.mark.parametrize("contexts", [CONTEXTS, (GROUP,), ()], ids=len)
def test_a_step_stages_the_bounds_the_launches_take_for_granted(server, mods, contexts):
    """They read the last bound of a request alone and give every row before it one key
    fewer; a request of padding has 0 there. `stage_decode` is where that holds."""
    builder, running_bs, block = server.build(), len(contexts) + 2, 128
    rows, running = rows_of(contexts), running_bs * GROUP
    sizes = {
        "context_lens": (running_bs,),
        "kv_last_page_lens": (running_bs,),
        "kv_indptr": (running_bs + 1,),
        "cu_seqlens_q": (running_bs + 1,),
        "sparse_kv_indptr": (running + 1,),
        "slot_mapping": (running,),
        "positions": (running,),
        "index_row_ends": (running,),
        "sparse_cu_seqlens_q": (running + 1,),
        "sparse_kv_last_page_lens": (running,),
        "kv_indices": (1,),
        "block_tables": (running_bs, MODEL_LEN // block),
    }
    ints = {"dtype": torch.int32, "device": "cpu", "pin_memory": False}
    var = {name: mods.aiter_mla.CpuGpuBuffer(*n, **ints) for name, n in sizes.items()}
    var["index_row_ends"].np[:] = var["sparse_kv_indptr"].np[1:] = 77  # the last step's
    var["cu_seqlens_q"].np[:] = np.minimum(np.arange(running_bs + 1) * GROUP, rows)
    runner = builder.model_runner
    runner.forward_vars = var
    runner.tokenID_processor = SimpleNamespace(verify_ctx_lens=lambda lens: lens)
    builder.block_size, builder._publishes_dcp_local_lens = 1, False
    builder.token_axis_scratch, builder.dtype_q = np.empty(running, np.int64), None
    lens = np.array(contexts, dtype=np.int32)
    blocks = [list(range(-(-context // block))) for context in contexts]
    batch = SimpleNamespace(
        total_seqs_num_decode=len(contexts),
        total_seqs_num_prefill=0,
        total_tokens_num_decode=rows,
        context_lens=lens,
        num_scheduled_tokens=np.full(len(contexts), GROUP, dtype=np.int32),
        block_tables=blocks,
        is_dummy_run=False,
        is_first_decode_without_local_prefill=[False] * len(contexts),
    )
    staged = {}
    group = SimpleNamespace(
        set_counts=staged.update, set_count=lambda *a: None, after_publish=lambda f: f
    )
    builder.stage_decode(batch, running_bs, running, GROUP, group)
    ends = var["index_row_ends"].np.reshape(running_bs, GROUP)
    assert staged["index_row_ends"] == running
    assert ends[:, -1].tolist() == [*contexts, 0, 0]
    derived = np.maximum(ends[:, -1:] - GROUP + 1 + np.arange(GROUP), 0)
    assert (ends == derived).all()
    room = np.diff(var["sparse_kv_indptr"].np)
    assert (room == np.minimum(ends.ravel(), TOPK)).all()


def test_the_layout_a_capture_runs_over_is_theirs_too(server, mods, monkeypatch):
    """One key for each request and row: a request's last row has it, the rows before
    it have none, and the warm-up's attention still reads slot 0 for every one."""
    builder, bs = server.build(), 3
    rows, var = bs * GROUP, builder.model_runner.forward_vars
    names = ("context_lens", "kv_indptr", "slot_mapping", "kv_last_page_lens")
    for name in (*names, "sparse_kv_indptr", "index_row_ends"):
        host = np.full(rows + 1, -7, dtype=np.int32)
        var[name] = SimpleNamespace(np=host, gpu=torch.from_numpy(host))
    builder.block_size, builder._publishes_dcp_local_lens = 1, False
    monkeypatch.setattr(
        mods.backends.CommonAttentionBuilder,
        "publish_capture_layout",
        lambda self, *shape: self._capture_layout_counts(*shape),
    )
    builder._sparse_kv_indices_gpu = torch.full((rows * TOPK,), -9, dtype=torch.int32)
    builder.publish_capture_layout(bs, GROUP)
    metadata = SimpleNamespace(
        max_seqlen_q=GROUP,
        cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32) * GROUP,
        block_tables=torch.zeros(bs, MODEL_LEN // 128, dtype=torch.int32),
        kv_indices=torch.zeros(bs, dtype=torch.int32),
        kv_indptr=var["kv_indptr"].gpu[: bs + 1],
        batch_id_per_q_token=torch.arange(bs).repeat_interleave(GROUP).int(),
        sparse_kv_indptr=var["sparse_kv_indptr"].gpu,
        sparse_kv_indices=builder._sparse_kv_indices_gpu,
        slot_mapping=var["slot_mapping"].gpu[:rows],
        run_sparse=True,
    )
    metadata.index_rows = builder._decode_index_rows(metadata, bs, GROUP, rows)
    generator = torch.Generator().manual_seed(1)
    *pages, _ = reference.key_pages((1,), 128, generator)
    query = reference.query_rows(rows, generator)
    reference.indexer_layer(
        mods.forward, monkeypatch, builder, metadata, query, pages
    )()
    ((args, _),) = server.handed
    ids = args[7]
    assert ids[:, 0].tolist() == ([-1] * (GROUP - 1) + [0]) * bs
    assert (ids[:, 1:] == -1).all()
    assert metadata.sparse_kv_indices[:rows].tolist() == [0] * rows
    assert (metadata.sparse_kv_indices[rows:] == -9).all()


class Recording:
    """`torch.cuda.CUDAGraph` without a GPU: the launches made while it is open, in
    order. `replay` makes them again with the tensors they were recorded with, whatever
    those hold now."""

    open = None

    def __init__(self):
        self.made = []

    def capture_begin(self, **how):
        Recording.open = self

    def capture_end(self):
        Recording.open = None

    def replay(self):
        for launch in self.made:
            launch()


@pytest.fixture
def capture(mods, monkeypatch):
    """`capture(graph, step)`: a layer over the buffers of `step` recorded into a graph
    of the runner's by the runner's recorder, over a capture's layout and after a run.
    """
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Recording)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())

    def watch(module, name):
        launch = getattr(module, name)

        def made(*args, **kwargs):
            if Recording.open is not None:
                call = functools.partial(launch, *args, **kwargs)
                Recording.open.made.append(call)
            return launch(*args, **kwargs)

        monkeypatch.setattr(module, name, made)

    def record(graph, step):
        step.load_capture_layout()
        layer = step.layer
        layer()
        watch(mods.forward, "indexer_qk_rope_quant_and_cache")
        watch(mods.kernels, "topk_decode_fp4")
        watch(mods.opus, "mqa_logits_mxfp4")
        watch(mods.score, "top_k_per_row_decode")
        watch(mods.forward, "triton_gather_kv_indices_sparse")
        with mods.region_graph.retain_eager_cache(True):
            graph.record(layer, key="step")
        segments, *_ = graph._buckets[None, "step"]
        return segments

    return record


@pytest.mark.parametrize(
    "kind, on, refused, segments",
    [
        ("ReqGraph", True, None, 1),
        ("ReqGraph", False, None, 1),
        # AITER's scorer in a graph although the launches would take the later steps.
        ("ReqGraph", True, "a test's refusal", 1),
        # A token graph does not fix a step's requests: AITER's scorer runs between two
        # segments, on the plan of the step at hand.
        ("TokenGraph", True, None, 1),
        ("TokenGraph", False, None, 2),
        ("TokenGraph", True, "a test's refusal", 2),
    ],
)
def test_a_recorded_step_follows_its_requests(
    server, mods, capture, kind, on, refused, segments
):
    """Recorded over the layout of a capture, a layer serves every later step of up to
    as many requests from what the step writes into the server's buffers. The last one's
    texts end in loops, so that more keys than are asked for have one logit."""
    step = server.hold(on, max_bs=4)
    server.refusal["call"] = refused
    graph = getattr(mods.region_graph, kind)()
    assert capture(graph, step).num_segments == segments
    loops = ((0, 1, 3500, 0), (1, 7, 3000, 0), (2, 1, 3000, 2))
    steps = [(3000, 60), (2500, TOPK, 900, 40), (TOPK + 3,), (3900, 3900, 3900)]
    for seed, contexts in enumerate(steps):
        step.load(contexts, seed, loops if contexts == steps[-1] else ())
        graph.replay(key="step")
        step.check()
    step.load_padding()
    graph.replay(key="step")
    assert (step.ids == -1).all() and (step.held.sparse_kv_indices == -9).all()


@pytest.mark.parametrize("length", [TOPK, SAMPLED, SAMPLED + GROUP - 1])
def test_a_recorded_step_follows_a_request_past_an_edge(server, mods, capture, length):
    """By as many keys as a step may add, from fewer keys than the launches treat in
    another way to more, beside a request that has more than K all along."""
    step = server.hold(True, max_bs=3, max_model_len=2 * MODEL_LEN)
    graph = mods.region_graph.ReqGraph()
    assert capture(graph, step).num_segments == 1
    for more in (-GROUP, -1, 0, 1, GROUP):
        step.load((length + more, 2500), seed=GROUP + more)
        graph.replay(key="step")
        step.check()


# ---- who scores what the launches do not take
def taken(server):
    return [rows for name, rows in server.calls if name == "new"]


def test_off_nothing_is_built_or_asked(server, mods, monkeypatch):
    monkeypatch.setattr(mods.kernels, "topk_refusal", None)
    builder = server.build(False)
    assert builder._decode_topk_fp4 is None and not server.installed
    old = server.step(builder)
    assert not old.metadata.index_rows.launches and not taken(server)


def test_a_refused_call_goes_to_the_bands_and_says_so_once(server, caplog):
    old = server.step(server.build(False), layers=3)
    server.refusal["call"] = "a key plane too large"
    builder = server.build()
    with caplog.at_level("WARNING", logger="atom"):
        new = server.step(builder, layers=3)
        again = server.step(builder, layers=3)
    assert new.calls == again.calls == old.calls and new.slots == old.slots
    assert caplog.text.count(f"{SWITCH}: AITER scores this band: a key plane") == 1


def test_slots_it_cannot_write_keep_their_launch(server, mods, monkeypatch, caplog):
    refuse = lambda self, rows: "no dense vector"
    monkeypatch.setattr(mods.forward.DecodeSlots, "refusal", refuse)
    rows = rows_of(CONTEXTS)
    with caplog.at_level("WARNING", logger="atom"):
        new = server.step(server.build())
    assert new.calls == [("config", rows), ("new", rows), ("slots", rows)]
    assert "slots keep their launch: no dense vector" in caplog.text
    assert new.slots == server.step(server.build(False)).slots


def test_who_needs_the_logits_or_an_order_gets_them(server, mods):
    builder, seen = server.build(), []
    rows = server.step(builder).metadata.index_rows
    generator = torch.Generator().manual_seed(2)
    q, q_scale, weights = reference.query_rows(rows.out_rows, generator)
    *pages, _ = reference.key_pages(CONTEXTS, 128, torch.Generator().manual_seed(5))
    cache = mods.score.IndexCache(*pages, 128, mods.layout.MFMA)
    reads = {"on_band": lambda scores, span: seen.append(scores.shape)}
    for change in ({"stable": True}, reads, {"weight_scale": 0.0}):
        server.calls.clear()
        query = (q.unsqueeze(1), q_scale.unsqueeze(1))
        mods.score.score_topk(query, weights, cache, rows, topk=TOPK, **change)
        assert [name for name, _ in server.calls] == ["aiter"]
    assert seen == [(rows.out_rows, MODEL_LEN)]


@pytest.mark.parametrize(
    "bs, next_n, tokens",
    [
        (3, GROUP, 3 * GROUP - 1),  # one request runs fewer rows
        (3, 1, 3),  # no kernels for as many rows a request
        (19, GROUP, 19 * GROUP),  # more rows than the kernels hold
        (0, GROUP, 0),  # a rank without a request
    ],
)
def test_a_step_it_has_no_room_for_keeps_its_bands(server, bs, next_n, tokens):
    builder = server.build(max_bs=32)
    cu = torch.arange(bs + 1, dtype=torch.int32) * next_n
    tables = torch.zeros(32, MODEL_LEN // 128, dtype=torch.int32)
    metadata = SimpleNamespace(cu_seqlens_q=cu, block_tables=tables)
    rows = builder._decode_index_rows(metadata, bs, next_n, tokens)
    assert not rows.launches and rows.row_ends.shape == (tokens,)
    # As many requests as it does have room for.
    (most,) = builder._decode_index_rows(metadata, 18, GROUP, 18 * GROUP).launches
    assert most.next_n == GROUP and len(most.block_tables) == 18


def test_the_bands_a_graph_may_replay_are_written_every_step(server):
    """A layer may have been recorded with AITER's scorer although the launches serve
    the step: its launch arguments then have to follow, as they do without the switch.
    """
    builder = server.build(budget_mb=1, max_model_len=8 * MODEL_LEN)
    recorded = server.step(builder, (3000, 900, 800)).metadata.index_rows
    assert recorded.launches and taken(server) == [3 * GROUP]
    assert recorded.bands == ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 21))
    starts = [band["query_start_loc"] for band in recorded.fp4_bands]
    want = [np.clip([0, 7, 14, 21], *band) - band[0] for band in recorded.bands]
    assert [s.tolist() for s in starts] == [w.tolist() for w in want]
    for band in starts:
        band.fill_(-1)
    server.step(builder, (2500, 600, 40))
    assert [s.tolist() for s in starts] == [w.tolist() for w in want]


# ---- at start
@pytest.mark.parametrize(
    "change, why",
    [
        ({"dcp_world_size": 8}, "DCP ranks"),
        ({"tensor_parallel_size": 2}, "TP ranks"),
        ({"index_cache_layout": "preshuffle"}, "layout preshuffle, not mfma"),
        ({"index_kpool": 4}, "a pooled index"),
        ({"_indexer_fp4": False}, "an FP8 index"),
        ({"dspark": SimpleNamespace(confidence_schedule=True)}, "unequal rows"),
        ({"kv_transfer_config": {"kv_role": "kv_producer"}}, "P/D prefill server"),
        ({"max_model_len": (1 << 20) + 1}, "more than 1048576 keys"),
        ({}, "not a gfx950"),
    ],
)
def test_a_server_the_launches_do_not_serve_says_so_at_start(
    server, caplog, change, why
):
    server.refusal["config"] = None if change else "not a gfx950 with 256 CUs"
    with caplog.at_level("WARNING", logger="atom"):
        builder = server.build(**change)
    assert builder._decode_topk_fp4 is None and not server.installed
    assert builder._decode_topk_workspace.numel() == 0
    assert caplog.text.count(SWITCH) == 1 and why in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="atom"):
        assert server.build(False, **change)._decode_topk_fp4 is None
    assert caplog.text == ""


def test_pcp_ranks_keep_their_scorer(server, mods, monkeypatch, caplog):
    monkeypatch.setattr(mods.aiter_mla, "get_pcp_world_size", lambda: 2)
    with caplog.at_level("WARNING", logger="atom"):
        assert server.build()._decode_topk_fp4 is None
    assert f"{SWITCH}: decode rows keep their scorer and top-k: PCP" in caplog.text


def test_kernels_are_loaded_for_the_rows_of_the_target_and_an_mtp_draft(server, caplog):
    """A P/D decode server counts as one; a draft with an index of its own runs one row a
    request after its first step."""
    consumer = {"kv_role": "kv_consumer", "kv_connector": "mooncake"}
    with caplog.at_level("INFO", logger="atom"):
        server.build(kv_transfer_config=consumer)
    assert server.installed == [GROUP]
    assert "scored and selected with no logits: 7 a request" in caplog.text
    mtp = SimpleNamespace(index_topk=TOPK, num_nextn_predict_layers=1)
    draft = SimpleNamespace(
        draft_model_hf_config=mtp, use_dspark_with_draft=lambda: False
    )
    builder = server.build(speculative_config=draft)
    assert sorted(server.installed) == [1, GROUP]
    one = server.step(builder, (3000, 5), next_n=1)
    assert one.metadata.index_rows.launches[0].next_n == 1 and taken(server) == [2]


@pytest.mark.parametrize(
    "mono, arch, first",
    [
        (True, "GlmMoeDsaForCausalLM", True),
        (True, "KimiK3ForConditionalGeneration", True),
        (True, "DeepseekV32ForCausalLM", False),  # no mono kernels for it
        (False, "GlmMoeDsaForCausalLM", False),
    ],
)
def test_the_start_line_does_not_promise_a_mono_kernels_steps(
    server, caplog, mono, arch, first
):
    """They are bound to the model after its builder is made. A step they serve selects
    in them, and none of the launches is made."""
    hf_config = SimpleNamespace(index_head_dim=128, architectures=[arch])
    with caplog.at_level("INFO", logger="atom"):
        server.build(mono=mono, hf_config=hf_config)
    assert "scored and selected with no logits: 7 a request" in caplog.text
    assert ("not those the model's mono kernels serve" in caplog.text) == first


@pytest.mark.parametrize("kimi", [False, True], ids=["mla", "kimi"])
def test_an_index_out_of_reach_is_told_when_the_pool_gets_its_size(
    server, mods, caplog, kimi
):
    """That is later than the switch is decided and before a graph is recorded. Each
    call would be refused, so no step is offered to the launches."""
    builders = mods.kimi._KimiMLAGDNCommon if kimi else mods.aiter_mla
    owner = builders if kimi else builders.AiterMLAMetadataBuilder
    most = mods.kernels.MAX_GROUPS // 2  # blocks of 128 keys
    rows, sizes = rows_of(CONTEXTS), []
    pool = SimpleNamespace(allocate=lambda entries, *_, buf: sizes.append(entries))
    for blocks, reached in ((most, True), (most + 1, False)):
        builder = server.build()
        vars(builder).update(
            block_ratio=128,
            _declare_kv_pool=lambda: pool,
            _kv_pool_layers=lambda: 3,
            _index_cache_layout=lambda: ((0, 1, 2), None),
            _aligned_index_dim=lambda: 144,
        )
        vars(builder.model_runner).update(has_mla_indexer=True, device="cpu")
        caplog.clear()
        with caplog.at_level("WARNING", logger="atom"):
            owner.allocate_kv_cache_tensors(builder, blocks=blocks, buf=None)
            step = server.step(builder)
        assert sizes.pop() == blocks and not sizes
        if reached:
            assert step.calls == [("config", rows), ("new", rows)]
            assert caplog.text == ""
        else:
            assert step.calls == [("config", rows), ("aiter", rows), ("slots", rows)]
            assert caplog.text.count(SWITCH) == 1
            assert f"an index of {blocks * 128} keys a layer" in caplog.text
