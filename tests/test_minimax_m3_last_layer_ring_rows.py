# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS (CPU): MiniMax-M3's last layer under a DSpark draft that taps it and keeps its
window as rings, on the rows of a prefill that go to a ring or to the LM head.

* the rows `DraftWindowStateBuilder.stage_step` names, and the draft's rings when the others hold nothing;
* the op against the same layer on every row, over ``test_minimax_m3_last_layer_rows.py``'s references: the caches, the
  tap, the logit rows;
* who writes the tap on each kind of step;
* when the last layer gets the op, and what takes it back.

The kernels are ``test_minimax_m3_last_layer_ring_rows_gpu.py``'s.
"""

import contextlib
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import test_dspark_ctx_ring_rows as rings
import test_minimax_m3_last_layer_rows as logit
import torch

with rings.atom_under_stubs() as _load:
    backends = _load("atom.model_ops.attentions.backends")
    drafter = _load("atom.spec_decode.drafter")

SWITCH = "ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS"
lr, mm, dws = logit.lr, logit.mm, rings.dws
TILE = dws.READ_TILE

# fixtures: the references and the late imports of both files, for the tests here
_late_imports, references = rings._late_imports, rings.references
_references = logit._references


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.delenv(rings.SWITCH, raising=False)
    for module in (rings.dw, drafter):  # what the code under test imports late
        monkeypatch.setitem(sys.modules, module.__name__, module)
    arange = torch.arange  # `make_sparse_prefill_metadata`'s is the GPU's
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, **kw: arange(*a, **kw))


# ------------------------------------------------------------------ the rows


def _random_chunks(rng):
    lengths = rng.integers(1, 9000, size=rng.integers(1, 5))
    lengths = lengths[np.cumsum(lengths) <= rings.TOKENS - 512]
    starts = rng.integers(0, 50_000, size=len(lengths))
    return [(r, int(s), int(s + n)) for r, (s, n) in enumerate(zip(starts, lengths))]


def test_the_read_rows_are_the_rings_and_the_last_ones_in_whole_tiles():
    builder, rng, taken = rings._builder(), np.random.default_rng(1), 0
    # the second request goes on at the position the first one ends at
    steps = [[(0, 0, 5003), (1, 5003, 9003)]]
    steps += [_random_chunks(rng) for _ in range(200)]
    for chunks in filter(None, steps):
        pad = int(rng.integers(0, 512))
        # a request in five holds no ring: its last row alone is read
        held = [r if r == 0 or rng.random() < 0.8 else None for r, *_ in chunks]
        positions, slots = rings._stage(builder, chunks, pad, held)
        got, real = builder.read_rows, len(slots) - pad
        last = torch.tensor([end - start for _, start, end in chunks]).cumsum(0) - 1
        kept = torch.nonzero(slots >= 0).flatten()
        wanted = torch.cat([kept, last]).unique()
        tiles = (wanted // TILE).unique()
        rows = (tiles[:, None] * TILE + torch.arange(TILE)).flatten()
        rows = rows[rows < real]
        size = -(-len(rows) // rings.TILE) * rings.TILE
        if real <= rings.RING or len(kept) < rings.RING or size >= len(slots):
            assert got is None
            continue
        taken += 1
        assert got.rows == len(rows) and got.count.tolist() == [len(rows)]
        assert len(got.index) == size and torch.equal(got.index[: got.rows], rows)
        assert (got.index[got.rows :] == rows[-1]).all()
        # each run is consecutive rows of one request, up to `seq_lens` of its tokens
        cu = got.cu_seqlens
        assert cu[0] == 0 and cu[-1] == got.rows and cu.dtype == torch.int32
        lengths = cu.diff()
        assert (lengths > 0).all() and got.longest == int(lengths.max())
        assert len(lengths) == len(got.seq_lens) == len(got.requests) <= 2 * len(chunks)
        run = torch.arange(len(lengths)).repeat_interleave(lengths)
        at = got.seq_lens[run] - cu[1:][run] + torch.arange(got.rows)
        assert torch.equal(positions[rows], at)
        request = torch.searchsorted(last, rows)
        assert torch.equal(got.requests[run].long(), request)
    assert taken > 50


@pytest.mark.parametrize(
    "chunks, pad, slots",
    [
        ([(0, 90_000, 90_008), (1, 7, 15)], 0, None),  # a decode's verify windows
        ([(0, 0, rings.RING)], 0, None),
        ([(0, 0, rings.RING + 100)], 0, None),  # no smaller pass
        ([(0, 0, 6000), (1, 0, 900)], 0, [None, 1]),  # under a ring's rows kept
    ],
)
def test_a_step_no_smaller_pass_holds_computes_every_row(chunks, pad, slots):
    builder = rings._builder()
    rings._stage(builder, [(0, 0, 9000)])
    assert builder.read_rows is not None
    rings._stage(builder, chunks, pad, slots)
    assert builder.read_rows is None


def test_a_pass_has_a_recorded_size(monkeypatch):
    """So the MoE of a server with prefill token graphs builds no kernel for it."""
    sizes = (512, 6144, 8192, 9216)
    bucket = lambda rows, phase: next(
        (n for n in sizes if n >= rows and phase == "prefill"), None
    )
    monkeypatch.setattr(dws.TokenGraph, "bucket", staticmethod(bucket))
    builder = rings._builder()
    rings._stage(builder, [(0, 0, 9000)], pad=216)
    assert len(builder.read_rows.index) == 6144
    rings._stage(builder, [(0, 0, 6000)], pad=144)  # recorded at 6144 itself
    assert builder.read_rows is None


def test_without_the_switch_nothing_is_staged(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    builder = rings._builder()
    rings._stage(builder, [(0, 0, 9000)])
    assert builder.read_rows is None
    assert not {"draft_read_index", "draft_read_runs"} & set(
        builder.model_runner.forward_vars
    )


def test_a_steps_metadata_carries_the_builders_rows():
    owner = SimpleNamespace(read_rows=None)
    # the rows are the step's: read behind its staging
    owner.stage_step = lambda *step: setattr(owner, "read_rows", step)
    metadata = SimpleNamespace(batch_id_per_q_token=0)
    builder = SimpleNamespace(
        state_owner=owner, prepare_prefill=lambda *a: (metadata, None)
    )
    batch = MagicMock(is_mixed=False)
    batch.state_maintenance_ops = SimpleNamespace(
        relocations=(), checkpoint_stores=(), checkpoint_restores=(), block_copies=()
    )
    build = backends.CommonAttentionBuilder.build
    build(builder, batch, 1, 8, 8, is_prefill=True)
    assert metadata.read_rows == (batch, 1, 8)


def _through_the_layer(monkeypatch):
    """From here on the draft's context write of a step finds garbage in the last tap, in every row but `ReadRows`';
    how many rows that were, a step each."""
    write, left_out = rings.m3.MiniMaxM3DSpark.write_context_kv, []

    def through_the_layer(model, taps, *args, **kw):
        read = model.builder.read_rows
        if read is not None:
            unread = torch.ones(len(taps[-1]), dtype=torch.bool)
            unread[read.index[: read.rows]] = False
            taps = [*taps[:-1], taps[-1].clone()]
            taps[-1][unread] = torch.nan
            left_out.append(int(unread.sum()))
        return write(model, taps, *args, **kw)

    build = rings._builder

    def builder():
        built = build()
        monkeypatch.setattr(rings.m3.MiniMaxM3DSpark, "builder", built, raising=False)
        return built

    monkeypatch.setattr(rings, "_builder", builder)
    monkeypatch.setattr(rings.m3.MiniMaxM3DSpark, "write_context_kv", through_the_layer)
    return left_out


@pytest.mark.parametrize("context_rows", [False, True])
def test_the_rings_never_take_a_row_the_layer_leaves_out(
    references, monkeypatch, context_rows
):
    """Beside or without ATOM_DSPARK_CTX_RING_ROWS the rings are those of a whole tap."""
    want = rings._serve(rings.STEPS, False, monkeypatch)
    left_out = _through_the_layer(monkeypatch)
    got = rings._serve(rings.STEPS, context_rows, monkeypatch)
    assert len(left_out) == len(got) and min(left_out) > 0
    for (_, *a), (_, *b) in zip(got, want):
        for x, y in zip(a, b):
            assert torch.equal(x.nan_to_num(7), y.nan_to_num(7))


@pytest.mark.parametrize("context_rows", [False, True])
def test_nor_do_a_conversations_rings_and_snapshots(
    references, monkeypatch, context_rows
):
    """In the bytes of the draft's own pool and of the target's blocks, over turns shorter and longer than a ring."""
    want, passes, _ = rings._converse(False, monkeypatch)
    left_out = _through_the_layer(monkeypatch)
    got, *_ = rings._converse(context_rows, monkeypatch)
    assert len(left_out) == len(passes) and min(left_out) > 0
    assert list(got) == list(want)
    for name, ring in want.items():
        assert torch.equal(got[name], ring), name


# ------------------------------------------------------------------ the op

# A ring of one block, 128 rows: of the prompts of 700, 420 and 140 tokens the first step's requests drop most rows.
SMALL = rings.dw.DraftWindow(window=100, read_page=16, lookahead=12, block_size=128)


def _step(monkeypatch, builder, chunks, pad=0, **context):
    """`logit._step` with the draft builder's rows on its metadata; and the rows somebody reads."""
    *args, head = logit._step(monkeypatch, chunks, pad=pad, **context)
    _, slots = rings._stage(builder, chunks, pad)
    logit.fc.get_forward_context().attn_metadata.read_rows = builder.read_rows
    return args, head, torch.nonzero(slots >= 0).flatten()


def _tapped_layer(**kw):
    last = logit._last_layer(**kw)
    last.tapped = True
    last.take_tap(torch.full((1000, logit.HIDDEN), torch.nan))
    return last


@pytest.mark.parametrize("mxfp8_out", [False, True])
def test_the_read_rows_equal_the_every_row_layers(monkeypatch, mxfp8_out):
    last, every = _tapped_layer(mxfp8_out=mxfp8_out), _tapped_layer()
    every.every_row = True
    if mxfp8_out:  # the reference attention rounds its output into the codes
        to_codes, fp8 = every.layer.self_attn.o_proj, logit.mha.aiter.dtypes.fp8
        every.layer.self_attn.o_proj = lambda x: to_codes(x.to(fp8))
    builder = rings._builder(SMALL)
    for chunks, pad in ((logit.MIDDLE, 0), (logit.LAST, 100)):
        last.tap.fill_(torch.nan)
        args, head, kept = _step(monkeypatch, builder, chunks, pad)
        read = builder.read_rows
        assert read.rows < len(args[0]) - pad and len(read.index) == 512
        got, want = last.forward(*args), every.forward(*args)
        for a, b in zip(logit._caches(last), logit._caches(every)):
            assert torch.equal(a, b) and a.any()
        torch.testing.assert_close(last.tap[kept], every.tap[kept])
        # and nobody's row is written
        written = ~last.tap.isnan().any(-1)
        assert torch.equal(torch.nonzero(written).flatten(), read.index[: read.rows])
        # the pass counts its real rows for the MoE, and the step's own counts are back
        assert last.layer.seen.pop() == (512, [read.rows])
        assert logit.fc.get_forward_context().context.running_tokens == len(args[0])
    torch.testing.assert_close(got[head], want[head])


def test_the_read_rows_are_selected_as_the_whole_step(monkeypatch):
    """The selection is told the step's rows, which pick the launches that settle a tie of
    two blocks, and not the step's plan of its scores: that is for the step's own rows.
    """
    seen, select = [], logit.index_topk.minimax_m3_index_topk

    def record(index_q, *args, step_rows, score_plan, **kw):
        seen.append((index_q.shape[0], step_rows, score_plan))
        return select(index_q, *args, **kw)

    monkeypatch.setattr(logit.index_topk, "minimax_m3_index_topk", record)
    last, builder = _tapped_layer(), rings._builder(SMALL)
    args, *_ = _step(monkeypatch, builder, logit.LAST, pad=100)
    step = logit.fc.get_forward_context().attn_metadata.sparse_attention_metadata
    step.prefill.score_plan = "plan"
    last.forward(*args)
    last.every_row = True
    last.forward(*args)
    rows = len(args[0]) - 100
    assert seen == [(builder.read_rows.rows, rows, None), (rows, None, "plan")]


def test_a_step_that_ends_no_prompt_still_fills_the_rings_rows(monkeypatch):
    last, builder = _tapped_layer(), rings._builder(SMALL)
    monkeypatch.setattr(lr, "region_output", lambda shape, **kw: torch.full(shape, 7.0))
    args, _, kept = _step(monkeypatch, builder, logit.MIDDLE)
    got = last.forward(*args)
    assert (got == 7).all() and not last.tap[kept].isnan().any()


@pytest.mark.parametrize("step", ["decode", "every row", "no smaller pass"])
def test_a_step_on_every_row_writes_the_whole_tap(monkeypatch, step):
    last, plain = _tapped_layer(), logit._last_layer()
    last.every_row, plain.every_row = step == "every row", True
    context = {"is_prefill": False} if step == "decode" else {}
    builder = rings._builder(SMALL)
    args, *_ = _step(monkeypatch, builder, logit.LAST, 10, **context)
    if step == "no smaller pass":
        assert builder.read_rows is None
    if step == "decode":  # the reference's rows are a prefill's
        last.layer.self_attn = plain.layer.self_attn = lambda **kw: kw["hidden_states"]
    assert torch.equal(last.forward(*args), plain.forward(*args))
    streams = []
    plain.final_norm = lambda *a: streams.append(logit._final_norm(*a)[1]) or (0, 0)
    plain.forward(*args)
    assert torch.equal(last.tap[: len(args[0])], streams[0])
    assert last.tap[len(args[0]) :].isnan().all()


@pytest.mark.parametrize("step", ["dummy", "draft"])
def test_a_dummy_step_and_the_drafts_own_leave_the_tap(monkeypatch, step):
    last, builder = _tapped_layer(), rings._builder(SMALL)
    context = {"is_dummy_run": True} if step == "dummy" else {"is_draft": True}
    args, *_ = _step(monkeypatch, builder, logit.LAST, **context)
    last.forward(*args)
    assert last.tap.isnan().all()


def test_a_tapped_layer_computes_every_row_until_it_has_the_buffer(monkeypatch):
    last = logit._last_layer()
    last = lr.LastLayer(last.layer, last.final_norm, logit.MAX_LEN, tapped=True)
    builder = rings._builder(SMALL)
    args, *_ = _step(monkeypatch, builder, logit.MIDDLE)
    last.forward(*args)
    assert last.layer.seen == [(800, None)]


def test_a_token_graph_recorded_on_a_dummy_step_fills_the_tap(monkeypatch):
    """The op's region is recorded once a bucket and runs live on every replay, on that step's rows."""
    region_graph = logit.region_graph
    monkeypatch.setattr(region_graph._Recorder, "begin", lambda self: None)
    monkeypatch.setattr(region_graph._Recorder, "end", lambda self: None)
    monkeypatch.setattr(region_graph, "weak_ref_tensor", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    last, every = _tapped_layer(), _tapped_layer()
    every.every_row = True
    logit._register(monkeypatch, last)
    builder, bucket = rings._builder(SMALL), 900
    held = [
        torch.zeros(bucket, dtype=torch.int64),
        torch.zeros(bucket, logit.HIDDEN),
        None,
        torch.zeros(bucket, logit.HIDDEN),
    ]
    logit._step(monkeypatch, logit.LAST, is_dummy_run=True)
    recorder = region_graph._Recorder(pool=None)
    monkeypatch.setattr(region_graph._local, "recorder", recorder, raising=False)
    output = lr.minimax_m3_last_layer(*held, logit.NAME)
    monkeypatch.setattr(region_graph._local, "recorder", None)
    (replay,) = [s for s in recorder._steps if isinstance(s, region_graph._EagerStep)]
    for chunks in (logit.MIDDLE, logit.LAST):
        last.tap.fill_(torch.nan)
        pad = bucket - sum(end - start for _, start, end in chunks)
        args, head, kept = _step(monkeypatch, builder, chunks, pad)
        for tensor, live in zip(held, args):
            if tensor is not None:
                tensor.copy_(live)
        replay()
        want = every.forward(*args)
        torch.testing.assert_close(last.tap[kept], every.tap[kept])
    torch.testing.assert_close(output[head], want[head])


def test_the_compiled_model_copies_no_tap_of_the_last_layer(monkeypatch):
    """The drafter's hooks are traced with the layers they sit on: the earlier layer's copy is in the graph, and the
    op, which writes the last layer's tap, ends it."""
    monkeypatch.setattr(drafter, "get_forward_context", logit.fc.get_forward_context)
    rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(mm, "get_pp_group", lambda: rank)
    monkeypatch.setattr(mm, "_enable_tbo", lambda: False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        mm,
        "fused_allreduce_gemma_rms_norm",
        lambda x, residual, norm, reduced=False: (norm(x + residual), x + residual),
    )
    model = logit._Model()
    first, second = model.layers
    first._tap_buf = second._tap_buf = None
    taps = [torch.full((1000, logit.HIDDEN), torch.nan) for _ in range(2)]
    last = lr.LastLayer(second, model._final_norm, logit.MAX_LEN, tapped=True)
    last.take_tap(taps[1])
    logit._register(monkeypatch, last)
    second.last_rows = logit.NAME
    for layer, tap in zip((first, second), taps):

        def write(tensor, tokens, tap=tap):
            tap[tokens] = tensor

        layer.register_forward_hook(
            drafter._aux_hook(
                lambda output, block: block.aux_hidden_state(output), write
            )
        )
    traced = []

    def backend(gm, example_inputs):
        traced.append([n for n in gm.graph.nodes if n.op == "call_function"])
        return gm

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    op = torch.ops.aiter.minimax_m3_last_layer
    cpu = torch.library.Library("aiter", "IMPL")  # the op is registered for the GPU
    cpu.impl("minimax_m3_last_layer", lr.minimax_m3_last_layer, "CPU")
    try:
        positions, x, *_ = logit._step(monkeypatch, logit.MIDDLE, is_dummy_run=True)
        compiled(None, positions, inputs_embeds=x)
        for tap in taps:
            tap.fill_(torch.nan)
        builder = rings._builder(SMALL)
        (positions, x, *_), _, kept = _step(monkeypatch, builder, logit.MIDDLE)
        compiled(None, positions, inputs_embeds=x)
    finally:
        cpu._destroy()
    (nodes,) = traced
    assert nodes[-1].target in (op, op.default)
    assert not taps[0][:800].isnan().any() and not taps[1][kept].isnan().any()
    read = builder.read_rows
    assert int((~taps[1].isnan().any(-1)).sum()) == read.rows < 800


# ------------------------------------------------------------------ the hook and the binding


def _config(state=True, taps=(0, 1), **changes):
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"],
        sliding_window=4096,
        dspark_target_layer_ids=list(taps),
    )
    speculative = SimpleNamespace(draft_model_hf_config=draft, num_speculative_tokens=7)
    return logit._config(
        **{
            "speculative_config": speculative,
            "dspark": SimpleNamespace(draft_window_state=state),
            **changes,
        }
    )


def _bound(monkeypatch, config, logits=False):
    """The model's `_bind_last_rows` with this switch on, and the logit rows' as told."""
    return logit._bound(config, switch=logits, monkeypatch=monkeypatch)


def _op(config):
    return config.compilation_config.static_forward_context[logit.NAME]


@pytest.mark.parametrize("logits", [False, True])
def test_the_op_takes_the_drafts_buffer(monkeypatch, logits):
    config = _config()
    model = _bound(monkeypatch, config, logits=logits)
    op, buffers = _op(config), [torch.zeros(4, 2), torch.zeros(4, 2)]
    assert op.tapped and op.every_row and op.tap is None
    mm.MiniMaxM3Model.set_aux_hidden_state_rows(model, (0, 1), buffers)
    assert op.tap is buffers[1] and not op.every_row
    # the hook on the last layer writes nothing, the others' as before
    layer = model.layers[1]
    output = torch.ones(4, 2), torch.ones(4, 2)
    assert layer.last_rows == logit.NAME and layer.aux_hidden_state(output) is None
    # a hidden-state export later: every row again, the tap with them
    model.compute_every_row()
    assert layer.last_rows is None and op.every_row and op.tap is buffers[1]


def test_the_logit_row_op_takes_no_buffer(monkeypatch):
    """Its conditions asked for no draft: a tap that shows up later is a reader of every row."""
    config = logit._config()
    model = _bound(monkeypatch, config, logits=True)
    buffers = [torch.zeros(4, 2), torch.zeros(4, 2)]
    mm.MiniMaxM3Model.set_aux_hidden_state_rows(model, (0, 1), buffers)
    op = _op(config)
    assert model.layers[1].last_rows is None and op.every_row and op.tap is None


def test_a_draft_that_taps_other_layers_keeps_every_row(monkeypatch):
    assert _bound(monkeypatch, _config(taps=(0,))) is None
    # nor does the op keep a layer the drafter hands no buffer of
    config = _config()
    model = _bound(monkeypatch, config)
    mm.MiniMaxM3Model.set_aux_hidden_state_rows(model, (0,), [torch.zeros(4, 2)])
    assert model.layers[1].last_rows is None and _op(config).every_row


@pytest.mark.parametrize(
    "config, why",
    [
        ({"state": False}, "a draft window kept as rings (draft_window_state)=False"),
        ({"taps": (0,)}, "a draft tap of this layer=False"),
        ({"speculative_config": None}, "(draft_window_state)=False"),
        ({"tensor_parallel_size": 2}, "TP 1=False"),
        ({"enable_expert_parallel": True}, "no EP or EPLB=False"),
    ],
)
def test_the_start_says_why_every_row(monkeypatch, caplog, config, why):
    monkeypatch.setattr(mm, "_logged_once", set())
    with caplog.at_level("INFO", logger="atom"):
        assert _bound(monkeypatch, _config(**config)) is None
    (line,) = [r.getMessage() for r in caplog.records if SWITCH in r.getMessage()]
    assert "last layer on the ring rows" in line and "OFF" in line
    assert why in line


@pytest.mark.parametrize(
    "name, value, why",
    [
        ("SPARSE_PREFILL_REUSE_TQ", "6", "attention tiles that divide 8 rows=False"),
        ("SPARSE_PREFILL_REUSE_TQ", "4", None),
        ("SPARSE_PREFILL_REUSE_MIN_ROWS", str(rings.RING + 1), "a ring's rows=False"),
        ("INDEX_SCORE_FLYDSL_MIN_ROWS", str(rings.RING + 1), "a ring's rows=False"),
        ("INDEX_SCORE_FLYDSL_MIN_ROWS", str(rings.RING), None),
    ],
)
def test_prefill_kernels_that_sum_these_rows_otherwise_keep_every_row(
    monkeypatch, caplog, name, value, why
):
    monkeypatch.setenv(f"ATOM_M3_{name}", value)
    monkeypatch.setattr(mm, "_logged_once", set())
    with caplog.at_level("INFO", logger="atom"):
        assert (_bound(monkeypatch, _config()) is None) == (why is not None)
    (line,) = [r.getMessage() for r in caplog.records if SWITCH in r.getMessage()]
    assert why is None or why in line


def test_the_start_says_it_serves(monkeypatch, caplog):
    monkeypatch.setattr(mm, "_logged_once", set())
    with caplog.at_level("INFO", logger="atom"):
        assert _bound(monkeypatch, _config()) is not None
    (line,) = [r.getMessage() for r in caplog.records if SWITCH in r.getMessage()]
    assert " ON " in line and "False" not in line


def test_the_taps_value_is_the_final_norms_residual(monkeypatch):
    """What the hook writes for a layer, its output plus the residual, is the norm's other output (TP 1)."""
    norm = logit.mm.MiniMaxM3Model._final_norm
    model = SimpleNamespace(norm=None, norm_input_reduced=False)
    monkeypatch.setattr(
        mm,
        "fused_allreduce_gemma_rms_norm",
        lambda x, residual, norm, reduced: ("normed", x + residual),
    )
    x, residual = torch.randn(2, 8, 4).bfloat16()
    hook = mm.MiniMaxM3DecoderLayer._aux_value
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: 1)
    normed, stream = MethodType(norm, model)(x, residual)
    assert normed == "normed" and torch.equal(stream, hook(x, residual))
