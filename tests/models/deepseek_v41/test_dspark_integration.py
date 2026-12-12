# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Draft loading and target-feature contracts, without full model weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import require_gpu_stack

from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
    begin_step,
    metadata_builder,
)

require_gpu_stack("aiter", reason="the draft stack builds AITER-backed layers")

from torch import nn

from atom.model_ops.attentions.deepseek_v41.backend import ENGRAM_ROWS
from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep
from atom.model_ops.deepseek_v41.mhc import SinglePassHCState
from atom.models.deepseek_v41.dspark import DeepseekV41DSpark
from atom.spec_decode.drafter import AuxCaptureSpec
from atom.spec_decode.dspark_proposer import DSparkProposer
from tests.attentions.deepseek_v41.helpers import metadata_buffers, stage_query_layout


def test_v41_draft_uses_shared_block_capture():
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(proposer.model)
    (block,) = proposer._declare_draft_graphs()
    assert block.capture_supported


@pytest.mark.parametrize("width", [1, 6])
def test_capture_builder_uses_full_query_width_and_serving_storage(width):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = V41PoolGeometry(
        1, ((0, 2),), 32, 128, 128, 32, speculative_tokens=5
    )
    # Enough PAGEs to hold a request that already owns a full window: capture
    # starts each synthetic request behind `window_size`, so the table it
    # builds spans `ceil((window_size + width) / block_size)` of them.
    builder.cache = PagedAttentionCache(builder.geometry, 16, 2, "cpu")
    builder.cache.backing.fill_(17)
    before = builder.cache.backing.clone()
    builder.block_size, builder.device = 16, "cpu"
    builder.max_num_batched_tokens = 12
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(2, 12, 9, geometry=builder.geometry)
    )
    prepared = []
    builder.prepare_model_inputs = lambda tokens, metadata: prepared.append(
        tokens.numel()
    )
    # The runner publishes the capture's query layout (`stage_and_build`).
    stage_query_layout(builder, (width, width), 2, 2 * width)
    metadata, context = builder.build_for_cudagraph_capture(2, width)
    assert prepared == [2 * width]
    assert context.running_tokens == context.scheduled_tokens == 2 * width
    assert not context.is_dummy_run and metadata.dummy
    assert metadata.step.running_tokens == metadata.step.scheduled_tokens == 2 * width
    # The bucket reaches the metadata, so `run_model` keys the right graph.
    assert metadata.step.max_q_len == metadata.max_seqlen_q == width
    # Behind a full window, not at 0: the capture has to record the branch a
    # replayed step takes, and at position 0 the compressor reads no history.
    start = builder.geometry.window_size
    assert metadata.step.positions.tolist() == list(range(start, start + width)) * 2
    assert metadata.step.decode
    assert metadata.cu_seqlens_q.tolist() == [0, width, 2 * width]
    assert metadata.cache is builder.cache
    assert (
        metadata.state_slot_out.data_ptr()
        == builder.model_runner.forward_vars["v4_meta_state_slot_out"].gpu.data_ptr()
    )
    assert torch.equal(builder.cache.backing, before)
    # The capture records Engram on no live token: it writes nothing on replay.
    assert builder.model_runner.forward_vars[ENGRAM_ROWS].np[0] == 0
    # One page, repeated, exactly as V4's capture builds its block table. A
    # capture runs a real forward, so every distinct page it names is a page
    # it writes; naming a run of them hands the block pool's first pages rows
    # a later request reads wherever its own prefill has not reached yet,
    # which surfaces as a fault in the prefill scorer hundreds of tokens later
    # and points nowhere near capture.
    assert set(
        metadata.step.block_tables[: metadata.step.scheduled_bs].flatten().tolist()
    ) == {0}
    with pytest.raises(ValueError, match="capture shape"):
        builder.build_for_cudagraph_capture(3, 6)


def test_draft_context_write_takes_its_steps_requests_rows(monkeypatch):
    """The draft projects its step's requests' rows at the step's positions:
    the rows past them are padding (batch id -1), which no window write
    takes, and the taps may hold more rows than either count."""
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    cache = PagedAttentionCache(
        V41PoolGeometry(1, ((0, 2),), 32, 4, 512, 32), 8, 4, "cpu"
    )
    step = begin_step(
        cache,
        [PagedRequest(0, 0, 0, 1, 0, (0,))],
        running_bs=2,
        running_tokens=2,
        plans={},
    )
    # Three distinct numbers, so a slice by the wrong one cannot pass.
    assert step.scheduled_tokens == 1 and step.running_tokens == 2
    written = []
    monkeypatch.setattr(
        cache,
        "write_window",
        lambda layer, keys, taken: written.append((layer, keys, taken)),
    )
    monkeypatch.setattr(
        "atom.utils.forward_context.get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_dummy_run=False),
            attn_metadata=SimpleNamespace(cache=cache, step=step),
        ),
    )
    draft = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(draft)
    draft.rope = object()
    draft.project_context = lambda taps: torch.cat(taps, -1).unsqueeze(0)
    attention = SimpleNamespace(
        spec=SimpleNamespace(layer_id=0),
        project_context=lambda hidden, positions, rope, packed: (hidden, positions),
    )
    draft.mtp = [SimpleNamespace(attn=attention)]
    aux = torch.arange(4 * 8, dtype=torch.float32).view(4, 8)
    # Three taps, as the proposer hands them; the rows are cut per tap. The
    # target's positions are not the ones the draft addresses by.
    draft.write_context_kv(aux.split([2, 4, 2], -1), torch.arange(100, 104))
    layer, (hidden, positions), taken = written.pop()
    assert not written and layer == 0 and taken is step
    torch.testing.assert_close(hidden, aux[: step.scheduled_tokens].unsqueeze(0))
    torch.testing.assert_close(positions, step.positions[: step.scheduled_tokens][None])


def test_draft_window_lands_its_steps_request_rows_alone(monkeypatch):
    """Through the real FP8 window write: a step of two requests (3 and 1
    rows) laid out 6 rows wide lands its request rows, each at its own
    position, and nothing for the padding past them; taps shorter than the
    request rows are refused rather than cut short."""
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    cache = PagedAttentionCache(
        V41PoolGeometry(1, ((0, 2),), 32, 4, 512, 32, kv_dtype="fp8"), 8, 4, "cpu"
    )
    step = begin_step(
        cache,
        [PagedRequest(0, 5, 0, 3, 0, (0,)), PagedRequest(1, 9, 3, 1, 1, (1,))],
        running_bs=3,
        running_tokens=6,
        plans={},
    )
    assert step.scheduled_tokens == 4 and step.running_tokens == 6
    data, scale = cache.ring_view(0)
    data.zero_()
    scale.zero_()
    monkeypatch.setattr(
        "atom.utils.forward_context.get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_dummy_run=False),
            attn_metadata=SimpleNamespace(cache=cache, step=step),
        ),
    )
    draft = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(draft)
    draft.rope = object()
    draft.project_context = lambda taps: torch.cat(taps, -1).unsqueeze(0)

    def keys(hidden, positions, rope, packed):
        # one byte a row: its tap value, as values and as scales
        rows = hidden[0, :, 0].to(torch.uint8)[:, None]
        return rows.expand(-1, 512), rows.expand(-1, 512 // 32)

    draft.mtp = [
        SimpleNamespace(attn=SimpleNamespace(spec=SimpleNamespace(layer_id=0),
                                             project_context=keys))
    ]  # fmt: skip
    # Eight tap rows, the four past the requests' a value no row may carry.
    taps = torch.tensor([10.0, 11, 12, 13, 99, 99, 99, 99])[:, None]
    draft.write_context_kv([taps], torch.arange(8))
    ring = cache.geometry.window(0, cache.num_pages).ring_slots
    landed = {
        int(row): int(data[row, 0])
        for row in torch.nonzero(data[:, 0]).flatten()
    }  # fmt: skip
    # slot 0 at positions 5, 6, 7; slot 1 at position 9
    expected = {5 % ring: 10, 6 % ring: 11, 7 % ring: 12, ring + 9 % ring: 13}
    assert landed == expected
    assert {int(r): int(scale[r, 0]) for r in landed} == expected
    with pytest.raises(ValueError, match="fewer than 4 rows"):
        draft.write_context_kv([taps[:3]], torch.arange(3))


def test_draft_context_write_follows_a_replayed_decoder(monkeypatch):
    """A replayed forward ran the decoder on its tail alone, and the draft's
    window comes from the decoder's rows (`BatchStep.decoder_step`): the taps
    hold the tail from row 0, written through the tail's step at its
    positions, its requests' rows alone; nothing at all by a forward that ran
    no decoder."""
    written = []
    outer = BatchStep.__new__(BatchStep)
    outer.replay = None
    cache = SimpleNamespace(
        window_fp8=False,
        write_window=lambda layer, keys, taken: written.append((keys, taken)),
    )
    monkeypatch.setattr(
        "atom.utils.forward_context.get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_dummy_run=False),
            attn_metadata=SimpleNamespace(cache=cache, step=outer),
        ),
    )
    draft = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(draft)
    draft.rope = object()
    draft.project_context = lambda taps: torch.cat(taps, -1).unsqueeze(0)
    draft.mtp = [
        SimpleNamespace(
            attn=SimpleNamespace(
                spec=SimpleNamespace(layer_id=0),
                project_context=lambda hidden, positions, rope, packed: (
                    hidden,
                    positions,
                ),
            )
        )
    ]
    aux = torch.arange(6 * 2, dtype=torch.float32).view(6, 2)
    # a middle chunk: its tail holds no request, the decoder ran on none
    outer.replay = SimpleNamespace(tail=SimpleNamespace(scheduled_tokens=0))
    draft.write_context_kv(aux.split(1, -1), torch.arange(6))
    assert not written
    # a tail of 4 rows, its first 2 real (the rest padding)
    tail = SimpleNamespace(scheduled_tokens=2, positions=torch.tensor([13, 14, 14, 14]))
    outer.replay = SimpleNamespace(tail=tail)
    draft.write_context_kv(aux.split(1, -1), torch.arange(10, 16))
    (hidden, positions), taken = written.pop()
    assert taken is tail
    torch.testing.assert_close(hidden, aux[:2].unsqueeze(0))
    assert positions.tolist() == [[13, 14]]


class ShiftBlock(nn.Module):
    def forward(self, state):
        return SinglePassHCState(state.residual + 100, state.pre_mix)


def capture_fixture(monkeypatch):
    draft = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(engram_layer_ids=())
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer._fused_meta = False  # the generic block metadata path
    proposer.model = draft
    proposer.speculative_config = SimpleNamespace(
        draft_model_hf_config=SimpleNamespace(dspark_target_layer_ids=(0,)),
        use_dspark=lambda: True,
    )
    proposer.config = SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=8),
        speculative_config=proposer.speculative_config,
    )
    proposer.max_num_tokens, proposer.device, proposer.dtype = 9, "cpu", torch.float32
    target = nn.Module()
    target.layers = nn.ModuleList([ShiftBlock()])
    proposer.runner = SimpleNamespace(model=target)
    context = SimpleNamespace(
        is_draft=False, ubatch_token_offset=2, ubatch_token_order=None
    )
    monkeypatch.setattr(
        "atom.spec_decode.drafter.get_forward_context",
        lambda: SimpleNamespace(context=context),
    )
    return proposer, target, context


def test_input_capture_uses_stream_mean_and_respects_offset_and_draft(monkeypatch):
    proposer, target, context = capture_fixture(monkeypatch)
    proposer.arm_aux_capture(target)
    residual = torch.arange(1 * 3 * 4 * 8).reshape(1, 3, 4, 8).float()
    pre = torch.zeros(1, 3, 4)
    pre[..., 0] = 1
    state = SinglePassHCState(residual, pre)
    output = target.layers[0](state)
    captured = proposer.aux_for(torch.empty(9, 8))[0]
    assert torch.equal(captured[2:5], residual.mean(-2).squeeze(0))
    assert not torch.equal(captured[2:5], state.collapse().squeeze(0))
    assert not torch.equal(captured[2:5], output.residual.mean(-2).squeeze(0))
    assert captured[:2].count_nonzero() == captured[5:].count_nonzero() == 0
    saved = captured.clone()
    context.is_draft = True
    target.layers[0](output)
    assert torch.equal(captured, saved)


def test_input_capture_writes_the_buffer_rows_through_arm_aux_capture(monkeypatch):
    """`arm_aux_capture` hands the V4.1 tap its `writes_into` destination: the
    tensor the tap returns is the capture buffer's own rows, so the hook copies
    nothing. Dropping the flag on the way in brings the copy back with equal
    values; this checks where the rows live, not only what they hold."""
    proposer, target, _ = capture_fixture(monkeypatch)
    returned = []
    tap = DeepseekV41DSpark._target_layer_input

    def recording_tap(inputs, block, out_for=None):
        returned.append(tap(inputs, block, out_for=out_for))
        return returned[-1]

    monkeypatch.setattr(
        DeepseekV41DSpark, "_target_layer_input", staticmethod(recording_tap)
    )
    proposer.arm_aux_capture(target)
    residual = torch.arange(1 * 3 * 4 * 8).reshape(1, 3, 4, 8).float()
    pre = torch.zeros(1, 3, 4)
    pre[..., 0] = 1
    target.layers[0](SinglePassHCState(residual, pre))
    captured = proposer.aux_for(torch.empty(9, 8))[0]
    assert len(returned) == 1
    assert returned[0].data_ptr() == captured[2].data_ptr()
    assert torch.equal(captured[2:5], residual.mean(-2).squeeze(0))


def test_output_capture_remains_default(monkeypatch):
    proposer, target, _ = capture_fixture(monkeypatch)
    proposer._aux_capture_spec = lambda: AuxCaptureSpec(
        (0,), 8, lambda output, block: output.residual.mean(-2).squeeze(0)
    )
    proposer.arm_aux_capture(target)
    output = target.layers[0](
        SinglePassHCState.from_embeddings(torch.zeros(1, 3, 8), 4)
    )
    assert torch.equal(
        proposer.aux_for(torch.empty(9, 8))[0][2:5], output.residual.mean(-2).squeeze(0)
    )


def test_input_tap_cannot_silently_skip_engram(monkeypatch):
    proposer, target, _ = capture_fixture(monkeypatch)
    proposer.model.config.engram_layer_ids = (0,)
    with pytest.raises(ValueError, match="Engram injection"):
        proposer.arm_aux_capture(target)


def test_decode_positions_use_accepted_prefix_and_full_reservation():
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = V41PoolGeometry(
        1, ((0, 2),), 32, 128, 128, 32, speculative_tokens=5
    )
    builder.cache = PagedAttentionCache(builder.geometry, 20, 5, "cpu")
    builder.block_size, builder.device = 16, "cpu"
    builder.model_runner = SimpleNamespace(
        # Deferred output (pp == 1): the verify window's shift is num_rejected.
        tokenID_processor=SimpleNamespace(
            num_rejected=np.array([0, 4]),
            verify_ctx_lens=lambda ctx: ctx - np.array([0, 4]),
            spec_status_owed=False,
        ),
        forward_vars=metadata_buffers(2, 4, 10, geometry=builder.geometry),
    )
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_final_chunk=None,
        replaying={},
        req_ids=(11, 22),
        total_seqs_num=2,
        total_tokens_num=4,
        state_slots_committed=(4, 1),
        num_spec_step=5,
        context_lens=np.array([135, 150]),
        num_scheduled_tokens=(1, 3),
        block_tables=(tuple(range(10)), tuple(range(10, 20))),
    )
    stage_query_layout(builder, batch.num_scheduled_tokens, 2, 4)
    metadata, actual = builder.prepare_decode(batch, 2, 4, 3)
    assert [span.position for span in metadata.step.requests] == [129, 140]
    assert actual.tolist() == [129, 140, 141, 142]
    assert metadata.step.tentative


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("two_source", [False, True], ids=["cat", "two_source"])
def test_draft_graph_replay_reads_serving_slots_after_reorder(monkeypatch, two_source):
    """The captured draft block replays on the serving slots. With the
    two-source path forced on, the source lists are rebuilt inside the graph
    from each replay's anchors into the buffers sized at max_num_seqs."""
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.deepseek_v41 import dspark as dspark_ops
    from atom.spec_decode.draft_graph import DraftGraph, StagedInput

    # Imported here: that module skips itself without a GPU.
    from tests.attentions.deepseek_v41.test_draft_fp8 import (
        assert_sources_equal,
        expected_sources,
    )

    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "1")
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = V41PoolGeometry(1, (), 16, 4, 512, 32, speculative_tokens=5)
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(4, 24, 2, "cuda", geometry=builder.geometry)
    )
    builder.cache = PagedAttentionCache(builder.geometry, 8, 4, "cuda")
    builder.block_size, builder.device = 16, "cuda"
    builder.max_num_batched_tokens = 24
    builder.prepare_model_inputs = lambda tokens, metadata: None
    metadata, context = builder.build_for_cudagraph_capture(4, 6)
    assert metadata.cache is builder.cache and not context.is_dummy_run
    assert (
        metadata.state_slot_out.data_ptr()
        == builder.model_runner.forward_vars["v4_meta_state_slot_out"].gpu.data_ptr()
    )
    live_context = SimpleNamespace(attn_metadata=metadata)
    monkeypatch.setattr(
        "atom.utils.forward_context.get_forward_context", lambda: live_context
    )
    draft = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    nn.Module.__init__(draft)
    draft.window_size = 4
    draft.embed = None  # This fixture exercises the window reader without embeddings.
    draft.draft_src_buffers = dspark_ops.DraftSrcBuffers(4, 5)
    monkeypatch.setattr(dspark_ops, "two_source_draft", lambda: two_source)
    draft.draft_kv_dtype = "auto"
    # Unshared, as the constructor leaves them: `block_backbone` then builds
    # the step's index lists itself (no `fused_draft_prologue`), the ones this
    # test checks; `draft_hidden` below never reads the embedding.
    draft.embed = draft.head = None
    layer = nn.Module()
    layer.attn = nn.Module()
    layer.attn.spec = SimpleNamespace(layer_id=0)
    draft.mtp = nn.ModuleList([layer])
    # Exercise the real cache reader and metadata contract; model arithmetic is
    # covered by the checkpoint runtime test, not replaced in that acceptance.
    # The step's source lists ride out with the result, so a replay's can be
    # checked against an eager build from the same anchors.
    draft.draft_hidden = lambda ids, pos, kv, kv_pos, step, **_: (
        kv[0],
        kv_pos,
        ids + 1,
        *(() if step.src_indices is None else step.src_indices),
    )
    graph = DraftGraph(
        forward=lambda bs, anchor_ids, anchor_positions: draft.block_backbone(
            anchor_ids, anchor_positions, 5
        ),
        capture_epilogue=True,
        inputs={
            "anchor_ids": StagedInput(),
            "anchor_positions": StagedInput(dtype=torch.int64),
        },
    ).bind(SimpleNamespace(max_num_seqs=4), "cuda")
    window = builder.cache.state.view("window")[0]
    window.normal_()
    before = builder.cache.backing.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.warmup(4)
    torch.cuda.current_stream().wait_stream(stream)
    if two_source:
        # Allocated by the eager warmup pass, before the capture.
        src_ptr = draft.draft_src_buffers.context.data_ptr()
    for slots, anchors in (
        ([3, 1, 0], [17, 12, 3]),
        ([2], [41]),
        ([0, 3, 1, 2], [5, 7, 13, 19]),
    ):
        builder._populate_state_slot_mappings(
            SimpleNamespace(state_slots_committed=slots), len(slots), 4
        )
        ids = torch.arange(len(slots), device="cuda", dtype=torch.int32)
        pos = torch.tensor(anchors, device="cuda", dtype=torch.int64)
        # The proposer stages every running row, the padding ones zero.
        pad = 4 - len(slots)
        staged = graph.stage(
            4,
            {
                "anchor_ids": torch.nn.functional.pad(ids, (0, pad)),
                "anchor_positions": torch.nn.functional.pad(pos, (0, pad)),
            },
        )
        actual, actual_pos, actual_ids, *actual_src = graph.run(4, **staged)
        expected = window[torch.tensor(slots, device="cuda")]
        torch.testing.assert_close(actual[: len(slots)], expected, rtol=0, atol=0)
        physical = torch.arange(builder.cache.geometry.ring_slots, device="cuda")
        expected_pos = (
            pos[:, None] - (pos[:, None] - physical) % builder.cache.geometry.ring_slots
        )
        torch.testing.assert_close(
            actual_pos[: len(slots)], expected_pos, rtol=0, atol=0
        )
        torch.testing.assert_close(actual_ids[: len(slots)], ids + 1, rtol=0, atol=0)
        if two_source:
            ring = builder.cache.geometry.ring_slots
            _, indices, _ = dspark_ops.draft_step_indices(
                staged["anchor_positions"], ring, draft.window_size, 5
            )
            assert_sources_equal(
                dspark_ops.DraftSrcIndices(*actual_src),
                expected_sources(indices, ring),
            )
            assert draft.draft_src_buffers.context.data_ptr() == src_ptr
        else:
            assert not actual_src
            assert draft.draft_src_buffers.context is None
        assert torch.equal(builder.cache.backing, before)
    assert graph.is_captured(4)


def test_engram_rows_carry_live_tokens_and_dead_flags():
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = V41PoolGeometry(1, ((0, 2),), 32, 128, 128, 32)
    builder.cache = PagedAttentionCache(builder.geometry, 16, 2, "cpu")
    builder.block_size, builder.device = 16, "cpu"
    builder.max_num_batched_tokens = 12
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(2, 12, 9, geometry=builder.geometry)
    )
    rows = builder.model_runner.forward_vars[ENGRAM_ROWS]
    # request 1's tokens 1..2 are an image (no ids of their own)
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_final_chunk=None,
        replaying={},
        req_ids=(0, 1),
        num_scheduled_tokens=(2, 3),
        context_lens=(2, 3),
        state_slots_committed=(0, 1),
        block_tables=((0,), (1,)),
        total_seqs_num=2,
        total_tokens_num=5,
        multimodal_data={1: {"embedding_spans": [(1, 2)]}},
    )
    builder._prepare(batch, 2, 8)
    assert rows.np[0] == 5
    assert rows.np[1:6].tolist() == [0, 0, 0, 1, 1]
    assert rows.gpu[:6].tolist() == rows.np[:6].tolist()
    # a capture's synthetic batch: no live token
    builder._prepare(batch, 2, 8, engram_live=False)
    assert rows.np[0] == 0


def test_armed_capture_keeps_the_extract_its_hooks_run(monkeypatch):
    """A mono step bypasses the hooks, so it needs the same function."""
    proposer, target, _ = capture_fixture(monkeypatch)
    proposer.aux_extract = None

    def extract(output, block):
        return output.residual.mean(-2).squeeze(0)

    proposer._aux_capture_spec = lambda: AuxCaptureSpec((0,), 8, extract)
    proposer.arm_aux_capture(target)
    assert proposer.aux_extract is extract
