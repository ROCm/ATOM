# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_STAGE_BESIDE_DRAFT on the CPU: which steps are staged beside the draft pass
before them, on which stream each piece of a forward's preparation lands and what the
streams wait for, that the ids' launch held back is the one of every other step, and
when there is none because the pass wrote its ids into the input ids itself."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def mod():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            side=load("atom.model_engine.side_staging"),
            h2d=load("atom.utils.h2d"),
            utils=load("atom.utils"),
            runner=load("atom.model_engine.model_runner"),
            proposer=load("atom.spec_decode.dspark_proposer"),
        )


ANCHORS = torch.tensor([7]), torch.tensor([9])  # a pass's: position, id


class Streams:
    """Stand-ins for `torch.cuda`'s streams and events, and what ran on which."""

    def __init__(self, monkeypatch):
        self.log, self.now = [], "main"
        cuda = SimpleNamespace(
            Stream=lambda device: self.stream("side"),
            Event=lambda: self.event("read"),
            stream=self.on,
            current_stream=lambda: self.stream(self.now),
        )
        for name, value in vars(cuda).items():
            monkeypatch.setattr(torch.cuda, name, value)

    def stream(self, name):
        return SimpleNamespace(
            name=name, wait_event=lambda e: self.log.append((name, "wait", e.name))
        )

    def event(self, name):
        return SimpleNamespace(
            name=name,
            record=lambda stream=None: self.log.append(
                (stream.name if stream else self.now, "record", name)
            ),
            synchronize=lambda: None,
        )

    @contextmanager
    def on(self, stream):
        before, self.now = self.now, stream.name
        try:
            yield
        finally:
            self.now = before

    def ran(self, what, result=None):
        return lambda *a, **k: self.log.append((self.now, "run", what)) or result


def runner_of(mod, monkeypatch, streams, on=True, slots=1, drafter=None):
    monkeypatch.setattr(mod.side.envs, "ATOM_STAGE_BESIDE_DRAFT", on, raising=False)
    owner = mod.h2d.PublicationOwner("cpu", streams.event("staged"))
    ids, positions = (
        mod.utils.CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)
        for _ in range(2)
    )
    groups = {
        "token_inputs": owner.group("token_inputs", (owner.bind(ids, "input_ids"),)),
        "decode_metadata": owner.group(
            "decode_metadata", (owner.bind(positions, "positions"),)
        ),
        "other": object(),
    }
    processor = SimpleNamespace(
        holds_fill=False,
        drafts_in_place=False,
        fill_held_ids=streams.ran("fill", True),
        input_ids=ids,
        draft_token_ids=torch.zeros(1, 3, dtype=torch.int32),
        async_copy_stream=streams.stream("copies"),
    )
    builder = SimpleNamespace(expects_device_verdict=lambda batch: batch.expected)
    model = SimpleNamespace(drafts_written_ahead=None, block_with_verify=False)
    held = SimpleNamespace(pass_reads_own_buffers=True, lossless=None, model=model)
    return SimpleNamespace(
        device="cpu",
        drafter=held if drafter is None else drafter,
        forward_done_event=streams.event("done"),
        h2d_owner=owner,
        h2d_groups=groups,
        buffers=(ids, positions),
        _h2d_owners=[owner] * slots,
        tokenID_processor=processor,
        attn_metadata_builder=builder,
    )


def batch_of(expected=True, moves=False, ids=None):
    maintenance = SimpleNamespace(empty=not moves)
    return SimpleNamespace(
        expected=expected, state_maintenance_ops=maintenance, next_token_ids=ids
    )


def side_of(mod, monkeypatch, streams, **kw):
    runner = runner_of(mod, monkeypatch, streams, **kw)
    return mod.side.SideStaging.declare(runner), runner


def test_the_drafter_learns_of_it(mod, monkeypatch):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch))
    assert side is not None and runner.drafter.side_staging is side
    # and its head where the next step reads the ids it will give
    held, ids = runner.drafter.model.next_step_drafts, runner.buffers[0].gpu
    assert held.data_ptr() == ids[1:].data_ptr() and held.shape == (3,)


@pytest.mark.parametrize(
    "case",
    [
        {"on": False},
        {"slots": 2},
        {"drafter": SimpleNamespace(pass_reads_own_buffers=False, lossless=None)},
        {"drafter": SimpleNamespace(pass_reads_own_buffers=True, lossless=object())},
        {"drafter": SimpleNamespace()},
    ],
)
def test_a_deployment_it_does_not_cover_has_none(mod, monkeypatch, case):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch), **case)
    assert side is None and not hasattr(runner.drafter, "side_staging")


def test_only_the_step_right_behind_a_pass_that_told_is_taken(mod, monkeypatch):
    side, _ = side_of(mod, monkeypatch, Streams(monkeypatch))
    assert not side.takes(batch_of())
    side.metadata_read(*ANCHORS)
    assert side.takes(batch_of()) and not side.takes(batch_of())


@pytest.mark.parametrize("change", [{"expected": False}, {"moves": True}, {"ids": [1]}])
def test_any_other_step_is_staged_on_the_compute_stream(mod, monkeypatch, change):
    streams = Streams(monkeypatch)
    side, runner = side_of(mod, monkeypatch, streams)
    side.metadata_read(*ANCHORS)
    streams.log.clear()
    with side.staging(batch_of(**change)):
        assert not runner.tokenID_processor.holds_fill
        streams.ran("prepare")()
    assert streams.log == [("main", "run", "prepare")] and not side.steps
    # it was the step behind that pass: the next one is behind another
    assert not side.takes(batch_of())


def forward(mod, side, runner, streams, batch):
    """`ModelRunner.forward` up to the target's launch."""

    class Reached(Exception):
        pass

    stub = mock.MagicMock(profiler=None, side_staging=side)
    inputs = (torch.zeros(1), None, None, None, True, False)

    def prepare(batch):
        streams.ran("prepare")()
        if not runner.tokenID_processor.holds_fill:
            runner.tokenID_processor.fill_held_ids()
        return inputs

    def run_model(*a):
        streams.ran("target")()
        raise Reached

    stub._gate_staging_reuse.side_effect = streams.ran("gate")
    stub.prepare_model.side_effect = prepare
    stub._stage_step.side_effect = streams.ran("model's")
    stub._mark_staging_h2d_enqueued.side_effect = runner.h2d_owner.completion.record
    stub.run_model.side_effect = run_model
    context = SimpleNamespace(spec_decode_metadata=None)
    with (
        mock.patch.object(mod.runner, "get_forward_context", lambda: context),
        pytest.raises(Reached),
    ):
        mod.runner.ModelRunner.forward(stub, batch)


PLAIN = [
    ("main", "run", "gate"),
    ("main", "run", "prepare"),
    ("main", "run", "fill"),
    ("main", "run", "model's"),
    ("main", "record", "staged"),
    ("main", "run", "target"),
]


def test_a_forward_beside_the_draft(mod, monkeypatch):
    streams = Streams(monkeypatch)
    side, runner = side_of(mod, monkeypatch, streams)
    batch = batch_of(expected=True)
    batch.structured_requests = batch.required_channel = None
    side.metadata_read(*ANCHORS)
    forward(mod, side, runner, streams, batch)
    assert streams.log == [
        ("main", "record", "read"),
        ("side", "wait", "read"),
        ("side", "run", "gate"),
        ("side", "run", "prepare"),
        ("side", "run", "model's"),
        ("side", "record", "staged"),
        ("main", "wait", "staged"),
        ("main", "run", "fill"),
        ("main", "run", "target"),
    ]
    assert side.steps == 1 and not side.unfilled
    assert not runner.tokenID_processor.holds_fill
    # the step behind it, whose pass told nothing, runs as without the switch
    for other in (side, None):
        streams.log.clear()
        forward(mod, other, runner, streams, batch)
        assert streams.log == PLAIN


def test_behind_a_block_made_by_the_verify_the_event_stands_on_the_copies_stream(
    mod, monkeypatch
):
    """None on the forward's stream, whose own event the copies wait for already, and
    no second stream that waits for that one."""
    streams = Streams(monkeypatch)
    side, runner = side_of(mod, monkeypatch, streams)
    for made in (True, False):  # said anew by every pass
        streams.log.clear()
        runner.drafter.model.block_with_verify = made
        side.metadata_read(*ANCHORS)
        with side.staging(batch_of()):
            streams.ran("prepare")()
        copies = [("copies", "wait", "done"), ("copies", "record", "read")]
        assert streams.log == [
            *(copies if made else [("main", "record", "read")]),
            ("side", "wait", "read"),
            ("side", "run", "prepare"),
            ("main", "wait", "staged"),
            ("main", "run", "fill"),
        ]


def test_the_tokens_go_up_with_the_metadata(mod, monkeypatch):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch))
    own, (ids, positions) = runner.h2d_groups, runner.buffers
    side.metadata_read(*ANCHORS)
    with side.staging(batch_of()):
        runner.h2d_owner.begin()
        tokens = runner.h2d_groups["token_inputs"]
        metadata = runner.h2d_groups["decode_metadata"]
        assert tokens is metadata and runner.h2d_groups["other"] is own["other"]
        ids.np[:] = 5
        tokens.set_counts({"input_ids": 3})
        positions.np[:] = 6
        metadata.set_count(positions, 4)
        metadata.publish()
        runner.h2d_owner.finish()
    assert ids.gpu.tolist() == [5, 5, 5, 0] and positions.gpu.tolist() == [6] * 4
    # the next step has them apart again
    assert runner.h2d_groups is own and own["token_inputs"] is not tokens


@pytest.mark.parametrize("case", ["ahead", "a copy", "none"])
def test_the_pass_is_known_by_the_ids_it_gave(mod, monkeypatch, case):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch))
    processor, model = runner.tokenID_processor, runner.drafter.model
    if case != "none":
        model.drafts_written_ahead = torch.zeros(1, 8, dtype=torch.int32)
        processor.draft_token_ids = model.drafts_written_ahead[:1, :3]
    if case == "a copy":  # another pass's
        processor.draft_token_ids = processor.draft_token_ids.clone()
    if case == "ahead":  # then `_stage_input_ids` holds nothing back
        processor.fill_held_ids = lambda: False
    side.metadata_read(*ANCHORS)
    with side.staging(batch_of()):
        assert processor.holds_fill and processor.drafts_in_place is (case == "ahead")
    assert not processor.holds_fill and not processor.drafts_in_place
    assert (side.steps, side.unfilled) == (1, case == "ahead")


def test_a_failed_preparation_leaves_nothing_held(mod, monkeypatch):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch))
    groups = runner.h2d_groups
    side.metadata_read(*ANCHORS)
    with pytest.raises(ValueError), side.staging(batch_of()):
        raise ValueError
    assert not runner.tokenID_processor.holds_fill and not side.steps
    assert runner.h2d_groups is groups


def processor_of(mod, monkeypatch, tokens=8):
    """The runner's, ahead of a verify step of one request, and its batch."""
    p = object.__new__(mod.runner.tokenIDProcessor)
    gpu = torch.arange(100, 164, dtype=torch.int32)
    lens, cu = np.array([tokens]), np.array([0, tokens])
    where = SimpleNamespace(
        deferred_curr=np.array([0]), deferred_prev=np.array([0]), new_curr=np.array([])
    )
    vars(p).update(
        use_spec=True,
        is_deferred_out=True,
        prev_batch=object(),
        prev_token_ids=torch.tensor([5]),
        draft_token_ids=torch.arange(7).view(1, 7),
        pre_num_decode_token_per_seq=8,
        input_ids=SimpleNamespace(np=np.zeros(64, np.int32), gpu=gpu),
        decode_src=SimpleNamespace(
            np=np.zeros(4, np.int32), gpu=torch.zeros(4, dtype=torch.int32)
        ),
        get_token_locations=lambda batch, row_offset: where,
        runner=SimpleNamespace(
            attn_metadata_builder=SimpleNamespace(
                decode_spans=lambda batch: (1, lens, cu)
            ),
            graphs_off=False,
            capture_sizes=[2, 1],
            forward_vars={"cu_seqlens_q": SimpleNamespace(gpu=torch.tensor(cu))},
        ),
    )
    batch = SimpleNamespace(
        scheduled_tokens=np.zeros(8, np.int32),
        total_tokens_num=tokens,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=tokens,
        total_seqs_num_prefill=0,
        is_mixed=False,
        num_spec_step=tokens - 1,
    )
    fills = []
    monkeypatch.setattr(
        mod.runner, "fill_deferred_decode_ids", lambda *a, **k: fills.append((a, k))
    )
    return p, batch, fills


@pytest.mark.parametrize("held", [False, True])
def test_the_fill_held_back_is_every_other_steps(mod, monkeypatch, held):
    p, batch, fills = processor_of(mod, monkeypatch)
    gpu, group = p.input_ids.gpu, mock.Mock()
    p.holds_fill = held
    ids, locs = p._stage_input_ids(batch, 8, group)
    assert ids.tolist() == gpu[:8].tolist() == list(range(100, 108))
    assert locs is p.get_token_locations(batch, 0)
    assert len(fills) == group.publish.call_count == (not held)
    assert group.set_counts.call_args.args[0]["input_ids"] == 8
    assert p.fill_held_ids() is held
    assert not p.fill_held_ids()  # once a step
    ((into, starts, rows, last, drafts), how) = fills[0]
    assert len(fills) == 1 and how == {"max_tokens_per_seq": 8, "width": 8}
    assert into.data_ptr() == gpu.data_ptr() and starts.tolist() == [0, 8]
    assert rows.shape == (1,) and last is p.prev_token_ids
    assert drafts is p.draft_token_ids


def test_a_step_whose_drafts_are_in_place_takes_the_anchor_alone(mod, monkeypatch):
    p, batch, fills = processor_of(mod, monkeypatch)
    p.holds_fill = p.drafts_in_place = True
    group = mock.Mock()
    ids, locs = p._stage_input_ids(batch, 8, group)
    # the drafts, which an upload of the scheduler's ids would undo, stay
    assert ids.tolist() == p.input_ids.gpu[:8].tolist() == [5, *range(101, 108)]
    assert group.set_counts.call_args.args[0] == {"decode_src": 1, "batch_info": 3}
    assert locs is p.get_token_locations(batch, 0) and not group.publish.called
    assert not p.fill_held_ids() and not fills


@pytest.mark.parametrize("case", ["a shorter span", "a wider graph", "a new request"])
def test_any_other_step_is_filled_all_the_same(mod, monkeypatch, case):
    tokens = 5 if case == "a shorter span" else 8
    p, batch, fills = processor_of(mod, monkeypatch, tokens)
    p.holds_fill = p.drafts_in_place = True
    if case == "a wider graph":
        p.runner.capture_sizes = [2]
    if case == "a new request":
        batch.scheduled_spec_decode_tokens = np.zeros((1, 7), np.int32)
        none = SimpleNamespace(
            deferred_curr=np.array([], int),
            deferred_prev=np.array([], int),
            new_curr=np.array([0]),
        )
        p.get_token_locations = lambda batch, row_offset: none
    group = mock.Mock()
    p._stage_input_ids(batch, 8, group)
    assert group.set_counts.call_args.args[0]["input_ids"] == tokens
    assert p.input_ids.gpu[0] == 100 and p.fill_held_ids() and len(fills) == 1


@pytest.mark.parametrize("told", [False, True])
def test_the_pass_tells_between_its_metadata_and_its_block(mod, told):
    log, anchors, ids = [], object(), object()
    drafter = object.__new__(mod.proposer.DSparkProposer)
    vars(drafter).update(
        _verify_scheduler=None,
        mtp_k=3,
        model=SimpleNamespace(),
        runner=SimpleNamespace(
            forward_vars={"batch_info": SimpleNamespace(gpu=torch.zeros(3))}
        ),
        _build_paged_block_metadata=lambda *a, **k: log.append("metadata"),
        _publish_draft_shape=lambda *a, **k: log.append("shape"),
    )
    if told:
        drafter.side_staging = SimpleNamespace(
            metadata_read=lambda *held: log.append(held == (anchors, ids))
        )
    block = SimpleNamespace(
        run=lambda *a, **k: log.append("block") or (torch.zeros(3, 5), None),
        label=lambda *a: "test",
    )
    context = SimpleNamespace(context=SimpleNamespace(running_bs=3, is_prefill=False))
    metadata = SimpleNamespace(is_mixed=False, max_seqlen_k=64)
    drafter._propose_with_draft(
        block,
        context,
        metadata,
        {"anchor_positions": anchors, "anchor_ids": ids},
        scheduled_bs=2,
    )
    assert log == ["metadata", "shape", *([True] if told else []), "block"]


@pytest.mark.parametrize("ring", [False, True])
def test_only_a_window_rings_pass_reads_its_own_buffers(mod, ring):
    drafter = object.__new__(mod.proposer.DSparkProposer)
    if ring:
        drafter._ring_kv = object()
    assert drafter.pass_reads_own_buffers is ring


@pytest.mark.parametrize("case", ["right", "position", "anchor", "ids"])
def test_the_check_behind_a_verify(mod, monkeypatch, case):
    side, runner = side_of(mod, monkeypatch, Streams(monkeypatch))
    side.check()  # no pass yet
    side.metadata_read(torch.tensor([29]), torch.tensor([9]))
    first = 31 if case == "position" else 30
    ids = [9 + (case == "anchor"), 1, 2, 3 + (case == "ids")]
    runner.forward_vars = {
        "positions": SimpleNamespace(gpu=torch.arange(first, first + 4))
    }
    vars(runner.tokenID_processor).update(
        draft_token_ids=torch.tensor([[1, 2, 3]]),
        input_ids=SimpleNamespace(gpu=torch.tensor(ids)),
    )
    if case == "right":
        return side.check()
    with pytest.raises(RuntimeError, match="staging beside the draft"):
        side.check()
