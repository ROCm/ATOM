# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Runner wiring only; storage and protocol tests do not require this import."""

import weakref
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = None  # bound by `_runner_module` for the whole file


@pytest.fixture(scope="module", autouse=True)
def _runner_module():
    """The real runner module; AITER and Triton are stood in for on a CPU job."""
    global runner_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        yield runner_module


@pytest.fixture(autouse=True)
def isolated_topology(monkeypatch):
    # No sequence/context parallelism here; under the CPU stand-ins the real
    # group queries would return mocks.
    monkeypatch.setattr(runner_module, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)


def sampling_group(buffers):
    """The `sampling` members `prepare_sample` records counts for, as the real
    `PublicationGroup` (CPU count scratch only; nothing is published)."""
    from atom.utils.h2d import PublicationGroup

    names = [*buffers, "required_channel_states", "logprob_request_indices"]
    return PublicationGroup(
        None, "sampling", [SimpleNamespace(name=n, buffer=n) for n in names]
    )


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_postprocess_submits_prefill_or_final_broadcast_counts(
    monkeypatch, verified, pcp_size
):
    """Packing must use the post-broadcast verdict, not stale local counts."""
    bs = 2
    verdict = torch.tensor([[1, 2], [4, 3], [91, 92]], dtype=torch.int32)
    broadcast_verdict = torch.tensor([[2, 1], [3, 4], [93, 94]], dtype=torch.int32)
    sampled = torch.tensor([[3, 4, 0], [5, 6, 0]], dtype=torch.int32)
    spec = (
        SimpleNamespace(
            bonus_logits_indices=torch.tensor([1, 3]),
            target_logits_indices=torch.tensor([0, 2]),
        )
        if verified
        else None
    )
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=spec),
    )
    monkeypatch.setattr(
        runner_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: pcp_size)
    monkeypatch.setattr(
        runner_module,
        "get_pcp_group",
        lambda: SimpleNamespace(
            broadcast=lambda value, src: (
                broadcast_verdict if value is verdict else value
            )
        ),
    )

    class StatusSubmitted(Exception):
        pass

    send_status = mock.Mock(side_effect=StatusSubmitted)
    processor = SimpleNamespace(
        is_deferred_out=True,
        zero_spec_counts=torch.zeros(128, dtype=torch.int32),
        prev_batch=None,
        prev_rejected_num=None,
        prev_bonus_num=None,
        prepare_sampled_ids=mock.Mock(return_value=({7: (3,), 8: (5,)}, None)),
        spec_status_queue=SimpleNamespace(send=send_status),
    )
    runner = SimpleNamespace(
        tokenID_processor=processor,
        sampler=mock.Mock(return_value=sampled[:, 0]),
        rejection_sampler=SimpleNamespace(
            forward=mock.Mock(return_value=(sampled, verdict)),
        ),
        drafter=SimpleNamespace(lossless=None),
        forward_done_event=mock.Mock(),
        _served=None,
        _settle_outputs=None,
        structured_output=None,
        _pp_last_async_out=False,
    )
    with pytest.raises(StatusSubmitted):
        runner_module.ModelRunner.postprocess(
            runner,
            SimpleNamespace(
                total_seqs_num=bs,
                is_mixed=False,
                temperatures=np.ones(bs, np.float32),
                return_logprobs=[False] * bs,
                any_logprobs=False,
                required_channel=None,
                structured_requests=None,
                num_spec_step=2 if verified else 0,
            ),
            torch.ones(bs),
            None,
            None,
            True,
            runner_module.LmHeadOutput(None, torch.zeros(4, 8)),
            hidden_states=None,
        )
    send_status.assert_called_once()
    counts = send_status.call_args.args[0]
    if verified:
        expected = broadcast_verdict if pcp_size > 1 else verdict
        assert counts.data_ptr() == expected.data_ptr()
        torch.testing.assert_close(counts, expected[:2])
    else:
        torch.testing.assert_close(counts, torch.zeros((2, bs), dtype=torch.int32))
        assert counts.data_ptr() == processor.zero_spec_counts.data_ptr()
    assert counts.is_contiguous()
    assert send_status.call_args.kwargs["ready"] is runner.forward_done_event


class _Reached(Exception):
    pass


@pytest.mark.parametrize("all_greedy", [False, True])
@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize("armed", [False, True])
def test_a_filtered_batch_reaches_one_law_for_every_draw(
    monkeypatch, verified, armed, all_greedy
):
    """The ratio verify gets the drafter's q and the batch's own `top_ks`/`top_ps`; the
    bonus and an unarmed exact-match draw stay `Sampler`'s, one law per
    process. An all-greedy verify asks for neither."""
    bs = 2
    temperatures, top_ks, top_ps = torch.ones(bs), torch.tensor([5, 0]), 0.9
    spec = (
        SimpleNamespace(
            bonus_logits_indices=torch.tensor([1, 3]),
            target_logits_indices=torch.tensor([0, 2]),
            cu_num_draft_tokens=torch.tensor([1, 2]),
        )
        if verified
        else None
    )
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=spec),
    )
    monkeypatch.setattr(
        runner_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    ratio = object() if armed else None
    lossless = SimpleNamespace(verify_inputs=mock.Mock(return_value=ratio))
    drafter = SimpleNamespace(lossless=lossless)
    runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(zero_spec_counts=torch.zeros(8)),
        sampler=mock.Mock(side_effect=None if verified else _Reached),
        rejection_sampler=SimpleNamespace(forward=mock.Mock(side_effect=_Reached)),
        drafter=drafter,
        _served=None,
        _settle_outputs=None,
        structured_output=None,
    )
    runner.sampler.sample_verification_tokens = mock.Mock(
        return_value=torch.zeros(bs, dtype=torch.int32)
    )
    # A filtered batch is not the fused picks' (`Sampler.verify_picks`) path.
    runner.sampler.fuses_verify_picks = mock.Mock(return_value=False)
    with pytest.raises(_Reached):
        runner_module.ModelRunner.postprocess(
            runner,
            SimpleNamespace(
                total_seqs_num=bs,
                temperatures=np.ones(bs, np.float32),
                return_logprobs=[False] * bs,
                any_logprobs=False,
                required_channel=None,
                structured_requests=None,
                num_spec_step=2 if verified else 0,
            ),
            temperatures,
            top_ks,
            top_ps,
            all_greedy,
            runner_module.LmHeadOutput(None, torch.zeros(4, 8)),
            hidden_states=None,
        )
    runner.sampler.assert_called_once()
    if not verified:
        return
    if all_greedy:
        lossless.verify_inputs.assert_not_called()
        assert runner.rejection_sampler.forward.call_args.kwargs["ratio"] is None
        assert not runner.sampler.sample_verification_tokens.called
        return
    passed_bs, passed_temps, passed_ks, passed_ps = (
        lossless.verify_inputs.call_args.args
    )
    assert passed_bs == bs and passed_temps is temperatures
    assert passed_ks is top_ks and passed_ps is top_ps
    assert runner.rejection_sampler.forward.call_args.kwargs["ratio"] is ratio
    # Unarmed, the exact-match draw is the flag-off law, as the bonus is.
    assert runner.sampler.sample_verification_tokens.called is not armed


@pytest.mark.parametrize(
    "ks, ps",
    [
        ([4, 4], [0.9, 0.9]),
        ([4, 4], [0.9, 0.7]),
        ([4, 4], [1.0, 1.0]),
        ([4], [0.9]),
    ],
    ids=["uniform-p", "per-row-p", "no-p", "bs1"],
)
def test_a_uniform_k_reaches_the_sampler_as_a_scalar(ks, ps):
    """As on the default path, whatever top-p sits beside it: keeping top-k
    ties is `Sampler`'s rule alone (`Sampler._per_row_k`)."""
    import numpy as np

    bs = len(ks)
    buffers = {
        name: SimpleNamespace(np=np.zeros(4, dtype), gpu=torch.zeros(4))
        for name, dtype in (
            ("temperatures", np.float32),
            ("top_ks", np.int32),
            ("top_ps", np.float32),
        )
    }
    group = sampling_group(buffers)
    runner = SimpleNamespace(forward_vars=buffers, verify_head=None)
    batch = SimpleNamespace(
        total_seqs_num=bs,
        temperatures=np.ones(bs, np.float32),
        top_ks=np.array(ks, np.int32),
        top_ps=np.array(ps, np.float32),
        required_channel=None,
        structured_requests=None,
    )
    _, top_ks, _, _, _ = runner_module.ModelRunner.prepare_sample(runner, batch, group)
    assert type(top_ks) is int and top_ks == ks[0]
    assert group.counts[group.indices["top_ks"]] is None


@pytest.mark.parametrize(
    "ks, ps", [([-1, -1], [1.0, 1.0]), ([4, 4], [0.9, 0.9]), ([4, -1], [1.0, 0.7])]
)
def test_a_lossless_draft_gets_every_rows_filters_published(ks, ps):
    """The draft samples within each row's own filters, read from the target's
    buffers, so they are published whatever the batch holds: off and uniform
    filters included. `Sampler` and the verify still get the batch's scalars
    where it is uniform, so a uniform filter keeps its own variant."""
    bs = len(ks)
    buffers = {
        name: SimpleNamespace(np=np.zeros(4, dtype), gpu=torch.zeros(4))
        for name, dtype in (
            ("temperatures", np.float32),
            ("top_ks", np.int32),
            ("top_ps", np.float32),
        )
    }
    group = sampling_group(buffers)
    runner = SimpleNamespace(
        forward_vars=buffers,
        drafter=SimpleNamespace(
            lossless=SimpleNamespace(stage=mock.Mock()),
            stage_sampling=lambda batch, bs, group: None,
        ),
        _verifies_drafts=lambda batch, is_prefill: not is_prefill,
        _is_pure_middle_chunk=lambda batch: False,
    )
    batch = SimpleNamespace(
        total_seqs_num=bs,
        temperatures=np.ones(bs, np.float32),
        top_ks=np.array(ks, np.int32),
        top_ps=np.array(ps, np.float32),
        required_channel=None,
        structured_requests=None,
        is_dummy_run=False,
        total_tokens_num_prefill=0,
    )
    _, top_ks, top_ps, _, _ = runner_module.ModelRunner.prepare_sample(
        runner, batch, group
    )
    assert buffers["top_ks"].np[:bs].tolist() == ks
    np.testing.assert_array_equal(buffers["top_ps"].np[:bs], np.float32(ps))
    assert group.counts[group.indices["top_ks"]] == bs
    assert group.counts[group.indices["top_ps"]] == bs
    if len(set(ks)) == 1 and ks[0] != -1:
        assert top_ks == ks[0]
    if len(set(ps)) == 1 and ps[0] < 1.0:
        assert top_ps == np.float32(ps[0])
    if len(set(ps)) > 1:
        assert top_ps.data_ptr() == buffers["top_ps"].gpu.data_ptr()


@pytest.mark.parametrize(
    "temps, prefill, verifies",
    [([0.0, 0.0], 0, False), ([0.0, 0.7], 0, True), ([0.0, 0.7], 3, False)],
    ids=["all-greedy", "sampled", "prefill"],
)
def test_the_draft_q_lookup_is_gated_like_its_consumer(temps, prefill, verifies):
    """`postprocess` asks for the ratio verify's q only on a forward that
    scores drafts and is not all greedy; staging looks q up under the same
    gate, so no verify reads bases a skipped step left stale."""
    bs = len(temps)
    buffers = {
        name: SimpleNamespace(np=np.zeros(4, dtype), gpu=torch.zeros(4))
        for name, dtype in (
            ("temperatures", np.float32),
            ("top_ks", np.int32),
            ("top_ps", np.float32),
        )
    }
    group = sampling_group(buffers)
    staged = mock.Mock()
    runner = SimpleNamespace(
        forward_vars=buffers,
        drafter=SimpleNamespace(
            lossless=SimpleNamespace(stage=staged),
            stage_sampling=lambda batch, bs, group: None,
        ),
        _verifies_drafts=lambda batch, is_prefill: not is_prefill,
        _is_pure_middle_chunk=lambda batch: False,
    )
    batch = SimpleNamespace(
        total_seqs_num=bs,
        temperatures=np.array(temps, np.float32),
        top_ks=np.full(bs, -1, np.int32),
        top_ps=np.ones(bs, np.float32),
        required_channel=None,
        structured_requests=None,
        is_dummy_run=False,
        total_tokens_num_prefill=prefill,
    )
    *_, all_greedy, _ = runner_module.ModelRunner.prepare_sample(runner, batch, group)
    consumer_reads_q = not all_greedy and runner._verifies_drafts(batch, prefill > 0)
    assert consumer_reads_q is verifies
    assert staged.call_args.kwargs["verifies"] is verifies
    # Into the publication the sampling inputs ride: one upload.
    assert staged.call_args.args[2] is group


@pytest.mark.parametrize("max_num_seqs", [1, 64])
def test_output_capacity_follows_server_limit_and_warmup_floor(max_num_seqs):
    runner = SimpleNamespace(
        config=SimpleNamespace(
            pipeline_parallel_size=1, kv_transfer_config={}, max_num_seqs=max_num_seqs
        ),
        attn_family=SimpleNamespace(has_recurrent_state=False),
        device="cuda",
    )
    with (
        mock.patch.object(runner_module, "CpuGpuBuffer"),
        mock.patch.object(torch.cuda, "Stream"),
        mock.patch.object(torch, "zeros") as zeros,
    ):
        processor = runner_module.tokenIDProcessor(
            runner, 1024, use_spec=True, num_spec_tokens=5
        )
    request_capacity = max(max_num_seqs, 2)
    assert processor._draft_token_ids_queue.capacity == request_capacity * 5
    assert processor.spec_status_queue.capacity == request_capacity * 2
    zeros.assert_called_once_with(
        2 * request_capacity, dtype=torch.int32, device="cuda"
    )
    assert processor.recv_draft_token_ids().size == 0
    assert processor.recv_spec_status() == (None, None)


class _FakeGpuTensor:
    """What send_to_cpu_async sees of a GPU tensor: `.to` makes a host copy."""

    def __init__(self, values):
        self.values = values

    def to(self, device, non_blocking=False):
        return self.values.clone()


@pytest.fixture
def cpu_processor(monkeypatch):
    def empty(*args, pin_memory=False, **kwargs):
        return original_empty(*args, **kwargs)

    original_empty = torch.empty
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: mock.MagicMock())
    processor = object.__new__(runner_module.tokenIDProcessor)
    processor.async_copy_stream = mock.Mock()
    processor._output_request_capacity = 4
    processor.num_spec_tokens = 2
    processor.clean()
    return processor


def _record_alive_at(event, refs):
    seen = []
    event.synchronize.side_effect = lambda: seen.append(
        [ref() is not None for ref in refs]
    )
    return seen


def test_sampled_sources_are_held_until_recv_has_waited_on_copy_done(
    cpu_processor,
):
    """The handle owns the GPU ids and logprobs until their copy is waited on."""
    processor = cpu_processor
    ids = _FakeGpuTensor(torch.tensor([3, 4], dtype=torch.int32))
    logprobs = _FakeGpuTensor(torch.tensor([-0.5, -1.5]))
    refs = [weakref.ref(ids), weakref.ref(logprobs)]
    copy_done = mock.Mock()
    seen = _record_alive_at(copy_done, refs)
    processor.send_to_cpu_async(
        ids, processor.token_ids_cpu, mock.Mock(), copy_done, gpu_logprobs=logprobs
    )
    del ids, logprobs
    assert all(ref() is not None for ref in refs)

    token_ids = processor.recv_async_output(processor.token_ids_cpu)
    assert seen == [[True, True]]
    assert all(ref() is None for ref in refs)
    assert processor.token_ids_cpu == []
    assert token_ids.tolist() == [3, 4]
    assert processor.recv_logprobs().tolist() == [-0.5, -1.5]


def test_clean_waits_for_every_queued_copy_before_dropping_it(cpu_processor):
    processor = cpu_processor
    ids = _FakeGpuTensor(torch.tensor([3, 4], dtype=torch.int32))
    status = torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)
    draft = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
    refs = [weakref.ref(t) for t in (ids, status, draft)]
    copy_done = mock.Mock()
    processor.send_to_cpu_async(ids, processor.token_ids_cpu, mock.Mock(), copy_done)
    processor.spec_status_queue.send(status)
    processor.send_draft_token_ids_to_cpu(draft)
    events = [
        copy_done,
        processor.spec_status_queue._pending[0].copy_done,
        processor._draft_token_ids_queue._pending[0].copy_done,
    ]
    seen = [_record_alive_at(event, refs) for event in events]
    del ids, status, draft

    processor.clean()
    # Each copy is waited on exactly once, while its own source is held.
    for i, alive in enumerate(seen):
        assert len(alive) == 1 and alive[0][i]
    assert all(ref() is None for ref in refs)
    assert processor.token_ids_cpu == []
    assert processor.recv_spec_status() == (None, None)
    assert processor.recv_draft_token_ids().size == 0


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_an_armed_runner_binds_the_draft_and_arms_the_ratio_verify(
    monkeypatch, armed, block
):
    """Armed, the runner binds the draft to its filters, keeps top-k ties and
    arms the ratio verify (scratch and compile) for the model dtype and the
    drafter's verify rule; unarmed it touches none of them."""
    import numpy as np

    top_ks = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32), np=np.zeros(4))
    lossless = (
        SimpleNamespace(bind_target=mock.Mock(), block_verify=block) if armed else None
    )
    model = SimpleNamespace(vocab_size=160)
    runner = SimpleNamespace(
        drafter=SimpleNamespace(lossless=lossless, model=model, mtp_k=3),
        forward_vars={"top_ks": top_ks},
        sampler=SimpleNamespace(keep_ties=mock.Mock()),
        rejection_sampler=SimpleNamespace(arm_ratio=mock.Mock()),
        device="cpu",
    )
    config = SimpleNamespace(max_num_seqs=8, torch_dtype=torch.bfloat16)
    runner_module.ModelRunner._arm_lossless(runner, config)
    if not armed:
        runner.sampler.keep_ties.assert_not_called()
        runner.rejection_sampler.arm_ratio.assert_not_called()
        return
    lossless.bind_target.assert_called_once_with(runner.forward_vars, model)
    runner.sampler.keep_ties.assert_called_once_with(top_ks.gpu)
    runner.rejection_sampler.arm_ratio.assert_called_once_with(
        8, 3, 160, torch.bfloat16, "cpu", block=block
    )


def test_last_pp_stage_defers_ids_and_collects_them_in_order(monkeypatch):
    """Over the IPC boundary the last stage returns PP_OUTPUT_PENDING first."""
    done = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setattr(runner_module.torch.cuda, "Event", lambda: done)
    runner = SimpleNamespace(_pp_pending_out=[], structured_output=None)
    defer = runner_module.ModelRunner._defer_pp_last_output
    for ids, tokens in (([7, 9], [11, 12]), ([8], [13])):
        pending = defer(runner, SimpleNamespace(req_ids=ids), torch.tensor(tokens))
        assert pending == runner_module.PP_OUTPUT_PENDING
    first = runner_module.ModelRunner.pp_collect_output(runner)
    second = runner_module.ModelRunner.pp_collect_output(runner)
    assert (first.req_ids, first.token_ids) == ([7, 9], [(11,), (12,)])
    assert (second.req_ids, second.token_ids) == ([8], [(13,)])
    assert first.num_rejected.tolist() == [0, 0] and first.draft_token_ids is None


class _DeviceIds:
    """Sampled ids still on the device: logs every copy and host read."""

    def __init__(self, values, log):
        self.values, self.log = values, log

    def to(self, device, non_blocking=False):
        self.log.append(("d2h", non_blocking))
        return self.values.clone()

    def tolist(self):
        self.log.append(("host read",))
        return self.values.tolist()

    def view(self, *shape):
        return self.values.view(*shape)


def _last_stage_step(monkeypatch, async_out, drafter):
    """One sampling step through the last PP stage's `postprocess`: its result,
    the log of its device and host operations, and the runner."""
    log = []
    cu_seqlens_q = torch.tensor([0, 5, 9])
    metadata = SimpleNamespace(cu_seqlens_q=cu_seqlens_q)

    class Event:
        def __init__(self, name="ids copied"):
            self.name = name

        def record(self, stream=None):
            log.append(("record", self.name))

        def synchronize(self):
            log.append(("wait", self.name))

    monkeypatch.setattr(runner_module.torch.cuda, "Event", Event)
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=None, attn_metadata=metadata),
    )
    monkeypatch.setattr(
        runner_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    processor = SimpleNamespace(
        is_deferred_out=False,
        prev_batch=None,
        zero_spec_counts=torch.zeros(8, dtype=torch.int32),
    )
    processor.prepare_sampled_ids = MethodType(
        runner_module.tokenIDProcessor.prepare_sampled_ids, processor
    )
    ids = _DeviceIds(torch.tensor([11, 12], dtype=torch.int32), log)
    runner = SimpleNamespace(
        tokenID_processor=processor,
        sampler=mock.Mock(return_value=ids),
        forward_done_event=Event("forward done"),
        attn_metadata_builder=SimpleNamespace(
            commit_speculative_state=lambda md, rows: log.append(
                ("commit", md is metadata, rows.tolist())
            )
        ),
        propose_draft_token_ids=mock.Mock(return_value=np.array([[3, 4], [5, 6]])),
        _draft_input_ids=lambda batch, hidden: hidden,
        _served=None,
        _settle_outputs=None,
        _tp_seeded=None,
        structured_output=None,
        _pp_last_async_out=async_out,
        _pp_pending_out=[],
    )
    if drafter is not None:
        runner.drafter = SimpleNamespace(
            lossless=None,
            context_kv_only=drafter == "context-only",
            verify_scheduler=None,
            prepare_inputs=lambda bs: cu_seqlens_q[1 : bs + 1] - 1,
        )
    for name in (
        "_defer_pp_last_output",
        "_commit_target_step",
        "_draft_or_commit",
        "_join_draft_kv",
    ):
        method = getattr(runner_module.ModelRunner, name)
        setattr(runner, name, MethodType(method, runner))
    bs = 2
    batch = SimpleNamespace(
        req_ids=[7, 9],
        total_seqs_num=bs,
        is_mixed=False,
        temperatures=np.zeros(bs, np.float32),
        return_logprobs=[False] * bs,
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
    )
    out = runner_module.ModelRunner.postprocess(
        runner,
        batch,
        torch.zeros(bs),
        None,
        None,
        True,
        runner_module.LmHeadOutput(None, torch.zeros(bs, 8)),
        hidden_states=torch.zeros(9, 4),
    )
    return out, log, runner


def _output_fields(out):
    fields = dict(vars(out))
    fields.pop("_req_id_to_idx")
    return {
        k: (v.dtype, v.tolist()) if isinstance(v, np.ndarray) else v
        for k, v in fields.items()
    }


@pytest.mark.parametrize("drafter", [None, "context-only"])
def test_last_pp_stage_reads_no_sampled_id_before_returning(monkeypatch, drafter):
    """The deferring last stage only queues the ids' copy, then a context-only
    drafter's commit; the host waits for them in collect alone."""
    out, log, runner = _last_stage_step(monkeypatch, True, drafter)
    assert out == runner_module.PP_OUTPUT_PENDING
    commit = [("commit", True, [4, 8])] if drafter else []
    assert log == [
        ("record", "forward done"),
        ("d2h", True),
        ("record", "ids copied"),
        *commit,
    ]
    runner.propose_draft_token_ids.assert_not_called()
    log.clear()
    collected = runner_module.ModelRunner.pp_collect_output(runner)
    assert log == [("wait", "ids copied")]
    assert collected.token_ids == [(11,), (12,)]


@pytest.mark.parametrize("drafter", [None, "context-only"])
def test_deferred_last_stage_output_matches_the_synchronous_one(monkeypatch, drafter):
    """The deferred output is the synchronous one (ids, order, counts), and a
    context-only drafter commits the same rows."""
    sync_out, sync_log, _ = _last_stage_step(monkeypatch, False, drafter)
    assert ("host read",) in sync_log
    pending, log, runner = _last_stage_step(monkeypatch, True, drafter)
    assert pending == runner_module.PP_OUTPUT_PENDING
    deferred = runner_module.ModelRunner.pp_collect_output(runner)
    assert _output_fields(deferred) == _output_fields(sync_out)
    assert deferred.req_ids == [7, 9] and deferred.token_ids == [(11,), (12,)]
    commits = [entry for entry in log if entry[0] == "commit"]
    assert commits == [entry for entry in sync_log if entry[0] == "commit"]


def test_a_proposing_drafter_keeps_the_synchronous_output(monkeypatch):
    """Its draft ids reach the host in `prepare_draft_ids`, so it is not deferred."""
    out, log, runner = _last_stage_step(monkeypatch, True, "proposing")
    assert out.draft_token_ids.tolist() == [[3, 4], [5, 6]]
    assert ("host read",) in log and runner._pp_pending_out == []


_DEFERS = {
    "need_logprobs": False,
    "constraints": None,
    "spec": None,
    "deferred": False,
    "settle": None,
}


@pytest.mark.parametrize(
    "case, defers",
    [
        ({}, True),
        ({"drafter": "context-only"}, True),
        ({"need_logprobs": True}, False),
        ({"constraints": object()}, False),
        # a verify step: its rows carry drafts the collect would not strip
        ({"spec": object()}, False),
        # ids that reach the host a step late are not this step's
        ({"deferred": True}, False),
        # the model settles a served step before its ids leave
        ({"settle": lambda deferred: None}, False),
        ({"drafter": "proposing"}, False),
        # a confidence schedule's ell rides on the synchronous output
        ({"drafter": "context-only", "verify_scheduler": object()}, False),
    ],
)
def test_only_a_step_whose_output_collect_rebuilds_whole_defers(case, defers):
    """The deferral holds only where `pp_collect_output` rebuilds the
    synchronous output; every other step keeps the synchronous path."""
    knobs = {**_DEFERS, "drafter": None, **case}
    drafter = None
    if knobs["drafter"] is not None:
        drafter = SimpleNamespace(
            context_kv_only=knobs["drafter"] == "context-only",
            verify_scheduler=knobs.get("verify_scheduler"),
        )
    runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(is_deferred_out=knobs["deferred"]),
        _settle_outputs=knobs["settle"],
    )
    got = runner_module._defers_pp_last_output(
        runner, knobs["need_logprobs"], knobs["constraints"], knobs["spec"], drafter
    )
    assert got is defers


@pytest.mark.parametrize("relay", [False, True])
def test_a_middle_stage_waits_for_the_relayed_aux_where_it_packs_it(monkeypatch, relay):
    """IPC boundary, middle stage: receive, forward, the aux block's wait and pack,
    then the send of the forward's own outputs."""
    seen = []
    mode = SimpleNamespace(
        assert_shape_contract=lambda *args: None,
        sync=SimpleNamespace(prefill_across_dp=[True]),
        use_cudagraph=False,
        running_tokens=4,
        scheduled_tokens=4,
        pcp_groups=None,
    )
    context = SimpleNamespace(
        scheduled_bs=1, running_bs=1, is_prefill=True, positions=None, forward_mode=mode
    )
    forward = SimpleNamespace(context=context, attn_metadata=None, ubatch_slices=None)
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: forward)
    monkeypatch.setattr(runner_module, "build_run_label", lambda **kwargs: "prefill")
    stage = SimpleNamespace(world_size=4, is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(runner_module, "get_pp_group", lambda: stage)
    out = SimpleNamespace(tensors={"hidden_states": torch.zeros(4, 8)})
    rx = SimpleNamespace(
        recv=lambda: ("received", "aux in"), finish_aux=lambda: seen.append("wait aux")
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(prefill_context_parallel_size=1),
        sp_mega_moe=None,
        _graphs_hold_outputs=False,
        _detailed_label_suffix=lambda batch: "",
        _setup_pp_shared_indexer=lambda: None,
        _dynamic_chunking=mock.Mock(),
        model=lambda *args, **kw: seen.append(kw["intermediate_tensors"]) or out,
        _pp_ipc=True,
        _pp_ipc_rx=rx,
        _pp_ipc_receiver=lambda: rx,
        _pp_ipc_sender=lambda: SimpleNamespace(send=lambda *sent: seen.append(sent)),
        pp_aux_relay=None,
    )
    if relay:
        runner.pp_aux_relay = SimpleNamespace(
            pack=lambda aux, rows: seen.append(("pack", aux, rows)) or "aux out"
        )
    runner._finish_pp_aux = lambda: runner_module.ModelRunner._finish_pp_aux(runner)
    assert runner_module.ModelRunner.run_model(runner, torch.zeros(4)) is None
    aux = ["wait aux", ("pack", "aux in", 4)] if relay else []
    assert seen == ["received", *aux, (out, "aux out" if relay else None)]
