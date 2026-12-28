# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Runner wiring only; storage and protocol tests do not require this import."""

import itertools
import sys
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

runner_module = None  # bound by `_runner_module` for the whole file


def attach_host_mirror(*args):
    return runner_module.attach_host_mirror(*args)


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
        prepare_sampled_ids=mock.Mock(return_value=({7: (3,), 8: (5,)}, None, None)),
        spec_status_queue=SimpleNamespace(send=send_status),
    )
    runner = SimpleNamespace(
        tokenID_processor=processor,
        sampler=mock.Mock(return_value=sampled[:, 0]),
        rejection_sampler=SimpleNamespace(
            verify=mock.Mock(return_value=(sampled, verdict)),
        ),
        drafter=SimpleNamespace(lossless=None),
        forward_done_event=mock.Mock(),
        _served=None,
        _settle_outputs=None,
        structured_output=None,
        _pp_last_async_out=False,
        _return_routed_experts=False,
    )
    batch = SimpleNamespace(
        total_seqs_num=bs,
        is_mixed=False,
        temperatures=np.ones(bs, np.float32),
        return_logprobs=[False] * bs,
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=2 if verified else 0,
    )
    with pytest.raises(StatusSubmitted):
        runner_module.ModelRunner.postprocess(
            runner,
            batch,
            runner_module._step_sampling(
                batch, torch.ones(bs), None, None, True, False
            ),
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
def test_a_filtered_batch_reaches_one_law_for_every_sample(
    monkeypatch, verified, armed, all_greedy
):
    """Armed and sampled, the ratio verify gets the drafter's inputs for the
    batch's own temperatures and `top_ks`/`top_ps` and samples the bonus itself;
    otherwise the bonus and an exact-match sample are `Sampler`'s, one law per
    process. An all-greedy verify samples no target."""
    bs = 2
    temperatures, top_ks, top_ps = torch.ones(bs), torch.tensor([5, 0]), 0.9
    spec = (
        SimpleNamespace(
            bonus_logits_indices=torch.tensor([1, 3]),
            target_logits_indices=torch.tensor([0, 2]),
            cu_num_draft_tokens=torch.tensor([1, 2]),
            num_spec_steps=1,
            input_ids=torch.zeros(4, dtype=torch.int64),
        )
        if verified
        else None
    )
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=spec),
    )
    rejection_module = sys.modules[runner_module.RejectionSampler.__module__]
    monkeypatch.setattr(
        rejection_module, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    ratio_verify = mock.Mock(side_effect=_Reached)
    monkeypatch.setattr(rejection_module, "ratio_verify", ratio_verify)
    lossless = (
        SimpleNamespace(
            verify_inputs=mock.Mock(),
            ratio_spec=rejection_module.RatioVerifySpec(False, False),
        )
        if armed
        else None
    )
    rejection = runner_module.RejectionSampler()
    rejection.forward = mock.Mock(side_effect=_Reached)
    runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(zero_spec_counts=torch.zeros(8)),
        sampler=mock.Mock(side_effect=None if verified else _Reached),
        rejection_sampler=rejection,
        drafter=SimpleNamespace(lossless=lossless),
        _served=None,
        _settle_outputs=None,
        structured_output=None,
    )
    runner.sampler.sample_verification_tokens = mock.Mock(
        return_value=torch.zeros(bs, dtype=torch.int32)
    )
    # A filtered batch is not the fused picks' (`Sampler.verify_picks`) path.
    runner.sampler.fuses_verify_picks = mock.Mock(return_value=False)
    batch = SimpleNamespace(
        total_seqs_num=bs,
        temperatures=np.ones(bs, np.float32),
        return_logprobs=[False] * bs,
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=2 if verified else 0,
    )
    sampling = runner_module._step_sampling(
        batch, temperatures, top_ks, top_ps, all_greedy, False
    )
    with pytest.raises(_Reached):
        runner_module.ModelRunner.postprocess(
            runner,
            batch,
            sampling,
            runner_module.LmHeadOutput(None, torch.zeros(4, 8)),
            hidden_states=None,
        )
    if not verified:
        runner.sampler.assert_called_once()
        return
    by_ratio = armed and not all_greedy
    assert ratio_verify.called is by_ratio
    assert rejection.forward.called is not by_ratio
    if by_ratio:
        passed_bs, passed_sampling = lossless.verify_inputs.call_args.args
        assert passed_bs == bs and passed_sampling is sampling
        assert sampling.temperatures is temperatures
        assert sampling.top_ks is top_ks and sampling.top_ps is top_ps
        assert not runner.sampler.called
        assert not runner.sampler.sample_verification_tokens.called
        return
    if armed:
        lossless.verify_inputs.assert_not_called()
    # Off the ratio verify, the bonus and the exact-match sample are the
    # flag-off law.
    runner.sampler.assert_called_once()
    assert runner.sampler.sample_verification_tokens.called is not all_greedy


@pytest.mark.parametrize(
    "ks, ps",
    [
        ([4, 4], [0.9, 0.9]),
        ([4, 4], [0.9, 0.7]),
        ([4, 4], [1.0, 1.0]),
        ([4], [0.9]),
    ],
    ids=["uniform-p", "per-request-p", "no-p", "bs1"],
)
def test_a_uniform_k_reaches_the_sampler_as_a_scalar(ks, ps):
    """As on the default path, whatever top-p sits beside it: keeping top-k
    ties is `Sampler`'s rule alone (`Sampler._per_token_k`)."""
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
    _, top_ks, _, _, _ = runner_module.ModelRunner.prepare_sample(
        runner, batch, group, bs
    )
    assert type(top_ks) is int and top_ks == ks[0]
    assert group.counts[group.indices["top_ks"]] is None


@pytest.mark.parametrize(
    "ks, ps", [([-1, -1], [1.0, 1.0]), ([4, 4], [0.9, 0.9]), ([4, -1], [1.0, 0.7])]
)
def test_a_lossless_draft_gets_every_requests_filters_published(ks, ps):
    """The draft samples within each request's own filters, read from the target's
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
        runner, batch, group, bs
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
    # The block runs padded past the scheduled requests (a capture size).
    running_bs = bs + 2
    *_, all_greedy, _ = runner_module.ModelRunner.prepare_sample(
        runner, batch, group, running_bs
    )
    consumer_reads_q = not all_greedy and runner._verifies_drafts(batch, prefill > 0)
    assert consumer_reads_q is verifies
    assert staged.call_args.kwargs["verifies"] is verifies
    # The race decides on the rows the block runs, not the scheduled ones.
    assert staged.call_args.kwargs["running_bs"] == running_bs
    # Into the publication the sampling inputs ride: one upload.
    assert staged.call_args.args[2] is group


@pytest.mark.parametrize("max_num_seqs", [1, 64])
def test_output_capacity_follows_server_limit_and_warmup_floor(max_num_seqs):
    runner = SimpleNamespace(
        config=SimpleNamespace(
            pipeline_parallel_size=1,
            kv_transfer_config={},
            max_num_seqs=max_num_seqs,
            enable_dwdp=False,
        ),
        attn_family=SimpleNamespace(has_recurrent_state=False),
        device="cuda",
        _return_routed_experts=False,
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
    processor.return_routed_experts = False
    processor.async_copy_stream = mock.Mock()
    processor._output_request_capacity = 4
    processor.num_spec_tokens = 2
    processor.clean()
    return processor


@pytest.fixture
def r3_processor(cpu_processor):
    """`cpu_processor` built with routed-expert replay on, as `__init__` sets
    the flag before its `clean()`."""
    cpu_processor.return_routed_experts = True
    cpu_processor.clean()
    return cpu_processor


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
        SimpleNamespace(
            bind_target=mock.Mock(),
            ratio_spec=sys.modules[
                runner_module.RejectionSampler.__module__
            ].RatioVerifySpec(block, True),
        )
        if armed
        else None
    )
    model = SimpleNamespace(vocab_size=160)
    runner = SimpleNamespace(
        drafter=SimpleNamespace(lossless=lossless, model=model, mtp_k=3),
        forward_vars={"top_ks": top_ks},
        sampler=SimpleNamespace(keep_ties=mock.Mock()),
        rejection_sampler=SimpleNamespace(arm_ratio=mock.Mock()),
        device="cpu",
        model=torch.nn.Module(),
    )
    config = SimpleNamespace(max_num_seqs=8, torch_dtype=torch.bfloat16)
    runner_module.ModelRunner._arm_lossless(runner, config)
    if not armed:
        runner.sampler.keep_ties.assert_not_called()
        runner.rejection_sampler.arm_ratio.assert_not_called()
        return
    lossless.bind_target.assert_called_once_with(runner.forward_vars, runner.drafter)
    runner.sampler.keep_ties.assert_called_once_with(top_ks.gpu)
    runner.rejection_sampler.arm_ratio.assert_called_once_with(
        8,
        3,
        160,
        torch.bfloat16,
        "cpu",
        spec=lossless.ratio_spec,
        vocab_shard_counts=(1,),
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
        _step_override=None,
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


@pytest.mark.parametrize("delegated", [False, True])
def test_the_post_forward_stores_go_to_the_state_owner(delegated):
    """`_run_post_forward_state_stores` hands the batch's post-forward stores
    to the builder holding the state (a draft's, where it delegates), and
    does nothing for a batch without any."""
    copies = []

    def copier(name):
        return lambda stores, restores, descriptor_slot: copies.append(
            (name, stores, restores)
        )

    owner = SimpleNamespace(execute_paged_state_copies=copier("owner"))
    builder = SimpleNamespace(
        state_owner=owner if delegated else None,
        execute_paged_state_copies=copier("builder"),
    )
    runner = SimpleNamespace(attn_metadata_builder=builder, _fv_ring=[{}])
    runner.state_builder = runner_module.ModelRunner.state_builder.fget(runner)
    runner._post_forward_descriptor_slots = lambda: (
        runner_module.ModelRunner._post_forward_descriptor_slots(runner)
    )
    runner._post_forward_steps = 0
    run = runner_module.ModelRunner._run_post_forward_state_stores
    run(runner, SimpleNamespace(state_maintenance_ops=None))
    run(
        runner,
        SimpleNamespace(state_maintenance_ops=SimpleNamespace(post_forward_stores=())),
    )
    assert copies == []
    ops = SimpleNamespace(post_forward_stores=("store",))
    run(runner, SimpleNamespace(state_maintenance_ops=ops))
    assert copies == [("owner" if delegated else "builder", ("store",), ())]


@pytest.mark.parametrize("ring", [1, 4])
def test_post_forward_copies_never_stage_through_builds_slot(ring):
    """Uploaded after the forward, a post-forward copy's descriptor never uses
    `build()`'s slot 0 (the next step's pre-forward restore would wait out this
    forward), and consecutive steps rotate through at least two slots."""
    slots = []
    owner = SimpleNamespace(
        execute_paged_state_copies=lambda stores, restores, descriptor_slot: (
            slots.append(descriptor_slot)
        )
    )
    builder = SimpleNamespace(state_owner=owner)
    runner = SimpleNamespace(attn_metadata_builder=builder, _fv_ring=[{}] * ring)
    runner.state_builder = runner_module.ModelRunner.state_builder.fget(runner)
    runner._post_forward_descriptor_slots = lambda: (
        runner_module.ModelRunner._post_forward_descriptor_slots(runner)
    )
    runner._post_forward_steps = 0
    ops = SimpleNamespace(post_forward_stores=("store",))
    for _ in range(2 * max(2, ring)):
        runner_module.ModelRunner._run_post_forward_state_stores(
            runner, SimpleNamespace(state_maintenance_ops=ops)
        )
    assert 0 not in slots
    assert all(a != b for a, b in itertools.pairwise(slots))
    assert len(set(slots)) == max(2, ring)


@pytest.mark.parametrize(
    "page, late, reserves",
    [
        (True, 16, True),  # PAGE checkpoints and a late window: a P/D producer
        (False, 16, False),  # no PAGE checkpoints
        (True, 0, False),  # no late window: every other role (`state_rebuild`)
        (True, None, False),  # no rebuilt state at all
    ],
)
@pytest.mark.parametrize("ring", [1, 4])
def test_the_post_forward_descriptors_are_reserved_where_late_anchors_are_filed(
    page, late, reserves, ring
):
    """`_reserve_post_forward_descriptors` (at KV allocation) pins exactly the
    slots the post-forward stores rotate through on a server that can file a
    late anchor (a late window, which only a P/D producer's `state_rebuild`
    sets), and none elsewhere: a slot reserved late would allocate, and
    synchronize, inside a serving step."""
    from atom.model_engine.per_request_state import StateRebuild

    reserved = []
    runner = SimpleNamespace(
        state_runtime=SimpleNamespace(checkpoint_spec=object() if page else None),
        config=SimpleNamespace(
            state_rebuild=(
                None
                if late is None
                else StateRebuild(
                    tokens=64, resume_read_tokens=48, late_anchor_tokens=late
                )
            ),
        ),
        state_builder=SimpleNamespace(
            reserve_checkpoint_descriptors=lambda slots: reserved.append(list(slots))
        ),
        _fv_ring=[{}] * ring,
    )
    runner._post_forward_descriptor_slots = lambda: (
        runner_module.ModelRunner._post_forward_descriptor_slots(runner)
    )
    runner_module.ModelRunner._reserve_post_forward_descriptors(runner)
    want = runner_module.ModelRunner._post_forward_descriptor_slots(runner)
    assert reserved == ([want] if reserves else [])
    assert len(want) == max(2, ring)


def test_a_restore_after_a_post_forward_copy_does_not_wait_for_it():
    """Descriptor staging: a pending upload on a post-forward slot leaves
    `build()`'s slot 0 free to hand out without synchronizing that upload's
    fence (which was recorded after the previous step's forward)."""
    from atom.model_ops.attentions.pool_layout.paged_state_copy import (
        DescriptorStaging,
    )

    staging = DescriptorStaging(4, "cpu")
    synced = []
    post = runner_module.POST_FORWARD_DESCRIPTOR_BASE
    staging.rows(post)
    host, device, _ = staging._slots[post]
    staging._slots[post] = (
        host,
        device,
        SimpleNamespace(record=lambda: None, synchronize=lambda: synced.append(post)),
    )
    staging.upload(post, 1)  # the post-forward copy, after its forward
    staging.rows(0)  # the next step's pre-forward restore
    assert synced == []
    staging.rows(post)  # only its own slot's next use waits for it
    assert synced == [post]


class _NoCopyTensor:
    """A served step's output: already in host memory (its host mirror, readable once
    `host_ready` completes). A D2H of it is a bug."""

    def __init__(self, host_values):
        self.host_ready = mock.Mock()
        attach_host_mirror(self, host_values, self.host_ready)

    def to(self, device, non_blocking=False):
        raise AssertionError("a source in host memory must not be copied D2H")


def test_a_source_in_host_memory_is_read_in_place_without_a_copy(cpu_processor):
    processor = cpu_processor
    ids = _NoCopyTensor(torch.tensor([[5, 6], [7, 8]], dtype=torch.int32))
    copy_done = mock.Mock()
    processor.send_to_cpu_async(ids, processor.token_ids_cpu, mock.Mock(), copy_done)
    assert len(processor.token_ids_cpu) == 1
    token_ids = processor.recv_async_output(processor.token_ids_cpu)
    ids.host_ready.synchronize.assert_called_once()
    copy_done.synchronize.assert_not_called()  # no copy was queued
    assert token_ids.tolist() == [[5, 6], [7, 8]]
    assert processor.token_ids_cpu == []
    assert processor.recv_logprobs() is None


def test_a_logprob_request_keeps_its_d2h_even_from_a_host_source(cpu_processor):
    processor = cpu_processor
    ids = _FakeGpuTensor(torch.tensor([3, 4], dtype=torch.int32))
    ids.host_ready = mock.Mock()
    attach_host_mirror(
        ids, torch.tensor([9, 9], dtype=torch.int32), ids.host_ready
    )  # must be ignored
    logprobs = _FakeGpuTensor(torch.tensor([-0.5, -1.5]))
    copy_done = mock.Mock()
    processor.send_to_cpu_async(
        ids, processor.token_ids_cpu, mock.Mock(), copy_done, gpu_logprobs=logprobs
    )
    assert processor.recv_async_output(processor.token_ids_cpu).tolist() == [3, 4]
    copy_done.synchronize.assert_called_once()
    ids.host_ready.synchronize.assert_not_called()
    assert processor.recv_logprobs().tolist() == [-0.5, -1.5]


def test_a_host_viewed_spec_status_is_received_from_host_memory(cpu_processor):
    processor = cpu_processor
    host = torch.tensor([[1, 0], [2, 3]], dtype=torch.int32)  # [bonus; reject]
    status = torch.zeros(2, 2, dtype=torch.int32)  # the device tensor: unused
    status.host_ready = mock.Mock()
    attach_host_mirror(status, host, status.host_ready)
    processor.spec_status_queue.send(status)
    slot = processor.spec_status_queue._pending[0]
    assert slot.host is not None
    rejected, bonus = processor.spec_status_queue.receive()
    status.host_ready.synchronize.assert_called_once()
    assert rejected.tolist() == [2, 3] and bonus.tolist() == [1, 0]
    # the received arrays are the caller's own, not views of the host pair
    host.fill_(0)
    assert rejected.tolist() == [2, 3]


def test_host_mirror_lookup_works_for_multi_element_tensors():
    """A real multi-element tensor as the key: lookup must not compare tensors
    (``==`` is elementwise), and an equal-valued other tensor has no mirror."""
    from atom.model_engine import output_transfer as ot

    out = torch.zeros(4)
    host = torch.ones(4)
    ready = object()
    ot.attach_host_mirror(out, host, ready)
    got = ot.host_mirror(out)
    assert got is not None and got[0] is host and got[1] is ready
    assert ot.host_mirror(torch.zeros(4)) is None
    key = id(out)
    del out
    import gc

    gc.collect()
    assert key not in ot._HOST_MIRRORS


def _gpu_patch(req_id, start, values):
    from atom.model_ops.fused_moe.routed_experts_capturer import RoutedExpertsPatch

    rows = torch.tensor(values, dtype=torch.int16).reshape(len(values), 1, 1)
    return RoutedExpertsPatch(
        np.array([req_id]),
        np.array([start]),
        np.array([0, len(values)]),
        _FakeGpuTensor(rows),
    )


def test_send_does_no_route_work_with_replay_off(cpu_processor):
    """With R3 off the entry keeps main's (ids, logprobs) sources and no route
    list exists, so each step's send costs what it did before R3."""
    processor = cpu_processor
    processor.send_to_cpu_async(
        _FakeGpuTensor(torch.tensor([3], dtype=torch.int32)),
        processor.token_ids_cpu,
        mock.Mock(),
    )
    _, _, sources = processor.token_ids_cpu[0]
    assert isinstance(sources, tuple) and len(sources) == 2
    assert not hasattr(processor, "routed_experts_cpu")
    assert not hasattr(processor, "_held_routed_experts")


def test_routes_ride_the_token_copy_and_its_wait(r3_processor):
    """A step's routes are a third payload of its token entry: one copy_done
    covers them, and the entry holds their GPU source until it is waited on."""
    processor = r3_processor
    ids = _FakeGpuTensor(torch.tensor([3], dtype=torch.int32))
    routes = _gpu_patch(7, 0, [5, 6])
    refs = [weakref.ref(routes.rows)]
    copy_done = mock.Mock()
    seen = _record_alive_at(copy_done, refs)
    processor.send_to_cpu_async(
        ids,
        processor.token_ids_cpu,
        mock.Mock(),
        copy_done,
        gpu_routed_experts=routes,
    )
    del routes

    processor.recv_async_output(processor.token_ids_cpu)
    assert seen == [[True]]
    assert refs[0]() is None
    got = processor.recv_routed_experts()
    assert isinstance(got.rows, np.ndarray)
    assert got.rows[:, 0, 0].tolist() == [5, 6]
    assert processor.recv_routed_experts() is None


def test_middle_chunk_routes_ride_the_next_copy_not_the_pending_one(r3_processor):
    """An output-less middle chunk queues no copy and touches no pending entry
    (whose copy_done would then wait on the chunk's whole forward). Its rows
    ride the next send, ahead of that step's own, under that send's one
    copy_done."""
    processor = r3_processor
    pending_done = mock.Mock()
    processor.send_to_cpu_async(
        _FakeGpuTensor(torch.tensor([3], dtype=torch.int32)),
        processor.token_ids_cpu,
        mock.Mock(),
        pending_done,
        gpu_routed_experts=_gpu_patch(7, 0, [1, 1]),
    )
    processor.add_held_routed_experts(_gpu_patch(7, 2, [2, 2]))
    processor.add_held_routed_experts(_gpu_patch(7, 4, [3]))
    assert pending_done.record.call_count == 1
    assert len(processor.token_ids_cpu) == 1

    processor.recv_async_output(processor.token_ids_cpu)
    assert processor.recv_routed_experts().rows[:, 0, 0].tolist() == [1, 1]

    held = _gpu_patch(7, 4, [3])
    refs = [weakref.ref(held.rows)]
    processor._held_routed_experts[-1] = held
    del held
    next_done = mock.Mock()
    seen = _record_alive_at(next_done, refs)
    processor.send_to_cpu_async(
        _FakeGpuTensor(torch.tensor([4], dtype=torch.int32)),
        processor.token_ids_cpu,
        mock.Mock(),
        next_done,
        gpu_routed_experts=_gpu_patch(8, 0, [9]),
    )
    assert processor._held_routed_experts == []
    processor.recv_async_output(processor.token_ids_cpu)
    assert seen == [[True]]
    assert refs[0]() is None
    got = processor.recv_routed_experts()
    assert got.req_ids.tolist() == [7, 7, 8]
    assert got.starts.tolist() == [2, 4, 0]
    assert got.rows[:, 0, 0].tolist() == [2, 2, 3, 9]


def test_middle_chunk_before_any_output_waits_for_the_first_copy(r3_processor):
    """Before the first output no entry is pending, and none is made up: the
    rows wait on the device for the first send."""
    processor = r3_processor
    processor.add_held_routed_experts(_gpu_patch(9, 0, [4]))
    assert processor.token_ids_cpu == []
    assert processor.recv_async_output(processor.token_ids_cpu).numel() == 0
    processor.send_to_cpu_async(
        _FakeGpuTensor(torch.tensor([3], dtype=torch.int32)),
        processor.token_ids_cpu,
        mock.Mock(),
        mock.Mock(),
    )
    processor.recv_async_output(processor.token_ids_cpu)
    assert processor.recv_routed_experts().rows[:, 0, 0].tolist() == [4]


def test_clean_drops_held_routes(r3_processor):
    """Sleep's `clean()` drops the routes with the batch they belong to."""
    processor = r3_processor
    processor.add_held_routed_experts(_gpu_patch(9, 0, [4]))
    processor.clean()
    processor.send_to_cpu_async(
        _FakeGpuTensor(torch.tensor([3], dtype=torch.int32)),
        processor.token_ids_cpu,
        mock.Mock(),
        mock.Mock(),
    )
    processor.recv_async_output(processor.token_ids_cpu)
    assert processor.recv_routed_experts() is None


@pytest.mark.parametrize("agrees", [False, True])
def test_shared_head_only_binds_picks_and_leaves_ratio_to_the_sampler(
    monkeypatch, agrees
):
    m = runner_module
    spec = sys.modules[m.RejectionSampler.__module__].RatioVerifySpec(
        True, agrees, (0.5,) * 5
    )
    lossless = SimpleNamespace(ratio_spec=spec)
    runner = SimpleNamespace(
        model=SimpleNamespace(),
        drafter=SimpleNamespace(lossless=lossless),
        rejection_sampler=object(),
        config=SimpleNamespace(
            speculative_config=None, max_num_seqs=8, max_num_batched_tokens=128
        ),
        device="cpu",
    )
    bind = mock.Mock()
    monkeypatch.setattr(m, "argmax_lm_head", lambda model: object())
    monkeypatch.setattr(
        m,
        "IdVerifiers",
        SimpleNamespace(from_spec=lambda *args: SimpleNamespace(num_tokens_per_req=6)),
    )
    monkeypatch.setattr(m, "ArgmaxVerifyHead", lambda *args: object())
    monkeypatch.setattr(m, "get_tp_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(m, "mono_head_refusal", lambda tp: None)
    monkeypatch.setattr(m, "resolve_obj_by_qualname", lambda name: bind)
    m.ModelRunner._bind_verify_head(runner)
    bind.assert_called_once_with(mock.ANY, 48)
    assert m.RejectionSampler.ids_agree(False, lossless) is agrees


def test_apply_carryover_status_maps_rejected_and_bonus_counts():
    mapped = []
    proc = SimpleNamespace(
        carries_over=False,
        prev_batch=SimpleNamespace(total_seqs_num=1),
        prev_rejected_num=None,
        prev_bonus_num=None,
        spec_status_owed=False,
        _status_locs=None,
        num_rejected=None,
        num_bonus=None,
        _map_spec_status=lambda: mapped.append(True),
        recv_spec_status=lambda: (np.array([2], np.int32), np.array([1], np.int32)),
    )
    batch = SimpleNamespace(
        produces_output=lambda: True,
        num_rejected=np.zeros(1, np.int32),
        num_bonus=np.zeros(1, np.int32),
    )
    locs = SimpleNamespace(deferred_curr=[0])
    runner_module.tokenIDProcessor.apply_carryover_status(
        proc, batch, locs, defer_spec_status=True
    )
    assert proc.carries_over is True
    assert proc.spec_status_owed is True
    assert proc._status_locs is locs
    assert mapped == [True]
