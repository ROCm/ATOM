# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Runner wiring only; storage and protocol tests do not require this import."""

import ctypes
import itertools
import pickle
import sys
import weakref
from functools import partial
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
        prepare_sampled_ids=mock.Mock(return_value=({7: (3,), 8: (5,)}, None)),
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
        _mirror_outputs=None,
        _served=None,
        _settle_outputs=None,
        structured_output=None,
        _pp_last_async_out=False,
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
    assert processor.token_ids_cpu.capacity == request_capacity * 6
    assert processor.logprobs_cpu.capacity is None
    assert processor._draft_token_ids_queue.capacity == request_capacity * 5
    assert processor.spec_status_queue.capacity == request_capacity * 2
    zeros.assert_called_once_with(
        2 * request_capacity, dtype=torch.int32, device="cuda"
    )
    assert processor.recv_draft_token_ids().size == 0
    assert processor.recv_spec_status() == (None, None)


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
    """The queues own the GPU ids and logprobs until each copy is waited on."""
    processor = cpu_processor
    ids = torch.tensor([3, 4], dtype=torch.int32)
    logprobs = torch.tensor([-0.5, -1.5])
    ids_ref, lp_ref = weakref.ref(ids), weakref.ref(logprobs)
    processor.send_to_cpu_async(
        ids, processor.token_ids_cpu, mock.Mock(), gpu_logprobs=logprobs
    )
    ids_seen = _record_alive_at(
        processor.token_ids_cpu._pending[0].copy_done, [ids_ref]
    )
    lp_seen = _record_alive_at(processor.logprobs_cpu._pending[0].copy_done, [lp_ref])
    del ids, logprobs
    assert ids_ref() is not None and lp_ref() is not None

    token_ids = processor.recv_async_output(processor.token_ids_cpu)
    assert ids_seen == [[True]] and ids_ref() is None and lp_ref() is not None
    assert not processor.token_ids_cpu
    assert token_ids.tolist() == [3, 4]
    assert processor.recv_logprobs().tolist() == [-0.5, -1.5]
    assert lp_seen == [[True]] and lp_ref() is None


def test_clean_waits_for_every_queued_copy_before_dropping_it(cpu_processor):
    processor = cpu_processor
    ids = torch.tensor([3, 4], dtype=torch.int32)
    logprobs = torch.tensor([-0.5, -1.5])
    status = torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)
    draft = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
    refs = [weakref.ref(t) for t in (ids, logprobs, status, draft)]
    processor.send_to_cpu_async(
        ids, processor.token_ids_cpu, mock.Mock(), gpu_logprobs=logprobs
    )
    processor.spec_status_queue.send(status)
    processor.send_draft_token_ids_to_cpu(draft)
    events = [
        processor.token_ids_cpu._pending[0].copy_done,
        processor.logprobs_cpu._pending[0].copy_done,
        processor.spec_status_queue._pending[0].copy_done,
        processor._draft_token_ids_queue._pending[0].copy_done,
    ]
    seen = [_record_alive_at(event, refs) for event in events]
    del ids, logprobs, status, draft

    processor.clean()
    # Each copy is waited on exactly once, while its own source is held.
    for i, alive in enumerate(seen):
        assert len(alive) == 1 and alive[0][i]
    assert all(ref() is None for ref in refs)
    assert not processor.token_ids_cpu
    assert processor.recv_logprobs() is None
    assert processor.recv_spec_status() == (None, None)
    assert processor.recv_draft_token_ids().size == 0


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_an_armed_runner_binds_the_draft_and_arms_the_ratio_verify(
    monkeypatch, armed, block
):
    """Armed, the runner binds the draft to its filters, keeps top-k ties and
    arms the ratio verify (scratch and compile) for the model dtype, the
    drafter's verify rule and its q store's width; unarmed it touches none of
    them."""
    import numpy as np

    top_ks = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32), np=np.zeros(4))
    lossless = (
        SimpleNamespace(
            bind_target=mock.Mock(),
            ratio_spec=sys.modules[
                runner_module.RejectionSampler.__module__
            ].RatioVerifySpec(block, True),
            q_store=SimpleNamespace(ids=torch.empty(12, 16, dtype=torch.int32)),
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
        num_q_candidates=16,
    )


def test_last_pp_stage_defers_ids_and_collects_them_in_order(cpu_processor):
    """Over the IPC boundary the last stage returns PP_OUTPUT_PENDING first."""
    forward_done = mock.Mock()
    runner = SimpleNamespace(
        _pp_pending_out=[],
        structured_output=None,
        tokenID_processor=cpu_processor,
        forward_done_event=forward_done,
    )
    defer = runner_module.ModelRunner._defer_pp_last_output
    for ids, tokens in (([7, 9], [11, 12]), ([8], [13])):
        pending = defer(runner, SimpleNamespace(req_ids=ids), torch.tensor(tokens))
        assert pending == runner_module.PP_OUTPUT_PENDING
    assert forward_done.wait.call_args_list == [
        mock.call(stream=cpu_processor.async_copy_stream),
        mock.call(stream=cpu_processor.async_copy_stream),
    ]
    first = runner_module.ModelRunner.pp_collect_output(runner)
    second = runner_module.ModelRunner.pp_collect_output(runner)
    assert (first.req_ids, first.token_ids) == ([7, 9], [(11,), (12,)])
    assert (second.req_ids, second.token_ids) == ([8], [(13,)])
    assert first.num_rejected.tolist() == [0, 0] and first.draft_token_ids is None
    assert len(cpu_processor.token_ids_cpu._free) == 2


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


def test_a_source_in_host_memory_is_read_in_place_without_a_copy(cpu_processor):
    processor = cpu_processor
    ids = torch.zeros((2, 2), dtype=torch.int32)
    host = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)
    host_ready = mock.Mock()
    ready = mock.Mock()
    attach_host_mirror(ids, host, host_ready)
    processor.send_to_cpu_async(ids, processor.token_ids_cpu, ready)
    assert len(processor.token_ids_cpu) == 1
    ready.wait.assert_not_called()
    token_ids = processor.recv_async_output(processor.token_ids_cpu)
    host_ready.synchronize.assert_called_once()
    host.fill_(0)
    assert token_ids.tolist() == [[5, 6], [7, 8]]
    assert not processor.token_ids_cpu and not processor.token_ids_cpu._free
    assert processor.recv_logprobs() is None


def test_a_logprob_request_copies_logprobs_independently_of_ids_queue(cpu_processor):
    processor = cpu_processor
    ids = torch.tensor([3, 4], dtype=torch.int32)
    logprobs = torch.tensor([-0.5, -1.5])
    ready = mock.Mock()
    processor.send_to_cpu_async(
        ids, processor.token_ids_cpu, ready, gpu_logprobs=logprobs
    )
    ids_done = processor.token_ids_cpu._pending[0].copy_done
    lp_done = processor.logprobs_cpu._pending[0].copy_done
    assert processor.recv_async_output(processor.token_ids_cpu).tolist() == [3, 4]
    ids_done.synchronize.assert_called_once()
    assert processor.recv_logprobs().tolist() == [-0.5, -1.5]
    lp_done.synchronize.assert_called_once()
    assert ready.wait.call_args_list == [
        mock.call(stream=processor.async_copy_stream),
        mock.call(stream=processor.async_copy_stream),
    ]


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


def test_batch_process_token_ids_1d_and_2d_sentinel_truncation():
    fn = runner_module.tokenIDProcessor._batch_process_token_ids
    for dtype in (torch.int32, torch.int64):
        t1 = torch.tensor([101, -1, 5], dtype=dtype)
        for src1 in (t1, t1.numpy()):
            assert fn(src1) == [(101,), (-1,), (5,)]
        t2 = torch.tensor(
            [[10, -2, -1], [20, 21, 22], [-1, -1, -1], [30, -1, 99]], dtype=dtype
        )
        for src2 in (t2, t2.numpy()):
            got = fn(src2)
            assert got == [(10, -2), (20, 21, 22), (), (30,)]
            assert all(
                isinstance(t, tuple) and all(type(v) is int for v in t) for t in got
            )
        t3 = torch.tensor([[1, 2], [3, 4]], dtype=dtype)
        assert fn(t3) == [(1, 2), (3, 4)] and fn(t3.numpy()) == [(1, 2), (3, 4)]
    for shape, want in (((0,), []), ((0, 3), []), ((2, 0), [(), ()])):
        assert fn(np.empty(shape, dtype=np.int32)) == want
        assert fn(torch.empty(shape, dtype=torch.int32)) == want


class _MustCopyToCpuTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.Tensor.to:
            return args[0].as_subclass(torch.Tensor).to(*args[1:], **(kwargs or {}))
        raise AssertionError(f"undeferred path must call .to('cpu') before {func}")


def test_prepare_sampled_ids_reuses_token_and_logprob_slots_and_handles_undeferred(
    cpu_processor, monkeypatch
):
    proc = cpu_processor
    proc.is_deferred_out = True
    pinned, events = [], []
    base_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, pin_memory=False, **kw: (
            pinned.append(1) or base_empty(*a, **kw)
            if pin_memory
            else base_empty(*a, **kw)
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: events.append(mock.Mock()) or events[-1]
    )
    pack = runner_module.pack_token_logprobs

    def batch(rids, lp=False):
        return SimpleNamespace(
            req_ids=rids, total_seqs_num=len(rids), return_logprobs=[lp] * len(rids)
        )

    lp0 = pack(
        torch.tensor([[[-0.5], [-1.5], [-2.5]]]),
        torch.empty((1, 3, 0), dtype=torch.int32),
        torch.tensor([[1, 2, 3]], dtype=torch.int32),
    )
    ev0 = mock.Mock()
    assert proc.prepare_sampled_ids(
        batch([1], lp=True),
        torch.tensor([[11, 12, -1]], dtype=torch.int32),
        ev0,
        lp0,
    ) == ({}, None)
    assert ev0.wait.call_args_list == [
        mock.call(stream=proc.async_copy_stream),
        mock.call(stream=proc.async_copy_stream),
    ]
    assert len(pinned) == 2 and len(events) == 2

    # Step 1 grows logprobs width (k=0 -> k=1) and unpacks step 0 without aliasing.
    lp1 = pack(
        torch.tensor([[[-0.25, -1.0], [-0.5, -2.0], [-0.75, -3.0]]]),
        torch.tensor([[[101], [102], [103]]], dtype=torch.int32),
        torch.tensor([[1, 2, 3]], dtype=torch.int32),
    )
    out1, map1 = proc.prepare_sampled_ids(
        batch([2], lp=True),
        torch.tensor([[21, 22, 23]], dtype=torch.int32),
        mock.Mock(),
        lp1,
    )
    assert out1 == {1: (11, 12)} and map1 == {1: [(-0.5, 1), (-1.5, 2)]}
    assert len(pinned) == 3 and len(events) == 2

    # Step 2 exercises full capacity (4 * 3 = 12) without logprobs; Step 3 reuses slots.
    out2, map2 = proc.prepare_sampled_ids(
        batch([3, 4, 5, 6], lp=False),
        torch.tensor(
            [[31, -1, -1], [32, 33, -1], [34, 35, 36], [-1, -1, -1]], dtype=torch.int32
        ),
        mock.Mock(),
        None,
    )
    assert out2 == {2: (21, 22, 23)} and map2 == {
        2: [(-0.25, 1, 101, -1.0), (-0.5, 2, 102, -2.0), (-0.75, 3, 103, -3.0)]
    }
    out3, map3 = proc.prepare_sampled_ids(
        batch([7], lp=True),
        torch.tensor([[41, 42, -1]], dtype=torch.int32),
        mock.Mock(),
        lp0,
    )
    assert out3 == {3: (31,), 4: (32, 33), 5: (34, 35, 36), 6: ()} and map3 is None
    assert len(pinned) == 3 and len(events) == 2
    taken = proc.take_prev_output()
    assert taken[0] == {7: (41, 42)} and taken[1] == {7: [(-0.5, 1), (-1.5, 2)]}

    # Undeferred mode copies both ids and logprobs to CPU before host unpacking.
    proc.is_deferred_out = False
    dev_ids = torch.tensor([[7, -1, -1]], dtype=torch.int32).as_subclass(
        _MustCopyToCpuTensor
    )
    dev_lp = lp0.clone().as_subclass(_MustCopyToCpuTensor)
    u_ids, u_lp = proc.prepare_sampled_ids(
        batch([9], lp=True), dev_ids, mock.Mock(), dev_lp
    )
    assert u_ids == {9: (7,)} and u_lp == {9: [(-0.5, 1)]}


class LateGpu:
    """A stream that runs nothing before the host waits, and HIP's host memory."""

    def __init__(self):
        self.queue, self.launches, self.memory, self.error = [], 0, [], 0

    def run(self, *_, **__):
        while self.queue:
            self.queue.pop(0)()

    def hipHostMalloc(self, at, nbytes, flags):
        assert flags.value == 0x40000000  # hipHostMallocCoherent
        self.memory.append((ctypes.c_char * nbytes.value)())
        at._obj.value = ctypes.addressof(self.memory[-1])
        return self.error

    def __getitem__(self, _grid):  # the kernel that stores the words
        return self.launch

    def launch(self, first, second, address, *layout, **_):
        host = address["on the device"]  # HIP may map it at another than the host's

        def store():
            words = torch.cat((first.reshape(-1), second.reshape(-1)))[: layout[-1]]
            ctypes.memmove(host, words.numpy().tobytes(), 4 * len(words))

        self.queue.append(store)
        self.launches += 1


@pytest.fixture
def late_gpu(monkeypatch, cpu_processor):
    gpu, words = LateGpu(), sys.modules[runner_module.OutputWords.__module__]
    clock = SimpleNamespace(sleep=gpu.run, monotonic=itertools.count().__next__)
    monkeypatch.setenv("ATOM_OUTPUTS_BY_WORDS", "1")
    monkeypatch.setattr(words, "time", clock)
    monkeypatch.setattr(words, "_store_words_kernel", gpu)
    monkeypatch.setattr(words, "hip_runtime", lambda: gpu)
    monkeypatch.setattr(words, "device_address", lambda host: {"on the device": host})
    monkeypatch.setattr(runner_module, "get_tp_group", lambda: mock.Mock(world_size=1))
    monkeypatch.setattr(runner_module, "get_forward_context", mock.MagicMock())
    cpu_processor.is_deferred_out = cpu_processor.use_spec = True
    cpu_processor.input_ids = SimpleNamespace(gpu=torch.zeros(2))
    return gpu


def _verify_steps(processor, gpu, steps, dtype, any_logprobs=False, served=None):
    """Verify the requests of each of ``steps``, all in the same buffers: the runner, and
    what each step hands out."""
    processor.async_copy_stream = mock.Mock(wait_stream=gpu.run)
    processor.clean()
    ids, status = torch.zeros(4, 3, dtype=dtype), torch.zeros(3, 4).int()
    drafts = torch.zeros(4, 3).int()

    def propose(**_):
        gpu.queue.append(partial(drafts[:n, 1:].copy_, values[:, :2] + 5000))
        return drafts[:n, 1:]

    runner = object.__new__(runner_module.ModelRunner)
    runner.tokenID_processor, runner._served = processor, served
    if served:
        served.verify_outputs = lambda n: (ids[:n], status[:, :n])
    runner.forward_done_event = mock.Mock(wait=gpu.run)
    runner.verify_head = mock.Mock(ids_agree=True)
    runner.structured_output, runner.attn_metadata_builder = None, mock.Mock()
    runner.drafter = mock.Mock(spec=runner_module.Drafter, propose=propose)
    runner.drafter.verify_scheduler = runner.drafter.context_kv_only = None
    outs = []
    for step, req_ids in enumerate(steps):
        counts = processor.recv_spec_status()  # as `prepare_model` takes them
        processor.prev_rejected_num, processor.prev_bonus_num = counts
        n, requests = len(req_ids), torch.tensor(req_ids).long().view(-1, 1)
        bonus = (requests + step) % 3
        values = requests * 10 + step * 100 + torch.arange(3)
        values[torch.arange(3) > bonus] = -1
        gpu.queue.append(partial(ids[:n].copy_, values))
        counts = torch.cat((bonus.T, 2 - bonus.T))
        gpu.queue.append(partial(status[:2, :n].copy_, counts))
        batch = mock.Mock(spec=[], req_ids=req_ids, total_seqs_num=n, num_spec_step=2)
        batch.is_mixed = batch.structured_requests = batch.required_channel = None
        batch.next_token_ids = batch.logprob_rows = batch.return_logprobs = None
        batch.any_logprobs = any_logprobs
        sampling = runner_module._step_sampling(batch, None, None, None, True, False)
        verify = None if served else mock.Mock(token_ids=ids, spec_status=status)
        outs.append(runner.postprocess(batch, sampling, (verify, None), ids))
    return runner, outs


def test_outputs_by_words_are_the_copied_ones(monkeypatch, cpu_processor, late_gpu):
    steps = [[7, 8], [8, 7], [8], [8, 9, 5, 6], [9, 8], [9]]
    runner, outs = _verify_steps(cpu_processor, late_gpu, steps, torch.int32)
    cpu_processor._wait_for_pending_copies()
    assert late_gpu.launches == 2 * len(steps)  # a verify's ids and counts in one
    assert not runner.forward_done_event.mock_calls
    assert not cpu_processor.async_copy_stream.mock_calls
    # no room was lost, and few were needed
    assert len(late_gpu.memory) == len(runner._mirror_outputs.free) < 5
    monkeypatch.delenv("ATOM_OUTPUTS_BY_WORDS")
    runner, copied = _verify_steps(cpu_processor, late_gpu, steps, torch.int32)
    assert runner.forward_done_event.record.call_count == len(steps)
    assert list(map(pickle.dumps, outs)) == list(map(pickle.dumps, copied))
    assert outs[3].token_ids == [(280, 281)] and outs[3].num_rejected == [1]


@pytest.mark.parametrize(
    "why", ["undeferred", "no drafter", "no requests", "served", "logprobs", "int64"]
)
def test_outputs_that_are_copied_wait_for_the_event(
    monkeypatch, cpu_processor, late_gpu, why
):
    for name in ("gather_token_logprobs", "pack_token_logprobs"):
        monkeypatch.setattr(runner_module, name, lambda *a, **k: torch.zeros(2, 1))
    cpu_processor.is_deferred_out = why != "undeferred"
    cpu_processor.use_spec = why != "no drafter"
    stream = "its own" if why == "served" else None
    runner, _ = _verify_steps(
        cpu_processor,
        late_gpu,
        [[] if why == "no requests" else [7, 8]],
        torch.int64 if why == "int64" else torch.int32,
        any_logprobs=why == "logprobs",
        served=stream and SimpleNamespace(output_stream=stream),
    )
    runner.forward_done_event.record.assert_called_once_with(stream)
    # the last three leave the drafts to a launch
    assert late_gpu.launches == (why in ("served", "logprobs", "int64"))


def test_rows_that_fit_are_mirrored_and_lost_words_raise(monkeypatch, late_gpu):
    stream = mock.Mock(query=mock.Mock(side_effect=[False, True]))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    mirror, rows = runner_module.OutputWords(6), torch.zeros(3, 2).int()
    assert not mirror(rows.t()) and not mirror(rows, rows[:1]) and not late_gpu.launches
    column = rows.view(1, 6)[:, :3].t()  # single drafts: any stride will do
    assert mirror(column)
    late_gpu.queue.clear()
    with pytest.raises(RuntimeError, match="without storing"):
        runner_module.host_mirror(column)[1].synchronize()
    assert stream.query.call_count == 2
    mirror.free, late_gpu.error = [], 2  # out of memory
    with pytest.raises(RuntimeError, match="hipHostMalloc"):
        mirror(column)
