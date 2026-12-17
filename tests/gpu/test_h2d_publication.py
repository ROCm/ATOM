# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Publication contracts on a GPU: delayed copies, slot rotation, graph capture
and replay, streams, threads and devices, and the real runner's publication. The
host-side contracts are tests/test_h2d_publication.py."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_h2d_publication import _publish, buffer, setup

from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationError, PublicationOwner


@pytest.mark.parametrize("unit", ["rows", "elements", "bytes"])
def test_repeated_and_changing_prefixes_preserve_contents_and_tail(unit):
    owner, a, _, binding, _, _ = setup("cuda", shape=(7, 3), unit=unit)
    expected = torch.zeros_like(a.cpu)
    width = {"rows": 1, "elements": 3, "bytes": 12}[unit]
    for step, rows in enumerate((1, 2, 3, 4, 5, 6, 2, 2, 0, 7), 1):
        owner.begin()
        a.cpu.fill_(step)
        _publish(binding._single, (rows * width,))
        owner.finish()
        owner.completion.synchronize()
        expected[:rows] = step
        assert torch.equal(a.gpu.cpu(), expected)


def test_delayed_gpu_different_buffers_and_explicit_republication():
    owner, a, b, x, _, group = setup("cuda")
    torch.cuda.synchronize()
    owner.begin()
    torch.cuda._sleep(20_000_000)
    a.cpu.fill_(11)
    _publish(group, (16, None))
    first = a.gpu.clone()
    b.cpu.fill_(22)
    _publish(group, (None, 16))
    second = b.gpu.clone()
    x.acquire_write(republish_reason="postprocess correction").fill_(33)
    a.copy_to_gpu(republish_reason="postprocess correction")
    owner.finish()
    owner.completion.synchronize()
    assert torch.all(first.cpu() == 11)
    assert torch.all(second.cpu() == 22)
    assert torch.all(a.gpu.cpu() == 33)


def test_slot_rotation_waits_before_payload_changes():
    slots = [setup("cuda") for _ in range(2)]
    torch.cuda.synchronize()
    observations = []
    for epoch in range(8):
        owner, a, _, _, _, group = slots[epoch % 2]
        owner.begin()
        a.cpu.fill_(epoch)
        torch.cuda._sleep(2_000_000)
        _publish(group, (16, None))
        observations.append(a.gpu.clone())
        owner.finish()
    torch.cuda.synchronize()
    for epoch, result in enumerate(observations):
        assert torch.all(result.cpu() == epoch)


def test_publish_before_graph_replay_and_reject_actual_capture():
    owner, a, _, _, _, group = setup("cuda")
    owner.begin()
    _publish(group, (16, None))
    output = torch.empty_like(a.gpu)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(a.gpu)
        with pytest.raises(PublicationError, match="actual graph capture"):
            _publish(group, (None, None))
    owner.finish()
    pointer = a.gpu.data_ptr()
    for value, count in [(11, 16), (22, 8), (33, 0)]:
        owner.begin()
        a.cpu.fill_(value)
        _publish(group, (count, None))
        owner.finish()
        graph.replay()
        torch.cuda.synchronize()
        assert a.gpu.data_ptr() == pointer
        assert torch.all(output[:count].cpu() == value)
    assert torch.all(output[:8].cpu() == 22)
    assert torch.all(output[8:].cpu() == 11)


def test_wrong_stream_is_rejected_before_any_submission():
    owner, _, _, _, _, group = setup("cuda")
    owner.begin()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(PublicationError, match="compute stream"),
    ):
        _publish(group, (16, 16))
    _publish(group, (16, 16))
    owner.finish()


@pytest.mark.parametrize("pp_size", [1, 2])
def test_real_runner_and_prefill_builder_share_reuse_and_publication(pp_size):
    from atom.model_engine.model_runner import ModelRunner
    from atom.model_ops.attentions.backends import CommonAttentionBuilder

    runner = ModelRunner.__new__(ModelRunner)

    runner._return_routed_experts = False

    runner._routed_experts_capturer = None
    runner.device = torch.device("cuda", 0)
    runner.config = SimpleNamespace(pipeline_parallel_size=pp_size)
    runner.enforce_eager = True
    runner.forward_vars = {
        "input_ids": buffer(16, device="cuda"),
        "decode_src": buffer(16, device="cuda"),
        "batch_info": buffer(3, device="cuda"),
    }
    for name, shape in (
        ("slot_mapping", (16,)),
        ("context_lens", (4,)),
        ("block_tables", (4, 8)),
        ("cu_seqlens_k", (5,)),
        ("num_cached_tokens", (4,)),
        ("seq_starts", (4,)),
    ):
        value = buffer(*shape, device="cuda")
        value.publication_group = "seq_metadata"
        runner.forward_vars[name] = value
    for name, size in (("cu_seqlens_q", 5), ("batch_id_per_q_token", 16)):
        query = buffer(size, device="cuda")
        query.publication_group = "early"
        runner.forward_vars[name] = query
    # The runner's positions, published with the prefill mirrors.
    positions = buffer(16, device="cuda")
    positions.publication_group = "positions"
    runner.forward_vars["positions"] = positions
    runner.use_mrope = False
    runner.arange_np = np.arange(16, dtype=np.int64)
    runner.block_size = 16
    runner.tokenID_processor = SimpleNamespace(
        input_ids=runner.forward_vars["input_ids"]
    )
    runner._init_forward_vars_ring()
    runner._init_h2d_publication()

    # Avoid constructing a model, but exercise actual production methods and
    # tensors rather than checking their spelling or number of copy calls.
    class Builder(CommonAttentionBuilder):
        __abstractmethods__ = frozenset()

    Builder.__abstractmethods__ = frozenset()
    builder = Builder.__new__(Builder)
    builder.model_runner = runner
    results = []
    scheduled = np.array([2, 2], dtype=np.int32)
    for iteration in range(6):
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        var = runner.forward_vars
        cached = iteration % 2 == 0
        cached_lens = np.array([iteration + 1, 0] if cached else [0, 0], np.int32)
        var["cu_seqlens_q"].np[:5] = [0, 2, 4, 4, 4]
        var["cu_seqlens_q"].copy_to_gpu(5)
        batch = SimpleNamespace(
            total_seqs_num_prefill=2,
            total_tokens_num_prefill=4,
            context_lens=scheduled + cached_lens,
            num_scheduled_tokens=scheduled,
            num_cached_tokens=cached_lens.tolist(),
            block_tables=[],
            is_dummy_run=False,
        )
        torch.cuda._sleep(2_000_000)
        group = builder.model_runner.h2d_groups["prefill_metadata"]
        # what an earlier step left past this one's scheduled tokens
        var["slot_mapping"].np[4:8] = var["positions"].np[4:8] = 7
        md, _ = builder.stage_prefill(batch, 4, 8, group)
        # the rows past the scheduled tokens: no KV slot (a cache write skips
        # the row) and position 0
        assert (var["slot_mapping"].np[4:8] == -1).all()
        assert not var["positions"].np[4:8].any()
        group.publish()
        assert (md.block_tables is not None) == cached
        assert md.context_lens.shape == (4,)
        results.append((md.context_lens.clone(), batch.context_lens.tolist()))
        with pytest.raises(PublicationError, match="republish_reason"):
            var["context_lens"].copy_to_gpu(4)
        runner._mark_staging_h2d_enqueued()
        runner._record_forward_vars_event()
    torch.cuda.synchronize()
    for result, lens in results:
        assert result.cpu().tolist() == lens + [0, 0]


@pytest.mark.parametrize("prefill", [False, True])
def test_rapidserve_entries_gate_sources_on_the_selected_stream(prefill):
    from atom.model_engine.model_runner import RapidServeModelRunner

    runner = RapidServeModelRunner.__new__(RapidServeModelRunner)
    runner.device = torch.device("cuda", 0)
    runner.config = SimpleNamespace(pipeline_parallel_size=2)
    runner.enforce_eager = True
    data = buffer(16, device="cuda")
    data.publication_group = "early"
    runner.forward_vars = {
        "input_ids": data,
        "decode_src": buffer(16, device="cuda"),
        "batch_info": buffer(3, device="cuda"),
    }
    runner.tokenID_processor = SimpleNamespace(input_ids=data)
    runner._init_forward_vars_ring()
    runner._init_h2d_publication()
    streams = {i: torch.cuda.Stream() for i in range(2)}
    runner._decode_streams = runner._prefill_streams = streams
    runner._done_event = torch.cuda.Event()
    runner._model_fwd_event = torch.cuda.Event()

    def prepare(batch):
        buf = runner.forward_vars["input_ids"]
        buf.cpu.fill_(batch.value)
        torch.cuda._sleep(2_000_000)
        return buf.copy_to_gpu(), None, None, None, True, False

    def postprocess(batch, temperatures, top_ks, top_ps, all_greedy, head, *args, **kw):
        return head.logits.clone()

    runner.prepare_model = prepare
    # The forward returns hidden states; the real head runs after it
    # (`run_lm_head` / `compute_logits`) over this model's logits.
    runner.run_model = lambda inputs, batch: inputs.clone()
    runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden.clone())
    runner._served = None
    runner.postprocess = postprocess
    runner.sampler = lambda logits, *args, **kwargs: logits
    runner._record_kv_cache_ready = lambda batch: None
    results = []
    for value in range(6):
        batch = SimpleNamespace(
            cu_stream_fraction=value % 2, value=value + 1, required_channel=None
        )
        output = runner.prefill_forward(batch) if prefill else runner.forward(batch)
        results.append(output)
    torch.cuda.synchronize()
    for i, output in enumerate(results):
        assert (output if prefill else output.cpu().tolist()) == [i + 1] * 16


def stream_setup(fast, backend):
    owner = PublicationOwner("cuda", torch.cuda.Event())
    if fast:
        assert owner._get_current_stream is not None, "no current-stream tuple API"
    else:
        owner._get_current_stream = None
    buffers = [CpuGpuBuffer(8, dtype=torch.int32, device="cuda") for _ in range(2)]
    members = [owner.bind(buf, f"value_{i}") for i, buf in enumerate(buffers)]
    group = owner.group("pair", members)
    if backend == "packed":
        assert group.use_packed() == "packed"
    return owner, buffers, group


@pytest.mark.parametrize("fast", [False, True], ids=["public", "tuple"])
@pytest.mark.parametrize("backend", ["direct", "packed"])
def test_stream_alias_and_new_epoch_preserve_values_and_ledger(fast, backend):
    owner, buffers, group = stream_setup(fast, backend)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    # Another Python wrapper with the same PyTorch stream ID is valid.
    alias = torch.cuda.Stream(
        stream_id=first.stream_id,
        device_index=first.device_index,
        device_type=first.device_type,
    )
    external = torch.cuda.ExternalStream(first.cuda_stream, device=first.device)
    torch.cuda.synchronize()  # Complete constructor writes before crossing streams.
    with torch.cuda.stream(first):
        owner.begin()
        _publish(group, (8, 8))  # Compile packing before the delayed queue.
        owner.finish()
        owner.begin()
        for i, buf in enumerate(buffers):
            buf.cpu.fill_(11 + i)
        with (
            torch.cuda.stream(second),
            pytest.raises(PublicationError, match="compute stream"),
        ):
            _publish(group, (8, 8))
        # ExternalStream may have a distinct logical ID despite the same HIP handle.
        if external != first:
            with (
                torch.cuda.stream(external),
                pytest.raises(PublicationError, match="compute stream"),
            ):
                _publish(group, (8, 8))
        else:
            with torch.cuda.stream(external):
                _publish(group, (None, None))
        torch.cuda._sleep(2_000_000)
        with torch.cuda.stream(alias):
            _publish(group, (8, 8))
        observed_first = [buf.gpu.clone() for buf in buffers]
        with pytest.raises(PublicationError, match="republish_reason"):
            buffers[0].copy_to_gpu()
        owner.finish()
    # begin must wait for old source reads and refresh identity on a new stream.
    with torch.cuda.stream(external):
        owner.begin()
        _publish(group, (8, 8))
        owner.finish()
    with torch.cuda.stream(second):
        owner.begin()
        for i, buf in enumerate(buffers):
            buf.cpu.fill_(21 + i)
        with (
            torch.cuda.stream(first),
            pytest.raises(PublicationError, match="compute stream"),
        ):
            _publish(group, (8, 8))
        _publish(group, (8, 8))
        observed_second = [buf.gpu.clone() for buf in buffers]
        owner.finish()
    owner.completion.synchronize()
    assert [buf.cpu().tolist() for buf in observed_first] == [[11] * 8, [12] * 8]
    assert [buf.cpu().tolist() for buf in observed_second] == [[21] * 8, [22] * 8]


@pytest.mark.parametrize("fast", [False, True], ids=["public", "tuple"])
@pytest.mark.parametrize("backend", ["direct", "packed"])
def test_capture_and_other_thread_reject_without_consuming_publication(fast, backend):
    owner, buffers, group = stream_setup(fast, backend)
    owner.begin()
    _publish(group, (8, 8))
    owner.finish()
    owner.begin()
    for i, buf in enumerate(buffers):
        buf.cpu.fill_(31 + i)
    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        pytest.raises(PublicationError, match="owner thread"),
    ):
        worker.submit(group.publish).result()
    output = torch.empty_like(buffers[0].gpu)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        output.copy_(buffers[0].gpu)
        with pytest.raises(PublicationError, match="actual graph capture"):
            _publish(group, (8, 8))
    _publish(group, (8, 8))
    owner.finish()
    graph.replay()
    torch.cuda.synchronize()
    assert output.cpu().tolist() == [31] * 8


@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("fast", [False, True], ids=["public", "tuple"])
def test_other_device_rejects_before_publication(fast):
    with torch.cuda.device(0):
        owner, buffers, group = stream_setup(fast, "direct")
        owner.begin()
        buffers[0].cpu.fill_(41)
        buffers[1].cpu.fill_(42)
        with (
            torch.cuda.device(1),
            pytest.raises(PublicationError, match="wrong device"),
        ):
            _publish(group, (8, 8))
        _publish(group, (8, 8))
        owner.finish()
        owner.completion.synchronize()
        assert [buf.gpu.cpu().tolist() for buf in buffers] == [[41] * 8, [42] * 8]
