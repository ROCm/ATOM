# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_PD_REPLY_AT_LAUNCH in the runner: the step that replies before
its sampled ids are on the host.

The real `ModelRunner.forward` and `postprocess`, CPU only, over a device that
runs nothing until the host waits for it: each step's kernels, copies and
events queue on one stream, and what they read and write happens when the
stream gets there. Checked:
  * a tagged step waits for nothing: its reply is out with the whole step still
    queued, the KV-ready mark behind every KV write of it;
  * the ids are copied before the next step's replayed graph writes the same
    buffer, and leave before that step is launched, exactly once;
  * an untagged step, a step the runner cannot split and a step without the
    worker's sender reply with their ids, as they did.
"""

import types

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.first_tokens import TOKEN_LATER, FirstTokenSender

BS = 3


@pytest.fixture(scope="module")
def rm():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


class Device:
    """One stream, run lazily. ``log`` is what ran, ``host`` what the host did."""

    def __init__(self):
        self.queue, self.log, self.host = [], [], []
        self.ids = [None] * BS  # the replayed graph's own output buffer
        self.done = 0  # how far the stream got
        self.launched = 0

    def put(self, what, run=lambda: None):
        self.queue.append((what, run))
        self.launched += 1
        return self.launched

    def run_to(self, mark):
        while self.done < mark:
            what, run = self.queue.pop(0)
            run()
            self.log.append(what)
            self.done += 1


class Event:
    def __init__(self, device):
        self.device, self.mark = device, 0

    def record(self, stream=None):
        self.mark = self.device.put("event")

    def query(self):
        return self.device.done >= self.mark

    def synchronize(self):
        self.device.host.append("wait")
        self.device.run_to(self.mark)


class HostCopy:
    """The pinned tensor a non-blocking copy fills once the stream gets there."""

    def __init__(self):
        self.values = None

    def tolist(self):
        assert self.values is not None, "read before the copy landed"
        return list(self.values)


class DeviceIds:
    """The sampled ids: a view of the graph's output buffer."""

    def __init__(self, device):
        self.device = device

    def to(self, where, non_blocking=False):
        assert where == "cpu" and non_blocking
        out = HostCopy()
        self.device.put(
            "ids copy", lambda: setattr(out, "values", list(self.device.ids))
        )
        return out

    def tolist(self):
        self.device.host.append("tolist")
        self.device.run_to(self.device.launched)
        return list(self.device.ids)

    def view(self, *shape):
        return torch.zeros(BS, 1, dtype=torch.int64)


@pytest.fixture
def device(monkeypatch, rm):
    device = Device()
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: Event(device))
    ctx = types.SimpleNamespace(
        spec_decode_metadata=None,
        attn_metadata=types.SimpleNamespace(
            cu_seqlens_q=torch.arange(BS + 1, dtype=torch.int32)
        ),
        context=types.SimpleNamespace(positions=torch.arange(BS)),
    )
    device.ctx = ctx
    one = types.SimpleNamespace(world_size=1)
    for name, value in {
        "get_forward_context": lambda: ctx,
        "reset_forward_context": lambda: None,
        "prepare_token_constraints": lambda *a: None,
        "get_pp_group": lambda: one,
        "get_tp_group": lambda: one,
        "get_pcp_world_size": lambda: 1,
        "pcp_is_enabled": lambda: False,
        "sp_is_enabled": lambda: False,
        "mark_dp_sync_point": lambda: device.put("sync point"),
        "constraint_errors": lambda runner: {},
        "get_kvconnector": lambda *a, **k: types.SimpleNamespace(
            record_kv_cache_ready=lambda ids: device.put(f"kv ready {ids}")
        ),
    }.items():
        monkeypatch.setattr(rm, name, value)
    monkeypatch.setattr(
        rm.TokenConstraints, "apply", staticmethod(lambda *a: device.constraints)
    )
    device.constraints = None
    return device


class Drafter:
    """A context-only DSpark producer's."""

    draft_kv_duplicates_propose = False
    is_block_drafter = True

    def __init__(self, device, context_kv_only=True):
        self.device, self.context_kv_only = device, context_kv_only

    def compute_draft_kv(self, *a):
        self.device.put("draft kv")

    def prepare_inputs(self, bs):
        return torch.arange(bs)


def runner_on(rm, device, *, context_kv_only=True):
    r = object.__new__(rm.ModelRunner)
    r.device, r.profiler = "cpu", None
    r.passes = 0
    r.drafter = Drafter(device, context_kv_only)
    r.tokenID_processor = rm.tokenIDProcessor.__new__(rm.tokenIDProcessor)
    r.tokenID_processor.is_deferred_out = False
    r.tokenID_processor.prev_batch = None
    r.tokenID_processor.zero_spec_counts = torch.zeros(2 * BS, dtype=torch.int32)
    r.forward_done_event = Event(device)
    r._served = r._settle_outputs = None
    r._pp_pending_out = []
    r._advance_forward_vars = r._gate_staging_reuse = lambda: None
    r._mark_staging_h2d_enqueued = lambda: None
    r._settle_target_pcp_split = r._finish_pp_aux = lambda: None
    r._dp_draft_lockstep_active = lambda: False
    r._kv_after_forward = lambda: None
    r._kv_pool_memory = lambda: types.SimpleNamespace(
        writes_issued=lambda: device.put("pool progress")
    )
    r._record_forward_vars_event = lambda: device.put("staging done")
    r.step_dp_sync = types.SimpleNamespace(
        scheduled_tokens_per_dp_rank=np.array([100, 9000])
    )
    r.attn_metadata_builder = types.SimpleNamespace(
        commit_speculative_state=lambda meta, rows: device.put("commit")
    )
    r.sampler = lambda logits, *a, **k: DeviceIds(device)
    r.run_lm_head = lambda batch, hidden, greedy: rm.LmHeadOutput(
        None, torch.zeros(BS, 8)
    )

    def prepare_model(batch):
        device.host.append("prepare")
        return None, torch.ones(BS), None, None, True, False

    def run_model(input_ids, batch):
        r.passes += 1
        ids = [100 * r.passes + i for i in range(BS)]
        device.host.append(f"launch {r.passes}")
        device.put(
            f"forward {r.passes}", lambda: device.ids.__setitem__(slice(None), ids)
        )
        return torch.zeros(BS, 8)

    r.prepare_model, r.run_model = prepare_model, run_model
    return r


def prefill(tag, final=(True, True, False), **changes):
    batch = types.SimpleNamespace(
        req_ids=[7, 8, 9],
        first_tokens_tag=tag,
        is_dummy_run=False,
        is_mixed=False,
        is_final_chunk=list(final),
        next_token_ids=None,
        total_seqs_num=BS,
        total_seqs_num_prefill=BS,
        total_seqs_num_decode=0,
        total_tokens_num=100,
        num_spec_step=0,
        temperatures=np.zeros(BS, np.float32),
        any_logprobs=False,
        return_logprobs=[False] * BS,
        required_channel=None,
        structured_requests={},
        produces_output=lambda: any(final),
    )
    vars(batch).update(changes)
    return batch


class Sink:
    """The worker's sender, without its thread."""

    def __init__(self):
        self.sent = []
        self.sender = FirstTokenSender(self.sent.append)
        self.sender._thread = object()  # nothing runs beside the runner

    def put(self, *args):
        self.sender.put(*args)

    def deliver(self):
        self.sender.deliver()


def test_a_tagged_step_replies_with_the_device_still_at_its_start(rm, device):
    r = runner_on(rm, device)
    r.first_token_sink = Sink()
    out = r.forward(prefill(tag=5))
    # The host waited for nothing and the device has run nothing.
    assert device.host == ["prepare", "launch 1"] and device.done == 0
    assert out.first_tokens_tag == 5 and out.first_tokens_rows == 9000
    assert out.req_ids == [7, 8, 9] and out.token_ids == [(TOKEN_LATER,)] * BS
    assert list(out.num_rejected) == list(out.num_bonus) == [0] * BS
    assert out.draft_token_ids is None and not out.is_deferred_out
    # What the step owes comes behind its writes, the marks last.
    device.run_to(device.launched)
    names = [n for n in device.log if n != "event"]
    assert names == [
        "forward 1",
        "sync point",
        "draft kv",
        "ids copy",
        "commit",
        "staging done",
        "pool progress",
        "kv ready [7, 8]",
    ]


@pytest.mark.parametrize("next_step", ["tagged", "middle", "dummy"])
def test_the_ids_outlive_the_buffer_and_leave_before_the_next_launch(
    rm, device, next_step
):
    r = runner_on(rm, device)
    r.first_token_sink = sink = Sink()
    r.forward(prefill(tag=1))
    assert sink.sent == []
    second = {
        "tagged": prefill(tag=2),
        "middle": prefill(tag=None, final=(False, False, False)),
        "dummy": prefill(tag=None, req_ids=[], is_dummy_run=True, is_final_chunk=None),
    }[next_step]
    launches = r.run_model

    def run_model(*args):
        assert [(m.tag, m.tokens) for m in sink.sent] == [(1, {7: 100, 8: 101, 9: 102})]
        return launches(*args)

    r.run_model = run_model
    r.forward(second)
    # The host waited for the last pass's copy alone, before the launch.
    assert device.host[:5] == ["prepare", "launch 1", "prepare", "wait", "wait"]
    sink.deliver()
    assert [m.tag for m in sink.sent] == ([1, 2] if next_step == "tagged" else [1])
    if next_step == "tagged":
        assert sink.sent[1].tokens == {7: 200, 8: 201, 9: 202}
    assert not r._pp_pending_out


def test_the_copy_alone_keeps_the_ids_from_the_next_replay(rm, device):
    """Without the wait before the launch too: the copy is on the forward's
    stream, ahead of the next graph's writes to the same buffer."""
    r = runner_on(rm, device)
    r.first_token_sink = sink = Sink()
    sink.deliver = lambda: None
    r.forward(prefill(tag=1))
    r.forward(prefill(tag=2))
    device.run_to(device.launched)
    assert device.ids == [200, 201, 202]
    sink.sender.deliver()
    assert [list(m.tokens.values()) for m in sink.sent] == [
        [100, 101, 102],
        [200, 201, 202],
    ]


@pytest.mark.parametrize(
    "why",
    [
        "no tag",
        "no sender",
        "logprobs",
        "constraints",
        "a drafting producer",
        "deferred output",
        "a step override",
        "outputs to settle",
    ],
)
def test_any_other_step_is_not_split(rm, device, why):
    r = runner_on(rm, device, context_kv_only=why != "a drafting producer")
    batch = prefill(tag=None if why == "no tag" else 5)
    if why != "no sender":
        r.first_token_sink = Sink()
    if why == "logprobs":
        batch.any_logprobs = True
    if why == "deferred output":
        r.tokenID_processor.is_deferred_out = True
    if why == "a step override":
        r._served = object()
    if why == "outputs to settle":
        r._settle_outputs = lambda deferred: None
    if why in ("no tag", "no sender"):
        out = r.forward(batch)
        assert device.host == ["prepare", "launch 1", "tolist"]
        assert out.token_ids == [(100,), (101,), (102,)]
        assert out.first_tokens_tag is None and not r._pp_pending_out
    elif why == "constraints":
        r._first_tokens_follow = lambda *a: pytest.fail("asked")
        device.constraints = types.SimpleNamespace(logits=None, commit=lambda *a: None)
        assert r.forward(batch).first_tokens_tag is None
    else:
        assert not r._first_tokens_follow(batch, None)


def test_a_verified_step_is_not_split(rm, device):
    r = runner_on(rm, device)
    assert r._first_tokens_follow(prefill(tag=5), None)
    assert not r._first_tokens_follow(prefill(tag=5), object())
