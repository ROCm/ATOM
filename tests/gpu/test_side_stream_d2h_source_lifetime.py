# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A side-stream D2H must keep its default-stream source alive until it ran.

`tokenIDProcessor` copies the sampled ids and logprobs, the MTP verdict
(`spec_counts`, a view of the sampler's `verdict`) and the draft ids to the
host on `async_copy_stream`; DSpark's `VerifyScheduler.record_ell` copies `ell`
on the same stream. The sources are fresh default-stream allocations that the
caller drops right after queuing the copy. The caching allocator does not see
the side-stream read, so unless something holds the source until the copy is
known to have completed, its block goes to the next default-stream allocation,
and a copy that runs late -- anything already queued on the copy stream --
reads that tensor instead. Under MTP the stale bonus count turns into
`num_accepted_tokens`, which the GDN conv kernel adds to the state offset
unchecked: an out-of-bounds read.

Each case first parks the copy stream on a spin kernel that outlasts the
case's host work, so the copy under test cannot run before the next
allocation is written. The positive controls strip the holds (and the wait in
`clean()`) and show each scenario does race; without them a pass would say
nothing.

A trial counts only if the copy stream was still parked once the source was
overwritten; where the trial itself waits for the copy (the fence, `clean()`),
only if a separate default-stream write overtook the parked stream. A host
stall longer than the spin kernel, or a copy stream that came to share the
default stream's hardware queue, ends the spin first: then nothing raced, and
the trial is run again on a new stream. Stale data fails a protective test from
any trial.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from atom.model_engine.model_runner import tokenIDProcessor
from atom.model_engine.output_transfer import D2HQueue
from atom.model_engine.output_words import output_words
from atom.spec_decode import dspark_verify
from atom.spec_decode.dspark_verify import VerifyScheduler
from gpu.parked_stream import ParkedStream, run_until_staged

DEV = torch.device("cuda:0")
BS = 32
NUM_SPEC = 3
GOOD = 2
STALE = 16385
TRIALS = 20

_COPY_STREAM = None
_FORWARD_DONE = None


class CopyResult(NamedTuple):
    is_stale: bool
    is_reused: bool  # the overwrite landed on the source's storage


def _copy_stream():
    """A stream that does not share a hardware queue with the default stream.

    HIP maps streams onto a few hardware queues. On one that shares the default
    stream's queue, the next step's write waits behind the parked copy, so the
    race cannot happen there and the positive control would fail for that
    reason alone.
    """
    global _COPY_STREAM
    if _COPY_STREAM is not None:
        return _COPY_STREAM
    for _ in range(64):
        stream = torch.cuda.Stream(DEV)
        torch.cuda.synchronize()
        own_queue = ParkedStream(stream).is_overtaken_by_new_write()
        stream.synchronize()
        if own_queue:
            _COPY_STREAM = stream
            return stream
    pytest.fail("no stream with its own hardware queue in 64 tries")


def _forward_done():
    """Stands in for the runner's forward_done_event: one event, re-recorded."""
    global _FORWARD_DONE
    if _FORWARD_DONE is None:
        _FORWARD_DONE = torch.cuda.Event()
    _FORWARD_DONE.record()
    return _FORWARD_DONE


def _processor():
    proc = object.__new__(tokenIDProcessor)
    proc.async_copy_stream = _copy_stream()
    proc._output_request_capacity = BS
    proc.num_spec_tokens = NUM_SPEC
    proc.clean()
    return proc


def _verify_scheduler(proc):
    vs = object.__new__(VerifyScheduler)
    vs.runner = SimpleNamespace(
        tokenID_processor=proc, config=SimpleNamespace(max_num_seqs=BS)
    )
    vs._last_ell = None
    vs._ell_pending = []
    vs._ell_map = {}
    vs._ell_stage_ring = None
    vs._ell_stage_idx = 0
    vs._ell_slot_event = [None] * dspark_verify._MAX_ELL_INFLIGHT
    vs._ell_slot_source = [None] * dspark_verify._MAX_ELL_INFLIGHT
    vs._ell_oneoff_inflight = []
    vs._ell_last_slot = None
    return vs


def _stale_reads(trial):
    """How many trials read stale data, over every trial run, and in how many of
    the TRIALS that staged the race the overwrite landed on the source's storage."""
    proc = _processor()

    def run_trial():
        global _COPY_STREAM
        nonlocal proc
        good, staged, reused = trial(proc)
        if not staged:
            _COPY_STREAM = None
            proc = _processor()
        return staged, CopyResult(is_stale=not good, is_reused=reused)

    tries = run_until_staged(run_trial, TRIALS)
    num_stale = sum(result.is_stale for _, result in tries)
    num_reused = sum(staged and result.is_reused for staged, result in tries)
    return num_stale, num_reused


def _fresh(shape, dtype):
    t = torch.empty(shape, dtype=dtype, device=DEV)
    t.fill_(GOOD)
    return t


def _next_step_allocations():
    # Several same-size blocks, kept alive together, so every source freed in
    # this case is reused and overwritten.
    nxt = [torch.empty((3, BS), dtype=torch.int32, device=DEV) for _ in range(4)]
    for t in nxt:
        t.fill_(STALE)
    return nxt


def _reuses(nxt, *source_ptrs):
    """Whether the allocator gave a released source's storage to `nxt`. Every
    tensor here fits one 512-byte block, so shared storage starts alike."""
    return any(t.data_ptr() in source_ptrs for t in nxt)


def _spec_status_trial(proc):
    torch.cuda.synchronize()
    parked = ParkedStream(proc.async_copy_stream)
    verdict = _fresh((3, BS), torch.int32)
    ready = _forward_done()
    proc.spec_status_queue.send(verdict[:2], ready=ready)
    source_ptr = verdict.data_ptr()
    del verdict
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    num_rejected, num_bonus = proc.recv_spec_status()
    good = bool((num_rejected == GOOD).all() and (num_bonus == GOOD).all())
    return good, staged, reused


def _sampled_ids_trial(proc):
    torch.cuda.synchronize()
    parked = ParkedStream(proc.async_copy_stream)
    sampled = _fresh((3, BS), torch.int32)
    ready = _forward_done()
    proc.send_to_cpu_async(sampled, proc.token_ids_cpu, ready)
    source_ptr = sampled.data_ptr()
    del sampled
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    got = proc.recv_async_output(proc.token_ids_cpu)
    proc.recv_logprobs()
    return bool((got == GOOD).all()), staged, reused


def _logprobs_trial(proc):
    torch.cuda.synchronize()
    parked = ParkedStream(proc.async_copy_stream)
    sampled = _fresh((3, BS), torch.int32)
    logprobs = _fresh(BS, torch.float32)
    ready = _forward_done()
    proc.send_to_cpu_async(sampled, proc.token_ids_cpu, ready, gpu_logprobs=logprobs)
    source_ptr = logprobs.data_ptr()
    del sampled, logprobs
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    proc.recv_async_output(proc.token_ids_cpu)
    return all(v == GOOD for v in proc.recv_logprobs()), staged, reused


def _draft_ids_trial(proc):
    torch.cuda.synchronize()
    parked = ParkedStream(proc.async_copy_stream)
    draft = _fresh((BS, NUM_SPEC), torch.int32)
    proc.send_draft_token_ids_to_cpu(draft)
    source_ptr = draft.data_ptr()
    del draft
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    return bool((proc.recv_draft_token_ids() == GOOD).all()), staged, reused


def _owned_draft_ids_trial(proc, fence=True):
    """The ids in a buffer the drafter owns (a mono draft head's): no hold can
    keep it, the next pass rewrites it in place -- after
    `await_draft_ids_copy`, as `propose_draft_token_ids` runs it."""
    torch.cuda.synchronize()
    owned = _fresh((BS, NUM_SPEC), torch.int32)
    parked = ParkedStream(proc.async_copy_stream)
    own_queue = fence and parked.is_overtaken_by_new_write()
    proc.send_draft_token_ids_to_cpu(owned)
    if fence:
        proc.await_draft_ids_copy(torch.cuda.current_stream())
    owned.fill_(STALE)  # the next draft pass
    if fence:  # the rewrite itself waits for the copy
        staged = own_queue and parked.is_parked()
    else:
        staged = parked.is_overtaken()
    # Rewritten in place, so on the source's storage by construction.
    return bool((proc.recv_draft_token_ids() == GOOD).all()), staged, True


def test_the_next_draft_pass_waits_for_a_fixed_buffers_copy():
    num_stale, _ = _stale_reads(_owned_draft_ids_trial)
    assert num_stale == 0, f"{num_stale} copies read the next pass's ids"


def test_without_the_fence_a_fixed_buffer_races():
    """Positive control: unfenced, the next pass overtakes the late copy."""
    num_stale, _ = _stale_reads(partial(_owned_draft_ids_trial, fence=False))
    assert num_stale > 0, "no copy read the rewritten buffer: nothing here races"


def _record_fresh_ell(vs):
    ell = _fresh(BS, torch.int64)
    vs.set_last_ell(ell)
    vs.record_ell(list(range(BS)))
    vs.set_last_ell(None)
    return ell.data_ptr()


def _ell_trial(proc):
    torch.cuda.synchronize()
    vs = _verify_scheduler(proc)
    parked = ParkedStream(proc.async_copy_stream)
    source_ptr = _record_fresh_ell(vs)
    assert vs._ell_last_slot == 0
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    event, cpu_buf, _ = vs._ell_pending[-1]
    event.synchronize()
    return bool((cpu_buf == GOOD).all()), staged, reused


def _ell_oneoff_trial(proc):
    """The ring slot is still busy, so the copy lands in a one-off buffer."""
    torch.cuda.synchronize()
    vs = _verify_scheduler(proc)
    parked = ParkedStream(proc.async_copy_stream)
    _record_fresh_ell(vs)
    vs._ell_stage_idx = 0
    source_ptr = _record_fresh_ell(vs)
    if vs._ell_last_slot is not None:
        assert not parked.is_parked(), "a slot was handed out while its copy was queued"
    reused = _reuses(_next_step_allocations(), source_ptr)
    staged = parked.is_overtaken()
    event, cpu_buf, _ = vs._ell_pending[-1]
    event.synchronize()
    return bool((cpu_buf == GOOD).all()), staged, reused


def _clean_trial(proc, wait=True):
    """clean() drops every queued entry while the copies are still parked.
    With `wait` False, clean() is patched not to wait for them first."""
    torch.cuda.synchronize()
    parked = ParkedStream(proc.async_copy_stream)
    own_queue = wait and parked.is_overtaken_by_new_write()
    sampled = _fresh((3, BS), torch.int32)
    logprobs = _fresh(BS, torch.float32)
    verdict = _fresh((3, BS), torch.int32)
    draft = _fresh((BS, NUM_SPEC), torch.int32)
    ready = _forward_done()
    proc.send_to_cpu_async(sampled, proc.token_ids_cpu, ready, gpu_logprobs=logprobs)
    proc.spec_status_queue.send(verdict[:2], ready=ready)
    proc.send_draft_token_ids_to_cpu(draft)
    host = [
        proc.token_ids_cpu._pending[0].tensor_view,
        proc.logprobs_cpu._pending[0].tensor_view,
        proc.spec_status_queue._pending[0].tensor_view,
        proc._draft_token_ids_queue._pending[0].tensor_view,
    ]
    source_ptrs = [t.data_ptr() for t in (sampled, logprobs, verdict, draft)]
    del sampled, logprobs, verdict, draft
    if wait:
        staged = own_queue and parked.is_parked()
    proc.clean()
    nxt = _next_step_allocations()
    if not wait:
        staged = parked.is_overtaken()
    reused = _reuses(nxt, *source_ptrs)
    torch.cuda.synchronize()
    del nxt
    return all(bool((h == GOOD).all()) for h in host), staged, reused


TRIAL_FNS = {
    "spec_status": _spec_status_trial,
    "sampled_ids": _sampled_ids_trial,
    "logprobs": _logprobs_trial,
    "draft_ids": _draft_ids_trial,
    "dspark_ell": _ell_trial,
    "dspark_ell_oneoff": _ell_oneoff_trial,
    "clean": _clean_trial,
}


def _remove_holds(monkeypatch):
    """Drop every source reference right after its copy is queued."""
    send = D2HQueue.send
    record_ell = VerifyScheduler.record_ell

    def queue_send(self, source, **kwargs):
        send(self, source, **kwargs)
        self._pending[-1].source = None

    def verify_record_ell(self, req_ids):
        record_ell(self, req_ids)
        self._ell_slot_source = [None] * dspark_verify._MAX_ELL_INFLIGHT
        self._ell_oneoff_inflight = []

    monkeypatch.setattr(D2HQueue, "send", queue_send)
    monkeypatch.setattr(VerifyScheduler, "record_ell", verify_record_ell)


@pytest.mark.parametrize("path", list(TRIAL_FNS))
def test_a_late_copy_still_reads_its_own_step(path):
    num_stale, _ = _stale_reads(TRIAL_FNS[path])
    assert num_stale == 0, f"{path}: {num_stale} copies read the next step's tensor"


@pytest.mark.parametrize("path", list(TRIAL_FNS))
def test_without_the_hold_the_scenario_races(monkeypatch, path):
    """Positive control: the copy really does run after the next allocation."""
    trial = TRIAL_FNS[path]
    if path == "clean":
        # The holds stay; clean() drops them without waiting for the copies.
        monkeypatch.setattr(
            tokenIDProcessor, "_wait_for_pending_copies", lambda self: None
        )
        trial = partial(_clean_trial, wait=False)
    else:
        _remove_holds(monkeypatch)
    num_stale, num_reused = _stale_reads(trial)
    assert num_stale > 0, (
        f"{path}: no copy read the next step's tensor with the holds removed "
        f"(it reused the source's storage in {num_reused}/{TRIALS} trials), so "
        "nothing here exercises the race and the test above proves nothing"
    )


def test_words_are_stored_before_the_next_step_writes_over_their_source(monkeypatch):
    """ATOM_OUTPUTS_BY_WORDS: every value of a verify's counts and ids and of its drafts,
    each a part of wider rows, past one tile of the kernel too."""
    monkeypatch.setenv("ATOM_OUTPUTS_BY_WORDS", "1")
    proc = _processor()
    proc.is_deferred_out, proc.use_spec, proc.num_spec_tokens = True, True, 15
    proc.clean()
    mirror, rng, expected = output_words(proc), torch.Generator().manual_seed(0), []

    def send(n):
        rows = torch.randint(-1, 1 << 30, (n, 18), generator=rng, dtype=torch.int32)
        status = torch.randint(0, 16, (3, BS), generator=rng, dtype=torch.int32)
        at = 0 if n == 1 else slice(None)  # a prefill's ids have one dimension
        expected.append((status[1, :n], status[0, :n], rows[at, :16], rows[:, 3:]))
        rows, status = rows.to(DEV), status.to(DEV)
        counts, ids, drafts = status[:2, :n], rows[at, :16], rows[:, 3:]
        assert mirror(counts, ids) and mirror(drafts)
        proc.spec_status_queue.send(counts)
        proc.token_ids_cpu.send(ids)
        proc.send_draft_token_ids_to_cpu(drafts)
        rows.fill_(STALE)
        status.fill_(STALE)

    def receive():
        got = *proc.recv_spec_status(), proc.recv_async_output(proc.token_ids_cpu)
        got += (proc.recv_draft_token_ids(),)
        for value, want in zip(got, expected.pop(0)):
            assert torch.equal(torch.from_numpy(value), want)

    for n in [1, 3, BS, 2] * 10:
        send(n)
        if len(expected) > 2:  # two steps late, in words others have used before
            receive()

    def sees_the_last_words_while_their_stream_runs():
        send(2)
        behind = ParkedStream(torch.cuda.current_stream())
        proc._wait_for_pending_copies()  # drops the outputs, too
        return behind.is_parked(), None

    run_until_staged(sees_the_last_words_while_their_stream_runs)
