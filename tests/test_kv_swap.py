# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`--preemption-mode swap`: the scheduler's swap state machine and the
worker's copies (`atom.model_engine.kv_swap`), on CPU tensors.

The end-to-end tests drive a `Scheduler` with a fake deferred-output runner
whose "KV" and "state" are real tensors the `KVSwapEngine` copies: every
forward checks that a sequence finds the bytes it wrote, in whatever blocks
and slot it holds now, before writing more. A swap that moved the wrong
bytes, restored into the wrong place, or copied after a later writer reused a
freed block fails that check, not just a counter.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import MockConfig

from atom.model_engine.kv_swap import (
    SWAP_DROP,
    SWAP_IN,
    SWAP_OUT,
    KVSwapEngine,
    PinnedHostPool,
    SwapOp,
    SwapSpace,
    swap_unsupported_reason,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

BLOCK = 4
PAGE_WIDTHS = (8, 24)  # two PAGE planes, 32 B a block
SLOT_LAYERS = 3


def make_sched(
    num_blocks=12,
    state_slots=0,
    swap_gib=1.0,
    max_num_seqs=4,
    prefix_caching=False,
    mtp_k=0,
    staging_bytes=1 << 20,
    **overrides,
):
    entries = {"kv": num_blocks}
    entry_bytes = {"kv": sum(PAGE_WIDTHS)}
    if state_slots:
        entries["state"] = state_slots
        entry_bytes["state"] = SLOT_LAYERS * 2 * 4
    spec = (
        SimpleNamespace(num_speculative_tokens=mtp_k, use_dspark=lambda: False)
        if mtp_k
        else None
    )
    config = MockConfig(
        kv_cache_block_size=BLOCK,
        num_kvcache_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=prefix_caching,
        preemption_mode="swap",
        swap_space_gib=swap_gib,
        pool_entries=entries,
        pool_entry_bytes=entry_bytes,
        pool_entries_per_req={"state": 1},
        speculative_config=spec,
        **overrides,
    )
    sched = Scheduler(config)
    device = FakeDevice(num_blocks, state_slots, staging_bytes)
    sched.swap_executor = device.execute
    return sched, device


class FakeDevice:
    """The worker side: pool tensors, a real `KVSwapEngine`, and a deferred-
    output "model" whose tokens and state follow from what it has computed."""

    def __init__(self, num_blocks, state_slots, staging_bytes):
        self.pages = [
            torch.zeros(num_blocks, w, dtype=torch.uint8) for w in PAGE_WIDTHS
        ]
        slot_planes = []
        if state_slots:
            self.state = torch.zeros(SLOT_LAYERS, state_slots, 2, dtype=torch.float32)
            self.cursor = torch.zeros(state_slots, dtype=torch.int32)
            slot_planes = [(self.state, 1), (self.cursor, 0)]
        self.engine = KVSwapEngine(
            self.pages,
            slot_planes,
            capacity_bytes=1 << 30,
            pin=False,
            arena_bytes=4096,
            staging_bytes=staging_bytes,
            verify=True,
        )
        self.calls: list[list[SwapOp]] = []
        # Per request: output tokens computed so far, blocks whose KV it wrote.
        self.k: dict[int, int] = {}
        self.written: dict[int, int] = {}
        self.prev = None
        self.prefill_tokens = 0

    def execute(self, ops):
        self.calls.append(list(ops))
        return self.engine.execute(ops)

    @staticmethod
    def token(req_id, k):
        return 1000 + 100 * req_id + k

    @staticmethod
    def kv_byte(seq, block):
        """A prompt block's KV follows from its tokens (prefix-cache blocks
        are shared); a generated block's is the request's own."""
        if (block + 1) * BLOCK <= seq.num_prompt_tokens:
            return sum(seq.token_ids[block * BLOCK : (block + 1) * BLOCK]) % 251 + 1
        return (17 * seq.id + block + 1) % 251

    def _check_and_write(self, seq):
        rid = seq.id
        for j in range(self.written.get(rid, 0)):
            b = seq.block_table[j]
            for plane in self.pages:
                assert int(plane[b, 0]) == self.kv_byte(
                    seq, j
                ), f"seq {rid} block {j} (id {b}) lost its KV"
        for j, b in enumerate(seq.block_table):
            for plane in self.pages:
                plane[b].fill_(self.kv_byte(seq, j))
        self.written[rid] = len(seq.block_table)
        if seq.has_per_req_cache:
            slot = seq.state_slot
            expect = float(rid * 1000 + self.k.get(rid, 0))
            if rid in self.k:
                assert float(self.state[0, slot, 0]) == expect, f"seq {rid} state"
                assert int(self.cursor[slot]) == rid, f"seq {rid} cursor"

    def _advance_state(self, seq):
        if seq.has_per_req_cache:
            self.state[:, seq.state_slot].fill_(float(seq.id * 1000 + self.k[seq.id]))
            self.cursor[seq.state_slot] = seq.id

    def forward(self, batch, seqs):
        """One forward: verify and rewrite KV/state, return the previous
        batch's tokens (deferred output)."""
        rows, toks = [], []
        for i, rid in enumerate(batch.req_ids):
            seq = seqs[rid]
            if i < batch.total_seqs_num_prefill:
                self.prefill_tokens += int(batch.num_scheduled_tokens[i])
                if batch.num_cached_tokens[i] == 0:
                    self.written[rid] = 0  # a (re)prefill rewrites from scratch
                    self.k.pop(rid, None)
                final = batch.is_final_chunk is None or batch.is_final_chunk[i]
                self._check_and_write(seq)
                if not final:
                    continue
                done = batch.num_cached_tokens[i] + int(batch.num_scheduled_tokens[i])
                self.k[rid] = done - seq.num_prompt_tokens
            else:
                self._check_and_write(seq)
            rows.append(rid)
            toks.append((self.token(rid, self.k[rid]),))
            self.k[rid] += 1
            self._advance_state(seq)
        out = (
            ScheduledBatchOutput(
                list(self.prev[0]),
                list(self.prev[1]),
                np.zeros(len(self.prev[0]), np.int32),
                np.zeros(len(self.prev[0]), np.int32),
                None,
                is_deferred_out=True,
            )
            if self.prev
            else ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True)
        )
        if batch.produces_output():
            self.prev = (rows, toks)
        return out


def step(sched, device):
    result = sched.schedule()
    if result is None or result[0] is None or not result[0].req_ids:
        return None
    batch, seqs = result
    out = device.forward(batch, seqs)
    sched.postprocess(list(seqs.values()), out, batch=batch)
    return batch


def run_to_completion(sched, device, seqs, max_steps=400):
    for _ in range(max_steps):
        if all(s.status == SequenceStatus.FINISHED for s in seqs):
            return
        step(sched, device)
    raise AssertionError("did not finish")


def add(sched, prompt_len, max_tokens, base=10, state=False):
    seq = Sequence(
        list(range(base, base + prompt_len)),
        BLOCK,
        SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        has_per_req_cache=state,
    )
    sched.add(seq)
    return seq


def outputs_ok(seq, max_tokens):
    expect = [FakeDevice.token(seq.id, k) for k in range(max_tokens)]
    assert (
        list(seq.completion_token_ids) == expect
    ), f"seq {seq.id}: {list(seq.completion_token_ids)} != {expect}"


# --------------------------------------------------------------- end to end


@pytest.mark.parametrize("state", [False, True])
def test_pressure_swaps_out_and_back_with_exact_outputs_and_no_recompute(state):
    sched, device = make_sched(num_blocks=12, state_slots=8 if state else 0)
    seqs = [add(sched, 8, 18, base=10 * (i + 1), state=state) for i in range(3)]
    prompt_tokens = sum(s.num_prompt_tokens for s in seqs)
    run_to_completion(sched, device, seqs)
    stats = sched.swap_space.stats()
    assert stats["swap_outs"] > 0, "the pool never ran short; test sized wrong"
    assert stats["swap_ins"] == stats["swap_outs"]
    # ATOM_SWAP_VERIFY's digests: every round trip bitwise exact.
    assert device.engine.verified_ok == stats["swap_ins"]
    assert device.engine.verify_mismatch == 0
    assert stats["swapped"] == 0 and sched.swap_space.used_bytes == 0
    # Nothing recomputed: the only prefill is each prompt, once.
    assert device.prefill_tokens == prompt_tokens
    for seq in seqs:
        outputs_ok(seq, 18)
    assert not device.engine._entries
    assert device.engine.host.in_use_bytes == 0
    bm = sched.block_manager
    assert bm.kv.num_free == 12
    if state:
        assert bm.state.has_free(8)


def test_staging_chunks_do_not_change_the_bytes():
    sched, device = make_sched(num_blocks=12, state_slots=8, staging_bytes=8)
    seqs = [add(sched, 8, 18, base=10 * (i + 1), state=True) for i in range(3)]
    run_to_completion(sched, device, seqs)
    assert sched.swap_space.swap_outs > 0
    for seq in seqs:
        outputs_ok(seq, 18)


def test_full_host_pool_falls_back_to_recompute():
    sched, device = make_sched(num_blocks=12, swap_gib=1e-9)
    seqs = [add(sched, 8, 18, base=10 * (i + 1)) for i in range(3)]
    prompt_tokens = sum(s.num_prompt_tokens for s in seqs)
    run_to_completion(sched, device, seqs)
    assert sched.swap_space.swap_outs == 0
    assert sched.swap_space.refused_full > 0
    assert sched.total_preemptions > 0
    # Recompute re-prefilled the preempted context, and the outputs still hold.
    assert device.prefill_tokens > prompt_tokens
    for seq in seqs:
        outputs_ok(seq, 18)


def test_swap_out_runs_before_the_pass_returns_and_in_after_out():
    sched, device = make_sched(num_blocks=12)
    seqs = [add(sched, 8, 18, base=10 * (i + 1)) for i in range(3)]
    seen = []
    real = sched.swap_executor

    def executor(ops):
        seen.append(("exec", [op.kind for op in ops]))
        return real(ops)

    sched.swap_executor = executor
    for _ in range(200):
        if all(s.status == SequenceStatus.FINISHED for s in seqs):
            break
        n_before = sched.swap_space.swap_outs + sched.swap_space.swap_ins
        result = sched.schedule()
        n_after = sched.swap_space.swap_outs + sched.swap_space.swap_ins
        if n_after != n_before:
            # Copies queued in this pass already ran, before it returned.
            assert seen and seen[-1][0] == "exec"
            assert not sched._swap_ops
            kinds = seen[-1][1]
            if SWAP_OUT in kinds and SWAP_IN in kinds:
                assert kinds.index(SWAP_OUT) < kinds.index(SWAP_IN)
        if result is None or not result[0].req_ids:
            continue
        batch, active = result
        sched.postprocess(
            list(active.values()), device.forward(batch, active), batch=batch
        )
    assert sched.swap_space.swap_outs > 0


def test_a_freed_block_handed_to_a_remote_writer_cannot_corrupt_the_copy():
    """The victim's blocks go back to the pool in the pass that swaps it out,
    and a later pass may hand them to a writer off the forward stream (a P/D
    receive). Its writes land as soon as that pass returns -- here, at once --
    and the victim must still come back with its own bytes."""
    sched, device = make_sched(num_blocks=12)
    seqs = [add(sched, 8, 18, base=10 * (i + 1)) for i in range(3)]
    freed_seen = set()
    for _ in range(300):
        if all(s.status == SequenceStatus.FINISHED for s in seqs):
            break
        result = sched.schedule()
        # Remote writer: scribble over every free block right after the pass.
        for b in range(12):
            if not sched.block_manager.kv.is_used(b):
                for plane in device.pages:
                    plane[b].fill_(0xEE)
                freed_seen.add(b)
        if result is None or not result[0].req_ids:
            continue
        batch, active = result
        sched.postprocess(
            list(active.values()), device.forward(batch, active), batch=batch
        )
    assert sched.swap_space.swap_outs > 0
    for seq in seqs:
        outputs_ok(seq, 18)


def test_new_admissions_wait_while_seqs_are_swapped_out():
    sched, device = make_sched(num_blocks=12)
    seqs = [add(sched, 8, 18, base=10 * (i + 1)) for i in range(3)]
    late = None
    admitted_while_ready_to_return = False
    for _ in range(300):
        if sched.swapped and late is None:
            late = add(sched, 4, 2, base=500)
        ready = sched._swap_in_pending()
        everyone = seqs + ([late] if late is not None else [])
        if all(s.status == SequenceStatus.FINISHED for s in everyone):
            break
        step(sched, device)
        if ready and late is not None and late.block_table and sched.swapped:
            admitted_while_ready_to_return = True
    assert late is not None
    assert not admitted_while_ready_to_return
    for seq in seqs:
        outputs_ok(seq, 18)
    outputs_ok(late, 2)


# ------------------------------------------------------ swap == skipped step


def _decode_steps(sched, device, n):
    for _ in range(n):
        step(sched, device)


@pytest.mark.parametrize("mtp_k", [0, 3])
def test_swapped_seq_resumes_exactly_like_a_seq_that_skipped_steps(mtp_k):
    """Swap-out keeps the placeholders and drafts of the forward in flight;
    the deferred output settles them while swapped out, and the seq comes
    back as a seq that missed those steps would: same tokens, same
    placeholder run, same window staged for its next forward."""

    def setup():
        Sequence.counter = itertools.count()  # the twins share request ids
        sched, device = make_sched(num_blocks=32, state_slots=4, mtp_k=mtp_k)
        x = add(sched, 6, 30, base=10, state=True)
        y = add(sched, 6, 30, base=40, state=True)
        _decode_steps(sched, device, 3)
        return sched, device, x, y

    a, dev_a, xa, _ = setup()
    b, dev_b, xb, _ = setup()
    assert list(xa.token_ids) == list(xb.token_ids)
    placeholders = xa.num_placeholder_tokens
    tokens_before = list(xa.token_ids)

    # A: swap x out in this pass. B: leave it out of this pass's batch.
    a.running.remove(xa)
    a._swap_out(xa)
    assert xa.status == SequenceStatus.SWAPPED
    assert list(xa.token_ids) == tokens_before
    assert xa.num_placeholder_tokens == placeholders
    assert not xa.block_table and xa.state_slots == []
    assert xa.id in a._swap_settling
    step(a, dev_a)
    # B: out of this pass's batch only; postprocess still sees it running.
    b.running.remove(xb)
    batch, active = b.schedule()
    b.running.append(xb)
    b.postprocess(list(active.values()), dev_b.forward(batch, active), batch=batch)
    # The deferred output settled the swapped seq like the skipped one.
    assert xa.id not in a._swap_settling
    for field in ("num_tokens", "num_rejected", "num_placeholder_tokens"):
        assert getattr(xa, field) == getattr(xb, field), field
    assert list(xa.token_ids) == list(xb.token_ids)
    assert np.array_equal(np.asarray(xa.spec_token_ids), np.asarray(xb.spec_token_ids))

    # Next pass: x comes back (A) / is scheduled again (B) into the same window.
    ra = a.schedule()
    rb = b.schedule()
    assert xa.status == SequenceStatus.RUNNING
    ba, bb = ra[0], rb[0]
    ia, ib = ba.req_ids.index(xa.id), bb.req_ids.index(xb.id)
    n = int(ba.num_scheduled_tokens[ia])
    sa = int(np.sum(ba.num_scheduled_tokens[:ia]))
    sb = int(np.sum(bb.num_scheduled_tokens[:ib]))
    assert list(ba.scheduled_tokens[sa : sa + n]) == list(
        bb.scheduled_tokens[sb : sb + n]
    )
    assert ba.context_lens[ia] == bb.context_lens[ib]
    assert ba.num_rejected[ia] == bb.num_rejected[ib]
    assert len(xa.block_table) == len(xb.block_table)
    # Its bytes came back into the blocks and slot it holds now.
    dev_a._check_and_write(xa)


def test_settling_swap_stays_out_until_its_output_arrives():
    sched, device = make_sched(num_blocks=32, mtp_k=0)
    x = add(sched, 6, 30, base=10)
    add(sched, 6, 30, base=40)
    _decode_steps(sched, device, 2)
    sched.running.remove(x)
    sched._swap_out(x)
    batch, active = sched.schedule()
    # Its last forward's output is still owed: it may not come back yet.
    assert x in sched.swapped and x.id in sched._swap_settling
    assert x.id not in batch.req_ids
    sched.postprocess(list(active.values()), device.forward(batch, active), batch=batch)
    assert x.id not in sched._swap_settling
    batch, active = sched.schedule()
    assert x.id in batch.req_ids and x.status == SequenceStatus.RUNNING


def test_unsettled_swap_with_nothing_left_to_run_recomputes():
    """With no forward to come, nothing would settle the swapped seq's last
    output: it goes back to recompute instead of waiting forever."""
    sched, device = make_sched(num_blocks=32, mtp_k=0)
    x = add(sched, 6, 30, base=10)
    _decode_steps(sched, device, 2)
    sched.running.remove(x)
    sched._swap_out(x)
    result = sched.schedule()
    assert result is None or not result[0].req_ids
    assert not sched.swapped and not sched._swap_settling
    assert x in sched.waiting and x.status == SequenceStatus.WAITING
    assert x.num_placeholder_tokens == 0
    assert sched.swap_space.used_bytes == 0 and not device.engine._entries
    run_to_completion(sched, device, [x])
    outputs_ok(x, 30)


# --------------------------------------------------------- prefix sharing


def test_prefix_shared_blocks_are_neither_double_freed_nor_overwritten():
    sched, device = make_sched(num_blocks=20, prefix_caching=True)
    prompt = list(range(100, 112))  # 3 full blocks
    a = Sequence(prompt, BLOCK, SamplingParams(max_tokens=20, ignore_eos=True))
    sched.add(a)
    _decode_steps(sched, device, 3)
    b = Sequence(prompt, BLOCK, SamplingParams(max_tokens=20, ignore_eos=True))
    sched.add(b)
    _decode_steps(sched, device, 2)
    bm = sched.block_manager
    shared = [blk for blk in a.block_table[:2] if blk in b.block_table]
    assert shared, "b did not hit a's prefix"
    refs = {blk: bm.kv.block(blk).ref_count for blk in shared}
    assert all(r == 2 for r in refs.values())
    hashes_a = [bm.kv.block(blk).hash for blk in a.block_table[:3]]

    # Swap b out: the shared blocks keep a's reference and a's bytes.
    sched.running.remove(b)
    sched._swap_out(b)
    step(sched, device)
    for blk in shared:
        assert bm.kv.block(blk).ref_count == 1
        assert blk in a.block_table
    # Back in: private copies of every block, published under the same hashes.
    for _ in range(50):
        if b.status == SequenceStatus.RUNNING:
            break
        step(sched, device)
    assert b.status == SequenceStatus.RUNNING
    assert not set(b.block_table) & set(shared)
    assert [bm.kv.block(blk).hash for blk in b.block_table[:3]] == hashes_a
    run_to_completion(sched, device, [a, b])
    assert bm.kv.num_free == 20


# --------------------------------------------------------- aborts, guards


def test_abort_while_swapped_frees_the_host_copy():
    sched, device = make_sched(num_blocks=32)
    x = add(sched, 6, 30, base=10)
    y = add(sched, 6, 30, base=40)
    _decode_steps(sched, device, 2)
    sched.running.remove(x)
    sched._swap_out(x)
    step(sched, device)  # flush the copy-out, settle the last output
    assert x.id in device.engine._entries
    assert sched.abort_request(x.id)
    assert x not in sched.swapped and x.id not in sched.swap_space
    assert x.status == SequenceStatus.FINISHED and x.leave_reason == "aborted"
    assert x in sched.take_rejected()
    step(sched, device)  # the drop rides the next pass
    assert x.id not in device.engine._entries
    assert device.engine.host.in_use_bytes == 0
    assert any(op.kind == SWAP_DROP for call in device.calls for op in call)
    run_to_completion(sched, device, [y])


def test_finish_while_settling_drops_the_host_copy():
    sched, device = make_sched(num_blocks=32)
    x = add(sched, 6, 2, base=10)  # finishes on the output it settles
    add(sched, 6, 30, base=40)
    _decode_steps(sched, device, 2)
    sched.running.remove(x)
    sched._swap_out(x)
    step(sched, device)
    step(sched, device)
    assert x.status == SequenceStatus.FINISHED
    assert x not in sched.swapped and x.id not in sched.swap_space
    assert x.id not in device.engine._entries


def test_no_swap_of_a_seq_the_connector_holds_or_mid_prefill(monkeypatch):
    sched, device = make_sched(num_blocks=32)
    x = add(sched, 6, 30, base=10)
    _decode_steps(sched, device, 2)
    assert sched._can_swap_out(x)
    monkeypatch.setattr(sched, "_is_preemptable", lambda seq: False)
    assert not sched._can_swap_out(x)
    monkeypatch.undo()
    x.is_partial_prefill = True
    assert not sched._can_swap_out(x)
    x.is_partial_prefill = False
    x.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not sched._can_swap_out(x)
    x.status = SequenceStatus.RUNNING
    sched.swap_executor = None
    assert not sched._can_swap_out(x)


def test_state_fork_or_load_in_flight_recomputes(monkeypatch):
    sched, device = make_sched(num_blocks=32, state_slots=4)
    x = add(sched, 6, 30, base=10, state=True)
    _decode_steps(sched, device, 2)
    assert sched._can_swap_out(x)
    x.state_fork_src = 3
    assert not sched._can_swap_out(x)
    x.state_fork_src = -1
    x.offload_joint.load_hash = 1234
    assert not sched._can_swap_out(x)
    x.offload_joint.load_hash = -1


def test_kv_change_turns_swapped_seqs_into_recompute():
    sched, device = make_sched(num_blocks=32)
    x = add(sched, 6, 30, base=10)
    add(sched, 6, 30, base=40)
    _decode_steps(sched, device, 2)
    sched.running.remove(x)
    sched._swap_out(x)
    step(sched, device)
    assert x in sched.swapped and x.id not in sched._swap_settling
    sched.preempt_running()
    assert not sched.swapped and sched.swap_space.used_bytes == 0
    assert x in sched.waiting and x.num_placeholder_tokens == 0
    assert not device.engine._entries


def test_unsupported_configs_refuse_at_startup():
    base = {
        "swap_space_gib": 1.0,
        "pool_entries": {"kv": 8},
        "pool_entry_bytes": {"kv": 32},
    }
    ok = SimpleNamespace(pipeline_parallel_size=1, **base)
    assert swap_unsupported_reason(ok) is None
    assert "pipeline" in swap_unsupported_reason(
        SimpleNamespace(**{**base, "pipeline_parallel_size": 2})
    )
    assert "swap-space" in swap_unsupported_reason(
        SimpleNamespace(**{**base, "swap_space_gib": 0, "pipeline_parallel_size": 1})
    )
    swa = SimpleNamespace(
        **{**base, "pool_entries": {"kv": 8, "swa": 4}, "pipeline_parallel_size": 1}
    )
    assert "swa" in swap_unsupported_reason(swa)
    with pytest.raises(ValueError, match="pipeline"):
        make_sched(pipeline_parallel_size=2)


def test_recompute_mode_is_untouched():
    config = MockConfig(kv_cache_block_size=BLOCK, num_kvcache_blocks=12)
    sched = Scheduler(config)
    assert sched.swap_space is None
    seq = add(sched, 8, 4)
    sched.schedule()
    assert not sched._can_swap_out(seq)


# ------------------------------------------------------------ host pool


def test_host_pool_first_fit_coalesces_and_refuses_double_free():
    pool = PinnedHostPool(capacity_bytes=4096, arena_bytes=4096, pin=False)
    a = pool.alloc(1000)
    b = pool.alloc(1000)
    c = pool.alloc(1000)
    assert pool.allocated_bytes == 4096
    pool.free(b)
    d = pool.alloc(900)  # first fit reuses b's hole
    assert d[0] == b[0] and d[1] == b[1]
    pool.free(a)
    pool.free(d)
    pool.free(c)
    assert pool.in_use_bytes == 0
    assert pool.free_bytes() == 4096
    assert len(pool._free_off[0]) == 1  # one coalesced range
    with pytest.raises(RuntimeError, match="twice"):
        pool.free(a)
    big = pool.alloc(10_000)  # past the arena: one of its own
    assert big[0] == 1 and pool.allocated_bytes >= 4096 + 10_000


def test_engine_round_trip_into_new_blocks_and_slots():
    pages = [
        torch.arange(10 * 6, dtype=torch.uint8).view(10, 6),
        torch.arange(10 * 4, dtype=torch.uint8).view(10, 4) + 100,
    ]
    state = torch.randn(3, 5, 2, 2)
    cursor = torch.arange(5, dtype=torch.int32)
    engine = KVSwapEngine(
        pages, [(state, 1), (cursor, 0)], 1 << 20, pin=False, staging_bytes=7
    )
    want_pages = [p[[1, 4, 7]].clone() for p in pages]
    want_state = state[:, [2]].clone()
    want_cursor = cursor[[2]].clone()
    stats = engine.execute([SwapOp(SWAP_OUT, 9, (1, 4, 7), (2,))])
    assert stats["bytes_out"] > 0
    for p in pages:
        p.fill_(0)
    state.zero_()
    cursor.zero_()
    engine.execute([SwapOp(SWAP_IN, 9, (3, 0, 9), (4,))])
    for p, want in zip(pages, want_pages):
        assert torch.equal(p[[3, 0, 9]], want)
        assert int(p[[1, 2, 4, 5, 6, 7, 8]].sum()) == 0
    assert torch.equal(state[:, [4]], want_state)
    assert torch.equal(cursor[[4]], want_cursor)
    assert not engine._entries and engine.host.in_use_bytes == 0
    with pytest.raises(RuntimeError, match="nothing swapped"):
        engine.execute([SwapOp(SWAP_IN, 9, (3,), ())])


def test_verify_counts_exact_round_trips_and_catches_a_wrong_landing():
    pages = [torch.arange(8 * 4, dtype=torch.uint8).view(8, 4)]
    state = torch.randn(2, 4, 3)
    engine = KVSwapEngine(pages, [(state, 1)], 1 << 20, pin=False, verify=True)
    engine.execute([SwapOp(SWAP_OUT, 1, (1, 2), (0,))])
    engine.execute([SwapOp(SWAP_IN, 1, (5, 6), (3,))])
    assert (engine.verified_ok, engine.verify_mismatch) == (1, 0)
    # A scatter that lands one block off is caught.
    engine.execute([SwapOp(SWAP_OUT, 2, (5, 6), (3,))])
    real = engine._scatter_from_host

    def off_by_one(plane, dim, idx, host):
        real(plane, dim, idx + 1 if dim == 0 and plane is pages[0] else idx, host)

    engine._scatter_from_host = off_by_one
    engine.execute([SwapOp(SWAP_IN, 2, (1, 2), (0,))])
    assert engine.verify_mismatch == 1


def test_engine_refuses_a_mismatched_swap_in():
    pages = [torch.zeros(4, 8, dtype=torch.uint8)]
    engine = KVSwapEngine(pages, [], 1 << 20, pin=False)
    engine.execute([SwapOp(SWAP_OUT, 1, (0, 1), ())])
    with pytest.raises(RuntimeError, match="swapped out 2 blocks"):
        engine.execute([SwapOp(SWAP_IN, 1, (2,), ())])


def test_swap_space_ledger():
    space = SwapSpace(capacity_bytes=100_000, block_bytes=100, slot_bytes=50)
    need = space.bytes_for(10, 1)
    assert need > 10 * 100 + 50
    assert space.fits(10, 1)
    from atom.model_engine.kv_swap import SwapRecord

    space.reserve(1, SwapRecord(10, 1, need))
    assert 1 in space and space.used_bytes == need
    with pytest.raises(RuntimeError):
        space.reserve(1, SwapRecord(10, 1, need))
    assert not space.fits(1000, 0)
    assert space.refused_full == 1
    space.release(1, swapped_in=True)
    assert space.used_bytes == 0 and space.swap_ins == 1
