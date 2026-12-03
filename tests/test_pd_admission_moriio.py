# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PD admission on a MoRIIO consumer with per-request state (Kimi-K3's D).

The decode instance receives a prompt's pages past its local prefix hit and
the recurrent state whole. Admission must keep room for every admitted request
to grow, leave a deferred request's KV and state on P, and never stop decode.
"""

from itertools import count
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.sampling_params import SamplingParams

BLOCK = 4  # MockConfig's kv_cache_block_size
DSPARK_K3 = SimpleNamespace(num_speculative_tokens=3, use_dspark=lambda: True)


@pytest.fixture
def moriio_module(monkeypatch):
    with stubbed_aiter():
        module = pytest.importorskip(
            "atom.kv_transfer.disaggregation.moriio.moriio_connector",
            reason="P/D backend deps (triton) are absent on a CPU-only runner",
        )
    monkeypatch.setattr(module, "get_open_port", lambda: 30000)
    monkeypatch.setattr(module, "get_ip", lambda: "127.0.0.1")
    return module


def k3_layout(num_blocks, state_slots):
    """The pool classes Kimi-K3's D publishes: one paged class (MLA plus the
    DSpark draft per block) and one state slot per request (ReplaySSM)."""
    return {
        "num_kvcache_blocks": num_blocks,
        "pool_entry_bytes": {"kv": 1024, "state": 64},
        "pool_entries": {"kv": num_blocks, "state": state_slots},
        "pool_entries_per_req": {"kv": 0, "state": 1},
    }


@pytest.fixture
def build(monkeypatch, moriio_module, seq_factory):
    prompts = count(1000, 1000)

    def make(
        *,
        options,
        num_blocks=40,
        state_slots=16,
        max_num_seqs=16,
        prefix=False,
        role="kv_consumer",
        **overrides,
    ):
        config = MockConfig(
            **k3_layout(num_blocks, state_slots),
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
            enable_prefix_caching=prefix,
            max_num_seqs=max_num_seqs,
            max_model_len=512,
            max_num_batched_tokens=512,
            kv_transfer_config={
                "kv_connector": "moriio",
                "kv_role": role,
                "pd_admission": options,
            },
        )
        for k, v in overrides.items():
            setattr(config, k, v)
        connector = moriio_module.MoRIIOConnectorScheduler(config)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *args: connector
        )
        scheduler = Scheduler(config)

        def request(tokens=16, max_tokens=24, *, prompt=None):
            ids = list(prompt) if prompt is not None else []
            if not ids:
                base = next(prompts)
                ids = list(range(base, base + tokens))
            seq = seq_factory(
                ids,
                sampling_params=SamplingParams(max_tokens=max_tokens),
                has_per_req_cache=True,
            )
            seq.kv_transfer_params = {
                "do_remote_prefill": True,
                "transfer_id": f"p-{seq.id}",
                # P's table also holds the block of the token it sampled.
                "remote_block_ids": list(range(len(ids) // BLOCK + 1)),
                "remote_engine_id": "p0",
                "remote_host": "127.0.0.1",
                "remote_port": 30000,
                "remote_handshake_port": 30000,
                "remote_slot_index": 3,
                "tp_size": 1,
                "first_token_id": 42,
            }
            return seq

        return scheduler, request

    return make


def receive_done(*seqs):
    return KVConnectorOutput(finished_recving={seq.id for seq in seqs})


def run(sched, arrivals, *, max_steps=4000, arrive_every=1):
    """Drive D as the engine does, with P answering every receive one step
    after it is published and the forward sampling token 7 for every row.
    `arrivals` reach D one per `arrive_every` steps. Returns the steps taken
    and the peak running batch."""
    sched.is_deferred_out = False  # one token per row per step, no lag
    queue = list(arrivals)
    total = len(queue)
    pushing: set[int] = set()
    finished = 0
    peak = 0
    for step in range(max_steps):
        if queue and step % arrive_every == 0:
            sched.add(queue.pop(0))
        if pushing:
            sched._update_from_kv_xfer_finished(
                KVConnectorOutput(finished_recving=set(pushing))
            )
            pushing.clear()
        result = sched.schedule()
        if result is None:
            continue
        batch, seqs = result
        meta = batch.connector_meta_output
        if meta is not None:
            pushing |= set(meta.reqs_to_recv)
        peak = max(peak, len(batch.req_ids))
        out = ScheduledBatchOutput(
            list(batch.req_ids), [(7,)] * len(batch.req_ids), None, None, None
        )
        finished += len(sched.postprocess(list(seqs.values()), out, batch=batch))
        if finished == total:
            return step + 1, peak
    raise AssertionError(
        f"{total - finished} of {total} requests unfinished after {max_steps} steps: "
        f"running={len(sched.running)} waiting={len(sched.waiting)} "
        f"free={sched.block_manager.kv.num_free}"
    )


# --- Configuration -----------------------------------------------------------


def test_moriio_consumer_with_per_request_state_is_accepted(build):
    sched, _ = build(options={"enabled": True, "num_reserved_decode_tokens": 8})
    policy = sched.pd_admission
    # Credits are pages: the state slot class is no receive target.
    assert policy.block_bytes == 1024
    assert policy.reserve_tokens == 8
    # Without speculation one decode step writes one token past the length.
    assert (policy.first_decode_tokens, policy.decode_reach_tokens) == (2, 1)


def test_dspark_reach_is_its_verify_window(build):
    sched, _ = build(
        options={"enabled": True, "num_reserved_decode_tokens": 8},
        speculative_config=DSPARK_K3,
    )
    # k + 1 verify slots, past which the k-token draft block writes nothing more.
    assert sched.pd_admission.decode_reach_tokens == 4
    assert sched.pd_admission.first_decode_tokens == 8


def test_moriio_producer_takes_no_admission(moriio_module, seq_factory):
    config = MockConfig(
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_transfer_config={"kv_connector": "moriio", "kv_role": "kv_producer"},
    )
    producer = moriio_module.MoRIIOConnectorScheduler(config)
    assert not producer.supports_pd_admission
    seq = seq_factory(list(range(8)))
    seq.kv_transfer_params = {"do_remote_prefill": True}
    assert producer.pd_receive_block_offset(seq, 2, 1) is None
    with pytest.raises(ValueError, match="Mooncake or MoRIIO consumer"):
        PdAdmissionController.from_config(
            MockConfig(kv_transfer_config={"pd_admission": {"enabled": True}}),
            producer,
            None,
            first_decode_tokens=2,
        )


def test_a_layout_without_pages_is_refused(build):
    with pytest.raises(ValueError, match="paged KV pool"):
        build(options={"enabled": True}, pool_entry_bytes={"state": 64})


def test_per_request_state_needs_a_consumer_that_receives_it_whole():
    connector = SimpleNamespace(supports_pd_admission=True)
    config = MockConfig(
        pool_entry_bytes={"kv": 1024, "state": 64},
        kv_transfer_config={"pd_admission": {"enabled": True}},
    )
    with pytest.raises(ValueError, match="receives the state whole"):
        PdAdmissionController.from_config(
            config, connector, None, first_decode_tokens=2
        )
    connector.receives_suffix_and_state = True
    policy = PdAdmissionController.from_config(
        config, connector, None, first_decode_tokens=2
    )
    assert policy.block_bytes == 1024


# --- The receive range --------------------------------------------------------


def test_receive_range_is_the_pages_past_the_local_hit(build, seq_factory):
    sched, request = build(
        options={"enabled": True, "max_pending_kv_bytes": 64 * 1024}, prefix=True
    )
    bm = sched.block_manager
    prompt = list(range(500, 516))
    # D still caches the first three blocks of this prompt from a previous turn.
    seed = seq_factory(prompt[:12] + [1, 2, 3, 4])
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    a = request(prompt=prompt)
    sched.add(a)
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv[a.id]
    # The worker skips the kept prefix and writes the rest of the prompt.
    assert recv.num_computed_blocks == 3
    assert recv.local_block_ids == list(a.block_table)
    # Only that page is charged; the state slot rides beside it.
    assert sched.pd_admission.pending_bytes == 1 * 1024
    assert a.state_slot >= 0
    connector = sched.kv_connector
    # Not a P/D load once the receive is queued, nor for a producer.
    assert connector.pd_receive_block_offset(a, 4, 3) is None
    a.kv_transfer_params["do_remote_prefill"] = True
    assert connector.pd_receive_block_offset(a, 4, 3) == 3
    assert connector.pd_receive_block_offset(a, 4, 9) == 4
    connector.is_producer = True
    assert connector.pd_receive_block_offset(a, 4, 3) is None


def test_hit_on_blocks_another_request_holds_charges_only_the_receive(
    build, seq_factory
):
    sched, request = build(
        options={"enabled": True, "num_reserved_decode_tokens": 4},
        prefix=True,
        num_blocks=12,
    )
    bm = sched.block_manager
    prompt = list(range(700, 716))
    holder = seq_factory(prompt)
    bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)
    free = bm.kv.num_free
    a = request(prompt=prompt)
    sched.add(a)
    batch, _ = sched.schedule()
    assert batch.connector_meta_output.reqs_to_recv[a.id].num_computed_blocks == 3
    # Three shared blocks cost nothing; the last prompt block is fresh.
    assert bm.kv.num_free == free - 1
    assert sched.pd_admission.pending_bytes == 1024


# --- Refusal and later admission ----------------------------------------------


def test_deferred_request_holds_nothing_on_d_and_is_admitted_as_kv_frees(build):
    sched, request = build(
        options={"enabled": True, "num_reserved_decode_tokens": 8}, num_blocks=16
    )
    bm = sched.block_manager
    a, b, c = request(), request(), request()
    sched.extend([a, b, c])
    batch, _ = sched.schedule()
    # 16 blocks: A and B take 4 each, and each needs 2 more to grow by 8. C
    # would leave 4 free, short of the 6 that A, B and C need.
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    free, slots = bm.kv.num_free, bm.state.num_free()
    assert (free, slots) == (8, 14)
    # C allocated nothing: no block, no state slot, no receive asked of P.
    assert not c.block_table and c.state_slot < 0
    assert c.kv_transfer_params["do_remote_prefill"]
    assert c.status == SequenceStatus.WAITING
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 1}
    sched._update_from_kv_xfer_finished(receive_done(a, b))
    batch, _ = sched.schedule()
    assert {a.id, b.id} <= set(batch.req_ids)
    # A's and B's first decodes each took the block their T0 starts; C, which
    # would leave 2 of the 6 they and it need to grow, still holds nothing.
    assert not c.block_table
    assert (bm.kv.num_free, bm.state.num_free()) == (free - 2, slots)
    # A finishes; its blocks return and C enters.
    assert sched.abort_request(a.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {c.id}
    assert c.state_slot >= 0
    assert sched.total_preemptions == 0


def test_pending_receives_count_in_the_reserve(build):
    sched, request = build(
        options={"enabled": True, "num_reserved_decode_tokens": 16}, num_blocks=16
    )
    a, b, c = request(), request(), request()
    sched.add(a)
    sched.schedule()
    # A is still receiving: it runs nothing, but it holds 4 blocks and will
    # grow by 16 tokens, 4 more.
    assert a.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert set(sched.pd_admission.pending) == {str(a.id)}
    sched.add(b)
    sched.schedule()
    # B takes 4 of the 12 left, leaving the 8 that A and B need.
    assert b.block_table
    sched.add(c)
    sched.schedule()
    # Nothing runs yet, so counting only the running set would admit C (it
    # leaves 4, its own growth). With A and B pending it needs 12.
    assert not sched.running
    assert not c.block_table
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 1}


def test_no_free_state_slot_keeps_the_request_on_p(build):
    sched, request = build(
        options={"enabled": True, "num_reserved_decode_tokens": 8},
        num_blocks=64,
        state_slots=2,
    )
    bm = sched.block_manager
    a, b, c = request(), request(), request()
    sched.extend([a, b, c])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    assert bm.state.num_free() == 0
    free = bm.kv.num_free
    # KV has room, but no slot is free for C's state: it stays queued and its
    # KV and state stay on P. The allocator refused, not the reserve.
    assert not c.block_table and c.state_slot < 0
    assert c.kv_transfer_params["do_remote_prefill"]
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 0}
    sched._update_from_kv_xfer_finished(receive_done(a, b))
    batch, _ = sched.schedule()
    assert not c.block_table and bm.kv.num_free == free - 2  # A and B's T0 block
    assert sched.abort_request(b.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {c.id}
    assert c.state_slot >= 0


# --- Reserve accounting with the DSpark verify window -------------------------


def standalone(*, reserve_tokens, first_decode_tokens, decode_reach_tokens):
    block_manager = SimpleNamespace(
        num_pool_blocks=lambda tokens: (tokens + BLOCK - 1) // BLOCK,
        draft_lookahead_blocks=lambda tokens: 0,
        kv=SimpleNamespace(lookup=lambda h: -1, num_free=0),
    )
    return PdAdmissionController(
        None,
        1024,
        None,
        block_manager,
        reserve_tokens=reserve_tokens,
        first_decode_tokens=first_decode_tokens,
        decode_reach_tokens=decode_reach_tokens,
    )


class Running(SimpleNamespace):
    num_completion_tokens = 0

    def __len__(self):
        return self.num_tokens


@pytest.mark.parametrize(
    "left, expected_blocks",
    [
        # Far from its limit: the reserve's rolling window, 64 tokens, which
        # already covers each step's reach -> blocks for 72 tokens, 16 more.
        (1000, 16),
        # 5 tokens left: those and the 4 its last verify window writes past
        # them, 9 tokens -> blocks for 17 tokens, 3 past the 2 it holds.
        (5, 3),
        # 1 token left: no less than a first decode, 8 tokens.
        (1, 2),
        # Done: still a first decode's room until it is retired.
        (0, 2),
    ],
)
def test_reserve_is_what_is_left_plus_the_last_step_reach(left, expected_blocks):
    policy = standalone(reserve_tokens=64, first_decode_tokens=8, decode_reach_tokens=4)
    seq = Running(id=1, num_tokens=8, block_table=[1, 2], max_tokens=left)
    assert policy._growth_blocks(seq, len(seq.block_table)) == expected_blocks


@pytest.mark.parametrize(
    "num_blocks, b_admitted",
    [
        # A and B each hold 2 blocks and reserve 2 more: 8 blocks fit both.
        (8, True),
        (7, False),
    ],
)
def test_dspark_first_decode_fits_the_reserve(build, num_blocks, b_admitted):
    sched, request = build(
        options={"enabled": True, "num_reserved_decode_tokens": 8},
        num_blocks=num_blocks,
        speculative_config=DSPARK_K3,
    )
    bm = sched.block_manager
    a, b = request(8, 64), request(8, 64)
    sched.extend([a, b])
    sched.schedule()
    # The receive targets are the prompt's pages; the draft's lookahead block
    # waits for the first decode, which the reserve covers.
    assert len(a.block_table) == 2
    assert bool(b.block_table) is b_admitted
    sched._update_from_kv_xfer_finished(receive_done(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids and bm.draft_writes_allocated(a)
    if b_admitted:
        sched._update_from_kv_xfer_finished(receive_done(b))
        batch, _ = sched.schedule()
        assert b.id in batch.req_ids and bm.draft_writes_allocated(b)
    assert sched.total_preemptions == 0


# --- Agentic growth -----------------------------------------------------------


def agentic(request, n, *, prompt=16, output=24):
    """Hand-offs whose KV fits D at admission but not once they decode."""
    return [request(prompt, output) for _ in range(n)]


def test_growth_preempts_without_admission_and_not_with_it(build):
    # 40 blocks. Each hand-off takes 4 for its 16-token prompt and grows to
    # 41 tokens (T0 and 23 more, then the last step's reach): 11 blocks.
    sched_old, request_old = build(options={"enabled": False})
    assert sched_old.pd_admission is None
    run(sched_old, agentic(request_old, 12))
    # Admitting by free blocks alone fills D with prompts, then the running
    # set grows into a pool it does not have, and D re-prefills locally.
    assert sched_old.total_preemptions > 0

    # A reserve of at least the output length is exact: every admitted
    # request keeps room for all it may still write.
    sched_new, request_new = build(
        options={"enabled": True, "num_reserved_decode_tokens": 24}
    )
    _, peak = run(sched_new, agentic(request_new, 12))
    assert sched_new.total_preemptions == 0
    assert sched_new.pd_admission.deferred["free_kv"] > 0
    assert peak >= 3  # 40 // 11 requests' final length run side by side


def test_outputs_past_the_reserve_fall_back_to_preemption_and_finish(build):
    # The reserve covers 8 tokens, the outputs run to 24: admission keeps
    # fewer blocks free than the running set grows by. D then preempts as
    # without admission; every request still finishes and nothing deadlocks.
    sched_old, request_old = build(options={"enabled": False})
    run(sched_old, agentic(request_old, 12))
    sched, request = build(options={"enabled": True, "num_reserved_decode_tokens": 8})
    run(sched, agentic(request, 12))
    assert 0 < sched.total_preemptions <= sched_old.total_preemptions
    assert not sched.pd_admission.pending
