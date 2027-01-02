# SPDX-License-Identifier: MIT
"""Admission bounds must protect KV ownership without stopping decode progress."""

from types import SimpleNamespace

import numpy as np
import pytest
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig
from test_mixed_budget_consistency import _decode

from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.kv_transfer.disaggregation.chunked_prefill import PrefillHandoff
from atom.kv_transfer.disaggregation.pd_admission import (
    DecodeGrowthReserve,
    PdAdmissionController,
    ReceivePlan,
    receives_remote_prefill,
)
from atom.kv_transfer.disaggregation.pd_producer import (
    pd_roles,
)
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus


@pytest.fixture
def mooncake_module(monkeypatch):
    with stubbed_aiter():
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector
    monkeypatch.setattr(mooncake_connector, "get_open_port", lambda: 30000)
    monkeypatch.setattr(mooncake_connector, "get_ip", lambda: "127.0.0.1")
    return mooncake_connector


@pytest.fixture(scope="module")
def moriio_module():
    # Its import chain reaches triton: load it against the stand-ins.
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture
def build(monkeypatch, mooncake_module, moriio_module, seq_factory):
    monkeypatch.setattr(moriio_module, "get_open_port", lambda: 30000)
    monkeypatch.setattr(moriio_module, "get_ip", lambda: "127.0.0.1")

    def make(
        *,
        options=None,
        prefix=False,
        connector_wrapper=None,
        chunked=False,
        role="kv_consumer",
        backend="mooncake",
        prefill_token_graphs=False,
        **overrides,
    ):
        config = MockConfig(
            num_kvcache_blocks=64,
            pool_entry_bytes={"kv": 1024},
            pool_entries_per_req={"kv": 0},
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                data_parallel_rank=0,
            ),
            enable_prefix_caching=prefix,
            kv_transfer_config={
                "kv_connector": backend,
                "kv_role": role,
                "enable_chunked_transfer": chunked,
                # By default, exactly one 8-token request (2 blocks) fits.
                "pd_admission": (
                    options
                    if options is not None
                    else {"enabled": True, "max_pending_kv_bytes": 2048}
                ),
            },
        )
        for k, v in overrides.items():
            setattr(config, k, v)
        # The one scheduler of both MoRIIO backends, in read and write mode.
        connector = {
            "mooncake": mooncake_module.MooncakeConnectorScheduler,
            "moriio": moriio_module.MoRIIOConnectorScheduler,
        }[backend](config)
        if connector_wrapper:
            connector = connector_wrapper(connector)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *args: connector
        )
        scheduler = Scheduler(config, prefill_token_graphs=prefill_token_graphs)

        def request(tokens=8, *, chunked_transfer=chunked):
            seq = seq_factory(list(range(tokens)))
            seq.kv_transfer_params = {
                "do_remote_prefill": True,
                "transfer_id": f"p-{seq.id}",
                "remote_block_ids": list(range((tokens + 3) // 4)),
                "block_size": 4,
                "dcp_size": 1,
                "remote_host": "127.0.0.1",
                "remote_port": 30000,
                "remote_handshake_port": 30000,
                "tp_size": 1,
                "remote_pp_size": 4,
                "first_token_id": 42,
            }
            if chunked_transfer:
                seq.kv_transfer_params["chunked_transfer"] = True
                # D reserves before P computes: source IDs and T0 do not exist.
                del seq.kv_transfer_params["remote_block_ids"]
                del seq.kv_transfer_params["first_token_id"]
            return seq

        return scheduler, request

    return make


def receive_success(seq, *, as_str=False):
    """A terminal worker report; chunked handoff follows the real wire contract."""
    return KVConnectorOutput(
        finished_recving={str(seq.id) if as_str else seq.id},
        received_handoffs=(
            {seq.id: PrefillHandoff(seq.id, 42)}
            if seq.kv_transfer_params.get("chunked_transfer")
            else {}
        ),
    )


class SizedSeq(SimpleNamespace):
    """A request of `num_tokens` tokens, by default one per block it holds."""

    max_tokens = 64
    num_completion_tokens = 0
    num_tokens = None
    is_first_decode = False

    def __len__(self):
        return len(self.block_table) if self.num_tokens is None else self.num_tokens

    @property
    def num_prompt_tokens(self):
        return len(self) - self.num_completion_tokens


def standalone(max_bytes):
    """A controller over a one-token-per-block pool and a full-transfer connector."""
    connector = SimpleNamespace(pd_receive_block_offset=lambda seq, n, cached: 0)
    block_manager = SimpleNamespace(num_pool_blocks=lambda tokens: tokens)
    return PdAdmissionController(max_bytes, 1024, connector, block_manager)


def try_admit(policy, seq, *, leaves_decode_room=True):
    # No local hit: every block of the request is new.
    probe = SimpleNamespace(
        num_cached_blocks=0, block_hashes=[], num_new_blocks=len(seq)
    )
    admitted, plan = policy.check(seq, probe, leaves_decode_room=leaves_decode_room)
    if admitted:
        policy.commit(seq, plan)
    return admitted


@pytest.mark.parametrize("chunked", [False, True])
def test_ready_credit_held_until_first_batch(build, chunked):
    sched, request = build(chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id}
    assert a.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not b.block_table
    assert len(sched.pd_admission.pending) == 1
    assert sched.pd_admission.pending_bytes == 2048

    sched._update_from_kv_xfer_finished(receive_success(a, as_str=True))
    assert len(sched.pd_admission.pending) == 1
    assert sched.pd_admission.pending[str(a.id)].ready
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert not b.block_table  # A held its credit during this admission pass.
    assert not sched.pd_admission.pending
    assert a.block_table  # Credit release never frees a running request's KV.
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}
    assert a.id in batch.req_ids  # Decode progresses while B receives.


@pytest.mark.parametrize("chunked", [False, True])
def test_bytes_limit_and_isolated_large_request(build, chunked):
    sched, request = build(
        chunked=chunked,
        options={"enabled": True, "max_pending_kv_bytes": 3072},
    )
    a, b = request(), request(16)
    sched.extend([a, b])
    sched.schedule()
    assert a.block_table and not b.block_table
    sched.schedule()
    assert not b.block_table
    # B waited two passes; it is one deferred request, not two attempts.
    assert sched.pd_admission.deferred == {"bytes": 1, "free_kv": 0}
    sched._update_from_kv_xfer_finished(receive_success(a))
    sched.schedule()
    sched.schedule()
    # Alone, B is admitted past the 3072-byte limit.
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched.pd_admission.pending_bytes == 4096
    assert sched.pd_admission.deferred == {"bytes": 1, "free_kv": 0}


@pytest.mark.parametrize("fraction", [None, 0.25])
def test_fraction_uses_physical_pool_bytes(build, fraction):
    options = {"enabled": True}
    if fraction is not None:
        options["max_pending_kv_fraction"] = fraction
    sched, _ = build(options=options)
    # 64 blocks of 1024 bytes; the default fraction is 0.15.
    assert sched.pd_admission.max_bytes == int(64 * 1024 * (fraction or 0.15))
    # The decode reserve is kept all the same, at a first decode.
    assert sched.decode_reserve.tokens == sched.decode_reserve.first_decode_tokens == 2


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_keeps_room_for_running_requests(build, chunked):
    sched, request = build(
        chunked=chunked,
        num_kvcache_blocks=10,
        options={"enabled": True, "num_reserved_decode_tokens": 8},
    )
    # Setting one limit drops the default byte budget.
    assert sched.pd_admission.max_bytes is None
    assert sched.decode_reserve.tokens == 8
    a, b, c = request(), request(), request()
    sched.extend([a, b, c])
    batch, _ = sched.schedule()
    # Each 8-token request needs two more blocks to grow by 8 tokens. After B,
    # 6 blocks stay free; C would leave 4, short of the 6 that A, B and C need.
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    assert not c.block_table
    sched.schedule()
    assert not c.block_table
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 1}
    sched._update_from_kv_xfer_finished(receive_success(a))
    sched._update_from_kv_xfer_finished(receive_success(b))
    batch, _ = sched.schedule()
    assert {a.id, b.id} <= set(batch.req_ids)
    assert not c.block_table  # A and B held credits during this pass.
    # Past their first batch A and B hold no credit, but they still decode.
    assert not sched.pd_admission.pending
    sched.schedule()
    assert not c.block_table
    # Falling below the reserve only defers admission; decode still fits.
    assert sched.total_preemptions == 0
    for seq in (a, b):
        assert sched.abort_request(seq.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)
    sched.schedule()
    assert c.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert set(sched.pd_admission.pending) == {str(c.id)}


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_holds_while_admitted_requests_decode(build, chunked):
    sched, request = build(
        chunked=chunked,
        num_kvcache_blocks=10,
        options={"enabled": True, "num_reserved_decode_tokens": 12},
    )
    a = request(16)
    sched.add(a)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert not sched.pd_admission.pending
    # Nothing is pending, but A still decodes: B would leave at most 4 free
    # blocks, short of the 6 that A and B need to grow by 12 tokens each.
    b = request()
    sched.add(b)
    sched.schedule()
    assert not b.block_table
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 1}
    assert sched.abort_request(a.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)
    sched.schedule()
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_decode_reserve_admits_below_it_only_on_an_idle_decoder(build):
    """A cancelled receive will not decode, so nothing is kept for it, but the
    rank is not idle until it drains and gives its blocks back."""
    sched, request = build(options={"enabled": False}, num_kvcache_blocks=4)
    cancelled, b = request(), request()
    sched.add(cancelled)
    sched.schedule()
    assert sched.abort_request(cancelled.id)
    assert sched.decode_reserve.held_need(sched.running) == 0
    # B's 2 blocks are free, not a third for its first decode.
    sched.add(b)
    sched.schedule()
    assert b.status == SequenceStatus.WAITING and not b.block_table
    assert sched.abort_request(b.id)
    sched._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_recving={str(cancelled.id)})
    )
    # Nothing held: waiting would free nothing, so even the whole pool may go.
    whole = request(16)
    assert not sched.decode_reserve.leaves_room(
        whole, sched._probe_hbm_prefix(whole), 0
    )
    sched.add(whole)
    sched.schedule()
    assert whole.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reclaims_cached_blocks_before_preempting(build, seq_factory, chunked):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        num_kvcache_blocks=6,
        options={"enabled": True, "num_reserved_decode_tokens": 8},
    )
    bm = sched.block_manager
    a = request()
    sched.add(a)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(a))
    # The rest of the pool holds reusable cached content, none of it vacant.
    seed = seq_factory(list(range(100, 116)))
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    assert bm.kv.num_free == bm.kv.num_reusable_free == 4
    b = request()
    sched.add(b)
    batch, _ = sched.schedule()
    # A's first decode needs a third block and reclaims a cached one instead of
    # preempting; B still waits below A's and its own growth room.
    assert a.id in batch.req_ids
    assert len(a.block_table) == 3
    assert bm.kv.num_free == bm.kv.num_reusable_free == 3
    assert sched.total_preemptions == 0
    assert not b.block_table


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_counts_each_held_row_once(build, chunked):
    """Running rows and receives in flight; the same once a receive landed and
    once its hand-off appended the tokens its first decode verifies."""
    sched, request = build(
        chunked=chunked,
        options={"enabled": False},
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, use_dspark=lambda: True
        ),
    )
    a, b = request(), request()
    sched.extend([a, b])

    def held_need():
        return sched.decode_reserve.held_need(sched.running)

    assert held_need() == 0
    sched.schedule()
    # Each holds the 2 blocks of its prompt and grows by 8 tokens.
    assert held_need() == 4
    sched._update_from_kv_xfer_finished(receive_success(a))
    assert held_need() == 4
    assert sched._resolve_waiting_remote_kv(a, sched.waiting)
    sched._schedule_first_decode_after_remote_kv(a)
    assert len(a) == 12 and a in sched.running
    assert held_need() == 4


def test_decode_reserve_starts_from_the_blocks_a_request_holds():
    pool = SimpleNamespace(
        num_pool_blocks=lambda tokens: tokens, num_pool_blocks_many=np.asarray
    )
    reserve = DecodeGrowthReserve(pool, tokens=4, first_decode_tokens=0)
    # A draft round already took two blocks past AHEAD's 4 tokens. LAGGING's
    # third token starts a block its next decode has yet to take. SPENT holds
    # more than its last token needs. NEARLY_DONE may emit one more token.
    ahead = SizedSeq(id=1, block_table=[1, 2, 3, 4, 5, 6], num_tokens=4)
    lagging = SizedSeq(id=2, block_table=[7, 8], num_tokens=3)
    spent = SizedSeq(id=3, block_table=[9, 10, 11], num_tokens=1, max_tokens=1)
    nearly_done = SizedSeq(
        id=4, block_table=[12] * 10, max_tokens=10, num_completion_tokens=9
    )
    rows = [ahead, lagging, spent, nearly_done]
    assert [reserve.need(s, len(s.block_table)) for s in rows] == [2, 5, 0, 1]
    assert reserve.held_need(rows) == 2 + 5 + 0 + 1


@pytest.mark.parametrize("interleave", [1, 16])
@pytest.mark.parametrize("dcp_rank", [0, 3, 7])
def test_decode_reserve_sizes_a_dcp_ranks_shard(dcp_rank, interleave):
    """DCP8, 4-token blocks: a rank holds, and grows by, its own shard."""
    bm = BlockManager(
        MockConfig(
            num_kvcache_blocks=64, kv_cache_block_size=4, decode_context_parallel_size=8
        )
    )
    bm.dcp_rank, bm.cp_kv_cache_interleave_size = dcp_rank, interleave

    def shard_blocks(n):
        local = sum(i // interleave % 8 == dcp_rank for i in range(n))
        return (local + 3) // 4

    lengths = [1, 7, 8, 9, 100, 127, 128, 129, 1000, 4097]
    blocks = [shard_blocks(n) for n in lengths]
    assert [bm.num_pool_blocks(n) for n in lengths] == blocks
    assert bm.num_pool_blocks_many(np.array(lengths)).tolist() == blocks
    rows = [SizedSeq(num_tokens=n, block_table=[0] * shard_blocks(n)) for n in lengths]
    reserve = DecodeGrowthReserve(bm, tokens=40, first_decode_tokens=8)
    assert reserve.held_need(rows) == sum(
        shard_blocks(n + 40) - shard_blocks(n) for n in lengths
    )


@pytest.mark.parametrize(
    "b_tokens, b_max_tokens, num_kvcache_blocks, b_admitted",
    [
        (8, 64, 8, True),
        (8, 64, 7, False),
        # One token left, fewer than a first decode takes.
        (6, 1, 8, True),
        (6, 1, 7, False),
        # The first decode's reach ends a block past what it allocates.
        (9, 1, 9, True),
        (9, 1, 8, False),
    ],
)
@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_counts_the_draft_lookahead_once(
    build, chunked, b_tokens, b_max_tokens, num_kvcache_blocks, b_admitted
):
    sched, request = build(
        chunked=chunked,
        num_kvcache_blocks=num_kvcache_blocks,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, use_dspark=lambda: True
        ),
        options={"enabled": True, "num_reserved_decode_tokens": 8},
    )
    bm = sched.block_manager
    assert bm.draft_lookahead_blocks(8) == 1
    assert sched.decode_reserve.first_decode_tokens == 8
    a, b = request(), request(b_tokens)
    b.max_tokens = b_max_tokens
    sched.extend([a, b])
    sched.schedule()
    # A receives its two prompt blocks; its lookahead block waits for its
    # first decode. A first decode takes 8 tokens past the prompt (T0, 3
    # verify slots, then `append_blocks_needed`'s 4-token reach), so A and B each
    # reserve two more blocks however little B has left: B is admitted with
    # none to spare in the larger pool and deferred in the smaller. Charging
    # B's lookahead now, or reserving it on top of the growth, defers the 8-
    # and 6-token B in the larger pool. Flooring B's growth at its lookahead,
    # or not at all, admits B with one token left in the smaller pool; so
    # does flooring it at the 7 tokens the decode allocates, for the 9-token B.
    assert len(a.block_table) == 2
    assert bool(b.block_table) is b_admitted
    assert sched.pd_admission.deferred["free_kv"] == (0 if b_admitted else 1)
    sched._update_from_kv_xfer_finished(receive_success(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    assert len(a.block_table) == 4
    assert bm.draft_writes_allocated(a)
    if b_admitted:
        sched._update_from_kv_xfer_finished(receive_success(b))
        batch, _ = sched.schedule()
        assert b.id in batch.req_ids
        assert bm.draft_writes_allocated(b)
    # Each first decode fits in what the reserve kept for it.
    assert sched.total_preemptions == 0


@pytest.mark.parametrize(
    "speculative_config, first_decode_tokens",
    [
        # T0 and 3 verify slots, then a 4-token reach for either drafter.
        (SimpleNamespace(num_speculative_tokens=3, use_dspark=lambda: True), 8),
        (SimpleNamespace(num_speculative_tokens=3, use_dspark=lambda: False), 8),
        # T0, then a 1-token reach.
        (None, 2),
    ],
    ids=["dspark", "serial_mtp", "no_spec"],
)
def test_decode_reserve_below_a_first_decode_rejected(
    build, speculative_config, first_decode_tokens
):
    def reserve(tokens):
        return build(
            speculative_config=speculative_config,
            options={"enabled": True, "num_reserved_decode_tokens": tokens},
        )

    with pytest.raises(ValueError, match="first decode"):
        reserve(first_decode_tokens - 1)
    sched, _ = reserve(first_decode_tokens)
    assert sched.decode_reserve.first_decode_tokens == first_decode_tokens
    assert sched.decode_reserve.tokens == first_decode_tokens


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_counts_claimed_prefix_hits(build, seq_factory, chunked):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        num_kvcache_blocks=10,
        options={"enabled": True, "num_reserved_decode_tokens": 12},
    )
    bm = sched.block_manager
    seed = seq_factory(list(range(16)))
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    a, b = request(), request(16)
    sched.add(a)
    sched.schedule()
    assert set(sched.pd_admission.pending) == {str(a.id)}
    free = bm.kv.num_free
    assert free == 8
    sched.add(b)
    sched.schedule()
    # B receives one block, but its hit also takes two cached-but-free blocks
    # (the third is A's): 8 - 3 leaves 5, short of the 6 that A and B need to
    # grow by 12 tokens each.
    assert not b.block_table
    assert bm.kv.num_free == free
    assert sched.pd_admission.deferred == {"bytes": 0, "free_kv": 1}
    sched._update_from_kv_xfer_finished(receive_success(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids
    # A decodes past its first batch; B still waits for room.
    sched.schedule()
    assert not b.block_table
    assert sched.abort_request(a.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)
    batch, _ = sched.schedule()
    # With A gone, B enters with the same three-block hit.
    assert batch.connector_meta_output.reqs_to_recv[b.id].num_computed_blocks == 3
    assert set(sched.pd_admission.pending) == {str(b.id)}


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_skips_hits_on_blocks_another_request_holds(
    build, seq_factory, chunked
):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        num_kvcache_blocks=10,
        options={"enabled": True, "num_reserved_decode_tokens": 4},
    )
    bm = sched.block_manager
    # A running request holds the four prompt blocks the next one hits.
    holder = seq_factory(list(range(16)))
    bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)
    a, b = request(4), request(16)
    sched.extend([a, b])
    batch, _ = sched.schedule()
    # After A, 5 blocks are free. B's three-block hit is held by `holder`, so
    # B takes one block and leaves 4, above the 2 that A and B need to grow by
    # 4 tokens each; counting its four blocks would leave 1.
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    assert batch.connector_meta_output.reqs_to_recv[b.id].num_computed_blocks == 3
    assert bm.kv.num_free == 4


def test_probe_reports_free_pool_demand_without_prefix_caching(build, seq_factory):
    from atom.model_engine.block_manager import AdmissionProbe

    sched, _ = build()
    probe = AdmissionProbe()
    seq = seq_factory(list(range(8)))
    assert sched.block_manager.can_allocate(seq, record=False, probe=probe) == 0
    assert probe.num_new_blocks == 2


@pytest.mark.parametrize("geometry_matches", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_prefix_hits_charge_only_receive_targets(
    build, seq_factory, geometry_matches, chunked
):
    sched, request = build(chunked=chunked, prefix=True)
    seed = seq_factory(list(range(8)))
    bm = sched.block_manager
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    a, b = request(), request()
    if not geometry_matches:
        # An incompatible source layout falls back to a full transfer.
        for seq in (a, b):
            seq.kv_transfer_params["block_size"] = 8
    sched.extend([a, b])
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv
    # Each request charges only what it receives: the block past the shared
    # prefix, or both blocks when nothing can be skipped.
    assert set(recv) == ({a.id, b.id} if geometry_matches else {a.id})
    assert sched.pd_admission.pending_bytes == 2048
    assert all(m.num_computed_blocks == int(geometry_matches) for m in recv.values())


@pytest.mark.parametrize("chunked", [False, True])
def test_full_transfers_over_one_hit_never_share_a_receive_target(
    build, seq_factory, chunked
):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        options={"enabled": True, "max_pending_kv_bytes": 3072},
    )
    seed = seq_factory(list(range(8)))
    bm = sched.block_manager
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    a, b = request(), request()
    for seq in (a, b):
        # No usable page geometry: a full transfer, hit block included.
        seq.kv_transfer_params["block_size"] = 8
    sched.extend([a, b])
    batch, _ = sched.schedule()
    # A full transfer writes the hit block, so admission lowers A's hit to
    # nothing (`Scheduler._lower_hbm_hit_for_receive`): A takes a private
    # block for it and its two blocks are charged. B would write two more:
    # past the three-block W, so it waits.
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id}
    assert all(bm.kv.block(block).hash == -1 for block in a.block_table)
    assert a.num_cached_tokens == 0
    assert sched.pd_admission.pending_bytes == 2048


def _live_hit_and_full_receive(build, seq_factory, chunked):
    """Five free pages, and a four-page full transfer whose first three pages
    hit the prefix of a request still holding them."""
    sched, request = build(
        chunked=chunked,
        prefix=True,
        options={"enabled": True, "num_reserved_decode_tokens": 4},
        num_kvcache_blocks=8,
    )
    bm = sched.block_manager
    holder = seq_factory(list(range(12)))
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)
    assert bm.pool_occupancy()["free"] == 5
    seq = request(16)
    # Another page size on the producer: no usable geometry, a full transfer.
    seq.kv_transfer_params["block_size"] = 8
    probe = sched._probe_hbm_prefix(seq)
    assert (probe.num_cached_blocks, probe.num_new_blocks) == (3, 1)
    return sched, holder, seq, probe


@pytest.mark.parametrize("chunked", [False, True])
def test_a_full_transfer_over_a_live_hit_is_charged_its_private_copies(
    build, seq_factory, chunked
):
    from copy import copy

    sched, holder, seq, probe = _live_hit_and_full_receive(build, seq_factory, chunked)
    unlowered = copy(probe)
    held = sched.decode_reserve.held_need([holder])
    # Charged as one new page, the receive would pass the growth reserve and
    # then take four (its three live hit pages are made private), leaving one.
    assert sched.decode_reserve.leaves_room(seq, unlowered, held)
    # Lowered to the prefix it keeps, it is charged all four, and waits.
    assert sched._lower_hbm_hit_for_receive(seq, probe)
    assert (probe.num_cached_blocks, probe.num_new_blocks) == (0, 4)
    assert not sched.decode_reserve.leaves_room(seq, probe, held)


@pytest.mark.parametrize("chunked", [False, True])
def test_admission_holds_a_full_transfer_whose_private_copies_break_the_reserve(
    build, seq_factory, chunked
):
    """The same request through `schedule`: the holder is an admitted receive
    whose growth the reserve covers. Charged one page, the request would be
    admitted and leave one free page for two pages of growth."""
    sched, holder, seq, _ = _live_hit_and_full_receive(build, seq_factory, chunked)
    holder.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched._count_inflight_load(holder)
    sched.decode_reserve.note_receive(holder)
    sched.pd_admission.commit(holder, ReceivePlan(3, 3))
    sched.add(seq)
    result = sched.schedule()
    recv = (result[0].connector_meta_output.reqs_to_recv or {}) if result else {}
    assert seq.id not in recv
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert sched.block_manager.pool_occupancy()["free"] == 5


@pytest.mark.parametrize("chunked", [False, True])
def test_a_full_transfer_over_a_live_hit_waits_for_the_decode_reserve(
    build, seq_factory, chunked
):
    sched, _, seq, probe = _live_hit_and_full_receive(build, seq_factory, chunked)
    bm = sched.block_manager
    bm.reserved_decode_blocks = 2  # the unlowered demand, 1 + 2, fits in 5
    assert not sched._lower_hbm_hit_for_receive(seq, probe)  # 4 + 2 does not
    assert (probe.num_cached_blocks, probe.num_new_blocks) == (3, 1)
    bm.reserved_decode_blocks = 1
    assert sched._lower_hbm_hit_for_receive(seq, probe)
    assert (probe.num_cached_blocks, probe.num_new_blocks) == (0, 4)


def test_a_receives_lowered_hit_must_fit_beside_what_the_walk_took(build, seq_factory):
    """Five free blocks. The receive's hit lowered needs four, so it fits after
    a walk took one block for a request ahead of it, not after it took two."""
    sched, _, seq, probe = _live_hit_and_full_receive(build, seq_factory, False)
    bm = sched.block_manager
    with bm.admission_walk():
        bm.take_for_walk(seq_factory(list(range(100, 108))))  # two blocks
        assert not sched._lower_hbm_hit_for_receive(seq, probe)
        assert (probe.num_cached_blocks, probe.num_new_blocks) == (3, 1)
    with bm.admission_walk():
        bm.take_for_walk(seq_factory(list(range(100, 104))))  # one block
        assert sched._lower_hbm_hit_for_receive(seq, probe)
        assert (probe.num_cached_blocks, probe.num_new_blocks) == (0, 4)


@pytest.mark.parametrize("chunked", [False, True])
def test_cancel_keeps_credit_until_safe_terminal_and_ignores_duplicate(build, chunked):
    sched, request = build(chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    free_before = sched.block_manager.kv.num_free
    assert sched.abort_request(a.id)
    assert sched.pd_admission.pending[str(a.id)].cancelled
    sched.schedule()
    assert not b.block_table
    assert sched.block_manager.kv.num_free == free_before
    # The worker has already aggregated all producers/ranks and drained writes.
    sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={str(a.id)}))
    assert not sched.pd_admission.pending
    assert not a.block_table
    sched.schedule()
    assert b.block_table
    # A late success for A must not retire B's newly acquired credit.
    sched._update_from_kv_xfer_finished(receive_success(a, as_str=True))
    assert set(sched.pd_admission.pending) == {str(b.id)}


@pytest.mark.parametrize("chunked", [False, True])
def test_promoted_request_keeps_credit_until_batch_or_abort(build, chunked):
    sched, request = build(chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(a))
    # A is promoted to RUNNING, but its decode row does not fit this pass.
    sched.mtp_k = 4
    sched.use_spec = True
    sched.max_num_batched_tokens = 4
    batch, _ = sched.schedule()
    assert a.status == SequenceStatus.RUNNING
    assert not batch.req_ids
    # RUNNING alone does not return the credit; an abort before the batch does.
    assert set(sched.pd_admission.pending) == {str(a.id)}
    assert not b.block_table
    assert sched.abort_request(a.id)
    finished = sched.postprocess(
        [], ScheduledBatchOutput([], [], None, None, None), batch=batch
    )
    assert finished == [a]
    assert not a.block_table
    assert not sched.pd_admission.pending
    # B no longer waits behind A's credit.
    sched.mtp_k = 0
    sched.use_spec = False
    sched.max_num_batched_tokens = 64
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}
    assert set(sched.pd_admission.pending) == {str(b.id)}


@pytest.mark.parametrize("chunked", [False, True])
def test_disabled_preserves_admission(build, chunked):
    sched, request = build(options={"enabled": False}, chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    assert sched.pd_admission is None


@pytest.mark.parametrize("chunked", [False, True])
def test_speculative_first_decode_uses_existing_lookahead(build, chunked):
    sched, request = build(
        chunked=chunked,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, use_dspark=lambda: True
        ),
    )
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    assert len(a.block_table) == 2  # Only the prompt is a receive target.
    assert sched.pd_admission.pending_bytes == 2048
    sched._update_from_kv_xfer_finished(receive_success(a))
    batch, _ = sched.schedule()
    assert batch.req_ids == [a.id]
    assert batch.num_spec_step == 3
    assert sched.block_manager.draft_writes_allocated(a)
    assert not sched.pd_admission.pending
    assert not b.block_table


@pytest.mark.parametrize("chunked", [False, True])
def test_failed_receive_releases_credits_without_local_recompute(build, chunked):
    sched, request = build(chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={a.id}))
    assert sched.take_rejected() == [a]
    assert not a.block_table
    assert not sched.pd_admission.pending
    batch, _ = sched.schedule()
    assert a.id not in batch.req_ids
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}


@pytest.mark.parametrize("chunked", [False, True])
def test_multi_pd_ready_resume_releases_only_on_batch(build, monkeypatch, chunked):
    from test_multi_connector import FakeSchedSub

    from atom.kv_transfer.disaggregation.multi import multi_connector

    store = FakeSchedSub(is_offload=True, offload_methods=True, has_state_tier=False)
    # Complete the base P/D no-op face on the offload test double.
    store.admission_ready = lambda seq: True
    store.process_pd_completions = lambda output: output

    def wrap(pd):
        monkeypatch.setattr(
            multi_connector, "_build_subconnectors", lambda *args, **kwargs: [pd, store]
        )
        return multi_connector.MultiConnectorScheduler(SimpleNamespace())

    sched, request = build(connector_wrapper=wrap, chunked=chunked)
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.metas[0].reqs_to_recv) == {a.id}
    assert not b.block_table
    sched._update_from_kv_xfer_finished(receive_success(a))
    assert sched.pd_admission.pending[str(a.id)].ready
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids  # The existing Multi suffix-resume path runs.
    assert a.block_table
    assert not sched.pd_admission.pending


@pytest.mark.parametrize("chunked", [False, True])
def test_ready_preempted_before_first_forward_releases_credit(build, chunked):
    sched, request = build(num_kvcache_blocks=2, chunked=chunked)
    a = request()
    sched.add(a)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(a))
    # An idle decode admits below the reserve, so A took the whole pool. The
    # inherited decode capacity check needs another block for T0, so the ready
    # row is preempted.
    batch, _ = sched.schedule()
    assert not batch.req_ids
    assert not a.block_table
    assert sched.total_preemptions == 1
    assert not sched.pd_admission.pending


@pytest.mark.parametrize("first_chunked", [False, True])
def test_chunked_and_nonchunked_requests_share_one_budget(build, first_chunked):
    sched, request = build(chunked=True)
    a = request(chunked_transfer=first_chunked)
    b = request(chunked_transfer=not first_chunked)
    sched.extend([a, b])
    sched.schedule()
    assert a.block_table and not b.block_table
    sched._update_from_kv_xfer_finished(receive_success(a))
    sched.schedule()
    sched.schedule()
    assert set(sched.pd_admission.pending) == {str(b.id)}


@pytest.mark.parametrize("geometry_matches", [False, True])
def test_chunked_charge_matches_dispatched_targets_without_source_ids(
    build, seq_factory, monkeypatch, geometry_matches
):
    import ctypes

    import msgpack
    from test_pd_chunked_transfer import decode_worker, post_write_requests

    # The consumer flag is intentionally off: the router's per-request mode
    # controls the transfer, including on a D service receiving both modes.
    sched, request = build(prefix=True, pool_entry_bytes={"kv": 4})
    seed = seq_factory(list(range(8)))
    bm = sched.block_manager
    bm.allocate(seed, bm.can_allocate(seed))
    bm.hash_blocks(seed, seed.num_tokens)
    bm.deallocate(seed)
    a = request(chunked_transfer=True)
    if not geometry_matches:
        a.kv_transfer_params["block_size"] = 8
    sched.add(a)
    batch, _ = sched.schedule()
    buf = (ctypes.c_ubyte * (64 * 4))()
    worker = decode_worker(buf)
    worker.tp_size = 4
    worker.start_load_kv(batch.connector_meta_output)
    post_write_requests(worker, monkeypatch)
    assert worker._send_on_socket.call_count == 4  # P PP4, one D rank.
    offset = 1 if geometry_matches else 0
    for call in worker._send_on_socket.call_args_list:
        payload = msgpack.loads(call.args[1][1])
        assert payload["src_block_ids"] == []
        assert payload["num_computed_blocks"] == offset
        assert payload["dst_block_ids"] == list(a.block_table[offset:])
        assert sched.pd_admission.pending_bytes == len(payload["dst_block_ids"]) * 4


@pytest.mark.parametrize("outcome", ["success", "failed_stage", "bad_handoff"])
def test_chunked_pp4_tp4_credits_wait_for_terminal_handoff(build, monkeypatch, outcome):
    import ctypes

    from test_pd_chunked_transfer import decode_worker, post_write_requests

    from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator

    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    sched, request = build(chunked=True)
    a, b = request(12), request(12)
    sched.extend([a, b])
    batch, _ = sched.schedule()
    workers = []
    # Keep the CPU destination buffers alive through receive completion.
    buffers = [(ctypes.c_ubyte * (64 * 4))() for _ in range(4)]
    for rank, buf in enumerate(buffers):
        worker = decode_worker(buf)
        worker.tp_size, worker.tp_rank = 4, rank
        worker.start_load_kv(batch.connector_meta_output)
        post_write_requests(worker, monkeypatch)
        assert worker._pending_recv_expected[a.id] == 4
        workers.append(worker)
    aggregate = KVOutputAggregator(4)
    for stage in range(4):
        for rank, worker in enumerate(workers):
            handoff = {"first_token_id": 42, "draft_token_ids": [43]}
            last = stage == rank == 3
            if last and outcome == "bad_handoff":
                handoff = {"first_token_id": -1}
            worker._record_write_done(
                a.id,
                stage,
                0,
                worker._pending_recv_nonce[a.id],
                success=not (stage == rank == 0 and outcome == "failed_stage"),
                handoff=handoff,
            )
            sched._update_from_kv_xfer_finished(
                aggregate.aggregate([w.get_finished() for w in workers])
            )
            if not last:
                assert sched.pd_admission.pending_bytes == 3072
                assert not sched.pd_admission.pending[str(a.id)].ready
                assert "first_token_id" not in a.kv_transfer_params
                _, scheduled = sched.schedule()
                assert not scheduled and not b.block_table

    if outcome == "success":
        assert a.kv_transfer_params["first_token_id"] == 42
        assert a.kv_transfer_params["draft_token_ids"] == [43]
        assert sched.pd_admission.pending[str(a.id)].ready
        assert sched.pd_admission.pending_bytes == 3072
        _, scheduled = sched.schedule()
        assert list(scheduled) == [a.id]
        assert not sched.pd_admission.pending and a.block_table
    else:
        assert not sched.pd_admission.pending and not a.block_table
        assert sched.take_rejected() == [a]
        batch, scheduled = sched.schedule()
        assert not scheduled
        assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}


def test_multiconnector_uses_load_winner(build):
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )

    store = SimpleNamespace(
        is_offload=True,
        is_producer=False,
        # The `KVConnectorSchedulerBase` defaults every offload scheduler has.
        supports_pd_admission=False,
        pd_receive_block_offset=lambda *args: None,
        get_num_new_matched_tokens=lambda seq: (8, True),
        cancel_pending_load=lambda seq: None,
    )
    # Exercise the real first-hit selection without invoking an offload backend.
    sched, request = build()
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [sched.kv_connector, store]
    multi._load_winner = {}
    assert multi.supports_pd_admission
    a = request()
    multi.get_num_new_matched_tokens(a)
    assert multi.pd_receive_block_offset(a, 2, 0) == 0
    a.kv_transfer_params = {}
    multi.get_num_new_matched_tokens(a)
    assert multi.pd_receive_block_offset(a, 2, 0) is None
    multi._connectors.reverse()
    assert not multi.supports_pd_admission


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": "false"},
        # There is no pending-request count; the option is unknown.
        {"enabled": True, "max_pending_requests": 4},
        {"enabled": True, "max_pending_kv_bytes": -1},
        {"enabled": True, "max_pending_kv_bytes": True},
        {"enabled": True, "max_pending_kv_fraction": float("nan")},
        {"enabled": True, "max_pending_kv_fraction": 1.1},
        {"enabled": True, "max_pending_kv_fraction": 0.1, "max_pending_kv_bytes": 10},
        {"enabled": True, "max_pending_kv_fraction": None},
        # A limit is either set or omitted; null does not disable it.
        {
            "enabled": True,
            "max_pending_kv_fraction": None,
            "num_reserved_decode_tokens": 512,
        },
        {"enabled": True, "max_pending_kv_bytes": None},
        {"enabled": True, "extra_growth_blocks_per_request": 1},
        {"enabled": True, "num_reserved_decode_tokens": 0},
        {"enabled": True, "num_reserved_decode_tokens": -1},
        {"enabled": True, "num_reserved_decode_tokens": True},
        {"enabled": True, "num_reserved_decode_tokens": 1.5},
        # Replaced by num_reserved_decode_tokens.
        {"enabled": True, "min_free_kv_fraction": 0.1},
    ],
)
def test_invalid_config_rejected(build, options):
    with pytest.raises(ValueError):
        build(options=options)


@pytest.mark.parametrize(
    "override",
    [
        {"pool_entry_bytes": {}},
        {"pool_entry_bytes": {"kv": 1024, "state": 64}},
        {"pipeline_parallel_size": 2},
        {"decode_context_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        # Ulysses SP runs over the PCP group even with PCP=1.
        {"sequence_parallel_size": 2},
    ],
)
def test_unsupported_layout_rejected(build, override):
    with pytest.raises(ValueError):
        build(**override)


def test_a_state_class_is_admitted_beside_the_pages(build):
    """A per-request state class is one slot a request; only pages are credited."""
    scheduler, _ = build(
        pool_entry_bytes={"kv": 1024, "state": 64},
        pool_entries_per_req={"kv": 0, "state": 1},
    )
    assert scheduler.pd_admission.block_bytes == 1024


def test_a_state_receive_keeps_its_delta(build, seq_factory):
    """The state moves whole as a slot: blocks the decode holds are skipped."""
    scheduler, _ = build()
    seq = seq_factory(list(range(8)))
    seq.has_per_req_cache = True
    assert scheduler.kv_connector._receive_prefix(seq, 1, (4, 1)) == (1, 1)


def test_the_block_manager_asks_the_connector_whether_state_comes_whole(
    build, seq_factory
):
    """A Mooncake consumer supplies the state of a state model's receive only."""
    scheduler, _ = build()
    seq = seq_factory(list(range(8)), kv_transfer_params={"do_remote_prefill": True})
    assert not scheduler.block_manager.receives_state_whole(seq)
    seq.has_per_req_cache = True
    assert scheduler.block_manager.receives_state_whole(seq)
    seq.kv_transfer_params = {}
    assert not scheduler.block_manager.receives_state_whole(seq)


def test_physical_targets_are_deduplicated_and_release_is_idempotent():
    policy = PdAdmissionController(4096, 1024, connector=None, block_manager=None)
    a = SimpleNamespace(id=1, block_table=[1, 2])
    b = SimpleNamespace(id=2, block_table=[2, 3])
    policy.commit(a, ReceivePlan(0, 2))
    policy.commit(b, ReceivePlan(0, 2))
    assert policy.pending_bytes == 3072
    policy.release(a)
    policy.release(a)
    assert policy.pending_bytes == 2048
    # Same numeric ID on a different sequence cannot release an existing entry.
    policy.release(SimpleNamespace(id=2))
    assert policy.pending_bytes == 2048
    policy.release(b)
    assert policy.pending_bytes == 0


def test_a_request_over_both_limits_counts_under_both(build):
    sched, _ = build(
        options={
            "enabled": True,
            "max_pending_kv_bytes": 1024,
            "num_reserved_decode_tokens": 8,
        }
    )
    assert (sched.pd_admission.max_bytes, sched.decode_reserve.tokens) == (1024, 8)
    policy = standalone(1024)
    a = SizedSeq(id=1, block_table=[1])
    b = SizedSeq(id=2, block_table=[2])
    assert try_admit(policy, a)
    # B would exceed the byte budget and leave the held rows too little room.
    for _ in range(2):
        assert not try_admit(policy, b, leaves_decode_room=False)
    assert policy.deferred == {"bytes": 1, "free_kv": 1}


def test_rejected_deferred_request_leaves_no_marker():
    policy = standalone(1024)
    a = SizedSeq(id=1, block_table=[1])
    b = SizedSeq(id=2, block_table=[2])
    assert try_admit(policy, a)
    assert not try_admit(policy, b)
    # B is rejected from waiting without ever being admitted.
    policy.cancel(b)
    assert not policy._deferred_by


def admission_series(sched):
    """The admission series a scrape serves, through the engine's DP aggregation."""
    from queue import Queue

    from atom.metrics.exporter import _AtomMetricsCollector
    from atom.model_engine.engine_utility import EngineUtilityHandler
    from atom.model_engine.llm_engine import LLMEngine
    from atom.model_engine.recapture import EngineRecapture

    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    exporter = SimpleNamespace(stream_silence=lambda: 0.0, other_processes_gc=list)
    engine = SimpleNamespace(
        _recapture=EngineRecapture(),
        core_mgr=SimpleNamespace(
            latest_metrics={0: handler.collect_metrics()},
            get_dp_router_statistics=dict,
        ),
    )
    snapshot = LLMEngine.get_metrics_statistics(engine)
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in _AtomMetricsCollector(exporter)._collect((snapshot, 0, 0.0))
        for sample in family.samples
        if sample.name.startswith("atom:pd_admission_")
    }


def test_admission_state_is_exported_from_the_metrics_snapshot(build):
    sched, request = build()

    def exported():
        return admission_series(sched)

    # A plain `Scheduler` reports no role, which aggregation exports as "default".
    labels = (("dp_rank", "0"), ("engine_role", "default"))
    pending_bytes = ("atom:pd_admission_pending_kv_bytes", labels)
    deferred = "atom:pd_admission_deferred_total"
    # Cumulative: B deferred once by bytes, never by the free-KV reserve.
    counters = {
        (deferred, (*labels, ("reason", "bytes"))): 1,
        (deferred, (*labels, ("reason", "free_kv"))): 0,
    }

    def pending(**counts):
        states = {"receiving": 0, "ready": 0, "cancel_draining": 0} | counts
        return {
            ("atom:pd_admission_pending_requests", (*labels, ("state", s))): n
            for s, n in states.items()
        }

    a, b = request(), request()
    sched.extend([a, b])
    sched.schedule()
    sched.schedule()
    assert exported() == pending(receiving=1) | {pending_bytes: 2048, **counters}
    sched._update_from_kv_xfer_finished(receive_success(a, as_str=True))
    assert exported() == pending(ready=1) | {pending_bytes: 2048, **counters}
    # A's first forward returns its credit; B is admitted on the next pass.
    sched.schedule()
    assert exported() == pending() | {pending_bytes: 0, **counters}
    sched.schedule()
    assert sched.abort_request(b.id)
    # A cancelled receive keeps its credit while its writes drain.
    assert exported() == pending(cancel_draining=1) | {pending_bytes: 2048, **counters}
    sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={str(b.id)}))
    assert exported() == pending() | {pending_bytes: 0, **counters}


# --- The decode reserve, with and without the controller ----------------------

RESERVE_OWNERS = pytest.mark.parametrize(
    "options",
    [{"enabled": False}, {"enabled": True, "max_pending_kv_bytes": 1 << 20}],
    ids=["no_controller", "controller"],
)
RECEIVERS = pytest.mark.parametrize(
    "backend, chunked, options",
    [
        ("mooncake", chunked, options)
        for chunked in (False, True)
        for options in (
            {"enabled": False},
            {"enabled": True, "max_pending_kv_bytes": 1 << 20},
        )
    ]
    + [("moriio", False, {"enabled": False})],
    ids=[
        "mooncake",
        "mooncake-controller",
        "mooncake-chunked",
        "mooncake-chunked-controller",
        "moriio",
    ],
)
DSPARK3 = SimpleNamespace(num_speculative_tokens=3, use_dspark=lambda: True)


def free_kv_deferrals(sched):
    if sched.pd_admission is None:
        return sched.decode_reserve.deferred
    return sched.pd_admission.deferred["free_kv"]


def finish(sched, seq, batch):
    assert sched.abort_request(seq.id)
    sched.postprocess([], ScheduledBatchOutput([], [], None, None, None), batch=batch)


@RECEIVERS
@pytest.mark.parametrize(
    "spec, num_kvcache_blocks", [(None, 5), (DSPARK3, 7)], ids=["no_spec", "dspark"]
)
def test_a_receive_leaves_the_held_rows_their_first_decode(
    build, backend, chunked, options, spec, num_kvcache_blocks
):
    """Two 2-block prompts fit, but not with both first decodes: A's would
    preempt B, which then drops the KV it received and prefills again here.
    Speculating by 3, a first decode takes 8 tokens past the prompt (T0, 3
    verify slots, a 4-token reach), so one block a row would not be enough."""
    sched, request = build(
        backend=backend,
        options=options,
        chunked=chunked,
        num_kvcache_blocks=num_kvcache_blocks,
        speculative_config=spec,
    )
    a, b = request(), request()
    sched.extend([a, b])
    for _ in range(2):
        sched.schedule()
        assert a.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
        assert not b.block_table
    sched._update_from_kv_xfer_finished(receive_success(a))
    batch, _ = sched.schedule()
    assert a.id in batch.req_ids and not b.block_table

    # Once A leaves, B is received, not prefilled here, and counted once.
    finish(sched, a, batch)
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {b.id}
    sched._update_from_kv_xfer_finished(receive_success(b))
    batch, _ = sched.schedule()
    assert b.id in batch.req_ids
    assert sched.total_preemptions == 0
    assert free_kv_deferrals(sched) == 1

    # Nothing left behind: on an idle D a lone receive may take the whole pool.
    finish(sched, b, batch)
    assert sched.decode_reserve.held_need(sched.running) == 0
    whole = request(4 * num_kvcache_blocks - sched.draft_lookahead)
    sched.add(whole)
    sched.schedule()
    assert whole.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_a_deferred_moriio_receive_is_asked_again_and_received_once(build):
    """Until its blocks are allocated the connector holds nothing for a receive,
    so a pass can ask about it and leave it any number of times."""
    sched, request = build(
        backend="moriio", options={"enabled": False}, num_kvcache_blocks=5
    )
    connector = sched.kv_connector
    a, b = request(), request()
    sched.extend([a, b])
    received = []

    def tick():
        batch, _ = sched.schedule()
        received.extend(batch.connector_meta_output.reqs_to_recv.items())
        return batch

    for _ in range(3):
        assert b.id not in tick().req_ids
        assert b.status == SequenceStatus.WAITING and not b.block_table
        assert b.kv_transfer_params["do_remote_prefill"]
        assert connector.request_id_to_transfer_id == {a.id: f"p-{a.id}"}
        assert connector.transfer_id_to_request_id == {f"p-{a.id}": a.id}
    sched._update_from_kv_xfer_finished(receive_success(a))
    finish(sched, a, tick())
    assert b.id not in tick().req_ids  # received, not prefilled here
    assert [req_id for req_id, _ in received] == [a.id, b.id]
    assert received[-1][1].local_block_ids == list(b.block_table)
    assert connector.request_id_to_transfer_id == {b.id: f"p-{b.id}"}
    sched._update_from_kv_xfer_finished(receive_success(b))
    batch = tick()
    assert b.id in batch.req_ids and batch.total_seqs_num_prefill == 0
    assert len(received) == 2


@pytest.mark.parametrize("backend", ["mooncake", "moriio"])
def test_only_a_rank_that_receives_keeps_a_reserve(build, backend):
    off = {"enabled": False}
    decode, _ = build(backend=backend, options=off)
    assert decode.decode_reserve is not None
    prefill, _ = build(backend=backend, options=off, role="kv_producer")
    assert prefill.decode_reserve is None
    assert not admission_series(prefill)


class _GroupDelayer:
    """The other DP ranks have nothing to prefill: a group prefill tick happens
    only when this rank reports prefillable work."""

    is_local = False
    max_queue_ms = None
    ttft_max_ticks = 8
    rank_prefill_costs = ()

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, prefillable, **_):
        return PrefillDecision(allow=True, prefillable_ranks=int(prefillable))


@RECEIVERS
def test_a_deferred_receive_keeps_no_dp_rank_off_decode(
    build, seq_factory, backend, chunked, options
):
    """Admission stops at a deferred receive, so the prefill behind it is not
    this rank's work yet. Reported as such, it would start a group prefill tick
    that admits nothing and, with token graphs, skips A's decode, on every
    tick, while only that decode can free the receive's room."""
    sched, request = build(
        backend=backend,
        options=options,
        chunked=chunked,
        num_kvcache_blocks=6,
        prefill_token_graphs=True,
    )
    sched.set_prefill_delayer(_GroupDelayer())
    # A holds 3 blocks and may take a fourth. B's 2 and the local prefill's one
    # fit in the rest, but B's would leave neither it nor A room to grow.
    a, b = request(11), request()
    local = seq_factory(list(range(100, 104)))
    sched.add(a)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(a))
    sched.schedule()
    sched.extend([b, local])
    deferrals = 0
    for _ in range(3):
        limits = sched._unreserved_prefill_limits
        assert not sched._can_admit_head_prefill(limits)
        assert sched._probe_local_prefill_work(limits) == (False, 0, 0, False)
        assert sched._estimate_prefill_chunk_cost(limits) == 0
        assert free_kv_deferrals(sched) == deferrals  # a probe counts none
        batch, _ = sched.schedule()
        deferrals = 1
        assert free_kv_deferrals(sched) == deferrals
        assert a.id in batch.req_ids
        assert not b.block_table and not local.block_table
    assert sched.total_preemptions == 0


def _assert_the_probes_take_what_phase_2_admits(sched):
    """The local probe, the head probe and the DP cost estimate, then a tick;
    returns the prefills it admitted."""
    limits = sched._unreserved_prefill_limits
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    waiting = {seq.id for seq in sched.waiting if not seq.block_table}
    out = sched.schedule()
    admitted, rows = [], []
    if out is not None:
        batch, seqs = out
        for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens):
            if req_id in waiting:
                admitted.append(req_id)
                rows.append((seqs[req_id].num_cached_tokens, int(n)))
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)
    return admitted


@RESERVE_OWNERS
@pytest.mark.parametrize("receive_first, num_kvcache_blocks", [(True, 8), (False, 5)])
def test_a_prefill_admitted_ahead_of_a_receive_counts_toward_the_reserve(
    build, seq_factory, options, receive_first, num_kvcache_blocks
):
    """One pass over [receive A,] local prefill L, receive B, local prefill L2:
    L runs from mid-pass, so B must leave it room too. Counting all but one of
    the rows, B would be admitted, and L2 would fit behind it."""
    sched, request = build(options=options, num_kvcache_blocks=num_kvcache_blocks)
    a, b = request(), request()
    first, last = seq_factory(list(range(100, 108))), seq_factory(list(range(4)))
    sched.extend([a] * receive_first + [first, b, last])
    assert _assert_the_probes_take_what_phase_2_admits(sched) == [first.id]
    assert bool(a.block_table) is receive_first
    assert not b.block_table and not last.block_table


@pytest.mark.parametrize("num_kvcache_blocks, admitted", [(8, True), (7, False)])
def test_a_local_prefills_draft_lookahead_is_held_once(
    build, seq_factory, num_kvcache_blocks, admitted
):
    """Speculating by 3, an 8-token local prefill takes 3 blocks with its draft
    lookahead and may grow to 4, as may the receive behind it from its 2: both
    fit in 8 blocks with none to spare."""
    sched, request = build(
        options={"enabled": False},
        num_kvcache_blocks=num_kvcache_blocks,
        speculative_config=DSPARK3,
    )
    local, receive = seq_factory(list(range(100, 108))), request()
    sched.extend([local, receive])
    assert _assert_the_probes_take_what_phase_2_admits(sched) == [local.id]
    assert len(local.block_table) == 3
    assert len(receive.block_table) == (2 if admitted else 0)


@pytest.mark.parametrize("trial", range(100))
def test_the_probes_stop_at_the_receive_phase_2_defers(build, seq_factory, trial):
    """Receives and local prefills queued behind running rows and behind
    receives in flight, landed or cancelled, in a pool where the reserve binds:
    the probes take the prefill rows Phase 2 then admits."""
    import random

    rng = random.Random(trial)
    backend, options = rng.choice(
        [
            ("mooncake", {"enabled": False}),
            (
                "mooncake",
                {"enabled": True, "num_reserved_decode_tokens": rng.choice([8, 12])},
            ),
            ("moriio", {"enabled": False}),
        ]
    )
    sched, request = build(
        backend=backend,
        options=options,
        chunked=backend == "mooncake" and rng.random() < 0.5,
        num_kvcache_blocks=rng.randint(14, 30),
        speculative_config=rng.choice([None, DSPARK3]),
    )
    ahead = [request(rng.randint(1, 20)) for _ in range(rng.randint(0, 4))]
    sched.extend(ahead)
    for _ in range(2):
        for seq in ahead:
            if (
                seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                and rng.random() < 0.4
                and seq.id not in sched.finished_recving_kv_req_ids
            ):
                sched._update_from_kv_xfer_finished(receive_success(seq))
            elif seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS and (
                rng.random() < 0.2
            ):
                sched.abort_request(seq.id)
        if rng.random() < 0.5:
            sched.schedule()
    new = [
        (
            request(rng.randint(1, 20))
            if rng.random() < 0.6
            else seq_factory(list(range(rng.randint(1, 20))))
        )
        for _ in range(rng.randint(1, 6))
    ]
    sched.extend(new)
    _assert_the_probes_take_what_phase_2_admits(sched)


def test_reserve_deferrals_are_exported_without_the_controller(build):
    sched, request = build(options={"enabled": False}, num_kvcache_blocks=5)
    labels = (("dp_rank", "0"), ("engine_role", "default"), ("reason", "free_kv"))
    deferred = ("atom:pd_admission_deferred_total", labels)
    # Exported from 0, so a counter rate sees the first deferral.
    assert admission_series(sched) == {deferred: 0}
    sched.extend([request(), request()])
    sched.schedule()
    sched.schedule()
    assert admission_series(sched) == {deferred: 1}


# --- P/D receives bypass the prefill delayer ---------------------------------
# While the prefill delayer holds prefill, a P/D decode instance still admits
# remote KV receives and moves a landed receive to its first decode; a local
# prefill still waits for the delayer.


class HoldingDelayer:
    """A delayer that vetoes (or allows) prefill every tick."""

    is_local = False
    max_queue_ms = None
    ttft_max_ticks = 8
    rank_prefill_costs = ()

    def __init__(self, allow=False):
        self.allow = allow
        self.calls = 0

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        self.calls += 1
        return PrefillDecision(allow=self.allow, prefillable_ranks=0)


def _held_scheduler(build, monkeypatch, *, allow=False, role="kv_consumer"):
    sched, request = build(options={"enabled": False}, role=role)
    delayer = HoldingDelayer(allow=allow)
    sched.set_prefill_delayer(delayer)
    return sched, request, delayer


# A Mooncake decode on kv_both builds itself a consumer.
@pytest.mark.parametrize("role", ["kv_consumer", "kv_both"])
def test_held_delayer_still_admits_a_receive_and_its_first_decode(
    build, monkeypatch, role
):
    sched, request, delayer = _held_scheduler(build, monkeypatch, role=role)
    seq = request()
    sched.add(seq)
    batch, _ = sched.schedule()
    assert delayer.calls == 1
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert set(batch.connector_meta_output.reqs_to_recv) == {seq.id}

    sched._update_from_kv_xfer_finished(receive_success(seq))
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.RUNNING
    assert seq.id in batch.req_ids
    assert batch.total_seqs_num_prefill == 0  # a decode, not a prefill


def test_local_prefill_still_waits_for_the_delayer(build, monkeypatch, seq_factory):
    sched, request, delayer = _held_scheduler(build, monkeypatch)
    local = seq_factory(list(range(8)))  # no remote prefill: prefills here
    remote = request()
    sched.extend([local, remote])
    batch, _ = sched.schedule()
    assert local.status == SequenceStatus.WAITING and not local.block_table
    assert remote.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert batch.total_seqs_num_prefill == 0
    assert sched.waiting[0] is local  # it kept its place in line

    delayer.allow = True
    batch, _ = sched.schedule()
    assert local.id in batch.req_ids
    assert batch.total_seqs_num_prefill == 1


@pytest.mark.parametrize(
    "role, bypasses",
    [("kv_consumer", True), ("kv_both", True), ("kv_producer", False)],
)
def test_only_a_pd_decode_connector_admits_without_prefill(
    build, seq_factory, role, bypasses
):
    """The P/D transport, not the Scheduler, says which requests run no
    prefill forward (`runs_no_prefill`): a decode instance's receives
    (`kv_both` builds a consumer), never a prefill server's requests."""
    sched, request = build(role=role, options={"enabled": False})
    hook = sched.kv_connector.runs_no_prefill
    assert (hook is not None) is bypasses
    if bypasses:
        assert hook(request()) and not hook(seq_factory(list(range(8))))
    # The other hook, by the same role: a prefill server walks past a head it
    # cannot admit yet, and the Scheduler takes that walk.
    walk = sched.kv_connector.blocked_head_walk
    assert isinstance(walk, BlockedHeadWalk) is not bypasses
    assert sched.blocked_head_walk is walk


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_multi_pd_and_store_connector_passes_the_pd_hooks_on(
    build, monkeypatch, seq_factory, role
):
    """The P/D + Store multi connector this PR serves with hands the Scheduler
    its P/D sub's hooks: the producer's walk, the decode's receive rule."""
    from test_multi_connector import FakeSchedSub

    from atom.kv_transfer.disaggregation.multi import multi_connector

    store = FakeSchedSub(is_offload=True, offload_methods=True, has_state_tier=False)
    store.admission_ready = lambda seq: True
    store.process_pd_completions = lambda output: output
    subs = {}

    def wrap(pd):
        subs["pd"] = pd
        monkeypatch.setattr(
            multi_connector, "_build_subconnectors", lambda *args, **kwargs: [store, pd]
        )
        return multi_connector.MultiConnectorScheduler(SimpleNamespace())

    sched, request = build(
        connector_wrapper=wrap, role=role, options={"enabled": False}
    )
    pd = subs["pd"]
    assert sched.blocked_head_walk is pd.blocked_head_walk
    if role == "kv_producer":
        assert isinstance(sched.blocked_head_walk, BlockedHeadWalk)
        assert sched.kv_connector.runs_no_prefill is None
        assert sched.decode_reserve is None
    else:
        assert sched.decode_reserve is not None
        assert sched.blocked_head_walk is None
        receive = sched.kv_connector.runs_no_prefill
        assert receive(request()) and not receive(seq_factory(list(range(8))))


def test_a_connector_without_receives_admits_nothing_while_held():
    """Every other connector (an offload tier among them) keeps the default:
    every request prefills here, so a held tick admits nothing, as on main."""
    from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase

    assert KVConnectorSchedulerBase.runs_no_prefill is None


def test_a_multi_connector_asks_the_subs_that_have_receives():
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorScheduler,
    )

    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(runs_no_prefill=None)]
    assert multi.runs_no_prefill is None
    multi._connectors.append(SimpleNamespace(runs_no_prefill=lambda seq: seq == 1))
    assert multi.runs_no_prefill(1) and not multi.runs_no_prefill(2)


def test_the_scheduler_picks_its_pd_admission_parts_from_its_role(build):
    """Built from the config: a P/D decode lets receives pass the delayer and
    keeps FIFO admission; a P/D prefill server walks past blocked heads."""
    consumer, _ = build()
    assert consumer.kv_connector.runs_no_prefill is not None
    assert consumer.blocked_head_walk is None
    producer, _ = build(
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_producer"}
    )
    assert isinstance(producer.blocked_head_walk, BlockedHeadWalk)


@pytest.mark.parametrize(
    "transfer_config, prefill_server",
    [
        ({"kv_connector": "mooncake"}, True),  # P/D, default role kv_producer
        ({"kv_connector": "mooncake", "kv_role": "kv_consumer"}, False),
        # A save-only Store tier: an offload role, not a P/D prefill server.
        ({"kv_connector": "mooncake_store", "kv_role": "kv_producer"}, False),
    ],
)
def test_a_pd_prefill_server_is_told_by_its_transport(transfer_config, prefill_server):
    """A P/D prefill server, as the late anchor reads it, is the P/D role by
    connector name (`pd_roles`), not any kv_producer role."""
    roles = pd_roles(SimpleNamespace(kv_transfer_config=transfer_config))
    assert roles.producer is prefill_server


def test_a_receive_is_told_by_its_pd_key(seq_factory):
    receive = seq_factory(
        list(range(8)), kv_transfer_params={"do_remote_prefill": True}
    )
    assert receives_remote_prefill(receive)
    receive.kv_transfer_params["do_remote_prefill"] = False  # queued
    receive.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert receives_remote_prefill(receive)
    # A local prefill carries no P/D key.
    assert not receives_remote_prefill(seq_factory(list(range(8))))


def test_a_pd_consumer_beside_an_offload_tier_is_refused():
    """The receive bypass never meets an offload tier's loads: config
    validation refuses that pairing."""
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        validate_multi_config,
    )

    with pytest.raises(ValueError, match="P/D consumer with an offload tier"):
        validate_multi_config(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
                    {"kv_connector": "mooncake_store", "kv_role": "kv_both"},
                ],
            }
        )


def test_a_remote_request_left_to_prefill_locally_waits(build, monkeypatch):
    # A remote-prefill request the connector will not load (its receive is
    # gone) falls back to a local prefill: that waits for the delayer too.
    sched, request, delayer = _held_scheduler(build, monkeypatch)
    monkeypatch.setattr(
        sched, "_query_connector_prefill_match", lambda seq, skip=False: False
    )
    seq = request()
    sched.add(seq)
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert batch.total_seqs_num_prefill == 0
    assert sched.waiting[0] is seq
    delayer.allow = True
    batch, _ = sched.schedule()
    assert seq.id in batch.req_ids


@pytest.mark.parametrize("parked_ahead", [False, True])
def test_a_held_tick_walks_past_at_most_the_bypass_bound_of_local_prefills(
    build, monkeypatch, seq_factory, parked_ahead
):
    """Held by the delayer, a P/D decode walks past local prefills to reach
    receives, but each one spends a bypass credit, once: a tick looks at most
    `_prefix_bypass_limit` of them deep and leaves their order alone, also
    behind a receive parked on a shared-prefix fetch (whose wait makes the
    loop head charge them). A receive behind more of them is admitted on a
    tick the delayer allows."""
    sched, request = build(
        options={"enabled": False}, max_num_seqs=64, max_num_batched_tokens=4096
    )
    delayer = HoldingDelayer()
    sched.set_prefill_delayer(delayer)
    bound = sched._prefix_bypass_limit()
    assert bound == 16
    parked = [request()] if parked_ahead else []
    locals_ = [seq_factory(list(range(4))) for _ in range(bound + 4)]
    remote = request()
    queue = [*parked, *locals_, remote]
    sched.extend(queue)
    pending = {seq.id for seq in parked}
    shared_prefix_pending = sched.block_manager.shared_prefix_pending
    monkeypatch.setattr(
        sched.block_manager,
        "shared_prefix_pending",
        lambda seq: seq.id in pending or shared_prefix_pending(seq),
    )
    looked_at = []
    decide = sched._admission_decision

    def phase_2_decision(seq, admission):
        if not admission.is_walk:
            looked_at.append(seq)
        return decide(seq, admission)

    monkeypatch.setattr(sched, "_admission_decision", phase_2_decision)
    # `bound` walked past, the next one looked at and left in place.
    walked = locals_[: bound + 1]

    for _ in range(2):  # the next held tick looks no deeper
        looked_at.clear()
        batch, _ = sched.schedule()
        assert [seq for seq in looked_at if seq in locals_] == walked
        assert batch.total_seqs_num_prefill == 0
        assert list(sched.waiting) == queue  # order kept
        assert remote.status == SequenceStatus.WAITING
        assert not remote.block_table

    pending.clear()  # the parked receive's prefix has landed
    delayer.allow = True
    batch, _ = sched.schedule()
    assert all(seq.id in batch.req_ids for seq in locals_)
    assert remote.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert remote.id in set(batch.connector_meta_output.reqs_to_recv)


@pytest.mark.parametrize("trial", range(100))
def test_the_probes_take_what_phase_2_admits_on_a_decode(build, seq_factory, trial):
    """Generated queues on a P/D decode: receives (parked for their load, no
    prefill rows; some of a source with fewer blocks than their hit, which
    write part of it into private blocks), local prefills, decode legs whose media stayed on the
    prefill side (finished, not prefilled) and receives whose client left
    while they held blocks (finished when the abort arrives, which frees them),
    beside running decodes that hold none, some or all of the seats, under
    budgets on and off the 16-token grid, in a pool tight enough that a parked
    receive's blocks bind, with prefix caching on or off (a shared prefix cached and free, or held) and a draft
    lookahead or none.
    The local probe, the head probe and the DP cost estimate each take exactly
    the prefill rows Phase 2 then admits (`_admission_decision`)."""
    import random

    rng = random.Random(trial)
    sched, request = build(
        options={"enabled": False},
        max_num_seqs=rng.choice([2, 4, 64]),
        max_num_batched_tokens=rng.choice([16, 21, 50, 64, 100, 256]),
        num_kvcache_blocks=rng.choice([17, 64]),
        prefix=rng.random() < 0.5,
        speculative_config=rng.choice(
            [None, SimpleNamespace(num_speculative_tokens=3, use_dspark=lambda: True)]
        ),
    )
    bm = sched.block_manager
    for seed in range(rng.choice([0, 0, 1, 2, 4])):
        _decode(sched, 1000 + 10 * seed)
    if bm.enable_prefix_caching:
        # Requests share leading tokens: a cached-free prefix, and one another
        # request holds (a receive's hit then takes private blocks).
        held = seq_factory(list(range(rng.randint(4, 40))))
        hit = bm.can_allocate(held)
        if hit >= 0 and bm.allocate(held, hit):
            bm.hash_blocks(held, held.num_tokens)
            if rng.random() < 0.5:
                bm.deallocate(held)
    for kind in rng.choices("rlma", k=rng.randint(1, 12)):
        if kind == "l":
            seq = seq_factory(list(range(rng.randint(1, 60))))
        else:
            seq = request(rng.randint(1, 40))
            source = seq.kv_transfer_params["remote_block_ids"]
            if rng.random() < 0.5:
                del source[rng.randint(1, len(source)) :]
        if kind == "m":
            seq.kv_transfer_params["do_remote_prefill"] = False
            seq.media_on_prefill_instance = True
        sched.add(seq)
        hit = bm.can_allocate(seq)
        if kind == "a" and hit >= 0:
            assert bm.allocate(seq, hit)
            assert sched.abort_request(seq.id)
    limits = sched._unreserved_prefill_limits  # Phase 2's, with mixed off
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    waiting = {seq.id for seq in sched.waiting}
    out = sched.schedule()
    rows = []
    if out is not None:
        batch, seqs = out
        rows = [
            (seqs[req_id].num_cached_tokens, int(n))
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
            if req_id in waiting
        ]
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)


@pytest.mark.parametrize("num_kvcache_blocks", range(6, 13))
def test_the_probes_lower_a_receives_hit_as_phase_2_does(
    build, seq_factory, num_kvcache_blocks
):
    """With prefix caching, a receive whose hit another request holds takes
    private blocks past the prefix it keeps (`_lower_hbm_hit_for_receive`), so
    in a pool too small for them Phase 2 stops at it. The probes lower its hit
    the same way and count no local prefill behind it that Phase 2 does not
    admit."""
    sched, request = build(
        options={"enabled": False},
        prefix=True,
        num_kvcache_blocks=num_kvcache_blocks,
        max_num_batched_tokens=64,
    )
    bm = sched.block_manager
    holder = seq_factory(list(range(16)))
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_tokens)  # its hit stays held
    receive, local = request(16), seq_factory(list(range(100, 104)))
    # A source of fewer blocks than the hit: the receive keeps no prefix and
    # writes all four blocks (`pd_receive_block_offset`).
    receive.kv_transfer_params["remote_block_ids"] = [0, 1]
    sched.add(receive)
    sched.add(local)
    limits = sched._unreserved_prefill_limits
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    out = sched.schedule()
    rows = []
    if out is not None:
        batch, seqs = out
        rows = [
            (seqs[req_id].num_cached_tokens, int(n))
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
            if req_id == local.id
        ]
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)


@pytest.mark.parametrize("num_kvcache_blocks", range(4, 13))
def test_the_probes_leave_a_receives_lookahead_to_its_first_decode(
    build, seq_factory, num_kvcache_blocks
):
    """A receive parked for its load allocates its prompt's blocks only; the
    draft lookahead past it waits for its first decode
    (`_allocate_prefill_draft_lookahead`). The probes take the same blocks
    for it, so a local prefill behind it that fits in what Phase 2 leaves is
    counted, and one that does not is not."""
    sched, request = build(
        options={"enabled": False},
        num_kvcache_blocks=num_kvcache_blocks,
        max_num_batched_tokens=64,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, use_dspark=lambda: True
        ),
    )
    assert sched.block_manager.draft_lookahead_blocks(8) == 1
    receive, local = request(8), seq_factory(list(range(100, 108)))
    sched.add(receive)
    sched.add(local)
    limits = sched._unreserved_prefill_limits
    cost = sched._estimate_prefill_chunk_cost(limits)
    prefillable, pending, fresh, _ = sched._probe_local_prefill_work(limits)
    head = sched._can_admit_head_prefill(limits)
    out = sched.schedule()
    rows = []
    if out is not None:
        batch, seqs = out
        rows = [
            (seqs[req_id].num_cached_tokens, int(n))
            for req_id, n in zip(batch.req_ids, batch.num_scheduled_tokens)
            if req_id == local.id
        ]
    assert cost == pytest.approx(sum(sched._chunk_cost(*row) for row in rows))
    assert (pending, fresh) == (sum(n for _, n in rows), len(rows))
    assert head is prefillable is bool(rows)


def _probe_rows(sched):
    """`(rows, requests)` the local probe counts for this tick."""
    _prefillable, rows, requests, _stopped = sched._probe_local_prefill_work(
        sched._unreserved_prefill_limits
    )
    return rows, requests


def test_a_receive_waits_for_a_seat_beside_the_parked_ones(build, seq_factory):
    """A receive takes a parked seat until its load lands: with one decode
    running and one receive parked of two seats, Phase 2 stops at the next
    receive and allocates nothing for it."""
    sched, request = build(options={"enabled": False}, max_num_seqs=2)
    _decode(sched, 1)
    parked, waiting = request(), request()
    sched.add(parked)
    sched.add(waiting)
    sched.schedule()
    assert parked.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert waiting.status == SequenceStatus.WAITING and not waiting.block_table
    assert sched._num_parked_remote_kv == 1


def test_the_probes_give_a_landed_receive_its_seat(build, seq_factory):
    """A receive that has landed goes to its first decode and takes a running
    seat, the last one here: neither the probes nor Phase 2 admits the local
    prefill behind it."""
    sched, request = build(options={"enabled": False}, max_num_seqs=2)
    _decode(sched, 1)
    landed = request()
    sched.add(landed)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(landed))
    local = seq_factory(list(range(100, 108)))
    sched.add(local)
    assert _probe_rows(sched) == (0, 0)
    assert not sched._can_admit_head_prefill(sched._unreserved_prefill_limits)
    batch, _ = sched.schedule()
    assert landed.status == SequenceStatus.RUNNING
    assert local.status == SequenceStatus.WAITING
    assert batch.total_seqs_num_prefill == 0


def test_the_probes_free_the_parked_seat_of_a_landed_receive(build, seq_factory):
    """A landed receive gives its parked seat up for the running one, so of
    two seats one is left for the next receive, and the local prefill behind
    it runs in the other running one: counting the landed one twice would stop
    at the receive."""
    sched, request = build(options={"enabled": False}, max_num_seqs=2)
    landed = request()
    sched.add(landed)
    sched.schedule()
    sched._update_from_kv_xfer_finished(receive_success(landed))
    receive, local = request(), seq_factory(list(range(100, 108)))
    sched.add(receive)
    sched.add(local)
    assert _probe_rows(sched) == (8, 1)
    batch, _ = sched.schedule()
    assert receive.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert list(batch.req_ids)[: batch.total_seqs_num_prefill] == [local.id]


def test_a_receive_whose_media_stayed_on_the_prefill_side_is_admitted(build):
    """An image request's decode leg receives its KV, so it needs no media: it
    parks for its load and is not finished as one that would prefill here."""
    sched, request = build(options={"enabled": False})
    seq = request()
    seq.media_on_prefill_instance = True
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not sched._rejected


def test_the_probes_charge_a_receive_its_parked_seat(build, seq_factory):
    """With one decode running of two seats, the first receive takes the
    other: Phase 2 stops at the second, and the probes count no local prefill
    behind it."""
    sched, request = build(options={"enabled": False}, max_num_seqs=2)
    _decode(sched, 1)
    local = seq_factory(list(range(100, 108)))
    for seq in (request(), request(), local):
        sched.add(seq)
    assert _probe_rows(sched) == (0, 0)
    sched.schedule()
    assert local.status == SequenceStatus.WAITING and local in sched.waiting


def test_a_failed_receive_is_left_to_admission_by_the_probes(build):
    """Whether a failed receive's recompute fits only admission can tell: the
    head probe answers prefillable, so the delayer does not hold the tick that
    would resolve it."""
    sched, request = build(options={"enabled": False})
    seq = request()
    sched.add(seq)
    sched.schedule()
    limits = sched._unreserved_prefill_limits
    assert not sched._can_admit_head_prefill(limits)  # still in flight
    sched.failed_recving_kv_req_ids.append(str(seq.id))
    assert sched._can_admit_head_prefill(limits)


def test_a_receive_does_not_wait_for_a_prefix_being_prefilled_here(build):
    """Its KV comes from the prefill side, so a coalescing server parks it for
    its load whatever a local prefill is about to cache."""
    sched, request = build(options={"enabled": False})
    sched._local_prefill_coalescing = True
    sched._wait_for_inflight_prefix = lambda seq, cached: True
    seq = request()
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
