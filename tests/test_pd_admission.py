# SPDX-License-Identifier: MIT
"""Admission bounds must protect KV ownership without stopping decode progress."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.chunked_prefill import PrefillHandoff
from atom.kv_transfer.disaggregation.pd_admission import (
    PdAdmissionController,
    ReceivePlan,
)
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus

LIMITS = (
    "max_pending_kv_bytes",
    "max_pending_kv_fraction",
    "num_reserved_decode_tokens",
)
ENV_NAMES = (
    "ATOM_PD_ADMISSION",
    *(f"ATOM_PD_ADMISSION_{name.upper()}" for name in LIMITS),
)


def set_admission_env(monkeypatch, limits, *, enabled=True):
    if enabled:
        monkeypatch.setenv("ATOM_PD_ADMISSION", "1")
    for name, value in limits.items():
        monkeypatch.setenv(f"ATOM_PD_ADMISSION_{name.upper()}", str(value))


@pytest.fixture
def mooncake_module(monkeypatch):
    with stubbed_aiter():
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector
    monkeypatch.setattr(mooncake_connector, "get_open_port", lambda: 30000)
    monkeypatch.setattr(mooncake_connector, "get_ip", lambda: "127.0.0.1")
    return mooncake_connector


@pytest.fixture
def build(monkeypatch, mooncake_module, seq_factory):
    def make(
        *,
        admission=None,
        enabled=None,
        options=None,
        prefix=False,
        connector_wrapper=None,
        chunked=False,
        **overrides,
    ):
        """`admission`: the limits set as `ATOM_PD_ADMISSION_*`; `enabled`:
        whether `ATOM_PD_ADMISSION=1` is set, by default unless `options`, the
        older `kv_transfer_config.pd_admission` object, is given."""
        for name in ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
        if enabled is None:
            enabled = options is None
        if admission is None:
            # By default, exactly one 8-token request (2 blocks) fits.
            admission = {"max_pending_kv_bytes": 2048} if options is None else {}
        set_admission_env(monkeypatch, admission, enabled=enabled)
        kv_transfer_config = {
            "kv_connector": "mooncake",
            "kv_role": "kv_consumer",
            "enable_chunked_transfer": chunked,
        }
        if options is not None:
            kv_transfer_config["pd_admission"] = options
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
            kv_transfer_config=kv_transfer_config,
        )
        for k, v in overrides.items():
            setattr(config, k, v)
        connector = mooncake_module.MooncakeConnectorScheduler(config)
        if connector_wrapper:
            connector = connector_wrapper(connector)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector", lambda *args: connector
        )
        scheduler = Scheduler(config)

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

    def __len__(self):
        return len(self.block_table) if self.num_tokens is None else self.num_tokens


def standalone(max_bytes, *, reserve_tokens=None, free_blocks=0):
    """A controller over a one-token-per-block pool and a full-transfer connector."""
    connector = SimpleNamespace(pd_receive_block_offset=lambda seq, n, cached: 0)
    block_manager = SimpleNamespace(
        num_pool_blocks=lambda tokens: tokens,
        draft_lookahead_blocks=lambda tokens: 0,
        kv=SimpleNamespace(lookup=lambda h: -1, num_free=free_blocks),
    )
    return PdAdmissionController(
        max_bytes, 1024, connector, block_manager, reserve_tokens=reserve_tokens
    )


def try_admit(policy, seq, *, running=()):
    # No local hit: every block of the request is new.
    probe = SimpleNamespace(
        num_cached_blocks=0, block_hashes=[], num_new_blocks=len(seq)
    )
    admitted, plan = policy.check(seq, probe, running=running)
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
        admission={"max_pending_kv_bytes": 3072},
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


@pytest.mark.parametrize("legacy", [False, True], ids=["env", "kv_transfer_config"])
@pytest.mark.parametrize("fraction", [None, 0.25])
def test_fraction_uses_physical_pool_bytes(build, fraction, legacy):
    limits = {} if fraction is None else {"max_pending_kv_fraction": fraction}
    if legacy:
        sched, _ = build(options={"enabled": True, **limits})
    else:
        sched, _ = build(admission=limits)
    # 64 blocks of 1024 bytes; the default fraction is 0.15.
    assert sched.pd_admission.max_bytes == int(64 * 1024 * (fraction or 0.15))
    assert sched.pd_admission.reserve_tokens is None


def test_an_env_limit_overrides_its_kv_transfer_config_key(build):
    sched, _ = build(
        options={
            "enabled": True,
            "max_pending_kv_bytes": 2048,
            "num_reserved_decode_tokens": 8,
        },
        admission={"max_pending_kv_bytes": 3072},
        enabled=False,
    )
    assert sched.pd_admission.max_bytes == 3072
    assert sched.pd_admission.reserve_tokens == 8


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_keeps_room_for_running_requests(build, chunked):
    sched, request = build(
        chunked=chunked,
        num_kvcache_blocks=10,
        admission={"num_reserved_decode_tokens": 8},
    )
    # Setting one limit drops the default byte budget.
    assert sched.pd_admission.max_bytes is None
    assert sched.pd_admission.reserve_tokens == 8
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
        admission={"num_reserved_decode_tokens": 12},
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


def test_decode_reserve_admits_below_it_only_on_an_idle_decoder():
    policy = standalone(None, reserve_tokens=4, free_blocks=10)
    big = SizedSeq(id=1, block_table=[1, 2, 3, 4])
    decoding = SizedSeq(id=2, block_table=[9])
    # 10 free, 4 allocated: 6 left, short of the 8 that `big` and `decoding`
    # need to grow by 4 tokens each.
    assert not try_admit(policy, big, running=[decoding])
    # Nothing pending or running: waiting would free nothing, so it enters.
    assert try_admit(policy, big)


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reclaims_cached_blocks_before_preempting(build, seq_factory, chunked):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        num_kvcache_blocks=6,
        admission={"num_reserved_decode_tokens": 8},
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


def test_decode_reserve_counts_each_growing_request_once():
    policy = standalone(None, reserve_tokens=4, free_blocks=100)
    ready = SizedSeq(id=1, block_table=[1])
    cancelled = SizedSeq(id=2, block_table=[2])
    assert try_admit(policy, ready) and try_admit(policy, cancelled)
    policy.cancel(cancelled)
    nearly_done = SizedSeq(
        id=3, block_table=[3], max_tokens=10, num_completion_tokens=9
    )
    candidate = SizedSeq(id=4, block_table=[4])
    # READY is pending and already RUNNING: counted once. CANCELLED drains
    # without decoding. NEARLY_DONE may emit one more token.
    reserve = policy._growth_reserve(candidate, len(candidate), [ready, nearly_done])
    assert reserve == 4 + 1 + 4


def test_decode_reserve_starts_from_the_blocks_a_request_holds():
    policy = standalone(None, reserve_tokens=4, free_blocks=100)
    # A draft round already took two blocks past AHEAD's 4 tokens. LAGGING's
    # third token starts a block its next decode has yet to take. SPENT holds
    # more than its last token needs.
    ahead = SizedSeq(id=1, block_table=[1, 2, 3, 4, 5, 6], num_tokens=4)
    lagging = SizedSeq(id=2, block_table=[7, 8], num_tokens=3)
    spent = SizedSeq(id=3, block_table=[9, 10, 11], num_tokens=1, max_tokens=1)
    candidate = SizedSeq(id=4, block_table=[12])
    running = [ahead, lagging, spent]
    assert policy._growth_reserve(candidate, len(candidate), running) == 2 + 5 + 0 + 4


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
        admission={"num_reserved_decode_tokens": 8},
    )
    bm = sched.block_manager
    assert bm.draft_lookahead_blocks(8) == 1
    assert sched.pd_admission.first_decode_tokens == 8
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
            admission={"num_reserved_decode_tokens": tokens},
        )

    with pytest.raises(ValueError, match="first decode"):
        reserve(first_decode_tokens - 1)
    sched, _ = reserve(first_decode_tokens)
    assert sched.pd_admission.first_decode_tokens == first_decode_tokens
    assert sched.pd_admission.reserve_tokens == first_decode_tokens


@pytest.mark.parametrize("chunked", [False, True])
def test_decode_reserve_counts_claimed_prefix_hits(build, seq_factory, chunked):
    sched, request = build(
        chunked=chunked,
        prefix=True,
        num_kvcache_blocks=10,
        admission={"num_reserved_decode_tokens": 12},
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
        admission={"num_reserved_decode_tokens": 4},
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
        admission={"max_pending_kv_bytes": 3072},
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
        admission={"num_reserved_decode_tokens": 4},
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
    # Charged as one new page, the receive would pass the growth reserve and
    # then take four (its three live hit pages are made private), leaving one.
    admitted, _ = sched.pd_admission.check(seq, unlowered, running=[holder])
    assert admitted
    # Lowered to the prefix it keeps, it is charged all four, and waits.
    assert sched._lower_hbm_hit_for_receive(seq, probe)
    assert (probe.num_cached_blocks, probe.num_new_blocks) == (0, 4)
    admitted, _ = sched.pd_admission.check(seq, probe, running=[holder])
    assert not admitted


@pytest.mark.parametrize("chunked", [False, True])
def test_admission_holds_a_full_transfer_whose_private_copies_break_the_reserve(
    build, seq_factory, chunked
):
    """The same request through `schedule`: the holder is an admitted receive
    whose growth the reserve covers. Charged one page, the request would be
    admitted and leave one free page for two pages of growth."""
    sched, holder, seq, _ = _live_hit_and_full_receive(build, seq_factory, chunked)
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


@pytest.mark.parametrize(
    "off",
    [
        # The default 2048-byte limit is set, but not ATOM_PD_ADMISSION.
        {"enabled": False},
        {"options": {}},
        {"options": {"enabled": False}},
    ],
    ids=["env_limit_without_switch", "empty_object", "enabled_false"],
)
@pytest.mark.parametrize("chunked", [False, True])
def test_disabled_preserves_admission(build, chunked, off, caplog):
    sched, request = build(chunked=chunked, **off)
    a, b = request(), request()
    sched.extend([a, b])
    batch, _ = sched.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {a.id, b.id}
    assert sched.pd_admission is None
    # A limit set without the switch is reported, not silently dropped.
    warned = "without ATOM_PD_ADMISSION=1" in caplog.text
    assert warned == ("options" not in off)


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
    # The inherited decode capacity check needs another block for T0. No
    # decode-slot reservation exists, so the ready row may be preempted.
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
    "limits",
    [
        {"max_pending_kv_bytes": "-1"},
        {"max_pending_kv_bytes": "0"},
        {"max_pending_kv_bytes": "1.5"},
        {"max_pending_kv_bytes": "many"},
        {"max_pending_kv_fraction": "nan"},
        {"max_pending_kv_fraction": "inf"},
        {"max_pending_kv_fraction": "0"},
        {"max_pending_kv_fraction": "1.1"},
        {"max_pending_kv_fraction": "most"},
        {"num_reserved_decode_tokens": "0"},
        {"num_reserved_decode_tokens": "-1"},
        {"num_reserved_decode_tokens": "1.5"},
    ],
)
def test_invalid_env_rejected(build, limits):
    (name,) = limits
    with pytest.raises(ValueError, match=f"ATOM_PD_ADMISSION_{name.upper()}"):
        build(admission=limits)


@pytest.mark.parametrize(
    "kv_config",
    [
        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
        {
            "kv_connector": "multi",
            "connectors": [{"kv_connector": "mooncake", "kv_role": "kv_producer"}],
        },
    ],
    ids=["mooncake", "multi"],
)
def test_a_prefill_launched_with_the_decode_env_has_no_admission(
    monkeypatch, kv_config
):
    set_admission_env(monkeypatch, {"max_pending_kv_bytes": 2048})
    producer = SimpleNamespace(supports_pd_admission=False)

    def from_config(kv_transfer_config):
        config = SimpleNamespace(kv_transfer_config=kv_transfer_config)
        return PdAdmissionController.from_config(
            config, producer, None, first_decode_tokens=2
        )

    assert from_config(kv_config) is None
    # Asked for by its own kv_transfer_config, a producer is still refused.
    with pytest.raises(ValueError, match="Mooncake consumer"):
        from_config({**kv_config, "pd_admission": {"enabled": True}})


@pytest.mark.parametrize("legacy_fraction", [False, True])
def test_one_byte_limit_across_env_and_kv_transfer_config(build, legacy_fraction):
    fraction = {"max_pending_kv_fraction": 0.1}
    admission = {"max_pending_kv_bytes": 10}
    with pytest.raises(ValueError, match="only one PD byte limit"):
        if legacy_fraction:
            build(options={"enabled": True, **fraction}, admission=admission)
        else:
            build(admission={**admission, **fraction})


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
        admission={"max_pending_kv_bytes": 1024, "num_reserved_decode_tokens": 8}
    )
    assert (sched.pd_admission.max_bytes, sched.pd_admission.reserve_tokens) == (
        1024,
        8,
    )
    policy = standalone(1024, reserve_tokens=40, free_blocks=32)
    a = SizedSeq(id=1, block_table=[1])
    b = SizedSeq(id=2, block_table=[2])
    assert try_admit(policy, a)
    # B would exceed the byte budget and leave 31 free blocks, short of the 80
    # that A and B need to grow by 40 tokens each.
    for _ in range(2):
        assert not try_admit(policy, b)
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


def test_admission_state_is_exported_from_the_metrics_snapshot(build):
    from queue import Queue

    from atom.metrics.exporter import _AtomMetricsCollector
    from atom.model_engine.engine_utility import EngineUtilityHandler
    from atom.model_engine.llm_engine import LLMEngine

    sched, request = build()
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    exporter = SimpleNamespace(stream_silence=lambda: 0.0, other_processes_gc=list)

    def exported():
        """The admission series a scrape serves, through the engine's DP aggregation."""
        engine = SimpleNamespace(
            core_mgr=SimpleNamespace(
                latest_metrics={0: handler.collect_metrics()},
                get_dp_router_statistics=dict,
            )
        )
        snapshot = LLMEngine.get_metrics_statistics(engine)
        return {
            (sample.name, tuple(sorted(sample.labels.items()))): sample.value
            for family in _AtomMetricsCollector(exporter)._collect((snapshot, 0, 0.0))
            for sample in family.samples
            if sample.name.startswith("atom:pd_admission_")
        }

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
