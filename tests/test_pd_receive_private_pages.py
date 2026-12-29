# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A P/D receive writes only pages the receiving request owns.

GPU-free. A receive writes every destination block from its offset on
(`pd_receive_block_offset`, the worker's own `_receive_block_offset` rule; a
MoRI-IO push, the blocks its worker names in the request).
Where that offset is below the decode's local prefix hit, admission lowers the
hit to it (`Scheduler._lower_hbm_hit_for_receive`), charging the pages it now
takes, so `allocate` claims only the kept prefix. The decode is a real
`Scheduler` over a real
`BlockManager` and a `MooncakeConnectorScheduler` or `MoRIIOConnectorScheduler`
built through `__init__`, with a running local request holding the shared prefix.
"""

from types import SimpleNamespace

import msgpack
import pytest
from aiter_stub import atom_under_stubs, stubbed_aiter
from conftest import MockConfig, _MockHFConfig

from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.model_engine.state_runtime import StateRuntime, StateTransfer

BLOCK = 4
# DeepSeek-V4.1's default: encoder SWA bounded replay, no checkpoint restore.
REPLAY_RUNTIME = StateRuntime(transfer=StateTransfer.replay())
# Checkpoint mode (`--no-encoder-swa-bounded-replay`): PAGE-backed restores.
CHECKPOINT_SPEC = PagedStateCheckpointSpec(10, 25, "receive-pages", image_bytes=25)
CHECKPOINT_RUNTIME = StateRuntime(
    transfer=StateTransfer.copy(CHECKPOINT_SPEC.layout_id),
    checkpoint_spec=CHECKPOINT_SPEC,
)


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    """The Mooncake connector, the scheduler and the block manager bind
    `aiter` names at import: stand-ins for this file, dropped after it."""
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture
def mc(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector

    monkeypatch.setattr(mooncake_connector, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(mooncake_connector, "get_open_port", lambda: 6400)
    return mooncake_connector


@pytest.fixture(scope="module")
def _moriio_module():
    # Its import chain reaches `triton` (disaggregation/utils.py): loaded
    # against the stand-ins so the CPU job runs its tests too.
    with atom_under_stubs() as load:
        return load("atom.kv_transfer.disaggregation.moriio.moriio_connector")


@pytest.fixture
def moriio(monkeypatch, _moriio_module):
    monkeypatch.setattr(_moriio_module, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(_moriio_module, "get_open_port", lambda: 6400)
    return _moriio_module


def _decode(
    monkeypatch,
    make_connector,
    *,
    dcp=1,
    runtime=REPLAY_RUNTIME,
    num_blocks=128,
    hf_config=None,
    **kv,
):
    """A decode Scheduler whose connector is a consumer built through
    `__init__`, shared with its BlockManager as in production."""
    from atom.model_engine.scheduler import Scheduler

    config = MockConfig(
        kv_cache_block_size=BLOCK,
        num_kvcache_blocks=num_blocks,
        enable_prefix_caching=True,
        decode_context_parallel_size=dcp,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        max_model_len=256,
        pool_entries={"state": 8},
        state_checkpoint_interval_tokens=BLOCK * dcp,
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_consumer", **kv},
        hf_config=hf_config or _MockHFConfig(),
    )
    connector = make_connector(config)
    monkeypatch.setattr(
        "atom.utils.forward_context.get_kvconnector", lambda *args: connector
    )
    sched = Scheduler(config, state_runtime=runtime)
    assert sched.block_manager._kv_connector is connector
    return sched


def _tokens(n):
    return list(range(100, 100 + n))


def _local_holder(sched, n_tokens=24, *, stateful=True):
    """A request that prefilled `n_tokens` here and still runs: its blocks are
    hash-indexed and held, so a later hit shares them."""
    bm = sched.block_manager
    holder = Sequence(_tokens(n_tokens), BLOCK, has_per_req_cache=stateful)
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_prompt_tokens)
    return holder


def _checkpointed_holder(sched, n_tokens=24):
    """As `_local_holder`, in checkpoint mode: its state checkpoint at its
    boundary is READY, and it keeps running."""
    bm = sched.block_manager
    holder = Sequence(_tokens(n_tokens), BLOCK, has_per_req_cache=True)
    assert bm.allocate(holder, bm.can_allocate(holder))
    bm.hash_blocks(holder, holder.num_prompt_tokens - holder.num_cached_tokens)
    bm.take_state_maintenance_ops()
    bm.complete_previous_state_batch()
    return holder


def _receive(
    n_tokens=32,
    *,
    stateful=True,
    producer_block_size=BLOCK,
    producer_dcp=1,
    source_blocks=None,
    chunked=False,
):
    seq = Sequence(_tokens(n_tokens), BLOCK, has_per_req_cache=stateful)
    pages = -(-n_tokens // (producer_block_size * producer_dcp))
    params = {
        "do_remote_prefill": True,
        "transfer_id": f"t-{seq.id}",
        "remote_block_ids": list(
            range(pages * producer_dcp if source_blocks is None else source_blocks)
        ),
        "block_size": producer_block_size,
        "dcp_size": producer_dcp,
        "remote_host": "127.0.0.1",
        "remote_port": 30000,
        "remote_handshake_port": 30000,
        "tp_size": 1,
        "remote_pp_size": 1,
        "first_token_id": 42,
    }
    if chunked:
        params["chunked_transfer"] = True
        del params["remote_block_ids"], params["first_token_id"]
    seq.kv_transfer_params = params
    return seq


def _admit(sched, seq):
    sched.add(seq)
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    return batch.connector_meta_output.reqs_to_recv[seq.id]


def _written(mc, meta):
    """The destination blocks the worker pairs with source blocks: its own
    rule (`start_load_kv`), from what the scheduler published."""
    off = mc._receive_block_offset(
        len(meta.local_block_ids),
        len(meta.remote_block_ids or []),
        meta.num_computed_blocks,
        max(1, meta.src_block_skip_factor),
        meta.chunked_transfer,
    )
    return off, meta.local_block_ids[off:]


def _assert_writes_no_shared_page(sched, mc, meta, holder):
    bm = sched.block_manager
    off, written = _written(mc, meta)
    assert set(written).isdisjoint(holder.block_table)
    # Private: out of the hash index, so no later hit can share them either.
    assert all(bm.kv.block(b).hash == -1 for b in written)
    # Whatever stays below the offset is the shared prefix, untouched.
    assert list(meta.local_block_ids[:off]) == list(holder.block_table[:off])
    # The holder still reads its own, indexed pages.
    assert all(bm.kv.block(b).hash != -1 for b in holder.block_table)
    return off


# ---------------------------------------------------------------------------
# A receive that keeps the hit: nothing lowered, nothing copied
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stateful", [True, False])
@pytest.mark.parametrize("chunked", [False, True])
def test_a_receive_keeping_its_hit_shares_it_and_writes_past_it(
    monkeypatch, mc, stateful, chunked
):
    sched = _decode(monkeypatch, mc.MooncakeConnectorScheduler)
    holder = _local_holder(sched, stateful=stateful)
    seq = _receive(stateful=stateful, chunked=chunked)
    meta = _admit(sched, seq)
    off = _assert_writes_no_shared_page(sched, mc, meta, holder)
    assert off == meta.num_computed_blocks == len(holder.block_table)
    assert seq.num_cached_tokens == off * BLOCK


def test_a_checkpoint_mode_receive_keeps_its_kv_only_hit(monkeypatch, mc):
    # #3901: a receive's hit is KV-only (no state gate), and no restore is
    # queued into its slot; the PAGE hit is kept whole.
    sched = _decode(
        monkeypatch, mc.MooncakeConnectorScheduler, runtime=CHECKPOINT_RUNTIME
    )
    holder = _checkpointed_holder(sched)
    seq = _receive()
    meta = _admit(sched, seq)
    off = _assert_writes_no_shared_page(sched, mc, meta, holder)
    assert off == len(holder.block_table)
    assert not sched.block_manager.paged_state_checkpoints.restore_queued_for(
        seq.state_slot
    )


# ---------------------------------------------------------------------------
# A receive that rewrites part of the hit: admission claims only what it keeps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stateful", [True, False])
@pytest.mark.parametrize("chunked", [False, True])
def test_a_full_transfer_from_a_producer_paging_otherwise_writes_only_private_pages(
    monkeypatch, mc, stateful, chunked
):
    # Another page size on the producer: no usable geometry, a full transfer.
    sched = _decode(monkeypatch, mc.MooncakeConnectorScheduler)
    holder = _local_holder(sched, stateful=stateful)
    seq = _receive(stateful=stateful, producer_block_size=2 * BLOCK, chunked=chunked)
    meta = _admit(sched, seq)
    assert meta.num_computed_blocks == 0
    assert _assert_writes_no_shared_page(sched, mc, meta, holder) == 0
    assert seq.num_cached_tokens == 0


def test_a_prefix_the_worker_rejects_writes_only_private_pages(monkeypatch, mc):
    # The legacy worker falls back to a full transfer when the kept prefix
    # reaches the producer's table (`_receive_block_offset`); admission applies
    # the same rule first.
    sched = _decode(monkeypatch, mc.MooncakeConnectorScheduler)
    holder = _local_holder(sched)
    seq = _receive(source_blocks=len(holder.block_table))
    meta = _admit(sched, seq)
    off, _ = _written(mc, meta)
    assert off == 0
    assert _assert_writes_no_shared_page(sched, mc, meta, holder) == 0


def test_a_checkpoint_mode_full_transfer_lowers_its_kv_only_hit(monkeypatch, mc):
    # The KV-only hit (#3901) is bigger than a gated one; a full transfer
    # still takes none of it, and queues no restore.
    sched = _decode(
        monkeypatch, mc.MooncakeConnectorScheduler, runtime=CHECKPOINT_RUNTIME
    )
    holder = _checkpointed_holder(sched)
    seq = _receive(producer_block_size=2 * BLOCK)
    meta = _admit(sched, seq)
    assert _assert_writes_no_shared_page(sched, mc, meta, holder) == 0
    assert not sched.block_manager.paged_state_checkpoints.restore_queued_for(
        seq.state_slot
    )


@pytest.mark.parametrize("source_blocks", [None, 4])
def test_a_dcp_decode_behind_an_unsharded_producer_writes_no_shared_page(
    monkeypatch, mc, source_blocks
):
    # factor = consumer DCP 2 / producer DCP 1. With P's full table the
    # prefix is kept at the block ratio; with a short one the worker rejects
    # it and the whole destination is private.
    sched = _decode(monkeypatch, mc.MooncakeConnectorScheduler, dcp=2)
    holder = _local_holder(sched)
    seq = _receive(producer_dcp=1)
    seq.kv_transfer_params["remote_block_ids"] = list(
        range(8 if source_blocks is None else source_blocks)
    )
    meta = _admit(sched, seq)
    assert meta.src_block_skip_factor == 2
    off = _assert_writes_no_shared_page(sched, mc, meta, holder)
    assert off == (len(holder.block_table) if source_blocks is None else 0)


@pytest.mark.parametrize("chunked", [False, True])
def test_a_receive_whose_private_pages_do_not_fit_waits(monkeypatch, mc, chunked):
    # No `pd_admission` (as for MoRI-IO): only the refused lowering keeps the
    # receive off the shared hit. 8 pages: the holder's 3 hashed ones, 3 of
    # another request, 2 free. The full transfer (producer pages of 8) rewrites
    # all 4 of its pages: its 3 hit pages are held, so it needs 4 private ones.
    sched = _decode(monkeypatch, mc.MooncakeConnectorScheduler, num_blocks=8)
    assert sched.pd_admission is None
    holder = _local_holder(sched, n_tokens=3 * BLOCK)
    bm = sched.block_manager
    other = Sequence(list(range(900, 900 + 3 * BLOCK)), BLOCK)
    assert bm.allocate(other, bm.can_allocate(other))
    assert len(holder.block_table) == 3 and bm.kv.num_free == 2
    seq = _receive(16, producer_block_size=2 * BLOCK, chunked=chunked)
    sched.add(seq)
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.WAITING
    assert not seq.block_table
    recv = getattr(getattr(batch, "connector_meta_output", None), "reqs_to_recv", {})
    assert seq.id not in (recv or {})


# ---------------------------------------------------------------------------
# MoRI-IO: a push keeps the prefix, any other receive writes every block
# ---------------------------------------------------------------------------


def _hf(model_type, *, arch="LlamaForCausalLM", latent=None):
    hf = _MockHFConfig(architectures=[arch], model_type=model_type)
    hf.kv_lora_rank = latent
    return hf


KIMI_K3 = _hf("kimi_linear", latent=512)
DENSE_MLA = _hf("deepseek_v3", latent=512)
MINIMAX_M3 = _hf("minimax_m3", arch="MiniMaxM3SparseForCausalLM")


def _moriio_decode(monkeypatch, moriio, **overrides):
    kv = {
        "kv_connector": "moriio",
        "moriio_mode": "write",
        "hf_config": KIMI_K3,
        **overrides,
    }
    return _decode(monkeypatch, moriio.MoRIIOConnectorScheduler, **kv)


def _moriio_receive(n_tokens=32, *, dcp=1, stateful=True, **params):
    """A receive from a producer paging like this decode, unless `params` say
    otherwise; its block table names the pages 500 and up."""
    seq = _receive(n_tokens, stateful=stateful)
    pages = -(-n_tokens // (BLOCK * dcp))
    seq.kv_transfer_params |= {
        "remote_block_ids": list(range(500, 500 + pages)),
        "block_size": BLOCK,
        "dcp_size": dcp,
        "remote_slot_index": 3,
        **params,
    }
    return seq


def _pushed(moriio, meta):
    """The `(destination, source)` blocks the decode's worker asks a push of."""
    sent = []
    worker = object.__new__(moriio.MoRIIOConnector)
    worker.tp_size, worker.tp_rank, worker.dp_rank = 1, 0, 0
    worker.local_ip, worker.base_handshake_port = "127.0.0.1", 6301
    worker._regions, worker._state_tensors, worker._verify_kv = None, {}, False
    worker._write_timeout_s, worker._awaiting_write = 600.0, {}
    worker.request_id_to_transfer_id = {}
    worker.moriio_wrapper = SimpleNamespace(
        send_message=lambda frames, host, port: sent.append(frames[1])
    )
    worker._request_write("d", meta)
    request = msgpack.loads(sent[0])
    return request["dst_block_ids"], request["src_block_ids"]


@pytest.mark.parametrize(
    "hf_config, stateful",
    [(KIMI_K3, True), (DENSE_MLA, False), (MINIMAX_M3, False)],
)
@pytest.mark.parametrize("dcp", [1, 2])
def test_a_moriio_push_keeps_its_hit_and_writes_past_it(
    monkeypatch, moriio, dcp, hf_config, stateful
):
    if dcp > 1:
        # Kept out for want of a GPU run (`_layout_keeps_prefix`), not of the
        # block arithmetic, which this holds to.
        monkeypatch.setattr(moriio, "_layout_keeps_prefix", lambda config: True)
    # In checkpoint mode: the hit needs no checkpoint of the decode's own, and
    # no restore goes into the slot the producer writes.
    sched = _moriio_decode(
        monkeypatch, moriio, dcp=dcp, runtime=CHECKPOINT_RUNTIME, hf_config=hf_config
    )
    holder = _local_holder(sched, stateful=stateful)
    seq = _moriio_receive(dcp=dcp, stateful=stateful)
    meta = _admit(sched, seq)
    kept = len(holder.block_table)
    assert kept == 24 // (BLOCK * dcp)
    assert meta.num_computed_blocks == kept
    assert seq.num_cached_tokens == kept * BLOCK * dcp
    assert meta.local_block_ids[:kept] == list(holder.block_table)
    dst, src = _pushed(moriio, meta)
    assert dst == meta.local_block_ids[kept:]
    assert src == meta.remote_block_ids[kept:]
    assert set(dst).isdisjoint(holder.block_table)
    bm = sched.block_manager
    if stateful:
        assert not bm.paged_state_checkpoints.restore_queued_for(seq.state_slot)
    # Nor is the hit one the checkpoint ladder lost.
    assert seq.checkpoint_demand_pos == bm.demands_recorded == 0


@pytest.mark.parametrize(
    "decode, receive, warns",
    [
        ({"moriio_mode": "read"}, {}, False),
        ({"moriio_backend": "fabric"}, {}, False),
        # Layouts no GPU run covers: DCP, a K and V pool, and a pool moved as
        # regions. DeepSeek-V4 has a latent rank too, and is no MLA model.
        ({"dcp": 2}, {"dcp": 2}, False),
        ({"hf_config": _hf("qwen3_moe")}, {}, False),
        (
            {"hf_config": _hf("deepseek_v3", arch="DeepseekV4ForCausalLM", latent=512)},
            {},
            False,
        ),
        ({}, {"block_size": 2 * BLOCK}, True),
        ({}, {"dcp_size": 2}, True),
        # A producer that does not say how it pages.
        ({}, {"block_size": None, "dcp_size": None}, True),
    ],
)
def test_any_other_moriio_receive_writes_only_private_pages(
    monkeypatch, moriio, decode, receive, warns
):
    warned = []
    monkeypatch.setattr(moriio.logger, "warning", lambda *args: warned.append(args))
    sched = _moriio_decode(monkeypatch, moriio, **decode)
    holder = _local_holder(sched)
    seq = _moriio_receive(**receive)
    meta = _admit(sched, seq)
    assert meta.num_computed_blocks == 0
    assert seq.num_cached_tokens == 0
    assert set(meta.local_block_ids).isdisjoint(holder.block_table)
    assert _pushed(moriio, meta)[0] == meta.local_block_ids
    assert bool(warned) is warns


def test_only_a_moriio_receive_has_an_offset(monkeypatch, moriio):
    seq = _moriio_receive()
    decode = _moriio_decode(monkeypatch, moriio).kv_connector
    assert decode.pd_receive_block_offset(seq, 17, 12) == 12
    prefill = _moriio_decode(monkeypatch, moriio, kv_role="kv_producer").kv_connector
    assert prefill.pd_receive_block_offset(seq, 17, 12) is None
    seq.kv_transfer_params["do_remote_prefill"] = False
    assert decode.pd_receive_block_offset(seq, 17, 12) is None


@pytest.mark.parametrize("reported", [0, 8, None])
def test_a_decode_reports_the_producers_hit_not_its_own(monkeypatch, moriio, reported):
    # `cached_tokens`: the kept prefix only saved a transfer. A producer's 0 is
    # an answer; one that reported none leaves the decode's own hit.
    sched = _moriio_decode(monkeypatch, moriio)
    _local_holder(sched)
    seq = _moriio_receive()
    if reported is not None:
        seq.kv_transfer_params["prefix_cache_hit_tokens"] = reported
        seq.prefix_cache_hit_tokens = reported
    _admit(sched, seq)
    assert seq.num_cached_tokens == 24
    assert seq.prefix_cache_hit_tokens == (24 if reported is None else reported)
