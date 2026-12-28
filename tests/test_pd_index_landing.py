# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PD_INDEX_FP4: a prefill's FP8 DSA index converted on an FP4 decode.

The whole path over host tensors: Kimi-K3's real builders and pools for a
two-stage prefill and its decode, the decode's real write request, the producer's
real block transfer with its RDMA write a memory copy, and the decode's real
completion. Only the kernel is replaced, by its float64 definition; the kernel
itself is `gpu.test_pd_index_landing`."""

import ctypes
import sys
from types import SimpleNamespace

import msgpack
import pytest
import torch
from aiter_stub import atom_without_aiter
from index_landing_helpers import fp4_index_pages, fp8_index_pages

with atom_without_aiter() as _load:
    mc = _load("atom.kv_transfer.disaggregation.mooncake.mooncake_connector")
    types_ = _load("atom.kv_transfer.disaggregation.types")
    chunked = _load("atom.kv_transfer.disaggregation.chunked_prefill")
    landing_mod = _load("atom.kv_transfer.disaggregation.index_landing")
    pool_mod = _load("atom.model_ops.attentions.mla_kv_pool")
    mla_mod = _load("atom.model_ops.attentions.aiter_mla")
    K3 = _load("atom.model_ops.attentions.kimi_mla_gdn_attn")

BLOCK, ENTRY, INDEX_DIM = 128, 576, 144
MLA_LAYERS = [3, 7]  # DSA on both; the KDA layers' state is test_dspark_ring_pd's
STAGE_LAYERS = ((0, 4), (4, 8))
SOURCE_BLOCKS, DECODE_BLOCKS = 9, 12
HANDOFF = {"first_token_id": 1}


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setenv("ATOM_PD_INDEX_FP4", "1")
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    monkeypatch.setenv("ATOM_PD_WRITE_EVENT_FENCE", "0")
    monkeypatch.setattr(landing_mod.IndexLanding, "_convert", _convert_on_the_host)
    # What the builder and the budget import as they run, as loaded above.
    for module in (landing_mod, mla_mod, types_):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def _convert_on_the_host(self, ids):
    for page, block in ids.T.tolist():
        keys, scales = fp4_index_pages(self.pool[:, page], self.block_size)
        self.keys[:, block] = keys.view_as(self.keys[:, block])
        self.scales[:, block] = scales.view_as(self.scales[:, block])


def _config(role, **overrides):
    decode = role == "kv_consumer"
    fields = {
        "kv_transfer_config": {"kv_connector": "mooncake", "kv_role": role},
        "index_cache_dtype": "fp4" if decode else "fp8",
        "index_cache_layout": "mfma" if decode else None,
        "kv_cache_block_size": BLOCK,
        "decode_context_parallel_size": 1,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1 if decode else 2,
        "max_model_len": 4 * BLOCK,
        "hf_config": SimpleNamespace(
            model_type="kimi_linear",
            num_hidden_layers=8,
            index_head_dim=128,
            dsa_layer_indices=tuple(MLA_LAYERS),
        ),
    }
    return SimpleNamespace(**{**fields, **overrides})


class _Builder(K3.KimiAiterMLAGDNMetadataBuilder):
    def __init__(self):  # the real one wants a live ModelRunner
        pass

    def _local_draft_rows(self):
        return 0

    def _global_num_draft_layers(self):
        return 0

    def _with_kda_disagg_regions(self, tensors):
        return tensors


def _side(monkeypatch, role, num_blocks, stage=None, seed=0, **overrides):
    """One rank's builder over its own pool, filled with noise."""
    config = _config(role, **overrides)
    first, end = (0, 8) if stage is None else STAGE_LAYERS[stage]
    layers = [layer for layer in MLA_LAYERS if first <= layer < end]
    fp4 = config.index_cache_dtype == "fp4"
    builder = _Builder()
    pool = pool_mod.MlaKvPool(
        layers=len(layers),
        block_size=BLOCK,
        entry_dim=ENTRY,
        kv_dtype=torch.uint8,
        index_layers=len(layers),
        index_rows_per_block=BLOCK,
        index_dim=INDEX_DIM,
        index_dtype=torch.uint8,
        index_head_dim=128,
        index_fp4=fp4,
        index_layout=config.index_cache_layout or "preshuffle",
    )
    pool.allocate(num_blocks, "cpu")
    generator = torch.Generator().manual_seed(seed)
    for _, tensor in pool.region_tensors():
        tensor.random_(0, 255, generator=generator)
    builder.kv_pool, builder.kv_format, builder._indexer_fp4 = pool, None, fp4
    builder.dcp_world_size = 1
    builder.model_runner = SimpleNamespace(
        config=config,
        index_cache_layer_ids=tuple(layers),
        full_attention_layers=MLA_LAYERS,
        state_runtime=SimpleNamespace(checkpoint_spec=None),
    )
    monkeypatch.setattr(builder, "_uses_paged_checkpoints", lambda: False, False)
    group = SimpleNamespace(
        rank_in_group=stage or 0, world_size=config.pipeline_parallel_size
    )
    parallel_state = SimpleNamespace(get_pp_group=lambda: group)
    for name, module in (
        ("aiter", SimpleNamespace()),
        ("aiter.dist", SimpleNamespace()),
        ("aiter.dist.parallel_state", parallel_state),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    # Both stages split the eight layers in half.
    monkeypatch.setattr(
        "atom.models.utils.get_pp_indices",
        lambda n, rank, size: STAGE_LAYERS[rank] if size == 2 else (0, n),
    )
    builder.tensors = builder.get_kv_transfer_tensors()
    builder.tensors.set_block_count(num_blocks)
    return builder


def _connector(builder, stage=None):
    """The side's connector with its registration done, no NIC and no threads."""
    config = builder.model_runner.config
    conn = object.__new__(mc.MooncakeConnector)
    conn.is_producer = stage is not None
    conn.tp_rank = conn.dp_rank = conn.pp_rank = conn.dcp_rank = 0
    conn.tp_size = conn.dcp_size = conn.dcp_interleave_size = 1
    conn.pp_size, conn.pp_rank = config.pipeline_parallel_size, stage or 0
    conn.num_hidden_layers, conn.block_size = 8, BLOCK
    conn.local_ip, conn.rpc_port, conn.ib_device = "decode", 1, None
    conn._rail_pool = conn.transfer_engine = conn._landing_spec = None
    conn._cuda_device = 0
    conn._init_transfer_state()
    conn._notification_port = 2
    conn._write_request_error = None
    conn._send_transfer = SimpleNamespace(posted=True)
    conn._register_and_serve = lambda tensors: None
    conn.register_kv_caches({}, builder.tensors)
    conn.posted = []
    conn._enqueue_write_requests = lambda requests, fence=None: conn.posted.append(
        [msgpack.loads(parts[1]) for _, parts, *_ in requests]
    )
    conn._send_release = lambda req_id: None
    conn._send_on_socket = lambda addr, parts, repeat=1: None  # acknowledgements

    def rdma(target, srcs, dsts, sizes, *args, **kwargs):
        conn.descriptors = getattr(conn, "descriptors", 0) + len(srcs)
        for src, dst, size in zip(srcs, dsts, sizes, strict=True):
            ctypes.memmove(int(dst), int(src), int(size))
        return True

    conn._rdma_write = rdma
    return conn


def _receive(req_id, source_blocks, decode_blocks, cached=0):
    return types_.ConnectorMetadata._build_req_meta(
        req_id=req_id,
        local_block_ids=decode_blocks,
        kv_transfer_params={
            "remote_block_ids": source_blocks,
            "remote_host": "prefill",
            "remote_handshake_port": 6301,
            "tp_size": 1,
            "remote_pp_size": 2,
            "transfer_id": req_id,
            "num_computed_blocks": cached,
            "chunked_transfer": True,
        },
    )


def _start(conn, **receives):
    conn.start_load_kv(
        SimpleNamespace(request_id_to_transfer_id={}, reqs_to_recv=receives)
    )


def _done(conn, request, rank, success=True):
    """Stage `rank`'s write-done, as the listener records it."""
    conn._record_write_done(
        request["request_id"],
        rank,
        0,
        request["write_nonce"],
        success=success,
        handoff=HANDOFF if success else None,
    )


def _send(stage_conn, request, source_blocks, chunks):
    """The producer's chunked send of one request, its prompt ready in `chunks`."""
    results = []
    stage_conn._notify_transfer_result = lambda data, success: results.append(success)
    state = chunked.ChunkedPrefill(
        request["request_id"], source_blocks, len(source_blocks) * BLOCK, BLOCK, -1
    )
    assert state.acquire(("decode", 0), 1)
    event = SimpleNamespace(synchronize=lambda: None)
    wait_chunk, sent = state.wait_chunk, [0]
    state.publish(len(source_blocks) * BLOCK, event)
    state.finish(HANDOFF)

    def one_chunk_at_a_time(*, src_block_offset, src_blocks_per_dst_block):
        blocks, ready, end = wait_chunk(
            src_block_offset=src_block_offset,
            src_blocks_per_dst_block=src_blocks_per_dst_block,
        )
        size = chunks[min(sent[0], len(chunks) - 1)]
        sent[0] += 1
        end = min(end, src_block_offset + size)
        return blocks[: end - src_block_offset], ready, end

    state.wait_chunk = one_chunk_at_a_time
    stage_conn._execute_chunked_transfer(request, state)
    return results == [True]


@pytest.fixture
def pair(monkeypatch):
    stages = [
        _side(monkeypatch, "kv_producer", SOURCE_BLOCKS, stage, seed=stage + 1)
        for stage in range(2)
    ]
    for stage in stages:  # what the prefill's writer leaves: real FP8 pages
        index = stage.kv_pool.layer("index", 0)
        keys = torch.randn(SOURCE_BLOCKS, BLOCK, 128) * torch.exp(
            torch.randn(SOURCE_BLOCKS, BLOCK, 1)
        )
        index.copy_(fp8_index_pages(keys, INDEX_DIM).view_as(index))
    decode = _side(monkeypatch, "kv_consumer", DECODE_BLOCKS, seed=9)
    return stages, decode


def _planes(decode):
    return [
        decode.kv_pool.field(name).clone() for name in ("kv", "index", "index_scale")
    ]


@pytest.mark.parametrize("cached", [0, 2])
def test_a_received_request_reads_as_its_prefills_pages(pair, cached):
    """Every page of the request, in every layer, is the prefill's: its latent
    rows byte for byte, its index converted. No other block changes."""
    stages, decode = pair
    conn, before = _connector(decode), _planes(decode)
    source, blocks = [7, 2, 3, 8], [5, 11, 0, 6]
    _start(conn, r0=_receive("r0", source, blocks, cached))
    (requests,) = conn.posted
    assert len(requests) == 2  # one a stage
    assert requests[0]["dst_index_page_ids"] == list(range(4 - cached))
    assert conn._index_landing.pages.num_free == cached
    for rank, stage in enumerate(stages):
        assert _send(_connector(stage, rank), requests[rank], source, [1, 2])
        assert not conn.done_recving  # until every stage has reported
        _done(conn, requests[rank], rank)
    assert conn.done_recving == {"r0"} and not conn.failed_recving
    assert conn._index_landing.pages.num_free == 4

    kv, index, scale = _planes(decode)
    for layer, stage in enumerate(stages):
        pages = stage.kv_pool.layer("index", 0)[source].flatten(1)
        want_keys, want_scales = fp4_index_pages(pages, BLOCK)
        for i, (src, dst) in enumerate(zip(source, blocks)):
            if i < cached:
                continue
            assert torch.equal(kv[layer, dst], stage.kv_pool.layer("kv", 0)[src])
            assert torch.equal(index[layer, dst].flatten(), want_keys[i])
            assert torch.equal(scale[layer, dst].flatten(), want_scales[i])
    received = set(blocks[cached:])
    others = [b for b in range(DECODE_BLOCKS) if b not in received]
    for now, was in zip((kv, index, scale), before):
        assert torch.equal(now[:, others], was[:, others])


def test_receives_past_the_pool_wait_their_turn(pair):
    """The first receive that finds too few pages waits and so does every later
    one, however small; they go out in order once pages come back."""
    _, decode = pair
    conn = _connector(decode)  # four pages: --max-model-len
    _start(
        conn,
        r0=_receive("r0", [0, 1, 2], [0, 1, 2]),
        r1=_receive("r1", [3, 4], [3, 4]),
        r2=_receive("r2", [5], [5]),
    )
    assert [r[0]["request_id"] for r in conn.posted] == ["r0"]
    assert list(conn._recv_backlog) == ["r1", "r2"]
    _start(conn, r3=_receive("r3", [6], [6]))
    conn.get_finished()
    assert len(conn.posted) == 1 and list(conn._recv_backlog) == ["r1", "r2", "r3"]

    for rank in range(2):
        _done(conn, conn.posted[0][rank], rank)
    assert conn.get_finished().finished_recving == {"r0"}
    assert [r[0]["request_id"] for r in conn.posted[1:]] == ["r1", "r2", "r3"]
    assert not conn._recv_backlog and conn._index_landing.pages.num_free == 0


def test_a_failed_receive_gives_its_pages_back(pair, monkeypatch):
    _, decode = pair
    conn = _connector(decode)
    _start(conn, r0=_receive("r0", [0, 1], [0, 1]))
    _done(conn, conn.posted[0][0], 0, success=False)
    assert conn._index_landing.pages.num_free == 2  # the other stage may write yet
    _done(conn, conn.posted[0][1], 1)
    assert conn.failed_recving == {"r0"} and not conn.done_recving
    assert conn._index_landing.pages.num_free == 4

    # A conversion that raises fails its receive too, and keeps no page.
    def broken(self, ids):
        raise RuntimeError("device lost")

    monkeypatch.setattr(landing_mod.IndexLanding, "_convert", broken)
    _start(conn, r1=_receive("r1", [0, 1], [0, 1]))
    for rank in range(2):
        _done(conn, conn.posted[1][rank], rank)
    assert conn.failed_recving == {"r0", "r1"} and not conn.done_recving
    assert conn._index_landing.pages.num_free == 4


def test_the_landing_pool_stands_where_a_prefill_numbers_its_index(pair):
    """`pages` still names all a block owns, for whoever copies blocks; on the
    wire the landing pool replaces the two FP4 planes, in the FP8 page size."""
    stages, decode = pair
    tensors = decode.tensors
    assert len(tensors.pages) == 6 and tensors.num_blocks == DECODE_BLOCKS
    wire = [page.region for page in tensors.wire_pages]
    kv, landing = types_.MLA_KV_ROLE, types_.INDEX_LANDING_ROLE
    assert [r.semantic_role for r in wire] == [kv, kv, landing, landing]
    assert [r.unit_bytes for r in wire] == [BLOCK * ENTRY] * 2 + [BLOCK * INDEX_DIM] * 2
    assert len(tensors.block_region_consumer_indices) == len(wire)
    for stage in stages:
        assert stage.tensors.index_landing is None
        assert list(stage.tensors.wire_pages) == stage.tensors.pages


def test_a_producer_names_the_pages_only_to_a_landing_decode(pair, monkeypatch):
    """An FP8 decode is asked for nothing new: no page ids, no other role."""
    monkeypatch.setenv("ATOM_PD_INDEX_FP4", "0")
    stages, _ = pair
    decode = _side(
        monkeypatch,
        "kv_consumer",
        DECODE_BLOCKS,
        seed=9,
        index_cache_dtype="fp8",
        index_cache_layout=None,
    )
    conn = _connector(decode)
    _start(conn, r0=_receive("r0", [7, 2], [5, 11]))
    (requests,) = conn.posted
    assert "dst_index_page_ids" not in requests[0]
    for rank, stage in enumerate(stages):
        assert _send(_connector(stage, rank), requests[rank], [7, 2], [2])
        got = decode.kv_pool.layer("index", rank)[[5, 11]]
        assert torch.equal(got, stage.kv_pool.layer("index", 0)[[7, 2]])


def test_the_kv_budget_holds_the_pool_back(monkeypatch):
    config = _config("kv_consumer")
    page = len(MLA_LAYERS) * BLOCK * INDEX_DIM
    reserve = mc.MooncakeConnector.kv_budget_reserve_bytes
    assert landing_mod.index_landing_reserve_bytes(config) == 4 * page
    monkeypatch.setenv("ATOM_PD_INDEX_LANDING_TOKENS", str(10 * BLOCK - 1))
    assert landing_mod.index_landing_reserve_bytes(config) == 10 * page
    monkeypatch.setattr(mc, "staging_reserve_bytes", lambda config: 0)
    monkeypatch.setattr(mc, "landing_reserve_bytes", lambda config: 5)
    assert reserve(config) == 10 * page + 5
    assert landing_mod.index_landing_reserve_bytes(_config("kv_producer")) == 0
    monkeypatch.setenv("ATOM_PD_INDEX_FP4", "0")
    assert landing_mod.index_landing_reserve_bytes(config) == 0


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"decode_context_parallel_size": 8}, "DCP 8"),
        ({"pipeline_parallel_size": 2}, "PP 2"),
        ({"index_cache_layout": "preshuffle"}, "preshuffle"),
        ({"kv_cache_block_size": 96}, "block size 96"),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "moriio",
                    "kv_role": "kv_consumer",
                }
            },
            "connector other than Mooncake",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
                        {"kv_connector": "lmcache_mp"},
                    ],
                }
            },
            "connector other than Mooncake",
        ),
    ],
)
def test_what_the_conversion_does_not_serve_is_refused_at_startup(overrides, refusal):
    with pytest.raises(ValueError, match=refusal):
        landing_mod.index_landing_configured(_config("kv_consumer", **overrides))


def test_an_fp4_block_is_whole_groups_of_64_rows():
    """The reference helper against the byte maps the kernels are documented by."""
    from atom.model_ops.indexer.layout import fp4_cache_byte, fp4_scale_byte
    from atom.model_ops.sparse_indexer_fp4 import (
        fp4_index_block_shapes,
        fp4_index_groups,
    )

    assert fp4_index_block_shapes(128, 128, layout="mfma") == (
        (2, 4, 64, 16),
        (2, 2, 32, 4),
    )
    with pytest.raises(ValueError, match="--block-size 64, got 128"):
        fp4_index_block_shapes(128, 128)
    plane = torch.arange(3 * 2 * 4 * 64 * 16).view(3, 2, 4, 64, 16)
    assert fp4_index_groups(plane, "mfma").shape == (6, 4, 64, 16)
    assert fp4_index_groups(plane, "preshuffle") is plane

    keys = torch.zeros(1, 128, 128)
    keys[0, 70, 36], keys[0, 70, 0] = 6.0, 1.5  # chunk 1 packed byte 18; chunk 0
    data, scales = fp4_index_pages(fp8_index_pages(keys, INDEX_DIM), BLOCK)
    assert data[0, fp4_cache_byte(70, 18)] == 7 and data[0].count_nonzero() == 2
    assert scales[0, fp4_scale_byte(70, 1)] == 127
    assert scales[0, fp4_scale_byte(70, 0)] == 125  # 1.5 = 6 x 2^-2


FP4 = {"index_cache_dtype": "fp4", "index_cache_layout": "mfma"}


def _fp4_stages(monkeypatch):
    return [
        _side(monkeypatch, "kv_producer", SOURCE_BLOCKS, stage, seed=stage + 1, **FP4)
        for stage in range(2)
    ]


def test_an_fp4_prefill_sends_both_planes_to_an_fp4_decode(monkeypatch):
    """Without the landing, an FP4 PP prefill's pages reach an FP4 decode as
    they are: latent rows, packed keys and e8m0 scales, each stage's layers
    into their own rows. No other block changes."""
    monkeypatch.setenv("ATOM_PD_INDEX_FP4", "0")
    stages = _fp4_stages(monkeypatch)
    decode = _side(monkeypatch, "kv_consumer", DECODE_BLOCKS, seed=9, **FP4)
    assert decode.tensors.index_landing is None
    conn, before = _connector(decode), _planes(decode)
    source, blocks = [7, 2, 3, 8], [5, 11, 0, 6]
    _start(conn, r0=_receive("r0", source, blocks))
    (requests,) = conn.posted
    assert "dst_index_page_ids" not in requests[0]
    for rank, stage in enumerate(stages):
        assert _send(_connector(stage, rank), requests[rank], source, [1, 2])
        _done(conn, requests[rank], rank)
    assert conn.done_recving == {"r0"} and not conn.failed_recving

    planes = _planes(decode)
    for layer, stage in enumerate(stages):
        for name, got in zip(("kv", "index", "index_scale"), planes):
            assert torch.equal(got[layer, blocks], stage.kv_pool.layer(name, 0)[source])
    others = [b for b in range(DECODE_BLOCKS) if b not in blocks]
    for now, was in zip(planes, before):
        assert torch.equal(now[:, others], was[:, others])


@pytest.mark.parametrize("landing", ["0", "1"])
def test_an_fp4_prefill_and_a_decode_of_another_index_do_not_pair(monkeypatch, landing):
    """An FP8 decode, or one that lands FP8 pages, takes no FP4 pages: the
    transfer fails, and the decode's pages stay as they were."""
    monkeypatch.setenv("ATOM_PD_INDEX_FP4", landing)
    stages = _fp4_stages(monkeypatch)
    decode = _side(
        monkeypatch,
        "kv_consumer",
        DECODE_BLOCKS,
        seed=9,
        **(
            {}
            if landing == "1"
            else {"index_cache_dtype": "fp8", "index_cache_layout": None}
        ),
    )
    conn = _connector(decode)
    before = [
        decode.kv_pool.field(name).clone() for name, _ in decode.kv_pool._views.items()
    ]
    _start(conn, r0=_receive("r0", [7, 2], [5, 11]))
    (requests,) = conn.posted
    for rank, stage in enumerate(stages):
        assert not _send(_connector(stage, rank), requests[rank], [7, 2], [2])
    after = [decode.kv_pool.field(name) for name, _ in decode.kv_pool._views.items()]
    for now, was in zip(after, before):
        assert torch.equal(now, was)


@pytest.mark.parametrize(
    ("transfer", "dcp", "travels"),
    [
        (None, 1, False),  # nothing reads the region map
        ({"kv_connector": "mooncake", "kv_role": "kv_producer"}, 1, True),
        ({"kv_connector": "mooncake", "kv_role": "kv_consumer"}, 1, True),
        ({"kv_connector": "mooncake", "kv_role": "kv_consumer"}, 8, False),
        ({"kv_connector": "moriio", "kv_role": "kv_producer"}, 1, False),
        ({"kv_connector": "lmcache_mp"}, 8, True),
        (
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                    {"kv_connector": "lmcache_mp"},
                ],
            },
            1,
            True,
        ),
    ],
)
def test_which_transports_carry_an_fp4_index_as_it_is(transfer, dcp, travels):
    config = _config(
        "kv_producer",
        kv_transfer_config=transfer,
        decode_context_parallel_size=dcp,
        **FP4,
    )
    assert landing_mod.fp4_index_planes_travel(config) is travels
