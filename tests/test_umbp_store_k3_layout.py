# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's KV leg on UMBP: the MLA rows of each PP stage, on CPU.

K3 at PP8 (``12,13,13,13,12,11,11,8``) holds three MLA layers on every stage
and the five DSpark draft layers beside them on the last; the rest are KDA
layers, whose per-request state rides the state tier, never a KV object. A
128-token MLA row is 73,728 B, so a stage's chunk is 221,184 B (589,824 B on
the last): a whole number of 4 KiB pages, which leaves no padding in a
transfer slot. The rows resume nothing without the state at their boundary,
so they are stored only beside the state tier, and a K3 request loads them
only at a boundary chosen for both legs.
"""

from __future__ import annotations

import array
from types import SimpleNamespace

import pytest
import torch
from kv_store_test_support import engine_config, install_fake_aiter
from test_umbp_store_offload import ADDRESS, FakeServer

from atom.config import KVCacheTensor
from atom.kv_transfer.offload._offload_common import StateOffloadFace
from atom.kv_transfer.offload.kv_store import keys
from atom.kv_transfer.offload.kv_store import pool as pool_mod
from atom.kv_transfer.offload.kv_store.layouts import (
    DENSE_CODEC_ID,
    K3_KV_CODEC_ID,
    STORE_LAYOUTS,
)
from atom.kv_transfer.offload.kv_store.pool import TransferSlotPool
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.umbp_store import client as umbp_client
from atom.kv_transfer.offload.umbp_store import taint
from atom.kv_transfer.offload.umbp_store.config import (
    UMBP_LAYOUTS,
    check_engine_compatibility,
    parse_umbp_store_config,
    store_namespace,
)
from atom.kv_transfer.offload.umbp_store.scheduler import (
    UMBPK3LazyStoreScheduler,
    UMBPK3StoreScheduler,
    make_umbp_store_scheduler,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector
from atom.model_engine.block_pool import BlockPool
from atom.model_engine.sequence import OffloadJointRecord

PARTITION = (12, 13, 13, 13, 12, 11, 11, 8)
LAYERS = sum(PARTITION)  # 93
MLA = {3 + 4 * i for i in range(23)} | {92}  # 3, 7, ..., 91 and 92
DRAFT_LAYERS = 5
ROW = 128 * 576  # one MLA layer's 128-token block, fp8
BLOCK = 4  # the scheduler tests' KV block (kv_store_test_support)


@pytest.fixture(autouse=True)
def _process(monkeypatch):
    install_fake_aiter(monkeypatch)
    monkeypatch.setattr(taint, "_TAINTED", {})
    monkeypatch.setattr(umbp_client, "_RETAINED_CLIENTS", [])
    monkeypatch.setattr(pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, PARTITION)))


@pytest.fixture
def server(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(umbp_client, "_new_umbp_client", server.connect)
    return server


def _extra(**overrides):
    extra = {
        "umbp_store.address": ADDRESS,
        "umbp_store.chunk_tokens": BLOCK,
        "umbp_store.save_policy": "lazy",
        "umbp_store.lookup_threads": 0,
    }
    extra.update({f"umbp_store.{k}": v for k, v in overrides.items()})
    return extra


def _k3_config(role="offload", *, pp=1, block=BLOCK, model="kimi_linear", **settings):
    extra = _extra(**settings)
    config = engine_config(
        "umbp_store",
        extra,
        role,
        pp=pp,
        layers=LAYERS,
        kv_cache_block_size=block,
        max_num_batched_tokens=8 * BLOCK,
    )
    config.hf_config.model_type = model
    return config


def _stage_caches(stage, num_blocks=2):
    """Stage `stage`'s `kv_caches` as K3 registers them: a token-major fp8 MLA
    row per MLA layer (the draft's after the target's on the last stage), a
    per-request-state entry per KDA layer."""
    start = sum(PARTITION[:stage])
    caches = {}
    for layer in range(start, start + PARTITION[stage]):
        if layer in MLA:
            caches[f"layer.{layer}"] = KVCacheTensor(
                layer_num=layer,
                k_cache=torch.zeros((num_blocks * 128, 1, 576), dtype=torch.uint8),
            )
        else:
            kda = KVCacheTensor(
                layer_num=layer, k_cache=torch.zeros((4, 7, 48), dtype=torch.bfloat16)
            )
            kda.per_request_state = True
            caches[f"layer.{layer}"] = kda
    if stage == len(PARTITION) - 1:
        for d in range(DRAFT_LAYERS):
            caches[f"draft.{d}"] = KVCacheTensor(
                layer_num=LAYERS + d,
                k_cache=torch.zeros((num_blocks * 128, 1, 576), dtype=torch.uint8),
            )
    return caches


@pytest.mark.parametrize("stage", range(len(PARTITION)))
def test_a_stage_stores_its_mla_rows_and_skips_its_kda_state(stage):
    caches = _stage_caches(stage)
    codec = STORE_LAYOUTS["kimi_k3"].build(caches, None, 2, True)
    rows = 3 + (DRAFT_LAYERS if stage == len(PARTITION) - 1 else 0)
    assert codec.bytes_per_block == rows * ROW
    assert codec.bytes_per_block == (589_824 if rows == 8 else 221_184)
    assert len(codec._segments) == rows  # no KDA tensor among them


def test_a_k3_chunk_fills_its_transfer_slot_exactly():
    for chunk in (221_184, 589_824):
        client = SimpleNamespace(
            register=lambda ptr, n: None, unregister=lambda p: None
        )
        pool = TransferSlotPool(
            device="cpu",
            chunk_bytes=chunk,
            save_bytes=4 * chunk,
            load_bytes=4 * chunk,
            client=client,
        )
        try:
            assert pool.slot_stride == chunk  # 54 or 144 pages, no padding
            slots = pool.acquire("save", 3)
            assert pool.contiguous_view(slots).numel() == 3 * chunk
            pool.release(slots)
        finally:
            pool.close()


def test_the_rows_alone_are_refused():
    caches = _stage_caches(0)
    with pytest.raises(ValueError, match="only beside its KDA state tier"):
        STORE_LAYOUTS["kimi_k3"].build(caches, None, 2, False)
    with pytest.raises(ValueError, match="only beside its KDA state tier"):
        UMBP_LAYOUTS.build_codec(
            _k3_config(), caches, None, 2, permit_per_request_state=False
        )


def test_the_worker_permits_k3s_state_only_for_k3(server):
    k3 = UMBPStoreOffloadConnector(_k3_config())
    dense = UMBPStoreOffloadConnector(_k3_config(model="llama"))
    try:
        assert k3._permit_per_request_state and not dense._permit_per_request_state
        codec = k3._build_codec(_stage_caches(7), None, 2)
        assert codec.bytes_per_block == 8 * ROW
    finally:
        k3.close()
        dense.close()


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (lambda: _k3_config("kv_producer"), "both store and load"),
        (lambda: _k3_config(save_policy="eager", chunk_tokens=2 * BLOCK), "one chunk"),
        (lambda: _k3_off("enable_prefix_caching", False), "prefix cache"),
        (lambda: _k3_off("state_checkpoint_interval_tokens", 0), "state checkpoints"),
    ],
    ids=["store-only role", "chunk not a block", "no prefix cache", "no checkpoints"],
)
def test_k3_is_refused_where_its_rows_could_never_resume(config, match):
    config = config()
    cfg = parse_umbp_store_config(config.kv_transfer_config)
    with pytest.raises(ValueError, match=match):
        check_engine_compatibility(cfg, config)


def _k3_off(field, value):
    config = _k3_config(save_policy="eager")
    setattr(config, field, value)
    return config


def test_k3_is_accepted_with_its_state_tier():
    for policy in ("lazy", "eager"):
        config = _k3_config(pp=8, save_policy=policy)
        check_engine_compatibility(
            parse_umbp_store_config(config.kv_transfer_config), config
        )


def test_the_namespace_names_k3s_rows_and_the_pp_split(monkeypatch):
    assert UMBP_LAYOUTS.codec_id(_k3_config()) == K3_KV_CODEC_ID != DENSE_CODEC_ID
    k3 = store_namespace(_k3_config(pp=8), BLOCK)
    assert k3 != store_namespace(_k3_config(pp=8, model="llama"), BLOCK)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "11,12,12,12,12,12,12,10")
    assert store_namespace(_k3_config(pp=8), BLOCK) != k3


def test_the_policy_picks_the_k3_scheduler(server):
    lazy = make_umbp_store_scheduler(_k3_config())
    eager = make_umbp_store_scheduler(_k3_config(save_policy="eager"))
    try:
        assert type(lazy) is UMBPK3LazyStoreScheduler
        assert type(eager) is UMBPK3StoreScheduler
        assert isinstance(lazy, StateOffloadFace) and isinstance(
            eager, StateOffloadFace
        )
    finally:
        lazy.close()
        eager.close()


def _prompt(n_blocks):
    return SimpleNamespace(
        id=1,
        token_ids=array.array("i", range(n_blocks * BLOCK)),
        num_prompt_tokens=n_blocks * BLOCK,
        num_cached_tokens=0,
        cache_seed=-1,
    )


def test_a_lazy_k3_lookup_starts_past_the_kv_resident_prefix(server):
    config = _k3_config()
    sched = make_umbp_store_scheduler(config)
    sched.bind_block_manager(
        SimpleNamespace(
            kv=BlockPool(64), enable_prefix_caching=True, hash_block_size=BLOCK
        )
    )
    seq = _prompt(7)
    seq.has_per_req_cache = True
    # HBM holds the KV of blocks [0, 3); the last KDA state either tier can
    # produce is at block 1. The tier holds what HBM evicted: blocks 3..5.
    seq.offload_hbm_probe_tokens = 1 * BLOCK
    seq.num_compressed_hit_blocks = 3
    hashes = keys.chunk_hash_chain(list(seq.token_ids), BLOCK)
    namespace = store_namespace(config, BLOCK)
    for chunk in (3, 4, 5):
        server.at()[keys.chunk_keys(namespace, 0, 1, hashes, chunk, chunk + 1)[0]] = b""
    try:
        assert sched._tier_lookup_start(seq) == 3 * BLOCK
        assert sched._tier_lookup(seq, "1") == 6 * BLOCK
        # Asked from the gated hit, the lookup stops at chunk 1 (in HBM, not
        # in the tier) and no joint boundary could ever be found.
        seq.has_per_req_cache = False
        assert sched._tier_lookup_start(seq) == 1 * BLOCK
        assert sched._tier_lookup(seq, "1") == 0
    finally:
        sched.close()


def test_a_k3_kv_load_needs_a_joint_boundary(server):
    sched = make_umbp_store_scheduler(_k3_config(save_policy="eager"))
    try:
        seq = SimpleNamespace(
            has_per_req_cache=True,
            num_cached_tokens=BLOCK,
            offload_joint=OffloadJointRecord(),
        )
        ls = LoadSpec(hbm_cached_tokens=BLOCK, lmcache_cached_tokens=4 * BLOCK)
        loads, reason, *_ = sched._decide_load_after_alloc(seq, ls)
        assert (loads, reason) == (False, "per_req_cache_state_boundary")
        seq.offload_joint = OffloadJointRecord(
            boundary_tokens=3 * BLOCK, kv_tokens=3 * BLOCK, claim_tokens=2 * BLOCK
        )
        loads, reason, start, end, *_ = sched._decide_load_after_alloc(seq, ls)
        assert (loads, reason, start, end) == (True, "joint_state_and_kv", 8, 12)
        assert sched._claim_after_load(seq, start, end) == 3 * BLOCK
    finally:
        sched.close()
