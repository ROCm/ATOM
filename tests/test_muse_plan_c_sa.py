# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the draft ring (DFlash2's window kept as per-request rings), the Mooncake Store's state tier and Muse Spark's hybrid KV layout
(model_engine/swa_window.py, the block-64 fp8 layout the SWA window pool runs with) together: that no one of them turns another
off, the connector classes that carry both, the boundary a tail is kept at beside the ring's anchor, and a hit gate that settles the state's
checkpoint and the window at one boundary.
"""

# Pytest discovers these imported fixtures by their original names.

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    aiter_arch,
    cluster,
)
from test_muse_store_state import _muse
from test_muse_swa_window import BS, W, make_bm

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.mooncake_store.config import (
    store_scheduler_class,
    store_state_tier,
    store_worker_class,
)
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateConnector,
    MooncakeStoreStateScheduler,
)
from atom.kv_transfer.offload.mooncake_store.worker import MooncakeStoreOffloadConnector
from atom.kv_transfer.offload.muse_swa import (
    MuseSwaMooncakeConnector,
    MuseSwaScheduler,
    MuseSwaStateConnector,
    MuseSwaStateScheduler,
)
from atom.model_engine.per_request_state import holds_per_request_state
from atom.model_engine.swa_window import swa_hybrid_enabled, swa_hybrid_reason
from atom.spec_decode.draft_window import draft_window, draft_window_refusal


def _muse_hybrid(**fields):
    """Muse Spark with block-64 fp8 KV, the Mooncake Store, the draft ring and the hybrid SWA layout."""
    fields = {
        "kv_cache_dtype": "fp8",
        "kv_cache_block_size": 64,
        "muse_swa_hybrid_kv": True,
        "enable_mixed_prefill_decode": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        **fields,
    }
    config = _muse(ring=None, **fields)
    config.hf_config.layer_types = ["sliding_attention", "full_attention"]
    config.hf_config.sliding_window = 2048
    return config


# ------------------------------------------------------------------------------------------------------------------------ the decisions
def test_the_ring_the_hybrid_layout_and_the_store_do_not_turn_one_another_off():
    config = _muse_hybrid()
    assert draft_window_refusal(config) is None
    ring = draft_window(config)
    assert ring is not None and holds_per_request_state(config)
    # a ring of the scheduler's 64-token blocks: the window, the draft's lookahead (2 x 7), no read page,
    # plus 4 extra blocks so the late prompt-end anchor covers the 256-token chunk grid tail
    assert (ring.block_size, ring.read_page, ring.lookahead) == (64, 0, 14)
    assert ring.extra_blocks == 4
    assert ring.ring_blocks == 37 and ring.ring_tokens == 2368
    assert ring.late_anchor_tokens == 307
    assert ring.late_anchor_tokens >= 256
    assert offcfg.select_offload_layout(config) == "muse"
    assert swa_hybrid_reason(config) is None
    assert store_state_tier(config)


@pytest.mark.parametrize(
    "fields, ring, hybrid",
    [
        ({"muse_swa_hybrid_kv": False}, True, False),
        ({"kv_cache_dtype": "bf16"}, True, False),
        ({"enable_tbo": True}, True, False),
        ({"enable_dp_attention": True}, False, True),
        ({"dspark": SimpleNamespace(draft_window_state=False)}, False, True),
    ],
    ids=["no-hybrid-flag", "bf16", "tbo", "dp-attention", "paged-draft"],
)
def test_each_turns_off_for_its_own_reasons_only(fields, ring, hybrid):
    config = _muse_hybrid(**fields)
    assert holds_per_request_state(config) is ring
    assert swa_hybrid_enabled(config) is hybrid


def test_another_connector_than_the_store_turns_the_hybrid_layout_and_the_ring_off():
    lmcache = _muse_hybrid(
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "offload"}
    )
    assert not swa_hybrid_enabled(lmcache)
    assert not holds_per_request_state(lmcache)


# ------------------------------------------------------------------------------------------------------------------------ the classes
@pytest.mark.parametrize(
    "fields, worker, scheduler",
    [
        ({}, MuseSwaStateConnector, MuseSwaStateScheduler),
        (
            {"dspark": SimpleNamespace(draft_window_state=False)},
            MuseSwaMooncakeConnector,
            MuseSwaScheduler,
        ),
        (
            {"muse_swa_hybrid_kv": False},
            MooncakeStoreStateConnector,
            MooncakeStoreStateScheduler,
        ),
        (
            {
                "muse_swa_hybrid_kv": False,
                "dspark": SimpleNamespace(draft_window_state=False),
            },
            MooncakeStoreOffloadConnector,
            MooncakeStoreOffloadScheduler,
        ),
    ],
    ids=["ring+hybrid", "hybrid", "ring", "neither"],
)
def test_the_store_runs_the_halves_that_apply(fields, worker, scheduler):
    config = _muse_hybrid(**fields)
    assert store_worker_class(config) is worker
    assert store_scheduler_class(config) is scheduler


def test_the_combined_classes_put_the_state_tier_first_then_the_tail_then_the_store():
    for combined, state, tail, store in (
        (
            MuseSwaStateConnector,
            MooncakeStoreStateConnector,
            MuseSwaMooncakeConnector,
            MooncakeStoreOffloadConnector,
        ),
        (
            MuseSwaStateScheduler,
            MooncakeStoreStateScheduler,
            MuseSwaScheduler,
            MooncakeStoreOffloadScheduler,
        ),
    ):
        mro = combined.__mro__
        assert mro.index(state) < mro.index(tail) < mro.index(store)


def test_the_ring_and_the_plain_paged_muse_have_namespaces_of_their_own_under_fp8():
    chunk = SimpleNamespace(chunk_size=256)
    ring = offcfg.build_page_namespace(_muse_hybrid(), chunk, 4)
    paged = offcfg.build_page_namespace(
        _muse_hybrid(dspark=SimpleNamespace(draft_window_state=False)), chunk, 4
    )
    assert ring != paged


# ------------------------------------------------------------------------------------------------------------------------ the tail boundary
def _scheduler():
    scheduler = object.__new__(MuseSwaScheduler)
    scheduler.chunk_size = 256
    scheduler.virtual_block_size = 64
    scheduler._swa_tails = {}
    scheduler._swa_policy = None
    return scheduler


@pytest.mark.parametrize(
    "prompt, boundary",
    [
        (100, 0),  # no full chunk
        (255, 0),
        (
            256,
            0,
        ),  # a prompt that ends on a chunk: its anchor is a block short of it, so no boundary a hit could take is at its end
        (257, 256),
        (320, 256),
        (512, 256),
        (513, 512),
        (1000, 768),
        (1024, 768),
        (1100, 1024),
    ],
)
def test_the_tail_is_kept_at_the_last_full_chunk_short_of_the_prompts_final_block(
    prompt, boundary
):
    seq = SimpleNamespace(num_prompt_tokens=prompt)
    assert _scheduler()._tail_boundary(seq) == boundary


def test_the_late_anchor_leaves_the_store_tail_boundary_at_the_anchor():
    """A prompt whose anchor is filed from the forward running past it keeps
    the same Store tail boundary a cut at the anchor used."""
    from atom.kv_transfer.offload.load_math import anchor_end, anchor_floor

    config = _muse_hybrid()
    ring = draft_window(config)
    assert ring.late_anchor_tokens == 307
    assert ring.late_anchor_tokens >= 256
    # The 256-token Store chunk grid leaves at most a 256-token tail behind
    # the anchor, and the late window covers every one of them.
    for prompt in range(1, 4096):
        anchor = anchor_floor(anchor_end(prompt, 0, 64), 256, 64)
        if anchor:
            assert prompt - anchor <= 256
            assert prompt - anchor <= ring.late_anchor_tokens, prompt
    sched = _scheduler()
    for prompt in (260, 320, 1024, 1100, 4096):
        anchor = anchor_floor(anchor_end(prompt, 0, 64), 256, 64)
        seq = SimpleNamespace(num_prompt_tokens=prompt, swa_tail_anchor=anchor)
        assert sched._tail_boundary(seq) == anchor
        # Without `swa_tail_anchor` (a cut/older path) the same boundary is
        # still the prompt's last full chunk when the anchor is on the chunk grid.
        if anchor and anchor % 64 == 0:
            fallback = SimpleNamespace(num_prompt_tokens=prompt)
            assert sched._tail_boundary(fallback) == anchor


def test_a_joint_load_asks_the_tail_index_for_a_chunk_boundary_only(monkeypatch):
    from atom.kv_transfer.offload import muse_swa

    scheduler = _scheduler()
    digest = b"\x01" * 8
    scheduler._swa_tails = {digest: 0.0}
    monkeypatch.setattr(muse_swa, "prompt_chunk_hashes", lambda seq, chunk: digest * 4)
    monkeypatch.setattr(muse_swa, "DIGEST_BYTES", 8)
    seq = SimpleNamespace()
    assert scheduler._host_window_ok(seq, 256) is True  # chunk 1's digest
    assert scheduler._host_window_ok(seq, 320) is False  # not a chunk boundary
    assert scheduler._host_window_ok(seq, 0) is False
    scheduler._swa_tails = {}
    assert scheduler._host_window_ok(seq, 256) is False


# ------------------------------------------------------------------------------------------------------------------------ the hit gate
def test_the_hit_gate_settles_the_state_and_the_window_at_one_boundary():
    """The state's checkpoints exist at some boundaries, the window at others: the answer is the rightmost boundary both accept."""
    bm = make_bm(blocks=200, swa_pages=64)
    seq = SimpleNamespace(id=1)
    state_ok = {8, 12, 20}
    window_ok = {12, 16, 18}

    class State:
        applying = True

        @classmethod
        def applies(cls, _seq):
            return cls.applying

    bm.state_caches = (State(),)
    bm._gated_hit = lambda s, hit, hashes: max(
        (b for b in state_ok if b <= hit), default=0
    )
    bm.swa.gate = lambda ids, hit, hashes=None: max(
        (b for b in window_ok if b <= hit), default=0
    )
    # the state's gate has settled the hit (20); the window gate lowers it to 18, where the state has no checkpoint: 12, which both accept
    assert bm._swa_gated_hit(seq, [], 20, []) == 12
    assert bm._swa_gated_hit(seq, [], 12, []) == 12
    assert bm._swa_gated_hit(seq, [], 8, []) == 0
    # without a state class applying, one window gate is the answer
    State.applying = False
    assert bm._swa_gated_hit(seq, [], 20, []) == 18


def test_the_window_is_kept_for_the_anchor_of_a_request_with_ring_state():
    bm = make_bm(blocks=200, swa_pages=64)
    prompt = 3 * BS * 4  # 12 blocks, a prompt that ends on a block
    plain = SimpleNamespace(
        num_prompt_tokens=prompt, has_per_req_cache=False, checkpoint_end_pos=0
    )
    ring = SimpleNamespace(
        num_prompt_tokens=prompt,
        has_per_req_cache=True,
        checkpoint_end_pos=prompt - BS,
    )
    unanchored = SimpleNamespace(
        num_prompt_tokens=prompt, has_per_req_cache=True, checkpoint_end_pos=0
    )
    assert bm._swa_prompt_blocks(plain) == prompt // BS
    assert bm._swa_prompt_blocks(ring) == prompt // BS - 1
    assert bm._swa_prompt_blocks(unanchored) == prompt // BS
    assert W // BS == 4  # the test layout's window


# ------------------------------------------------------------------------------------------------------------------------ tails found by key
def test_the_tail_probe_asks_every_rank_for_the_first_object_at_each_boundary():
    from atom.kv_transfer.offload.kv_store.keys import DIGEST_BYTES
    from atom.kv_transfer.offload.muse_swa import StoreTailProbe, tail_keys

    digests = [bytes([i]) * DIGEST_BYTES for i in (1, 2, 3, 4)]
    known, saving = set(digests[:2]), {digests[3]}
    probe = StoreTailProbe("ns", 4, known.__contains__, saving.__contains__)
    asked, keys = probe.keys(b"".join(digests), 4)
    # of the tails this process knows only the last, and none it is saving
    assert asked == digests[1:3]
    assert keys == [
        tail_keys("ns", rank, 4, d, 1)[0] for d in asked for rank in range(4)
    ]
    # a tail is found when every rank has its first object
    codes = [1, 1, 1, 1, 1, 1, 0, 1]
    assert probe.present(asked, codes) == [digests[1]]


def test_the_scheduler_adopts_the_tails_a_lookup_found_into_its_index(monkeypatch):
    from atom.kv_transfer.offload import muse_swa

    scheduler = _scheduler()
    scheduler._swa_policy = None
    scheduler._swa_inflight = set()
    scheduler.swa_stats = {}
    scheduler._swa_tails = muse_swa.OrderedDict()
    known, found = b"\x06" * 16, b"\x07" * 16
    scheduler._swa_tails[known] = 0.0
    scheduler._lookup_client = SimpleNamespace(
        backend=SimpleNamespace(
            take_found_windows=lambda sid: [known, found],
            take_dropped_windows=lambda sid: (),
        )
    )
    scheduler._adopt_found_tails(SimpleNamespace(id=5))
    assert found in scheduler._swa_tails
    assert scheduler.swa_stats["tail_found"] == 1  # the known one is not counted


# ------------------------------------------------------------------------------------------------------------------------ the checkpoint ladder
def test_a_draft_ring_defaults_the_checkpoint_ladder_to_prompt_ends_and_demand():
    """The ring's checkpoint is 21 PAGE units: the default ladder (a rung every 8192 tokens, prefill chunks cut to them) is for models whose state is small."""
    from atom.spec_decode.draft_window import ring_checkpoint_interval

    assert ring_checkpoint_interval(_muse_hybrid(), 8192) == -1
    assert (
        ring_checkpoint_interval(_muse_hybrid(), 16384) == 16384
    )  # the user's own value stays
    assert ring_checkpoint_interval(_muse_hybrid(), 0) == 0
    paged = _muse_hybrid(dspark=SimpleNamespace(draft_window_state=False))
    assert ring_checkpoint_interval(paged, 8192) == 8192


def test_the_combined_classes_keep_the_early_block_release_the_state_tier_turns_off():
    """A finished request's blocks (and SWA window pages) go back at once, only the unsaved suffix is leased: whole-request deferral pins the SWA pool."""
    assert MooncakeStoreStateScheduler._supports_early_block_release is False
    assert MuseSwaStateScheduler._supports_early_block_release is True
    assert MuseSwaStateConnector._supports_early_block_release is True
    assert MuseSwaScheduler._supports_early_block_release is True


def test_a_joint_whose_kv_is_resident_keeps_the_window_chunks_for_its_kv_leg():
    """The plain hit stops short of a boundary whose window pages are gone, though the walk matched its KV: the claim would cover the whole boundary and the KV leg
    be empty (`joint_kv_already_resident`: the request recomputed from token 0). The leg keeps the window's chunks; the prefix below stays shared.
    """
    bm = make_bm(blocks=400, swa_pages=64)
    chunk = 8 * BS  # a chunk of 8 blocks; the test layout's window is 4 blocks
    bm._joint_chunk_tokens = chunk
    bm.state_offload = SimpleNamespace()
    bm.paged_state_checkpoints = SimpleNamespace(contains=lambda h: False)
    bm.host_window_ok = lambda seq, boundary: True
    bm.receives_state_whole = lambda seq: False
    bm._gated_hit = lambda seq, hit, hashes, assume_checkpointed=False: hit
    bm._n_hash_blocks = lambda seq: 40
    bm._chain_to = lambda seq, hashes, blocks: list(range(1000, 1000 + blocks))
    seq = SimpleNamespace(
        id=1,
        has_per_req_cache=True,
        offload_joint=SimpleNamespace(kv_prefix_tokens=24 * BS),
    )
    hashes = list(
        range(1000, 1000 + 24)
    )  # the walk matched 24 blocks: the whole boundary below is resident
    decision = bm._joint_kv_boundary(seq, 2, hashes)
    assert decision.skip_reason is None, decision.skip_reason
    assert decision.boundary_tokens == 24 * BS and decision.kv_tokens == 24 * BS
    assert (
        decision.claim_tokens == 24 * BS - chunk
    )  # the window (4 blocks) rounded up to a chunk
    # a boundary the walk did not reach keeps the plain claim
    decision = bm._joint_kv_boundary(seq, 2, hashes[:16])
    assert decision.claim_tokens == 16 * BS
