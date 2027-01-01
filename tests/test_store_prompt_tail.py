# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``ATOM_STORE_PROMPT_TAIL`` on CPU: a prompt-end anchor between two Store chunk
boundaries, its tail object, and the next turn resuming there.

Block manager: the anchor stays on its hash block where the chunk holding it
runs past the prompt, and a joint load resumes at a hit that ends in a tail.
Scheduler and worker (the fakes of `test_mooncake_store_offload`): the tail is
saved under a key of its own, found by a lookup, renewed and loaded whole.
"""

# Pytest discovers these imported fixtures by their original names.
# ruff: noqa: F811

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_mooncake_store_offload import (  # noqa: F401  # fixtures
    BLOCK,
    CHUNK,
    MASTER,
    NAMESPACE,
    FakeInPlaceCodec,
    _completed_match,
    _config,
    _extra,
    _load_req,
    _page_pattern,
    _save_req,
    _seq,
    _synthetic_stream_operation_completion,
    aiter_arch,
    cluster,
    make_in_place_worker,
    make_worker,
)
from test_mooncake_store_state_tier import k3_worker  # noqa: F401  # fixture
from test_state_checkpoint import TestPagedCopyCheckpoint
from test_state_checkpoint import TestPromptEndAnchorTemplateMargin as _GridBase

from atom.kv_transfer.disaggregation.types import LoadOperationId, SaveOperationId
from atom.kv_transfer.offload.kv_store.scheduler import (
    load_chunk_hashes,
    prompt_chunk_hashes,
    tail_chunk_hashes,
)
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mooncake_store import keys
from atom.kv_transfer.offload.mooncake_store import state_tier as store_k3
from atom.model_engine import state_offload
from atom.model_engine.prefix_hash import chained_block_hashes
from atom.model_engine.sequence import OffloadJointRecord, Sequence

LAYOUT_ID = "kda:test-layout"

# ── Block manager ───────────────────────────────────────────────────────────


class TestTailAnchor(_GridBase):
    """Hash block 16, Store chunk 64: a tail is 16, 32 or 48 tokens."""

    def _tail_bm(self):
        bm = self._grid_bm()
        bm.keep_anchor_in_tail(self.CHUNK)
        return bm

    def _anchor(self, bm, length):
        seq = Sequence(self._fresh(length), self.BLOCK, has_per_req_cache=True)
        bm.can_allocate(seq)
        return seq.checkpoint_end_pos

    @pytest.mark.parametrize("length", [64 + 17, 64 + 33, 64 + 49, 128 + 17, 192 + 40])
    def test_an_anchor_in_the_prompts_last_chunk_keeps_its_hash_block(self, length):
        floored = self._anchor(self._grid_bm(), length)
        kept = self._anchor(self._tail_bm(), length)
        assert kept == (length - 1) // self.BLOCK * self.BLOCK  # the last block start
        assert kept % self.CHUNK and floored == kept // self.CHUNK * self.CHUNK

    def test_an_anchor_in_a_chunk_the_prompt_fills_is_floored(self):
        """That chunk is saved whole, and a next turn that differs inside it
        has no tail there: the anchor goes where a whole chunk restores it."""
        bm = self._tail_bm()
        bm.min_final_prefill_rows = 2 * self.BLOCK  # anchor 2 blocks back
        # 128 tokens: the anchor at 96 is inside chunk [64, 128), all prompt.
        assert self._anchor(bm, 128) == 64

    def test_on_the_grid_and_under_one_chunk_nothing_changes(self):
        bm = self._tail_bm()
        assert self._anchor(bm, 129) == 128
        assert self._anchor(bm, 50) == 48

    def test_the_next_turn_resumes_at_the_tail_anchor_from_hbm(self):
        bm = self._tail_bm()
        t1 = self._prompt([], 7 * self.BLOCK + 5)
        _, anchor = self._run_turn(bm, t1)
        resumed, _ = self._run_turn(bm, t1 + self._fresh(80))
        assert anchor == resumed == 112 and anchor % self.CHUNK
        assert self.forwards == 4  # two a turn, no demand cut

    def test_the_routing_credit_keeps_the_chunk_grid(self):
        """DP routing credits a tail resume under one chunk low, as before."""
        assert self._tail_bm().prefix_resume.anchor_grid_tokens == self.CHUNK

    def _evicted(self, bm, t1):
        """Run `t1`, then drop its KV and anchor from HBM; the Store holds the
        anchor's image. Returns the anchor."""
        seq = Sequence(t1, self.BLOCK, has_per_req_cache=True)
        bm.allocate(seq, bm.can_allocate(seq))
        anchor = seq.checkpoint_end_pos
        bm.hash_blocks(seq, anchor)
        seq.num_cached_tokens = anchor
        bm.take_state_maintenance_ops()
        bm.complete_previous_state_batch()
        h = bm._chain_to(seq, [], anchor // self.BLOCK)[-1]
        assert bm.paged_state_checkpoints.contains(h), "precondition: kept"
        victim = seq.block_table[1]
        bm.deallocate(seq)
        TestPagedCopyCheckpoint._break_the_kv_chain_at(bm, victim)
        bm.paged_state_checkpoints.unindex(h)
        index = TestPagedCopyCheckpoint._TierIndex(h)
        bm.state_offload = index
        bm.paged_state_checkpoints.attach_offload(index)
        return anchor

    @pytest.mark.parametrize("tail", [True, False])
    def test_a_joint_load_resumes_at_a_hit_ending_in_a_tail(self, tail):
        """The KV leg loads the tail's chunk-sized object and the request claims
        the anchor. Without the tail the hit floors to the chunk below, which
        holds no image."""
        bm = self._tail_bm()
        t1 = self._prompt([], 7 * self.BLOCK + 5)
        anchor = self._evicted(bm, t1)
        assert anchor == 112
        nxt = Sequence(t1 + self._fresh(80), self.BLOCK, has_per_req_cache=True)
        nxt.offload_joint.kv_prefix_tokens = anchor
        nxt.offload_joint.kv_tail_end = anchor if tail else 0
        bm.can_allocate(nxt)
        joint = nxt.offload_joint
        if tail:
            assert (joint.boundary_tokens, joint.kv_tokens) == (112, 128)
            assert bm.state_tier_boundaries == 1
        else:
            assert joint.boundary_tokens == 0
            assert bm.joint_skips.get("no_rung_above_hbm") == 1

    def test_a_tail_end_other_than_the_hit_is_not_trusted(self):
        bm = self._tail_bm()
        t1 = self._prompt([], 7 * self.BLOCK + 5)
        anchor = self._evicted(bm, t1)
        nxt = Sequence(t1 + self._fresh(80), self.BLOCK, has_per_req_cache=True)
        nxt.offload_joint.kv_prefix_tokens = anchor
        nxt.offload_joint.kv_tail_end = anchor - self.BLOCK  # a stale answer
        bm.can_allocate(nxt)
        assert nxt.offload_joint.boundary_tokens == 0


for _name in [n for n in vars(_GridBase) if n.startswith("test_")]:
    setattr(TestTailAnchor, _name, None)


# ── Scheduler: save, lookup, renewal, load ──────────────────────────────────


def _k3_config(chunk=CHUNK, **fields):
    return _config(
        "offload",
        extra=_extra(chunk_tokens=chunk),
        hf_config=SimpleNamespace(num_hidden_layers=4, model_type="kimi_linear"),
        offload_min_load_tokens=0,
        **fields,
    )


@pytest.fixture
def tail_scheduler(cluster, monkeypatch):
    """A K3 Store scheduler bound with ``ATOM_STORE_PROMPT_TAIL`` on."""
    monkeypatch.setenv("ATOM_STORE_PROMPT_TAIL", "1")
    built = []

    def build(chunk=CHUNK, probe=True):
        scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(chunk))
        index = state_offload.StateOffloadIndex(can_load=True, can_store=True)
        spec = SimpleNamespace(layout_id=LAYOUT_ID, pipeline_holders=())
        kept = []
        scheduler.bind_block_manager(
            SimpleNamespace(
                paged_state_checkpoints=SimpleNamespace(
                    store=SimpleNamespace(spec=spec)
                ),
                state_offload=index if probe else None,
                hash_block_size=BLOCK,
                keep_anchor_in_tail=kept.append,
                prefix_hash_chain=lambda seq, _hashes, blocks: chained_block_hashes(
                    seq.token_ids, BLOCK, 0, blocks, seq.cache_seed
                ),
            )
        )
        scheduler.kept = kept
        built.append(scheduler)
        return scheduler

    yield build
    for scheduler in built:
        scheduler.close()


def _tail_seq(seq_id, num_prompt, *, anchor=0, offset=0, cached=0):
    seq = _seq(
        seq_id,
        num_prompt,
        offset=offset,
        cached=cached,
        num_tokens=num_prompt,
        cache_seed=-1,
        checkpoint_end_pos=anchor,
    )
    seq.offload_joint = OffloadJointRecord()
    return seq


def _put(cluster, scheduler, hashes, indices, ranks=(0,), world=1):
    objects = cluster.objects.setdefault(MASTER, {})
    for rank in ranks:
        for index in indices:
            [key] = keys.chunk_keys(
                scheduler._namespace, rank, world, hashes, index, index + 1
            )
            objects[key] = b"kv"


def test_the_switch_binds_the_block_manager_and_the_lookup(tail_scheduler, monkeypatch):
    scheduler = tail_scheduler()
    assert scheduler._prompt_tail and scheduler.kept == [CHUNK]
    assert scheduler._lookup_client.backend.prompt_tail_block == BLOCK
    monkeypatch.delenv("ATOM_STORE_PROMPT_TAIL")
    off = tail_scheduler()
    assert not off._prompt_tail and off.kept == []
    assert off._lookup_client.backend.prompt_tail_block == 0


def test_a_tail_key_is_no_chunk_key_and_names_its_length():
    link = bytes(keys.DIGEST_BYTES)
    tokens = list(range(8))
    digests = {keys.tail_digest(link, tokens[:n]) for n in (4, 8)}
    assert len(digests) == 2
    assert keys.chunk_hash_chain(tokens, 8) not in digests


def test_a_request_saves_its_tail_once_it_is_computed(tail_scheduler):
    """Chunk 16: a 41-token prompt anchored at 36 saves chunks 0-1 and the tail
    [32, 36) as the object of chunk 2, which runs past the prompt: the object
    holds the tail's one block alone, so no block past the prompt is named."""
    scheduler = tail_scheduler(chunk=16)
    seq = _tail_seq(1, 41, anchor=36, cached=35)
    assert scheduler._prompt_tail_end(seq) == 36
    assert scheduler._save_frontier(seq) == 32  # the tail is not computed yet
    seq.num_cached_tokens = 36
    assert scheduler._save_frontier(seq) == 48
    request = scheduler._build_save_request(
        seq, 0, 48, SaveOperationId(1, 0), list(seq.block_table), True
    )
    assert request.chunk_hashes == tail_chunk_hashes(seq, 16, 36)
    assert request.chunk_hashes[:32] == prompt_chunk_hashes(seq, 16)[:32]
    assert request.block_ids == list(range(11)) and request.tail_tokens == 4
    whole = scheduler._build_save_request(
        seq, 0, 32, SaveOperationId(1, 1), list(seq.block_table), False
    )
    assert whole.tail_tokens == 0


@pytest.mark.parametrize(
    ("num_prompt", "anchor"),
    [(48, 36), (41, 32), (41, 12), (41, 0)],
    ids=["prompt_fills_the_chunk", "on_the_grid", "under_one_chunk", "no_anchor"],
)
def test_no_tail_where_a_chunk_or_nothing_holds_the_anchor(
    tail_scheduler, num_prompt, anchor
):
    scheduler = tail_scheduler(chunk=16)
    seq = _tail_seq(1, num_prompt, anchor=anchor, cached=num_prompt)
    assert scheduler._prompt_tail_end(seq) == 0
    assert scheduler._save_frontier(seq) == num_prompt // 16 * 16


def test_with_the_switch_off_a_request_saves_whole_chunks(cluster, monkeypatch):
    monkeypatch.delenv("ATOM_STORE_PROMPT_TAIL", raising=False)
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(16))
    try:
        seq = _tail_seq(1, 41, anchor=36, cached=41)
        assert scheduler._save_frontier(seq) == 32
    finally:
        scheduler.close()


def test_a_lookup_extends_the_hit_by_the_deepest_tail(cluster, tail_scheduler):
    """Chunk 16: the previous prompt left chunks 0-1 and tails of 4 and 12 in
    chunk 2; the next turn resends it and goes on."""
    scheduler = tail_scheduler(chunk=16)
    nxt = _tail_seq(2, 60)
    _put(cluster, scheduler, prompt_chunk_hashes(nxt, 16), [0, 1])
    assert _completed_match(scheduler, nxt) == (32, True)
    for end in (36, 44):
        _put(cluster, scheduler, tail_chunk_hashes(nxt, 16, end), [2])
    again = _tail_seq(3, 60)
    assert _completed_match(scheduler, again) == (44, True)
    assert again.offload_joint.kv_tail_end == 44
    backend = scheduler._lookup_client.backend
    assert (backend.tail_hits, backend.tail_tokens) == (1, 12)


def test_a_tail_is_asked_only_inside_the_prompt_and_past_chunk_zero(
    cluster, tail_scheduler
):
    scheduler = tail_scheduler(chunk=16)
    backend = scheduler._lookup_client.backend
    # The prompt ends at 37: of the tails 36, 40 and 44 only 36 is short of it.
    seq = _tail_seq(1, 37)
    _put(cluster, scheduler, prompt_chunk_hashes(seq, 16), [0, 1])
    for end in (36, 40):
        _put(cluster, scheduler, tail_chunk_hashes(seq, 16, end), [2])
    assert _completed_match(scheduler, seq) == (36, True)
    # A hit of no whole chunk asks for no tail.
    cold = _tail_seq(2, 40, offset=500)
    asked = backend.tail_probes
    assert _completed_match(scheduler, cold) == (0, False)
    assert backend.tail_probes == asked


def test_a_tail_one_rank_lacks_is_no_hit(cluster, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_PROMPT_TAIL", "1")
    scheduler = store_k3.MooncakeStoreStateScheduler(_k3_config(16, pp=2))
    try:
        backend = scheduler._lookup_client.backend
        backend.prompt_tail_block = BLOCK
        scheduler._prompt_tail = True
        seq = _tail_seq(1, 60)
        _put(cluster, scheduler, prompt_chunk_hashes(seq, 16), [0, 1], (0, 1), 2)
        tails = tail_chunk_hashes(seq, 16, 40)
        _put(cluster, scheduler, tails, [2], (0,), 2)
        assert backend.lookup(seq, "1") == 32
        _put(cluster, scheduler, tails, [2], (1,), 2)
        assert backend.lookup(seq, "2") == 40
    finally:
        scheduler.close()


def test_an_evicted_tail_falls_back_to_the_chunk_floor(cluster, tail_scheduler):
    scheduler = tail_scheduler()
    seq = _tail_seq(1, 30)
    _put(cluster, scheduler, prompt_chunk_hashes(seq, CHUNK), [0, 1])
    tails = tail_chunk_hashes(seq, CHUNK, 20)
    _put(cluster, scheduler, tails, [2])
    assert scheduler._lookup_client.backend.lookup(seq, "1") == 20
    [tail_key] = keys.chunk_keys(scheduler._namespace, 0, 1, tails, 2, 3)
    del cluster.objects[MASTER][tail_key]
    assert scheduler._lookup_client.backend.lookup(seq, "2") == 16


def test_the_image_at_a_tail_end_is_found_with_it(cluster, tail_scheduler):
    scheduler = tail_scheduler()
    backend = scheduler._lookup_client.backend
    seq = _tail_seq(1, 30)
    _put(cluster, scheduler, prompt_chunk_hashes(seq, CHUNK), [0, 1])
    _put(cluster, scheduler, tail_chunk_hashes(seq, CHUNK, 20), [2])
    [h], image_keys, _ = backend.image_probe.keys_at(seq, [20])
    cluster.objects[MASTER].update(dict.fromkeys(image_keys, b"img"))
    assert backend.lookup(seq, "1") == 20
    assert backend.take_found_images("1") == [h]


def test_a_lookup_also_asks_for_the_images_at_tails_the_hit_has_passed(tail_scheduler):
    """Those the engine knows of: their leases are renewed and their residency
    confirmed by every prompt that passes them, as at a chunk boundary."""
    scheduler = tail_scheduler()
    probe = scheduler._lookup_client.backend.image_probe
    seq = _tail_seq(1, 60)
    chain = chained_block_hashes(seq.token_ids, BLOCK, 0, 14, -1)
    grid = chain[1::2]
    assert probe.keys(seq)[0] == grid
    scheduler._block_manager.state_offload.note_stored(chain[4])  # at 20 tokens
    hashes, image_keys = probe.keys(seq)
    assert hashes == [*grid[:2], chain[4], *grid[2:]] and len(image_keys) == len(hashes)
    probe.skip = {chain[4]: None}  # superseded: asked for no more
    assert probe.keys(seq)[0] == grid


def test_a_tail_hit_is_answered_as_it_is_and_forgotten_on_the_next_answer(
    cluster, tail_scheduler
):
    scheduler = tail_scheduler()
    seq = _tail_seq(1, 30)
    _put(cluster, scheduler, prompt_chunk_hashes(seq, CHUNK), [0, 1])
    _put(cluster, scheduler, tail_chunk_hashes(seq, CHUNK, 20), [2])
    assert _completed_match(scheduler, seq) == (20, True)
    assert seq.offload_joint.kv_tail_end == 20
    assert scheduler._load_specs["1"].lmcache_cached_tokens == 20
    # A later answer covered by HBM sets no tail.
    seq.num_cached_tokens = 24
    scheduler._forget_tier_hit("1")
    scheduler._lookup_results.pop("1", None)
    assert _completed_match(scheduler, seq) == (0, False)
    assert seq.offload_joint.kv_tail_end == 0


def _joint_tail_load(scheduler, seq, *, start, boundary, tail_end):
    """A joint load `can_allocate` aimed at `boundary` inside the tail's chunk."""
    chunk = scheduler.chunk_size
    seq.num_cached_tokens = start
    joint = seq.offload_joint
    joint.kv_prefix_tokens = joint.kv_tail_end = tail_end
    joint.boundary_tokens = boundary
    joint.kv_tokens = -(-boundary // chunk) * chunk
    joint.claim_tokens = start
    seq.has_per_req_cache = True
    return LoadSpec(hbm_cached_tokens=start, lmcache_cached_tokens=tail_end)


@pytest.mark.parametrize("tail", [True, False])
def test_the_kv_leg_loads_the_tails_chunk_and_claims_the_boundary(tail_scheduler, tail):
    scheduler = tail_scheduler()
    seq = _tail_seq(1, 21)  # an identical resend: the tail's chunk passes it
    ls = _joint_tail_load(scheduler, seq, start=8, boundary=20, tail_end=20)
    if not tail:
        seq.offload_joint.kv_tail_end = 0
    decision = scheduler._decide_load_after_alloc(seq, ls)
    if not tail:
        assert decision[:2] == (False, "joint_boundary_above_lookup")
        return
    assert decision[:2] == (True, "joint_state_and_kv")
    assert (ls.hbm_cached_tokens, ls.lmcache_cached_tokens) == (8, 24)
    assert scheduler._claim_after_load(seq, 8, 24) == 20
    request = scheduler._build_load_request(seq, ls, LoadOperationId(1, 0), 24)
    assert request.chunk_hashes == tail_chunk_hashes(seq, CHUNK, 20)
    assert request.block_ids == list(seq.block_table) and request.tail_tokens == 4


def test_a_load_names_the_tail_and_only_the_prompts_blocks(tail_scheduler):
    scheduler = tail_scheduler(chunk=16)
    seq = _tail_seq(1, 37)  # 10 blocks; the tail's chunk ends at 48
    ls = _joint_tail_load(scheduler, seq, start=16, boundary=36, tail_end=36)
    assert scheduler._decide_load_after_alloc(seq, ls)[0]
    request = scheduler._build_load_request(seq, ls, LoadOperationId(1, 0), 48)
    assert request.block_ids == list(range(10)) and request.tail_tokens == 4
    # A load short of the tail's chunk names no tail.
    plain = scheduler._build_load_request(seq, ls, LoadOperationId(1, 1), 32)
    assert plain.chunk_hashes == prompt_chunk_hashes(seq, 16)[:32]
    assert plain.tail_tokens == 0


def test_a_renewal_renews_the_tails_object(cluster, tail_scheduler):
    scheduler = tail_scheduler()
    backend = scheduler._lookup_client.backend
    seq = _tail_seq(1, 30)
    seq.offload_joint.kv_tail_end = 20
    tails = tail_chunk_hashes(seq, CHUNK, 20)
    assert load_chunk_hashes(seq, CHUNK) == tails
    _put(cluster, scheduler, tails, [0, 1, 2])
    assert backend.renew(seq, 0, 24) == 3
    assert backend.renew_key_snapshot(seq, 0, 24) == tuple(
        keys.chunk_keys(scheduler._namespace, 0, 1, tails, 0, 3)
    )


# ── Worker: the tail round trip, its group, a lost tail ─────────────────────


def _tail_round_trip(cluster, make_worker, tail_scheduler, *, lose_tail=False):
    scheduler = tail_scheduler()
    worker, gpu = make_worker(namespace=scheduler._namespace)
    # The first turn: 21 tokens in blocks 0-5, anchored at 20.
    first = _tail_seq(1, 21, anchor=20, cached=21)
    aligned = scheduler._save_frontier(first)
    assert aligned == 24
    save = scheduler._build_save_request(
        first, 0, aligned, SaveOperationId(1, 0), list(first.block_table), True
    )
    worker._do_save_req(save)
    assert worker.get_finished().finished_saving == {save.save_operation}
    [tail_key] = keys.chunk_keys(scheduler._namespace, 0, 1, save.chunk_hashes, 2, 3)
    if lose_tail:
        del cluster.objects[MASTER][tail_key]
    # The next turn resends it and goes on, into blocks 100-107.
    nxt = _tail_seq(2, 30)
    nxt.block_table = list(range(100, 108))
    matched = _completed_match(scheduler, nxt)
    if lose_tail:
        assert matched == (16, True)
        ls = _joint_tail_load(scheduler, nxt, start=0, boundary=20, tail_end=20)
    else:
        assert matched == (20, True) and nxt.offload_joint.kv_tail_end == 20
        ls = _joint_tail_load(scheduler, nxt, start=0, boundary=20, tail_end=20)
    assert scheduler._decide_load_after_alloc(nxt, ls)[0]
    load = scheduler._build_load_request(nxt, ls, LoadOperationId(2, 0), 24)
    worker._do_load_req(load)
    return worker, gpu, save, load, tail_key


def test_a_tail_round_trips_into_the_next_turns_blocks(
    cluster, make_worker, tail_scheduler
):
    worker, gpu, save, load, tail_key = _tail_round_trip(
        cluster, make_worker, tail_scheduler
    )
    assert worker.get_finished().finished_loading == {load.load_operation}
    # Tokens [0, 20) are the first turn's blocks 0-4; block 105, past the
    # tail, is not written.
    assert [gpu.kv[b] for b in range(100, 105)] == [gpu.pattern(b) for b in range(5)]
    assert 105 not in gpu.kv
    assert save.tail_tokens == load.tail_tokens == 4
    # The tail is grouped alone, so the master evicts it whole across ranks
    # and apart from any chunk.
    tail_digest = keys.chunk_digest(save.chunk_hashes, 2)
    assert cluster.groups[MASTER][tail_key] == keys.chunk_group_id(
        worker._namespace, tail_digest
    )
    assert tail_digest not in prompt_chunk_hashes(_tail_seq(3, 30), CHUNK)


def test_a_tail_lost_before_its_load_fails_the_load(
    cluster, make_worker, tail_scheduler
):
    worker, _gpu, _save, load, _key = _tail_round_trip(
        cluster, make_worker, tail_scheduler, lose_tail=True
    )
    assert worker.get_finished().failed_loading == {load.load_operation}


class _OneBlockOnceCodec(FakeInPlaceCodec):
    """The dense codec refuses a block named twice in one copy."""

    def prepare_block_id_groups(self, groups, *, device, stream):
        flat = [b for g in groups for chunk in g for b in chunk]
        assert len(set(flat)) == len(flat), "duplicate block ids"
        return super().prepare_block_id_groups(groups, device=device, stream=stream)


def test_in_place_a_tail_is_packed_and_unpacked_alone(cluster, make_in_place_worker):
    """The tail's chunk is a window of its own, its group the tail's blocks:
    saved first (highest), loaded last, and nothing past the tail touched."""
    worker, gpu, codec, _stream = make_in_place_worker(
        save_slots=8, load_slots=8, codec=_OneBlockOnceCodec()
    )
    hashes = keys.chunk_hash_chain(list(range(24)), CHUNK)  # stand-in digests
    save = _save_req(60, 24)
    save.chunk_hashes, save.block_ids, save.tail_tokens = hashes, list(range(5)), 4
    worker._do_save_req(save)
    assert worker.get_finished().finished_saving == {save.save_operation}
    packs = [call[1] for call in codec.calls if call[0] == "pack"]
    assert packs == [[4], [0, 1, 2, 3]]
    [tail_key] = keys.chunk_keys(NAMESPACE, 0, 1, hashes, 2, 3)
    assert cluster.objects[MASTER][tail_key][: len(_page_pattern(4))] == _page_pattern(
        4
    )
    assert gpu.calls == []

    codec.calls.clear()
    load = _load_req(60, hbm=0, lmc=24, block_ids=list(range(100, 105)))
    load.chunk_hashes, load.tail_tokens = hashes, 4
    worker._do_load_req(load)
    assert worker.get_finished().finished_loading == {load.load_operation}
    unpacks = [call[1] for call in codec.calls if call[0] == "unpack"]
    assert unpacks == [[100, 101, 102, 103], [104]]
    assert [codec.kv[100 + b] for b in range(5)] == [_page_pattern(b) for b in range(5)]


# ── Tails leave with their anchor's image; the tail ask pauses no pool ─────


@pytest.mark.parametrize("asks_again", [True, False])
def test_a_tail_is_dropped_with_its_anchor_image(tail_scheduler, asks_again):
    scheduler = tail_scheduler(chunk=16)
    scheduler._asks_drops_again = asks_again
    seq = _tail_seq(1, 41, anchor=36, cached=41)
    save = scheduler._build_save_request(
        seq, 0, 48, SaveOperationId(1, 0), list(seq.block_table), True
    )
    digest = keys.chunk_digest(save.chunk_hashes, 2)
    anchor = chained_block_hashes(seq.token_ids, BLOCK, 0, 9, -1)[-1]
    scheduler.enqueue_state_drops([anchor + 1])  # another image: no tail
    assert scheduler.build_connector_meta().tail_drops == []
    scheduler.enqueue_state_drops([anchor])
    meta = scheduler.build_connector_meta()
    assert meta.tail_drops == [digest]
    assert anchor in (meta.state_removes if asks_again else meta.state_drops)
    scheduler.enqueue_state_drops([anchor])  # dropped once
    assert scheduler.build_connector_meta().tail_drops == []


def test_a_worker_removes_its_rank_of_a_dropped_tail(k3_worker):
    worker, _backend, store = k3_worker()
    worker._rank, worker._world = 0, 1
    digest = keys.tail_digest(bytes(keys.DIGEST_BYTES), [1, 2, 3, 4])
    other = keys.tail_digest(bytes(keys.DIGEST_BYTES), [1, 2, 3, 5])
    tail_key, other_key = (
        keys.rank_key_prefix(worker._namespace, 0, 1) + d.hex() for d in (digest, other)
    )
    store.objects.update({tail_key: b"t", other_key: b"o"})
    worker._drop_tails(SimpleNamespace(tail_drops=[digest]))
    worker._touch_executor.submit(lambda: None).result(timeout=5)
    assert tail_key not in store.objects and other_key in store.objects
    assert ("batch_remove", [tail_key], False) in store.calls
    worker._drop_tails(SimpleNamespace())  # a step without any


def test_a_pool_failing_the_tail_ask_is_not_paused(
    cluster, tail_scheduler, monkeypatch
):
    scheduler = tail_scheduler()
    backend = scheduler._lookup_client.backend
    seq = _tail_seq(1, 30)
    _put(cluster, scheduler, prompt_chunk_hashes(seq, CHUNK), [0, 1])
    _put(cluster, scheduler, tail_chunk_hashes(seq, CHUNK, 20), [2])
    ask = backend._ask
    calls = []

    def failing_second(keys_, chunks, pools=None):
        calls.append(len(keys_))
        if len(calls) == 2:  # the tail ask: the pool fails and is paused
            for pool in backend._pools:
                pool.paused_until = 1e18
            return None
        return ask(keys_, chunks, pools)

    monkeypatch.setattr(backend, "_ask", failing_second)
    assert backend.lookup(seq, "1") == 16
    assert all(pool.paused_until < 1e18 for pool in backend._pools)
