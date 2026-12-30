# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Race communication layout and launch eligibility without device access."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling import peer_buffer
from atom.model_ops.spec_sampling.verify import race_launch, race_verify
from atom.model_ops.spec_sampling.verify import race_plan as plan
from atom.model_ops.spec_sampling.verify.race_verify import RaceVerifyWork


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_open_race_peers(monkeypatch, tp):
    size = plan.MAX_CTAS * (plan.RACE_STRIPES + 2 * tp) * plan.RACE_WORDS * 8
    group = object()

    def allocate(owner, nbytes, cpu_group, rank, tp_size, device):
        assert (owner, nbytes, cpu_group, rank, tp_size, device) == (
            work,
            size,
            group,
            tp - 1,
            tp,
            "cpu",
        )
        return (
            SimpleNamespace(
                bytes=torch.full((size,), 1, dtype=torch.uint8),
                addresses=torch.arange(tp),
            ),
            None,
        )

    events = []
    monkeypatch.setattr(peer_buffer, "owned_peer_buffer", allocate)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(device))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: events.append(group)
    )
    work = RaceVerifyWork(6, 5, 4096, "cpu", tp - 1, tp)
    work.open_peers(group)
    assert events == ([] if tp == 1 else ["cpu", group])
    assert work.peers.bytes.nbytes == size
    assert not work.peers.bytes.any()
    assert work.peers.peer_bases.numel() == tp
    assert not work.peers.launch_counts.any()
    assert torch.equal(work.peers.peer_bases, torch.arange(tp))
    first, second = (plan.rank_offset(tp, i) for i in (0, 1))
    assert first == plan.MAX_CTAS * plan.RACE_STRIPES * plan.RACE_WORDS * 8
    assert second - first == size - second == plan.MAX_CTAS * tp * plan.RACE_WORDS * 8


@pytest.mark.parametrize("slots_per_req", [2, 4, 6, 32, 33, 64])
def test_groups_cover_all_stripes(slots_per_req):
    for batch_size in (1, 2, 8, 16, 42, 85):
        requests_per_launch, ctas_per_slot = plan.geometry(batch_size, slots_per_req)
        workers = ctas_per_slot * plan.WAVES_PER_CTA
        assert requests_per_launch * slots_per_req * ctas_per_slot <= plan.MAX_CTAS
        assert requests_per_launch > 0 and plan.RACE_STRIPES % workers == 0
        assert sorted(
            w + j * workers
            for w in range(workers)
            for j in range(plan.RACE_STRIPES // workers)
        ) == list(range(plan.RACE_STRIPES))


def test_markov_without_peer_payload_needs_no_mapping():
    peers = peer_buffer.open_sample_peers(None, 0, None, 0, 1, "cpu")
    assert peers.bytes.numel() == 0
    assert peers.peer_bases.tolist() == [0]
    assert peers.launch_counts.tolist() == [0, 0]


@pytest.mark.parametrize("slots_per_req", range(2, plan.SLOTS + 1))
def test_cta_counts_cover_whole_batches_and_chunked_launches(slots_per_req):
    for capacity in (1, 3, plan.MAX_CTAS):
        observed = {
            plan.geometry(n, slots_per_req).ctas_per_slot
            for n in range(1, capacity + 1)
        }
        assert plan.cta_counts(capacity * slots_per_req, slots_per_req) == tuple(
            sorted(observed)
        )


@pytest.mark.parametrize("rank,size", [(-1, 1), (2, 2), (0, 3)])
def test_reject_inconsistent_peer_identity(rank, size):
    with pytest.raises(AssertionError):
        RaceVerifyWork(6, 5, 4096, "cpu", rank, size)


def test_maximum_scannable_shard():
    race_launch.build(8, plan.MAX_SHARD_SIZE, 6, 1, True, False)


@pytest.mark.parametrize("vocab", [4095, 4098])
def test_race_requires_complete_vectors_on_every_rank(vocab):
    assert "aligned" in plan.race_unsupported_reason(2, False, "gfx950", 5, vocab)


@pytest.mark.parametrize("forced_acceptance", [True, False])
def test_warmup_compiles_only_the_bound_acceptance_rule(monkeypatch, forced_acceptance):
    work = RaceVerifyWork(246, 5, 4096, "cpu", 0, 1)
    seen = []
    monkeypatch.setattr(race_launch, "prepare", lambda work, *key: seen.append(key))
    race_verify.race_verify_warmup(work, True, forced_acceptance)
    expected = {
        (plan.geometry(n, 6).ctas_per_slot, True, forced_acceptance)
        for n in range(1, 42)
    }
    assert sorted(seen) == sorted(expected)
    with pytest.raises(ValueError, match="not prepared"):
        work.prepare(1, True, not forced_acceptance)
    assert sorted(seen) == sorted(expected)


@pytest.mark.parametrize("size", [0, 4097, plan.MAX_SHARD_SIZE + 4])
def test_race_build_rejects_unscannable_shards(size):
    with pytest.raises(AssertionError):
        race_launch.build(8, size, 6, 1, True, False)
