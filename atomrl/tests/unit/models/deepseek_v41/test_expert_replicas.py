# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Replicas of frozen routed experts: the plan evens the ranks' load, and routing over the
replicas computes what routing over the experts does, forward and backward."""

import pytest
import torch
from atomrl.models.deepseek_v41.expert_replicas import (
    copy_table,
    expand_routing,
    plan_replicas,
)


def _skewed_counts(n=384, seed=0):
    g = torch.Generator().manual_seed(seed)
    counts = torch.exp(1.2 * torch.randn(n, generator=g)) * 100
    counts[torch.randint(0, n, (6,), generator=g)] *= 30  # a few very hot experts
    return counts.round()


def _rank_load(counts, plan):
    load = [0.0] * plan.ep
    for e, phys in enumerate(plan.copies()):
        for p in phys:
            load[p // (plan.n_local + plan.slots)] += float(counts[e]) / len(phys)
    return load


@pytest.mark.parametrize("slots", [1, 4, 8])
def test_the_plan_evens_the_ranks_and_fills_every_slot(slots):
    counts = _skewed_counts()
    plan = plan_replicas(counts, ep=8, slots=slots)
    before = [float(counts[r * 48 : (r + 1) * 48].sum()) for r in range(8)]
    after = _rank_load(counts, plan)
    assert sum(after) == pytest.approx(sum(before))
    assert max(after) / (sum(after) / 8) < max(before) / (sum(before) / 8)
    assert all(len(h) == slots for h in plan.hosted)
    for e, phys in enumerate(plan.copies()):
        assert phys[0] == (e // 48) * (48 + slots) + e % 48  # its own slot first


def test_a_slot_left_over_takes_the_ranks_own_least_busy_expert():
    plan = plan_replicas([90, 1, 2, 3, 40, 1, 2, 3], ep=2, slots=2)
    assert plan.hosted[1] == (0, 5)  # expert 0's replica, then its own least busy


def test_eight_slots_bring_the_busiest_rank_near_the_mean():
    counts = _skewed_counts()
    after = _rank_load(counts, plan_replicas(counts, ep=8, slots=8))
    assert max(after) / (sum(after) / 8) < 1.1


def _routing(tokens=257, experts=32, topk=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    hot = torch.zeros(experts)
    hot[:3] = 4.0  # experts 0-2 are popular
    scores = torch.randn(tokens, experts, generator=g) + hot
    idx = scores.topk(topk, dim=-1).indices
    routing_map = torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, idx, True)
    probs = torch.where(
        routing_map, torch.rand(tokens, experts, generator=g), torch.zeros(())
    )
    return routing_map, probs


def test_each_token_expert_pair_lands_on_one_copy_with_its_weight():
    routing_map, probs = _routing()
    counts = routing_map.sum(0)
    plan = plan_replicas(counts, ep=4, slots=2)
    table, n_copies = copy_table(plan)
    probs = probs.requires_grad_()
    phys_map, phys_probs = expand_routing(
        routing_map, probs, table, n_copies, plan.n_physical
    )
    logical = torch.tensor(plan.logical())
    back = torch.zeros_like(routing_map, dtype=torch.long).index_add_(
        1, logical, phys_map.long()
    )
    assert torch.equal(back, routing_map.long())
    back_probs = torch.zeros_like(probs).index_add(1, logical, phys_probs)
    torch.testing.assert_close(back_probs, probs, rtol=0, atol=0)
    for e, phys in enumerate(plan.copies()):
        got = phys_map[:, phys].sum(0)
        assert int(got.max() - got.min()) <= 1, f"expert {e}: {got.tolist()}"
    phys_probs.sum().backward()
    assert torch.equal(probs.grad, routing_map.float())


def test_a_moe_over_the_replicas_is_the_moe_over_the_experts():
    torch.manual_seed(0)
    experts, ep, hidden, ffn = 32, 4, 24, 16
    routing_map, probs = _routing(experts=experts)
    x = torch.randn(
        routing_map.size(0), hidden, dtype=torch.float64, requires_grad=True
    )
    w1 = torch.randn(experts, ffn, hidden, dtype=torch.float64)
    w2 = torch.randn(experts, hidden, ffn, dtype=torch.float64)
    probs = probs.double().requires_grad_()

    def moe(rmap, p, weights1, weights2):
        out = torch.zeros_like(x)
        for e in range(rmap.size(1)):
            rows = rmap[:, e].nonzero(as_tuple=True)[0]
            if rows.numel():
                y = (
                    torch.nn.functional.silu(x[rows] @ weights1[e].t())
                    @ weights2[e].t()
                )
                out = out.index_add(0, rows, y * p[rows, e : e + 1])
        return out

    want = moe(routing_map, probs, w1, w2)
    dy = torch.randn_like(want)
    want_dx, want_dp = torch.autograd.grad(want, (x, probs), dy)

    plan = plan_replicas(routing_map.sum(0), ep=ep, slots=2)
    table, n_copies = copy_table(plan)
    phys_map, phys_probs = expand_routing(
        routing_map, probs, table, n_copies, plan.n_physical
    )
    logical = torch.tensor(plan.logical())
    got = moe(phys_map, phys_probs, w1[logical], w2[logical])
    got_dx, got_dp = torch.autograd.grad(got, (x, probs), dy)
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_dx, want_dx, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_dp, want_dp, rtol=1e-12, atol=1e-12)


def test_experts_that_do_not_split_over_the_ranks_are_refused():
    with pytest.raises(ValueError, match="6 experts do not split over EP 4"):
        plan_replicas([1] * 6, ep=4, slots=1)
