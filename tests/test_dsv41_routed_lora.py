# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's routed-expert adapters (`attach_routed_expert_lora`): where
each expert's factors land on a rank, as its weights are held, and a weight
sync that writes them by expert id."""

from types import SimpleNamespace

import pytest
import torch
from test_dsv41_lora import RANK, SCALE, _ints, _Runner, _sync, _v41_model
from torch import nn

from atom.config import LoRAConfig
from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_ops import routed_expert_lora as rel
from atom.model_ops.lora import ExpertLoRAFactor, carries_adapters, interleave_rows
from atom.models.deepseek_v41 import lora as v41_lora

EXPERTS, INTER, HIDDEN = 8, 64, 64


def _routed(model, *, ep_rank=0, ep_size=1, tp_rank=0, tp_size=1, interleave=True):
    """Give each layer's experts what the attach reads of a `FusedMoE` on this
    rank, and attach its routed-expert adapters."""
    inter = INTER // tp_size
    padded = -(-inter // 32) * 32
    local = EXPERTS // ep_size
    for layer in model.layers:
        experts = layer.ffn.experts
        experts.w13_weight = nn.Parameter(
            torch.zeros(local, 2 * padded, HIDDEN // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        experts.intermediate_size_per_partition = inter
        experts.hidden_size = HIDDEN
        experts.expert_layout = SimpleNamespace(num_routed=EXPERTS)
        experts.tp_rank, experts.tp_size = tp_rank, tp_size
        experts.quant_method = SimpleNamespace(is_guinterleave=interleave)
        if ep_size == 1:
            experts.expert_map = None
        else:
            # as `determine_expert_map` builds it, and the sentinel after it
            owned = torch.full((EXPERTS + 1,), -1, dtype=torch.int32)
            owned[ep_rank * local : (ep_rank + 1) * local] = torch.arange(local)
            experts.expert_map = owned
        v41_lora.attach_routed_expert_lora(experts, RANK, SCALE)
    return model


def _sent(layers=1, experts=range(EXPERTS), seed=50):
    """What a trainer sends of the routed experts: each layer's shared factors
    and every listed expert's own, under the names `factors()` gives them."""
    sent = {}
    for layer in range(layers):
        p = f"layers.{layer}.ffn.experts"
        sent[f"{p}.lora_gate_up_A.weight"] = _ints(RANK, HIDDEN, seed=seed)
        sent[f"{p}.lora_down_B.weight"] = _ints(HIDDEN, RANK, seed=seed + 1)
        for e in experts:
            sent[f"{p}.{e}.lora_gate_up_B.weight"] = _ints(
                2 * INTER, RANK, seed=seed + 2 + 2 * e
            )
            sent[f"{p}.{e}.lora_down_A.weight"] = _ints(
                RANK, INTER, seed=seed + 3 + 2 * e
            )
    return sent


def test_interleaving_alternates_blocks_of_rows():
    first = torch.arange(32).view(32, 1)
    second = 100 + torch.arange(32).view(32, 1)
    got = interleave_rows(first, second, 16).flatten().tolist()
    assert got == [*range(16), *range(100, 116), *range(16, 32), *range(116, 132)]
    with pytest.raises(ValueError, match="blocks of 16"):
        interleave_rows(first[:24], second[:24], 16)


@pytest.mark.parametrize(
    "ep_rank, ep_size, tp_rank, tp_size, interleave",
    [(0, 1, 0, 1, True), (1, 2, 0, 1, True), (3, 4, 0, 1, False), (0, 1, 1, 2, True)],
)
def test_each_expert_lands_in_its_slot_as_its_weights_are_held(
    ep_rank, ep_size, tp_rank, tp_size, interleave
):
    model = _routed(
        _v41_model(tp_size=1),
        ep_rank=ep_rank,
        ep_size=ep_size,
        tp_rank=tp_rank,
        tp_size=tp_size,
        interleave=interleave,
    )
    sent = _sent()
    assert _sync(_Runner(model), sent, require_full=True) == len(sent)
    experts = model.layers[0].ffn.experts
    p = "layers.0.ffn.experts"
    assert torch.equal(
        experts.lora_gate_up_A.weight, sent[f"{p}.lora_gate_up_A.weight"]
    )
    assert torch.equal(experts.lora_down_B.weight, sent[f"{p}.lora_down_B.weight"])
    local, inter = EXPERTS // ep_size, INTER // tp_size
    padded = experts.lora_down_A.weight.shape[-1]
    for slot in range(local):
        e = ep_rank * local + slot
        b = sent[f"{p}.{e}.lora_gate_up_B.weight"]
        gate = b[tp_rank * inter : (tp_rank + 1) * inter]
        up = b[INTER + tp_rank * inter : INTER + (tp_rank + 1) * inter]
        held = experts.lora_gate_up_B.weight[slot]
        for row in range(2 * padded):
            if interleave:
                block, within = divmod(row, 32)
                src, j = (gate, within) if within < 16 else (up, within - 16)
                r = 16 * block + j
            else:
                src, r = (gate, row) if row < padded else (up, row - padded)
            want = src[r] if r < inter else torch.zeros(RANK, dtype=torch.bfloat16)
            assert torch.equal(held[row], want), (slot, row)
        a = sent[f"{p}.{e}.lora_down_A.weight"][
            :, tp_rank * inter : (tp_rank + 1) * inter
        ]
        assert torch.equal(experts.lora_down_A.weight[slot, :, :inter], a)
        assert not experts.lora_down_A.weight[slot, :, inter:].any()
    assert carries_adapters(model)


def test_a_rank_takes_another_ranks_experts_and_writes_none_of_them():
    model = _routed(_v41_model(tp_size=1), ep_rank=1, ep_size=2)
    runner = _Runner(model)
    others = _sent(experts=range(4))
    del others["layers.0.ffn.experts.lora_gate_up_A.weight"]
    del others["layers.0.ffn.experts.lora_down_B.weight"]
    assert _sync(runner, others) == len(others)
    assert not model.layers[0].ffn.experts.lora_gate_up_B.weight.any()
    # a trainer that sends this rank's experts alone completes the sync as well
    mine = _sent(experts=range(4, 8))
    assert _sync(_Runner(model), mine, require_full=True) == len(mine)


def test_a_full_sync_is_whole_only_with_every_held_expert():
    model = _routed(_v41_model(tp_size=1), ep_rank=1, ep_size=2)
    partial = _sent()
    del partial["layers.0.ffn.experts.5.lora_down_A.weight"]
    with pytest.raises(RuntimeError, match="experts.lora_down_A.weight"):
        _sync(_Runner(model), partial, require_full=True)
    # another rank's expert missing leaves this one whole
    partial = _sent()
    del partial["layers.0.ffn.experts.1.lora_down_A.weight"]
    _sync(_Runner(model), partial, require_full=True)


def test_an_unknown_expert_or_a_wrong_shape_is_refused_before_a_write():
    model = _routed(_v41_model(tp_size=1))
    p = "layers.0.ffn.experts"
    with pytest.raises(WeightReloadRefused, match="expert 8 of 8"):
        _sync(_Runner(model), {f"{p}.8.lora_down_A.weight": _ints(RANK, INTER)})
    with pytest.raises(WeightReloadRefused, match=r"expected a \(4, 64\)"):
        _sync(_Runner(model), {f"{p}.2.lora_down_A.weight": _ints(RANK, INTER // 2)})
    with pytest.raises(WeightReloadRefused, match="no LoRA adapter"):
        _sync(_Runner(model), {f"{p}.2.w1.weight": _ints(INTER, HIDDEN)})


def test_routed_experts_are_adapted_only_on_request_and_where_they_can_run(
    monkeypatch,
):
    assert v41_lora.ROUTED_EXPERTS not in v41_lora.lora_targets(LoRAConfig(RANK, 1.0))
    targets = (*v41_lora.TARGETS, v41_lora.ROUTED_EXPERTS)
    assert v41_lora.lora_targets(LoRAConfig(RANK, 1.0, targets=targets)) == targets
    monkeypatch.setattr(rel, "unsupported_reason", lambda: "no hook here")
    with pytest.raises(ValueError, match="cannot run here: no hook here"):
        v41_lora.attach_adapters(_v41_model(), LoRAConfig(RANK, 1.0, targets=targets))


def test_a_layer_runs_its_adapters_once_a_sync_writes_them_nonzero():
    model = _routed(_v41_model(tp_size=1))
    experts = model.layers[0].ffn.experts
    assert not rel.routed_lora_active(experts)
    zero = {n: torch.zeros_like(t) for n, t in _sent().items()}
    _sync(_Runner(model), zero, require_full=True)
    assert not rel.routed_lora_active(experts)
    _sync(_Runner(model), _sent(), require_full=True)
    assert rel.routed_lora_active(experts)


def test_interleaved_rows_of_b_land_on_the_columns_stage1_writes_gate_and_up_to():
    gate, up = _ints(64, RANK, seed=1), _ints(64, RANK, seed=2)
    held = interleave_rows(gate, up, 16)
    gate_cols, up_cols = rel.gate_up_columns(64, interleaved=True)
    assert torch.equal(held[gate_cols], gate) and torch.equal(held[up_cols], up)
    gate_cols, up_cols = rel.gate_up_columns(64, interleaved=False)
    assert torch.equal(torch.cat((gate, up))[gate_cols], gate)


def _sorted(topk_ids, n_local, block_m):
    """What aiter's moe_sorting returns for this rank's experts [0, n_local):
    each expert's routes in blocks of ``block_m`` sorted rows, a row packed as
    (slot << 24) | token, a padded one as (topk << 24) | M."""
    tokens, topk = topk_ids.shape
    ids, experts = [], []
    for e in range(n_local):
        rows = [
            (s << 24) | t
            for t in range(tokens)
            for s in range(topk)
            if topk_ids[t, s] == e
        ]
        if not rows:
            continue
        rows += [(topk << 24) | tokens] * (-len(rows) % block_m)
        ids += rows
        experts += [e] * (len(rows) // block_m)
    return (
        torch.tensor(ids, dtype=torch.int32),
        torch.tensor(experts, dtype=torch.int32),
        torch.tensor([len(ids)], dtype=torch.int32),
    )


@pytest.mark.parametrize("interleaved", [True, False])
def test_the_references_add_each_routes_low_rank_delta(interleaved):
    """Against each route computed alone: gate/up += t_tok B_e, then
    u = w * act(gate/up) A'_e; routes to another rank's experts left alone."""
    g = torch.Generator().manual_seed(0)
    tokens, topk, n_local, inter, block_m = 5, 3, 4, 32, 4
    topk_ids = torch.randint(0, 2 * n_local, (tokens, topk), generator=g)
    sorted_ids, sorted_experts, num_valid = _sorted(topk_ids, n_local, block_m)
    weights = torch.rand(sorted_ids.numel(), generator=g)
    t = _ints(tokens, RANK, seed=3)
    b = _ints(n_local, 2 * inter, RANK, seed=4)
    a = _ints(n_local, RANK, inter, seed=5)
    h0 = _ints(tokens, topk, 2 * inter, seed=6)
    h = h0.clone()
    rel.expand_reference(t, sorted_ids, sorted_experts, num_valid, b, h, block_m)
    u = torch.zeros(tokens, topk, RANK)
    rel.shrink_reference(
        h,
        sorted_ids,
        sorted_experts,
        num_valid,
        weights,
        a,
        u,
        block_m,
        1.5,
        interleaved,
    )
    gate_cols, up_cols = rel.gate_up_columns(inter, interleaved)
    position = {int(i): p for p, i in enumerate(sorted_ids.tolist())}
    for tok in range(tokens):
        for slot in range(topk):
            e = int(topk_ids[tok, slot])
            if e >= n_local:
                assert (
                    torch.equal(h[tok, slot], h0[tok, slot]) and not u[tok, slot].any()
                )
                continue
            want_h = (h0[tok, slot].float() + t[tok].float() @ b[e].float().t()).to(
                torch.bfloat16
            )
            assert torch.equal(h[tok, slot], want_h)
            act = rel.swiglu(want_h[gate_cols], want_h[up_cols], 1.5).to(torch.bfloat16)
            w = weights[position[(slot << 24) | tok]]
            torch.testing.assert_close(
                u[tok, slot], (act.float() @ a[e].float().t()) * w
            )


def test_the_factors_are_stacked_once_per_layer():
    model = _routed(_v41_model(tp_size=1, layers=2), ep_size=4, ep_rank=2)
    for layer in model.layers:
        experts = layer.ffn.experts
        assert isinstance(experts.lora_gate_up_B, ExpertLoRAFactor)
        assert experts.lora_gate_up_B.weight.shape == (2, 2 * INTER, RANK)
        assert experts.lora_down_A.weight.shape == (2, RANK, INTER)
        assert experts.lora_gate_up_B.held == frozenset({4, 5})
        assert experts.lora_scale == SCALE


def test_a_sync_that_moves_a_layer_onto_the_adapted_path_recaptures(monkeypatch):
    """The path is chosen when a graph is captured: graphs still captured are
    recaptured once the adapters turn nonzero (and not again when a sync leaves
    them so); graphs a sleep released are left for the wake to recapture."""
    from atom.rollout import weight_updater

    released = []
    monkeypatch.setattr(
        weight_updater, "release_cudagraphs", lambda r: released.append(r)
    )
    runner = _Runner(_routed(_v41_model(tp_size=1)))
    runner.enforce_eager = False
    recaptured = []
    runner.capture_cudagraph = lambda: recaptured.append(1)

    _sync(runner, _sent(), require_full=True)
    assert len(released) == len(recaptured) == 1
    assert not runner._graphs_released_for_sleep
    _sync(runner, _sent(seed=60), require_full=True)
    assert len(recaptured) == 1
    runner._graphs_released_for_sleep = True
    _sync(
        runner, {n: torch.zeros_like(t) for n, t in _sent().items()}, require_full=True
    )
    assert len(recaptured) == 1
