# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1's routed-expert adapters (`attach_routed_expert_lora`): where
each expert's factors land on a rank, as its weights are held, and a weight
sync that writes them by expert id."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_dsv41_lora import RANK, SCALE, _ints, _Runner, _sync, _v41_model
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_ops import routed_expert_lora as rel
from atom.model_ops.lora import (
    AdapterSync,
    ExpertLoRAFactor,
    LoRAConfig,
    carries_adapters,
    interleave_rows,
)
from atom.models.deepseek_v41 import lora as v41_lora

EXPERTS, INTER, HIDDEN = 8, 64, 64


def _with_experts(model, *, ep_rank=0, ep_size=1, tp_rank=0, tp_size=1):
    """Give each layer's experts what the attach reads of a `FusedMoE` on this
    rank."""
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
        if ep_size == 1:
            experts.expert_map = None
        else:
            # as `determine_expert_map` builds it, and the sentinel after it
            owned = torch.full((EXPERTS + 1,), -1, dtype=torch.int32)
            owned[ep_rank * local : (ep_rank + 1) * local] = torch.arange(local)
            experts.expert_map = owned
    return model


def _routed(model, **rank):
    """`_with_experts`, with the routed-expert adapters attached to every layer."""
    for layer in _with_experts(model, **rank).layers:
        v41_lora.attach_routed_expert_lora(layer.ffn.experts, RANK, SCALE)
    model.partial_sync = AdapterSync()
    return model


def _sent(layers=1, experts=range(EXPERTS), seed=50):
    """What a trainer sends of the routed experts: each layer's shared factors
    and every listed expert's own, under the names
    `attach_routed_expert_lora` documents."""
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
    "ep_rank, ep_size, tp_rank, tp_size",
    [(0, 1, 0, 1), (1, 2, 0, 1), (3, 4, 0, 1), (0, 1, 1, 2)],
)
def test_each_expert_lands_in_its_slot_as_its_weights_are_held(
    ep_rank, ep_size, tp_rank, tp_size
):
    model = _routed(
        _v41_model(tp_size=1),
        ep_rank=ep_rank,
        ep_size=ep_size,
        tp_rank=tp_rank,
        tp_size=tp_size,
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
            block, within = divmod(row, 32)
            src, j = (gate, within) if within < 16 else (up, within - 16)
            r = 16 * block + j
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


TARGETS = (v41_lora.ROUTED_EXPERTS,)


def test_routed_experts_are_adapted_only_on_request_and_where_they_can_run(
    monkeypatch,
):
    assert v41_lora.ROUTED_EXPERTS not in v41_lora.lora_targets(LoRAConfig(RANK, 1.0))
    targets = (*v41_lora.TARGETS, *TARGETS)
    assert v41_lora.lora_targets(LoRAConfig(RANK, 1.0, targets=targets)) == targets
    monkeypatch.setattr(v41_lora, "unsupported_reason", lambda rank: f"no rank {rank}")
    with pytest.raises(ValueError, match=f"cannot run here: no rank {RANK}"):
        v41_lora.attach_adapters(_v41_model(), LoRAConfig(RANK, 1.0, targets=targets))


def test_aiter_says_why_it_cannot_run_them(monkeypatch):
    ops = ModuleType("aiter.ops.triton.moe.moe_lora")
    ops.moe_lora_supported = lambda rank: (rank == 16, "" if rank == 16 else "no")
    for name in ("", ".ops", ".ops.triton", ".ops.triton.moe"):
        monkeypatch.setitem(sys.modules, f"aiter{name}", ModuleType(f"aiter{name}"))
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    assert rel.unsupported_reason(16) is None
    assert rel.unsupported_reason(24) == "no"


@pytest.fixture
def aiter_hook(monkeypatch):
    """What AITER says of the widths its pre-activation hook takes."""
    fused_moe = ModuleType("aiter.fused_moe")
    fused_moe.pre_act_hook_supported = lambda width: (width == 2304, f"no {width}")
    monkeypatch.setitem(sys.modules, "aiter", ModuleType("aiter"))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fused_moe)


def _servable(width=2304):
    """An expert layer and a config adapters run under: V4.1-Flash's with
    ``--enable-expert-parallel`` on one data-parallel rank."""
    parallel = SimpleNamespace(
        use_ep=True, dp_size=1, dwdp=False, dp_logical_ratio=1, pcp_merge=False
    )
    method = SimpleNamespace(
        use_triton=False,
        use_triton_ep=False,
        is_guinterleave=True,
        fp8_activations=True,
    )
    experts = SimpleNamespace(
        moe_parallel_config=parallel,
        quant_method=method,
        gathers_dp_rows=False,
        num_fused_shared_experts=0,
        _comm_fused_moe=None,
        w13_weight=torch.empty(1, 2 * width, 1),
    )
    return experts, SimpleNamespace(moe_backend="standard", eplb_enable=False)


@pytest.mark.parametrize(
    "where, value, reason",
    [
        ("config.moe_backend", "mega", "moe-backend mega"),
        ("config.eplb_enable", True, "EPLB"),
        ("experts.num_fused_shared_experts", 1, "shared expert is fused"),
        ("experts.moe_parallel_config.dp_size", 2, "other ranks"),
        ("experts.moe_parallel_config.dwdp", True, "other ranks"),
        ("experts.moe_parallel_config.dp_logical_ratio", 2, "other ranks"),
        ("experts.moe_parallel_config.pcp_merge", True, "other ranks"),
        ("experts.gathers_dp_rows", True, "other ranks"),
        ("experts.quant_method.use_triton", True, "Triton"),
        ("experts.quant_method.use_triton_ep", True, "Triton"),
        ("experts._comm_fused_moe", object(), "comm-fused"),
        ("experts.quant_method.is_guinterleave", False, "MXFP8 activations"),
        ("experts.quant_method.fp8_activations", False, "MXFP8 activations"),
        ("experts.w13_weight", torch.empty(1, 2 * 640, 1), "no 640"),
    ],
)
def test_a_deployment_that_would_skip_or_misplace_them_is_refused(
    aiter_hook, where, value, reason
):
    experts, config = _servable()
    assert rel.unsupported_experts(experts, config) is None
    owner = {"experts": experts, "config": config}
    *path, name = where.split(".")
    target = owner[path[0]]
    for part in path[1:]:
        target = getattr(target, part)
    setattr(target, name, value)
    assert reason in rel.unsupported_experts(experts, config)


def test_experts_of_another_quant_method_are_refused(aiter_hook):
    experts, config = _servable()
    experts.quant_method = SimpleNamespace()
    assert "MXFP8 activations" in rel.unsupported_experts(experts, config)


def test_startup_asks_each_layer_and_refuses_with_its_name(monkeypatch):
    monkeypatch.setattr(v41_lora, "unsupported_reason", lambda rank: None)
    monkeypatch.setattr(v41_lora, "get_current_atom_config", lambda: "the config")
    asked = []
    monkeypatch.setattr(
        v41_lora,
        "unsupported_experts",
        lambda experts, config: asked.append(config) or "no",
    )
    with pytest.raises(ValueError, match="v41.layers.0 cannot run ffn.experts: no"):
        v41_lora.attach_adapters(_v41_model(), LoRAConfig(RANK, 1.0, targets=TARGETS))
    assert asked == ["the config"]


def test_startup_adapts_the_experts_of_the_layers_asked_for(monkeypatch):
    monkeypatch.setattr(v41_lora, "unsupported_reason", lambda rank: None)
    monkeypatch.setattr(v41_lora, "get_current_atom_config", lambda: None)
    monkeypatch.setattr(v41_lora, "unsupported_experts", lambda experts, config: None)
    model = _with_experts(_v41_model(tp_size=1, layers=3))

    v41_lora.attach_adapters(
        model, LoRAConfig(RANK, 3.0 * RANK, targets=TARGETS, layers=[0, 2])
    )

    factors = ("lora_gate_up_A", "lora_gate_up_B", "lora_down_A", "lora_down_B")
    for i, layer in enumerate(model.layers):
        experts = layer.ffn.experts
        held = [name for name in factors if hasattr(experts, name)]
        if i == 1:
            assert not held and not hasattr(experts, "expert_pass")
            continue
        assert held == list(factors)
        assert experts.lora_scale == 3.0  # alpha / rank, not alpha
        assert experts.expert_pass.func is rel.run_adapted_experts


def test_a_factor_of_the_layer_is_refused_before_a_write():
    """The layer's own factors, and a stacked one sent without an expert id."""
    model = _routed(_v41_model(tp_size=1))
    p = "layers.0.ffn.experts"
    good = {f"{p}.2.lora_down_A.weight": _ints(RANK, INTER)}
    for name, tensor in (
        (f"{p}.lora_down_B.weight", _ints(HIDDEN, RANK + 1)),
        (f"{p}.lora_gate_up_A.weight", _ints(HIDDEN, RANK)),
        (f"{p}.lora_down_A.weight", _ints(RANK, INTER)),
    ):
        with pytest.raises(WeightReloadRefused, match="lora_"):
            _sync(_Runner(model), {**good, name: tensor})
    assert not model.layers[0].ffn.experts.lora_down_A.weight.any()


def _gate_up_columns(inter):
    """The columns of stage 1's pre-activation row [2 * inter] with gate and up."""
    k = torch.arange(inter)
    gate = k // 16 * 32 + k % 16
    return gate, gate + 16


def test_interleaved_rows_of_b_land_on_the_columns_stage1_writes_gate_and_up_to():
    gate, up = _ints(64, RANK, seed=1), _ints(64, RANK, seed=2)
    held = interleave_rows(gate, up, 16)
    gate_cols, up_cols = _gate_up_columns(64)
    assert torch.equal(held[gate_cols], gate) and torch.equal(held[up_cols], up)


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


def _act(gate_up, limit):
    """AITER's clamped SwiGLU of pre-activation rows [..., 2 * inter]; 0: no clamp."""
    limit = limit or float("inf")
    gate_cols, up_cols = _gate_up_columns(gate_up.shape[-1] // 2)
    gate = gate_up[..., gate_cols].float().clamp(max=limit)
    up = gate_up[..., up_cols].float().clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


@pytest.fixture
def aiter_moe(monkeypatch):
    """What `fused_moe_with_adapters` calls of AITER, on CPU: a `fused_moe` that
    sorts the routes, hands its hook the gate/up and the routes and returns
    ``base``; and the two adapter ops, by their docstrings."""
    seen = SimpleNamespace(block_m=4)

    def rows(sorted_ids, sorted_experts, num_valid, block_m, tokens):
        n = int(num_valid[0])
        ids, experts = sorted_ids[:n].long(), sorted_experts.long()
        experts = experts.repeat_interleave(block_m)[:n]
        keep = ids & 0xFFFFFF < tokens
        return (ids & 0xFFFFFF)[keep], (ids >> 24)[keep], experts[keep], keep

    def expand(t, b, gate_up, ids, experts, valid, block_m):
        token, slot, e, _ = rows(ids, experts, valid, block_m, gate_up.shape[0])
        delta = torch.einsum("pr,pnr->pn", t[token].float(), b[e].float())
        gate_up[token, slot] = (gate_up[token, slot].float() + delta).bfloat16()

    def shrink(gate_up, a, u, ids, experts, valid, weights, block_m, limit):
        token, slot, e, keep = rows(ids, experts, valid, block_m, gate_up.shape[0])
        low = torch.einsum(
            "pk,prk->pr", _act(gate_up[token, slot], limit), a[e].float()
        )
        u[token, slot] = low * weights[: keep.numel()][keep][:, None]

    def fused_moe(x, w1, w2, weights, ids, *, pre_act_hook, **kwargs):
        seen.args, seen.kwargs = (x, w1, w2), kwargs
        order, experts, valid = _sorted(ids, seen.local, seen.block_m)
        token, slot = order.long() & 0xFFFFFF, order.long() >> 24
        padded = torch.cat([weights, torch.zeros(1, weights.shape[1])])
        held = padded[token, slot.clamp(max=weights.shape[1] - 1)]
        pre_act_hook(
            seen.gate_up,
            SimpleNamespace(
                sorted_token_ids=order,
                sorted_expert_ids=experts,
                num_valid_ids=valid,
                sorted_weights=held,
                block_m=seen.block_m,
            ),
        )
        return seen.base.clone()

    modules = {n: ModuleType(n) for n in ("aiter", "aiter.fused_moe", "aiter.ops")}
    modules["aiter.ops.triton"] = ModuleType("aiter.ops.triton")
    modules["aiter.ops.triton.moe"] = ModuleType("aiter.ops.triton.moe")
    ops = ModuleType("aiter.ops.triton.moe.moe_lora")
    ops.moe_lora_expand, ops.moe_lora_shrink = expand, shrink
    modules[ops.__name__] = ops
    modules["aiter"].ActivationType = SimpleNamespace(Silu="silu")
    modules["aiter"].QuantType = SimpleNamespace(per_1x32="per_1x32")
    modules["aiter.fused_moe"].fused_moe = fused_moe
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return seen


@pytest.mark.parametrize("limit", [1.5, 0.0])
def test_the_hook_adds_each_routes_low_rank_deltas(aiter_moe, limit):
    """Against each route computed alone: gate/up += scale x_t A B_e before the
    activation, then out += scale * w * act(gate/up) A'_e B'. Routes to another
    rank's experts add nothing here."""
    g = torch.Generator().manual_seed(0)
    tokens, topk, local, inter, dim = 5, 3, 4, 32, 64
    ids = torch.randint(0, 2 * local, (tokens, topk), generator=g).int()
    weights = torch.rand(tokens, topk, generator=g)
    x = _ints(tokens, dim, seed=3)
    up_a, up_b = _ints(RANK, dim, seed=4), _ints(local, 2 * inter, RANK, seed=5)
    down_a, down_b = _ints(local, RANK, inter, seed=6), _ints(dim, RANK, seed=7)
    before = _ints(tokens, topk, 2 * inter, seed=8)
    aiter_moe.local, aiter_moe.gate_up = local, before.clone()
    aiter_moe.base = _ints(tokens, dim, seed=9)
    experts = SimpleNamespace(
        w13_weight="w1",
        w13_weight_scale="s1",
        w2_weight="w2",
        w2_weight_scale="s2",
        lora_scale=SCALE,
        lora_gate_up_A=SimpleNamespace(weight=up_a),
        lora_gate_up_B=SimpleNamespace(weight=up_b),
        lora_down_A=SimpleNamespace(weight=down_a),
        lora_down_B=SimpleNamespace(weight=down_b),
    )

    out = rel.fused_moe_with_adapters(
        experts,
        x,
        weights,
        ids,
        expert_mask="mask",
        num_local_tokens="rows",
        swiglu_limit=limit,
        hidden_pad=1,
        intermediate_pad=2,
    )

    want = aiter_moe.base.float()
    for tok in range(tokens):
        for slot in range(topk):
            e = int(ids[tok, slot])
            if e >= local:
                continue
            low = SCALE * (x[tok].float() @ up_a.float().t())
            gate_up = before[tok, slot].float() + low @ up_b[e].float().t()
            low = _act(gate_up, limit) @ down_a[e].float().t() * weights[tok, slot]
            want[tok] += SCALE * low @ down_b.float().t()
    delta = want - aiter_moe.base.float()
    assert (out.float() - want).norm() < 1e-2 * delta.norm()  # BF16's rounding
    assert aiter_moe.args[1:] == ("w1", "w2") and aiter_moe.args[0] is x
    assert aiter_moe.kwargs == {
        "expert_mask": "mask",
        "activation": "silu",
        "quant_type": "per_1x32",
        "w1_scale": "s1",
        "w2_scale": "s2",
        "num_local_tokens": "rows",
        "hidden_pad": 1,
        "intermediate_pad": 2,
        "swiglu_limit": limit,
        "gate_mode": "interleave",
    }


def test_the_factors_are_stacked_once_per_layer():
    model = _routed(_v41_model(tp_size=1, layers=2), ep_size=4, ep_rank=2)
    for layer in model.layers:
        experts = layer.ffn.experts
        assert isinstance(experts.lora_gate_up_B, ExpertLoRAFactor)
        assert experts.lora_gate_up_B.weight.shape == (2, 2 * INTER, RANK)
        assert experts.lora_down_A.weight.shape == (2, RANK, INTER)
        assert experts.lora_gate_up_B.held == frozenset({4, 5})
        assert experts.lora_scale == SCALE


@pytest.mark.parametrize("placed", [False, True])
def test_the_layers_expert_pass_runs_its_adapters(monkeypatch, placed):
    """`FusedMoE` runs its experts through ``expert_pass`` alone."""
    experts = _routed(_v41_model(tp_size=1)).layers[0].ffn.experts
    experts.quant_method = SimpleNamespace(
        hidden_pad=0,
        intermediate_pad=None,
        place_experts=lambda layer, weights, ids: (weights + 1, ids + 1),
    )
    experts.expert_mask, experts.swiglu_limit = object(), 10.0
    ran = Mock()
    monkeypatch.setattr(rel, "fused_moe_with_adapters", ran)
    monkeypatch.setattr(rel, "pass_scheduled_tokens_gpu", lambda rows: ("rows", rows))
    x, weights, ids = torch.zeros(3, HIDDEN), torch.zeros(3, 2), torch.zeros(3, 2)
    assert experts.expert_pass(x, weights, ids, placed=placed) is ran.return_value
    args, kwargs = ran.call_args
    moved = 0 if placed else 1
    assert args[0] is experts and args[1] is x
    assert torch.equal(args[2], weights + moved) and torch.equal(args[3], ids + moved)
    assert kwargs == {
        "expert_mask": experts.expert_mask,
        "num_local_tokens": ("rows", 3),
        "swiglu_limit": 10.0,
        "hidden_pad": 0,
        "intermediate_pad": 0,
    }
    for refused in ({"x_scale": x}, {"gathered": True}, {"shared_add": x}):
        with pytest.raises(AssertionError):
            experts.expert_pass(x, weights, ids, **refused)


def test_no_sync_moves_a_layer_onto_another_path():
    """A captured graph replays the path it was captured on, so a layer runs its
    adapters from the start, zeros included, and no sync recaptures."""
    model = _routed(_v41_model(tp_size=1))
    experts = model.layers[0].ffn.experts
    adapted = experts.expert_pass
    runner = _Runner(model)
    runner.enforce_eager = False
    recaptured = []
    runner._recapture_cudagraphs_if_needed = lambda **kw: recaptured.append(kw)
    zero = {n: torch.zeros_like(t) for n, t in _sent().items()}
    for sent in (None, _sent(), zero):
        if sent is not None:
            _sync(runner, sent, require_full=True)
        assert experts.expert_pass is adapted
    assert not recaptured
