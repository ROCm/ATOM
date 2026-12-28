# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`MegatronMoE` on Megatron's own MoE layer. On one GPU: the router's ties, replayed routes (R3),
expert replicas, LoRA on the routed experts, and a stage built with `megatron_ffn`. On two: EP 2
against the reference MoE."""

import os
import socket

import pytest
import torch


def _dsv4_megatron_missing() -> str | None:
    """Why this process has no Megatron-Core with the DeepSeek-V4 patch
    (atomrl.lumen.patches.source.dsv4), or None. Another test's stand-in for megatron in
    ``sys.modules`` counts as none."""
    try:
        from megatron.core import parallel_state
        from megatron.core.transformer.transformer_config import TransformerConfig
    except ImportError as e:
        return f"no megatron-core: {e}"
    if not hasattr(parallel_state, "initialize_model_parallel"):
        return "megatron.core here is another test's stand-in"
    if "activation_func_clamp_shared_expert" not in getattr(
        TransformerConfig, "__dataclass_fields__", {}
    ):
        return "megatron-core without the DeepSeek-V4 patch"
    return None


# Set by the example that runs this file (examples/examples.yaml, unit-tests-dsv41-moe): there a
# missing patch is a failure and not a skip.
if os.environ.get("ATOMRL_REQUIRE_DSV4_MEGATRON") and _dsv4_megatron_missing():
    raise RuntimeError(_dsv4_megatron_missing())

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="builds Megatron's MoE on a GPU"
    ),
    pytest.mark.skipif(
        _dsv4_megatron_missing() is not None,
        reason=f"needs DeepSeek-V4's Megatron-Core ({_dsv4_megatron_missing()})",
    ),
]


@pytest.fixture(scope="module")
def one_rank():
    missing = _dsv4_megatron_missing()
    if missing is not None:
        pytest.skip(f"needs DeepSeek-V4's Megatron-Core ({missing})")
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0
        )
    torch.cuda.set_device(0)
    mpu.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(0)
    yield
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


def test_replaying_the_picked_experts_reproduces_the_forward_and_other_experts_do_not(
    one_rank,
):
    from atomrl.models.deepseek_v41.megatron_moe import MegatronMoE, moe_config
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    from tests.unit.models.deepseek_v41.test_model_vs_reference import _config

    RouterReplay.clear_global_router_replay_instances()
    cfg = _config((600,))
    tfcfg = moe_config(
        cfg,
        ep=1,
        moe_enable_routing_replay=True,
        freeze_e_score_correction_bias=True,
        deterministic_mode=True,
        gradient_accumulation_fusion=False,
        perform_initialization=True,
    )
    moe = MegatronMoE(tfcfg, layer_number=3)
    x = torch.randn(1, 16, cfg.dim, device="cuda", dtype=torch.bfloat16)
    replay = moe.layer.router.router_replay
    try:
        replay.router_replay_action = RouterReplayAction.RECORD
        with torch.no_grad():
            natural = moe(x)
        picked = replay.recorded_topk_idx.clone()
        replay.router_replay_action = None
        with torch.no_grad():
            replayed = moe(x, picked.view(1, 16, -1))
            others = moe(x, ((picked + 1) % cfg.n_routed_experts).view(1, 16, -1))
        assert picked.shape == (16, cfg.n_activated_experts)
        assert torch.equal(replayed, natural)
        assert not torch.equal(others, natural)
    finally:
        RouterReplay.clear_global_router_replay_instances()


@pytest.mark.parametrize("with_replay", [True, False])
def test_the_router_gives_tied_scores_to_the_lowest_experts(
    one_rank, monkeypatch, with_replay
):
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    topk = torch.topk

    def last_first(input, k, dim=-1, largest=True, sorted=True):
        # a torch.topk that breaks ties the other way: which way torch goes is unspecified
        values, indices = topk(input.flip(dim), k, dim=dim, largest=largest)
        return torch.return_types.topk((values, input.size(dim) - 1 - indices))

    RouterReplay.clear_global_router_replay_instances()
    try:
        cfg, moe = _moe(
            moe_enable_routing_replay=with_replay, freeze_e_score_correction_bias=True
        )
        with torch.no_grad():
            moe.layer.router.weight.zero_()  # every expert scores the same
        maps = []
        moe.layer.router.register_forward_hook(lambda _m, _i, out: maps.append(out[1]))
        replay = moe.layer.router.router_replay
        if with_replay:
            replay.router_replay_action = RouterReplayAction.RECORD
        monkeypatch.setattr(torch, "topk", last_first)
        with torch.no_grad():
            moe(_x(cfg, tokens=16))
        lowest = torch.arange(cfg.n_activated_experts, device="cuda")
        (routing_map,) = maps
        assert routing_map[:, lowest].all()
        assert routing_map.sum(-1).eq(cfg.n_activated_experts).all()
        if with_replay:
            picked = replay.recorded_topk_idx.sort(-1).values
            assert torch.equal(picked, lowest.expand_as(picked))
    finally:
        RouterReplay.clear_global_router_replay_instances()


def test_a_forward_clears_what_the_dispatcher_keeps_of_it(one_rank):
    """Under the names Megatron gives it: a renamed attribute would be kept, unnoticed."""
    from atomrl.models.deepseek_v41.megatron_moe import _DISPATCH_STATE

    cfg, moe = _moe()
    dispatcher, kept = moe.layer.token_dispatcher, []
    moe.layer.register_forward_hook(
        lambda *_: kept.extend(getattr(dispatcher, n, None) for n in _DISPATCH_STATE)
    )

    moe(_x(cfg, tokens=16))

    assert len(kept) == 3 and all(torch.is_tensor(t) for t in kept)
    assert all(getattr(dispatcher, n) is None for n in _DISPATCH_STATE)


def test_a_stage_of_megatron_moes_takes_adapters_on_both_kinds_of_expert(one_rank):
    from atomrl.models.deepseek_v41 import lora
    from atomrl.models.deepseek_v41.megatron_moe import (
        MegatronMoE,
        megatron_ffn,
        moe_config,
    )
    from atomrl.models.deepseek_v41.model import DSV41Stage

    from tests.unit.models.deepseek_v41.test_model_vs_reference import (
        _config,
        _token_map,
    )
    from tests.unit.models.deepseek_v41.test_stage import _rows

    cfg = _config(_rows())
    tfcfg = moe_config(
        cfg,
        ep=1,
        deterministic_mode=True,
        gradient_accumulation_fusion=False,
        perform_initialization=True,
    )
    last = cfg.n_layers - 1
    token_map = torch.tensor(_token_map())
    stage = DSV41Stage(cfg, token_map=token_map, ffn=megatron_ffn(tfcfg)).to("cuda")
    assert all(isinstance(b.ffn, MegatronMoE) for b in stage.layers.values())
    shared = tuple(f"ffn.shared_experts.{w}" for w in ("w1", "w2", "w3"))
    spec = lora.LoRASpec(
        rank=8,
        alpha=16,
        targets=(*shared, lora.ROUTED_EXPERTS),
        layers=(last, last + 1),
        merge=False,
    )

    lora.attach(stage, spec)

    moe = stage.layers[str(last)].ffn
    fc1 = moe.layer.shared_experts.linear_fc1
    assert moe.layer.experts.lora.prefix == f"layers.{last}.ffn.experts"
    g = torch.Generator().manual_seed(5)
    x = _x(cfg)
    with torch.no_grad():
        before = moe(x)
        b = fc1.lora_w1.lora_B.weight
        b.copy_(0.05 * torch.randn(b.shape, generator=g))
        assert not torch.equal(moe(x), before)  # the adapter is in the forward
    moe(x).float().sum().backward()
    trained = {n for n, p in stage.named_parameters() if p.grad is not None}
    assert trained and all(".lora" in n for n in trained)
    assert any("shared_experts" in n for n in trained)
    assert any(".experts." in n for n in trained)


def _moe(replicas=None, **overrides):
    """A `MegatronMoE` of the tiny config, with the same weights whatever its replicas."""
    from atomrl.models.deepseek_v41.megatron_moe import MegatronMoE, moe_config

    from tests.unit.models.deepseek_v41.test_model_vs_reference import _config

    cfg = _config((600,))
    tfcfg = moe_config(
        cfg,
        ep=1,
        deterministic_mode=True,
        gradient_accumulation_fusion=False,
        perform_initialization=True,
        **overrides,
    )
    moe = MegatronMoE(tfcfg, layer_number=3, replicas=replicas)
    values = {}
    with torch.no_grad():
        for name, p in sorted(moe.layer.named_parameters()):
            # one draw a reference tensor, so a replica slot gets its expert's weights
            source = " ".join(moe.reference_names(name))
            if source not in values:
                seed = sum(map(ord, source))
                g = torch.Generator().manual_seed(seed)
                values[source] = 0.1 * torch.randn(p.shape, generator=g)
            p.copy_(values[source])
        moe.layer.router.expert_bias.zero_()
    return cfg, moe


def _forward_backward(moe, x):
    x = x.clone().requires_grad_()
    out = moe(x)
    g = torch.Generator().manual_seed(9)
    out.backward(torch.randn(out.shape, generator=g).to(out))
    return out.detach(), x.grad


def _relative(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


def _x(cfg, tokens=256):
    g = torch.Generator().manual_seed(7)
    return torch.randn(1, tokens, cfg.dim, generator=g).to("cuda", torch.bfloat16)


def test_expert_replicas_change_neither_the_output_nor_the_gradient(one_rank):
    from atomrl.models.deepseek_v41.expert_replicas import plan_replicas

    cfg, plain = _moe()
    # the slot of the one rank takes its least busy expert
    plan = plan_replicas([9, 9, 9, 0, 9, 9, 9, 9], ep=1, slots=1)
    assert plan.hosted == ((3,),) and plan.n_physical == cfg.n_routed_experts + 1
    _, replicated = _moe(plan)
    rows = {}
    replicated.layer.experts.linear_fc1.register_forward_hook(
        lambda _m, args, _out: rows.update(split=list(args[1]))
    )
    x = _x(cfg)

    want, want_grad = _forward_backward(plain, x)
    got, got_grad = _forward_backward(replicated, x)

    own, copy = rows["split"][3], rows["split"][cfg.n_routed_experts]
    assert copy > 0 and 0 <= own - copy <= 1
    assert _relative(got, want) < 1e-2 and _relative(got_grad, want_grad) < 1e-2


def test_routed_expert_lora_computes_what_the_merged_experts_do(one_rank):
    from atomrl.models.deepseek_v41 import lora

    cfg, adapted = _moe()
    _, merged = _moe()
    target = {"targets": (lora.ROUTED_EXPERTS,), "merge": False}
    with pytest.raises(ValueError, match="multiple of 8"):
        lora._attach_routed(adapted, lora.LoRASpec(rank=4, alpha=8, **target), "2")
    spec = lora.LoRASpec(rank=8, alpha=16, **target)
    lora._attach_routed(adapted, spec, "2")
    experts = adapted.layer.experts
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for b in (experts.lora.fc1_lora_b, experts.lora.fc2_lora_b):
            b.copy_(0.05 * torch.randn(b.shape, generator=g))
        up_a, down_b = experts.lora.fc1_lora_a, experts.lora.fc2_lora_b
        for k, (up_b, down_a) in enumerate(experts.lora.per_expert()):
            for fc, delta in (
                ("linear_fc1", up_b.float() @ up_a.float()),
                ("linear_fc2", down_b.float() @ down_a.float()),
            ):
                w = getattr(getattr(merged.layer.experts, fc), f"weight{k}")
                w.copy_(w.float() + spec.scale * delta)
    x = _x(cfg)

    base, _ = _forward_backward(_moe()[1], x)
    want, want_grad = _forward_backward(merged, x)
    got, got_grad = _forward_backward(adapted, x)

    effect = _relative(base, want)
    assert effect > 0.05
    assert _relative(got, want) < 0.1 * effect
    assert _relative(got_grad, want_grad) < 0.1 * effect
    for p in (
        experts.lora.fc1_lora_a,
        experts.lora.fc1_lora_b,
        experts.lora.fc2_lora_a,
        experts.lora.fc2_lora_b,
    ):
        assert p.grad is not None and p.grad.abs().sum() > 0


def _two_ranks(rank, port, replicated):
    """One EP rank: `MegatronMoE` over its half of the experts against the reference MoE."""
    import torch.distributed as dist
    from atomrl.models.deepseek_v41.expert_replicas import plan_replicas
    from atomrl.models.deepseek_v41.megatron_moe import MegatronMoE, moe_config
    from atomrl.models.deepseek_v41.model import MoE
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    from tests.unit.models.deepseek_v41.test_model_vs_reference import _config

    torch.cuda.set_device(rank)
    url = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("nccl", init_method=url, world_size=2, rank=rank)
    mpu.initialize_model_parallel(1, 1, expert_model_parallel_size=2)
    model_parallel_cuda_manual_seed(0)
    cfg = _config((600,), swiglu_limit=0.5)  # one that the activations reach
    torch.set_default_dtype(torch.bfloat16)
    reference = MoE(cfg).cuda()
    torch.set_default_dtype(torch.float32)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in reference.parameters():
            p.copy_(0.1 * torch.randn(p.shape, generator=g))
        reference.gate.bias.zero_()
    # expert 0 is busy, so the other rank hosts its replica, and rank 0 one of rank 1's
    plan = plan_replicas([90, 1, 1, 1, 40, 1, 1, 1], ep=2, slots=1)
    assert plan.hosted[1] == (0,)
    moe = MegatronMoE(
        moe_config(
            cfg,
            ep=2,
            deterministic_mode=True,
            gradient_accumulation_fusion=False,
            perform_initialization=True,
        ),
        layer_number=3,
        replicas=plan if replicated else None,
    )
    state = reference.state_dict()
    with torch.no_grad():
        for name, p in moe.layer.named_parameters():
            p.copy_(torch.cat([state[n] for n in moe.reference_names(name)]))
        moe.layer.router.expert_bias.zero_()
    # every rank its own rows
    g = torch.Generator().manual_seed(7 + rank)
    x = torch.randn(1, 256, cfg.dim, generator=g).to("cuda", torch.bfloat16)
    want, want_grad = _forward_backward(reference, x)
    got, got_grad = _forward_backward(moe, x)
    assert _relative(got, want) < 1e-2, _relative(got, want)
    assert _relative(got_grad, want_grad) < 1e-2, _relative(got_grad, want_grad)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


@pytest.mark.multigpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs for EP=2")
@pytest.mark.parametrize("replicated", [False, True], ids=["plain", "replicas"])
def test_two_expert_parallel_ranks_compute_what_the_reference_does(replicated):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_two_ranks, args=(port, replicated), nprocs=2)
