# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LoRA adapters on the V4.1 backbone, on the tiny 8-layer config, on CPU."""

import types

import pytest
import torch
from atomrl.models.deepseek_v41 import lora, ops
from atomrl.models.deepseek_v41.lora import ROUTED_EXPERTS, TARGETS, LoRASpec
from atomrl.models.deepseek_v41.model import DSV41Model, GroupedLinear, QuantPoints
from torch import nn

from tests.unit.models.deepseek_v41.test_model_vs_reference import (
    SEQLEN,
    TINY,
    _config,
    _init,
    _token_map,
)
from tests.unit.models.deepseek_v41.test_stage import _rows

SPEC = LoRASpec(rank=4, alpha=8)


def _model(quant=None, recompute=False, seed=0, **settings):
    m = DSV41Model(
        _config(_rows(), **settings),
        token_map=torch.tensor(_token_map()),
        quant=quant,
        recompute=recompute,
    )
    with torch.no_grad():
        _init(m, seed)
    return m


def _ids(seed):
    return torch.randint(
        0,
        TINY["vocab_size"],
        (2, SEQLEN),
        generator=torch.Generator().manual_seed(seed),
    )


def _randomize_b(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if name.endswith("lora_B.weight"):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))


def test_an_adapted_model_computes_what_the_base_does_bit_for_bit():
    base, adapted = _model(), _model()
    lora.attach(adapted, SPEC)
    ids = _ids(1)

    with torch.no_grad():
        assert torch.equal(adapted(ids), base(ids))


def test_every_target_of_every_layer_is_adapted_and_nothing_else_trains():
    model = _model()
    n = lora.attach(model, SPEC)

    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    want = {
        f"layers.{i}.{t}.lora.lora_{ab}.weight"
        for i in range(TINY["n_layers"])
        for t in TARGETS
        for ab in "AB"
    }
    assert trained == want
    assert n == sum(p.numel() for name, p in model.named_parameters() if name in want)


def test_with_every_layer_recomputed_each_adapter_still_gets_a_gradient():
    """Every base weight is frozen, so nothing the first layer's reentrant checkpoint takes in
    requires grad unless the embedding's output is made to."""
    model = _model(recompute=True)
    lora.attach(model, SPEC)
    _randomize_b(model, 2)

    model(_ids(3)).logsumexp(-1).mean().backward()

    grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    assert grads and all(
        g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        for g in grads.values()
    )
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_recomputation_changes_no_adapter_gradient():
    plain, recomputed = _model(), _model(recompute=True)
    for m in (plain, recomputed):
        lora.attach(m, SPEC)
        _randomize_b(m, 4)
    ids = _ids(5)

    for m in (plain, recomputed):
        m(ids).logsumexp(-1).mean().backward()

    want = {n: p.grad for n, p in plain.named_parameters() if p.requires_grad}
    got = {n: p.grad for n, p in recomputed.named_parameters() if p.requires_grad}
    assert want.keys() == got.keys()
    for name, grad in want.items():
        assert torch.equal(got[name], grad), name


def test_each_merged_weight_computes_what_its_adapter_does():
    """Up to the BF16 rounding of the merged weight: a few percent of the adapter's effect."""
    model = _model(QuantPoints.none())
    lora.attach(model, SPEC)
    _randomize_b(model, 6)
    merged = dict(lora.merged(model))
    g = torch.Generator().manual_seed(7)

    with torch.no_grad():
        for name, module in lora.adapted(model):
            w = merged[f"{name}.weight"]
            assert (
                w.shape == module.weight.shape and w.dtype == module.weight.dtype
            ), name
            if isinstance(module, GroupedLinear):
                x = torch.randn(3, 5, module.groups, w.size(1), generator=g).to(w.dtype)
                plain = GroupedLinear(w.size(1), module.groups, module.rows)
                plain.weight.copy_(w)
                want, base = plain(x), module.__class__.forward(module, x)
            else:
                x = torch.randn(3, 5, w.size(1), generator=g).to(w.dtype)
                want, base = nn.functional.linear(x, w), nn.functional.linear(
                    x, module.weight
                )
            got = module(x)
            effect, err = (got - base).abs().max(), (got - want).abs().max()
            assert err < 0.1 * effect, (name, float(err), float(effect))


def test_where_the_base_takes_fp8_inputs_the_adapter_takes_the_same():
    """What a rollout engine whose fused kernels hand the projection an MXFP8 input can give
    the adapter; it also makes a merged weight compute what base and adapter do, up to
    its BF16 rounding.
    """
    g = torch.Generator().manual_seed(11)
    layer = ops.QLinear(64, 48, act_fp8=True, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(0.1 * torch.randn(layer.weight.shape, generator=g))
    lora._attach_linear(layer, SPEC, "wq_a")
    with torch.no_grad():
        layer.lora.lora_B.weight.copy_(
            0.05 * torch.randn(layer.lora.lora_B.weight.shape, generator=g)
        )
    x = torch.randn(3, 5, 64, generator=g).to(torch.bfloat16)

    with torch.no_grad():
        quantized = ops.fp8_fake_quant(x, 32, pow2_scale=True)
        assert not torch.equal(quantized, x)
        want = nn.functional.linear(quantized, layer.weight) + layer.lora(quantized)
        assert torch.equal(layer(x), want)


def test_a_model_with_merged_weights_computes_what_the_adapted_one_does():
    """At most positions. A few positions differ by nearly the adapter's whole effect: the BF16
    rounding of the merged weights flips a discrete choice there (an indexer top-k, a candidate
    block, a routed expert), which no tolerance on the weights can rule out. Without activation
    quantization: with the release's points the median gap here is ~44% of the adapter's effect,
    every FP8 / FP4 rounding of an activation being such a choice too."""
    quant = QuantPoints.none()
    adapted, merged = _model(quant), _model(quant)
    lora.attach(adapted, SPEC)
    _randomize_b(adapted, 6)
    ids = _ids(7)

    with torch.no_grad():
        state = merged.state_dict()
        for name, w in lora.merged(adapted):
            state[name].copy_(w)
        want, got, base = adapted(ids), merged(ids), _model(quant)(ids)

    gap, effect = (got - want).abs().amax(-1), (want - base).abs().amax(-1)
    assert float((gap / effect).median()) < 0.1


def test_the_wo_a_adapter_is_an_ordinary_delta_of_the_whole_weight():
    g = torch.Generator().manual_seed(8)
    layer = GroupedLinear(6, groups=3, rows=5, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=g))
    lora._attach_linear(layer, LoRASpec(rank=2, alpha=2), "wo_a")
    with torch.no_grad():
        layer.lora.lora_B.weight.copy_(
            torch.randn(layer.lora.lora_B.weight.shape, generator=g)
        )
    x = torch.randn(2, 4, 3, 6, generator=g)

    plain = GroupedLinear(6, groups=3, rows=5, dtype=torch.float32)
    with torch.no_grad():
        plain.weight.copy_(layer.weight + layer.lora.delta())
        torch.testing.assert_close(layer(x), plain(x), rtol=1e-5, atol=1e-5)


def test_every_data_parallel_replica_starts_from_the_same_adapter():
    torch.manual_seed(0)
    first = _model()
    lora.attach(first, SPEC)
    torch.manual_seed(1)
    second = _model()
    lora.attach(second, SPEC)

    a, b = dict(lora.adapters(first)), dict(lora.adapters(second))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert (
        len(
            {
                tuple(a[k].flatten()[:4].tolist())
                for k in a
                if k.endswith("lora_A.weight")
            }
        )
        > 1
    )


def test_adapters_go_out_under_the_checkpoint_name_of_their_base_weight():
    model = _model()
    lora.attach(model, SPEC)

    names = [n for n, _ in lora.adapters(model)]
    assert "layers.0.attn.wq_a.lora_A.weight" in names
    assert "layers.7.ffn.shared_experts.w2.lora_B.weight" in names
    assert len(names) == 2 * len(TARGETS) * TINY["n_layers"]
    assert (
        lora.adapter_name("module.stage.layers.3.attn.wo_a.lora.lora_B.weight")
        == "layers.3.attn.wo_a.lora_B.weight"
    )
    assert lora.adapter_name(
        "stage.layers.3.ffn.layer.shared_experts.linear_fc1.lora_w3.lora_A.weight"
    ) == ("layers.3.ffn.shared_experts.w3.lora_A.weight")
    assert lora.adapter_name(
        "stage.layers.3.ffn.layer.shared_experts.linear_fc2.lora.lora_B.weight"
    ) == ("layers.3.ffn.shared_experts.w2.lora_B.weight")


def test_the_routed_experts_adapters_can_be_left_out():
    model = _model()
    lora.attach(model, SPEC)
    model.routed = _stage()

    every = lora.adapters(model)
    dense = lora.adapters(model, routed=False)

    assert [n for n, _ in dense] == [n for n, _ in every if ".ffn.experts." not in n]
    assert 0 < len(dense) < len(every)


class _TELinear(nn.Linear):
    """What Megatron's TE linear layers return: (output, bias)."""

    def forward(self, x):
        return super().forward(x), None


def test_megatrons_stacked_shared_expert_gets_the_reference_adapters():
    """`linear_fc1` stacks w1 over w3: its two adapters and its merged weight must be what the
    reference expert's separate w1 and w3 get, so a sync cannot tell the layouts apart.
    """
    model = _model(QuantPoints.none())
    expert = model.layers["3"].ffn.shared_experts
    dim, inter = expert.w1.weight.shape[1], expert.w1.weight.shape[0]
    shared = nn.Module()
    shared.linear_fc1 = _TELinear(dim, 2 * inter, bias=False, dtype=torch.bfloat16)
    shared.linear_fc2 = _TELinear(inter, dim, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        shared.linear_fc1.weight.copy_(torch.cat([expert.w1.weight, expert.w3.weight]))
        shared.linear_fc2.weight.copy_(expert.w2.weight)
    for name in ("w1", "w3", "w2"):
        lora._attach_linear(
            getattr(expert, name), SPEC, f"layers.3.ffn.shared_experts.{name}"
        )
    lora._attach_megatron_shared(shared, {"w1", "w3", "w2"}, SPEC, "3")
    _randomize_b(expert, 9)
    with torch.no_grad():
        shared.linear_fc1.lora_w1.lora_B.weight.copy_(expert.w1.lora.lora_B.weight)
        shared.linear_fc1.lora_w3.lora_B.weight.copy_(expert.w3.lora.lora_B.weight)
        shared.linear_fc2.lora.lora_B.weight.copy_(expert.w2.lora.lora_B.weight)

    ref = {f"layers.3.ffn.shared_experts.{k}": v for k, v in lora.adapters(expert)}
    meg = {
        lora.adapter_name(f"stage.layers.3.ffn.layer.shared_experts.{k}"): v.detach()
        for k, v in shared.named_parameters()
        if ".lora" in k
    }
    assert ref.keys() == meg.keys() and all(torch.equal(ref[k], meg[k]) for k in ref)

    x = torch.randn(5, dim, generator=torch.Generator().manual_seed(10)).to(
        torch.bfloat16
    )
    with torch.no_grad():
        gate, up = shared.linear_fc1(x)[0].chunk(2, dim=-1)
        torch.testing.assert_close(gate, expert.w1(x))
        torch.testing.assert_close(up, expert.w3(x))
        merged_ref = dict(lora.merged(expert))
        (_, fc1), (_, fc2) = lora.merged(shared)
    assert torch.equal(
        fc1, torch.cat([merged_ref["w1.weight"], merged_ref["w3.weight"]])
    )
    assert torch.equal(fc2, merged_ref["w2.weight"])


def _model_with_stacked_shared_expert(layer):
    """A model whose `layer` holds its shared expert the way Megatron's MoE layer does."""
    model = _model(QuantPoints.none())
    old = model.layers[str(layer)].ffn.shared_experts.w1.weight
    inter, dim = old.shape
    moe = nn.Module()
    moe.layer = nn.Module()
    moe.layer.shared_experts = shared = nn.Module()
    shared.linear_fc1 = _TELinear(dim, 2 * inter, bias=False, dtype=old.dtype)
    shared.linear_fc2 = _TELinear(inter, dim, bias=False, dtype=old.dtype)
    model.layers[str(layer)].ffn = moe
    return model, shared


def test_attach_finds_the_shared_expert_megatron_stacks():
    layers = (3, 4)
    model, _ = _model_with_stacked_shared_expert(3)
    targets = tuple(t for t in TARGETS if t.startswith("ffn.shared_experts."))

    lora.attach(model, LoRASpec(rank=4, alpha=4, targets=targets, layers=layers))

    assert {n for n, _ in lora.adapters(model)} == {
        f"layers.3.{t}.lora_{side}.weight" for t in targets for side in "AB"
    }


@pytest.mark.parametrize("half", [0, 1], ids=["w1", "w3"])
def test_one_half_of_the_stacked_shared_expert_can_be_adapted(half):
    model, shared = _model_with_stacked_shared_expert(3)
    target = f"ffn.shared_experts.{('w1', 'w3')[half]}"
    fc1 = shared.linear_fc1
    x = torch.randn(5, fc1.in_features, generator=torch.Generator().manual_seed(11)).to(
        fc1.weight.dtype
    )
    before = fc1(x)[0].detach().chunk(2, dim=-1)

    lora.attach(model, LoRASpec(rank=4, alpha=4, targets=(target,), layers=(3, 4)))
    _randomize_b(fc1, 12)

    assert {n for n, _ in lora.adapters(model)} == {
        f"layers.3.{target}.lora_{side}.weight" for side in "AB"
    }
    after = fc1(x)[0].detach().chunk(2, dim=-1)
    ((name, merged),) = lora.merged(model)
    assert name.endswith("shared_experts.linear_fc1.weight")
    for i, (old, new) in enumerate(zip(fc1.weight.chunk(2), merged.chunk(2))):
        assert torch.equal(old, new) == (i != half)
        assert torch.equal(before[i], after[i]) == (i != half)


def test_targets_can_be_narrowed_to_the_attention():
    model = _model()
    lora.attach(model, LoRASpec(rank=4, alpha=4, targets=("attn.wq_b", "attn.wo_a")))

    trained = {
        name.rsplit(".lora.", 1)[0].split(".", 2)[2]
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    assert trained == {"attn.wq_b", "attn.wo_a"}


def test_the_spec_reads_the_engine_config():
    assert (
        LoRASpec.from_config(None) is None and LoRASpec.from_config({"rank": 0}) is None
    )
    spec = LoRASpec.from_config({"rank": 16, "alpha": 32, "merge": False})
    assert (spec.rank, spec.scale, spec.targets, spec.merge, spec.layers) == (
        16,
        2.0,
        TARGETS,
        False,
        None,
    )
    assert LoRASpec.from_config({"rank": 32, "layers": [20, 40]}).layers == (20, 40)
    with pytest.raises(ValueError, match="indexer.wq_b"):
        LoRASpec.from_config({"rank": 16, "targets": ["indexer.wq_b"]})
    with pytest.raises(ValueError, match="first, end"):
        LoRASpec.from_config({"rank": 16, "layers": [40, 20]})
    # an empty list is a mistake, not the default
    with pytest.raises(ValueError, match="none"):
        LoRASpec.from_config({"rank": 16, "targets": []})
    with pytest.raises(ValueError, match="first, end"):
        LoRASpec.from_config({"rank": 16, "layers": []})
    # attached twice, its delta would be added twice and sent once
    with pytest.raises(ValueError, match="name one twice"):
        LoRASpec.from_config({"rank": 16, "targets": ["attn.wq_a", "attn.wq_a"]})


LATE = LoRASpec(rank=4, alpha=8, layers=(4, 8))


def test_adapters_can_be_limited_to_a_range_of_layers():
    model = _model()
    lora.attach(model, LATE)

    trained = {
        int(name.split(".")[1])
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    assert trained == {4, 5, 6, 7}
    assert model.grad_from == "4"


def test_backward_stops_at_the_first_adapted_layer():
    """With every layer recomputed, a layer in the graph runs its FFN three times (forward, the
    layer's recompute, the part's); layers before the first adapted one run it once. The
    adapters' gradients are still those of a model that recomputes nothing."""
    plain, recomputed = _model(), _model(recompute=True)
    for m in (plain, recomputed):
        lora.attach(m, LATE)
        _randomize_b(m, 7)
    calls = {int(key): 0 for key in recomputed.layers}

    def count(key):
        def hook(_module, _args):
            calls[key] += 1

        return hook

    for key, block in recomputed.layers.items():
        block.ffn.register_forward_pre_hook(count(int(key)))
    ids = _ids(8)

    for m in (plain, recomputed):
        m(ids).logsumexp(-1).mean().backward()

    assert calls == {0: 1, 1: 1, 2: 1, 3: 1, 4: 3, 5: 3, 6: 3, 7: 3}
    want = {n: p.grad for n, p in plain.named_parameters() if p.requires_grad}
    got = {n: p.grad for n, p in recomputed.named_parameters() if p.requires_grad}
    assert want.keys() == got.keys()
    for name, grad in want.items():
        assert grad is not None and grad.abs().sum() > 0, name
        assert torch.equal(got[name], grad), name


def test_a_stage_without_an_adapted_layer_is_refused():
    with pytest.raises(ValueError, match="none of the adapted layers"):
        lora.attach(_model(), LoRASpec(rank=4, alpha=8, layers=(8, 40)))


ROUTED = LoRASpec(rank=4, alpha=8, targets=(*TARGETS, ROUTED_EXPERTS), merge=False)
LIMIT = 1.5


class _Grouped(nn.Module):
    """Megatron's TE grouped linear as the adapters see it: ``weight{k}`` [out, in] per local
    expert; rows sorted by expert and the rows per expert in, (output, None) out."""

    def __init__(self, n, in_features, out_features, seed=0):
        super().__init__()
        self.num_gemms = n
        g = torch.Generator().manual_seed(seed)
        for k in range(n):
            w = (
                torch.randn(out_features, in_features, generator=g, dtype=torch.float64)
                / in_features**0.5
            )
            self.register_parameter(f"weight{k}", nn.Parameter(w))

    def forward(self, x, splits):
        return (
            torch.cat(
                [
                    rows @ getattr(self, f"weight{k}").t()
                    for k, rows in enumerate(x.split(splits))
                ]
            ),
            None,
        )


class _Experts(nn.Module):
    """TEGroupedMLP's forward, unfused: fc1, the clamped SwiGLU, the routing weight, fc2."""

    def __init__(self, n, dim, inter, seed):
        super().__init__()
        self.linear_fc1, self.linear_fc2 = _Grouped(n, dim, 2 * inter, seed), _Grouped(
            n, inter, dim, seed + 1
        )

    def forward(self, x, splits, probs):
        gate, up = self.linear_fc1(x, splits)[0].chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)
        return self.linear_fc2(act * probs[:, None], splits)[0]


class _MegatronMoE(nn.Module):
    """What the routed-expert adapters read of a `MegatronMoE`."""

    def __init__(self, n_local=3, ep_rank=1, dim=16, inter=8, seed=0):
        super().__init__()
        self.layer = nn.Module()
        self.layer.experts = _Experts(n_local, dim, inter, seed)
        self.n_local, self.ep_rank, self.hosted = n_local, ep_rank, ()


def _stage(**kw):
    stage = nn.Module()
    stage.ffn = _MegatronMoE(**kw)
    lora._attach_routed(stage.ffn, ROUTED, "5")
    return stage


def _routed_rows(splits=(4, 0, 5), dim=16, seed=3):
    g = torch.Generator().manual_seed(seed)
    n = sum(splits)
    x = torch.randn(n, dim, generator=g, dtype=torch.float64)
    return x, list(splits), torch.rand(n, generator=g, dtype=torch.float64)


def test_the_routed_experts_are_adapted_only_on_request_and_never_merged():
    assert ROUTED_EXPERTS not in LoRASpec.from_config({"rank": 4}).targets
    with pytest.raises(ValueError, match="merge: false"):
        LoRASpec(rank=4, alpha=8, targets=(ROUTED_EXPERTS,))
    with pytest.raises(ValueError, match="needs the Megatron MoE"):
        lora.attach(_model(), ROUTED)


def test_a_rank_of_zero_and_expert_replicas_are_refused():
    with pytest.raises(ValueError, match="rank must be positive"):
        LoRASpec(rank=0, alpha=8)
    stage = nn.Module()
    stage.ffn = _MegatronMoE()
    stage.ffn.hosted = (1,)
    with pytest.raises(ValueError, match="does not take expert replicas"):
        lora._attach_routed(stage.ffn, ROUTED, "5")


def test_a_rank_the_grouped_gemm_cannot_take_is_refused_on_a_gpu():
    ffn = _MegatronMoE()
    fc1 = ffn.layer.experts.linear_fc1
    shape = fc1.weight0.shape
    del fc1.weight0
    fc1.weight0 = types.SimpleNamespace(is_cuda=True, shape=shape)
    with pytest.raises(ValueError, match="multiple of 8 on a GPU, got 4"):
        lora._attach_routed(ffn, ROUTED, "5")


def test_routed_expert_adapters_start_as_a_no_op():
    plain, stage = _MegatronMoE(), _stage()
    x, splits, probs = _routed_rows()

    with torch.no_grad():
        assert torch.equal(
            stage.ffn.layer.experts(x, splits, probs),
            plain.layer.experts(x, splits, probs),
        )


def test_each_expert_computes_its_base_plus_a_shared_outer_low_rank_delta():
    """Against each expert's weights with its adapters merged in, in float64: gate_up gets
    scale * B_e @ A, down gets scale * B @ A_e, where A of gate_up and B of down are the layer's.
    """
    stage = _stage()
    experts, ad = stage.ffn.layer.experts, stage.ffn.layer.experts.lora
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for p in (ad.fc2_lora_b, *(b for b, _ in ad.per_expert())):
            p.copy_(0.3 * torch.randn(p.shape, generator=g, dtype=torch.float64))
    x, splits, probs = _routed_rows()
    x.requires_grad_(True)
    leaves = [x, ad.fc1_lora_a, ad.fc2_lora_b, ad.fc1_lora_b, ad.fc2_lora_a]

    def merged():
        out = []
        for k, (rows, p) in enumerate(zip(x.split(splits), probs.split(splits))):
            b1, a2 = ad.per_expert()[k]
            w1 = (
                getattr(experts.linear_fc1, f"weight{k}")
                + ad.scale * b1 @ ad.fc1_lora_a
            )
            w2 = (
                getattr(experts.linear_fc2, f"weight{k}")
                + ad.scale * ad.fc2_lora_b @ a2
            )
            gate, up = (rows @ w1.t()).chunk(2, dim=-1)
            act = torch.nn.functional.silu(gate.clamp(max=LIMIT)) * up.clamp(
                -LIMIT, LIMIT
            )
            out.append((act * p[:, None]) @ w2.t())
        return torch.cat(out)

    got, want = experts(x, splits, probs), merged()
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    cot = torch.randn(got.shape, generator=g, dtype=torch.float64)
    for a, b in zip(
        torch.autograd.grad(got, leaves, cot), torch.autograd.grad(want, leaves, cot)
    ):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(lambda *_: experts(x, splits, probs), leaves)


def test_routed_expert_adapters_go_out_per_global_expert_alike_on_every_replica():
    first, second = _stage(seed=0), _stage(seed=7)
    a, b = dict(lora.adapters(first)), dict(lora.adapters(second))

    p = "layers.5.ffn.experts"
    assert list(a) == [
        f"{p}.lora_gate_up_A.weight",
        f"{p}.lora_down_B.weight",
        *(
            f"{p}.{e}.lora_{w}.weight"
            for e in (3, 4, 5)
            for w in ("gate_up_B", "down_A")
        ),
    ]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    shapes = [
        a[f"{p}.{n}.weight"].shape
        for n in ("lora_gate_up_A", "lora_down_B", "3.lora_gate_up_B", "3.lora_down_A")
    ]
    assert shapes == [(4, 16), (16, 4), (16, 4), (4, 8)]
    assert not torch.equal(
        a[f"{p}.3.lora_down_A.weight"], a[f"{p}.4.lora_down_A.weight"]
    )


def test_the_experts_own_factors_are_expert_parameters_stacked_over_the_local_experts():
    stage = _stage()
    experts = stage.ffn.layer.experts
    ad = experts.lora
    assert ad.fc1_lora_b.shape == (3, 16, 4) and ad.fc2_lora_a.shape == (3, 4, 8)
    assert all(
        getattr(p, "allreduce", True)
        for p in (ad.fc1_lora_a, ad.fc2_lora_b, ad.fc1_lora_b, ad.fc2_lora_a)
    )

    plain = _MegatronMoE()
    for k in range(3):
        for linear in (plain.layer.experts.linear_fc1, plain.layer.experts.linear_fc2):
            getattr(linear, f"weight{k}").allreduce = False
    lora._attach_routed(plain, ROUTED, "5")
    ad = plain.layer.experts.lora
    assert not ad.fc1_lora_b.allreduce and not ad.fc2_lora_a.allreduce
    assert getattr(ad.fc1_lora_a, "allreduce", True) and getattr(
        ad.fc2_lora_b, "allreduce", True
    )


def test_the_grouped_gemm_takes_each_experts_rows_as_the_loop_does(monkeypatch):
    """On the GPU the deltas go through `torch._grouped_mm` over the experts' segments of rows;
    in bfloat16 it gives what a GEMM per segment gives, empty segments included, forward and backward.
    """
    g = torch.Generator().manual_seed(5)
    splits = [8, 0, 24, 16]
    x = torch.randn(48, 32, generator=g).bfloat16().requires_grad_(True)
    w = torch.randn(4, 64, 32, generator=g).bfloat16().requires_grad_(True)
    offs = torch.tensor(splits).cumsum(0).to(torch.int32)

    grouped = lora._segment_mm(x, w.transpose(1, 2), splits, offs)
    looped = lora._segment_mm(x, w.transpose(1, 2), splits, None)
    assert torch.equal(grouped, looped)
    cot = torch.randn(grouped.shape, generator=g).bfloat16()
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            torch.autograd.grad(grouped, (x, w), cot),
            torch.autograd.grad(looped, (x, w), cot),
        )
    )
    assert lora._segment_offsets(splits, torch.device("cpu")) is None


def test_routed_expert_deltas_go_into_the_grouped_linears_outputs_in_place():
    stage = _stage()
    experts, ad = stage.ffn.layer.experts, stage.ffn.layer.experts.lora
    g = torch.Generator().manual_seed(6)
    with torch.no_grad():
        ad.fc1_lora_b.normal_(generator=g)
        ad.fc2_lora_b.normal_(generator=g)
    x, splits, _ = _routed_rows()
    h = torch.randn(x.shape[0], 8, generator=g, dtype=torch.float64)
    base = {}
    for name in ("linear_fc1", "linear_fc2"):
        getattr(experts, name).register_forward_hook(
            lambda m, a, out, name=name: base.__setitem__(
                name, (out[0], out[0].clone())
            ),
            prepend=True,
        )

    with torch.no_grad():
        for name, rows in (("linear_fc1", x), ("linear_fc2", h)):
            out = getattr(experts, name)(rows, splits)
            assert out[0] is base[name][0]
            assert not torch.equal(out[0], base[name][1])


class _ViewOf(torch.autograd.Function):
    """A grouped linear's output as TE's custom Function returns it: a view made inside the Function."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return (x @ w.t()).reshape(-1).view(x.shape[0], -1)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        return g @ w, g.t() @ x


class _GroupedView(_Grouped):
    """One expert, its output the view `_ViewOf` returns."""

    def forward(self, x, splits):
        return _ViewOf.apply(x, self.weight0), None


@pytest.mark.parametrize("trained_input", [True, False])
def test_routed_expert_deltas_train_through_a_grouped_linear_that_returns_a_view(
    trained_input,
):
    """TE's grouped linear returns its output as a view made inside a custom Function, which autograd
    will not modify in place while it records: the deltas go in out of place there, with the same values.
    In the lowest layer with adapters nothing below is trained, so the view itself needs no gradient.
    """
    stage = _stage()
    experts, ad = stage.ffn.layer.experts, stage.ffn.layer.experts.lora
    g = torch.Generator().manual_seed(8)
    with torch.no_grad():
        ad.fc1_lora_b.normal_(generator=g)
        ad.fc2_lora_b.normal_(generator=g)
    x, splits, probs = _routed_rows(splits=(9,))
    for name in ("linear_fc1", "linear_fc2"):
        getattr(experts, name).requires_grad_(False)
    x.requires_grad_(trained_input)
    trained = (ad.fc1_lora_b, ad.fc2_lora_b, *([x] if trained_input else []))
    want = experts(x, splits, probs)
    grads = torch.autograd.grad(want.sum(), trained)
    for name in ("linear_fc1", "linear_fc2"):
        lin = getattr(experts, name)
        view = _GroupedView(1, lin.weight0.shape[1], lin.weight0.shape[0])
        view.weight0 = lin.weight0
        view._forward_hooks = lin._forward_hooks
        setattr(experts, name, view)

    got = experts(x, splits, probs)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    for a, b in zip(torch.autograd.grad(got.sum(), trained), grads):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_the_ranks_buffers_give_every_expert_its_own_factors_back():
    """What a weight sync sends of two EP ranks, by global expert index."""
    stages = [_stage(ep_rank=rank, seed=rank) for rank in range(2)]
    g = torch.Generator().manual_seed(14)
    want = {}
    for stage in stages:
        module = stage.ffn.layer.experts.lora
        with torch.no_grad():
            for p in module.parameters():
                p.copy_(torch.randn(p.shape, generator=g))
        want.update(module.factors()[2:])
    buffers = [(r, lora.routed_expert_buffer(s)[0]) for r, s in enumerate(stages)]
    mods = lora.routed_expert_buffer(stages[0])[1]

    got = lora.routed_expert_factors(mods, buffers)

    assert len(got) == len(want) == 2 * 2 * 3
    for name, tensor in got:
        assert torch.equal(tensor, want[name]), name
    shared = lora.routed_shared_factors(mods)
    assert [name.rsplit(".", 2)[1] for name, _ in shared] == [
        "lora_gate_up_A",
        "lora_down_B",
    ]
    for (_, tensor), (_, own) in zip(
        shared, stages[0].ffn.layer.experts.lora.factors()
    ):
        assert torch.equal(tensor, own)


def test_a_buffer_that_does_not_fit_the_layout_is_refused() -> None:
    stage = _stage()
    buffer, mods = lora.routed_expert_buffer(stage)
    assert buffer.numel() == 3 * (16 * 4 + 4 * 8)
    with pytest.raises(ValueError, match="layout"):
        lora.routed_expert_factors(mods, [(0, torch.cat([buffer, buffer[:1]]))])
    assert lora.routed_expert_buffer(torch.nn.Linear(2, 2)) == (None, [])


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the grouped GEMM is the GPU's"
)
def test_the_grouped_gemm_is_the_loop_over_the_experts():
    """With an expert that got no row, and offsets copied without blocking."""
    splits = [40, 0, 7, 81]
    g = torch.Generator().manual_seed(12)
    x = torch.randn(sum(splits), 16, generator=g).to("cuda", torch.bfloat16)
    w = torch.randn(len(splits), 16, 48, generator=g).to("cuda", torch.bfloat16)
    offs = lora._segment_offsets(splits, x.device)

    got = lora._segment_mm(x, w, splits, offs)

    assert offs.tolist() == [40, 40, 47, 128] and got.dtype == torch.bfloat16
    want = lora._segment_mm(x.double(), w.double(), splits, None)
    torch.testing.assert_close(got.double(), want, rtol=2e-2, atol=2e-2)
