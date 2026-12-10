# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi row-sharded residual and MoE tail on CPU-simulated TP ranks."""

import ast
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

kimi = module_dispatch_ops = kimi_k3_ops = tp_rows = None


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global kimi, module_dispatch_ops, kimi_k3_ops, tp_rows
    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
        module_dispatch_ops = load("atom.model_ops.module_dispatch_ops")
        kimi_k3_ops = load("atom.model_ops.kimi_k3")
        tp_rows = load("atom.distributed.tp_rows")
        yield
    kimi = module_dispatch_ops = kimi_k3_ops = tp_rows = None


WORLD, HIDDEN, LATENT, EXPERTS = 8, 16, 8, 4


class _Collectives:
    """In-process TP group: one thread per rank, collectives meet at a barrier."""

    def __init__(self) -> None:
        self.barrier = threading.Barrier(WORLD, timeout=30)
        self.slots = [None] * WORLD

    def _exchange(self, rank, x):
        self.slots[rank] = x
        self.barrier.wait()
        inputs = list(self.slots)
        self.barrier.wait()
        return inputs

    def total(self, rank, x):
        # Round the exact sum once for both all-reduce and reduce-scatter.
        return torch.stack(self._exchange(rank, x)).double().sum(0).to(x.dtype)

    def gather(self, rank, x):
        parts = self._exchange(rank, x)
        assert len({part.shape for part in parts}) == 1, "ragged all_gather"
        return torch.cat(parts)


@pytest.fixture
def ranks(monkeypatch):
    local = threading.local()

    def reduce_scatter_tensor(x, use_custom=False, dim=0):
        assert dim == 0 and x.shape[0] % WORLD == 0
        return local.comm.total(local.rank, x).chunk(WORLD)[local.rank].clone()

    def all_gather(x, use_custom=False, dim=0):
        assert dim == 0
        return local.comm.gather(local.rank, x)

    group = SimpleNamespace(
        reduce_scatter_tensor=reduce_scatter_tensor, all_gather=all_gather
    )
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_rank", lambda: local.rank)
    monkeypatch.setattr(
        kimi,
        "tensor_model_parallel_all_reduce",
        lambda x: local.comm.total(local.rank, x),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def run(fn):
        comm = _Collectives()

        def on_rank(rank):
            local.rank, local.comm = rank, comm
            return fn(rank)

        with ThreadPoolExecutor(WORLD) as pool:
            return list(pool.map(on_rank, range(WORLD)))

    return run


class _Stub(nn.Module):
    """Stands in for a sub-module class; the test sets `fn` after `__init__`."""

    allows_concurrent_shared_stream = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


@pytest.fixture(autouse=True)
def stub_block_parts(monkeypatch):
    empty_like = torch.empty_like

    def poisoned_empty_like(*args, **kwargs):
        out = empty_like(*args, **kwargs)
        return out.fill_(float("nan")) if out.is_floating_point() else out

    monkeypatch.setattr(torch, "empty_like", poisoned_empty_like)
    for name in ("ReplicatedLinear", "FusedMoE", "KimiMLP", "RMSNorm"):
        monkeypatch.setattr(kimi, name, _Stub)
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: WORLD)
    config = SimpleNamespace(
        enable_tbo=False,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(kimi, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(module_dispatch_ops, "get_current_atom_config", lambda: config)
    return config


def _weights():
    gen = torch.Generator().manual_seed(3)
    shapes = {
        "gate": (HIDDEN, EXPERTS),
        "down": (HIDDEN, LATENT),
        "up": (LATENT, HIDDEN),
        "shared": (HIDDEN, HIDDEN),
    }
    return {
        name: torch.randn(*shape, generator=gen).to(torch.bfloat16)
        for name, shape in shapes.items()
    }


def _block(w, rank, up_rows):
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        num_experts=EXPERTS,
        num_experts_per_token=2,
        routed_expert_hidden_size=LATENT,
        moe_intermediate_size=HIDDEN,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_shared_experts=1,
        latent_moe_use_norm=True,
        rms_norm_eps=1e-6,
    )
    block = kimi.KimiSparseMoeBlock(
        config, prefix=f"rank{rank}.mlp", alt_stream=object()
    )
    share = (rank + 1) / (WORLD * (WORLD + 1) / 2)
    block.gate.fn = lambda x: x @ w["gate"]
    block.routed_expert_down_proj.fn = lambda x: x @ w["down"]
    block.experts.fn = lambda x, logits: share * torch.tanh(
        x * logits.sum(-1, keepdim=True)
    )
    block.shared_experts.fn = lambda x: share * torch.tanh(x @ w["shared"])
    # Normalize in FP32 so CPU BF16 rounding is independent of row count.
    block.routed_expert_norm.fn = lambda x: (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    ).to(x.dtype)

    def up_proj(x):
        up_rows.append(x.shape[0])
        return x @ w["up"]

    block.routed_expert_up_proj.fn = up_proj
    return block


def _base_and_op_target(ranks, tokens, target=None):
    w = _weights()
    gen = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=gen).to(torch.bfloat16)
    target = target or (lambda block, x: block.single_stream_split_moe_forward(x))

    def on_rank(rank):
        up_rows = []
        block = _block(w, rank, up_rows)
        base = block.split_moe_forward(x)
        return base, target(block, x), up_rows

    return ranks(on_rank)


@pytest.mark.parametrize("tokens", [8192, 8197])
@pytest.mark.parametrize("threshold", ["0", "4"])
def test_moe_entry_keeps_base_pair_when_decoder_owns_row_sharding(
    ranks, monkeypatch, tokens, threshold
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", threshold)
    for (routed, shared), (routed_out, shared_out), up_rows in _base_and_op_target(
        ranks, tokens, lambda block, x: block.forward(x)
    ):
        assert up_rows == [tokens, tokens]
        assert torch.equal(routed_out, routed) and torch.equal(shared_out, shared)


@pytest.mark.parametrize(
    "dtype,prefix_value,routed_value,shared_value",
    [
        (torch.bfloat16, 2**-8, 1.0, 2**-8),
        (torch.bfloat16, 2**25, -(2**25), 1.0),
        (torch.float32, 2**25, -(2**25), 1.0),
    ],
)
def test_local_row_sum_matches_prefix_first_fp32_fold(
    dtype, prefix_value, routed_value, shared_value
):
    prefix = torch.full((3, HIDDEN), prefix_value, dtype=dtype)
    routed = torch.full_like(prefix, routed_value)
    shared = torch.full_like(prefix, shared_value)
    before = [x.clone() for x in (prefix, routed, shared)]
    rows = SimpleNamespace(scatter=lambda x: x, gather=lambda x: x)
    block = SimpleNamespace(
        gate=lambda x: None,
        routed_expert_down_proj=lambda x: x,
        experts=lambda x, logits: routed,
        _apply_routed_norm_and_up_proj=lambda x: x,
        shared_experts=lambda x: shared,
    )
    got = kimi.KimiSparseMoeBlock.row_sharded_moe(block, prefix, rows, prefix)
    expected = ((prefix.float() + routed.float()) + shared.float()).to(dtype)
    old = (routed + shared) + prefix
    assert not torch.equal(old, expected)
    assert torch.equal(got, expected) and got.dtype == dtype
    assert all(
        torch.equal(value, copy)
        for value, copy in zip((prefix, routed, shared), before)
    )
    assert got.data_ptr() not in {
        value.data_ptr() for value in (prefix, routed, shared)
    }


def test_post_attention_and_nested_split_use_direct_eager_callers(monkeypatch):
    x = torch.ones(2, HIDDEN)
    block = SimpleNamespace(
        _use_dual_stream=True,
        _defer_shared_add=True,
        _dual_stream_token_threshold=4,
        _dual_stream_decode_token_threshold=4,
        prefix="eager.moe",
        dual_stream_split_moe_forward=lambda x: (x + 2, x + 3),
        single_stream_split_moe_forward=lambda x: (x + 2, x + 3),
    )
    block.forward = MethodType(kimi.KimiSparseMoeBlock.forward, block)
    layer = SimpleNamespace(post_attention_op=True, layer_name="eager.layer")
    layer.post_attention_forward = lambda x, prefix, bank: (prefix, *block.forward(x))
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={block.prefix: block, layer.layer_name: layer}
        )
    )
    monkeypatch.setattr(module_dispatch_ops, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(kimi, "get_current_atom_config", lambda: config)
    # The model's entrypoints must use the returned callers, not torch.ops.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        got = kimi.KimiDecoderLayer._post_attention(layer, x, x, None)
    for name in (
        "aiter::kimi_k3_post_attention_forward",
        "aiter::maybe_dual_stream_split_forward",
    ):
        events = [event for event in prof.events() if event.name == name]
        assert events and all(event.is_user_annotation for event in events)
    assert torch.equal(got[0], x) and torch.equal(got[1], x + 2)
    assert torch.equal(got[2], x + 3)


def test_post_attention_caller_keeps_fake_tensor_dispatch(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    def no_owner_lookup():
        pytest.fail("fake dispatch must not inspect a production module")

    monkeypatch.setattr(kimi, "get_current_atom_config", no_owner_lookup)
    layer = SimpleNamespace(post_attention_op=True, layer_name="unbound.fake.layer")
    with FakeTensorMode():
        x = torch.empty(5, HIDDEN)
        out = kimi.KimiDecoderLayer._post_attention(layer, x, None, None)
        assert len(out) == 3
        assert all(value.shape == x.shape and value.dtype == x.dtype for value in out)


def test_shared_stream_capability_keeps_short_steps_single_stream(ranks, monkeypatch):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "4")
    monkeypatch.setattr(_Stub, "allows_concurrent_shared_stream", False)
    for (routed, shared), (routed_out, shared_out), up_rows in _base_and_op_target(
        ranks, 2, lambda block, x: block.forward(x)
    ):
        assert up_rows == [2, 2]
        assert torch.equal(routed_out, routed) and torch.equal(shared_out, shared)


def test_forward_with_tbo_enabled_keeps_the_base_pair(
    ranks, monkeypatch, stub_block_parts
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    stub_block_parts.enable_tbo = True
    tokens = 8197
    for (routed, shared), (routed_out, shared_out), up_rows in _base_and_op_target(
        ranks, tokens, lambda block, x: block.forward(x)
    ):
        assert up_rows == [tokens, tokens]
        assert torch.equal(routed_out, routed) and torch.equal(shared_out, shared)


@pytest.mark.parametrize(
    "tokens,sharded", [(4095, False), (4096, True)], ids=["below-floor", "at-floor"]
)
def test_row_floor(logged, monkeypatch, tokens, sharded):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    layers = _layers(BLOCK + 1)
    inputs = _inputs(tokens)
    for _, log in logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs))):
        launches = [name for name, _ in log]
        assert launches.count("reduce_scatter") == (3 if sharded else 0)
        assert launches.count("all_reduce") == (0 if sharded else 3)


@pytest.mark.parametrize(
    "threshold,capturing,tbo_step",
    [
        ("8197", False, False),
        ("8198", False, False),
        ("4", True, False),
        ("4", False, True),
    ],
    ids=["at-threshold", "below-threshold", "graph-capture", "tbo-step"],
)
def test_base_pair_kept_bit_for_bit(ranks, monkeypatch, threshold, capturing, tbo_step):
    tokens = 8197
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", threshold)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(kimi, "tbo_active", lambda: tbo_step)
    results = _base_and_op_target(ranks, tokens)
    for (routed, shared), (routed_out, shared_out), up_rows in results:
        assert up_rows == [tokens, tokens]
        assert torch.equal(routed_out, routed) and torch.equal(shared_out, shared)


BLOCK = 4  # layer 4 closes an attention-residual block, layer 5 does not
_events = threading.local()


def _logs(name, fn):

    def run(x, *args, **kwargs):
        _events.log.append((name, x.shape[0]))
        return fn(x, *args, **kwargs)

    return run


def _torch_attn_res(
    prefix,
    block_residual,
    score_weight,
    eps,
    add_hidden=None,
    out_norm_weight=None,
    out_eps=1e-6,
    add_hidden2=None,
    quant_dtype=None,
    num_blocks=None,
    close_block=False,
):
    """Attention residual and output RMS norm in FP32 torch."""
    assert quant_dtype is None
    bank = block_residual
    if num_blocks is not None:
        block_residual = block_residual[:, :num_blocks]
    ps = prefix.float()
    for add in (add_hidden, add_hidden2):
        if add is not None:
            ps = ps + add.float()
    cands = torch.cat([block_residual.float(), ps[:, None]], 1)
    scores = (cands * score_weight).sum(-1) * torch.rsqrt(cands.pow(2).mean(-1) + eps)
    y = (scores.softmax(-1)[..., None] * cands).sum(1)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + out_eps)
    y = y * out_norm_weight.float()
    prefix_out = prefix if add_hidden is None else ps.to(prefix.dtype)
    if close_block:
        bank[:, num_blocks].copy_(prefix_out)
        prefix_out = None
    return y.to(prefix.dtype), prefix_out


class _Attention(nn.Module):
    """This rank's share of a KDA mixer's output, all-reduced unless the layer
    turns `o_proj.reduce_results` off, as RowParallelLinear does."""

    fuse_input_norm_quant = False
    input_quant_prefix = "self_attn.in_proj"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.o_proj = SimpleNamespace(reduce_results=True)

    def forward(self, x):
        _events.log.append(("attention", x.shape[0]))
        out = self.share * torch.tanh(x @ self.w)
        if self.o_proj.reduce_results:
            out = kimi.tensor_model_parallel_all_reduce(out)
        return out


@pytest.fixture
def logged(ranks, monkeypatch):
    group = tp_rows.get_tp_group()
    logged_group = SimpleNamespace(
        reduce_scatter_tensor=_logs("reduce_scatter", group.reduce_scatter_tensor),
        all_gather=_logs("all_gather", group.all_gather),
    )
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: logged_group)
    all_reduce = _logs("all_reduce", kimi.tensor_model_parallel_all_reduce)
    monkeypatch.setattr(kimi, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(
        kimi_k3_ops, "apply_attn_res", _logs("attn_res", _torch_attn_res)
    )

    def run(fn):
        def on_rank(rank):
            _events.log = []
            return fn(rank), _events.log

        return ranks(on_rank)

    return run


def _layers(layer_num):
    w = _weights()
    gen = torch.Generator().manual_seed(layer_num)
    w_attn = (torch.randn(HIDDEN, HIDDEN, generator=gen) / HIDDEN**0.5).bfloat16()
    score_weights = torch.randn(2, HIDDEN, generator=gen)
    norm_weights = (1 + 0.1 * torch.randn(2, HIDDEN, generator=gen)).bfloat16()
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        rms_norm_eps=1e-6,
        num_experts=4,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        kimi_kda_layers=[layer_num],
        attn_res_block_size=BLOCK,
    )
    layers = []
    for rank in range(WORLD):
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
            block = _block(w, rank, [])
            for name in (
                "gate",
                "routed_expert_down_proj",
                "experts",
                "routed_expert_norm",
                "routed_expert_up_proj",
                "shared_experts",
            ):
                stub = getattr(block, name)
                stub.fn = _logs(name, stub.fn)
            patch.setattr(kimi, "KimiSparseMoeBlock", lambda *a, b=block, **k: b)
            patch.setattr(kimi, "KimiKDAAttention", _Attention)
            layer = kimi.KimiDecoderLayer(
                SimpleNamespace(hf_config=config, quant_config=None),
                prefix=f"rank{rank}.layers.{layer_num}",
                layer_num=layer_num,
            )
        layer.self_attn.w = w_attn
        layer.self_attn.share = (rank + 1) / (WORLD * (WORLD + 1) / 2)
        layer.self_attention_attn_res.score_weight = score_weights[0]
        layer.mlp_attn_res.score_weight = score_weights[1]
        layer.input_layernorm.weight = norm_weights[0]
        layer.post_attention_layernorm.weight = norm_weights[1]
        layers.append(layer)
    return layers


def _inputs(tokens):
    gen = torch.Generator().manual_seed(tokens)
    x, add, add2 = torch.randn(3, tokens, HIDDEN, generator=gen).bfloat16()
    bank = torch.randn(tokens, 2, HIDDEN, generator=gen).bfloat16()
    return x, bank, add, add2


def _base_forward(layer, x, bank, add, add2):
    """Replicated attention reduction, residual and FFN before the new op."""
    o_proj = layer.self_attn.o_proj
    reduce_results, o_proj.reduce_results = o_proj.reduce_results, True
    try:
        h, prefix = layer.self_attention_attn_res(x, bank, add, add2)
        bank, prefix = layer.self_attention_attn_res.maybe_close_block(prefix, bank)
        h, prefix = layer.mlp_attn_res(prefix, bank, layer.self_attn(h))
        h, shared = layer._ffn(h)
    finally:
        o_proj.reduce_results = reduce_results
    return prefix, h, shared, bank


@pytest.mark.parametrize("layer_num", [4, 5], ids=["block-closes", "mid-block"])
@pytest.mark.parametrize("tokens", [4096, 4101])
def test_row_sharded_layer_sums_to_the_base(logged, monkeypatch, tokens, layer_num):
    layers = _layers(layer_num)
    inputs = _inputs(tokens)
    base = logged(
        lambda rank: _base_forward(layers[rank], *(x.clone() for x in inputs))
    )

    def unexpected_moe_entry(*args, **kwargs):
        pytest.fail("the admitted decoder path must call the row tail directly")

    for layer in layers:
        monkeypatch.setattr(layer.block_sparse_moe, "forward", unexpected_moe_entry)
    rows = logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs)))

    chunk = -(-tokens // WORLD)
    padded = chunk * WORLD
    for (want, _), (got, log) in zip(base, rows):
        assert log == [
            ("attn_res", tokens),
            ("attention", tokens),
            ("reduce_scatter", padded),
            ("attn_res", chunk),
            ("all_gather", chunk),
            ("gate", tokens),
            ("routed_expert_down_proj", tokens),
            ("experts", tokens),
            ("reduce_scatter", padded),
            ("routed_expert_norm", chunk),
            ("routed_expert_up_proj", chunk),
            ("shared_experts", tokens),
            ("reduce_scatter", padded),
            ("all_gather", chunk),
        ]
        residual, routed, shared, bank = got
        assert not routed.any() and not shared.any()
        assert len({t.data_ptr() for t in (residual, routed, shared)}) == 3
        assert torch.equal(bank, want[3])
        # apply_attn_res folds the prefix, then routed, then shared in FP32.
        exact = ((want[0].float() + want[1].float()) + want[2].float()).to(
            residual.dtype
        )
        torch.testing.assert_close(residual, exact, rtol=0, atol=0)
        assert torch.equal(kimi.KimiDecoderLayer.aux_hidden_state(got), residual)
        cloned = tuple(x.clone() for x in got)
        assert torch.equal(kimi.KimiDecoderLayer.aux_hidden_state(cloned), residual)


@pytest.mark.parametrize(
    "threshold,capturing,tbo_step",
    [("4096", False, False), ("4", True, False), ("4", False, True)],
    ids=["at-threshold", "graph-capture", "tbo-step"],
)
@pytest.mark.parametrize("layer_num", [4, 5], ids=["block-closes", "mid-block"])
def test_base_kernels_launch_in_order(
    logged, monkeypatch, threshold, capturing, tbo_step, layer_num
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(kimi, "tbo_active", lambda: tbo_step)
    layers = _layers(layer_num)
    # _layers disables streams when constructing blocks for CPU execution.
    for layer in layers:
        layer.block_sparse_moe._dual_stream_token_threshold = int(threshold)
    inputs = _inputs(4096)
    base = logged(
        lambda rank: _base_forward(layers[rank], *(x.clone() for x in inputs))
    )
    got = logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs)))
    for (want, want_log), (out, log) in zip(base, got):
        assert log == want_log
        assert log.count(("all_reduce", 4096)) == 3
        assert all(torch.equal(a, b) for a, b in zip(out, want))


def test_below_row_floor_all_reduces(logged, monkeypatch):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    layers = _layers(BLOCK + 1)
    inputs = _inputs(4095)
    base = logged(
        lambda rank: _base_forward(layers[rank], *(x.clone() for x in inputs))
    )
    got = logged(lambda rank: layers[rank](None, *(x.clone() for x in inputs)))
    for (want, want_log), (out, log) in zip(base, got):
        assert log == want_log
        assert all(torch.equal(a, b) for a, b in zip(out, want))


@pytest.mark.parametrize(
    "tokens,threshold,expected",
    [
        (4095, None, False),
        (4096, None, True),
        (8192, "8192", False),
        (8193, "8192", True),
    ],
)
def test_row_gate_intersects_floor_and_strict_stream_threshold(
    ranks, monkeypatch, tokens, threshold, expected
):
    if threshold is None:
        monkeypatch.delenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", threshold)
    block = _block(_weights(), 0, [])
    assert block.takes_row_tail(tokens) is expected


@pytest.mark.parametrize("threshold,first_row_tail", [(8192, 8193), (4, 4096)])
def test_row_gate_caches_stream_threshold_at_construction(
    ranks, monkeypatch, threshold, first_row_tail
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", str(threshold))
    block = _block(_weights(), 0, [])

    def unexpected_env_read(name):
        pytest.fail(f"row gate read environment after construction: {name}")

    monkeypatch.setattr(kimi.envs, "__getattr__", unexpected_env_read)
    assert not block.takes_row_tail(first_row_tail - 1)
    assert block.takes_row_tail(first_row_tail)


@pytest.mark.parametrize(
    "world,latent,shared,tbo,eligible",
    [
        (WORLD, LATENT, 1, False, True),
        (1, LATENT, 1, False, False),
        (2, LATENT, 1, False, False),
        (4, LATENT, 1, False, False),
        (WORLD, None, 1, False, False),
        (WORLD, LATENT, 0, False, False),
        (WORLD, LATENT, 1, True, False),
    ],
)
def test_constructor_limits_row_dispatch(
    monkeypatch, stub_block_parts, world, latent, shared, tbo, eligible
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    config = _block(_weights(), 0, []).config
    config.routed_expert_hidden_size, config.num_shared_experts = latent, shared
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: world)
    stub_block_parts.enable_tbo = tbo
    block = kimi.KimiSparseMoeBlock(config, prefix="scope", alt_stream=object())
    assert block.row_shardable is eligible
    assert not block._use_dual_stream
    assert "scope" not in stub_block_parts.compilation_config.static_forward_context
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert block.takes_row_tail(4096) is eligible


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_decoder_constructor_preserves_replicated_path_outside_tp8(
    monkeypatch, stub_block_parts, world
):
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: world)
    block = _block(_weights(), 0, [])
    config = block.config
    config.first_k_dense_replace = 1
    config.moe_layer_freq = 1
    config.kimi_kda_layers = [BLOCK + 1]
    config.attn_res_block_size = BLOCK
    monkeypatch.setattr(kimi, "KimiSparseMoeBlock", lambda *a, **k: block)
    monkeypatch.setattr(kimi, "KimiKDAAttention", _Attention)
    layer = kimi.KimiDecoderLayer(
        SimpleNamespace(hf_config=config, quant_config=None),
        prefix="admission.layer",
        layer_num=BLOCK + 1,
    )
    eligible = world == 8
    assert layer.post_attention_op is eligible
    assert layer.self_attn.o_proj.reduce_results is not eligible
    context = stub_block_parts.compilation_config.static_forward_context
    assert (layer.layer_name in context) is eligible
    calls = []

    def replicated(*args):
        calls.append("replicated")
        return args

    def outer(*args):
        calls.append("outer")
        return args[:3]

    monkeypatch.setattr(layer, "_mlp", replicated)
    monkeypatch.setattr(kimi, "kimi_k3_post_attention_forward_op", outer)
    inputs = (torch.ones(4096, HIDDEN), None, None)
    assert layer._post_attention(*inputs) == inputs
    assert calls == ["outer" if eligible else "replicated"]


def test_mono_fallback_uses_post_attention_reduction():
    path = Path(kimi.__file__).parent / "mono/runner.py"
    fn = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_fallback"
    )
    namespace = {}
    exec(  # noqa: S102 - execute only the checked-in fallback method
        compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace
    )
    prefix, normed, bank = (
        torch.ones(2, 4),
        torch.full((2, 4), 2.0),
        torch.zeros(2, 1, 4),
    )
    site = _Stub()
    site.fn = lambda *args, **kwargs: (normed, prefix)
    layer = SimpleNamespace(
        self_attention_attn_res=site,
        is_linear_attn=True,
        self_attn=lambda x: x + 1,
        _post_attention=lambda *args: args,
    )
    layer.forward = MethodType(kimi.KimiDecoderLayer.forward, layer)
    runner = SimpleNamespace(inner=SimpleNamespace(layers=[layer]))
    partial, residual, blocks = namespace["_fallback"](
        runner, SimpleNamespace(layer_id=0), None, prefix, bank, None, None
    )
    assert torch.equal(partial, normed + 1) and residual is prefix
    assert torch.equal(blocks, bank)


def _stack(monkeypatch, linked, hook=None):
    """Per rank: layers 3, 4 (whose input mix closes a block) and 5, and an
    output mix, linked as `KimiLinearModel._link_resident_rows` links them.
    `hook`: "output" hooks layer 3's output, "input" layer 4's input, as a
    draft tap does."""
    import sys

    layers = [_layers(BLOCK + i) for i in (-1, 0, 1)]
    gen = torch.Generator().manual_seed(7)
    score = torch.randn(HIDDEN, generator=gen)
    norm = (1 + 0.1 * torch.randn(HIDDEN, generator=gen)).bfloat16()
    config = kimi.get_current_atom_config()
    monkeypatch.setattr(
        sys.modules["atom.config"], "get_current_atom_config", lambda: config
    )
    monkeypatch.setattr(
        kimi,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(kimi, "is_plugin_mode", lambda: False)
    resident = kimi_k3_ops.resident_attn_res

    def fresh_outputs(*args, **kwargs):  # custom-op contract: no aliasing
        out = resident(*args, **kwargs)
        ins = {t.untyped_storage().data_ptr() for t in args[:2] + args[4:8:3]}
        assert all(t is None or t.untyped_storage().data_ptr() not in ins for t in out)
        return out

    monkeypatch.setattr(kimi_k3_ops, "resident_attn_res", fresh_outputs)
    stacks, seen = [], {}
    for rank in range(WORLD):
        out_norm = _Stub()
        out_norm.weight = norm
        out = kimi.AttnRes(_Stub(), _Stub(), out_norm=out_norm)
        out.score_weight = score
        stack = SimpleNamespace(
            layers=[layer[rank] for layer in layers],
            start_layer=0,
            end_layer=3,
            output_attn_res=out,
        )
        if linked:
            kimi.KimiLinearModel._link_resident_rows(stack)
        if hook == "output":

            def tap(module, args, output, rank=rank):
                seen[rank] = kimi.KimiDecoderLayer.aux_hidden_state(output)

            stack.layers[0].register_forward_hook(tap)
        elif hook == "input":

            def tap_input(module, args, rank=rank):
                seen[rank] = args[1].clone()

            stack.layers[1].register_forward_pre_hook(tap_input)
        stacks.append(stack)

    def run(rank, inputs):
        stack = stacks[rank]
        x, bank, add, add2 = (t.clone() for t in inputs)
        for layer in stack.layers:
            x, add, add2, bank = layer(None, x, bank, add, add2)
        mixed, _ = stack.output_attn_res(x, bank, add, add2)
        return mixed, bank

    return run, seen


@pytest.mark.parametrize("tokens", [4096, 4101])
def test_resident_rows_stack_matches_the_gathered_stack(logged, monkeypatch, tokens):
    inputs = _inputs(tokens)
    base_run, _ = _stack(monkeypatch, linked=False)
    base = logged(lambda rank: base_run(rank, inputs))
    run, _ = _stack(monkeypatch, linked=True)
    got = logged(lambda rank: run(rank, inputs))

    def rows_mixes(log):  # the last rank of a padded step mixes fewer rows
        return sum(name == "attn_res" and rows < tokens for name, rows in log)

    for (want, want_log), (out, log) in zip(base, got):
        # The linked mixes (layer 4's input, closing its block, layer 5's
        # mid-block input and the output) run on this rank's rows; the closed
        # bank slot is gathered.
        assert want_log.count(("attn_res", tokens)) == 4
        assert log.count(("attn_res", tokens)) == 1
        assert rows_mixes(log) == rows_mixes(want_log) + 3
        assert len(log) == len(want_log) + 1
        assert torch.equal(out[0], want[0]) and not out[0].isnan().any()
        assert torch.equal(out[1], want[1])


@pytest.mark.parametrize("hook", ["output", "input"])
def test_tapped_layer_keeps_its_residual_whole(logged, monkeypatch, hook):
    tokens = 4101
    inputs = _inputs(tokens)
    base_run, base_seen = _stack(monkeypatch, linked=False, hook=hook)
    base = logged(lambda rank: base_run(rank, inputs))
    run, seen = _stack(monkeypatch, linked=True, hook=hook)
    got = logged(lambda rank: run(rank, inputs))
    for rank, ((want, _), (out, log)) in enumerate(zip(base, got)):
        # Layer 3's output reaches the hook whole: it gathers; layers 4 and 5
        # still keep their rows.
        assert log.count(("attn_res", tokens)) == 2
        assert torch.equal(seen[rank], base_seen[rank])
        assert torch.equal(out[0], want[0]) and torch.equal(out[1], want[1])


@pytest.mark.parametrize(
    "tokens,capturing", [(4095, False), (4096, True)], ids=["below-floor", "capture"]
)
def test_linked_mixes_without_a_row_tail_run_as_before(
    logged, monkeypatch, tokens, capturing
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    inputs = _inputs(tokens)
    base_run, _ = _stack(monkeypatch, linked=False)
    base = logged(lambda rank: base_run(rank, inputs))
    run, _ = _stack(monkeypatch, linked=True)
    got = logged(lambda rank: run(rank, inputs))
    for (want, want_log), (out, log) in zip(base, got):
        assert log == want_log
        assert torch.equal(out[0], want[0]) and torch.equal(out[1], want[1])


def test_links_skip_quantized_mixes_and_plugin_hosts(monkeypatch):
    _stack(monkeypatch, linked=True)  # patches the PP group and the config
    layers = [_layers(BLOCK - 1)[0], _layers(BLOCK)[0]]
    out = kimi.AttnRes(_Stub(), _Stub(), out_norm=_Stub())
    stack = SimpleNamespace(
        layers=layers, start_layer=0, end_layer=2, output_attn_res=out
    )
    monkeypatch.setattr(kimi, "is_plugin_mode", lambda: True)
    kimi.KimiLinearModel._link_resident_rows(stack)
    assert all(layer.resident_ok is None for layer in layers)
    monkeypatch.setattr(kimi, "is_plugin_mode", lambda: False)
    stage = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    with monkeypatch.context() as patch:
        patch.setattr(kimi, "get_pp_group", lambda: stage)
        kimi.KimiLinearModel._link_resident_rows(stack)
    assert all(layer.resident_ok is None for layer in layers)
    kimi.KimiLinearModel._link_resident_rows(stack)
    assert layers[1].self_attention_attn_res.resident_from == layers[0].layer_name
    assert out.resident_from == layers[1].layer_name
    assert layers[0].resident_ok()
    monkeypatch.setattr(kimi.AttnRes, "out_quant_dtype", torch.float8_e4m3fn)
    assert not layers[0].resident_ok()


def test_gather_and_place_refuse_more_rows_than_their_chunk(monkeypatch):
    gathered = []
    group = SimpleNamespace(all_gather=lambda x, **kw: gathered.append(x) or x)
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: group)
    rows = tp_rows.TpRowShard(4101, WORLD, WORLD - 1)
    assert rows.gather(torch.zeros(rows.chunk - 3, HIDDEN)).shape[0] == rows.chunk
    with pytest.raises(AssertionError):
        rows.gather(torch.zeros(rows.chunk + 1, HIDDEN))
    assert len(gathered) == 1
    assert rows.place(torch.ones(rows.chunk, HIDDEN))[rows.start :].all()
    with pytest.raises(AssertionError):
        rows.place(torch.zeros(rows.chunk + 1, HIDDEN))
