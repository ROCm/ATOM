# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LoRA adapters beside a model's base weights: the factors and their
arithmetic, DeepSeek-V4.1's placement of them over TP, and a weight sync that
writes the adapters alone.

The arithmetic is checked bit for bit: inputs and factors are small integers,
so every BF16 product and sum here is exact, and so is the reference.
"""

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn

from atom.config import LoRAConfig
from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_loader import loading_core
from atom.model_ops.lora import (
    LoRAFactor,
    Placement,
    add_grouped_lora,
    add_lora,
    attach_lora,
    carries_adapters,
    dequantize_mxfp8,
)
from atom.models.deepseek_v41 import lora as v41_lora
from atom.rollout import reload_policy
from atom.rollout.memory_manager import MemoryManagerMixin, weight_release_refusal
from atom.rollout.weight_updater import WeightUpdaterMixin

RANK = 4
SCALE = 0.5
TOKENS = 3


def _ints(*shape, low=-1, high=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(low, high, shape, generator=g).to(torch.bfloat16)


def _delta(x, a, b, scale=SCALE):
    """``scale * (x Aᵀ) Bᵀ`` in float64, exact for these integers."""
    return scale * (x.double() @ a.double().t() @ b.double().t())


class _Linear(nn.Module):
    """What the placement reads of an ATOM linear: its TP position and its
    sizes as `LinearBase` holds them, a parallel dim's already this rank's;
    and a base weight, BF16 unless asked otherwise."""

    def __init__(self, in_features, out_features, *, tp_rank=0, tp_size=1, **sizes):
        super().__init__()
        self.input_size, self.output_size = in_features, out_features
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.output_hook = None
        for name, value in sizes.items():
            setattr(self, name, value)
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )


def _write(factor, tensor, shard_id=None):
    assert factor.sync_weight("weight", tensor, shard_id)


# --- the factors and their arithmetic ---------------------------------------


def test_an_unwritten_adapter_leaves_the_output_bit_for_bit():
    linear = _Linear(8, 6)
    attach_lora(linear, v41_lora._whole(RANK, 8), v41_lora._whole(6, RANK), SCALE)
    out = torch.randn(TOKENS, 6, dtype=torch.bfloat16)
    before = out.clone()
    after = add_lora(linear, out, torch.randn(TOKENS, 8, dtype=torch.bfloat16))
    assert torch.equal(after.view(torch.int16), before.view(torch.int16))


def test_a_projection_without_an_adapter_is_left_alone():
    out = torch.randn(TOKENS, 6)
    assert add_grouped_lora(_Linear(8, 6), out, None) is out


def test_a_linears_forward_adds_its_adapter_before_the_reduction(monkeypatch):
    """`LinearBase.forward` itself, on a row-parallel BF16 layer: the partial
    product goes into what the one all-reduce sums, off the input it was given."""
    with atom_without_aiter() as load:
        linear = load("atom.model_ops.linear")
    reduced = []
    monkeypatch.setattr(
        linear,
        "tensor_model_parallel_all_reduce",
        lambda y: reduced.append(y.clone()) or y,
    )
    monkeypatch.setattr(
        linear, "tgemm", SimpleNamespace(mm=lambda x, w, bias, otype: x @ w.t())
    )
    layer = _Linear(8, 6, tp_size=2)
    for name, value in (
        ("params_dtype", torch.bfloat16),
        ("quant_type", linear.QuantType.No),
        ("bias", None),
        ("is_output_padded", False),
        ("tp_dim", 1),
        ("reduce_results", True),
        ("runs_bf16", True),
    ):
        setattr(layer, name, value)
    layer.weight.data = w = _ints(6, 8, seed=20)
    forward = inspect.unwrap(linear.LinearBase.forward)
    x = _ints(TOKENS, 8, seed=21)
    assert torch.equal(forward(layer, x).double(), x.double() @ w.double().t())
    attach_lora(layer, v41_lora._whole(RANK, 8), v41_lora._whole(6, RANK), SCALE)
    a, b = _ints(RANK, 8, seed=22), _ints(6, RANK, seed=23)
    _write(layer.lora_A, a)
    _write(layer.lora_B, b)
    want = x.double() @ w.double().t() + _delta(x, a, b)
    assert torch.equal(forward(layer, x).double(), want)
    assert torch.equal(reduced[-1].double(), want)


def test_a_linears_forward_hands_its_adapter_the_mxfp8_pair(monkeypatch):
    """The norm or activation before a V4.1 projection quantizes, so what the
    layer is given is E4M3 values and one E8M0 scale per 32 columns."""
    with atom_without_aiter() as load:
        linear = load("atom.model_ops.linear")
        blockscale = load("atom.model_ops.blockscale")
    monkeypatch.setitem(sys.modules, "atom.model_ops.blockscale", blockscale)
    monkeypatch.setattr(
        blockscale,
        "native_quant_linear",
        lambda x, w, w_scale, *, x_scale, dtype, **_: (
            dequantize_mxfp8(x, x_scale) @ w.t()
        ).to(dtype),
    )
    layer = _Linear(64, 6)
    for name, value in (
        ("params_dtype", torch.float8_e4m3fn),
        ("quant_type", linear.QuantType.per_1x32),
        ("weight_scale", None),
        ("bias", None),
        ("is_output_padded", False),
        ("tp_dim", 0),
        ("reduce_results", False),
        ("runs_bf16", False),
        ("native_a8_group_rows", 32),
    ):
        setattr(layer, name, value)
    layer.weight.data = w = _ints(6, 64, seed=24)
    attach_lora(layer, v41_lora._whole(RANK, 64), v41_lora._whole(6, RANK), SCALE)
    a, b = _ints(RANK, 64, seed=25), _ints(6, RANK, seed=26)
    _write(layer.lora_A, a)
    _write(layer.lora_B, b)
    codes = _ints(TOKENS, 64, seed=27).to(torch.float8_e4m3fn)
    scale = torch.tensor([[127, 128]] * TOKENS, dtype=torch.uint8)  # 1 and 2
    x = dequantize_mxfp8(codes, scale)
    assert not torch.equal(x, codes.to(x.dtype))

    out = inspect.unwrap(linear.LinearBase.forward)(layer, codes, scale)

    want = x.double() @ w.double().t() + _delta(x, a, b)
    assert torch.equal(out.double(), want)


def test_a_model_that_attaches_no_adapter_refuses_lora_config():
    """Also what makes a V4.1 build that skipped `attach_adapters` fail."""
    with atom_without_aiter() as load:
        build_model = load("atom.model_engine.model_setup").build_model
    config = atom_config_double(lora_config=LoRAConfig(RANK, 1.0))
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="_Bare takes no LoRA adapters"):
        build_model(config, type("_Bare", (_Linear,), {"__init__": _bare}), cpu)
    adapted = build_model(config, lambda config: _adapted(_v41_model()), cpu)
    assert carries_adapters(adapted)
    build_model(atom_config_double(), lambda config: _Linear(8, 6), cpu)


def _bare(self, config):
    _Linear.__init__(self, 8, 6)


def test_no_load_writes_an_adapter_nor_reports_it_missing(monkeypatch):
    """A dummy load leaves adapters at zero, and a real one does not warn that
    the checkpoint has none."""
    with atom_without_aiter() as load:
        load("atom.model_loader.loader").initialize_dummy_weights(
            model := _adapted(_v41_model()), "xavier"
        )
    factors = [m.weight for m in model.modules() if isinstance(m, LoRAFactor)]
    assert factors and not any(w.any() for w in factors)
    assert model.layers[0].attn.wq_b.weight.any()
    warned = Mock()
    monkeypatch.setattr(loading_core, "logger", warned)
    params = dict(model.named_parameters())
    base = {n for n in params if ".lora_" not in n}

    def report(loaded):
        loading_core._report_coverage(
            loaded_weights_record=loaded,
            params_dict=params,
            dropped_ckpt_keys=[],
            prefix="",
            is_rank0=lambda: True,
            kept=None,
        )

    report(base)
    warned.warning.assert_not_called()
    report(base - {"layers.0.attn.wq_b.weight"})
    warned.warning.assert_called_once()


def test_the_adapter_adds_its_scaled_product():
    linear = _Linear(8, 6)
    attach_lora(linear, v41_lora._whole(RANK, 8), v41_lora._whole(6, RANK), SCALE)
    a, b, x = _ints(RANK, 8, seed=1), _ints(6, RANK, seed=2), _ints(TOKENS, 8, seed=3)
    _write(linear.lora_A, a)
    _write(linear.lora_B, b)
    base = _ints(TOKENS, 6, seed=4)
    out = add_lora(linear, base.clone(), x)
    assert torch.equal(out.double(), base.double() + _delta(x, a, b))


def test_dequantized_mxfp8_is_each_value_times_its_block_scale():
    values = torch.tensor([[-3.0, 0.5, 1.0, 2.0] * 16], dtype=torch.float8_e4m3fn)
    exponents = torch.tensor([[126, 130]], dtype=torch.uint8)
    out = dequantize_mxfp8(values, exponents.view(torch.float8_e8m0fnu))
    expected = values.double().view(1, 2, 32) * torch.tensor([0.5, 8.0]).view(1, 2, 1)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.double(), expected.view(1, 64))
    with pytest.raises(ValueError, match="per 32 columns"):
        dequantize_mxfp8(values, exponents[:, :1])


def test_a_scale_that_is_not_e8m0_is_refused():
    """An FP32 scale of the same shape, as a per-1x128 or per-token GEMM would
    take, is no exponent byte to read."""
    values = torch.ones(1, 64, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="no MXFP8 scale"):
        dequantize_mxfp8(values, torch.ones(1, 2))


def test_an_mxfp8_input_is_read_dequantized():
    """The adapter reads the input the GEMM is handed: here an MXFP8 pair."""
    linear = _Linear(64, 6)
    attach_lora(linear, v41_lora._whole(RANK, 64), v41_lora._whole(6, RANK), SCALE)
    a, b = _ints(RANK, 64, seed=5), _ints(6, RANK, seed=6)
    _write(linear.lora_A, a)
    _write(linear.lora_B, b)
    x_fp8 = _ints(TOKENS, 64, seed=7).to(torch.float8_e4m3fn)
    scale = torch.full((TOKENS, 2), 127, dtype=torch.uint8)
    scale[:, 1] = 128  # the second 32 columns scaled by 2
    x = x_fp8.double().view(TOKENS, 2, 32) * torch.tensor([1.0, 2.0]).view(1, 2, 1)
    out = add_lora(linear, torch.zeros(TOKENS, 6, dtype=torch.bfloat16), x_fp8, scale)
    assert torch.equal(out.double(), _delta(x.view(TOKENS, 64), a, b))


def test_a_placement_refuses_a_tensor_of_another_shape():
    factor = LoRAFactor(RANK, 8, {None: Placement((RANK, 8))})
    with pytest.raises(ValueError, match=r"expected a \(4, 8\) adapter tensor"):
        factor.sync_weight("weight", torch.zeros(RANK, 9))
    with pytest.raises(ValueError, match="shard id"):
        factor.sync_weight("weight", torch.zeros(RANK, 8), 1)
    with pytest.raises(ValueError, match="overruns"):
        LoRAFactor(RANK, 8, {None: Placement((RANK, 8), col=1)})
    with pytest.raises(ValueError, match="does not split"):
        LoRAFactor(RANK, 4, {None: Placement((RANK, 9), split=1, ranks=2)})


def test_factors_must_agree_on_the_rank():
    with pytest.raises(ValueError, match="disagree on the rank"):
        attach_lora(_Linear(8, 6), v41_lora._whole(RANK, 8), v41_lora._whole(6, 2), 1)


# --- DeepSeek-V4.1's placement over TP --------------------------------------


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_column_parallel_ranks_hold_their_rows_of_b(tp):
    """wq_b (and wo_a's rows): the ranks' outputs, joined, are the whole one."""
    a, b, x = _ints(RANK, 8, seed=8), _ints(16, RANK, seed=9), _ints(TOKENS, 8, seed=10)
    parts = []
    for rank in range(tp):
        linear = _Linear(8, 16 // tp, tp_rank=rank, tp_size=tp)
        attach_lora(linear, *v41_lora._column_parallel(linear, RANK), SCALE)
        _write(linear.lora_A, a)
        _write(linear.lora_B, b)
        parts.append(
            add_lora(linear, torch.zeros(TOKENS, 16 // tp, dtype=torch.bfloat16), x)
        )
    assert torch.equal(torch.cat(parts, -1).double(), _delta(x, a, b))


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_row_parallel_partial_products_sum_to_the_whole(tp):
    """wo_b: each rank adds its columns' product; the all-reduce sums them."""
    a, b, x = (
        _ints(RANK, 16, seed=11),
        _ints(8, RANK, seed=12),
        _ints(TOKENS, 16, seed=13),
    )
    total = torch.zeros(TOKENS, 8, dtype=torch.float64)
    for rank in range(tp):
        linear = _Linear(16 // tp, 8, tp_rank=rank, tp_size=tp)
        attach_lora(linear, *v41_lora._row_parallel(linear, RANK, 16), SCALE)
        _write(linear.lora_A, a)
        _write(linear.lora_B, b)
        cols = slice(rank * 16 // tp, (rank + 1) * 16 // tp)
        out = add_lora(linear, torch.zeros(TOKENS, 8, dtype=torch.bfloat16), x[:, cols])
        total += out.double()
    assert torch.equal(total, _delta(x, a, b))


def test_a_padded_row_parallel_shard_reads_its_real_columns_only():
    """The shared expert's w2 at TP8 (288 real columns of 320): here 9 of 16.

    The pad columns of the input hold garbage; A's stay zero, so they add
    nothing."""
    inter, tp, slot = 36, 4, 16
    a, b, x = (
        _ints(RANK, inter, seed=14),
        _ints(8, RANK, seed=15),
        _ints(TOKENS, inter, seed=16),
    )
    total = torch.zeros(TOKENS, 8, dtype=torch.float64)
    for rank in range(tp):
        linear = _Linear(slot, 8, tp_rank=rank, tp_size=tp)
        attach_lora(linear, *v41_lora._row_parallel(linear, RANK, inter), SCALE)
        _write(linear.lora_A, a)
        _write(linear.lora_B, b)
        padded = torch.full((TOKENS, slot), 7, dtype=torch.bfloat16)
        padded[:, : inter // tp] = x[:, rank * inter // tp : (rank + 1) * inter // tp]
        out = add_lora(linear, torch.zeros(TOKENS, 8, dtype=torch.bfloat16), padded)
        total += out.double()
    assert torch.equal(total, _delta(x, a, b))


def test_wqkv_a_holds_both_adapters_in_one_shrink_and_expand():
    """wq_a's adapter on the query rows, wkv's on the KV rows, each from its
    own shard of the sync."""
    linear = _Linear(8, 12 + 4, output_sizes=[12, 4])
    attach_lora(linear, *v41_lora._fused(linear, RANK, [12, 4], [12, 4], False), SCALE)
    a_q, b_q = _ints(RANK, 8, seed=17), _ints(12, RANK, seed=18)
    a_kv, b_kv = _ints(RANK, 8, seed=19), _ints(4, RANK, seed=20)
    for shard, (a, b) in enumerate(((a_q, b_q), (a_kv, b_kv))):
        _write(linear.lora_A, a, shard)
        _write(linear.lora_B, b, shard)
    x = _ints(TOKENS, 8, seed=21)
    out = add_lora(linear, torch.zeros(TOKENS, 16, dtype=torch.bfloat16), x)
    expected = torch.cat((_delta(x, a_q, b_q), _delta(x, a_kv, b_kv)), -1)
    assert torch.equal(out.double(), expected)


@pytest.mark.parametrize("tp, slot", [(1, 36), (4, 9), (4, 16)])
def test_gate_up_holds_both_halves_at_the_front_of_their_slots(tp, slot):
    """w1 and w3 on one column-parallel GEMM, each half of a rank padded to its
    slot (16 here for 9 real rows, as 288 -> 320 at TP8)."""
    inter = 36
    a1, b1 = _ints(RANK, 8, seed=22), _ints(inter, RANK, seed=23)
    a3, b3 = _ints(RANK, 8, seed=24), _ints(inter, RANK, seed=25)
    x = _ints(TOKENS, 8, seed=26)
    gate, up = _delta(x, a1, b1), _delta(x, a3, b3)
    real = inter // tp
    for rank in range(tp):
        linear = _Linear(
            8,
            2 * slot,
            tp_rank=rank,
            tp_size=tp,
            output_sizes=[slot * tp, slot * tp],
            _ckpt_output_sizes=[inter, inter],
        )
        v41_lora.attach_shared_expert_lora(
            SimpleNamespace(gate_up_proj=linear),
            ("ffn.shared_experts.w1", "ffn.shared_experts.w3"),
            RANK,
            SCALE,
        )
        for shard, (a, b) in enumerate(((a1, b1), (a3, b3))):
            _write(linear.lora_A, a, shard)
            _write(linear.lora_B, b, shard)
        out = add_lora(linear, torch.zeros(TOKENS, 2 * slot, dtype=torch.bfloat16), x)
        rows = slice(rank * real, (rank + 1) * real)
        out = out.double()
        assert torch.equal(out[:, :real], gate[:, rows])
        assert torch.equal(out[:, slot : slot + real], up[:, rows])
        assert not out[:, real:slot].any() and not out[:, slot + real :].any()


@pytest.mark.parametrize("tp, groups", [(1, 4), (2, 4), (4, 8)])
def test_wo_a_groups_share_a_and_take_their_rows_of_b(tp, groups):
    """A trainer's wo_a B is [o_groups * o_lora_rank, rank], head group g
    taking rows [g * o_lora_rank, (g + 1) * o_lora_rank); V4.1-Flash at TP4 is
    the (4, 8) case, two groups a rank."""
    k, n = 8, 6
    a, b = _ints(RANK, k, seed=27), _ints(groups * n, RANK, seed=28)
    x = _ints(TOKENS, groups, k, seed=29)
    local = groups // tp
    for rank in range(tp):
        linear = _Linear(k, local * n, tp_rank=rank, tp_size=tp)
        attach_lora(linear, *v41_lora._column_parallel(linear, RANK), SCALE)
        _write(linear.lora_A, a)
        _write(linear.lora_B, b)
        mine = x[:, rank * local : (rank + 1) * local]
        out = add_grouped_lora(
            linear, torch.zeros(TOKENS, local, n, dtype=torch.bfloat16), mine
        )
        for g in range(local):
            whole = rank * local + g
            expected = _delta(mine[:, g], a, b[whole * n : (whole + 1) * n])
            assert torch.equal(out[:, g].double(), expected)


def test_targets_default_to_all_and_keep_fused_pairs_whole():
    assert v41_lora.lora_targets(LoRAConfig(rank=16, alpha=32)) == v41_lora.TARGETS
    attention = LoRAConfig(16, 32, targets=list(v41_lora.ATTENTION_TARGETS))
    assert v41_lora.lora_targets(attention) == v41_lora.ATTENTION_TARGETS
    with pytest.raises(ValueError, match="adapts"):
        v41_lora.lora_targets(LoRAConfig(16, 32, targets=["attn.wq"]))
    with pytest.raises(ValueError, match="adapt both or neither"):
        v41_lora.lora_targets(LoRAConfig(16, 32, targets=["attn.wq_a"]))


def test_lora_config():
    config = LoRAConfig(rank="16", alpha=32)
    assert (config.rank, config.scale, config.targets) == (16, 2.0, None)
    assert LoRAConfig(8, 8, targets=["attn.wq_b"]).targets == ("attn.wq_b",)
    with pytest.raises(ValueError, match="positive"):
        LoRAConfig(rank=0, alpha=1)
    with pytest.raises(ValueError, match="at least one"):
        LoRAConfig(rank=4, alpha=1, targets=[])
    assert LoRAConfig(4, 4, layers=[21, 20, 20]).layers == (20, 21)
    with pytest.raises(ValueError, match="by index"):
        LoRAConfig(rank=4, alpha=1, layers=[])
    with pytest.raises(ValueError, match="by index"):
        LoRAConfig(rank=4, alpha=1, layers=[-1, 3])


# --- a stand-in V4.1 layer, as ATOM builds and names it ---------------------

HIDDEN, Q_RANK, HEAD_DIM, HEADS, GROUPS, O_RANK, INTER = 64, 32, 16, 4, 2, 32, 36


def _v41_model(tp_rank=0, tp_size=2, *, layers=1, shared=True, fp8_base=False):
    """``layers`` V4.1 layers' adapted projections, named and sized as ATOM's
    are on rank ``tp_rank`` of ``tp_size``; a MegaMoE shared_in, as at TP1."""
    tp = {"tp_rank": tp_rank, "tp_size": tp_size}
    slot = -(-INTER // tp_size // 16) * 16
    blocks = nn.ModuleList()
    for i in range(layers):
        attn = nn.Module()
        attn.wqkv_a = _Linear(
            HIDDEN, Q_RANK + HEAD_DIM, output_sizes=[Q_RANK, HEAD_DIM], **tp
        )
        attn.wq_b = _Linear(Q_RANK, HEADS * HEAD_DIM // tp_size, **tp)
        attn.wo_a = _Linear(
            HEADS * HEAD_DIM // GROUPS, GROUPS * O_RANK // tp_size, **tp
        )
        attn.wo_b = _Linear(GROUPS * O_RANK // tp_size, HIDDEN, **tp)
        if fp8_base:
            # a native group32 FP8 weight, which no full-precision sync rewrites
            attn.wq_b.weight.data = attn.wq_b.weight.data.to(torch.float8_e4m3fn)
            attn.wq_b.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
            attn.wq_b.quant_type = SimpleNamespace(name="per_1x32")
        ffn = nn.Module()
        ffn.experts = nn.Module()
        if shared:
            ffn.shared_experts = nn.Module()
            ffn.shared_experts.gate_up_proj = _Linear(
                HIDDEN,
                2 * slot,
                output_sizes=[slot * tp_size] * 2,
                _ckpt_output_sizes=[INTER, INTER],
                **tp,
            )
            ffn.shared_experts.w2 = _Linear(slot, HIDDEN, **tp)
            object.__setattr__(ffn.experts, "_shared_in_expert", ffn.shared_experts)
        else:
            ffn.shared_experts = None
        block = nn.Module()
        block.layer_name = f"v41.layers.{i}"
        block.attn, block.ffn = attn, ffn
        blocks.append(block)
    model = nn.Module()
    model.layers = blocks
    model.config = SimpleNamespace(fp4ptpc=False)
    # as `DeepseekV41ForCausalLM` declares them
    model.packed_modules_mapping = {
        "attn.wq_a": ("attn.wqkv_a", 0),
        "attn.wkv": ("attn.wqkv_a", 1),
        "compressor.wkv": ("compressor.wkv_gate", 0),
        "compressor.wgate": ("compressor.wkv_gate", 1),
        "shared_experts.w1": ("shared_experts.gate_up_proj", 0),
        "shared_experts.w3": ("shared_experts.gate_up_proj", 1),
    }
    model.get_expert_mapping = lambda: [
        (f"experts.w{'13' if s != 'w2' else '2'}_", f"experts.{e}.{s}.", e, s)
        for e in range(2)
        for s in ("w1", "w2", "w3")
    ]
    return model


# the shape a trainer sends each target's A and B in, whole
_SENT = {
    "attn.wq_a": (HIDDEN, Q_RANK),
    "attn.wkv": (HIDDEN, HEAD_DIM),
    "attn.wq_b": (Q_RANK, HEADS * HEAD_DIM),
    "attn.wo_a": (HEADS * HEAD_DIM // GROUPS, GROUPS * O_RANK),
    "attn.wo_b": (GROUPS * O_RANK, HIDDEN),
    "ffn.shared_experts.w1": (HIDDEN, INTER),
    "ffn.shared_experts.w3": (HIDDEN, INTER),
    "ffn.shared_experts.w2": (INTER, HIDDEN),
}


def _adapters(layers=1, seed=30):
    """What a trainer's ``merge: false`` sync sends: every target's factors."""
    sent = {}
    for layer in range(layers):
        for target in v41_lora.TARGETS:
            fan_in, fan_out = _SENT[target]
            name = f"layers.{layer}.{target}"
            sent[f"{name}.lora_A.weight"] = _ints(RANK, fan_in, seed=seed)
            sent[f"{name}.lora_B.weight"] = _ints(fan_out, RANK, seed=seed + 1)
            seed += 2
    return sent


def _adapted(model, targets=None):
    v41_lora.attach_adapters(model, LoRAConfig(RANK, RANK * SCALE, targets=targets))
    return model


def test_attaching_turns_off_what_would_skip_an_adapter():
    model = _adapted(_v41_model(tp_size=2, layers=2))
    for layer in model.layers:
        attn, shared = layer.attn, layer.ffn.shared_experts
        for linear in (
            attn.wqkv_a,
            attn.wq_b,
            attn.wo_a,
            attn.wo_b,
            shared.gate_up_proj,
            shared.w2,
        ):
            assert linear.lora_scale == SCALE
            assert linear.lora_A.weight.shape[0] == linear.lora_B.weight.shape[1]
        # the MoE runs the shared expert itself, with its adapter
        assert layer.ffn.experts._shared_in_expert is None
    assert carries_adapters(model)
    assert model.layers[0].attn.wqkv_a.lora_A.weight.shape == (2 * RANK, HIDDEN)
    assert model.layers[0].attn.wqkv_a.lora_B.weight.shape == (
        Q_RANK + HEAD_DIM,
        2 * RANK,
    )


def test_only_the_named_layers_carry_adapters():
    """A trainer adapting layers 20-39 alone: the others compute as without
    adapters, and a sync of the named layers' adapters is whole."""
    model = _v41_model(layers=2)
    v41_lora.attach_adapters(model, LoRAConfig(RANK, RANK * SCALE, layers=[1]))
    bare, adapted = model.layers
    for linear in (bare.attn.wqkv_a, bare.attn.wo_b, bare.ffn.shared_experts.w2):
        assert not hasattr(linear, "lora_A")
    assert bare.ffn.experts._shared_in_expert is bare.ffn.shared_experts
    assert adapted.attn.wqkv_a.lora_scale == SCALE
    assert adapted.ffn.experts._shared_in_expert is None
    sent = {n: t for n, t in _adapters(layers=2).items() if n.startswith("layers.1.")}
    runner = _Runner(model)
    assert _sync(runner, sent, require_full=True) == len(sent)
    with pytest.raises(WeightReloadRefused, match="no LoRA adapter"):
        _sync(runner, {"layers.0.attn.wq_b.lora_A.weight": torch.ones(RANK, Q_RANK)})
    with pytest.raises(ValueError, match="has 2 layers"):
        v41_lora.attach_adapters(
            _v41_model(layers=2), LoRAConfig(RANK, 1.0, layers=[2])
        )


def test_attention_only_targets_leave_the_shared_expert_alone():
    model = _adapted(_v41_model(), targets=list(v41_lora.ATTENTION_TARGETS))
    shared = model.layers[0].ffn.shared_experts
    assert not hasattr(shared.gate_up_proj, "lora_A") and not hasattr(
        shared.w2, "lora_A"
    )
    assert model.layers[0].ffn.experts._shared_in_expert is shared


def test_a_rank_the_kernels_do_not_take_is_warned_of_as_the_kernels_see_it(
    monkeypatch,
):
    """`wqkv_a` and `gate_up` stack two adapters: their factors are twice the
    rank, which is the rank the kernels are asked to take."""
    logger = Mock()
    monkeypatch.setattr(v41_lora, "logger", logger)
    v41_lora.attach_adapters(_v41_model(), LoRAConfig(64, 64.0))
    logger.warning.assert_not_called()
    v41_lora.attach_adapters(_v41_model(), LoRAConfig(128, 128.0))
    assert logger.warning.call_args.args[1] == "256"
    logger.reset_mock()
    attention = ("attn.wq_b", "attn.wo_a", "attn.wo_b")
    v41_lora.attach_adapters(_v41_model(), LoRAConfig(128, 128.0, targets=attention))
    logger.warning.assert_not_called()
    # a pair alone: only its stacked factors exist
    pair = ("attn.wq_a", "attn.wkv")
    v41_lora.attach_adapters(_v41_model(), LoRAConfig(8, 8.0, targets=pair))
    logger.warning.assert_not_called()


def test_a_checkpoint_without_a_place_for_an_adapter_is_refused():
    with pytest.raises(ValueError, match="fused into its routed experts"):
        _adapted(_v41_model(shared=False))
    model = _v41_model()
    model.config.fp4ptpc = True
    with pytest.raises(ValueError, match="FP4PTPC"):
        _adapted(model)


# --- a weight sync of the adapters alone ------------------------------------


class _Runner(WeightUpdaterMixin, MemoryManagerMixin):
    device = torch.device("cpu")
    label = "test"
    enforce_eager = True

    def __init__(self, model, rank=0, world_size=2):
        self._init_weight_updater()
        self._init_memory_manager()
        self.model, self.rank, self.world_size = model, rank, world_size
        self.config = atom_config_double(hf_config=SimpleNamespace())
        self.attn_family = SimpleNamespace(is_mla=False)

    def clear_kv_cache(self):
        return True

    def _sync_target_model(self):
        return self.model


def _sync(runner, sent, **kwargs):
    return runner.update_weights(list(sent.items()), **kwargs)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_a_sync_writes_every_adapter_into_its_place(tp_rank):
    model = _adapted(_v41_model(tp_rank=tp_rank, tp_size=2))
    sent = _adapters()
    assert _sync(_Runner(model, rank=tp_rank), sent) == len(sent)
    x = _ints(TOKENS, HIDDEN, seed=99)
    attn, shared = model.layers[0].attn, model.layers[0].ffn.shared_experts

    def adapter(target):
        name = f"layers.0.{target}"
        return sent[f"{name}.lora_A.weight"], sent[f"{name}.lora_B.weight"]

    qkv = add_lora(
        attn.wqkv_a, torch.zeros(TOKENS, Q_RANK + HEAD_DIM, dtype=torch.bfloat16), x
    )
    expected = torch.cat(
        (_delta(x, *adapter("attn.wq_a")), _delta(x, *adapter("attn.wkv"))), -1
    )
    assert torch.equal(qkv.double(), expected)
    # wq_b: this rank's heads
    q = _ints(TOKENS, Q_RANK, seed=98)
    heads = HEADS * HEAD_DIM // 2
    out = add_lora(attn.wq_b, torch.zeros(TOKENS, heads, dtype=torch.bfloat16), q)
    rows = slice(tp_rank * heads, (tp_rank + 1) * heads)
    assert torch.equal(out.double(), _delta(q, *adapter("attn.wq_b"))[:, rows])
    # the shared expert's gate half: this rank's 18 real rows of its 32-row slot
    gate_up = add_lora(
        shared.gate_up_proj, torch.zeros(TOKENS, 64, dtype=torch.bfloat16), x
    )
    real = slice(tp_rank * 18, (tp_rank + 1) * 18)
    assert torch.equal(
        gate_up[:, :18].double(), _delta(x, *adapter("ffn.shared_experts.w1"))[:, real]
    )
    assert torch.equal(
        gate_up[:, 32:50].double(),
        _delta(x, *adapter("ffn.shared_experts.w3"))[:, real],
    )
    # the base is as it was
    assert not attn.wq_b.weight.any() and not shared.w2.weight.any()


def test_a_full_sync_is_whole_only_with_every_adapter():
    model = _adapted(_v41_model())
    runner = _Runner(model)
    _sync(runner, _adapters(), require_full=True)
    partial = _adapters()
    del partial["layers.0.attn.wkv.lora_B.weight"]
    with pytest.raises(RuntimeError, match="wqkv_a.lora_B.weight"):
        _sync(runner, partial, require_full=True)


def test_a_wrong_shape_is_refused_before_anything_is_written():
    """A rank the engine was not started with: named by the last tensor."""
    model = _adapted(_v41_model(tp_size=1))
    sent = _adapters()
    name = list(sent)[-1]
    sent[name] = sent[name][:, :-1]
    with pytest.raises(WeightReloadRefused, match="adapter tensor, got"):
        _sync(_Runner(model, world_size=1), sent)
    assert not any(p.any() for n, p in model.named_parameters() if ".lora_" in n)


def test_a_base_weight_is_refused_before_anything_is_written():
    model = _adapted(_v41_model())
    sent = {
        **_adapters(),
        "layers.0.attn.wq_b.weight": torch.ones(HEADS * HEAD_DIM, Q_RANK),
    }
    with pytest.raises(WeightReloadRefused, match="no LoRA adapter"):
        _sync(_Runner(model), sent)
    assert not any(
        p.any() for n, p in model.named_parameters() if ".lora_" in n
    ), "an adapter was written by a refused sync"


def test_an_adapter_sync_does_not_ask_what_the_base_holds():
    """A native FP8 base no full-precision sync can rewrite refuses a sync of
    the base; with adapters, the sync never touches it."""
    assert "held in a format" in _Runner(_v41_model(fp8_base=True))._reload_refusal()
    model = _adapted(_v41_model(fp8_base=True))
    runner = _Runner(model)
    assert runner._reload_refusal() is None
    assert _sync(runner, _adapters()) == len(_adapters())


def test_a_checkpoint_format_sync_is_refused_on_a_model_with_adapters(monkeypatch):
    """It would rewrite the base, which only stays as loaded: whatever the
    layers could restore after it."""
    monkeypatch.setattr(reload_policy, "layout_refusal", lambda model: None)
    runner = _Runner(_adapted(_v41_model()))
    assert "LoRA adapters" in runner._checkpoint_format_refusal()
    with pytest.raises(WeightReloadRefused, match="LoRA adapters"):
        runner._open_checkpoint_format_sync()


def test_a_model_is_walked_for_adapters_once(monkeypatch):
    """Every batch of a sync asks whether the model carries adapters; the
    walk over its modules is done once per model."""
    walks = []

    def counted(model):
        walks.append(model)
        return carries_adapters(model)

    monkeypatch.setattr(reload_policy, "carries_adapters", counted)
    runner = _Runner(_adapted(_v41_model()))
    for _ in range(3):
        _sync(runner, _adapters())
    assert len(walks) == 1
    runner.model = _v41_model()
    assert not runner._syncs_adapters_only()
    assert len(walks) == 2


def test_sleep_refuses_weights_an_adapter_sync_leaves_as_loaded(monkeypatch):
    """Before anything is released: a joint sleep keeps its KV cache too."""
    runner = _Runner(_adapted(_v41_model()))
    runner.config.kv_transfer_config = None
    runner.attn_metadata_builder = SimpleNamespace(kv_release_refusal=None)
    monkeypatch.setattr(runner, "_release_kv_cache", Mock(), raising=False)
    with pytest.raises(RuntimeError, match="cannot release the weights"):
        runner.release_memory()
    runner._release_kv_cache.assert_not_called()
    assert all(p.numel() for p in runner.model.parameters())
    runner.model = _v41_model()
    assert weight_release_refusal(runner) is None


def test_a_sleep_that_keeps_the_weights_resident_takes_adapters():
    """The remedy the refusal names."""
    runner = _Runner(_adapted(_v41_model()))
    assert "sleep_keeps_memory_resident" in weight_release_refusal(runner)
    runner.enforce_eager = False
    runner.config.sleep_keeps_memory_resident = True
    assert weight_release_refusal(runner) is None


def test_config_takes_lora_config_as_a_dict_of_its_fields():
    fixture = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
    with atom_without_aiter() as load:
        config = load("atom.config")
        made = config.Config(
            str(fixture), enforce_eager=True, lora_config={"rank": 16, "alpha": 32}
        )
        assert made.lora_config == config.LoRAConfig(rank=16, alpha=32)
        with pytest.raises(TypeError, match="lora_config must be"):
            config.Config(str(fixture), enforce_eager=True, lora_config=16)
