# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono on the block-FP8 checkpoint: which quantization it recognizes as that family (on ATOM's own
``QuantizationConfig``), the expert weight helpers (block quantization, the shared expert's extra slot, the drafter's
experts) and the bind-time layout checks of ATOM's block-FP8 expert tensors. The deployment checks common to both
families are tests/test_qwen38_mono.py.
"""

from types import SimpleNamespace

import pytest
import torch

# ATOM's QuantizationConfig loaded with its AITER / transformers stand-ins (the CPU lane has neither)
from test_quant_config import BF16, FakeHFConfig, QuantizationConfig

from atom.model_loader.block_fp8 import dequant_block_fp8
from atom.models.qwen38.mono import config as mono_config
from atom.models.qwen38.mono import families
from atom.models.qwen38.mono.kernels.weights.source import (
    LayoutError,
    WeightSpec,
    check,
)
from atom.models.qwen38.mono.weights import (
    _with_slot,
    block_fp8_experts,
    fp8_experts_in_place,
    gdn_ba,
    quant_block_fp8,
    stored_experts,
)
from atom.mono.runtime.consensus import MonoUnsupported

# ATOM's Native FP8 deployment of the checkpoint (``--online_quant_config``)
_EXCLUDE = [
    "lm_head",
    "*mlp.gate",
    "*shared_expert_gate",
    "*mlp.experts*",
    "*mlp.shared_expert*",
    "*hyper_connection*",
    "*indexer*",
    "*.ple.*",
    "model.visual.*",
    "mtp.*",
]
# Qwen4ExpForConditionalGeneration's packed names: ``remap_layer_name`` rewrites the exclusions to them
_PACKED = {
    ".q_proj": (".qkv_proj", "q"),
    ".k_proj": (".qkv_proj", "k"),
    ".v_proj": (".qkv_proj", "v"),
    ".gate_proj": (".gate_up_proj", 0),
    ".up_proj": (".gate_up_proj", 1),
}


_QSA_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj")


def _not_converted() -> list[str]:
    """The checkpoint's ``modules_to_not_convert``: every linear but the routed experts (stored BF16)."""
    names = ["lm_head"]
    shared = [f"mlp.shared_expert.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
    for layer, kind in enumerate(mono_config.LAYER_TYPES):
        prefix = f"model.language_model.layers.{layer}."
        if kind == "linear_attention":
            projs = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
            names += [f"{prefix}linear_attn.{p}" for p in projs]
        else:
            names += [f"{prefix}self_attn.{p}" for p in _QSA_PROJS]
        names += [prefix + p for p in shared]
    names += [f"mtp.layers.0.self_attn.{p}" for p in _QSA_PROJS]
    return names + [f"mtp.layers.0.{p}" for p in shared]


def _fp8_quant(
    exclude=_EXCLUDE,
    online=True,
    block=(128, 128),
    remap=True,
    stored_fp8=(),
    stored_bf16=(),
    rules=None,
    hf_extra=None,
):
    """ATOM's ``QuantizationConfig`` for the checkpoint, with ``--online_quant_config`` PTPC FP8 on every layer
    ``exclude`` does not name; ``remap``: after ``remap_layer_name``, as the model is built; ``stored_fp8``: linears
    the checkpoint would store block FP8 too; ``stored_bf16``: modules it would store BF16 too; ``rules``: ordered
    per-layer rules in place of the global target; ``hf_extra``: other values of the checkpoint's quantization config.
    """
    not_converted = [n for n in _not_converted() if n not in stored_fp8]
    hf_quant = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_per_tensor": False,
        "act_per_tensor": False,
        "modules_to_not_convert": not_converted + list(stored_bf16),
        **(hf_extra or {}),
    }
    if block is not None:
        hf_quant["weight_block_size"] = list(block)
    online_config = None
    if online:
        online_config = {"global_quant_config": "ptpc_fp8", "exclude_layer": exclude}
        if rules is not None:
            online_config = {"layer_quant_config": rules, "exclude_layer": exclude}
    quant = QuantizationConfig(
        FakeHFConfig(torch_dtype=BF16, quantization_config=hf_quant),
        online_quant_config=online_config,
    )
    if remap:
        hf = FakeHFConfig(model_type="qwen4_exp")
        quant.remap_layer_name(hf, packed_modules_mapping=_PACKED)
    return quant


def _family(quant):
    return mono_config.checkpoint_family(SimpleNamespace(quant_config=quant))


@pytest.mark.parametrize("remap", [False, True])
def test_the_block_fp8_checkpoint_under_atoms_online_ptpc_is_its_family(remap):
    assert _family(_fp8_quant(remap=remap)) == families.FP8BLOCK


# the drafter's projections excluded one by one, its indexer left out
_MTP_BUT_INDEXER = (
    [p for p in _EXCLUDE if p not in ("mtp.*", "*indexer*")]
    + [
        "model.language_model.layers.*.indexer*",
        "mtp.layers.0.mlp*",
    ]
    + [f"mtp.layers.0.self_attn.{p}_proj" for p in ("q", "k", "v", "o", "qkv")]
)


_NO_INDEXER = [p for p in _EXCLUDE if p != "*indexer*"]
# the target's indexers excluded by module name, layer 3's left out
_INDEXER_3 = "model.language_model.layers.3.self_attn.indexer.index_qk_proj"
_QSA_INDEXERS_BUT_3 = _NO_INDEXER + [
    f"model.language_model.layers.{layer}.self_attn.indexer.index_qk_proj"
    for layer, kind in enumerate(mono_config.LAYER_TYPES)
    if kind == "full_attention" and layer != 3
]
_NO_SHARED = [p for p in _EXCLUDE if p != "*mlp.shared_expert*"]
# every layer's routed experts excluded by module name but layer 5's, excluded only through one expert's child
_EXPERTS_BUT_5_BY_CHILD = (
    [p for p in _EXCLUDE if p != "*mlp.experts*"]
    + [
        f"model.language_model.layers.{layer}.mlp.experts"
        for layer in range(len(mono_config.LAYER_TYPES))
        if layer != 5
    ]
    + ["model.language_model.layers.5.mlp.experts.0.gate_proj"]
)
_NO_MTP = [p for p in _EXCLUDE if p != "mtp.*"] + [
    "mtp.layers.0.mlp*",
    "mtp.layers.0.self_attn.o_proj",
]


@pytest.mark.parametrize("remap", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"online": False},  # attention left BF16: not what the programs read
        # a linear Mono reads as stored BF16 stored block FP8 instead
        {
            "stored_fp8": [
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj"
            ]
        },
        {"stored_fp8": ["model.language_model.layers.0.mlp.shared_expert.down_proj"]},
        {"stored_fp8": ["mtp.layers.0.self_attn.o_proj"]},
        # q stored block FP8 beside BF16 k / v: Native's fused qkv_proj, excluded after remapping, does not show it
        {"stored_fp8": ["model.language_model.layers.3.self_attn.q_proj"]},
        {"block": None},  # per-tensor / per-channel FP8 experts
        # static activation scales, or one weight scale a tensor: not the checkpoint's dynamic block FP8
        {"hf_extra": {"activation_scheme": "static"}},
        {"hf_extra": {"weight_per_tensor": True}},
        {"block": (64, 64)},
        # the experts, the shared expert or the drafter quantized online: other bytes than the checkpoint's
        {"exclude": [p for p in _EXCLUDE if p != "*mlp.experts*"]},
        {"exclude": [p for p in _EXCLUDE if p != "*mlp.shared_expert*"]},
        {"exclude": [p for p in _EXCLUDE if p != "mtp.*"]},
        {"exclude": _MTP_BUT_INDEXER},
        # one layer's projection kept BF16 by Native: prefill and verify would multiply by different weights,
        # under any name Native's modules resolve it by
        {"exclude": _EXCLUDE + ["*layers.1.linear_attn.out_proj"]},
        {"exclude": _EXCLUDE + ["model.layers.1.linear_attn.out_proj"]},
        {"exclude": _EXCLUDE + ["*layers.47.self_attn.o_proj"]},
        {"exclude": _EXCLUDE + ["model.language_model.layers.47.self_attn.q_proj"]},
        {"exclude": _EXCLUDE + ["*layers.3.self_attn.qkv_proj"]},
        {"exclude": _EXCLUDE + ["model.language_model.layers.5.linear_attn.in_proj_z"]},
        {"exclude": _EXCLUDE + ["*in_proj_qkvzba"]},
        # the shared expert kept by its checkpoint names only: Native builds (and asks under) gate_up_proj, which a
        # regex is not rewritten to, so it quantizes the gate and up projections
        {"exclude": _NO_SHARED + [r"re:shared_expert\.(gate|up|down)_proj$"]},
        # the shared expert's / drafter's leaves kept by globs ``remap_layer_name`` does not rewrite (no ``.gate_proj``
        # / ``.q_proj`` in them) and that miss the fused module Native builds
        {
            "exclude": _NO_SHARED
            + ["*gate_proj", "*down_proj", "*shared_expert?up_proj"]
        },
        {"exclude": _NO_MTP + ["mtp*q_proj", "mtp*k_proj", "mtp*attn?v_proj"]},
        # a linear's exclusion naming only its ``.weight`` child: Native's linears ask without ``check_children``
        # (only the experts' FusedMoE container counts a child), so Native quantizes the indexer Mono reads BF16
        {"exclude": _QSA_INDEXERS_BUT_3 + [f"{_INDEXER_3}.weight"]},
        {
            "exclude": _MTP_BUT_INDEXER
            + ["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"]
        },
        # one layer's experts excluded online only through a child: FusedMoE asks its online policy without
        # ``check_children``, so Native re-quantizes layer 5's experts PTPC
        {"exclude": _EXPERTS_BUT_5_BY_CHILD},
        # one layer's routed experts stored BF16, not 128 x 128 block FP8 (the programs read block-FP8 experts)
        {"stored_bf16": ["model.language_model.layers.5.mlp.experts"]},
    ],
)
def test_other_fp8_deployments_are_no_family(kwargs, remap):
    assert _family(_fp8_quant(remap=remap, **kwargs)) is None


@pytest.mark.parametrize("remap", [False, True])
def test_the_shared_expert_kept_by_checkpoint_names_is_served_once_remapped_to_the_built_module(
    remap,
):
    exclude = _NO_SHARED + [f"*shared_expert.{p}_proj" for p in ("gate", "up", "down")]
    # ``remap_layer_name`` rewrites ``*.gate_proj`` / ``*.up_proj`` to the gate_up_proj Native builds and asks under
    family = families.FP8BLOCK if remap else None
    assert _family(_fp8_quant(exclude=exclude, remap=remap)) == family


# no global target: PTPC by ordered rules on the GDN and attention projections, the indexers left unmatched
_RULES = {
    "model*.layers.*.linear_attn.*": "ptpc_fp8",
    "model*.layers.*.self_attn.[qkvo]*_proj": "ptpc_fp8",
}


@pytest.mark.parametrize("remap", [False, True])
def test_ordered_rules_resolve_as_native_resolves_them(remap):
    # unmatched, the indexers stay as stored
    assert _family(_fp8_quant(exclude=_NO_INDEXER, rules=_RULES, remap=remap)) == (
        families.FP8BLOCK
    )
    # a rule naming one indexer by Native's own spelling: Native quantizes it under either spelling
    rules = _RULES | {"model.layers.3.self_attn.indexer.index_qk_proj": "ptpc_fp8"}
    assert _family(_fp8_quant(exclude=_NO_INDEXER, rules=rules, remap=remap)) is None


@pytest.mark.parametrize("remap", [False, True])
def test_indexers_excluded_by_module_name_are_served(remap):
    exclude = _QSA_INDEXERS_BUT_3 + [_INDEXER_3]
    assert _family(_fp8_quant(exclude=exclude, remap=remap)) == families.FP8BLOCK


@pytest.mark.parametrize("remap", [False, True])
def test_experts_excluded_online_by_module_name_are_served(remap):
    # the refused case's list with layer 5's experts named as the module FusedMoE asks under
    exclude = _EXPERTS_BUT_5_BY_CHILD[:-1] + [
        "model.language_model.layers.5.mlp.experts"
    ]
    assert _family(_fp8_quant(exclude=exclude, remap=remap)) == families.FP8BLOCK


def test_the_drafter_indexer_alone_left_quantized_is_refused_but_named_it_is_served():
    served = _MTP_BUT_INDEXER + ["mtp.layers.0.self_attn.indexer*"]
    assert _family(_fp8_quant(exclude=served)) == families.FP8BLOCK


def test_block_quantization_round_trips_within_e4m3():
    torch.manual_seed(0)
    # blocks of very different magnitude
    w = torch.randn(256, 384) * torch.logspace(-3, 1, 384)
    w[128:, 256:] = 0  # an all-zero block
    q, s = quant_block_fp8(w.to(torch.bfloat16))
    assert q.dtype == torch.float8_e4m3fn and s.shape == (2, 3)
    assert s[1, 2] == 1 and not q[128:, 256:].float().any()
    back = dequant_block_fp8(q, s).float()
    ref = w.to(torch.bfloat16).float()
    # E4M3 (3 mantissa bits): half an ulp, at most |w| / 16, or half the scaled subnormal step 2^-9; then the
    # BF16 rounding of the dequantized value
    for r in range(2):
        for c in range(3):
            blk = (slice(r * 128, r * 128 + 128), slice(c * 128, c * 128 + 128))
            err = (back[blk] - ref[blk]).abs()
            tol = ref[blk].abs() * (1 / 16 + 2.0**-8) + s[r, c] * 2.0**-10
            assert bool((err <= tol).all())
    with pytest.raises(ValueError, match="do not tile"):
        dequant_block_fp8(q, s[:, :2])


def test_the_extra_slot_keeps_the_parameter_a_view_with_its_attributes():
    param = torch.nn.Parameter(torch.arange(24.0).reshape(4, 2, 3), requires_grad=False)
    param.is_shuffled = True
    before = param.clone()
    full = _with_slot(param, torch.full((2, 3), -1.0))
    assert full.shape == (5, 2, 3) and full.is_shuffled is True
    assert torch.equal(param, before) and param.data_ptr() == full.data_ptr()
    assert torch.equal(full[4], torch.full((2, 3), -1.0))


def test_block_fp8_expert_layout_checks():
    w = torch.zeros(3, 256, 128, dtype=torch.float8_e4m3fn)
    s = torch.ones(3, 2, 1)
    wspec = WeightSpec(
        "w13",
        "aiter.fp8blk.moe",
        (3, 256, 128),
        (torch.float8_e4m3fn,),
        attrs=(("is_shuffled", True),),
    )
    sspec = WeightSpec("s13", "f32.blk.moe", (3, 2, 1), (torch.float32,))
    with pytest.raises(LayoutError, match="is_shuffled"):
        check(w, wspec)  # unshuffled bytes look the same; only the flag tells
    w.is_shuffled = True
    check(w, wspec)
    check(s, sspec)
    s[-1, 1, 0] = 0
    with pytest.raises(LayoutError, match="finite and positive"):
        check(s, sspec)


def test_gdn_b_a_kept_bf16_where_atom_keeps_them_and_dequantized_where_stored_fp8():
    w = torch.randn(32, 64).to(torch.bfloat16)
    # the block-FP8 checkpoint: ATOM leaves b / a at source precision under online PTPC
    assert gdn_ba(w, None, ptpc=False) is w
    q = (torch.randn(32, 64) * 8).to(torch.float8_e4m3fn)
    s = torch.rand(32) + 0.5
    for ptpc in (False, True):  # a stored FP8 b / a is dequantized either way
        out = gdn_ba(q, s, ptpc=ptpc)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, (q.float() * s[:, None]).to(torch.bfloat16))


def test_block_fp8_experts_are_recognized_by_their_block_scales():
    def experts(w13, w2, s13):
        return SimpleNamespace(w13_weight=w13, w2_weight=w2, w13_weight_scale=s13)

    fp8 = torch.zeros(4, 256, 128, dtype=torch.float8_e4m3fn)
    blocks = torch.ones(4, 2, 1)
    assert block_fp8_experts(experts(fp8, fp8, blocks))
    assert not block_fp8_experts(experts(fp8, fp8, None))
    assert not block_fp8_experts(experts(fp8, fp8, torch.ones(4, 256)))  # per-row
    assert not block_fp8_experts(experts(fp8, fp8, torch.ones(4, 4, 1)))  # other blocks
    bf16 = fp8.to(torch.bfloat16)
    assert not block_fp8_experts(experts(bf16, bf16, blocks))


_ARGS = SimpleNamespace(w13="w13", s13="s13", w2="w2", s2="s2")
_GEO = SimpleNamespace(experts=2, hidden=256, moe_inter=128, layers=48)


def _fp8_moe(
    shuffled=True, w13_dtype=torch.float8_e4m3fn, w13_strided=False, s2_blocks=None
):
    """A layer's ``FusedMoE`` block-FP8 parameters as ATOM's ``Fp8MoEMethod`` leaves them (``_GEO``'s shape);
    ``w13_strided``: w13 a non-contiguous view of that shape; ``s2_blocks``: w2's scale blocks in place of
    [h / 128, i / 128]."""
    e, h, i = _GEO.experts, _GEO.hidden, _GEO.moe_inter

    def param(t):
        p = torch.nn.Parameter(t, requires_grad=False)
        p.is_shuffled = shuffled
        return p

    w13 = (
        torch.randn(e, h, 2 * i).to(w13_dtype).transpose(1, 2)
        if w13_strided
        else torch.randn(e, 2 * i, h).to(w13_dtype)
    )
    return SimpleNamespace(
        w13_weight=param(w13),
        w2_weight=param(torch.randn(e, h, i).to(torch.float8_e4m3fn)),
        w13_weight_scale=param(torch.rand(e, 2 * i // 128, h // 128) + 0.5),
        w2_weight_scale=param(
            torch.rand(e, *(s2_blocks or (h // 128, i // 128))) + 0.5
        ),
    )


def _shared(dtype=torch.bfloat16):
    h, i = _GEO.hidden, _GEO.moe_inter
    prefix = "model.language_model.layers.0.mlp.shared_expert."
    return {
        prefix + "gate_proj.weight": torch.randn(i, h).to(dtype),
        prefix + "up_proj.weight": torch.randn(i, h).to(dtype) * 4,
        prefix + "down_proj.weight": torch.randn(h, i).to(dtype),
    }


def _in_place(moe, shared, monkeypatch, shuffle=None):
    from atom.models.qwen38.mono import weights

    monkeypatch.setattr(weights, "read_tensors", lambda keys, ckpt, dev: dict(shared))
    shuffle = shuffle or (lambda w, layout: w)
    return fp8_experts_in_place(0, "ckpt", _GEO, moe, _ARGS, shuffle=shuffle)


class _RowShuffle:
    """A recorded stand-in for aiter's ``shuffle_weight``, not the identity: rows reversed."""

    def __init__(self):
        self.layouts = []

    def __call__(self, w, layout):
        self.layouts.append(layout)
        return w.flip(0).contiguous()


def test_the_shared_expert_becomes_slot_e_gate_then_up_and_atoms_params_views(
    monkeypatch,
):
    torch.manual_seed(0)
    moe, shared = _fp8_moe(), _shared()
    before = moe.w13_weight.clone()
    shuffle = _RowShuffle()
    out = _in_place(moe, shared, monkeypatch, shuffle)
    e = _GEO.experts
    assert out["w13"].shape[0] == out["s13"].shape[0] == e + 1
    assert out["w2"].shape[0] == out["s2"].shape[0] == e + 1
    assert moe.w13_weight.data_ptr() == out["w13"].data_ptr()
    assert torch.equal(moe.w13_weight.float(), before.float())
    assert out["w13"].is_shuffled and out["w2"].is_shuffled
    # slot E's weights go through the shuffle ATOM's experts went through (aiter's (16, 16) layout), its block
    # scales do not
    assert shuffle.layouts == [(16, 16), (16, 16)]
    keys = list(shared)
    gate_up = torch.cat([shared[keys[0]], shared[keys[1]]]).float()
    for w, s, ref in (
        (out["w13"][e], out["s13"][e], gate_up),
        (out["w2"][e], out["s2"][e], shared[keys[2]].float()),
    ):
        # (the stored slot is the shuffled one: un-shuffled, it is the shared expert)
        err = (dequant_block_fp8(w.flip(0), s).float() - ref).abs()
        assert bool((err <= ref.abs() / 16 + s.max() * 2.0**-9).all())


@pytest.mark.parametrize(
    "moe, shared, match",
    [
        (lambda: _fp8_moe(w13_dtype=torch.bfloat16), _shared, "not the block-FP8"),
        # w2's scales one per row block, not per 128 x 128 block
        (lambda: _fp8_moe(s2_blocks=(2, 128)), _shared, "s2: .* not the block-FP8"),
        (lambda: _fp8_moe(w13_strided=True), _shared, "w13: .* not the block-FP8"),
        (lambda: _fp8_moe(shuffled=False), _shared, "not shuffled"),
        (_fp8_moe, lambda: _shared(torch.float32), "not BF16"),
    ],
)
def test_other_expert_tensors_are_refused(moe, shared, match, monkeypatch):
    with pytest.raises(MonoUnsupported, match=match):
        _in_place(moe(), shared(), monkeypatch)


def test_the_drafters_block_fp8_experts_are_dequantized_to_bf16():
    torch.manual_seed(0)
    parts = [
        "mtp.layers.0.mlp.experts.0.gate_proj",
        "mtp.layers.0.mlp.experts.1.gate_proj",
    ]
    raw = {}
    for k in parts:
        raw[k + ".weight"], raw[k + ".weight_scale_inv"] = quant_block_fp8(
            torch.randn(128, 256).to(torch.bfloat16)
        )
    want = torch.cat(
        [
            dequant_block_fp8(raw[k + ".weight"], raw[k + ".weight_scale_inv"])
            for k in parts
        ]
    )
    got = stored_experts(raw, parts)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)
    assert not raw  # each expert's FP8 copy released as it goes
    bf16 = {k + ".weight": torch.randn(128, 256).to(torch.bfloat16) for k in parts}
    assert torch.equal(stored_experts(bf16, parts), torch.cat(list(bf16.values())))
