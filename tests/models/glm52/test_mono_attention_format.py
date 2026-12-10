# SPDX-License-Identifier: MIT
"""GLM-5.2 mono reads the attention storage production loaded.

A PTPC deployment keeps its preshuffled FP8 projections; a BF16 checkpoint
(``amd/GLM-5.2-MXFP4`` as shipped) hands the kernel its row-major BF16
projections in place -- a packed copy would pin another ~100 MB a layer; a
128x128 block-FP8 checkpoint hands it its own codes, row-major, and its own
block scales, which packing turns into the kernel's copy and then drops -- and
anything else is refused before a kernel is built. CPU-only.
"""

import importlib.util
import sys
import types
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.models.glm52.mono import weights as mono_weights
    from atom.models.glm52.mono.kernels.geometry_config import (
        EPS,
        SOFTMAX_SCALE,
        AttentionWeight,
        glm5_tp_config,
    )
    from atom.models.glm52.mono.weights import (
        attention_format,
        layer_weights,
        projection_weights,
    )
    from atom.mono.runtime.consensus import MonoUnsupported

CFG = glm5_tp_config(4)
FP8 = torch.float8_e4m3fn
SHAPES = {
    "fused_qkv_a_proj": (CFG.qkv_a_rows, CFG.hidden),
    "q_b_proj": (CFG.local_heads * (CFG.nope_dim + CFG.pe_dim), CFG.q_lora),
    "o_proj": (CFG.hidden, CFG.local_heads * CFG.v_dim),
}
# what a BF16 layer with its own indexer folds after q_a / kv_a
INDEX_ROWS = [128, 32]


def _linear(kind, rows, cols):
    if kind == "No":
        return SimpleNamespace(
            quant_type=SimpleNamespace(name="No"),
            params_dtype=torch.bfloat16,
            input_size=cols,
            weight=torch.empty(rows, cols, dtype=torch.bfloat16),
        )
    weight = torch.empty(rows, cols, dtype=FP8)
    weight.is_shuffled = True
    if kind == "per_1x128":
        scale = torch.rand((rows + 127) // 128, cols // 128)
    else:
        scale = torch.ones(rows, 1)
    return SimpleNamespace(
        quant_type=SimpleNamespace(name=kind),
        params_dtype=FP8,
        weight=weight,
        weight_scale=scale,
        is_output_padded=False,
    )


def _layer(kinds=("No", "No", "No"), *, folded_indexer=True):
    split = [CFG.q_lora, CFG.kv_lora, CFG.pe_dim]
    if folded_indexer:
        split += INDEX_ROWS
    rows = {name: shape[0] for name, shape in SHAPES.items()}
    rows["fused_qkv_a_proj"] = sum(split)
    attn = SimpleNamespace(
        qkv_a_split=split,
        mla_attn=SimpleNamespace(W_K_scale=torch.ones(1), W_V_scale=torch.ones(1)),
        **{
            name: _linear(kind, rows[name], SHAPES[name][1])
            for name, kind in zip(SHAPES, kinds)
        },
    )
    return SimpleNamespace(self_attn=attn)


def _norm(size):
    return SimpleNamespace(eps=EPS, weight=torch.ones(size, dtype=torch.bfloat16))


def _atom_mxfp4(rows, k):
    """ATOM MXFP4 expert storage on the meta device: the mapping only views it."""
    weight = torch.empty(rows * k // 2, dtype=torch.uint8, device="meta")
    weight.is_shuffled = True
    scale_bytes = (rows + 255) // 256 * 256 * ((k // 32 + 7) // 8 * 8)
    return weight, torch.empty(scale_bytes, dtype=torch.uint8, device="meta")


def _mapped_layer(kind, cfg=CFG):
    """A whole layer ``layer_weights`` maps: ``kind`` attention projections,
    production's per-tensor FP8 W_K / W_V (scales 0.25 / 0.5), a BF16 router and
    ATOM MXFP4 experts with the shared expert fused in."""
    layer = _layer((kind,) * 3, folded_indexer=False)
    attn = layer.self_attn
    attn.scaling = SOFTMAX_SCALE
    attn.q_a_layernorm = _norm(cfg.q_lora)
    attn.kv_a_layernorm = _norm(cfg.kv_lora)
    attn.mla_attn = SimpleNamespace(
        W_K=torch.zeros(cfg.local_heads, cfg.kv_lora, cfg.nope_dim).to(FP8),
        W_K_scale=torch.tensor([0.25]),
        W_V=torch.zeros(cfg.local_heads, cfg.v_dim, cfg.kv_lora).to(FP8),
        W_V_scale=torch.tensor([0.5]),
    )
    physical = cfg.n_experts + cfg.num_shared_experts
    experts = SimpleNamespace(
        global_num_experts=cfg.n_experts,
        local_num_experts=physical,
        num_fused_shared_experts=cfg.num_shared_experts,
        use_ep=False,
        quant_method=SimpleNamespace(is_guinterleave=False),
        intermediate_size_per_partition=cfg.inter,
    )
    experts.w13_weight, experts.w13_weight_scale = _atom_mxfp4(
        physical * 2 * cfg.inter, cfg.hidden
    )
    experts.w2_weight, experts.w2_weight_scale = _atom_mxfp4(
        physical * cfg.hidden, cfg.inter
    )
    gate = SimpleNamespace(
        quant_type=SimpleNamespace(name="No"),
        params_dtype=torch.bfloat16,
        input_size=cfg.hidden,
        weight=torch.zeros(cfg.n_experts, cfg.hidden, dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(cfg.n_experts),
    )
    layer.mlp = SimpleNamespace(experts=experts, gate=gate)
    layer.input_layernorm = _norm(cfg.hidden)
    layer.post_attention_layernorm = _norm(cfg.hidden)
    return layer


def _prepare_glm5_weights(monkeypatch):
    """``kernels/op.py``'s packing step. ``op.py`` imports the FlyDSL kernel
    source, which the CPU lane lacks and packing never reaches, so that one
    module is a stand-in here, and ``op.py`` is loaded under a private name so
    no later test imports the copy bound to it."""
    kernel = types.ModuleType("atom.models.glm52.mono.kernels.kernel")
    kernel.build_glm5_monokernel = None
    monkeypatch.setitem(sys.modules, kernel.__name__, kernel)
    origin = importlib.util.find_spec("atom.models.glm52.mono.kernels.op").origin
    spec = importlib.util.spec_from_file_location("_glm52_mono_op_under_test", origin)
    op = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, op)
    with stubbed_aiter(
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.tensor_shim",
    ):
        spec.loader.exec_module(op)
    return op.prepare_glm5_weights


@pytest.mark.parametrize(
    "kind, attention",
    [("No", AttentionWeight.BF16_ABSORB_FP8), ("per_Token", AttentionWeight.FP8_PTPC)],
)
def test_projections_are_read_in_place_in_the_format_production_loaded(kind, attention):
    layer = _layer((kind,) * 3, folded_indexer=kind == "No")
    attn = layer.self_attn
    assert attention_format(layer) is attention
    tensors = projection_weights(attn, CFG, attention)
    for key, name in zip(("qkv_a", "q_b", "o"), SHAPES):
        assert tensors[f"w_{key}"].data_ptr() == getattr(attn, name).weight.data_ptr()
        if kind == "per_Token":
            assert (
                tensors[f"s_{key}"].data_ptr()
                == getattr(attn, name).weight_scale.data_ptr()
            )
    if kind == "No":
        # q_a / kv_a lead the folded indexer's rows
        assert tensors["w_qkv_a"].shape == SHAPES["fused_qkv_a_proj"]


def test_mixed_attention_storage_is_refused():
    with pytest.raises(MonoUnsupported, match="mix formats"):
        attention_format(_layer(kinds=("per_Token", "No", "No")))


def test_block128_fp8_projections_map_the_checkpoint_codes_and_scales():
    layer = _layer(("per_1x128",) * 3, folded_indexer=False)
    attn = layer.self_attn
    assert attention_format(layer) is AttentionWeight.FP8_BLOCK128
    tensors = projection_weights(attn, CFG, AttentionWeight.FP8_BLOCK128)
    for key, (name, (rows, cols)) in zip(("qkv_a", "q_b", "o"), SHAPES.items()):
        weight, scale = tensors[f"w_{key}"], tensors[f"s_{key}"]
        assert weight.dtype == FP8 and weight.shape == (rows, cols)
        assert weight.is_contiguous() and scale.is_contiguous()
        assert torch.equal(
            scale, getattr(attn, name).weight_scale[: (rows + 127) // 128]
        )


def test_block128_w_uk_w_uv_scales_are_the_per_tensor_scale_on_the_kernel_grid():
    layer = _mapped_layer("per_1x128")
    impl = layer.self_attn.mla_attn
    t = layer_weights(layer, 0, 4, attention=AttentionWeight.FP8_BLOCK128).t
    uk_rows, uv_rows = CFG.local_heads * CFG.kv_lora, CFG.local_heads * CFG.v_dim
    # production's codes, read in place
    assert t["w_uk"].shape == (uk_rows, CFG.nope_dim)
    assert t["w_uk"].data_ptr() == impl.W_K.data_ptr()
    assert t["w_uv"].shape == (uv_rows, CFG.kv_lora)
    assert t["w_uv"].data_ptr() == impl.W_V.data_ptr()
    # W_UK one scale per (128 rows, 64 k), W_UV one per (128 rows, 128 k), each
    # the per-tensor scale
    assert torch.equal(
        t["s_uk"], torch.full((uk_rows // 128, CFG.nope_dim // 64), 0.25)
    )
    assert torch.equal(
        t["s_uv"], torch.full((uv_rows // 128, CFG.kv_lora // 128), 0.5)
    )
    assert t["s_uk"].is_contiguous() and t["s_uv"].is_contiguous()


def test_block128_w_uk_that_does_not_tile_its_block_scales_is_refused(monkeypatch):
    # nope_dim 96 is not a whole number of W_UK's 64-wide k blocks
    cfg = replace(CFG, nope_dim=96)
    monkeypatch.setattr(mono_weights, "glm5_tp_config", lambda npes: cfg)
    with pytest.raises(MonoUnsupported, match="do not tile into the block scales"):
        layer_weights(
            _mapped_layer("per_1x128", cfg),
            0,
            4,
            attention=AttentionWeight.FP8_BLOCK128,
        )


@pytest.mark.parametrize(
    "kind, attention",
    [
        ("per_1x128", AttentionWeight.FP8_BLOCK128),
        ("per_Token", AttentionWeight.FP8_PTPC),
    ],
)
def test_packing_pops_only_the_row_major_projections_it_packed(
    monkeypatch, kind, attention
):
    prepare_glm5_weights = _prepare_glm5_weights(monkeypatch)
    weights = layer_weights(_mapped_layer(kind), 0, 4, attention=attention)
    staged = {key: weights.t[key] for key in ("w_qkv_a", "w_q_b", "w_o")}
    prepared = prepare_glm5_weights(weights, attention)
    for key, tensor in staged.items():
        if attention is AttentionWeight.FP8_BLOCK128:
            # only the packed copy stays: the layer op overlays it on `weights.t`
            assert key not in weights.t
            assert prepared[key].data_ptr() != tensor.data_ptr()
        else:
            # read in place: production's own tensor, kept
            assert weights.t[key] is tensor
            assert prepared[key].data_ptr() == tensor.data_ptr()
    # what the build and the launch still read from `weights.t`
    for key in ("s_qkv_a", "s_q_b", "s_o", "w_uv", "s_uv"):
        assert key in weights.t


def test_unsupported_attention_storage_is_refused():
    with pytest.raises(
        MonoUnsupported, match="not PTPC FP8, 128x128 block FP8 or BF16"
    ):
        attention_format(_layer(kinds=("per_1x32",) * 3))


def test_bf16_absorbed_attention_storage_is_refused():
    layer = _layer()
    layer.self_attn.mla_attn.W_K_scale = None
    layer.self_attn.mla_attn.W_V_scale = None
    with pytest.raises(MonoUnsupported, match="ATOM_MLA_ABSORB_BF16"):
        attention_format(layer)


def test_a_layer_stored_unlike_the_deployment_is_refused():
    with pytest.raises(MonoUnsupported, match="attention is bf16_absorb_fp8"):
        layer_weights(_layer(), 0, 4, attention=AttentionWeight.FP8_PTPC)


def test_a_preshuffled_bf16_projection_is_refused():
    attn = _layer().self_attn
    attn.o_proj.weight.is_shuffled = True
    with pytest.raises(
        MonoUnsupported, match="o_proj BF16 weight must not be preshuffled"
    ):
        projection_weights(attn, CFG, AttentionWeight.BF16_ABSORB_FP8)


def test_a_fused_qkv_a_not_led_by_q_a_and_kv_a_is_refused():
    attn = _layer().self_attn
    attn.qkv_a_split = [CFG.kv_lora, CFG.q_lora, CFG.pe_dim]
    with pytest.raises(MonoUnsupported, match="fused_qkv_a split"):
        projection_weights(attn, CFG, AttentionWeight.BF16_ABSORB_FP8)
