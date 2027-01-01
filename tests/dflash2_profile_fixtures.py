# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atom.model_loader.weight_dispatch import LoadedWeightsRecord

PROFILE_CASES = {
    "qwen38": {
        "target_architecture": "Qwen3_5ForConditionalGeneration",
        "target_model_type": "qwen3_5",
        "text_model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "vocab_size": 248320,
        "target_depth": 64,
        "draft_depth": 5,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "mlp": 17408,
        "window": 2048,
        "max_positions": 262144,
        "rope_theta": 10000000,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "taps": (5, 19, 33, 47, 61),
        "mask": 248070,
        "top_k": 16,
    },
    "minimax_m31_flash": {
        "target_architecture": "MiniMaxM3SparseForConditionalGeneration",
        "target_model_type": "minimax_m3_vl",
        "text_model_type": "minimax_m3",
        "hidden_size": 6144,
        "vocab_size": 200064,
        "target_depth": 60,
        "draft_depth": 5,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 128,
        "mlp": 12288,
        "window": 2048,
        "max_positions": 1048576,
        "rope_theta": 5000000,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "taps": (5, 16, 26, 37, 47, 58),
        "mask": 200061,
        "top_k": 32,
    },
    "glm53_flash": {
        "target_architecture": "Glm5NextForConditionalGeneration",
        "target_model_type": "glm5_next",
        "text_model_type": "glm5_next_text",
        "hidden_size": 4096,
        "vocab_size": 154880,
        "target_depth": 45,
        "draft_depth": 5,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "mlp": 12288,
        "window": 2048,
        "max_positions": 1048576,
        "rope_theta": 10000,
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "taps": (5, 14, 24, 33, 42),
        "mask": 154856,
        "top_k": 16,
    },
    "glm53": {
        "target_architecture": "GlmMoeDsaForCausalLM",
        "target_model_type": "glm_moe_dsa",
        "text_model_type": "glm_moe_dsa",
        "hidden_size": 6144,
        "vocab_size": 154880,
        "target_depth": 78,
        "draft_depth": 6,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 128,
        "mlp": 12288,
        "window": 2048,
        "max_positions": 1048576,
        "rope_theta": 1000000,
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "taps": (5, 19, 33, 47, 61, 75),
        "mask": 154856,
        "top_k": 16,
    },
    # As `_normalize_dflash2_config` re-declares the MLA checkpoint: one KV
    # head of the 512 + 64 latent width, the MLA geometry under dflash2_mla.
    "kimi_k31_pro": {
        "target_architecture": "KimiK31ForConditionalGeneration",
        "target_model_type": "kimi_k31",
        "text_model_type": "kimi_linear",
        "hidden_size": 7168,
        "vocab_size": 163840,
        "target_depth": 93,
        "draft_depth": 5,
        "heads": 96,
        "kv_heads": 1,
        "head_dim": 576,
        "mlp": 14336,
        "window": 1024,
        "max_positions": 1048576,
        "rope_theta": 50000,
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "taps": (7, 23, 51, 67, 83, 91),
        "mask": 163824,
        "top_k": 32,
        "block": 5,
        "mla": (1536, 512, 128, 64, 128),
    },
}

MLA_FIELDS = (
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
)


def dflash2_profile_configs(profile_id: str):
    case = PROFILE_CASES[profile_id]
    text = SimpleNamespace(
        model_type=case["text_model_type"],
        hidden_size=case["hidden_size"],
        vocab_size=case["vocab_size"],
        num_hidden_layers=case["target_depth"],
        # Declared, as `get_hf_text_config` asserts; admission does not read it.
        num_attention_heads=None,
    )
    target = SimpleNamespace(
        architectures=[case["target_architecture"]],
        model_type=case["target_model_type"],
        text_config=text,
        get_text_config=lambda: text,
    )
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=case["hidden_size"],
        vocab_size=case["vocab_size"],
        num_hidden_layers=case["draft_depth"],
        num_attention_heads=case["heads"],
        num_key_value_heads=case["kv_heads"],
        head_dim=case["head_dim"],
        intermediate_size=case["mlp"],
        num_target_layers=case["target_depth"],
        layer_types=["sliding_attention"] * case["draft_depth"],
        sliding_window=case["window"],
        max_position_embeddings=case["max_positions"],
        rope_parameters={
            "rope_theta": case["rope_theta"],
            "rope_type": "default",
        },
        attention_bias=case["attention_bias"],
        dflash_config={
            "block_size": case.get("block", 8),
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": case["top_k"],
            "target_layer_ids": list(case["taps"]),
            "mask_token_id": case["mask"],
        },
        rms_norm_eps=case["rms_norm_eps"],
        hidden_act=case["hidden_act"],
    )
    if "mla" in case:
        draft.dflash_config["attention_mode"] = "mla"
        draft.dflash2_mla = dict(zip(MLA_FIELDS, case["mla"]))
    return draft, target


def checkpoint_weight_names(profile) -> tuple[str, ...]:
    """The DFlash2-specific tensors a draft checkpoint of `profile` ships."""
    names = ["fc.weight", "hidden_norm.weight", "final_norm.weight"]
    for index in range(profile.num_hidden_layers):
        prefix = f"layers.{index}"
        names.extend(
            (
                f"{prefix}.attention_conv.base_kernel",
                f"{prefix}.attention_conv.kernel_projection.weight",
                f"{prefix}.mlp_conv.base_kernel",
                f"{prefix}.mlp_conv.kernel_projection.weight",
            )
        )
    names.extend(
        (
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
            "candidate_selector.hidden_projection.weight",
        )
    )
    return tuple(names)


def load_draft_checkpoint(model, checkpoint, load_dummy=None) -> "LoadedWeightsRecord":
    """Load `checkpoint`, `(name, tensor)` pairs, into the draft `model` the
    way serving does (`load_weights_into_model`); the load's record."""
    from atom.model_loader.loading_core import load_weights_into_model

    def weights_iterator(_path, _disable_mmap, wants=None):
        for name, tensor in checkpoint:
            if wants is None or wants(name):
                yield name, tensor

    return load_weights_into_model(
        model=model,
        model_name_or_path="<synthetic>",
        hf_config=SimpleNamespace(num_hidden_layers=len(model.layers)),
        load_dummy=load_dummy,
        default_weight_loader=lambda param, weight: param.data.copy_(weight),
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=weights_iterator,
    )


def synthetic_draft_checkpoint(model_class, profile):
    """A tiny `model_class` draft with `profile`'s parameter surface (its layer
    count, its GQA or MLA attention) and the checkpoint that fills every one of
    its parameters, `(name, tensor)` pairs named as the published checkpoint
    names them (``q_proj``, ``norm.weight``)."""
    import torch
    from torch import nn

    from atom.model_loader.weight_dispatch import PackedModule

    class PackedLinear(nn.Module, PackedModule):
        """A packed linear: declares the shard ids its weight loader takes."""

        def __init__(self, shard_ids):
            super().__init__()
            self._shard_ids = frozenset(shard_ids)

        @property
        def shard_ids(self) -> frozenset:
            return self._shard_ids

    model = model_class.__new__(model_class)
    nn.Module.__init__(model)
    model.profile = profile
    checkpoint = []

    def parameter(owner, name, shape=(2, 2)):
        value = nn.Parameter(torch.zeros(shape))
        setattr(owner, name, value)
        return value

    def module(owner, name, *params):
        child = nn.Module()
        setattr(owner, name, child)
        for param in params:
            parameter(child, param)
        return child

    def direct(name, param):
        checkpoint.append((name, torch.full_like(param, len(checkpoint) + 1)))

    def packed(owner, attribute, shape, sources):
        # `sources`: (checkpoint name, shard id) per shard, in the order the
        # model's weight loader lays them out.
        shard_ids = [shard_id for _name, shard_id in sources]
        child = PackedLinear(shard_ids)
        setattr(owner, attribute, child)
        param = parameter(child, "weight", shape)
        width = param.shape[0] // len(sources)

        def load(target, value, shard_id):
            offset = shard_ids.index(shard_id) * width
            target.data[offset : offset + width].copy_(value)

        param.weight_loader = load
        for name, _shard_id in sources:
            checkpoint.append(
                (name, torch.full_like(param[:width], len(checkpoint) + 1))
            )

    for name in ("fc", "hidden_norm", "final_norm"):
        module(model, name, "weight")
    direct("fc.weight", model.fc.weight)
    direct("hidden_norm.weight", model.hidden_norm.weight)
    direct("norm.weight", model.final_norm.weight)

    model.layers = nn.ModuleList()
    for index in range(profile.num_hidden_layers):
        prefix = f"layers.{index}"
        layer = nn.Module()
        model.layers.append(layer)
        attn = layer.self_attn = nn.Module()
        if profile.mla_geometry is None:
            packed(
                attn,
                "qkv_proj",
                (6, 2),
                [(f"{prefix}.self_attn.{s}_proj.weight", s) for s in ("q", "k", "v")],
            )
            owned = ("o_proj", "q_norm", "k_norm")
        else:
            packed(
                attn,
                "fused_qkv_a_proj",
                (4, 2),
                [
                    (f"{prefix}.self_attn.q_a_proj.weight", 0),
                    (f"{prefix}.self_attn.kv_a_proj_with_mqa.weight", 1),
                ],
            )
            owned = ("q_a_layernorm", "q_b_proj", "kv_a_layernorm", "kv_b_proj")
            owned += ("o_proj",)
        for name in owned:
            direct(
                f"{prefix}.self_attn.{name}.weight",
                module(attn, name, "weight").weight,
            )
        for name in ("input_layernorm", "post_attention_layernorm"):
            direct(f"{prefix}.{name}.weight", module(layer, name, "weight").weight)
        mlp = layer.mlp = nn.Module()
        packed(
            mlp,
            "gate_up_proj",
            (4, 2),
            [
                (f"{prefix}.mlp.gate_proj.weight", 0),
                (f"{prefix}.mlp.up_proj.weight", 1),
            ],
        )
        direct(
            f"{prefix}.mlp.down_proj.weight", module(mlp, "down_proj", "weight").weight
        )
        for name in ("attention_conv", "mlp_conv"):
            conv = module(layer, name, "base_kernel")
            module(conv, "kernel_projection", "weight")
            direct(f"{prefix}.{name}.base_kernel", conv.base_kernel)
            direct(
                f"{prefix}.{name}.kernel_projection.weight",
                conv.kernel_projection.weight,
            )

    selector = module(
        model, "candidate_selector", "predecessor_codebook", "successor_codebook"
    )
    module(selector, "hidden_projection", "weight")
    for name in ("predecessor_codebook", "successor_codebook"):
        direct(f"candidate_selector.{name}", getattr(selector, name))
    direct(
        "candidate_selector.hidden_projection.weight",
        selector.hidden_projection.weight,
    )
    return model, checkpoint
