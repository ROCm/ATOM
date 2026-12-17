"""Scope helpers for Qwen3.5 vLLM plugin patches.

The block-FP8 FULL-cudagraph MHA/MoE fixes are validated on Qwen3.5-35B-A3B only.
Larger Qwen3.5 variants (e.g. 397B) keep the default vLLM plugin paths.
"""

from __future__ import annotations

from atom.config import get_current_atom_config

# Qwen3.5-35B-A3B text config fingerprint (distinct from 397B-A17B).
_QWEN35_35B_A3B_HIDDEN = 2048
_QWEN35_35B_A3B_LAYERS = 40
_QWEN35_35B_A3B_EXPERTS = 256


def _qwen35_text_config(atom_config=None):
    atom_config = atom_config or get_current_atom_config()
    if atom_config is None:
        return None
    hf_config = atom_config.hf_config
    text_config = getattr(hf_config, "text_config", None)
    return text_config if text_config is not None else hf_config


def use_qwen35_vllm_attention_patch(atom_config=None) -> bool:
    """Whether the validated Qwen3.5-35B-A3B vLLM patch is supported.

    The 397B-A17B variant is intentionally excluded: its dimensions have not
    been validated on this legacy paged-attention path.
    """
    atom_config = atom_config or get_current_atom_config()
    plugin_config = getattr(atom_config, "plugin_config", None)
    if atom_config is None or not getattr(plugin_config, "is_vllm", False):
        return False
    hf_config = getattr(atom_config, "hf_config", None)
    archs = getattr(hf_config, "architectures", None) or []
    qwen35_archs = {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
    }
    model_type = getattr(hf_config, "model_type", "") or ""
    text_config = getattr(hf_config, "text_config", None)
    text_model_type = getattr(text_config, "model_type", "") if text_config else ""
    if not (
        any(a in qwen35_archs for a in archs)
        or model_type.startswith("qwen3_5")
        or text_model_type.startswith("qwen3_5")
    ):
        return False
    text_config = _qwen35_text_config(atom_config)
    if text_config is None:
        return False
    return (
        getattr(text_config, "hidden_size", None) == _QWEN35_35B_A3B_HIDDEN
        and getattr(text_config, "num_hidden_layers", None) == _QWEN35_35B_A3B_LAYERS
        and getattr(text_config, "num_experts", None) == _QWEN35_35B_A3B_EXPERTS
    )
