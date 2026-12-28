# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Checkpoint architecture (``hf_config.architectures[0]``) -> implementation.

Dotted paths, so an implementation is imported only when its architecture is
selected.
"""

from atom.utils import resolve_obj_by_qualname

support_model_arch_dict = {
    "Qwen3ForCausalLM": "atom.models.qwen3.Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM": "atom.models.qwen3_moe.Qwen3MoeForCausalLM",
    "LlamaForCausalLM": "atom.models.llama.LlamaForCausalLM",
    "MixtralForCausalLM": "atom.models.mixtral.MixtralForCausalLM",
    "DeepseekV3ForCausalLM": "atom.models.deepseek_v2.DeepseekV2ForCausalLM",
    "DeepseekV32ForCausalLM": "atom.models.deepseek_v2.DeepseekV2ForCausalLM",
    "DeepseekV41ForCausalLM": "atom.models.deepseek_v41.runtime.DeepseekV41RuntimeModel",
    "DeepseekV4ForCausalLM": "atom.models.deepseek_v4.DeepseekV4ForCausalLM",
    "GptOssForCausalLM": "atom.models.gpt_oss.GptOssForCausalLM",
    "GlmMoeDsaForCausalLM": "atom.models.deepseek_v2.GlmMoeDsaForCausalLM",
    "Glm4MoeForCausalLM": "atom.models.glm4_moe.Glm4MoeForCausalLM",
    "Qwen3NextForCausalLM": "atom.models.qwen3_next.Qwen3NextForCausalLM",
    "Qwen4ExpForConditionalGeneration": (
        "atom.models.qwen4_exp.Qwen4ExpForConditionalGeneration"
    ),
    "Qwen3_5ForConditionalGeneration": "atom.models.qwen3_5.Qwen3_5MultimodalModel",
    "Qwen3_5MoeForConditionalGeneration": "atom.models.qwen3_5.Qwen3_5MoeMultimodalModel",
    "Qwen3_5MoeForCausalLM": "atom.models.qwen3_5.Qwen3_5MoeForCausalLM",
    "KimiK25ForConditionalGeneration": "atom.models.kimi_k25.KimiK25ForCausalLM",
    "KimiK3ForConditionalGeneration": (
        "atom.models.kimi_k3.KimiK3ForConditionalGeneration"
    ),
    "MiniMaxM2ForCausalLM": "atom.models.minimax_m2.MiniMaxM2ForCausalLM",
    "MiMoV2ForCausalLM": "atom.models.mimo_v2.MiMoV2ForCausalLM",
    "MiMoV2FlashForCausalLM": "atom.models.mimo_v2.MiMoV2ForCausalLM",
    "Mistral3ForConditionalGeneration": "atom.models.mistral3.Mistral3TextOnly",
    "MistralForCausalLM": "atom.models.mistral3.Mistral3ForCausalLM",
    "MiniMaxM3SparseForCausalLM": "atom.models.minimax_m3.MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration": (
        "atom.models.minimax_m3.vl.MiniMaxM3SparseForConditionalGenerationVL"
    ),
    "MuseSparkForConditionalGeneration": (
        "atom.models.muse_spark.MuseSparkForConditionalGeneration"
    ),
    "Glm5NextForConditionalGeneration": (
        "atom.models.glm5_next.Glm5NextForConditionalGeneration"
    ),
}
# Model-specific Mono setup runs after the drafter arms the original layers.
# An installer may wrap the model or finish binding routing already inside it.
mono_decode_installers = {
    "Qwen4ExpForConditionalGeneration": "atom.models.qwen38.mono.dispatch.install_mono_decode",
    "DeepseekV4ForCausalLM": (
        "atom.models.deepseek_v4.mono.dispatch.install_mono_decode"
    ),
    "DeepseekV41ForCausalLM": (
        "atom.models.deepseek_v41.mono.dispatch.install_mono_decode"
    ),
    # its DSA indexers only (the layers keep GLM-5.2's own mono or production)
    "GlmMoeDsaForCausalLM": "atom.mono.dsa_indexer.dispatch.install_mono_decode",
    "KimiK3ForConditionalGeneration": (
        "atom.models.kimi_k3.mono.dispatch.install_mono_decode"
    ),
    "MiniMaxM3SparseForCausalLM": (
        "atom.models.minimax_m3.mono.dispatch.install_mono_decode"
    ),
    "MiniMaxM3SparseForConditionalGeneration": (
        "atom.models.minimax_m3.mono.dispatch.install_mono_decode"
    ),
    "MuseSparkForConditionalGeneration": (
        "atom.models.muse_spark.mono.dispatch.install_mono_decode"
    ),
}
# Snapshot of ATOM's built-in installers before any extension's `load()` runs,
# so plugin mode only invokes entries an extension registered or replaced.
_BUILTIN_MONO_DECODE_INSTALLERS = dict(mono_decode_installers)
# Speculative methods each architecture serves under pipeline_parallel_size > 1
# (its drafts verified per stage, its drafter's aux taps relayed across stages).
# Each one's drafter shares the target's embedding: the first stage builds it,
# and the last stage builds a copy unless this is a P/D producer
# (models.utils.pp_holds_embedding).
pp_speculative_methods = {
    "KimiK3ForConditionalGeneration": ("dspark",),
}


def pp_speculative_method(atom_config) -> str | None:
    """The configured speculative method, or None when there is none."""
    spec = atom_config.speculative_config
    if spec is None:
        return None
    return "dspark" if spec.use_dspark() else spec.method


def serves_pp_speculation(atom_config) -> bool:
    """Whether the architecture declares the configured method under PP."""
    method = pp_speculative_method(atom_config)
    archs = getattr(atom_config.hf_config, "architectures", None) or ()
    return method is not None and any(
        method in pp_speculative_methods.get(a, ()) for a in archs
    )


# Architectures with a decode kernel that a GPU queue eviction can hang: whether
# a deployment whose TP group spans nodes may run it (a dotted path, given the config).
gtt_over_nodes = {
    "DeepseekV41ForCausalLM": (
        "atom.models.deepseek_v41.mono.gfx1250.config.keeps_gtt_over_nodes"
    ),
}


def keeps_gtt_over_nodes(atom_config) -> bool:
    """Whether the workers of this TP group over nodes must keep driver-owned
    pinned memory, which no eviction follows from (``process_env.gpu_worker_env``).
    """
    if not atom_config.is_multinode_tp:
        return False
    hook = gtt_over_nodes.get(atom_config.hf_config.architectures[0])
    return hook is not None and resolve_obj_by_qualname(hook)(atom_config)
