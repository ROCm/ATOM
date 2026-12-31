# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM DFlash2 model surface using ATOM's fused convolution."""

import logging

import torch
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer as VllmDFlash2Qwen3DecoderLayer,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM as VllmDFlash2Qwen3ForCausalLM,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3Model as VllmDFlash2Qwen3Model,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlashGroupedConv as VllmDFlashGroupedConv,
)
from vllm.model_executor.models.utils import maybe_prefix

from atom.config import get_current_atom_config
from atom.models.dflash2.layers import convolve_dflash2_side
from atom.plugin.vllm.register import _VLLM_MODEL_REGISTRY_OVERRIDES
from atom.spec_decode.dflash2_contract import (
    DFLASH2_PROFILES,
    DRAFT_ARCHITECTURE,
    draft_modality_flags,
    validate_bound_dflash2_kv,
    validate_dflash2_deployment,
)

logger = logging.getLogger("atom")

# The targets this plugin drafts for: a GQA profile's architectures that the
# plugin registers, once each, sorted.
PLUGIN_DRAFT_TARGETS = tuple(
    sorted(
        {
            architecture
            for profile in DFLASH2_PROFILES
            if not profile.is_mla
            for architecture in profile.target_architectures
            if architecture in _VLLM_MODEL_REGISTRY_OVERRIDES
        }
    )
)


def target_dflash2_profile():
    """The profile the ATOM-built target's ``Config`` admitted for this pair.

    The plugin registers ATOM's draft class for every ``DFlash2DraftModel``,
    but only a target ATOM builds sets the current ATOM config and resolves a
    profile, and the draft is vLLM's Qwen3 GQA decoder: a vLLM-native target,
    or a profile with an MLA draft (Kimi-K3), is refused here by name, not by
    a bare assertion or a weight-load failure later.
    """
    try:
        atom_config = get_current_atom_config()
    except AssertionError:
        atom_config = None
    speculative_config = atom_config.speculative_config if atom_config else None
    profile = speculative_config.dflash2_profile if speculative_config else None
    if profile is None or profile.is_mla:
        reason = (
            f"profile {profile.profile_id} has an MLA draft"
            if profile is not None
            else "this target admitted no profile"
        )
        raise ValueError(
            f"The ATOM vLLM plugin's {DRAFT_ARCHITECTURE} drafts only for a "
            "target ATOM builds with a registered GQA DFlash2 profile, one of "
            f"{', '.join(PLUGIN_DRAFT_TARGETS)}; {reason}. Set "
            "ATOM_DISABLE_VLLM_PLUGIN=1 to serve vLLM's own DFlash2 draft."
        )
    return profile


class ATOMDFlashGroupedConv(VllmDFlashGroupedConv):
    """Upstream parameter/layout contract with ATOM's one-launch fused op."""

    _convolve = convolve_dflash2_side


class ATOMDFlash2Qwen3DecoderLayer(VllmDFlash2Qwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_args = {
            "hidden_size": config.hidden_size,
            "taps": int(draft_config["conv_kernel_size"]),
            "group_size": int(draft_config["conv_group_size"]),
            "block_size": 1 + speculative_config.num_speculative_tokens,
            "params_dtype": vllm_config.model_config.dtype,
            "quant_config": quant_config,
        }
        self.attention_conv = ATOMDFlashGroupedConv(
            **conv_args,
            prefix=maybe_prefix(prefix, "attention_conv"),
        )
        self.mlp_conv = ATOMDFlashGroupedConv(
            **conv_args,
            prefix=maybe_prefix(prefix, "mlp_conv"),
        )


class ATOMDFlash2Qwen3Model(VllmDFlash2Qwen3Model):
    decoder_layer_cls = ATOMDFlash2Qwen3DecoderLayer


class DFlash2Qwen3ForCausalLM(VllmDFlash2Qwen3ForCausalLM):
    """Draft model; vLLM owns the pinned speculator and sampling state."""

    model_cls = ATOMDFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        speculative_config = vllm_config.speculative_config
        if speculative_config is None:
            raise ValueError(f"{DRAFT_ARCHITECTURE} requires speculative_config")
        draft_model_config = speculative_config.draft_model_config
        if draft_model_config is None:
            raise ValueError(f"{DRAFT_ARCHITECTURE} requires draft_model_config")
        draft_config = draft_model_config.hf_config
        parallel_config = vllm_config.parallel_config
        # The target was built first, and its `Config` admission resolved the
        # pair's profile; this draft checks vLLM's own runtime values against
        # it.
        self._dflash2_profile = target_dflash2_profile()
        validate_dflash2_deployment(
            self._dflash2_profile,
            speculative_config.num_speculative_tokens,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            prefill_context_parallel_size=(
                parallel_config.prefill_context_parallel_size
            ),
            tensor_parallel_size=parallel_config.tensor_parallel_size,
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            decode_context_parallel_size=parallel_config.decode_context_parallel_size,
            enable_tbo=parallel_config.enable_dbo,
            kv_transfer_config=vllm_config.kv_transfer_config,
            # The host's resolved dtype, which the target runs in.
            target_dtype=vllm_config.model_config.dtype,
            **draft_modality_flags(
                draft_config,
                is_multimodal=draft_model_config.multimodal_config is not None,
            ),
        )
        self._draft_kv_requested = speculative_config.kv_cache_dtype
        self._draft_kv_contract_logged = False
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping=None,
    ) -> None:
        if (
            context_slot_mapping is not None
            and self._draft_kv_requested is not None
            and not self._draft_kv_contract_logged
        ):
            caches = [layer.self_attn.attn.kv_cache for layer in self.model.layers]
            dtype = validate_bound_dflash2_kv(
                caches,
                self._draft_kv_requested,
                expected_layers=self._dflash2_profile.num_hidden_layers,
            )
            logger.info(
                "DFlash2 private KV bound: profile=%s layers=%d "
                "requested=%s dtype=%s",
                self._dflash2_profile.profile_id,
                len(caches),
                self._draft_kv_requested,
                dtype,
            )
            self._draft_kv_contract_logged = True
        return super().precompute_and_store_context_kv(
            context_states,
            context_positions,
            context_slot_mapping,
        )


EntryClass = DFlash2Qwen3ForCausalLM
