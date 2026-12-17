# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM DFlash2 model surface using ATOM's fused convolution."""

import logging

import torch
from aiter.ops.triton.conv.block_local_dynamic_conv1d import (
    block_local_dynamic_conv1d as dflash2_grouped_conv,
)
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

from atom.spec_decode.dflash2_contract import (
    validate_bound_dflash2_kv,
    validate_dflash2_admission,
)

logger = logging.getLogger("atom")


class ATOMDFlashGroupedConv(VllmDFlashGroupedConv):
    """Upstream parameter/layout contract with ATOM's one-launch fused op."""

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
    ) -> torch.Tensor:
        return dflash2_grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.group_size,
        )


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
            raise ValueError("DFlash2DraftModel requires speculative_config")
        draft_model_config = speculative_config.draft_model_config
        if draft_model_config is None:
            raise ValueError("DFlash2DraftModel requires draft_model_config")
        draft_config = draft_model_config.hf_config
        rope = (
            getattr(draft_config, "rope_parameters", None)
            or getattr(draft_config, "rope_scaling", None)
            or {}
        )
        draft_uses_mrope = bool(
            getattr(draft_config, "mrope_section", None)
            or (isinstance(rope, dict) and rope.get("mrope_section"))
        )
        parallel_config = vllm_config.parallel_config
        geometry = validate_dflash2_admission(
            draft_config,
            vllm_config.model_config.hf_config,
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
            draft_uses_mrope=draft_uses_mrope,
            draft_is_multimodal=(
                getattr(draft_model_config, "multimodal_config", None) is not None
            ),
        )
        self._dflash2_profile = geometry.profile
        self._draft_kv_requested = getattr(speculative_config, "kv_cache_dtype", None)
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
