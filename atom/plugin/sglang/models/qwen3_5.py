# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from aiter.dist.parallel_state import get_pp_group as _aiter_pp_group
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig as SGLangQuantizationConfig,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration as _SglQwen35VL,
)
from sglang.srt.models.qwen3_5 import (
    Qwen3_5MoeForConditionalGeneration as _SglQwen35MoeVL,
)
from torch import nn

from atom.model_loader.loader import WeightsMapper
from atom.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
    Qwen3_5MoeForCausalLM,
    _apply_merged_in_proj_mapping,
    detect_fused_expert_format,
    get_fused_expert_mapping,
    load_fused_expert_weights,
)
from atom.models.utils import IntermediateTensors
from atom.plugin.sglang.attention_backend.attention_gdn import (
    SGLangGDNForwardContext,
)
from atom.plugin.sglang.runtime import (
    SGLangForwardBatchMetadata,
    SGLangPluginRuntime,
    plugin_runtime_scope,
)

_PACKED_MODULES_MAPPING = {
    "qkv_proj": ("qkv_proj", None),
    "in_proj_qkvz": ("in_proj_qkvz", None),
    "in_proj_ba": ("in_proj_ba", None),
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_up_proj": ["gate_proj", "up_proj"],
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    "in_proj_qkv": ("in_proj_qkvz", (0, 1, 2)),
    "in_proj_z": ("in_proj_qkvz", 3),
    "in_proj_b": ("in_proj_ba", 0),
    "in_proj_a": ("in_proj_ba", 1),
    ".gate.": (".gate.", 0),
    "shared_expert_gate": ("gate", 1),
}


def _validate_qwen35_runtime_contract(
    server_args: Any | None = None,
    *,
    unified_attn_enabled: bool | None = None,
) -> None:
    """Reject Qwen3.5 plugin combinations that otherwise fail silently.

    ATOM's GDN chunk kernel exposes recurrent states every 64 tokens, while
    SGLang snapshots at ``mamba_cache_chunk_size = max(64, page_size)``. An
    ``extra_buffer`` page size other than 64 therefore reads a valid but wrong
    recurrent-state row, producing fluent corruption instead of an exception.

    DFLASH target verification with Aiter has no ``custom_mask`` and must use
    Aiter's unified-attention path. Detect that at model construction rather
    than crashing on the first verify batch.
    """
    if server_args is None:
        try:
            from sglang.srt.runtime_context import get_server_args

            server_args = get_server_args()
        except Exception:  # noqa: BLE001 - standalone imports have no server
            return
    if server_args is None:
        return

    strategy = str(getattr(server_args, "mamba_radix_cache_strategy", "") or "")
    radix_disabled = bool(getattr(server_args, "disable_radix_cache", False))
    if (
        not radix_disabled
        and "extra_buffer" in strategy.lower()
        and int(getattr(server_args, "page_size", 0) or 0) != 64
    ):
        raise ValueError(
            "ATOM Qwen3.5 mamba radix cache with extra_buffer requires "
            "--page-size 64. Other page sizes select the wrong GDN snapshot "
            "offset and can silently produce incorrect output."
        )

    algorithm = str(getattr(server_args, "speculative_algorithm", "") or "").upper()
    backends = {
        str(getattr(server_args, name, "") or "").lower()
        for name in (
            "attention_backend",
            "decode_attention_backend",
            "prefill_attention_backend",
        )
    }
    if "DFLASH" not in algorithm or "aiter" not in backends:
        return

    if unified_attn_enabled is None:
        try:
            from sglang.srt.environ import envs as sglang_envs

            unified_attn_enabled = sglang_envs.SGLANG_USE_AITER_UNIFIED_ATTN.get()
        except Exception:  # noqa: BLE001 - absence means SGLang's false default
            unified_attn_enabled = False
    if not unified_attn_enabled:
        raise ValueError(
            "ATOM Qwen3.5 DFLASH with Aiter requires "
            "SGLANG_USE_AITER_UNIFIED_ATTN=1. Refusing to defer this "
            "misconfiguration to a first-request verify crash."
        )


def _make_qwen35_hf_mapper(language_model_prefix: str) -> WeightsMapper:
    # Qwen3.5 uses the same HF checkpoint keys for both paths below, but the
    # language-model subtree differs: the SGLang outer wrapper nests it under
    # `model.model.*`, while the ATOM inner model uses `model.*`.
    return WeightsMapper(
        orig_to_new_substr={"attn.qkv.": "attn.qkv_proj."},
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.model.": language_model_prefix,
            "model.language_model.lm_head.": "lm_head.",
            "model.language_model.": language_model_prefix,
            "lm_head.": "lm_head.",
        },
    )


_QWEN35_SGLANG_VL_HF_MAPPER = _make_qwen35_hf_mapper("model.model.")
_QWEN35_ATOM_HF_MAPPER = _make_qwen35_hf_mapper("model.")


def _patch_qwen35_moe_text_for_sparse_moe_block(hf_config: Any) -> None:
    tc = getattr(hf_config, "text_config", None)
    if tc is None:
        tc = hf_config
    mt = getattr(tc, "model_type", "") or ""
    if "qwen3_5" not in mt or "moe" not in mt:
        return
    tc.n_shared_experts = 1
    if hasattr(tc, "num_experts"):
        tc.n_routed_experts = tc.num_experts


def remap_qwen35_quant_config_for_sglang_plugin(atom_config: Any) -> None:
    # The split mapping, as ModelRunner remaps for the native model: each
    # projection keeps its own per-layer spec, and `gdn_in_proj_is_merged`
    # (asked afterwards, by the layers and the mapping below) sees them apart.
    # A merged remap would fold the in_proj_qkv/z/b/a specs onto one name
    # before that decision is made.
    atom_config.quant_config.remap_layer_name(
        atom_config.hf_config,
        packed_modules_mapping=dict(_PACKED_MODULES_MAPPING),
        weights_mapper=_QWEN35_ATOM_HF_MAPPER,
    )


def apply_prepare_model_adaptations(atom_config: Any, model_arch: str) -> None:
    if model_arch in {
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    }:
        _patch_qwen35_moe_text_for_sparse_moe_block(atom_config.hf_config)
    if model_arch in {
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }:
        remap_qwen35_quant_config_for_sglang_plugin(atom_config)


def _forward_qwen35_decoder_stack(
    decoder_stack: Qwen3_5Model,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    input_deepstack_embeds: torch.Tensor | None = None,
    dflash_capture_points: tuple[int, ...] = (),
) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
    has_deepstack = (
        input_deepstack_embeds is not None and input_deepstack_embeds.numel() > 0
    )
    if not has_deepstack and not dflash_capture_points:
        return decoder_stack(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )

    if _aiter_pp_group().is_first_rank:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = decoder_stack.get_input_embeddings(input_ids)
        residual = None
    else:
        assert intermediate_tensors is not None
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]

    hs = decoder_stack.config.hidden_size
    capture_points = set(dflash_capture_points)
    aux_hidden_states: list[torch.Tensor] = []
    for local_i, layer in enumerate(
        decoder_stack.layers[decoder_stack.start_layer : decoder_stack.end_layer]
    ):
        layer_num = decoder_stack.start_layer + local_i
        if layer_num in capture_points:
            # SGLang captures the previous layer's post-residual stream at the
            # next layer entrance. Clone because ATOM fused norms may update the
            # residual buffer in place during this layer.
            captured = hidden_states if residual is None else hidden_states + residual
            aux_hidden_states.append(captured.clone())

        hidden_states, residual = layer(positions, hidden_states, residual)
        if has_deepstack and layer_num < 3:
            sep = hs * layer_num
            hidden_states.add_(input_deepstack_embeds[:, sep : sep + hs])

    if not _aiter_pp_group().is_last_rank:
        return IntermediateTensors(
            {"hidden_states": hidden_states, "residual": residual}
        )
    hidden_states, _ = decoder_stack.norm(hidden_states, residual)
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


_QWEN35_SGLANG_LANGUAGE_MODEL_STACKS: dict[
    type[Qwen3_5ForCausalLMBase], type[nn.Module]
] = {}


def _get_qwen35_language_model_stack_cls(
    atom_model_cls: type[Qwen3_5ForCausalLMBase],
) -> type[nn.Module]:
    stack_cls = _QWEN35_SGLANG_LANGUAGE_MODEL_STACKS.get(atom_model_cls)
    if stack_cls is not None:
        return stack_cls

    class _AtomQwen35LanguageModelAdapter(atom_model_cls):
        _pending_vlm_root_config: Any = None

        def __init__(
            self,
            config: Any,
            quant_config: SGLangQuantizationConfig | None = None,
            prefix: str = "",
        ) -> None:
            del prefix
            from atom.plugin.sglang.prepare import prepare_model

            nn.Module.__init__(self)
            root_config = type(self)._pending_vlm_root_config
            if root_config is None:
                root_config = config
            atom_lm = prepare_model(config=root_config)
            if atom_lm is None:
                arch = getattr(root_config, "architectures", ["unknown"])[0]
                raise ValueError(f"ATOM failed to build language model for {arch}")

            self.config = atom_lm.config
            self.quant_config = quant_config or atom_lm.atom_config.quant_config
            self.atom_config = atom_lm.atom_config
            self.model = atom_lm.model
            self.make_empty_intermediate_tensors = (
                atom_lm.make_empty_intermediate_tensors
            )
            self.dflash_capture_points: tuple[int, ...] = ()
            # Keep a strong reference to the full ATOM LM without registering it
            # as another submodule tree, so parameter names still flow through
            # the SGLang wrapper's expected `model.*` / `lm_head.*` prefixes.
            self.__dict__["_atom_lm"] = atom_lm

        @property
        def embed_tokens(self) -> nn.Module:
            return self.model.embed_tokens

        @property
        def layers(self) -> nn.Module:
            return self.model.layers

        @property
        def norm(self) -> nn.Module:
            return self.model.norm

        @property
        def start_layer(self) -> int:
            return self.model.start_layer

        @property
        def end_layer(self) -> int:
            return self.model.end_layer

        @property
        def vocab_size(self) -> int:
            return self.model.vocab_size

        @property
        def lm_head(self) -> nn.Module:
            return self._atom_lm.lm_head

        def get_input_embeddings(
            self, input_ids: torch.Tensor | None = None
        ) -> torch.Tensor | nn.Module:
            if input_ids is None:
                return self.model.embed_tokens
            return self.model.get_input_embeddings(input_ids)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.model.embed_input_ids(input_ids)

        def set_dflash_layers_to_capture(self, layers_to_capture: list[int]) -> None:
            pp_group = _aiter_pp_group()
            if getattr(pp_group, "world_size", 1) != 1:
                raise ValueError("ATOM Qwen3.5 DFLASH currently requires PP1.")
            if bool(getattr(self.atom_config, "enable_dp_attention", False)):
                raise ValueError(
                    "ATOM Qwen3.5 DFLASH currently does not support DP attention."
                )

            capture_points = tuple(int(layer) for layer in layers_to_capture)
            if tuple(sorted(set(capture_points))) != capture_points:
                raise ValueError(
                    "DFLASH capture points must be sorted and unique, "
                    f"got {capture_points}."
                )
            if any(
                layer < self.start_layer or layer >= self.end_layer
                for layer in capture_points
            ):
                raise ValueError(
                    "DFLASH capture point is outside the local decoder stack: "
                    f"points={capture_points}, range=[{self.start_layer}, {self.end_layer})."
                )
            self.dflash_capture_points = capture_points

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            forward_batch: ForwardBatch | None = None,
            input_embeds: torch.Tensor | None = None,
            pp_proxy_tensors: PPProxyTensors | None = None,
            input_deepstack_embeds: torch.Tensor | None = None,
            save_kv_cache: bool = True,
            **kwargs: Any,
        ):
            kwargs = dict(kwargs)
            if inputs_embeds is None:
                inputs_embeds = input_embeds
            if inputs_embeds is None:
                inputs_embeds = kwargs.pop("inputs_embeds", None)
            del kwargs

            with (
                plugin_runtime_scope(framework="sglang", atom_config=self.atom_config),
                SGLangPluginRuntime(
                    atom_config=self.atom_config,
                    forward_batch=forward_batch,
                    positions=positions,
                    input_ids=input_ids,
                    input_embeds=inputs_embeds,
                    set_forward_context=True,
                ) as runtime,
            ):
                metadata = SGLangForwardBatchMetadata.build(
                    runtime.forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    save_kv_cache=save_kv_cache,
                )

                if intermediate_tensors is None:
                    intermediate_tensors = (
                        SGLangForwardBatchMetadata.to_intermediate_tensors(
                            pp_proxy_tensors,
                            metadata,
                        )
                    )

                with (
                    SGLangForwardBatchMetadata.bind(metadata),
                    SGLangGDNForwardContext.bind(metadata),
                ):
                    out = _forward_qwen35_decoder_stack(
                        self.model,
                        runtime.input_ids,
                        runtime.positions,
                        intermediate_tensors=intermediate_tensors,
                        inputs_embeds=runtime.input_embeds,
                        input_deepstack_embeds=input_deepstack_embeds,
                        dflash_capture_points=self.dflash_capture_points,
                    )
                out = runtime.trim_output(out)
                if isinstance(out, IntermediateTensors):
                    return PPProxyTensors(dict(out.tensors))
                return out

    _QWEN35_SGLANG_LANGUAGE_MODEL_STACKS[atom_model_cls] = (
        _AtomQwen35LanguageModelAdapter
    )
    return _AtomQwen35LanguageModelAdapter


class _Qwen3_5ConditionalGenerationSglangBase:
    packed_modules_mapping = _PACKED_MODULES_MAPPING
    atom_language_model_cls: type[Qwen3_5ForCausalLMBase] = Qwen3_5ForCausalLM
    hf_to_sglang_mapper = _QWEN35_SGLANG_VL_HF_MAPPER

    def _prepare_sglang_root_config(self, config: Any) -> None:
        del config

    def __init__(
        self,
        config: Any,
        quant_config: SGLangQuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        _validate_qwen35_runtime_contract()
        self._prepare_sglang_root_config(config)
        stack_cls = _get_qwen35_language_model_stack_cls(
            type(self).atom_language_model_cls
        )
        stack_cls._pending_vlm_root_config = config
        try:
            super().__init__(
                config,
                quant_config,
                prefix,
                language_model_cls=stack_cls,
            )
        finally:
            stack_cls._pending_vlm_root_config = None
        self.language_model = self.model
        self.atom_config = self.model.atom_config
        self.lm_head = self.model.lm_head
        # The inner ATOM model is built with prefix "" (`model.layers.*`).
        self.packed_modules_mapping = _apply_merged_in_proj_mapping(
            dict(type(self).packed_modules_mapping), self.atom_config
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        if quant_config is not None and hasattr(quant_config, "packed_modules_mapping"):
            quant_config.packed_modules_mapping = self.packed_modules_mapping

    def _load_weights_in_plugin_mode(
        self,
        *,
        weights_mapper: WeightsMapper | None = None,
        load_fused_expert_weights_fn=None,
    ) -> set[str]:
        from atom import extensions
        from atom.model_loader.loader import load_model_in_plugin_mode
        from atom.plugin.prepare import install_extension_model

        loaded = load_model_in_plugin_mode(
            model=self,
            config=self.atom_config,
            prefix="",
            weights_mapper=weights_mapper,
            load_fused_expert_weights_fn=load_fused_expert_weights_fn,
        )
        if extensions.loaded_extensions():
            with plugin_runtime_scope(framework="sglang", atom_config=self.atom_config):
                install_extension_model(
                    self.model._atom_lm, self.atom_config, allow_replace=False
                )
            self.model.model = self.model._atom_lm.model
            self.lm_head = self.model._atom_lm.lm_head
        return loaded

    @property
    def disable_fused_shared_loading(self) -> bool:
        """True when this checkpoint keeps `shared_expert.*` as standalone
        modules, so the loader must not rewrite those keys into
        `mlp.experts.<n_routed_experts>.*`. Read from the built model so it
        always agrees with the structure the weights have to land in.
        """
        return any(".shared_expert." in name for name, _ in self.named_parameters())


class Qwen3_5ForConditionalGeneration(
    _Qwen3_5ConditionalGenerationSglangBase, _SglQwen35VL
):
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        return self._load_weights_in_plugin_mode(
            weights_mapper=self.hf_to_sglang_mapper
        )


class Qwen3_5MoeForConditionalGeneration(
    _Qwen3_5ConditionalGenerationSglangBase, _SglQwen35MoeVL
):
    atom_language_model_cls = Qwen3_5MoeForCausalLM

    def _prepare_sglang_root_config(self, config: Any) -> None:
        _patch_qwen35_moe_text_for_sparse_moe_block(config)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def detect_fused_expert_format(self, weight_name: str) -> bool:
        return detect_fused_expert_format(weight_name)

    def get_fused_expert_mapping(self) -> list[tuple[str, str, str]]:
        return get_fused_expert_mapping()

    def load_fused_expert_weights(
        self,
        original_name: str,
        name: str,
        params_dict: dict,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
    ) -> bool:
        return load_fused_expert_weights(
            original_name,
            name,
            params_dict,
            loaded_weight,
            shard_id,
            num_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        return self._load_weights_in_plugin_mode(
            weights_mapper=self.hf_to_sglang_mapper,
            load_fused_expert_weights_fn=self.load_fused_expert_weights,
        )


# SGLang discovers these multimodal wrappers from this module's `EntryClass`.
# They are not covered by `base_model_wrapper.py`, whose generated entries only
# handle the plain causal-LM architectures in `MODEL_ARCH_SPECS`.
EntryClass = [Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration]
