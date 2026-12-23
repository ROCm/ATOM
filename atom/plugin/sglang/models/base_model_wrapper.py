# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM model wrappers for SGLang external model loading.

Registers model architecture classes via SGLANG_EXTERNAL_MODEL_PACKAGE,
replacing sglang's built-in implementations with ATOM-optimized versions.

To add a new model, add its architecture to ``MODEL_ARCH_SPECS`` in
``atom/plugin/sglang/runtime/model_arch.py``.
"""

import functools
import inspect
import logging
from collections.abc import Iterable
from typing import Any

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_parallel
from torch import nn

from atom.plugin.sglang.runtime import (
    MODEL_ARCH_SPECS,
    SGLangForwardBatchMetadata,
    SGLangPluginRuntime,
    bind_current_forward_batch,
    get_current_forward_batch,
    get_model_arch_spec,
    plugin_runtime_scope,
    resolve_model_arch_spec,
)
from atom.plugin.sglang.runtime.model_arch import DEEPSEEK_V41_ARCH
from atom.plugin.sglang.tbo import (
    SGLangPluginUBatchWrapper,
    prepare_sglang_tbo_forward_inputs,
)

logger = logging.getLogger("atom.plugin.sglang.models")

__all__ = [
    "EntryClass",
    "SGLangForwardBatchMetadata",
    "SGLangPluginRuntime",
    "bind_current_forward_batch",
    "get_current_forward_batch",
    "plugin_runtime_scope",
]


class _ComputeLogitsHeadAdapter(nn.Module):
    """Expose ATOM `compute_logits` through SGLang's lm_head call contract."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def set_lora(self, *args: Any, **kwargs: Any) -> None:
        return None

    def apply_lora(self, *args: Any, **kwargs: Any) -> None:
        return None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.model.compute_logits(hidden_states)
        return logits.reshape(logits.shape[0], -1)


class LocalLogitsHead:
    """An ATOM ``lm_head`` that SGLang's logits processor calls for the projection.

    SGLang multiplies a plain head's weight itself (``torch.matmul``), which never
    reaches AITER's tuned GEMM dispatch. It calls a head only when it looks
    LoRA-wrapped, hence ``set_lora`` / ``apply_lora``. The logits are this rank's vocab
    shard, as before, so SGLang still all-gathers them over TP. Every other attribute
    is the wrapped head's.
    """

    def __init__(self, lm_head: nn.Module) -> None:
        self._lm_head = lm_head

    def set_lora(self, *args: Any, **kwargs: Any) -> None:
        return None

    def apply_lora(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self._lm_head
        return head.local_logits(hidden_states.to(head.weight.dtype))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lm_head, name)


@functools.cache
def _aiter_projects_lm_head() -> bool:
    """SGLang has run with AITER's LM head kernels on 80-CU gfx942 (MI308X) only."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    return get_gfx_runtime() == "gfx942" and get_cu_num() == 80


def sglang_logits_head(
    lm_head: nn.Module, logits_processor: LogitsProcessor, forward_batch: ForwardBatch
) -> Any:
    """The head to pass to ``logits_processor`` for ATOM's ``lm_head``.

    ``LocalLogitsHead`` on 80-CU gfx942 while SGLang warms up and records the CUDA graph
    of a decode, verify or draft step. SGLang keeps its own ``hidden @ weight.T``

    - for an eager step, such as a prefill: ``tgemm``'s dispatch takes more host time
      than ``torch.matmul``;
    - on other GPUs, where SGLang has not run with AITER's kernels for the head;
    - for FP32 logits, an RL on-policy target and a head with a bias, which it leaves
      out.
    """
    if (
        not get_is_capture_mode()
        # Not is_extend(), which is also true for a verify. A breakable prefill graph
        # projects eagerly, and is in capture mode when it is replayed.
        or forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        or logits_processor.use_fp32_lm_head
        or logits_processor.use_fp32_lm_head_output
        or logits_processor.rl_on_policy_target is not None
        or lm_head.bias is not None
        or not _aiter_projects_lm_head()
    ):
        return lm_head
    return LocalLogitsHead(lm_head)


class _AtomCausalLMBaseForSglang(nn.Module):
    """Base ATOM model wrapper conforming to sglang's model interface.

    Delegates model creation and weight loading to ATOM's plugin system,
    while providing the forward signature and LogitsProcessorOutput return
    type that sglang expects.
    """

    # ATOM owns checkpoint quantization parsing, allocation and weight loading
    # for external models; SGLang must not construct its native quant_config.
    sglang_skip_quant_config = True

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        logger.info("Initializing ATOM backend for %s", self.__class__.__name__)

        self.pp_group = get_parallel().pp_group
        self.quant_config = quant_config
        self.config = config
        vocab_size = getattr(config, "vocab_size", None)
        if vocab_size is None and hasattr(config, "text_config"):
            vocab_size = getattr(config.text_config, "vocab_size", None)
        if vocab_size is None:
            raise AttributeError(f"{type(config).__name__} does not define vocab_size")
        if not hasattr(config, "vocab_size"):
            config.vocab_size = vocab_size
        self.vocab_size = vocab_size
        self.unpadded_vocab_size = vocab_size
        self.model_arch = getattr(config, "architectures", [""])[0]
        self.model_arch_spec = get_model_arch_spec(self.model_arch)
        # SGLang renames DeepSeek-V4.1 to V4: resolve it by model_type.
        resolved_arch, resolved_spec = resolve_model_arch_spec(config)
        if resolved_arch == DEEPSEEK_V41_ARCH:
            self.model_arch, self.model_arch_spec = resolved_arch, resolved_spec
        self.capture_aux_hidden_states = False
        # V4.1 + DSpark only (`install_v41_dspark_target_surface`).
        self._v41_dspark = None
        self.atom_tbo_wrapper: SGLangPluginUBatchWrapper | None = None
        self._tbo_fallback_reasons_logged: set[str] = set()

        with plugin_runtime_scope(framework="sglang"):
            from atom.config import get_current_atom_config
            from atom.plugin.sglang.prepare import prepare_model

            self.model = prepare_model(config=config)
            self.atom_config = getattr(self.model, "atom_config", None)
            if self.atom_config is None:
                self.atom_config = get_current_atom_config()
                self.model.atom_config = self.atom_config
        # SGLang's loader invokes some quantization post-load hooks after
        # returning from this constructor/load_weights scope. Keep the
        # process-local ATOM config available, matching native model_runner.
        from atom.config import set_current_atom_config

        set_current_atom_config(self.atom_config)
        if self.model is None:
            raise ValueError(
                f"ATOM failed to create model for architecture {self.model_arch}"
            )
        if hasattr(self.model, "start_layer"):
            self.start_layer = self.model.start_layer
        if hasattr(self.model, "end_layer"):
            self.end_layer = self.model.end_layer

        self.logits_head, self._logits_skip_all_gather = self._resolve_logits_head(
            self.model
        )
        self.logits_processor = LogitsProcessor(
            config,
            skip_all_gather=self._logits_skip_all_gather,
        )
        self.load_lm_head_from_target = getattr(
            self.model, "load_lm_head_from_target", False
        )
        self.hot_token_id = getattr(self.model, "hot_token_id", None)

        # Apply model-specific install-time adapters (attn dispatch, weight hooks, etc.).
        if self.model_arch_spec.install_adapters is not None:
            with plugin_runtime_scope(framework="sglang", atom_config=self.atom_config):
                self.model_arch_spec.install_adapters(self.model)

        if self.model_arch == DEEPSEEK_V41_ARCH:
            from atom.plugin.sglang.deepseek_v41_bridge import (
                is_v41_dspark_atom_config,
            )

            if is_v41_dspark_atom_config(self.atom_config):
                from atom.plugin.sglang.deepseek_v41_dspark import (
                    install_v41_dspark_target_surface,
                )

                install_v41_dspark_target_surface(self)

        if self.atom_config.enable_tbo:
            if self.model_arch in ("DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM"):
                self.atom_tbo_wrapper = SGLangPluginUBatchWrapper(self.model)
            else:
                logger.warning(
                    "ATOM SGLang TBO is not yet adapted for architecture %s; "
                    "using the normal SGLang forward path",
                    self.model_arch,
                )

    def _resolve_logits_head(self, model: nn.Module) -> tuple[Any, bool]:
        if self.model_arch == "LlamaForCausalLMEagle3" and hasattr(
            model, "compute_logits"
        ):
            head, handles_all_gather = _ComputeLogitsHeadAdapter(model), True
        elif hasattr(model, "lm_head"):
            head, handles_all_gather = model.lm_head, False
        elif hasattr(model, "compute_logits"):
            head, handles_all_gather = _ComputeLogitsHeadAdapter(model), True
        else:
            raise AttributeError(
                f"ATOM model {type(model).__name__} must define lm_head "
                "or compute_logits for SGLang logits processing"
            )
        # Under SGLang dp-attention, ATOM runtime interprets non-MoE modules
        # like lm_head with tp=1 semantics, so plugin logits must not perform
        # an extra TP all-gather after local lm_head matmul.
        skip_all_gather = bool(
            self.atom_config.enable_dp_attention or handles_all_gather
        )
        return head, skip_all_gather

    def _rebind_logits_head(self, model: nn.Module) -> None:
        self.logits_head, new_skip = self._resolve_logits_head(model)
        if new_skip != self._logits_skip_all_gather:
            self._logits_skip_all_gather = new_skip
            self.logits_processor = LogitsProcessor(
                self.config, skip_all_gather=new_skip
            )

    def _log_tbo_fallback_once(self, reason: str) -> None:
        if reason in self._tbo_fallback_reasons_logged:
            return
        self._tbo_fallback_reasons_logged.add(reason)
        logger.info("ATOM SGLang TBO fallback: %s", reason)

    def _try_forward_with_atom_tbo(
        self,
        *,
        runtime: SGLangPluginRuntime,
        metadata: SGLangForwardBatchMetadata,
        model_inputs: dict[str, Any],
        get_embedding: bool,
        pp_proxy_tensors: PPProxyTensors | None,
    ):
        """Run eligible SGLang children through ATOM's two-worker executor."""

        if self.atom_tbo_wrapper is None:
            return None
        if (
            get_embedding
            or pp_proxy_tensors is not None
            or model_inputs.get("intermediate_tensors") is not None
            or model_inputs.get("inputs_embeds") is not None
        ):
            self._log_tbo_fallback_once(
                "embedding, PP proxy, intermediate tensors, or precomputed input "
                "embeddings are not supported"
            )
            return None

        tbo_inputs = prepare_sglang_tbo_forward_inputs(
            runtime.forward_batch,
            enable_expert_parallel=self.atom_config.enable_expert_parallel,
        )
        if tbo_inputs is None:
            self._log_tbo_fallback_once(
                "local adapter or cross-rank collective gate is not ready"
            )
            return None

        from atom.utils.forward_context import get_forward_context

        forward_context = get_forward_context()
        forward_context.ubatch_slices = tbo_inputs.ubatch_slices
        forward_context.ub_max_tokens_across_dp = tbo_inputs.ub_max_tokens_across_dp
        return self.atom_tbo_wrapper.forward_with_sglang_children(
            child_forward_batches=tbo_inputs.child_forward_batches,
            save_kv_cache=metadata.save_kv_cache,
        )

    def _filter_model_forward_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Drop SGLang wrapper kwargs that the ATOM model forward does not accept."""
        try:
            params = inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError):
            return kwargs

        if any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            return kwargs

        return {key: value for key, value in kwargs.items() if key in params}

    def get_embed_and_head(self):
        if hasattr(self.model, "get_embed_and_head"):
            return self.model.get_embed_and_head()

        if self.model_arch == "DeepseekV4ForCausalLM":
            return self.model.model.embed.weight, self.model.model.head.weight

        embed_owner, head_owner = self._embed_and_head_owners()
        return embed_owner.embed_tokens.weight, head_owner.lm_head.weight

    def _embed_and_head_owners(self):
        if hasattr(self.model, "language_model"):
            language_model = self.model.language_model
            embed_owner = (
                language_model.model
                if hasattr(language_model, "model")
                and hasattr(language_model.model, "embed_tokens")
                else language_model
            )
            return embed_owner, language_model

        embed_owner = (
            self.model.model
            if hasattr(self.model, "model")
            and hasattr(self.model.model, "embed_tokens")
            else self.model
        )
        return embed_owner, self.model

    def set_embed_and_head(self, embed, head):
        if hasattr(self.model, "set_embed_and_head"):
            return self.model.set_embed_and_head(embed, head)
        if self.model_arch == "LlamaForCausalLMEagle3":
            logger.info(
                "Skip sharing target embed/lm_head for ATOM EAGLE3 draft; "
                "the draft checkpoint owns independent weights."
            )
            return None

        embed_owner, head_owner = self._embed_and_head_owners()
        del embed_owner.embed_tokens.weight
        del head_owner.lm_head.weight
        embed_owner.embed_tokens.weight = embed
        head_owner.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def set_embed(self, embed):
        if hasattr(self.model, "set_embed"):
            return self.model.set_embed(embed)
        if self.model_arch == "LlamaForCausalLMEagle3":
            logger.info(
                "Skip sharing target embedding for ATOM EAGLE3 draft; "
                "the draft checkpoint owns independent embedding."
            )
            return None

        embed_owner, _ = self._embed_and_head_owners()
        del embed_owner.embed_tokens.weight
        embed_owner.embed_tokens.weight = embed
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def set_eagle3_layers_to_capture(self, layer_ids: Iterable[int] | None = None):
        self.capture_aux_hidden_states = True
        if layer_ids is None:
            get_default_layers = getattr(
                self.model, "get_eagle3_aux_hidden_state_layers", None
            )
            if get_default_layers is None:
                raise AttributeError(
                    f"ATOM model {type(self.model).__name__} does not define "
                    "get_eagle3_aux_hidden_state_layers"
                )
            layer_ids = get_default_layers()

        layer_ids = tuple(int(layer_id) for layer_id in layer_ids)
        if hasattr(self.model, "set_eagle3_layers_to_capture"):
            return self.model.set_eagle3_layers_to_capture(layer_ids)
        if hasattr(self.model, "set_aux_hidden_state_layers"):
            return self.model.set_aux_hidden_state_layers(layer_ids)
        raise AttributeError(
            f"ATOM model {type(self.model).__name__} does not support "
            "EAGLE3 auxiliary hidden-state capture"
        )

    def _split_aux_hidden_states(self, output):
        if (
            isinstance(output, tuple)
            and len(output) == 2
            and (torch.is_tensor(output[0]) or hasattr(output[0], "tensors"))
        ):
            return output[0], output[1]
        return output, None

    def _trim_aux_hidden_states(self, runtime, aux_hidden_states):
        if aux_hidden_states is None:
            return None
        if torch.is_tensor(aux_hidden_states):
            return runtime.trim_output(aux_hidden_states)
        if isinstance(aux_hidden_states, list):
            return [
                runtime.trim_output(aux_hidden_state)
                for aux_hidden_state in aux_hidden_states
            ]
        return aux_hidden_states

    def _forward_eagle3_draft_model(self, input_ids, positions, forward_batch):
        spec_info = getattr(forward_batch, "spec_info", None)
        hidden_states = getattr(spec_info, "hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("EAGLE3 draft forward requires spec_info.hidden_states")
        if hidden_states.shape[-1] != self.model.config.hidden_size:
            hidden_states = self.model.combine_hidden_states(hidden_states)
        # SGLang stores the target token's position in EAGLE draft phases.
        # Native ATOM runs the draft token at the next position, including
        # the DRAFT_EXTEND_V2 fill-cache phase.
        effective_positions = positions + 1
        return self.model(
            input_ids=input_ids,
            positions=effective_positions,
            hidden_states=hidden_states,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        **model_kwargs: Any,
    ) -> LogitsProcessorOutput | PPProxyTensors:
        with plugin_runtime_scope(  # noqa: SIM117
            framework="sglang", atom_config=self.atom_config
        ):
            with SGLangPluginRuntime(
                atom_config=self.atom_config,
                forward_batch=forward_batch,
                positions=positions,
                input_ids=input_ids,
                input_embeds=input_embeds,
                set_forward_context=not self.model_arch_spec.wrapper_binds_gdn_context,
                save_kv_cache=model_kwargs.get("save_kv_cache"),
                expand_forward_inputs=self.model_arch_spec.expand_forward_inputs,
            ) as runtime:
                if self.model_arch_spec.bind_cache_views is not None:
                    self.model_arch_spec.bind_cache_views(self.model, runtime)

                metadata = SGLangForwardBatchMetadata.build(
                    runtime.forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    save_kv_cache=model_kwargs.get("save_kv_cache"),
                )
                model_inputs = {
                    "input_ids": runtime.input_ids,
                    "positions": runtime.positions,
                    "intermediate_tensors": SGLangForwardBatchMetadata.to_intermediate_tensors(
                        pp_proxy_tensors, metadata
                    ),
                    "inputs_embeds": runtime.input_embeds,
                }

                v41_dspark_aux = None
                with SGLangForwardBatchMetadata.bind(metadata):
                    if self.model_arch == "LlamaForCausalLMEagle3":
                        hidden_states = self._forward_eagle3_draft_model(
                            runtime.input_ids,
                            runtime.positions,
                            runtime.forward_batch,
                        )
                    elif self.model_arch_spec.wrapper_binds_gdn_context:
                        from atom.plugin.sglang.attention_backend.attention_gdn import (
                            SGLangGDNForwardContext,
                        )

                        with SGLangGDNForwardContext.bind(metadata):
                            hidden_states = self.model(
                                **self._filter_model_forward_kwargs(model_inputs)
                            )
                    elif self.model_arch_spec.uses_context_only_forward:
                        tbo_output = None
                        if self.atom_config.enable_tbo:
                            tbo_output = self._try_forward_with_atom_tbo(
                                runtime=runtime,
                                metadata=metadata,
                                model_inputs=model_inputs,
                                get_embedding=get_embedding,
                                pp_proxy_tensors=pp_proxy_tensors,
                            )
                        if self._v41_dspark is not None:
                            self._v41_dspark.begin_forward()
                        if tbo_output is None:
                            hidden_states = self.model(
                                **self._filter_model_forward_kwargs(model_inputs)
                            )
                        else:
                            hidden_states = tbo_output
                        if self._v41_dspark is not None:
                            # Inside this forward's ATOM context: the draft's
                            # context KV is written under the step that ran.
                            v41_dspark_aux = self._v41_dspark.finish_forward(
                                hidden_states,
                                runtime.positions,
                                runtime.forward_batch,
                            )
                    else:
                        model_call_kwargs = dict(
                            model_inputs,
                            forward_batch=runtime.forward_batch,
                            get_embedding=get_embedding,
                            pp_proxy_tensors=pp_proxy_tensors,
                        )
                        model_call_kwargs.update(model_kwargs)
                        hidden_states = self.model(
                            **self._filter_model_forward_kwargs(model_call_kwargs)
                        )

                hidden_states, aux_hidden_states = self._split_aux_hidden_states(
                    hidden_states
                )
                if self._v41_dspark is not None:
                    aux_hidden_states = v41_dspark_aux
                hidden_states = runtime.trim_output(hidden_states)
                aux_hidden_states = self._trim_aux_hidden_states(
                    runtime, aux_hidden_states
                )
                logits_input_ids = input_ids
                mode = getattr(forward_batch, "forward_mode", None)
                spec_info = getattr(forward_batch, "spec_info", None)
                draft_token_num = int(getattr(spec_info, "draft_token_num", 0) or 0)
                target_verify_rows = int(forward_batch.batch_size) * draft_token_num
                if (
                    mode is not None
                    and bool(getattr(mode, "is_target_verify", lambda: False)())
                    and target_verify_rows > 0
                    and torch.is_tensor(hidden_states)
                    and hidden_states.shape[0] != target_verify_rows
                ):
                    if int(hidden_states.shape[0]) < target_verify_rows:
                        raise RuntimeError(
                            "Target-verify hidden_states shorter than expected: "
                            f"hidden_states={tuple(hidden_states.shape)}, "
                            f"expected_rows={target_verify_rows}"
                        )
                    hidden_states = hidden_states[:target_verify_rows]
                    if torch.is_tensor(logits_input_ids):
                        logits_input_ids = logits_input_ids[:target_verify_rows]

                if self.pp_group.is_last_rank:
                    if self.model_arch == "DeepseekV4ForCausalLM":
                        return self.logits_processor(
                            logits_input_ids,
                            hidden_states,
                            self.logits_head,
                            forward_batch,
                            aux_hidden_states=aux_hidden_states,
                            hidden_states_before_norm=hidden_states,
                        )
                    return self.logits_processor(
                        logits_input_ids,
                        hidden_states,
                        self.logits_head,
                        forward_batch,
                        aux_hidden_states=aux_hidden_states,
                    )
                return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        # The passed `weights` iterable from sglang is ignored because ATOM
        # uses its own weight loading pipeline (handling AITER-specific quant
        # formats, kv_b_proj splitting, etc.) that is incompatible with
        # sglang's default weight iterator.
        if self.model_arch == "LlamaForCausalLMEagle3":
            from atom.model_loader.loader import load_model

            draft_path = None
            try:
                from atom.plugin.config import get_sglang_server_args

                server_args = get_sglang_server_args()
                draft_path = getattr(server_args, "speculative_draft_model_path", None)
            except Exception:
                logger.exception("Failed to resolve SGLang EAGLE3 draft model path")
            draft_path = draft_path or getattr(self.config, "_name_or_path", None)
            draft_path = draft_path or getattr(self.config, "name_or_path", None)
            if not draft_path:
                raise RuntimeError("Cannot resolve EAGLE3 draft model path")
            logger.info("Loading ATOM EAGLE3 draft weights from %s", draft_path)
            self.atom_config.model = draft_path
            self.atom_config.hf_config = self.config
            with plugin_runtime_scope(framework="sglang", atom_config=self.atom_config):
                result = load_model(
                    model=self.model,
                    model_name_or_path=draft_path,
                    hf_config=self.config,
                    load_dummy=self.atom_config.load_dummy,
                    prefix="",
                    is_plugin_mode=True,
                )
            # This draft uses the target vocabulary directly; do not apply
            # SGLang's optional hot-token remapping table.
            self.hot_token_id = None
            self.model.hot_token_id = None
            return result

        from atom import extensions
        from atom.plugin.prepare import load_and_install_model_in_plugin_mode

        orig_model = self.model
        with plugin_runtime_scope(framework="sglang", atom_config=self.atom_config):
            loaded, installed = load_and_install_model_in_plugin_mode(
                orig_model, self.atom_config, prefix="model."
            )
            if extensions.loaded_extensions():
                if installed is not orig_model:
                    self.model = installed
                    if hasattr(installed, "start_layer"):
                        self.start_layer = installed.start_layer
                    if hasattr(installed, "end_layer"):
                        self.end_layer = installed.end_layer
                    if self.atom_tbo_wrapper is not None:
                        self.atom_tbo_wrapper = SGLangPluginUBatchWrapper(installed)
                self._rebind_logits_head(self.model)
        return loaded


EntryClass = []
for _name in MODEL_ARCH_SPECS:
    _cls = type(_name, (_AtomCausalLMBaseForSglang,), {})
    globals()[_name] = _cls
    EntryClass.append(_cls)
