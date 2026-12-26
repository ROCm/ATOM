# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang EntryClass for Qwen3.8-Flash-Next / Qwen4Exp.

Native compute: atom.models.qwen4_exp (PR #2048).
Metadata: ForwardBatch → QSA + PLE bridge. GDN uses the existing SGLang GDN
context (#2067 path). Vision uses Native ``get_vision_embeddings`` on prefill,
same as ATOM ``model_runner``. Do not hang this architecture on Qwen3_5*
EntryClass.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig as SGLangQuantizationConfig,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_parallel
from torch import nn

from atom.model_loader.loader import WeightsMapper
from atom.model_ops.qwen4_exp.sp_sdma import get_sdma_collectives
from atom.plugin.sglang.attention_backend.attention_gdn import SGLangGDNForwardContext
from atom.plugin.sglang.models.base_model_wrapper import (
    LogitsHeadAdapter,
    sglang_calls_adapters,
)
from atom.plugin.sglang.qwen4_exp_bridge import (
    qwen4_exp_metadata_from_forward_batch,
)
from atom.plugin.sglang.runtime import (
    SGLangForwardBatchMetadata,
    SGLangPluginRuntime,
    plugin_runtime_scope,
)
from atom.utils import envs

try:
    from atom.models.qwen4_exp import (
        Qwen4ExpForConditionalGeneration as _NativeQwen4Exp,
    )
except ImportError as exc:  # pragma: no cover - until Native #2048 is on the tree
    _NativeQwen4Exp = None
    _NATIVE_IMPORT_ERROR = exc
else:
    _NATIVE_IMPORT_ERROR = None


def _require_native() -> type[nn.Module]:
    if _NativeQwen4Exp is None:
        raise ImportError(
            "Qwen4Exp SGLang plugin needs Native "
            "atom.models.qwen4_exp from ATOM PR #2048 "
            f"(import failed: {_NATIVE_IMPORT_ERROR})"
        ) from _NATIVE_IMPORT_ERROR
    return _NativeQwen4Exp


_QWEN4_EXP_HF_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        "model.visual.": "visual.",
        "lm_head.": "lm_head.",
    },
)


def hide_fused_shared_expert_suffix(experts: Any, install: Any) -> None:
    """Show the stacked loader only the contiguous routed EP range.

    ``#2418`` appends fused shared-expert slot ids after the ``-1`` holes in
    ``expert_map``. Native ``install_stacked_expert_loaders`` rejects that
    gap. The stacked checkpoint has only routed rows, and the closures it
    installs capture the slice, so the full map can be restored for fused
    forward immediately after.
    """

    expert_map = getattr(experts, "expert_map", None)
    num_routed = int(
        getattr(getattr(experts, "expert_layout", None), "num_routed", 0) or 0
    )
    if (
        not torch.is_tensor(expert_map)
        or num_routed <= 0
        or int(expert_map.shape[0]) <= num_routed
    ):
        install(experts)
        return
    saved = expert_map
    experts.expert_map = expert_map[:num_routed]
    try:
        install(experts)
    finally:
        experts.expert_map = saved


def install_routed_stacked_expert_loader() -> None:
    import atom.models.qwen4_exp as native

    current = native.install_stacked_expert_loaders
    if getattr(current, "_atom_hides_fused_shared_suffix", False):
        return

    def install(experts: Any) -> None:
        hide_fused_shared_expert_suffix(experts, current)

    install._atom_hides_fused_shared_suffix = True
    native.install_stacked_expert_loaders = install


def apply_prepare_qwen4_exp_adaptations(atom_config: Any, model_arch: str) -> None:
    del model_arch
    install_routed_stacked_expert_loader()
    native = _require_native()
    quant_config = getattr(atom_config, "quant_config", None)
    if quant_config is None:
        return

    hf = getattr(atom_config.hf_config, "text_config", None) or atom_config.hf_config
    ngram_parts = int(getattr(hf, "split_ngram_parts", 128) or 128)
    # Native GDN must see the four checkpoint shards before packing. Folding
    # them onto ``in_proj_qkvzba`` here rewrites PTPC exclude ``in_proj_b/a``
    # onto the same name as quantized ``in_proj_qkv/z``, so the layer builds
    # unquantized ``qkvzba`` and drops ``weight_scale`` (72 tensors / 36 GDN).
    from atom.models.qwen4_exp import qwen4_exp_packed_modules_mapping

    packed = qwen4_exp_packed_modules_mapping(
        dict(getattr(native, "packed_modules_mapping", {})), ngram_parts
    )
    quant_config.remap_layer_name(
        atom_config.hf_config,
        packed_modules_mapping=packed,
        weights_mapper=_QWEN4_EXP_HF_MAPPER,
        quant_exclude_name_mapping=dict(
            getattr(native, "quant_exclude_name_mapping", {})
        ),
    )


def _sequence_positions(positions: torch.Tensor) -> torch.Tensor:
    """1-D sequence index. QSA grouping must not see 3-row mRoPE."""
    if positions.ndim == 2 and positions.shape[0] in (1, 3):
        return positions[0]
    return positions.reshape(-1)


def flatten_qwen4_exp_hc(hidden: torch.Tensor) -> torch.Tensor:
    """``[N, hc, H]`` → ``[N, hc*H]`` for SGLang EAGLE hidden storage."""
    if hidden.ndim == 3:
        return hidden.flatten(1)
    return hidden


def reshape_qwen4_exp_hc(
    hidden: torch.Tensor, *, hidden_size: int, hc_count: int
) -> torch.Tensor:
    """Restore the exact Native HC bundle from SGLang's hidden storage."""
    if hidden.ndim == 3 and tuple(hidden.shape[1:]) == (hc_count, hidden_size):
        return hidden
    if hidden.ndim == 2 and hidden.shape[1] == hc_count * hidden_size:
        return hidden.view(hidden.shape[0], hc_count, hidden_size)
    raise ValueError(
        f"Flash MTP hidden_states must have shape [N, {hc_count * hidden_size}] "
        f"or [N, {hc_count}, {hidden_size}], got {tuple(hidden.shape)}"
    )


def _lm_positions_for_runtime(runtime: SGLangPluginRuntime) -> torch.Tensor:
    """Native QSA RoPE wants 3-row mRoPE when SGLang computed it."""
    positions = runtime.positions
    if getattr(runtime, "_is_dummy_run", False):
        return positions
    mrope = getattr(runtime.forward_batch, "mrope_positions", None)
    if not torch.is_tensor(mrope) or mrope.ndim != 2 or int(mrope.shape[0]) != 3:
        return positions
    n = int(positions.shape[-1] if positions.ndim == 2 else positions.shape[0])
    if int(mrope.shape[-1]) < n:
        return positions
    return mrope[:, :n]


def _skip_visual_prefixes(prefixes: list[str], has_visual: bool) -> list[str]:
    """Skip ``visual.*`` after the plugin mapper when Native built no tower."""
    out = list(prefixes)
    if not has_visual:
        for skip in ("model.visual.", "visual."):
            if skip not in out:
                out.append(skip)
    return out


def _cat_mm_field(items: list[Any], names: tuple[str, ...]) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for item in items:
        value = None
        for name in names:
            value = getattr(item, name, None)
            if value is not None:
                break
        if value is None:
            continue
        tensors.append(value if torch.is_tensor(value) else torch.as_tensor(value))
    if not tensors:
        raise ValueError(f"Qwen4Exp multimodal items are missing {names[0]}")
    return torch.cat(tensors, dim=0)


def _should_embed_mm(forward_batch: ForwardBatch) -> bool:
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is not None:
        if callable(getattr(mode, "is_decode", None)) and mode.is_decode():
            return False
        is_verify = getattr(mode, "is_target_verify", None)
        if callable(is_verify) and is_verify():
            return False
    contains = getattr(forward_batch, "contains_mm_inputs", None)
    if callable(contains):
        return bool(contains())
    mm_inputs = getattr(forward_batch, "mm_inputs", None)
    return bool(mm_inputs) and any(item is not None for item in mm_inputs)


class _LocalLogitsHead(LogitsHeadAdapter):
    """ATOM's ``lm_head``, which SGLang calls for ``ParallelLMHead.local_logits``.

    SGLang's own ``torch.matmul`` never reaches AITER's tuned GEMM dispatch. The logits
    are this rank's vocab shard, as before, so SGLang still all-gathers them over TP.
    Every other attribute is the wrapped head's.
    """

    def __init__(self, lm_head: nn.Module) -> None:
        self._lm_head = lm_head

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        head = self._lm_head
        return head.local_logits(hidden_states.to(head.weight.dtype))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lm_head, name)


def qwen4_exp_logits_head(
    lm_head: nn.Module, logits_processor: LogitsProcessor, forward_batch: ForwardBatch
) -> Any:
    """The head to pass to ``logits_processor`` for the target's or the draft's.

    ``_LocalLogitsHead`` on 80-CU gfx942 (MI308X) while SGLang warms up and records the
    CUDA graph of a decode, verify or draft step. SGLang keeps its own
    ``hidden @ weight.T``

    - for an eager step, such as a prefill: ``tgemm``'s dispatch takes more host time
      than ``torch.matmul``;
    - on other GPUs: only MI308X has been measured;
    - for FP32 logits, an RL on-policy target and a head with a bias, which it leaves
      out;
    - if its source no longer has the rule that calls an adapter.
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
        or get_gfx_runtime() != "gfx942"
        or get_cu_num() != 80
        or not sglang_calls_adapters(type(logits_processor))
    ):
        return lm_head
    return _LocalLogitsHead(lm_head)


class Qwen4ExpForConditionalGeneration(nn.Module):
    """SGLang-facing name matches checkpoint `architectures`."""

    sglang_skip_quant_config = True
    # The loader reads checkpoint-name rewrites off this wrapper
    # (`atom/model_loader/loading_core.py` -> `getattr(model, "weights_mapping")`),
    # not off the wrapped `atom_lm`. Without it the stacked BF16 expert tensors
    # (`experts.gate_up_proj` / `experts.down_proj`) are never renamed onto
    # `w13_weight` / `w2_weight`, so `get_parameter` misses and every routed
    # expert is silently dropped -- the service still comes up healthy and then
    # emits garbage. Released FP8 checkpoints are unaffected: they name each
    # expert individually and go through `get_expert_mapping()` instead.
    weights_mapping = getattr(_NativeQwen4Exp, "weights_mapping", {})
    packed_modules_mapping = getattr(_NativeQwen4Exp, "packed_modules_mapping", {})
    hf_to_sglang_mapper = _QWEN4_EXP_HF_MAPPER

    def __init__(
        self,
        config: Any,
        quant_config: SGLangQuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        del prefix
        super().__init__()
        from atom.plugin.sglang.prepare import prepare_model

        native_cls = _require_native()
        atom_lm = prepare_model(config=config)
        if atom_lm is None:
            raise ValueError("ATOM failed to build Qwen4Exp")
        if not isinstance(atom_lm, native_cls):
            logger_name = type(atom_lm).__name__
            raise TypeError(
                "Qwen4Exp plugin expected Native Qwen4ExpForConditionalGeneration, "
                f"got {logger_name}. Do not route Qwen4Exp through Qwen3_5*."
            )

        self.pp_group = get_parallel().pp_group
        self.config = atom_lm.config
        self.atom_config = atom_lm.atom_config
        self.quant_config = quant_config or atom_lm.atom_config.quant_config
        self._mirror_atom_lm(atom_lm)
        # Opt-in: the sequence-parallel reduce-scatter / all-gathers over SDMA.
        # Set up here, before SGLang sizes the KV cache (collective over TP).
        if (
            envs.ATOM_QWEN4_EXP_SP_SDMA
            and get_tensor_model_parallel_world_size() > 1
            and self.model.sp_start_layer < self.model.end_layer
        ):
            self.model.sp_sdma = get_sdma_collectives(
                self.atom_config.max_num_batched_tokens,
                self.model.config.hidden_size,
                self.atom_config.torch_dtype,
                get_tp_group().cpu_group,
            )
        self.make_empty_intermediate_tensors = atom_lm.make_empty_intermediate_tensors
        self.skip_weight_prefixes = _skip_visual_prefixes(
            list(getattr(atom_lm, "skip_weight_prefixes", ["mtp."])),
            self.visual is not None,
        )
        # Loader reads this flag on the SGLang wrapper, not Native atom_lm.
        # Flash keeps shared_expert as a standalone module: routed experts
        # arrive as one stacked tensor with no extra slot to fuse into.
        # Without this, plugin load defaults to False and rewrites
        # shared_expert.* onto experts.{n_routed_experts}.* — a missing param.
        self.disable_fused_shared_loading = bool(
            getattr(atom_lm, "disable_fused_shared_loading", True)
        )
        self.logits_processor = LogitsProcessor(
            self.config,
            skip_all_gather=bool(self.atom_config.enable_dp_attention),
        )
        self.__dict__["_atom_lm"] = atom_lm
        # Native __init__ merges GDN in_proj packing and n-gram shards onto the
        # instance mapping. The class-level dict only has QSA qkv / MoE gate_up,
        # so copying native_cls here leaves in_proj_qkvzba and PLE ngram at init.
        self.packed_modules_mapping = dict(
            getattr(
                atom_lm, "packed_modules_mapping", native_cls.packed_modules_mapping
            )
        )

    def get_input_embeddings(self, input_ids: torch.Tensor | None = None):
        if input_ids is None:
            return self.model.embed_tokens
        return self.model.get_input_embeddings(input_ids)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self._atom_lm.get_expert_mapping()

    def pad_input_ids(self, input_ids: list[int], mm_inputs: Any) -> list[int]:
        from sglang.srt.managers.mm_utils import (
            MultiModalityDataPaddingPatternMultimodalTokens,
        )

        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        return pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: list[Any]) -> torch.Tensor:
        return self._vision_feature(items, ("image_grid_thw", "grid_thw"))

    def get_video_feature(self, items: list[Any]) -> torch.Tensor:
        return self._vision_feature(
            items, ("video_grid_thw", "image_grid_thw", "grid_thw")
        )

    def _vision_feature(
        self, items: list[Any], grid_names: tuple[str, ...]
    ) -> torch.Tensor:
        if self.visual is None:
            raise RuntimeError("this engine was built without a vision tower")
        pixel_values = _cat_mm_field(items, ("feature", "pixel_values")).to(
            device=self.visual.device, dtype=self.visual.dtype
        )
        grid_thw = _cat_mm_field(items, grid_names).to(device=self.visual.device)
        return self._atom_lm.get_vision_embeddings(pixel_values, grid_thw)

    def _embed_qwen4_exp_mm(
        self,
        input_ids: torch.Tensor | None,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor | None:
        """Scatter Native vision embeddings onto SGLang pad_values.

        Do not call ``general_mm_embed_routine(language_model=self)``: that
        would recurse into this forward. Native ``merge_multimodal_embeddings``
        looks for image/video token ids, which ``pad_input_ids`` already
        replaced with per-image pad hashes.
        """
        if input_ids is None or not _should_embed_mm(forward_batch):
            return None
        from sglang.srt.managers.mm_utils import embed_mm_inputs

        mm_inputs = getattr(forward_batch, "mm_inputs", None) or []
        mm_inputs_list = [mm for mm in mm_inputs if mm is not None]
        if not mm_inputs_list:
            return None
        prefix_lens = list(getattr(forward_batch, "extend_prefix_lens_cpu", None) or [])
        seq_lens = list(getattr(forward_batch, "extend_seq_lens_cpu", None) or [])
        extend_prefix_lens = [
            prefix_lens[i]
            for i, mm in enumerate(mm_inputs)
            if mm is not None and i < len(prefix_lens)
        ]
        extend_seq_lens = [
            seq_lens[i]
            for i, mm in enumerate(mm_inputs)
            if mm is not None and i < len(seq_lens)
        ]
        embeds, _other = embed_mm_inputs(
            mm_inputs_list=mm_inputs_list,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
            input_ids=input_ids,
            input_embedding=self.model.embed_tokens,
            multimodal_model=self,
        )
        return embeds

    def _mirror_atom_lm(self, atom_lm: nn.Module) -> None:
        # Register Native submodules (including vision so ``visual.*``
        # parameters exist after ``model.visual.`` → ``visual.`` remapping).
        self.model = atom_lm.model
        self.lm_head = atom_lm.lm_head
        self.visual = getattr(atom_lm, "visual", None)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        del weights
        from atom import extensions
        from atom.plugin.prepare import load_and_install_model_in_plugin_mode

        orig_lm = self._atom_lm
        loaded, _ = load_and_install_model_in_plugin_mode(
            self,
            self.atom_config,
            install_target=orig_lm,
            allow_replace=False,
            install_context=lambda: plugin_runtime_scope(
                framework="sglang", atom_config=self.atom_config
            ),
            prefix="",
            weights_mapper=self.hf_to_sglang_mapper,
        )
        if extensions.loaded_extensions():
            self._mirror_atom_lm(orig_lm)
        return loaded

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        **kwargs: Any,
    ) -> LogitsProcessorOutput | PPProxyTensors | torch.Tensor:
        del kwargs
        seq_positions = _sequence_positions(positions)
        with (
            plugin_runtime_scope(framework="sglang", atom_config=self.atom_config),
            SGLangPluginRuntime(
                atom_config=self.atom_config,
                forward_batch=forward_batch,
                positions=seq_positions,
                input_ids=input_ids,
                input_embeds=input_embeds,
                set_forward_context=True,
            ) as runtime,
        ):
            metadata = SGLangForwardBatchMetadata.build(
                runtime.forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            with SGLangGDNForwardContext.bind(metadata):
                from atom.utils.forward_context import get_forward_context

                ctx = get_forward_context()
                gdn_md = getattr(ctx.attn_metadata, "gdn_metadata", None)
                qwen4 = qwen4_exp_metadata_from_forward_batch(
                    self.atom_config,
                    runtime.forward_batch,
                    runtime.positions,
                    model=self._atom_lm,
                    gdn_metadata=gdn_md,
                )
                if ctx.attn_metadata is not None:
                    ctx.attn_metadata.qsa_metadata = qwen4.qsa_metadata
                    ctx.attn_metadata.ple_metadata = qwen4.ple_metadata
                mm_embeds = runtime.input_embeds
                if mm_embeds is None and not getattr(runtime, "_is_dummy_run", False):
                    mm_embeds = self._embed_qwen4_exp_mm(
                        runtime.input_ids, runtime.forward_batch
                    )
                hidden = self._atom_lm(
                    runtime.input_ids,
                    _lm_positions_for_runtime(runtime),
                    None,
                    mm_embeds,
                )
            hidden = runtime.trim_output(hidden)

        if not self.pp_group.is_last_rank:
            return hidden
        lm_head = qwen4_exp_logits_head(
            self.lm_head, self.logits_processor, forward_batch
        )
        # Speculative target exports flattened HC into EAGLE via
        # hidden_states_before_norm. Logits still mix first (same as Native
        # compute_logits).
        if torch.is_tensor(hidden) and hidden.ndim == 3:
            flat = flatten_qwen4_exp_hc(hidden)
            mixed, _ = self.model.hyper_connection_mixer.mix(flat)
            return self.logits_processor(
                input_ids,
                mixed,
                lm_head,
                forward_batch,
                hidden_states_before_norm=flat,
            )
        return self.logits_processor(input_ids, hidden, lm_head, forward_batch)


# SGLang discovers this module's EntryClass. Checkpoint architectures field
# is Qwen4ExpForConditionalGeneration — not Qwen3_5*.
EntryClass = [Qwen4ExpForConditionalGeneration]
