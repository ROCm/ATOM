import functools
import importlib
import json
import logging
import os
from collections.abc import Iterable

import torch
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tp_group,
)
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import (
    get_forward_context as get_vllm_forward_context,
)
from vllm.forward_context import (
    is_forward_context_available,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
)
from vllm.model_executor.models.interfaces_base import (
    VllmModel,
    VllmModelForTextGeneration,
)
from vllm.sequence import IntermediateTensors

import atom  # noqa: F401
from atom.model_ops.embed_head import empty_token_ids
from atom.plugin.config import (
    _generate_atom_config_from_vllm_config,
    generate_atom_config_for_plugin_mode,
)
from atom.plugin.prepare import _set_framework_backbone

logger = logging.getLogger("atom")


class _ATOMLMHeadQuantMethod:
    """vLLM logits-processor adapter for ATOM's shared ParallelLMHead."""

    @staticmethod
    def apply(layer, hidden_states: torch.Tensor, bias=None) -> torch.Tensor:
        if bias is not None:
            raise ValueError("ATOM ParallelLMHead owns its bias internally")
        local_logits = getattr(layer, "local_logits", None)
        if callable(local_logits):
            return local_logits(hidden_states)
        if int(getattr(layer, "tp_size", 1)) != 1:
            raise RuntimeError(
                "ATOM DFlash2 requires ParallelLMHead.local_logits for TP > 1"
            )
        return layer(hidden_states)

    @staticmethod
    def process_weights_after_loading(layer) -> None:
        return None


class _ATOMLMHeadShardIndices:
    def __init__(self, lm_head) -> None:
        self.org_vocab_start_index = int(lm_head.vocab_start_idx)
        owned_vocab = int(lm_head.vocab_end_idx) - self.org_vocab_start_index
        self.num_org_vocab_padding = max(
            0,
            int(lm_head.num_embeddings_per_partition) - owned_vocab,
        )


# vLLM 0.29 resolves the MTP draft of DSA-family targets (``deepseek_v32``,
# ``glm_moe_dsa``, i.e. DeepSeek-V3.2 and GLM-5.x) to "DeepseekV32MTPModel";
# 0.28 called the very same draft block "DeepSeekMTPModel". Both names map onto
# ATOM's ``atom.models.deepseek_mtp:DeepSeekMTP``.
_DEEPSEEK_MTP_ARCHES: set[str] = {
    "DeepSeekMTPModel",
    "DeepseekV32MTPModel",
    # GLM-5.3-Flash's draft subclasses ATOM's DeepSeekMTP and keeps its
    # forward contract (spec_step_idx in, (sample, recycle) hidden out).
    "Glm5NextMTPModel",
}
_MTP_MASK_INPUT_ARCH: set[str] = {
    "DeepSeekMTPModel",
    "DeepseekV32MTPModel",
    "Glm4MoeMTPModel",
    "Glm5NextMTPModel",
}
_MTP_DRAFT_MODEL_ARCHES: set[str] = {
    "DeepSeekMTPModel",
    "DeepseekV32MTPModel",
    "DeepSeekV4MTPModel",
    "DeepseekV4MTPModel",
    "Qwen3NextMTP",
    "Glm4MoeMTPModel",
    "Glm5NextMTPModel",
}
_EAGLE3_DRAFT_ARCH_TO_ATOM_ARCH: dict[str, str] = {
    # vLLM/HF draft arch name: ATOM server-mode draft class
    "Eagle3LlamaForCausalLM": "Eagle3LlamaModel",
    "LlamaForCausalLMEagle3": "Eagle3LlamaModel",
    "Eagle3DeepseekV2ForCausalLM": "Eagle3DeepseekMLAModel",
    "Eagle3DeepseekV3ForCausalLM": "Eagle3DeepseekMLAModel",
}
_EAGLE3_ATOM_DRAFT_ARCHS: set[str] = {
    "Eagle3LlamaModel",
    "Eagle3DeepseekMLAModel",
}
# DeepSeek-V4 is a native ATOM model whose forward reads ATOM's own forward
# context (not vLLM's). It needs the V4 proxy-cache bridge wired in the plugin
# wrapper (register at init, bind + enter context per forward); see `forward`.
_DEEPSEEK_V4_ARCH = "DeepseekV4ForCausalLM"
_DEEPSEEK_V4_ARCHES: set[str] = {
    _DEEPSEEK_V4_ARCH,
    "DeepSeekV4MTPModel",
    "DeepseekV4MTPModel",
}
_DEEPSEEK_V4_MTP_ARCHES: set[str] = _DEEPSEEK_V4_ARCHES - {_DEEPSEEK_V4_ARCH}
# DeepSeek-V4.1 (CSA2) is likewise native ATOM, but its pool holds a per-request
# STATE region alongside the paged history and it binds no per-layer cache --
# so it gets its own bridge (`deepseek_v41_bridge`) rather than sharing V4's.
# Text-only: vision and MTP are refused in
# `atom.models.deepseek_v41.config.validate_runtime_config`. DSpark drafting is
# supported on this path -- vLLM drives it -- and every other speculative
# method is refused by `_refuse_unsupported_v41_speculation`.
_DEEPSEEK_V41_ARCH = "DeepseekV41ForCausalLM"
_DEEPSEEK_V41_ARCHES: set[str] = {_DEEPSEEK_V41_ARCH}


def _probe_v4_routed_expert_dtype(model_path) -> str | None:
    """Return ``"fp4"`` / ``"fp8"`` / ``None`` for a DeepSeek-V4 checkpoint's
    routed-expert weights, read from the actual on-disk tensor dtype.

    V4 stores routed experts (``ffn.experts.*.w{1,2,3}``) as either FP4 e2m1
    (packed two-per-byte into (u)int8 + per_1x32 UE8M0 scale) or FP8 e4m3
    (per-block 128x128). The checkpoint's global ``quantization_config`` only
    describes the FP8 *projection* scheme, so the routed-expert dtype can only
    be known by reading the weight tensor itself.
    """
    if not model_path or not os.path.isdir(model_path):
        return None
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        return None
    try:
        with open(idx_path) as f:
            wmap = json.load(f).get("weight_map", {})
        probe = next(
            (k for k in wmap if ".ffn.experts." in k and k.endswith(".w1.weight")),
            None,
        )
        if probe is None:
            return None
        from safetensors import safe_open

        with safe_open(os.path.join(model_path, wmap[probe]), framework="pt") as h:
            dt = str(h.get_slice(probe).get_dtype()).upper()
    except Exception:
        return None
    if dt in ("I8", "U8", "UINT8", "INT8"):
        return "fp4"  # FP4 e2m1 packed two values per byte
    if dt in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"):
        return "fp8"
    return None


def _maybe_set_v4_expert_dtype(atom_config, vllm_config) -> None:
    """Pin DeepSeek-V4 ``hf_config.expert_dtype`` from the on-disk routed-expert
    dtype so ``make_v4_quant_config`` selects the correct (FP4 vs FP8) spec.

    Checkpoints like DeepSeek-V4-Flash ship FP4 routed experts + FP8
    projections, but their global ``quantization_config`` only declares the FP8
    scheme. The model's parser-based auto-detection therefore mis-classifies the
    routed experts as FP8-block and dequantizes the FP4 expert weights wrongly,
    producing garbage output. ``expert_dtype`` is the model's documented
    override hook; we set it from the real on-disk dtype.
    """
    hf_config = getattr(atom_config, "hf_config", None)
    if hf_config is None or getattr(hf_config, "expert_dtype", None):
        return  # explicit config / prior setting wins
    model_path = getattr(getattr(vllm_config, "model_config", None), "model", None)
    dtype = _probe_v4_routed_expert_dtype(model_path)
    if dtype:
        hf_config.expert_dtype = dtype
        logger.info(
            "DeepSeek-V4: pinned expert_dtype=%s from on-disk routed-expert "
            "weights (%s)",
            dtype,
            model_path,
        )


_ATOM_MODEL_CLASSES: dict[str, str] = {
    "LlamaForCausalLM": "atom.models.llama:LlamaForCausalLM",
    "Qwen3ForCausalLM": "atom.models.qwen3:Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM": "atom.models.qwen3_moe:Qwen3MoeForCausalLM",
    "GptOssForCausalLM": "atom.models.gpt_oss:GptOssForCausalLM",
    "DeepseekV3ForCausalLM": "atom.models.deepseek_v2:DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM": "atom.models.deepseek_v2:DeepseekV3ForCausalLM",
    "Glm4MoeForCausalLM": "atom.models.glm4_moe:Glm4MoeForCausalLM",
    "GlmMoeDsaForCausalLM": "atom.models.deepseek_v2:GlmMoeDsaForCausalLM",
    "DeepSeekMTPModel": "atom.models.deepseek_mtp:DeepSeekMTP",
    "DeepseekV32MTPModel": "atom.models.deepseek_mtp:DeepSeekMTP",
    "DeepSeekV4MTPModel": "atom.plugin.vllm.models.deepseek_v4_mtp:DeepseekV4MTP",
    "Glm4MoeMTPModel": "atom.models.glm4_moe_mtp:Glm4MoeMTP",
    "Glm5NextMTPModel": "atom.plugin.vllm.models.glm5_next:Glm5NextMTPVllm",
    "Qwen3NextForCausalLM": "atom.plugin.vllm.models.qwen3_next:Qwen3NextForCausalLM",
    "Qwen3NextMTP": "atom.models.qwen3_next_mtp:Qwen3NextMTP",
    "Qwen3_5MoeForConditionalGeneration": "atom.plugin.vllm.models.qwen3_5:Qwen3_5MoeForConditionalGeneration_",
    "Qwen3_5ForConditionalGeneration": "atom.plugin.vllm.models.qwen3_5:Qwen3_5ForConditionalGeneration_",
    "KimiK25ForConditionalGeneration": "atom.plugin.vllm.models.kimi_k25:KimiK25ForConditionalGeneration_",
    "KimiK3ForConditionalGeneration": (
        "atom.plugin.vllm.models.kimi_k3:KimiK3ForConditionalGeneration_"
    ),
    "Glm5NextForConditionalGeneration": (
        "atom.plugin.vllm.models.glm5_next:Glm5NextForConditionalGeneration_"
    ),
    "MiniMaxM2ForCausalLM": "atom.models.minimax_m2:MiniMaxM2ForCausalLM",
    "DeepseekV4ForCausalLM": "atom.plugin.vllm.models.deepseek_v4:DeepseekV4ForCausalLM",
    "DeepseekV41ForCausalLM": (
        "atom.plugin.vllm.models.deepseek_v41:DeepseekV41RuntimeModelVllm"
    ),
    "MiniMaxM3SparseForCausalLM": "atom.models.minimax_m3:MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration": "atom.models.minimax_m3:MiniMaxM3SparseForConditionalGeneration",
    "Eagle3LlamaModel": "atom.models.eagle3_llama:Eagle3LlamaModel",
    "Eagle3DeepseekMLAModel": "atom.models.eagle3_deepseek_mla:Eagle3DeepseekMLAModel",
    "K3DSparkModel": "atom.plugin.vllm.models.kimi_k3_dspark:KimiK3DSparkDraft",
}

# DSpark drafts ship as their own checkpoint, so like EAGLE3 they are built from
# the draft's hf_config and their layers are numbered past the target's.
_DSPARK_DRAFT_ARCHS: frozenset[str] = frozenset({"K3DSparkModel"})


def _normalize_atom_model_arch(model_arch: str) -> str:
    return _EAGLE3_DRAFT_ARCH_TO_ATOM_ARCH.get(model_arch, model_arch)


def _is_eagle3_draft_arch(model_arch: str | None) -> bool:
    return (
        model_arch in _EAGLE3_DRAFT_ARCH_TO_ATOM_ARCH
        or model_arch in _EAGLE3_ATOM_DRAFT_ARCHS
    )


def _get_atom_model_cls(model_arch: str) -> type:
    normalized_arch = _normalize_atom_model_arch(model_arch)
    if normalized_arch is not None and normalized_arch in _ATOM_MODEL_CLASSES:
        model_ref = _ATOM_MODEL_CLASSES[normalized_arch]
    else:
        raise ValueError(f"The {model_arch} is not supported by ATOM OOT backend")

    module_path, class_name = model_ref.split(":", 1)
    return getattr(importlib.import_module(module_path), class_name)


def _prepare_env(atom_config) -> None:
    from atom.plugin.register import init_aiter_dist, set_attn_cls

    # set global attention class
    logger.info("Set global attention class")
    set_attn_cls()

    # init aiter dist for using aiter custom collective ops
    logger.info("Init aiter dist for using aiter custom collective ops")
    init_aiter_dist(config=atom_config)


def _deepseek_v4_mtp_forward_kwargs(
    hidden_states,
    model_kwargs: dict,
    mtp_model=None,
) -> dict:
    if hidden_states is None:
        hidden_states = model_kwargs.get("hidden_states")
    if hidden_states is None:
        raise ValueError("DeepSeek-V4 MTP draft forward requires hidden_states")
    hidden_states = _deepseek_v4_mtp_unflatten_hidden_states(hidden_states, mtp_model)
    kwargs = {"hidden_states": hidden_states}
    if "spec_step_idx" in model_kwargs:
        kwargs["spec_step_idx"] = model_kwargs["spec_step_idx"]
    return kwargs


def _deepseek_v4_mtp_unflatten_hidden_states(hidden_states, mtp_model=None):
    args = getattr(mtp_model, "args", None)
    if (
        getattr(hidden_states, "dim", lambda: None)() == 2
        and args is not None
        and getattr(args, "hc_mult", None) is not None
        and getattr(args, "dim", None) is not None
    ):
        hidden_states = hidden_states.reshape(-1, int(args.hc_mult), int(args.dim))
    return hidden_states


def _deepseek_v4_mtp_flatten_hidden_states(hidden_states):
    if getattr(hidden_states, "dim", lambda: None)() == 3:
        hidden_states = hidden_states.flatten(1)
    return hidden_states


def _safe_get_first_arch(config_like) -> str | None:
    if config_like is None:
        return None
    architectures = getattr(config_like, "architectures", None)
    if isinstance(architectures, list) and len(architectures) > 0:
        return architectures[0]
    return None


def _select_model_arch(vllm_config: VllmConfig) -> str:
    model_arch = _safe_get_first_arch(getattr(vllm_config, "model_config", None))
    if model_arch is None:
        raise ValueError("Cannot determine model architecture from vLLM model_config")
    speculative_config = getattr(vllm_config, "speculative_config", None)
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    draft_arch = _safe_get_first_arch(draft_model_config)
    if draft_arch is None:
        return model_arch
    model_tag = None
    try:
        from vllm.compilation import backends as vllm_backends

        model_tag = getattr(vllm_backends, "model_tag", None)
    except Exception:
        pass
    if model_tag is None:
        model_tag = getattr(
            getattr(vllm_config, "compilation_config", None), "model_tag", None
        )
    if model_tag in {"eagle_head", "draft_model", "drafter", "dspark_head"}:
        logger.info(
            f"Use draft model architecture {draft_arch} for speculative tag {model_tag}"
        )
        return draft_arch
    return model_arch


def _get_draft_step_idx_from_forward_context() -> int:
    try:
        from vllm.forward_context import get_forward_context

        attn_metadata = get_forward_context().attn_metadata
    except (ImportError, AssertionError):
        return 0

    metadata_groups = (
        attn_metadata if isinstance(attn_metadata, list) else [attn_metadata]
    )
    draft_indices = [
        int(draft_index)
        for metadata_by_layer in metadata_groups
        if metadata_by_layer is not None
        for metadata in metadata_by_layer.values()
        if (draft_index := getattr(metadata, "draft_index", None)) is not None
    ]
    return max(draft_indices, default=0)


def _patch_required_act_dtype_post_load_hooks(
    module: nn.Module,
    act_dtype: torch.dtype,
) -> int:
    """Give vLLM-style post-load hooks a default dtype in plugin mode.

    ATOM's loader invokes module-level post-load hooks without arguments. Some
    vLLM modules embedded in multimodal ATOM models require an `act_dtype`
    parameter, so adapt those instances locally instead of changing the generic
    ATOM loader behavior.
    """
    import inspect

    patched = 0
    for submodule in module.modules():
        orig = getattr(submodule, "process_weights_after_loading", None)
        if orig is None or getattr(orig, "_atom_vllm_act_dtype_patched", False):
            continue

        try:
            sig = inspect.signature(orig)
        except (TypeError, ValueError):
            continue

        act_dtype_param = sig.parameters.get("act_dtype")
        if act_dtype_param is None or act_dtype_param.default is not inspect._empty:
            continue

        @functools.wraps(orig)
        def wrapped(act_dtype: torch.dtype = act_dtype, _orig=orig):
            return _orig(act_dtype)

        wrapped._atom_vllm_act_dtype_patched = True
        submodule.process_weights_after_loading = wrapped
        patched += 1

    return patched


def _maybe_register_v41_state_checkpoints(vllm_config) -> None:
    """Register V4.1's state-checkpoint layers when prefix caching runs with
    `--mamba-cache-mode align` (`v41_state_checkpoints_requested`).

    Off otherwise: the layers make the pool hybrid, which changes how vLLM
    sizes and splits it. Prefix caching and LMCache offload need them on.
    """
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        register_deepseek_v41_state_checkpoint_layers,
        v41_state_checkpoints_requested,
    )

    if not v41_state_checkpoints_requested(vllm_config):
        return
    from atom.plugin.vllm.scheduler import v41_scheduler_patches_missing

    missing = v41_scheduler_patches_missing()
    if missing:
        raise ValueError(
            "DeepSeek-V4.1 state checkpoints (prefix caching) need "
            f"ATOM's patch on vLLM's Scheduler.{', Scheduler.'.join(missing)}, "
            "which this vLLM does not carry; unpatched, local hits are not capped "
            "to a checkpoint and prefill chunks do not end on one"
        )
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if getattr(vllm_config, "speculative_config", None) is not None and getattr(
        scheduler_config, "async_scheduling", False
    ):
        # Checkpoint keeps are placed from the CPU's computed count, which
        # async speculative scheduling advances optimistically (as if every
        # draft were accepted), so they would land on unwritten boundaries.
        raise ValueError(
            "DeepSeek-V4.1 prefix caching with speculative decoding needs "
            "--no-async-scheduling"
        )

    register_deepseek_v41_state_checkpoint_layers(vllm_config)


class ATOMModelBase(nn.Module, VllmModel, SupportsQuant, SupportsPP):
    # forced_model_arch: str | None = None

    def __init_subclass__(cls, *args, **kwargs):
        super().__init_subclass__(*args, **kwargs)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from atom.config import get_current_atom_config, use_custom_atom_config

        _set_framework_backbone("vllm")
        # Before anything below can normalise `hf_config` for the model.
        from atom.plugin.vllm.kv_transfer.offload_config import (
            remember_page_geometry,
        )

        remember_page_geometry(vllm_config)

        self.cache_config = vllm_config.cache_config
        self.device_config = vllm_config.device_config
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.quant_config = vllm_config.quant_config
        self.vllm_compilation_config = vllm_config.compilation_config

        # Weights to skip in `self.load_weights`
        self.skip_prefixes: list[str] = []
        self.skip_substrs: list[str] = []
        self.ignore_unexpected_prefixes: list[str] = []
        self.ignore_unexpected_suffixes: list[str] = []

        self.vllm_config = vllm_config
        self.is_mtp = False
        self.is_eagle3 = False
        self.is_dspark = False
        self.is_dflash2_target = False
        self._mtp_target_hidden_states = None
        speculative_config = getattr(vllm_config, "speculative_config", None)
        if speculative_config is not None:
            spec_method = speculative_config.method
            self.is_mtp = spec_method == "mtp"
            self.is_eagle3 = spec_method == "eagle3"
            self.is_dspark = spec_method == "dspark"

        main_model_arch = vllm_config.model_config.architectures[0]
        selected_model_arch = _select_model_arch(vllm_config)
        # Normalize vLLM or HF draft architecture to ATOM server-mode draft class,
        # pass through for non-draft models
        model_arch = _normalize_atom_model_arch(selected_model_arch)
        draft_model_config = getattr(speculative_config, "draft_model_config", None)
        draft_hf_config = getattr(draft_model_config, "hf_config", None)
        draft_arch = _safe_get_first_arch(draft_model_config)
        self.is_dflash2_target = (
            getattr(speculative_config, "method", None) == "dflash"
            and draft_arch == "DFlash2DraftModel"
            and selected_model_arch == main_model_arch
        )
        self.is_mtp_draft_model = self.is_mtp and selected_model_arch != main_model_arch
        self.is_eagle3_draft_model = (
            self.is_eagle3
            and selected_model_arch != main_model_arch
            and _is_eagle3_draft_arch(selected_model_arch)
        )
        self.is_dspark_draft_model = (
            self.is_dspark and selected_model_arch in _DSPARK_DRAFT_ARCHS
        )
        # Both are standalone checkpoints configured off their own hf_config.
        self._is_standalone_draft = (
            self.is_eagle3_draft_model or self.is_dspark_draft_model
        )
        self.is_spec_draft_model = self.is_mtp_draft_model or self._is_standalone_draft

        if self._is_standalone_draft and draft_hf_config is None:
            raise ValueError(
                f"{selected_model_arch} draft model config is missing hf_config"
            )

        self.config = (
            draft_hf_config
            if self._is_standalone_draft
            else vllm_config.model_config.hf_config
        )
        self.text_config = (
            self.config.get_text_config()
            if hasattr(self.config, "get_text_config")
            else self.config
        )

        if self.is_mtp_draft_model:
            # Generate separate config for main model and draft model to make sure
            # that draft model has its own compilation config rather than carried
            # over from main model. Also get the mutated hf_config from main model
            main_atom_config = get_current_atom_config()
            self.atom_config = _generate_atom_config_from_vllm_config(vllm_config)
            self.atom_config.hf_config = main_atom_config.hf_config
        elif self._is_standalone_draft:
            self.atom_config = _generate_atom_config_from_vllm_config(vllm_config)
            # Prefer ATOM's normalized copy: building the atom_config ran
            # `hf_config_override`, which maps a standalone draft's checkpoint
            # field names onto the canonical ones the ATOM model reads (e.g.
            # DSpark's `mask_token_id` -> `dspark_noise_token_id`). vLLM's own
            # copy never sees that.
            atom_spec_config = getattr(self.atom_config, "speculative_config", None)
            normalized_hf_config = getattr(
                atom_spec_config, "draft_model_hf_config", None
            )
            self.atom_config.hf_config = (
                normalized_hf_config
                if self.is_dspark_draft_model and normalized_hf_config is not None
                else draft_hf_config
            )
        else:
            self.atom_config = generate_atom_config_for_plugin_mode(vllm_config)
            if model_arch in _DEEPSEEK_V41_ARCHES:
                # V4.1 keeps the hf_config it was built with: the runtime
                # model, the pool geometry and the attention topology are all
                # written against `normalize_hf_config`'s flat schema, and
                # vLLM's root config here is the AutoConfig shim, which by the
                # time a worker sees it carries `text_config=None` and no
                # `vision_config` -- so it cannot be normalized at all. See
                # `v41_text_config`. `--hf-overrides` is refused at startup
                # rather than silently dropped.
                pass
            else:
                # root HF config so --hf-overrides survive without losing
                # multimodal sub-configs such as Kimi-K2.5's
                # vision_config/text_config.
                self.atom_config.hf_config = self.config
        self.vllm_model_arch = selected_model_arch
        self.model_arch = model_arch
        if model_arch in _DEEPSEEK_V41_ARCHES:
            # Every one of these is installed on a class, here rather than at
            # registration, because this runs in every worker and it returns
            # before the model it configures can be called -- the object does
            # not exist until it does.
            from atom.plugin.vllm.v41_core_overrides import (
                apply_v41_eager_break,
                install_vllm_engram_staging,
            )

            # Engram's prefetch must not hold a fork open across a capture
            # break; picked before the Engram runtime is built below.
            install_vllm_engram_staging()
            # The attention break this frontend needs, applied to the class
            # before the model below is built out of it. Asked of the
            # effective graph setting rather than the breakable flag, which
            # vLLM sets for V4.1 on ROCm whether or not anything is captured.
            #
            # The constraints run first, and have to: they are what forces the
            # mode to NONE when capture is unavailable, and they are not
            # guaranteed to have run yet -- their config-time site is
            # `ATOMPlatform`, which vLLM may never activate. Reading the mode
            # before that decision installed the broken-out forward on an
            # eager run, which then paid for its extra buffer and copy per
            # layer, and skewed every eager-against-graph comparison. It is
            # idempotent; the site below keeps its call.
            from atom.plugin.vllm.platform import enforce_deepseek_v41_constraints
            from atom.plugin.vllm.vllm_runtime import graphs_enabled

            enforce_deepseek_v41_constraints(vllm_config)
            apply_v41_eager_break(graphs_enabled(vllm_config))
        if model_arch in _DEEPSEEK_V41_ARCHES and getattr(
            self.atom_config, "enable_decoder_swa_bounded_replay", False
        ):
            # Bounded replay re-enters the model with a tail of the rows,
            # and on this path the step those rows belong to was already
            # staged -- outside the forward, once, against the full padded
            # width (`atom_deepseek_v41_forward_context`). The staged step
            # does not describe the tail, so the two disagree on how many
            # rows there are:
            #
            #     RuntimeError: shape '[1389, -1, 512]' is invalid for input
            #     of size 1048576        (cache.rope_quant_window)
            #
            # measured on the default plugin configuration, no speculation
            # involved. It also bypasses the layer loop in `model.py` -- its
            # stages run their own (`_Stage.run`) -- so a draft's aux hidden
            # states would come back silently empty.
            #
            # Native keeps both: its drafter taps the layers with forward
            # hooks and maps the tail's captures back itself
            # (`_late_on_tail`). The plugin has neither half, so it does not
            # get the optimization. Decided here rather than left to the
            # operator: the alternative is a crash with a flag to pass.
            self.atom_config.enable_decoder_swa_bounded_replay = False
            logger.info(
                "ATOM plugin: decoder SWA bounded replay is off for "
                "DeepSeek-V4.1; this path stages a step outside the forward, "
                "which a replayed tail of rows no longer describes."
            )
        logger.info(
            "ATOM vLLM hf config overrides: use_index_cache=%s, index_topk_freq=%s, "
            "index_topk_pattern=%s",
            getattr(self.atom_config.hf_config, "use_index_cache", None),
            getattr(self.atom_config.hf_config, "index_topk_freq", None),
            getattr(self.atom_config.hf_config, "index_topk_pattern", None),
        )
        # DeepSeek-V4's routed-expert quant scheme (FP4 vs FP8-block) is not
        # described by the checkpoint's global quantization_config, so the
        # model's auto-detection can pick the wrong spec and emit garbage. Pin
        # expert_dtype from the on-disk weights before the model (and its
        # make_v4_quant_config) is constructed.
        if model_arch in _DEEPSEEK_V4_ARCHES:
            _maybe_set_v4_expert_dtype(self.atom_config, vllm_config)
        _prepare_env(atom_config=self.atom_config)
        model_cls = _get_atom_model_cls(model_arch)
        module_remapping = getattr(model_cls, "packed_modules_mapping", {})
        weights_mapper = getattr(model_cls, "hf_to_atom_mapper", {})
        self.atom_config.quant_config.remap_layer_name(
            self.atom_config.hf_config,
            packed_modules_mapping=module_remapping,
            weights_mapper=weights_mapper,
        )

        # In ATOM, quant_exclude_name_mapping is used to translate the HF module names
        # to ATOM's format. It is invoked in ATOM's model_runner initialization, but
        # lacks correspondences in vLLM. So we invoke the translation here for vLLM OOT.
        exclude_mapping = getattr(model_cls, "quant_exclude_name_mapping", {})
        # add exclude mapping for mtp layer of GLM5.
        if model_arch != main_model_arch and main_model_arch == "GlmMoeDsaForCausalLM":
            exclude_mapping.update(
                {
                    "indexers_proj": "indexer.weights_proj",
                }
            )
        if exclude_mapping and self.atom_config.quant_config is not None:
            self.atom_config.quant_config.apply_exclude_name_mapping(exclude_mapping)

        default_excludes = getattr(model_cls, "quant_default_exclude_layers", [])
        if default_excludes and self.atom_config.quant_config is not None:
            self.atom_config.quant_config.apply_default_exclude_layers(default_excludes)

        logger.info(f"Construct ATOM model {model_arch} for vLLM plugin mode")
        if self.is_spec_draft_model:
            # Draft model's layers read get_current_atom_config() to register their
            # static_forward_context, so swap out the global atom_config temporarily
            # with the draft model's atom_config so that the correct forward context
            # can be registered
            with use_custom_atom_config(self.atom_config):
                if self._is_standalone_draft:
                    target_layer_num = vllm_config.model_config.get_num_layers(
                        vllm_config.parallel_config
                    )
                    logger.info(
                        "Construct %s draft with layer_offset=%s",
                        model_arch,
                        target_layer_num,
                    )
                    self.model = model_cls(
                        self.atom_config,
                        layer_offset=target_layer_num,
                    )
                else:
                    self.model = model_cls(self.atom_config)
        else:
            if model_arch == "KimiK3ForConditionalGeneration":
                # Kimi-K3's inner class inherits vLLM SupportsQuant. Passing
                # VllmConfig lets that protocol apply its quant mapper and
                # packed-module mappings before the vision modules are built.
                self.model = model_cls(
                    self.atom_config,
                    vllm_config=vllm_config,
                )
            else:
                self.model = model_cls(self.atom_config)

        num_patched_post_load_hooks = _patch_required_act_dtype_post_load_hooks(
            self.model,
            vllm_config.model_config.dtype,
        )
        if num_patched_post_load_hooks:
            logger.info(
                "Patched %d vLLM post-load hooks with default act_dtype "
                "inside ATOM vLLM plugin wrapper.",
                num_patched_post_load_hooks,
            )

        if model_arch in _MTP_MASK_INPUT_ARCH:
            self._enable_mtp_input_masking_for_vllm()
        if self.is_eagle3_draft_model:
            self._enable_eagle3_draft_interface()
        elif (
            (self.is_eagle3 and self._eagle3_uses_aux_hidden_state())
            or (
                # DSpark targets are tapped through the same SupportsEagle3 surface.
                self.is_dspark
                and not self.is_dspark_draft_model
            )
            or self.is_dflash2_target
        ):
            self._enable_eagle3_target_interface()
        if self.is_mtp and model_arch in _DEEPSEEK_V4_ARCHES:
            # Only DeepSeek-V4 targets can answer this: the pre-hc_head
            # residual is produced by the V4 forward branch alone. vLLM's
            # runner tests for the attribute and then subscripts the result
            # without a None check, so exposing it on any other MTP target
            # crashes profile_run:
            #     spec_hidden_states = pre_hc_hidden_states[: ...]
            #     TypeError: 'NoneType' object is not subscriptable
            #
            # KNOWN DIVERGENCE on vLLM 0.31, latent today. This binds the hook
            # to the INSTANCE, but model runner V2 decides whether to widen the
            # drafter's hidden buffer by hc_mult from the CLASS, before the
            # target exists: _target_feeds_hc_residual() in
            # vllm/v1/worker/gpu/spec_decode/speculator.py does
            # `hasattr(get_model_cls(...), "get_mtp_target_hidden_states")`.
            # The class-level test is False, so the buffer is sized for
            # `hidden`, while the V2 runner then finds the method on the
            # instance and feeds it the (T, hc_mult * hidden) pre-hc residual.
            # DeepSeek-V4 is in ROCM_DEFAULT_MRV1_ARCHITECTURES, so it runs V1
            # on ROCm and this does not fire; it would under
            # VLLM_USE_V2_MODEL_RUNNER=1, or if V1 became unsupported for a
            # config. Making the two agree means exposing the method on the
            # registered class for the V4 architectures only -- the condition
            # above is per-instance, and a wider exposure is exactly the
            # profile_run crash this comment opens with. Not done here because
            # no CI cell runs V4 under V2, so the change would ship unmeasured.
            self.get_mtp_target_hidden_states = self._get_mtp_target_hidden_states
        if self.is_mtp or self.is_eagle3 or self.is_dflash2_target:
            # Mirror nested attributes required by vLLM speculative decoding.
            self._expose_spec_decode_attrs()
        if self.is_dflash2_target:
            self._enable_dflash2_target_lm_head()

        # For sparse MLA, register the Indexer's DeepseekV32IndexerCache as
        # a virtual subclass of vLLM's AttentionLayerBase so vLLM can discover
        # it and allocate KV cache.
        self._register_indexer_caches_with_vllm()

        if self.model is None:
            raise ValueError(
                f"The model {model_arch} is not supported by model impl backend atom"
            )

        # here init aiter dist for using aiter custom collective ops
        self.pp_group = get_pp_group()
        self.tp_group = get_tp_group()

        # DeepSeek-V4 is a native ATOM model: its forward reads ATOM's *own*
        # forward context (input_ids for hash-MoE routing, indexer/attention
        # metadata), which vLLM's runner never populates. The plugin bridges
        # this — register the proxy KV layer now, then per-forward bind the
        # proxy cache views and enter `atom_deepseek_v4_forward_context`
        # (see `forward`). Other ATOM models follow vLLM's contract directly.
        self._is_deepseek_v4 = self.model_arch in _DEEPSEEK_V4_ARCHES
        self._is_deepseek_v4_mtp = self.model_arch in _DEEPSEEK_V4_MTP_ARCHES
        if self._is_deepseek_v4:
            from atom.plugin.vllm.deepseek_v4_bridge import (
                ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME,
                bind_deepseek_v4_proxy_cache_views,
                check_deepseek_v4_model_runner,
                deepseek_v4_draft_proxy_layer_name,
                register_deepseek_v4_proxy_layer,
            )

            check_deepseek_v4_model_runner(vllm_config, is_mtp=self._is_deepseek_v4_mtp)
            self._deepseek_v4_proxy_layer_name = (
                deepseek_v4_draft_proxy_layer_name(self.atom_config.hf_config)
                if self._is_deepseek_v4_mtp
                else ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME
            )
            # The MTP draft's layers live in the target's slot, as natively:
            # its proxy only carries the drafter's metadata and reuses the
            # target proxy's KV, so vLLM gives it no pages of its own.
            proxy = register_deepseek_v4_proxy_layer(
                vllm_config,
                self._deepseek_v4_proxy_layer_name,
                kv_sharing_target_layer_name=(
                    ATOM_DEEPSEEK_V4_PROXY_LAYER_NAME
                    if self._is_deepseek_v4_mtp
                    else None
                ),
            )
            # The metadata builder reaches the model only through the proxy,
            # and has to bind before the first forward under Model Runner V2.
            proxy._atom_v4_bind = functools.partial(
                bind_deepseek_v4_proxy_cache_views,
                self.model,
                vllm_config,
                self._deepseek_v4_proxy_layer_name,
            )
            if not self._is_deepseek_v4_mtp:
                from atom.plugin.vllm.deepseek_v4_state_checkpoint import (
                    deepseek_v4_state_checkpoint_copy_funcs,
                    deepseek_v4_state_checkpoints_on,
                    register_deepseek_v4_state_checkpoint_layers,
                )

                if deepseek_v4_state_checkpoints_on(vllm_config):
                    # Prefix hits restore the slot from k state-checkpoint
                    # blocks vLLM manages as MambaSpec(align) groups. This
                    # worker's config has to say "align" before the input
                    # batch sizes its block tables at KV-cache init.
                    vllm_config.cache_config.mamba_cache_mode = "align"
                    register_deepseek_v4_state_checkpoint_layers(vllm_config)
                    self.get_mamba_state_copy_funcs = (
                        deepseek_v4_state_checkpoint_copy_funcs
                    )

        # DeepSeek-V4.1 is bridged the same way, with one extra piece: ATOM's
        # own metadata builder owns the fixed-address staging buffers every
        # step writes into, so it is constructed once here (it also loads the
        # Engram tables) and reused by every forward.
        self._is_deepseek_v41 = self.model_arch in _DEEPSEEK_V41_ARCHES
        if self._is_deepseek_v41:
            from atom.plugin.vllm.deepseek_v41_bridge import (
                make_deepseek_v41_metadata_builder,
                register_deepseek_v41_proxy_layer,
            )
            from atom.plugin.vllm.platform import (
                enforce_deepseek_v41_constraints,
            )

            # The config-time site for these is ``ATOMPlatform``, which vLLM
            # does not always activate. Here the worker holds the config it
            # will actually run, and this still precedes both cudagraph
            # capture and the first forward.
            enforce_deepseek_v41_constraints(vllm_config)
            register_deepseek_v41_proxy_layer(vllm_config)
            # After the proxy, before the builder: the checkpoint layers are
            # what make the pool hybrid, and both the group split and the
            # builder's sizing read them.
            _maybe_register_v41_state_checkpoints(vllm_config)
            self._deepseek_v41_builder = make_deepseek_v41_metadata_builder(
                self.atom_config,
                vllm_config,
                self.device_config.device,
            )
            # The proxy layer is how the vLLM-facing metadata builder reaches
            # back: it runs inside `ModelState.prepare_attn`, with no handle on
            # the wrapper, and it has to bind the pool and stage the step from
            # there -- outside anything a graph captures. Same shape as V4's
            # `_atom_v4_model`.
            from atom.plugin.vllm.deepseek_v41_bridge import (
                ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME,
            )

            proxy = vllm_config.compilation_config.static_forward_context.get(
                ATOM_DEEPSEEK_V41_PROXY_LAYER_NAME
            )
            if proxy is not None:
                proxy._atom_v41_model = self.model
                proxy._atom_v41_builder = self._deepseek_v41_builder
                # The KV-transfer connector's handle on this wrapper at
                # `register_kv_caches`, before any forward has run.
                proxy.atom_v41_owner = self

    # Attributes whose writes on the outer model must propagate to the
    # inner model so vLLM's weight-sharing reaches the forward path.
    _WEIGHT_SHARED_ATTRS = frozenset({"embed_tokens", "embedding", "lm_head"})
    # Attribute names under which ATOM models nest their inner backbone. Walked
    # in order at each level to build the inner-model chain. To support a model
    # that nests under a new name, add it here.
    _INNER_MODEL_ATTRS = ("model", "language_model")

    def _inner_model_chain(self, outer: nn.Module) -> list[nn.Module]:
        """`outer` followed by each nested backbone, deepest last.

        ATOM models nest their language backbone at different names and depths:
          - flat EAGLE3 draft (Eagle3LlamaModel): depth 0, attrs on `outer`
          - MTP draft / text-only target: depth 1, under `.model`
          - VL target (MiniMax-M3 ...TextOnly): depth 2,
            `.language_model` then `.model`
        Walking `_INNER_MODEL_ATTRS` at each level yields a single chain that
        covers all of them, so a wanted attribute can be found wherever it lives.
        """
        chain: list[nn.Module] = []
        node: nn.Module | None = outer
        seen: set[int] = set()
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            chain.append(node)
            nxt = None
            for name in self._INNER_MODEL_ATTRS:
                cand = getattr(node, name, None)
                if isinstance(cand, nn.Module) and id(cand) not in seen:
                    nxt = cand
                    break
            node = nxt
        return chain

    def _expose_spec_decode_attrs(self) -> None:
        """Bridge the extra nesting level between vLLM and ATOM for spec decode.

        vLLM reads embed_tokens / embedding / layers at ``wrapper.model.<attr>``
        and the head at ``wrapper.lm_head``. ATOM nests these under one or more
        backbone levels (see `_inner_model_chain`), so mirror the first holder
        found in the chain onto the paths vLLM reads.

        Draft vs target differ in one way:
        - Draft/MTP: vLLM *replaces* embed_tokens / lm_head with shared target
          weights, so register real submodules (`setattr`) and install a
          `__setattr__` hook that propagates those writes down to the inner
          module the forward path reads from.
        - Target: vLLM only *reads* these attrs, so mirror them as plain aliases
          (`object.__setattr__`) that stay invisible to the module tree and the
          weight loader — no ownership change, no sync hook.
        """
        model = self.model
        chain = self._inner_model_chain(model)
        inner = chain[1] if len(chain) > 1 else None
        is_draft = self.is_spec_draft_model
        put = setattr if is_draft else object.__setattr__

        def first_holder(attr: str) -> nn.Module | None:
            for node in chain:
                if hasattr(node, attr):
                    return node
            return None

        # ATOM DeepSeek-V4 names these shared modules `embed` / `head` on its
        # immediate backbone child, while vLLM's generic MTP proposer expects
        # `embedding` / `lm_head` on the outer model.
        if inner is not None:
            if not hasattr(model, "embedding") and hasattr(inner, "embed"):
                put(model, "embedding", inner.embed)
            if not hasattr(model, "lm_head") and hasattr(inner, "head"):
                put(model, "lm_head", inner.head)

        # (1) Mirror backbone attrs onto the outer model, and the head onto self.
        for attr in (*self._WEIGHT_SHARED_ATTRS, "layers"):
            if not hasattr(model, attr):
                holder = first_holder(attr)
                if holder is not None and holder is not model:
                    put(model, attr, getattr(holder, attr))

        if not hasattr(self, "lm_head"):
            holder = first_holder("lm_head")
            if holder is not None:
                put(self, "lm_head", holder.lm_head)

        # (2) Draft only: propagate vLLM's later writes on the outer model down
        #     to the inner module the forward path reads from. Create the one-off
        #     subclass only once, and only when there is an inner level to sync.
        if not is_draft:
            return
        if inner is None:
            return
        if getattr(model, "_atom_vllm_shared_attr_sync_patched", False):
            return
        shared = self._WEIGHT_SHARED_ATTRS
        base_setattr = model.__class__.__setattr__

        def _syncing_setattr(self_model, name, value):
            base_setattr(self_model, name, value)
            if name in shared and hasattr(inner, name):
                base_setattr(inner, name, value)

        base_setattr(model, "_atom_vllm_shared_attr_sync_patched", True)
        # Make the one-off subclass report its actual module instead of the
        # base wrapper's
        model.__class__ = type(
            model.__class__.__name__,
            (model.__class__,),
            {
                "__module__": model.__class__.__module__,
                "__setattr__": _syncing_setattr,
            },
        )

    def _register_indexer_caches_with_vllm(self):
        """Register DeepseekV32IndexerCache instances with vLLM so that:
        1. vLLM discovers them via isinstance(AttentionLayerBase) for KV cache
           allocation (get_kv_cache_spec iterates static_forward_context)
        2. bind_kv_cache() can find them in vLLM's static_forward_context to
           assign the allocated KV cache tensor
        3. The indexer's metadata lookup uses the correct prefix in vLLM's
           attn_metadata dict

        ATOM's DeepseekV32IndexerCache inherits from nn.Module (not vLLM's
        AttentionLayerBase), so we register it as a virtual subclass.
        We also register each instance in vLLM's static_forward_context using
        the same prefix convention as other attention layers (the prefix
        parameter passed at construction, e.g. 'model.layers.0...k_cache').
        """
        # Find indexer cache instances. module.prefix is the ATOM-internal
        # prefix set during __init__ (e.g. "model.layers.0.self_attn.indexer.k_cache").
        indexer_caches = [
            module
            for _name, module in self.model.named_modules()
            if type(module).__name__ == "DeepseekV32IndexerCache"
        ]
        if not indexer_caches:
            return

        from atom.models.deepseek_v2 import DeepseekV32IndexerCache

        try:
            from vllm.model_executor.layers.attention_layer_base import (
                AttentionLayerBase,
            )

            # Register DeepseekV32IndexerCache as a virtual subclass of
            # AttentionLayerBase so vLLM's isinstance() check passes.
            AttentionLayerBase.register(DeepseekV32IndexerCache)
            logger.info(
                "Registered DeepseekV32IndexerCache as AttentionLayerBase "
                "virtual subclass for vLLM KV cache allocation"
            )
        except ImportError:
            logger.warning(
                "Could not import AttentionLayerBase from vLLM. "
                "Indexer cache will not be managed by vLLM."
            )
            return

        # Register each indexer cache in vLLM's static_forward_context.
        # Use module.prefix (the ATOM-internal prefix), which follows the same
        # convention as vLLM's MLAAttention layers that self-register with
        # their prefix parameter (e.g. "model.layers.0.self_attn.attn").
        vllm_sfc = self.vllm_compilation_config.static_forward_context
        for module in indexer_caches:
            # MTP draft models own a separate atom_config/static_forward_context.
            # Keep that ownership on the cache so metadata builders can bind
            # sparse buffers back to the draft modules instead of the main model.
            module.atom_config = self.atom_config
            prefix = module.prefix
            if prefix not in vllm_sfc:
                vllm_sfc[prefix] = module
                logger.info(
                    f"Registered indexer cache in vLLM static_forward_context: {prefix}"
                )
            else:
                logger.warning(
                    f"Indexer cache {prefix} already in vLLM "
                    f"static_forward_context, skipping"
                )

    def _get_mtp_target_hidden_states(self):
        """Return the target hidden state that vLLM should feed to MTP.

        DeepSeek V4 target forward returns the pre-hc_head mHC residual
        `[num_tokens, hc, hidden]`; vLLM's generic hidden state path would
        otherwise feed the post-logits hidden shape expected by older MTP
        models.

        Exposed under its public name only on DeepSeek-V4 MTP targets (see
        `__init__`): vLLM decides whether to override the drafter's input by
        testing for the attribute alone and then subscripts what it gets back,
        so a target that cannot produce the residual must not carry it.
        """
        # Prefer the persistent in-graph residual buffer on the native V4 model.
        # It is refreshed by a captured `copy_` every forward (including FULL
        # cudagraph replay), so the MTP draft always gets the current decode
        # step's pre-hc_head residual. vLLM slices it to the active token count.
        inner = getattr(self.model, "model", None)
        buf = getattr(inner, "_mtp_hidden_buffer", None)
        if buf is not None:
            return buf

        # Fallback (non-V4 / buffer unavailable): the cached residual tensor.
        hidden_states = self.__dict__.get("_mtp_target_hidden_states")
        if getattr(hidden_states, "dim", lambda: None)() == 3:
            hidden_states = hidden_states.flatten(1)
        return hidden_states

    def _enable_mtp_input_masking_for_vllm(self) -> None:
        """Turn on the MTP predictor's position-0 input-embedding mask.

        This used to be installed by rebinding every draft layer's ``forward``
        to a wrapper that zeroed ``inputs_embeds`` and then re-called the
        original with a hardcoded five-argument list. That wrapper silently
        rotted the moment the layer signature grew: the fused FP8 prologue
        added ``eh_input_quant``, and every vLLM-plugin MTP run died in
        ``profile_run`` with ``DeepSeekMultiTokenPredictorLayer.forward() takes
        from 5 to 6 positional arguments but 7 were given``. It also could not
        see the fused path at all, where the embedding never materializes as a
        tensor the layer receives.

        So the mask lives in the predictors now (``mask_pos0_inputs_embeds``),
        which own the embedding lookup on both the fused and unfused paths and
        cannot fall out of sync with their own layers.
        """
        if not self.is_mtp_draft_model:
            return

        predictor = getattr(self.model, "model", None)
        if predictor is None or not hasattr(predictor, "mask_pos0_inputs_embeds"):
            # Only archs listed in _MTP_MASK_INPUT_ARCH get here, and both of
            # them expose the flag. Reaching this means the arch list and the
            # models drifted apart -- fail loudly rather than silently serve an
            # unmasked draft, which is how the old wrapper's breakage stayed
            # hidden until an accuracy job crashed.
            raise RuntimeError(
                f"MTP input masking requested for {self.model_arch}, but its "
                f"predictor {type(predictor).__name__} does not support "
                "mask_pos0_inputs_embeds"
            )
        predictor.mask_pos0_inputs_embeds = True

    def _eagle3_uses_aux_hidden_state(self) -> bool:
        vllm_spec_config = getattr(self.vllm_config, "speculative_config", None)
        if getattr(vllm_spec_config, "method", None) != "eagle3":
            return False
        draft_model_config = getattr(vllm_spec_config, "draft_model_config", None)
        hf_config = getattr(draft_model_config, "hf_config", None)
        eagle_config = getattr(hf_config, "eagle_config", None)
        if isinstance(eagle_config, dict):
            return eagle_config.get("use_aux_hidden_state", True)
        return True

    def _enable_eagle3_target_interface(self) -> None:
        """Expose vLLM's SupportsEagle3 target surface by bridging to the inner
        ATOM model's server-mode aux_hidden_state interface.
        ATOM target models follow the server-mode convention, exposing
        `set_aux_hidden_state_layers` and `get_eagle3_aux_hidden_state_layers`.
        vLLM's SupportsEagle3 instead calls `set_aux_hidden_state_layers` and
        `get_eagle3_default_aux_hidden_state_layers`.
        """
        model = self.model
        if not (
            callable(getattr(model, "set_aux_hidden_state_layers", None))
            and callable(getattr(model, "get_eagle3_aux_hidden_state_layers", None))
        ):
            raise RuntimeError(
                f"Model {self.model_arch} cannot serve as an EAGLE3 target: it "
                "does not expose the ATOM server-mode aux-hidden-state interface "
                "(set_aux_hidden_state_layers / get_eagle3_aux_hidden_state_layers)."
            )
        self.supports_eagle3 = True
        self.has_own_lm_head = False
        self.has_own_embed_tokens = False
        self.set_aux_hidden_state_layers = model.set_aux_hidden_state_layers
        self.get_eagle3_default_aux_hidden_state_layers = (
            self._resolve_eagle3_aux_hidden_state_layers
        )
        if self.is_dspark:
            # A DSpark draft has no output projection of its own and expects
            # the target's under the name vLLM uses. Nothing fails without it:
            # the draft keeps an unfilled head and drafts noise.
            from atom.plugin.vllm.v41_speculative import attach_v41_target_lm_head

            attach_v41_target_lm_head(self, model)

    def _enable_dflash2_target_lm_head(self) -> None:
        heads = []
        for owner in (self, *self._inner_model_chain(self.model)):
            lm_head = getattr(owner, "lm_head", None)
            if isinstance(lm_head, nn.Module) and all(
                lm_head is not existing for existing in heads
            ):
                heads.append(lm_head)
        if not heads:
            raise RuntimeError(
                f"{self.model_arch} DFlash2 target does not expose a shared lm_head"
            )
        for lm_head in heads:
            if not hasattr(lm_head, "quant_method"):
                lm_head.quant_method = _ATOMLMHeadQuantMethod()
            if not hasattr(lm_head, "shard_indices"):
                lm_head.shard_indices = _ATOMLMHeadShardIndices(lm_head)

    def _resolve_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        # Following ATOM server mode, perfer the draft's configured IDs that
        # are already resolved from the possibly nested eagle_config by ATOM's
        # SpeculativeConfig.__post_init__, and fall back to the target model's
        # architecture default
        if self.is_dflash2_target:
            vllm_spec = getattr(self.vllm_config, "speculative_config", None)
            draft_model_config = getattr(vllm_spec, "draft_model_config", None)
            draft_hf = getattr(draft_model_config, "hf_config", None)
            dflash = getattr(draft_hf, "dflash_config", None) or {}
            layer_ids = dflash.get("target_layer_ids")
            if not layer_ids:
                raise RuntimeError(
                    "DFlash2 target interface requires draft target_layer_ids"
                )
            # vLLM's SupportsEagle3 convention indexes hidden-state boundaries:
            # boundary i + 1 is the post-layer output of zero-based layer i.
            return tuple(int(layer_id) + 1 for layer_id in layer_ids)
        spec_config = getattr(self.atom_config, "speculative_config", None)
        aux_ids = list(getattr(spec_config, "eagle3_aux_layer_ids", None) or [])
        if aux_ids:
            return tuple(aux_ids)
        return tuple(self.model.get_eagle3_aux_hidden_state_layers())

    def _enable_eagle3_draft_interface(self) -> None:
        # Expose vLLM's EAGLE3 draft `combine_hidden_states` by forwarding it to
        # the inner ATOM draft model
        model = self.model
        if not callable(getattr(model, "combine_hidden_states", None)):
            raise RuntimeError(
                f"Model {self.model_arch} cannot serve as an EAGLE3 draft: it "
                "does not implement combine_hidden_states()."
            )
        self.has_own_lm_head = False
        self.has_own_embed_tokens = False
        self.combine_hidden_states = model.combine_hidden_states
        self._maybe_index_draft_attn_layer()

    def _maybe_index_draft_attn_layer(self) -> None:
        # vLLM's bind_kv_cache calls extract_layer_index which asserts that
        # each kv cache layer name contains only one integer. ATOM's
        # Eagle3LlamaModel names its decoder layer as "midlayer", so prefix
        # it with "layers.0." so that vLLM's assertion can pass
        static_forward_context = self.vllm_compilation_config.static_forward_context

        for _name, module in self.model.named_modules():
            old_name = getattr(module, "layer_name", None)
            if old_name is None or any(p.isdigit() for p in old_name.split(".")):
                continue
            new_name = f"layers.0.{old_name}"
            if new_name in static_forward_context:
                raise ValueError(
                    f"Cannot re-key draft attention layer {old_name} to "
                    f"{new_name}; name already registered."
                )
            static_forward_context[new_name] = static_forward_context.pop(old_name)
            module.layer_name = new_name
            logger.info(
                f"Re-keyed EAGLE3 draft attention layer {old_name} to "
                f"{new_name} for vLLM to extract a layer index"
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.is_dflash2_target:
            from atom.models.qwen38.dflash2_contract import (
                validate_text_only_request,
            )

            validate_text_only_request(
                positions,
                None,
                multimodal_kwargs=model_kwargs,
            )
        if not self.pp_group.is_first_rank:
            assert intermediate_tensors is not None
            input_ids = None
            inputs_embeds = intermediate_tensors["hidden_states"]

        # pass positions from vLLM to OOT execution path via vLLM's per-forward context
        if is_forward_context_available():
            forward_context = get_vllm_forward_context()
            forward_context.additional_kwargs["atom_positions"] = positions
            # set atom_config into vLLM forward_context in order to
            # make sure main model and draft model can get their specific
            # static_forward_context from their own atom_config
            forward_context.additional_kwargs["atom_config"] = self.atom_config
        elif "positions" in self.atom_config.compilation_config.static_forward_context:
            buf = self.atom_config.compilation_config.static_forward_context[
                "positions"
            ]
            buf[: positions.numel()].copy_(positions)

        if self.is_eagle3_draft_model:
            if inputs_embeds is not None:
                raise NotImplementedError(
                    "ATOM EAGLE3 draft wrappers do not support multimodal "
                    "inputs_embeds in vLLM plugin mode yet."
                )
            if "hidden_states" not in model_kwargs:
                raise ValueError("EAGLE3 draft forward requires hidden_states.")
            hidden_states = self.model(
                input_ids=input_ids,
                positions=positions,
                hidden_states=model_kwargs["hidden_states"],
            )
            if not isinstance(hidden_states, tuple):
                hidden_states = (hidden_states, hidden_states)
        elif self._is_deepseek_v4:
            # DeepSeek-V4 is a native ATOM model: it reads ATOM's own forward
            # context and takes a native (input_ids, positions) forward — vLLM's
            # generic call contract (intermediate_tensors/inputs_embeds) does not
            # apply (V4 is TP-only, text-only). Bind the proxy cache views and
            # enter `atom_deepseek_v4_forward_context` so ATOM's Context (the
            # input_ids hash-MoE routing key) and chunk-aware attention metadata
            # are populated before the (possibly graph-captured) forward runs.
            from atom.plugin.vllm.deepseek_v4_bridge import (
                atom_deepseek_v4_forward_context,
                bind_deepseek_v4_proxy_cache_views,
            )

            proxy_layer_name = self.__dict__.get("_deepseek_v4_proxy_layer_name")
            ready = bind_deepseek_v4_proxy_cache_views(
                self.model,
                self.vllm_config,
                proxy_layer_name,
            )
            # Per-request stable state slots + chunk-aware metadata + selective
            # reset are driven from the allocator/params stashed at bind time.
            # Only engage them once the proxy cache is bound (real forwards);
            # dummy/profile forwards fall back to arange slots with no reset.
            slot_allocator = (
                getattr(self.model, "_atom_v4_slot_allocator", None) if ready else None
            )
            meta_params = (
                getattr(self.model, "_atom_v4_meta_params", None) if ready else None
            )
            with atom_deepseek_v4_forward_context(
                atom_config=self.atom_config,
                input_ids=input_ids,
                positions=positions,
                force_dummy=not ready,
                state_model=self.model if ready else None,
                meta_params=meta_params,
                slot_allocator=slot_allocator,
                proxy_layer_name=proxy_layer_name,
            ):
                if self._is_deepseek_v4_mtp:
                    hidden_states = self.model(
                        input_ids=input_ids,
                        positions=positions,
                        **_deepseek_v4_mtp_forward_kwargs(
                            inputs_embeds, model_kwargs, self.model
                        ),
                    )
                    hidden_states = _deepseek_v4_mtp_flatten_hidden_states(
                        hidden_states
                    )
                else:
                    hidden_states = self.model(input_ids=input_ids, positions=positions)
                    self._mtp_target_hidden_states = hidden_states
        elif self._is_deepseek_v41:
            # DeepSeek-V4.1, like V4, is a native ATOM model reading ATOM's own
            # forward context. Bind the proxy pool (a no-op after the first
            # real forward), then drive one CSA2 step -- Engram rows, state
            # reset, cursor advance and attention metadata -- and run the
            # backbone against the positions that step staged. Those positions,
            # not vLLM's, span the forward's padded width.
            from atom.plugin.vllm.deepseek_v41_bridge import (
                atom_deepseek_v41_forward_context,
                bind_deepseek_v41_proxy_cache,
            )

            builder = self._deepseek_v41_builder
            ready = bind_deepseek_v41_proxy_cache(self.model, builder, self.vllm_config)
            with atom_deepseek_v41_forward_context(
                atom_config=self.atom_config,
                builder=builder,
                input_ids=input_ids,
                positions=positions,
                vllm_config=self.vllm_config,
                force_dummy=not ready,
            ) as atom_positions:
                hidden_states = self.model(
                    input_ids=input_ids,
                    positions=atom_positions,
                    inputs_embeds=inputs_embeds,
                )
        else:
            if (
                self.model_arch in {"Qwen3NextMTP", *_DEEPSEEK_MTP_ARCHES}
                and "spec_step_idx" not in model_kwargs
            ):
                model_kwargs["spec_step_idx"] = (
                    _get_draft_step_idx_from_forward_context()
                )
            hidden_states = self.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **model_kwargs,
            )
        if not self.pp_group.is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})

        if self.model_arch in _DEEPSEEK_MTP_ARCHES:
            # vLLM's DeepSeek-MTP contract wants (sample_hidden, recycle_hidden).
            # DeepSeekMultiTokenPredictorLayer.forward already returns the
            # post-final-norm hidden, and compute_logits no longer re-norms, so
            # the state vLLM samples from and the state it recycles into the
            # next MTP step are the same tensor.
            return hidden_states, hidden_states

        return hidden_states

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        # prevent circular import
        from atom.model_loader.loader import load_model_in_plugin_mode

        is_mtp_draft_model = self.model_arch in _MTP_DRAFT_MODEL_ARCHES
        draft_hf_config = None
        draft_model_path = None
        if is_mtp_draft_model:
            draft_model_config = getattr(
                getattr(self.atom_config, "speculative_config", None),
                "draft_model_config",
                None,
            )
            if draft_model_config is not None:
                draft_hf_config = getattr(
                    draft_model_config, "hf_config", draft_model_config
                )
        if self._is_standalone_draft:
            # EAGLE3 and DSpark drafts are their own checkpoints, so the loader
            # needs both the draft hf_config and the draft checkpoint path.
            spec_config = getattr(self.vllm_config, "speculative_config", None)
            draft_model_config = getattr(spec_config, "draft_model_config", None)
            if draft_model_config is not None:
                draft_hf_config = getattr(
                    draft_model_config, "hf_config", draft_model_config
                )
                draft_model_path = getattr(
                    draft_model_config, "model", None
                ) or getattr(spec_config, "model", None)
            if not draft_model_path:
                raise ValueError(f"{self.model_arch} draft model path is missing.")

        loaded_weights_record = load_model_in_plugin_mode(
            model=self.model,
            config=self.atom_config,
            prefix="model.",
            spec_decode=is_mtp_draft_model,
            hf_config_override=draft_hf_config,
            model_name_or_path_override=draft_model_path,
        )
        if self.is_eagle3_draft_model:
            self.has_own_embed_tokens = any(
                "embed_tokens" in name for name in loaded_weights_record
            )
            self.has_own_lm_head = any(
                "lm_head" in name for name in loaded_weights_record
            )
            self.model.has_own_embed_tokens = self.has_own_embed_tokens
            self.model.has_own_lm_head = self.has_own_lm_head
        return loaded_weights_record

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if getattr(self, "_is_deepseek_v4_mtp", False):
            hidden_states = _deepseek_v4_mtp_unflatten_hidden_states(
                hidden_states, self.model
            )
        logits = self.model.compute_logits(hidden_states)
        return logits

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Local-argmax spec-decode hook for vLLM's MTP proposer.

        vLLM's ``LLMBaseProposer._greedy_sample`` calls this (when
        ``use_local_argmax_reduction`` is enabled) in place of
        ``compute_logits(...).argmax(-1)``. Bridge it to the draft model's
        ``compute_draft_ids``, which is token-identical to
        ``compute_logits(...).argmax(-1)`` but answers into int32 storage the
        caller owns -- so supply it here and widen, because vLLM's caller was
        written against that op's int64 return.

        Every arch delivers the ``O(2*tp)`` behaviour vLLM enables this flag
        for: each rank reduces its own logit shard to ``(max_val, global_idx)``
        and only ``[N, 2]`` is all-gathered, via
        ``ParallelLMHead.compute_argmax_token``. Nothing here falls back to the
        full ``[N, vocab]`` all-gather.
        """
        if getattr(self, "_is_deepseek_v4_mtp", False):
            hidden_states = _deepseek_v4_mtp_unflatten_hidden_states(
                hidden_states, self.model
            )
        ids = empty_token_ids(hidden_states)
        return self.model.compute_draft_ids(hidden_states, out=ids).to(torch.long)


class ATOMForCausalLM(ATOMModelBase, VllmModelForTextGeneration): ...


class ATOMMoEForCausalLM(ATOMModelBase, VllmModelForTextGeneration): ...


class ATOMForConditionalGeneration(
    ATOMModelBase, VllmModelForTextGeneration, SupportsMultiModal, SupportsMRoPE
):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """
        Get the placeholder text for the `i`th `modality` item in the prompt.
        """
        raise NotImplementedError

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        return self.model.embed_multimodal(**kwargs)

    def configure_mm_token_handling(self, vocab_size, mm_token_ids):
        return self.model.configure_mm_token_handling(vocab_size, mm_token_ids)

    def get_language_model(self):
        return self.model.get_language_model()

    def get_num_mm_encoder_tokens(self, num_image_tokens):
        return self.model.get_num_mm_encoder_tokens(num_image_tokens)

    def get_num_mm_connector_tokens(self, num_vision_tokens):
        return self.model.get_num_mm_connector_tokens(num_vision_tokens)

    def embed_input_ids(
        self, input_ids, multimodal_embeddings=None, *, is_multimodal=None
    ):
        if self.is_dflash2_target:
            from atom.models.qwen38.dflash2_contract import (
                validate_text_only_request,
            )

            validate_text_only_request(
                None,
                None,
                is_multimodal=is_multimodal,
            )
        return self.model.embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def _embed_text_input_ids(self, input_ids, embed_input_ids, *, is_multimodal):
        return self.model._embed_text_input_ids(
            input_ids, embed_input_ids, is_multimodal=is_multimodal
        )

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return self.model.get_mrope_input_positions(input_tokens, mm_features)
