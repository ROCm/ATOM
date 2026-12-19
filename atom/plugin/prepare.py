import logging
from typing import Any

logger = logging.getLogger("atom")

# all of the supported frameworks, including server mode and plugin mode
_SUPPORTED_FRAMEWORKS = ["vllm", "sglang", "sgl", "atom", "rtpllm"]

# supported frameworks for plugin mode
_SUPPORTED_FRAMEWORKS_FOR_PLUGIN_MODE = ["vllm", "sglang", "sgl", "rtpllm"]

# default is atom for server mode
_CURRENT_FRAMEWORK = "atom"


def is_sglang() -> bool:
    return bool(_CURRENT_FRAMEWORK.lower() in ["sglang", "sgl"])


def is_vllm() -> bool:
    return bool(_CURRENT_FRAMEWORK.lower() in ["vllm"])


def is_rtpllm() -> bool:
    return bool(_CURRENT_FRAMEWORK.lower() in ["rtpllm"])


def is_plugin_mode() -> bool:
    return bool(_CURRENT_FRAMEWORK.lower() in _SUPPORTED_FRAMEWORKS_FOR_PLUGIN_MODE)


def _set_framework_backbone(framework: str) -> None:
    if framework.lower() not in _SUPPORTED_FRAMEWORKS:
        raise ValueError(f"Unsupported framework {framework} for ATOM to plug in")
    global _CURRENT_FRAMEWORK
    _CURRENT_FRAMEWORK = framework


def _instantiate_prepared_model(config: Any, atom_config: Any, model_cls: Any):
    try:
        model = model_cls(atom_config=atom_config)
    except TypeError as exc:
        # Some SGLang plugin models keep SGLang's native wrapper constructor
        # and only swap their internal language_model with an ATOM model.
        # Those classes accept `config=...` instead of `atom_config=...`.
        if "atom_config" not in str(exc):
            raise
        model = model_cls(config=config)
    if not hasattr(model, "atom_config"):
        model.atom_config = atom_config
    return model


def _prepare_model_atom_sglang(
    config: Any,
    atom_config: Any,
    model_arch: str,
    model_cls: Any,
    register_ops_to_sglang: Any,
    set_attn_cls: Any,
    init_aiter_dist: Any,
):
    if model_arch in {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }:
        from atom.plugin.sglang.models.qwen3_5 import (
            apply_prepare_model_adaptations,
        )

        apply_prepare_model_adaptations(atom_config, model_arch)

    # Qwen3-Next and Qwen3.5 series models keep the upstream attention backend path.
    if model_arch not in {
        "Qwen3NextForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }:
        register_ops_to_sglang(atom_config=atom_config)
    set_attn_cls()

    # init aiter dist for using aiter custom collective ops
    init_aiter_dist(config=atom_config)

    # Patch SGLang graph_capture to also enter aiter's ca_comm.capture(),
    # avoiding hipMemcpyAsync in aiter collectives when model uses aiter's
    # custom all_reduce (same fix as atom/plugin/vllm/graph_capture_patch.py)
    from atom.plugin.sglang.patches.graph_capture_patch import apply_graph_capture_patch

    apply_graph_capture_patch()
    return _instantiate_prepared_model(config, atom_config, model_cls)


def _prepare_model_atom_rtpllm(
    config: Any,
    atom_config: Any,
    model_arch: str,
    model_cls: Any,
    set_attn_cls: Any,
    init_aiter_dist: Any,
):
    # rtp-llm plugin mode uses this entry point for direct model construction.
    # Ensure quant layer name remap/exclude processing is done BEFORE model init,
    # otherwise layer quant_type gets fixed with stale rules.
    conv1d_exclude = "model.layers.*.linear_attn.conv1d"
    if conv1d_exclude not in atom_config.quant_config.exclude_layers:
        atom_config.quant_config.exclude_layers.append(conv1d_exclude)
        logger.info(
            "rtp-llm plugin: add quant exclude for incompatible layer pattern: %s",
            conv1d_exclude,
        )

    if model_arch == "Qwen4ExpForConditionalGeneration":
        from atom.model_loader.loader import WeightsMapper
        from atom.models.qwen4_exp import qwen4_exp_packed_modules_mapping

        is_mtp = bool(getattr(getattr(config, "model_config", None), "is_mtp", False))
        if is_mtp:
            from atom.models.qwen4_exp_mtp import Qwen4ExpMTP

            model_cls = Qwen4ExpMTP

        # RTP's multimodal worker owns the vision tower and sends embeddings to
        # this language-model worker. Avoid loading the tower twice here.
        atom_config.multimodal_config = None
        hf = (
            getattr(atom_config.hf_config, "text_config", None) or atom_config.hf_config
        )
        packed = qwen4_exp_packed_modules_mapping(
            getattr(model_cls, "packed_modules_mapping", {}),
            int(hf.split_ngram_parts),
        )
        atom_config.quant_config.remap_layer_name(
            atom_config.hf_config,
            packed_modules_mapping=packed,
            # The draft modules themselves are named mtp.*. Rewriting their
            # quant exclusions to model.* makes FP8-disabled checkpoint
            # layers miss the exclusion and load BF16 weights as FP8.
            weights_mapper=(
                None
                if is_mtp
                else WeightsMapper(
                    orig_to_new_prefix={"model.language_model.": "model."}
                )
            ),
            quant_exclude_name_mapping=getattr(
                model_cls, "quant_exclude_name_mapping", {}
            ),
        )
    else:
        atom_config.quant_config.remap_layer_name(
            atom_config.hf_config,
            packed_modules_mapping=getattr(model_cls, "packed_modules_mapping", {}),
            quant_exclude_name_mapping=getattr(
                model_cls, "quant_exclude_name_mapping", {}
            ),
        )

    set_attn_cls()
    if model_arch == "GlmMoeDsaForCausalLM":
        from atom.plugin.rtpllm.attention_backend import (
            apply_attention_mla_rtpllm_patch,
        )

        apply_attention_mla_rtpllm_patch()

    # init aiter dist for using aiter custom collective ops
    init_aiter_dist(config=atom_config)

    return _instantiate_prepared_model(config, atom_config, model_cls)


def prepare_model(config: Any, engine: str):
    """
    Prepare ATOM model for plugin mode upper frameworks.
    """
    logger.info(f"Prepare model for plugin mode, the upper engine is {engine}")

    _set_framework_backbone(engine)
    from atom import extensions

    extensions.load_extensions()

    if not (is_sglang() or is_rtpllm()):
        raise ValueError(
            f"prepare_model does not support engine {engine!r} "
            f"with config type {type(config)}"
        )

    if is_sglang():
        from atom.plugin.sglang.register import _scope_sglang_compile_cache

        _scope_sglang_compile_cache()

    # import here to avoid partial initialization
    from atom.plugin.config import generate_atom_config_for_plugin_mode

    from .register import (
        _ATOM_SUPPORTED_MODELS,
        init_aiter_dist,
        # register_ops_to_vllm,
        register_ops_to_sglang,
        set_attn_cls,
    )

    atom_config = generate_atom_config_for_plugin_mode(config)

    if not hasattr(atom_config.hf_config, "architectures"):
        raise ValueError("Failed to parse model architectures from HF config")
    model_arch = atom_config.hf_config.architectures[0]

    if model_arch not in _ATOM_SUPPORTED_MODELS:
        supported_archs = list(_ATOM_SUPPORTED_MODELS.keys())
        raise ValueError(
            f"ATOM does not support the required model architecture: {model_arch}. "
            f"For now supported model architectures: {supported_archs}"
        )

    model_cls = _ATOM_SUPPORTED_MODELS[model_arch]
    logger.info(f"ATOM model class for {model_arch} is {model_cls}")

    if is_rtpllm():
        return _prepare_model_atom_rtpllm(
            config,
            atom_config,
            model_arch,
            model_cls,
            set_attn_cls,
            init_aiter_dist,
        )

    if is_sglang():
        return _prepare_model_atom_sglang(
            config,
            atom_config,
            model_arch,
            model_cls,
            register_ops_to_sglang,
            set_attn_cls,
            init_aiter_dist,
        )

    raise ValueError(f"prepare_model does not support engine {engine!r}")


def resolve_extension_model_installer(atom_config) -> str | None:
    """Return the extension-registered ``mono_decode_installers[arch]`` qualname
    for ``atom_config``, or ``None`` when no extension installer applies."""
    from atom import extensions

    if not extensions.loaded_extensions():
        return None
    arches = atom_config.hf_config.architectures
    if not arches:
        return None
    from atom.models.registry import (
        _BUILTIN_MONO_DECODE_INSTALLERS,
        mono_decode_installers,
    )

    arch = arches[0]
    installer = mono_decode_installers.get(arch)
    if installer is None or installer == _BUILTIN_MONO_DECODE_INSTALLERS.get(arch):
        return None
    return installer


def install_extension_model(
    model,
    atom_config,
    *,
    drafter=None,
    metadata_builder=None,
    allow_replace: bool = True,
):
    """Run an extension-installed ``mono_decode_installers[arch]`` hook after
    weights load in plugin mode (vLLM / SGLang / RTP-LLM).

    No-op when no extension is loaded or when the architecture still points at
    ATOM's built-in native installer. When ``allow_replace`` is False (a
    wrapper whose forward runs directly on an inner module rather than the
    returned object), refuses at startup if an extension installer returns a
    replacement instance.
    """
    installer = resolve_extension_model_installer(atom_config)
    if installer is None:
        return model
    from atom.utils import resolve_obj_by_qualname

    installed = resolve_obj_by_qualname(installer)(
        model,
        atom_config,
        drafter,
        metadata_builder=metadata_builder,
    )
    if not allow_replace and installed is not model:
        arch = atom_config.hf_config.architectures[0]
        raise RuntimeError(
            f"Plugin wrapper for {arch} cannot replace its model instance "
            f"with the object returned by extension installer {installer!r}"
        )
    return installed


def load_and_install_model_in_plugin_mode(
    model,
    atom_config,
    *,
    install_target=None,
    is_draft: bool = False,
    drafter=None,
    metadata_builder=None,
    allow_replace: bool = True,
    install_context=None,
    **load_kwargs,
):
    """Load weights through ``load_model_in_plugin_mode`` and, for non-draft
    target models, run any extension-registered ``mono_decode_installers[arch]``
    hook on ``install_target`` (defaults to ``model``).

    When ``install_context`` (a 0-arg context manager factory) is provided and
    an extension installer resolves, it wraps only the installer call so the
    flag-off weight-loading path stays unchanged.

    Returns ``(loaded_weights_record, installed_target)``.
    """
    from atom.model_loader.loader import load_model_in_plugin_mode

    loaded = load_model_in_plugin_mode(model=model, config=atom_config, **load_kwargs)
    target = model if install_target is None else install_target
    if is_draft or resolve_extension_model_installer(atom_config) is None:
        return loaded, target
    if install_context is not None:
        with install_context():
            installed = install_extension_model(
                target,
                atom_config,
                drafter=drafter,
                metadata_builder=metadata_builder,
                allow_replace=allow_replace,
            )
    else:
        installed = install_extension_model(
            target,
            atom_config,
            drafter=drafter,
            metadata_builder=metadata_builder,
            allow_replace=allow_replace,
        )
    return loaded, installed
