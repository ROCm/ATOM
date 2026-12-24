import hashlib
import logging

import torch
from transformers import AutoConfig, PretrainedConfig

from atom import extensions
from atom.plugin.prepare import _set_framework_backbone
from atom.plugin.vllm.dflash2_target import register_dflash2_target_interface
from atom.plugin.vllm.spec_decode_patch import apply_vllm_spec_decode_patch
from atom.spec_decode.dflash2_contract import DRAFT_ARCHITECTURE as DFLASH2_ARCHITECTURE
from atom.utils import envs

register_dflash2_target_interface()

logger = logging.getLogger("atom")

# this flag is used to enable the vllm plugin mode
disable_vllm_plugin = envs.ATOM_DISABLE_VLLM_PLUGIN

# those 2 models are covering most of dense and moe models
ATOM_CAUSAL_LM_MODEL_WRAPPER = "atom.plugin.vllm.model_wrapper:ATOMForCausalLM"
ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER = "atom.plugin.vllm.model_wrapper:ATOMMoEForCausalLM"

# when register new model to vllm, add here
# Keys is from hf config arch name
_VLLM_MODEL_REGISTRY_OVERRIDES: dict[str, str] = {
    "LlamaForCausalLM": ATOM_CAUSAL_LM_MODEL_WRAPPER,
    "Qwen3ForCausalLM": ATOM_CAUSAL_LM_MODEL_WRAPPER,
    "Qwen3MoeForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "GptOssForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepseekV3ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepseekV32ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Glm4MoeForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "GlmMoeDsaForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepSeekMTPModel": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    # vLLM 0.29 renamed the MTP draft arch of DSA targets (deepseek_v32,
    # glm_moe_dsa); it is the same draft block as DeepSeekMTPModel.
    "DeepseekV32MTPModel": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepSeekV4MTPModel": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Glm4MoeMTPModel": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Glm5NextMTPModel": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Qwen3NextForCausalLM": "atom.plugin.vllm.models.qwen3_next:Qwen3NextForCausalLMVllm",
    "Qwen3NextMTP": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Qwen3_5ForConditionalGeneration": "atom.plugin.vllm.models.qwen3_5:Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration": "atom.plugin.vllm.models.qwen3_5:Qwen3_5MoeForConditionalGeneration",
    DFLASH2_ARCHITECTURE: "atom.plugin.vllm.models.dflash2:DFlash2Qwen3ForCausalLM",
    "KimiK25ForConditionalGeneration": "atom.plugin.vllm.models.kimi_k25:KimiK25ForConditionalGeneration",
    "Glm5NextForConditionalGeneration": (
        "atom.plugin.vllm.models.glm5_next:Glm5NextForCausalLMVllm"
    ),
    "KimiK3ForConditionalGeneration": (
        "atom.plugin.vllm.models.kimi_k3:KimiK3ForConditionalGenerationVllm"
    ),
    # vLLM registers this arch too, but only to its NVIDIA implementation.
    "K3DSparkModel": "atom.plugin.vllm.models.kimi_k3_dspark:KimiK3DSparkVllm",
    "MiniMaxM2ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepseekV4ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "DeepseekV41ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "MiniMaxM3SparseForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "MiniMaxM3SparseForConditionalGeneration": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Eagle3LlamaForCausalLM": ATOM_CAUSAL_LM_MODEL_WRAPPER,
    "LlamaForCausalLMEagle3": ATOM_CAUSAL_LM_MODEL_WRAPPER,
    "Eagle3DeepseekV2ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
    "Eagle3DeepseekV3ForCausalLM": ATOM_MOE_CAUSAL_LM_MODEL_WRAPPER,
}


class MiniMaxM3Config(PretrainedConfig):
    """Minimal local config shim for MiniMax-M3 VL checkpoints."""

    model_type = "minimax_m3_vl"
    text_config_override_attrs = {
        "use_index_cache",
        "index_topk_freq",
        "index_topk_pattern",
        "index_skip_topk_offset",
    }

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vision_config: dict | None = None,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = PretrainedConfig(**text_config)

        self.text_config = text_config
        self.vision_config = vision_config
        self.hidden_size = getattr(text_config, "hidden_size", None)

        super().__init__(**kwargs)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name not in self.text_config_override_attrs:
            return
        text_config = self.__dict__.get("text_config")
        if text_config is not None and text_config is not self:
            setattr(text_config, name, value)


class DeepseekV41TextConfig(PretrainedConfig):
    """The ``text_config`` block, as a class that survives serialization.

    ``model_type`` has to be a *class* attribute: ``PretrainedConfig.to_dict``
    ends with ``output["model_type"] = self.__class__.model_type``, so an
    instance attribute is overwritten by the base class's ``""`` on the way
    out. That is what made vLLM's resolved config unnormalizable, which is
    what made ``--hf-overrides`` unreachable for V4.1 -- the bridge read the
    checkpoint off disk instead, and the override was never in that file.

    Naming the type also makes ``transformers`` run its RoPE back-compat on
    this class, which logs once per config load:

        DeepseekV41TextConfig got `key=rope_scaling` in kwargs but hasn't set
        it as attribute.

    Cosmetic -- ``rope_scaling`` arrives intact, and the normalized config is
    byte-identical either way. Declaring ``rope_parameters`` on the class is
    what the message asks for and what ``configuration_utils.py``'s
    ``hasattr`` test reads, but it does not silence this; the construction
    that warns is not the one this shim makes, and chasing it was not worth
    more than the three attempts it got. Left as noise rather than papered
    over with a change that does not do what its comment would claim.
    """

    model_type = "deepseek_v41_text"


def _text_config_from_dict(values: dict) -> PretrainedConfig:
    """Build a text config out of a checkpoint's nested ``text_config`` block.

    Assigned after construction rather than passed as keyword arguments:
    ``PretrainedConfig.__post_init__`` standardizes RoPE parameters, and that
    reads ``max_position_embeddings`` off the instance before the base
    initializer has assigned the keywords it was handed. A checkpoint that
    declares both -- DeepSeek-V4.1 declares ``rope_scaling`` with a YaRN factor
    -- therefore raises out of `transformers` before vLLM ever builds its
    ``ModelConfig``. Setting the fields afterwards standardizes RoPE off a
    fully populated object.
    """
    config = DeepseekV41TextConfig()
    for name, value in values.items():
        setattr(config, name, value)
    return config


class DeepseekV41Config(PretrainedConfig):
    """Minimal local config shim for DeepSeek-V4.1 checkpoints.

    ``transformers`` does not know the ``deepseek_v41`` model type, so vLLM's
    ``AutoConfig.from_pretrained`` on the checkpoint raises before the ATOM
    platform is ever consulted. Registering this shim lets vLLM build its
    ``ModelConfig``; ATOM itself never reads it -- the plugin's V4.1 bridge
    goes back to ``atom.config.get_hf_config`` for the normalized
    ``DeepseekV41TextConfig`` the runtime model expects.

    The checkpoint nests every text hyperparameter under ``text_config``, so
    expose it under the attribute name ``PretrainedConfig.get_text_config``
    looks for; that is how vLLM finds ``hidden_size``, ``num_hidden_layers``
    and friends.
    """

    model_type = "deepseek_v41"

    def __init__(
        self,
        text_config: dict | PretrainedConfig | None = None,
        vision_config: dict | None = None,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = _text_config_from_dict(text_config)

        self.text_config = text_config
        self.vision_config = vision_config
        self.hidden_size = getattr(text_config, "hidden_size", None)

        super().__init__(**kwargs)


def _set_plugin_mode() -> None:
    _set_framework_backbone("vllm")


def _register_hf_configs() -> None:
    for config_cls in (MiniMaxM3Config, DeepseekV41Config):
        try:
            AutoConfig.register(config_cls.model_type, config_cls)
        except ValueError as exc:
            if "already used by a Transformers config" not in str(exc):
                raise

    # GLM-5.3-Flash: vLLM reads the config itself but sizes the MLA cache at
    # 512 per token, where ATOM's NoPE-padded entry is 576.
    from atom.plugin.vllm.glm5_next_mla_head_size import (
        install_glm5_next_mla_head_size_patch,
    )

    install_glm5_next_mla_head_size_patch()


def _register_mxfp8_quantization_config() -> None:
    """Let ATOM-owned MXFP8 checkpoints pass vLLM config validation.

    vLLM uses the same name, "mxfp8", for an online-quant shorthand. MiniMax-M3
    MXFP8 checkpoints store "quant_method": "mxfp8" in config.json, and ATOM
    parses/loads those weights itself. Registering this no-op config prevents
    vLLM from routing the checkpoint config through OnlineQuantizationConfig.
    """
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )

    @register_quantization_config("mxfp8")
    class AtomMxfp8Config(QuantizationConfig):
        @classmethod
        def from_config(cls, config):
            return cls()

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @classmethod
        def get_name(cls):
            return "mxfp8"

        @classmethod
        def get_supported_act_dtypes(cls) -> list[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return []

        def get_quant_method(
            self, layer: torch.nn.Module, prefix: str
        ) -> QuantizeMethodBase | None:
            return None


_DUMMY_RUN_COVERAGE_LOGGED = False


def _install_shared_vllm_patches() -> None:
    """The patches both registration hooks need, installed from either.

    Both hooks run them because neither is guaranteed to: vLLM resolves the
    platform class from inside its own ``import vllm``, so ``register_platform``
    can be swallowed whole and its coverage line never printed -- which is how
    the dummy-run marking once covered nothing while the synthetic batches went
    on taking real STATE slots. Every one of these is idempotent, so installing
    twice costs nothing.

    Kept in one function because it was two pasted copies, which drifted: the
    coverage line was logged from both, so a normal run reported it twice. It is
    logged here only by the call that installs something.
    """
    from atom.plugin.vllm.deepseek_v4_prefix_patch import (
        apply_vllm_v4_block_reuse_patch,
        apply_vllm_v4_profile_cache_patch,
    )
    from atom.plugin.vllm.dflash2_input_processor import (
        apply_vllm_dflash2_input_processor_patch,
    )
    from atom.plugin.vllm.vllm_runtime import apply_vllm_dummy_run_patch

    apply_vllm_v4_block_reuse_patch()
    apply_vllm_dflash2_input_processor_patch()
    # Unconditionally, not from whoever registers a proxy layer. It was
    # installed from V4's registration, so V4.1 -- which registers its own
    # layer -- never got it, and the flag its bind reads never left a default
    # that did not exist until this week. That is the third V4 guard V4.1
    # missed for being opt-in (markers, attributes, now an installer), so this
    # one stops being opt-in: `_mark_v4_proxy_cache_mode` only touches layers
    # carrying `_atom_v4_proxy_layer`, which makes it a no-op everywhere else.
    apply_vllm_v4_profile_cache_patch()

    # Which forwards are vLLM's own, for a model that keeps per-request state.
    global _DUMMY_RUN_COVERAGE_LOGGED
    covered = apply_vllm_dummy_run_patch()
    if not covered:
        # Said out loud, every time. Covering nothing is the failure this count
        # exists to expose -- synthetic batches then take the STATE slots real
        # requests hold -- and logging only the good case trades a misleading
        # number for an ambiguous silence: "did not install" and "installed,
        # and this is the second call" read identically when neither prints.
        logger.warning(
            "ATOM plugin: dummy-run marking covers no runner class; vLLM's "
            "synthetic batches will not be recognised as synthetic"
        )
    elif not _DUMMY_RUN_COVERAGE_LOGGED:
        _DUMMY_RUN_COVERAGE_LOGGED = True
        logger.info(
            "ATOM plugin: dummy-run marking covers %d runner class(es)", covered
        )


def register_platform() -> str | None:

    if disable_vllm_plugin:
        # return None instead of error because the flag can be used to
        # run pure vllm mode without ATOM plugin
        logger.info("Disable ATOM OOT plugin platforms")
        return None

    from atom.plugin.vllm.rocm_dcp_full_graph_patch import (
        apply_vllm_rocm_dcp_full_graph_patch,
    )

    apply_vllm_rocm_dcp_full_graph_patch()

    # aiter's custom all-reduce needs vLLM's rendezvous to stay on a TCPStore.
    from atom.plugin.vllm.dist_store_patch import apply_vllm_tcp_store_patch

    apply_vllm_tcp_store_patch()

    # Do not call _set_plugin_mode() here. SGLang (and other stacks) discover
    # vllm.platform_plugins and would set atom's backbone to "vllm" before
    # importing SGLang plugin modules — then atom.models.qwen3_5's ``if is_vllm():``
    # branch runs and requires vllm.model_executor.models.qwen3_5, which may be
    # absent. Backbone is set in register_model() for real vLLM runs.

    _register_hf_configs()
    _register_mxfp8_quantization_config()
    # DeepSeek-V4's packed proxy arena cannot immediately recycle block ids;
    # install the targeted scheduler-side queue-order compatibility patch before
    # any KVCacheManager is constructed.
    _install_shared_vllm_patches()

    _register_kv_connectors()

    # return the ATOM platform to vllm
    return "atom.plugin.vllm.platform.ATOMPlatform"


def _register_kv_connectors() -> None:
    """Expose ATOM's byte-level LMCache offload to vLLM's connector factory.

    Convenience only. vLLM validates ``kv_transfer_config`` while building
    VllmConfig, which happens BEFORE platform plugins are invoked, so a run
    that names the connector by bare name fails config validation before this
    ever runs. The supported way to select it is vLLM's out-of-tree entry
    point, which takes priority over the registry and needs no registration:

        --kv-transfer-config '{"kv_connector": "AtomLMCacheOffloadConnector",
          "kv_connector_module_path": "atom.plugin.vllm.kv_transfer.connector",
          "kv_role": "kv_both"}'

    Registered by module path so importing the plugin does not drag in the
    offload stack (and LMCache) for every run.
    """
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    name = "AtomLMCacheOffloadConnector"
    if name in getattr(KVConnectorFactory, "_registry", {}):
        return
    KVConnectorFactory.register_connector(
        name,
        "atom.plugin.vllm.kv_transfer.connector",
        name,
    )
    logger.info("Registered ATOM KV connector: %s", name)


def _patch_vllm_attention_process_weights_after_loading(attention) -> None:
    orig = attention.process_weights_after_loading

    if getattr(orig, "_atom_default_act_dtype_patched", False):
        return

    try:
        import inspect

        sig = inspect.signature(orig)
        act_dtype_param = sig.parameters.get("act_dtype")
        if (
            act_dtype_param is not None
            and act_dtype_param.default is not inspect._empty
        ):
            return
    except Exception:
        pass

    import functools

    @functools.wraps(orig)
    def wrapped(self, act_dtype: "torch.dtype" = torch.bfloat16):
        return orig(self, act_dtype)

    wrapped._atom_default_act_dtype_patched = True
    attention.process_weights_after_loading = wrapped


def _patch_vllm_harmony_parser_manager() -> None:
    """Restore vLLM's documented Harmony parser selection contract."""
    try:
        from vllm.parser import ParserManager
        from vllm.parser.harmony import HarmonyParser
    except ImportError:
        return

    original = ParserManager.get_parser.__func__
    if getattr(original, "_atom_harmony_parser_patched", False):
        return

    # Do nothing after upstream fixes the early return for is_harmony=True.
    try:
        if original(ParserManager, is_harmony=True) is not None:
            return
    except TypeError:
        return

    def get_parser(
        cls,
        tool_parser_name=None,
        reasoning_parser_name=None,
        enable_auto_tools=False,
        model_name=None,
        is_harmony=False,
        **kwargs,
    ):
        # **kwargs forwards parameters this wrapper does not know about.
        # vLLM 0.31 added `tool_strict_level` to ParserManager.get_parser;
        # enumerating the 0.29 parameter list exactly meant the new keyword hit
        # this wrapper instead of the real method and raised TypeError on the
        # serving path, after the model had already loaded. Only `is_harmony`
        # is read here, so everything else can pass straight through and the
        # next added parameter will not break the patch.
        parser_cls = original(
            cls,
            tool_parser_name=tool_parser_name,
            reasoning_parser_name=reasoning_parser_name,
            enable_auto_tools=enable_auto_tools,
            model_name=model_name,
            is_harmony=is_harmony,
            **kwargs,
        )
        if parser_cls is not None or not is_harmony:
            return parser_cls

        from vllm.reasoning.gptoss_reasoning_parser import GptOssReasoningParser

        HarmonyParser.reasoning_parser_cls = GptOssReasoningParser
        HarmonyParser.tool_parser_cls = None
        return HarmonyParser

    get_parser._atom_harmony_parser_patched = True
    ParserManager.get_parser = classmethod(get_parser)


_PATCHED_VLLM_HASH_CLS: type | None = None


def _install_vllm_compile_hash_patch() -> None:
    """Fold ``atom.extensions.compile_cache_key()`` into ``VllmConfig.compute_hash``
    without modifying vLLM's source. Installed only when at least one extension
    loaded, so flag-off runs leave ``VllmConfig`` untouched."""
    global _PATCHED_VLLM_HASH_CLS
    from functools import wraps

    from vllm.config import VllmConfig

    if _PATCHED_VLLM_HASH_CLS is VllmConfig:
        return

    original_compute_hash = VllmConfig.compute_hash

    @wraps(original_compute_hash)
    def compute_hash_with_extensions(self, *args, **kwargs) -> str:
        base_hash = original_compute_hash(self, *args, **kwargs)
        ext_key = extensions.compile_cache_key()
        return hashlib.md5(
            str((base_hash, ("extensions", ext_key))).encode(),
            usedforsecurity=False,
        ).hexdigest()[:10]

    VllmConfig.compute_hash = compute_hash_with_extensions
    _PATCHED_VLLM_HASH_CLS = VllmConfig


def register_model() -> None:
    if disable_vllm_plugin:
        logger.info("Disable ATOM model register")
        return

    _set_plugin_mode()
    extensions.load_extensions()
    if extensions.loaded_extensions():
        _install_vllm_compile_hash_patch()
    # Before anything imports vllm.models.kimi_k3: its KDA kernels name an
    # autotune key that is not an argument, which Triton 3.8 rejects at import.
    # vLLM's model-inspection subprocess runs this hook too.
    from atom.plugin.vllm.kimi_k3_kda_autotune_patch import (
        apply_vllm_kimi_k3_kda_autotune_patch,
    )

    apply_vllm_kimi_k3_kda_autotune_patch()
    # The general-plugin hook runs in the EngineCore process that owns the
    # scheduler/KVCacheManager; install these here as well as in the platform
    # hook, which vLLM does not always reach.
    _install_shared_vllm_patches()

    # DeepSeek-V4.1 needs its CSA2 STATE tail withheld from the block pool
    # before EngineCore sizes the KV cache. This hook is the only one that is
    # reliably reached: vLLM resolves the platform class from inside its own
    # ``import vllm``, so ``register_platform`` -- and with it
    # ``ATOMPlatform.check_and_update_config`` -- can fail on a partially
    # initialized ``vllm`` package and be swallowed, leaving the stock ROCm
    # platform in place. Installing is a no-op for every other model:
    # ``deepseek_v41_state_reserve_blocks`` returns 0 unless the config it is
    # handed is V4.1's.
    from atom.plugin.vllm.deepseek_v41_state_reserve_patch import (
        apply_vllm_v41_state_reserve_patch,
    )

    apply_vllm_v41_state_reserve_patch()

    # Same install site and reason as the state-reserve patch above. Prefill
    # chunks end on the checkpoints through the checkpoint scheduler's own
    # split (`apply_vllm_v41_prefix_install` below).
    from atom.plugin.vllm.scheduler import apply_vllm_v41_local_hit_cap_patch

    apply_vllm_v41_local_hit_cap_patch()

    # vLLM auto-enables the breakable cudagraph for V4 while building
    # VllmConfig, which happens after this hook in every process.
    from atom.plugin.vllm.deepseek_v4_cudagraph_patch import (
        apply_vllm_v4_breakable_cudagraph_opt_out,
        apply_vllm_v4_prefill_not_uniform_patch,
    )

    apply_vllm_v4_breakable_cudagraph_opt_out()
    # V1 dispatches the FULL decode graph on shape alone; for ATOM's V4 a step
    # with a still-prefilling row is not a uniform decode.
    apply_vllm_v4_prefill_not_uniform_patch()

    # DeepSeek-V4: real per-block pricing with a withheld slot tail, and prefix
    # hits restored from vLLM-managed state checkpoints. Lives here rather than in
    # ATOMPlatform because this hook is always reached, in EngineCore and in
    # every worker: vLLM resolves the platform class from inside its own
    # ``import vllm``, so ``register_platform`` can fail on a partially
    # initialized ``vllm`` package and be swallowed. A no-op for every other model.
    from atom.plugin.vllm.deepseek_v4_state_checkpoint import (
        apply_vllm_v4_prefix_install,
    )

    apply_vllm_v4_prefix_install()

    # The V4.1 adapter for the PAGE-backed checkpoint mechanism. EngineCore
    # sizes the pool through its `get_kv_cache_configs` hook, so it has to be
    # installed there as well as in the workers. Inert for every other model,
    # and for V4.1 until prefix caching is on.
    from atom.plugin.vllm.deepseek_v41_state_checkpoint import (
        apply_vllm_v41_prefix_install,
    )

    apply_vllm_v41_prefix_install()

    from atom.plugin.vllm.gdn_backend import register_gdn_attention_backend

    register_gdn_attention_backend()
    _patch_vllm_harmony_parser_manager()

    import vllm.model_executor.models.registry as vllm_model_registry

    any_updated = False
    for arch, qual in _VLLM_MODEL_REGISTRY_OVERRIDES.items():
        module_name, class_name = qual.split(":", 1)
        existing = vllm_model_registry.ModelRegistry.models.get(arch)
        if existing is not None:
            # If already overridden to the same target, skip re-registering.
            if (
                getattr(existing, "module_name", None) == module_name
                and getattr(existing, "class_name", None) == class_name
            ):
                continue

        logger.info(f"Register model {arch} to vLLM with {qual}")
        vllm_model_registry.ModelRegistry.register_model(arch, qual)
        any_updated = True

    # clear lru cache
    if any_updated:
        vllm_model_registry._try_load_model_cls.cache_clear()
        vllm_model_registry._try_inspect_model_cls.cache_clear()

    # vLLM rejects Kimi-K3 DSpark under DCP while validating the speculative
    # config. That validation runs later than this hook but earlier than any
    # model is built, and unlike register_platform -- which vLLM invokes from
    # inside its own import -- here vllm.engine is safe to import.
    from atom.plugin.vllm.dspark_dcp_patch import (
        apply_vllm_dspark_dcp_config_patch,
    )

    apply_vllm_dspark_dcp_config_patch()

    # patch attention process weights after loading
    # to avoid the specific handle in ATOM loader
    try:
        from vllm.attention.layer import Attention, MLAAttention
    except ImportError:
        from vllm.model_executor.layers.attention import Attention, MLAAttention

    _patch_vllm_attention_process_weights_after_loading(Attention)
    _patch_vllm_attention_process_weights_after_loading(MLAAttention)
    # vLLM's speculative decoder keeps an allow-list of attention metadata
    # classes. ATOM-vLLM uses its own metadata classes after attention
    # isolation, so extend that allow-list before MTP/Eagle proposal runs.
    apply_vllm_spec_decode_patch()

    # vLLM 0.26 profiles CUDA graph memory on ROCm by temporarily capturing
    # and destroying every graph. Skip that pass before it can leave stale
    # AITER graph-owned state.
    from atom.plugin.vllm.cudagraph_memory_profiler_patch import (
        apply_vllm_cudagraph_memory_profiler_patch,
    )

    apply_vllm_cudagraph_memory_profiler_patch()

    # Patch vLLM graph_capture to also enter aiter's ca_comm.capture(),
    # avoiding hipMemcpyAsync in fused_allreduce_rmsnorm when model uses aiter collectives
    from atom.plugin.vllm.graph_capture_patch import apply_graph_capture_patch

    apply_graph_capture_patch()

    # The native MORI MoE path is frontend-agnostic; inject atom-vllm-specific
    # launch-config selection and dispatch-buffer trimming via plugin patches.
    from atom.plugin.vllm.mori_patch import apply_vllm_mori_patch

    apply_vllm_mori_patch()

    from atom.plugin.vllm.qwen35_attention_patch import (
        apply_qwen35_vllm_attention_patch,
    )

    apply_qwen35_vllm_attention_patch()
    # Expose batch-ordered req_ids to ATOM metadata builders so the DeepSeek-V4
    # proxy can key state-slot allocation on the request id (host-resident)
    # instead of a D2H copy of the first block id.
    from atom.plugin.vllm.req_id_passthrough_patch import (
        apply_vllm_req_id_passthrough_patch,
    )

    apply_vllm_req_id_passthrough_patch()
    from atom.plugin.vllm.v41_speculative import (
        patch_v41_speculative_commit,
        patch_v41_speculative_scheduling,
    )

    # The other half of V4.1's tentative speculative step: the builder stages
    # it, this commits the accepted prefix once the sampler has judged it.
    patch_v41_speculative_commit()
    # Runs in the EngineCore process, which is where the scheduler lives.
    patch_v41_speculative_scheduling()
