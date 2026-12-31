# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import enum
import fnmatch
import hashlib
import importlib.util
import logging
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from transformers import AutoConfig, GenerationConfig, PretrainedConfig

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.multi.multi_connector import validate_multi_config
from atom.kv_transfer.disaggregation.pd_producer import pd_producer_configured
from atom.model_engine import per_request_state
from atom.model_engine.capabilities import pcp_group_size_of
from atom.model_engine.mixed_budget import prefill_floor
from atom.model_engine.per_request_state import StateRebuild
from atom.model_engine.prefill_delayer import PREFILL_ADMIT_POLICIES
from atom.model_loader.weight_utils import (
    checkpoint_layer_key,
    unquantized_layer_keys,
)

# plugin-related utilities
from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
    MQA_LOGITS_PRESHUFFLE_ROWS,
    NO_FP4_INDEX_ARCHS,
)
from atom.model_ops.indexer.layout import MFMA, PRESHUFFLE
from atom.mono import polling_env
from atom.plugin import is_plugin_mode, is_vllm
from atom.plugin.config import PluginConfig
from atom.quant_spec import (
    NVFP4_DTYPE,
    LayerQuantConfig,
    get_quant_parser,
)
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    DSPARK_BLOCK_DRAFTER,
    MUSE_DFLASH2_BLOCK_DRAFTER,
)
from atom.spec_decode.dflash2_contract import DRAFT_ARCHITECTURE as DFLASH2_ARCHITECTURE
from atom.spec_decode.dflash2_contract import (
    MLA_GEOMETRY_FIELDS,
    DFlash2Profile,
    dflash2_max_proposals,
    draft_modality_flags,
    is_native_dflash2_draft,
    validate_dflash2_admission,
)
from atom.utils import envs, get_hf_text_config
from atom.utils.distributed.utils import stateless_init_torch_distributed_process_group
from atom.utils.selector import Family, attn_family, has_mla_indexer

if TYPE_CHECKING:
    # Annotation only. Importing AITER here would put a GPU kernel build behind
    # `import atom.config`, which is what `atom.quant_spec` defers on purpose.
    from aiter import QuantType

logger = logging.getLogger("atom")

# `QuantizationConfig.remap_layer_name` runs more than once per process (a
# plugin remaps, then the model constructor again): warn about a routed-expert
# spec no model class claims only the first time.
_UNCLAIMED_ROUTED_EXPERT_SPEC_WARNED = False


@dataclass
class KVCacheTensor:
    """
    A class for specifying how the workers should initialize the KV cache.
    """

    layer_num: int
    k_cache: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    v_cache: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    k_scale: torch.Tensor = None
    v_scale: torch.Tensor = None
    # DSA sparse layers (GLM-5.2 / DeepSeek-V3.2): indexer key cache, block-major.
    # Its per-block shape follows ``--index_cache_dtype``: the FP8 row is
    # ``(num_blocks, block_size, aligned_index_dim)``, while FP4 is the packed
    # E2M1 plane ``(num_blocks, k_tiles, 4, block_size, 16)`` that
    # ``fp4_index_block_shapes`` fixes, paired with ``index_scale`` below.
    # Omitted for non-DSA layers.
    index_cache: torch.Tensor | None = None
    # The e8m0 scale plane paired with ``index_cache`` under
    # ``--index_cache_dtype fp4``, block-major over the same block axis. None on
    # every other layer, FP8 indexers included. The FP4 index region is two
    # planes, not one: a mover that takes ``index_cache`` alone restores keys
    # without their exponents, and every index it computes stays in bounds while
    # doing it. Whatever moves one must move the other.
    index_scale: torch.Tensor | None = None
    # Per-block planes a layer's pages carry beyond the fields above, as
    # ``(role, plane)`` in stored byte order. A layer's configuration and
    # cache formats determine its optional planes, so a position alone does
    # not identify a plane.
    extra_planes: tuple[tuple[str, torch.Tensor], ...] = field(default=(), init=False)
    # ReplaySSM record buffers for linear-attention layers: this layer's slice
    # of the (k, u, g) pools.  None for every other attention type.  Carried
    # here because the layer-id -> linear-attn-index mapping already lives in
    # the builder's `build_kv_cache_tensor`.
    replay_buf_k: torch.Tensor = None
    replay_buf_u: torch.Tensor = None
    replay_buf_g: torch.Tensor = None
    # Flush scratch is local to this layer's pool, not transferred with state.
    replay_flush_arrivals: torch.Tensor = None
    replay_flush_wait: str | None = None
    # True when the tensors above are a hybrid's PER-REQUEST state (GDN/KDA
    # recurrent state) rather than paged KV. Only the GDN and KDA linear-attn
    # forwards set it (`gdn_attn.py`, `kimi_mla_gdn_attn.py`, and the rtpllm/
    # sglang plugin twins); no DeepSeek-V4 path does. They belong
    # in ``kv_cache_data`` -- the linear-attention forward reads them from there
    # -- but are addressed by request slot, so no block-addressed mover may
    # touch them. The dense codec skips them; the state tier reaches the same
    # bytes through ``state_entry_views``.
    per_request_state: bool = False


@dataclass
class KVCacheConfig:
    """
    The KV cache configuration of a model.
    """

    kv_cache_tensors: list[KVCacheTensor]


class CUDAGraphMode(enum.Enum):
    """Constants for the cudagraph mode in CompilationConfig."""

    NONE = 0
    TR_HYBRID = 1
    FULL = 2
    FULL_DECODE_ONLY = (FULL, NONE)
    FULL_AND_TR_HYBRID = (FULL, TR_HYBRID)

    def decode_mode(self) -> "CUDAGraphMode":
        return CUDAGraphMode(self.value[0]) if self.separate_routine() else self

    def mixed_mode(self) -> "CUDAGraphMode":
        return CUDAGraphMode(self.value[1]) if self.separate_routine() else self

    def uses_tr_hybrid(self) -> bool:
        return (
            self.decode_mode() == CUDAGraphMode.TR_HYBRID
            or self.mixed_mode() == CUDAGraphMode.TR_HYBRID
        )

    def max_cudagraph_mode(self) -> "CUDAGraphMode":
        return CUDAGraphMode(max(self.value)) if self.separate_routine() else self

    def has_full_cudagraphs(self) -> bool:
        return self.max_cudagraph_mode() == CUDAGraphMode.FULL

    def separate_routine(self) -> bool:
        return isinstance(self.value, tuple)


class CompilationLevel:
    # constants for the levels of the compilation process
    NO_COMPILATION = 0
    DYNAMO_AS_IS = 1
    DYNAMO_ONCE = 2
    PIECEWISE = 3


@dataclass
class CompilationConfig:
    level: int = 0
    """The level of compilation:

    - 0: no compilation.
    - 1: dynamo as is.
    - 2: dynamo once.
    - 3: piecewise compilation."""
    # use_cudagraph: bool = field(default_factory=lambda: 0)

    use_cudagraph: bool = True

    local_cache_dir: str = field(default=None, init=False)  # type: ignore
    cudagraph_capture_sizes: list[int] | None = None

    cuda_graph_sizes: list[int] = field(default_factory=list)
    """Cuda graph capture sizes
    1. if none provided, then default set to [min(max_num_seqs * 2, 512)]
    2. if one value is provided, then the capture list would follow the
    pattern: [1, 2, 4] + [i for i in range(8, cuda_graph_sizes + 1, 8)]
    3. more than one value (e.g. 1 2 128) is provided, then the capture list
    will follow the provided list."""
    debug_dump_path: str = ""
    """The path to dump the debug information."""

    """custom ops that are disabled"""
    traced_files: set[str] = field(default_factory=set, init=False)

    cache_dir: str = ""

    use_inductor: bool = True

    # CudaGraph compilation
    cudagraph_mode: CUDAGraphMode | None = None
    """
    The mode of the cudagraph:

    - NONE, no cudagraph capture.
    - TR_HYBRID. (default at level 3)
    - FULL.
    - FULL_DECODE_ONLY.
    - FULL_AND_TR_HYBRID.

    TR_HYBRID mode mixes token graphs and request graphs: the compiled forward
    is recorded as a `TokenGraph` per token bucket, breaking only where a split
    op calls an `eager_region`, whose launches depend on host data: it runs
    between the segments -- eagerly, or as a `ReqGraph` where the request
    bucket fixes its launches.

    FULL mode: Capture full cudagraph for all batches. Can be good for small
    models or workloads with small prompts; not supported by many backends.

    FULL_DECODE_ONLY mode: Capture full cudagraph for decode batches only.
    Mixed prefill-decode batches are run without cudagraphs. Can be good for
    decode instances in a P/D setup where prefill is not as important so we
    can save some memory.

    FULL_AND_TR_HYBRID mode: the native runner records it as TR_HYBRID --
    decode replays token graphs too, not a full graph (`_tr_hybrid_active`).

    Note that the cudagraph logic is generally orthogonal to the
    compilation logic: full cudagraphs and token graphs are recorded with and
    without compilation; piecewise compilation (level=PIECEWISE and non-empty
    splitting_ops) only decides where the compiled pieces split.

    Warning: This flag is new and subject to change in addition
    more modes may be added.
    """

    compilation_time: float = field(default=0.0, init=False)

    splitting_ops: list[str] | None = None
    """A list of ops to split the full graph into subgraphs, used in piecewise
    compilation."""

    # splitting_ops: Optional[list[str]] = field(default_factory=list)

    cudagraph_copy_inputs: bool = False
    """Whether to copy input tensors for
    cudagraph. If the caller can guarantee that the same input buffers
    are always used, it can set this to False. Otherwise, it should
    set this to True, and the compiler will copy the input to an
    internally managed buffer. Default is False.
    Note that this flag is only effective at level 3, whenever cudagraph_mode
    is not NONE (`VllmBackend`).
    """

    inductor_compile_config: dict = field(default_factory=dict)
    """Additional configurations for inductor.
    - None: use default configurations."""

    compile_sizes: list[int | str] | None = None
    """Sizes to compile for inductor. In addition
    to integers, it also supports "cudagraph_capture_sizes" to
    specify the sizes for cudagraph capture."""

    static_forward_context: dict[str, Any] = field(default_factory=dict, init=False)

    def init_with_cudagraph_sizes(self) -> None:
        """To complete the initialization of config,
        we need to know the cudagraph sizes."""
        computed_compile_sizes = []
        if self.compile_sizes is not None:
            # de-duplicate the sizes provided by the config
            self.compile_sizes = list(set(self.compile_sizes))
            for x in self.compile_sizes:
                if isinstance(x, str):
                    assert x == "cudagraph_capture_sizes", (
                        "Unrecognized size type in compile_sizes, "
                        f"expect 'cudagraph_capture_sizes', got {x}"
                    )
                    computed_compile_sizes.extend(self.cudagraph_capture_sizes)
                else:
                    assert isinstance(x, int)
                    computed_compile_sizes.append(x)
        self.compile_sizes = computed_compile_sizes  # type: ignore

    def __post_init__(self):
        if self.level not in {0, 1, 2, 3}:
            raise ValueError("level must in 0-3")
        if not self.cuda_graph_sizes:
            self.cuda_graph_sizes = [512]

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = []
        factors.append(self.level)
        factors.append(self.use_cudagraph)
        factors.append(self.local_cache_dir)
        factors.append(self.cudagraph_capture_sizes)
        factors.append(self.cuda_graph_sizes)
        # Model code reads it at construction (MiniMax-M3 keeps the bf16
        # attention -> o_proj hand-off under TR_HYBRID token graphs).
        factors.append(self.cudagraph_mode)

        return hashlib.sha256(str(factors).encode()).hexdigest()

    def set_splitting_ops_for_v1(self):
        # NOTE: this function needs to be called only when level is
        # CompilationLevel.PIECEWISE
        assert self.level == CompilationLevel.PIECEWISE, (
            "set_splitting_ops_for_v1 should only be called when "
            "level is CompilationLevel.PIECEWISE"
        )

        if self.splitting_ops is None:
            self.splitting_ops = [
                "aiter.unified_attention_with_output",
                "aiter.mla_attention",
                "aiter.atom_vllm_mha_attention",
                "aiter.atom_vllm_mla_attention",
            ]


class QuantizationConfig:
    """Model-wide quantization configuration.

    API:
    - ``get_layer_quant_config(prefix)`` -> :class:`LayerQuantConfig`
    - ``global_quant_config`` property -> :class:`LayerQuantConfig`
    - ``quant_type``, ``quant_dtype``, ``is_dynamic`` convenience properties
    """

    def __init__(
        self,
        config: PretrainedConfig = None,
        online_quant_config: dict | None = None,
        model: str | None = None,
    ):
        # Layers the checkpoint at `model` stores in a plain float dtype.
        self._stored_unquantized = (
            unquantized_layer_keys(model) if model else frozenset()
        )
        if config is None:
            self.torch_dtype = torch.bfloat16
            self.hf_quant_config = None
            self.global_spec: LayerQuantConfig = LayerQuantConfig()
            self.layer_pattern_specs: list[tuple[str, LayerQuantConfig]] = []
            self.routed_expert_spec: LayerQuantConfig | None = None
            self.exclude_layers: list[str] = []
            self.quant_method = ""
            self.online_quant = False
            self.online_quant_config_raw = None
            self.online_global_spec: LayerQuantConfig = LayerQuantConfig()
            self.online_layer_pattern_specs: list[tuple[str, LayerQuantConfig]] = []
            self.online_exclude_layers: list[str] = []
            return

        # Some HF configs set torch_dtype=None; normalize to bf16 default.
        self.torch_dtype = getattr(config, "torch_dtype", None) or torch.bfloat16
        self.hf_quant_config = getattr(config, "quantization_config", None)
        self.routed_expert_spec: LayerQuantConfig | None = None

        if self.hf_quant_config is None:
            self.global_spec = LayerQuantConfig.no_quant(self.torch_dtype)
            self.layer_pattern_specs = []
            self.exclude_layers = []
            self.quant_method = ""
        else:
            self.quant_method = self.hf_quant_config.get("quant_method", "")

        # Online quantization: re-quantize float / FP8 / MXFP4 / MXFP8 / Quark
        # models at load time. For IQ2R only the non-IQ2R layers qualify;
        # should_skip_online_quant keeps the IQ2R experts as they are.
        self.online_quant = False
        self.online_quant_config_raw = online_quant_config
        self.online_global_spec: LayerQuantConfig = LayerQuantConfig()
        self.online_layer_pattern_specs: list[tuple[str, LayerQuantConfig]] = []
        self.online_exclude_layers: list[str] = []
        if online_quant_config and self.quant_method in [
            "",
            "fp8",
            "mxfp4",
            "mxfp8",
            "quark",
            "modelopt",
            "compressed-tensors",
            "iq2r",
        ]:
            self.online_quant = True
            if self.quant_method == "compressed-tensors":
                logger.warning(
                    "Online quant with compressed-tensors is not fully supported. "
                    "Be careful about the online quant config setting when launching "
                    "the server."
                )
            online_parser = get_quant_parser("online_quant")
            online_parsed_quant_config = online_parser.parse(online_quant_config)
            self.online_global_spec = online_parsed_quant_config.global_spec
            self.online_layer_pattern_specs = (
                online_parsed_quant_config.layer_pattern_specs
            )
            self.online_exclude_layers = list(online_parsed_quant_config.exclude_layers)

        if self.quant_method == "":
            return
        # Use the parser registry to build a structured ParsedQuantConfig
        parser = get_quant_parser(self.quant_method)
        parsed_quant_config = parser.parse(self.hf_quant_config)
        self.global_spec = parsed_quant_config.global_spec
        self.layer_pattern_specs = parsed_quant_config.layer_pattern_specs
        self.routed_expert_spec = parsed_quant_config.routed_expert_spec
        self.exclude_layers = list(parsed_quant_config.exclude_layers)
        self._validate_nvfp4_online_quant()

    def _validate_nvfp4_online_quant(self):
        """Reject NVFP4 checkpoint specs when no online config was given.

        NVFP4 runs only after online conversion to MXFP4. This fails while the
        config is parsed, before any layer is built;
        `validate_nvfp4_online_target` checks each NVFP4 layer's target as it
        is built.
        """
        if self.online_quant:
            return
        specs = [self.global_spec, *(spec for _, spec in self.layer_pattern_specs)]
        if any(spec.quant_dtype == NVFP4_DTYPE for spec in specs):
            raise ValueError(
                "The checkpoint has NVFP4 layers, but no online quantization "
                "config was given. NVFP4 weights cannot run directly: pass "
                "--online_quant_config with an mxfp4 target, for example "
                '\'{"global_quant_config": "mxfp4"}\'.'
            )

    @property
    def blockscale_e8m0_scale(self) -> bool:
        """Whether 128x128 FP8 block scales (weight and activation) are E8M0.

        ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE decides when set. Otherwise E8M0 on
        every arch but gfx942, and only for a checkpoint whose scales are
        declared ``scale_fmt: ue8m0`` (DeepSeek-V4): those are powers of two, so
        E8M0 restates them exactly, while an FP32 scale loaded into an E8M0
        parameter would be rounded, altering the weight.
        """
        if envs.is_set("ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE"):
            return envs.ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE
        if (self.hf_quant_config or {}).get("scale_fmt") != "ue8m0":
            return False
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime() != "gfx942"

    # -- typed API (preferred) ----------------------------------------------

    @property
    def global_quant_config(self) -> LayerQuantConfig:
        """Alias for ``global_spec``."""
        return self.global_spec

    def get_layer_quant_config(
        self,
        layer_name: str,
        use_online_quant: bool = False,
        *,
        check_children: bool = False,
    ) -> LayerQuantConfig:
        """Return the :class:`LayerQuantConfig` for *layer_name*.

        Resolution order:
        1. Check exclude list -> ``LayerQuantConfig.no_quant()``.
        2. fnmatch-style pattern match in ``layer_pattern_specs``.
        3. Fall back to ``global_spec``.
        """
        if use_online_quant:
            layer_pattern_specs = self.online_layer_pattern_specs
            global_spec = self.online_global_spec
            exclude_layers = self.online_exclude_layers
        else:
            layer_pattern_specs = self.layer_pattern_specs
            global_spec = self.global_spec
            exclude_layers = self.exclude_layers

        # 1. Exclude list, and (checkpoint specs only) a layer stored
        # unquantized whatever the config's patterns say.
        if self._is_excluded(layer_name, exclude_layers, check_children=check_children):
            return LayerQuantConfig(quant_dtype=self.torch_dtype)
        if (
            not use_online_quant
            and checkpoint_layer_key(layer_name) in self._stored_unquantized
        ):
            return LayerQuantConfig(quant_dtype=self.torch_dtype)

        # 2. Pattern match
        spec = self._pattern_spec(layer_name, layer_pattern_specs)
        if spec is not None:
            return spec

        # 3. Global default
        return global_spec

    def online_pattern_spec(self, layer_name: str) -> LayerQuantConfig | None:
        """The spec of the online layer pattern that matches *layer_name*, if any."""
        return self._pattern_spec(layer_name, self.online_layer_pattern_specs)

    @staticmethod
    def _pattern_spec(layer_name, layer_pattern_specs):
        for pattern, spec in layer_pattern_specs:
            if "*" not in pattern:
                if layer_name in pattern:
                    return spec
            elif fnmatch.fnmatch(layer_name, pattern):
                return spec
        return None

    # -- convenience properties (delegate to global_spec) ---------------------

    @property
    def quant_type(self) -> "QuantType":
        return self.global_spec.quant_type

    @property
    def quant_dtype(self) -> torch.dtype | str:
        return self.global_spec.quant_dtype

    @property
    def is_dynamic(self) -> bool:
        return self.global_spec.is_dynamic

    # -- other methods ------------------------------------------------------

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = []
        factors.append(self.global_spec)
        factors.append(self.layer_pattern_specs)
        factors.append(self.exclude_layers)
        if self.online_quant:
            factors.append(self.online_layer_pattern_specs)
            factors.append(self.online_global_spec)
            factors.append(self.online_exclude_layers)
        hash_value = hashlib.sha256(str(factors).encode()).hexdigest()
        return hash_value

    def get_name(self):
        """Returns the quantization method name."""
        return self.quant_method

    # -- internal helpers ---------------------------------------------------

    def _is_excluded(
        self,
        layer_name: str,
        exclude_layers: list[str] | None = None,
        *,
        check_children: bool = False,
    ) -> bool:
        if exclude_layers is None:
            exclude_layers = self.exclude_layers
        if layer_name is None or not exclude_layers:
            return False
        prefix = layer_name + "."
        for ignore_str in exclude_layers:
            if self._matches_exclude(layer_name, ignore_str):
                return True
            # When check_children is True, also match if any exclude entry
            # is a child of layer_name.  This is needed by container modules
            # like FusedMoE whose prefix (e.g. "mtp.layers.60.mlp.experts")
            # is a parent of the leaf-level exclude entries (e.g.
            # "mtp.layers.60.mlp.experts.0.gate_up_proj").
            if check_children and ignore_str.startswith(prefix):
                return True
        return False

    @staticmethod
    def _matches_exclude(
        layer_name: str, ignore_str: str, check_contains: bool = False
    ) -> bool:
        """Match the target string or regular expression.

        Supports exact match, prefix match (layer under an excluded module),
        fnmatch glob patterns (``*`` / ``?``), and ``re:`` regex patterns.
        """
        if ignore_str.startswith("re:"):
            pattern = ignore_str[3:]
            if re.search(pattern, layer_name):
                return True
        elif "*" in ignore_str or "?" in ignore_str:
            # Glob pattern: match exact or as prefix of deeper sub-modules
            if fnmatch.fnmatch(layer_name, ignore_str):
                return True
            if fnmatch.fnmatch(layer_name, ignore_str + ".*"):
                return True
        elif check_contains:
            return layer_name.lower() in ignore_str.lower()
        else:
            # Exact match or prefix match (e.g. "lm_head" excludes "lm_head.weight")
            if layer_name == ignore_str or layer_name.startswith(ignore_str + "."):
                return True
        return False

    def apply_exclude_name_mapping(self, mapping: dict[str, str]):
        if not mapping or not self.exclude_layers:
            return
        new_excludes = []
        for name in self.exclude_layers:
            for old, new in mapping.items():
                name = name.replace(old, new)
            new_excludes.append(name)
        self.exclude_layers = list(dict.fromkeys(new_excludes))

    def apply_default_exclude_layers(self, excludes: list[str]):
        if not excludes:
            return
        for exclude in excludes:
            if exclude not in self.exclude_layers:
                self.exclude_layers.append(exclude)

    def _install_routed_expert_spec(self, model_class: type | None) -> None:
        """Route the checkpoint's routed-expert spec to ``model_class``'s
        ``routed_expert_quant_pattern``.

        A model class that declares no pattern keeps the global spec for its
        experts, as before the checkpoint's MoE spec was parsed: the spec is
        dropped, with a warning naming the class. Without a model class (the
        SGLang helpers remap names only) the spec is kept for a later call
        that names the class, and nothing is said.
        """
        global _UNCLAIMED_ROUTED_EXPERT_SPEC_WARNED
        if self.routed_expert_spec is None or model_class is None:
            return
        routed_expert_pattern = getattr(
            model_class, "routed_expert_quant_pattern", None
        )
        if routed_expert_pattern is not None:
            self.layer_pattern_specs.append(
                (routed_expert_pattern, self.routed_expert_spec)
            )
        elif not _UNCLAIMED_ROUTED_EXPERT_SPEC_WARNED:
            _UNCLAIMED_ROUTED_EXPERT_SPEC_WARNED = True
            logger.warning(
                "The checkpoint quantizes its routed experts on their own, but "
                "%s declares no routed_expert_quant_pattern: its experts use "
                "the global quantization instead.",
                model_class.__name__,
            )
        self.routed_expert_spec = None

    def remap_layer_name(
        self,
        hf_config: PretrainedConfig,
        packed_modules_mapping: dict | None = None,
        weights_mapper: dict | None = None,
        quant_exclude_name_mapping: dict[str, str] | None = None,
        model_class: type | None = None,
    ):
        model_type = hf_config.model_type
        weights_mapper = weights_mapper or {}
        self._install_routed_expert_spec(model_class)
        self.packed_modules_mapping = (
            packed_modules_mapping if packed_modules_mapping is not None else {}
        )
        # for special models
        if model_type in ("deepseek_mtp", "deepseek_v3", "kimi_k2", "glm_moe_dsa"):
            if hasattr(hf_config, "q_lora_rank") and hf_config.q_lora_rank is not None:
                self.packed_modules_mapping = {
                    "q_a_proj": ("fused_qkv_a_proj", 0),
                    "kv_a_proj_with_mqa": ("fused_qkv_a_proj", 1),
                    "gate_proj": ("gate_up_proj", 0),
                    "up_proj": ("gate_up_proj", 1),
                }
            else:
                self.packed_modules_mapping = {
                    "gate_proj": ("gate_up_proj", 0),
                    "up_proj": ("gate_up_proj", 1),
                }
        elif model_type in ("qwen3_moe", "qwen3_next") and getattr(
            hf_config, "mlp_only_layers", []
        ):
            self.packed_modules_mapping["gate_up_proj"] = ["gate_proj", "up_proj"]

        if weights_mapper:
            self.exclude_layers = [
                weights_mapper._map_name(name) for name in self.exclude_layers
            ]

        # remap
        def _remap_layer_name(name: str) -> list[str]:
            for packed_key, packed_value in self.packed_modules_mapping.items():
                # for self_attn.up_proj and self_attn.gate_up_proj
                # up_proj in gate_up_proj, so add prefix .
                match_key = (
                    packed_key if packed_key.startswith(".") else f".{packed_key}"
                )
                if match_key in name:
                    if isinstance(packed_value, list):
                        # "gate_up_proj" → ["gate_proj", "up_proj"]
                        return [
                            name.replace(packed_key, part, 1) for part in packed_value
                        ]
                    else:
                        # "gate_proj" → ("gate_up_proj", 0)
                        packed_remap_part, _ = packed_value
                        return [name.replace(packed_key, packed_remap_part, 1)]
            return [name]

        new_pattern_specs = []
        for pattern, spec in self.layer_pattern_specs:
            for remapped in _remap_layer_name(pattern):
                new_pattern_specs.append((remapped, spec))
        self.layer_pattern_specs = new_pattern_specs

        new_exclude = []
        for name in self.exclude_layers:
            new_exclude.extend(_remap_layer_name(name))
        self.exclude_layers = list(dict.fromkeys(new_exclude))

        # Both lists have been through the same remap here, which is what makes
        # them comparable; `quant_exclude_name_mapping` below rewrites only the
        # exclude side.
        if self.quant_method == "modelopt":
            self._validate_packed_layer_specs()

        if self.online_quant:
            new_online_pattern_specs = []
            for pattern, spec in self.online_layer_pattern_specs:
                for remapped in _remap_layer_name(pattern):
                    new_online_pattern_specs.append((remapped, spec))
            self.online_layer_pattern_specs = new_online_pattern_specs

            new_online_exclude = []
            for name in self.online_exclude_layers:
                new_online_exclude.extend(_remap_layer_name(name))
            self.online_exclude_layers = list(dict.fromkeys(new_online_exclude))

        # Apply model-declared HF-name to ATOM-path translations for exclude entries.
        # Models that have a mismatch between their HF quant config names and ATOM
        # module paths declare `quant_exclude_name_mapping` as a class attribute.
        if quant_exclude_name_mapping:
            self.apply_exclude_name_mapping(quant_exclude_name_mapping)

    def _validate_packed_layer_specs(self):
        """Reject fused parameters whose source projections disagree.

        ModelOpt records one entry per source projection, while ATOM builds one
        packed parameter per fused name. Siblings that disagree collapse into
        duplicate patterns during the remap above, and `get_layer_quant_config`
        returns whichever comes first -- so a packed (N, K/2) uint8 NVFP4 weight
        can be loaded into an (N, K) fp8 parameter with nothing said.

        A projection absent from the config is deliberately not an error: a
        model's packed mapping lists every projection that *may* fuse, and real
        exports legitimately omit the ones a given layer does not have (M3 has
        `index_q_proj`/`index_k_proj` only on its indexer layers).
        """
        seen: dict[str, LayerQuantConfig] = {}
        for pattern, spec in self.layer_pattern_specs:
            previous = seen.setdefault(pattern, spec)
            if previous != spec:
                raise ValueError(
                    f"Conflicting quantization specs for packed layer {pattern!r}: "
                    f"{previous} vs {spec}. Source projections fused into one ATOM "
                    "parameter must share one spec."
                )
        for pattern in seen:
            # FusedMoE resolves its experts container with check_children=True,
            # so an exclude entry naming one expert de-quantizes all of them.
            if self._is_excluded(pattern, self.exclude_layers, check_children=True):
                raise ValueError(
                    f"Packed layer {pattern!r} is quantized by at least one source "
                    "projection and excluded by another. Exclude all of them or "
                    "none: a partial exclusion de-quantizes the whole fused layer "
                    "to bf16 while the checkpoint still holds packed weights."
                )


def glm5_kpool_block_size(index_kpool: int) -> int:
    """Tokens per KV block that lets GLM-5.3's pooled index cache be exact.

    A block of B tokens needs ``B // index_kpool`` index rows, and that count
    must be a multiple of `MQA_LOGITS_PRESHUFFLE_ROWS`. The smallest B that
    satisfies it is the product, and the smallest is what we want: a larger
    block only adds paging waste, while a smaller one forces the cache to be
    padded back up to one row per token -- which is the whole cost being
    removed here.
    """
    return index_kpool * MQA_LOGITS_PRESHUFFLE_ROWS


def _glm5_next_unsupported_features(config: "Config") -> list[str]:
    """Return parallel modes that do not yet preserve GLM-5.3 k-pool state."""
    unsupported = []
    if config.prefill_context_parallel_size > 1:
        unsupported.append("PCP")
    if config.decode_context_parallel_size > 1:
        unsupported.append("DCP")
    if config.enable_tbo or config.enable_tbo_decode:
        unsupported.append("TBO")
    return unsupported


_CONFIG_REGISTRY: dict[str, str] = {
    "deepseek_v32": "deepseek_v3",
    "deepseek_v4": "deepseek_v3",  # V4 reuses V3 schema; V4-specific fields
    # (compress_ratios, num_hash_layers, hc_mult, swiglu_limit, ...) flow
    # through as extra config attrs and are read in DeepseekV4Args.from_hf_config.
    "glm_moe_dsa": "deepseek_v3",  # GLM 5.0 MoE, structure similar to DeepSeek v3.2
    "kimi_k2": "deepseek_v3",
    "qwen3_next": "qwen3_next",
}


# model_types that exist only as speculative-draft checkpoints. transformers
# has no config class for them, so AutoConfig.from_pretrained raises; load them
# as a bare PretrainedConfig instead (see get_hf_config).
_PLAIN_CONFIG_MODEL_TYPES: frozenset[str] = frozenset({"k3_dspark"})

# a checkpoint architecture that is another's model under a new name: loaded
# as that one (``get_hf_config``), so every table keyed by architecture holds
# one entry for both
ARCH_ALIASES: dict[str, str] = {
    "KimiK31ForConditionalGeneration": "KimiK3ForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
}

# likewise the model_types of a multimodal checkpoint, its own and its
# sub-configs' (``_load_hf_config``); a text-only root is not loaded by alias
MODEL_TYPE_ALIASES: dict[str, str] = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
}
_SUB_CONFIG_KEYS = ("text_config", "vision_config")

_MULTIMODAL_MODEL_TYPES: dict[str, str] = {
    # Maps multimodal model_type -> key in config_dict for the text sub-config
    "kimi_k3": "text_config",
    "kimi_k31": "text_config",
    "kimi_k25": "text_config",
    "qwen3_5": "text_config",
    "qwen3_5_moe": "text_config",
    "mistral3": "text_config",
    "glm5_next": "text_config",  # GLM-5.3-Flash: text-only hybrid KDA/DSA runtime
    "qwen4_exp": "text_config",
    "muse_spark": "text_config",  # Muse Spark Open: served text-only
}

# Text sub-config model_types that this image's transformers has no class for.
# Loaded as a bare PretrainedConfig; the ATOM model normalizes the aliases it
# needs at construction time.
_PLAIN_TEXT_CONFIG_MODEL_TYPES: frozenset[str] = frozenset(
    {"kimi_linear", "glm5_next_text", "qwen4_exp_text", "muse_spark_text"}
)

# multimodal models fully supported by plugin mode
_PLUGIN_SUPPORTED_MULTIMODAL_MODELS: set[str] = {
    "kimi_k25",
    "kimi_k3",
    "qwen3_5",
    "qwen3_5_moe",
}


def flatten_dsa_config(hf_config) -> None:
    """Publish a nested ``dsa_config`` as the flat fields the shared DSA code
    reads: its ``index_*`` entries (``index_num_heads`` as ``index_n_heads``)
    and the zero-based ``dsa_layer_indices`` of its one-based ``dsa_layers``.
    Done before the attention backend is chosen, which keys on ``index_topk``."""
    dsa = getattr(hf_config, "dsa_config", None)
    if not dsa:
        return
    for name, value in dsa.items():
        if name != "dsa_layers":
            dest = "index_n_heads" if name == "index_num_heads" else name
            setattr(hf_config, dest, value)
    hf_config.dsa_layer_indices = tuple(sorted(i - 1 for i in dsa["dsa_layers"]))


# The DSpark fields a speculators checkpoint keeps at its top level, carried
# onto the flat config as they are.
_SPECULATORS_DSPARK_FIELDS = (
    "mask_token_id",
    "markov_rank",
    "markov_head_type",
    "block_size",
    "draft_vocab_size",
    "target_hidden_size",
    "sample_from_anchor",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "dtype",
)


def flatten_speculators_dspark_config(config_dict: dict) -> PretrainedConfig:
    """A speculators DSpark draft config (``speculators_model_type: dspark``,
    e.g. ``Inferact/Kimi-K3.1-Pro-DSpark``) as the flat config a standalone
    draft reads.

    The layer geometry sits under ``transformer_layer_config`` and the DSpark
    fields at the top. ``aux_hidden_state_layer_ids`` count the embedding as
    hidden state 0, so the target layer whose output is tapped is one less
    (vLLM's ``update_dspark``). Not left to ``AutoConfig``: the checkpoint's
    ``auto_map`` config class imports the ``speculators`` package.

    Only the shape ATOM runs is accepted: every layer a causal sliding window
    (``K3DSparkGQASWAModel``), drafting from the anchor, with the vanilla
    Markov head. Causality is the checkpoint's: ``transformer_layer_config``'s
    ``is_causal`` if set, else ``not sliding_window_non_causal``, as
    speculators masks a sliding layer in training.
    """
    layer = dict(config_dict["transformer_layer_config"])
    layer_types = layer.get("layer_types") or []
    window = layer.get("sliding_window")
    causal = layer.get("is_causal")
    if causal is None:
        causal = not config_dict.get("sliding_window_non_causal", False)
    refusals = []
    if len(layer_types) != layer.get("num_hidden_layers") or any(
        t != "sliding_attention" for t in layer_types
    ):
        refusals.append(f"layer_types {layer_types} (needs every layer sliding)")
    if not window or int(window) <= 0:
        refusals.append(f"sliding_window {window!r}")
    if not causal:
        refusals.append("non-causal sliding layers")
    if not config_dict.get("sample_from_anchor", False):
        refusals.append("sample_from_anchor false (a bonus-token anchor)")
    if config_dict.get("markov_head_type", "vanilla") != "vanilla":
        refusals.append(f"markov_head_type {config_dict['markov_head_type']!r}")
    if refusals:
        raise ValueError(
            "ATOM runs a speculators DSpark draft whose every layer is a causal "
            "sliding window, drafting from the anchor with the vanilla Markov "
            "head; this one has " + ", ".join(refusals)
        )

    flat = layer
    for key in _SPECULATORS_DSPARK_FIELDS:
        if config_dict.get(key) is not None:
            flat[key] = config_dict[key]
    flat["target_layer_ids"] = [
        int(i) - 1 for i in config_dict["aux_hidden_state_layer_ids"]
    ]
    flat["architectures"] = ["K3DSparkGQASWAModel"]
    return PretrainedConfig.from_dict(flat)


def get_hf_config(model: str, trust_remote_code: bool = False) -> PretrainedConfig:
    """``model``'s config, its architecture the one ATOM's tables key
    (``ARCH_ALIASES``)."""
    hf_config = _load_hf_config(model, trust_remote_code)
    architectures = getattr(hf_config, "architectures", None)
    if architectures and architectures[0] in ARCH_ALIASES:
        hf_config.architectures = [ARCH_ALIASES[architectures[0]]]
    return hf_config


def _load_hf_config(model: str, trust_remote_code: bool) -> PretrainedConfig:
    config_dict, _ = PretrainedConfig.get_config_dict(
        model,
    )
    aliased = False
    for sub in (config_dict, *(config_dict.get(k) for k in _SUB_CONFIG_KEYS)):
        if isinstance(sub, dict) and sub.get("model_type") in MODEL_TYPE_ALIASES:
            sub["model_type"] = MODEL_TYPE_ALIASES[sub["model_type"]]
            aliased = True
    model_type = config_dict.get("model_type")
    if model_type == "deepseek_v41":
        from atom.models.deepseek_v41.config import normalize_hf_config

        return normalize_hf_config(config_dict)
    if config_dict.get("speculators_model_type") == "dspark":
        return flatten_speculators_dspark_config(config_dict)

    def _get_hf_token() -> str | None:
        token = os.getenv("HF_TOKEN")
        if token and token.strip():
            return token
        return None

    multimodal_model_types = _MULTIMODAL_MODEL_TYPES
    if is_vllm():
        # Avoid mutating module-level state
        multimodal_model_types = {
            name: text_key
            for name, text_key in _MULTIMODAL_MODEL_TYPES.items()
            if name not in _PLUGIN_SUPPORTED_MULTIMODAL_MODELS
        }
    # For multimodal models, extract the text sub-config so the rest of ATOM
    # (which is text-only today) works transparently.
    if model_type in multimodal_model_types:
        text_config_key = multimodal_model_types[model_type]
        text_config_dict = config_dict.get(text_config_key, {}).copy()
        # Remove auto_map to avoid trust_remote_code issues
        text_config_dict.pop("auto_map", None)
        # Propagate quantization_config from root level into text config
        # (quantization_config lives alongside text_config, not inside it).
        if (
            "quantization_config" not in text_config_dict
            and "quantization_config" in config_dict
        ):
            text_config_dict["quantization_config"] = config_dict["quantization_config"]
        text_model_type = text_config_dict.get("model_type", "deepseek_v3")
        if text_model_type in _PLAIN_TEXT_CONFIG_MODEL_TYPES:
            # Transformers does not ship a config class for these in this image
            # (KimiLinearConfig, Glm5NextTextConfig). Keep the fields as plain
            # PretrainedConfig attrs; the ATOM model normalizes the aliases it
            # needs at construction time.
            hf_config = PretrainedConfig.from_dict(text_config_dict)
        else:
            mapped_type = _CONFIG_REGISTRY.get(text_model_type, text_model_type)
            config_class = AutoConfig.for_model(mapped_type)
            hf_config = config_class.from_dict(text_config_dict)
        # Override architectures so that ATOM selects the correct model class
        # which can handle the multimodal weight prefix during loading.
        original_arch = config_dict.get("architectures", [])
        if original_arch:
            hf_config.architectures = original_arch
        flatten_dsa_config(hf_config)
        # Propagate top-level token IDs if missing in text config
        for token_key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if getattr(hf_config, token_key, None) is None and token_key in config_dict:
                setattr(hf_config, token_key, config_dict[token_key])
        if not hasattr(hf_config, "text_config"):
            hf_config.text_config = hf_config
        # Store full multimodal config (with vision_config) for vision encoder init
        try:
            if aliased:
                # the file's own model_type has no class to load it by
                full_config = AutoConfig.for_model(model_type).from_dict(config_dict)
            else:
                full_config = AutoConfig.from_pretrained(
                    model, trust_remote_code=trust_remote_code
                )
            hf_config._multimodal_config = full_config
        except Exception:  # noqa: BLE001 - transformers raises anything here
            # Consumers use None to report that their full multimodal config
            # could not be loaded. A partial generic object can bypass those
            # checks and run with default token IDs. GLM-5.3 is text-only here,
            # so it has no reason to weaken that contract.
            hf_config._multimodal_config = None
        return hf_config

    if model_type in _PLAIN_CONFIG_MODEL_TYPES:
        # Speculative-draft checkpoints ship their own model_type that
        # transformers has never heard of (and never will -- they are not
        # standalone LMs). There is no schema to map onto, and nothing here
        # needs one: the draft model reads plain attributes off the config.
        # Keep every field verbatim as a bare PretrainedConfig.
        return PretrainedConfig.from_dict(config_dict)

    if model_type in _CONFIG_REGISTRY:
        config_class = AutoConfig.for_model(_CONFIG_REGISTRY[model_type])
        hf_config = config_class.from_pretrained(
            model,
            token=_get_hf_token(),
            trust_remote_code=trust_remote_code,
        )
        # transformers' from_pretrained strips fields that aren't in the target
        # config schema. For mapped types (e.g. deepseek_v4 → deepseek_v3) the
        # source-specific fields would be dropped. Re-inject them so V4-only
        # attrs (compress_ratios, num_hash_layers, hc_mult, swiglu_limit, ...)
        # remain accessible via getattr(hf_config, field) downstream.
        for key, value in config_dict.items():
            if not hasattr(hf_config, key):
                setattr(hf_config, key, value)
        return hf_config
    try:
        hf_config = AutoConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code
        )
    except ValueError:
        # For the unsupported model in current transformers, try vllm if in plugin mode
        if is_vllm():
            from vllm.transformers_utils.config import get_config
            from vllm.transformers_utils.gguf_utils import (
                maybe_patch_hf_config_from_gguf,
            )

            hf_config = get_config(model, trust_remote_code=trust_remote_code)
            hf_config = maybe_patch_hf_config_from_gguf(model, hf_config)
        else:
            raise
    return hf_config


def get_generation_config(model: str) -> GenerationConfig:
    try:
        return GenerationConfig.from_pretrained(
            model,
        )
    except OSError:  # Not found
        return None


def _is_minimax_m3_config(hf_config: PretrainedConfig) -> bool:
    text_config = getattr(hf_config, "text_config", None)
    for candidate in (hf_config, text_config):
        if candidate is None:
            continue
        architectures = getattr(candidate, "architectures", None) or ()
        if any(
            "minimax_m3" in str(arch).lower() or "minimaxm3" in str(arch).lower()
            for arch in architectures
        ):
            return True
        model_type = str(getattr(candidate, "model_type", "") or "").lower()
        if "minimax_m3" in model_type or "minimaxm3" in model_type:
            return True
    return False


def _is_deepseek_dense_mla_config(hf_config: PretrainedConfig) -> bool:
    """DeepSeek-V3/R1 MLA: no sparse indexer, and not V4, which reads as
    model_type deepseek_v3 too and keeps its own name in `architectures`."""
    architectures = getattr(hf_config, "architectures", None) or ()
    return (
        getattr(hf_config, "model_type", None) == "deepseek_v3"
        and getattr(hf_config, "kv_lora_rank", None) is not None
        and getattr(hf_config, "index_topk", None) is None
        and not any(str(arch).startswith("DeepseekV4") for arch in architectures)
    )


_MINIMAX_M3_MLP_LAYER_TYPES = {"dense": 0, "sparse": 1}


def _normalize_minimax_m3_mlp_layer_types(config: PretrainedConfig) -> None:
    """Express `mlp_layer_types` as the `moe_layer_freq` list the model reads.

    MiniMax-M3 exports carry one of the two fields, and a config without
    `moe_layer_freq` builds every layer as MoE, so a list that cannot be read
    exactly must fail here rather than build the wrong layers.
    """
    layer_types = getattr(config, "mlp_layer_types", None)
    if layer_types is None:
        return
    num_layers = config.num_hidden_layers
    if len(layer_types) != num_layers:
        raise ValueError(
            f"MiniMax-M3 mlp_layer_types has {len(layer_types)} entries, but "
            f"num_hidden_layers is {num_layers}."
        )
    unknown = sorted(
        {repr(label) for label in layer_types}
        - {repr(label) for label in _MINIMAX_M3_MLP_LAYER_TYPES}
    )
    if unknown:
        raise ValueError(
            f"MiniMax-M3 mlp_layer_types has unknown labels {', '.join(unknown)}; "
            "expected 'dense' or 'sparse'."
        )
    moe_layer_freq = [_MINIMAX_M3_MLP_LAYER_TYPES[label] for label in layer_types]
    existing = getattr(config, "moe_layer_freq", None)
    if existing is None:
        config.moe_layer_freq = moe_layer_freq
    elif (
        not isinstance(existing, (list, tuple))
        or [int(freq != 0) for freq in existing] != moe_layer_freq
    ):
        raise ValueError(
            "MiniMax-M3 config sets both mlp_layer_types and moe_layer_freq, and "
            "they disagree on which layers are MoE."
        )


def _normalize_minimax_m3_text_config(hf_config: PretrainedConfig) -> None:
    if not _is_minimax_m3_config(hf_config):
        return
    text_config = getattr(hf_config, "text_config", None)
    if isinstance(text_config, dict):
        # The remote MiniMaxM3VLConfig bundled with some exports (MiniMax-M3.1)
        # coerces text_config in a way transformers 5 undoes, leaving the raw
        # dict. The text block has no model_type, so keep every field as a
        # plain PretrainedConfig attr.
        text_config = PretrainedConfig.from_dict(text_config)
        hf_config.text_config = text_config
    if text_config is not None and text_config is not hf_config:
        # Some exports (Quark NVFP4) carry the layer layout on the VL root; it
        # replaces the text config's own, then is checked like any other.
        for attr_name in ("mlp_layer_types", "moe_layer_freq"):
            attr_value = getattr(hf_config, attr_name, None)
            if attr_value is not None:
                setattr(text_config, attr_name, attr_value)
    _normalize_minimax_m3_mlp_layer_types(
        text_config if text_config is not None else hf_config
    )
    if text_config is None or text_config is hf_config:
        return

    if (
        getattr(text_config, "hidden_act", None) == "swigluoai"
        and getattr(text_config, "swiglu_beta", None) is None
    ):
        text_config.swiglu_beta = 1.0

    for attr_name in (
        "use_index_cache",
        "index_topk_freq",
        "index_topk_pattern",
        "index_skip_topk_offset",
    ):
        attr_value = getattr(hf_config, attr_name, None)
        if attr_value is not None:
            setattr(text_config, attr_name, attr_value)

    for attr_name, attr_value in vars(text_config).items():
        if attr_name.startswith("_") or getattr(hf_config, attr_name, None) is not None:
            continue
        setattr(hf_config, attr_name, attr_value)


@dataclass
class ParallelConfig:
    data_parallel_size: int = 1
    """Number of data parallel groups. MoE layers will be sharded according to
    the product of the tensor parallel size and data parallel size."""
    data_parallel_size_local: int | None = None
    """DP ranks this node runs. Defaults to data_parallel_size, i.e. the
    single-node case where every global rank is local. Set it below the global
    size to give a node one slice of a multi-node run; it also reaches MoRI as
    `gpu_per_node` (see model_ops/moe.py), so it must describe real hardware."""
    data_parallel_rank: int = 0
    """Rank of the data parallel group."""
    data_parallel_rank_local: int | None = None
    """Local rank of the data parallel group,
    set only in SPMD mode."""
    decode_context_parallel_size: int = 1
    """DCP group size. tp_size must be divisible by dcp_size.
    DCP does not increase world_size; it reuses TP GPUs."""
    pipeline_parallel_rank: int = 0
    """Pipeline stage index of this EngineCore (0 = first stage). Each PP stage
    runs as an independent EngineCore process; this identifies which stage."""
    pp_meta_addrs: list = field(default_factory=list)
    """ZMQ endpoints (len == pp_size) where each downstream stage receives the
    scheduled batch from the head. Populated by CoreManager for pp_size > 1."""
    pp_token_addr: str = ""
    """ZMQ endpoint where the head receives sampled tokens back from the last
    stage. Populated by CoreManager for pp_size > 1."""
    control_address: str = ""
    """ZMQ endpoint carrying control traffic (utility commands, abort, shutdown)
    for this EngineCore, separate from the request endpoint. Keeping the two
    apart leaves the request socket with a single writer thread, so admitting a
    request needs no synchronization. Populated by launch_engine_core."""
    pp_kv_status_addr: str = ""
    """ZMQ endpoint where the head receives KV offload status: downstream stages'
    polls and, where stages push, every stage's load terminals. Senders PUSH;
    the head PULLs."""
    data_parallel_master_port: int = 29500
    """Port of the data parallel master."""

    data_parallel_base_port: int = 0
    """Model-runner rendezvous port. Zero requests an OS-assigned port locally."""
    server_instance_id: str = ""
    """Tells this server apart from others on the host. Set by ``CoreManager``
    before it spawns the engines; empty outside it."""
    _managed_distributed_store: bool = field(default=False, init=False, repr=False)
    """CoreManager owns the store; every model runner connects as a client."""

    data_parallel_master_ip: str = "127.0.0.1"

    tensor_parallel_size_local: int | None = None
    """TP ranks (model-runner workers) this node runs. None means all of them,
    the single-node case. Set it below tensor_parallel_size to spread one TP
    group over several nodes; see atom/model_engine/tp_multinode.py."""
    tensor_parallel_rank: int = 0
    """First TP rank this node runs. The node that runs rank 0 also runs the
    engine and the API server; the others run only their workers."""

    @property
    def is_multinode_dp(self) -> bool:
        """Whether this node owns only part of the global DP group.

        Inferred from the topology rather than a separate flag: either this
        node runs fewer ranks than exist globally, or its slice starts at a
        non-zero global rank.
        """
        # data_parallel_size_local is int | None in the declaration, but
        # __post_init__ always resolves it before any caller can reach here.
        assert self.data_parallel_size_local is not None
        return (
            self.data_parallel_size_local < self.data_parallel_size
            or self.data_parallel_rank > 0
        )

    def get_next_dp_init_port(self) -> int:
        """
        We might need to initialize process groups in multiple
        processes that is related to data parallelism,
        e.g. both in the worker and in the engine, which
        can live in different processes. To avoid port conflicts, we
        pop a new port from the prepared port list each time we need to
        initialize a new process group related to data parallelism.
        """
        answer = self.data_parallel_master_port
        self.data_parallel_master_port += self.data_parallel_rank

        return answer

    def stateless_init_dp_group(self):
        # NOTE: In high-concurrency scenarios multiple processes
        # can pick the same (currently free) port through a race
        # condition when calling `get_open_port()`. When the first
        # process binds the port the others will subsequently fail
        # with `torch.distributed.DistNetworkError: EADDRINUSE`.
        # To make the initialization more robust we retry a few times
        # with a fresh port whenever this specific error is observed.
        dp_group = stateless_init_torch_distributed_process_group(
            self.data_parallel_master_ip,
            self.get_next_dp_init_port(),
            self.data_parallel_rank,
            self.data_parallel_size,
            backend="gloo",
        )
        return dp_group

    def compute_hash(self):
        """
        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = []
        factors.append(self.data_parallel_size)
        factors.append(self.data_parallel_size_local)
        factors.append(self.data_parallel_rank)
        factors.append(self.data_parallel_rank_local)
        factors.append(self.data_parallel_master_ip)
        factors.append(self.data_parallel_master_port)
        return hashlib.sha256(str(factors).encode()).hexdigest()

    def __post_init__(self) -> None:
        # Only override with env vars if explicitly set.
        # This allows programmatic configuration to take precedence.
        if envs.is_set("ATOM_DP_SIZE"):
            self.data_parallel_size = envs.ATOM_DP_SIZE
        if envs.is_set("ATOM_DP_RANK"):
            self.data_parallel_rank = envs.ATOM_DP_RANK
        if envs.is_set("ATOM_DP_RANK_LOCAL"):
            self.data_parallel_rank_local = envs.ATOM_DP_RANK_LOCAL
        if envs.is_set("ATOM_DP_MASTER_IP"):
            self.data_parallel_master_ip = envs.ATOM_DP_MASTER_IP
        if envs.is_set("ATOM_DP_MASTER_PORT"):
            self.data_parallel_master_port = envs.ATOM_DP_MASTER_PORT
        if envs.is_set("ATOM_DP_BASE_PORT"):
            self.data_parallel_base_port = envs.ATOM_DP_BASE_PORT

        if self.data_parallel_size < 1:
            raise ValueError("data_parallel_size must be at least 1")

        if envs.is_set("ATOM_DP_SIZE_LOCAL"):
            self.data_parallel_size_local = envs.ATOM_DP_SIZE_LOCAL

        # Default the local slice to the whole group: on one node every global
        # rank is local, and that is the overwhelmingly common case.
        if self.data_parallel_size_local is None:
            self.data_parallel_size_local = self.data_parallel_size

        if self.data_parallel_size_local < 1:
            raise ValueError("data_parallel_size_local must be at least 1")
        if self.data_parallel_rank < 0:
            raise ValueError("data_parallel_rank must be non-negative")
        if (
            self.data_parallel_rank + self.data_parallel_size_local
            > self.data_parallel_size
        ):
            raise ValueError(
                f"data_parallel_rank ({self.data_parallel_rank}) + "
                f"data_parallel_size_local ({self.data_parallel_size_local}) "
                f"must not exceed data_parallel_size "
                f"({self.data_parallel_size}): this node's slice would run off "
                f"the end of the global DP group"
            )


_SERIAL_MTP_DEFAULT_MAX_SPEC = 8
_EAGLE3_DEFAULT_MAX_SPEC = 4
_SEQUENTIAL_DRAFTER_MAX_SPEC_ATTRS = (
    "max_speculative_tokens",
    "max_num_speculative_tokens",
    "max_draft_tokens",
)
_DSPARK_DEFAULT_MAX_BLOCK = 16
_DSPARK_DEFAULT_ROLLING_WINDOW = 128


def _resolve_sequential_drafter_max_spec(
    speculative_config: "SpeculativeConfig",
) -> int:
    """Return the supported draft-token horizon for serial MTP/EAGLE drafters."""
    draft_cfg = speculative_config.draft_model_hf_config
    for attr in _SEQUENTIAL_DRAFTER_MAX_SPEC_ATTRS:
        max_spec = getattr(draft_cfg, attr, None)
        if max_spec is not None:
            return int(max_spec)

    if speculative_config.method == "eagle3":
        return _EAGLE3_DEFAULT_MAX_SPEC
    return _SERIAL_MTP_DEFAULT_MAX_SPEC


# Standalone DSpark draft architectures: their own checkpoint, normalized by
# `_normalize_draft_dspark_config`. Inline drafts (V4-Pro-DSpark) are not
# listed; they ship inside the target checkpoint and are told by
# `dspark_block_size`.
_STANDALONE_DSPARK_ARCHS: frozenset[str] = frozenset(
    {
        "K3DSparkModel",
        "DSparkMiniMaxDraftModel",
        "K3DSparkGQAModel",
        "K3DSparkGQASWAModel",
        "Qwen3DSparkModel",
        DFLASH2_ARCHITECTURE,
    }
)
# Where the standalone drafts name each field ATOM reads, in lookup order:
# Kimi-K3's top-level names, then MiniMax-M3.1's `dspark_*` names and its DFlash
# geometry under `dflash_config`. A dotted alias reads into that sub-config.
_STANDALONE_DSPARK_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "dspark_target_layer_ids": (
        "target_layer_ids",
        "dspark_target_layer_ids",
        "dflash_config.target_layer_ids",
    ),
    "dspark_noise_token_id": (
        "mask_token_id",
        "dspark_noise_token_id",
        "dflash_config.mask_token_id",
    ),
    "dspark_markov_rank": ("markov_rank", "dspark_markov_rank"),
}


def resolve_block_drafter_profile(speculative_config: Any):
    """Return the block ABI profile registered by ``SpeculativeConfig``."""
    return (
        None if speculative_config is None else speculative_config.block_drafter_profile
    )


def spec_uses_block_drafter(speculative_config: Any) -> bool:
    """Whether the configured speculative drafter uses the block ABI."""
    return resolve_block_drafter_profile(speculative_config) is not None


def is_muse_dflash2_draft(speculative_config: Any) -> bool:
    """Whether the draft is Muse-Spark-Open's DFlash2 (--method dspark), which
    shares its architecture name with the native DFlash2 drafter (--method
    dflash, `spec_uses_dflash2`): the verdict `SpeculativeConfig` registered."""
    return (
        resolve_block_drafter_profile(speculative_config) is MUSE_DFLASH2_BLOCK_DRAFTER
    )


def muse_dflash2_target_refusal(speculative_config: Any, hf_config: Any) -> str | None:
    """Why a Muse DFlash2 draft (`is_muse_dflash2_draft`) cannot serve
    `hf_config`, or None: the name is Muse-Spark-Open's draft only beside a
    Muse Spark target; any other DFlash2 draft is native DFlash2."""
    if not is_muse_dflash2_draft(speculative_config) or is_muse_spark_hf(hf_config):
        return None
    return (
        f"a {DFLASH2_ARCHITECTURE} draft under --method "
        f"{speculative_config.method} is Muse-Spark-Open's and needs a Muse "
        "Spark target; serve native DFlash2 with --method dflash."
    )


def spec_uses_dflash2(speculative_config: Any) -> bool:
    """Whether the configured speculative drafter is DFlash2."""
    return resolve_block_drafter_profile(speculative_config) is DFLASH2_BLOCK_DRAFTER


def _normalize_specforge_qwen_dspark_config(hf_config: PretrainedConfig) -> bool:
    """Recognize SpecForge's Qwen GQA DSpark without catching Kimi GQA drafts."""
    dflash = getattr(hf_config, "dflash_config", None)
    if not isinstance(dflash, dict):
        return False
    if (
        getattr(hf_config, "model_type", None) != "qwen3"
        or dflash.get("projector_type") != "dspark"
        or not _standalone_dspark_field(hf_config, "dspark_target_layer_ids")
    ):
        return False
    hf_config.architectures = ["Qwen3DSparkModel"]
    return True


def _standalone_dspark_field(hf_config: PretrainedConfig, field: str):
    """The value of the first alias of `field` the draft config sets, or None."""
    for alias in _STANDALONE_DSPARK_FIELD_ALIASES[field]:
        value = hf_config
        for part in alias.split("."):
            if isinstance(value, dict):
                value = value.get(part)
            else:
                value = getattr(value, part, None)
            if value is None:
                break
        if value is not None:
            return value
    return None


def _normalize_draft_dspark_config(hf_config: PretrainedConfig) -> None:
    """Map a standalone DSpark draft config onto ATOM's canonical names.

    DSpark checkpoints come in two shapes and name the same quantities
    differently:

    - INLINE (e.g. V4-Pro-DSpark) ships inside the target checkpoint and already
      uses the ``dspark_*`` names the rest of ATOM reads. It never comes here.
    - STANDALONE drafts are their OWN checkpoint (an architecture in
      ``_STANDALONE_DSPARK_ARCHS``, e.g. Kimi-K3-DSpark's ``K3DSparkModel``)
      and name their DSpark fields as ``_STANDALONE_DSPARK_FIELD_ALIASES``
      lists: ``target_layer_ids``, ``mask_token_id``, ``markov_rank``.
    """
    target_layer_ids = _standalone_dspark_field(hf_config, "dspark_target_layer_ids")
    if not target_layer_ids:
        raise ValueError(
            "Standalone DSpark draft config is missing `target_layer_ids` (the "
            "target decoder layers whose hidden states the draft consumes). "
            "Without it the draft has no context input."
        )
    # 0-based target decoder-layer indices, matching ATOM's `layers[i]` aux-tap
    # convention: the reference indexes `hidden_states[layer_id + 1]`, i.e. the
    # OUTPUT of layer `layer_id`, which is the layer this convention taps.
    hf_config.dspark_target_layer_ids = [int(i) for i in target_layer_ids]

    mask_token_id = _standalone_dspark_field(hf_config, "dspark_noise_token_id")
    if mask_token_id is None:
        raise ValueError(
            "Standalone DSpark draft config is missing `mask_token_id` (the "
            "noise token the draft block is seeded with)."
        )
    hf_config.dspark_noise_token_id = int(mask_token_id)

    hf_config.dspark_markov_rank = int(
        _standalone_dspark_field(hf_config, "dspark_markov_rank") or 0
    )
    # Synthesized marker, not a checkpoint field: the flavor discriminator the
    # rest of the stack branches on (SpeculativeConfig.use_dspark_with_draft).
    hf_config.dspark_with_draft = True

    arch = (getattr(hf_config, "architectures", None) or [""])[0]
    if arch == "Qwen3DSparkModel":
        block_size = getattr(hf_config, "block_size", None)
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            raise ValueError(
                "Qwen3 DSpark `block_size` must be a positive integer, "
                f"got {block_size!r}."
            )
        hf_config.dspark_block_size = int(block_size)

    # Only Qwen3 aliases generic `block_size` to ATOM's canonical field.
    # Kimi configs may carry a generic width that remains recipe metadata, while
    # MiniMax configs may already provide `dspark_block_size`; existing canonical
    # values are preserved and otherwise --num-speculative-tokens sizes runtime.

    logger.info(
        "Detected DSpark drafter with a separate draft model "
        f"(markov_rank={hf_config.dspark_markov_rank}, "
        f"target_layers={hf_config.dspark_target_layer_ids}, "
        f"mask_token_id={hf_config.dspark_noise_token_id})"
    )


def _normalize_dflash2_config(hf_config: PretrainedConfig) -> None:
    """Publish only flavor-neutral block-drafter fields for native DFlash2."""
    values = getattr(hf_config, "dflash_config", None)
    if not isinstance(values, dict):
        raise TypeError("DFlash2 draft config must contain a `dflash_config` dict.")
    required = (
        "block_size",
        "target_layer_ids",
        "mask_token_id",
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
    )
    missing = [field for field in required if field not in values]
    if missing:
        raise ValueError(f"DFlash2 dflash_config is missing {missing[0]!r}.")
    # Keep dflash_config byte-for-byte in meaning. This alias is consumed by the
    # shared block-drafter capture/staging code and does not mark it DSpark.
    hf_config.dspark_target_layer_ids = [
        int(value) for value in values["target_layer_ids"]
    ]
    if values.get("attention_mode") == "mla" and not hasattr(hf_config, "dflash2_mla"):
        _expose_dflash2_mla_latent_pool(hf_config)


def _expose_dflash2_mla_latent_pool(hf_config: PretrainedConfig) -> None:
    """Re-declare an MLA DFlash2 draft as the pool it caches into.

    The draft attends in the absorbed form: each layer caches one
    ``kv_lora_rank + qk_rope_head_dim`` latent row per token, shared by every
    head as both K and V, in a pool of its own outside the target's. So the
    config the pool, the attention family and the draft-pool checks read is
    one KV head of the latent width; the MLA geometry the draft itself needs
    moves under ``dflash2_mla``. Without ``kv_lora_rank`` the family is MHA,
    which is what owns a draft pool.
    """
    missing = [f for f in MLA_GEOMETRY_FIELDS if getattr(hf_config, f, None) is None]
    if missing:
        raise ValueError(f"DFlash2 MLA draft config is missing {missing[0]!r}.")
    mla = {f: int(getattr(hf_config, f)) for f in MLA_GEOMETRY_FIELDS}
    mla["num_key_value_heads"] = int(hf_config.num_key_value_heads)
    mla["head_dim"] = int(getattr(hf_config, "head_dim", 0) or 0)
    for f in MLA_GEOMETRY_FIELDS:
        delattr(hf_config, f)
    hf_config.dflash2_mla = mla
    hf_config.num_key_value_heads = 1
    hf_config.head_dim = mla["kv_lora_rank"] + mla["qk_rope_head_dim"]


def _validate_dspark_draft_compatibility(
    target_config: PretrainedConfig, speculative_config: "SpeculativeConfig"
) -> None:
    """Reject incompatible official Qwen3 DSpark target/draft pairs."""
    draft_config = speculative_config.draft_model_hf_config
    arch = (getattr(draft_config, "architectures", None) or [""])[0]
    if arch != "Qwen3DSparkModel":
        return
    target_geometry = getattr(target_config, "text_config", target_config)

    for config_field in ("hidden_size", "vocab_size"):
        target_value = getattr(target_geometry, config_field, None)
        draft_value = getattr(draft_config, config_field, None)
        if (
            target_value is not None
            and draft_value is not None
            and int(target_value) != int(draft_value)
        ):
            raise ValueError(
                f"Qwen3 DSpark draft {config_field} ({draft_value}) differs from "
                f"the target {config_field} ({target_value})."
            )

    # Layer outputs only: unlike the Kimi GQA drafts, a Qwen3 DSpark draft has
    # no -1 (embedding) tap. Intended: the AtomRL co-trainer captures and
    # accepts decoder-layer outputs only (`draft_trainer._validate_geometry`
    # rejects ids < 0), so a -1 tap here would serve a feature the draft was
    # never trained on. Lift both together if an embedding tap is wanted.
    target_layers = getattr(target_geometry, "num_hidden_layers", None)
    tap_ids = getattr(draft_config, "dspark_target_layer_ids", ())
    if target_layers is not None and any(
        layer_id < 0 or layer_id >= int(target_layers) for layer_id in tap_ids
    ):
        raise ValueError(
            "Qwen3 DSpark draft dspark_target_layer_ids "
            f"{list(tap_ids)} must be in [0, {int(target_layers) - 1}] for the target."
        )


def _normalize_moe_config_fields(
    hf_config: PretrainedConfig,
    model_path: str | None = None,
) -> None:
    """Normalize common MoE config field names across model families."""
    moe_config = getattr(hf_config, "text_config", hf_config)
    updates: dict[str, Any] = {}

    n_routed = getattr(
        moe_config,
        "n_routed_experts",
        getattr(moe_config, "num_experts", None),
    )
    if n_routed is not None:
        updates["n_routed_experts"] = n_routed

    existing_n_shared = getattr(moe_config, "n_shared_experts", None)
    if existing_n_shared is not None:
        updates["n_shared_experts"] = existing_n_shared
    elif n_routed is not None and model_path is not None:
        from atom.models.utils import ckpt_shared_expert_count

        n_shared = ckpt_shared_expert_count(model_path)
        if n_shared > 0:
            updates["n_shared_experts"] = n_shared

    if not updates:
        return

    moe_config.update(updates)
    if moe_config is not hf_config:
        hf_config.update(updates)


@dataclass
class SpeculativeConfig:
    method: str | None = ""
    model: str | None = None
    num_speculative_tokens: int | None = None
    draft_model_hf_config: PretrainedConfig | None = None
    use_aux_hidden_state: bool = False
    eagle3_aux_layer_ids: list[int] = field(default_factory=list)
    # Debug/benchmark knobs: force a speculative acceptance curve independent of
    # the real draft/target agreement, so a run can replay a published
    # acceptance-length figure (an InferenceX golden AL, say) while the draft head
    # is still training. Set at most one; both resolve into
    # `synthetic_acceptance_rates`. See ROCm/ATOM#555.
    #
    # Mean acceptance length in [1, num_speculative_tokens + 1], counting the
    # target's own guaranteed token -- the same unit as vLLM's
    # synthetic_acceptance_length and SGLang's SGLANG_SIMULATE_ACC_LEN, so a
    # published AL can be pasted in without conversion.
    synthetic_acceptance_length: float | None = None
    # The same target expressed as a mean acceptance RATE in [0, 1]
    # (accepted_draft / total_draft), i.e. (length - 1) / num_speculative_tokens.
    synthetic_acceptance_rate: float | None = None
    # Resolved per-position *unconditional* acceptance rates (entry i = marginal
    # probability that the first i+1 draft tokens are all accepted), filled in by
    # __post_init__. None => real draft/target rejection sampling.
    synthetic_acceptance_rates: list[float] | None = None
    # The draft's KV dtype as the user asked for it (--spec-decode-kv-cache-dtype):
    # None = not asked, else "bf16" / "fp8". Never rewritten; the dtype the draft
    # will use is `draft_kv_dtype`.
    kv_cache_dtype: str | None = None
    # The draft's KV dtype: None until `Config` settles it (`resolve_draft_kv_dtype`,
    # once the target's dtype is known); every reader (the draft's pool, its
    # attention, the calibration identity, the compile hash) reads this one.
    draft_kv_dtype: str | None = field(default=None, init=False)
    block_drafter_profile: Any = field(default=None, init=False)
    # Native DFlash2's published profile (`dflash2_contract.DFlash2Profile`),
    # resolved once by `Config` admission, which needs the target's config;
    # the proposer and the draft model read it. None for any other drafter.
    dflash2_profile: Any = field(default=None, init=False)
    # The draft checkpoint is multimodal: its text sub-config is what
    # `draft_model_hf_config` holds.
    draft_is_multimodal: bool = field(default=False, init=False)

    #: The draft architectures whose model is a `SampledMTPDraft`: requests are
    #: admitted by it, in a process that builds no model.
    _SAMPLED_MTP_ARCHS: ClassVar[frozenset[str]] = frozenset(
        {"DeepSeekMTPModel", "Glm5NextMTPModel"}
    )
    # model_type → mtp_model_type mapping
    _MTP_TYPE_MAP: ClassVar[dict[str, str]] = {
        "deepseek_v3": "deepseek_mtp",
        "deepseek_v32": "deepseek_mtp",
        "deepseek_v4": "deepseek_v4_mtp",
        "glm_moe_dsa": "deepseek_mtp",
        "qwen3_next": "qwen3_next_mtp",
        "qwen3_5": "qwen3_5_mtp",
        "qwen3_5_moe": "qwen3_5_mtp",
        "qwen3_5_text": "qwen3_5_mtp",
        "qwen3_5_moe_text": "qwen3_5_mtp",
        "qwen4_exp_text": "qwen4_exp_mtp",
        "mimo_v2": "mimo_v2_mtp",
        "mimo_v2_flash": "mimo_v2_mtp",
        "glm5_next": "glm5_next_mtp",
        "glm5_next_text": "glm5_next_mtp",
    }

    # mtp_model_type → (n_predict_attr, architecture)
    _MTP_CONFIG: ClassVar[dict[str, tuple[str, str]]] = {
        "deepseek_mtp": ("num_nextn_predict_layers", "DeepSeekMTPModel"),
        "deepseek_v4_mtp": ("num_nextn_predict_layers", "DeepseekV4MTPModel"),
        "qwen3_next_mtp": ("num_nextn_predict_layers", "Qwen3NextMTPModel"),
        "qwen3_5_mtp": ("mtp_num_hidden_layers", "Qwen3_5MTPModel"),
        "glm5_next_mtp": ("num_nextn_predict_layers", "Glm5NextMTPModel"),
        "qwen4_exp_mtp": ("mtp_num_hidden_layers", "Qwen4ExpMTPModel"),
    }

    def use_dspark(self) -> bool:
        """DSpark semi-autoregressive block drafter (either flavor).

        DSpark is a parallel block drafter (parallel backbone + Markov
        sequential head + confidence head), NOT serial MTP. Two checkpoint
        flavors reach here, and both normalize to `dspark_block_size` in
        `hf_config_override`:

        - V4-Pro-DSpark: ships INSIDE the V4 target checkpoint under the same
          `mtp.*` namespace serial MTP uses, so only the DSpark-only
          `dspark_block_size` field distinguishes the two.
        - Kimi-K3-DSpark: a standalone MLA-backbone checkpoint with its own
          `architectures: ["K3DSparkModel"]`.

        We intentionally never silently fall back to MTP: a wrong fallback
        loads cleanly but measures the wrong algorithm.
        """
        cfg = self.draft_model_hf_config
        return (
            self.method == "dspark"
            or bool(getattr(cfg, "dspark_block_size", None))
            or bool(getattr(cfg, "dspark_with_draft", False))
        )

    def use_dspark_with_draft(self) -> bool:
        """True when DSpark was given a separate draft model (--draft-model).

        ``dspark_with_draft`` is NOT a checkpoint field -- do not go looking for
        it in config.json. It is synthesized by
        :func:`_normalize_draft_dspark_config`, which runs from
        :meth:`hf_config_override` when the draft's architecture is in
        ``_STANDALONE_DSPARK_ARCHS``, so it is set for exactly the configs that went
        through that normalization.
        """
        cfg = self.draft_model_hf_config
        return bool(getattr(cfg, "dspark_with_draft", False))

    def use_block_drafter_with_draft(self) -> bool:
        return self.use_dspark_with_draft() or spec_uses_dflash2(self)

    def standalone_checkpoint(self) -> bool:
        """Whether the draft's weights are a checkpoint of their own (an Eagle3
        head, a DSpark or DFlash2 draft given with --draft-model), not inside
        the target's."""
        return self.method == "eagle3" or self.use_block_drafter_with_draft()

    def synthetic_forces_greedy(self) -> bool:
        """Whether forced acceptance admits every request greedy (`LLMEngine`).

        It does wherever the draft is greedy: the forced verify then emits the
        target argmax at a rejection, whatever the request's sampling. A DSpark
        or MTP draft that samples (``ATOM_SPEC_LOSSLESS_SAMPLING``) keeps each
        request's sampling instead, as vLLM's and SGLang's forced acceptance
        do: the draft samples from it and the probability-ratio verify runs in
        full, only its accept decision following the configured rates
        (`chain_speculative_sampling_from_renorm`'s ``synthetic_rates``). A
        DSpark draft, or an MTP one that samples, that cannot arm refuses to start
        under forced acceptance (`DSparkLossless.arm`; a P/D producer, which verifies
        nothing, still starts): unset the flag to force the greedy pair.
        """
        if self.synthetic_acceptance_rates is None:
            return False
        return not (
            envs.ATOM_SPEC_LOSSLESS_SAMPLING
            and (self.use_dspark() or self._use_sampled_mtp())
        )

    def _use_sampled_mtp(self) -> bool:
        """An MTP draft whose model samples (`_SAMPLED_MTP_ARCHS`)."""
        archs = self.draft_model_hf_config.architectures or ()
        return not self._SAMPLED_MTP_ARCHS.isdisjoint(archs)

    def _resolve_synthetic_acceptance(self) -> None:
        """Validate the forced-acceptance knobs and resolve to per-position rates.

        Both knobs describe the same curve, so exactly one may be set; the rate
        form is converted to a length and everything downstream reads only
        ``synthetic_acceptance_rates``.
        """
        if (
            self.synthetic_acceptance_length is not None
            and self.synthetic_acceptance_rate is not None
        ):
            raise ValueError(
                "--spec-decode-acceptance-length and --spec-decode-acceptance-rate "
                "describe the same curve; set at most one."
            )
        length = self.synthetic_acceptance_length
        if self.synthetic_acceptance_rate is None and length is None:
            return
        # Below the return: the rejection sampler pulls in triton, which a config
        # without forced acceptance has no business loading.
        from atom.model_ops.rejection_sampler import acceptance_length_to_rates

        n = self.num_speculative_tokens
        if not n:
            raise ValueError(
                "Forced speculative acceptance needs --num-speculative-tokens, "
                f"but it is {n!r}."
            )
        if self.synthetic_acceptance_rate is not None:
            rate = self.synthetic_acceptance_rate
            if not 0.0 <= rate <= 1.0:
                raise ValueError(
                    "synthetic_acceptance_rate (--spec-decode-acceptance-rate) "
                    f"must be in [0, 1], but got {rate}."
                )
            length = 1.0 + n * rate
        if not 1.0 <= length <= float(n + 1):
            raise ValueError(
                "synthetic_acceptance_length (--spec-decode-acceptance-length) "
                f"must be in [1, {n + 1}] for num_speculative_tokens={n}, but got "
                f"{length}."
            )
        self.synthetic_acceptance_length = length
        self.synthetic_acceptance_rates = acceptance_length_to_rates(length, n)
        logger.info(
            "Forced speculative acceptance ON: mean acceptance length %.4f over "
            "%d draft positions (per-position rates %s). Throughput numbers from "
            "this run are synthetic; output text and accuracy are meaningless.",
            length,
            n,
            [round(r, 4) for r in self.synthetic_acceptance_rates],
        )

    def __post_init__(self):
        self._resolve_synthetic_acceptance()
        if self.draft_model_hf_config is None:
            self.draft_model_hf_config = get_hf_config(
                self.model, trust_remote_code=True
            )
        # The root names the checkpoint's architecture; a multimodal draft's
        # text config may name none.
        root_architectures = self.draft_model_hf_config.architectures
        # For multimodal models, extract text_config
        if hasattr(self.draft_model_hf_config, "text_config"):
            root = self.draft_model_hf_config
            self.draft_model_hf_config = root.text_config
            self.draft_is_multimodal = root.text_config is not root
            # A multimodal draft (MiniMax-M3.1 DSpark) records its quantization
            # on the root only; the text config is what the draft reads.
            root_qc = getattr(root, "quantization_config", None)
            if root_qc and not getattr(
                self.draft_model_hf_config, "quantization_config", None
            ):
                self.draft_model_hf_config.quantization_config = root_qc
        # A `PretrainedConfig` always has `architectures`, None where the
        # checkpoint names none.
        architectures = tuple(self.draft_model_hf_config.architectures or ())
        # The architecture name is shared: under --method dspark it is the
        # Muse-Spark-Open DFlash2 draft (a standalone DSpark draft), under
        # --method dflash the native DFlash2 drafter. Decided here once; the
        # rest of ATOM reads the registered profile (`spec_uses_dflash2`,
        # `is_muse_dflash2_draft`), except the vLLM plugin, which applies the
        # same predicate to vLLM's own draft config
        # (`plugin/vllm/dflash2_target.py`).
        is_dflash2 = is_native_dflash2_draft(self.method, root_architectures)
        self.hf_config_override(
            self.draft_model_hf_config, self.model, is_dflash2=is_dflash2
        )
        if self.method == "dflash" and not is_dflash2 and not is_plugin_mode():
            # In a plugin the host owns its own "dflash" (vLLM's DFlash v1);
            # only the native drafter is bound to DFlash2DraftModel.
            raise ValueError(
                "--method dflash requires draft architecture "
                f"{DFLASH2_ARCHITECTURE}, got {tuple(root_architectures or ())}."
            )
        if is_dflash2:
            self.block_drafter_profile = DFLASH2_BLOCK_DRAFTER
        elif self.use_dspark():
            # Any other draft of the name is Muse-Spark-Open's DFlash2
            # (`is_muse_dflash2_draft`).
            self.block_drafter_profile = (
                MUSE_DFLASH2_BLOCK_DRAFTER
                if DFLASH2_ARCHITECTURE in architectures
                else DSPARK_BLOCK_DRAFTER
            )

        if self.method == "eagle3":
            # MLA drafts (kv_lora_rank set) route to Eagle3DeepseekMLAModel
            # via the arch rewrite in hf_config_override; no early reject.
            # Aux hidden state layers: prefer the draft checkpoint's
            # eagle_config; if absent or the list is empty, ModelRunner
            # falls back to model.get_eagle3_aux_hidden_state_layers(),
            # which defaults to 3 layers — early / middle / late
            # (see DeepseekV2ForCausalLM.get_eagle3_aux_hidden_state_layers,
            # returns `(2, num_layers // 2, num_layers - 3)`, aligned with vLLM).
            eagle_cfg = getattr(self.draft_model_hf_config, "eagle_config", None)
            if eagle_cfg:
                self.use_aux_hidden_state = eagle_cfg.get("use_aux_hidden_state", False)
                if self.use_aux_hidden_state and not self.eagle3_aux_layer_ids:
                    self.eagle3_aux_layer_ids = eagle_cfg.get(
                        "eagle_aux_hidden_state_layer_ids", []
                    )
            else:
                self.use_aux_hidden_state = True

    @staticmethod
    def hf_config_override(
        hf_config: PretrainedConfig,
        model_path: str | None = None,
        *,
        is_dflash2: bool = False,
    ) -> None:
        # Eagle3 architecture mapping (architecture-level, not model_type)
        arch = (getattr(hf_config, "architectures", None) or [""])[0]
        # Native DFlash2 (decided by `__post_init__`); otherwise the same name
        # is Muse-Spark-Open's DFlash2, normalized as a standalone DSpark draft.
        if is_dflash2:
            _normalize_dflash2_config(hf_config)
            return
        # The Kimi-K3 DSpark GQA draft (a SpecForge DFlash checkpoint).
        if arch == "DSparkDraftModel":
            if _normalize_specforge_qwen_dspark_config(hf_config):
                arch = "Qwen3DSparkModel"
            else:
                hf_config.architectures = ["K3DSparkGQAModel"]
                arch = "K3DSparkGQAModel"
        if arch in _STANDALONE_DSPARK_ARCHS:
            _normalize_draft_dspark_config(hf_config)
            return
        if arch == "LlamaForCausalLMEagle3":
            hf_config.architectures = ["Eagle3LlamaModel"]
        elif arch == "Eagle3DeepseekV2ForCausalLM":
            hf_config.architectures = ["Eagle3DeepseekMLAModel"]

        # DSpark detection (before MTP rewrite): the V4 DSpark checkpoint has
        # model_type=deepseek_v4 just like serial MTP, but carries DSpark-only
        # config fields. Route it to the DSpark draft model and skip the MTP
        # n_predict=1 rewrite (DSpark uses dspark_block_size, not n_predict).
        if getattr(hf_config, "dspark_block_size", None):
            if hf_config.model_type in ("deepseek_v41", "deepseek_v41_text"):
                hf_config.model_type = "deepseek_v41_dspark"
                hf_config.architectures = ["DeepseekV41DSparkModel"]
                return
            hf_config.model_type = "deepseek_v4_dspark"
            hf_config.architectures = ["DeepseekV4DSparkModel"]
            logger.info(
                "Detected DeepSeek-V4 DSpark drafter "
                f"(block_size={hf_config.dspark_block_size}, "
                f"markov_rank={getattr(hf_config, 'dspark_markov_rank', None)}, "
                f"target_layers={getattr(hf_config, 'dspark_target_layer_ids', None)})"
            )
            _normalize_moe_config_fields(hf_config, model_path)
            return

        # Step 1: resolve model_type → mtp model_type
        mtp_type = SpeculativeConfig._MTP_TYPE_MAP.get(hf_config.model_type)
        if mtp_type is not None:
            hf_config.model_type = mtp_type

        # Step 2: apply MTP-specific config overrides
        entry = SpeculativeConfig._MTP_CONFIG.get(hf_config.model_type)
        if entry is not None:
            n_predict_attr, arch = entry
            n_predict = getattr(hf_config, n_predict_attr, 1)
            if n_predict != 1:
                logger.warning(
                    f"Overriding {n_predict_attr} from {n_predict} to 1 "
                    "(MTP typically uses 1 layer that gets reused)"
                )
                n_predict = 1

            updates: dict[str, Any] = {
                "n_predict": n_predict,
                "num_nextn_predict_layers": n_predict,
                "architectures": [arch],
            }
            hf_config.update(updates)

        # MiMo-V2 has not MTP related information in HF config.json,
        # override n_predict with the actual layer count (default 3).
        if hf_config.model_type == "mimo_v2_mtp":
            n_predict = getattr(hf_config, "num_nextn_predict_layers", 3)
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "num_nextn_predict_layers": n_predict,
                    "architectures": ["MiMoV2FlashMTPModel"],
                }
            )

        _normalize_moe_config_fields(hf_config, model_path)
        logger.info(f"hf config is: {hf_config}")

    def __repr__(self) -> str:
        method = self.method
        num_spec_tokens = self.num_speculative_tokens
        return f"SpeculativeConfig({method=}, {num_spec_tokens=})"


@dataclass
class KVEventsConfig:
    """Configuration for KV cache event publishing."""

    enable: bool = False
    publisher: str = "zmq"  # "null" | "zmq"
    endpoint: str = "tcp://127.0.0.1:5557"
    topic: str = ""
    # ZMQ high-water-mark on the PUB socket (0 = unlimited).
    hwm: int = 0
    # Bounded in-process queue between scheduler and sender thread. When full,
    # oldest batch is dropped — KV events are advisory, never stall inference.
    buffer_steps: int = 10_000
    # New fields go after the pre-existing ones so positional constructor
    # calls keep binding the same way.
    # ROUTER endpoint subscribers use to request replay of missed batches by
    # sequence number. Empty string keeps replay disabled (PUB-only).
    replay_endpoint: str = ""
    # Size of the replay ring buffer (distinct from buffer_steps). Bounds the
    # long-lived retention of encoded payloads; only allocated when replay is
    # enabled. Each entry can be sizable (includes token_ids), so tune per the
    # expected event rate and memory budget.
    replay_buffer_steps: int = 10_000

    @classmethod
    def from_env(cls) -> "KVEventsConfig":
        """Build a config from `ATOM_KV_EVENTS_*` env vars. Provides an env-only
        opt-in path so containerized deployments can enable events without a
        CLI flag (see `atom/utils/envs.py`)."""
        return cls(
            enable=envs.ATOM_KV_EVENTS_ENABLE,
            publisher=envs.ATOM_KV_EVENTS_PUBLISHER,
            endpoint=envs.ATOM_KV_EVENTS_ENDPOINT,
            topic=envs.ATOM_KV_EVENTS_TOPIC,
            replay_endpoint=envs.ATOM_KV_EVENTS_REPLAY_ENDPOINT,
            hwm=envs.ATOM_KV_EVENTS_HWM,
            buffer_steps=envs.ATOM_KV_EVENTS_BUFFER_STEPS,
            replay_buffer_steps=envs.ATOM_KV_EVENTS_REPLAY_BUFFER_STEPS,
        )


@dataclass
class DSparkConfig:
    """Runtime configuration for DSpark speculative verification.

    Single source of truth for the DSpark knobs read across the model runner,
    the V4 attention op, and the Eagle proposer. It is built ONCE in the parent
    process from the ``--dspark-config`` JSON dict (see :meth:`from_dict`), then
    pickled into every engine-core worker subprocess as part of :class:`Config`,
    so all read sites observe the same resolved values via ``config.dspark.*``
    (no ``os.environ`` lookups).

    Fields:
      - confidence_schedule: use the DSpark confidence head to pick a per-request
        verify length ell_r (paper Algorithm 1) + variable-length verification.
      - ragged: per-request ragged verify (§5.2 avoid-padding); each decode seq
        forwards its own ell_r+1 tokens (no batch-level q padding).
      - ragged_graph_sizes: comma-separated per-seq CUDA-graph query-length
        buckets to capture for the ragged path (e.g. "1,3,6" or "8").
      - q_buckets: CUDA-graph query-length buckets for the (older) batch-uniform
        q-bucket verify path (independent of the ragged path).
      - disable_sps_calib: skip automatic SPS calibration (replays captured
        graphs at warmup). Without an explicit profile, use the synthetic stub.
      - calibration_profile: JSON file containing model/runtime-bound SPS and
        STS measurements. Takes precedence over automatic calibration.
      - draft_window_state: keep a sliding-window draft's KV (MiniMax-M3.1's,
        Muse Spark's) as one ring per request, held as per-request state,
        instead of pages beside the target's (`atom/spec_decode/draft_window.py`).
        Both sides of a P/D pair set it. Unset, Muse Spark's draft keeps its ring
        wherever nothing refuses it (P/D, LMCache and pipeline parallelism under
        an offload tier do; the Mooncake Store moves the ring) and MiniMax-M3.1's
        keeps pages; false keeps pages for either.
    """

    confidence_schedule: bool = False
    ragged: bool = False
    ragged_graph_sizes: str = ""
    q_buckets: str = ""
    disable_sps_calib: bool = False
    # Explicit offline measurements; compatibility is checked before use.
    calibration_profile: str | None = None
    # Native V4.1 draft attention: fp8 reads MXFP8 windows with OPUS A8W8;
    # auto retains the existing BF16 path, independently of target CSA precision.
    draft_kv_dtype: str = "auto"
    draft_window_state: bool | None = None

    def __post_init__(self):
        if self.draft_kv_dtype not in ("auto", "fp8"):
            raise ValueError("DSpark draft_kv_dtype must be auto or fp8")
        if self.calibration_profile is not None and (
            not isinstance(self.calibration_profile, str)
            or not self.calibration_profile
            or not self.confidence_schedule
        ):
            raise ValueError(
                "DSpark calibration_profile requires a path and confidence_schedule=True"
            )

    def validate_draft_kv(self, config):
        if self.draft_kv_dtype == "auto":
            return
        spec = config.speculative_config
        target_dtypes = ("fp8", "fp4")
        if (
            config.hf_config.model_type != "deepseek_v41_text"
            or config.kv_cache_dtype not in target_dtypes
            or spec is None
            or spec.method != "dspark"
            or config.plugin_config is not None
        ):
            raise ValueError(
                f"draft_kv_dtype={self.draft_kv_dtype} requires native DeepSeek-V4.1 "
                f"DSpark with {' or '.join(t.upper() for t in target_dtypes)} target KV"
            )
        from atom.models.deepseek_v41.draft_kv import validate_fp8_draft_support

        validate_fp8_draft_support(config)

    def validate_draft_window(self, config):
        """Refuse a `draft_window_state` this deployment cannot keep, at startup."""
        if not self.draft_window_state:
            return
        from atom.spec_decode.draft_window import draft_window_refusal

        reason = draft_window_refusal(config)
        if reason is not None:
            raise ValueError(f"--dspark-config draft_window_state: {reason}")

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "DSparkConfig":
        """Build from the ``--dspark-config`` JSON dict.

        ``cfg`` maps directly onto this dataclass' fields; unknown keys raise so
        typos fail fast."""
        cfg = cfg or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(cfg) - allowed
        if unknown:
            raise ValueError(
                f"Unknown --dspark-config key(s): {sorted(unknown)}. "
                f"Supported keys: {sorted(allowed)}"
            )
        return cls(**cfg)


EPLB_COMMUNICATORS = (
    "rccl",
    "mori_io_fabric",
    "mori_io_rdma",
    "mori_cco",
    "symm_mem",
)


@dataclass
class EPLBConfig:
    """EPLB sub-config (vLLM-style: enable + config object)."""

    load_window_size: int = 1000
    rebalance_interval: int = 3000
    rebalance_layers_per_chunk: int = 64
    num_redundant_experts: int = 0
    rebalance_min_balancedness: float = 2.0
    rebalance_balancedness_agg: str = "min"
    p2p_batch_chunk_size: int = 32
    # Placement policy for spending the redundant-expert budget:
    #   "naive"  -> greedy replicate + balanced_packing (spread thinly)
    #   "biased" -> fully replicate top-K hottest experts to all GPUs
    #               (K = num_redundant // num_gpus, per-node in multi-node)
    #   "swap"   -> no redundant experts, one node, dp_size == ep_size: expert
    #               swaps across ranks from the live placement on the load
    #               since the start, then frozen for good once none gains
    placement_policy: str = "naive"
    # The order of each GPU's slots, on top of `naive` or `biased`, MegaMoE
    # only; refused with `swap` and on other MoE backends (which GPU holds an
    # expert and its replica counts do not change):
    #   "none"       -> the policy's own order
    #   "remote_first" -> by load, most first, an expert whose rows its own GPU
    #                     sends counted for less, for MegaMoE's large-input
    #                     kernel, which takes a GPU's experts in slot order
    #                     (`eplb_slot_order`)
    slot_order: str = "none"
    # Also place the drafter's MoE layers (DSpark / MTP): a placement of
    # their own (`ExpertPlacement`) on their own load window and count, at
    # the target's rebalance points; a permutation of the draft's experts over
    # its slots (the draft keeps no redundant slots).
    include_draft_layers: bool = False
    # Expert weight migration transport backend:
    #   "rccl"           -> torch.distributed batch_isend_irecv on a dedicated
    #                       RCCL migration group (default, synchronous only)
    #   "symm_mem"       -> automatic MoRI symmetric-memory selection:
    #                       mori_cco -> mori_io_fabric -> mori_io_rdma
    #   "mori_cco"       -> MoRI CCO symmetric window (DevCommHandle flat LSA VA
    #                       batched Triton peer-pointer P2P copy, single LSA/fabric)
    #   "mori_io_fabric" -> MoRIIO BackendType.FABRIC over fabric_alloc
    #                       symmetric VMM buffers (intra-node & cross-node
    #                       Helios scale-up fabric)
    #   "mori_io_rdma"   -> MoRIIO BackendType.RDMA sender-push batch_write over
    #                       a single pre-registered staging slab (IB/RoCE)
    communicator: str = "rccl"
    # Run expert weight transfers on a background thread/stream (one layer per
    # step) and commit in-place on the main thread. Requires a non-RCCL
    # communicator ('symm_mem', 'mori_cco', 'mori_io_fabric', or 'mori_io_rdma').
    use_async: bool = False

    def __post_init__(self):
        self.load_window_size = int(self.load_window_size)
        assert self.load_window_size > 0, "eplb.load_window_size must be > 0"
        self.rebalance_interval = int(self.rebalance_interval)
        assert self.rebalance_interval > 0, "eplb.rebalance_interval must be > 0"
        assert (
            self.rebalance_interval >= self.load_window_size
        ), "eplb.rebalance_interval must be >= eplb.load_window_size"
        self.rebalance_layers_per_chunk = int(self.rebalance_layers_per_chunk)
        assert (
            self.rebalance_layers_per_chunk > 0
        ), "eplb.rebalance_layers_per_chunk must be > 0"
        self.num_redundant_experts = int(self.num_redundant_experts)
        assert (
            self.num_redundant_experts >= 0
        ), "eplb.num_redundant_experts must be >= 0"
        self.rebalance_min_balancedness = float(self.rebalance_min_balancedness)
        self.rebalance_balancedness_agg = (
            str(self.rebalance_balancedness_agg).lower().strip()
        )
        assert self.rebalance_balancedness_agg in {
            "min",
            "mean",
        }, "eplb.rebalance_balancedness_agg must be one of {'min','mean'}"
        self.p2p_batch_chunk_size = int(self.p2p_batch_chunk_size)
        assert self.p2p_batch_chunk_size > 0, "eplb.p2p_batch_chunk_size must be > 0"
        self.placement_policy = str(self.placement_policy).lower().strip()
        assert self.placement_policy in {
            "naive",
            "biased",
            "swap",
        }, "eplb.placement_policy must be one of {'naive','biased','swap'}"
        assert (
            self.placement_policy != "swap" or self.num_redundant_experts == 0
        ), "eplb.placement_policy 'swap' needs num_redundant_experts == 0"
        self.slot_order = str(self.slot_order).lower().strip()
        assert self.slot_order in {
            "none",
            "remote_first",
        }, "eplb.slot_order must be one of {'none','remote_first'}"
        assert (
            self.placement_policy != "swap" or self.slot_order == "none"
        ), "eplb.slot_order needs placement_policy 'naive' or 'biased' ('swap' keeps its own order)"
        if not isinstance(self.include_draft_layers, bool):
            raise TypeError(
                "eplb.include_draft_layers must be true or false, got "
                f"{self.include_draft_layers!r}"
            )
        self.communicator = str(self.communicator).lower().strip()
        assert self.communicator in set(EPLB_COMMUNICATORS), (
            f"eplb.communicator must be one of {EPLB_COMMUNICATORS}, "
            f"got {self.communicator!r}"
        )
        if not isinstance(self.use_async, bool):
            raise TypeError(
                f"eplb.use_async must be true or false, got {self.use_async!r}"
            )
        assert not (self.use_async and self.communicator == "rccl"), (
            "eplb.use_async=True cannot run with communicator='rccl' "
            "(background RCCL P2P collides with forward collectives / HIP graphs); "
            "use 'symm_mem', 'mori_cco', 'mori_io_fabric', or 'mori_io_rdma'."
        )

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "EPLBConfig":
        """Build from the ``--eplb-config`` JSON dict.

        ``cfg`` maps directly onto this dataclass' fields; unknown keys raise so
        typos fail fast."""
        cfg = cfg or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(cfg) - allowed
        if unknown:
            raise ValueError(
                f"Unknown --eplb-config key(s): {sorted(unknown)}. "
                f"Supported keys: {sorted(allowed)}"
            )
        return cls(**cfg)


DCP_COMM_BACKENDS = ("auto", "ag_rs", "a2a", "mailbox")


@dataclass
class DCPConfig:
    """DCP (Decode Context Parallel) sub-config: interleave granularity, query
    replication, output-merge placement and the merge collective backend --
    knobs that would otherwise each grow the top-level CLI surface."""

    interleave_size: int = 1
    enable_query_replication: bool = True
    enable_project_before_merge: bool = True
    # "auto" is resolved by Config: "mailbox" where it is validated, else "a2a".
    comm_backend: str = "auto"
    # Context-parallelize the MiniMax-M3 lightning indexer INSTEAD of the KV
    # cache: every rank scores all index heads over 1/P of the blocks, then an
    # all-to-all routes each head's candidates to the rank that owns it. Sparse
    # attention, KV geometry and MoE stay TP. Requires
    # decode_context_parallel_size == 1 -- see indexer_cp_unsupported_reason.
    indexer_dcp_only: bool = False

    def __post_init__(self):
        self.interleave_size = int(self.interleave_size)
        assert self.interleave_size >= 1, "dcp.interleave_size must be >= 1"
        self.indexer_dcp_only = bool(self.indexer_dcp_only)
        self.enable_query_replication = bool(self.enable_query_replication)
        self.enable_project_before_merge = bool(self.enable_project_before_merge)
        self.comm_backend = str(self.comm_backend)
        assert self.comm_backend in DCP_COMM_BACKENDS, (
            f"dcp.comm_backend must be one of {list(DCP_COMM_BACKENDS)}; "
            f"got {self.comm_backend!r}"
        )

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "DCPConfig":
        """Build from the ``--dcp-config`` JSON dict.

        ``cfg`` maps directly onto this dataclass' fields; unknown keys raise so
        typos fail fast."""
        cfg = cfg or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(cfg) - allowed
        if unknown:
            raise ValueError(
                f"Unknown --dcp-config key(s): {sorted(unknown)}. "
                f"Supported keys: {sorted(allowed)}"
            )
        return cls(**cfg)


def qrep_unsupported_reason(dcp_size: int, mxfp4_bmm: bool) -> str | None:
    """Why DCP query replication cannot run here, or None if it can.

    Kept a module-level pure function so it is unit-testable: the alternative,
    exercising it through ``Config.__post_init__``, needs a real model directory
    and an HF config. ``Config.__post_init__`` is its only production caller.
    """
    if dcp_size <= 1:
        # No DCP group means there is no AllGather Q to remove.
        return "decode_context_parallel_size <= 1 (no DCP group)"
    if mxfp4_bmm:
        # fp4 (mxfp4) absorbed BMM has a different scale structure.
        return "fp4 (mxfp4) BMM weights"
    return None


def q_proj_is_qrep_widened(q_proj, qrep_num_heads: int, qk_head_dim: int) -> bool:
    """Whether `q_proj` was actually built with `qrep_tp_override`.

    Requires both provenance (`q_proj.effective_tp_overridden`) and shape
    (`weight.shape[0] == qrep_num_heads * qk_head_dim`). Shape alone isn't
    enough: at `tp == dcp`, `override_tp_size` becomes 1 (a no-op), so a
    QREP-widened q_proj and a plain, never-sharded one end up the same
    width. Provenance alone isn't enough either: it says intent, not that
    the resulting shape is what `_local_q_proj`/`W_K_qrep` actually assume.

    Known residual gap: if `q_proj` is a wrapper that hides `.weight`
    (`getattr` returns None, e.g. GLM-5.3's `_ZeroRopePad`) while its
    wrapped linear actually was overridden, this returns False and the
    caller falls back to AllGather -- safe today because no wrapper of
    that shape is ever also wired to `qrep_tp_override`, but nothing here
    would catch a future model that combines both.

    Dependency-free so it stays importable, and testable, without triton/aiter.
    """
    if not getattr(q_proj, "effective_tp_overridden", False):
        return False
    weight = getattr(q_proj, "weight", None)
    return weight is not None and weight.shape[0] == qrep_num_heads * qk_head_dim


# Quant types `make_row_view` narrows safely for a single-partition q_proj
# (unquantized/per_Tensor never hit its per-output-channel branch there;
# per_1x128/per_Token are the two it explicitly handles). Named, not
# imported from aiter's QuantType enum, so this stays importable without
# triton/aiter; the aiter side is pybind11-bound but its members' `.name` is
# this same string.
_ROW_SLICEABLE_QUANT_TYPE_NAMES = frozenset(
    {"No", "per_Tensor", "per_1x128", "per_Token"}
)


def q_proj_has_row_sliceable_scale(q_proj) -> bool:
    """Whether `_local_q_proj`'s row view can safely narrow `q_proj`'s scale.

    `make_row_view` narrows a 2D per-output-channel `weight_scale` only for
    `per_1x128`/`per_Token`; anything else (e.g. mxfp4's `per_1x32`) raises
    `NotImplementedError` on first use. `qrep_unsupported_reason`'s mxfp4
    gate only checks a global env var, not any layer's actual quant type, so
    this catches it per layer instead.

    Keyed on `quant_type` alone, not `weight_scale`'s presence/shape:
    `quant_type` is set unconditionally in `LinearBase.__init__`, but
    `weight_scale` is not -- the online-quant-streaming path
    (`source_quant_dtype` set) defers building it to
    `process_weights_after_loading`, well after this runs. Reading
    `weight_scale is None` as "safe" there would be checking a scale that
    does not exist yet, not one that will never exist.
    """
    name = getattr(getattr(q_proj, "quant_type", None), "name", None)
    return name is None or name in _ROW_SLICEABLE_QUANT_TYPE_NAMES


def qrep_enabled_for_layer(
    wants_qrep: bool, q_proj, qrep_num_heads: int, qk_head_dim: int
) -> bool:
    """The per-layer QREP decision, kept testable on its own: asserting only
    `q_proj_is_qrep_widened`'s behavior can't catch the `and` being dropped
    (or weakened) at the call site. Also requires `q_proj_has_row_sliceable_scale`
    so a layer that is genuinely QREP-widened but whose on-disk quant type
    `_local_q_proj` cannot row-slice falls back to AllGather instead of
    raising the first time prefill runs.
    """
    return (
        wants_qrep
        and q_proj_is_qrep_widened(q_proj, qrep_num_heads, qk_head_dim)
        and q_proj_has_row_sliceable_scale(q_proj)
    )


def qrep_for_step(
    qrep_enabled: bool, use_seg_mla: bool, is_prefill: bool, prefill_qrep: bool
) -> bool:
    """Whether this forward produces the DCP group's query heads locally (QREP)
    instead of gathering them.

    Decode always does when the layer has QREP. Prefill reaches the QREP-aware
    branch only as sparse (DSA) prefill -- dense prefill takes the MHA path and
    never gathers q -- and joins only under ``ATOM_DCP_PREFILL_QREP``
    (``prefill_qrep``). The seg path is excluded because its q_out is allocated
    at the per-rank head count. Pure so the prefill clause can be pinned by a
    test instead of living only as an inline expression.
    """
    return qrep_enabled and not use_seg_mla and (not is_prefill or prefill_qrep)


# The FP4 cache dtypes: "fp4" is MXFP4 (e2m1 + e8m0 per 32), "nvfp4" is NVFP4
# (e2m1 + e4m3 per 16).
FP4_CACHE_DTYPES = ("fp4", "nvfp4")


def kv_cache_torch_dtype(kv_cache_dtype: str) -> torch.dtype:
    """The torch dtype a ``kv_cache_dtype`` cache is stored in: uint8 for the FP4
    caches (packed bytes, which aiter's ``d_dtypes`` has no entry for), else aiter's
    entry."""
    if kv_cache_dtype in FP4_CACHE_DTYPES:
        return torch.uint8
    from aiter import dtypes

    return dtypes.d_dtypes[kv_cache_dtype]


def _check_fp4_kv(kv_cache_dtype: str, *, is_m3: bool, is_v41: bool) -> None:
    """``--kv-cache-dtype fp4`` (MXFP4) is MiniMax-M3.1's to ask for and DeepSeek-V4.1's
    own, and ``nvfp4`` is MiniMax-M3's (DeepSeek-V3/R1 MLA's has already become its MLA
    page format, `Config._check_kv_cache_dtype`); each is refused for every other model.
    The guard admits the MiniMax-M3 architecture and
    ``minimax_m3.config.validate_runtime_config`` then refuses what is not M3.1
    (a model with dense attention layers)."""
    if kv_cache_dtype == "fp4" and not (is_m3 or is_v41):
        raise ValueError(
            "--kv-cache-dtype fp4 is supported by MiniMax-M3.1 and DeepSeek-V4.1 only"
        )
    if kv_cache_dtype == "nvfp4" and not is_m3:
        # DeepSeek-V3/R1 MLA's nvfp4 was already turned into its MLA page
        # format (`Config._check_kv_cache_dtype`).
        raise ValueError(
            "--kv-cache-dtype nvfp4 is supported by MiniMax-M3 and DeepSeek-V3/R1 "
            "MLA only"
        )


def resolve_draft_kv_dtype(
    target_dtype: str, *, own_pool: bool, requested: str | None = None
) -> str:
    """The KV dtype of a speculative draft's pages.

    A draft with a pool of its own (``own_pool``) takes the dtype it ``requested``
    (``--spec-decode-kv-cache-dtype``), else the target's, except bf16 under an FP4
    target (fp4 / nvfp4), which has no draft layout. A draft in the target's pool has the
    target's dtype and cannot request another.
    """
    # argparse restricts the flag; a Python caller can pass anything
    if requested not in (None, "bf16", "fp8"):
        raise ValueError(
            f"speculative kv_cache_dtype must be 'bf16' or 'fp8', got {requested!r}"
        )
    if not own_pool:
        if requested is not None and requested != target_dtype:
            raise ValueError(
                f"--spec-decode-kv-cache-dtype {requested} differs from "
                f"--kv-cache-dtype {target_dtype}, but this draft caches in the "
                "target's KV pool and cannot have its own dtype"
            )
        return target_dtype
    if requested is not None:
        return requested
    return "bf16" if target_dtype in FP4_CACHE_DTYPES else target_dtype


def indexer_cp_unsupported_reason(
    arches,
    tp_size: int,
    num_kv_heads: int,
    sparse_block_size: int,
    dcp_size: int,
    enable_tbo_decode: bool,
    plugin_mode: bool = False,
    dp_attention: bool = False,
) -> str | None:
    """Why MiniMax-M3 indexer-only context parallelism cannot run here, or None.

    Pure and module-level for the same reason as ``qrep_unsupported_reason``:
    the alternative is a real model directory and an HF config.

    Note the DCP relationship is EXCLUSIVE, not a prerequisite. This shards the
    indexer's block scoring; real DCP shards the KV cache itself (BlockManager
    scales the prefix-cache hash granularity by dcp_world_size), and M3 has no
    DCP-aware attention path at all. The two cannot both own the context axis.

    ``plugin_mode`` belongs here rather than only in ``indexer_cp_enabled``
    because this gate is what clears the FLAG. Leaving it set under a bridge
    left the config claiming CP while the runtime gate silently served TP, so
    the startup line an A/B is diagnosed from ("indexer_dcp_only enabled") said
    the opposite of what ran -- and ``compute_hash`` keyed on a value the model
    never used.
    """
    if not any("MiniMaxM3" in str(a) for a in arches):
        return "not a MiniMax-M3 model"
    if plugin_mode:
        # The vLLM/SGLang bridges run ATOM's own linear.py and minimax_m3/model.py, so
        # the flag would widen index_q underneath them -- and both reshape it
        # with a ``view`` on the width they assume, yielding 4x the rows with no
        # error. ``indexer_cp_enabled`` refuses them at runtime; this clears the
        # flag so nothing downstream (log line, compile hash) disagrees.
        return "plugin mode (the vLLM/SGLang bridges keep the TP indexer path)"
    if dp_attention:
        # `tp_size` is still -tp here: CoreManager folds it into DP later, and each
        # rank then runs attention at TP 1 with every index head and no replica.
        return (
            "--enable-dp-attention (attention runs at TP 1: each rank scores all "
            "index heads over its own requests, so no index K is replicated)"
        )
    if dcp_size > 1:
        return (
            "decode_context_parallel_size > 1 (KV-cache DCP owns the context "
            "axis; indexer_dcp_only replaces it, it does not extend it)"
        )
    if tp_size != num_kv_heads:
        # Below TP4 a rank holds >1 kv head, which the candidate merge and the
        # gluon decode kernel both reject (they assume per-rank num_kv_heads
        # == 1). Above it the group is a strided subset of TP -- not wired yet.
        return (
            f"tensor_parallel_size ({tp_size}) != num_key_value_heads "
            f"({num_kv_heads}); v1 supports only the square case"
        )
    if sparse_block_size != 128:
        return f"sparse_block_size {sparse_block_size} != 128"
    # Speculative decoding is deliberately NOT rejected. The whole chain takes
    # max_query_len as a runtime argument and validates against it --
    # indexer_context_scores, local_candidate_keys, merge_candidate_keys --
    # and ``tests/gpu/model_ops/test_indexer_cp_parity.py`` pins torch.equal against
    # the native kernel at both qlen 1 and qlen 4 (EAGLE3 with 3 draft tokens).
    #
    # Rejecting it is also a throughput loss, though NOT for the reason an
    # earlier revision of this comment gave. That version claimed drafting
    # "fills the MMA tile" (1x1 = 6% -> 4x4 = 100%). Measured on MI355X, both
    # arms run the score kernel at 5.5-7.5 TB/s against an ~8 TB/s roof: the
    # kernel is BANDWIDTH-bound, never MMA-starved, and the CP win is the 4x
    # byte ratio (every rank reads 1/P of the blocks from a REPLICATED one-head
    # index cache). The tile width does matter, but with the opposite sign --
    # both kernels size the dot's N as max(16, next_pow2(heads * query_len)), so
    # TP's N is 16 for every qlen <= 16 (flat: 90.2/92.2/90.8us at q=1/4/8)
    # while CP's doubles at q=5 (20.3/20.4/24.0us). q=4 is CP's exact fill point
    # and free; q=8 costs it 17% for nothing. Pair this flag with MTP3.
    if enable_tbo_decode:
        # Two ubatch threads issuing all-to-alls on one group with no ordering
        # discipline deadlock. The exchange runs in decode top-k only, so
        # prefill-only TBO keeps it.
        return "decode TBO (two-batch overlap)"
    return None


_HF_SCALAR_TYPES = (bool, int, float, str, type(None))
# A value that does not key the cache. The sentinel itself is never hashed,
# so its identity (not its repr) is all that matters.
_HF_UNKEYED = object()


def _hf_keyable(value):
    """``value``'s cache-key form, or ``_HF_UNKEYED`` if it does not key.

    A scalar keys by value, and a flat list / tuple of scalars by its ordered
    contents. Anything else -- a nested object, a dict, a list of non-scalars
    -- keys nothing on its own.
    """
    if isinstance(value, _HF_SCALAR_TYPES):
        return value
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, _HF_SCALAR_TYPES) for item in value
    ):
        return tuple(value)
    return _HF_UNKEYED


def _hf_dict_entries(mapping) -> tuple:
    """A dict-valued config field's sorted scalar entries, one level deep.

    ``rope_parameters`` / ``rope_scaling`` is what this is for: it holds the
    YaRN ``factor`` and ``mscale_all_dim`` that ``deepseek_v2`` folds into
    ``self.scaling``, a Python float the traced graph bakes in as a constant,
    so two checkpoints that differ only there must not share an artifact.
    Entries whose value is itself a dict or a list of non-scalars key nothing,
    and sorting by key keeps the factor independent of insertion order.
    """
    return tuple(
        (str(key), keyed)
        for key, item in sorted(mapping.items(), key=lambda kv: str(kv[0]))
        if (keyed := _hf_keyable(item)) is not _HF_UNKEYED
    )


def _hf_config_fields(config) -> tuple:
    """A config's public keyable fields, sorted by name.

    ``config`` is a config object, or a plain mapping: ``PretrainedConfig.from_dict``
    can leave ``text_config`` as the raw mapping, which
    ``_normalize_minimax_m3_text_config`` converts only for the MiniMax-M3
    exports. Any other type raises through ``vars`` rather than silently
    keying nothing.
    """
    items = config.items() if isinstance(config, Mapping) else vars(config).items()
    out = []
    for name, value in sorted(items, key=lambda kv: str(kv[0])):
        name = str(name)
        if name.startswith("_"):
            continue
        if isinstance(value, Mapping):
            out.append((name, _hf_dict_entries(value)))
        else:
            keyed = _hf_keyable(value)
            if keyed is not _HF_UNKEYED:
                out.append((name, keyed))
    return tuple(out)


def _hf_architecture_factor(hf_config) -> tuple:
    """The HF model-config values that key the compile cache.

    Every public scalar (and flat list / tuple of scalars, and the scalar
    entries of dict-valued fields) of the backbone's text config, plus the
    top-level config when that is a separate object. ``num_hidden_layers``,
    widths, head and expert counts and per-layer patterns decide how many
    weights the traced graph takes and their shapes; scalars such as the norm
    eps or the routing scale are baked into it as constants. Two checkpoints of
    one architecture run the same model code, so without them two that differ
    only in such values (e.g. the layer count) can hash identically.

    The rule is deliberately conservative: metadata such as
    ``transformers_version`` keys too, which costs at most a cold compile when
    it changes. Private attributes (``_name_or_path``, ``_commit_hash``) are
    skipped so the key does not move with where the checkpoint is mounted, as
    are nested objects (sub-configs, dtypes); ``quantization_config`` is keyed
    by ``quant_config.compute_hash()`` and, as a dict on the HF config, by the
    one-level rule as well.
    """
    text_config = getattr(hf_config, "text_config", None)
    if text_config is None or text_config is hf_config:
        return (_hf_config_fields(hf_config),)
    return (_hf_config_fields(hf_config), _hf_config_fields(text_config))


def _check_connector_settings(kv_transfer_config: dict) -> None:
    """Refuse at startup a setting the backend a connector resolves to refuses.

    A backend that resolves by its settings (`umbp_pool` at share_ratio 0) takes
    only its resolved mode's settings. An unnamed or unknown connector is not
    judged here: the factory says so when it builds it.
    """
    try:
        name = KVConnectorFactory.canonical_name(kv_transfer_config.get("kv_connector"))
    except ValueError:
        return
    KVConnectorFactory.resolve_backend(name, kv_transfer_config)


def _resolve_mono_poll_sleep_units(kv_copies: bool) -> int | None:
    """The Mono mailbox retry spacing a model runner of this deployment sets
    before it imports ``atom.mono.polling`` (which reads it once; only the
    variable's vocabulary, ``polling_env``, is imported here):
    ``COPY_SAFE`` where a KV transfer or offload connector copies beside the
    Mono kernels (``kv_copies``) and ATOM_MONO_POLL_SLEEP_UNITS is unset;
    None: the variable as the runner inherits it (as set, or ``DEFAULT``). A
    bad value is rejected; one below ``COPY_SAFE`` beside such copies is
    warned about once."""
    units = polling_env.units(os.environ.get(polling_env.ENV))
    if not kv_copies:
        return None
    if not os.environ.get(polling_env.ENV, "").strip():
        return polling_env.COPY_SAFE
    if units < polling_env.COPY_SAFE:
        logger.warning(
            "%s=%d beside a KV transfer or offload connector: Mono mailbox "
            "polls back off less than %d, and values below %d hung beside "
            "concurrent KV copies in the reproducer (ROCm/ATOM#3369).",
            polling_env.ENV,
            units,
            polling_env.COPY_SAFE,
            polling_env.COPY_SAFE,
        )
    return None


# Below this per-forward token budget a DWDP forward cannot hide the pull of
# the peers' experts (12-08, M3.1-Flash on MI355X: 32K prompts at MNBT 32K left
# 0.36 s of waiting per forward, MNBT 64K under 25 ms).
DWDP_MIN_BATCHED_TOKENS = 65536
# The DSpark drafts DWDP takes, by their normalized architecture: those whose
# layers have no MoE (a dense MLP each). A draft MoE layer would hold one EP
# slice with nothing staging the rest; DeepSeek-V4 / V4.1's DSpark blocks are
# MoE. Deliberately not `_STANDALONE_DSPARK_ARCHS`, though the same today: a
# standalone draft with MoE layers added there must stay refused here.
DWDP_DENSE_DSPARK_DRAFTS = frozenset(
    {
        "DSparkMiniMaxDraftModel",
        "K3DSparkModel",
        "K3DSparkGQAModel",
        "K3DSparkGQASWAModel",
    }
)


def _dwdp_gfx() -> str:
    # The live GPU, not `get_gfx()`, which follows GPU_ARCHS (a build setting).
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def is_muse_spark_hf(hf_config) -> bool:
    """Whether ``hf_config`` describes a Muse Spark model."""
    return getattr(hf_config, "model_type", "") in (
        "muse_spark",
        "muse_spark_text",
    ) or "MuseSparkForConditionalGeneration" in (
        getattr(hf_config, "architectures", None) or ()
    )


def _muse_attn_backend_hash_factor(backend: str, hf_config):
    """Compile-hash factor for ``Config.muse_attn_backend``.

    Keyed for Muse Spark models (their attention path depends on it) and for
    any explicit non-default backend; a non-Muse model on the default ``auto``
    keeps its existing cache hash so unrelated compile caches do not invalidate."""
    if backend == "auto":
        if hf_config is None:
            # Before hf_config is populated we cannot tell a non-Muse model
            # apart from a Muse one: keep the factor rather than risk a stale
            # non-Muse artefact for Muse.
            return ("muse_attn_backend", backend)
        if not is_muse_spark_hf(hf_config):
            return None
    return ("muse_attn_backend", backend)


@dataclass
class Config:
    model: str
    trust_remote_code: bool = False
    max_num_batched_tokens: int = 16384
    long_prefill_token_threshold: int = 0
    attn_prefill_chunk_size: int = 16384
    # Tokens between rungs of the state-checkpoint ladder, shared by every
    # Pool.STATE class. Must be a multiple of the prefix-cache hash block size
    # (snapped, with a warning, in BlockManager).
    #   >0  a rung every N tokens
    #    0  state checkpointing off entirely
    #   -1  no interval rungs, but the demand rung and the prompt-end anchor
    #       still place checkpoints
    # See BlockManager.checkpointers_at.
    state_checkpoint_interval_tokens: int = 8192
    # Whether a refused hit may place a rung of its own. Off leaves the
    # prompt-end anchor as the only placement; the rung reads back far less
    # often than the anchor, so its worth is an open question — see
    # `StateSlotPool.mark_speculative` for the measurement and
    # `BlockManager._record_checkpoint_demand` for the placement.
    state_checkpoint_demand: bool = True
    # DeepSeek-V4.1 decoder SWA bounded replay
    # (models/deepseek_v41/bounded_replay.py). On by default;
    # --no-decoder-swa-bounded-replay turns it off. No effect on other models.
    enable_decoder_swa_bounded_replay: bool = True
    # Muse Spark hybrid KV: the sliding-window layers keep only their window in a small second pool (atom/model_engine/swa_window.py).
    # On by default where it applies (swa_hybrid_reason says why not); --no-muse-swa-hybrid-kv forces the single-pool layout.
    muse_swa_hybrid_kv: bool = True
    # Muse Spark gfx950 FP8 attention backend: "auto" (FlyDSL when available and eligible, else the Triton/Gluon path),
    # "flydsl" (FlyDSL only) or "legacy" (Triton/Gluon path, A/B control).
    muse_attn_backend: str = "auto"
    # With that layout, the unified pool: the windows a finished request leaves for its conversation's next turn are kept as checkpoints in the paged
    # pool (PAGE units that compete with the prefix cache's blocks in one LRU) instead of as retained tails the SWA pool is sized for; the SWA pool then
    # only serves the running requests (model_engine/swa_window_checkpoint.py). On by default where the hybrid layout applies; --no-swa-window-checkpoint keeps retained tails.
    swa_window_checkpoint: bool = True
    # With that checkpoint and the Mooncake Store offload, the SWA tails the Store keeps beside the KV chunks are read out of the window images in the paged pool
    # (kv_transfer/offload/muse_swa.py) instead of out of window pages the SWA pool keeps pinned for each save: the pool then reserves no holds. On with the
    # checkpoint; --no-swa-tail-from-image keeps the held windows. No effect without --swa-window-checkpoint.
    swa_tail_from_image: bool = True
    # `PagedStateCheckpointSpec` of those checkpoints: the runner sizes it, `EngineCore` carries it to the scheduler (None: no checkpoints).
    swa_window_checkpoint_spec: Any = None
    # The fewest rows the forward that finishes a prompt runs: one that resumes
    # closer to the prompt's end starts that much earlier, recomputing rows
    # the cache already holds (`BlockManager.replay_start`). Set by the model,
    # not a flag: V4.1's decoder bounded replay reads the last `window` rows.
    min_final_prefill_rows: int = 0
    # The tokens before a replaying forward a backend reads (`Replay.history_ids`).
    # Set by the model: V4.1's Engram n-gram lookback.
    replay_history_tokens: int = 0
    # How far below a prefix hit with no state checkpoint behind it a prefill
    # starts to rebuild that state exactly (`BlockManager.replay_start`), 0 =
    # such a hit is not taken. Set by the model, not a flag: DeepSeek-V4's
    # window receptive field under ATOM_DSV4_STATE_REPLAY (`deepseek_v4_replay`).
    state_replay_tokens: int = 0
    # How a prefill rebuilds the per-request state on a fresh slot, so a resume
    # needs no checkpoint behind it (`BlockManager._joint_kv_boundary`); None
    # where it cannot. Declared by the state's provider, not a flag
    # (`per_request_state.state_rebuild`): the ring of a DSpark draft window
    # kept as per-request state.
    state_rebuild: StateRebuild | None = None
    # DeepSeek-V4.1 encoder SWA bounded replay: a prefix hit keeps no state
    # checkpoint and rebuilds it by recomputing the window rows below the hit
    # (`--encoder-swa-bounded-replay`). On by default;
    # --no-encoder-swa-bounded-replay keeps checkpoints. No effect on other models.
    enable_encoder_swa_bounded_replay: bool = True
    scheduler_delay_factor: float = 0.0
    # Prefill admission (`--prefill-admit-policy`): "interval" keeps
    # ATOM_PREFILL_DECODE_INTERVAL and the coalescer; "adaptive" replaces both
    # with the rent-or-buy rule in prefill_delayer.py. With a positive interval
    # or "adaptive", ATOM_PREFILL_INITIAL_RAMP=1 releases full chunks ahead of
    # them while every rank can fill one (prefill_delayer.py, "Initial ramp").
    prefill_admit_policy: str = "interval"
    max_num_seqs: int = 512
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    decode_context_parallel_size: int = 1
    dcp_config: DCPConfig = field(default_factory=DCPConfig)
    pipeline_parallel_size: int = 1
    prefill_context_parallel_size: int = 1
    # Ulysses shards tokens and exchanges them for heads around attention.
    # Its workers form AITER's PCP process group; see `pcp_group_size`.
    sequence_parallel_size: int = 1
    enforce_eager: bool = False
    # Number of vocabulary positions that carry a real token. A checkpoint
    # whose embedding matrix is padded up to a friendlier width -- Qwen3 rounds
    # 151665 up to 151936 -- leaves the tail rows holding whatever the padding
    # was initialised to, which is neither zero nor -inf, so sampling can land
    # on an id the tokenizer cannot decode. Take it from the tokenizer, not
    # from the model card. 0 means "not padded", which is the right answer for
    # every model whose embedding matrix matches its tokenizer.
    true_vocab_size: int = 0
    # Sleep (`release_memory`) normally frees the weights and the KV pool and
    # recaptures the decode CUDA graphs on wake. Set this to keep both
    # allocated instead, so the addresses the graphs captured stay valid and
    # nothing is recaptured -- recapture is what faults under expandable
    # segments.
    #
    # The cost is that sleep no longer returns that memory to the allocator, so
    # a colocated trainer that sleeps the rollout engine to get its memory back
    # will not get it back. That is why it is opt-in. No effect under
    # `enforce_eager`, where there are no graphs to keep valid.
    sleep_keeps_memory_resident: bool = False
    hf_config: PretrainedConfig = field(init=False)
    generation_config: GenerationConfig = field(init=False)
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    bos_token_id: int = -1
    eos_token_id: int = -1
    stop_token_ids: list[int] = field(default_factory=list)
    kv_cache_block_size: int = 16
    num_kvcache_blocks: int = -1
    # A MoRIIO producer's state transfer slots, sized by the runner.
    state_transfer_slots: int = field(default=0, init=False)
    # The Mono mailbox retry spacing a model runner's entrypoint sets before
    # atom.mono.polling is imported (_resolve_mono_poll_sleep_units); None:
    # as the runner inherits it.
    mono_poll_sleep_units: int | None = field(default=None, init=False)
    # The weight cache daemon the launch's main process found or started for
    # its ranks (weight_cache.session.open_session); None: they load from disk.
    weight_cache_session: dict | None = field(default=None, init=False)
    kv_cache_dtype: str = "bf16"
    # The MLA KV page format when it is not the one `kv_cache_dtype` names:
    # "nvfp4" (`--kv-cache-dtype nvfp4` on DeepSeek MLA), with kv_cache_dtype
    # then "fp8" for everything else it sets. None otherwise.
    mla_kv_format: str | None = field(default=None, init=False)
    index_cache_dtype: str | None = None
    # FP4 physical layout, resolved before config is sent to scheduler/workers.
    # DSA permits an explicit OPUS opt-in; V4/V4.1 follow their scorer backend.
    index_cache_layout: str | None = None
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enable_log_stats: bool = True
    enable_request_context_metrics: bool = False
    # --sampler-independent-noise: sample a fresh exponential noise row per
    # stochastic token of an unfiltered temperature batch instead of broadcasting
    # one row, so ordinary n=1 requests (not only fan-out siblings and
    # speculative verification) are sampled independently. Off by default; the
    # option costs a (num_tokens, vocab_size) float32 allocation per sampler
    # call and changes the RNG stream. The top-k/top-p path already samples
    # per-token noise, so the option is inert there by design; greedy tokens never
    # sample noise. The lossless verify (ATOM_SPEC_LOSSLESS_SAMPLING) samples
    # every request on its own noise stream, keyed by its request id, whether
    # this is on or off. Native ATOM engine only.
    sampler_independent_noise: bool = False
    # Seconds between engine-status lines. Validated > 0 by EngineStats.
    throughput_log_interval: float = 10.0
    # Forwards between engine-status lines, replacing the clock above when
    # positive. For offline / MLPerf runs comparing one DP rank's lines against
    # another's; the clock lands on a different step number on each rank.
    throughput_log_interval_steps: int = 0
    # Requests in the sliding window behind the status line's prefix-cache hit
    # rate. Validated > 0 by EngineStats.
    cache_hit_rate_window: int = 1000
    enable_dynamic_chunking: bool = False
    # None reads ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR once the feature is on; see
    # `_resolve_dynamic_chunking`.
    dynamic_chunking_smooth_factor: float | None = None
    # Floor for solved chunks. Every extra chunk re-pays the cached-prefix
    # rebuild, so the floor is what bounds that amplification.
    dynamic_chunking_min_chunk_size: int = 4096
    # Mix prefill chunks and decode seqs into the same forward pass. DeepSeek-V4
    # only (`_validate_mixed_prefill_decode` refuses the rest at launch). Off:
    # the scheduler emits prefill-only or decode-only batches as before.
    enable_mixed_prefill_decode: bool = False
    port: int = 8006
    torch_profiler_dir: str | None = field(
        default_factory=lambda: envs.ATOM_TORCH_PROFILER_DIR
    )
    compilation_config: CompilationConfig = field(default_factory=CompilationConfig)
    quant_config: QuantizationConfig = field(init=False)
    asyncio_mode: bool = False
    # Queue finished sequences on outputs_queue; only its readers turn it on
    # (LLMEngine.add_request for step / generate, and asyncio_mode).
    keep_finished_outputs: bool = False
    mark_trace: bool = False
    load_dummy: str | None = None
    enable_expert_parallel: bool = False
    fake_eplb: bool = False
    # Width the MoE shards experts for when DP-attention simulates a deployment
    # wider than the box (set by CoreManager); 0 = not simulating.
    # `parallel_config.data_parallel_size` stays the real rank count, since it
    # sizes the process group and the token collectives.
    dp_logical_size: int = 0
    master_addr: str = "127.0.0.1"
    enable_dp_attention: bool = False
    # Distributed Weight Data Parallelism: the DP engines (TP 1, pure DP) run
    # every step on their own, with no cross-rank collective in the forward.
    # See `_init_dwdp`.
    enable_dwdp: bool = False
    # DP request-routing strategy used by CoreManager to pick an engine rank:
    # "round_robin" | "least_requests" (default) | "least_tokens" |
    # "prefix_spread". Only has an effect when more than one DP engine rank is
    # launched. See atom/model_engine/engine_core_mgr.py:_select_dp_rank_locked
    # and, for "prefix_spread", atom/model_engine/dp_routing/prefix_spread.py. The literal
    # default must stay in sync with engine_core_mgr.DP_LB_DEFAULT (config.py
    # cannot import it without a cycle: engine_core_mgr imports Config).
    dp_load_balance: str = "least_requests"
    # `share_cache` only: place by the lockstep step time a request adds
    # (`LockstepCostPlacement`) on an aggregated engine loading a Mooncake
    # Store, instead of the backlog rule. Off by default; its costs were fitted
    # on DeepSeek-V4.1-Flash DEP8.
    dp_share_cache_lockstep: bool = False
    # MoE expert-parallel layout policy. When True, MoE EP computes ranks in the
    # flattened DP x TP device space (and shared-expert fusion is disabled,
    # because the fused shared expert assumes the per-DP MoE layout). The vLLM
    # plugin sets this when EP is enabled; native ATOM and other plugins use the
    # per-DP MoE layout and leave it False. Set by the frontend in
    # atom/plugin/config.py, not queried via is_vllm() at the call site.
    moe_ep_flatten_tp_across_dp: bool = False
    torch_dtype: torch.dtype = field(init=False)
    speculative_config: SpeculativeConfig | None = None
    kv_transfer_config: dict = field(default_factory=dict)
    # Set by the engine before it starts its workers: where they ring its KV
    # progress doorbell (`progress_doorbell.serve`); None where it serves none.
    kv_progress_doorbell_addr: str | None = field(default=None, init=False)
    offload_min_load_tokens: int | None = field(default=None, init=False)
    # A frontend's own stable form of its speculative config, which the offload
    # PAGE namespace hashes in place of `speculative_config`: only the frontend
    # knows which of its fields differ between processes. None hashes
    # `speculative_config` itself, as native ATOM does.
    offload_speculative_config: Any = None
    kv_events_config: KVEventsConfig = field(default_factory=KVEventsConfig.from_env)
    # DSpark runtime knobs. Built once in the parent from --dspark-config (see
    # EngineArgs) and pickled into every worker. Read sites use `config.dspark.*`
    # (no os.environ lookups). Defaults to all-off.
    dspark: DSparkConfig = field(default_factory=DSparkConfig)

    enable_tbo: bool = False
    enable_tbo_decode: bool = False
    enable_low_latency: bool = False
    # Routed MoE transport selection. ``auto`` preserves the historical
    # behavior (MoRI when importable, otherwise gather/scatter). ``rccl`` uses
    # a graph-safe pre-routed collective for uniform decode, variable-size
    # gather/scatter for matching DP/EP groups, and dynamic routed all-to-all
    # for other prefill/mixed topologies.
    moe_all2all_backend: str = "auto"
    # Post-routing routed-MoE implementation. This is deliberately separate
    # from all2all backend/mode: Mega owns dispatch, both GEMMs, and combine.
    moe_backend: str = "standard"
    runner_qualname: str = "atom.model_engine.model_runner.ModelRunner"
    # Disable AITER's custom IPC all-reduce path during distributed setup.
    # This is a public runner option so callers do not need to patch AITER
    # internals when a platform cannot provide HIP IPC handles.
    disable_custom_all_reduce: bool = False
    # The runners take weight syncs and say which they cannot
    # (`get_worker_capabilities`), as RLHFModelRunner does: EngineCore asks
    # them once, at startup. Set by AsyncLLMEngine.
    weight_sync_runner: bool = False
    # EPLB master switch + sub-config
    eplb_enable: bool = False
    eplb_config: EPLBConfig = field(default_factory=EPLBConfig)

    # only use for plugin mode
    plugin_config: PluginConfig | None = None
    # only for quark_online_quantization
    online_quant_config: dict | None = None
    hf_overrides: dict[str, Any] | None = None

    # Intra-GPU prefill/decode disaggregation
    enable_rapidserve: bool = False
    # Serve the vision encoder alone, without an engine core (`encoder_only.py`)
    encoder_only: bool = False
    # ZMQ IPC address: decode PUSH → prefill PULL (BlockAssignment messages)
    disagg_d2p_addr: str = ""
    # ZMQ IPC address: prefill PUSH → decode PULL (PrefillDone messages)
    disagg_p2d_addr: str = ""
    # Bootstrap round 1: prefill PUSH → decode PULL (weight IPC handles)
    disagg_weight_ipc_addr: str = ""
    # Bootstrap round 1 ACK: decode PUSH → prefill PULL (signals weights freed)
    disagg_weight_ack_addr: str = ""
    # Bootstrap round 2: prefill PUSH → decode PULL (kvcache_args + num_blocks)
    disagg_kvcache_ipc_addr: str = ""
    # True for the decode process in disagg mode: skip GPU weight/kvcache allocation.
    disagg_is_decode: bool = False
    # Name of the shared-memory region used for dynamic CU partitioning.
    # Both prefill and decode processes open this to exchange batch sizes.
    disagg_cu_shm_name: str = ""
    # Override max_num_seqs for the prefill process in disagg mode.
    # When None, prefill inherits the base max_num_seqs.
    disagg_prefill_max_num_seqs: int | None = None
    # When True (and enable_rapidserve=True), use CU-masked streams + shm
    # coordination between prefill and decode. When False (default),
    # use plain separate streams with no CU masking.
    disagg_constrained: bool = False

    @property
    def tp_world_size(self) -> int:
        """Number of TP worker processes actually launched.

        `tensor_parallel_size` is the *logical* width -- how many shards every
        weight is cut into. Under `--fake-eplb` on a box with fewer visible
        devices than `-tp`, only the first `tp_world_size` of those shards get
        a process, reproducing the first N devices of the larger deployment.
        See `atom/distributed/simulated_tp.py`.

        Gated on `fake_eplb` because such a run's output is garbage anyway;
        without it, an oversized `-tp` keeps raising in ModelRunner instead of
        silently running smaller. A property, not a field: `enable_dp_attention`
        rewrites `tensor_parallel_size` after Config is built.
        """
        tp = self.tensor_parallel_size
        if not self.fake_eplb:
            return tp
        # Does not create a CUDA context, so it is safe in the parent process.
        visible = torch.cuda.device_count()
        return visible if 0 < visible < tp else tp

    @property
    def pcp_group_size(self) -> int:
        return pcp_group_size_of(self)

    def _tp_node_slice(self) -> tuple[int | None, int]:
        """`(tensor_parallel_size_local, tensor_parallel_rank)` for this node.

        In plugin mode the host framework launches and places the TP workers,
        and `parallel_config` may be the host's own object (vLLM's has neither
        field). Cross-node TP is a native-server feature, so a plugin run is
        always the single-node case: all ranks from rank 0.
        """
        if self.plugin_config is not None:
            return None, 0
        pc = self.parallel_config
        return pc.tensor_parallel_size_local, pc.tensor_parallel_rank

    @property
    def tp_size_local(self) -> int:
        """TP worker processes on this node: fewer than `tp_world_size` when
        one TP group spans several nodes."""
        local, _ = self._tp_node_slice()
        return self.tp_world_size if local is None else local

    @property
    def tp_rank_start(self) -> int:
        """First TP rank on this node; it runs `tp_size_local` ranks from here."""
        return self._tp_node_slice()[1]

    @property
    def is_multinode_tp(self) -> bool:
        return self.tp_size_local < self.tp_world_size or self.tp_rank_start > 0

    def _check_multinode_tp(self) -> None:
        if self._tp_node_slice() == (None, 0):
            return
        pc = self.parallel_config
        local, start, tp = self.tp_size_local, self.tp_rank_start, self.tp_world_size
        if local < 1 or tp % local or start % local or not 0 <= start < tp:
            raise ValueError(
                f"--tensor-parallel-size-local {local} and --tensor-parallel-rank "
                f"{start} must cut -tp {tp} into whole, equal per-node slices"
            )
        if not self.is_multinode_tp:
            return
        unsupported = [
            name
            for name, used in (
                ("data parallelism", pc.data_parallel_size > 1),
                ("--enable-dp-attention", self.enable_dp_attention),
                ("pipeline parallelism", self.pipeline_parallel_size > 1),
                ("prefill context parallelism", self.prefill_context_parallel_size > 1),
                ("--fake-eplb", self.fake_eplb),
                ("RapidServe", self.enable_rapidserve),
            )
            if used
        ]
        if unsupported:
            raise ValueError(
                "tensor parallelism across nodes does not support "
                + ", ".join(unsupported)
            )
        if pc.data_parallel_base_port == 0 or pc.data_parallel_master_ip in (
            "127.0.0.1",
            "localhost",
        ):
            raise ValueError(
                "tensor parallelism across nodes needs --data-parallel-master-ip "
                "set to the address of the node that runs TP rank 0, and the "
                "same nonzero --data-parallel-base-port on every node"
            )

    @property
    def capture_sizes(self) -> list[int]:
        """The declared CUDAGraph capture ladder, in batch sizes.

        Declared, not schedulable -- `mixed_budget.captured_decode_sizes`
        drops what the scheduler's bounds can never produce at a request's
        tokens on the rank (`num_tokens_per_req`). Under decode TBO a bucket
        past 2 is even, as `max_num_seqs` is (`decode_bucket_splits`).
        """
        declared = self.compilation_config.cudagraph_capture_sizes
        if declared:
            sizes = list(declared)
        elif len(self.compilation_config.cuda_graph_sizes) == 1:
            top = self.compilation_config.cuda_graph_sizes[0]
            sizes = list(range(1, 9)) + list(range(16, top + 1, 16))
        else:
            sizes = list(self.compilation_config.cuda_graph_sizes)
        if not self.enable_tbo_decode:
            return sizes
        return sorted({s + s % 2 if s > 2 else s for s in sizes})

    def _resolve_throughput_step_interval(self) -> None:
        """Keep the step trigger to the topologies it has been validated on.

        Two different reasons, and only the first is a hard one. PP replaces
        `busy_loop` outright (`pp_engine_core.py`), so `bump_step` is never
        reached and the line would go silent after announcing a logging mode.
        RapidServe and P/D are a scope choice: `PrefillEngineCore` and
        `DecodeEngineCore` inherit the base loop and override only a step
        method, `_process_engine_step` and `_process_engine_step_inner`
        respectively, so the counter would in fact advance there --
        it is simply untested, and a step number nobody has lined up across a
        disaggregated pair is worth less than the clock. Degrade rather than
        raise: a stale flag in a shared launch script must not stop a server
        from starting.
        """
        if self.throughput_log_interval_steps <= 0 or not self.enable_log_stats:
            # Nothing to warn about with the line itself off: the fallback a
            # warning would name is the clock, which is equally silent.
            self.throughput_log_interval_steps = 0
            return
        # Shared with the P/D classifier rather than re-derived here. It walks
        # a MultiConnector's nested entries (a prefill node carries `kv_role`
        # one level down with nothing at the top) and tolerates any shape,
        # which this blob needs: it is user-supplied CLI JSON, and raising
        # would take the server down at construction. It also keys on the
        # connector name, because an offload tier legally takes `kv_producer`
        # and `kv_consumer` while running the loop that counts.
        from atom.kv_transfer.disaggregation.pd_producer import (
            disaggregated_kv_role,
        )

        kv_role = disaggregated_kv_role(self)
        if self.pipeline_parallel_size > 1:
            reason = (
                f"pipeline_parallel_size is {self.pipeline_parallel_size}, which "
                "replaces the busy loop that counts the forwards"
            )
        elif self.enable_rapidserve:
            reason = "RapidServe is not covered by the step counter yet"
        elif kv_role is not None:
            reason = f"a P/D engine (kv_role={kv_role}) is not covered yet"
        else:
            return
        logger.warning(
            "throughput_log_interval_steps=%d ignored because %s; the "
            "engine-status line stays on the %.1fs clock. Step-aligned "
            "windows are supported on the base and DP engines only.",
            self.throughput_log_interval_steps,
            reason,
            self.throughput_log_interval,
        )
        self.throughput_log_interval_steps = 0

    @property
    def end_token_ids(self) -> tuple[int, ...]:
        """Every token ID that terminates generation on this deployment."""
        return tuple(
            sorted(
                {
                    i
                    for i in (self.eos_token_id, *self.stop_token_ids)
                    if i is not None and i >= 0
                }
            )
        )

    def _init_dwdp(self) -> None:
        """Validate DWDP: pure-DP engines (TP 1, no DP attention, no EP) that
        each run a whole forward alone on one node, as a P/D prefill instance
        (aggregated only with ATOM_DWDP_AGGREGATED). Called from
        `prepare_config`, once the DP topology is final."""
        from atom.kv_transfer.disaggregation.pd_producer import (
            disaggregated_kv_role,
        )
        from atom.model_ops.fused_moe.dwdp import (
            HW_QUEUES_ENV,
            SDMA_ENGINE_ENV,
            dwdp_hw_queues,
            sdma_engine_default,
        )
        from atom.process_env import expandable_segments

        pc = self.parallel_config
        dp = pc.data_parallel_size
        local = pc.data_parallel_size_local
        spec = self.speculative_config
        role = disaggregated_kv_role(self)
        # A P/D producer's DSpark drafter only writes the draft's context KV
        # for the consumer: it never proposes, so it issues no DP collective.
        dspark_producer = (
            spec is not None and role == "kv_producer" and spec.use_dspark()
        )
        draft = spec.draft_model_hf_config.architectures[0] if dspark_producer else None
        checks = (
            (dp < 2, f"--data-parallel-size {dp}: DWDP needs at least 2 engines"),
            (self.tensor_parallel_size != 1, "--tensor-parallel-size must be 1"),
            (self.enable_dp_attention, "--enable-dp-attention is not supported"),
            (self.enable_expert_parallel, "expert parallelism is not supported"),
            (self.pipeline_parallel_size != 1, "pipeline parallelism is not supported"),
            (
                self.prefill_context_parallel_size != 1
                or self.decode_context_parallel_size != 1
                or self.sequence_parallel_size != 1,
                "PCP / DCP / SP are not supported",
            ),
            (
                spec is not None and not dspark_producer,
                (
                    "speculative decoding is supported only as a P/D kv_producer "
                    "with a DSpark drafter"
                ),
            ),
            (
                dspark_producer and self.dspark.draft_window_state,
                "--dspark-config draft_window_state is not supported",
            ),
            (
                dspark_producer and draft not in DWDP_DENSE_DSPARK_DRAFTS,
                (
                    f"the DSpark draft {draft} has MoE layers, or is not known "
                    "to have none; supported drafts: "
                    f"{', '.join(sorted(DWDP_DENSE_DSPARK_DRAFTS))}"
                ),
            ),
            (self.eplb_enable, "EPLB is not supported"),
            (self.enable_tbo or self.enable_tbo_decode, "TBO is not supported"),
            (self.moe_backend == "mega", "--moe-backend mega is not supported"),
            (self.enable_mixed_prefill_decode, "mixed prefill/decode is not supported"),
            (
                local != dp,
                (
                    "DWDP runs on one node: --data-parallel-size-local must equal "
                    "--data-parallel-size"
                ),
            ),
            (role == "kv_consumer", "a P/D decode instance cannot run DWDP"),
            (
                role != "kv_producer" and not envs.ATOM_DWDP_AGGREGATED,
                (
                    "DWDP serves P/D prefill (kv_role kv_producer): aggregated, "
                    "every decode step pulls every peer's experts; set "
                    "ATOM_DWDP_AGGREGATED=1 to run it anyway"
                ),
            ),
            (
                envs.ATOM_USE_TRITON_MOE or envs.ATOM_USE_TRITON_MOE_A4W4,
                (
                    "ATOM_USE_TRITON_MOE / ATOM_USE_TRITON_MOE_A4W4 read their own "
                    "expert layouts, which the staged expert table does not replace"
                ),
            ),
            (self.enable_rapidserve, "RapidServe is not supported"),
            (self.dp_logical_size > 0, "simulated DP is not supported"),
            (self.weight_sync_runner, "the weight-sync runner is not supported"),
            (is_plugin_mode(), "plugin mode is not supported"),
            (
                not self.enforce_eager,
                (
                    "--enforce-eager is required: the expert prefetch is not "
                    "captured in CUDA graphs"
                ),
            ),
            (
                expandable_segments(),
                "expandable segments cannot be shared over CUDA IPC",
            ),
            (
                envs.ATOM_DP_LM_HEAD_MODE == "argmax",
                "ATOM_DP_LM_HEAD_MODE=argmax shards the LM head across DP",
            ),
            (
                self.dp_share_cache_lockstep,
                "--dp-share-cache-lockstep models engines that step together",
            ),
        )
        for bad, reason in checks:
            if bad:
                raise ValueError(f"--enable-dwdp: {reason}.")
        # MXFP4 experts only, checked once the layers are built (`dwdp.py`).
        gfx = _dwdp_gfx()
        if gfx != "gfx950":
            raise ValueError(f"--enable-dwdp: validated on gfx950 only, not {gfx}.")
        if envs.ATOM_DP_DISPATCH_DEPTH > 0:
            logger.warning(
                "--enable-dwdp: ATOM_DP_DISPATCH_DEPTH paces dispatch for "
                "lockstep DP engines; it has no use here."
            )
        if self.max_num_batched_tokens < DWDP_MIN_BATCHED_TOKENS:
            logger.warning(
                "--enable-dwdp: --max-num-batched-tokens %d; every forward pulls "
                "every peer's experts once, which a forward of fewer than about "
                "%d tokens does not hide.",
                self.max_num_batched_tokens,
                DWDP_MIN_BATCHED_TOKENS,
            )
        # Mono's own deployment check (`data_parallel_size == 1`) keeps it off
        # here; its programs would bypass the staging in FusedMoE.
        if envs.is_set("ATOM_MONO_ENABLE") and envs.ATOM_MONO_ENABLE:
            logger.warning(
                "--enable-dwdp: ATOM_MONO_ENABLE=1 has no effect; mono needs DP = 1."
            )
        elif not envs.is_set("ATOM_MONO_ENABLE"):
            logger.info("--enable-dwdp: mono stays off; it needs DP = 1.")
        # The workers start with both defaults (`dwdp_worker_env`).
        engine, default = os.environ.get(SDMA_ENGINE_ENV), sdma_engine_default()
        if engine not in (None, default):
            logger.warning(
                "--enable-dwdp: %s=%s; on this HIP the expert pulls from "
                "several peers may then share an SDMA engine (default %s).",
                SDMA_ENGINE_ENV,
                engine,
                default,
            )
        queues = os.environ.get(HW_QUEUES_ENV)
        if queues is not None and envs.gpu_max_hw_queues() < dwdp_hw_queues(dp):
            logger.warning(
                "--enable-dwdp: %s=%r with -dp %d; some streams may then share a "
                "hardware queue and wait for each other (%d queues avoid it).",
                HW_QUEUES_ENV,
                queues,
                dp,
                dwdp_hw_queues(dp),
            )

    def _init_sequence_parallel(self) -> None:
        """Validate Ulysses SP, which runs over AITER's PCP process group."""
        sp = self.sequence_parallel_size
        if self.parallel_config.data_parallel_size != 1 or self.enable_dp_attention:
            raise ValueError(
                "Ulysses SP currently requires data_parallel_size=1 without "
                "--enable-dp-attention: the DP MoE forward path does not "
                "gather/scatter SP token shards."
            )
        if self.tensor_parallel_size != 1:
            raise ValueError(
                f"--sequence-parallel-size {sp} requires --tensor-parallel-size 1: "
                "Ulysses SP requires unsharded attention projections."
            )
        if self.pipeline_parallel_size != 1:
            raise ValueError("Ulysses SP is not validated with pipeline parallelism.")
        if self.enable_expert_parallel:
            raise ValueError("Ulysses SP is not validated with expert parallelism.")
        if self.prefill_context_parallel_size != 1:
            raise ValueError(
                "--sequence-parallel-size and --prefill-context-parallel-size "
                "both claim the same rank dimension; set only one."
            )
        if self.enable_tbo or self.enable_tbo_decode:
            raise ValueError("Ulysses SP does not support TBO token slicing.")
        if self.compilation_config.level == CompilationLevel.DYNAMO_AS_IS:
            raise ValueError(
                "Ulysses SP does not support --level 1: fullgraph cannot trace "
                "its decode token gather."
            )
        # Each rank reads its token shard from the shared input buffer.
        if self.max_num_batched_tokens % sp:
            raise ValueError(
                f"--sequence-parallel-size {sp} must divide "
                f"--max-num-batched-tokens ({self.max_num_batched_tokens})."
            )
        # Also keeps each TR_HYBRID decode token bucket one (bs, q=1) request
        # bucket, which the inline-recorded sp_attention_fp8 relies on.
        if self.speculative_config is not None:
            raise ValueError(
                "Ulysses SP does not support speculative decoding: draft model "
                "inputs and auxiliary hidden states are not sequence-sharded."
            )
        if self.kv_transfer_config:
            raise ValueError(
                "Ulysses SP does not support KV transfer or offload connectors: "
                "they address KV by TP rank, while each SP rank holds 1/SP of "
                "the KV heads."
            )
        if self.enable_rapidserve:
            raise ValueError(
                "Ulysses SP does not support --enable-rapidserve: it hands KV "
                "over by TP rank only."
            )
        # Every vision tower but MiniMax-M3's is built from this config; M3
        # builds none under SP (`image_input_refusal`) and serves text.
        if getattr(self.hf_config, "_multimodal_config", None) is not None:
            raise ValueError(
                "Ulysses SP does not support multimodal checkpoints: it does "
                "not shard the inputs_embeds a vision tower feeds the model."
            )
        hf_text = get_hf_text_config(self.hf_config)
        if attn_family(hf_text) is not Family.MHA:
            raise ValueError(
                "Ulysses SP supports MHA models only; MLA and recurrent "
                "attention do not exchange SP token shards."
            )
        from atom.distributed.ulysses_sp import sp_head_shards

        heads = hf_text.num_attention_heads
        if heads % sp:
            raise ValueError(
                f"--sequence-parallel-size {sp} does not shard the {heads} "
                "query heads evenly."
            )
        sp_head_shards(getattr(hf_text, "num_key_value_heads", None) or heads, sp)

    def _init_moe_backend(self) -> None:
        self.moe_backend = self.moe_backend.strip().lower()
        if self.moe_backend not in ("standard", "mega"):
            raise ValueError(
                "moe_backend must be one of {'standard', 'mega'}, "
                f"got {self.moe_backend!r}"
            )
        # Under Ulysses SP, `mega` selects SP MegaMoE (sp_mega_moe.py) instead.
        if self.moe_backend != "mega" or self.sequence_parallel_size > 1:
            return
        if not self.enable_expert_parallel:
            # Pure TP runs the same kernel in its TP mode.
            if (
                self.tensor_parallel_size < 2
                or self.pipeline_parallel_size > 1
                or self.parallel_config.data_parallel_size > 1
                # DP attention turns TP into DP later (layout_engines).
                or self.enable_dp_attention
                or self.prefill_context_parallel_size > 1
            ):
                raise ValueError(
                    "moe_backend='mega' without expert parallelism or "
                    "--sequence-parallel-size needs TP >= 2 without PP, DP, "
                    "DP attention or PCP"
                )
            # Prefill TBO launches run exclusive (`tbo_exclusive`); decode
            # TBO's graph replays cannot.
            if self.enable_tbo_decode:
                raise ValueError(
                    "moe_backend='mega' on pure TP does not support decode TBO "
                    "(--enable-tbo all)"
                )
            # The shuffled shared-expert copies are derived once, at load.
            if self.weight_sync_runner:
                raise ValueError(
                    "moe_backend='mega' on pure TP does not support a runner "
                    "that sleeps or syncs weights (AsyncLLMEngine)"
                )
            # RapidServe's decode runner imports its weights over IPC after the
            # MegaMoE setup, which needs them processed.
            if self.enable_rapidserve:
                raise ValueError(
                    "moe_backend='mega' on pure TP does not support "
                    "--enable-rapidserve"
                )
            return
        if self.moe_all2all_backend == "rccl":
            raise ValueError(
                "moe_backend='mega' owns its MoRI transport and cannot use the "
                "experimental RCCL prepare/finalize backend"
            )
        # MegaMoE returns each rank the full routed sum of its own rows. Under TP
        # attention every rank holds the same rows, and the MoE's TP all-reduce
        # would add that sum once per rank.
        if self.tensor_parallel_size > 1 and not self.enable_dp_attention:
            raise ValueError(
                "moe_backend='mega' needs distinct rows on each expert-parallel "
                "rank; pass --enable-dp-attention with -tp > 1"
            )

    def _resolve_dcp_comm_backend(self) -> None:
        """``dcp.comm_backend="auto"``: the mailbox combine where it has been
        validated (gfx950, DCP > 1, no decode TBO, not plugin mode), else
        all-to-all. An explicit backend is kept as given, except an explicit
        ``mailbox`` in plugin mode, which rebinds its DCP group after the model
        is built and so takes all-to-all. Runs after ``_resolve_tbo``, so
        ``enable_tbo_decode`` is final here."""
        dcp = self.dcp_config
        if (
            dcp.comm_backend == "mailbox"
            and self.decode_context_parallel_size > 1
            and is_plugin_mode()
        ):
            logger.warning(
                "DCP comm_backend 'mailbox' is unavailable in plugin mode; "
                "merging with 'a2a'"
            )
            dcp.comm_backend = "a2a"
        if dcp.comm_backend != "auto":
            # The mailbox combine spins in-kernel on its peers; next to decode
            # TBO's comm-stream collectives that is unverified.
            assert not (
                self.decode_context_parallel_size > 1
                and self.enable_tbo_decode
                and dcp.comm_backend == "mailbox"
            ), (
                "DCP comm_backend 'mailbox' with decode TBO (--enable-tbo all) is "
                "unverified. Use --enable-tbo (prefill only) or comm_backend 'a2a'."
            )
            return
        if self.decode_context_parallel_size <= 1:
            reason = "no DCP"
        elif is_plugin_mode():
            reason = "plugin mode"
        elif self.enable_tbo_decode:
            reason = "decode TBO (--enable-tbo all)"
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            gfx = get_gfx_runtime()
            reason = None if gfx == "gfx950" else f"validated on gfx950 only, not {gfx}"
        dcp.comm_backend = "a2a" if reason else "mailbox"
        if self.decode_context_parallel_size > 1:
            logger.info(
                "DCP comm_backend auto -> %s%s",
                dcp.comm_backend,
                f" ({reason})" if reason else "",
            )

    def __post_init__(self):
        if self.sequence_parallel_size < 1:
            raise ValueError("sequence_parallel_size must be at least 1")
        if envs.ATOM_DSV41_A8W4_ATTN not in ("auto", "off"):
            raise ValueError("ATOM_DSV41_A8W4_ATTN must be auto or off")
        self.moe_all2all_backend = (
            str(self.moe_all2all_backend or "auto").strip().lower()
        )
        if self.moe_all2all_backend not in ("auto", "mori", "rccl", "none"):
            raise ValueError(
                "moe_all2all_backend must be one of "
                "{'auto', 'mori', 'rccl', 'none'}, "
                f"got {self.moe_all2all_backend!r}"
            )
        self.prefill_admit_policy = self.prefill_admit_policy.strip().lower()
        if self.prefill_admit_policy not in PREFILL_ADMIT_POLICIES:
            raise ValueError(
                f"prefill_admit_policy must be one of {PREFILL_ADMIT_POLICIES}, "
                f"got {self.prefill_admit_policy!r}"
            )

        self._init_moe_backend()

        if isinstance(self.compilation_config, dict):
            self.compilation_config = CompilationConfig(**self.compilation_config)
        if isinstance(self.eplb_config, dict):
            self.eplb_config = EPLBConfig(**self.eplb_config)
        elif isinstance(self.eplb_config, EPLBConfig):
            # Normalize/validate even when constructed programmatically.
            self.eplb_config = EPLBConfig(**self.eplb_config.__dict__)
        else:
            raise TypeError("eplb_config must be EPLBConfig or dict")
        if isinstance(self.dcp_config, dict):
            self.dcp_config = DCPConfig(**self.dcp_config)
        elif isinstance(self.dcp_config, DCPConfig):
            # Normalize/validate even when constructed programmatically.
            self.dcp_config = DCPConfig(**self.dcp_config.__dict__)
        else:
            raise TypeError("dcp_config must be DCPConfig or dict")
        # assert os.path.isdir(self.model)

        # The forced-acceptance schedule spends its whole budget on the first
        # ceil(length - 1) positions, and the sampler can only accept what was
        # actually drafted. The DSpark confidence scheduler hands each request
        # its own verify length ell_r, so whenever ell_r falls below that many
        # positions the run quietly lands under the acceptance length it was
        # asked to reproduce (measured at length 3.78 over 7 positions: exact
        # while ell_r >= 3, 3.39 at ell_r = 2, 2.89 at ell_r = 1). ell_r is
        # chosen at runtime from the confidence head, so there is no upfront
        # check that would catch it -- and a benchmark reporting a number it
        # never hit is worse than one that refuses to start.
        if (
            self.speculative_config is not None
            and self.speculative_config.synthetic_acceptance_rates is not None
            and self.dspark.confidence_schedule
        ):
            raise ValueError(
                "Forced speculative acceptance (--spec-decode-acceptance-length "
                "/ --spec-decode-acceptance-rate) cannot be combined with the "
                "DSpark confidence scheduler (--dspark-config "
                "'{\"confidence_schedule\": true}'): it sizes each request's "
                "verify length at runtime, and a short one caps acceptance below "
                "the requested length with no way to detect it upfront. Drop "
                "confidence_schedule (and ragged, which needs it) for "
                "forced-acceptance runs."
            )

        # RapidServe (intra-GPU prefill/decode disagg) needs a specialized
        # runner in both the prefill and decode processes. Select it unless the
        # user explicitly overrode runner_qualname.
        if (
            self.enable_rapidserve
            and self.runner_qualname == "atom.model_engine.model_runner.ModelRunner"
        ):
            self.runner_qualname = (
                "atom.model_engine.model_runner.RapidServeModelRunner"
            )

        assert 1 <= self.tensor_parallel_size <= 8
        self._check_multinode_tp()
        if self.decode_context_parallel_size > 1:
            assert self.tensor_parallel_size % self.decode_context_parallel_size == 0, (
                f"tp_size ({self.tensor_parallel_size}) must be divisible by "
                f"dcp_size ({self.decode_context_parallel_size})"
            )
            # Spec-decode + DCP arch gating. Any speculative method (mtp /
            # eagle3 / dspark) runs a q>1 verify pass, and DCP decode with q>1
            # uses the round-robin CP (cprr) MLA kernel, which is persistent-only
            # and ships only on gfx950; on gfx942 the non-persistent fallback
            # ignores the cprr masking and silently produces WRONG output.
            if self.speculative_config is not None:
                from aiter.jit.utils.chip_info import get_gfx_runtime

                gfx = get_gfx_runtime()
                assert gfx == "gfx950", (
                    f"Speculative decode + DCP is only supported on gfx950 (needs "
                    f"the persistent cprr MLA kernel); got {gfx}. Disable DCP or "
                    f"speculative decode on this GPU."
                )
        # DCP KV-cache interleave granularity S. S=1 (default) = token-level
        # round-robin (unchanged). S>1 = block-level interleave; must divide the
        # KV block so each physical block holds an integer number of S-groups
        # (the (i//(S*W))*S + i%S local-index math relies on block_size % S == 0),
        # and only makes sense under DCP.
        assert 1 <= self.dcp_config.interleave_size <= self.kv_cache_block_size, (
            f"dcp_config.interleave_size ({self.dcp_config.interleave_size}) must "
            f"be in [1, kv_cache_block_size={self.kv_cache_block_size}]"
        )
        if self.dcp_config.interleave_size > 1:
            assert self.kv_cache_block_size % self.dcp_config.interleave_size == 0, (
                f"kv_cache_block_size ({self.kv_cache_block_size}) must be divisible "
                f"by dcp_config.interleave_size ({self.dcp_config.interleave_size})"
            )
            assert self.decode_context_parallel_size > 1, (
                "dcp_config.interleave_size > 1 only applies under DCP "
                f"(decode_context_parallel_size={self.decode_context_parallel_size})"
            )
            assert self.speculative_config is None, (
                "dcp_config.interleave_size > 1 (block-level DCP interleave) is "
                "incompatible with speculative decode (MTP/eagle/dspark): the q>1 "
                "verify cprr MLA kernel assumes token-level interleave. Use "
                "dcp_config.interleave_size=1 with speculative decode, or disable "
                "speculative decode for block-level interleave."
            )

        # DCP Query Replication (QREP) gating: turn the flag OFF (warn, not
        # error) for combinations that cannot use it, so it can default to on
        # without breaking mixed runs.
        if self.dcp_config.enable_query_replication:
            qrep_off = qrep_unsupported_reason(
                self.decode_context_parallel_size,
                envs.ATOM_USE_TRITON_MXFP4_BMM,
            )
            if qrep_off is not None:
                logger.warning(
                    "dcp_config.enable_query_replication disabled: %s not supported.",
                    qrep_off,
                )
                self.dcp_config.enable_query_replication = False
        assert 1 <= self.pipeline_parallel_size
        self.hf_config = get_hf_config(
            self.model, trust_remote_code=self.trust_remote_code
        )
        num_hidden_layers = getattr(self.hf_config, "num_hidden_layers", None)
        if num_hidden_layers is not None:
            assert num_hidden_layers >= self.pipeline_parallel_size, (
                f"num_hidden_layers ({num_hidden_layers}) must be >= "
                f"pipeline_parallel_size ({self.pipeline_parallel_size})"
            )
        if self.hf_overrides:
            self.hf_config.update(self.hf_overrides)
            logger.info("Applied HF config overrides: %s", self.hf_overrides)
        _normalize_minimax_m3_text_config(self.hf_config)
        # Multimodal config (full config with vision_config) for vision encoder init
        self.multimodal_config = getattr(self.hf_config, "_multimodal_config", None)
        _normalize_moe_config_fields(self.hf_config, self.model)
        if self.speculative_config is not None:
            _validate_dspark_draft_compatibility(
                self.hf_config, self.speculative_config
            )
        self._check_kv_cache_dtype()
        self.dspark.validate_draft_kv(self)
        if hasattr(self, "kv_transfer_config") and isinstance(
            self.kv_transfer_config, str
        ):
            import json

            try:
                self.kv_transfer_config = json.loads(self.kv_transfer_config)
            except json.JSONDecodeError:
                import ast

                self.kv_transfer_config = ast.literal_eval(self.kv_transfer_config)
        if (
            isinstance(self.kv_transfer_config, dict)
            and str(self.kv_transfer_config.get("kv_connector", "")).strip().casefold()
            == "multi"
        ):
            # Refuse a composite the engine cannot run now, not when a worker
            # builds it after the weights are loaded.
            validate_multi_config(self.kv_transfer_config)
        elif isinstance(self.kv_transfer_config, dict):
            _check_connector_settings(self.kv_transfer_config)
        KVConnectorFactory.validate_config(self)
        self.dspark.validate_draft_window(self)
        from atom.spec_decode.draft_window import ring_checkpoint_interval

        self.state_checkpoint_interval_tokens = ring_checkpoint_interval(
            self, self.state_checkpoint_interval_tokens
        )
        # after the CLI's JSON string ("{}" when unset) is parsed: the string
        # itself is truthy
        self.mono_poll_sleep_units = _resolve_mono_poll_sleep_units(
            bool(self.kv_transfer_config)
        )
        if self.sequence_parallel_size > 1:
            self._init_sequence_parallel()
        # transformers 5+ exposes rope_parameters; <5 often only rope_scaling + rope_theta.
        # Synthesize when missing or None so GPT-OSS YaRN (rope_type in rope_scaling) is preserved.
        if getattr(self.hf_config, "rope_parameters", None) is None:
            # Compatible with transformers < 5
            rope_params = getattr(self.hf_config, "rope_scaling", None) or {}
            rope_params = dict(rope_params)
            # rope_theta: GPT-OSS / LLaMA-style configs keep it on the root in <5
            rope_params["rope_theta"] = getattr(self.hf_config, "rope_theta", None)
            # rope_type: must NOT overwrite rope_scaling["rope_type"] (e.g. GPT-OSS YaRN).
            # transformers 4.x has no top-level rope_type; getattr(..., "default") was wrong.
            if "rope_type" not in rope_params and "type" in rope_params:
                rope_params["rope_type"] = rope_params["type"]
            if "rope_type" not in rope_params:
                rope_params["rope_type"] = getattr(
                    self.hf_config, "rope_type", "default"
                )
            self.hf_config.rope_parameters = rope_params

        self.generation_config = get_generation_config(self.model)
        if self.generation_config is not None and (
            (eos_ids := getattr(self.generation_config, "eos_token_id", None))
            is not None
        ):
            self.stop_token_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
        self.quant_config = QuantizationConfig(
            self.hf_config,
            self.online_quant_config,
            model=self.model,
        )
        # In plugin mode, supplement exclude_layers with vLLM's ignored_layers when
        # the HF quant config didn't produce any exclusions (non-quark quant methods).
        if (
            self.plugin_config is not None
            and self.plugin_config.vllm_config is not None
            and len(self.quant_config.exclude_layers) == 0
        ):
            vllm_ignored = getattr(
                self.plugin_config.vllm_config.quant_config, "ignored_layers", []
            )
            self.quant_config.exclude_layers = list(vllm_ignored)
        hf_config_max_position_embeddings = getattr(
            self.hf_config, "max_position_embeddings", 8192
        )
        if self.max_model_len is None:
            self.max_model_len = hf_config_max_position_embeddings
        else:
            self.max_model_len = min(
                self.max_model_len, hf_config_max_position_embeddings
            )
        # assert self.max_num_batched_tokens >= self.max_model_len
        if self.long_prefill_token_threshold > 0:
            if self.long_prefill_token_threshold > self.max_model_len:
                raise ValueError(
                    f"long_prefill_token_threshold "
                    f"({self.long_prefill_token_threshold}) cannot be greater "
                    f"than max_model_len ({self.max_model_len})."
                )
            if self.long_prefill_token_threshold < self.kv_cache_block_size:
                raise ValueError(
                    f"long_prefill_token_threshold "
                    f"({self.long_prefill_token_threshold}) must be >= "
                    f"kv_cache_block_size ({self.kv_cache_block_size})."
                )
        if not is_plugin_mode():
            if self.torch_profiler_dir is not None:
                os.makedirs(self.torch_profiler_dir, exist_ok=True)
                if os.environ.get("ROCPROFILER_REGISTER_ENABLED") == "0":
                    logger.warning(
                        "ROCPROFILER_REGISTER_ENABLED=0: the torch profiler "
                        "trace will have no GPU kernels; set it to 1 to profile"
                    )
            assert self.torch_profiler_dir is None or os.path.isdir(
                self.torch_profiler_dir
            ), f"torch_profiler_dir {self.torch_profiler_dir} is not a valid directory"

        # only for server mode or plugin mode(vllm)
        # for torch compile policy, plugin mode(vllm) uses the ATOM compile policy
        # for cuda graph capture, plugin mode(vllm) uses the vLLM's cuda graph capture policy
        if (
            not is_plugin_mode()
            or (self.plugin_config is not None and self.plugin_config.is_vllm)
        ) and self.compilation_config.level == CompilationLevel.PIECEWISE:
            self.compilation_config.set_splitting_ops_for_v1()
            # Default to TR_HYBRID, except V4.1 whose Engram stream fork/join
            # currently requires a FULL graph. Explicit choices are preserved.
            # splitting_ops/sizes still configure the level-3 backend.
            if self.compilation_config.cudagraph_mode is None:
                self.compilation_config.cudagraph_mode = (
                    CUDAGraphMode.FULL
                    if self.hf_config.model_type == "deepseek_v41_text"
                    else CUDAGraphMode.TR_HYBRID
                )
            self.compilation_config.init_with_cudagraph_sizes()

        self.torch_dtype = (
            self.hf_config.dtype
            if getattr(self.hf_config, "dtype", None) is not None
            else torch.bfloat16
        )

        # After the parse above: the P/D clause reads `kv_role` off
        # `kv_transfer_config`, which arrives from the CLI as a string.
        self._resolve_throughput_step_interval()
        if self.kv_transfer_config:
            # The offload namespace hashes the model's cache geometry. A worker
            # normalises `hf_config` while it builds the model (Kimi-K3 derives
            # `head_dim`, `ModelRunner.get_num_blocks` fills a missing one) and
            # the scheduler never does, so hashing the live config gives each a
            # different namespace and every scheduler lookup misses. Snapshot it
            # here, before the config is shipped to either process.
            from atom.kv_transfer.offload.config import (
                snapshot_kv_encoding,
                snapshot_page_hf_geometry,
            )

            self.offload_page_hf_geometry = snapshot_page_hf_geometry(self.hf_config)
            # Likewise how K and V are encoded (the RoPE settings above all):
            # llama.py adds a key to the live `rope_parameters` while a worker
            # builds the model.
            self.offload_kv_encoding = snapshot_kv_encoding(self.hf_config)
        self._resolve_offload_min_load_tokens()
        self._resolve_dynamic_chunking()
        self._resolve_tbo()
        self._check_pp_support()
        self._check_tbo_support()
        # After TBO is final: "auto" never picks the mailbox next to decode TBO.
        self._resolve_dcp_comm_backend()

        if self.speculative_config is not None:
            refusal = muse_dflash2_target_refusal(
                self.speculative_config, self.hf_config
            )
            if refusal is not None:
                raise ValueError(refusal)
            block_profile = self.speculative_config.block_drafter_profile
            if spec_uses_dflash2(self.speculative_config):
                self.speculative_config.dflash2_profile = self._dflash2_admission()
            dflash2_profile = self.speculative_config.dflash2_profile
            num_spec = self.speculative_config.num_speculative_tokens
            is_block = block_profile is not None
            draft_cfg = self.speculative_config.draft_model_hf_config
            if not is_block:
                # Sequential drafters (MTP / Eagle): one drafted token per
                # backbone pass, and the drafter just repeats that pass, so the
                # horizon is whatever the checkpoint declares -- else 8 for
                # plain MTP (a headroom cap; recipes run 3-5 today) and the
                # historic 4 for EAGLE.
                max_spec = _resolve_sequential_drafter_max_spec(self.speculative_config)
            else:
                # DSpark is a PARALLEL block drafter: all flavors
                # (inline V4, standalone K3 / Qwen3 / ...) share this path with
                # no per-model constants.
                train_block = getattr(draft_cfg, "dspark_block_size", None)
                if dflash2_profile is not None:
                    max_spec = dflash2_max_proposals(dflash2_profile)
                elif self.speculative_config.use_block_drafter_with_draft():
                    # Standalone draft: attends a paged sibling KV holding the
                    # full context, so the hard ceiling is a block cap the
                    # checkpoint may set, else a generous default.
                    max_spec = int(
                        getattr(draft_cfg, "dspark_max_block", None)
                        or _DSPARK_DEFAULT_MAX_BLOCK
                    )
                else:
                    # Inline draft (V4): attends a ROLLING target-KV window, so
                    # the hard ceiling is that window -- beyond it the
                    # [window ++ draft] block attention no longer fits its
                    # context. `sliding_window` may be present-but-None.
                    max_spec = int(
                        getattr(draft_cfg, "sliding_window", None)
                        or _DSPARK_DEFAULT_ROLLING_WINDOW
                    )
                # DFlash2 does not warn: a profile publishes every width up to
                # `dflash2_max_proposals` (Kimi's trains 5-token blocks and its
                # model card serves 8), and admission refuses anything wider.
                if (
                    dflash2_profile is None
                    and train_block
                    and num_spec is not None
                    and num_spec > train_block
                ):
                    logger.warning(
                        "num_speculative_tokens=%d exceeds the DSpark draft's "
                        "training block size (%d): accepted, but expect a lower "
                        "accepted length.",
                        num_spec,
                        train_block,
                    )
            if num_spec is None or num_spec < 1 or num_spec > max_spec:
                raise ValueError(
                    f"num_speculative_tokens must be between 1 and {max_spec}, "
                    f"got {num_spec}."
                )
        self._even_decode_requests()

        # DeepSeek V4: paper §3.6.1 mandates classical KV cache block_size =
        # a multiple of lcm(m, m'). For V4-Pro / V4-Flash lcm(4, 128) = 128;
        # we use 2*lcm = 256 so each block holds k1=256/4=64 CSA entries — the
        # FP4 paged-MQA-logits indexer kernels require kv_block_size=64 (so
        # NTPW=4 N-tiles share one physical block, N_PHYS=1). ATOM's
        # BlockManager + slot_mapping math assume one global block_size, so we
        # override `kv_cache_block_size` here when V4 is detected; the V4
        # attention builder enforces the same value.
        #
        # NOTE: cannot use `hf_config.model_type` for detection — `_CONFIG_REGISTRY`
        # maps "deepseek_v4" → "deepseek_v3" so model_type reads as "deepseek_v3".
        # Use the preserved `architectures` field (re-injected by get_hf_config,
        # line 567) which keeps the original "DeepseekV4ForCausalLM[NextN]" name.
        arches = getattr(self.hf_config, "architectures", None) or []
        is_deepseek_v4 = any(
            str(a).startswith(("DeepseekV4For", "DeepseekV4MTP", "DeepseekV4DSpark"))
            for a in arches
        )
        # The same test the attention builder and the offload layout use, so the
        # MXFP4 gate cannot disagree with them on an export that names itself
        # only in `text_config` or `model_type`.
        is_m3 = _is_minimax_m3_config(self.hf_config)
        _check_fp4_kv(
            self.kv_cache_dtype,
            is_m3=is_m3,
            is_v41=self.hf_config.model_type == "deepseek_v41_text",
        )
        if is_deepseek_v4:
            v4_block_size = 256
            if self.kv_cache_block_size != v4_block_size:
                self.kv_cache_block_size = v4_block_size
            if self.kv_cache_dtype == "fp8" and self.plugin_config is None:
                # aiter's V4 fp8 (2buff) KV exists only on gfx950 / gfx1250; elsewhere it
                # is bf16, decided here before the draft's dtype is resolved from it.
                from aiter.jit.utils.chip_info import get_gfx_runtime

                gfx = get_gfx_runtime()
                if gfx not in ("gfx950", "gfx1250"):
                    logger.warning(
                        "DeepSeek-V4 --kv_cache_dtype fp8 (2buff) is only supported "
                        "on gfx950 / gfx1250 (aiter op4/op5); got %r. Falling back to "
                        "a bf16 KV cache.",
                        gfx,
                    )
                    self.kv_cache_dtype = "bf16"

        # GLM-5.3-Flash's indexer caches one pooled key per `index_kpool`
        # tokens, so a KV block of B tokens needs only B // index_kpool index
        # rows. Those rows are what `deepgemm_fp8_paged_mqa_logits` pages over,
        # and it is correct only in its preshuffled layout, which requires the
        # row count per block to be a multiple of 16. B = 16 would give 4 rows
        # and force the index cache to be padded to one row per TOKEN, wasting
        # `index_kpool - 1` of every `index_kpool` rows. B = 64 gives exactly
        # 16. Same reasoning and same mechanism as the V4 override above: the
        # BlockManager and slot_mapping assume one global block size, so it is
        # set here and the attention builder sizes the index cache from it.
        is_glm5_next = any("Glm5Next" in str(a) for a in arches)
        if is_glm5_next:
            unsupported_features = _glm5_next_unsupported_features(self)
            if unsupported_features:
                raise ValueError(
                    "GLM-5.3-Flash text serving does not yet support "
                    f"{', '.join(unsupported_features)}"
                )
            index_kpool = int(getattr(self.hf_config, "index_kpool", 1) or 1)
            if index_kpool > 1:
                glm5_block_size = glm5_kpool_block_size(index_kpool)
                if self.kv_cache_block_size != glm5_block_size:
                    self.kv_cache_block_size = glm5_block_size

                # Turning sparsity off is an exact A/B only at or below
                # `index_topk`; past it the dense/token-granular fallback is a
                # DIFFERENT answer, not a slower one. Validate that at startup
                # rather than per forward: `max_model_len` already bounds
                # `max_seqlen_k`, so one check here replaces a branch on a
                # 45-layer hot path, and it fails the launch cleanly instead of
                # raising inside the model and taking the engine down with it
                # mid-batch -- which is what both `envs.py` and
                # `docs/environment_variables.md` describe as refusing the
                # request.
                index_topk = int(getattr(self.hf_config, "index_topk", 0) or 0)
                sparsity_off = []
                if not envs.ATOM_GLM5_KPOOL:
                    sparsity_off.append("ATOM_GLM5_KPOOL=0")
                if envs.ATOM_GLM5_FORCE_DENSE_MLA:
                    sparsity_off.append("ATOM_GLM5_FORCE_DENSE_MLA=1")
                if sparsity_off and index_topk and self.max_model_len > index_topk:
                    raise ValueError(
                        f"GLM-5.3-Flash: {', '.join(sparsity_off)} turns the "
                        "pooled sparse selection off, which matches the pooled "
                        f"path only while sequences stay at or below "
                        f"index_topk={index_topk}. max_model_len is "
                        f"{self.max_model_len}. Lower --max-model-len to "
                        f"{index_topk} for the comparison, or drop the "
                        "override."
                    )

        # MiniMax-M3 indexer-only context parallelism. Off by default: it trades
        # a fixed per-layer all-to-all for a large long-context score win, so it
        # is a loss below roughly batch*context ~ 1M tokens. Warn and fall back
        # rather than raise -- this is a performance flag, never correctness.
        # Ops override wins over the config field, in both directions.
        if envs.ATOM_M3_INDEXER_CP is not None:
            self.dcp_config.indexer_dcp_only = envs.ATOM_M3_INDEXER_CP == "1"
        if self.dcp_config.indexer_dcp_only:
            text_cfg = getattr(self.hf_config, "text_config", self.hf_config)
            sparse_cfg = getattr(text_cfg, "sparse_attention_config", None) or {}
            indexer_cp_off = indexer_cp_unsupported_reason(
                arches,
                self.tensor_parallel_size,
                getattr(text_cfg, "num_key_value_heads", 0),
                sparse_cfg.get("sparse_block_size", 0),
                self.decode_context_parallel_size,
                self.enable_tbo_decode,
                is_plugin_mode(),
                dp_attention=self.enable_dp_attention,
            )
            if indexer_cp_off is not None:
                logger.warning(
                    "dcp_config.indexer_dcp_only disabled: %s.", indexer_cp_off
                )
                self.dcp_config.indexer_dcp_only = False
            else:
                # Announce the ON case too. The "Engine kwargs" dump is emitted
                # before this runs (arg_utils.py), so it prints the pre-override
                # value -- reading it as the live setting is how an A/B ends up
                # comparing a config against itself.
                logger.info(
                    "dcp_config.indexer_dcp_only enabled: MiniMax-M3 indexer "
                    "scores all %d index heads over 1/%d of the blocks.",
                    getattr(text_cfg, "num_key_value_heads", 0),
                    self.tensor_parallel_size,
                )

        # Keep ``None`` intact until the model architecture is known so an
        # omitted index-cache option remains distinguishable from an explicit
        # fp8/bf16 override. Native single-node V4 defaults to the FP4 indexer
        # except on the GPUs without one (`NO_FP4_INDEX_ARCHS`). Plugin proxy
        # pools and KV-transfer region maps do not yet describe the separate
        # FP4 scale pool, so those integrations retain FP8 until their layouts
        # support it. Every other model keeps the historical KV-cache-dtype
        # default.
        if self.index_cache_dtype is None:
            if is_deepseek_v4:
                if self.plugin_config is None and not self.kv_transfer_config:
                    from aiter.jit.utils.chip_info import get_gfx_runtime

                    no_fp4 = get_gfx_runtime() in NO_FP4_INDEX_ARCHS
                    self.index_cache_dtype = "fp8" if no_fp4 else "fp4"
                else:
                    self.index_cache_dtype = "fp8"
            elif self.hf_config.model_type == "deepseek_v41_text":
                # CSA2 reads its index plane with the paged scorer and has no
                # other, so the plane's format does not follow the main pool's.
                # Only the default: an explicit value is carried through to the
                # V4.1 runtime gate, which refuses anything else before weights
                # load. Overriding it here would accept the flag and ignore it.
                self.index_cache_dtype = "fp8"
            else:
                # M3's FP4 KV needs the matching FP4 index (the FP4 attention reads the
                # selector's rows, which only that scorer sizes to match), which is
                # what following the KV dtype gives; an explicit other index dtype
                # is refused by `validate_runtime_config`.
                self.index_cache_dtype = self.kv_cache_dtype
        if self.index_cache_dtype == "nvfp4" and not is_m3:
            raise ValueError(
                "--index-cache-dtype nvfp4 is supported by MiniMax-M3 only"
            )
        if self.speculative_config is not None:
            from atom.spec_decode.draft_kv import draft_owns_kv_pool

            spec = self.speculative_config
            if (
                spec.kv_cache_dtype is not None
                and spec.method == "dspark"
                and self.hf_config.model_type == "deepseek_v41_text"
            ):
                # V4.1's draft reads windows from the target's pool and its attention
                # takes its dtype from DSparkConfig, never from this flag.
                raise ValueError(
                    "--spec-decode-kv-cache-dtype does not apply to a DeepSeek-V4.1 "
                    "DSpark draft, which caches in the target's KV pool. Its attention "
                    'dtype is --dspark-config \'{"draft_kv_dtype":"fp8"}\' '
                    "(default auto: BF16 drafting; fp8 needs an FP8 or FP4 target)"
                )
            # The one place the draft's pool and dtype are settled: everything
            # downstream (the draft builder, the proposer, the calibration identity)
            # reads `spec.draft_kv_dtype`.
            spec.draft_kv_dtype = resolve_draft_kv_dtype(
                self.kv_cache_dtype,
                own_pool=draft_owns_kv_pool(self),
                requested=spec.kv_cache_dtype,
            )
            from atom.models.minimax_m3.config import draft_dtype_moves

            # An M3 DSpark draft beside an NVFP4 KV moves as bytes of its own: Mooncake
            # P/D's pair_units refuses other draft units; the PAGE namespace hashes its dtype.
            if (
                spec.draft_kv_dtype != self.kv_cache_dtype
                and self.kv_transfer_config
                and not (is_m3 and draft_owns_kv_pool(self) and draft_dtype_moves(self))
                and not (
                    is_muse_dflash2_draft(spec)
                    and self.kv_cache_dtype == "fp8"
                    and spec.draft_kv_dtype == "bf16"
                    and draft_owns_kv_pool(self)
                    and self.kv_transfer_config.get("kv_connector") == "mooncake_store"
                    and self.kv_transfer_config.get("kv_role") == "offload"
                )
            ):
                # Not verified: no other KV connector or offload path (save,
                # restore, P/D transfer) has run with a draft whose dtype differs
                # from the target's. The flag has no fp4 / nvfp4 to match an FP4
                # target with.
                hint = (
                    ""
                    if self.kv_cache_dtype in FP4_CACHE_DTYPES
                    else ". Pass --spec-decode-kv-cache-dtype "
                    f"{self.kv_cache_dtype} to match the target"
                )
                exception = (
                    ", except a MiniMax-M3 DSpark draft beside an NVFP4 KV under "
                    + ", ".join(KVConnectorFactory.own_dtype_draft_connectors())
                    if is_m3
                    else ""
                )
                raise ValueError(
                    f"draft KV dtype {spec.draft_kv_dtype} differs from the "
                    f"target's {self.kv_cache_dtype}: not supported with KV "
                    f"offload or --kv-transfer-config{exception}{hint}"
                )
        if is_m3:
            from atom.models.minimax_m3.config import validate_runtime_config

            validate_runtime_config(self)

        if self.hf_config.model_type == "deepseek_v41_text":
            # CSA2's index plane is paged by the same scorer GLM's is, so a
            # PAGE again has to hold a whole number of `MQA_LOGITS_PRESHUFFLE_ROWS`
            # tiles -- and its ratio-2 owners halve the PAGE before that count
            # is taken, which makes the floor twice the tile. 128 rather than
            # that floor: the block table is `[max_num_seqs, max_model_len /
            # block_size]` int32 held twice and copied to the device every
            # forward, 17 MB here against 134 MB at the 16 this field defaults
            # to. Not the 256 DeepSeek-V4 takes: a PAGE is also the prefix
            # cache's hash block, so it is the granularity of prefix reuse and
            # of the rows encoder bounded replay recomputes below a hit: one
            # PAGE, which must cover the window - 1 rows a row at the hit reads.
            self.kv_cache_block_size = 128
            if self.enable_decoder_swa_bounded_replay:
                self.min_final_prefill_rows = self.hf_config.sliding_window
            self.replay_history_tokens = self.hf_config.engram_max_ngram_size - 1

            from atom.models.deepseek_v41.config import validate_runtime_config

            validate_runtime_config(self)

        self._resolve_index_cache_layout()

        if is_deepseek_v4:
            from atom.model_ops.attentions.deepseek_v4_replay import (
                state_replay_tokens,
            )

            self.state_replay_tokens = state_replay_tokens(self)

        self.state_rebuild = per_request_state.state_rebuild(self)

        self._validate_mixed_prefill_decode()

    def _check_kv_cache_dtype(self) -> None:
        """Validate FP4 support and report performance guidance before sizing."""
        if self.kv_cache_dtype == "nvfp4" and _is_deepseek_dense_mla_config(
            self.hf_config
        ):
            if self.plugin_config is not None:
                # Only the native MLA builder reads `mla_kv_format`; a bridge
                # would get the fp8 below and run an FP8 cache.
                raise ValueError(
                    "--kv-cache-dtype nvfp4 on DeepSeek-V3/R1 MLA runs on native "
                    "ATOM only; the vLLM/SGLang bridges do not support it."
                )
            # The NVFP4 MLA pages replace the cache. The query dtype and the
            # prefill attention, which the MLA path also reads off
            # kv_cache_dtype, stay those of an FP8 cache.
            self.mla_kv_format = "nvfp4"
            self.kv_cache_dtype = "fp8"
            return
        if self.kv_cache_dtype != "fp4":
            return
        from atom.utils.selector import Family, attn_family

        if _is_minimax_m3_config(self.hf_config):
            # MiniMax's model-specific restrictions are checked later in startup.
            return
        if attn_family(self.hf_config) is not Family.CSA2:
            raise ValueError(
                "--kv_cache_dtype=fp4 is only supported by MiniMax-M3.1 and "
                "DeepSeek-V4.1 (CSA2); use bf16 or fp8 for this model."
            )
        from atom.models.deepseek_v41.kv_cache_policy import warn_fp4_performance

        warn_fp4_performance(
            num_heads=self.hf_config.num_attention_heads,
            attention_tp_size=(
                1 if self.enable_dp_attention else self.tensor_parallel_size
            ),
        )

    def _resolve_index_cache_layout(self) -> None:
        requested = self.index_cache_layout
        self.index_cache_layout = None
        if self.index_cache_dtype != "fp4":
            if requested is not None:
                raise ValueError(
                    "--index-cache-layout requires --index-cache-dtype fp4"
                )
            return
        is_v41 = self.hf_config.model_type == "deepseek_v41_text"
        arches = getattr(self.hf_config, "architectures", None) or []
        is_v4 = any(
            str(a).startswith(("DeepseekV4For", "DeepseekV4MTP", "DeepseekV4DSpark"))
            for a in arches
        )
        if not (is_v4 or is_v41):
            hf = getattr(self.hf_config, "text_config", self.hf_config)
            if getattr(hf, "index_topk", None):
                # DSA OPUS and legacy FP4 have equal byte widths but different
                # permutations. Keep their prefix/offload namespaces apart.
                if requested not in (None, PRESHUFFLE, MFMA):
                    raise ValueError("DSA FP4 index layout must be preshuffle or mfma")
                self.index_cache_layout = requested or PRESHUFFLE
            elif requested is not None:
                raise ValueError("--index-cache-layout requires a supported indexer")
            return
        from aiter.jit.utils.chip_info import get_gfx_runtime

        arch = get_gfx_runtime()
        if arch in NO_FP4_INDEX_ARCHS:
            if is_v41:
                raise ValueError(
                    f"--index-cache-dtype fp4: DeepSeek-V4.1 has no FP4 index "
                    f"plane on {arch}; use fp8"
                )
            # The V4 runtime falls back to FP8 there, even for explicit FP4
            # (`fp4_indexer_enabled`).
            if requested is not None:
                raise ValueError(f"V4 on {arch} uses FP8 and has no FP4 index layout")
            return
        if is_v41:
            from atom.model_ops.deepseek_v41.index_plane import (
                fp4_index_layout_for_arch as layout_for_arch,
            )
        else:
            from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
                fp4_indexer_layout_for_arch as layout_for_arch,
            )
        self.index_cache_layout = layout_for_arch(
            arch, backend=envs.ATOM_V4_UNIFIED_MQA
        )
        if requested is not None and requested != self.index_cache_layout:
            raise ValueError(
                f"Index layout {requested} does not match the V4/V4.1 scorer "
                f"layout {self.index_cache_layout}"
            )

    def _resolve_tbo(self) -> None:
        """Turn TBO off where it cannot run (`_check_tbo_support` refuses what
        it cannot run with), before anything sizes itself off
        `enable_tbo_decode`."""
        if self.moe_all2all_backend == "rccl" and self.enable_tbo:
            logger.warning(
                "Disabling TBO for the experimental RCCL routed MoE backend; "
                "the first implementation is synchronous."
            )
            self.enable_tbo = False
            self.enable_tbo_decode = False
        # TBO's two concurrent ubatches are supported by the mori EP
        # dispatch/combine path. The EP collective fallback instead issues
        # full DP all-gather/reduce-scatter operations from both ubatch streams;
        # those streams can enter the collectives in opposite order and hang.
        # Keep the fallback usable by serializing it until it has dedicated
        # per-ubatch communicators, analogous to the PCP/TP guard below.
        mori_ep_enabled = (
            getattr(self, "moe_all2all_backend", "auto") in {"auto", "mori"}
            and not envs.ATOM_DISABLE_MORI_EP
            and importlib.util.find_spec("mori") is not None
        )
        if (
            self.enable_dp_attention
            and self.enable_expert_parallel
            and self.enable_tbo
            and not mori_ep_enabled
        ):
            logger.warning(
                "Disabling TBO for the DP-attention + EP collective fallback: "
                "concurrent all-gather/reduce-scatter ubatches can deadlock. "
                "Use mori EP or run the fallback without --enable-tbo."
            )
            self.enable_tbo = False
            self.enable_tbo_decode = False
        # PCP + TBO prefill: supported via coordinated splitting.
        # PCP + TBO decode: not yet supported (pcp_all_reduce semantics under
        # per-request ubatch split are unverified).
        if self.prefill_context_parallel_size <= 1 or not self.enable_tbo:
            return
        # TBO overlaps compute with the attn<->MoE PCP collectives, which
        # only exist in MoE merge mode (ATOM_PCP_MOE_MERGE=1). With
        # ATOM_PCP_MOE_MERGE=0, MoE runs on each rank's 1/W token shard
        # with NO extra comm between attn and MoE, so TBO has nothing
        # to overlap and only adds ubatch-splitting overhead. Force it off.
        if not envs.ATOM_PCP_MOE_MERGE:
            logger.warning(
                "Disabling TBO because ATOM_PCP_MOE_MERGE=0: in this "
                "situation it runs MoE on each rank's 1/W token shard with "
                "no extra attn<->MoE communication, so TBO has nothing to "
                "overlap and only adds overhead."
            )
            self.enable_tbo = False
            self.enable_tbo_decode = False
        elif self.tensor_parallel_size > 1:
            # Cross-communicator (PCP x TP) RCCL deadlock:
            # under TBO the PCP collectives (comm_stream) run concurrently
            # and UNORDERED with the TP-group all_reduces (compute_stream,
            # from attention wo_b / MoE RowParallelLinear). On the TPxPCP
            # rank grid with large collectives this forms a cross-rank
            # circular wait -> hang (reproduced MI355 TP4PCP2/TP2PCP4 merge
            # +TBO, 64k/c32). Serialized (non-TBO single stream) is fine, and
            # TP=1 has no TP communicator so it cannot form the cycle. Only
            # TP=1 + PCP keeps TBO; TP>1 falls back to non-TBO.
            logger.warning(
                "Disabling TBO: prefill_context_parallel_size > 1 (-pcp) "
                "with tensor_parallel_size > 1 (-tp) hangs under TBO due to "
                "a PCP<->TP cross-communicator RCCL deadlock (concurrent "
                "unordered collectives on comm/compute streams; see "
                "PCP_TBO.md 14.4). TBO with PCP is only supported at -tp 1 "
                "(e.g. -tp 1 -pcp 8)."
            )
            self.enable_tbo = False
            self.enable_tbo_decode = False

    def _even_decode_requests(self) -> None:
        """Under decode TBO a decode splits into two halves of as many
        requests (`decode_bucket_splits`), so every request bucket is even, the
        most a decode step can schedule included: `max_num_seqs`, and the
        `max_num_batched_tokens` its tokens a request fit in. Rounded down,
        never past either bound the user set."""
        if not self.enable_tbo_decode:
            return
        spec = self.speculative_config
        tokens_per_request = 1 + (spec.num_speculative_tokens if spec else 0)
        bound = min(
            self.max_num_seqs, self.max_num_batched_tokens // tokens_per_request
        )
        even = bound - bound % 2
        if even < 2:
            raise ValueError(
                f"Decode TBO (--enable-tbo all) splits a decode into two halves "
                f"of requests, but max_num_seqs={self.max_num_seqs} and "
                f"max_num_batched_tokens={self.max_num_batched_tokens} at "
                f"{tokens_per_request} tokens a request bound a decode to "
                f"{bound}."
            )
        if even != self.max_num_seqs:
            logger.info(
                "Decode TBO: max_num_seqs %d -> %d (an even number of requests, "
                "within max_num_batched_tokens=%d at %d tokens a request)",
                self.max_num_seqs,
                even,
                self.max_num_batched_tokens,
                tokens_per_request,
            )
        self.max_num_seqs = even

    def _check_tbo_support(self) -> None:
        """Refuse TBO on a linear-attention hybrid (GDN / KDA), whose state
        metadata a micro-batch does not get; under PCP, decode TBO and
        speculation; and decode TBO under speculation
        on a sparse MLA model or under DCP: a verify's sparse layers run on
        per-token persistent metadata (`sparse_mtp_*`, a per-token
        `sparse_kv_indptr`), and the DCP indexer indexes its work buffers by
        query token, neither of which a decode micro-batch, cut by request,
        builds (`AiterMLAMetadataBuilder._ubatch_decode_metadata`)."""
        if not self.enable_tbo:
            return
        hf_text = get_hf_text_config(self.hf_config)
        family = attn_family(hf_text)
        if family in (Family.GDN, Family.QSA_GDN, Family.KIMI_MLA):
            raise ValueError(
                f"TBO (--enable-tbo) is not supported on a {family} model: its "
                "linear-attention layers' state metadata is built for the whole "
                "step, not for each micro-batch."
            )
        if self.prefill_context_parallel_size > 1:
            if self.enable_tbo_decode:
                raise ValueError(
                    "prefill_context_parallel_size > 1 (-pcp) combined with "
                    "--enable-tbo all (decode TBO) is not supported yet. "
                    "Use --enable-tbo (prefill only) with -pcp."
                )
            # TBO stripes positions per request group, the draft prefill split
            # the batch as one sequence: their shards disagree. Keyed on
            # config, so runs that would never reach TBO are refused too.
            if self.speculative_config is not None:
                raise ValueError(
                    "prefill_context_parallel_size > 1 (-pcp) with speculative "
                    "decoding is not supported under TBO: TBO's PCP prefill "
                    "splits per request group, which the draft model's global "
                    "round-robin query split does not match. Drop --enable-tbo, "
                    "or run without a draft model. Note -tp > 1 already "
                    "disables TBO under PCP, so this only affects -tp 1 "
                    "(e.g. -tp 1 -pcp 8)."
                )
        if not self.enable_tbo_decode or self.speculative_config is None:
            return
        if has_mla_indexer(hf_text) or self.decode_context_parallel_size > 1:
            raise ValueError(
                "Decode TBO (--enable-tbo all) is not supported with speculative "
                "decode on a sparse MLA model or under DCP: a verify's "
                "micro-batches have no per-token metadata. Use --enable-tbo "
                "(prefill only), or drop speculative decode."
            )

    def _dflash2_admission(self) -> DFlash2Profile:
        """The DFlash2 pair's published profile, validated before weights,
        graphs or caches are built: the plugin's admission on this deployment."""
        spec = self.speculative_config
        return validate_dflash2_admission(
            spec.draft_model_hf_config,
            self.hf_config,
            spec.num_speculative_tokens,
            pipeline_parallel_size=self.pipeline_parallel_size,
            prefill_context_parallel_size=self.prefill_context_parallel_size,
            enable_mixed_prefill_decode=self.enable_mixed_prefill_decode,
            tensor_parallel_size=self.tensor_parallel_size,
            enable_expert_parallel=self.enable_expert_parallel,
            decode_context_parallel_size=self.decode_context_parallel_size,
            enable_tbo=self.enable_tbo or self.enable_tbo_decode,
            kv_transfer_config=self.kv_transfer_config,
            # A plugin host runs the target in its own resolved dtype, not
            # the checkpoint's; the plugin's draft checks that one.
            target_dtype=None if is_plugin_mode() else self.torch_dtype,
            **draft_modality_flags(
                spec.draft_model_hf_config, is_multimodal=spec.draft_is_multimodal
            ),
        )

    def _check_pp_support(self) -> None:
        """Refuse what PP does not wire yet: TBO, P/D consumers, and speculation
        an architecture does not declare in ``pp_speculative_methods`` (a P/D
        producer does not speculate); anything else fails mid-serving or drafts
        from zero buffers.
        """
        if self.pipeline_parallel_size <= 1:
            return
        # UBatchWrapper.forward takes no intermediate_tensors.
        if self.enable_tbo:
            raise ValueError(
                "TBO (enable_tbo) is not supported with pipeline_parallel_size > 1."
            )
        from atom.kv_transfer.disaggregation.pd_producer import (
            disaggregated_kv_role,
        )

        # A consumer's first decode leaves T0 plus mtp_k placeholders, not the
        # mtp_k + 1 the PP verify window assumes, and the PP loop has no
        # remote-KV path at all.
        role = disaggregated_kv_role(self)
        if role == "kv_consumer":
            raise ValueError(
                "A P/D kv_consumer is not supported with pipeline_parallel_size > 1."
            )
        # A producer never speculates; it loads the drafter only to write the
        # draft layer's KV.
        if self.speculative_config is None or role == "kv_producer":
            return
        from atom.models.registry import pp_speculative_method, serves_pp_speculation

        if not serves_pp_speculation(self):
            raise ValueError(
                "pipeline_parallel_size > 1 with speculative decoding supports "
                "only the methods registry.pp_speculative_methods declares, got "
                f"architectures={getattr(self.hf_config, 'architectures', None)}, "
                f"method={pp_speculative_method(self)!r}."
            )
        if self.dspark.confidence_schedule:
            raise ValueError(
                "The DSpark confidence scheduler (confidence_schedule) is not "
                "supported with pipeline_parallel_size > 1."
            )

    def _resolve_offload_min_load_tokens(self) -> None:
        # Resolve once before spawning workers, identically for CLI and API.
        self.offload_min_load_tokens = KVConnectorFactory.resolve_min_load_tokens(self)

    def _resolve_dynamic_chunking(self) -> None:
        """Validate dynamic chunking, or turn it off where it cannot size a chunk.

        Everything here, the env read included, runs only when the feature is
        on: a stale ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR in a shared launch script
        must not stop a server that never asked for dynamic chunking.
        """
        if not self.enable_dynamic_chunking:
            return
        if self.dynamic_chunking_smooth_factor is None:
            try:
                self.dynamic_chunking_smooth_factor = (
                    envs.ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR
                )
            except ValueError as exc:
                raise ValueError(
                    f"ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR must be a number: {exc}"
                ) from None
        if not 0.0 <= self.dynamic_chunking_smooth_factor <= 1.0:
            raise ValueError(
                "dynamic_chunking_smooth_factor must be in [0, 1], got "
                f"{self.dynamic_chunking_smooth_factor}"
            )
        if self.dynamic_chunking_min_chunk_size <= 0:
            raise ValueError("dynamic_chunking_min_chunk_size must be positive")
        if self.pipeline_parallel_size <= 1:
            reason = "pipeline_parallel_size is 1"
        elif not self.enable_chunked_prefill:
            reason = "chunked prefill is off"
        elif self.enable_rapidserve:
            reason = "the RapidServe prefill scheduler never chunks"
        elif (self.kv_transfer_config or {}).get("kv_role") == "kv_consumer":
            reason = "a P/D decode instance does not run the prefills it would size"
        else:
            return
        # Same degrade-to-fixed path as a failed profile or a rejected fit.
        # Raising would make the flag a hard failure in a shared launch script.
        logger.warning(
            "Dynamic chunking disabled because %s; chunking stays fixed", reason
        )
        self.enable_dynamic_chunking = False

    def _validate_mixed_prefill_decode(self) -> None:
        """Validate mixed batching capabilities before loading the model."""
        if not self.enable_mixed_prefill_decode:
            return

        from atom.kv_transfer.disaggregation.types import kv_config_has_producer
        from atom.utils import get_hf_text_config
        from atom.utils.selector import Family, attn_family

        hf = get_hf_text_config(self.hf_config)
        family = attn_family(hf)
        spec = self.speculative_config
        spec_method = None if spec is None else spec.method
        cg_mode = self.compilation_config.cudagraph_mode
        rope_parameters = getattr(hf, "rope_parameters", None) or {}
        # (is this config affected, what it is, why it cannot run mixed)
        refusals = [
            (
                self.enable_rapidserve,
                "RapidServe",
                "its separate prefill/decode schedulers do not form mixed batches",
            ),
            (
                pd_producer_configured(self),
                "P/D kv_producer",
                "a prefill-only producer cannot use mixed scheduling or its memory profile",
            ),
            (
                spec is not None and kv_config_has_producer(self.kv_transfer_config),
                "speculative decoding with kv_producer",
                "producer scheduling disables verification but mixed profiling uses the configured draft width",
            ),
            (
                self.enable_tbo_decode,
                "decode TBO",
                "mixed batching is validated with prefill TBO only; use --enable-tbo without all",
            ),
            # Only the V4 builder implements `prepare_mixed`. Compared by
            # family, not `is_mla`: V4 is its own family despite its latent
            # rank, and dense MLA (DeepSeek-V2/V3/R1, Kimi) is not supported.
            (
                family != Family.V4,
                f"the {family} attention family",
                (
                    "mixed prefill+decode batching is implemented for "
                    "DeepSeek-V4 only"
                ),
            ),
            # The same predicate `DeepseekV4Attention.forward` routes on: a
            # TR_HYBRID V4 layer takes its narrow split order on EVERY forward,
            # captured or not, and that order has no mixed form -- it hands the
            # merged carrier to the paged prefill kernel whole, which then fails
            # on the segment index arrays only the per-segment metadata
            # carries. Only the FULL path (`forward_impl`) splits a mixed batch.
            (
                family == Family.V4
                and cg_mode is not None
                and cg_mode.uses_tr_hybrid(),
                f"--cudagraph-mode {getattr(cg_mode, 'name', cg_mode)} on DeepSeek-V4",
                (
                    "a TR_HYBRID V4 layer runs its narrow split order on every "
                    "forward, which has no mixed form; use FULL (the CLI default), "
                    "FULL_DECODE_ONLY or NONE"
                ),
            ),
            # Speculative decoding runs mixed only as V4 + DSpark: a prefill row
            # verifies as a 0-draft spec row and the V4 decode half is the
            # spec-shaped `prepare_decode` with decode-local rejection counts. See
            # docs/scheduling_kv_cache_guide.md#mixed-prefill-and-decode-on-deepseek-v4.
            (
                spec is not None and not spec.use_dspark(),
                f"speculative decoding via {spec_method!r}",
                (
                    "only DSpark is wired through the mixed split so far; MTP "
                    "and EAGLE share its data flow but are unvalidated there"
                ),
            ),
            (
                spec is not None and self.pipeline_parallel_size > 1,
                "speculative decoding with pipeline parallel",
                (
                    "mixed speculative input staging and attention rollback "
                    "are not wired for PP's undeferred output"
                ),
            ),
            # The decode-first `prefill_budget` holds only while prefill is
            # chunked: unchunked admission takes the first prompt whole even
            # past the budget, so it can starve the decode rows it reserved.
            (
                not self.enable_chunked_prefill,
                "chunked prefill off",
                (
                    "an unchunked prompt is admitted whole even past the "
                    "decode-first prefill budget, which then cannot hold"
                ),
            ),
            # Keyed off the same predicate as the runner's `use_mrope`, not off
            # the family: no V4 checkpoint carries `mrope_section` today, but
            # the family check alone would admit one. `prepare_prefill` lays
            # M-RoPE positions over every request in the batch, so a mixed
            # batch's decode rows would write past the prefill positions.
            (
                "mrope_section" in rope_parameters,
                "M-RoPE",
                (
                    "the prefill builder lays M-RoPE positions over the whole "
                    "mixed batch, decode rows included"
                ),
            ),
            (
                self.prefill_context_parallel_size > 1,
                "prefill context parallel",
                (
                    "the PCP round-robin query split and its attention reindex "
                    "run over the whole batch, decode rows included"
                ),
            ),
            (
                self.decode_context_parallel_size > 1,
                "decode context parallel",
                "mixed batching requires decode context parallel size 1",
            ),
            (
                self.eplb_enable,
                "EPLB",
                "its prefill load window cannot exclude decode tokens in a mixed step",
            ),
        ]
        blocked = [(what, why) for cond, what, why in refusals if cond]
        if blocked:
            raise ValueError(
                "--enable-mixed-prefill-decode is not supported with "
                + "; ".join(f"{what} ({why})" for what, why in blocked)
                + ". Drop the flag, or the feature it conflicts with."
            )

        # When decode append pages fit, keep 1/8 of the token budget for prefill.
        # FCFS decode tails can wait for the entire long prefill.
        if spec is not None and spec.num_speculative_tokens:
            full_reserve = self.max_num_seqs * (spec.num_speculative_tokens + 1)
            decode_budget = self.max_num_batched_tokens - prefill_floor(
                self.max_num_batched_tokens
            )
            if full_reserve > decode_budget:
                logger.warning(
                    "--enable-mixed-prefill-decode with %d speculative tokens: a "
                    "full decode set (max_num_seqs=%d) needs %d tokens with "
                    "--max-num-batched-tokens=%d. The scheduler reserves at "
                    "least 1/8 of that budget for prefill when decode append "
                    "pages fit, so some decodes "
                    "at the FCFS tail may wait until preceding decodes finish "
                    "or the long prefill ends.",
                    spec.num_speculative_tokens,
                    self.max_num_seqs,
                    full_reserve,
                    self.max_num_batched_tokens,
                )

    def compute_hash(self) -> str:
        """
        WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        factors: list[Any] = []

        # summarize vllm config
        vllm_factors: list[Any] = []
        if self.quant_config:
            vllm_factors.append(self.quant_config.compute_hash())

        if self.compilation_config:
            vllm_factors.append(self.compilation_config.compute_hash())

        if self.parallel_config:
            vllm_factors.append(self.parallel_config.compute_hash())

        factors.append(vllm_factors)
        factors.append(self.tensor_parallel_size)
        # PCP changes the compiled graph: when pcp>1 the indexer runs through the
        # opaque `sparse_attn_indexer_pcp` op and takes the round-robin all-gather
        # / separate-rope path. A pcp1 vs pcp2 run over the same model+source otherwise hashes
        # identically, so without this factor pcp2 loads pcp1's cached artifact
        # (no indexer op) and trips copy_misaligned_inputs / assert_size_stride at
        # runtime — the same stale-artifact hazard documented for the vocab-embed
        # flag below.
        factors.append(self.prefill_context_parallel_size)
        if self.sequence_parallel_size > 1:
            # SP and PCP use the same rank dimension but different head shapes.
            factors.append(("sp", self.sequence_parallel_size))
        # MiniMax-M3 indexer-only CP changes the FUSED QKV OUTPUT WIDTH: index_q
        # is this rank's one head under TP and all `sparse_num_index_heads` of
        # them under CP (minimax_m3/model.py, linear.py), so the traced graph and the
        # captured buffer strides differ. Exactly the pcp hazard above -- two
        # runs of the same model and source otherwise hash identically, so
        # starting one mode after the other would load the opposite mode's
        # artifact and trip assert_size_stride at runtime.
        #
        # This reads the field AFTER __post_init__, which is the only correct
        # value: it already folds in the ATOM_M3_INDEXER_CP override AND every
        # indexer_cp_unsupported_reason fallback (plugin mode, TP != kv heads,
        # block != 128, DCP, TBO). Two topologies that both fall back therefore
        # share one artifact, as they should.
        factors.append(bool(getattr(self.dcp_config, "indexer_dcp_only", False)))
        factors.append(self.enable_dp_attention)
        # The MoE backend: `mega` swaps the traced MoE op and moves the
        # all-reduces into the next norms (TP MegaMoE), small-M or not.
        factors.append(
            ("moe_backend", getattr(self, "moe_backend", None) or "standard")
        )
        # MiniMax-M3 TP MegaMoE: the paired layers' input norm is another op
        # in the traced graph (`MiniMaxM3Model._wire_tp_small_moe`), where the
        # switch is on.
        factors.append(("m3_tp_small_moe", envs.ATOM_M3_TP_SMALL_MOE))
        # Keep mixed attention dispatch/metadata artifacts separate from runs
        # that only admit homogeneous batches.
        factors.append(self.enable_mixed_prefill_decode)
        factors.append(self.index_cache_dtype)
        # DeepSeek-V4.1 decoder SWA bounded replay compiles the backbone as two
        # graphs (early + late layers) instead of one; both compile under the
        # `backbone` tag, so the flag must key the artifacts.
        factors.append(getattr(self, "enable_decoder_swa_bounded_replay", True))
        factors.append(getattr(self, "muse_swa_hybrid_kv", True))
        muse_backend_factor = _muse_attn_backend_hash_factor(
            getattr(self, "muse_attn_backend", "auto"),
            getattr(self, "hf_config", None),
        )
        if muse_backend_factor is not None:
            factors.append(muse_backend_factor)
        # The resolved layout changes traced Q-scale shapes and compressor
        # writes in both V4 and V4.1. Hash the same snapshot their caches use.
        if self.index_cache_layout is not None:
            factors.append(("index_cache_layout", self.index_cache_layout))
        # Vocab-embedding replication (ATOM_REPLICATE_VOCAB_EMBED) changes both the
        # embed weight shape ([vocab] vs [vocab/tp]) and the embed op (local
        # F.embedding vs masked-embedding + all-reduce), so it alters the compiled
        # graph and MUST be part of its key. Without this, toggling the flag — or
        # deploying it on top of a cache built with the other setting — reuses a
        # stale artifact and trips assert_size_stride at runtime.
        factors.append(bool(envs.ATOM_REPLICATE_VOCAB_EMBED))
        # ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4 decides whether the MoE calls
        # shared_experts() and how many experts it routes over (129 / top-5 vs
        # 128 / top-4), so it changes the compiled graph the same way.
        factors.append(bool(envs.ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4))
        # aiter's opt-in pull AR + Gemma RMSNorm MXFP8 kernels: where they are
        # built, MiniMax-M3's folded norms write the QKV input in MXFP8
        # (`layernorm.fused_ar_mxfp8_served`: a three-output norm, x_scale into
        # qkv).
        factors.append(os.environ.get("AITER_FLY_AR_PULL_MXFP8"))
        # TBO keeps that norm bf16 (MiniMaxM3DecoderLayer._fused_ar_mxfp8), so
        # it decides the same output contract.
        factors.append(bool(getattr(self, "enable_tbo", False)))
        # The MiniMax-M3.1 TP1 prefill path traces other ops: its switch, on a
        # P/D prefill producer (`tp1_prefill.model_enabled`).
        factors.append(envs.ATOM_M3_TP1_PREFILL)
        factors.append(pd_producer_configured(self))
        # The sparse-attention indexer bakes max_model_len and max_num_seqs into
        # the graph as constants, so a cache built for a smaller max_model_len
        # faults on the first decode past the old width.
        factors.append(self.max_model_len)
        factors.append(self.max_num_seqs)
        # Buffers allocated once at max_num_batched_tokens rows reach the graph
        # as fixed-shape inputs, and the compiled artifact checks them with
        # assert_size_stride. A restart that only changes
        # --max-num-batched-tokens would otherwise load the old artifact and
        # fail that check on the first forward.
        #
        # attn_prefill_chunk_size and kv_cache_block_size stay out on purpose:
        # they size attention-metadata workspaces and KV pages that are only
        # read inside the attention ops the graph is split on, never traced.
        factors.append(self.max_num_batched_tokens)
        # The KV cache dtype is read as a Python constant by traced model code
        # (DeepSeek-V4's `kv_fp8` branches, the DSpark drafter's fp8 plan), so a
        # bf16 <-> fp8 restart traces a different graph.
        factors.append(self.kv_cache_dtype)
        # The drafter graph bakes its draft width in as a constant (DSpark traces
        # `[bs, num_draft]`), so a run that only changes --num-speculative-tokens
        # would otherwise load the other width's artifact: draft 6 over a draft 3
        # cache hands MoE half the rows it expects. Acceptance-length knobs only
        # steer sampling and stay out.
        spec = self.speculative_config
        factors.append(
            None
            if spec is None
            else (
                spec.method,
                spec.num_speculative_tokens,
                spec.draft_kv_dtype,
            )
        )
        architecture_factor = _hf_architecture_factor(self.hf_config)
        factors.append(architecture_factor)
        # hf_config also carries values ATOM writes itself (rope_parameters,
        # dspark_*, an expert_dtype probed from disk), so a value that moved
        # between runs would otherwise show up only as a cold compile, with no
        # error; logged at debug so two runs can be diffed.
        logger.debug("Compile cache HF architecture factor: %s", architecture_factor)
        # Loaded extensions and the factors they supply (`atom.extensions`); nothing
        # is appended without either, so a run without extensions keeps its key.
        from atom import extensions

        if (extension_key := extensions.compile_cache_key()) is not None:
            factors.append(("extensions", extension_key))

        hash_str = hashlib.md5(
            str(factors).encode(), usedforsecurity=False
        ).hexdigest()[:10]
        return hash_str


def local_device_index(config: Config, rank: int) -> int:
    """Node-local GPU index of worker ``rank`` (0..tp*pcp-1) of its stage.

    On a single node the physical GPU index equals the global distributed rank
    in the DPxPPxPCPxTP layout: each EngineCore (one per (dp,pp) stage) owns a
    contiguous slice of `tp_world_size * pcp_group_size` GPUs. A TP group that
    spans nodes has its ranks from `tp_rank_start` on this node.
    """
    pc = config.parallel_config
    engine_index = (
        pc.data_parallel_rank_local or 0
    ) * config.pipeline_parallel_size + pc.pipeline_parallel_rank
    stage_span = config.tp_world_size * config.pcp_group_size
    return engine_index * stage_span + rank - config.tp_rank_start


def quick_reduce_int4(config: Config) -> bool:
    """Whether a model runner of ``config`` quantizes AITER's quick
    all-reduce to INT4: a Llama model in bf16 or fp16."""
    model_type = get_hf_text_config(config.hf_config).model_type
    return model_type == "llama" and config.torch_dtype in (
        torch.bfloat16,
        torch.float16,
    )


def fly_ar_pull_default(config: Config) -> bool:
    """AITER's pull all-reduce + Gemma RMSNorm by default (``AITER_FLY_AR_PULL``):
    MiniMax-M3 at TP 4 on gfx950, the one window AITER's fused policy has."""
    if config.tensor_parallel_size != 4:
        return False
    if not _is_minimax_m3_config(config.hf_config):
        return False
    # The live GPU, not `get_gfx()`, which follows GPU_ARCHS (a build setting).
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


_current_atom_config: Config | None = None


def set_current_atom_config(atom_config: Config):
    global _current_atom_config
    _current_atom_config = atom_config


def _get_current_atom_config_from_vllm_forward_context() -> Config | None:
    # In vLLM plugin mode (especially speculative decode), main/draft models
    # can coexist in one process. Resolve per-forward config first to avoid
    # reading a stale global singleton.
    try:
        from vllm.forward_context import (
            get_forward_context as get_vllm_forward_context,
        )
        from vllm.forward_context import (
            is_forward_context_available,
        )
    except (ImportError, AttributeError):
        return None
    if not is_forward_context_available():
        return None
    try:
        return get_vllm_forward_context().additional_kwargs.get("atom_config")
    except (ImportError, AttributeError):
        return None


def get_current_atom_config() -> Config:
    # Try to get the atom config from forward context first in vLLM plugin mode.
    if is_vllm():
        forward_atom_config = _get_current_atom_config_from_vllm_forward_context()
        if forward_atom_config is not None:
            return forward_atom_config
    assert _current_atom_config is not None, "Current atom config is not set"
    return _current_atom_config


@contextmanager
def use_custom_atom_config(custom_atom_config: Config):
    # Temporarily masquerade the custom atom_config as the current atom_config
    # for the current context and restore upon exit
    global _current_atom_config
    prev = _current_atom_config
    _current_atom_config = custom_atom_config
    try:
        yield custom_atom_config
    finally:
        _current_atom_config = prev
