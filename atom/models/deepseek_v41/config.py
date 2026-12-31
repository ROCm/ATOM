# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""HF normalization and immutable CSA2 topology, without GPU dependencies."""

from copy import copy, deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from itertools import groupby
from typing import Literal

from transformers import PretrainedConfig


class AttentionMode(str, Enum):
    WINDOW = "window"
    FULL = "full"
    REINDEX = "reindex"
    REUSE = "reuse"


@dataclass(frozen=True)
class LayerAttentionSpec:
    layer_id: int
    ratio: int
    mode: AttentionMode
    kv_owner: int | None = None
    topk_owner: int | None = None
    candidate_owner: int | None = None
    # The contiguous run of layers whose attention indices one launch writes.
    # `indices.py` owns why it has to be contiguous.
    index_group_start: int = 0
    index_group_size: int = 1

    @property
    def produces_candidates(self):
        return self.candidate_owner == self.layer_id

    @property
    def candidate_source(self):
        """The layer whose blocks bound this one, or None if none do.

        None covers a layer with no candidate owner and the owner itself, so
        it answers consumption only -- production is the property above, and
        conflating the two has the first kind emitting blocks nobody asked for.
        """
        return None if self.produces_candidates else self.candidate_owner


FP4PTPC_METHOD = "w8a8_fp8"
# FP4PTPC runs only with every FP4 routed expert converted to per-channel FP8:
# the backbone's per-channel FP8 shared expert then takes their fused slot.
FP4PTPC_RECIPE = (
    "DeepSeek-V4.1 FP4PTPC needs its routed experts converted to per-channel "
    'FP8: --online_quant_config \'{"layer_quant_config": {"*.ffn.experts*": '
    '"ptpc_fp8"}}\''
)


def quantization_format(config) -> Literal["native", "fp4ptpc"]:
    """The checkpoint's format, "native" or "fp4ptpc"; ValueError for any
    other, which V4.1 has no reader for.

    Native: FP8 32x32 dense linears and FP4 routed experts, both scaled by
    e8m0. FP4PTPC (`w8a8_fp8`): the native checkpoint with the linears
    `layers.converted_linear_config` covers stored as per-channel FP8 (an F32
    `[N, 1]` `weight_scale`); its routed experts, `wo_a` and engram tables
    stay native, and so does the draft unless the checkpoint converted the
    draft's linears too (`fp4ptpc_draft`).
    """
    method = config.get("quant_method")
    if method not in ("fp8", FP4PTPC_METHOD):
        raise ValueError(
            "DeepSeek-V4.1 requires the native FP8 checkpoint format or FP4PTPC"
        )
    if method == "fp8" and config.get("weight_block_size") not in ([32, 32], (32, 32)):
        raise ValueError("DeepSeek-V4.1 weight_block_size must be [32, 32]")
    if config.get("scale_fmt") != "ue8m0":
        raise ValueError("DeepSeek-V4.1 native scales must be ue8m0")
    if config.get("activation_scheme") != "dynamic":
        raise ValueError("DeepSeek-V4.1 requires dynamic FP8 activations")
    if config.get("expert_dtype") != "fp4":
        raise ValueError("DeepSeek-V4.1 routed experts must use native fp4 weights")
    return "fp4ptpc" if method == FP4PTPC_METHOD else "native"


def _layer_ids(config, field, stop):
    values = tuple(getattr(config, field))
    if any(type(value) is not int or not 0 <= value < stop for value in values):
        raise ValueError(f"{field} must contain layer IDs in [0, {stop})")
    if tuple(sorted(set(values))) != values:
        raise ValueError(f"{field} must be sorted and contain no duplicates")
    return values


def build_attention_topology(config) -> tuple[LayerAttentionSpec, ...]:
    """Resolve each consumer to its physical KV and query-index owners once."""
    layers = config.num_hidden_layers
    total_layers = layers + config.num_nextn_predict_layers
    ratios = tuple(config.compress_ratios)
    if len(ratios) != total_layers:
        raise ValueError(
            f"compress_ratios must cover {total_layers} backbone/draft layers"
        )
    if any(type(ratio) is not int or ratio not in (0, 1, 2) for ratio in ratios):
        raise ValueError("CSA2 compress_ratios must contain only 0, 1 or 2")
    if any(ratios[layers:]):
        raise ValueError("V4.1 draft layers must use window-only attention")
    kv_sources = _layer_ids(config, "kv_source_layer_ids", layers)
    index_sources = _layer_ids(config, "index_source_layer_ids", layers)
    if not set(kv_sources).issubset(index_sources):
        raise ValueError("Every KV source must also be an index source")
    if any(ratios[layer] == 0 for layer in index_sources):
        raise ValueError("A window-only layer cannot own global KV or indices")
    candidate = config.candidate_source_layer_id
    if candidate != -1 and candidate not in index_sources:
        raise ValueError("candidate_source_layer_id must be an index source or -1")
    if candidate >= 0 and (
        config.candidate_topk_blocks <= 0 or config.candidate_block_size <= 0
    ):
        raise ValueError("Candidate block count and size must be positive")
    if candidate >= 0 and (
        config.candidate_topk_blocks * config.candidate_block_size < config.index_topk
    ):
        # A row's selection count is read off its position rather than counted
        # (`_indptr_scan`), which holds only while the candidates can hold a
        # whole top-k. Below that a consumer scores fewer rows than it reserves
        # room for and leaves a hole in its own slice.
        raise ValueError("Candidate blocks must be able to hold a whole top-k")

    result = []
    kv_owner = topk_owner = candidate_kv_owner = None
    for layer_id, ratio in enumerate(ratios):
        if ratio == 0:
            result.append(LayerAttentionSpec(layer_id, ratio, AttentionMode.WINDOW))
            continue
        if layer_id in kv_sources:
            kv_owner = layer_id
        if kv_owner is None or ratios[kv_owner] != ratio:
            raise ValueError(
                f"Layer {layer_id} has no preceding KV owner with ratio {ratio}"
            )
        if layer_id in index_sources:
            topk_owner = layer_id
        if topk_owner is None or topk_owner < kv_owner:
            raise ValueError(f"Layer {layer_id} has no index source for its KV owner")
        if layer_id == candidate:
            candidate_kv_owner = kv_owner
        uses_candidates = candidate >= 0 and layer_id >= candidate
        if uses_candidates and candidate_kv_owner != kv_owner:
            raise ValueError(
                f"Layer {layer_id} cannot reuse candidates from another KV owner"
            )
        mode = (
            AttentionMode.FULL
            if layer_id == kv_owner
            else (
                AttentionMode.REINDEX if layer_id == topk_owner else AttentionMode.REUSE
            )
        )
        result.append(
            LayerAttentionSpec(
                layer_id,
                ratio,
                mode,
                kv_owner,
                topk_owner,
                candidate if uses_candidates else None,
            )
        )
    # Backbone and draft are grouped apart. A run straddling the boundary would
    # hand a backbone layer a size counting draft layers the model never builds.
    return _tag_index_groups(result[:layers]) + _tag_index_groups(result[layers:])


def _tag_index_groups(specs):
    """Number each maximal run of layers that share an index build."""
    tagged = []
    for _, members in groupby(specs, key=lambda s: (s.ratio, s.kv_owner, s.topk_owner)):
        run = tuple(members)
        tagged += [
            replace(spec, index_group_start=run[0].layer_id, index_group_size=len(run))
            for spec in run
        ]
    return tuple(tagged)


class DeepseekV41TextConfig(PretrainedConfig):
    """The published text schema, with root token IDs and quantization preserved."""

    model_type = "deepseek_v41_text"

    def __init__(self, **kwargs):
        # transformers >= 5.13 runs RoPE standardization inside the base
        # __post_init__ (fired by super().__init__). It reads
        # self.max_position_embeddings eagerly -- it is the default argument to
        # rope_parameters.setdefault("original_max_position_embeddings", ...),
        # which Python evaluates even when the key is already present -- before the
        # base class has assigned it from kwargs, raising AttributeError. Seed it
        # first so standardization finds it; transformers 5.12 has no such
        # __post_init__ hook and simply reassigns the same value in super().
        if "max_position_embeddings" in kwargs:
            self.max_position_embeddings = kwargs["max_position_embeddings"]
        # Whether the checkpoint is FP4PTPC (`normalize_hf_config`).
        kwargs.setdefault("fp4ptpc", False)
        # Whether an FP4PTPC checkpoint also converted the draft's linears
        # (`weights.draft_linears_converted`). The published conversion keeps
        # `mtp.` native, so this is False unless the checkpoint says otherwise;
        # None until the weights are there (`weights.resolve_fp4ptpc_draft`).
        kwargs.setdefault("fp4ptpc_draft", False)
        super().__init__(**kwargs)
        # transformers >= 5.13 folds rope_theta into rope_parameters when
        # rope_scaling is present and drops the top-level attribute the model
        # reads as config.rope_theta; restore it from the folded params (or raw
        # kwargs). transformers 5.12 keeps the attribute, so this is a no-op there.
        if not hasattr(self, "rope_theta"):
            rope_params = getattr(self, "rope_parameters", None) or {}
            self.rope_theta = kwargs.get("rope_theta", rope_params.get("rope_theta"))

    def validate_parallelism(self, tensor_parallel_size, expert_parallel_size=1):
        if tensor_parallel_size <= 0 or expert_parallel_size <= 0:
            raise ValueError("Parallel sizes must be positive")
        for field in ("num_attention_heads", "index_n_heads", "o_groups"):
            if getattr(self, field) % tensor_parallel_size:
                raise ValueError(f"{field} must be divisible by tensor parallel size")
        if self.n_routed_experts % expert_parallel_size:
            raise ValueError(
                "n_routed_experts must be divisible by expert parallel size"
            )
        if self.moe_intermediate_size % tensor_parallel_size:
            raise ValueError(
                "moe_intermediate_size must be divisible by tensor parallel size"
            )

    def validate_request(
        self,
        *,
        num_draft_tokens,
        multimodal_data,
        media_on_prefill_instance=False,
        enable_dp_attention=False,
    ):
        if enable_dp_attention and multimodal_data:
            raise ValueError("DeepSeek-V4.1 DP attention supports text requests only")
        # A decode leg whose prefill kept the image drafts over image KV too.
        if num_draft_tokens and (multimodal_data or media_on_prefill_instance):
            raise ValueError(
                "DeepSeek-V4.1 DSpark currently supports text requests only"
            )


class DeepseekV41VisionConfig(PretrainedConfig):
    model_type = "deepseek_v41_vision"


class DeepseekV41Config(PretrainedConfig):
    model_type = "deepseek_v41"


def normalize_hf_config(raw: dict, model=None) -> DeepseekV41TextConfig:
    """Keep ATOM's flat text interface and an independent full multimodal config.

    The full config uses separate objects, avoiding a text->root->text cycle in
    HF serialization. GPU topology objects are not stored inside the HF config.
    With `model`, the checkpoint `raw` was read from, an FP4PTPC config also
    records whether its draft's linears are converted (`fp4ptpc_draft`).
    """
    if raw.get("model_type") != "deepseek_v41":
        raise ValueError("Expected model_type=deepseek_v41")
    text = deepcopy(raw.get("text_config", {}))
    vision = deepcopy(raw.get("vision_config", {}))
    if text.get("model_type") != "deepseek_v41_text" or not vision:
        raise ValueError("DeepSeek-V4.1 requires text_config and vision_config")
    if raw.get("architectures") != ["DeepseekV41ForCausalLM"]:
        raise ValueError("Unexpected DeepSeek-V4.1 model architecture")
    for field in (
        "architectures",
        "dtype",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "image_token_id",
        "quantization_config",
    ):
        if field in raw:
            text.setdefault(field, deepcopy(raw[field]))
    fp4ptpc = quantization_format(text["quantization_config"]) == "fp4ptpc"
    if fp4ptpc:
        # Outside the converted linears this is the native checkpoint, and two
        # readers need to see it as one: `QuantizationConfig` enables online
        # quant (the routed experts' FP4 -> FP8) only for methods it knows,
        # and V4's routed-expert detection would take `w8a8_fp8` for FP8
        # experts. `fp4ptpc` marks the converted linears
        # (`layers.converted_linear_config`) and, as a text-config field, keys
        # the compile cache.
        text["quantization_config"] = {
            **text["quantization_config"],
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
        }
    text["fp4ptpc"] = fp4ptpc
    text.pop("model_type")
    config = DeepseekV41TextConfig(**text)
    required_positive = (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "num_attention_heads",
        "head_dim",
        "q_lora_rank",
        "o_lora_rank",
        "o_groups",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "sliding_window",
        "moe_intermediate_size",
        "n_routed_experts",
        "num_experts_per_tok",
        "hc_mult",
        "hc_sinkhorn_iters",
        "max_position_embeddings",
        "rms_norm_eps",
        "hc_eps",
    )
    for field in required_positive:
        if getattr(config, field, 0) <= 0:
            raise ValueError(f"{field} must be positive")
    if config.num_key_value_heads != 1 or config.n_shared_experts != 1:
        raise ValueError("V4.1 requires one KV head and one shared expert")
    if config.num_attention_heads % config.o_groups:
        raise ValueError("num_attention_heads must be divisible by o_groups")
    if config.num_experts_per_tok > config.n_routed_experts:
        raise ValueError("num_experts_per_tok exceeds the routed expert count")
    rope_dim = config.qk_rope_head_dim
    if (
        rope_dim <= 0
        or rope_dim % 2
        or rope_dim > min(config.head_dim, config.index_head_dim)
    ):
        raise ValueError(
            "qk_rope_head_dim must be even and fit both attention and index heads"
        )
    if config.num_nextn_predict_layers < 0:
        raise ValueError("num_nextn_predict_layers must be nonnegative")
    engram_layers = _layer_ids(config, "engram_layer_ids", config.num_hidden_layers)
    if len(engram_layers) != len(config.engram_num_embeddings):
        raise ValueError("Engram layer IDs and table sizes must have equal lengths")
    if any(rows <= 0 for rows in config.engram_num_embeddings):
        raise ValueError("Engram table sizes must be positive")
    build_attention_topology(config)

    # The full model config is data, not a fallback AutoConfig lookup. The
    # installed Transformers version need not know this new architecture.
    # Its root keeps the checkpoint's own quantization_config (`w8a8_fp8` for
    # FP4PTPC); the text config the model is built from reads it as native.
    root_data = deepcopy(raw)
    root_data["text_config"] = DeepseekV41TextConfig(**deepcopy(text))
    root_data["vision_config"] = DeepseekV41VisionConfig(**vision)
    config._multimodal_config = DeepseekV41Config(**root_data)
    if fp4ptpc and model is not None:
        # Whether the checkpoint converted the draft's linears too: only its
        # weights tell, None while they are not there yet.
        from .weights import draft_linears_converted

        config.fp4ptpc_draft = draft_linears_converted(model)
    return config


def draft_load_config(hf_config):
    """The draft's HF config as the weight loader reads it.

    A V4.1 DSpark draft's config is the checkpoint's, so `n_routed_experts`
    names the target's routed experts (384). The loader puts a fused shared
    expert in the slot after the model's routed experts, which for the draft
    is after its own `dspark_n_routed_experts` (128); with 384 the slot is
    outside the draft's experts and never loads. Any other config is returned
    as is."""
    experts = getattr(hf_config, "dspark_n_routed_experts", None)
    if experts is None or getattr(hf_config, "n_routed_experts", None) == experts:
        return hf_config
    draft = copy(hf_config)
    draft.n_routed_experts = experts
    return draft


def validate_speculative_config(config):
    """Supported DSpark deployment; model math and shared scheduling stay separate."""
    speculative = config.speculative_config
    if speculative is None:
        return
    if speculative.method != "dspark" or speculative.num_speculative_tokens != 5:
        raise ValueError("DeepSeek-V4.1 requires native DSpark with five draft tokens")
    if speculative.model is not None:
        from pathlib import Path

        if Path(speculative.model).resolve() != Path(config.model).resolve():
            raise ValueError("DeepSeek-V4.1 DSpark must use the target checkpoint")
    if config.kv_cache_dtype not in ("bf16", "fp8", "fp4"):
        raise ValueError("DeepSeek-V4.1 DSpark requires a BF16, FP8 or FP4 KV cache")
    from atom.utils import envs

    if envs.ATOM_ENABLE_RELAXED_MTP:
        raise ValueError("DeepSeek-V4.1 DSpark requires strict target verification")
    if config.dspark.confidence_schedule and (
        not config.dspark.ragged or not config.dspark.calibration_profile
    ):
        raise ValueError(
            "DeepSeek-V4.1 dynamic DSpark requires ragged verification and a calibration_profile"
        )


# P/D transports that move DeepSeek-V4.1's live STATE slot alongside its PAGEs.
V41_PD_CONNECTORS = frozenset({"mooncake", "moriio_fabric"})


def validate_runtime_config(config):
    """Gate unimplemented execution modes before weights or pools are loaded."""
    from atom.config import CUDAGraphMode
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    # The concrete legs, `multi` expanded; None for a `multi` that lists none.
    leaves = KVConnectorFactory.leaf_connectors(config)
    names = None if leaves is None else sorted(name for name, _ in leaves)
    is_multi = KVConnectorFactory.connector_name(config.kv_transfer_config) == "multi"

    unsupported = []
    graph_mode = getattr(config.compilation_config, "cudagraph_mode", None)
    for name, enabled in (
        (
            "CUDAGraph mode (use FULL, TR_HYBRID or enforce_eager=True)",
            not config.enforce_eager
            and graph_mode not in (CUDAGraphMode.FULL, CUDAGraphMode.TR_HYBRID),
        ),
        (
            "torch.compile level (use 0 or 3)",
            config.compilation_config.level not in (0, 3),
        ),
        (
            "level 3 CUDA Graph mode (use FULL or enforce_eager=True)",
            config.compilation_config.level == 3
            and not config.enforce_eager
            and graph_mode != CUDAGraphMode.FULL,
        ),
        ("pipeline parallel", config.pipeline_parallel_size != 1),
        (
            "context parallel",
            config.prefill_context_parallel_size != 1
            or config.decode_context_parallel_size != 1,
        ),
        (
            "data parallel",
            config.parallel_config.data_parallel_size != 1
            and not config.enable_dp_attention,
        ),
        ("decode TBO", config.enable_tbo_decode),
        (
            "prefill TBO without DP attention",
            config.enable_tbo and not config.enable_dp_attention,
        ),
        (
            # `lmcache_mp` checkpoints STATE through the backend's PAGE-backed
            # copies; Mooncake P/D moves whole PAGE units plus the request's one
            # STATE slot (`get_kv_transfer_tensors`), and the Mooncake Store
            # restores PAGE bytes and rebuilds the state by replay. MoRI-IO over
            # RDMA and in-process offload read SLOT codecs this runtime does not
            # publish.
            # P/D with CPU offload composes one Mooncake leg and one offload tier.
            # A shared UMBP L1 pool (`umbp_pool`) moves PAGEs and replays STATE,
            # like the Store; it provides the pool, so it stands alone. The UMBP
            # offload tier (`umbp_offload`, which `umbp_pool` at share_ratio 0
            # resolves to) stores PAGEs like the Store and likewise stands alone.
            # MoRIIO with `moriio_backend` fabric moves the PAGE units and the
            # STATE slot in one batch, like Mooncake; it also provides the pool.
            (
                "KV transfer other than lmcache_mp, mooncake_store, mooncake, "
                "umbp_pool or moriio with moriio_backend fabric (multi: "
                "mooncake plus one offload tier)"
            ),
            names is None
            or any(
                name not in V41_PD_CONNECTORS
                and name
                not in ("lmcache_mp", "mooncake_store", "umbp_offload", "umbp_pool")
                for name in names
            )
            or (
                is_multi
                and names
                not in (["lmcache_mp", "mooncake"], ["mooncake", "mooncake_store"])
            ),
        ),
        (
            # Mooncake and MoRIIO default a missing role to producer, but
            # producer detection (`kv_config_has_producer`) reads only an
            # explicit one: an implicit producer would keep deferred output and
            # decode T0 into the slot before handing it over.
            "Mooncake or MoRIIO P/D without an explicit kv_role",
            any(
                name in V41_PD_CONNECTORS
                and leaf.kv_transfer_config.get("kv_role")
                not in ("kv_producer", "kv_consumer")
                for name, leaf in leaves or ()
            ),
        ),
        (
            # The Store moves V4.1's PAGEs and relies on replay to rebuild the
            # state a hit does not carry; without bounded replay the backend
            # copies state instead and the Store's PAGE-only load is unsound.
            "Mooncake Store without encoder SWA bounded replay",
            "mooncake_store" in (names or ())
            and not config.enable_encoder_swa_bounded_replay,
        ),
        (
            # The UMBP offload tier stores PAGEs like the Store, so the same
            # holds; `names` already names the tier a share_ratio of 0 resolves to.
            (
                "the UMBP offload (umbp_pool with share_ratio=0) "
                "without encoder SWA bounded replay"
            ),
            "umbp_offload" in (names or ())
            and not config.enable_encoder_swa_bounded_replay,
        ),
        (
            # Another rank's blocks carry PAGE only, like the Store's: a hit on
            # one rebuilds its state by replay.
            "a shared UMBP L1 pool without encoder SWA bounded replay",
            "umbp_pool" in (names or ())
            and not config.enable_encoder_swa_bounded_replay,
        ),
        ("RapidServe", config.enable_rapidserve),
        (
            # Validated only as FP4PTPC's routed-expert conversion.
            "online quantization of the native checkpoint",
            config.online_quant_config is not None and not config.hf_config.fp4ptpc,
        ),
        (
            # Run only tensor parallel, its shared expert in the routed
            # experts' fused slot.
            "FP4PTPC with expert or data parallel",
            config.hf_config.fp4ptpc
            and (
                config.enable_expert_parallel
                or config.parallel_config.data_parallel_size != 1
            ),
        ),
        (
            # The plane the paged scorer reads: FP8, or FP4 in the layout of
            # the arch's scorer (`index_plane`). The main pool stays
            # independent of it and takes bf16, fp8 or fp4 either way.
            "an index plane other than fp8 or fp4",
            config.index_cache_dtype not in ("fp8", "fp4"),
        ),
        (
            "a KV cache other than bf16, fp8 or fp4",
            config.kv_cache_dtype not in ("bf16", "fp8", "fp4"),
        ),
        (
            # A hit rebuilds the window a row at it reads from the one PAGE
            # below it (`BlockManager.replay_start`).
            "encoder SWA bounded replay with a PAGE shorter than the window - 1",
            config.enable_encoder_swa_bounded_replay
            and config.kv_cache_block_size < config.hf_config.sliding_window - 1,
        ),
    ):
        if enabled:
            unsupported.append(name)
    if unsupported:
        raise ValueError(
            "DeepSeek-V4.1 runtime does not support " + ", ".join(unsupported)
        )
    if config.kv_cache_block_size % 2:
        raise ValueError("DeepSeek-V4.1 PAGE token count must be even")
    validate_speculative_config(config)


def validate_tbo_parallelism(config):
    """Check the final topology after the engine applies legacy DP settings."""
    if config.enable_tbo and (
        not config.enable_dp_attention
        or config.tensor_parallel_size * config.parallel_config.data_parallel_size <= 1
    ):
        raise ValueError(
            "DeepSeek-V4.1 runtime does not support prefill TBO without "
            "multi-rank DP attention"
        )
