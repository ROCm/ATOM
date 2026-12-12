# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Framework-neutral, profile-driven admission contract for public DFlash2 pairs."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass

import torch

DRAFT_ARCHITECTURE = "DFlash2DraftModel"
MLA_GEOMETRY_FIELDS = (
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
)


@dataclass(frozen=True)
class DFlash2Profile:
    """An exact published target/draft checkpoint pairing."""

    profile_id: str
    target_identities: tuple[tuple[str, str, str], ...]
    draft_model_type: str
    hidden_size: int
    vocab_size: int
    num_target_layers: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    sliding_window: int
    max_position_embeddings: int
    rope_theta: float
    attention_bias: bool
    rms_norm_eps: float
    hidden_act: str
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    selector_rank: int = 256
    selector_top_k: int = 16
    block_size: int = 8
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    tap_adapter_id: str = ""
    validated_tensor_parallel_sizes: tuple[int, ...] = ()
    allow_expert_parallel: bool = True
    allow_decode_context_parallel: bool = True
    # (q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim,
    # v_head_dim) of an MLA draft, whose config then declares one KV head of
    # the cached latent width (`_normalize_dflash2_config`); None for GQA.
    mla_geometry: tuple[int, int, int, int, int] | None = None
    # A row of the block sees only the rows before it, not the whole block.
    causal_block: bool = False
    # The widest block the checkpoint is published to serve; 0 is its
    # configured `block_size`.
    max_block_size: int = 0
    constraints: tuple[str, ...] = (
        "text_only",
        "pipeline_parallel_size=1",
        "prefill_context_parallel_size=1",
        "no_mixed_prefill_decode",
    )

    @property
    def target_architectures(self) -> tuple[str, ...]:
        return tuple(identity[0] for identity in self.target_identities)

    @property
    def target_model_types(self) -> tuple[str, ...]:
        return tuple(identity[1] for identity in self.target_identities)

    @property
    def target_text_model_types(self) -> tuple[str, ...]:
        return tuple(identity[2] for identity in self.target_identities)

    @property
    def tap_width(self) -> int:
        return self.hidden_size * len(self.target_layer_ids)


DFLASH2_PROFILES = (
    DFlash2Profile(
        profile_id="qwen38",
        target_identities=(
            ("Qwen3_5ForConditionalGeneration", "qwen3_5", "qwen3_5_text"),
            ("Qwen3_5ForConditionalGeneration", "qwen3_5", "qwen3_5"),
        ),
        draft_model_type="qwen3",
        hidden_size=5120,
        vocab_size=248320,
        num_target_layers=64,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        sliding_window=2048,
        max_position_embeddings=262144,
        rope_theta=10000000,
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        target_layer_ids=(5, 19, 33, 47, 61),
        mask_token_id=248070,
        tap_adapter_id="qwen38_post_layer",
    ),
    DFlash2Profile(
        profile_id="minimax_m31_flash",
        target_identities=(
            (
                "MiniMaxM3SparseForConditionalGeneration",
                "minimax_m3_vl",
                "minimax_m3",
            ),
            (
                "MiniMaxM3SparseForConditionalGeneration",
                "minimax_m3_vl",
                "",
            ),
            (
                "MiniMaxM3SparseForConditionalGeneration",
                "minimax_m3_vl",
                "minimax_m3_vl_text",
            ),
            (
                "MiniMaxM3SparseForConditionalGeneration",
                "minimax_m3_vl",
                "minimax_m3_text",
            ),
            ("MiniMaxM3SparseForCausalLM", "minimax_m3", "minimax_m3"),
        ),
        draft_model_type="qwen3",
        hidden_size=6144,
        vocab_size=200064,
        num_target_layers=60,
        num_hidden_layers=5,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        sliding_window=2048,
        max_position_embeddings=1048576,
        rope_theta=5000000,
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        target_layer_ids=(5, 16, 26, 37, 47, 58),
        mask_token_id=200061,
        selector_top_k=32,
        tap_adapter_id="minimax_m31_post_layer",
        validated_tensor_parallel_sizes=(4,),
        allow_expert_parallel=False,
        allow_decode_context_parallel=False,
    ),
    DFlash2Profile(
        profile_id="glm53_flash",
        target_identities=(
            ("Glm5NextForConditionalGeneration", "glm5_next", "glm5_next_text"),
            # Native ATOM serves the text sub-config (`_MULTIMODAL_MODEL_TYPES`).
            ("Glm5NextForConditionalGeneration", "glm5_next_text", "glm5_next_text"),
        ),
        draft_model_type="qwen3",
        hidden_size=4096,
        vocab_size=154880,
        num_target_layers=45,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        sliding_window=2048,
        max_position_embeddings=1048576,
        rope_theta=10000,
        attention_bias=False,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        target_layer_ids=(5, 14, 24, 33, 42),
        mask_token_id=154856,
        tap_adapter_id="glm53_flash_post_layer",
        validated_tensor_parallel_sizes=(4,),
        allow_expert_parallel=False,
        allow_decode_context_parallel=False,
    ),
    DFlash2Profile(
        profile_id="glm53",
        target_identities=(("GlmMoeDsaForCausalLM", "glm_moe_dsa", "glm_moe_dsa"),),
        draft_model_type="qwen3",
        hidden_size=6144,
        vocab_size=154880,
        num_target_layers=78,
        num_hidden_layers=6,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        sliding_window=2048,
        max_position_embeddings=1048576,
        rope_theta=1000000,
        attention_bias=False,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        target_layer_ids=(5, 19, 33, 47, 61, 75),
        mask_token_id=154856,
        tap_adapter_id="glm53_post_layer",
        validated_tensor_parallel_sizes=(4,),
        allow_expert_parallel=False,
        allow_decode_context_parallel=False,
    ),
    DFlash2Profile(
        profile_id="kimi_k31_pro",
        target_identities=(
            ("KimiK31ForConditionalGeneration", "kimi_k31", "kimi_linear"),
            # As ATOM normalizes the K3.1 checkpoint (`_normalize_kimi_config`).
            ("KimiK3ForConditionalGeneration", "kimi_linear", "kimi_linear"),
            ("KimiLinearForCausalLM", "kimi_linear", "kimi_linear"),
        ),
        draft_model_type="qwen3",
        hidden_size=7168,
        vocab_size=163840,
        num_target_layers=93,
        num_hidden_layers=5,
        num_attention_heads=96,
        num_key_value_heads=1,
        head_dim=576,
        intermediate_size=14336,
        sliding_window=1024,
        max_position_embeddings=1048576,
        rope_theta=50000,
        attention_bias=False,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        target_layer_ids=(7, 23, 51, 67, 83, 91),
        mask_token_id=163824,
        selector_top_k=32,
        block_size=5,
        tap_adapter_id="kimi_k31_attn_res",
        validated_tensor_parallel_sizes=(8,),
        allow_expert_parallel=False,
        mla_geometry=(1536, 512, 128, 64, 128),
        causal_block=True,
        # The model card serves the same weights at 8 tokens.
        max_block_size=8,
    ),
)

TARGET_ARCHITECTURE = DFLASH2_PROFILES[0].target_architectures[0]
TARGET_LAYER_IDS = DFLASH2_PROFILES[0].target_layer_ids


@dataclass(frozen=True)
class DFlash2Geometry:
    profile: DFlash2Profile
    block_size: int
    proposal_count: int
    hidden_size: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    sliding_window: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_target_layers: int
    num_hidden_layers: int

    @property
    def tap_width(self) -> int:
        return self.profile.tap_width


def _only_architecture(config, field: str) -> str:
    architectures = tuple(getattr(config, "architectures", ()) or ())
    if len(architectures) != 1:
        raise ValueError(
            f"{field} architecture: expected one value, got {architectures}"
        )
    return architectures[0]


def _require_equal(field: str, observed, expected) -> None:
    if observed != expected:
        raise ValueError(f"{field}: checkpoint has {observed!r}, expected {expected!r}")


def _get_text_config(config):
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", config)


def _target_identity(target_config) -> tuple[str, str, str]:
    text_config = _get_text_config(target_config)
    return (
        _only_architecture(target_config, "target"),
        str(getattr(target_config, "model_type", "")),
        str(getattr(text_config, "model_type", "")),
    )


def _observed_geometry(draft_config, target_config) -> dict[str, object]:
    text = _get_text_config(target_config)
    values = getattr(draft_config, "dflash_config", {}) or {}
    draft_model_type = str(getattr(draft_config, "model_type", ""))
    if draft_model_type == "eagle":
        # vLLM wraps every speculative draft as an Eagle model after config
        # admission. The architecture and all checkpoint geometry below remain
        # the published DFlash2 values and are still matched exactly.
        draft_model_type = "qwen3"
    rope = (
        getattr(draft_config, "rope_parameters", None)
        or getattr(draft_config, "rope_scaling", None)
        or {}
    )
    rope_theta = (
        rope.get("rope_theta")
        if isinstance(rope, dict)
        else getattr(rope, "rope_theta", None)
    )
    mla = getattr(draft_config, "dflash2_mla", None)
    mla_geometry = (
        None if mla is None else tuple(int(mla[field]) for field in MLA_GEOMETRY_FIELDS)
    )
    return {
        "draft model_type": draft_model_type,
        "hidden_size": int(getattr(draft_config, "hidden_size", -1)),
        "vocab_size": int(getattr(draft_config, "vocab_size", -1)),
        "num_target_layers": int(getattr(draft_config, "num_target_layers", -1)),
        "target hidden_size": int(getattr(text, "hidden_size", -1)),
        "target vocab_size": int(getattr(text, "vocab_size", -1)),
        "target num_hidden_layers": int(getattr(text, "num_hidden_layers", -1)),
        "draft num_hidden_layers": int(getattr(draft_config, "num_hidden_layers", -1)),
        "num_attention_heads": int(getattr(draft_config, "num_attention_heads", -1)),
        "num_key_value_heads": int(getattr(draft_config, "num_key_value_heads", -1)),
        "head_dim": int(getattr(draft_config, "head_dim", -1)),
        "intermediate_size": int(getattr(draft_config, "intermediate_size", -1)),
        "sliding_window": int(getattr(draft_config, "sliding_window", -1)),
        "max_position_embeddings": int(
            getattr(draft_config, "max_position_embeddings", -1)
        ),
        "rope_theta": float(
            rope_theta
            if rope_theta is not None
            else getattr(draft_config, "rope_theta", -1)
        ),
        "attention_bias": getattr(draft_config, "attention_bias", None),
        "rms_norm_eps": float(getattr(draft_config, "rms_norm_eps", -1)),
        "hidden_act": str(getattr(draft_config, "hidden_act", "")),
        "layer_types": tuple(getattr(draft_config, "layer_types", ()) or ()),
        "block_size": int(values.get("block_size", -1)),
        "conv_kernel_size": int(values.get("conv_kernel_size", -1)),
        "conv_group_size": int(values.get("conv_group_size", -1)),
        "selector_rank": int(values.get("selector_rank", -1)),
        "selector_top_k": int(values.get("selector_top_k", -1)),
        "mask_token_id": int(values.get("mask_token_id", -1)),
        "target_layer_ids": tuple(
            int(value) for value in values.get("target_layer_ids", ())
        ),
        "mla geometry": mla_geometry,
    }


def _profile_expected(profile: DFlash2Profile) -> dict[str, object]:
    return {
        "draft model_type": profile.draft_model_type,
        "hidden_size": profile.hidden_size,
        "vocab_size": profile.vocab_size,
        "num_target_layers": profile.num_target_layers,
        "target hidden_size": profile.hidden_size,
        "target vocab_size": profile.vocab_size,
        "target num_hidden_layers": profile.num_target_layers,
        "draft num_hidden_layers": profile.num_hidden_layers,
        "num_attention_heads": profile.num_attention_heads,
        "num_key_value_heads": profile.num_key_value_heads,
        "head_dim": profile.head_dim,
        "intermediate_size": profile.intermediate_size,
        "sliding_window": profile.sliding_window,
        "max_position_embeddings": profile.max_position_embeddings,
        "rope_theta": float(profile.rope_theta),
        "attention_bias": profile.attention_bias,
        "rms_norm_eps": profile.rms_norm_eps,
        "hidden_act": profile.hidden_act,
        "layer_types": ("sliding_attention",) * profile.num_hidden_layers,
        "block_size": profile.block_size,
        "conv_kernel_size": profile.conv_kernel_size,
        "conv_group_size": profile.conv_group_size,
        "selector_rank": profile.selector_rank,
        "selector_top_k": profile.selector_top_k,
        "mask_token_id": profile.mask_token_id,
        "target_layer_ids": profile.target_layer_ids,
        "mla geometry": profile.mla_geometry,
    }


def resolve_dflash2_profile(draft_config, target_config) -> DFlash2Profile:
    """Resolve one exact published profile; reject near matches and ambiguity."""
    _require_equal(
        "draft architecture",
        _only_architecture(draft_config, "draft"),
        DRAFT_ARCHITECTURE,
    )
    identity = _target_identity(target_config)
    identity_matches = [
        profile for profile in DFLASH2_PROFILES if identity in profile.target_identities
    ]
    if not identity_matches:
        known_architectures = {
            candidate[0]
            for profile in DFLASH2_PROFILES
            for candidate in profile.target_identities
        }
        architecture_matches = [
            candidate
            for profile in DFLASH2_PROFILES
            for candidate in profile.target_identities
            if candidate[0] == identity[0]
        ]
        model_matches = [
            candidate
            for candidate in architecture_matches
            if candidate[1] == identity[1]
        ]
        mismatch = (
            "target architecture"
            if identity[0] not in known_architectures
            else "target model_type" if not model_matches else "target text model_type"
        )
        raise ValueError(
            f"no exact DFlash2 profile: {mismatch}; target identity "
            f"(architecture={identity[0]!r}, model_type={identity[1]!r}, "
            f"text_model_type={identity[2]!r})"
        )
    observed = _observed_geometry(draft_config, target_config)
    matches = [
        profile
        for profile in identity_matches
        if observed == _profile_expected(profile)
    ]
    if len(matches) > 1:
        raise ValueError(
            "ambiguous DFlash2 profile match: "
            f"{tuple(profile.profile_id for profile in matches)}"
        )
    if len(matches) == 1:
        return matches[0]
    profile = identity_matches[0]
    expected = _profile_expected(profile)
    mismatch = next(field for field in expected if observed[field] != expected[field])
    raise ValueError(
        f"no exact DFlash2 profile {profile.profile_id!r}: {mismatch}: "
        f"checkpoint has {observed[mismatch]!r}, expected {expected[mismatch]!r}"
    )


def dflash2_max_proposals(profile: DFlash2Profile) -> int:
    return (profile.max_block_size or profile.block_size) - 1


def validate_dflash2_admission(
    draft_config,
    target_config,
    num_speculative_tokens: int,
    *,
    pipeline_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
    enable_mixed_prefill_decode: bool = False,
    tensor_parallel_size: int | None = None,
    enable_expert_parallel: bool | None = None,
    decode_context_parallel_size: int | None = None,
    enable_tbo: bool = False,
    kv_transfer_config: object | None = None,
    draft_uses_mrope: bool = False,
    draft_is_multimodal: bool = False,
    mono_enabled: bool = False,
) -> DFlash2Geometry:
    """Validate DFlash2 before framework model weights or caches are allocated."""
    profile = resolve_dflash2_profile(draft_config, target_config)
    block_size = profile.block_size
    proposal_count = int(num_speculative_tokens)
    if not 1 <= proposal_count <= dflash2_max_proposals(profile):
        raise ValueError(
            "num_speculative_tokens must be between 1 and "
            f"{dflash2_max_proposals(profile)} for profile "
            f"{profile.profile_id!r}, got {proposal_count}"
        )
    layer_ids = profile.target_layer_ids
    if any(a >= b for a, b in itertools.pairwise(layer_ids)):
        raise ValueError(
            f"target_layer_ids must be strictly increasing, got {layer_ids}"
        )
    target_layers = profile.num_target_layers
    if any(not 0 <= value < target_layers for value in layer_ids):
        raise ValueError(
            f"target_layer_ids {layer_ids} must be in [0, {target_layers})"
        )

    if pipeline_parallel_size != 1:
        raise ValueError(
            "DFlash2 does not support pipeline parallelism: shared target "
            "embedding/head and target taps require PP=1."
        )
    if prefill_context_parallel_size != 1:
        raise ValueError("DFlash2 does not support prefill context parallelism (PCP).")
    if enable_mixed_prefill_decode:
        raise ValueError(
            "DFlash2 does not support mixed prefill/decode with lossless q staging."
        )
    if enable_tbo:
        raise ValueError(
            "DFlash2 does not support TBO until target and draft state "
            "settlement is covered across micro-batches."
        )
    if kv_transfer_config:
        raise ValueError(
            "DFlash2 does not support KV transfer/offload until target KDA, "
            "MLA, index-cache, tail, and draft-pool restoration are covered."
        )
    if (
        tensor_parallel_size is not None
        and profile.validated_tensor_parallel_sizes
        and tensor_parallel_size not in profile.validated_tensor_parallel_sizes
    ):
        allowed = ", ".join(
            f"TP{size}" for size in profile.validated_tensor_parallel_sizes
        )
        raise ValueError(
            f"DFlash2 profile {profile.profile_id!r} is validated only at "
            f"{allowed}, got TP{tensor_parallel_size}"
        )
    if enable_expert_parallel and not profile.allow_expert_parallel:
        raise ValueError(
            f"DFlash2 profile {profile.profile_id!r} does not support expert parallelism"
        )
    if (
        decode_context_parallel_size is not None
        and decode_context_parallel_size != 1
        and not profile.allow_decode_context_parallel
    ):
        raise ValueError(
            f"DFlash2 profile {profile.profile_id!r} does not support decode "
            "context parallelism"
        )
    if draft_uses_mrope:
        raise ValueError(
            "DFlash2 is text-only; an MRoPE draft configuration is unsupported."
        )
    if draft_is_multimodal:
        raise ValueError(
            "DFlash2 is text-only; a multimodal draft configuration is unsupported."
        )
    if mono_enabled:
        raise ValueError(
            "Mono cannot run with DFlash2: DFlash2 requires the production "
            "target layer ABI."
        )

    return DFlash2Geometry(
        profile=profile,
        block_size=block_size,
        proposal_count=proposal_count,
        hidden_size=profile.hidden_size,
        conv_kernel_size=profile.conv_kernel_size,
        conv_group_size=profile.conv_group_size,
        selector_rank=profile.selector_rank,
        selector_top_k=profile.selector_top_k,
        target_layer_ids=layer_ids,
        mask_token_id=profile.mask_token_id,
        sliding_window=profile.sliding_window,
        num_attention_heads=profile.num_attention_heads,
        num_key_value_heads=profile.num_key_value_heads,
        head_dim=profile.head_dim,
        intermediate_size=profile.intermediate_size,
        num_target_layers=profile.num_target_layers,
        num_hidden_layers=profile.num_hidden_layers,
    )


def validate_text_only_request(
    positions: torch.Tensor | Mapping[object, object] | None,
    multimodal_data: object | None,
    *,
    multimodal_position_deltas: object | None = None,
    is_multimodal: torch.Tensor | None = None,
    multimodal_kwargs: Mapping[str, object] | None = None,
) -> None:
    if multimodal_data:
        raise ValueError(
            "DFlash2 is text-only; use the non-speculative target for multimodal input"
        )
    if multimodal_position_deltas:
        raise ValueError(
            "DFlash2 is text-only; multimodal MRoPE position deltas are unsupported"
        )
    if is_multimodal is not None:
        has_multimodal = torch.any(is_multimodal)
        message = "DFlash2 is text-only; image/video embedding rows are unsupported"
        if is_multimodal.is_cuda:
            torch._assert_async(~has_multimodal, message)
        elif bool(has_multimodal):
            raise ValueError(message)
    if multimodal_kwargs:
        markers = ("image", "video", "pixel", "audio", "multimodal", "multi_modal")
        keys = tuple(
            key
            for key in multimodal_kwargs
            if key.startswith("mm_")
            or key.endswith("_mm")
            or any(marker in key for marker in markers)
        )
        if keys:
            raise ValueError(
                "DFlash2 is text-only; multimodal model kwargs are unsupported: "
                f"{keys}"
            )

    if positions is None:
        return
    values = positions.values() if isinstance(positions, Mapping) else (positions,)
    message = (
        "DFlash2 is text-only; non-identical MRoPE position planes are unsupported"
    )
    for value in values:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if tensor.ndim == 1:
            continue
        if tensor.ndim != 2 or tensor.shape[0] != 3:
            raise ValueError(f"{message}, got shape {tuple(tensor.shape)}")
        equal_planes = torch.all(tensor == tensor[0:1])
        if tensor.is_cuda:
            torch._assert_async(equal_planes, message)
        elif not bool(equal_planes):
            raise ValueError(message)


def resolved_dflash2_kv_dtype(requested: str) -> torch.dtype:
    """The exact dtype ATOM/AIter's draft allocator resolves for this family."""
    normalized = "bf16" if requested == "bfloat16" else requested
    if normalized not in {"bf16", "fp8"}:
        raise ValueError(
            f"DFlash2 draft KV dtype must be bf16/bfloat16 or fp8, got {requested!r}"
        )
    from atom.config import kv_cache_torch_dtype

    return kv_cache_torch_dtype(normalized)


def validate_bound_dflash2_kv(
    layer_caches, requested: str, *, expected_layers: int
) -> torch.dtype:
    """Validate the private draft reader against vLLM's allocated cache views."""
    caches = tuple(layer_caches)
    if len(caches) != expected_layers:
        raise ValueError(
            f"DFlash2 expected bound KV for {expected_layers} layers, "
            f"got {len(caches)}"
        )
    expected_dtype = resolved_dflash2_kv_dtype(requested)

    def tensors(value):
        if isinstance(value, torch.Tensor):
            return (value,)
        if isinstance(value, dict):
            return tuple(
                tensor for child in value.values() for tensor in tensors(child)
            )
        if isinstance(value, (list, tuple)):
            return tuple(tensor for child in value for tensor in tensors(child))
        return ()

    observed_dtype = None
    for layer, cache in enumerate(caches):
        bound = tensors(cache)
        if not bound:
            raise ValueError(f"DFlash2 layer {layer} has no bound private KV tensor")
        for tensor in bound:
            if tensor.dtype != expected_dtype:
                raise ValueError(
                    f"DFlash2 layer {layer} bound KV dtype {tensor.dtype} "
                    f"does not match requested {requested} ({expected_dtype})"
                )
            if observed_dtype is None:
                observed_dtype = tensor.dtype
            elif tensor.dtype != observed_dtype:
                raise ValueError(
                    f"DFlash2 layer {layer} bound KV dtype {tensor.dtype} "
                    f"differs from {observed_dtype}"
                )
    assert observed_dtype is not None
    return expected_dtype


def reject_qwen38_mono(enabled: bool) -> None:
    if enabled:
        raise ValueError(
            "Qwen3.8 Mono cannot run with DFlash2: DFlash2 requires the "
            "production Qwen3.5 layer ABI"
        )
