# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Single build-time admission and shared step predicates for gfx1250 V4.1-Flash."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs

DEFAULT_RUNNER = "atom.model_engine.model_runner.ModelRunner"
FLASH_RUNNER = "atom.models.deepseek_v41.flash_runner.FlashModelRunner"

_FLASH_GEOMETRY = {
    "hidden_size": 5120,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "head_dim": 512,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "moe_intermediate_size": 2304,
    "n_routed_experts": 384,
    "num_experts_per_tok": 6,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
}


@dataclass(frozen=True)
class FlashProfile:
    mode: Literal["tp4_c16", "dep4"]


def _field(obj, key):
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def flash_geometry(hf_config) -> bool:
    if _field(hf_config, "architectures") != ["DeepseekV41ForCausalLM"]:
        return False
    quant = _field(hf_config, "quantization_config")
    if _field(hf_config, "model_type") == "deepseek_v41":
        hf_config = _field(hf_config, "text_config")
        if isinstance(hf_config, Mapping):
            quant = hf_config.get("quantization_config", quant)
        else:
            quant = getattr(hf_config, "quantization_config", quant)
    return (
        _field(hf_config, "model_type") == "deepseek_v41_text"
        and not _field(hf_config, "fp4ptpc")
        and _field(quant, "quant_method") == "fp8"
        and _field(quant, "expert_dtype") == "fp4"
        and _field(quant, "weight_block_size") in ([32, 32], (32, 32))
        and _field(quant, "scale_fmt") == "ue8m0"
        and _field(quant, "activation_scheme") == "dynamic"
        and all(_field(hf_config, k) == v for k, v in _FLASH_GEOMETRY.items())
    )


def _static_weights_only(config) -> bool:
    return (
        config.weight_cache_session is None
        and not config.weight_sync_runner
        and not config.sleep_keeps_memory_resident
        and envs.ATOM_PRELOAD == "off"
        and not envs.ATOM_ENABLE_RECAPTURE
    )


def _resolve_layout(
    tp_size: int,
    dp_size: int,
    local_tp: int | None,
    local_dp: int | None,
    use_ep: bool,
    use_dpa: bool,
    max_num_seqs: int,
) -> Literal["tp4_c16", "dep4"] | None:
    if local_tp not in (None, tp_size) or local_dp not in (None, dp_size):
        return None
    if (
        not use_ep
        and not use_dpa
        and (tp_size, dp_size) == (4, 1)
        and max_num_seqs == 64
    ):
        return "tp4_c16"
    if (
        use_ep
        and use_dpa
        and (tp_size, dp_size) in ((4, 1), (1, 4))
        and max_num_seqs in (64, 128)
    ):
        return "dep4"
    return None


def _requested_profile() -> Literal["tp4_c16", "dep4"] | None:
    # Stock V4.1 also runs with AITER releases without the Flash extension.
    if os.getenv("AITER_DSV41_PROFILE", "").strip() in ("", "0", "off", "none"):
        return None
    from aiter.ops.flydsl.dep4 import dsv41_flash_profile

    return dsv41_flash_profile()


def _admit_local(
    config,
    *,
    arch: str | None = None,
    device: torch.device | None = None,
    check_groups: bool = False,
) -> FlashProfile | None:
    if not flash_geometry(config.hf_config):
        if check_groups:
            raise ValueError(
                "FlashModelRunner requires DeepSeek-V4.1-Flash geometry and quantization"
            )
        return None
    requested = _requested_profile()
    if requested is None:
        if check_groups:
            raise ValueError("FlashModelRunner requires AITER_DSV41_PROFILE")
        return None
    if is_plugin_mode() or config.plugin_config is not None:
        raise ValueError("AITER_DSV41_PROFILE is supported only on native ATOM serving")
    if not _static_weights_only(config):
        raise ValueError(
            "AITER_DSV41_PROFILE does not support ATOM_PRELOAD, weight sync, "
            "sleep, or ATOM_ENABLE_RECAPTURE"
        )
    if str(envs.ATOM_KV_OFFLOAD).strip().lower() not in ("", "off", "0", "none"):
        raise ValueError("AITER_DSV41_PROFILE does not support ATOM_KV_OFFLOAD")
    if envs.ATOM_DSV41_A8W4_ATTN == "off":
        raise ValueError("AITER_DSV41_PROFILE requires ATOM_DSV41_A8W4_ATTN!=off")
    if str(envs.ATOM_DSV41_MONO_HI).strip() not in ("", "0"):
        raise ValueError("AITER_DSV41_PROFILE rejects ATOM_DSV41_MONO_HI!=0")
    if envs.ATOM_SPEC_LOSSLESS_SAMPLING and envs.ATOM_ENABLE_RELAXED_MTP:
        raise ValueError(
            "AITER_DSV41_PROFILE with lossless sampling rejects ATOM_ENABLE_RELAXED_MTP=1"
        )
    if config.hf_overrides or config.load_dummy:
        raise ValueError(
            "AITER_DSV41_PROFILE requires an unmodified native checkpoint on disk"
        )
    spec = config.speculative_config
    if (
        config.kv_cache_dtype != "fp4"
        or config.index_cache_dtype != "fp4"
        or config.kv_cache_block_size != 128
        or config.attn_prefill_chunk_size != 16384
        or config.max_num_batched_tokens != 16384
        or spec is None
        or spec.method != "dspark"
        or spec.num_speculative_tokens != 5
        or config.compilation_config.level != 0
        or config.moe_backend != "standard"
        or config.dp_logical_size not in (0, 1)
        or config.pipeline_parallel_size != 1
        or config.sequence_parallel_size != 1
        or config.prefill_context_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or config.enable_tbo
        or config.enable_tbo_decode
        or config.enable_mixed_prefill_decode
        or config.encoder_only
        or config.enable_low_latency
        or config.enable_rapidserve
        or config.enforce_eager
        or config.fake_eplb
        or config.eplb_enable
        or config.kv_transfer_config
        or config.enable_dwdp
    ):
        raise ValueError(
            "AITER_DSV41_PROFILE requires FP4 KV/index, 128-token pages, 16384 chunk/"
            "batched tokens, --level 0, standard moe_backend, --method dspark "
            "--num-speculative-tokens 5, and no TBO/PP/SP/PCP/DCP/EPLB/KV-transfer/eager overrides"
        )

    pc = config.parallel_config
    local_tp = pc.tensor_parallel_size_local
    if (
        config.enable_dp_attention
        and config.tensor_parallel_size == 1
        and pc.data_parallel_size == 4
        and local_tp == 4
    ):
        # layout_engines expands the TP ranks while keeping the initial local width.
        local_tp = 1
    mode = _resolve_layout(
        config.tensor_parallel_size,
        pc.data_parallel_size,
        local_tp,
        pc.data_parallel_size_local,
        config.enable_expert_parallel,
        config.enable_dp_attention,
        config.max_num_seqs,
    )
    if mode is None:
        raise ValueError(
            "AITER_DSV41_PROFILE requires TP4 (--max-num-seqs 64) or DEP4 "
            "(--enable-expert-parallel --enable-dp-attention --max-num-seqs 64|128)"
        )
    if mode != requested:
        raise ValueError(
            f"AITER_DSV41_PROFILE={requested!r} does not match launch layout {mode!r}"
        )
    if (
        envs.ATOM_USE_TRITON_MOE
        or envs.ATOM_USE_TRITON_MOE_DECODE
        or envs.ATOM_USE_TRITON_MOE_A4W4
    ):
        raise ValueError("AITER_DSV41_PROFILE rejects Triton MoE overrides")
    if envs.ATOM_MONO_ENABLE:
        raise ValueError("Flash serving profile requires ATOM_MONO_ENABLE=0")

    device_index: int | None = None
    if device is not None:
        if device.type != "cuda" or device.index is None:
            raise ValueError(
                f"AITER_DSV41_PROFILE requires a CUDA device with index, got {device!r}"
            )
        device_index = device.index
        if arch is None:
            from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

            arch = get_gfx_runtime_for_device(device)
    if arch is not None and arch != "gfx1250":
        raise ValueError(f"AITER_DSV41_PROFILE requires gfx1250, got {arch!r}")

    from aiter.ops.flydsl.dep4 import validate_dsv41_flash_profile

    validate_dsv41_flash_profile(mode, device_index)

    if check_groups:
        from aiter.dist.parallel_state import get_dp_group, get_tp_group

        from atom.distributed.pcp_utils import get_pcp_group

        tp_group = get_tp_group()
        expected_tp = 4 if mode == "tp4_c16" else 1
        if tp_group.world_size != expected_tp:
            raise ValueError(
                f"Flash {mode} expected tp_world_size={expected_tp}, got {tp_group.world_size}"
            )
        if mode == "dep4" and (
            get_dp_group().world_size != 4 or get_pcp_group().world_size != 1
        ):
            raise ValueError("Flash dep4 requires dp_world_size=4 and pcp_world_size=1")

    return FlashProfile(mode=mode)


def admit(
    config,
    *,
    arch: str | None = None,
    device: torch.device | None = None,
    check_groups: bool = False,
) -> FlashProfile | None:
    """Decide the gfx1250 V4.1-Flash serving profile once, or fail fast."""
    if not check_groups:
        return _admit_local(config, arch=arch, device=device, check_groups=False)

    group = None
    if torch.distributed.is_initialized():
        from aiter.dist.parallel_state import get_world_group

        from atom.distributed.group_agreement import group_agree

        world = get_world_group()
        if world.world_size > 1:
            group = world.cpu_group

    profile: FlashProfile | None = None
    try:
        profile = _admit_local(config, arch=arch, device=device, check_groups=True)
    finally:
        local_ok = profile is not None
        agreed = group_agree(local_ok, group) if group is not None else local_ok
        if local_ok and not agreed:
            raise ValueError("Peer rank failed Flash profile admission")
    if profile is None:
        raise ValueError("Peer rank failed Flash profile admission")
    return profile


def select_flash_runner(config) -> None:
    if torch.version.hip is None or not flash_geometry(config.hf_config):
        return
    if _requested_profile() is None:
        return
    if config.runner_qualname not in (DEFAULT_RUNNER, FLASH_RUNNER):
        raise ValueError("AITER_DSV41_PROFILE requires the default runner_qualname")
    pc = config.parallel_config
    if (
        config.tensor_parallel_size != 4
        or pc.data_parallel_size != 1
        or pc.tensor_parallel_rank
        or pc.data_parallel_rank
        or pc.data_parallel_rank_local
    ):
        raise ValueError("AITER_DSV41_PROFILE requires a single local 4-GPU launch")
    admit(config)
    config.runner_qualname = FLASH_RUNNER


def is_flash_decode_step(context, *, require_unified: bool = False) -> bool:
    """True when the step is a pure target decode with no peer prefill."""
    if context is None or context.is_prefill or context.is_draft:
        return False
    if require_unified and not context.running_tokens_are_unified:
        return False
    mode = context.forward_mode
    return mode is None or not mode.sync.any_rank_has_prefill
