# SPDX-License-Identifier: MIT
"""Lifecycle of the compact V4.1 target and its immutable decode layouts."""

import logging
import os
from contextlib import nullcontext
from functools import cache

logger = logging.getLogger("atom")


@cache
def _warn_unavailable():
    logger.warning("C16 decode layouts unavailable; using native dispatch")


@cache
def _placement():
    try:
        from aiter.ops.flydsl import c16_phase2
    except ImportError:
        _warn_unavailable()
        return None
    return c16_phase2


def compact_requested(config):
    return (
        os.getenv("ATOM_C16_COMPACT") == "1"
        and config.tensor_parallel_size == 4
        and config.parallel_config.data_parallel_size == 1
    )


def _compatible_tuning():
    # Reject unsupported tile/activation overrides before trimming any weights.
    if os.getenv("AITER_TDM_NEXT_STAGE_PREFETCH", "0").strip() != "0":
        return False
    if os.getenv("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM", "2").strip() != "2":
        return False
    return all(
        os.getenv(key) in (None, "0", "")
        for key in (
            "AITER_FLYDSL_DISABLE_GEMM1_ACT",
            "AITER_FLYDSL_DISABLE_GEMM1_REQUANT",
            "AITER_GROUPED_GEMM_AS_PROLOGUE",
            "AITER_FLYDSL_PERSISTENT_WORKERS",
            "AITER_FLYDSL_PERSISTENT_WORKERS1",
            "AITER_FLYDSL_PERSISTENT_WORKERS2",
        )
    ) and all(
        os.getenv(key) in (None, "1", "")
        for key in (
            "AITER_FLYDSL_MXFP4_CLUSTER_M",
            "AITER_FLYDSL_MXFP4_CLUSTER_N",
        )
    )


def compact_loaded(model):
    return any(
        hasattr(block.ffn.experts.quant_method, "_compact_tp4_run")
        for block in getattr(model, "layers", ())
    )


def configure_target(runner, model, config):
    """Mark only the target's experts, before the loader changes their layout."""
    if not (
        compact_requested(config)
        and _compatible_tuning()
        and (getattr(config.hf_config, "architectures", None) or [None])[0]
        == "DeepseekV41ForCausalLM"
        and not config.weight_sync_runner
        and not hasattr(runner, "update_weights")
        and not config.enable_rapidserve
        and config.plugin_config is None
        and not getattr(config, "enable_tbo", False)
        and not config.enable_tbo_decode
        and not config.enable_dp_attention
        and not config.enable_expert_parallel
        and not config.eplb_enable
        and config.dp_logical_size in (0, 1)
        and config.sequence_parallel_size == 1
        and getattr(config, "prefill_context_parallel_size", 1) == 1
        and getattr(config, "pipeline_parallel_size", 1) == 1
        and 0 < config.max_num_batched_tokens <= 16384
    ):
        return False
    from aiter.dist.parallel_state import get_tp_group
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_tp_group().world_size != 4 or get_gfx_runtime() != "gfx1250":
        return False
    phase = os.getenv("AITER_C16_PHASE2") == "1"
    if phase and (config.enforce_eager or _placement() is None):
        return False
    for block in model.layers:
        block.ffn.experts._compact_tp4_target = True
    return phase


def enable_decode(model, config):
    """After layout checks, keep stream dispatch opaque even in single-stream mode."""
    enabled = False
    for block in model.layers:
        layer = block.ffn
        if hasattr(layer.experts.quant_method, "_compact_tp4_run"):
            config.compilation_config.static_forward_context[layer.prefix] = layer
            layer._c16 = True
            if getattr(block, "hc_ffn_fn_packed", None) is not None:
                from atom.model_ops.deepseek_v41.mhc_pre_delayed import (
                    fuse_quant_supported,
                )

                block.hc_ffn_fuse_quant = (
                    fuse_quant_supported() and layer.takes_mxfp8_input()
                )
            enabled = True
    model._c16_decode = enabled
    return enabled


def decode_scope(model, forward):
    """Scope the target's compiled stages, not its head or speculative draft."""
    placement = _placement()
    if placement is None:
        return nullcontext()
    context = forward.context
    mode = getattr(context, "forward_mode", None)
    enabled = (
        os.getenv("ATOM_C16_COMPACT") == "1"
        and os.getenv("AITER_C16_PHASE2") == "1"
        and getattr(context, "is_prefill", True) is False
        and getattr(context, "is_draft", True) is False
        and getattr(context, "running_tokens_are_unified", False)
        and not getattr(getattr(mode, "sync", None), "any_rank_has_prefill", False)
    )
    prepare = enabled and forward.in_hipgraph
    if prepare and not getattr(model, "_c16_weights_pinned", False):
        # From the first capture warmup on, a graph can retain raw pointers.
        model._c16_weights_pinned = True
    try:
        return placement.decode_scope(enabled, prepare=prepare)
    except TypeError:
        # Older AITER accepted only the phase flag. Never retry a forward.
        return placement.decode_scope(enabled)


def on_stream_fork(device):
    placement = _placement()
    fork = getattr(placement, "on_stream_fork", None)
    if fork is not None:
        fork(device)


def on_stream_join(device):
    placement = _placement()
    join = getattr(placement, "on_stream_join", None)
    if join is not None:
        join(device)


def decode_active():
    placement = _placement()
    return placement is not None and placement.active()


def invalidate_weights(model):
    """Called before a quiesced weight write, never from a serving forward."""
    if getattr(model, "_dep4_phase2", False) is True:
        raise RuntimeError("Immutable DEP4 weights require a new model worker")
    if getattr(model, "_c16_weights_pinned", False) is True:
        raise RuntimeError("Captured C16 weights require a new model worker")
    if getattr(model, "_c16_decode", False) is not True:
        return
    placement = _placement()
    if placement is not None:
        # In-place writes can change weights or scales without changing pointers.
        getattr(placement, "invalidate", lambda ptr: None)(None)
