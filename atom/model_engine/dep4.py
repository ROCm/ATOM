# SPDX-License-Identifier: MIT
"""AITER Phase 2 dispatch for native DeepSeek-V4.1 target forwards."""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atom.config import Config
    from atom.utils.forward_context import Context


def dep4_fast_host() -> bool:
    """Read once per transport/engine at startup; stock keeps its original path."""
    return (
        os.getenv("AITER_DEP4_PHASE2") == "1"
        and os.getenv("ATOM_DEP4_FAST_HOST", "1") == "1"
    )


def dep4_enabled(config: "Config") -> bool:
    return (
        os.getenv("AITER_DEP4_PHASE2") == "1"
        and config.enable_dp_attention
        and not getattr(config, "enable_rapidserve", False)
        and (getattr(config.hf_config, "architectures", None) or [""])[0]
        == "DeepseekV41ForCausalLM"
    )


def dep4_runner_enabled(config: "Config", device) -> bool:
    """Enable placement and its KV reserve together, only for decode runners."""
    if not dep4_enabled(config) or config.enforce_eager:
        return False
    from atom.kv_transfer.disaggregation import kv_config_has_producer

    if kv_config_has_producer(getattr(config, "kv_transfer_config", None)):
        return False
    if device.type != "cuda" or device.index is None:
        return False
    try:
        from aiter.ops.flydsl.dep4 import partition_supported
    except ImportError:
        return False
    return partition_supported(device.index)


def dep4_target_forward(model, context: "Context"):
    """Select the call outside torch.compile, without replacing the model.

    Capture steps have no ForwardMode. On live steps a decoding rank can
    still be running its peers' prefill token graph.
    """
    mode = context.forward_mode
    if (
        context.is_prefill
        or context.is_draft
        or (mode is not None and mode.sync.any_rank_has_prefill)
    ):
        return model

    from aiter.ops.flydsl.dep4 import decode_scope

    def forward(*args, **kwargs):
        with decode_scope(prepare=mode is None):
            return model(*args, **kwargs)

    return forward
