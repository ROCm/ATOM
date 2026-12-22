# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V3 configuration shared by the target and NextN."""

from copy import copy

from transformers import PretrainedConfig


def prepare_deepseek_v3_mtp(config: PretrainedConfig) -> None:
    """Save the checkpoint identity that the shared NextN architecture loses."""
    architectures = getattr(config, "architectures", None) or ()
    # Transformers can restore the class model_type on a saved draft.
    # Its architecture is already DeepSeekMTPModel, so keep the first source.
    if "DeepseekV3ForCausalLM" in architectures:
        config.mtp_source = (config.model_type, list(architectures))


def deepseek_v3_source(config: PretrainedConfig) -> PretrainedConfig | None:
    """Read a NextN draft as its source without mutating the loaded config."""
    if "DeepSeekMTPModel" not in (getattr(config, "architectures", None) or ()):
        return config
    source = getattr(config, "mtp_source", None)
    if source is None:
        return None
    original = copy(config)
    original.model_type, original.architectures = source
    return original
