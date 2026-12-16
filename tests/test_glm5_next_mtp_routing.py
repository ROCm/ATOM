# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""GLM-5-Next's MTP config routing and parallel-mode refusals. The MTP model
and draft graph cases are tests/gpu/test_glm5_next_mtp_routing.py."""

from types import SimpleNamespace

from atom.config import SpeculativeConfig, _glm5_next_unsupported_features


def test_glm5_next_text_routes_to_glm_mtp_model():
    config = SimpleNamespace(
        model_type="glm5_next_text",
        architectures=["Glm5NextForConditionalGeneration"],
        num_nextn_predict_layers=1,
    )
    config.update = lambda values: [
        setattr(config, key, value) for key, value in values.items()
    ]

    SpeculativeConfig.hf_config_override(config)

    assert config.model_type == "glm5_next_mtp"
    assert config.architectures == ["Glm5NextMTPModel"]
    assert config.n_predict == 1


def test_glm5_next_allows_mtp_but_rejects_unimplemented_parallel_modes():
    config = SimpleNamespace(
        speculative_config=object(),
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
    )

    assert _glm5_next_unsupported_features(config) == []

    config.prefill_context_parallel_size = 2
    config.decode_context_parallel_size = 2
    config.enable_tbo = True
    assert _glm5_next_unsupported_features(config) == ["PCP", "DCP", "TBO"]
