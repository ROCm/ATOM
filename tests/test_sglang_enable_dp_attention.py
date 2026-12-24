# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pin: SGLang 1.0.0 attention DP is read from ``attn_dp_size``."""

from types import SimpleNamespace

import atom.plugin.config as plugin_config


def test_sglang_enable_dp_attention_reads_attn_dp_size():
    """1.0.0 dropped ``enable_dp_attention``; width lives on ``attn_dp_size``."""
    assert (
        plugin_config._sglang_enable_dp_attention(SimpleNamespace(attn_dp_size=2))
        is True
    )
    assert (
        plugin_config._sglang_enable_dp_attention(SimpleNamespace(attn_dp_size=1))
        is False
    )
    # Legacy field still wins when present.
    legacy = SimpleNamespace(enable_dp_attention=True, attn_dp_size=1)
    assert plugin_config._sglang_enable_dp_attention(legacy) is True
    # Scale joiner: attn_dp_enabled with attn_dp_size still 1.
    assert (
        plugin_config._sglang_enable_dp_attention(
            SimpleNamespace(attn_dp_enabled=True, attn_dp_size=1)
        )
        is True
    )


def test_sglang_attn_dp_width_prefers_attn_dp_size():
    """Parallel layout must use attn_dp_size, not the scheduling dp_size."""
    assert (
        plugin_config._sglang_attn_dp_width(SimpleNamespace(attn_dp_size=8, dp_size=1))
        == 8
    )
    assert plugin_config._sglang_attn_dp_width(SimpleNamespace(dp_size=4)) == 4
