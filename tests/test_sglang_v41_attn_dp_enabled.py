# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pin: V4.1 refuses SGLang 1.0.0 scale-joiner attention DP."""

from types import SimpleNamespace

from atom.plugin.sglang.deepseek_v41_bridge import _sglang_dp_attention_on


def test_sglang_dp_attention_on_covers_scale_joiner():
    """attn_dp_enabled alone (attn_dp_size 1) is still attention DP."""
    assert (
        _sglang_dp_attention_on(SimpleNamespace(attn_dp_enabled=True, attn_dp_size=1))
        is True
    )
    assert _sglang_dp_attention_on(SimpleNamespace(attn_dp_size=2)) is True
    assert _sglang_dp_attention_on(SimpleNamespace(enable_dp_attention=True)) is True
    assert (
        _sglang_dp_attention_on(SimpleNamespace(attn_dp_enabled=False, attn_dp_size=1))
        is False
    )
