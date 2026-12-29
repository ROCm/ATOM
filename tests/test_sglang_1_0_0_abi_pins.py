# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pins for SGLang 1.0.0 ABI gaps that broke MiniMax / DeepSeek-V4 accuracy.

These are source-level pins so Pre Checkin catches a regression without
importing torch/SGLang (this host and the non-GPU shard both need that).
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _method_body(path: Path, method_name: str) -> str:
    text = path.read_text(encoding="utf-8")
    marker = f"def {method_name}("
    start = text.index(marker)
    # Next top-level method on the same indent, or end of class-ish block.
    rest = text[start:]
    lines = rest.splitlines()
    body = [lines[0]]
    for line in lines[1:]:
        if line.startswith(("    def ", "class ")):
            break
        body.append(line)
    return "\n".join(body)


def test_draft_extend_v2_mha_uses_runner_ids_and_iteration_ids():
    """MiniMax EAGLE3 died on missing kv_index_translator (0.5.x API)."""
    path = (
        REPO
        / "atom"
        / "plugin"
        / "sglang"
        / "attention_backend"
        / "full_attention"
        / "full_attention_backend.py"
    )
    body = _method_body(path, "_init_draft_extend_v2_mha")
    assert "kv_index_translator" not in body
    assert "kv_loc_plan" not in body
    assert "runner_ids=self.runner_ids" in body
    assert "plan=forward_batch.iteration_ids" in body


def test_draft_extend_mha_and_mla_forward_runner_ids():
    path = (
        REPO
        / "atom"
        / "plugin"
        / "sglang"
        / "attention_backend"
        / "full_attention"
        / "full_attention_backend.py"
    )
    for name in ("_init_draft_extend_mha", "_init_draft_extend_mla"):
        body = _method_body(path, name)
        assert "runner_ids=self.runner_ids" in body
        assert "self.req_to_token," not in body


def test_dsv4_proxy_exposes_request_window_memory_none():
    """DeepSeek-V4-Pro died when reset_request_rows read a missing attr."""
    path = REPO / "atom" / "plugin" / "sglang" / "deepseek_v4_bridge.py"
    text = path.read_text(encoding="utf-8")
    # Stay inside ATOMDeepSeekV4ProxyKVPool.__init__.
    start = text.index("class ATOMDeepSeekV4ProxyKVPool")
    init = text.index("def __init__(", start)
    next_def = text.index("\n    def ", init + 1)
    body = text[init:next_def]
    assert "self.request_window = None" in body
    assert "self.request_window_memory = None" in body


def test_dsv4_proxy_defines_clear_unaccepted_c128_draft_states():
    """DeepSeek-V4-Pro MTP3 verify died on a missing clear hook."""
    path = REPO / "atom" / "plugin" / "sglang" / "deepseek_v4_bridge.py"
    text = path.read_text(encoding="utf-8")
    start = text.index("class ATOMDeepSeekV4ProxyKVPool")
    # Class body until the next top-level def (install_...).
    end = text.index("\ndef install_deepseek_v4_proxy_pool_patch", start)
    body = text[start:end]
    assert "def clear_unaccepted_c128_draft_states(" in body
    assert "num_draft_tokens: int" in body
