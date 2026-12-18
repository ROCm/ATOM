# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step's served deployment and
the stand-down of the deployment gate that each module's autouse `cpu` fixture
applies, shared by tests/test_deepseek_v41_gfx1250.py and
tests/gpu/test_deepseek_v41_gfx1250.py.

Kept apart from the CPU test module on purpose: that module loads the
kernel plan modules under a FlyDSL stand-in at import, after which a real
FlyDSL import in the same process aborts (nanobind registers its types twice).
"""

from types import SimpleNamespace as NS

from atom.models.deepseek_v41.mono.gfx1250 import config
from atom.mono.runtime import deployment


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": NS(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_return_routed_experts": False,
        "enable_tbo_decode": False,
        "compilation_config": NS(level=0),
        "kv_cache_dtype": "bf16",
        "index_cache_dtype": "fp8",
        "speculative_config": NS(method="dspark", num_speculative_tokens=5),
        "dspark": NS(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return NS(**fields)


def stand_down_device_gate(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.setenv("ATOM_MONO_CHECK", "0")
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)
