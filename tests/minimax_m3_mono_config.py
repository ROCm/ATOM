# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An `atom_config` the MiniMax-M3 mono dispatch takes, for its tests."""

from types import SimpleNamespace


class CudagraphMode:
    def __init__(self, piecewise):
        self.piecewise = piecewise

    def uses_tr_hybrid(self):
        return self.piecewise


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "fp8",
        "kv_cache_block_size": 128,
        "max_model_len": 32768,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "enable_return_routed_experts": False,
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
        "speculative_config": None,
        "compilation_config": SimpleNamespace(cudagraph_mode=CudagraphMode(False)),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)
