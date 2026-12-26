# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What the opus flat-row MLA decode tests share: an ``MLAAttention`` built
with only its decode portion (tests/model_ops/test_opus_mla_layer.py on the
AITER stand-ins, tests/gpu/model_ops/test_opus_mla_gpu.py with the real
kernel). The class is the caller's: the stand-ins load their own
``attention_mla``."""

import torch

HEADS, RANK, ROPE = 16, 512, 64


def _layer(mla_attention, dcp_world_size=1, heads=HEADS, device="cpu"):
    # Only the decode portion, as tests/gpu/model_ops/test_mla_sparse_mtp_plan_rows.
    layer = mla_attention.__new__(mla_attention)
    torch.nn.Module.__init__(layer)
    layer.num_heads = heads
    layer.head_pad = 0
    layer.dcp_world_size = dcp_world_size
    layer.dcp_rank = dcp_world_size - 1
    layer.use_seg_mla = False
    layer.use_triton_mla = False
    layer.kv_shuffled = False
    layer.is_sparse_mla = False
    layer.kv_lora_rank = RANK
    layer.qk_rope_head_dim = ROPE
    layer.scale = (RANK + ROPE) ** -0.5
    layer.dtype = torch.bfloat16
    layer._q_scale = torch.ones(1, device=device)
    layer._k_scale = torch.ones(1, device=device)
    layer._dpa_persistent_supported = True
    layer.dcp_persistent_supported = True
    layer.sparse_dcp_metadata_rebuild = False
    layer._pad_decode_query_heads = lambda q: q
    layer._restore_decode_query_heads = lambda o, heads: o
    layer._v_up_proj_and_o_proj = lambda o: o
    return layer
