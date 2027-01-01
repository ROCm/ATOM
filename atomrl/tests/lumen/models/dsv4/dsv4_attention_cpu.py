# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU stand-ins for running the real DSV4 attention and indexer modules in tests.

The Lumen linears and norm become BF16 PyTorch modules, and the sparse attention kernel a
PyTorch reference that also returns the LSE. The fixtures using them are in ``conftest.py``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

F = torch.nn.functional

REPO_ROOT = Path(__file__).parents[4]

HIDDEN, HEADS, SEQ, BSZ, TOPK = 64, 2, 32, 2, 3


def load_module(name, relpath):
    """A repo file as module ``name``, without its package's imports."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up while it loads.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sparse_attn_ref(q, kv, attn_sink, topk_idxs, sm_scale=None, return_lse=False):
    """Sparse attention with sink; the LSE is over the scaled scores and the sink (natural log)."""
    b, s, h, d = q.shape
    scale = sm_scale if sm_scale is not None else d**-0.5
    idx = topk_idxs.long()
    valid = idx >= 0
    # Cast before gathering so backward accumulates repeated KV indices in FP32.
    rows = kv.float()[
        torch.arange(b, device=idx.device)[:, None, None], idx.clamp(min=0)
    ]
    scores = torch.einsum("bshd,bskd->bshk", q.float(), rows) * scale
    scores = scores.masked_fill(~valid[:, :, None, :], float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
    lse = torch.logsumexp(torch.cat([scores, sink], dim=-1), dim=-1)
    out = torch.einsum(
        "bshk,bskd->bshd", torch.exp(scores - lse.unsqueeze(-1)), rows
    ).to(q.dtype)
    return (out, lse.detach()) if return_lse else out


class _Norm(torch.nn.Module):
    def __init__(self, config, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (
            xf
            * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


class _Linear(torch.nn.Module):
    def __init__(self, input_size, output_size, *, config, init_method, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.bfloat16)
        )
        init_method(self.weight)

    def forward(self, x):
        return F.linear(x, self.weight), None


_PACKAGES = (
    "atomrl.lumen",
    "atomrl.lumen.ops",
    "atomrl.lumen.kernels",
    "atomrl.lumen.kernels.dsv4",
    "atomrl.lumen.kernels.dsv4.sparse_mla",
    "atomrl.lumen.models",
    "atomrl.lumen.models.dsv4",
    "atomrl.lumen.models.dsv4.megatron",
    "atomrl.lumen.models.dsv4.ops",
)


def dsv4_modules():
    """Yields the real attention and indexer-training modules, without the GPU-only package
    imports; removes the Lumen modules afterwards."""
    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as mp:
        for name in _PACKAGES:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(REPO_ROOT / name.replace(".", "/"))]
            mp.setitem(sys.modules, name, pkg)
        layers = types.ModuleType("atomrl.lumen.models.dsv4.megatron.layers")
        layers.LumenNorm = _Norm
        layers.LumenDuplicatedLinear = layers.LumenColumnParallelLinear = (
            layers.LumenRowParallelLinear
        ) = _Linear
        mp.setitem(sys.modules, layers.__name__, layers)
        attn = types.ModuleType(
            "atomrl.lumen.kernels.dsv4.sparse_mla.triton_sparse_mla"
        )
        attn.sparse_attn_triton = sparse_attn_ref
        mp.setitem(sys.modules, attn.__name__, attn)
        mm = types.ModuleType("atomrl.lumen.kernels.dsv4.quant.precision_aligned_ops")
        mm.linear_bf16_fp32 = lambda x, weight: F.linear(x.float(), weight.float())
        mp.setitem(sys.modules, mm.__name__, mm)
        # cp_utils' index self-checks build their reference on the GPU.
        mp.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)

        yield SimpleNamespace(
            training=importlib.import_module(
                "atomrl.lumen.models.dsv4.megatron.indexer_training"
            ),
            attention=importlib.import_module(
                "atomrl.lumen.models.dsv4.megatron.deepseek_v4"
            ),
        )
    for name in set(sys.modules) - before:
        if name.startswith("atomrl.lumen"):
            del sys.modules[name]


def attention_config(mode, coeff):
    return SimpleNamespace(
        num_layers=1,
        mtp_num_layers=None,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        q_lora_rank=32,
        kv_lora_rank=512,
        qk_pos_emb_head_dim=64,
        dsv4_o_lora_rank=1024,
        dsv4_o_groups=2,
        dsv4_window_size=128,
        dsv4_compress_ratios=[4],
        dsv4_compress_rope_theta=160000,
        rotary_base=10000,
        rotary_scaling_factor=16,
        original_max_position_embeddings=65536,
        beta_fast=32,
        beta_slow=1,
        layernorm_epsilon=1e-6,
        init_method=lambda w: torch.nn.init.normal_(w, std=0.05),
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=TOPK,
        dsv4_dsa_topk_backend="torch",
        dsv4_csa_mode=mode,
        dsa_indexer_loss_coeff=coeff,
    )
