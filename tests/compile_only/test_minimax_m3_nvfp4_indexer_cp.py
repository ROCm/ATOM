# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Indexer-only CP over MiniMax-M3's NVFP4 index cache: the call the CP decode hands
the installed aiter's NVFP4 scorer, which needs the aiter stack but no GPU. The GPU
tests (each shard's scores and the merged top-k against the TP decode's) are
tests/gpu/test_minimax_m3_nvfp4_indexer_cp.py, whose case constants these share.
"""

import inspect
import types

import torch
from aiter.ops import flydsl
from gpu.test_minimax_m3_nvfp4_indexer_cp import DIM, WORLD

from atom.model_ops.minimax_m3 import index_topk
from atom.model_ops.minimax_m3 import indexer_context_parallel as icp
from atom.model_ops.minimax_m3.index_buffers import IndexScoreBuffers
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace


def test_the_cp_scorer_hands_aiter_the_shard(monkeypatch):
    """The NVFP4 CP decode scores with aiter's public NVFP4 scorer: every index head of the
    step's rows over the shard's local blocks, the cache's two page views, the step's map
    and the record's workspace, and the shard. The call binds to the installed aiter's
    signature, so an aiter whose scorer does not take the shard (ROCm/aiter#8285) fails
    here, with no GPU."""
    signature = inspect.signature(flydsl.minimax_m3_index_score_nvfp4_flydsl)
    seen = {}

    def scorer(*args, **kwargs):
        signature.bind(*args, **kwargs)
        seen.update(args=args, kwargs=kwargs)
        return kwargs["out"]

    ops = types.SimpleNamespace(
        minimax_m3_index_score_prefill_nvfp4_flydsl=None,
        minimax_m3_index_score_nvfp4_flydsl=scorer,
    )
    monkeypatch.setattr(index_topk, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(index_topk, "nvfp4_page_views", lambda cache: ("data", "scale"))
    batch, S, local, rank = 3, 2, 5, 1
    rows = batch * S
    wmap = torch.zeros(4, 2, dtype=torch.int32)
    record = IndexScoreBuffers(
        LogitsWorkspace(WORLD * rows * local, "cpu"),
        wmap,
        local,
        nvfp4=True,
        cp_world=WORLD,
        cp_rank=rank,
    )
    q = torch.zeros(rows, WORLD, DIM)
    table = torch.zeros(batch, WORLD * local, dtype=torch.int32)
    seq = torch.ones(batch, dtype=torch.int32)
    out = icp.indexer_context_scores_fp4(
        q, "cache", table, seq, WORLD * local * 128, S, 0.5, record
    )
    assert out.shape == (WORLD, rows, local)
    args, kwargs = seen["args"], seen["kwargs"]
    assert args[0] is q and args[1:3] == ("data", "scale") and args[3] is table
    assert args[4] is seq and args[5:] == (S, WORLD, 0.5, local)
    assert kwargs["work_map"] is wmap and kwargs["out"] is out
    assert (kwargs["cp_world"], kwargs["cp_rank"]) == (WORLD, rank)
