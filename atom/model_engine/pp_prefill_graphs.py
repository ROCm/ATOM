# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_PP_PREFILL_GRAPHS: a pipeline stage under --enforce-eager records the
prefill token graphs on the ``forward_vars`` slot the ring keeps for them
(``ModelRunner._pp_graph_slot``) and replays them for a prefill-only pass that
fits a bucket. ``ModelRunner`` asks ``replays_pp_prefill_graph`` when it picks a
forward's slot and calls ``record_pp_prefill_graphs`` once its KV cache is
primed."""

import gc

import torch

from atom.utils.region_graph import TokenGraph, retain_eager_cache


def replays_pp_prefill_graph(runner, batch) -> bool:
    """Whether ``batch`` replays the prefill token graphs a pipeline stage
    recorded: a prefill-only pass a bucket holds, the same answer on every
    stage, as each records the same buckets."""
    return (
        runner._pp_graph_slot is not None
        and batch.has_prefill
        and not batch.is_mixed
        and not batch.is_dummy_run
        and TokenGraph.bucket(batch.total_tokens_num, "prefill") is not None
    )


@torch.inference_mode()
def record_pp_prefill_graphs(runner, cache_primed: bool) -> None:
    """Record the prefill token graphs (``runner._record_prefill_graphs``) on
    their forward_vars slot, as ``capture_cudagraph`` does with no decode
    buckets, the same buckets on every stage."""
    # Here, not at the top: the module imports without AITER (the CPU tests).
    from aiter.dist.parallel_state import get_pp_group, graph_capture

    if runner.config.weight_sync_runner:
        # Rollout sleep frees the weights and the KV pool these graphs read, and
        # its release and recapture (atom/rollout) skip an --enforce-eager runner.
        raise RuntimeError(
            "ATOM_PP_PREFILL_GRAPHS does not serve a weight-sync (RLHF rollout) runner"
        )
    if not (
        runner._pp_ipc
        and runner.attn_metadata_builder.prefill_token_graph_sizes is not None
    ):
        # The one setup measured (accuracy and the KV reserve): a builder that
        # declares no buckets records graphs the budget leaves out
        # (`_prefill_token_graph_overhead`), and the NCCL boundary sends a
        # replay's outputs by another path.
        raise RuntimeError(
            "ATOM_PP_PREFILL_GRAPHS serves Kimi-K3.1 over the PP IPC boundary "
            "(ATOM_PP_IPC_K3=1, one rank a stage) alone"
        )
    turn = runner._fv_idx
    runner._fv_idx = runner._pp_graph_slot
    runner._select_forward_vars()
    try:
        # What the dummy steps stage writes no KV (`blank_cache_write_targets`).
        runner.h2d_owner.begin()
        runner.attn_metadata_builder.blank_cache_write_targets()
        runner.h2d_owner.finish()
        # No GC during capture: a finalizer's hipModuleUnload aborts it.
        gc.collect()
        gc.disable()
        try:
            with retain_eager_cache(cache_primed), graph_capture():
                runner._record_prefill_graphs()
        finally:
            gc.enable()
        runner.attn_metadata_builder.reset_cache_after_capture()
    finally:
        runner._fv_idx = turn
        runner._select_forward_vars()
    # Every stage pads a pass to the same bucket, or none: what one sends,
    # the next one replays.
    pp = get_pp_group()
    every = [None] * pp.world_size
    sizes = TokenGraph.captured_sizes("prefill")
    torch.distributed.all_gather_object(every, sizes, group=pp.cpu_group)
    if len(set(every)) > 1:
        raise RuntimeError(f"PP stages recorded unequal prefill buckets: {every}")
