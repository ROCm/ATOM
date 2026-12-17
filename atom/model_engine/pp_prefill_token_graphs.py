# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill token graphs for PP stages under enforce_eager
(`ATOM_PP_PREFILL_TOKEN_GRAPH`).

The PP-owned half of the feature: when it applies, the bucket ladder, the
recording (once per forward_vars ring slot) and the clone a replayed output
needs before the IPC send. The runner holds one instance, or None, and asks it
through `ModelRunner.pp_token_graphs`.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import TYPE_CHECKING

import torch
from aiter.dist.parallel_state import get_pp_group, graph_capture

from atom.config import pp_aux_relay_resident
from atom.distributed.group_agreement import group_agree
from atom.models.registry import records_pp_prefill_token_graphs
from atom.models.utils import IntermediateTensors
from atom.utils import envs
from atom.utils.forward_context import get_forward_context, reset_forward_context
from atom.utils.region_graph import TokenGraph, release_eager_cache

if TYPE_CHECKING:
    from atom.model_engine.model_runner import ModelRunner

logger = logging.getLogger("atom")

# The prefill buckets PP records when `ATOM_TOKEN_GRAPH_SIZES` is unset. A
# padded row costs about a third of a real one, so the ladder is fine where
# small steps crowd (64-wide to 256) and lands on the 256-multiples chunked
# prefills cut at; past 1536 a stage is no longer launch-bound and a bucket
# gained nothing on long contexts.
SIZES = (64, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536)


def wanted(config) -> bool:
    """Whether a runner on ``config`` records PP prefill token graphs."""
    return bool(
        config.enforce_eager
        and envs.ATOM_PP_PREFILL_TOKEN_GRAPH
        and config.pipeline_parallel_size > 1
    )


def owned_output(model_output):
    """A PP stage's outputs as its IPC send may keep them: cloned on the
    forward's stream when a token graph replayed, whose outputs lie in the
    graph pool the next replay writes over while the send's copy (its own
    stream) may still be reading them. The NCCL send clones on its own
    (`async_send_intermediate_tensors`)."""
    if getattr(get_forward_context(), "tr_graph", None) != "replay":
        return model_output
    return IntermediateTensors({k: v.clone() for k, v in model_output.tensors.items()})


class PPPrefillTokenGraphs:
    """One runner's PP prefill token graphs: a recording per ring slot, each
    step replaying its own slot's (`ForwardContext.token_graph_variant`)."""

    def __init__(self, runner: ModelRunner) -> None:
        self.runner = runner
        # The ring slot a recording is for; None outside `record`.
        self.recording_slot: int | None = None

    def reserve_relay(self, relay) -> None:
        """Give the DSpark aux relay its resident rows (the step's token
        budget) before the model's warmup compiles the forward, where the
        architecture is one these graphs cover: the relay's capture hooks run
        inside the compiled forward, which freezes their buffer choice (and
        keys the compile cache: `pp_aux_relay_resident`)."""
        runner = self.runner
        if pp_aux_relay_resident(runner.config):
            relay.reserve(
                runner.config.max_num_batched_tokens,
                runner.device,
                runner.config.torch_dtype,
            )

    @torch.inference_mode()
    def record(self) -> int:
        """Record the model's prefill token graphs (`_record_tr_graphs`) once
        per forward_vars ring slot: a recording reads the device buffers of
        the slot it was recorded on, and microbatches in flight stage into
        different slots. Every stage records the same buckets, so a prefill
        pads alike on each. Returns how many buckets were recorded."""
        runner = self.runner
        if runner.config.disagg_is_decode:
            return 0
        if not records_pp_prefill_token_graphs(runner.config):
            # The same config on every rank: no stage records.
            logger.info(
                "ATOM_PP_PREFILL_TOKEN_GRAPH: no run covers this architecture "
                "yet; prefills stay eager"
            )
            return 0
        # Every stage records, or none: a stage that pads a prefill to a bucket
        # sends the next one rows a stage without recordings would never pad
        # to (a KDA-only head before an MLA stage, say).
        if not group_agree(
            bool(runner.attn_metadata_builder.supports_token_graph),
            get_pp_group().cpu_group,
        ):
            logger.info(
                "ATOM_PP_PREFILL_TOKEN_GRAPH: an attention backend of this "
                "pipeline takes no prefill token graph; prefills stay eager"
            )
            return 0
        buckets = (
            envs.ATOM_TOKEN_GRAPH_SIZES
            if "ATOM_TOKEN_GRAPH_SIZES" in os.environ
            else SIZES
        )
        # The relay's captures write its resident rows, reserved before the
        # warmup (`reserve_relay`): a replay runs no hook, and writes where the
        # recording baked them.
        relay = getattr(runner, "pp_aux_relay", None)
        start = time.time()
        torch.cuda.synchronize()
        reserved = torch.cuda.memory_reserved()
        home = runner._fv_idx
        gc.collect()
        # No GC during capture: a finalizer's hipModuleUnload aborts it.
        gc.disable()
        try:
            with graph_capture():
                for slot in range(len(runner._fv_ring)):
                    runner._select_forward_vars(slot)
                    for name in ("kv_indptr", "sparse_kv_indptr"):
                        if name in runner.forward_vars:
                            runner.forward_vars[name].gpu.zero_()
                    self.recording_slot = slot
                    runner._record_tr_graphs(buckets)
        finally:
            gc.enable()
            self.recording_slot = None
            runner._select_forward_vars(home)
            if relay is not None:
                relay.discard()
        torch.cuda.synchronize()
        # The recordings ran the model for real: take back what they wrote
        # into the cache before the first request is admitted.
        runner.attn_metadata_builder.reset_cache_after_capture()
        reset_forward_context()
        release_eager_cache()
        sizes = TokenGraph.captured_sizes("prefill")
        logger.info(
            "PP prefill token graphs: buckets %s x %d ring slots in %.1f s, "
            "pool +%.2f GB",
            sizes,
            len(runner._fv_ring),
            time.time() - start,
            (torch.cuda.memory_reserved() - reserved) / (1 << 30),
        )
        return len(sizes)
