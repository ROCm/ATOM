# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 standalone indexer's routing (``indexer.Gfx1250MonoIndexer``); importable without aiter or FlyDSL.

Installed by ``mono.dispatch.install_mono_decode`` on a gfx1250 device whose deployment keeps the FP4 index plane in
the OPUS natural layout and that the single-launch step does not serve (DEP4/8/16, the FP4 index TP4 recipes, or
``ATOM_MONO_ENABLE=0`` with ``ATOM_DSV41_GFX1250_INDEXER=1``). Each rank's indexer is its own (world 1): under TP the
ranks run the same rows, under DP attention their own, so no step needs another rank."""

import logging
import os

import torch
from torch import nn

from atom.mono.runtime.route import LazyRunner
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

MAX_ROWS = 384  # 64 requests with five drafts plus the decode token


def enabled() -> bool:
    """``ATOM_DSV41_GFX1250_INDEXER`` ("auto": with ``ATOM_MONO_ENABLE``) on a gfx1250 device."""
    mode = str(envs.ATOM_DSV41_GFX1250_INDEXER).strip().lower()
    if mode in ("0", "off", "false") or not torch.cuda.is_available():
        return False
    if mode == "auto" and not envs.ATOM_MONO_ENABLE:
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":")[0] == "gfx1250"


def refusal(atom_config) -> str | None:
    """Why this deployment's native layers cannot use the gfx1250 indexer, or None."""
    from atom.model_ops.indexer.layout import NATURAL
    from atom.mono.runtime.deployment import (
        _takes_weight_updates,
        first_refusal,
        resident_grid_refusals,
    )

    if getattr(atom_config, "index_cache_dtype", None) != "fp4":
        return (
            f"index cache {getattr(atom_config, 'index_cache_dtype', None)} (FP4 only)"
        )
    if getattr(atom_config, "index_cache_layout", None) != NATURAL:
        return f"index layout {getattr(atom_config, 'index_cache_layout', None)} (OPUS natural only)"
    if getattr(atom_config, "pipeline_parallel_size", 1) > 1:
        return "pipeline parallel"
    if getattr(atom_config, "decode_context_parallel_size", 1) != 1:
        return "sharded decode context"
    if int(getattr(atom_config, "max_model_len", 0) or 0) > 1048576:
        return "index selection tree exceeds 1M keys"
    # With the whole-step switch off, a weight-cache session can reload
    # parameters in place. It cannot refresh our unshuffled projection.
    if getattr(atom_config, "weight_cache_session", None) is not None:
        return "reloadable weight cache"
    if _takes_weight_updates(atom_config):
        return "live weight updates"
    return first_refusal(resident_grid_refusals(atom_config))


class Gfx1250IndexerModel(nn.Module):
    """``wrapped``'s forward with the gfx1250 indexer serving its decode steps' selecting layers
    (``BatchStep.indexer``, read by ``Attention._select``) where it takes the step."""

    def __init__(self, wrapped, raw, atom_config):
        super().__init__()
        from atom.models.deepseek_v41.mono.indexer_dispatch import graph_widths

        self.model = wrapped
        hybrid = os.environ.get("ATOM_GFX1250_IX_HYBRID") == "1"
        tiled = os.environ.get("ATOM_GFX1250_IX_TILED") == "1"
        self.max_rows = MAX_ROWS if hybrid or tiled else 64
        precompile = [w for w in graph_widths(atom_config) if 0 < w <= self.max_rows]
        max_len = int(atom_config.max_model_len)

        def create():
            if hybrid:
                from .hybrid import HybridIndexer

                return HybridIndexer(MAX_ROWS)

            from atom.models.deepseek_v41.mono.gfx1250.indexer import Gfx1250MonoIndexer

            return Gfx1250MonoIndexer(
                raw, max_len, self.max_rows, precompile=precompile, preproject=tiled
            )

        self._ix = LazyRunner(create, "V4.1 gfx1250 indexer")

    def _native(self, input_ids, positions, inputs_embeds):
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def forward(self, input_ids, positions, inputs_embeds=None):
        from atom.models.deepseek_v41.mono.decode_step import step_supported

        rows = input_ids.numel()
        if not (
            step_supported(rows, self.max_rows, embeds=inputs_embeds is not None)
            and self._ix.ready(rows)
        ):
            return self._native(input_ids, positions, inputs_embeds)
        md = get_forward_context().attn_metadata
        indexer = self._ix.runner
        indexer.begin_step(
            rows, md.cache, md.step, getattr(md, "engram_embeddings", None)
        )
        md.step.indexer = indexer
        try:
            return self._native(input_ids, positions, inputs_embeds)
        finally:
            md.step.indexer = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def install_indexer(model: nn.Module, atom_config) -> nn.Module:
    why = refusal(atom_config)
    if why is not None:
        logger.info("V4.1 gfx1250 indexer off: %s", why)
        return model
    wrapped = Gfx1250IndexerModel(model, model, atom_config)
    logger.info(
        "V4.1 gfx1250 indexer installed (decode steps up to %d rows)", wrapped.max_rows
    )
    return wrapped
