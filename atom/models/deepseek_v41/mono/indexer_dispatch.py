# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Native-layer indexer routing; importable without AITER or FlyDSL."""

from torch import nn

from atom.models.deepseek_v41.mono.decode_step import step_supported
from atom.mono.dsa_indexer.paged.build import DP_MAX_ROWS, MAX_ROWS
from atom.mono.dsa_indexer.paged.plan import WALK_ROWS
from atom.mono.plan.execution import BLOCKS
from atom.mono.runtime.route import LazyRunner
from atom.utils.forward_context import get_forward_context


class NativeDecodeModel(nn.Module):
    """Keep every layer native while exposing indexer ownership."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def uses_layer_mono(self, input_ids, inputs_embeds=None):
        return False

    def forward(self, input_ids, positions, inputs_embeds=None):
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def pieces_fit(rows):
    """A step past BLOCKS rows only where its FULL walk pieces (a request's
    rows, WALK_ROWS a piece) number fewer than BLOCKS: each needs a task of
    its own (``metadata._walk_tasks``)."""
    if rows < BLOCKS:
        return True
    ctx = get_forward_context()
    md, run = ctx.attn_metadata, getattr(ctx, "context", None)
    requests = getattr(run, "running_bs", None) if run is not None else None
    max_q = getattr(getattr(md, "step", None), "max_q_len", None)
    if not requests or not max_q:
        return False
    return min(rows, requests * -(-max_q // WALK_ROWS)) < BLOCKS


def graph_widths(config) -> list[int]:
    """The row counts of the decode graphs: each captured batch size times a
    request's rows (its draft tokens and one); a capture list given in rows
    (a whole number of requests) is taken as is too."""
    compilation = getattr(config, "compilation_config", None)
    sizes = getattr(compilation, "cudagraph_capture_sizes", None) or []
    spec = getattr(config, "speculative_config", None)
    per = 1 + (getattr(spec, "num_speculative_tokens", None) or 0)
    return sorted(
        {int(s) * per for s in sizes} | {int(s) for s in sizes if s % per == 0}
    )


def _start_preloader(raw, config, workspace, widths):
    """The indexer's kernels for ``widths``, built and loaded in the
    background from now on (``indexer_aot``); None where that is off or the
    indexer would not take them (its creation then builds them)."""
    import logging

    if workspace is None or config.index_cache_dtype != "fp4" or not widths:
        return None
    try:
        from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
        from atom.models.deepseek_v41.mono import indexer_aot
        from atom.models.deepseek_v41.mono.indexer import PAD_RATIOS

        if not indexer_aot.enabled():
            return None
        plan = indexer_aot.key_plan(
            raw,
            config.max_model_len,
            config.index_cache_layout == FP4_MFMA,
            1 if config.enable_dp_attention else config.tensor_parallel_size,
            workspace,
            PAD_RATIOS,
        )
        return indexer_aot.Preloader(plan, widths).start()
    except Exception:  # its creation builds them instead
        logging.getLogger("atom").exception("V4.1 Mono indexer: no background build")
        return None


class MonoIndexerModel(nn.Module):
    """Activate the native layer hook for one supported decode forward."""

    def __init__(self, wrapped, raw, config, *, workspace=None):
        super().__init__()
        self.model = wrapped

        # the mono layers' widths run their own indexer: the outer hook never
        # takes one (``uses_layer_mono``), so they need no standalone build
        layer_width = getattr(wrapped, "layer_width", None)
        # under DP attention a rank's indexer serves up to DP_MAX_ROWS rows
        widest = DP_MAX_ROWS if config.enable_dp_attention else MAX_ROWS
        precompile = [
            w
            for w in graph_widths(config)
            if w <= widest and (layer_width is None or not layer_width(w))
        ]

        preloader = _start_preloader(raw, config, workspace, precompile)

        def create():
            from aiter.dist.parallel_state import get_tp_group

            from atom.models.deepseek_v41.mono.indexer import MonoIndexer

            dp = config.enable_dp_attention
            return MonoIndexer(
                raw,
                config.max_model_len,
                config.index_cache_dtype == "fp4",
                config.index_cache_layout,
                # the creation's agreement and the precompile's shared
                # compiles over the TP group (every rank creates it at one
                # step); under DP attention none: the ranks reach their first
                # indexer step apart (a peer may be in the MoE's EP
                # collectives) and a rank's indexer is its own (world 1)
                None if dp else get_tp_group().cpu_group,
                replicated=not dp,
                workspace=workspace,
                precompile=precompile,
                preloader=preloader,
            )

        self._mono = LazyRunner(create, "V4.1 Mono indexer")
        for block in raw.layers:
            if block.attn.indexer is not None:
                block.attn.indexer._mono = self._mono

    def forward(self, input_ids, positions, inputs_embeds=None):
        # The layer runner owns its standalone launch and buffers. Preparing
        # the native hook here would allocate and clear an unused second set.
        if self.model.uses_layer_mono(input_ids, inputs_embeds):
            return self.model(input_ids, positions)
        active = (
            step_supported(input_ids, inputs_embeds, max_rows=MAX_ROWS)
            and pieces_fit(input_ids.numel())
            and self._mono.ready(input_ids.numel())
        )
        if active:
            md = get_forward_context().attn_metadata
            self._mono.runner.begin_step(input_ids.numel(), md.cache, md.step)
            self._mono.runner.engram_staged = md.engram_embeddings
            self._mono.runner.active = True
        try:
            if inputs_embeds is None:
                return self.model(input_ids, positions)
            return self.model(input_ids, positions, inputs_embeds=inputs_embeds)
        finally:
            if active:
                self._mono.runner.active = False
                self._mono.runner.engram_staged = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)
