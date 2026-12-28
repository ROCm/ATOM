# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which Muse-Spark-Open DFlash2 draft blocks take the resident draft kernel.

``install_mono_draft`` replaces ``drafter.model`` with ``MonoDraftModel`` at
install (``muse_spark.mono.dispatch.install_mono_decode``, after its refusals); every
attribute the wrapper does not define passes through to the draft. The draft's
weights are packed for the kernel there (``weights.DraftPack``), before warmup's
memory profile. A block is routed when it is one request's block of ``T`` rows
over a bound pool; it runs as one launch of ``k_muse_draft``, between the stock
embedding and the stock candidate-selector head. The context rows
(``write_context_kv``) of a one-request decode step are staged and written by
the next launch (``MuseDraftRunner.stage``); a pass that will not run the kernel
writes them the stock way first (``_flush``) in ``build_block_metadata`` (or
``prepare_paged_block`` on the fallback path).
"""

from __future__ import annotations

import logging
import weakref
from collections import Counter

import torch
from torch import nn

from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.route import LazyRunner
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

WHAT = "Muse mono draft"
# Static shape tuple for the 5-tap stage check (avoids the per-tap
# ``tuple(t.shape)`` allocation on every decode step).
_DRAFT_CTX_SHAPE = (draft_abi.NCTX, draft_abi.HID)


def draft_refusal(draft, atom_config) -> str | None:
    """Why the loaded draft is not the block ``k_muse_draft`` computes (configuration only), else None."""
    if draft is None:
        return "no block draft"
    from atom.models.muse_spark.dflash2 import MuseSparkDFlash2

    if not isinstance(draft, MuseSparkDFlash2):
        return f"draft {type(draft).__name__}"
    tp = int(atom_config.tensor_parallel_size)
    if tp != draft_abi.NRANK:
        return f"TP{tp}"
    c = draft.config
    want = (
        ("hidden_size", c.hidden_size, draft_abi.HID),
        ("num_attention_heads", c.num_attention_heads, draft_abi.NQ * draft_abi.NRANK),
        ("num_key_value_heads", c.num_key_value_heads, draft_abi.NRANK),
        ("intermediate_size", c.intermediate_size, draft_abi.INTER * draft_abi.NRANK),
        ("num_hidden_layers", c.num_hidden_layers, draft_abi.NLAYER),
    )
    for key, got, value in want:
        if int(got) != value:
            return f"{key} {got}"
    if len(tuple(c.dspark_target_layer_ids)) != draft_abi.NTAP:
        return f"{len(tuple(c.dspark_target_layer_ids))} taps"
    if str(c.hidden_act) != "silu":
        return f"hidden_act {c.hidden_act}"
    if int(draft._block_width) != draft_abi.T:
        return f"block width {draft._block_width}"
    window = int(c.sliding_window or 0)
    if not 0 < window <= draft_abi.MAXWIN:
        return f"sliding window {window}"
    if draft.fc.weight.dtype != torch.bfloat16:
        return f"fc {draft.fc.weight.dtype}"
    return None


class MonoDraftModel(nn.Module):
    """The loaded DFlash2 draft, its one-request blocks run by ``k_muse_draft``.

    ``counts``: the blocks this wrapper ran (``routed:mono``, ``routed:original``,
    ``declined:<why>``) and the context writes (``context:staged``,
    ``context:stock``, ``context:flushed``); a replayed graph runs no Python."""

    # The context-KV write is staged here and folded into the unified decode
    # step graph; the stock proposer records no context graph of its own.
    supports_context_kv_graph = False

    def __init__(self, draft: nn.Module, pack, drafter=None) -> None:
        super().__init__()
        self.model = draft
        self._pack = pack
        self._drafter_reg = weakref.ref(drafter) if drafter is not None else None
        self._mono = LazyRunner(self._create, WHAT)
        # context rows staged that no pass is known to take yet
        self._pending = False
        # staged rows the next pass takes; an eager pass that does not run the
        # kernel writes them the stock way first
        self._armed = False
        # whether the device ctx_n word is currently 8 for the next launch
        self._ctx_n_armed = False
        # stage() defers ctx_n=8 to the consuming block pass, which arms it
        self._ctx_n_deferred_pending = False
        # the host views the last one-request fused build_block_metadata wrote
        self._block_meta_buffers: dict | None = None
        # the paths each block bucket (requests) was recorded with
        self._captured: dict[int, set[str]] = {}
        self.counts: Counter[str] = Counter()
        self._declines: set[str] = set()

    def _create(self):
        from atom.models.muse_spark.mono.draft.runner import MuseDraftRunner

        drafter = self._drafter_reg() if self._drafter_reg is not None else None
        return MuseDraftRunner(self.model, self._pack, drafter=drafter)

    def after_weight_update(self) -> None:
        """A sync wrote the draft's parameters: the kernel's packed copies are
        repacked in place (the launch's addresses stay)."""
        if self._pack is not None:
            with torch.inference_mode():
                self._pack.refresh(self.model)
                runner = self._runner()
                if runner is not None:
                    runner.refresh_embed(self.model)
            logger.info("%s: packed weights refreshed", WHAT)

    # -- routing

    def _runner(self):
        return self._mono.runner if self._mono.enabled else None

    def graph_runner(self):
        """The resident draft runner (``MuseDraftRunner``) when built, else None."""
        return self._runner()

    @property
    def block_meta_buffers(self) -> dict | None:
        """The host views the last one-request fused ``build_block_metadata``
        wrote, or None."""
        return self._block_meta_buffers

    def fused_block_metadata_ok(self) -> bool:
        """Whether the draft builds the block's metadata in one launch."""
        return self.model.fused_block_metadata_ok()

    def take_graph_step(self) -> bool:
        """Hand the staged context rows to a recorded step graph: validate the
        fixed direct pointers the graph bakes (``MuseDraftRunner.prepare_step_for_graph``)
        and mark the rows consumed by its launch. On any mismatch disarm the
        hand-off so the ordinary path stages the rows freshly."""
        runner = self._runner()
        ok = bool(
            runner is not None
            and self._pending
            and not self._armed
            and self._pass_takes_context(1)
            and runner.prepare_step_for_graph()
        )
        if not ok:
            self.abort_graph_step()
            return False
        self._pending = False
        self._armed = True
        self._ctx_n_armed = True
        self._ctx_n_deferred_pending = False
        return True

    def abort_graph_step(self) -> None:
        """Discard an unconsumed graph hand-off: disarm the runner's context
        word and clear the host staging flags."""
        runner = self._runner()
        if runner is not None:
            runner.disarm()
        self._pending = False
        self._armed = False
        self._ctx_n_armed = False
        self._ctx_n_deferred_pending = False

    def note_step_ran(self) -> None:
        """An eager launch consumed the staged rows (startup warmup): nothing
        is pending for the next pass."""
        self._pending = False
        self._armed = False
        self._ctx_n_armed = False
        self._ctx_n_deferred_pending = False

    def _kv_bound(self) -> bool:
        return all(layer.self_attn.kv.bound for layer in self.model.layers)

    def _route(self, input_ids, positions, num_draft) -> str | None:
        """None when this block is one request's ``T``-row block the kernel
        takes, else why not. Host metadata only."""
        if num_draft != draft_abi.T:
            return f"width {num_draft}"
        if input_ids.numel() != 1:
            return "not one request"
        fc = get_forward_context()
        if fc.context is not None and fc.context.is_dummy_run:
            return "dummy run"
        md = fc.attn_metadata
        if md is None or isinstance(md, dict):
            return "no attention metadata"
        slots, tables, lens = md.slot_mapping, md.block_tables, md.context_lens
        if slots is None or tables is None or lens is None:
            return "no block metadata"
        if (
            slots.dtype != torch.int64
            or slots.numel() < draft_abi.T
            or tables.dtype != torch.int32
            or lens.dtype != torch.int32
        ):
            return "block metadata dtypes"
        if tables.dim() != 2 or tables.stride(-1) != 1:
            return "block table layout"
        if positions.dtype != torch.int64 or positions.numel() != draft_abi.T:
            return "positions"
        if not self._kv_bound():
            return "no KV pool bound"
        return None

    def _ctx_n_deferred(self) -> bool:
        """Whether ``ctx_n = 8`` is armed by the launch that consumes the staged
        rows instead of an eager fill in ``stage``. Always true:
        ``MuseSparkDFlash2.fused_block_metadata_ok()`` is True, so every block
        pass takes ``build_block_metadata``, which writes ``ctx_n`` inside its
        own launch (``prepare_paged_block``, the non-fused fallback, arms it
        before its launch)."""
        return True

    def _declined(self, why: str) -> None:
        if why not in self._declines:
            self._declines.add(why)
            logger.info("%s declined a block: %s", WHAT, why)

    def _recorded_takes(self, requests: int) -> bool | None:
        """Whether the recorded pass of this bucket runs the kernel (None: no
        recording of it)."""
        paths = self._captured.get(requests)
        if not paths:
            return None
        return paths == {"mono"}

    def _pass_takes_context(self, requests: int) -> bool:
        """Whether the block pass about to run (``requests`` requests) is the
        kernel's: its recording's path where it was recorded, else the eager
        route's (which writes the rows itself where it declines)."""
        if requests != 1 or self._runner() is None or not self._kv_bound():
            return False
        recorded = self._recorded_takes(requests)
        return True if recorded is None else recorded

    def _flush(self) -> None:
        """The staged rows through the stock write, the launch disarmed."""
        runner = self._runner()
        if runner is not None:
            if self._pending or self._armed:
                taps, positions, slots = runner.staged()
                self.model.write_context_kv(taps, positions, slots)
                self.counts["context:flushed"] += 1
            runner.disarm()
        self._pending = self._armed = False
        self._ctx_n_armed = False
        self._ctx_n_deferred_pending = False

    # -- the drafter's calls

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None, **kw
    ):
        """One target forward's context rows: staged for the kernel or written the stock way."""
        # rows armed for a pass that has run since (a replay runs no Python)
        self._armed = False
        runner = self._runner()
        fc = get_forward_context()
        ctx = fc.context
        stage = (
            runner is not None
            and pcp_num_tokens is None
            and not kw
            and ctx is not None
            and not ctx.is_dummy_run
            and not ctx.is_prefill
            and ctx.running_bs == 1
            and slot_mapping is not None
            and positions.numel() == draft_abi.NCTX
            and slot_mapping.numel() == draft_abi.NCTX
            and len(taps) == draft_abi.NTAP
            and all(
                t.dtype == torch.bfloat16 and t.shape == _DRAFT_CTX_SHAPE for t in taps
            )
            and self._pass_takes_context(1)
        )
        if self._pending:
            self._flush()
        # no staged rows remain; the previous launch's kernel (if any) cleared ctx_n at exit
        self._ctx_n_armed = False
        self._ctx_n_deferred_pending = False
        if stage:
            deferred = self._ctx_n_deferred()
            if deferred:
                # the consuming block pass arms ctx_n = 8: build_block_metadata
                # in its launch, prepare_paged_block on the fallback path
                ok = runner.stage(taps, positions, slot_mapping, arm_ctx_n=False)
            else:
                ok = runner.stage(taps, positions, slot_mapping)
            if ok is False:
                # a recorded DraftGraph baked direct pointers that do not match: stock-write now
                runner.disarm()
                self._pending = self._armed = False
                self.counts["context:stock"] += 1
                return self.model.write_context_kv(taps, positions, slot_mapping)
            self._pending = True
            self._ctx_n_armed = not deferred
            self._ctx_n_deferred_pending = deferred
            self.counts["context:staged"] += 1
            return
        self.counts["context:stock"] += 1
        kwargs = dict(kw)
        if pcp_num_tokens is not None:
            kwargs["pcp_num_tokens"] = pcp_num_tokens
        return self.model.write_context_kv(taps, positions, slot_mapping, **kwargs)

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
    ):
        """The stock allocation cap, then the staged rows given to this pass or flushed."""
        out = self.model.prepare_paged_block(
            attn_metadata,
            block_tables,
            block_positions,
            slots,
            ctx_lens,
            allocated_pages,
            scheduled_bs,
            entry_tokens,
        )
        self._armed = False
        if self._pending:
            if self._pass_takes_context(int(block_positions.shape[0])):
                self._pending, self._armed = False, True
                # write_context_kv deferred ctx_n to this pass: arm the word before its launch
                runner = self._runner()
                if runner is not None and not self._ctx_n_armed:
                    runner.arm_ctx_n()
                    self._ctx_n_armed = True
                self._ctx_n_deferred_pending = False
            else:
                self._flush()
        return out

    def build_block_metadata(
        self,
        attn_metadata,
        block_tables,
        anchor_positions,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
        pad_ctx_len,
        stage,
    ) -> None:
        """The draft's fused block metadata, with the staged context rows given
        to this pass (``ctx_n`` armed in the same launch) or flushed.

        A one-request pass records the views it filled as
        ``block_meta_buffers`` for the step capture's metadata plan."""
        rows = int(block_positions.shape[0])
        if rows == 1:
            self._block_meta_buffers = {
                "anchor_positions": anchor_positions,
                "block_positions": block_positions,
                "slots": slots,
                "ctx_lens": ctx_lens,
                "ids_out": stage[3],
                "entry_tokens": int(entry_tokens),
                "pad_ctx_len": int(pad_ctx_len),
            }
        self._armed = False
        ctx_n_tensor = None
        if self._pending:
            if self._pass_takes_context(rows):
                self._pending, self._armed = False, True
                # write_context_kv deferred ctx_n to this pass: write it in the
                # metadata launch that consumes the staged rows
                runner = self._runner()
                if runner is not None and not self._ctx_n_armed:
                    ctx_n_tensor = runner.ctx_n_tensor()
                    self._ctx_n_armed = True
                self._ctx_n_deferred_pending = False
            else:
                self._flush()
        self.model.build_block_metadata(
            attn_metadata,
            block_tables,
            anchor_positions,
            block_positions,
            slots,
            ctx_lens,
            allocated_pages,
            scheduled_bs,
            entry_tokens,
            pad_ctx_len,
            stage,
            ctx_n_tensor=ctx_n_tensor,
        )

    def block_backbone(self, input_ids, positions, num_draft):
        capturing = torch.cuda.is_current_stream_capturing()
        why = self._route(input_ids, positions, num_draft)
        served = False
        if why is None:
            # collective: the runner is built on every rank on the same block
            served = self._mono.ready(draft_abi.T)
            self.counts["routed:mono" if served else "routed:original"] += 1
        else:
            self.counts[f"declined:{why}"] += 1
            self._declined(why)
        requests = int(input_ids.numel())
        if capturing:
            paths = self._captured.setdefault(requests, set())
            path = "mono" if served else "original"
            if path not in paths:
                logger.info(
                    "%s graph requests=%d path=%s%s",
                    WHAT,
                    requests,
                    path,
                    "" if why is None else f" ({why})",
                )
            paths.add(path)
        if served:
            runner = self._mono.runner
            if not capturing:
                runner.check_pools()
                self._armed = self._pending = False
                self._ctx_n_armed = False
                self._ctx_n_deferred_pending = False
            md = get_forward_context().attn_metadata
            if (
                runner.fused_embed
                and isinstance(input_ids, torch.Tensor)
                and input_ids.dtype == torch.int32
                and input_ids.is_contiguous()
                and input_ids.numel() == 1
            ):
                # direct embedding path: no embed_block / masked_embedding / all-reduce; the kernel reads both rows
                return runner.backbone(
                    input_ids,
                    positions,
                    md.slot_mapping,
                    md.context_lens,
                    md.block_tables,
                )
            emb = self.model.embed_block(input_ids, num_draft)
            return runner.backbone(
                emb, positions, md.slot_mapping, md.context_lens, md.block_tables
            )
        if not capturing and (
            self._armed
            or self._pending
            or self._ctx_n_armed
            or self._ctx_n_deferred_pending
        ):
            self._flush()
        return self.model.block_backbone(input_ids, positions, num_draft)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "model":  # not yet set: never recurse into it
                raise
            return getattr(self.model, name)


def install_mono_draft(drafter, atom_config) -> bool:
    """Wrap ``drafter.model`` (``MonoDraftModel``) when the loaded draft is the
    block the kernel computes; its weights packed here, before the memory
    profile. False (nothing changed) otherwise; a deployment with no block draft
    says nothing (its install line stays the decode wrapper's), a block draft
    refused says why."""
    draft = drafter.model if drafter is not None else None
    if isinstance(draft, MonoDraftModel):
        return True
    why = draft_refusal(draft, atom_config)
    if why is not None:
        if why != "no block draft":
            logger.info("%s off: %s", WHAT, why)
        return False
    pack = None
    from aiter.dist.parallel_state import get_tensor_model_parallel_rank

    from atom.models.muse_spark.mono.draft.weights import DraftPack

    try:
        with torch.inference_mode():
            pack = DraftPack(draft, get_tensor_model_parallel_rank())
    except (MonoUnsupported, OSError, RuntimeError, ValueError) as error:
        # this rank's runner refuses at its bind (agreed): mono draft off on all
        logger.warning(
            "%s: weights not packed (%s: %s); the runner will refuse",
            WHAT,
            type(error).__name__,
            error,
        )
    drafter.model = MonoDraftModel(draft, pack, drafter=drafter)
    logger.info(
        "%s wrapper installed (TP%d%s)",
        WHAT,
        draft_abi.NRANK,
        "" if pack is None else f", {pack.nbytes / 2**30:.2f} GiB packed a rank",
    )
    return True
