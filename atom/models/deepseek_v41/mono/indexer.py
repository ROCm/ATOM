# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""V4.1 decode indexer, independent of the layer's attention and FFN path.

It serves the decode steps the mono layers do not take, on the native
layers: the MXFP8 projection, tail RoPE, query quantization, scoring and the
paged selections in one launch. Prefill and unsupported decode widths
continue through Indexer.project/score.
"""

import logging
import os
import time
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.distributed.group_agreement import group_max
from atom.model_ops.deepseek_v41.candidate_table import bind_candidates
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN, Q_RANK

# registers `IndexerBuild`'s builder (`kernel.build_indexer`)
from atom.mono.dsa_indexer.paged import (
    build,
    kernel,  # noqa: F401
)
from atom.mono.dsa_indexer.paged import plan as ip
from atom.mono.dsa_indexer.paged import tp_plan as tp
from atom.mono.dsa_indexer.paged.metadata import KMETA, write_step_meta
from atom.mono.plan.execution import BLOCKS
from atom.mono.runtime.code_objects import COMPILED_CODE
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.mailboxes import StepMailboxes
from atom.mono.runtime.step_begin import FENCE_BYTES
from atom.mono.runtime.step_kernels import StepKernels

logger = logging.getLogger("atom")

# the visible bounds a padded step carries (one a selecting ratio)
PAD_RATIOS = 3
# A rank-local indexer's (DP attention: world 1) widths from which its FULL and
# REINDEX layers take the native indexer and only the producer runs here:
# agentic mixed contexts (8K..300K a request), per-layer-type indexer time vs
# native at 288 / 384 rows, DEP8: FULL +7.4 / +6.4%, REINDEX +17 / +27%,
# producer -8.1 / -8.8%. ``ATOM_V41_INDEXER_NATIVE_WIDE`` (rows; 0: never)
# overrides it.
NATIVE_WIDE_ROWS = 288


@triton.jit
def _pad_rows_kernel(
    batch, pos, v0, v1, v2, pbatch, ppos, pvis, live, n, vstride,
    NV: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """A step's ``live`` rows of token map, positions and visible bounds, then
    pads to ``n``: batch id -1 (what a graph's padding carries), position 0,
    bound 0 (nothing scored)."""
    i = tl.arange(0, BLOCK)
    m = i < n
    keep = i < live
    tl.store(pbatch + i, tl.load(batch + i, mask=keep, other=-1), mask=m)
    tl.store(ppos + i, tl.load(pos + i, mask=keep, other=0), mask=m)
    if NV > 0:
        tl.store(pvis + i, tl.load(v0 + i, mask=keep, other=0), mask=m)
    if NV > 1:
        tl.store(pvis + vstride + i, tl.load(v1 + i, mask=keep, other=0), mask=m)
    if NV > 2:
        tl.store(pvis + 2 * vstride + i, tl.load(v2 + i, mask=keep, other=0), mask=m)


class MonoIndexer:
    max_rows = build.MAX_ROWS

    def __init__(
        self,
        model,
        max_model_len,
        fp4,
        layout,
        group=None,
        *,
        replicated=True,
        workspace,
        precompile=(),
        preloader=None,
    ):
        if not fp4:
            raise MonoUnsupported("standalone V4.1 indexer requires FP4")
        self._replicated = replicated
        # coarse build widths (``build.width_bucket``); 0 builds every width
        self.bucketed = os.environ.get("ATOM_V41_INDEXER_BUCKETS", "1") != "0"
        # rank-local widths whose FULL / REINDEX layers run natively (``run``)
        self.native_wide = int(
            os.environ.get("ATOM_V41_INDEXER_NATIVE_WIDE", NATIVE_WIDE_ROWS)
        )
        self.workspace = workspace
        self.model, self.fp4 = model, fp4
        self.layout = layout
        self.bound_max = ip.cdiv(max_model_len, ip.CHUNK) * ip.CHUNK
        self.world = (
            torch.distributed.get_world_size(group)
            if fp4
            and replicated
            and group is not None
            and torch.distributed.is_initialized()
            else 1
        )
        self.rank = torch.distributed.get_rank(group) if self.world > 1 else 0
        self.peer_plain = (
            tp.layout_bytes(tp.peer_layout(self.max_rows, self.world)) + FENCE_BYTES
            if self.world > 1
            else 0
        )
        self.local_scratch = None
        self.full_scratch = None
        bind_agreed(self._bind, group)
        if self.world > 1:
            self.peers, self._finalizer = owned_peer_buffer(
                self,
                self.peer_plain - FENCE_BYTES,
                group,
                self.rank,
                self.world,
                self.scratch.device,
                tp.layout_bytes(tp.plain_layout(self.max_rows)),
            )
            self.mailboxes = StepMailboxes(self.peers)
        # a step's builds (``StepKernels``, ``kernel.build_indexer`` a key): a
        # width, or the precompile's widths at once. Replicated, the TP ranks
        # build them together (every rank creates the indexer at one step);
        # under DP attention a rank's indexer is its own: no collective
        self.builds = StepKernels(
            self._step_keys,
            group if replicated else None,
            "V4.1 Mono indexer",
            COMPILED_CODE,
        )
        # the kernels built and loaded in the background since the install
        # (``indexer_aot.Preloader``), taken where it holds a step's; None:
        # every step built here
        self.preloader = preloader
        self._group = group if replicated else None
        # every held width's launchers, by build key
        self._launchers = {}
        self._held = set()
        self.active = False
        self.engram_staged = None
        self._frozen = False
        self._precompile(precompile)

    def _precompile(self, widths) -> None:
        """Every width a step may take (the decode graphs' row counts) built,
        compiled and loaded now, before serving: a width's first build at a
        serving step stalls every rank for its JIT -- under DP attention the
        others spinning in the MoE's EP kernels -- and, with a group, is a
        collective a rank at another width never joins. Past here a width not
        built runs the native indexer instead (``prepare``)."""
        widths = sorted({self.width(w) for w in widths if 0 < w <= self.max_rows})
        if not widths:
            return
        start = time.monotonic()
        # every width's kernels as one step: the ranks compile their shares
        # of all of them side by side (``StepKernels._share``), then each
        # loads the rest from FlyDSL's disk cache; where that is refused, width
        # by width (a width that does not build keeps the others)
        if self._hold(tuple(widths)):
            ready = widths
        else:
            ready = [w for w in widths if self._hold(w)]
        self._frozen = True
        logger.info(
            "V4.1 Mono indexer: %d of %d widths precompiled in %.0f s (%s)",
            len(ready),
            len(widths),
            time.monotonic() - start,
            ",".join(map(str, ready)),
        )

    def _join_staging(self):
        # The native backbone starts this fork after the outer wrapper's
        # begin_step. Join it immediately before the first all-CU launch.
        if self.engram_staged is not None:
            if getattr(self.engram_staged, "stage", None) is not None:
                self.engram_staged.join()
            self.engram_staged = None

    def _bind(self):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if "gfx950" not in props.gcnArchName or props.multi_processor_count != BLOCKS:
            raise MonoUnsupported("V4.1 indexer requires 256 gfx950 CUs")
        self.weights = {}
        for block in self.model.layers:
            indexer = block.attn.indexer
            if indexer is None:
                continue
            if (
                indexer.heads,
                indexer.head_dim,
                indexer.topk,
                indexer.block_size,
                indexer.topk_blocks,
            ) != (ip.HEADS, ip.DIM, ip.TOPK, ip.BLOCK_ROWS, ip.TOPK_BLOCKS):
                raise MonoUnsupported("V4.1 indexer geometry")
            expected = (
                (indexer.wq_b.weight, (4096, 1280), torch.float8_e4m3fn),
                (indexer.wq_b.weight_scale, (128, 40), torch.float8_e8m0fnu),
                (indexer.weights_proj.weight, (32, 5120), torch.bfloat16),
            )
            if not getattr(indexer.wq_b.weight, "is_shuffled", False):
                raise MonoUnsupported(
                    "V4.1 indexer requires (16,16) shuffled MXFP8 weights"
                )
            for value, shape, dtype in expected:
                if (
                    value.shape != shape
                    or value.dtype != dtype
                    or not value.is_contiguous()
                ):
                    raise MonoUnsupported(
                        f"V4.1 index weight {value.shape}, {value.dtype}"
                    )
            self.weights[indexer.spec.layer_id] = tuple(v for v, _, _ in expected)
        if not self.weights:
            raise MonoUnsupported("no V4.1 indexers")
        for rope in (self.model.global_rope, self.model.window_rope):
            if any(
                t.dtype != torch.bfloat16 or t.shape[-1] != 32 or not t.is_contiguous()
                for t in (rope.cos_cache, rope.sin_cache)
            ):
                raise MonoUnsupported("V4.1 indexer RoPE table")
        if self.layout not in ("mfma", "preshuffle"):
            raise MonoUnsupported(f"V4.1 index layout {self.layout}")
        dev = torch.device("cuda", torch.cuda.current_device())
        if any(t.device != dev for values in self.weights.values() for t in values):
            raise MonoUnsupported("V4.1 index weights must be on this rank's GPU")
        if any(
            t.device != dev
            for rope in (self.model.global_rope, self.model.window_rope)
            for t in (rope.cos_cache, rope.sin_cache)
        ):
            raise MonoUnsupported("V4.1 indexer RoPE must be on this rank's GPU")
        s = self.max_rows
        workspace = self.workspace
        self.scratch, self.local_scratch, self.full_scratch = (
            workspace.scratch,
            workspace.local_scratch,
            workspace.full_scratch,
        )
        self.full_ratio = min(
            (
                block.attn.indexer.spec.ratio
                for block in self.model.layers
                if block.attn.indexer is not None
                and block.attn.indexer.spec.candidate_source is None
                and not block.attn.indexer.spec.produces_candidates
            ),
            default=None,
        )
        # All paths share the uncached producer/consumer projection rows.
        self.iq, self.iqs, self.iw = workspace.iq, workspace.iqs, workspace.iw
        self.ilog, self.ibmax, self.selected = (
            workspace.ilog,
            workspace.ibmax,
            workspace.selected,
        )
        self.irow = torch.empty(s, ip.TOPK, device=dev, dtype=torch.int32)
        self.candidates = torch.empty(s, ip.TOPK_BLOCKS, device=dev, dtype=torch.int32)
        self.ring_rel = torch.empty(s, device=dev, dtype=torch.int32)
        self.kmeta = torch.empty(s, KMETA, device=dev, dtype=torch.int32)
        self.ix_meta = torch.empty(s, 4, device=dev, dtype=torch.int32)
        # a padded step's per-row metadata (``begin_step``)
        self.pad_ratios = sorted(
            {
                b.attn.indexer.spec.ratio
                for b in self.model.layers
                if b.attn.indexer is not None
            }
        )
        if len(self.pad_ratios) > PAD_RATIOS:
            self.bucketed = False
        self.pbatch = torch.full((s,), -1, device=dev, dtype=torch.int32)
        self.ppos = torch.zeros(s, device=dev, dtype=torch.int64)
        self.pvis = torch.zeros(
            max(len(self.pad_ratios), 1), s, device=dev, dtype=torch.int32
        )
        self.walk_plans = {
            # (rows BLOCKS .. 3 BLOCKS: the rank-local FULL binary's plan)
            r: torch.zeros(3 * BLOCKS, 4, device=dev, dtype=torch.int32)
            for r in sorted(
                {
                    b.attn.spec.ratio
                    for b in self.model.layers
                    if b.attn.indexer is not None
                    and b.attn.spec.candidate_source is None
                }
            )
        }

    def width(self, rows):
        """The build width a ``rows``-row step runs at."""
        return build.width_bucket(rows) if self.bucketed else rows

    def _key(self, rows):
        world = tp.kernel_world(self.world, rows, self.bound_max)
        return build.IndexerBuild(
            rows,
            self.bound_max,
            self.fp4,
            self.layout == FP4_MFMA,
            world=world,
            peer_plain=self.peer_plain if world > 1 else 0,
            hidden_size=HIDDEN,
            query_rank=Q_RANK,
        )

    def _full_key(self, rows):
        return build.full_build(self._key(rows), self.full_ratio)

    def _width_keys(self, rows):
        """A width's builds: the producer and selecting one, the local REINDEX
        and the FULL one where the workspace holds their scratch."""
        if not 0 < rows <= self.max_rows:
            raise MonoUnsupported(f"V4.1 indexer: {rows} rows")
        key = self._key(rows)
        keys = [key]
        if self.local_scratch is not None:
            keys.append(build.reindex_build(key))
        if self.full_scratch is not None:
            keys.append(self._full_key(rows))
        return keys

    def _step_keys(self, step):
        """``StepKernels``' keys of a step: a width's, or every width's of a
        tuple of them (the precompile's)."""
        widths = step if isinstance(step, tuple) else (step,)
        return [key for rows in widths for key in self._width_keys(rows)]

    def _hold(self, step) -> bool:
        """Whether every rank holds ``step``'s kernels (``_step_keys``), each
        then kept by its key."""
        held = self._preloaded(step)
        if held is not None:
            return held
        if not self.builds.prepare(step):
            return False
        self._launchers.update(self.builds[step])
        self._held.update(step if isinstance(step, tuple) else (step,))
        return True

    def _preloaded(self, step):
        """``step``'s kernels from the preloader: True where every rank holds
        them past the gate, False where a gate refused one, None where a rank
        does not hold one (``StepKernels`` then builds the step on every
        rank). Replicated, the ranks agree (they create the indexer at one
        step); under DP attention a rank's own verdict."""
        if self.preloader is None:
            return None
        try:
            got = self.preloader.launchers(self._step_keys(step))
        except MonoUnsupported:
            got = None
        # held 0, not held 1, refused 2: the worst any rank took wins
        mine = 0 if got else 2 if got is False else 1
        agreed = group_max(mine, self._group)
        if agreed == 1:
            logger.warning(
                "V4.1 Mono indexer: step %s not preloaded on every rank; built here",
                step,
            )
            return None
        if agreed == 2:
            return False
        self._launchers.update(got)
        self._held.update(step if isinstance(step, tuple) else (step,))
        logger.info(
            "V4.1 Mono indexer: step %s kernels preloaded: %s",
            step,
            ", ".join(self.preloader.names(got)),
        )
        return True

    def prepare(self, rows):
        rows = self.width(rows) if 0 < rows <= self.max_rows else rows
        if self._frozen:
            # no build past the precompile (``_precompile``)
            return rows in self._held
        return 0 < rows <= self.max_rows and self._hold(rows)

    def _native_layer(self, spec) -> bool:
        """Whether this step's ``spec`` layer takes the native indexer: a
        rank-local indexer's FULL and REINDEX layers from ``native_wide`` rows
        (the producer's candidates, published as the native ones are, feed a
        native REINDEX alike)."""
        return (
            self.world == 1
            and 0 < self.native_wide <= self.span
            and not spec.produces_candidates
        )

    def _launch_context(self, spec, rows):
        key = self._key(rows)
        if self.local_scratch is not None and spec.candidate_source is not None:
            return self._launchers[build.reindex_build(key)], self.local_scratch
        if (
            self.full_scratch is not None
            and spec.candidate_source is None
            and not spec.produces_candidates
        ):
            return self._launchers[self._full_key(rows)], self.full_scratch
        return self._launchers[key], self.scratch

    def begin_step(self, rows, cache, step):
        self.rows = live = rows
        self.span = rows = self.width(live)
        self.padded = rows > live
        self.bound_candidates = {}
        meta_step = step
        if self.padded:
            vis = [step.visible[r] for r in self.pad_ratios]
            vis += [self.pvis] * (PAD_RATIOS - len(vis))
            _pad_rows_kernel[(1,)](
                step.batch_ids, step.positions, *vis[:PAD_RATIOS],
                self.pbatch, self.ppos, self.pvis, live, rows, self.pvis.stride(0),
                NV=len(self.pad_ratios), BLOCK=triton.next_power_of_2(rows),
            )  # fmt: skip
            meta_step = SimpleNamespace(
                batch_ids=self.pbatch[:rows],
                slots=step.slots,
                positions=self.ppos[:rows],
                block_tables=step.block_tables,
            )
        key = self._key(rows)
        world = key.world
        layout = build.scratch_layout(key)
        resets = tuple(
            self.scratch[off : off + n].view(torch.int32)
            for name, (off, n) in layout.items()
            if name in ("qdone", "qready", "isf", "irdy", "ix_fenced")
            or "ready" in name
            or (not self.fp4 and name in ("iq", "iw"))
        )
        if self.local_scratch is not None:
            local_layout = build.scratch_layout(build.reindex_build(self._key(rows)))
            resets += tuple(
                self.local_scratch[off : off + n].view(torch.int32)
                for name, (off, n) in local_layout.items()
                if name in ("qdone", "qready", "isf", "irdy") or "ready" in name
            )
        if self.full_scratch is not None:
            full_layout = build.scratch_layout(self._full_key(rows))
            resets += tuple(
                self.full_scratch[off : off + n].view(torch.int32)
                for name, (off, n) in full_layout.items()
                if name in ("qdone", "qready", "isf", "irdy", "ix_fenced")
                or "ready" in name
            )
        write_step_meta(
            meta_step,
            cache.geometry,
            cache.geometry.window(0, cache.num_pages),
            self.ring_rel[:rows],
            self.kmeta[:rows],
            self.walk_plans,
            (0, rows),
            resets,
            parallel_plans=True,
            ix_meta=self.ix_meta[:rows] if world > 1 else None,
            tp_world=world,
            tp_rank=self.rank if world > 1 else 0,
            peer_reset=(
                self.peers.bytes[: tp.layout_bytes(tp.peer_layout(rows, world))].view(
                    torch.int32
                )
                if world > 1
                else None
            ),
            split_reset_buffers=tuple(
                self.scratch[off : off + n].view(torch.int32)
                for name, (off, n) in layout.items()
                if name == "ix_rowhist"
            ),
            peer_nonsplit_bytes=(
                tp.peer_layout(rows, world)["ix_hist"][0] if world > 1 else None
            ),
        )

    def run(self, indexer, hidden, qr, qr_scale, cache, step, rope):
        """Return False before any launch if this layer's inputs do not fit."""
        if not self.active:
            return False
        rows, spec, geometry = self.rows, indexer.spec, cache.geometry
        if not (
            hidden.shape == (1, rows, 5120)
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and qr.shape == (1, rows, 1280)
            and qr.dtype == torch.float8_e4m3fn
            and qr.is_contiguous()
            and qr_scale.shape == (1, rows, 40)
            and qr_scale.dtype == torch.float8_e8m0fnu
            and qr_scale.is_contiguous()
            and step.batch_ids.dtype == torch.int32
            and step.batch_ids.is_contiguous()
            and step.positions.dtype == torch.int64
            and step.positions.is_contiguous()
            and not cache.packed
        ):
            return False
        units = cache.index_units[spec.kv_owner]
        if geometry.index_fp4 != self.fp4 or (self.fp4 and units.layout != self.layout):
            return False
        reindex = spec.candidate_source is not None
        if self._native_layer(spec):
            return False
        # the build's width: a padded step's rows past ``live`` are pads
        live, rows = rows, self.span
        launcher, scratch = self._launch_context(spec, rows)
        world = self._key(rows).world
        shift = 0
        positions = cache.rope_positions(step)
        batch_ids = step.batch_ids
        if self.padded:
            if positions is not step.positions:
                return False
            positions, batch_ids = self.ppos[:rows], self.pbatch[:rows]
            visible = self.pvis[self.pad_ratios.index(spec.ratio)][:rows]
        else:
            visible = step.visible[spec.ratio]
        if reindex:
            candidates = step.candidates[spec.candidate_source]
            if self.padded:
                # the producer's padded rows are this runner's own
                if candidates.data_ptr() != self.candidates.data_ptr():
                    return False
                candidates = self.candidates[:rows]
                bound_candidates = self.bound_candidates.get(spec.candidate_source)
                if bound_candidates is None:
                    bound_candidates = self.bound_candidates[spec.candidate_source] = (
                        bind_candidates(
                            candidates,
                            step.block_tables,
                            batch_ids,
                            geometry.index_blocks_per_page(spec.ratio),
                            visible,
                            rows_per_block=geometry.index_block_rows,
                        )
                    )
            else:
                bound_candidates = cache.candidate_blocks(
                    step, spec.candidate_source, spec.ratio
                )
            table, bound = bound_candidates.table, bound_candidates.context
        else:
            per_page = geometry.index_blocks_per_page(spec.ratio)
            if per_page & (per_page - 1):
                return False
            shift = per_page.bit_length() - 1
            table, bound = step.block_tables, visible
            candidates = self.candidates[:rows]
        inputs = (
            hidden,
            qr,
            qr_scale,
            table,
            bound,
            batch_ids,
            positions,
            units.values,
            units.scales,
            rope.cos_cache,
            rope.sin_cache,
        )
        if (
            any(t.device != self.iq.device for t in inputs)
            or table.ndim != 2
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or table.shape[1] == 0
            or bound.shape != (rows,)
            or bound.dtype != torch.int32
            or not bound.is_contiguous()
            or batch_ids.shape != (rows,)
            or positions.shape != (rows,)
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
            or not units.values.is_contiguous()
            or not units.scales.is_contiguous()
        ):
            return False
        p = torch.Tensor.data_ptr
        iq_w, iq_ws, iw_w = self.weights[spec.layer_id]
        selected = self.selected[spec.layer_id][:rows]
        args = build.ABI.pack(
            {
                "hidden": p(hidden),
                "qr": p(qr),
                "qr_scale": p(qr_scale),
                "iq_w": p(iq_w),
                "iq_ws": p(iq_ws),
                "iw_w": p(iw_w),
                "pos": p(positions),
                "cos": p(rope.cos_cache),
                "sin": p(rope.sin_cache),
                "iq": p(self.iq),
                "iqs": p(self.iqs),
                "iw": p(self.iw),
                "plane": p(units.values),
                "pscale": p(units.scales),
                "iplan": (p(self.walk_plans[spec.ratio]) if not reindex else 0),
                "itab": p(table),
                "itab_stride": table.stride(0),
                "itab_len": table.shape[1],
                "ibatch": p(batch_ids),
                "ishift": shift,
                "ibound": p(bound),
                "ilog": p(self.ilog),
                "lstride": self.ilog.shape[1],
                "isel": p(selected),
                "icand": p(candidates),
                "ilift": int(reindex),
                "iprod": int(spec.produces_candidates),
                "ibmax": p(self.ibmax),
                "bstride": self.ibmax.shape[1],
                "icout": p(self.candidates),
                "irow": p(self.irow),
                "kmeta": p(self.kmeta),
                "table": p(step.block_tables),
                "rows_per_page": geometry.rows_per_page(spec.ratio),
                "page_rows": (
                    geometry.rows_per_page(spec.ratio)
                    if cache.kv_fp8
                    else geometry.page_bytes // geometry.row_bytes
                ),
                "main_off": geometry.main_offset(spec.kv_owner),
                "scratch": p(scratch),
                "layer": spec.layer_id,
                "peers": self.peers.addresses.data_ptr() if world > 1 else 0,
                "rank": self.rank,
                "ix_meta": p(self.ix_meta),
                "step_state": self.mailboxes._state.data_ptr() if world > 1 else 0,
                "step_fence": int(world > 1 and spec.layer_id == min(self.weights)),
                "irows": live,
            }
        )
        self._join_staging()
        _run_compiled(launcher, *args, torch.cuda.current_stream())
        indexer._publish(
            selected[:live],
            self.candidates[:live] if spec.produces_candidates else None,
            step,
        )
        return True
