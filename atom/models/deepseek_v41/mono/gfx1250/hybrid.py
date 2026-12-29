# SPDX-License-Identifier: MIT
"""Rank-local hybrid decode. Reuse OPUS and the main stable selection ABI.

The persistent kernel is a separate route. This one keeps the original
projection arithmetic, specializes the small projection, and fuses the
producer's candidate gather with resolving the PAGEs of its consumers.
"""

import os

import torch
import triton
import triton.language as tl
from aiter.ops.topk import top_k_per_row_decode

from atom.model_ops.attentions.deepseek_v41.score_planner import score_layout
from atom.model_ops.deepseek_v41.candidate_table import (
    CandidateBlocks,
    lift_candidate_selection,
)
from atom.model_ops.deepseek_v41.indexer import _block_maxima
from atom.model_ops.indexer.layout import _MAX_FUSED_PROJECT_ROWS, NATURAL

from .kernels import ix_native
from .kernels.ix_query import project
from .weights.fp8 import stored_preshuffled


@triton.jit
def _gather_bind(
    Scores,
    Offsets,
    Visible,
    Chosen,
    Pages,
    Batch,
    Plane,
    Length,
    Table,
    pitch,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    slots = part * CHUNK + tl.arange(0, CHUNK)
    ids = row * 2048 + slots
    block = tl.load(Chosen + ids)
    end = tl.load(Visible + row)
    start = tl.load(Offsets + row).to(tl.int64)
    req = tl.load(Batch + row)
    live = (req >= 0) & (block >= 0)
    page = tl.load(Pages + req * pitch + block // 16, live, 0)
    tl.store(Table + ids, tl.where(live, page * 16 + block % 16, 0))
    col = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    keep = (block[:, None] >= 0) & (col < end)
    score = tl.load(Scores + start + col, keep, -float("inf"))
    tl.store(Plane + ids[:, None] * 8 + tl.arange(0, 8)[None, :], score)
    if part == 0:
        # _block_maxima pins exactly the last block at +inf. This is
        # specific to the producer, never use it for external candidates.
        tl.store(Length + row, tl.minimum(end, 16384 - ((-end) & 7)))


def _select(plane, lengths, ids):
    out = torch.empty((len(ids), 512), device=ids.device, dtype=torch.int32)
    top_k_per_row_decode(plane, 1, lengths, out, len(ids), 16384, 1, k=512, stable=True)
    lift_candidate_selection(out, ids, rows_per_block=8)
    return out


def _producer(scores, packed, cache, step, width):
    from aiter.ops.flydsl.topk.topk_per_row import (
        build_radix_topk_one_block_module,
        run_topk_launcher,
    )

    n = packed.visible.size(0)
    ids = torch.empty((n, 2048), device=scores.device, dtype=torch.int32)
    maxima = cache.workspace.packed_maxima()
    bounds = _block_maxima(
        scores,
        packed.visible,
        maxima,
        8,
        width // 8,
        None,
        packed=(packed.offsets, packed.block_offsets),
    )
    if n > 256 and width // 8 > 4096:
        # 2 resident workgroups per CU instead of one full group and
        # a short second round. Keep the same radix and stable emit.
        launch = build_radix_topk_one_block_module(
            2048,
            block_threads=512,
            write_values=False,
            stable=True,
            short_rows=False,
            is_decode=True,
            wave_size=32,
            arch="gfx1250",
            packed_rows=True,
            sampled_bound=True,
        )
        view = maxima.as_strided((n, maxima.numel()), (0, 1))
        run_topk_launcher(
            launch,
            view,
            packed.block_offsets,
            bounds,
            ids,
            view,
            width // 8,
            1,
            n,
            torch.cuda.current_stream(),
        )
    else:
        top_k_per_row_decode(
            maxima,
            1,
            bounds,
            ids,
            n,
            0,
            1,
            k=2048,
            stable=True,
            row_starts=packed.block_offsets,
            plane_width=width // 8,
        )
    table = torch.empty_like(ids)
    plane, _ = cache.workspace.candidate_scratch(n, 16384)
    lengths = torch.empty_like(bounds)
    _gather_bind[(n, 32)](
        scores,
        packed.offsets,
        packed.visible,
        ids,
        step.block_tables,
        step.batch_ids,
        plane,
        lengths,
        table,
        step.block_tables.stride(0),
        CHUNK=64,
        num_warps=2,
    )
    # Lengths live across layers, the compact scores are scratch. Another
    # producer may overwrite its own scratch before these rows are consumed.
    return _select(plane, lengths, ids), CandidateBlocks(ids, table, lengths, 8)


def _rx(q, w, units, bound, workspace, lib=None, scorer=None, source_lengths=None):
    from aiter.ops.opus.pa_mqa_logits_mxfp4 import (
        PREFILL,
        _mqa_logits_mxfp4_launch,
        mqa_logits_mxfp4_config,
    )

    n = len(w)
    scores = workspace.logits(n, 16384)
    # Split a 256-tile candidate walk across a resident grid. Keep
    # the stock OPUS launch as the fallback when headers are absent.
    if scorer is not None:
        parts = min(24, 4096 // n) if n <= 320 else 8
        ix_native.score(
            scorer,
            q,
            w,
            units,
            bound.table,
            bound.context,
            scores,
            parts=parts,
            source_lengths=source_lengths
            if parts == 14 and _i32(source_lengths, n, w.device)
            else None,
        )
    else:
        parts = 24 if n <= 256 else 16 if n <= 320 else 8
        cfg = mqa_logits_mxfp4_config(
            w.device,
            heads=32,
            page_size=8,
            max_rows=n,
            max_seqs=n,
            max_qlen=1,
            max_seq_len=16384,
            _instance="h32g_r1w1s3L",
            _mode="prefill",
        )
        _mqa_logits_mxfp4_launch(
            q[0].squeeze(1),
            q[1].squeeze(1),
            units.values,
            units.scales,
            w,
            bound.table,
            workspace.row_starts(n),
            bound.context,
            cfg._empty_i32,
            scores,
            cfg._empty_i32,
            n,
            n,
            cfg._instance.id,
            PREFILL,
            1.0 / 64,
            cfg._tpb_shift,
            1,
            parts,
            n * parts,
        )
    if lib is not None:
        return ix_native.select(lib, scores, bound.context, bound.ids)
    return _select(scores, bound.context, bound.ids)


def _wq(layer, x, scale, n):
    """Use the loader's 16x16 shuffled weight and row-major 32x32 scales."""
    if (
        getattr(layer, "native_a8_group_rows", None) == 32
        and stored_preshuffled(layer)
        and x.shape == (1, n, 1280)
        and x.is_contiguous()
        and x.dtype == torch.float8_e4m3fn
        and scale is not None
        and scale.numel() == n * 40
        and scale.is_contiguous()
        and scale.dtype == torch.float8_e8m0fnu
        and layer.weight.shape == (4096, 1280)
        and layer.weight.device == layer.weight_scale.device == scale.device == x.device
        and layer.weight.dtype == x.dtype
        and layer.weight.is_contiguous()
        and layer.weight_scale.shape == (128, 40)
        and layer.weight_scale.dtype == scale.dtype
        and layer.weight_scale.is_contiguous()
        and getattr(layer, "bias", None) is None
    ):
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
            bmm_mx32_kernel_name,
            run_bmm_a8w8_mxfp8_32_gfx1250,
        )

        # A batch of one exposes M as the decode width without a copy.
        tile = 16 if n <= 128 else 32 if n <= 192 else 64
        cfg = bmm_mx32_kernel_name(tile, 128, 256, 1, 4, 4 if n < 96 else 3)
        out = torch.empty((n, 1, 4096), dtype=torch.bfloat16, device=x.device)
        run_bmm_a8w8_mxfp8_32_gfx1250(
            x.view(n, 1, 1280),
            layer.weight.view(1, 4096, 1280),
            scale.view(n, 1, 40),
            layer.weight_scale.view(1, 128, 40),
            out,
            cfg,
            True,
        )
        return out.view(1, n, 4096)
    return layer(x, x_scale=scale)


def _i32(x, n, device):
    return (
        x is not None
        and x.shape == (n,)
        and x.dtype == torch.int32
        and x.device == device
        and x.is_contiguous()
    )


class HybridIndexer:
    # The projection reads no compressor output. Join at the first KV read.
    overlap_compression = True

    def __init__(self, max_rows=384):
        self.max_rows = max_rows
        self.use_native = os.getenv("ATOM_GFX1250_IX_SELECT", "1") == "1"

    def prepare(self, rows):
        return 0 < rows <= self.max_rows

    def begin_step(self, rows, cache, step, engram=None):
        self.rows = rows
        self.staged = engram
        self.lib = ix_native.load() if self.use_native else None
        self.scorer = None
        if (
            self.lib is not None
            and rows > 128
            and os.getenv("ATOM_GFX1250_IX_SCORE", "1") == "1"
        ):
            self.scorer = ix_native.load_score()
        self.pair = None
        if (
            rows > _MAX_FUSED_PROJECT_ROWS
            and rows % 16 == 0
            and self.use_native
            and ix_native.same_reduction(rows)
        ):
            self.pair = ix_native.load_pair()

    def run(self, ix, hidden, qr, qr_scale, cache, step, rope, *, compress_stream=None):
        from aiter.ops.opus.pa_mqa_logits_mxfp4 import (
            mqa_logits_mxfp4,
            mqa_logits_mxfp4_config,
        )
        from atom.model_ops.engram.device.staging import EngramStagedRows

        n = self.rows
        spec = ix.spec
        units = cache.index_units[spec.kv_owner]
        if (
            not cache.geometry.index_fp4
            or units.layout != NATURAL
            or (ix.heads, ix.head_dim, ix.topk, ix.block_size, ix.topk_blocks)
            != (32, 128, 512, 8, 2048)
            or abs(ix.weights_scale - 1 / 64) > 1e-12
            or hidden.shape != (1, n, 5120)
            or hidden.dtype != torch.bfloat16
            or hidden.device != ix.weights_proj.weight.device
            or getattr(ix.weights_proj, "bias", None) is not None
            or not hidden.is_contiguous()
            or not ix.weights_proj.weight.is_contiguous()
            or ix.weights_proj.weight.shape != (32, 5120)
            or ix.weights_proj.weight.dtype != torch.bfloat16
            or step.batch_ids.ndim != 1
            or step.batch_ids.numel() != n
            or not step.batch_ids.is_contiguous()
            or step.block_tables.ndim != 2
            or step.block_tables.stride(1) != 1
            or step.block_tables.dtype != torch.int32
            or step.block_tables.stride(0) >= 2**31
            or step.block_tables.device != hidden.device
            or not step.visible[spec.ratio].is_contiguous()
            or step.visible[spec.ratio].numel() != n
            or units.values.shape[1:] != (8, 64)
            or units.scales is None
            or units.scales.shape != (*units.values.shape[:2], 4)
            or not units.values.is_contiguous()
            or not units.scales.is_contiguous()
            or units.values.dtype != torch.uint8
            or units.scales.dtype != torch.uint8
            or units.values.shape[0] * 8 >= 2**31
            or cache.geometry.rows_per_page(1) != 128
        ):
            return False
        if isinstance(self.staged, EngramStagedRows):
            self.staged.join()
        self.staged = None
        if n <= _MAX_FUSED_PROJECT_ROWS and ix.fuse_weights_proj:
            cs = rope.cos_sin_cache
            pos = cache.rope_positions(step)
            if (
                cs is None
                or cs.ndim != 2
                or cs.shape[-1] != 64
                or not cs.is_contiguous()
                or pos.numel() != n
                or not pos.is_contiguous()
            ):
                return False
            q, w = project(
                _wq(ix.wq_b, qr, qr_scale, n),
                pos,
                cs,
                hidden,
                ix.weights_proj.weight,
                4,
            )
        else:
            from atom.model_ops.deepseek_v41.paged_scoring import quantize_query_fp4

            query = _wq(ix.wq_b, qr, qr_scale, n)
            pos = cache.rope_positions(step)
            cs = getattr(rope, "cos_sin_cache", None)
            if (
                self.pair is not None
                and ix.fuse_weights_proj
                and cs is not None
                and cs.ndim == 2
                and cs.shape[1] == 64
                and cs.is_contiguous()
                and cs.dtype == torch.bfloat16
                and pos.numel() == n
                and pos.is_contiguous()
                and pos.dtype == torch.int64
                and query.is_contiguous()
                and query.dtype == hidden.dtype
                and query.shape == (1, n, 4096)
                and query.device
                == cs.device
                == pos.device
                == hidden.device
                == ix.weights_proj.weight.device
            ):
                q, w = ix_native.project_pair(
                    self.pair, hidden, ix.weights_proj.weight, query, pos, cs
                )
            else:
                w = ix.weights_proj(hidden)[0]
                q = quantize_query_fp4(
                    query.view(n, 32, 128), rope, pos, layout=NATURAL
                )
        if compress_stream is not None:
            torch.cuda.current_stream().wait_stream(compress_stream)
        lib = self.lib
        scorer = self.scorer
        if (
            not all(
                t.is_contiguous() and t.device == w.device
                for t in (*q, w, units.values, units.scales)
            )
            or w.dtype != torch.bfloat16
            or w.shape != (n, 32)
            or q[0].dtype != torch.uint8
            or q[1].dtype != torch.uint8
            or q[0].numel() != n * 32 * 64
            or q[1].numel() != n * 32 * 4
            or not units.values.shape[0]
        ):
            scorer = None
        ws = cache.workspace
        if (
            spec.candidate_source is not None
            and (n > 128 or lib is not None)
            and ws is not None
            and ws.capacity >= n * 16384
            and spec.ratio == 1
        ):
            bound = cache.candidate_blocks(step, spec.candidate_source, 1)
            if (
                bound.table.shape == (n, 2048)
                and bound.table.is_contiguous()
                and bound.table.dtype == torch.int32
                and _i32(bound.context, n, w.device)
                and bound.ids.shape == (n, 2048)
                and bound.ids.is_contiguous()
                and bound.ids.dtype == torch.int32
                and bound.rows_per_block == 8
                and bound.ids.device
                == bound.context.device
                == bound.table.device
                == w.device
            ):
                ix._publish(
                    _rx(q, w, units, bound, ws, lib, scorer, step.visible[1]),
                    None,
                    step,
                )
                return True
        producer = spec.produces_candidates and spec.ratio == 1
        full = (
            lib is not None
            and spec.ratio == 2
            and spec.candidate_source is None
            and not spec.produces_candidates
        )
        if (
            (producer or full)
            and ws is not None
            and ws.packed
            and (full or n <= ws.candidate_rows)
        ):
            packed = score_layout(step, spec.ratio)
            if packed is not None and tuple(packed.bands) == ((0, n),):
                if (
                    not _i32(packed.visible, n, w.device)
                    or not _i32(packed.offsets, n, w.device)
                    or (
                        producer
                        and (
                            not _i32(packed.block_offsets, n, w.device)
                            or not _i32(step.batch_ids, n, w.device)
                            or step.block_tables.device != w.device
                        )
                    )
                ):
                    ix.score(q, w, cache, step)
                    return True
                width = step.block_tables.size(1) * 128 // spec.ratio
                scores = ws.packed_logits()
                cu = step.cu_seqlens_q
                if (
                    scorer is not None
                    and step.max_q_len == 6
                    and 1 < cu.numel() <= 65
                    and _i32(cu, cu.numel(), w.device)
                    and step.block_tables.device == w.device
                    and step.block_tables.shape[0] >= cu.numel() - 1
                ):
                    ix_native.score(
                        scorer,
                        q,
                        w,
                        units,
                        step.block_tables,
                        packed.visible,
                        scores,
                        offsets=packed.offsets,
                        cu=cu,
                        shift=int(spec.ratio == 1),
                    )
                else:
                    cfg = mqa_logits_mxfp4_config(
                        w.device,
                        heads=32,
                        page_size=8,
                        pages_per_block=16 // spec.ratio,
                        max_rows=n,
                        max_seqs=step.cu_seqlens_q.numel() - 1,
                        max_qlen=step.max_q_len,
                        max_seq_len=width,
                    )
                    mqa_logits_mxfp4(
                        q[0].squeeze(1),
                        q[1].squeeze(1),
                        units.values,
                        units.scales,
                        w,
                        step.block_tables,
                        step.cu_seqlens_q,
                        packed.visible,
                        cfg=cfg,
                        weight_scale=1.0 / 64,
                        out=scores,
                        out_offsets=packed.offsets,
                    )
                if full:
                    selected = ix_native.select(
                        lib, scores, packed.visible, offsets=packed.offsets
                    )
                    ix._publish(selected, None, step)
                    return True
                if lib is None:
                    selected, bound = _producer(scores, packed, cache, step, width)
                else:
                    selected, bound = ix_native.produce(
                        lib, scores, packed, step, ws.packed_maxima()
                    )
                ix._publish(selected, bound.ids, step)
                step.candidate_blocks[spec.layer_id] = bound
                return True
        ix.score(q, w, cache, step)
        return True
