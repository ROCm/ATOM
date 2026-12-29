# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""V4.1 decode indexer on gfx1250, independent of the layer's attention and FFN path: the native layers'
``BatchStep.indexer`` (``Attention._select``) where the single-launch step does not serve the step (DEP4, an FP4 index
TP4 deployment, ``ATOM_MONO_ENABLE=0``, or a width it does not take).

One persistent launch per row tile of a selecting layer (``kernels.index_standalone``): the MXFP8 ``wq_b`` projection, the GPT-J RoPE
of the index query, its MXFP4 quantization (aiter ``q_rope_mxfp4_quant``) and ``weights_proj``, the FP4 scores on the
OPUS natural index plane (``mqa_logits_mxfp4``'s gfx1250 arithmetic) and the stable top-k / candidate blocks
(``top_k_per_row_decode(stable=True)``). Each rank runs its own rows (world 1): under TP the ranks' steps are the same
rows, under DP attention a rank's own. A step past 384 rows, prefill, or a plane in another layout runs the
native ``Indexer.project`` / ``score``. In the opt-in tiled mode, project once at the original
width before the persistent score and selection tiles.
"""

import hashlib
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import triton

from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

HEADS, DIM, TOPK, NCAND, CBLK = 32, 128, 512, 2048, 8
ROW_STEP = 16  # widths are whole 16-row tiles


def _sources_digest():
    from atom.models.deepseek_v41.mono.gfx1250.kernels import (
        attention,
        device,
        dims,
        index_plan,
        index_standalone,
        topk,
    )

    h = hashlib.sha1()
    for m in (index_standalone, index_plan, topk, device, dims, attention):
        h.update(Path(m.__file__).read_bytes())
    return h.hexdigest()[:16]


class Gfx1250MonoIndexer:
    """``model``'s V4.1 decode indexer on gfx1250 (``max_rows`` <= 384 rows a step), at ``max_model_len``."""

    def __init__(
        self, model, max_model_len, max_rows=None, precompile=(), *, preproject=False
    ):
        from atom.models.deepseek_v41.mono.gfx1250.kernels import index_standalone as K

        self.K = K
        self.preproject = preproject
        self.model = model
        self.max_rows = min(max_rows or K.MAX_TR, 384)
        self.max_rows -= self.max_rows % ROW_STEP
        # a row's widest bound in index rows (a ratio's rows never outnumber the tokens)
        self.ilw = triton.cdiv(int(max_model_len), 128) * 128
        self.levels = K.levels_for(self.ilw)
        self.score = int(os.environ.get("ATOM_GFX1250_IX_SCORE", "5"))
        if self.score not in (1, 2, 3, 4, 5):
            raise MonoUnsupported("unsupported gfx1250 score implementation")
        self.iod = os.environ.get("ATOM_GFX1250_IX_IOD") == "1" and self.score == 5
        self.resolve = (
            self.iod and os.environ.get("ATOM_GFX1250_IX_RESOLVE", "0") == "1"
        )
        self._homes = {}
        self._bind()
        self._sources = _sources_digest()
        self._builds = {}  # (TR, kind) -> flyc.jit launcher
        self._fast = {}  # (TR, kind) -> CompiledFunction (after its first launch)
        self.engram_staged = None
        self.rows = self.span = 0
        self.padded = False
        self._frozen = False
        self._precompile(precompile)

    # ------------------------------------------------------------------ binding
    def _bind(self):
        from atom.models.deepseek_v41.mono.gfx1250.weights.fp8 import (
            checkpoint_bytes,
            stored_preshuffled,
        )

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (
            props.gcnArchName.split(":")[0] != "gfx1250"
            or props.multi_processor_count < self.K.CTAS
        ):
            raise MonoUnsupported(
                f"V4.1 gfx1250 indexer: {props.gcnArchName}, {props.multi_processor_count} CUs"
            )
        dev = torch.device("cuda", torch.cuda.current_device())
        self.weights = {}
        self.kinds = {}
        producers = []
        for block in self.model.layers:
            ix = block.attn.indexer
            if ix is None:
                continue
            if (ix.heads, ix.head_dim, ix.topk, ix.block_size, ix.topk_blocks) != (
                HEADS,
                DIM,
                TOPK,
                CBLK,
                NCAND,
            ):
                raise MonoUnsupported("V4.1 gfx1250 indexer geometry")
            if abs(ix.weights_scale - 1.0 / 64.0) > 1e-12:
                raise MonoUnsupported("V4.1 gfx1250 indexer: weights_scale")
            wq = checkpoint_bytes(ix.wq_b.weight.data, stored_preshuffled(ix.wq_b))
            ws = ix.wq_b.weight_scale.data
            ww = ix.weights_proj.weight.data
            if (
                tuple(wq.shape) != (HEADS * DIM, 1280)
                or tuple(ws.shape) != (HEADS * DIM // 32, 40)
                or ws.dtype != torch.float8_e8m0fnu
                or tuple(ww.shape) != (HEADS, 5120)
                or ww.dtype != torch.bfloat16
            ):
                raise MonoUnsupported(
                    f"V4.1 gfx1250 index weights {tuple(wq.shape)} {tuple(ws.shape)} {ws.dtype} {tuple(ww.shape)}"
                )
            spec = ix.spec
            self.weights[spec.layer_id] = (
                wq.contiguous(),
                ws.view(torch.uint8).contiguous(),
                ww.contiguous(),
            )
            if spec.candidate_source is not None:
                self.kinds[spec.layer_id] = "rx"
            elif spec.produces_candidates:
                self.kinds[spec.layer_id] = "prod"
                producers.append(spec.layer_id)
            else:
                self.kinds[spec.layer_id] = "full"
        if not self.weights:
            raise MonoUnsupported("no V4.1 indexers")
        for rope in (self.model.global_rope, self.model.window_rope):
            for t in (rope.cos_cache, rope.sin_cache):
                if (
                    t.dtype != torch.bfloat16
                    or t.shape[-1] != 32
                    or not t.is_contiguous()
                    or t.device != dev
                ):
                    raise MonoUnsupported("V4.1 gfx1250 indexer RoPE table")
        if any(t.device != dev for w in self.weights.values() for t in w):
            raise MonoUnsupported(
                "V4.1 gfx1250 index weights must be on this rank's GPU"
            )
        T, K = self.max_rows, self.K
        self.iq = torch.empty(T, HEADS * DIM, device=dev, dtype=torch.bfloat16)
        self.iwp = torch.empty(K.IW_SLICES, T, HEADS, device=dev, dtype=torch.float32)
        self.q4 = torch.empty(T, HEADS, DIM // 2, device=dev, dtype=torch.uint8)
        self.qs4 = torch.empty(T, HEADS, 4, device=dev, dtype=torch.uint8)
        self.iwo = torch.empty(T, HEADS, device=dev, dtype=torch.bfloat16)
        scratch = min(T, K.MAX_TR)
        self.ilog = torch.empty(scratch + 1, self.ilw, device=dev, dtype=torch.float32)
        self.ibmax = torch.empty(
            scratch + 1, 2 * (self.ilw // 8), device=dev, dtype=torch.float32
        )  # [block maxima | floor groups]
        self.lvl = torch.empty(
            K.lvl_bytes(scratch, self.ilw, self.levels), device=dev, dtype=torch.uint8
        )
        self.selected = {
            lid: torch.full((T + 1, TOPK), -1, device=dev, dtype=torch.int32)
            for lid in self.weights
        }
        self.cand = {
            lid: torch.full((T + 1, NCAND), -1, device=dev, dtype=torch.int32)
            for lid in producers
        }
        self.cand_dummy = torch.full((T + 1, NCAND), -1, device=dev, dtype=torch.int32)
        self.layer_order = {lid: i for i, lid in enumerate(sorted(self.weights))}
        # a launch's handoff counters (zeroed each step), then its profiling stamps (ATOM_GFX1250_IX_PROF)
        self.cnt = torch.zeros(
            len(self.weights), K.PROF_BYTES // 4, device=dev, dtype=torch.int32
        )
        self.pad_ratios = sorted(
            {
                b.attn.indexer.spec.ratio
                for b in self.model.layers
                if b.attn.indexer is not None
            }
        )
        self.pbatch = torch.full((T,), -1, device=dev, dtype=torch.int32)
        self.ppos = torch.zeros(T, device=dev, dtype=torch.int64)
        self.pvis = torch.zeros(
            max(len(self.pad_ratios), 1), T, device=dev, dtype=torch.int32
        )

    # ------------------------------------------------------------------ builds
    def width(self, rows):
        return triton.cdiv(rows, ROW_STEP) * ROW_STEP

    def tiles(self, rows):
        # Keep complete six-token draft groups together. Only the last
        # tile can be padded. A single tile retains the original width.
        step = self.K.MAX_TR if rows <= self.K.MAX_TR else 48
        for start in range(0, rows, step):
            count = min(rows - start, step)
            yield start, count, self.width(count)

    def _launcher(self, TR, kind):
        key = (TR, kind)
        b = self._builds.get(key)
        if b is None:
            stop = int(
                os.environ.get("ATOM_GFX1250_IX_STOP", "0")
            )  # profiling: a truncated launch
            prof = os.environ.get("ATOM_GFX1250_IX_PROF", "0") == "1"
            kshare = os.environ.get("ATOM_GFX1250_IX_KSHARE", "1") == "1"  # experiments
            sub = int(os.environ.get("ATOM_GFX1250_IX_SUB", "0"))
            b = self._builds[key] = self.K.build(
                TR,
                kind,
                self.levels,
                sources=self._sources,
                stop=stop,
                prof=prof,
                kshare=kshare,
                sub=sub,
                preproject=self.preproject,
                score=(7 if self.resolve else 6)
                if self.iod and kind != "rx"
                else self.score,
            )
        return b

    def _precompile(self, widths):
        import flydsl.compiler as flyc

        from atom.mono.runtime.compile import compile_only

        widths = sorted(
            {
                width
                for w in widths
                if 0 < w <= self.max_rows
                for _, _, width in self.tiles(w)
            }
        )
        start = time.monotonic()
        kinds = sorted(set(self.kinds.values()))
        dummy = [0] * len(self.K.ARGS) + [1, 1, self.ilw, 1]
        with compile_only():
            for w in widths:
                for kind in kinds:
                    flyc.compile(
                        self._launcher(w, kind), *dummy, torch.cuda.current_stream()
                    )
        self._frozen = bool(widths)
        if widths:
            logger.info(
                "V4.1 gfx1250 indexer: widths %s x kinds %s precompiled in %.0f s (bound %d, %d levels)",
                widths, kinds, time.monotonic() - start, self.ilw, self.levels,
            )  # fmt: skip

    def prepare(self, rows):
        """Whether a ``rows``-row step runs here (no build past the precompile: a JIT mid-serve stalls the step)."""
        if not 0 < rows <= self.max_rows:
            return False
        if self._frozen:
            return all(
                (w, k) in self._builds
                for _, _, w in self.tiles(rows)
                for k in set(self.kinds.values())
            )
        return True

    # ------------------------------------------------------------------ a step
    def begin_step(self, rows, cache, step, engram=None):
        from atom.models.deepseek_v41.mono.indexer import _pad_rows_kernel

        self.engram_staged = engram
        self.rows = live = rows
        self.span = rows = self.width(live)
        self.padded = rows > live
        self.cnt[:, : self.K.HANDOFFS].zero_()
        if self.padded:
            vis = [step.visible[r] for r in self.pad_ratios]
            vis += [self.pvis] * (3 - len(vis))
            _pad_rows_kernel[(1,)](
                step.batch_ids, step.positions, *vis[:3],
                self.pbatch, self.ppos, self.pvis, live, rows, self.pvis.stride(0),
                NV=len(self.pad_ratios), BLOCK=triton.next_power_of_2(rows),
            )  # fmt: skip

    def _join_staging(self):
        from atom.model_ops.engram.device.staging import EngramStagedRows

        if isinstance(self.engram_staged, EngramStagedRows):
            self.engram_staged.join()
        self.engram_staged = None

    def run(self, indexer, hidden, qr, qr_scale, cache, step, rope):
        """Serve this layer's selection into ``step``; False before any launch when its inputs do not fit (the
        native indexer then runs)."""
        from atom.model_ops.indexer.layout import NATURAL

        live, spec, geometry = self.rows, indexer.spec, cache.geometry
        lid = spec.layer_id
        if lid not in self.weights or not geometry.index_fp4:
            return False
        units = cache.index_units[spec.kv_owner]
        # The main CSA cache can be packed FP4. Index keys and E8M0
        # scales are independent dense planes even for packed CSA values.
        if (
            units.layout != NATURAL
            or units.scales is None
            or units.values.ndim != 3
            or units.values.dtype != torch.uint8
            or units.scales.dtype != torch.uint8
            or units.scales.shape != (*units.values.shape[:-1], 4)
        ):
            return False
        if not (
            hidden.shape == (1, live, 5120)
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and qr.shape == (1, live, 1280)
            and qr.dtype == torch.float8_e4m3fn
            and qr.is_contiguous()
            and qr_scale.shape == (1, live, 40)
            and qr_scale.dtype == torch.float8_e8m0fnu
            and qr_scale.is_contiguous()
        ):
            return False
        rows = self.span
        positions = cache.rope_positions(step)
        table = step.block_tables
        irpp = geometry.rows_per_page(spec.ratio)
        if self.padded:
            batch_ids = self.pbatch[:rows]
            visible = self.pvis[self.pad_ratios.index(spec.ratio)][:rows]
        else:
            batch_ids, visible = step.batch_ids, step.visible[spec.ratio]
        kind = self.kinds[lid]
        if self.score >= 5 and (
            (kind == "full" and irpp not in (64, 128))
            or (kind == "prod" and irpp != 128)
            or units.values.shape[0] * 8 >= 2**31
        ):
            return False
        if kind == "rx":
            cands = (
                step.candidates.get(spec.candidate_source)
                if hasattr(step.candidates, "get")
                else None
            )
            if (
                cands is None
                or cands.ndim != 2
                or cands.shape[0] < live
                or cands.shape[-1] != NCAND
                or cands.dtype != torch.int32
                or not cands.is_contiguous()
            ):
                return False
            if self.padded and cands.shape[0] < rows:
                src = self.cand.get(spec.candidate_source)
                if src is not None and cands.data_ptr() == src.data_ptr():
                    cands = src  # this indexer's producer: its padded rows are here
                else:  # another producer's live rows (the pads are read as nothing)
                    self.cand_dummy[: cands.shape[0]].copy_(cands)
                    cands = self.cand_dummy
        elif kind == "prod":
            cands = self.cand[lid]
        else:
            cands = self.cand_dummy
        if (
            positions.dtype != torch.int64
            or not positions.is_contiguous()
            or positions.shape[0] < live
            or table.ndim != 2
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or table.shape[1] * irpp > self.ilw + irpp
            or batch_ids.shape[0] < rows
            or batch_ids.dtype != torch.int32
            or visible.shape[0] < rows
            or visible.dtype != torch.int32
            or not units.values.is_contiguous()
            or not units.scales.is_contiguous()
            or units.values.shape[-2:] != (8, 64)
            or irpp % 8
        ):
            return False
        p = torch.Tensor.data_ptr
        wq, wqs, ww = self.weights[lid]
        selected = self.selected[lid]
        cnt = self.cnt[self.layer_order[lid]]
        homes = 0
        if self.iod and kind != "rx":
            if irpp != (128 if kind == "prod" else 64):
                return False
            owner = spec.kv_owner
            entry = self._homes.get(owner)
            if entry is None or entry[0] is not units:
                # A first encounter in capture cannot issue the read-only
                # calibration or synchronize. Leave this layer to native.
                if torch.cuda.is_current_stream_capturing():
                    return False
                from atom.models.deepseek_v41.mono.gfx1250.iod_probe import page_homes

                start = time.monotonic()
                prefs = page_homes(units, irpp)
                count = int(prefs.count_nonzero().item())
                logger.info(
                    "gfx1250 indexer IOD owner %d: %d/%d pages, %.1f ms",
                    owner,
                    count,
                    prefs.numel(),
                    (time.monotonic() - start) * 1000,
                )
                entry = self._homes[owner] = (units, prefs if count else None)
            if entry[1] is None:
                return False
            homes = p(entry[1])
            if self.resolve:
                from .iod_table import resolve

                table = resolve(table, entry[1], irpp)
        self._join_staging()
        q4, qs4, head_weights = self.q4, self.qs4, self.iwo
        if self.preproject:
            # Match the full-width native reduction tree before splitting
            # the batch. Near BF16 midpoints a partial reduction can change
            # the last selected key, even with otherwise identical logits.
            (q, scales), weights = indexer.project(
                hidden, qr, qr_scale, cache, step, rope
            )
            if self.padded:
                q4[:live].copy_(q.view(live, HEADS, DIM // 2))
                qs4[:live].copy_(scales.view(live, HEADS, 4))
                head_weights[:live].copy_(weights)
            else:
                q4, qs4, head_weights = (
                    q.contiguous(),
                    scales.contiguous(),
                    weights.contiguous(),
                )
        args = (
            p(qr), p(qr_scale), p(hidden), p(wq), p(wqs), p(ww),
            p(positions), p(rope.cos_cache), p(rope.sin_cache),
            p(self.iq), p(self.iwp), p(q4), p(qs4), p(head_weights),
            p(units.values), p(units.scales),
            p(table), p(batch_ids), p(visible),
            p(self.ilog), p(selected), p(cands), p(self.ibmax), p(self.lvl), p(cnt), homes,
            table.stride(0), irpp, self.ilw, live,
        )  # fmt: skip
        for start, count, width in self.tiles(live):
            tile = list(args)
            # ilog / ibmax / lvl / iwp are scratch. Inputs and results
            # keep their step offsets. Batch IDs still index the full table.
            for arg, stride in (
                (0, 1280),
                (1, 40),
                (2, 5120 * 2),
                (6, 8),
                (9, HEADS * DIM * 2),
                (11, HEADS * DIM // 2),
                (12, HEADS * 4),
                (13, HEADS * 2),
                (17, 4),
                (18, 4),
                (20, TOPK * 4),
                (21, NCAND * 4),
            ):
                tile[arg] += start * stride
            tile[-1] = count
            self._launch(width, kind, tuple(tile))
        indexer._publish(
            selected[:live], self.cand[lid][:live] if kind == "prod" else None, step
        )
        return True

    def timeouts(self) -> int:
        """Handoff polls that gave up since creation, over every layer (a sync: tests and benchmarks)."""
        return int(self.cnt[:, self.K.TIMEOUT_OFF // 4].sum().item())

    def _launch(self, rows, kind, args):
        import flydsl.compiler as flyc

        stream = torch.cuda.current_stream()
        fn = self._fast.get((rows, kind))
        if fn is None:
            fn = flyc.compile(self._launcher(rows, kind), *args, stream)
            if fn is None:
                raise MonoUnsupported(
                    f"V4.1 gfx1250 indexer: no launcher for {rows} rows ({kind})"
                )
            self._fast[(rows, kind)] = fn
            return
        fn(*args, stream)


def standalone_rows(atom_config) -> int:
    """Decode limit in rows across all tiles."""
    from .index_dispatch import MAX_ROWS

    return (
        MAX_ROWS
        if any(
            os.environ.get(k) == "1"
            for k in ("ATOM_GFX1250_IX_HYBRID", "ATOM_GFX1250_IX_TILED")
        )
        else 64
    )


def describe(ix: Gfx1250MonoIndexer) -> SimpleNamespace:
    return SimpleNamespace(
        rows=ix.max_rows, bound=ix.ilw, levels=ix.levels, layers=len(ix.weights)
    )
