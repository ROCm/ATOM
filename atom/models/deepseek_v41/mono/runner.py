# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One TP rank's V4.1 mono decode: the bound weights, the step's buffers, and the
forward that runs them.

The forward is the model's own layer loop with each layer in two mono
kernels: K1 (``kernels.attn_pre``) from the attention seam to the rotated query
and the window row; K2 (``kernels.layer_post``) K2a (``kernels.attn_post``: a
selecting layer's indexer, the sparse decode attention, the output projections,
their all-reduce (in-kernel, over this runner's peer buffer), the FFN seam and
ffn_norm) and K2b (``kernels.moe``: the MoE and its all-reduce) in one launch.
``ATOM_MONO_CHECK`` launches K2a and K2b apart, to compare each. Between K1
and K2 of a compressing layer its compressor runs as one launch
(``compress_launch``; the original module where that launch is not built for
the layer or the step); before an Engram layer the original Engram runs.
``draft_runner`` runs the DSpark draft's layers on the same kernels.
"""

import logging
import math
import os
import struct
from dataclasses import dataclass, field, replace
from functools import partial

import torch
from aiter.dist.parallel_state import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.config import get_current_atom_config
from atom.distributed.group_agreement import group_agree
from atom.model_ops.deepseek_v41.candidate_table import candidate_block_table
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.model_ops.deepseek_v41.mhc import SinglePassHCState, initial_pre_mix
from atom.model_ops.embed_head import VocabParallelEmbedding
from atom.model_ops.peer_embedding import shared_peer_embedding
from atom.model_ops.v4_kernels.paged_decode import LOG2E
from atom.model_ops.verify_ids import IdVerifiers
from atom.models.deepseek_v41.config import AttentionMode
from atom.models.deepseek_v41.dspark import DeepseekV41DSpark
from atom.models.deepseek_v41.mono.check import (
    check_front,
    check_index_projections,
    check_index_score,
    check_moe,
    check_post,
    check_selection,
    decode_keys,
)
from atom.models.deepseek_v41.mono.compress_launch import MonoCompressor
from atom.models.deepseek_v41.mono.config import (
    INDEXER_APART_MIN_ROWS,
    INDEXER_FUSED_DP_ROWS,
    MAX_MOE_ROWS,
    MAX_ROWS,
    indexer_enabled,
)
from atom.models.deepseek_v41.mono.draft_ctx_launch import MonoDraftContext
from atom.models.deepseek_v41.mono.engram_launch import MonoEngram
from atom.models.deepseek_v41.mono.head_launch import bind_lm_head
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import debug as kernel_debug
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.dims import (
    HIDDEN,
    Q_RANK,
    UG_PART,
    Dims,
    kvrow_bytes,
)
from atom.models.deepseek_v41.mono.kernels.moe_shape import EXPERTS, TOPK
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    peer_bytes,
    peer_offsets,
    plain_layout,
)
from atom.models.deepseek_v41.mono.kernels.token_par import own_rows
from atom.models.deepseek_v41.mono.numa_plan import numa_table
from atom.models.deepseek_v41.mono.step_meta import KMETA, write_step_meta
from atom.models.deepseek_v41.mono.weights import bind_model
from atom.mono.dsa_indexer.paged import build as ib
from atom.mono.dsa_indexer.paged import kernel as ki
from atom.mono.dsa_indexer.paged import tp_plan as itp
from atom.mono.dsa_indexer.paged.build import LIVE_ALL
from atom.mono.dsa_indexer.paged.fused import plan as ip
from atom.mono.dsa_indexer.paged.fused.query import QS_BYTES, QS_M_TILES
from atom.mono.dsa_indexer.paged.metadata import write_step_meta as write_indexer_meta
from atom.mono.lm_head import kernel as lk
from atom.mono.plan.execution import BLOCKS
from atom.mono.plan.layout import NUMA_PAGE
from atom.mono.runtime.aux_taps import AuxTaps, bind_aux_taps
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.debug import DIAG_BYTES, given_up_waits, raise_if_given_up
from atom.mono.runtime.deployment import dp_attention_ranks
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.mailboxes import StepMailboxes
from atom.mono.runtime.numa import scratch_word
from atom.mono.runtime.step_begin import FENCE_BYTES, ZERO_ALIGN
from atom.mono.runtime.timeline import LayerTimeline
from atom.mono.runtime.uncached import uncached_bytes
from atom.mono.runtime.widths import WidthBuilds
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# token parallel from this many rows (and a multiple of the TP size), by TP
# size: the sublayers' all-reduces become reduce-scatters, the per-token stages
# run on each rank's own tokens. Below it the gather's extra hop costs more than
# a rank's few tokens save; at TP 2 it never paid (12-48 rows: a K2 equal or
# 0.5-4.9 us slower), so a TP size not here runs without it
TOK_PAR_FROM = {4: 12}
# ... where the layer kernel serves the step (``_layer_capable``): below it the
# layer kernel's seams fold a rank's columns instead (``_shard``). TP4 from 12:
# the sharded 12-row K1 (``attn_pre_s12_..._sh1``) spills 68 B of scratch a
# lane, which ``_lean_rows`` cannot leave out, so the whole width was refused
# and its steps (two requests) took the original path; token parallel 12 rows
# build as 24-48 do
LAYER_TOK_PAR_FROM = {4: 12}
# the widths below which the layer kernel serves an index-only layer
# (``_fuses``): the layer build with the indexer uses scratch at TP4 from 24
# rows, at TP8 at 30 (25..29, no served width, never built: kept out); a TP
# size not here runs those layers as K1 then K2
INDEX_LAYER_BELOW = {4: 24, 8: 25}

# K2a's and K2b's mailbox tags start past every layer's K1 and K2a
POST_TAG0 = 64
MOE_TAG0 = 128
# the step's row buffers, allocated for the widest step (``_allocate``,
# ``_place_index_outputs``) and narrowed to a step's rows (``_use_rows``): each
# with its row dim
_ROW_BUFFERS = (
    ("res_embed", 1), ("embedded", 0), ("pre_init", 1), ("res_attn", 1), ("res_ffn", 1),
    ("gates_attn", 1), ("gates_ffn", 1),
    ("ffn_normed", 1), ("ffn_out", 1), ("q", 1), ("normed", 1), ("qr", 1),
    ("qr_scale", 1), ("ring_rel", 0), ("key_meta", 0), ("ilog", 0), ("ibmax", 0),
    ("isel", 0), ("irow", 0), ("icand", 0), ("no_bound", 0), ("iq", 0),
    ("iq_scale", 0), ("iw", 0), ("ix_meta", 0),
)  # fmt: skip
# the MoE's input: every rank's rows under DP attention (``LayerPostBuild.ep``)
_MOE_ROW_BUFFERS = ("ffn_normed",)


def _rows(x, dim, s):
    """``x`` (a tensor, or a tuple / dict of them) narrowed to s rows."""
    if isinstance(x, tuple):
        return tuple(_rows(v, dim, s) for v in x)
    if isinstance(x, dict):
        return {k: _rows(v, dim, s) for k, v in x.items()}
    return x.narrow(dim, 0, s)


@dataclass(frozen=True)
class RowsBuild:
    """The kernels of an S-row step: K1's build a layer and their launchers,
    and K2 (or, with ``check``, K2a and K2b apart)."""

    keys: list
    launchers: dict
    layer_post: object = None
    # ``layer_post``'s build key (``_lean_rows`` rebuilds it)
    post_key: object = None
    attn_post: object = None
    moe: object = None
    indexer: object = None
    indexer_local: object = None
    indexer_full: object = None
    # Optional qlen6-only REINDEX sidecar; refusing it retains ordinary kernels.
    indexer_q6_reindex: object = None
    # K1 key -> the layer kernel of K1 and K2 in one launch (``_fuses``)
    layers: dict = field(default_factory=dict)
    # a sharded step's column gathers (``_gather_cols``): ``col_gather.State``
    # -> its launcher
    gathers: dict = field(default_factory=dict)
    # the compressing layers' compressor (``MonoCompressor``): ratio -> its
    # launcher
    compress: dict = field(default_factory=dict)
    # the final norm and LM head (``MonoLmHead``), None where not served
    head: object = None
    # a sharded step's Engram gate (``MonoEngram``), None where not served
    engram: object = None
    # the draft's context KV write (``MonoDraftContext``), None where not served
    ctx: object = None


# the layers whose attention norm has other readers (the compressor, the indexer)
_FEEDS_INDEX = (AttentionMode.FULL, AttentionMode.REINDEX)


def _draft_of(drafter):
    """The draft model under a proposer (None: no drafter), unwrapped from the
    mono draft's routing wrapper (``MonoDraftModel.model``)."""
    if drafter is None:
        return None
    draft = drafter.model
    return getattr(draft, "model", draft)


def f32_bits(x: float) -> int:
    """``x`` rounded to fp32, as the int32 of its bits (a kernel's Int32 arg)."""
    return struct.unpack("<i", struct.pack("<f", x))[0]


class V41MonoDecodeRunner:
    """Binds every rank's weights and buffers, or none: a rank that cannot is a
    refusal every rank agrees on (``group_agree``) before anything collective.

    A step is up to ``max_rows`` rows, whatever requests they belong to (a
    row's window comes from its own batch id, ``write_step_meta``); the buffers
    hold the widest and every width has its own kernel builds. The rows, the
    routing, the K1 builds and where RoPE positions come from are the target's
    here; ``draft_runner.DraftMonoRunner`` sets its own."""

    max_rows = MAX_ROWS
    experts, topk = EXPERTS, TOPK
    ug_groups = 2
    # the compressing layers' compressor in one launch (``compress_launch``);
    # None: the original compressor
    compressor = None
    # the final norm and LM head in one launch (``head_launch``); None: the
    # original ``compute_logits``
    lm_head = None
    # a sharded step's Engram gate in one launch (``engram_launch``); None:
    # the column gather and the original
    engram = None
    # the draft's context KV write after the step in one launch
    # (``draft_ctx_launch``); None: the draft's ``write_context_kv``
    draft_ctx = None
    # the launches a rank binds or leaves to the original path on its own
    # (None: not served): served on every rank of the group or on none
    optional_launches = ("lm_head", "engram", "draft_ctx")
    # the embedding read from every rank's vocab shard (``_bind_embedding``);
    # None: the module's own
    embed_peer = None
    # the ModelRunner's forward output buffer [tokens, hidden]: the step's
    # collapsed hidden state is gathered into it (``hidden_out``), so the
    # runner's copy of the forward's output into it is a no-op; None: a
    # buffer of the runner's own
    outputs = None
    # below this many rows an ug task takes one FP4 group, not ug_groups: a
    # small step's tasks end closer together. The outputs are the same to the
    # bit either way
    fine_ug_below = 4

    # ... and past one token tile up to this many, where every token's x is
    # resident (``moe.ug_x_resident``: the tasks read it in place, more of
    # them balance better)
    fine_ug_tiled_max = 22

    # ... and wherever ``ug_groups`` would leave a slot fewer ug tasks than
    # this: an expert's slice on a rank narrows as TP grows while the CTAs
    # streaming it do not, so fewer, larger tasks leave CTAs idle and each
    # task bound by one CTA's streaming rate
    min_ug_parts = 8

    @classmethod
    def ug_groups_at(cls, rows: int, tok_par: bool, inter: int) -> int:
        """An ug task's FP4 groups for a MoE of ``rows`` rows (``tok_par``: a
        token-parallel step's) whose experts are ``inter`` columns a rank: one
        below ``fine_ug_below``, where every token's x is resident up to
        ``fine_ug_tiled_max``, and where ``ug_groups`` would give a slot fewer
        than ``min_ug_parts`` tasks; else ``ug_groups``."""
        fine = (
            rows < cls.fine_ug_below
            or (k2b.ug_x_resident(rows, tok_par) and rows <= cls.fine_ug_tiled_max)
            or inter // (UG_PART * cls.ug_groups) < cls.min_ug_parts
        )
        return 1 if fine else cls.ug_groups

    # the index plane is FP4: K1 quantizes the indexer query for, and K2a
    # scores with, ``index_score_fp4``
    indexer_apart = False
    indexer_workspace = None
    index_fp4 = False
    index_layout = "fp8"

    def __init__(
        self, model, drafter, max_model_len: int, index_fp4: bool, outputs,
        sampling, draft_context: bool = True, *, standalone_indexer: bool = True,
        indexer_workspace=None,
    ) -> None:  # fmt: skip
        # the forward's output buffer; the step's staged (temperatures, top-p)
        # the mono LM head draws by, None where the owner verifies otherwise
        # (no head bound); whether the owner routes the draft's context write
        # here (``write_context``; else no launch bound for it)
        self.outputs, self.sampling = outputs, sampling
        self.draft_context = draft_context
        # the indexer's widest bound: a ratio-1 layer sees every position. No
        # token's bound may exceed it (positions stay below max_model_len): its
        # selection would never reach a final level nor publish IRDY
        self.index_bound_max = ip.cdiv(max_model_len, ip.CHUNK) * ip.CHUNK
        self.index_fp4 = index_fp4
        self.indexer_workspace = indexer_workspace
        config = get_current_atom_config()
        self.indexer_apart = standalone_indexer and indexer_enabled(
            index_fp4,
            config.tensor_parallel_size,
            dp_ranks=dp_attention_ranks(config) if config.enable_dp_attention else 0,
        )
        if self.indexer_apart and indexer_workspace is None:
            raise MonoUnsupported("standalone indexer requires its installed workspace")
        # under DP attention, the whole-layer widths fused (``_apart``)
        fused_dp = os.environ.get("ATOM_V41_INDEXER_DP_FUSED")
        self.fused_dp_rows = (
            None
            if fused_dp is None
            else frozenset(int(r) for r in fused_dp.split(",") if r.strip())
        )
        # the narrowest whole-layer step the indexer runs apart (``_apart``)
        self.apart_min = int(
            os.environ.get(
                "ATOM_V41_INDEXER_APART_MIN",
                INDEXER_APART_MIN_ROWS.get(config.tensor_parallel_size, 0),
            )
        )
        self.index_layout = (
            get_current_atom_config().index_cache_layout if index_fp4 else "fp8"
        )
        self._bind_agreed(lambda: self._bind(model, drafter))

    def _bind_agreed(self, bind) -> None:
        """``bind()`` on every rank, then, once every rank agreed it did, the
        collective peer buffer (``peer_layout``: the MoE's rows, every rank's
        under DP attention)."""
        group = self._group().cpu_group
        bind_agreed(bind, group)
        # a launch one rank serves alone waits for ever on the others' pushes
        for name in self.optional_launches:
            if not group_agree(getattr(self, name) is not None, group):
                setattr(self, name, None)
        if self.lm_head is not None:
            # its own peer buffer (served only without DP attention: the
            # group is the TP group)
            self.lm_head.open_peers(group, self.rank)
        plain = plain_layout(self.max_rows, len(self.selecting), self.tp)
        self.index_peer_offset = peer_bytes(self.max_rows * self.dp, self.moe_dims)
        world = self.tp if self.indexer_apart and self.index_fp4 and self.dp == 1 else 1
        ix_world = itp.kernel_world(world, self.max_rows, self.index_bound_max)
        ix_peer_bytes = (
            itp.layout_bytes(itp.peer_layout(self.max_rows, ix_world))
            if ix_world > 1
            else 0
        )
        ix_plain_bytes = (
            itp.layout_bytes(itp.plain_layout(self.max_rows)) if ix_world > 1 else 0
        )
        self.index_peer_plain = (
            self.index_peer_offset
            + ix_peer_bytes
            + FENCE_BYTES
            + sum(n for _, n in plain.values())
        )
        self.peers, self._finalizer = owned_peer_buffer(
            self,
            self.index_peer_offset + ix_peer_bytes,
            group,
            self.rank,
            self.moe_dims.ranks,
            self.scratch.device,
            plain_bytes=sum(n for _, n in plain.values()) + ix_plain_bytes,
        )
        self._place_index_outputs(plain)
        self._bind_embedding(group)
        self._full = {name: getattr(self, name) for name, _ in _ROW_BUFFERS}
        self.mailboxes = StepMailboxes(
            self.peers,
            self.scratch,
            *(buf for buf, _ in self._launch_scratch()),
            debug=self.debug,
        )
        self.widths = WidthBuilds(
            self._rows_build, self._row_kernels, group, "V4.1 mono",
            lean=self._lean_rows,
        )  # fmt: skip

    def _place_index_outputs(self, plain: dict) -> None:
        """Each selecting layer's pool rows (the attention's keys), the
        candidate blocks and the split rows' answers, in the peer buffer's
        never-zeroed part at one offset on every rank (``plain_layout``): a
        token-parallel step's indexer writes a row's into every rank's
        (``index_score._st_out``), a split row's answer goes to every rank's
        merge (``index_score._put_answer``)."""
        words = self.peers.plain.view(torch.int32)

        def region(name, *shape):
            off, n = plain[name]
            return words[off // 4 : (off + n) // 4].view(*shape)

        irow = region("irow", len(self.selecting), self.max_rows, ip.TOPK)
        # every layer sharing a selection shares its KV owner
        # (``index_score._selected_rows``)
        self.irow = dict(zip(self.selecting, irow))
        self.icand = region("icand", self.max_rows, ip.TOPK_BLOCKS)
        self.ixsel = region("ixsel", self.max_rows, self.tp, ip.TOPK, 2)

    def prepare(self, rows: int) -> bool:
        """Whether every rank holds the ``rows``-row kernels (``WidthBuilds``)."""
        return 0 < rows <= self.max_rows and self.widths.prepare(rows)

    def _bind(self, model, drafter) -> None:
        self.model = model
        self._bind_rank()
        self.layers = bind_model(model, self.dims, self.moe_tp)
        # without a drafter no layer taps its residual
        self.aux = (
            AuxTaps((), ())
            if drafter is None
            else bind_aux_taps(
                drafter,
                model.config.hidden_size,
                DeepseekV41DSpark._target_layer_input,
            )
        )
        taps = len(self.aux.buffers)
        # every layer's residual column-sharded (``_shard``), gathered by column
        # where a reader needs every column (``_gather_cols``: one
        # ``col_gather`` launch, the taps' planes included)
        self.shards = self.tp > 1 and self.dp == 1 and taps <= cg.MAX_TAPS
        for rope in (model.window_rope, model.global_rope):
            for table in (rope.cos_cache, rope.sin_cache):
                if table.dtype != torch.bfloat16 or table.shape[-1] != k1.HALF:
                    raise MonoUnsupported(
                        f"rope table {table.dtype} {tuple(table.shape)}"
                    )
        self.check = envs.ATOM_MONO_CHECK
        if self.check and self.dp > 1:
            # its K2b alone would wait for rows no K2a of this launch publishes
            raise MonoUnsupported("ATOM_MONO_CHECK under DP attention")
        # check mode compares K2a's and K2b's outputs: two launches
        self.split_k2 = self.check
        from_rows = LAYER_TOK_PAR_FROM if self._layer_capable() else TOK_PAR_FROM
        self.tok_par_from = from_rows.get(self.tp, self.max_rows + 1)
        # DP attention gathers no rows: a rank's step is its own
        if self.dp == 1 and not self._custom_gather_fits(
            (self.max_rows // self.tp, 1 + taps, k1.HIDDEN)
        ):
            logger.warning(
                "V4.1 mono: token parallel is off, its row gather has no custom "
                "all-gather (the NCCL one cannot be captured)"
            )
            self.tok_par_from = self.max_rows + 1
        self.debug = envs.ATOM_MONO_DEBUG
        tl_prefix = envs.ATOM_MONO_TIMELINE
        dev = torch.device("cuda", torch.cuda.current_device())
        # the layer kernel's (``_layer``) beside the two launches' of the layers
        # it does not serve
        post_points = (
            (("k2a", k2a.TL_POINTS), ("k2b", k2b.TL_POINTS))
            if self.check
            else (("k2", k2.TL_POINTS), ("layer", kl.TL_POINTS))
        )
        self.timelines = (
            {
                name: LayerTimeline(
                    f"{tl_prefix}_{name}", len(model.layers), points, self.rank, dev
                )
                for name, points in (("k1", k1.TL_POINTS), *post_points)
            }
            if tl_prefix
            else {}
        )
        self.timeline = bool(self.timelines)
        # the layers that select (FULL / REINDEX): each its selection buffer
        self.selecting = [
            spec.layer_id
            for spec, block in zip(model.topology, model.layers)
            if block.attn.indexer is not None
        ]
        if not self.check:
            # check mode runs the original compressor and head, the reference
            self.compressor = MonoCompressor.bind(
                model, self.max_rows, self.kv_fp8, dev
            )
            if self.dp == 1 and (verifiers := self._id_verifiers(dev)) is not None:
                # DP attention shards the head over the DP ranks instead; the
                # launch picks a verify's ids, none without a drafter
                self.lm_head = bind_lm_head(
                    model, self.tp, self.max_rows, verifiers, lambda: self.step_ids
                )
            self.engram = MonoEngram.bind(model, self.tp, self.max_rows, dev)
            if self.draft_context:
                self.draft_ctx = MonoDraftContext.bind(
                    _draft_of(drafter), self.tp, self.max_rows, dev
                )
        self.indexer_has_reindex = any(
            block.attn.indexer is not None and spec.candidate_source is not None
            for spec, block in zip(model.topology, model.layers)
        )
        self.indexer_full_ratio = (
            min(
                (
                    spec.ratio
                    for spec, block in zip(model.topology, model.layers)
                    if block.attn.indexer is not None
                    and spec.candidate_source is None
                    and not spec.produces_candidates
                ),
                default=None,
            )
            if self.index_fp4
            else None
        )
        self._allocate(model.config)

    def _id_verifiers(self, dev):
        """The head's verifies on its ids (``head_launch``), its draws by the
        step's staged sampling; None without a drafter or that sampling (its
        owner verifies otherwise)."""
        spec = get_current_atom_config().speculative_config
        if spec is None or self.sampling is None:
            return None
        temps, top_ps = self.sampling
        return IdVerifiers.from_spec(spec, dev, lambda: temps, lambda: top_ps)

    def index_query(self):
        """K1's indexer query as the original scorer takes it quantized: e4m3,
        or the FP4 (values, packed scales) of one-row sequences."""
        if not self.index_fp4:
            return self.iq
        rows = self.iq.shape[0]
        scales = self.iq_scale.view(rows, 1, 1, ip.DIM // 32, 16, QS_M_TILES)
        if self.index_layout == FP4_MFMA:
            # Debug/reference scorer only: K1 and K2 keep their query ABI.
            natural = scales[:, 0, 0, :, :, : ip.HEADS // 16].permute(0, 3, 2, 1)
            scales = natural.reshape(rows, 1, 32, 2, 2).permute(0, 4, 2, 3, 1)
            scales = scales.contiguous().view(rows, 1, 2, 32, ip.HEADS // 16)
        return (
            self.iq.view(rows, 1, *self.iq.shape[1:]),
            scales,
        )

    @staticmethod
    def _group():
        """The ranks one mono step spans: the TP group, or under DP attention
        (``config_refusal`` let DP > 1 through only there, at TP 1) the DP
        group, which the MoE is expert parallel over."""
        tp = get_tensor_model_parallel_world_size()
        dp = get_dp_group()
        return dp if tp == 1 and dp.world_size > 1 else get_tp_group()

    @property
    def kv_fp8(self) -> bool:
        """The pool's rows are MXFP8 (``V41PoolGeometry.kv_dtype`` fp8): the
        attention dequantizes them, K1 writes its window row so."""
        return get_current_atom_config().kv_cache_dtype == "fp8"

    def _bind_rank(self) -> None:
        """This rank, the TP size every build is for and DP attention's ranks,
        the MoE expert parallel or TP over them (``config_refusal`` refused the
        ones the kernels are not built for)."""
        self.tp = get_tensor_model_parallel_world_size()
        group = self._group()
        self.dp = group.world_size // self.tp
        ep = get_current_atom_config().enable_expert_parallel
        # ATOM's EP group: the experts over every TP and DP rank
        self.ep = self.tp * self.dp if ep else 1
        self.moe_tp = 1 if ep else self.dp
        self.rank = (
            group.rank_in_group if self.dp > 1 else get_tensor_model_parallel_rank()
        )
        # attention's and the shared expert's widths, and under expert parallel
        # the routed experts a rank holds; the MoE's (its widths, its ranks)
        self.dims = Dims(self.tp, self.ep)
        self.moe_dims = Dims(self.tp * self.moe_tp, self.ep, self.moe_tp > 1)
        # the MoE runs every rank's rows: its widest build bounds a rank's step
        self.max_rows = min(self.max_rows, MAX_MOE_ROWS // self.dp)

    def _custom_gather_fits(self, widest: tuple[int, ...]) -> bool:
        """Whether an all-gather of a rank's bf16 ``widest`` (the widest step's)
        takes aiter's custom one (``ATOM_USE_CUSTOM_ALL_GATHER``, the group's
        ``ca_comm`` and its size limit): the same on every rank."""
        if not envs.ATOM_USE_CUSTOM_ALL_GATHER:
            return False
        group = get_tp_group()
        ca = getattr(group.device_communicator, "ca_comm", None)
        if ca is None or ca.disabled:
            return False
        return bool(
            ca.should_custom_ag(
                torch.empty(widest, dtype=torch.bfloat16, device="meta")
            )
        )

    def _tok_par(self, s: int) -> bool:
        """Whether an s-row step runs token parallel (``tok_par_from``); never
        in check mode, which compares each kernel's whole rows, nor with K2
        split, whose separate K2b would read rows K2a's owner never gathered.
        DP attention owns its rows already (``LayerPostBuild.dp_ranks``)."""
        return (
            self.dp == 1
            and not self.check
            and not self.split_k2
            and s >= self.tok_par_from
            and s % self.tp == 0
        )

    def _shard(self, s: int) -> bool:
        """Whether an s-row step's seams fold a rank's columns (``shards``):
        not token parallel (rows split instead), nor in check mode, which
        compares each kernel's whole outputs, nor at a TP size whose slices a
        rank are not whole gate blocks (``attn_pre.seam_shardable``)."""
        return (
            self.shards
            and k1.seam_shardable(self.tp)
            and not self.split_k2
            and not self._tok_par(s)
        )

    def _own_rows(self, s: int) -> tuple[int, int]:
        """(first row, rows) of an s-row step this rank's indexer selects
        (``index_score._own_rows``)."""
        return own_rows(s, self.tp, self.rank) if self._tok_par(s) else (0, s)

    def _split_over(self, s: int) -> tuple[int, int]:
        """(ranks, this rank) an s-row step's FULL rows may split over
        (``index_plan.row_shares``): the TP group, or none where a rank selects
        its own rows (token parallel) or ranks are DP attention's."""
        if self._tok_par(s) or self.dp > 1:
            return 1, 0
        return self.tp, self.rank

    def _lean_rows(self, built: RowsBuild, spilled: list) -> RowsBuild | None:
        """``_lean_rows_staged``; where it has no leaner build, a width built
        with the NUMA table rebuilt without it (``_numa_off``): a K2 whose
        SGPR spill landed in scratch through the table's region bases (TP8,
        24 rows, indexer apart and sharded seams)."""
        lean = self._lean_rows_staged(built, spilled)
        if lean is not None:
            return lean
        key = built.post_key
        if key is None or not self._numa(key.tokens):
            return None
        if not hasattr(self, "_numa_off"):
            self._numa_off = set()
        self._numa_off.add(key.tokens)
        return self._rows_build(key.tokens)

    @staticmethod
    def _lean_rows_staged(built: RowsBuild, spilled: list) -> RowsBuild | None:
        """``WidthBuilds``' leaner build of a width whose spilled kernels are
        layer kernels or K2: without the layer kernels, those layers run K1
        and K2 apart (their builds are the width's anyway, ``_layer``); K2
        rebuilt with its split rows' answers staged (``staged_answer``). None
        where another kernel spilled, or K2 did in a build that splits no row
        (staging would rebuild the same kernel): the width is refused."""
        post, key = built.layer_post, built.post_key
        if post in spilled:
            if key is None or key.staged_answer or not key.index_split:
                return None
            key = replace(key, staged_answer=True)
            post = k2.build_layer_post(key)
        # the optional qlen6 REINDEX is dropped where it spilled (the ordinary
        # local indexer then runs those steps)
        q6 = built.indexer_q6_reindex
        q6_spilled = q6 is not None and q6 in spilled
        rest = [f for f in spilled if f is not built.layer_post and f is not q6]
        layers = {k: f for k, f in built.layers.items() if f not in rest}
        if len(built.layers) - len(layers) != len(rest):
            return None
        return replace(
            built,
            layers=layers,
            layer_post=post,
            post_key=key,
            indexer_q6_reindex=None if q6_spilled else q6,
        )

    def _layer_blocks(self) -> list:
        """(spec, block) of every layer this runner runs, in order (the
        draft's: its stages, ``DraftMonoRunner``)."""
        return list(zip(self.model.topology, self.model.layers))

    def _apart(self, s: int) -> bool:
        """Whether an s-row step runs the indexer apart (its own launch,
        ``indexer_apart``): under DP attention every width but the fused ones
        (``INDEXER_FUSED_DP_ROWS``), else from ``apart_min`` rows (narrower steps
        score in the layer kernels)."""
        if not self.indexer_apart:
            return False
        if self.dp > 1:
            fused = self.fused_dp_rows
            if fused is None:
                fused = INDEXER_FUSED_DP_ROWS.get(self.dp, ())
            return s not in fused
        return s >= self.apart_min

    def _layer_keys(self, s: int, numa: bool = True) -> list:
        """K1's build of every layer for an s-row step (``numa`` False: before
        the step's dual table, which these builds' layouts decide)."""
        # layer 0 starts from the embeddings and an Engram layer settles first:
        # neither seam has an owed post to fold
        return [
            k1.AttnPreBuild(
                tokens=s,
                fold=spec.layer_id != 0 and block.engram is None,
                embed_in=spec.layer_id == 0,
                feeds_index=spec.mode in _FEEDS_INDEX,
                indexer_apart=self._apart(s) and bool(self.index_bound_max),
                index_fp4=self.index_fp4,
                aux=spec.layer_id in self.aux.layer_ids,
                tp=self.tp,
                timeline=self.timeline,
                diag_off=self.diag_off,
                tok_par=self._tok_par(s),
                kv_fp8=self.kv_fp8,
                numa=self._numa(s) if numa else "",
                shard=self._shard(s),
            )
            for spec, block in zip(self.model.topology, self.model.layers)
        ]

    def _numa(self, s: int) -> str:
        """The s-row step's regions kept in two copies, one on each I/O die
        (``numa_plan``), in the dual area from ``numa_start``: none without
        one, nor token parallel (its seam regions per owner), DP attention
        (its routes in peer regions) or K2 split (K2b's scratch its own
        launch's)."""
        if self.numa_start < 0 or self._tok_par(s) or self.dp > 1 or self.split_k2:
            return ""
        if s in getattr(self, "_numa_off", ()):
            return ""
        return numa_table(self._numa_layouts(s), self.numa_start)[0]

    def _numa_layouts(self, s: int) -> tuple:
        """The s-row step's scratch layouts: K1's and K2's, and every layer
        kernel build of the step's (``_fused_builds``: an indexing or
        compressing one places its flags past a plain one's)."""
        fused = self._fused_builds(s, numa=False).values()
        return (
            k1.scratch_layout(s),
            k2.scratch_layout(self._post_key(s, False)),
            *(layout for build in fused for layout in kl.scratch_layouts(build)),
        )

    def _fused_builds(self, s: int, numa: bool = True) -> dict:
        """The layer kernel builds an s-row step runs, keyed (K1 key, the
        compressor's ratio): one a distinct layer that fuses (``_fuses``).
        ``numa`` False: before the step's dual table."""
        if not self._layer_serves(s):
            return {}
        return {
            (key, ratio): self._layer_build(s, key, numa, ratio)
            for (spec, block), key in zip(
                self._layer_blocks(), self._layer_keys(s, numa)
            )
            if self._fuses(s, spec, key, block)
            for ratio in (self._compress_ratio(spec, block),)
        }

    def _layer_capable(self) -> bool:
        """Whether the layer kernel (K1 and K2 in one launch) covers this
        runner's layers at some width: not under the check's split K2 or DP
        attention, where every layer runs K1 then K2."""
        return not (self.split_k2 or self.dp > 1)

    def _layer_serves(self, s: int) -> bool:
        """Whether an s-row step's layers may run as one launch (``_fuses``),
        token parallel or not."""
        return self._layer_capable()

    def _layer_build(self, s: int, pre, numa: bool = True, ratio: int = 0):
        """The layer kernel over K1 build ``pre`` at s rows: K2's build with
        the indexer where K1 feeds one, else without; ``ratio``: a compressing
        layer's compressor in the launch (``LayerBuild.compress_ratio``)."""
        post = self._post_key(s, numa)
        if not pre.feeds_index:
            post = replace(post, index_bound_max=0, index_fp4=False, index_mfma=False)
        if not ratio:
            return kl.LayerBuild(pre=pre, post=post)
        eps, k_eps = self.compressor.eps[ratio]
        return kl.LayerBuild(
            pre=pre, post=post, compress_ratio=ratio, compress_eps=eps,
            compress_k_eps=k_eps,
        )  # fmt: skip

    def _candidate_table(self, spec, step, cache) -> None:
        """After a candidate-producing layer (its K2a's indexer wrote
        ``icand``): the REINDEX layers' block table over its candidates."""
        if not spec.produces_candidates:
            return
        self.candidate_table = candidate_block_table(
            self.icand,
            step.block_tables,
            step.batch_ids,
            cache.geometry.index_blocks_per_page(spec.ratio),
            step.visible[spec.ratio],
            rows_per_block=ip.BLOCK_ROWS,
        )

    def _compress_ratio(self, spec, block) -> int:
        """The ratio a layer's compressor runs at inside its layer kernel, 0
        for a layer that compresses nothing (or one the launch does not
        serve: ``MonoCompressor.ratio_of``)."""
        if not spec.ratio or block.attn.compressor is None or self.compressor is None:
            return 0
        return self.compressor.ratio_of(spec.layer_id)

    def _fuses(self, s: int, spec, key, block) -> bool:
        """Whether a layer runs K1 and K2 as one launch (``kernels.layer``):
        nothing runs between its K1 and its K2 (its K1 folds the owed post or,
        layer 0 and an Engram layer, takes a settled residual) but a
        compressor the launch carries (``_compress_ratio``: a step it is not
        built for runs them apart, ``_layer``). A layer with an indexer runs
        its scorer in the launch (a candidate producer's table follows it,
        ``_candidate_table``); ``feeds_index`` without an indexer is a
        compressor's alone."""
        if self._apart(s) and key.feeds_index:
            return False
        compresses = bool(spec.ratio) and block.attn.compressor is not None
        indexes = block.attn.indexer is not None
        carried = (
            self._compress_ratio(spec, block) > 0
            # the compressor reads every row's normed
            and not self._tok_par(s)
        )
        return (
            self._layer_serves(s)
            and (not compresses or carried)
            and key.feeds_index == indexes
            and (not indexes or s < INDEX_LAYER_BELOW.get(self.tp, 0))
        )

    def _compress_key(self, s: int, key: cp.CompressBuild) -> cp.CompressBuild:
        """The s-row step's own compressor launch. With the indexer apart an
        indexing layer never runs as one launch; at a step where it otherwise
        would (``_fuses``), its compressor projects as that launch's does
        (``kl.layer_quarters``): the step's new entries round as there."""
        fused_index = (
            self._layer_serves(s)
            and not self._tok_par(s)
            and s < INDEX_LAYER_BELOW.get(self.tp, 0)
        )
        if self._apart(s) and fused_index:
            return kl.layer_quarters(key, s)
        return key

    def _post_key(self, s: int, numa: bool = True) -> k2.LayerPostBuild:
        return k2.LayerPostBuild(
            tokens=s,
            index_bound_max=0 if self._apart(s) else self.index_bound_max,
            index_fp4=self.index_fp4,
            index_mfma=self.index_layout == FP4_MFMA,
            experts=self.experts,
            topk=self.topk,
            tp=self.tp,
            timeline=self.timeline,
            diag_off=self.diag_off,
            # the MoE's rows decide it (every rank's under DP attention)
            ug_groups=self.ug_groups_at(
                s * self.dp, self._tok_par(s), self.moe_dims.inter_real
            ),
            tok_par=self._tok_par(s),
            ep=self.ep,
            moe_tp=self.moe_tp,
            kv_fp8=self.kv_fp8,
            numa=self._numa(s) if numa else "",
            shard=self._shard(s),
        )

    def _rows_build(self, s: int) -> RowsBuild:
        """The s-row step's kernels."""
        keys = self._layer_keys(s)
        launchers = {key: k1.build_attn_pre(key) for key in set(keys)}
        post_key = self._post_key(s)
        indexer = (
            ki.build_indexer(self._indexer_key(s))
            if self._apart(s) and self.index_bound_max
            else None
        )
        indexer_local = (
            ki.build_indexer(ib.reindex_build(self._indexer_key(s)))
            if indexer is not None and self.indexer_has_reindex
            else None
        )
        indexer_full = (
            ki.build_indexer(
                ib.full_build(self._indexer_key(s), self.indexer_full_ratio)
            )
            if indexer is not None and self.indexer_full_ratio is not None
            else None
        )
        indexers = {
            "indexer": indexer,
            "indexer_local": indexer_local,
            "indexer_full": indexer_full,
            "indexer_q6_reindex": (
                ki.build_indexer(self._q6_reindex_key(s))
                if indexer_local is not None and self._q6_reindex_width(s)
                else None
            ),
        }
        gathers = {
            state: cg.build_col_gather(key) for state, key in self._gathers(s).items()
        }
        if self.split_k2:
            key_a, key_b = post_key.halves()
            return RowsBuild(
                keys,
                launchers,
                attn_post=k2a.build_attn_post(key_a),
                moe=k2b.build_moe(key_b),
                gathers=gathers,
                **indexers,
            )
        # a compressing layer's build carries its compressor: keyed apart from
        # an index-only layer's of the same K1 key
        layers = {
            key: kl.build_layer(build) for key, build in self._fused_builds(s).items()
        }
        compress = (
            {}
            if self.compressor is None
            else {
                ratio: cp.build_compress(self._compress_key(s, key))
                for ratio, key in self.compressor.builds(s).items()
            }
        )
        return RowsBuild(
            keys,
            launchers,
            layer_post=k2.build_layer_post(post_key),
            post_key=post_key,
            **indexers,
            layers=layers,
            gathers=gathers,
            compress=compress,
            head=None if self.lm_head is None else self.lm_head.build(s),
            engram=self._engram_build(s),
            ctx=None if self.draft_ctx is None else self.draft_ctx.build(s),
        )

    def _bind_embedding(self, group) -> None:
        """The model's embedding as one gather from every rank's vocab shard
        (``PeerEmbedding``) where it is vocab-parallel over this runner's
        group (TP > 1, no DP attention) with bf16 rows; else, or where the
        ranks refuse the exchange, the module's own. Collective: every rank
        reaches it alike."""
        embed = getattr(self.model, "embed", None)
        if not (
            isinstance(embed, VocabParallelEmbedding)
            and embed.tp_size == self.tp > 1
            and self.dp == 1
            and embed.weight.dtype == torch.bfloat16
        ):
            return
        try:
            peer = shared_peer_embedding(embed, group)
        except MonoUnsupported as why:
            # every rank sees the same refusal (``PeerView`` gathers each
            # rank's): every rank keeps the module's embedding, mono serves on
            logger.warning("V4.1 mono: peer embedding off, the module's: %s", why)
            return
        self.embed_peer = peer

    def _embed(self, embed, ids: torch.Tensor) -> torch.Tensor:
        """``embed(ids)`` [tokens, hidden]: the peer gather into ``embedded``
        where bound (``_bind_embedding``), the same rows."""
        if self.embed_peer is None:
            return embed(ids)
        return self.embed_peer(ids, self.embedded[: ids.numel()])

    def _launch_scratch(self) -> list:
        """The bound launches' own flags, zeroed with the step's others:
        (buffer, its bytes at an s-row step) of the compressor and the draft
        context write."""
        out = []
        if self.compressor is not None:
            out.append((self.compressor.scratch, cp.scratch_bytes))
        if self.draft_ctx is not None:
            out.append((self.draft_ctx.scratch, partial(dc.scratch_bytes, tp=self.tp)))
        return out

    def write_context(self, taps, positions, cache, step) -> bool:
        """The draft's context KV of the step this runner just served, in
        one launch (``draft_ctx_launch``), True if it ran: its mailboxes are
        the step's (zeroed at its begin), so only right after that step."""
        if self.draft_ctx is None:
            return False
        build = self.widths[positions.numel()]
        return self.draft_ctx.launch(
            build.ctx, taps, positions, cache, step, self.peers.kernel_args()
        )

    def _gathers(self, s: int) -> dict:
        """An s-row step's column gathers (``_gather_cols``), none unsharded:
        the settle before an Engram layer, if any, and the step's end."""
        if not self._shard(s):
            return {}
        out = {
            cg.State.COLLAPSE: cg.ColGatherBuild(
                rows=s, taps=len(self.aux.buffers), state=cg.State.COLLAPSE, tp=self.tp
            )
        }
        if any(block.engram is not None for block in self.model.layers):
            out[cg.State.SETTLE] = cg.ColGatherBuild(
                rows=s, taps=0, state=cg.State.SETTLE, tp=self.tp
            )
        return out

    @staticmethod
    def _row_kernels(build: RowsBuild) -> list:
        """Every kernel of ``build``, each with its ABI."""
        kernels = [(launcher, k1.ABI) for launcher in build.launchers.values()]
        kernels += [
            (launcher, ib.ABI)
            for launcher in (
                build.indexer,
                build.indexer_local,
                build.indexer_full,
                build.indexer_q6_reindex,
            )
            if launcher is not None
        ]
        kernels += [(launcher, kl.ABI) for launcher in build.layers.values()]
        kernels += [(launcher, cg.ABI) for launcher in build.gathers.values()]
        kernels += [(launcher, cp.ABI) for launcher in build.compress.values()]
        if build.head is not None:
            kernels.append((build.head, lk.ABI))
        if build.engram is not None:
            kernels.append((build.engram, eg.ABI))
        if build.ctx is not None:
            kernels.append((build.ctx, dc.ABI))
        if build.layer_post is not None:
            return kernels + [(build.layer_post, k2.ABI)]
        return kernels + [(build.attn_post, k2a.ABI), (build.moe, k2b.ABI)]

    def _use_rows(self, s: int) -> None:
        """This step is s rows: its kernels, and every row buffer narrowed."""
        if not 0 < s <= self.max_rows:
            raise ValueError(f"{s} rows is not a step of this runner")
        self.build = self.widths[s]
        for name, dim in _ROW_BUFFERS:
            rows = s * self.dp if name in _MOE_ROW_BUFFERS else s
            setattr(self, name, _rows(self._full[name], dim, rows))

    def _allocate(self, config) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        s, hc, h = self.max_rows, config.hc_mult, config.hidden_size
        bf = torch.bfloat16
        # explicit dtypes: the runner is built inside a warmup forward, whose
        # default dtype is the model's (bf16)
        f32 = torch.float32

        def plain(*shape, dtype):
            return torch.empty(*shape, device=dev, dtype=dtype)

        def hand(*shape, dtype):
            """K1's output for K2: uncached under the layer kernel, whose readers
            on other XCDs must not hit a line an earlier step left in their L2."""
            if not self._layer_capable():
                return plain(*shape, dtype=dtype)
            n = math.prod(shape) * dtype.itemsize
            return uncached_bytes(-(-n // 16) * 16, dev)[:n].view(dtype).view(*shape)

        def shared(*shape, dtype):
            """Written and read across CTAs (and XCDs) within one launch: the
            standalone indexer's projections (its scorers on other XCDs must
            not hit a line an earlier layer left in their L2), else ``hand``."""
            if not self.indexer_apart:
                return hand(*shape, dtype=dtype)
            n = math.prod(shape) * dtype.itemsize
            return uncached_bytes(-(-n // 16) * 16, dev)[:n].view(dtype).view(*shape)

        def gates(alloc):
            return (
                alloc(1, s, hc, dtype=f32),  # pre
                alloc(1, s, hc, dtype=f32),  # post
                alloc(1, s, hc, hc, dtype=f32),  # comb
            )

        # each seam's residual and gates: the attention seam reads the FFN seam's
        # and the FFN seam the attention seam's, so one of each suffices
        self.res_attn = hand(1, s, hc, h, dtype=bf)
        self.res_ffn = plain(1, s, hc, h, dtype=bf)
        # layer 0's residual, its streams written from the embedding by its
        # seam (``AttnPreBuild.embed_in``)
        self.res_embed = hand(1, s, hc, h, dtype=bf)
        # the step's embedding rows (``PeerEmbedding``: one gather from every
        # rank's vocab shard), layer 0's input
        self.embedded = plain(s, h, dtype=bf)
        self.gates_attn, self.gates_ffn = gates(hand), gates(plain)
        # the layer kernel's window rows of this step (``kernels.layer``), laid
        # out as the pool's planes
        self.kvrow = (
            hand(kvrow_bytes(s, self.kv_fp8), dtype=torch.uint8)
            if self._layer_capable()
            else None
        )
        # the embedding's pre gates, constant: the first layer reads them
        self.pre_init = initial_pre_mix((1, s), hc, dev)
        self.ffn_normed = torch.empty(1, s * self.dp, h, device=dev, dtype=bf)
        # the FFN output, reduced: the next layer's owed post
        self.ffn_out = torch.empty(1, s, h, device=dev, dtype=bf)
        # the step's collapsed hidden state (``_gather_cols``, ``_gather_rows``)
        out = self.outputs
        self.hidden_out = (
            out[:s]
            if out is not None and out.dtype == bf and out.shape[1:] == (h,)
            else torch.empty(s, h, device=dev, dtype=bf)
        )
        self.q = torch.empty(1, s, self.dims.heads, k1.HEAD_DIM, device=dev, dtype=bf)
        self.normed = torch.empty(1, s, h, device=dev, dtype=bf)
        self.qr = torch.empty(1, s, k1.Q_RANK, device=dev, dtype=torch.float8_e4m3fn)
        self.qr_scale = torch.empty(
            1, s, k1.Q_RANK // 32, device=dev, dtype=torch.float8_e8m0fnu
        )
        self.ring_rel = torch.empty(s, device=dev, dtype=torch.int32)
        # each token's window metadata (``attention._keys``)
        self.key_meta = torch.empty(s, KMETA, device=dev, dtype=torch.int32)
        # the indexer: its logits and block maxima, each selecting layer's
        # selection, a zero bound for a layer without keys from a selection,
        # and each selection's bound this step (its pool rows and the candidate
        # blocks live in the peer buffer: ``_place_index_outputs``)
        width = self.index_bound_max
        self.ilog = torch.empty(s, width, device=dev, dtype=f32)
        self.ibmax = torch.empty(s, ip.blocks(width), device=dev, dtype=f32)
        # each selecting layer's lists' anchors in front of its selection
        # (``index_plan.anchor_bytes``, read and written by its K2a's selects
        # step after step; zero: a first step's windows miss)
        assert s <= ip.ANCHOR_ROWS, (s, ip.ANCHOR_ROWS)
        anchor_words = ip.anchor_bytes(width) // 4

        def selection():
            words = torch.zeros(
                anchor_words + s * ip.TOPK, device=dev, dtype=torch.int32
            )
            return words[anchor_words:].view(s, ip.TOPK)

        self.isel = {layer: selection() for layer in self.selecting}
        self.no_bound = torch.zeros(s, device=dev, dtype=torch.int32)
        # the FP4 score stage's FULL-layer tasks a ratio, then each row's share
        # (``index_plan.fill_shares``), each step's written by ``write_step_meta``
        self.walk_plans = (
            {
                ratio: torch.zeros(
                    # a fused width's shares past the tasks (every width apart:
                    # the tasks alone)
                    (
                        BLOCKS
                        if all(self._apart(w) for w in range(1, s + 1))
                        else BLOCKS + s
                    ),
                    4,
                    device=dev,
                    dtype=torch.int32,
                )
                for ratio in sorted(
                    {
                        spec.ratio
                        for spec, block in zip(self.model.topology, self.model.layers)
                        if block.attn.indexer is not None
                        and spec.candidate_source is None
                    }
                )
            }
            if self.index_fp4
            else {}
        )
        self.bounds = {}
        self.candidate_table = None
        # the indexer's query, its scales and the scaled head weights: e4m3 and
        # a scale a head, or E2M1 and E8M0s in the FP4 scorer's packed order
        # (its padding never written: zero, as ``pack_q_scales`` pads)
        # K1's hand-off to K2a's scorer: under the layer kernel within one launch
        # (``hand``)
        heads, dim = config.index_n_heads, config.index_head_dim
        if self.index_fp4:
            self.iq = shared(s, heads, dim // 2, dtype=torch.uint8)
            # the FP4 scales' padding is never written: zero
            self.iq_scale = shared(s, QS_BYTES, dtype=torch.uint8).zero_()
        else:
            self.iq = shared(s, heads, dim, dtype=torch.float8_e4m3fn)
            self.iq_scale = shared(s, heads, dtype=f32)
        self.iw = shared(s, heads, dtype=f32)
        workspace = self.indexer_workspace
        self.index_scratch = None if workspace is None else workspace.scratch
        self.local_index_scratch = (
            None if workspace is None else workspace.local_scratch
        )
        self.full_index_scratch = None if workspace is None else workspace.full_scratch
        self.ix_meta = torch.empty(s, 4, device=dev, dtype=torch.int32)

        self.diag_off = -1
        self.numa_start, self.numa_word = -1, 0
        # every width's: a narrower step's builds may place their regions
        # further out than the widest's (token parallel from some width on)
        nbytes = max(self._scratch_need(w) for w in range(1, s + 1))
        # a debug build's wait records: past every kernel's regions, cleared
        # with them every step
        if self.debug:
            self.diag_off = nbytes
            nbytes += DIAG_BYTES
        self._allocate_scratch(nbytes, dev)
        # each width's zeroing (``_zero_extents``), once the peer buffer exists
        self._extents = {}

    def _scratch_need(self, s: int) -> int:
        """The step scratch's regions an s-row step's kernels use."""
        post_key = self._post_key(s)
        key_a, key_b = post_key.halves()
        return max(
            k1.scratch_bytes(s),
            k2a.scratch_bytes(key_a),
            k2b.scratch_bytes(key_b),
            k2.scratch_bytes(post_key),
            # the layer kernel's hand-over flags past both, an indexing or
            # compressing build's past a plain one's
            *(kl.scratch_bytes(b) for b in self._fused_builds(s, numa=False).values()),
        )

    def _zero_extents(self, s: int):
        """What an s-row step zeroes (``StepMailboxes.begin_step``): the peer
        data and the scratch ranges its kernels' regions lie in -- every one a
        pair of this step may land in, none past them (a wider step zeroes its
        own wider ranges before it reads them)."""
        got = self._extents.get(s)
        if got is not None:
            return got
        align = lambda n: -(-n // ZERO_ALIGN) * ZERO_ALIGN
        base = self.scratch.data_ptr()
        # the debug words lie past every width's regions in the same scratch,
        # the queue words right before them: one range through them all
        # (``step_begin.MAX_SCRATCH`` ranges a step)
        end = (
            self.diag_off + DIAG_BYTES if self.diag_off >= 0 else self._scratch_need(s)
        )
        ranges = [(self.queue_words.data_ptr(), k2b.QUEUE_BYTES + align(end))]
        if self.numa_start >= 0 and self._numa(s):
            end = numa_table(self._numa_layouts(s), self.numa_start)[1]
            ranges.append((base + self.numa_start, align(end - self.numa_start)))
        for buf, nbytes in self._launch_scratch():
            ranges.append((buf.data_ptr(), align(nbytes(s))))
        peer = (
            self.peers.bytes.nbytes
            if self._apart(s)
            else max(
                peer_bytes(s * self.dp, self.moe_dims), peer_bytes(s, Dims(self.tp))
            )
        )
        got = self._extents[s] = (min(peer, self.peers.bytes.nbytes), ranges)
        return got

    def _allocate_scratch(self, nbytes: int, dev) -> None:
        """The step scratch: ``nbytes`` of regions, then the dual area every
        width's two-copy regions share (``_numa``), from a page boundary so that
        one calibration of it (``numa.scratch_word``) holds for every width.
        The word is each rank's own (its pages' homes), a kernel argument
        (``_tail_args``), not a build's constant: every rank and every start
        runs the same binaries. Right before the regions, the
        launches' queue words (``k2b.QUEUES``): outside every build's layout,
        which the step's layer builds lay out apart."""
        qbytes = k2b.QUEUE_BYTES
        start = -(-nbytes // NUMA_PAGE) * NUMA_PAGE
        self.numa_start = start
        widths = [w for w in range(1, self.max_rows + 1) if self._numa(w)]
        area = max(
            (numa_table(self._numa_layouts(w), start)[1] - start for w in widths),
            default=0,
        )
        if not area:
            self.numa_start = -1
            raw = uncached_bytes(qbytes + nbytes, dev)
            self.queue_words, self.scratch = raw[:qbytes], raw[qbytes:]
            return
        # a page more: the regions from the first page boundary past the
        # queue words
        raw = uncached_bytes(qbytes + start + area + NUMA_PAGE, dev)
        shift = qbytes + -(raw.data_ptr() + qbytes) % NUMA_PAGE
        self.queue_words = raw[shift - qbytes : shift]
        self.scratch = raw[shift : shift + start + area]
        self.numa_word = scratch_word(self.scratch[start:], area, "V4.1 mono")

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        model = self.model
        metadata = get_forward_context().attn_metadata
        cache, step = metadata.cache, metadata.step
        if cache.packed:
            raise MonoUnsupported("packed KV cache")
        rows = input_ids.numel()
        self._use_rows(rows)
        # the drafts the head's verdict checks (``head``)
        self.step_ids = input_ids
        self.mailboxes.begin_step(self._zero_extents(rows))
        hidden = self._embed(model.embed, input_ids).view(1, rows, -1)
        model.begin_forward(hidden, None)
        # Engram staging's side-stream all-gather spins on CUs until every
        # rank joins it: beside a kernel that needs every CU resident it
        # deadlocks, so it ends before the first one
        rows_staged = metadata.engram_embeddings
        if getattr(rows_staged, "stage", None) is not None:
            rows_staged.join()
        if self._apart(rows):
            index_key = self._indexer_key(rows)
            resets, split_resets = self._index_reset_buffers(index_key)
            write_indexer_meta(
                step,
                cache.geometry,
                cache.geometry.window(0, cache.num_pages),
                self.ring_rel,
                self.key_meta,
                self.walk_plans,
                (0, rows),
                resets,
                ix_meta=self.ix_meta if index_key.world > 1 else None,
                tp_world=index_key.world,
                tp_rank=self.rank if index_key.world > 1 else 0,
                split_reset_buffers=split_resets,
            )
        else:
            write_step_meta(
                step,
                cache.geometry,
                cache.geometry.window(0, cache.num_pages),
                self.ring_rel,
                self.key_meta,
                self.walk_plans,
                # a token-parallel step's indexer scores this rank's rows alone
                self._own_rows(rows),
                *self._split_over(rows),
            )
        # layer 0 reads the embedding as every stream (``embed_in``): the
        # state's residual is it, unexpanded, until layer 0's seam writes the
        # streams to ``res_embed``
        state = SinglePassHCState(hidden, self.pre_init)
        # a sharded layer (``_shard``) leaves only this rank's columns of the
        # residual and its output, and of its drafter tap; token parallel, only
        # its own rows of every column (gathered at the end)
        shards = self._shard(rows)
        sharded = False
        for spec, block, weights, key in zip(
            model.topology, model.layers, self.layers, self.build.keys
        ):
            rope = model.global_rope if spec.ratio else model.window_rope
            fuses = self._fuses(rows, spec, key, block)
            if block.engram is not None:
                state = self._engram(rows, spec, block, state, metadata, sharded)
            # this layer leaves its columns only, as every one past it
            sharded = shards
            if fuses and self._layer(
                spec, block, weights, key, state, cache, step, rope
            ):
                self._candidate_table(spec, step, cache)
                pre, post, comb = self.gates_ffn
                state = SinglePassHCState(self.res_ffn, pre, self.ffn_out, post, comb)
                continue
            residual, gates = self._front(spec, key, weights, state, cache, step, rope)
            if self.check:
                check_front(
                    self,
                    spec.layer_id,
                    block,
                    # the reference takes the expanded streams
                    (
                        SinglePassHCState.from_embeddings(
                            state.residual, model.config.hc_mult
                        )
                        if key.embed_in
                        else state
                    ),
                    rope,
                    cache,
                    step,
                    residual,
                    gates,
                )
            if block.attn.indexer is not None:
                if self.compressor is None or not self.compressor.launch(
                    self.build.compress, rows, spec, cache, step, rope, self.normed
                ):
                    block.attn._compress_batch(self.normed, cache, step, rope)
                if self.build.indexer is not None:
                    self._indexer(spec, block.attn, weights, cache, step, rope)
                if self.check:
                    if self.build.indexer is not None:
                        check_index_projections(self, block.attn, rope, cache, step)
                    # the original scorer, the reference the selection is held to
                    check_index_score(self, block.attn.indexer, cache, step)
            post = (spec, block, weights, residual, gates, step, cache, rope)
            if self.split_k2:
                self._attn_post(*post)
                if not self.check:
                    self._moe(spec.layer_id, weights)
            else:
                self._layer_post(*post)
            self._candidate_table(spec, step, cache)
            if self.check:
                if block.attn.indexer is not None:
                    check_selection(self, spec, step)
                # the original index build, for the reference attention alone
                keys = decode_keys(cache, spec, step)
                check_post(self, block, keys, residual, gates, rope, cache, step)
                self._moe(spec.layer_id, weights)
                check_moe(self, block)
            pre, post, comb = self.gates_ffn
            state = SinglePassHCState(self.res_ffn, pre, self.ffn_out, post, comb)
        if sharded:
            # every column of the hidden state and of the drafter's taps
            hidden = self._gather_cols(
                rows, state, cg.State.COLLAPSE, len(model.topology)
            )
        else:
            hidden = state.collapse()
        if self._tok_par(rows):
            hidden = self._gather_rows(hidden, rows)
        model.end_forward(hidden, None)
        self._raise_on_given_up_waits(rows)
        for timeline in self.timelines.values():
            timeline.step_done(rows)
        return hidden.squeeze(0)

    def _engram_rows(self, s: int):
        """(split, first row, rows) of an s-row step's Engram launch: a
        sharded step's every row on the rank's columns; a token-parallel
        step's own rows; at TP 1 every row; None under DP attention."""
        if self._shard(s):
            return True, 0, s
        if self._tok_par(s):
            t0, n = own_rows(s, self.tp, self.rank)
            return False, t0, n
        return (False, 0, s) if self.tp == 1 and self.dp == 1 else None

    def _engram_build(self, s: int):
        rows = None if self.engram is None else self._engram_rows(s)
        if rows is None:
            return None
        split, _, n = rows
        return self.engram.build(n, split)

    def _engram(self, rows, spec, block, state, metadata, sharded):
        """An Engram layer's gated residual (settled, owing nothing): one launch
        (``engram_launch``) where built, else the original on every column
        (gathered first where sharded)."""
        how = None if self.engram is None else self._engram_rows(rows)
        if how is not None and self.engram.launch(
            self.build.engram, spec.layer_id, state, metadata,
            self.peers.kernel_args(), t0=how[1],
        ):  # fmt: skip
            return SinglePassHCState(self.engram.gated(rows), state.pre_mix)
        if sharded:
            # the original reads the settled residual's every column
            state = self._gather_cols(rows, state, cg.State.SETTLE, spec.layer_id)
        state = state.settle()
        return SinglePassHCState(
            block.engram_forward(state.residual, None, None), state.pre_mix
        )

    def sample_token_ids(self, hidden: torch.Tensor):
        """The verify of a step of ``hidden``'s rows (``forward``'s, eager or
        replayed), the final norm and LM head in one launch
        (``MonoLmHead.launch``) of that width's build: (output ids, spec
        status); None where the width has no head launch."""
        head = self.widths[hidden.shape[0]].head
        if head is None or not hidden.is_contiguous():
            return None
        return self.lm_head.launch(head, hidden)

    def _gather_rows(self, hidden, rows):
        """A token-parallel step's every row from its owner: the collapsed
        hidden state and the drafter's taps, one all-gather (each rank holds
        its own tokens' rows only)."""
        n = rows // self.tp
        lo = self.rank * n
        taps = [buf[lo : lo + n] for buf in self.aux.buffers]
        mine = torch.stack([hidden[0, lo : lo + n], *taps], dim=1)
        every = get_tp_group().all_gather(mine, use_custom=True, dim=0)
        for k, buf in enumerate(self.aux.buffers):
            buf[:rows].copy_(every[:, k + 1])
        return self.hidden_out[:rows].copy_(every[:, 0]).unsqueeze(0)

    def _gather_cols(self, rows, state, mode, call):
        """A sharded step's every column from its owner (``_shard``: a rank's
        layers write their own columns only), one ``col_gather`` launch on
        ``state`` (which owes its post): ``SETTLE`` -> the state settled in
        place (an Engram layer's input); ``COLLAPSE`` -> the step's collapsed
        hidden state [1, rows, dim], the drafter's taps gathered with it.
        ``call``: this gather's place in the step (its pairs' tag)."""
        p = torch.Tensor.data_ptr
        peers = self.peers.kernel_args()
        args = {
            "res": p(state.residual), "sub": p(state.pending),
            "post": p(state.post_mix), "comb": p(state.combination),
            "pre": p(state.pre_mix), "out": p(self.hidden_out), "call": call,
            "sym": peers["sym"], "peers": peers["peers"], "rank": peers["rank"],
        }  # fmt: skip
        taps = self.aux.buffers if mode == cg.State.COLLAPSE else ()
        for k, name in enumerate(cg.TAPS):
            args[name] = p(taps[k]) if k < len(taps) else 0
        _run_compiled(
            self.build.gathers[mode], *cg.ABI.pack(args), torch.cuda.current_stream()
        )
        if mode == cg.State.SETTLE:
            return SinglePassHCState(state.residual, state.pre_mix)
        return self.hidden_out[:rows].unsqueeze(0)

    def _front(self, spec, key, weights, state, cache, step, rope):
        """K1 -> (the residual after the owed post, the seam's (pre, post, comb));
        the query, the window row and the indexer's inputs land in this runner's
        buffers."""
        layer_id = spec.layer_id
        args, res_out, gates = self._front_args(
            layer_id, key, weights, state, cache, step, rope
        )
        # an indexer layer's bounds: its indexer stages run on a step that
        # scores a row (``index_query.step_queried``)
        bound = self._selection_bound(spec, step) if key.feeds_index else self.no_bound
        args["ibound"] = bound.data_ptr()
        args.update(self._tail_args())
        args["layer"] = layer_id
        args["tl"] = self._timeline_ptr("k1", layer_id)
        # the caller's stream: a FlyDSL launcher left to its default submits on the
        # NULL stream, outside a graph capture
        _run_compiled(
            self.build.launchers[key], *k1.ABI.pack(args), torch.cuda.current_stream()
        )
        return res_out, gates

    def _layer(self, spec, block, weights, key, state, cache, step, rope) -> bool:
        """K1 and K2 in one launch (``kernels.layer``), a compressing layer's
        compressor between them; K2's outputs as ``_layer_post``'s. False (and
        nothing run) where the width has no such build (it spilled:
        ``_lean_rows``) or this step is one the compressor is not built for
        (``MonoCompressor.layer_args``): the caller runs them apart."""
        layer_id = spec.layer_id
        ratio = self._compress_ratio(spec, block)
        launcher = self.build.layers.get((key, ratio))
        if launcher is None:
            return False
        cargs = {name: 0 for name in kl.COMPRESS_ARGS}
        if ratio:
            cargs = self.compressor.layer_args(key.tokens, spec, cache, step, rope)
            if cargs is None:
                return False
        own, residual, gates = self._front_args(
            layer_id, key, weights, state, cache, step, rope
        )
        args = {f"k1_{name}": value for name, value in own.items()}
        args.update(
            self._attn_post_args(
                spec, block, weights, residual, gates, step, cache, rope
            )
        )
        args.update(self._moe_args(weights))
        args.update(self._tail_args())
        args["kvrow"] = self.kvrow.data_ptr()
        args.update(cargs)
        args["layer"] = layer_id
        args["post_layer"] = POST_TAG0 + layer_id
        args["moe_layer"] = MOE_TAG0 + layer_id
        args["queue_words"] = self._queue_words(layer_id)
        args["tl"] = self._timeline_ptr("layer", layer_id)
        _run_compiled(
            launcher,
            *kl.ABI.pack(args),
            torch.cuda.current_stream(),
        )
        return True

    def _front_args(self, layer_id, key, weights, state, cache, step, rope):
        """K1's own arguments (its ABI up to the shared tail) -> (them, the
        residual it writes, its gates)."""
        if (state.pending is not None) != key.fold:
            raise MonoUnsupported(f"layer {layer_id}: owed post is not as built")
        if key.embed_in:
            res_out = self.res_embed
        else:
            res_out = self.res_attn if key.fold else state.residual
        pre, post, comb = self.gates_attn
        aux = self.aux.buffers[self.aux.layer_ids.index(layer_id)] if key.aux else None
        p = torch.Tensor.data_ptr
        fold = key.fold
        args = {
            "res_in": p(state.residual), "pend": p(state.pending) if fold else 0,
            "post_in": p(state.post_mix) if fold else 0,
            "comb_in": p(state.combination) if fold else 0, "pre_in": p(state.pre_mix),
            "hc_fn": p(weights["hc_attn_fn"]), "hc_scale": p(weights["hc_attn_scale"]),
            "hc_base": p(weights["hc_attn_base"]),
            "attn_w": p(weights["attn_norm.weight"]),
            "wqkv": p(weights["attn.wqkv_a.weight"]),
            "wqkv_s": p(weights["attn.wqkv_a.weight_scale"]),
            "qn_w": p(weights["attn.q_norm.weight"]),
            "kvn_w": p(weights["attn.kv_norm.weight"]),
            "wqb": p(weights["attn.wq_b.weight"]),
            "wqb_s": p(weights["attn.wq_b.weight_scale"]),
            "cos": p(rope.cos_cache), "sin": p(rope.sin_cache),
            "pos": p(self._rope_positions(cache, step)),
            "ring": p(cache.ring_view(layer_id)[0]) if cache.kv_fp8 else p(cache.pool),
            "ring_scale": p(cache.ring_view(layer_id)[1]) if cache.kv_fp8 else 0,
            "ring_rows": p(self.ring_rel),
            "ring_off": cache.geometry.window(layer_id, cache.num_pages).ring_start,
            "res_out": p(res_out), "post_out": p(post), "comb_out": p(comb),
            "pre_out": p(pre), "q_out": p(self.q), "normed": p(self.normed),
            "qr_out": p(self.qr), "qrs_out": p(self.qr_scale),
            "aux": 0 if aux is None else p(aux),
        }  # fmt: skip
        args.update(self._index_projection_args(key, weights))
        return args, res_out, (pre, post, comb)

    def _index_projection_args(self, key, weights) -> dict:
        """K1's indexer projections: FULL / REINDEX builds only."""
        names = ("iq_w", "iq_ws", "iw_w", "iq_out", "iqs_out", "iw_out")
        if not key.feeds_index:
            return dict.fromkeys(names, 0)
        p = torch.Tensor.data_ptr
        return {
            "iq_w": p(weights["attn.indexer.wq_b.weight"]),
            "iq_ws": p(weights["attn.indexer.wq_b.weight_scale"]),
            "iw_w": p(weights["attn.indexer.weights_proj.weight"]),
            "iq_out": p(self.iq), "iqs_out": p(self.iq_scale),
            "iw_out": p(self.iw),
        }  # fmt: skip

    def _layer_post(self, spec, block, weights, residual, gates, step, cache, rope):
        """K2: K2a's work, then K2b's, in one launch."""
        layer_id = spec.layer_id
        args = k2.ABI.pack({
            **self._attn_post_args(spec, block, weights, residual, gates, step, cache, rope),
            **self._moe_args(weights),
            **self._tail_args(),
            "layer": POST_TAG0 + layer_id, "moe_layer": MOE_TAG0 + layer_id,
            "queue_words": self._queue_words(layer_id),
            "tl": self._timeline_ptr("k2", layer_id),
        })  # fmt: skip
        _run_compiled(self.build.layer_post, *args, torch.cuda.current_stream())

    def _attn_post(self, spec, block, weights, residual, gates, step, cache, rope):
        """K2a: the decode sparse attention over this layer's keys (its class's
        ``key_meta``, the selection of its top-k owner, the window), the output
        projections and their all-reduce, folded into the residual by the FFN
        seam -> ``res_ffn``, the FFN gates, ``ffn_normed``."""
        layer_id = spec.layer_id
        args = k2a.ABI.pack({
            **self._attn_post_args(spec, block, weights, residual, gates, step, cache, rope),
            **self._tail_args(),
            # its own tags: K1's regions of this layer share the scratch
            "layer": POST_TAG0 + layer_id,
            "tl": self._timeline_ptr("k2a", layer_id),
        })  # fmt: skip
        _run_compiled(self.build.attn_post, *args, torch.cuda.current_stream())

    def _tail_args(self) -> dict:
        """The layer launches' shared tail: the step scratch, its dual area's
        calibration word (``numa_word``: this rank's, measured at run time,
        so no build depends on it), the peer buffer."""
        p = torch.Tensor.data_ptr
        return {
            "scratch": p(self.scratch),
            "numa_word": self.numa_word,
            **self.peers.kernel_args(),
        }

    def _queue_words(self, layer_id: int) -> int:
        """Layer ``layer_id``'s K2b queue words (``k2b.queue_offset``)."""
        return self.queue_words.data_ptr() + k2b.queue_offset(MOE_TAG0 + layer_id)

    def _attn_post_args(self, spec, block, weights, residual, gates, step, cache, rope):
        """K2a's own arguments."""
        layer_id = spec.layer_id
        p = torch.Tensor.data_ptr
        pre, post, comb = gates
        pre_out, post_out, comb_out = self.gates_ffn
        attn = block.attn
        geometry = cache.geometry
        meta = self.key_meta
        index = self._selection_args(spec, attn, cache, step)
        owner = spec.topk_owner if spec.ratio else None
        return {
            **index,
            "q": p(self.q),
            "pool": p(cache.main_view(spec.kv_owner)[0]) if cache.kv_fp8 else p(cache.pool),
            "pool_scale": p(cache.main_view(spec.kv_owner)[1]) if cache.kv_fp8 else 0,
            "window": p(cache.ring_view(layer_id)[0]) if cache.kv_fp8 else 0,
            "window_scale": p(cache.ring_view(layer_id)[1]) if cache.kv_fp8 else 0,
            # a layer without a selection reads a dummy row it never uses
            "sel": p(meta if owner is None else self.irow[owner]),
            "topk": 1 if owner is None else ip.TOPK,
            "sbound": p(self.no_bound if owner is None else self.bounds[owner]),
            # a window layer's keys are all ring rows: it reads no block table
            "kmeta": p(meta),
            "table": p(step.block_tables) if spec.ratio else p(meta),
            "rows_per_page": geometry.rows_per_page(spec.ratio or 1),
            "page_rows": geometry.rows_per_page(spec.ratio or 1) if cache.kv_fp8 else geometry.page_bytes // geometry.row_bytes,
            "main_off": geometry.main_offset(spec.kv_owner) if spec.ratio else 0,
            "ring_off": cache.main_view(spec.kv_owner)[0].shape[0] if cache.kv_fp8 else geometry.window(layer_id, cache.num_pages).ring_start,
            "ring_slots": geometry.window(layer_id, cache.num_pages).ring_slots,
            "sink": p(attn.attn_sink),
            "qk_scale": f32_bits(attn.softmax_scale * LOG2E),
            "pos": p(self._rope_positions(cache, step)),
            "cos": p(rope.cos_cache), "sin": p(rope.sin_cache),
            "woa": p(weights["attn.wo_a.weight"]),
            "woa_s": p(weights["attn.wo_a.weight_scale"]),
            "wob": p(weights["attn.wo_b.weight"]),
            "wob_s": p(weights["attn.wo_b.weight_scale"]),
            "res_in": p(residual), "post_in": p(post), "comb_in": p(comb),
            "pre_in": p(pre), "hc_fn": p(weights["hc_ffn_fn"]),
            "hc_scale": p(weights["hc_ffn_scale"]), "hc_base": p(weights["hc_ffn_base"]),
            "ffn_w": p(weights["ffn_norm.weight"]), "res_out": p(self.res_ffn),
            "post_out": p(post_out), "comb_out": p(comb_out), "pre_out": p(pre_out),
            "normed": p(self.ffn_normed),
        }  # fmt: skip

    def _moe(self, layer_id, weights) -> None:
        """K2b: router, routed and shared experts and their all-reduce ->
        ``ffn_out``."""
        key_a, _ = self._post_key(self.ffn_normed.shape[1]).halves()
        args = k2b.ABI.pack({
            "x": self.ffn_normed.data_ptr(), **self._moe_args(weights),
            **self._tail_args(), "layer": MOE_TAG0 + layer_id,
            "queue_words": self._queue_words(layer_id),
            "tl": self._timeline_ptr("k2b", layer_id),
            # where the merged launch's layout puts K2b's regions
            "scratch": self.scratch.data_ptr() + k2.moe_base(key_a),
        })  # fmt: skip
        _run_compiled(self.build.moe, *args, torch.cuda.current_stream())

    def _moe_args(self, weights) -> dict:
        """K2b's own arguments but its input."""
        p = torch.Tensor.data_ptr
        return {
            "gate_w": p(weights["ffn.gate.weight"]),
            "bias": p(weights["ffn.gate.e_score_correction_bias"]),
            "w13": p(weights["ffn.experts.w13_weight"]),
            "w13_s": p(weights["ffn.experts.w13_weight_scale"]),
            "w2": p(weights["ffn.experts.w2_weight"]),
            "w2_s": p(weights["ffn.experts.w2_weight_scale"]),
            "sgu": p(weights["ffn.shared_experts.gate_up_proj.weight"]),
            "sgu_s": p(weights["ffn.shared_experts.gate_up_proj.weight_scale"]),
            "sw2": p(weights["ffn.shared_experts.w2.weight"]),
            "sw2_s": p(weights["ffn.shared_experts.w2.weight_scale"]),
            "out": p(self.ffn_out),
        }  # fmt: skip

    def _raise_on_given_up_waits(self, rows: int) -> None:
        """A debug build's eager step: raise with every mailbox wait that gave up
        (a graph replay runs no Python: run it with ``--enforce-eager``)."""
        if not self.debug or torch.cuda.is_current_stream_capturing():
            return
        regions = {
            *k1.scratch_layout(rows),
            *k2.scratch_layout(self._post_key(rows)),
        }
        diag = self.scratch[self.diag_off : self.diag_off + DIAG_BYTES]
        waits = given_up_waits(diag, kernel_debug.region_names(regions))
        raise_if_given_up("V4.1 mono", self.rank, rows, waits, self.mailboxes)

    def _rope_positions(self, cache, step) -> torch.Tensor:
        """Each row's position for RoPE (int64 [S])."""
        return cache.rope_positions(step)

    def _timeline_ptr(self, kernel, layer_id) -> int:
        timeline = self.timelines.get(kernel)
        return timeline.ptr(layer_id) if timeline is not None else 0

    def _selection_bound(self, spec, step) -> torch.Tensor:
        """A selecting layer's column bound a row (K2a's ``ibound``, which K1's
        indexer stages read too): its candidates' on a REINDEX layer, else the
        step's visible rows at its ratio."""
        if spec.candidate_source is not None:
            return self.candidate_table[1]
        return step.visible[spec.ratio]

    def _selection_args(self, spec, attn, cache, step) -> dict:
        """K2a's indexer arguments: a selecting layer's scorer inputs, its bound
        (the one ``index_plan`` derives every cell from, recorded for the layers
        that reuse its selection) and outputs; dummies elsewhere."""
        p = torch.Tensor.data_ptr
        dummy = p(self.no_bound)
        args = {
            "iact": 0, "iq": dummy, "iw": dummy, "plane": dummy, "iqs": dummy,
            "pscale": dummy, "iplan": dummy, "itab": dummy,
            "itab_stride": 0, "itab_len": 1, "ibatch": dummy, "ishift": 0,
            "ibound": dummy, "ilog": p(self.ilog),
            "lstride": self.ilog.shape[1], "isel": dummy, "icand": dummy, "ilift": 0,
            "iprod": 0, "ibmax": p(self.ibmax), "bstride": self.ibmax.shape[1],
            "icout": dummy, "irow": dummy, "ixsel": dummy,
        }  # fmt: skip
        if attn.indexer is None:
            return args
        reindex = spec.candidate_source is not None
        shift = 0
        bound = self._selection_bound(spec, step)
        if reindex:
            table = self.candidate_table[0]
        elif self.index_fp4:
            # the request's PAGE table, an entry 2 ** shift pages of the plane
            per_page = cache.geometry.index_blocks_per_page(spec.ratio)
            assert per_page & (per_page - 1) == 0, per_page
            shift = per_page.bit_length() - 1
            table = step.block_tables
        else:
            table = cache.unit_tiles(step, spec.ratio)
        batch_ids = step.batch_ids
        assert batch_ids.dtype == torch.int32 and batch_ids.stride(0) == 1
        self.bounds[spec.layer_id] = bound
        units = cache.index_units[spec.kv_owner]
        if self.index_fp4 and units.layout != self.index_layout:
            raise ValueError("V4.1 Mono index build and cache layouts differ")
        if self.index_fp4:
            args.update({
                "iqs": p(self.iq_scale), "pscale": p(units.scales),
                "iplan": dummy if reindex else p(self.walk_plans[spec.ratio]),
            })  # fmt: skip
        args.update({
            "iact": 1, "iq": p(self.iq), "iw": p(self.iw),
            "plane": p(units.values), "itab": p(table),
            "itab_stride": table.stride(0), "itab_len": table.shape[1],
            "ibatch": p(batch_ids), "ishift": shift,
            "ibound": p(bound), "isel": p(self.isel[spec.layer_id]),
            "icand": p(self.icand), "ilift": int(reindex),
            "iprod": int(spec.produces_candidates), "icout": p(self.icand),
            "irow": p(self.irow[spec.layer_id]), "ixsel": p(self.ixsel),
        })  # fmt: skip
        return args

    def _index_reset_buffers(self, key):
        """Only synchronization flags need clearing between indexer steps."""
        resets, split_resets = [], []
        builds = [
            (key, self.index_scratch),
            (ib.reindex_build(key), self.local_index_scratch),
        ]
        if self.full_index_scratch is not None:
            builds.append(
                (ib.full_build(key, self.indexer_full_ratio), self.full_index_scratch)
            )
        for build, scratch in builds:
            if scratch is None:
                continue
            for name, (off, size) in ib.scratch_layout(build).items():
                if name == "ix_rowhist":
                    split_resets.append(scratch[off : off + size].view(torch.int32))
                elif (
                    name in ("qdone", "qready", "isf", "irdy", "ix_fenced")
                    or "ready" in name
                ):
                    resets.append(scratch[off : off + size].view(torch.int32))
        return tuple(resets), tuple(split_resets)

    def _indexer(self, spec, attn, weights, cache, step, rope):
        """The standalone indexer writes the selection before K2 consumes it."""
        p = torch.Tensor.data_ptr
        selection = self._selection_args(spec, attn, cache, step)
        selection.pop("iact")
        selection.pop("ixsel")
        geometry = cache.geometry
        local = (
            spec.candidate_source is not None and self.build.indexer_local is not None
        )
        full = (
            spec.candidate_source is None
            and not spec.produces_candidates
            and self.build.indexer_full is not None
        )
        scratch = (
            self.local_index_scratch
            if local
            else self.full_index_scratch if full else self.index_scratch
        )
        args = ib.ABI.pack(
            {
                **selection,
                "hidden": p(self.normed),
                "qr": p(self.qr),
                "qr_scale": p(self.qr_scale),
                "iq_w": p(weights["attn.indexer.wq_b.weight"]),
                "iq_ws": p(weights["attn.indexer.wq_b.weight_scale"]),
                "iw_w": p(weights["attn.indexer.weights_proj.weight"]),
                "pos": p(self._rope_positions(cache, step)),
                "cos": p(rope.cos_cache),
                "sin": p(rope.sin_cache),
                "kmeta": p(self.key_meta),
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
                "peers": self.peers.addresses.data_ptr(),
                "rank": self.rank,
                "ix_meta": p(self.ix_meta),
                "step_state": 0,
                "step_fence": 0,
                # every row of the build live: no clamp
                "irows": LIVE_ALL,
            }
        )
        q6 = (
            local
            and not spec.produces_candidates
            and step.max_q_len == 6
            and self.build.indexer_q6_reindex is not None
            and self._q6_reindex_width(self.build.post_key.tokens)
        )
        launcher = (
            self.build.indexer_q6_reindex
            if q6
            else (
                self.build.indexer_local
                if local
                else self.build.indexer_full if full else self.build.indexer
            )
        )
        _run_compiled(launcher, *args, torch.cuda.current_stream())

    def _q6_reindex_width(self, rows):
        """Only ordinary TP4 token-parallel target widths; host also checks qlen6."""
        return (
            self.indexer_apart
            and self.index_fp4
            and self.index_layout == FP4_MFMA
            and self.dp == 1
            and self.tp == 4
            and self.ep == self.moe_tp == 1
            and rows in (24, 48)
            and self._tok_par(rows)
            and not (self.split_k2 or self.check or self.debug)
        )

    def _q6_reindex_key(self, rows):
        if not self._q6_reindex_width(rows):
            raise ValueError("unsupported qlen6 REINDEX row-owner width")
        return replace(
            ib.reindex_build(self._indexer_key(rows)),
            q6_row_world=self.tp,
            q6_output_ready=peer_offsets(rows, Dims(self.tp))["irdy"],
        )

    def _indexer_key(self, rows):
        world = self.tp if self.indexer_apart and self.index_fp4 and self.dp == 1 else 1
        world = itp.kernel_world(world, rows, self.index_bound_max)
        return ib.IndexerBuild(
            rows,
            self.index_bound_max,
            self.index_fp4,
            self.index_layout == FP4_MFMA,
            world=world,
            peer_offset=getattr(self, "index_peer_offset", 0) if world > 1 else 0,
            peer_plain=getattr(self, "index_peer_plain", 0) if world > 1 else 0,
            hidden_size=HIDDEN,
            query_rank=Q_RANK,
        )
