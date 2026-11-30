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
import struct
from dataclasses import dataclass, field, replace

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
from atom.model_ops.eplb import add_eplb_commit_listener
from atom.model_ops.peer_embedding import shared_peer_embedding
from atom.model_ops.v4_kernels.paged_decode import LOG2E
from atom.model_ops.verify_ids import IdVerifiers
from atom.models.deepseek_v41.dspark import DeepseekV41DSpark
from atom.models.deepseek_v41.mono import build_plan
from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.check import (
    check_front,
    check_index_score,
    check_moe,
    check_post,
    check_selection,
    decode_keys,
)
from atom.models.deepseek_v41.mono.compress_launch import MonoCompressor
from atom.models.deepseek_v41.mono.draft_ctx_launch import MonoDraftContext
from atom.models.deepseek_v41.mono.engram_launch import MonoEngram
from atom.models.deepseek_v41.mono.eplb_gate import bind_eplb_gates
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
from atom.models.deepseek_v41.mono.kernels.dims import Dims, kvrow_bytes
from atom.models.deepseek_v41.mono.kernels.index_query import (
    QS_BYTES,
    QS_M_TILES,
)
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    EPOCH_AT,
    MOE_TAG0,
    POST_TAG0,
    peer_bytes,
    plain_layout,
)
from atom.models.deepseek_v41.mono.step_meta import KMETA, write_step_meta
from atom.models.deepseek_v41.mono.weights import (
    bind_model,
    experts_on_mega,
    refuse_mixed_moe,
    refuse_unsorted_experts,
)
from atom.mono.lm_head import kernel as lk
from atom.mono.plan.execution import BLOCKS
from atom.mono.plan.layout import NUMA_PAGE
from atom.mono.plan.shard import own_rows
from atom.mono.runtime.aux_taps import AuxTaps, aux_tap_layer_ids, bind_aux_taps
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.debug import DIAG_BYTES, given_up_waits, raise_if_given_up
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.mailboxes import StepMailboxes
from atom.mono.runtime.numa import scratch_word
from atom.mono.runtime.step_begin import ZERO_ALIGN
from atom.mono.runtime.timeline import LayerTimeline
from atom.mono.runtime.uncached import uncached_bytes
from atom.mono.runtime.widths import WidthBuilds
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# the step's row buffers, allocated for the widest step (``_allocate``,
# ``_place_index_outputs``) and narrowed to a step's rows (``_use_rows``): each
# with its row dim
_ROW_BUFFERS = (
    ("res_embed", 1), ("embedded", 0), ("pre_init", 1), ("res_attn", 1), ("res_ffn", 1),
    ("gates_attn", 1), ("gates_ffn", 1),
    ("ffn_normed", 1), ("ffn_out", 1), ("q", 1), ("normed", 1), ("qr", 1),
    ("qr_scale", 1), ("ring_rel", 0), ("key_meta", 0), ("ilog", 0), ("ibmax", 0),
    ("isel", 0), ("irow", 0), ("icand", 0), ("no_bound", 0), ("iq", 0),
    ("iq_scale", 0), ("iw", 0),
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
    """The kernels of an S-row step: K1's and K2's build a layer and their
    launchers (or, with ``check``, K2a and K2b apart)."""

    keys: list
    launchers: dict
    # K2's build a layer (``StepPlan.stage_post_keys``)
    post_keys: list = field(default_factory=list)
    # K2 build -> its launcher (``_lean_rows`` may rebuild one)
    layer_posts: dict = field(default_factory=dict)
    attn_post: object = None
    moe: object = None
    # (K1 key, compressor ratio, K2 key) -> the layer kernel of K1 and K2 in
    # one launch (``StepPlan.fused_builds``)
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

    A step is up to the runner's ``plan`` (``build_plan.StepPlan``)
    ``max_rows`` rows, whatever requests they belong to (a row's window comes
    from its own batch id, ``write_step_meta``); the buffers hold the widest
    and every width has its own kernel builds, keyed by the plan. The plan and
    where RoPE positions come from are the target's here;
    ``draft_runner.DraftMonoRunner`` sets its own."""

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

    def __init__(
        self, model, drafter, plan: build_plan.StepPlan, outputs, sampling,
        draft_context: bool = True,
    ) -> None:  # fmt: skip
        # the deployment's plan (``target_plan``); the forward's output buffer;
        # the step's staged (temperatures, top-p) the mono LM head draws by,
        # None where the owner verifies otherwise (no head bound); whether the
        # owner routes the draft's context write here (``write_context``; else
        # no launch bound for it)
        self.plan = plan
        self.outputs, self.sampling = outputs, sampling
        self.draft_context = draft_context
        self._bind_agreed(lambda: self._bind(model, drafter))
        if self._eplb_follow is not None:
            # every rank serves: a refused bind leaves no listener behind
            add_eplb_commit_listener(self._eplb_follow)

    @property
    def index_fp4(self) -> bool:
        """The index plane is FP4: K1 quantizes the indexer query for, and K2a
        scores with, ``index_score_fp4``."""
        return self.plan.index_fp4

    @property
    def index_layout(self) -> str:
        return self.plan.index_layout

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
        plain = plain_layout(self.plan.max_rows, len(self.selecting), self.tp)
        self.peers, self._finalizer = owned_peer_buffer(
            self,
            peer_bytes(self.plan.peer_key(self.plan.max_rows)),
            group,
            self.rank,
            self.moe_dims.ranks,
            self.scratch.device,
            plain_bytes=sum(n for _, n in plain.values()),
        )
        self._place_index_outputs(plain)
        self._bind_embedding(group)
        # the draft's first K1 reads the peer gather's rows where it is bound
        # (``embed_in``); no scratch layout depends on it
        self.plan = replace(self.plan, embed_peer=self.embed_peer is not None)
        self._full = {name: getattr(self, name) for name, _ in _ROW_BUFFERS}
        self.mailboxes = StepMailboxes(
            self.peers,
            self.scratch,
            *self._launch_scratch(),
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

        rows = self.plan.max_rows
        irow = region("irow", len(self.selecting), rows, ip.TOPK)
        # every layer sharing a selection shares its KV owner
        # (``index_score._selected_rows``)
        self.irow = dict(zip(self.selecting, irow))
        self.icand = region("icand", rows, ip.TOPK_BLOCKS)
        self.ixsel = region("ixsel", rows, self.tp, ip.TOPK, 2)

    def prepare(self, rows: int) -> bool:
        """Whether every rank holds the ``rows``-row kernels (``WidthBuilds``)."""
        return 0 < rows <= self.plan.max_rows and self.widths.prepare(rows)

    def _bind(self, model, drafter) -> None:
        self.model = model
        self._bind_rank()
        refuse_mixed_moe(model.layers)
        refuse_unsorted_experts(model.config.n_routed_experts)
        self.layers, self._eplb_follow = bind_eplb_gates(
            bind_model(model, self.dims, self.moe_tp)
        )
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
        for rope in (model.window_rope, model.global_rope):
            for table in (rope.cos_cache, rope.sin_cache):
                if table.dtype != torch.bfloat16 or table.shape[-1] != k1.HALF:
                    raise MonoUnsupported(
                        f"rope table {table.dtype} {tuple(table.shape)}"
                    )
        self.check, self.debug = self.plan.check, self.plan.debug
        if self.check and self.dp > 1:
            # its K2b alone would wait for rows no K2a of this launch publishes
            raise MonoUnsupported("ATOM_MONO_CHECK under DP attention")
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
        # the layers that select (FULL / REINDEX): each its selection buffer
        self.selecting = [
            spec.layer_id
            for spec, block in zip(model.topology, model.layers)
            if block.attn.indexer is not None
        ]
        rows = self.plan.max_rows
        if not self.check:
            # check mode runs the original compressor and head, the reference
            self.compressor = MonoCompressor.bind(model, rows, self.kv_fp8, dev)
            if self.dp == 1 and (verifiers := self._id_verifiers(dev)) is not None:
                # DP attention shards the head over the DP ranks instead; the
                # launch picks a verify's ids, none without a drafter
                self.lm_head = bind_lm_head(
                    model, self.tp, rows, verifiers, lambda: self.step_ids
                )
            self.engram = MonoEngram.bind(model, self.tp, rows, dev)
            if self.draft_context:
                self.draft_ctx = MonoDraftContext.bind(
                    _draft_of(drafter), self.tp, self.ep, self.moe_tp, rows, dev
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
        return self.plan.kv_fp8

    def _bind_rank(self) -> None:
        """This rank, and the plan's TP size, DP attention's ranks and the MoE
        expert parallel or TP over them."""
        plan = self.plan
        self.tp, self.dp, self.ep, self.moe_tp = plan.tp, plan.dp, plan.ep, plan.moe_tp
        self.rank = (
            self._group().rank_in_group
            if self.dp > 1
            else get_tensor_model_parallel_rank()
        )
        # attention's and the shared expert's widths, and under expert parallel
        # the routed experts a rank holds; the MoE's (its widths, its ranks)
        self.dims = Dims(self.tp, self.ep)
        self.moe_dims = plan.moe_dims

    def _own_rows(self, s: int) -> tuple[int, int]:
        """(first row, rows) of an s-row step this rank's indexer selects
        (``index_score._own_rows``)."""
        return own_rows(s, self.tp, self.rank) if self.plan.tok_par(s) else (0, s)

    def _split_over(self, s: int) -> tuple[int, int]:
        """(ranks, this rank) an s-row step's FULL rows may split over
        (``index_plan.row_shares``): the TP group, or none where a rank selects
        its own rows (token parallel) or ranks are DP attention's."""
        if self.plan.tok_par(s) or self.dp > 1:
            return 1, 0
        return self.tp, self.rank

    @staticmethod
    def _lean_rows(built: RowsBuild, spilled: list) -> RowsBuild | None:
        """``WidthBuilds``' leaner build of a width whose spilled kernels are
        layer kernels or K2s: without the layer kernels, those layers run K1
        and K2 apart (their builds are the width's anyway, ``_layer``); a K2
        rebuilt with its split rows' answers staged (``staged_answer``). None
        where another kernel spilled, or a K2 did in a build that splits no
        row (staging would rebuild the same kernel): the width is refused."""
        posts = dict(built.layer_posts)
        for key, post in built.layer_posts.items():
            if post in spilled:
                if key.staged_answer or not key.index_split:
                    return None
                posts[key] = k2.build_layer_post(replace(key, staged_answer=True))
        rest = [f for f in spilled if f not in built.layer_posts.values()]
        layers = {k: f for k, f in built.layers.items() if f not in rest}
        if len(built.layers) - len(layers) != len(rest):
            return None
        return replace(built, layers=layers, layer_posts=posts)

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

    def _rows_build(self, s: int) -> RowsBuild:
        """The s-row step's kernels (``plan``'s builds)."""
        keys = self.plan.layer_keys(s)
        launchers = {key: k1.build_attn_pre(key) for key in set(keys)}
        post_key = self.plan.post_key(s)
        post_keys = self.plan.stage_post_keys(s)
        self.peers.check_ranks(post_key.peer_ranks, f"V4.1 mono {s}-row build")
        gathers = {
            state: cg.build_col_gather(key)
            for state, key in self.plan.col_gathers(s).items()
        }
        if self.plan.split_k2:
            key_a, key_b = post_key.halves()
            return RowsBuild(
                keys,
                launchers,
                post_keys=post_keys,
                attn_post=k2a.build_attn_post(key_a),
                moe=k2b.build_moe(key_b),
                gathers=gathers,
            )
        # a compressing layer's build carries its compressor: keyed apart from
        # an index-only layer's of the same K1 key; a layer's K2 apart from
        # another K2's over the same K1
        layers = {
            (*key, post): kl.build_layer(build)
            for post in dict.fromkeys(post_keys)
            for key, build in self.plan.fused_builds(s, post=post).items()
        }
        compress = (
            {}
            if self.compressor is None
            else {
                ratio: cp.build_compress(key)
                for ratio, key in self.compressor.builds(s).items()
            }
        )
        return RowsBuild(
            keys,
            launchers,
            post_keys=post_keys,
            layer_posts={key: k2.build_layer_post(key) for key in set(post_keys)},
            layers=layers,
            gathers=gathers,
            compress=compress,
            head=None if self.lm_head is None else self.lm_head.build(s),
            engram=self._engram_build(s),
            ctx=(
                None
                if self.draft_ctx is None
                else self.draft_ctx.build(s, self.plan.pushes_taps(s))
            ),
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
        """The bound launches' own flag buffers, zeroed with the step's
        others: the compressor's and the draft context write's."""
        launches = (self.compressor, self.draft_ctx)
        return [launch.scratch for launch in launches if launch is not None]

    def write_context(self, taps, positions, cache, step) -> bool:
        """The draft's context KV of the step this runner just served, in
        one launch (``draft_ctx_launch``), True if it ran: its mailboxes are
        the step's (zeroed at its begin), so only right after that step.
        False leaves it to the draft, from the tap buffers: a sharded step's
        taps are landed there first (``_land_taps``)."""
        rows = positions.numel()
        build = self.widths[rows]
        if self.draft_ctx is not None and self.draft_ctx.launch(
            build.ctx, taps, positions, cache, step, self.peers.kernel_args()
        ):
            return True
        if self.plan.pushes_taps(rows):
            self._land_taps()
        return False

    @staticmethod
    def _row_kernels(build: RowsBuild) -> list:
        """Every kernel of ``build``, each with its ABI."""
        kernels = [(launcher, k1.ABI) for launcher in build.launchers.values()]
        kernels += [(launcher, kl.ABI) for launcher in build.layers.values()]
        kernels += [(launcher, cg.ABI) for launcher in build.gathers.values()]
        kernels += [(launcher, cp.ABI) for launcher in build.compress.values()]
        if build.head is not None:
            kernels.append((build.head, lk.ABI))
        if build.engram is not None:
            kernels.append((build.engram, eg.ABI))
        if build.ctx is not None:
            kernels.append((build.ctx, dc.ABI))
        if build.layer_posts:
            return kernels + [
                (launcher, k2.ABI) for launcher in build.layer_posts.values()
            ]
        return kernels + [(build.attn_post, k2a.ABI), (build.moe, k2b.ABI)]

    def _use_rows(self, s: int) -> None:
        """This step is s rows: its kernels, and every row buffer narrowed."""
        if not 0 < s <= self.plan.max_rows:
            raise ValueError(f"{s} rows is not a step of this runner")
        self.build = self.widths[s]
        for name, dim in _ROW_BUFFERS:
            rows = s * self.dp if name in _MOE_ROW_BUFFERS else s
            setattr(self, name, _rows(self._full[name], dim, rows))

    def _allocate(self, config) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        s, hc, h = self.plan.max_rows, config.hc_mult, config.hidden_size
        bf = torch.bfloat16
        # explicit dtypes: the runner is built inside a warmup forward, whose
        # default dtype is the model's (bf16)
        f32 = torch.float32

        def plain(*shape, dtype):
            return torch.empty(*shape, device=dev, dtype=dtype)

        def hand(*shape, dtype):
            """A hand-off its writer's launch reads (K1's output for K2):
            uncached under the layer kernel, whose readers on other XCDs must
            not hit a line an earlier step left in their L2."""
            if not self.plan.layer_capable():
                return plain(*shape, dtype=dtype)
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
        # the FFN seam's: uncached where a launch reads them past their writer
        # (``StepPlan.ffn_state_in_launch``)
        ffn = hand if self.plan.ffn_state_in_launch else plain
        self.res_attn = hand(1, s, hc, h, dtype=bf)
        self.res_ffn = ffn(1, s, hc, h, dtype=bf)
        # layer 0's residual, its streams written from the embedding by its
        # seam (``AttnPreBuild.embed_in``)
        self.res_embed = hand(1, s, hc, h, dtype=bf)
        # the step's embedding rows (``PeerEmbedding``: one gather from every
        # rank's vocab shard), layer 0's input
        self.embedded = plain(s, h, dtype=bf)
        self.gates_attn, self.gates_ffn = gates(hand), gates(ffn)
        # the layer kernel's window rows of this step (``kernels.layer``), laid
        # out as the pool's planes
        self.kvrow = (
            hand(kvrow_bytes(s, self.kv_fp8), dtype=torch.uint8)
            if self.plan.layer_capable()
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
        width = self.plan.index_bound_max
        self.ilog = torch.empty(s, width, device=dev, dtype=f32)
        self.ibmax = torch.empty(s, ip.blocks(width), device=dev, dtype=f32)
        self.isel = {
            layer: torch.empty(s, ip.TOPK, device=dev, dtype=torch.int32)
            for layer in self.selecting
        }
        self.no_bound = torch.zeros(s, device=dev, dtype=torch.int32)
        # the FP4 score stage's FULL-layer tasks a ratio, then each row's share
        # (``index_plan.fill_shares``), each step's written by ``write_step_meta``
        self.walk_plans = (
            {
                ratio: torch.zeros(BLOCKS + s, 4, device=dev, dtype=torch.int32)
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
            self.iq = hand(s, heads, dim // 2, dtype=torch.uint8)
            # the FP4 scales' padding is never written: zero
            self.iq_scale = hand(s, QS_BYTES, dtype=torch.uint8).zero_()
        else:
            self.iq = hand(s, heads, dim, dtype=torch.float8_e4m3fn)
            self.iq_scale = hand(s, heads, dtype=f32)
        self.iw = hand(s, heads, dtype=f32)
        # a debug build's wait records past every kernel's regions, cleared
        # with them every step, then the dual area
        self.plan = self.plan.with_scratch_placed()
        self.numa_word = 0
        self._allocate_scratch(dev)
        # each width's step clear (``_step_clear``), once the peer buffer exists
        self._clears = {}

    def _step_clear(self, s: int):
        """``StepMailboxes.begin_step``'s (extents, epoch) for an s-row step.
        The mailboxes' tags carry the step's epoch (``peer_layout.step_epoch``),
        so the extents are zeroed only where the epoch wraps: every buffer
        whole, since a pair any width left would pass for that width's at the
        epoch's next turn. Every step, the words no tag guards
        (``StepPlan.every_step_clear``)."""
        got = self._clears.get(s)
        if got is not None:
            return got
        align = lambda n: -(-n // ZERO_ALIGN) * ZERO_ALIGN
        # the queue words right before the scratch (its dual area included):
        # one allocation (``_allocate_scratch``)
        assert (
            self.queue_words.data_ptr() + self.queue_words.nbytes
            == self.scratch.data_ptr()
        )
        whole = [
            (
                self.queue_words.data_ptr(),
                align(self.queue_words.nbytes + self.scratch.nbytes),
            )
        ]
        whole += [(buf.data_ptr(), align(buf.nbytes)) for buf in self._launch_scratch()]
        at = {
            "queue": self.queue_words.data_ptr(),
            "diag": self.scratch.data_ptr() + self.plan.diag_off,
        }
        if self.compressor is not None:
            # (check mode runs the original compressor: its plan asks none)
            at["compress"] = self.compressor.scratch.data_ptr()
        every = [
            (at[name], align(nbytes))
            for name, nbytes in self.plan.every_step_clear(s).items()
        ]
        extents = (self.peers.bytes.nbytes, whole)
        got = self._clears[s] = (extents, (EPOCH_AT, every))
        return got

    def _allocate_scratch(self, dev) -> None:
        """The step scratch as the plan places it
        (``StepPlan.with_scratch_placed``): its regions, then the dual area
        every width's two-copy regions share from a page boundary, which one
        calibration of it (``numa.scratch_word``) holds for every width. The
        word is each rank's own (its pages' homes), a kernel argument
        (``_tail_args``), not a build's constant: every rank and every start
        runs the same binaries. Right before the regions, the
        launches' queue words (``k2b.QUEUES``): outside every build's layout,
        which the step's layer builds lay out apart."""
        qbytes = k2b.QUEUE_BYTES
        start, area = self.plan.numa_start, self.plan.numa_area
        if start < 0:
            raw = uncached_bytes(qbytes + self.plan.scratch_bytes, dev)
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
        self.mailboxes.begin_step(*self._step_clear(rows))
        hidden = self._embed(model.embed, input_ids).view(1, rows, -1)
        model.begin_forward(hidden, None)
        # Engram staging's side-stream all-gather spins on CUs until every
        # rank joins it: beside a kernel that needs every CU resident it
        # deadlocks, so it ends before the first one
        rows_staged = metadata.engram_embeddings
        if getattr(rows_staged, "stage", None) is not None:
            rows_staged.join()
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
        # a sharded layer (``StepPlan.shard``) leaves only this rank's columns
        # of the residual and its output, and of its drafter tap; token
        # parallel, only its own rows of every column (gathered at the end)
        shards = self.plan.shard(rows)
        sharded = False
        for spec, block, shape, weights, key, k2_key in zip(
            model.topology, model.layers, self.plan.layers, self.layers,
            self.build.keys, self.build.post_keys,
        ):  # fmt: skip
            rope = model.global_rope if spec.ratio else model.window_rope
            fuses = self.plan.fuses(rows, shape, key)
            if block.engram is not None:
                state = self._engram(rows, spec, block, state, metadata, sharded)
            # this layer leaves its columns only, as every one past it
            sharded = shards
            if fuses and self._layer(
                spec, block, weights, key, k2_key, shape.compress_ratio, state,
                cache, step, rope,
            ):  # fmt: skip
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
                if self.check:
                    # the original scorer, the reference the selection is held to
                    check_index_score(self, block.attn.indexer, cache, step)
            post = (spec, block, weights, residual, gates, step, cache, rope)
            if self.plan.split_k2:
                self._attn_post(*post)
                if not self.check:
                    self._moe(spec.layer_id, weights)
            else:
                self._layer_post(*post, k2_key)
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
        hidden = self._collapsed(rows, state, len(model.topology))
        if self.plan.tok_par(rows):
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
        if self.plan.shard(s):
            return True, 0, s
        if self.plan.tok_par(s):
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

    def _collapsed(self, rows, state, call):
        """``state`` (which owes its post) collapsed: [1, rows, dim], every
        column from its owner where the step is sharded (``_gather_cols``;
        the drafter's taps its tap layers pushed, ``StepPlan.pushes_taps``)."""
        if self.plan.shard(rows):
            return self._gather_cols(rows, state, cg.State.COLLAPSE, call)
        return state.collapse()

    def _gather_cols(self, rows, state, mode, call):
        """A sharded step's every column from its owner (``StepPlan.shard``: a rank's
        layers write their own columns only), one ``col_gather`` launch on
        ``state`` (which owes its post): ``SETTLE`` -> the state settled in
        place (an Engram layer's input); ``COLLAPSE`` -> the step's collapsed
        hidden state [1, rows, dim].
        ``call``: this gather's place in the step (its pairs' tag)."""
        p = torch.Tensor.data_ptr
        args = {
            "res": p(state.residual), "sub": p(state.pending),
            "post": p(state.post_mix), "comb": p(state.combination),
            "pre": p(state.pre_mix), "out": p(self.hidden_out), "call": call,
        }  # fmt: skip
        self._run_gather(mode, args)
        if mode == cg.State.SETTLE:
            return SinglePassHCState(state.residual, state.pre_mix)
        return self.hidden_out[:rows].unsqueeze(0)

    def _land_taps(self) -> None:
        """A sharded step's DSpark taps, every column, from TAPG (where the
        tap layers' seams put them) into the drafter's buffers: one
        ``col_gather`` launch (``State.NONE``)."""
        p = torch.Tensor.data_ptr
        taps = self.aux.buffers
        args = {name: p(taps[k]) for k, name in enumerate(cg.TAPS[: len(taps)])}
        self._run_gather(cg.State.NONE, args)

    def _run_gather(self, mode, args) -> None:
        """The step's ``mode`` gather on ``args`` (the rest of ``cg.ABI``
        zero, the peer buffer's own)."""
        peers = self.peers.kernel_args()
        args = {name: args.get(name, 0) for name in cg.ABI.names} | {
            "sym": peers["sym"], "peers": peers["peers"], "rank": peers["rank"],
        }  # fmt: skip
        _run_compiled(
            self.build.gathers[mode], *cg.ABI.pack(args), torch.cuda.current_stream()
        )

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

    def _layer(
        self, spec, block, weights, key, k2_key, ratio, state, cache, step, rope
    ) -> bool:
        """K1 build ``key`` and K2 build ``k2_key`` in one launch
        (``kernels.layer``), a compressing layer's compressor at ``ratio``
        between them (``LayerShape.compress_ratio``); K2's outputs as
        ``_layer_post``'s, the MegaMoE after it where the build's MoE is
        (``experts_mega``). False (and nothing run) where the width has no
        such build (it spilled: ``_lean_rows``) or this step is one the
        compressor is not built for (``MonoCompressor.layer_args``): the
        caller runs them apart."""
        layer_id = spec.layer_id
        launcher = self.build.layers.get((key, ratio, k2_key))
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
        args["queue_words"] = self._queue_words(layer_id)
        args["tl"] = self._timeline_ptr("layer", layer_id)
        _run_compiled(
            launcher,
            *kl.ABI.pack(args),
            torch.cuda.current_stream(),
        )
        if k2_key.experts_mega:
            self._mega_ffn(block, k2_key)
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

    def _layer_post(
        self, spec, block, weights, residual, gates, step, cache, rope, k2_key
    ):  # fmt: skip
        """K2 build ``k2_key``: K2a's work, then K2b's, in one launch."""
        layer_id = spec.layer_id
        attn_args = self._attn_post_args(
            spec, block, weights, residual, gates, step, cache, rope
        )
        args = k2.ABI.pack(
            attn_args
            | self._moe_args(weights)
            | self._tail_args()
            | {
                "layer": POST_TAG0 + layer_id,
                "queue_words": self._queue_words(layer_id),
                "tl": self._timeline_ptr("k2", layer_id),
            }
        )
        launcher = self.build.layer_posts[k2_key]
        _run_compiled(launcher, *args, torch.cuda.current_stream())
        if k2_key.experts_mega:
            self._mega_ffn(block, k2_key)

    def _mega_ffn(self, block, k2_key) -> None:
        """``experts_mega``: the original path's MoE (router, shared expert,
        aiter MegaMoE) on this rank's rows of K2 build ``k2_key``'s
        ``ffn_normed`` -> ``ffn_out``."""
        s = k2_key.tokens
        rows = self.ffn_normed.view(-1, self.ffn_normed.shape[-1])
        own = rows[self.rank * s : (self.rank + 1) * s]
        self.ffn_out.view(-1, own.shape[-1])[:s].copy_(block.ffn(own))

    def _attn_post(self, spec, block, weights, residual, gates, step, cache, rope):
        """K2a: the decode sparse attention over this layer's keys (its class's
        ``key_meta``, the selection of its top-k owner, the window), the output
        projections and their all-reduce, folded into the residual by the FFN
        seam -> ``res_ffn``, the FFN gates, ``ffn_normed``."""
        layer_id = spec.layer_id
        attn_args = self._attn_post_args(
            spec, block, weights, residual, gates, step, cache, rope
        )
        args = k2a.ABI.pack(
            attn_args
            | self._tail_args()
            | {
                # its own tags: K1's regions of this layer share the scratch
                "layer": POST_TAG0 + layer_id,
                "tl": self._timeline_ptr("k2a", layer_id),
            }
        )
        _run_compiled(self.build.attn_post, *args, torch.cuda.current_stream())

    def _tail_args(self) -> dict:
        """The layer launches' shared tail: the step scratch, its dual area's
        calibration word (``numa_word``: this rank's, measured at run time,
        so no build depends on it), the peer buffer."""
        p = torch.Tensor.data_ptr
        return {
            "scratch": p(self.scratch),
            "numa_word": self.numa_word,
        } | self.peers.kernel_args()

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
        args = index | {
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
        k2a.check_kv_planes(args, owner is not None, cache.kv_fp8)
        return args

    def _moe(self, layer_id, weights) -> None:
        """K2b: router, routed and shared experts and their all-reduce ->
        ``ffn_out``."""
        layout = k2.scratch_layout(self.plan.post_key(self.ffn_normed.shape[1]))
        args = k2b.ABI.pack(
            {"x": self.ffn_normed.data_ptr()}
            | self._moe_args(weights)
            | self._tail_args()
            | {
                "layer": MOE_TAG0 + layer_id,
                "queue_words": self._queue_words(layer_id),
                "tl": self._timeline_ptr("k2b", layer_id),
                # where the merged launch's layout puts K2b's regions: past XRDY
                "scratch": self.scratch.data_ptr() + sum(layout["xrdy"]),
            }
        )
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
        regions = {*k1.scratch_layout(rows)}
        for key in self.plan.stage_post_keys(rows):
            regions.update(k2.scratch_layout(key))
        diag_off = self.plan.diag_off
        diag = self.scratch[diag_off : diag_off + DIAG_BYTES]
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


def deploy_ranks() -> tuple[int, int]:
    """(the TP size every build is for, DP attention's ranks: 1 without it):
    the group one mono step spans (``V41MonoDecodeRunner._group``)."""
    tp = get_tensor_model_parallel_world_size()
    return tp, V41MonoDecodeRunner._group().world_size // tp


def custom_gather_fits(widest: tuple[int, ...]) -> bool:
    """Whether an all-gather of a rank's bf16 ``widest`` (the widest step's)
    takes aiter's custom one (``ATOM_USE_CUSTOM_ALL_GATHER``, the group's
    ``ca_comm`` and its size limit): the same on every rank."""
    if not envs.ATOM_USE_CUSTOM_ALL_GATHER:
        return False
    ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if ca is None or ca.disabled:
        return False
    return bool(
        ca.should_custom_ag(torch.empty(widest, dtype=torch.bfloat16, device="meta"))
    )


def target_plan(model, drafter, atom_config) -> build_plan.StepPlan:
    """The target runner's plan (``build_plan.of_target``) of the loaded
    ``model``: the engine config's deployment, the routed experts' backend
    (``experts_on_mega``), the DSpark taps ``drafter`` arms (none without
    one), and a token-parallel step's row gather off where the custom
    all-gather does not take the widest step's rows. A derivation only: what
    the runner refuses it refuses when it binds (``_bind``)."""
    tp, dp = deploy_ranks()
    aux_ids = () if drafter is None else aux_tap_layer_ids(drafter)
    index_fp4 = atom_config.index_cache_dtype == "fp4"
    deploy = build_plan.Deploy(
        tp=tp,
        dp=dp,
        ep_on=atom_config.enable_expert_parallel,
        mega=experts_on_mega(model.layers),
        kv_fp8=atom_config.kv_cache_dtype == "fp8",
        index_fp4=index_fp4,
        index_layout=atom_config.index_cache_layout if index_fp4 else "fp8",
        max_model_len=atom_config.max_model_len,
        aux_ids=tuple(aux_ids),
        check=envs.ATOM_MONO_CHECK,
        timeline=bool(envs.ATOM_MONO_TIMELINE),
        debug=envs.ATOM_MONO_DEBUG,
    )
    plan = build_plan.of_target(model, deploy)
    # DP attention gathers no rows: a rank's step is its own
    widest = (plan.max_rows // tp, 1 + len(aux_ids), k1.HIDDEN)
    if dp > 1 or custom_gather_fits(widest):
        return plan
    logger.warning(
        "V4.1 mono: token parallel is off, its row gather has no custom "
        "all-gather (the NCCL one cannot be captured)"
    )
    return build_plan.of_target(model, replace(deploy, custom_gather=False))
