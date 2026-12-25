# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every V4.1 mono build key a deployment runs, from its layers' shapes and
its parameters alone (``StepPlan``; a step's every build ``kernels``, each
one the forward launches by its own key method): the runner's (``runner``,
``draft_runner``) from the loaded model, a harness's or a compile-only
sweep's from the HF config -- both through the same derivation, so the keys
they build are the same.

A plan is made from a model (``of_target`` / ``of_draft``: the topology and
the compressors' norms as the loaded modules hold them) or from its HF text
config (``of_target_config`` / ``of_draft_config``: as the model builds
them), and a ``Deploy``. Its step scratch's placement (the debug records,
the dual area) is ``with_scratch_placed``'s; memory stays the runner's."""

import functools
from dataclasses import dataclass, replace

from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.model_ops.spec_sampling.targets import DEFAULT_RACE_ARCHS
from atom.model_ops.spec_sampling.verify import race_plan
from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.models.deepseek_v41.config import AttentionMode, build_attention_topology
from atom.models.deepseek_v41.mono import attention_plan as aplan
from atom.models.deepseek_v41.mono.compress_launch import (
    compress_norms,
    config_compress_norms,
    served_norms,
)
from atom.models.deepseek_v41.mono.config import (
    MAX_DRAFT_MOE_ROWS,
    MAX_REQUESTS,
    MAX_ROWS,
    experts_mega,
    max_step_rows,
)
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import layer_run as lr
from atom.models.deepseek_v41.mono.kernels import mla_rowgroup_stage
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.dims import UG_PART, Dims
from atom.models.deepseek_v41.mono.kernels.moe_shape import EXPERTS, TOPK
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    TAP_PLANES,
    PeerKey,
    tag_space_refusal,
)
from atom.models.deepseek_v41.mono.numa_plan import numa_table
from atom.models.deepseek_v41.pool_geometry import build_v41_pool_geometry
from atom.mono.dsa_indexer import plan as ip
from atom.mono.lm_head import common, ratio_launch
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head import plan as head_plan
from atom.mono.lm_head.ratio_plan import RaceMode, ratio_verify_builds
from atom.mono.lm_head.serves import SERVED_TPS
from atom.mono.plan.layout import NUMA_PAGE
from atom.mono.plan.shard import own_count
from atom.mono.runtime.debug import DIAG_BYTES
from atom.sampling_params import SAMPLER_EPS

# token parallel from this many rows (and a multiple of the TP size), by TP
# size: the sublayers' all-reduces become reduce-scatters, the per-token stages
# run on each rank's own tokens. Below it the gather's extra hop costs more than
# a rank's few tokens save; a TP size not here (TP 2) runs without it
TOK_PAR_FROM = {4: 12, 8: 40}
# ... where the layer kernel serves the step (``layer_capable``): below it the
# layer kernel's seams fold a rank's columns instead (``shard``). TP4 from 12:
# the sharded 12-row K1 (``attn_pre_s12_..._sh1``) spills 68 B of scratch a
# lane, so the build gate refused the whole width; token parallel 12 rows
# build as 24-48 do. TP8: below it a
# step is no faster token parallel -- its layers gain little on a rank's few
# rows, while a compressing layer's compressor leaves the launch and an Engram
# layer's gate runs on every column of the rank's rows (the whole wkv)
LAYER_TOK_PAR_FROM = {4: 12, 8: 40}
# the widths below which the layer kernel serves an index-only layer
# (``fuses``): the layer build with the indexer uses scratch at TP2 from 26
# rows (a FULL layer's, its compressor in the launch), at TP4 from 24, at TP8
# at 30 (25..29, no served width, never built: kept out); under DP attention,
# and at TP2 below it, it is faster than K1 then K2 at every width; a TP size
# not here runs those layers as K1 then K2
INDEX_LAYER_BELOW = {1: MAX_ROWS + 1, 2: 26, 4: 24, 8: 25}
# ... and below which a token-parallel step's (``tok_par``) non-compressing
# index layer: TP4 at every width (its layer kernel is spill-free there and
# faster than K1 then K2); a TP size not here takes ``INDEX_LAYER_BELOW``
INDEX_LAYER_TOK_PAR_BELOW = {4: MAX_ROWS + 1}
# the TP sizes whose DSpark draft keeps its residual column-sharded (its head
# gathering the columns, ``DraftHeadBuild.gather_cols``): at TP2 a rank's half
# of the columns saves less seam work than the reduce-scatter and the head's
# gather cost, so the draft is slower sharded there at every block count but
# the smallest; a TP size not here keeps the draft's residual replicated
DRAFT_SHARD_TPS = (4, 8)
# the DSpark draft's request counts at which its last stage pushes every
# rank's collapsed columns of the step's last state to every rank right after
# its MoE reduce (``LayerPostBuild.collapse_out``), by TP size: the draft head
# then lands the rows without a hop of its own (``DraftHeadBuild.layer_pushes``).
# A TP size not here, or a request count not listed, leaves the collapse to the
# head (``DraftHeadBuild.gather_cols``)
COLLAPSE_OUT_REQUESTS = {4: range(1, MAX_REQUESTS + 1), 8: range(1, MAX_REQUESTS + 1)}
# the widths from which a step's seams stop folding a rank's columns
# (``shard``), by TP size: TP2 from 13 rows, where a rank's half of the
# columns saves less than the reduce-scatter costs. A TP size not here shards
# at every width
UNSHARDED_FROM = {2: 13}

# the layers whose attention norm has other readers (the compressor, the indexer)
FEEDS_INDEX = (AttentionMode.FULL, AttentionMode.REINDEX)

# an ug task's FP4 groups (``ug_groups_at``)
UG_GROUPS = 2
# below this many rows an ug task takes one FP4 group, not UG_GROUPS: a small
# step's tasks end closer together. The outputs are the same to the bit
# either way
FINE_UG_BELOW = 4
# ... and past one token tile up to this many, where every token's x is
# resident (``moe.ug_x_resident``: the tasks read it in place, more of them
# balance better)
FINE_UG_TILED_MAX = 22
# ... and wherever UG_GROUPS would leave a slot fewer ug tasks than this: an
# expert's slice on a rank narrows as TP grows while the CTAs streaming it do
# not, so fewer, larger tasks leave CTAs idle and each task bound by one CTA's
# streaming rate
MIN_UG_PARTS = 8


def ug_groups_at(rows: int, tok_par: bool, inter: int) -> int:
    """An ug task's FP4 groups for a MoE of ``rows`` rows (``tok_par``: a
    token-parallel step's) whose experts are ``inter`` columns a rank: one
    below ``FINE_UG_BELOW``, where every token's x is resident up to
    ``FINE_UG_TILED_MAX``, and where ``UG_GROUPS`` would give a slot fewer
    than ``MIN_UG_PARTS`` tasks; else ``UG_GROUPS``."""
    fine = (
        rows < FINE_UG_BELOW
        or (k2b.ug_x_resident(rows, tok_par) and rows <= FINE_UG_TILED_MAX)
        or inter // (UG_PART * UG_GROUPS) < MIN_UG_PARTS
    )
    return 1 if fine else UG_GROUPS


def widest_step(dp: int, expert_parallel: bool, mega: bool, width: int = 0) -> int:
    """A rank's rows at most in a step over ``dp`` DP attention ranks: the
    target's (``width`` 0, ``MAX_ROWS``), or the DSpark draft's of ``width``-row
    blocks (``MAX_REQUESTS`` of them; under DP attention within its MoE's
    widest build) -- either within the mono MoE's widest step over the ranks
    (``max_step_rows``, ``mega``: MegaMoE takes the steps past it)."""
    widest = width * MAX_REQUESTS if width else MAX_ROWS
    rows = min(widest, max_step_rows(dp, expert_parallel, dp > 1 and mega))
    if width and dp > 1:
        return min(rows, MAX_DRAFT_MOE_ROWS // dp)
    return rows


@functools.cache
def _memoized(derive, plan: "StepPlan", *args):
    """``derive(plan, *args)``, a plan's derivation for one step, taken once:
    a plan is frozen, so what it derives for a step never changes."""
    return derive(plan, *args)


@dataclass(frozen=True)
class LayerShape:
    """A layer as its builds are keyed: its attention (``mode``, ``ratio``),
    whether it holds an indexer, a compressor and an Engram, the ratio its
    compressor runs at in the launch (0: none, or one the launch does not
    serve), and its indexer's kind (``kernels.layer.INDEX_KINDS``; "" without
    one)."""

    layer_id: int
    mode: AttentionMode
    ratio: int
    indexes: bool
    compresses: bool
    engram: bool
    compress_ratio: int
    index_kind: str = ""


@dataclass(frozen=True)
class Deploy:
    """A deployment's parameters a build key depends on: the TP size and DP
    attention's ranks, expert parallel, the MoE backend (``mega``: MegaMoE),
    the pool and index plane, the context, the DSpark taps, whether a token
    parallel step's row gather has the custom all-gather, the check, timeline
    and debug builds, (the draft) whether its embedding is the peer gather,
    the speculative config's drafted tokens a request (0: no drafter; a
    verify request is one row more), whether the DSpark confidence scheduler
    runs (``confidence_schedule``: the race draft never arms under it), the
    pool's PAGE in tokens (``kv_cache_block_size``: ``Config`` sets V4.1's to
    128), and the bound draft's ratio verification policy (``ratio_spec``)."""

    tp: int
    dp: int = 1
    ep_on: bool = False
    mega: bool = False
    kv_fp8: bool = False
    index_fp4: bool = False
    index_layout: str = "fp8"
    max_model_len: int = 0
    aux_ids: tuple[int, ...] = ()
    custom_gather: bool = True
    check: bool = False
    timeline: bool = False
    debug: bool = False
    embed_peer: bool = False
    num_speculative_tokens: int = 0
    confidence_schedule: bool = False
    block_size: int = 128
    ratio_spec: RatioVerifySpec | None = None


@dataclass(frozen=True)
class StepPlan:
    """The build keys of every width of one runner: the target's layers or
    (``draft``) the DSpark draft's stages, keyed by the fields below alone.
    ``diag_off`` / ``numa_start`` (and the bytes they lie in) are -1 / 0 until
    ``with_scratch_placed``."""

    layers: tuple[LayerShape, ...]
    draft: bool
    tp: int
    dp: int
    ep: int
    moe_tp: int
    mega_moe: bool
    kv_fp8: bool
    index_bound_max: int
    index_fp4: bool
    index_layout: str
    aux_layer_ids: tuple[int, ...]
    experts: int
    topk: int
    max_rows: int
    tok_par_from: int
    shards: bool
    check: bool
    split_k2: bool
    timeline: bool
    debug: bool
    attn_sel: bool
    block_rows: int
    embed_peer: bool
    # ratio -> (eps, k_eps) of the compressor builds (``CompressBuild``)
    compress_eps: tuple[tuple[int, tuple[float, float]], ...]
    # the pool's layout the builds fix (``pool_layout``): its PAGE in tokens,
    # a layer's window ring slots, the compressor's ring slots; and a step's
    # PAGE tables' columns (``table_columns``)
    page_tokens: int
    ring_slots: int
    compress_ring: int
    table_cols: int
    diag_off: int = -1
    numa_start: int = -1
    # the step scratch's regions of every width, the debug records included,
    # and the dual area past them from ``numa_start``
    scratch_bytes: int = 0
    numa_area: int = 0
    # the launches beside the layers, from the config and the deployment
    # (``_target_side_keys``, ``_draft_head_keys``), kept by a runner only
    # where every rank binds the launch to its loaded modules alike (the
    # runner's ``optional_launches``): the final norm and LM head's build at
    # each width it picks a verify's ids at (``plan.VerifyHeadPlan``) and,
    # with a lossless drafter, its ratio builds, every filter variant's at
    # each width it verifies a sampled step at (``VerifyHeadPlan.ratio``),
    # the head's own builds, which it gates apart from the step's
    # (``MonoLmHead.prepare``); the Engram gate's norm epsilon, the draft
    # context write's (main_norm, kv_norm) epsilons, the DSpark draft head's
    # build at each request count it serves (``DraftHeadBuild``), each a
    # step's build where it serves; empty / None where not served
    lm_head_keys: tuple[lk.PicksBuild, ...] = ()
    lm_head_ratio_keys: tuple[ratio_launch.RatioHeadBuild, ...] = ()
    engram_eps: float | None = None
    draft_ctx_eps: tuple[float, float] | None = None
    draft_head_keys: tuple[dh.DraftHeadBuild, ...] = ()
    # the draft head's lossless race build (``DraftHeadBuild.race``) at each
    # request count of ``draft_head_keys`` the race draft takes
    # (``race_sample.race_max_rows``), where the race is armed
    draft_race_keys: tuple[dh.DraftHeadBuild, ...] = ()

    def tag_space_refusal(self) -> str | None:
        """Why this plan's steps do not fit the mailboxes' static tags
        (``peer_layout.tag_space_refusal``), None where they do: the
        layers' launches tag by layer id, the column gathers by call (a
        settling gather its layer's id, the collapse the layer count,
        ``runner._gather_cols``). Its runner refuses on it as it binds."""
        ids = 1 + max((shape.layer_id for shape in self.layers), default=-1)
        return tag_space_refusal(ids, 1 + max(ids, len(self.layers)))

    def pool_refusal(self, geometry: V41PoolGeometry) -> str | None:
        """Why the cache's pool ``geometry`` is not the one this plan's builds
        fix (``pool_layout``), None where it is. Its runner refuses on it as
        it binds."""
        built = (self.page_tokens, self.ring_slots, self.compress_ring)
        got = pool_layout(geometry)
        if got != built:
            return f"pool (PAGE, ring, compress ring) {got}, the builds fix {built}"
        return None

    @property
    def moe_dims(self) -> Dims:
        """The MoE's widths and ranks (every DP attention rank's rows)."""
        return Dims(self.tp * self.moe_tp, self.ep, self.moe_tp > 1)

    def peer_key(self, s: int) -> PeerKey:
        """An s-row step's peer layout (``peer_layout``), every launch's: the
        runner's buffer and what the step zeroes of it; the race records'
        rest (``PeerKey.race_head``) only where the plan holds race builds."""
        return PeerKey.of(
            s, self.tp, self.ep, self.moe_tp, race_head=bool(self.draft_race_keys)
        )

    def tok_par(self, s: int) -> bool:
        """Whether an s-row step runs token parallel (``tok_par_from``); never
        the draft's (it gathers no rows), nor in check mode, which compares
        each kernel's whole rows, nor with K2 split, whose separate K2b would
        read rows K2a's owner never gathered. DP attention owns its rows
        already (``LayerPostBuild.dp_ranks``)."""
        return (
            not self.draft
            and self.dp == 1
            and not self.check
            and not self.split_k2
            and s >= self.tok_par_from
            and s % self.tp == 0
        )

    def shard(self, s: int) -> bool:
        """Whether an s-row step's seams fold a rank's columns (``shards``):
        below the TP size's ``UNSHARDED_FROM``, not token parallel (rows
        split instead), nor in check mode, which compares each kernel's whole
        outputs, nor at a TP size whose slices a rank are not whole gate
        blocks (``attn_pre.seam_shardable``)."""
        return (
            self.shards
            and k1.seam_shardable(self.tp)
            and s < UNSHARDED_FROM.get(self.tp, self.max_rows + 1)
            and not self.split_k2
            and not self.tok_par(s)
        )

    def collapse_listed(self, s: int) -> bool:
        """Whether an s-row step's draft head would land the columns its last
        stage pushes (``DraftHeadBuild.layer_pushes``): the DSpark draft's,
        sharded, at a request count of its TP size's
        ``COLLAPSE_OUT_REQUESTS``."""
        return (
            self.draft
            and self.shard(s)
            and s // self.block_rows in COLLAPSE_OUT_REQUESTS.get(self.tp, ())
        )

    def collapse_out(self, s: int) -> bool:
        """Whether an s-row step's last stage pushes its collapsed columns
        (``LayerPostBuild.collapse_out``): where the step's draft head build
        lands them (``draft_head_key``'s ``layer_pushes``). A lossless step
        whose block samples its ids skips that head
        (``dispatch.head_and_sample``): its last stage pushes them all the
        same, and the column gather collapses the step."""
        key = self.draft_head_key(s)
        return key is not None and key.layer_pushes

    @property
    def ffn_state_in_launch(self) -> bool:
        """Whether a launch reads the FFN seam's residual and gates that the
        same launch wrote (``collapse_out`` at some width): their buffers
        then uncached (``uncached.hand_off``)."""
        return any(self.collapse_out(s) for s in range(1, self.max_rows + 1))

    @property
    def k1_state_in_launch(self) -> bool:
        """Whether a launch reads K1's hand-offs to K2 (the attention seam's
        residual and gates, the window rows, the index query) that the same
        launch wrote: the layer kernel's (``layer_capable``). Their buffers
        then uncached (``uncached.hand_off``)."""
        return self.layer_capable()

    def layer_capable(self) -> bool:
        """Whether the layer kernel (K1 and K2 in one launch) covers these
        layers at some width: not under the check's split K2, where every
        layer runs K1 then K2, nor under the MoE TP over the DP ranks (its
        layer kernel never built: K1 then K2)."""
        return not self.split_k2 and self.moe_tp == 1

    def layer_serves(self, s: int) -> bool:
        """Whether an s-row step's layers may run as one launch (``fuses``),
        token parallel or not."""
        return self.layer_capable()

    def layer_keys(self, s: int, numa: bool = True) -> tuple:
        """K1's build of every layer for an s-row step (``numa`` False: before
        the step's dual table, which these builds' layouts decide)."""
        return _memoized(StepPlan._layer_keys_at, self, s, numa)

    def _layer_keys_at(self, s: int, numa: bool) -> tuple:
        if self.draft:
            return self._draft_layer_keys(s, numa)
        # layer 0 starts from the embeddings and an Engram layer settles first:
        # neither seam has an owed post to fold
        return tuple(
            k1.AttnPreBuild(
                tokens=s,
                fold=shape.layer_id != 0 and not shape.engram,
                embed_in=shape.layer_id == 0,
                feeds_index=shape.mode in FEEDS_INDEX,
                index_fp4=self.index_fp4,
                aux=shape.layer_id in self.aux_layer_ids,
                tap_plane=(
                    self.aux_layer_ids.index(shape.layer_id)
                    if self.pushes_taps(s) and shape.layer_id in self.aux_layer_ids
                    else -1
                ),
                tp=self.tp,
                timeline=self.timeline,
                diag_off=self.diag_off,
                tok_par=self.tok_par(s),
                normed_out=shape.mode in FEEDS_INDEX
                and (shape.compresses or self.check),
                kv_fp8=self.kv_fp8,
                numa=self.numa(s) if numa else "",
                shard=self.shard(s),
            )
            for shape in self.layers
        )

    def _draft_layer_keys(self, s: int, numa: bool) -> tuple:
        # stage 0 starts from the block's embeddings: no owed post to fold, and
        # from the embedding rows themselves where the peer gather makes them
        # (``DraftMonoRunner.backbone``)
        return tuple(
            k1.AttnPreBuild(
                tokens=s,
                fold=i != 0,
                tp=self.tp,
                timeline=self.timeline,
                diag_off=self.diag_off,
                kv_fp8=self.kv_fp8,
                embed_in=i == 0 and self.embed_peer,
                # K2's dual table (``post_key``): one layout in the layer kernel
                numa=self.numa(s) if numa else "",
                shard=self.shard(s),
            )
            for i in range(len(self.layers))
        )

    def pushes_taps(self, s: int) -> bool:
        """Whether an s-row step's DSpark tap layers push the taps into every
        rank's TAPG (``AttnPreBuild.tap_plane``): a sharded step's, which
        leaves each rank its own columns alone; else the taps are whole on
        every rank."""
        return self.shard(s) and bool(self.aux_layer_ids)

    def col_gathers(self, s: int) -> dict:
        """An s-row step's column gathers (``col_gather``), none unsharded:
        the step's end (collapsed), before an Engram layer the settle, and
        the DSpark taps landed from TAPG into the drafter's buffers
        (``State.NONE``) for a step whose context the draft writes on its own
        (``runner.write_context``)."""
        if not self.shard(s):
            return {}
        out = {
            cg.State.COLLAPSE: cg.ColGatherBuild(
                rows=s, state=cg.State.COLLAPSE, tp=self.tp
            )
        }
        if any(shape.engram for shape in self.layers):
            out[cg.State.SETTLE] = cg.ColGatherBuild(
                rows=s, state=cg.State.SETTLE, tp=self.tp
            )
        if self.pushes_taps(s):
            out[cg.State.NONE] = cg.ColGatherBuild(
                rows=s, state=cg.State.NONE, tp=self.tp, taps=len(self.aux_layer_ids)
            )
        return out

    def kernels(self, s: int) -> tuple:
        """Every build an s-row step may launch: each layer's own
        (``layer_launches``), the column gathers, the compressor a ratio, and
        the launches beside the layers that serve the step but the LM head,
        whose builds the head gates itself (``lm_head_keys``). A build the
        step never launches is not one: a layer kernel's K1 and K2 are code
        of its launch, not builds of their own."""
        return _memoized(StepPlan._kernels_at, self, s)

    def layer_launches(self, s: int, shape: LayerShape, key, post) -> tuple:
        """The builds an s-row step may launch for a layer of K1 build
        ``key`` and K2 build ``post``: where it ``fuses``, its layer kernel
        build, or the run kernel over it where it runs one (``run_build``:
        a run of one too, the runner's ``_runs``); where it does not, or a
        step its launch's compressor is not built for (the runner's
        ``_layer`` False), K1 then K2 -- with K2 split, K2a and K2b."""
        out = []
        if self.fuses(s, shape, key):
            build = self.layer_build(s, key, shape, post=post)
            run = self.run_build(build)
            out.append(build if run is None else run)
            if not shape.compress_ratio:
                return tuple(out)
        out.append(key)
        out += self.post_key(s).halves() if self.split_k2 else (post,)
        return tuple(out)

    def _kernels_at(self, s: int) -> tuple:
        keys = [
            build
            for shape, key, post in zip(
                self.layers, self.layer_keys(s), self.stage_post_keys(s)
            )
            for build in self.layer_launches(s, shape, key, post)
        ]
        keys += self.col_gathers(s).values()
        keys += [self.compress_key(s, ratio) for ratio, _ in self.compress_eps]
        keys += [
            self.engram_key(s),
            self.engram_gate_key(s),
            self.draft_ctx_key(s),
            self.draft_head_key(s),
            self.draft_race_key(s),
        ]
        return tuple(key for key in dict.fromkeys(keys) if key is not None)

    def compress_key(self, s: int, ratio: int) -> cp.CompressBuild | None:
        """The compressor's build at s rows for the layers it compresses at
        ``ratio``, None where it has none (``compress_eps``)."""
        eps = dict(self.compress_eps).get(ratio)
        if eps is None:
            return None
        return cp.CompressBuild(
            rows=s, ratio=ratio, eps=eps[0], k_eps=eps[1], kv_fp8=self.kv_fp8,
            page_rows=self.page_tokens // ratio, ring=self.compress_ring,
            table_cols=self.table_cols,
        )  # fmt: skip

    def engram_rows(self, s: int) -> tuple[bool, int] | None:
        """(split, rows) of an s-row step's Engram launch: a sharded step's
        every row on a rank's columns; a token-parallel step's own rows; at
        TP 1 every row; None under DP attention."""
        if self.shard(s):
            return True, s
        if self.tok_par(s):
            return False, own_count(s, self.tp)
        return (False, s) if self.tp == 1 and self.dp == 1 else None

    def engram_key(self, s: int) -> eg.EngramBuild | None:
        """The Engram gate's build at s rows (``engram_rows``), None where it
        is not bound or does not serve the step."""
        rows = None if self.engram_eps is None else self.engram_rows(s)
        if rows is None:
            return None
        split, n = rows
        return eg.EngramBuild(rows=n, tp=self.tp, eps=self.engram_eps, split=split)

    def engram_hosts(self, s: int) -> bool:
        """Whether an s-row step's Engram projections run in earlier layers'
        launches (``kl.LayerBuild.engram_host``: layer 0's the first Engram
        layer's, an Engram layer's the next one's), the Engram launch then its
        gate alone (``engram_gate_key``): a sharded step's whose Engram launch
        serves (``engram_rows``)."""
        rows = None if self.engram_eps is None else self.engram_rows(s)
        return rows is not None and rows[0]

    def engram_gate_key(self, s: int) -> eg.EngramBuild | None:
        """The Engram gate alone at s rows (``engram_key``'s, mode 2: on the
        partials a host layer's launch left), None where no layer kernel build
        of the step hosts a projection (``kl.engram_host_build``)."""
        return _memoized(StepPlan._engram_gate_key_at, self, s)

    def _engram_gate_key_at(self, s: int) -> eg.EngramBuild | None:
        key = self.engram_key(s)
        if key is None or not self.engram_hosts(s):
            return None
        builds = (
            build
            for post in dict.fromkeys(self.stage_post_keys(s))
            for build in self.fused_builds(s, post=post)
        )
        if all(kl.engram_host_build(build) is None for build in builds):
            return None
        return replace(key, mode=2)

    def draft_ctx_key(self, s: int) -> dc.DraftCtxBuild | None:
        """The draft context write's build at s rows, its taps from TAPG where
        the step pushes them (``pushes_taps``); None where it is not bound."""
        if self.draft_ctx_eps is None:
            return None
        mnorm_eps, kv_eps = self.draft_ctx_eps
        return dc.DraftCtxBuild(
            rows=s, tp=self.tp, mnorm_eps=mnorm_eps, kv_eps=kv_eps, ep=self.ep,
            moe_tp=self.moe_tp, taps_from_peers=self.pushes_taps(s),
        )  # fmt: skip

    def draft_head_key(self, s: int) -> dh.DraftHeadBuild | None:
        """The DSpark draft head's build at s rows (whole blocks of
        ``block_rows``), None where it does not serve the step
        (``draft_head_keys``)."""
        if not self.block_rows or s % self.block_rows:
            return None
        requests = s // self.block_rows
        return next(
            (key for key in self.draft_head_keys if key.requests == requests), None
        )

    def draft_race_key(self, s: int) -> dh.DraftHeadBuild | None:
        """The draft head's race build at s rows (``draft_race_keys``), None
        where it does not serve the step."""
        if not self.block_rows or s % self.block_rows:
            return None
        requests = s // self.block_rows
        return next(
            (key for key in self.draft_race_keys if key.requests == requests), None
        )

    def numa(self, s: int) -> str:
        """The s-row step's regions kept in two copies, one on each I/O die
        (``numa_plan``), in the dual area from ``numa_start``: none without
        one, nor under DP attention (its routes in peer regions) or K2 split
        (K2b's scratch its own launch's). Token parallel keeps them: its
        regions are this GPU's hand-offs as well, a CTA's poll then the near
        copy's round trip."""
        if self.numa_start < 0 or self.dp > 1 or self.split_k2:
            return ""
        return _memoized(StepPlan._numa_at, self, s)

    def _numa_at(self, s: int) -> str:
        return numa_table(self.numa_layouts(s), self.numa_start)[0]

    def numa_layouts(self, s: int) -> tuple:
        """The s-row step's scratch layouts: K1's, each distinct K2's
        (``stage_post_keys``), and every layer kernel build of the step's
        (``fused_builds``: an indexing or compressing one places its flags
        past a plain one's)."""
        posts = set(self.stage_post_keys(s, False))
        fused = [b for p in posts for b in self.fused_builds(s, False, p)]
        return (
            k1.scratch_layout(s),
            *(k2.scratch_layout(post) for post in posts),
            *(layout for build in fused for layout in kl.scratch_layouts(build)),
        )

    def fused_builds(self, s: int, numa: bool = True, post=None) -> tuple:
        """The distinct layer kernel builds an s-row step runs over K2 build
        ``post`` (default ``post_key``), in layer order: each layer of that
        K2 (``stage_post_keys``) that fuses (``fuses``) its
        ``layer_build``. ``numa`` False: before the step's dual table. Empty
        where the layer kernel does not serve the step: K1 then K2 (the
        runner's ``_layer`` finds no build)."""
        if not self.layer_serves(s):
            return ()
        post = self.post_key(s, numa) if post is None else post
        return tuple(
            dict.fromkeys(
                self.layer_build(s, key, shape, numa, post)
                for shape, key, stage_post in zip(
                    self.layers, self.layer_keys(s, numa), self.stage_post_keys(s, numa)
                )
                if stage_post == post and self.fuses(s, shape, key)
            )
        )

    def layer_build(self, s: int, pre, shape: LayerShape, numa: bool = True, post=None):
        """The layer kernel over K1 build ``pre`` and K2 build ``post``
        (default ``post_key``) at s rows of layer ``shape``: K2's build with
        the indexer of the layer's kind where K1 feeds one, else without; a
        compressing layer's compressor in the launch at its
        ``compress_ratio`` (``LayerBuild.compress_ratio``)."""
        post = self.post_key(s, numa) if post is None else post
        ratio = shape.compress_ratio
        kind, page_rows, cols = "", 0, 0
        if pre.feeds_index:
            kind, page_rows = shape.index_kind, self.page_tokens // shape.ratio
            cols = self.table_cols
        else:
            post = replace(
                post,
                index_bound_max=0,
                index_fp4=False,
                index_mfma=False,
                layout_index_bound=post.index_bound_max,
            )
        if self.attn_mla_rowgroup(s, post, compresses=ratio > 0):
            post = replace(post, attn_mla_rowgroup=True)
        if not ratio:
            # layer 0 and an Engram layer (no fold, no index): an Engram
            # projection's host (``engram_hosts``)
            host = self.engram_hosts(s) and (
                pre.embed_in or not (pre.fold or pre.feeds_index)
            )
            return kl.LayerBuild(
                pre=pre, post=post, engram_host=host, index_kind=kind,
                index_page_rows=page_rows, table_cols=cols,
            )  # fmt: skip
        eps, k_eps = dict(self.compress_eps)[ratio]
        return kl.LayerBuild(
            pre=pre, post=post, compress_ratio=ratio, compress_eps=eps,
            compress_k_eps=k_eps, compress_page_rows=self.page_tokens // ratio,
            compress_ring=self.compress_ring, index_kind=kind,
            index_page_rows=page_rows, table_cols=cols,
        )  # fmt: skip

    def run_build(self, build: kl.LayerBuild) -> lr.RunBuild | None:
        """The run kernel over layer kernel build ``build`` (``layer_run``):
        a run of the target's consecutive layers of that build in one launch,
        where it is one the run kernel takes (``layer_run.runnable``); None
        where the layer runs as its own launch."""
        if self.draft or not lr.runnable(build):
            return None
        return lr.RunBuild(build)

    def fuses(self, s: int, shape: LayerShape, key) -> bool:
        """Whether a layer runs K1 and K2 as one launch (``kernels.layer``):
        nothing runs between its K1 and its K2 (its K1 folds the owed post or,
        layer 0 and an Engram layer, takes a settled residual) but a
        compressor the launch carries (``compress_ratio``: a step it is not
        built for runs them apart, the runner's ``_layer``). A layer with an
        indexer runs its scorer in the launch (a candidate producer's table
        follows it), below its step's ``INDEX_LAYER_BELOW`` (token parallel:
        ``INDEX_LAYER_TOK_PAR_BELOW``); ``feeds_index`` without an indexer is
        a compressor's alone."""
        carried = (
            shape.compress_ratio > 0
            # token parallel, the compressor reads every row's normed: in the
            # launch their exchange holds up its projection and K1 behind it
            and not self.tok_par(s)
        )
        index_below = INDEX_LAYER_BELOW.get(self.tp, 0)
        if self.tok_par(s):
            index_below = INDEX_LAYER_TOK_PAR_BELOW.get(self.tp, index_below)
        return (
            self.layer_serves(s)
            and (not shape.compresses or carried)
            and key.feeds_index == shape.indexes
            and (not shape.indexes or s < index_below)
        )

    def post_key(self, s: int, numa: bool = True) -> k2.LayerPostBuild:
        """K2's build at s rows, its attention keys the plan's (``attn_sel``,
        ``block_rows``); under DP attention its attention core
        (``dp_attention``)."""
        post = k2.LayerPostBuild(
            tokens=s,
            index_bound_max=self.index_bound_max,
            index_fp4=self.index_fp4,
            index_mfma=self.index_layout == FP4_MFMA,
            experts=self.experts,
            topk=self.topk,
            tp=self.tp,
            timeline=self.timeline,
            diag_off=self.diag_off,
            # the MoE's rows decide it (every rank's under DP attention)
            ug_groups=ug_groups_at(
                s * self.dp, self.tok_par(s), self.moe_dims.inter_real
            ),
            tok_par=self.tok_par(s),
            ep=self.ep,
            moe_tp=self.moe_tp,
            kv_fp8=self.kv_fp8,
            numa=self.numa(s) if numa else "",
            shard=self.shard(s),
            attn_sel=self.attn_sel,
            block_rows=self.block_rows,
            experts_mega=self.experts_mega(s),
            ring_slots=self.ring_slots,
        )
        return self.dp_attention(s, post)

    def stage_post_keys(self, s: int, numa: bool = True) -> tuple:
        """K2's build of every layer for an s-row step: ``post_key``, the
        last stage's pushing its collapsed columns where ``collapse_out``."""
        return _memoized(StepPlan._stage_post_keys_at, self, s, numa)

    def _stage_post_keys_at(self, s: int, numa: bool) -> tuple:
        post = self.post_key(s, numa)
        if not self.collapse_out(s):
            return (post,) * len(self.layers)
        return (post,) * (len(self.layers) - 1) + (replace(post, collapse_out=True),)

    def dp_attention(self, s: int, post: k2.LayerPostBuild) -> k2.LayerPostBuild:
        """DP attention's attention core, one build for the selecting and the
        other layers: ``sparse_mla_rowgroup``'s units in K2 where they serve
        (``attn_mla_rowgroup``: the selecting layers' indexer in the same
        launch), else K2's own."""
        if self.dp > 1 and self.attn_mla_rowgroup(s, post):
            return replace(post, attn_mla_rowgroup=True)
        return post

    def attn_mla_rowgroup(
        self, s: int, post: k2.LayerPostBuild, compresses: bool = False
    ) -> bool:
        """Whether an s-row step's layer kernel, or under DP attention its K2
        (``dp_attention``), takes ``sparse_mla_rowgroup``'s units as its
        attention core: on an FP8 pool, where they fit, as
        ``attention_plan.uses_mla_rowgroup`` says for the build's shape -- its
        heads, its keys (``post.attn_sel``: the target's selection, the DSpark
        draft's window), its indexer and (``compresses``) its compressor in
        the launch, the units reading the new entries from ``kvrow``."""
        heads = Dims(self.tp).heads
        return (
            post.kv_fp8
            and mla_rowgroup_stage.fits(s, heads)
            and aplan.uses_mla_rowgroup(
                s,
                heads,
                aplan.selection_slots(post.attn_sel),
                post.index_bound_max > 0,
                compresses,
            )
        )

    def experts_mega(self, s: int) -> bool:
        """Whether an s-row step's MoE is the original path's MegaMoE
        (``experts_mega``)."""
        return experts_mega(s * self.dp, self.mega_moe)

    def every_step_clear(self, s: int) -> dict[str, int]:
        """What an s-row step zeroes every step though its mailboxes carry the
        step's epoch (``StepMailboxes.begin_step``'s ``epoch``): the words no
        tag guards, by buffer -> bytes. ``queue``: the K2b task queues'
        counters (``moe.QUEUES``, atomically added); ``compress``: the
        standalone compressor launch's flags (it reads no epoch: no peer
        buffer); ``diag``: a debug build's wait records (one step's each)."""
        out = {"queue": k2b.QUEUE_BYTES}
        if self.compress_eps:
            out["compress"] = cp.scratch_bytes(s)
        if self.diag_off >= 0:
            out["diag"] = DIAG_BYTES
        return out

    def scratch_need(self, s: int) -> int:
        """The step scratch's regions an s-row step's kernels use."""
        post_key = self.post_key(s)
        key_a, key_b = post_key.halves()
        posts = set(self.stage_post_keys(s, False))
        return max(
            k1.scratch_bytes(s),
            k2a.scratch_bytes(key_a),
            # an ``experts_mega`` step writes no K2b region
            0 if post_key.experts_mega else k2b.scratch_bytes(key_b),
            *(k2.scratch_bytes(post) for post in posts),
            # the layer kernel's hand-over flags past both, an indexing or
            # compressing build's past a plain one's; a run build's PND past
            # its layer's
            *(
                kl.scratch_bytes(b)
                for post in posts
                for b in self.fused_builds(s, False, post)
            ),
            *(
                lr.run_scratch_bytes(r)
                for post in posts
                for b in self.fused_builds(s, False, post)
                if (r := self.run_build(b)) is not None
            ),
        )

    def with_scratch_placed(self) -> "StepPlan":
        """This plan with its step scratch placed: every width's regions
        (``scratch_need`` before any placement), a debug build's wait records
        past them (``diag_off``), then the dual area every width's two-copy
        regions share (``numa``) from the next page boundary, so that one
        calibration of it holds for every width -- ``numa_start`` -1 where no
        width keeps a region in two copies."""
        unplaced = replace(self, diag_off=-1, numa_start=-1)
        widths = range(1, self.max_rows + 1)
        # every width's: a narrower step's builds may place their regions
        # further out than the widest's (token parallel from some width on)
        nbytes = max(unplaced.scratch_need(w) for w in widths)
        diag_off = -1
        if self.debug:
            diag_off = nbytes
            nbytes += DIAG_BYTES
        start = -(-nbytes // NUMA_PAGE) * NUMA_PAGE
        placed = replace(unplaced, diag_off=diag_off, numa_start=start)
        area = max(
            (
                numa_table(placed.numa_layouts(w), start)[1] - start
                for w in widths
                if placed.numa(w)
            ),
            default=0,
        )
        return replace(
            placed,
            numa_start=start if area else -1,
            scratch_bytes=nbytes,
            numa_area=area,
        )


def _shape(spec, indexes, compressor, engram, served) -> LayerShape:
    """Layer ``spec``'s ``LayerShape``: ``served`` the layer ids the
    compressor launch serves, each its ratio (``served_norms``)."""
    compresses = bool(spec.ratio) and compressor
    return LayerShape(
        layer_id=spec.layer_id,
        mode=spec.mode,
        ratio=spec.ratio,
        indexes=indexes,
        compresses=compresses,
        engram=engram,
        compress_ratio=served.get(spec.layer_id, 0) if compresses else 0,
        index_kind=index_kind(spec) if indexes else "",
    )


def index_kind(spec) -> str:
    """A selecting layer's indexer kind (``kernels.layer.INDEX_KINDS``): a
    REINDEX layer's over its candidates, the candidate producer's, else a
    FULL layer's."""
    if spec.candidate_source is not None:
        return kl.INDEX_REINDEX
    return kl.INDEX_PRODUCER if spec.produces_candidates else kl.INDEX_FULL


def pool_layout(geometry: V41PoolGeometry) -> tuple[int, int, int]:
    """What of the pool ``geometry`` the builds fix: (its PAGE in tokens, a
    layer's window ring slots, the compressor's ring slots)."""
    return geometry.block_size, geometry.ring_slots, geometry.compress_ring_slots


def deploy_pool(config, deploy: Deploy) -> tuple[int, int, int]:
    """``pool_layout`` of the pool ``deploy`` lays out for the text
    ``config`` (``build_v41_pool_geometry``, the pool's one authority)."""
    return pool_layout(
        build_v41_pool_geometry(
            config,
            deploy.block_size,
            kv_dtype="fp8" if deploy.kv_fp8 else "bf16",
            speculative_tokens=deploy.num_speculative_tokens,
            index_fp4=deploy.index_fp4,
            index_layout=deploy.index_layout if deploy.index_fp4 else None,
        )
    )


def table_columns(deploy: Deploy) -> int:
    """A step's PAGE tables' columns, their row stride: the context's PAGEs
    (the attention builder's ``block_table_cols``, every ``block_tables``
    buffer's width)."""
    return -(-deploy.max_model_len // deploy.block_size)


def _target(shapes, eps, deploy: Deploy, config) -> StepPlan:
    """The target's plan of its ``shapes``, its compressor builds' ``eps``
    (ratio -> (eps, k_eps)), on ``deploy``, the launches beside its layers
    from its text ``config`` (``_target_side_keys``)."""
    plan = _target_layers(shapes, eps, deploy, deploy_pool(config, deploy))
    return _target_side_keys(plan, deploy, config)


def _target_layers(shapes, eps, deploy: Deploy, pool) -> StepPlan:
    tp, dp = deploy.tp, deploy.dp
    max_rows = widest_step(dp, deploy.ep_on, deploy.mega)
    index_fp4 = deploy.index_fp4
    plan = StepPlan(
        layers=tuple(shapes),
        draft=False,
        tp=tp,
        dp=dp,
        ep=tp * dp if deploy.ep_on else 1,
        moe_tp=1 if deploy.ep_on else dp,
        mega_moe=dp > 1 and deploy.mega,
        kv_fp8=deploy.kv_fp8,
        # the indexer's widest bound: a ratio-1 layer sees every position
        index_bound_max=ip.cdiv(deploy.max_model_len, ip.CHUNK) * ip.CHUNK,
        index_fp4=index_fp4,
        index_layout=deploy.index_layout if index_fp4 else "fp8",
        aux_layer_ids=tuple(deploy.aux_ids),
        experts=EXPERTS,
        topk=TOPK,
        max_rows=max_rows,
        tok_par_from=max_rows + 1,
        # every layer's residual column-sharded, gathered by column where a
        # reader needs every column (``col_gathers``); its DSpark taps pushed
        # by their layers into TAPG (``pushes_taps``)
        shards=tp > 1 and dp == 1 and len(deploy.aux_ids) <= TAP_PLANES,
        check=deploy.check,
        # check mode compares K2a's and K2b's outputs: two launches
        split_k2=deploy.check,
        timeline=deploy.timeline,
        debug=deploy.debug,
        attn_sel=True,
        block_rows=0,
        embed_peer=deploy.embed_peer,
        compress_eps=tuple(sorted(eps.items())),
        page_tokens=pool[0],
        ring_slots=pool[1],
        compress_ring=pool[2],
        table_cols=table_columns(deploy),
    )
    # DP attention gathers no rows: a rank's step is its own; without the
    # custom all-gather a token-parallel step's row gather cannot be captured
    if dp > 1 or deploy.custom_gather:
        from_rows = LAYER_TOK_PAR_FROM if plan.layer_capable() else TOK_PAR_FROM
        plan = replace(plan, tok_par_from=from_rows.get(tp, max_rows + 1))
    return plan


def _target_side_keys(plan: StepPlan, deploy: Deploy, config) -> StepPlan:
    """``plan`` with the launches beside the layers its text ``config`` and
    ``deploy`` serve, none in check mode (it runs the originals, the
    reference): the final norm and LM head at each width it picks a verify's
    ids at and, with a lossless drafter, its ratio builds
    (``_lm_head_keys``); the
    Engram gate's norm epsilon (the blocks' norms') where a layer has an
    Engram; the draft context write's (main_norm, kv_norm) epsilons with a
    DSpark drafter (its taps, ``aux_ids``)."""
    if deploy.check:
        return plan
    eps = float(config.rms_norm_eps)
    picks, ratio = _lm_head_keys(plan, config, deploy)
    return replace(
        plan,
        lm_head_keys=picks,
        lm_head_ratio_keys=ratio,
        engram_eps=eps if any(shape.engram for shape in plan.layers) else None,
        draft_ctx_eps=(eps, eps) if deploy.aux_ids else None,
    )


# The head can verify scheduled rows even when the layers run natively.
MAX_RATIO_TOKENS = 96
FLASH_SLOTS_PER_REQ = 6
# Widest measured batch for the fused TP8 schedule.
FLASH_MAX_REQUESTS = 41
FLASH_MAX_RATIO_TOKENS = FLASH_MAX_REQUESTS * FLASH_SLOTS_PER_REQ


def _flash_block_tuning(num_tokens: int) -> head_plan.RatioTuning:
    """Measured TP8 Flash schedule. Direct loads recover LDS for wider x slices."""
    if num_tokens == 6:
        return head_plan.RatioTuning(prefetch=20)
    if 48 < num_tokens <= 156 or num_tokens == FLASH_MAX_RATIO_TOKENS:
        return head_plan.RatioTuning(direct=True, prefetch=8)
    if 30 < num_tokens <= 48:
        return head_plan.RatioTuning(prefetch=8)
    return head_plan.RatioTuning()


def ratio_schedule(
    builds, vocab_shard_size: int, hidden: int
) -> head_plan.RatioSchedule:
    """Only request the wider schedule when its direct loads fit the dot."""
    if builds:
        rule = builds[0]
        if (
            rule.race is RaceMode.FUSED
            and rule.block_verification
            and rule.slots_per_req == FLASH_SLOTS_PER_REQ
            and common.task_shape(vocab_shard_size, hidden).supports_direct
        ):
            return head_plan.RatioSchedule(FLASH_MAX_RATIO_TOKENS, _flash_block_tuning)
    return head_plan.RatioSchedule(MAX_RATIO_TOKENS)


def head_policy(ratio_spec, num_tokens_per_req, vocab_size, tp_size, hidden):
    """Resolve identical filter variants and tuning for preload and bind."""
    builds = ratio_verify_builds(ratio_spec, num_tokens_per_req, vocab_size, tp_size)
    schedule = ratio_schedule(builds, vocab_size // tp_size, hidden)
    # Target and draft GEMMs read the same head shard. Keep it in MALL.
    return builds, schedule, dh.REUSE_HEAD_WEIGHT


def _lm_head_keys(plan: StepPlan, config, deploy: Deploy) -> tuple[tuple, tuple]:
    """The planned builds for the same head the runner binds."""
    if deploy.num_speculative_tokens <= 0 or plan.dp != 1 or plan.tp not in SERVED_TPS:
        return (), ()
    vocab_shard_size, hidden = config.vocab_size // plan.tp, config.hidden_size
    if common.shape_refusal(vocab_shard_size, hidden, plan.tp):
        return (), ()
    num_tokens_per_req = deploy.num_speculative_tokens + 1
    builds, schedule, reuse_weight = head_policy(
        deploy.ratio_spec, num_tokens_per_req, config.vocab_size, plan.tp, hidden
    )
    return head_plan.VerifyHeadPlan(
        vocab_shard_size=vocab_shard_size,
        hidden=hidden,
        tp_size=plan.tp,
        max_num_tokens=plan.max_rows,
        ratio_schedule=schedule,
        norm_eps=config.rms_norm_eps,
        num_tokens_per_req=num_tokens_per_req,
        ratio_builds=builds,
        reuse_weight=reuse_weight,
    ).keys()


def _draft_head_keys(plan: StepPlan, config) -> tuple:
    """The DSpark draft head's build at each request count it serves: the
    vocab-sharded head (TP > 1) of ``config``, from the last stage's state
    with the confidence head, its columns gathered where the step is
    sharded and pushed by the last stage where ``collapse_listed``; a
    request count its build refuses left out (``DraftHeadBuild.refusal``)."""
    if plan.tp == 1:
        return ()
    builds = (
        dh.DraftHeadBuild(
            requests=n,
            positions=plan.block_rows,
            vocab_shard_size=config.vocab_size // plan.tp,
            hidden=config.hidden_size,
            rank_r=config.dspark_markov_rank,
            tp=plan.tp,
            from_state=True,
            gather_cols=plan.shard(n * plan.block_rows),
            layer_pushes=plan.collapse_listed(n * plan.block_rows),
            eps=float(config.rms_norm_eps),
            confidence=True,
            ep=plan.ep,
            moe_tp=plan.moe_tp,
        )
        for n in range(1, plan.max_rows // plan.block_rows + 1)
    )
    return tuple(key for key in builds if key.refusal() is None)


def _draft(shapes, width, experts, topk, deploy: Deploy, config) -> StepPlan:
    """The DSpark draft's plan of its stages' ``shapes``: blocks of ``width``
    rows, its routing (``experts`` / ``topk``), window-only attention over its
    window and its whole block, no indexer, no compressor, no check or
    timeline build, on ``deploy``; its head from its text ``config``
    (``_draft_head_keys``)."""
    pool = deploy_pool(config, deploy)
    plan = _draft_stages(shapes, width, experts, topk, deploy, pool)
    heads = _draft_head_keys(plan, config)
    return replace(
        plan, draft_head_keys=heads, draft_race_keys=_draft_race_keys(heads, deploy)
    )


# The GPU the mono draft head's race builds are planned for (its kernels'
# target, the race's default one: ``targets.DEFAULT_RACE_ARCHS``); the GPU
# the draft runs on is the arming's (``DSparkLossless._arm_race``), and a
# race build serves only a block the armed race drafts (``race_head``).
RACE_HEAD_ARCH = DEFAULT_RACE_ARCHS[0]


def _draft_race_keys(heads: tuple, deploy: Deploy) -> tuple:
    """The race builds of the head builds ``heads`` (``race_head_keys``)
    where the lossless race draft can arm on ``deploy``:
    ``ATOM_SPEC_LOSSLESS_SAMPLING`` on, the race switch on for
    ``RACE_HEAD_ARCH`` (``race_sample.race_disabled_reason``),
    ``ATOM_SPEC_LOSSLESS_RACE_HEAD`` on, and the deployment terms the arming
    reads (``race_plan.race_unsupported_reason``: no confidence scheduler, at
    most ``race_plan.SLOTS - 1`` drafts a request)."""
    from atom.utils import envs

    if not (envs.ATOM_SPEC_LOSSLESS_SAMPLING and envs.ATOM_SPEC_LOSSLESS_RACE_HEAD):
        return ()
    # imported here: the race draft's module imports Triton
    from atom.model_ops.spec_sampling.draft import race_sample

    if race_sample.race_disabled_reason(RACE_HEAD_ARCH) is not None:
        return ()
    steps = deploy.num_speculative_tokens
    return race_head_keys(heads, deploy.confidence_schedule, steps)


def race_head_keys(heads: tuple, confidence_schedule=False, steps=1) -> tuple:
    """The race builds of the head builds ``heads`` up to the race draft's
    batch (``race_sample.race_max_rows``) where
    ``race_plan.race_unsupported_reason`` lets the race arm on
    ``RACE_HEAD_ARCH`` (its shard at most ``RACE_REF_SHARD`` ids, so TP8;
    ``confidence_schedule`` and ``steps`` drafts a request), whatever arms
    them (``_draft_race_keys``, the served plan's; ``contract.deployed_jobs``
    checks them in every deployment); a request count its build refuses left
    out."""
    # imported here: the race draft's module imports Triton
    from atom.model_ops.spec_sampling.draft import race_sample
    from atom.spec_decode.draft_q_staging import race_takes_block

    def arms(key):
        vocab = key.vocab_shard_size * key.tp
        reason = race_plan.race_unsupported_reason(
            key.tp, confidence_schedule, RACE_HEAD_ARCH, steps, vocab
        )
        return reason is None

    race_rows = race_sample.race_max_rows()
    builds = (
        replace(key, race=True, greedy_eps=SAMPLER_EPS)
        for key in heads
        # the race work's bound, by the one predicate the staging and the
        # draft head take (`race_takes_block`)
        if arms(key) and race_takes_block(key.requests, race_rows)
    )
    return tuple(key for key in builds if key.refusal() is None)


def _draft_stages(shapes, width, experts, topk, deploy: Deploy, pool) -> StepPlan:
    tp, dp = deploy.tp, deploy.dp
    max_rows = widest_step(dp, deploy.ep_on, deploy.mega, width)
    return StepPlan(
        layers=tuple(shapes),
        draft=True,
        tp=tp,
        dp=dp,
        ep=tp * dp if deploy.ep_on else 1,
        moe_tp=1 if deploy.ep_on else dp,
        mega_moe=dp > 1 and deploy.mega,
        kv_fp8=deploy.kv_fp8,
        index_bound_max=0,
        index_fp4=False,
        index_layout="fp8",
        aux_layer_ids=(),
        experts=experts,
        topk=topk,
        max_rows=max_rows,
        tok_par_from=max_rows + 1,
        # every stage's residual column-sharded where it pays
        # (``DRAFT_SHARD_TPS``), its columns gathered by the draft head
        # (``DraftHeadBuild.gather_cols``) or a column gather
        shards=tp in DRAFT_SHARD_TPS and dp == 1,
        check=False,
        split_k2=False,
        timeline=False,
        debug=deploy.debug,
        attn_sel=False,
        block_rows=width,
        embed_peer=deploy.embed_peer,
        compress_eps=(),
        page_tokens=pool[0],
        ring_slots=pool[1],
        compress_ring=pool[2],
        table_cols=table_columns(deploy),
    )


def _model_shapes(specs, blocks, served) -> list:
    return [
        _shape(
            spec,
            indexes=block.attn.indexer is not None,
            compressor=block.attn.compressor is not None,
            engram=block.engram is not None,
            served=served,
        )
        for spec, block in zip(specs, blocks)
    ]


def of_target(model, deploy: Deploy) -> StepPlan:
    """The target's plan from the loaded ``model``: its topology and modules,
    its compressors' norms as the launch binds them (``compress_norms``; none
    in check mode, which runs the original compressor)."""
    norms = {}
    if not deploy.check:
        norms = {
            spec.layer_id: got
            for spec, block in zip(model.topology, model.layers)
            if (got := compress_norms(block.attn)) is not None
        }
    eps, served = served_norms(norms)
    shapes = _model_shapes(model.topology, model.layers, served)
    return _target(shapes, eps, deploy, model.config)


def of_draft(draft, deploy: Deploy) -> StepPlan:
    """The DSpark draft's plan from the loaded ``draft`` model."""
    specs = [block.attn.spec for block in draft.mtp]
    config = draft.config
    return _draft(
        _model_shapes(specs, draft.mtp, {}),
        draft.block_size,
        config.dspark_n_routed_experts,
        config.dspark_num_experts_per_tok,
        deploy,
        config,
    )


def _config_shapes(config, specs, served) -> list:
    # as the model builds its layers: an indexer on FULL / REINDEX layers and
    # a compressor on FULL ones (``Attention``), an Engram on
    # ``engram_layer_ids`` (``Block``)
    return [
        _shape(
            spec,
            indexes=spec.mode in FEEDS_INDEX,
            compressor=spec.mode == AttentionMode.FULL,
            engram=spec.layer_id in config.engram_layer_ids,
            served=served,
        )
        for spec in specs
    ]


def of_target_config(config, deploy: Deploy) -> StepPlan:
    """The target's plan from its HF text ``config`` (``normalize_hf_config``),
    its layers as the model builds them (``config_compress_norms``)."""
    specs = build_attention_topology(config)[: config.num_hidden_layers]
    norms = {}
    if not deploy.check:
        norms = {
            spec.layer_id: got
            for spec in specs
            if (got := config_compress_norms(config, spec)) is not None
        }
    eps, served = served_norms(norms)
    return _target(_config_shapes(config, specs, served), eps, deploy, config)


def of_draft_config(config, deploy: Deploy) -> StepPlan:
    """The DSpark draft's plan from the HF text ``config``: its stages the
    topology past the backbone (``DeepseekV41DSpark``)."""
    specs = build_attention_topology(config)[config.num_hidden_layers :]
    return _draft(
        _config_shapes(config, specs, {}),
        config.dspark_block_size,
        config.dspark_n_routed_experts,
        config.dspark_num_experts_per_tok,
        deploy,
        config,
    )
