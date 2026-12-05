# SPDX-License-Identifier: MIT
"""Ulysses SP integration for AITER's MegaMoeTP ag_rs kernel.

Enabled by `--moe-backend mega` with `--sequence-parallel-size` > 1. On pure TP
(no EP, no SP) it runs the same kernel in its `ar` mode (`TPMegaMoE`), with
the MXFP8 shared expert computed inside the kernel (AITER's ``w1_shared``);
with MiniMax-M3's sequence-parallel prefill (``ATOM_M3_SP_PREFILL``) a second
runtime in the `ag_rs` mode serves its SP steps (`SPPrefillMegaMoE`).
Under SP `FusedMoE.forward_impl` hands it the row counts it serves; on TP the
model's MoE block calls it on every step.
One runtime is shared by the sequential MoE layers; its collective buffers and
launch epochs must survive layer/graph boundaries.
Large token shards are tiled locally, with the same tiles on every SP rank.
"""

from __future__ import annotations

import logging
import math

import torch

from atom.distributed.group_agreement import group_max
from atom.utils import envs
from atom.utils.tbo import ubatching

logger = logging.getLogger("atom")


# AITER's largest big-M tier, in local tokens.
MAX_LOCAL_TOKENS = 8192
# AITER compares int32 launch epochs wrap-safe; reset well before they wrap.
RESET_LAUNCHES = 1 << 30
SP_CONFIG = {"comm_mode": "ag_rs", "comm_dtype": "fp8"}
# MiniMax-M3 SP prefill under pure TP: each rank's rows in and out, reduced;
# bf16 collectives, as the NCCL reduce-scatter it replaces, MXFP4 activations.
SP_PREFILL_CONFIG = {"comm_mode": "ag_rs", "comm_dtype": "bf16", "act_dtype": "fp4"}
# SP prefill's row alignment (`sp_prefill._ROW_ALIGN`).
SP_ROW_ALIGN = 32
# bf16 collectives (lossless, as the standard MoE's all-reduce), a16w4 below
# 256 rows; the big-M path from AITER's smallest tuned big-M batch.
TP_CONFIG = {
    "comm_mode": "ar",
    "comm_dtype": "bf16",
    "ar_gather": "bf16",
    "act_dtype": "auto",
}


def local_token_tile(max_num_batched_tokens, world_size):
    """Rows per launch: the largest local shard, within AITER's supported range."""
    return min(math.ceil(max_num_batched_tokens / world_size), MAX_LOCAL_TOKENS)


def _weights(layer, shared=None):
    """MegaMoeTP's weight kwargs: the layer's MXFP4 experts, and on TP the
    MXFP8 shared expert ``shared`` its MoE block owns, in the layout of
    AITER's kernel (`tp_shared_expert_weights`)."""
    weights = {
        "w1": layer.w13_weight,
        "w1_scale": layer.w13_weight_scale,
        "w2": layer.w2_weight,
        "w2_scale": layer.w2_weight_scale,
    }
    if shared is not None:
        weights.update(shared)
    return weights


def tp_shared_expert_weights(w1, w1_scale, w2, w2_scale):
    """A TP MegaMoE layer's MXFP8 shared expert (this rank's shard, row-major
    as loaded: ``w1`` [2 I, H] gate rows then up rows, ``w2`` [H, I], e8m0
    scales per 32) in the layout AITER's MegaMoeTP takes as ``w1_shared`` ...
    ``w2_shared_scale``."""
    from aiter.ops.flydsl.mega_moe_tp import shuffle_weight_mega_fp8
    from aiter.utility.fp4_utils import e8m0_shuffle

    for name, weight, scale in (("w1", w1, w1_scale), ("w2", w2, w2_scale)):
        if (
            weight.dim() != 2
            or weight.dtype != torch.float8_e4m3fn
            or scale.element_size() != 1
            or tuple(scale.shape) != (weight.shape[0], weight.shape[1] // 32)
        ):
            raise ValueError(
                f"TP MegaMoE: the shared expert's {name} is not a row-major MXFP8 "
                f"weight ({tuple(weight.shape)} {weight.dtype}, scale "
                f"{tuple(scale.shape)} {scale.dtype})"
            )
    e8m0 = torch.float8_e8m0fnu
    return {
        "w1_shared": shuffle_weight_mega_fp8(w1),
        "w1_shared_scale": e8m0_shuffle(w1_scale.view(e8m0)),
        "w2_shared": shuffle_weight_mega_fp8(w2),
        "w2_shared_scale": e8m0_shuffle(w2_scale.view(e8m0)),
    }


def _unsupported_layer(layer, tp=False, shared=None):
    """Why MegaMoeTP cannot serve this FusedMoE layer, or None. ``tp``: TP
    MegaMoE, whose shared expert is ``shared``, the MXFP8 one the layer's MoE
    block owns (`tp_shared_experts`), not one fused into the MXFP4 experts."""
    from aiter import ActivationType, QuantType, dtypes

    from atom.model_ops.moe import Mxfp4MoEMethod

    method = layer.quant_method
    if (
        type(method) is not Mxfp4MoEMethod
        or method.quant_type != QuantType.per_1x32
        or method.quant_dtype != dtypes.fp4x2
        or method.is_guinterleave
        or method.use_triton
        or method.use_triton_decode
        or method.use_triton_ep
        or method.fused_experts is not None
        or method.hidden_pad != 0
        or method.intermediate_pad != 0
    ):
        return "needs MXFP4 FlyDSL experts without Triton MoE, GU interleave or padding"
    # TP: the kernel all-reduces; a FusedMoE that also reduced would do it twice.
    if (
        layer.reduce_results
        or layer.expert_layout.uses_dispatch_remap
        or layer.expert_layout.shared_is_routed
    ):
        return "needs unreduced experts without dispatch remapping"
    # AITER counts the last expert apart, as the one shared expert.
    if tp:
        if layer.num_fused_shared_experts != 0:
            return (
                "needs the MXFP8 shared expert kept apart, not fused into the "
                "MXFP4 experts (unset ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4)"
            )
        if shared is None:
            return "needs the MoE block's MXFP8 shared expert (tp_mega_shared)"
        # (TPMegaMoE._routes runs this routing itself)
        if (
            layer.scoring_func != "sigmoid"
            or layer.use_grouped_topk
            or layer.custom_routing_function is not None
        ):
            return "needs sigmoid top-k routing without groups or a custom function"
    elif layer.num_fused_shared_experts != 1:
        return "needs SwiGLU experts with one fused shared expert and no biases"
    if (
        layer.apply_router_weight_on_input
        or layer.activation != ActivationType.Swiglu
        or layer.w13_bias is not None
        or layer.w2_bias is not None
        or layer.w13_input_scale is not None
        or layer.w2_input_scale is not None
    ):
        return "needs SwiGLU experts with one fused shared expert and no biases"
    hidden = layer.hidden_size
    inter = layer.intermediate_size_per_partition
    experts = layer.local_num_experts
    for name, shape in (
        ("w13_weight", (experts, 2 * inter, hidden // 2)),
        ("w2_weight", (experts, hidden, inter // 2)),
        ("w13_weight_scale", (experts * 2 * inter, hidden // 32)),
        ("w2_weight_scale", (experts * hidden, inter // 32)),
    ):
        value = getattr(layer, name)
        if (
            tuple(value.shape) != shape
            or value.element_size() != 1
            or (name.endswith("weight") and not getattr(value, "is_shuffled", False))
        ):
            return f"{name} has an incompatible layout"
    return None


class SPMegaMoE:
    """Shared collective runtime; outputs own their storage across layer calls."""

    name = "SP MegaMoE"

    def __init__(self, runtime, layer, num_layers, group):
        self.runtime = runtime
        # The layers share one expert format, so one of them decides for all.
        self.layer = layer
        self.num_layers = num_layers
        self.launches = 0
        # The SP CPU group, to agree on timeouts before the collective reset().
        self.group = group
        # Host copy of the runtime's sticky timeout bits, and the event after it.
        self._errors = self._errors_copied = None
        # A copy not read yet; launches enqueued after the last copy.
        self._copy_pending = self._uncopied = False
        self._runs = {}
        self.failed = False

    def _timed_out(self, bits):
        self.failed = True
        raise RuntimeError(
            f"{self.name} rank {self.runtime.cfg.rank}: a MegaMoeTP wait timed out "
            f"(error bits {bits:#x}); the output of a recent step is invalid."
        )

    def _raise_on_timeout(self):
        """Fail on a timed-out launch of an earlier step, without a host sync.

        A timeout invalidates that step's output and the KV written from it, and
        its bits are only cleared by the collective reset(), so it is fatal.
        """
        if self._copy_pending:
            if not self._errors_copied.query():
                return
            self._copy_pending = False
            if self._errors.item():
                self._timed_out(self._errors.item())
        if not self._uncopied:
            return
        flag = self.runtime.error_flag()
        if self._errors is None:
            self._errors = torch.empty_like(flag, device="cpu").pin_memory()
            self._errors_copied = torch.cuda.Event()
        self._errors.copy_(flag, non_blocking=True)
        self._errors_copied.record()
        self._copy_pending, self._uncopied = True, False

    def before_step(self, rows):
        """Host bookkeeping before a model step, eager or graph replay.

        Raises if an earlier step's wait timed out (read through an async
        GPU->CPU copy, no host sync), then counts this step's launches. Every
        RESET_LAUNCHES launches it syncs the host on the error bits, agreed
        over the SP group, and runs the collective reset(). ``rows`` is this
        rank's share of the step's padded tokens; a step that keeps the native
        MoE launches nothing. Capture warmups call the model directly and go
        uncounted, which RESET_LAUNCHES' margin absorbs.
        """
        self._raise_on_timeout()
        if not self.runs(rows):
            return
        self._uncopied = True
        self.launches += self.num_layers * math.ceil(
            rows / self.runtime.max_local_tokens
        )
        if self.launches >= RESET_LAUNCHES:
            # reset() clears bits the copy above may not have read yet: read
            # them now, on every SP rank, which all run the same steps.
            bits = group_max(self.runtime.poll_errors(), self.group)
            if bits:
                self._timed_out(bits)
            self.runtime.reset()
            self.launches = 0

    def after_warmup(self, stage="startup warmup forward"):
        """Collective over the group, on every rank right after the startup
        dummy forward (`ModelRunner.warmup_model`) and again after CUDA-graph
        capture (`capture_cudagraph`), whose warmup runs call the model
        directly, outside `before_step`.

        The dummy forward is the first big-M launch through the model, and a
        rank's first-forward JIT can lag its peers past AITER's wait timeout;
        capture runs decode shapes for the first time. The sticky bit such a
        lag leaves would otherwise surface only in a real step's
        `before_step`, failing the first requests. Those outputs are
        discarded, so a timeout there costs nothing but the collective
        reset(): the ranks agree on the bits and, if any rank timed out, reset
        together and serving starts clean. reset() zeroes the bits itself
        (AITER's ctrl words), so they are not polled again after it.
        """
        # Settle the launches and any copy of the bits still in flight; a copy
        # read after the reset would raise on stale bits.
        torch.cuda.synchronize()
        self._copy_pending = self._uncopied = False
        bits = group_max(self.runtime.poll_errors(), self.group)
        if not bits:
            return
        logger.warning(
            "%s rank %d: a MegaMoeTP wait timed out during the %s (error bits "
            "%#x, a rank's first run of a shape lagging its peers); resetting "
            "the runtime on every rank.",
            self.name,
            self.runtime.cfg.rank,
            stage,
            bits,
        )
        self.runtime.reset()
        self.launches = 0

    def close(self):
        """Collective over the SP group: every rank calls it before the group
        is destroyed. Skipped after a timeout, which peers may not have seen:
        its CPU barrier would block this rank's exit instead."""
        if not self.failed:
            self.runtime.close()

    def runs(self, rows):
        """Whether MegaMoE takes a step: only where the native MoE quantizes
        activations to FP4 too. Small decode batches keep BF16 activations,
        which this MegaMoE kernel cannot produce.

        ``rows`` is this rank's share of the padded tokens; the decision is
        on the global count, as the native SP gather sees it, so every rank
        makes the same one.
        """
        runs = self._runs.get(rows)
        if runs is None:
            from aiter import dtypes

            method = self.layer.quant_method
            tokens = rows * self.runtime.cfg.world_size
            runs = method.activation_dtype(self.layer, tokens) == dtypes.fp4x2
            self._runs[rows] = runs
        return runs

    @staticmethod
    def _route(layer, hidden_states, router_logits):
        method = layer.quant_method
        weights, ids = method.select_experts(layer, hidden_states, router_logits)
        return method.place_experts(layer, weights, ids)

    def forward(self, layer, hidden_states, router_logits):
        """The layer's output, shared expert included, for rows `runs` takes."""
        rows = hidden_states.shape[0]
        weights, ids = self._route(layer, hidden_states, router_logits)
        self.runtime.set_weights(**_weights(layer))
        out = torch.empty_like(hidden_states)
        tile = self.runtime.max_local_tokens
        for start in range(0, rows, tile):
            sl = slice(start, min(start + tile, rows))
            self.runtime.forward(hidden_states[sl], weights[sl], ids[sl], out=out[sl])
        return out


class TPMegaMoE(SPMegaMoE):
    """Pure TP: every rank holds the same rows. Every step, one launch a layer
    runs the routed experts, the MXFP8 shared expert and the all-reduce (the
    kernel's `ar` mode), so the MoE block's output is all-reduced. AITER picks
    the schedule (small-M, LB, big-M) and its launch config per step from its
    own tuned tables.
    """

    name = "TP MegaMoE"

    def __init__(self, runtime, layer, num_layers, group):
        super().__init__(runtime, layer, num_layers, group)
        # The SP prefill backend (`SPPrefillMegaMoE`), when SP prefill runs.
        self.sp: SPPrefillMegaMoE | None = None
        self._tbo_seen = False
        tp = runtime.cfg.world_size
        self.max_rows = runtime.max_local_tokens * tp
        self.tp = tp
        # Global rows from which AITER runs its big-M kernel (0: never, also
        # when the step budget stays below it): `ar` splits a step's rows
        # `ceil(rows / tp)` a rank, big-M from `bigm_m` local rows.
        bigm_rows = (runtime.bigm_m - 1) * tp + 1 if runtime.bigm_m else 0
        self.bigm_rows = bigm_rows if bigm_rows <= self.max_rows else 0
        # Coverage: steps / rows per AITER path.
        self.coverage: dict[str, list[int]] = {}
        self._steps = 0
        # The routing with the shared expert appended (last expert, weight 1),
        # for every step, eager or graph-captured: one persistent pair of
        # max_rows rows, allocated here, before the KV pool is sized, and
        # sliced `[:rows]`. A slice keeps the base address, so a captured
        # graph replays against it (graphs replay one at a time; a prefill TBO
        # step's micro-batches use it in turn on the one compute stream, each
        # launch exclusive, `tbo_exclusive`), and its shared column (index
        # `top_k`, which `topk_gating` never writes) is filled once, here.
        self._route_scratch = self._new_route_pair(
            layer, self.max_rows, layer.top_k, layer.w13_weight.device
        )
        # The small-batch engine takes a multiple of tp rows; AITER would pad
        # any other count into a copy it keeps per row count, so a step is
        # padded here instead, into one persistent activation buffer for the
        # largest small-engine step (big-M splits uneven rows itself, keeping
        # nothing).
        small_rows = self.bigm_rows - 1 if self.bigm_rows else self.max_rows
        self._pad_x = torch.empty(
            (math.ceil(small_rows / tp) * tp, layer.hidden_size),
            dtype=torch.bfloat16,
            device=layer.w13_weight.device,
        )

    def _big(self, rows):
        return bool(self.bigm_rows) and self.bigm_rows <= rows

    def runs(self, rows):
        """Every step: the backend has no fallback. (A step above `max_rows`
        cannot occur: `initialize_sp_mega_moe` refuses a step budget past it.)"""
        return True

    def tier(self, rows):
        """AITER's path for a `rows`-row step, for the coverage log."""
        return "big-M" if self._big(rows) else "small-batch engine"

    def before_step(self, rows):
        if rows > 0:
            entry = self.coverage.setdefault(self.tier(rows), [0, 0])
            entry[0] += 1
            entry[1] += rows
            self._steps += 1
            if self._steps % 5000 == 0 and self.runtime.cfg.rank == 0:
                logger.info("%s coverage: %s", self.name, self.coverage_summary())
        # SP prefill's runtime too, every step: after a timed-out SP prefill
        # launch the engine may only run TP steps (decode, native-TBO prefill),
        # which never reach its own before_step. Polled without counting.
        if self.sp is not None:
            self.sp._raise_on_timeout()
        # One launch a layer.
        super().before_step(1 if rows > 0 else 0)

    def coverage_summary(self):
        """Per tier: steps / rows (the host counts every step, replays
        included; a mono decode step, which bypasses the MoE layers, counts
        under the tier of its row count)."""
        return "; ".join(
            f"{tier} {steps} steps / {rows} rows"
            for tier, (steps, rows) in sorted(self.coverage.items())
        )

    def _routes(self, layer, router_logits, padded=None):
        """The routing as AITER takes it: the top-k routed experts, weights
        scaled by the routed scaling factor (the standard MoE scales their sum
        instead), then the shared expert, AITER's last expert, at weight 1.
        One routing launch, as the standard MoE's: `topk_gating` writes the
        routed columns of the first `rows` rows of the persistent route
        scratch, whose shared column it leaves as filled at init. ``padded``
        (> rows): the pair spans that many rows, the pad rows routed nowhere
        but to the shared expert (their activations are zero)."""
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        rows = router_logits.shape[0]
        weights, ids = self._route_pair(padded or rows)
        # (as FusedMoE.select_experts: rows past the step's real count -> -1)
        _topk_routes(
            layer, router_logits, weights, ids, pass_scheduled_tokens_gpu(rows)
        )
        if padded and padded > rows:
            _route_nowhere(layer, weights, ids, rows)
        return weights, ids

    def _route_pair(self, rows):
        """The `(weights, ids)` pair `_routes` fills for a `rows`-row step:
        the first `rows` rows of the one persistent scratch, so no step, eager
        or captured, allocates routing memory."""
        if rows > self.max_rows:
            raise ValueError(
                f"{self.name}: a {rows}-row step exceeds the {self.max_rows} "
                "rows the route scratch holds"
            )
        weights, ids = self._route_scratch
        return weights[:rows], ids[:rows]

    @staticmethod
    def _new_route_pair(layer, rows, top_k, device):
        """A `(weights, ids)` pair of `rows` rows whose shared column -- index
        `top_k`, the one column `topk_gating` does not overwrite -- is id
        `local_num_experts` at weight 1.0 (every column starts there; the routed
        columns are overwritten each step)."""
        return (
            torch.ones((rows, top_k + 1), dtype=torch.float32, device=device),
            torch.full(
                (rows, top_k + 1),
                layer.local_num_experts,
                dtype=torch.int32,
                device=device,
            ),
        )

    def forward(self, layer, hidden_states, router_logits, shared):
        """The MoE block's all-reduced output (routed + the MXFP8 shared
        expert ``shared``, which the block owns). Raises while a CUDA graph
        records a step on AITER's big-M path, which cannot be captured: the
        capture sizes must stay below `bigm_rows` (graphs are recorded at
        startup, so this refuses the deployment there)."""
        rows = hidden_states.shape[0]
        # The pad buffer and AITER's kernel take bf16 activations: a padded and
        # an unpadded step must see the same input.
        if hidden_states.dtype != self._pad_x.dtype:
            raise ValueError(
                f"{self.name}: {hidden_states.dtype} activations, expected "
                f"{self._pad_x.dtype}"
            )
        if self._big(rows) and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"--moe-backend mega on pure TP: a {rows}-row CUDA graph reaches "
                f"AITER's big-M path (from {self.bigm_rows} rows), which cannot "
                f"be captured; keep every capture size (--cuda-graph-sizes, "
                f"ATOM_TOKEN_GRAPH_SIZES, x the speculative tokens per request) "
                f"below {self.bigm_rows} rows"
            )
        if not self._tbo_seen and ubatching.tbo_active():
            self._tbo_seen = True
            if self.runtime.cfg.rank == 0:
                logger.info("%s: first TBO step (exclusive), %d rows", self.name, rows)
        self.runtime.set_weights(**_weights(layer, shared))
        out = torch.empty_like(hidden_states)
        if rows % self.tp == 0 or self._big(rows):
            weights, ids = self._routes(layer, router_logits)
            ubatching.tbo_exclusive(
                self.runtime.forward, hidden_states, weights, ids, out
            )
            return out
        # The small engine's rows up to a multiple of tp, in the persistent
        # buffers: zero activations, routed to no expert; their outputs dropped.
        padded = rows + self.tp - rows % self.tp
        weights, ids = self._routes(layer, router_logits, padded)
        x = self._pad_x[:padded]
        x[:rows].copy_(hidden_states)
        x[rows:].zero_()
        # (out=None: a view of AITER's output buffer, valid until its next
        # forward, of the padded rows)
        out.copy_(ubatching.tbo_exclusive(self.runtime.forward, x, weights, ids)[:rows])
        return out

    def after_warmup(self, stage="startup warmup forward"):
        """Both runtimes, TP MegaMoE's and SP prefill's (`SPMegaMoE.after_warmup`)."""
        super().after_warmup(stage)
        if self.sp is not None:
            self.sp.after_warmup(stage)

    def close(self):
        if self.coverage and self.runtime.cfg.rank == 0:
            logger.info("%s coverage: %s", self.name, self.coverage_summary())
        # After a timeout in either runtime, neither collective close runs:
        # peers may not have seen it, and the healthy one's barrier would
        # block this rank's exit too.
        if self.sp is not None and self.sp.failed:
            self.failed = True
        if self.failed:
            return
        if self.sp is not None:
            self.sp.close()
        super().close()


def _topk_routes(layer, router_logits, weights, ids, num_valid_rows):
    """`topk_gating` into the routed columns of the first ``rows`` rows of a
    `TPMegaMoE._new_route_pair` pair: the top-k routed experts, weights scaled
    by the routed scaling factor (the shared column is left as is)."""
    from aiter import topk_gating

    rows, top_k = router_logits.shape[0], layer.top_k
    topk_gating(
        weights[:rows, :top_k],
        ids[:rows, :top_k],
        router_logits,
        layer.e_score_correction_bias,
        layer.renormalize,
        layer.routed_scaling_factor,
        score_func=layer.scoring_func,
        num_valid_rows=num_valid_rows,
    )


def _route_nowhere(layer, weights, ids, start):
    """Rows from ``start`` on routed to no routed expert (the shared one only)."""
    weights[start:, : layer.top_k].zero_()
    ids[start:, : layer.top_k].fill_(-1)


class SPPrefillMegaMoE(SPMegaMoE):
    """MiniMax-M3 sequence-parallel prefill under pure TP (`sp_prefill`): each
    rank passes its own rows of the residual stream, the same count on every
    rank, and gets them back reduced -- the routed experts, the MXFP8 shared
    expert and the reduce-scatter in one launch (the kernel's `ag_rs` mode),
    in place of SP's all-gather, TP-partial FFN and reduce-scatter. A second
    runtime beside TP MegaMoE's (AITER fixes the mode per runtime); the engine
    picks it on the steps `sp_prefill.plan_model` runs SP, TP MegaMoE on the
    rest."""

    name = "SP-prefill MegaMoE"

    def __init__(self, runtime, layer, num_layers, group):
        super().__init__(runtime, layer, num_layers, group)
        # Local rows of the largest SP step it takes (a multiple of SP's row
        # alignment; `sp_prefill` plans no larger step on it).
        self.max_rows = runtime.max_local_tokens // SP_ROW_ALIGN * SP_ROW_ALIGN
        # As TP MegaMoE's: one persistent routing pair, shared column filled
        # once; a TBO step's micro-batches use it in turn on the compute stream.
        self._route_scratch = TPMegaMoE._new_route_pair(
            layer, self.max_rows, layer.top_k, layer.w13_weight.device
        )
        self._seen: set[bool] = set()

    def runs(self, rows):
        return True

    def before_step(self, rows):
        """Once per SP step (each TBO micro-batch's): the launch count, the
        timeout check; rank 0 logs the first step outside and under TBO."""
        tbo = ubatching.tbo_active()
        if tbo not in self._seen:
            self._seen.add(tbo)
            if self.runtime.cfg.rank == 0:
                logger.info(
                    "%s: first %s step, %d local rows",
                    self.name,
                    "TBO (exclusive)" if tbo else "SP",
                    rows,
                )
        super().before_step(rows)

    def forward(self, layer, hidden_states, router_logits, shared, real_rows):
        """This rank's ``hidden_states`` rows of an SP step through the MoE
        block, reduced over the TP group; rows from ``real_rows`` on (the
        step's pad rows) are routed to the shared expert only. Exclusive under
        TBO (`tbo_exclusive`): the persistent kernel must not share the GPU."""
        rows = hidden_states.shape[0]
        if rows > self.max_rows:
            raise ValueError(
                f"{self.name}: {rows} local rows exceed the {self.max_rows} " "it holds"
            )
        weights, ids = (x[:rows] for x in self._route_scratch)
        _topk_routes(layer, router_logits, weights, ids, None)
        if real_rows < rows:
            _route_nowhere(layer, weights, ids, real_rows)
        self.runtime.set_weights(**_weights(layer, shared))
        out = torch.empty_like(hidden_states)
        ubatching.tbo_exclusive(self.runtime.forward, hidden_states, weights, ids, out)
        return out


def tp_mega_moe_selected(config):
    """`--moe-backend mega` on pure TP; EP runs the MoRI MegaMoE."""
    return (
        config.moe_backend == "mega"
        and config.sequence_parallel_size == 1
        and not config.enable_expert_parallel
    )


def tp_local_token_tile(max_num_batched_tokens, world_size):
    """Local rows of the largest TP step (AITER's big-M path covers up to
    MAX_LOCAL_TOKENS a rank)."""
    rows = max(max_num_batched_tokens, world_size)
    return min(math.ceil(rows / world_size), MAX_LOCAL_TOKENS)


def _unsupported_config(config):
    # Config._init_sequence_parallel and _init_moe_backend refuse the rest.
    if config.eplb_enable or config.fake_eplb:
        return "needs static expert placement, without EPLB"
    return None


def _model_layers(model):
    """The FusedMoE layers, by the slot each one has for the backend.

    Not `isinstance(module, FusedMoE)`: that name is the plugin-mode lazy
    wrapper, a subclass the built layers are not instances of.
    """
    return [module for module in model.modules() if hasattr(module, "sp_mega_moe")]


def tp_shared_experts(model):
    """TP MegaMoE: each FusedMoE layer's MXFP8 shared expert, in AITER's
    layout, from the MoE block that owns both (``experts`` and the
    ``tp_mega_shared`` kwargs, see `tp_shared_expert_weights`)."""
    return {
        block.experts: block.tp_mega_shared
        for block in model.modules()
        if getattr(block, "tp_mega_shared", None) is not None
    }


def _plan(config, layers, shared=None):
    """`(hidden, inter, experts, top_k, activation, swiglu_limit)` when MegaMoeTP
    can run every layer, else why not. ``shared``: on TP, each layer's MXFP8
    shared expert (`tp_shared_experts`); None under SP."""
    reason = _unsupported_config(config)
    if reason is not None:
        return reason
    tp = shared is not None
    for layer in layers:
        reason = _unsupported_layer(layer, tp, shared.get(layer) if tp else None)
        if reason is not None:
            return f"{layer.prefix}: {reason}"
    shapes = {
        (
            layer.hidden_size,
            layer.intermediate_size_per_partition,
            layer.local_num_experts,
            layer.top_k,
            layer.activation,
            float(getattr(layer, "swiglu_limit", 0.0)),
        )
        for layer in layers
    }
    if len(shapes) != 1:
        return "the shared runtime needs one expert shape across layers"
    return shapes.pop()


def _refuse(reason, mode="Ulysses SP"):
    hint = (
        " (on pure TP it serves MiniMax-M3 MoE layers; other models run "
        "MegaMoE with --enable-expert-parallel)"
        if mode == "TP"
        else ""
    )
    return RuntimeError(f"--moe-backend mega with {mode}: {reason}{hint}")


def sp_mega_tbo_mode():
    """``ATOM_M3_SP_MEGA_MOE_TBO``: what an SP prefill step that is also a TBO
    step runs its MoE layers on -- "native" (SP prefill's own MoE path) or
    "exclusive" (SP-prefill MegaMoE, each launch exclusive)."""
    from atom.utils import envs

    mode = envs.ATOM_M3_SP_MEGA_MOE_TBO
    if mode not in ("native", "exclusive"):
        raise ValueError(
            f"ATOM_M3_SP_MEGA_MOE_TBO={mode!r}: expected 'native' or 'exclusive'"
        )
    return mode


def _runs_sp_prefill(model):
    """Whether ``model`` runs MiniMax-M3's sequence-parallel prefill (its
    `sp_prefill.SpState`, known at construction)."""
    return any(
        getattr(getattr(module, "sp_state", None), "supported", False)
        for module in model.modules()
    )


def _warn_mega_quant_ignored(mode):
    """SP and TP MegaMoE never read ``ATOM_MEGA_MOE_QUANT``: only the EP
    MegaMoE method builds its instances from it. Warn rather than refuse, so a
    deployment that already sets it keeps starting."""
    quant = envs.ATOM_MEGA_MOE_QUANT
    if quant != "auto":
        where = "under Ulysses SP (-sp > 1)" if mode != "TP" else "by TP MegaMoE"
        logger.warning(
            "ATOM_MEGA_MOE_QUANT=%s is ignored %s: it chooses its own "
            "activation format; the variable applies to the EP "
            "--moe-backend mega path only.",
            quant,
            where,
        )


def initialize_sp_mega_moe(model, config):
    """After weight processing, before warmup/capture.

    Returns the shared backend (TP MegaMoE on pure TP, SP MegaMoE under Ulysses
    SP), or None when `--moe-backend` is not `mega` or neither mode applies. Raises on every rank when any layer or setting is outside what
    it serves.
    """
    tp = tp_mega_moe_selected(config)
    if config.moe_backend != "mega" or not (tp or config.sequence_parallel_size > 1):
        return
    mode = "TP" if tp else "Ulysses SP"
    _warn_mega_quant_ignored(mode)
    layers = _model_layers(model)
    if not layers:
        raise _refuse("the model has no MoE layers", mode)
    from aiter.dist.parallel_state import get_pcp_group, get_tp_group

    group = get_tp_group() if tp else get_pcp_group()
    shared = tp_shared_experts(model) if tp else None
    plan = _plan(config, layers, shared)
    if isinstance(plan, str):
        raise _refuse(plan, mode)
    hidden, inter, experts, top_k, activation, swiglu_limit = plan
    from aiter.ops.flydsl.mega_moe_tp import (
        MegaMoeTP,
        MegaMoeTPConfig,
        mega_moe_tp_supported,
    )

    # AITER says where its kernel runs; TP MegaMoE was measured there only.
    if tp and not mega_moe_tp_supported():
        raise _refuse("AITER's MegaMoeTP kernel does not run on this GPU", mode)
    # TP: the separate MXFP8 shared expert is one more expert, and one more
    # route per token, in the kernel.
    if tp:
        experts += 1

    def build(mode_config, max_local_rows, warm):
        # A setup failure raises AITER's own exception as is: startup exits,
        # and process teardown frees a half-built runtime (its close() is
        # collective, so a rank that failed alone must not wait in it).
        runtime = MegaMoeTP(
            MegaMoeTPConfig(
                rank=group.rank_in_group,
                world_size=group.world_size,
                model_dim=hidden,
                inter_dim=inter,
                experts=experts,
                topk=top_k + 1,
                max_local_tokens=max_local_rows,
                activation=activation,
                swiglu_limit=swiglu_limit,
                fit_max_local=True,
                **mode_config,
            ),
            **_weights(layers[0], shared[layers[0]] if tp else None),
            group=group.cpu_group,
            device=layers[0].w13_weight.device,
        )
        warm(runtime)
        # The big-M warmup leaves a timed-out wait in the sticky bits only.
        bits = group_max(runtime.poll_errors(), group.cpu_group)
        if bits:
            runtime.close()
            raise _refuse(
                f"a MegaMoeTP warmup wait timed out (error bits {bits:#x})", mode
            )
        return runtime

    def warm_tp(runtime):
        # Every local row count of the small-batch engine, so no graph bucket
        # compiles during capture; it also sets up and warms the big-M path.
        small = runtime.bigm_m - 1 if runtime.bigm_m else runtime.max_local_tokens
        runtime.prepare(range(1, min(small, runtime.max_local_tokens) + 1))

    def warm_all(runtime):
        runtime.prepare_all()

    def warm_sp_prefill(runtime):
        # SP prefill's local row counts (multiples of its row alignment) the
        # small-batch engine takes, so none compiles mid-serving (a compile
        # stalls every rank); it also sets up and warms the big-M path.
        small = runtime.bigm_m - 1 if runtime.bigm_m else runtime.max_local_tokens
        small = min(small, runtime.max_local_tokens)
        runtime.prepare(range(SP_ROW_ALIGN, small + 1, SP_ROW_ALIGN))

    tile = tp_local_token_tile if tp else local_token_tile
    runtime = build(
        TP_CONFIG if tp else SP_CONFIG,
        tile(config.max_num_batched_tokens, group.world_size),
        warm_tp if tp else warm_all,
    )
    backend = (TPMegaMoE if tp else SPMegaMoE)(
        runtime, layers[0], len(layers), group.cpu_group
    )
    # TP serves every step: the largest one must fit what the runtime holds.
    if tp and config.max_num_batched_tokens > backend.max_rows:
        runtime.close()
        raise _refuse(
            f"a {config.max_num_batched_tokens}-row step exceeds the "
            f"{backend.max_rows} rows MegaMoeTP serves; lower "
            f"--max-num-batched-tokens",
            mode,
        )
    # MiniMax-M3 SP prefill (`sp_prefill`): its steps on a second runtime, in
    # the ag_rs mode, sized for the largest SP step's local rows.
    if tp and _runs_sp_prefill(model):
        local = math.ceil(config.max_num_batched_tokens / group.world_size)
        local = math.ceil(local / SP_ROW_ALIGN) * SP_ROW_ALIGN
        # (A setup failure propagates as is, as `build` does: close() is
        # collective, and a rank that failed alone must not wait in it.)
        sp_runtime = build(
            SP_PREFILL_CONFIG, min(local, MAX_LOCAL_TOKENS), warm_sp_prefill
        )
        backend.sp = SPPrefillMegaMoE(
            sp_runtime, layers[0], len(layers), group.cpu_group
        )
        logger.info(
            "%s enabled: SP prefill steps up to %d local rows, TBO steps %s.",
            backend.sp.name,
            backend.sp.max_rows,
            (
                "on it too (exclusive)"
                if sp_mega_tbo_mode() == "exclusive"
                else "on SP prefill's own MoE path"
            ),
        )
    if tp:
        # TP: the MoE blocks call it (`MiniMaxM3MoE.tp_mega_backend`); their
        # FusedMoE keeps its own forward, which SP prefill's own path runs
        # TP-partial.
        for block in model.modules():
            if getattr(block, "tp_mega_shared", None) is not None:
                block.tp_mega_backend = backend
    else:
        for layer in layers:
            layer.sp_mega_moe = backend
    logger.info(
        "%s enabled: %d layers, one shared runtime, tile=%d local tokens.",
        backend.name,
        len(layers),
        runtime.max_local_tokens,
    )
    return backend
