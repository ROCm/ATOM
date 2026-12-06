# SPDX-License-Identifier: MIT
"""Ulysses SP integration for AITER's MegaMoeTP ag_rs kernel.

Enabled by `--moe-backend mega` with `--sequence-parallel-size` > 1.
`FusedMoE.forward_impl` hands it the row counts it serves, on every MoE layer.
On pure TP the MoE block runs the kernel's `ar` mode every step (`TPMegaMoE`),
and MiniMax-M3's SP prefill steps its `ag_rs` mode (`SPPrefillMegaMoE`).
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
# bf16 collectives, as the NCCL reduce-scatter / all-reduce they replace.
SP_PREFILL_CONFIG = {"comm_mode": "ag_rs", "comm_dtype": "bf16", "act_dtype": "fp4"}
TP_CONFIG = {
    "comm_mode": "ar",
    "comm_dtype": "bf16",
    "ar_gather": "bf16",
    "act_dtype": "auto",
}
# `sp_prefill._ROW_ALIGN`.
SP_ROW_ALIGN = 32


def local_token_tile(max_num_batched_tokens, world_size):
    """Rows per launch: the largest local shard, within AITER's supported range."""
    return min(math.ceil(max_num_batched_tokens / world_size), MAX_LOCAL_TOKENS)


def _weights(layer, shared=None):
    # ``shared``: TP's MXFP8 shared expert (`tp_shared_expert_weights`).
    return {
        "w1": layer.w13_weight,
        "w1_scale": layer.w13_weight_scale,
        "w2": layer.w2_weight,
        "w2_scale": layer.w2_weight_scale,
        **(shared or {}),
    }


def tp_shared_expert_weights(w1, w1_scale, w2, w2_scale):
    """A row-major MXFP8 shared expert (``w1`` [2 I, H] gate then up, ``w2``
    [H, I], e8m0 scales per 32) as AITER's ``w1_shared`` ... kwargs."""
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
    MegaMoE, whose MXFP8 shared expert ``shared`` the MoE block owns."""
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
    if (
        layer.reduce_results
        or layer.expert_layout.uses_dispatch_remap
        or layer.expert_layout.shared_is_routed
    ):
        return "needs unreduced experts without dispatch remapping"
    if tp and layer.num_fused_shared_experts != 0:
        return (
            "needs the MXFP8 shared expert kept apart, not fused into the "
            "MXFP4 experts (unset ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4)"
        )
    if tp and shared is None:
        return "needs the MoE block's MXFP8 shared expert (tp_mega_shared)"
    # `_topk_routes` runs this routing itself.
    if tp and (
        layer.scoring_func != "sigmoid"
        or layer.use_grouped_topk
        or layer.custom_routing_function is not None
    ):
        return "needs sigmoid top-k routing without groups or a custom function"
    # AITER counts the last expert apart, as the one shared expert.
    if (
        layer.num_fused_shared_experts != (0 if tp else 1)
        or layer.apply_router_weight_on_input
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
        # Between begin_warmup() and after_warmup(): steps neither raise nor count.
        self.warming = False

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
        uncounted, which RESET_LAUNCHES' margin absorbs; so do SP-prefill steps
        inside them, whose timeouts after_warmup() agrees on instead.
        """
        if self.warming:
            return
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

    def begin_warmup(self):
        self.warming = True

    def after_warmup(self, stage="startup warmup forward"):
        """Collective, after the startup dummy forward and after graph capture
        (both outside `before_step`): a timeout there, e.g. one rank's first
        JIT lagging its peers, is agreed and reset instead of failing a request."""
        # Settle launches and in-flight copies: a copy read after the reset
        # would raise on stale bits. reset() zeroes the bits itself.
        torch.cuda.synchronize()
        self._copy_pending = self._uncopied = self.warming = False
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


def _new_route_scratch(layer, rows):
    """Persistent `(weights, ids)` routing for steps of up to ``rows`` rows,
    allocated before the KV pool is sized and sliced per step (a slice keeps
    the base address a graph replays against). Its last column, the shared
    expert at weight 1, is filled once: `topk_gating` writes the others."""
    shape, device = (rows, layer.top_k + 1), layer.w13_weight.device
    return (
        torch.ones(shape, dtype=torch.float32, device=device),
        torch.full(shape, layer.local_num_experts, dtype=torch.int32, device=device),
    )


def _topk_routes(layer, router_logits, weights, ids, num_valid_rows):
    """`topk_gating` into the routed columns of the first rows of a route
    scratch, weights scaled by the routed scaling factor."""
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


class TPMegaMoE(SPMegaMoE):
    """Pure TP: one launch a layer runs the routed experts, the MXFP8 shared
    expert and the all-reduce (`ar` mode), every step; AITER picks its path."""

    name = "TP MegaMoE"

    def __init__(self, runtime, layer, num_layers, group):
        super().__init__(runtime, layer, num_layers, group)
        # SP prefill's runtime (`SPPrefillMegaMoE`), when SP prefill runs.
        self.sp: SPPrefillMegaMoE | None = None
        tp = runtime.cfg.world_size
        self.max_rows = runtime.max_local_tokens * tp
        self.tp = tp
        # Global rows from which AITER runs big-M (0: never): `ar` splits a
        # step `ceil(rows / tp)` a rank, big-M from `bigm_m` local rows.
        bigm_rows = (runtime.bigm_m - 1) * tp + 1 if runtime.bigm_m else 0
        self.bigm_rows = bigm_rows if bigm_rows <= self.max_rows else 0
        # Micro-batches of a TBO step share it, each launch exclusive.
        self._route_scratch = _new_route_scratch(layer, self.max_rows)
        # The small engine takes a multiple of tp rows; AITER would keep a
        # padded copy per row count, so steps are padded into this buffer.
        small_rows = self.bigm_rows - 1 if self.bigm_rows else self.max_rows
        self._pad_x = torch.empty(
            (math.ceil(small_rows / tp) * tp, layer.hidden_size),
            dtype=torch.bfloat16,
            device=layer.w13_weight.device,
        )

    def _big(self, rows):
        return bool(self.bigm_rows) and self.bigm_rows <= rows

    def runs(self, rows):
        # Every step (`initialize_sp_mega_moe` refuses a budget past max_rows).
        return True

    def before_step(self, rows):
        # SP prefill's runtime too: after its timeout, TP-only steps must fail.
        if self.sp is not None:
            self.sp._raise_on_timeout()
        # One launch a layer.
        super().before_step(1 if rows > 0 else 0)

    def _routes(self, layer, router_logits, padded=None):
        """The step's routing in the route scratch; rows past the real count,
        up to ``padded``, go to the shared expert only."""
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
        if rows > self.max_rows:
            raise ValueError(
                f"{self.name}: a {rows}-row step exceeds the {self.max_rows} "
                "rows the route scratch holds"
            )
        weights, ids = self._route_scratch
        return weights[:rows], ids[:rows]

    def forward(self, layer, hidden_states, router_logits, shared):
        """The MoE block's all-reduced output, MXFP8 shared expert ``shared``
        included. Big-M cannot be captured: recording it raises at startup."""
        rows = hidden_states.shape[0]
        # A padded and an unpadded step must see the same input.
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
        self.runtime.set_weights(**_weights(layer, shared))
        if rows % self.tp == 0 and not self._big(rows) and not ubatching.tbo_active():
            # A view of AITER's output buffer, valid until its next forward:
            # the next layer's input norm reads it first (no copy out; TP
            # MegaMoE runs without PP, `Config._init_moe_backend`).
            weights, ids = self._routes(layer, router_logits)
            return self.runtime.forward(hidden_states, weights, ids)[:rows]
        out = torch.empty_like(hidden_states)
        if rows % self.tp == 0 or self._big(rows):
            weights, ids = self._routes(layer, router_logits)
            ubatching.tbo_exclusive(
                self.runtime.forward, hidden_states, weights, ids, out
            )
            return out
        # Zero pad rows routed nowhere; out=None returns a view of AITER's
        # output buffer, valid until its next forward.
        padded = rows + self.tp - rows % self.tp
        weights, ids = self._routes(layer, router_logits, padded)
        x = self._pad_x[:padded]
        x[:rows].copy_(hidden_states)
        x[rows:].zero_()
        out.copy_(ubatching.tbo_exclusive(self.runtime.forward, x, weights, ids)[:rows])
        return out

    def begin_warmup(self):
        super().begin_warmup()
        if self.sp is not None:
            self.sp.begin_warmup()

    def after_warmup(self, stage="startup warmup forward"):
        super().after_warmup(stage)
        if self.sp is not None:
            self.sp.after_warmup(stage)

    def close(self):
        # After a timeout in either runtime neither collective close runs.
        if self.sp is not None and self.sp.failed:
            self.failed = True
        if self.failed:
            return
        if self.sp is not None:
            self.sp.close()
        super().close()


class SPPrefillMegaMoE(SPMegaMoE):
    """MiniMax-M3 SP prefill under pure TP (`sp_prefill`): each rank's rows in,
    reduced rows out (`ag_rs` mode), replacing SP's gather, TP-partial FFN and
    reduce-scatter. A second runtime: AITER fixes the mode per runtime."""

    name = "SP-prefill MegaMoE"

    def __init__(self, runtime, layer, num_layers, group):
        super().__init__(runtime, layer, num_layers, group)
        self.max_rows = runtime.max_local_tokens // SP_ROW_ALIGN * SP_ROW_ALIGN
        self._route_scratch = _new_route_scratch(layer, self.max_rows)

    def runs(self, rows):
        return True

    def forward(self, layer, hidden_states, router_logits, shared, real_rows):
        """This rank's rows of an SP step, reduced; rows from ``real_rows`` on
        are pad rows, routed to the shared expert only."""
        rows = hidden_states.shape[0]
        if rows > self.max_rows:
            raise ValueError(
                f"{self.name}: {rows} local rows exceed the {self.max_rows} it holds"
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


def _plan(config, layers, shared=None):
    """`(hidden, inter, experts, top_k, activation, swiglu_limit)` when MegaMoeTP
    can run every layer, else why not. ``shared``: TP's `{layer: shared expert}`."""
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
    """``ATOM_M3_SP_MEGA_MOE_TBO``: an SP prefill TBO step's MoE path."""
    mode = envs.ATOM_M3_SP_MEGA_MOE_TBO
    if mode not in ("native", "exclusive"):
        raise ValueError(
            f"ATOM_M3_SP_MEGA_MOE_TBO={mode!r}: expected 'native' or 'exclusive'"
        )
    return mode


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

    Returns the shared backend (TP MegaMoE on pure TP, SP MegaMoE under SP), or
    None when neither applies. Raises on every rank when any layer or setting
    is outside what it serves.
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
    # TP: each layer's MXFP8 shared expert, from the MoE block owning both.
    blocks = [
        b for b in model.modules() if getattr(b, "tp_mega_shared", None) is not None
    ]
    shared = {b.experts: b.tp_mega_shared for b in blocks} if tp else None
    plan = _plan(config, layers, shared)
    if isinstance(plan, str):
        raise _refuse(plan, mode)
    hidden, inter, experts, top_k, activation, swiglu_limit = plan
    from aiter.ops.flydsl.mega_moe_tp import (
        MegaMoeTP,
        MegaMoeTPConfig,
        mega_moe_tp_supported,
    )

    if tp and not mega_moe_tp_supported():
        raise _refuse("AITER's MegaMoeTP kernel does not run on this GPU", mode)
    # TP: the separate shared expert is one more expert.
    experts += int(tp)

    def build(mode_config, max_local_rows, warm):
        # A setup failure propagates as is, without the collective close():
        # a rank that failed alone must not wait in it.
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
        if warm is None:
            # Every remainder of a local tile, so no graph bucket compiles
            # during capture.
            runtime.prepare_all()
        else:
            # The small engine's row counts (from `warm`, in steps of it), so
            # none compiles mid-serving; this also warms big-M.
            small = runtime.bigm_m - 1 if runtime.bigm_m else runtime.max_local_tokens
            runtime.prepare(range(warm, min(small, runtime.max_local_tokens) + 1, warm))
        # The big-M warmup leaves a timed-out wait in the sticky bits only.
        bits = group_max(runtime.poll_errors(), group.cpu_group)
        if bits:
            runtime.close()
            raise _refuse(
                f"a MegaMoeTP warmup wait timed out (error bits {bits:#x})", mode
            )
        return runtime

    runtime = build(
        TP_CONFIG if tp else SP_CONFIG,
        local_token_tile(config.max_num_batched_tokens, group.world_size),
        1 if tp else None,
    )
    backend = (TPMegaMoE if tp else SPMegaMoE)(
        runtime, layers[0], len(layers), group.cpu_group
    )
    if tp and config.max_num_batched_tokens > backend.max_rows:
        runtime.close()
        raise _refuse(
            f"a {config.max_num_batched_tokens}-row step exceeds the "
            f"{backend.max_rows} rows MegaMoeTP serves; lower "
            f"--max-num-batched-tokens",
            mode,
        )
    # MiniMax-M3 SP prefill (`sp_prefill.SpState`): its steps' local rows.
    if tp and any(
        getattr(getattr(m, "sp_state", None), "supported", False)
        for m in model.modules()
    ):
        local = math.ceil(config.max_num_batched_tokens / group.world_size)
        local = math.ceil(local / SP_ROW_ALIGN) * SP_ROW_ALIGN
        sp_runtime = build(
            SP_PREFILL_CONFIG, min(local, MAX_LOCAL_TOKENS), SP_ROW_ALIGN
        )
        backend.sp = SPPrefillMegaMoE(
            sp_runtime, layers[0], len(layers), group.cpu_group
        )
        logger.info(
            "%s enabled: up to %d local rows, %s on TBO steps.",
            backend.sp.name,
            backend.sp.max_rows,
            sp_mega_tbo_mode(),
        )
    if tp:
        # The MoE blocks call it; their FusedMoE keeps its own forward.
        for block in blocks:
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


def validate_config(config) -> None:
    """``--moe-backend mega``: refuse the settings neither MegaMoE mode serves
    (`runner_hooks.validate_config`, while the config is built)."""
    # Under Ulysses SP, `mega` selects SP MegaMoE (this module) instead.
    if config.sequence_parallel_size > 1:
        return
    if not config.enable_expert_parallel:
        # Pure TP runs the same kernel in its TP mode.
        if (
            config.tensor_parallel_size < 2
            or config.pipeline_parallel_size > 1
            or config.parallel_config.data_parallel_size > 1
            # DP attention turns TP into DP later (layout_engines).
            or config.enable_dp_attention
            or config.prefill_context_parallel_size > 1
        ):
            raise ValueError(
                "moe_backend='mega' without expert parallelism or "
                "--sequence-parallel-size needs TP >= 2 without PP, DP, "
                "DP attention or PCP"
            )
        # Prefill TBO launches run exclusive (`tbo_exclusive`); decode
        # TBO's graph replays cannot.
        if config.enable_tbo_decode:
            raise ValueError(
                "moe_backend='mega' on pure TP does not support decode TBO "
                "(--enable-tbo all)"
            )
        # The shuffled shared-expert copies are derived once, at load.
        if config.weight_sync_runner:
            raise ValueError(
                "moe_backend='mega' on pure TP does not support a runner "
                "that sleeps or syncs weights (AsyncLLMEngine)"
            )
        # RapidServe's decode runner imports its weights over IPC after the
        # MegaMoE setup, which needs them processed.
        if config.enable_rapidserve:
            raise ValueError(
                "moe_backend='mega' on pure TP does not support " "--enable-rapidserve"
            )
        return
    if config.moe_all2all_backend == "rccl":
        raise ValueError(
            "moe_backend='mega' owns its MoRI transport and cannot use the "
            "experimental RCCL prepare/finalize backend"
        )
    # MegaMoE returns each rank the full routed sum of its own rows. Under TP
    # attention every rank holds the same rows, and the MoE's TP all-reduce
    # would add that sum once per rank.
    if config.tensor_parallel_size > 1 and not config.enable_dp_attention:
        raise ValueError(
            "moe_backend='mega' needs distinct rows on each expert-parallel "
            "rank; pass --enable-dp-attention with -tp > 1"
        )


class _RunnerHook:
    """`runner_hooks.RunnerHooks`' view of the shared backend."""

    def __init__(self, backend):
        self.backend = backend

    def before_step(self, running_tokens):
        from atom.distributed.ulysses_sp import sp_local_len

        self.backend.before_step(sp_local_len(running_tokens))

    def begin_warmup(self):
        self.backend.begin_warmup()

    def after_warmup(self, stage=None):
        if stage is None:
            self.backend.after_warmup()
        else:
            self.backend.after_warmup(stage)

    def close(self):
        self.backend.close()


def runner_hook(model, config):
    """`runner_hooks.RunnerHooks`: the shared backend of a loaded model
    (`initialize_sp_mega_moe`), or None."""
    backend = initialize_sp_mega_moe(model, config)
    return None if backend is None else _RunnerHook(backend)
