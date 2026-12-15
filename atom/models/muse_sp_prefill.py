# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Row-sharded ("owner-row", sequence-parallel) prefill for Muse Spark under
TP + EP.

Large prefill steps (``SP_MIN_TOKENS`` rows and up) keep only ``S = ceil(M / world)``
rows of the residual stream on each rank. Per layer:

    heads all-to-all -> o_proj on this rank's rows (whole weight, ``o_proj_full``)
    -> post-attention gate / pre-FFN norm, router, pre_expert_proj / norm on S rows
    -> all-gather (expert input, routing) -> experts + combine on all M rows,
    this rank's 64 experts (unchanged) -> reduce-scatter
    -> post_expert_proj, FFN gate, next input norm on S rows -> all-gather.

Compared with the TP path (every rank holds all M rows of the stream and repeats
the router, ``pre_expert_proj``, ``post_expert_proj`` and the gate / norm chains,
and both ``o_proj`` and the expert sum end in a bf16 all-reduce) the replicated
GEMMs and elementwise chains shrink 4x and the two all-reduces become
all-to-all + all-gather and reduce-scatter + all-gather.

Decode, verify and small prefill steps are untouched: ``plan`` returns None.

Forward hooks on the decoder layers (a drafter's aux capture under speculative
decoding) are served: the layers are not called as modules here, so after a hooked
layer its stream is gathered once and handed to the hooks as that layer's output.

The row-sharding skeleton (``SeqShard``, the all-to-all -> whole o_proj ->
reduce-scatter -> all-gather round of a layer, ``attach``-time ``o_proj_full``)
follows ROCm/ATOM #3511 (MiniMax-M3.1 sequence-parallel prefill, 2026-12-04)
and the row padding of ``atom/distributed/tp_rows.py`` (#3587). Unlike there, the
attention output stays bf16 (Muse has no MXFP8 attention) and the per-row chains
are small ``torch.compile`` graphs so that Inductor still fuses them the way it
does in the TP path.
"""

import logging
from dataclasses import dataclass

import torch
from torch import nn

from atom.models.muse_spark_math import muse_rms, post_expert_combine

logger = logging.getLogger("atom")

# Smallest step (rows) that takes the row-sharded path. Below it the four
# collectives' fixed cost eats the saving.
SP_MIN_TOKENS = 2560
# Synthetic step sizes run once at the first row-sharded step (the engine warm-up is one 24k step): a ladder
# that crosses the aiter GEMM / MoE token-bucket thresholds (S = 768 ... 4096 rows per rank).
WARM_ROWS = (3072, 5120, 8192, 12288, 16384)
_ROW_ALIGN = 32


def _tp():
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


# ── sharding ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SeqShard:
    """``num_tokens`` rows split into ``world`` blocks of ``rows`` (zero padded)."""

    num_tokens: int
    rows: int
    world: int
    rank: int

    @property
    def padded(self) -> int:
        return self.rows * self.world

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the replicated ``[num_tokens, ...]`` ``x`` (zero padded)."""
        start = self.rank * self.rows
        n = min(self.rows, max(0, self.num_tokens - start))
        if n == self.rows:
            # a copy, not a view: every rank hands its compiled chains a storage offset of 0
            return x[start : start + n].clone(memory_format=torch.contiguous_format)
        out = x.new_zeros((self.rows, *x.shape[1:]))
        if n:
            out[:n].copy_(x[start : start + n])
        return out

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        """``[num_tokens, ...]`` -> ``[padded, ...]``, the padding rows zero."""
        if x.shape[0] == self.padded:
            return x
        out = x.new_empty((self.padded, *x.shape[1:]))
        out[: x.shape[0]].copy_(x)
        out[x.shape[0] :].zero_()
        return out


def make_shard(num_tokens: int, world: int, rank: int) -> SeqShard:
    rows = -(-num_tokens // world)
    rows = -(-rows // _ROW_ALIGN) * _ROW_ALIGN
    return SeqShard(num_tokens, rows, world, rank)


def config_unsupported_reason(atom_config) -> str | None:
    """Why this engine configuration can never take the row-sharded path (the first failing
    condition), or None. Known at construction, before the weights load."""
    from aiter.dist.parallel_state import get_pp_group
    from aiter.jit.utils.chip_info import get_gfx

    from atom.plugin.prepare import is_plugin_mode

    pc = getattr(atom_config, "parallel_config", None)
    checks = (
        (_tp().world_size > 1, "tensor-parallel size is 1"),
        (not is_plugin_mode(), "plugin mode"),
        (get_gfx() != "gfx1250", "gfx1250 (it has its own prefill kernels)"),
        (
            getattr(atom_config, "enable_expert_parallel", False),
            "expert parallel is off",
        ),
        (get_pp_group().world_size == 1, "pipeline parallel > 1"),
        (getattr(pc, "data_parallel_size", 1) == 1, "data parallel > 1"),
        (not getattr(atom_config, "enable_dp_attention", False), "DP attention"),
        (
            getattr(atom_config, "prefill_context_parallel_size", 1) == 1,
            "prefill context parallel",
        ),
        (
            getattr(atom_config, "decode_context_parallel_size", 1) == 1,
            "decode context parallel",
        ),
        (getattr(atom_config, "moe_backend", "standard") != "mega", "moe backend mega"),
        (not getattr(atom_config, "fake_eplb", False), "fake EPLB"),
    )
    for ok, why in checks:
        if not ok:
            return why
    return None


def config_supported(atom_config) -> bool:
    return config_unsupported_reason(atom_config) is None


def _o_proj_blocker(o_proj: nn.Module) -> str | None:
    """Why ``o_proj`` has no whole-weight copy (not a plain bf16 GEMM), or None."""
    from aiter import QuantType

    w = o_proj.weight
    if w.dtype != torch.bfloat16:
        return f"o_proj weight dtype {w.dtype}"
    if w.dim() != 2:
        return "o_proj weight is not 2-D"
    if getattr(o_proj, "bias", None) is not None:
        return "o_proj has a bias"
    if o_proj.quant_type.value != QuantType.No.value:
        return f"o_proj quant type {o_proj.quant_type}"
    return None


def _layer_blocker(layer, world: int) -> str | None:
    """Why this decoder layer cannot run row-sharded, or None (``sp_ready``'s per-layer conditions)."""
    mlp = layer.mlp
    if getattr(mlp, "use_native_slots", False):
        return "MoE uses native slots"
    ex = mlp.experts
    if ex.tp_size != 1:
        return f"experts tp_size={ex.tp_size}"
    if ex.ep_size != world:
        return f"experts ep_size={ex.ep_size} != tp world {world}"
    if ex.dp_size != 1:
        return f"experts dp_size={ex.dp_size}"
    return _o_proj_blocker(layer.self_attn.o_proj)


def build_o_proj_full(o_proj: nn.Module) -> torch.Tensor | None:
    """The whole ``[hidden, heads * head_dim]`` bf16 ``o_proj`` weight on every
    rank (+ ``hidden * hidden * 2`` bytes per layer), from the rank shards, or
    None where ``o_proj`` is not a plain bf16 GEMM. A collective: every rank of
    the TP group must call it for the same layer."""
    if _o_proj_blocker(o_proj) is not None:
        return None
    w = o_proj.weight
    group = _tp()
    gathered = group.all_gather(w.data.contiguous(), use_custom=False, dim=0)
    n, k = w.shape
    # rank r's shard holds input columns [r * k, (r + 1) * k)
    return (
        gathered.view(group.world_size, n, k)
        .permute(1, 0, 2)
        .reshape(n, group.world_size * k)
        .contiguous()
    )


def _announce(msg: str) -> None:
    if _tp().rank_in_group == 0:
        logger.info("Muse %s", msg)


def build_all(model: nn.Module, cfg_reason: str | None) -> None:
    """After the weights are loaded: decide once whether the row-sharded path can run and, only
    if it can, build every layer's whole ``o_proj`` (all or none; a collective, every rank
    reaches the same decision because it depends on the shared configuration only). Logs one
    line on rank 0 with the outcome and, if disabled, the first reason. When disabled no
    ``o_proj_full`` is allocated (no extra HBM)."""
    if getattr(model, "_sp_built", False):
        return
    model._sp_built = True
    layers = list(model.layers[model.start_layer : model.end_layer])
    reason = cfg_reason
    if reason is None and not layers:
        reason = "no layers on this pipeline stage"
    if reason is None:
        world = _tp().world_size
        for i, layer in enumerate(layers):
            why = _layer_blocker(layer, world)
            if why is not None:
                reason = f"layer {model.start_layer + i}: {why}"
                break
    if reason is not None:
        model._sp_ready = False
        _announce(
            f"row-sharded prefill DISABLED (first reason: {reason}); o_proj_full not built, no extra HBM; "
            "prefill steps use the tensor-parallel path"
        )
        return
    total = 0
    for layer in layers:
        layer.self_attn.o_proj_full = build_o_proj_full(layer.self_attn.o_proj)
        total += (
            layer.self_attn.o_proj_full.numel()
            * layer.self_attn.o_proj_full.element_size()
        )
    model._sp_ready = True
    _announce(
        f"row-sharded prefill ENABLED for steps >= {SP_MIN_TOKENS} rows: o_proj_full built on "
        f"{len(layers)} layers, +{total / 2**30:.2f} GiB HBM per rank"
    )


# ── per-row chains (compiled; they are the TP path's boundary / combine chains) ─


def _attn_boundary(stream, attn_out, alpha, beta, post_eps, ffn_w, ffn_eps):
    """Post-attention norm, gated residual and pre-FFN norm (``MuseSparkDecoderLayer.forward``)."""
    a = muse_rms(attn_out, None, post_eps).to(attn_out.dtype)
    stream = alpha * stream + beta * a.float()
    return stream, muse_rms(stream, ffn_w, ffn_eps).to(torch.bfloat16)


def _pre_expert_norm(proj, w, eps):
    return muse_rms(proj, w, eps).to(torch.bfloat16)


def _ffn_stream(stream, ffn_out, post_w, post_eps, alpha, beta):
    """Post-FFN input-scaled norm and the gated residual."""
    f = muse_rms(post_w * ffn_out.to(post_w.dtype), None, post_eps).to(ffn_out.dtype)
    return alpha * stream + beta * f.float()


def _ffn_boundary(stream, ffn_out, post_w, post_eps, alpha, beta, nxt_w, nxt_eps):
    stream = _ffn_stream(stream, ffn_out, post_w, post_eps, alpha, beta)
    return stream, muse_rms(stream, nxt_w, nxt_eps).to(torch.bfloat16)


def _embed_input(h, norm_embed, eps, w0, eps0):
    s = muse_rms(h, None, eps).to(h.dtype) if norm_embed else h
    return muse_rms(s.float(), w0, eps0).to(torch.bfloat16)


def _embed_stream(h, norm_embed, eps):
    s = muse_rms(h, None, eps).to(h.dtype) if norm_embed else h
    return s.float()


def _final_norm(stream, w, eps):
    return muse_rms(stream.to(torch.bfloat16), w, eps).to(torch.bfloat16)


_compiled: dict = {}
_COMPILE = True  # the CPU tests run the chains eagerly


def _c(fn):
    """``fn`` compiled once; callers mark the row dimension dynamic."""
    if not _COMPILE:
        return fn
    c = _compiled.get(fn)
    if c is None:
        c = _compiled[fn] = torch.compile(fn)
    return c


def _rows_dynamic(*ts):
    if _COMPILE:
        for t in ts:
            torch._dynamo.mark_dynamic(t, 0)


def fuse(fn):
    """``fn`` as a compiled graph that takes every tensor argument's rows as dynamic
    (``forward_heads``' per-head chains, which the TP path gets from the compiled model).
    """
    c = _c(fn)
    if not _COMPILE:
        return fn

    def call(*args):
        _rows_dynamic(*[a for a in args if isinstance(a, torch.Tensor)])
        return c(*args)

    return call


class _TpComm:
    """The collectives of one row-sharded step, on the TP group."""

    def __init__(self):
        self.group = _tp()

    def all_to_all(self, x: torch.Tensor) -> torch.Tensor:
        """``[padded, C]`` -> ``[rows, world * C]``: row block r goes to rank r and
        the blocks received land side by side in rank order."""
        return self.group.all_to_all(x, 0, -1, use_custom=True)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's ``[rows, ...]`` -> ``[padded, ...]`` in rank order."""
        return self.group.all_gather(x.contiguous(), use_custom=True, dim=0)

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Per-rank ``[padded, ...]`` partial sums -> this rank's summed ``[rows, ...]``."""
        return self.group.reduce_scatter_tensor(x.contiguous(), use_custom=True, dim=0)

    def _ca(self):
        dc = getattr(self.group, "device_communicator", None)
        return getattr(dc, "ca_comm", None)

    def rs_input(self, shape, dtype):
        """A view of the custom collectives' registered IPC pool that the producer of the reduce-scatter input can
        write straight into (no staging copy), or None where the pool / kernel cannot take ``shape``. The view is
        valid until the next collective that stages through the pool: write it, then call
        ``reduce_scatter_registered``."""
        try:
            ca = self._ca()
            if ca is None or ca.disabled:
                return None
            nbytes = dtype.itemsize
            for d in shape:
                nbytes *= int(d)
            if nbytes > ca._pool["input"].max_size:
                return None
            view = ca.input_buffer(tuple(shape), dtype)
            return view if ca.should_custom_rs(view, 0) else None
        except Exception:  # noqa: BLE001 - the staged path is always available
            return None

    def reduce_scatter_registered(self, view: torch.Tensor) -> torch.Tensor:
        """``reduce_scatter`` of a ``rs_input`` view the producer has filled."""
        out = view.new_empty(
            (view.shape[0] // self.group.world_size,) + tuple(view.shape[1:])
        )
        self._ca().reduce_scatter(view, out, 0, registered=True)
        return out


# ── forward hooks on the decoder layers ───────────────────────────────────


def _hooks_blocker(layers) -> str | None:
    """Why the hooks set on ``layers`` cannot be served by ``fire_hooks`` (the first one), or None.
    Plain forward hooks are served; a pre-hook or a kwargs hook needs the layer's replicated
    input, which no rank holds here."""
    for layer in layers:
        if getattr(layer, "_forward_pre_hooks", None):
            return "forward pre-hook"
        if getattr(layer, "_forward_hooks_with_kwargs", None):
            return "forward hook with kwargs"
    return None


def fire_hooks(layer, positions, stream, sp: SeqShard, comm) -> None:
    """Hand ``layer``'s forward hooks the layer output they see on the TP path: the fp32
    ``[num_tokens, hidden]`` stream after the layer, gathered from the rank shards (one more
    all-gather, on hooked layers only). A drafter's aux capture copies it into its buffer.
    """
    hooks = getattr(layer, "_forward_hooks", None)
    if not hooks:
        return
    out = comm.all_gather(stream)[: sp.num_tokens]
    for hook in list(hooks.values()):
        if hook(layer, (positions,), out) is not None:
            raise RuntimeError(
                "a forward hook on a Muse decoder layer replaced the layer output; "
                "the row-sharded prefill cannot apply it"
            )


# ── model glue ─────────────────────────────────────────────────────────────


def sp_ready(model: nn.Module) -> bool:
    """Whether every layer of ``model`` can run row-sharded (cached): each
    attention holds ``o_proj_full`` and each MoE is the expert-parallel
    pre-expanded-slot one."""
    state = getattr(model, "_sp_ready", None)
    if state is None:
        layers = model.layers[model.start_layer : model.end_layer]
        state = bool(layers) and all(
            getattr(x.self_attn, "o_proj_full", None) is not None
            and not x.mlp.use_native_slots
            and x.mlp.experts.tp_size == 1
            and x.mlp.experts.ep_size == _tp().world_size
            and x.mlp.experts.dp_size == 1
            for x in layers
        )
        model._sp_ready = state
    return state


def plan(model: nn.Module, num_tokens: int) -> SeqShard | None:
    """The row sharding of a ``num_tokens`` step of ``model``, or None."""
    if num_tokens < SP_MIN_TOKENS or not sp_ready(model):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    # A drafter's aux capture hooks the decoder layers: forward hooks are served (``fire_hooks``).
    if _hooks_blocker(model.layers[model.start_layer : model.end_layer]) is not None:
        return None
    group = _tp()
    if not getattr(model, "_sp_warm", False):
        model._sp_warm = True
        if group.rank_in_group == 0:
            logger.info(
                "Muse row-sharded prefill on (>= %d rows, fused kernels %s, fused route %s); warming %s rows",
                SP_MIN_TOKENS,
                bool(getattr(model, "use_fused", False)),
                bool(
                    getattr(
                        model.layers[model.start_layer].mlp, "use_fused_route", False
                    )
                ),
                WARM_ROWS,
            )
        warm(model, rows=WARM_ROWS)
    return make_shard(num_tokens, group.world_size, group.rank_in_group)


def _fused_layer(model, layer) -> bool:
    """Whether this layer's chains run on the fused kernels (``MuseSparkTextModel.use_fused``)."""
    return bool(getattr(model, "use_fused", False)) and bool(
        getattr(layer.mlp, "use_fused", False)
    )


_EXPERTS = []


def _experts():
    """The MXFP4 expert module, or None where it cannot be imported (no FlyDSL: CPU tests, other chips)."""
    if not _EXPERTS:
        try:
            from atom.models import muse_prefill_experts

            _EXPERTS.append(muse_prefill_experts)
        except Exception as exc:  # noqa: BLE001 - logged once on rank 0
            _EXPERTS.append(None)
            _announce(
                f"MXFP4 expert path unavailable ({type(exc).__name__}: {exc}); layers use the bf16-gather path"
            )
    return _EXPERTS[0]


def _experts_combine(mlp, proj, ids, scores, k, t, sp, comm, fused, fused_route):
    """The expert section on the bf16 gather: top-k expansion, top-1 slot experts, combine."""
    pre_norm = mlp.pre_expert_norm
    if fused:
        # gather the pre-norm projection; one kernel norms it and folds it top_k-fold
        slots = torch.ops.muse_fused.pre_expert_norm_expand(
            comm.all_gather(proj)[:t], pre_norm.effective_weight, pre_norm.eps, k
        )
    else:
        _rows_dynamic(proj)
        hx = _c(_pre_expert_norm)(proj, pre_norm.effective_weight, pre_norm.eps)
        slots = comm.all_gather(hx)[:t].repeat_interleave(k, dim=0)
    # ── gather the routing: every rank's experts see all rows
    routing = torch.cat([ids.to(torch.int32), scores.float().view(torch.int32)], dim=1)
    routing_all = comm.all_gather(routing)[:t]
    ids_all = routing_all[:, :k]
    scores_all = routing_all[:, k:].contiguous().view(torch.float32)
    # ── experts of this rank + combine (as MuseSparkMoE.forward); the fused route
    # hands the experts int32 ids, the stock path float ones
    y = mlp.experts(
        slots, ids_all.reshape(-1, 1) if fused_route else ids_all.reshape(-1, 1).float()
    )
    del slots
    w_post = mlp.post_expert_norm
    if fused:
        from atom.models.muse_fused_flydsl import combine_flydsl

        part = y.new_empty((sp.padded, mlp.expert_dim))
        if sp.padded > t:
            part[t:].zero_()  # the pad rows join the reduce-scatter as zeros
        combine_flydsl(
            y, scores_all, w_post.effective_weight, mlp.post_norm_eps, out=part[:t]
        )
    else:
        y = y.view(t, k, mlp.expert_dim)
        _rows_dynamic(y, scores_all)
        part = sp.pad(
            _c(_combine)(y, scores_all, w_post.effective_weight, mlp.post_norm_eps)
        )
    del y
    return part


def layer_tail(model, layers, i, o, stream, sp: SeqShard, comm, positions=None):
    """One layer from this rank's heads' attention output ``o`` ``[t, heads_local * head_dim]``
    to the next layer's attention input (the final-norm output after the last layer).
    Returns ``(stream, x_next)``: this rank's ``[rows, hidden]`` fp32 stream and the
    gathered ``[t, hidden]`` bf16 next input. With ``positions`` (a real step, not the
    warm-up) the layer's forward hooks fire on the gathered stream."""
    t = sp.num_tokens
    layer = layers[i]
    mlp = layer.mlp
    last = i + 1 >= len(layers)
    fused = _fused_layer(model, layer)
    fused_route = bool(getattr(mlp, "use_fused_route", False))
    # ── whole o_proj on this rank's rows
    o = comm.all_to_all(sp.pad(o))  # [rows, hidden]
    attn_out = _linear(o, layer.self_attn.o_proj_full)
    # ── attention boundary + router + pre_expert on this rank's rows
    post_gate, pre_ffn = (
        layer.post_attention_residual_gate,
        layer.pre_feedforward_layernorm,
    )
    if fused:
        stream, ffn_in = torch.ops.muse_fused.gate_boundary(
            attn_out,
            stream,
            post_gate.alpha,
            post_gate.beta,
            None,
            pre_ffn.effective_weight,
            layer.post_attn_eps,
            pre_ffn.eps,
        )
    else:
        _rows_dynamic(stream, attn_out)
        stream, ffn_in = _c(_attn_boundary)(
            stream,
            attn_out,
            post_gate.alpha,
            post_gate.beta,
            layer.post_attn_eps,
            pre_ffn.effective_weight,
            pre_ffn.eps,
        )
    scores, ids = mlp._route(ffn_in)
    proj = mlp.pre_expert_proj(ffn_in)
    k = mlp.top_k
    in_pool = False
    experts = _experts() if fused else None
    if (
        experts is not None
        and t <= experts.MAX_ROWS
        and experts.supported(mlp, sp.world, sp.rank)
    ):
        # Norm + MXFP4-quantize this rank's rows, ONE gather of [fp4 | scales | ids | scores], the experts on the
        # prequantized rows (top-8 routes, per-slot output), a combine that skips the slots of other ranks' experts.
        pk_all = comm.all_gather(experts.pack(mlp, proj, ids, scores))
        y, scores_all, ids_all = experts.run(mlp, pk_all, t)
        del pk_all
        w_post = mlp.post_expert_norm
        # the combine writes the reduce-scatter input straight into the registered IPC pool when it can
        part = (
            comm.rs_input((sp.padded, mlp.expert_dim), y.dtype)
            if hasattr(comm, "rs_input")
            else None
        )
        in_pool = part is not None
        if part is None:
            part = y.new_empty((sp.padded, mlp.expert_dim))
        if sp.padded > t:
            part[t:].zero_()  # the pad rows join the reduce-scatter as zeros
        experts.combine_masked(
            y,
            scores_all,
            ids_all,
            sp.rank * experts.LOCAL_EXPERTS,
            w_post.effective_weight,
            mlp.post_norm_eps,
            part[:t],
        )
        del y
    else:
        part = _experts_combine(
            mlp, proj, ids, scores, k, t, sp, comm, fused, fused_route
        )
    # ── reduce-scatter back to the owner rows, post_expert_proj, FFN boundary
    ffn_out = mlp.post_expert_proj(
        comm.reduce_scatter_registered(part) if in_pool else comm.reduce_scatter(part)
    )
    post_ln = layer.post_feedforward_layernorm
    gate2 = layer.post_feedforward_residual_gate
    nxt = model.norm if last else layers[i + 1].input_layernorm
    if fused:
        stream, nxt_in = torch.ops.muse_fused.gate_boundary(
            ffn_out,
            stream,
            gate2.alpha,
            gate2.beta,
            post_ln.effective_weight,
            nxt.effective_weight,
            post_ln.eps,
            nxt.eps,
        )
    else:
        _rows_dynamic(stream, ffn_out)
        if not last:
            stream, nxt_in = _c(_ffn_boundary)(
                stream,
                ffn_out,
                post_ln.effective_weight,
                post_ln.eps,
                gate2.alpha,
                gate2.beta,
                nxt.effective_weight,
                nxt.eps,
            )
        else:
            stream = _c(_ffn_stream)(
                stream,
                ffn_out,
                post_ln.effective_weight,
                post_ln.eps,
                gate2.alpha,
                gate2.beta,
            )
            nxt_in = _c(_final_norm)(stream, nxt.effective_weight, nxt.eps)
    if positions is not None:
        fire_hooks(layer, positions, stream, sp, comm)
    return stream, comm.all_gather(nxt_in)[:t]


def forward(
    model, input_ids, positions, inputs_embeds, sp: SeqShard, comm=None
) -> torch.Tensor:
    """Row-sharded forward of ``MuseSparkTextModel``: embeddings to final norm."""
    cfg = model.config
    comm = comm or _TpComm()
    layers = model.layers[model.start_layer : model.end_layer]
    norm_embed = inputs_embeds is None
    h = model.get_input_embeddings(input_ids) if norm_embed else inputs_embeds
    first = layers[0]
    h_loc = sp.shard(h)
    _rows_dynamic(h, h_loc)
    x_full = _c(_embed_input)(
        h,
        norm_embed,
        cfg.rms_norm_eps,
        first.input_layernorm.effective_weight,
        first.input_layernorm.eps,
    )
    stream = _c(_embed_stream)(h_loc, norm_embed, cfg.rms_norm_eps)
    for i, layer in enumerate(layers):
        # attention: this rank's heads over all rows (the o_proj half is in layer_tail)
        o = layer.self_attn.forward_heads(positions, x_full, fuse)
        stream, x_full = layer_tail(model, layers, i, o, stream, sp, comm, positions)
    return x_full  # after the last layer: the gathered final-norm output


def warm(model, comm=None, rows=None, layer_ids=(0, 1, -1)) -> None:
    """Run the row-sharded step's per-step pieces once on synthetic rows, for the step sizes the
    engine warm-up (one 24k step) does not reach, so the first real step of any size does not
    pay a Dynamo recompile of the embedding chains, a late aiter GEMM / MoE kernel load or a new
    MoE token bucket under traffic (measured: +60..130 ms on the first 3k / 4.2k-row steps).
    The attention half of a layer is not run (it needs a batch) and no forward hook fires (the
    rows are synthetic). A collective: every rank calls it together, before any CUDA graph capture.
    """
    comm = comm or _TpComm()
    rows = WARM_ROWS if rows is None else rows
    layers = model.layers[model.start_layer : model.end_layer]
    group = _tp()
    w_full = layers[0].self_attn.o_proj_full
    heads_w = layers[0].self_attn.q_size
    dev = w_full.device
    for n in rows:
        sp = make_shard(n, group.world_size, group.rank_in_group)
        for li in sorted({j % len(layers) for j in layer_ids}):
            o = torch.zeros((n, heads_w), dtype=torch.bfloat16, device=dev)
            stream = torch.zeros(
                (sp.rows, w_full.shape[0]), dtype=torch.float32, device=dev
            )
            layer_tail(model, layers, li, o, stream, sp, comm)
        del o, stream
    torch.cuda.synchronize()
    _warm_embed_chains_serving_mode(model, rows)


def _compile_embed_chains(first, cfg, w_full, dev, group, rows) -> None:
    for n in rows:
        sp = make_shard(n, group.world_size, group.rank_in_group)
        h = torch.zeros((n, w_full.shape[0]), dtype=torch.bfloat16, device=dev)
        h_loc = sp.shard(h)
        _rows_dynamic(h, h_loc)
        _c(_embed_input)(
            h,
            True,
            cfg.rms_norm_eps,
            first.input_layernorm.effective_weight,
            first.input_layernorm.eps,
        )
        _c(_embed_stream)(h_loc, True, cfg.rms_norm_eps)


def _warm_embed_chains_serving_mode(model, rows) -> None:
    """Compile the per-row embedding chains once more as serving will call them. Dynamo guards on the
    active TorchFunctionMode stack, which is thread-local: the engine's warm-up step (and so ``warm``)
    runs under a ``DeviceContext`` mode that serving steps do not have, so graphs compiled there
    recompile on the first real step (measured +60..140 ms). A fresh thread has the serving (empty) stack.
    """
    import threading

    layers = model.layers[model.start_layer : model.end_layer]
    first = layers[0]
    w_full = first.self_attn.o_proj_full
    cfg = model.config
    dev = w_full.device
    group = _tp()
    err: list = []

    # grad / inference mode are thread-local too, and guarded: take the caller's (the engine's)
    grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()

    def run():
        # Dynamo also guards ``torch.utils._device.CURRENT_DEVICE``, a process-wide global that the
        # warm-up step's DeviceContext sets and serving steps leave at None; clear it while this
        # thread compiles (the caller is blocked in ``join``) and restore it after.
        from torch.utils import _device as torch_device

        saved = getattr(torch_device, "CURRENT_DEVICE", None)
        torch_device.CURRENT_DEVICE = None
        try:
            torch.cuda.set_device(dev)
            with torch.inference_mode(inference), torch.set_grad_enabled(grad):
                _compile_embed_chains(first, cfg, w_full, dev, group, rows)
            torch.cuda.synchronize()
        except BaseException as e:  # noqa: BLE001
            err.append(e)
        finally:
            torch_device.CURRENT_DEVICE = saved

    t = threading.Thread(target=run, name="muse-sp-warm")
    t.start()
    t.join()
    if err:
        raise err[0]


def _combine(y, scores, w, eps):
    return post_expert_combine(y, scores, w, eps)


def _linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from aiter.tuned_gemm import tgemm

    return tgemm.mm(x, w, otype=x.dtype)
