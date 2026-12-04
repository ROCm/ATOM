# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sequence-parallel prefill for MiniMax-M3 under pure TP.

From ``SP_MIN_TOKENS`` tokens (``SP_MIN_UBATCH_TOKENS`` per TBO micro-batch) each
rank keeps ``rows`` tokens of the residual stream. Per layer the two bf16 TP
all-reduces become an all-to-all of the MXFP8 attention output (each rank applies
the whole o_proj to its rows) and a reduce-scatter of the FFN output, each
followed by an all-gather of the next layer's input; norms and quants run on the
shard. Under TBO every phase is one micro-batch hand-off on the comm stream.

With ``--moe-backend mega`` (TP MegaMoE) the MoE layers of an SP step run
MegaMoE in its sequence-parallel mode (`SPPrefillMegaMoE`): this rank's rows in,
reduced rows out, in place of the FFN input's all-gather, the TP-partial MoE and
the reduce-scatter. On an SP step that is also a TBO step,
``ATOM_M3_SP_MEGA_MOE_TBO`` picks MegaMoE (each launch exclusive) or the path
above ("native", the default).

Port of vLLM #63491 (``vllm/models/minimax_m3/amd/sp_prefill.py``).
"""

import logging
import math
import threading
from dataclasses import dataclass

import torch
from torch import nn

from atom.utils import envs

logger = logging.getLogger("atom")

# TP4 isolated prefill breaks even near 4096 tokens.
SP_MIN_TOKENS = envs.ATOM_M3_SP_MIN_TOKENS
# Every micro-batch of a TBO step needs this many tokens: their hand-offs
# alternate, so both take one path; below it the phases overlap too little.
SP_MIN_UBATCH_TOKENS = envs.ATOM_M3_SP_MIN_UBATCH_TOKENS
_ROW_ALIGN = 32
_FP8 = torch.float8_e4m3fn


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


class _Coll:
    """The collectives of one phase: the gathers and reduce-scatter on ``comm`` /
    ``stream``, the all-to-all through the TP group's."""

    def __init__(self, comm, stream, tbo: bool):
        self.comm = comm
        self.stream = stream
        self.tbo = tbo

    def all_gather(self, outs: list[torch.Tensor], ins: list[torch.Tensor]) -> None:
        """Each ``[rows, ...]`` shard into its ``[padded, ...]`` output."""
        self.comm.group_start()
        for i, o in zip(ins, outs):
            self.comm.all_gather(_u8(o), _u8(i.contiguous()), stream=self.stream)
        self.comm.group_end()

    def reduce_scatter(self, out: torch.Tensor, x: torch.Tensor) -> None:
        """``[padded, H]`` partial sums -> this rank's ``[rows, H]`` sums."""
        self.comm.reduce_scatter(out, x, stream=self.stream)

    def all_to_all(
        self, codes: torch.Tensor, scales: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Row block r of ``[padded, C]`` codes and their scales to rank r ->
        ``[rows, world * C]``, rank r's block at columns ``r * C``. On the current
        stream (the comm stream under TBO). Under TBO not over the custom IPC
        buffer: the partner micro-batch's compute-stream collectives on the TP
        group (the indexer CP exchange) use that buffer meanwhile."""
        return _tp().all_to_all(codes, 0, -1, scales=scales, use_custom=not self.tbo)


def _tp():
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def _run_phase(fn):
    """``fn(coll)`` as one phase: under TBO a hand-off on this micro-batch's
    communicator and the comm stream, else on the TP group's pynccl
    communicator and the current stream. What ``fn`` returns is what it made
    on the comm stream for later compute (`tbo_on_comm` holds it there)."""
    from atom.utils.tbo.ubatching import (
        tbo_active,
        tbo_current_ubatch_id,
        tbo_get_comm_stream,
        tbo_get_ubatch_tp_comm,
        tbo_on_comm,
    )

    if tbo_active():
        comm = tbo_get_ubatch_tp_comm(tbo_current_ubatch_id())
        return tbo_on_comm(lambda: fn(_Coll(comm, tbo_get_comm_stream(), True)))
    comm = _tp().device_communicator.pynccl_comm
    return fn(_Coll(comm, torch.cuda.current_stream(), False))


@dataclass(frozen=True)
class SeqShard:
    num_tokens: int
    rows: int
    world: int
    rank: int

    @property
    def padded(self) -> int:
        return self.rows * self.world

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the full ``[num_tokens, ...]`` ``x`` (zero padded)."""
        start = self.rank * self.rows
        n = min(self.rows, max(0, self.num_tokens - start))
        if n == self.rows:
            return x[start : start + n].contiguous()
        out = x.new_zeros((self.rows, *x.shape[1:]))
        if n:
            out[:n].copy_(x[start : start + n])
        return out

    @property
    def local_tokens(self) -> int:
        """How many of this rank's ``rows`` are real tokens (the rest pad)."""
        return min(self.rows, max(0, self.num_tokens - self.rank * self.rows))

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        """``[num_tokens, ...]`` -> ``[padded, ...]``, the padding rows zero."""
        if x.shape[0] == self.padded:
            return x
        out = x.new_empty((self.padded, *x.shape[1:]))
        out[: x.shape[0]].copy_(x)
        out[x.shape[0] :].zero_()
        return out


def _ubatch_token_range() -> tuple[int, int]:
    """The smallest and largest token counts of this step's micro-batches, read
    from all of their forward contexts: every micro-batch takes one path, so every
    one must decide on the same numbers."""
    from atom.utils.tbo.ubatching import _get_current_tbo_context

    ctx, tokens = _get_current_tbo_context(), {}
    while id(ctx) not in tokens:
        assert ctx is not None and ctx.forward_context is not None, ctx
        tokens[id(ctx)] = ctx.forward_context.context.running_tokens
        ctx = ctx.partner
    return min(tokens.values()), max(tokens.values())


def plan(
    num_tokens: int, chain_min_tokens: int = 0, max_tokens: float = math.inf
) -> SeqShard | None:
    """The sharding of a ``num_tokens`` step, or None. ``chain_min_tokens`` /
    ``max_tokens``: the MoE chain's bounds where a layer runs it (every TBO
    micro-batch runs it on its own tokens)."""
    from atom.utils.tbo.ubatching import tbo_active

    world = _tp().world_size
    if world == 1 or num_tokens == 0:
        return None
    if tbo_active():
        smallest, largest = _ubatch_token_range()
        if (
            smallest < max(SP_MIN_UBATCH_TOKENS, chain_min_tokens)
            or largest > max_tokens
        ):
            return None
    elif not max(SP_MIN_TOKENS, chain_min_tokens) <= num_tokens <= max_tokens:
        return None
    rows = (num_tokens + world - 1) // world
    rows = (rows + _ROW_ALIGN - 1) // _ROW_ALIGN * _ROW_ALIGN
    return SeqShard(num_tokens, rows, world, _tp().rank_in_group)


# Model glue, called from model.py.


def _wanted() -> bool:
    """``ATOM_M3_SP_PREFILL`` in ATOM's own engine, under pure TP: no PP, no DP, no
    PCP group (PCP or Ulysses SP; the MoE chain would skip FusedMoE's PCP gather
    and reduce). Not under the plugins: vLLM sets no ATOM forward context for M3,
    so SP would never run and the o_proj copy would only take memory, and under
    SGLang SP would run on an untested path. Not at ``--level 1``: the whole model
    runs under ``torch.compile(fullgraph=True)`` there, and SP's collectives call
    ``data_ptr()`` (as mono and Ulysses SP refuse it). Not under simulated TP
    (``--fake-eplb`` on fewer devices than ``-tp``): the TP group reports the
    logical width, while SP's PyNccl communicators span the ranks that exist."""
    from aiter.dist.parallel_state import (
        get_pp_group,
        get_prefill_context_model_parallel_world_size,
    )

    from atom.config import CompilationLevel, get_current_atom_config, is_plugin_mode

    if not (envs.ATOM_M3_SP_PREFILL and not is_plugin_mode() and _tp().world_size > 1):
        return False
    config = get_current_atom_config()
    return (
        get_pp_group().world_size == 1
        and get_prefill_context_model_parallel_world_size() == 1
        and config.parallel_config.data_parallel_size == 1
        and config.compilation_config.level != CompilationLevel.DYNAMO_AS_IS
        and config.tp_world_size == config.tensor_parallel_size
    )


def _native_mxfp8(lin: nn.Module) -> bool:
    """``lin`` (a `LinearBase`) takes pre-quantized E4M3 + group32 E8M0 input
    (`quantize_fp8`); known at construction, before the weights load."""
    return (
        lin.native_a8_group_rows in (1, 32)
        and not lin.runs_bf16
        and lin.weight.dtype == _FP8
    )


def _layer_supports_sp(layer: nn.Module) -> bool:
    attn = layer.self_attn
    linears = [attn.qkv_proj, attn.o_proj]
    if not layer.is_moe_layer:
        linears.append(layer.mlp.gate_up_proj)
    return (
        all(_native_mxfp8(lin) for lin in linears) and not attn.attn.per_token_fp8_out
    )


@dataclass
class SpState:
    """A model's SP setup. ``supported`` is known at construction; the rest is
    set on its first SP-sized step, when the hooks are in place and the experts
    processed: ``chain`` (per layer, whether its MoE runs the FlyDSL chain) and
    the chain's token bounds."""

    supported: bool
    chain: tuple[bool, ...] | None = None
    # `SPPrefillMegaMoE`, where the MoE layers are TP MegaMoE layers.
    mega: object | None = None
    chain_min_tokens: int = 0
    max_tokens: float = math.inf


def attach_sp(model: nn.Module, quant_config) -> None:
    """``model.sp_state``; with ``ATOM_M3_SP_PREFILL``, where every layer of
    ``model`` can run SP, give each attention an unsharded copy of its o_proj
    (``o_proj_full``, +3.1 GB per rank at TP4) whose parameters load with the
    sharded ones (and are recorded loaded through ``weight_loader_fanout``).
    Anywhere else no copy is made and SP stays off."""
    from atom.model_ops.linear import ReplicatedLinear

    layers = model.layers[model.start_layer : model.end_layer]
    model.sp_state = SpState(
        supported=_wanted() and all(_layer_supports_sp(x) for x in layers)
    )
    if envs.ATOM_M3_SP_PREFILL and not model.sp_state.supported:
        logger.info(
            "MiniMax-M3 sequence-parallel prefill off: it needs ATOM's own engine "
            "(not a vLLM / SGLang plugin), pure TP (TP > 1, no PP / DP / PCP), a "
            "compilation level other than 1 and "
            "native MXFP8 attention and dense-MLP linears"
        )
    if not model.sp_state.supported:
        return
    for layer in layers:
        attn = layer.self_attn
        o_proj = attn.o_proj
        full = ReplicatedLinear(
            attn.total_num_heads * attn.head_dim,
            attn.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=o_proj.prefix,
        )
        params = dict(o_proj.named_parameters(recurse=False))
        full_params = dict(full.named_parameters(recurse=False))
        if params.keys() != full_params.keys():
            raise ValueError(
                f"{o_proj.prefix}: o_proj has parameters {sorted(params)}, "
                f"its unsharded copy {sorted(full_params)}"
            )
        for name, p in params.items():
            fp = full_params[name]
            loader = getattr(p, "weight_loader", None)
            if loader is None or not hasattr(fp, "weight_loader"):
                raise ValueError(f"{o_proj.prefix}.{name}: no weight_loader to chain")

            def both(param, loaded, *args, _loader=loader, _fp=fp):
                _loader(param, loaded, *args)
                _fp.weight_loader(_fp, loaded)

            p.weight_loader = both
            p.weight_loader_fanout = (fp,)
        attn.o_proj_full = full


def plan_model(model: nn.Module, num_tokens: int) -> SeqShard | None:
    """The token sharding of a sequence-parallel forward of ``model``, or None."""
    from atom.utils.forward_context import get_forward_context

    state = model.sp_state
    if not state.supported:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    ctx = get_forward_context()
    if ctx is None or ctx.context is None or not ctx.context.is_prefill:
        return None
    if state.chain is None:
        if plan(num_tokens) is None:
            return None
        _set_up(model, state)
        if not state.supported:
            return None
    return plan(num_tokens, state.chain_min_tokens, state.max_tokens)


def _set_up(model: nn.Module, state: SpState) -> None:
    """On the first SP-sized step: which MoE layers run the chain, its bounds."""
    layers = model.layers[model.start_layer : model.end_layer]
    state.supported = not any(x._forward_pre_hooks for x in layers)
    state.chain = tuple(
        x.is_moe_layer and _flydsl_moe_ok(x.block_sparse_moe) for x in layers
    )
    chains = [x.block_sparse_moe for x, c in zip(layers, state.chain) if c]
    # TP MegaMoE (`--moe-backend mega`): its SP-prefill runtime takes the MoE
    # layers of SP steps, up to the local rows it holds. (Every MoE layer is
    # one, or none is: the backend serves all or refuses at startup.)
    megas = [
        x.block_sparse_moe
        for x in layers
        if x.is_moe_layer and getattr(x.block_sparse_moe, "tp_mega", False)
    ]
    # (Set up on the first SP-sized step, after `initialize_sp_mega_moe`; a
    # layer without its backend keeps SP prefill's own path, TP-partial.)
    backend = getattr(megas[0].experts, "sp_mega_moe", None) if megas else None
    state.mega = getattr(backend, "sp", None)
    if state.mega is not None:
        state.max_tokens = state.mega.max_rows * _tp().world_size
    if chains:
        from aiter.ops.flydsl.kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill import (
            MIN_PREFILL_TOKENS,
            max_prefill_tokens,
        )

        state.chain_min_tokens = MIN_PREFILL_TOKENS
        state.max_tokens = min(
            state.max_tokens,
            *(
                max_prefill_tokens(m.experts.w2_weight.shape[1], m.experts.top_k)
                for m in chains
            ),
        )
    logger.info(
        "MiniMax-M3 sequence-parallel prefill (from %d tokens, TBO micro-batches "
        "from %d, up to %s): %s; FlyDSL MXFP4 MoE chain on %d of %d MoE layers",
        max(SP_MIN_TOKENS, state.chain_min_tokens),
        max(SP_MIN_UBATCH_TOKENS, state.chain_min_tokens),
        state.max_tokens,
        "on" if state.supported else "off (forward pre-hooks)",
        len(chains),
        sum(x.is_moe_layer for x in layers),
    )


class GatheredLayerOutput(tuple):
    """``(full, None)``: a layer's post-layer hidden state, gathered by SP, as its
    forward hooks receive it -- the layer's ``(hidden_states, residual)`` with no
    residual left to add (`MiniMaxM3DecoderLayer.aux_hidden_state`, TorchSpec's
    hidden-state export)."""


def _quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from atom.model_ops.blockscale import quantize_fp8

    return quantize_fp8(x)


def _input_phase(sp: SeqShard, layer, embeddings: torch.Tensor):
    """First input norm + MXFP8 quant on this rank's rows -> gathered codes,
    scales, residual."""
    hidden = embeddings.shape[1]
    dev = embeddings.device
    codes = torch.empty((sp.padded, hidden), dtype=_FP8, device=dev)
    scales = torch.empty(
        (sp.padded, hidden // 32), dtype=torch.float8_e8m0fnu, device=dev
    )

    def run(coll):
        r = sp.shard(embeddings)
        x = layer.input_layernorm.forward_cuda(r)
        x_q, x_s = _quant(x)
        coll.all_gather([codes, scales], [x_q, x_s])
        return r

    residual = _run_phase(run)
    return codes, scales, residual


def _o_proj_all_to_all(attn, attn_output: torch.Tensor, sp: SeqShard, coll):
    """This rank's heads of every token -> the whole o_proj of this rank's rows,
    through an all-to-all of the MXFP8 codes + scales."""
    # [rows, w * d]: rank r's heads of this rank's rows at columns r * d
    x_q, x_s = coll.all_to_all(*_quant(sp.pad(attn_output)))
    return attn.o_proj_full(x_q, x_scale=x_s)


def _flydsl_moe_ok(moe) -> bool:
    """``moe`` runs as aiter's FlyDSL MXFP4 prefill chain on gathered MXFP4 codes +
    routing: an arch and shapes aiter's chain takes, `Mxfp4MoEMethod` experts in
    FlyDSL fused_moe's layout with the gate and up rows as two slabs, no pads,
    biases or expert parallelism, the chain's SwiGLU clamp, the shared expert an
    unfused MXFP8 MLP (or none)."""
    if not envs.ATOM_M3_SP_FLYDSL_MOE:
        return False
    from aiter import QuantType, dtypes
    from aiter.ops.flydsl.kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill import (
        SWIGLU_LIMIT,
        supports_arch,
        supports_shapes,
    )

    from atom.model_ops.moe import Mxfp4MoEMethod

    experts = moe.experts
    method = experts.quant_method
    shared = moe.shared_experts
    w13, w2 = experts.w13_weight, experts.w2_weight
    routed = moe.gate.weight.shape[0]
    why = None
    if not supports_arch():
        why = "arch not supported by the chain"
    elif moe.fuse_shared_experts:
        why = "shared expert fused into the MXFP4 tables"
    elif not isinstance(method, Mxfp4MoEMethod):
        why = f"quant method {type(method).__name__}"
    elif method.quant_type != QuantType.per_1x32:
        why = f"quant {method.quant_type}"
    elif method.is_guinterleave:
        why = "gate/up rows interleaved"
    elif method.use_triton:
        why = "Triton MoE weight layout"
    elif method.hidden_pad:
        why = "hidden pad"
    elif experts.w13_bias is not None or experts.w2_bias is not None:
        why = "expert bias"
    elif experts.ep_size != 1:
        why = "expert parallel"
    elif experts.balance_router_logits is not None:
        # `_route` reads the gate; FusedMoE swaps in this balanced table
        why = "fake EPLB's balanced routing"
    elif experts.swiglu_limit != SWIGLU_LIMIT:
        why = f"swiglu limit {experts.swiglu_limit}"
    elif shared is not None and not _native_mxfp8(shared.gate_up_proj):
        why = "shared expert not native MXFP8"
    elif w13.dtype not in (dtypes.fp4x2, torch.uint8):
        why = f"expert weights {w13.dtype}"
    elif w13.shape[0] != routed:
        why = f"{w13.shape[0]} expert rows for {routed} routed experts"
    elif not supports_shapes(w2.shape[1], w2.shape[2] * 2):
        why = f"shape H {w2.shape[1]} / I {w2.shape[2] * 2}"
    if why is not None:
        logger.info("SP FlyDSL MoE chain off for this layer: %s", why)
    return why is None


def _route(moe, x: torch.Tensor) -> torch.Tensor:
    """Top-k of this rank's rows, packed ``[ids | weights as int32]``."""
    experts = moe.experts
    k = experts.top_k
    weights, ids = experts.quant_method.select_experts(experts, x, moe.gate(x))
    return torch.cat(
        [ids[:, :k].to(torch.int32), weights[:, :k].float().view(torch.int32)], dim=1
    )


@dataclass
class FfnInput:
    """A layer's gathered FFN input: MXFP8 codes + scales (dense MLP, shared
    expert), bf16 rows (MoE without the chain), MXFP4 codes + scales and routing
    (the chain)."""

    codes: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    rows: torch.Tensor | None = None
    fp4: tuple[torch.Tensor, torch.Tensor] | None = None
    routing: torch.Tensor | None = None
    # SP-prefill MegaMoE: this rank's bf16 rows, not gathered.
    local: torch.Tensor | None = None


def _post_attention_phase(
    sp: SeqShard, layer, chain: bool, attn_output, residual, mega: bool = False
):
    """o_proj, post-attention norm and the FFN input (+ routing, where the MoE
    runs the ``chain``) on this rank's rows -> the gathered `FfnInput`, residual.
    ``mega`` (the MoE runs SP-prefill MegaMoE): the input stays this rank's
    rows, nothing is gathered."""
    if mega:
        norm = layer.post_attention_layernorm

        def run_local(coll):
            h = _o_proj_all_to_all(layer.self_attn, attn_output, sp, coll)
            x, r = norm.forward_cuda(h, residual)
            return x, r

        x, residual = _run_phase(run_local)
        return FfnInput(local=x), residual
    hidden = residual.shape[1]
    dev = residual.device
    moe = layer.block_sparse_moe if layer.is_moe_layer else None
    need_fp8 = moe is None or (chain and moe.shared_experts is not None)
    inp = FfnInput()
    if need_fp8:
        inp.codes = torch.empty((sp.padded, hidden), dtype=_FP8, device=dev)
        inp.scales = torch.empty(
            (sp.padded, hidden // 32), dtype=torch.float8_e8m0fnu, device=dev
        )
    if moe is not None and not chain:
        inp.rows = torch.empty((sp.padded, hidden), dtype=residual.dtype, device=dev)
    if chain:
        from aiter.ops.flydsl.kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill import (
            mxfp4_quant,
        )

        inp.fp4 = (
            torch.empty((sp.padded, hidden // 2), dtype=torch.uint8, device=dev),
            torch.empty((sp.padded, hidden // 32), dtype=torch.uint8, device=dev),
        )
        k = moe.experts.top_k
        inp.routing = torch.empty((sp.padded, 2 * k), dtype=torch.int32, device=dev)
    norm = layer.post_attention_layernorm

    def run(coll):
        h = _o_proj_all_to_all(layer.self_attn, attn_output, sp, coll)
        x, r = norm.forward_cuda(h, residual)
        outs, ins = [], []
        if need_fp8:
            outs += [inp.codes, inp.scales]
            ins += list(_quant(x))
        if inp.rows is not None:
            outs.append(inp.rows)
            ins.append(x)
        if chain:
            outs += [*inp.fp4, inp.routing]
            ins += [*mxfp4_quant(x, None, None), _route(moe, x)]
        coll.all_gather(outs, ins)
        return r

    residual = _run_phase(run)
    return inp, residual


_chain_warm_lock = threading.Lock()
# (hidden, intermediate, experts, topk, BLOCK_M) of the chain variants that have run
_chain_warm: set[tuple[int, ...]] = set()


def _warm_chain(chain, shape: tuple[int, ...], limit: int) -> None:
    """Run each BLOCK_M variant of the chain once, on the first step that can
    (``limit``: its rows, capped by the chain's bound): aiter compiles one per
    ``block_m_for`` (below ``BM256_FROM_TOKENS`` tokens and from it), so no later
    step compiles mid-serve."""
    from aiter.ops.flydsl.kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill import (
        BM256_FROM_TOKENS,
        MIN_PREFILL_TOKENS,
        block_m_for,
    )

    with _chain_warm_lock:
        for n in (MIN_PREFILL_TOKENS, BM256_FROM_TOKENS):
            key = (*shape, block_m_for(n))
            if key not in _chain_warm and n <= limit:
                chain(n, None)
                _chain_warm.add(key)


def _moe_chain(sp: SeqShard, moe, inp: FfnInput) -> torch.Tensor:
    """The FlyDSL MXFP4 MoE (+ shared MLP) of every token -> its TP partial."""
    from aiter.ops.flydsl.kernels.minimax_m3_moe_prefill.moe_mxfp4.prefill import (
        MIN_PREFILL_TOKENS,
        a4w4_prefill_moe,
        max_prefill_tokens,
    )

    t = sp.num_tokens
    experts = moe.experts
    w13, w2 = experts.w13_weight, experts.w2_weight
    k = inp.routing.shape[1] // 2
    q, s = inp.fp4
    assert t >= MIN_PREFILL_TOKENS, t
    hidden, inter, num_experts = w2.shape[1], w2.shape[2] * 2, w13.shape[0]

    def chain(n: int, out: torch.Tensor | None) -> torch.Tensor:
        return a4w4_prefill_moe(
            (q[:n], s[:n]),
            w13,
            experts.w13_weight_scale,
            w2,
            experts.w2_weight_scale,
            inp.routing[:n, k:].view(torch.float32),
            inp.routing[:n, :k],
            hidden_size=hidden,
            intermediate_size=inter,
            num_experts=num_experts,
            out=out,
        )

    limit = min(sp.padded, max_prefill_tokens(hidden, k))
    _warm_chain(chain, (hidden, inter, num_experts, k), limit)
    out = torch.empty((sp.padded, hidden), dtype=torch.bfloat16, device=q.device)
    chain(t, out[:t])
    out[t:].zero_()
    shared = None
    if moe.shared_experts is not None:
        shared = moe.shared_experts(inp.codes[:t], x_scale=inp.scales[:t])
    moe.combine(out[:t], shared)
    return out


def _ffn(sp: SeqShard, layer, inp: FfnInput) -> torch.Tensor:
    """The MoE / dense MLP of every token -> its TP partial ``[padded, H]``; of
    this rank's rows -> their reduced ``[rows, H]`` on SP-prefill MegaMoE."""
    t = sp.num_tokens
    if not layer.is_moe_layer:
        return sp.pad(layer.mlp(inp.codes[:t], x_scale=inp.scales[:t]))
    moe = layer.block_sparse_moe
    if inp.local is not None:
        return moe.sp_mega_forward(inp.local, sp.local_tokens)
    if inp.fp4 is None:
        # A TP MegaMoE block's forward is all-reduced: its TP-partial one here.
        rows = inp.rows[:t]
        return sp.pad(moe._forward(rows) if _tp_mega(moe) else moe(rows))
    return _moe_chain(sp, moe, inp)


def _tp_mega(moe) -> bool:
    return bool(getattr(moe, "tp_mega", False))


def _mega_step(state: "SpState") -> bool:
    """Whether this SP step runs its TP MegaMoE layers on SP-prefill MegaMoE:
    always outside TBO; on a TBO step with ``ATOM_M3_SP_MEGA_MOE_TBO=exclusive``."""
    if getattr(state, "mega", None) is None:
        return False
    from atom.model_ops.fused_moe.sp_mega_moe import sp_mega_tbo_mode
    from atom.utils.tbo.ubatching import tbo_active

    return not tbo_active() or sp_mega_tbo_mode() == "exclusive"


def _ffn_out_phase(
    sp: SeqShard, model, partial, residual, nxt, want_full, reduced: bool = False
):
    """Reduce-scatter of the FFN partial, then ``nxt``'s input norm + quant (the
    final norm after the last layer) on this rank's rows and the gather; with
    ``want_full`` the post-layer hidden state is gathered too. ``reduced``:
    ``partial`` is this rank's rows already reduced (SP-prefill MegaMoE)."""
    hidden = partial.shape[1]
    dev = partial.device
    full = (
        torch.empty((sp.padded, hidden), dtype=residual.dtype, device=dev)
        if want_full
        else None
    )
    scales = None
    if nxt is not None:
        codes = torch.empty((sp.padded, hidden), dtype=_FP8, device=dev)
        scales = torch.empty(
            (sp.padded, hidden // 32), dtype=torch.float8_e8m0fnu, device=dev
        )
    else:
        codes = torch.empty((sp.padded, hidden), dtype=residual.dtype, device=dev)

    def run(coll):
        if reduced:
            h = partial
        else:
            h = torch.empty((sp.rows, hidden), dtype=partial.dtype, device=dev)
            coll.reduce_scatter(h, partial)
        if nxt is not None:
            x, r = nxt.input_layernorm.forward_cuda(h, residual)
            x_q, x_s = _quant(x)
            outs, ins = [codes, scales], [x_q, x_s]
        else:
            normed, r = model.norm.forward_cuda(h, residual)
            outs, ins = [codes], [normed]
        if full is not None:
            outs.append(full)
            ins.append(r)
        coll.all_gather(outs, ins)
        return r

    residual = _run_phase(run)
    return codes, scales, residual, full


def _fire_output_hooks(layer: nn.Module, positions, full: torch.Tensor) -> None:
    out = GatheredLayerOutput((full, None))
    for hook in list(layer._forward_hooks.values()):
        hook(layer, (positions,), out)


def forward(model, positions: torch.Tensor, hidden_states: torch.Tensor, sp: SeqShard):
    """Sequence-parallel forward of ``MiniMaxM3Model`` from the embeddings to the
    final norm."""
    layers = model.layers[model.start_layer : model.end_layer]
    t = sp.num_tokens
    aux_layers = model.aux_hidden_state_layers
    aux_hidden_states: list[torch.Tensor] = []
    if model.start_layer in aux_layers:
        aux_hidden_states.append(hidden_states.clone())
    codes, scales, residual = _input_phase(sp, layers[0], hidden_states)
    state = model.sp_state
    mega_step = _mega_step(state)
    if mega_step:
        state.mega.before_step(sp.rows)
    for idx, layer in enumerate(layers):
        lid = model.start_layer + idx
        attn = layer.self_attn
        qkv = attn.qkv_proj(codes[:t], x_scale=scales[:t])
        attn_output = attn.attend(positions, qkv).reshape(t, -1)
        mega = mega_step and layer.is_moe_layer and _tp_mega(layer.block_sparse_moe)
        chain = state.chain[idx] and not mega
        inp, residual = _post_attention_phase(
            sp, layer, chain, attn_output, residual, mega
        )
        partial = _ffn(sp, layer, inp)
        nxt = layers[idx + 1] if idx + 1 < len(layers) else None
        tap = bool(layer._forward_hooks)
        eagle = nxt is not None and lid + 1 in aux_layers
        codes, scales, residual, full = _ffn_out_phase(
            sp, model, partial, residual, nxt, tap or eagle, reduced=mega
        )
        if full is not None:
            full = full[:t]
            if tap:
                _fire_output_hooks(layer, positions, full)
            if eagle:
                aux_hidden_states.append(full)
    hidden = codes[:t]
    if aux_hidden_states:
        return hidden, aux_hidden_states
    return hidden
